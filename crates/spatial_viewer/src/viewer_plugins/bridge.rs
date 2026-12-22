//! Bevy runtime coordinator bridging `spatial_viewer_sandbox` Wasm guests with
//! Surface A HUD panels, Surface A 3D scene primitives, Surface B offscreen
//! pixel buffers, and scoped hybrid backend calls.
//!
//! Responsibilities:
//! - Owns [`SandboxWorker`] (threaded in production, deterministic sync in
//!   headless tests) and the per-session [`OpaquePointTokens`] mapping
//!   (`"pt:<u64>" <-> real point_key`). Raw OS filesystem paths never cross into
//!   WebAssembly guests.
//! - Reconciles host descriptors and verified `.wasm` artifacts from
//!   [`PluginsClientTask`], honors Pause -> Plugins manual reload commands, and
//!   publishes live status, fault details, and bounded logs back into
//!   [`PluginsPanel`].
//! - Feeds throttled privacy-scoped scene/camera/selection snapshots, Surface A
//!   UI events, 3D primitive interaction events, focused keyboard navigation
//!   actions, and generation-verified async backend replies into the sandbox.
//! - Drains validated [`ModuleFrameOutput`] non-blockingly every frame: applies
//!   Surface B pixel ops first (rotating resized texture handles into UI and 3D
//!   consumers), translates Surface A retained UI snapshots into
//!   [`PluginUiSurfaces`], forwards Surface A 3D snapshots into
//!   [`PluginScene3dState`], routes backend calls/camera focus/toasts into
//!   [`PluginBackendBridge`], and performs instant full teardown on unload or
//!   fault quarantine.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use spatial_api::{ProjectionPoint, ViewerModuleDescriptor};
use spatial_viewer_sandbox::{
    CameraPose, FrameInput, KeyNavAction, LayoutBox, LogLevel, LogLine, ModuleFrameOutput,
    ModuleKey, ModuleSpec, ModuleStatus, MorphCommand, MorphStatus, OpaquePointTokens, PanelAnchor,
    PluginEvent, PointSummary, PointerButton, SampledPoint, SandboxEngine, SandboxError,
    SandboxWorker, SceneSnapshot, SurfaceFilter, SurfaceUpdate, UiNode, UiPanelSnapshot,
    UiSurfaceStyle, UiTextRole, UiTone, UiWidget, MAX_SAMPLED_POINTS, MAX_SELECTED_POINTS,
};
use spatial_viewer_ui::plugin_surfaces::MAX_PLUGIN_UI_DEPTH;
use spatial_viewer_ui::{
    plugin_hud_suspended, sanitize_plugin_text, ActivePluginTextInput, ControlInput, HudVisibility,
    PauseMenuState, PluginKeyNav, PluginKeyboardFocus, PluginLayoutBox, PluginPanelAnchor,
    PluginPanelCommand, PluginPointerButton, PluginUiEvent, PluginUiEvents, PluginUiNode,
    PluginUiPanelSpec, PluginUiSurfaceStyle, PluginUiSurfaces, PluginUiTextRole, PluginUiTone,
    PluginUiWidget, PluginsPanel, TextEntry, TextEntryTarget, UiInputCapture,
    ViewerModuleRuntimeInfo, ViewerModuleRuntimeStatus, ViewerNotices,
};

use crate::folders::BillboardHover;
use crate::manual_spacing::SelectionState;
use crate::plugins_client::PluginsClientTask;
use crate::session_stream::SessionStreamTask;
use crate::viewer_plugins::backend_bridge::PluginBackendBridge;
use crate::viewer_plugins::scene_3d::PluginScene3dState;
use crate::viewer_plugins::surface_texture::{
    PluginSurfaceFilter, PluginSurfaceKey, PluginSurfaceTextures, SurfacePixelRect,
};
use crate::{ExplorerScene, FlyCamera};

/// Minimum wall-clock spacing between camera-only `SceneChanged` broadcasts (~30 Hz).
const CAMERA_SNAPSHOT_INTERVAL: Duration = Duration::from_millis(33);
/// Camera translation change threshold (in cube units) before emitting a camera snapshot.
const CAMERA_POS_EPSILON_SQ: f32 = 1e-4;
/// Camera forward dot-product threshold before emitting a camera snapshot.
const CAMERA_ROT_DOT_THRESHOLD: f32 = 0.9995;
/// Maximum formatted log lines retained per module for Pause -> Plugins display.
const MAX_RETAINED_PANEL_LOGS: usize = 32;
/// Maximum sanitized characters kept per point/group/axis label sent to guests.
const MAX_SCENE_LABEL_CHARS: usize = 128;

struct LoadedModuleRecord {
    descriptor: ViewerModuleDescriptor,
    generation: u64,
    status: ModuleStatus,
    client_managed: bool,
    last_ui_revision: Option<u64>,
    last_scene_3d_revision: Option<u64>,
    recent_logs: Vec<String>,
    quarantine_notified: bool,
}

impl LoadedModuleRecord {
    fn can_morph(&self) -> bool {
        self.status.is_running()
            && self
                .descriptor
                .permissions
                .iter()
                .any(|permission| permission == "viewer:morph")
    }
}

#[derive(Default)]
struct OpaqueGroupTokens {
    next_id: u64,
    real_to_token: HashMap<String, String>,
}

impl OpaqueGroupTokens {
    fn token_for(&mut self, real_group_key: &str) -> String {
        if let Some(existing) = self.real_to_token.get(real_group_key) {
            return existing.clone();
        }
        self.next_id = self.next_id.saturating_add(1);
        let token = format!("grp:{}", self.next_id);
        self.real_to_token
            .insert(real_group_key.to_owned(), token.clone());
        token
    }

    fn clear(&mut self) {
        self.real_to_token.clear();
        self.next_id = 0;
    }
}

/// Main-world Bevy resource owning the sandbox worker, module registry,
/// privacy-scoped point-token table, and cached scene snapshot state.
#[derive(Resource)]
pub(crate) struct ViewerPluginsRuntime {
    worker: SandboxWorker,
    sync_mode: bool,
    point_tokens: OpaquePointTokens,
    group_tokens: OpaqueGroupTokens,
    modules: BTreeMap<ModuleKey, LoadedModuleRecord>,
    /// Monotonic `(last_ui_revision, last_scene_3d_revision)` persisted across reloads.
    monotonic_revisions: HashMap<ModuleKey, (Option<u64>, Option<u64>)>,
    cached_points_key: Option<(u64, u64, usize)>,
    cached_sampled_points: Arc<[SampledPoint]>,
    cached_bounds_cube: Option<([f32; 3], [f32; 3])>,
    scene_revision: u64,
    last_session_id: Option<String>,
    last_coord_revision: u64,
    last_folder_generation: u64,
    last_total_points: u32,
    last_hovered_id: Option<usize>,
    last_selected_ids: Vec<usize>,
    last_hud_hidden: bool,
    last_camera_pose: Option<CameraPose>,
    last_camera_sent_at: Option<Instant>,
    tracked_panel_states: HashSet<(String, String)>,
    morph_status: Arc<MorphStatus>,
    morph_commands: Vec<MorphCommand>,
    scenery: spatial_viewer_sandbox::SceneryAvailability,
    scenery_commands: Vec<spatial_viewer_sandbox::SceneryCommand>,
}

impl ViewerPluginsRuntime {
    pub(crate) fn scenery_commands(
        &mut self,
        status: spatial_viewer_sandbox::SceneryAvailability,
    ) -> Vec<spatial_viewer_sandbox::SceneryCommand> {
        self.scenery = status;
        std::mem::take(&mut self.scenery_commands)
    }

    /// Whether a running module may control the viewer's morph.
    pub(crate) fn offers_morphs(&self) -> bool {
        self.modules.values().any(LoadedModuleRecord::can_morph)
    }

    /// What modules asked of the morph since the last call.
    pub(crate) fn take_morph_commands(&mut self) -> Vec<MorphCommand> {
        std::mem::take(&mut self.morph_commands)
    }

    pub(crate) fn set_morph_status(&mut self, status: MorphStatus) {
        if *self.morph_status != status {
            self.morph_status = Arc::new(status);
        }
    }

    /// Creates a production runtime backed by a dedicated threaded [`SandboxWorker`].
    pub(crate) fn new_threaded() -> Result<Self, SandboxError> {
        let engine = Arc::new(SandboxEngine::new()?);
        let worker = SandboxWorker::spawn(engine)?;
        Ok(Self::from_worker(worker, false))
    }

    /// Creates a deterministic zero-thread runtime for headless Bevy tests.
    pub(crate) fn new_sync() -> Result<Self, SandboxError> {
        let engine = Arc::new(SandboxEngine::new()?);
        let worker = SandboxWorker::new_sync(engine);
        Ok(Self::from_worker(worker, true))
    }

    fn from_worker(worker: SandboxWorker, sync_mode: bool) -> Self {
        Self {
            worker,
            sync_mode,
            point_tokens: OpaquePointTokens::new(),
            group_tokens: OpaqueGroupTokens::default(),
            modules: BTreeMap::new(),
            monotonic_revisions: HashMap::new(),
            cached_points_key: None,
            cached_sampled_points: Arc::from([]),
            cached_bounds_cube: None,
            scene_revision: 0,
            last_session_id: None,
            last_coord_revision: 0,
            last_folder_generation: 0,
            last_total_points: 0,
            last_hovered_id: None,
            last_selected_ids: Vec::new(),
            last_hud_hidden: false,
            last_camera_pose: None,
            last_camera_sent_at: None,
            tracked_panel_states: HashSet::new(),
            morph_status: Arc::default(),
            morph_commands: Vec::new(),
            scenery: default(),
            scenery_commands: Vec::new(),
        }
    }

    /// Returns currently live `(ModuleKey -> generation)` pairs for modules that
    /// are either compiling or actively running (excludes quarantined/stopped).
    pub(crate) fn live_generations(&self) -> HashMap<ModuleKey, u64> {
        self.modules
            .iter()
            .filter(|(_, rec)| matches!(rec.status, ModuleStatus::Loading | ModuleStatus::Running))
            .map(|(key, rec)| (key.clone(), rec.generation))
            .collect()
    }

    pub(crate) fn point_tokens(&self) -> &OpaquePointTokens {
        &self.point_tokens
    }

    #[cfg(test)]
    pub(crate) fn insert_test_point_token(&mut self, real_key: &str) -> String {
        self.point_tokens.token_for(real_key)
    }

    #[cfg(test)]
    pub(crate) fn register_test_running_module(
        &mut self,
        descriptor: ViewerModuleDescriptor,
        generation: u64,
    ) -> ModuleKey {
        let key = ModuleKey::from_qualified(descriptor.qualified_id.clone());
        self.modules.insert(
            key.clone(),
            LoadedModuleRecord {
                descriptor,
                generation,
                status: ModuleStatus::Running,
                client_managed: false,
                last_ui_revision: None,
                last_scene_3d_revision: None,
                recent_logs: Vec::new(),
                quarantine_notified: false,
            },
        );
        key
    }

    /// Starts loading a verified `.wasm` module off the render thread (or
    /// immediately in sync mode).
    pub(crate) fn load_module(
        &mut self,
        descriptor: ViewerModuleDescriptor,
        wasm_bytes: Vec<u8>,
        client_managed: bool,
    ) -> ModuleKey {
        let spec = ModuleSpec::from_descriptor(&descriptor, wasm_bytes);
        let key = spec.key.clone();
        let generation = self.worker.load_module(spec);
        let status = if self.sync_mode {
            self.worker
                .module_status(&key)
                .unwrap_or(ModuleStatus::Loading)
        } else {
            ModuleStatus::Loading
        };
        let (last_ui_revision, last_scene_3d_revision) = self
            .monotonic_revisions
            .get(&key)
            .copied()
            .unwrap_or((None, None));
        self.modules.insert(
            key.clone(),
            LoadedModuleRecord {
                descriptor,
                generation,
                status,
                client_managed,
                last_ui_revision,
                last_scene_3d_revision,
                recent_logs: Vec::new(),
                quarantine_notified: false,
            },
        );
        key
    }

    /// Synchronously compiles, instantiates, and runs `init()` for a module
    /// (used by headless Bevy end-to-end tests).
    #[cfg(test)]
    pub(crate) fn load_module_sync(
        &mut self,
        descriptor: ViewerModuleDescriptor,
        wasm_bytes: Vec<u8>,
    ) -> (ModuleKey, ModuleStatus) {
        let spec = ModuleSpec::from_descriptor(&descriptor, wasm_bytes);
        let key = spec.key.clone();
        let status = self.worker.load_module_sync(spec);
        let generation = self.worker.module_generation(&key).unwrap_or(0);
        let (last_ui_revision, last_scene_3d_revision) = self
            .monotonic_revisions
            .get(&key)
            .copied()
            .unwrap_or((None, None));
        self.modules.insert(
            key.clone(),
            LoadedModuleRecord {
                descriptor,
                generation,
                status: status.clone(),
                client_managed: false,
                last_ui_revision,
                last_scene_3d_revision,
                recent_logs: Vec::new(),
                quarantine_notified: false,
            },
        );
        (key, status)
    }

    /// Unloads a module from the sandbox and drops its record from the registry.
    pub(crate) fn unload_module(&mut self, key: &ModuleKey) -> Option<ViewerModuleDescriptor> {
        self.worker.unload_module(key);
        self.modules.remove(key).map(|rec| rec.descriptor)
    }

    /// Explicitly reloads a running or quarantined module from its retained spec.
    pub(crate) fn reload_module(&mut self, key: &ModuleKey) -> bool {
        let Some(next_gen) = self.worker.reload_module_generation(key) else {
            return false;
        };
        if let Some(rec) = self.modules.get_mut(key) {
            rec.generation = next_gen;
            rec.status = if self.sync_mode {
                self.worker
                    .module_status(key)
                    .unwrap_or(ModuleStatus::Loading)
            } else {
                ModuleStatus::Loading
            };
            rec.quarantine_notified = false;
        }
        true
    }

    #[cfg(test)]
    pub(crate) fn module_status(&self, key: &ModuleKey) -> Option<&ModuleStatus> {
        self.modules.get(key).map(|rec| &rec.status)
    }

    #[cfg(test)]
    pub(crate) fn loaded_module_count(&self) -> usize {
        self.modules.len()
    }

    /// Builds a privacy-scoped `SceneSnapshot` whenever scene state changed or
    /// the camera throttle window elapsed.
    #[allow(clippy::too_many_arguments)]
    fn maybe_build_scene_snapshot(
        &mut self,
        scene: &ExplorerScene,
        session: Option<&SessionStreamTask>,
        hover: Option<&BillboardHover>,
        selection: Option<&SelectionState>,
        hud: Option<&HudVisibility>,
        camera_pose: Option<CameraPose>,
    ) -> Option<SceneSnapshot> {
        let session_id = session.and_then(SessionStreamTask::session_id);
        let session_changed = self.last_session_id.as_deref() != session_id;
        let non_session_catalog_reloaded =
            session_id.is_none() && self.last_folder_generation != scene.folder_generation;
        if session_changed || non_session_catalog_reloaded {
            self.last_session_id = session_id.map(str::to_owned);
            self.point_tokens.clear();
            self.group_tokens.clear();
            self.cached_points_key = None;
            self.cached_sampled_points = Arc::from([]);
            self.cached_bounds_cube = None;
        }

        let coord_revision = session.map_or(0, SessionStreamTask::coord_revision);
        let folder_generation = scene.folder_generation;
        let total_points =
            u32::try_from(scene.projection.total.max(scene.image_points.len())).unwrap_or(u32::MAX);
        let visible_points = u32::try_from(scene.image_points.len()).unwrap_or(u32::MAX);
        let hovered_id = hover.and_then(BillboardHover::image_id);
        let mut selected_ids: Vec<usize> = selection
            .map(|s| s.selected().collect())
            .unwrap_or_default();
        selected_ids.sort_unstable();
        let hud_hidden = hud.is_some_and(|h| h.hidden);

        let points_key = (coord_revision, folder_generation, scene.image_points.len());
        let points_changed = self.cached_points_key != Some(points_key);
        if points_changed {
            self.rebuild_sampled_points(scene);
            self.cached_points_key = Some(points_key);
        }

        let pose = camera_pose.unwrap_or_default();
        let now = Instant::now();
        let camera_moved = self
            .last_camera_pose
            .as_ref()
            .is_none_or(|prev| camera_pose_changed(prev, &pose));
        let camera_due = camera_moved
            && (self.sync_mode
                || self.last_camera_sent_at.is_none_or(|last| {
                    now.saturating_duration_since(last) >= CAMERA_SNAPSHOT_INTERVAL
                }));

        let discrete_changed = session_changed
            || points_changed
            || self.last_coord_revision != coord_revision
            || self.last_folder_generation != folder_generation
            || self.last_total_points != total_points
            || self.last_hovered_id != hovered_id
            || self.last_selected_ids != selected_ids
            || self.last_hud_hidden != hud_hidden
            || self.last_camera_pose.is_none();

        if !discrete_changed && !camera_due {
            return None;
        }

        self.scene_revision = self.scene_revision.saturating_add(1);
        self.last_coord_revision = coord_revision;
        self.last_folder_generation = folder_generation;
        self.last_total_points = total_points;
        self.last_hovered_id = hovered_id;
        self.last_selected_ids = selected_ids.clone();
        self.last_hud_hidden = hud_hidden;
        self.last_camera_pose = Some(pose.clone());
        self.last_camera_sent_at = Some(now);

        let projection_by_id: HashMap<usize, &ProjectionPoint> = scene
            .projection
            .points
            .iter()
            .map(|p| (p.image_id, p))
            .collect();

        let hovered_point =
            hovered_id.and_then(|id| self.build_point_summary(scene, &projection_by_id, id));

        let selected_count = u32::try_from(selected_ids.len()).unwrap_or(u32::MAX);
        let mut selected_points = Vec::with_capacity(selected_ids.len().min(MAX_SELECTED_POINTS));
        for id in selected_ids.into_iter().take(MAX_SELECTED_POINTS) {
            if let Some(summary) = self.build_point_summary(scene, &projection_by_id, id) {
                selected_points.push(summary);
            }
        }

        let axis_labels: Vec<Option<String>> = scene
            .projection
            .axis_labels
            .iter()
            .map(|label| {
                label
                    .as_deref()
                    .map(|raw| sanitize_plugin_text(raw, MAX_SCENE_LABEL_CHARS))
                    .filter(|s| !s.is_empty())
            })
            .collect();
        let score_label = scene
            .projection
            .score_label
            .as_deref()
            .map(|raw| sanitize_plugin_text(raw, MAX_SCENE_LABEL_CHARS))
            .filter(|s| !s.is_empty());

        Some(SceneSnapshot {
            camera: pose,
            billboard_world_size: scene.billboard_world_size.max(0.01),
            coord_revision,
            scene_revision: self.scene_revision,
            bounds_cube: self.cached_bounds_cube,
            total_points,
            visible_points,
            axis_labels,
            score_label,
            hovered_point,
            selected_points,
            selected_count,
            hud_hidden,
            sampled_points: Arc::clone(&self.cached_sampled_points),
        })
    }

    fn rebuild_sampled_points(&mut self, scene: &ExplorerScene) {
        let total = scene.image_points.len();
        if total == 0 {
            self.cached_sampled_points = Arc::from([]);
            self.cached_bounds_cube = None;
            return;
        }

        let origin = scene.folders.origin;
        let inv_cube = 1.0 / scene.billboard_world_size.max(0.01);
        let mut min_c = Vec3::splat(f32::INFINITY);
        let mut max_c = Vec3::splat(f32::NEG_INFINITY);

        for point in &scene.image_points {
            let cube = (point.position - origin) * inv_cube;
            if cube.is_finite() {
                min_c = min_c.min(cube);
                max_c = max_c.max(cube);
            }
        }
        self.cached_bounds_cube = if min_c.is_finite() && max_c.is_finite() {
            Some((min_c.to_array(), max_c.to_array()))
        } else {
            None
        };

        let sample_count = total.min(MAX_SAMPLED_POINTS);
        let mut sampled = Vec::with_capacity(sample_count);
        for slot in 0..sample_count {
            let idx = if total <= MAX_SAMPLED_POINTS {
                slot
            } else {
                // Deterministic uniform stride across the full catalog.
                slot.saturating_mul(total) / sample_count
            };
            let point = &scene.image_points[idx];
            let cube = (point.position - origin) * inv_cube;
            if !cube.is_finite() {
                continue;
            }
            let real_key = point
                .point_key
                .as_deref()
                .map(str::to_owned)
                .unwrap_or_else(|| format!("image:{}", point.image_id));
            let opaque_token = self.point_tokens.token_for(&real_key);
            sampled.push(SampledPoint {
                point_key: opaque_token,
                position_cube: cube.to_array(),
                score: point.score.filter(|s| s.is_finite()),
            });
        }
        self.cached_sampled_points = Arc::from(sampled);
    }

    fn build_point_summary(
        &mut self,
        scene: &ExplorerScene,
        projection_by_id: &HashMap<usize, &ProjectionPoint>,
        image_id: usize,
    ) -> Option<PointSummary> {
        let bp = scene.image_points.iter().find(|p| p.image_id == image_id)?;
        let proj = projection_by_id.get(&image_id).copied();

        let real_key = bp
            .point_key
            .as_deref()
            .or_else(|| proj.and_then(|p| p.point_key.as_deref()))
            .map(str::to_owned)
            .unwrap_or_else(|| format!("image:{image_id}"));
        let opaque_token = self.point_tokens.token_for(&real_key);

        let inv_cube = 1.0 / scene.billboard_world_size.max(0.01);
        let pos_world = if bp.position.is_finite() {
            bp.position
        } else {
            Vec3::ZERO
        };
        let pos_cube = (pos_world - scene.folders.origin) * inv_cube;
        let label = privacy_safe_point_label(proj, &bp.path, image_id);
        let media_type = proj
            .map(|p| sanitize_plugin_text(&p.media_type, 32))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                if bp.is_video {
                    "video".to_owned()
                } else {
                    "image".to_owned()
                }
            });
        let width = bp
            .source_size
            .map(|s| s.x)
            .or_else(|| proj.and_then(|p| p.width));
        let height = bp
            .source_size
            .map(|s| s.y)
            .or_else(|| proj.and_then(|p| p.height));
        let group_key = proj
            .and_then(|p| p.group.as_ref())
            .filter(|g| !g.key.trim().is_empty())
            .map(|g| self.group_tokens.token_for(&g.key));
        let coordinate_labels = bp
            .coordinate_labels
            .iter()
            .map(|opt| {
                opt.as_deref()
                    .map(privacy_safe_label_fragment)
                    .filter(|s| !s.is_empty())
            })
            .collect();

        Some(PointSummary {
            point_key: opaque_token,
            label,
            media_type,
            position_cube: pos_cube.to_array(),
            position_world: pos_world.to_array(),
            width,
            height,
            score: bp.score.filter(|s| s.is_finite()),
            group_key,
            coordinate_labels,
        })
    }
}

/// Reconciles viewer modules between [`PluginsClientTask`], [`PluginsPanel`],
/// and [`ViewerPluginsRuntime`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn sync_viewer_modules_from_client(
    mut commands: Commands,
    mut runtime: ResMut<ViewerPluginsRuntime>,
    mut plugins_client: Option<ResMut<PluginsClientTask>>,
    mut plugins_panel: Option<ResMut<PluginsPanel>>,
    mut ui_surfaces: ResMut<PluginUiSurfaces>,
    mut scene_3d: ResMut<PluginScene3dState>,
    mut surface_textures: ResMut<PluginSurfaceTextures>,
    mut backend_bridge: ResMut<PluginBackendBridge>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut plugin_focus: Option<ResMut<PluginKeyboardFocus>>,
    mut active_text: Option<ResMut<ActivePluginTextInput>>,
    mut text_entry: Option<ResMut<TextEntry>>,
) {
    // 1. Honor Pause -> Plugins manual reload commands first.
    let panel_commands = plugins_panel
        .as_deref_mut()
        .map(PluginsPanel::take_commands)
        .unwrap_or_default();
    for cmd in panel_commands {
        let PluginPanelCommand::ReloadViewerModule {
            plugin_id,
            module_id,
        } = cmd;
        let matching_keys: Vec<ModuleKey> = runtime
            .modules
            .iter()
            .filter(|(_, rec)| {
                rec.descriptor.plugin_id == plugin_id && rec.descriptor.module_id == module_id
            })
            .map(|(k, _)| k.clone())
            .collect();

        if matching_keys.is_empty() {
            if let Some(client) = plugins_client.as_deref_mut() {
                client.request_viewer_module_reload(&plugin_id, &module_id);
            }
        } else {
            for key in matching_keys {
                teardown_module_surfaces(
                    key.as_str(),
                    &key,
                    &mut commands,
                    &mut ui_surfaces,
                    &mut scene_3d,
                    &mut surface_textures,
                    &mut backend_bridge,
                    &mut meshes,
                    &mut materials,
                    &mut images,
                    plugin_focus.as_deref_mut(),
                    active_text.as_deref_mut(),
                    text_entry.as_deref_mut(),
                );
                let reloaded = runtime.reload_module(&key);
                if reloaded {
                    if let Some(panel) = plugins_panel.as_deref_mut() {
                        panel.set_viewer_module_state(
                            plugin_id.clone(),
                            module_id.clone(),
                            ViewerModuleRuntimeInfo {
                                status: ViewerModuleRuntimeStatus::Compiling,
                                fault_detail: None,
                                recent_logs: Vec::new(),
                            },
                        );
                    }
                }
            }
            // Invalidate cached ETag so if the host serves a newer digest, it
            // gets picked up without redundantly reloading an identical artifact.
            if let Some(client) = plugins_client.as_deref_mut() {
                client.invalidate_viewer_modules();
            }
        }
    }

    let Some(client) = plugins_client.as_deref_mut() else {
        return;
    };

    // 2. If viewer plugins are unsupported or disconnected, tear down all
    //    host-managed modules cleanly.
    if !client.viewer_plugins_supported() {
        let to_remove: Vec<ModuleKey> = runtime
            .modules
            .iter()
            .filter(|(_, rec)| rec.client_managed)
            .map(|(k, _)| k.clone())
            .collect();
        for key in to_remove {
            if let Some(desc) = runtime.unload_module(&key) {
                teardown_module_surfaces(
                    key.as_str(),
                    &key,
                    &mut commands,
                    &mut ui_surfaces,
                    &mut scene_3d,
                    &mut surface_textures,
                    &mut backend_bridge,
                    &mut meshes,
                    &mut materials,
                    &mut images,
                    plugin_focus.as_deref_mut(),
                    active_text.as_deref_mut(),
                    text_entry.as_deref_mut(),
                );
                if let Some(panel) = plugins_panel.as_deref_mut() {
                    panel.set_viewer_module_state(
                        desc.plugin_id,
                        desc.module_id,
                        ViewerModuleRuntimeInfo {
                            status: ViewerModuleRuntimeStatus::Disabled,
                            fault_detail: None,
                            recent_logs: Vec::new(),
                        },
                    );
                }
            }
        }
        return;
    }

    // 3. Unload any host-managed module no longer advertised by the host.
    let active_descriptors = client.viewer_module_descriptors().to_vec();
    let active_ids: HashSet<String> = active_descriptors
        .iter()
        .map(|d| d.qualified_id.clone())
        .collect();
    let stale_keys: Vec<ModuleKey> = runtime
        .modules
        .iter()
        .filter(|(key, rec)| rec.client_managed && !active_ids.contains(key.as_str()))
        .map(|(k, _)| k.clone())
        .collect();
    for key in stale_keys {
        if let Some(desc) = runtime.unload_module(&key) {
            teardown_module_surfaces(
                key.as_str(),
                &key,
                &mut commands,
                &mut ui_surfaces,
                &mut scene_3d,
                &mut surface_textures,
                &mut backend_bridge,
                &mut meshes,
                &mut materials,
                &mut images,
                plugin_focus.as_deref_mut(),
                active_text.as_deref_mut(),
                text_entry.as_deref_mut(),
            );
            if let Some(panel) = plugins_panel.as_deref_mut() {
                panel.set_viewer_module_state(
                    desc.plugin_id,
                    desc.module_id,
                    ViewerModuleRuntimeInfo {
                        status: ViewerModuleRuntimeStatus::Disabled,
                        fault_detail: None,
                        recent_logs: Vec::new(),
                    },
                );
            }
        }
    }

    // 4. Report host-side validation errors and download/digest failures into
    //    Pause -> Plugins so broken modules never fail silently.
    let artifact_errors = client.viewer_artifact_errors();
    let host_errors = client.viewer_module_errors().to_vec();
    if let Some(panel) = plugins_panel.as_deref_mut() {
        let mut current_panel_keys = HashSet::new();
        for err in &host_errors {
            let pair = (err.plugin_id.clone(), err.module_id.clone());
            current_panel_keys.insert(pair);
            panel.set_viewer_module_state(
                err.plugin_id.clone(),
                err.module_id.clone(),
                ViewerModuleRuntimeInfo {
                    status: ViewerModuleRuntimeStatus::Quarantined,
                    fault_detail: Some(sanitize_plugin_text(&err.message, 180)),
                    recent_logs: Vec::new(),
                },
            );
        }
        for desc in &active_descriptors {
            let key = ModuleKey::from_qualified(desc.qualified_id.clone());
            let pair = (desc.plugin_id.clone(), desc.module_id.clone());
            current_panel_keys.insert(pair);
            if let Some(err) = artifact_errors.get(&desc.qualified_id) {
                panel.set_viewer_module_state(
                    desc.plugin_id.clone(),
                    desc.module_id.clone(),
                    ViewerModuleRuntimeInfo {
                        status: ViewerModuleRuntimeStatus::Quarantined,
                        fault_detail: Some(sanitize_plugin_text(err, 180)),
                        recent_logs: Vec::new(),
                    },
                );
            } else if !runtime.modules.contains_key(&key) {
                panel.set_viewer_module_state(
                    desc.plugin_id.clone(),
                    desc.module_id.clone(),
                    ViewerModuleRuntimeInfo {
                        status: ViewerModuleRuntimeStatus::Compiling,
                        fault_detail: None,
                        recent_logs: Vec::new(),
                    },
                );
            }
        }
        for stale_pair in runtime
            .tracked_panel_states
            .difference(&current_panel_keys)
            .cloned()
            .collect::<Vec<_>>()
        {
            let still_loaded = runtime.modules.values().any(|rec| {
                rec.descriptor.plugin_id == stale_pair.0 && rec.descriptor.module_id == stale_pair.1
            });
            if !still_loaded {
                panel.set_viewer_module_state(
                    stale_pair.0,
                    stale_pair.1,
                    ViewerModuleRuntimeInfo {
                        status: ViewerModuleRuntimeStatus::Disabled,
                        fault_detail: None,
                        recent_logs: Vec::new(),
                    },
                );
            }
        }
        runtime.tracked_panel_states = current_panel_keys;
    }

    // 5. Load newly verified `.wasm` artifacts into the sandbox worker.
    let ready_artifacts = client.take_ready_viewer_artifacts();
    for (descriptor, wasm_bytes) in ready_artifacts {
        let key = ModuleKey::from_qualified(descriptor.qualified_id.clone());
        // Always tear down any prior surfaces, 3D primitives, focus, and pending
        // backend calls before hot-reloading a new artifact for `key`.
        teardown_module_surfaces(
            key.as_str(),
            &key,
            &mut commands,
            &mut ui_surfaces,
            &mut scene_3d,
            &mut surface_textures,
            &mut backend_bridge,
            &mut meshes,
            &mut materials,
            &mut images,
            plugin_focus.as_deref_mut(),
            active_text.as_deref_mut(),
            text_entry.as_deref_mut(),
        );
        let plugin_id = descriptor.plugin_id.clone();
        let module_id = descriptor.module_id.clone();
        runtime.load_module(descriptor, wasm_bytes, true);
        if let Some(panel) = plugins_panel.as_deref_mut() {
            panel.set_viewer_module_state(
                plugin_id,
                module_id,
                ViewerModuleRuntimeInfo {
                    status: ViewerModuleRuntimeStatus::Compiling,
                    fault_detail: None,
                    recent_logs: Vec::new(),
                },
            );
        }
    }
}

/// Read-only scene, camera, and suspension state sampled by [`dispatch_sandbox_frame`].
#[derive(SystemParam)]
pub(crate) struct SandboxDispatchScene<'w, 's> {
    scene: Option<Res<'w, ExplorerScene>>,
    session: Option<Res<'w, SessionStreamTask>>,
    hover: Option<Res<'w, BillboardHover>>,
    selection: Option<Res<'w, SelectionState>>,
    hud: Option<Res<'w, HudVisibility>>,
    pause_menu: Option<Res<'w, PauseMenuState>>,
    ui_capture: Option<Res<'w, UiInputCapture>>,
    camera_query: Query<'w, 's, (&'static Transform, &'static Projection), With<FlyCamera>>,
    windows: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
}

/// Feeds scene snapshots, Surface A UI events, 3D primitive events, focused
/// keyboard navigation actions, and backend replies into [`SandboxWorker`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_sandbox_frame(
    mut runtime: ResMut<ViewerPluginsRuntime>,
    time: Res<Time>,
    ctx: SandboxDispatchScene,
    mut ui_events: ResMut<PluginUiEvents>,
    mut scene_3d: ResMut<PluginScene3dState>,
    mut backend_bridge: ResMut<PluginBackendBridge>,
    plugin_focus: Option<Res<PluginKeyboardFocus>>,
    active_text: Option<Res<ActivePluginTextInput>>,
    control_input: ControlInput,
) {
    let live_generations = runtime.live_generations();

    if runtime.modules.is_empty() {
        let _ = ui_events.drain();
        let _ = scene_3d.drain_events();
        let _ = backend_bridge.drain_replies(&live_generations);
        return;
    }

    let suspended = plugin_hud_suspended(
        ctx.pause_menu.as_deref(),
        ctx.ui_capture.as_deref(),
        ctx.hud.as_deref(),
    );
    let mut input = FrameInput::new(time.delta_secs());

    // 1. Privacy-scoped scene snapshot (throttled for camera motion).
    if let Some(scene) = ctx.scene.as_deref() {
        let camera_pose = build_camera_pose(scene, &ctx.camera_query, &ctx.windows);
        if let Some(snapshot) = runtime.maybe_build_scene_snapshot(
            scene,
            ctx.session.as_deref(),
            ctx.hover.as_deref(),
            ctx.selection.as_deref(),
            ctx.hud.as_deref(),
            camera_pose,
        ) {
            input.scene = Some(snapshot);
        }
    }

    // 2. Surface A UI interaction events (when suspended, allow only blur/leave/hover-exit cleanup).
    for ui_event in ui_events.drain() {
        if suspended && !is_suspension_cleanup_ui_event(&ui_event) {
            continue;
        }
        if let Some((key, ev)) = translate_ui_event(ui_event) {
            input.push_event(key, ev);
        }
    }

    // 3. Surface A 3D scene primitive events (when suspended, allow only hover-exit / final drag cleanup).
    for (module_key, ev) in scene_3d.drain_events() {
        if suspended && !is_suspension_cleanup_scene_event(&ev) {
            continue;
        }
        input.push_event(module_key, ev);
    }

    // 4. Generation-verified async HTTP proxy & backend action replies.
    for (key, ev) in backend_bridge.drain_replies(&live_generations) {
        input.push_event(key, ev);
    }

    // 5. Focused plugin keyboard navigation actions (only outside text entry).
    let text_editing_active = active_text
        .as_deref()
        .is_some_and(|active| active.0.is_some());
    if !suspended && !text_editing_active {
        if let Some(holder) = plugin_focus
            .as_deref()
            .and_then(|focus| focus.holder.as_deref())
        {
            let key = ModuleKey::from_qualified(holder);
            for nav in control_input.plugin_key_nav() {
                input.push_event(key.clone(), PluginEvent::KeyNav(map_key_nav(nav)));
            }
        }
    }

    input.morph = runtime.morph_status.clone();
    input.scenery = runtime.scenery;
    runtime.worker.dispatch_frame(input);
}

/// Non-blockingly drains [`ModuleFrameOutput`] from [`SandboxWorker`] and
/// applies Surface B pixel uploads, Surface A UI panels, Surface A 3D scene
/// primitives, backend calls, camera focus, toasts, and teardown/quarantine.
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_and_apply_sandbox_outputs(
    mut commands: Commands,
    mut runtime: ResMut<ViewerPluginsRuntime>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut surface_textures: ResMut<PluginSurfaceTextures>,
    mut ui_surfaces: ResMut<PluginUiSurfaces>,
    mut scene_3d: ResMut<PluginScene3dState>,
    mut backend_bridge: ResMut<PluginBackendBridge>,
    mut plugins_panel: Option<ResMut<PluginsPanel>>,
    mut notices: Option<ResMut<ViewerNotices>>,
    mut plugin_focus: Option<ResMut<PluginKeyboardFocus>>,
    mut active_text: Option<ResMut<ActivePluginTextInput>>,
    mut text_entry: Option<ResMut<TextEntry>>,
) {
    let outputs = runtime.worker.try_collect_frame();
    for output in outputs {
        apply_module_frame_output(
            output,
            &mut commands,
            &mut runtime,
            &mut meshes,
            &mut materials,
            &mut images,
            &mut surface_textures,
            &mut ui_surfaces,
            &mut scene_3d,
            &mut backend_bridge,
            plugins_panel.as_deref_mut(),
            notices.as_deref_mut(),
            plugin_focus.as_deref_mut(),
            active_text.as_deref_mut(),
            text_entry.as_deref_mut(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_module_frame_output(
    output: ModuleFrameOutput,
    commands: &mut Commands,
    runtime: &mut ViewerPluginsRuntime,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    images: &mut Assets<Image>,
    surface_textures: &mut PluginSurfaceTextures,
    ui_surfaces: &mut PluginUiSurfaces,
    scene_3d: &mut PluginScene3dState,
    backend_bridge: &mut PluginBackendBridge,
    plugins_panel: Option<&mut PluginsPanel>,
    notices: Option<&mut ViewerNotices>,
    plugin_focus: Option<&mut PluginKeyboardFocus>,
    active_text: Option<&mut ActivePluginTextInput>,
    text_entry: Option<&mut TextEntry>,
) {
    let key = output.key.clone();
    let module_key_str = key.as_str().to_owned();

    // Handle teardown for a module that was already unloaded from `runtime.modules`.
    let Some(rec) = runtime.modules.get_mut(&key) else {
        teardown_module_surfaces(
            &module_key_str,
            &key,
            commands,
            ui_surfaces,
            scene_3d,
            surface_textures,
            backend_bridge,
            meshes,
            materials,
            images,
            plugin_focus,
            active_text,
            text_entry,
        );
        return;
    };

    // Ignore stale outputs emitted by an earlier superseded load/reload generation.
    if output.generation != rec.generation {
        return;
    }

    // Append bounded log lines for Pause -> Plugins diagnostics.
    append_logs(&mut rec.recent_logs, &output.logs);
    let prev_status = rec.status.clone();
    rec.status = output.status.clone();

    // Non-running states (Quarantined, Stopped, Loading teardown): tear down all
    // surfaces and pending backend calls immediately.
    if !output.status.is_running() {
        teardown_module_surfaces(
            &module_key_str,
            &key,
            commands,
            ui_surfaces,
            scene_3d,
            surface_textures,
            backend_bridge,
            meshes,
            materials,
            images,
            plugin_focus,
            active_text,
            text_entry,
        );

        let (panel_status, fault_detail) = match &output.status {
            ModuleStatus::Loading => (ViewerModuleRuntimeStatus::Compiling, None),
            ModuleStatus::Stopped => (ViewerModuleRuntimeStatus::Disabled, None),
            ModuleStatus::Quarantined(fault) => {
                let clean_msg = sanitize_plugin_text(&fault.message, 180);
                let detail = format!("{:?}: {clean_msg}", fault.kind);
                if !rec.quarantine_notified {
                    rec.quarantine_notified = true;
                    if let Some(notices) = notices {
                        let clean_alias = sanitize_plugin_text(&rec.descriptor.plugin_alias, 32);
                        notices.post(format!(
                            "Plugin \u{00b7} {clean_alias} quarantined ({:?}) \u{2014} reload in Pause \u{2192} Plugins",
                            fault.kind
                        ));
                    }
                }
                (ViewerModuleRuntimeStatus::Quarantined, Some(detail))
            }
            ModuleStatus::Running => (ViewerModuleRuntimeStatus::Loaded, None),
        };

        if let Some(panel) = plugins_panel {
            panel.set_viewer_module_state(
                rec.descriptor.plugin_id.clone(),
                rec.descriptor.module_id.clone(),
                ViewerModuleRuntimeInfo {
                    status: panel_status,
                    fault_detail,
                    recent_logs: rec.recent_logs.clone(),
                },
            );
        }
        return;
    }

    // Running state: update Pause -> Plugins when transitioning into Running or
    // when new log lines arrive.
    if !prev_status.is_running() || !output.logs.is_empty() {
        rec.quarantine_notified = false;
        if let Some(panel) = plugins_panel {
            panel.set_viewer_module_state(
                rec.descriptor.plugin_id.clone(),
                rec.descriptor.module_id.clone(),
                ViewerModuleRuntimeInfo {
                    status: ViewerModuleRuntimeStatus::Loaded,
                    fault_detail: None,
                    recent_logs: rec.recent_logs.clone(),
                },
            );
        }
    }

    let descriptor = rec.descriptor.clone();
    let generation = rec.generation;

    // 1. Apply Surface B pixel updates BEFORE UI/3D so newly created/resized
    //    handles are immediately resolved by `PixelCanvas` and 3D `Quad`.
    for update in output.surfaces {
        apply_surface_update(
            &module_key_str,
            update,
            images,
            materials,
            surface_textures,
            ui_surfaces,
            scene_3d,
        );
    }

    // 2. Apply Surface A retained HUD UI snapshot.
    if let Some(ui_snapshot) = output.ui {
        if rec
            .last_ui_revision
            .is_none_or(|prev| ui_snapshot.revision > prev)
        {
            rec.last_ui_revision = Some(ui_snapshot.revision);
            runtime
                .monotonic_revisions
                .entry(key.clone())
                .or_insert((None, None))
                .0 = Some(ui_snapshot.revision);
            match translate_ui_panel_snapshot(
                &module_key_str,
                &descriptor.plugin_alias,
                &ui_snapshot,
                surface_textures,
            ) {
                Some(panel_spec) => ui_surfaces.upsert_panel(panel_spec),
                None => {
                    ui_surfaces.remove_panel(&module_key_str);
                }
            }
        }
    }

    // 3. Apply Surface A 3D scene primitive snapshot.
    if let Some(scene_snapshot) = output.scene_3d {
        if rec
            .last_scene_3d_revision
            .is_none_or(|prev| scene_snapshot.revision > prev)
        {
            rec.last_scene_3d_revision = Some(scene_snapshot.revision);
            runtime
                .monotonic_revisions
                .entry(key.clone())
                .or_insert((None, None))
                .1 = Some(scene_snapshot.revision);
            scene_3d.apply_snapshot(&module_key_str, scene_snapshot);
        }
    }

    // 4. Forward scoped backend calls, click-gated camera focus, and toasts.
    for call in output.backend_calls {
        backend_bridge.enqueue_call(key.clone(), generation, descriptor.clone(), call);
    }
    if let Some(focus) = output.camera_focus {
        backend_bridge.enqueue_camera_focus(focus);
    }
    runtime.morph_commands.extend(output.morph_commands);
    runtime.scenery_commands.extend(output.scenery_commands);
    for toast in output.toasts {
        backend_bridge.enqueue_toast(descriptor.plugin_alias.clone(), toast);
    }
}

fn apply_surface_update(
    module_key: &str,
    update: SurfaceUpdate,
    images: &Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
    surface_textures: &mut PluginSurfaceTextures,
    ui_surfaces: &mut PluginUiSurfaces,
    scene_3d: &mut PluginScene3dState,
) {
    match update {
        SurfaceUpdate::Create {
            surface_id,
            width,
            height,
            filter,
        } => {
            let key = PluginSurfaceKey::new(module_key, surface_id);
            let mapped_filter = match filter {
                SurfaceFilter::Linear => PluginSurfaceFilter::Linear,
                SurfaceFilter::Nearest => PluginSurfaceFilter::Nearest,
            };
            match surface_textures.create_surface(images, key, width, height, mapped_filter) {
                Ok(handle) => {
                    ui_surfaces.update_surface_image(module_key, surface_id, handle.clone());
                    scene_3d.notify_surface_handle_changed(
                        module_key,
                        surface_id,
                        Some(handle),
                        materials,
                    );
                }
                Err(err) => {
                    warn!(
                        module = module_key,
                        surface_id,
                        width,
                        height,
                        error = %err,
                        "plugin Surface B create rejected"
                    );
                }
            }
        }
        SurfaceUpdate::Resize {
            surface_id,
            width,
            height,
        } => {
            let key = PluginSurfaceKey::new(module_key, surface_id);
            match surface_textures.resize_surface(images, &key, width, height) {
                Ok(new_handle) => {
                    ui_surfaces.update_surface_image(module_key, surface_id, new_handle.clone());
                    scene_3d.notify_surface_handle_changed(
                        module_key,
                        surface_id,
                        Some(new_handle),
                        materials,
                    );
                }
                Err(err) => {
                    warn!(
                        module = module_key,
                        surface_id,
                        width,
                        height,
                        error = %err,
                        "plugin Surface B resize rejected"
                    );
                }
            }
        }
        SurfaceUpdate::DirtyRect {
            surface_id,
            rect,
            rgba,
        } => {
            let key = PluginSurfaceKey::new(module_key, surface_id);
            let px_rect = SurfacePixelRect::new(rect.x, rect.y, rect.width, rect.height);
            if let Err(err) = surface_textures.update_surface(&key, px_rect, &rgba) {
                warn!(
                    module = module_key,
                    surface_id,
                    error = %err,
                    "plugin Surface B dirty-rect upload rejected"
                );
            }
        }
        SurfaceUpdate::Destroy { surface_id } => {
            let key = PluginSurfaceKey::new(module_key, surface_id);
            if surface_textures.destroy_surface(&key) {
                ui_surfaces.update_surface_image(module_key, surface_id, Handle::default());
                scene_3d.notify_surface_handle_changed(module_key, surface_id, None, materials);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn teardown_module_surfaces(
    module_key_str: &str,
    module_key: &ModuleKey,
    commands: &mut Commands,
    ui_surfaces: &mut PluginUiSurfaces,
    scene_3d: &mut PluginScene3dState,
    surface_textures: &mut PluginSurfaceTextures,
    backend_bridge: &mut PluginBackendBridge,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    images: &mut Assets<Image>,
    plugin_focus: Option<&mut PluginKeyboardFocus>,
    active_text: Option<&mut ActivePluginTextInput>,
    text_entry: Option<&mut TextEntry>,
) {
    ui_surfaces.remove_panel(module_key_str);
    scene_3d.clear_module(module_key_str, commands, meshes, materials, images);
    surface_textures.destroy_module_surfaces(module_key_str);
    backend_bridge.cancel_module(module_key);
    if let Some(focus) = plugin_focus {
        if focus.holder.as_deref() == Some(module_key_str) {
            focus.holder = None;
        }
    }
    if let Some(active) = active_text {
        let owns_text = active
            .0
            .as_ref()
            .is_some_and(|(owner, _)| owner == module_key_str);
        if owns_text {
            active.0 = None;
            if let Some(entry) = text_entry {
                if entry.editing() == Some(TextEntryTarget::PluginSurface) {
                    entry.cancel();
                }
            }
        }
    }
}

fn append_logs(dst: &mut Vec<String>, lines: &[LogLine]) {
    for line in lines {
        let prefix = match line.level {
            LogLevel::Debug => "DEBUG",
            LogLevel::Info => "INFO",
            LogLevel::Warn => "WARN",
            LogLevel::Error => "ERROR",
        };
        let clean = sanitize_plugin_text(&line.message, 160);
        if clean.is_empty() {
            continue;
        }
        if dst.len() >= MAX_RETAINED_PANEL_LOGS {
            dst.remove(0);
        }
        dst.push(format!("[{prefix}] {clean}"));
    }
}

// ---------------------------------------------------------------------------
// Surface A UI Snapshot Translation
// ---------------------------------------------------------------------------

pub(crate) fn translate_ui_panel_snapshot(
    module_key: &str,
    plugin_alias: &str,
    snapshot: &UiPanelSnapshot,
    surface_textures: &PluginSurfaceTextures,
) -> Option<PluginUiPanelSpec> {
    let panel = snapshot.panel.as_ref()?;

    let mut children_by_parent: HashMap<Option<u32>, Vec<&UiNode>> = HashMap::new();
    for node in snapshot.nodes.values() {
        let parent_key = node.parent.filter(|pid| snapshot.nodes.contains_key(pid));
        children_by_parent.entry(parent_key).or_default().push(node);
    }
    for siblings in children_by_parent.values_mut() {
        siblings.sort_by_key(|n| (n.order, n.id));
    }

    let mut visited = HashSet::new();
    let root_nodes: Vec<PluginUiNode> = children_by_parent
        .get(&None)
        .map(|roots| {
            roots
                .iter()
                .filter_map(|node| {
                    build_ui_node(
                        module_key,
                        node,
                        &children_by_parent,
                        surface_textures,
                        &mut visited,
                        0,
                    )
                })
                .collect()
        })
        .unwrap_or_default();

    let root = if root_nodes.len() == 1 {
        root_nodes.into_iter().next().expect("single root")
    } else {
        PluginUiNode::new(
            "root",
            PluginUiWidget::Column {
                layout: PluginLayoutBox::default(),
                children: root_nodes,
            },
        )
    };

    Some(PluginUiPanelSpec {
        module_key: module_key.to_owned(),
        plugin_alias: plugin_alias.to_owned(),
        title: panel.title.clone(),
        anchor: map_panel_anchor(panel.anchor),
        max_size: Vec2::new(panel.width_px, panel.max_height_px),
        collapsible: panel.collapsible,
        expanded: panel.expanded,
        visible: panel.visible,
        root,
    })
}

fn build_ui_node(
    module_key: &str,
    node: &UiNode,
    children_by_parent: &HashMap<Option<u32>, Vec<&UiNode>>,
    surface_textures: &PluginSurfaceTextures,
    visited: &mut HashSet<u32>,
    depth: usize,
) -> Option<PluginUiNode> {
    if depth >= MAX_PLUGIN_UI_DEPTH || !visited.insert(node.id) {
        return None;
    }

    let mut build_children = || -> Vec<PluginUiNode> {
        children_by_parent
            .get(&Some(node.id))
            .map(|kids| {
                kids.iter()
                    .filter_map(|child| {
                        build_ui_node(
                            module_key,
                            child,
                            children_by_parent,
                            surface_textures,
                            visited,
                            depth + 1,
                        )
                    })
                    .collect()
            })
            .unwrap_or_default()
    };

    let widget = match &node.widget {
        UiWidget::Column(layout) => PluginUiWidget::Column {
            layout: map_layout_box(*layout),
            children: build_children(),
        },
        UiWidget::Row(layout) => PluginUiWidget::Row {
            layout: map_layout_box(*layout),
            children: build_children(),
        },
        UiWidget::Card { style, layout } => PluginUiWidget::Card {
            style: map_surface_style(*style),
            layout: map_layout_box(*layout),
            children: build_children(),
        },
        UiWidget::Text { text, role, tone } => PluginUiWidget::Text {
            text: text.clone(),
            role: map_text_role(*role),
            tone: map_ui_tone(*tone),
        },
        UiWidget::Badge { text, tone } => PluginUiWidget::Badge {
            text: text.clone(),
            tone: map_ui_tone(*tone),
        },
        UiWidget::Stat { label, value, tone } => PluginUiWidget::Stat {
            label: label.clone(),
            value: value.clone(),
            tone: map_ui_tone(*tone),
        },
        UiWidget::Button {
            label,
            tone,
            enabled,
            active,
        } => PluginUiWidget::Button {
            label: label.clone(),
            tone: map_ui_tone(*tone),
            enabled: *enabled,
            active: *active,
        },
        UiWidget::Toggle {
            label,
            checked,
            enabled,
        } => PluginUiWidget::Toggle {
            label: label.clone(),
            checked: *checked,
            enabled: *enabled,
        },
        UiWidget::Slider {
            label,
            value,
            min,
            max,
            step,
            unit,
            enabled,
        } => PluginUiWidget::Slider {
            label: label.clone(),
            value: *value,
            min: *min,
            max: *max,
            step: *step,
            unit: unit.clone(),
            enabled: *enabled,
        },
        UiWidget::Select {
            label,
            options,
            selected,
            enabled,
        } => PluginUiWidget::Select {
            label: label.clone(),
            options: options.clone(),
            selected: *selected,
            enabled: *enabled,
        },
        UiWidget::TextInput {
            placeholder,
            value,
            max_len,
            enabled,
        } => PluginUiWidget::TextInput {
            placeholder: placeholder.clone(),
            value: value.clone(),
            max_len: *max_len,
            enabled: *enabled,
        },
        UiWidget::Meter {
            fraction,
            label,
            tone,
        } => PluginUiWidget::Meter {
            fraction: *fraction,
            label: label.clone(),
            tone: map_ui_tone(*tone),
        },
        UiWidget::Divider => PluginUiWidget::Divider,
        UiWidget::PixelCanvas {
            surface,
            display_width_px,
            display_height_px,
            interactive,
        } => {
            let key = PluginSurfaceKey::new(module_key, *surface);
            let image = surface_textures.handle(&key).unwrap_or_default();
            PluginUiWidget::PixelCanvas {
                surface_id: *surface,
                image,
                width: *display_width_px,
                height: *display_height_px,
                interactive: *interactive,
            }
        }
    };

    Some(PluginUiNode::new(node.id.to_string(), widget).with_visible(node.visible))
}

// ---------------------------------------------------------------------------
// Event & Enum Conversions
// ---------------------------------------------------------------------------

fn translate_ui_event(event: PluginUiEvent) -> Option<(ModuleKey, PluginEvent)> {
    match event {
        PluginUiEvent::ButtonClick {
            module_key,
            node_id,
        } => Some((
            ModuleKey::from_qualified(module_key),
            PluginEvent::UiClick(node_id.parse().ok()?),
        )),
        PluginUiEvent::ToggleChanged {
            module_key,
            node_id,
            checked,
        } => Some((
            ModuleKey::from_qualified(module_key),
            PluginEvent::UiToggle {
                node_id: node_id.parse().ok()?,
                checked,
            },
        )),
        PluginUiEvent::SliderChanged {
            module_key,
            node_id,
            value,
        } => Some((
            ModuleKey::from_qualified(module_key),
            PluginEvent::UiSlider {
                node_id: node_id.parse().ok()?,
                value,
            },
        )),
        PluginUiEvent::SelectChanged {
            module_key,
            node_id,
            selected,
        } => Some((
            ModuleKey::from_qualified(module_key),
            PluginEvent::UiSelect {
                node_id: node_id.parse().ok()?,
                selected,
            },
        )),
        PluginUiEvent::TextInputChanged {
            module_key,
            node_id,
            text,
        } => Some((
            ModuleKey::from_qualified(module_key),
            PluginEvent::UiTextChange {
                node_id: node_id.parse().ok()?,
                text,
            },
        )),
        PluginUiEvent::TextInputSubmit {
            module_key,
            node_id,
            text,
        } => Some((
            ModuleKey::from_qualified(module_key),
            PluginEvent::UiTextSubmit {
                node_id: node_id.parse().ok()?,
                text,
            },
        )),
        PluginUiEvent::NodeHover {
            module_key,
            node_id,
            hovered,
        } => Some((
            ModuleKey::from_qualified(module_key),
            PluginEvent::UiHover {
                node_id: node_id.parse().ok()?,
                hovered,
            },
        )),
        PluginUiEvent::CanvasPointerMove {
            module_key,
            surface_id,
            uv,
            ..
        } => Some((
            ModuleKey::from_qualified(module_key),
            PluginEvent::SurfacePointerMove {
                surface_id,
                pos: [uv.x.clamp(0.0, 1.0), uv.y.clamp(0.0, 1.0)],
            },
        )),
        PluginUiEvent::CanvasPointerDown {
            module_key,
            surface_id,
            uv,
            button,
            ..
        } => Some((
            ModuleKey::from_qualified(module_key),
            PluginEvent::SurfacePointerDown {
                surface_id,
                pos: [uv.x.clamp(0.0, 1.0), uv.y.clamp(0.0, 1.0)],
                button: map_pointer_button(button),
            },
        )),
        PluginUiEvent::CanvasPointerUp {
            module_key,
            surface_id,
            uv,
            button,
            paired_click,
            ..
        } => {
            if !paired_click {
                // Only paired down->up transitions on the same canvas may arm a click.
                return None;
            }
            Some((
                ModuleKey::from_qualified(module_key),
                PluginEvent::SurfacePointerUp {
                    surface_id,
                    pos: [uv.x.clamp(0.0, 1.0), uv.y.clamp(0.0, 1.0)],
                    button: map_pointer_button(button),
                },
            ))
        }
        PluginUiEvent::CanvasPointerLeave {
            module_key,
            surface_id,
            ..
        } => Some((
            ModuleKey::from_qualified(module_key),
            PluginEvent::SurfacePointerLeave { surface_id },
        )),
        PluginUiEvent::CanvasScroll {
            module_key,
            surface_id,
            uv,
            delta_y,
            ..
        } => Some((
            ModuleKey::from_qualified(module_key),
            PluginEvent::SurfaceScroll {
                surface_id,
                pos: [uv.x.clamp(0.0, 1.0), uv.y.clamp(0.0, 1.0)],
                delta_y,
            },
        )),
        PluginUiEvent::FocusChanged {
            module_key,
            node_id,
        } => Some((
            ModuleKey::from_qualified(module_key),
            PluginEvent::FocusChanged(node_id.and_then(|raw| raw.parse().ok())),
        )),
    }
}

fn map_pointer_button(button: PluginPointerButton) -> PointerButton {
    match button {
        PluginPointerButton::Primary => PointerButton::Primary,
        PluginPointerButton::Secondary => PointerButton::Secondary,
    }
}

fn map_key_nav(nav: PluginKeyNav) -> KeyNavAction {
    match nav {
        PluginKeyNav::Confirm => KeyNavAction::Confirm,
        PluginKeyNav::Cancel => KeyNavAction::Cancel,
        PluginKeyNav::StepUp => KeyNavAction::StepUp,
        PluginKeyNav::StepDown => KeyNavAction::StepDown,
        PluginKeyNav::StepLeft => KeyNavAction::StepLeft,
        PluginKeyNav::StepRight => KeyNavAction::StepRight,
        PluginKeyNav::Backspace => KeyNavAction::Backspace,
    }
}

fn map_panel_anchor(anchor: PanelAnchor) -> PluginPanelAnchor {
    match anchor {
        PanelAnchor::RightColumn => PluginPanelAnchor::RightColumn,
        PanelAnchor::LeftStack => PluginPanelAnchor::LeftStack,
        PanelAnchor::Floating => PluginPanelAnchor::Floating,
    }
}

fn map_layout_box(layout: LayoutBox) -> PluginLayoutBox {
    PluginLayoutBox {
        gap_px: layout.gap_px,
        padding_px: layout.padding_px,
        wrap: layout.wrap,
    }
}

fn map_surface_style(style: UiSurfaceStyle) -> PluginUiSurfaceStyle {
    match style {
        UiSurfaceStyle::Transparent => PluginUiSurfaceStyle::Transparent,
        UiSurfaceStyle::Chassis => PluginUiSurfaceStyle::Chassis,
        UiSurfaceStyle::Tray => PluginUiSurfaceStyle::Tray,
        UiSurfaceStyle::Sunken => PluginUiSurfaceStyle::Sunken,
        UiSurfaceStyle::Raised => PluginUiSurfaceStyle::Raised,
    }
}

fn map_text_role(role: UiTextRole) -> PluginUiTextRole {
    match role {
        UiTextRole::Body => PluginUiTextRole::Body,
        UiTextRole::Control => PluginUiTextRole::Control,
        UiTextRole::Label => PluginUiTextRole::Label,
        UiTextRole::Title => PluginUiTextRole::Title,
        UiTextRole::Display => PluginUiTextRole::Display,
        UiTextRole::Mono => PluginUiTextRole::Mono,
    }
}

fn map_ui_tone(tone: UiTone) -> PluginUiTone {
    match tone {
        UiTone::Primary => PluginUiTone::Primary,
        UiTone::Secondary => PluginUiTone::Secondary,
        UiTone::Muted => PluginUiTone::Muted,
        UiTone::Readout => PluginUiTone::Readout,
        UiTone::Header => PluginUiTone::Header,
        UiTone::Badge => PluginUiTone::Badge,
        UiTone::AccentHardware => PluginUiTone::AccentHardware,
        UiTone::AccentSearch => PluginUiTone::AccentSearch,
        UiTone::AccentMeter => PluginUiTone::AccentMeter,
        UiTone::StatusLive => PluginUiTone::StatusLive,
        UiTone::StatusInfo => PluginUiTone::StatusInfo,
        UiTone::StatusOk => PluginUiTone::StatusOk,
        UiTone::StatusWarning => PluginUiTone::StatusWarning,
        UiTone::StatusError => PluginUiTone::StatusError,
        UiTone::AxisX => PluginUiTone::AxisX,
        UiTone::AxisY => PluginUiTone::AxisY,
        UiTone::AxisZ => PluginUiTone::AxisZ,
    }
}

// ---------------------------------------------------------------------------
// Privacy-Scoped Scene Helpers
// ---------------------------------------------------------------------------

fn build_camera_pose(
    scene: &ExplorerScene,
    camera_query: &Query<(&Transform, &Projection), With<FlyCamera>>,
    windows: &Query<&Window, With<PrimaryWindow>>,
) -> Option<CameraPose> {
    let (transform, projection) = camera_query.single().ok()?;
    let inv_cube = 1.0 / scene.billboard_world_size.max(0.01);
    let pos_world = if transform.translation.is_finite() {
        transform.translation
    } else {
        Vec3::ZERO
    };
    let pos_cube = (pos_world - scene.folders.origin) * inv_cube;
    let forward = transform.forward().as_vec3();
    let up = transform.up().as_vec3();
    let fov_y_radians = match projection {
        Projection::Perspective(p) if p.fov.is_finite() && p.fov > 0.0 => p.fov,
        _ => std::f32::consts::FRAC_PI_3,
    };
    let viewport_px = windows
        .single()
        .ok()
        .map(|w| [w.width().max(1.0), w.height().max(1.0)])
        .unwrap_or([1280.0, 720.0]);
    Some(CameraPose {
        position_world: pos_world.to_array(),
        position_cube: pos_cube.to_array(),
        forward: forward.to_array(),
        up: up.to_array(),
        fov_y_radians,
        viewport_px,
    })
}

fn camera_pose_changed(prev: &CameraPose, next: &CameraPose) -> bool {
    let prev_pos = Vec3::from_array(prev.position_cube);
    let next_pos = Vec3::from_array(next.position_cube);
    if prev_pos.distance_squared(next_pos) > CAMERA_POS_EPSILON_SQ {
        return true;
    }
    let prev_fwd = Vec3::from_array(prev.forward).normalize_or_zero();
    let next_fwd = Vec3::from_array(next.forward).normalize_or_zero();
    if prev_fwd.dot(next_fwd) < CAMERA_ROT_DOT_THRESHOLD {
        return true;
    }
    (prev.fov_y_radians - next.fov_y_radians).abs() > 1e-3
        || (prev.viewport_px[0] - next.viewport_px[0]).abs() > 1.0
        || (prev.viewport_px[1] - next.viewport_px[1]).abs() > 1.0
}

fn is_suspension_cleanup_ui_event(event: &PluginUiEvent) -> bool {
    matches!(
        event,
        PluginUiEvent::FocusChanged { node_id: None, .. }
            | PluginUiEvent::NodeHover { hovered: false, .. }
            | PluginUiEvent::CanvasPointerLeave { .. }
    )
}

fn is_suspension_cleanup_scene_event(event: &PluginEvent) -> bool {
    matches!(
        event,
        PluginEvent::ScenePrimHover { hovered: false, .. }
            | PluginEvent::ScenePrimDrag { is_final: true, .. }
    )
}

/// Extracts a privacy-safe display label (never exposing raw OS directory paths or URIs).
fn privacy_safe_point_label(
    proj: Option<&ProjectionPoint>,
    raw_path: &str,
    image_id: usize,
) -> String {
    if let Some(face_label) = proj.and_then(|p| p.face_label.as_deref()) {
        let clean = privacy_safe_label_fragment(face_label);
        if !clean.is_empty() {
            return clean;
        }
    }
    let clean = privacy_safe_label_fragment(raw_path);
    if clean.is_empty() {
        format!("item-{image_id}")
    } else {
        clean
    }
}

/// Strips `scheme://...` URIs (authority, credentials, host, query, fragment),
/// `file:`, `~/` / `~\`, Windows drive letters, and any path separators (`/` / `\`)
/// down to a single privacy-safe display token.
pub(crate) fn privacy_safe_label_fragment(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    // 1. Handle `<scheme>://...` URIs: strip authority/credentials/host and query/fragment,
    //    keeping only the last non-empty path segment (or empty if there is no path segment).
    if let Some((scheme, rest)) = trimmed.split_once("://") {
        let valid_scheme = !scheme.is_empty()
            && scheme
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'));
        if valid_scheme {
            let without_qf = rest.split(['?', '#']).next().unwrap_or("");
            let path_part = without_qf.split_once('/').map(|(_, p)| p).unwrap_or("");
            let leaf = extract_basename_only(path_part);
            return sanitize_plugin_text(leaf, MAX_SCENE_LABEL_CHARS);
        }
    }

    // 2. Handle `file:...` URIs without `//` (e.g. `file:/private/a.png` or `file:C:\a.png`).
    let mut candidate = match trimmed.split_at_checked(5) {
        Some((scheme, path)) if scheme.eq_ignore_ascii_case("file:") => {
            path.split(['?', '#']).next().unwrap_or("")
        }
        _ => trimmed,
    };

    // 3. Strip home-directory tilde prefixes (`~/` or `~\`) and Windows drive letters (`C:`).
    if let Some(stripped) = candidate
        .strip_prefix("~/")
        .or_else(|| candidate.strip_prefix("~\\"))
    {
        candidate = stripped;
    }
    candidate = strip_windows_drive_prefix(candidate);

    // 4. Reduce any path containing `/` or `\` to its final non-traversal segment.
    let leaf = if candidate.contains(['/', '\\']) {
        extract_basename_only(candidate)
    } else if matches!(candidate, "." | "..") {
        ""
    } else {
        candidate
    };
    sanitize_plugin_text(strip_windows_drive_prefix(leaf), MAX_SCENE_LABEL_CHARS)
}

fn strip_windows_drive_prefix(raw: &str) -> &str {
    let bytes = raw.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        &raw[2..]
    } else {
        raw
    }
}

fn extract_basename_only(raw: &str) -> &str {
    raw.split(['/', '\\'])
        .rev()
        .find(|seg| !seg.is_empty() && !matches!(*seg, "." | ".."))
        .unwrap_or("")
}

// ---------------------------------------------------------------------------
// Headless Bevy End-to-End Tests Against Real Checked-In Bundled `.wasm` Files
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::path::Path;

    use spatial_api::{
        PluginRuntimeKind, PointStatus, ProjectionPage, ProjectionPoint, SpatialApiClient,
        ViewerHttpRoute, ViewerModuleDescriptor, ViewerModuleLimits, ViewerSurfaceKind,
    };
    use spatial_geometry::Bounds3;
    use spatial_viewer_sandbox::{BackendCall, HttpMethod};
    use spatial_viewer_ui::{HudVisibility, PauseMenuState, PluginSurfacesPlugin};

    use super::*;
    use crate::fit_view::CameraFlight;
    use crate::folders::FolderScene;
    use crate::image_loading::BillboardPoint;
    use crate::viewer_plugins::scene_3d::{PluginScene3dEntity, PluginScene3dState};
    use crate::viewer_plugins::ViewerPluginsPlugin;

    fn bundled_wasm_bytes(rel_path: &str) -> Vec<u8> {
        let full = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel_path);
        std::fs::read(&full).unwrap_or_else(|err| {
            panic!(
                "failed to read bundled wasm artifact {}: {err}",
                full.display()
            )
        })
    }

    fn minimap_descriptor() -> ViewerModuleDescriptor {
        ViewerModuleDescriptor {
            plugin_id: "builtin:spatial-minimap".to_owned(),
            plugin_alias: "spatial-minimap".to_owned(),
            plugin_name: "Spatial Minimap".to_owned(),
            plugin_version: "0.1.0".to_owned(),
            plugin_runtime: PluginRuntimeKind::Wasm,
            module_id: "minimap".to_owned(),
            qualified_id: "spatial-minimap::minimap".to_owned(),
            label: "Spatial Minimap".to_owned(),
            description: "Interactive 2D spatial density radar".to_owned(),
            wit_world: spatial_viewer_sandbox::SUPPORTED_WIT_WORLD.to_owned(),
            sha256: "853d6d676d7c3a61fec73064f4b7a18e502b33516c0b3bc1390f90a0e06d4cbf".to_owned(),
            byte_len: 0,
            surfaces: vec![
                ViewerSurfaceKind::Ui,
                ViewerSurfaceKind::Scene3d,
                ViewerSurfaceKind::PixelBuffer,
            ],
            permissions: vec![
                "viewer:ui".to_owned(),
                "viewer:scene_3d".to_owned(),
                "viewer:pixel_buffer".to_owned(),
                "viewer:scene_read".to_owned(),
                "viewer:input".to_owned(),
            ],
            limits: ViewerModuleLimits {
                max_memory_mib: 16,
                max_fuel_per_frame: 2_000_000,
                max_init_fuel: 50_000_000,
                max_ui_nodes: 128,
                max_scene_primitives: 256,
                max_pixel_buffers: 1,
                max_pixel_width: 256,
                max_pixel_height: 256,
                max_pixel_bytes_total: 1_048_576,
                max_tick_hz: 30,
            },
            default_visible: true,
            config_rev: 1,
            settings: Default::default(),
            artifact_url: "/viewer-plugins/artifacts/853d6d676d7c3a61fec73064f4b7a18e502b33516c0b3bc1390f90a0e06d4cbf".to_owned(),
            backend_actions: Vec::new(),
            backend_http_routes: Vec::new(),
        }
    }

    fn catalog_lens_descriptor() -> ViewerModuleDescriptor {
        ViewerModuleDescriptor {
            plugin_id: "builtin:catalog-inspector".to_owned(),
            plugin_alias: "catalog-inspector".to_owned(),
            plugin_name: "Catalog Inspector".to_owned(),
            plugin_version: "0.1.0".to_owned(),
            plugin_runtime: PluginRuntimeKind::Rust,
            module_id: "catalog-lens".to_owned(),
            qualified_id: "catalog-inspector::catalog-lens".to_owned(),
            label: "Catalog Lens".to_owned(),
            description: "Live catalog summary metrics".to_owned(),
            wit_world: spatial_viewer_sandbox::SUPPORTED_WIT_WORLD.to_owned(),
            sha256: "f664819066f2d49d8d909641977bf255c9741f712496751ac7c4416db61db088".to_owned(),
            byte_len: 0,
            surfaces: vec![ViewerSurfaceKind::Ui, ViewerSurfaceKind::PixelBuffer],
            permissions: vec![
                "viewer:ui".to_owned(),
                "viewer:pixel_buffer".to_owned(),
                "viewer:scene_read".to_owned(),
            ],
            limits: ViewerModuleLimits {
                max_memory_mib: 16,
                max_fuel_per_frame: 2_000_000,
                max_init_fuel: 50_000_000,
                max_ui_nodes: 128,
                max_scene_primitives: 0,
                max_pixel_buffers: 1,
                max_pixel_width: 256,
                max_pixel_height: 256,
                max_pixel_bytes_total: 262_144,
                max_tick_hz: 15,
            },
            default_visible: true,
            config_rev: 1,
            settings: Default::default(),
            artifact_url: "/viewer-plugins/artifacts/f664819066f2d49d8d909641977bf255c9741f712496751ac7c4416db61db088".to_owned(),
            backend_actions: Vec::new(),
            backend_http_routes: vec![ViewerHttpRoute {
                prefix: "/catalog/summary".to_owned(),
                methods: vec!["GET".to_owned()],
            }],
        }
    }

    fn make_sample_scene() -> ExplorerScene {
        let mut points = Vec::new();
        let mut proj_points = Vec::new();
        for i in 0..8usize {
            let x = (i as f32) * 2.0 - 7.0;
            let z = ((i % 3) as f32) * 3.0 - 3.0;
            let raw_path = format!("/private/vault/album_{i}/photo_{i}.png");
            let real_key = format!("file:{raw_path}");
            points.push(BillboardPoint {
                semantic_target_eligible: false,
                image_id: i + 1,
                point_key: Some(Arc::from(real_key.as_str())),
                status: PointStatus::Ready,
                path: Arc::from(raw_path.as_str()),
                display_face_path: Some(Arc::from(raw_path.as_str())),
                position: Vec3::new(x * 4.0, 0.0, z * 4.0),
                metric_position: None,
                scale: 1.0,
                score: Some(0.25 + (i as f32) * 0.1),
                is_query: false,
                is_video: false,
                duration_seconds: None,
                source_size: Some(UVec2::new(1024, 768)),
                coordinate_labels: [Some(Arc::from("2025-01")), None, None],
                media_rev: 1,
                primary_rev: 1,
                tile: None,
            });
            proj_points.push(ProjectionPoint {
                image_id: i + 1,
                point_key: Some(real_key),
                path: raw_path,
                face_path: None,
                position: [x, 0.0, z],
                metric_position: None,
                group: None,
                width: Some(1024),
                height: Some(768),
                media_type: "image".to_owned(),
                duration_seconds: None,
                coordinate_labels: [Some("2025-01".to_owned()), None, None],
                web: None,
                score: Some(0.25 + (i as f32) * 0.1),
                score_detail: None,
                status: PointStatus::Ready,
                semantic_target_eligible: false,
                mutable_position: false,
                media_rev: 1,
                primary_rev: 1,
                caps: Vec::new(),
                face_label: None,
                progress: None,
                position_provisional: false,
            });
        }
        ExplorerScene {
            projection: ProjectionPage {
                axis_labels: [
                    Some("Date".to_owned()),
                    Some("Score".to_owned()),
                    Some("Tag".to_owned()),
                ],
                axis_pole_labels: None,
                score_label: Some("Similarity".to_owned()),
                cap_table: Vec::new(),
                offset: 0,
                limit: 100,
                total: proj_points.len(),
                points: proj_points,
            }
            .into(),
            bounds: Bounds3 {
                minimum: Vec3::ZERO,
                maximum: Vec3::ZERO,
                center: Vec3::ZERO,
                max_extent: 1.0,
            },
            image_points: points,
            client: SpatialApiClient::new("http://127.0.0.1:1"),
            projection_limit: 100,
            folders: FolderScene::default(),
            folder_generation: 1,
            catalog_generation: 1,
            texture_budget_mib: 256,
            image_concurrency: 2,
            max_texture_side: 1024,
            billboard_world_size: 4.0,
            camera_speed: 10.0,
            navigation_reference_distance: 20.0,
            initial_view_distance: 20.0,
            axis_labels: ["Date".to_owned(), "Score".to_owned(), "Tag".to_owned()],
            debug_probe_billboard: false,
        }
    }

    fn build_headless_viewer_plugins_app() -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.add_message::<bevy::input::mouse::MouseWheel>();
        app.add_message::<crate::billboard_menu::WorldRightClick>();
        app.init_resource::<ButtonInput<KeyCode>>();
        app.init_resource::<ButtonInput<MouseButton>>();
        app.init_resource::<spatial_viewer_ui::ControlBindings>();
        app.init_resource::<spatial_viewer_ui::ControlInputState>();
        app.init_resource::<spatial_viewer_ui::TypingFocus>();
        app.init_resource::<UiInputCapture>();
        app.init_resource::<Assets<Image>>();
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<StandardMaterial>>();
        app.init_resource::<PauseMenuState>();
        app.init_resource::<HudVisibility>();
        app.init_resource::<PluginsPanel>();
        app.init_resource::<ViewerNotices>();
        app.init_resource::<CameraFlight>();
        app.init_resource::<BillboardHover>();
        app.init_resource::<SelectionState>();
        app.init_resource::<TextEntry>();
        app.insert_resource(make_sample_scene());
        app.add_plugins(PluginSurfacesPlugin);
        app.add_plugins(ViewerPluginsPlugin::headless_sync());

        app.world_mut().spawn((
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.002,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            },
            Transform::from_xyz(0.0, 8.0, 24.0).looking_at(Vec3::ZERO, Vec3::Y),
            Projection::Perspective(PerspectiveProjection::default()),
        ));
        app
    }

    fn contains_pixel_canvas(node: &PluginUiNode, expected_surface: u32) -> bool {
        match &node.widget {
            PluginUiWidget::PixelCanvas {
                surface_id, image, ..
            } => *surface_id == expected_surface && *image != Handle::default(),
            PluginUiWidget::Column { children, .. }
            | PluginUiWidget::Row { children, .. }
            | PluginUiWidget::Card { children, .. } => children
                .iter()
                .any(|c| contains_pixel_canvas(c, expected_surface)),
            _ => false,
        }
    }

    fn collect_ui_texts(node: &PluginUiNode, out: &mut Vec<String>) {
        match &node.widget {
            PluginUiWidget::Text { text, .. } | PluginUiWidget::Badge { text, .. } => {
                out.push(text.clone());
            }
            PluginUiWidget::Stat { label, value, .. } => {
                out.push(format!("{label}:{value}"));
            }
            PluginUiWidget::Column { children, .. }
            | PluginUiWidget::Row { children, .. }
            | PluginUiWidget::Card { children, .. } => {
                for child in children {
                    collect_ui_texts(child, out);
                }
            }
            _ => {}
        }
    }

    #[test]
    fn guest_presets_update_shadow_maps_in_the_same_frame() {
        use crate::graphics::{GraphicsPlugin, Lighting};
        use spatial_viewer_sandbox::SceneryCommand;
        use spatial_viewer_ui::ExperimentalSettings;

        let mut app = App::new();
        app.add_plugins(GraphicsPlugin)
            .init_resource::<ExperimentalSettings>()
            .init_resource::<Assets<StandardMaterial>>()
            .add_message::<AssetEvent<StandardMaterial>>()
            .init_resource::<crate::image_morph::ImageMorph>()
            .init_resource::<crate::splat::SplatActive>()
            .init_resource::<PauseMenuState>()
            .insert_resource(ViewerPluginsRuntime::new_sync().unwrap());
        crate::scenery::add_controls(&mut app);
        for (command, shadows) in [(SceneryCommand::Lagoon, true), (SceneryCommand::Off, false)] {
            app.world_mut()
                .resource_mut::<ViewerPluginsRuntime>()
                .scenery_commands
                .push(command);
            app.update();
            assert_eq!(app.world().resource::<Lighting>().shadow_maps, shadows);
        }
    }

    #[test]
    fn bundled_spatial_minimap_wasm_end_to_end_surfaces_interaction_and_teardown() {
        let wasm_bytes =
            bundled_wasm_bytes("../../plugins/spatial-minimap/viewer/spatial-minimap.wasm");
        let mut app = build_headless_viewer_plugins_app();

        // Load real checked-in spatial-minimap.wasm through the Bevy runtime.
        let (key, status) = app
            .world_mut()
            .resource_mut::<ViewerPluginsRuntime>()
            .load_module_sync(minimap_descriptor(), wasm_bytes);
        assert!(
            status.is_running(),
            "spatial-minimap.wasm must validate and instantiate cleanly, got {status:?}"
        );

        // Run a frame so init + first SceneChanged outputs flow through Bevy.
        app.update();
        app.update();

        // Surface B: 256x256 radar pixel buffer exists and contains non-empty RGBA8 pixels.
        let surface_key = PluginSurfaceKey::new(key.as_str(), 1);
        {
            let textures = app.world().resource::<PluginSurfaceTextures>();
            assert_eq!(textures.dimensions(&surface_key), Some((256, 256)));
            let pixels = textures
                .shadow_pixels(&surface_key)
                .expect("radar shadow pixels exist");
            assert_eq!(pixels.len(), 256 * 256 * 4);
            let non_zero = pixels
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[3] > 0)
                .count();
            assert!(
                non_zero > 1000,
                "expected spatial-minimap to draw non-empty radar pixels, got {non_zero} opaque px"
            );
        }

        // Surface A HUD UI: panel exists with a resolved PixelCanvas handle.
        {
            let ui_surfaces = app.world().resource::<PluginUiSurfaces>();
            let panel = ui_surfaces
                .panel(key.as_str())
                .expect("spatial-minimap Surface A UI panel should be mounted");
            assert!(
                contains_pixel_canvas(&panel.root, 1),
                "minimap panel should embed resolved PixelCanvas for surface 1"
            );
        }

        // Surface A 3D: bounds wireframe / breadcrumbs spawned as batched entities.
        {
            let mut entity_q = app.world_mut().query::<&PluginScene3dEntity>();
            let count = entity_q
                .iter(app.world())
                .filter(|e| e.module_key == key.as_str())
                .count();
            assert!(
                count > 0,
                "spatial-minimap should spawn batched 3D scene entities"
            );
        }

        assert!(
            app.world()
                .resource::<PluginScene3dState>()
                .module_entity_count(key.as_str())
                > 0
        );
        assert_eq!(
            app.world()
                .resource::<ViewerPluginsRuntime>()
                .loaded_module_count(),
            1
        );

        // Simulate radar scroll (zoom) + paired click -> triggers smooth CameraFlight without trapping.
        {
            let mut events = app.world_mut().resource_mut::<PluginUiEvents>();
            events.push(PluginUiEvent::CanvasScroll {
                module_key: key.as_str().to_owned(),
                node_id: "10".to_owned(),
                surface_id: 1,
                uv: Vec2::new(0.5, 0.5),
                delta_y: 1.0,
            });
            events.push(PluginUiEvent::CanvasPointerDown {
                module_key: key.as_str().to_owned(),
                node_id: "10".to_owned(),
                surface_id: 1,
                uv: Vec2::new(0.7, 0.3),
                button: PluginPointerButton::Primary,
            });
            events.push(PluginUiEvent::CanvasPointerUp {
                module_key: key.as_str().to_owned(),
                node_id: "10".to_owned(),
                surface_id: 1,
                uv: Vec2::new(0.7, 0.3),
                button: PluginPointerButton::Primary,
                paired_click: true,
            });
        }
        app.update();

        let runtime = app.world().resource::<ViewerPluginsRuntime>();
        assert!(
            runtime
                .module_status(&key)
                .is_some_and(ModuleStatus::is_running),
            "minimap must remain running after scroll and click"
        );
        assert!(
            app.world().resource::<CameraFlight>().is_active(),
            "paired click on radar canvas should trigger click-gated CameraFlight"
        );

        // Unload module -> full teardown of UI panels, Surface B textures, and 3D entities.
        app.world_mut()
            .resource_mut::<ViewerPluginsRuntime>()
            .unload_module(&key);
        app.update();

        assert!(
            app.world()
                .resource::<PluginUiSurfaces>()
                .panel(key.as_str())
                .is_none(),
            "unload must remove Surface A UI panel"
        );
        assert_eq!(
            app.world()
                .resource::<PluginSurfaceTextures>()
                .surface_count(),
            0,
            "unload must destroy all Surface B textures"
        );
        assert_eq!(
            app.world()
                .resource::<PluginSurfaceTextures>()
                .total_vram_bytes(),
            0,
            "unload must refund all Surface B VRAM bytes"
        );
        let remaining_3d = app
            .world_mut()
            .query::<&PluginScene3dEntity>()
            .iter(app.world())
            .filter(|e| e.module_key == key.as_str())
            .count();
        assert_eq!(remaining_3d, 0, "unload must despawn every 3D scene entity");
        assert_eq!(
            app.world().resource::<PluginScene3dState>().module_count(),
            0
        );
        assert_eq!(
            app.world()
                .resource::<PluginScene3dState>()
                .label_cache_len(),
            0
        );
        assert_eq!(
            app.world()
                .resource::<PluginBackendBridge>()
                .in_flight_counts(),
            (0, 0)
        );
    }

    #[test]
    fn quarantine_output_tears_down_all_surfaces_and_reports_fault_in_plugins_panel() {
        let wasm_bytes =
            bundled_wasm_bytes("../../plugins/spatial-minimap/viewer/spatial-minimap.wasm");
        let mut app = build_headless_viewer_plugins_app();

        let desc = minimap_descriptor();
        let (key, status) = app
            .world_mut()
            .resource_mut::<ViewerPluginsRuntime>()
            .load_module_sync(desc.clone(), wasm_bytes);
        assert!(status.is_running());
        app.update();
        app.update();

        assert!(app
            .world()
            .resource::<PluginUiSurfaces>()
            .panel(key.as_str())
            .is_some());
        assert_eq!(
            app.world()
                .resource::<PluginSurfaceTextures>()
                .surface_count(),
            1
        );
        assert!(app.world().resource::<PluginScene3dState>().module_count() > 0);

        // Simulate a runtime quarantine teardown output from the sandbox worker.
        let active_gen = app.world().resource::<ViewerPluginsRuntime>().modules[&key].generation;
        let quarantine = ModuleFrameOutput::teardown(
            key.clone(),
            ModuleStatus::Quarantined(spatial_viewer_sandbox::ModuleFault {
                kind: spatial_viewer_sandbox::FaultKind::OutOfFuel,
                message: "frame fuel exhausted".to_owned(),
                logs: vec![LogLine {
                    level: LogLevel::Error,
                    message: "infinite loop detected".to_owned(),
                }],
            }),
            [1u32],
            999,
            999,
            vec![LogLine {
                level: LogLevel::Error,
                message: "infinite loop detected".to_owned(),
            }],
        )
        .with_generation(active_gen);

        let world = app.world_mut();
        world.resource_scope(|world, mut runtime: Mut<ViewerPluginsRuntime>| {
            world.resource_scope(|world, mut meshes: Mut<Assets<Mesh>>| {
                world.resource_scope(|world, mut materials: Mut<Assets<StandardMaterial>>| {
                    world.resource_scope(|world, mut images: Mut<Assets<Image>>| {
                        world.resource_scope(|world, mut textures: Mut<PluginSurfaceTextures>| {
                            world.resource_scope(
                                |world, mut ui_surfaces: Mut<PluginUiSurfaces>| {
                                    world.resource_scope(
                                        |world, mut scene_3d: Mut<PluginScene3dState>| {
                                            world.resource_scope(
                                                |world, mut bridge: Mut<PluginBackendBridge>| {
                                                    world.resource_scope(
                                                        |world, mut panel: Mut<PluginsPanel>| {
                                                            world.resource_scope(
                                                            |world,
                                                             mut notices: Mut<ViewerNotices>| {
                                                                let mut commands =
                                                                    world.commands();
                                                                apply_module_frame_output(
                                                                    quarantine,
                                                                    &mut commands,
                                                                    &mut runtime,
                                                                    &mut meshes,
                                                                    &mut materials,
                                                                    &mut images,
                                                                    &mut textures,
                                                                    &mut ui_surfaces,
                                                                    &mut scene_3d,
                                                                    &mut bridge,
                                                                    Some(&mut panel),
                                                                    Some(&mut notices),
                                                                    None,
                                                                    None,
                                                                    None,
                                                                );
                                                            },
                                                        );
                                                        },
                                                    );
                                                },
                                            );
                                        },
                                    );
                                },
                            );
                        });
                    });
                });
            });
        });
        app.world_mut().flush();

        assert!(app
            .world()
            .resource::<PluginUiSurfaces>()
            .panel(key.as_str())
            .is_none());
        assert_eq!(
            app.world()
                .resource::<PluginSurfaceTextures>()
                .surface_count(),
            0
        );
        assert_eq!(
            app.world().resource::<PluginScene3dState>().module_count(),
            0
        );
        let remaining_3d = app
            .world_mut()
            .query::<&PluginScene3dEntity>()
            .iter(app.world())
            .filter(|e| e.module_key == key.as_str())
            .count();
        assert_eq!(remaining_3d, 0);

        let info = app
            .world()
            .resource::<PluginsPanel>()
            .viewer_module_info(&desc.plugin_id, &desc.module_id)
            .expect("quarantined state reported to PluginsPanel");
        assert_eq!(info.status, ViewerModuleRuntimeStatus::Quarantined);
        assert!(info
            .fault_detail
            .as_deref()
            .is_some_and(|d| d.contains("OutOfFuel")));
        assert!(info
            .recent_logs
            .iter()
            .any(|l| l.contains("infinite loop detected")));
    }

    #[test]
    fn bundled_catalog_lens_wasm_end_to_end_http_proxy_update_and_teardown() {
        let wasm_bytes =
            bundled_wasm_bytes("../../plugins/catalog-inspector/viewer/catalog-lens.wasm");
        let mut app = build_headless_viewer_plugins_app();

        // Load real checked-in catalog-lens.wasm directly through the sandbox worker
        // first so we can inspect its emitted scoped HTTP request cleanly without
        // requiring a live HTTP server on port 1.
        let (key, status) = app
            .world_mut()
            .resource_mut::<ViewerPluginsRuntime>()
            .load_module_sync(catalog_lens_descriptor(), wasm_bytes);
        assert!(
            status.is_running(),
            "catalog-lens.wasm must validate and instantiate cleanly, got {status:?}"
        );

        // Collect init output directly via the runtime worker before the bridge sends
        // it to a non-existent HTTP server so we can assert the exact scoped request.
        let init_outputs = app
            .world()
            .resource::<ViewerPluginsRuntime>()
            .worker
            .try_collect_frame();
        assert_eq!(init_outputs.len(), 1);
        let init_out = &init_outputs[0];

        // Verify catalog-lens immediately requests GET /catalog/summary.
        let req_id = init_out
            .backend_calls
            .iter()
            .find_map(|call| match call {
                BackendCall::PluginHttp {
                    request_id,
                    method,
                    path,
                    ..
                } if *method == HttpMethod::Get && path == "/catalog/summary" => Some(*request_id),
                _ => None,
            })
            .expect("catalog-lens init() must emit GET /catalog/summary");

        // Apply the initial UI + Surface B outputs into Bevy without hitting the network.
        {
            let mut stripped = init_out.clone();
            stripped.backend_calls.clear();
            let world = app.world_mut();
            world.resource_scope(|world, mut runtime: Mut<ViewerPluginsRuntime>| {
                world.resource_scope(|world, mut meshes: Mut<Assets<Mesh>>| {
                    world.resource_scope(|world, mut materials: Mut<Assets<StandardMaterial>>| {
                        world.resource_scope(|world, mut images: Mut<Assets<Image>>| {
                            world.resource_scope(
                                |world, mut textures: Mut<PluginSurfaceTextures>| {
                                    world.resource_scope(
                                        |world, mut ui_surfaces: Mut<PluginUiSurfaces>| {
                                            world.resource_scope(
                                                |world, mut scene_3d: Mut<PluginScene3dState>| {
                                                    world.resource_scope(
                                                        |world,
                                                         mut bridge: Mut<PluginBackendBridge>| {
                                                            world.resource_scope(
                                                                |world,
                                                                 mut panel: Mut<PluginsPanel>| {
                                                                    let mut commands =
                                                                        world.commands();
                                                                    apply_module_frame_output(
                                                                        stripped,
                                                                        &mut commands,
                                                                        &mut runtime,
                                                                        &mut meshes,
                                                                        &mut materials,
                                                                        &mut images,
                                                                        &mut textures,
                                                                        &mut ui_surfaces,
                                                                        &mut scene_3d,
                                                                        &mut bridge,
                                                                        Some(&mut panel),
                                                                        None,
                                                                        None,
                                                                        None,
                                                                        None,
                                                                    );
                                                                },
                                                            );
                                                        },
                                                    );
                                                },
                                            );
                                        },
                                    );
                                },
                            );
                        });
                    });
                });
            });
            app.world_mut().flush();
        }

        // Verify Surface B 240x96 histogram surface and Surface A UI panel exist.
        let chart_key = PluginSurfaceKey::new(key.as_str(), 1);
        assert_eq!(
            app.world()
                .resource::<PluginSurfaceTextures>()
                .dimensions(&chart_key),
            Some((240, 96))
        );
        assert!(app
            .world()
            .resource::<PluginUiSurfaces>()
            .panel(key.as_str())
            .is_some());

        // Deliver a mocked 200 OK JSON summary response matching `CatalogSummary`.
        let mock_summary = serde_json::json!({
            "session_id": "sess-1",
            "total": 142,
            "media_types": {
                "image": 110,
                "video": 24,
                "audio": 8
            },
            "origins": {
                "builtin:local-fs": 142
            },
            "facet_cardinalities": {
                "style": 14,
                "artist": 6
            },
            "score_channels": ["similarity"]
        })
        .to_string();
        let mut frame = FrameInput::new(0.016);
        frame.push_event(
            key.clone(),
            PluginEvent::BackendHttpResult {
                request_id: req_id,
                result: Ok((200, mock_summary)),
            },
        );
        app.world()
            .resource::<ViewerPluginsRuntime>()
            .worker
            .dispatch_frame(frame);
        app.update();

        // Verify UI updated with summary stats and non-empty histogram pixels.
        let panel = app
            .world()
            .resource::<PluginUiSurfaces>()
            .panel(key.as_str())
            .expect("catalog-lens panel remains mounted");
        let mut texts = Vec::new();
        collect_ui_texts(&panel.root, &mut texts);
        assert!(
            texts.iter().any(|t| t == "Catalog:142"),
            "expected catalog-lens UI to render Catalog:142, got {texts:?}"
        );
        assert!(
            texts.iter().any(|t| t == "Origins:1"),
            "expected catalog-lens UI to render Origins:1, got {texts:?}"
        );
        assert!(
            texts.iter().any(|t| t == "Scores:1"),
            "expected catalog-lens UI to render Scores:1, got {texts:?}"
        );
        let chart_pixels = app
            .world()
            .resource::<PluginSurfaceTextures>()
            .shadow_pixels(&chart_key)
            .expect("histogram shadow pixels exist");
        let opaque_px = chart_pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] > 0)
            .count();
        assert!(
            opaque_px > 500,
            "expected catalog-lens to render non-empty histogram pixels, got {opaque_px}"
        );

        // Unload -> clean teardown of UI panel and Surface B histogram.
        app.world_mut()
            .resource_mut::<ViewerPluginsRuntime>()
            .unload_module(&key);
        app.update();
        assert!(app
            .world()
            .resource::<PluginUiSurfaces>()
            .panel(key.as_str())
            .is_none());
        assert_eq!(
            app.world()
                .resource::<PluginSurfaceTextures>()
                .surface_count(),
            0
        );
    }

    #[test]
    fn scene_snapshot_never_leaks_raw_filesystem_paths() {
        let mut runtime = ViewerPluginsRuntime::new_sync().expect("sync runtime");
        let scene = make_sample_scene();
        let mut hover = BillboardHover::default();
        // Select item 1 so it appears in selected_points and sampled_points.
        let mut selection = SelectionState::default();
        selection.select_only_images([1usize]);
        let _ = &mut hover;

        let snapshot = runtime
            .maybe_build_scene_snapshot(
                &scene,
                None,
                Some(&hover),
                Some(&selection),
                None,
                Some(CameraPose::default()),
            )
            .expect("initial snapshot emitted");

        assert_eq!(snapshot.selected_points.len(), 1);
        let selected = &snapshot.selected_points[0];
        assert!(
            selected.point_key.starts_with("pt:"),
            "point_key must be an opaque pt:<u64> token, got {}",
            selected.point_key
        );
        assert_eq!(selected.label, "photo_0.png");
        assert!(
            !selected.label.contains("/private/vault"),
            "raw directory path leaked into label: {}",
            selected.label
        );
        for sampled in snapshot.sampled_points.iter() {
            assert!(
                sampled.point_key.starts_with("pt:"),
                "sampled point_key must be opaque, got {}",
                sampled.point_key
            );
            assert!(!sampled.point_key.contains('/'));
        }
        assert_eq!(
            runtime.point_tokens().resolve(&selected.point_key),
            Some("file:/private/vault/album_0/photo_0.png")
        );
    }

    #[test]
    fn scene_snapshot_redacts_json_group_keys_uri_labels_and_resets_tokens_on_catalog_reload() {
        let mut runtime = ViewerPluginsRuntime::new_sync().expect("sync runtime");
        let mut scene = make_sample_scene();
        // Inject JSON-encoded OS path group_key, URI face_label, and path/URI coordinate labels.
        let point = &mut Arc::make_mut(&mut scene.projection).points[0];
        point.group = Some(spatial_api::PointGroup {
            key: r#"[["std.folder","none","none"],["/home/alice/private/album",null,null]]"#
                .to_owned(),
            index: [0, 0, 0],
            offset: [0.0, 0.0, 0.0],
        });
        point.face_label =
            Some("https://alice:pw@secret.internal:8443/vault/dir/render_0.png?sig=abc".to_owned());
        scene.image_points[0].coordinate_labels = [
            Some(Arc::from("file:/private/users/alice/docs/shot.png")),
            Some(Arc::from("~/secret/folder/sub")),
            Some(Arc::from("https://alice:pw@internal.corp/")),
        ];

        let mut selection = SelectionState::default();
        selection.select_only_images([1usize]);

        let snap1 = runtime
            .maybe_build_scene_snapshot(
                &scene,
                None,
                None,
                Some(&selection),
                None,
                Some(CameraPose::default()),
            )
            .expect("first snapshot");
        let pt1 = &snap1.selected_points[0];

        // group_key is tokenized opaquely (`grp:<u64>`) — raw OS paths inside JSON never leak!
        let grp = pt1.group_key.as_deref().expect("opaque group token");
        assert!(grp.starts_with("grp:"), "expected grp:<u64>, got {grp}");
        assert!(!grp.contains("alice") && !grp.contains("private"));

        // face_label URI strips scheme, credentials, host, port, path, and query.
        assert_eq!(pt1.label, "render_0.png");
        assert!(!pt1.label.contains("secret.internal") && !pt1.label.contains("sig="));

        // coordinate_labels redact file:, ~/, and host-only URIs.
        assert_eq!(
            pt1.coordinate_labels,
            vec![Some("shot.png".to_owned()), Some("sub".to_owned()), None,]
        );

        let token_before_reload = pt1.point_key.clone();
        assert_eq!(token_before_reload, "pt:1");

        // Simulate a non-session catalog reload (`folder_generation` increments) with new point keys.
        scene.folder_generation += 1;
        scene.image_points[0].point_key = Some(Arc::from("file:/other/catalog/item_new.png"));
        Arc::make_mut(&mut scene.projection).points[0].point_key =
            Some("file:/other/catalog/item_new.png".to_owned());

        let snap2 = runtime
            .maybe_build_scene_snapshot(
                &scene,
                None,
                None,
                Some(&selection),
                None,
                Some(CameraPose::default()),
            )
            .expect("post-reload snapshot");
        // Token table was cleared and restarted cleanly from pt:1 for the new catalog.
        assert_eq!(snap2.selected_points[0].point_key, "pt:1");
        assert_eq!(
            runtime.point_tokens().resolve("pt:1"),
            Some("file:/other/catalog/item_new.png")
        );
    }

    #[test]
    fn hot_reload_tears_down_old_surfaces_and_ignores_stale_generation_outputs() {
        let mut app = build_headless_viewer_plugins_app();
        let wasm = bundled_wasm_bytes("../../plugins/spatial-minimap/viewer/spatial-minimap.wasm");
        let desc = minimap_descriptor();
        let (key, status) = app
            .world_mut()
            .resource_mut::<ViewerPluginsRuntime>()
            .load_module_sync(desc.clone(), wasm.clone());
        assert_eq!(status, ModuleStatus::Running);
        app.update();

        assert!(app
            .world()
            .resource::<PluginUiSurfaces>()
            .panel(key.as_str())
            .is_some());
        let first_gen = app.world().resource::<ViewerPluginsRuntime>().modules[&key].generation;
        let rev_before = app.world().resource::<ViewerPluginsRuntime>().modules[&key]
            .last_ui_revision
            .expect("initial UI revision recorded");

        // Reload via runtime: generation advances AND last_ui_revision stays monotonic (not reset).
        assert!(app
            .world_mut()
            .resource_mut::<ViewerPluginsRuntime>()
            .reload_module(&key));
        let second_gen = app.world().resource::<ViewerPluginsRuntime>().modules[&key].generation;
        assert!(second_gen > first_gen);
        assert_eq!(
            app.world().resource::<ViewerPluginsRuntime>().modules[&key].last_ui_revision,
            Some(rev_before),
            "last_ui_revision must stay monotonic across reloads"
        );
        app.update();

        // Now inject a stale-generation Quarantine teardown output from `first_gen`:
        // `apply_module_frame_output` MUST ignore it and keep the live `second_gen` panel intact!
        let stale_out = ModuleFrameOutput::teardown(
            key.clone(),
            ModuleStatus::Quarantined(spatial_viewer_sandbox::ModuleFault {
                kind: spatial_viewer_sandbox::FaultKind::WasmTrap,
                message: "stale gen trap".to_owned(),
                logs: vec![],
            }),
            [1],
            rev_before + 99,
            rev_before + 99,
            vec![],
        )
        .with_generation(first_gen);

        let mut world = std::mem::take(app.world_mut());
        {
            let mut runtime = world.remove_resource::<ViewerPluginsRuntime>().unwrap();
            let mut meshes = world.remove_resource::<Assets<Mesh>>().unwrap();
            let mut materials = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
            let mut images = world.remove_resource::<Assets<Image>>().unwrap();
            let mut surface_textures = world.remove_resource::<PluginSurfaceTextures>().unwrap();
            let mut ui_surfaces = world.remove_resource::<PluginUiSurfaces>().unwrap();
            let mut scene_3d = world.remove_resource::<PluginScene3dState>().unwrap();
            let mut backend_bridge = world.remove_resource::<PluginBackendBridge>().unwrap();
            let mut commands = world.commands();

            apply_module_frame_output(
                stale_out,
                &mut commands,
                &mut runtime,
                &mut meshes,
                &mut materials,
                &mut images,
                &mut surface_textures,
                &mut ui_surfaces,
                &mut scene_3d,
                &mut backend_bridge,
                None,
                None,
                None,
                None,
                None,
            );

            assert_eq!(runtime.modules[&key].status, ModuleStatus::Running);
            assert!(
                ui_surfaces.panel(key.as_str()).is_some(),
                "stale-generation teardown must not tear down the active generation's panel"
            );

            world.insert_resource(runtime);
            world.insert_resource(meshes);
            world.insert_resource(materials);
            world.insert_resource(images);
            world.insert_resource(surface_textures);
            world.insert_resource(ui_surfaces);
            world.insert_resource(scene_3d);
            world.insert_resource(backend_bridge);
        }
        *app.world_mut() = world;
        app.update();
    }

    #[test]
    fn labels_keep_the_file_name_in_any_script() {
        for (raw, label) in [
            ("/a/猫.png", "猫.png"),
            ("猫猫", "猫猫"),
            ("été", "été"),
            ("FILE:/private/猫.png?size=1", "猫.png"),
            ("file:", ""),
        ] {
            assert_eq!(privacy_safe_label_fragment(raw), label, "{raw}");
        }
    }

    #[test]
    fn suspension_allows_blur_leave_hover_exit_and_final_drag_cleanup_events() {
        assert!(is_suspension_cleanup_ui_event(
            &PluginUiEvent::FocusChanged {
                module_key: "p/m".to_owned(),
                node_id: None,
            }
        ));
        assert!(!is_suspension_cleanup_ui_event(
            &PluginUiEvent::FocusChanged {
                module_key: "p/m".to_owned(),
                node_id: Some("btn".to_owned()),
            }
        ));
        assert!(is_suspension_cleanup_ui_event(&PluginUiEvent::NodeHover {
            module_key: "p/m".to_owned(),
            node_id: "btn".to_owned(),
            hovered: false,
        }));
        assert!(!is_suspension_cleanup_ui_event(&PluginUiEvent::NodeHover {
            module_key: "p/m".to_owned(),
            node_id: "btn".to_owned(),
            hovered: true,
        }));
        assert!(is_suspension_cleanup_ui_event(
            &PluginUiEvent::CanvasPointerLeave {
                module_key: "p/m".to_owned(),
                node_id: "cv".to_owned(),
                surface_id: 1,
            }
        ));
        assert!(!is_suspension_cleanup_ui_event(
            &PluginUiEvent::ButtonClick {
                module_key: "p/m".to_owned(),
                node_id: "btn".to_owned(),
            }
        ));

        assert!(is_suspension_cleanup_scene_event(
            &PluginEvent::ScenePrimHover {
                prim_id: 1,
                hovered: false,
            }
        ));
        assert!(!is_suspension_cleanup_scene_event(
            &PluginEvent::ScenePrimHover {
                prim_id: 1,
                hovered: true,
            }
        ));
        assert!(is_suspension_cleanup_scene_event(
            &PluginEvent::ScenePrimDrag {
                prim_id: 1,
                pos: [0.0; 3],
                is_final: true,
            }
        ));
        assert!(!is_suspension_cleanup_scene_event(
            &PluginEvent::ScenePrimDrag {
                prim_id: 1,
                pos: [0.0; 3],
                is_final: false,
            }
        ));
    }
}
