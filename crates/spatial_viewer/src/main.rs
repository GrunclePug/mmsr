use anyhow::{bail, Context, Result};
use bevy::app::{
    PluginGroupBuilder, TaskPoolOptions, TaskPoolPlugin, TaskPoolThreadAssignmentPolicy,
};
use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::RenderLayers;
use bevy::camera::RenderTarget;
use bevy::core_pipeline::prepass::{DepthPrepass, MotionVectorPrepass};
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::ecs::system::SystemParam;
use bevy::input::mouse::{MouseMotion, MouseWheel};
use bevy::math::primitives::Rectangle;
use bevy::prelude::*;
use bevy::render::{
    camera::MipBias,
    render_asset::RenderAssetBytesPerFrame,
    render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages},
    renderer::{RenderAdapterInfo, RenderDevice},
    settings::{Backends, RenderCreation},
    view::Hdr,
    RenderPlugin,
};
use bevy::sprite_render::AlphaMode2d;
use bevy::window::{CursorGrabMode, CursorOptions, PrimaryWindow, WindowResizeConstraints};
use spatial_api::{ProjectionPage, ProjectionRequest, SpatialApiClient};
use spatial_geometry::{bounds_of, estimate_smallest_axis_gap, median_position, Bounds3};
use spatial_viewer_ui::hud_style::{HudStylePlugin, USER_THEME_FILE_NAME};
use spatial_viewer_ui::{
    apply_search_typing, apply_source_typing, capture_binding, collect_performance_metrics,
    describe_source, fit_hud_right_column, handle_animation_buttons, handle_audio_buttons,
    handle_billboard_buttons, handle_control_buttons, handle_control_dropdown_scroll,
    handle_control_keyboard, handle_controls_sheet_buttons, handle_debug_buttons,
    handle_edit_buttons, handle_experimental_buttons, handle_folder_buttons,
    handle_font_settings_buttons, handle_navigation_buttons, handle_pause_menu_buttons,
    handle_performance_buttons, handle_resolution_buttons, handle_score_buttons,
    handle_search_buttons, handle_session_hud_buttons, handle_start_menu_buttons,
    handle_text_entry_keyboard, handle_window_picker_buttons, local_folder_entry,
    navigation_status, rebuild_control_widgets, scroll_controls_sheet, scroll_experimental_screen,
    spawn_look_crosshair, spawn_selection_box, spawn_viewer_ui, toggle_hud,
    update_animation_button_colors, update_animation_panels, update_animation_text,
    update_audio_text, update_billboard_button_colors, update_billboard_panels,
    update_billboard_text, update_control_button_colors, update_control_input_state,
    update_control_panels, update_control_text, update_controls_sheet,
    update_controls_sheet_colors, update_debug_button_colors, update_debug_panels,
    update_debug_text, update_edit_button_colors, update_experimental_button_colors,
    update_experimental_text, update_folder_button_colors, update_folder_panels,
    update_folder_text, update_font_settings_ui, update_hud_panels,
    update_navigation_button_colors, update_navigation_panels, update_navigation_text,
    update_pause_button_colors, update_pause_panels, update_perf_graph_bars,
    update_performance_button_colors, update_performance_panels, update_performance_text,
    update_rename_prompt, update_resolution_button_colors, update_resolution_text,
    update_score_hud, update_search_button_colors, update_search_panels, update_search_text,
    update_selection_box, update_session_hud, update_start_button_colors, update_start_panels,
    update_start_text, update_typing_focus, update_ui_input_capture, update_viewer_notices,
    update_window_picker_button_colors, update_window_picker_panels, update_window_picker_text,
    Action, ActivePluginTextInput, AnimationSettings, AudioSettings, AxisGizmoState,
    BenchmarkControls, BillboardControls, BillboardFacingAxis, BillboardFacingSettings,
    BillboardStats, BindingEditor, ContextMenuPlugin, ContextMenuSystems, ControlInput,
    ControlInputState, ControlPanelState, ControlsSheetState, DebugSettings, DownloadSettings,
    EditControls, ExperimentalSettings, ExperimentalStatus, ExperimentalTonemapping,
    FolderControls, FontSettings, HudVisibility, LookCrosshair, MenuCombobox, NavigationRequest,
    NavigationSettings, NavigationTargets, PauseMenuState, PerformanceMetrics, PlaybackSettings,
    PluginKeyboardFocus, PluginUiEvent, PluginUiEvents, RenderResolutionSettings, ScoreHudState,
    SearchControls, SelectionBox, SessionHudState, SourcesForm, StartMenuState, TextEntry,
    TextEntryTarget, TypingFocus, UiInputCapture, ViewSettings, ViewerNotices,
    DEFAULT_SPLAT_FILL_RADIUS, DEFAULT_SPLAT_GAUSSIANS_PER_PIXEL,
};

#[cfg(test)]
mod app_start_tests;
mod arrangement_history;
mod arrangement_store;
mod audio_stream;
mod axis_gizmo;
mod background_work;
mod base_atlas;
mod base_tile_loader;
mod benchmark;
mod billboard_menu;
mod broken_files;
mod catalog_load;
mod catalog_session;
mod cli;
mod kind_tile;
mod label_font;
mod mid_tile_loader;
mod tier_classifier;
mod tile_cache;
use label_font::load_label_font;
mod component_install;
mod components;
mod controls_store;
mod decode_budget;
mod distance_indicator;
mod download_folder;
mod effects;
mod ffmpeg_pipe;
mod file_dialog;
mod fit_view;
mod folder_labels;
mod folders;
mod graphics;
mod image_loading;
#[cfg(test)]
mod image_loading_bench;
mod image_morph;
mod indexed_projection;
mod item_actions;
mod legacy_axes;
mod live_windows;
mod load_sampling;
mod log_file;
mod manual_spacing;
mod media_decode;
mod media_probe;
mod media_settings;
use media_decode::{BillboardTextureEncoding, BillboardTextureFormat};
mod discover_surface_mips;
mod discover_world;
mod discovery_client;
mod discovery_previews;
mod performance;
mod plugins_client;
mod point_cloud;
mod run_environment;
mod scene_obstacles;
mod scenery;
mod scores;
mod search;
mod session_stream;
mod sources_client;
mod sources_store;
mod splat;
mod stream_relay;
mod target_viewport;
mod trajectories;
mod ui_gallery;
mod video_controls;
mod video_stream;
mod video_strip;
mod video_strip_layout;
mod video_texture;
mod viewer_plugins;

use arrangement_history::{apply_edit_requests, ArrangementHistory};
use arrangement_store::{
    keep_arrangements, keep_arrangements_on_exit, remember_camera_pose, ArrangementStore,
};
use audio_stream::AudioPlaybackState;
use axis_gizmo::{
    axis_gizmo_generic_up_vector, axis_gizmo_up_vector, axis_gizmo_view_direction,
    handle_axis_gizmo_clicks, refresh_axis_gizmo_labels, spawn_axis_gizmo_3d,
    sync_axis_gizmo_camera, sync_axis_gizmo_labels, update_axis_gizmo_face_highlight,
    update_axis_gizmo_hover, update_axis_gizmo_label_hover, update_axis_gizmo_viewport,
};
use background_work::spawn_background;
use base_atlas::{
    spawn_atlas_pipeline_warmup, sync_base_atlas_frame, BaseAtlasPlugin, BaseAtlasRenderBridge,
    BaseBillboardAtlas, BaseBillboardMaterial,
};
use base_tile_loader::{flush_tile_cache_on_exit, receive_base_tiles, BaseTileLoader};
use bevy::render::storage::ShaderStorageBuffer;
use billboard_menu::{
    billboard_menu_systems, BillboardMenuCommand, BillboardMenuTarget, ClipboardHandle,
    WorldRightClick,
};
use broken_files::show_broken_files;
use catalog_load::{
    apply_control_submit_requests, handle_start_menu_requests, point_cloud_points,
    poll_catalog_load_task, poll_folder_pick_task, reset_catalog_layout, restore_last_catalog,
    CatalogLoadTask, FolderPickTask, InitialPlayerPlacement, LastPickedFolder, RestoredCatalog,
};
use cli::{RendererKind, ViewerArgs};
use controls_store::{keep_control_bindings, ControlsStore};
use decode_budget::DecodeBudget;
use fit_view::{fit_selection_to_view, fly_camera_to_fit, CameraFlight};
use folder_labels::{place_folder_handles, sync_folder_labels, FolderHandleAssets, FolderHandles};
use folders::{
    animate_billboards, animate_folder_shells, animate_retiring_billboards, apply_folder_changes,
    apply_folder_commands, apply_folder_rename, apply_folder_requests, launch_revealed_images,
    record_arrangement_history, release_withheld_placeholders, sync_folder_shells,
    update_billboard_hover, withhold_revealed_placeholders, BillboardHover, DropTargets,
    FolderCommand, FolderRename, FolderScene, FolderShellAssets, FolderViewState,
    FolderWallMaterial, FolderWallPlugin, WithheldPlaceholders,
};
use image_loading::{
    billboard_rotation, commit_ready_hero_billboards, create_billboard_mesh,
    enforce_billboard_atlas_budget, face_billboards_to_camera, pace_gpu_uploads,
    publish_image_loading_stats, receive_image_loads, schedule_tiered_billboard_loads,
    spawn_hero_pipeline_warmup, spawn_visible_coordinate_labels,
    update_billboard_coordinate_label_visibility, update_decode_budget, BillboardAxisLabels,
    BillboardLabelFont, BillboardPoint, BillboardWorldSize, FrameUploadBudget, HeroReadinessPlugin,
    HeroSurfaceReadinessBridge, ImageLoadingState, MediaBillboard, PreparedPendingIndex,
};
use image_morph::{ImageMorph, ImageMorphPlugin};
use manual_spacing::{
    forget_vanished_placeables, handle_selection_and_drag, select_everything_shown,
    sync_selection_highlights, sync_translate_gizmo, update_drop_targets, ImagePointIndex,
    PlaceableMoved, SelectionHighlights, SelectionState, TranslateGizmo, TranslateGizmoCamera,
};
use media_probe::{receive_media_probes, MediaProbes};
use media_settings::{save_media_settings, save_media_settings_on_exit, MediaSettings};
use mid_tile_loader::{receive_mid_tiles, sync_atlas_point_cloud_hiding, MidTileLoader};
use point_cloud::{
    apply_point_cloud_edits, spawn_boundary_walls, update_view_bounds, PointCloud,
    PointCloudMaterial, PointCloudPlugin, PointCloudRenderBridge, ViewBounds,
};
use scores::{
    navigate_scores, sync_score_rims, update_score_point_colors, ScoreMatches, ScoreRimAssets,
};
use search::{run_search, SearchState};
use session_stream::{
    apply_session_gpu_policy, drive_source_approvals, poll_session_stream, report_session_viewport,
    SessionStreamTask,
};
use sources_store::load_last_sources;
use tier_classifier::{BillboardTierStore, CameraMotionTracker};
use tile_cache::TileCacheConfig;
use trajectories::{handle_trajectory_actions, sync_trajectory_overlay, TrajectoryPaths};
use video_controls::{
    advance_video_clocks, apply_video_playback_frame, clear_stale_video_controls,
    handle_video_keyboard, release_slider_drag, remember_playback_positions,
    remember_positions_on_exit, reveal_hovered_videos, sync_video_audio, VideoControlsState,
};
use video_stream::VideoPlaybackState;
use video_strip::{
    handle_video_strip_input, layout_video_strip_parts, sync_video_strips,
    update_video_strip_labels, VideoControlsFont, VideoStripAssets,
};

/// World size of a billboard, and so of the layout cube it sits in. Every
/// world-scale tuning (labels, video strips, navigation) is relative to it.
const BILLBOARD_WORLD_SIZE: f32 = 4.68;

#[derive(Resource, Default, Clone, Copy)]
struct TileCacheOverrides {
    enabled: Option<bool>,
    budget_mib: Option<u32>,
    /// True during headless benchmarks / perf-harness runs when no explicit
    /// `--tile-cache` flag was passed, so default benchmark runs never touch
    /// or depend on the user's real on-disk tile pack.
    in_memory_only: bool,
}

#[derive(SystemParam)]
struct BaseAtlasSetup<'w> {
    atlas: ResMut<'w, BaseBillboardAtlas>,
    bridge: ResMut<'w, BaseAtlasRenderBridge>,
    point_cloud_bridge: ResMut<'w, PointCloudRenderBridge>,
    tiers: ResMut<'w, BillboardTierStore>,
    hero_readiness: Option<ResMut<'w, HeroSurfaceReadinessBridge>>,
    materials: ResMut<'w, Assets<BaseBillboardMaterial>>,
    storage_buffers: Res<'w, Assets<ShaderStorageBuffer>>,
    overrides: Option<Res<'w, TileCacheOverrides>>,
    splat_active: Option<Res<'w, splat::SplatActive>>,
    video_times: video_controls::OptionalVideoStillTimes<'w>,
}

#[derive(SystemParam)]
struct BaseAtlasHandoff<'w> {
    atlas: Option<ResMut<'w, BaseBillboardAtlas>>,
    bridge: Option<ResMut<'w, BaseAtlasRenderBridge>>,
    loader: Option<ResMut<'w, BaseTileLoader>>,
    mid_loader: Option<ResMut<'w, MidTileLoader>>,
    hero_readiness: Option<Res<'w, HeroSurfaceReadinessBridge>>,
    tiers: ResMut<'w, BillboardTierStore>,
    materials: Option<ResMut<'w, Assets<BaseBillboardMaterial>>>,
    meshes: Option<ResMut<'w, Assets<Mesh>>>,
    storage_buffers: Option<Res<'w, Assets<ShaderStorageBuffer>>>,
    video_times: video_controls::OptionalVideoStillTimes<'w>,
}

#[derive(Resource)]
struct ExplorerScene {
    /// Shared so a background layout can read it without the frame waiting
    /// for a copy.
    projection: std::sync::Arc<spatial_api::ProjectionPage>,
    bounds: Bounds3,
    image_points: Vec<BillboardPoint>,
    client: SpatialApiClient,
    projection_limit: usize,
    /// The folders `image_points` were laid out with. The folder state may
    /// already ask for another layout; see `apply_folder_changes`.
    folders: FolderScene,
    /// Bumped every time `folders` is replaced, so folder shells know to
    /// resync.
    folder_generation: u64,
    /// Bumped only when a brand-new catalog/projection replaces the current
    /// billboards (`reset_billboards == true`), NOT on folder open/close
    /// relayouts. Scenery physics & fires key off this so toggling folders
    /// never resets simulation time or extinguishes fires.
    catalog_generation: u64,
    texture_budget_mib: u32,
    image_concurrency: usize,
    max_texture_side: u32,
    /// World size of a billboard, and of the layout cube it sits in.
    billboard_world_size: f32,
    camera_speed: f32,
    navigation_reference_distance: f32,
    initial_view_distance: f32,
    axis_labels: [String; 3],
    debug_probe_billboard: bool,
}

impl ExplorerScene {
    /// A request for this scene's page size, advertising the viewer's panel,
    /// theme, and per-pole axis label capabilities. Callers add the roots and
    /// control values.
    fn projection_request(&self) -> ProjectionRequest {
        ProjectionRequest::new(self.projection_limit).with_client_capabilities(vec![
            spatial_api::CAPABILITY_PANEL_V2.to_owned(),
            spatial_api::CAPABILITY_THEME_SPEC.to_owned(),
            spatial_api::CAPABILITY_AXIS_POLE_LABELS.to_owned(),
            spatial_api::CAPABILITY_DYNAMIC_SOURCES_V1.to_owned(),
            spatial_api::CAPABILITY_SEMANTIC_DISCOVERY.into(),
            spatial_api::CAPABILITY_ITEM_ACTIONS_V1.to_owned(),
            spatial_api::CAPABILITY_MEDIA_REV.to_owned(),
            spatial_api::CAPABILITY_VIEWER_PLUGINS_V1.to_owned(),
            spatial_api::CAPABILITY_RESOURCE_SCHEDULER_V1.to_owned(),
            spatial_api::CAPABILITY_REACTIVE_SESSIONS_V1.to_owned(),
        ])
    }
}

#[derive(Component)]
#[require(MipBias)]
struct FlyCamera {
    yaw: f32,
    pitch: f32,
    sensitivity: f32,
    velocity: Vec3,
    velocity_response: f32,
}

const CAMERA_VELOCITY_RESPONSE_PER_SECOND: f32 = 6.5;
/// The steepest the fly camera looks up or down, in radians.
const MAX_CAMERA_PITCH: f32 = 1.48;
const CAMERA_STOP_EPSILON: f32 = 0.0001;
/// Raw mouse motion (device pixels) a held right button must accumulate
/// before it counts as a look-drag; below this it is a plain right click and
/// the cursor is left alone.
const RIGHT_DRAG_MOTION_THRESHOLD: f32 = 4.0;
/// Fraction of the coordinate spacing an arrow-key teleport candidate must
/// advance along the travel axis, so the currently focused image (and its
/// duplicate-spread jitter) is never picked as its own neighbor.
const TELEPORT_MIN_ADVANCE_FACTOR: f32 = 0.25;
/// Squared camera displacement (world units) beyond which the anchor from the
/// previous arrow-key teleport is considered stale; anything the fly camera,
/// gizmo, or focus buttons do moves the camera far more than this.
const TELEPORT_ANCHOR_POSITION_EPSILON_SQUARED: f32 = 0.0001;
const MIN_WINDOW_WIDTH: f32 = 960.0;
const MIN_WINDOW_HEIGHT: f32 = 540.0;
/// Threads left for everything that is not a media decode: rendering,
/// systems, and Bevy's own parallel work. The async-compute pool is sized
/// from the decode budget but never at the expense of this many cores.
///
/// Decode threads are CPU- and memory-bandwidth-heavy, and measurably
/// contend with the render thread: on a 32-thread machine, sweeping a 3000
/// point catalog, worst-frame time scaled almost linearly with the number of
/// concurrent decodes (4 workers 10 ms, 8 workers 18 ms, 12 workers 27 ms,
/// 24 workers 49 ms) while the sum of all update stages stayed under 1 ms —
/// so the cost lands outside the update, in render and present. More decode
/// concurrency buys throughput only until it starts costing frames.
const NON_DECODE_THREAD_RESERVE: usize = 8;

#[cfg(target_os = "linux")]
fn lower_background_worker_priority() {
    // On Linux NPTL, `setpriority(PRIO_PROCESS, 0, nice)` adjusts only the
    // calling thread's scheduling niceness without requiring privileges.
    // Running background decode/BC7 threads at nice +10 keeps them from
    // preempting the main, PostUpdate, or Vulkan render threads under load
    // while still saturating idle cores. Bevy's async `PipelineCache` also
    // shares `AsyncComputeTaskPool`, which is acceptable since shader
    // compilation is already off the main thread.
    const PRIO_PROCESS: i32 = 0;
    const BACKGROUND_WORKER_NICE: i32 = 10;
    extern "C" {
        fn setpriority(which: i32, who: u32, prio: i32) -> i32;
    }
    // SAFETY: Linux NPTL `setpriority(PRIO_PROCESS, 0, prio)` adjusts only the
    // calling thread's scheduling niceness and returns an error code on failure.
    unsafe {
        let _ = setpriority(PRIO_PROCESS, 0, BACKGROUND_WORKER_NICE);
    }
}

/// Bevy's default plugins as the viewer configures them.
fn viewer_default_plugins(
    decode_budget: usize,
    render_creation: RenderCreation,
) -> PluginGroupBuilder {
    DefaultPlugins
        .set(TaskPoolPlugin {
            task_pool_options: media_decode_task_pool_options(decode_budget),
        })
        .set(bevy::log::LogPlugin {
            filter: log_file::filter(),
            custom_layer: log_file::layer,
            ..default()
        })
        .set(WindowPlugin {
            primary_window: Some(Window {
                title: "Mixed Media Spatial Renderer".to_owned(),
                resolution: (1600u32, 1000u32).into(),
                resize_constraints: WindowResizeConstraints {
                    min_width: MIN_WINDOW_WIDTH,
                    min_height: MIN_WINDOW_HEIGHT,
                    ..default()
                },
                ..default()
            }),
            ..default()
        })
        .set(RenderPlugin {
            render_creation,
            ..default()
        })
        // The viewer reads no gamepads and plays video sound through its own
        // rodio stream (`audio_stream`), so keep Bevy's gamepad and audio
        // plugins from opening host `/dev/input/event*` and audio devices.
        .disable::<bevy::gilrs::GilrsPlugin>()
        .disable::<bevy::audio::AudioPlugin>()
}

/// Creates the viewer's video-audio playback state, skipping host audio
/// device discovery during `--ui-gallery` runs.
fn viewer_audio_playback(gallery_mode: bool) -> AudioPlaybackState {
    viewer_audio_playback_with(gallery_mode, AudioPlaybackState::new)
}

fn viewer_audio_playback_with(
    gallery_mode: bool,
    open_output: impl FnOnce() -> AudioPlaybackState,
) -> AudioPlaybackState {
    if gallery_mode {
        AudioPlaybackState::without_output()
    } else {
        open_output()
    }
}

fn setup_audio_playback(mut commands: Commands, ui_gallery: Option<Res<ui_gallery::UiGalleryRun>>) {
    commands.insert_resource(viewer_audio_playback(ui_gallery.is_some()));
}

/// Sizes Bevy's task pools so the async-compute pool can actually run
/// `decode_budget` concurrent decodes without preempting render/ECS threads.
///
/// Every poster and video first-frame decode is dispatched onto
/// `AsyncComputeTaskPool` by [`background_work::spawn_background`], and
/// Bevy's default policy caps that pool at 4 threads (25% of cores, hard
/// `max_threads: 4`). That cap sat below `--image-concurrency` at its default
/// of 12, so the decode budget could never be spent: the extra work simply
/// queued behind 4 threads, and raising `--image-concurrency` did nothing.
///
/// The pool is sized to the budget, bounded so the machine keeps
/// [`NON_DECODE_THREAD_RESERVE`] cores for rendering and systems, and never
/// shrinks below Bevy's own default.
fn media_decode_task_pool_options(decode_budget: usize) -> TaskPoolOptions {
    const BEVY_DEFAULT_ASYNC_COMPUTE_THREADS: usize = 4;
    const MAX_ECS_COMPUTE_THREADS: usize = 8;
    let total_threads = bevy::tasks::available_parallelism();
    let spare = total_threads.saturating_sub(NON_DECODE_THREAD_RESERVE);
    let decode_threads = decode_budget
        .min(spare)
        .max(BEVY_DEFAULT_ASYNC_COMPUTE_THREADS);
    let compute_threads = total_threads
        .saturating_sub(decode_threads + 2)
        .clamp(1, MAX_ECS_COMPUTE_THREADS)
        .min(total_threads.max(1));
    #[cfg(target_os = "linux")]
    let on_decode_spawn: Option<std::sync::Arc<dyn Fn() + Send + Sync + 'static>> =
        Some(std::sync::Arc::new(lower_background_worker_priority));
    #[cfg(not(target_os = "linux"))]
    let on_decode_spawn = None;
    TaskPoolOptions {
        async_compute: TaskPoolThreadAssignmentPolicy {
            min_threads: decode_threads,
            max_threads: decode_threads,
            // Ignored once min and max agree, but must stay in range.
            percent: 1.0,
            on_thread_spawn: on_decode_spawn,
            on_thread_destroy: None,
        },
        compute: TaskPoolThreadAssignmentPolicy {
            min_threads: compute_threads,
            max_threads: compute_threads,
            percent: 1.0,
            on_thread_spawn: None,
            on_thread_destroy: None,
        },
        ..default()
    }
}
pub(crate) const PRESENTATION_RENDER_LAYER: usize = 2;

/// Tracks a potential right-button look-drag so the cursor is hidden and
/// pinned only once real drag motion happens — a plain right click never
/// touches the cursor.
#[derive(Resource)]
pub(crate) struct RightDragCursorState {
    /// Cursor position (logical pixels) when the right button went down while
    /// the scene was live; `None` while the button is up or a fullscreen modal
    /// (`menu_open`) was open.
    anchor: Option<Vec2>,
    /// Raw motion magnitude accumulated since the press, before the drag threshold.
    accumulated_motion: f32,
    /// Raw motion vector buffered while below the drag threshold, flushed as
    /// soon as the gesture classifies as a look-drag so no motion is lost and
    /// sub-threshold plain clicks never nudge the camera.
    pending_delta: Vec2,
    /// Camera-look pointer delta classified for this frame (including a fast
    /// flick that crosses the threshold on the release frame, or final motion
    /// arriving on the release frame of an established look-drag).
    look_delta: Vec2,
    /// The threshold was crossed: the cursor is hidden and pinned to the
    /// center of the view, under the look crosshair, until release.
    dragging: bool,
    /// Cursor position queued to be applied one frame after `CursorGrabMode::None`
    /// on Windows, where Bevy applies `Window::set_cursor_position` before
    /// `CursorOptions::grab_mode` in the same frame and winit's Win32 lock still
    /// confines the physical pointer to one pixel until unlock completes.
    pending_cursor_restore: Option<Vec2>,
    /// Defer cursor restoration until the frame after unlock (true on Windows,
    /// false on Wayland/Linux/macOS where locked-cursor position hints must be
    /// submitted on the unlock frame).
    defer_cursor_restore: bool,
}

impl Default for RightDragCursorState {
    fn default() -> Self {
        Self {
            anchor: None,
            accumulated_motion: 0.0,
            pending_delta: Vec2::ZERO,
            look_delta: Vec2::ZERO,
            dragging: false,
            pending_cursor_restore: None,
            defer_cursor_restore: cfg!(target_os = "windows"),
        }
    }
}

impl RightDragCursorState {
    /// The view is being dragged around: the pointer holds still at the
    /// center of the view while the scene sweeps under it.
    pub(crate) fn look_dragging(&self) -> bool {
        self.dragging
    }

    /// True while the cursor is pinned for look-drag or waiting one frame for
    /// a deferred post-unlock restore, so active selection drags stay anchored
    /// instead of reading the center-warped pointer.
    pub(crate) fn cursor_locked_or_restoring(&self) -> bool {
        self.dragging || self.pending_cursor_restore.is_some()
    }

    /// Classified camera-look motion delta for this frame.
    pub(crate) fn look_delta(&self) -> Vec2 {
        self.look_delta
    }

    #[cfg(test)]
    pub(crate) fn set_look_dragging_for_test(&mut self, dragging: bool) {
        self.dragging = dragging;
    }

    #[cfg(test)]
    pub(crate) fn set_defer_cursor_restore_for_test(&mut self, defer: bool) {
        self.defer_cursor_restore = defer;
    }
}

/// Frees a large value off the main thread; deallocating tens of thousands
/// of small allocations is itself a frame-visible cost.
fn drop_in_background<T: Send + 'static>(value: T) {
    spawn_background(move || drop(value));
}

fn point_cloud_point_size(bounds: &Bounds3) -> f32 {
    (bounds.max_extent * 0.01).clamp(0.08, 0.35)
}

#[derive(Resource)]
struct SceneRenderTarget {
    image: Handle<Image>,
}

#[derive(Component)]
struct RenderedSceneCanvas;

#[derive(Component)]
struct PresentationCamera;

type BillboardEntitiesQuery<'w, 's> =
    Query<'w, 's, (Entity, &'static MediaBillboard), Without<discover_world::DiscoverBillboard>>;
type FlyCameraTransformQuery<'w, 's> =
    Query<'w, 's, (&'static mut Transform, &'static mut FlyCamera)>;
#[derive(SystemParam)]
struct FlyCameraInput<'w> {
    time: Res<'w, Time>,
    controls: ControlInput<'w>,
}

type FlyCameraProjectionQuery<'w, 's> = Query<'w, 's, &'static mut Projection, With<FlyCamera>>;

fn startup_sources(
    perf_roots: Option<&str>,
    saved_sources: impl FnOnce() -> Vec<spatial_api::SourceEntry>,
) -> Result<Vec<spatial_api::SourceEntry>> {
    match perf_roots {
        Some(roots) => {
            let roots: Vec<String> =
                serde_json::from_str(roots).context("Invalid performance catalog roots")?;
            Ok(roots.into_iter().map(local_folder_entry).collect())
        }
        // Never start or resume demo downloads just because the viewer reopened.
        None => Ok(saved_sources()
            .into_iter()
            .filter(|entry| !sources_store::is_animal_demo(entry))
            .collect()),
    }
}

fn main() -> Result<()> {
    desktop_windows::maybe_run_input_helper_from_args();
    let args = ViewerArgs::parse()?;
    let mut app = build_app(
        args,
        splat::dlss::create_render_device,
        viewer_default_plugins,
    )?;
    match app.run() {
        AppExit::Success => Ok(()),
        AppExit::Error(code) => anyhow::bail!("viewer exited with error code {code}"),
    }
}

/// Builds the whole viewer, up to running it. `app_start_tests` builds it here
/// too, so every plugin and system belongs in this function and not in `main`.
///
/// Only the graphics device and Bevy's default plugins are the caller's, since
/// those need a GPU and a desktop.
fn build_app(
    args: ViewerArgs,
    create_render_device: impl FnOnce(Backends) -> (RenderCreation, splat::dlss::DlssCapability),
    default_plugins: impl FnOnce(usize, RenderCreation) -> PluginGroupBuilder,
) -> Result<App> {
    let gallery_mode = args.ui_gallery.is_some();
    let client = match &args.api_token {
        Some(token) => SpatialApiClient::new(&args.api).with_token(token),
        None => SpatialApiClient::new(&args.api),
    };
    let health = if gallery_mode {
        ui_gallery::offline_health()
    } else {
        let health = client
            .health()
            .with_context(|| format!("Failed to reach viewer API at {}", args.api))?;
        if health.status != "ok" {
            bail!("Viewer API returned non-ok status: {}", health.status);
        }
        health
    };

    let plugins_supported = health
        .capabilities
        .iter()
        .any(|capability| capability == spatial_api::CAPABILITY_PLUGINS_V1);
    let viewer_plugins_supported = health
        .capabilities
        .iter()
        .any(|capability| capability == spatial_api::CAPABILITY_VIEWER_PLUGINS_V1);
    let supports_dynamic_sources = health
        .capabilities
        .iter()
        .any(|capability| capability == spatial_api::CAPABILITY_DYNAMIC_SOURCES_V1);
    let supports_item_actions = health
        .capabilities
        .iter()
        .any(|capability| capability == spatial_api::CAPABILITY_ITEM_ACTIONS_V1);
    let mut plugins_client_task = plugins_client::PluginsClientTask::default();
    plugins_client_task.set_viewer_plugins_supported(viewer_plugins_supported);
    let session = SessionStreamTask::from_health(health, args.session_vram_budget_mib);
    let session_viewport = session
        .as_ref()
        .is_some_and(SessionStreamTask::supports_viewport);
    let rootless = session.as_ref().is_some_and(SessionStreamTask::rootless);

    // No catalog is loaded at startup: the scene starts empty and the last
    // used roots (if any) are loaded through the start menu's background
    // task once the app is running, so the window appears immediately.
    let projection = ProjectionPage {
        axis_labels: [None, None, None],
        axis_pole_labels: None,
        score_label: None,
        cap_table: Vec::new(),
        offset: 0,
        limit: args.limit,
        total: 0,
        points: Vec::new(),
    };
    let image_points: Vec<BillboardPoint> = Vec::new();
    let bounds = bounds_of(image_points.iter().map(|point| point.position));
    let cell = BILLBOARD_WORLD_SIZE;
    let nearest_gap =
        estimate_smallest_axis_gap(image_points.iter().map(|point| point.position)).unwrap_or(cell);
    let camera_speed = navigation_speed(nearest_gap, cell);
    let navigation_reference_distance = cell.max(BILLBOARD_WORLD_SIZE).max(1.0);
    let initial_view_distance = initial_camera_distance(cell, BILLBOARD_WORLD_SIZE);
    let axis_labels = projection
        .axis_labels
        .clone()
        .map(Option::unwrap_or_default);
    // A performance run names its roots and never fetches URLs.
    let perf_roots = std::env::var_os("SPATIAL_VIEWER_PERF_CONFIG")
        .map(|_| {
            std::env::var(performance::PERF_ROOTS_ENV).with_context(|| {
                format!("Performance run requires {}", performance::PERF_ROOTS_ENV)
            })
        })
        .transpose()?;
    let restored_catalog = RestoredCatalog {
        sources: if gallery_mode {
            Vec::new()
        } else {
            startup_sources(perf_roots.as_deref(), load_last_sources)?
        },
        ..default()
    };

    if rootless && restored_catalog.sources.is_empty() {
        println!("Opening a catalog session.");
    } else if restored_catalog.sources.is_empty() {
        println!("No previous catalog to restore; open Sources on the catalog panel to load one.");
    } else {
        println!(
            "Restoring last catalog from {} source(s):",
            restored_catalog.sources.len()
        );
        for entry in &restored_catalog.sources {
            println!("  {}", describe_source(entry, None).replace('\n', " | "));
        }
    }
    if let Some(session) = &session {
        let (bytes, _) = session.gpu_policy(args.texture_budget_mib as usize * 1024 * 1024);
        println!(
            "Session texture VRAM ceiling: {} MiB",
            bytes / (1024 * 1024)
        );
    }
    let texture_side = if args.max_texture_side == 0 {
        "source".to_owned()
    } else {
        format!("{} px max", args.max_texture_side)
    };
    println!(
        "Media loading: {} MiB texture VRAM budget, {} local decode workers, {texture_side} resolution, billboard size {:.2}",
        args.texture_budget_mib, args.image_concurrency, BILLBOARD_WORLD_SIZE
    );

    // Video playback streams on threads of its own (see `ffmpeg_pipe`), so
    // the pool and its budget serve image loads alone.
    let decode_budget = args.image_concurrency;
    println!(
        "Media decode: {} async-compute threads for a decode budget of {decode_budget} ({} logical cores)",
        media_decode_task_pool_options(decode_budget)
            .async_compute
            .max_threads,
        bevy::tasks::available_parallelism(),
    );

    let mut app = App::new();
    if let Some(session) = session {
        app.insert_resource(session);
    }
    let measuring = gallery_mode
        || args.benchmark_seconds.is_some()
        || std::env::var_os(performance::PERF_CONFIG_ENV).is_some();
    // Benchmark and harness runs neither follow nor change the user's
    // arrangements.
    let arrangements = if measuring {
        ArrangementStore::in_memory()
    } else {
        ArrangementStore::load()
    };
    // Nor the user's control bindings: the harness presses the default keys.
    let (controls_store, control_bindings) = if measuring {
        ControlsStore::in_memory()
    } else {
        ControlsStore::load()
    };
    if let Some(seconds) = args.benchmark_seconds {
        app.insert_resource(benchmark::HeadlessBenchmark::new(seconds));
    }
    // Nor are such runs asked to install anything.
    if !measuring {
        app.insert_resource(components::Components::load());
    }
    // Loaded before the UI starts, so the settings screen opens on the
    // remembered values. Benchmark and harness runs neither follow nor
    // change the user's settings.
    let mut settings = if measuring {
        media_settings::LoadedSettings {
            media: MediaSettings::in_memory(),
            playback: PlaybackSettings::default(),
            audio: AudioSettings::default(),
            animations: AnimationSettings::default(),
            view: ViewSettings::default(),
            downloads: DownloadSettings::default(),
            font: FontSettings::default(),
        }
    } else {
        MediaSettings::load()
    };

    // Create the render device before `DefaultPlugins` so NGX Vulkan instance
    // and device extensions are registered when compiled with `--features dlss`.
    let (render_creation, dlss_capability) = create_render_device(preferred_render_backends());
    let dlss5_capability = splat::dlss5::probe_dlss5_capability();

    let splat_quality = args
        .splat_quality
        .unwrap_or_else(|| settings.media.splat_quality());
    if args.splat_quality.is_some() && !measuring {
        settings.media.set_splat_quality(splat_quality);
    }
    if !measuring {
        settings
            .media
            .apply_tile_cache_cli_overrides(args.tile_cache_enabled, args.tile_cache_budget_mib);
    }
    let gaussian_splats = args.renderer == RendererKind::Splats;
    // Billboards only upscale via the whole-view HDR path, and DLSS 5 operates
    // on linear HDR `Rgba16Float`; auto-enable HDR (ungraded by default) when
    // requested via CLI.
    let hdr = args.hdr || (args.dlss.is_enabled() && !gaussian_splats) || args.dlss5;
    let tonemapping = args.tonemapping.unwrap_or(ExperimentalTonemapping::None);
    let experimental_settings = ExperimentalSettings {
        gaussian_splats,
        splat_quality,
        splat_gaussians_per_pixel: args.splat_lod.unwrap_or(DEFAULT_SPLAT_GAUSSIANS_PER_PIXEL),
        splat_fill_radius: args.splat_fill_radius.unwrap_or(DEFAULT_SPLAT_FILL_RADIUS),
        splat_jitter: args.splat_jitter.unwrap_or(true),
        splat_history_blend_override: args.splat_history_blend,
        splat_budget_mib: args.splat_budget_mib,
        dlss_quality: args.dlss,
        dlss_feature: args.dlss_feature,
        dlss5_enabled: args.dlss5,
        dlss5_passes: args.dlss5_passes,
        dlss5_dragged_passes: None,
        dlss5_style: args.dlss5_style,
        dlss5_intensity: args.dlss5_intensity,
        dlss5_temporal: args.dlss5_temporal,
        hdr,
        tonemapping,
        status: ExperimentalStatus {
            dlss_compiled: dlss_capability.compiled,
            dlss_sr_supported: dlss_capability.super_resolution,
            dlss_rr_supported: dlss_capability.ray_reconstruction,
            dlss_unavailable_reason: dlss_capability.unavailable_reason.clone(),
            dlss5_available: dlss5_capability.available,
            dlss5_unavailable_reason: dlss5_capability.unavailable_reason.clone(),
            ..default()
        },
    };

    let mut startup_notices = ViewerNotices::default();
    if args.dlss.is_enabled() && !dlss_capability.super_resolution {
        let reason = experimental_settings.dlss_unavailable_message();
        let message = format!(
            "DLSS '{}' requested, but unavailable: {reason}",
            args.dlss.label()
        );
        eprintln!("{message}");
        startup_notices.post(message);
    } else if let Some(note) = experimental_settings.effective_dlss().fallback_note {
        eprintln!("{note}");
        startup_notices.post(note);
    }
    if args.dlss5 && !dlss5_capability.available {
        let reason = experimental_settings.dlss5_unavailable_message();
        let message = format!("DLSS 5 requested, but unavailable: {reason}");
        eprintln!("{message}");
        startup_notices.post(message);
    }
    if gaussian_splats {
        println!(
            "Renderer: experimental Gaussian splats ({} MiB budget, {} ({} passes), LOD {:.1}/px)",
            experimental_settings.splat_budget_mib,
            experimental_settings.splat_quality.label(),
            experimental_settings.splat_quality.pass_count(),
            experimental_settings.splat_gaussians_per_pixel,
        );
    }

    let mut splat_settings =
        splat::SplatSettings::default().with_budget_mib(experimental_settings.splat_budget_mib);
    apply_experimental_to_splat_settings(&experimental_settings, &mut splat_settings);

    if let Some(path) = args.screenshot.clone() {
        app.insert_resource(benchmark::HeadlessScreenshot::new(path));
    }
    if let Some(dir) = args.ui_gallery.clone() {
        app.insert_resource(ui_gallery::UiGalleryRun::new(dir));
    }

    #[allow(clippy::disallowed_methods)]
    let clear_color = ClearColor(Color::srgb(0.025, 0.027, 0.032));
    app.insert_resource(clear_color)
        .insert_resource(dlss_capability)
        .insert_resource(dlss5_capability)
        .insert_resource(experimental_settings)
        .insert_resource(settings.audio)
        .insert_resource(settings.playback)
        .insert_resource(settings.animations)
        .insert_resource(settings.view)
        .insert_resource(settings.downloads)
        .insert_resource(settings.font)
        .insert_resource(settings.media.graphics().with_launch_solari(args.solari))
        .insert_resource(args.scenery(settings.media.scenery()))
        .init_resource::<HudVisibility>()
        .insert_resource(settings.media)
        .init_resource::<MediaProbes>()
        .insert_resource(item_actions::ItemActions::new(supports_item_actions))
        .insert_resource(catalog_load::DynamicSources(supports_dynamic_sources))
        .insert_resource(VideoPlaybackState::new(args.max_video_fps))
        .insert_resource(TileCacheOverrides {
            enabled: args.tile_cache_enabled,
            budget_mib: args.tile_cache_budget_mib,
            in_memory_only: measuring && args.tile_cache_enabled.is_none(),
        })
        .insert_resource(ExplorerScene {
            projection: projection.into(),
            bounds,
            image_points,
            client,
            projection_limit: args.limit,
            folders: FolderScene::default(),
            folder_generation: 0,
            catalog_generation: 0,
            texture_budget_mib: args.texture_budget_mib,
            image_concurrency: args.image_concurrency,
            max_texture_side: args.max_texture_side,
            billboard_world_size: BILLBOARD_WORLD_SIZE,
            camera_speed,
            navigation_reference_distance,
            initial_view_distance,
            axis_labels,
            debug_probe_billboard: args.debug_probe_billboard,
        })
        .insert_resource(ControlPanelState::new(args.controls.clone()))
        .insert_resource(restored_catalog)
        .init_resource::<FolderViewState>()
        .init_resource::<BillboardHover>()
        .init_resource::<WithheldPlaceholders>()
        .add_message::<FolderCommand>()
        .init_resource::<CatalogLoadTask>()
        .init_resource::<TrajectoryPaths>()
        .init_resource::<SessionHudState>()
        .insert_resource(InitialPlayerPlacement::with_pin(args.camera))
        .insert_resource(scenery::SceneryTime(args.scenery_time))
        .init_resource::<FolderPickTask>()
        .init_resource::<LastPickedFolder>()
        .init_resource::<UiInputCapture>()
        .insert_resource(control_bindings)
        .insert_resource(controls_store)
        .init_resource::<ControlInputState>()
        .init_resource::<BindingEditor>()
        .insert_resource(ControlsSheetState::with_session_viewport(session_viewport))
        .init_resource::<TextEntry>()
        .init_resource::<TypingFocus>()
        .init_resource::<RightDragCursorState>()
        .init_resource::<CameraFlight>()
        .init_resource::<FolderHandles>()
        .init_resource::<FolderRename>()
        .init_resource::<DropTargets>()
        .init_resource::<SelectionBox>()
        .init_resource::<ArrangementHistory>()
        .init_resource::<SearchControls>()
        .init_resource::<EditControls>()
        .init_resource::<SearchState>()
        .init_resource::<ScoreHudState>()
        .init_resource::<ScoreMatches>()
        .init_resource::<ScoreRimAssets>()
        .insert_resource(FolderControls::with_display(arrangements.folder_display()))
        .insert_resource(arrangements)
        .add_message::<WorldRightClick>()
        .init_resource::<BillboardMenuTarget>()
        .init_non_send_resource::<ClipboardHandle>()
        .add_plugins(ContextMenuPlugin::<BillboardMenuCommand>::default())
        .init_resource::<session_stream::SourceApprovalPromptState>()
        .add_plugins(ContextMenuPlugin::<session_stream::SourceApprovalMenuCommand>::default())
        .init_resource::<SelectionState>()
        .insert_resource(startup_notices)
        .add_message::<PlaceableMoved>()
        .init_resource::<SelectionHighlights>()
        .init_resource::<ImagePointIndex>()
        // Overwritten by setup_scene once the render device is known; present
        // from the start so the scheduler can never miss the resource.
        .init_resource::<BillboardTextureEncoding>()
        .init_resource::<TranslateGizmo>()
        .add_plugins(default_plugins(decode_budget, render_creation))
        .add_plugins(splat::SplatPlugin {
            settings: splat_settings,
            initially_active: gaussian_splats,
        })
        .add_plugins(HudStylePlugin {
            user_theme_path: if gallery_mode {
                None
            } else {
                catalog_session::user_state_directory()
                    .map(|directory| directory.join(USER_THEME_FILE_NAME))
            },
        })
        .add_plugins(spatial_viewer_ui::HudFramePlugin)
        .add_plugins(spatial_viewer_ui::MenuStylePlugin)
        .add_plugins(spatial_viewer_ui::ComboboxPlugin)
        .add_plugins(spatial_viewer_ui::PluginsPanelPlugin)
        .add_plugins(components::ComponentsPlugin)
        .insert_resource(plugins_client_task)
        .add_systems(
            Update,
            plugins_client::drive_plugins.run_if(not(resource_exists::<ui_gallery::UiGalleryRun>)),
        )
        .add_plugins(viewer_plugins::ViewerPluginsPlugin::default())
        .init_resource::<sources_client::SourcesClientTask>()
        .add_plugins((
            spatial_viewer_ui::DiscoverPanelPlugin,
            target_viewport::TargetViewportPlugin,
            discovery_previews::DiscoveryPreviewsPlugin,
            discovery_client::DiscoveryClientPlugin,
        ))
        .add_systems(
            Update,
            (
                discovery_client::drive.run_if(not(resource_exists::<ui_gallery::UiGalleryRun>)),
                spatial_viewer_ui::discovery_panel::display,
            )
                .chain(),
        )
        .add_systems(
            Update,
            sources_client::drive_sources
                .run_if(not(resource_exists::<ui_gallery::UiGalleryRun>))
                .after(spatial_viewer_ui::discovery_panel::input)
                .before(discovery_client::drive),
        )
        .add_systems(
            Update,
            ui_gallery::drive.run_if(resource_exists::<ui_gallery::UiGalleryRun>),
        )
        .add_systems(Update, media_settings::adopt_saved_settings)
        .add_plugins(FolderWallPlugin)
        .add_plugins(distance_indicator::DistanceIndicatorPlugin)
        .add_plugins(ImageMorphPlugin)
        .add_plugins(graphics::GraphicsPlugin)
        .add_plugins(scenery::SceneryPlugin)
        .add_plugins(spatial_viewer_ui::SceneryPanelPlugin)
        .add_plugins(PointCloudPlugin)
        .add_plugins(BaseAtlasPlugin)
        .add_plugins(HeroReadinessPlugin)
        .init_resource::<BillboardTierStore>()
        .init_resource::<CameraMotionTracker>()
        .init_resource::<FrameUploadBudget>()
        .add_plugins(video_texture::VideoTexturePlugin)
        .add_plugins(live_windows::LiveWindowsPlugin)
        .add_plugins(discover_world::DiscoverWorldPlugin)
        .add_plugins(performance::PerformanceHarnessPlugin)
        // Feeds the in-app catalog benchmark's hardware section. Sampling is
        // throttled internally and runs off the main thread.
        .add_plugins((
            bevy::diagnostic::SystemInformationDiagnosticsPlugin,
            bevy::render::diagnostic::RenderDiagnosticsPlugin,
        ))
        .init_resource::<benchmark::BenchmarkRun>()
        .add_systems(
            Startup,
            (setup_scene, disable_camera_msaa, setup_audio_playback).chain(),
        )
        .add_systems(PostUpdate, (disable_camera_msaa, sync_billboard_mip_bias))
        // Between the menu reading this frame's presses and redrawing, so a
        // command's effect shows the frame it is picked.
        .configure_sets(
            Update,
            (
                ContextMenuSystems::Input.after(show_look_crosshair),
                spatial_viewer_ui::PluginUiInputSystems.after(manage_right_drag_cursor),
            ),
        )
        .add_systems(
            Update,
            billboard_menu_systems()
                .after(manage_right_drag_cursor)
                .after(ContextMenuSystems::Input)
                .before(handle_axis_gizmo_clicks)
                .before(ContextMenuSystems::Render),
        )
        .add_systems(
            Update,
            drive_source_approvals
                .after(poll_session_stream)
                .after(ContextMenuSystems::Input)
                .before(ContextMenuSystems::Render),
        )
        .add_systems(
            Update,
            download_folder::choose_download_folder
                .before(billboard_menu::apply_billboard_menu_commands),
        )
        // Positions first, so the settings written on exit include them.
        .add_systems(
            Last,
            (
                remember_positions_on_exit,
                save_media_settings_on_exit,
                keep_arrangements_on_exit,
                flush_tile_cache_on_exit,
            )
                .chain(),
        )
        .add_systems(PreUpdate, pace_gpu_uploads)
        .add_systems(Update, enable_gpu_upload_budget_after_startup)
        // Sampled after bevy_ui focus so every Update system shares one
        // consistent picture of whether the pointer belongs to the UI.
        .add_systems(
            PreUpdate,
            update_ui_input_capture
                .after(bevy::ui::UiSystems::Focus)
                .after(spatial_viewer_ui::discovery_panel::apply_discover_pointer),
        )
        // Before anything reads input as actions, so double-taps and the
        // actions that toggle are current for the whole frame.
        .add_systems(
            PreUpdate,
            update_control_input_state
                .after(bevy::input::InputSystems)
                .after(update_ui_input_capture),
        )
        .init_resource::<performance::FrameStageProbe>()
        // Clears the previous frame's stamps before recording this one, so
        // the probe measures a single frame whether or not anything is
        // draining it.
        .add_systems(
            First,
            (
                session_stream::pace_yielded_frames.before(bevy::time::TimeSystems),
                performance::begin_frame_stages,
            )
                .chain(),
        )
        .add_systems(
            Update,
            (
                performance::stamp_stage("pre_update"),
                (collect_performance_metrics, enforce_min_window_size).chain(),
                (
                    handle_navigation_buttons,
                    handle_control_buttons,
                    handle_control_keyboard,
                    handle_text_entry_keyboard,
                    handle_control_dropdown_scroll,
                    // Rebuilds the widget subtree after this frame's clicks
                    // are applied and before anything queries the new
                    // entities, so a press is never lost to a rebuild.
                    rebuild_control_widgets,
                    handle_billboard_buttons,
                    handle_folder_buttons,
                    handle_edit_buttons,
                    (handle_search_buttons, handle_score_buttons).chain(),
                    apply_search_typing,
                    handle_debug_buttons,
                    handle_performance_buttons,
                    (
                        handle_pause_menu_buttons,
                        handle_window_picker_buttons,
                        handle_session_hud_buttons,
                    ),
                    (
                        handle_resolution_buttons,
                        spatial_viewer_ui::handle_graphics_buttons,
                        handle_font_settings_buttons,
                        handle_audio_buttons,
                    ),
                    (
                        handle_animation_buttons,
                        handle_experimental_buttons,
                        scroll_experimental_screen,
                    )
                        .chain(),
                    // Typing reaches the URL draft before the buttons read it.
                    (
                        apply_source_typing,
                        handle_start_menu_buttons,
                        spatial_viewer_ui::discovery_panel::input.before(toggle_pause_menu),
                    )
                        .chain(),
                    (
                        handle_controls_sheet_buttons,
                        // After the sheet's buttons, so the click that begins
                        // a capture is not taken for the binding.
                        capture_binding,
                        scroll_controls_sheet,
                    )
                        .chain(),
                    // Last, so keys stand down the frame typing starts.
                    update_typing_focus,
                )
                    .chain(),
                performance::stamp_stage("ui_buttons"),
                (
                    (
                        restore_last_catalog,
                        handle_start_menu_requests,
                        reset_catalog_layout,
                        poll_folder_pick_task,
                        apply_control_submit_requests,
                        performance::stamp_stage("menu_requests"),
                        apply_folder_requests,
                        apply_edit_requests,
                        poll_catalog_load_task,
                        poll_session_stream,
                        // After the poll, so a finished load frees the task
                        // for a relayout in the same frame.
                        apply_folder_changes,
                        download_folder::sync_media_probes
                            .before(billboard_menu::apply_billboard_menu_commands),
                        performance::stamp_stage("poll_catalog_load_task"),
                    )
                        .chain(),
                    (
                        apply_render_resolution_requests,
                        sync_render_target_presentation,
                        update_axis_gizmo_viewport,
                        apply_navigation_ui_requests,
                    )
                        .chain(),
                )
                    .chain(),
            )
                .chain(),
        )
        .add_systems(
            Update,
            (
                (
                    toggle_pause_menu,
                    // A wheel event can arrive with the pause shortcut.
                    fit_hud_right_column,
                    toggle_hud,
                    manage_right_drag_cursor,
                    show_look_crosshair,
                    handle_axis_gizmo_clicks,
                    update_axis_gizmo_hover,
                    update_axis_gizmo_face_highlight,
                    apply_axis_gizmo_requests,
                    fly_camera_controls,
                    teleport_on_arrow_keys,
                    fit_selection_to_view,
                    handle_trajectory_actions,
                    fly_camera_to_fit,
                    sync_axis_gizmo_camera,
                    refresh_axis_gizmo_labels,
                    sync_axis_gizmo_labels,
                    update_axis_gizmo_label_hover,
                )
                    .chain(),
                (
                    (
                        clear_stale_video_controls,
                        release_slider_drag,
                        handle_video_strip_input,
                        handle_video_keyboard,
                        (
                            forget_vanished_placeables,
                            handle_selection_and_drag,
                            apply_fly_speed_wheel,
                            select_everything_shown,
                        )
                            .chain(),
                        update_drop_targets,
                        update_billboard_hover,
                        apply_folder_commands,
                        apply_folder_rename,
                        record_arrangement_history,
                        (remember_camera_pose, keep_arrangements).chain(),
                        (run_search, navigate_scores).chain(),
                        reveal_hovered_videos,
                        sync_translate_gizmo,
                        advance_video_clocks,
                        sync_video_audio,
                        remember_playback_positions,
                        (save_media_settings, keep_control_bindings).chain(),
                        update_decode_budget,
                    )
                        .chain(),
                    (
                        performance::stamp_stage("ui_and_camera"),
                        (
                            sync_experimental_settings,
                            sync_renderer_handoff,
                            sync_scene_camera_experimental_pipeline,
                        )
                            .chain(),
                        receive_media_probes,
                        (
                            apply_session_gpu_policy,
                            apply_video_playback_frame.run_if(|loading: Res<ImageLoadingState>| {
                                !loading.uploads_paused()
                            }),
                            performance::stamp_stage("video_frames"),
                            // Enforce Base + Mid VRAM budgets BEFORE Hero budget
                            // partitioning and BEFORE PointCloud edits bake reveals.
                            enforce_billboard_atlas_budget.run_if(billboards_active),
                            // Unified per-frame differentiable tier classification
                            // across Base tiles, Mid tiles, and full-res Heroes.
                            schedule_tiered_billboard_loads
                                .run_if(billboards_active)
                                .run_if(not(morph_in_flight)),
                        )
                            .chain(),
                        performance::stamp_stage("schedule_image_loads"),
                        // Launching right after the spawn, so a revealed
                        // image never draws a frame at its final place.
                        (
                            receive_image_loads.run_if(billboards_active),
                            commit_ready_hero_billboards.run_if(billboards_active),
                            receive_base_tiles.run_if(billboards_active),
                            receive_mid_tiles.run_if(billboards_active),
                            show_broken_files.run_if(billboards_active),
                            sync_atlas_point_cloud_hiding.run_if(billboards_active),
                            #[cfg(debug_assertions)]
                            tier_classifier::debug_audit_tier_store.run_if(billboards_active),
                            launch_revealed_images,
                        )
                            .chain(),
                        performance::stamp_stage("receive_image_loads"),
                        publish_image_loading_stats,
                        (
                            face_billboards_to_camera,
                            // After facing, which skips work while the
                            // camera holds still: these re-face what they
                            // move.
                            animate_billboards,
                            animate_retiring_billboards,
                            report_session_viewport,
                            sync_folder_shells,
                            animate_folder_shells,
                            sync_folder_labels,
                            place_folder_handles,
                            // Before the point cloud bakes this frame's
                            // rebuilt chunks.
                            withhold_revealed_placeholders,
                            release_withheld_placeholders,
                        )
                            .chain(),
                        // Strips follow this frame's billboard poses and
                        // visibility, so they never trail a moving view.
                        (
                            apply_billboard_visibility,
                            sync_video_strips,
                            // Labels first: layout right-aligns each label
                            // by its freshly rendered width.
                            update_video_strip_labels,
                            layout_video_strip_parts,
                        )
                            .chain(),
                        performance::stamp_stage("billboard_transforms"),
                        spawn_visible_coordinate_labels,
                        update_billboard_coordinate_label_visibility,
                        (sync_selection_highlights, sync_score_rims).chain(),
                        performance::stamp_stage("labels_and_selection"),
                        apply_point_cloud_slice,
                        (update_score_point_colors, apply_point_cloud_edits).chain(),
                        (
                            update_view_bounds,
                            sync_base_atlas_frame,
                            sync_trajectory_overlay,
                        )
                            .chain(),
                        performance::stamp_stage("point_cloud"),
                    )
                        .chain(),
                    // Reads the stage probe for the update that just ran, so
                    // it is ordered after every `stamp_stage` above.
                    (
                        benchmark::run_benchmark,
                        (
                            benchmark::drive_headless_benchmark,
                            benchmark::sweep_camera_for_headless_benchmark,
                        )
                            .chain()
                            .run_if(resource_exists::<benchmark::HeadlessBenchmark>),
                        benchmark::drive_headless_screenshot
                            .run_if(resource_exists::<benchmark::HeadlessScreenshot>),
                    )
                        .chain(),
                )
                    .chain(),
            )
                .chain()
                // Reads input as actions, so after this frame's typing and
                // capture state is settled: the key that ends a capture or an
                // edit must not also reach the world or the pause menu.
                .after(poll_session_stream),
        )
        .configure_sets(
            Update,
            splat::SplatUpdateSet
                .after(sync_scene_camera_experimental_pipeline)
                .before(apply_point_cloud_edits),
        )
        .add_systems(
            Update,
            (
                update_navigation_text,
                update_control_text,
                update_billboard_text,
                update_folder_text,
                (update_search_text, update_score_hud, update_session_hud).chain(),
                update_debug_text,
                update_performance_text,
                update_resolution_text,
                spatial_viewer_ui::update_graphics_ui,
                update_font_settings_ui,
                update_audio_text,
                update_animation_text,
                update_experimental_text,
                update_start_text,
                update_window_picker_text,
                update_viewer_notices,
            )
                .chain()
                .after(face_billboards_to_camera)
                // Separately registered from the button chain, so without
                // this edge nothing orders these after the widget rebuild:
                // they would query a subtree whose despawn/spawn commands
                // had not been applied yet.
                .after(rebuild_control_widgets),
        )
        .add_systems(
            Update,
            (
                update_navigation_panels,
                update_control_panels,
                update_billboard_panels,
                update_folder_panels,
                update_search_panels,
                update_debug_panels,
                update_performance_panels,
                update_pause_panels,
                update_animation_panels,
                update_start_panels,
                update_window_picker_panels,
                update_perf_graph_bars,
                update_rename_prompt,
                update_controls_sheet,
                update_hud_panels,
                update_selection_box,
            )
                .chain()
                .after(face_billboards_to_camera)
                // Separately registered from the button chain, so without
                // this edge nothing orders these after the widget rebuild:
                // they would query a subtree whose despawn/spawn commands
                // had not been applied yet.
                .after(rebuild_control_widgets),
        )
        .add_systems(
            Update,
            (
                update_navigation_button_colors,
                update_control_button_colors,
                update_billboard_button_colors,
                update_folder_button_colors,
                update_edit_button_colors,
                update_search_button_colors,
                update_debug_button_colors,
                update_performance_button_colors,
                update_pause_button_colors,
                update_resolution_button_colors,
                update_animation_button_colors,
                update_experimental_button_colors,
                update_controls_sheet_colors,
                update_start_button_colors,
                update_window_picker_button_colors,
            )
                .chain()
                .after(face_billboards_to_camera)
                // Separately registered from the button chain, so without
                // this edge nothing orders these after the widget rebuild:
                // they would query a subtree whose despawn/spawn commands
                // had not been applied yet.
                .after(rebuild_control_widgets),
        )
        .add_systems(
            PostUpdate,
            (
                performance::stamp_stage("update_end").before(TransformSystems::Propagate),
                performance::stamp_stage("post_update")
                    .in_set(performance::PostUpdateProbeSet)
                    .after(TransformSystems::Propagate)
                    .after(bevy::ui::UiSystems::Layout),
            ),
        );

    app.world_mut()
        .resource_mut::<spatial_viewer_ui::PluginsPanel>()
        .set_supported(plugins_supported);

    Ok(app)
}

/// Picks the billboard texture format from the device that was actually
/// negotiated, rather than from what was asked for.
///
/// Falls back to RGBA8 — four times the VRAM — on an adapter without
/// `TEXTURE_COMPRESSION_BC`, and says so, because silently using 4x the
/// memory would look like a capacity bug rather than a missing feature.
///
/// Also reads back the device's `max_texture_dimension_2d`, which bounds how
/// large a source image may be decoded. A billboard's texture is one
/// contiguous surface, so unlike the tile grid this replaced, that limit now
/// applies to the whole image rather than to a single 1024 px tile.
fn detect_billboard_texture_encoding(device: Option<&RenderDevice>) -> BillboardTextureEncoding {
    let Some(device) = device else {
        eprintln!("No render device available; billboard textures fall back to uncompressed RGBA8");
        return BillboardTextureEncoding {
            format: BillboardTextureFormat::Rgba8,
            ..default()
        };
    };
    let format = if device
        .features()
        .contains(bevy::render::settings::WgpuFeatures::TEXTURE_COMPRESSION_BC)
    {
        BillboardTextureFormat::Bc7
    } else {
        eprintln!(
            "GPU does not support BC texture compression;              billboard textures fall back to uncompressed RGBA8 (4x the VRAM)"
        );
        BillboardTextureFormat::Rgba8
    };
    BillboardTextureEncoding {
        format,
        max_texture_side: device.limits().max_texture_dimension_2d,
    }
}

#[allow(clippy::too_many_arguments)]
fn setup_scene(
    mut commands: Commands,
    scene: Res<ExplorerScene>,
    experimental: Res<ExperimentalSettings>,
    render_device: Option<Res<RenderDevice>>,
    adapter: Option<Res<RenderAdapterInfo>>,
    mut initial_player_placement: ResMut<InitialPlayerPlacement>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut point_cloud_materials: ResMut<Assets<PointCloudMaterial>>,
    mut wall_materials: ResMut<Assets<FolderWallMaterial>>,
    mut color_materials: ResMut<Assets<ColorMaterial>>,
    mut images: ResMut<Assets<Image>>,
    media_settings: Res<MediaSettings>,
    windows: Query<&Window, With<PrimaryWindow>>,
    session: Option<Res<SessionStreamTask>>,
    mut base_setup: BaseAtlasSetup,
) {
    // DLSS can select the device before the file logger exists. Record the
    // final adapter here so a switch to an integrated GPU is visible in logs.
    if let Some(adapter) = adapter {
        info!(
            "Rendering on {} ({:?}, {:?}), driver {} {}",
            adapter.name, adapter.device_type, adapter.backend, adapter.driver, adapter.driver_info
        );
    }
    let texture_encoding = detect_billboard_texture_encoding(render_device.as_deref());
    let max_array_layers = render_device
        .as_deref()
        .map_or(256, |device| device.limits().max_texture_array_layers);
    base_setup
        .atlas
        .configure_device(texture_encoding, max_array_layers);
    println!(
        "Billboard textures: {:?}, up to {} px per side",
        texture_encoding.format, texture_encoding.max_texture_side
    );
    commands.insert_resource(texture_encoding);

    let bounds = scene.bounds;
    let point_size = point_cloud_point_size(&bounds);
    let billboard_mesh = create_billboard_mesh(&mut meshes, scene.billboard_world_size);
    let billboard_mesh_handle = billboard_mesh.0.clone();
    let render_resolution = RenderResolutionSettings::default();
    let window_size = windows
        .single()
        .map(|window| window.resolution.physical_size())
        .unwrap_or_else(|_| UVec2::new(1600, 1000));
    let window_logical_size = windows
        .single()
        .map(|window| window.resolution.size())
        .unwrap_or_else(|_| Vec2::new(1600.0, 1000.0));
    let render_target_image = images.add(create_scene_render_target_image(
        render_resolution.target_size(window_size),
    ));
    let scene_render_target = SceneRenderTarget {
        image: render_target_image.clone(),
    };
    commands.insert_resource(billboard_mesh);
    if let Some(hero_readiness) = base_setup.hero_readiness.as_deref_mut() {
        let warmup = spawn_hero_pipeline_warmup(
            &mut commands,
            &billboard_mesh_handle,
            texture_encoding.format,
            &mut images,
            &mut materials,
        );
        hero_readiness.set_warmup_entity(warmup);
        let (atlas_opaque, atlas_masked) = spawn_atlas_pipeline_warmup(
            &mut commands,
            &mut meshes,
            &images,
            &base_setup.storage_buffers,
            &mut base_setup.materials,
            &mut base_setup.bridge,
        );
        hero_readiness.set_atlas_warmup_entities(atlas_opaque, atlas_masked);
        base_setup
            .atlas
            .set_pipeline_ready_flag(hero_readiness.atlas_pipeline_ready());
    }
    commands.insert_resource(BillboardWorldSize(scene.billboard_world_size));
    commands.insert_resource(FolderShellAssets::new(
        &mut meshes,
        &mut wall_materials,
        scene.billboard_world_size,
    ));
    commands.insert_resource(FolderHandleAssets::new(
        &mut meshes,
        &mut images,
        &mut materials,
    ));
    commands.insert_resource(billboard_axis_labels(&scene.projection.axis_labels));
    commands.insert_resource(scene_render_target);
    let slider_budget = scene.texture_budget_mib as usize * 1024 * 1024;
    let mut loading = ImageLoadingState::new(
        scene.image_points.clone(),
        slider_budget,
        scene.image_concurrency,
        scene.max_texture_side,
    );
    loading.configure_encoding(texture_encoding, scene.max_texture_side);
    if let Some(session) = &session {
        let (budget, yielding) = session.gpu_policy(slider_budget);
        let constrained = session.gpu_policy_is_constrained(slider_budget);
        loading.set_session_gpu_policy_constrained(budget, yielding, constrained);
    }
    let hero_side_cap = loading.effective_hero_side_cap();
    let effective_budget = loading.total_texture_budget_bytes();
    let loading_uploads_paused = loading.uploads_paused();
    let any_scored = loading.any_scored();
    let mut initial_classifier_bytes: Vec<(usize, usize)> = Vec::new();
    for point in &scene.image_points {
        if point.is_decodable() {
            initial_classifier_bytes.push((point.image_id, loading.point_texture_bytes(point)));
        }
    }
    commands.insert_resource(loading);
    commands.insert_resource(NavigationSettings::new(
        scene.camera_speed,
        scene.navigation_reference_distance,
    ));
    commands.insert_resource(NavigationTargets::from_positions(
        scene.image_points.iter().map(|point| point.position),
    ));
    commands.insert_resource(ImagePointIndex::new(&scene.image_points));
    commands.insert_resource(BillboardFacingSettings::default());
    let in_memory_only = base_setup
        .overrides
        .as_deref()
        .is_some_and(|o| o.in_memory_only);
    let tile_cache_enabled = if in_memory_only {
        false
    } else {
        base_setup
            .overrides
            .as_deref()
            .and_then(|o| o.enabled)
            .unwrap_or_else(|| media_settings.tile_cache_enabled())
    };
    let tile_cache_budget_mib = base_setup
        .overrides
        .as_deref()
        .and_then(|o| o.budget_mib)
        .unwrap_or_else(|| media_settings.tile_cache_budget_mib())
        .clamp(
            spatial_viewer_ui::MIN_TILE_CACHE_MIB,
            spatial_viewer_ui::MAX_TILE_CACHE_MIB,
        );
    commands.insert_resource(BillboardControls {
        grow_on_hover: media_settings.grow_on_hover(),
        texture_sharpness: media_settings.texture_sharpness(),
        tile_cache_enabled,
        tile_cache_budget_mib,
        ..BillboardControls::new(
            scene.texture_budget_mib.clamp(
                spatial_viewer_ui::MIN_TEXTURE_BUDGET_MIB,
                spatial_viewer_ui::MAX_TEXTURE_BUDGET_MIB,
            ),
            scene.max_texture_side,
        )
    });
    let mut base_loader = if in_memory_only {
        BaseTileLoader::in_memory(scene.image_concurrency)
    } else {
        BaseTileLoader::open_with_config(
            TileCacheConfig::new(tile_cache_enabled, tile_cache_budget_mib),
            scene.image_concurrency,
        )
    };
    let mut mid_loader = MidTileLoader::new();
    let splat_starting = base_setup
        .splat_active
        .as_deref()
        .is_some_and(|active| active.0);
    if splat_starting {
        base_setup.tiers.rebuild_for_points(&[], false, |_| 0);
        base_setup.atlas.set_active(
            false,
            &mut base_setup.bridge,
            &mut base_setup.materials,
            &mut base_setup.tiers,
        );
    } else {
        let mut bytes_by_id = initial_classifier_bytes
            .into_iter()
            .collect::<std::collections::HashMap<_, _>>();
        base_setup
            .tiers
            .rebuild_for_points(&scene.image_points, any_scored, |point| {
                bytes_by_id
                    .remove(&point.image_id)
                    .unwrap_or(4 * 1024 * 1024)
            });
        base_setup.atlas.rebuild_for_points_with_cap(
            &mut commands,
            &mut meshes,
            &images,
            &base_setup.storage_buffers,
            &mut base_setup.materials,
            &mut base_setup.bridge,
            &scene.image_points,
            scene.billboard_world_size,
            effective_budget,
            hero_side_cap,
            false,
            &mut base_setup.tiers,
        );
        let _ = base_loader.reset_for_points(
            &scene.image_points,
            Some(&base_setup.video_times),
            &base_setup.atlas,
            scene.image_concurrency,
            true,
            loading_uploads_paused,
            &mut base_setup.tiers,
        );
        mid_loader.reset_for_points(
            &scene.image_points,
            Some(&base_setup.video_times),
            &base_setup.atlas,
            &mut base_setup.tiers,
        );
    }
    commands.insert_resource(base_loader);
    commands.insert_resource(mid_loader);
    let decodable = scene
        .image_points
        .iter()
        .filter(|point| point.is_decodable())
        .count();
    commands.insert_resource(BillboardStats {
        entity_count: decodable,
        pending: decodable,
        ..default()
    });
    commands.insert_resource(DebugSettings::default());
    commands.insert_resource(BenchmarkControls::default());
    commands.insert_resource(PerformanceMetrics::default());
    commands.insert_resource(PauseMenuState::default());
    commands.insert_resource(render_resolution);
    let mut start_menu = StartMenuState::default();
    start_menu.rootless = session.as_ref().is_some_and(|session| session.rootless());
    commands.insert_resource(start_menu);
    commands.insert_resource(SourcesForm::default());
    commands.insert_resource(AxisGizmoState::default());
    commands.insert_resource(VideoControlsState::default());
    let label_font = Some(load_label_font());
    spawn_boundary_walls(
        &mut commands,
        &mut meshes,
        &mut materials,
        &mut images,
        label_font.as_ref(),
    );
    commands.insert_resource(BillboardLabelFont(label_font.clone()));
    commands.insert_resource(VideoControlsFont(label_font));
    commands.insert_resource(VideoStripAssets::new(&mut meshes, &mut materials));
    // Images keep their configured worker ceiling when no videos play; the
    // headroom is what simultaneous video playback may add on top.
    commands.insert_resource(DecodeBudget::new(scene.image_concurrency));
    commands.insert_resource(ViewBounds::default());
    let mut cloud = PointCloud::default();
    cloud.rebuild(
        &mut commands,
        &mut meshes,
        &base_setup.storage_buffers,
        &mut point_cloud_materials,
        &mut base_setup.point_cloud_bridge,
        point_cloud_points(&scene.image_points),
        point_size,
    );
    commands.insert_resource(cloud);
    spawn_render_target_presentation(
        &mut commands,
        &mut meshes,
        &mut color_materials,
        render_target_image.clone(),
        window_logical_size,
    );
    spawn_viewer_ui(&mut commands);
    spawn_look_crosshair(&mut commands);
    spawn_selection_box(&mut commands);
    spawn_axis_gizmo_3d(
        &mut commands,
        &mut meshes,
        &mut materials,
        &mut images,
        &scene.axis_labels,
    );

    let image_positions: Vec<Vec3> = scene
        .image_points
        .iter()
        .map(|point| point.position)
        .collect();
    let dense_center = median_position(&image_positions);
    let distance = scene.initial_view_distance;
    let mut camera_transform = Transform::default();
    let mut fly_camera = FlyCamera {
        yaw: 0.0,
        pitch: 0.0,
        sensitivity: 0.0025,
        velocity: Vec3::ZERO,
        velocity_response: CAMERA_VELOCITY_RESPONSE_PER_SECOND,
    };
    if !scene.projection.points.is_empty() {
        place_camera_at_initial_view(
            &mut camera_transform,
            &mut fly_camera,
            dense_center,
            distance,
        );
        initial_player_placement.positioned = true;
        initial_player_placement.record_placed(
            camera_transform.translation,
            fly_camera.yaw,
            fly_camera.pitch,
            scene.camera_speed,
        );
    }
    let scene_camera = commands
        .spawn((
            Camera3d::default(),
            Camera {
                order: -2,
                ..default()
            },
            RenderTarget::Image(render_target_image.into()),
            Projection::from(PerspectiveProjection {
                near: 0.1,
                far: scene_camera_far_plane(bounds.max_extent),
                ..default()
            }),
            Msaa::Off,
            camera_transform,
            fly_camera,
            discover_surface_mips::DiscoverSceneCamera,
            spatial_viewer_ui::HudViewCamera,
        ))
        .id();
    apply_experimental_camera_pipeline_on_spawn(&mut commands, scene_camera, &experimental);

    commands.spawn((
        graphics::Sun,
        graphics::shadows(),
        DirectionalLight {
            illuminance: 8_000.0,
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(
            bounds.center.x + bounds.max_extent,
            bounds.center.y + bounds.max_extent,
            bounds.center.z + bounds.max_extent,
        )
        .looking_at(dense_center, Vec3::Y),
    ));

    if scene.debug_probe_billboard {
        spawn_debug_probe_billboard(
            &mut commands,
            &mut images,
            &mut materials,
            billboard_mesh_handle,
            camera_transform,
            scene.billboard_world_size,
        );
    }
}

/// Spawns one billboard directly in front of the camera using the exact same
/// component shape as `image_loading::receive_image_loads`, with a
/// procedurally generated (no network/decode dependency) texture. Enabled via
/// `--debug-probe-billboard`; used to isolate whether the billboard rendering
/// pipeline itself works, independent of catalog data / navigation / async
/// image loading.
fn spawn_debug_probe_billboard(
    commands: &mut Commands,
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
    billboard_mesh: Handle<Mesh>,
    camera_transform: Transform,
    billboard_world_size: f32,
) {
    let camera_forward = camera_transform.rotation.mul_vec3(Vec3::NEG_Z);
    let camera_up = camera_transform.rotation.mul_vec3(Vec3::Y);
    let viewport_normal = camera_transform.rotation.mul_vec3(Vec3::Z);
    let probe_distance = billboard_world_size * 3.0;
    let probe_position = camera_transform.translation + camera_forward * probe_distance;
    let to_camera = (camera_transform.translation - probe_position).normalize();
    let rotation = billboard_rotation(
        to_camera,
        viewport_normal,
        camera_up,
        BillboardFacingAxis::Y,
    );

    let texture_handle = images.add(create_probe_texture());
    let material_handle = materials.add(StandardMaterial {
        base_color_texture: Some(texture_handle.clone()),
        alpha_mode: AlphaMode::Opaque,
        unlit: false,
        ..default()
    });

    println!("Debug probe billboard spawned at {probe_position:?}");

    commands.spawn((
        Mesh3d(billboard_mesh),
        MeshMaterial3d(material_handle.clone()),
        Transform {
            translation: probe_position,
            rotation,
            ..default()
        },
        MediaBillboard {
            image_id: usize::MAX,
            point_key: None,
            primary_rev: 0,
            settings_key: "debug-probe".into(),
            path: "debug-probe".into(),
            is_video: false,
            duration_seconds: None,
            source_size: None,
            texture_side: 64,
            surface_assets: image_loading::BillboardSurfaceAssets {
                entity: None,
                texture_handle: Some(texture_handle),
                material_handle: Some(material_handle),
            },
        },
        Name::new("debug probe billboard"),
    ));
}

/// A high-contrast checkerboard so both UV mapping and basic visibility are
/// obvious in a screenshot, independent of the real image-decode pipeline.
fn create_probe_texture() -> Image {
    const SIZE: u32 = 64;
    const CELL: u32 = 8;
    let mut data = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let checker = ((x / CELL) + (y / CELL)).is_multiple_of(2);
            if checker {
                data.extend_from_slice(&[255, 0, 255, 255]);
            } else {
                data.extend_from_slice(&[0, 255, 0, 255]);
            }
        }
    }
    Image::new(
        Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
}

/// wgpu's DX12 backend removes the device with COMMAND_ALLOCATOR_RESET after
/// sustained texture creation/destruction (streamed billboards and video
/// frames), which freezes the window; Vulkan has no such failure. The
/// `WGPU_BACKEND` variable (wgpu's own override, e.g. `dx12`) still wins so
/// the backends can be compared.
fn preferred_render_backends() -> Backends {
    std::env::var("WGPU_BACKEND")
        .ok()
        .map(|value| render_backends_from_comma_list(&value))
        .filter(|backends| !backends.is_empty())
        .unwrap_or(Backends::VULKAN | Backends::METAL | Backends::GL)
}

/// Same spelling wgpu's own `WGPU_BACKEND` parser accepts (`vulkan`, `dx12`,
/// `metal`, `gl`, `webgpu`, `primary`, `secondary`, `all`, comma-separated).
fn render_backends_from_comma_list(value: &str) -> Backends {
    value
        .split(',')
        .map(|name| match name.trim().to_ascii_lowercase().as_str() {
            "vulkan" | "vk" => Backends::VULKAN,
            "dx12" | "d3d12" => Backends::DX12,
            "metal" | "mtl" => Backends::METAL,
            "opengl" | "gles" | "gl" => Backends::GL,
            "webgpu" => Backends::BROWSER_WEBGPU,
            "primary" => Backends::PRIMARY,
            "secondary" => Backends::SECONDARY,
            "all" => Backends::all(),
            _ => Backends::empty(),
        })
        .fold(Backends::empty(), |accumulated, backend| {
            accumulated | backend
        })
}

fn bevy_tonemapping(curve: ExperimentalTonemapping) -> Tonemapping {
    match curve {
        ExperimentalTonemapping::None => Tonemapping::None,
        ExperimentalTonemapping::TonyMcMapface => Tonemapping::TonyMcMapface,
        ExperimentalTonemapping::Reinhard => Tonemapping::Reinhard,
        ExperimentalTonemapping::ReinhardLuminance => Tonemapping::ReinhardLuminance,
        ExperimentalTonemapping::AcesFitted => Tonemapping::AcesFitted,
        ExperimentalTonemapping::AgX => Tonemapping::AgX,
        ExperimentalTonemapping::SomewhatBoringDisplayTransform => {
            Tonemapping::SomewhatBoringDisplayTransform
        }
        ExperimentalTonemapping::BlenderFilmic => Tonemapping::BlenderFilmic,
    }
}

fn apply_experimental_to_splat_settings(
    experimental: &ExperimentalSettings,
    splat_settings: &mut splat::SplatSettings,
) {
    splat_settings.pass_count = experimental.splat_quality.pass_count();
    splat_settings.gaussians_per_pixel = experimental.splat_gaussians_per_pixel;
    splat_settings.fill_radius = experimental.splat_fill_radius as i32;
    splat_settings.jitter = experimental.splat_jitter;
    splat_settings.history_blend_override = experimental.splat_history_blend_override;
}

fn billboards_active(splat_active: Res<splat::SplatActive>) -> bool {
    !splat_active.0
}

/// A morph is moving items, while nothing asks for texture memory back.
fn morph_in_flight(
    morph: Res<ImageMorph>,
    scene: Res<ExplorerScene>,
    loading: Res<ImageLoadingState>,
) -> bool {
    morph.is_unsettled(&scene) && !loading.uploads_paused()
}

fn apply_experimental_camera_pipeline_on_spawn(
    commands: &mut Commands,
    scene_camera: Entity,
    experimental: &ExperimentalSettings,
) {
    let effective = experimental.effective_dlss();
    let want_dlss5 = experimental.dlss5_active();
    let want_hdr = experimental.hdr || effective.view_upscaling || want_dlss5;
    let want_prepass = effective.view_upscaling || (want_dlss5 && experimental.dlss5_temporal);
    let mut entity = commands.entity(scene_camera);
    if experimental.splats_active() {
        entity.insert(splat::composite::SplatCompositeCamera);
    }
    if want_hdr {
        entity.insert((Hdr, bevy_tonemapping(experimental.tonemapping)));
    } else {
        // Non-HDR billboards display sRGB artwork directly; leaving Bevy's
        // default TonyMcMapface curve active compresses peak white (1.0 -> ~0.8)
        // on StandardMaterial Hero surfaces and makes them look dimmed/washed
        // out next to source images and Tier-0 tiles.
        entity.insert(Tonemapping::None);
    }
    if effective.view_upscaling {
        entity.insert(splat::composite::ViewUpscalingCamera);
    }
    if want_dlss5 {
        entity.insert(splat::dlss5::Dlss5Camera);
    }
    if want_prepass {
        entity.insert((DepthPrepass, MotionVectorPrepass));
    }
}

#[derive(SystemParam)]
struct ExperimentalSyncInputs<'w, 's> {
    splat_capability: Res<'w, splat::SplatCapability>,
    splat_stats: Res<'w, splat::SplatStats>,
    dlss_state: Res<'w, splat::dlss::DlssState>,
    dlss_runtime_error: Res<'w, splat::dlss::DlssRuntimeError>,
    dlss5_state: Option<Res<'w, splat::dlss5::Dlss5RuntimeState>>,
    windows: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
    render_resolution: Option<Res<'w, RenderResolutionSettings>>,
    scene: Option<Res<'w, ExplorerScene>>,
    cameras: Query<'w, 's, &'static Transform, With<FlyCamera>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SplatLimitDecision {
    /// Requested pass count fits as-is.
    Fits(u32),
    /// Waiting for DLSS to negotiate a smaller render resolution (or fail)
    /// before downgrading or disabling splats; GPU allocation still clamps or
    /// skips safely on the transition frame.
    DeferForDlss { transient_passes: Option<u32> },
    /// Even after DLSS negotiation (or without DLSS), downgrade to a smaller
    /// preset / pass count that fits the device ceiling.
    Downgrade {
        preset: spatial_viewer_ui::SplatQualityMode,
        passes: u32,
    },
    /// Even 1 pass exceeds the device ceiling with no pending DLSS reduction.
    DisableSplats,
}

fn evaluate_splat_storage_limit(
    requested: spatial_viewer_ui::SplatQualityMode,
    buffer_pixels: u64,
    capability: &splat::SplatCapability,
    dlss_negotiating: bool,
) -> SplatLimitDecision {
    let want_passes = requested.pass_count();
    if !capability.probed
        || capability.max_storage_buffer_binding_size == 0
        || capability.max_buffer_size == 0
    {
        return SplatLimitDecision::Fits(want_passes);
    }
    match splat::pipeline::clamped_pass_count(
        want_passes,
        buffer_pixels,
        capability.max_storage_buffer_binding_size,
        capability.max_buffer_size,
    ) {
        None if dlss_negotiating => SplatLimitDecision::DeferForDlss {
            transient_passes: None,
        },
        None => SplatLimitDecision::DisableSplats,
        Some(max_passes) if max_passes < want_passes && dlss_negotiating => {
            SplatLimitDecision::DeferForDlss {
                transient_passes: Some(max_passes),
            }
        }
        Some(max_passes) if max_passes < want_passes => {
            let preset = spatial_viewer_ui::SplatQualityMode::ALL
                .into_iter()
                .rev()
                .find(|mode| mode.pass_count() <= max_passes)
                .unwrap_or(spatial_viewer_ui::SplatQualityMode::Performance);
            SplatLimitDecision::Downgrade {
                preset,
                passes: preset.pass_count().min(max_passes),
            }
        }
        Some(_) => SplatLimitDecision::Fits(want_passes),
    }
}

/// Whether DLSS is still negotiating `desired_attempt` in the render world.
///
/// Only a failure or active result recorded for `desired_attempt` itself
/// settles negotiation, so an earlier runtime error from a different output
/// size, quality preset, model, or scope never cancels a fresh request.
fn is_dlss_negotiating(
    effective_active: bool,
    desired_attempt: splat::dlss::DlssAttemptKey,
    dlss_state: &splat::dlss::DlssState,
    runtime_error: &splat::dlss::DlssRuntimeError,
) -> bool {
    effective_active
        && !runtime_error.failed_for(desired_attempt)
        && !dlss_state.matches_attempt(desired_attempt)
}

/// Bridges the UI's [`ExperimentalSettings`] with the live splat and DLSS
/// render resources, and mirrors hardware support and runtime status back to
/// the Experimental screen.
fn sync_experimental_settings(
    inputs: ExperimentalSyncInputs,
    mut experimental: ResMut<ExperimentalSettings>,
    mut splat_active: ResMut<splat::SplatActive>,
    mut splat_settings: ResMut<splat::SplatSettings>,
    mut dlss_config: ResMut<splat::dlss::DlssConfig>,
    mut dlss5_config: Option<ResMut<splat::dlss5::Dlss5Config>>,
    mut notices: ResMut<ViewerNotices>,
    mut last_pass_clamp_notice: Local<Option<(spatial_viewer_ui::SplatQualityMode, UVec2, u32)>>,
    mut last_dlss5_scene: Local<Option<(u64, Vec3)>>,
) {
    let dlss_active = inputs
        .dlss_state
        .active
        .map(|res| (res.render, res.upscaled, res.feature));
    let dlss5_state = inputs.dlss5_state.as_deref().cloned().unwrap_or_default();

    // Only write through `ResMut` when a status field actually changed so we do
    // not needlessly trigger change detection every frame.
    let status = &experimental.status;
    let status_changed = status.splat_probed != inputs.splat_capability.probed
        || status.splat_supported != inputs.splat_capability.supported
        || status.splat_resident_images != inputs.splat_stats.resident_images
        || status.splat_missing_sidecars != inputs.splat_stats.images_without_sidecars
        || status.dlss_active != dlss_active
        || status.dlss_runtime_error != inputs.dlss_runtime_error.message
        || status.dlss5_active_passes != dlss5_state.active_passes
        || status.dlss5_last_ms_tenths != dlss5_state.last_ms_tenths
        || (dlss5_state.device_name.is_some()
            && status.dlss5_device_name != dlss5_state.device_name)
        || status.dlss5_runtime_error != dlss5_state.runtime_error;
    if status_changed {
        let status = &mut experimental.status;
        status.splat_probed = inputs.splat_capability.probed;
        status.splat_supported = inputs.splat_capability.supported;
        status.splat_resident_images = inputs.splat_stats.resident_images;
        status.splat_missing_sidecars = inputs.splat_stats.images_without_sidecars;
        status.dlss_active = dlss_active;
        status.dlss_runtime_error = inputs.dlss_runtime_error.message.clone();
        status.dlss5_active_passes = dlss5_state.active_passes;
        status.dlss5_last_ms_tenths = dlss5_state.last_ms_tenths;
        if dlss5_state.device_name.is_some() {
            status.dlss5_device_name = dlss5_state.device_name;
        }
        status.dlss5_runtime_error = dlss5_state.runtime_error;
    }

    if inputs.splat_capability.probed
        && !inputs.splat_capability.supported
        && experimental.gaussian_splats
    {
        experimental.gaussian_splats = false;
        notices.post(
            "Gaussian splats require GPU 64-bit atomic min/max support; staying on billboards.",
        );
    }

    let mut want_splats = experimental.splats_active();
    let window_size = inputs
        .windows
        .single()
        .map(|window| window.resolution.physical_size())
        .unwrap_or(UVec2::new(1600, 1000));
    let target_size = inputs
        .render_resolution
        .as_deref()
        .map(|settings| settings.target_size(window_size))
        .unwrap_or(window_size);

    let effective_before_limit = experimental.effective_dlss();
    let desired_attempt = splat::dlss::DlssAttemptKey {
        quality: effective_before_limit.quality,
        feature: effective_before_limit.feature,
        output_size: target_size,
        view_upscaling: effective_before_limit.view_upscaling,
    };
    let dlss_negotiating = is_dlss_negotiating(
        effective_before_limit.is_active(),
        desired_attempt,
        &inputs.dlss_state,
        &inputs.dlss_runtime_error,
    );

    let mut want_passes = experimental.splat_quality.pass_count();
    if want_splats {
        let render_size = inputs.dlss_state.render_size(target_size);
        let buffer_size = render_size * splat_settings.supersampling_factor.max(1);
        let buffer_pixels = u64::from(buffer_size.x) * u64::from(buffer_size.y);
        match evaluate_splat_storage_limit(
            experimental.splat_quality,
            buffer_pixels,
            &inputs.splat_capability,
            dlss_negotiating,
        ) {
            SplatLimitDecision::Fits(passes) => {
                want_passes = passes;
            }
            SplatLimitDecision::DeferForDlss { transient_passes } => {
                if let Some(passes) = transient_passes {
                    want_passes = passes;
                }
            }
            SplatLimitDecision::Downgrade { preset, passes } => {
                let requested = experimental.splat_quality;
                experimental.splat_quality = preset;
                want_passes = passes;
                let notice_key = (requested, buffer_size, passes);
                if *last_pass_clamp_notice != Some(notice_key) {
                    *last_pass_clamp_notice = Some(notice_key);
                    notices.post(format!(
                        "Splat quality {} ({} passes) exceeds this GPU's storage buffer limit at {}x{}; using {} passes.",
                        requested.label(),
                        requested.pass_count(),
                        buffer_size.x,
                        buffer_size.y,
                        passes,
                    ));
                }
            }
            SplatLimitDecision::DisableSplats => {
                let requested = experimental.splat_quality;
                experimental.gaussian_splats = false;
                want_splats = false;
                let notice_key = (requested, buffer_size, 0);
                if *last_pass_clamp_notice != Some(notice_key) {
                    *last_pass_clamp_notice = Some(notice_key);
                    notices.post(format!(
                        "Gaussian splats exceed this GPU's storage buffer limit even at 1 pass \
                         for {}x{}; falling back to billboards.",
                        buffer_size.x, buffer_size.y,
                    ));
                }
            }
        }
    }

    if splat_active.0 != want_splats {
        splat_active.0 = want_splats;
    }

    let want_fill = experimental.splat_fill_radius as i32;
    if splat_settings.pass_count != want_passes
        || splat_settings.gaussians_per_pixel != experimental.splat_gaussians_per_pixel
        || splat_settings.fill_radius != want_fill
        || splat_settings.jitter != experimental.splat_jitter
        || splat_settings.history_blend_override != experimental.splat_history_blend_override
    {
        apply_experimental_to_splat_settings(&experimental, &mut splat_settings);
        splat_settings.pass_count = want_passes;
    }

    let effective = experimental.effective_dlss();
    let next_frame = if want_splats || effective.is_active() {
        dlss_config.frame.wrapping_add(1)
    } else {
        dlss_config.frame
    };
    let next_config = splat::dlss::DlssConfig {
        quality: effective.quality,
        feature: effective.feature,
        output_size: target_size,
        view_upscaling: effective.view_upscaling,
        jitter: experimental.splat_jitter,
        frame: next_frame,
    };
    if dlss_config.quality != next_config.quality
        || dlss_config.feature != next_config.feature
        || dlss_config.output_size != next_config.output_size
        || dlss_config.view_upscaling != next_config.view_upscaling
        || dlss_config.jitter != next_config.jitter
        || dlss_config.frame != next_config.frame
    {
        *dlss_config = next_config;
    }

    if let Some(dlss5_config) = dlss5_config.as_deref_mut() {
        let enabled = experimental.dlss5_active();
        let passes = experimental.dlss5_passes.clamp(
            splat::dlss5::MIN_DLSS5_PASSES,
            splat::dlss5::MAX_DLSS5_PASSES,
        );
        let style = experimental.dlss5_style;
        let catalog_gen = inputs.scene.as_deref().map_or(0, |s| s.catalog_generation);
        let cam_pos = inputs
            .cameras
            .single()
            .map_or(Vec3::ZERO, |t| t.translation);
        let cut_threshold = inputs
            .scene
            .as_deref()
            .map_or(20.0, |s| (s.billboard_world_size * 5.0).max(20.0));
        let scene_cut = last_dlss5_scene.is_some_and(|(prev_gen, prev_pos)| {
            prev_gen != catalog_gen
                || prev_pos.distance_squared(cam_pos) > cut_threshold * cut_threshold
        });
        *last_dlss5_scene = Some((catalog_gen, cam_pos));
        let mode_changed = (enabled && !dlss5_config.enabled)
            || dlss5_config.passes != passes
            || dlss5_config.style != style;
        let reset_generation = if enabled && (scene_cut || mode_changed) {
            dlss5_config.reset_generation.wrapping_add(1)
        } else {
            dlss5_config.reset_generation
        };
        let next_dlss5 = splat::dlss5::Dlss5Config {
            enabled,
            passes,
            style,
            intensity: experimental.dlss5_intensity.clamp(0.0, 1.0),
            temporal: experimental.dlss5_temporal,
            reset_generation,
        };
        if *dlss5_config != next_dlss5 {
            *dlss5_config = next_dlss5;
        }
    }
}

#[derive(SystemParam)]
struct RendererHandoffParams<'w, 's> {
    commands: Commands<'w, 's>,
    scene: Res<'w, ExplorerScene>,
    billboard_controls: Res<'w, BillboardControls>,
    billboards: BillboardEntitiesQuery<'w, 's>,
    loading_state: ResMut<'w, ImageLoadingState>,
    images: ResMut<'w, Assets<Image>>,
    materials: ResMut<'w, Assets<StandardMaterial>>,
    cloud: ResMut<'w, PointCloud>,
    splat_residency: ResMut<'w, splat::SplatResidency>,
    splat_queue: ResMut<'w, splat::systems::SplatLoadQueue>,
    splat_points: ResMut<'w, splat::systems::SplatPointList>,
    splat_stats: ResMut<'w, splat::SplatStats>,
    base: BaseAtlasHandoff<'w>,
}

/// Hands catalog images cleanly between the standard BC7 billboard renderer
/// and the experimental Gaussian splat renderer when toggled at runtime.
fn sync_renderer_handoff(
    splat_active: Res<splat::SplatActive>,
    mut last_active: Local<Option<bool>>,
    mut params: RendererHandoffParams,
) {
    let active = splat_active.0;
    let Some(previous) = *last_active else {
        *last_active = Some(active);
        return;
    };
    if previous == active {
        return;
    }
    *last_active = Some(active);

    if active {
        for (entity, billboard) in params.billboards.iter() {
            if billboard.image_id == usize::MAX {
                continue;
            }
            billboard.remove_assets(&mut params.images, &mut params.materials);
            params.cloud.set_point_visible(billboard.image_id, true);
            params.commands.entity(entity).despawn();
        }
        params
            .loading_state
            .clear_staged_uploads(&mut params.images, &mut params.materials);
        params.loading_state.reset_with_pending(
            PreparedPendingIndex::new(params.scene.image_points.clone()),
            params.billboard_controls.texture_budget_bytes(),
            params.scene.image_concurrency,
            params.billboard_controls.max_texture_side,
        );
        if let Some(loader) = params.base.loader.as_deref_mut() {
            loader.cancel_all(&mut params.base.tiers);
        }
        if let Some(loader) = params.base.mid_loader.as_deref_mut() {
            loader.cancel_all(&mut params.base.tiers);
        }
        params.base.tiers.rebuild_for_points(&[], false, |_| 0);
        if let (Some(atlas), Some(bridge), Some(base_mats)) = (
            params.base.atlas.as_deref_mut(),
            params.base.bridge.as_deref_mut(),
            params.base.materials.as_deref_mut(),
        ) {
            atlas.set_active(false, bridge, base_mats, &mut params.base.tiers);
            for point in &params.scene.image_points {
                if point.is_decodable() {
                    params.cloud.set_point_visible(point.image_id, true);
                }
            }
        }
    } else {
        splat::systems::clear_splat_state(
            &mut params.splat_residency,
            &mut params.splat_queue,
            &mut params.splat_points,
            &mut params.splat_stats,
            &mut params.cloud,
        );
        params.loading_state.reset_with_pending(
            PreparedPendingIndex::new(params.scene.image_points.clone()),
            params.billboard_controls.texture_budget_bytes(),
            params.scene.image_concurrency,
            params.billboard_controls.max_texture_side,
        );
        if let (Some(atlas), Some(bridge), Some(base_mats), Some(_), Some(_)) = (
            params.base.atlas.as_deref_mut(),
            params.base.bridge.as_deref_mut(),
            params.base.materials.as_deref_mut(),
            params.base.meshes.as_deref(),
            params.base.storage_buffers.as_deref(),
        ) {
            atlas.set_active(true, bridge, base_mats, &mut params.base.tiers);
        }
        let atlas_pipeline_ready = params
            .base
            .hero_readiness
            .as_deref()
            .is_none_or(HeroSurfaceReadinessBridge::atlas_pipeline_ready);
        crate::catalog_load::sync_billboard_tier_stores_for_points(
            &mut params.commands,
            &params.scene.image_points,
            params.scene.billboard_world_size,
            params.scene.image_concurrency,
            false,
            true,
            atlas_pipeline_ready,
            &params.loading_state,
            None,
            params.base.meshes.as_deref_mut(),
            &params.images,
            params.base.atlas.as_deref_mut(),
            params.base.bridge.as_deref_mut(),
            params.base.materials.as_deref_mut(),
            params.base.storage_buffers.as_deref(),
            params.base.loader.as_deref_mut(),
            params.base.mid_loader.as_deref_mut(),
            Some(&params.base.video_times),
            &mut params.base.tiers,
        );
    }
}

type ExperimentalCameraQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        Has<splat::composite::SplatCompositeCamera>,
        Has<splat::composite::ViewUpscalingCamera>,
        Has<splat::dlss5::Dlss5Camera>,
        Has<Hdr>,
        Option<&'static Tonemapping>,
        Has<DepthPrepass>,
        Has<MotionVectorPrepass>,
    ),
    With<FlyCamera>,
>;

/// Keeps the scene camera's HDR, tonemapping, prepass, splat composite, and
/// whole-view upscaling components synchronized with [`ExperimentalSettings`]
/// at runtime. Only touches the `FlyCamera` (never gizmo overlay cameras).
fn sync_scene_camera_experimental_pipeline(
    mut commands: Commands,
    experimental: Res<ExperimentalSettings>,
    lighting: Option<Res<graphics::Lighting>>,
    cameras: ExperimentalCameraQuery,
    mut hero_readiness: Option<ResMut<HeroSurfaceReadinessBridge>>,
) {
    let want_splat_composite = experimental.splats_active();
    let effective = experimental.effective_dlss();
    let want_view_upscaling = effective.view_upscaling;
    let want_dlss5 = experimental.dlss5_active();
    let want_prepass = want_view_upscaling
        || lighting.is_some_and(|lighting| lighting.ray_traced)
        || (want_dlss5 && experimental.dlss5_temporal);
    let want_hdr = experimental.hdr || want_prepass || want_dlss5;
    let want_tonemapping = if want_hdr {
        bevy_tonemapping(experimental.tonemapping)
    } else {
        Tonemapping::None
    };

    let mut pipeline_changed = false;
    for (
        entity,
        has_splat_composite,
        has_view_upscaling,
        has_dlss5,
        has_hdr,
        current_tonemapping,
        has_depth_prepass,
        has_motion_prepass,
    ) in &cameras
    {
        let mut camera = commands.entity(entity);
        if want_splat_composite != has_splat_composite {
            if want_splat_composite {
                camera.insert(splat::composite::SplatCompositeCamera);
            } else {
                camera.remove::<splat::composite::SplatCompositeCamera>();
            }
        }
        if want_view_upscaling != has_view_upscaling {
            pipeline_changed = true;
            if want_view_upscaling {
                camera.insert(splat::composite::ViewUpscalingCamera);
            } else {
                camera.remove::<splat::composite::ViewUpscalingCamera>();
            }
        }
        if want_dlss5 != has_dlss5 {
            if want_dlss5 {
                camera.insert(splat::dlss5::Dlss5Camera);
            } else {
                camera.remove::<splat::dlss5::Dlss5Camera>();
            }
        }
        if want_hdr != has_hdr {
            pipeline_changed = true;
            if want_hdr {
                camera.insert(Hdr);
            } else {
                camera.remove::<Hdr>();
            }
        }
        if current_tonemapping != Some(&want_tonemapping) {
            pipeline_changed = true;
            camera.insert(want_tonemapping);
        }
        if want_prepass != has_depth_prepass {
            pipeline_changed = true;
            if want_prepass {
                camera.insert(DepthPrepass);
            } else {
                camera.remove::<DepthPrepass>();
            }
        }
        if want_prepass != has_motion_prepass {
            pipeline_changed = true;
            if want_prepass {
                camera.insert(MotionVectorPrepass);
            } else {
                camera.remove::<MotionVectorPrepass>();
            }
        }
    }
    if pipeline_changed {
        if let Some(bridge) = hero_readiness.as_deref_mut() {
            bridge.bump_view_pipeline_gen();
        }
    }
}

fn disable_camera_msaa(
    mut cameras: Query<&mut Msaa, (With<Camera>, Without<target_viewport::TargetViewportCamera>)>,
    mut hero_readiness: Option<ResMut<HeroSurfaceReadinessBridge>>,
) {
    let mut changed = false;
    for mut msaa in &mut cameras {
        if *msaa != Msaa::Off {
            *msaa = Msaa::Off;
            changed = true;
        }
    }
    if changed {
        if let Some(bridge) = hero_readiness.as_deref_mut() {
            bridge.bump_view_pipeline_gen();
        }
    }
}

/// The per-frame GPU upload budget bounds image tile uploads. Video frames
/// bypass it: they are written into their texture in place (see
/// [`video_texture`]). Live windows add one frame's worth of bytes each on
/// top, so their frames are never deferred behind a tile: Bevy drops the
/// previous GPU texture the moment a replacement is extracted, so a
/// deferred frame renders as a blank billboard for a frame.
fn enable_gpu_upload_budget_after_startup(
    mut startup_frames: Local<u8>,
    live_window_frames: Res<live_windows::LiveWindowFrameBytes>,
    frame_budget: Res<FrameUploadBudget>,
    mut upload_budget: ResMut<RenderAssetBytesPerFrame>,
) {
    if upload_budget.max_bytes.is_none() && *startup_frames < 3 {
        *startup_frames += 1;
        return;
    }
    let max_bytes = frame_budget.limit_bytes() + live_window_frames.0;
    if upload_budget.max_bytes != Some(max_bytes) {
        *upload_budget = RenderAssetBytesPerFrame::new(max_bytes);
    }
}

fn create_scene_render_target_image(size: UVec2) -> Image {
    let mut image = Image::new_fill(
        render_target_extent(size),
        TextureDimension::D2,
        &[0, 0, 0, 255],
        TextureFormat::Bgra8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.texture_descriptor.usage =
        TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::RENDER_ATTACHMENT;
    image
}

fn render_target_extent(size: UVec2) -> Extent3d {
    Extent3d {
        width: size.x.max(1),
        height: size.y.max(1),
        depth_or_array_layers: 1,
    }
}

fn spawn_render_target_presentation(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<ColorMaterial>,
    image: Handle<Image>,
    size: Vec2,
) {
    let layer = RenderLayers::layer(PRESENTATION_RENDER_LAYER);
    let mesh = meshes.add(Rectangle::new(1.0, 1.0));
    let material = materials.add(ColorMaterial {
        color: Color::WHITE,
        alpha_mode: AlphaMode2d::Opaque,
        texture: Some(image),
        ..default()
    });
    commands.spawn((
        Mesh2d(mesh),
        MeshMaterial2d(material),
        Transform::from_scale(size.extend(1.0)),
        layer.clone(),
        RenderedSceneCanvas,
        Name::new("rendered scene canvas"),
    ));
    commands.spawn((
        Camera2d,
        Camera {
            order: 0,
            ..default()
        },
        Msaa::Off,
        layer,
        PresentationCamera,
        Name::new("scene presentation camera"),
    ));
}

fn sync_render_target_presentation(
    windows: Query<&Window, With<PrimaryWindow>>,
    mut canvases: Query<&mut Transform, With<RenderedSceneCanvas>>,
) {
    let Ok(window) = windows.single() else {
        return;
    };
    let target_scale = window.resolution.size().extend(1.0);
    for mut transform in &mut canvases {
        if transform.scale != target_scale {
            transform.scale = target_scale;
        }
    }
}

/// Puts the camera at `translation`, looking along `yaw` and `pitch`, at
/// rest.
fn place_camera_at_pose(
    transform: &mut Transform,
    camera: &mut FlyCamera,
    translation: Vec3,
    yaw: f32,
    pitch: f32,
) {
    transform.translation = translation;
    transform.rotation = fly_camera_rotation(yaw, pitch);
    camera.yaw = yaw;
    camera.pitch = pitch;
    camera.velocity = Vec3::ZERO;
}

fn place_camera_at_initial_view(
    transform: &mut Transform,
    camera: &mut FlyCamera,
    center: Vec3,
    distance: f32,
) {
    transform.translation = center + Vec3::new(distance, distance * 0.45, distance);
    transform.look_at(center, Vec3::Y);
    let (yaw, pitch) = yaw_pitch_from_rotation(transform.rotation);
    camera.yaw = yaw;
    camera.pitch = pitch;
    camera.velocity = Vec3::ZERO;
}

/// `cell` is the distance between neighbouring layout cubes.
fn navigation_speed(nearest_gap: f32, cell: f32) -> f32 {
    let cell = cell.max(1.0);
    (nearest_gap.max(0.1) * 1.4).clamp(cell * 0.35, cell * 1.35)
}

fn initial_camera_distance(cell: f32, billboard_world_size: f32) -> f32 {
    cell.max(billboard_world_size).max(1.0) * 2.5
}

fn scene_camera_far_plane(bounds_extent: f32) -> f32 {
    (bounds_extent * 4.0).max(1000.0)
}

fn set_scene_camera_far_plane(projection: &mut Projection, bounds_extent: f32) {
    if let Projection::Perspective(perspective) = projection {
        perspective.far = scene_camera_far_plane(bounds_extent);
    }
}

fn enforce_min_window_size(mut windows: Query<&mut Window, With<PrimaryWindow>>) {
    let Ok(mut window) = windows.single_mut() else {
        return;
    };
    let width = window.resolution.width();
    let height = window.resolution.height();
    if width >= MIN_WINDOW_WIDTH && height >= MIN_WINDOW_HEIGHT {
        return;
    }
    window
        .resolution
        .set(width.max(MIN_WINDOW_WIDTH), height.max(MIN_WINDOW_HEIGHT));
}

/// The pause key steps back one thing at a time: an open right-click menu
/// closes itself, then whatever is being typed stops, then plugin surface focus
/// clears, then the selection clears, and only then does the pause menu open
/// (or step back a level).
/// The controls key opens the menu straight on the controls sheet.
#[allow(clippy::too_many_arguments)]
fn toggle_pause_menu(
    input: ControlInput,
    buttons: spatial_viewer_ui::ButtonInteractionQuery,
    ui_capture: Res<UiInputCapture>,
    mut pause_menu: ResMut<PauseMenuState>,
    mut controls: ResMut<ControlPanelState>,
    mut menu_combobox: ResMut<MenuCombobox>,
    mut text_entry: ResMut<TextEntry>,
    mut selection: ResMut<SelectionState>,
    mut plugin_focus: Option<ResMut<PluginKeyboardFocus>>,
    mut active_plugin_text: Option<ResMut<ActivePluginTextInput>>,
    mut plugin_ui_events: Option<ResMut<PluginUiEvents>>,
    mut discovery_panel: Option<ResMut<spatial_viewer_ui::discovery_panel::Panel>>,
    mut query: Query<&mut FlyCamera>,
) {
    let stop_camera = |query: &mut Query<&mut FlyCamera>| {
        if let Ok(mut camera) = query.single_mut() {
            camera.velocity = Vec3::ZERO;
        }
    };
    let blur_plugin_focus = |plugin_focus: &mut Option<ResMut<PluginKeyboardFocus>>,
                             active_plugin_text: &mut Option<ResMut<ActivePluginTextInput>>,
                             plugin_ui_events: &mut Option<ResMut<PluginUiEvents>>|
     -> bool {
        let mut blurred = None;
        if let Some(active) = active_plugin_text.as_deref_mut() {
            if let Some((module_key, _)) = active.0.take() {
                blurred = Some(module_key);
            }
        }
        if let Some(focus) = plugin_focus.as_deref_mut() {
            if let Some(module_key) = focus.holder.take() {
                blurred.get_or_insert(module_key);
            }
        }
        if let Some(module_key) = blurred {
            if let Some(events) = plugin_ui_events.as_deref_mut() {
                events.push(PluginUiEvent::FocusChanged {
                    module_key,
                    node_id: None,
                });
            }
            true
        } else {
            false
        }
    };
    if buttons.iter().any(|(interaction, button)| {
        *interaction == Interaction::Pressed
            && matches!(button, spatial_viewer_ui::ViewerUiButton::PauseMenu)
    }) {
        controls.clear_focus();
        menu_combobox.close();
        text_entry.cancel();
        let _ = blur_plugin_focus(
            &mut plugin_focus,
            &mut active_plugin_text,
            &mut plugin_ui_events,
        );
        if pause_menu.paused {
            pause_menu.resume();
        } else if pause_menu.discovering() {
            pause_menu.close_discovery();
        } else {
            pause_menu.escape_pressed();
        }
        stop_camera(&mut query);
        return;
    }
    if input.just_pressed(Action::ShowControls) {
        let _ = blur_plugin_focus(
            &mut plugin_focus,
            &mut active_plugin_text,
            &mut plugin_ui_events,
        );
        pause_menu.toggle_controls();
        stop_camera(&mut query);
        return;
    }
    if ui_capture.context_menu_open || !input.just_pressed(Action::PauseMenu) {
        return;
    }
    if menu_combobox.is_open() {
        menu_combobox.close();
        return;
    }
    if pause_menu.discovering() {
        if let Some(panel) = discovery_panel.as_deref_mut() {
            if panel.dismiss_preview_on_escape() {
                if text_entry.is_active() {
                    text_entry.cancel();
                }
                return;
            }
        }
    }
    if controls.input_focused() {
        controls.clear_focus();
        return;
    }
    if text_entry.is_active() {
        if text_entry.editing() == Some(TextEntryTarget::PluginSurface) {
            let _ = blur_plugin_focus(
                &mut plugin_focus,
                &mut active_plugin_text,
                &mut plugin_ui_events,
            );
        }
        text_entry.cancel();
        return;
    }
    if pause_menu.discovering() && !pause_menu.paused {
        pause_menu.close_discovery();
        return;
    }
    if !pause_menu.paused
        && blur_plugin_focus(
            &mut plugin_focus,
            &mut active_plugin_text,
            &mut plugin_ui_events,
        )
    {
        return;
    }
    if !pause_menu.paused && selection.clear() {
        return;
    }
    pause_menu.escape_pressed();
    stop_camera(&mut query);
}

/// Hero's standard material and both atlas passes read the scene view's mip
/// bias. Updating it after UI input also sharpens already resident textures.
fn sync_billboard_mip_bias(
    controls: Res<BillboardControls>,
    mut cameras: Query<&mut MipBias, With<FlyCamera>>,
) {
    let bias = -controls.texture_sharpness();
    for mut current in &mut cameras {
        if current.0 != bias {
            current.0 = bias;
        }
    }
}

/// Every camera rendering into the shared scene render target: the fly
/// camera and the translate gizmo's overlay camera.
type RenderTargetCameraQuery<'w, 's> =
    Query<'w, 's, &'static mut RenderTarget, Or<(With<FlyCamera>, With<TranslateGizmoCamera>)>>;

fn apply_render_resolution_requests(
    mut settings: ResMut<RenderResolutionSettings>,
    mut render_target: ResMut<SceneRenderTarget>,
    mut images: ResMut<Assets<Image>>,
    mut color_materials: ResMut<Assets<ColorMaterial>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut camera_query: RenderTargetCameraQuery,
    canvas_query: Query<&MeshMaterial2d<ColorMaterial>, With<RenderedSceneCanvas>>,
) {
    if settings.has_pending_resolution() {
        let _resolution_changed = settings.take_resolution_changed();
    }
    let Ok(window) = windows.single() else {
        return;
    };
    let size = settings.target_size(window.resolution.physical_size());
    // `Assets::get_mut` unconditionally marks the asset as modified, even if
    // the caller never actually writes to it. Since this system runs every
    // frame while a camera is actively rendering into this image, calling
    // `get_mut` unconditionally forced Bevy to treat the render target as
    // changed on every frame, which broke rendering into it. Check the size
    // with a read-only `get` first so we only touch anything on the rare
    // frame a resize actually happens.
    let needs_resize = images
        .get(&render_target.image)
        .is_some_and(|image| image.size() != size);
    if !needs_resize {
        return;
    }
    // Resizing the `Image` backing an active `RenderTarget::Image` in place
    // (mutating it through `Assets::get_mut`) leaves the camera's GPU-side
    // render attachment stale, so rendering into it silently stops updating
    // afterwards (a known Bevy limitation, e.g. bevyengine/bevy#16159).
    // Instead, create a fresh image at the new size and repoint the camera
    // and the presentation quad's material at the new handle.
    let new_image = images.add(create_scene_render_target_image(size));
    render_target.image = new_image.clone();
    // Both the scene camera and the gizmo overlay camera render into the
    // shared target, so both get repointed at the fresh image.
    for mut camera_target in &mut camera_query {
        *camera_target = RenderTarget::Image(new_image.clone().into());
    }
    if let Ok(material_handle) = canvas_query.single() {
        if let Some(material) = color_materials.get_mut(&material_handle.0) {
            material.texture = Some(new_image);
        }
    }
}

fn apply_navigation_ui_requests(
    mut navigation: ResMut<NavigationSettings>,
    mut targets: ResMut<NavigationTargets>,
    scene: Res<ExplorerScene>,
    morph: Res<ImageMorph>,
    simulation: Option<Res<scenery::Simulation>>,
    mut query: Query<(&mut Transform, &mut FlyCamera)>,
) {
    if !navigation.has_navigation_request() {
        return;
    }
    let Some(request) = navigation.take_navigation_request() else {
        return;
    };
    let Ok((mut transform, mut camera)) = query.single_mut() else {
        return;
    };
    let forward = transform.rotation.mul_vec3(Vec3::NEG_Z);
    morph.aim(&mut targets);
    if let Some(simulation) = simulation {
        simulation.aim(&scene, &mut targets);
    }
    let Some(target) = navigation_request_target(request, &targets, transform.translation, forward)
    else {
        return;
    };

    let mut direction = transform.translation - target;
    if direction.length_squared() <= f32::EPSILON {
        direction = Vec3::new(1.0, 0.45, 1.0);
    }
    let distance = scene
        .initial_view_distance
        .max(scene.billboard_world_size * 1.5)
        .max(1.0);
    transform.translation = target + direction.normalize() * distance;
    transform.look_at(target, Vec3::Y);
    let (yaw, pitch) = yaw_pitch_from_rotation(transform.rotation);
    camera.yaw = yaw;
    camera.pitch = pitch;
    camera.velocity = Vec3::ZERO;
}

fn navigation_request_target(
    request: NavigationRequest,
    targets: &NavigationTargets,
    position: Vec3,
    forward: Vec3,
) -> Option<Vec3> {
    match request {
        NavigationRequest::TeleportNearest | NavigationRequest::FocusNearestImage => {
            targets.nearest_to(position)
        }
        NavigationRequest::SnapOrbitNearestCluster => targets.nearest_cluster_to(position),
        // Falls back to the nearest cluster so the button still does
        // something useful when nothing lies ahead of the camera.
        NavigationRequest::JumpNextVisibleCluster => targets
            .next_visible_cluster(position, forward)
            .or_else(|| targets.nearest_cluster_to(position)),
    }
}

/// Whether this frame's wheel changes the fly speed. While the control panel
/// owns the keyboard (a dropdown open, or a text field focused) the wheel
/// scrolls that control. While a manual-spacing drag is live it adjusts the
/// dragged selection's distance. Over a HUD panel it scrolls the panel, and
/// over a window in the world it scrolls the window.
fn wheel_sets_fly_speed(typing: bool, dragging: bool, ui_capture: &UiInputCapture) -> bool {
    !(typing || dragging || ui_capture.pointer_taken())
}

fn fly_camera_controls(
    input: FlyCameraInput,
    mut navigation_settings: ResMut<NavigationSettings>,
    right_drag: Res<RightDragCursorState>,
    pause_menu: Res<PauseMenuState>,
    ui_capture: Res<UiInputCapture>,
    mut axis_gizmo: ResMut<AxisGizmoState>,
    mut query: FlyCameraTransformQuery,
) {
    let Ok((mut transform, mut camera)) = query.single_mut() else {
        return;
    };

    if spatial_viewer_ui::pause_menu_captures_input(Some(&pause_menu), Some(&ui_capture)) {
        camera.velocity = Vec3::ZERO;
        return;
    }

    // Typed characters edit the focused control, so they may not move the
    // camera either.
    let panel_focused = input.controls.typing();

    // Camera look motion is classified by `manage_right_drag_cursor` so
    // live-scene look (everywhere except fullscreen modals) and `WorldRightClick`
    // share one exact gesture classification with no sub-threshold camera nudge.
    let look_delta = right_drag.look_delta();
    if look_delta != Vec2::ZERO {
        camera.yaw -= look_delta.x * camera.sensitivity;
        camera.pitch -= look_delta.y * camera.sensitivity;
        camera.pitch = camera.pitch.clamp(-MAX_CAMERA_PITCH, MAX_CAMERA_PITCH);
        transform.rotation = fly_camera_rotation(camera.yaw, camera.pitch);
        axis_gizmo.clear_selection();
    }

    let forward = transform.rotation.mul_vec3(Vec3::NEG_Z);
    let right = transform.rotation.mul_vec3(Vec3::X);
    let up = transform.rotation.mul_vec3(Vec3::Y);
    let shift_multiplier = if input.controls.pressed(Action::MoveFaster) {
        navigation_settings.shift_speed_multiplier
    } else {
        1.0
    };
    let movement = if panel_focused {
        Vec3::ZERO
    } else {
        movement_from_actions(forward, right, up, |action| input.controls.pressed(action))
    };
    let next_pressure = navigation_settings.next_cruise_pressure(
        movement,
        camera.velocity,
        input.time.delta_secs(),
    );
    if next_pressure != navigation_settings.cruise_pressure {
        navigation_settings.cruise_pressure = next_pressure;
    }
    let status = navigation_status(&navigation_settings).with_velocity_multiplier(shift_multiplier);
    let target_speed = status.effective_speed;
    if navigation_settings.status != status {
        navigation_settings.status = status;
    }

    let target_velocity = if movement.length_squared() > 0.0 {
        movement.normalize() * target_speed
    } else {
        Vec3::ZERO
    };
    camera.velocity = inertial_velocity(
        camera.velocity,
        target_velocity,
        camera.velocity_response,
        input.time.delta_secs(),
    );
    if target_velocity == Vec3::ZERO && camera.velocity.length_squared() < CAMERA_STOP_EPSILON {
        camera.velocity = Vec3::ZERO;
    }
    transform.translation += camera.velocity * input.time.delta_secs();
}

/// Applies mouse-wheel ticks to fly speed after `handle_selection_and_drag`
/// has resolved whether this frame's press grabbed a world item, so same-frame
/// item grabs adjust hold distance without altering fly speed while non-grab
/// presses (empty space, gizmo) still preserve fly-speed wheel ticks.
pub(crate) fn apply_fly_speed_wheel(
    mut mouse_wheel: MessageReader<MouseWheel>,
    controls: ControlInput,
    mut navigation_settings: ResMut<NavigationSettings>,
    pause_menu: Res<PauseMenuState>,
    ui_capture: Res<UiInputCapture>,
    selection: Res<SelectionState>,
) {
    if spatial_viewer_ui::pause_menu_captures_input(Some(&pause_menu), Some(&ui_capture))
        || !wheel_sets_fly_speed(controls.typing(), selection.holds_item(), &ui_capture)
    {
        mouse_wheel.clear();
        return;
    }
    for wheel in mouse_wheel.read() {
        navigation_settings.apply_scroll_delta(wheel.y);
    }
}

/// Hides the cursor and pins it to the center of the view while the right
/// button is dragged anywhere over the live scene (including over HUD panels,
/// live windows, open context menus, or the 3D Discover gallery), so hover
/// effects follow the look crosshair, and shows it there again on release. A
/// plain right click (no motion beyond `RIGHT_DRAG_MOTION_THRESHOLD`, including
/// release-frame motion) leaves the cursor untouched and emits
/// [`WorldRightClick`]. Only fullscreen modal overlays (`menu_open`) suspend
/// right-drag camera look.
fn manage_right_drag_cursor(
    input: ControlInput,
    mut mouse_motion: MessageReader<MouseMotion>,
    ui_capture: Res<UiInputCapture>,
    pause_menu: Res<PauseMenuState>,
    selection: Option<Res<SelectionState>>,
    mut state: ResMut<RightDragCursorState>,
    mut right_clicks: MessageWriter<WorldRightClick>,
    view_pointer: Res<live_windows::ViewPointer>,
    mut windows: Query<(&mut Window, &mut CursorOptions), With<PrimaryWindow>>,
) {
    state.look_delta = Vec2::ZERO;
    let Ok((mut window, mut cursor_options)) = windows.single_mut() else {
        return;
    };
    if let Some(restore_pos) = state.pending_cursor_restore.take() {
        window.set_cursor_position(Some(restore_pos));
    }
    let menu_open =
        spatial_viewer_ui::pause_menu_captures_input(Some(&pause_menu), Some(&ui_capture));
    let center = view_center(&window);
    let (frame_motion, frame_delta) = mouse_motion
        .read()
        .fold((0.0_f32, Vec2::ZERO), |(len, sum), motion| {
            (len + motion.delta.length(), sum + motion.delta)
        });

    // Right-drag camera look is built-in everywhere while the scene is live —
    // over the world, HUD panels, open context menus, live windows, and the 3D
    // Discover gallery, even while left-clicking/holding on them. A click
    // without a drag emits `WorldRightClick` on release so surfaces open menus
    // without capturing look.
    if input.just_pressed(Action::Look) && !menu_open {
        state.anchor = selection
            .as_deref()
            .and_then(SelectionState::drag_cursor_anchor)
            .or_else(|| window.cursor_position())
            .or(view_pointer.0);
        state.accumulated_motion = 0.0;
        state.pending_delta = Vec2::ZERO;
    }

    let drag_active = state.anchor.is_some() && input.pressed(Action::Look) && !menu_open;
    if drag_active {
        if !state.dragging {
            state.accumulated_motion += frame_motion;
            state.pending_delta += frame_delta;
            if state.accumulated_motion >= RIGHT_DRAG_MOTION_THRESHOLD {
                state.dragging = true;
                state.look_delta = state.pending_delta;
                state.pending_delta = Vec2::ZERO;
                // Move to the center before flipping grab/visibility: bevy's
                // window sync applies a cursor-position change before grab
                // mode changes within the same frame, so `Locked` captures
                // this position rather than wherever the threshold crossed.
                window.set_cursor_position(Some(center));
                cursor_options.visible = false;
                // `Locked` holds the cursor where it is on every platform;
                // `Confined` with a hidden cursor happens to clip to the
                // window's center on Windows only.
                cursor_options.grab_mode = CursorGrabMode::Locked;
            }
        } else {
            state.look_delta = frame_delta;
            window.set_cursor_position(Some(center));
        }
        return;
    }

    if state.dragging {
        if !menu_open {
            state.look_delta = frame_delta;
        }
        cursor_options.visible = true;
        cursor_options.grab_mode = CursorGrabMode::None;
        // While carrying a selection drag, the carried item stayed at its
        // pre-look screen position, so restore the cursor right back onto the
        // grabbed handle instead of detaching it at center.
        let restore_pos = selection
            .as_deref()
            .and_then(SelectionState::drag_cursor_anchor);
        if state.defer_cursor_restore {
            // On Windows, Bevy applies cursor position before grab mode in the
            // same frame, so an off-center drag anchor waits one frame until
            // native unlock finishes. Ordinary look releases (no item carried,
            // or anchor already at center) unlock at center naturally — do not
            // queue a next-frame center warp that would discard free pointer
            // movement after release.
            if let Some(anchor) = restore_pos.filter(|pos| pos.distance_squared(center) > 0.25) {
                state.pending_cursor_restore = Some(anchor);
            }
        } else {
            window.set_cursor_position(Some(restore_pos.unwrap_or(center)));
        }
    } else if !menu_open && state.anchor.is_some() && input.just_released(Action::Look) {
        if state.accumulated_motion + frame_motion < RIGHT_DRAG_MOTION_THRESHOLD {
            // Released before the drag threshold (including any motion arriving
            // in the release frame): a click, not a look.
            right_clicks.write(WorldRightClick);
        } else {
            // Fast flick crossed the drag threshold on the release frame:
            // suppress `WorldRightClick` and apply the flick to camera look.
            state.look_delta = state.pending_delta + frame_delta;
        }
    }
    if state.anchor.is_some()
        || state.accumulated_motion != 0.0
        || state.pending_delta != Vec2::ZERO
        || state.dragging
    {
        state.anchor = None;
        state.accumulated_motion = 0.0;
        state.pending_delta = Vec2::ZERO;
        state.dragging = false;
    }
}

/// The center of the window, in logical pixels.
pub(crate) fn view_center(window: &Window) -> Vec2 {
    Vec2::new(window.width(), window.height()) * 0.5
}

/// Shows the look crosshair for exactly as long as the view is dragged, and
/// publishes look-drag engagement on [`UiInputCapture`] (including single-frame
/// release flicks) so open context menus dismiss cleanly.
fn show_look_crosshair(
    state: Res<RightDragCursorState>,
    mut ui_capture: Option<ResMut<UiInputCapture>>,
    mut crosshair: Query<&mut Visibility, With<LookCrosshair>>,
) {
    if let Some(capture) = ui_capture.as_deref_mut() {
        capture.look_dragging = state.look_dragging() || state.look_delta() != Vec2::ZERO;
    }
    let visibility = if state.look_dragging() {
        Visibility::Inherited
    } else {
        Visibility::Hidden
    };
    for mut shown in &mut crosshair {
        shown.set_if_neq(visibility);
    }
}

fn movement_from_actions<F>(forward: Vec3, right: Vec3, up: Vec3, pressed: F) -> Vec3
where
    F: Fn(Action) -> bool,
{
    [
        (Action::MoveForward, forward),
        (Action::MoveBack, -forward),
        (Action::MoveRight, right),
        (Action::MoveLeft, -right),
        (Action::MoveUp, up),
        (Action::MoveDown, -up),
    ]
    .into_iter()
    .filter(|&(action, _)| pressed(action))
    .map(|(_, direction)| direction)
    .sum()
}

/// Arrow keys teleport to the nearest visible image along a world axis. The
/// travel axis is view-dependent but snapped axis-orthogonal: left/right take
/// the world axis best aligned with the camera's right vector, up/down the
/// one best aligned with its up vector — so an upright view steps up/down
/// along Y, while a view looking down -Y steps along whichever of X/Z the
/// screen-up direction is most aligned with. Holding right shift swaps the
/// up/down pair onto the axis best aligned with the view direction, stepping
/// forward and backward into the scene. The camera moves by the offset
/// between the currently framed image and the target, so viewing distance
/// and framing are preserved rather than snapping to a fixed standoff.
///
/// `last_teleport` keeps stepping anchored to the image the previous press
/// landed on for as long as the camera stays where that press put it. Without
/// it, every press would re-derive the anchor from a fixed-distance probe,
/// and on lattices whose rows sit on staggered depth planes the probe can
/// flip between planes — each flip leaking the inter-plane depth difference
/// into the translation and ratcheting the camera toward the images.
fn teleport_on_arrow_keys(
    input: ControlInput,
    pause_menu: Res<PauseMenuState>,
    controls: Res<ControlPanelState>,
    mut targets: ResMut<NavigationTargets>,
    scene: Res<ExplorerScene>,
    morph: Res<ImageMorph>,
    simulation: Option<Res<scenery::Simulation>>,
    bounds: Res<ViewBounds>,
    mut query: FlyCameraTransformQuery,
    mut last_teleport: Local<Option<TeleportAnchor>>,
) {
    if pause_menu.paused || controls.input_focused() {
        return;
    }
    // Right shift retargets up/down from the screen-up axis to the view
    // direction, so the same snap-to-next-coordinate step travels forward and
    // backward through the lattice instead of climbing it.
    let depth_travel = input.pressed(Action::StepThroughDepth);
    let (up_axis, up_sign) = if depth_travel {
        (Vec3::NEG_Z, 1.0)
    } else {
        (Vec3::Y, 1.0)
    };
    let Some(axis) = [
        (Action::StepRight, Vec3::X, 1.0),
        (Action::StepLeft, Vec3::X, -1.0),
        (Action::StepUp, up_axis, up_sign),
        (Action::StepDown, up_axis, -up_sign),
    ]
    .into_iter()
    .find_map(|(action, local_axis, sign)| {
        input.just_pressed(action).then_some((local_axis, sign))
    }) else {
        return;
    };
    let Ok((mut transform, mut camera)) = query.single_mut() else {
        return;
    };

    morph.aim(&mut targets);
    if let Some(simulation) = simulation {
        simulation.aim(&scene, &mut targets);
    }

    let camera_position = transform.translation;
    let travel_axis = snap_to_dominant_world_axis(transform.rotation.mul_vec3(axis.0) * axis.1);
    let forward = transform.rotation.mul_vec3(Vec3::NEG_Z);
    // While the camera is still exactly where the last teleport left it, keep
    // stepping relative to that press's target. Only once the user has moved
    // (flight, gizmo, focus buttons, scene reload) re-derive the anchor as
    // the image nearest to a point probed ahead of the camera.
    let sticky_anchor = last_teleport.as_ref().and_then(|previous| {
        (camera_position.distance_squared(previous.camera_position)
            < TELEPORT_ANCHOR_POSITION_EPSILON_SQUARED)
            .then_some(previous.target)
    });
    let anchor = match sticky_anchor {
        Some(anchor) => anchor,
        None => {
            let focus = camera_position + forward * teleport_front_distance(&scene);
            let Some(anchor) = targets.nearest_to(focus) else {
                return;
            };
            anchor
        }
    };
    // Only step to images the user can currently see: skip anything sliced
    // away around the camera or beyond the view-bounds walls.
    // A morph shows all of them.
    let slice_radius = controls.slice_depth_cells() * scene.billboard_world_size;
    let visible = |position: Vec3| {
        bounds.drawn_elsewhere.is_some()
            || (!bounds.is_beyond(camera_position, position, 1.0)
                && (slice_radius <= 0.0
                    || position.distance_squared(camera_position) >= slice_radius * slice_radius))
    };
    let min_advance = scene.billboard_world_size * TELEPORT_MIN_ADVANCE_FACTOR;
    let Some(target) = targets.nearest_in_direction(anchor, travel_axis, min_advance, visible)
    else {
        return;
    };

    // Pure translation: distance and framing relative to the image carry
    // over from the anchor to the target unchanged.
    transform.translation = camera_position + (target - anchor);
    camera.velocity = Vec3::ZERO;
    *last_teleport = Some(TeleportAnchor {
        camera_position: transform.translation,
        target,
    });
}

/// Where the last arrow-key teleport put the camera and which image it
/// stepped to; see `teleport_on_arrow_keys`.
struct TeleportAnchor {
    camera_position: Vec3,
    target: Vec3,
}

/// Signed world axis (±X, ±Y, or ±Z) most aligned with `direction`.
fn snap_to_dominant_world_axis(direction: Vec3) -> Vec3 {
    let absolute = direction.abs();
    if absolute.x >= absolute.y && absolute.x >= absolute.z {
        Vec3::X * direction.x.signum()
    } else if absolute.y >= absolute.z {
        Vec3::Y * direction.y.signum()
    } else {
        Vec3::Z * direction.z.signum()
    }
}

/// How far ahead of the camera the arrow-key teleport probes for the image
/// it treats as currently framed: close enough to pick the image being
/// looked at, short enough to stay inside the gap between grid cells.
fn teleport_front_distance(scene: &ExplorerScene) -> f32 {
    (scene.billboard_world_size * 1.5).max(1.0)
}

fn apply_axis_gizmo_requests(
    mut axis_gizmo: ResMut<AxisGizmoState>,
    mut query: Query<(&mut Transform, &mut FlyCamera)>,
) {
    if !axis_gizmo.has_pending_request() {
        return;
    }
    let orientation = if let Some(face) = axis_gizmo.take_requested_face() {
        Some((axis_gizmo_view_direction(face), axis_gizmo_up_vector(face)))
    } else {
        axis_gizmo
            .take_requested_direction()
            .map(|direction| (direction, axis_gizmo_generic_up_vector(direction)))
    };
    let Some((direction, up)) = orientation else {
        return;
    };
    let Ok((mut transform, mut camera)) = query.single_mut() else {
        return;
    };

    // The gizmo only ever changes where the camera is looking, never where
    // it is: rotate in place to face `direction` rather than repositioning
    // the camera to orbit some scene-derived center.
    transform.look_to(-direction, up);
    let (yaw, pitch) = yaw_pitch_from_rotation(transform.rotation);
    camera.yaw = yaw;
    camera.pitch = pitch;
    camera.velocity = Vec3::ZERO;
}

type SliceBillboards<'w, 's> = Query<
    'w,
    's,
    (
        Ref<'static, MediaBillboard>,
        Ref<'static, Transform>,
        &'static mut Visibility,
    ),
    Without<discover_world::DiscoverBillboard>,
>;

/// Applies the dims-menu cutaway slice: billboards closer to the camera than
/// the slice depth (in coordinate cells) are hidden — their coordinate labels
/// hide with them as children — so the interior of a dense block of images
/// becomes visible from outside. A hidden billboard also loses interactivity:
/// clicks skip hidden billboards, and its video control strip is hidden.
/// Nothing is cut from the picture a morph makes.
fn apply_billboard_visibility(
    controls: Res<ControlPanelState>,
    scene: Res<ExplorerScene>,
    morph: Res<ImageMorph>,
    camera_query: Query<&Transform, (With<FlyCamera>, Without<MediaBillboard>)>,
    mut billboards: SliceBillboards,
    mut last_applied: Local<Option<(Vec3, Quat, f32, usize)>>,
) {
    let radius = if morph.is_displacing() {
        0.0
    } else {
        controls.slice_depth_cells() * scene.billboard_world_size
    };
    let active = radius > 0.0;
    let Ok(camera_transform) = camera_query.single() else {
        return;
    };
    let billboard_count = billboards.iter().len();
    let billboard_changed = billboards
        .iter()
        .any(|(billboard, transform, _)| billboard.is_added() || transform.is_changed());
    if let Some((position, rotation, previous_radius, previous_count)) = *last_applied {
        let unchanged = position.distance_squared(camera_transform.translation) <= 0.0025
            && rotation.dot(camera_transform.rotation).abs() >= 0.999_98
            && previous_radius == radius
            && previous_count == billboard_count
            && !billboard_changed;
        if unchanged {
            return;
        }
    }
    *last_applied = Some((
        camera_transform.translation,
        camera_transform.rotation,
        radius,
        billboard_count,
    ));

    let radius_squared = radius * radius;
    let camera_forward = camera_transform.rotation.mul_vec3(Vec3::NEG_Z);
    for (_, transform, mut visibility) in &mut billboards {
        let to_billboard = transform.translation - camera_transform.translation;
        let behind_camera = billboard_is_behind_camera(to_billboard, camera_forward);
        let sliced = active
            && transform
                .translation
                .distance_squared(camera_transform.translation)
                < radius_squared;
        let hidden = behind_camera || sliced;
        let desired = if hidden {
            Visibility::Hidden
        } else {
            Visibility::Inherited
        };
        if *visibility != desired {
            *visibility = desired;
        }
    }
}

/// Keeps the point-cloud markers (the colored cubes standing in for
/// unrendered coordinates) in sync with the dims-menu cutaway slice:
/// recomputes which points fall inside the slice sphere whenever the camera
/// moves meaningfully, the slice depth changes, or the cloud is edited or
/// rebuilt (either of which invalidates previously applied flags).
fn billboard_is_behind_camera(to_billboard: Vec3, camera_forward: Vec3) -> bool {
    to_billboard.length_squared() > f32::EPSILON && to_billboard.dot(camera_forward) <= 0.0
}

fn apply_point_cloud_slice(
    controls: Res<ControlPanelState>,
    scene: Res<ExplorerScene>,
    camera_query: Query<&Transform, With<FlyCamera>>,
    mut cloud: ResMut<PointCloud>,
    mut last_applied: Local<Option<(Vec3, f32, u64)>>,
) {
    let Ok(camera_transform) = camera_query.single() else {
        return;
    };
    let camera = camera_transform.translation;
    let cell = scene.billboard_world_size;
    let radius = (controls.slice_depth_cells() * cell).max(0.0);
    let move_threshold_squared = (cell * 0.1).powi(2);
    let needs_apply = match *last_applied {
        None => radius > 0.0,
        Some((previous_camera, previous_radius, previous_epoch)) => {
            let inactive = radius <= 0.0 && previous_radius <= 0.0;
            !inactive
                && (previous_radius != radius
                    || cloud.epoch() != previous_epoch
                    || camera.distance_squared(previous_camera) > move_threshold_squared)
        }
    };
    if !needs_apply {
        return;
    }
    cloud.apply_slice(camera, radius);
    *last_applied = Some((camera, radius, cloud.epoch()));
}

pub(crate) fn cursor_to_render_target_position(
    window: &Window,
    cursor_position: Vec2,
    render_size: UVec2,
) -> Option<Vec2> {
    if render_size.x == 0 || render_size.y == 0 {
        return None;
    }
    let window_size = window.resolution.size();
    if window_size.x <= f32::EPSILON || window_size.y <= f32::EPSILON {
        return None;
    }

    if cursor_position.x < 0.0
        || cursor_position.x > window_size.x
        || cursor_position.y < 0.0
        || cursor_position.y > window_size.y
    {
        return None;
    }

    Some(cursor_position / window_size * render_size.as_vec2())
}

fn inertial_velocity(
    current_velocity: Vec3,
    target_velocity: Vec3,
    response_per_second: f32,
    delta_seconds: f32,
) -> Vec3 {
    let response = response_per_second.max(0.0);
    let delta = delta_seconds.max(0.0);
    let blend = 1.0 - (-response * delta).exp();
    current_velocity.lerp(target_velocity, blend.clamp(0.0, 1.0))
}

fn yaw_pitch_from_rotation(rotation: Quat) -> (f32, f32) {
    let forward = rotation.mul_vec3(Vec3::NEG_Z);
    let yaw = (-forward.x).atan2(-forward.z);
    let pitch = forward.y.clamp(-1.0, 1.0).asin();
    (yaw, pitch)
}

fn fly_camera_rotation(yaw: f32, pitch: f32) -> Quat {
    Quat::from_axis_angle(Vec3::Y, yaw) * Quat::from_axis_angle(Vec3::X, pitch)
}

/// Axis names used to prefix a billboard's coordinate labels; `None` where
/// the server named no axis.
fn billboard_axis_labels(axis_labels: &[Option<String>; 3]) -> BillboardAxisLabels {
    BillboardAxisLabels(axis_labels.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_viewer_ui::AxisGizmoFace;

    #[test]
    fn initial_camera_distance_uses_local_spacing() {
        assert_eq!(initial_camera_distance(6.0, 4.68), 15.0);
        assert_eq!(initial_camera_distance(2.0, 5.0), 12.5);
    }

    #[test]
    fn billboard_visibility_culls_only_the_rear_hemisphere() {
        assert!(!billboard_is_behind_camera(Vec3::NEG_Z, Vec3::NEG_Z));
        assert!(billboard_is_behind_camera(Vec3::Z, Vec3::NEG_Z));
        assert!(billboard_is_behind_camera(Vec3::X, Vec3::NEG_Z));
        assert!(!billboard_is_behind_camera(Vec3::ZERO, Vec3::NEG_Z));
    }

    #[test]
    fn gpu_upload_budget_activates_after_static_startup_assets() {
        let mut app = App::new();
        app.init_resource::<RenderAssetBytesPerFrame>()
            .init_resource::<FrameUploadBudget>()
            .init_resource::<live_windows::LiveWindowFrameBytes>()
            .add_systems(Update, enable_gpu_upload_budget_after_startup);

        for _ in 0..3 {
            app.update();
            assert_eq!(
                app.world().resource::<RenderAssetBytesPerFrame>().max_bytes,
                None
            );
        }
        app.update();
        assert_eq!(
            app.world().resource::<RenderAssetBytesPerFrame>().max_bytes,
            Some(image_loading::BILLBOARD_GPU_UPLOAD_BYTES_PER_FRAME)
        );

        // The renderer's limit follows the tiers' own at lower frame rates.
        let mut paced = FrameUploadBudget::default();
        for _ in 0..20 {
            paced.pace(std::time::Duration::from_secs_f64(1.0 / 60.0));
        }
        let limit = paced.limit_bytes();
        assert!(limit > image_loading::BILLBOARD_GPU_UPLOAD_BYTES_PER_FRAME);
        app.insert_resource(paced);
        app.update();
        assert_eq!(
            app.world().resource::<RenderAssetBytesPerFrame>().max_bytes,
            Some(limit)
        );
    }

    #[test]
    fn median_position_ignores_outlier_bounding_box_center() {
        // A high-cardinality axis (e.g. raw seed values) can stretch the
        // bounding box far past where most points actually live; the median
        // should stay inside the dense cluster instead of drifting toward an
        // empty region like `Bounds3::center` (the min/max midpoint) does.
        let points = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(2.0, 2.0, 10_000.0),
        ];
        let median = median_position(&points);
        assert_eq!(median.z, 1.0);
        let bounds = bounds_of(points);
        assert!(median.z < bounds.center.z);
    }

    /// Keys and mouse buttons are read through `ControlInput` alone, so
    /// every control is in the bindings table and on the controls sheet. The
    /// performance harness presses keys, but finds them through the bindings.
    #[test]
    fn no_input_is_read_outside_the_bindings() {
        fn collect_rs_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for entry in std::fs::read_dir(dir).expect("source directory") {
                let path = entry.expect("source entry").path();
                if path.is_dir() {
                    // `live_windows` intentionally translates OS scan codes and
                    // pointer buttons for captured desktop windows.
                    if path.file_name().is_some_and(|name| name == "live_windows") {
                        continue;
                    }
                    collect_rs_files(&path, out);
                    continue;
                }
                if path.extension().is_none_or(|extension| extension != "rs") {
                    continue;
                }
                if path.file_name().is_some_and(|name| name == "tests.rs") {
                    continue;
                }
                out.push(path);
            }
        }

        let sources = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        collect_rs_files(&sources, &mut files);
        assert!(
            files
                .iter()
                .any(|p| p.components().any(|c| c.as_os_str() == "viewer_plugins")),
            "input binding audit must recurse into viewer_plugins/"
        );
        for path in files {
            let source = std::fs::read_to_string(&path).expect("source file");
            for forbidden in ["KeyCode", "MouseButton"].map(|name| format!("{name}::")) {
                assert!(
                    !source.contains(forbidden.as_str()),
                    "{} reads {forbidden} directly; bind it to an Action instead",
                    path.display()
                );
            }
        }
    }

    #[test]
    fn inertial_velocity_accelerates_toward_target() {
        let velocity = inertial_velocity(Vec3::ZERO, Vec3::X * 10.0, 6.5, 0.1);

        assert!(velocity.x > 0.0);
        assert!(velocity.x < 10.0);
    }

    #[test]
    fn inertial_velocity_slows_toward_zero() {
        let velocity = inertial_velocity(Vec3::X * 10.0, Vec3::ZERO, 6.5, 0.1);

        assert!(velocity.x > 0.0);
        assert!(velocity.x < 10.0);
    }

    #[test]
    fn moving_up_and_down_follows_the_view_up_axis() {
        // Looking straight down, the view's up vector points along -Z, so
        // Space must move toward -Z rather than world +Y.
        let rotation = fly_camera_rotation(0.0, -std::f32::consts::FRAC_PI_2);
        let up = rotation.mul_vec3(Vec3::Y);

        let ascend = movement_from_actions(Vec3::ZERO, Vec3::ZERO, up, |action| {
            action == Action::MoveUp
        });
        assert!((ascend - up).length() < 0.0001);
        assert!(ascend.z < -0.99);

        let descend = movement_from_actions(Vec3::ZERO, Vec3::ZERO, up, |action| {
            action == Action::MoveDown
        });
        assert!((descend + up).length() < 0.0001);
    }

    #[test]
    fn arrow_keys_no_longer_feed_continuous_movement() {
        let movement = movement_from_actions(Vec3::NEG_Z, Vec3::X, Vec3::Y, |action| {
            matches!(
                action,
                Action::StepRight | Action::StepLeft | Action::StepUp | Action::StepDown
            )
        });

        assert_eq!(movement, Vec3::ZERO);
    }

    #[test]
    fn depth_travel_snaps_to_the_axis_the_camera_looks_along() {
        // Upright view looking along -Z: right shift steps up/down through Z
        // rather than climbing Y.
        let upright = fly_camera_rotation(0.0, 0.0);
        assert_eq!(
            snap_to_dominant_world_axis(upright.mul_vec3(Vec3::Y)),
            Vec3::Y
        );
        assert_eq!(
            snap_to_dominant_world_axis(upright.mul_vec3(Vec3::NEG_Z)),
            Vec3::NEG_Z
        );

        // Yawed a quarter turn: the view direction now snaps to an X axis,
        // while the screen-up axis is still Y.
        let yawed = fly_camera_rotation(std::f32::consts::FRAC_PI_2, 0.0);
        assert_eq!(
            snap_to_dominant_world_axis(yawed.mul_vec3(Vec3::Y)),
            Vec3::Y
        );
        assert_eq!(
            snap_to_dominant_world_axis(yawed.mul_vec3(Vec3::NEG_Z)),
            Vec3::NEG_X
        );
    }

    #[test]
    fn dominant_axis_snap_is_view_orientation_dependent() {
        // Upright view: screen-up snaps to +Y.
        let upright = fly_camera_rotation(0.3, 0.1);
        assert_eq!(
            snap_to_dominant_world_axis(upright.mul_vec3(Vec3::Y)),
            Vec3::Y
        );

        // Looking straight down -Y with yaw 0: screen-up lies along -Z, so
        // up/down teleports travel the most-aligned axis between X and Z.
        let looking_down = fly_camera_rotation(0.0, -std::f32::consts::FRAC_PI_2);
        assert_eq!(
            snap_to_dominant_world_axis(looking_down.mul_vec3(Vec3::Y)),
            Vec3::NEG_Z
        );
        // Screen-right stays ±X regardless of pitch.
        assert_eq!(
            snap_to_dominant_world_axis(looking_down.mul_vec3(Vec3::X)),
            Vec3::X
        );
    }

    #[test]
    fn cursor_to_render_target_position_scales_full_window() {
        let window = Window {
            resolution: (1600u32, 1000u32).into(),
            ..default()
        };
        let render_size = UVec2::new(800, 500);

        assert_eq!(
            cursor_to_render_target_position(&window, Vec2::new(800.0, 500.0), render_size),
            Some(Vec2::new(400.0, 250.0))
        );
        assert_eq!(
            cursor_to_render_target_position(&window, Vec2::new(800.0, 50.0), render_size),
            Some(Vec2::new(400.0, 25.0))
        );
        assert_eq!(
            cursor_to_render_target_position(&window, Vec2::new(1601.0, 500.0), render_size),
            None
        );
    }

    #[test]
    fn yaw_pitch_round_trip_preserves_camera_forward() {
        let rotation = Transform::from_xyz(15.0, 6.75, 15.0)
            .looking_at(Vec3::ZERO, Vec3::Y)
            .rotation;
        let (yaw, pitch) = yaw_pitch_from_rotation(rotation);

        let original_forward = rotation.mul_vec3(Vec3::NEG_Z);
        let reconstructed_forward = fly_camera_rotation(yaw, pitch).mul_vec3(Vec3::NEG_Z);

        assert!((original_forward - reconstructed_forward).length() < 0.0001);
    }

    #[test]
    fn axis_gizmo_y_face_uses_non_collinear_up_vector() {
        assert_eq!(axis_gizmo_view_direction(AxisGizmoFace::PositiveY), Vec3::Y);
        assert_eq!(axis_gizmo_up_vector(AxisGizmoFace::PositiveY), Vec3::Z);
    }

    #[test]
    fn video_controls_systems_run_without_query_conflicts() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.insert_resource(test_scene());
        app.insert_resource(VideoControlsState::default());
        app.insert_resource(SelectionState::default());
        app.insert_resource(PauseMenuState::default());
        app.insert_resource(AudioPlaybackState::without_output());
        app.init_resource::<VideoPlaybackState>();
        app.insert_resource(MediaSettings::in_memory());
        app.init_resource::<MediaProbes>();
        app.init_resource::<PlaybackSettings>();
        app.insert_resource(VideoControlsFont(None));
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<StandardMaterial>>();
        app.init_resource::<Assets<Image>>();
        app.add_systems(
            Update,
            (
                advance_video_clocks,
                update_video_strip_labels,
                layout_video_strip_parts,
            )
                .chain(),
        );

        app.update();
    }

    fn billboard_menu_test_app(scene: ExplorerScene, actions: item_actions::ItemActions) -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.add_plugins(ContextMenuPlugin::<BillboardMenuCommand>::default());
        app.insert_resource(scene);
        app.init_resource::<RenderResolutionSettings>();
        app.init_resource::<PauseMenuState>();
        app.init_resource::<UiInputCapture>();
        app.init_resource::<ButtonInput<KeyCode>>();
        app.init_resource::<ButtonInput<MouseButton>>();
        app.init_resource::<VideoControlsState>();
        app.init_resource::<VideoPlaybackState>();
        app.init_resource::<MediaProbes>();
        app.init_resource::<FolderHandles>();
        app.init_resource::<ArrangementHistory>();
        app.init_resource::<FolderControls>();
        app.insert_resource(actions);
        app.init_resource::<DownloadSettings>();
        app.init_resource::<StartMenuState>();
        app.init_resource::<spatial_viewer_ui::PluginsPanel>();
        app.init_resource::<spatial_viewer_ui::ViewerNotices>();
        app.init_resource::<ImageMorph>();
        app.insert_resource(MediaSettings::in_memory());
        app.init_resource::<BillboardMenuTarget>();
        app.init_non_send_resource::<ClipboardHandle>();
        app.add_message::<WorldRightClick>();
        app.add_message::<FolderCommand>();
        app.add_systems(
            Update,
            billboard_menu_systems()
                .after(ContextMenuSystems::Input)
                .before(ContextMenuSystems::Render),
        );
        app
    }

    struct CountingCatalogServer {
        base_url: String,
        total_requests: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        catalog_requests: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl CountingCatalogServer {
        fn start(action_id: &str) -> Self {
            use std::io::{BufRead, BufReader, ErrorKind, Write};
            use std::sync::{
                atomic::{AtomicBool, AtomicUsize, Ordering},
                Arc,
            };

            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind synthetic host");
            listener
                .set_nonblocking(true)
                .expect("configure nonblocking listener");
            let base_url = format!("http://{}", listener.local_addr().expect("listener addr"));
            let body = serde_json::to_string(&spatial_api::ActionCatalogResponse {
                actions: vec![spatial_api::ActionDescriptor {
                    id: action_id.to_owned(),
                    plugin_id: "synthetic.plugin".to_owned(),
                    label: action_id.to_owned(),
                    section: String::new(),
                    kind: spatial_api::ActionEntryKind::Action,
                    scope: spatial_api::ActionTargetScope::SingleBillboard,
                    when: spatial_api::CapPredicate::Always,
                    effects: vec![spatial_api::EffectKind::Toast],
                    dynamic_state: false,
                    value: None,
                    disabled: false,
                    hidden: false,
                    state_authoritative: false,
                    job_state: None,
                }],
                ..Default::default()
            })
            .expect("serialize synthetic action catalog");
            let total_requests = Arc::new(AtomicUsize::new(0));
            let catalog_requests = Arc::new(AtomicUsize::new(0));
            let stop = Arc::new(AtomicBool::new(false));
            let thread_total = Arc::clone(&total_requests);
            let thread_catalog = Arc::clone(&catalog_requests);
            let thread_stop = Arc::clone(&stop);

            let handle = std::thread::spawn(move || {
                while !thread_stop.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((mut socket, _)) => {
                            let _ = socket.set_nonblocking(false);
                            let _ =
                                socket.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                            let mut reader = BufReader::new(socket.try_clone().expect("clone"));
                            let mut request_line = String::new();
                            if reader.read_line(&mut request_line).unwrap_or(0) > 0 {
                                thread_total.fetch_add(1, Ordering::AcqRel);
                                if request_line.starts_with("GET /actions/catalog") {
                                    thread_catalog.fetch_add(1, Ordering::AcqRel);
                                }
                                let mut header = String::new();
                                while header != "\r\n" {
                                    header.clear();
                                    if reader.read_line(&mut header).unwrap_or(0) == 0 {
                                        break;
                                    }
                                }
                                let _ = write!(
                                    socket,
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                    body.len()
                                );
                            }
                        }
                        Err(err) if err.kind() == ErrorKind::WouldBlock => {
                            std::thread::sleep(std::time::Duration::from_millis(2));
                        }
                        Err(_) => break,
                    }
                }
            });

            Self {
                base_url,
                total_requests,
                catalog_requests,
                stop,
                handle: Some(handle),
            }
        }

        fn total_requests(&self) -> usize {
            self.total_requests
                .load(std::sync::atomic::Ordering::Acquire)
        }

        fn catalog_requests(&self) -> usize {
            self.catalog_requests
                .load(std::sync::atomic::Ordering::Acquire)
        }
    }

    impl Drop for CountingCatalogServer {
        fn drop(&mut self) {
            self.stop.store(true, std::sync::atomic::Ordering::Release);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    /// Picking a menu item closes the menu; the command must still reach
    /// the video the menu was opened for.
    #[test]
    fn a_menu_command_that_closes_the_menu_still_acts_on_its_video() {
        const PATH: &str = "clip.mp4";
        let mut app = billboard_menu_test_app(test_scene(), item_actions::ItemActions::default());
        app.insert_resource(BillboardMenuTarget::video(7, PATH));

        let mut menu = app
            .world_mut()
            .resource_mut::<spatial_viewer_ui::ContextMenu<BillboardMenuCommand>>();
        menu.open(
            Vec2::ZERO,
            spatial_viewer_ui::ContextMenuModel {
                title: PATH.to_owned(),
                sections: Vec::new(),
            },
        );
        menu.activate(BillboardMenuCommand::SetSpeed(1.5), true);
        assert!(!menu.is_open());
        app.update();

        let settings = app.world().resource::<MediaSettings>();
        assert_eq!(settings.video(PATH).speed, 1.5);

        let mut use_as_target = |points: Vec<BillboardPoint>| {
            app.world_mut().resource_mut::<ExplorerScene>().image_points = points;
            app.world_mut()
                .resource_mut::<spatial_viewer_ui::ContextMenu<BillboardMenuCommand>>()
                .activate(BillboardMenuCommand::UseAsMorphTarget, true);
            app.update();
            let morph = app.world().resource::<ImageMorph>();
            (morph.wants_target(), morph.notice().map(str::to_owned))
        };
        assert_eq!(
            use_as_target(Vec::new()),
            (false, Some("That item is no longer here.".to_owned()))
        );
        let mut points = image_morph::tests::scattered(7);
        points[6].point_key = None;
        assert_eq!(use_as_target(points), (true, None));
    }

    /// A plugin's question isn't about what was right-clicked last, if
    /// anything was: it stays open until it's answered.
    #[test]
    fn a_plugins_question_waits_for_its_answer() {
        let right_clicked = || BillboardMenuTarget::video(7, "clip.mp4");
        for (target, allow) in [
            (BillboardMenuTarget::default(), true),
            (right_clicked(), true),
            (right_clicked(), false),
        ] {
            let server = CountingCatalogServer::start("synthetic::inspect");
            let mut scene = test_scene();
            scene.client = SpatialApiClient::new(&server.base_url);
            let mut app = billboard_menu_test_app(scene, item_actions::ItemActions::new(true));
            app.insert_resource(target);

            let sources = vec![spatial_api::SourceEntry {
                plugin_id: "example.plugin".to_owned(),
                entry_id: "asked".to_owned(),
                config: [(
                    "path".to_owned(),
                    spatial_api::ControlValue::Text("/asked".to_owned()),
                )]
                .into(),
            }];
            let outcome = app
                .world_mut()
                .resource_mut::<item_actions::ItemActions>()
                .engine
                .handle_from_viewer_module(
                    "example::panel",
                    &effects::EffectContext {
                        plugin_id: "example.plugin",
                        runtime: None,
                        current_sources: &[],
                    },
                    spatial_api::TypedEffect::OpenSources {
                        entries: sources.clone(),
                        mode: spatial_api::OpenSourcesMode::Replace,
                        push_history: false,
                    },
                );
            let effects::EffectOutcome::Confirm(id) = outcome else {
                panic!("opening a new path must ask first");
            };
            for _ in 0..3 {
                app.update();
            }
            let mut menu = app
                .world_mut()
                .resource_mut::<spatial_viewer_ui::ContextMenu<BillboardMenuCommand>>();
            assert!(menu.is_open());

            let answer = item_actions::ItemActionCommand::Answer { id, allow };
            menu.activate(BillboardMenuCommand::Action(answer), true);
            app.update();
            let opened = &app.world().resource::<StartMenuState>().sources;
            assert_eq!(effects::same_sources(opened, &sources), allow);
        }
    }

    #[test]
    fn default_plugins_leave_out_gamepads_and_bevy_audio() {
        // Gilrs opens every readable /dev/input/event* node and bevy's audio
        // plugin opens an output stream, yet the viewer reads no gamepads and
        // plays its sound through its own rodio stream (`audio_stream`).
        let plugins = viewer_default_plugins(1, default());
        assert!(plugins.contains::<bevy::gilrs::GilrsPlugin>());
        assert!(!plugins.enabled::<bevy::gilrs::GilrsPlugin>());
        assert!(plugins.contains::<bevy::audio::AudioPlugin>());
        assert!(!plugins.enabled::<bevy::audio::AudioPlugin>());
        assert!(plugins.enabled::<WindowPlugin>());
    }

    #[test]
    fn gallery_mode_skips_opening_host_audio_output() {
        let mut opened = false;
        let gallery_state = viewer_audio_playback_with(true, || {
            opened = true;
            AudioPlaybackState::without_output()
        });
        assert!(
            !opened,
            "gallery mode must not probe or open a host audio device"
        );
        assert!(!gallery_state.has_output());

        let _normal_state = viewer_audio_playback_with(false, || {
            opened = true;
            AudioPlaybackState::without_output()
        });
        assert!(
            opened,
            "normal viewer runs must still open the host audio output"
        );

        let mut app = App::new();
        app.insert_resource(ui_gallery::UiGalleryRun::new(std::path::PathBuf::from(
            "unused-gallery-out",
        )));
        app.add_systems(Startup, setup_audio_playback);
        app.update();
        assert!(
            !app.world().resource::<AudioPlaybackState>().has_output(),
            "Startup audio setup must stay silent when UiGalleryRun is active"
        );
    }

    #[test]
    fn offline_gallery_does_not_poll_action_catalog() {
        const PATH: &str = "clip.mp4";
        let health = ui_gallery::offline_health();
        let supports_item_actions = health
            .capabilities
            .iter()
            .any(|capability| capability == spatial_api::CAPABILITY_ITEM_ACTIONS_V1);
        assert!(
            supports_item_actions,
            "offline gallery health should keep advertising item_actions_v1"
        );

        let server = CountingCatalogServer::start("synthetic::inspect");
        let mut scene = test_scene();
        scene.client = SpatialApiClient::new(&server.base_url);
        let mut app =
            billboard_menu_test_app(scene, item_actions::ItemActions::new(supports_item_actions));
        app.insert_resource(ui_gallery::UiGalleryRun::new(std::path::PathBuf::from(
            "unused-gallery-out",
        )));
        app.insert_resource(BillboardMenuTarget::video(7, PATH));

        // Other systems in the billboard menu chain (both before and after the
        // skipped action driver) still run during gallery mode.
        {
            let mut menu = app
                .world_mut()
                .resource_mut::<spatial_viewer_ui::ContextMenu<BillboardMenuCommand>>();
            menu.open(
                Vec2::ZERO,
                spatial_viewer_ui::ContextMenuModel {
                    title: PATH.to_owned(),
                    sections: Vec::new(),
                },
            );
            menu.activate(BillboardMenuCommand::SetSpeed(1.25), false);
        }
        app.world_mut().resource_mut::<PauseMenuState>().paused = true;

        for _ in 0..5 {
            app.update();
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
        app.update();

        assert_eq!(
            app.world().resource::<MediaSettings>().video(PATH).speed,
            1.25,
            "billboard menu commands should keep running when gallery mode skips action polling"
        );
        assert!(
            !app.world()
                .resource::<spatial_viewer_ui::ContextMenu<BillboardMenuCommand>>()
                .is_open(),
            "refresh_billboard_menu downstream of drive_item_actions should still run in gallery mode"
        );
        assert_eq!(
            server.catalog_requests(),
            0,
            "offline gallery must not request /actions/catalog"
        );
        assert_eq!(
            server.total_requests(),
            0,
            "offline gallery must not send any requests to the synthetic host"
        );
        assert!(app
            .world()
            .resource::<item_actions::ItemActions>()
            .is_stale());
    }

    #[test]
    fn regular_session_polls_action_catalog_when_supported() {
        let server = CountingCatalogServer::start("synthetic::inspect");
        let mut scene = test_scene();
        scene.client = SpatialApiClient::new(&server.base_url);
        let mut app = billboard_menu_test_app(scene, item_actions::ItemActions::new(true));

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            app.update();
            let loaded = !app
                .world()
                .resource::<item_actions::ItemActions>()
                .sections_for(spatial_api::ActionTargetScope::SingleBillboard, None, &[])
                .is_empty();
            if loaded {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "regular viewer session did not fetch the action catalog within timeout"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        let sections = app
            .world()
            .resource::<item_actions::ItemActions>()
            .sections_for(spatial_api::ActionTargetScope::SingleBillboard, None, &[]);
        let labels: Vec<&str> = sections
            .iter()
            .flat_map(|section| section.items.iter())
            .filter_map(|item| match item {
                spatial_viewer_ui::ContextMenuItem::Action { label, .. } => Some(label.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(labels, ["synthetic::inspect"]);
        assert_eq!(server.catalog_requests(), 1);
        assert_eq!(server.total_requests(), 1);
    }

    /// Cutting away what is near would leave a hole in the picture.
    #[test]
    fn the_cutaway_spares_a_morph() {
        use bevy::ecs::system::RunSystemOnce;

        let mut app = App::new();
        app.init_resource::<ControlPanelState>()
            .init_resource::<ButtonInput<MouseButton>>()
            .insert_resource(test_scene())
            .init_resource::<ImageMorph>()
            .insert_resource(ImageLoadingState::new(Vec::new(), 1 << 30, 1, 0))
            .init_resource::<Assets<Image>>()
            .add_systems(
                Update,
                (handle_control_buttons, apply_billboard_visibility).chain(),
            );
        let select = spatial_viewer_ui::ControlBindings::default()
            .chords(Action::Select)
            .find_map(|chord| match chord.input {
                spatial_viewer_ui::Input::Mouse(button) => Some(button),
                _ => None,
            })
            .expect("a mouse button selects");
        // The slice slider held an eighth along: three cells.
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(select);
        app.world_mut().spawn((
            Button,
            Interaction::Pressed,
            spatial_viewer_ui::MenuSlider::default(),
            bevy::ui::RelativeCursorPosition {
                cursor_over: true,
                normalized: Some(Vec2::new(0.125 - 0.5, 0.0)),
            },
            spatial_viewer_ui::ViewerUiButton::SetSliceDepthFromSlider,
        ));
        app.world_mut().spawn((
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.002,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            },
            Transform::IDENTITY,
        ));
        let mut point = image_morph::tests::scattered(1).remove(0);
        point.position = Vec3::NEG_Z * BILLBOARD_WORLD_SIZE;
        let points = [point.clone()];
        let (billboard, _) = image_loading::make_test_resident(app.world_mut(), point);
        app.world_mut()
            .entity_mut(billboard)
            .insert(Visibility::Inherited);
        app.world_mut().resource_mut::<ExplorerScene>().image_points = points.to_vec();
        // Its visibility, and whether a panel opens in front of it.
        let mut shown_with = |morph: ImageMorph| {
            app.insert_resource(morph);
            app.update();
            let in_the_way = app
                .world_mut()
                .run_system_once(|obstacles: scene_obstacles::SceneObstacles| {
                    !obstacles.collect(&Transform::IDENTITY).is_empty()
                })
                .unwrap();
            let visibility = *app.world().get::<Visibility>(billboard).unwrap();
            (visibility, in_the_way)
        };
        let cut = ImageMorph::default;
        let morphing = || ImageMorph::displacing(&points, Transform::IDENTITY);
        assert_eq!(shown_with(cut()), (Visibility::Hidden, false));
        assert_eq!(shown_with(morphing()), (Visibility::Inherited, true));
        assert_eq!(shown_with(cut()), (Visibility::Hidden, false));
    }

    #[test]
    fn menu_cap_toggles_directly_while_escape_steps_back() {
        use spatial_viewer_ui::{ControlBindings, Input, TextEntryTarget, ViewerUiButton};

        let mut app = App::new();
        app.init_resource::<ControlBindings>()
            .init_resource::<ControlInputState>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<TypingFocus>()
            .init_resource::<UiInputCapture>()
            .init_resource::<PauseMenuState>()
            .init_resource::<ControlPanelState>()
            .init_resource::<MenuCombobox>()
            .init_resource::<TextEntry>()
            .init_resource::<SelectionState>()
            .add_systems(Update, toggle_pause_menu);

        let world = app.world_mut();
        world
            .resource_mut::<SelectionState>()
            .select_only_images([7]);
        world
            .resource_mut::<TextEntry>()
            .begin(TextEntryTarget::Search, "ink");
        let cap = world
            .spawn((Button, Interaction::Pressed, ViewerUiButton::PauseMenu))
            .id();
        app.update();
        let world = app.world_mut();
        assert!(world.resource::<PauseMenuState>().paused);
        assert!(!world.resource::<TextEntry>().is_active());
        assert!(world.resource::<SelectionState>().is_selected(7));
        world.resource_mut::<PauseMenuState>().screen = spatial_viewer_ui::PauseScreen::Settings;
        world.entity_mut(cap).insert(Interaction::Hovered);
        app.update();
        app.world_mut().entity_mut(cap).insert(Interaction::Pressed);
        app.update();
        assert!(!app.world().resource::<PauseMenuState>().paused);

        let world = app.world_mut();
        world.entity_mut(cap).insert(Interaction::None);
        let Input::Key(pause_key) = world
            .resource::<ControlBindings>()
            .chords(Action::PauseMenu)
            .next()
            .unwrap()
            .input
        else {
            panic!("the default pause binding is a keyboard key");
        };
        world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(pause_key);
        app.update();
        let world = app.world_mut();
        assert!(!world.resource::<SelectionState>().is_selected(7));
        assert!(!world.resource::<PauseMenuState>().paused);
        world
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset(pause_key);
        world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(pause_key);
        app.update();
        assert!(app.world().resource::<PauseMenuState>().paused);
    }

    #[test]
    fn pause_menu_button_and_escape_close_in_world_discover_without_pausing() {
        use spatial_viewer_ui::{ControlBindings, Input, ViewerUiButton};

        let mut app = App::new();
        app.init_resource::<ControlBindings>()
            .init_resource::<ControlInputState>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<TypingFocus>()
            .init_resource::<UiInputCapture>()
            .init_resource::<PauseMenuState>()
            .init_resource::<ControlPanelState>()
            .init_resource::<MenuCombobox>()
            .init_resource::<TextEntry>()
            .init_resource::<SelectionState>()
            .add_systems(Update, toggle_pause_menu);
        let world = app.world_mut();
        let cap = world
            .spawn((Button, Interaction::None, ViewerUiButton::PauseMenu))
            .id();
        world.resource_mut::<PauseMenuState>().open_discovery();
        world.entity_mut(cap).insert(Interaction::Pressed);
        app.update();
        {
            let pause = app.world().resource::<PauseMenuState>();
            assert!(!pause.discovering(), "PauseMenu button closes Discover");
            assert!(!pause.paused, "closing Discover does not pause flight");
        }

        // Escape closes Discover directly, leaving the pause menu closed.
        let world = app.world_mut();
        world.entity_mut(cap).insert(Interaction::None);
        world.resource_mut::<PauseMenuState>().open_discovery();
        let Input::Key(pause_key) = world
            .resource::<ControlBindings>()
            .chords(Action::PauseMenu)
            .next()
            .unwrap()
            .input
        else {
            panic!("the default pause binding is a keyboard key");
        };
        world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(pause_key);
        app.update();
        {
            let pause = app.world().resource::<PauseMenuState>();
            assert!(!pause.discovering());
            assert!(!pause.paused);
        }
    }

    /// Holding a slider while Escape closes its menu leaves the value where
    /// it was: the hidden slider follows neither the pointer nor the release.
    /// The next time the menu opens, the slider drags as usual.
    #[test]
    fn a_slider_held_while_escape_closes_the_menu_keeps_its_value() {
        use bevy::asset::AssetPlugin;
        use bevy::camera::{ComputedCameraValues, RenderTargetInfo, Viewport};
        use bevy::input::keyboard::{Key, KeyboardInput};
        use bevy::input::mouse::MouseButtonInput;
        use bevy::input::{ButtonState, InputPlugin};
        use bevy::ui::UiGlobalTransform;
        use spatial_viewer_ui::{ControlBindings, Input, PauseScreen, ViewerUiButton};

        const SIZE: UVec2 = UVec2::new(1920, 1080);

        fn point_at(app: &mut App, position: Vec2) {
            let world = app.world_mut();
            let mut windows = world.query_filtered::<&mut Window, With<PrimaryWindow>>();
            let mut window = windows.single_mut(world).unwrap();
            window.set_cursor_position(Some(position));
            app.update();
        }
        fn input(app: &App, action: Action) -> Input {
            let bindings = app.world().resource::<ControlBindings>();
            let chord = bindings.chords(action).next().expect("bound");
            chord.input
        }
        fn click(app: &mut App, state: ButtonState) {
            let Input::Mouse(button) = input(app, Action::Select) else {
                panic!("a mouse button selects");
            };
            app.world_mut().write_message(MouseButtonInput {
                button,
                state,
                window: Entity::PLACEHOLDER,
            });
            app.update();
        }
        fn escape(app: &mut App) {
            let Input::Key(key_code) = input(app, Action::PauseMenu) else {
                panic!("the default pause binding is a keyboard key");
            };
            for state in [ButtonState::Pressed, ButtonState::Released] {
                app.world_mut().write_message(KeyboardInput {
                    key_code,
                    logical_key: Key::Escape,
                    state,
                    text: None,
                    repeat: false,
                    window: Entity::PLACEHOLDER,
                });
                app.update();
            }
        }
        /// Where the shown button `wanted` is drawn.
        fn button_rect(app: &mut App, wanted: fn(&ViewerUiButton) -> bool) -> Rect {
            let world = app.world_mut();
            world
                .query::<(&ViewerUiButton, &ComputedNode, &UiGlobalTransform)>()
                .iter(world)
                .find(|(button, node, _)| wanted(button) && node.size().x > 0.0)
                .map(|(_, node, at)| Rect::from_center_size(at.translation, node.size()))
                .expect("the button is drawn")
        }
        /// Opens Settings with the key and the pointer, and returns where on
        /// the volume slider `fraction` is.
        fn open_settings(app: &mut App) -> impl Fn(f32) -> Vec2 {
            escape(app);
            let key = button_rect(app, |button| {
                matches!(button, ViewerUiButton::PauseSettings)
            });
            point_at(app, key.center());
            click(app, ButtonState::Pressed);
            click(app, ButtonState::Released);
            app.update();
            let menu = app.world().resource::<PauseMenuState>();
            assert!(menu.paused && menu.screen == PauseScreen::Settings);
            let track = button_rect(app, |button| {
                matches!(button, ViewerUiButton::SetAudioVolumeFromSlider)
            });
            move |fraction| Vec2::new(track.min.x + track.width() * fraction, track.center().y)
        }
        fn volume(app: &App) -> String {
            let volume = app.world().resource::<AudioSettings>().volume();
            format!("{:.0}%", volume * 100.0)
        }

        // One press of Escape leaves the Settings page, two close the menu.
        for escapes in [1, 2] {
            let mut app = App::new();
            app.add_plugins((
                MinimalPlugins,
                AssetPlugin::default(),
                InputPlugin,
                TransformPlugin,
                bevy::camera::visibility::VisibilityPlugin,
                bevy::text::TextPlugin,
                bevy::ui::UiPlugin,
                bevy::picking::PickingPlugin,
                bevy::picking::InteractionPlugin,
            ))
            .init_asset::<Mesh>()
            .init_asset::<Shader>()
            .init_asset::<Image>()
            .init_asset::<TextureAtlasLayout>()
            .add_plugins((
                HudStylePlugin {
                    user_theme_path: None,
                },
                spatial_viewer_ui::MenuStylePlugin,
                spatial_viewer_ui::HudFramePlugin,
            ))
            .insert_resource(NavigationSettings::new(10.0, 10.0))
            .init_resource::<ControlBindings>()
            .init_resource::<ControlInputState>()
            .init_resource::<TypingFocus>()
            .init_resource::<UiInputCapture>()
            .init_resource::<HudVisibility>()
            .init_resource::<PerformanceMetrics>()
            .init_resource::<PauseMenuState>()
            .init_resource::<ControlPanelState>()
            .init_resource::<DebugSettings>()
            .init_resource::<MenuCombobox>()
            .init_resource::<TextEntry>()
            .init_resource::<SelectionState>()
            .init_resource::<RenderResolutionSettings>()
            .init_resource::<AudioSettings>()
            .init_resource::<PlaybackSettings>()
            .init_resource::<ViewSettings>()
            .init_resource::<DownloadSettings>()
            .init_resource::<StartMenuState>()
            .init_resource::<SourcesForm>()
            .add_systems(Startup, |mut commands: Commands| {
                spawn_viewer_ui(&mut commands);
            })
            .add_systems(
                Update,
                (
                    handle_pause_menu_buttons,
                    handle_audio_buttons,
                    toggle_pause_menu,
                    update_pause_panels,
                    update_start_panels,
                )
                    .chain(),
            );
            app.world_mut().spawn((
                Window {
                    resolution: bevy::window::WindowResolution::new(SIZE.x, SIZE.y),
                    ..default()
                },
                PrimaryWindow,
            ));
            app.update();
            let world = app.world_mut();
            let mut cameras = world.query::<&mut Camera>();
            for mut camera in cameras.iter_mut(world) {
                camera.computed = ComputedCameraValues {
                    target_info: Some(RenderTargetInfo {
                        physical_size: SIZE,
                        scale_factor: 1.0,
                    }),
                    ..default()
                };
                camera.viewport = Some(Viewport {
                    physical_size: SIZE,
                    ..default()
                });
            }
            app.update();

            let on_slider = open_settings(&mut app);
            point_at(&mut app, on_slider(0.75));
            click(&mut app, ButtonState::Pressed);
            assert_eq!(volume(&app), "75%");

            for _ in 0..escapes {
                escape(&mut app);
            }
            let menu = app.world().resource::<PauseMenuState>();
            assert_eq!(menu.paused, escapes == 1);
            assert!(menu.screen != PauseScreen::Settings);
            for fraction in [0.5, 0.1, -0.5] {
                point_at(&mut app, on_slider(fraction));
                assert_eq!(volume(&app), "75%", "moved with the menu closed");
            }
            click(&mut app, ButtonState::Released);
            app.update();
            assert_eq!(volume(&app), "75%", "released with the menu closed");

            if escapes == 1 {
                escape(&mut app);
            }
            let on_slider = open_settings(&mut app);
            assert_eq!(volume(&app), "75%", "the menu opened again");
            point_at(&mut app, on_slider(0.5));
            click(&mut app, ButtonState::Pressed);
            assert_eq!(volume(&app), "50%");
            point_at(&mut app, on_slider(0.25));
            assert_eq!(volume(&app), "25%");
            // Off the track, it is still held.
            point_at(&mut app, on_slider(0.4) + Vec2::Y * 200.0);
            assert_eq!(volume(&app), "40%");
            click(&mut app, ButtonState::Released);
            point_at(&mut app, on_slider(0.9));
            assert_eq!(volume(&app), "40%", "released");
        }
    }

    /// Scrolling a HUD panel scrolls only the panel, not the fly speed too.
    #[test]
    fn the_wheel_sets_fly_speed_only_over_the_world() {
        let world = UiInputCapture::default();
        assert!(wheel_sets_fly_speed(false, false, &world));
        let over_panel = UiInputCapture {
            pointer_over_ui: true,
            ..default()
        };
        assert!(!wheel_sets_fly_speed(false, false, &over_panel));
        let over_window = UiInputCapture {
            pointer_over_live_window: true,
            ..default()
        };
        assert!(!wheel_sets_fly_speed(false, false, &over_window));
        assert!(!wheel_sets_fly_speed(true, false, &world));
        assert!(!wheel_sets_fly_speed(false, true, &world));
    }

    #[test]
    fn texture_sharpness_updates_only_the_scene_camera_live() {
        let mut app = App::new();
        app.insert_resource(BillboardControls::new(512, 0))
            .add_systems(PostUpdate, sync_billboard_mip_bias);
        let scene = app
            .world_mut()
            .spawn(FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.0025,
                velocity: Vec3::ZERO,
                velocity_response: CAMERA_VELOCITY_RESPONSE_PER_SECOND,
            })
            .id();
        let other = app.world_mut().spawn(MipBias(0.25)).id();
        app.update();
        assert_eq!(app.world().get::<MipBias>(scene).unwrap().0, -0.5);

        for sharpness in [0.0, 0.75, 1.0, 0.0] {
            app.world_mut()
                .resource_mut::<BillboardControls>()
                .texture_sharpness = sharpness;
            app.update();
            assert_eq!(app.world().get::<MipBias>(scene).unwrap().0, -sharpness);
            assert_eq!(app.world().get::<MipBias>(other).unwrap().0, 0.25);
        }
    }

    #[test]
    fn camera_experimental_pipeline_syncs_hdr_prepasses_and_markers_live() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.insert_resource(ExperimentalSettings {
            status: ExperimentalStatus {
                splat_probed: true,
                splat_supported: true,
                dlss_compiled: true,
                dlss_sr_supported: true,
                dlss_rr_supported: true,
                ..default()
            },
            ..default()
        });
        let camera = app
            .world_mut()
            .spawn((
                Camera3d::default(),
                FlyCamera {
                    yaw: 0.0,
                    pitch: 0.0,
                    sensitivity: 0.0025,
                    velocity: Vec3::ZERO,
                    velocity_response: CAMERA_VELOCITY_RESPONSE_PER_SECOND,
                },
            ))
            .id();
        app.add_systems(Update, sync_scene_camera_experimental_pipeline);

        // Default: no splats, no DLSS, no HDR.
        app.update();
        assert!(app
            .world()
            .get::<splat::composite::SplatCompositeCamera>(camera)
            .is_none());
        assert!(app
            .world()
            .get::<splat::composite::ViewUpscalingCamera>(camera)
            .is_none());
        assert!(app.world().get::<Hdr>(camera).is_none());
        assert_eq!(
            app.world().get::<Tonemapping>(camera),
            Some(&Tonemapping::None),
            "default non-HDR camera must disable filmic tonemapping so unlit Hero billboards keep true sRGB brightness"
        );
        assert!(app.world().get::<DepthPrepass>(camera).is_none());
        assert!(app.world().get::<MotionVectorPrepass>(camera).is_none());

        // Opt into splats + DLSS Quality + whole-view HDR.
        {
            let mut experimental = app.world_mut().resource_mut::<ExperimentalSettings>();
            experimental.gaussian_splats = true;
            experimental.hdr = true;
            experimental.dlss_quality = spatial_viewer_ui::DlssQuality::Quality;
            experimental.tonemapping = ExperimentalTonemapping::TonyMcMapface;
        }
        app.update();
        assert!(app
            .world()
            .get::<splat::composite::SplatCompositeCamera>(camera)
            .is_some());
        assert!(app
            .world()
            .get::<splat::composite::ViewUpscalingCamera>(camera)
            .is_some());
        assert!(app.world().get::<Hdr>(camera).is_some());
        assert_eq!(
            app.world().get::<Tonemapping>(camera),
            Some(&Tonemapping::TonyMcMapface)
        );
        assert!(app.world().get::<DepthPrepass>(camera).is_some());
        assert!(app.world().get::<MotionVectorPrepass>(camera).is_some());

        // Turn everything back off: camera cleanly returns to standard billboard path.
        {
            let mut experimental = app.world_mut().resource_mut::<ExperimentalSettings>();
            experimental.gaussian_splats = false;
            experimental.hdr = false;
            experimental.dlss_quality = spatial_viewer_ui::DlssQuality::Off;
        }
        app.update();
        assert!(app
            .world()
            .get::<splat::composite::SplatCompositeCamera>(camera)
            .is_none());
        assert!(app
            .world()
            .get::<splat::composite::ViewUpscalingCamera>(camera)
            .is_none());
        assert!(app.world().get::<Hdr>(camera).is_none());
        assert_eq!(
            app.world().get::<Tonemapping>(camera),
            Some(&Tonemapping::None)
        );
        assert!(app.world().get::<DepthPrepass>(camera).is_none());
        assert!(app.world().get::<MotionVectorPrepass>(camera).is_none());
    }

    #[test]
    fn storage_limit_defers_disabling_splats_while_dlss_is_negotiating_render_size() {
        let cap_128mib = splat::SplatCapability {
            probed: true,
            supported: true,
            max_storage_buffer_binding_size: 128 * 1024 * 1024,
            max_buffer_size: 128 * 1024 * 1024,
        };
        let target_2560 = UVec2::new(2560, 1440);
        let target_5760 = UVec2::new(5760, 3240);
        let native_4k_150 = u64::from(target_5760.x) * u64::from(target_5760.y); // 142.4 MiB / pass > 128 MiB
        let half_res_size = UVec2::new(2880, 1620);
        let half_res = u64::from(half_res_size.x) * u64::from(half_res_size.y); // 35.6 MiB / pass -> fits 3 passes

        let failed_2560_attempt = splat::dlss::DlssAttemptKey {
            quality: spatial_viewer_ui::DlssQuality::Performance,
            feature: spatial_viewer_ui::DlssFeature::SuperResolution,
            output_size: target_2560,
            view_upscaling: false,
        };
        let fresh_5760_layer_attempt = splat::dlss::DlssAttemptKey {
            quality: spatial_viewer_ui::DlssQuality::Performance,
            feature: spatial_viewer_ui::DlssFeature::SuperResolution,
            output_size: target_5760,
            view_upscaling: false,
        };
        let dlaa_5760_attempt = splat::dlss::DlssAttemptKey {
            quality: spatial_viewer_ui::DlssQuality::Dlaa,
            feature: spatial_viewer_ui::DlssFeature::SuperResolution,
            output_size: target_5760,
            view_upscaling: false,
        };

        // An earlier runtime error from 2560x1440 must NOT cancel negotiation
        // when resizing to a fresh 5760x3240 layer-only DLSS request.
        let mut stale_error = splat::dlss::DlssRuntimeError::default();
        stale_error.set(
            failed_2560_attempt,
            "DLSS layer upscale failed at 2560x1440".to_owned(),
        );
        let negotiating_after_resize = is_dlss_negotiating(
            true,
            fresh_5760_layer_attempt,
            &splat::dlss::DlssState::OFF,
            &stale_error,
        );
        assert!(negotiating_after_resize);
        assert_eq!(
            evaluate_splat_storage_limit(
                spatial_viewer_ui::SplatQualityMode::Quality,
                native_4k_150,
                &cap_128mib,
                negotiating_after_resize,
            ),
            SplatLimitDecision::DeferForDlss {
                transient_passes: None,
            }
        );

        // Switching from an active native-size DLAA state at 5760x3240 to
        // Performance at the same output size must also defer while Performance
        // negotiates its smaller render size.
        let active_dlaa_5760 = splat::dlss::DlssState::active_with(
            splat::dlss::DlssResolutions {
                render: target_5760,
                upscaled: target_5760,
                feature: spatial_viewer_ui::DlssFeature::SuperResolution,
            },
            dlaa_5760_attempt,
        );
        assert!(!is_dlss_negotiating(
            true,
            dlaa_5760_attempt,
            &active_dlaa_5760,
            &splat::dlss::DlssRuntimeError::default(),
        ));
        assert!(is_dlss_negotiating(
            true,
            fresh_5760_layer_attempt,
            &active_dlaa_5760,
            &splat::dlss::DlssRuntimeError::default(),
        ));

        // Once Performance settles at half resolution for 5760x3240, splats
        // downgrade to 3 passes and stay enabled.
        let active_perf_5760 = splat::dlss::DlssState::active_with(
            splat::dlss::DlssResolutions {
                render: half_res_size,
                upscaled: target_5760,
                feature: spatial_viewer_ui::DlssFeature::SuperResolution,
            },
            fresh_5760_layer_attempt,
        );
        let settled = is_dlss_negotiating(
            true,
            fresh_5760_layer_attempt,
            &active_perf_5760,
            &splat::dlss::DlssRuntimeError::default(),
        );
        assert!(!settled);
        assert_eq!(
            evaluate_splat_storage_limit(
                spatial_viewer_ui::SplatQualityMode::Quality,
                half_res,
                &cap_128mib,
                settled,
            ),
            SplatLimitDecision::Downgrade {
                preset: spatial_viewer_ui::SplatQualityMode::Performance,
                passes: 3,
            }
        );

        // Once 5760x3240 itself fails (or DLSS is off), zero-fit falls back to
        // billboards.
        let mut current_error = splat::dlss::DlssRuntimeError::default();
        current_error.set(
            fresh_5760_layer_attempt,
            "Failed to configure DLSS Super Resolution (Performance)".to_owned(),
        );
        let failed_current = is_dlss_negotiating(
            true,
            fresh_5760_layer_attempt,
            &splat::dlss::DlssState::OFF,
            &current_error,
        );
        assert!(!failed_current);
        assert_eq!(
            evaluate_splat_storage_limit(
                spatial_viewer_ui::SplatQualityMode::Quality,
                native_4k_150,
                &cap_128mib,
                failed_current,
            ),
            SplatLimitDecision::DisableSplats
        );
        assert!(!is_dlss_negotiating(
            false,
            fresh_5760_layer_attempt,
            &splat::dlss::DlssState::OFF,
            &splat::dlss::DlssRuntimeError::default(),
        ));
        current_error.clear();
        assert!(!current_error.failed_for(fresh_5760_layer_attempt));
        assert!(is_dlss_negotiating(
            true,
            fresh_5760_layer_attempt,
            &splat::dlss::DlssState::OFF,
            &current_error,
        ));
    }

    pub(crate) fn test_scene() -> ExplorerScene {
        ExplorerScene {
            projection: spatial_api::ProjectionPage {
                axis_labels: [None, None, None],
                axis_pole_labels: None,
                score_label: None,
                cap_table: Vec::new(),
                offset: 0,
                limit: 0,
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
            client: SpatialApiClient::new("http://127.0.0.1:8765"),
            projection_limit: 0,
            folders: FolderScene::default(),
            folder_generation: 0,
            catalog_generation: 0,
            texture_budget_mib: 1024,
            image_concurrency: 1,
            max_texture_side: 0,
            billboard_world_size: BILLBOARD_WORLD_SIZE,
            camera_speed: 2.0,
            navigation_reference_distance: 6.0,
            initial_view_distance: 15.0,
            axis_labels: Default::default(),
            debug_probe_billboard: false,
        }
    }
}
