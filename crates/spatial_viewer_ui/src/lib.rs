mod animations_panel;
mod choice_control;
pub use choice_control::{
    choice_form, combo_bounds, ChoiceForm, ComboChoices, ComboList, ComboOwner, ComboScrim,
    ComboTip, ComboboxPlugin, DiscoverComboState, FieldForm, FieldPart, MenuCombobox,
};
mod components_page;
mod context_menu;
mod control_panel;
mod controls_sheet;
mod distance_legend;
pub use distance_legend::{
    update_distance_legend, DistanceLegend, DistanceMetric, DistanceScale, VIRIDIS,
};
mod edit_panel;
pub mod ellipsize;
pub use ellipsize::{
    ellipsize, ellipsize_for_fonts, ellipsize_for_role, ellipsize_with, measure_text_width,
    measure_text_width_with_fonts, EllipsisMode,
};
mod experimental_panel;
mod folder_panel;
pub mod gallery_stamp;
mod graphics;
pub use graphics::{GraphicsSettings, GraphicsStatus};
mod graphics_panel;
pub use graphics_panel::{handle_graphics_buttons, update_graphics_ui};
pub mod hover_tip;
pub use hover_tip::{hover_tip_rect, spawn_hover_tip, update_hover_tip, HoverTip};
mod hud_chrome;
#[doc(hidden)]
pub use hud_chrome::{sync_menu_layout, ClosedMenu};
pub use hud_chrome::{HudFramePlugin, HudViewCamera};
mod hud_frame;
pub mod hud_style;
pub use hud_frame::{
    fit_hud_right_column, hud_dock_rect, hud_gizmo_rect, hud_right_column_max_height,
    hud_safe_frame, pause_menu_captures_input, HudRightColumn, HUD_GIZMO_MAX, HUD_INSET,
    HUD_MAX_ASPECT,
};
pub use hud_style::FontSettings;
mod input_bindings;
mod look_crosshair;
#[cfg(test)]
mod menu_layout_tests;
mod menu_style;
pub use menu_style::{
    apply_ui_cursor, spawn_chip, spawn_chip_with, spawn_menu_head_slots, spawn_menu_head_with,
    spawn_segmented, spawn_segmented_with, spawn_slider_with_head, style_focus_rings, FocusRing,
    MenuInk, MenuSlider, MenuStylePlugin, MenuText, UiCursor, WheelCaptureArea,
};
mod notices;
pub mod plugin_surfaces;
mod plugins_panel;
pub mod scenery;
mod scenery_panel;
pub use scenery_panel::{
    Dial, SceneryControl, SceneryPanelPlugin, SceneryPart, SceneryReadout, SceneryUi, Swatch,
    Switch,
};
mod score_hud;
mod session_hud;
pub use session_hud::{handle_session_hud_buttons, update_session_hud, SessionHudState};
pub mod discovery_panel;
pub use discovery_panel::{
    DiscoverInWorld, DiscoverPanelPlugin, DiscoverTileCommand, DiscoverUiPointer,
    DiscoverWorldCommand, DiscoveryUiAction, DiscoveryWorkspace, OriginalLoadStatus,
    PreviewTextureBank, SceneSeedSelection, TargetViewportTexture,
};
mod search_panel;
mod selection_box;
mod sources_panel;
mod text_edit;
mod text_entry;
mod text_field_view;
pub mod tile_grid;
pub use tile_grid::{
    linear_pool_index, pool_item_for_slot, pool_slot_index, visible_row_range, TileGrid,
    TileGridLayout, TileVirtualWindow, DEFAULT_OVERSCAN_ROWS,
};
#[cfg(test)]
mod ui_audit;
mod windows_page;

pub use animations_panel::{
    handle_animation_buttons, update_animation_button_colors, update_animation_panels,
    update_animation_text, Animation, AnimationSettings,
};
pub use components_page::{
    ComponentAction, ComponentRow, ComponentsKey, ComponentsPage, ComponentsPagePlugin,
    ComponentsPart, ComponentsReadout, ComponentsRequest, COMPONENT_ROWS,
};
pub use context_menu::{
    ContextMenu, ContextMenuItem, ContextMenuModel, ContextMenuOption, ContextMenuPlugin,
    ContextMenuRootMarker, ContextMenuSection, ContextMenuSystems,
};

pub use control_panel::{
    control_values_from_assignments, handle_control_buttons, handle_control_dropdown_scroll,
    handle_control_keyboard, parse_control_assignment, rebuild_control_widgets,
    tick_control_text_idle, update_control_button_colors, update_control_panels,
    update_control_text, ControlAction, ControlPanelState, ControlWidgetButton, ControlWidgetPanel,
    ControlWidgetRoot, ControlWidgetText, FocusOwner, PendingSubmit, TEXT_IDLE_COMMIT_SECS,
};

pub use folder_panel::{
    handle_folder_buttons, update_folder_button_colors, update_folder_panels, update_folder_text,
    FolderControls, FolderDisplay, FolderRequest,
};

pub use controls_sheet::{
    handle_controls_sheet_buttons, scroll_controls_sheet, update_controls_sheet,
    update_controls_sheet_colors, ControlsSheetState,
};
pub use edit_panel::{handle_edit_buttons, update_edit_button_colors, EditControls, EditRequest};
pub use experimental_panel::{
    handle_experimental_buttons, scroll_experimental_screen, update_experimental_button_colors,
    update_experimental_text, Dlss5Style, DlssFeature, DlssQuality, EffectiveDlss,
    ExperimentalSettings, ExperimentalSlider, ExperimentalStatus, ExperimentalTonemapping,
    SplatQualityMode, DEFAULT_DLSS5_INTENSITY, DEFAULT_DLSS5_PASSES, DEFAULT_SPLAT_BUDGET_MIB,
    DEFAULT_SPLAT_FILL_RADIUS, DEFAULT_SPLAT_GAUSSIANS_PER_PIXEL, MAX_DLSS5_PASSES,
    MAX_SPLAT_FILL_RADIUS, MIN_DLSS5_PASSES, TONEMAPPING_NAMES,
};
pub use input_bindings::{
    capture_binding, update_control_input_state, update_typing_focus, Action, ActionCategory,
    ActionContext, BindingConflict, BindingEditor, BindingRefusal, BindingSlot, BindingSource,
    Chord, ControlBindings, ControlInput, ControlInputState, DefaultBinding, Gesture, HoldMode,
    Input, Modifier, Modifiers, PluginKeyNav, PluginKeyboardFocus, Slots, TypingFocus,
    UiPointerInput, WindowKeyboardFocus, SLOT_COUNT,
};
pub use look_crosshair::{spawn_look_crosshair, LookCrosshair};
pub use plugin_surfaces::{
    handle_plugin_ui_interactions, plugin_hud_suspended, position_plugin_hud_slots,
    resolve_tone_color, sanitize_plugin_text, spawn_plugin_hud_layer,
    sync_active_plugin_text_display, sync_plugin_hud_visibility, sync_plugin_ui_surfaces,
    update_plugin_surface_pointer_capture, wcag_contrast_ratio, PluginFloatingLayer,
    PluginHudLayer, PluginLayoutBox, PluginLeftStackSlot, PluginPanelAnchor, PluginPanelRoot,
    PluginPixelCanvas, PluginPointerButton, PluginRightColumnHost, PluginSurfaceInteractive,
    PluginSurfacesPlugin, PluginUiEvent, PluginUiEvents, PluginUiInputSystems, PluginUiNode,
    PluginUiPanelSpec, PluginUiRuntimeState, PluginUiSurfaceStyle, PluginUiSurfaces,
    PluginUiTextRole, PluginUiTone, PluginUiWidget, MAX_PLUGIN_PANEL_HEIGHT_PX,
    MAX_PLUGIN_PANEL_WIDTH_PX, MIN_PLUGIN_PANEL_HEIGHT_PX, MIN_PLUGIN_PANEL_WIDTH_PX,
};
pub use plugins_panel::{
    badges as plugin_badges, config_fields, format_viewer_permission, handle_plugins_buttons,
    surface_badge_label, tick_plugins_panel, update_plugins_button_colors, update_plugins_panels,
    update_plugins_text, ConfigField, FieldKind, PendingToggle, PendingUninstall, PlanReview,
    PluginDetail, PluginPanelCommand, PluginsPanel, PluginsPanelPlugin, PluginsRequest,
    ViewerModuleRuntimeInfo, ViewerModuleRuntimeStatus, OS_TRUST_DISCLOSURE, PLAN_ROWS,
    PLUGIN_FIELD_ROWS, PLUGIN_ROWS, WASM_SANDBOX_DISCLOSURE,
};
pub use score_hud::{
    handle_score_buttons, update_score_hud, ScoreHud, ScoreHudNavigation, ScoreHudState,
    ScoreNavigationRequest,
};
pub use search_panel::{
    apply_search_typing, handle_search_buttons, update_search_button_colors, update_search_panels,
    update_search_text, SearchControls, SearchRequest,
};
pub use selection_box::{
    spawn_selection_box, update_selection_box, SelectionBox, SelectionBoxNode,
};
pub use sources_panel::{
    apply_source_typing, describe_source, local_folder_entry, local_folder_path, FormKey,
    FormPurpose, SourcesForm, SourcesRequest, ValidationTicket, LOCAL_FS_PATH_KEY,
    LOCAL_FS_PLUGIN_ID, SOURCE_FIELD_ROWS, SOURCE_ROWS,
};
pub use text_edit::{TextClipboard, TextEditBuffer};
pub use text_entry::{
    handle_text_entry_keyboard, update_rename_prompt, ActivePluginTextInput, PluginTextEntryBox,
    PoleDraftState, RenamePromptPart, TextEntry, TextEntryBox, TextEntryTarget,
    MAX_PLUGIN_SURFACE_CHARS, MAX_TARGET_POLE_CHARS, TARGET_POLE_COUNT,
};
pub use text_field_view::{
    TextFieldBinding, TextFieldCaret, TextFieldSelectedSpan, TextFieldSuffixSpan, TextFieldText,
    TextFieldViewport,
};
pub use windows_page::{
    handle_window_picker_buttons, update_window_picker_button_colors, update_window_picker_panels,
    update_window_picker_text, WindowPicker, WindowPickerEntry, WindowPlacement,
    WINDOW_PICKER_ROWS,
};

use std::collections::{HashMap, VecDeque};

use bevy::prelude::*;
use bevy::ui::{FocusPolicy, RelativeCursorPosition};
use bevy::window::PrimaryWindow;
use spatial_api::SourceEntry;

use animations_panel::spawn_animations_screen;
use bevy::ecs::query::QueryData;
use control_panel::spawn_control_panel_pill;
use controls_sheet::spawn_controls_sheet;
use edit_panel::spawn_edit_pill;
use experimental_panel::spawn_experimental_screen;
use folder_panel::spawn_folder_pill;
use hud_chrome::{
    spawn_cruise_readout, spawn_dock, spawn_dock_drawers, spawn_expand_arrow, style_cruise,
    style_pill, DockCap, DockDrawer, ExpandArrowTarget, HudInk, READOUT_WIDTH,
};
use hud_style::{CapButton, Chassis, EngravedLabel, HudKey, HudToggle, LabelInk, TextRole};
use menu_style::{
    key_node, menu_chassis, spawn_key, spawn_key_row, spawn_menu_body, spawn_menu_head,
    spawn_menu_key, spawn_menu_text, spawn_toggle_row, spawn_tray, KeyRow, MenuScrim,
    MENU_AREA_PADDING,
};
pub use notices::{update_viewer_notices, ViewerNotices};
use plugins_panel::spawn_plugins_screen;
use search_panel::spawn_search_pill;
use text_entry::spawn_rename_prompt;
use windows_page::{spawn_window_keyboard_hint, spawn_windows_screen};

const MIN_BASE_SPEED: f32 = 0.05;
const MAX_BASE_SPEED: f32 = 5_000.0;
const SCROLL_SPEED_FACTOR: f32 = 0.08;
const SHIFT_SPEED_MULTIPLIER: f32 = 3.0;
const CRUISE_RISE_PER_SECOND: f32 = 0.15;
const CRUISE_DECAY_PER_SECOND: f32 = 1.8;
const CRUISE_ALIGNMENT_THRESHOLD: f32 = -0.25;
/// Peak speed boost added at full cruise pressure: effective speed is
/// `base_speed * (1 + cruise_pressure * CRUISE_SPEED_GAIN)`.
const CRUISE_SPEED_GAIN: f32 = 21.0;
const CLUSTER_GRID_FACTOR: f32 = 4.0;
const PERF_SAMPLE_COUNT: usize = 120;
const PERF_GRAPH_BARS: usize = 40;
const PERF_HISTOGRAM_BINS: usize = 12;
/// Weight applied to off-axis distance when picking the nearest position in
/// an axis direction, so a same-row neighbor beats a nearer diagonal one.
const DIRECTIONAL_ORTHOGONAL_WEIGHT: f32 = 2.0;
/// VRAM budget bounds for resident billboard textures, in MiB.
///
/// This is what bounds the cache now that every image is decoded at source
/// resolution: sizes differ ~100x across a catalog, so a count of images
/// cannot bound the memory that actually runs out. The floor holds a few
/// large textures; the ceiling exceeds current consumer VRAM so the slider
/// is never the binding constraint on a big card.
pub const MIN_TEXTURE_BUDGET_MIB: u32 = 512;
pub const MAX_TEXTURE_BUDGET_MIB: u32 = 24576;
/// ~350 average-sized BC7 textures, a fraction of a 32 GiB card, leaving
/// room for the render targets and everything else on the GPU. Exported so
/// the CLI default and the slider cannot drift apart.
pub const DEFAULT_TEXTURE_BUDGET_MIB: u32 = 6144;
/// Slider granularity, so a drag lands on round values.
const TEXTURE_BUDGET_STEP_MIB: u32 = 256;
/// Tier-0 BC1+zstd single-file disk cache defaults and bounds, in MiB.
/// 128 MiB comfortably holds ~12–13k real photographic/art images (~9–10 KiB
/// each), while 512 MiB covers ~50k images. Disk-backed caching (`true`) is
/// default; disabling selects pure RAM-only mode with zero disk cache I/O.
pub const DEFAULT_TILE_CACHE_ENABLED: bool = true;
pub const MIN_TILE_CACHE_MIB: u32 = 16;
pub const MAX_TILE_CACHE_MIB: u32 = 1024;
pub const DEFAULT_TILE_CACHE_MIB: u32 = 128;
const TILE_CACHE_STEP_MIB: u32 = 16;
const MIN_RENDER_SCALE: f32 = 0.25;
const MAX_RENDER_SCALE: f32 = 1.5;
const RENDER_SCALE_STEP: f32 = 0.05;
const AUDIO_VOLUME_STEP: f32 = 0.05;

/// Explicit global UI z-order layers keeping sandboxed plugin panels strictly
/// below viewer modals, comboboxes, and context menus (`ContextMenu` = 100).
pub const PLUGIN_HUD_Z_INDEX: i32 = 0;
pub const PAUSE_OVERLAY_Z_INDEX: i32 = 50;
pub const START_OVERLAY_Z_INDEX: i32 = 51;
pub const DOCK_MENU_CAP_Z_INDEX: i32 = 52;
pub const MENU_COMBOBOX_Z_INDEX: i32 = 60;

#[derive(Resource)]
pub struct NavigationSettings {
    pub base_speed: f32,
    /// Scene-scale reference (roughly the coordinate spacing) used to size
    /// view-dependent thresholds such as billboard LOD and eviction distances.
    /// It is a static property of the loaded scene and does not affect speed.
    pub reference_distance: f32,
    pub shift_speed_multiplier: f32,
    pub cruise_pressure: f32,
    pub speed_pill_expanded: bool,
    pub status: NavigationStatus,
    navigation_request: Option<NavigationRequest>,
}

#[derive(Resource)]
pub struct NavigationTargets {
    positions: Vec<Vec3>,
    grid: SpatialGrid,
    clusters: Vec<Vec3>,
}

#[derive(Debug, Clone)]
struct SpatialGrid {
    cell_size: f32,
    cells: HashMap<IVec3, Vec<usize>>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NavigationStatus {
    pub cruise_pressure: f32,
    pub velocity_multiplier: f32,
    pub effective_speed: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NavigationRequest {
    TeleportNearest,
    SnapOrbitNearestCluster,
    FocusNearestImage,
    JumpNextVisibleCluster,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BillboardFacingAxis {
    X,
    Y,
    Z,
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisGizmoFace {
    PositiveX,
    NegativeX,
    PositiveY,
    NegativeY,
    PositiveZ,
    NegativeZ,
}

#[derive(Clone, Copy, Resource)]
pub struct BillboardFacingSettings {
    pub axis: BillboardFacingAxis,
}

#[derive(Resource)]
pub struct BillboardControls {
    pub max_texture_side: u32,
    /// Normalized sharpness of billboard textures.
    pub texture_sharpness: f32,
    /// VRAM ceiling, in MiB, for resident billboard textures.
    pub texture_budget_mib: u32,
    /// Disk-backed cache (`true`, default): persist Tier-0 BC1+zstd tiles in a
    /// single bounded cache file. Disabled (`false`): strictly RAM-only.
    pub tile_cache_enabled: bool,
    /// User-bounded ceiling for the single-file BC1+zstd tile cache, in MiB.
    pub tile_cache_budget_mib: u32,
    pub billboards_pill_expanded: bool,
    pub show_coordinates: bool,
    /// Manually dragged billboards snap to the coordinate-spacing grid when
    /// the drag is released.
    pub snap_to_grid: bool,
    /// The billboard under the pointer grows a little.
    pub grow_on_hover: bool,
    pub score_strength: f32,
}

#[derive(Resource, Default)]
pub struct AxisGizmoState {
    selected_face: Option<AxisGizmoFace>,
    requested_face: Option<AxisGizmoFace>,
    hovered_face: Option<AxisGizmoFace>,
    requested_direction: Option<Vec3>,
}

#[derive(Resource, Default, Clone, Copy, PartialEq)]
pub struct BillboardStats {
    pub entity_count: usize,
    pub loaded: usize,
    pub failed: usize,
    pub in_flight: usize,
    pub pending: usize,
    /// Pending points the scheduler could actually start right now. Excludes
    /// points deferred as ineligible (behind the camera, beyond bounds),
    /// which stay counted in `pending` but will not be scheduled until the
    /// view changes — so only this number means "work is waiting on us".
    pub schedulable_pending: usize,
    pub uploaded_textures: usize,
    pub uploaded_bytes: usize,
    pub upload_queue: usize,
    /// VRAM the resident billboard textures occupy, and the ceiling they are
    /// held under. This is what bounds the cache now that every image is
    /// decoded at source resolution.
    pub texture_bytes_used: usize,
    pub texture_budget_bytes: usize,
    pub orientation_updated: usize,
    pub orientation_checked: usize,
    pub orientation_skipped: usize,
    /// Points near enough and in front of the camera to be worth showing,
    /// and how many of those actually have a texture.
    ///
    /// This is what the user perceives, and it is deliberately not `loaded`:
    /// residency counts every texture in memory including the ones behind
    /// the camera, so they rank a run that fills the view worse than one
    /// that hoards textures nobody can see.
    pub visible_billboards: usize,
    pub visible_textured: usize,
    pub visible_mid: usize,
    pub visible_hero: usize,
    /// Unique images covered by at least one tier (Base, Mid, or Hero).
    pub unique_covered: usize,
    /// Importance-weighted perceptual quality across visible billboards in
    /// `[0.0, 1.0]` (`1.0` = full-res Hero, smooth rolloff for 512 px Mid and
    /// 128 px Base tiles, `0.0` = untextured marker).
    pub perceptual_quality: f32,
    /// How alpha classification split this run's encode work: surfaces
    /// taking the fast opaque BC7 preset versus those needing the
    /// alpha-aware one, with the encode time each group actually cost.
    /// Cumulative over the run.
    pub encode_opaque_surfaces: usize,
    pub encode_mixed_surfaces: usize,
    pub encode_opaque_texels: u64,
    pub encode_mixed_texels: u64,
    pub encode_opaque_nanos: u64,
    pub encode_mixed_nanos: u64,
    /// Cumulative over the run.
    pub cache_churn: BillboardCacheChurn,
    /// Resident Tier-0 GPU-instanced base atlas tiles (128x128 BC1 + mips).
    pub base_tiled: usize,
    pub base_in_flight: usize,
    /// True while Tier-0 base workers, disk hydration, or staged uploads have
    /// active work outstanding.
    pub base_busy: bool,
    pub base_vram_bytes: usize,
    /// Resident Tier-1 GPU-instanced mid atlas tiles (512x512 BC7 + mips).
    pub mid_tiled: usize,
    pub mid_in_flight: usize,
    /// True while Tier-1 mid workers or staged uploads have active work
    /// outstanding.
    pub mid_busy: bool,
    pub mid_vram_bytes: usize,
    /// Tier-0 single-file BC1+zstd disk cache telemetry.
    pub tile_cache_enabled: bool,
    pub tile_cache_demoted: bool,
    pub tile_cache_entries: usize,
    pub tile_cache_used_bytes: u64,
    pub tile_cache_max_bytes: u64,
}

/// How much work the texture cache has spent displacing its own residents.
///
/// With the budget full, residents are evicted to admit better-placed
/// images; that is the cache doing its job. Load/unload at a camera that is
/// not moving is not, and shows up here as `reloads` climbing while nothing
/// in the view changes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BillboardCacheChurn {
    /// Residents evicted to make room for an arriving image.
    pub evicted_for_arrivals: usize,
    /// Residents evicted because the cache, counting decodes still in
    /// flight, was over its budget.
    pub evicted_over_budget: usize,
    /// Successfully decoded images dropped on arrival for lack of room.
    pub discarded_decodes: usize,
    /// Billboards admitted for an image evicted earlier in the same catalog.
    pub reloads: usize,
    /// The part of `reloads` that took free room rather than displacing a
    /// resident.
    pub reloads_into_free_room: usize,
}

impl BillboardCacheChurn {
    pub fn evictions(self) -> usize {
        self.evicted_for_arrivals + self.evicted_over_budget
    }

    /// What accumulated after `earlier` was read, for a measurement window.
    pub fn since(self, earlier: Self) -> Self {
        Self {
            evicted_for_arrivals: self
                .evicted_for_arrivals
                .saturating_sub(earlier.evicted_for_arrivals),
            evicted_over_budget: self
                .evicted_over_budget
                .saturating_sub(earlier.evicted_over_budget),
            discarded_decodes: self
                .discarded_decodes
                .saturating_sub(earlier.discarded_decodes),
            reloads: self.reloads.saturating_sub(earlier.reloads),
            reloads_into_free_room: self
                .reloads_into_free_room
                .saturating_sub(earlier.reloads_into_free_room),
        }
    }
}

#[derive(Resource, Default)]
pub struct DebugSettings {
    pub debug_pill_expanded: bool,
    /// Colors the gaps between neighboring items by how far apart they were
    /// before grid snapping.
    pub show_distance_indicator: bool,
}

/// Durations the benchmark button cycles through. A short run answers "is
/// this fast right now", the longer ones cover enough camera travel for
/// loading, refresh and eviction to all be exercised.
pub const BENCHMARK_DURATIONS_SECONDS: [u64; 3] = [15, 30, 60];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BenchmarkPhase {
    #[default]
    Idle,
    Recording,
    Complete,
}

/// One update stage's contribution to the frame, as shown in the report.
#[derive(Debug, Clone)]
pub struct BenchmarkStageRow {
    pub stage: String,
    pub mean_ms: f64,
    pub worst_ms: f64,
    /// Mean stage time as a fraction of the mean frame time.
    pub share: f64,
}

/// What a finished benchmark shows on screen. The full record — every stage,
/// the worst frames with their breakdowns, hardware counters — goes to the
/// JSON file named by `report_path`.
#[derive(Debug, Clone)]
pub struct BenchmarkReport {
    pub summary: String,
    pub bottleneck: &'static str,
    pub stages: Vec<BenchmarkStageRow>,
    pub fps: f32,
    pub p95_ms: f32,
    pub p99_ms: f32,
    pub sampled_frames: usize,
    pub decode_busy_fraction: f32,
    pub starved_fraction: f32,
    pub upload_mib_per_second: f32,
    /// Where the full report landed, or why it could not be written.
    pub report_path: Result<std::path::PathBuf, String>,
}

#[derive(Resource)]
pub struct BenchmarkControls {
    pub phase: BenchmarkPhase,
    /// 0..=1 while recording.
    pub progress: f32,
    pub report: Option<BenchmarkReport>,
    duration_index: usize,
    start_requested: bool,
    /// Overrides the cycled duration for one run.
    requested_duration: Option<std::time::Duration>,
}

impl Default for BenchmarkControls {
    fn default() -> Self {
        Self {
            phase: BenchmarkPhase::Idle,
            progress: 0.0,
            report: None,
            duration_index: 0,
            start_requested: false,
            requested_duration: None,
        }
    }
}

impl BenchmarkControls {
    pub fn duration_seconds(&self) -> u64 {
        BENCHMARK_DURATIONS_SECONDS[self.duration_index]
    }

    fn cycle_duration(&mut self) {
        self.duration_index = (self.duration_index + 1) % BENCHMARK_DURATIONS_SECONDS.len();
    }

    fn request_start(&mut self) {
        self.start_requested = true;
        self.report = None;
        self.progress = 0.0;
    }

    /// Requests a run of an explicit length, independent of the button's
    /// duration cycle. Used by `--benchmark <seconds>`.
    pub fn request_start_for(&mut self, duration: std::time::Duration) {
        self.request_start();
        self.requested_duration = Some(duration);
    }

    /// Takes a pending start request, so the benchmark system owns the
    /// transition out of `Idle` and a click cannot start two runs.
    pub fn take_start_request(&mut self) -> Option<std::time::Duration> {
        if !std::mem::take(&mut self.start_requested) {
            return None;
        }
        Some(
            self.requested_duration
                .take()
                .unwrap_or_else(|| std::time::Duration::from_secs(self.duration_seconds())),
        )
    }

    pub fn status_line(&self) -> String {
        match self.phase {
            BenchmarkPhase::Idle => {
                format!("Benchmark {} s   idle", self.duration_seconds())
            }
            BenchmarkPhase::Recording => {
                format!("Recording {:>3.0}%", self.progress * 100.0)
            }
            BenchmarkPhase::Complete => self
                .report
                .as_ref()
                .map(|report| report.summary.clone())
                .unwrap_or_else(|| "Complete".to_owned()),
        }
    }

    /// Multi-line detail for the expanded panel.
    pub fn detail_lines(&self) -> String {
        let Some(report) = self.report.as_ref() else {
            return match self.phase {
                BenchmarkPhase::Recording => {
                    "Fly through the catalog while this records.".to_owned()
                }
                _ => "Run a benchmark to profile this catalog.".to_owned(),
            };
        };
        let mut lines = format!(
            "frames {:>6}   fps {:>6.1}
p95 {:>6.2} ms   p99 {:>6.2} ms
decode busy {:>4.0}%  starved {:>4.0}%
upload {:>6.1} MiB/s

limit: {}

top stages (mean / worst ms)",
            report.sampled_frames,
            report.fps,
            report.p95_ms,
            report.p99_ms,
            report.decode_busy_fraction * 100.0,
            report.starved_fraction * 100.0,
            report.upload_mib_per_second,
            report.bottleneck,
        );
        for row in &report.stages {
            lines.push_str(&format!(
                "\n{:<22} {:>6.2} {:>6.2}",
                truncate_stage(&row.stage),
                row.mean_ms,
                row.worst_ms
            ));
        }
        match &report.report_path {
            Ok(path) => lines.push_str(&format!("\n\nsaved {}", path.display())),
            Err(error) => lines.push_str(&format!("\n\nnot saved: {error}")),
        }
        lines
    }
}

/// Keeps the stage column aligned in the fixed-width panel.
fn truncate_stage(stage: &str) -> String {
    const MAX: usize = 22;
    if stage.len() <= MAX {
        return stage.to_owned();
    }
    format!("{}...", &stage[..MAX - 3])
}

#[derive(Resource)]
pub struct PerformanceMetrics {
    frame_times_ms: VecDeque<f32>,
    max_samples: usize,
    pub last_frame_ms: f32,
    pub fps: f32,
    pub metrics_pill_expanded: bool,
}

/// Generates `PauseScreen` and its exhaustive `PauseScreen::ALL` list from a
/// single declaration so UI gallery registration cannot fall out of sync.
macro_rules! define_pause_screens {
    (
        $(#[$meta:meta])*
        pub enum $name:ident {
            #[default]
            $first:ident,
            $($rest:ident),* $(,)?
        }
    ) => {
        $(#[$meta])*
        pub enum $name {
            #[default]
            $first,
            $($rest),*
        }

        impl $name {
            /// Every variant of [`Self`] in declaration order.
            pub const ALL: &'static [Self] = &[Self::$first, $(Self::$rest),*];
        }
    };
}

define_pause_screens! {
    /// A level in the pause menu hierarchy. `Escape` and the on-screen back
    /// controls both step back exactly one level, so the traversal order here is
    /// the single source of truth for that structure.
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
    pub enum PauseScreen {
        #[default]
        Main,
        Settings,
        CatalogOptions,
        Discover,
        Controls,
        Animations,
        Windows,
        Plugins,
        Experimental,
        Scenery,
        Components,
    }
}

#[derive(Resource, Default)]
pub struct PauseMenuState {
    pub paused: bool,
    pub screen: PauseScreen,
    /// The components screen opened over the scene, because something in it
    /// needs one, rather than from Settings.
    pub components_over_scene: bool,
    /// Discover is open in the world without pausing flight, independent of
    /// the pause overlay (`paused`). Kept separate so opening Discover from the
    /// world or the catalog sources overlay never leaves a pause screen behind.
    pub discover_open: bool,
    /// How many times Discover was asked for, open already or not. Whoever
    /// answers a request rather than the open state compares it with the
    /// last count it saw.
    pub discover_requests: u32,
}

/// A right press released while the scene is live before it became a look-drag.
///
/// UI panels, in-world surfaces, and plugins never capture right-button presses
/// while the scene is live; anything in the world that opens a context menu or
/// runs a secondary-click action consumes this message on release instead.
#[derive(Message, Clone, Copy, Debug)]
pub struct WorldRightClick;

/// Snapshot of where this frame's pointer input belongs, sampled after
/// `bevy_ui` focus runs and before any gameplay click handler. World-space
/// click/drag systems consult this instead of re-deriving UI state so a click
/// consumed by the UI (buttons, panels, open menus) can never also reach the
/// 3D scene — including on the exact frame a menu closes.
#[derive(Resource, Default, Clone, Copy, PartialEq, Eq)]
pub struct UiInputCapture {
    /// The cursor is over an interactive or panel UI node this frame.
    pub pointer_over_ui: bool,
    /// The pause or start menu was open when this frame's input was sampled;
    /// stays true for the whole frame even if a button press closes the menu
    /// later in the same frame.
    pub menu_open: bool,
    /// A right-click menu was open when this frame's input was sampled; a
    /// press anywhere then belongs to it (outside it, the press dismisses
    /// it).
    pub context_menu_open: bool,
    /// The cursor is over a window's content in the world (or a press began
    /// there), which takes the pointer for its application the way a panel
    /// does. Set after this snapshot is taken, by whoever owns those windows.
    pub pointer_over_live_window: bool,
    /// The cursor is over a window's bar: presses there are the world's (the
    /// bar is the window's handle), but its right-click opens the window's
    /// menu. Set with `pointer_over_live_window`.
    pub pointer_over_live_window_bar: bool,
    /// The cursor is over the in-world Discover gallery's drag handle bar:
    /// left presses belong to the viewer's selection tools, while live windows
    /// and picture menus behind the bar must yield.
    pub pointer_over_discover_bar: bool,
    /// The cursor is over a sandboxed plugin surface (HUD panel, 2D canvas, or
    /// interactive 3D primitive). Included in [`Self::pointer_taken`] and
    /// [`Self::wants_pointer`] so world-space tools yield automatically.
    pub pointer_over_plugin_surface: bool,
    /// True while right-drag camera look has crossed its drag threshold and is
    /// actively turning the camera. Updated by the viewer's look-drag system.
    pub look_dragging: bool,
}

impl UiInputCapture {
    /// True when a click at the current cursor position belongs to the UI
    /// rather than the 3D world.
    pub fn blocks_world_clicks(&self) -> bool {
        self.pointer_taken() || self.menu_open || self.context_menu_open
    }

    /// The cursor is over something that takes the pointer from the scene:
    /// a panel, a window in the world, or a sandboxed plugin surface.
    pub fn pointer_taken(&self) -> bool {
        self.pointer_over_ui || self.pointer_over_live_window || self.pointer_over_plugin_surface
    }

    /// Alias of [`Self::pointer_taken`]: true when UI, a live window, or a
    /// plugin surface wants pointer ownership this frame.
    pub fn wants_pointer(&self) -> bool {
        self.pointer_taken()
    }
}

/// Runs in `PreUpdate` after `UiSystems::Focus` so every `Update` system sees
/// a consistent snapshot of this frame's UI pointer ownership.
///
/// Short-circuits the full `&Interaction` scan on steady-state frames where no
/// `Interaction` component changed or was removed, while always clearing
/// per-frame world/menu overlay flags cleanly without spurious change marking.
#[allow(clippy::too_many_arguments)]
pub fn update_ui_input_capture(
    mut capture: ResMut<UiInputCapture>,
    pause_menu: Res<PauseMenuState>,
    in_world: Option<Res<DiscoverInWorld>>,
    discover_pointer: Option<Res<DiscoverUiPointer>>,
    interactions: Query<&Interaction>,
    changed_interactions: Query<(), Changed<Interaction>>,
    mut removed_interactions: RemovedComponents<Interaction>,
    mut cached_over_ui: Local<Option<bool>>,
) {
    // In-world Discover maps its pointer from the gallery content surface: the
    // pointer belongs to the Discover UI anywhere on the panel, while the drag
    // handle bar below it leaves the pointer to the viewer's selection tools.
    // A popped-out card's return icon (`pointer.ui_click`) also claims the
    // pointer even after the user switches Discover to 2D overlay mode.
    let in_world_enabled = in_world.as_deref().is_some_and(|world| world.enabled);
    let world_pointer = discover_pointer
        .as_deref()
        .filter(|pointer| {
            pointer.ui_click
                || (in_world_enabled && pause_menu.discovering() && pointer.cursor.is_some())
        })
        .map(|pointer| pointer.over_ui);
    let pointer_over_ui = match world_pointer {
        Some(over) => over,
        None => {
            let any_removed = removed_interactions.read().next().is_some();
            if cached_over_ui.is_none() || !changed_interactions.is_empty() || any_removed {
                let over = interactions
                    .iter()
                    .any(|interaction| *interaction != Interaction::None);
                *cached_over_ui = Some(over);
                over
            } else {
                cached_over_ui.unwrap_or(false)
            }
        }
    };
    let pointer_over_discover_bar = in_world_enabled
        && pause_menu.discovering()
        && discover_pointer
            .as_deref()
            .is_some_and(|pointer| pointer.over_bar);
    // The catalog options screen only opens with the pause menu, while 2D
    // Discover opens as a fullscreen modal without pausing; either one pauses
    // world navigation and right-drag camera look. Per-frame overlay flags
    // (`context_menu_open`, `pointer_over_live_window*`,
    // `pointer_over_plugin_surface`, `look_dragging`) reset here every frame
    // before their owners re-assert them.
    let discover_modal_open = discover_modal_open(&pause_menu, in_world.as_deref());
    let next = UiInputCapture {
        pointer_over_ui,
        menu_open: pause_menu.paused || discover_modal_open,
        context_menu_open: false,
        pointer_over_live_window: false,
        pointer_over_live_window_bar: false,
        pointer_over_discover_bar,
        pointer_over_plugin_surface: false,
        look_dragging: false,
    };
    capture.set_if_neq(next);
}

#[derive(Resource)]
pub struct RenderResolutionSettings {
    scale: f32,
    pending_resolution: bool,
}

/// Master volume for video audio, set from the pause-menu settings slider and
/// applied to the viewer's audio sink each frame.
#[derive(Resource)]
pub struct AudioSettings {
    volume: f32,
}

/// App-wide video playback settings from the pause-menu settings screen.
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
pub struct PlaybackSettings {
    /// Videos open where they were left, as MPC-HC's "Remember file
    /// position" does; off, they always open at the start.
    pub remember_position: bool,
}

impl Default for PlaybackSettings {
    fn default() -> Self {
        Self {
            remember_position: true,
        }
    }
}

/// How Discover opens when launched from the viewer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DiscoverUiMode {
    /// Interactive 3D gallery billboard in the world with a drag handle bar.
    #[default]
    InWorld,
    /// Fullscreen 2D modal overlay on the main window.
    Overlay2d,
}

impl DiscoverUiMode {
    pub fn is_in_world(self) -> bool {
        matches!(self, Self::InWorld)
    }

    pub fn summary(self) -> &'static str {
        match self {
            Self::InWorld => "Discover opens as a 3D gallery in the world",
            Self::Overlay2d => "Discover opens as a 2D overlay",
        }
    }
}

/// App-wide settings for the view, from the pause-menu settings screen.
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
pub struct ViewSettings {
    /// Each catalog view opens with the camera where it was left there:
    /// position, direction and base speed.
    pub remember_camera: bool,
    /// Whether Discover opens as an in-world 3D gallery or the 2D overlay.
    pub discover_ui_mode: DiscoverUiMode,
}

impl Default for ViewSettings {
    fn default() -> Self {
        Self {
            remember_camera: true,
            discover_ui_mode: DiscoverUiMode::InWorld,
        }
    }
}

/// Where a right-click "Download" saves media fetched from the web.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum DownloadDestination {
    /// The user's Downloads folder, in a folder per site.
    #[default]
    DownloadsFolder,
    /// The catalog server's own cache, beside what it fetched.
    CatalogCache,
    /// A folder the user chose, in a folder per site.
    Folder(std::path::PathBuf),
}

/// App-wide download settings, from the pause-menu settings screen.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct DownloadSettings {
    pub destination: DownloadDestination,
    /// "Choose folder" was pressed: the viewer opens a folder dialog and
    /// clears this.
    pub choose_folder_requested: bool,
    /// Feedback when the folder dialog could not be opened or returned an
    /// unusable location; shown alongside the unchanged destination.
    pub dialog_error: Option<String>,
}

impl DownloadSettings {
    /// Names where downloads go, plus any folder-picker error below it.
    pub fn summary(&self) -> String {
        let destination = match &self.destination {
            DownloadDestination::DownloadsFolder => {
                "Downloads save to your Downloads folder".to_owned()
            }
            DownloadDestination::CatalogCache => "Downloads save to the catalog cache".to_owned(),
            DownloadDestination::Folder(folder) => format!(
                "Downloads save to {}",
                truncate_path_label(&folder.to_string_lossy(), 30)
            ),
        };
        match self.dialog_error.as_deref() {
            Some(error) => format!("{destination}\n{error}"),
            None => destination,
        }
    }
}

/// Whether the interface (panels, the axis gizmo, video control strips)
/// is hidden, for a clear view of the scene. Menus the user opens still
/// show. Not kept between sessions.
#[derive(Resource, Default)]
pub struct HudVisibility {
    pub hidden: bool,
}

/// The panels around the edge of the window, hidden with the interface.
#[derive(Component)]
pub struct HudPanels;

/// Hides or shows the interface when its key is pressed outside a menu.
pub fn toggle_hud(
    input: ControlInput,
    pause_menu: Res<PauseMenuState>,
    mut hud: ResMut<HudVisibility>,
) {
    if !pause_menu.paused && input.just_pressed(Action::ToggleHud) {
        hud.hidden = !hud.hidden;
    }
}

pub fn update_hud_panels(
    hud: Res<HudVisibility>,
    mut panels: Query<&mut Visibility, With<HudPanels>>,
) {
    let visibility = if hud.hidden {
        Visibility::Hidden
    } else {
        Visibility::Inherited
    };
    for mut panel in &mut panels {
        panel.set_if_neq(visibility);
    }
}

/// A stepper's direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Lower,
    Higher,
}

#[derive(Resource)]
pub struct StartMenuState {
    pub rootless: bool,
    /// The ordered sources the next load reads: local folders and whatever
    /// the host's source plugins describe.
    pub sources: Vec<SourceEntry>,
    pub status: String,
    /// A catalog load is running on a background thread. The options stay
    /// editable meanwhile: loading again replaces it, and stopping gives it
    /// up.
    pub loading: bool,
    /// A native folder picker dialog is open on a background thread; start
    /// menu actions wait until it closes.
    pub picking_folder: bool,
    add_folder_requested: bool,
    load_requested: bool,
    stop_load_requested: bool,
    use_current_requested: bool,
    clear_requested: bool,
    reset_layout_requested: bool,
}

#[derive(Component, Clone, Copy)]
pub enum ViewerUiButton {
    SetSpeedFromSlider,
    ToggleNavigationPill,
    FocusNearestImage,
    JumpNextVisibleCluster,
    ToggleControlPanelPill,
    SelectControlDropdownOption(usize),
    SetSliceDepthFromSlider,
    ToggleBillboardsPill,
    SetBillboardAxis(BillboardFacingAxis),
    ToggleBillboardCoordinates,
    ToggleBillboardGridSnap,
    ToggleBillboardHoverGrowth,
    SetScoreStrengthFromSlider,
    NavigateScores(ScoreNavigationRequest),
    SetTextureSharpnessFromSlider,
    SetTextureBudgetFromSlider,
    ToggleTileDiskCache,
    SetTileCacheBudgetFromSlider,
    ToggleFolderPill,
    OpenAllFolders,
    CloseAllFolders,
    ToggleFolderTags,
    ToggleFolderCloseIcons,
    ToggleFolderBackgrounds,
    UndoArrangement,
    RedoArrangement,
    ToggleSearchPill,
    FocusSearch,
    SelectSearchMatches,
    PrevSearchMatch,
    NextSearchMatch,
    ToggleDebugPill,
    ToggleDistanceIndicator,
    StartBenchmark,
    CycleBenchmarkDuration,
    TogglePerformancePill,
    PauseMenu,
    PauseResume,
    PauseSettings,
    PauseBack,
    /// The Sources key of the open catalog panel: opens the catalog's
    /// sources screen.
    OpenCatalogSources,
    Discover(discovery_panel::Action),
    /// Opens the Discover Review workspace's destination picker combobox.
    DiscoverDestinationOpen,
    /// Opens the Discover Target workspace's overflow sampler picker combobox.
    DiscoverSamplerOpen,
    PauseControls,
    PauseAnimations,
    PauseWindows,
    PausePlugins,
    PauseExperimental,
    PauseScenery,
    PauseQuit,
    ToggleGaussianSplats,
    SetSplatQuality(SplatQualityMode),
    SetExperimentalFromSlider(ExperimentalSlider),
    ToggleSplatJitter,
    SetDlssQuality(DlssQuality),
    SetDlssFeature(DlssFeature),
    ToggleDlss5,
    SetDlss5Style(Dlss5Style),
    ToggleDlss5Temporal,
    ToggleExperimentalHdr,
    CycleExperimentalTonemapping,
    SetResolutionScaleFromSlider,
    ToggleRasterShadowMaps,
    ToggleSolariLighting,
    /// Opens the Settings > Display > Font combobox.
    SettingsFontOpen,
    SetAudioVolumeFromSlider,
    ToggleRememberPlaybackPosition,
    ToggleRememberCamera,
    SaveDownloadsToDownloadsFolder,
    SaveDownloadsToCatalogCache,
    ChooseDownloadFolder,
    SetDiscoverModeInWorld,
    SetDiscoverModeOverlay,
    ToggleAnimationsDisabled,
    ToggleAnimation(Animation),
    SetAnimationScaleFromSlider,
    StartAddFolder,
    StartClearFolders,
    StartLoadFolders,
    StartStopLoad,
    StartUseCurrentCatalog,
    StartResetLayout,
    SourceRemove(usize),
    SourceMoveUp(usize),
    /// Picks the source type the form edits, by index: a segment of the
    /// two-type switch, or the single type's checkbox.
    SourceTypePick(usize),
    /// Opens the source type combobox.
    SourceTypeOpen,
    /// A `−` or `+` key of a number field of the source form.
    SourceFieldStep(usize, Step),
    /// A choice key of a field of the source form: a switch, a checkbox or
    /// a segment, by option index.
    SourceFieldPick(usize, usize),
    /// Opens a field's combobox.
    SourceFieldOpen(usize),
    /// A form field's value box: a click on a text field starts typing.
    SourceFieldEdit(usize),
    SourceAdd,
    RefreshWindowList,
    PlaceWindow(usize, WindowPlacement),
    /// The viewer-session command input box on the Windows screen.
    SessionCommandEdit,
    /// Launches the typed command in the built-in Wayland session.
    LaunchSessionApp(WindowPlacement),
    /// Starts the built-in Wayland session without launching a command yet.
    StartWindowSession,
    PluginsRefresh,
    PluginsPage(Step),
    PluginEnable(usize),
    PluginDisable(usize),
    PluginRestart(usize),
    PluginToggleConfig(usize),
    PluginToggleLogs(usize),
    PluginConfirm(usize),
    PluginCancel(usize),
    /// A `−` or `+` key of a number field of the open plugin form.
    PluginFieldStep(usize, Step),
    /// A choice key of a settings field: a switch, a checkbox or a segment,
    /// by option index.
    PluginFieldPick(usize, usize),
    /// Opens a settings field's combobox.
    PluginFieldOpen(usize),
    /// A settings field's value box: a click on a text field starts typing.
    PluginFieldEdit(usize),
    PluginSaveConfig,
    PluginResetConfig,
    PluginRefreshLogs,
    /// The install bar's specifier box: a click starts typing.
    PluginSpecEdit,
    PluginResolve,
    PluginCheckUpdates,
    PluginRollback,
    PluginRollbackConfirm,
    PluginRollbackCancel,
    PluginPlanApprove,
    PluginPlanCancel,
    /// Another page of the approval view's nodes.
    PluginPlanPage(Step),
    PluginInstallDismiss,
    PluginUninstall(usize),
    /// Manual reload trigger for a plugin's viewer-side Wasm module(s).
    PluginReloadViewerModule(usize),
    /// A row of the menus' combobox, by visible row.
    MenuComboOption(usize),
    /// A key, switch or slider of the Scenery screen.
    Scenery(SceneryControl),
    /// A key of the Components screen, or the one that opens it.
    Components(ComponentsKey),
}

#[derive(Component, Clone, Copy)]
pub enum ViewerUiText {
    SpeedSummary,
    ControlPanelSummary,
    ControlPanelStats,
    ControlStatLabel(usize),
    ControlStatValue(usize),
    ControlSliceDepth,
    ControlStatError,
    ControlDropdownTitle,
    ControlDropdownOption(usize),
    BillboardsSummary,
    BillboardsDetails,
    BillboardCoordinatesMark,
    BillboardGridSnapMark,
    BillboardHoverGrowthMark,
    BillboardTextureSharpnessSummary,
    BillboardTextureLimit,
    BillboardTextureBudgetSummary,
    BillboardTileCacheMark,
    BillboardTileCacheSummary,
    BillboardScoreStrength,
    ScoreLabel,
    ScoreCounter,
    FolderSummary,
    FolderTagsMark,
    FolderCloseIconsMark,
    FolderBackgroundsMark,
    SearchSummary,
    SearchQuery,
    SearchResults,
    DebugSummary,
    DistanceIndicatorMark,
    BenchmarkStatus,
    BenchmarkDetails,
    PerformanceSummary,
    PerformanceDetails,
    ResolutionSummary,
    SettingsFontValue,
    AudioVolumeSummary,
    RememberPlaybackPositionMark,
    RememberCameraMark,
    DownloadDestinationSummary,
    DiscoverUiModeSummary,
    AnimationsDisabledMark,
    AnimationScaleSummary,
    AnimationMark(Animation),
    ExperimentalSplatsMark,
    ExperimentalSplatStatus,
    ExperimentalSlider(ExperimentalSlider),
    ExperimentalSplatJitterMark,
    ExperimentalDlssStatus,
    ExperimentalDlss5Mark,
    ExperimentalDlss5Status,
    ExperimentalDlss5TemporalMark,
    ExperimentalHdrMark,
    ExperimentalTonemappingLabel,
    Scenery(SceneryReadout),
    Components(ComponentsReadout),
    StartStatus,
    SourcesSummary,
    SourceRowLabel(usize),
    SourceTypeLabel,
    SourceTypeDetail,
    SourceFieldLabel(usize),
    SourceFieldDetail(usize),
    SourceFieldValue(usize),
    /// A segment's label of the two-type switch.
    SourceTypeOption(usize),
    /// A field's checkbox label or combobox value.
    SourceFieldChoice(usize),
    /// A segment's label of a field's two-option switch.
    SourceFieldOption(usize, usize),
    SourceFormStatus,
    WindowListStatus,
    WindowSessionStatus,
    WindowSessionCommandValue,
    WindowRowTitle(usize),
    WindowRowExecutable(usize),
    WindowKeyboardHint,
    PluginsStatus,
    PluginsPageLabel,
    PluginRowTitle(usize),
    PluginRowBadges(usize),
    PluginRowDetail(usize),
    PluginRowStatus(usize),
    PluginRowViewerModules(usize),
    PluginConfirmText(usize),
    PluginDetailTitle,
    PluginFieldLabel(usize),
    PluginFieldValue(usize),
    /// A settings field's checkbox label or combobox value.
    PluginFieldChoice(usize),
    /// A segment's label of a settings field's two-option switch.
    PluginFieldOption(usize, usize),
    PluginLogText,
    PluginSpecValue,
    PluginRollbackText,
    PluginPlanSummary,
    PluginPlanDisclosure,
    PluginPlanPreflight,
    PluginPlanLoss,
    PluginPlanNodeTitle(usize),
    PluginPlanNodeMeta(usize),
    PluginPlanNodePermissions(usize),
    PluginPlanNodeAdded(usize),
    PluginPlanMore,
    PluginInstallText,
    /// The menus' combobox title and filter lines.
    MenuComboTitle,
    /// A row's label of the menus' combobox.
    MenuComboOption(usize),
    Notices,
}

#[derive(Component, Clone, Copy)]
pub enum ViewerUiPanel {
    Discover,
    NavigationPill,
    NavigationExpanded,
    SpeedFill,
    ExperimentalSliderFill(ExperimentalSlider),
    ControlPanelPill,
    ControlPanelExpanded,
    ControlStatRow(usize),
    ControlStats,
    ControlSliceFill,
    ControlStatErrorRow,
    ControlDropdown,
    ControlDropdownOption(usize),
    /// The muted dot of a dropdown row whose option has a tooltip.
    ControlDropdownOptionInfo(usize),
    BillboardsPill,
    BillboardsExpanded,
    BillboardScoreStrength,
    BillboardScoreStrengthFill,
    BillboardTextureSharpnessFill,
    BillboardTextureLimit,
    BillboardTextureBudgetFill,
    BillboardTileCacheFill,
    FolderPill,
    FolderExpanded,
    SearchPill,
    SearchExpanded,
    EditPill,
    DebugPill,
    DebugExpanded,
    PerformancePill,
    PerformanceExpanded,
    PauseOverlay,
    PauseMain,
    PauseSettings,
    PauseControls,
    PauseAnimations,
    PauseExperimental,
    PauseScenery,
    /// A part of the Scenery screen that shows, hides or resizes.
    Scenery(SceneryPart),
    PauseComponents,
    /// A part of the Components screen that shows or hides.
    Components(ComponentsPart),
    ResolutionScaleFill,
    AudioVolumeFill,
    AnimationScaleFill,
    StartOverlay,
    SourceRow(usize),
    /// A part of the source type picker.
    SourceTypePart(FieldPart),
    SourceField(usize),
    SourceFieldDetail(usize),
    /// A part of a source field's controls.
    SourceFieldPart(usize, FieldPart),
    PauseWindows,
    WindowSessionBar,
    WindowRow(usize),
    WindowKeyboardHint,
    PausePlugins,
    PluginsPager,
    PluginRow(usize),
    PluginRowViewerModules(usize),
    PluginConfirm(usize),
    PluginDetail,
    PluginField(usize),
    /// A part of a settings field's controls.
    PluginFieldPart(usize, FieldPart),
    PluginConfigActions,
    PluginLogs,
    PluginInstallBar,
    PluginRollbackPrompt,
    PluginPlan,
    PluginPlanNode(usize),
    PluginPlanPager,
    PluginInstallProgress,
    /// The menus' shared combobox popup.
    MenuCombobox,
    /// A row of the menus' combobox.
    MenuComboOption(usize),
    /// The muted dot of a menu combobox row whose option has a tooltip.
    MenuComboOptionInfo(usize),
    Notices,
}

#[derive(Component, Clone, Copy)]
pub enum PerfGraph {
    Time,
    Histogram,
}

pub type ButtonInteractionQuery<'w, 's> = Query<
    'w,
    's,
    (&'static Interaction, &'static ViewerUiButton),
    (Changed<Interaction>, With<Button>),
>;
pub type UiTextQuery<'w, 's> = Query<'w, 's, (&'static mut Text, &'static ViewerUiText)>;
pub type UiButtonColorQuery<'w, 's> = Query<
    'w,
    's,
    (&'static ViewerUiButton, &'static Interaction, ButtonFace),
    (With<Button>, Without<CapButton>),
>;

/// How a button shows that it is active or disabled. A themed key or toggle
/// takes it as its selection and disabled state, a slider as its disabled
/// state; a chassis keeps its look; any other button shows it as its
/// background color.
#[derive(QueryData)]
#[query_data(mutable)]
pub struct ButtonFace {
    background: &'static mut BackgroundColor,
    key: Option<&'static mut HudKey>,
    toggle: Option<&'static mut HudToggle>,
    chassis: Has<Chassis>,
    slider: Option<&'static mut menu_style::MenuSlider>,
}

/// A button's look, shown active or disabled.
pub(crate) trait ShowButtonState {
    /// Show the state; `background` is the color a plain button takes.
    fn show(self, active: bool, disabled: bool, background: Color);
}

impl ShowButtonState for Mut<'_, BackgroundColor> {
    fn show(mut self, _active: bool, _disabled: bool, background: Color) {
        self.set_if_neq(BackgroundColor(background));
    }
}

impl ShowButtonState for ButtonFaceItem<'_, '_> {
    fn show(mut self, active: bool, disabled: bool, background: Color) {
        if let Some(key) = self.key.as_mut() {
            let shown = key.with_selected(active).with_disabled(disabled);
            key.set_if_neq(shown);
        } else if let Some(toggle) = self.toggle.as_mut() {
            let shown = HudToggle {
                on: active,
                disabled,
                ..**toggle
            };
            toggle.set_if_neq(shown);
        } else if let Some(slider) = self.slider.as_mut() {
            slider.set_if_neq(menu_style::MenuSlider { disabled });
        } else if !self.chassis {
            self.background.show(active, disabled, background);
        }
    }
}
pub type UiPanelQuery<'w, 's> = Query<'w, 's, (&'static mut Node, &'static ViewerUiPanel)>;

impl NavigationSettings {
    pub fn new(base_speed: f32, reference_distance: f32) -> Self {
        Self {
            base_speed: base_speed.clamp(MIN_BASE_SPEED, MAX_BASE_SPEED),
            reference_distance: reference_distance.max(1.0),
            shift_speed_multiplier: SHIFT_SPEED_MULTIPLIER,
            speed_pill_expanded: false,
            status: NavigationStatus {
                velocity_multiplier: 1.0,
                effective_speed: base_speed,
                ..default()
            },
            cruise_pressure: 0.0,
            navigation_request: None,
        }
    }

    pub fn apply_scroll_delta(&mut self, scroll_delta: f32) {
        let factor = 1.0 + scroll_delta * SCROLL_SPEED_FACTOR;
        if factor > 0.0 {
            self.base_speed = (self.base_speed * factor).clamp(MIN_BASE_SPEED, MAX_BASE_SPEED);
        }
    }

    pub fn retarget_reference_distance(&mut self, reference_distance: f32) {
        self.reference_distance = reference_distance.max(1.0);
    }

    /// Sets the base speed, within the range the speed slider covers.
    pub fn set_base_speed(&mut self, base_speed: f32) {
        self.base_speed = base_speed.clamp(MIN_BASE_SPEED, MAX_BASE_SPEED);
    }

    /// Sets the base speed from a slider position. Each step along the
    /// track multiplies the speed, so slow and fast scenes get equal room,
    /// and the result is rounded to the two digits the readout shows.
    fn set_speed_from_slider(&mut self, normalized_x: f32) {
        let range = MAX_BASE_SPEED / MIN_BASE_SPEED;
        let speed = MIN_BASE_SPEED * range.powf(normalized_x.clamp(0.0, 1.0));
        let unit = 10.0_f32.powi(speed.log10().floor() as i32 - 1);
        self.set_base_speed((speed / unit).round() * unit);
    }

    /// Inverse of [`Self::set_speed_from_slider`], for the fill bar.
    fn speed_slider_percent(&self) -> f32 {
        let range = MAX_BASE_SPEED / MIN_BASE_SPEED;
        let fraction = (self.base_speed / MIN_BASE_SPEED).ln() / range.ln();
        fraction.clamp(0.0, 1.0) * 100.0
    }

    fn toggle_speed_pill(&mut self) {
        self.speed_pill_expanded = !self.speed_pill_expanded;
    }

    fn request_navigation(&mut self, request: NavigationRequest) {
        self.navigation_request = Some(request);
    }

    pub fn has_navigation_request(&self) -> bool {
        self.navigation_request.is_some()
    }

    pub fn take_navigation_request(&mut self) -> Option<NavigationRequest> {
        self.navigation_request.take()
    }

    /// Computes the next cruise pressure without mutating `self`, allowing
    /// callers to skip `ResMut` change marking when idle.
    pub fn next_cruise_pressure(
        &self,
        movement: Vec3,
        previous_velocity: Vec3,
        delta_seconds: f32,
    ) -> f32 {
        let dt = delta_seconds.max(0.0);
        let moving = movement.length_squared() > f32::EPSILON;
        let reversing = moving
            && previous_velocity.length_squared() > f32::EPSILON
            && movement
                .normalize_or_zero()
                .dot(previous_velocity.normalize_or_zero())
                < CRUISE_ALIGNMENT_THRESHOLD;

        let next = if moving && !reversing {
            self.cruise_pressure + CRUISE_RISE_PER_SECOND * dt
        } else {
            self.cruise_pressure - CRUISE_DECAY_PER_SECOND * dt
        };
        next.clamp(0.0, 1.0)
    }

    /// Cruise pressure rises while the camera moves steadily forward and
    /// decays when it stops or reverses. It depends only on the camera's own
    /// motion, never on the surrounding images.
    pub fn update_cruise_pressure(
        &mut self,
        movement: Vec3,
        previous_velocity: Vec3,
        delta_seconds: f32,
    ) {
        self.cruise_pressure =
            self.next_cruise_pressure(movement, previous_velocity, delta_seconds);
    }

    /// Speed multiplier contributed by cruise pressure, in `[1, 1 + gain]`.
    pub fn cruise_multiplier(&self) -> f32 {
        1.0 + self.cruise_pressure.clamp(0.0, 1.0) * CRUISE_SPEED_GAIN
    }
}

impl NavigationStatus {
    pub fn with_velocity_multiplier(mut self, velocity_multiplier: f32) -> Self {
        self.velocity_multiplier = velocity_multiplier.max(0.0);
        self.effective_speed *= self.velocity_multiplier;
        self
    }
}

impl NavigationTargets {
    pub fn from_positions<I>(positions: I) -> Self
    where
        I: IntoIterator<Item = Vec3>,
    {
        let positions: Vec<Vec3> = positions.into_iter().collect();
        Self {
            grid: SpatialGrid::from_positions(&positions),
            clusters: cluster_centers(&positions),
            positions,
        }
    }

    pub fn replace_positions<I>(&mut self, positions: I)
    where
        I: IntoIterator<Item = Vec3>,
    {
        self.positions = positions.into_iter().collect();
        self.grid = SpatialGrid::from_positions(&self.positions);
        self.clusters = cluster_centers(&self.positions);
    }

    pub fn nearest_to(&self, position: Vec3) -> Option<Vec3> {
        self.grid
            .nearby_positions(position, self.grid.cell_size * 3.0, &self.positions)
            .into_iter()
            .chain(self.positions.iter().copied())
            .min_by(|left, right| {
                left.distance_squared(position)
                    .total_cmp(&right.distance_squared(position))
            })
    }

    /// Nearest position lying in the `axis` direction from `origin`,
    /// preferring positions close to the axis line: a candidate must advance
    /// at least `min_advance` along `axis`, and among candidates the one with
    /// the smallest `advance + weight * off_axis_distance` wins, so stepping
    /// through a regular grid follows the row rather than cutting diagonals.
    /// Positions rejected by `permitted` (e.g. currently invisible ones) are
    /// never returned.
    pub fn nearest_in_direction(
        &self,
        origin: Vec3,
        axis: Vec3,
        min_advance: f32,
        permitted: impl Fn(Vec3) -> bool,
    ) -> Option<Vec3> {
        let axis = axis.normalize_or_zero();
        if axis.length_squared() <= f32::EPSILON {
            return None;
        }
        self.positions
            .iter()
            .copied()
            .filter_map(|position| {
                if !permitted(position) {
                    return None;
                }
                let displacement = position - origin;
                let advance = displacement.dot(axis);
                if advance <= min_advance {
                    return None;
                }
                let off_axis = (displacement - axis * advance).length();
                Some((position, advance + DIRECTIONAL_ORTHOGONAL_WEIGHT * off_axis))
            })
            .min_by(|left, right| left.1.total_cmp(&right.1))
            .map(|(position, _)| position)
    }

    pub fn nearest_cluster_to(&self, position: Vec3) -> Option<Vec3> {
        self.clusters.iter().copied().min_by(|left, right| {
            left.distance_squared(position)
                .total_cmp(&right.distance_squared(position))
        })
    }

    pub fn next_visible_cluster(&self, position: Vec3, forward: Vec3) -> Option<Vec3> {
        let forward = forward.normalize_or_zero();
        if forward.length_squared() <= f32::EPSILON {
            return None;
        }
        self.clusters
            .iter()
            .copied()
            .filter_map(|cluster| {
                let to_cluster = cluster - position;
                let forward_distance = to_cluster.dot(forward);
                if forward_distance <= 0.0 {
                    return None;
                }
                let alignment = to_cluster.normalize_or_zero().dot(forward).max(0.0);
                if alignment < 0.35 {
                    return None;
                }
                Some((cluster, forward_distance / alignment.max(0.001)))
            })
            .min_by(|left, right| left.1.total_cmp(&right.1))
            .map(|(cluster, _)| cluster)
    }
}

impl SpatialGrid {
    fn from_positions(positions: &[Vec3]) -> Self {
        let cell_size = estimate_spatial_cell_size(positions);
        let mut cells: HashMap<IVec3, Vec<usize>> = HashMap::new();
        for (index, position) in positions.iter().enumerate() {
            cells
                .entry(Self::cell_key(*position, cell_size))
                .or_default()
                .push(index);
        }
        Self { cell_size, cells }
    }

    fn cell_key(position: Vec3, cell_size: f32) -> IVec3 {
        (position / cell_size.max(0.001)).floor().as_ivec3()
    }

    fn nearby_positions(&self, center: Vec3, radius: f32, positions: &[Vec3]) -> Vec<Vec3> {
        if positions.is_empty() {
            return Vec::new();
        }
        let radius = radius.max(self.cell_size);
        let center_key = Self::cell_key(center, self.cell_size);
        let cell_radius = (radius / self.cell_size).ceil() as i32;
        let radius_squared = radius * radius;
        let mut nearby = Vec::new();
        for z in -cell_radius..=cell_radius {
            for y in -cell_radius..=cell_radius {
                for x in -cell_radius..=cell_radius {
                    let key = center_key + IVec3::new(x, y, z);
                    let Some(indices) = self.cells.get(&key) else {
                        continue;
                    };
                    nearby.extend(indices.iter().filter_map(|index| {
                        let position = positions.get(*index).copied()?;
                        (position.distance_squared(center) <= radius_squared).then_some(position)
                    }));
                }
            }
        }
        nearby
    }
}

impl Default for BillboardFacingSettings {
    fn default() -> Self {
        Self {
            axis: BillboardFacingAxis::All,
        }
    }
}

impl BillboardFacingAxis {
    pub fn label(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
            Self::All => "All",
        }
    }
}

impl AxisGizmoFace {
    pub fn opposite(self) -> Self {
        match self {
            Self::PositiveX => Self::NegativeX,
            Self::NegativeX => Self::PositiveX,
            Self::PositiveY => Self::NegativeY,
            Self::NegativeY => Self::PositiveY,
            Self::PositiveZ => Self::NegativeZ,
            Self::NegativeZ => Self::PositiveZ,
        }
    }
}

impl AxisGizmoState {
    /// Clicking the face the camera is already snapped to flips the view to
    /// the opposite face, matching common 3D viewport gizmo behavior.
    pub fn request_face(&mut self, face: AxisGizmoFace) {
        let face = if self.selected_face == Some(face) {
            face.opposite()
        } else {
            face
        };
        self.selected_face = Some(face);
        self.requested_face = Some(face);
    }

    pub fn has_pending_request(&self) -> bool {
        self.requested_face.is_some() || self.requested_direction.is_some()
    }

    pub fn take_requested_face(&mut self) -> Option<AxisGizmoFace> {
        self.requested_face.take()
    }

    /// Clicking a gizmo sphere tile orients the view to an arbitrary
    /// (non-axis-aligned) direction, so it is tracked separately from the
    /// discrete face requests; it also clears any snapped face selection
    /// since the view is no longer aligned with one.
    pub fn request_direction(&mut self, direction: Vec3) {
        self.selected_face = None;
        self.requested_direction = Some(direction);
    }

    pub fn take_requested_direction(&mut self) -> Option<Vec3> {
        self.requested_direction.take()
    }

    pub fn is_selected(&self, face: AxisGizmoFace) -> bool {
        self.selected_face == Some(face)
    }

    /// Manual camera rotation invalidates the snapped-face state.
    pub fn clear_selection(&mut self) {
        self.selected_face = None;
    }

    pub fn set_hovered(&mut self, face: Option<AxisGizmoFace>) {
        self.hovered_face = face;
    }

    pub fn hovered(&self) -> Option<AxisGizmoFace> {
        self.hovered_face
    }

    pub fn selected(&self) -> Option<AxisGizmoFace> {
        self.selected_face
    }
}

impl BillboardControls {
    /// Whether billboards grow on hover before the user has chosen.
    pub const DEFAULT_GROW_ON_HOVER: bool = true;
    pub const DEFAULT_SCORE_STRENGTH: f32 = 0.85;
    pub const DEFAULT_TEXTURE_SHARPNESS: f32 = 0.5;

    pub fn new(texture_budget_mib: u32, max_texture_side: u32) -> Self {
        Self {
            max_texture_side,
            texture_sharpness: Self::DEFAULT_TEXTURE_SHARPNESS,
            texture_budget_mib,
            tile_cache_enabled: DEFAULT_TILE_CACHE_ENABLED,
            tile_cache_budget_mib: DEFAULT_TILE_CACHE_MIB,
            billboards_pill_expanded: false,
            show_coordinates: false,
            snap_to_grid: false,
            grow_on_hover: Self::DEFAULT_GROW_ON_HOVER,
            score_strength: Self::DEFAULT_SCORE_STRENGTH,
        }
    }

    /// The VRAM ceiling in bytes, as the loader accounts for it.
    pub fn texture_budget_bytes(&self) -> usize {
        self.texture_budget_mib as usize * 1024 * 1024
    }

    pub fn texture_sharpness(&self) -> f32 {
        if self.texture_sharpness.is_finite() {
            self.texture_sharpness.clamp(0.0, 1.0)
        } else {
            Self::DEFAULT_TEXTURE_SHARPNESS
        }
    }

    pub fn score_strength(&self) -> f32 {
        if self.score_strength.is_finite() {
            self.score_strength.clamp(0.0, 1.0)
        } else {
            Self::DEFAULT_SCORE_STRENGTH
        }
    }

    /// Maps a normalized slider position to a budget on a quadratic curve, so
    /// the low end (where a few hundred MiB matters) stays fine-grained while
    /// the top end still reaches tens of GiB within one drag.
    fn set_texture_budget_from_slider(&mut self, normalized_x: f32) {
        let fraction = normalized_x.clamp(0.0, 1.0).powi(2);
        let span = (MAX_TEXTURE_BUDGET_MIB - MIN_TEXTURE_BUDGET_MIB) as f32;
        let raw = MIN_TEXTURE_BUDGET_MIB as f32 + fraction * span;
        let stepped =
            (raw / TEXTURE_BUDGET_STEP_MIB as f32).round() as u32 * TEXTURE_BUDGET_STEP_MIB;
        self.texture_budget_mib = stepped.clamp(MIN_TEXTURE_BUDGET_MIB, MAX_TEXTURE_BUDGET_MIB);
    }

    /// Inverse of [`Self::set_texture_budget_from_slider`], for the fill bar.
    pub fn texture_budget_slider_percent(&self) -> f32 {
        let span = (MAX_TEXTURE_BUDGET_MIB - MIN_TEXTURE_BUDGET_MIB) as f32;
        let fraction = (self
            .texture_budget_mib
            .saturating_sub(MIN_TEXTURE_BUDGET_MIB)) as f32
            / span;
        fraction.clamp(0.0, 1.0).sqrt() * 100.0
    }

    fn toggle_tile_cache(&mut self) {
        self.tile_cache_enabled = !self.tile_cache_enabled;
    }

    /// Maps a normalized slider position to the BC1+zstd disk cache cap on a
    /// quadratic curve so 16–128 MiB stays fine-grained while 1024 MiB stays
    /// reachable in one drag.
    pub fn set_tile_cache_budget_from_slider(&mut self, normalized_x: f32) {
        let fraction = normalized_x.clamp(0.0, 1.0).powi(2);
        let span = (MAX_TILE_CACHE_MIB - MIN_TILE_CACHE_MIB) as f32;
        let raw = MIN_TILE_CACHE_MIB as f32 + fraction * span;
        let stepped = (raw / TILE_CACHE_STEP_MIB as f32).round() as u32 * TILE_CACHE_STEP_MIB;
        self.tile_cache_budget_mib = stepped.clamp(MIN_TILE_CACHE_MIB, MAX_TILE_CACHE_MIB);
    }

    pub fn tile_cache_slider_percent(&self) -> f32 {
        let span = (MAX_TILE_CACHE_MIB - MIN_TILE_CACHE_MIB) as f32;
        let fraction = (self
            .tile_cache_budget_mib
            .saturating_sub(MIN_TILE_CACHE_MIB)) as f32
            / span;
        fraction.clamp(0.0, 1.0).sqrt() * 100.0
    }

    fn toggle_pill(&mut self) {
        self.billboards_pill_expanded = !self.billboards_pill_expanded;
    }

    fn toggle_show_coordinates(&mut self) {
        self.show_coordinates = !self.show_coordinates;
    }

    fn toggle_snap_to_grid(&mut self) {
        self.snap_to_grid = !self.snap_to_grid;
    }

    fn toggle_grow_on_hover(&mut self) {
        self.grow_on_hover = !self.grow_on_hover;
    }
}

impl DebugSettings {
    fn toggle_pill(&mut self) {
        self.debug_pill_expanded = !self.debug_pill_expanded;
    }
}

impl Default for PerformanceMetrics {
    fn default() -> Self {
        Self {
            frame_times_ms: VecDeque::with_capacity(PERF_SAMPLE_COUNT),
            max_samples: PERF_SAMPLE_COUNT,
            last_frame_ms: 0.0,
            fps: 0.0,
            metrics_pill_expanded: false,
        }
    }
}

impl PauseMenuState {
    /// `Escape`: closes Discover when it is open in the world, otherwise opens
    /// the menu at the top level if it's closed, or steps back one level.
    pub fn escape_pressed(&mut self) {
        if !self.paused {
            if self.discover_open {
                self.close_discovery();
            } else {
                self.paused = true;
                self.screen = PauseScreen::Main;
            }
            return;
        }
        self.back();
    }

    /// Steps back one level in the menu hierarchy; closes the menu entirely
    /// from the top level. Shared by `Escape` and every on-screen back button
    /// so all of them navigate identically.
    pub fn back(&mut self) {
        match self.screen {
            PauseScreen::Main => self.resume(),
            PauseScreen::Settings
            | PauseScreen::Controls
            | PauseScreen::Animations
            | PauseScreen::Windows
            | PauseScreen::Plugins
            | PauseScreen::Experimental
            | PauseScreen::Scenery => self.screen = PauseScreen::Main,
            PauseScreen::Components if !self.components_over_scene => {
                self.screen = PauseScreen::Settings;
            }
            // Opened from the scene, not from a menu, so leaving returns
            // straight to it.
            PauseScreen::CatalogOptions | PauseScreen::Components => self.resume(),
            PauseScreen::Discover => self.close_discovery(),
        }
    }

    /// The controls shortcut: opens the menu on the controls sheet, or
    /// closes it from there.
    pub fn toggle_controls(&mut self) {
        if self.paused && self.screen == PauseScreen::Controls {
            self.resume();
        } else {
            self.discover_open = false;
            self.paused = true;
            self.screen = PauseScreen::Controls;
        }
    }

    pub fn resume(&mut self) {
        self.paused = false;
        self.screen = PauseScreen::Main;
        self.discover_open = false;
    }

    fn open_settings(&mut self) {
        self.discover_open = false;
        self.screen = PauseScreen::Settings;
    }

    pub(crate) fn open_windows(&mut self) {
        self.discover_open = false;
        self.screen = PauseScreen::Windows;
    }

    pub(crate) fn open_plugins(&mut self) {
        self.discover_open = false;
        self.screen = PauseScreen::Plugins;
    }

    /// Opens the components screen, over the scene or from Settings.
    pub fn open_components(&mut self, over_scene: bool) {
        self.discover_open = false;
        self.paused = true;
        self.screen = PauseScreen::Components;
        self.components_over_scene = over_scene;
    }

    /// Opens Discover in the world (or over the centered pause overlay when
    /// [`crate::DiscoverInWorld`] is disabled), without pausing flight.
    pub fn open_discovery(&mut self) {
        self.paused = false;
        self.discover_open = true;
        self.discover_requests = self.discover_requests.wrapping_add(1);
        self.screen = PauseScreen::Discover;
    }

    /// Closes Discover and returns to the scene.
    pub fn close_discovery(&mut self) {
        self.discover_open = false;
        if self.screen == PauseScreen::Discover {
            self.screen = PauseScreen::Main;
            self.paused = false;
        }
    }

    pub fn discovering(&self) -> bool {
        self.discover_open
    }

    /// Opens the menu on the catalog's sources screen: from the catalog
    /// panel's Sources key, or while the last session's catalog is being
    /// restored at startup.
    pub fn open_catalog_options_screen(&mut self) {
        self.discover_open = false;
        self.paused = true;
        self.screen = PauseScreen::CatalogOptions;
    }

    /// True while the catalog's sources screen is on screen; only reachable
    /// while paused.
    pub fn catalog_options_open(&self) -> bool {
        self.paused && self.screen == PauseScreen::CatalogOptions && !self.discover_open
    }

    /// True while the shared source form is on screen: Catalog sources, or
    /// Discover's Add pool drawer, which reuses that form.
    pub fn source_form_open(&self) -> bool {
        self.catalog_options_open() || self.discovering()
    }
}

impl Default for RenderResolutionSettings {
    fn default() -> Self {
        Self {
            scale: 1.0,
            pending_resolution: false,
        }
    }
}

impl RenderResolutionSettings {
    /// Snaps to 5% steps so slider drags land on readable values.
    fn set_scale(&mut self, scale: f32) {
        let scale = ((scale / RENDER_SCALE_STEP).round() * RENDER_SCALE_STEP)
            .clamp(MIN_RENDER_SCALE, MAX_RENDER_SCALE);
        if (self.scale - scale).abs() < 0.001 {
            return;
        }
        self.scale = scale;
        self.pending_resolution = true;
    }

    fn set_scale_from_slider(&mut self, normalized_x: f32) {
        let amount = normalized_x.clamp(0.0, 1.0);
        self.set_scale(MIN_RENDER_SCALE + amount * (MAX_RENDER_SCALE - MIN_RENDER_SCALE));
    }

    pub fn has_pending_resolution(&self) -> bool {
        self.pending_resolution
    }

    pub fn take_resolution_changed(&mut self) -> bool {
        let changed = self.pending_resolution;
        self.pending_resolution = false;
        changed
    }

    pub fn selected_scale(&self) -> f32 {
        self.scale.clamp(MIN_RENDER_SCALE, MAX_RENDER_SCALE)
    }

    pub fn target_size(&self, window_size: UVec2) -> UVec2 {
        let scale = self.selected_scale();
        UVec2::new(
            (window_size.x as f32 * scale).round().max(1.0) as u32,
            (window_size.y as f32 * scale).round().max(1.0) as u32,
        )
    }

    fn scale_label(&self) -> String {
        format!("{:.0}%", self.selected_scale() * 100.0)
    }

    fn slider_percent(&self) -> f32 {
        ((self.selected_scale() - MIN_RENDER_SCALE) / (MAX_RENDER_SCALE - MIN_RENDER_SCALE) * 100.0)
            .clamp(0.0, 100.0)
    }
}

impl Default for AudioSettings {
    fn default() -> Self {
        Self { volume: 1.0 }
    }
}

impl AudioSettings {
    /// Settings starting at a remembered `volume`.
    pub fn with_volume(volume: f32) -> Self {
        Self {
            volume: volume.clamp(0.0, 1.0),
        }
    }

    /// Snaps to 5% steps so slider drags land on readable values.
    fn set_volume_from_slider(&mut self, normalized_x: f32) {
        self.volume = ((normalized_x.clamp(0.0, 1.0) / AUDIO_VOLUME_STEP).round()
            * AUDIO_VOLUME_STEP)
            .clamp(0.0, 1.0);
    }

    pub fn volume(&self) -> f32 {
        self.volume
    }

    fn volume_label(&self) -> String {
        format!("{:.0}%", self.volume * 100.0)
    }

    fn slider_percent(&self) -> f32 {
        (self.volume * 100.0).clamp(0.0, 100.0)
    }
}

impl Default for StartMenuState {
    fn default() -> Self {
        Self {
            rootless: false,
            sources: Vec::new(),
            status: "Select sources, or use the current catalog.".to_owned(),
            loading: false,
            picking_folder: false,
            add_folder_requested: false,
            load_requested: false,
            stop_load_requested: false,
            use_current_requested: false,
            clear_requested: false,
            reset_layout_requested: false,
        }
    }
}

impl StartMenuState {
    /// Lists the local folder `root` unless it already is listed.
    pub fn add_root(&mut self, root: impl Into<String>) {
        let root = root.into();
        let entry = local_folder_entry(root);
        self.add_source(entry);
    }

    /// Lists `entry` last unless an entry of the same plugin and
    /// configuration already is; `false` if it was.
    pub fn add_source(&mut self, entry: SourceEntry) -> bool {
        if self
            .sources
            .iter()
            .any(|held| held.plugin_id == entry.plugin_id && held.config == entry.config)
        {
            return false;
        }
        self.sources.push(entry);
        true
    }

    /// Replaces the list.
    pub fn set_sources(&mut self, sources: Vec<SourceEntry>) {
        self.sources = sources;
    }

    pub fn remove_source(&mut self, index: usize) {
        if index < self.sources.len() {
            self.sources.remove(index);
            self.set_status("Source removed.");
        }
    }

    /// Moves the source at `index` one place earlier in the list, which is
    /// the order the host reads them in.
    pub fn move_source_up(&mut self, index: usize) {
        if index > 0 && index < self.sources.len() {
            self.sources.swap(index, index - 1);
        }
    }

    /// Whether the selected sources suffice to open a catalog.
    pub fn has_sources(&self) -> bool {
        self.rootless || !self.sources.is_empty()
    }

    pub fn set_status(&mut self, status: impl Into<String>) {
        self.status = status.into();
    }

    pub fn take_add_folder_request(&mut self) -> bool {
        let requested = self.add_folder_requested;
        self.add_folder_requested = false;
        requested
    }

    /// Queues a catalog load of the current roots, same as pressing
    /// "Load selected".
    pub fn request_load(&mut self) {
        self.load_requested = true;
    }

    pub fn take_load_request(&mut self) -> bool {
        let requested = self.load_requested;
        self.load_requested = false;
        requested
    }

    /// Whether "Stop loading" was pressed since the last call.
    pub fn take_stop_load_request(&mut self) -> bool {
        let requested = self.stop_load_requested;
        self.stop_load_requested = false;
        requested
    }

    pub fn take_use_current_request(&mut self) -> bool {
        let requested = self.use_current_requested;
        self.use_current_requested = false;
        requested
    }

    pub fn take_clear_request(&mut self) -> bool {
        let requested = self.clear_requested;
        self.clear_requested = false;
        requested
    }

    /// Whether "Reset layout" was pressed since this was last called.
    pub fn take_reset_layout_request(&mut self) -> bool {
        std::mem::take(&mut self.reset_layout_requested)
    }
}

impl PerformanceMetrics {
    pub fn sample(&mut self, frame_seconds: f32) {
        self.last_frame_ms = frame_seconds.max(0.0) * 1_000.0;
        self.fps = if frame_seconds > f32::EPSILON {
            1.0 / frame_seconds
        } else {
            0.0
        };
        self.frame_times_ms.push_back(self.last_frame_ms);
        while self.frame_times_ms.len() > self.max_samples {
            self.frame_times_ms.pop_front();
        }
    }

    fn time_bar_value(&self, index: usize, count: usize) -> f32 {
        if self.frame_times_ms.is_empty() || count == 0 {
            return 0.0;
        }
        let sample_index = index * self.frame_times_ms.len() / count;
        let sample = self
            .frame_times_ms
            .get(sample_index.min(self.frame_times_ms.len() - 1))
            .copied()
            .unwrap_or_default();
        let max_ms = self.max_frame_ms().max(16.0);
        (sample / max_ms).clamp(0.03, 1.0)
    }

    fn histogram_value(&self, index: usize, count: usize) -> f32 {
        if self.frame_times_ms.is_empty() || count == 0 {
            return 0.0;
        }
        let max_ms = self.max_frame_ms().max(16.0);
        let bucket_width = max_ms / count as f32;
        let low = index as f32 * bucket_width;
        let high = if index + 1 == count {
            f32::MAX
        } else {
            low + bucket_width
        };
        let bucket_count = self
            .frame_times_ms
            .iter()
            .filter(|value| **value >= low && **value < high)
            .count();
        let max_bucket = (self.frame_times_ms.len() / count.max(1)).max(1) as f32;
        (bucket_count as f32 / max_bucket).clamp(0.03, 1.0)
    }

    fn max_frame_ms(&self) -> f32 {
        self.frame_times_ms.iter().copied().fold(0.0, f32::max)
    }

    fn sample_count(&self) -> usize {
        self.frame_times_ms.len()
    }

    fn toggle_pill(&mut self) {
        self.metrics_pill_expanded = !self.metrics_pill_expanded;
    }
}

/// Speed is a fixed function of the base speed and cruise pressure only; it no
/// longer varies with the images around the camera.
pub fn navigation_status(settings: &NavigationSettings) -> NavigationStatus {
    NavigationStatus {
        cruise_pressure: settings.cruise_pressure,
        velocity_multiplier: 1.0,
        effective_speed: settings.base_speed * settings.cruise_multiplier(),
    }
}

pub fn spawn_viewer_ui(commands: &mut Commands) {
    let ui_camera = commands
        .spawn((
            Camera2d,
            IsDefaultUiCamera,
            Camera {
                order: 3,
                clear_color: ClearColorConfig::None,
                ..default()
            },
        ))
        .id();
    commands
        .spawn((
            Node {
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(Color::NONE),
            UiTargetCamera(ui_camera),
        ))
        .with_children(|parent| {
            parent
                .spawn((
                    Node {
                        // Resolves to `hud_safe_frame`: full height, width
                        // capped at `HUD_MAX_ASPECT` of it. Keep the two in step.
                        position_type: PositionType::Relative,
                        width: Val::Vh(100.0 * HUD_MAX_ASPECT),
                        height: Val::Percent(100.0),
                        max_width: Val::Percent(100.0),
                        ..default()
                    },
                    HudPanels,
                ))
                .with_children(|bounds| {
                    session_hud::spawn_session_hud(bounds);
                    // The right column aligns its pills to the right edge
                    // of the 16:9 frame so collapsed pills hug the frame
                    // instead of floating at a fixed column width.
                    bounds
                        .spawn((
                            Node {
                                position_type: PositionType::Absolute,
                                top: Val::Px(HUD_INSET),
                                right: Val::Px(HUD_INSET),
                                width: Val::Px(READOUT_WIDTH),
                                flex_direction: FlexDirection::Column,
                                align_items: AlignItems::FlexEnd,
                                row_gap: Val::Px(8.0),
                                // Height capped above the gizmo by
                                // `fit_hud_right_column`.
                                overflow: Overflow::scroll_y(),
                                ..default()
                            },
                            ScrollPosition::default(),
                            RelativeCursorPosition::default(),
                            HudRightColumn,
                        ))
                        .with_children(|menus| {
                            spawn_performance_pill(menus);
                            spawn_speed_pill(menus);
                            spawn_debug_pill(menus);
                            plugin_surfaces::spawn_plugin_right_column_host(menus);
                        });
                    hud_frame::spawn_panel_scroll_bar::<HudRightColumn>(
                        bounds, HUD_INSET, HUD_INSET,
                    );
                    bounds
                        .spawn(Node {
                            position_type: PositionType::Absolute,
                            top: Val::Px(HUD_INSET),
                            left: Val::Px(HUD_INSET),
                            flex_direction: FlexDirection::Column,
                            align_items: AlignItems::FlexStart,
                            row_gap: Val::Px(8.0),
                            ..default()
                        })
                        .with_children(|view| {
                            view.spawn(Node {
                                align_items: AlignItems::FlexStart,
                                column_gap: Val::Px(hud_frame::HUD_GAP),
                                ..default()
                            })
                            .with_children(|pills| {
                                spawn_control_panel_pill(pills);
                                spawn_edit_pill(pills);
                            });
                        });
                    spawn_dock_drawers(bounds, |drawers| {
                        spawn_billboards_pill(drawers);
                        drawers
                            .spawn(Node {
                                flex_direction: FlexDirection::ColumnReverse,
                                align_items: AlignItems::FlexStart,
                                row_gap: Val::Px(hud_frame::HUD_GAP),
                                ..default()
                            })
                            .with_children(|stack| {
                                spawn_folder_pill(stack);
                                spawn_search_pill(stack);
                            });
                    });
                    spawn_dock(bounds);
                    plugin_surfaces::spawn_plugin_hud_layer(bounds);
                });
            spawn_rename_prompt(parent);
            spawn_window_keyboard_hint(parent);
            score_hud::spawn_hud_messages(parent);
            spawn_pause_overlay_at(parent, Some(PAUSE_OVERLAY_Z_INDEX));
            spawn_start_overlay_at(parent, Some(START_OVERLAY_Z_INDEX));
            // Last, above the menus: the menus' combobox and the tooltip
            // chips every combobox and HoverTip shares.
            choice_control::spawn_menu_combobox(parent);
            choice_control::spawn_combo_tip(parent);
            hover_tip::spawn_hover_tip(parent);
            // Enforce the explicit modal GlobalZIndex hierarchy above
            // PluginHudLayer (0) and strictly below ContextMenu (100).
            parent.commands().queue(|world: &mut World| {
                let mut scrim_q =
                    world.query_filtered::<&mut GlobalZIndex, With<choice_control::ComboScrim>>();
                for mut z in scrim_q.iter_mut(world) {
                    *z = GlobalZIndex(MENU_COMBOBOX_Z_INDEX - 1);
                }
                let mut combo_q = world.query::<(&ViewerUiPanel, &mut GlobalZIndex)>();
                for (panel, mut z) in combo_q.iter_mut(world) {
                    if matches!(panel, ViewerUiPanel::MenuCombobox) {
                        *z = GlobalZIndex(MENU_COMBOBOX_Z_INDEX);
                    }
                }
                let mut tip_q =
                    world.query_filtered::<&mut GlobalZIndex, With<choice_control::ComboTip>>();
                for mut z in tip_q.iter_mut(world) {
                    *z = GlobalZIndex(MENU_COMBOBOX_Z_INDEX + 1);
                }
                let mut dock_menu_q = world.query::<(&DockCap, &mut GlobalZIndex)>();
                for (cap, mut z) in dock_menu_q.iter_mut(world) {
                    if matches!(cap, DockCap::Menu) {
                        *z = GlobalZIndex(DOCK_MENU_CAP_Z_INDEX);
                    }
                }
            });
        });
}

pub fn handle_navigation_buttons(
    mut navigation: ResMut<NavigationSettings>,
    mouse_buttons: Option<Res<ButtonInput<MouseButton>>>,
    active_slider: Option<Res<menu_style::ActiveMenuSlider>>,
    sliders: MenuSliderQuery,
    interaction_query: ButtonInteractionQuery,
) {
    for (button, fraction) in
        dragged_sliders(&sliders, mouse_buttons.as_deref(), active_slider.as_deref())
    {
        if matches!(button, ViewerUiButton::SetSpeedFromSlider) {
            navigation.set_speed_from_slider(fraction);
        }
    }
    for (interaction, button) in &interaction_query {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match button {
            ViewerUiButton::ToggleNavigationPill => navigation.toggle_speed_pill(),
            ViewerUiButton::FocusNearestImage => {
                navigation.request_navigation(NavigationRequest::FocusNearestImage)
            }
            ViewerUiButton::JumpNextVisibleCluster => {
                navigation.request_navigation(NavigationRequest::JumpNextVisibleCluster)
            }
            _ => {}
        }
    }
}

pub type SliderButtonQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Interaction,
        Option<&'static menu_style::MenuSlider>,
        &'static ViewerUiButton,
        Option<&'static RelativeCursorPosition>,
    ),
    With<Button>,
>;

/// The sliders built by [`menu_style`], by the button that names them.
pub type MenuSliderQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Interaction,
        &'static menu_style::MenuSlider,
        &'static ViewerUiButton,
        Option<&'static RelativeCursorPosition>,
    ),
    With<Button>,
>;

/// The slider being dragged, if any, and how far along its track the pointer
/// is, through the frame the button is released.
pub(crate) fn dragged_sliders<'a>(
    sliders: &'a MenuSliderQuery,
    mouse_buttons: Option<&'a ButtonInput<MouseButton>>,
    active_slider: Option<&'a menu_style::ActiveMenuSlider>,
) -> impl Iterator<Item = (ViewerUiButton, f32)> + 'a {
    sliders
        .iter()
        .filter_map(move |(entity, interaction, slider, button, cursor)| {
            let fraction = menu_style::slider_drag_fraction(
                entity,
                interaction,
                slider,
                cursor,
                mouse_buttons,
                active_slider,
                None,
            )?;
            Some((*button, fraction))
        })
}

pub fn handle_billboard_buttons(
    mut billboard_facing: ResMut<BillboardFacingSettings>,
    mut billboard_controls: ResMut<BillboardControls>,
    scores: Res<ScoreHudState>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    active_slider: Option<Res<menu_style::ActiveMenuSlider>>,
    slider_query: SliderButtonQuery,
    interaction_query: ButtonInteractionQuery,
) {
    // A slider follows the held cursor (and release-frame motion) rather than
    // discrete presses, so it is read before the press-driven buttons below.
    let default_slider = menu_style::MenuSlider::default();
    if mouse_buttons.pressed(MouseButton::Left) || mouse_buttons.just_released(MouseButton::Left) {
        for (entity, interaction, slider, button, cursor_position) in &slider_query {
            let Some(fraction) = menu_style::slider_drag_fraction(
                entity,
                interaction,
                slider.unwrap_or(&default_slider),
                cursor_position,
                Some(&mouse_buttons),
                active_slider.as_deref(),
                None,
            ) else {
                continue;
            };
            // Both percentage sliders snap to 5% increments.
            let stepped = || (fraction * 20.0).round() / 20.0;
            match button {
                ViewerUiButton::SetScoreStrengthFromSlider
                    if scores.has_scores
                        && billboard_controls.billboards_pill_expanded
                        && fraction.is_finite() =>
                {
                    let strength = stepped();
                    if billboard_controls.score_strength != strength {
                        billboard_controls.score_strength = strength;
                    }
                }
                ViewerUiButton::SetTextureSharpnessFromSlider if fraction.is_finite() => {
                    let sharpness = stepped();
                    if billboard_controls.texture_sharpness != sharpness {
                        billboard_controls.texture_sharpness = sharpness;
                    }
                }
                ViewerUiButton::SetTextureBudgetFromSlider => {
                    billboard_controls.set_texture_budget_from_slider(fraction);
                }
                ViewerUiButton::SetTileCacheBudgetFromSlider
                    if billboard_controls.tile_cache_enabled =>
                {
                    billboard_controls.set_tile_cache_budget_from_slider(fraction);
                }
                _ => {}
            }
        }
    }

    for (interaction, button) in &interaction_query {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match button {
            ViewerUiButton::ToggleBillboardsPill => billboard_controls.toggle_pill(),
            ViewerUiButton::SetBillboardAxis(axis) => billboard_facing.axis = *axis,
            ViewerUiButton::ToggleBillboardCoordinates => {
                billboard_controls.toggle_show_coordinates()
            }
            ViewerUiButton::ToggleBillboardGridSnap => billboard_controls.toggle_snap_to_grid(),
            ViewerUiButton::ToggleBillboardHoverGrowth => billboard_controls.toggle_grow_on_hover(),
            ViewerUiButton::ToggleTileDiskCache => billboard_controls.toggle_tile_cache(),
            _ => {}
        }
    }
}

pub fn handle_debug_buttons(
    mut debug_settings: ResMut<DebugSettings>,
    mut benchmark: ResMut<BenchmarkControls>,
    interaction_query: ButtonInteractionQuery,
) {
    for (interaction, button) in &interaction_query {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match button {
            ViewerUiButton::ToggleDebugPill => debug_settings.toggle_pill(),
            ViewerUiButton::ToggleDistanceIndicator => {
                debug_settings.show_distance_indicator = !debug_settings.show_distance_indicator;
            }
            // Both are inert mid-run: a restart would discard the samples
            // already collected, and changing the duration under a running
            // measurement would make the result unattributable.
            ViewerUiButton::StartBenchmark if benchmark.phase != BenchmarkPhase::Recording => {
                benchmark.request_start();
            }
            ViewerUiButton::CycleBenchmarkDuration
                if benchmark.phase != BenchmarkPhase::Recording =>
            {
                benchmark.cycle_duration();
            }
            _ => {}
        }
    }
}

pub fn handle_performance_buttons(
    mut performance: ResMut<PerformanceMetrics>,
    interaction_query: ButtonInteractionQuery,
) {
    for (interaction, button) in &interaction_query {
        if *interaction == Interaction::Pressed
            && matches!(button, ViewerUiButton::TogglePerformancePill)
        {
            performance.toggle_pill();
        }
    }
}

pub fn handle_pause_menu_buttons(
    mut pause_menu: ResMut<PauseMenuState>,
    mut controls: ResMut<ControlPanelState>,
    mut playback_settings: ResMut<PlaybackSettings>,
    mut view_settings: ResMut<ViewSettings>,
    mut download_settings: ResMut<DownloadSettings>,
    mut app_exit: MessageWriter<AppExit>,
    interaction_query: ButtonInteractionQuery,
) {
    for (interaction, button) in &interaction_query {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match button {
            ViewerUiButton::PauseResume => pause_menu.resume(),
            ViewerUiButton::PauseSettings => pause_menu.open_settings(),
            // Every screen's "Back" key steps back one level. The sources
            // screen has only its close key, `PauseResume`.
            ViewerUiButton::PauseBack => pause_menu.back(),
            ViewerUiButton::OpenCatalogSources => {
                pause_menu.open_catalog_options_screen();
                // An open dropdown floats above every menu, so it closes
                // rather than draw over the sources screen.
                controls.blur_text();
            }
            ViewerUiButton::PauseControls => pause_menu.screen = PauseScreen::Controls,
            ViewerUiButton::PauseAnimations => pause_menu.screen = PauseScreen::Animations,
            ViewerUiButton::PauseExperimental => pause_menu.screen = PauseScreen::Experimental,
            ViewerUiButton::PauseScenery => pause_menu.screen = PauseScreen::Scenery,
            ViewerUiButton::ToggleRememberPlaybackPosition => {
                playback_settings.remember_position = !playback_settings.remember_position;
            }
            ViewerUiButton::ToggleRememberCamera => {
                view_settings.remember_camera = !view_settings.remember_camera;
            }
            ViewerUiButton::SaveDownloadsToDownloadsFolder => {
                download_settings.destination = DownloadDestination::DownloadsFolder;
                download_settings.dialog_error = None;
            }
            ViewerUiButton::SaveDownloadsToCatalogCache => {
                download_settings.destination = DownloadDestination::CatalogCache;
                download_settings.dialog_error = None;
            }
            ViewerUiButton::ChooseDownloadFolder => {
                download_settings.choose_folder_requested = true;
                download_settings.dialog_error = None;
            }
            ViewerUiButton::SetDiscoverModeInWorld => {
                view_settings.discover_ui_mode = DiscoverUiMode::InWorld;
            }
            ViewerUiButton::SetDiscoverModeOverlay => {
                view_settings.discover_ui_mode = DiscoverUiMode::Overlay2d;
            }
            ViewerUiButton::PauseQuit => {
                app_exit.write(AppExit::Success);
            }
            _ => {}
        }
    }
}

/// Where the cursor sits across a node, from 0.0 at its left (top) edge to
/// 1.0 at its right (bottom) edge. Bevy's `RelativeCursorPosition` puts the
/// node's center at the origin, running from -0.5 to 0.5.
pub(crate) fn cursor_fraction(cursor: &RelativeCursorPosition) -> Option<Vec2> {
    cursor
        .normalized
        .map(|position| position + Vec2::splat(0.5))
}

/// Whether the in-world Discover billboard currently owns the UI layout.
pub(crate) fn discover_in_world_active(
    in_world: Option<&DiscoverInWorld>,
    pause_menu: &PauseMenuState,
) -> bool {
    in_world.is_some_and(|world| world.enabled) && pause_menu.discovering()
}

/// True when Discover is currently open as the 2D fullscreen modal overlay
/// (as opposed to closed or mounted in the 3D world).
pub fn discover_modal_open(
    pause_menu: &PauseMenuState,
    in_world: Option<&DiscoverInWorld>,
) -> bool {
    pause_menu.discovering() && !in_world.is_some_and(|world| world.enabled)
}

/// Opens Discover and immediately sets [`UiInputCapture::menu_open`] when
/// Discover is configured as the 2D fullscreen modal overlay, so world input
/// and active camera flights stand down on the opening frame itself.
pub fn open_discovery_with_capture(
    pause_menu: &mut PauseMenuState,
    in_world: Option<&DiscoverInWorld>,
    ui_capture: Option<&mut UiInputCapture>,
) {
    pause_menu.open_discovery();
    if discover_modal_open(pause_menu, in_world) {
        if let Some(capture) = ui_capture {
            capture.menu_open = true;
        }
    }
}

/// Logical width the Discover UI is laid out against: the offscreen texture's
/// width in world mode, the window's width otherwise.
pub(crate) fn interface_window_width(
    windows: &Query<&Window, With<PrimaryWindow>>,
    in_world: Option<&DiscoverInWorld>,
    pause_menu: &PauseMenuState,
) -> f32 {
    if discover_in_world_active(in_world, pause_menu) {
        if let Some(world) = in_world {
            return world.size.x.max(1) as f32;
        }
    }
    windows.single().ok().map_or(1440.0, Window::width)
}

/// Scale factor of the Discover UI target: the offscreen target's pixel density
/// while in world, or the window's scale factor otherwise.
pub(crate) fn interface_scale_factor(
    windows: &Query<&Window, With<PrimaryWindow>>,
    in_world: Option<&DiscoverInWorld>,
    pause_menu: &PauseMenuState,
) -> f32 {
    if discover_in_world_active(in_world, pause_menu) {
        return in_world
            .map(DiscoverInWorld::effective_scale_factor)
            .unwrap_or(1.0);
    }
    windows.single().ok().map_or(1.0, Window::scale_factor)
}

/// Pointer position in the UI that owns the current frame: the mapped cursor
/// from the gallery billboard UV while Discover is in the world, the window
/// cursor otherwise. In world mode a miss returns `None` so window-space
/// controls never respond to a pointer that is not over the billboard.
pub(crate) fn interface_cursor_position(
    windows: &Query<&Window, With<PrimaryWindow>>,
    in_world: Option<&DiscoverInWorld>,
    discover_pointer: Option<&DiscoverUiPointer>,
    pause_menu: &PauseMenuState,
) -> Option<Vec2> {
    if discover_in_world_active(in_world, pause_menu) {
        return discover_pointer.and_then(|pointer| pointer.cursor);
    }
    windows.single().ok().and_then(Window::cursor_position)
}

pub fn handle_resolution_buttons(
    mut render_resolution: ResMut<RenderResolutionSettings>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    active_slider: Option<Res<menu_style::ActiveMenuSlider>>,
    slider_query: SliderButtonQuery,
) {
    let default_slider = menu_style::MenuSlider::default();
    for (entity, interaction, slider, button, cursor_position) in &slider_query {
        if !matches!(button, ViewerUiButton::SetResolutionScaleFromSlider) {
            continue;
        }
        let Some(fraction) = menu_style::slider_drag_fraction(
            entity,
            interaction,
            slider.unwrap_or(&default_slider),
            cursor_position,
            Some(&mouse_buttons),
            active_slider.as_deref(),
            None,
        ) else {
            continue;
        };
        render_resolution.set_scale_from_slider(fraction);
    }
}

pub fn handle_font_settings_buttons(
    mut font_settings: ResMut<FontSettings>,
    hud_fonts: Res<hud_style::HudFonts>,
    theme: Res<hud_style::HudTheme>,
    mut combo: ResMut<MenuCombobox>,
    interaction_query: ButtonInteractionQuery,
) {
    for (interaction, button) in &interaction_query {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match *button {
            ViewerUiButton::SettingsFontOpen => {
                combo.toggle(
                    ComboOwner::SettingsFont,
                    hud_fonts.font_choices(&font_settings, &theme),
                );
            }
            ViewerUiButton::MenuComboOption(row) => {
                if combo.owner() != Some(ComboOwner::SettingsFont) {
                    continue;
                }
                let current = hud_fonts.font_choices(&font_settings, &theme);
                if !combo.still_offered(Some(&current)) {
                    combo.close();
                    continue;
                }
                if let Some((ComboOwner::SettingsFont, value)) = combo.pick(row) {
                    let next = FontSettings::from_option_value(&value);
                    if *font_settings != next {
                        *font_settings = next;
                    }
                }
            }
            _ => {}
        }
    }
}

pub fn update_font_settings_ui(
    font_settings: Res<FontSettings>,
    hud_fonts: Res<hud_style::HudFonts>,
    theme: Res<hud_style::HudTheme>,
    combo: Res<MenuCombobox>,
    mut text_query: UiTextQuery,
    mut keys: Query<(&ViewerUiButton, &mut hud_style::HudKey)>,
) {
    let label = hud_fonts.display_label(&font_settings, &theme);
    for (mut text, text_kind) in &mut text_query {
        if matches!(text_kind, ViewerUiText::SettingsFontValue) && **text != label {
            **text = label.clone();
        }
    }
    let open = combo.owner() == Some(ComboOwner::SettingsFont);
    for (button, mut key) in &mut keys {
        if matches!(button, ViewerUiButton::SettingsFontOpen) {
            let next = key.with_selected(open);
            key.set_if_neq(next);
        }
    }
}

pub fn handle_audio_buttons(
    mut audio_settings: ResMut<AudioSettings>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    active_slider: Option<Res<menu_style::ActiveMenuSlider>>,
    slider_query: SliderButtonQuery,
) {
    let default_slider = menu_style::MenuSlider::default();
    for (entity, interaction, slider, button, cursor_position) in &slider_query {
        if !matches!(button, ViewerUiButton::SetAudioVolumeFromSlider) {
            continue;
        }
        let Some(fraction) = menu_style::slider_drag_fraction(
            entity,
            interaction,
            slider.unwrap_or(&default_slider),
            cursor_position,
            Some(&mouse_buttons),
            active_slider.as_deref(),
            None,
        ) else {
            continue;
        };
        audio_settings.set_volume_from_slider(fraction);
    }
}

pub fn handle_start_menu_buttons(
    mut start_menu: ResMut<StartMenuState>,
    mut form: ResMut<SourcesForm>,
    mut text_entry: ResMut<TextEntry>,
    mut combo: ResMut<MenuCombobox>,
    interaction_query: ButtonInteractionQuery,
) {
    sources_panel::finish_source_edit(&mut form, &mut text_entry);
    if start_menu.picking_folder {
        return;
    }
    for (interaction, button) in &interaction_query {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match button {
            ViewerUiButton::StartAddFolder => start_menu.add_folder_requested = true,
            ViewerUiButton::StartClearFolders => start_menu.clear_requested = true,
            ViewerUiButton::StartLoadFolders => start_menu.load_requested = true,
            ViewerUiButton::StartStopLoad => {
                if start_menu.loading {
                    start_menu.stop_load_requested = true;
                }
            }
            ViewerUiButton::StartUseCurrentCatalog => start_menu.use_current_requested = true,
            ViewerUiButton::StartResetLayout => start_menu.reset_layout_requested = true,
            other => sources_panel::handle_source_press(
                other,
                &mut start_menu,
                &mut form,
                &mut text_entry,
                &mut combo,
            ),
        }
    }
}

pub fn update_navigation_text(
    navigation: Res<NavigationSettings>,
    added: Query<(), Added<ViewerUiText>>,
    mut initialized: Local<bool>,
    mut was_expanded: Local<bool>,
    mut text_query: UiTextQuery,
) {
    let expanded = navigation.speed_pill_expanded;
    let expanded_edge = expanded != *was_expanded;
    if *initialized && !navigation.is_changed() && !expanded_edge && added.is_empty() {
        return;
    }
    *initialized = true;
    *was_expanded = expanded;

    for (mut text, text_kind) in &mut text_query {
        match text_kind {
            ViewerUiText::SpeedSummary if expanded => {
                set_text_if_neq(&mut text, speed_text(navigation.base_speed));
            }
            _ => {}
        }
    }
}

#[derive(Component, Clone, Copy)]
pub enum BillboardStat {
    Axis,
    Entities,
    Loaded,
    MidTiles,
    BaseTiles,
    Pending,
    InFlight,
    Failed,
    Upload,
    Queued,
    Oriented,
    Skipped,
    Textured,
}

type AddedBillboardTextQuery<'w, 's> =
    Query<'w, 's, (), Or<(Added<ViewerUiText>, Added<BillboardStat>)>>;

#[allow(clippy::too_many_arguments)]
pub fn update_billboard_text(
    billboard_facing: Res<BillboardFacingSettings>,
    billboard_controls: Res<BillboardControls>,
    billboard_stats: Res<BillboardStats>,
    added: AddedBillboardTextQuery,
    mut initialized: Local<bool>,
    mut was_expanded: Local<bool>,
    mut text_query: UiTextQuery,
    mut stats_query: Query<(&BillboardStat, &mut Text), Without<ViewerUiText>>,
) {
    let expanded = billboard_controls.billboards_pill_expanded;
    if !expanded {
        *was_expanded = false;
        return;
    }
    let just_opened = !*was_expanded;
    let changed = billboard_facing.is_changed()
        || billboard_controls.is_changed()
        || billboard_stats.is_changed();
    if *initialized && !just_opened && !changed && added.is_empty() {
        return;
    }
    *initialized = true;
    *was_expanded = true;

    for (mut text, text_kind) in &mut text_query {
        match text_kind {
            ViewerUiText::BillboardsSummary => {
                let displayed = billboard_stats
                    .unique_covered
                    .max(billboard_stats.loaded)
                    .max(billboard_stats.mid_tiled)
                    .max(billboard_stats.base_tiled);
                set_text_if_neq(
                    &mut text,
                    format!(
                        "Billboards {:>5}/{:<5}",
                        displayed, billboard_stats.entity_count
                    ),
                );
            }
            ViewerUiText::BillboardScoreStrength => {
                set_text_if_neq(
                    &mut text,
                    format!("{:.0}%", billboard_controls.score_strength() * 100.0),
                );
            }
            ViewerUiText::BillboardTextureSharpnessSummary => {
                set_text_if_neq(
                    &mut text,
                    format!("{:.0}%", billboard_controls.texture_sharpness() * 100.0),
                );
            }
            ViewerUiText::BillboardTextureLimit => {
                set_text_if_neq(
                    &mut text,
                    format!("{} px", billboard_controls.max_texture_side),
                );
            }
            ViewerUiText::BillboardTextureBudgetSummary => {
                let used_gib =
                    billboard_stats.texture_bytes_used as f32 / (1024.0 * 1024.0 * 1024.0);
                let slider_bytes = billboard_controls.texture_budget_bytes();
                let slider_gib = billboard_controls.texture_budget_mib as f32 / 1024.0;
                let active_bytes = billboard_stats.texture_budget_bytes;
                let summary = if active_bytes > 0 && active_bytes < slider_bytes {
                    format!(
                        "{used_gib:.1}/{slider_gib:.1} GiB (cap {:.1})",
                        active_bytes as f32 / (1024.0 * 1024.0 * 1024.0),
                    )
                } else {
                    format!("{used_gib:.1}/{slider_gib:.1} GiB")
                };
                set_text_if_neq(&mut text, summary);
            }
            ViewerUiText::BillboardTileCacheSummary => {
                let summary = if !billboard_controls.tile_cache_enabled {
                    "Off (RAM)".to_owned()
                } else {
                    let used_mib = billboard_stats.tile_cache_used_bytes as f32 / (1024.0 * 1024.0);
                    let cap_mib = billboard_controls.tile_cache_budget_mib;
                    if billboard_stats.tile_cache_demoted {
                        format!("{used_mib:.0} of {cap_mib} MiB (RAM)")
                    } else {
                        format!("{used_mib:.1} of {cap_mib} MiB")
                    }
                };
                set_text_if_neq(&mut text, summary);
            }
            _ => {}
        }
    }
    let stats = &*billboard_stats;
    for (stat, mut text) in &mut stats_query {
        let value = match stat {
            BillboardStat::Axis => billboard_facing.axis.label().to_owned(),
            BillboardStat::Entities => stats.entity_count.to_string(),
            BillboardStat::Loaded => stats.loaded.to_string(),
            BillboardStat::MidTiles => stats.mid_tiled.to_string(),
            BillboardStat::BaseTiles => stats.base_tiled.to_string(),
            BillboardStat::Pending => stats.pending.to_string(),
            BillboardStat::InFlight => stats.in_flight.to_string(),
            BillboardStat::Failed => stats.failed.to_string(),
            BillboardStat::Upload => format!(
                "{} / {:.1} MiB",
                stats.uploaded_textures,
                stats.uploaded_bytes as f32 / (1024.0 * 1024.0)
            ),
            BillboardStat::Queued => stats.upload_queue.to_string(),
            BillboardStat::Oriented => {
                format!(
                    "{}/{}",
                    stats.orientation_updated, stats.orientation_checked
                )
            }
            BillboardStat::Skipped => stats.orientation_skipped.to_string(),
            BillboardStat::Textured => {
                format!("{}/{}", stats.visible_textured, stats.visible_billboards)
            }
        };
        set_text_if_neq(&mut text, value);
    }
}

pub fn update_debug_text(
    benchmark: Res<BenchmarkControls>,
    debug_settings: Option<Res<DebugSettings>>,
    added: Query<(), Added<ViewerUiText>>,
    mut initialized: Local<bool>,
    mut was_expanded: Local<bool>,
    mut text_query: UiTextQuery,
) {
    let expanded = debug_settings
        .as_deref()
        .is_none_or(|settings| settings.debug_pill_expanded);
    let expanded_edge = expanded != *was_expanded;
    if *initialized && !benchmark.is_changed() && !expanded_edge && added.is_empty() {
        return;
    }
    *initialized = true;
    *was_expanded = expanded;

    for (mut text, text_kind) in &mut text_query {
        match text_kind {
            ViewerUiText::DebugSummary => {
                let summary = match benchmark.phase {
                    BenchmarkPhase::Recording => {
                        format!("Bench {:>3.0}%", benchmark.progress * 100.0)
                    }
                    _ => String::new(),
                };
                set_text_if_neq(&mut text, summary);
            }
            ViewerUiText::BenchmarkStatus if expanded => {
                set_text_if_neq(&mut text, benchmark.status_line());
            }
            ViewerUiText::BenchmarkDetails if expanded => {
                set_text_if_neq(&mut text, benchmark.detail_lines());
            }
            _ => {}
        }
    }
}

pub fn update_performance_text(
    performance: Res<PerformanceMetrics>,
    added: Query<(), Added<ViewerUiText>>,
    mut was_expanded: Local<bool>,
    mut text_query: UiTextQuery,
) {
    if !performance.metrics_pill_expanded {
        *was_expanded = false;
        return;
    }
    let just_opened = !*was_expanded;
    if !just_opened && !performance.is_changed() && added.is_empty() {
        return;
    }
    *was_expanded = true;

    for (mut text, text_kind) in &mut text_query {
        match text_kind {
            ViewerUiText::PerformanceSummary => {
                set_text_if_neq(&mut text, format!("Perf {:>5.0} fps", performance.fps));
            }
            ViewerUiText::PerformanceDetails => {
                set_text_if_neq(
                    &mut text,
                    format!(
                        "{:.1} fps   {:.2} ms   {} samples",
                        performance.fps,
                        performance.last_frame_ms,
                        performance.sample_count()
                    ),
                );
            }
            _ => {}
        }
    }
}

pub fn update_resolution_text(
    render_resolution: Res<RenderResolutionSettings>,
    pause_menu: Option<Res<PauseMenuState>>,
    added: Query<(), Added<ViewerUiText>>,
    mut initialized: Local<bool>,
    mut was_open: Local<bool>,
    mut text_query: UiTextQuery,
) {
    let open = pause_menu
        .as_deref()
        .is_none_or(|menu| menu.paused && menu.screen == PauseScreen::Settings);
    if !open {
        *was_open = false;
        return;
    }
    let just_opened = !*was_open;
    if *initialized && !just_opened && !render_resolution.is_changed() && added.is_empty() {
        return;
    }
    *initialized = true;
    *was_open = true;

    for (mut text, text_kind) in &mut text_query {
        if let ViewerUiText::ResolutionSummary = text_kind {
            set_text_if_neq(
                &mut text,
                format!("Render scale {:>4}", render_resolution.scale_label()),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn update_audio_text(
    audio_settings: Res<AudioSettings>,
    playback_settings: Res<PlaybackSettings>,
    view_settings: Res<ViewSettings>,
    download_settings: Res<DownloadSettings>,
    pause_menu: Option<Res<PauseMenuState>>,
    added: Query<(), Added<ViewerUiText>>,
    mut initialized: Local<bool>,
    mut was_open: Local<bool>,
    mut text_query: UiTextQuery,
) {
    let open = pause_menu
        .as_deref()
        .is_none_or(|menu| menu.paused && menu.screen == PauseScreen::Settings);
    if !open {
        *was_open = false;
        return;
    }
    let just_opened = !*was_open;
    let changed = audio_settings.is_changed()
        || playback_settings.is_changed()
        || view_settings.is_changed()
        || download_settings.is_changed();
    if *initialized && !just_opened && !changed && added.is_empty() {
        return;
    }
    *initialized = true;
    *was_open = true;

    for (mut text, text_kind) in &mut text_query {
        match text_kind {
            ViewerUiText::DownloadDestinationSummary => {
                set_text_if_neq(&mut text, download_settings.summary());
            }
            ViewerUiText::DiscoverUiModeSummary => {
                set_text_if_neq(&mut text, view_settings.discover_ui_mode.summary());
            }
            ViewerUiText::AudioVolumeSummary => {
                set_text_if_neq(
                    &mut text,
                    format!("Volume {:>4}", audio_settings.volume_label()),
                );
            }
            ViewerUiText::RememberPlaybackPositionMark => {
                set_text_if_neq(
                    &mut text,
                    if playback_settings.remember_position {
                        "X"
                    } else {
                        ""
                    },
                );
            }
            ViewerUiText::RememberCameraMark => {
                set_text_if_neq(
                    &mut text,
                    if view_settings.remember_camera {
                        "X"
                    } else {
                        ""
                    },
                );
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn update_start_text(
    start_menu: Res<StartMenuState>,
    form: Res<SourcesForm>,
    text_entry: Res<TextEntry>,
    pause_menu: Option<Res<PauseMenuState>>,
    added: Query<(), Added<ViewerUiText>>,
    mut initialized: Local<bool>,
    mut was_open: Local<bool>,
    mut text_query: Query<(&mut Text, Option<&mut menu_style::MenuText>, &ViewerUiText)>,
) {
    let open = pause_menu
        .as_deref()
        .is_none_or(PauseMenuState::source_form_open);
    if !open {
        *was_open = false;
        return;
    }
    let just_opened = !*was_open;
    let changed = start_menu.is_changed() || form.is_changed() || text_entry.is_changed();
    if *initialized && !just_opened && !changed && added.is_empty() {
        return;
    }
    *initialized = true;
    *was_open = true;

    for (mut text, mut style, text_kind) in &mut text_query {
        if let Some(form_text) =
            sources_panel::source_form_text(*text_kind, &start_menu, &form, &text_entry)
        {
            set_text_if_neq(&mut text, form_text);
            if let (ViewerUiText::SourceFieldValue(index), Some(menu_text)) =
                (*text_kind, style.as_deref_mut())
            {
                let want_ink = Some(
                    if sources_panel::source_field_is_placeholder(index, &form, &text_entry) {
                        menu_style::MenuInk::MUTED
                    } else {
                        menu_style::MenuInk::PRIMARY
                    },
                );
                if menu_text.ink != want_ink {
                    menu_text.ink = want_ink;
                }
            }
            continue;
        }
        if let ViewerUiText::StartStatus = text_kind {
            set_text_if_neq(&mut text, &start_menu.status);
        }
    }
}

pub fn update_navigation_panels(
    navigation: Res<NavigationSettings>,
    added: Query<(), Added<ViewerUiPanel>>,
    mut initialized: Local<bool>,
    mut panel_query: UiPanelQuery,
) {
    if *initialized && !navigation.is_changed() && added.is_empty() {
        return;
    }
    *initialized = true;

    for (mut node, panel) in &mut panel_query {
        match panel {
            ViewerUiPanel::NavigationPill => {
                let width = if navigation.speed_pill_expanded {
                    Val::Px(300.0)
                } else {
                    Val::Px(164.0)
                };
                set_field(&mut node, |node| &mut node.width, width);
            }
            ViewerUiPanel::NavigationExpanded => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(navigation.speed_pill_expanded),
                );
            }
            ViewerUiPanel::SpeedFill => {
                set_field(
                    &mut node,
                    |node| &mut node.width,
                    Val::Percent(navigation.speed_slider_percent()),
                );
            }
            _ => {}
        }
    }
}

pub fn update_billboard_panels(
    billboard_controls: Res<BillboardControls>,
    scores: Res<ScoreHudState>,
    added: Query<(), Added<ViewerUiPanel>>,
    mut initialized: Local<bool>,
    mut panel_query: UiPanelQuery,
    mut meters: Query<(&ViewerUiPanel, &mut hud_style::DotMatrix)>,
) {
    if *initialized && !billboard_controls.is_changed() && !scores.is_changed() && added.is_empty()
    {
        return;
    }
    *initialized = true;

    for (mut node, panel) in &mut panel_query {
        match panel {
            ViewerUiPanel::BillboardsPill => {
                let width = if billboard_controls.billboards_pill_expanded {
                    Val::Px(420.0)
                } else {
                    Val::Px(190.0)
                };
                set_field(&mut node, |node| &mut node.width, width);
            }
            ViewerUiPanel::BillboardsExpanded => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(billboard_controls.billboards_pill_expanded),
                );
            }
            ViewerUiPanel::BillboardScoreStrength => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(scores.has_scores),
                );
            }
            ViewerUiPanel::BillboardTextureLimit => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(billboard_controls.max_texture_side > 0),
                );
            }
            ViewerUiPanel::BillboardScoreStrengthFill => {
                set_field(
                    &mut node,
                    |node| &mut node.width,
                    Val::Percent(billboard_controls.score_strength() * 100.0),
                );
            }
            ViewerUiPanel::BillboardTextureSharpnessFill => {
                set_field(
                    &mut node,
                    |node| &mut node.width,
                    Val::Percent(billboard_controls.texture_sharpness() * 100.0),
                );
            }
            _ => {}
        }
    }
    for (panel, mut meter) in &mut meters {
        match panel {
            ViewerUiPanel::BillboardTextureBudgetFill => {
                hud_style::set_slider_fraction(
                    &mut meter,
                    billboard_controls.texture_budget_slider_percent() * 0.01,
                );
            }
            ViewerUiPanel::BillboardTileCacheFill => {
                let fraction = if billboard_controls.tile_cache_enabled {
                    billboard_controls.tile_cache_slider_percent() * 0.01
                } else {
                    0.0
                };
                hud_style::set_slider_fraction(&mut meter, fraction);
            }
            _ => {}
        }
    }
}

pub fn update_debug_panels(
    debug_settings: Res<DebugSettings>,
    added: Query<(), Added<ViewerUiPanel>>,
    mut initialized: Local<bool>,
    mut panel_query: UiPanelQuery,
) {
    if *initialized && !debug_settings.is_changed() && added.is_empty() {
        return;
    }
    *initialized = true;

    for (mut node, panel) in &mut panel_query {
        match panel {
            ViewerUiPanel::DebugPill => {
                let width = if debug_settings.debug_pill_expanded {
                    Val::Px(300.0)
                } else {
                    Val::Px(164.0)
                };
                set_field(&mut node, |node| &mut node.width, width);
            }
            ViewerUiPanel::DebugExpanded => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(debug_settings.debug_pill_expanded),
                );
            }
            _ => {}
        }
    }
}

pub fn update_performance_panels(
    performance: Res<PerformanceMetrics>,
    added: Query<(), Added<ViewerUiPanel>>,
    mut last_expanded: Local<Option<bool>>,
    mut panel_query: UiPanelQuery,
) {
    let expanded = performance.metrics_pill_expanded;
    if *last_expanded == Some(expanded) && added.is_empty() {
        return;
    }
    *last_expanded = Some(expanded);

    for (mut node, panel) in &mut panel_query {
        if matches!(panel, ViewerUiPanel::PerformanceExpanded) {
            set_field(&mut node, |node| &mut node.display, display_if(expanded));
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn update_pause_panels(
    pause_menu: Res<PauseMenuState>,
    in_world: Option<Res<DiscoverInWorld>>,
    render_resolution: Res<RenderResolutionSettings>,
    audio_settings: Res<AudioSettings>,
    added: Query<(), Added<ViewerUiPanel>>,
    mut initialized: Local<bool>,
    mut was_settings_open: Local<bool>,
    mut panel_query: UiPanelQuery,
) {
    let settings_open = pause_menu.paused && pause_menu.screen == PauseScreen::Settings;
    let settings_just_opened = settings_open && !*was_settings_open;
    let in_world_enabled = in_world.as_deref().is_some_and(|world| world.enabled);
    let changed = pause_menu.is_changed()
        || in_world.as_ref().is_some_and(|world| world.is_changed())
        || (settings_open && (render_resolution.is_changed() || audio_settings.is_changed()));
    if *initialized && !changed && !settings_just_opened && added.is_empty() {
        *was_settings_open = settings_open;
        return;
    }
    *initialized = true;
    *was_settings_open = settings_open;

    for (mut node, panel) in &mut panel_query {
        match panel {
            ViewerUiPanel::PauseOverlay => {
                // Discover without a pause renders over the centered overlay
                // when no in-world billboard is active; in live billboard mode
                // the overlay stays hidden and the Discover panel lives on the
                // world billboard instead.
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(
                        pause_menu.paused || (pause_menu.discovering() && !in_world_enabled),
                    ),
                );
            }
            ViewerUiPanel::PauseMain => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(pause_menu.paused && pause_menu.screen == PauseScreen::Main),
                );
            }
            ViewerUiPanel::Discover => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(pause_menu.discovering()),
                );
            }
            ViewerUiPanel::PauseSettings => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(settings_open),
                );
            }
            ViewerUiPanel::PauseControls => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(pause_menu.paused && pause_menu.screen == PauseScreen::Controls),
                );
            }
            ViewerUiPanel::PauseAnimations => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(pause_menu.paused && pause_menu.screen == PauseScreen::Animations),
                );
            }
            ViewerUiPanel::PauseExperimental => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(pause_menu.paused && pause_menu.screen == PauseScreen::Experimental),
                );
            }
            ViewerUiPanel::PauseScenery => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(pause_menu.paused && pause_menu.screen == PauseScreen::Scenery),
                );
            }
            ViewerUiPanel::ResolutionScaleFill if settings_open => {
                set_field(
                    &mut node,
                    |node| &mut node.width,
                    Val::Percent(render_resolution.slider_percent()),
                );
            }
            ViewerUiPanel::AudioVolumeFill if settings_open => {
                set_field(
                    &mut node,
                    |node| &mut node.width,
                    Val::Percent(audio_settings.slider_percent()),
                );
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn update_start_panels(
    pause_menu: Res<PauseMenuState>,
    start_menu: Res<StartMenuState>,
    form: Res<SourcesForm>,
    added: Query<(), Added<ViewerUiPanel>>,
    mut initialized: Local<bool>,
    mut was_open: Local<bool>,
    mut panel_query: UiPanelQuery,
) {
    let open = pause_menu.source_form_open();
    if !open {
        let needs_hide = !*initialized || *was_open || !added.is_empty();
        *initialized = true;
        *was_open = false;
        if !needs_hide {
            return;
        }
        for (mut node, panel) in &mut panel_query {
            if matches!(panel, ViewerUiPanel::StartOverlay) {
                set_field(&mut node, |node| &mut node.display, Display::None);
            }
        }
        return;
    }
    let just_opened = !*was_open;
    let changed = pause_menu.is_changed() || start_menu.is_changed() || form.is_changed();
    if *initialized && !just_opened && !changed && added.is_empty() {
        return;
    }
    *initialized = true;
    *was_open = true;

    for (mut node, panel) in &mut panel_query {
        match panel {
            ViewerUiPanel::StartOverlay => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(pause_menu.catalog_options_open() && !pause_menu.discovering()),
                );
            }
            other => {
                if let Some(display) =
                    sources_panel::source_form_panel_display(*other, &start_menu, &form)
                {
                    set_field(&mut node, |node| &mut node.display, display);
                }
            }
        }
    }
}

pub fn update_navigation_button_colors(
    _navigation: Res<NavigationSettings>,
    changed_interactions: Query<(), (With<ViewerUiButton>, Changed<Interaction>)>,
    added: Query<(), Added<ViewerUiButton>>,
    mut initialized: Local<bool>,
    mut button_query: UiButtonColorQuery,
) {
    if *initialized && changed_interactions.is_empty() && added.is_empty() {
        return;
    }
    *initialized = true;

    for (button, interaction, color) in &mut button_query {
        let active = match button {
            ViewerUiButton::FocusNearestImage | ViewerUiButton::JumpNextVisibleCluster => false,
            _ => continue,
        };
        set_button_color(color, active, interaction);
    }
}

type AddedBillboardButtonsQuery<'w, 's> = Query<
    'w,
    's,
    (),
    Or<(
        Added<ViewerUiButton>,
        Added<ViewerUiText>,
        Added<BillboardAxisSegments>,
    )>,
>;

#[allow(clippy::too_many_arguments)]
pub fn update_billboard_button_colors(
    billboard_facing: Res<BillboardFacingSettings>,
    billboard_controls: Res<BillboardControls>,
    added: AddedBillboardButtonsQuery,
    mut initialized: Local<bool>,
    mut toggles: Query<(&ViewerUiText, &mut hud_style::HudToggle)>,
    mut axes: Query<&mut hud_style::HudSegmented, With<BillboardAxisSegments>>,
) {
    if *initialized
        && !billboard_facing.is_changed()
        && !billboard_controls.is_changed()
        && added.is_empty()
    {
        return;
    }
    *initialized = true;

    for (mark, toggle) in &mut toggles {
        let on = match mark {
            ViewerUiText::BillboardCoordinatesMark => billboard_controls.show_coordinates,
            ViewerUiText::BillboardGridSnapMark => billboard_controls.snap_to_grid,
            ViewerUiText::BillboardHoverGrowthMark => billboard_controls.grow_on_hover,
            ViewerUiText::BillboardTileCacheMark => billboard_controls.tile_cache_enabled,
            _ => continue,
        };
        toggle.map_unchanged(|toggle| &mut toggle.on).set_if_neq(on);
    }
    for group in &mut axes {
        let selected = BILLBOARD_AXES
            .iter()
            .position(|&axis| axis == billboard_facing.axis);
        if let Some(selected) = selected {
            group
                .map_unchanged(|group| &mut group.selected)
                .set_if_neq(selected);
        }
    }
}

type AddedDebugButtonsQuery<'w, 's> =
    Query<'w, 's, (), Or<(Added<ViewerUiButton>, Added<ViewerUiText>)>>;

#[allow(clippy::too_many_arguments)]
pub fn update_debug_button_colors(
    debug_settings: Res<DebugSettings>,
    benchmark: Res<BenchmarkControls>,
    added: AddedDebugButtonsQuery,
    mut initialized: Local<bool>,
    mut keys: Query<(&ViewerUiButton, &mut HudKey)>,
    mut toggles: Query<(&ViewerUiText, &mut HudToggle)>,
) {
    if *initialized && !debug_settings.is_changed() && !benchmark.is_changed() && added.is_empty() {
        return;
    }
    *initialized = true;

    for (mark, toggle) in &mut toggles {
        if matches!(mark, ViewerUiText::DistanceIndicatorMark) {
            toggle
                .map_unchanged(|toggle| &mut toggle.on)
                .set_if_neq(debug_settings.show_distance_indicator);
        }
    }
    let recording = benchmark.phase == BenchmarkPhase::Recording;
    for (button, key) in &mut keys {
        match button {
            ViewerUiButton::StartBenchmark => {
                key.map_unchanged(|key| &mut key.selected)
                    .set_if_neq(recording);
            }
            ViewerUiButton::CycleBenchmarkDuration => {
                key.map_unchanged(|key| &mut key.disabled)
                    .set_if_neq(recording);
            }
            _ => {}
        }
    }
}

pub fn update_performance_button_colors(
    changed_interactions: Query<(), (With<ViewerUiButton>, Changed<Interaction>)>,
    added: Query<(), Added<ViewerUiButton>>,
    mut initialized: Local<bool>,
    mut button_query: UiButtonColorQuery,
) {
    if *initialized && changed_interactions.is_empty() && added.is_empty() {
        return;
    }
    *initialized = true;

    for (button, interaction, color) in &mut button_query {
        if matches!(button, ViewerUiButton::TogglePerformancePill) {
            set_header_color(color, interaction);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn update_pause_button_colors(
    pause_menu: Res<PauseMenuState>,
    playback_settings: Res<PlaybackSettings>,
    view_settings: Res<ViewSettings>,
    download_settings: Res<DownloadSettings>,
    changed_interactions: Query<(), (With<ViewerUiButton>, Changed<Interaction>)>,
    added: Query<(), Added<ViewerUiButton>>,
    mut initialized: Local<bool>,
    mut button_query: UiButtonColorQuery,
) {
    let changed = pause_menu.is_changed()
        || playback_settings.is_changed()
        || view_settings.is_changed()
        || download_settings.is_changed();
    if *initialized && !changed && changed_interactions.is_empty() && added.is_empty() {
        return;
    }
    *initialized = true;

    for (button, interaction, color) in &mut button_query {
        let active = match button {
            ViewerUiButton::PauseSettings => pause_menu.screen == PauseScreen::Settings,
            ViewerUiButton::SaveDownloadsToDownloadsFolder => {
                download_settings.destination == DownloadDestination::DownloadsFolder
            }
            ViewerUiButton::SaveDownloadsToCatalogCache => {
                download_settings.destination == DownloadDestination::CatalogCache
            }
            ViewerUiButton::ChooseDownloadFolder => {
                matches!(
                    download_settings.destination,
                    DownloadDestination::Folder(_)
                )
            }
            ViewerUiButton::SetDiscoverModeInWorld => {
                view_settings.discover_ui_mode == DiscoverUiMode::InWorld
            }
            ViewerUiButton::SetDiscoverModeOverlay => {
                view_settings.discover_ui_mode == DiscoverUiMode::Overlay2d
            }
            ViewerUiButton::ToggleRememberPlaybackPosition => playback_settings.remember_position,
            ViewerUiButton::ToggleRememberCamera => view_settings.remember_camera,
            ViewerUiButton::PauseResume
            | ViewerUiButton::PauseBack
            | ViewerUiButton::OpenCatalogSources
            | ViewerUiButton::PauseControls
            | ViewerUiButton::PauseAnimations
            | ViewerUiButton::PauseExperimental
            | ViewerUiButton::PauseScenery
            | ViewerUiButton::PauseQuit => false,
            _ => continue,
        };
        set_button_color(color, active, interaction);
    }
}

/// Colors the settings sliders' tracks. The texture budget slider is a
/// dot-matrix display that draws its own glass, so it is left alone.
pub fn update_resolution_button_colors(
    changed_interactions: Query<(), (With<ViewerUiButton>, Changed<Interaction>)>,
    added: Query<(), Added<ViewerUiButton>>,
    mut initialized: Local<bool>,
    mut button_query: UiButtonColorQuery,
) {
    if *initialized && changed_interactions.is_empty() && added.is_empty() {
        return;
    }
    *initialized = true;

    for (button, interaction, color) in &mut button_query {
        if matches!(
            button,
            ViewerUiButton::SetResolutionScaleFromSlider | ViewerUiButton::SetAudioVolumeFromSlider
        ) {
            set_button_color(color, false, interaction);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn update_start_button_colors(
    start_menu: Res<StartMenuState>,
    form: Res<SourcesForm>,
    changed_interactions: Query<(), (With<ViewerUiButton>, Changed<Interaction>)>,
    added: Query<(), Added<ViewerUiButton>>,
    mut initialized: Local<bool>,
    mut button_query: UiButtonColorQuery,
) {
    if *initialized
        && !start_menu.is_changed()
        && !form.is_changed()
        && changed_interactions.is_empty()
        && added.is_empty()
    {
        return;
    }
    *initialized = true;

    for (button, interaction, color) in &mut button_query {
        match button {
            ViewerUiButton::StartAddFolder
            | ViewerUiButton::StartClearFolders
            | ViewerUiButton::StartLoadFolders
            | ViewerUiButton::StartUseCurrentCatalog
            | ViewerUiButton::StartResetLayout => {
                if start_menu.picking_folder {
                    set_disabled_button_color(color);
                } else {
                    set_button_color(color, false, interaction);
                }
            }
            ViewerUiButton::StartStopLoad => {
                if start_menu.loading && !start_menu.picking_folder {
                    set_button_color(color, false, interaction);
                } else {
                    set_disabled_button_color(color);
                }
            }
            other => {
                if let Some(state) = sources_panel::source_key_state(other, &start_menu, &form) {
                    if state.enabled && !start_menu.picking_folder {
                        set_button_color(color, state.active, interaction);
                    } else {
                        set_disabled_switch(color, state.active);
                    }
                }
            }
        }
    }
}

pub fn update_perf_graph_bars(
    performance: Res<PerformanceMetrics>,
    added: Query<(), Added<PerfGraph>>,
    mut was_expanded: Local<bool>,
    mut graphs: Query<(&PerfGraph, &mut hud_style::DotMatrix)>,
) {
    use hud_style::{ColumnLevel, MatrixFill};

    if !performance.metrics_pill_expanded {
        *was_expanded = false;
        return;
    }
    let just_opened = !*was_expanded;
    if !just_opened && !performance.is_changed() && added.is_empty() {
        return;
    }
    *was_expanded = true;

    for (graph, mut matrix) in &mut graphs {
        let MatrixFill::Levels(levels) = &mut matrix.bypass_change_detection().fill else {
            continue;
        };
        let count = levels.len();
        let mut changed = false;
        for (index, column) in levels.iter_mut().enumerate() {
            let level = match graph {
                PerfGraph::Time => performance.time_bar_value(index, count),
                PerfGraph::Histogram => performance.histogram_value(index, count),
            };
            let next = ColumnLevel { level, tone: 0 };
            if *column != next {
                *column = next;
                changed = true;
            }
        }
        if changed {
            matrix.set_changed();
        }
    }
}

pub fn collect_performance_metrics(time: Res<Time>, mut performance: ResMut<PerformanceMetrics>) {
    performance.sample(time.delta_secs());
}

/// The set speed in two digits, or whole units once it has more. The
/// readout above the panel shows what cruise and shift make of it.
fn speed_text(base_speed: f32) -> String {
    // Rounding can add a digit, so count them on the rounded speed.
    let rounded = format!("{base_speed:.1e}");
    let exponent: i32 = rounded
        .split_once('e')
        .and_then(|(_, exponent)| exponent.parse().ok())
        .unwrap_or(0);
    let decimals = usize::try_from(1 - exponent).unwrap_or(0);
    format!("{base_speed:.decimals$} u/s")
}

fn estimate_spatial_cell_size(positions: &[Vec3]) -> f32 {
    if positions.len() < 2 {
        return 1.0;
    }
    let sample_count = positions.len().min(96);
    let mut nearest_sum = 0.0;
    let mut measured = 0;
    for index in 0..sample_count {
        let position = positions[index];
        if let Some(distance) = positions
            .iter()
            .enumerate()
            .filter_map(|(other_index, other)| {
                (index != other_index).then_some(position.distance(*other))
            })
            .filter(|distance| *distance > f32::EPSILON)
            .min_by(|left, right| left.total_cmp(right))
        {
            nearest_sum += distance;
            measured += 1;
        }
    }
    if measured == 0 {
        1.0
    } else {
        (nearest_sum / measured as f32).max(1.0)
    }
}

fn cluster_centers(positions: &[Vec3]) -> Vec<Vec3> {
    if positions.is_empty() {
        return Vec::new();
    }
    let cell_size = estimate_spatial_cell_size(positions) * CLUSTER_GRID_FACTOR;
    let mut cells: HashMap<IVec3, (Vec3, usize)> = HashMap::new();
    for position in positions {
        let key = SpatialGrid::cell_key(*position, cell_size);
        let entry = cells.entry(key).or_insert((Vec3::ZERO, 0));
        entry.0 += *position;
        entry.1 += 1;
    }
    cells
        .into_values()
        .filter_map(|(sum, count)| (count > 0).then_some(sum / count as f32))
        .collect()
}

pub(crate) fn truncate_ui_label(label: &str, max_chars: usize) -> String {
    let mut chars = label.chars();
    let truncated = chars.by_ref().take(max_chars).collect::<String>();
    if chars.next().is_some() {
        format!("{truncated}...")
    } else {
        truncated
    }
}

/// Truncates from the middle so both the leading identifier and trailing file
/// extension stay visible (`01a32b3f...5b3ca.png`).
pub(crate) fn truncate_middle_label(label: &str, max_chars: usize) -> String {
    let chars: Vec<char> = label.chars().collect();
    if chars.len() <= max_chars {
        return label.to_owned();
    }
    if max_chars <= 3 {
        return chars.into_iter().take(max_chars).collect();
    }
    let budget = max_chars - 3;
    let head = budget / 2;
    let tail = budget - head;
    let prefix: String = chars[..head].iter().collect();
    let suffix: String = chars[chars.len() - tail..].iter().collect();
    format!("{prefix}...{suffix}")
}

/// Truncates from the front so the most specific trailing path components
/// stay visible (`...\parent\folder`).
fn truncate_path_label(path: &str, max_chars: usize) -> String {
    let count = path.chars().count();
    if count <= max_chars {
        return path.to_owned();
    }
    let tail: String = path
        .chars()
        .skip(count.saturating_sub(max_chars.saturating_sub(3)))
        .collect();
    format!("...{tail}")
}

pub(crate) fn compact_usize(value: usize) -> String {
    compact_u128(value as u128)
}

fn compact_u128(value: u128) -> String {
    if value >= 1_000_000_000 {
        format!("{:.1}B", value as f64 / 1_000_000_000.0)
    } else if value >= 1_000_000 {
        format!("{:.1}M", value as f64 / 1_000_000.0)
    } else if value >= 1_000 {
        format!("{:.1}K", value as f64 / 1_000.0)
    } else {
        value.to_string()
    }
}

#[cfg(test)]
fn spawn_pause_overlay(parent: &mut ChildSpawnerCommands) {
    spawn_pause_overlay_at(parent, None);
}

fn spawn_pause_overlay_at(parent: &mut ChildSpawnerCommands, global_z: Option<i32>) {
    let mut overlay_cmd = parent.spawn((
        Node {
            display: Display::None,
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            right: Val::Px(0.0),
            top: Val::Px(0.0),
            bottom: Val::Px(0.0),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            padding: MENU_AREA_PADDING,
            ..default()
        },
        MenuScrim,
        ViewerUiPanel::PauseOverlay,
        // The full-screen scrim owns the pointer while the menu is open
        // so no click leaks into the 3D scene behind it.
        Interaction::default(),
        FocusPolicy::Block,
    ));
    if let Some(z) = global_z {
        overlay_cmd.insert(GlobalZIndex(z));
    }
    overlay_cmd.with_children(|overlay| {
        overlay.spawn((hud_chrome::ClosedMenu, Visibility::Hidden));
        overlay
            .spawn(menu_chassis(ViewerUiPanel::PauseMain, 300.0))
            .with_children(|menu| {
                spawn_menu_head(menu, "Paused", &[]);
                spawn_menu_body(menu, PauseScreen::Main, |body| {
                    spawn_tray(body, None).with_children(|keys| {
                        for (action, label) in [
                            (ViewerUiButton::PauseResume, "Resume"),
                            (ViewerUiButton::PauseSettings, "Settings"),
                            (ViewerUiButton::PauseScenery, "Scenery"),
                            (ViewerUiButton::PauseWindows, "Windows"),
                            (ViewerUiButton::PausePlugins, "Plugins"),
                            (ViewerUiButton::PauseAnimations, "Animations"),
                            (ViewerUiButton::PauseControls, "Controls"),
                            (ViewerUiButton::PauseExperimental, "Experimental"),
                        ] {
                            spawn_menu_key(keys, action, label);
                        }
                    });
                });
                spawn_key(
                    menu,
                    HudKey::flat(),
                    Node {
                        width: Val::Percent(100.0),
                        ..key_node()
                    },
                    ViewerUiButton::PauseQuit,
                    Text::new("Quit"),
                );
            });
        discovery_panel::spawn(overlay);
        spawn_controls_sheet(overlay);
        spawn_animations_screen(overlay);
        spawn_windows_screen(overlay);
        spawn_plugins_screen(overlay);
        spawn_experimental_screen(overlay);
        scenery_panel::spawn_scenery_screen(overlay);
        components_page::spawn_components_screen(overlay);
        overlay
            .spawn(menu_chassis(ViewerUiPanel::PauseSettings, 380.0))
            .with_children(|settings| {
                spawn_menu_head(settings, "Settings", &[]);
                spawn_menu_body(settings, PauseScreen::Settings, spawn_settings_trays);
                spawn_key_row(
                    settings,
                    &[(ViewerUiButton::PauseBack, "Back")],
                    KeyRow::Raised,
                );
            });
    });
}

/// The settings screen's sections.
fn spawn_settings_trays(settings: &mut ChildSpawnerCommands) {
    graphics_panel::spawn_graphics_tray(settings);
    spawn_tray(settings, Some("Display")).with_children(|tray| {
        spawn_settings_font_row(tray);
    });
    spawn_tray(settings, Some("Sound")).with_children(|tray| {
        spawn_settings_slider(
            tray,
            ViewerUiText::AudioVolumeSummary,
            ViewerUiButton::SetAudioVolumeFromSlider,
            ViewerUiPanel::AudioVolumeFill,
        );
    });
    spawn_tray(settings, Some("Session")).with_children(|tray| {
        spawn_toggle_row(
            tray,
            ViewerUiButton::ToggleRememberPlaybackPosition,
            ViewerUiText::RememberPlaybackPositionMark,
            "Remember playback position",
            (),
        );
        spawn_toggle_row(
            tray,
            ViewerUiButton::ToggleRememberCamera,
            ViewerUiText::RememberCameraMark,
            "Remember camera position per catalog",
            (),
        );
    });
    spawn_tray(settings, Some("Downloads")).with_children(|tray| {
        spawn_menu_text(
            tray,
            ViewerUiText::DownloadDestinationSummary,
            MenuInk::SECONDARY,
        );
        spawn_key_row(
            tray,
            &[
                (ViewerUiButton::SaveDownloadsToDownloadsFolder, "Downloads"),
                (ViewerUiButton::SaveDownloadsToCatalogCache, "Cache"),
                (ViewerUiButton::ChooseDownloadFolder, "Choose folder"),
            ],
            KeyRow::Segmented,
        );
    });
    components_page::spawn_components_tray(settings);
    spawn_tray(settings, Some("Behavior")).with_children(|tray| {
        spawn_menu_text(
            tray,
            ViewerUiText::DiscoverUiModeSummary,
            MenuInk::SECONDARY,
        );
        spawn_key_row(
            tray,
            &[
                (ViewerUiButton::SetDiscoverModeInWorld, "3D in-world"),
                (ViewerUiButton::SetDiscoverModeOverlay, "2D overlay"),
            ],
            KeyRow::Segmented,
        );
    });
}

/// The Settings > Display > Font combobox row.
fn spawn_settings_font_row(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn(Node {
            width: Val::Percent(100.0),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::SpaceBetween,
            column_gap: Val::Px(12.0),
            ..default()
        })
        .with_children(|row| {
            row.spawn((Text::new("Font"), MenuText::body(MenuInk::PRIMARY)));
            row.spawn((
                Button,
                Node {
                    min_width: Val::Px(180.0),
                    max_width: Val::Px(240.0),
                    height: Val::Px(menu_style::SMALL_KEY_HEIGHT),
                    padding: UiRect::horizontal(Val::Px(12.0)),
                    column_gap: Val::Px(8.0),
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    overflow: Overflow::clip(),
                    flex_shrink: 0.0,
                    ..default()
                },
                hud_style::HudKey::raised(),
                ViewerUiButton::SettingsFontOpen,
            ))
            .with_children(|key| {
                key.spawn(Node {
                    flex_grow: 1.0,
                    min_width: Val::Px(0.0),
                    overflow: Overflow::clip(),
                    align_items: AlignItems::Center,
                    ..default()
                })
                .with_child((
                    Text::default(),
                    TextLayout::new_with_no_wrap(),
                    hud_style::HudKeyLabel,
                    ViewerUiText::SettingsFontValue,
                ));
                key.spawn((
                    ImageNode::new(hud_style::HudIcon::ChevronDown.handle()),
                    Node {
                        width: Val::Px(12.0),
                        height: Val::Px(12.0),
                        flex_shrink: 0.0,
                        ..default()
                    },
                    hud_style::HudKeyLabel,
                ));
            });
        });
}

/// A setting's value line above a dot-matrix slider whose value follows
/// the fill panel the setting's system sizes each frame.
pub(crate) fn spawn_settings_slider(
    parent: &mut ChildSpawnerCommands,
    summary: ViewerUiText,
    slider: ViewerUiButton,
    fill: ViewerUiPanel,
) {
    menu_style::spawn_slider(parent, summary, slider, fill);
}

#[cfg(test)]
fn spawn_start_overlay(parent: &mut ChildSpawnerCommands) {
    spawn_start_overlay_at(parent, None);
}

fn spawn_start_overlay_at(parent: &mut ChildSpawnerCommands, global_z: Option<i32>) {
    let mut overlay_cmd = parent.spawn((
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            right: Val::Px(0.0),
            top: Val::Px(0.0),
            bottom: Val::Px(0.0),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            padding: MENU_AREA_PADDING,
            ..default()
        },
        // Transparent: this screen only ever shows nested inside the
        // pause menu, whose own scrim (`ViewerUiPanel::PauseOverlay`)
        // already darkens the background. A second scrim here would
        // double-darken it.
        BackgroundColor(Color::NONE),
        ViewerUiPanel::StartOverlay,
        Interaction::default(),
        FocusPolicy::Block,
    ));
    if let Some(z) = global_z {
        overlay_cmd.insert(GlobalZIndex(z));
    }
    overlay_cmd.with_children(|overlay| {
        overlay.spawn((hud_chrome::ClosedMenu, Visibility::Hidden));
        overlay
            .spawn(menu_chassis(ViewerUiPanel::StartOverlay, 900.0))
            .with_children(|menu| {
                // Only a close key: the screen opens from the catalog
                // panel, so closing returns to the scene.
                spawn_menu_head(
                    menu,
                    "Mixed Media Spatial Renderer",
                    &[(ViewerUiButton::PauseResume, "\u{00d7}")],
                );
                spawn_menu_body(menu, PauseScreen::CatalogOptions, spawn_catalog_sources);
                spawn_key_row(
                    menu,
                    &[
                        (ViewerUiButton::StartLoadFolders, "Load selected sources"),
                        (ViewerUiButton::StartStopLoad, "Stop loading"),
                        (
                            ViewerUiButton::StartUseCurrentCatalog,
                            "Use current catalog",
                        ),
                        (
                            ViewerUiButton::StartResetLayout,
                            "Reset layout (as first opened)",
                        ),
                    ],
                    KeyRow::Raised,
                );
            });
    });
}

/// The catalog options screen's status, the ordered list of sources and the
/// form that adds one.
fn spawn_catalog_sources(menu: &mut ChildSpawnerCommands) {
    spawn_menu_text(menu, ViewerUiText::StartStatus, MenuInk::SECONDARY);
    // The list and the form side by side, so the screen stays within a
    // window's height.
    menu.spawn(Node {
        width: Val::Percent(100.0),
        align_items: AlignItems::FlexStart,
        column_gap: Val::Px(12.0),
        ..default()
    })
    .with_children(|sources| {
        spawn_source_tray(sources, "Sources").with_children(sources_panel::spawn_source_list);
        spawn_source_tray(sources, "Add a source").with_children(sources_panel::spawn_source_form);
    });
}

/// One half of the catalog options screen's sources: a tray sharing the
/// width with the other.
fn spawn_source_tray<'a>(
    sources: &'a mut ChildSpawnerCommands,
    heading: &str,
) -> EntityCommands<'a> {
    let mut tray = spawn_tray(sources, Some(heading));
    tray.entry::<Node>().and_modify(|mut node| {
        node.width = Val::Auto;
        node.flex_grow = 1.0;
        node.flex_basis = Val::Px(0.0);
    });
    tray
}

fn spawn_speed_pill(parent: &mut ChildSpawnerCommands) {
    use hud_chrome::spawn_hud_key_row;

    parent
        .spawn((
            pill_node(164.0, ViewerUiPanel::NavigationPill),
            hover_tip::TipSurface,
        ))
        .with_children(|pill| {
            spawn_pill_button(
                pill,
                ViewerUiButton::ToggleNavigationPill,
                ViewerUiText::SpeedSummary,
                13.0,
            );
            pill.spawn(expanded_panel(ViewerUiPanel::NavigationExpanded))
                .with_children(|expanded| {
                    spawn_hud_slider(
                        expanded,
                        "Speed",
                        ViewerUiText::SpeedSummary,
                        ViewerUiButton::SetSpeedFromSlider,
                        ViewerUiPanel::SpeedFill,
                    );
                    spawn_hud_key_row(
                        expanded,
                        &[(ViewerUiButton::FocusNearestImage, "Focus nearest image")],
                    );
                    spawn_hud_key_row(
                        expanded,
                        &[(
                            ViewerUiButton::JumpNextVisibleCluster,
                            "Jump to next cluster",
                        )],
                    );
                });
        });
}

const BILLBOARD_AXES: [BillboardFacingAxis; 4] = [
    BillboardFacingAxis::X,
    BillboardFacingAxis::Y,
    BillboardFacingAxis::Z,
    BillboardFacingAxis::All,
];

#[derive(Component)]
pub struct BillboardAxisSegments;

fn billboard_readout() -> Node {
    Node {
        justify_content: JustifyContent::SpaceBetween,
        align_items: AlignItems::Center,
        ..default()
    }
}

/// A compact slider under its label and value, for the HUD's own panels.
pub(crate) fn spawn_hud_slider(
    parent: &mut ChildSpawnerCommands,
    label: &str,
    text: ViewerUiText,
    button: ViewerUiButton,
    fill: ViewerUiPanel,
) {
    menu_style::spawn_compact_slider_with_head(
        parent,
        |slider| {
            slider.spawn(billboard_readout()).with_children(|row| {
                row.spawn(EngravedLabel::new(label));
                hud_chrome::spawn_hud_text(row, text, TextRole::Mono, LabelInk::Primary);
            });
        },
        button,
        fill,
    );
}

fn spawn_billboards_pill(parent: &mut ChildSpawnerCommands) {
    use hud_chrome::{spawn_hud_key, spawn_hud_text, spawn_hud_toggle};
    use hud_style::{DotMatrix, HudInteraction, HudSegment, HudSegmented};

    parent
        .spawn(pill_node(190.0, ViewerUiPanel::BillboardsPill))
        .with_children(|pill| {
            spawn_pill_button(
                pill,
                ViewerUiButton::ToggleBillboardsPill,
                ViewerUiText::BillboardsSummary,
                13.0,
            );
            let (mut body, marker) = expanded_panel(ViewerUiPanel::BillboardsExpanded);
            body.row_gap = Val::Px(5.0);
            pill.spawn((body, marker)).with_children(|expanded| {
                spawn_billboard_stats(expanded);
                // Keep the percentage sliders together below the two columns of controls.
                expanded
                    .spawn(Node {
                        display: Display::Grid,
                        grid_template_columns: RepeatedGridTrack::flex(2, 1.0),
                        column_gap: Val::Px(12.0),
                        row_gap: Val::Px(3.0),
                        ..default()
                    })
                    .with_children(|grid| {
                        let column = Node {
                            flex_direction: FlexDirection::Column,
                            row_gap: Val::Px(3.0),
                            ..default()
                        };
                        grid.spawn(column.clone()).with_children(|appearance| {
                            spawn_hud_toggle(
                                appearance,
                                ViewerUiButton::ToggleBillboardCoordinates,
                                ViewerUiText::BillboardCoordinatesMark,
                                "Show coordinates",
                            );
                            spawn_hud_toggle(
                                appearance,
                                ViewerUiButton::ToggleBillboardGridSnap,
                                ViewerUiText::BillboardGridSnapMark,
                                "Snap drag to grid",
                            );
                            spawn_hud_toggle(
                                appearance,
                                ViewerUiButton::ToggleBillboardHoverGrowth,
                                ViewerUiText::BillboardHoverGrowthMark,
                                "Grow on hover",
                            );
                            appearance.spawn(
                                EngravedLabel::new("Facing axis").with_ink(LabelInk::Header),
                            );
                            appearance
                                .spawn((
                                    Node {
                                        align_self: AlignSelf::FlexStart,
                                        padding: UiRect::all(Val::Px(2.0)),
                                        ..default()
                                    },
                                    HudSegmented::default(),
                                    BillboardAxisSegments,
                                ))
                                .with_children(|group| {
                                    for (index, axis) in BILLBOARD_AXES.into_iter().enumerate() {
                                        let key = spawn_hud_key(
                                            group,
                                            ViewerUiButton::SetBillboardAxis(axis),
                                            axis.label(),
                                            HudKey::flat(),
                                        );
                                        group.commands().entity(key).insert(HudSegment(index));
                                    }
                                });
                        });
                        grid.spawn(column).with_children(|detail| {
                            detail.spawn(
                                EngravedLabel::new("Cache and detail").with_ink(LabelInk::Header),
                            );
                            detail.spawn(billboard_readout()).with_children(|row| {
                                row.spawn(EngravedLabel::new("Texture VRAM"));
                                spawn_hud_text(
                                    row,
                                    ViewerUiText::BillboardTextureBudgetSummary,
                                    TextRole::Mono,
                                    LabelInk::Primary,
                                );
                            });
                            detail.spawn((
                                Button,
                                Node {
                                    height: Val::Px(22.0),
                                    width: Val::Percent(100.0),
                                    ..default()
                                },
                                RelativeCursorPosition::default(),
                                ViewerUiButton::SetTextureBudgetFromSlider,
                                DotMatrix::slider(0.0),
                                HudInteraction::default(),
                                ViewerUiPanel::BillboardTextureBudgetFill,
                            ));
                            // The limit has a line of its own: beside the
                            // switch and its label it has no room.
                            spawn_hud_toggle(
                                detail,
                                ViewerUiButton::ToggleTileDiskCache,
                                ViewerUiText::BillboardTileCacheMark,
                                "Disk cache",
                            );
                            detail.spawn(billboard_readout()).with_children(|row| {
                                row.spawn(EngravedLabel::new("Limit"));
                                spawn_hud_text(
                                    row,
                                    (
                                        ViewerUiText::BillboardTileCacheSummary,
                                        TextLayout::new_with_no_wrap(),
                                    ),
                                    TextRole::Mono,
                                    LabelInk::Primary,
                                );
                            });
                            detail.spawn((
                                Button,
                                Node {
                                    height: Val::Px(22.0),
                                    width: Val::Percent(100.0),
                                    ..default()
                                },
                                RelativeCursorPosition::default(),
                                ViewerUiButton::SetTileCacheBudgetFromSlider,
                                DotMatrix::slider(0.0),
                                HudInteraction::default(),
                                ViewerUiPanel::BillboardTileCacheFill,
                            ));
                        });
                        spawn_hud_slider(
                            grid,
                            "Texture sharpness",
                            ViewerUiText::BillboardTextureSharpnessSummary,
                            ViewerUiButton::SetTextureSharpnessFromSlider,
                            ViewerUiPanel::BillboardTextureSharpnessFill,
                        );
                        grid.spawn((
                            Node {
                                display: Display::None,
                                ..default()
                            },
                            ViewerUiPanel::BillboardScoreStrength,
                        ))
                        .with_children(|parent| {
                            spawn_hud_slider(
                                parent,
                                "Match highlighting",
                                ViewerUiText::BillboardScoreStrength,
                                ViewerUiButton::SetScoreStrengthFromSlider,
                                ViewerUiPanel::BillboardScoreStrengthFill,
                            );
                        });
                    });
            });
        });
}

fn spawn_billboard_stats(parent: &mut ChildSpawnerCommands) {
    use hud_chrome::spawn_hud_text;
    use hud_style::Chassis;

    const COUNTS: &[(&str, BillboardStat)] = &[
        ("Axis", BillboardStat::Axis),
        ("Entities", BillboardStat::Entities),
        ("Hero", BillboardStat::Loaded),
        ("Mid atlas", BillboardStat::MidTiles),
        ("Base atlas", BillboardStat::BaseTiles),
        ("Pending", BillboardStat::Pending),
        ("In flight", BillboardStat::InFlight),
    ];
    const ACTIVITY: &[(&str, BillboardStat)] = &[
        ("Failed", BillboardStat::Failed),
        ("Uploaded", BillboardStat::Upload),
        ("Queued", BillboardStat::Queued),
        ("Oriented", BillboardStat::Oriented),
        ("Skipped", BillboardStat::Skipped),
        ("Textured", BillboardStat::Textured),
    ];
    let row = Node {
        align_items: AlignItems::Center,
        justify_content: JustifyContent::SpaceBetween,
        column_gap: Val::Px(4.0),
        ..default()
    };
    parent
        .spawn((
            Node {
                column_gap: Val::Px(14.0),
                padding: UiRect::axes(Val::Px(8.0), Val::Px(6.0)),
                ..default()
            },
            Chassis::well(),
            ViewerUiText::BillboardsDetails,
        ))
        .with_children(|stats| {
            for (column, limit) in [(COUNTS, false), (ACTIVITY, true)] {
                stats
                    .spawn(Node {
                        flex_direction: FlexDirection::Column,
                        flex_basis: Val::ZERO,
                        flex_grow: 1.0,
                        ..default()
                    })
                    .with_children(|stats| {
                        for &(label, stat) in column {
                            stats.spawn(row.clone()).with_children(|row| {
                                row.spawn(EngravedLabel::new(label));
                                spawn_hud_text(row, stat, TextRole::Mono, LabelInk::Primary);
                            });
                        }
                        // The limit is set when the viewer starts, so the
                        // panel only says that there is one.
                        if limit {
                            stats
                                .spawn((
                                    row.clone(),
                                    ViewerUiPanel::BillboardTextureLimit,
                                    hover_tip::HoverTip::new(
                                        "Set by --max-texture-side when the viewer starts",
                                    ),
                                ))
                                .with_children(|row| {
                                    row.spawn(EngravedLabel::new("Max texture"));
                                    spawn_hud_text(
                                        row,
                                        ViewerUiText::BillboardTextureLimit,
                                        TextRole::Mono,
                                        LabelInk::Primary,
                                    );
                                });
                        }
                    });
            }
        });
}

fn spawn_debug_pill(parent: &mut ChildSpawnerCommands) {
    use hud_chrome::{spawn_hud_key_row, spawn_hud_text, spawn_hud_toggle};

    parent
        .spawn(pill_node(164.0, ViewerUiPanel::DebugPill))
        .with_children(|pill| {
            spawn_pill_button(
                pill,
                ViewerUiButton::ToggleDebugPill,
                ViewerUiText::DebugSummary,
                13.0,
            );
            pill.spawn(expanded_panel(ViewerUiPanel::DebugExpanded))
                .with_children(|expanded| {
                    expanded
                        .spawn(EngravedLabel::new("Catalog benchmark").with_ink(LabelInk::Header));
                    spawn_hud_key_row(
                        expanded,
                        &[
                            (ViewerUiButton::StartBenchmark, "Run"),
                            (ViewerUiButton::CycleBenchmarkDuration, "Duration"),
                        ],
                    );
                    spawn_hud_text(
                        expanded,
                        ViewerUiText::BenchmarkStatus,
                        TextRole::Label,
                        LabelInk::Primary,
                    );
                    spawn_hud_text(
                        expanded,
                        ViewerUiText::BenchmarkDetails,
                        TextRole::Mono,
                        LabelInk::Secondary,
                    );
                    expanded.spawn(EngravedLabel::new("Overlays").with_ink(LabelInk::Header));
                    spawn_hud_toggle(
                        expanded,
                        ViewerUiButton::ToggleDistanceIndicator,
                        ViewerUiText::DistanceIndicatorMark,
                        "Distance fill",
                    );
                    distance_legend::spawn(expanded);
                });
        });
}

fn spawn_performance_pill(parent: &mut ChildSpawnerCommands) {
    use hud_chrome::spawn_hud_text;

    parent
        .spawn((
            pill_node(READOUT_WIDTH, ViewerUiPanel::PerformancePill),
            hud_frame::PauseOccludedPill,
            hover_tip::TipSurface,
        ))
        .with_children(|pill| {
            style_cruise(pill);
            pill.spawn(Node {
                width: Val::Percent(100.0),
                min_height: Val::Px(42.0),
                align_items: AlignItems::Center,
                justify_content: JustifyContent::SpaceBetween,
                padding: UiRect::horizontal(Val::Px(6.0)),
                ..default()
            })
            .with_children(spawn_cruise_readout);
            pill.spawn(expanded_panel(ViewerUiPanel::PerformanceExpanded))
                .with_children(|expanded| {
                    expanded.spawn(EngravedLabel::new("Performance").with_ink(LabelInk::Header));
                    spawn_hud_text(
                        expanded,
                        ViewerUiText::PerformanceDetails,
                        TextRole::Mono,
                        LabelInk::Primary,
                    );
                    spawn_graph(
                        expanded,
                        "Frame time (ms)",
                        PERF_GRAPH_BARS,
                        PerfGraph::Time,
                    );
                    spawn_graph(
                        expanded,
                        "Distribution",
                        PERF_HISTOGRAM_BINS,
                        PerfGraph::Histogram,
                    );
                });
        });
}

/// Fixed corner radius for pill containers: matches the collapsed capsule
/// silhouette (`30px` header + `7px` padding -> `22px` concentric radius)
/// without stretching into an ellipse as an expanded panel grows taller.
pub(crate) const PILL_CORNER_RADIUS: f32 = 22.0;
/// Fixed corner radius for `30px` pill buttons: full capsule on one line,
/// rounded rectangle if wrapped.
pub(crate) const PILL_BUTTON_RADIUS: f32 = 15.0;

#[allow(clippy::disallowed_methods)]
pub(crate) fn pill_node(
    width: f32,
    panel: ViewerUiPanel,
) -> (
    Node,
    BorderColor,
    BackgroundColor,
    ViewerUiPanel,
    Interaction,
    FocusPolicy,
) {
    (
        Node {
            width: Val::Px(if matches!(panel, ViewerUiPanel::EditPill) {
                64.0
            } else {
                width
            }),
            padding: UiRect::axes(Val::Px(8.0), Val::Px(7.0)),
            flex_direction: FlexDirection::Column,
            row_gap: Val::Px(8.0),
            border: UiRect::all(Val::Px(1.0)),
            overflow: Overflow::clip(),
            border_radius: BorderRadius::all(Val::Px(PILL_CORNER_RADIUS)),
            ..default()
        },
        BorderColor::all(Color::srgba(0.70, 0.76, 0.84, 0.55)),
        BackgroundColor(Color::srgba(0.03, 0.035, 0.045, 0.86)),
        panel,
        // Panels join UI focus so `UiInputCapture` sees the cursor over them
        // and world click handlers stand down, even between the buttons.
        Interaction::default(),
        FocusPolicy::Block,
    )
}

pub(crate) fn expanded_panel(panel: ViewerUiPanel) -> (Node, ViewerUiPanel) {
    (
        Node {
            display: Display::None,
            width: Val::Percent(100.0),
            min_width: Val::Px(0.0),
            flex_direction: FlexDirection::Column,
            row_gap: Val::Px(8.0),
            padding: UiRect::axes(Val::Px(6.0), Val::Px(2.0)),
            overflow: Overflow::clip_x(),
            ..default()
        },
        panel,
    )
}

// The server control panel owns its own shell and header.
#[allow(clippy::disallowed_methods)]
pub(crate) fn spawn_pill_button(
    parent: &mut ChildSpawnerCommands,
    action: ViewerUiButton,
    text_kind: ViewerUiText,
    _font_size: f32,
) {
    if let Some(cap) = DockCap::drawer(action) {
        style_pill(parent, false);
        let shell = parent.target_entity();
        parent.commands().entity(shell).insert(DockDrawer(cap));
        parent.spawn((
            Text::default(),
            TextFont::default(),
            TextColor::default(),
            HudInk::new(TextRole::Label, LabelInk::Header),
            text_kind,
        ));
        return;
    }
    let heading = match action {
        ViewerUiButton::ToggleNavigationPill => Some(("Navigation", ExpandArrowTarget::Navigation)),
        ViewerUiButton::ToggleDebugPill => Some(("Developer", ExpandArrowTarget::Debug)),
        _ => None,
    };
    if let Some((heading, arrow_target)) = heading {
        style_pill(parent, true);
        parent
            .spawn((
                Button,
                Node {
                    width: Val::Percent(100.0),
                    min_height: Val::Px(22.0),
                    padding: UiRect::horizontal(Val::Px(4.0)),
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(6.0),
                    ..default()
                },
                action,
            ))
            .with_children(|row| {
                row.spawn(Node {
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(6.0),
                    ..default()
                })
                .with_children(|left| {
                    spawn_expand_arrow(left, arrow_target);
                    left.spawn(EngravedLabel::new(heading).with_ink(LabelInk::Header));
                });
                if matches!(action, ViewerUiButton::ToggleDebugPill) {
                    row.spawn((
                        Text::default(),
                        TextFont::default(),
                        TextColor::default(),
                        HudInk::new(TextRole::Mono, LabelInk::Secondary),
                        text_kind,
                    ));
                }
            });
        return;
    }
    parent
        .spawn((
            Button,
            Node {
                width: Val::Percent(100.0),
                min_height: Val::Px(30.0),
                padding: UiRect::axes(Val::Px(8.0), Val::Px(4.0)),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                overflow: Overflow::clip(),
                border_radius: BorderRadius::all(Val::Px(PILL_BUTTON_RADIUS)),
                ..default()
            },
            BackgroundColor(header_button_color(false)),
            action,
        ))
        .with_child((
            Text::new(""),
            MenuText::font_only(hud_style::TextRole::Control),
            TextColor(Color::srgb(0.94, 0.96, 0.98)),
            text_kind,
        ));
}

fn spawn_graph(parent: &mut ChildSpawnerCommands, caption: &str, count: usize, graph: PerfGraph) {
    use hud_style::{ColumnLevel, DotMatrix};

    parent
        .spawn(Node {
            flex_direction: FlexDirection::Column,
            row_gap: Val::Px(3.0),
            ..default()
        })
        .with_children(|panel| {
            panel.spawn(EngravedLabel::new(caption));
            panel.spawn((
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(28.0),
                    ..default()
                },
                DotMatrix::levels(vec![
                    ColumnLevel {
                        level: 0.0,
                        tone: 0
                    };
                    count
                ]),
                graph,
            ));
        });
}

pub(crate) fn display_if(value: bool) -> Display {
    if value {
        Display::Flex
    } else {
        Display::None
    }
}

/// Sets the part of `target` that `field` picks to `value`, and marks
/// `target` changed only when the value differs. Writing through `&mut
/// node.field` marks a node changed even when the value is the same, which
/// lays the UI out again every frame.
pub(crate) fn set_field<T, V: PartialEq>(
    target: &mut Mut<T>,
    field: impl FnOnce(&mut T) -> &mut V,
    value: V,
) {
    let slot = field(target.bypass_change_detection());
    if *slot == value {
        return;
    }
    *slot = value;
    target.set_changed();
}

/// `set!(node.width = value)`: [`set_field`], written as the assignment it is.
macro_rules! set {
    ($target:ident.$($field:tt).+ = $value:expr) => {
        $crate::set_field(&mut $target, |it| &mut it.$($field).+, $value)
    };
}
pub(crate) use set;

/// Sets `text` to `value` and marks it changed only when the string actually
/// differs, avoiding redundant cosmic-text shaping and Taffy relayout on
/// unchanged UI labels.
pub(crate) fn set_text_if_neq(text: &mut Mut<Text>, value: impl AsRef<str>) {
    let next = value.as_ref();
    let slot = &mut text.bypass_change_detection().0;
    if slot == next {
        return;
    }
    slot.clear();
    slot.push_str(next);
    text.set_changed();
}

#[allow(clippy::disallowed_methods)]
pub(crate) fn button_color(active: bool, hovered: bool) -> Color {
    match (active, hovered) {
        (true, true) => Color::srgb(0.18, 0.50, 0.42),
        (true, false) => Color::srgb(0.12, 0.40, 0.34),
        (false, true) => Color::srgb(0.18, 0.20, 0.25),
        (false, false) => Color::srgb(0.11, 0.13, 0.17),
    }
}

/// Pill header buttons are transparent so the pill container provides the
/// only visible outline; hovering shows a subtle highlight.
#[allow(clippy::disallowed_methods)]
pub(crate) fn header_button_color(hovered: bool) -> Color {
    if hovered {
        Color::srgba(0.85, 0.90, 0.98, 0.10)
    } else {
        Color::NONE
    }
}

pub(crate) fn set_header_color(face: impl ShowButtonState, interaction: &Interaction) {
    face.show(
        false,
        false,
        header_button_color(*interaction == Interaction::Hovered),
    );
}

pub(crate) fn set_button_color(
    face: impl ShowButtonState,
    active: bool,
    interaction: &Interaction,
) {
    let hovered = *interaction == Interaction::Hovered;
    face.show(active, false, button_color(active, hovered));
}

pub(crate) fn set_disabled_button_color(face: impl ShowButtonState) {
    set_disabled_switch(face, false);
}

/// Show a disabled switch, dimmed, still showing `on`, the setting it
/// holds; what is disabled is changing it, not what it says.
pub(crate) fn set_disabled_switch(face: impl ShowButtonState, on: bool) {
    face.show(on, true, disabled_button_color());
}

#[allow(clippy::disallowed_methods)]
pub(crate) fn disabled_button_color() -> Color {
    Color::srgba(0.08, 0.09, 0.12, 0.68)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The volume after holding a press on the volume slider at Bevy's
    /// centered cursor position `x` (-0.5 at the left edge, 0.5 at the right).
    fn volume_after_press_at(x: f32) -> f32 {
        use bevy::ecs::system::RunSystemOnce;

        let mut world = World::new();
        world.init_resource::<AudioSettings>();
        let mut mouse = ButtonInput::<MouseButton>::default();
        mouse.press(MouseButton::Left);
        world.insert_resource(mouse);
        world.spawn((
            Button,
            Interaction::Pressed,
            ViewerUiButton::SetAudioVolumeFromSlider,
            RelativeCursorPosition {
                cursor_over: true,
                normalized: Some(Vec2::new(x, 0.0)),
            },
        ));
        world
            .run_system_once(handle_audio_buttons)
            .expect("system runs");
        world.resource::<AudioSettings>().volume()
    }

    /// A settings slider covers its whole range across its whole width.
    #[test]
    fn a_settings_slider_maps_its_whole_track_onto_its_range() {
        assert_eq!(volume_after_press_at(-0.5), 0.0);
        assert_eq!(volume_after_press_at(0.0), 0.5);
        assert_eq!(volume_after_press_at(0.5), 1.0);
    }

    #[test]
    fn billboard_texture_sharpness_sanitizes_stored_values() {
        let mut controls = BillboardControls::new(512, 0);
        assert_eq!(controls.texture_sharpness(), 0.5);
        for (stored, expected) in [
            (-0.1, 0.0),
            (0.42, 0.42),
            (1.1, 1.0),
            (f32::NAN, 0.5),
            (f32::INFINITY, 0.5),
            (f32::NEG_INFINITY, 0.5),
        ] {
            controls.texture_sharpness = stored;
            assert_eq!(controls.texture_sharpness(), expected);
        }
    }

    /// The dot-matrix texture budget slider draws its own rounded glass; a
    /// track color painted behind it shows as a square box around it.
    #[test]
    fn the_texture_budget_slider_keeps_no_track_color() {
        let mut app = App::new();
        app.add_systems(Update, update_resolution_button_colors);
        let slider = app
            .world_mut()
            .spawn((
                Button,
                ViewerUiButton::SetTextureBudgetFromSlider,
                Interaction::Hovered,
                BackgroundColor(Color::NONE),
            ))
            .id();
        app.update();
        assert_eq!(
            app.world().get::<BackgroundColor>(slider).unwrap().0,
            Color::NONE
        );
    }

    #[test]
    fn sources_keep_their_order_and_never_repeat() {
        let mut start_menu = StartMenuState::default();
        start_menu.add_root("/data/one");
        start_menu.add_root("/data/two");
        start_menu.add_root("/data/one");
        assert_eq!(start_menu.sources.len(), 2);

        start_menu.move_source_up(1);
        let order: Vec<&str> = start_menu
            .sources
            .iter()
            .filter_map(local_folder_path)
            .collect();
        assert_eq!(order, ["/data/two", "/data/one"]);

        start_menu.move_source_up(0);
        assert_eq!(local_folder_path(&start_menu.sources[0]), Some("/data/two"));
        start_menu.remove_source(0);
        assert_eq!(start_menu.sources.len(), 1);
        start_menu.remove_source(7);
        assert_eq!(start_menu.sources.len(), 1);
        assert!(start_menu.has_sources());
        start_menu.sources.clear();
        assert!(!start_menu.has_sources());
        start_menu.rootless = true;
        assert!(start_menu.has_sources());
    }

    #[test]
    fn speed_is_base_speed_without_cruise_pressure() {
        let settings = NavigationSettings::new(4.0, 10.0);

        let status = navigation_status(&settings);

        assert_eq!(status.cruise_pressure, 0.0);
        assert_eq!(status.effective_speed, 4.0);
    }

    #[test]
    fn cruise_pressure_scales_effective_speed() {
        let mut settings = NavigationSettings::new(4.0, 10.0);
        settings.cruise_pressure = 1.0;

        let status = navigation_status(&settings);

        assert_eq!(status.effective_speed, 4.0 * (1.0 + CRUISE_SPEED_GAIN));
        assert!(status.effective_speed > settings.base_speed);
    }

    #[test]
    fn cruise_pressure_rises_moving_and_decays_when_stopped() {
        let mut settings = NavigationSettings::new(4.0, 10.0);

        settings.update_cruise_pressure(Vec3::X, Vec3::X, 1.0);
        let cruising = settings.cruise_pressure;
        assert!(cruising > 0.0);

        settings.update_cruise_pressure(Vec3::ZERO, Vec3::X, 1.0);
        assert!(settings.cruise_pressure < cruising);
    }

    #[test]
    fn velocity_multiplier_scales_effective_speed() {
        let status = NavigationStatus {
            velocity_multiplier: 1.0,
            effective_speed: 8.0,
            ..default()
        }
        .with_velocity_multiplier(1.5);

        assert_eq!(status.velocity_multiplier, 1.5);
        assert_eq!(status.effective_speed, 12.0);
    }

    #[test]
    fn render_resolution_defaults_to_window_size() {
        let settings = RenderResolutionSettings::default();

        assert_eq!(
            settings.target_size(UVec2::new(1600, 1000)),
            UVec2::new(1600, 1000)
        );
    }

    #[test]
    fn render_resolution_slider_maps_to_scale_range() {
        let mut settings = RenderResolutionSettings::default();

        settings.set_scale_from_slider(0.0);
        assert_eq!(
            settings.target_size(UVec2::new(1600, 1000)),
            UVec2::new(400, 250)
        );

        settings.set_scale_from_slider(1.0);
        assert_eq!(
            settings.target_size(UVec2::new(1600, 1000)),
            UVec2::new(2400, 1500)
        );
    }

    #[test]
    fn axis_gizmo_request_marks_face_for_camera_snap() {
        let mut state = AxisGizmoState::default();

        state.request_face(AxisGizmoFace::PositiveZ);

        assert!(state.is_selected(AxisGizmoFace::PositiveZ));
        assert_eq!(state.take_requested_face(), Some(AxisGizmoFace::PositiveZ));
        assert_eq!(state.take_requested_face(), None);
    }

    #[test]
    fn axis_gizmo_repeat_click_snaps_to_opposite_face() {
        let mut state = AxisGizmoState::default();

        state.request_face(AxisGizmoFace::PositiveZ);
        state.take_requested_face();
        state.request_face(AxisGizmoFace::PositiveZ);

        assert!(state.is_selected(AxisGizmoFace::NegativeZ));
        assert_eq!(state.take_requested_face(), Some(AxisGizmoFace::NegativeZ));
    }

    /// Equal steps along the speed slider multiply the speed equally, over
    /// the whole range the wheel covers, and the two stay in step.
    #[test]
    fn the_speed_slider_is_logarithmic_and_follows_the_wheel() {
        let mut settings = NavigationSettings::new(6.32, 1.0);
        assert_eq!(speed_text(settings.base_speed), "6.3 u/s");
        for (position, speed, text) in [
            (0.0, 0.05, "0.050 u/s"),
            (0.2, 0.5, "0.50 u/s"),
            (0.4, 5.0, "5.0 u/s"),
            (0.6, 50.0, "50 u/s"),
            (1.0, 5_000.0, "5000 u/s"),
        ] {
            settings.set_speed_from_slider(position);
            assert!(
                (settings.base_speed / speed - 1.0).abs() < 1e-3,
                "{}",
                settings.base_speed
            );
            assert_eq!(speed_text(settings.base_speed), text);
            assert!((settings.speed_slider_percent() - position * 100.0).abs() < 0.1);
        }

        for (speed, text) in [
            (0.095, "0.095 u/s"),
            (0.94, "0.94 u/s"),
            (0.95, "0.95 u/s"),
            (0.999, "1.0 u/s"),
            (9.94, "9.9 u/s"),
            (9.96, "10 u/s"),
            (163.8, "164 u/s"),
        ] {
            assert_eq!(speed_text(speed), text);
        }

        settings.set_speed_from_slider(0.5);
        assert_eq!(settings.base_speed, 16.0, "rounded to two digits");
        let before = settings.speed_slider_percent();
        settings.apply_scroll_delta(1.0);
        assert!(settings.speed_slider_percent() > before);
        settings.apply_scroll_delta(-3.0);
        assert!(settings.speed_slider_percent() < before);
    }

    #[test]
    fn texture_budget_slider_round_trips_and_stays_in_range() {
        let mut controls = BillboardControls::new(DEFAULT_TEXTURE_BUDGET_MIB, 0);

        controls.set_texture_budget_from_slider(0.0);
        assert_eq!(controls.texture_budget_mib, MIN_TEXTURE_BUDGET_MIB);
        assert_eq!(controls.texture_budget_slider_percent(), 0.0);

        controls.set_texture_budget_from_slider(1.0);
        assert_eq!(controls.texture_budget_mib, MAX_TEXTURE_BUDGET_MIB);
        assert!((controls.texture_budget_slider_percent() - 100.0).abs() < 0.01);

        // Out-of-range drags are clamped rather than producing a wild budget.
        controls.set_texture_budget_from_slider(-5.0);
        assert_eq!(controls.texture_budget_mib, MIN_TEXTURE_BUDGET_MIB);
        controls.set_texture_budget_from_slider(9.0);
        assert_eq!(controls.texture_budget_mib, MAX_TEXTURE_BUDGET_MIB);

        // The curve is monotonic, so dragging right never lowers the budget.
        let mut previous = 0;
        for step in 0..=20 {
            controls.set_texture_budget_from_slider(step as f32 / 20.0);
            assert!(controls.texture_budget_mib >= previous);
            previous = controls.texture_budget_mib;
        }

        // The byte view the loader reads must agree with the MiB the slider
        // shows, or the panel would report a budget the cache is not using.
        controls.set_texture_budget_from_slider(0.5);
        assert_eq!(
            controls.texture_budget_bytes(),
            controls.texture_budget_mib as usize * 1024 * 1024
        );
    }

    #[test]
    fn tile_cache_slider_round_trips_and_stays_in_range() {
        let mut controls = BillboardControls::new(DEFAULT_TEXTURE_BUDGET_MIB, 0);
        assert_eq!(controls.tile_cache_enabled, DEFAULT_TILE_CACHE_ENABLED);
        assert_eq!(controls.tile_cache_budget_mib, DEFAULT_TILE_CACHE_MIB);

        controls.set_tile_cache_budget_from_slider(0.0);
        assert_eq!(controls.tile_cache_budget_mib, MIN_TILE_CACHE_MIB);
        assert_eq!(controls.tile_cache_slider_percent(), 0.0);

        controls.set_tile_cache_budget_from_slider(1.0);
        assert_eq!(controls.tile_cache_budget_mib, MAX_TILE_CACHE_MIB);
        assert!((controls.tile_cache_slider_percent() - 100.0).abs() < 0.01);

        controls.set_tile_cache_budget_from_slider(-3.0);
        assert_eq!(controls.tile_cache_budget_mib, MIN_TILE_CACHE_MIB);
        controls.set_tile_cache_budget_from_slider(4.0);
        assert_eq!(controls.tile_cache_budget_mib, MAX_TILE_CACHE_MIB);

        let mut previous = 0;
        for step in 0..=20 {
            controls.set_tile_cache_budget_from_slider(step as f32 / 20.0);
            assert!(controls.tile_cache_budget_mib >= previous);
            previous = controls.tile_cache_budget_mib;
        }
    }

    #[test]
    fn update_viewer_ui_systems_run_without_query_conflicts() {
        let mut app = App::new();
        app.insert_resource(NavigationSettings::new(4.0, 10.0));
        app.insert_resource(ControlPanelState::default());
        app.insert_resource(BillboardFacingSettings::default());
        app.insert_resource(BillboardControls::new(512, 1024));
        app.insert_resource(BillboardStats::default());
        app.init_resource::<ScoreHudState>();
        app.insert_resource(DebugSettings::default());
        app.insert_resource(BenchmarkControls::default());
        app.insert_resource(PerformanceMetrics::default());
        app.insert_resource(PauseMenuState::default());
        app.insert_resource(ViewSettings::default());
        app.init_resource::<DownloadSettings>();
        app.insert_resource(RenderResolutionSettings::default());
        app.insert_resource(AudioSettings::default());
        app.insert_resource(PlaybackSettings::default());
        app.insert_resource(StartMenuState::default());
        app.init_resource::<TextEntry>();
        app.init_resource::<SourcesForm>();
        app.insert_resource(FolderControls::default());
        app.insert_resource(ControlBindings::default());
        app.init_resource::<AnimationSettings>();
        app.init_resource::<ExperimentalSettings>();
        app.add_systems(
            Update,
            (
                update_navigation_text,
                update_control_text,
                update_billboard_text,
                update_folder_text,
                update_debug_text,
                update_performance_text,
                update_resolution_text,
                update_start_text,
                update_animation_text,
                update_experimental_text,
            )
                .chain(),
        );
        app.add_systems(
            Update,
            (
                update_navigation_panels,
                update_control_panels,
                update_billboard_panels,
                update_folder_panels,
                update_debug_panels,
                update_performance_panels,
                update_pause_panels,
                update_start_panels,
                update_animation_panels,
                update_perf_graph_bars,
            )
                .chain(),
        );
        app.add_systems(
            Update,
            (
                update_navigation_button_colors,
                update_control_button_colors,
                update_billboard_button_colors,
                update_folder_button_colors,
                update_debug_button_colors,
                update_performance_button_colors,
                update_pause_button_colors,
                update_resolution_button_colors,
                update_start_button_colors,
                update_animation_button_colors,
                update_experimental_button_colors,
            )
                .chain(),
        );

        app.update();
    }

    #[test]
    fn the_distance_fill_switch_starts_off_and_flips_the_setting() {
        assert!(!DebugSettings::default().show_distance_indicator);

        let mut app = App::new();
        app.init_resource::<DebugSettings>()
            .init_resource::<BenchmarkControls>()
            .add_systems(Startup, |mut commands: Commands| {
                commands
                    .spawn(Node::default())
                    .with_children(spawn_debug_pill);
            })
            .add_systems(
                Update,
                (handle_debug_buttons, update_debug_button_colors).chain(),
            );
        app.update();
        let world = app.world_mut();
        let (switch, _) = world
            .query_filtered::<(Entity, &ViewerUiButton), With<HudToggle>>()
            .iter(world)
            .find(|(_, button)| matches!(button, ViewerUiButton::ToggleDistanceIndicator))
            .expect("the developer panel has the switch");
        let shown = |app: &App| {
            (
                app.world()
                    .resource::<DebugSettings>()
                    .show_distance_indicator,
                app.world().get::<HudToggle>(switch).expect("switch").on,
            )
        };
        assert_eq!(shown(&app), (false, false));

        for on in [true, false] {
            app.world_mut()
                .entity_mut(switch)
                .insert(Interaction::Pressed);
            app.update();
            assert_eq!(shown(&app), (on, on));
            app.update();
            assert_eq!(shown(&app), (on, on), "a held press flips once");
            app.world_mut().entity_mut(switch).insert(Interaction::None);
            app.update();
        }
    }

    #[test]
    fn discover_open_is_separate_from_pause_and_closes_cleanly() {
        let mut pause = PauseMenuState::default();
        pause.open_discovery();
        assert!(pause.discovering(), "Discover is open");
        assert!(!pause.paused, "Discover does not pause flight");
        assert_eq!(pause.screen, PauseScreen::Discover);
        assert!(
            pause.source_form_open(),
            "Discover owns the shared source form"
        );
        assert!(!pause.catalog_options_open());

        // Opening the catalog sources screen clears Discover rather than
        // leaving both overlays active.
        pause.open_catalog_options_screen();
        assert!(!pause.discovering());
        assert!(pause.catalog_options_open());
        assert!(pause.source_form_open());

        // Opening Discover clears the CatalogOptions overlay.
        pause.open_discovery();
        assert!(pause.discovering());
        assert!(!pause.catalog_options_open());
        assert!(!pause.paused);

        // Escape closes in-world Discover without opening the pause menu.
        pause.escape_pressed();
        assert!(!pause.discovering());
        assert!(!pause.paused);
        assert_eq!(pause.screen, PauseScreen::Main);

        // Back and resume close Discover as well.
        pause.open_discovery();
        pause.back();
        assert!(!pause.discovering());
        assert!(!pause.paused);

        pause.open_discovery();
        pause.resume();
        assert!(!pause.discovering());
        assert!(!pause.paused);

        // PauseResume button handler closes Discover.
        let mut app = App::new();
        app.init_resource::<PlaybackSettings>()
            .init_resource::<ViewSettings>()
            .init_resource::<DownloadSettings>()
            .init_resource::<ControlPanelState>()
            .add_message::<AppExit>()
            .insert_resource(PauseMenuState::default())
            .add_systems(Update, handle_pause_menu_buttons);
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        app.world_mut()
            .spawn((Button, Interaction::Pressed, ViewerUiButton::PauseResume));
        app.update();
        let pause = app.world().resource::<PauseMenuState>();
        assert!(!pause.discovering());
        assert!(!pause.paused);
    }

    #[test]
    fn escape_steps_back_one_level_at_a_time() {
        let mut pause = PauseMenuState::default();

        pause.escape_pressed();
        assert!(pause.paused);
        assert_eq!(pause.screen, PauseScreen::Main);

        pause.open_settings();
        assert_eq!(pause.screen, PauseScreen::Settings);

        pause.escape_pressed();
        assert!(pause.paused);
        assert_eq!(pause.screen, PauseScreen::Main);

        pause.escape_pressed();
        assert!(!pause.paused);
    }

    #[test]
    fn escape_and_close_leave_the_sources_screen_for_the_scene() {
        let mut pause = PauseMenuState::default();
        pause.open_catalog_options_screen();
        assert!(pause.catalog_options_open());
        pause.escape_pressed();
        assert!(!pause.paused, "Escape returns straight to the scene");
        assert_eq!(pause.screen, PauseScreen::Main);

        let mut app = App::new();
        app.init_resource::<PlaybackSettings>()
            .init_resource::<ViewSettings>()
            .init_resource::<DownloadSettings>()
            .init_resource::<ControlPanelState>()
            .add_message::<AppExit>()
            .insert_resource(PauseMenuState::default())
            .add_systems(Update, handle_pause_menu_buttons);
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_catalog_options_screen();
        let close = app
            .world_mut()
            .spawn((Button, Interaction::Pressed, ViewerUiButton::PauseResume))
            .id();
        app.update();
        assert!(!app.world().resource::<PauseMenuState>().paused);
        app.world_mut().despawn(close);
    }

    #[test]
    fn settings_behavior_buttons_toggle_discover_ui_mode_and_summary() {
        let mut app = App::new();
        app.init_resource::<PlaybackSettings>()
            .init_resource::<AudioSettings>()
            .init_resource::<ViewSettings>()
            .init_resource::<DownloadSettings>()
            .init_resource::<ControlPanelState>()
            .add_message::<AppExit>()
            .insert_resource(PauseMenuState {
                paused: true,
                screen: PauseScreen::Settings,
                ..default()
            })
            .add_systems(
                Update,
                (
                    handle_pause_menu_buttons,
                    update_audio_text,
                    update_pause_button_colors,
                )
                    .chain(),
            );
        let summary = app
            .world_mut()
            .spawn((Text::new(""), ViewerUiText::DiscoverUiModeSummary))
            .id();
        let in_world_btn = app
            .world_mut()
            .spawn((
                Button,
                Interaction::None,
                HudKey::flat(),
                ViewerUiButton::SetDiscoverModeInWorld,
            ))
            .id();
        let overlay_btn = app
            .world_mut()
            .spawn((
                Button,
                Interaction::None,
                HudKey::flat(),
                ViewerUiButton::SetDiscoverModeOverlay,
            ))
            .id();

        app.update();
        assert_eq!(
            app.world().resource::<ViewSettings>().discover_ui_mode,
            DiscoverUiMode::InWorld
        );
        assert_eq!(
            app.world().get::<Text>(summary).unwrap().0,
            DiscoverUiMode::InWorld.summary()
        );
        assert!(app.world().get::<HudKey>(in_world_btn).unwrap().selected);
        assert!(!app.world().get::<HudKey>(overlay_btn).unwrap().selected);

        app.world_mut()
            .entity_mut(overlay_btn)
            .insert(Interaction::Pressed);
        app.update();
        assert_eq!(
            app.world().resource::<ViewSettings>().discover_ui_mode,
            DiscoverUiMode::Overlay2d
        );
        assert_eq!(
            app.world().get::<Text>(summary).unwrap().0,
            DiscoverUiMode::Overlay2d.summary()
        );
        assert!(!app.world().get::<HudKey>(in_world_btn).unwrap().selected);
        assert!(app.world().get::<HudKey>(overlay_btn).unwrap().selected);

        app.world_mut()
            .entity_mut(overlay_btn)
            .insert(Interaction::None);
        app.world_mut()
            .entity_mut(in_world_btn)
            .insert(Interaction::Pressed);
        app.update();
        assert_eq!(
            app.world().resource::<ViewSettings>().discover_ui_mode,
            DiscoverUiMode::InWorld
        );
        assert_eq!(
            app.world().get::<Text>(summary).unwrap().0,
            DiscoverUiMode::InWorld.summary()
        );
        assert!(app.world().get::<HudKey>(in_world_btn).unwrap().selected);
        assert!(!app.world().get::<HudKey>(overlay_btn).unwrap().selected);
    }

    #[test]
    fn ui_input_capture_marks_menu_open_only_for_2d_discover_modal() {
        let mut app = App::new();
        app.init_resource::<UiInputCapture>()
            .init_resource::<PauseMenuState>()
            .init_resource::<DiscoverInWorld>()
            .init_resource::<DiscoverUiPointer>()
            .add_systems(Update, update_ui_input_capture);

        // 3D in-world Discover keeps the scene live (`menu_open == false`).
        app.world_mut().resource_mut::<DiscoverInWorld>().enabled = true;
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        app.update();
        assert!(
            !app.world().resource::<UiInputCapture>().menu_open,
            "in-world Discover must not pause world controls or camera look"
        );

        // 2D overlay Discover acts as a fullscreen modal (`menu_open == true`).
        app.world_mut().resource_mut::<DiscoverInWorld>().enabled = false;
        app.update();
        assert!(
            app.world().resource::<UiInputCapture>().menu_open,
            "2D Discover overlay must suspend world flight and camera look"
        );
    }

    #[test]
    fn the_sources_key_opens_the_sources_screen_and_closes_any_dropdown() {
        let mut app = App::new();
        let mut controls = ControlPanelState::default();
        controls.apply_panel(
            spatial_api::ControlPanel {
                revision: 1,
                widgets: vec![spatial_api::ControlWidget::Select {
                    id: "shape".to_owned(),
                    label: "Shape".to_owned(),
                    detail: None,
                    value: "a".to_owned(),
                    options: ["a", "b", "c"]
                        .map(|value| spatial_api::ControlOption {
                            value: value.to_owned(),
                            label: value.to_owned(),
                            detail: None,
                        })
                        .to_vec(),
                    disabled: false,
                    submits: true,
                    searchable: false,
                    compact: true,
                    placeholder: None,
                    submit_action: None,
                    persist: Default::default(),
                }],
                ..Default::default()
            },
            0,
            0,
        );
        controls.pill_expanded = true;
        controls.toggle_dropdown("shape");
        assert!(controls.dropdown_active());
        app.init_resource::<PlaybackSettings>()
            .init_resource::<ViewSettings>()
            .init_resource::<DownloadSettings>()
            .init_resource::<PauseMenuState>()
            .insert_resource(controls)
            .add_message::<AppExit>()
            .add_systems(Update, handle_pause_menu_buttons);
        app.world_mut().spawn((
            Button,
            Interaction::Pressed,
            ViewerUiButton::OpenCatalogSources,
        ));
        app.update();
        let pause = app.world().resource::<PauseMenuState>();
        assert!(pause.catalog_options_open());
        let controls = app.world().resource::<ControlPanelState>();
        assert!(!controls.input_focused(), "the dropdown closed");
        assert!(controls.pill_expanded, "the panel stays as it was");
    }

    #[test]
    fn nearest_in_direction_prefers_same_row_over_nearer_diagonal() {
        let targets = NavigationTargets::from_positions([
            Vec3::ZERO,
            Vec3::new(6.0, 0.0, 0.0),
            Vec3::new(4.0, 4.0, 0.0),
            Vec3::new(12.0, 0.0, 0.0),
            Vec3::new(-6.0, 0.0, 0.0),
        ]);

        // The diagonal at (4,4,0) is closer overall, but the same-row
        // neighbor wins because off-axis distance is penalized.
        assert_eq!(
            targets.nearest_in_direction(Vec3::ZERO, Vec3::X, 1.5, |_| true),
            Some(Vec3::new(6.0, 0.0, 0.0))
        );
        // Behind the origin along +X only (-6,0,0) and the origin itself sit
        // below the advance threshold; both are excluded.
        assert_eq!(
            targets.nearest_in_direction(Vec3::new(12.0, 0.0, 0.0), Vec3::X, 1.5, |_| true),
            None
        );
        assert_eq!(
            targets.nearest_in_direction(Vec3::ZERO, Vec3::ZERO, 1.5, |_| true),
            None
        );
        // A filtered-out best candidate falls through to the next one.
        assert_eq!(
            targets.nearest_in_direction(Vec3::ZERO, Vec3::X, 1.5, |position| position.x > 6.0),
            Some(Vec3::new(12.0, 0.0, 0.0))
        );
    }

    #[test]
    fn pill_node_uses_fixed_pixel_radius_and_clips_overflow() {
        let (node, ..) = pill_node(300.0, ViewerUiPanel::ControlPanelPill);
        assert_eq!(
            node.border_radius,
            BorderRadius::all(Val::Px(PILL_CORNER_RADIUS))
        );
        assert_eq!(node.overflow, Overflow::clip());
        let (expanded, _) = expanded_panel(ViewerUiPanel::ControlPanelExpanded);
        assert_eq!(expanded.overflow, Overflow::clip_x());
        assert_eq!(expanded.min_width, Val::Px(0.0));
    }

    #[test]
    fn truncate_middle_label_keeps_prefix_and_extension_within_limit() {
        assert_eq!(truncate_middle_label("clip.mp4", 30), "clip.mp4");
        let sha_png = "01a32b3f4cb9b492c8a4945a24c1138335239a3155f6ebb5d4bacba1e5d5b3ca.png";
        let shortened = truncate_middle_label(sha_png, 30);
        assert_eq!(shortened.chars().count(), 30);
        assert!(shortened.starts_with("01a32b3f4cb9b"));
        assert!(shortened.ends_with(".png"));
        assert!(shortened.contains("..."));
        assert_eq!(truncate_middle_label("abcdef", 3), "abc");
    }

    #[test]
    fn modal_global_z_index_hierarchy_keeps_plugins_under_all_modals() {
        let mut world = World::new();
        {
            let mut commands = world.commands();
            spawn_viewer_ui(&mut commands);
        }
        world.flush();

        let hud_panels = world
            .query_filtered::<Entity, With<HudPanels>>()
            .single(&world)
            .expect("HudPanels exists");
        let (plugin_layer, plugin_parent, plugin_z) = world
            .query_filtered::<(Entity, &ChildOf, &GlobalZIndex), With<PluginHudLayer>>()
            .single(&world)
            .expect("PluginHudLayer exists");
        assert_eq!(plugin_parent.parent(), hud_panels);
        assert_eq!(plugin_z.0, PLUGIN_HUD_Z_INDEX);
        assert_eq!(plugin_z.0, 0);
        let _ = plugin_layer;

        let mut pause_z = None;
        let mut start_z = None;
        let mut combo_z = None;
        for (panel, z) in world
            .query::<(&ViewerUiPanel, &GlobalZIndex)>()
            .iter(&world)
        {
            match panel {
                ViewerUiPanel::PauseOverlay => pause_z = Some(z.0),
                ViewerUiPanel::StartOverlay => start_z = Some(z.0),
                ViewerUiPanel::MenuCombobox => combo_z = Some(z.0),
                _ => {}
            }
        }
        let scrim_z = world
            .query_filtered::<&GlobalZIndex, With<choice_control::ComboScrim>>()
            .single(&world)
            .expect("ComboScrim")
            .0;
        let tip_z = world
            .query_filtered::<&GlobalZIndex, With<choice_control::ComboTip>>()
            .single(&world)
            .expect("ComboTip")
            .0;
        let dock_menu_cap_z = world
            .query::<(&DockCap, &GlobalZIndex)>()
            .iter(&world)
            .find_map(|(cap, z)| matches!(cap, DockCap::Menu).then_some(z.0));
        assert_eq!(pause_z, Some(50));
        assert_eq!(start_z, Some(51));
        assert_eq!(dock_menu_cap_z, Some(52));
        assert_eq!(scrim_z, 59);
        assert_eq!(combo_z, Some(60));
        assert_eq!(tip_z, 61);
        assert!(tip_z < 100, "strictly below ContextMenu (100)");
    }

    #[test]
    fn ui_input_capture_honors_pointer_over_plugin_surface() {
        let capture = UiInputCapture {
            pointer_over_plugin_surface: true,
            ..default()
        };
        assert!(capture.pointer_taken());
        assert!(capture.wants_pointer());
        assert!(capture.blocks_world_clicks());
    }

    #[test]
    fn settings_font_combobox_opens_picks_and_restyles_text_live() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()))
            .init_asset::<Font>()
            .init_resource::<hud_style::HudTheme>()
            .init_resource::<FontSettings>()
            .init_resource::<MenuCombobox>()
            .add_systems(
                Update,
                (
                    handle_font_settings_buttons,
                    hud_style::sync_font_settings,
                    update_font_settings_ui,
                )
                    .chain(),
            );
        hud_style::add_embedded_fonts(&mut app);

        let open_btn = app
            .world_mut()
            .spawn((
                Button,
                Interaction::None,
                hud_style::HudKey::raised(),
                ViewerUiButton::SettingsFontOpen,
            ))
            .id();
        let opt_row1 = app
            .world_mut()
            .spawn((
                Button,
                Interaction::None,
                ViewerUiButton::MenuComboOption(1),
            ))
            .id();
        let value_text = app
            .world_mut()
            .spawn((Text::default(), ViewerUiText::SettingsFontValue))
            .id();

        app.update();
        assert_eq!(
            app.world().get::<Text>(value_text).unwrap().0,
            "Default (Inter)"
        );

        // Clicking SettingsFontOpen opens the shared combobox for SettingsFont.
        *app.world_mut().get_mut::<Interaction>(open_btn).unwrap() = Interaction::Pressed;
        app.update();
        *app.world_mut().get_mut::<Interaction>(open_btn).unwrap() = Interaction::None;
        assert_eq!(
            app.world().resource::<MenuCombobox>().owner(),
            Some(ComboOwner::SettingsFont)
        );
        assert!(
            app.world()
                .get::<hud_style::HudKey>(open_btn)
                .unwrap()
                .selected
        );

        // Clicking row 1 ("Geist") applies FontSettings and updates HudFonts.
        *app.world_mut().get_mut::<Interaction>(opt_row1).unwrap() = Interaction::Pressed;
        app.update();
        assert_eq!(
            app.world().resource::<FontSettings>().family.as_deref(),
            Some("Geist")
        );
        assert_eq!(app.world().resource::<MenuCombobox>().owner(), None);
        assert_eq!(app.world().get::<Text>(value_text).unwrap().0, "Geist");
        let theme = app.world().resource::<hud_style::HudTheme>();
        let fonts = app.world().resource::<hud_style::HudFonts>();
        assert_eq!(
            fonts.text_font(theme, hud_style::TextRole::Body).font,
            hud_style::GEIST
        );
        assert_eq!(
            fonts.text_font(theme, hud_style::TextRole::Label).font,
            hud_style::GEIST_MONO
        );
    }

    #[test]
    fn mid_atlas_stat_and_billboards_summary_reflect_three_tier_coverage() {
        let mut controls = BillboardControls::new(6144, 0);
        controls.billboards_pill_expanded = true;
        let mut app = App::new();
        app.insert_resource(BillboardFacingSettings::default())
            .insert_resource(controls)
            .insert_resource(BillboardStats {
                entity_count: 500,
                loaded: 40,
                mid_tiled: 120,
                base_tiled: 200,
                unique_covered: 260,
                ..default()
            })
            .add_systems(Startup, |mut commands: Commands| {
                spawn_viewer_ui(&mut commands);
            })
            .add_systems(Update, update_billboard_text);

        app.update();

        let read_summary = |world: &mut World| -> String {
            world
                .query::<(&ViewerUiText, &Text)>()
                .iter(world)
                .find_map(|(kind, text)| {
                    matches!(kind, ViewerUiText::BillboardsSummary).then(|| text.0.clone())
                })
                .expect("BillboardsSummary exists")
        };
        let read_stat = |world: &mut World, target: fn(&BillboardStat) -> bool| -> String {
            world
                .query::<(&BillboardStat, &Text)>()
                .iter(world)
                .find_map(|(stat, text)| target(stat).then(|| text.0.clone()))
                .expect("BillboardStat exists")
        };

        assert_eq!(
            read_stat(app.world_mut(), |s| matches!(s, BillboardStat::Loaded)),
            "40"
        );
        assert_eq!(
            read_stat(app.world_mut(), |s| matches!(s, BillboardStat::MidTiles)),
            "120"
        );
        assert_eq!(
            read_stat(app.world_mut(), |s| matches!(s, BillboardStat::BaseTiles)),
            "200"
        );
        assert_eq!(read_summary(app.world_mut()), "Billboards   260/500  ");

        // Fallback when `unique_covered == 0` (e.g. partial test fixtures):
        // falls back to `max(loaded, mid_tiled, base_tiled)`.
        {
            let mut stats = app.world_mut().resource_mut::<BillboardStats>();
            stats.loaded = 15;
            stats.mid_tiled = 80;
            stats.base_tiled = 50;
            stats.unique_covered = 0;
        }
        app.update();
        assert_eq!(
            read_stat(app.world_mut(), |s| matches!(s, BillboardStat::MidTiles)),
            "80"
        );
        assert_eq!(read_summary(app.world_mut()), "Billboards    80/500  ");
    }

    #[test]
    fn steady_state_flight_dirties_zero_hidden_ui_and_transitions_stay_fresh() {
        use std::time::Duration;

        use crate::hud_chrome::{CruiseMeter, HudInk, Readout};
        use crate::hud_style::{
            ControlMaterial, DotMatrix, DotMatrixMaterial, HudStylePlugin, HudTheme, MatrixFill,
            StatusLamp,
        };
        use bevy::asset::{AssetEvent, AssetPlugin};
        use bevy::camera::visibility::VisibilityPlugin;
        use bevy::camera::{ComputedCameraValues, RenderTargetInfo, Viewport};
        use bevy::input::InputPlugin;
        use bevy::text::TextPlugin;
        use bevy::time::TimeUpdateStrategy;
        use bevy::ui::UiPlugin;
        use spatial_api::{CrawlBudget, CrawlUsage, DiscoveryJob};

        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            AssetPlugin::default(),
            InputPlugin,
            TransformPlugin,
            VisibilityPlugin,
            TextPlugin,
            UiPlugin,
            bevy::picking::PickingPlugin,
            bevy::picking::InteractionPlugin,
        ))
        .init_asset::<Mesh>()
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO))
        .init_asset::<Shader>()
        .init_asset::<Image>()
        .init_asset::<TextureAtlasLayout>()
        .add_plugins((
            HudStylePlugin {
                user_theme_path: None,
            },
            MenuStylePlugin,
            HudFramePlugin,
            discovery_panel::DiscoverPanelPlugin,
        ))
        .insert_resource(NavigationSettings::new(10.0, 10.0))
        .init_resource::<ControlPanelState>()
        .init_resource::<BillboardFacingSettings>()
        .insert_resource(BillboardControls::new(6144, 0))
        .init_resource::<BillboardStats>()
        .init_resource::<FolderControls>()
        .init_resource::<EditControls>()
        .init_resource::<SearchControls>()
        .init_resource::<ScoreHudState>()
        .init_resource::<SessionHudState>()
        .init_resource::<DebugSettings>()
        .init_resource::<DistanceLegend>()
        .init_resource::<BenchmarkControls>()
        .init_resource::<PerformanceMetrics>()
        .init_resource::<PauseMenuState>()
        .init_resource::<RenderResolutionSettings>()
        .init_resource::<AudioSettings>()
        .init_resource::<PlaybackSettings>()
        .init_resource::<ViewSettings>()
        .init_resource::<DownloadSettings>()
        .init_resource::<AnimationSettings>()
        .init_resource::<ExperimentalSettings>()
        .init_resource::<StartMenuState>()
        .init_resource::<SourcesForm>()
        .init_resource::<WindowPicker>()
        .init_resource::<WindowKeyboardFocus>()
        .init_resource::<PluginsPanel>()
        .init_resource::<TextEntry>()
        .init_resource::<MenuCombobox>()
        .init_resource::<DiscoverComboState>()
        .init_resource::<ControlBindings>()
        .init_resource::<ControlInputState>()
        .init_resource::<TypingFocus>()
        .init_resource::<BindingEditor>()
        .init_resource::<ControlsSheetState>()
        .init_resource::<HudVisibility>()
        .init_resource::<SelectionBox>()
        .init_resource::<ViewerNotices>()
        .init_resource::<UiInputCapture>()
        .add_systems(Startup, |mut commands: Commands| {
            spawn_viewer_ui(&mut commands);
        })
        .add_systems(
            Update,
            (
                update_ui_input_capture,
                update_navigation_text,
                update_control_text,
                update_billboard_text,
                update_folder_text,
                update_search_text,
                update_score_hud,
                update_session_hud,
                update_debug_text,
                update_performance_text,
                update_resolution_text,
                update_audio_text,
                update_animation_text,
                update_experimental_text,
                update_start_text,
                update_window_picker_text,
                update_plugins_text,
                update_viewer_notices,
                update_distance_legend,
            )
                .chain(),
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
                update_plugins_panels,
                update_perf_graph_bars,
                update_rename_prompt,
                update_controls_sheet,
                update_hud_panels,
                update_selection_box,
                choice_control::update_menu_combobox,
                scroll_experimental_screen,
            )
                .chain(),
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
                update_plugins_button_colors,
            )
                .chain(),
        );

        let size = UVec2::new(1280, 720);
        app.world_mut().spawn((
            bevy::window::Window {
                resolution: bevy::window::WindowResolution::new(size.x, size.y),
                ..default()
            },
            bevy::window::PrimaryWindow,
        ));

        let step_ms = |app: &mut App, ms: u64| {
            *app.world_mut().resource_mut::<TimeUpdateStrategy>() =
                TimeUpdateStrategy::ManualDuration(Duration::from_millis(ms));
            app.update();
        };

        // Give the spawned UI camera a viewport so UiPlugin lays out nodes.
        step_ms(&mut app, 0);
        {
            let mut q = app
                .world_mut()
                .query_filtered::<&mut Camera, With<Camera2d>>();
            for mut cam in q.iter_mut(app.world_mut()) {
                cam.computed = ComputedCameraValues {
                    target_info: Some(RenderTargetInfo {
                        physical_size: size,
                        scale_factor: 1.0,
                    }),
                    ..default()
                };
                cam.viewport = Some(Viewport {
                    physical_size: size,
                    ..default()
                });
            }
        }

        // Start a live pulsing Discover job, open Discover so the header lamp
        // becomes lit + LivePulse with a live ControlMaterial, then close it.
        {
            let mut panel = app.world_mut().resource_mut::<discovery_panel::Panel>();
            panel.pools.job = Some(DiscoveryJob {
                task_id: "job-1".into(),
                usage: CrawlUsage::default(),
                budget: CrawlBudget::default(),
                elapsed_ms: 500,
                staged: 12,
                skipped: 0,
                message: "Searching".into(),
                finished: false,
                cancelled: false,
                error: None,
                pools: Vec::new(),
            });
            app.world_mut()
                .resource_mut::<PauseMenuState>()
                .open_discovery();
        }
        step_ms(&mut app, 0);
        step_ms(&mut app, 100);

        // Confirm the Discover job lamp actually became lit with a ControlMaterial while open.
        let read_discover_lamp = |world: &mut World| -> (f32, BoxShadow) {
            let mut q = world.query_filtered::<(
                &StatusLamp,
                &MaterialNode<ControlMaterial>,
                &BoxShadow,
            ), With<discovery_panel::DiscoverHeaderJobLamp>>();
            let (lamp, mat_node, shadow) = q
                .iter(world)
                .next()
                .expect("DiscoverHeaderJobLamp with ControlMaterial and BoxShadow exists");
            assert!(lamp.lit, "expected DiscoverHeaderJobLamp to be lit");
            let mat = world
                .resource::<Assets<ControlMaterial>>()
                .get(mat_node.id())
                .expect("ControlMaterial asset exists");
            (mat.uniform.params.y, shadow.clone())
        };
        let (lamp_opacity_while_open, _) = read_discover_lamp(app.world_mut());
        assert!(
            lamp_opacity_while_open < 1.0,
            "expected open Discover job lamp to pulse (< 1.0), got {lamp_opacity_while_open}"
        );

        // Close Discover back into 3D flight and settle for 3 frames.
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .close_discovery();
        for _ in 0..3 {
            app.world_mut()
                .resource_mut::<PerformanceMetrics>()
                .sample(0.016);
            step_ms(&mut app, 16);
        }

        // Helper: true when `entity` or any ancestor is hidden via Display::None
        // or Visibility::Hidden.
        let is_hidden = |world: &World, mut entity: Entity| -> bool {
            loop {
                if world
                    .get::<Node>(entity)
                    .is_some_and(|node| node.display == Display::None)
                {
                    return true;
                }
                if world
                    .get::<Visibility>(entity)
                    .is_some_and(|vis| *vis == Visibility::Hidden)
                {
                    return true;
                }
                let Some(parent) = world.get::<ChildOf>(entity) else {
                    return false;
                };
                entity = parent.parent();
            }
        };

        let mut control_ev_reader = app
            .world()
            .resource::<Messages<AssetEvent<ControlMaterial>>>()
            .get_cursor();
        let mut dot_ev_reader = app
            .world()
            .resource::<Messages<AssetEvent<DotMatrixMaterial>>>()
            .get_cursor();
        // Drain warmup events.
        let _ = control_ev_reader
            .read(
                app.world()
                    .resource::<Messages<AssetEvent<ControlMaterial>>>(),
            )
            .count();
        let _ = dot_ev_reader
            .read(
                app.world()
                    .resource::<Messages<AssetEvent<DotMatrixMaterial>>>(),
            )
            .count();

        let baseline_tick = app.world().read_change_tick();
        let (lamp_opacity_settled, lamp_shadow_settled) = read_discover_lamp(app.world_mut());

        // Steady-state 3D flight frame:
        // - Real time advances 50ms (< 200ms FPS throttle) while PerformanceMetrics samples,
        // - BillboardStats updates while Billboards drawer is collapsed,
        // - RenderResolutionSettings changes while Settings screen is closed,
        // - Discover job is STILL running (lit + LivePulse) while Discover is closed.
        let fps_before_throttle = app
            .world_mut()
            .query::<(&Readout, &Text)>()
            .iter(app.world())
            .find_map(|(kind, text)| matches!(kind, Readout::Fps).then(|| text.0.clone()))
            .expect("Readout::Fps exists");
        {
            let mut perf = app.world_mut().resource_mut::<PerformanceMetrics>();
            perf.sample(0.012);
            perf.fps = 199.0;
        }
        {
            let mut stats = app.world_mut().resource_mut::<BillboardStats>();
            stats.entity_count = 8011;
            stats.loaded = 64;
            stats.mid_tiled = 240;
            stats.base_tiled = 1200;
            stats.unique_covered = 1504;
        }
        app.world_mut()
            .resource_mut::<RenderResolutionSettings>()
            .set_scale(0.75);
        step_ms(&mut app, 50);

        let (lamp_opacity_closed, lamp_shadow_closed) = read_discover_lamp(app.world_mut());
        assert_eq!(
            lamp_opacity_closed, lamp_opacity_settled,
            "closed Discover job lamp ControlMaterial pulse uniform must stay frozen"
        );
        assert_eq!(
            lamp_shadow_closed, lamp_shadow_settled,
            "closed Discover job lamp BoxShadow must stay frozen"
        );

        let fps_during_throttle = app
            .world_mut()
            .query::<(&Readout, &Text)>()
            .iter(app.world())
            .find_map(|(kind, text)| matches!(kind, Readout::Fps).then(|| text.0.clone()))
            .expect("Readout::Fps exists");
        assert_eq!(
            fps_during_throttle, fps_before_throttle,
            "Readout::Fps must throttle text reshaping within the 200ms window"
        );

        let this_run = app.world().read_change_tick();
        let mut dirty_hidden_texts = Vec::new();
        {
            let mut q = app.world_mut().query::<(Entity, Ref<Text>)>();
            for (entity, text) in q.iter(app.world()) {
                if text.last_changed().is_newer_than(baseline_tick, this_run)
                    && is_hidden(app.world(), entity)
                {
                    dirty_hidden_texts.push((entity, text.0.clone()));
                }
            }
        }
        let mut dirty_hidden_nodes = Vec::new();
        {
            let mut q = app.world_mut().query::<(Entity, Ref<Node>)>();
            for (entity, node) in q.iter(app.world()) {
                if node.last_changed().is_newer_than(baseline_tick, this_run)
                    && is_hidden(app.world(), entity)
                {
                    dirty_hidden_nodes.push(entity);
                }
            }
        }
        let mut dirty_hidden_matrices = Vec::new();
        {
            let mut q = app.world_mut().query::<(Entity, Ref<DotMatrix>)>();
            for (entity, matrix) in q.iter(app.world()) {
                if matrix.last_changed().is_newer_than(baseline_tick, this_run)
                    && is_hidden(app.world(), entity)
                {
                    dirty_hidden_matrices.push(entity);
                }
            }
        }
        let modified_control_mats = control_ev_reader
            .read(
                app.world()
                    .resource::<Messages<AssetEvent<ControlMaterial>>>(),
            )
            .filter(|ev| matches!(ev, AssetEvent::Modified { .. }))
            .count();
        let modified_dot_mats = dot_ev_reader
            .read(
                app.world()
                    .resource::<Messages<AssetEvent<DotMatrixMaterial>>>(),
            )
            .filter(|ev| matches!(ev, AssetEvent::Modified { .. }))
            .count();

        assert!(
            dirty_hidden_texts.is_empty(),
            "steady-state flight must dirty 0 hidden Texts, got: {dirty_hidden_texts:?}"
        );
        assert!(
            dirty_hidden_nodes.is_empty(),
            "steady-state flight must dirty 0 hidden Nodes, got: {dirty_hidden_nodes:?}"
        );
        assert!(
            dirty_hidden_matrices.is_empty(),
            "steady-state flight must dirty 0 hidden DotMatrix widgets, got: {dirty_hidden_matrices:?}"
        );
        assert_eq!(
            modified_control_mats, 0,
            "closed Discover pulsing lamp must emit 0 ControlMaterial::Modified events"
        );
        assert_eq!(
            modified_dot_mats, 0,
            "collapsed perf graphs must emit 0 DotMatrixMaterial::Modified events"
        );

        // Visible flight HUD must still update speed, cruise meter, and FPS (once >= 200ms).
        {
            let mut nav = app.world_mut().resource_mut::<NavigationSettings>();
            nav.status.effective_speed = 42.5;
            nav.status.cruise_pressure = 0.75;
        }
        app.world_mut().resource_mut::<PerformanceMetrics>().fps = 240.0;
        step_ms(&mut app, 250);

        let speed_text = app
            .world_mut()
            .query::<(&Readout, &Text)>()
            .iter(app.world())
            .find_map(|(kind, text)| matches!(kind, Readout::Speed).then(|| text.0.clone()))
            .expect("Readout::Speed exists");
        let fps_text = app
            .world_mut()
            .query::<(&Readout, &Text)>()
            .iter(app.world())
            .find_map(|(kind, text)| matches!(kind, Readout::Fps).then(|| text.0.clone()))
            .expect("Readout::Fps exists");
        let meter_fraction = app
            .world_mut()
            .query_filtered::<&DotMatrix, With<CruiseMeter>>()
            .single(app.world())
            .map(|matrix| match matrix.fill {
                MatrixFill::Fraction { fraction, .. } => fraction,
                MatrixFill::Levels(_) => panic!("CruiseMeter uses fraction fill"),
            })
            .expect("CruiseMeter exists");
        assert_eq!(speed_text, "42.5");
        assert_eq!(fps_text, "240");
        assert!((meter_fraction - 0.75).abs() < 1e-4);

        // Transition edge (closed -> open): opening Billboards drawer populates updated
        // stats on frame 1 (zero 1-frame stale text), and closing hides it cleanly.
        app.world_mut()
            .resource_mut::<BillboardControls>()
            .billboards_pill_expanded = true;
        app.update();
        let loaded_text = app
            .world_mut()
            .query::<(&BillboardStat, &Text)>()
            .iter(app.world())
            .find_map(|(stat, text)| matches!(stat, BillboardStat::Loaded).then(|| text.0.clone()))
            .expect("BillboardStat::Loaded exists");
        assert_eq!(loaded_text, "64");
        app.world_mut()
            .resource_mut::<BillboardControls>()
            .billboards_pill_expanded = false;
        app.update();
        let billboards_hidden = app
            .world_mut()
            .query::<(&ViewerUiPanel, &Node)>()
            .iter(app.world())
            .any(|(panel, node)| {
                matches!(panel, ViewerUiPanel::BillboardsExpanded) && node.display == Display::None
            });
        assert!(billboards_hidden);

        // Transition edge (closed -> open -> closed): opening Performance drawer populates
        // PerformanceDetails and PerfGraph bars on frame 1, and closing hides it cleanly.
        app.world_mut()
            .resource_mut::<PerformanceMetrics>()
            .metrics_pill_expanded = true;
        app.update();
        let perf_details = app
            .world_mut()
            .query::<(&ViewerUiText, &Text)>()
            .iter(app.world())
            .find_map(|(kind, text)| {
                matches!(kind, ViewerUiText::PerformanceDetails).then(|| text.0.clone())
            })
            .expect("PerformanceDetails exists");
        assert!(
            perf_details.contains("240.0 fps"),
            "PerformanceDetails must populate fresh text on frame 1 of opening, got: {perf_details:?}"
        );
        let perf_graph_populated = app
            .world_mut()
            .query::<(&PerfGraph, &DotMatrix)>()
            .iter(app.world())
            .any(|(graph, matrix)| {
                matches!(graph, PerfGraph::Time)
                    && matches!(&matrix.fill, MatrixFill::Levels(levels) if levels.iter().any(|c| c.level > 0.0))
            });
        assert!(
            perf_graph_populated,
            "PerfGraph::Time must populate fresh levels on frame 1 of opening"
        );
        app.world_mut()
            .resource_mut::<PerformanceMetrics>()
            .metrics_pill_expanded = false;
        app.update();
        let perf_hidden = app
            .world_mut()
            .query::<(&ViewerUiPanel, &Node)>()
            .iter(app.world())
            .any(|(panel, node)| {
                matches!(panel, ViewerUiPanel::PerformanceExpanded) && node.display == Display::None
            });
        assert!(perf_hidden);

        // Display::None alone still walks the entire menu hierarchy for
        // layout, clipping and hit testing on every flight frame.
        let settings = app
            .world_mut()
            .query::<(Entity, &ViewerUiPanel)>()
            .iter(app.world())
            .find_map(|(entity, kind)| {
                matches!(kind, ViewerUiPanel::PauseSettings).then_some(entity)
            })
            .unwrap();
        let in_stack = |app: &App, entity| {
            app.world()
                .resource::<bevy::ui::UiStack>()
                .uinodes
                .contains(&entity)
        };
        assert!(
            !in_stack(&app, settings),
            "closed Settings still in the UI stack"
        );
        let sources = app
            .world_mut()
            .query_filtered::<(Entity, &ViewerUiPanel), Without<GlobalZIndex>>()
            .iter(app.world())
            .find_map(|(entity, kind)| {
                matches!(kind, ViewerUiPanel::StartOverlay).then_some(entity)
            })
            .unwrap();
        assert!(!in_stack(&app, sources));
        // Dynamic content can arrive while the panel is closed. It must
        // participate in layout on the very first frame after reopening.
        let new_child = app
            .world_mut()
            .spawn((
                Node {
                    position_type: PositionType::Absolute,
                    width: Val::Px(17.0),
                    height: Val::Px(13.0),
                    ..default()
                },
                ChildOf(settings),
            ))
            .id();
        app.update();
        app.update();
        assert!(!in_stack(&app, new_child));
        let inherited = |app: &App| {
            app.world()
                .get::<InheritedVisibility>(new_child)
                .unwrap()
                .get()
        };
        assert!(!inherited(&app));

        // Transition edge (closed -> open): opening Settings immediately displays the
        // 75% render scale that changed while Settings was closed.
        {
            let mut pause = app.world_mut().resource_mut::<PauseMenuState>();
            pause.paused = true;
            pause.screen = PauseScreen::Settings;
        }
        app.update();
        let res_text = app
            .world_mut()
            .query::<(&ViewerUiText, &Text)>()
            .iter(app.world())
            .find_map(|(kind, text)| {
                matches!(kind, ViewerUiText::ResolutionSummary).then(|| text.0.clone())
            })
            .expect("ResolutionSummary exists");
        assert_eq!(res_text, "Render scale  75%");
        assert!(in_stack(&app, settings) && in_stack(&app, new_child));
        assert!(inherited(&app));
        assert_eq!(
            app.world().get::<ComputedNode>(new_child).unwrap().size(),
            Vec2::new(17.0, 13.0)
        );
        app.world_mut().resource_mut::<PauseMenuState>().paused = false;
        app.update();
        assert_eq!(
            app.world().get::<ComputedNode>(new_child).unwrap().size(),
            Vec2::ZERO
        );
        app.update();
        assert!(!in_stack(&app, new_child));
        assert!(!inherited(&app));
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_catalog_options_screen();
        app.update();
        assert!(in_stack(&app, sources));
        assert!(
            app.world()
                .get::<ComputedNode>(sources)
                .unwrap()
                .size()
                .min_element()
                > 0.0
        );
        app.world_mut().resource_mut::<PauseMenuState>().paused = false;
        app.update();
        app.update();
        assert!(!in_stack(&app, sources));

        // Transition edge (closed -> open): reopening Discover resumes live lamp pulse
        // on the Discover job lamp's own ControlMaterial uniform (`params.y`) AND BoxShadow.
        let _ = control_ev_reader
            .read(
                app.world()
                    .resource::<Messages<AssetEvent<ControlMaterial>>>(),
            )
            .count();
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        step_ms(&mut app, 120);
        let (lamp_opacity_reopen_1, lamp_shadow_reopen_1) = read_discover_lamp(app.world_mut());
        step_ms(&mut app, 250);
        let (lamp_opacity_reopen_2, lamp_shadow_reopen_2) = read_discover_lamp(app.world_mut());
        let reopened_control_mats = control_ev_reader
            .read(
                app.world()
                    .resource::<Messages<AssetEvent<ControlMaterial>>>(),
            )
            .filter(|ev| matches!(ev, AssetEvent::Modified { .. }))
            .count();
        assert!(
            reopened_control_mats > 0,
            "reopening Discover must resume live status lamp animation immediately"
        );
        assert!(
            (lamp_opacity_reopen_2 - lamp_opacity_reopen_1).abs() > 1e-3,
            "Discover job lamp ControlMaterial params.y must pulse across manual time steps ({lamp_opacity_reopen_1} -> {lamp_opacity_reopen_2})"
        );
        assert_ne!(
            lamp_shadow_reopen_2, lamp_shadow_reopen_1,
            "Discover job lamp BoxShadow glow must pulse across manual time steps"
        );
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .close_discovery();
        step_ms(&mut app, 16);

        // Live HudTheme change must propagate through style_ink immediately.
        let original_primary = app.world().resource::<HudTheme>().ink.primary;
        let next_primary = spatial_theme::Rgba::new(0.25, 0.85, 0.45, 1.0);
        assert_ne!(original_primary, next_primary);
        let mut alt_theme = spatial_theme::Theme::default();
        alt_theme.ink.primary = next_primary;
        *app.world_mut().resource_mut::<HudTheme>() = HudTheme(alt_theme);
        step_ms(&mut app, 16);
        let expected_color = crate::hud_style::ui_color(next_primary);
        let updated_primary_ink = app
            .world_mut()
            .query_filtered::<&TextColor, With<HudInk>>()
            .iter(app.world())
            .any(|color| color.0 == expected_color);
        assert!(
            updated_primary_ink,
            "live HudTheme change must propagate to HudInk TextColor immediately"
        );
    }

    /// Labels measured during the last frame, with the change tick from just
    /// before Bevy's measuring systems ran.
    #[derive(Resource)]
    struct MeasuredLabels {
        before: bevy::ecs::change_detection::Tick,
        entities: Vec<Entity>,
    }

    /// The viewer UI laid out by Bevy with every menu closed.
    fn closed_menus_app(scale_factor: f32) -> App {
        use bevy::camera::visibility::VisibilityPlugin;
        use bevy::ecs::{change_detection::Tick, system::SystemChangeTick};
        use bevy::ui::{ContentSize, UiPlugin, UiSystems};

        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            AssetPlugin::default(),
            bevy::input::InputPlugin,
            TransformPlugin,
            VisibilityPlugin,
            bevy::text::TextPlugin,
            UiPlugin,
            bevy::picking::PickingPlugin,
            bevy::picking::InteractionPlugin,
        ))
        .init_asset::<Mesh>()
        .init_asset::<Shader>()
        .init_asset::<Image>()
        .init_asset::<TextureAtlasLayout>()
        .add_plugins((
            hud_style::HudStylePlugin {
                user_theme_path: None,
            },
            MenuStylePlugin,
            HudFramePlugin,
        ))
        .insert_resource(NavigationSettings::new(10.0, 10.0))
        .insert_resource(MeasuredLabels {
            before: Tick::new(0),
            entities: Vec::new(),
        })
        .init_resource::<PerformanceMetrics>()
        .init_resource::<PauseMenuState>()
        .init_resource::<RenderResolutionSettings>()
        .init_resource::<AudioSettings>()
        .add_systems(Startup, |mut commands: Commands| {
            spawn_viewer_ui(&mut commands);
        })
        .add_systems(Update, update_pause_panels)
        .add_systems(
            PostUpdate,
            (
                (|tick: SystemChangeTick, mut measured: ResMut<MeasuredLabels>| {
                    measured.before = tick.this_run();
                })
                .after(UiSystems::Propagate)
                .before(UiSystems::Content),
                (|tick: SystemChangeTick,
                  labels: Query<(Entity, Ref<ContentSize>), With<Text>>,
                  mut measured: ResMut<MeasuredLabels>| {
                    let before = measured.before;
                    measured.entities = labels
                        .iter()
                        .filter(|(_, size)| {
                            size.last_changed().is_newer_than(before, tick.this_run())
                        })
                        .map(|(entity, _)| entity)
                        .collect();
                })
                .after(UiSystems::Content)
                .before(UiSystems::Layout),
            ),
        );
        app.world_mut().spawn((
            Window {
                resolution: (2560, 1440).into(),
                ..default()
            },
            bevy::window::PrimaryWindow,
        ));
        app.update();
        set_ui_scale_factor(&mut app, scale_factor);
        for _ in 0..8 {
            app.update();
        }
        app
    }

    fn set_ui_scale_factor(app: &mut App, scale_factor: f32) {
        use bevy::camera::{ComputedCameraValues, RenderTargetInfo};

        let mut cameras = app
            .world_mut()
            .query_filtered::<&mut Camera, With<Camera2d>>();
        for mut camera in cameras.iter_mut(app.world_mut()) {
            camera.computed = ComputedCameraValues {
                target_info: Some(RenderTargetInfo {
                    physical_size: UVec2::new(2560, 1440),
                    scale_factor,
                }),
                ..default()
            };
        }
    }

    #[test]
    fn closed_menu_labels_are_measured_once_per_display_scale() {
        use bevy::text::TextLayoutInfo;

        let labels_in_closed_menus = |app: &mut App| -> Vec<Entity> {
            let world = app.world_mut();
            let mut labels = world.query_filtered::<Entity, With<Text>>();
            let labels: Vec<_> = labels.iter(world).collect();
            let mut parents = world.query::<&ChildOf>();
            let mut closed = world.query_filtered::<(), With<ClosedMenu>>();
            let parents = parents.query(world);
            let closed = closed.query(world);
            labels
                .into_iter()
                .filter(|&label| {
                    parents
                        .iter_ancestors(label)
                        .any(|parent| closed.contains(parent))
                })
                .collect()
        };
        let measured_over_idle_frames = |app: &mut App| -> usize {
            (0..5)
                .map(|_| {
                    app.update();
                    app.world().resource::<MeasuredLabels>().entities.len()
                })
                .sum()
        };

        let mut app = closed_menus_app(1.25);
        let closed = labels_in_closed_menus(&mut app);
        assert!(closed.len() > 100, "only {} closed labels", closed.len());
        assert_eq!(
            measured_over_idle_frames(&mut app),
            0,
            "labels measured again while nothing changed at 1.25 scale"
        );

        // Moving the window to a display with another scale, menus closed.
        set_ui_scale_factor(&mut app, 2.0);
        app.update();
        let measured = &app.world().resource::<MeasuredLabels>().entities;
        assert!(
            closed.iter().all(|label| measured.contains(label)),
            "a closed label kept its size from the old display scale"
        );
        assert_eq!(measured_over_idle_frames(&mut app), 0);

        // The menu opens exactly as it does when the scale never changed.
        let open_menu_labels = |app: &mut App| -> Vec<(String, Vec2, Vec2, f32)> {
            app.world_mut().resource_mut::<PauseMenuState>().paused = true;
            app.update();
            let world = app.world_mut();
            let menu = world
                .query::<(Entity, &ViewerUiPanel)>()
                .iter(world)
                .find_map(|(entity, kind)| {
                    matches!(kind, ViewerUiPanel::PauseMain).then_some(entity)
                })
                .unwrap();
            let mut children = world.query::<&Children>();
            let mut labels = world.query::<(&Text, &ComputedNode, &TextLayoutInfo)>();
            let children = children.query(world);
            let labels = labels.query(world);
            children
                .iter_descendants(menu)
                .filter_map(|entity| labels.get(entity).ok())
                .map(|(text, node, layout)| {
                    (
                        text.0.clone(),
                        node.size(),
                        layout.size,
                        layout.scale_factor,
                    )
                })
                .collect()
        };
        let rescaled = open_menu_labels(&mut app);
        assert!(rescaled
            .iter()
            .any(|(_, size, _, scale)| size.min_element() > 0.0 && *scale == 2.0));
        assert_eq!(rescaled, open_menu_labels(&mut closed_menus_app(2.0)));
    }
}
