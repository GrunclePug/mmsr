use std::f32::consts::FRAC_PI_2;

use bevy::prelude::*;
use bevy::ui::{
    ComputedUiRenderTargetInfo, FocusPolicy, UiGlobalTransform, UiSystems, UiTransform, Val2,
};
use bevy::window::PrimaryWindow;
use spatial_theme::Rgba;

use crate::hover_tip::HoverTip;
use crate::hud_frame::{hud_dock_rect, HUD_DOCK_HEIGHT, HUD_GAP, HUD_INSET};
use crate::hud_style::{
    chassis_drop_shadow, floating_drop_shadow, ui_color, CapButton, Chassis, Corner, DotMatrix,
    EngravedLabel, GrilleSlot, HudAccent, HudFonts, HudIcon, HudKey, HudKeyLabel, HudLayoutSystems,
    HudTheme, HudToggle, LabelInk, TextRole,
};
use crate::session_hud::SessionPillLane;
use crate::{
    display_if, hud_gizmo_rect, hud_safe_frame, Action, BillboardControls, ControlBindings,
    ControlPanelState, DebugSettings, FolderControls, NavigationSettings, PauseMenuState,
    PerformanceMetrics, SearchControls, ViewerUiButton, ViewerUiPanel, ViewerUiText,
};

/// Fits and updates the themed chrome spawned by the viewer UI.
pub struct HudFramePlugin;

/// The camera whose orientation the HUD tracks.
#[derive(Component)]
pub struct HudViewCamera;

/// Duration of the expand/collapse chevron rotation & crossfade, in seconds.
const EXPAND_ARROW_DURATION_SECS: f32 = 0.15;

impl Plugin for HudFramePlugin {
    fn build(&self, app: &mut App) {
        app.init_non_send_resource::<crate::text_edit::TextClipboard>()
            .init_resource::<crate::HudVisibility>()
            .add_systems(
                PostUpdate,
                (
                    sync_menu_layout
                        .before(UiSystems::Stack)
                        .before(bevy::camera::visibility::VisibilitySystems::VisibilityPropagate),
                    crate::hud_frame::sync_panel_scroll_bar::<crate::HudRightColumn>,
                    crate::hud_frame::sync_panel_scroll_bar::<crate::control_panel::ControlPanelBody>,
                    fit_dock,
                    fit_hud_messages,
                    (sync_caps, fit_drawers).chain(),
                    sync_readout,
                    name_icon_buttons.run_if(resource_exists::<ControlBindings>),
                    (sync_expand_arrows, animate_expand_arrows).chain(),
                    crate::control_panel::animate_dropdown_option_marquee,
                    crate::session_hud::fit_session_popover,
                    (crate::session_hud::style_viewer_notices, style_ink).chain(),
                )
                    .before(HudLayoutSystems)
                    .before(UiSystems::Prepare),
            )
            .add_systems(
                PostUpdate,
                (
                    crate::hud_frame::hide_pause_occluded_pills
                        .after(UiSystems::Layout)
                        .before(bevy::camera::visibility::VisibilitySystems::VisibilityPropagate),
                    crate::text_field_view::sync_text_field_views
                        .in_set(HudLayoutSystems)
                        .before(UiSystems::Prepare),
                    crate::text_field_view::sync_text_field_scroll.after(UiSystems::PostLayout),
                    record_measured_scale
                        .after(UiSystems::Content)
                        .before(UiSystems::Layout),
                ),
            )
            .add_systems(
                Update,
                (
                    crate::session_hud::scroll_session_tasks,
                    share_height_with_drawers
                        .run_if(resource_exists::<ControlPanelState>)
                        .run_if(resource_exists::<BillboardControls>)
                        .run_if(resource_exists::<FolderControls>)
                        .run_if(resource_exists::<SearchControls>)
                        .after(crate::handle_control_buttons)
                        .after(crate::handle_billboard_buttons)
                        .after(crate::handle_folder_buttons)
                        .after(crate::handle_search_buttons)
                        .before(crate::update_control_panels),
                    // After this frame's typing and before anything takes the
                    // submits it queues.
                    crate::tick_control_text_idle
                        .run_if(resource_exists::<ControlPanelState>)
                        .after(crate::handle_control_keyboard)
                        .before(crate::rebuild_control_widgets),
                    // Runs after every text-box button handler so a click that
                    // focuses a field also places the caret and tracks double-clicks.
                    crate::text_field_view::handle_text_field_pointer
                        .after(crate::handle_control_buttons)
                        .after(crate::handle_search_buttons)
                        .after(crate::handle_window_picker_buttons)
                        .after(crate::handle_start_menu_buttons)
                        .after(crate::handle_controls_sheet_buttons)
                        .after(crate::plugins_panel::handle_plugins_buttons)
                        .after(crate::plugin_surfaces::handle_plugin_ui_interactions)
                        .after(crate::choice_control::handle_menu_combobox_input),
                ),
            );
    }
}

#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)]
pub struct HudInk {
    role: TextRole,
    source: Ink,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ink {
    Label(LabelInk),
    Readout,
}

impl HudInk {
    pub(crate) fn new(role: TextRole, ink: LabelInk) -> Self {
        Self {
            role,
            source: Ink::Label(ink),
        }
    }

    fn readout(role: TextRole) -> Self {
        Self {
            role,
            source: Ink::Readout,
        }
    }
}

/// An SVG icon seated inside a [`CapButton`]; dims automatically when its
/// parent cap is disabled.
#[derive(Component, Debug, Clone, Copy)]
pub(crate) struct CapIcon;

/// Which collapsible panel or group an [`ExpandArrow`] reflects.
#[derive(Component, Debug, Clone, PartialEq, Eq)]
pub(crate) enum ExpandArrowTarget {
    ControlPanel,
    Navigation,
    Debug,
    ControlGroup(String),
}

/// Animated disclosure chevron: points right when collapsed (`progress = 0.0`)
/// and smoothly rotates 90° downward while brightening when expanded (`1.0`).
#[derive(Component, Debug, Clone, Copy)]
pub(crate) struct ExpandArrow {
    pub expanded: bool,
    pub progress: f32,
    initialized: bool,
}

impl Default for ExpandArrow {
    fn default() -> Self {
        Self {
            expanded: false,
            progress: 0.0,
            initialized: false,
        }
    }
}

pub(crate) fn spawn_expand_arrow(parent: &mut ChildSpawnerCommands, target: ExpandArrowTarget) {
    parent.spawn((
        Node {
            width: Val::Px(12.0),
            height: Val::Px(12.0),
            flex_shrink: 0.0,
            ..default()
        },
        ImageNode::new(HudIcon::ChevronRight.handle()),
        UiTransform::default(),
        ExpandArrow::default(),
        target,
    ));
}

pub(crate) fn spawn_hud_icon(
    parent: &mut ChildSpawnerCommands,
    icon: HudIcon,
    size_px: f32,
    ink: LabelInk,
) {
    parent.spawn((
        Node {
            width: Val::Px(size_px),
            height: Val::Px(size_px),
            flex_shrink: 0.0,
            ..default()
        },
        ImageNode::new(icon.handle()),
        HudInk::new(TextRole::Control, ink),
    ));
}

pub(crate) fn spawn_cap_icon(parent: &mut ChildSpawnerCommands, icon: HudIcon, size_px: f32) {
    parent.spawn((
        Node {
            width: Val::Px(size_px),
            height: Val::Px(size_px),
            flex_shrink: 0.0,
            ..default()
        },
        ImageNode::new(icon.handle()),
        CapIcon,
    ));
}

pub(crate) fn spawn_hud_text(
    parent: &mut ChildSpawnerCommands,
    marker: impl Bundle,
    role: TextRole,
    ink: LabelInk,
) {
    parent.spawn((
        Text::default(),
        TextColor::default(),
        HudInk::new(role, ink),
        marker,
    ));
}

pub(crate) fn spawn_hud_key(
    parent: &mut ChildSpawnerCommands,
    action: ViewerUiButton,
    label: &str,
    key: HudKey,
) -> Entity {
    parent
        .spawn((
            Button,
            Node {
                min_height: Val::Px(26.0),
                padding: UiRect::horizontal(Val::Px(10.0)),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            action,
            key,
        ))
        .with_child((Text::new(label), HudKeyLabel))
        .id()
}

pub(crate) fn spawn_hud_key_row(
    parent: &mut ChildSpawnerCommands,
    actions: &[(ViewerUiButton, &str)],
) {
    parent
        .spawn(Node {
            column_gap: Val::Px(5.0),
            ..default()
        })
        .with_children(|row| {
            for &(action, label) in actions {
                spawn_hud_key(row, action, label, HudKey::raised());
            }
        });
}

pub(crate) fn spawn_hud_toggle(
    parent: &mut ChildSpawnerCommands,
    action: ViewerUiButton,
    mark: ViewerUiText,
    label: &str,
) {
    parent
        .spawn(Node {
            min_height: Val::Px(24.0),
            align_items: AlignItems::Center,
            column_gap: Val::Px(7.0),
            ..default()
        })
        .with_children(|row| {
            row.spawn((
                Button,
                Node {
                    width: Val::Px(28.0),
                    height: Val::Px(18.0),
                    flex_shrink: 0.0,
                    ..default()
                },
                HudToggle::default(),
                action,
                mark,
            ));
            row.spawn((
                Text::new(label),
                TextColor::default(),
                HudInk::new(TextRole::Body, LabelInk::Primary),
            ));
        });
}

type InkShapeQuery<'w, 's> = Query<
    'w,
    's,
    (Ref<'static, HudInk>, &'static mut BackgroundColor),
    (Without<Text>, Without<ImageNode>),
>;

type ChangedCapIconsQuery<'w, 's> =
    Query<'w, 's, (), (With<CapIcon>, Or<(Added<CapIcon>, Changed<ChildOf>)>)>;

#[allow(clippy::too_many_arguments)]
fn style_ink(
    theme: Res<HudTheme>,
    fonts: Res<HudFonts>,
    changed_ink: Query<(), Changed<HudInk>>,
    changed_caps: Query<(), Changed<CapButton>>,
    changed_cap_icons: ChangedCapIconsQuery,
    mut initialized: Local<bool>,
    caps: Query<Ref<CapButton>>,
    mut text: Query<(Ref<HudInk>, &mut TextFont, &mut TextColor)>,
    mut shapes: InkShapeQuery,
    mut icons: Query<(Ref<HudInk>, &mut ImageNode), Without<CapIcon>>,
    mut cap_icons: Query<(&ChildOf, &mut ImageNode), With<CapIcon>>,
) {
    if *initialized
        && !theme.is_changed()
        && !fonts.is_changed()
        && changed_ink.is_empty()
        && changed_caps.is_empty()
        && changed_cap_icons.is_empty()
    {
        return;
    }
    let first_run = !*initialized;
    *initialized = true;

    let color = |spec: &HudInk| {
        ui_color(match spec.source {
            Ink::Label(ink) => ink.color(&theme),
            Ink::Readout => theme.meter.matrix.readout,
        })
    };
    for (spec, mut font, mut ink) in &mut text {
        if first_run || spec.is_changed() || theme.is_changed() || fonts.is_changed() {
            let mut next_font = fonts.text_font(&theme, spec.role);
            if matches!(spec.source, Ink::Readout) {
                next_font.font = fonts.family_or_default(theme.typography.display_family);
            }
            font.set_if_neq(next_font);
            ink.set_if_neq(TextColor(color(&spec)));
        }
    }
    for (spec, mut ink) in &mut shapes {
        if first_run || spec.is_changed() || theme.is_changed() {
            ink.set_if_neq(BackgroundColor(color(&spec)));
        }
    }
    for (spec, mut image) in &mut icons {
        if first_run || spec.is_changed() || theme.is_changed() {
            let next = color(&spec);
            if image.color != next {
                image.color = next;
            }
        }
    }
    let primary = ui_color(theme.ink.primary);
    let disabled = ui_color(theme.ink.disabled);
    for (parent, mut image) in &mut cap_icons {
        let Ok(cap) = caps.get(parent.parent()) else {
            continue;
        };
        if !first_run && !theme.is_changed() && !cap.is_changed() && changed_cap_icons.is_empty() {
            continue;
        }
        let next = if cap.disabled { disabled } else { primary };
        if image.color != next {
            image.color = next;
        }
    }
}

fn sync_expand_arrows(
    control_panel: Option<Res<ControlPanelState>>,
    navigation: Option<Res<NavigationSettings>>,
    debug: Option<Res<DebugSettings>>,
    added: Query<(), Added<ExpandArrowTarget>>,
    mut initialized: Local<bool>,
    mut arrows: Query<(&ExpandArrowTarget, &mut ExpandArrow)>,
) {
    let any_changed = control_panel.as_ref().is_some_and(|r| r.is_changed())
        || navigation.as_ref().is_some_and(|r| r.is_changed())
        || debug.as_ref().is_some_and(|r| r.is_changed());
    if *initialized && !any_changed && added.is_empty() {
        return;
    }
    *initialized = true;

    for (target, mut arrow) in &mut arrows {
        let expanded = match target {
            ExpandArrowTarget::ControlPanel => control_panel
                .as_deref()
                .is_some_and(|state| state.pill_expanded),
            ExpandArrowTarget::Navigation => navigation
                .as_deref()
                .is_some_and(|settings| settings.speed_pill_expanded),
            ExpandArrowTarget::Debug => debug
                .as_deref()
                .is_some_and(|settings| settings.debug_pill_expanded),
            ExpandArrowTarget::ControlGroup(id) => control_panel
                .as_deref()
                .is_some_and(|state| !state.group_collapsed(id)),
        };
        if !arrow.initialized {
            arrow.expanded = expanded;
            arrow.progress = if expanded { 1.0 } else { 0.0 };
            arrow.initialized = true;
        } else if arrow.expanded != expanded {
            arrow.expanded = expanded;
        }
    }
}

fn lerp_rgba(a: Rgba, b: Rgba, t: f32) -> Color {
    let t = t.clamp(0.0, 1.0);
    ui_color(Rgba::new(
        a.0[0] + (b.0[0] - a.0[0]) * t,
        a.0[1] + (b.0[1] - a.0[1]) * t,
        a.0[2] + (b.0[2] - a.0[2]) * t,
        a.0[3] + (b.0[3] - a.0[3]) * t,
    ))
}

fn ease_out_cubic(t: f32) -> f32 {
    let inv = 1.0 - t.clamp(0.0, 1.0);
    1.0 - inv * inv * inv
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn animate_expand_arrows(
    time: Option<Res<Time>>,
    theme: Option<Res<HudTheme>>,
    parents: Query<&ChildOf>,
    changed_parents: Query<(), Changed<ChildOf>>,
    mut removed_parents: RemovedComponents<ChildOf>,
    interactions: Query<&Interaction, With<Button>>,
    changed_interactions: Query<(), (With<Button>, Changed<Interaction>)>,
    mut initialized: Local<bool>,
    mut arrows: Query<(Entity, &mut ExpandArrow, &mut UiTransform, &mut ImageNode)>,
) {
    let first_run = !*initialized;
    *initialized = true;
    let theme_changed = theme.as_ref().is_some_and(|theme| theme.is_changed());
    let interactions_changed = !changed_interactions.is_empty();
    let parents_changed = !changed_parents.is_empty() || removed_parents.read().count() > 0;

    let dt = time.as_deref().map_or(0.0, Time::delta_secs);
    let step = if dt > 0.0 {
        dt / EXPAND_ARROW_DURATION_SECS
    } else {
        0.0
    };
    let (collapsed_ink, expanded_ink) = theme.as_deref().map_or(
        (
            Rgba::new(0.65, 0.67, 0.72, 0.8),
            Rgba::new(0.95, 0.96, 0.98, 1.0),
        ),
        |theme| (theme.ink.secondary.with_alpha(0.75), theme.ink.primary),
    );
    for (entity, mut arrow, mut transform, mut image) in &mut arrows {
        let target = if arrow.expanded { 1.0 } else { 0.0 };
        let animating = arrow.progress != target;
        let stale = first_run
            || animating
            || arrow.is_changed()
            || theme_changed
            || interactions_changed
            || parents_changed;
        if !stale {
            continue;
        }
        if step > 0.0 {
            if arrow.progress < target {
                arrow.progress = (arrow.progress + step).min(target);
            } else if arrow.progress > target {
                arrow.progress = (arrow.progress - step).max(target);
            }
        }
        let eased = ease_out_cubic(arrow.progress);
        let next_rotation = Rot2::radians(eased * FRAC_PI_2);
        if transform.rotation != next_rotation {
            transform.rotation = next_rotation;
        }
        let hovered = parents
            .iter_ancestors(entity)
            .find_map(|ancestor| interactions.get(ancestor).ok())
            .is_some_and(|interaction| *interaction != Interaction::None);
        let tint_t = if hovered {
            (eased + 0.5).min(1.0)
        } else {
            eased
        };
        let next_color = lerp_rgba(collapsed_ink, expanded_ink, tint_t);
        if image.color != next_color {
            image.color = next_color;
        }
    }
}

/// Names the HUD's icon-only buttons in their tips, with the shortcut each
/// has now.
fn name_icon_buttons(
    bindings: Res<ControlBindings>,
    added: Query<(), Added<ViewerUiButton>>,
    mut buttons: Query<(&ViewerUiButton, &mut HoverTip)>,
) {
    if !bindings.is_changed() && added.is_empty() {
        return;
    }
    for (button, mut tip) in &mut buttons {
        let (name, action) = match button {
            ViewerUiButton::UndoArrangement => ("Undo", Some(Action::Undo)),
            ViewerUiButton::RedoArrangement => ("Redo", Some(Action::Redo)),
            ViewerUiButton::TogglePerformancePill => ("Performance details", None),
            _ => continue,
        };
        let shortcut = action.filter(|action| bindings.chords(*action).next().is_some());
        tip.set_if_neq(HoverTip::new(match shortcut {
            Some(action) => format!("{name} ({})", bindings.label(action)),
            None => name.to_owned(),
        }));
    }
}

#[derive(Component)]
pub(crate) enum Readout {
    Speed,
    Fps,
}

fn spawn_readout_text(parent: &mut ChildSpawnerCommands, kind: Readout, ink: HudInk) {
    parent.spawn((
        Text::default(),
        TextFont::default(),
        TextColor::default(),
        ink,
        kind,
    ));
}

pub(crate) const READOUT_WIDTH: f32 = 340.0;

pub(crate) fn spawn_cruise_readout(parent: &mut ChildSpawnerCommands) {
    spawn_readout_text(parent, Readout::Speed, HudInk::readout(TextRole::Display));
    parent
        .spawn(Node {
            flex_direction: FlexDirection::Column,
            ..default()
        })
        .with_children(|units| {
            units.spawn(EngravedLabel::new("u/s").with_ink(LabelInk::Primary));
            units.spawn(EngravedLabel::new("Cruise"));
        });
    parent.spawn((
        Node {
            width: Val::Px(80.0),
            height: Val::Px(20.0),
            ..default()
        },
        DotMatrix::meter(0.0),
        CruiseMeter,
    ));
    spawn_readout_text(parent, Readout::Fps, HudInk::readout(TextRole::Mono));
    parent.spawn(EngravedLabel::new("fps"));
    parent
        .spawn((
            Button,
            ViewerUiButton::TogglePerformancePill,
            cap_seat(32.0),
            CapButton::default(),
            HoverTip::default(),
        ))
        .with_children(|face| spawn_cap_icon(face, HudIcon::Performance, 15.0));
}

const FPS_READOUT_INTERVAL_SECS: f64 = 0.2;

#[allow(clippy::too_many_arguments)]
fn sync_readout(
    navigation: Res<NavigationSettings>,
    performance: Res<PerformanceMetrics>,
    time: Option<Res<Time<Real>>>,
    mut last_fps_update_secs: Local<Option<f64>>,
    mut text: Query<(&Readout, &mut Text)>,
    mut matrices: Query<&mut DotMatrix, With<CruiseMeter>>,
    mut perf_cap: Query<(&ViewerUiButton, &mut CapButton), Without<DockCap>>,
) {
    let now_secs = time.as_deref().map(Time::elapsed_secs_f64);
    let fps_due = match (now_secs, *last_fps_update_secs) {
        (None, _) => true,
        (Some(_), None) => true,
        (Some(now), Some(last)) => now - last >= FPS_READOUT_INTERVAL_SECS || now < last,
    };
    let mut updated_fps = false;
    for (kind, mut shown) in &mut text {
        match kind {
            Readout::Speed => {
                crate::set_text_if_neq(
                    &mut shown,
                    format!("{:.1}", navigation.status.effective_speed),
                );
            }
            Readout::Fps => {
                if fps_due || shown.0.is_empty() {
                    crate::set_text_if_neq(&mut shown, format!("{:.0}", performance.fps));
                    updated_fps = true;
                }
            }
        }
    }
    if updated_fps {
        if let Some(now) = now_secs {
            *last_fps_update_secs = Some(now);
        }
    }
    for (button, mut cap) in &mut perf_cap {
        if !matches!(button, ViewerUiButton::TogglePerformancePill) {
            continue;
        }
        if cap.open != performance.metrics_pill_expanded {
            cap.open = performance.metrics_pill_expanded;
        }
    }
    for mut matrix in &mut matrices {
        matrix.set_if_neq(DotMatrix::meter(navigation.status.cruise_pressure));
    }
}

#[derive(Component)]
pub(crate) struct CruiseMeter;

#[derive(Component)]
struct Dock;

#[derive(Component)]
pub(crate) struct DockDrawers;

/// Where the dock's drawers are drawn, while any is open.
pub(crate) fn open_drawers<'a>(
    mut groups: impl Iterator<Item = (&'a ComputedNode, &'a UiGlobalTransform)>,
) -> Option<Rect> {
    let (node, transform) = groups.next()?;
    let drawn = crate::choice_control::drawn_rect(node, transform);
    (!drawn.is_empty()).then_some(drawn)
}

/// The least height of the Catalog panel's scrolling body that is worth
/// keeping open beside the drawers under it.
const MIN_CATALOG_BODY: f32 = 150.0;

/// The dock's drawers rise under the Catalog panel, which shortens to stay
/// above them. In a window too low for that, what was opened last stays: the
/// Catalog panel closes, or the drawers it has too little room above.
#[allow(clippy::too_many_arguments)]
pub(crate) fn share_height_with_drawers(
    windows: Query<&Window, With<PrimaryWindow>>,
    pills: Query<(&ViewerUiPanel, &ComputedNode, &UiGlobalTransform)>,
    groups: Query<(&ComputedNode, &UiGlobalTransform), With<DockDrawers>>,
    drawers: Query<(&DockDrawer, &ComputedNode, &UiGlobalTransform)>,
    mut catalog: ResMut<ControlPanelState>,
    mut billboards: ResMut<BillboardControls>,
    mut folders: ResMut<FolderControls>,
    mut search: ResMut<SearchControls>,
    mut open_before: Local<(bool, usize)>,
    mut catalog_is_newer: Local<bool>,
) {
    let drawers_open = [
        billboards.billboards_pill_expanded,
        folders.pill_expanded,
        search.pill_expanded,
    ];
    let open = (
        catalog.pill_expanded,
        drawers_open.into_iter().filter(|open| *open).count(),
    );
    if open.1 > open_before.1 {
        *catalog_is_newer = false;
    } else if open.0 && !open_before.0 {
        *catalog_is_newer = true;
    }
    *open_before = open;
    if !open.0 || open.1 == 0 {
        return;
    }
    let (Ok(window), Some(all_drawers)) = (windows.single(), open_drawers(groups.iter())) else {
        return;
    };
    let pill = pills
        .iter()
        .find(|(kind, ..)| matches!(kind, ViewerUiPanel::ControlPanelPill))
        .map(|(_, node, transform)| crate::choice_control::logical_rect(node, transform));
    let Some(pill) = pill else { return };
    let size = window.resolution.size();
    let leaves_room = |drawn: Rect| {
        let room = crate::control_panel::panel_room(size, pill, None, Some(drawn), 0.0);
        room.body_height >= MIN_CATALOG_BODY
    };
    if leaves_room(all_drawers) {
        return;
    }
    if !*catalog_is_newer {
        catalog.toggle_pill();
        return;
    }
    for (drawer, node, transform) in &drawers {
        let drawn = crate::choice_control::drawn_rect(node, transform);
        if drawn.is_empty() || leaves_room(drawn) {
            continue;
        }
        match drawer.0 {
            DockCap::Billboards => billboards.billboards_pill_expanded = false,
            DockCap::Folders => folders.pill_expanded = false,
            DockCap::Search => search.pill_expanded = false,
            DockCap::Menu => {}
        }
    }
}

#[derive(Component)]
pub(crate) struct DockDrawer(pub(crate) DockCap);

#[derive(Component, Clone, Copy)]
pub(crate) enum DockCap {
    Billboards,
    Folders,
    Search,
    Menu,
}

impl DockCap {
    pub(crate) fn drawer(action: ViewerUiButton) -> Option<Self> {
        match action {
            ViewerUiButton::ToggleBillboardsPill => Some(Self::Billboards),
            ViewerUiButton::ToggleFolderPill => Some(Self::Folders),
            ViewerUiButton::ToggleSearchPill => Some(Self::Search),
            _ => None,
        }
    }
}

pub(crate) fn spawn_dock(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn((
            Dock,
            Chassis::dock(),
            chassis_drop_shadow(),
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(HUD_INSET),
                bottom: Val::Px(HUD_INSET),
                height: Val::Px(HUD_DOCK_HEIGHT),
                align_items: AlignItems::Center,
                padding: UiRect::horizontal(Val::Px(16.0)),
                column_gap: Val::Px(5.0),
                ..default()
            },
            Interaction::default(),
            FocusPolicy::Block,
        ))
        .with_children(|dock| {
            dock.spawn((
                Node {
                    width: Val::Px(24.0),
                    height: Val::Px(48.0),
                    ..default()
                },
                GrilleSlot::default(),
            ));
            for (kind, action, label, icon) in [
                (
                    DockCap::Billboards,
                    ViewerUiButton::ToggleBillboardsPill,
                    "Billboards",
                    HudIcon::Billboards,
                ),
                (
                    DockCap::Folders,
                    ViewerUiButton::ToggleFolderPill,
                    "Folders",
                    HudIcon::Folders,
                ),
                (
                    DockCap::Search,
                    ViewerUiButton::ToggleSearchPill,
                    "Search",
                    HudIcon::Search,
                ),
                (
                    DockCap::Menu,
                    ViewerUiButton::PauseMenu,
                    "Menu",
                    HudIcon::Menu,
                ),
            ] {
                dock.spawn(Node {
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Center,
                    row_gap: Val::Px(4.0),
                    flex_basis: Val::Px(0.0),
                    flex_grow: 1.0,
                    min_width: Val::Px(0.0),
                    ..default()
                })
                .with_children(|unit| {
                    let mut seat =
                        unit.spawn((Button, action, kind, cap_seat(52.0), CapButton::default()));
                    if matches!(kind, DockCap::Menu) {
                        // The same cap must stay clickable over the pause scrim.
                        seat.insert(GlobalZIndex(1));
                    }
                    seat.with_children(|face| spawn_cap_icon(face, icon, 20.0));
                    unit.spawn((
                        Text::new(label),
                        TextFont::default(),
                        TextColor::default(),
                        HudInk::new(TextRole::Control, LabelInk::Primary),
                    ));
                });
            }
        });
}

pub(crate) fn spawn_dock_drawers(
    parent: &mut ChildSpawnerCommands,
    contents: impl FnOnce(&mut ChildSpawnerCommands),
) {
    parent
        .spawn((
            DockDrawers,
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(HUD_INSET),
                bottom: Val::Px(HUD_INSET + HUD_DOCK_HEIGHT + HUD_GAP),
                align_items: AlignItems::FlexEnd,
                column_gap: Val::Px(HUD_GAP),
                ..default()
            },
        ))
        .with_children(contents);
}

pub(crate) fn cap_seat(side: f32) -> Node {
    Node {
        width: Val::Px(side),
        max_width: Val::Percent(100.0),
        height: Val::Px(side),
        align_items: AlignItems::Center,
        justify_content: JustifyContent::Center,
        ..default()
    }
}

fn fit_dock(
    windows: Query<&Window, With<PrimaryWindow>>,
    mut dock: Query<&mut Node, With<Dock>>,
    mut status: Query<&mut Node, (With<SessionPillLane>, Without<Dock>)>,
) {
    let Ok(window) = windows.single() else { return };
    let size = window.resolution.size();
    let frame = hud_safe_frame(size);
    let rect = hud_dock_rect(size);
    let (left, bottom) = (
        Val::Px(rect.min.x - frame.min.x),
        Val::Px(size.y - rect.max.y),
    );
    let (width, height) = (Val::Px(rect.width()), Val::Px(rect.height()));
    for mut node in &mut dock {
        if (node.left, node.bottom, node.width, node.height) != (left, bottom, width, height) {
            (node.left, node.bottom, node.width, node.height) = (left, bottom, width, height);
        }
    }
    let status_left = rect.max.x + HUD_GAP;
    let status_right =
        hud_gizmo_rect(size).map_or(frame.max.x - HUD_INSET, |gizmo| gizmo.min.x - HUD_GAP);
    let left = Val::Px(status_left - frame.min.x);
    let width = Val::Px((status_right - status_left).max(0.0));
    for mut node in &mut status {
        if (node.left, node.width) != (left, width) {
            (node.left, node.width) = (left, width);
        }
    }
}

/// A non-Node child of a menu scrim. Its descendants stay alive, but Bevy's
/// layout, clipping and UI stack traversals stop here while the menu is closed.
#[derive(Component)]
pub struct ClosedMenu;

pub fn sync_menu_layout(
    mut commands: Commands,
    menus: Query<(Entity, &ChildOf), With<ClosedMenu>>,
    overlays: Query<(&Node, &ComputedNode)>,
    mut children: Query<&mut Children>,
) {
    for (closed, parent) in &menus {
        let overlay = parent.parent();
        let Ok((node, computed)) = overlays.get(overlay) else {
            continue;
        };
        if node.display == Display::None {
            // Give the last visible frame's hit boxes a layout pass to clear.
            if computed.size() != Vec2::ZERO {
                continue;
            }
            let Ok(siblings) = children.get(overlay) else {
                continue;
            };
            if siblings.len() > 1 {
                let screens: Vec<_> = siblings.iter().filter(|&child| child != closed).collect();
                commands.entity(closed).add_children(&screens);
            }
        } else if let Ok(screens) = children.get(closed) {
            commands.entity(overlay).add_children(screens);
            // A screen can rebuild while closed. Layout missed those hierarchy
            // changes, so synchronize its child lists once on reopening.
            let descendants: Vec<_> = children.iter_descendants(closed).collect();
            let mut parents = children.iter_many_mut(descendants);
            while let Some(mut list) = parents.fetch_next() {
                list.set_changed();
            }
        }
    }
}

/// Bevy measures a label again whenever its [`ComputedNode`] disagrees with the
/// display scale, and only layout updates that scale. Labels in a
/// [`ClosedMenu`] never reach layout, so at any scale but 1.0 they were all
/// measured on every frame. Record the scale here, right after measuring:
/// a new display scale still measures every label once.
fn record_measured_scale(
    mut labels: Query<(&mut ComputedNode, &ComputedUiRenderTargetInfo), With<Text>>,
) {
    for (mut node, target) in &mut labels {
        let inverse_scale_factor = target.scale_factor().recip();
        if node.inverse_scale_factor != inverse_scale_factor {
            node.inverse_scale_factor = inverse_scale_factor;
        }
    }
}

/// Fit scores and notices separately so posting a notice never moves the navigation.
fn fit_hud_messages(
    windows: Query<&Window, With<PrimaryWindow>>,
    hud: Res<crate::HudVisibility>,
    panels: Query<(&ViewerUiPanel, &ComputedNode, &UiGlobalTransform), With<Interaction>>,
    mut messages: Query<(&mut Node, Has<crate::ScoreHud>), With<crate::score_hud::HudMessage>>,
) {
    if messages
        .iter()
        .all(|(node, _)| node.display == Display::None)
    {
        return;
    }
    let Ok(window) = windows.single() else { return };
    let size = window.resolution.size();
    let frame = hud_safe_frame(size);
    let mut left = frame.min.x + HUD_INSET;
    let mut right = frame.max.x - HUD_INSET;
    let mut edit = Rect::default();
    if !hud.hidden {
        right -= READOUT_WIDTH + HUD_GAP;
        for (panel, node, transform) in &panels {
            if node.size().x == 0.0 {
                continue;
            }
            match panel {
                ViewerUiPanel::ControlPanelPill => {
                    left = crate::choice_control::logical_rect(node, transform).max.x + HUD_GAP
                }
                ViewerUiPanel::EditPill => {
                    edit = crate::choice_control::logical_rect(node, transform)
                }
                _ => {}
            }
        }
    }
    // Leave space for a short match count alongside both navigation keys.
    const SCORE_NAV_WIDTH: f32 = 194.0;
    let below_edit = !edit.is_empty() && right - edit.max.x - HUD_GAP < SCORE_NAV_WIDTH;
    if !below_edit {
        left = left.max(edit.max.x + HUD_GAP);
    }
    let room = (right - left).max(0.0);
    let drop = if below_edit {
        edit.max.y + HUD_GAP - HUD_INSET
    } else {
        0.0
    };
    for (mut node, score) in &mut messages {
        let max_width = if score { 340.0 } else { size.x * 0.4 };
        let width = room.min(max_width);
        let x = (frame.center().x - width * 0.5)
            .min(right - width)
            .max(left);
        let offset = x + width * 0.5 - frame.center().x;
        crate::set_field(&mut node, |node| &mut node.left, Val::Px(offset));
        crate::set_field(&mut node, |node| &mut node.max_width, Val::Px(width));
        crate::set_field(&mut node, |node| &mut node.top, Val::Px(drop));
    }
}

fn fit_drawers(
    windows: Query<&Window, With<PrimaryWindow>>,
    messages: Query<(&ComputedNode, &UiGlobalTransform), With<crate::score_hud::HudMessage>>,
    mut groups: Query<(&mut UiTransform, &ComputedNode), With<DockDrawers>>,
) {
    let Ok(window) = windows.single() else { return };
    let size = window.resolution.size();
    let frame = hud_safe_frame(size);
    let column_left = frame.max.x - HUD_INSET - READOUT_WIDTH;
    let right = hud_gizmo_rect(size).map_or(column_left, |gizmo| column_left.min(gizmo.min.x));
    let available = (right - frame.min.x - HUD_INSET - HUD_GAP).max(0.0);

    // Fit the whole drawer group beside or below each message. Measure its
    // unscaled size so the previous frame's fit cannot feed back into this one.
    let origin = Vec2::new(frame.min.x + HUD_INSET, hud_dock_rect(size).min.y - HUD_GAP);
    for (mut group, node) in &mut groups {
        let natural = node.size() * node.inverse_scale_factor();
        if natural.min_element() <= 0.0 {
            continue;
        }
        let mut scale = (available / natural.x).min(1.0);
        for (message, transform) in &messages {
            let rect = crate::choice_control::logical_rect(message, transform);
            if !rect.is_empty() {
                let beside = (rect.min.x - HUD_GAP - origin.x) / natural.x;
                let below = (origin.y - rect.max.y - HUD_GAP) / natural.y;
                scale = scale.min(beside.max(below).max(0.0));
            }
        }
        // Bevy scales about the node center. Keep the dock-side corner anchored.
        let shift = (1.0 - scale) * 50.0;
        group.set_if_neq(UiTransform {
            scale: Vec2::splat(scale),
            translation: Val2::percent(-shift, shift),
            ..default()
        });
    }
}

pub(crate) fn sync_caps(
    pause: Res<PauseMenuState>,
    mut caps: Query<(&DockCap, &mut CapButton)>,
    mut drawers: Query<(&DockDrawer, &Children, &mut Node)>,
    bodies: Query<(&ViewerUiPanel, &Node), Without<DockDrawer>>,
) {
    let mut open = [false; 3];
    for (drawer, children, mut node) in &mut drawers {
        let expanded = children.iter().any(|child| {
            bodies.get(child).is_ok_and(|(kind, body)| {
                matches!(
                    kind,
                    ViewerUiPanel::BillboardsExpanded
                        | ViewerUiPanel::FolderExpanded
                        | ViewerUiPanel::SearchExpanded
                ) && body.display != Display::None
            })
        });
        open[drawer.0 as usize] = expanded;
        let display = display_if(expanded);
        if node.display != display {
            node.display = display;
        }
    }
    for (kind, mut face) in &mut caps {
        let is_open = match kind {
            DockCap::Billboards => open[0],
            DockCap::Folders => open[1],
            DockCap::Search => open[2],
            DockCap::Menu => pause.paused,
        };
        face.set_if_neq(dock_panel_cap(is_open));
    }
}

fn dock_panel_cap(open: bool) -> CapButton {
    CapButton {
        engaged: open,
        open,
        accent: HudAccent::Hardware,
        led: None,
        ..default()
    }
}

pub(crate) fn style_pill(parent: &mut ChildSpawnerCommands, floating: bool) {
    let shell = parent.target_entity();
    parent
        .commands()
        .entity(shell)
        .remove::<(BackgroundColor, BorderColor)>()
        .insert((
            if floating {
                Chassis::floating()
            } else {
                Chassis::panel()
            },
            floating_drop_shadow(),
        ));
}

pub(crate) fn style_cruise(parent: &mut ChildSpawnerCommands) {
    let shell = parent.target_entity();
    parent
        .commands()
        .entity(shell)
        .remove::<(BackgroundColor, BorderColor)>()
        .insert((
            Chassis::panel()
                .with_chamfer(Some(Corner::BottomLeft))
                .with_radius(28.0),
            floating_drop_shadow(),
        ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hud_style::StatusLamp;
    use crate::{EditControls, ExperimentalSettings, FolderControls, SearchControls};
    use bevy::camera::{ComputedCameraValues, RenderTargetInfo};
    use bevy::ecs::system::RunSystemOnce;
    use bevy::input::InputPlugin;
    use bevy::ui::UiPlugin;

    #[test]
    fn dock_caps_only_engage_red_when_opened_and_have_no_led_dots() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<PauseMenuState>()
            .init_resource::<crate::BillboardStats>()
            .init_resource::<crate::ScoreHudState>()
            .init_resource::<crate::BillboardFacingSettings>()
            .init_resource::<crate::BenchmarkControls>()
            .init_resource::<FolderControls>()
            .init_resource::<SearchControls>()
            .insert_resource(crate::BillboardControls::new(512, 0))
            .add_systems(Startup, |mut commands: Commands| {
                crate::spawn_viewer_ui(&mut commands);
            })
            .add_systems(
                Update,
                (
                    crate::update_billboard_panels,
                    crate::update_folder_panels,
                    crate::update_search_panels,
                ),
            )
            .add_systems(PostUpdate, sync_caps);
        app.update();

        let caps: Vec<(DockCap, CapButton)> = app
            .world_mut()
            .query::<(&DockCap, &CapButton)>()
            .iter(app.world())
            .map(|(kind, cap)| (*kind, *cap))
            .collect();
        assert_eq!(caps.len(), 4);
        for (_, cap) in &caps {
            assert!(!cap.engaged, "closed dock caps must not start red");
            assert!(!cap.open);
            assert_eq!(cap.led, None, "dock caps must not show dot indicators");
        }

        // Open the Billboards drawer: Billboards cap turns engaged red, others stay neutral.
        app.world_mut()
            .resource_mut::<crate::BillboardControls>()
            .billboards_pill_expanded = true;
        app.update();
        let mut query = app.world_mut().query::<(&DockCap, &CapButton)>();
        for (kind, cap) in query.iter(app.world()) {
            let expected_open = matches!(kind, DockCap::Billboards);
            assert_eq!(cap.engaged, expected_open);
            assert_eq!(cap.open, expected_open);
            assert_eq!(cap.accent, HudAccent::Hardware);
            assert_eq!(cap.led, None);
        }
    }

    #[test]
    fn icon_buttons_name_themselves_and_their_current_shortcut() {
        let mut app = App::new();
        app.init_resource::<ControlBindings>()
            .add_systems(Update, name_icon_buttons);
        app.world_mut()
            .commands()
            .spawn(Node::default())
            .with_children(|parent| {
                crate::edit_panel::spawn_edit_pill(parent);
                spawn_cruise_readout(parent);
            });
        let tips = |app: &mut App| {
            app.update();
            let mut tips = app.world_mut().query::<(&ViewerUiButton, &HoverTip)>();
            let find = |wanted: fn(&ViewerUiButton) -> bool| {
                tips.iter(app.world())
                    .find_map(|(button, tip)| wanted(button).then(|| tip.0.clone()))
                    .expect("a tip")
            };
            let mut find = find;
            [
                find(|button| matches!(button, ViewerUiButton::UndoArrangement)),
                find(|button| matches!(button, ViewerUiButton::RedoArrangement)),
                find(|button| matches!(button, ViewerUiButton::TogglePerformancePill)),
            ]
        };
        assert_eq!(
            tips(&mut app),
            [
                "Undo (Ctrl+Z)",
                "Redo (Ctrl+Shift+Z / Ctrl+Y)",
                "Performance details"
            ]
        );

        // Rebound and unbound keys show at once.
        let mut bindings = app.world_mut().resource_mut::<ControlBindings>();
        let redo = bindings.slots(Action::Redo)[1];
        bindings.set_slot(Action::Redo, 0, None).unwrap();
        bindings.set_slot(Action::Redo, 1, None).unwrap();
        bindings.set_slot(Action::Undo, 0, redo).unwrap();
        assert_eq!(
            tips(&mut app),
            ["Undo (Ctrl+Y)", "Redo", "Performance details"]
        );
    }

    #[test]
    fn dot_indicators_only_exist_in_selectmenus_popovers_and_pause_screens() {
        let mut world = World::new();
        world
            .commands()
            .queue(|world: &mut World| crate::spawn_viewer_ui(&mut world.commands()));
        world.flush();

        let mut lamps = world.query_filtered::<Entity, With<StatusLamp>>();
        let lamp_entities: Vec<Entity> = lamps.iter(&world).collect();
        assert!(
            !lamp_entities.is_empty(),
            "selectmenus and pause screens keep lamps"
        );
        for lamp in lamp_entities {
            let mut ancestor = lamp;
            let mut allowed = false;
            while let Some(parent) = world.get::<ChildOf>(ancestor) {
                ancestor = parent.parent();
                if let Some(panel) = world.get::<ViewerUiPanel>(ancestor) {
                    if matches!(
                        panel,
                        ViewerUiPanel::ControlDropdown
                            | ViewerUiPanel::ControlDropdownOption(_)
                            | ViewerUiPanel::MenuCombobox
                            | ViewerUiPanel::PauseOverlay
                            | ViewerUiPanel::StartOverlay
                    ) {
                        allowed = true;
                        break;
                    }
                }
                // The task list's popover marks its lending key with a pip.
                if world.get::<crate::session_hud::SessionPart>(ancestor)
                    == Some(&crate::session_hud::SessionPart::Popover)
                {
                    allowed = true;
                    break;
                }
            }
            assert!(
                allowed,
                "unexpected StatusLamp outside selectmenus, popovers and pause screens"
            );
        }
    }

    #[test]
    fn expand_arrows_rotate_down_when_expanded() {
        use bevy::time::TimeUpdateStrategy;

        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_millis(20),
            ))
            .insert_resource(NavigationSettings::new(1.0, 1.0))
            .add_systems(
                PostUpdate,
                (sync_expand_arrows, animate_expand_arrows).chain(),
            );
        let root = app.world_mut().spawn(Node::default()).id();
        app.world_mut()
            .commands()
            .entity(root)
            .with_children(|parent| spawn_expand_arrow(parent, ExpandArrowTarget::Navigation));
        app.update();

        let mut query = app.world_mut().query::<(&ExpandArrow, &UiTransform)>();
        let (arrow, transform) = query.single(app.world()).unwrap();
        assert!(!arrow.expanded);
        assert_eq!(arrow.progress, 0.0);
        assert_eq!(transform.rotation, Rot2::IDENTITY);

        app.world_mut()
            .resource_mut::<NavigationSettings>()
            .speed_pill_expanded = true;
        // One step moves smoothly between 0 and 1.
        app.update();
        let mut query = app.world_mut().query::<(&ExpandArrow, &UiTransform)>();
        let (arrow, transform) = query.single(app.world()).unwrap();
        assert!(arrow.expanded);
        assert!(arrow.progress > 0.0 && arrow.progress < 1.0);
        assert!(
            transform.rotation.as_radians() > 0.0 && transform.rotation.as_radians() < FRAC_PI_2
        );

        // Advance past the 150ms transition.
        for _ in 0..10 {
            app.update();
        }
        let mut query = app.world_mut().query::<(&ExpandArrow, &UiTransform)>();
        let (arrow, transform) = query.single(app.world()).unwrap();
        assert!(arrow.expanded);
        assert_eq!(arrow.progress, 1.0);
        assert!((transform.rotation.as_radians() - FRAC_PI_2).abs() < 1e-4);
    }

    #[test]
    fn expand_arrow_ignores_non_button_ancestor_hover() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_systems(PostUpdate, animate_expand_arrows);
        let pill = app
            .world_mut()
            .spawn((Node::default(), Interaction::Hovered))
            .id();
        let button = app
            .world_mut()
            .spawn((Button, Node::default(), Interaction::None, ChildOf(pill)))
            .id();
        app.world_mut()
            .commands()
            .entity(button)
            .with_children(|parent| spawn_expand_arrow(parent, ExpandArrowTarget::ControlPanel));
        app.update();

        let idle_color = app
            .world_mut()
            .query_filtered::<&ImageNode, With<ExpandArrow>>()
            .single(app.world())
            .unwrap()
            .color;
        *app.world_mut().get_mut::<Interaction>(pill).unwrap() = Interaction::None;
        app.update();
        let unhovered_color = app
            .world_mut()
            .query_filtered::<&ImageNode, With<ExpandArrow>>()
            .single(app.world())
            .unwrap()
            .color;
        assert_eq!(idle_color, unhovered_color);

        *app.world_mut().get_mut::<Interaction>(button).unwrap() = Interaction::Hovered;
        app.update();
        let hovered_color = app
            .world_mut()
            .query_filtered::<&ImageNode, With<ExpandArrow>>()
            .single(app.world())
            .unwrap()
            .color;
        assert_ne!(hovered_color, unhovered_color);
    }

    #[test]
    fn all_drawers_clear_the_right_column_status_and_gizmo() {
        use crate::hud_style::{add_embedded_fonts, layout_engraved_labels, style_key_labels};
        use crate::session_hud::SessionPill;
        use crate::{HudRightColumn, SessionHudState};

        for (width, height) in [
            (960, 540),
            (1440, 900),
            (1000, 1000),
            (960, 1440),
            (2560, 1080),
        ] {
            let mut app = App::new();
            app.add_plugins((
                MinimalPlugins,
                AssetPlugin::default(),
                ImagePlugin::default(),
                bevy::image::TextureAtlasPlugin,
                bevy::text::TextPlugin,
                TransformPlugin,
                InputPlugin,
                bevy::picking::PickingPlugin,
                bevy::picking::InteractionPlugin,
                UiPlugin,
                crate::MenuStylePlugin,
            ))
            .init_resource::<HudTheme>()
            .init_resource::<EditControls>()
            .init_resource::<ExperimentalSettings>()
            .init_resource::<FolderControls>()
            .init_resource::<SearchControls>()
            .init_resource::<PauseMenuState>()
            .init_resource::<crate::TextEntry>()
            .init_resource::<crate::BillboardStats>()
            .init_resource::<crate::ScoreHudState>()
            .init_resource::<PerformanceMetrics>()
            .init_resource::<ControlPanelState>()
            .init_resource::<crate::ViewerNotices>()
            .init_resource::<crate::HudVisibility>()
            .init_resource::<crate::BillboardFacingSettings>()
            .init_resource::<crate::BenchmarkControls>()
            .insert_resource(crate::BillboardControls::new(512, 0))
            .insert_resource(crate::DebugSettings {
                debug_pill_expanded: true,
                ..default()
            })
            .insert_resource(SessionHudState {
                status: Some("Session active. Updating catalog.".to_owned()),
                ..default()
            })
            .add_systems(
                Startup,
                (
                    |mut commands: Commands| crate::spawn_viewer_ui(&mut commands),
                    move |mut camera: Single<&mut Camera>| {
                        camera.computed = ComputedCameraValues {
                            target_info: Some(RenderTargetInfo {
                                physical_size: UVec2::new(width, height),
                                scale_factor: 1.0,
                            }),
                            ..default()
                        };
                    },
                )
                    .chain(),
            )
            .add_systems(
                Update,
                (
                    crate::update_control_panels,
                    crate::update_performance_panels,
                    crate::update_billboard_panels,
                    crate::update_folder_panels,
                    crate::update_search_panels,
                    crate::update_debug_panels,
                    crate::update_billboard_text,
                    crate::update_folder_text,
                    crate::update_search_text,
                    crate::update_debug_text,
                    crate::update_session_hud,
                    crate::update_hud_panels,
                    crate::update_score_hud,
                    crate::update_viewer_notices,
                    crate::fit_hud_right_column,
                ),
            )
            .add_systems(
                PostUpdate,
                (
                    sync_caps,
                    fit_drawers,
                    fit_dock,
                    fit_hud_messages,
                    crate::session_hud::style_viewer_notices,
                    style_ink,
                    style_key_labels,
                    layout_engraved_labels,
                )
                    .chain()
                    .before(UiSystems::Prepare),
            );
            // Measure the same labels and readouts that the viewer lays out.
            add_embedded_fonts(&mut app);
            app.world_mut().spawn((
                Window {
                    resolution: (width, height).into(),
                    ..default()
                },
                PrimaryWindow,
            ));
            app.update();

            let world = app.world_mut();
            let mut scores = world.resource_mut::<crate::ScoreHudState>();
            scores.has_scores = true;
            scores.label = Some("Similarity".to_owned());
            scores.match_count = 8;
            world
                .resource_mut::<crate::ViewerNotices>()
                .post("A notice that should leave the score controls reachable.");
            let mut controls = world.resource_mut::<crate::BillboardControls>();
            controls.billboards_pill_expanded = true;
            controls.score_strength = 1.0;
            let mut panels = world.query::<(&ViewerUiPanel, &ComputedNode, &UiGlobalTransform)>();
            let mut panel_rect = |world: &World, matches: fn(&ViewerUiPanel) -> bool| {
                panels
                    .iter(world)
                    .find_map(|(kind, node, transform)| {
                        matches(kind).then(|| rect(node, transform))
                    })
                    .unwrap()
            };
            let notice_rect = |kind: &ViewerUiPanel| matches!(kind, ViewerUiPanel::Notices);
            let mut scores = world
                .query_filtered::<(&ComputedNode, &UiGlobalTransform), With<crate::ScoreHud>>();
            // The Billboards drawer is tallest on its own, before the stack scales it down.
            for expanded in [false, true] {
                let world = app.world_mut();
                world
                    .resource_mut::<PerformanceMetrics>()
                    .metrics_pill_expanded = expanded;
                world.resource_mut::<ControlPanelState>().pill_expanded = expanded;
                // The messages follow the laid-out panels, the drawers the
                // laid-out messages.
                for _ in 0..3 {
                    app.update();
                }
                let world = app.world();
                let notice = panel_rect(world, notice_rect);
                let (node, transform) = scores.single(world).unwrap();
                let score = rect(node, transform);
                let performance =
                    panel_rect(world, |kind| matches!(kind, ViewerUiPanel::PerformancePill));
                let edit = panel_rect(world, |kind| matches!(kind, ViewerUiPanel::EditPill));
                let drawer =
                    panel_rect(world, |kind| matches!(kind, ViewerUiPanel::BillboardsPill));
                for message in [score, notice] {
                    assert!(!message.is_empty() && message.max.x < performance.min.x);
                    for reserved in [edit, drawer] {
                        assert!(
                            message.intersect(reserved).is_empty(),
                            "{width}x{height}: message {message:?} overlaps {reserved:?}"
                        );
                    }
                }
                assert!(score.max.y < notice.min.y);
                for _ in 0..3 {
                    app.update();
                    assert_eq!(notice, panel_rect(app.world(), notice_rect));
                    let (node, transform) = scores.single(app.world()).unwrap();
                    assert_eq!(score, rect(node, transform));
                }
            }
            let world = app.world_mut();
            world.resource_mut::<ControlPanelState>().apply_panel(
                spatial_api::ControlPanel {
                    layout_hint: spatial_api::PanelLayoutHint::Wide,
                    ..default()
                },
                8,
                8,
            );
            world.resource_mut::<ControlPanelState>().pill_expanded = true;
            world
                .resource_mut::<crate::ViewerNotices>()
                .post("Reloaded the catalog.");
            let mut caps = world.query::<(&DockCap, &mut Interaction)>();
            for (cap, mut interaction) in caps.iter_mut(world) {
                if matches!(cap, DockCap::Folders | DockCap::Search) {
                    *interaction = Interaction::Pressed;
                }
            }
            world.run_system_once(crate::handle_folder_buttons).unwrap();
            world.run_system_once(crate::handle_search_buttons).unwrap();
            for _ in 0..4 {
                app.update();
            }

            let world = app.world_mut();
            let label = world
                .query::<(&EngravedLabel, &ComputedNode, &UiGlobalTransform)>()
                .iter(world)
                .find_map(|(label, node, transform)| {
                    (label.text == "Match highlighting").then(|| rect(node, transform))
                })
                .expect("match highlighting label");
            let mut readouts = world.query::<(&ViewerUiText, &ComputedNode, &UiGlobalTransform)>();
            let strength = readouts
                .iter(world)
                .find_map(|(text, node, transform)| {
                    matches!(text, ViewerUiText::BillboardScoreStrength)
                        .then(|| rect(node, transform))
                })
                .unwrap();
            let sharpness = readouts
                .iter(world)
                .find_map(|(text, node, transform)| {
                    matches!(text, ViewerUiText::BillboardTextureSharpnessSummary)
                        .then(|| rect(node, transform))
                })
                .unwrap();
            assert!(
                label.width() > 0.0 && strength.width() > 0.0 && label.max.x < strength.min.x,
                "{width}x{height}: {label:?} overlaps {strength:?}"
            );
            assert!(
                (sharpness.min.y - strength.min.y).abs() <= 1.0
                    && (sharpness.max.y - strength.max.y).abs() <= 1.0,
                "{width}x{height}: misaligned percentages {sharpness:?} and {strength:?}"
            );
            let window = Rect::from_corners(Vec2::ZERO, Vec2::new(width as f32, height as f32));
            let gizmo = hud_gizmo_rect(window.size()).unwrap();
            let mut right =
                world.query_filtered::<(&ComputedNode, &UiGlobalTransform), With<HudRightColumn>>();
            let (node, transform) = right.single(world).unwrap();
            let right = rect(node, transform);
            let (node, transform) = scores.single(world).unwrap();
            let score = rect(node, transform);
            let notice = panel_rect(world, notice_rect);
            assert!(
                score.height() > 0.0 && notice.height() > 0.0 && score.max.y < notice.min.y,
                "{width}x{height}: score navigation {score:?} and notice {notice:?} overlap"
            );
            let mut status =
                world.query_filtered::<(&ComputedNode, &UiGlobalTransform), With<SessionPill>>();
            let (node, transform) = status.single(world).unwrap();
            let status = rect(node, transform);
            assert!(
                status.size().cmpgt(Vec2::ZERO).all(),
                "{width}x{height}: status missing"
            );

            let mut drawers =
                world.query_filtered::<(&ComputedNode, &UiGlobalTransform), With<DockDrawer>>();
            assert_eq!(drawers.iter(world).count(), 3);
            for (node, transform) in drawers.iter(world) {
                let drawer = rect(node, transform);
                assert!(
                    drawer.size().cmpgt(Vec2::ZERO).all(),
                    "{width}x{height}: drawer closed"
                );
                assert!(
                    drawer.min.cmpge(window.min).all() && drawer.max.cmple(window.max).all(),
                    "{width}x{height}: drawer {drawer:?} outside window"
                );
                for reserved in [right, status, gizmo, notice, score] {
                    assert!(
                        !drawer.intersect(reserved).size().cmpgt(Vec2::ZERO).all(),
                        "{width}x{height}: drawer {drawer:?} overlaps {reserved:?}"
                    );
                }
            }
            world.resource_mut::<crate::HudVisibility>().hidden = true;
            app.update();
            let (node, _) = scores.single(app.world()).unwrap();
            assert_eq!(node.size(), Vec2::ZERO);
            let notice = panel_rect(app.world(), notice_rect);
            assert!(notice.height() > 0.0 && notice.min.y == HUD_INSET);
            assert!((notice.center().x - window.center().x).abs() <= 1.0);
        }
    }

    fn rect(node: &ComputedNode, transform: &UiGlobalTransform) -> Rect {
        let half_size = node.size() * 0.5;
        Rect::from_corners(
            transform.transform_point2(-half_size),
            transform.transform_point2(half_size),
        )
    }
}
