//! Discover & Semantic Target-Vector modal (`PauseScreen::Discover`), capability-
//! gated entry point, and three-anchor shell (Header tabs + persistent Undo strip +
//! fixed-CTA Action bar) hosting the Target, Pools & Search, Review, and In-Modal
//! Preview workspaces.

pub mod math;
pub mod pools;
pub mod preview;
pub mod review;
pub mod state;
pub mod target;

use bevy::prelude::*;
use bevy::ui::{
    ComputedUiTargetCamera, FocusPolicy, OverrideClip, RelativeCursorPosition, UiGlobalTransform,
    UiSystems,
};
use bevy::window::PrimaryWindow;

pub use state::{
    destination_leaf, DiscoverInWorld, DiscoverTileCommand, DiscoverUiPointer,
    DiscoverWorldCommand, DiscoveryUiAction, DiscoveryWorkspace, HeldDiscardState,
    OriginalLoadStatus, Panel, PoolsUiState, PreviewKey, PreviewTextureBank, RetrySnapshot,
    ReviewTileSize, ReviewUiState, SceneSeedSelection, TargetDirectionRow, TargetPhase,
    TargetUiState, TargetViewportTexture, ViewportDrag,
};

use crate::choice_control::{ComboOwner, DiscoverComboState, MenuCombobox};
use crate::context_menu::{ContextMenu, ContextMenuPlugin, ContextMenuSystems};
use crate::hover_tip::HoverTip;
use crate::hud_style::{
    ui_color, Chassis, HudAccent, HudIcon, HudInteraction, HudKey, HudKeyLabel, HudSegmented,
    HudTheme, LampAnimation, LampTone, StatusLamp, TextRole,
};
use crate::input_bindings::{Action as KeyAction, ControlInput};
use crate::menu_style::{
    key_node, menu_chassis, spawn_chip_with, spawn_key, spawn_menu_head_slots,
    spawn_segmented_with, MenuInk, MenuText, SMALL_KEY_HEIGHT,
};
use crate::set;
use crate::{
    display_if, ButtonInteractionQuery, ControlPanelState, PauseMenuState, TextEntry,
    ViewerUiButton, ViewerUiPanel,
};

pub const MODAL_MAX_WIDTH: f32 = 1640.0;
pub const MODAL_MAX_HEIGHT: f32 = 900.0;
pub const PRIMARY_CTA_WIDTH_REGULAR: f32 = 216.0;
pub const PRIMARY_CTA_WIDTH_COMPACT: f32 = 196.0;
pub const ACTION_BAR_HEIGHT_REGULAR: f32 = 44.0;
pub const ACTION_BAR_HEIGHT_COMPACT: f32 = 38.0;
pub const UNDO_STRIP_HEIGHT: f32 = 28.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Open,
}

#[derive(Component)]
pub struct OpenLabel;

// Shell markers (exported for layout tests in `menu_layout_tests.rs`).
#[derive(Component)]
pub struct DiscoverHeaderTabs;

#[derive(Component)]
pub struct DiscoverTabSegment(pub DiscoveryWorkspace);

#[derive(Component)]
pub struct DiscoverReviewTabBadge;

/// The header's close key, and the cross on it.
#[derive(Component)]
struct CloseKey;

#[derive(Component)]
struct CloseMark;

#[derive(Component)]
pub struct DiscoverHeaderJobChip;

#[derive(Component)]
pub struct DiscoverHeaderJobLamp;

#[derive(Component)]
pub struct DiscoverHeaderJobText;

#[derive(Component)]
pub struct DiscoverBody;

#[derive(Component)]
pub struct DiscoverUndoStrip;

#[derive(Component)]
pub struct DiscoverUndoText;

#[derive(Component)]
pub struct DiscoverUndoButton;

#[derive(Component)]
pub struct DiscoverUndoButtonLabel;

#[derive(Component)]
pub struct DiscoverActionBar;

#[derive(Component)]
pub struct DiscoverPrimaryCta;

#[derive(Component)]
pub struct DiscoverToastChip;

#[derive(Component)]
pub struct DiscoverToastText;

/// Registers all Discover UI resources, tile context menu, input handlers, and
/// reactive sync systems.
pub struct DiscoverPanelPlugin;

impl Plugin for DiscoverPanelPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, (collapse_right_drawers, style_close_key))
            .add_message::<crate::WorldRightClick>()
            .init_resource::<crate::UiInputCapture>()
            .init_resource::<Panel>()
            .init_resource::<TargetViewportTexture>()
            .init_resource::<PreviewTextureBank>()
            .init_resource::<DiscoverInWorld>()
            .init_resource::<DiscoverUiPointer>()
            .init_resource::<target::TargetViewportOverlayLayout>()
            .init_resource::<review::ReviewGridPoolMeta>()
            .add_plugins(ContextMenuPlugin::<DiscoverTileCommand>::in_discover_world())
            .add_systems(
                PreUpdate,
                // Before the keys copy what the pointer is on, or none would
                // light in the world.
                apply_discover_pointer
                    .after(UiSystems::Focus)
                    .before(crate::hud_style::HudStateSystems),
            )
            .add_systems(
                Update,
                (
                    handle_shell_input,
                    target::handle_input,
                    pools::handle_input,
                    review::handle_input,
                    preview::handle_input,
                )
                    .chain()
                    .after(ContextMenuSystems::Input)
                    .before(ContextMenuSystems::Render),
            )
            .add_systems(
                Update,
                (
                    sync_shell_header,
                    sync_shell_bars,
                    (
                        target::sync_root_and_viewport,
                        target::sync_top_chips,
                        target::sync_bottom_and_phase,
                        target::sync_samplers,
                        target::sync_poles,
                        target::sync_direction,
                        target::sync_force_and_mix_head,
                        target::sync_mix_a,
                        target::sync_mix_b,
                        target::sync_footer,
                        target::sync_overlay_poles_and_badges,
                        target::sync_overlay_reticle,
                        target::sync_overlay_xray,
                    )
                        .chain(),
                    (
                        pools::sync_layout_a,
                        pools::sync_layout_b,
                        pools::sync_pool_rows,
                        pools::sync_shared_filters,
                        pools::sync_search,
                        pools::sync_run_meters,
                        pools::sync_run_latest,
                        pools::sync_footer_a,
                        pools::sync_footer_b,
                    )
                        .chain(),
                    (
                        review::sync_toolbar,
                        review::sync_grid_layout,
                        review::sync_empty_view,
                        review::sync_tiles_a,
                        review::sync_tiles_b,
                        review::sync_footer_dest,
                        review::sync_footer_summary,
                        review::sync_footer_keys,
                    )
                        .chain(),
                    (
                        preview::sync_stage,
                        preview::sync_score,
                        preview::sync_details_facts,
                        preview::sync_details_actions,
                    )
                        .chain(),
                )
                    .chain()
                    .after(handle_shell_input)
                    .after(preview::handle_input)
                    .before(crate::hover_tip::update_hover_tip),
            );
    }
}

/// Spawns the capability-gated `Discover images…` key in the catalog options row.
pub(crate) fn spawn_entry(row: &mut ChildSpawnerCommands) {
    spawn_key(
        row,
        HudKey::raised(),
        Node {
            display: Display::None,
            margin: UiRect::left(Val::Px(6.0)),
            ..key_node()
        },
        ViewerUiButton::Discover(Action::Open),
        (Text::new("Discover images\u{2026}"), OpenLabel),
    );
}

/// Spawns the complete Discover modal (`ViewerUiPanel::Discover`).
pub(crate) fn spawn(overlay: &mut ChildSpawnerCommands) {
    let (mut panel_node, chassis, shadow, panel_id, interaction, focus_policy) =
        menu_chassis(ViewerUiPanel::Discover, MODAL_MAX_WIDTH);
    panel_node.height = Val::Px(MODAL_MAX_HEIGHT);
    panel_node.max_height = Val::Percent(100.0);

    overlay
        .spawn((
            panel_node,
            chassis,
            shadow,
            panel_id,
            interaction,
            focus_policy,
        ))
        .with_children(|menu| {
            // Anchor 1: Header (26 px): lamp, DISCOVER, workspace tabs, grille, job chip, ×.
            spawn_menu_head_slots(
                menu,
                "Discover",
                |middle| {
                    spawn_segmented_with(
                        middle,
                        3,
                        HudSegmented {
                            selected: 0,
                            accent: HudAccent::Hardware,
                            disabled: false,
                        },
                        DiscoverHeaderTabs,
                        false,
                        |idx| {
                            let ws = match idx {
                                0 => DiscoveryWorkspace::Target,
                                1 => DiscoveryWorkspace::Pools,
                                _ => DiscoveryWorkspace::Review,
                            };
                            DiscoverTabSegment(ws)
                        },
                        |idx, seg| match idx {
                            0 => {
                                seg.spawn((
                                    Text::new("Target"),
                                    TextLayout::new_with_no_wrap(),
                                    HudKeyLabel,
                                ));
                            }
                            1 => {
                                seg.spawn((
                                    Text::new("Pools & Search"),
                                    TextLayout::new_with_no_wrap(),
                                    HudKeyLabel,
                                ));
                            }
                            _ => {
                                seg.spawn((
                                    Text::new("Review"),
                                    TextLayout::new_with_no_wrap(),
                                    HudKeyLabel,
                                ));
                                seg.spawn((
                                    Text::default(),
                                    TextLayout::new_with_no_wrap(),
                                    MenuText::new(TextRole::Label, MenuInk::Highlight),
                                    DiscoverReviewTabBadge,
                                ));
                            }
                        },
                    );
                },
                4.0,
                |trailing| {
                    let chip = spawn_chip_with(
                        trailing,
                        Some(LampTone::Live),
                        "",
                        (
                            Button,
                            HoverTip::new("Go to Pools & Search"),
                            DiscoverHeaderJobChip,
                        ),
                        (LampAnimation::LivePulse, DiscoverHeaderJobLamp),
                        DiscoverHeaderJobText,
                    );
                    trailing.commands().entity(chip).insert(Node {
                        display: Display::None,
                        height: Val::Px(22.0),
                        padding: UiRect::horizontal(Val::Px(9.0)),
                        column_gap: Val::Px(6.0),
                        align_items: AlignItems::Center,
                        flex_shrink: 0.0,
                        overflow: Overflow::clip(),
                        ..default()
                    });
                    trailing
                        .spawn((
                            Button,
                            Node {
                                width: Val::Px(36.0),
                                height: Val::Px(26.0),
                                padding: UiRect::ZERO,
                                flex_shrink: 0.0,
                                ..key_node()
                            },
                            HudKey::raised(),
                            ViewerUiButton::PauseResume,
                            HoverTip::new("Close Discover (Esc)"),
                            CloseKey,
                            Outline::default(),
                        ))
                        .with_child((
                            CloseMark,
                            ImageNode::new(HudIcon::Close.handle()),
                            Node {
                                width: Val::Px(16.0),
                                height: Val::Px(16.0),
                                flex_shrink: 0.0,
                                ..default()
                            },
                        ));
                },
            );

            // Flexible workspace body (hosts Target, Pools & Search, Review, Preview overlay, Toast).
            menu.spawn((
                Node {
                    flex_grow: 1.0,
                    min_height: Val::Px(0.0),
                    width: Val::Percent(100.0),
                    min_width: Val::Px(0.0),
                    position_type: PositionType::Relative,
                    overflow: Overflow::clip(),
                    ..default()
                },
                DiscoverBody,
            ))
            .with_children(|body| {
                target::spawn(body);
                pools::spawn(body);
                review::spawn(body);
                preview::spawn(body);

                // Transient bottom-center toast chip.
                let toast =
                    spawn_chip_with(body, None, "", DiscoverToastChip, (), DiscoverToastText);
                body.commands().entity(toast).insert((
                    Node {
                        display: Display::None,
                        position_type: PositionType::Absolute,
                        bottom: Val::Px(14.0),
                        align_self: AlignSelf::Center,
                        left: Val::Percent(36.0),
                        height: Val::Px(28.0),
                        padding: UiRect::horizontal(Val::Px(12.0)),
                        align_items: AlignItems::Center,
                        ..default()
                    },
                    ZIndex(25),
                ));
            });

            // Persistent 28 px Undo strip (between body and action bar, visible in EVERY workspace, §8.5).
            menu.spawn((
                Node {
                    display: Display::None,
                    width: Val::Percent(100.0),
                    min_height: Val::Px(UNDO_STRIP_HEIGHT),
                    height: Val::Px(UNDO_STRIP_HEIGHT),
                    padding: UiRect::new(Val::Px(12.0), Val::Px(4.0), Val::Px(2.0), Val::Px(2.0)),
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(10.0),
                    flex_shrink: 0.0,
                    overflow: Overflow::clip(),
                    ..default()
                },
                Chassis::tray(),
                DiscoverUndoStrip,
            ))
            .with_children(|strip| {
                strip.spawn((
                    Node {
                        width: Val::Px(5.0),
                        height: Val::Px(5.0),
                        flex_shrink: 0.0,
                        ..default()
                    },
                    StatusLamp {
                        tone: LampTone::Ok,
                        lit: true,
                    },
                ));
                strip.spawn((
                    Text::default(),
                    TextLayout::new_with_no_wrap(),
                    MenuText::body(MenuInk::PRIMARY),
                    Node {
                        flex_grow: 1.0,
                        min_width: Val::Px(0.0),
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    DiscoverUndoText,
                ));
                spawn_key(
                    strip,
                    HudKey::raised(),
                    Node {
                        height: Val::Px(SMALL_KEY_HEIGHT),
                        padding: UiRect::horizontal(Val::Px(10.0)),
                        ..key_node()
                    },
                    DiscoverUndoButton,
                    (
                        Text::new("Undo discard \u{00b7} 60s"),
                        TextLayout::new_with_no_wrap(),
                        DiscoverUndoButtonLabel,
                    ),
                );
            });

            // Anchor 2 & 3: Action bar (44 px regular / 38 px compact) with fixed bottom-right primary CTA.
            menu.spawn((
                Node {
                    width: Val::Percent(100.0),
                    min_height: Val::Px(ACTION_BAR_HEIGHT_REGULAR),
                    height: Val::Px(ACTION_BAR_HEIGHT_REGULAR),
                    padding: UiRect::new(Val::Px(12.0), Val::Px(10.0), Val::Px(6.0), Val::Px(6.0)),
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(10.0),
                    flex_shrink: 0.0,
                    overflow: Overflow::clip(),
                    ..default()
                },
                Chassis::tray(),
                DiscoverActionBar,
            ))
            .with_children(|foot| {
                target::spawn_footer(foot);
                pools::spawn_footer(foot);
                review::spawn_footer(foot);
            });
        });
}

/// Entry-button handler (kept public for existing callers and tests in `spatial_viewer`).
pub fn input(
    mut panel: ResMut<Panel>,
    mut pause: ResMut<PauseMenuState>,
    in_world: Option<Res<DiscoverInWorld>>,
    mut ui_capture: Option<ResMut<crate::UiInputCapture>>,
    mut entry: ResMut<TextEntry>,
    mut controls: ResMut<ControlPanelState>,
    buttons: ButtonInteractionQuery,
) {
    let pressed_open = buttons.iter().any(|(interaction, button)| {
        matches!(
            (interaction, button),
            (Interaction::Pressed, ViewerUiButton::Discover(Action::Open))
        )
    });
    if pressed_open && panel.available() {
        controls.blur_text();
        // The catalog control panel opens this key; collapse it so its tray
        // does not cover the in-world gallery billboard.
        controls.pill_expanded = false;
        entry.cancel();
        panel.open_plain();
        crate::open_discovery_with_capture(
            &mut pause,
            in_world.as_deref(),
            ui_capture.as_deref_mut(),
        );
    }
}

/// Collapses the right column's drawers each time Discover is asked for, as its
/// entry key does the Catalog panel: open, they cover the gallery's close key
/// and Tile size slider. They stay where the user puts them after that.
fn collapse_right_drawers(
    pause: Res<PauseMenuState>,
    mut answered: Local<u32>,
    navigation: Option<ResMut<crate::NavigationSettings>>,
    debug: Option<ResMut<crate::DebugSettings>>,
    metrics: Option<ResMut<crate::PerformanceMetrics>>,
    plugins: Option<ResMut<crate::plugin_surfaces::PluginUiSurfaces>>,
) {
    if *answered == pause.discover_requests {
        return;
    }
    *answered = pause.discover_requests;
    if let Some(mut navigation) = navigation.filter(|it| it.speed_pill_expanded) {
        navigation.speed_pill_expanded = false;
    }
    if let Some(mut debug) = debug.filter(|it| it.debug_pill_expanded) {
        debug.debug_pill_expanded = false;
    }
    if let Some(mut metrics) = metrics.filter(|it| it.metrics_pill_expanded) {
        metrics.metrics_pill_expanded = false;
    }
    if let Some(mut plugins) = plugins {
        for module_key in plugins.expanded_right_column() {
            plugins.set_user_collapsed(&module_key, true);
        }
    }
}

/// Lights the close key's rim and cross while the pointer is on it, as the
/// drag bar's rim and grip are in the world.
fn style_close_key(
    theme: Res<HudTheme>,
    mut keys: Query<(&HudInteraction, &mut Outline), With<CloseKey>>,
    mut marks: Query<&mut ImageNode, With<CloseMark>>,
) {
    for (state, mut rim) in &mut keys {
        let (ink, strength) = if state.engaged() {
            (theme.ink.primary, 0.9)
        } else {
            (theme.ink.secondary, 0.45)
        };
        rim.set_if_neq(Outline {
            width: Val::Px(1.5),
            offset: Val::Px(-1.5),
            color: ui_color(ink.with_alpha(strength)),
        });
        for mut mark in &mut marks {
            set!(mark.color = ui_color(ink));
        }
    }
}

/// Entry-button visibility and pending count badge (`Discover images…  (128)`).
pub fn display(
    panel: Res<Panel>,
    mut keys: Query<(&mut Node, &mut HudKey, &ViewerUiButton)>,
    mut labels: Query<&mut Text, With<OpenLabel>>,
) {
    if !panel.is_changed() {
        return;
    }
    let available = panel.available();
    for (mut node, key, button) in &mut keys {
        if matches!(button, ViewerUiButton::Discover(Action::Open)) {
            key.map_unchanged(|key| &mut key.disabled)
                .set_if_neq(!available);
            set!(node.display = display_if(available));
        }
    }
    let count = panel.effective_pending_count();
    let text = if count > 0 {
        format!("Discover images\u{2026}  ({count})")
    } else {
        "Discover images\u{2026}".into()
    };
    for mut label in &mut labels {
        crate::set_text_if_neq(&mut label, &text);
    }
}

/// Natural aspect ratio (`width / height`) for `handle`, preferring the
/// recorded unpadded decoded pixel size, then the GPU `Image` asset dimensions,
/// then item metadata, and falling back to `1.0` if unknown.
pub(crate) fn image_aspect(
    handle: &Handle<Image>,
    bank: Option<&PreviewTextureBank>,
    images: Option<&Assets<Image>>,
    fallback_w: u32,
    fallback_h: u32,
) -> f32 {
    if let Some(sz) = bank.and_then(|b| b.image_sizes.get(&handle.id())) {
        if sz.x > 0 && sz.y > 0 {
            return sz.x as f32 / sz.y as f32;
        }
    }
    if let Some(img) = images.and_then(|assets| assets.get(handle)) {
        let sz = img.size();
        if sz.x > 0 && sz.y > 0 {
            return sz.x as f32 / sz.y as f32;
        }
    }
    if fallback_w > 0 && fallback_h > 0 {
        fallback_w as f32 / fallback_h as f32
    } else {
        1.0
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn handle_shell_input(
    mut panel: ResMut<Panel>,
    pause: Res<PauseMenuState>,
    time: Option<Res<Time<Real>>>,
    controls: ControlInput,
    mut combo: ResMut<MenuCombobox>,
    combo_state: Res<DiscoverComboState>,
    mut tile_menu: ResMut<ContextMenu<DiscoverTileCommand>>,
    combo_buttons: ButtonInteractionQuery,
    tab_segs: Query<(&Interaction, &DiscoverTabSegment), Changed<Interaction>>,
    job_chips: Query<&Interaction, (Changed<Interaction>, With<DiscoverHeaderJobChip>)>,
    undo_btns: Query<&Interaction, (Changed<Interaction>, With<DiscoverUndoButton>)>,
) {
    let now = time.as_deref().map_or(0.0, Time::elapsed_secs_f64);

    // Expire local undo hold countdown and transient toasts even while modal is closed.
    if panel
        .review
        .held
        .as_ref()
        .is_some_and(|h| h.is_expired(now))
    {
        panel.review.held = None;
    }
    if panel
        .review
        .toast
        .as_ref()
        .is_some_and(|(_, until)| now >= *until)
    {
        panel.review.toast = None;
    }

    let open = pause.discovering();
    if open && !panel.was_open {
        panel.was_open = true;
        if panel.offer.semantic_target {
            panel.target_tab_latched_during_open = true;
        }
        panel.push_action(DiscoveryUiAction::RefreshState);
        // Images may have arrived since Review was last listed, and switching
        // to its tab later only loads a list that is empty.
        if panel.workspace == DiscoveryWorkspace::Review || !panel.review.items.is_empty() {
            panel.request_review_reload(true);
        }
    } else if !open && panel.was_open {
        panel.was_open = false;
        panel.target_tab_latched_during_open = false;
        panel.review.preview_digest = None;
        panel.review.last_tile_click = None;
        panel.preview_source_focused = false;
        panel.target.drag = None;
        if tile_menu.is_open() {
            tile_menu.close();
        }
    }

    if !open {
        return;
    }

    // Clamp workspace if Target tab is unavailable.
    if !panel.show_target_tab() && panel.workspace == DiscoveryWorkspace::Target {
        panel.workspace = DiscoveryWorkspace::Pools;
    }

    // 1. Menu combobox pick handling (`DiscoverDestination` & `DiscoverSampler`, H6).
    if let Some(owner) = combo.owner() {
        if matches!(
            owner,
            ComboOwner::DiscoverDestination | ComboOwner::DiscoverSampler
        ) {
            for (interaction, button) in &combo_buttons {
                if let (Interaction::Pressed, ViewerUiButton::MenuComboOption(row)) =
                    (interaction, button)
                {
                    let current = match owner {
                        ComboOwner::DiscoverDestination => combo_state.destination.as_ref(),
                        ComboOwner::DiscoverSampler => combo_state.sampler.as_ref(),
                        _ => None,
                    };
                    if !combo.still_offered(current) {
                        combo.close();
                        break;
                    }
                    if let Some((picked_owner, value)) = combo.pick(*row) {
                        match picked_owner {
                            ComboOwner::DiscoverDestination => {
                                review::set_destination(&mut panel, value);
                            }
                            ComboOwner::DiscoverSampler => {
                                target::request_sampler_change(&mut panel, &value);
                            }
                            _ => {}
                        }
                    }
                    break;
                }
            }
        }
    }

    // 2. Workspace tab clicks.
    for (interaction, seg) in &tab_segs {
        if *interaction == Interaction::Pressed {
            if seg.0 == DiscoveryWorkspace::Target && !panel.show_target_tab() {
                continue;
            }
            if panel.workspace != seg.0 {
                switch_workspace(&mut panel, seg.0, &mut combo);
            }
            break;
        }
    }

    // 3. Header Job chip click -> Pools & Search.
    if job_chips.iter().any(|i| *i == Interaction::Pressed) {
        switch_workspace(&mut panel, DiscoveryWorkspace::Pools, &mut combo);
    }

    // 4. Persistent Undo strip button -> E4 undo discard.
    if undo_btns.iter().any(|i| *i == Interaction::Pressed) && !panel.review.undo_in_flight {
        if let Some(token) = panel.review.held.as_ref().map(|h| h.undo_token.clone()) {
            panel.review.undo_in_flight = true;
            panel.push_action(DiscoveryUiAction::UndoDiscard { undo_token: token });
        }
    }

    // 5. Workspace switching keyboard shortcuts in `ActionContext::Discovery` (§12).
    if !controls.typing() && !combo.is_open() {
        let workspaces = panel.visible_workspaces();
        if !workspaces.is_empty() {
            let cur_idx = workspaces
                .iter()
                .position(|&w| w == panel.workspace)
                .unwrap_or(0);
            if controls.just_pressed(KeyAction::DiscoverNextWorkspace) {
                let next = workspaces[(cur_idx + 1) % workspaces.len()];
                switch_workspace(&mut panel, next, &mut combo);
            } else if controls.just_pressed(KeyAction::DiscoverPrevWorkspace) {
                let prev = workspaces[(cur_idx + workspaces.len() - 1) % workspaces.len()];
                switch_workspace(&mut panel, prev, &mut combo);
            } else if controls.just_pressed(KeyAction::DiscoverWorkspace1) {
                if let Some(&ws) = workspaces.first() {
                    switch_workspace(&mut panel, ws, &mut combo);
                }
            } else if controls.just_pressed(KeyAction::DiscoverWorkspace2) {
                if let Some(&ws) = workspaces.get(1) {
                    switch_workspace(&mut panel, ws, &mut combo);
                }
            } else if controls.just_pressed(KeyAction::DiscoverWorkspace3) {
                if let Some(&ws) = workspaces.get(2) {
                    switch_workspace(&mut panel, ws, &mut combo);
                }
            }
        }
    }
}

fn switch_workspace(panel: &mut Panel, next: DiscoveryWorkspace, combo: &mut MenuCombobox) {
    if panel.workspace == next {
        return;
    }
    combo.close();
    panel.workspace = next;
    if next != DiscoveryWorkspace::Review {
        panel.review.preview_digest = None;
        panel.review.last_tile_click = None;
        panel.preview_source_focused = false;
    } else if panel.review.items.is_empty() && !panel.review.page_in_flight {
        panel.request_review_reload(true);
    }
}

/// True when `point` lies outside any ancestor clip rectangle.
fn clipped_by_ancestor(
    point: Vec2,
    entity: Entity,
    clipping: &Query<(&ComputedNode, &UiGlobalTransform, &Node)>,
    child_of: &Query<&ChildOf, Without<OverrideClip>>,
) -> bool {
    let Ok(child_of_component) = child_of.get(entity) else {
        return false;
    };
    let parent = child_of_component.parent();
    if let Ok((computed_node, transform, node)) = clipping.get(parent) {
        if !computed_node
            .resolve_clip_rect(node.overflow, node.overflow_clip_margin)
            .contains(transform.inverse().transform_point2(point))
        {
            return true;
        }
    }
    clipped_by_ancestor(point, parent, clipping, child_of)
}

type DiscoverPointerNodeQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static ComputedNode,
        &'static UiGlobalTransform,
        &'static ComputedUiTargetCamera,
        Option<&'static InheritedVisibility>,
        Option<&'static FocusPolicy>,
        Option<&'static mut Interaction>,
        Option<&'static mut RelativeCursorPosition>,
    ),
>;

#[derive(Clone, Copy)]
struct DiscoverPointerHit {
    entity: Entity,
    stack_index: u32,
    has_interaction: bool,
    focus_policy: FocusPolicy,
}

/// Feeds the in-world Discover UI the pointer mapped from the gallery billboard.
///
/// Bevy's focus system only supports cameras rendering to a window, so this
/// mirrors its hover/press rules for the offscreen UI camera: relative cursor
/// positions for sliders and scrollbar tracks, hover/press edges for buttons,
/// and a pressed-node memory across held frames for drag controls.
pub fn apply_discover_pointer(
    pause: Res<PauseMenuState>,
    in_world: Option<Res<DiscoverInWorld>>,
    mut pointer: Option<ResMut<DiscoverUiPointer>>,
    mouse: Option<Res<ButtonInput<MouseButton>>>,
    mut nodes: DiscoverPointerNodeQuery,
    clipping: Query<(&ComputedNode, &UiGlobalTransform, &Node)>,
    child_of: Query<&ChildOf, Without<OverrideClip>>,
) {
    let world = in_world.as_deref();
    let camera = world
        .filter(|world| world.enabled)
        .and_then(|world| world.camera);
    let cursor = pointer
        .as_deref()
        .filter(|_| pause.discovering())
        .and_then(|pointer| pointer.cursor);
    let active = camera.is_some() && cursor.is_some();
    let mouse_clicked = mouse
        .as_deref()
        .is_some_and(|mouse| mouse.just_pressed(MouseButton::Left));
    let mouse_held = mouse
        .as_deref()
        .is_some_and(|mouse| mouse.pressed(MouseButton::Left));
    let mouse_released = mouse
        .as_deref()
        .is_some_and(|mouse| mouse.just_released(MouseButton::Left));

    if let Some(pointer) = pointer.as_deref_mut() {
        pointer.released = None;
        if camera.is_none() || !pause.discovering() {
            pointer.pressed = None;
        } else if mouse_released {
            pointer.released = pointer.pressed.take();
        } else if !mouse_held {
            pointer.pressed = None;
        }
        if !active && !pointer.ui_click && pointer.pressed.is_none() && pointer.released.is_none() {
            pointer.over_ui = false;
        }
    }

    let Some(pointer) = pointer.as_deref_mut() else {
        return;
    };
    let Some(camera) = camera else {
        return;
    };

    let mut hovered: Vec<DiscoverPointerHit> = Vec::new();
    for (
        entity,
        computed,
        transform,
        target_camera,
        visibility,
        focus_policy,
        interaction,
        relative_cursor,
    ) in &mut nodes
    {
        if target_camera.get() != Some(camera) {
            continue;
        }
        if !active {
            if let Some(mut relative_cursor) = relative_cursor {
                let next = RelativeCursorPosition {
                    cursor_over: false,
                    normalized: None,
                };
                if *relative_cursor != next {
                    *relative_cursor = next;
                }
            }
            if let Some(mut interaction) = interaction {
                if *interaction != Interaction::None {
                    *interaction = Interaction::None;
                }
            }
            continue;
        }
        let cursor = cursor.unwrap();
        let inv_scale = computed.inverse_scale_factor();
        let physical_cursor = if inv_scale.is_finite() && inv_scale > 0.0 {
            cursor / inv_scale
        } else {
            cursor
        };
        let visible = visibility.is_none_or(|visibility| visibility.get());
        let contains = visible
            && computed.size() != Vec2::ZERO
            && computed.contains_point(*transform, physical_cursor)
            && !clipped_by_ancestor(physical_cursor, entity, &clipping, &child_of);
        let normalized = computed.normalize_point(*transform, physical_cursor);
        if let Some(mut relative_cursor) = relative_cursor {
            let next = RelativeCursorPosition {
                cursor_over: contains,
                normalized,
            };
            if *relative_cursor != next {
                *relative_cursor = next;
            }
        }
        if contains {
            hovered.push(DiscoverPointerHit {
                entity,
                stack_index: computed.stack_index,
                has_interaction: interaction.is_some(),
                focus_policy: focus_policy.copied().unwrap_or(FocusPolicy::Block),
            });
        } else if let Some(mut interaction) = interaction {
            if *interaction != Interaction::None {
                *interaction = Interaction::None;
            }
        }
    }

    if !active {
        return;
    }

    hovered.sort_by(|left, right| right.stack_index.cmp(&left.stack_index));
    let mut prefix_len = hovered.len();
    let mut pressed_target = None;
    for (index, hit) in hovered.iter().enumerate() {
        if hit.has_interaction
            && (pressed_target.is_none() || hit.focus_policy == FocusPolicy::Block)
        {
            pressed_target = Some(hit.entity);
        }
        if hit.focus_policy == FocusPolicy::Block {
            prefix_len = index + 1;
            break;
        }
    }
    if mouse_clicked {
        pointer.pressed = pressed_target;
    }
    if let Some(entity) = pointer.pressed {
        if nodes.get(entity).is_err() {
            pointer.pressed = None;
        }
    }
    // A winning surface ray hit always claims pointer ownership across the
    // whole gallery quad, even in the cut corners the scene shows through, so
    // clicks and scroll never leak to pictures or fly speed behind it.
    pointer.over_ui = true;

    for (index, hit) in hovered.iter().enumerate() {
        if !hit.has_interaction {
            continue;
        }
        let next = if index >= prefix_len {
            Interaction::None
        } else if mouse_clicked {
            Interaction::Pressed
        } else {
            Interaction::Hovered
        };
        if let Ok((_, _, _, _, _, _, Some(mut interaction), _)) = nodes.get_mut(hit.entity) {
            // Re-mark `Pressed` on every fresh click edge so fast consecutive-frame
            // double-clicks always trigger `Changed<Interaction>`.
            if *interaction != next || (mouse_clicked && next == Interaction::Pressed) {
                *interaction = next;
            }
        }
    }
}

#[allow(clippy::type_complexity)]
fn sync_shell_header(
    mut panel: ResMut<Panel>,
    pause: Res<PauseMenuState>,
    in_world: Option<Res<DiscoverInWorld>>,
    theme: Res<HudTheme>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut header_q: ParamSet<(
        Query<&mut HudSegmented, With<DiscoverHeaderTabs>>,
        Query<(&DiscoverTabSegment, &mut Node)>,
        Query<(&mut Node, &mut Text), With<DiscoverReviewTabBadge>>,
        Query<&mut Node, With<DiscoverHeaderJobChip>>,
        Query<(&mut StatusLamp, &mut LampAnimation), With<DiscoverHeaderJobLamp>>,
        Query<&mut Text, With<DiscoverHeaderJobText>>,
    )>,
) {
    if !pause.discovering() {
        return;
    }
    let win_w = crate::interface_window_width(&windows, in_world.as_deref(), &pause);
    let compact = win_w <= theme.responsive.compact_max_width_px;
    if panel.compact != compact {
        panel.compact = compact;
    }

    let show_target = panel.show_target_tab();
    let sel_seg = match panel.workspace {
        DiscoveryWorkspace::Target if show_target => 0,
        DiscoveryWorkspace::Pools => 1,
        DiscoveryWorkspace::Review => 2,
        DiscoveryWorkspace::Target => 1,
    };
    for seg in &mut header_q.p0() {
        seg.map_unchanged(|seg| &mut seg.selected)
            .set_if_neq(sel_seg);
    }
    for (seg, mut node) in &mut header_q.p1() {
        let display = if seg.0 == DiscoveryWorkspace::Target {
            display_if(show_target)
        } else {
            Display::Flex
        };
        set!(node.display = display);
    }

    let pending = panel.effective_pending_count();
    for (mut node, mut text) in &mut header_q.p2() {
        set!(node.display = display_if(pending > 0));
        let s = if pending > 0 {
            pending.to_string()
        } else {
            String::new()
        };
        crate::set_text_if_neq(&mut text, s);
    }

    let job_info = panel.pools.job.as_ref().map(|j| {
        let (tone, lit, anim, status) = if !j.finished {
            (LampTone::Live, true, LampAnimation::LivePulse, "Searching")
        } else if j.cancelled {
            (
                LampTone::Hardware,
                false,
                LampAnimation::Static,
                "Cancelled",
            )
        } else {
            (LampTone::Ok, true, LampAnimation::Static, "Search finished")
        };
        (
            tone,
            lit,
            anim,
            format!("{status} \u{00b7} {} staged", j.staged),
        )
    });
    for mut n in &mut header_q.p3() {
        set!(n.display = display_if(job_info.is_some()));
    }
    if let Some((tone, lit, anim, label)) = job_info {
        for (mut lamp, mut la) in &mut header_q.p4() {
            let next_lamp = StatusLamp { tone, lit };
            lamp.set_if_neq(next_lamp);
            la.set_if_neq(anim);
        }
        for mut t in &mut header_q.p5() {
            crate::set_text_if_neq(&mut t, &label);
        }
    }
}

#[allow(clippy::type_complexity)]
fn sync_shell_bars(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    time: Option<Res<Time<Real>>>,
    mut bars_q: ParamSet<(
        Query<&mut Node, With<DiscoverUndoStrip>>,
        Query<&mut Text, With<DiscoverUndoText>>,
        Query<&mut HudKey, With<DiscoverUndoButton>>,
        Query<&mut Text, With<DiscoverUndoButtonLabel>>,
        Query<&mut Node, With<DiscoverActionBar>>,
        Query<&mut Node, With<DiscoverToastChip>>,
        Query<&mut Text, With<DiscoverToastText>>,
    )>,
) {
    if !pause.discovering() {
        return;
    }
    let compact = panel.compact;
    let now = time.as_deref().map_or(0.0, Time::elapsed_secs_f64);
    let held = panel.review.held.clone();
    for mut n in &mut bars_q.p0() {
        set!(n.display = display_if(held.is_some()));
    }
    if let Some(h) = held {
        let left = h.seconds_left(now);
        let leaf = destination_leaf(&h.destination_id);
        let saved_prefix = if h.saved > 0 {
            format!("Saved {} to {leaf}/ \u{00b7} ", h.saved)
        } else {
            String::new()
        };
        let suffix = if compact {
            ""
        } else {
            " \u{00b7} held until the timer ends or you save again"
        };
        let msg = format!("{saved_prefix}discarded {}{suffix}", h.discarded);
        for mut t in &mut bars_q.p1() {
            if t.0 != msg {
                t.0 = msg.clone();
            }
        }
        for mut k in &mut bars_q.p2() {
            set!(k.disabled = panel.review.undo_in_flight);
        }
        let btn_lbl = if panel.review.undo_in_flight {
            "Undoing\u{2026}".to_owned()
        } else {
            format!("Undo discard \u{00b7} {left}s")
        };
        for mut t in &mut bars_q.p3() {
            if t.0 != btn_lbl {
                t.0 = btn_lbl.clone();
            }
        }
    }

    let bar_h = if compact {
        ACTION_BAR_HEIGHT_COMPACT
    } else {
        ACTION_BAR_HEIGHT_REGULAR
    };
    let bar_pad = if compact {
        UiRect::new(Val::Px(10.0), Val::Px(8.0), Val::Px(4.0), Val::Px(4.0))
    } else {
        UiRect::new(Val::Px(12.0), Val::Px(10.0), Val::Px(6.0), Val::Px(6.0))
    };
    for mut n in &mut bars_q.p4() {
        set!(n.min_height = Val::Px(bar_h));
        set!(n.height = Val::Px(bar_h));
        set!(n.padding = bar_pad);
    }

    let toast_msg = panel.review.toast.as_ref().map(|(m, _)| m.clone());
    for mut n in &mut bars_q.p5() {
        set!(n.display = display_if(toast_msg.is_some()));
    }
    if let Some(msg) = toast_msg {
        for mut t in &mut bars_q.p6() {
            if t.0 != msg {
                t.0 = msg.clone();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opening_2d_discover_sets_menu_open_in_same_frame() {
        let mut app = App::new();
        let mut panel = Panel::default();
        panel.offer.crawlers.push(spatial_api::CrawlerOffer {
            generation: (1, 1),
            plugin_id: "gallery".into(),
            label: "Gallery".into(),
        });
        app.insert_resource(panel)
            .init_resource::<PauseMenuState>()
            .insert_resource(DiscoverInWorld {
                enabled: false,
                ..default()
            })
            .init_resource::<crate::UiInputCapture>()
            .init_resource::<TextEntry>()
            .init_resource::<ControlPanelState>()
            .add_systems(Update, input);

        app.world_mut().spawn((
            Button,
            Interaction::Pressed,
            ViewerUiButton::Discover(Action::Open),
        ));
        app.update();

        assert!(app.world().resource::<PauseMenuState>().discovering());
        assert!(
            app.world().resource::<crate::UiInputCapture>().menu_open,
            "opening 2D Discover must set menu_open immediately in the same Update frame"
        );
    }
}
