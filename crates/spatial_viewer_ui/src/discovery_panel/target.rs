//! Target workspace: 3D perspective viewport shell, crisp UI overlays (top/bottom
//! bands, pole labels, target reticle, dotted ray, ticks, TARGET tag, tether,
//! X-ray ghost, locked-direction badges), pointer/wheel/keyboard aiming & orbiting,
//! and the scrolling Axes / Direction / Force / Mix controls column.

use std::f64::consts::PI;

use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::prelude::*;
use bevy::ui::{RelativeCursorPosition, UiGlobalTransform};
use bevy::window::{PrimaryWindow, SystemCursorIcon};
use spatial_api::{ControlOption, DisplayCoord, SamplerState, TargetAxes};
use spatial_theme::Rgba;

use super::math::{
    begin_aim_drag, begin_sphere_drag, classify_target_readout, drag_aim, format_signed_component,
    layout_pole_labels, neighbor_framing_radius, place_neighbors, place_target_tag,
    pole_label_text, project_or_pin_target, safe_rect, v_mul, v_norm, v_rotate, want_frame,
    zoom_max, Box2, CameraSnapshot, OverlayEnv, Point2, PoleLabelWanted, TargetReadoutKind,
    CLICK_DRAG_THRESHOLD_PX, DEFAULT_NEIGHBOR_CAP, MAX_DIRECTIONS, MAX_FORCE, ORBIT_RAD_PER_PX,
    PITCH_LIMIT_RAD, POLE_ANCHOR_RADIUS, ZOOM_MIN,
};
use super::state::{
    DiscoverInWorld, DiscoverUiPointer, DiscoveryUiAction, DiscoveryWorkspace, Panel, TargetPhase,
    TargetViewportTexture, ViewportDrag,
};

#[derive(bevy::ecs::system::SystemParam)]
pub(crate) struct TargetWorldPointer<'w, 's> {
    windows: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
    in_world: Option<Res<'w, DiscoverInWorld>>,
    discover_pointer: Option<Res<'w, DiscoverUiPointer>>,
    active_slider: Option<Res<'w, crate::menu_style::ActiveMenuSlider>>,
    mouse_buttons: Option<Res<'w, ButtonInput<MouseButton>>>,
}
use crate::choice_control::{
    logical_rect, ComboChoices, ComboOwner, DiscoverComboState, MenuCombobox,
};
use crate::ellipsize::{ellipsize_for_fonts, measure_text_width_with_fonts, EllipsisMode};
use crate::hover_tip::{HoverTip, HoverTipAnchor};
use crate::hud_style::{
    floating_drop_shadow, ui_color, Chassis, EngravedLabel, HudAccent, HudFonts, HudIcon, HudKey,
    HudKeyLabel, HudSegmented, HudTheme, HudToggle, LabelInk, LampAnimation, LampTone, StatusLamp,
    TextRole,
};
use crate::input_bindings::{Action, ControlInput, UiPointerInput};
use crate::menu_style::{
    is_slider_captured, key_node, slider_drag_fraction, spawn_chip_with, spawn_key,
    spawn_menu_body, spawn_segmented_with, spawn_slider_with_head, spawn_tray, FocusRing, MenuInk,
    MenuScrollBody, MenuSlider, MenuText, UiCursor, WheelCaptureArea, SMALL_KEY_HEIGHT,
    TOGGLE_SIZE,
};
use crate::set;
use crate::text_entry::{TextEntry, TextEntryBox, TextEntryTarget, TARGET_POLE_COUNT};
use crate::text_field_view::{spawn_text_field_viewport_with_extra, TextFieldBinding};
use crate::{display_if, PauseMenuState, PauseScreen, ViewerUiButton};

const MAX_SAMPLER_SEGMENTS: usize = 5;
const POLE_PLACEHOLDERS: [[&str; 2]; 3] = [
    ["e.g. dark", "e.g. bright"],
    ["e.g. empty", "e.g. crowded"],
    ["e.g. sketch", "e.g. photo"],
];
const AXIS_LETTERS: [&str; 3] = ["X", "Y", "Z"];
const TARGET_TAG_W: f64 = 48.0;
const TARGET_TAG_H: f64 = 16.0;
const OVERLAY_LINE_SEGMENTS: usize = 12;

// ---------------------------------------------------------------------------
// Marker components
// ---------------------------------------------------------------------------

#[derive(Component)]
pub struct TargetWorkspaceRoot;

#[derive(Component)]
pub struct TargetViewportContainer;

#[derive(Component)]
pub struct TargetViewportImage;

#[derive(Component)]
pub struct TargetControlsColumn;

#[derive(Component)]
pub struct TargetMixedTray;

#[derive(Component)]
pub struct TargetMixedLayoutText;

#[derive(Component)]
pub struct TargetNoSeedView;

#[derive(Component)]
pub struct TargetErrorTray;

#[derive(Component)]
pub struct TargetErrorText;

#[derive(Component)]
pub struct TargetErrorActionButton;

#[derive(Component)]
pub struct TargetErrorActionLabel;

#[derive(Component)]
pub struct TargetProviderLostChip;

#[derive(Component)]
pub struct TargetSeedChip;

#[derive(Component)]
pub struct TargetSeedChipText;

#[derive(Component)]
pub struct TargetFittingChip;

#[derive(Component)]
pub struct TargetFittingChipText;

#[derive(Component)]
pub struct TargetNeighborsLabel;

#[derive(Component)]
pub struct TargetNeighborsToggle;

#[derive(Component)]
pub struct TargetResetViewButton;

#[derive(Component)]
pub struct TargetResetViewLabel;

#[derive(Component)]
pub struct TargetHintLine;

#[derive(Component)]
pub struct TargetStatusChip;

#[derive(Component)]
pub struct TargetStatusLamp;

#[derive(Component)]
pub struct TargetStatusText;

#[derive(Component)]
pub struct TargetSpaceLabel;

#[derive(Component)]
pub struct TargetSamplerSegmented;

#[derive(Component)]
pub struct TargetSamplerSegmentButton(pub usize);

#[derive(Component)]
pub struct TargetSamplerSegmentLabel(pub usize);

#[derive(Component)]
pub struct TargetSamplerSingleRow;

#[derive(Component)]
pub struct TargetSamplerSingleToggle;

#[derive(Component)]
pub struct TargetSamplerSingleLabel;

#[derive(Component)]
pub struct TargetSamplerUnavailableWell;

#[derive(Component)]
pub struct TargetSamplerComboButton;

#[derive(Component)]
pub struct TargetSamplerComboLabel;

#[derive(Component)]
pub struct TargetAxisBadge(pub usize);

#[derive(Component)]
pub struct TargetPoleWell(pub u8);

#[derive(Component)]
pub struct TargetPoleText(pub u8);

#[derive(Component)]
pub struct TargetPolePlaceholder(pub u8);

#[derive(Component)]
pub struct TargetPoleDraftLamp(pub u8);

#[derive(Component)]
pub struct TargetPoleClearButton(pub u8);

#[derive(Component)]
pub struct TargetPoleSwapButton(pub usize);

#[derive(Component)]
pub struct TargetFlipButton;

#[derive(Component)]
pub struct TargetDirectionSlider(pub usize);

#[derive(Component)]
pub struct TargetDirectionFill(pub usize);

#[derive(Component)]
pub struct TargetDirectionTitle(pub usize);

#[derive(Component)]
pub struct TargetDirectionReadout(pub usize);

#[derive(Component)]
pub struct TargetForceSlider;

#[derive(Component)]
pub struct TargetForceFill;

#[derive(Component)]
pub struct TargetForceReadout;

#[derive(Component)]
pub struct TargetAddDirectionButton;

#[derive(Component)]
pub struct TargetMixSingleHint;

#[derive(Component)]
pub struct TargetMixLimitNote;

#[derive(Component)]
pub struct TargetMixListContainer;

#[derive(Component)]
pub struct TargetMixRow(pub usize);

#[derive(Component)]
pub struct TargetMixBadge(pub usize);

#[derive(Component)]
pub struct TargetMixBadgeText(pub usize);

#[derive(Component)]
pub struct TargetMixSummary(pub usize);

#[derive(Component)]
pub struct TargetMixLiveTag(pub usize);

#[derive(Component)]
pub struct TargetMixUnavailPill(pub usize);

#[derive(Component)]
pub struct TargetMixUnavailPillText(pub usize);

#[derive(Component)]
pub struct TargetMixUnavailNote(pub usize);

#[derive(Component)]
pub struct TargetMixRemoveButton(pub usize);

#[derive(Component)]
pub struct TargetMixWeightSlider(pub usize);

#[derive(Component)]
pub struct TargetMixWeightFill(pub usize);

#[derive(Component)]
pub struct TargetMixWeightReadout(pub usize);

#[derive(Component)]
pub struct TargetPoleOverlayButton {
    pub axis: usize,
    pub positive: bool,
}

#[derive(Component)]
pub struct TargetPoleOverlayText {
    pub axis: usize,
    pub positive: bool,
}

#[derive(Component)]
pub struct TargetReticleRing;

#[derive(Component)]
pub struct TargetReticleTick(pub usize);

#[derive(Component)]
pub struct TargetTagOverlay;

#[derive(Component)]
pub struct TargetRayDot(pub usize);

#[derive(Component)]
pub struct TargetForceTick(pub usize);

#[derive(Component)]
pub struct TargetTetherDot(pub usize);

#[derive(Component)]
pub struct TargetXrayRing;

#[derive(Component)]
pub struct TargetXrayDot(pub usize);

#[derive(Component)]
pub struct TargetLockedBadge(pub usize);

#[derive(Component)]
pub struct TargetLockedBadgeText(pub usize);

#[derive(Component)]
pub struct TargetNeighborHoverTip;

// Action bar markers for Target workspace
#[derive(Component)]
pub struct TargetFooterSet;

#[derive(Component)]
pub struct TargetFooterSeedThumb;

#[derive(Component)]
pub struct TargetFooterSeedName;

#[derive(Component)]
pub struct TargetFooterWarnLamp;

#[derive(Component)]
pub struct TargetFooterStatus;

#[derive(Component)]
pub struct TargetFooterToPoolsButton;

#[derive(Component)]
pub struct TargetFooterPrimaryButton;

#[derive(Component)]
pub struct TargetFooterPrimaryLabel;

/// Cached per-frame projected viewport overlay rectangles for hit testing and
/// headless layout assertions (§14).
#[derive(Resource, Default, Clone, Debug)]
pub struct TargetViewportOverlayLayout {
    pub viewport_size: Vec2,
    pub seed_rect: Option<Box2>,
    pub handle_center: Option<Point2>,
    /// Projected `(barb_tail, nose_tip, barb_half_width_px)` of the 3D split-tip
    /// arrowhead so clicking anywhere on the visible wings or tip grabs cleanly.
    pub handle_head_segment: Option<(Point2, Point2, f64)>,
    pub handle_radius: f64,
    pub handle_back: bool,
    pub pole_rects: [Option<Box2>; 6],
    pub target_tag_rect: Option<Box2>,
    pub reticle_center: Option<Point2>,
    pub reticle_merged: bool,
    pub neighbor_rects: Vec<(usize, Box2, f64)>,
}

impl TargetViewportOverlayLayout {
    /// Returns true when `p` (viewport-local px) lies inside the live arrowhead's
    /// hit region, covering both the nominal handle circle and the full visible
    /// split-tip barbs and nose.
    pub fn hits_handle(&self, cam: &CameraSnapshot, p: Point2) -> bool {
        let base_r = cam.handle_hit_radius(self.handle_radius);
        if self.handle_center.is_some_and(|hc| p.dist(hc) <= base_r) {
            return true;
        }
        if let Some((a, b, barb_r)) = self.handle_head_segment {
            let hit_r = base_r.max(barb_r + 3.0);
            let abx = b.x - a.x;
            let aby = b.y - a.y;
            let len2 = abx * abx + aby * aby;
            let t = if len2 > 1e-9 {
                (((p.x - a.x) * abx + (p.y - a.y) * aby) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let closest = Point2::new(a.x + abx * t, a.y + aby * t);
            if p.dist(closest) <= hit_r {
                return true;
            }
        }
        false
    }
}

// ---------------------------------------------------------------------------
// Spawn
// ---------------------------------------------------------------------------

pub(crate) fn spawn(body: &mut ChildSpawnerCommands) {
    body.spawn((
        Node {
            display: Display::None,
            width: Val::Percent(100.0),
            height: Val::Percent(100.0),
            min_width: Val::Px(0.0),
            min_height: Val::Px(0.0),
            column_gap: Val::Px(12.0),
            row_gap: Val::Px(10.0),
            ..default()
        },
        TargetWorkspaceRoot,
    ))
    .with_children(|ws| {
        spawn_viewport(ws);
        spawn_controls_column(ws);
        spawn_mixed_space_tray(ws);
        spawn_no_seed_view(ws);
    });
}

fn spawn_viewport(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn((
            Button,
            Node {
                flex_grow: 1.0,
                flex_shrink: 1.0,
                min_width: Val::Px(0.0),
                height: Val::Percent(100.0),
                min_height: Val::Px(0.0),
                overflow: Overflow::clip(),
                position_type: PositionType::Relative,
                ..default()
            },
            Chassis::tray(),
            RelativeCursorPosition::default(),
            WheelCaptureArea,
            FocusRing::default(),
            HoverTip::default(),
            HoverTipAnchor::default(),
            TargetViewportContainer,
        ))
        .with_children(|vp| {
            // 3D rendered perspective image.
            vp.spawn((
                ImageNode::default(),
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(0.0),
                    top: Val::Px(0.0),
                    width: Val::Percent(100.0),
                    height: Val::Percent(100.0),
                    ..default()
                },
                TargetViewportImage,
            ));

            // 2D overlay primitives (dotted ray, force ticks, tether, X-ray ghost, reticle, tag, locked discs).
            for i in 0..OVERLAY_LINE_SEGMENTS {
                vp.spawn((
                    Node {
                        display: Display::None,
                        position_type: PositionType::Absolute,
                        width: Val::Px(3.0),
                        height: Val::Px(3.0),
                        border_radius: BorderRadius::all(Val::Px(99.0)),
                        ..default()
                    },
                    BackgroundColor(Color::NONE),
                    TargetRayDot(i),
                ));
                vp.spawn((
                    Node {
                        display: Display::None,
                        position_type: PositionType::Absolute,
                        width: Val::Px(3.0),
                        height: Val::Px(3.0),
                        border_radius: BorderRadius::all(Val::Px(99.0)),
                        ..default()
                    },
                    BackgroundColor(Color::NONE),
                    TargetTetherDot(i),
                ));
                vp.spawn((
                    Node {
                        display: Display::None,
                        position_type: PositionType::Absolute,
                        width: Val::Px(3.0),
                        height: Val::Px(3.0),
                        border_radius: BorderRadius::all(Val::Px(99.0)),
                        ..default()
                    },
                    BackgroundColor(Color::NONE),
                    TargetXrayDot(i),
                ));
            }
            for i in 0..5 {
                vp.spawn((
                    Node {
                        display: Display::None,
                        position_type: PositionType::Absolute,
                        width: Val::Px(6.0),
                        height: Val::Px(6.0),
                        border: UiRect::all(Val::Px(1.5)),
                        border_radius: BorderRadius::all(Val::Px(99.0)),
                        ..default()
                    },
                    BorderColor::all(Color::NONE),
                    TargetForceTick(i),
                ));
            }
            // X-ray ghost ring when handle is occluded behind seed or neighbor card.
            vp.spawn((
                Node {
                    display: Display::None,
                    position_type: PositionType::Absolute,
                    border: UiRect::all(Val::Px(1.5)),
                    border_radius: BorderRadius::all(Val::Px(999.0)),
                    ..default()
                },
                BorderColor::all(Color::NONE),
                TargetXrayRing,
            ));
            // Target reticle ring + 4 cross ticks.
            vp.spawn((
                Node {
                    display: Display::None,
                    position_type: PositionType::Absolute,
                    border: UiRect::all(Val::Px(1.6)),
                    border_radius: BorderRadius::all(Val::Px(999.0)),
                    ..default()
                },
                BorderColor::all(Color::NONE),
                TargetReticleRing,
            ));
            for i in 0..4 {
                vp.spawn((
                    Node {
                        display: Display::None,
                        position_type: PositionType::Absolute,
                        ..default()
                    },
                    BackgroundColor(Color::NONE),
                    TargetReticleTick(i),
                ));
            }
            // TARGET tag chip (48x16 px).
            vp.spawn((
                Node {
                    display: Display::None,
                    position_type: PositionType::Absolute,
                    width: Val::Px(TARGET_TAG_W as f32),
                    height: Val::Px(TARGET_TAG_H as f32),
                    justify_content: JustifyContent::Center,
                    align_items: AlignItems::Center,
                    border_radius: BorderRadius::all(Val::Px(5.0)),
                    overflow: Overflow::clip(),
                    ..default()
                },
                BackgroundColor(Color::NONE),
                TargetTagOverlay,
            ))
            .with_child((
                Text::new("TARGET"),
                TextLayout::new_with_no_wrap(),
                MenuText::new(TextRole::Label, MenuInk::Highlight),
            ));

            // Locked-direction numbered discs (pooled up to 16 immediately; more rarely needed).
            for i in 0..16 {
                vp.spawn((
                    Node {
                        display: Display::None,
                        position_type: PositionType::Absolute,
                        width: Val::Px(16.0),
                        height: Val::Px(16.0),
                        border_radius: BorderRadius::all(Val::Px(99.0)),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        ..default()
                    },
                    BackgroundColor(Color::NONE),
                    TargetLockedBadge(i),
                ))
                .with_child((
                    Text::new(format!("{}", i + 1)),
                    TextLayout::new_with_no_wrap(),
                    MenuText::font_only(TextRole::Label),
                    TargetLockedBadgeText(i),
                ));
            }

            // 6 clickable pole labels positioned by `layout_pole_labels`.
            for axis in 0..3 {
                for positive in [false, true] {
                    vp.spawn((
                        Button,
                        Node {
                            display: Display::None,
                            position_type: PositionType::Absolute,
                            height: Val::Px(18.0),
                            padding: UiRect::horizontal(Val::Px(6.0)),
                            align_items: AlignItems::Center,
                            border_radius: BorderRadius::all(Val::Px(6.0)),
                            overflow: Overflow::clip(),
                            ..default()
                        },
                        BackgroundColor(Color::NONE),
                        HoverTip::default(),
                        TargetPoleOverlayButton { axis, positive },
                    ))
                    .with_child((
                        Text::default(),
                        TextLayout::new_with_no_wrap(),
                        MenuText::font_only(TextRole::Control),
                        TargetPoleOverlayText { axis, positive },
                    ));
                }
            }

            // Top overlay flex band (28 px tall, 8 px from top, 10 px side insets).
            vp.spawn(Node {
                position_type: PositionType::Absolute,
                top: Val::Px(8.0),
                left: Val::Px(10.0),
                right: Val::Px(10.0),
                height: Val::Px(28.0),
                align_items: AlignItems::Center,
                column_gap: Val::Px(8.0),
                ..default()
            })
            .with_children(|top| {
                // Seed chip (left, shrinks & ellipsizes; hidden in compact).
                top.spawn((
                    Node {
                        height: Val::Px(22.0),
                        padding: UiRect::horizontal(Val::Px(9.0)),
                        column_gap: Val::Px(6.0),
                        align_items: AlignItems::Center,
                        flex_shrink: 1.0,
                        min_width: Val::Px(0.0),
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    Chassis::floating().with_radius(999.0),
                    floating_drop_shadow(),
                    HoverTip::default(),
                    TargetSeedChip,
                ))
                .with_children(|chip| {
                    chip.spawn((
                        Node {
                            width: Val::Px(5.0),
                            height: Val::Px(5.0),
                            flex_shrink: 0.0,
                            ..default()
                        },
                        StatusLamp {
                            tone: LampTone::Highlight,
                            lit: true,
                        },
                    ));
                    chip.spawn((
                        Text::default(),
                        TextLayout::new_with_no_wrap(),
                        MenuText::new(TextRole::Control, MenuInk::PRIMARY),
                        TargetSeedChipText,
                    ));
                });

                // Fitting / Opening chip (hidden unless opening or fitting).
                top.spawn((
                    Node {
                        display: Display::None,
                        height: Val::Px(22.0),
                        padding: UiRect::horizontal(Val::Px(9.0)),
                        column_gap: Val::Px(6.0),
                        align_items: AlignItems::Center,
                        flex_shrink: 1.0,
                        min_width: Val::Px(0.0),
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    Chassis::floating().with_radius(999.0),
                    floating_drop_shadow(),
                    TargetFittingChip,
                ))
                .with_children(|chip| {
                    chip.spawn((
                        Node {
                            width: Val::Px(5.0),
                            height: Val::Px(5.0),
                            flex_shrink: 0.0,
                            ..default()
                        },
                        StatusLamp {
                            tone: LampTone::Info,
                            lit: true,
                        },
                        LampAnimation::PendingBlink,
                    ));
                    chip.spawn((
                        Text::default(),
                        TextLayout::new_with_no_wrap(),
                        MenuText::new(TextRole::Control, MenuInk::PRIMARY),
                        TargetFittingChipText,
                    ));
                });

                // Spacer
                top.spawn(Node {
                    flex_grow: 1.0,
                    min_width: Val::Px(0.0),
                    ..default()
                });

                // Show neighbors chip (never shrinks).
                top.spawn((
                    Node {
                        height: Val::Px(28.0),
                        padding: UiRect::new(Val::Px(10.0), Val::Px(5.0), Val::Px(0.0), Val::Px(0.0)),
                        column_gap: Val::Px(8.0),
                        align_items: AlignItems::Center,
                        flex_shrink: 0.0,
                        ..default()
                    },
                    Chassis::floating().with_radius(999.0),
                    floating_drop_shadow(),
                    HoverTip::new("Show neighbors (N)"),
                ))
                .with_children(|nb| {
                    nb.spawn((
                        Text::new("Show neighbors"),
                        TextLayout::new_with_no_wrap(),
                        MenuText::new(TextRole::Control, MenuInk::PRIMARY),
                        TargetNeighborsLabel,
                    ));
                    nb.spawn((
                        Button,
                        Node {
                            width: Val::Px(TOGGLE_SIZE.x),
                            height: Val::Px(TOGGLE_SIZE.y),
                            flex_shrink: 0.0,
                            ..default()
                        },
                        HudToggle {
                            on: false,
                            accent: HudAccent::Hardware,
                            disabled: false,
                        },
                        FocusRing::default(),
                        TargetNeighborsToggle,
                    ));
                });

                // Reset view key (never shrinks; icon-only in compact).
                top.spawn((
                    Button,
                    Node {
                        height: Val::Px(SMALL_KEY_HEIGHT),
                        padding: UiRect::horizontal(Val::Px(10.0)),
                        column_gap: Val::Px(6.0),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        flex_shrink: 0.0,
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    HudKey::raised(),
                    FocusRing::default(),
                    HoverTip::new("Reset view (R)"),
                    TargetResetViewButton,
                ))
                .with_children(|btn| {
                    btn.spawn((
                        ImageNode::new(HudIcon::ResetView.handle()),
                        Node {
                            width: Val::Px(14.0),
                            height: Val::Px(14.0),
                            flex_shrink: 0.0,
                            ..default()
                        },
                        HudKeyLabel,
                    ));
                    btn.spawn((
                        Text::new("Reset view"),
                        TextLayout::new_with_no_wrap(),
                        HudKeyLabel,
                        TargetResetViewLabel,
                    ));
                });
            });

            // Bottom overlay flex band (22 px tall, 8 px from bottom).
            vp.spawn(Node {
                position_type: PositionType::Absolute,
                bottom: Val::Px(8.0),
                left: Val::Px(10.0),
                right: Val::Px(10.0),
                height: Val::Px(22.0),
                align_items: AlignItems::Center,
                column_gap: Val::Px(8.0),
                ..default()
            })
            .with_children(|bot| {
                bot.spawn((
                    Text::new(
                        "Drag the handle or the sphere: aim \u{00b7} Drag outside / right-drag: orbit \u{00b7} Scroll: zoom",
                    ),
                    TextLayout::new_with_no_wrap(),
                    MenuText::new(TextRole::Label, MenuInk::MUTED),
                    Node {
                        flex_shrink: 1.0,
                        min_width: Val::Px(0.0),
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    TargetHintLine,
                ));
                bot.spawn(Node {
                    flex_grow: 1.0,
                    min_width: Val::Px(0.0),
                    ..default()
                });
                spawn_chip_with(
                    bot,
                    Some(LampTone::Ok),
                    "Not aimed",
                    TargetStatusChip,
                    TargetStatusLamp,
                    TargetStatusText,
                );
            });
        });
}

fn spawn_controls_column(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn((
            Node {
                width: Val::Px(420.0),
                flex_shrink: 0.0,
                height: Val::Percent(100.0),
                min_height: Val::Px(0.0),
                flex_direction: FlexDirection::Column,
                ..default()
            },
            TargetControlsColumn,
        ))
        .with_children(|col| {
            spawn_menu_body(col, PauseScreen::Discover, |scroll| {
                // Provider lost notice (hidden unless ProviderLost).
                scroll
                    .spawn((
                        Node {
                            display: Display::None,
                            width: Val::Percent(100.0),
                            padding: UiRect::all(Val::Px(10.0)),
                            column_gap: Val::Px(8.0),
                            align_items: AlignItems::Center,
                            ..default()
                        },
                        Chassis::tray(),
                        TargetProviderLostChip,
                    ))
                    .with_children(|row| {
                        row.spawn((
                            Node {
                                width: Val::Px(5.0),
                                height: Val::Px(5.0),
                                flex_shrink: 0.0,
                                ..default()
                            },
                            StatusLamp {
                                tone: LampTone::Warning,
                                lit: true,
                            },
                            LampAnimation::PendingBlink,
                        ));
                        row.spawn((
                            Text::new("Target provider unavailable. Waiting to reconnect\u{2026}"),
                            MenuText::body(MenuInk::Warning),
                            Node {
                                flex_shrink: 1.0,
                                ..default()
                            },
                        ));
                    });

                // Error tray (hidden unless TargetPhase::Error).
                scroll
                    .spawn((
                        Node {
                            display: Display::None,
                            width: Val::Percent(100.0),
                            flex_direction: FlexDirection::Column,
                            padding: UiRect::all(Val::Px(12.0)),
                            row_gap: Val::Px(8.0),
                            ..default()
                        },
                        Chassis::tray(),
                        TargetErrorTray,
                    ))
                    .with_children(|err| {
                        err.spawn((
                            Text::default(),
                            MenuText::body(MenuInk::Error),
                            TargetErrorText,
                        ));
                        spawn_key(
                            err,
                            HudKey::raised(),
                            Node {
                                align_self: AlignSelf::FlexStart,
                                height: Val::Px(SMALL_KEY_HEIGHT),
                                ..key_node()
                            },
                            TargetErrorActionButton,
                            (Text::new("Retry"), TargetErrorActionLabel),
                        );
                    });

                spawn_axes_tray(scroll);
                spawn_direction_tray(scroll);
                spawn_force_tray(scroll);
                spawn_mix_tray(scroll);
            });
        });
}

fn spawn_axes_tray(parent: &mut ChildSpawnerCommands) {
    spawn_tray(parent, None).with_children(|tray| {
        // Heading row: AXES + space label.
        tray.spawn(Node {
            width: Val::Percent(100.0),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::SpaceBetween,
            column_gap: Val::Px(8.0),
            ..default()
        })
        .with_children(|head| {
            head.spawn(EngravedLabel::new("Axes").with_ink(LabelInk::Header));
            head.spawn((
                Text::new("Image space"),
                MenuText::new(TextRole::Control, MenuInk::MUTED),
                TargetSpaceLabel,
            ));
        });

        // Sampler row: label + segmented / single / unavailable / combobox variants.
        tray.spawn(Node {
            width: Val::Percent(100.0),
            align_items: AlignItems::Center,
            column_gap: Val::Px(8.0),
            ..default()
        })
        .with_children(|row| {
            row.spawn((
                Text::new("Sampler"),
                MenuText::new(TextRole::Control, MenuInk::SECONDARY),
                Node {
                    width: Val::Px(54.0),
                    flex_shrink: 0.0,
                    ..default()
                },
            ));
            // Variant 1: N-segment HudSegmented (2..=5 options fitting >= 64px).
            row.spawn(Node {
                flex_grow: 1.0,
                min_width: Val::Px(0.0),
                flex_direction: FlexDirection::Column,
                ..default()
            })
            .with_children(|slot| {
                spawn_segmented_with(
                    slot,
                    MAX_SAMPLER_SEGMENTS,
                    HudSegmented {
                        selected: 0,
                        accent: HudAccent::Hardware,
                        disabled: false,
                    },
                    TargetSamplerSegmented,
                    true,
                    |i| (TargetSamplerSegmentButton(i), HoverTip::default()),
                    |i, seg| {
                        seg.spawn((
                            Text::default(),
                            TextLayout::new_with_no_wrap(),
                            HudKeyLabel,
                            TargetSamplerSegmentLabel(i),
                        ));
                    },
                );
                // Variant 2: Single required option (checked disabled switch).
                slot.spawn((
                    Node {
                        display: Display::None,
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(8.0),
                        ..default()
                    },
                    TargetSamplerSingleRow,
                ))
                .with_children(|single| {
                    single.spawn((
                        Button,
                        Node {
                            width: Val::Px(TOGGLE_SIZE.x),
                            height: Val::Px(TOGGLE_SIZE.y),
                            flex_shrink: 0.0,
                            ..default()
                        },
                        HudToggle {
                            on: true,
                            accent: HudAccent::Hardware,
                            disabled: true,
                        },
                        TargetSamplerSingleToggle,
                    ));
                    single.spawn((
                        Text::default(),
                        MenuText::body(MenuInk::PRIMARY),
                        TargetSamplerSingleLabel,
                    ));
                });
                // Variant 3: 0 options -> muted "No options" well.
                slot.spawn((
                    Node {
                        display: Display::None,
                        width: Val::Percent(100.0),
                        height: Val::Px(SMALL_KEY_HEIGHT),
                        padding: UiRect::horizontal(Val::Px(10.0)),
                        align_items: AlignItems::Center,
                        ..default()
                    },
                    Chassis::well(),
                    TargetSamplerUnavailableWell,
                ))
                .with_child((
                    Text::new(crate::choice_control::NO_OPTIONS),
                    MenuText::new(TextRole::Mono, MenuInk::MUTED),
                ));
                // Variant 4: Combobox trigger (`ComboOwner::DiscoverSampler`).
                slot.spawn((
                    Button,
                    Node {
                        display: Display::None,
                        width: Val::Percent(100.0),
                        height: Val::Px(SMALL_KEY_HEIGHT),
                        padding: UiRect::horizontal(Val::Px(12.0)),
                        column_gap: Val::Px(8.0),
                        justify_content: JustifyContent::SpaceBetween,
                        align_items: AlignItems::Center,
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    HudKey::raised(),
                    ViewerUiButton::DiscoverSamplerOpen,
                    TargetSamplerComboButton,
                ))
                .with_children(|btn| {
                    btn.spawn((
                        Text::default(),
                        TextLayout::new_with_no_wrap(),
                        HudKeyLabel,
                        Node {
                            flex_grow: 1.0,
                            min_width: Val::Px(0.0),
                            overflow: Overflow::clip(),
                            ..default()
                        },
                        TargetSamplerComboLabel,
                    ));
                    btn.spawn((
                        ImageNode::new(HudIcon::ChevronDown.handle()),
                        Node {
                            width: Val::Px(12.0),
                            height: Val::Px(12.0),
                            flex_shrink: 0.0,
                            ..default()
                        },
                        HudKeyLabel,
                    ));
                });
            });
        });

        // 3 Axis rows (X, Y, Z): badge + negative well + swap + positive well.
        for (axis, letter) in AXIS_LETTERS.iter().enumerate() {
            tray.spawn(Node {
                width: Val::Percent(100.0),
                align_items: AlignItems::Center,
                column_gap: Val::Px(5.0),
                ..default()
            })
            .with_children(|row| {
                spawn_axis_badge(row, axis);
                spawn_pole_well(row, axis, false);
                // Swap key (22 x 24 flat icon button).
                row.spawn((
                    Button,
                    Node {
                        width: Val::Px(22.0),
                        height: Val::Px(SMALL_KEY_HEIGHT),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        flex_shrink: 0.0,
                        ..default()
                    },
                    HudKey::flat(),
                    HoverTip::new(format!("Swap the two ends of {letter}")),
                    TargetPoleSwapButton(axis),
                ))
                .with_child((
                    ImageNode::new(HudIcon::Swap.handle()),
                    Node {
                        width: Val::Px(14.0),
                        height: Val::Px(14.0),
                        ..default()
                    },
                    HudKeyLabel,
                ));
                spawn_pole_well(row, axis, true);
            });
        }

        tray.spawn((
            Text::new(
                "Blank axes follow the sampler. Type what each end of an axis should mean to steer it by text. One end alone is enough: the other end then means less of it.",
            ),
            MenuText::body(MenuInk::MUTED),
        ));
    });
}

fn spawn_axis_badge(parent: &mut ChildSpawnerCommands, axis: usize) {
    parent
        .spawn((
            Node {
                width: Val::Px(18.0),
                height: Val::Px(18.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                flex_shrink: 0.0,
                border: UiRect::all(Val::Px(1.0)),
                border_radius: BorderRadius::all(Val::Px(6.0)),
                ..default()
            },
            BackgroundColor(Color::NONE),
            BorderColor::all(Color::NONE),
            TargetAxisBadge(axis),
        ))
        .with_child((
            Text::new(AXIS_LETTERS[axis]),
            MenuText::font_only(TextRole::Label),
            TargetAxisBadge(axis),
        ));
}

fn spawn_pole_well(parent: &mut ChildSpawnerCommands, axis: usize, positive: bool) {
    let pole_index = (axis * 2 + usize::from(positive)) as u8;
    let target = TextEntryTarget::TargetPole(pole_index);
    let prefix = if positive { "+" } else { "\u{2212}" };
    let placeholder = POLE_PLACEHOLDERS[axis][usize::from(positive)];
    parent
        .spawn((
            Button,
            Node {
                flex_grow: 1.0,
                flex_basis: Val::Px(0.0),
                min_width: Val::Px(0.0),
                height: Val::Px(30.0),
                padding: UiRect::new(Val::Px(9.0), Val::Px(4.0), Val::Px(0.0), Val::Px(0.0)),
                column_gap: Val::Px(5.0),
                align_items: AlignItems::Center,
                overflow: Overflow::clip(),
                ..default()
            },
            Chassis::well(),
            TextEntryBox(target),
            FocusRing::default(),
            TargetPoleWell(pole_index),
        ))
        .with_children(|well| {
            well.spawn((
                Text::new(prefix),
                MenuText::new(TextRole::Mono, MenuInk::MUTED),
                Node {
                    flex_shrink: 0.0,
                    ..default()
                },
            ));
            spawn_text_field_viewport_with_extra(
                well,
                TextFieldBinding::Entry(target),
                (
                    Text::default(),
                    MenuText::new(TextRole::Body, MenuInk::PRIMARY),
                    TargetPoleText(pole_index),
                ),
                |vp| {
                    vp.spawn((
                        Text::new(placeholder),
                        TextLayout::new_with_no_wrap(),
                        MenuText::body(MenuInk::MUTED),
                        Node {
                            position_type: PositionType::Absolute,
                            left: Val::Px(0.0),
                            ..default()
                        },
                        TargetPolePlaceholder(pole_index),
                    ));
                },
            );
            // Draft pending blink lamp (hidden when acknowledged).
            well.spawn((
                Node {
                    display: Display::None,
                    width: Val::Px(5.0),
                    height: Val::Px(5.0),
                    flex_shrink: 0.0,
                    ..default()
                },
                StatusLamp {
                    tone: LampTone::Info,
                    lit: true,
                },
                LampAnimation::PendingBlink,
                HoverTip::new("Not applied yet"),
                TargetPoleDraftLamp(pole_index),
            ));
            // 18 px clear `×` button (hidden when empty).
            well.spawn((
                Button,
                Node {
                    display: Display::None,
                    width: Val::Px(18.0),
                    height: Val::Px(18.0),
                    justify_content: JustifyContent::Center,
                    align_items: AlignItems::Center,
                    flex_shrink: 0.0,
                    ..default()
                },
                HudKey::flat(),
                HoverTip::new("Clear this end"),
                TargetPoleClearButton(pole_index),
            ))
            .with_child((Text::new("\u{00d7}"), HudKeyLabel));
        });
}

fn spawn_direction_tray(parent: &mut ChildSpawnerCommands) {
    spawn_tray(parent, None).with_children(|tray| {
        tray.spawn(Node {
            width: Val::Percent(100.0),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::SpaceBetween,
            ..default()
        })
        .with_children(|head| {
            head.spawn(EngravedLabel::new("Direction").with_ink(LabelInk::Header));
            spawn_key(
                head,
                HudKey::flat(),
                Node {
                    height: Val::Px(SMALL_KEY_HEIGHT),
                    padding: UiRect::horizontal(Val::Px(8.0)),
                    ..key_node()
                },
                (
                    TargetFlipButton,
                    FocusRing::default(),
                    HoverTip::new("Point the opposite way (F)"),
                ),
                Text::new("Flip"),
            );
        });

        for axis in 0..3 {
            spawn_slider_with_head(
                tray,
                |head| {
                    head.spawn(Node {
                        width: Val::Percent(100.0),
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(6.0),
                        min_width: Val::Px(0.0),
                        ..default()
                    })
                    .with_children(|row| {
                        spawn_axis_badge(row, axis);
                        row.spawn((
                            Text::default(),
                            TextLayout::new_with_no_wrap(),
                            MenuText::new(TextRole::Control, MenuInk::SECONDARY),
                            Node {
                                flex_grow: 1.0,
                                min_width: Val::Px(0.0),
                                overflow: Overflow::clip(),
                                ..default()
                            },
                            HoverTip::default(),
                            TargetDirectionTitle(axis),
                        ));
                        row.spawn((
                            Text::new("\u{2014}"),
                            TextLayout::new_with_no_wrap(),
                            MenuText::new(TextRole::Mono, MenuInk::Readout),
                            Node {
                                flex_shrink: 0.0,
                                ..default()
                            },
                            TargetDirectionReadout(axis),
                        ));
                    });
                },
                TargetDirectionSlider(axis),
                TargetDirectionFill(axis),
            );
        }
    });
}

fn spawn_force_tray(parent: &mut ChildSpawnerCommands) {
    spawn_tray(parent, Some("Force")).with_children(|tray| {
        spawn_slider_with_head(
            tray,
            |head| {
                head.spawn(Node {
                    width: Val::Percent(100.0),
                    align_items: AlignItems::Baseline,
                    column_gap: Val::Px(6.0),
                    min_width: Val::Px(0.0),
                    ..default()
                })
                .with_children(|row| {
                    row.spawn((
                        Text::new("Push from the seed"),
                        TextLayout::new_with_no_wrap(),
                        MenuText::new(TextRole::Control, MenuInk::SECONDARY),
                        Node {
                            flex_grow: 1.0,
                            min_width: Val::Px(0.0),
                            ..default()
                        },
                    ));
                    row.spawn((
                        Text::new("1.00\u{00d7}"),
                        TextLayout::new_with_no_wrap(),
                        MenuText::new(TextRole::Mono, MenuInk::Readout),
                        Node {
                            flex_shrink: 0.0,
                            ..default()
                        },
                        TargetForceReadout,
                    ));
                    row.spawn((
                        Text::new("mean neighbor distance"),
                        TextLayout::new_with_no_wrap(),
                        MenuText::new(TextRole::Mono, MenuInk::MUTED),
                        Node {
                            flex_shrink: 0.0,
                            ..default()
                        },
                    ));
                });
            },
            TargetForceSlider,
            TargetForceFill,
        );
    });
}

fn spawn_mix_tray(parent: &mut ChildSpawnerCommands) {
    spawn_tray(parent, None).with_children(|tray| {
        tray.spawn(Node {
            width: Val::Percent(100.0),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::SpaceBetween,
            ..default()
        })
        .with_children(|head| {
            head.spawn(EngravedLabel::new("Mix").with_ink(LabelInk::Header));
            spawn_key(
                head,
                HudKey::raised(),
                Node {
                    height: Val::Px(SMALL_KEY_HEIGHT),
                    padding: UiRect::horizontal(Val::Px(10.0)),
                    ..key_node()
                },
                (TargetAddDirectionButton, FocusRing::default()),
                Text::new("Add direction"),
            );
        });

        tray.spawn((
            Text::new("One direction. Add another to blend several pushes."),
            MenuText::body(MenuInk::MUTED),
            TargetMixSingleHint,
        ));
        tray.spawn((
            Text::default(),
            MenuText::body(MenuInk::Warning),
            Node {
                display: Display::None,
                ..default()
            },
            TargetMixLimitNote,
        ));

        // Container for pooled Mix direction rows (spawned lazily up to 64).
        tray.spawn((
            Node {
                width: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(6.0),
                ..default()
            },
            TargetMixListContainer,
        ));
    });
}

fn spawn_mix_row(parent: &mut ChildSpawnerCommands, index: usize) {
    parent
        .spawn((
            Button,
            Node {
                display: Display::None,
                width: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                padding: UiRect::new(Val::Px(10.0), Val::Px(6.0), Val::Px(8.0), Val::Px(4.0)),
                row_gap: Val::Px(4.0),
                border: UiRect::all(Val::Px(1.0)),
                ..default()
            },
            Chassis::well(),
            BorderColor::all(Color::NONE),
            FocusRing::default(),
            HoverTip::default(),
            TargetMixRow(index),
        ))
        .with_children(|row| {
            row.spawn(Node {
                width: Val::Percent(100.0),
                align_items: AlignItems::Center,
                column_gap: Val::Px(6.0),
                min_width: Val::Px(0.0),
                ..default()
            })
            .with_children(|top| {
                // Index badge (18x18 circle).
                top.spawn((
                    Node {
                        width: Val::Px(18.0),
                        height: Val::Px(18.0),
                        border_radius: BorderRadius::all(Val::Px(99.0)),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        flex_shrink: 0.0,
                        ..default()
                    },
                    BackgroundColor(Color::NONE),
                    TargetMixBadge(index),
                ))
                .with_child((
                    Text::new(format!("{}", index + 1)),
                    MenuText::font_only(TextRole::Label),
                    TargetMixBadgeText(index),
                ));

                // Summary text.
                top.spawn((
                    Text::default(),
                    TextLayout::new_with_no_wrap(),
                    MenuText::body(MenuInk::PRIMARY),
                    Node {
                        flex_grow: 1.0,
                        flex_basis: Val::Px(0.0),
                        min_width: Val::Px(0.0),
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    HoverTip::default(),
                    TargetMixSummary(index),
                ));

                // Unavailable axes pill (hidden when Available).
                spawn_chip_with(
                    top,
                    Some(LampTone::Info),
                    "",
                    TargetMixUnavailPill(index),
                    (),
                    TargetMixUnavailPillText(index),
                );

                // LIVE tag (hidden when locked).
                top.spawn((
                    EngravedLabel::new("Live").with_ink(LabelInk::Muted),
                    Node {
                        display: Display::None,
                        flex_shrink: 0.0,
                        ..default()
                    },
                    TargetMixLiveTag(index),
                ));

                // Remove `×` on EVERY row including live (§5.4).
                spawn_key(
                    top,
                    HudKey::raised(),
                    Node {
                        width: Val::Px(22.0),
                        height: Val::Px(22.0),
                        padding: UiRect::ZERO,
                        ..key_node()
                    },
                    (
                        TargetMixRemoveButton(index),
                        HoverTip::new(format!("Remove direction {}", index + 1)),
                    ),
                    Text::new("\u{00d7}"),
                );
            });

            // Explanation line when Unavailable/Degenerate.
            row.spawn((
                Text::default(),
                MenuText::new(TextRole::Control, MenuInk::MUTED),
                Node {
                    display: Display::None,
                    ..default()
                },
                TargetMixUnavailNote(index),
            ));

            // Weight slider 0..1.
            spawn_slider_with_head(
                row,
                |head| {
                    head.spawn(Node {
                        width: Val::Percent(100.0),
                        align_items: AlignItems::Baseline,
                        justify_content: JustifyContent::SpaceBetween,
                        ..default()
                    })
                    .with_children(|r| {
                        r.spawn((
                            Text::new("Weight"),
                            MenuText::new(TextRole::Control, MenuInk::SECONDARY),
                        ));
                        r.spawn((
                            Text::new("1.00"),
                            MenuText::new(TextRole::Mono, MenuInk::Readout),
                            TargetMixWeightReadout(index),
                        ));
                    });
                },
                TargetMixWeightSlider(index),
                TargetMixWeightFill(index),
            );
        });
}

fn spawn_mixed_space_tray(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn((
            Node {
                display: Display::None,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            TargetMixedTray,
        ))
        .with_children(|center| {
            center
                .spawn((
                    Node {
                        max_width: Val::Px(520.0),
                        padding: UiRect::all(Val::Px(18.0)),
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(12.0),
                        ..default()
                    },
                    Chassis::tray(),
                ))
                .with_children(|tray| {
                    tray.spawn(Node {
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(8.0),
                        ..default()
                    })
                    .with_children(|head| {
                        head.spawn((
                            Node {
                                width: Val::Px(5.0),
                                height: Val::Px(5.0),
                                flex_shrink: 0.0,
                                ..default()
                            },
                            StatusLamp {
                                tone: LampTone::Warning,
                                lit: true,
                            },
                        ));
                        head.spawn(
                            EngravedLabel::new("Image space needed").with_ink(LabelInk::Header),
                        );
                    });
                    tray.spawn((
                        Text::new("This layout blends more than one embedding space"),
                        MenuText::new(TextRole::Title, MenuInk::PRIMARY),
                    ));
                    tray.spawn((
                        Text::new(
                            "A target vector is aimed and scored in the image space only. Switch this target to the image space to continue. The scene keeps its current layout.",
                        ),
                        MenuText::body(MenuInk::SECONDARY),
                    ));
                    tray.spawn((
                        Text::new("Current layout:"),
                        MenuText::new(TextRole::Mono, MenuInk::MUTED),
                        TargetMixedLayoutText,
                    ));
                });
        });
}

fn spawn_no_seed_view(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn((
            Node {
                display: Display::None,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            TargetNoSeedView,
        ))
        .with_children(|center| {
            center
                .spawn(Node {
                    max_width: Val::Px(460.0),
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Center,
                    row_gap: Val::Px(10.0),
                    ..default()
                })
                .with_children(|col| {
                    col.spawn(EngravedLabel::new("No seed image").with_ink(LabelInk::Header));
                    col.spawn((
                        Text::new("Pick an image to search around"),
                        MenuText::new(TextRole::Title, MenuInk::PRIMARY),
                    ));
                    col.spawn((
                        Text::new(
                            "Select one image in the scene and press Use selected image as seed, or right-click any image and choose Find similar images\u{2026}. Searching and reviewing work without a seed.",
                        ),
                        TextLayout::new_with_justify(Justify::Center),
                        MenuText::body(MenuInk::SECONDARY),
                    ));
                });
        });
}

pub(crate) fn spawn_footer(foot: &mut ChildSpawnerCommands) {
    foot.spawn((
        Node {
            display: Display::None,
            width: Val::Percent(100.0),
            align_items: AlignItems::Center,
            column_gap: Val::Px(10.0),
            min_width: Val::Px(0.0),
            ..default()
        },
        TargetFooterSet,
    ))
    .with_children(|row| {
        row.spawn((
            ImageNode::default(),
            Node {
                width: Val::Px(28.0),
                height: Val::Px(28.0),
                border_radius: BorderRadius::all(Val::Px(6.0)),
                flex_shrink: 0.0,
                overflow: Overflow::clip(),
                ..default()
            },
            TargetFooterSeedThumb,
        ));
        row.spawn((
            Text::default(),
            TextLayout::new_with_no_wrap(),
            MenuText::new(TextRole::Control, MenuInk::PRIMARY),
            Node {
                max_width: Val::Px(180.0),
                flex_shrink: 0.0,
                overflow: Overflow::clip(),
                ..default()
            },
            TargetFooterSeedName,
        ));
        row.spawn((
            Node {
                display: Display::None,
                width: Val::Px(5.0),
                height: Val::Px(5.0),
                flex_shrink: 0.0,
                ..default()
            },
            StatusLamp {
                tone: LampTone::Warning,
                lit: true,
            },
            TargetFooterWarnLamp,
        ));
        row.spawn((
            Text::default(),
            TextLayout::new_with_no_wrap(),
            MenuText::body(MenuInk::MUTED),
            Node {
                flex_grow: 1.0,
                min_width: Val::Px(0.0),
                overflow: Overflow::clip(),
                ..default()
            },
            TargetFooterStatus,
        ));
        spawn_key(
            row,
            HudKey::flat(),
            Node {
                display: Display::None,
                ..key_node()
            },
            TargetFooterToPoolsButton,
            Text::new("Pools & Search"),
        );
        spawn_key(
            row,
            HudKey::raised()
                .with_accent(HudAccent::Search)
                .with_selected(true),
            Node {
                width: Val::Px(super::PRIMARY_CTA_WIDTH_REGULAR),
                padding: UiRect::horizontal(Val::Px(10.0)),
                ..key_node()
            },
            (TargetFooterPrimaryButton, super::DiscoverPrimaryCta),
            (
                Text::new("Search with this target \u{2192}"),
                TextLayout::new_with_no_wrap(),
                TargetFooterPrimaryLabel,
            ),
        );
    });
}

// ---------------------------------------------------------------------------
// Input systems
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn handle_input(
    mut panel: ResMut<Panel>,
    pause: Res<PauseMenuState>,
    world_pointer: TargetWorldPointer,
    time: Option<Res<Time<Real>>>,
    mut text_entry: ResMut<TextEntry>,
    mut combo: ResMut<MenuCombobox>,
    mut combo_state: ResMut<DiscoverComboState>,
    pointer: UiPointerInput,
    controls: ControlInput,
    mut wheel: MessageReader<MouseWheel>,
    mut cursor: ResMut<UiCursor>,
    viewport_q: Query<
        (&ComputedNode, &UiGlobalTransform, &Interaction),
        With<TargetViewportContainer>,
    >,
    overlay_layout: Res<TargetViewportOverlayLayout>,
    viewport_tex: Res<TargetViewportTexture>,
    buttons: (
        Query<(&Interaction, &TargetSamplerSegmentButton), Changed<Interaction>>,
        Query<(&Interaction, &TargetPoleWell), Changed<Interaction>>,
        Query<(&Interaction, &TargetPoleClearButton), Changed<Interaction>>,
        Query<(&Interaction, &TargetPoleSwapButton), Changed<Interaction>>,
        Query<&Interaction, (Changed<Interaction>, With<TargetFlipButton>)>,
        Query<&Interaction, (Changed<Interaction>, With<TargetAddDirectionButton>)>,
        Query<&Interaction, (Changed<Interaction>, With<TargetNeighborsToggle>)>,
        Query<&Interaction, (Changed<Interaction>, With<TargetResetViewButton>)>,
        Query<&Interaction, (Changed<Interaction>, With<TargetErrorActionButton>)>,
        Query<&Interaction, (Changed<Interaction>, With<TargetFooterToPoolsButton>)>,
        Query<&Interaction, (Changed<Interaction>, With<TargetFooterPrimaryButton>)>,
        Query<(&Interaction, &TargetPoleOverlayButton), Changed<Interaction>>,
        Query<(&Interaction, &TargetMixRow), Changed<Interaction>>,
        Query<(&Interaction, &TargetMixRemoveButton), Changed<Interaction>>,
        Query<&Interaction, (Changed<Interaction>, With<TargetSamplerComboButton>)>,
    ),
    sliders: (
        Query<(
            Entity,
            &Interaction,
            &MenuSlider,
            Option<&RelativeCursorPosition>,
            &TargetDirectionSlider,
        )>,
        Query<(
            Entity,
            &Interaction,
            &MenuSlider,
            Option<&RelativeCursorPosition>,
            &TargetForceSlider,
        )>,
        Query<(
            Entity,
            &Interaction,
            &MenuSlider,
            Option<&RelativeCursorPosition>,
            &TargetMixWeightSlider,
        )>,
    ),
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Target {
        wheel.clear();
        return;
    }

    // 1. Handle Escape-cancelled pole edits (M1), tick pole idle timer (0.55 s), and drain submitted drafts.
    for cancelled_idx in text_entry.drain_cancelled_poles() {
        let idx = cancelled_idx as usize;
        if idx < TARGET_POLE_COUNT as usize {
            let accepted = panel.target.accepted_axes.poles()[idx].to_owned();
            panel.target.pole_drafts[idx].clear();
            text_entry.set_pole_value(cancelled_idx, accepted);
        }
    }
    let dt = time.as_deref().map_or(0.0, Time::delta_secs);
    let _ = text_entry.tick_pole_idle(dt);
    let mut pole_edits = text_entry.drain_submitted_poles();
    // Detect live keystroke dirty state on the currently edited pole -> mark draft pending!
    if let Some(TextEntryTarget::TargetPole(pole_idx)) = text_entry.editing() {
        if let Some(live_text) = text_entry.text(TextEntryTarget::TargetPole(pole_idx)) {
            let idx = pole_idx as usize;
            if idx < TARGET_POLE_COUNT as usize {
                let accepted = panel.target.accepted_axes.poles()[idx];
                if live_text != accepted {
                    panel.target.pole_drafts[idx].mark_draft(live_text.to_owned());
                } else if panel.target.pole_drafts[idx].sent_revision.is_none() {
                    panel.target.pole_drafts[idx].clear();
                }
            }
        }
    }

    // 2. Pole well clicks -> start editing; Clear / Swap -> immediate commit.
    let (
        sampler_segs,
        pole_wells,
        pole_clears,
        pole_swaps,
        flip_btns,
        add_btns,
        nb_togs,
        reset_btns,
        err_btns,
        to_pools_btns,
        primary_btns,
        pole_overlays,
        mix_rows,
        mix_removes,
        sampler_combos,
    ) = buttons;

    let interactive = panel.target.is_interactive();

    if interactive {
        for (interaction, clear) in &pole_clears {
            if *interaction == Interaction::Pressed {
                let idx = clear.0 as usize;
                if idx < TARGET_POLE_COUNT as usize {
                    if text_entry.editing() == Some(TextEntryTarget::TargetPole(clear.0)) {
                        text_entry.cancel();
                        let _ = text_entry.drain_cancelled_poles();
                    }
                    text_entry.set_pole_value(clear.0, "");
                    panel.target.pole_drafts[idx].mark_draft("");
                    pole_edits.push((clear.0, String::new()));
                }
            }
        }
        for (interaction, swap) in &pole_swaps {
            if *interaction == Interaction::Pressed {
                let a = swap.0;
                if a < 3 {
                    let neg_i = (a * 2) as u8;
                    let pos_i = (a * 2 + 1) as u8;
                    let cur_neg = current_pole_text(&panel.target, &text_entry, neg_i);
                    let cur_pos = current_pole_text(&panel.target, &text_entry, pos_i);
                    if matches!(
                        text_entry.editing(),
                        Some(TextEntryTarget::TargetPole(i)) if i == neg_i || i == pos_i
                    ) {
                        text_entry.cancel();
                        let _ = text_entry.drain_cancelled_poles();
                    }
                    text_entry.set_pole_value(neg_i, cur_pos.clone());
                    text_entry.set_pole_value(pos_i, cur_neg.clone());
                    panel.target.pole_drafts[neg_i as usize].mark_draft(cur_pos.clone());
                    panel.target.pole_drafts[pos_i as usize].mark_draft(cur_neg.clone());
                    pole_edits.push((neg_i, cur_pos));
                    pole_edits.push((pos_i, cur_neg));
                }
            }
        }
        for (interaction, well) in &pole_wells {
            if *interaction == Interaction::Pressed
                && !pole_clears
                    .iter()
                    .any(|(ci, cb)| *ci == Interaction::Pressed && cb.0 == well.0)
            {
                let target = TextEntryTarget::TargetPole(well.0);
                if text_entry.editing() != Some(target) {
                    let all_poles: [String; 6] = std::array::from_fn(|i| {
                        current_pole_text(&panel.target, &text_entry, i as u8)
                    });
                    text_entry.set_pole_values(all_poles.clone());
                    text_entry.begin(target, &all_poles[well.0 as usize]);
                    panel.target.viewport_focused = false;
                }
            }
        }
    }

    // Apply any committed pole edits as one serialized `UpdateTargetAxes`.
    if !pole_edits.is_empty() && interactive {
        let mut next_axes = panel.target.accepted_axes.clone();
        // Preserve any pending/fitting sampler switch while editing poles (N2).
        if let Some(pending_sampler) = &panel.target.pending_sampler {
            next_axes.sampler = pending_sampler.clone();
        }
        // Keep any other in-flight drafts as well.
        for (i, draft) in panel.target.pole_drafts.iter().enumerate() {
            if draft.is_pending() {
                *next_axes.pole_mut(i) = draft.draft.clone();
            }
        }
        for (idx, val) in pole_edits {
            let i = idx as usize;
            if i < 6 {
                *next_axes.pole_mut(i) = val.clone();
                if panel.target.accepted_axes.poles()[i] != val {
                    panel.target.pole_drafts[i].mark_draft(val);
                } else {
                    panel.target.pole_drafts[i].clear();
                }
            }
        }
        let baseline = panel
            .target
            .last_submitted_axes
            .as_ref()
            .unwrap_or(&panel.target.accepted_axes);
        if !axes_inputs_equal(&next_axes, baseline) {
            commit_axes_edit(&mut panel, next_axes);
        }
    }

    // 3. Sampler segmented / combobox presses.
    if interactive {
        for (interaction, seg) in &sampler_segs {
            if *interaction == Interaction::Pressed {
                let sampler = panel.target.samplers().get(seg.0).cloned();
                if let Some(opt) = sampler {
                    if !matches!(opt.state, SamplerState::Unavailable { .. }) {
                        request_sampler_change(&mut panel, &opt.value);
                    }
                }
            }
        }
        if sampler_combos.iter().any(|i| *i == Interaction::Pressed) {
            let choices = build_sampler_combo_choices(&panel.target);
            combo_state.sampler = Some(choices.clone());
            text_entry.commit_on_blur();
            combo.toggle(ComboOwner::DiscoverSampler, choices);
        }
    }

    // 4. Flip / Add direction / Show neighbors / Reset view / Error Retry / Footer CTAs.
    if interactive
        && flip_btns.iter().any(|i| *i == Interaction::Pressed)
        && panel.target.flip_live()
    {
        panel.emit_target_set();
    }
    if interactive
        && add_btns.iter().any(|i| *i == Interaction::Pressed)
        && panel.target.add_direction()
    {
        panel.emit_target_set();
    }
    if nb_togs.iter().any(|i| *i == Interaction::Pressed) {
        panel.target.show_neighbors = !panel.target.show_neighbors;
    }
    if reset_btns.iter().any(|i| *i == Interaction::Pressed) {
        panel.target.reset_view();
    }
    if err_btns.iter().any(|i| *i == Interaction::Pressed) {
        if let TargetPhase::Error { frame_limit, .. } = panel.target.phase.clone() {
            if let Some(point_key) = panel.target.seed_key.clone() {
                let req_seq = panel.next_target_open_seq();
                if frame_limit {
                    let live_dir = panel
                        .target
                        .live_row()
                        .filter(|r| r.aimed)
                        .map(|r| r.display_xyz);
                    let axes = panel.target.accepted_axes.clone();
                    let force = panel.target.force;
                    panel.target.phase = TargetPhase::Opening;
                    panel.push_action(DiscoveryUiAction::ReopenTarget {
                        request_seq: req_seq,
                        point_key,
                        axes,
                        live_direction: live_dir,
                        force,
                    });
                } else {
                    panel.target.phase = TargetPhase::Opening;
                    panel.push_action(DiscoveryUiAction::OpenTarget {
                        request_seq: req_seq,
                        point_key,
                        space: None,
                    });
                }
            }
        }
    }
    if to_pools_btns.iter().any(|i| *i == Interaction::Pressed) {
        panel.workspace = DiscoveryWorkspace::Pools;
    }
    if primary_btns.iter().any(|i| *i == Interaction::Pressed) {
        match panel.target.phase.clone() {
            TargetPhase::NoSeed => {
                if panel
                    .scene_selection
                    .can_use_as_seed(|e| panel.can_target(e))
                {
                    panel.push_action(DiscoveryUiAction::UseSelectedAsSeed);
                }
            }
            TargetPhase::MixedSpace { space_id, .. } => {
                if let Some(point_key) = panel.target.seed_key.clone() {
                    let req_seq = panel.next_target_open_seq();
                    panel.target.phase = TargetPhase::Opening;
                    panel.push_action(DiscoveryUiAction::SwitchToImageSpace {
                        request_seq: req_seq,
                        point_key,
                        space_id,
                    });
                }
            }
            TargetPhase::Ready if panel.target.is_ready_to_search() => {
                panel.pools.rank_by_target = true;
                panel.workspace = DiscoveryWorkspace::Pools;
                panel.pools.preview_dirty_since = Some(0.0);
            }
            _ => {}
        }
    }

    // 5. Mix row remove / click-to-make-live.
    if interactive {
        let mut removed_row = None;
        for (interaction, rm) in &mix_removes {
            if *interaction == Interaction::Pressed {
                removed_row = Some(rm.0);
                break;
            }
        }
        if let Some(idx) = removed_row {
            if panel.target.remove_direction(idx) {
                panel.emit_target_set();
            }
        } else {
            let discover_pointer = world_pointer.discover_pointer.as_deref();
            let active_slider = world_pointer.active_slider.as_deref();
            let weight_pressed = sliders.2.iter().any(|(entity, i, ..)| {
                is_slider_captured(entity, i, active_slider, discover_pointer)
            });
            if !weight_pressed {
                for (interaction, row) in &mix_rows {
                    if *interaction == Interaction::Pressed && row.0 != panel.target.live_index {
                        panel.target.make_live(row.0);
                        break;
                    }
                }
            }
        }
    }

    // 6. Sliders (Direction X/Y/Z, Force, Mix weights).
    if interactive {
        let mut target_changed = false;
        let discover_pointer = world_pointer.discover_pointer.as_deref();
        let active_slider = world_pointer.active_slider.as_deref();
        let mouse_buttons = world_pointer.mouse_buttons.as_deref();
        for (entity, interaction, menu_slider, rel, slider) in &sliders.0 {
            if let Some(pos_x) = slider_drag_fraction(
                entity,
                interaction,
                menu_slider,
                rel,
                mouse_buttons,
                active_slider,
                discover_pointer,
            ) {
                let frac = (pos_x * 200.0).round() / 200.0;
                let val = (frac as f64) * 2.0 - 1.0;
                if panel.target.set_live_component(slider.0, val) {
                    target_changed = true;
                }
            }
        }
        if panel.target.mean_neighbor_angle() > 0.0 {
            for (entity, interaction, menu_slider, rel, _) in &sliders.1 {
                if let Some(pos_x) = slider_drag_fraction(
                    entity,
                    interaction,
                    menu_slider,
                    rel,
                    mouse_buttons,
                    active_slider,
                    discover_pointer,
                ) {
                    let frac = (pos_x * 200.0).round() / 200.0;
                    let next_force = (frac as f64) * MAX_FORCE;
                    if (panel.target.force - next_force).abs() > 1e-6 {
                        panel.target.force = next_force;
                        target_changed = true;
                    }
                }
            }
        }
        for (entity, interaction, menu_slider, rel, slider) in &sliders.2 {
            if let Some(pos_x) = slider_drag_fraction(
                entity,
                interaction,
                menu_slider,
                rel,
                mouse_buttons,
                active_slider,
                discover_pointer,
            ) {
                let frac = (pos_x * 200.0).round() / 200.0;
                if let Some(row) = panel.target.directions.get_mut(slider.0) {
                    let next_w = frac as f64;
                    if (row.weight - next_w).abs() > 1e-6 {
                        row.weight = next_w;
                        target_changed = true;
                    }
                }
            }
        }
        if target_changed {
            panel.emit_target_set();
        }
    }

    // 7. Capture pole overlay button press so section 8 instantiates `ClickLabel`
    //    before any sphere drag can start (M3).
    let pressed_pole_btn = if interactive {
        pole_overlays
            .iter()
            .find_map(|(i, btn)| (*i == Interaction::Pressed).then_some((btn.axis, btn.positive)))
    } else {
        None
    };
    let mut handled_pole_in_vp = false;

    // 8. 3D viewport pointer interaction (aim, orbit, wheel zoom, neighbor click, cursor icons).
    let mut wheel_delta = 0.0_f32;
    for ev in wheel.read() {
        wheel_delta += match ev.unit {
            MouseScrollUnit::Line => ev.y * 40.0,
            MouseScrollUnit::Pixel => ev.y,
        };
    }

    if let Ok((computed, transform, _interaction)) = viewport_q.single() {
        let vp_rect = logical_rect(computed, transform);
        let w = vp_rect.width() as f64;
        let h = vp_rect.height() as f64;
        if w > 1.0 && h > 1.0 && panel.target.is_seeded_ready_view() {
            let scale_factor = crate::interface_scale_factor(
                &world_pointer.windows,
                world_pointer.in_world.as_deref(),
                &pause,
            );
            let logical_size = Vec2::new(w as f32, h as f32);
            if (viewport_tex.logical_size - logical_size).length_squared() > 0.25
                || (viewport_tex.scale_factor - scale_factor).abs() > 0.01
            {
                panel.push_action(DiscoveryUiAction::TargetViewport {
                    logical_size,
                    scale_factor,
                });
            }

            let cursor_pos = crate::interface_cursor_position(
                &world_pointer.windows,
                world_pointer.in_world.as_deref(),
                world_pointer.discover_pointer.as_deref(),
                &pause,
            );
            let local_pt = cursor_pos
                .map(|p| Point2::new((p.x - vp_rect.min.x) as f64, (p.y - vp_rect.min.y) as f64));
            let over_vp = cursor_pos.is_some_and(|p| vp_rect.contains(p));
            panel.target.pointer_vp_px = if over_vp || panel.target.drag.is_some() {
                local_pt
            } else {
                None
            };

            let cam = CameraSnapshot::build(panel.target.cam, w, h);

            // Wheel zoom (ignored during aim drag, §6.5).
            if over_vp
                && wheel_delta.abs() > 1e-4
                && !matches!(panel.target.drag, Some(ViewportDrag::Aim(_)))
                && !combo.is_open()
            {
                let factor = (wheel_delta as f64 * 0.0015).exp();
                let zmax = zoom_max(w, h, panel.target.cam.frame);
                panel.target.cam.zoom = (panel.target.cam.zoom * factor).clamp(ZOOM_MIN, zmax);
            }

            // Secondary drag orbits only in 2D modal mode; while Discover lives
            // in the 3D world, right-drag stays the viewer's camera look (middle
            // drag or left-drag outside the sphere still orbits).
            let allow_secondary_orbit =
                !crate::discover_in_world_active(world_pointer.in_world.as_deref(), &pause);
            let orbit_start = over_vp
                && !combo.is_open()
                && ((allow_secondary_orbit && pointer.secondary_just_pressed())
                    || pointer.middle_just_pressed());
            let primary_start = over_vp && !combo.is_open() && pointer.primary_just_pressed();

            if let Some(p) = local_pt {
                if orbit_start {
                    panel.target.viewport_focused = true;
                    panel.target.drag = Some(ViewportDrag::Orbit { last: p });
                } else if primary_start && interactive {
                    // Check pole label buttons FIRST (even when inside silhouette!) so
                    // clicking a pole label snaps cleanly instead of starting a sphere drag (M3).
                    if let Some((axis, positive)) =
                        pressed_pole_btn.or_else(|| hit_pole_label(&overlay_layout, p))
                    {
                        handled_pole_in_vp = true;
                        panel.target.viewport_focused = true;
                        let inside_sil = (p.x - cam.cx).hypot(p.y - cam.cy) <= cam.r_px;
                        panel.target.drag = Some(ViewportDrag::ClickLabel {
                            axis,
                            positive,
                            start: p,
                            inside_silhouette: inside_sil,
                            snap: cam,
                        });
                    } else if p.y >= 36.0 && p.y <= h - 32.0 {
                        // Ignore presses that landed on top/bottom chip bands.
                        panel.target.viewport_focused = true;
                        let hit_handle = overlay_layout.hits_handle(&cam, p);
                        if hit_handle {
                            if let Some(dir) = panel
                                .target
                                .live_row()
                                .filter(|r| r.aimed)
                                .map(|r| r.display_xyz)
                            {
                                // Press on handle writes NOTHING on press frame (§6.6)!
                                panel.target.drag =
                                    Some(ViewportDrag::Aim(begin_aim_drag(dir, cam, p)));
                            }
                        } else if let Some((nb_idx, _, _)) = hit_neighbor(&overlay_layout, p) {
                            let inside_sil = (p.x - cam.cx).hypot(p.y - cam.cy) <= cam.r_px;
                            panel.target.drag = Some(ViewportDrag::ClickNeighbor {
                                neighbor_index: nb_idx,
                                start: p,
                                inside_silhouette: inside_sil,
                                snap: cam,
                            });
                        } else if (p.x - cam.cx).hypot(p.y - cam.cy) <= cam.r_px {
                            let drag = begin_sphere_drag(cam);
                            let dir = drag_aim(&drag, p);
                            panel.target.drag = Some(ViewportDrag::Aim(drag));
                            if panel.target.set_live_direction(dir) {
                                panel.emit_target_set();
                            }
                        } else {
                            panel.target.drag = Some(ViewportDrag::Orbit { last: p });
                        }
                    }
                } else if let Some(active_drag) = panel.target.drag {
                    let still_held = match active_drag {
                        ViewportDrag::Orbit { .. } => {
                            pointer.primary_pressed()
                                || (allow_secondary_orbit && pointer.secondary_pressed())
                                || pointer.middle_pressed()
                        }
                        ViewportDrag::Aim(_)
                        | ViewportDrag::ClickLabel { .. }
                        | ViewportDrag::ClickNeighbor { .. } => pointer.primary_pressed(),
                    };
                    if !still_held {
                        panel.target.drag = None;
                        // Complete short click (< 4 px) on label or neighbor card.
                        match active_drag {
                            ViewportDrag::ClickLabel { axis, positive, .. } => {
                                let mut v = [0.0; 3];
                                v[axis] = if positive { 1.0 } else { -1.0 };
                                let unacked = panel.target.acknowledged_target_revision
                                    < panel.target.target_revision;
                                if panel.target.set_live_direction(v) || unacked {
                                    panel.emit_target_set();
                                }
                            }
                            ViewportDrag::ClickNeighbor { neighbor_index, .. } => {
                                if let Some(session) = &panel.target.session {
                                    let placed = place_neighbors(
                                        session
                                            .neighbors
                                            .iter()
                                            .map(|n| (n.key.as_str(), n.distance, n.position)),
                                        session.mean_neighbor_angle,
                                        DEFAULT_NEIGHBOR_CAP,
                                    );
                                    if let Some(nb) = placed.get(neighbor_index) {
                                        let unacked = panel.target.acknowledged_target_revision
                                            < panel.target.target_revision;
                                        if panel.target.set_live_direction(nb.dir) || unacked {
                                            panel.emit_target_set();
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    } else {
                        match active_drag {
                            ViewportDrag::Aim(ref drag) => {
                                let next_dir = drag_aim(drag, p);
                                if panel.target.set_live_direction(next_dir) {
                                    panel.emit_target_set();
                                }
                            }
                            ViewportDrag::Orbit { last } => {
                                let dx = p.x - last.x;
                                let dy = p.y - last.y;
                                panel.target.cam.yaw -= dx * ORBIT_RAD_PER_PX;
                                panel.target.cam.pitch = (panel.target.cam.pitch
                                    + dy * ORBIT_RAD_PER_PX)
                                    .clamp(-PITCH_LIMIT_RAD, PITCH_LIMIT_RAD);
                                panel.target.drag = Some(ViewportDrag::Orbit { last: p });
                            }
                            ViewportDrag::ClickLabel {
                                start,
                                inside_silhouette,
                                snap,
                                ..
                            }
                            | ViewportDrag::ClickNeighbor {
                                start,
                                inside_silhouette,
                                snap,
                                ..
                            } => {
                                if p.dist(start) > CLICK_DRAG_THRESHOLD_PX {
                                    if inside_silhouette {
                                        let drag = begin_sphere_drag(snap);
                                        let next_dir = drag_aim(&drag, p);
                                        panel.target.drag = Some(ViewportDrag::Aim(drag));
                                        if panel.target.set_live_direction(next_dir) {
                                            panel.emit_target_set();
                                        }
                                    } else {
                                        panel.target.drag = Some(ViewportDrag::Orbit { last: p });
                                    }
                                }
                            }
                        }
                    }
                } else if over_vp {
                    // Hover detection + cursor hint (H15).
                    let hit_handle = overlay_layout.hits_handle(&cam, p);
                    let nb_hit = if panel.target.show_neighbors {
                        hit_neighbor(&overlay_layout, p).map(|(idx, ..)| idx)
                    } else {
                        None
                    };
                    panel.target.hovered_neighbor = nb_hit;
                    if hit_handle {
                        cursor.request(SystemCursorIcon::Grab);
                    } else if nb_hit.is_some()
                        || overlay_layout
                            .pole_rects
                            .iter()
                            .flatten()
                            .any(|r| r.contains_point(p))
                    {
                        cursor.request(SystemCursorIcon::Pointer);
                    } else if (p.x - cam.cx).hypot(p.y - cam.cy) <= cam.r_px {
                        cursor.request(SystemCursorIcon::Crosshair);
                    } else {
                        cursor.request(SystemCursorIcon::Move);
                    }
                } else {
                    panel.target.hovered_neighbor = None;
                }

                if let Some(drag) = panel.target.drag {
                    match drag {
                        ViewportDrag::Aim(_) => cursor.request(SystemCursorIcon::Grabbing),
                        ViewportDrag::Orbit { .. } => cursor.request(SystemCursorIcon::Move),
                        _ => {}
                    }
                }
            } else if let Some(active_drag) = panel.target.drag {
                let still_held = match active_drag {
                    ViewportDrag::Orbit { .. } => {
                        pointer.primary_pressed()
                            || (allow_secondary_orbit && pointer.secondary_pressed())
                            || pointer.middle_pressed()
                    }
                    ViewportDrag::Aim(_)
                    | ViewportDrag::ClickLabel { .. }
                    | ViewportDrag::ClickNeighbor { .. } => pointer.primary_pressed(),
                };
                if !still_held {
                    panel.target.drag = None;
                }
            }
        }
    }

    if !handled_pole_in_vp && interactive && panel.target.drag.is_none() {
        if let Some((axis, positive)) = pressed_pole_btn {
            let mut v = [0.0; 3];
            v[axis] = if positive { 1.0 } else { -1.0 };
            let unacked = panel.target.acknowledged_target_revision < panel.target.target_revision;
            if panel.target.set_live_direction(v) || unacked {
                panel.emit_target_set();
            }
        }
    }

    // 9. Keyboard shortcuts in `DiscoveryTarget` context (§12).
    if interactive && !controls.typing() && !combo.is_open() {
        if controls.just_pressed(Action::DiscoverFlipDirection) && panel.target.flip_live() {
            panel.emit_target_set();
        }
        if controls.just_pressed(Action::DiscoverToggleNeighbors) {
            panel.target.show_neighbors = !panel.target.show_neighbors;
        }
        if controls.just_pressed(Action::DiscoverResetView) {
            panel.target.reset_view();
        }
        if panel.target.viewport_focused {
            let step_deg = if controls.pressed(Action::DiscoverRotateFine) {
                1.0
            } else {
                5.0
            };
            let rot = if controls.just_pressed(Action::DiscoverRotateLeft) {
                Some((-1.0, 0.0))
            } else if controls.just_pressed(Action::DiscoverRotateRight) {
                Some((1.0, 0.0))
            } else if controls.just_pressed(Action::DiscoverRotateUp) {
                Some((0.0, 1.0))
            } else if controls.just_pressed(Action::DiscoverRotateDown) {
                Some((0.0, -1.0))
            } else {
                None
            };
            if let Some((rx, ry)) = rot {
                if let Some(dir) = panel
                    .target
                    .live_row()
                    .filter(|r| r.aimed)
                    .map(|r| r.display_xyz)
                {
                    let vp_w = overlay_layout.viewport_size.x.max(298.0) as f64;
                    let vp_h = overlay_layout.viewport_size.y.max(298.0) as f64;
                    let cam = CameraSnapshot::build(panel.target.cam, vp_w, vp_h);
                    let ang = step_deg * PI / 180.0;
                    let axis = if rx != 0.0 {
                        v_mul(cam.u, rx)
                    } else {
                        v_mul(cam.r, -ry)
                    };
                    let next = v_rotate(dir, axis, ang);
                    if panel.target.set_live_direction(next) {
                        panel.emit_target_set();
                    }
                }
            }
        }
    }
}

fn hit_pole_label(layout: &TargetViewportOverlayLayout, p: Point2) -> Option<(usize, bool)> {
    for (i, rect) in layout.pole_rects.iter().enumerate() {
        if rect.is_some_and(|r| r.contains_point(p)) {
            return Some((i / 2, i % 2 == 1));
        }
    }
    None
}

fn hit_neighbor(layout: &TargetViewportOverlayLayout, p: Point2) -> Option<(usize, Box2, f64)> {
    layout
        .neighbor_rects
        .iter()
        .filter(|(_, r, _)| r.contains_point(p))
        .min_by(|a, b| a.2.total_cmp(&b.2))
        .copied()
}

fn current_pole_text(target: &super::state::TargetUiState, entry: &TextEntry, pole: u8) -> String {
    if let Some(live) = entry.text(TextEntryTarget::TargetPole(pole)) {
        return live.to_owned();
    }
    let i = pole as usize;
    if i < 6 && target.pole_drafts[i].is_pending() {
        return target.pole_drafts[i].draft.clone();
    }
    target.accepted_axes.poles()[i.min(5)].to_owned()
}

fn axes_inputs_equal(a: &TargetAxes, b: &TargetAxes) -> bool {
    a.sampler == b.sampler && a.poles() == b.poles()
}

pub(crate) fn request_sampler_change(panel: &mut Panel, sampler_value: &str) {
    if sampler_value == panel.target.accepted_axes.sampler {
        // Re-picking the already-accepted sampler cancels any pending fit on the
        // host (`fit_id: ""`) and invalidates any in-flight superseded axis reply (M7, §5.1)!
        // If pole drafts are pending, commit them on the accepted sampler instead of stranding them (F2).
        let had_pending = panel.target.pending_sampler.is_some()
            || panel.target.fit_progress.is_some()
            || panel.target.axis_commit_in_flight;
        panel.target.pending_sampler = None;
        panel.target.fit_progress = None;
        panel.target.axis_commit_in_flight = false;
        panel.target.last_submitted_axes = None;
        let has_pole_drafts = panel.target.pole_drafts.iter().any(|d| d.is_pending());
        if has_pole_drafts {
            let mut next_axes = panel.target.accepted_axes.clone();
            for (i, draft) in panel.target.pole_drafts.iter().enumerate() {
                if draft.is_pending() {
                    *next_axes.pole_mut(i) = draft.draft.clone();
                }
            }
            commit_axes_edit(panel, next_axes);
        } else if had_pending {
            panel.target.axis_request_seq = panel.target.axis_request_seq.wrapping_add(1);
            if let Some(target_id) = panel.target.session.as_ref().map(|s| s.target_id.clone()) {
                panel.push_action(DiscoveryUiAction::PollTargetFit {
                    target_id,
                    fit_id: String::new(),
                });
            }
        }
        return;
    }
    let state = panel.target.sampler_state(sampler_value).cloned();
    if matches!(state, Some(SamplerState::Unavailable { .. })) {
        return;
    }
    panel.target.pending_sampler = Some(sampler_value.to_owned());
    let mut next_axes = panel.target.accepted_axes.clone();
    // Preserve any unapplied pole drafts when switching samplers (M2).
    for (i, draft) in panel.target.pole_drafts.iter().enumerate() {
        if draft.is_pending() {
            *next_axes.pole_mut(i) = draft.draft.clone();
        }
    }
    next_axes.sampler = sampler_value.to_owned();
    let baseline = panel
        .target
        .last_submitted_axes
        .as_ref()
        .unwrap_or(&panel.target.accepted_axes);
    if !axes_inputs_equal(&next_axes, baseline) {
        commit_axes_edit(panel, next_axes);
    }
}

fn commit_axes_edit(panel: &mut Panel, axes: TargetAxes) {
    let Some(session) = &panel.target.session else {
        return;
    };
    let target_id = session.target_id.clone();
    let frame_revision = session.frame_revision;
    let next_rev = frame_revision + 1;
    panel.target.axis_request_seq = panel.target.axis_request_seq.wrapping_add(1);
    let request_seq = panel.target.axis_request_seq;
    for draft in &mut panel.target.pole_drafts {
        if draft.is_pending() {
            draft.mark_sent(next_rev);
        }
    }
    panel.target.last_submitted_axes = Some(axes.clone());
    panel.target.axis_commit_in_flight = true;
    panel.push_action(DiscoveryUiAction::UpdateTargetAxes {
        request_seq,
        target_id,
        frame_revision,
        axes,
    });
}

pub(crate) fn build_sampler_combo_choices(target: &super::state::TargetUiState) -> ComboChoices {
    let selected = target
        .pending_sampler
        .clone()
        .unwrap_or_else(|| target.accepted_axes.sampler.clone());
    let options = target
        .samplers()
        .iter()
        .map(|s| ControlOption {
            value: s.value.clone(),
            label: s.label.clone(),
            detail: match &s.state {
                SamplerState::Unavailable { reason } => Some(reason.clone()),
                _ => None,
            },
        })
        .collect();
    let disabled = target
        .samplers()
        .iter()
        .filter(|s| matches!(s.state, SamplerState::Unavailable { .. }))
        .map(|s| s.value.clone())
        .collect();
    ComboChoices {
        identity: "discover.sampler".to_owned(),
        title: "Sampler".to_owned(),
        options,
        selected,
        disabled,
    }
}

// ---------------------------------------------------------------------------
// Sync / Display systems
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn sync_root_and_viewport(
    mut panel: ResMut<Panel>,
    pause: Res<PauseMenuState>,
    in_world: Option<Res<DiscoverInWorld>>,
    theme: Res<HudTheme>,
    time: Option<Res<Time<Real>>>,
    text_entry: Res<TextEntry>,
    viewport_tex: Res<TargetViewportTexture>,
    mut overlay_layout: ResMut<TargetViewportOverlayLayout>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut root_vis: ParamSet<(
        Query<&mut Node, With<TargetWorkspaceRoot>>,
        Query<
            (
                &mut Node,
                &ComputedNode,
                &UiGlobalTransform,
                &mut FocusRing,
                &mut HoverTip,
                &mut HoverTipAnchor,
            ),
            With<TargetViewportContainer>,
        >,
        Query<&mut Node, With<TargetControlsColumn>>,
        Query<&mut Node, With<TargetMixedTray>>,
        Query<&mut Node, With<TargetNoSeedView>>,
        Query<&mut Node, With<TargetErrorTray>>,
        Query<&mut Node, With<TargetProviderLostChip>>,
        Query<&mut ImageNode, With<TargetViewportImage>>,
    )>,
    mut initialized: Local<bool>,
    mut was_shown: Local<bool>,
) {
    let show_ws = pause.discovering() && panel.workspace == DiscoveryWorkspace::Target;
    if !show_ws {
        let needs_hide = !*initialized || *was_shown;
        *initialized = true;
        *was_shown = false;
        if needs_hide {
            for mut node in &mut root_vis.p0() {
                set!(node.display = Display::None);
            }
        }
        return;
    }
    *initialized = true;
    *was_shown = true;
    for mut node in &mut root_vis.p0() {
        set!(node.display = Display::Flex);
    }

    let compact = panel.compact;
    let phase = panel.target.phase.clone();
    let seeded_view = panel.target.is_seeded_ready_view();

    let win_w = crate::interface_window_width(&windows, in_world.as_deref(), &pause);
    let body_w = (win_w - 36.0 - 32.0).clamp(320.0, 1608.0);
    let mut vp_w = 0.0_f32;
    let mut vp_h = 0.0_f32;
    for (mut node, computed, transform, mut focus_ring, mut hover_tip, mut tip_anchor) in
        &mut root_vis.p1()
    {
        set!(node.display = display_if(seeded_view));
        if compact {
            set!(node.flex_grow = 0.0);
            set!(node.flex_shrink = 0.0);
            set!(node.aspect_ratio = Some(1.0));
            set!(node.width = Val::Auto);
            set!(node.height = Val::Percent(100.0));
        } else {
            set!(node.flex_grow = 1.0);
            set!(node.flex_shrink = 1.0);
            set!(node.aspect_ratio = None);
            set!(node.width = Val::Auto);
            set!(node.height = Val::Percent(100.0));
        }
        set!(focus_ring.active = panel.target.viewport_focused && !text_entry.is_active());
        let vp_rect = logical_rect(computed, transform);
        let size = computed.size() * computed.inverse_scale_factor();
        vp_w = size.x;
        vp_h = size.y;

        let (nb_tip, nb_anchor) = if let (Some(nb_idx), Some(session)) =
            (panel.target.hovered_neighbor, panel.target.session.as_ref())
        {
            let placed = place_neighbors(
                session
                    .neighbors
                    .iter()
                    .map(|n| (n.key.as_str(), n.distance, n.position)),
                session.mean_neighbor_angle,
                DEFAULT_NEIGHBOR_CAP,
            );
            let tip = placed.get(nb_idx).map(|nb| {
                let name = viewport_tex
                    .neighbor_names
                    .get(&nb.key)
                    .map(String::as_str)
                    .unwrap_or_else(|| super::state::point_key_display_name(&nb.key));
                format!(
                    "{name} \u{00b7} {:.1}\u{00d7} mean distance \u{00b7} click to aim toward it",
                    nb.distance / session.mean_neighbor_angle
                )
            });
            let anchor = overlay_layout
                .neighbor_rects
                .iter()
                .find(|(idx, ..)| *idx == nb_idx)
                .map(|(_, r, _)| {
                    let min = vp_rect.min + Vec2::new(r.x as f32, r.y as f32);
                    let max = min + Vec2::new(r.w as f32, r.h as f32);
                    Rect::from_corners(min, max)
                });
            (tip, anchor)
        } else {
            (None, None)
        };
        set!(hover_tip.0 = nb_tip.unwrap_or_default());
        set!(tip_anchor.0 = nb_anchor);
    }
    for mut node in &mut root_vis.p2() {
        set!(node.display = display_if(seeded_view));
        if compact {
            set!(node.width = Val::Auto);
            set!(node.flex_grow = 1.0);
            set!(node.flex_shrink = 1.0);
        } else {
            set!(node.width = Val::Px((body_w * 0.30).clamp(380.0, 460.0)));
            set!(node.flex_grow = 0.0);
            set!(node.flex_shrink = 0.0);
        }
    }
    for mut node in &mut root_vis.p3() {
        set!(node.display = display_if(matches!(phase, TargetPhase::MixedSpace { .. })));
    }
    for mut node in &mut root_vis.p4() {
        set!(node.display = display_if(matches!(phase, TargetPhase::NoSeed)));
    }
    for mut node in &mut root_vis.p5() {
        set!(node.display = display_if(matches!(phase, TargetPhase::Error { .. })));
    }
    for mut node in &mut root_vis.p6() {
        set!(node.display = display_if(matches!(phase, TargetPhase::ProviderLost)));
    }
    if let Some(handle) = &viewport_tex.handle {
        for mut img in &mut root_vis.p7() {
            if img.image != *handle {
                img.image = handle.clone();
            }
        }
    }

    // Framing ease (paused during active aim drag, §6.1, §6.5).
    if seeded_view && vp_w > 1.0 && vp_h > 1.0 {
        let min_side = (vp_w.min(vp_h)) as f64;
        if !matches!(panel.target.drag, Some(ViewportDrag::Aim(_))) {
            let nb_frame = if let Some(session) = &panel.target.session {
                let placed = place_neighbors(
                    session
                        .neighbors
                        .iter()
                        .map(|n| (n.key.as_str(), n.distance, n.position)),
                    session.mean_neighbor_angle,
                    DEFAULT_NEIGHBOR_CAP,
                );
                neighbor_framing_radius(&placed, min_side)
            } else {
                super::math::FRAME_MIN
            };
            let target_frame = want_frame(
                panel.target.effective_force(),
                panel.target.show_neighbors,
                nb_frame,
                min_side,
            );
            let dt = time.as_deref().map_or(0.016, Time::delta_secs);
            let ease_dur = theme.motion.hud_fade.duration.as_secs_f32();
            if ease_dur <= 0.0 {
                panel.target.cam.frame = target_frame;
            } else {
                let alpha = (1.0 - (-dt * 4.5 / ease_dur.max(0.05)).exp()) as f64;
                panel.target.cam.frame += (target_frame - panel.target.cam.frame) * alpha;
            }
            let zmax = zoom_max(vp_w as f64, vp_h as f64, panel.target.cam.frame);
            panel.target.cam.zoom = panel.target.cam.zoom.clamp(ZOOM_MIN, zmax);
        }
        overlay_layout.viewport_size = Vec2::new(vp_w, vp_h);
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_top_chips(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    mut top_chips_q: ParamSet<(
        Query<(&mut Node, &mut HoverTip), With<TargetSeedChip>>,
        Query<&mut Text, With<TargetSeedChipText>>,
        Query<&mut Node, With<TargetFittingChip>>,
        Query<&mut Text, With<TargetFittingChipText>>,
        Query<&mut Text, With<TargetNeighborsLabel>>,
        Query<&mut HudToggle, With<TargetNeighborsToggle>>,
        Query<&mut Node, With<TargetResetViewButton>>,
        Query<&mut Node, With<TargetResetViewLabel>>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Target {
        return;
    }
    let compact = panel.compact;
    let phase = &panel.target.phase;
    let interactive = panel.target.is_interactive();

    let seed_name = if panel.target.seed_name.is_empty() {
        panel
            .target
            .seed_key
            .as_deref()
            .map(super::state::point_key_display_name)
            .unwrap_or("seed")
            .to_owned()
    } else {
        panel.target.seed_name.clone()
    };
    let seed_chip_full = format!("Seed \u{00b7} {seed_name}");
    for (mut node, mut tip) in &mut top_chips_q.p0() {
        set!(node.display = display_if(!compact));
        set!(tip.0 = seed_chip_full.clone());
    }
    for mut text in &mut top_chips_q.p1() {
        if text.0 != seed_chip_full {
            text.0 = seed_chip_full.clone();
        }
    }
    let fitting_msg = if *phase == TargetPhase::Opening {
        Some("Opening image space\u{2026}".to_owned())
    } else if !panel.target.seed_texture_loaded && *phase == TargetPhase::Ready {
        Some("Loading seed image\u{2026}".to_owned())
    } else if let Some(fit) = &panel.target.fit_progress {
        let secs = fit.elapsed_ms / 1000;
        let label = panel.target.sampler_label(&fit.sampler);
        if secs > 0 {
            Some(format!("Fitting {label}\u{2026} {secs}s"))
        } else {
            Some(format!("Fitting {label}\u{2026}"))
        }
    } else if let Some(pending) = &panel.target.pending_sampler {
        let label = panel.target.sampler_label(pending);
        Some(format!("Fitting {label}\u{2026}"))
    } else {
        None
    };
    for mut node in &mut top_chips_q.p2() {
        set!(node.display = display_if(fitting_msg.is_some()));
    }
    if let Some(msg) = fitting_msg {
        for mut text in &mut top_chips_q.p3() {
            if text.0 != msg {
                text.0 = msg.clone();
            }
        }
    }
    for mut text in &mut top_chips_q.p4() {
        let label = if compact {
            "Neighbors"
        } else {
            "Show neighbors"
        };
        if text.0 != label {
            text.0 = label.to_owned();
        }
    }
    for mut toggle in &mut top_chips_q.p5() {
        set!(toggle.on = panel.target.show_neighbors);
        set!(toggle.disabled = !interactive);
    }
    for mut node in &mut top_chips_q.p6() {
        if compact {
            set!(node.width = Val::Px(28.0));
            set!(node.padding = UiRect::ZERO);
        } else {
            set!(node.width = Val::Auto);
            set!(node.padding = UiRect::horizontal(Val::Px(10.0)));
        }
    }
    for mut node in &mut top_chips_q.p7() {
        set!(node.display = display_if(!compact));
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_bottom_and_phase(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    in_world: Option<Res<DiscoverInWorld>>,
    theme: Res<HudTheme>,
    fonts: Option<Res<HudFonts>>,
    overlay_layout: Res<TargetViewportOverlayLayout>,
    mut bottom_and_phase_q: ParamSet<(
        Query<(&mut Node, &mut Text), With<TargetHintLine>>,
        Query<(&mut StatusLamp, &mut LampAnimation), With<TargetStatusLamp>>,
        Query<(&mut Text, &mut MenuText), With<TargetStatusText>>,
        Query<&mut Text, With<TargetSpaceLabel>>,
        Query<&mut Text, With<TargetMixedLayoutText>>,
        Query<&mut Text, With<TargetErrorText>>,
        Query<&mut Text, With<TargetErrorActionLabel>>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Target {
        return;
    }
    let compact = panel.compact;
    let phase = &panel.target.phase;
    let vp_w = overlay_layout.viewport_size.x.max(298.0);
    let hint_text = if crate::discover_in_world_active(in_world.as_deref(), &pause) {
        "Drag the handle or the sphere: aim \u{00b7} Drag outside / middle-drag: orbit \u{00b7} Scroll: zoom"
    } else {
        "Drag the handle or the sphere: aim \u{00b7} Drag outside / right-drag: orbit \u{00b7} Scroll: zoom"
    };

    for (mut node, mut text) in &mut bottom_and_phase_q.p0() {
        set!(node.display = display_if(!compact));
        if text.0 != hint_text {
            text.0 = hint_text.to_owned();
        }
    }

    let (status_tone, status_lit, status_ink, status_text) =
        build_status_readout_with_fonts(&panel.target, &theme, fonts.as_deref(), vp_w);
    for (mut lamp, mut anim) in &mut bottom_and_phase_q.p1() {
        set!(lamp.tone = status_tone);
        set!(lamp.lit = status_lit);
        anim.set_if_neq(LampAnimation::Static);
    }
    for (mut text, mut style) in &mut bottom_and_phase_q.p2() {
        if text.0 != status_text {
            text.0 = status_text.clone();
        }
        set!(style.ink = Some(status_ink));
    }

    let space_label = panel
        .target
        .session
        .as_ref()
        .map(|s| s.space_label.clone())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Image space".to_owned());
    for mut text in &mut bottom_and_phase_q.p3() {
        if text.0 != space_label {
            text.0 = space_label.clone();
        }
    }
    if let TargetPhase::MixedSpace { layout_label, .. } = phase {
        let line = format!("Current layout: {layout_label}");
        for mut text in &mut bottom_and_phase_q.p4() {
            if text.0 != line {
                text.0 = line.clone();
            }
        }
    }
    if let TargetPhase::Error {
        message,
        frame_limit,
    } = phase
    {
        let display_msg = if *frame_limit {
            let clean = message
                .strip_prefix("FrameLimit:")
                .map(str::trim)
                .unwrap_or(message);
            if clean.to_ascii_lowercase().contains("axis history is full") {
                clean.to_owned()
            } else {
                format!("Axis history is full. {clean}")
            }
        } else {
            message.clone()
        };
        for mut text in &mut bottom_and_phase_q.p5() {
            if text.0 != display_msg {
                text.0 = display_msg.clone();
            }
        }
        let action_label = if *frame_limit {
            "Reopen target"
        } else {
            "Retry"
        };
        for mut text in &mut bottom_and_phase_q.p6() {
            if text.0 != action_label {
                text.0 = action_label.to_owned();
            }
        }
    }
}

#[allow(clippy::type_complexity)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sync_samplers(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    in_world: Option<Res<DiscoverInWorld>>,
    theme: Res<HudTheme>,
    fonts: Option<Res<HudFonts>>,
    mut combo_state: ResMut<DiscoverComboState>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut sampler_q: ParamSet<(
        Query<(&mut Node, &mut HudSegmented), With<TargetSamplerSegmented>>,
        Query<
            (
                &mut Node,
                &mut HudKey,
                &mut HoverTip,
                &TargetSamplerSegmentButton,
            ),
            Without<TargetSamplerSegmented>,
        >,
        Query<(&mut Text, &TargetSamplerSegmentLabel)>,
        Query<&mut Node, With<TargetSamplerSingleRow>>,
        Query<&mut Text, With<TargetSamplerSingleLabel>>,
        Query<&mut Node, With<TargetSamplerUnavailableWell>>,
        Query<(&mut Node, &mut HudKey), With<TargetSamplerComboButton>>,
        Query<&mut Text, With<TargetSamplerComboLabel>>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Target {
        return;
    }

    let compact = panel.compact;
    let interactive = panel.target.is_interactive();
    let win_w = crate::interface_window_width(&windows, in_world.as_deref(), &pause);
    let body_w = (win_w - 36.0 - 32.0).clamp(320.0, 1608.0);

    let samplers = panel.target.samplers().to_vec();
    let active_sampler = panel
        .target
        .pending_sampler
        .clone()
        .unwrap_or_else(|| panel.target.accepted_axes.sampler.clone());
    let ctl_w = if compact {
        (body_w - 310.0).max(260.0)
    } else {
        (body_w * 0.30).clamp(380.0, 460.0)
    };
    let track_avail = (ctl_w - 24.0 - 54.0 - 8.0).max(120.0);
    let use_segmented = (2..=MAX_SAMPLER_SEGMENTS).contains(&samplers.len())
        && (track_avail / samplers.len() as f32) >= 64.0
        && samplers.iter().all(|s| {
            measure_text_width_with_fonts(&s.label, TextRole::Control, &theme, fonts.as_deref())
                + 16.0
                <= track_avail / samplers.len() as f32
        });
    let use_single = samplers.len() == 1;
    let use_unavail = samplers.is_empty();
    let use_combo = !use_segmented && !use_single && !use_unavail;

    if use_combo {
        combo_state.sampler = Some(build_sampler_combo_choices(&panel.target));
    } else {
        combo_state.sampler = None;
    }

    let selected_idx = samplers
        .iter()
        .position(|s| s.value == active_sampler)
        .unwrap_or(0);
    for (mut node, mut seg) in &mut sampler_q.p0() {
        set!(node.display = display_if(use_segmented));
        set!(seg.selected = selected_idx);
        set!(seg.disabled = !interactive);
    }
    for (mut node, mut key, mut tip, btn) in &mut sampler_q.p1() {
        if let Some(opt) = samplers.get(btn.0) {
            set!(node.display = Display::Flex);
            let unavail = match &opt.state {
                SamplerState::Unavailable { reason } => Some(reason.as_str()),
                _ => None,
            };
            set!(key.disabled = !interactive || unavail.is_some());
            set!(key.selected = btn.0 == selected_idx);
            set!(tip.0 = unavail.unwrap_or("").to_owned());
        } else {
            set!(node.display = Display::None);
        }
    }
    for (mut text, lbl) in &mut sampler_q.p2() {
        if let Some(opt) = samplers.get(lbl.0) {
            if text.0 != opt.label {
                text.0 = opt.label.clone();
            }
        }
    }
    for mut node in &mut sampler_q.p3() {
        set!(node.display = display_if(use_single));
    }
    if let Some(only) = samplers.first() {
        for mut text in &mut sampler_q.p4() {
            if text.0 != only.label {
                text.0 = only.label.clone();
            }
        }
    }
    for mut node in &mut sampler_q.p5() {
        set!(node.display = display_if(use_unavail));
    }
    for (mut node, mut key) in &mut sampler_q.p6() {
        set!(node.display = display_if(use_combo));
        set!(key.disabled = !interactive);
    }
    let combo_label = panel.target.sampler_label(&active_sampler);
    for mut text in &mut sampler_q.p7() {
        if text.0 != combo_label {
            text.0 = combo_label.clone();
        }
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_poles(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    theme: Res<HudTheme>,
    text_entry: Res<TextEntry>,
    mut pole_q: ParamSet<(
        Query<(
            &TargetAxisBadge,
            Option<&mut BackgroundColor>,
            Option<&mut BorderColor>,
            Option<&mut TextColor>,
        )>,
        Query<(&TargetPoleWell, &mut FocusRing)>,
        Query<(&TargetPoleText, &mut Text, &mut MenuText)>,
        Query<(&TargetPolePlaceholder, &mut Node)>,
        Query<(&TargetPoleDraftLamp, &mut Node)>,
        Query<(&TargetPoleClearButton, &mut Node)>,
        Query<(&TargetPoleSwapButton, &mut HudKey)>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Target {
        return;
    }
    let interactive = panel.target.is_interactive();
    let backdrop = ui_color(theme.axes.label_backdrop);
    for (badge, bg, border, text_color) in &mut pole_q.p0() {
        let axis_col = ui_color(theme.axes.labels[badge.0.min(2)]);
        if let Some(mut bg) = bg {
            set!(bg.0 = backdrop);
        }
        if let Some(mut border) = border {
            border.set_if_neq(BorderColor::all(axis_col));
        }
        if let Some(mut tc) = text_color {
            set!(tc.0 = axis_col);
        }
    }
    for (well, mut ring) in &mut pole_q.p1() {
        set!(ring.active = text_entry.editing() == Some(TextEntryTarget::TargetPole(well.0)));
    }
    for (pole, mut text, mut style) in &mut pole_q.p2() {
        let idx = pole.0 as usize;
        let editing = text_entry.editing() == Some(TextEntryTarget::TargetPole(pole.0));
        let shown = if editing {
            text_entry
                .before_text(TextEntryTarget::TargetPole(pole.0))
                .unwrap_or("")
                .to_owned()
        } else if panel.target.pole_drafts[idx].is_pending() {
            panel.target.pole_drafts[idx].draft.clone()
        } else {
            panel.target.accepted_axes.poles()[idx].to_owned()
        };
        if text.0 != shown {
            text.0 = shown;
        }
        let is_draft = panel.target.pole_drafts[idx].is_pending();
        set!(
            style.ink = Some(if is_draft {
                MenuInk::SECONDARY
            } else {
                MenuInk::PRIMARY
            })
        );
    }
    for (ph, mut node) in &mut pole_q.p3() {
        let cur = current_pole_text(&panel.target, &text_entry, ph.0);
        let editing = text_entry.editing() == Some(TextEntryTarget::TargetPole(ph.0));
        set!(node.display = display_if(cur.is_empty() && !editing));
    }
    for (lamp, mut node) in &mut pole_q.p4() {
        set!(node.display = display_if(panel.target.pole_drafts[lamp.0 as usize].is_pending()));
    }
    for (clr, mut node) in &mut pole_q.p5() {
        let cur = current_pole_text(&panel.target, &text_entry, clr.0);
        set!(node.display = display_if(!cur.is_empty() && interactive));
    }
    for (_swap, mut key) in &mut pole_q.p6() {
        set!(key.disabled = !interactive);
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_direction(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    in_world: Option<Res<DiscoverInWorld>>,
    theme: Res<HudTheme>,
    fonts: Res<HudFonts>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut dir_q: ParamSet<(
        Query<&mut HudKey, With<TargetFlipButton>>,
        Query<(&TargetDirectionSlider, &mut MenuSlider)>,
        Query<(&TargetDirectionFill, &mut Node)>,
        Query<(&TargetDirectionTitle, &mut Text, &mut HoverTip)>,
        Query<(&TargetDirectionReadout, &mut Text)>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Target {
        return;
    }
    let compact = panel.compact;
    let interactive = panel.target.is_interactive();
    let win_w = crate::interface_window_width(&windows, in_world.as_deref(), &pause);
    let body_w = (win_w - 36.0 - 32.0).clamp(320.0, 1608.0);
    let ctl_w = if compact {
        (body_w - 310.0).max(260.0)
    } else {
        (body_w * 0.30).clamp(380.0, 460.0)
    };

    let live_aimed = panel.target.live_row().is_some_and(|r| r.aimed);
    let live_xyz = panel.target.live_row().map_or([0.0; 3], |r| r.display_xyz);
    let axis_titles = panel.target.current_axis_titles();

    for mut key in &mut dir_q.p0() {
        set!(key.disabled = !interactive || !live_aimed);
    }
    for (_sl, mut slider) in &mut dir_q.p1() {
        set!(slider.disabled = !interactive);
    }
    for (fill, mut node) in &mut dir_q.p2() {
        let frac = if live_aimed {
            ((live_xyz[fill.0] + 1.0) * 0.5).clamp(0.0, 1.0) as f32
        } else {
            0.5
        };
        set!(node.width = Val::Percent(frac * 100.0));
    }
    for (title, mut text, mut tip) in &mut dir_q.p3() {
        let full = &axis_titles[title.0];
        let max_px = (ctl_w - 115.0).max(80.0);
        let (shown, cut) = ellipsize_for_fonts(
            full,
            max_px,
            TextRole::Control,
            &theme,
            Some(&fonts),
            EllipsisMode::End,
        );
        if text.0 != shown {
            text.0 = shown;
        }
        set!(tip.0 = if cut { full.clone() } else { String::new() });
    }
    for (ro, mut text) in &mut dir_q.p4() {
        let val = if live_aimed {
            format_signed_component(live_xyz[ro.0])
        } else {
            "\u{2014}".to_owned()
        };
        if text.0 != val {
            text.0 = val;
        }
    }
    let _ = fonts;
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_force_and_mix_head(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    mut force_mix_q: ParamSet<(
        Query<&mut MenuSlider, With<TargetForceSlider>>,
        Query<&mut Node, With<TargetForceFill>>,
        Query<&mut Text, With<TargetForceReadout>>,
        Query<&mut HudKey, With<TargetAddDirectionButton>>,
        Query<&mut Node, With<TargetMixSingleHint>>,
        Query<(&mut Node, &mut Text), With<TargetMixLimitNote>>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Target {
        return;
    }
    let interactive = panel.target.is_interactive();
    let live_aimed = panel.target.live_row().is_some_and(|r| r.aimed);
    let mean_ok = panel.target.mean_neighbor_angle() > 0.0;
    for mut slider in &mut force_mix_q.p0() {
        set!(slider.disabled = !interactive || !mean_ok);
    }
    for mut node in &mut force_mix_q.p1() {
        let frac = (panel.target.force / MAX_FORCE).clamp(0.0, 1.0) as f32;
        set!(node.width = Val::Percent(frac * 100.0));
    }
    let force_str = format!("{:.2}\u{00d7}", panel.target.force);
    for mut text in &mut force_mix_q.p2() {
        if text.0 != force_str {
            text.0 = force_str.clone();
        }
    }
    let can_add = interactive
        && live_aimed
        && panel.target.pending_sampler.is_none()
        && !panel.target.axis_commit_in_flight
        && panel.target.directions.len() < MAX_DIRECTIONS;
    for mut key in &mut force_mix_q.p3() {
        set!(key.disabled = !can_add);
    }
    let multi = panel.target.multi();
    for mut node in &mut force_mix_q.p4() {
        set!(node.display = display_if(!multi));
    }
    for (mut node, mut text) in &mut force_mix_q.p5() {
        if let Some(msg) = &panel.target.mix_limit_note {
            set!(node.display = Display::Flex);
            if text.0 != *msg {
                text.0 = msg.clone();
            }
        } else {
            set!(node.display = Display::None);
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn sync_mix_a(
    mut commands: Commands,
    mut panel: ResMut<Panel>,
    pause: Res<PauseMenuState>,
    theme: Res<HudTheme>,
    fonts: Option<Res<HudFonts>>,
    mix_container_q: Query<(Entity, Option<&Children>), With<TargetMixListContainer>>,
    mut scroll_bodies: Query<(&MenuScrollBody, &mut ScrollPosition, &ComputedNode)>,
    mut mix_a: ParamSet<(
        Query<(&TargetMixRow, &mut Node, &mut BorderColor, &mut HoverTip)>,
        Query<(&TargetMixBadge, &mut BackgroundColor)>,
        Query<(&TargetMixBadgeText, &mut TextColor)>,
        Query<(
            &TargetMixSummary,
            &ComputedNode,
            &mut Text,
            &mut MenuText,
            &mut HoverTip,
        )>,
        Query<(&TargetMixLiveTag, &mut Node)>,
        Query<(&TargetMixUnavailPill, &mut Node)>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Target {
        return;
    }
    let multi = panel.target.multi();
    let axis_titles = panel.target.current_axis_titles();
    if multi {
        if let Ok((container, children)) = mix_container_q.single() {
            let current_count = children.map_or(0, |c| c.len());
            let want = panel.target.directions.len().min(MAX_DIRECTIONS);
            if current_count < want {
                commands.entity(container).with_children(|parent| {
                    for idx in current_count..want {
                        spawn_mix_row(parent, idx);
                    }
                });
            }
        }
    }

    if panel.target.scroll_mix_into_view {
        panel.target.scroll_mix_into_view = false;
        for (body, mut scroll, computed) in &mut scroll_bodies {
            if body.0 == PauseScreen::Discover && computed.size().y > 0.0 {
                scroll.y += 140.0;
            }
        }
    }

    let live_border = ui_color(theme.search.highlight.with_alpha(0.45));
    let badge_live_bg = ui_color(theme.search.highlight);
    let badge_locked_bg = ui_color(theme.search.domain.accent);
    let badge_ink = ui_color(theme.ink.inverse);
    let dir_count = if multi {
        panel.target.directions.len()
    } else {
        0
    };
    for (row, mut node, mut border, mut tip) in &mut mix_a.p0() {
        let shown = row.0 < dir_count;
        set!(node.display = display_if(shown));
        if shown {
            let is_live = row.0 == panel.target.live_index;
            border.set_if_neq(BorderColor::all(if is_live {
                live_border
            } else {
                Color::NONE
            }));
            let d = &panel.target.directions[row.0];
            let unavail = !is_live
                && matches!(
                    d.display_coord,
                    DisplayCoord::Unavailable | DisplayCoord::Degenerate
                );
            set!(
                tip.0 = if is_live {
                    String::new()
                } else if unavail {
                    format!("Locked to its {} axes", d.sampler_label)
                } else {
                    "Click to make this the live direction and aim it again".to_owned()
                }
            );
        }
    }
    for (badge, mut bg) in &mut mix_a.p1() {
        if badge.0 < dir_count {
            set!(
                bg.0 = if badge.0 == panel.target.live_index {
                    badge_live_bg
                } else {
                    badge_locked_bg
                }
            );
        }
    }
    for (_, mut tc) in &mut mix_a.p2() {
        set!(tc.0 = badge_ink);
    }
    for (sum, node, mut text, mut style, mut tip) in &mut mix_a.p3() {
        if let Some(d) = panel.target.directions.get(sum.0) {
            let is_live = sum.0 == panel.target.live_index;
            let full = d.summary_text(is_live, &axis_titles);
            let max_px = (node.size().x * node.inverse_scale_factor() - 6.0).max(1.0);
            let (shown, cut) = ellipsize_for_fonts(
                &full,
                max_px,
                TextRole::Body,
                &theme,
                fonts.as_deref(),
                EllipsisMode::End,
            );
            if text.0 != shown {
                text.0 = shown;
            }
            set!(
                style.ink = Some(if is_live && !d.aimed {
                    MenuInk::MUTED
                } else {
                    MenuInk::PRIMARY
                })
            );
            set!(tip.0 = if cut { full } else { String::new() });
        }
    }
    for (tag, mut node) in &mut mix_a.p4() {
        set!(node.display = display_if(tag.0 < dir_count && tag.0 == panel.target.live_index));
    }
    for (pill, mut node) in &mut mix_a.p5() {
        let unavail = panel.target.directions.get(pill.0).is_some_and(|d| {
            pill.0 != panel.target.live_index
                && matches!(
                    d.display_coord,
                    DisplayCoord::Unavailable | DisplayCoord::Degenerate
                )
        });
        set!(node.display = display_if(pill.0 < dir_count && unavail));
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_mix_b(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    mut mix_b: ParamSet<(
        Query<(&TargetMixUnavailPillText, &mut Text)>,
        Query<(&TargetMixUnavailNote, &mut Node, &mut Text)>,
        Query<(&TargetMixRemoveButton, &mut HudKey)>,
        Query<(&TargetMixWeightSlider, &mut MenuSlider)>,
        Query<(&TargetMixWeightFill, &mut Node)>,
        Query<(&TargetMixWeightReadout, &mut Text)>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Target {
        return;
    }
    let interactive = panel.target.is_interactive();
    let multi = panel.target.multi();
    let dir_count = if multi {
        panel.target.directions.len()
    } else {
        0
    };
    for (pill_txt, mut text) in &mut mix_b.p0() {
        if let Some(d) = panel.target.directions.get(pill_txt.0) {
            let label = format!("{} axes", d.sampler_label);
            if text.0 != label {
                text.0 = label;
            }
        }
    }
    for (note, mut node, mut text) in &mut mix_b.p1() {
        if let Some(d) = panel.target.directions.get(note.0) {
            let unavail = note.0 != panel.target.live_index
                && matches!(
                    d.display_coord,
                    DisplayCoord::Unavailable | DisplayCoord::Degenerate
                );
            set!(node.display = display_if(note.0 < dir_count && unavail));
            if unavail {
                let msg = format!(
                    "Aimed in {} axes, so it is not drawn in these. Weight and remove still work. Switch the sampler back to aim it again.",
                    d.sampler_label
                );
                if text.0 != msg {
                    text.0 = msg;
                }
            }
        } else {
            set!(node.display = Display::None);
        }
    }
    for (_, mut key) in &mut mix_b.p2() {
        set!(key.disabled = !interactive);
    }
    for (_, mut slider) in &mut mix_b.p3() {
        set!(slider.disabled = !interactive);
    }
    for (fill, mut node) in &mut mix_b.p4() {
        if let Some(d) = panel.target.directions.get(fill.0) {
            set!(node.width = Val::Percent((d.weight.clamp(0.0, 1.0) * 100.0) as f32));
        }
    }
    for (ro, mut text) in &mut mix_b.p5() {
        if let Some(d) = panel.target.directions.get(ro.0) {
            let v = format!("{:.2}", d.weight);
            if text.0 != v {
                text.0 = v;
            }
        }
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_footer(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    viewport_tex: Res<TargetViewportTexture>,
    mut footer_q: ParamSet<(
        Query<&mut Node, With<TargetFooterSet>>,
        Query<(&mut Node, &mut ImageNode), With<TargetFooterSeedThumb>>,
        Query<(&mut Node, &mut Text), With<TargetFooterSeedName>>,
        Query<&mut Node, With<TargetFooterWarnLamp>>,
        Query<(&mut Text, &mut MenuText), With<TargetFooterStatus>>,
        Query<&mut Node, With<TargetFooterToPoolsButton>>,
        Query<(&mut Node, &mut HudKey), With<TargetFooterPrimaryButton>>,
        Query<&mut Text, With<TargetFooterPrimaryLabel>>,
    )>,
    mut initialized: Local<bool>,
    mut was_shown: Local<bool>,
) {
    let show_ws = pause.discovering() && panel.workspace == DiscoveryWorkspace::Target;
    if !show_ws {
        let needs_hide = !*initialized || *was_shown;
        *initialized = true;
        *was_shown = false;
        if needs_hide {
            for mut node in &mut footer_q.p0() {
                set!(node.display = Display::None);
            }
        }
        return;
    }
    *initialized = true;
    *was_shown = true;
    for mut node in &mut footer_q.p0() {
        set!(node.display = Display::Flex);
    }

    let compact = panel.compact;
    let phase = &panel.target.phase;
    let seeded_view = panel.target.is_seeded_ready_view();
    let seed_name = if panel.target.seed_name.is_empty() {
        panel
            .target
            .seed_key
            .as_deref()
            .map(super::state::point_key_display_name)
            .unwrap_or("seed")
            .to_owned()
    } else {
        panel.target.seed_name.clone()
    };
    let normal = seeded_view;
    let cta_width = if compact {
        super::PRIMARY_CTA_WIDTH_COMPACT
    } else {
        super::PRIMARY_CTA_WIDTH_REGULAR
    };
    for (mut node, mut img) in &mut footer_q.p1() {
        if let Some(seed_tex) = &viewport_tex.seed_texture {
            set!(node.display = display_if(normal));
            if img.image != *seed_tex {
                img.image = seed_tex.clone();
            }
        } else {
            set!(node.display = Display::None);
            if img.image != Handle::default() {
                img.image = Handle::default();
            }
        }
    }
    for (mut node, mut text) in &mut footer_q.p2() {
        set!(node.display = display_if(normal));
        if text.0 != seed_name {
            text.0 = seed_name.clone();
        }
    }
    for mut node in &mut footer_q.p3() {
        set!(node.display = display_if(matches!(phase, TargetPhase::MixedSpace { .. })));
    }
    let (foot_status, foot_ink, show_to_pools, cta_text, cta_disabled) = match phase {
        TargetPhase::NoSeed => {
            let can_use = panel
                .scene_selection
                .can_use_as_seed(|e| panel.can_target(e));
            let status = if can_use {
                format!(
                    "1 image selected in the scene: {}",
                    panel.scene_selection.display_name
                )
            } else {
                "Select one image in the scene first".to_owned()
            };
            (
                status,
                MenuInk::SECONDARY,
                true,
                "Use selected image as seed".to_owned(),
                !can_use,
            )
        }
        TargetPhase::MixedSpace { .. } => (
            "Image space needed".to_owned(),
            MenuInk::SECONDARY,
            false,
            "Switch to image space".to_owned(),
            false,
        ),
        _ => {
            let ready = panel.target.is_ready_to_search();
            let (status, ink) = if let Some(note) = &panel.target.note {
                (note.clone(), MenuInk::Warning)
            } else if let Some(pending) = &panel.target.pending_sampler {
                (
                    format!(
                        "Fitting {}. Search unlocks when the fit lands.",
                        panel.target.sampler_label(pending)
                    ),
                    MenuInk::MUTED,
                )
            } else if *phase == TargetPhase::Opening {
                ("Opening image space\u{2026}".to_owned(), MenuInk::MUTED)
            } else if *phase == TargetPhase::ProviderLost {
                (
                    "Target provider unavailable. Waiting to reconnect\u{2026}".to_owned(),
                    MenuInk::Warning,
                )
            } else if ready {
                (
                    "Results will be ranked by how close they land to the target point.".to_owned(),
                    MenuInk::MUTED,
                )
            } else {
                (
                    "Aim the vector to rank results by it.".to_owned(),
                    MenuInk::MUTED,
                )
            };
            (
                status,
                ink,
                false,
                "Search with this target \u{2192}".to_owned(),
                !ready,
            )
        }
    };
    for (mut text, mut style) in &mut footer_q.p4() {
        if text.0 != foot_status {
            text.0 = foot_status.clone();
        }
        set!(style.ink = Some(foot_ink));
    }
    for mut node in &mut footer_q.p5() {
        set!(node.display = display_if(show_to_pools));
    }
    for (mut node, mut key) in &mut footer_q.p6() {
        set!(node.width = Val::Px(cta_width));
        set!(key.disabled = cta_disabled);
        // Only a key that can be pressed takes the accent.
        set!(key.selected = !cta_disabled);
    }
    for mut text in &mut footer_q.p7() {
        if text.0 != cta_text {
            text.0 = cta_text.clone();
        }
    }
}

/// Computes overlay geometry into `TargetViewportOverlayLayout` and places
/// clickable pole labels & locked-direction numbered badges (§6.2).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn sync_overlay_poles_and_badges(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    theme: Res<HudTheme>,
    fonts: Option<Res<HudFonts>>,
    viewport_tex: Res<TargetViewportTexture>,
    mut layout: ResMut<TargetViewportOverlayLayout>,
    viewport_q: Query<&ComputedNode, With<TargetViewportContainer>>,
    mut overlay_q: ParamSet<(
        Query<(
            &TargetPoleOverlayButton,
            &mut Node,
            &mut BackgroundColor,
            &mut HoverTip,
        )>,
        Query<(&TargetPoleOverlayText, &mut Text, &mut TextColor)>,
        Query<(&TargetLockedBadge, &mut Node, &mut BackgroundColor)>,
        Query<(&TargetLockedBadgeText, &mut TextColor)>,
    )>,
    mut initialized: Local<bool>,
    mut was_active: Local<bool>,
) {
    let active = pause.discovering() && panel.is_target_viewport_live();
    let (vp_w, vp_h) = if active {
        viewport_q
            .single()
            .ok()
            .map(|c| {
                let s = c.size() * c.inverse_scale_factor();
                (s.x as f64, s.y as f64)
            })
            .unwrap_or((0.0, 0.0))
    } else {
        (0.0, 0.0)
    };

    if !active || vp_w < 16.0 || vp_h < 16.0 {
        let needs_clear = !*initialized || *was_active;
        *initialized = true;
        *was_active = false;
        if needs_clear {
            layout.seed_rect = None;
            layout.handle_center = None;
            layout.handle_head_segment = None;
            layout.pole_rects = [None; 6];
            layout.target_tag_rect = None;
            layout.reticle_center = None;
            layout.neighbor_rects.clear();
            for (_, mut n, ..) in &mut overlay_q.p0() {
                set!(n.display = Display::None);
            }
            for (_, mut n, _) in &mut overlay_q.p2() {
                set!(n.display = Display::None);
            }
        }
        return;
    }
    *initialized = true;
    *was_active = true;

    let cam = CameraSnapshot::build(panel.target.cam, vp_w, vp_h);
    let safe = safe_rect(vp_w, vp_h);
    let aspect = if viewport_tex.seed_aspect > 0.01 {
        viewport_tex.seed_aspect as f64
    } else {
        1.5
    };
    let seed_rect = cam.seed_rect(aspect);
    layout.viewport_size = Vec2::new(vp_w as f32, vp_h as f32);
    layout.seed_rect = Some(seed_rect);

    let s0 = cam.focal / cam.d;

    // 1. Neighbor hit rects (for hover/click & X-ray occlusion test).
    layout.neighbor_rects.clear();
    if panel.target.show_neighbors {
        if let Some(session) = &panel.target.session {
            let placed = place_neighbors(
                session
                    .neighbors
                    .iter()
                    .map(|n| (n.key.as_str(), n.distance, n.position)),
                session.mean_neighbor_angle,
                DEFAULT_NEIGHBOR_CAP,
            );
            let max_r = (cam.frame - 0.05).max(0.35);
            for (idx, nb) in placed.iter().enumerate() {
                let r = nb.radius.min(max_r);
                let q = cam.project(v_mul(nb.dir, r));
                if q.z <= 0.05 {
                    continue;
                }
                let side = super::math::NEIGHBOR_LONG_SIDE * q.s;
                let nb_box = Box2::from_center(q.x, q.y, side, side * 0.8);
                if nb_box.max_x() < safe.x0
                    || nb_box.x > safe.x1
                    || nb_box.max_y() < safe.y0
                    || nb_box.y > safe.y1
                {
                    continue;
                }
                layout.neighbor_rects.push((idx, nb_box, q.z));
            }
        }
    }

    // 2. Live handle & split-tip arrowhead projection.
    let live_info = panel.target.live_row().filter(|r| r.aimed).map(|r| {
        let dir = v_norm(r.display_xyz);
        let hp = cam.project(dir);
        let rh = cam.handle_screen_radius(hp);
        let tail = cam.project(v_mul(dir, 0.78));
        let tip = cam.project(v_mul(dir, 1.13));
        let barb_px = 0.115 * hp.s;
        (
            hp,
            rh,
            (
                Point2::new(tail.x, tail.y),
                Point2::new(tip.x, tip.y),
                barb_px,
            ),
        )
    });
    if let Some((hp, rh, seg)) = live_info {
        layout.handle_center = Some(Point2::new(hp.x, hp.y));
        layout.handle_head_segment = Some(seg);
        layout.handle_radius = rh;
        layout.handle_back = hp.z > cam.d;
    } else {
        layout.handle_center = None;
        layout.handle_head_segment = None;
        layout.handle_radius = 0.0;
        layout.handle_back = false;
    }

    // 3. Locked-direction numbered discs (only DisplayCoord::Available, §6.2) -> also soft obstacles!
    let mut soft_obstacles: Vec<Box2> = Vec::new();
    let badge_bg = ui_color(theme.search.domain.accent);
    let badge_ink = ui_color(theme.ink.inverse);
    let mut locked_positions: Vec<(usize, Point2)> = Vec::new();
    for (i, d) in panel.target.directions.iter().enumerate() {
        if i == panel.target.live_index || !d.aimed {
            continue;
        }
        if let DisplayCoord::Available(xyz) = d.display_coord {
            let p = cam.project(v_norm(xyz));
            if p.z > 0.05 && p.x >= safe.x0 && p.x <= safe.x1 && p.y >= safe.y0 && p.y <= safe.y1 {
                locked_positions.push((i, Point2::new(p.x, p.y)));
                soft_obstacles.push(Box2::from_center(p.x, p.y, 16.0, 16.0));
            }
        }
    }
    for (badge, mut node, mut bg) in &mut overlay_q.p2() {
        if let Some((_, pt)) = locked_positions.iter().find(|(i, _)| *i == badge.0) {
            set!(node.display = Display::Flex);
            set!(node.left = Val::Px((pt.x - 8.0) as f32));
            set!(node.top = Val::Px((pt.y - 8.0) as f32));
            set!(bg.0 = badge_bg);
        } else {
            set!(node.display = Display::None);
        }
    }
    for (_, mut tc) in &mut overlay_q.p3() {
        set!(tc.0 = badge_ink);
    }

    // 4. Target reticle soft obstacle.
    let disp_res = panel.target.display_resultant();
    let eff_force = panel.target.effective_force();
    let reticle_info = match disp_res {
        DisplayCoord::Available(xyz) if eff_force > 0.005 => {
            let rn = v_norm(xyz);
            project_or_pin_target(&cam, rn, eff_force, safe).map(|(pt, s, edge)| {
                let mut rt = (8.0 * s / s0).clamp(5.0, 11.0);
                let merged = !edge
                    && layout
                        .handle_center
                        .is_some_and(|hc| pt.dist(hc) < layout.handle_radius + rt);
                if merged {
                    rt = layout.handle_radius + 7.0;
                }
                (pt, rt, merged)
            })
        }
        _ => None,
    };
    if let Some((pt, rt, merged)) = reticle_info {
        soft_obstacles.push(Box2::from_center(
            pt.x,
            pt.y,
            rt * 2.0 + 6.0,
            rt * 2.0 + 6.0,
        ));
        layout.reticle_center = Some(pt);
        layout.reticle_merged = merged;
    } else {
        layout.reticle_center = None;
        layout.reticle_merged = false;
    }

    // 5. Pole labels via `layout_pole_labels` (§6.2).
    let axes = &panel.target.accepted_axes;
    let max_label_tw = ((safe.x1 - safe.x0) - 24.0).max(60.0) as f32;
    let mut wanted = Vec::with_capacity(6);
    let mut pole_strings: Vec<(String, String, bool)> = Vec::with_capacity(6);
    for a in 0..3 {
        let neg = axes.poles()[a * 2];
        let pos = axes.poles()[a * 2 + 1];
        let fallback = if axes.titles[a].is_empty() {
            match a {
                0 => "Axis 1",
                1 => "Axis 2",
                _ => "Axis 3",
            }
        } else {
            axes.titles[a].as_str()
        };
        for positive in [false, true] {
            let mut anchor = [0.0; 3];
            anchor[a] = if positive {
                POLE_ANCHOR_RADIUS
            } else {
                -POLE_ANCHOR_RADIUS
            };
            let q = cam.project(anchor);
            let full = pole_label_text(neg, pos, fallback, positive);
            let (shown, _) = ellipsize_for_fonts(
                &full,
                max_label_tw,
                TextRole::Control,
                &theme,
                fonts.as_deref(),
                EllipsisMode::End,
            );
            let tw =
                measure_text_width_with_fonts(&shown, TextRole::Control, &theme, fonts.as_deref())
                    as f64;
            let back = q.z > cam.d;
            wanted.push(PoleLabelWanted {
                x: q.x,
                y: q.y,
                w: (tw + 12.0).min(safe.x1 - safe.x0),
                h: 18.0,
                back,
            });
            pole_strings.push((shown, full, back));
        }
    }
    let env = OverlayEnv {
        safe,
        seed: Some(seed_rect),
        soft_avoid: soft_obstacles,
        cx: cam.cx,
        cy: cam.cy,
        gap: 4.0,
    };
    let placed_poles = layout_pole_labels(&wanted, &env);
    for (slot, placed) in layout.pole_rects.iter_mut().zip(placed_poles.iter()) {
        *slot = placed.rect();
    }

    let backdrop_col = theme.axes.label_backdrop;
    for (btn, mut node, mut bg, mut tip) in &mut overlay_q.p0() {
        let idx = btn.axis * 2 + usize::from(btn.positive);
        if let Some(r) = layout.pole_rects[idx] {
            let back = pole_strings[idx].2;
            let alpha_mul = if back { 0.6 } else { 1.0 };
            set!(node.display = Display::Flex);
            set!(node.left = Val::Px(r.x as f32));
            set!(node.top = Val::Px(r.y as f32));
            set!(node.width = Val::Px(r.w as f32));
            set!(node.height = Val::Px(r.h as f32));
            set!(bg.0 = ui_color(backdrop_col.with_alpha(backdrop_col.0[3] * alpha_mul)));
            set!(tip.0 = format!("{} \u{00b7} click to aim at this pole", pole_strings[idx].1));
        } else {
            set!(node.display = Display::None);
        }
    }
    for (lbl, mut text, mut color) in &mut overlay_q.p1() {
        let idx = lbl.axis * 2 + usize::from(lbl.positive);
        let (shown, _, back) = &pole_strings[idx];
        if text.0 != *shown {
            text.0 = shown.clone();
        }
        let base = theme.axes.labels[lbl.axis.min(2)];
        let tinted = if lbl.positive {
            base
        } else {
            let scale = theme.axes.neg_label_scale;
            let lift = theme.axes.neg_label_lift;
            Rgba::new(
                base.0[0] * scale * (1.0 - lift) + lift,
                base.0[1] * scale * (1.0 - lift) + lift,
                base.0[2] * scale * (1.0 - lift) + lift,
                base.0[3],
            )
        };
        let alpha = if *back { 0.6 } else { 1.0 };
        set!(color.0 = ui_color(tinted.with_alpha(tinted.0[3] * alpha)));
    }
}

/// Places target reticle, cross ticks, TARGET tag, dotted ray, integer force ticks, and tether (§6.2).
#[allow(clippy::type_complexity)]
pub(crate) fn sync_overlay_reticle(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    theme: Res<HudTheme>,
    mut layout: ResMut<TargetViewportOverlayLayout>,
    mut reticle_a: ParamSet<(
        Query<(&mut Node, &mut BorderColor), With<TargetReticleRing>>,
        Query<(&TargetReticleTick, &mut Node, &mut BackgroundColor)>,
        Query<(&mut Node, &mut BackgroundColor), With<TargetTagOverlay>>,
        Query<(&TargetRayDot, &mut Node, &mut BackgroundColor)>,
        Query<(&TargetForceTick, &mut Node, &mut BorderColor)>,
        Query<(&TargetTetherDot, &mut Node, &mut BackgroundColor)>,
    )>,
    mut initialized: Local<bool>,
    mut was_active: Local<bool>,
) {
    let vp_w = layout.viewport_size.x as f64;
    let vp_h = layout.viewport_size.y as f64;
    let active =
        pause.discovering() && panel.is_target_viewport_live() && vp_w >= 16.0 && vp_h >= 16.0;
    if !active {
        let needs_clear = !*initialized || *was_active;
        *initialized = true;
        *was_active = false;
        if needs_clear {
            if layout.target_tag_rect.is_some() {
                layout.target_tag_rect = None;
            }
            for (mut n, _) in &mut reticle_a.p0() {
                set!(n.display = Display::None);
            }
            for (_, mut n, _) in &mut reticle_a.p1() {
                set!(n.display = Display::None);
            }
            for (mut n, _) in &mut reticle_a.p2() {
                set!(n.display = Display::None);
            }
            for (_, mut n, _) in &mut reticle_a.p3() {
                set!(n.display = Display::None);
            }
            for (_, mut n, _) in &mut reticle_a.p4() {
                set!(n.display = Display::None);
            }
            for (_, mut n, _) in &mut reticle_a.p5() {
                set!(n.display = Display::None);
            }
        }
        return;
    }
    *initialized = true;
    *was_active = true;

    let cam = CameraSnapshot::build(panel.target.cam, vp_w, vp_h);
    let safe = safe_rect(vp_w, vp_h);
    let origin_p = cam.project([0.0, 0.0, 0.0]);
    let s0 = cam.focal / cam.d;

    let disp_res = panel.target.display_resultant();
    let eff_force = panel.target.effective_force();
    let reticle_info = match disp_res {
        DisplayCoord::Available(xyz) if eff_force > 0.005 => {
            let rn = v_norm(xyz);
            project_or_pin_target(&cam, rn, eff_force, safe).map(|(pt, s, edge)| {
                let mut rt = (8.0 * s / s0).clamp(5.0, 11.0);
                let merged = !edge
                    && layout
                        .handle_center
                        .is_some_and(|hc| pt.dist(hc) < layout.handle_radius + rt);
                if merged {
                    rt = layout.handle_radius + 7.0;
                }
                (rn, pt, rt, edge, merged)
            })
        }
        _ => None,
    };

    let filament = ui_color(theme.search.filament);
    let filament_ray = ui_color(theme.search.filament.with_alpha(0.55));
    let tag_bg = ui_color(theme.axes.label_backdrop);

    if let Some((rn, pt, rt, edge, merged)) = reticle_info {
        for (mut node, mut border) in &mut reticle_a.p0() {
            if merged {
                set!(node.display = Display::None);
            } else {
                set!(node.display = Display::Flex);
                set!(node.left = Val::Px((pt.x - rt) as f32));
                set!(node.top = Val::Px((pt.y - rt) as f32));
                set!(node.width = Val::Px((rt * 2.0) as f32));
                set!(node.height = Val::Px((rt * 2.0) as f32));
                border.set_if_neq(BorderColor::all(filament));
            }
        }
        let tick_specs = [
            (pt.x + rt - 3.0, pt.y - 0.8, 7.0, 1.6),
            (pt.x - rt - 4.0, pt.y - 0.8, 7.0, 1.6),
            (pt.x - 0.8, pt.y + rt - 3.0, 1.6, 7.0),
            (pt.x - 0.8, pt.y - rt - 4.0, 1.6, 7.0),
        ];
        for (tick, mut node, mut bg) in &mut reticle_a.p1() {
            let (tx, ty, tw, th) = tick_specs[tick.0.min(3)];
            set!(node.display = Display::Flex);
            set!(node.left = Val::Px(tx as f32));
            set!(node.top = Val::Px(ty as f32));
            set!(node.width = Val::Px(tw as f32));
            set!(node.height = Val::Px(th as f32));
            set!(bg.0 = filament);
        }
        for (dot, mut node, mut bg) in &mut reticle_a.p3() {
            let frac = (dot.0 as f64 + 1.0) / (OVERLAY_LINE_SEGMENTS as f64 + 1.0);
            let x = origin_p.x + (pt.x - origin_p.x) * frac;
            let y = origin_p.y + (pt.y - origin_p.y) * frac;
            set!(node.display = Display::Flex);
            set!(node.left = Val::Px((x - 1.5) as f32));
            set!(node.top = Val::Px((y - 1.5) as f32));
            set!(bg.0 = filament_ray);
        }
        let whole_count = if edge {
            0
        } else {
            (eff_force + 1e-9).floor() as usize
        };
        for (tick, mut node, mut border) in &mut reticle_a.p4() {
            let mult = tick.0 + 1;
            if mult <= whole_count {
                let q = cam.project(v_mul(rn, mult as f64));
                if q.z > 0.05 {
                    set!(node.display = Display::Flex);
                    set!(node.left = Val::Px((q.x - 3.0) as f32));
                    set!(node.top = Val::Px((q.y - 3.0) as f32));
                    border.set_if_neq(BorderColor::all(filament));
                    continue;
                }
            }
            set!(node.display = Display::None);
        }
        if merged {
            layout.target_tag_rect = None;
        } else {
            let env = OverlayEnv {
                safe,
                seed: layout.seed_rect,
                soft_avoid: Vec::new(),
                cx: cam.cx,
                cy: cam.cy,
                gap: 4.0,
            };
            let mut taken: Vec<Box2> = layout.pole_rects.iter().flatten().copied().collect();
            if let Some(hc) = layout.handle_center {
                let r = layout.handle_radius;
                taken.push(Box2::from_center(hc.x, hc.y, r * 2.0, r * 2.0));
            }
            layout.target_tag_rect =
                place_target_tag(pt, rt, TARGET_TAG_W, TARGET_TAG_H, &env, &taken);
        }
        for (mut node, mut bg) in &mut reticle_a.p2() {
            if let Some(r) = layout.target_tag_rect {
                set!(node.display = Display::Flex);
                set!(node.left = Val::Px(r.x as f32));
                set!(node.top = Val::Px(r.y as f32));
                set!(bg.0 = tag_bg);
            } else {
                set!(node.display = Display::None);
            }
        }
    } else {
        layout.target_tag_rect = None;
        for (mut node, _) in &mut reticle_a.p0() {
            set!(node.display = Display::None);
        }
        for (_, mut node, _) in &mut reticle_a.p1() {
            set!(node.display = Display::None);
        }
        for (mut node, _) in &mut reticle_a.p2() {
            set!(node.display = Display::None);
        }
        for (_, mut node, _) in &mut reticle_a.p3() {
            set!(node.display = Display::None);
        }
        for (_, mut node, _) in &mut reticle_a.p4() {
            set!(node.display = Display::None);
        }
    }

    let show_tether = matches!(panel.target.drag, Some(ViewportDrag::Aim(_)))
        && panel
            .target
            .pointer_vp_px
            .is_some_and(|p| (p.x - cam.cx).hypot(p.y - cam.cy) > cam.r_px)
        && layout.handle_center.is_some();
    let tether_col = ui_color(theme.search.highlight.with_alpha(0.35));
    for (dot, mut node, mut bg) in &mut reticle_a.p5() {
        if let (true, Some(ptr), Some(hc)) = (
            show_tether,
            panel.target.pointer_vp_px,
            layout.handle_center,
        ) {
            let frac = (dot.0 as f64 + 1.0) / (OVERLAY_LINE_SEGMENTS as f64 + 1.0);
            let x = hc.x + (ptr.x - hc.x) * frac;
            let y = hc.y + (ptr.y - hc.y) * frac;
            set!(node.display = Display::Flex);
            set!(node.left = Val::Px((x - 1.5) as f32));
            set!(node.top = Val::Px((y - 1.5) as f32));
            set!(bg.0 = tether_col);
        } else {
            set!(node.display = Display::None);
        }
    }
}

/// Places the X-ray ghost ring and dotted line when the handle is occluded behind
/// the seed plane or a neighbor card (§6.2).
#[allow(clippy::type_complexity)]
pub(crate) fn sync_overlay_xray(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    theme: Res<HudTheme>,
    layout: Res<TargetViewportOverlayLayout>,
    mut xray_q: ParamSet<(
        Query<(&mut Node, &mut BorderColor), With<TargetXrayRing>>,
        Query<(&TargetXrayDot, &mut Node, &mut BackgroundColor)>,
    )>,
    mut initialized: Local<bool>,
    mut was_active: Local<bool>,
) {
    let vp_w = layout.viewport_size.x as f64;
    let vp_h = layout.viewport_size.y as f64;
    let active =
        pause.discovering() && panel.is_target_viewport_live() && vp_w >= 16.0 && vp_h >= 16.0;
    if !active {
        let needs_clear = !*initialized || *was_active;
        *initialized = true;
        *was_active = false;
        if needs_clear {
            for (mut n, _) in &mut xray_q.p0() {
                set!(n.display = Display::None);
            }
            for (_, mut n, _) in &mut xray_q.p1() {
                set!(n.display = Display::None);
            }
        }
        return;
    }
    *initialized = true;
    *was_active = true;

    let cam = CameraSnapshot::build(panel.target.cam, vp_w, vp_h);
    let origin_p = cam.project([0.0, 0.0, 0.0]);
    let occluded = panel
        .target
        .live_row()
        .filter(|r| r.aimed)
        .is_some_and(|r| {
            let hp = cam.project(r.display_xyz);
            let hp_pt = Point2::new(hp.x, hp.y);
            hp.z > cam.d
                || layout
                    .neighbor_rects
                    .iter()
                    .any(|(_, nb_r, z)| *z < hp.z && nb_r.contains_point(hp_pt))
        });

    let xray_ring_col = ui_color(theme.search.highlight.with_alpha(0.75));
    let xray_line_col = ui_color(theme.search.domain.accent.with_alpha(0.45));
    for (mut node, mut border) in &mut xray_q.p0() {
        if let (true, Some(hc)) = (occluded, layout.handle_center) {
            let r = layout.handle_radius;
            set!(node.display = Display::Flex);
            set!(node.left = Val::Px((hc.x - r) as f32));
            set!(node.top = Val::Px((hc.y - r) as f32));
            set!(node.width = Val::Px((r * 2.0) as f32));
            set!(node.height = Val::Px((r * 2.0) as f32));
            border.set_if_neq(BorderColor::all(xray_ring_col));
        } else {
            set!(node.display = Display::None);
        }
    }
    for (dot, mut node, mut bg) in &mut xray_q.p1() {
        if let (true, Some(hc)) = (occluded, layout.handle_center) {
            let frac = (dot.0 as f64 + 1.0) / (OVERLAY_LINE_SEGMENTS as f64 + 1.0);
            let x = origin_p.x + (hc.x - origin_p.x) * frac;
            let y = origin_p.y + (hc.y - origin_p.y) * frac;
            set!(node.display = Display::Flex);
            set!(node.left = Val::Px((x - 1.5) as f32));
            set!(node.top = Val::Px((y - 1.5) as f32));
            set!(bg.0 = xray_line_col);
        } else {
            set!(node.display = Display::None);
        }
    }
}

/// Priority-shedding status readout for the Target viewport bottom-right chip (§5.5).
pub fn build_status_readout(
    target: &super::state::TargetUiState,
    theme: &spatial_theme::Theme,
    viewport_width: f32,
) -> (LampTone, bool, MenuInk, String) {
    build_status_readout_with_fonts(target, theme, None, viewport_width)
}

fn build_status_readout_with_fonts(
    target: &super::state::TargetUiState,
    theme: &spatial_theme::Theme,
    fonts: Option<&HudFonts>,
    viewport_width: f32,
) -> (LampTone, bool, MenuInk, String) {
    let kind = classify_target_readout(
        target.aimed_positive_count(),
        target.force,
        target.mean_neighbor_angle(),
        target.effective_angle_rad(),
        target.display_resultant(),
    );
    match kind {
        TargetReadoutKind::NotAimed => (
            LampTone::Hardware,
            false,
            MenuInk::SECONDARY,
            "Not aimed".to_owned(),
        ),
        TargetReadoutKind::ZeroForce => (
            LampTone::Hardware,
            false,
            MenuInk::SECONDARY,
            "No push: results match the seed".to_owned(),
        ),
        TargetReadoutKind::ZeroMean => (
            LampTone::Warning,
            true,
            MenuInk::Warning,
            "No neighbors to measure distance".to_owned(),
        ),
        TargetReadoutKind::DirectionsCancel => (
            LampTone::Warning,
            true,
            MenuInk::Warning,
            "Directions cancel out".to_owned(),
        ),
        TargetReadoutKind::DegenerateDirection => (
            LampTone::Warning,
            true,
            MenuInk::Warning,
            "Direction has no movement in this space".to_owned(),
        ),
        TargetReadoutKind::Ready => {
            let deg = target.effective_angle_rad() * 180.0 / PI;
            let mut parts: Vec<String> = vec![format!("{deg:.1}\u{00b0} from seed")];

            // Priority 2: provider direction warning (if any).
            if let Some(warn) = target
                .summary
                .as_ref()
                .and_then(|s| s.statuses.iter().find_map(|st| st.warning.as_deref()))
            {
                parts.push(warn.to_owned());
            }
            // Priority 3: effective force when differing from slider by > 0.05.
            let eff_f = target.effective_force();
            if (eff_f - target.force).abs() > 0.05 {
                parts.push(format!("effective {eff_f:.2}\u{00d7}"));
            }
            // Priority 4: resultant not drawable in these axes.
            if matches!(
                target.display_resultant(),
                DisplayCoord::Unavailable | DisplayCoord::Degenerate
            ) {
                parts.push("not drawn in these axes".to_owned());
            }
            // Priority 5: match floor (sheds first on compact!).
            if let Some(floor) = target.summary.as_ref().and_then(|s| s.match_floor) {
                parts.push(format!("match floor {}%", (floor * 100.0).round() as i64));
            }

            let max_text_px = (viewport_width - 16.0 - 34.0).max(60.0);
            while parts.len() > 1 {
                let joined = parts.join("  |  ");
                if measure_text_width_with_fonts(&joined, TextRole::Control, theme, fonts)
                    <= max_text_px
                {
                    break;
                }
                parts.pop();
            }
            let has_warn = target
                .summary
                .as_ref()
                .is_some_and(|s| s.statuses.iter().any(|st| st.warning.is_some()));
            let tone = if has_warn {
                LampTone::Warning
            } else {
                LampTone::Ok
            };
            let ink = if has_warn {
                MenuInk::Warning
            } else {
                MenuInk::PRIMARY
            };
            (tone, true, ink, parts.join("  |  "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery_panel::math::{v_mul, v_norm, CameraPose};

    #[test]
    fn hits_handle_covers_visible_split_tip_barbs_and_nose() {
        let cam = CameraSnapshot::build(CameraPose::default(), 640.0, 480.0);
        // Sideways-pointing live vector so the 3D split-tip barbs (0.78..1.13) span clearly in 2D.
        let dir = v_norm([1.0, 0.2, 0.0]);
        let hc = cam.project(dir);
        let tail = cam.project(v_mul(dir, 0.78));
        let nose = cam.project(v_mul(dir, 1.13));
        let barb_r = 0.115 * hc.s;

        let hc_pt = Point2::new(hc.x, hc.y);
        let tail_pt = Point2::new(tail.x, tail.y);
        let nose_pt = Point2::new(nose.x, nose.y);
        let layout = TargetViewportOverlayLayout {
            handle_center: Some(hc_pt),
            handle_head_segment: Some((tail_pt, nose_pt, barb_r)),
            handle_radius: cam.handle_screen_radius(hc),
            ..Default::default()
        };

        // Nose tip, nominal handle center, and swept barb wing must all register as handle hits.
        assert!(layout.hits_handle(&cam, hc_pt));
        assert!(layout.hits_handle(&cam, nose_pt));
        let barb_wing = Point2::new(tail.x, tail.y + barb_r * 0.9);
        assert!(
            layout.hits_handle(&cam, barb_wing),
            "clicking on a visible swept barb should register as a handle grab"
        );
        // Far point on the opposite side of the sphere must not hit the handle.
        let far = cam.project([-1.0, 0.0, 0.0]);
        assert!(!layout.hits_handle(&cam, Point2::new(far.x, far.y)));
    }
}
