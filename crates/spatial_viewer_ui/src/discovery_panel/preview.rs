//! In-modal Preview overlay (§8.7): covers the workspace body ONLY so the
//! header, undo strip, and action bar remain live. Left stage shows thumbnail
//! immediately and swaps to E6 original when decoded; right rail has a fixed
//! head (with 1-line compact score), scrolling middle (display score, pills,
//! facts, read-only Source field, Open page / Copy URL), and pinned bottom
//! (`Select to save` & `Open in default app`).

use bevy::prelude::*;
use spatial_api::ReviewItem;

use super::review::{handle_save_pressed, ReviewWorkspaceRoot};
use super::state::{
    DiscoveryUiAction, DiscoveryWorkspace, OriginalLoadStatus, Panel, PreviewTextureBank,
};
use crate::ellipsize::{ellipsize_for_fonts, EllipsisMode};
use crate::hover_tip::HoverTip;
use crate::hud_style::{
    ui_color, Chassis, EngravedLabel, HudFonts, HudIcon, HudKey, HudKeyLabel, HudTheme, LabelInk,
    LampTone, StatusLamp, TextRole,
};
use crate::input_bindings::{Action, ControlInput};
use crate::menu_style::{
    chevron, key_node, spawn_chip_with, spawn_key, spawn_menu_body, FocusRing, MenuInk, MenuText,
    WheelCaptureArea, SMALL_KEY_HEIGHT,
};
use crate::set;
use crate::{display_if, PauseMenuState, PauseScreen, Step};

const MAX_PREVIEW_PILLS: usize = 3;
const SOURCE_WELL_PAD_X: f32 = 10.0;

const fn rail_width(compact: bool) -> f32 {
    if compact {
        228.0
    } else {
        300.0
    }
}

const fn rail_padding(compact: bool) -> f32 {
    if compact {
        10.0
    } else {
        12.0
    }
}

/// The source address as the well shows it: whole when it fits, otherwise
/// cut at the end with a visible `…`. Hover and Copy URL keep the full one.
pub(crate) fn source_url_display(
    url: &str,
    max_px: f32,
    theme: &HudTheme,
    fonts: Option<&HudFonts>,
) -> String {
    ellipsize_for_fonts(
        url,
        max_px.max(0.0),
        TextRole::Mono,
        theme,
        fonts,
        EllipsisMode::End,
    )
    .0
}

// ---------------------------------------------------------------------------
// Markers
// ---------------------------------------------------------------------------

#[derive(Component)]
pub struct PreviewOverlayRoot;

#[derive(Component)]
pub struct PreviewPrevButton;

#[derive(Component)]
pub struct PreviewNextButton;

#[derive(Component)]
pub struct PreviewStageBox;

#[derive(Component)]
pub struct PreviewStageImage;

#[derive(Component)]
pub struct PreviewOriginalStatusText;

#[derive(Component)]
pub struct PreviewRail;

#[derive(Component)]
pub struct PreviewCounterLabel;

#[derive(Component)]
pub struct PreviewCompactScoreRow;

#[derive(Component)]
pub struct PreviewCompactMatchText;

#[derive(Component)]
pub struct PreviewCompactDeltaText;

#[derive(Component)]
pub struct PreviewCloseButton;

#[derive(Component)]
pub struct PreviewWideScoreRow;

#[derive(Component)]
pub struct PreviewWideMatchBig;

#[derive(Component)]
pub struct PreviewWideDeltaText;

#[derive(Component)]
pub struct PreviewPill(pub usize);

#[derive(Component)]
pub struct PreviewPillLamp(pub usize);

#[derive(Component)]
pub struct PreviewPillText(pub usize);

#[derive(Component)]
pub struct PreviewDriftNote;

#[derive(Component)]
pub struct PreviewFactDims;

#[derive(Component)]
pub struct PreviewFactMp;

#[derive(Component)]
pub struct PreviewFactFmt;

#[derive(Component)]
pub struct PreviewFactSize;

#[derive(Component)]
pub struct PreviewSourceWell;

#[derive(Component)]
pub struct PreviewSourceUrlText;

#[derive(Component)]
pub struct PreviewOpenPageButton;

#[derive(Component)]
pub struct PreviewCopyUrlButton;

#[derive(Component)]
pub struct PreviewPinnedKeys;

#[derive(Component)]
pub struct PreviewSelectButton;

#[derive(Component)]
pub struct PreviewSelectLabel;

#[derive(Component)]
pub struct PreviewSelectRing;

#[derive(Component)]
pub struct PreviewSelectCheck;

#[derive(Component)]
pub struct PreviewOpenAppButton;

// ---------------------------------------------------------------------------
// Spawn
// ---------------------------------------------------------------------------

pub(crate) fn spawn(body: &mut ChildSpawnerCommands) {
    body.spawn((
        Node {
            display: Display::None,
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            right: Val::Px(0.0),
            top: Val::Px(0.0),
            bottom: Val::Px(0.0),
            padding: UiRect::all(Val::Px(12.0)),
            column_gap: Val::Px(12.0),
            border: UiRect::all(Val::Px(1.0)),
            border_radius: BorderRadius::all(Val::Px(16.0)),
            overflow: Overflow::clip(),
            ..default()
        },
        BackgroundColor(Color::NONE),
        BorderColor::all(Color::NONE),
        ZIndex(6),
        Interaction::default(),
        bevy::ui::FocusPolicy::Block,
        WheelCaptureArea,
        PreviewOverlayRoot,
    ))
    .with_children(|lb| {
        // Left: image stage with Prev / Next chevrons.
        lb.spawn(Node {
            flex_grow: 1.0,
            min_width: Val::Px(0.0),
            height: Val::Percent(100.0),
            align_items: AlignItems::Center,
            column_gap: Val::Px(8.0),
            ..default()
        })
        .with_children(|stage| {
            stage
                .spawn((
                    Button,
                    Node {
                        width: Val::Px(32.0),
                        height: Val::Px(32.0),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        flex_shrink: 0.0,
                        ..default()
                    },
                    HudKey::raised(),
                    HoverTip::new("Previous (\u{2190})"),
                    PreviewPrevButton,
                ))
                .with_child((chevron(Step::Lower), HudKeyLabel));

            stage
                .spawn((
                    Node {
                        flex_grow: 1.0,
                        min_width: Val::Px(0.0),
                        height: Val::Percent(100.0),
                        flex_direction: FlexDirection::Column,
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        row_gap: Val::Px(6.0),
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    PreviewStageBox,
                ))
                .with_children(|imgbox| {
                    imgbox.spawn((
                        ImageNode::default(),
                        Node {
                            display: Display::None,
                            flex_shrink: 0.0,
                            ..default()
                        },
                        PreviewStageImage,
                    ));
                    imgbox.spawn((
                        Text::default(),
                        MenuText::body(MenuInk::MUTED),
                        Node {
                            display: Display::None,
                            flex_shrink: 0.0,
                            ..default()
                        },
                        PreviewOriginalStatusText,
                    ));
                });

            stage
                .spawn((
                    Button,
                    Node {
                        width: Val::Px(32.0),
                        height: Val::Px(32.0),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        flex_shrink: 0.0,
                        ..default()
                    },
                    HudKey::raised(),
                    HoverTip::new("Next (\u{2192})"),
                    PreviewNextButton,
                ))
                .with_child((chevron(Step::Higher), HudKeyLabel));
        });

        // Right rail (300 px regular / 228 px compact): fixed head, scrolling middle, pinned bottom.
        lb.spawn((
            Node {
                width: Val::Px(300.0),
                flex_shrink: 0.0,
                height: Val::Percent(100.0),
                min_height: Val::Px(0.0),
                padding: UiRect::all(Val::Px(12.0)),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(8.0),
                overflow: Overflow::clip(),
                ..default()
            },
            Chassis::tray(),
            PreviewRail,
        ))
        .with_children(|rail| {
            // 1. Fixed Head: `3 OF 128`, compact 1-line score (`92% +17.5`), close `×`.
            rail.spawn(Node {
                width: Val::Percent(100.0),
                align_items: AlignItems::Center,
                column_gap: Val::Px(8.0),
                flex_shrink: 0.0,
                ..default()
            })
            .with_children(|head| {
                head.spawn((
                    EngravedLabel::new("1 of 1").with_ink(LabelInk::Header),
                    Node {
                        flex_grow: 1.0,
                        ..default()
                    },
                    PreviewCounterLabel,
                ));
                // Compact 1-line score in head (§8.7).
                head.spawn((
                    Node {
                        display: Display::None,
                        align_items: AlignItems::Baseline,
                        column_gap: Val::Px(5.0),
                        flex_shrink: 0.0,
                        ..default()
                    },
                    PreviewCompactScoreRow,
                ))
                .with_children(|sc| {
                    sc.spawn((
                        Text::default(),
                        TextLayout::new_with_no_wrap(),
                        MenuText::new(TextRole::Mono, MenuInk::Readout),
                        PreviewCompactMatchText,
                    ));
                    sc.spawn((
                        Text::default(),
                        TextLayout::new_with_no_wrap(),
                        MenuText::new(TextRole::Mono, MenuInk::Ok),
                        PreviewCompactDeltaText,
                    ));
                });
                spawn_key(
                    head,
                    HudKey::flat(),
                    Node {
                        width: Val::Px(SMALL_KEY_HEIGHT),
                        height: Val::Px(SMALL_KEY_HEIGHT),
                        padding: UiRect::ZERO,
                        ..key_node()
                    },
                    (PreviewCloseButton, HoverTip::new("Close preview (Esc)")),
                    Text::new("\u{00d7}"),
                );
            });

            // 2. Scrolling Middle.
            rail.spawn(Node {
                flex_grow: 1.0,
                min_height: Val::Px(0.0),
                width: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                ..default()
            })
            .with_children(|mid_wrap| {
                spawn_menu_body(mid_wrap, PauseScreen::Discover, |mid| {
                    // Wide-width Display match score.
                    mid.spawn((
                        Node {
                            width: Val::Percent(100.0),
                            align_items: AlignItems::Baseline,
                            column_gap: Val::Px(5.0),
                            ..default()
                        },
                        PreviewWideScoreRow,
                    ))
                    .with_children(|sc| {
                        sc.spawn((
                            Text::default(),
                            TextLayout::new_with_no_wrap(),
                            MenuText::new(TextRole::Display, MenuInk::Readout),
                            PreviewWideMatchBig,
                        ));
                        sc.spawn((
                            Text::new("match"),
                            TextLayout::new_with_no_wrap(),
                            MenuText::body(MenuInk::SECONDARY),
                        ));
                        sc.spawn(Node {
                            flex_grow: 1.0,
                            ..default()
                        });
                        sc.spawn((
                            Text::default(),
                            TextLayout::new_with_no_wrap(),
                            MenuText::new(TextRole::Mono, MenuInk::Ok),
                            PreviewWideDeltaText,
                        ));
                        sc.spawn((
                            Text::new("vs seed"),
                            TextLayout::new_with_no_wrap(),
                            MenuText::body(MenuInk::SECONDARY),
                        ));
                    });

                    // Warning pills with full wording.
                    mid.spawn(Node {
                        width: Val::Percent(100.0),
                        flex_wrap: FlexWrap::Wrap,
                        column_gap: Val::Px(4.0),
                        row_gap: Val::Px(4.0),
                        ..default()
                    })
                    .with_children(|pills| {
                        for i in 0..MAX_PREVIEW_PILLS {
                            let e = spawn_chip_with(
                                pills,
                                Some(LampTone::Info),
                                "",
                                PreviewPill(i),
                                PreviewPillLamp(i),
                                PreviewPillText(i),
                            );
                            pills.commands().entity(e).insert(Node {
                                display: Display::None,
                                height: Val::Px(18.0),
                                padding: UiRect::horizontal(Val::Px(8.0)),
                                column_gap: Val::Px(5.0),
                                align_items: AlignItems::Center,
                                ..default()
                            });
                        }
                    });

                    // Plain drift note.
                    mid.spawn((
                        Text::new(
                            "Scores below the weakest of your catalog's closest matches. It may have wandered off the target.",
                        ),
                        MenuText::body(MenuInk::MUTED),
                        Node {
                            display: Display::None,
                            ..default()
                        },
                        PreviewDriftNote,
                    ));

                    // Facts table: Dimensions, Megapixels, Format, File size.
                    spawn_fact_row(mid, "Dimensions", PreviewFactDims);
                    spawn_fact_row(mid, "Megapixels", PreviewFactMp);
                    spawn_fact_row(mid, "Format", PreviewFactFmt);
                    spawn_fact_row(mid, "File size", PreviewFactSize);

                    // Source read-only well + Open page / Copy URL.
                    mid.spawn((
                        EngravedLabel::new("Source").with_ink(LabelInk::Muted),
                        Node {
                            margin: UiRect::top(Val::Px(6.0)),
                            ..default()
                        },
                    ));
                    mid.spawn((
                        Button,
                        Node {
                            width: Val::Percent(100.0),
                            height: Val::Px(30.0),
                            padding: UiRect::horizontal(Val::Px(SOURCE_WELL_PAD_X)),
                            align_items: AlignItems::Center,
                            overflow: Overflow::clip(),
                            ..default()
                        },
                        Chassis::well(),
                        FocusRing::default(),
                        HoverTip::default(),
                        PreviewSourceWell,
                    ))
                    .with_child((
                        Text::default(),
                        TextLayout::new_with_no_wrap(),
                        MenuText::new(TextRole::Mono, MenuInk::PRIMARY),
                        PreviewSourceUrlText,
                    ));

                    mid.spawn(Node {
                        width: Val::Percent(100.0),
                        column_gap: Val::Px(8.0),
                        ..default()
                    })
                    .with_children(|btns| {
                        spawn_key(
                            btns,
                            HudKey::raised(),
                            Node {
                                flex_grow: 1.0,
                                flex_basis: Val::Px(0.0),
                                height: Val::Px(SMALL_KEY_HEIGHT),
                                ..key_node()
                            },
                            PreviewOpenPageButton,
                            Text::new("Open page"),
                        );
                        spawn_key(
                            btns,
                            HudKey::raised(),
                            Node {
                                flex_grow: 1.0,
                                flex_basis: Val::Px(0.0),
                                height: Val::Px(SMALL_KEY_HEIGHT),
                                ..key_node()
                            },
                            PreviewCopyUrlButton,
                            Text::new("Copy URL"),
                        );
                    });
                });
            });

            // 3. Pinned Bottom: `Select to save` & `Open in default app` (ALWAYS visible, §8.7).
            rail.spawn((
                Node {
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(6.0),
                    flex_shrink: 0.0,
                    ..default()
                },
                PreviewPinnedKeys,
            ))
            .with_children(|pin| {
                pin.spawn((
                    Button,
                    Node {
                        width: Val::Percent(100.0),
                        ..key_node()
                    },
                    HudKey::raised(),
                    HoverTip::new("Toggle selection (Space)"),
                    PreviewSelectButton,
                ))
                .with_children(|btn| {
                    // Same ring as the grid tiles: selection never borrows
                    // the filled accent of the Save action.
                    btn.spawn((
                        Node {
                            width: Val::Px(16.0),
                            height: Val::Px(16.0),
                            border: UiRect::all(Val::Px(1.5)),
                            border_radius: BorderRadius::all(Val::Px(99.0)),
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            flex_shrink: 0.0,
                            ..default()
                        },
                        BackgroundColor(Color::NONE),
                        BorderColor::all(Color::NONE),
                        PreviewSelectRing,
                    ))
                    .with_child((
                        ImageNode::new(HudIcon::Check.handle()),
                        Node {
                            width: Val::Px(10.0),
                            height: Val::Px(10.0),
                            ..default()
                        },
                        PreviewSelectCheck,
                    ));
                    btn.spawn((
                        Text::new("Select to save"),
                        TextLayout::new_with_no_wrap(),
                        HudKeyLabel,
                        PreviewSelectLabel,
                    ));
                });

                pin.spawn((
                    Button,
                    Node {
                        width: Val::Percent(100.0),
                        ..key_node()
                    },
                    HudKey::raised(),
                    HoverTip::new("Open in default app (O)"),
                    PreviewOpenAppButton,
                ))
                .with_children(|btn| {
                    btn.spawn((
                        ImageNode::new(HudIcon::OpenExternal.handle()),
                        Node {
                            width: Val::Px(14.0),
                            height: Val::Px(14.0),
                            ..default()
                        },
                        HudKeyLabel,
                    ));
                    btn.spawn((
                        Text::new("Open in default app"),
                        TextLayout::new_with_no_wrap(),
                        HudKeyLabel,
                    ));
                });
            });
        });
    });
}

fn spawn_fact_row(parent: &mut ChildSpawnerCommands, label: &str, value_marker: impl Bundle) {
    parent
        .spawn(Node {
            width: Val::Percent(100.0),
            justify_content: JustifyContent::SpaceBetween,
            align_items: AlignItems::Baseline,
            column_gap: Val::Px(12.0),
            ..default()
        })
        .with_children(|row| {
            row.spawn((Text::new(label), MenuText::body(MenuInk::SECONDARY)));
            row.spawn((
                Text::default(),
                TextLayout::new_with_no_wrap(),
                MenuText::new(TextRole::Mono, MenuInk::PRIMARY),
                value_marker,
            ));
        });
}

// ---------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn handle_input(
    mut panel: ResMut<Panel>,
    pause: Res<PauseMenuState>,
    time: Option<Res<Time<Real>>>,
    controls: ControlInput,
    tex_bank: Res<PreviewTextureBank>,
    buttons: (
        Query<&Interaction, (Changed<Interaction>, With<PreviewPrevButton>)>,
        Query<&Interaction, (Changed<Interaction>, With<PreviewNextButton>)>,
        Query<&Interaction, (Changed<Interaction>, With<PreviewCloseButton>)>,
        Query<&Interaction, (Changed<Interaction>, With<PreviewSourceWell>)>,
        Query<&Interaction, (Changed<Interaction>, With<PreviewOpenPageButton>)>,
        Query<&Interaction, (Changed<Interaction>, With<PreviewCopyUrlButton>)>,
        Query<&Interaction, (Changed<Interaction>, With<PreviewSelectButton>)>,
        Query<&Interaction, (Changed<Interaction>, With<PreviewOpenAppButton>)>,
    ),
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Review {
        panel.review.preview_digest = None;
        panel.preview_source_focused = false;
        return;
    }
    let Some(digest) = panel.review.preview_digest.clone() else {
        return;
    };

    let sem = panel.semantic_active();
    let vis = panel.review.visible_indices(sem, panel.shared_filters());
    let Some(pos) = vis
        .iter()
        .position(|&i| panel.review.items[i].digest == digest)
    else {
        panel.review.preview_digest = None;
        return;
    };
    let item_url = panel.review.items[vis[pos]].source_url.clone();
    let orig_unavailable = matches!(
        tex_bank.original_status.get(&digest),
        Some(OriginalLoadStatus::Unavailable(_))
    );
    let now = time.as_deref().map_or(0.0, Time::elapsed_secs_f64);

    let (prev_b, next_b, close_b, src_well, page_b, copy_b, sel_b, open_b) = buttons;

    if close_b.iter().any(|i| *i == Interaction::Pressed) {
        panel.review.preview_digest = None;
        panel.preview_source_focused = false;
        return;
    }
    if src_well.iter().any(|i| *i == Interaction::Pressed) {
        panel.preview_source_focused = true;
    }
    if prev_b.iter().any(|i| *i == Interaction::Pressed) && pos > 0 {
        step_preview(&mut panel, &vis, pos - 1);
        return;
    }
    if next_b.iter().any(|i| *i == Interaction::Pressed) && pos + 1 < vis.len() {
        step_preview(&mut panel, &vis, pos + 1);
        return;
    }
    if sel_b.iter().any(|i| *i == Interaction::Pressed) {
        panel.review.toggle_select(&digest);
    }
    if open_b.iter().any(|i| *i == Interaction::Pressed) && !orig_unavailable {
        panel.push_action(DiscoveryUiAction::OpenInDefaultApp {
            digest: digest.clone(),
        });
    }
    if page_b.iter().any(|i| *i == Interaction::Pressed) && !item_url.is_empty() {
        panel.push_action(DiscoveryUiAction::OpenSourcePage {
            url: item_url.clone(),
        });
    }
    if copy_b.iter().any(|i| *i == Interaction::Pressed) && !item_url.is_empty() {
        panel.push_action(DiscoveryUiAction::CopySourceUrl {
            url: item_url.clone(),
        });
    }

    // Keyboard shortcuts in `DiscoveryPreview` context (§8.7, §12).
    if !controls.typing() {
        if controls.just_pressed(Action::DiscoverPreviewPrev) && pos > 0 {
            step_preview(&mut panel, &vis, pos - 1);
        } else if controls.just_pressed(Action::DiscoverPreviewNext) && pos + 1 < vis.len() {
            step_preview(&mut panel, &vis, pos + 1);
        } else if controls.just_pressed(Action::DiscoverPreviewToggleSelect) {
            panel.review.toggle_select(&digest);
        } else if controls.just_pressed(Action::DiscoverPreviewOpenExternal) && !orig_unavailable {
            panel.push_action(DiscoveryUiAction::OpenInDefaultApp {
                digest: digest.clone(),
            });
        } else if controls.just_pressed(Action::DiscoverPreviewSaveSelected)
            && !panel.review.committing
        {
            handle_save_pressed(&mut panel, now);
        }
    }
}

fn step_preview(panel: &mut Panel, vis: &[usize], next_pos: usize) {
    let next_digest = panel.review.items[vis[next_pos]].digest.clone();
    super::review::open_preview(panel, next_digest);
}

// ---------------------------------------------------------------------------
// Sync / Display
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn sync_stage(
    mut panel: ResMut<Panel>,
    pause: Res<PauseMenuState>,
    theme: Res<HudTheme>,
    tex_bank: Res<PreviewTextureBank>,
    images: Option<Res<Assets<Image>>>,
    stage_box_q: Query<&ComputedNode, With<PreviewStageBox>>,
    mut covered_q: Query<&mut Visibility, With<ReviewWorkspaceRoot>>,
    mut stage_q: ParamSet<(
        Query<(&mut Node, &mut BackgroundColor, &mut BorderColor), With<PreviewOverlayRoot>>,
        Query<&mut HudKey, With<PreviewPrevButton>>,
        Query<&mut HudKey, With<PreviewNextButton>>,
        Query<(&mut ImageNode, &mut Node), With<PreviewStageImage>>,
        Query<(&mut Node, &mut Text), With<PreviewOriginalStatusText>>,
        Query<&mut Node, With<PreviewRail>>,
        Query<&mut EngravedLabel, With<PreviewCounterLabel>>,
    )>,
    mut initialized: Local<bool>,
    mut was_open: Local<bool>,
    mut fallback_requested_for_open: Local<Option<String>>,
) {
    let open_digest = if pause.discovering() && panel.workspace == DiscoveryWorkspace::Review {
        panel.review.preview_digest.as_deref()
    } else {
        None
    };
    if open_digest != fallback_requested_for_open.as_deref() {
        *fallback_requested_for_open = None;
    }
    if open_digest.is_none() && *initialized && !*was_open {
        return;
    }

    // Opaque: the covered toolbar and grid stay laid out underneath but must
    // not show through, so the only controls in view are live ones.
    let scrim_col = ui_color(theme.void.background.bottom.with_alpha(1.0));
    let edge_col = ui_color(theme.border.subtle);
    let sem = panel.semantic_active();
    let vis = if open_digest.is_some() {
        panel.review.visible_indices(sem, panel.shared_filters())
    } else {
        Vec::new()
    };
    let found = open_digest.and_then(|d| {
        vis.iter()
            .position(|&i| panel.review.items[i].digest == d)
            .map(|pos| (pos, panel.review.items[vis[pos]].clone()))
    });

    *initialized = true;
    *was_open = found.is_some();

    // The covered workspace keeps its layout (the grid must not move) but
    // draws nothing, so no covered text or tile peeks past the overlay.
    let covered = if found.is_some() {
        Visibility::Hidden
    } else {
        Visibility::Inherited
    };
    for mut vis in &mut covered_q {
        vis.set_if_neq(covered);
    }
    for (mut node, mut bg, mut edge) in &mut stage_q.p0() {
        set!(node.display = display_if(found.is_some()));
        bg.set_if_neq(BackgroundColor(scrim_col));
        edge.set_if_neq(BorderColor::all(edge_col));
    }
    let Some((pos, item)) = found else {
        for (mut img, mut node) in &mut stage_q.p3() {
            if img.image != Handle::default() {
                img.image = Handle::default();
            }
            set!(node.display = Display::None);
        }
        return;
    };

    let compact = panel.compact;
    for mut k in &mut stage_q.p1() {
        set!(k.disabled = pos == 0);
    }
    for mut k in &mut stage_q.p2() {
        set!(k.disabled = pos + 1 >= vis.len());
    }

    let orig_status = tex_bank.original_status.get(&item.digest);
    let orig_note = match orig_status {
        Some(OriginalLoadStatus::TooLarge(msg))
        | Some(OriginalLoadStatus::BudgetFull(msg))
        | Some(OriginalLoadStatus::Unavailable(msg))
        | Some(OriginalLoadStatus::Failed(msg)) => Some(msg.as_str()),
        _ => None,
    };
    if orig_note.is_some()
        && !tex_bank.has_at_least(&item.digest, spatial_api::MAX_THUMBNAIL_SIDE)
        && !tex_bank
            .failed_thumbnails
            .contains(&(item.digest.clone(), spatial_api::MAX_THUMBNAIL_SIDE))
        && fallback_requested_for_open.as_deref() != Some(item.digest.as_str())
    {
        *fallback_requested_for_open = Some(item.digest.clone());
        panel.push_action(DiscoveryUiAction::RequestThumbnails {
            requests: vec![(item.digest.clone(), spatial_api::MAX_THUMBNAIL_SIDE)],
        });
    }

    let box_size = stage_box_q
        .single()
        .ok()
        .map(|c| c.size() * c.inverse_scale_factor())
        .filter(|s| s.x > 1.0 && s.y > 1.0)
        .unwrap_or(Vec2::new(640.0, 480.0));
    let avail_w = box_size.x.floor().max(1.0);
    let avail_h = (box_size.y - if orig_note.is_some() { 30.0 } else { 0.0 })
        .floor()
        .max(1.0);

    let best_tex = tex_bank
        .best_available_for(&item.digest)
        .map(|(handle, _)| handle);
    if let Some(handle) = best_tex {
        let aspect = super::image_aspect(
            &handle,
            Some(&tex_bank),
            images.as_deref(),
            item.width,
            item.height,
        );
        let (fit_w, fit_h) = super::math::contain_fit(avail_w, avail_h, aspect);
        for (mut img, mut node) in &mut stage_q.p3() {
            if img.image != handle {
                img.image = handle.clone();
            }
            set!(node.display = Display::Flex);
            set!(node.width = Val::Px(fit_w));
            set!(node.height = Val::Px(fit_h));
            set!(node.max_width = Val::Auto);
            set!(node.max_height = Val::Auto);
            set!(node.flex_shrink = 0.0);
        }
    } else {
        for (mut img, mut node) in &mut stage_q.p3() {
            if img.image != Handle::default() {
                img.image = Handle::default();
            }
            set!(node.display = Display::None);
        }
    }

    for (mut n, mut t) in &mut stage_q.p4() {
        set!(n.display = display_if(orig_note.is_some()));
        if let Some(msg) = orig_note {
            if t.0 != msg {
                t.0 = msg.to_owned();
            }
        }
    }

    for mut n in &mut stage_q.p5() {
        set!(n.width = Val::Px(rail_width(compact)));
        set!(n.padding = UiRect::all(Val::Px(rail_padding(compact))));
        set!(n.row_gap = Val::Px(if compact { 6.0 } else { 8.0 }));
    }

    let counter = format!("{} of {}", pos + 1, vis.len());
    for mut lbl in &mut stage_q.p6() {
        if lbl.text != counter {
            lbl.text = counter.clone();
        }
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_score(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    mut score_q: ParamSet<(
        Query<&mut Node, With<PreviewCompactScoreRow>>,
        Query<&mut Text, With<PreviewCompactMatchText>>,
        Query<(&mut Text, &mut MenuText), With<PreviewCompactDeltaText>>,
        Query<&mut Node, With<PreviewWideScoreRow>>,
        Query<&mut Text, With<PreviewWideMatchBig>>,
        Query<(&mut Text, &mut MenuText), With<PreviewWideDeltaText>>,
    )>,
) {
    let open_digest = if pause.discovering() && panel.workspace == DiscoveryWorkspace::Review {
        panel.review.preview_digest.as_deref()
    } else {
        None
    };
    let sem = panel.semantic_active();
    let vis = panel.review.visible_indices(sem, panel.shared_filters());
    let Some(item) = open_digest.and_then(|d| {
        vis.iter()
            .find_map(|&i| (panel.review.items[i].digest == d).then_some(&panel.review.items[i]))
    }) else {
        return;
    };
    let compact = panel.compact;
    let score = if sem { item.score.as_ref() } else { None };
    for mut n in &mut score_q.p0() {
        set!(n.display = display_if(compact && score.is_some()));
    }
    for mut n in &mut score_q.p3() {
        set!(n.display = display_if(!compact && score.is_some()));
    }
    if let Some(sc) = score {
        let (compact_m, compact_d) = super::math::format_match_score(sc.match_score, sc.delta);
        let wide_m = compact_m.clone();
        let wide_d = compact_d.clone();
        let d_ink = if sc.delta >= 0.0 {
            MenuInk::Ok
        } else {
            MenuInk::MUTED
        };
        for mut t in &mut score_q.p1() {
            if t.0 != compact_m {
                t.0 = compact_m.clone();
            }
        }
        for (mut t, mut st) in &mut score_q.p2() {
            if t.0 != compact_d {
                t.0 = compact_d.clone();
            }
            set!(st.ink = Some(d_ink));
        }
        for mut t in &mut score_q.p4() {
            if t.0 != wide_m {
                t.0 = wide_m.clone();
            }
        }
        for (mut t, mut st) in &mut score_q.p5() {
            if t.0 != wide_d {
                t.0 = wide_d.clone();
            }
            set!(st.ink = Some(d_ink));
        }
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_details_facts(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    mut pills_facts_q: ParamSet<(
        Query<(&PreviewPill, &mut Node)>,
        Query<(&PreviewPillLamp, &mut StatusLamp)>,
        Query<(&PreviewPillText, &mut Text)>,
        Query<&mut Node, With<PreviewDriftNote>>,
        Query<&mut Text, With<PreviewFactDims>>,
        Query<&mut Text, With<PreviewFactMp>>,
        Query<&mut Text, With<PreviewFactFmt>>,
        Query<&mut Text, With<PreviewFactSize>>,
    )>,
) {
    let open_digest = if pause.discovering() && panel.workspace == DiscoveryWorkspace::Review {
        panel.review.preview_digest.as_deref()
    } else {
        None
    };
    let sem = panel.semantic_active();
    let vis = panel.review.visible_indices(sem, panel.shared_filters());
    let Some(item) = open_digest.and_then(|d| {
        vis.iter()
            .find(|&&i| panel.review.items[i].digest == d)
            .map(|&i| &panel.review.items[i])
    }) else {
        return;
    };

    let (pills, is_drift) = build_preview_pills(item, sem, panel.review.scope.as_ref());
    for (p, mut n) in &mut pills_facts_q.p0() {
        set!(n.display = display_if(p.0 < pills.len()));
    }
    for (p, mut lamp) in &mut pills_facts_q.p1() {
        if let Some((tone, _)) = pills.get(p.0) {
            set!(lamp.tone = *tone);
            set!(lamp.lit = true);
        }
    }
    for (p, mut t) in &mut pills_facts_q.p2() {
        if let Some((_, label)) = pills.get(p.0) {
            if t.0 != *label {
                t.0 = label.clone();
            }
        }
    }
    for mut n in &mut pills_facts_q.p3() {
        set!(n.display = display_if(is_drift));
    }

    let dims = format!("{} \u{00d7} {}", item.width, item.height);
    let mp = format!("{:.1} MP", (item.width as f64 * item.height as f64) / 1e6);
    let fmt = item.format.to_ascii_uppercase();
    let size = format!("{:.2} MiB", item.bytes as f64 / 1_048_576.0);
    for mut t in &mut pills_facts_q.p4() {
        if t.0 != dims {
            t.0 = dims.clone();
        }
    }
    for mut t in &mut pills_facts_q.p5() {
        if t.0 != mp {
            t.0 = mp.clone();
        }
    }
    for mut t in &mut pills_facts_q.p6() {
        if t.0 != fmt {
            t.0 = fmt.clone();
        }
    }
    for mut t in &mut pills_facts_q.p7() {
        if t.0 != size {
            t.0 = size.clone();
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn sync_details_actions(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    tex_bank: Res<PreviewTextureBank>,
    theme: Res<HudTheme>,
    fonts: Option<Res<HudFonts>>,
    well_size_q: Query<&ComputedNode, With<PreviewSourceWell>>,
    mut ring_q: Query<(&mut BackgroundColor, &mut BorderColor), With<PreviewSelectRing>>,
    mut check_q: Query<&mut ImageNode, With<PreviewSelectCheck>>,
    mut actions_q: ParamSet<(
        Query<(&mut FocusRing, &mut HoverTip), With<PreviewSourceWell>>,
        Query<&mut Text, With<PreviewSourceUrlText>>,
        Query<&mut HudKey, With<PreviewOpenPageButton>>,
        Query<&mut HudKey, With<PreviewCopyUrlButton>>,
        Query<&mut Node, With<PreviewSelectButton>>,
        Query<&mut Text, With<PreviewSelectLabel>>,
        Query<(&mut Node, &mut HudKey, &mut HoverTip), With<PreviewOpenAppButton>>,
    )>,
) {
    let open_digest = if pause.discovering() && panel.workspace == DiscoveryWorkspace::Review {
        panel.review.preview_digest.as_deref()
    } else {
        None
    };
    let sem = panel.semantic_active();
    let vis = panel.review.visible_indices(sem, panel.shared_filters());
    let Some(item) = open_digest.and_then(|d| {
        vis.iter()
            .find_map(|&i| (panel.review.items[i].digest == d).then_some(&panel.review.items[i]))
    }) else {
        return;
    };

    for (mut ring, mut tip) in &mut actions_q.p0() {
        set!(ring.active = panel.preview_source_focused);
        if tip.0 != item.source_url {
            tip.0 = item.source_url.clone();
        }
    }
    let well_text_w = well_size_q
        .single()
        .ok()
        .map(|c| c.size().x * c.inverse_scale_factor())
        .filter(|w| *w > 1.0)
        .unwrap_or_else(|| rail_width(panel.compact) - 2.0 * rail_padding(panel.compact))
        - 2.0 * SOURCE_WELL_PAD_X;
    let shown_url = source_url_display(&item.source_url, well_text_w, &theme, fonts.as_deref());
    for mut t in &mut actions_q.p1() {
        if t.0 != shown_url {
            t.0 = shown_url.clone();
        }
    }
    let has_url = !item.source_url.is_empty();
    for mut k in &mut actions_q.p2() {
        set!(k.disabled = !has_url);
    }
    for mut k in &mut actions_q.p3() {
        set!(k.disabled = !has_url);
    }

    let compact = panel.compact;
    let selected = panel.review.selected.contains(&item.digest);
    let pin_h = if compact { 26.0 } else { 30.0 };
    for mut n in &mut actions_q.p4() {
        set!(n.height = Val::Px(pin_h));
    }
    let (ring_bg, ring_edge) = if selected {
        let gold = ui_color(theme.search.highlight);
        (gold, gold)
    } else {
        (Color::NONE, ui_color(theme.ink.primary.with_alpha(0.55)))
    };
    for (mut bg, mut edge) in &mut ring_q {
        set!(bg.0 = ring_bg);
        edge.set_if_neq(BorderColor::all(ring_edge));
    }
    let check_ink = if selected {
        ui_color(theme.ink.inverse)
    } else {
        Color::NONE
    };
    for mut img in &mut check_q {
        set!(img.color = check_ink);
    }
    let sel_lbl = if selected {
        "Selected to save"
    } else {
        "Select to save"
    };
    for mut t in &mut actions_q.p5() {
        if t.0 != sel_lbl {
            t.0 = sel_lbl.to_owned();
        }
    }
    let unavail_reason = match tex_bank.original_status.get(&item.digest) {
        Some(OriginalLoadStatus::Unavailable(msg)) => Some(msg.as_str()),
        _ => None,
    };
    for (mut n, mut k, mut tip) in &mut actions_q.p6() {
        set!(n.height = Val::Px(pin_h));
        set!(k.disabled = unavail_reason.is_some());
        set!(
            tip.0 = unavail_reason
                .unwrap_or("Open in default app (O)")
                .to_owned()
        );
    }
}

fn build_preview_pills(
    item: &ReviewItem,
    sem: bool,
    scope: Option<&spatial_api::TargetRunRef>,
) -> (Vec<(LampTone, String)>, bool) {
    let mut out = Vec::new();
    let mut drift = false;
    if sem {
        if let Some(sc) = &item.score {
            if let Some(cur) = scope {
                if sc.target.target_id != cur.target_id {
                    out.push((LampTone::Info, "Other target".to_owned()));
                } else if sc.target.revision != cur.revision {
                    out.push((LampTone::Info, "Earlier target".to_owned()));
                }
            }
            if sc.match_floor.is_some_and(|fl| sc.match_score < fl)
                || sc.target_drift > std::f64::consts::FRAC_PI_2
            {
                drift = true;
                out.push((LampTone::Warning, "Target drift".to_owned()));
            }
            if let Some(cos) = sc.near_duplicate_cosine {
                out.push((
                    LampTone::Info,
                    format!("Near duplicate \u{00b7} cosine {cos:.3}"),
                ));
            }
        }
    }
    if item.perceptual_duplicate {
        out.push((LampTone::Info, "Near duplicate \u{00b7} dHash".to_owned()));
    }
    out.truncate(MAX_PREVIEW_PILLS);
    (out, drift)
}
