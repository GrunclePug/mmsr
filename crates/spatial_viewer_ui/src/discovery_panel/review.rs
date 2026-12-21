//! Review workspace: toolbar, pooled row-virtualized `TileGrid`, selection
//! model (default-reject, click, Shift+click, double-click, keyboard focus,
//! right-click `ContextMenuPlugin<DiscoverTileCommand>`), floating `N new · Show`
//! chip, and progressive-shedding action bar with destination picker, unclipped
//! counts, armed Discard all, and E4 batch-commit / fallback confirmation.

use bevy::prelude::*;
use bevy::ui::{RelativeCursorPosition, UiGlobalTransform};
use bevy::window::PrimaryWindow;
use spatial_api::{ControlOption, ReviewItem, ReviewOrder, DEFAULT_COMMIT_GRACE_MS};

use super::math::{
    format_tile_dims, format_tile_match, review_summary, thumbnail_bucket, ReviewSummary,
};
use super::state::{
    destination_leaf, DiscoverInWorld, DiscoverTileCommand, DiscoverUiPointer,
    DiscoverWorldCommand, DiscoveryUiAction, DiscoveryWorkspace, Panel, PreviewTextureBank,
    ReviewTileSize,
};
use crate::choice_control::{
    choice_form, logical_rect, ChoiceForm, ComboChoices, ComboOwner, DiscoverComboState,
    MenuCombobox,
};
use crate::context_menu::{ContextMenu, ContextMenuItem, ContextMenuModel, ContextMenuSection};
use crate::ellipsize::{ellipsize_for_fonts, measure_text_width_with_fonts, EllipsisMode};
use crate::hover_tip::HoverTip;
use crate::hud_style::{
    floating_drop_shadow, ui_color, Chassis, EngravedLabel, HudAccent, HudFonts, HudIcon, HudKey,
    HudKeyLabel, HudSegmented, HudTheme, HudToggle, LabelInk, LampAnimation, LampTone, StatusLamp,
    TextRole,
};
use crate::input_bindings::{Action, ControlInput, UiPointerInput};
use crate::menu_style::{
    key_node, slider_drag_fraction, spawn_chip_with, spawn_inline_slider_track, spawn_key,
    spawn_menu_body, spawn_segmented, spawn_segmented_with, ActiveMenuSlider, FocusRing, MenuInk,
    MenuScrollBody, MenuSlider, MenuText, SMALL_KEY_HEIGHT, TOGGLE_SIZE,
};
use crate::tile_grid::{pool_item_for_slot, TileGrid, TileVirtualWindow};
use crate::{display_if, PauseMenuState, PauseScreen, ViewerUiButton};

const TILE_GAP_PX: f32 = 8.0;
const GRID_PAD_PX: f32 = 10.0;
const TOOLBAR_GROUP_GAP_PX: f32 = 8.0;
const TILE_SIZE_SLIDER_WIDTH: f32 = 136.0;
const DISCARD_ARM_SECS: f64 = 3.5;
const FALLBACK_CONFIRM_SECS: f64 = 4.0;
const MAX_PILLS_PER_TILE: usize = 3;
/// Maximum interval between two clicks on the same Review tile to count as a
/// double-click and pop the item out in front of the camera.
const REVIEW_DOUBLE_CLICK_SECONDS: f64 = 0.5;

// ---------------------------------------------------------------------------
// Markers
// ---------------------------------------------------------------------------

#[derive(Component)]
pub struct ReviewWorkspaceRoot;

#[derive(Component)]
pub struct ReviewWaitingCount;

#[derive(Component)]
pub struct ReviewToolbarHint;

#[derive(Component)]
pub struct ReviewSortLabel;

#[derive(Component)]
pub struct ReviewSortTrack;

#[derive(Component)]
pub struct ReviewSortSegment(pub usize);

#[derive(Component)]
pub struct ReviewHideDupToggle;

#[derive(Component)]
pub struct ReviewSizeLabel;

#[derive(Component)]
pub struct ReviewSizeTrack;

#[derive(Component)]
pub struct ReviewSizeSlider;

#[derive(Component)]
pub struct ReviewSizeFill;

#[derive(Component)]
pub struct ReviewGridViewport;

#[derive(Component)]
pub struct ReviewGridTopSpacer;

#[derive(Component)]
pub struct ReviewGridBottomSpacer;

#[derive(Component)]
pub struct ReviewGridRowsHost;

#[derive(Component)]
pub struct ReviewEmptyView;

#[derive(Component)]
pub struct ReviewEmptyHeading;

#[derive(Component)]
pub struct ReviewEmptyTitle;

#[derive(Component)]
pub struct ReviewEmptyBody;

#[derive(Component)]
pub struct ReviewEmptyActionButton;

#[derive(Component)]
pub struct ReviewEmptyActionLabel;

#[derive(Component)]
pub struct ReviewNewArrivalsChip;

#[derive(Component)]
pub struct ReviewNewArrivalsText;

#[derive(Component)]
pub struct ReviewPoolRow(pub usize);

#[derive(Component)]
pub struct ReviewTileSlot {
    pub row: usize,
    pub col: usize,
    pub digest: String,
    pub bucket: u32,
}

#[derive(Component)]
pub struct ReviewTileThumbBox(pub usize, pub usize);

#[derive(Component)]
pub struct ReviewTileThumbImage(pub usize, pub usize);

#[derive(Component)]
pub struct ReviewTileSelectRing(pub usize, pub usize);

#[derive(Component)]
pub struct ReviewTileSelectCheck(pub usize, pub usize);

#[derive(Component)]
pub struct ReviewTileActionsRow(pub usize, pub usize);

#[derive(Component)]
pub struct ReviewTilePreviewButton(pub usize, pub usize);

#[derive(Component)]
pub struct ReviewTilePreviewIcon(pub usize, pub usize);

#[derive(Component)]
pub struct ReviewTileOpenButton(pub usize, pub usize);

#[derive(Component)]
pub struct ReviewTilePill(pub usize, pub usize, pub usize);

#[derive(Component)]
pub struct ReviewTilePillLamp(pub usize, pub usize, pub usize);

#[derive(Component)]
pub struct ReviewTilePillText(pub usize, pub usize, pub usize);

#[derive(Component)]
pub struct ReviewTileCaption(pub usize, pub usize);

#[derive(Component)]
pub struct ReviewTileDimsText(pub usize, pub usize);

#[derive(Component)]
pub struct ReviewTileLine2Row(pub usize, pub usize);

#[derive(Component)]
pub struct ReviewTileMatchText(pub usize, pub usize);

#[derive(Component)]
pub struct ReviewTileDeltaText(pub usize, pub usize);

// Footer markers
#[derive(Component)]
pub struct ReviewFooterSet;

#[derive(Component)]
pub struct ReviewFooterSaveToLabel;

#[derive(Component)]
pub struct ReviewDestComboButton;

#[derive(Component)]
pub struct ReviewDestComboLabel;

#[derive(Component)]
pub struct ReviewDestTwoTrack;

#[derive(Component)]
pub struct ReviewDestTwoSegment(pub usize);

#[derive(Component)]
pub struct ReviewDestTwoLabel(pub usize);

#[derive(Component)]
pub struct ReviewDestSingleRow;

#[derive(Component)]
pub struct ReviewDestSingleLabel;

#[derive(Component)]
pub struct ReviewDestEmptyWell;

#[derive(Component)]
pub struct ReviewFooterSummaryRow;

#[derive(Component)]
pub struct ReviewFooterSelectedText;

#[derive(Component)]
pub struct ReviewFooterDiscardText;

#[derive(Component)]
pub struct ReviewFooterHintText;

#[derive(Component)]
pub struct ReviewFooterSelKeysGroup;

#[derive(Component)]
pub struct ReviewFooterSelectAllButton;

#[derive(Component)]
pub struct ReviewFooterClearButton;

#[derive(Component)]
pub struct ReviewFooterDiscardAllButton;

#[derive(Component)]
pub struct ReviewFooterDiscardAllLabel;

#[derive(Component)]
pub struct ReviewFooterPrimaryButton;

#[derive(Component)]
pub struct ReviewFooterPrimaryLabel;

#[derive(Resource)]
pub(crate) struct ReviewGridPoolMeta {
    pub pool_rows: usize,
    pub columns: usize,
    pub cell_width: f32,
    pub show_empty: bool,
    pub show_skeletons: bool,
    pub skeleton_count: usize,
    pub vwin: TileVirtualWindow,
}

impl Default for ReviewGridPoolMeta {
    fn default() -> Self {
        Self {
            pool_rows: 0,
            columns: 0,
            cell_width: 0.0,
            show_empty: false,
            show_skeletons: false,
            skeleton_count: 0,
            vwin: TileVirtualWindow {
                row_range: 0..0,
                item_range: 0..0,
                top_spacer_px: 0.0,
                bottom_spacer_px: 0.0,
            },
        }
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
            flex_direction: FlexDirection::Column,
            row_gap: Val::Px(8.0),
            ..default()
        },
        ReviewWorkspaceRoot,
    ))
    .with_children(|ws| {
        // Toolbar (26 px, §8.1).
        ws.spawn(Node {
            width: Val::Percent(100.0),
            min_height: Val::Px(26.0),
            flex_wrap: FlexWrap::Wrap,
            row_gap: Val::Px(6.0),
            align_items: AlignItems::Center,
            column_gap: Val::Px(10.0),
            flex_shrink: 0.0,
            ..default()
        })
        .with_children(|bar| {
            bar.spawn((
                EngravedLabel::new("0 waiting").with_ink(LabelInk::Header),
                ReviewWaitingCount,
            ));
            bar.spawn((
                Text::default(),
                TextLayout::new_with_no_wrap(),
                MenuText::body(MenuInk::MUTED),
                Node {
                    flex_basis: Val::Px(0.0),
                    flex_grow: 1.0,
                    min_width: Val::Px(0.0),
                    overflow: Overflow::clip(),
                    ..default()
                },
                ReviewToolbarHint,
            ));

            // Sort (targeted only).
            // Each label sits closer to its own control than to the previous group.
            bar.spawn((
                Text::new("Sort"),
                MenuText::new(TextRole::Control, MenuInk::SECONDARY),
                Node {
                    flex_shrink: 0.0,
                    margin: UiRect::left(Val::Px(TOOLBAR_GROUP_GAP_PX)),
                    ..default()
                },
                ReviewSortLabel,
            ));
            let sort_track = spawn_segmented(
                bar,
                &["Best match", "Newest"],
                HudAccent::Hardware,
                ReviewSortSegment,
            );
            bar.commands().entity(sort_track).insert(ReviewSortTrack);

            // Hide near duplicates toggle.
            bar.spawn(Node {
                align_items: AlignItems::Center,
                column_gap: Val::Px(8.0),
                flex_shrink: 0.0,
                margin: UiRect::left(Val::Px(TOOLBAR_GROUP_GAP_PX)),
                ..default()
            })
            .with_children(|dup| {
                dup.spawn((
                    Text::new("Hide near duplicates"),
                    MenuText::new(TextRole::Control, MenuInk::SECONDARY),
                ));
                dup.spawn((
                    Button,
                    Node {
                        width: Val::Px(TOGGLE_SIZE.x),
                        height: Val::Px(TOGGLE_SIZE.y),
                        flex_shrink: 0.0,
                        ..default()
                    },
                    HudToggle {
                        on: false,
                        accent: HudAccent::Search,
                        disabled: false,
                    },
                    FocusRing::default(),
                    ReviewHideDupToggle,
                ));
            });

            // Continuous tile size slider inline with Sort and Hide near duplicates
            // (hidden in compact) so the label never collides with the needle thumb.
            bar.spawn((
                Node {
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(8.0),
                    flex_shrink: 0.0,
                    margin: UiRect::left(Val::Px(TOOLBAR_GROUP_GAP_PX)),
                    ..default()
                },
                ReviewSizeTrack,
                HoverTip::new("Resize tiles in the Review grid"),
            ))
            .with_children(|size| {
                size.spawn((
                    Text::new("Tile size"),
                    TextLayout::new_with_no_wrap(),
                    MenuText::new(TextRole::Control, MenuInk::SECONDARY),
                    ReviewSizeLabel,
                ));
                size.spawn(Node {
                    width: Val::Px(TILE_SIZE_SLIDER_WIDTH),
                    flex_direction: FlexDirection::Column,
                    flex_shrink: 0.0,
                    ..default()
                })
                .with_children(|track| {
                    spawn_inline_slider_track(track, ReviewSizeSlider, ReviewSizeFill);
                });
            });
        });

        // Grid well (`Chassis::tray()`) with virtualized `TileGrid` + floating `N new · Show` chip.
        ws.spawn((
            Node {
                flex_grow: 1.0,
                min_height: Val::Px(0.0),
                width: Val::Percent(100.0),
                padding: UiRect::all(Val::Px(GRID_PAD_PX)),
                position_type: PositionType::Relative,
                overflow: Overflow::clip(),
                ..default()
            },
            Chassis::tray(),
            TileGrid::new(ReviewTileSize::MEDIUM.min_width(), TILE_GAP_PX),
            ReviewGridViewport,
        ))
        .with_children(|wrap| {
            spawn_menu_body(wrap, PauseScreen::Discover, |scroll| {
                scroll.spawn((
                    Node {
                        width: Val::Percent(100.0),
                        height: Val::Px(0.0),
                        flex_shrink: 0.0,
                        ..default()
                    },
                    ReviewGridTopSpacer,
                ));
                scroll.spawn((
                    Node {
                        width: Val::Percent(100.0),
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(TILE_GAP_PX),
                        flex_shrink: 0.0,
                        ..default()
                    },
                    ReviewGridRowsHost,
                ));
                scroll.spawn((
                    Node {
                        width: Val::Percent(100.0),
                        height: Val::Px(0.0),
                        flex_shrink: 0.0,
                        ..default()
                    },
                    ReviewGridBottomSpacer,
                ));

                // Empty / Filtered / Index-error state.
                scroll
                    .spawn((
                        Node {
                            display: Display::None,
                            width: Val::Percent(100.0),
                            padding: UiRect::vertical(Val::Px(48.0)),
                            flex_direction: FlexDirection::Column,
                            align_items: AlignItems::Center,
                            row_gap: Val::Px(10.0),
                            ..default()
                        },
                        ReviewEmptyView,
                    ))
                    .with_children(|empty| {
                        empty.spawn((
                            EngravedLabel::new("Nothing waiting for review")
                                .with_ink(LabelInk::Header),
                            ReviewEmptyHeading,
                        ));
                        empty.spawn((
                            Text::new("No images yet"),
                            MenuText::new(TextRole::Title, MenuInk::PRIMARY),
                            ReviewEmptyTitle,
                        ));
                        empty.spawn((
                            Text::new(
                                "Run a search and the images it finds land here, ready to pick from.",
                            ),
                            TextLayout::new_with_justify(Justify::Center),
                            MenuText::body(MenuInk::SECONDARY),
                            ReviewEmptyBody,
                        ));
                        spawn_key(
                            empty,
                            HudKey::raised(),
                            key_node(),
                            ReviewEmptyActionButton,
                            (Text::new("Go to Pools & Search"), ReviewEmptyActionLabel),
                        );
                    });
            });

            // Floating `N new · Show` chip at top-center of grid well (§8.6).
            let chip = spawn_chip_with(
                wrap,
                Some(LampTone::Live),
                "",
                (
                    Button,
                    ReviewNewArrivalsChip,
                    LampAnimation::LivePulse,
                ),
                LampAnimation::LivePulse,
                ReviewNewArrivalsText,
            );
            wrap.commands().entity(chip).insert(Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                top: Val::Px(10.0),
                align_self: AlignSelf::Center,
                left: Val::Percent(44.0),
                height: Val::Px(24.0),
                padding: UiRect::horizontal(Val::Px(10.0)),
                column_gap: Val::Px(6.0),
                align_items: AlignItems::Center,
                ..default()
            });
        });
    });
}

fn spawn_pooled_row(parent: &mut ChildSpawnerCommands, row_idx: usize, columns: usize) {
    parent
        .spawn((
            Node {
                display: Display::None,
                width: Val::Percent(100.0),
                justify_content: JustifyContent::Center,
                column_gap: Val::Px(TILE_GAP_PX),
                flex_shrink: 0.0,
                ..default()
            },
            ReviewPoolRow(row_idx),
        ))
        .with_children(|row| {
            for col_idx in 0..columns {
                spawn_pooled_tile(row, row_idx, col_idx);
            }
        });
}

fn spawn_pooled_tile(parent: &mut ChildSpawnerCommands, row: usize, col: usize) {
    parent
        .spawn((
            Button,
            Node {
                display: Display::None,
                width: Val::Percent(100.0),
                min_width: Val::Px(0.0),
                flex_direction: FlexDirection::Column,
                border: UiRect::all(Val::Px(1.0)),
                overflow: Overflow::clip(),
                ..default()
            },
            Chassis::well(),
            BorderColor::all(Color::NONE),
            FocusRing::default(),
            HoverTip::default(),
            ReviewTileSlot {
                row,
                col,
                digest: String::new(),
                bucket: 256,
            },
        ))
        .with_children(|tile| {
            // Square thumbnail region (aspect_ratio 1.0, inset 6 px letterboxed image).
            tile.spawn((
                Node {
                    width: Val::Percent(100.0),
                    aspect_ratio: Some(1.0),
                    position_type: PositionType::Relative,
                    padding: UiRect::all(Val::Px(6.0)),
                    justify_content: JustifyContent::Center,
                    align_items: AlignItems::Center,
                    overflow: Overflow::clip(),
                    ..default()
                },
                BackgroundColor(Color::NONE),
                ReviewTileThumbBox(row, col),
            ))
            .with_children(|thumb| {
                thumb.spawn((
                    ImageNode::default(),
                    Node {
                        display: Display::None,
                        flex_shrink: 0.0,
                        ..default()
                    },
                    ReviewTileThumbImage(row, col),
                ));

                // Top-left 20 px selection ring (always visible, §8.2).
                thumb
                    .spawn((
                        Node {
                            position_type: PositionType::Absolute,
                            left: Val::Px(7.0),
                            top: Val::Px(7.0),
                            width: Val::Px(20.0),
                            height: Val::Px(20.0),
                            border: UiRect::all(Val::Px(1.5)),
                            border_radius: BorderRadius::all(Val::Px(99.0)),
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            ..default()
                        },
                        BackgroundColor(Color::NONE),
                        BorderColor::all(Color::NONE),
                        ReviewTileSelectRing(row, col),
                    ))
                    .with_child((
                        ImageNode::new(HudIcon::Check.handle()),
                        Node {
                            display: Display::None,
                            width: Val::Px(12.0),
                            height: Val::Px(12.0),
                            ..default()
                        },
                        ReviewTileSelectCheck(row, col),
                    ));

                // Top-right 24 px floating Preview & Open-in-default-app keys (hover/focus only).
                thumb
                    .spawn((
                        Node {
                            display: Display::None,
                            position_type: PositionType::Absolute,
                            right: Val::Px(6.0),
                            top: Val::Px(6.0),
                            column_gap: Val::Px(4.0),
                            ..default()
                        },
                        ReviewTileActionsRow(row, col),
                    ))
                    .with_children(|acts| {
                        acts.spawn((
                            Button,
                            Node {
                                width: Val::Px(24.0),
                                height: Val::Px(24.0),
                                justify_content: JustifyContent::Center,
                                align_items: AlignItems::Center,
                                ..default()
                            },
                            Chassis::floating().with_radius(999.0),
                            floating_drop_shadow(),
                            HoverTip::default(),
                            ReviewTilePreviewButton(row, col),
                        ))
                        .with_child((
                            ImageNode::new(HudIcon::Expand.handle()),
                            ReviewTilePreviewIcon(row, col),
                            Node {
                                width: Val::Px(13.0),
                                height: Val::Px(13.0),
                                ..default()
                            },
                        ));
                        acts.spawn((
                            Button,
                            Node {
                                width: Val::Px(24.0),
                                height: Val::Px(24.0),
                                justify_content: JustifyContent::Center,
                                align_items: AlignItems::Center,
                                ..default()
                            },
                            Chassis::floating().with_radius(999.0),
                            floating_drop_shadow(),
                            HoverTip::default(),
                            ReviewTileOpenButton(row, col),
                        ))
                        .with_child((
                            ImageNode::new(HudIcon::OpenExternal.handle()),
                            Node {
                                width: Val::Px(13.0),
                                height: Val::Px(13.0),
                                ..default()
                            },
                        ));
                    });

                // Bottom-left warning pills (up to 3 pooled pills per tile).
                thumb
                    .spawn(Node {
                        position_type: PositionType::Absolute,
                        left: Val::Px(6.0),
                        right: Val::Px(6.0),
                        bottom: Val::Px(6.0),
                        flex_wrap: FlexWrap::Wrap,
                        column_gap: Val::Px(4.0),
                        row_gap: Val::Px(3.0),
                        ..default()
                    })
                    .with_children(|pills| {
                        for p in 0..MAX_PILLS_PER_TILE {
                            let e = spawn_chip_with(
                                pills,
                                Some(LampTone::Info),
                                "",
                                ReviewTilePill(row, col, p),
                                ReviewTilePillLamp(row, col, p),
                                ReviewTilePillText(row, col, p),
                            );
                            pills.commands().entity(e).insert(Node {
                                display: Display::None,
                                height: Val::Px(17.0),
                                padding: UiRect::horizontal(Val::Px(7.0)),
                                column_gap: Val::Px(5.0),
                                align_items: AlignItems::Center,
                                overflow: Overflow::clip(),
                                ..default()
                            });
                        }
                    });
            });

            // Caption area stays spawned for layout queries, but is hidden:
            // tile facts live on hover info only.
            tile.spawn((
                Node {
                    display: Display::None,
                    width: Val::Percent(100.0),
                    padding: UiRect::new(Val::Px(8.0), Val::Px(8.0), Val::Px(5.0), Val::Px(6.0)),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(3.0),
                    overflow: Overflow::clip(),
                    ..default()
                },
                BackgroundColor(Color::NONE),
                ReviewTileCaption(row, col),
            ))
            .with_children(|cap| {
                cap.spawn((
                    Text::default(),
                    TextLayout::new_with_no_wrap(),
                    MenuText::new(TextRole::Label, MenuInk::SECONDARY),
                    Node {
                        width: Val::Percent(100.0),
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    ReviewTileDimsText(row, col),
                ));
                cap.spawn((
                    Node {
                        display: Display::None,
                        width: Val::Percent(100.0),
                        align_items: AlignItems::Baseline,
                        column_gap: Val::Px(6.0),
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    ReviewTileLine2Row(row, col),
                ))
                .with_children(|l2| {
                    l2.spawn((
                        Text::default(),
                        TextLayout::new_with_no_wrap(),
                        MenuText::new(TextRole::Control, MenuInk::Readout),
                        ReviewTileMatchText(row, col),
                    ));
                    l2.spawn((
                        Text::default(),
                        TextLayout::new_with_no_wrap(),
                        MenuText::new(TextRole::Label, MenuInk::Ok),
                        ReviewTileDeltaText(row, col),
                    ));
                });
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
        ReviewFooterSet,
    ))
    .with_children(|row| {
        row.spawn((
            Text::new("Save to"),
            TextLayout::new_with_no_wrap(),
            MenuText::new(TextRole::Control, MenuInk::SECONDARY),
            Node {
                flex_shrink: 0.0,
                ..default()
            },
            ReviewFooterSaveToLabel,
        ));

        // Destination picker variants (`choice_form(destinations.len(), false)`, §8.4).
        // 0: empty muted well
        row.spawn((
            Node {
                display: Display::None,
                height: Val::Px(SMALL_KEY_HEIGHT),
                padding: UiRect::horizontal(Val::Px(10.0)),
                align_items: AlignItems::Center,
                flex_shrink: 1.0,
                min_width: Val::Px(120.0),
                overflow: Overflow::clip(),
                ..default()
            },
            Chassis::well(),
            ReviewDestEmptyWell,
        ))
        .with_child((
            Text::new("Add a writable local folder in Sources"),
            TextLayout::new_with_no_wrap(),
            MenuText::new(TextRole::Control, MenuInk::MUTED),
        ));

        // 1: single checked disabled switch + path label
        row.spawn((
            Node {
                display: Display::None,
                align_items: AlignItems::Center,
                column_gap: Val::Px(6.0),
                flex_shrink: 1.0,
                min_width: Val::Px(72.0),
                overflow: Overflow::clip(),
                ..default()
            },
            HoverTip::default(),
            ReviewDestSingleRow,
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
            ));
            single.spawn((
                Text::default(),
                TextLayout::new_with_no_wrap(),
                MenuText::new(TextRole::Control, MenuInk::PRIMARY),
                ReviewDestSingleLabel,
            ));
        });

        // 2: two-segment switch
        let two_track = spawn_segmented_with(
            row,
            2,
            HudSegmented {
                selected: 0,
                accent: HudAccent::Hardware,
                disabled: false,
            },
            ReviewDestTwoTrack,
            false,
            ReviewDestTwoSegment,
            |index, seg| {
                seg.spawn((
                    Text::default(),
                    TextLayout::new_with_no_wrap(),
                    HudKeyLabel,
                    MenuText::new(TextRole::Control, MenuInk::PRIMARY),
                    ReviewDestTwoLabel(index),
                ));
            },
        );
        row.commands().entity(two_track).insert(Node {
            display: Display::None,
            height: Val::Px(26.0),
            padding: UiRect::all(Val::Px(3.0)),
            column_gap: Val::Px(2.0),
            align_items: AlignItems::Center,
            flex_shrink: 1.0,
            min_width: Val::Px(72.0),
            ..default()
        });

        // 3+: combobox trigger (`ComboOwner::DiscoverDestination`)
        row.spawn((
            Button,
            Node {
                display: Display::None,
                width: Val::Px(240.0),
                min_width: Val::Px(72.0),
                height: Val::Px(SMALL_KEY_HEIGHT),
                padding: UiRect::horizontal(Val::Px(12.0)),
                column_gap: Val::Px(8.0),
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                overflow: Overflow::clip(),
                flex_shrink: 1.0,
                ..default()
            },
            HudKey::raised(),
            ViewerUiButton::DiscoverDestinationOpen,
            HoverTip::default(),
            ReviewDestComboButton,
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
                ReviewDestComboLabel,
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

        // Unclipped count summary (NEVER truncated, §8.4).
        row.spawn((
            Node {
                align_items: AlignItems::Center,
                column_gap: Val::Px(6.0),
                flex_shrink: 0.0,
                ..default()
            },
            ReviewFooterSummaryRow,
        ))
        .with_children(|sum| {
            sum.spawn((
                Text::default(),
                TextLayout::new_with_no_wrap(),
                MenuText::body(MenuInk::Highlight),
                ReviewFooterSelectedText,
            ));
            sum.spawn((
                Text::default(),
                TextLayout::new_with_no_wrap(),
                MenuText::body(MenuInk::SECONDARY),
                ReviewFooterDiscardText,
            ));
            sum.spawn((
                Text::default(),
                TextLayout::new_with_no_wrap(),
                MenuText::body(MenuInk::SECONDARY),
                ReviewFooterHintText,
            ));
        });

        // Flexible spacer.
        row.spawn(Node {
            flex_grow: 1.0,
            min_width: Val::Px(0.0),
            ..default()
        });

        // Select all / Clear (sheds first when bar gets tight, §8.4).
        row.spawn((
            Node {
                align_items: AlignItems::Center,
                column_gap: Val::Px(6.0),
                flex_shrink: 0.0,
                ..default()
            },
            ReviewFooterSelKeysGroup,
        ))
        .with_children(|grp| {
            spawn_key(
                grp,
                HudKey::raised(),
                Node {
                    height: Val::Px(SMALL_KEY_HEIGHT),
                    padding: UiRect::horizontal(Val::Px(8.0)),
                    ..key_node()
                },
                (
                    ReviewFooterSelectAllButton,
                    HoverTip::new("Select all (Ctrl+A)"),
                ),
                Text::new("Select all"),
            );
            spawn_key(
                grp,
                HudKey::raised(),
                Node {
                    height: Val::Px(SMALL_KEY_HEIGHT),
                    padding: UiRect::horizontal(Val::Px(8.0)),
                    ..key_node()
                },
                (
                    ReviewFooterClearButton,
                    HoverTip::new("Clear selection (Ctrl+Shift+A)"),
                ),
                Text::new("Clear"),
            );
        });

        // Discard all (raised key; arms for 3.5 s in hardware accent).
        spawn_key(
            row,
            HudKey::raised(),
            Node {
                height: Val::Px(SMALL_KEY_HEIGHT),
                padding: UiRect::horizontal(Val::Px(10.0)),
                ..key_node()
            },
            ReviewFooterDiscardAllButton,
            (
                Text::new("Discard all"),
                TextLayout::new_with_no_wrap(),
                ReviewFooterDiscardAllLabel,
            ),
        );

        // Primary Save CTA (fixed width identical to Target & Pools).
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
            (
                ReviewFooterPrimaryButton,
                super::DiscoverPrimaryCta,
                HoverTip::new("Save (Ctrl+Enter)"),
            ),
            (
                Text::new("Save 0 selected"),
                TextLayout::new_with_no_wrap(),
                ReviewFooterPrimaryLabel,
            ),
        );
    });
}

// ---------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------

#[derive(bevy::ecs::system::SystemParam)]
pub(crate) struct ReviewWorldContext<'w> {
    in_world: Option<Res<'w, DiscoverInWorld>>,
    discover_pointer: Option<Res<'w, DiscoverUiPointer>>,
    active_slider: Option<Res<'w, ActiveMenuSlider>>,
    ui_capture: Option<Res<'w, crate::UiInputCapture>>,
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn handle_input(
    mut panel: ResMut<Panel>,
    pause: Res<PauseMenuState>,
    world_ctx: ReviewWorldContext,
    time: Option<Res<Time<Real>>>,
    controls: ControlInput,
    pointer: UiPointerInput,
    mut right_clicks: MessageReader<crate::WorldRightClick>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut combo: ResMut<MenuCombobox>,
    mut combo_state: ResMut<DiscoverComboState>,
    mut tile_menu: ResMut<ContextMenu<DiscoverTileCommand>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    size_slider: Query<
        (Entity, &Interaction, &MenuSlider, &RelativeCursorPosition),
        With<ReviewSizeSlider>,
    >,
    toolbar_and_footer: (
        Query<(&Interaction, &ReviewSortSegment), Changed<Interaction>>,
        Query<&Interaction, (Changed<Interaction>, With<ReviewHideDupToggle>)>,
        Query<&Interaction, (Changed<Interaction>, With<ReviewNewArrivalsChip>)>,
        Query<&Interaction, (Changed<Interaction>, With<ReviewEmptyActionButton>)>,
        Query<&Interaction, (Changed<Interaction>, With<ReviewDestComboButton>)>,
        Query<(&Interaction, &ReviewDestTwoSegment), Changed<Interaction>>,
        Query<&Interaction, (Changed<Interaction>, With<ReviewFooterSelectAllButton>)>,
        Query<&Interaction, (Changed<Interaction>, With<ReviewFooterClearButton>)>,
        Query<&Interaction, (Changed<Interaction>, With<ReviewFooterDiscardAllButton>)>,
        Query<&Interaction, (Changed<Interaction>, With<ReviewFooterPrimaryButton>)>,
    ),
    tiles: (
        Query<(
            Ref<Interaction>,
            &ReviewTileSlot,
            &ComputedNode,
            &UiGlobalTransform,
        )>,
        Query<(&Interaction, &ReviewTilePreviewButton), Changed<Interaction>>,
        Query<(&Interaction, &ReviewTileOpenButton), Changed<Interaction>>,
    ),
) {
    let now = time.as_deref().map_or(0.0, Time::elapsed_secs_f64);

    // Expire Discard-all / fallback confirm arming timers.
    if panel.review.discard_armed_until.is_some_and(|t| now >= t) {
        panel.review.discard_armed_until = None;
    }
    if panel
        .review
        .fallback_confirm_until
        .is_some_and(|t| now >= t)
    {
        panel.review.fallback_confirm_until = None;
    }

    // Drain right-click tile context menu commands.
    for cmd in tile_menu.take_activated() {
        match cmd {
            DiscoverTileCommand::ToggleSelect(digest) => {
                panel.review.toggle_select(&digest);
                panel.review.selection_anchor = Some(digest);
            }
            DiscoverTileCommand::Preview(digest) => {
                open_preview(&mut panel, digest);
            }
            DiscoverTileCommand::OpenInDefaultApp(digest) => {
                panel.push_action(DiscoveryUiAction::OpenInDefaultApp { digest });
            }
            DiscoverTileCommand::OpenSourcePage(url) => {
                panel.push_action(DiscoveryUiAction::OpenSourcePage { url });
            }
            DiscoverTileCommand::CopySourceUrl(url) => {
                panel.push_action(DiscoveryUiAction::CopySourceUrl { url });
            }
        }
    }

    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Review {
        right_clicks.clear();
        if tile_menu.is_open() {
            tile_menu.close();
        }
        return;
    }

    let in_world_active = crate::discover_in_world_active(world_ctx.in_world.as_deref(), &pause);

    let sem = panel.semantic_active();
    let filters = panel.shared_filters();
    let (
        sort_segs,
        hide_dup,
        new_chip,
        empty_btn,
        dest_combo,
        dest_two,
        sel_all,
        sel_clear,
        discard_btn,
        save_btn,
    ) = toolbar_and_footer;

    // 1. Toolbar controls.
    if sem {
        for (interaction, seg) in &sort_segs {
            if *interaction == Interaction::Pressed {
                let next = if seg.0 == 0 {
                    ReviewOrder::BestMatch
                } else {
                    ReviewOrder::Newest
                };
                if panel.review.order != next {
                    panel.review.order = next;
                    panel.request_review_reload(true);
                }
            }
        }
    }
    if hide_dup.iter().any(|i| *i == Interaction::Pressed) {
        panel.review.hide_near_duplicates = !panel.review.hide_near_duplicates;
    }
    if !panel.compact {
        for (entity, interaction, menu_slider, cursor) in &size_slider {
            if let Some(fraction) = slider_drag_fraction(
                entity,
                interaction,
                menu_slider,
                Some(cursor),
                Some(&mouse_buttons),
                world_ctx.active_slider.as_deref(),
                world_ctx.discover_pointer.as_deref(),
            ) {
                panel.review.tile_size = ReviewTileSize::new(fraction);
            }
        }
    }
    if new_chip.iter().any(|i| *i == Interaction::Pressed) {
        panel.review.merge_new_arrivals();
    }
    if empty_btn.iter().any(|i| *i == Interaction::Pressed) {
        if panel.review.index_error.is_some() {
            panel.review.index_error = None;
            panel.request_review_reload(true);
        } else {
            panel.workspace = DiscoveryWorkspace::Pools;
        }
    }

    // 2. Destination picker (2-segment or combobox).
    for (interaction, seg) in &dest_two {
        if *interaction == Interaction::Pressed {
            if let Some(dest) = panel.pools.destinations.get(seg.0).cloned() {
                set_destination(&mut panel, dest);
            }
        }
    }
    if dest_combo.iter().any(|i| *i == Interaction::Pressed) {
        let choices = build_destination_combo_choices(&panel);
        combo_state.destination = Some(choices.clone());
        combo.toggle(ComboOwner::DiscoverDestination, choices);
    }

    // 3. Footer actions (Select all, Clear, Discard all, Save N selected).
    if sel_all.iter().any(|i| *i == Interaction::Pressed) {
        panel.review.select_all_visible(sem, filters);
    }
    if sel_clear.iter().any(|i| *i == Interaction::Pressed) {
        panel.review.clear_selection();
    }
    if discard_btn.iter().any(|i| *i == Interaction::Pressed)
        && !panel.review.committing
        && !panel.review.items.is_empty()
    {
        if panel.review.discard_armed_until.is_some() {
            panel.review.discard_armed_until = None;
            start_commit(&mut panel, false, now);
        } else {
            panel.review.discard_armed_until = Some(now + DISCARD_ARM_SECS);
        }
    }
    if save_btn.iter().any(|i| *i == Interaction::Pressed) && !panel.review.committing {
        handle_save_pressed(&mut panel, now);
    }

    // If preview overlay is open, grid clicks & Review-only shortcuts stand down
    // (preview.rs handles DiscoveryPreview shortcuts; footer Save/Ctrl+Enter stays live!).
    if panel.preview_open() {
        right_clicks.clear();
        return;
    }

    // 4. Tile clicks, action keys, double-click, Shift+click, right-click context menu.
    let (tile_slots, preview_btns, open_btns) = tiles;
    let mut handled_sub_btn = false;
    for (interaction, pb) in &preview_btns {
        if *interaction == Interaction::Pressed {
            if let Some((digest, tile_rect, bucket)) =
                tile_slots
                    .iter()
                    .find_map(|(_, slot, computed, transform)| {
                        (slot.row == pb.0 && slot.col == pb.1 && !slot.digest.is_empty()).then(
                            || {
                                (
                                    slot.digest.clone(),
                                    logical_rect(computed, transform),
                                    slot.bucket,
                                )
                            },
                        )
                    })
            {
                panel.review.last_tile_click = None;
                if in_world_active {
                    if panel.world_cards.contains(&digest) {
                        panel
                            .world_commands
                            .push_back(DiscoverWorldCommand::Minimize { digest, tile_rect });
                    } else {
                        panel.world_cards.insert(digest.clone());
                        panel
                            .world_commands
                            .push_back(DiscoverWorldCommand::SpawnBillboard {
                                digest,
                                tile_rect,
                                bucket,
                            });
                    }
                } else {
                    open_preview(&mut panel, digest);
                }
                handled_sub_btn = true;
                break;
            }
        }
    }
    if !handled_sub_btn {
        for (interaction, ob) in &open_btns {
            if *interaction == Interaction::Pressed {
                if let Some(digest) = tile_slots
                    .iter()
                    .find(|(_, s, ..)| s.row == ob.0 && s.col == ob.1 && !s.digest.is_empty())
                    .map(|(_, s, ..)| s.digest.clone())
                {
                    panel.review.last_tile_click = None;
                    panel.push_action(DiscoveryUiAction::OpenInDefaultApp { digest });
                    handled_sub_btn = true;
                    break;
                }
            }
        }
    }
    let mut clicked_tile = false;
    if !handled_sub_btn && !panel.review.committing && !combo.is_open() {
        let shift = controls.pressed(Action::DiscoverRangeSelect);
        for (interaction, slot, computed, transform) in &tile_slots {
            if interaction.is_changed()
                && *interaction == Interaction::Pressed
                && !slot.digest.is_empty()
            {
                clicked_tile = true;
                let digest = slot.digest.clone();
                panel.review.focused_digest = Some(digest.clone());
                if shift {
                    panel.review.last_tile_click = None;
                    panel.review.select_range_to(&digest, sem, filters);
                } else {
                    panel.review.toggle_select(&digest);
                    panel.review.selection_anchor = Some(digest.clone());
                    // Double-click toggles twice (leaving selection unchanged): in 3D mode it
                    // spawns a world billboard in front of the camera; in 2D overlay mode it
                    // opens the in-modal preview.
                    if let Some((prev_digest, prev_t)) = &panel.review.last_tile_click {
                        if prev_digest == &digest && now - *prev_t <= REVIEW_DOUBLE_CLICK_SECONDS {
                            panel.review.last_tile_click = None;
                            if in_world_active {
                                let tile_rect = logical_rect(computed, transform);
                                if !panel.world_cards.contains(&digest) {
                                    panel.world_cards.insert(digest.clone());
                                }
                                panel.world_commands.push_back(
                                    DiscoverWorldCommand::SpawnBillboard {
                                        digest: digest.clone(),
                                        tile_rect,
                                        bucket: slot.bucket,
                                    },
                                );
                            } else {
                                open_preview(&mut panel, digest);
                            }
                            break;
                        }
                    }
                    panel.review.last_tile_click = Some((digest, now));
                }
                break;
            }
        }
    }
    // Any primary click that missed every tile (e.g. empty grid space, toolbar,
    // or sub-buttons) breaks a pending double-click sequence.
    if !clicked_tile && pointer.primary_just_pressed() {
        panel.review.last_tile_click = None;
    }

    // Right-click on any visible tile -> ContextMenu<DiscoverTileCommand> (§8.3).
    // In 3D in-world mode, never capture raw right-button presses so right-drag
    // camera look always works; open the menu only on a plain right-click release.
    if pointer.secondary_just_pressed() {
        panel.review.last_tile_click = None;
    }
    let tile_right_click = if in_world_active {
        right_clicks.read().count() > 0
            && !world_ctx
                .ui_capture
                .as_deref()
                .is_some_and(|capture| capture.context_menu_open)
    } else {
        right_clicks.clear();
        pointer.secondary_just_pressed()
    };
    if tile_right_click && !combo.is_open() {
        panel.review.last_tile_click = None;
        if let Some(cursor_pos) = crate::interface_cursor_position(
            &windows,
            world_ctx.in_world.as_deref(),
            world_ctx.discover_pointer.as_deref(),
            &pause,
        ) {
            if let Some((_, slot, ..)) = tile_slots.iter().find(|(_, slot, computed, transform)| {
                !slot.digest.is_empty()
                    && computed.size().x > 0.0
                    && logical_rect(computed, transform).contains(cursor_pos)
            }) {
                let digest = slot.digest.clone();
                if let Some(item) = panel.review.items.iter().find(|i| i.digest == digest) {
                    let is_sel = panel.review.selected.contains(&digest);
                    let mut actions = vec![
                        ContextMenuItem::Action {
                            label: if is_sel {
                                "Deselect".to_owned()
                            } else {
                                "Select".to_owned()
                            },
                            command: DiscoverTileCommand::ToggleSelect(digest.clone()),
                        },
                        ContextMenuItem::Action {
                            label: "Preview".to_owned(),
                            command: DiscoverTileCommand::Preview(digest.clone()),
                        },
                        ContextMenuItem::Action {
                            label: "Open in default app".to_owned(),
                            command: DiscoverTileCommand::OpenInDefaultApp(digest.clone()),
                        },
                    ];
                    if !item.source_url.is_empty() {
                        actions.push(ContextMenuItem::Action {
                            label: "Open source page".to_owned(),
                            command: DiscoverTileCommand::OpenSourcePage(item.source_url.clone()),
                        });
                        actions.push(ContextMenuItem::Action {
                            label: "Copy source address".to_owned(),
                            command: DiscoverTileCommand::CopySourceUrl(item.source_url.clone()),
                        });
                    }
                    tile_menu.open(
                        cursor_pos,
                        ContextMenuModel {
                            title: format!("{} \u{00d7} {}", item.width, item.height),
                            sections: vec![ContextMenuSection {
                                heading: None,
                                items: actions,
                            }],
                        },
                    );
                }
            }
        }
    }

    // 5. Keyboard actions in `DiscoveryReview` context (§8.3, §12).
    if !controls.typing() && !combo.is_open() && !tile_menu.is_open() {
        if controls.just_pressed(Action::DiscoverSelectAll) {
            panel.review.select_all_visible(sem, filters);
        }
        if controls.just_pressed(Action::DiscoverClearSelection) {
            panel.review.clear_selection();
        }
        if controls.just_pressed(Action::DiscoverSaveSelected) && !panel.review.committing {
            panel.review.last_tile_click = None;
            handle_save_pressed(&mut panel, now);
        }

        let vis = panel.review.visible_indices(sem, filters);
        if !vis.is_empty() {
            let eff_size = if panel.compact {
                ReviewTileSize::SMALL
            } else {
                panel.review.tile_size
            };
            let grid = TileGrid::new(eff_size.min_width(), TILE_GAP_PX);
            let cols = grid.columns(panel.review.grid_width.max(200.0)) as isize;
            let cur_ix = panel
                .review
                .focused_digest
                .as_deref()
                .and_then(|d| vis.iter().position(|&i| panel.review.items[i].digest == d));

            let delta: Option<isize> = if controls.just_pressed(Action::DiscoverFocusRight) {
                Some(1)
            } else if controls.just_pressed(Action::DiscoverFocusLeft) {
                Some(-1)
            } else if controls.just_pressed(Action::DiscoverFocusDown) {
                Some(cols)
            } else if controls.just_pressed(Action::DiscoverFocusUp) {
                Some(-cols)
            } else {
                None
            };
            if let Some(d) = delta {
                panel.review.last_tile_click = None;
                let next_ix = match cur_ix {
                    Some(ix) => (ix as isize + d).clamp(0, vis.len() as isize - 1) as usize,
                    None => 0,
                };
                let digest = panel.review.items[vis[next_ix]].digest.clone();
                panel.review.focused_digest = Some(digest);
            } else if let Some(ix) = cur_ix {
                let digest = panel.review.items[vis[ix]].digest.clone();
                if controls.just_pressed(Action::DiscoverToggleSelect) {
                    panel.review.last_tile_click = None;
                    panel.review.toggle_select(&digest);
                    panel.review.selection_anchor = Some(digest);
                } else if controls.just_pressed(Action::DiscoverPreview) {
                    panel.review.last_tile_click = None;
                    open_preview(&mut panel, digest);
                } else if controls.just_pressed(Action::DiscoverOpenExternal) {
                    panel.review.last_tile_click = None;
                    panel.push_action(DiscoveryUiAction::OpenInDefaultApp { digest });
                }
            }
        }
    }
}

pub(crate) fn open_preview(panel: &mut Panel, digest: String) {
    panel.review.preview_digest = Some(digest.clone());
    panel.preview_source_focused = false;
    if panel
        .review
        .items
        .iter()
        .any(|item| item.digest == digest && spatial_api::review_item_is_video(item))
    {
        panel.push_action(DiscoveryUiAction::RequestThumbnails {
            requests: vec![(digest, spatial_api::MAX_THUMBNAIL_SIDE)],
        });
    } else {
        panel.push_action(DiscoveryUiAction::RequestOriginal { digest });
    }
}

pub(crate) fn set_destination(panel: &mut Panel, destination: String) {
    panel.review.destination_id = Some(destination.clone());
    let key = panel.review.current_catalog_key.clone();
    panel
        .review
        .remembered_destinations
        .insert(key, destination);
}

pub(crate) fn build_destination_combo_choices(panel: &Panel) -> ComboChoices {
    let selected = panel
        .review
        .selected_destination(&panel.pools.destinations)
        .unwrap_or_default();
    let options = panel
        .pools
        .destinations
        .iter()
        .map(|d| ControlOption {
            value: d.clone(),
            label: d.clone(),
            detail: None,
        })
        .collect();
    ComboChoices {
        identity: "discover.destination".to_owned(),
        title: "Save to".to_owned(),
        options,
        selected,
        disabled: Vec::new(),
    }
}

pub(crate) fn handle_save_pressed(panel: &mut Panel, now_secs: f64) {
    let current_dest = panel.review.selected_destination(&panel.pools.destinations);
    if panel
        .review
        .can_replay_retry(panel.offer.batch_commit, current_dest.as_deref())
    {
        // Replay partial failure with the SAME `request_id` and canonical payload
        // ONLY when retryable, batch_commit is enabled, and destination/selection/listed
        // are unchanged (§8.5, E4)!
        let dest = current_dest.unwrap();
        let request_id = panel.review.commit_request_id.clone().unwrap();
        let approve = panel.review.commit_approve.clone();
        let reject = panel.review.commit_reject.clone();
        panel.review.committing = true;
        panel.review.held = None;
        panel.push_action(DiscoveryUiAction::CommitBatch {
            request_id,
            destination_id: dest,
            approve,
            reject,
            grace_ms: DEFAULT_COMMIT_GRACE_MS,
        });
        return;
    }
    if panel.review.commit_request_id.is_some() || panel.review.retry_snapshot.is_some() {
        panel.review.clear_retry_state();
    }

    let filters = panel.shared_filters();
    let counts = panel.review.counts(panel.semantic_active(), filters);
    if counts.selected == 0 {
        return;
    }
    if panel
        .review
        .selected_destination(&panel.pools.destinations)
        .is_none()
    {
        return;
    }
    let discard_count = counts.total.saturating_sub(counts.selected);
    if !panel.offer.batch_commit && discard_count > 0 {
        // Fallback when host lacks batch_commit: arm 4 s confirmation before destructive reject (§8.5).
        if panel.review.fallback_confirm_until.is_none() {
            panel.review.fallback_confirm_until = Some(now_secs + FALLBACK_CONFIRM_SECS);
            return;
        }
        panel.review.fallback_confirm_until = None;
    }
    start_commit(panel, true, now_secs);
}

fn start_commit(panel: &mut Panel, save_selected: bool, _now_secs: f64) {
    let dest = panel
        .review
        .selected_destination(&panel.pools.destinations)
        .unwrap_or_default();
    if save_selected && dest.is_empty() {
        return;
    }
    let lists = panel.review.build_commit_payload(save_selected);
    if lists.approve.is_empty() && lists.reject.is_empty() {
        return;
    }
    let request_id = panel.next_request_id("commit");
    panel.review.committing = true;
    panel.review.held = None; // A new commit finalizes any held discard (§8.5).
    panel.review.commit_request_id = Some(request_id.clone());
    panel.review.commit_approve = lists.approve.clone();
    panel.review.commit_reject = lists.reject.clone();
    panel.review.retry_snapshot = None;
    panel.review.failed_digests.clear();
    panel.review.commit_error = None;
    panel.review.preview_digest = None;

    if panel.offer.batch_commit {
        panel.push_action(DiscoveryUiAction::CommitBatch {
            request_id,
            destination_id: dest,
            approve: lists.approve,
            reject: lists.reject,
            grace_ms: DEFAULT_COMMIT_GRACE_MS,
        });
    } else {
        panel.push_action(DiscoveryUiAction::CommitFallback {
            request_id,
            destination_id: dest,
            approve: lists.approve,
            reject: lists.reject,
        });
    }
}

// ---------------------------------------------------------------------------
// Sync / Virtualization / Display
// ---------------------------------------------------------------------------

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(crate) fn sync_toolbar(
    panel: Res<Panel>,
    theme: Res<HudTheme>,
    fonts: Option<Res<HudFonts>>,
    pause: Res<PauseMenuState>,
    in_world: Option<Res<DiscoverInWorld>>,
    mut tb_q: ParamSet<(
        Query<&mut Node, With<ReviewWorkspaceRoot>>,
        Query<&mut EngravedLabel, With<ReviewWaitingCount>>,
        Query<(&mut Node, &ComputedNode, &mut Text), With<ReviewToolbarHint>>,
        Query<&mut Node, With<ReviewSortLabel>>,
        Query<(&mut Node, &mut HudSegmented), With<ReviewSortTrack>>,
        Query<&mut HudToggle, With<ReviewHideDupToggle>>,
        Query<
            (
                &mut Node,
                Option<&ReviewSizeLabel>,
                Option<&ReviewSizeTrack>,
                Option<&ReviewSizeFill>,
            ),
            Or<(
                With<ReviewSizeLabel>,
                With<ReviewSizeTrack>,
                With<ReviewSizeFill>,
            )>,
        >,
    )>,
    mut initialized: Local<bool>,
    mut was_shown: Local<bool>,
) {
    let show_ws = pause.discovering() && panel.workspace == DiscoveryWorkspace::Review;
    if !show_ws {
        let needs_hide = !*initialized || *was_shown;
        *initialized = true;
        *was_shown = false;
        if needs_hide {
            for mut node in &mut tb_q.p0() {
                crate::set_field(&mut node, |node| &mut node.display, Display::None);
            }
        }
        return;
    }
    *initialized = true;
    *was_shown = true;
    for mut node in &mut tb_q.p0() {
        crate::set_field(&mut node, |node| &mut node.display, Display::Flex);
    }

    let compact = panel.compact;
    let sem = panel.semantic_active();

    let waiting_label = format!("{} waiting", panel.effective_pending_count());
    for mut lbl in &mut tb_q.p1() {
        if lbl.text != waiting_label {
            lbl.text = waiting_label.clone();
        }
    }
    for (mut node, computed, mut text) in &mut tb_q.p2() {
        node.display = display_if(!compact);
        if !compact {
            let width = computed.size().x * computed.inverse_scale_factor() - 6.0;
            let in_world_active = crate::discover_in_world_active(in_world.as_deref(), &pause);
            let full_hint = if in_world_active {
                "Click to keep. Double-click to bring forward. Saving discards the rest."
            } else {
                "Click to keep. Double-click to preview. Saving discards the rest."
            };
            let hint = [
                full_hint,
                "Click to keep. Saving discards the rest.",
                "Click to keep.",
            ]
            .into_iter()
            .find(|hint| {
                measure_text_width_with_fonts(hint, TextRole::Body, &theme, fonts.as_deref())
                    <= width
            })
            .unwrap_or_default();
            if text.0 != hint {
                text.0 = hint.to_owned();
            }
        }
    }
    for mut node in &mut tb_q.p3() {
        node.display = display_if(sem);
    }
    for (mut node, mut seg) in &mut tb_q.p4() {
        node.display = display_if(sem);
        seg.selected = match panel.review.order {
            ReviewOrder::BestMatch => 0,
            ReviewOrder::Newest => 1,
        };
    }
    for mut tog in &mut tb_q.p5() {
        tog.on = panel.review.hide_near_duplicates;
    }
    let fill = Val::Percent(panel.review.tile_size.fraction() * 100.0);
    for (mut node, label, track, fill_node) in &mut tb_q.p6() {
        if label.is_some() || track.is_some() {
            node.display = display_if(!compact);
        }
        if fill_node.is_some() && node.width != fill {
            node.width = fill;
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn sync_grid_layout(
    mut commands: Commands,
    mut panel: ResMut<Panel>,
    pause: Res<PauseMenuState>,
    mut pool_meta: ResMut<ReviewGridPoolMeta>,
    grid_wrap_q: Query<(&ComputedNode, &TileGrid), With<ReviewGridViewport>>,
    scroll_q: Query<(&ScrollPosition, &ComputedNode), With<MenuScrollBody>>,
    parents: Query<&ChildOf>,
    rows_host_q: Query<(Entity, Option<&Children>), With<ReviewGridRowsHost>>,
    mut grid_q: ParamSet<(
        Query<&mut Node, With<ReviewGridTopSpacer>>,
        Query<&mut Node, With<ReviewGridBottomSpacer>>,
        Query<&mut Node, With<ReviewNewArrivalsChip>>,
        Query<&mut Text, With<ReviewNewArrivalsText>>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Review {
        return;
    }
    let Ok((host, children)) = rows_host_q.single() else {
        return;
    };
    let compact = panel.compact;
    let sem = panel.semantic_active();

    let new_count = panel.review.new_arrivals.len();
    for mut node in &mut grid_q.p2() {
        node.display = display_if(new_count > 0);
    }
    if new_count > 0 {
        let txt = format!("{new_count} new \u{00b7} Show");
        for mut t in &mut grid_q.p3() {
            if t.0 != txt {
                t.0 = txt.clone();
            }
        }
    }

    let eff_size = if compact {
        ReviewTileSize::SMALL
    } else {
        panel.review.tile_size
    };
    let mut avail_w = 0.0_f32;
    let mut view_h = 0.0_f32;
    let mut scroll_y = 0.0_f32;
    if let Ok((computed, _)) = grid_wrap_q.single() {
        let s = computed.size() * computed.inverse_scale_factor();
        avail_w = (s.x - 2.0 * GRID_PAD_PX - 10.0).max(132.0);
        view_h = (s.y - 2.0 * GRID_PAD_PX).max(160.0);
    }
    // The preview rail scrolls independently above the still-visible grid.
    // Only the viewport containing these rows determines their virtual window.
    if let Some((scroll, computed)) = parents
        .iter_ancestors(host)
        .find_map(|entity| scroll_q.get(entity).ok())
    {
        scroll_y = scroll.y;
        let s = computed.size() * computed.inverse_scale_factor();
        if s.x > 132.0 {
            avail_w = s.x;
        }
        if s.y > 100.0 {
            view_h = s.y;
        }
    }
    panel.review.grid_width = avail_w;
    panel.review.grid_height = view_h;
    panel.review.grid_scroll_y = scroll_y;

    let visible = panel.review.visible_indices(sem, panel.shared_filters());
    let grid = TileGrid::new(eff_size.min_width(), TILE_GAP_PX);
    let show_skeletons =
        panel.review.loading && panel.review.items.is_empty() && panel.review.index_error.is_none();
    let skeleton_count = if show_skeletons {
        let cols = grid.columns(avail_w);
        let est_row_h = grid.cell_min.min(avail_w);
        let vis_rows = grid.required_pool_rows(view_h, est_row_h).clamp(1, 3);
        (vis_rows * cols).clamp(cols, 24)
    } else {
        0
    };
    let grid_item_count = if show_skeletons {
        skeleton_count
    } else {
        visible.len()
    };
    let layout = grid.fixed_layout(avail_w, grid_item_count);
    let vwin = grid.virtual_window(&layout, grid_item_count, scroll_y, view_h);

    if !show_skeletons
        && panel.review.next_cursor.is_some()
        && !panel.review.page_in_flight
        && vwin.row_range.end + 2 >= layout.total_rows
    {
        panel.request_review_reload(false);
    }

    let show_empty = !show_skeletons
        && !panel.review.loading
        && (panel.review.index_error.is_some() || visible.is_empty());

    for mut n in &mut grid_q.p0() {
        n.height = Val::Px(if show_empty { 0.0 } else { vwin.top_spacer_px });
    }
    for mut n in &mut grid_q.p1() {
        n.height = Val::Px(if show_empty {
            0.0
        } else {
            vwin.bottom_spacer_px
        });
    }

    let req_rows = grid
        .required_pool_rows(view_h, layout.row_height)
        .max(vwin.materialized_rows())
        .clamp(1, 32);
    if pool_meta.columns != layout.columns || pool_meta.pool_rows < req_rows {
        if let Some(children) = children {
            for child in children.iter() {
                commands.entity(child).despawn();
            }
        }
        pool_meta.columns = layout.columns;
        pool_meta.pool_rows = req_rows;
        commands.entity(host).with_children(|parent| {
            for r in 0..req_rows {
                spawn_pooled_row(parent, r, layout.columns);
            }
        });
    }
    pool_meta.cell_width = layout.cell_width;
    pool_meta.show_empty = show_empty;
    pool_meta.show_skeletons = show_skeletons;
    pool_meta.skeleton_count = skeleton_count;
    pool_meta.vwin = vwin;
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_empty_view(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    pool_meta: Res<ReviewGridPoolMeta>,
    mut empty_q: ParamSet<(
        Query<&mut Node, With<ReviewEmptyView>>,
        Query<&mut EngravedLabel, With<ReviewEmptyHeading>>,
        Query<&mut Text, With<ReviewEmptyTitle>>,
        Query<&mut Text, With<ReviewEmptyBody>>,
        Query<&mut Node, With<ReviewEmptyActionButton>>,
        Query<&mut Text, With<ReviewEmptyActionLabel>>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Review {
        return;
    }
    let show_empty = pool_meta.show_empty;
    for mut node in &mut empty_q.p0() {
        node.display = display_if(show_empty);
    }
    if show_empty {
        let (head, title, body, show_btn, btn_lbl) = if let Some(err) = &panel.review.index_error {
            (
                "Review unavailable",
                "Could not load staged images",
                err.clone(),
                true,
                "Retry",
            )
        } else if panel.review.items.is_empty() {
            let title = if panel.review.committed_once || panel.review.held.is_some() {
                "All done"
            } else {
                "No images yet"
            };
            let body = if !panel.review.new_arrivals.is_empty() {
                "New images arrived while you were here.".to_owned()
            } else {
                "Run a search and the images it finds land here, ready to pick from.".to_owned()
            };
            (
                "Nothing waiting for review",
                title,
                body,
                true,
                "Go to Pools & Search",
            )
        } else if panel.review.hide_near_duplicates
            && panel.review.items.iter().any(|item| {
                super::state::ReviewUiState::is_near_duplicate(item, panel.semantic_active())
                    && !panel.filters.below_minimum(
                        spatial_api::review_item_is_video(item),
                        item.width,
                        item.height,
                    )
            })
        {
            (
                "Filtered",
                "Only near duplicates left",
                "Turn off \u{201c}Hide near duplicates\u{201d} to see them.".to_owned(),
                false,
                "",
            )
        } else {
            (
                "Filtered",
                "All items hidden by size filters",
                "Lower Image short side, Image megapixels, or Video resolution in Pools & Search to see them."
                    .to_owned(),
                true,
                "Go to Pools & Search",
            )
        };
        for mut l in &mut empty_q.p1() {
            if l.text != head {
                l.text = head.to_owned();
            }
        }
        for mut t in &mut empty_q.p2() {
            if t.0 != title {
                t.0 = title.to_owned();
            }
        }
        for mut t in &mut empty_q.p3() {
            if t.0 != body {
                t.0 = body.clone();
            }
        }
        for mut n in &mut empty_q.p4() {
            n.display = display_if(show_btn);
        }
        for mut t in &mut empty_q.p5() {
            if t.0 != btn_lbl {
                t.0 = btn_lbl.to_owned();
            }
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn sync_tiles_a(
    mut panel: ResMut<Panel>,
    pause: Res<PauseMenuState>,
    in_world: Option<Res<DiscoverInWorld>>,
    theme: Res<HudTheme>,
    tex_bank: Res<PreviewTextureBank>,
    images: Option<Res<Assets<Image>>>,
    pool_meta: Res<ReviewGridPoolMeta>,
    windows: Query<&Window, With<PrimaryWindow>>,
    preview_btn_q: Query<(&ReviewTilePreviewButton, &Interaction)>,
    open_btn_q: Query<(&ReviewTileOpenButton, &Interaction)>,
    mut tile_a: ParamSet<(
        Query<(&ReviewPoolRow, &mut Node)>,
        Query<(
            &mut ReviewTileSlot,
            &mut Node,
            &mut BorderColor,
            &mut FocusRing,
            &mut HoverTip,
            &Interaction,
        )>,
        Query<(&ReviewTileThumbImage, &mut ImageNode, &mut Node)>,
        Query<(
            &ReviewTileSelectRing,
            &mut Node,
            &mut BackgroundColor,
            &mut BorderColor,
        )>,
        Query<(&ReviewTileSelectCheck, &mut Node, &mut ImageNode)>,
        Query<(&ReviewTileActionsRow, &mut Node)>,
        Query<(&ReviewTilePill, &mut Node)>,
        Query<(
            &ReviewTileThumbBox,
            &ComputedNode,
            &UiGlobalTransform,
            &mut BackgroundColor,
        )>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Review {
        if !panel.zoomed_tile_digests.is_empty() {
            panel.zoomed_tile_digests.clear();
        }
        return;
    }

    let sem = panel.semantic_active();
    let visible = panel.review.visible_indices(sem, panel.shared_filters());
    let show_empty = pool_meta.show_empty;
    let show_skeletons = pool_meta.show_skeletons;
    let skeleton_count = pool_meta.skeleton_count;
    let vwin = &pool_meta.vwin;
    let cell_width = pool_meta.cell_width.max(120.0);
    let pool_rows = pool_meta.pool_rows.max(1);
    let cols = pool_meta.columns.max(1);
    let in_world_active = crate::discover_in_world_active(in_world.as_deref(), &pause);
    let scale_factor = crate::interface_scale_factor(&windows, in_world.as_deref(), &pause);
    let base_scale = if in_world_active {
        in_world
            .as_deref()
            .map_or(scale_factor, DiscoverInWorld::effective_base_scale_factor)
    } else {
        scale_factor
    };
    let visible_crop = if in_world_active {
        in_world.as_deref().and_then(|world| world.visible_rect)
    } else {
        None
    };
    let base_bucket = thumbnail_bucket(cell_width, base_scale);
    let zoomed_bucket = thumbnail_bucket(cell_width, scale_factor);

    let item_for_slot = |slot_r: usize, slot_c: usize| -> Option<&ReviewItem> {
        if show_empty || show_skeletons {
            return None;
        }
        let vis_idx = pool_item_for_slot(vwin, cols, pool_rows, slot_r, slot_c, visible.len())?;
        let item_idx = *visible.get(vis_idx)?;
        panel.review.items.get(item_idx)
    };
    let skeleton_for_slot = |slot_r: usize, slot_c: usize| -> bool {
        show_skeletons
            && pool_item_for_slot(vwin, cols, pool_rows, slot_r, slot_c, skeleton_count).is_some()
    };

    for (pr, mut node) in &mut tile_a.p0() {
        let active_row = !show_empty && pr.0 < vwin.materialized_rows();
        if active_row && node.height != Val::Px(cell_width) {
            node.grid_template_columns = RepeatedGridTrack::px(cols as u16, cell_width);
            node.height = Val::Px(cell_width);
        }
        node.display = if active_row {
            Display::Grid
        } else {
            Display::None
        };
    }

    let sel_border = ui_color(theme.search.highlight);
    let subtle_border = ui_color(theme.border.subtle);
    let hover_border = ui_color(theme.border.specular);
    let placeholder_bg = ui_color(theme.surface.raised.top);
    let ring_idle_bg = ui_color(theme.axes.label_backdrop);
    let ring_idle_border = ui_color(theme.ink.primary.with_alpha(0.55));
    let ring_sel_bg = ui_color(theme.search.highlight);
    let check_ink = ui_color(theme.ink.inverse);

    let mut thumb_box_sizes = std::collections::HashMap::<(usize, usize), Vec2>::new();
    let mut slot_in_visible_crop = std::collections::HashMap::<(usize, usize), bool>::new();
    let mut slot_crop_dist_sq = std::collections::HashMap::<(usize, usize), f32>::new();
    for (tb, computed, global_tf, mut bg) in &mut tile_a.p7() {
        let inv = computed.inverse_scale_factor();
        let s = computed.size() * inv;
        let inner = Vec2::new((s.x - 12.0).max(0.0), (s.y - 12.0).max(0.0));
        thumb_box_sizes.insert((tb.0, tb.1), inner);
        let (in_crop, dist_sq) = match visible_crop {
            Some(vis) if s.x > 1.0 && s.y > 1.0 => {
                let rect = Rect::from_center_size(global_tf.translation * inv, s);
                (
                    !rect.intersect(vis).is_empty(),
                    (rect.center() - vis.center()).length_squared(),
                )
            }
            _ => (true, 0.0),
        };
        slot_in_visible_crop.insert((tb.0, tb.1), in_crop);
        slot_crop_dist_sq.insert((tb.0, tb.1), dist_sq);
        let slot_bucket = if in_crop { zoomed_bucket } else { base_bucket };
        let has_ready_thumb = item_for_slot(tb.0, tb.1).is_some_and(|item| {
            tex_bank
                .best_thumbnail_for(&item.digest, slot_bucket)
                .0
                .is_some()
        });
        let needs_placeholder = skeleton_for_slot(tb.0, tb.1)
            || (item_for_slot(tb.0, tb.1).is_some() && !has_ready_thumb);
        bg.0 = if needs_placeholder {
            placeholder_bg
        } else {
            Color::NONE
        };
    }

    let sub_btn_hovered = |r: usize, c: usize| -> bool {
        preview_btn_q
            .iter()
            .any(|(b, i)| b.0 == r && b.1 == c && *i != Interaction::None)
            || open_btn_q
                .iter()
                .any(|(b, i)| b.0 == r && b.1 == c && *i != Interaction::None)
    };

    let mut needed_thumbs: Vec<(String, u32)> = Vec::new();
    let mut zoomed_candidates: Vec<(f32, usize, usize, String)> = Vec::new();
    const MAX_ZOOMED_TILE_ORIGINALS: usize = 6;
    let mut slot_hovered: Vec<(usize, usize, bool, bool)> = Vec::new();
    // Keep the focused digest for return to the grid. Its tooltip is drawn
    // above the whole window, so covered tiles must relinquish UI focus.
    let grid_active = !panel.preview_open();

    for (mut slot, mut node, mut border, mut focus, mut tip, interaction) in &mut tile_a.p1() {
        if skeleton_for_slot(slot.row, slot.col) {
            node.display = Display::Flex;
            slot.digest.clear();
            focus.active = false;
            node.border = UiRect::all(Val::Px(1.0));
            *border = BorderColor::all(subtle_border);
            tip.0.clear();
        } else if let Some(item) = item_for_slot(slot.row, slot.col) {
            let in_crop = slot_in_visible_crop
                .get(&(slot.row, slot.col))
                .copied()
                .unwrap_or(true);
            let slot_bucket = if in_crop { zoomed_bucket } else { base_bucket };
            node.display = Display::Flex;
            slot.digest = item.digest.clone();
            slot.bucket = slot_bucket;
            let selected = panel.review.selected.contains(&item.digest);
            let focused =
                grid_active && panel.review.focused_digest.as_deref() == Some(item.digest.as_str());
            let hovered = grid_active
                && (*interaction != Interaction::None || sub_btn_hovered(slot.row, slot.col));
            slot_hovered.push((slot.row, slot.col, hovered, focused));
            focus.active = focused;
            if selected {
                node.border = UiRect::all(Val::Px(2.0));
                *border = BorderColor::all(sel_border);
            } else {
                node.border = UiRect::all(Val::Px(1.0));
                *border = BorderColor::all(if hovered { hover_border } else { subtle_border });
            }
            if grid_active {
                let mut hover = format_tile_dims(
                    item.width,
                    item.height,
                    &item.format,
                    item.bytes,
                    cell_width,
                )
                .1;
                if sem {
                    if let Some(score) = &item.score {
                        let (match_label, delta_label) =
                            format_tile_match(score.match_score, score.delta, cell_width);
                        hover = format!("{hover} \u{00b7} {match_label} \u{00b7} {delta_label}");
                    }
                }
                tip.0 = hover;
            } else {
                tip.0.clear();
            }
        } else {
            node.display = Display::None;
            slot.digest.clear();
            focus.active = false;
            tip.0.clear();
        }
    }

    for (thumb, mut img, mut node) in &mut tile_a.p2() {
        if let Some(item) = item_for_slot(thumb.0, thumb.1) {
            let in_crop = slot_in_visible_crop
                .get(&(thumb.0, thumb.1))
                .copied()
                .unwrap_or(true);
            let slot_bucket = if in_crop { zoomed_bucket } else { base_bucket };
            let key = (item.digest.clone(), slot_bucket);
            let (ready_handle, needs_upgrade) =
                tex_bank.best_thumbnail_for(&item.digest, slot_bucket);
            if needs_upgrade && !tex_bank.failed_thumbnails.contains(&key) {
                needed_thumbs.push(key);
            }
            // When zoomed close to a >2048 px static image tile in 3D Discover,
            // automatically upgrade the visible tiles closest to the crop
            // center to their full native originals (pinned while in view,
            // LRU-evictable once away).
            let tile_phys_px = cell_width * scale_factor;
            if in_world_active
                && in_crop
                && tile_phys_px > 1024.0
                && !spatial_api::review_item_is_video(item)
                && item.width.max(item.height) > spatial_api::MAX_THUMBNAIL_SIDE
            {
                let dist_sq = slot_crop_dist_sq
                    .get(&(thumb.0, thumb.1))
                    .copied()
                    .unwrap_or(f32::INFINITY);
                zoomed_candidates.push((dist_sq, thumb.0, thumb.1, item.digest.clone()));
            }
            if let Some(handle) = ready_handle {
                if img.image != handle {
                    img.image = handle.clone();
                }
                let inner = thumb_box_sizes
                    .get(&(thumb.0, thumb.1))
                    .copied()
                    .filter(|s| s.x > 1.0 && s.y > 1.0)
                    .unwrap_or_else(|| Vec2::splat((cell_width - 16.0).max(1.0)));
                let aspect = super::image_aspect(
                    &handle,
                    Some(&tex_bank),
                    images.as_deref(),
                    item.width,
                    item.height,
                );
                let (fit_w, fit_h) =
                    super::math::contain_fit(inner.x.floor(), inner.y.floor(), aspect);
                node.display = Display::Flex;
                node.width = Val::Px(fit_w);
                node.height = Val::Px(fit_h);
                node.max_width = Val::Auto;
                node.max_height = Val::Auto;
                node.flex_shrink = 0.0;
            } else {
                if img.image != Handle::default() {
                    img.image = Handle::default();
                }
                node.display = Display::None;
            }
        } else {
            if img.image != Handle::default() {
                img.image = Handle::default();
            }
            node.display = Display::None;
        }
    }

    for (ring, mut node, mut bg, mut border) in &mut tile_a.p3() {
        if let Some(item) = item_for_slot(ring.0, ring.1) {
            node.display = Display::Flex;
            let selected = panel.review.selected.contains(&item.digest);
            if selected {
                bg.0 = ring_sel_bg;
                *border = BorderColor::all(ring_sel_bg);
            } else {
                bg.0 = ring_idle_bg;
                *border = BorderColor::all(ring_idle_border);
            }
        } else {
            node.display = Display::None;
        }
    }
    for (chk, mut node, mut img) in &mut tile_a.p4() {
        if let Some(item) = item_for_slot(chk.0, chk.1) {
            let selected = panel.review.selected.contains(&item.digest);
            node.display = display_if(selected);
            img.color = check_ink;
        } else {
            node.display = Display::None;
        }
    }
    for (acts, mut node) in &mut tile_a.p5() {
        let show = !show_skeletons
            && slot_hovered
                .iter()
                .find(|(r, c, ..)| *r == acts.0 && *c == acts.1)
                .is_some_and(|(_, _, hovered, focused)| *hovered || *focused);
        node.display = display_if(show);
    }

    let current_scope = panel.review.scope.clone();
    let failed_map = &panel.review.failed_digests;
    for (p, mut node) in &mut tile_a.p6() {
        let show = item_for_slot(p.0, p.1).is_some_and(|item| {
            p.2 < tile_pills(item, sem, current_scope.as_ref(), failed_map).len()
        });
        node.display = display_if(show);
    }

    zoomed_candidates.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    let mut zoomed_originals: std::collections::BTreeSet<String> =
        std::collections::BTreeSet::new();
    let mut request_originals: Vec<String> = Vec::new();
    for (_, _, _, digest) in zoomed_candidates {
        if zoomed_originals.len() >= MAX_ZOOMED_TILE_ORIGINALS {
            break;
        }
        if zoomed_originals.insert(digest.clone())
            && !tex_bank.originals.contains_key(&digest)
            && !tex_bank.original_status.contains_key(&digest)
        {
            request_originals.push(digest);
        }
    }

    if panel.zoomed_tile_digests != zoomed_originals {
        panel.zoomed_tile_digests = zoomed_originals;
    }
    for digest in request_originals {
        panel.push_action(DiscoveryUiAction::RequestOriginal { digest });
    }
    if !needed_thumbs.is_empty() {
        panel.push_action(DiscoveryUiAction::RequestThumbnails {
            requests: needed_thumbs,
        });
    }
}

fn tile_pills(
    item: &ReviewItem,
    sem: bool,
    current_scope: Option<&spatial_api::TargetRunRef>,
    failed_map: &std::collections::BTreeMap<String, String>,
) -> Vec<(LampTone, String)> {
    let mut out = Vec::new();
    if let Some(err) = failed_map.get(&item.digest) {
        out.push((LampTone::Error, err.clone()));
    }
    if sem {
        if let Some(score) = &item.score {
            if let Some(scope) = current_scope {
                if score.target.target_id != scope.target_id {
                    out.push((LampTone::Info, "Other target".to_owned()));
                } else if score.target.revision != scope.revision {
                    out.push((LampTone::Info, "Earlier target".to_owned()));
                }
            }
            let drift = score.match_floor.is_some_and(|fl| score.match_score < fl)
                || score.target_drift > std::f64::consts::FRAC_PI_2;
            if drift {
                out.push((LampTone::Warning, "Target drift".to_owned()));
            }
            if let Some(cos) = score.near_duplicate_cosine {
                out.push((LampTone::Info, format!("Near dup \u{00b7} cos {cos:.3}")));
            }
        }
    }
    if item.perceptual_duplicate {
        out.push((LampTone::Info, "Near dup \u{00b7} dHash".to_owned()));
    }
    out.truncate(MAX_PILLS_PER_TILE);
    out
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_tiles_b(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    in_world: Option<Res<DiscoverInWorld>>,
    pool_meta: Res<ReviewGridPoolMeta>,
    mut action_tips: Query<
        (&mut HoverTip, Option<&ReviewTilePreviewButton>),
        Or<(With<ReviewTilePreviewButton>, With<ReviewTileOpenButton>)>,
    >,
    mut preview_icons: Query<(&ReviewTilePreviewIcon, &mut ImageNode)>,
    mut tile_b: ParamSet<(
        Query<(&ReviewTilePillLamp, &mut StatusLamp)>,
        Query<(&ReviewTilePillText, &mut Text)>,
        Query<(&ReviewTileCaption, &mut Node, &mut BackgroundColor)>,
        Query<(&ReviewTileDimsText, &mut Text)>,
        Query<(&ReviewTileLine2Row, &mut Node)>,
        Query<(&ReviewTileMatchText, &mut Text, &mut MenuText)>,
        Query<(&ReviewTileDeltaText, &mut Text, &mut MenuText)>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Review {
        return;
    }

    let in_world_active = crate::discover_in_world_active(in_world.as_deref(), &pause);
    let sem = panel.semantic_active();
    let visible = panel.review.visible_indices(sem, panel.shared_filters());
    let show_empty = pool_meta.show_empty;
    let show_skeletons = pool_meta.show_skeletons;
    let vwin = &pool_meta.vwin;
    let cell_width = pool_meta.cell_width.max(120.0);
    let pool_rows = pool_meta.pool_rows.max(1);
    let cols = pool_meta.columns.max(1);
    let current_scope = panel.review.scope.clone();
    let failed_map = &panel.review.failed_digests;

    let item_for_slot = |slot_r: usize, slot_c: usize| -> Option<&ReviewItem> {
        if show_empty || show_skeletons {
            return None;
        }
        let vis_idx = pool_item_for_slot(vwin, cols, pool_rows, slot_r, slot_c, visible.len())?;
        let item_idx = *visible.get(vis_idx)?;
        panel.review.items.get(item_idx)
    };

    // The hidden row's children keep their old hit boxes until the next layout.
    for (mut tip, preview_btn) in &mut action_tips {
        if panel.preview_open() {
            if !tip.0.is_empty() {
                tip.0.clear();
            }
        } else {
            let wanted = match preview_btn {
                Some(btn) => {
                    if !in_world_active {
                        "Preview (I)"
                    } else if item_for_slot(btn.0, btn.1)
                        .is_some_and(|item| panel.world_cards.contains(&item.digest))
                    {
                        "Return to Discover"
                    } else {
                        "Show in world"
                    }
                }
                None => "Open in default app (O)",
            };
            if tip.0 != wanted {
                tip.0.clear();
                tip.0.push_str(wanted);
            }
        }
    }

    for (icon, mut image) in &mut preview_icons {
        let in_world = in_world_active
            && item_for_slot(icon.0, icon.1)
                .is_some_and(|item| panel.world_cards.contains(&item.digest));
        let handle = if in_world {
            HudIcon::Minimize.handle()
        } else {
            HudIcon::Expand.handle()
        };
        if image.image != handle {
            image.image = handle;
        }
    }

    for (p, mut lamp) in &mut tile_b.p0() {
        if let Some(item) = item_for_slot(p.0, p.1) {
            if let Some((tone, _)) =
                tile_pills(item, sem, current_scope.as_ref(), failed_map).get(p.2)
            {
                lamp.tone = *tone;
                lamp.lit = true;
            }
        }
    }
    for (p, mut text) in &mut tile_b.p1() {
        if let Some(item) = item_for_slot(p.0, p.1) {
            if let Some((_, label)) =
                tile_pills(item, sem, current_scope.as_ref(), failed_map).get(p.2)
            {
                if text.0 != *label {
                    text.0 = label.clone();
                }
            }
        }
    }

    for (_cap, mut node, mut bg) in &mut tile_b.p2() {
        node.display = Display::None;
        bg.0 = Color::NONE;
    }
    for (dims, mut text) in &mut tile_b.p3() {
        if let Some(item) = item_for_slot(dims.0, dims.1) {
            let (line1, _) = format_tile_dims(
                item.width,
                item.height,
                &item.format,
                item.bytes,
                cell_width,
            );
            if text.0 != line1 {
                text.0 = line1;
            }
        } else if !text.0.is_empty() {
            text.0.clear();
        }
    }
    for (_l2, mut node) in &mut tile_b.p4() {
        node.display = Display::None;
    }
    for (m, mut text, mut style) in &mut tile_b.p5() {
        if let Some(item) = item_for_slot(m.0, m.1) {
            if let Some(score) = &item.score {
                let (m_str, _) = format_tile_match(score.match_score, score.delta, cell_width);
                if text.0 != m_str {
                    text.0 = m_str;
                }
                let stale = current_scope.as_ref().is_some_and(|sc| *sc != score.target);
                style.ink = Some(if stale {
                    MenuInk::MUTED
                } else {
                    MenuInk::Readout
                });
            }
        }
    }
    for (d, mut text, mut style) in &mut tile_b.p6() {
        if let Some(item) = item_for_slot(d.0, d.1) {
            if let Some(score) = &item.score {
                let (_, d_str) = format_tile_match(score.match_score, score.delta, cell_width);
                if text.0 != d_str {
                    text.0 = d_str;
                }
                style.ink = Some(if score.delta >= 0.0 {
                    MenuInk::Ok
                } else {
                    MenuInk::MUTED
                });
            }
        }
    }
}

fn footer_shedding(
    panel: &Panel,
    theme: &HudTheme,
    fonts: Option<&HudFonts>,
    win_w: f32,
) -> (f32, bool, bool, f32, String) {
    let sem = panel.semantic_active();
    let counts = panel.review.counts(sem, panel.shared_filters());
    let summary = review_summary(counts);
    let bar_w = (win_w - 36.0 - 32.0).min(1608.0) - 22.0;
    let cta_w = if panel.compact {
        super::PRIMARY_CTA_WIDTH_COMPACT
    } else {
        super::PRIMARY_CTA_WIDTH_REGULAR
    };
    let discard_label = if panel.review.discard_armed_until.is_some() {
        format!("Confirm discard {}", counts.total)
    } else {
        "Discard all".to_owned()
    };
    let discard_w =
        measure_text_width_with_fonts(&discard_label, TextRole::Control, theme, fonts) + 22.0;
    let summary_text = panel
        .review
        .commit_error
        .clone()
        .unwrap_or_else(|| summary.full_text());
    let summary_w =
        measure_text_width_with_fonts(&summary_text, TextRole::Body, theme, fonts) + 12.0;
    let sel_keys_w = 136.0_f32;
    let save_to_lbl_w = 56.0_f32;

    let mut picker_w = 240.0_f32;
    let mut show_sel_keys = true;
    let mut show_save_to = true;
    let needed = |pw: f32, sk: bool, st: bool| -> f32 {
        cta_w
            + discard_w
            + summary_w
            + pw
            + if sk { sel_keys_w } else { 0.0 }
            + if st { save_to_lbl_w } else { 0.0 }
            + 56.0
    };
    if needed(picker_w, show_sel_keys, show_save_to) > bar_w {
        picker_w = 132.0;
    }
    if needed(picker_w, show_sel_keys, show_save_to) > bar_w {
        show_sel_keys = false;
    }
    if needed(picker_w, show_sel_keys, show_save_to) > bar_w {
        show_save_to = false;
    }
    if needed(picker_w, show_sel_keys, show_save_to) > bar_w {
        picker_w = 72.0;
    }
    (picker_w, show_sel_keys, show_save_to, cta_w, discard_label)
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(crate) fn sync_footer_dest(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    in_world: Option<Res<DiscoverInWorld>>,
    theme: Res<HudTheme>,
    fonts: Option<Res<HudFonts>>,
    mut combo_state: ResMut<DiscoverComboState>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut dest_q: ParamSet<(
        Query<&mut Node, With<ReviewFooterSet>>,
        Query<&mut Node, With<ReviewFooterSaveToLabel>>,
        Query<(&mut Node, &mut HoverTip), With<ReviewDestComboButton>>,
        Query<&mut Text, With<ReviewDestComboLabel>>,
        Query<(&mut Node, &mut HudSegmented), With<ReviewDestTwoTrack>>,
        Query<(&ReviewDestTwoLabel, &mut Text)>,
        Query<(&mut Node, &mut HoverTip), With<ReviewDestSingleRow>>,
        Query<&mut Text, With<ReviewDestSingleLabel>>,
    )>,
    mut initialized: Local<bool>,
    mut was_shown: Local<bool>,
) {
    let show_ws = pause.discovering() && panel.workspace == DiscoveryWorkspace::Review;
    if !show_ws {
        let needs_hide = !*initialized || *was_shown;
        *initialized = true;
        *was_shown = false;
        if needs_hide {
            for mut node in &mut dest_q.p0() {
                crate::set_field(&mut node, |node| &mut node.display, Display::None);
            }
        }
        return;
    }
    *initialized = true;
    *was_shown = true;
    for mut node in &mut dest_q.p0() {
        crate::set_field(&mut node, |node| &mut node.display, Display::Flex);
    }

    let dests = &panel.pools.destinations;
    let form = choice_form(dests.len(), false);
    let selected_dest = panel.review.selected_destination(dests).unwrap_or_default();
    if form == ChoiceForm::Combobox {
        combo_state.destination = Some(build_destination_combo_choices(&panel));
    } else {
        combo_state.destination = None;
    }

    let win_w = crate::interface_window_width(&windows, in_world.as_deref(), &pause);
    let (picker_w, _show_sel, show_save_to, _cta_w, _disc_lbl) =
        footer_shedding(&panel, &theme, fonts.as_deref(), win_w);

    for mut n in &mut dest_q.p1() {
        n.display = display_if(show_save_to && !dests.is_empty());
    }
    let (ell_dest, _) = ellipsize_for_fonts(
        &selected_dest,
        (picker_w - 36.0).max(36.0),
        TextRole::Control,
        &theme,
        fonts.as_deref(),
        EllipsisMode::Middle,
    );
    for (mut n, mut tip) in &mut dest_q.p2() {
        n.display = display_if(form == ChoiceForm::Combobox);
        n.width = Val::Px(picker_w);
        tip.0 = format!("Save to: {selected_dest}");
    }
    for mut t in &mut dest_q.p3() {
        if t.0 != ell_dest {
            t.0 = ell_dest.clone();
        }
    }
    for (mut n, mut seg) in &mut dest_q.p4() {
        n.display = display_if(form == ChoiceForm::Toggle);
        seg.selected = dests.iter().position(|d| *d == selected_dest).unwrap_or(0);
    }
    for (lbl, mut t) in &mut dest_q.p5() {
        if let Some(d) = dests.get(lbl.0) {
            let leaf = destination_leaf(d);
            let (shown, _) = ellipsize_for_fonts(
                leaf,
                (picker_w * 0.5).max(48.0),
                TextRole::Control,
                &theme,
                fonts.as_deref(),
                EllipsisMode::Middle,
            );
            if t.0 != shown {
                t.0 = shown;
            }
        }
    }
    for (mut n, mut tip) in &mut dest_q.p6() {
        n.display = display_if(matches!(form, ChoiceForm::Checkbox { .. }));
        tip.0 = selected_dest.clone();
    }
    for mut t in &mut dest_q.p7() {
        if t.0 != ell_dest {
            t.0 = ell_dest.clone();
        }
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_footer_summary(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    in_world: Option<Res<DiscoverInWorld>>,
    theme: Res<HudTheme>,
    fonts: Option<Res<HudFonts>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut summary_q: ParamSet<(
        Query<&mut Node, With<ReviewDestEmptyWell>>,
        Query<(&mut Node, &mut Text), With<ReviewFooterSelectedText>>,
        Query<(&mut Node, &mut Text), With<ReviewFooterDiscardText>>,
        Query<(&mut Node, &mut Text, &mut MenuText), With<ReviewFooterHintText>>,
        Query<&mut Node, With<ReviewFooterSelKeysGroup>>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Review {
        return;
    }
    let sem = panel.semantic_active();
    let counts = panel.review.counts(sem, panel.shared_filters());
    let summary = review_summary(counts);
    let form = choice_form(panel.pools.destinations.len(), false);
    let win_w = crate::interface_window_width(&windows, in_world.as_deref(), &pause);
    let (_, show_sel_keys, _, _, _) = footer_shedding(&panel, &theme, fonts.as_deref(), win_w);

    for mut n in &mut summary_q.p0() {
        n.display = display_if(form == ChoiceForm::Unavailable);
    }
    if let Some(err) = &panel.review.commit_error {
        for (mut n, _) in &mut summary_q.p1() {
            n.display = Display::None;
        }
        for (mut n, _) in &mut summary_q.p2() {
            n.display = Display::None;
        }
        for (mut n, mut t, mut style) in &mut summary_q.p3() {
            n.display = Display::Flex;
            if t.0 != *err {
                t.0 = err.clone();
            }
            style.ink = Some(MenuInk::Error);
        }
    } else {
        match summary {
            ReviewSummary::Hint(hint) => {
                for (mut n, _) in &mut summary_q.p1() {
                    n.display = Display::None;
                }
                for (mut n, _) in &mut summary_q.p2() {
                    n.display = Display::None;
                }
                for (mut n, mut t, mut style) in &mut summary_q.p3() {
                    n.display = Display::Flex;
                    if t.0 != hint {
                        t.0 = hint.clone();
                    }
                    style.ink = Some(MenuInk::SECONDARY);
                }
            }
            ReviewSummary::Counts { selected, discard } => {
                for (mut n, mut t) in &mut summary_q.p1() {
                    n.display = Display::Flex;
                    if t.0 != selected {
                        t.0 = selected.clone();
                    }
                }
                let disc_full = format!("\u{00b7} {discard}");
                for (mut n, mut t) in &mut summary_q.p2() {
                    n.display = Display::Flex;
                    if t.0 != disc_full {
                        t.0 = disc_full.clone();
                    }
                }
                for (mut n, ..) in &mut summary_q.p3() {
                    n.display = Display::None;
                }
            }
        }
    }
    for mut n in &mut summary_q.p4() {
        n.display = display_if(show_sel_keys);
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_footer_keys(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    in_world: Option<Res<DiscoverInWorld>>,
    theme: Res<HudTheme>,
    fonts: Option<Res<HudFonts>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut keys_q: ParamSet<(
        Query<&mut HudKey, With<ReviewFooterSelectAllButton>>,
        Query<&mut HudKey, With<ReviewFooterClearButton>>,
        Query<&mut HudKey, With<ReviewFooterDiscardAllButton>>,
        Query<&mut Text, With<ReviewFooterDiscardAllLabel>>,
        Query<(&mut Node, &mut HudKey), With<ReviewFooterPrimaryButton>>,
        Query<&mut Text, With<ReviewFooterPrimaryLabel>>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Review {
        return;
    }
    let sem = panel.semantic_active();
    let counts = panel.review.counts(sem, panel.shared_filters());
    let dests = &panel.pools.destinations;
    let win_w = crate::interface_window_width(&windows, in_world.as_deref(), &pause);
    let (_, _, _, cta_w, discard_label) = footer_shedding(&panel, &theme, fonts.as_deref(), win_w);

    for mut k in &mut keys_q.p0() {
        k.disabled = counts.total == 0 || panel.review.committing;
    }
    for mut k in &mut keys_q.p1() {
        k.disabled = counts.selected == 0 || panel.review.committing;
    }
    let armed = panel.review.discard_armed_until.is_some();
    for mut k in &mut keys_q.p2() {
        k.disabled = counts.total == 0 || panel.review.committing;
        k.selected = armed;
        k.accent = HudAccent::Hardware;
    }
    for mut t in &mut keys_q.p3() {
        if t.0 != discard_label {
            t.0 = discard_label.clone();
        }
    }

    let current_dest = panel.review.selected_destination(dests);
    let failed_n = panel.review.failed_digests.len();
    let (cta_text, cta_disabled) = if panel.review.committing {
        ("Saving\u{2026}".to_owned(), true)
    } else if panel
        .review
        .can_replay_retry(panel.offer.batch_commit, current_dest.as_deref())
    {
        (format!("Retry {failed_n}"), dests.is_empty())
    } else if panel.review.fallback_confirm_until.is_some() {
        let disc = counts.total.saturating_sub(counts.selected);
        (
            format!("Confirm: save {}, discard {disc}", counts.selected),
            counts.selected == 0 || dests.is_empty(),
        )
    } else {
        (
            format!("Save {} selected", counts.selected),
            counts.selected == 0 || dests.is_empty(),
        )
    };
    for (mut n, mut k) in &mut keys_q.p4() {
        n.width = Val::Px(cta_w);
        k.disabled = cta_disabled;
    }
    for mut t in &mut keys_q.p5() {
        if t.0 != cta_text {
            t.0 = cta_text.clone();
        }
    }
}
