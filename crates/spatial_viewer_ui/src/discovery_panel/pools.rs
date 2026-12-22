//! Pools & Search workspace: Crawl pools tray (with shared `SourcesForm`
//! `Add pool` drawer, saved pools + catalog-derived pools, inline E8 per-pool
//! progress), Search-for tray (debounced live preview + resolved URLs),
//! always-present Run tray (Doto count, 3 `DotMatrix::meter` bars, 24-cell
//! read-only `Latest staged` strip), and Pools action bar.

use bevy::prelude::*;
use bevy::ui::RelativeCursorPosition;
use spatial_api::{
    format_image_short_side, format_megapixels, format_video_resolution, fraction_for_f64_stops,
    fraction_for_u32_stops, stop_f64_from_fraction, stop_u32_from_fraction, CrawlBudget, CrawlPool,
    PoolEnd, PoolProgress, PoolRow, DEFAULT_MIN_MEGAPIXELS, DEFAULT_MIN_SHORT_SIDE,
    DEFAULT_MIN_VIDEO_SHORT_SIDE, IMAGE_SHORT_SIDE_STOPS, MIN_MEGAPIXELS_STOPS,
    VIDEO_RESOLUTION_STOPS,
};

use super::state::{
    DiscoverUiPointer, DiscoveryFilters, DiscoveryUiAction, DiscoveryWorkspace, Panel, PreviewKey,
    PreviewTextureBank,
};
use crate::ellipsize::{ellipsize_for_fonts, EllipsisMode};
use crate::hover_tip::HoverTip;
use crate::hud_style::{
    Chassis, DotMatrix, EngravedLabel, HudAccent, HudFonts, HudIcon, HudKey, HudTheme, HudToggle,
    LabelInk, LampAnimation, LampTone, StatusLamp, TextRole,
};
use crate::menu_style::{
    key_node, slider_drag_fraction, spawn_key, spawn_labeled_slider, spawn_menu_body, spawn_tray,
    ActiveMenuSlider, FocusRing, MenuInk, MenuSlider, MenuText, SMALL_KEY_HEIGHT, TOGGLE_SIZE,
};
use crate::set;
use crate::sources_panel::{self, FormPurpose, SourcesForm};
use crate::text_entry::{TextEntry, TextEntryBox, TextEntryTarget};
use crate::text_field_view::{spawn_text_field_viewport_with_extra, TextFieldBinding};
use crate::{display_if, PauseMenuState, PauseScreen};

/// Pooled capacity for the read-only Latest staged strip (§7.3).
pub const LATEST_STAGED_CAP: usize = 24;
/// Debounce duration for `discovery_preview` (§7.2).
pub const PREVIEW_DEBOUNCE_SECS: f64 = 0.40;
const POOLS_EMPTY_HINT: &str =
    "No pools yet. Describe one above: a gallery or search page to fetch images or videos from.";

// ---------------------------------------------------------------------------
// Markers
// ---------------------------------------------------------------------------

#[derive(Component)]
pub struct PoolsWorkspaceRoot;

#[derive(Component)]
pub struct PoolsLeftCol;

#[derive(Component)]
pub struct PoolsRightCol;

#[derive(Component)]
pub struct PoolsTrayRoot;

#[derive(Component)]
pub struct PoolsAddToggleButton;

#[derive(Component)]
pub struct PoolsAddToggleLabel;

#[derive(Component)]
pub struct PoolsAddDrawer;

#[derive(Component)]
pub struct PoolsSavedList;

#[derive(Component)]
pub struct PoolsSavedEmptyHint;

#[derive(Component)]
pub struct PoolsCatalogHeading;

#[derive(Component)]
pub struct PoolsCatalogList;

#[derive(Component)]
pub struct PoolsCatalogFootnote;

#[derive(Component)]
pub struct PoolRowNode {
    pub from_catalog: bool,
    pub index: usize,
}

#[derive(Component)]
pub struct PoolRowToggle {
    pub from_catalog: bool,
    pub index: usize,
}

#[derive(Component)]
pub struct PoolRowLabel {
    pub from_catalog: bool,
    pub index: usize,
}

#[derive(Component)]
pub struct PoolRowProgress {
    pub from_catalog: bool,
    pub index: usize,
}

#[derive(Component)]
pub struct PoolRowIdentity {
    pub from_catalog: bool,
    pub index: usize,
}

#[derive(Component)]
pub struct PoolRowSummary {
    pub from_catalog: bool,
    pub index: usize,
}

#[derive(Component)]
pub struct PoolRowLiveLamp {
    pub from_catalog: bool,
    pub index: usize,
}

#[derive(Component)]
pub struct PoolRowRemoveButton(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolsSharedFilterKind {
    ImageShortSide,
    ImageMegapixels,
    VideoResolution,
}

#[derive(Component)]
pub struct PoolsSharedFiltersTrack;

#[derive(Component)]
pub struct PoolsSharedFilterSlider {
    pub kind: PoolsSharedFilterKind,
}

#[derive(Component)]
pub struct PoolsSharedFilterValue {
    pub kind: PoolsSharedFilterKind,
}

#[derive(Component)]
pub struct PoolsSharedFilterFill {
    pub kind: PoolsSharedFilterKind,
}

#[derive(Component)]
pub struct SearchTrayRoot;

#[derive(Component)]
pub struct SearchQueryWell;

#[derive(Component)]
pub struct SearchQueryText;

#[derive(Component)]
pub struct SearchQueryPlaceholder;

#[derive(Component)]
pub struct SearchPreviewLead;

#[derive(Component)]
pub struct SearchPreviewUrlsWell;

#[derive(Component)]
pub struct SearchPreviewUrlsText;

#[derive(Component)]
pub struct RunTrayRoot;

#[derive(Component)]
pub struct RunStatusLamp;

#[derive(Component)]
pub struct RunHeading;

#[derive(Component)]
pub struct RunElapsedText;

#[derive(Component)]
pub struct RunStagedBigCount;

#[derive(Component)]
pub struct RunMeter(pub usize);

#[derive(Component)]
pub struct RunMeterReadout(pub usize);

#[derive(Component)]
pub struct RunMessageText;

#[derive(Component)]
pub struct RunLatestSection;

#[derive(Component)]
pub struct RunLatestStrip;

#[derive(Component)]
pub struct RunLatestEmptyHint;

#[derive(Component)]
pub struct RunLatestCell(pub usize);

#[derive(Component)]
pub struct RunLatestCellImage(pub usize);

// Footer markers
#[derive(Component)]
pub struct PoolsFooterSet;

#[derive(Component)]
pub struct PoolsFooterSummary;

#[derive(Component)]
pub struct PoolsFooterRankRow;

#[derive(Component)]
pub struct PoolsFooterRankToggle;

#[derive(Component)]
pub struct PoolsFooterCancelButton;

#[derive(Component)]
pub struct PoolsFooterCancelLabel;

#[derive(Component)]
pub struct PoolsFooterAgainButton;

#[derive(Component)]
pub struct PoolsFooterPrimaryButton;

#[derive(Component)]
pub struct PoolsFooterPrimaryLabel;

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
            flex_direction: FlexDirection::Row,
            ..default()
        },
        ScrollPosition::default(),
        PoolsWorkspaceRoot,
    ))
    .with_children(|ws| {
        // Left column: Crawl pools tray (flex 1.25 regular; top in compact).
        ws.spawn((
            Node {
                flex_grow: 1.25,
                flex_basis: Val::Px(0.0),
                min_width: Val::Px(0.0),
                height: Val::Percent(100.0),
                min_height: Val::Px(0.0),
                flex_direction: FlexDirection::Column,
                ..default()
            },
            PoolsLeftCol,
        ))
        .with_children(|left| {
            spawn_menu_body(left, PauseScreen::Discover, |scroll| {
                spawn_pools_tray(scroll);
            });
        });

        // Right column: Search for + Run tray (flex 1, max 560 px regular; below in compact).
        ws.spawn((
            Node {
                flex_grow: 1.0,
                flex_basis: Val::Px(0.0),
                max_width: Val::Px(560.0),
                min_width: Val::Px(0.0),
                height: Val::Percent(100.0),
                min_height: Val::Px(0.0),
                flex_direction: FlexDirection::Column,
                ..default()
            },
            PoolsRightCol,
        ))
        .with_children(|right| {
            spawn_menu_body(right, PauseScreen::Discover, |scroll| {
                spawn_search_tray(scroll);
                spawn_run_tray(scroll);
            });
        });
    });
}

fn spawn_pools_tray(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn((
            Node {
                width: Val::Percent(100.0),
                flex_grow: 1.0,
                flex_direction: FlexDirection::Column,
                padding: UiRect::all(Val::Px(12.0)),
                row_gap: Val::Px(8.0),
                ..default()
            },
            Chassis::tray(),
            PoolsTrayRoot,
        ))
        .with_children(|tray| {
            // Header row: CRAWL POOLS + plain raised Add pool / Close key (hidden at 0 pools).
            tray.spawn(Node {
                width: Val::Percent(100.0),
                align_items: AlignItems::Center,
                justify_content: JustifyContent::SpaceBetween,
                column_gap: Val::Px(8.0),
                ..default()
            })
            .with_children(|head| {
                head.spawn(EngravedLabel::new("Crawl pools").with_ink(LabelInk::Header));
                spawn_key(
                    head,
                    HudKey::raised(),
                    Node {
                        height: Val::Px(SMALL_KEY_HEIGHT),
                        padding: UiRect::horizontal(Val::Px(10.0)),
                        ..key_node()
                    },
                    (PoolsAddToggleButton, FocusRing::default()),
                    (Text::new("Add pool"), PoolsAddToggleLabel),
                );
            });

            // Shared minimum-quality filter sliders applied to every pool and catalog source.
            tray.spawn((
                Node {
                    width: Val::Percent(100.0),
                    align_items: AlignItems::FlexStart,
                    column_gap: Val::Px(20.0),
                    flex_wrap: FlexWrap::Wrap,
                    row_gap: Val::Px(8.0),
                    ..default()
                },
                PoolsSharedFiltersTrack,
            ))
            .with_children(|shared| {
                spawn_shared_filter_slider(
                    shared,
                    PoolsSharedFilterKind::ImageShortSide,
                    "Image short side",
                    format_image_short_side(DEFAULT_MIN_SHORT_SIDE),
                    "Shared minimum image short side (Off–6144 px) for every pool and catalog source. Locked while a search is running.",
                );
                spawn_shared_filter_slider(
                    shared,
                    PoolsSharedFilterKind::ImageMegapixels,
                    "Image megapixels",
                    format_megapixels(DEFAULT_MIN_MEGAPIXELS),
                    "Shared minimum image megapixels (Off–50 MP) for every pool and catalog source. Locked while a search is running.",
                );
                spawn_shared_filter_slider(
                    shared,
                    PoolsSharedFilterKind::VideoResolution,
                    "Video resolution",
                    format_video_resolution(DEFAULT_MIN_VIDEO_SHORT_SIDE),
                    "Shared minimum video resolution (Off–16K) for every pool and catalog source. Locked while a search is running.",
                );
            });

            // Shared SourcesForm Add-pool drawer (`FormPurpose::Discovery`, §7.1).
            // Uses a plain panel surface (not `Chassis::well()`) so the nested sunken
            // text inputs keep a crisp contrasting border.
            tray.spawn((
                Node {
                    display: Display::None,
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Column,
                    padding: UiRect::all(Val::Px(12.0)),
                    row_gap: Val::Px(7.0),
                    ..default()
                },
                Chassis::panel()
                    .with_chamfer(None)
                    .with_glow(false)
                    .with_radius(10.0),
                PoolsAddDrawer,
            ))
            .with_children(|drawer| {
                sources_panel::spawn_form(drawer, "Add pool");
            });

            // Saved pools list (lazily populated pool rows).
            tray.spawn((
                Node {
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(6.0),
                    ..default()
                },
                PoolsSavedList,
            ));
            tray.spawn((
                Text::new(POOLS_EMPTY_HINT),
                MenuText::body(MenuInk::MUTED),
                PoolsSavedEmptyHint,
            ));

            // FROM THIS CATALOG section.
            tray.spawn((
                EngravedLabel::new("From this catalog").with_ink(LabelInk::Muted),
                Node {
                    display: Display::None,
                    margin: UiRect::top(Val::Px(6.0)),
                    ..default()
                },
                PoolsCatalogHeading,
            ));
            tray.spawn((
                Node {
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(6.0),
                    ..default()
                },
                PoolsCatalogList,
            ));
            tray.spawn((
                Text::new(
                    "Enable a source to include it in a search. Shared quality filters apply; edit sources in Sources.",
                ),
                MenuText::body(MenuInk::MUTED),
                Node {
                    display: Display::None,
                    ..default()
                },
                PoolsCatalogFootnote,
            ));
        });
}

fn spawn_shared_filter_slider(
    parent: &mut ChildSpawnerCommands,
    kind: PoolsSharedFilterKind,
    label: &str,
    initial_value: String,
    tooltip: &'static str,
) {
    parent
        .spawn((
            Node {
                flex_grow: 1.0,
                flex_shrink: 1.0,
                flex_basis: Val::Px(156.0),
                min_width: Val::Px(156.0),
                ..default()
            },
            HoverTip::new(tooltip),
        ))
        .with_children(|slot| {
            spawn_labeled_slider(
                slot,
                (
                    Text::new(label),
                    MenuText::new(TextRole::Control, MenuInk::SECONDARY),
                ),
                (
                    Text::new(initial_value),
                    MenuText::new(TextRole::Label, MenuInk::Readout),
                    PoolsSharedFilterValue { kind },
                ),
                PoolsSharedFilterSlider { kind },
                PoolsSharedFilterFill { kind },
            );
        });
}

fn spawn_pool_row(parent: &mut ChildSpawnerCommands, from_catalog: bool, index: usize) {
    parent
        .spawn((
            Node {
                display: Display::None,
                width: Val::Percent(100.0),
                min_height: Val::Px(44.0),
                padding: UiRect::new(Val::Px(12.0), Val::Px(6.0), Val::Px(6.0), Val::Px(6.0)),
                align_items: AlignItems::Center,
                column_gap: Val::Px(10.0),
                ..default()
            },
            Chassis::well(),
            PoolRowNode {
                from_catalog,
                index,
            },
        ))
        .with_children(|row| {
            row.spawn((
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
                PoolRowToggle {
                    from_catalog,
                    index,
                },
            ));
            row.spawn(Node {
                flex_grow: 1.0,
                min_width: Val::Px(0.0),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(3.0),
                ..default()
            })
            .with_children(|txt| {
                // Line 1: label + inline per-pool progress.
                txt.spawn(Node {
                    width: Val::Percent(100.0),
                    min_width: Val::Px(0.0),
                    align_items: AlignItems::Baseline,
                    column_gap: Val::Px(8.0),
                    overflow: Overflow::clip(),
                    ..default()
                })
                .with_children(|l1| {
                    l1.spawn((
                        Text::default(),
                        TextLayout::new_with_no_wrap(),
                        MenuText::body(MenuInk::PRIMARY),
                        Node {
                            flex_shrink: 1.0,
                            min_width: Val::Px(0.0),
                            overflow: Overflow::clip(),
                            ..default()
                        },
                        PoolRowLabel {
                            from_catalog,
                            index,
                        },
                    ));
                    l1.spawn((
                        Text::default(),
                        TextLayout::new_with_no_wrap(),
                        MenuText::new(TextRole::Label, MenuInk::Readout),
                        Node {
                            display: Display::None,
                            flex_shrink: 0.0,
                            ..default()
                        },
                        PoolRowProgress {
                            from_catalog,
                            index,
                        },
                    ));
                });
                // Line 2: display_identity (mono, middle-ellipsized + HoverTip).
                txt.spawn((
                    Text::default(),
                    TextLayout::new_with_no_wrap(),
                    MenuText::new(TextRole::Label, MenuInk::MUTED),
                    Node {
                        width: Val::Percent(100.0),
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    HoverTip::default(),
                    PoolRowIdentity {
                        from_catalog,
                        index,
                    },
                ));
                // Line 3: summary or disabled_reason warning.
                txt.spawn((
                    Text::default(),
                    TextLayout::new_with_no_wrap(),
                    MenuText::new(TextRole::Control, MenuInk::MUTED),
                    Node {
                        width: Val::Percent(100.0),
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    HoverTip::default(),
                    PoolRowSummary {
                        from_catalog,
                        index,
                    },
                ));
            });

            // Active live lamp while pool is crawling.
            row.spawn((
                Node {
                    display: Display::None,
                    width: Val::Px(5.0),
                    height: Val::Px(5.0),
                    flex_shrink: 0.0,
                    ..default()
                },
                StatusLamp {
                    tone: LampTone::Live,
                    lit: true,
                },
                LampAnimation::LivePulse,
                PoolRowLiveLamp {
                    from_catalog,
                    index,
                },
            ));

            // Remove `×` for user-saved pools only (catalog-derived rows have no `×`, §7.1).
            if !from_catalog {
                spawn_key(
                    row,
                    HudKey::raised(),
                    Node {
                        width: Val::Px(SMALL_KEY_HEIGHT),
                        height: Val::Px(SMALL_KEY_HEIGHT),
                        padding: UiRect::ZERO,
                        ..key_node()
                    },
                    (PoolRowRemoveButton(index), HoverTip::new("Remove pool")),
                    Text::new("\u{00d7}"),
                );
            }
        });
}

fn spawn_search_tray(parent: &mut ChildSpawnerCommands) {
    spawn_tray(parent, Some("Search for"))
        .insert(SearchTrayRoot)
        .with_children(|tray| {
            // Query text field (`TextEntryTarget::DiscoveryQuery`).
            tray.spawn((
                Button,
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(30.0),
                    padding: UiRect::horizontal(Val::Px(10.0)),
                    column_gap: Val::Px(6.0),
                    align_items: AlignItems::Center,
                    overflow: Overflow::clip(),
                    ..default()
                },
                Chassis::well(),
                TextEntryBox(TextEntryTarget::DiscoveryQuery),
                FocusRing::default(),
                SearchQueryWell,
            ))
            .with_children(|well| {
                well.spawn((
                    ImageNode::new(HudIcon::Search.handle()),
                    Node {
                        width: Val::Px(14.0),
                        height: Val::Px(14.0),
                        flex_shrink: 0.0,
                        ..default()
                    },
                ));
                spawn_text_field_viewport_with_extra(
                    well,
                    TextFieldBinding::Entry(TextEntryTarget::DiscoveryQuery),
                    (
                        Text::default(),
                        MenuText::body(MenuInk::PRIMARY),
                        SearchQueryText,
                    ),
                    |vp| {
                        vp.spawn((
                            Text::new("Search terms, used by pools with {query}"),
                            TextLayout::new_with_no_wrap(),
                            MenuText::body(MenuInk::MUTED),
                            Node {
                                position_type: PositionType::Absolute,
                                left: Val::Px(0.0),
                                ..default()
                            },
                            SearchQueryPlaceholder,
                        ));
                    },
                );
            });

            // Live preview lead + resolved URLs well.
            tray.spawn((
                Text::new("Enable a pool to see what a search will fetch."),
                MenuText::body(MenuInk::MUTED),
                SearchPreviewLead,
            ));
            tray.spawn((
                Node {
                    display: Display::None,
                    width: Val::Percent(100.0),
                    max_height: Val::Px(76.0),
                    padding: UiRect::axes(Val::Px(10.0), Val::Px(6.0)),
                    overflow: Overflow::clip(),
                    ..default()
                },
                Chassis::well(),
                SearchPreviewUrlsWell,
            ))
            .with_child((
                Text::default(),
                MenuText::new(TextRole::Label, MenuInk::MUTED),
                SearchPreviewUrlsText,
            ));
        });
}

fn spawn_run_tray(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn((
            Node {
                width: Val::Percent(100.0),
                flex_grow: 1.0,
                flex_direction: FlexDirection::Column,
                padding: UiRect::all(Val::Px(12.0)),
                row_gap: Val::Px(8.0),
                ..default()
            },
            Chassis::tray(),
            RunTrayRoot,
        ))
        .with_children(|tray| {
            // Heading row: lamp + BUDGET/SEARCHING/SEARCH FINISHED/SEARCH CANCELLED + elapsed.
            tray.spawn(Node {
                width: Val::Percent(100.0),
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
                        tone: LampTone::Hardware,
                        lit: false,
                    },
                    LampAnimation::Static,
                    RunStatusLamp,
                ));
                head.spawn((
                    EngravedLabel::new("Budget").with_ink(LabelInk::Header),
                    Node {
                        flex_grow: 1.0,
                        ..default()
                    },
                    RunHeading,
                ));
                head.spawn((
                    Text::new("0s / 120s"),
                    TextLayout::new_with_no_wrap(),
                    MenuText::new(TextRole::Mono, MenuInk::MUTED),
                    RunElapsedText,
                ));
            });

            // Stats row: Doto staged count left + 3 DotMatrix::meter bars right.
            tray.spawn(Node {
                width: Val::Percent(100.0),
                align_items: AlignItems::Center,
                column_gap: Val::Px(16.0),
                ..default()
            })
            .with_children(|stats| {
                stats
                    .spawn(Node {
                        min_width: Val::Px(96.0),
                        flex_shrink: 0.0,
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(4.0),
                        ..default()
                    })
                    .with_children(|big| {
                        big.spawn((
                            Text::new("0"),
                            MenuText::new(TextRole::Display, MenuInk::Readout),
                            RunStagedBigCount,
                        ));
                        big.spawn((
                            Text::new("staged for review"),
                            MenuText::new(TextRole::Control, MenuInk::SECONDARY),
                        ));
                    });

                stats
                    .spawn(Node {
                        flex_grow: 1.0,
                        min_width: Val::Px(0.0),
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(7.0),
                        ..default()
                    })
                    .with_children(|bars| {
                        for (idx, label) in ["Pages", "Candidates", "Downloaded"].into_iter().enumerate() {
                            bars.spawn(Node {
                                width: Val::Percent(100.0),
                                align_items: AlignItems::Center,
                                column_gap: Val::Px(8.0),
                                ..default()
                            })
                            .with_children(|row| {
                                row.spawn((
                                    Text::new(label),
                                    MenuText::new(TextRole::Control, MenuInk::SECONDARY),
                                    Node {
                                        width: Val::Px(84.0),
                                        flex_shrink: 0.0,
                                        ..default()
                                    },
                                ));
                                row.spawn((
                                    Node {
                                        flex_grow: 1.0,
                                        min_width: Val::Px(40.0),
                                        height: Val::Px(16.0),
                                        ..default()
                                    },
                                    DotMatrix::meter(0.0),
                                    RunMeter(idx),
                                ));
                                row.spawn((
                                    Text::new("0 / 0"),
                                    TextLayout::new_with_no_wrap(),
                                    MenuText::new(TextRole::Mono, MenuInk::Readout),
                                    Node {
                                        width: Val::Px(104.0),
                                        justify_content: JustifyContent::FlexEnd,
                                        flex_shrink: 0.0,
                                        ..default()
                                    },
                                    RunMeterReadout(idx),
                                ));
                            });
                        }
                    });
            });

            // Message + skipped line.
            tray.spawn((
                Text::new("Nothing running."),
                MenuText::body(MenuInk::SECONDARY),
                RunMessageText,
            ));

            // Regular-width read-only Latest staged 24-cell strip (click goes to Review, §7.3).
            tray.spawn((
                Button,
                Node {
                    flex_grow: 1.0,
                    min_height: Val::Px(0.0),
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(6.0),
                    margin: UiRect::top(Val::Px(4.0)),
                    ..default()
                },
                HoverTip::new("Go to Review"),
                RunLatestSection,
            ))
            .with_children(|latest| {
                latest.spawn(EngravedLabel::new("Latest staged").with_ink(LabelInk::Muted));
                latest.spawn((
                    Text::new("Nothing staged yet."),
                    MenuText::body(MenuInk::MUTED),
                    RunLatestEmptyHint,
                ));
                latest
                    .spawn((
                        Node {
                            width: Val::Percent(100.0),
                            flex_wrap: FlexWrap::Wrap,
                            column_gap: Val::Px(6.0),
                            row_gap: Val::Px(6.0),
                            overflow: Overflow::clip(),
                            ..default()
                        },
                        RunLatestStrip,
                    ))
                    .with_children(|strip| {
                        for i in 0..LATEST_STAGED_CAP {
                            strip
                                .spawn((
                                    Node {
                                        display: Display::None,
                                        width: Val::Px(72.0),
                                        height: Val::Px(72.0),
                                        padding: Val::Px(4.0).all(),
                                        justify_content: JustifyContent::Center,
                                        align_items: AlignItems::Center,
                                        overflow: Overflow::clip(),
                                        ..default()
                                    },
                                    Chassis::well(),
                                    RunLatestCell(i),
                                ))
                                .with_child((
                                    ImageNode::default(),
                                    Node {
                                        display: Display::None,
                                        flex_shrink: 0.0,
                                        ..default()
                                    },
                                    RunLatestCellImage(i),
                                ));
                        }
                    });
            });

            // Footer note anchored at bottom of Run tray.
            tray.spawn((
                Text::new(
                    "A search stops at the first budget it fills: pages, candidates, download size or time. Images can be reviewed while it runs.",
                ),
                MenuText::body(MenuInk::MUTED),
                Node {
                    margin: UiRect::top(Val::Auto),
                    padding: UiRect::top(Val::Px(6.0)),
                    ..default()
                },
            ));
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
        PoolsFooterSet,
    ))
    .with_children(|row| {
        row.spawn((
            Text::new("Add a pool to start"),
            TextLayout::new_with_no_wrap(),
            MenuText::body(MenuInk::SECONDARY),
            Node {
                flex_grow: 1.0,
                min_width: Val::Px(0.0),
                overflow: Overflow::clip(),
                ..default()
            },
            PoolsFooterSummary,
        ));

        // Rank by target toggle (targeted only, §7.2).
        row.spawn((
            Node {
                display: Display::None,
                align_items: AlignItems::Center,
                column_gap: Val::Px(8.0),
                flex_shrink: 0.0,
                ..default()
            },
            HoverTip::new("Score and sort what this search finds by the target"),
            PoolsFooterRankRow,
        ))
        .with_children(|rank| {
            rank.spawn((
                Text::new("Rank by target"),
                MenuText::new(TextRole::Control, MenuInk::SECONDARY),
            ));
            rank.spawn((
                Button,
                Node {
                    width: Val::Px(TOGGLE_SIZE.x),
                    height: Val::Px(TOGGLE_SIZE.y),
                    flex_shrink: 0.0,
                    ..default()
                },
                HudToggle {
                    on: true,
                    accent: HudAccent::Search,
                    disabled: false,
                },
                FocusRing::default(),
                PoolsFooterRankToggle,
            ));
        });

        spawn_key(
            row,
            HudKey::raised(),
            Node {
                display: Display::None,
                ..key_node()
            },
            PoolsFooterCancelButton,
            (Text::new("Cancel"), PoolsFooterCancelLabel),
        );
        spawn_key(
            row,
            HudKey::raised(),
            Node {
                display: Display::None,
                ..key_node()
            },
            PoolsFooterAgainButton,
            Text::new("Search again"),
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
            (PoolsFooterPrimaryButton, super::DiscoverPrimaryCta),
            (
                Text::new("Start search"),
                TextLayout::new_with_no_wrap(),
                PoolsFooterPrimaryLabel,
            ),
        );
    });
}

// ---------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn handle_input(
    mut panel: ResMut<Panel>,
    pause: Res<PauseMenuState>,
    discover_pointer: Option<Res<DiscoverUiPointer>>,
    active_slider: Option<Res<ActiveMenuSlider>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    time: Option<Res<Time<Real>>>,
    mut text_entry: ResMut<TextEntry>,
    mut sources_form: Option<ResMut<SourcesForm>>,
    filter_sliders: Query<(
        Entity,
        &Interaction,
        &MenuSlider,
        &RelativeCursorPosition,
        &PoolsSharedFilterSlider,
    )>,
    buttons: (
        Query<&Interaction, (Changed<Interaction>, With<PoolsAddToggleButton>)>,
        Query<(&Interaction, &PoolRowToggle), Changed<Interaction>>,
        Query<(&Interaction, &PoolRowRemoveButton), Changed<Interaction>>,
        Query<&Interaction, (Changed<Interaction>, With<SearchQueryWell>)>,
        Query<&Interaction, (Changed<Interaction>, With<RunLatestSection>)>,
        Query<&Interaction, (Changed<Interaction>, With<PoolsFooterRankToggle>)>,
        Query<&Interaction, (Changed<Interaction>, With<PoolsFooterCancelButton>)>,
        Query<&Interaction, (Changed<Interaction>, With<PoolsFooterAgainButton>)>,
        Query<&Interaction, (Changed<Interaction>, With<PoolsFooterPrimaryButton>)>,
    ),
) {
    let now = time.as_deref().map_or(0.0, Time::elapsed_secs_f64);

    // Always harvest validated pools from `SourcesForm` when Discover is open (§7.1).
    if pause.discovering() {
        if let Some(form) = sources_form.as_deref_mut() {
            let added = form.take_for(FormPurpose::Discovery);
            if !added.is_empty() {
                let mut saved: Vec<CrawlPool> = panel
                    .pools
                    .pools
                    .iter()
                    .filter(|r| !r.from_catalog)
                    .map(|r| r.pool.clone())
                    .collect();
                for entry in added {
                    saved.push(CrawlPool {
                        entry,
                        enabled: true,
                    });
                }
                panel.pools.add_drawer_open = false;
                panel.pools.preview_dirty_since = Some(now);
                panel.save_pools_list(saved, None);
            }
        }
    }

    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Pools {
        panel.flush_shared_filter_drag(now);
        return;
    }

    let (
        add_toggle,
        pool_toggles,
        pool_removes,
        query_wells,
        latest_btns,
        rank_togs,
        cancel_btns,
        again_btns,
        primary_btns,
    ) = buttons;

    let running = panel.pools.job_running();

    // 1. Add pool drawer toggle.
    if !panel.pools.pools.is_empty() && add_toggle.iter().any(|i| *i == Interaction::Pressed) {
        panel.pools.add_drawer_open = !panel.pools.add_drawer_open;
    }

    // 2. Pool row enable/disable toggle and remove button (disabled while running, §7.1).
    if !running {
        let mut toggled_id: Option<String> = None;
        for (interaction, tog) in &pool_toggles {
            if *interaction == Interaction::Pressed {
                let mut matching = panel
                    .pools
                    .pools
                    .iter()
                    .filter(|r| r.from_catalog == tog.from_catalog);
                if let Some(row) = matching.nth(tog.index) {
                    toggled_id = Some(row.pool.entry.entry_id.clone());
                    break;
                }
            }
        }
        if let Some(id) = toggled_id {
            let mut is_saved = false;
            let mut next_enabled = false;
            for row in &mut panel.pools.pools {
                if row.pool.entry.entry_id == id {
                    row.pool.enabled = !row.pool.enabled;
                    next_enabled = row.pool.enabled;
                    is_saved = !row.from_catalog;
                    break;
                }
            }
            panel.pools.preview_dirty_since = Some(now);
            if is_saved {
                panel.save_current_pools(None);
            } else if next_enabled {
                panel.pools.catalog_pool_ticks.insert(id);
            } else {
                panel.pools.catalog_pool_ticks.remove(&id);
            }
        }

        let mut remove_id: Option<String> = None;
        for (interaction, rm) in &pool_removes {
            if *interaction == Interaction::Pressed {
                let mut saved_iter = panel.pools.pools.iter().filter(|r| !r.from_catalog);
                if let Some(row) = saved_iter.nth(rm.0) {
                    remove_id = Some(row.pool.entry.entry_id.clone());
                    break;
                }
            }
        }
        if let Some(rm_id) = remove_id {
            panel.pools.pools.retain(|r| r.pool.entry.entry_id != rm_id);
            panel.pools.preview_dirty_since = Some(now);
            panel.save_current_pools(Some(rm_id));
        }

        let mut any_dragging = false;
        let mut next = panel.shared_filters();
        let mut changed = false;
        for (entity, interaction, menu_slider, cursor, filter) in &filter_sliders {
            let Some(fraction) = slider_drag_fraction(
                entity,
                interaction,
                menu_slider,
                Some(cursor),
                Some(&mouse_buttons),
                active_slider.as_deref(),
                discover_pointer.as_deref(),
            ) else {
                continue;
            };
            any_dragging = true;
            match filter.kind {
                PoolsSharedFilterKind::ImageShortSide => {
                    let value = stop_u32_from_fraction(IMAGE_SHORT_SIDE_STOPS, fraction);
                    if next.image_short_side != value {
                        next.image_short_side = value;
                        changed = true;
                    }
                }
                PoolsSharedFilterKind::ImageMegapixels => {
                    let value = stop_f64_from_fraction(MIN_MEGAPIXELS_STOPS, fraction);
                    if (next.min_megapixels - value).abs() > 1e-6 {
                        next.min_megapixels = value;
                        changed = true;
                    }
                }
                PoolsSharedFilterKind::VideoResolution => {
                    let value = stop_u32_from_fraction(VIDEO_RESOLUTION_STOPS, fraction);
                    if next.video_short_side != value {
                        next.video_short_side = value;
                        changed = true;
                    }
                }
            }
        }
        if changed {
            panel.set_shared_filters_local(next);
            panel.pools.filter_drag_dirty = true;
        }
        if any_dragging && mouse_buttons.pressed(MouseButton::Left) {
            panel.pools.filter_drag_active = true;
        } else if !mouse_buttons.pressed(MouseButton::Left)
            && (any_dragging || panel.pools.filter_drag_active || panel.pools.filter_drag_dirty)
        {
            panel.flush_shared_filter_drag(now);
        }
    } else {
        panel.flush_shared_filter_drag(now);
    }

    // 3. Search query field (`TextEntryTarget::DiscoveryQuery`, Enter starts search, §7.2).
    if query_wells.iter().any(|i| *i == Interaction::Pressed)
        && text_entry.editing() != Some(TextEntryTarget::DiscoveryQuery)
    {
        let initial = panel.pools.query.clone();
        text_entry.begin(TextEntryTarget::DiscoveryQuery, &initial);
    }
    if let Some(live) = text_entry.text(TextEntryTarget::DiscoveryQuery) {
        if panel.pools.query != live {
            panel.pools.query = live.to_owned();
            panel.pools.preview_dirty_since = Some(now);
        }
    }
    if let Some(submitted) = text_entry.take_submitted(TextEntryTarget::DiscoveryQuery) {
        if panel.pools.query != submitted {
            panel.pools.query = submitted;
            panel.pools.preview_dirty_since = Some(now);
        }
        if !running && panel.pools.runnable_count() > 0 {
            request_start_search(&mut panel);
        }
    }

    // 4. Latest staged click -> navigate to Review (§7.3).
    if latest_btns.iter().any(|i| *i == Interaction::Pressed) {
        panel.workspace = DiscoveryWorkspace::Review;
        panel.request_review_reload(true);
    }

    // 5. Rank by target toggle (§7.2).
    if !running && rank_togs.iter().any(|i| *i == Interaction::Pressed) {
        panel.pools.rank_by_target = !panel.pools.rank_by_target;
        panel.pools.preview_dirty_since = Some(now);
    }

    // 6. Cancel / Search again / Primary CTA (§4.2, §7.3).
    if cancel_btns.iter().any(|i| *i == Interaction::Pressed) {
        if let Some(job) = panel.pools.job.as_ref().filter(|j| !j.finished) {
            let task_id = job.task_id.clone();
            if panel.pools.cancelling_task_id.as_deref() != Some(task_id.as_str()) {
                panel.pools.cancelling_task_id = Some(task_id.clone());
                panel.push_action(DiscoveryUiAction::CancelSearch { task_id });
            }
        }
    }
    if again_btns.iter().any(|i| *i == Interaction::Pressed)
        && !running
        && panel.pools.runnable_count() > 0
    {
        request_start_search(&mut panel);
    }
    if primary_btns.iter().any(|i| *i == Interaction::Pressed) {
        let pending = panel.effective_pending_count();
        if running {
            if pending > 0 {
                panel.workspace = DiscoveryWorkspace::Review;
                panel.request_review_reload(true);
            }
        } else if panel.pools.job.is_some() && pending > 0 {
            panel.workspace = DiscoveryWorkspace::Review;
            panel.request_review_reload(true);
        } else if panel.pools.runnable_count() > 0 {
            request_start_search(&mut panel);
        }
    }

    // 7. 400 ms debounced live preview (§7.2).
    if let Some(dirty_since) = panel.pools.preview_dirty_since {
        if now - dirty_since >= PREVIEW_DEBOUNCE_SECS {
            panel.pools.preview_dirty_since = None;
            let pool_ids = panel.pools.ticked_pool_ids();
            if !pool_ids.is_empty() {
                let target = if panel.pools.rank_by_target && panel.target_usable_for_search() {
                    panel.target.current_run_ref()
                } else {
                    None
                };
                let query = panel.pools.query.clone();
                panel.push_action(DiscoveryUiAction::RequestPreview {
                    pool_ids,
                    query,
                    target,
                });
            } else {
                panel.pools.preview = None;
                panel.pools.preview_key = None;
            }
        }
    }

    // 8. Refresh unscoped Latest staged strip <= 1 Hz while visible in regular width (§7.3).
    if !panel.compact {
        let cur_staged = panel
            .pools
            .job
            .as_ref()
            .map_or(0, |j| j.staged)
            .max(panel.effective_pending_count() as u32);
        let should_poll = (running && now - panel.pools.latest_staged_last_fetch >= 1.0)
            || (cur_staged != panel.pools.latest_staged_last_count
                && now - panel.pools.latest_staged_last_fetch >= 0.5);
        if should_poll {
            panel.pools.latest_staged_last_fetch = now;
            panel.pools.latest_staged_last_count = cur_staged;
            panel.push_action(DiscoveryUiAction::FetchLatestStaged);
        }
    }
}

/// Flushes pending pool/filter saves and `target_set` if needed, checks `preview_key`,
/// and kicks off search (§5.7, §7.2).
pub fn request_start_search(panel: &mut Panel) {
    if panel.pools.filter_drag_dirty {
        panel.flush_shared_filter_drag(0.0);
        // Immediate search handles preview explicitly below; don't schedule a stale debounce.
        panel.pools.preview_dirty_since = None;
    }
    if panel.pools.pools_save_in_flight || panel.has_queued_pools_save() {
        panel.pools.pending_start_after_flush = true;
        return;
    }
    let want_target = if panel.pools.rank_by_target && panel.target_usable_for_search() {
        // Flush latest target state if not yet acknowledged.
        if panel.target.target_set_in_flight
            || panel.target.target_revision > panel.target.acknowledged_target_revision
        {
            panel.pools.pending_start_after_flush = true;
            if !panel.target.target_set_in_flight {
                panel.emit_target_set();
            }
            return;
        }
        panel.target.current_run_ref()
    } else {
        None
    };

    let want_key = PreviewKey {
        filters: panel.filters,
        target: want_target.clone(),
        query: panel.pools.query.clone(),
        pool_ids: panel.pools.ticked_pool_ids(),
        pool_revision: panel.pools.state_revision,
    };
    if let Some(preview) = &panel.pools.preview {
        if panel.pools.preview_key.as_ref() == Some(&want_key) {
            let preview_id = preview.preview_id.clone();
            let request_id = panel.next_request_id("job");
            panel.pools.pending_start_after_flush = false;
            panel.push_action(DiscoveryUiAction::StartSearch {
                preview_id,
                request_id,
            });
            return;
        }
    }
    // Request a fresh matching preview, then start as soon as it arrives.
    panel.pools.pending_start_after_flush = true;
    panel.push_action(DiscoveryUiAction::RequestPreview {
        pool_ids: want_key.pool_ids,
        query: want_key.query,
        target: want_key.target,
    });
}

// ---------------------------------------------------------------------------
// Sync / Display
// ---------------------------------------------------------------------------

#[allow(clippy::type_complexity)]
pub(crate) fn sync_layout_a(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    mut layout_a: ParamSet<(
        Query<&mut Node, With<PoolsWorkspaceRoot>>,
        Query<&mut Node, With<PoolsLeftCol>>,
        Query<&mut Node, With<PoolsRightCol>>,
        Query<&mut Node, With<PoolsTrayRoot>>,
        Query<&mut Node, With<RunTrayRoot>>,
        Query<&mut Node, With<PoolsAddToggleButton>>,
    )>,
    mut initialized: Local<bool>,
    mut was_shown: Local<bool>,
) {
    let show_ws = pause.discovering() && panel.workspace == DiscoveryWorkspace::Pools;
    if !show_ws {
        let needs_hide = !*initialized || *was_shown;
        *initialized = true;
        *was_shown = false;
        if needs_hide {
            for mut node in &mut layout_a.p0() {
                set!(node.display = Display::None);
            }
        }
        return;
    }
    *initialized = true;
    *was_shown = true;
    for mut node in &mut layout_a.p0() {
        set!(node.display = Display::Flex);
        let dir = if panel.compact {
            FlexDirection::Column
        } else {
            FlexDirection::Row
        };
        set!(node.flex_direction = dir);
        let overflow = if panel.compact {
            Overflow::scroll_y()
        } else {
            Overflow::DEFAULT
        };
        set!(node.overflow = overflow);
    }

    let compact = panel.compact;
    // Regular: 2 columns side-by-side filling body height. Compact: Pools above Search & Run (§3.2).
    for mut node in &mut layout_a.p1() {
        if compact {
            set!(node.flex_grow = 0.0);
            set!(node.flex_shrink = 0.0);
            set!(node.flex_basis = Val::Auto);
            set!(node.height = Val::Auto);
            set!(node.min_height = Val::Auto);
            set!(node.width = Val::Percent(100.0));
        } else {
            set!(node.flex_grow = 1.25);
            set!(node.flex_shrink = 1.0);
            set!(node.flex_basis = Val::Px(0.0));
            set!(node.height = Val::Percent(100.0));
            set!(node.min_height = Val::Px(0.0));
            set!(node.width = Val::Auto);
        }
    }
    for mut node in &mut layout_a.p2() {
        if compact {
            set!(node.flex_grow = 0.0);
            set!(node.flex_shrink = 0.0);
            set!(node.flex_basis = Val::Auto);
            set!(node.max_width = Val::Percent(100.0));
            set!(node.height = Val::Auto);
            set!(node.min_height = Val::Auto);
            set!(node.width = Val::Percent(100.0));
        } else {
            set!(node.flex_grow = 1.0);
            set!(node.flex_shrink = 1.0);
            set!(node.flex_basis = Val::Px(0.0));
            set!(node.max_width = Val::Px(560.0));
            set!(node.height = Val::Percent(100.0));
            set!(node.min_height = Val::Px(0.0));
            set!(node.width = Val::Auto);
        }
    }
    for mut node in &mut layout_a.p3() {
        set!(node.flex_grow = if compact { 0.0 } else { 1.0 });
        set!(node.flex_shrink = if compact { 0.0 } else { 1.0 });
    }
    for mut node in &mut layout_a.p4() {
        set!(node.flex_grow = if compact { 0.0 } else { 1.0 });
        set!(node.flex_shrink = if compact { 0.0 } else { 1.0 });
    }

    let total_pools = panel.pools.pools.len();
    for mut node in &mut layout_a.p5() {
        // Hidden at 0 pools (drawer open by itself, nothing to close to, §7.1).
        set!(node.display = display_if(total_pools > 0));
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_layout_b(
    mut commands: Commands,
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    saved_list_q: Query<(Entity, Option<&Children>), With<PoolsSavedList>>,
    cat_list_q: Query<(Entity, Option<&Children>), With<PoolsCatalogList>>,
    mut layout_b: ParamSet<(
        Query<&mut Text, With<PoolsAddToggleLabel>>,
        Query<&mut Node, With<PoolsAddDrawer>>,
        Query<(&mut Node, &mut Text), With<PoolsSavedEmptyHint>>,
        Query<&mut Node, With<PoolsCatalogHeading>>,
        Query<&mut Node, With<PoolsCatalogFootnote>>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Pools {
        return;
    }
    let total_pools = panel.pools.pools.len();
    let drawer_open = panel.pools.drawer_visible();
    let toggle_lbl = if panel.pools.add_drawer_open {
        "Close"
    } else {
        "Add pool"
    };
    for mut text in &mut layout_b.p0() {
        if text.0 != toggle_lbl {
            text.0 = toggle_lbl.to_owned();
        }
    }
    for mut node in &mut layout_b.p1() {
        set!(node.display = display_if(drawer_open));
    }

    let saved_count = panel.pools.pools.iter().filter(|r| !r.from_catalog).count();
    let cat_count = panel.pools.pools.iter().filter(|r| r.from_catalog).count();

    if let Ok((list_entity, children)) = saved_list_q.single() {
        let have = children.map_or(0, |c| c.len());
        if have < saved_count {
            commands.entity(list_entity).with_children(|parent| {
                for idx in have..saved_count {
                    spawn_pool_row(parent, false, idx);
                }
            });
        }
    }
    if let Ok((list_entity, children)) = cat_list_q.single() {
        let have = children.map_or(0, |c| c.len());
        if have < cat_count {
            commands.entity(list_entity).with_children(|parent| {
                for idx in have..cat_count {
                    spawn_pool_row(parent, true, idx);
                }
            });
        }
    }

    for (mut node, mut text) in &mut layout_b.p2() {
        set!(node.display = display_if(saved_count == 0));
        let msg = if total_pools == 0 {
            POOLS_EMPTY_HINT
        } else {
            "No saved pools yet."
        };
        if text.0 != msg {
            text.0 = msg.to_owned();
        }
    }
    for mut node in &mut layout_b.p3() {
        set!(node.display = display_if(cat_count > 0));
    }
    for mut node in &mut layout_b.p4() {
        set!(node.display = display_if(cat_count > 0));
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_pool_rows(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    theme: Res<HudTheme>,
    fonts: Option<Res<HudFonts>>,
    mut pool_rows_q: ParamSet<(
        Query<(&PoolRowNode, &mut Node)>,
        Query<(&PoolRowToggle, &mut HudToggle)>,
        Query<(&PoolRowLabel, &mut Text, &mut MenuText)>,
        Query<(&PoolRowProgress, &mut Node, &mut Text, &mut MenuText)>,
        Query<(&PoolRowIdentity, &mut Text, &mut HoverTip)>,
        Query<(&PoolRowSummary, &mut Text, &mut MenuText, &mut HoverTip)>,
        Query<(&PoolRowLiveLamp, &mut Node)>,
        Query<(&PoolRowRemoveButton, &mut HudKey)>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Pools {
        return;
    }
    let saved_pools: Vec<&PoolRow> = panel
        .pools
        .pools
        .iter()
        .filter(|r| !r.from_catalog)
        .collect();
    let cat_pools: Vec<&PoolRow> = panel
        .pools
        .pools
        .iter()
        .filter(|r| r.from_catalog)
        .collect();
    let running = panel.pools.job_running();
    let job_pools: Vec<PoolProgress> = panel
        .pools
        .job
        .as_ref()
        .map_or_else(Vec::new, |j| j.pools.clone());

    let row_for = |from_catalog: bool, index: usize| -> Option<&PoolRow> {
        if from_catalog {
            cat_pools.get(index).copied()
        } else {
            saved_pools.get(index).copied()
        }
    };

    for (marker, mut node) in &mut pool_rows_q.p0() {
        set!(node.display = display_if(row_for(marker.from_catalog, marker.index).is_some()));
    }
    for (marker, mut toggle) in &mut pool_rows_q.p1() {
        if let Some(row) = row_for(marker.from_catalog, marker.index) {
            set!(toggle.on = row.pool.enabled);
            set!(toggle.disabled = running);
        }
    }
    for (marker, mut text, mut style) in &mut pool_rows_q.p2() {
        if let Some(row) = row_for(marker.from_catalog, marker.index) {
            if text.0 != row.label {
                text.0 = row.label.clone();
            }
            set!(
                style.ink = Some(if row.pool.enabled {
                    MenuInk::PRIMARY
                } else {
                    MenuInk::SECONDARY
                })
            );
        }
    }
    for (marker, mut node, mut text, mut style) in &mut pool_rows_q.p3() {
        if let Some(row) = row_for(marker.from_catalog, marker.index) {
            if let Some(prog) = job_pools
                .iter()
                .find(|p| p.entry_id == row.pool.entry.entry_id)
            {
                set!(node.display = Display::Flex);
                let (line, ink) = format_pool_progress(prog);
                if text.0 != line {
                    text.0 = line;
                }
                set!(style.ink = Some(ink));
            } else {
                set!(node.display = Display::None);
            }
        }
    }
    for (marker, mut text, mut tip) in &mut pool_rows_q.p4() {
        if let Some(row) = row_for(marker.from_catalog, marker.index) {
            let full = &row.display_identity;
            let (shown, cut) = ellipsize_for_fonts(
                full,
                420.0,
                TextRole::Label,
                &theme,
                fonts.as_deref(),
                EllipsisMode::Middle,
            );
            if text.0 != shown {
                text.0 = shown;
            }
            set!(
                tip.0 = if cut || !full.is_empty() {
                    full.clone()
                } else {
                    String::new()
                }
            );
        }
    }
    for (marker, mut text, mut style, mut tip) in &mut pool_rows_q.p5() {
        if let Some(row) = row_for(marker.from_catalog, marker.index) {
            if let Some(reason) = panel.pools.pool_disabled_reason(row) {
                if text.0 != reason {
                    text.0 = reason.to_owned();
                }
                set!(style.ink = Some(MenuInk::Warning));
                set!(tip.0 = reason.to_owned());
            } else if !row.summary.is_empty() {
                if text.0 != row.summary {
                    text.0 = row.summary.clone();
                }
                set!(style.ink = Some(MenuInk::MUTED));
                set!(tip.0 = row.summary.clone());
            } else if !row.provider_available {
                let msg = "Provider unavailable";
                if text.0 != msg {
                    text.0 = msg.to_owned();
                }
                set!(style.ink = Some(MenuInk::MUTED));
                set!(tip.0 = String::new());
            } else {
                set!(text.0 = String::new());
                set!(tip.0 = String::new());
            }
        }
    }
    for (marker, mut node) in &mut pool_rows_q.p6() {
        let live = row_for(marker.from_catalog, marker.index).is_some_and(|row| {
            job_pools
                .iter()
                .any(|p| p.entry_id == row.pool.entry.entry_id && p.terminal.is_none())
        });
        set!(node.display = display_if(live));
    }
    for (_, mut key) in &mut pool_rows_q.p7() {
        set!(key.disabled = running);
    }
}

pub(crate) fn sync_shared_filters(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    mut values: Query<(&PoolsSharedFilterValue, &mut Text)>,
    mut fills: Query<(&PoolsSharedFilterFill, &mut Node)>,
    mut sliders: Query<(&PoolsSharedFilterSlider, &mut MenuSlider)>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Pools {
        return;
    }
    let running = panel.pools.job_running();
    let filters: DiscoveryFilters = panel.shared_filters();
    for (marker, mut text) in &mut values {
        let shown = match marker.kind {
            PoolsSharedFilterKind::ImageShortSide => {
                format_image_short_side(filters.image_short_side)
            }
            PoolsSharedFilterKind::ImageMegapixels => format_megapixels(filters.min_megapixels),
            PoolsSharedFilterKind::VideoResolution => {
                format_video_resolution(filters.video_short_side)
            }
        };
        if text.0 != shown {
            text.0 = shown;
        }
    }
    for (marker, mut node) in &mut fills {
        let fraction = match marker.kind {
            PoolsSharedFilterKind::ImageShortSide => {
                fraction_for_u32_stops(IMAGE_SHORT_SIDE_STOPS, filters.image_short_side)
            }
            PoolsSharedFilterKind::ImageMegapixels => {
                fraction_for_f64_stops(MIN_MEGAPIXELS_STOPS, filters.min_megapixels)
            }
            PoolsSharedFilterKind::VideoResolution => {
                fraction_for_u32_stops(VIDEO_RESOLUTION_STOPS, filters.video_short_side)
            }
        };
        let width = Val::Percent(fraction * 100.0);
        if node.width != width {
            node.width = width;
        }
    }
    for (_, mut slider) in &mut sliders {
        if slider.disabled != running {
            slider.disabled = running;
        }
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_search(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    text_entry: Res<TextEntry>,
    mut search_q: ParamSet<(
        Query<&mut FocusRing, With<SearchQueryWell>>,
        Query<&mut Text, With<SearchQueryText>>,
        Query<&mut Node, With<SearchQueryPlaceholder>>,
        Query<&mut Text, With<SearchPreviewLead>>,
        Query<&mut Node, With<SearchPreviewUrlsWell>>,
        Query<&mut Text, With<SearchPreviewUrlsText>>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Pools {
        return;
    }
    let editing_query = text_entry.editing() == Some(TextEntryTarget::DiscoveryQuery);
    for mut ring in &mut search_q.p0() {
        set!(ring.active = editing_query);
    }
    let query_shown = if editing_query {
        text_entry
            .before_text(TextEntryTarget::DiscoveryQuery)
            .unwrap_or("")
            .to_owned()
    } else {
        panel.pools.query.clone()
    };
    for mut text in &mut search_q.p1() {
        if text.0 != query_shown {
            text.0 = query_shown.clone();
        }
    }
    for mut node in &mut search_q.p2() {
        set!(node.display = display_if(panel.pools.query.is_empty() && !editing_query));
    }

    let (lead_text, resolved_urls) = build_search_preview_copy(&panel.pools);
    for mut text in &mut search_q.p3() {
        if text.0 != lead_text {
            text.0 = lead_text.clone();
        }
    }
    for mut node in &mut search_q.p4() {
        set!(node.display = display_if(!resolved_urls.is_empty()));
    }
    if !resolved_urls.is_empty() {
        let joined = resolved_urls.join("\n");
        for mut text in &mut search_q.p5() {
            if text.0 != joined {
                text.0 = joined.clone();
            }
        }
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_run_meters(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    mut run_a: ParamSet<(
        Query<(&mut StatusLamp, &mut LampAnimation), With<RunStatusLamp>>,
        Query<&mut EngravedLabel, With<RunHeading>>,
        Query<&mut Text, With<RunElapsedText>>,
        Query<&mut Text, With<RunStagedBigCount>>,
        Query<(&RunMeter, &mut DotMatrix)>,
        Query<(&RunMeterReadout, &mut Text)>,
        Query<&mut Text, With<RunMessageText>>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Pools {
        return;
    }
    let default_budget = CrawlBudget::default();
    let (lamp_tone, lamp_lit, lamp_anim, heading, elapsed_str, staged_str, meters, msg_str) =
        if let Some(job) = &panel.pools.job {
            let b = if job.budget.pages > 0 {
                job.budget
            } else {
                default_budget
            };
            let (tone, lit, anim, head) = if !job.finished {
                (LampTone::Live, true, LampAnimation::LivePulse, "Searching")
            } else if job.cancelled {
                (
                    LampTone::Hardware,
                    false,
                    LampAnimation::Static,
                    "Search cancelled",
                )
            } else if job.error.is_some() {
                (
                    LampTone::Error,
                    true,
                    LampAnimation::Static,
                    "Search finished",
                )
            } else {
                (LampTone::Ok, true, LampAnimation::Static, "Search finished")
            };
            let elapsed_s = (job.elapsed_ms / 1000).min(b.millis / 1000);
            let limit_s = (b.millis / 1000).max(1);
            let pages_f = (job.usage.pages as f32 / b.pages.max(1) as f32).clamp(0.0, 1.0);
            let cand_f = (job.usage.candidates as f32 / b.candidates.max(1) as f32).clamp(0.0, 1.0);
            let bytes_f = (job.usage.bytes as f32 / b.bytes.max(1) as f32).clamp(0.0, 1.0);
            let used_mib = job.usage.bytes / 1_048_576;
            let lim_mib = (b.bytes / 1_048_576).max(1);
            let mut msg = if let Some(err) = &job.error {
                err.clone()
            } else if job.cancelled {
                "Cancelled. Staged images are kept.".to_owned()
            } else if !job.message.is_empty() {
                job.message.clone()
            } else {
                "Done".to_owned()
            };
            if job.skipped > 0 {
                msg.push_str(&format!(
                    " \u{00b7} {} skipped (seen before or below the quality filters)",
                    job.skipped
                ));
            }
            (
                tone,
                lit,
                anim,
                head,
                format!("{elapsed_s}s / {limit_s}s"),
                job.staged.to_string(),
                [
                    (pages_f, format!("{} / {}", job.usage.pages, b.pages)),
                    (
                        cand_f,
                        format!("{} / {}", job.usage.candidates, b.candidates),
                    ),
                    (bytes_f, format!("{used_mib} / {lim_mib} MiB")),
                ],
                msg,
            )
        } else {
            let b = default_budget;
            (
                LampTone::Hardware,
                false,
                LampAnimation::Static,
                "Budget",
                format!("0s / {}s", b.millis / 1000),
                "0".to_owned(),
                [
                    (0.0, format!("0 / {}", b.pages)),
                    (0.0, format!("0 / {}", b.candidates)),
                    (0.0, format!("0 / {} MiB", b.bytes / 1_048_576)),
                ],
                "Nothing running.".to_owned(),
            )
        };
    for (mut lamp, mut anim) in &mut run_a.p0() {
        set!(lamp.tone = lamp_tone);
        set!(lamp.lit = lamp_lit);
        anim.set_if_neq(lamp_anim);
    }
    for mut lbl in &mut run_a.p1() {
        if lbl.text != heading {
            lbl.text = heading.to_owned();
        }
    }
    for mut text in &mut run_a.p2() {
        if text.0 != elapsed_str {
            text.0 = elapsed_str.clone();
        }
    }
    for mut text in &mut run_a.p3() {
        if text.0 != staged_str {
            text.0 = staged_str.clone();
        }
    }
    for (meter, mut dm) in &mut run_a.p4() {
        crate::hud_style::set_slider_fraction(&mut dm, meters[meter.0.min(2)].0);
    }
    for (ro, mut text) in &mut run_a.p5() {
        let s = &meters[ro.0.min(2)].1;
        if text.0 != *s {
            text.0 = s.clone();
        }
    }
    for mut text in &mut run_a.p6() {
        if text.0 != msg_str {
            text.0 = msg_str.clone();
        }
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_run_latest(
    mut panel: ResMut<Panel>,
    pause: Res<PauseMenuState>,
    tex_bank: Res<PreviewTextureBank>,
    images: Option<Res<Assets<Image>>>,
    mut run_b: ParamSet<(
        Query<&mut Node, With<RunLatestSection>>,
        Query<&mut Node, With<RunLatestEmptyHint>>,
        Query<(&RunLatestCell, &mut Node)>,
        Query<(&RunLatestCellImage, &mut ImageNode, &mut Node)>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Pools {
        return;
    }
    // Each latest-staged strip cell is 64 logical px; `thumbnail_bucket(64.0, 1.0)`
    // selects a 1024 px bucket (16x oversampled for a 64 px cell), staying
    // crisp up close without pinning 24 x 2048 px textures in the thumbnail cache.
    let bucket = super::math::thumbnail_bucket(64.0, 1.0);
    let compact = panel.compact;
    for mut node in &mut run_b.p0() {
        set!(node.display = display_if(!compact));
    }
    let latest_len = panel.pools.latest_staged.len().min(LATEST_STAGED_CAP);
    for mut node in &mut run_b.p1() {
        set!(node.display = display_if(latest_len == 0 && panel.effective_pending_count() == 0));
    }
    for (cell, mut node) in &mut run_b.p2() {
        set!(node.display = display_if(cell.0 < latest_len));
    }
    let mut missing_thumbs: Vec<(String, u32)> = Vec::new();
    for (cell_img, mut img, mut node) in &mut run_b.p3() {
        if let Some(item) = panel.pools.latest_staged.get(cell_img.0) {
            let key = (item.digest.clone(), bucket);
            let (ready_handle, needs_upgrade) = tex_bank.best_thumbnail_for(&item.digest, bucket);
            if needs_upgrade && !tex_bank.failed_thumbnails.contains(&key) {
                missing_thumbs.push(key);
            }
            if let Some(handle) = ready_handle {
                if img.image != handle {
                    img.image = handle.clone();
                }
                let aspect = super::image_aspect(
                    &handle,
                    Some(&tex_bank),
                    images.as_deref(),
                    item.width,
                    item.height,
                );
                // RunLatestCell is 72x72 with 4px padding on each side -> 64x64 inner box.
                let (fit_w, fit_h) = super::math::contain_fit(64.0, 64.0, aspect);
                set!(node.display = Display::Flex);
                set!(node.width = Val::Px(fit_w));
                set!(node.height = Val::Px(fit_h));
                set!(node.max_width = Val::Auto);
                set!(node.max_height = Val::Auto);
                set!(node.flex_shrink = 0.0);
            } else {
                if img.image != Handle::default() {
                    img.image = Handle::default();
                }
                set!(node.display = Display::None);
            }
        } else {
            if img.image != Handle::default() {
                img.image = Handle::default();
            }
            set!(node.display = Display::None);
        }
    }
    if !missing_thumbs.is_empty() && !compact {
        panel.push_action(DiscoveryUiAction::RequestThumbnails {
            requests: missing_thumbs,
        });
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_footer_a(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    mut footer_a: ParamSet<(
        Query<&mut Node, With<PoolsFooterSet>>,
        Query<&mut Text, With<PoolsFooterSummary>>,
        Query<&mut Node, With<PoolsFooterRankRow>>,
        Query<&mut HudToggle, With<PoolsFooterRankToggle>>,
        Query<(&mut Node, &mut HudKey), With<PoolsFooterCancelButton>>,
    )>,
    mut initialized: Local<bool>,
    mut was_shown: Local<bool>,
) {
    let show_ws = pause.discovering() && panel.workspace == DiscoveryWorkspace::Pools;
    if !show_ws {
        let needs_hide = !*initialized || *was_shown;
        *initialized = true;
        *was_shown = false;
        if needs_hide {
            for mut node in &mut footer_a.p0() {
                set!(node.display = Display::None);
            }
        }
        return;
    }
    *initialized = true;
    *was_shown = true;
    for mut node in &mut footer_a.p0() {
        set!(node.display = Display::Flex);
    }

    let running = panel.pools.job_running();
    let summary = panel.pools.summary_sentence();
    for mut text in &mut footer_a.p1() {
        if text.0 != summary {
            text.0 = summary.clone();
        }
    }
    let rank_usable = panel.target_usable_for_search();
    for mut node in &mut footer_a.p2() {
        set!(node.display = display_if(rank_usable));
    }
    for mut tog in &mut footer_a.p3() {
        set!(tog.on = panel.pools.rank_by_target);
        set!(tog.disabled = running);
    }

    let cancelling = panel.pools.cancelling_task_id.is_some();
    for (mut node, mut key) in &mut footer_a.p4() {
        set!(node.display = display_if(running));
        set!(key.disabled = cancelling);
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn sync_footer_b(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    mut footer_b: ParamSet<(
        Query<&mut Text, With<PoolsFooterCancelLabel>>,
        Query<(&mut Node, &mut HudKey), With<PoolsFooterAgainButton>>,
        Query<(&mut Node, &mut HudKey), With<PoolsFooterPrimaryButton>>,
        Query<&mut Text, With<PoolsFooterPrimaryLabel>>,
    )>,
) {
    if !pause.discovering() || panel.workspace != DiscoveryWorkspace::Pools {
        return;
    }
    let compact = panel.compact;
    let running = panel.pools.job_running();
    let runnable = panel.pools.runnable_count() > 0;
    let pending = panel.effective_pending_count();
    let cancelling = panel.pools.cancelling_task_id.is_some();
    let (show_again, cta_label, cta_disabled) = if running {
        if pending > 0 {
            (false, format!("Review {pending} \u{2192}"), false)
        } else {
            (false, "Searching\u{2026}".to_owned(), true)
        }
    } else if panel.pools.job.is_some() {
        if pending > 0 {
            (true, format!("Review {pending} \u{2192}"), false)
        } else {
            (false, "Search again".to_owned(), !runnable)
        }
    } else {
        (false, "Start search".to_owned(), !runnable)
    };

    let cancel_lbl = if cancelling {
        "Cancelling\u{2026}"
    } else {
        "Cancel"
    };
    for mut text in &mut footer_b.p0() {
        if text.0 != cancel_lbl {
            text.0 = cancel_lbl.to_owned();
        }
    }
    for (mut node, mut key) in &mut footer_b.p1() {
        set!(node.display = display_if(show_again));
        set!(key.disabled = !runnable);
    }
    let cta_w = if compact {
        super::PRIMARY_CTA_WIDTH_COMPACT
    } else {
        super::PRIMARY_CTA_WIDTH_REGULAR
    };
    for (mut node, mut key) in &mut footer_b.p2() {
        set!(node.width = Val::Px(cta_w));
        set!(key.disabled = cta_disabled);
        // Only a key that can be pressed takes the accent.
        set!(key.selected = !cta_disabled);
    }
    for mut text in &mut footer_b.p3() {
        if text.0 != cta_label {
            text.0 = cta_label.clone();
        }
    }
}

fn format_pool_progress(prog: &PoolProgress) -> (String, MenuInk) {
    match &prog.terminal {
        None => {
            let pages = match prog.pages_total {
                Some(total) => format!("page {}/{total}", prog.page),
                None => format!("page {}", prog.page),
            };
            (
                format!("{pages} \u{00b7} {} staged", prog.staged),
                MenuInk::Readout,
            )
        }
        Some(end) => {
            let (reason, ink) = match end {
                PoolEnd::Done => ("done".to_owned(), MenuInk::Ok),
                PoolEnd::Cancelled => ("cancelled".to_owned(), MenuInk::SECONDARY),
                PoolEnd::Budget => ("budget reached".to_owned(), MenuInk::SECONDARY),
                PoolEnd::QueueFull => ("queue full".to_owned(), MenuInk::Warning),
                PoolEnd::Error(msg) => (msg.clone(), MenuInk::Error),
            };
            (format!("{reason} \u{00b7} {} staged", prog.staged), ink)
        }
    }
}

fn build_search_preview_copy(pools: &super::state::PoolsUiState) -> (String, Vec<String>) {
    if pools.pools.is_empty() {
        return (
            "Add a pool, then type what to look for.".to_owned(),
            Vec::new(),
        );
    }
    let ticked = pools.ticked_count();
    if ticked == 0 {
        return (
            "Enable a pool to see what a search will fetch.".to_owned(),
            Vec::new(),
        );
    }
    let runnable = pools.runnable_count();
    if runnable == 0 {
        return (
            "Every enabled pool needs search terms.".to_owned(),
            Vec::new(),
        );
    }
    let mut urls = Vec::new();
    let mut page_count = 0usize;
    if let Some(preview) = &pools.preview {
        for pp in &preview.pools {
            if pp.disabled_reason.is_none() {
                page_count += pp.resolved_urls.len().max(1);
                if let Some(first) = pp.resolved_urls.first() {
                    let line = if pp.resolved_urls.len() > 1 {
                        format!("{first}  \u{2026} \u{00d7}{}", pp.resolved_urls.len())
                    } else {
                        first.clone()
                    };
                    urls.push(line);
                }
            }
        }
    }
    let prefix = if !pools.any_ticked_uses_query() && !pools.query.trim().is_empty() {
        "No enabled pool uses {query}. Search terms will be ignored. "
    } else {
        ""
    };
    let noun = if runnable > 1 {
        "pools at once"
    } else {
        "pool"
    };
    let lead = if page_count > 0 {
        format!("{prefix}Will fetch up to {page_count} pages from {runnable} {noun}:")
    } else {
        format!("{prefix}Ready to search {runnable} {noun}.")
    };
    (lead, urls)
}
