//! Lays out every pause screen with Bevy's own UI layout, at small and
//! large window sizes, and checks that each screen's footer keys stay whole,
//! inside their panel and clear of the dock, whose Menu key would otherwise
//! take a click meant for them.

use bevy::asset::AssetPlugin;
use bevy::camera::{ComputedCameraValues, RenderTargetInfo, Viewport};
use bevy::input::InputPlugin;
use bevy::prelude::*;
use bevy::text::{LineBreak, TextLayoutInfo, TextPlugin};
use bevy::ui::{UiGlobalTransform, UiPlugin};

use crate::controls_sheet::ControlsSheetButton;
use crate::hud_frame::hud_dock_rect;
use crate::hud_style::{Chassis, HudStylePlugin};
use crate::{
    spawn_pause_overlay, spawn_start_overlay, MenuStylePlugin, PauseMenuState, ViewerUiButton,
    ViewerUiPanel, ViewerUiText,
};

/// Shortest a footer key may be laid out.
const MIN_KEY_HEIGHT: f32 = 28.0;

/// A text long enough to wrap where the screen's real text does.
const STAND_IN_TEXT: &str = "Loaded 16 points from 3 folders and 2 URL catalogs; 4 skipped.";

/// Which marker a footer key carries. Footer markers carry no data, so
/// the variant alone names the key.
#[derive(Clone, Copy)]
enum Footer {
    Viewer(ViewerUiButton),
    Sheet(ControlsSheetButton),
}

/// A pause screen: its name, panel and footer keys.
struct Screen {
    name: &'static str,
    panel: ViewerUiPanel,
    footer: &'static [Footer],
}

fn same<T>(a: &T, b: &T) -> bool {
    std::mem::discriminant(a) == std::mem::discriminant(b)
}

const SCREENS: &[Screen] = &[
    Screen {
        name: "main",
        panel: ViewerUiPanel::PauseMain,
        footer: &[Footer::Viewer(ViewerUiButton::PauseQuit)],
    },
    Screen {
        name: "settings",
        panel: ViewerUiPanel::PauseSettings,
        footer: &[Footer::Viewer(ViewerUiButton::PauseBack)],
    },
    Screen {
        name: "animations",
        panel: ViewerUiPanel::PauseAnimations,
        footer: &[Footer::Viewer(ViewerUiButton::PauseBack)],
    },
    Screen {
        name: "windows",
        panel: ViewerUiPanel::PauseWindows,
        footer: &[
            Footer::Viewer(ViewerUiButton::PauseBack),
            Footer::Viewer(ViewerUiButton::RefreshWindowList),
        ],
    },
    Screen {
        name: "plugins",
        panel: ViewerUiPanel::PausePlugins,
        footer: &[
            Footer::Viewer(ViewerUiButton::PauseBack),
            Footer::Viewer(ViewerUiButton::PluginsRefresh),
        ],
    },
    Screen {
        name: "controls",
        panel: ViewerUiPanel::PauseControls,
        footer: &[
            Footer::Viewer(ViewerUiButton::PauseBack),
            Footer::Sheet(ControlsSheetButton::ResetAll),
        ],
    },
    Screen {
        name: "experimental",
        panel: ViewerUiPanel::PauseExperimental,
        footer: &[Footer::Viewer(ViewerUiButton::PauseBack)],
    },
    Screen {
        name: "discover",
        panel: ViewerUiPanel::Discover,
        footer: &[
            Footer::Viewer(ViewerUiButton::Discover(
                crate::discovery_panel::Action::Approve,
            )),
            Footer::Viewer(ViewerUiButton::Discover(
                crate::discovery_panel::Action::Reject,
            )),
        ],
    },
    Screen {
        name: "catalog options",
        panel: ViewerUiPanel::StartOverlay,
        footer: &[
            Footer::Viewer(ViewerUiButton::StartLoadFolders),
            Footer::Viewer(ViewerUiButton::StartStopLoad),
            Footer::Viewer(ViewerUiButton::StartUseCurrentCatalog),
            Footer::Viewer(ViewerUiButton::StartResetLayout),
        ],
    },
];

/// An app that lays out UI for a window of `size`, with the viewer's
/// fonts and HUD styling but no renderer.
pub(super) fn layout_app(size: UVec2) -> App {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        AssetPlugin::default(),
        InputPlugin,
        TransformPlugin,
        TextPlugin,
        UiPlugin,
    ))
    .init_asset::<Shader>()
    .init_asset::<Image>()
    .init_asset::<TextureAtlasLayout>()
    // The UI's viewport picking reads the pointer state; nothing points.
    .add_plugins((
        bevy::picking::PickingPlugin,
        bevy::picking::InteractionPlugin,
    ))
    .add_plugins((
        HudStylePlugin {
            user_theme_path: None,
        },
        MenuStylePlugin,
    ))
    .init_resource::<PauseMenuState>();
    app.world_mut().spawn((
        Camera2d,
        Camera {
            computed: ComputedCameraValues {
                target_info: Some(RenderTargetInfo {
                    physical_size: size,
                    scale_factor: 1.0,
                }),
                ..default()
            },
            viewport: Some(Viewport {
                physical_size: size,
                ..default()
            }),
            ..default()
        },
    ));
    let mut commands = app.world_mut().commands();
    commands
        .spawn(Node {
            width: Val::Percent(100.0),
            height: Val::Percent(100.0),
            ..default()
        })
        .with_children(|root| {
            spawn_pause_overlay(root);
            spawn_start_overlay(root);
        });
    app.world_mut().flush();
    app
}

/// Show `screen` the way the pause menu does, with every list row it can
/// show filled in and every text written, so it is as tall as it gets.
fn show(app: &mut App, screen: ViewerUiPanel) {
    let world = app.world_mut();
    let mut panels = world.query::<(&mut Node, &ViewerUiPanel)>();
    for (mut node, panel) in panels.iter_mut(world) {
        let shown = match *panel {
            ViewerUiPanel::PauseOverlay => true,
            ViewerUiPanel::StartOverlay => same(&screen, &ViewerUiPanel::StartOverlay),
            ViewerUiPanel::WindowRow(_)
            | ViewerUiPanel::WindowSessionBar
            | ViewerUiPanel::PluginRow(_)
            | ViewerUiPanel::PluginConfirm(_)
            | ViewerUiPanel::PluginDetail
            | ViewerUiPanel::PluginField(_)
            | ViewerUiPanel::PluginConfigActions
            | ViewerUiPanel::PluginLogs
            | ViewerUiPanel::SourceRow(_)
            | ViewerUiPanel::SourceField(_) => true,
            other if same(&other, &screen) => true,
            ViewerUiPanel::PauseMain
            | ViewerUiPanel::PauseSettings
            | ViewerUiPanel::PauseAnimations
            | ViewerUiPanel::PauseWindows
            | ViewerUiPanel::PausePlugins
            | ViewerUiPanel::PauseControls
            | ViewerUiPanel::Discover
            | ViewerUiPanel::PauseExperimental => false,
            _ => continue,
        };
        node.display = crate::display_if(shown);
    }
    let mut texts = world.query_filtered::<&mut Text, With<ViewerUiText>>();
    for mut text in texts.iter_mut(world) {
        if text.0.is_empty() {
            text.0 = STAND_IN_TEXT.to_owned();
        }
    }
    // Layout, then text measured in it, then layout again with the text.
    for _ in 0..4 {
        app.update();
    }
}

/// The laid-out rect of `entity`, in window pixels.
fn rect(world: &World, entity: Entity) -> Rect {
    let node = world.get::<ComputedNode>(entity).expect("laid out");
    let center = world
        .get::<UiGlobalTransform>(entity)
        .expect("placed")
        .translation;
    Rect::from_center_size(center, node.size())
}

/// Whether `entity` sits inside `ancestor`.
fn inside(world: &World, entity: Entity, ancestor: Entity) -> bool {
    let mut current = entity;
    while let Some(parent) = world.get::<ChildOf>(current) {
        if parent.parent() == ancestor {
            return true;
        }
        current = parent.parent();
    }
    false
}

/// The footer keys of the panel `panel` marked like `footer`.
fn footer_keys(world: &mut World, panel: Entity, footer: Footer) -> Vec<Entity> {
    let marked: Vec<Entity> = match footer {
        Footer::Viewer(action) => world
            .query::<(Entity, &ViewerUiButton)>()
            .iter(world)
            .filter(|(_, marker)| match (**marker, action) {
                (ViewerUiButton::Discover(a), ViewerUiButton::Discover(b)) => a == b,
                _ => same(*marker, &action),
            })
            .map(|(entity, _)| entity)
            .collect(),
        Footer::Sheet(action) => world
            .query::<(Entity, &ControlsSheetButton)>()
            .iter(world)
            .filter(|(_, marker)| **marker == action)
            .map(|(entity, _)| entity)
            .collect(),
    };
    marked
        .into_iter()
        .filter(|entity| inside(world, *entity, panel))
        .collect()
}

fn check_footers(size: UVec2) {
    let mut app = layout_app(size);
    let dock_top = hud_dock_rect(size.as_vec2()).min.y;
    for screen in SCREENS {
        show(&mut app, screen.panel);
        let world = app.world_mut();
        let panel = world
            .query_filtered::<(Entity, &ViewerUiPanel), With<Chassis>>()
            .iter(world)
            .find(|(_, panel)| same(*panel, &screen.panel))
            .map(|(entity, _)| entity)
            .expect("the screen has a chassis panel");
        let panel_rect = rect(world, panel);
        assert!(
            panel_rect.height() > 0.0,
            "{} at {size}: not laid out",
            screen.name
        );
        for (index, &footer) in screen.footer.iter().enumerate() {
            let keys = footer_keys(world, panel, footer);
            assert_eq!(
                keys.len(),
                1,
                "{} at {size}: footer key {index} found {} times",
                screen.name,
                keys.len()
            );
            let key = rect(world, keys[0]);
            let label = format!("{} at {size}: footer key {index} at {key:?}", screen.name);
            assert!(
                key.height() >= MIN_KEY_HEIGHT,
                "{label} is squashed below {MIN_KEY_HEIGHT}px"
            );
            assert!(
                key.min.x >= panel_rect.min.x - 0.5
                    && key.max.x <= panel_rect.max.x + 0.5
                    && key.min.y >= panel_rect.min.y - 0.5
                    && key.max.y <= panel_rect.max.y + 0.5,
                "{label} spills out of its panel {panel_rect:?}"
            );
            assert!(
                key.max.y <= dock_top,
                "{label} reaches under the dock, which starts at {dock_top}"
            );
        }
    }
}

#[test]
fn footer_keys_fit_their_panels_above_the_dock_in_a_small_window() {
    check_footers(UVec2::new(960, 540));
}

#[test]
fn footer_keys_fit_their_panels_above_the_dock_in_a_large_window() {
    check_footers(UVec2::new(1440, 900));
}

#[test]
fn discovery_review_and_actions_stay_visible_with_thirty_urls() {
    use crate::discovery_panel::{self as discover, Action, Label, Panel, Thumbnail};
    for size in [UVec2::new(1920, 1080), UVec2::new(960, 540)] {
        let mut app = layout_app(size);
        app.init_resource::<Panel>().add_systems(
            Update,
            (discover::display, discover::fit_thumbnail, mark_drawn),
        );
        let world = app.world_mut();
        world.resource_mut::<PauseMenuState>().open_discovery();
        assert_eq!(
            world.resource::<PauseMenuState>().screen,
            crate::PauseScreen::Discover
        );
        let mut panel = world.resource_mut::<Panel>();
        panel.open_target("a".into());
        panel.preview = Some(spatial_api::DiscoveryPreview {
            preview_id: "preview".into(),
            pools: vec![spatial_api::PoolPreview {
                pool_id: "pool".into(),
                resolved_urls: (0..30)
                    .map(|i| format!("https://example.org/gallery/{i}"))
                    .collect(),
                disabled_reason: None,
            }],
        });
        panel.item = Some(spatial_api::ReviewItem {
            digest: "a".into(),
            plugin_id: "p".into(),
            source_url: format!("https://example.org/{}", "w".repeat(2048)),
            width: 800,
            height: 600,
            format: "jpg".into(),
            bytes: 100,
            score: Some(spatial_api::CandidateScore {
                match_score: 0.67,
                delta: 0.11,
                match_floor: Some(0.72),
                near_duplicate_cosine: Some(0.999),
                ..default()
            }),
            dhash: Some(0),
            perceptual_duplicate: true,
        });
        panel.offer.semantic_target = true;
        panel.offer.crawlers.push(spatial_api::CrawlerOffer {
            generation: (1, 1),
            plugin_id: "p".into(),
            label: "Gallery".into(),
        });
        let editor = panel.target.as_mut().unwrap();
        editor.visible = false;
        editor.info = Some(default());
        editor.summary = Some(spatial_api::TargetStateSummary {
            recipe: spatial_api::TargetRecipe {
                force: editor.force,
                directions: editor.rows.clone(),
                ..default()
            },
            ..default()
        });
        panel.shown = Some("a".into());
        let image = world
            .query_filtered::<Entity, With<Thumbnail>>()
            .single(world)
            .unwrap();
        let mut node = world.get_mut::<Node>(image).unwrap();
        node.display = Display::Flex;
        node.aspect_ratio = Some(4. / 3.);
        show(&mut app, ViewerUiPanel::Discover);
        let world = app.world_mut();
        let viewport = Rect::from_corners(
            Vec2::ZERO,
            Vec2::new(size.x as f32, hud_dock_rect(size.as_vec2()).min.y),
        );
        let frame = world.get::<ChildOf>(image).unwrap().parent();
        let image_rect = rect(world, image);
        assert!(
            image_rect.height() > 64.
                && image_rect.intersect(viewport) == image_rect
                && image_rect.intersect(rect(world, frame)) == image_rect,
            "{size}: {image_rect:?}, frame {:?}",
            rect(world, frame)
        );
        let mut actions = 0;
        for (entity, button) in world.query::<(Entity, &ViewerUiButton)>().iter(world) {
            if matches!(
                button,
                ViewerUiButton::Discover(
                    Action::Approve
                        | Action::Reject
                        | Action::Skip
                        | Action::Undo
                        | Action::Destination
                )
            ) {
                let r = rect(world, entity);
                assert!(
                    r.height() >= MIN_KEY_HEIGHT
                        && r.intersect(viewport) == r
                        && r.min.y >= image_rect.max.y,
                    "{size}: {r:?}"
                );
                actions += 1;
            }
        }
        assert_eq!(actions, 5);
        for (entity, label, text, info) in world
            .query::<(Entity, &Label, &Text, &TextLayoutInfo)>()
            .iter(world)
        {
            match label {
                Label::Preview => {
                    assert_eq!(text.matches("https://").count(), 5);
                    assert!(text.ends_with("+25 more"));
                }
                Label::Item => {
                    for word in [
                        "Why this one",
                        "Target drift",
                        "Near duplicate",
                        "dHash",
                        "cosine",
                    ] {
                        assert!(text.contains(word));
                    }
                    let r = rect(world, entity);
                    assert!(
                        r.width() > 0.
                            && info.size.y <= r.height() + 0.5
                            && info.size.x <= r.width() + 0.5
                            && r.intersect(viewport) == r,
                        "{size}: {r:?}, {:?}",
                        info.size
                    );
                }
                _ => {}
            }
        }
    }
}

#[test]
fn approval_text_wraps_a_long_unspaced_permission_inside_its_column() {
    let host = format!("{}.example", "a".repeat(112));
    assert_eq!(host.len(), 120);
    for size in [UVec2::new(600, 540), UVec2::new(1440, 900)] {
        let mut app = layout_app(size);
        let world = app.world_mut();
        let mut panels = world.query::<(&mut Node, &ViewerUiPanel)>();
        for (mut node, panel) in panels.iter_mut(world) {
            if matches!(
                panel,
                ViewerUiPanel::PluginPlan
                    | ViewerUiPanel::PluginPlanNode(0)
                    | ViewerUiPanel::PluginPlanPager
            ) {
                node.display = Display::Flex;
            }
        }
        let mut texts = world.query::<(&mut Text, &ViewerUiText)>();
        for (mut text, kind) in texts.iter_mut(world) {
            if is_approval_text(kind) {
                text.0 = format!("Permissions (1):\n- net:{host}");
            }
        }
        show(&mut app, ViewerUiPanel::PausePlugins);

        let world = app.world_mut();
        let lines: Vec<(Entity, LineBreak)> = world
            .query::<(Entity, &ViewerUiText, &TextLayout)>()
            .iter(world)
            .filter(|(_, kind, _)| is_approval_text(kind))
            .map(|(entity, _, layout)| (entity, layout.linebreak))
            .collect();
        // Summary, pager, disclosure, preflight and loss, and four per node.
        assert_eq!(lines.len(), 5 + 4 * crate::plugins_panel::PLAN_ROWS);
        let mut shown = 0;
        for (entity, linebreak) in lines {
            assert_eq!(linebreak, LineBreak::WordOrCharacter, "{entity}");
            let node = world.get::<Node>(entity).expect("a node");
            assert_eq!(node.min_width, Val::Px(0.0), "{entity}");
            assert_eq!(node.max_width, Val::Percent(100.0), "{entity}");
            let text = rect(world, entity);
            if text.width() == 0.0 {
                continue;
            }
            shown += 1;
            let column = world.get::<ChildOf>(entity).expect("in a column").parent();
            let column = rect(world, column);
            let laid_out = world.get::<TextLayoutInfo>(entity).expect("set").size;
            assert!(
                text.min.x >= column.min.x - 0.5 && text.max.x <= column.max.x + 0.5,
                "{entity} at {size}: {text:?} leaves its column {column:?}"
            );
            assert!(
                laid_out.x <= text.width() + 0.5,
                "{entity} at {size}: text {laid_out} overruns {text:?}"
            );
            assert!(column.max.x <= size.x as f32, "{entity} at {size}");
        }
        // The first node's four lines and the five outside the nodes.
        assert_eq!(shown, 9, "at {size}");
    }
}

fn is_approval_text(kind: &ViewerUiText) -> bool {
    matches!(
        kind,
        ViewerUiText::PluginPlanSummary
            | ViewerUiText::PluginPlanMore
            | ViewerUiText::PluginPlanDisclosure
            | ViewerUiText::PluginPlanPreflight
            | ViewerUiText::PluginPlanLoss
            | ViewerUiText::PluginPlanNodeTitle(_)
            | ViewerUiText::PluginPlanNodeMeta(_)
            | ViewerUiText::PluginPlanNodePermissions(_)
            | ViewerUiText::PluginPlanNodeAdded(_)
    )
}

#[test]
fn the_task_list_scrolls_and_keeps_its_footer_in_reach_at_the_smallest_window() {
    use crate::session_hud::{
        fit_session_popover, spawn_session_hud, SessionHudButton, SessionPill, SessionPillLane,
        SessionTaskList, MAX_POPOVER_ROWS,
    };
    use crate::{update_session_hud, SessionHudState};
    use bevy::ui::UiSystems;
    use bevy::window::PrimaryWindow;
    use spatial_api::{TaskEntry, TaskState, TaskSummary};

    // The viewer's smallest window.
    let size = UVec2::new(960, 540);
    let mut app = layout_app(size);
    app.world_mut().spawn((
        Window {
            resolution: (size.x, size.y).into(),
            ..default()
        },
        PrimaryWindow,
    ));
    let tasks: Vec<TaskEntry> = (0..MAX_POPOVER_ROWS + 3)
        .map(|index| TaskEntry {
            id: format!("t{index}"),
            label: format!("Embedding batch {index}"),
            state: TaskState::Waiting,
            reason: Some("Waiting for GPU memory to free up".to_owned()),
            done: 1,
            total: 4,
            lane: "gpu".to_owned(),
            can_pause: true,
            can_cancel: true,
            ..default()
        })
        .collect();
    app.insert_resource(SessionHudState {
        tasks: Some(TaskSummary {
            rev: 1,
            running: 0,
            queued: tasks.len() as u32,
            paused: 0,
            done: tasks.len() as u64,
            total: 4 * tasks.len() as u64,
            tasks,
            resources: None,
        }),
        popover_open: true,
        ..default()
    })
    .add_systems(Update, update_session_hud)
    .add_systems(PostUpdate, fit_session_popover.before(UiSystems::Prepare));
    app.world_mut()
        .commands()
        .spawn(Node {
            width: Val::Percent(100.0),
            height: Val::Percent(100.0),
            ..default()
        })
        .with_children(spawn_session_hud);
    app.world_mut().flush();
    // Where the dock fitting puts the lane in the real HUD.
    let world = app.world_mut();
    let mut lanes = world.query_filtered::<&mut Node, With<SessionPillLane>>();
    let mut lane = lanes.single_mut(world).unwrap();
    lane.left = Val::Px(330.0);
    lane.width = Val::Px(300.0);
    for _ in 0..6 {
        app.update();
    }

    let world = app.world_mut();
    let popover = world
        .query::<(Entity, &crate::session_hud::SessionPart)>()
        .iter(world)
        .find(|(_, part)| **part == crate::session_hud::SessionPart::Popover)
        .map(|(entity, _)| entity)
        .unwrap();
    let popover = rect(world, popover);
    let pill = world
        .query_filtered::<Entity, With<SessionPill>>()
        .single(world)
        .unwrap();
    let pill = rect(world, pill);
    assert!(popover.height() > 0.0, "the list is open: {popover:?}");
    assert!(popover.min.y >= 0.0, "inside the window: {popover:?}");
    assert!(popover.max.y <= pill.min.y, "above the pill: {popover:?}");

    let (list, list_node) = world
        .query_filtered::<(Entity, &ComputedNode), With<SessionTaskList>>()
        .single(world)
        .map(|(entity, node)| (entity, *node))
        .unwrap();
    assert!(
        list_node.content_size.y > list_node.size().y + 1.0,
        "the rows outgrow this window, so the list scrolls: content {} in {}",
        list_node.content_size.y,
        list_node.size().y
    );
    let list = rect(world, list);
    assert!(list.max.y <= popover.max.y + 0.5);

    let keys: Vec<(SessionHudButton, Entity)> = world
        .query::<(Entity, &SessionHudButton)>()
        .iter(world)
        .filter(|(_, button)| matches!(button, SessionHudButton::LendGpu | SessionHudButton::Close))
        .map(|(entity, button)| (*button, entity))
        .collect();
    assert_eq!(keys.len(), 2);
    for (button, entity) in keys {
        let key = rect(world, entity);
        assert!(key.height() >= 20.0 - 0.5, "{button:?} squashed: {key:?}");
        assert!(
            key.min.x >= popover.min.x - 0.5
                && key.max.x <= popover.max.x + 0.5
                && key.min.y >= list.max.y - 0.5
                && key.max.y <= popover.max.y + 0.5,
            "{button:?} at {key:?} is cut off by the popover {popover:?}"
        );
    }
}

#[test]
fn the_combobox_scrim_takes_a_click_meant_for_a_menu_key_under_it() {
    use crate::choice_control::{spawn_menu_combobox, ComboScrim};
    use bevy::input::mouse::MouseButtonInput;
    use bevy::input::ButtonState;
    use bevy::window::PrimaryWindow;

    let size = UVec2::new(960, 540);
    let mut app = layout_app(size);
    // Focus skips nodes that are not drawn. With no renderer to work that
    // out, a node is drawn unless it is hidden itself.
    app.add_systems(PostUpdate, mark_drawn);
    let window = app
        .world_mut()
        .spawn((
            Window {
                resolution: (size.x, size.y).into(),
                ..default()
            },
            PrimaryWindow,
        ))
        .id();
    app.world_mut()
        .commands()
        .spawn(Node {
            position_type: PositionType::Absolute,
            width: Val::Percent(100.0),
            height: Val::Percent(100.0),
            ..default()
        })
        .with_children(spawn_menu_combobox);
    app.world_mut().flush();
    show(&mut app, ViewerUiPanel::StartOverlay);

    let world = app.world_mut();
    let load = world
        .query::<(Entity, &ViewerUiButton)>()
        .iter(world)
        .find(|(_, button)| matches!(button, ViewerUiButton::StartLoadFolders))
        .map(|(entity, _)| entity)
        .unwrap();
    let scrim = world
        .query_filtered::<Entity, With<ComboScrim>>()
        .single(world)
        .unwrap();
    let target = rect(world, load).center();
    world
        .get_mut::<Window>(window)
        .unwrap()
        .set_cursor_position(Some(target));

    let press = |app: &mut App| {
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Pressed,
            window,
        });
        app.update();
        let world = app.world();
        (
            *world.get::<Interaction>(load).unwrap(),
            *world.get::<Interaction>(scrim).unwrap(),
        )
    };
    let release = |app: &mut App| {
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Released,
            window,
        });
        app.update();
    };

    // The list shut: the key takes the press.
    assert_eq!(press(&mut app).0, Interaction::Pressed, "the key is live");
    release(&mut app);

    // The list open: the scrim over the window takes it instead.
    app.world_mut().get_mut::<Node>(scrim).unwrap().display = Display::Flex;
    app.update();
    let (key, on_scrim) = press(&mut app);
    assert_eq!(on_scrim, Interaction::Pressed);
    assert_eq!(key, Interaction::None, "the key under the scrim stays idle");
}

#[test]
fn task_popover_keeps_width_and_x_position_when_pill_text_and_rows_change() {
    use crate::session_hud::{
        fit_session_popover, spawn_session_hud, SessionPart, SessionPillLane,
    };
    use crate::{update_session_hud, SessionHudState};
    use bevy::ui::UiSystems;
    use bevy::window::PrimaryWindow;
    use spatial_api::{TaskEntry, TaskState, TaskSummary};

    let size = UVec2::new(1280, 720);
    let mut app = layout_app(size);
    app.world_mut().spawn((
        Window {
            resolution: (size.x, size.y).into(),
            ..default()
        },
        PrimaryWindow,
    ));
    app.insert_resource(SessionHudState {
        tasks: Some(TaskSummary {
            rev: 1,
            running: 1,
            queued: 0,
            paused: 0,
            done: 10,
            total: 100,
            tasks: vec![TaskEntry {
                id: "a".into(),
                label: "Scan".into(),
                state: TaskState::Running,
                reason: None,
                done: 10,
                total: 100,
                lane: "cpu".into(),
                can_pause: true,
                can_cancel: true,
                ..default()
            }],
            resources: None,
        }),
        popover_open: true,
        ..default()
    })
    .add_systems(Update, update_session_hud)
    .add_systems(PostUpdate, fit_session_popover.before(UiSystems::Prepare));
    app.world_mut()
        .commands()
        .spawn(Node {
            width: Val::Percent(100.0),
            height: Val::Percent(100.0),
            ..default()
        })
        .with_children(spawn_session_hud);
    app.world_mut().flush();
    {
        let world = app.world_mut();
        let mut lanes = world.query_filtered::<&mut Node, With<SessionPillLane>>();
        let mut lane = lanes.single_mut(world).unwrap();
        lane.left = Val::Px(340.0);
        lane.width = Val::Px(600.0);
    }
    for _ in 0..4 {
        app.update();
    }
    let popover_rect = |world: &mut World| {
        let entity = world
            .query::<(Entity, &SessionPart)>()
            .iter(world)
            .find(|(_, part)| **part == SessionPart::Popover)
            .map(|(entity, _)| entity)
            .unwrap();
        rect(world, entity)
    };
    let short = popover_rect(app.world_mut());

    // Switch to much longer pill summary and a long unspaced reason string.
    app.world_mut().resource_mut::<SessionHudState>().tasks = Some(TaskSummary {
        rev: 2,
        running: 2,
        queued: 3,
        paused: 1,
        done: 1234,
        total: 9121,
        tasks: vec![TaskEntry {
            id: "embed".into(),
            label: "Embedding media across multiple folders".into(),
            state: TaskState::Waiting,
            reason: Some("Waiting_for_GPU_memory_very_long_unbroken_token_1234567890".into()),
            done: 1234,
            total: 9121,
            lane: "gpu".into(),
            can_pause: true,
            can_cancel: true,
            ..default()
        }],
        resources: None,
    });
    // Even on the very first layout pass after the pill text grows, width and x must hold.
    app.update();
    let immediate = popover_rect(app.world_mut());
    for _ in 0..3 {
        app.update();
    }
    let settled = popover_rect(app.world_mut());
    for sample in [immediate, settled] {
        assert!(
            (sample.width() - short.width()).abs() < 0.01,
            "width drifted: short={short:?}, sample={sample:?}"
        );
        assert!(
            (sample.min.x - short.min.x).abs() < 0.01,
            "left drifted: short={short:?}, sample={sample:?}"
        );
    }
}

#[test]
fn long_text_in_source_and_plugin_wells_stays_clipped_inside_the_panel() {
    use crate::choice_control::FieldPart;

    let size = UVec2::new(960, 540);
    let mut app = layout_app(size);
    let long_value = "https://catalog.example.test/very/deep/nested/collection/with/many/segments/and/parameters?token=abcdef0123456789";

    {
        let world = app.world_mut();
        for (mut node, panel) in world.query::<(&mut Node, &ViewerUiPanel)>().iter_mut(world) {
            if matches!(
                panel,
                ViewerUiPanel::SourceFieldPart(0, FieldPart::Well)
                    | ViewerUiPanel::PluginFieldPart(0, FieldPart::Well)
            ) {
                node.display = Display::Flex;
            }
        }
        for (mut text, kind) in world.query::<(&mut Text, &ViewerUiText)>().iter_mut(world) {
            if matches!(
                kind,
                ViewerUiText::SourceFieldValue(0) | ViewerUiText::PluginFieldValue(0)
            ) {
                text.0 = long_value.to_owned();
            }
        }
    }

    for (name, screen, is_well) in [
        (
            "sources",
            ViewerUiPanel::StartOverlay,
            (|panel: &ViewerUiPanel| {
                matches!(panel, ViewerUiPanel::SourceFieldPart(0, FieldPart::Well))
            }) as fn(&ViewerUiPanel) -> bool,
        ),
        (
            "plugins",
            ViewerUiPanel::PausePlugins,
            (|panel: &ViewerUiPanel| {
                matches!(panel, ViewerUiPanel::PluginFieldPart(0, FieldPart::Well))
            }) as fn(&ViewerUiPanel) -> bool,
        ),
    ] {
        show(&mut app, screen);
        let world = app.world_mut();
        let panel_entity = world
            .query_filtered::<(Entity, &ViewerUiPanel), With<Chassis>>()
            .iter(world)
            .find(|(_, panel)| same(*panel, &screen))
            .map(|(entity, _)| entity)
            .expect("screen chassis");
        let well_entity = world
            .query::<(Entity, &ViewerUiPanel)>()
            .iter(world)
            .find(|(_, panel)| is_well(panel))
            .map(|(entity, _)| entity)
            .expect("field well");
        let panel_rect = rect(world, panel_entity);
        let well_rect = rect(world, well_entity);
        assert!(
            well_rect.width() <= 260.0,
            "{name}: well expanded with long text to {well_rect:?}"
        );
        assert!(
            well_rect.max.x <= panel_rect.max.x + 0.5,
            "{name}: well {well_rect:?} spilled outside panel {panel_rect:?}"
        );
    }
}

fn mark_drawn(mut nodes: Query<(&Visibility, &mut InheritedVisibility), With<Node>>) {
    for (visibility, mut inherited) in &mut nodes {
        let next = if *visibility == Visibility::Hidden {
            InheritedVisibility::HIDDEN
        } else {
            InheritedVisibility::VISIBLE
        };
        inherited.set_if_neq(next);
    }
}

#[test]
fn discovery_target_workspace_fits_large_and_small_windows() {
    use crate::discovery_panel::{self as discover, Action, Panel, TargetView};
    for size in [UVec2::new(1920, 1080), UVec2::new(960, 540)] {
        let mut app = layout_app(size);
        app.init_resource::<Panel>()
            .add_systems(Update, (discover::display, mark_drawn));
        let w = app.world_mut();
        w.resource_mut::<PauseMenuState>().open_discovery();
        let mut panel = w.resource_mut::<Panel>();
        panel.offer.semantic_target = true;
        panel.offer.crawlers.push(spatial_api::CrawlerOffer {
            generation: (1, 1),
            plugin_id: "gallery".into(),
            label: "Photos".into(),
        });
        panel.open_target("seed".into());
        let t = panel.target.as_mut().unwrap();
        t.info = Some(spatial_api::TargetSessionInfo {
            frame_revision: 1,
            space_label: "Images".into(),
            ..default()
        });
        t.summary = Some(spatial_api::TargetStateSummary {
            match_floor: Some(0.81),
            ..default()
        });
        show(&mut app, ViewerUiPanel::Discover);
        let w = app.world_mut();
        let screen = Rect::from_corners(
            Vec2::ZERO,
            Vec2::new(size.x as f32, hud_dock_rect(size.as_vec2()).min.y),
        );
        let view = w
            .query_filtered::<Entity, With<TargetView>>()
            .single(w)
            .unwrap();
        let bounds = rect(w, view);
        assert!(
            bounds.height() > 90. && bounds.width() > 240. && bounds.intersect(screen) == bounds,
            "{size}: {bounds:?}"
        );
        let mut visible = 0;
        for (entity, button) in w.query::<(Entity, &ViewerUiButton)>().iter(w) {
            if matches!(
                button,
                ViewerUiButton::Discover(Action::Add | Action::Review | Action::Neighbors)
            ) {
                let r = rect(w, entity);
                assert!(
                    r.height() >= MIN_KEY_HEIGHT && r.intersect(screen) == r,
                    "{size}: {r:?}"
                );
                visible += 1;
            }
        }
        assert_eq!(visible, 3);
    }
}
