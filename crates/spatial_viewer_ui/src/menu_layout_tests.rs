//! Lays out every pause screen with Bevy's own UI layout, at small and
//! large window sizes, and checks that each screen's footer keys stay whole,
//! inside their panel and clear of the dock, whose Menu key would otherwise
//! take a click meant for them.

use bevy::asset::AssetPlugin;
use bevy::camera::{ComputedCameraValues, RenderTargetInfo, Viewport};
use bevy::input::InputPlugin;
use bevy::prelude::*;
use bevy::text::{LineBreak, TextLayoutInfo, TextPlugin};
use bevy::ui::{FocusPolicy, RelativeCursorPosition, UiGlobalTransform, UiPlugin};

use crate::controls_sheet::ControlsSheetButton;
use crate::hud_frame::hud_dock_rect;
use crate::hud_style::{Chassis, HudStylePlugin};
use crate::{
    spawn_pause_overlay, spawn_start_overlay, HoverTip, MenuStylePlugin, PauseMenuState,
    ViewerUiButton, ViewerUiPanel, ViewerUiText,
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
        name: "scenery",
        panel: ViewerUiPanel::PauseScenery,
        footer: &[Footer::Viewer(ViewerUiButton::PauseBack)],
    },
    Screen {
        name: "components",
        panel: ViewerUiPanel::PauseComponents,
        footer: &[Footer::Viewer(ViewerUiButton::PauseBack)],
    },
    Screen {
        name: "discover",
        panel: ViewerUiPanel::Discover,
        footer: &[],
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
    let mut app = layout_fixture();
    app.world_mut().spawn((Camera2d, layout_camera(size)));
    app.world_mut()
        .commands()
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

fn layout_fixture() -> App {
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
    app
}

fn layout_camera(size: UVec2) -> Camera {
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
    }
}

#[test]
fn pause_main_leaves_no_partial_speed_readout_or_edit_keys() {
    for (size, overlaps) in [
        (UVec2::new(960, 540), true),
        (UVec2::new(1600, 1000), false),
    ] {
        let mut app = layout_fixture();
        app.add_systems(
            PostUpdate,
            crate::hud_frame::hide_pause_occluded_pills.after(bevy::ui::UiSystems::Layout),
        );
        let world = app.world_mut();
        crate::spawn_viewer_ui(&mut world.commands());
        world.flush();
        *world.query::<&mut Camera>().single_mut(world).unwrap() = layout_camera(size);
        let panel = |world: &mut World, expected: ViewerUiPanel| {
            world
                .query::<(Entity, &ViewerUiPanel)>()
                .iter(world)
                .find_map(|(entity, panel)| same(panel, &expected).then_some(entity))
                .unwrap()
        };
        let speed = panel(world, ViewerUiPanel::PerformancePill);
        let edit = panel(world, ViewerUiPanel::EditPill);
        let menu = panel(world, ViewerUiPanel::PauseMain);

        show(&mut app, ViewerUiPanel::PauseMain);
        let world = app.world();
        let menu_rect = rect(world, menu);
        assert_eq!(menu_rect.center().x, size.x as f32 * 0.5);
        let before_resume = [speed, edit].map(|pill| rect(world, pill));
        for (pill, bounds) in [speed, edit].into_iter().zip(before_resume) {
            assert_eq!(!bounds.intersect(menu_rect).is_empty(), overlaps);
            let visibility = if overlaps {
                Visibility::Hidden
            } else {
                Visibility::Inherited
            };
            assert_eq!(
                *world.get::<Visibility>(pill).unwrap(),
                visibility,
                "{size}: {bounds:?} and {menu_rect:?}"
            );
        }

        app.world_mut().get_mut::<Node>(menu).unwrap().display = Display::None;
        app.update();
        let world = app.world();
        for (pill, bounds) in [speed, edit].into_iter().zip(before_resume) {
            assert_eq!(
                *world.get::<Visibility>(pill).unwrap(),
                Visibility::Inherited
            );
            assert_eq!(rect(world, pill), bounds);
        }
    }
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
            | ViewerUiPanel::SourceField(_)
            | ViewerUiPanel::Components(_) => true,
            other if same(&other, &screen) => true,
            ViewerUiPanel::PauseMain
            | ViewerUiPanel::PauseSettings
            | ViewerUiPanel::PauseAnimations
            | ViewerUiPanel::PauseWindows
            | ViewerUiPanel::PausePlugins
            | ViewerUiPanel::PauseControls
            | ViewerUiPanel::Discover
            | ViewerUiPanel::PauseExperimental
            | ViewerUiPanel::PauseScenery
            | ViewerUiPanel::PauseComponents => false,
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
fn graphics_controls_and_wrapped_readouts_live_only_in_settings() {
    use crate::graphics_panel::GraphicsReadout;
    use crate::hud_style::EngravedLabel;
    use crate::menu_style::MenuScrollBody;
    use crate::{update_graphics_ui, GraphicsSettings, GraphicsStatus, PauseScreen};

    let gpu = "AMD Ryzen 9 9950X3D 16-Core Processor (RADV RAPHAEL_MENDOCINO)";
    let lighting = "Raster · Solari disabled on integrated GPUs";
    let mut app = layout_app(UVec2::new(960, 540));
    app.init_resource::<GraphicsSettings>()
        .insert_resource(GraphicsStatus {
            gpu_name: gpu.to_owned(),
            solari_unavailable: Some("Solari disabled on integrated GPUs"),
            lighting,
        })
        .add_systems(Update, update_graphics_ui);
    show(&mut app, ViewerUiPanel::PauseSettings);

    let world = app.world_mut();
    let body = world
        .query::<(Entity, &MenuScrollBody)>()
        .iter(world)
        .find_map(|(entity, body)| (body.0 == PauseScreen::Settings).then_some(entity))
        .expect("Settings scroll body");
    let viewport = rect(world, body);
    let mut tray = |title| {
        let headings: Vec<_> = world
            .query::<(Entity, &EngravedLabel)>()
            .iter(world)
            .filter_map(|(entity, label)| (label.text == title).then_some(entity))
            .filter(|entity| inside(world, *entity, body))
            .collect();
        assert_eq!(headings.len(), 1, "{title}");
        world.get::<ChildOf>(headings[0]).unwrap().parent()
    };
    let graphics = tray("Graphics");
    let display = tray("Display");

    for (action, section) in [
        (ViewerUiButton::SetResolutionScaleFromSlider, graphics),
        (ViewerUiButton::ToggleRasterShadowMaps, graphics),
        (ViewerUiButton::ToggleSolariLighting, graphics),
        (ViewerUiButton::SettingsFontOpen, display),
    ] {
        let entities: Vec<_> = world
            .query::<(Entity, &ViewerUiButton)>()
            .iter(world)
            .filter_map(|(entity, button)| same(button, &action).then_some(entity))
            .collect();
        assert_eq!(entities.len(), 1);
        assert!(inside(world, entities[0], section));
    }

    for (readout, expected) in [
        (GraphicsReadout::Gpu, format!("GPU: {gpu}")),
        (GraphicsReadout::Lighting, format!("Lighting: {lighting}")),
    ] {
        let entities: Vec<_> = world
            .query::<(Entity, &GraphicsReadout, &Text, &TextLayout)>()
            .iter(world)
            .filter(|(_, kind, _, _)| **kind == readout)
            .collect();
        assert_eq!(entities.len(), 1, "{readout:?}");
        let (entity, _, text, layout) = entities[0];
        assert_eq!(text.0, expected);
        assert_eq!(layout.linebreak, LineBreak::WordOrCharacter);
        assert!(inside(world, entity, graphics));
        let bounds = rect(world, entity);
        let measured = world.get::<TextLayoutInfo>(entity).unwrap().size;
        assert!(measured.x > 0.0 && measured.x <= bounds.width() + 0.5);
        assert!(measured.y > 0.0 && measured.y <= bounds.height() + 0.5);
        assert!(bounds.min.x >= viewport.min.x - 0.5 && bounds.max.x <= viewport.max.x + 0.5);
        assert!(bounds.min.y >= viewport.min.y - 0.5 && bounds.max.y <= viewport.max.y + 0.5);
    }

    let experimental = world
        .query::<(Entity, &ViewerUiPanel)>()
        .iter(world)
        .find_map(|(entity, panel)| {
            matches!(panel, ViewerUiPanel::PauseExperimental).then_some(entity)
        })
        .unwrap();
    let dlss_buttons: Vec<_> = world
        .query::<(Entity, &ViewerUiButton)>()
        .iter(world)
        .filter_map(|(entity, button)| {
            matches!(
                button,
                ViewerUiButton::SetDlssQuality(_)
                    | ViewerUiButton::SetDlssFeature(_)
                    | ViewerUiButton::ToggleDlss5
                    | ViewerUiButton::SetDlss5Style(_)
                    | ViewerUiButton::SetExperimentalFromSlider(
                        crate::ExperimentalSlider::Dlss5Passes
                            | crate::ExperimentalSlider::Dlss5Strength
                    )
                    | ViewerUiButton::ToggleDlss5Temporal
            )
            .then_some(entity)
        })
        .collect();
    assert!(!dlss_buttons.is_empty());
    assert!(dlss_buttons
        .into_iter()
        .all(|entity| inside(world, entity, experimental)));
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

#[test]
fn the_scenery_screen_keeps_every_control_inside_its_panel_from_small_to_large_windows() {
    use crate::{Dial, SceneryControl, SceneryPart};

    for size in [UVec2::new(960, 540), UVec2::new(1600, 1000)] {
        let mut app = layout_app(size);
        let world = app.world_mut();
        // Show the rows only some backgrounds use, so the screen is at its
        // fullest.
        let mut panels = world.query::<(&mut Node, &ViewerUiPanel)>();
        for (mut node, panel) in panels.iter_mut(world) {
            if matches!(
                panel,
                ViewerUiPanel::Scenery(SceneryPart::FileRow | SceneryPart::RotationRow)
            ) {
                node.display = Display::Flex;
            }
        }
        show(&mut app, ViewerUiPanel::PauseScenery);

        let world = app.world_mut();
        let panel = world
            .query_filtered::<(Entity, &ViewerUiPanel), With<Chassis>>()
            .iter(world)
            .find(|(_, panel)| matches!(panel, ViewerUiPanel::PauseScenery))
            .map(|(entity, _)| entity)
            .expect("the scenery panel");
        let panel_rect = rect(world, panel);
        assert!(panel_rect.max.x <= size.x as f32 && panel_rect.min.x >= 0.0);

        let controls: Vec<(Entity, SceneryControl)> = world
            .query::<(Entity, &ViewerUiButton)>()
            .iter(world)
            .filter_map(|(entity, button)| match *button {
                ViewerUiButton::Scenery(control) => Some((entity, control)),
                _ => None,
            })
            .collect();
        assert!(controls.len() >= 30, "found {} controls", controls.len());
        let mut slider_rows = std::collections::HashMap::new();
        for (entity, control) in controls {
            assert!(inside(world, entity, panel), "{control:?} outside");
            let key = rect(world, entity);
            let label = format!("{control:?} at {size}: {key:?}");
            assert!(
                key.width() >= 24.0 && key.height() >= 20.0,
                "{label} squashed"
            );
            assert!(
                key.min.x >= panel_rect.min.x - 0.5 && key.max.x <= panel_rect.max.x + 0.5,
                "{label} spills out of {panel_rect:?}"
            );
            if let SceneryControl::Slider(dial) = control {
                assert!(key.width() >= 100.0, "{label} too narrow to drag");
                slider_rows.insert(dial, key.center().y.round() as i32);
            }
        }
        // The colour channels share one row, and the sun dials pair up.
        let row = |dial: Dial| slider_rows[&dial];
        assert_eq!(row(Dial::Red), row(Dial::Green), "at {size}");
        assert_eq!(row(Dial::Green), row(Dial::Blue), "at {size}");
        assert_eq!(row(Dial::Azimuth), row(Dial::Elevation), "at {size}");
        assert_eq!(row(Dial::Sunlight), row(Dial::Clouds), "at {size}");
        assert_eq!(row(Dial::Tide), row(Dial::Waves), "at {size}");
        assert_ne!(row(Dial::Azimuth), row(Dial::Sunlight), "at {size}");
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

// ---------------------------------------------------------------------------
// Discover & Semantic Target-Vector §14 headless UI layout & gating tests
// ---------------------------------------------------------------------------

mod discover_layout_tests {
    use super::*;
    use bevy::window::{PrimaryWindow, WindowResolution};
    use spatial_api::{
        CandidateScore, ControlValue, CrawlBudget, CrawlPool, CrawlUsage, CrawlerOffer,
        DiscoveryJob, DiscoveryOffer, DisplayCoord, PoolRow, ReviewItem, ReviewOrder,
        SamplerOption, SamplerState, SourceEntry, SourceSchema, TargetAxes, TargetDisplay,
        TargetNeighbor, TargetRunRef, TargetSessionInfo,
    };

    use crate::choice_control::{DiscoverComboState, MenuCombobox};
    use crate::discovery_panel::math::{safe_rect, CameraSnapshot, POLE_ANCHOR_RADIUS};
    use crate::discovery_panel::pools::{
        PoolsAddDrawer, PoolsAddToggleButton, PoolsFooterAgainButton, PoolsFooterPrimaryButton,
        PoolsFooterPrimaryLabel, PoolsFooterRankRow, PoolsFooterSummary, PoolsRightCol,
        PoolsSharedFilterKind, PoolsSharedFilterSlider, PoolsSharedFilterValue,
        PoolsSharedFiltersTrack, PoolsTrayRoot,
    };
    use crate::discovery_panel::preview::{
        PreviewCompactScoreRow, PreviewOpenAppButton, PreviewOverlayRoot, PreviewRail,
        PreviewSelectButton, PreviewWideScoreRow,
    };
    use crate::discovery_panel::review::{
        ReviewFooterDiscardAllButton, ReviewFooterDiscardText, ReviewFooterHintText,
        ReviewFooterPrimaryButton, ReviewFooterSelectedText, ReviewSizeLabel, ReviewSizeSlider,
        ReviewSortTrack, ReviewTileLine2Row, ReviewTileSlot, ReviewWorkspaceRoot,
    };
    use crate::discovery_panel::target::{
        TargetControlsColumn, TargetNoSeedView, TargetPoleOverlayButton, TargetStatusChip,
        TargetTagOverlay, TargetViewportContainer, TargetViewportOverlayLayout,
    };
    use crate::discovery_panel::{
        DiscoverActionBar, DiscoverBody, DiscoverHeaderTabs, DiscoverPanelPlugin,
        DiscoverPrimaryCta, DiscoverReviewTabBadge, DiscoverTabSegment, DiscoverUndoStrip,
        DiscoveryUiAction, DiscoveryWorkspace, HeldDiscardState, Panel, ReviewTileSize,
        SceneSeedSelection, TargetPhase,
    };
    use crate::hud_style::{HudInteraction, HudKey};
    use crate::input_bindings::{ControlBindings, ControlInputState};
    use crate::{
        update_pause_panels, update_start_panels, update_start_text, ControlPanelState,
        SourcesForm, TextEntry,
    };

    fn discover_app(size: UVec2, scale_factor: f32) -> App {
        let phys = UVec2::new(
            (size.x as f32 * scale_factor).round() as u32,
            (size.y as f32 * scale_factor).round() as u32,
        );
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
        .add_plugins((
            bevy::picking::PickingPlugin,
            bevy::picking::InteractionPlugin,
        ))
        .add_plugins((
            HudStylePlugin {
                user_theme_path: None,
            },
            MenuStylePlugin,
            DiscoverPanelPlugin,
        ))
        .init_resource::<crate::UiInputCapture>()
        .init_resource::<PauseMenuState>()
        .init_resource::<crate::RenderResolutionSettings>()
        .init_resource::<crate::AudioSettings>()
        .init_resource::<crate::TypingFocus>()
        .init_resource::<ControlPanelState>()
        .init_resource::<ControlBindings>()
        .init_resource::<ControlInputState>()
        .init_resource::<TextEntry>()
        .init_resource::<MenuCombobox>()
        .init_resource::<DiscoverComboState>()
        .init_resource::<SourcesForm>()
        .add_systems(
            Update,
            (update_pause_panels, crate::discovery_panel::display),
        );

        app.world_mut().spawn((
            Window {
                resolution: WindowResolution::new(phys.x, phys.y)
                    .with_scale_factor_override(scale_factor),
                ..default()
            },
            PrimaryWindow,
        ));
        app.world_mut().spawn((
            Camera2d,
            Camera {
                computed: ComputedCameraValues {
                    target_info: Some(RenderTargetInfo {
                        physical_size: phys,
                        scale_factor,
                    }),
                    ..default()
                },
                viewport: Some(Viewport {
                    physical_size: phys,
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
                crate::discovery_panel::spawn_entry(root);
            });
        app.world_mut().flush();
        app
    }

    fn settle(app: &mut App) {
        for _ in 0..5 {
            app.update();
        }
    }

    fn logical_rect(world: &World, entity: Entity) -> Rect {
        let node = world.get::<ComputedNode>(entity).expect("laid out");
        let inv = node.inverse_scale_factor();
        let center = world
            .get::<UiGlobalTransform>(entity)
            .expect("placed")
            .translation
            * inv;
        Rect::from_center_size(center, node.size() * inv)
    }

    fn approx_rect(a: Rect, b: Rect, tol: f32) -> bool {
        (a.min.x - b.min.x).abs() <= tol
            && (a.min.y - b.min.y).abs() <= tol
            && (a.max.x - b.max.x).abs() <= tol
            && (a.max.y - b.max.y).abs() <= tol
    }

    fn sample_offer(semantic: bool) -> DiscoveryOffer {
        DiscoveryOffer {
            crawlers: vec![CrawlerOffer {
                generation: (1, 1),
                plugin_id: "gallery".into(),
                label: "Gallery".into(),
            }],
            semantic_target: semantic,
            batch_commit: true,
        }
    }

    fn sample_session(mixed: bool) -> TargetSessionInfo {
        TargetSessionInfo {
            target_id: "tgt-1".into(),
            frame_revision: 1,
            target_revision: 2,
            space_label: if mixed {
                "Mixed timeline".into()
            } else {
                "Image space".into()
            },
            switch_to_image_space: mixed.then(|| "img-space".into()),
            axes: TargetAxes {
                sampler: "pca".into(),
                x_neg: "dark".into(),
                x_pos: "bright".into(),
                y_neg: "minimal".into(),
                y_pos: "busy".into(),
                z_neg: "sketch".into(),
                z_pos: "photo".into(),
                titles: [
                    "dark / bright".into(),
                    "minimal / busy".into(),
                    "sketch / photo".into(),
                ],
            },
            mean_neighbor_angle: 0.35,
            neighbors: vec![
                TargetNeighbor {
                    key: "nb-1.png".into(),
                    position: [0.8, 0.4, 0.2],
                    distance: 0.32,
                },
                TargetNeighbor {
                    key: "nb-2.png".into(),
                    position: [-0.5, 0.6, -0.3],
                    distance: 0.48,
                },
            ],
            samplers: vec![
                SamplerOption {
                    value: "pca".into(),
                    label: "PCA".into(),
                    state: SamplerState::Ready,
                },
                SamplerOption {
                    value: "umap".into(),
                    label: "UMAP".into(),
                    state: SamplerState::NeedsFit,
                },
            ],
            display: Some(TargetDisplay {
                frame_revision: 1,
                target_revision: 2,
                resultant: DisplayCoord::Available([0.6, 0.5, 0.62]),
                directions: vec![(1, DisplayCoord::Available([0.6, 0.5, 0.62]))],
            }),
            ..TargetSessionInfo::default()
        }
    }

    fn sample_pool(id: &str, from_catalog: bool, enabled: bool, uses_query: bool) -> PoolRow {
        PoolRow {
            pool: CrawlPool {
                entry: SourceEntry {
                    entry_id: id.into(),
                    plugin_id: "gallery".into(),
                    config: Default::default(),
                },
                enabled,
            },
            from_catalog,
            label: format!("Pool {id}"),
            summary: if uses_query {
                "Uses search query · up to 8 pages".into()
            } else {
                "Fixed gallery · up to 8 pages".into()
            },
            display_identity: format!("https://gallery.example/{id}/archive/page={{page}}"),
            uses_query,
            provider_available: true,
        }
    }

    fn sample_review_items(count: usize, targeted: bool) -> Vec<ReviewItem> {
        (0..count)
            .map(|i| ReviewItem {
                digest: format!("dig-{i:03}"),
                source_url: format!("https://gallery.example/item/{i}"),
                plugin_id: "gallery".into(),
                width: 1920,
                height: 1080,
                format: "png".into(),
                bytes: 2_500_000,
                staged_seq: (count - i) as u64,
                score: targeted.then(|| CandidateScore {
                    target: TargetRunRef {
                        target_id: "tgt-1".into(),
                        revision: 2,
                    },
                    digest: format!("dig-{i:03}"),
                    match_score: 0.92 - (i as f64) * 0.02,
                    seed_match: 0.745,
                    delta: 0.175 - (i as f64) * 0.02,
                    movement: 0.25,
                    target_drift: if i == 1 { 1.9 } else { 0.2 },
                    match_floor: Some(0.5),
                    near_duplicate_cosine: (i >= count.saturating_sub(2)).then_some(0.985),
                    duplicate_key: None,
                }),
                dhash: Some(i as u64),
                perceptual_duplicate: i == count.saturating_sub(1),
                media_type: "image".into(),
            })
            .collect()
    }

    fn active_primary_cta_rect(world: &mut World) -> Rect {
        let mut q =
            world.query_filtered::<(Entity, &Node, &ComputedNode), With<DiscoverPrimaryCta>>();
        let mut shown = Vec::new();
        for (e, _n, c) in q.iter(world) {
            if c.size().x > 1.0 && c.size().y > 1.0 {
                shown.push(e);
            }
        }
        assert_eq!(
            shown.len(),
            1,
            "expected exactly one visible DiscoverPrimaryCta, got {}",
            shown.len()
        );
        logical_rect(world, shown[0])
    }

    #[test]
    fn discover_shell_anchors_stay_identical_and_inside_menu_area_across_all_sizes_and_states() {
        for size in [
            UVec2::new(1920, 1080),
            UVec2::new(1440, 900),
            UVec2::new(960, 540),
        ] {
            let mut app = discover_app(size, 1.0);
            app.world_mut()
                .resource_mut::<PauseMenuState>()
                .open_discovery();
            {
                let mut panel = app.world_mut().resource_mut::<Panel>();
                panel.offer = sample_offer(true);
                panel.pools.destinations = vec![
                    "/home/user/Pictures/Keep".into(),
                    "/home/user/Pictures/Ref".into(),
                    "/home/user/Pictures/Inbox".into(),
                ];
                panel.pools.pools = vec![sample_pool("p1", false, true, true)];
                panel.review.items = sample_review_items(6, true);
                panel.review.total_pending = 6;
                panel.pending = 6;
            }
            let dock_top = hud_dock_rect(size.as_vec2()).min.y;

            let mut baseline_tabs: Option<Rect> = None;
            let mut baseline_cta: Option<Rect> = None;

            for state_name in [
                "target_seeded",
                "target_mixed",
                "target_noseed_empty",
                "target_noseed_selected",
                "pools_idle",
                "pools_running",
                "review_idle",
                "review_selected_and_held",
            ] {
                {
                    let mut panel = app.world_mut().resource_mut::<Panel>();
                    panel.review.held = None;
                    panel.pools.job = None;
                    match state_name {
                        "target_seeded" => {
                            panel.workspace = DiscoveryWorkspace::Target;
                            panel.target.seed_key = Some("seed.png".into());
                            panel
                                .target
                                .apply_session_info(sample_session(false), false);
                            panel.target.set_live_direction([0.6, 0.5, 0.62]);
                        }
                        "target_mixed" => {
                            panel.workspace = DiscoveryWorkspace::Target;
                            panel.target.apply_session_info(sample_session(true), false);
                        }
                        "target_noseed_empty" => {
                            panel.workspace = DiscoveryWorkspace::Target;
                            panel.target.phase = TargetPhase::NoSeed;
                            panel.target.session = None;
                            panel.scene_selection = SceneSeedSelection::default();
                        }
                        "target_noseed_selected" => {
                            panel.workspace = DiscoveryWorkspace::Target;
                            panel.target.phase = TargetPhase::NoSeed;
                            panel.scene_selection = SceneSeedSelection {
                                selected_count: 1,
                                point_key: Some("img-1".into()),
                                display_name: "sunset.png".into(),
                                eligible: true,
                            };
                        }
                        "pools_idle" => {
                            panel.workspace = DiscoveryWorkspace::Pools;
                        }
                        "pools_running" => {
                            panel.workspace = DiscoveryWorkspace::Pools;
                            panel.pools.job = Some(DiscoveryJob {
                                task_id: "job-1".into(),
                                usage: CrawlUsage {
                                    pages: 3,
                                    candidates: 40,
                                    bytes: 8 * 1_048_576,
                                },
                                budget: CrawlBudget::default(),
                                elapsed_ms: 4000,
                                staged: 6,
                                skipped: 2,
                                message: "Fetching".into(),
                                finished: false,
                                cancelled: false,
                                error: None,
                                pools: vec![],
                            });
                        }
                        "review_idle" => {
                            panel.workspace = DiscoveryWorkspace::Review;
                            panel.review.clear_selection();
                        }
                        "review_selected_and_held" => {
                            panel.workspace = DiscoveryWorkspace::Review;
                            panel.review.selected.insert("dig-000".into());
                            panel.review.selected.insert("dig-001".into());
                            panel.review.held = Some(HeldDiscardState {
                                undo_token: "tok-1".into(),
                                saved: 2,
                                destination_id: "/home/user/Pictures/Keep".into(),
                                discarded: 4,
                                remaining_ms: 60_000,
                                synced_at_secs: 0.0,
                            });
                        }
                        _ => unreachable!(),
                    }
                }
                settle(&mut app);

                let world = app.world_mut();
                let modal_entity = world
                    .query_filtered::<(Entity, &ViewerUiPanel), With<Chassis>>()
                    .iter(world)
                    .find(|(_, p)| matches!(p, ViewerUiPanel::Discover))
                    .map(|(e, _)| e)
                    .expect("Discover chassis");
                let modal_r = logical_rect(world, modal_entity);
                assert!(
                    modal_r.min.x >= -0.5
                        && modal_r.min.y >= -0.5
                        && modal_r.max.x <= size.x as f32 + 0.5
                        && modal_r.max.y <= dock_top + 0.5,
                    "{size} {state_name}: modal {modal_r:?} escapes menu area (dock_top={dock_top})"
                );

                let tabs_e = world
                    .query_filtered::<Entity, With<DiscoverHeaderTabs>>()
                    .single(world)
                    .unwrap();
                let tabs_r = logical_rect(world, tabs_e);
                let cta_r = active_primary_cta_rect(world);

                if let Some(ref base) = baseline_tabs {
                    assert!(
                        approx_rect(*base, tabs_r, 0.5),
                        "{size} {state_name}: tabs drifted from {base:?} to {tabs_r:?}"
                    );
                } else {
                    baseline_tabs = Some(tabs_r);
                }
                if let Some(ref base) = baseline_cta {
                    assert!(
                        approx_rect(*base, cta_r, 0.5),
                        "{size} {state_name}: primary CTA drifted from {base:?} to {cta_r:?}"
                    );
                } else {
                    baseline_cta = Some(cta_r);
                }

                // Undo strip must never overlap action bar or body when visible.
                if state_name == "review_selected_and_held" {
                    let body_e = world
                        .query_filtered::<Entity, With<DiscoverBody>>()
                        .single(world)
                        .unwrap();
                    let undo_e = world
                        .query_filtered::<Entity, With<DiscoverUndoStrip>>()
                        .single(world)
                        .unwrap();
                    let bar_e = world
                        .query_filtered::<Entity, With<DiscoverActionBar>>()
                        .single(world)
                        .unwrap();
                    let body_r = logical_rect(world, body_e);
                    let undo_r = logical_rect(world, undo_e);
                    let bar_r = logical_rect(world, bar_e);
                    assert!(
                        undo_r.height() >= 26.0,
                        "{size}: undo strip collapsed {undo_r:?}"
                    );
                    assert!(
                        undo_r.min.y >= body_r.max.y - 0.5 && undo_r.max.y <= bar_r.min.y + 0.5,
                        "{size}: undo strip {undo_r:?} overlaps body {body_r:?} or action bar {bar_r:?}"
                    );
                }
            }

            // Verify persistent Undo strip remains visible in ALL 3 workspaces (§8.5).
            for ws in [
                DiscoveryWorkspace::Target,
                DiscoveryWorkspace::Pools,
                DiscoveryWorkspace::Review,
            ] {
                app.world_mut().resource_mut::<Panel>().workspace = ws;
                settle(&mut app);
                let world = app.world_mut();
                let undo_node = world
                    .query_filtered::<&Node, With<DiscoverUndoStrip>>()
                    .single(world)
                    .unwrap();
                assert_eq!(
                    undo_node.display,
                    Display::Flex,
                    "{size}: Undo strip must stay visible in workspace {ws:?}"
                );
            }
        }
    }

    #[test]
    fn discover_target_overlays_never_overlap_and_track_1x_and_2x_scale_factor() {
        for (size, sf) in [
            (UVec2::new(1920, 1080), 1.0),
            (UVec2::new(1440, 900), 1.0),
            (UVec2::new(960, 540), 1.0),
            (UVec2::new(1440, 900), 2.0),
        ] {
            let mut app = discover_app(size, sf);
            app.world_mut()
                .resource_mut::<PauseMenuState>()
                .open_discovery();
            {
                let mut panel = app.world_mut().resource_mut::<Panel>();
                panel.offer = sample_offer(true);
                panel.workspace = DiscoveryWorkspace::Target;
                panel.target.seed_key = Some("seed.png".into());
                panel
                    .target
                    .apply_session_info(sample_session(false), false);
                panel.target.set_live_direction([0.6, 0.5, 0.62]);
                panel.target.force = 1.0; // Merged with handle -> TARGET tag hidden!
            }
            settle(&mut app);

            let (vp_w, vp_h) = {
                let (merged, tag_none, vp_sz) = {
                    let layout = app.world().resource::<TargetViewportOverlayLayout>();
                    (
                        layout.reticle_merged,
                        layout.target_tag_rect.is_none(),
                        layout.viewport_size,
                    )
                };
                assert!(
                    merged && tag_none,
                    "{size}@{sf}x: TARGET tag must hide when merged with handle"
                );
                let world = app.world_mut();
                let tag_disp = world
                    .query_filtered::<&Node, With<TargetTagOverlay>>()
                    .single(world)
                    .unwrap()
                    .display;
                assert_eq!(tag_disp, Display::None);
                (vp_sz.x as f64, vp_sz.y as f64)
            };
            assert!(
                vp_w >= 280.0 && vp_h >= 280.0,
                "viewport too small: {vp_w}x{vp_h}"
            );

            // Increase force to 2.2 so reticle separates and TARGET tag appears!
            app.world_mut().resource_mut::<Panel>().target.force = 2.2;
            settle(&mut app);

            let world = app.world_mut();
            let layout = world.resource::<TargetViewportOverlayLayout>();
            let safe = safe_rect(layout.viewport_size.x as f64, layout.viewport_size.y as f64);
            let seed = layout.seed_rect.expect("seed rect");
            let visible_poles: Vec<_> = layout.pole_rects.iter().flatten().copied().collect();
            assert!(!visible_poles.is_empty(), "expected visible pole labels");

            // Every pole label stays inside safe area, clear of seed and each other.
            for (i, a) in visible_poles.iter().enumerate() {
                assert!(
                    a.x >= safe.x0 - 0.5
                        && a.max_x() <= safe.x1 + 0.5
                        && a.y >= safe.y0 - 0.5
                        && a.max_y() <= safe.y1 + 0.5,
                    "{size}@{sf}x: pole label {a:?} left safe area {safe:?}"
                );
                assert!(
                    !a.hits(seed),
                    "{size}@{sf}x: pole label {a:?} covers seed {seed:?}"
                );
                for &b in &visible_poles[i + 1..] {
                    assert!(
                        !a.hits(b),
                        "{size}@{sf}x: pole labels overlap: {a:?} vs {b:?}"
                    );
                }
            }

            // TARGET tag, when shown, never overlaps seed or pole labels.
            if let Some(tag) = layout.target_tag_rect {
                assert!(!tag.hits(seed), "TARGET tag overlaps seed");
                for &p in &visible_poles {
                    assert!(!tag.hits(p), "TARGET tag overlaps pole label");
                }
            }

            // Verify logical coordinate alignment of an unclamped pole at 1x and 2x scale factor!
            let cam = CameraSnapshot::build(
                world.resource::<Panel>().target.cam,
                layout.viewport_size.x as f64,
                layout.viewport_size.y as f64,
            );
            let vp_e = world
                .query_filtered::<Entity, With<TargetViewportContainer>>()
                .single(world)
                .unwrap();
            let vp_r = logical_rect(world, vp_e);
            let status_e = world
                .query_filtered::<Entity, With<TargetStatusChip>>()
                .single(world)
                .unwrap();
            let status_r = logical_rect(world, status_e);
            assert!(
                status_r.min.x >= vp_r.min.x - 0.5 && status_r.max.x <= vp_r.max.x + 0.5,
                "{size}@{sf}x: status chip {status_r:?} overflows viewport {vp_r:?}"
            );

            // Check rendered Bevy UI button rect vs computed logical pole rect within 0.5 px.
            let mut pole_q = world.query::<(Entity, &TargetPoleOverlayButton, &Node)>();
            let mut checked = 0usize;
            for (e, btn, node) in pole_q.iter(world) {
                if node.display == Display::Flex {
                    let idx = btn.axis * 2 + usize::from(btn.positive);
                    let expected = world.resource::<TargetViewportOverlayLayout>().pole_rects[idx]
                        .expect("layout rect");
                    let actual = logical_rect(world, e);
                    let rel_x = actual.min.x - vp_r.min.x;
                    let rel_y = actual.min.y - vp_r.min.y;
                    assert!(
                        (rel_x - expected.x as f32).abs() <= 0.5
                            && (rel_y - expected.y as f32).abs() <= 0.5,
                        "{size}@{sf}x: pole {idx} rendered at ({rel_x}, {rel_y}), expected ({}, {})",
                        expected.x,
                        expected.y
                    );
                    checked += 1;
                }
            }
            assert!(
                checked >= 4,
                "{size}@{sf}x: expected >=4 visible pole buttons"
            );
            let _ = cam.project([POLE_ANCHOR_RADIUS, 0.0, 0.0]);
        }
    }

    #[test]
    fn discover_pools_zero_drawer_compact_order_mid_run_review_and_zero_end() {
        let mut app = discover_app(UVec2::new(960, 540), 1.0);
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel.offer = sample_offer(true);
            panel.workspace = DiscoveryWorkspace::Pools;
            panel.pools.pools.clear();
        }
        settle(&mut app);

        // 0 pools: drawer open automatically, Add/Close button hidden, summary = "Add a pool to start".
        {
            let world = app.world_mut();
            let drawer = world
                .query_filtered::<&Node, With<PoolsAddDrawer>>()
                .single(world)
                .unwrap();
            assert_eq!(drawer.display, Display::Flex);
            let add_btn = world
                .query_filtered::<&Node, With<PoolsAddToggleButton>>()
                .single(world)
                .unwrap();
            assert_eq!(add_btn.display, Display::None);
            let sum = world
                .query_filtered::<&Text, With<PoolsFooterSummary>>()
                .single(world)
                .unwrap();
            assert_eq!(sum.0, "Add a pool to start");

            // Compact 960x540: Pools tray sits ABOVE Search/Run right column!
            let pools_e = world
                .query_filtered::<Entity, With<PoolsTrayRoot>>()
                .single(world)
                .unwrap();
            let right_e = world
                .query_filtered::<Entity, With<PoolsRightCol>>()
                .single(world)
                .unwrap();
            let pr = logical_rect(world, pools_e);
            let rr = logical_rect(world, right_e);
            assert!(
                pr.max.y <= rr.min.y + 1.0,
                "compact Pools tray {pr:?} must be above Search & Run {rr:?}"
            );
        }

        // Unticked catalog-only pool -> summary = "Enable a pool or add one".
        app.world_mut().resource_mut::<Panel>().pools.pools =
            vec![sample_pool("cat-1", true, false, false)];
        settle(&mut app);
        {
            let world = app.world_mut();
            let sum = world
                .query_filtered::<&Text, With<PoolsFooterSummary>>()
                .single(world)
                .unwrap();
            assert_eq!(sum.0, "Enable a pool or add one");
        }

        // Mid-run with N=12 pending -> Review 12 -> enabled and matches tab badge!
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel.pools.pools = vec![sample_pool("p1", false, true, false)];
            panel.pending = 12;
            panel.review.total_pending = 12;
            panel.pools.job = Some(DiscoveryJob {
                task_id: "j1".into(),
                usage: CrawlUsage::default(),
                budget: CrawlBudget::default(),
                elapsed_ms: 2000,
                staged: 12,
                skipped: 0,
                message: "Running".into(),
                finished: false,
                cancelled: false,
                error: None,
                pools: vec![],
            });
        }
        settle(&mut app);
        {
            let world = app.world_mut();
            let cta_disabled = world
                .query_filtered::<&HudKey, With<PoolsFooterPrimaryButton>>()
                .single(world)
                .unwrap()
                .disabled;
            let cta_lbl = world
                .query_filtered::<&Text, With<PoolsFooterPrimaryLabel>>()
                .single(world)
                .unwrap()
                .0
                .clone();
            let badge = world
                .query_filtered::<&Text, With<DiscoverReviewTabBadge>>()
                .single(world)
                .unwrap()
                .0
                .clone();
            assert!(!cta_disabled, "Review N -> must be enabled mid-run");
            assert_eq!(cta_lbl, "Review 12 \u{2192}");
            assert_eq!(badge, "12");
        }

        // Run ends with N=0 -> offers ONLY "Search again" (secondary Search again button hidden).
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel.pending = 0;
            panel.review.total_pending = 0;
            panel.pools.job.as_mut().unwrap().finished = true;
            panel.pools.job.as_mut().unwrap().staged = 0;
        }
        settle(&mut app);
        {
            let world = app.world_mut();
            let again_disp = world
                .query_filtered::<&Node, With<PoolsFooterAgainButton>>()
                .single(world)
                .unwrap()
                .display;
            let cta_lbl = world
                .query_filtered::<&Text, With<PoolsFooterPrimaryLabel>>()
                .single(world)
                .unwrap()
                .0
                .clone();
            assert_eq!(again_disp, Display::None);
            assert_eq!(cta_lbl, "Search again");
        }
    }

    #[test]
    fn discover_review_captions_counts_selection_and_preview_at_all_sizes() {
        for size in [
            UVec2::new(1920, 1080),
            UVec2::new(1440, 900),
            UVec2::new(960, 540),
        ] {
            let mut app = discover_app(size, 1.0);
            app.world_mut()
                .resource_mut::<PauseMenuState>()
                .open_discovery();
            {
                let mut panel = app.world_mut().resource_mut::<Panel>();
                panel.offer = sample_offer(true);
                panel.workspace = DiscoveryWorkspace::Review;
                panel.pools.destinations = vec![
                    "/mnt/data/very/long/path/collections/curated_keepers".into(),
                    "/mnt/data/very/long/path/collections/reference".into(),
                    "/mnt/data/very/long/path/collections/inbox".into(),
                ];
                panel.review.items = sample_review_items(8, true);
                panel.review.total_pending = 8;
                panel.pending = 8;
                panel.review.order = ReviewOrder::BestMatch;
                // Default-reject: everything starts unselected.
                assert!(panel.review.selected.is_empty());
            }

            // Check continuous tile sizes (small, middle, large fractions) fit
            // cleanly inside their tile bounds.
            for tile_size in [
                ReviewTileSize::new(0.0),
                ReviewTileSize::new(0.35),
                ReviewTileSize::new(0.65),
                ReviewTileSize::new(1.0),
            ] {
                app.world_mut().resource_mut::<Panel>().review.tile_size = tile_size;
                settle(&mut app);
                let world = app.world_mut();
                let mut slots = world.query::<(Entity, &ReviewTileSlot, &Node)>();
                let mut visible_tiles = 0usize;
                for (e, slot, node) in slots.iter(world) {
                    if node.display == Display::Flex && !slot.digest.is_empty() {
                        let r = logical_rect(world, e);
                        assert!(
                            r.width() >= 110.0 && r.height() >= 130.0,
                            "{size} {tile_size:?}: tile rect collapsed {r:?}"
                        );
                        visible_tiles += 1;
                    }
                }
                assert!(
                    visible_tiles > 0,
                    "{size} {tile_size:?}: no review tiles rendered"
                );
            }

            // Action bar counts never clip / overlap buttons across 0-selected, hidden-dups, and armed discard.
            for mode in ["none", "selected_hidden_dups", "armed_discard"] {
                {
                    let mut panel = app.world_mut().resource_mut::<Panel>();
                    match mode {
                        "none" => {
                            panel.review.clear_selection();
                            panel.review.hide_near_duplicates = false;
                            panel.review.discard_armed_until = None;
                        }
                        "selected_hidden_dups" => {
                            panel.review.selected.insert("dig-000".into());
                            panel.review.selected.insert("dig-007".into()); // hidden dup!
                            panel.review.hide_near_duplicates = true;
                            panel.review.discard_armed_until = None;
                        }
                        "armed_discard" => {
                            panel.review.discard_armed_until = Some(10.0);
                        }
                        _ => unreachable!(),
                    }
                }
                settle(&mut app);
                let world = app.world_mut();
                let bar_e = world
                    .query_filtered::<Entity, With<DiscoverActionBar>>()
                    .single(world)
                    .unwrap();
                let bar_r = logical_rect(world, bar_e);
                let disc_btn_e = world
                    .query_filtered::<Entity, With<ReviewFooterDiscardAllButton>>()
                    .single(world)
                    .unwrap();
                let disc_btn_r = logical_rect(world, disc_btn_e);
                let cta_e = world
                    .query_filtered::<Entity, With<ReviewFooterPrimaryButton>>()
                    .single(world)
                    .unwrap();
                let cta_r = logical_rect(world, cta_e);

                assert!(
                    disc_btn_r.max.x <= cta_r.min.x + 0.5 && cta_r.max.x <= bar_r.max.x + 0.5,
                    "{size} {mode}: footer right keys overflowed bar {bar_r:?}"
                );
                if mode == "none" {
                    let hint_e = world
                        .query_filtered::<Entity, With<ReviewFooterHintText>>()
                        .single(world)
                        .unwrap();
                    let hint_r = logical_rect(world, hint_e);
                    assert!(
                        hint_r.max.x <= disc_btn_r.min.x + 1.0,
                        "{size} {mode}: hint {hint_r:?} collided with Discard button {disc_btn_r:?}"
                    );
                } else {
                    let sel_e = world
                        .query_filtered::<Entity, With<ReviewFooterSelectedText>>()
                        .single(world)
                        .unwrap();
                    let dis_e = world
                        .query_filtered::<Entity, With<ReviewFooterDiscardText>>()
                        .single(world)
                        .unwrap();
                    let sel_r = logical_rect(world, sel_e);
                    let dis_r = logical_rect(world, dis_e);
                    assert!(
                        sel_r.max.x <= dis_r.min.x + 1.0 && dis_r.max.x <= disc_btn_r.min.x + 1.0,
                        "{size} {mode}: counts {sel_r:?}/{dis_r:?} collided with Discard {disc_btn_r:?}"
                    );
                }
            }

            // Open In-Modal Preview: pinned keys stay inside rail, compact score is 1-line,
            // and Escape closes preview WITHOUT clearing selection!
            app.world_mut()
                .resource_mut::<Panel>()
                .review
                .preview_digest = Some("dig-000".into());
            settle(&mut app);
            {
                let world = app.world_mut();
                let overlay_n = world
                    .query_filtered::<&Node, With<PreviewOverlayRoot>>()
                    .single(world)
                    .unwrap();
                assert_eq!(overlay_n.display, Display::Flex);

                let rail_e = world
                    .query_filtered::<Entity, With<PreviewRail>>()
                    .single(world)
                    .unwrap();
                let rail_r = logical_rect(world, rail_e);
                let sel_btn_e = world
                    .query_filtered::<Entity, With<PreviewSelectButton>>()
                    .single(world)
                    .unwrap();
                let open_btn_e = world
                    .query_filtered::<Entity, With<PreviewOpenAppButton>>()
                    .single(world)
                    .unwrap();
                let sel_btn_r = logical_rect(world, sel_btn_e);
                let open_btn_r = logical_rect(world, open_btn_e);
                for (name, r) in [("Select", sel_btn_r), ("Open", open_btn_r)] {
                    assert!(
                        r.height() >= 25.5
                            && r.min.x >= rail_r.min.x - 0.5
                            && r.max.x <= rail_r.max.x + 0.5
                            && r.max.y <= rail_r.max.y + 0.5,
                        "{size}: preview pinned {name} key {r:?} spilled out of rail {rail_r:?}"
                    );
                }

                let compact_row = world
                    .query_filtered::<&Node, With<PreviewCompactScoreRow>>()
                    .single(world)
                    .unwrap()
                    .display;
                let wide_row = world
                    .query_filtered::<&Node, With<PreviewWideScoreRow>>()
                    .single(world)
                    .unwrap()
                    .display;
                if size.x <= 1180 {
                    assert_eq!(compact_row, Display::Flex);
                    assert_eq!(wide_row, Display::None);
                } else {
                    assert_eq!(compact_row, Display::None);
                    assert_eq!(wide_row, Display::Flex);
                }
            }

            // Escape closes preview, selection survives; clear_selection (Ctrl+Shift+A) clears it.
            {
                let mut panel = app.world_mut().resource_mut::<Panel>();
                assert!(panel.dismiss_preview_on_escape());
                assert!(
                    !panel.review.selected.is_empty(),
                    "Escape must never clear selection"
                );
                panel.review.clear_selection();
                assert!(panel.review.selected.is_empty());
            }
        }
    }

    #[test]
    fn discover_capability_gating_matches_all_four_section_9_rows() {
        let mut app = discover_app(UVec2::new(1440, 900), 1.0);

        // Row 1: no crawlers -> catalog Discover entry hidden.
        app.world_mut().resource_mut::<Panel>().offer = DiscoveryOffer::default();
        settle(&mut app);
        {
            let world = app.world_mut();
            let entry_node = world
                .query::<(&Node, &ViewerUiButton)>()
                .iter(world)
                .find(|(_, b)| matches!(b, ViewerUiButton::Discover(_)))
                .map(|(n, _)| n.display)
                .unwrap();
            assert_eq!(entry_node, Display::None);
        }

        // Row 2: crawlers present, semantic_target = false -> Target tab, Rank toggle, Sort, tile Line 2 all hidden.
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel.offer = sample_offer(false);
            panel.workspace = DiscoveryWorkspace::Pools;
            panel.review.items = sample_review_items(4, false);
            panel.review.total_pending = 4;
        }
        settle(&mut app);
        {
            let world = app.world_mut();
            let entry_node = world
                .query::<(&Node, &ViewerUiButton)>()
                .iter(world)
                .find(|(_, b)| matches!(b, ViewerUiButton::Discover(_)))
                .map(|(n, _)| n.display)
                .unwrap();
            assert_eq!(entry_node, Display::Flex);
            for (seg, node) in world.query::<(&DiscoverTabSegment, &Node)>().iter(world) {
                if seg.0 == DiscoveryWorkspace::Target {
                    assert_eq!(
                        node.display,
                        Display::None,
                        "Target tab must hide without semantic_target"
                    );
                } else {
                    assert_eq!(node.display, Display::Flex);
                }
            }
            let rank_row = world
                .query_filtered::<&Node, With<PoolsFooterRankRow>>()
                .single(world)
                .unwrap();
            assert_eq!(rank_row.display, Display::None);
        }
        app.world_mut().resource_mut::<Panel>().workspace = DiscoveryWorkspace::Review;
        settle(&mut app);
        {
            let world = app.world_mut();
            let sort_track = world
                .query_filtered::<&Node, With<ReviewSortTrack>>()
                .single(world)
                .unwrap();
            assert_eq!(sort_track.display, Display::None);
            for node in world
                .query_filtered::<&Node, With<ReviewTileLine2Row>>()
                .iter(world)
            {
                assert_eq!(
                    node.display,
                    Display::None,
                    "untargeted tiles must omit match line 2"
                );
            }
        }

        // Row 3: crawlers + semantic_target, no seed -> Target tab & NoSeed view visible.
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel.offer = sample_offer(true);
            panel.workspace = DiscoveryWorkspace::Target;
            panel.target.phase = TargetPhase::NoSeed;
            panel.target.session = None;
        }
        settle(&mut app);
        {
            let world = app.world_mut();
            let no_seed = world
                .query_filtered::<&Node, With<TargetNoSeedView>>()
                .single(world)
                .unwrap()
                .display;
            let vp = world
                .query_filtered::<&Node, With<TargetViewportContainer>>()
                .single(world)
                .unwrap()
                .display;
            assert_eq!(no_seed, Display::Flex);
            assert_eq!(vp, Display::None);
        }

        // Row 4: crawlers + semantic_target + seeded -> Target viewport & controls visible, NoSeed hidden.
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel.target.seed_key = Some("seed.png".into());
            panel
                .target
                .apply_session_info(sample_session(false), false);
        }
        settle(&mut app);
        {
            let world = app.world_mut();
            let no_seed = world
                .query_filtered::<&Node, With<TargetNoSeedView>>()
                .single(world)
                .unwrap()
                .display;
            let vp = world
                .query_filtered::<&Node, With<TargetViewportContainer>>()
                .single(world)
                .unwrap()
                .display;
            let ctl = world
                .query_filtered::<&Node, With<TargetControlsColumn>>()
                .single(world)
                .unwrap()
                .display;
            assert_eq!(no_seed, Display::None);
            assert_eq!(vp, Display::Flex);
            assert_eq!(ctl, Display::Flex);
        }
    }

    // ---------------- REVIEW REPROS ----------------
    fn rv_app(size: UVec2) -> App {
        let mut app = discover_app(size, 1.0);
        app.add_systems(PostUpdate, super::mark_drawn);
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        let w = app.world_mut();
        let all: Vec<Entity> = w
            .query::<(Entity, &ViewerUiPanel)>()
            .iter(w)
            .filter(|(_, p)| matches!(p, ViewerUiPanel::StartOverlay))
            .map(|(e, _)| e)
            .collect();
        for e in all {
            w.despawn(e);
        }
        app
    }

    fn rv_review(size: UVec2, n: usize) -> App {
        let mut app = rv_app(size);
        {
            let mut p = app.world_mut().resource_mut::<Panel>();
            p.offer = sample_offer(true);
            p.workspace = DiscoveryWorkspace::Review;
            p.pools.destinations = vec!["/d/landscapes".into()];
            p.review.items = sample_review_items(n, true);
            p.review.total_pending = n as u32;
        }
        settle(&mut app);
        app.world_mut().resource_mut::<Panel>().actions.clear();
        app
    }

    /// One physical click: press, hold `frames` frames at ~60 Hz, release.
    fn rv_click(app: &mut App, e: Entity, frames: usize) {
        use bevy::input::{mouse::MouseButtonInput, ButtonState};
        let c = logical_rect(app.world(), e).center();
        let win = {
            let w = app.world_mut();
            let mut q = w.query_filtered::<(Entity, &mut Window), With<PrimaryWindow>>();
            let (we, mut window) = q.single_mut(w).unwrap();
            window.set_cursor_position(Some(c));
            we
        };
        app.update();
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Pressed,
            window: win,
        });
        for _ in 0..frames {
            std::thread::sleep(std::time::Duration::from_millis(16));
            app.update();
        }
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Released,
            window: win,
        });
        app.update();
        app.update();
    }

    fn rv_one<T: Component>(app: &mut App) -> Entity {
        let w = app.world_mut();
        w.query_filtered::<Entity, With<T>>().single(w).unwrap()
    }

    #[test]
    fn rv_one_discard_all_click_must_only_arm() {
        let mut app = rv_review(UVec2::new(1440, 900), 8);
        let b = rv_one::<ReviewFooterDiscardAllButton>(&mut app);
        rv_click(&mut app, b, 6);
        let p = app.world().resource::<Panel>();
        let commits: Vec<_> = p
            .actions
            .iter()
            .filter(|a| format!("{a:?}").starts_with("Commit"))
            .collect();
        assert!(commits.is_empty(), "ONE click committed: {commits:?}");
        assert!(p.review.discard_armed_until.is_some());
    }

    #[test]
    fn rv_one_tile_click_selects_and_does_not_open_preview() {
        for frames in [1usize, 2, 5, 6] {
            let mut app = rv_review(UVec2::new(1440, 900), 8);
            let e = {
                let w = app.world_mut();
                w.query::<(Entity, &ReviewTileSlot)>()
                    .iter(w)
                    .find(|(_, s)| s.digest == "dig-000")
                    .unwrap()
                    .0
            };
            rv_click(&mut app, e, frames);
            let p = app.world().resource::<Panel>();
            assert!(
                p.review.preview_digest.is_none() && p.review.selected.contains("dig-000"),
                "held {frames} frames: selected={:?} preview={:?}",
                p.review.selected,
                p.review.preview_digest
            );
        }
    }

    #[test]
    fn rv_open_page_click_opens_one_tab() {
        let mut app = rv_review(UVec2::new(1440, 900), 8);
        app.world_mut()
            .resource_mut::<Panel>()
            .review
            .preview_digest = Some("dig-000".into());
        settle(&mut app);
        app.world_mut().resource_mut::<Panel>().actions.clear();
        let b = rv_one::<crate::discovery_panel::preview::PreviewOpenPageButton>(&mut app);
        rv_click(&mut app, b, 6);
        let n = app
            .world()
            .resource::<Panel>()
            .actions
            .iter()
            .filter(|a| {
                matches!(
                    a,
                    crate::discovery_panel::DiscoveryUiAction::OpenSourcePage { .. }
                )
            })
            .count();
        assert_eq!(n, 1, "browser tabs opened by one click");
    }

    #[test]
    fn rv_start_search_click_starts_one_job() {
        let mut app = rv_app(UVec2::new(1440, 900));
        {
            let mut p = app.world_mut().resource_mut::<Panel>();
            p.offer = sample_offer(false);
            p.workspace = DiscoveryWorkspace::Pools;
            p.pools.pools = vec![sample_pool("a", false, true, false)];
            p.pools.preview = Some(spatial_api::DiscoveryPreview {
                preview_id: "prev-1".into(),
                pools: Vec::new(),
            });
            p.pools.preview_key = Some(crate::discovery_panel::PreviewKey {
                filters: p.filters,
                target: None,
                query: String::new(),
                pool_ids: vec!["a".into()],
                pool_revision: 0,
            });
        }
        settle(&mut app);
        app.world_mut().resource_mut::<Panel>().actions.clear();
        let b = rv_one::<PoolsFooterPrimaryButton>(&mut app);
        rv_click(&mut app, b, 6);
        let n = app
            .world()
            .resource::<Panel>()
            .actions
            .iter()
            .filter(|a| {
                matches!(
                    a,
                    crate::discovery_panel::DiscoveryUiAction::StartSearch { .. }
                )
            })
            .count();
        assert_eq!(n, 1, "StartSearch requests from one click");
    }

    fn rv_image(app: &mut App, w: u32, h: u32) -> Handle<Image> {
        use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
        app.world_mut()
            .resource_mut::<Assets<Image>>()
            .add(Image::new_fill(
                Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                TextureDimension::D2,
                &[0, 0, 0, 255],
                TextureFormat::Rgba8UnormSrgb,
                Default::default(),
            ))
    }

    #[test]
    fn rv_images_keep_aspect() {
        use crate::discovery_panel::{
            pools::RunLatestCellImage, preview::PreviewStageImage, review::ReviewTileThumbImage,
            PreviewTextureBank,
        };
        let mut bad = vec![];
        for (iw, ih) in [
            (384u32, 128u32),
            (128, 384),
            (256, 256),
            (3000, 1000),
            (1000, 3000),
            (100, 60),
        ] {
            let mut app = rv_review(UVec2::new(1440, 900), 8);
            let h = rv_image(&mut app, iw, ih);
            {
                let mut b = app.world_mut().resource_mut::<PreviewTextureBank>();
                for k in spatial_api::THUMBNAIL_BUCKETS {
                    b.thumbnails.insert(("dig-000".into(), k), h.clone());
                }
                b.originals.insert("dig-000".into(), h.clone());
            }
            settle(&mut app);
            let want = iw as f32 / ih as f32;
            let w = app.world_mut();
            let mut q = w.query::<(&ReviewTileThumbImage, &ImageNode, &ComputedNode)>();
            for (_t, i, c) in q.iter(w) {
                if i.image == h {
                    let s = c.size();
                    if s.y <= 0.0 || (s.x / s.y / want - 1.0).abs() > 0.03 {
                        bad.push(format!("tile {iw}x{ih} -> {s:?}"));
                    }
                }
            }
            app.world_mut()
                .resource_mut::<Panel>()
                .review
                .preview_digest = Some("dig-000".into());
            settle(&mut app);
            let w = app.world_mut();
            let s = w
                .query_filtered::<&ComputedNode, With<PreviewStageImage>>()
                .single(w)
                .unwrap()
                .size();
            if s.y <= 0.0 || (s.x / s.y / want - 1.0).abs() > 0.03 {
                bad.push(format!("stage {iw}x{ih} -> {s:?}"));
            }
            let items = sample_review_items(1, true);
            {
                let mut p = app.world_mut().resource_mut::<Panel>();
                p.review.preview_digest = None;
                p.workspace = DiscoveryWorkspace::Pools;
                p.pools.latest_staged = items;
            }
            settle(&mut app);
            let w = app.world_mut();
            let mut q = w.query::<(&RunLatestCellImage, &ComputedNode)>();
            for (c0, c) in q.iter(w) {
                if c0.0 == 0 {
                    let s = c.size();
                    if s.y <= 0.0 || (s.x / s.y / want - 1.0).abs() > 0.03 {
                        bad.push(format!("strip {iw}x{ih} -> {s:?}"));
                    }
                }
            }
        }
        assert!(bad.is_empty(), "stretched: {bad:#?}");
    }

    #[test]
    fn rv_failed_thumbnail_must_not_show_another_items_picture() {
        use crate::discovery_panel::{
            pools::RunLatestCellImage, preview::PreviewStageImage, review::ReviewTileThumbImage,
            PreviewTextureBank,
        };
        let mut app = rv_review(UVec2::new(1440, 900), 8);
        let h = rv_image(&mut app, 256, 256);
        for k in spatial_api::THUMBNAIL_BUCKETS {
            let mut b = app.world_mut().resource_mut::<PreviewTextureBank>();
            b.thumbnails.insert(("dig-000".into(), k), h.clone());
            b.failed_thumbnails.insert(("dig-001".into(), k));
        }
        settle(&mut app);
        // Preview dig-000 -> shows h, then step to dig-001 (missing texture) -> must clear h!
        app.world_mut()
            .resource_mut::<Panel>()
            .review
            .preview_digest = Some("dig-000".into());
        settle(&mut app);
        app.world_mut()
            .resource_mut::<Panel>()
            .review
            .preview_digest = Some("dig-001".into());
        settle(&mut app);
        {
            let w = app.world_mut();
            let stage_img = w
                .query_filtered::<&ImageNode, With<PreviewStageImage>>()
                .single(w)
                .unwrap();
            assert_ne!(
                stage_img.image, h,
                "preview stage displays dig-000's picture for dig-001"
            );
        }
        // dig-000 leaves (saved); dig-001 slides into its slot, and its thumbnail failed.
        {
            let mut p = app.world_mut().resource_mut::<Panel>();
            p.review.preview_digest = None;
            p.review.items.remove(0);
        }
        settle(&mut app);
        let w = app.world_mut();
        let (r, c) = {
            let mut q = w.query::<&ReviewTileSlot>();
            let s = q.iter(w).find(|s| s.digest == "dig-001").unwrap();
            (s.row, s.col)
        };
        let mut q = w.query::<(&ReviewTileThumbImage, &ImageNode)>();
        let shown = q
            .iter(w)
            .find(|(t, _)| t.0 == r && t.1 == c)
            .unwrap()
            .1
            .image
            .clone();
        assert_ne!(shown, h, "tile dig-001 displays dig-000's picture");

        // Latest staged strip cell 0: dig-000 then replaced by dig-001 -> must clear h!
        let two = sample_review_items(2, true);
        {
            let mut p = app.world_mut().resource_mut::<Panel>();
            p.workspace = DiscoveryWorkspace::Pools;
            p.pools.latest_staged = vec![two[0].clone()];
        }
        settle(&mut app);
        {
            let mut p = app.world_mut().resource_mut::<Panel>();
            p.pools.latest_staged = vec![two[1].clone()];
        }
        settle(&mut app);
        let w = app.world_mut();
        let mut q = w.query::<(&RunLatestCellImage, &ImageNode)>();
        let strip_img = q.iter(w).find(|(c, _)| c.0 == 0).unwrap().1.image.clone();
        assert_ne!(
            strip_img, h,
            "latest staged cell 0 displays dig-000's picture"
        );
    }

    #[test]
    fn rv_escape_on_pole_restores_accepted_text() {
        use crate::TextEntryTarget;
        let mut app = rv_app(UVec2::new(1440, 900));
        {
            let mut p = app.world_mut().resource_mut::<Panel>();
            p.offer = sample_offer(true);
            p.workspace = DiscoveryWorkspace::Target;
            p.target.seed_key = Some("seed.png".into());
            p.target.apply_session_info(sample_session(false), false);
        }
        settle(&mut app);
        {
            let mut t = app.world_mut().resource_mut::<TextEntry>();
            t.begin(TextEntryTarget::TargetPole(0), "dark");
            t.paste("XYZ");
        }
        app.update();
        app.world_mut().resource_mut::<TextEntry>().cancel(); // what toggle_pause_menu does on Escape
        settle(&mut app);
        let d = app.world().resource::<Panel>().target.pole_drafts[0].clone();
        assert!(!d.is_pending(), "Escape left a live draft: {d:?}");
    }

    #[test]
    fn rv_typed_pole_survives_clicking_a_sampler() {
        use crate::discovery_panel::DiscoveryUiAction as A;
        let mut p = Panel {
            offer: sample_offer(true),
            ..Default::default()
        };
        p.target.seed_key = Some("seed.png".into());
        p.target.apply_session_info(sample_session(false), false);
        p.target.pole_drafts[0].mark_draft("moonlit"); // edit in flight (sent on blur)
        crate::discovery_panel::target::request_sampler_change(&mut p, "umap");
        let Some(A::UpdateTargetAxes { axes, .. }) = p.actions.back() else {
            panic!("{:?}", p.actions)
        };
        assert_eq!(
            axes.x_neg, "moonlit",
            "sampler change drops the in-flight pole text"
        );
    }

    #[test]
    fn rv_repicking_accepted_sampler_cancels_fit() {
        use crate::discovery_panel::DiscoveryUiAction as A;
        let mut p = Panel {
            offer: sample_offer(true),
            ..Default::default()
        };
        p.target.seed_key = Some("seed.png".into());
        p.target.apply_session_info(sample_session(false), false);
        let accepted = p.target.accepted_axes.sampler.clone();
        crate::discovery_panel::target::request_sampler_change(&mut p, "umap");
        p.actions.clear();
        crate::discovery_panel::target::request_sampler_change(&mut p, &accepted);
        assert!(matches!(
            p.actions.back(),
            Some(A::PollTargetFit { fit_id, .. }) if fit_id.is_empty()
        ));
        assert!(p.target.pending_sampler.is_none());
        assert!(!p.target.axis_commit_in_flight);
    }

    #[test]
    fn rv_paged_refresh_never_lists_unseen() {
        use spatial_api::ReviewPage;
        let all = sample_review_items(6, true);
        let mut p = Panel {
            offer: sample_offer(true),
            ..Default::default()
        };
        p.review.items = all[..2].to_vec();
        p.review.listing_epoch = 1;
        let o = p.review.order;
        p.review.apply_review_page(
            1,
            None,
            o,
            true,
            ReviewPage {
                items: all[..3].to_vec(),
                next_cursor: Some("c".into()),
                total: 6,
            },
        );
        assert_eq!(p.review.new_arrivals.len(), 1);
        p.review.apply_review_page(
            1,
            None,
            o,
            false,
            ReviewPage {
                items: all[3..].to_vec(),
                next_cursor: None,
                total: 6,
            },
        );
        let rej = p.review.build_commit_payload(true).reject;
        assert!(
            !rej.contains(&"dig-004".to_string()),
            "unseen arrival is in the reject list: {rej:?}"
        );
        assert_eq!(p.review.new_arrivals.len(), 4);
    }

    #[test]
    fn rv_catalog_pool_tick_survives_state_refresh() {
        let mut p = Panel::default();
        p.pools.pools = vec![sample_pool("catalog:1", true, true, false)]; // user ticked it
        p.apply_discovery_state(
            spatial_api::DiscoveryState {
                revision: 1,
                pools: vec![sample_pool("catalog:1", true, false, false)],
                filters: spatial_api::DiscoveryFilters::default(),
                destinations: Vec::new(),
                jobs: Vec::new(),
                held: None,
            },
            0.0,
        );
        assert!(p.pools.pools[0].pool.enabled, "tick lost on state refresh");
    }

    #[test]
    fn rv_rows_stay_in_order_when_scrolled() {
        use crate::menu_style::MenuScrollBody;
        let mut app = rv_review(UVec2::new(1440, 900), 100);
        let mut bad = vec![];
        for y in [0.0f32, 300.0, 700.0, 900.0, 1400.0] {
            {
                let w = app.world_mut();
                let mut q = w.query::<(&MenuScrollBody, &mut ScrollPosition, &ComputedNode)>();
                for (_, mut sp, c) in q.iter_mut(w) {
                    if c.size().x > 800.0 {
                        sp.y = y;
                    }
                }
            }
            settle(&mut app);
            let w = app.world_mut();
            let mut q = w.query::<(Entity, &ReviewTileSlot)>();
            let mut v: Vec<(i64, i64, String)> = q
                .iter(w)
                .filter(|(_, s)| !s.digest.is_empty())
                .map(|(e, s)| {
                    let r = logical_rect(w, e);
                    (r.min.y as i64, r.min.x as i64, s.digest.clone())
                })
                .filter(|t| t.0 > -5000)
                .collect();
            v.sort();
            let order: Vec<_> = v.iter().map(|t| t.2.clone()).collect();
            let mut sorted = order.clone();
            sorted.sort();
            if order != sorted {
                bad.push(y);
            }
        }
        assert!(bad.is_empty(), "visual order broken at scroll {bad:?}");
    }

    fn rv_target(dirs: usize) -> App {
        let mut app = rv_app(UVec2::new(1440, 900));
        {
            let mut p = app.world_mut().resource_mut::<Panel>();
            p.offer = sample_offer(true);
            p.workspace = DiscoveryWorkspace::Target;
            p.target.seed_key = Some("seed.png".into());
            p.target.apply_session_info(sample_session(false), false);
            p.target.set_live_direction([0.6, 0.5, 0.62]);
            for i in 1..dirs {
                p.target.add_direction();
                p.target.set_live_direction([0.0, 1.0, i as f64]);
            }
        }
        settle(&mut app);
        app.world_mut().resource_mut::<Panel>().actions.clear();
        app
    }

    #[test]
    fn rv_mix_remove_click_removes_one_row() {
        let mut app = rv_target(5);
        let e = {
            let w = app.world_mut();
            w.query::<(
                Entity,
                &crate::discovery_panel::target::TargetMixRemoveButton,
            )>()
            .iter(w)
            .find(|(_, b)| b.0 == 0)
            .unwrap()
            .0
        };
        rv_click(&mut app, e, 6);
        assert_eq!(
            app.world().resource::<Panel>().target.directions.len(),
            4,
            "rows left after one x click on row 1 of 5"
        );
    }

    #[test]
    fn rv_flip_click_flips_once() {
        for frames in [5usize, 6] {
            let mut app = rv_target(1);
            let before = app.world().resource::<Panel>().target.directions[0].display_xyz;
            let e = rv_one::<crate::discovery_panel::target::TargetFlipButton>(&mut app);
            rv_click(&mut app, e, frames);
            let after = app.world().resource::<Panel>().target.directions[0].display_xyz;
            for i in 0..3 {
                assert!(
                    (after[i] + before[i]).abs() < 1e-6,
                    "flip held {frames}: expected negated vector, got {before:?} -> {after:?}"
                );
            }
        }
    }

    #[test]
    fn rv_pole_label_click_snaps_to_pole() {
        let mut app = rv_target(1);
        let mut wrong = vec![];
        for (yaw, pitch) in [
            (0.55, 0.30),
            (0.0, 0.0),
            (0.2, 0.1),
            (1.57, 0.0),
            (0.9, 0.2),
            (1.2, 0.5),
        ] {
            {
                let mut p = app.world_mut().resource_mut::<Panel>();
                p.target.cam.yaw = yaw;
                p.target.cam.pitch = pitch;
                p.target.drag = None;
            }
            settle(&mut app);
            let labels: Vec<_> = {
                let w = app.world_mut();
                w.query::<(Entity, &TargetPoleOverlayButton, &Node)>()
                    .iter(w)
                    .filter(|(_, _, n)| n.display == Display::Flex)
                    .map(|(e, b, _)| (e, b.axis, b.positive))
                    .collect()
            };
            for (e, axis, pos) in labels {
                {
                    let mut p = app.world_mut().resource_mut::<Panel>();
                    p.target.set_live_direction([0.6, 0.5, 0.62]);
                }
                app.update();
                rv_click(&mut app, e, 3);
                let d = app.world().resource::<Panel>().target.directions[0].display_xyz;
                let mut want = [0.0; 3];
                want[axis] = if pos { 1.0 } else { -1.0 };
                let dot: f64 = (0..3).map(|i| d[i] * want[i]).sum();
                if dot < 0.999 {
                    wrong.push(format!(
                        "yaw {yaw} pitch {pitch} axis {axis} pos {pos}: got {d:?}"
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn rv_hover_actions_are_stable_under_the_pointer() {
        use crate::discovery_panel::review::{ReviewTileActionsRow, ReviewTilePreviewButton};
        let mut app = rv_review(UVec2::new(1440, 900), 8);
        let tile = {
            let w = app.world_mut();
            w.query::<(Entity, &ReviewTileSlot)>()
                .iter(w)
                .find(|(_, s)| s.digest == "dig-000")
                .unwrap()
                .0
        };
        let set = |app: &mut App, p: Vec2| {
            let w = app.world_mut();
            let mut q = w.query_filtered::<&mut Window, With<PrimaryWindow>>();
            q.single_mut(w).unwrap().set_cursor_position(Some(p));
        };
        let c = logical_rect(app.world(), tile).center();
        set(&mut app, c);
        settle(&mut app);
        let btn = {
            let w = app.world_mut();
            w.query::<(Entity, &ReviewTilePreviewButton)>()
                .iter(w)
                .find(|(_, b)| b.0 == 0 && b.1 == 0)
                .unwrap()
                .0
        };
        let c = logical_rect(app.world(), btn).center();
        set(&mut app, c);
        let mut seen = vec![];
        for _ in 0..12 {
            app.update();
            let w = app.world_mut();
            let mut q = w.query::<(&ReviewTileActionsRow, &Node)>();
            seen.push(
                q.iter(w)
                    .find(|(a, _)| a.0 == 0 && a.1 == 0)
                    .unwrap()
                    .1
                    .display
                    == Display::Flex,
            );
        }
        assert!(
            seen.iter().all(|v| *v),
            "actions row flickered under pointer: {seen:?}"
        );
    }

    fn rv_panel(n: usize, batch: bool) -> Panel {
        let mut p = Panel {
            offer: sample_offer(true),
            ..Default::default()
        };
        p.offer.batch_commit = batch;
        p.pools.destinations = vec!["/d/a".into(), "/d/b".into()];
        p.review.items = sample_review_items(n, true);
        p.review.total_pending = n as u32;
        p.pending = n;
        p
    }

    fn rv_fail(p: &mut Panel, d: &str) {
        use spatial_api::{CommitFailure, CommitResult};
        p.review.apply_commit_result(
            CommitResult {
                failed: vec![CommitFailure {
                    digest: d.into(),
                    error: "No longer staged".into(),
                    retryable: false,
                }],
                ..Default::default()
            },
            "/d/a",
            0.0,
        );
    }

    #[test]
    fn rv_retry_must_not_discard_a_tile_selected_after_the_failure() {
        use crate::discovery_panel::{review::handle_save_pressed, DiscoveryUiAction as A};
        let mut p = rv_panel(4, true);
        p.review.selected.insert("dig-000".into());
        handle_save_pressed(&mut p, 0.0);
        rv_fail(&mut p, "dig-000");
        p.review.toggle_select("dig-002"); // user now keeps dig-002 too
        p.actions.clear();
        handle_save_pressed(&mut p, 1.0);
        let Some(A::CommitBatch { reject, .. }) = p.actions.back() else {
            panic!("{:?}", p.actions)
        };
        assert!(
            !reject.contains(&"dig-002".to_string()),
            "selected tile is sent in reject: {reject:?}"
        );
    }

    #[test]
    fn rv_terminal_failure_does_not_wedge_save() {
        use crate::discovery_panel::{review::handle_save_pressed, DiscoveryUiAction as A};
        let mut p = rv_panel(4, true);
        p.review.selected.insert("dig-000".into());
        handle_save_pressed(&mut p, 0.0);
        rv_fail(&mut p, "dig-000");
        p.review.toggle_select("dig-000"); // deselect the dead one
        p.review.toggle_select("dig-001"); // pick another
        p.actions.clear();
        handle_save_pressed(&mut p, 1.0);
        let Some(A::CommitBatch { approve, .. }) = p.actions.back() else {
            panic!("{:?}", p.actions)
        };
        assert_eq!(
            approve,
            &vec!["dig-001".to_string()],
            "Save still replays the dead payload"
        );
    }

    #[test]
    fn rv_fallback_retry_must_not_use_batch_route() {
        use crate::discovery_panel::{review::handle_save_pressed, DiscoveryUiAction as A};
        let mut p = rv_panel(1, false);
        p.review.selected.insert("dig-000".into());
        handle_save_pressed(&mut p, 0.0);
        rv_fail(&mut p, "dig-000");
        p.actions.clear();
        handle_save_pressed(&mut p, 1.0);
        assert!(
            matches!(p.actions.back(), Some(A::CommitFallback { .. })),
            "{:?}",
            p.actions
        );
    }

    #[test]
    fn rv_retryable_unchanged_commit_replays_request_id() {
        use crate::discovery_panel::{review::handle_save_pressed, DiscoveryUiAction as A};
        use spatial_api::{CommitFailure, CommitResult};
        let mut p = rv_panel(4, true);
        p.review.selected.insert("dig-000".into());
        handle_save_pressed(&mut p, 0.0);
        let first_id = match p.actions.back() {
            Some(A::CommitBatch { request_id, .. }) => request_id.clone(),
            other => panic!("{other:?}"),
        };
        p.review.apply_commit_result(
            CommitResult {
                failed: vec![CommitFailure {
                    digest: "dig-000".into(),
                    error: "Transient I/O error".into(),
                    retryable: true,
                }],
                ..Default::default()
            },
            "/d/a",
            0.0,
        );
        p.actions.clear();
        handle_save_pressed(&mut p, 1.0);
        match p.actions.back() {
            Some(A::CommitBatch { request_id, .. }) => assert_eq!(request_id, &first_id),
            other => panic!("{other:?}"),
        }
        // Changing destination invalidates replay and generates a fresh request_id.
        p.review.apply_commit_result(
            CommitResult {
                failed: vec![CommitFailure {
                    digest: "dig-000".into(),
                    error: "Transient I/O error".into(),
                    retryable: true,
                }],
                ..Default::default()
            },
            "/d/a",
            1.0,
        );
        p.review.destination_id = Some("/d/b".into());
        p.actions.clear();
        handle_save_pressed(&mut p, 2.0);
        match p.actions.back() {
            Some(A::CommitBatch {
                request_id,
                destination_id,
                ..
            }) => {
                assert_ne!(request_id, &first_id);
                assert_eq!(destination_id, "/d/b");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn rv_waiting_count_drops_after_commit() {
        use spatial_api::{CommitResult, ReviewDecision};
        let mut p = rv_panel(3, true);
        for i in 0..3 {
            p.review.selected.insert(format!("dig-00{i}"));
        }
        let _ = std::any::type_name::<ReviewDecision>();
        p.review.apply_commit_result(
            CommitResult {
                discarded: (0..3).map(|i| format!("dig-00{i}")).collect(),
                undo_token: Some("u".into()),
                ..Default::default()
            },
            "/d/a",
            0.0,
        );
        p.pending = 0; // what the session stream reports next
        assert_eq!(
            p.effective_pending_count(),
            0,
            "badge / N WAITING after everything was committed"
        );
    }

    #[test]
    fn rv_review_loading_renders_skeleton_tiles() {
        let mut app = rv_app(UVec2::new(1440, 900));
        {
            let mut p = app.world_mut().resource_mut::<Panel>();
            p.offer = sample_offer(true);
            p.workspace = DiscoveryWorkspace::Review;
            p.review.loading = true;
            p.review.items.clear();
        }
        settle(&mut app);
        let w = app.world_mut();
        let shown_skeletons = w
            .query::<(&ReviewTileSlot, &Node)>()
            .iter(w)
            .filter(|(slot, node)| node.display == Display::Flex && slot.digest.is_empty())
            .count();
        assert!(
            shown_skeletons > 0,
            "expected surface.raised loading skeleton tiles when review.loading && items.is_empty()"
        );
    }

    #[test]
    fn rv_sampler_combo_disables_unavailable_options_with_reason() {
        let mut target = crate::discovery_panel::TargetUiState::default();
        let mut sess = sample_session(false);
        sess.samplers = vec![
            spatial_api::SamplerOption {
                value: "pca".into(),
                label: "PCA".into(),
                state: spatial_api::SamplerState::Ready,
            },
            spatial_api::SamplerOption {
                value: "umap".into(),
                label: "UMAP".into(),
                state: spatial_api::SamplerState::Unavailable {
                    reason: "Needs at least 16 images".into(),
                },
            },
        ];
        target.apply_session_info(sess, false);
        let choices = crate::discovery_panel::target::build_sampler_combo_choices(&target);
        assert_eq!(choices.disabled, vec!["umap".to_string()]);
        assert_eq!(
            choices.options[1].detail.as_deref(),
            Some("Needs at least 16 images")
        );

        let mut combo = crate::choice_control::MenuCombobox::default();
        combo.toggle(crate::choice_control::ComboOwner::DiscoverSampler, choices);
        assert!(combo.is_option_disabled("umap"));
        // Clicking the disabled row returns None and keeps popup open.
        assert_eq!(combo.pick(1), None);
        assert!(combo.is_open());
        // Clicking the ready row picks it and closes popup.
        assert_eq!(
            combo.pick(0),
            Some((
                crate::choice_control::ComboOwner::DiscoverSampler,
                "pca".into()
            ))
        );
        assert!(!combo.is_open());
    }

    #[test]
    fn preview_hides_tile_tooltips_immediately_and_restores_focus_on_close() {
        use crate::discovery_panel::review::ReviewTilePreviewButton;
        use crate::hover_tip::{spawn_hover_tip, HoverTip, HoverTipRoot};
        use crate::menu_style::FocusRing;

        let mut app = rv_review(UVec2::new(1440, 900), 8);
        app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(200),
        ));
        app.world_mut()
            .commands()
            .spawn(Node::default())
            .with_children(spawn_hover_tip);
        let tile = {
            let w = app.world_mut();
            w.query::<(Entity, &ReviewTileSlot)>()
                .iter(w)
                .find(|(_, slot)| slot.digest == "dig-000")
                .unwrap()
                .0
        };
        rv_click(&mut app, tile, 1);
        let chip = rv_one::<HoverTipRoot>(&mut app);
        let window = rv_one::<PrimaryWindow>(&mut app);
        let button = {
            let w = app.world_mut();
            w.query::<(Entity, &ReviewTilePreviewButton)>()
                .iter(w)
                .find(|(_, b)| b.0 == 0 && b.1 == 0)
                .unwrap()
                .0
        };
        for target in [tile, button] {
            let center = logical_rect(app.world(), target).center();
            app.world_mut()
                .get_mut::<Window>(window)
                .unwrap()
                .set_cursor_position(Some(center));
            settle(&mut app);
            assert_eq!(
                app.world().get::<Visibility>(chip),
                Some(&Visibility::Inherited)
            );
            app.world_mut()
                .resource_mut::<Panel>()
                .review
                .preview_digest = Some("dig-000".into());
            for _ in 0..5 {
                app.update();
                let w = app.world();
                assert_eq!(
                    w.get::<Visibility>(chip),
                    Some(&Visibility::Hidden),
                    "source {target}"
                );
                assert!(!w.get::<FocusRing>(tile).unwrap().active);
                assert!(w.get::<HoverTip>(target).unwrap().0.is_empty());
            }
            app.world_mut()
                .resource_mut::<Panel>()
                .review
                .preview_digest = None;
            settle(&mut app);
            assert!(app.world().get::<FocusRing>(tile).unwrap().active);
            assert!(!app.world().get::<HoverTip>(target).unwrap().0.is_empty());
        }
    }

    #[test]
    fn preview_keeps_the_scrolled_review_grid_stable_behind_it() {
        use crate::discovery_panel::review::ReviewGridPoolMeta;
        use crate::menu_style::MenuScrollBody;

        let mut app = rv_review(UVec2::new(1440, 900), 100);
        let world = app.world_mut();
        for (body, node, mut scroll) in world
            .query::<(&MenuScrollBody, &ComputedNode, &mut ScrollPosition)>()
            .iter_mut(world)
        {
            if body.0 == crate::PauseScreen::Discover && node.size().x > 0.0 {
                scroll.y = 540.0;
            }
        }
        settle(&mut app);
        let grid = |app: &App| {
            let review = &app.world().resource::<Panel>().review;
            let pool = app.world().resource::<ReviewGridPoolMeta>();
            (
                review.grid_width,
                review.grid_height,
                review.grid_scroll_y,
                pool.columns,
                pool.vwin.item_range.clone(),
            )
        };
        let before = grid(&app);
        assert!(before.2 > 0.0 && before.3 > 1);
        for digest in [Some("dig-020"), Some("dig-021"), None] {
            app.world_mut()
                .resource_mut::<Panel>()
                .review
                .preview_digest = digest.map(str::to_owned);
            for _ in 0..5 {
                app.update();
                assert_eq!(grid(&app), before, "preview {digest:?} resized the gallery");
            }
        }
    }

    const LONG_SOURCE_URL: &str = "https://gallery.example/photos/2026/harbor-at-dusk/long-exposure/bracketed-set-04/harbor-00-original-4096x5120-uncompressed-master.png";

    fn rv_preview_long_url(size: UVec2) -> App {
        let mut app = rv_review(size, 8);
        {
            let mut p = app.world_mut().resource_mut::<Panel>();
            p.review.items[0].source_url = LONG_SOURCE_URL.into();
            p.review.preview_digest = Some("dig-000".into());
        }
        settle(&mut app);
        app.world_mut().resource_mut::<Panel>().actions.clear();
        app
    }

    #[test]
    fn preview_long_source_url_ends_in_ellipsis_and_keeps_full_address_for_hover_and_copy() {
        use crate::discovery_panel::preview::{
            PreviewCopyUrlButton, PreviewSourceUrlText, PreviewSourceWell,
        };
        use crate::discovery_panel::DiscoveryUiAction;
        use crate::hover_tip::HoverTip;

        for size in [UVec2::new(1600, 1000), UVec2::new(1120, 720)] {
            let mut app = rv_preview_long_url(size);
            let well = rv_one::<PreviewSourceWell>(&mut app);
            let text = rv_one::<PreviewSourceUrlText>(&mut app);
            {
                let world = app.world();
                let shown = &world.get::<Text>(text).unwrap().0;
                assert!(
                    shown.ends_with('\u{2026}') && shown.chars().count() > 12,
                    "{size}: long source shown as {shown:?}"
                );
                assert!(
                    LONG_SOURCE_URL.starts_with(shown.trim_end_matches('\u{2026}')),
                    "{size}: {shown:?} is not the start of the address"
                );
                let well_r = logical_rect(world, well);
                let text_r = logical_rect(world, text);
                assert!(
                    text_r.width() > 40.0
                        && text_r.min.x >= well_r.min.x
                        && text_r.max.x <= well_r.max.x - 9.0,
                    "{size}: source text {text_r:?} ran past the well {well_r:?}"
                );
                let layout = world.get::<bevy::text::TextLayoutInfo>(text).unwrap();
                let glyphs_w = layout.size.x / layout.scale_factor.max(f32::EPSILON);
                assert!(
                    text_r.min.x + glyphs_w <= well_r.max.x - 9.0,
                    "{size}: source glyphs ({glyphs_w}px) ran past the well {well_r:?}"
                );
                assert_eq!(world.get::<HoverTip>(well).unwrap().0, LONG_SOURCE_URL);
            }

            let copy = rv_one::<PreviewCopyUrlButton>(&mut app);
            rv_click(&mut app, copy, 2);
            let copied: Vec<String> = app
                .world()
                .resource::<Panel>()
                .actions
                .iter()
                .filter_map(|a| match a {
                    DiscoveryUiAction::CopySourceUrl { url } => Some(url.clone()),
                    _ => None,
                })
                .collect();
            assert_eq!(copied, [LONG_SOURCE_URL.to_owned()], "{size}");
        }
    }

    #[test]
    fn preview_source_tooltip_wraps_an_unbroken_address_inside_the_chip() {
        use crate::discovery_panel::preview::PreviewSourceWell;
        use crate::hover_tip::{spawn_hover_tip, HoverTipRoot, HoverTipText};

        let unbroken = format!("https://gallery.example/{}.png", "harbor".repeat(24));
        let signed = format!(
            "https://cdn.example/a/harbor.png?sig={}&exp=1",
            "Xk9fQ2".repeat(270)
        );
        // Hyphens wrap early, so lines end well short of the chip's width.
        let hyphenated = format!(
            "https://cdn.example/{}",
            "AbcdEfghijkLmnpQRstUVWXyZ12-".repeat(60)
        );
        assert!(signed.len() > 1_600 && hyphenated.len() > 1_600);
        for size in [UVec2::new(1600, 1000), UVec2::new(1120, 720)] {
            for url in [&unbroken, &signed, &hyphenated] {
                let mut app = rv_review(size, 8);
                app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
                    std::time::Duration::from_millis(200),
                ));
                app.world_mut()
                    .commands()
                    .spawn(Node {
                        // The app's window-sized UI root.
                        width: Val::Percent(100.0),
                        height: Val::Percent(100.0),
                        position_type: PositionType::Absolute,
                        ..default()
                    })
                    .with_children(spawn_hover_tip);
                {
                    let mut p = app.world_mut().resource_mut::<Panel>();
                    p.review.items[0].source_url = url.clone();
                    p.review.preview_digest = Some("dig-000".into());
                }
                settle(&mut app);
                // A previous tip left the chip at the window's right edge.
                let chip = rv_one::<HoverTipRoot>(&mut app);
                app.world_mut().get_mut::<Node>(chip).unwrap().left = Val::Px(size.x as f32 - 24.0);
                let well = rv_one::<PreviewSourceWell>(&mut app);
                let center = logical_rect(app.world(), well).center();
                let window = rv_one::<PrimaryWindow>(&mut app);
                app.world_mut()
                    .get_mut::<Window>(window)
                    .unwrap()
                    .set_cursor_position(Some(center));
                settle(&mut app);
                settle(&mut app);
                let chip = rv_one::<HoverTipRoot>(&mut app);
                let text = rv_one::<HoverTipText>(&mut app);
                let w = app.world();
                assert_eq!(w.get::<Visibility>(chip), Some(&Visibility::Inherited));
                assert_eq!(&w.get::<Text>(text).unwrap().0, url);
                let chip_r = logical_rect(w, chip);
                let text_r = logical_rect(w, text);
                let layout = w.get::<bevy::text::TextLayoutInfo>(text).unwrap();
                let glyphs = layout.size / layout.scale_factor.max(f32::EPSILON);
                assert!(
                    glyphs.x <= text_r.width() + 0.5
                        && glyphs.y > 30.0
                        && text_r.min.y + glyphs.y <= chip_r.max.y + 0.5
                        && chip_r.min.y >= 0.0
                        && chip_r.max.y <= size.y as f32
                        && chip_r.max.x <= size.x as f32,
                    "{size} {}-byte address clipped: glyph run {glyphs:?} in text box \
                     {text_r:?}, chip {chip_r:?}",
                    url.len()
                );
            }
        }
    }

    #[test]
    fn preview_short_source_url_is_shown_whole() {
        use crate::discovery_panel::preview::PreviewSourceUrlText;
        for size in [UVec2::new(1600, 1000), UVec2::new(1120, 720)] {
            let mut app = rv_review(size, 8);
            {
                let mut p = app.world_mut().resource_mut::<Panel>();
                p.review.items[0].source_url = "https://ex.io/a.png".into();
                p.review.preview_digest = Some("dig-000".into());
            }
            settle(&mut app);
            let text = rv_one::<PreviewSourceUrlText>(&mut app);
            assert_eq!(
                app.world().get::<Text>(text).unwrap().0,
                "https://ex.io/a.png",
                "{size}"
            );
        }
    }

    #[test]
    fn preview_covers_the_body_opaquely_and_leaves_header_and_footer_live() {
        use bevy::color::Alpha;
        for size in [UVec2::new(1600, 1000), UVec2::new(1120, 720)] {
            let mut app = rv_review(size, 8);
            app.world_mut()
                .resource_mut::<Panel>()
                .review
                .preview_digest = Some("dig-000".into());
            settle(&mut app);

            let overlay = rv_one::<PreviewOverlayRoot>(&mut app);
            let body = rv_one::<DiscoverBody>(&mut app);
            let tabs = rv_one::<DiscoverHeaderTabs>(&mut app);
            let save = rv_one::<ReviewFooterPrimaryButton>(&mut app);
            let covered = rv_one::<crate::discovery_panel::review::ReviewWorkspaceRoot>(&mut app);
            {
                let world = app.world();
                let bg = world.get::<BackgroundColor>(overlay).unwrap().0;
                assert_eq!(bg.alpha(), 1.0, "{size}: covered grid shows through");
                // The rounded overlay corners must not reveal covered text.
                assert_eq!(
                    world.get::<Visibility>(covered),
                    Some(&Visibility::Hidden),
                    "{size}"
                );
                let overlay_r = logical_rect(world, overlay);
                assert!(approx_rect(overlay_r, logical_rect(world, body), 0.5));
                for (name, e) in [("tabs", tabs), ("save", save)] {
                    let r = logical_rect(world, e);
                    assert!(
                        r.max.y <= overlay_r.min.y || r.min.y >= overlay_r.max.y,
                        "{size}: overlay {overlay_r:?} covers live {name} {r:?}"
                    );
                }
            }

            // Footer save works with the preview open.
            app.world_mut()
                .resource_mut::<Panel>()
                .review
                .selected
                .insert("dig-000".into());
            settle(&mut app);
            rv_click(&mut app, save, 2);
            {
                let p = app.world().resource::<Panel>();
                assert!(
                    p.review.committing
                        && p.actions
                            .iter()
                            .any(|a| format!("{a:?}").starts_with("Commit")),
                    "{size}: footer save did nothing under preview: {:?}",
                    p.actions
                );
            }

            // Header navigation works with the preview open.
            let mut app = rv_review(size, 8);
            app.world_mut()
                .resource_mut::<Panel>()
                .review
                .preview_digest = Some("dig-000".into());
            settle(&mut app);
            let pools_tab = {
                let w = app.world_mut();
                w.query::<(Entity, &DiscoverTabSegment)>()
                    .iter(w)
                    .find(|(_, t)| t.0 == DiscoveryWorkspace::Pools)
                    .unwrap()
                    .0
            };
            rv_click(&mut app, pools_tab, 2);
            let p = app.world().resource::<Panel>();
            assert_eq!(p.workspace, DiscoveryWorkspace::Pools, "{size}");
            assert!(!p.preview_open(), "{size}");
            let covered = rv_one::<crate::discovery_panel::review::ReviewWorkspaceRoot>(&mut app);
            assert_eq!(
                app.world().get::<Visibility>(covered),
                Some(&Visibility::Inherited),
                "{size}: closing the preview must reveal the Review workspace"
            );
        }
    }

    #[test]
    fn preview_selection_is_not_styled_like_the_save_action() {
        use crate::discovery_panel::preview::PreviewSelectRing;
        let mut app = rv_review(UVec2::new(1600, 1000), 8);
        {
            let mut p = app.world_mut().resource_mut::<Panel>();
            p.review.selected.insert("dig-000".into());
            p.review.preview_digest = Some("dig-000".into());
        }
        settle(&mut app);
        let sel = rv_one::<PreviewSelectButton>(&mut app);
        let ring = rv_one::<PreviewSelectRing>(&mut app);
        let save = rv_one::<ReviewFooterPrimaryButton>(&mut app);
        let world = app.world();
        let sel_key = world.get::<HudKey>(sel).unwrap();
        let save_key = world.get::<HudKey>(save).unwrap();
        assert!(save_key.selected);
        assert!(
            !sel_key.selected,
            "a selected image must not light its key like the Save action"
        );
        let theme = world.resource::<crate::hud_style::HudTheme>();
        assert_eq!(
            world.get::<BackgroundColor>(ring).unwrap().0,
            crate::hud_style::ui_color(theme.search.highlight),
            "the preview ring must match the grid's selected ring"
        );
    }

    #[test]
    fn preview_and_grid_tiles_show_the_same_score_units() {
        use crate::discovery_panel::preview::{
            PreviewCompactDeltaText, PreviewCompactMatchText, PreviewWideDeltaText,
            PreviewWideMatchBig,
        };
        use crate::discovery_panel::review::{ReviewTileDeltaText, ReviewTileMatchText};
        for (size, wide) in [
            (UVec2::new(1600, 1000), true),
            (UVec2::new(1120, 720), false),
        ] {
            let mut app = rv_review(size, 8);
            let tile_texts = |app: &mut App| {
                let w = app.world_mut();
                let m = w
                    .query::<(&ReviewTileMatchText, &Text)>()
                    .iter(w)
                    .map(|(_, t)| t.0.clone())
                    .find(|t| t.contains("92%"))
                    .unwrap();
                let d = w
                    .query::<(&ReviewTileDeltaText, &Text)>()
                    .iter(w)
                    .map(|(_, t)| t.0.clone())
                    .find(|t| t.starts_with("+17.5"))
                    .unwrap();
                (m, d)
            };
            let (tile_m, tile_d) = tile_texts(&mut app);
            app.world_mut()
                .resource_mut::<Panel>()
                .review
                .preview_digest = Some("dig-000".into());
            settle(&mut app);
            let text_of = |app: &mut App, e: Entity| app.world().get::<Text>(e).unwrap().0.clone();
            let (m, d) = if wide {
                let (me, de) = (
                    rv_one::<PreviewWideMatchBig>(&mut app),
                    rv_one::<PreviewWideDeltaText>(&mut app),
                );
                (text_of(&mut app, me), text_of(&mut app, de))
            } else {
                let (me, de) = (
                    rv_one::<PreviewCompactMatchText>(&mut app),
                    rv_one::<PreviewCompactDeltaText>(&mut app),
                );
                (text_of(&mut app, me), text_of(&mut app, de))
            };
            assert_eq!(m, "92%", "{size}");
            assert_eq!(d, "+17.5", "{size}");
            assert!(
                tile_m.ends_with(&m),
                "{size}: tile {tile_m:?} vs preview {m:?}"
            );
            assert!(
                tile_d.starts_with(&d),
                "{size}: tile {tile_d:?} vs preview {d:?}"
            );
        }
    }

    #[test]
    fn review_hint_fits_before_the_sort_controls() {
        use crate::discovery_panel::review::ReviewToolbarHint;
        for width in [1600, 1366, 1280] {
            let mut app = rv_review(UVec2::new(width, 1000), 8);
            let hint = rv_one::<ReviewToolbarHint>(&mut app);
            let world = app.world();
            let bounds = logical_rect(world, hint);
            let layout = world.get::<TextLayoutInfo>(hint).unwrap();
            let glyph_width = layout.size.x / layout.scale_factor.max(f32::EPSILON);
            assert!(
                glyph_width <= bounds.width() + 1.0,
                "{width}: {glyph_width}px hint overflowed its {bounds:?} slot"
            );
        }
    }

    #[test]
    fn review_sort_uses_the_same_active_segment_as_other_discover_switches() {
        use crate::hud_style::{HudAccent, HudSegmented};
        let mut app = rv_review(UVec2::new(1600, 1000), 8);
        let sort = rv_one::<ReviewSortTrack>(&mut app);
        let tabs = rv_one::<DiscoverHeaderTabs>(&mut app);
        let world = app.world();
        assert_eq!(
            world.get::<HudSegmented>(sort).unwrap().accent,
            HudAccent::Hardware
        );
        assert_eq!(
            world.get::<HudSegmented>(sort).unwrap().accent,
            world.get::<HudSegmented>(tabs).unwrap().accent
        );
    }

    #[test]
    fn rv_preview_overlay_captures_wheel_from_review_grid() {
        use crate::menu_style::MenuScrollBody;
        use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
        let mut app = rv_review(UVec2::new(1440, 900), 100);
        app.world_mut()
            .resource_mut::<Panel>()
            .review
            .preview_digest = Some("dig-000".into());
        settle(&mut app);

        let stage_box = rv_one::<crate::discovery_panel::preview::PreviewStageBox>(&mut app);
        let stage_center = logical_rect(app.world(), stage_box).center();
        let win = {
            let w = app.world_mut();
            let mut q = w.query_filtered::<(Entity, &mut Window), With<PrimaryWindow>>();
            let (we, mut window) = q.single_mut(w).unwrap();
            window.set_cursor_position(Some(stage_center));
            we
        };
        app.world_mut().write_message(MouseWheel {
            unit: MouseScrollUnit::Pixel,
            x: 0.0,
            y: -240.0,
            window: win,
        });
        app.update();
        let w = app.world_mut();
        let mut q = w.query::<(&MenuScrollBody, &ScrollPosition, &ComputedNode)>();
        for (_, sp, c) in q.iter(w) {
            if c.size().x > 800.0 {
                assert_eq!(
                    sp.y, 0.0,
                    "wheel over preview stage scrolled the Review grid behind it"
                );
            }
        }
    }

    // ---- Round 2 regression tests (N1, N2, N4, V2, V3) ----

    fn r2_axis_actions(app: &mut App) -> Vec<(u64, u64, spatial_api::TargetAxes)> {
        app.world_mut()
            .resource_mut::<Panel>()
            .drain_actions()
            .into_iter()
            .filter_map(|a| match a {
                crate::discovery_panel::DiscoveryUiAction::UpdateTargetAxes {
                    request_seq,
                    frame_revision,
                    axes,
                    ..
                } => Some((request_seq, frame_revision, axes)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn r2_pause_then_enter_sends_one_commit() {
        use crate::TextEntryTarget;
        let mut app = rv_target(1);
        {
            let mut t = app.world_mut().resource_mut::<TextEntry>();
            t.begin(TextEntryTarget::TargetPole(0), "dark");
            t.paste("XYZ");
        }
        app.update();
        app.world_mut()
            .resource_mut::<TextEntry>()
            .tick_pole_idle(0.6);
        app.update();
        let first = r2_axis_actions(&mut app);
        assert_eq!(first.len(), 1);
        app.world_mut()
            .resource_mut::<TextEntry>()
            .submit_for_test();
        app.update();
        let second = r2_axis_actions(&mut app);
        assert!(
            second.is_empty(),
            "Enter re-sent the same text: first {first:?}\nsecond {second:?}"
        );
    }

    #[test]
    fn r2_pole_edit_keeps_a_pending_sampler() {
        use crate::TextEntryTarget;
        let mut app = rv_target(1);
        {
            let mut p = app.world_mut().resource_mut::<Panel>();
            crate::discovery_panel::target::request_sampler_change(&mut p, "umap");
        }
        r2_axis_actions(&mut app);
        {
            let mut t = app.world_mut().resource_mut::<TextEntry>();
            t.begin(TextEntryTarget::TargetPole(0), "dark");
            t.paste("XYZ");
            t.commit_on_blur();
        }
        app.update();
        let a = r2_axis_actions(&mut app);
        assert_eq!(a.last().unwrap().2.sampler, "umap", "{a:?}");
    }

    #[test]
    fn r2_click_sampler_while_typing_keeps_both() {
        use crate::TextEntryTarget;
        for blur_first in [true, false] {
            let mut app = rv_target(1);
            {
                let mut t = app.world_mut().resource_mut::<TextEntry>();
                t.begin(TextEntryTarget::TargetPole(0), "dark");
                t.paste("XYZ");
            }
            app.update();
            if blur_first {
                app.world_mut().resource_mut::<TextEntry>().commit_on_blur();
            }
            let e = {
                let w = app.world_mut();
                w.query::<(
                    Entity,
                    &crate::discovery_panel::target::TargetSamplerSegmentButton,
                )>()
                .iter(w)
                .find(|(_, b)| b.0 == 1)
                .unwrap()
                .0
            };
            rv_click(&mut app, e, 1);
            if !blur_first {
                app.world_mut().resource_mut::<TextEntry>().commit_on_blur();
                app.update();
            }
            let a = r2_axis_actions(&mut app);
            let last = &a.last().unwrap().2;
            assert_eq!(
                (last.sampler.as_str(), last.x_neg.as_str()),
                ("umap", "darkXYZ"),
                "blur_first={blur_first}"
            );
        }
    }

    #[test]
    fn r2_undo_during_paged_refresh_keeps_restored() {
        use spatial_api::ReviewPage;
        let all = sample_review_items(6, true);
        let mut p = rv_panel(0, true);
        p.review.items = all[..3].to_vec();
        p.review.listing_epoch = 1;
        let o = p.review.order;
        p.review.apply_review_page(
            1,
            None,
            o,
            true,
            ReviewPage {
                items: all[..2].to_vec(),
                next_cursor: Some("c".into()),
                total: 3,
            },
        );
        p.review
            .apply_undo_restored(vec![all[4].clone()], false, 0.0);
        p.review.apply_review_page(
            1,
            None,
            o,
            false,
            ReviewPage {
                items: vec![all[2].clone()],
                next_cursor: None,
                total: 4,
            },
        );
        let l = p.review.listed_digests();
        assert!(l.contains(&all[4].digest), "restored tile vanished: {l:?}");
    }

    #[test]
    fn r2_extreme_aspects_really_render() {
        use crate::discovery_panel::{review::ReviewTileThumbImage, PreviewTextureBank};
        for (w0, h0) in [(128u32, 384u32), (1000, 3000), (3000, 1000), (64, 64)] {
            let mut app = rv_review(UVec2::new(960, 540), 3);
            let h = rv_image(&mut app, w0, h0);
            for k in spatial_api::THUMBNAIL_BUCKETS {
                app.world_mut()
                    .resource_mut::<PreviewTextureBank>()
                    .thumbnails
                    .insert(("dig-000".into(), k), h.clone());
            }
            settle(&mut app);
            let w = app.world_mut();
            let mut n = 0;
            for (_, i, c) in w
                .query::<(&ReviewTileThumbImage, &ImageNode, &ComputedNode)>()
                .iter(w)
            {
                if i.image == h {
                    n += 1;
                    assert!((c.size().x / c.size().y / (w0 as f32 / h0 as f32) - 1.0).abs() < 0.03);
                }
            }
            assert_eq!(n, 1);
        }
    }

    #[test]
    fn r2_partial_last_row_tiles_match_full_row_width() {
        use crate::discovery_panel::review::ReviewTileSlot;
        let mut app = rv_review(UVec2::new(1920, 1080), 10);
        settle(&mut app);
        let w = app.world_mut();
        let mut row0_w = None;
        let mut row1_w = None;
        for (slot, node, c) in w.query::<(&ReviewTileSlot, &Node, &ComputedNode)>().iter(w) {
            if node.display != Display::None && slot.col == 0 {
                if slot.row == 0 {
                    row0_w = Some(c.size().x);
                } else if slot.row == 1 {
                    row1_w = Some(c.size().x);
                }
            }
        }
        let w0 = row0_w.expect("row 0 col 0 visible");
        let w1 = row1_w.expect("partial row 1 col 0 visible");
        assert!(
            (w0 - w1).abs() < 1.5,
            "partial last row tile stretched: full row={w0}, partial row={w1}"
        );
    }

    #[test]
    fn r2_point_key_display_name_strips_scheme_prefix() {
        use crate::discovery_panel::state::point_key_display_name;
        assert_eq!(
            point_key_display_name("local:0:ridge-amber.png"),
            "ridge-amber.png"
        );
        assert_eq!(
            point_key_display_name("local:12:/home/user/pics/harbor-dusk.png"),
            "harbor-dusk.png"
        );
        assert_eq!(point_key_display_name("/a/b/sunset.jpg"), "sunset.jpg");
        assert_eq!(point_key_display_name("plain.png"), "plain.png");
    }

    #[test]
    fn f2_cancelling_sampler_switch_commits_pending_pole_drafts() {
        use crate::TextEntryTarget;
        let mut app = rv_target(1);
        // 1. Start UMAP switch.
        {
            let mut p = app.world_mut().resource_mut::<Panel>();
            crate::discovery_panel::target::request_sampler_change(&mut p, "umap");
        }
        r2_axis_actions(&mut app);
        // 2. Edit a pole while UMAP is pending.
        {
            let mut t = app.world_mut().resource_mut::<TextEntry>();
            t.begin(TextEntryTarget::TargetPole(0), "dark");
            t.paste("XYZ");
            t.commit_on_blur();
        }
        app.update();
        let edit_actions = r2_axis_actions(&mut app);
        assert_eq!(edit_actions.last().unwrap().2.sampler, "umap");
        assert_eq!(edit_actions.last().unwrap().2.x_neg, "darkXYZ");
        // 3. Re-pick accepted sampler ("pca") to give up on UMAP -> must commit pole draft on pca!
        {
            let mut p = app.world_mut().resource_mut::<Panel>();
            crate::discovery_panel::target::request_sampler_change(&mut p, "pca");
        }
        let cancel_actions = r2_axis_actions(&mut app);
        assert_eq!(
            cancel_actions.len(),
            1,
            "cancelling sampler switch stranded pending pole drafts: {cancel_actions:?}"
        );
        assert_eq!(cancel_actions[0].2.sampler, "pca");
        assert_eq!(cancel_actions[0].2.x_neg, "darkXYZ");
    }

    fn crawler_schema() -> SourceSchema {
        serde_json::from_value(serde_json::json!({
            "plugin_id": "builtin:url-catalog",
            "alias": "url-catalog",
            "label": "Web URL",
            "description": "Crawl public pages anonymously using gallery-dl, yt-dlp, direct HTML, or a custom command.",
            "widgets": [
                {
                    "kind": "text",
                    "id": "url",
                    "label": "URL",
                    "placeholder": "https://example.com/gallery/*",
                    "value": ""
                },
                {
                    "kind": "select",
                    "id": "crawler",
                    "label": "Crawler",
                    "value": "all",
                    "options": [
                        {"value": "all", "label": "All"},
                        {"value": "gallery-dl", "label": "gallery-dl"},
                        {"value": "yt-dlp", "label": "yt-dlp"},
                        {"value": "html", "label": "Direct HTML"},
                        {"value": "custom", "label": "Custom"}
                    ]
                },
                {
                    "kind": "text",
                    "id": "custom_crawler",
                    "label": "Custom crawler",
                    "detail": "Prints one media URL per line. Use {url} for the page URL, or it is appended.",
                    "placeholder": "e.g. gallery-dl -G {url}",
                    "value": ""
                },
                {
                    "kind": "slider",
                    "id": "page_start",
                    "label": "First page",
                    "value": 1.0,
                    "minimum": 0.0,
                    "maximum": 10000.0,
                    "step": 1.0
                }
            ],
            "visible_when": {
                "custom_crawler": {"op": "equals", "field": "crawler", "value": "custom"},
                "page_start": {"op": "contains", "field": "url", "value": "*"}
            },
            "uses_browser_cookies": false
        }))
        .expect("crawler schema")
    }

    fn descendant_of(world: &World, mut entity: Entity, ancestor: Entity) -> bool {
        while let Some(parent) = world.get::<ChildOf>(entity) {
            if parent.parent() == ancestor {
                return true;
            }
            entity = parent.parent();
        }
        false
    }

    fn saved_pool_row(id: &str, image: u32, video: u32) -> PoolRow {
        let mut config = spatial_api::ControlValues::new();
        config.insert(
            "url".into(),
            ControlValue::Text("https://example.org/gallery".into()),
        );
        config.insert(
            "min_short_side".into(),
            ControlValue::Number(f64::from(image)),
        );
        config.insert(
            "min_video_short_side".into(),
            ControlValue::Number(f64::from(video)),
        );
        PoolRow {
            pool: CrawlPool {
                entry: SourceEntry {
                    plugin_id: "builtin:url-catalog".into(),
                    entry_id: id.into(),
                    config,
                },
                enabled: true,
            },
            from_catalog: false,
            label: id.into(),
            summary: format!("image ≥ {image} px · video ≥ {video} px"),
            display_identity: "https://example.org/gallery".into(),
            uses_query: false,
            provider_available: true,
        }
    }

    #[test]
    fn discover_add_pool_form_shows_fields_and_status() {
        let mut app = discover_app(UVec2::new(1440, 900), 1.0);
        app.init_resource::<crate::StartMenuState>()
            .add_systems(Update, (update_start_panels, update_start_text));
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        {
            let mut panel = app
                .world_mut()
                .resource_mut::<crate::discovery_panel::Panel>();
            panel.offer = sample_offer(false);
            panel.workspace = crate::discovery_panel::DiscoveryWorkspace::Pools;
            panel.pools.pools.clear();
            panel.filters = spatial_api::DiscoveryFilters {
                image_short_side: 1536,
                video_short_side: 720,
                min_megapixels: 2.5,
            };
        }
        {
            let mut form = app.world_mut().resource_mut::<SourcesForm>();
            form.set_connected(true);
            form.switch(crate::FormPurpose::Discovery);
            form.show_schemas(vec![crawler_schema()]);
        }
        settle(&mut app);

        {
            let world = app.world_mut();
            let drawer = world
                .query_filtered::<Entity, With<PoolsAddDrawer>>()
                .single(world)
                .unwrap();
            assert_eq!(
                world.get::<Node>(drawer).unwrap().display,
                Display::Flex,
                "Discover's Add pool drawer must be visible"
            );
            let mut fields = world.query::<(Entity, &Node, &ViewerUiPanel)>();
            let mut shown: Vec<usize> = fields
                .iter(world)
                .filter_map(|(entity, node, panel)| match panel {
                    ViewerUiPanel::SourceField(index)
                        if node.display == Display::Flex
                            && descendant_of(world, entity, drawer) =>
                    {
                        Some(*index)
                    }
                    _ => None,
                })
                .collect();
            shown.sort_unstable();
            assert_eq!(
                shown,
                vec![0, 1],
                "URL and Crawler fields only; minimum image megapixels is shared"
            );
            let mut labels = world.query::<(Entity, &Text, &ViewerUiText)>();
            let mut label = |index: usize| {
                labels
                    .iter(world)
                    .find_map(|(entity, text, kind)| match kind {
                        ViewerUiText::SourceFieldLabel(at)
                            if *at == index && descendant_of(world, entity, drawer) =>
                        {
                            Some(text.0.as_str())
                        }
                        _ => None,
                    })
            };
            assert_eq!(label(0), Some("URL"));
            assert_eq!(label(1), Some("Crawler"));
            let type_label = labels
                .iter(world)
                .find_map(|(entity, text, kind)| match kind {
                    ViewerUiText::SourceTypeLabel if descendant_of(world, entity, drawer) => {
                        Some(text.0.as_str())
                    }
                    _ => None,
                });
            assert_eq!(type_label, Some("Web URL"));
            // Page and custom-crawler fields stay hidden until triggered.
            let extra_shown = fields.iter(world).any(|(entity, node, panel)| {
                matches!(panel, ViewerUiPanel::SourceField(2))
                    && node.display == Display::Flex
                    && descendant_of(world, entity, drawer)
            });
            assert!(
                !extra_shown,
                "page and custom crawler fields hide by default"
            );
        }

        // Choosing Custom crawler reveals the Custom crawler command field.
        {
            let mut form = app.world_mut().resource_mut::<SourcesForm>();
            form.pick_field_value(1, "custom".into());
        }
        settle(&mut app);
        {
            let world = app.world_mut();
            let drawer = world
                .query_filtered::<Entity, With<PoolsAddDrawer>>()
                .single(world)
                .unwrap();
            let mut labels = world.query::<(Entity, &Text, &ViewerUiText)>();
            let custom_label = labels
                .iter(world)
                .find_map(|(entity, text, kind)| match kind {
                    ViewerUiText::SourceFieldLabel(2) if descendant_of(world, entity, drawer) => {
                        Some(text.0.as_str())
                    }
                    _ => None,
                });
            assert_eq!(custom_label, Some("Custom crawler"));
            let custom_detail = labels
                .iter(world)
                .find_map(|(entity, text, kind)| match kind {
                    ViewerUiText::SourceFieldDetail(2) if descendant_of(world, entity, drawer) => {
                        Some(text.0.as_str())
                    }
                    _ => None,
                });
            assert!(
                custom_detail.is_some_and(|detail| detail.contains("{url}")),
                "Custom crawler must surface its detail caption: {custom_detail:?}"
            );
            let mut value_styles =
                world.query::<(Entity, &Text, &crate::menu_style::MenuText, &ViewerUiText)>();
            let custom_placeholder =
                value_styles
                    .iter(world)
                    .find_map(|(entity, text, style, kind)| match kind {
                        ViewerUiText::SourceFieldValue(2)
                            if descendant_of(world, entity, drawer) =>
                        {
                            Some((text.0.clone(), style.ink))
                        }
                        _ => None,
                    });
            assert_eq!(
                custom_placeholder,
                Some((
                    "e.g. gallery-dl -G {url}".to_owned(),
                    Some(crate::menu_style::MenuInk::MUTED),
                ))
            );
        }
        {
            let mut form = app.world_mut().resource_mut::<SourcesForm>();
            form.pick_field_value(1, "gallery-dl".into());
        }
        settle(&mut app);

        let status_text = |app: &mut App| -> Option<String> {
            let world = app.world_mut();
            let drawer = world
                .query_filtered::<Entity, With<PoolsAddDrawer>>()
                .single(world)
                .unwrap();
            let mut statuses = world.query::<(Entity, &Text, &ViewerUiText)>();
            statuses
                .iter(world)
                .find_map(|(entity, text, kind)| match kind {
                    ViewerUiText::SourceFormStatus if descendant_of(world, entity, drawer) => {
                        Some(text.0.clone())
                    }
                    _ => None,
                })
        };

        // Adding with no URL shows a busy status, then the host's validation
        // error instead of failing silently.
        {
            let mut form = app.world_mut().resource_mut::<SourcesForm>();
            form.begin_add();
        }
        settle(&mut app);
        assert_eq!(status_text(&mut app).as_deref(), Some("Checking..."));
        let (ticket, sent) = {
            let mut form = app.world_mut().resource_mut::<SourcesForm>();
            match form.take_requests().into_iter().next().expect("validate") {
                crate::SourcesRequest::Validate { ticket, config, .. } => (ticket, config),
                other => panic!("unexpected request {other:?}"),
            }
        };
        {
            let mut form = app.world_mut().resource_mut::<SourcesForm>();
            form.validated(
                &ticket,
                sent,
                spatial_api::SourceValidateResponse {
                    valid: false,
                    normalized: None,
                    error: Some("Missing required `url` field".into()),
                },
            );
        }
        settle(&mut app);
        assert_eq!(
            status_text(&mut app).as_deref(),
            Some("Missing required `url` field"),
            "missing URL must surface a validation error"
        );

        // A numbered URL reveals the crawler's page fields.
        {
            let mut form = app.world_mut().resource_mut::<SourcesForm>();
            form.set_text_field(0, "https://example.com/gallery/*".into());
        }
        settle(&mut app);
        {
            let world = app.world_mut();
            let drawer = world
                .query_filtered::<Entity, With<PoolsAddDrawer>>()
                .single(world)
                .unwrap();
            let mut labels = world.query::<(Entity, &Text, &ViewerUiText)>();
            let mut label = |index: usize| {
                labels
                    .iter(world)
                    .find_map(|(entity, text, kind)| match kind {
                        ViewerUiText::SourceFieldLabel(at)
                            if *at == index && descendant_of(world, entity, drawer) =>
                        {
                            Some(text.0.as_str())
                        }
                        _ => None,
                    })
            };
            assert_eq!(label(2), Some("First page"));
            let mut fields = world.query::<(Entity, &Node, &ViewerUiPanel)>();
            let page_shown = fields.iter(world).any(|(entity, node, panel)| {
                matches!(panel, ViewerUiPanel::SourceField(2))
                    && node.display == Display::Flex
                    && descendant_of(world, entity, drawer)
            });
            assert!(page_shown, "page fields show once the URL has *");
        }

        // Submitting a valid pool saves its membership without stamping per-pool filter copies.
        let (ticket, sent) = {
            let mut form = app.world_mut().resource_mut::<SourcesForm>();
            form.begin_add();
            match form.take_requests().into_iter().next().expect("validate") {
                crate::SourcesRequest::Validate { ticket, config, .. } => (ticket, config),
                other => panic!("unexpected request {other:?}"),
            }
        };
        {
            let mut form = app.world_mut().resource_mut::<SourcesForm>();
            form.validated(
                &ticket,
                sent.clone(),
                spatial_api::SourceValidateResponse {
                    valid: true,
                    normalized: Some(sent),
                    error: None,
                },
            );
        }
        settle(&mut app);
        let panel = app.world().resource::<Panel>();
        let saved = panel
            .actions
            .iter()
            .find_map(|action| match action {
                DiscoveryUiAction::SavePools {
                    pools: Some(pools),
                    filters: None,
                    ..
                } => Some(pools),
                _ => None,
            })
            .expect("submitting the Add pool form must save pool membership without overriding shared filters");
        assert_eq!(saved.len(), 1);
        assert!(!saved[0].entry.config.contains_key("min_short_side"));
        assert!(!saved[0].entry.config.contains_key("min_video_short_side"));
        assert!(!saved[0].entry.config.contains_key("min_megapixels"));
        assert_eq!(saved[0].entry.config["crawler"].as_text(), "gallery-dl");
        assert_eq!(
            status_text(&mut app).as_deref(),
            Some("Pool validated."),
            "a saved pool reports validation success"
        );
    }

    #[test]
    fn discover_open_keeps_catalog_overlay_closed() {
        let mut app = discover_app(UVec2::new(1440, 900), 1.0);
        app.init_resource::<crate::StartMenuState>()
            .add_systems(Update, (update_start_panels, update_start_text));
        let panel_display = |app: &mut App, wanted: fn(&ViewerUiPanel) -> bool| {
            let world = app.world_mut();
            let mut nodes = world.query::<(&Node, &ViewerUiPanel)>();
            nodes
                .iter(world)
                .find_map(|(node, panel)| wanted(panel).then_some(node.display))
                .unwrap()
        };
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_catalog_options_screen();
        settle(&mut app);
        assert_eq!(
            panel_display(&mut app, |panel| matches!(
                panel,
                ViewerUiPanel::StartOverlay
            )),
            Display::Flex
        );
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        settle(&mut app);
        assert_eq!(
            panel_display(&mut app, |panel| matches!(
                panel,
                ViewerUiPanel::StartOverlay
            )),
            Display::None,
            "Catalog overlay stays closed while Discover is open"
        );
        assert_eq!(
            panel_display(&mut app, |panel| matches!(panel, ViewerUiPanel::Discover)),
            Display::Flex
        );
    }

    #[test]
    fn discover_shared_filters_live_in_pools_only_with_inline_units_and_draggable_sliders() {
        use bevy::input::{mouse::MouseButtonInput, ButtonState};

        let mut app = discover_app(UVec2::new(1440, 900), 1.0);
        app.init_resource::<crate::StartMenuState>()
            .add_systems(Update, (update_start_panels, update_start_text));
        app.add_systems(PostUpdate, super::mark_drawn);
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel.offer = sample_offer(false);
            panel.workspace = DiscoveryWorkspace::Pools;
            panel.pools.pools = vec![saved_pool_row("saved", 1536, 480)];
            panel.pools.state_revision = 3;
            panel.filters = spatial_api::DiscoveryFilters {
                image_short_side: 1536,
                video_short_side: 480,
                min_megapixels: 1.5,
            };
        }
        settle(&mut app);

        let slider_for = |app: &mut App, kind: PoolsSharedFilterKind| -> Entity {
            let world = app.world_mut();
            world
                .query::<(Entity, &PoolsSharedFilterSlider)>()
                .iter(world)
                .find(|(_, slider)| slider.kind == kind)
                .map(|(entity, _)| entity)
                .expect("shared filter slider")
        };
        let value_for = |app: &mut App, kind: PoolsSharedFilterKind| -> String {
            let world = app.world_mut();
            world
                .query::<(&PoolsSharedFilterValue, &Text)>()
                .iter(world)
                .find(|(marker, _)| marker.kind == kind)
                .map(|(_, text)| text.0.clone())
                .expect("shared filter readout")
        };

        // Pools renders inline units (no parenthesized "(px)" anywhere in Discover).
        {
            let world = app.world_mut();
            let track = world
                .query_filtered::<Entity, With<PoolsSharedFiltersTrack>>()
                .single(world)
                .unwrap();
            assert_eq!(world.get::<Node>(track).unwrap().display, Display::Flex);
            let mut all_text = world.query::<&Text>();
            assert!(
                !all_text.iter(world).any(|text| text.0.contains("(px)")),
                "Discover labels must never use parenthesized (px) units"
            );
        }
        assert_eq!(
            value_for(&mut app, PoolsSharedFilterKind::ImageShortSide),
            "1536 px"
        );
        assert_eq!(
            value_for(&mut app, PoolsSharedFilterKind::ImageMegapixels),
            "1.5 MP"
        );
        assert_eq!(
            value_for(&mut app, PoolsSharedFilterKind::VideoResolution),
            "480p"
        );

        // Drag the Video resolution slider across common p and K increments up to 16K,
        // including dragging well off the track vertically (dy = +48 px) in 2D mode.
        let video_slider = slider_for(&mut app, PoolsSharedFilterKind::VideoResolution);
        let video_rect = logical_rect(app.world(), video_slider);
        let at_fraction = |rect: Rect, fraction: f32, dy: f32| {
            Vec2::new(rect.min.x + fraction * rect.width(), rect.center().y + dy)
        };
        let mut win = set_primary_window_cursor(&mut app, at_fraction(video_rect, 0.5, 0.0));
        app.update();
        app.world_mut().resource_mut::<Panel>().actions.clear();
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Pressed,
            window: win,
        });
        app.update();

        let video_stops = spatial_api::VIDEO_RESOLUTION_STOPS;
        let last_idx = (video_stops.len() - 1) as f32;
        for (idx, expected_label, dy) in [
            (0usize, "Off", 0.0_f32),
            (1, "144p", 48.0),
            (5, "720p", -42.0),
            (6, "1080p", 55.0),
            (8, "4K", -36.0),
            (9, "8K", 40.0),
            (10, "16K", 60.0),
        ] {
            let fraction = idx as f32 / last_idx;
            win = set_primary_window_cursor(&mut app, at_fraction(video_rect, fraction, dy));
            app.update();
            app.update();
            assert_eq!(
                value_for(&mut app, PoolsSharedFilterKind::VideoResolution),
                expected_label
            );
            assert_eq!(
                app.world().resource::<Panel>().filters.video_short_side,
                video_stops[idx]
            );
            assert!(
                !app.world()
                    .resource::<Panel>()
                    .actions
                    .iter()
                    .any(|a| matches!(a, DiscoveryUiAction::SavePools { .. })),
                "slider drag must not spam SavePools before mouse release"
            );
        }
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Released,
            window: win,
        });
        app.update();
        app.update();
        {
            let panel = app.world().resource::<Panel>();
            assert_eq!(panel.filters.video_short_side, 8640);
            let saves: Vec<_> = panel
                .actions
                .iter()
                .filter_map(|action| match action {
                    DiscoveryUiAction::SavePools { pools, filters, .. } => Some((pools, *filters)),
                    _ => None,
                })
                .collect();
            assert_eq!(saves.len(), 1, "release flushes exactly one SavePools");
            assert!(
                saves[0].0.is_none(),
                "filter-only saves must leave pool membership untouched"
            );
            assert_eq!(saves[0].1.map(|f| f.video_short_side), Some(8640));
        }

        // Drag the shared Image megapixels slider from near max, then move to 0 (Off)
        // and release in the EXACT SAME frame to verify release-frame motion is applied.
        let mp_slider = slider_for(&mut app, PoolsSharedFilterKind::ImageMegapixels);
        let mp_rect = logical_rect(app.world(), mp_slider);
        app.world_mut().resource_mut::<Panel>().actions.clear();
        win = set_primary_window_cursor(&mut app, at_fraction(mp_rect, 0.99, 0.0));
        app.update();
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Pressed,
            window: win,
        });
        app.update();
        app.update();
        assert_eq!(
            value_for(&mut app, PoolsSharedFilterKind::ImageMegapixels),
            "50 MP"
        );
        // Move off-track to fraction 0.0 AND release Left in the same frame!
        win = set_primary_window_cursor(&mut app, at_fraction(mp_rect, 0.0, 48.0));
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Released,
            window: win,
        });
        app.update();
        app.update();
        assert_eq!(
            value_for(&mut app, PoolsSharedFilterKind::ImageMegapixels),
            "Off"
        );
        {
            let panel = app.world().resource::<Panel>();
            assert_eq!(panel.filters.min_megapixels, 0.0);
            let mp_saves: Vec<_> = panel
                .actions
                .iter()
                .filter_map(|action| match action {
                    DiscoveryUiAction::SavePools {
                        pools: None,
                        filters: Some(f),
                        ..
                    } => Some(f.min_megapixels),
                    _ => None,
                })
                .collect();
            assert_eq!(
                mp_saves,
                vec![0.0],
                "same-frame move + release must persist the release-frame stop once"
            );
        }

        // Review has the renamed "Tile size" slider (inline left of the track, zero overlap)
        // and NO duplicated short-side controls.
        app.world_mut().resource_mut::<Panel>().workspace = DiscoveryWorkspace::Review;
        // Also verify empty state when a duplicate item ALSO fails size filters directs
        // to Pools & Search instead of claiming unhiding duplicates would show it.
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel.filters.image_short_side = 2048;
            panel.review.hide_near_duplicates = true;
            panel.review.items = vec![spatial_api::ReviewItem {
                digest: "small-dup".into(),
                source_url: "https://example.org/small.jpg".into(),
                plugin_id: "builtin:url-catalog".into(),
                width: 640,
                height: 480,
                format: "jpg".into(),
                bytes: 1000,
                staged_seq: 1,
                score: None,
                dhash: None,
                perceptual_duplicate: true,
                media_type: "image".into(),
            }];
        }
        settle(&mut app);
        {
            let world = app.world_mut();
            let review_root = world
                .query_filtered::<Entity, With<ReviewWorkspaceRoot>>()
                .single(world)
                .unwrap();
            let (label_entity, size_label) = world
                .query_filtered::<(Entity, &Text), With<ReviewSizeLabel>>()
                .single(world)
                .unwrap();
            assert_eq!(size_label.0, "Tile size");
            let tile_slider = world
                .query_filtered::<Entity, With<ReviewSizeSlider>>()
                .single(world)
                .unwrap();
            let label_rect = logical_rect(world, label_entity);
            let slider_rect = logical_rect(world, tile_slider);
            assert!(
                label_rect.max.x <= slider_rect.min.x + 1.0,
                "Tile size label ({label_rect:?}) must sit cleanly left of slider ({slider_rect:?})"
            );
            let mut texts = world.query::<(Entity, &Text)>();
            let review_texts: Vec<String> = texts
                .iter(world)
                .filter(|(entity, _)| descendant_of(world, *entity, review_root))
                .map(|(_, text)| text.0.clone())
                .collect();
            assert!(
                review_texts
                    .iter()
                    .any(|t| t == "All items hidden by size filters"),
                "duplicate item below size filter must direct user to size filters: {review_texts:?}"
            );
            assert!(
                !review_texts.iter().any(|t| {
                    t == "Image short side"
                        || t == "Video short side"
                        || t == "Min short side"
                        || t == "Tiles"
                }),
                "Review must not duplicate short-side controls or keep the old 'Tiles' label: {review_texts:?}"
            );
        }
    }

    #[test]
    fn discover_in_world_sliders_drag_continuously_through_offscreen_pointer() {
        use bevy::input::{mouse::MouseButtonInput, ButtonState};

        let mut app = rv_review(UVec2::new(1600, 900), 8);
        {
            let world = app.world_mut();
            let camera = world
                .query_filtered::<Entity, With<Camera2d>>()
                .single(world)
                .unwrap();
            let discover = world
                .query::<(Entity, &ViewerUiPanel)>()
                .iter(world)
                .find(|(_, panel)| matches!(panel, ViewerUiPanel::Discover))
                .map(|(entity, _)| entity)
                .expect("Discover panel");
            // Mirror `DiscoverWorldPlugin`: mount Discover on its own dedicated
            // offscreen UI root so unrelated window HUD nodes (`spawn_entry`) do
            // not share a flex row with the in-world panel.
            let in_world_root = world
                .spawn((
                    Node {
                        width: Val::Percent(100.0),
                        height: Val::Percent(100.0),
                        ..default()
                    },
                    UiTargetCamera(camera),
                ))
                .id();
            world.entity_mut(discover).insert(ChildOf(in_world_root));
            let mut in_world = world.resource_mut::<crate::DiscoverInWorld>();
            in_world.enabled = true;
            in_world.camera = Some(camera);
            in_world.root = Some(in_world_root);
            in_world.size = UVec2::new(1600, 900);
        }
        settle(&mut app);

        let win = {
            let world = app.world_mut();
            let mut windows = world.query_filtered::<Entity, With<PrimaryWindow>>();
            windows.single(world).unwrap()
        };

        // 1. Drag "Tile size" slider in-world across multiple held frames (including moving off the track vertically).
        let tile_slider = rv_one::<ReviewSizeSlider>(&mut app);
        let tile_rect = logical_rect(app.world(), tile_slider);
        assert!(
            tile_rect.width() > 20.0,
            "Tile size slider laid out: {tile_rect:?}"
        );
        let start = Vec2::new(
            tile_rect.min.x + 0.2 * tile_rect.width(),
            tile_rect.center().y,
        );
        app.world_mut()
            .resource_mut::<crate::DiscoverUiPointer>()
            .cursor = Some(start);
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Pressed,
            window: win,
        });
        app.update();
        assert_eq!(
            app.world().resource::<crate::DiscoverUiPointer>().pressed,
            Some(tile_slider),
            "in-world pointer must capture the MenuSlider itself, never its decorative SliderDisplay child"
        );
        for (fraction, y_offset) in [(0.35_f32, 0.0_f32), (0.7, 28.0), (0.95, -24.0), (0.1, 12.0)] {
            app.world_mut()
                .resource_mut::<crate::DiscoverUiPointer>()
                .cursor = Some(Vec2::new(
                tile_rect.min.x + fraction * tile_rect.width(),
                tile_rect.center().y + y_offset,
            ));
            app.update();
            let got = app.world().resource::<Panel>().review.tile_size.fraction();
            assert!(
                (got - fraction).abs() < 0.05,
                "in-world Tile size drag at fraction {fraction} (dy={y_offset}): got {got}"
            );
        }
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Released,
            window: win,
        });
        app.update();

        // 2. Switch to Pools & Search in-world and drag Video resolution slider smoothly to 16K.
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel.workspace = DiscoveryWorkspace::Pools;
            panel.pools.pools = vec![saved_pool_row("saved", 1024, 480)];
            panel.actions.clear();
        }
        settle(&mut app);

        let video_slider = {
            let world = app.world_mut();
            world
                .query::<(Entity, &PoolsSharedFilterSlider)>()
                .iter(world)
                .find(|(_, slider)| slider.kind == PoolsSharedFilterKind::VideoResolution)
                .map(|(entity, _)| entity)
                .unwrap()
        };
        let video_rect = logical_rect(app.world(), video_slider);
        assert!(
            video_rect.width() > 20.0,
            "Video slider laid out: {video_rect:?}"
        );
        app.world_mut()
            .resource_mut::<crate::DiscoverUiPointer>()
            .cursor = Some(Vec2::new(
            video_rect.min.x + 0.5 * video_rect.width(),
            video_rect.center().y,
        ));
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Pressed,
            window: win,
        });
        app.update();
        assert_eq!(
            app.world().resource::<crate::DiscoverUiPointer>().pressed,
            Some(video_slider)
        );
        // Brief loss of pointer hit (e.g. cursor leaves gallery rect briefly while held)
        // must NOT release capture or flush SavePools prematurely.
        app.world_mut()
            .resource_mut::<crate::DiscoverUiPointer>()
            .cursor = None;
        app.update();
        assert_eq!(
            app.world().resource::<crate::DiscoverUiPointer>().pressed,
            Some(video_slider),
            "held in-world slider capture must survive a frame without a direct surface hit"
        );
        assert!(
            !app.world()
                .resource::<Panel>()
                .actions
                .iter()
                .any(|action| matches!(action, DiscoveryUiAction::SavePools { .. })),
            "held slider must not commit SavePools while left mouse is still pressed"
        );
        // Move in-world cursor to 16K (off-track vertically) AND release in the SAME frame!
        app.world_mut()
            .resource_mut::<crate::DiscoverUiPointer>()
            .cursor = Some(Vec2::new(video_rect.max.x, video_rect.center().y + 18.0));
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Released,
            window: win,
        });
        app.update();
        assert_eq!(
            app.world().resource::<Panel>().filters.video_short_side,
            8640,
            "same-frame in-world move + release must apply release-frame cursor motion"
        );
        let in_world_saves: Vec<_> = app
            .world()
            .resource::<Panel>()
            .actions
            .iter()
            .filter_map(|action| match action {
                DiscoveryUiAction::SavePools {
                    pools: None,
                    filters: Some(f),
                    ..
                } => Some(f.video_short_side),
                _ => None,
            })
            .collect();
        assert_eq!(
            in_world_saves,
            vec![8640],
            "releasing an in-world Pools slider drag persists the release-frame filter once"
        );
    }

    fn set_primary_window_cursor(app: &mut App, position: Vec2) -> Entity {
        let w = app.world_mut();
        let mut q = w.query_filtered::<(Entity, &mut Window), With<PrimaryWindow>>();
        let (entity, mut window) = q.single_mut(w).unwrap();
        window.set_cursor_position(Some(position));
        entity
    }

    #[test]
    fn review_tiles_keep_facts_in_hover_info_and_hide_captions() {
        let mut app = rv_review(UVec2::new(1440, 900), 8);
        let captions: Vec<Display> = {
            let world = app.world_mut();
            let mut q =
                world.query::<(&crate::discovery_panel::review::ReviewTileCaption, &Node)>();
            q.iter(world).map(|(_, node)| node.display).collect()
        };
        assert!(!captions.is_empty());
        assert!(
            captions.iter().all(|display| *display == Display::None),
            "no title/caption may show under Review image cards: {captions:?}"
        );

        let (hover_text, tile_rect) = {
            let world = app.world_mut();
            let mut slots = world.query::<(
                Entity,
                &ReviewTileSlot,
                &Node,
                &ComputedNode,
                &UiGlobalTransform,
                &HoverTip,
            )>();
            let (entity, _, _, _, _, hover) = slots
                .iter(world)
                .find(|(_, slot, node, ..)| {
                    slot.digest == "dig-000" && node.display == Display::Flex
                })
                .expect("visible dig-000 tile");
            (hover.0.clone(), logical_rect(world, entity))
        };
        assert!(
            hover_text.contains("\u{00d7}"),
            "hover info must keep image dimensions: {hover_text:?}"
        );
        assert!(
            hover_text.contains("Match 92%") && hover_text.contains("+17.5 vs seed"),
            "hover info must carry the match/delta facts that captions used to show: {hover_text:?}"
        );
        assert!(
            (tile_rect.height() - tile_rect.width()).abs() < 1.5,
            "caption space removed: tile {tile_rect:?} should be its square thumbnail"
        );

        let (preview_tips, open_tips) = {
            let world = app.world_mut();
            let mut preview = world.query::<(
                &crate::discovery_panel::review::ReviewTilePreviewButton,
                &HoverTip,
            )>();
            let preview_tips: Vec<String> =
                preview.iter(world).map(|(_, tip)| tip.0.clone()).collect();
            let mut open = world.query::<(
                &crate::discovery_panel::review::ReviewTileOpenButton,
                &HoverTip,
            )>();
            let open_tips: Vec<String> = open.iter(world).map(|(_, tip)| tip.0.clone()).collect();
            (preview_tips, open_tips)
        };
        assert!(
            preview_tips.iter().all(|tip| tip == "Preview (I)"),
            "2D overlay mode hover explains in-modal preview: {preview_tips:?}"
        );
        assert!(
            open_tips.iter().all(|tip| tip == "Open in default app (O)"),
            "open action hover stays useful: {open_tips:?}"
        );

        app.world_mut()
            .resource_mut::<crate::DiscoverInWorld>()
            .enabled = true;
        settle(&mut app);
        let in_world_preview_tips: Vec<String> = {
            let world = app.world_mut();
            let mut preview = world.query::<(
                &crate::discovery_panel::review::ReviewTilePreviewButton,
                &HoverTip,
            )>();
            preview.iter(world).map(|(_, tip)| tip.0.clone()).collect()
        };
        assert!(
            in_world_preview_tips
                .iter()
                .all(|tip| tip == "Show in world"),
            "3D in-world mode hover explains the world card: {in_world_preview_tips:?}"
        );
    }

    #[test]
    fn review_tiles_resize_between_column_breakpoints() {
        use crate::discovery_panel::review::ReviewTileSlot;
        let mut app = rv_review(UVec2::new(1440, 900), 8);
        for fraction in [0.47, 0.49, 0.51] {
            let size = ReviewTileSize::new(fraction);
            app.world_mut().resource_mut::<Panel>().review.tile_size = size;
            settle(&mut app);
            let world = app.world_mut();
            let width = world
                .query::<(&ReviewTileSlot, &ComputedNode)>()
                .iter(world)
                .find(|(slot, _)| !slot.digest.is_empty())
                .map(|(_, node)| node.size().x * node.inverse_scale_factor())
                .unwrap();
            assert!(
                (width - size.min_width()).abs() <= 1.5,
                "rendered width {width}, requested {}",
                size.min_width()
            );
        }
    }

    #[test]
    fn review_tile_size_slider_drags_continuously() {
        use bevy::input::{mouse::MouseButtonInput, ButtonState};
        let mut app = rv_review(UVec2::new(1440, 900), 8);
        let slider = rv_one::<crate::discovery_panel::review::ReviewSizeSlider>(&mut app);
        let rect = logical_rect(app.world(), slider);
        let fraction_to_point =
            |fraction: f32| Vec2::new(rect.min.x + fraction * rect.width(), rect.center().y);
        let mut win = set_primary_window_cursor(&mut app, fraction_to_point(0.5));
        app.update();
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Pressed,
            window: win,
        });
        app.update();
        assert!(
            (app.world().resource::<Panel>().review.tile_size.fraction() - 0.5).abs() < 0.04,
            "press sets the slider value"
        );

        for fraction in [0.0, 0.15, 0.35, 0.6, 0.85, 1.0] {
            win = set_primary_window_cursor(&mut app, fraction_to_point(fraction));
            app.update();
            let world = app.world_mut();
            let tile_size = world.resource::<Panel>().review.tile_size;
            assert!(
                (tile_size.fraction() - fraction).abs() < 0.04,
                "held drag fraction {fraction}: got {tile_size:?}"
            );
            assert!(
                (tile_size.min_width()
                    - (ReviewTileSize::MIN_WIDTH
                        + (ReviewTileSize::MAX_WIDTH - ReviewTileSize::MIN_WIDTH) * fraction))
                    .abs()
                    < 4.0,
                "continuous tile width at fraction {fraction}: {}",
                tile_size.min_width()
            );
            let mut fills = world
                .query_filtered::<&Node, With<crate::discovery_panel::review::ReviewSizeFill>>();
            let fill = fills.single(world).unwrap();
            match fill.width {
                Val::Percent(percent) => {
                    assert!(
                        (percent / 100.0 - fraction).abs() < 0.04,
                        "slider fill {percent}"
                    );
                }
                other => panic!("expected percent fill, got {other:?}"),
            }
        }
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Released,
            window: win,
        });
        app.update();
        app.update();
        // No S/M/L segmented control remains: the continuous slider is the only control.
        let world = app.world_mut();
        let mut tracks =
            world.query_filtered::<&Node, With<crate::discovery_panel::review::ReviewSizeTrack>>();
        assert_eq!(tracks.iter(world).count(), 1);
        let mut sliders = world.query::<&ReviewSizeSlider>();
        assert_eq!(sliders.iter(world).count(), 1);
    }

    /// Mirrors `DiscoverWorldPlugin::sync_discover_ui_surface` in UI-only tests:
    /// when `in_world` is enabled, `update_pause_panels` hides `PauseOverlay`, so
    /// the Discover panel mounts directly under the UI root instead.
    fn set_discover_in_world(app: &mut App, enabled: bool) {
        let (discover, overlay, root) = {
            let world = app.world_mut();
            let discover = world
                .query::<(Entity, &ViewerUiPanel)>()
                .iter(world)
                .find(|(_, panel)| matches!(panel, ViewerUiPanel::Discover))
                .map(|(entity, _)| entity)
                .expect("Discover panel");
            let overlay = world
                .query::<(Entity, &ViewerUiPanel)>()
                .iter(world)
                .find(|(_, panel)| matches!(panel, ViewerUiPanel::PauseOverlay))
                .map(|(entity, _)| entity)
                .expect("PauseOverlay");
            let root = world
                .get::<ChildOf>(overlay)
                .map(ChildOf::parent)
                .expect("overlay parent root");
            (discover, overlay, root)
        };
        {
            let mut in_world = app.world_mut().resource_mut::<crate::DiscoverInWorld>();
            in_world.enabled = enabled;
            if in_world.size == UVec2::ZERO {
                in_world.size = UVec2::new(1440, 900);
            }
        }
        let target = if enabled { root } else { overlay };
        app.world_mut().entity_mut(discover).insert(ChildOf(target));
        settle(app);
    }

    #[test]
    fn review_expand_icon_tracks_world_card_state() {
        use crate::discovery_panel::review::ReviewTilePreviewIcon;
        use crate::hud_style::HudIcon;
        let mut app = rv_review(UVec2::new(1440, 900), 8);
        set_discover_in_world(&mut app, true);
        let controls_for_digest = |app: &mut App, digest: &str| -> (Entity, Entity) {
            let world = app.world_mut();
            let mut slots = world.query::<&ReviewTileSlot>();
            let slot = slots
                .iter(world)
                .find(|slot| slot.digest == digest)
                .map(|slot| (slot.row, slot.col))
                .unwrap();
            let mut icons = world.query::<(Entity, &ReviewTilePreviewIcon)>();
            let icon = icons
                .iter(world)
                .find(|(_, icon)| icon.0 == slot.0 && icon.1 == slot.1)
                .map(|(entity, _)| entity)
                .unwrap();
            let mut buttons = world.query::<(
                Entity,
                &crate::discovery_panel::review::ReviewTilePreviewButton,
            )>();
            let button = buttons
                .iter(world)
                .find(|(_, button)| button.0 == slot.0 && button.1 == slot.1)
                .map(|(entity, _)| entity)
                .unwrap();
            (icon, button)
        };
        let (icon, button) = controls_for_digest(&mut app, "dig-000");
        assert_eq!(
            app.world().get::<ImageNode>(icon).unwrap().image,
            HudIcon::Expand.handle()
        );
        assert_eq!(
            app.world().get::<HoverTip>(button).unwrap().0,
            "Show in world"
        );
        app.world_mut()
            .resource_mut::<Panel>()
            .world_cards
            .insert("dig-000".into());
        settle(&mut app);
        assert_eq!(
            app.world().get::<ImageNode>(icon).unwrap().image,
            HudIcon::Minimize.handle(),
            "a tile whose image is in the world shows the minimize icon"
        );
        assert_eq!(
            app.world().get::<HoverTip>(button).unwrap().0,
            "Return to Discover",
            "a tile whose image is in the world advertises returning to Discover"
        );
        set_discover_in_world(&mut app, false);
        let (icon, button) = controls_for_digest(&mut app, "dig-000");
        assert_eq!(
            app.world().get::<ImageNode>(icon).unwrap().image,
            HudIcon::Expand.handle(),
            "switching to 2D overlay mode restores the preview expand icon"
        );
        assert_eq!(
            app.world().get::<HoverTip>(button).unwrap().0,
            "Preview (I)",
            "switching to 2D overlay mode advertises the 2D preview"
        );
        set_discover_in_world(&mut app, true);
        app.world_mut()
            .resource_mut::<Panel>()
            .world_cards
            .remove("dig-000");
        settle(&mut app);
        let (icon, button) = controls_for_digest(&mut app, "dig-000");
        assert_eq!(
            app.world().get::<ImageNode>(icon).unwrap().image,
            HudIcon::Expand.handle(),
            "removing the world card restores the expand icon"
        );
        assert_eq!(
            app.world().get::<HoverTip>(button).unwrap().0,
            "Show in world"
        );
    }

    #[test]
    fn review_expand_and_double_click_queue_world_commands() {
        use crate::discovery_panel::review::ReviewTilePreviewButton;
        use crate::discovery_panel::DiscoverWorldCommand;
        use bevy::input::{mouse::MouseButtonInput, ButtonState};

        // Expand icon click: queues Expand and marks the digest as in world.
        let mut app = rv_review(UVec2::new(1440, 900), 8);
        set_discover_in_world(&mut app, true);
        let tile_entity = {
            let world = app.world_mut();
            let mut slots = world.query::<(Entity, &ReviewTileSlot)>();
            slots
                .iter(world)
                .find(|(_, slot)| slot.digest == "dig-000")
                .map(|(entity, _)| entity)
                .unwrap()
        };
        let tile_center = logical_rect(app.world(), tile_entity).center();
        set_primary_window_cursor(&mut app, tile_center);
        settle(&mut app);
        let preview_button = {
            let world = app.world_mut();
            let mut slots = world.query::<&ReviewTileSlot>();
            let slot = slots
                .iter(world)
                .find(|slot| slot.digest == "dig-000")
                .map(|slot| (slot.row, slot.col))
                .unwrap();
            let mut buttons = world.query::<(Entity, &ReviewTilePreviewButton)>();
            buttons
                .iter(world)
                .find(|(_, button)| button.0 == slot.0 && button.1 == slot.1)
                .map(|(entity, _)| entity)
                .unwrap()
        };
        let button_center = logical_rect(app.world(), preview_button).center();
        let win = set_primary_window_cursor(&mut app, button_center);
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Pressed,
            window: win,
        });
        app.update();
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Released,
            window: win,
        });
        app.update();
        app.update();
        {
            let panel = app.world().resource::<Panel>();
            assert!(
                panel.world_cards.contains("dig-000"),
                "pop-out button marks world card"
            );
            assert!(
                panel.review.selected.is_empty(),
                "pop-out button does not select the tile"
            );
            assert!(
                matches!(
                    panel.world_commands.front(),
                    Some(DiscoverWorldCommand::SpawnBillboard { digest, bucket, tile_rect })
                        if digest == "dig-000" && *bucket == spatial_api::MAX_THUMBNAIL_SIDE && tile_rect.width() > 1.0
                ),
                "pop-out button queues SpawnBillboard in front of the player: {:?}",
                panel.world_commands
            );
        }

        // Double-click tile (including at a 380ms human interval): queues SpawnBillboard
        // in front without net selection change, keeping the icon state.
        let mut app = rv_review(UVec2::new(1440, 900), 8);
        set_discover_in_world(&mut app, true);
        let tile_entity = {
            let world = app.world_mut();
            let mut slots = world.query::<(Entity, &ReviewTileSlot)>();
            slots
                .iter(world)
                .find(|(_, slot)| slot.digest == "dig-000")
                .map(|(entity, _)| entity)
                .unwrap()
        };
        // Two clicks ~380 ms apart (inside standard double-click window).
        app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(95),
        ));
        rv_click(&mut app, tile_entity, 1);
        rv_click(&mut app, tile_entity, 1);
        {
            let panel = app.world().resource::<Panel>();
            assert!(panel.world_cards.contains("dig-000"));
            assert!(
                !panel.review.selected.contains("dig-000"),
                "double-click toggles selection back so net selection is unchanged"
            );
            assert!(
                panel
                    .world_commands
                    .iter()
                    .any(|command| matches!(command, DiscoverWorldCommand::SpawnBillboard { digest, .. } if digest == "dig-000")),
                "double-click queues a front billboard: {:?}",
                panel.world_commands
            );
            assert!(
                panel.review.preview_digest.is_none(),
                "double-click spawns a billboard instead of the modal preview"
            );
        }

        // In-world Discover pointer routing: double-click through `apply_discover_pointer`
        // (even on consecutive frames at low FPS) reliably emits SpawnBillboard with no
        // net change to Review selection.
        let mut app = rv_review(UVec2::new(1440, 900), 8);
        set_discover_in_world(&mut app, true);
        let (camera, tile_center, win) = {
            let world = app.world_mut();
            let camera = world
                .query_filtered::<Entity, With<Camera2d>>()
                .single(world)
                .unwrap();
            let tile_entity = world
                .query::<(Entity, &ReviewTileSlot)>()
                .iter(world)
                .find(|(_, slot)| slot.digest == "dig-000")
                .map(|(entity, _)| entity)
                .unwrap();
            let tile_center = logical_rect(world, tile_entity).center();
            let win = world
                .query_filtered::<Entity, With<PrimaryWindow>>()
                .single(world)
                .unwrap();
            (camera, tile_center, win)
        };
        {
            let mut in_world = app.world_mut().resource_mut::<crate::DiscoverInWorld>();
            in_world.enabled = true;
            in_world.camera = Some(camera);
            in_world.size = UVec2::new(1440, 900);
        }
        // Keep window cursor off-panel so only `DiscoverUiPointer.cursor` drives clicks.
        set_primary_window_cursor(&mut app, Vec2::new(2.0, 2.0));
        app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(80),
        ));
        app.world_mut()
            .resource_mut::<crate::DiscoverUiPointer>()
            .cursor = Some(tile_center);
        app.update();
        // Click 1 press + release.
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Pressed,
            window: win,
        });
        app.update();
        assert!(
            app.world()
                .resource::<Panel>()
                .review
                .selected
                .contains("dig-000"),
            "first in-world click selects the tile"
        );
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Released,
            window: win,
        });
        // Immediate click 2 press on the very next frame.
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Pressed,
            window: win,
        });
        app.update();
        {
            let panel = app.world().resource::<Panel>();
            assert!(
                !panel.review.selected.contains("dig-000"),
                "second in-world click restores tile selection"
            );
            assert!(
                panel.world_cards.contains("dig-000"),
                "in-world double-click marks card as popped out"
            );
            assert!(
                panel.world_commands.iter().any(|command| matches!(
                    command,
                    DiscoverWorldCommand::SpawnBillboard { digest, .. } if digest == "dig-000"
                )),
                "in-world double-click queues SpawnBillboard: {:?}",
                panel.world_commands
            );
        }

        // Intervening Clear Selection or an empty-space click must invalidate a
        // pending double-click so a second click on the same tile never pops it
        // out accidentally.
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel.world_commands.clear();
            panel.world_cards.clear();
            panel.review.clear_selection();
        }
        // Release mouse, click tile once, clear selection, click tile again.
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Released,
            window: win,
        });
        app.update();
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Pressed,
            window: win,
        });
        app.update();
        app.world_mut()
            .resource_mut::<Panel>()
            .review
            .clear_selection();
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Released,
            window: win,
        });
        app.update();
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Pressed,
            window: win,
        });
        app.update();
        assert!(
            app.world().resource::<Panel>().world_commands.is_empty(),
            "Clear Selection between two clicks must prevent double-click pop-out"
        );

        // Now move cursor to empty space (top-left corner), click once, then
        // return to the tile and click again within the double-click window.
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Released,
            window: win,
        });
        app.world_mut()
            .resource_mut::<crate::DiscoverUiPointer>()
            .cursor = Some(Vec2::new(5.0, 5.0));
        app.update();
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Pressed,
            window: win,
        });
        app.update();
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Released,
            window: win,
        });
        app.world_mut()
            .resource_mut::<crate::DiscoverUiPointer>()
            .cursor = Some(tile_center);
        app.update();
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Pressed,
            window: win,
        });
        app.update();
        assert!(
            app.world().resource::<Panel>().world_commands.is_empty(),
            "clicking empty space between two clicks on a tile must prevent double-click pop-out"
        );
    }

    #[test]
    fn review_2d_overlay_mode_opens_in_modal_preview_on_expand_and_double_click() {
        use crate::discovery_panel::review::ReviewTilePreviewButton;
        use bevy::input::{mouse::MouseButtonInput, ButtonState};

        // 2D overlay mode (in_world.enabled == false): preview button opens in-modal preview.
        let mut app = rv_review(UVec2::new(1440, 900), 8);
        let tile_entity = {
            let world = app.world_mut();
            let mut slots = world.query::<(Entity, &ReviewTileSlot)>();
            slots
                .iter(world)
                .find(|(_, slot)| slot.digest == "dig-000")
                .map(|(entity, _)| entity)
                .unwrap()
        };
        let tile_center = logical_rect(app.world(), tile_entity).center();
        set_primary_window_cursor(&mut app, tile_center);
        settle(&mut app);
        let preview_button = {
            let world = app.world_mut();
            let mut slots = world.query::<&ReviewTileSlot>();
            let slot = slots
                .iter(world)
                .find(|slot| slot.digest == "dig-000")
                .map(|slot| (slot.row, slot.col))
                .unwrap();
            let mut buttons = world.query::<(Entity, &ReviewTilePreviewButton)>();
            buttons
                .iter(world)
                .find(|(_, button)| button.0 == slot.0 && button.1 == slot.1)
                .map(|(entity, _)| entity)
                .unwrap()
        };
        let button_center = logical_rect(app.world(), preview_button).center();
        let win = set_primary_window_cursor(&mut app, button_center);
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Pressed,
            window: win,
        });
        app.update();
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Released,
            window: win,
        });
        app.update();
        {
            let panel = app.world().resource::<Panel>();
            assert_eq!(panel.review.preview_digest.as_deref(), Some("dig-000"));
            assert!(panel.world_commands.is_empty());
        }

        // Double-click in 2D overlay mode also opens the in-modal preview.
        let mut app = rv_review(UVec2::new(1440, 900), 8);
        let tile_entity = {
            let world = app.world_mut();
            let mut slots = world.query::<(Entity, &ReviewTileSlot)>();
            slots
                .iter(world)
                .find(|(_, slot)| slot.digest == "dig-000")
                .map(|(entity, _)| entity)
                .unwrap()
        };
        app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(16),
        ));
        rv_click(&mut app, tile_entity, 1);
        rv_click(&mut app, tile_entity, 1);
        {
            let panel = app.world().resource::<Panel>();
            assert_eq!(panel.review.preview_digest.as_deref(), Some("dig-000"));
            assert!(panel.world_commands.is_empty());
        }
    }

    #[test]
    fn review_shift_click_range_selects_three_tiles_in_both_2d_and_3d_modes() {
        use crate::{Action, ControlBindings, Input};

        for in_world in [false, true] {
            let mut app = rv_review(UVec2::new(1440, 900), 8);
            app.add_systems(
                PreUpdate,
                crate::update_ui_input_capture.after(bevy::ui::UiSystems::Focus),
            );
            set_discover_in_world(&mut app, in_world);
            settle(&mut app);
            assert_eq!(
                app.world().resource::<crate::UiInputCapture>().menu_open,
                !in_world,
                "2D overlay sets menu_open while 3D in-world leaves the scene live (in_world={in_world})"
            );

            let find_tile = |app: &mut App, digest: &str| {
                let world = app.world_mut();
                let mut slots = world.query::<(Entity, &ReviewTileSlot)>();
                slots
                    .iter(world)
                    .find(|(_, slot)| slot.digest == digest)
                    .map(|(entity, _)| entity)
                    .unwrap()
            };
            let tile_0 = find_tile(&mut app, "dig-000");
            let tile_2 = find_tile(&mut app, "dig-002");

            // Plain click selects tile 0 and anchors the range.
            rv_click(&mut app, tile_0, 1);
            {
                let panel = app.world().resource::<Panel>();
                assert_eq!(panel.review.selected.len(), 1);
                assert!(panel.review.selected.contains("dig-000"));
            }

            // Hold Shift (resolved through ControlBindings for DiscoverRangeSelect)
            // and click tile 2: must select all three tiles (dig-000, dig-001, dig-002)
            // in both 2D overlay mode (menu_open == true) and 3D in-world mode.
            let shift_key = app
                .world()
                .resource::<ControlBindings>()
                .chords(Action::DiscoverRangeSelect)
                .find_map(|chord| match chord.input {
                    Input::Modifier(modifier) => Some(modifier.keys()[0]),
                    Input::Key(code) => Some(code),
                    _ => None,
                })
                .expect("DiscoverRangeSelect must have a keyboard binding");
            app.world_mut()
                .resource_mut::<ButtonInput<KeyCode>>()
                .press(shift_key);
            rv_click(&mut app, tile_2, 1);
            app.world_mut()
                .resource_mut::<ButtonInput<KeyCode>>()
                .release(shift_key);

            let panel = app.world().resource::<Panel>();
            assert_eq!(
                panel.review.selected.len(),
                3,
                "Shift-click across three tiles must select the entire range (in_world={in_world}, selected={:?})",
                panel.review.selected
            );
            for digest in ["dig-000", "dig-001", "dig-002"] {
                assert!(
                    panel.review.selected.contains(digest),
                    "expected {digest} in Shift-click range (in_world={in_world})"
                );
            }
        }
    }

    #[test]
    fn in_world_review_right_click_consumes_world_right_click_not_raw_press() {
        use crate::discovery_panel::DiscoverTileCommand;
        use crate::ContextMenu;
        use bevy::input::{mouse::MouseButtonInput, ButtonState};

        let mut app = rv_review(UVec2::new(1440, 900), 8);
        set_discover_in_world(&mut app, true);
        let tile_entity = {
            let world = app.world_mut();
            let mut slots = world.query::<(Entity, &ReviewTileSlot)>();
            slots
                .iter(world)
                .find(|(_, slot)| slot.digest == "dig-000")
                .map(|(entity, _)| entity)
                .unwrap()
        };
        let tile_center = logical_rect(app.world(), tile_entity).center();
        {
            let mut pointer = app.world_mut().resource_mut::<crate::DiscoverUiPointer>();
            pointer.cursor = Some(tile_center);
            pointer.over_ui = true;
        }
        let win = set_primary_window_cursor(&mut app, tile_center);
        // Raw right-mouse press must NOT open the tile menu in 3D mode (camera look owns it).
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Right,
            state: ButtonState::Pressed,
            window: win,
        });
        app.update();
        assert!(
            !app.world()
                .resource::<ContextMenu<DiscoverTileCommand>>()
                .is_open(),
            "in-world Discover must never capture raw right-button presses"
        );
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Right,
            state: ButtonState::Released,
            window: win,
        });
        app.update();
        assert!(
            !app.world()
                .resource::<ContextMenu<DiscoverTileCommand>>()
                .is_open(),
            "releasing after a look-drag (no WorldRightClick) keeps the tile menu closed"
        );
        // A plain right-click release (emitted by the viewer as WorldRightClick) opens it.
        app.world_mut().write_message(crate::WorldRightClick);
        app.update();
        assert!(
            app.world()
                .resource::<ContextMenu<DiscoverTileCommand>>()
                .is_open(),
            "WorldRightClick opens the tile context menu over the hovered tile"
        );
    }

    #[test]
    fn in_world_target_viewport_does_not_capture_secondary_drag() {
        use crate::discovery_panel::target::TargetViewportContainer;
        use crate::discovery_panel::ViewportDrag;
        use bevy::input::{mouse::MouseButtonInput, ButtonState};

        let mut app = rv_target(1);
        set_discover_in_world(&mut app, true);
        let vp_entity = rv_one::<TargetViewportContainer>(&mut app);
        let vp_center = logical_rect(app.world(), vp_entity).center();
        {
            let mut pointer = app.world_mut().resource_mut::<crate::DiscoverUiPointer>();
            pointer.cursor = Some(vp_center);
            pointer.over_ui = true;
        }
        let win = set_primary_window_cursor(&mut app, vp_center);
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Right,
            state: ButtonState::Pressed,
            window: win,
        });
        app.update();
        assert!(
            app.world().resource::<Panel>().target.drag.is_none(),
            "3D in-world Target viewport must leave right-drag to the viewer's camera look"
        );
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Right,
            state: ButtonState::Released,
            window: win,
        });
        app.update();

        // In 2D overlay mode, secondary drag still orbits the Target sphere.
        set_discover_in_world(&mut app, false);
        let vp_center = logical_rect(app.world(), vp_entity).center();
        let win = set_primary_window_cursor(&mut app, vp_center);
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Right,
            state: ButtonState::Pressed,
            window: win,
        });
        app.update();
        assert!(
            matches!(
                app.world().resource::<Panel>().target.drag,
                Some(ViewportDrag::Orbit { .. })
            ),
            "2D overlay Target viewport keeps secondary-drag orbit"
        );
    }

    fn pointer_apply_app() -> (App, Entity, Entity, Entity) {
        let mut app = discover_app(UVec2::new(1440, 900), 1.0);
        let (camera, panel, button) = {
            let world = app.world_mut();
            let roots: Vec<Entity> = world
                .query::<(Entity, &Node, Option<&ChildOf>)>()
                .iter(world)
                .filter(|(_, _, child)| child.is_none())
                .map(|(entity, _, _)| entity)
                .collect();
            for root in roots {
                world.despawn(root);
            }
            let cameras: Vec<Entity> = world
                .query_filtered::<Entity, With<Camera2d>>()
                .iter(world)
                .collect();
            for camera in cameras {
                world.despawn(camera);
            }
            let camera = world
                .spawn((
                    Camera2d,
                    IsDefaultUiCamera,
                    Camera {
                        computed: ComputedCameraValues {
                            target_info: Some(RenderTargetInfo {
                                physical_size: UVec2::new(1440, 900),
                                scale_factor: 1.0,
                            }),
                            ..default()
                        },
                        viewport: Some(Viewport {
                            physical_size: UVec2::new(1440, 900),
                            ..default()
                        }),
                        ..default()
                    },
                ))
                .id();
            let mut commands = world.commands();
            let panel = commands
                .spawn((
                    Node {
                        width: Val::Percent(100.0),
                        height: Val::Percent(100.0),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        ..default()
                    },
                    UiTargetCamera(camera),
                    BackgroundColor(Color::NONE),
                ))
                .id();
            let panel_body = commands
                .spawn((
                    Node {
                        width: Val::Px(200.0),
                        height: Val::Px(200.0),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        ..default()
                    },
                    Interaction::default(),
                    FocusPolicy::Block,
                    RelativeCursorPosition::default(),
                    InheritedVisibility::VISIBLE,
                    ViewerUiPanel::Discover,
                    ChildOf(panel),
                ))
                .id();
            let button = commands
                .spawn((
                    Button,
                    Node {
                        width: Val::Px(40.0),
                        height: Val::Px(20.0),
                        ..default()
                    },
                    FocusPolicy::Block,
                    RelativeCursorPosition::default(),
                    InheritedVisibility::VISIBLE,
                    ChildOf(panel_body),
                ))
                .id();
            world.flush();
            (camera, panel_body, button)
        };
        // Propagate the target camera and lay out the test nodes.
        for _ in 0..4 {
            app.update();
        }
        (app, camera, panel, button)
    }

    #[test]
    fn in_world_pointer_maps_and_drives_offscreen_ui_interactions() {
        let (mut app, camera, panel, button) = pointer_apply_app();
        {
            let mut pause = app.world_mut().resource_mut::<PauseMenuState>();
            pause.open_discovery();
            assert!(!pause.paused);
            let mut world = app.world_mut().resource_mut::<crate::DiscoverInWorld>();
            world.enabled = true;
            world.camera = Some(camera);
            world.size = UVec2::new(1600, 900);
        }
        app.update();
        let button_center = logical_rect(app.world(), button).center();
        let panel_corner = logical_rect(app.world(), panel).min + Vec2::new(5.0, 5.0);
        assert!(
            button_center.x > 1.0 && button_center.y > 1.0,
            "test UI laid out: {button_center:?}"
        );
        {
            let mut pointer = app.world_mut().resource_mut::<crate::DiscoverUiPointer>();
            pointer.cursor = Some(button_center);
            pointer.pressed = None;
            pointer.over_ui = false;
            pointer.ui_click = false;
        }
        use bevy::input::{mouse::MouseButtonInput, ButtonState};
        let win = {
            let world = app.world_mut();
            let mut windows = world.query_filtered::<Entity, With<PrimaryWindow>>();
            windows.single(world).unwrap()
        };
        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Pressed,
            window: win,
        });
        app.update();
        {
            let world = app.world();
            let pointer = world.resource::<crate::DiscoverUiPointer>();
            assert_eq!(
                world.get::<Interaction>(button).copied(),
                Some(Interaction::Pressed)
            );
            assert_eq!(pointer.pressed, Some(button), "pressed node is remembered");
            assert!(pointer.over_ui, "an interactive button owns the pointer");
            let relative = world.get::<RelativeCursorPosition>(button).unwrap();
            assert!(relative.cursor_over);
            assert!(relative
                .normalized
                .is_some_and(|p| p.abs().max_element() < 0.02));
        }

        // Held press: Interaction stays Hovered on offscreen nodes (focus resets
        // Pressed), while the pressed-node memory carries drag controls.
        app.update();
        {
            let world = app.world();
            let pointer = world.resource::<crate::DiscoverUiPointer>();
            assert_eq!(
                world.get::<Interaction>(button).copied(),
                Some(Interaction::Hovered)
            );
            assert_eq!(pointer.pressed, Some(button));
            assert!(pointer.over_ui);
        }

        // Moving onto the panel's own background still keeps pointer ownership
        // inside Discover (the drag bar below handles selection and movement).
        {
            let mut pointer = app.world_mut().resource_mut::<crate::DiscoverUiPointer>();
            pointer.cursor = Some(panel_corner);
        }
        app.update();
        {
            let world = app.world();
            let pointer = world.resource::<crate::DiscoverUiPointer>();
            assert!(
                pointer.over_ui,
                "panel background claims pointer so clicks don't leak into the world"
            );
            assert_eq!(
                pointer.pressed,
                Some(button),
                "held press survives moving off its node"
            );
            assert_eq!(
                world.get::<Interaction>(button).copied(),
                Some(Interaction::None)
            );
            assert_eq!(
                world.get::<Interaction>(panel).copied(),
                Some(Interaction::Hovered)
            );
        }

        app.world_mut().write_message(MouseButtonInput {
            button: MouseButton::Left,
            state: ButtonState::Released,
            window: win,
        });
        app.update();
        assert_eq!(
            app.world().resource::<crate::DiscoverUiPointer>().pressed,
            None
        );

        // Even at the outermost corner of the opaque gallery quad (outside any
        // rounded/chamfered node bounds), a surface hit still claims `over_ui`
        // so clicks and scroll cannot leak through to the scene behind it.
        {
            let mut pointer = app.world_mut().resource_mut::<crate::DiscoverUiPointer>();
            pointer.cursor = Some(Vec2::new(0.5, 0.5));
        }
        app.update();
        {
            let world = app.world();
            let pointer = world.resource::<crate::DiscoverUiPointer>();
            assert!(
                pointer.over_ui,
                "opaque gallery quad corner still claims pointer ownership"
            );
            assert_eq!(
                world.get::<Interaction>(button).copied(),
                Some(Interaction::None)
            );
            assert_eq!(
                world.get::<Interaction>(panel).copied(),
                Some(Interaction::None)
            );
        }

        // A pointer miss clears every offscreen interaction and relative cursor.
        app.world_mut()
            .resource_mut::<crate::DiscoverUiPointer>()
            .cursor = None;
        app.update();
        {
            let world = app.world();
            let pointer = world.resource::<crate::DiscoverUiPointer>();
            assert!(!pointer.over_ui);
            assert_eq!(pointer.pressed, None);
            assert_eq!(
                world.get::<Interaction>(panel).copied(),
                Some(Interaction::None)
            );
            assert_eq!(
                world.get::<Interaction>(button).copied(),
                Some(Interaction::None)
            );
        }
    }

    #[test]
    fn apply_discover_pointer_maps_logical_cursor_into_supersampled_2x_nodes() {
        use bevy::app::{HierarchyPropagatePlugin, PropagateSet};
        use bevy::camera::{RenderTargetInfo, Viewport};
        use bevy::input::InputPlugin;
        use bevy::text::CosmicFontSystem;
        use bevy::ui::ui_surface::UiSurface;
        use bevy::ui::{
            ui_layout_system, ComputedUiRenderTargetInfo, ComputedUiTargetCamera,
            RelativeCursorPosition, UiScale, UiSystems,
        };

        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            InputPlugin,
            HierarchyPropagatePlugin::<ComputedUiTargetCamera>::new(PostUpdate),
            HierarchyPropagatePlugin::<ComputedUiRenderTargetInfo>::new(PostUpdate),
        ))
        .init_resource::<UiScale>()
        .init_resource::<CosmicFontSystem>()
        .init_resource::<UiSurface>()
        .init_resource::<PauseMenuState>()
        .init_resource::<crate::DiscoverInWorld>()
        .init_resource::<crate::DiscoverUiPointer>()
        .configure_sets(
            PostUpdate,
            (
                UiSystems::Prepare,
                PropagateSet::<ComputedUiTargetCamera>::default(),
                PropagateSet::<ComputedUiRenderTargetInfo>::default(),
                UiSystems::Layout,
            )
                .chain(),
        )
        .add_systems(Update, crate::discovery_panel::apply_discover_pointer)
        .add_systems(
            PostUpdate,
            (
                bevy::ui::update::propagate_ui_target_cameras.in_set(UiSystems::Prepare),
                ui_layout_system.in_set(UiSystems::Layout),
            ),
        );

        let cam = app
            .world_mut()
            .spawn((
                Camera2d,
                Camera {
                    viewport: Some(Viewport {
                        physical_size: UVec2::new(3200, 1800),
                        ..default()
                    }),
                    ..default()
                },
            ))
            .id();
        app.world_mut()
            .get_mut::<Camera>(cam)
            .unwrap()
            .computed
            .target_info = Some(RenderTargetInfo {
            physical_size: UVec2::new(3200, 1800),
            scale_factor: 2.0,
        });
        {
            let mut in_world = app.world_mut().resource_mut::<crate::DiscoverInWorld>();
            in_world.enabled = true;
            in_world.camera = Some(cam);
            in_world.size = UVec2::new(1600, 900);
            in_world.scale_factor = 2.0;
        }
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();

        // Button occupies logical [100..200, 50..100], laid out by real Bevy
        // UI layout at scale_factor = 2.0 (physical [200..400, 100..200]).
        let root = app
            .world_mut()
            .spawn((
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Percent(100.0),
                    ..default()
                },
                UiTargetCamera(cam),
                InheritedVisibility::VISIBLE,
            ))
            .id();
        let btn = app
            .world_mut()
            .spawn((
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(100.0),
                    top: Val::Px(50.0),
                    width: Val::Px(100.0),
                    height: Val::Px(50.0),
                    ..default()
                },
                InheritedVisibility::VISIBLE,
                Interaction::None,
                RelativeCursorPosition::default(),
                ChildOf(root),
            ))
            .id();

        app.update();
        let computed = app.world().get::<ComputedNode>(btn).unwrap();
        assert_eq!(computed.size(), Vec2::new(200.0, 100.0));
        assert!((computed.inverse_scale_factor() - 0.5).abs() < 1e-4);

        app.world_mut()
            .resource_mut::<crate::DiscoverUiPointer>()
            .cursor = Some(Vec2::new(150.0, 75.0));
        app.update();
        assert_eq!(
            *app.world().get::<Interaction>(btn).unwrap(),
            Interaction::Hovered,
            "logical cursor must hit a 2x supersampled node via inverse_scale_factor"
        );
        let rel = app.world().get::<RelativeCursorPosition>(btn).unwrap();
        assert!(rel.cursor_over);
        assert!(rel
            .normalized
            .is_some_and(|p| p.abs_diff_eq(Vec2::ZERO, 1e-3)));

        app.world_mut()
            .resource_mut::<crate::DiscoverUiPointer>()
            .cursor = Some(Vec2::new(300.0, 150.0));
        app.update();
        assert_eq!(
            *app.world().get::<Interaction>(btn).unwrap(),
            Interaction::None,
            "cursor outside logical bounds must not falsely hit at 2x scale"
        );
    }

    #[test]
    fn budget_full_status_keeps_open_in_default_app_enabled() {
        let mut app = rv_review(UVec2::new(1600, 1000), 4);
        app.world_mut()
            .resource_mut::<Panel>()
            .review
            .preview_digest = Some("dig-000".into());
        app.world_mut()
            .resource_mut::<crate::PreviewTextureBank>()
            .original_status
            .insert(
                "dig-000".into(),
                crate::OriginalLoadStatus::BudgetFull("Texture budget full".into()),
            );
        settle(&mut app);

        let open_btn = rv_one::<PreviewOpenAppButton>(&mut app);
        assert!(
            !app.world().get::<HudKey>(open_btn).unwrap().disabled,
            "BudgetFull must keep 'Open in default app' enabled"
        );

        app.world_mut()
            .resource_mut::<crate::PreviewTextureBank>()
            .original_status
            .insert(
                "dig-000".into(),
                crate::OriginalLoadStatus::Unavailable("No longer staged".into()),
            );
        settle(&mut app);
        assert!(
            app.world().get::<HudKey>(open_btn).unwrap().disabled,
            "Unavailable must still disable 'Open in default app'"
        );
    }

    #[test]
    fn review_scroll_window_loads_static_originals_directly_and_falls_back_for_videos_and_oversized(
    ) {
        let mut app = rv_review(UVec2::new(1600, 900), 6);
        set_discover_in_world(&mut app, true);
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            // Mark item 5 as a video so we verify static images request originals
            // while videos request max-resolution posters.
            panel.review.items[5].media_type = "video".into();
            panel.drain_actions();
        }
        settle(&mut app);

        let actions = app.world_mut().resource_mut::<Panel>().drain_actions();
        let mut requested_thumbs: Vec<(String, u32)> = Vec::new();
        let mut requested_originals: Vec<String> = Vec::new();
        for act in actions {
            match act {
                crate::DiscoveryUiAction::RequestThumbnails { requests } => {
                    requested_thumbs.extend(requests);
                }
                crate::DiscoveryUiAction::RequestOriginal { digest } => {
                    requested_originals.push(digest);
                }
                _ => {}
            }
        }
        assert!(
            requested_originals.contains(&"dig-000".to_owned()),
            "materialized static image tile must request its full original directly"
        );
        assert!(
            !requested_thumbs.iter().any(|(d, _)| d == "dig-000"),
            "static image tiles must not request host-downscaled Lanczos thumbnails"
        );
        assert!(
            requested_thumbs
                .iter()
                .any(|(d, side)| d == "dig-005" && *side == spatial_api::MAX_THUMBNAIL_SIDE),
            "video tiles must request max-resolution poster thumbnails"
        );
        assert!(
            !requested_originals.contains(&"dig-005".to_owned()),
            "video tiles must not request raw video bytes via RequestOriginal"
        );
        let pinned = app
            .world()
            .resource::<Panel>()
            .materialized_tile_digests
            .clone();
        assert!(pinned.contains("dig-000"));
        assert!(!pinned.contains("dig-005"));

        // If an oversized static original reports TooLarge, the tile falls back to a thumbnail.
        app.world_mut()
            .resource_mut::<crate::PreviewTextureBank>()
            .original_status
            .insert(
                "dig-001".into(),
                crate::OriginalLoadStatus::TooLarge("Too large".into()),
            );
        app.world_mut().resource_mut::<Panel>().drain_actions();
        settle(&mut app);
        let fallback_actions = app.world_mut().resource_mut::<Panel>().drain_actions();
        assert!(
            fallback_actions.iter().any(|act| matches!(
                act,
                crate::DiscoveryUiAction::RequestThumbnails { requests }
                    if requests.iter().any(|(d, side)| d == "dig-001" && *side == spatial_api::MAX_THUMBNAIL_SIDE)
            )),
            "TooLarge original must fall back to max-resolution thumbnail"
        );

        // Closing Discover releases materialized-tile original pins.
        app.world_mut().resource_mut::<PauseMenuState>().resume();
        settle(&mut app);
        assert!(
            app.world()
                .resource::<Panel>()
                .materialized_tile_digests
                .is_empty(),
            "closing Discover must release materialized-tile original pins"
        );
    }

    /// Bevy names components only with its `debug` feature.
    fn component_name(world: &World, id: bevy::ecs::component::ComponentId) -> String {
        macro_rules! name_of {
            ($($component:ty),* $(,)?) => {
                [$((world.component_id::<$component>(), stringify!($component))),*]
            };
        }
        name_of![
            Node,
            Text,
            ImageNode,
            BackgroundColor,
            BorderColor,
            TextColor,
            TextFont,
            HudKey,
            HoverTip,
            Interaction,
            ComputedNode,
            RelativeCursorPosition,
            UiGlobalTransform,
            UiTransform,
            ScrollPosition,
            TextLayoutInfo,
            Children,
            crate::hud_style::HudToggle,
            crate::hud_style::HudSegmented,
            crate::hud_style::StatusLamp,
            crate::hud_style::LampAnimation,
            crate::menu_style::MenuText,
            crate::menu_style::MenuSlider,
            crate::hover_tip::HoverTipAnchor,
            ReviewTileSlot,
        ]
        .into_iter()
        .find(|(known, _)| *known == Some(id))
        .map_or_else(|| format!("{id:?}"), |(_, name)| name.to_owned())
    }

    /// Every component of the open panel that one more idle frame marks
    /// changed, as `component: how many`. A changed `Node` or `Text` lays the
    /// panel out again, and a changed control rebuilds its material.
    fn idle_changes(app: &mut App) -> Vec<String> {
        // Motion that ends (the viewport's framing ease) is not idle work.
        app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(100),
        ));
        for _ in 0..100 {
            app.update();
        }
        let before = app.world_mut().increment_change_tick();
        app.update();
        let world = app.world_mut();
        let now = world.change_tick();
        let panel = world
            .query::<(Entity, &ViewerUiPanel)>()
            .iter(world)
            .find(|(_, panel)| matches!(panel, ViewerUiPanel::Discover))
            .map(|(entity, _)| entity)
            .expect("the Discover panel");
        let mut children = world.query::<&Children>();
        let mut counts = std::collections::BTreeMap::<String, usize>::new();
        let mut nodes = 0;
        let lamp = [
            world.component_id::<Node>(),
            world.component_id::<crate::hud_style::StatusLamp>(),
            world.component_id::<crate::hud_style::LampAnimation>(),
        ];
        for entity in std::iter::once(panel).chain(children.query(world).iter_descendants(panel)) {
            let entity = world.entity(entity);
            nodes += usize::from(entity.contains::<Node>());
            for &id in entity.archetype().components() {
                // A blinking lamp redraws its glow, which moves nothing.
                if entity.contains::<crate::hud_style::LampAnimation>() && !lamp.contains(&Some(id))
                {
                    continue;
                }
                if entity
                    .get_change_ticks_by_id(id)
                    .is_some_and(|ticks| ticks.is_changed(before, now))
                {
                    *counts.entry(component_name(world, id)).or_default() += 1;
                }
            }
        }
        assert!(nodes > 500, "only {nodes} nodes under the panel");
        counts
            .into_iter()
            .map(|(name, count)| format!("{name}: {count}"))
            .collect()
    }

    #[test]
    fn an_idle_open_discover_marks_nothing_changed() {
        let mut no_seed = rv_app(UVec2::new(1440, 900));
        no_seed.world_mut().resource_mut::<Panel>().offer = sample_offer(true);
        no_seed.world_mut().resource_mut::<Panel>().workspace = DiscoveryWorkspace::Target;
        let mut compact = rv_target(3);
        {
            let world = compact.world_mut();
            let mut windows = world.query_filtered::<&mut Window, With<PrimaryWindow>>();
            let mut window = windows.single_mut(world).unwrap();
            window.resolution.set(960.0, 540.0);
        }
        let mut pools = rv_app(UVec2::new(1440, 900));
        {
            let mut panel = pools.world_mut().resource_mut::<Panel>();
            panel.offer = sample_offer(true);
            panel.workspace = DiscoveryWorkspace::Pools;
            panel.pools.pools = vec![
                sample_pool("one", false, true, true),
                sample_pool("two", true, false, false),
            ];
        }
        let mut preview = rv_review(UVec2::new(1440, 900), 12);
        preview
            .world_mut()
            .resource_mut::<Panel>()
            .review
            .preview_digest = Some("dig-002".into());
        let mut selected = rv_review(UVec2::new(1440, 900), 12);
        selected
            .world_mut()
            .resource_mut::<Panel>()
            .review
            .selected
            .insert("dig-001".into());
        let states = [
            ("target without a seed", no_seed),
            ("target", rv_target(3)),
            ("target, compact", compact),
            ("pools", pools),
            ("empty review", rv_review(UVec2::new(1440, 900), 0)),
            ("review", selected),
            ("preview", preview),
        ];
        let busy: Vec<_> = states
            .into_iter()
            .map(|(name, mut app)| (name, idle_changes(&mut app)))
            .filter(|(_, changes)| !changes.is_empty())
            .collect();
        assert!(busy.is_empty(), "an idle frame rewrote {busy:#?}");
    }

    fn discover_in(mode_3d: bool) -> App {
        let mut app = rv_app(UVec2::new(1440, 900));
        app.world_mut().resource_mut::<PauseMenuState>().resume();
        app.world_mut()
            .resource_mut::<crate::DiscoverInWorld>()
            .enabled = mode_3d;
        app.world_mut().resource_mut::<Panel>().offer = sample_offer(true);
        app.update();
        app
    }

    #[test]
    fn discover_opens_on_the_tab_asked_for_in_2d_and_3d() {
        for mode_3d in [false, true] {
            for (ask, expected) in [
                (
                    (|panel| panel.open_plain()) as fn(&mut Panel),
                    DiscoveryWorkspace::Pools,
                ),
                (
                    |panel| {
                        panel.review.items = sample_review_items(3, false);
                        panel.open_target("seed.png".into());
                    },
                    DiscoveryWorkspace::Target,
                ),
                (
                    |panel| {
                        panel.pending = 3;
                        panel.open_plain();
                    },
                    DiscoveryWorkspace::Review,
                ),
            ] {
                let mut app = discover_in(mode_3d);
                ask(&mut app.world_mut().resource_mut::<Panel>());
                app.world_mut()
                    .resource_mut::<PauseMenuState>()
                    .open_discovery();
                settle(&mut app);
                let panel = app.world().resource::<Panel>();
                assert_eq!(panel.workspace, expected, "3D: {mode_3d}");
                assert_eq!(
                    panel
                        .actions
                        .iter()
                        .any(|action| matches!(action, DiscoveryUiAction::FetchReviewPage { .. })),
                    expected != DiscoveryWorkspace::Pools,
                    "a Review list from before must take in what arrived while \
                     Discover was closed, also when its tab is opened later"
                );
            }
        }
    }

    #[test]
    fn asking_for_an_open_discover_keeps_its_tab_and_preview() {
        let mut app = rv_review(UVec2::new(1440, 900), 12);
        let mut panel = app.world_mut().resource_mut::<Panel>();
        panel.review.preview_digest = Some("dig-002".into());
        panel.open_plain();
        assert_eq!(panel.review.preview_digest.as_deref(), Some("dig-002"));
        panel.workspace = DiscoveryWorkspace::Target;
        panel.open_plain();
        assert_eq!(panel.workspace, DiscoveryWorkspace::Target);
    }

    #[test]
    fn asking_for_discover_collapses_the_right_drawers_once() {
        use crate::plugin_surfaces::{
            PluginPanelAnchor, PluginUiNode, PluginUiPanelSpec, PluginUiSurfaces, PluginUiWidget,
        };

        let mut app = discover_in(true);
        app.insert_resource(crate::NavigationSettings::new(10.0, 10.0))
            .init_resource::<crate::DebugSettings>()
            .init_resource::<crate::PerformanceMetrics>()
            .init_resource::<PluginUiSurfaces>();
        app.world_mut()
            .resource_mut::<PluginUiSurfaces>()
            .upsert_panel(PluginUiPanelSpec {
                module_key: "drawer".into(),
                plugin_alias: "test".into(),
                title: "Drawer".into(),
                anchor: PluginPanelAnchor::RightColumn,
                visible: true,
                collapsible: true,
                expanded: true,
                max_size: Vec2::new(200.0, 100.0),
                root: PluginUiNode::new(
                    "root",
                    PluginUiWidget::Column {
                        layout: Default::default(),
                        children: Vec::new(),
                    },
                ),
            });
        let expand = |app: &mut App| {
            let world = app.world_mut();
            world
                .resource_mut::<crate::NavigationSettings>()
                .speed_pill_expanded = true;
            world
                .resource_mut::<crate::DebugSettings>()
                .debug_pill_expanded = true;
            world
                .resource_mut::<crate::PerformanceMetrics>()
                .metrics_pill_expanded = true;
            world
                .resource_mut::<PluginUiSurfaces>()
                .set_user_collapsed("drawer", false);
        };
        let expanded = |app: &App| {
            let world = app.world();
            [
                world
                    .resource::<crate::NavigationSettings>()
                    .speed_pill_expanded,
                world.resource::<crate::DebugSettings>().debug_pill_expanded,
                world
                    .resource::<crate::PerformanceMetrics>()
                    .metrics_pill_expanded,
                !world
                    .resource::<PluginUiSurfaces>()
                    .expanded_right_column()
                    .is_empty(),
            ]
        };
        expand(&mut app);
        settle(&mut app);
        assert_eq!(expanded(&app), [true; 4], "closed Discover leaves drawers");
        for _ in 0..2 {
            app.world_mut()
                .resource_mut::<PauseMenuState>()
                .open_discovery();
            settle(&mut app);
            assert_eq!(expanded(&app), [false; 4]);
            // Opened again by hand, they stay open while Discover is.
            expand(&mut app);
            settle(&mut app);
            assert_eq!(expanded(&app), [true; 4]);
        }

        let written = |app: &App| {
            let world = app.world();
            [
                world.get_resource_change_ticks::<crate::NavigationSettings>(),
                world.get_resource_change_ticks::<crate::DebugSettings>(),
                world.get_resource_change_ticks::<crate::PerformanceMetrics>(),
                world.get_resource_change_ticks::<PluginUiSurfaces>(),
            ]
            .map(|ticks| ticks.unwrap().changed)
        };
        let mut request = || {
            app.world_mut()
                .resource_mut::<PauseMenuState>()
                .open_discovery();
            settle(&mut app);
            written(&app)
        };
        let collapsed = request();
        assert_eq!(request(), collapsed, "nothing is open, nothing is written");
    }

    #[test]
    fn discover_has_a_close_key_large_enough_to_see_and_press() {
        for size in [UVec2::new(1600, 900), UVec2::new(960, 540)] {
            let mut app = rv_review(size, 3);
            settle(&mut app);
            let world = app.world_mut();
            let discover = world
                .query::<(Entity, &ViewerUiPanel)>()
                .iter(world)
                .find(|(_, panel)| matches!(panel, ViewerUiPanel::Discover))
                .map(|(entity, _)| entity)
                .expect("Discover panel");
            let parents = world.query::<&ChildOf>();
            let buttons = world.query::<(Entity, &crate::ViewerUiButton)>();
            let world = app.world();
            let parents = parents.query_manual(world);
            let close = buttons
                .iter_manual(world)
                .filter(|(_, button)| matches!(button, crate::ViewerUiButton::PauseResume))
                .map(|(entity, _)| entity)
                .find(|key| parents.iter_ancestors(*key).any(|it| it == discover))
                .expect("close key");
            let logical = |entity| {
                let node = world.get::<ComputedNode>(entity).unwrap();
                node.size() * node.inverse_scale_factor()
            };
            let key = logical(close);
            assert!(key.x >= 32.0 && key.y >= 24.0, "{size}: key is {key}");
            let icon = world.get::<Children>(close).unwrap()[0];
            let mark = logical(icon);
            assert!(mark.min_element() >= 14.0, "{size}: mark is {mark}");

            let looks = |app: &App| {
                let color = app.world().get::<ImageNode>(icon).unwrap().color;
                (color, *app.world().get::<Outline>(close).unwrap())
            };
            let idle = looks(&app);
            app.world_mut().entity_mut(close).insert(HudInteraction {
                hovered: true,
                pressed: false,
            });
            app.update();
            let lit = looks(&app);
            assert!(lit.0 != idle.0 && lit.1 != idle.1, "{size}: hover shows");
        }
    }

    #[test]
    fn the_save_key_is_accented_only_while_it_can_save() {
        let mut app = rv_review(UVec2::new(1600, 900), 3);
        for selected in [false, true, false] {
            {
                let review = &mut app.world_mut().resource_mut::<Panel>().review;
                review.selected.clear();
                if selected {
                    review.selected.insert("dig-001".into());
                }
            }
            settle(&mut app);
            let save =
                rv_one::<crate::discovery_panel::review::ReviewFooterPrimaryButton>(&mut app);
            let key = app.world().get::<HudKey>(save).unwrap();
            assert_eq!((key.selected, key.disabled), (selected, !selected));
        }
    }
}
