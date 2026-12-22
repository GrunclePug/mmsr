//! The frame HUD elements anchor to, shared by the Bevy UI panels and the
//! elements drawn outside it (the axis gizmo), so every corner element sits in
//! the same corner on any window shape.

use std::marker::PhantomData;

use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::prelude::*;
use bevy::ui::{RelativeCursorPosition, UiGlobalTransform};
use bevy::window::PrimaryWindow;

use crate::choice_control::logical_rect;
use crate::hud_style::Chassis;
use crate::menu_style::MenuScrim;
use crate::{PauseMenuState, UiInputCapture, ViewerUiPanel};

pub(crate) const WHEEL_LINE_PIXELS: f32 = 28.0;

/// The top-right pill column, kept above the axis gizmo.
#[derive(Component)]
pub struct HudRightColumn;

/// The parts of the scroll bar beside the scrolling panel marked `P`, whose
/// height limit it takes.
#[derive(Component, Clone, Copy)]
pub(crate) enum PanelScrollBar<P: Component> {
    Track(PhantomData<P>),
    Thumb(PhantomData<P>),
}

/// A top HUD pill that can be partially covered by the centered pause menu.
#[derive(Component)]
pub(crate) struct PauseOccludedPill;

/// Spawns the bar for the panel marked `P`, `top` below its parent's edge and
/// centered in the `gutter` at its right.
pub(crate) fn spawn_panel_scroll_bar<P: Component>(
    parent: &mut ChildSpawnerCommands,
    top: f32,
    gutter: f32,
) {
    const WIDTH: f32 = 4.0;
    parent
        .spawn((
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                top: Val::Px(top),
                right: Val::Px((gutter - WIDTH) * 0.5),
                width: Val::Px(WIDTH),
                ..default()
            },
            Chassis::well().with_radius(WIDTH * 0.5),
            PanelScrollBar::<P>::Track(PhantomData),
        ))
        .with_child((
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                ..default()
            },
            Chassis::raised().with_radius(WIDTH * 0.5),
            PanelScrollBar::<P>::Thumb(PhantomData),
        ));
}

/// Fit a passive indicator in the gutter using the last measured content and
/// the scroll offset requested for the layout about to run.
pub(crate) fn sync_panel_scroll_bar<P: Component>(
    column: Query<(&Node, &ComputedNode, &ScrollPosition), With<P>>,
    mut bars: Query<(&PanelScrollBar<P>, &mut Node), Without<P>>,
) {
    let Ok((column, computed, scroll)) = column.single() else {
        return;
    };
    let scale = computed.inverse_scale_factor();
    let view = computed.size().y * scale;
    let full = computed.content_size().y * scale;
    let overflow = full - view;
    let shown = view > 0.0 && overflow > 0.5;
    for (part, mut node) in &mut bars {
        match part {
            PanelScrollBar::Track(_) => {
                let display = crate::display_if(shown);
                if node.display != display || node.height != column.max_height {
                    node.display = display;
                    node.height = column.max_height;
                }
            }
            PanelScrollBar::Thumb(_) if shown => {
                let top = Val::Percent(100.0 * scroll.y.clamp(0.0, overflow) / full);
                let height = Val::Percent(100.0 * view / full);
                if node.top != top || node.height != height {
                    node.top = top;
                    node.height = height;
                }
            }
            PanelScrollBar::Thumb(_) => {}
        }
    }
}

/// Keep the whole pill out of sight when the menu would cut through it. Keep
/// its layout slot so pausing never moves the other pills or plugin panels.
pub(crate) fn hide_pause_occluded_pills(
    panels: Query<(&ViewerUiPanel, &Node, &Children), With<MenuScrim>>,
    chassis: Query<(&ComputedNode, &UiGlobalTransform), With<Chassis>>,
    column: Query<(Entity, &ComputedNode, &UiGlobalTransform), With<HudRightColumn>>,
    mut pills: Query<
        (&ChildOf, &ComputedNode, &UiGlobalTransform, &mut Visibility),
        With<PauseOccludedPill>,
    >,
) {
    let menu = panels
        .iter()
        .find(|(kind, node, _)| {
            matches!(kind, ViewerUiPanel::PauseOverlay) && node.display != Display::None
        })
        .and_then(|(_, _, children)| {
            children.iter().find_map(|child| {
                let (node, transform) = chassis.get(child).ok()?;
                (!node.is_empty()).then(|| logical_rect(node, transform))
            })
        });
    let column = column
        .single()
        .ok()
        .map(|(entity, node, transform)| (entity, logical_rect(node, transform)));

    for (parent, node, transform, mut visibility) in &mut pills {
        let hidden = menu.is_some_and(|menu| {
            let mut bounds = logical_rect(node, transform);
            if let Some((_, viewport)) = column.filter(|(column, _)| parent.parent() == *column) {
                bounds = bounds.intersect(viewport);
            }
            !bounds.intersect(menu).is_empty()
        });
        visibility.set_if_neq(if hidden {
            Visibility::Hidden
        } else {
            Visibility::Inherited
        });
    }
}

/// The widest the HUD frame gets, as width over height. On a wider window the
/// frame is centered with the extra width left empty; on a narrower one it
/// fills the window.
pub const HUD_MAX_ASPECT: f32 = 16.0 / 9.0;

/// The HUD frame inside a window, in window pixels with the origin top-left:
/// the full window height, and the window width capped at [`HUD_MAX_ASPECT`],
/// centered horizontally.
///
/// This is the rect the `HudPanels` UI node resolves to (full height, width
/// `Vh`-sized and capped at `100%`), so code positioning things by hand
/// matches the UI pills on landscape and portrait windows alike.
pub fn hud_safe_frame(window_size: Vec2) -> Rect {
    let width = window_size.x.min(window_size.y * HUD_MAX_ASPECT);
    let left = (window_size.x - width) * 0.5;
    Rect::new(left, 0.0, left + width, window_size.y)
}

/// The inset every corner element keeps from the frame edge.
pub const HUD_INSET: f32 = 18.0;
/// The largest the axis gizmo canvas gets, in window pixels.
pub const HUD_GIZMO_MAX: f32 = 240.0;
const HUD_GIZMO_MIN: f32 = 164.0;
const HUD_GIZMO_FRACTION: f32 = 0.21;
const HUD_DOCK_WIDTH: f32 = 350.0;
pub(crate) const HUD_DOCK_HEIGHT: f32 = 86.0;
pub(crate) const HUD_GAP: f32 = 8.0;

/// The square the axis gizmo render target occupies at the bottom-right corner
/// of [`hud_safe_frame`], sized to the frame height. The gizmo's perspective
/// frustum reserves transparent hover-label headroom around its edges (~10.5%
/// of the square on each side), so anchoring the canvas flush with the frame
/// edge aligns the visible gizmo to [`HUD_INSET`] alongside the dock. Returns
/// `None` when the window is too small to fit it.
pub fn hud_gizmo_rect(window_size: Vec2) -> Option<Rect> {
    if window_size.x <= f32::EPSILON || window_size.y <= f32::EPSILON {
        return None;
    }
    let frame = hud_safe_frame(window_size);
    let size = (frame.height() * HUD_GIZMO_FRACTION)
        .round()
        .clamp(HUD_GIZMO_MIN, HUD_GIZMO_MAX);
    if frame.width() <= size + HUD_INSET * 2.0 || frame.height() <= size + HUD_INSET * 2.0 {
        return None;
    }
    let max = frame.max;
    Some(Rect::from_corners(max - Vec2::splat(size), max))
}

/// The tallest the top-right column may grow, from its top inset to just
/// above the gizmo, so an expanded pill never covers it.
pub fn hud_right_column_max_height(window_size: Vec2) -> f32 {
    let bottom = hud_gizmo_rect(window_size)
        .map_or(window_size.y - HUD_INSET, |gizmo| gizmo.min.y - HUD_GAP);
    (bottom - HUD_INSET).max(0.0)
}

pub fn hud_dock_rect(window_size: Vec2) -> Rect {
    let frame = hud_safe_frame(window_size);
    let inset = Vec2::splat(HUD_INSET).min(frame.size() * 0.5);
    let left = frame.min.x + inset.x;
    let bottom = frame.max.y - inset.y;
    let right =
        hud_gizmo_rect(window_size).map_or(frame.max.x - inset.x, |gizmo| gizmo.min.x - HUD_GAP);
    let width = (right - left).clamp(0.0, HUD_DOCK_WIDTH);
    let height = (bottom - inset.y).clamp(0.0, HUD_DOCK_HEIGHT);
    Rect::new(left, bottom - height, left + width, bottom)
}

/// Check both the current menu state and the snapshot taken before menu
/// buttons ran, so world and HUD systems ignore input on opening and closing
/// frames (including when 2D Discover opens without pausing).
pub fn pause_menu_captures_input(
    menu: Option<&PauseMenuState>,
    capture: Option<&UiInputCapture>,
) -> bool {
    menu.is_some_and(|menu| menu.paused) || capture.is_some_and(|capture| capture.menu_open)
}

/// Caps the top-right column's height above the gizmo for the current
/// window, and scrolls it with the wheel while the pointer is over it, so an
/// expanded pill neither covers the gizmo nor gets cut off.
///
/// Wheel scrolling is suppressed whenever the pointer hovers or presses an
/// interactive [`crate::plugin_surfaces::PluginPixelCanvas`] so zooming a
/// docked plugin canvas never simultaneously scrolls the column.
pub fn fit_hud_right_column(
    windows: Query<&Window, With<PrimaryWindow>>,
    mut wheel: MessageReader<MouseWheel>,
    menu: Option<Res<PauseMenuState>>,
    capture: Option<Res<UiInputCapture>>,
    canvases: Query<(&Interaction, &crate::plugin_surfaces::PluginPixelCanvas)>,
    mut columns: Query<
        (
            &mut Node,
            &ComputedNode,
            &mut ScrollPosition,
            &RelativeCursorPosition,
        ),
        With<HudRightColumn>,
    >,
) {
    let pixels: f32 = wheel
        .read()
        .map(|event| match event.unit {
            MouseScrollUnit::Line => event.y * WHEEL_LINE_PIXELS,
            MouseScrollUnit::Pixel => event.y,
        })
        .sum();
    let (Ok(window), Ok((mut node, computed, mut scroll, cursor))) =
        (windows.single(), columns.single_mut())
    else {
        return;
    };
    let max_height = Val::Px(hud_right_column_max_height(window.resolution.size()));
    if node.max_height != max_height {
        node.max_height = max_height;
    }
    let scale = computed.inverse_scale_factor();
    let max_scroll = ((computed.content_size.y - computed.size().y) * scale).max(0.0);
    let over_interactive_canvas = canvases
        .iter()
        .any(|(interaction, canvas)| canvas.interactive && *interaction != Interaction::None);
    let paused = pause_menu_captures_input(menu.as_deref(), capture.as_deref());
    let delta = if !paused && cursor.cursor_over() && !over_interactive_canvas {
        pixels
    } else {
        0.0
    };
    let y = (scroll.y - delta).clamp(0.0, max_scroll);
    if scroll.y != y {
        scroll.y = y;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_frame_fills_windows_up_to_sixteen_nine_and_centers_wider_ones() {
        for size in [
            Vec2::new(1600.0, 900.0),
            Vec2::new(1440.0, 900.0),
            Vec2::new(1000.0, 1000.0),
            Vec2::new(700.0, 1000.0),
        ] {
            assert_eq!(hud_safe_frame(size), Rect::new(0.0, 0.0, size.x, size.y));
        }
        assert_eq!(
            hud_safe_frame(Vec2::new(2560.0, 1080.0)),
            Rect::new(320.0, 0.0, 2240.0, 1080.0)
        );
    }

    fn column_app(cursor_over: bool) -> (App, Entity) {
        let mut app = App::new();
        app.add_message::<MouseWheel>();
        app.add_systems(Update, fit_hud_right_column);
        app.world_mut().spawn((
            Window {
                resolution: (960u32, 540u32).into(),
                ..default()
            },
            PrimaryWindow,
        ));
        // An expanded column 600px tall shown in 350px.
        let column = app
            .world_mut()
            .spawn((
                Node::default(),
                ComputedNode {
                    size: Vec2::new(300.0, 350.0),
                    content_size: Vec2::new(300.0, 600.0),
                    ..default()
                },
                ScrollPosition::default(),
                RelativeCursorPosition {
                    cursor_over,
                    normalized: None,
                },
                HudRightColumn,
            ))
            .id();
        (app, column)
    }

    fn wheel_down(app: &mut App, lines: f32) {
        app.world_mut().write_message(MouseWheel {
            unit: MouseScrollUnit::Line,
            x: 0.0,
            y: -lines,
            window: Entity::PLACEHOLDER,
        });
    }

    #[test]
    fn scroll_indicator_tracks_content_growth_scrolling_and_collapse() {
        let (mut app, column) = column_app(true);
        app.add_systems(PostUpdate, sync_panel_scroll_bar::<HudRightColumn>);
        app.world_mut()
            .commands()
            .spawn(Node::default())
            .with_children(|bounds| {
                spawn_panel_scroll_bar::<HudRightColumn>(bounds, HUD_INSET, HUD_INSET);
            });
        app.world_mut().flush();
        let mut bar = app
            .world_mut()
            .query::<(&PanelScrollBar<HudRightColumn>, &Node)>();
        let mut geometry = |app: &App| {
            let mut parts = bar.iter(app.world());
            let track = parts
                .find_map(|(part, node)| matches!(part, PanelScrollBar::Track(_)).then_some(node))
                .unwrap();
            let thumb = bar
                .iter(app.world())
                .find_map(|(part, node)| matches!(part, PanelScrollBar::Thumb(_)).then_some(node))
                .unwrap();
            (track.display, track.height, thumb.top, thumb.height)
        };
        let set_height = |app: &mut App, height| {
            app.world_mut()
                .get_mut::<ComputedNode>(column)
                .unwrap()
                .content_size
                .y = height;
            app.update();
        };

        set_height(&mut app, 350.0);
        assert_eq!(geometry(&app).0, Display::None);
        set_height(&mut app, 700.0);
        assert_eq!(
            geometry(&app),
            (
                Display::Flex,
                Val::Px(350.0),
                Val::Percent(0.0),
                Val::Percent(50.0)
            )
        );
        wheel_down(&mut app, 100.0);
        app.update();
        assert_eq!(geometry(&app).2, Val::Percent(50.0));
        set_height(&mut app, 350.0);
        assert_eq!(geometry(&app).0, Display::None);
        assert_eq!(app.world().get::<ScrollPosition>(column).unwrap().y, 0.0);
    }

    /// An expanded pill at the smallest window scrolls inside a column that
    /// ends above the gizmo, instead of covering it.
    #[test]
    fn the_column_is_capped_above_the_gizmo_and_scrolls_when_hovered() {
        let (mut app, column) = column_app(true);
        wheel_down(&mut app, 100.0);
        app.update();
        let world = app.world();
        assert_eq!(
            world.get::<Node>(column).unwrap().max_height,
            Val::Px(350.0)
        );
        // Scrolled to the end and no further: 600 - 350.
        assert_eq!(world.get::<ScrollPosition>(column).unwrap().y, 250.0);
    }

    #[test]
    fn the_wheel_elsewhere_leaves_the_column_alone() {
        let (mut app, column) = column_app(false);
        wheel_down(&mut app, 3.0);
        app.update();
        assert_eq!(app.world().get::<ScrollPosition>(column).unwrap().y, 0.0);
    }

    #[test]
    fn pause_owns_the_wheel_through_the_frame_the_menu_closes() {
        let (mut app, column) = column_app(true);
        let offset = |app: &App| app.world().get::<ScrollPosition>(column).unwrap().y;
        app.init_resource::<PauseMenuState>()
            .init_resource::<UiInputCapture>();
        app.world_mut().resource_mut::<PauseMenuState>().paused = true;
        wheel_down(&mut app, 3.0);
        app.update();
        assert_eq!(offset(&app), 0.0);
        assert_eq!(
            app.world().get::<Node>(column).unwrap().max_height,
            Val::Px(350.0)
        );

        app.world_mut().resource_mut::<PauseMenuState>().resume();
        app.world_mut().resource_mut::<UiInputCapture>().menu_open = true;
        wheel_down(&mut app, 3.0);
        app.update();
        assert_eq!(offset(&app), 0.0);

        app.world_mut().resource_mut::<UiInputCapture>().menu_open = false;
        app.update();
        assert_eq!(offset(&app), 0.0);

        wheel_down(&mut app, 1.0);
        app.update();
        assert_eq!(offset(&app), WHEEL_LINE_PIXELS);

        app.world_mut().resource_mut::<PauseMenuState>().paused = true;
        app.update();
        assert_eq!(offset(&app), WHEEL_LINE_PIXELS);
    }

    #[test]
    fn the_right_column_stops_above_the_gizmo() {
        // 960x540: gizmo canvas is 164px from y=376 to 540.
        let window = Vec2::new(960.0, 540.0);
        let gizmo = hud_gizmo_rect(window).unwrap();
        assert_eq!(gizmo, Rect::new(796.0, 376.0, 960.0, 540.0));
        assert_eq!(hud_right_column_max_height(window), 376.0 - 8.0 - 18.0);
    }

    #[test]
    fn the_dock_fits_the_frame_and_clears_the_gizmo() {
        for (width, height) in [
            (960, 540),
            (1440, 900),
            (1000, 1000),
            (960, 1440),
            (2560, 1080),
        ] {
            let window = Vec2::new(width as f32, height as f32);
            let dock = hud_dock_rect(window);
            let frame = hud_safe_frame(window);
            let gizmo = hud_gizmo_rect(window).unwrap();
            assert!(dock.min.cmpge(frame.min).all() && dock.max.cmple(frame.max).all());
            assert_eq!(dock.max.y, window.y - HUD_INSET);
            assert_eq!(dock.size(), Vec2::new(HUD_DOCK_WIDTH, HUD_DOCK_HEIGHT));
            assert!(dock.max.x + HUD_GAP <= gizmo.min.x);
        }
    }

    #[test]
    fn wheel_over_interactive_plugin_canvas_skips_right_column_scroll() {
        let (mut app, column) = column_app(true);
        let canvas = app
            .world_mut()
            .spawn((
                Interaction::Hovered,
                crate::plugin_surfaces::PluginPixelCanvas {
                    module_key: "spatial-minimap::minimap".to_owned(),
                    node_id: "10".to_owned(),
                    surface_id: 1,
                    interactive: true,
                },
            ))
            .id();

        wheel_down(&mut app, 4.0);
        app.update();
        assert_eq!(
            app.world().get::<ScrollPosition>(column).unwrap().y,
            0.0,
            "hovered interactive plugin canvas must suppress right-column scroll"
        );
        assert_eq!(
            app.world().get::<Node>(column).unwrap().max_height,
            Val::Px(350.0),
            "right-column max_height still updates when scroll is suppressed"
        );

        // Pressed interactive canvas also suppresses scroll.
        *app.world_mut().get_mut::<Interaction>(canvas).unwrap() = Interaction::Pressed;
        wheel_down(&mut app, 4.0);
        app.update();
        assert_eq!(app.world().get::<ScrollPosition>(column).unwrap().y, 0.0);

        // Non-interactive hovered canvas does NOT block column scrolling.
        *app.world_mut().get_mut::<Interaction>(canvas).unwrap() = Interaction::Hovered;
        app.world_mut()
            .get_mut::<crate::plugin_surfaces::PluginPixelCanvas>(canvas)
            .unwrap()
            .interactive = false;
        wheel_down(&mut app, 2.0);
        app.update();
        assert!(
            app.world().get::<ScrollPosition>(column).unwrap().y > 0.0,
            "non-interactive plugin canvas should still allow scrolling the column"
        );
    }
}
