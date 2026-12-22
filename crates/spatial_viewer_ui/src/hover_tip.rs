//! Reusable hover and keyboard-focus tooltip chip styled identically to
//! [`choice_control`](crate::choice_control)'s popup tooltip: an opaque, edged
//! `Chassis::tip()`, clamped inside the HUD frame, with dwell delay and
//! wrapped max width.

use bevy::prelude::*;
use bevy::window::PrimaryWindow;

use crate::choice_control::{
    combo_bounds, logical_rect, tip_limits, MenuCombobox, TIP_DWELL_SECS, TIP_GAP, TIP_MAX_WIDTH,
};
use crate::hud_style::{floating_drop_shadow, Chassis, TextRole};
use crate::menu_style::{FocusRing, MenuInk, MenuText};
use crate::{display_if, MENU_COMBOBOX_Z_INDEX};

/// Attaches a hover and keyboard-focus tooltip to any UI node.
///
/// Empty text suppresses the tooltip so pooled nodes can keep the component
/// and update its string in place.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq)]
pub struct HoverTip(pub String);

/// Optional window-space anchor rectangle overriding the [`HoverTip`] owner's
/// own layout box (used by canvas/viewport containers that display tooltips for
/// projected items inside them).
#[derive(Component, Clone, Copy, Debug, Default, PartialEq)]
pub struct HoverTipAnchor(pub Option<Rect>);

/// A HUD panel that tips on its buttons open clear of, and that tips on the
/// buttons of other such panels do not cover.
#[derive(Component, Clone, Copy, Debug, Default)]
#[doc(hidden)]
pub struct TipSurface;

impl HoverTip {
    pub fn new(text: impl Into<String>) -> Self {
        Self(text.into())
    }
}

/// Marker for the single floating tooltip chip spawned at the window root.
#[derive(Component, Clone, Copy, Debug, Default)]
#[doc(hidden)]
pub struct HoverTipRoot;

/// Marker for the tooltip chip's body text node.
#[derive(Component, Clone, Copy, Debug, Default)]
#[doc(hidden)]
pub struct HoverTipText;

#[derive(Clone, Debug, PartialEq, Eq)]
struct HoverTipKey {
    entity: Entity,
    text: String,
    keyboard: bool,
}

#[derive(Default)]
#[doc(hidden)]
pub struct HoverTipDwell {
    key: Option<HoverTipKey>,
    elapsed: f32,
    /// Width cap the key's text needed beyond the standard one to fit.
    widened: Option<f32>,
}

/// Horizontal and vertical chip padding.
const TIP_PAD: Vec2 = Vec2::new(10.0, 7.0);

/// The wider cap to try when text laid out at `width` ran `text_h` tall but
/// only `room_h` fits: grows at least a pixel, never past `bounds_w`.
pub fn widened_tip_width(width: f32, text_h: f32, room_h: f32, bounds_w: f32) -> f32 {
    (width * text_h / room_h.max(1.0) * 1.1).clamp(width + 1.0, bounds_w.max(width))
}

/// Spawns the shared [`HoverTip`] floating chip at the window root.
pub fn spawn_hover_tip(parent: &mut ChildSpawnerCommands) {
    spawn_hover_tip_with(parent, HoverTipRoot, HoverTipText);
}

/// Spawns a floating tooltip chip sharing [`HoverTip`]'s exact styling and
/// layout properties under custom root/text markers (for example, when a
/// window-space world affordance needs its own chip while the primary
/// [`HoverTipRoot`] is routed into an offscreen UI tree).
pub fn spawn_hover_tip_with<R: Bundle, T: Bundle>(
    parent: &mut ChildSpawnerCommands,
    root_marker: R,
    text_marker: T,
) {
    parent
        .spawn((
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                max_width: Val::Px(TIP_MAX_WIDTH),
                padding: UiRect::axes(Val::Px(TIP_PAD.x), Val::Px(TIP_PAD.y)),
                flex_direction: FlexDirection::Column,
                overflow: Overflow::clip(),
                ..default()
            },
            // Revealed once laid out so it never flashes at its prior position.
            Visibility::Hidden,
            // Opaque like the popups: Bevy UI cannot blur what is behind it.
            Chassis::tip(),
            floating_drop_shadow(),
            GlobalZIndex(MENU_COMBOBOX_Z_INDEX + 1),
            root_marker,
        ))
        .with_child((
            Text::default(),
            // Long addresses have no spaces to wrap at.
            TextLayout::new_with_linebreak(LineBreak::WordOrCharacter),
            MenuText::new(TextRole::Body, MenuInk::PRIMARY),
            text_marker,
        ));
}

/// Active tooltip target for [`present_hover_tip`].
#[derive(Clone, Debug, PartialEq)]
pub struct HoverTipTarget {
    pub entity: Entity,
    pub text: String,
    pub keyboard: bool,
    pub anchor: Rect,
}

/// Drives dwell timing, text updates, overflow widening, placement, and
/// visibility for a tooltip chip spawned via [`spawn_hover_tip`] or
/// [`spawn_hover_tip_with`].
pub fn present_hover_tip<'a>(
    active: Option<HoverTipTarget>,
    bounds: Option<Rect>,
    dt: f32,
    dwell: &mut HoverTipDwell,
    chips: impl Iterator<Item = (Mut<'a, Node>, Mut<'a, Visibility>, &'a ComputedNode)>,
    texts: impl Iterator<Item = Mut<'a, Text>>,
    layouts: impl Iterator<Item = &'a bevy::text::TextLayoutInfo>,
) {
    let Some(target) = active else {
        dwell.key = None;
        dwell.elapsed = 0.0;
        for (mut node, mut visibility, _) in chips {
            if node.display != Display::None {
                node.display = Display::None;
            }
            if *visibility != Visibility::Hidden {
                *visibility = Visibility::Hidden;
            }
        }
        return;
    };

    let key = HoverTipKey {
        entity: target.entity,
        text: target.text,
        keyboard: target.keyboard,
    };
    let anchor = target.anchor;

    if dwell.key.as_ref() != Some(&key) {
        dwell.key = Some(key.clone());
        dwell.elapsed = 0.0;
        dwell.widened = None;
    } else {
        dwell.elapsed += dt;
    }

    let shown = dwell.elapsed >= TIP_DWELL_SECS;
    let mut retexted = false;
    if shown {
        for mut text in texts {
            if text.0 != key.text {
                text.0.clone_from(&key.text);
                retexted = true;
            }
        }
    }

    let text_h = layouts
        .map(|l| l.size.y / l.scale_factor.max(f32::EPSILON))
        .fold(0.0_f32, f32::max);

    for (mut node, mut visibility, computed) in chips {
        let laid_out = node.display == Display::Flex && !retexted && computed.size().y > 0.0;
        let next_display = display_if(shown);
        if node.display != next_display {
            node.display = next_display;
        }
        // Text that overran the height cap at this width: widen and lay it
        // out again before showing it.
        let overflow = match (shown && laid_out, bounds) {
            (true, Some(bounds)) => {
                let (standard_w, max_h) = tip_limits(bounds);
                let width = dwell.widened.unwrap_or(standard_w);
                let room_h = max_h - 2.0 * TIP_PAD.y;
                let grow = text_h > room_h + 0.5 && width < bounds.width() - 0.5;
                if grow {
                    dwell.widened = Some(widened_tip_width(width, text_h, room_h, bounds.width()));
                }
                grow
            }
            _ => false,
        };
        let placed = match (shown && laid_out && !overflow, bounds) {
            (true, Some(bounds)) => {
                let size = computed.size() * computed.inverse_scale_factor();
                let rect = hover_tip_rect(anchor, size, bounds);
                if node.left != Val::Px(rect.min.x) {
                    node.left = Val::Px(rect.min.x);
                }
                if node.top != Val::Px(rect.min.y) {
                    node.top = Val::Px(rect.min.y);
                }
                true
            }
            _ => false,
        };
        if let Some(bounds) = bounds {
            let (standard_w, max_h) = tip_limits(bounds);
            let max_w = dwell.widened.unwrap_or(standard_w).min(bounds.width());
            if node.max_width != Val::Px(max_w) {
                node.max_width = Val::Px(max_w);
            }
            if node.max_height != Val::Px(max_h) {
                node.max_height = Val::Px(max_h);
            }
        }
        let next_vis = if placed {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if *visibility != next_vis {
            *visibility = next_vis;
        }
    }
}

/// Places a tooltip of `tip` size for an `anchor` rect inside `bounds`: below
/// the anchor when room exists, flipped above otherwise, and clamped within
/// `bounds`.
pub fn hover_tip_rect(anchor: Rect, tip: Vec2, bounds: Rect) -> Rect {
    let tip = tip.min(bounds.size().max(Vec2::ZERO));
    let x = anchor.min.x.min(bounds.max.x - tip.x).max(bounds.min.x);
    let below = anchor.max.y + TIP_GAP;
    let above = anchor.min.y - TIP_GAP - tip.y;
    let y = if below + tip.y <= bounds.max.y {
        below
    } else if above >= bounds.min.y {
        above
    } else {
        below.min(bounds.max.y - tip.y).max(bounds.min.y)
    };
    Rect::from_corners(Vec2::new(x, y), Vec2::new(x, y) + tip)
}

/// How far under a panel a tip on it can reach, for what it would cover.
const TIP_REACH: f32 = 48.0;

/// Moves a tip on a button at `anchor` clear of the panel `surface` that
/// holds the button, and keeps it left of a panel among `others` that starts
/// right underneath.
fn clear_of_panels(
    anchor: Rect,
    surface: Rect,
    others: impl Iterator<Item = Rect>,
    mut bounds: Rect,
) -> (Rect, Rect) {
    for other in others.filter(|other| !other.is_empty()) {
        let below = (surface.max.y..surface.max.y + TIP_REACH).contains(&other.min.y);
        if below && other.min.x < anchor.max.x && other.max.x > anchor.min.x {
            bounds.max.x = bounds.max.x.min(other.min.x - TIP_GAP);
        }
    }
    let anchor = Rect {
        min: Vec2::new(anchor.min.x, surface.min.y),
        max: Vec2::new(anchor.max.x, surface.max.y),
    };
    (anchor, bounds)
}

type HoverTipSourceQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static HoverTip,
        Option<&'static HoverTipAnchor>,
        Option<&'static Interaction>,
        Option<&'static FocusRing>,
        &'static ComputedNode,
        &'static UiGlobalTransform,
        Option<&'static InheritedVisibility>,
    ),
    (Without<HoverTipRoot>, Without<HoverTipText>),
>;

type HoverTipChipQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static mut Node,
        &'static mut Visibility,
        &'static ComputedNode,
    ),
    (With<HoverTipRoot>, Without<HoverTipText>),
>;

type HoverTipTextQuery<'w, 's> =
    Query<'w, 's, &'static mut Text, (With<HoverTipText>, Without<HoverTipRoot>)>;

type HoverTipLayoutQuery<'w, 's> =
    Query<'w, 's, &'static bevy::text::TextLayoutInfo, (With<HoverTipText>, Without<HoverTipRoot>)>;

/// Shows the [`HoverTip`] for the topmost hovered (or keyboard-focused) node
/// after [`TIP_DWELL_SECS`] and hides it when the pointer leaves or a menu
/// combobox opens.
#[allow(clippy::too_many_arguments)]
pub fn update_hover_tip(
    time: Option<Res<Time<Real>>>,
    combo: Option<Res<MenuCombobox>>,
    pause_menu: Option<Res<crate::PauseMenuState>>,
    in_world: Option<Res<crate::DiscoverInWorld>>,
    discover_pointer: Option<Res<crate::DiscoverUiPointer>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    sources: HoverTipSourceQuery,
    surfaces: Query<(Entity, &ComputedNode, &UiGlobalTransform), With<TipSurface>>,
    parents: Query<&ChildOf>,
    mut chips: HoverTipChipQuery,
    mut texts: HoverTipTextQuery,
    layouts: HoverTipLayoutQuery,
    mut dwell: Local<HoverTipDwell>,
) {
    let combo_open = combo.as_deref().is_some_and(MenuCombobox::is_open);
    let window = windows.single().ok();
    let in_world_active = crate::discover_in_world_active(
        in_world.as_deref(),
        pause_menu
            .as_deref()
            .unwrap_or(&crate::PauseMenuState::default()),
    );
    let cursor = if in_world_active {
        discover_pointer
            .as_deref()
            .and_then(|pointer| pointer.cursor)
    } else {
        window.and_then(Window::cursor_position)
    };
    let mut bounds = if in_world_active {
        in_world
            .as_deref()
            .map(|world| combo_bounds(world.size.as_vec2()))
    } else {
        window.map(|w| combo_bounds(w.resolution.size()))
    };

    let mut active = if combo_open {
        None
    } else {
        let mut best_hover: Option<(u32, HoverTipTarget)> = None;
        let mut best_focus: Option<(u32, HoverTipTarget)> = None;
        for (
            entity,
            tip,
            anchor_override,
            interaction,
            focus,
            computed,
            transform,
            inherited_vis,
        ) in &sources
        {
            let trimmed = tip.0.trim();
            if trimmed.is_empty()
                || computed.size().x <= 0.0
                || computed.size().y <= 0.0
                || inherited_vis.is_some_and(|vis| !vis.get())
            {
                continue;
            }
            let rect = logical_rect(computed, transform);
            let anchor_rect = anchor_override.and_then(|a| a.0).unwrap_or(rect);
            let hovered = match interaction {
                Some(interaction) => *interaction == Interaction::Hovered,
                None => cursor.is_some_and(|pos| rect.contains(pos)),
            };
            let stack = computed.stack_index;
            if hovered {
                if best_hover
                    .as_ref()
                    .is_none_or(|(best_stack, ..)| stack >= *best_stack)
                {
                    best_hover = Some((
                        stack,
                        HoverTipTarget {
                            entity,
                            text: trimmed.to_owned(),
                            keyboard: false,
                            anchor: anchor_rect,
                        },
                    ));
                }
            } else if focus.is_some_and(|ring| ring.active)
                && best_focus
                    .as_ref()
                    .is_none_or(|(best_stack, ..)| stack >= *best_stack)
            {
                best_focus = Some((
                    stack,
                    HoverTipTarget {
                        entity,
                        text: trimmed.to_owned(),
                        keyboard: true,
                        anchor: anchor_rect,
                    },
                ));
            }
        }
        best_hover.or(best_focus).map(|(_, target)| target)
    };

    if let (Some(target), Some(room)) = (&mut active, &mut bounds) {
        let surface = parents
            .iter_ancestors(target.entity)
            .find_map(|ancestor| surfaces.get(ancestor).ok());
        if let Some((panel, node, transform)) = surface {
            let others = surfaces
                .iter()
                .filter(|(entity, ..)| *entity != panel)
                .map(|(_, node, transform)| logical_rect(node, transform));
            (target.anchor, *room) =
                clear_of_panels(target.anchor, logical_rect(node, transform), others, *room);
        }
    }

    let dt = time.as_deref().map_or(0.0, |time| time.delta_secs());
    present_hover_tip(
        active,
        bounds,
        dt,
        &mut dwell,
        chips.iter_mut(),
        texts.iter_mut(),
        layouts.iter(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::window::WindowResolution;
    use std::time::Duration;

    fn computed_box(size: Vec2) -> ComputedNode {
        ComputedNode {
            size,
            inverse_scale_factor: 1.0,
            ..default()
        }
    }

    #[test]
    fn widened_tip_width_grows_toward_the_text_and_stops_at_the_bounds() {
        let w = widened_tip_width(320.0, 1_200.0, 600.0, 1_000.0);
        assert!(w > 640.0 && w < 1_000.0, "{w}");
        assert_eq!(widened_tip_width(320.0, 9_000.0, 600.0, 1_000.0), 1_000.0);
        // Barely over the room still grows by at least a pixel.
        assert!(widened_tip_width(320.0, 600.6, 600.0, 1_000.0) >= 321.0);
    }

    #[test]
    fn hover_tip_rect_flips_above_near_bottom_and_clamps_inside_bounds() {
        let bounds = Rect::new(18.0, 18.0, 900.0, 420.0);
        // Plenty of room below: places below anchor.
        let below = hover_tip_rect(
            Rect::new(100.0, 100.0, 200.0, 130.0),
            Vec2::new(180.0, 32.0),
            bounds,
        );
        assert!((below.min.y - (130.0 + TIP_GAP)).abs() < 1e-4);
        assert!(below.max.x <= bounds.max.x && below.max.y <= bounds.max.y);

        // Anchor near bottom-right: flips above and shifts left inside bounds.
        let above = hover_tip_rect(
            Rect::new(820.0, 385.0, 890.0, 415.0),
            Vec2::new(200.0, 36.0),
            bounds,
        );
        assert!((above.max.y - (385.0 - TIP_GAP)).abs() < 1e-4);
        assert!(above.min.x >= bounds.min.x && above.max.x <= bounds.max.x);
    }

    /// A tip on a button inside a panel opens a gap away from the panel, not
    /// from the button, and beside a panel that starts right underneath.
    #[test]
    fn tips_open_clear_of_the_panels_around_their_button() {
        let bounds = Rect::new(18.0, 18.0, 1902.0, 950.0);
        let tip = Vec2::new(130.0, 32.0);
        let button = Rect::new(1854.0, 31.0, 1886.0, 63.0);
        let status = Rect::new(1562.0, 18.0, 1902.0, 75.0);
        for navigation in [
            Rect::new(1738.0, 84.0, 1902.0, 122.0),
            Rect::new(1602.0, 84.0, 1902.0, 238.0),
        ] {
            let developer = Rect::new(1738.0, 250.0, 1902.0, 288.0);
            let (anchor, room) =
                clear_of_panels(button, status, [navigation, developer].into_iter(), bounds);
            let placed = hover_tip_rect(anchor, tip, room);
            assert_eq!(placed.min.y, status.max.y + TIP_GAP);
            assert_eq!(placed.max.x, navigation.min.x - TIP_GAP);
        }
        let undo = Rect::new(795.0, 26.0, 827.0, 58.0);
        let edit = Rect::new(786.0, 18.0, 876.0, 66.0);
        let (anchor, room) = clear_of_panels(undo, edit, [status].into_iter(), bounds);
        let placed = hover_tip_rect(anchor, tip, room);
        assert_eq!(placed.min, Vec2::new(undo.min.x, edit.max.y + TIP_GAP));
    }

    #[test]
    fn hover_tip_shows_after_dwell_for_hovered_and_focused_nodes() {
        let mut app = App::new();
        app.init_resource::<Time<Real>>()
            .add_systems(Update, update_hover_tip);
        app.world_mut().spawn((
            Window {
                resolution: WindowResolution::new(1280, 720),
                ..default()
            },
            PrimaryWindow,
        ));
        app.world_mut()
            .commands()
            .spawn(Node::default())
            .with_children(spawn_hover_tip);
        app.world_mut().flush();

        let target = app
            .world_mut()
            .spawn((
                HoverTip::new("Pictures/catalog/landscapes"),
                Interaction::Hovered,
                computed_box(Vec2::new(120.0, 24.0)),
                UiGlobalTransform::from(bevy::math::Affine2::from_translation(Vec2::new(
                    200.0, 150.0,
                ))),
            ))
            .id();

        // First frame registers dwell key (elapsed = 0): still hidden.
        app.update();
        let (chip_entity, chip_node) = {
            let mut q = app
                .world_mut()
                .query_filtered::<(Entity, &Node), With<HoverTipRoot>>();
            let (e, n) = q.single(app.world()).unwrap();
            (e, n.display)
        };
        assert_eq!(chip_node, Display::None);

        // Advance past dwell delay: chip switches to Flex and populates text.
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(Duration::from_millis(400));
        app.update();
        assert_eq!(
            app.world().get::<Node>(chip_entity).unwrap().display,
            Display::Flex
        );
        // Simulate Bevy layout measuring the tooltip chip.
        *app.world_mut()
            .get_mut::<ComputedNode>(chip_entity)
            .unwrap() = computed_box(Vec2::new(180.0, 28.0));
        app.update();
        assert_eq!(
            *app.world().get::<Visibility>(chip_entity).unwrap(),
            Visibility::Inherited
        );

        // Pointer leaves, keyboard focus ring activates: tooltip re-arms for keyboard focus.
        *app.world_mut().get_mut::<Interaction>(target).unwrap() = Interaction::None;
        app.world_mut()
            .entity_mut(target)
            .insert(FocusRing { active: true });
        app.update(); // resets dwell key to keyboard=true
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(Duration::from_millis(400));
        app.update();
        app.update();
        assert_eq!(
            *app.world().get::<Visibility>(chip_entity).unwrap(),
            Visibility::Inherited
        );
    }

    #[test]
    fn hover_tip_anchor_overrides_container_rect() {
        let mut app = App::new();
        app.init_resource::<Time<Real>>()
            .add_systems(Update, update_hover_tip);

        app.world_mut().spawn((
            Window {
                resolution: WindowResolution::new(1280, 720),
                ..default()
            },
            PrimaryWindow,
        ));
        app.world_mut()
            .commands()
            .spawn_empty()
            .with_children(spawn_hover_tip);
        app.update();

        let custom_anchor = Rect::from_corners(Vec2::new(620.0, 240.0), Vec2::new(700.0, 300.0));
        app.world_mut().spawn((
            HoverTip::new("neighbor card"),
            HoverTipAnchor(Some(custom_anchor)),
            Interaction::Hovered,
            computed_box(Vec2::new(900.0, 600.0)),
            UiGlobalTransform::from(bevy::math::Affine2::from_translation(Vec2::new(
                450.0, 300.0,
            ))),
        ));

        app.update();
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(Duration::from_millis(400));
        app.update();
        let chip_entity = {
            let mut q = app
                .world_mut()
                .query_filtered::<Entity, With<HoverTipRoot>>();
            q.single(app.world()).unwrap()
        };
        *app.world_mut()
            .get_mut::<ComputedNode>(chip_entity)
            .unwrap() = computed_box(Vec2::new(160.0, 28.0));
        app.update();
        let chip_node = app.world().get::<Node>(chip_entity).unwrap();
        let Val::Px(left) = chip_node.left else {
            panic!("expected pixel left");
        };
        let Val::Px(top) = chip_node.top else {
            panic!("expected pixel top");
        };
        assert!(
            (left - 620.0).abs() < 1.0,
            "expected left near 620, got {left}"
        );
        assert!(
            (top - (300.0 + TIP_GAP)).abs() < 1.0,
            "expected top right below custom anchor 300+gap, got {top}"
        );
    }
}
