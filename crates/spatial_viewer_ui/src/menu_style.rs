//! Themed building blocks for the pause menu, its pages, the start overlay
//! and the context menu: chassis panels over a scrim, engraved headers,
//! trays, wells, keys, toggles and dot-matrix sliders. Every color comes
//! from [`HudTheme`], so a theme change restyles them all.
//!
//! The helpers only change how things look. Each keeps the marker
//! components and `Interaction` nodes the menus' systems look up, and the
//! existing color systems drive key selection and disabled state through
//! [`ButtonFace`](crate::ButtonFace).

use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::prelude::*;
use bevy::ui::{FocusPolicy, RelativeCursorPosition, UiGlobalTransform, UiSystems};
use bevy::window::{CursorIcon, PrimaryWindow, SystemCursorIcon};
use spatial_theme::Theme;

use crate::choice_control::{drawn_rect, logical_rect};
use crate::hud_frame::{HUD_DOCK_HEIGHT, HUD_GAP, HUD_INSET};
use crate::hud_style::{
    chassis_drop_shadow, floating_drop_shadow, ui_color, Chassis, Corner, DotMatrix, EngravedLabel,
    GrilleSlot, HudAccent, HudFonts, HudIcon, HudInteraction, HudKey, HudKeyLabel,
    HudLayoutSystems, HudSegment, HudSegmented, HudTheme, HudToggle, LabelInk, LampTone,
    StatusLamp, TextRole, MATRIX_PAD, NEEDLE_OVERHANG_PX,
};
use crate::{PauseMenuState, PauseScreen, Step, ViewerUiButton, ViewerUiPanel, ViewerUiText};

/// Opacity of the scrim over the scene behind an open menu.
const SCRIM_ALPHA: f32 = 0.6;
/// Height of a menu key.
pub(crate) const MENU_KEY_HEIGHT: f32 = 30.0;
/// Height of a small key inside a row, such as a stepper or remove key.
pub(crate) const SMALL_KEY_HEIGHT: f32 = 24.0;
/// Height of a well row listing one item.
pub(crate) const WELL_ROW_HEIGHT: f32 = 32.0;
/// Height of a slider's display glass.
const SLIDER_GLASS_HEIGHT: f32 = 20.0;
/// Height of the display glass in the dock's compact drawers.
const COMPACT_SLIDER_GLASS_HEIGHT: f32 = 8.0;
/// A toggle switch's size.
pub(crate) const TOGGLE_SIZE: Vec2 = Vec2::new(38.0, 20.0);
/// Gap between the parts of a panel.
pub(crate) const PANEL_GAP: f32 = 10.0;
/// Room the menus leave around them: the dock stays above the scrim, so
/// its Menu key can close the menu, and the menus stop short of it.
pub(crate) const MENU_AREA_PADDING: UiRect = UiRect {
    left: Val::Px(HUD_INSET),
    right: Val::Px(HUD_INSET),
    top: Val::Px(HUD_INSET),
    bottom: Val::Px(HUD_INSET + HUD_DOCK_HEIGHT + HUD_GAP),
};

/// Tracks the slider entity captured by an active 2D mouse drag so dragging
/// continues smoothly even when the pointer drifts vertically off the track,
/// and preserves capture through the release frame so final motion is applied.
///
/// The track is where it was at the press, so a panel that moves or resizes
/// under a held pointer does not change the value.
#[derive(Resource, Default, Debug, Clone, Copy, PartialEq)]
pub struct ActiveMenuSlider {
    pub entity: Option<Entity>,
    pub released: bool,
    /// The held slider was hidden or disabled: nothing drags until the button
    /// is released.
    let_go: bool,
    /// The captured track's left edge and width, in window pixels.
    track: Option<(f32, f32)>,
    /// Where the pointer last was across that track, unclamped.
    fraction: Option<f32>,
}

impl ActiveMenuSlider {
    /// Entity currently held during an active drag (excluding the release frame).
    pub fn held_entity(self) -> Option<Entity> {
        (!self.released).then_some(self.entity).flatten()
    }

    /// True while `entity` is actively held or delivering its release-frame sample.
    pub fn captures(self, entity: Entity) -> bool {
        self.entity == Some(entity)
    }

    /// True only on the frame `entity` was released after an active drag.
    pub fn released_entity(self, entity: Entity) -> bool {
        self.released && self.entity == Some(entity)
    }

    fn clear(&mut self) {
        if self.entity.is_some() || self.released || self.let_go {
            *self = Self::default();
        }
    }

    /// Reads the pointer along the track, to be called only while the slider
    /// is drawn: a hidden one keeps the value it was left at.
    fn follow(&mut self, cursor: Option<Vec2>) {
        if let (Some((left, width)), Some(cursor)) = (self.track, cursor) {
            let fraction = Some((cursor.x - left) / width);
            if self.fraction != fraction {
                self.fraction = fraction;
            }
        }
    }
}

/// Restyles the menus' text, scrims, sliders, focus rings, tooltips, and cursor.
pub struct MenuStylePlugin;

impl Plugin for MenuStylePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<UiCursor>()
            .init_resource::<ActiveMenuSlider>()
            .add_systems(PreUpdate, sync_active_menu_slider.after(UiSystems::Focus))
            .add_systems(
                Update,
                (scroll_menu_bodies, crate::hover_tip::update_hover_tip),
            )
            .add_systems(
                PostUpdate,
                (
                    (
                        style_menu_text,
                        style_scrims,
                        sync_menu_sliders,
                        style_focus_rings,
                    )
                        .before(HudLayoutSystems)
                        .before(UiSystems::Prepare),
                    apply_ui_cursor,
                ),
            );
    }
}

/// Where a menu text's color comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuInk {
    /// One of the engraved label inks.
    Label(LabelInk),
    /// The dot-matrix readout color, for values.
    Readout,
    /// The selection gold, for bound inputs.
    Highlight,
    /// The success status color.
    Ok,
    /// The warning status color.
    Warning,
    /// The info status color.
    Info,
    /// The error status color.
    Error,
}

impl MenuInk {
    pub const PRIMARY: Self = Self::Label(LabelInk::Primary);
    pub const SECONDARY: Self = Self::Label(LabelInk::Secondary);
    pub const MUTED: Self = Self::Label(LabelInk::Muted);

    /// The color under `theme`.
    pub fn color(self, theme: &Theme) -> Color {
        ui_color(match self {
            Self::Label(ink) => ink.color(theme),
            Self::Readout => theme.meter.matrix.readout,
            Self::Highlight => theme.search.highlight,
            Self::Ok => theme.status.ok,
            Self::Warning => theme.status.warning,
            Self::Info => theme.status.info,
            Self::Error => theme.status.error,
        })
    }
}

/// A text node whose font follows its role under the theme, and whose color
/// follows `ink` when it has one. Text another system colors takes no ink.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
#[require(Text)]
pub struct MenuText {
    pub role: TextRole,
    pub ink: Option<MenuInk>,
}

impl MenuText {
    pub const fn new(role: TextRole, ink: MenuInk) -> Self {
        Self {
            role,
            ink: Some(ink),
        }
    }

    /// Body text in `ink`.
    pub const fn body(ink: MenuInk) -> Self {
        Self::new(TextRole::Body, ink)
    }

    /// Text whose color another system sets.
    pub const fn font_only(role: TextRole) -> Self {
        Self { role, ink: None }
    }
}

fn style_menu_text(
    theme: Res<HudTheme>,
    fonts: Res<HudFonts>,
    mut texts: Query<(Ref<MenuText>, &mut TextFont, &mut TextColor)>,
) {
    let style_changed = theme.is_changed() || fonts.is_changed();
    for (spec, mut font, mut color) in &mut texts {
        if !style_changed && !spec.is_changed() {
            continue;
        }
        font.set_if_neq(fonts.text_font(&theme, spec.role));
        if let Some(ink) = spec.ink {
            color.set_if_neq(TextColor(ink.color(&theme)));
        }
    }
}

/// A full-window backdrop that dims the scene behind a menu.
#[derive(Component, Clone, Copy, Debug, Default)]
#[require(Node)]
pub(crate) struct MenuScrim;

fn style_scrims(
    theme: Res<HudTheme>,
    pause_menu: Res<PauseMenuState>,
    in_world: Option<Res<crate::DiscoverInWorld>>,
    mut scrims: Query<(Ref<MenuScrim>, &mut BackgroundColor)>,
) {
    let in_world_enabled = in_world.as_deref().is_some_and(|world| world.enabled);
    let in_world_changed = in_world.as_ref().is_some_and(|world| world.is_changed());
    let shown = pause_menu.paused || (pause_menu.discovering() && !in_world_enabled);
    for (scrim, mut color) in &mut scrims {
        if theme.is_changed() || scrim.is_added() || pause_menu.is_changed() || in_world_changed {
            let shade =
                theme
                    .void
                    .background
                    .bottom
                    .with_alpha(if shown { SCRIM_ALPHA } else { 0.0 });
            color.set_if_neq(BackgroundColor(ui_color(shade)));
        }
    }
}

/// The node of a menu chassis panel: centered content, a column of parts.
pub(crate) fn panel_node(width: f32) -> Node {
    Node {
        display: Display::None,
        width: Val::Px(width),
        max_width: Val::Percent(100.0),
        max_height: Val::Percent(100.0),
        padding: UiRect::new(Val::Px(16.0), Val::Px(16.0), Val::Px(12.0), Val::Px(16.0)),
        flex_direction: FlexDirection::Column,
        row_gap: Val::Px(PANEL_GAP),
        ..default()
    }
}

/// A pause-menu screen: a chassis panel, hidden until its screen shows. It
/// blocks the pointer so no click reaches the scene behind it.
pub(crate) type MenuPanel = (
    Node,
    Chassis,
    BoxShadow,
    ViewerUiPanel,
    Interaction,
    FocusPolicy,
);

pub(crate) fn menu_chassis(panel: ViewerUiPanel, width: f32) -> MenuPanel {
    (
        panel_node(width),
        Chassis::panel().with_chamfers(&[Corner::TopRight, Corner::BottomLeft]),
        chassis_drop_shadow(),
        panel,
        Interaction::default(),
        FocusPolicy::Block,
    )
}

/// Keyboard-focus outline styled from `theme.focus` (`width_px`, `offset_px`,
/// `ring`). Shown while `active` is `true` (keyboard focus, never pointer
/// presses) and hidden otherwise.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[require(Outline)]
pub struct FocusRing {
    pub active: bool,
}

impl FocusRing {
    pub const fn new(active: bool) -> Self {
        Self { active }
    }
}

/// Updates [`Outline`] on every [`FocusRing`] from `theme.focus`.
pub fn style_focus_rings(theme: Res<HudTheme>, mut rings: Query<(Ref<FocusRing>, &mut Outline)>) {
    let theme_changed = theme.is_changed();
    for (ring, mut outline) in &mut rings {
        if !theme_changed && !ring.is_changed() {
            continue;
        }
        let next = if ring.active {
            Outline {
                width: Val::Px(theme.focus.width_px),
                offset: Val::Px(theme.focus.offset_px),
                color: ui_color(theme.focus.ring),
            }
        } else {
            Outline {
                width: Val::Px(0.0),
                offset: Val::Px(0.0),
                color: Color::NONE,
            }
        };
        outline.set_if_neq(next);
    }
}

/// Per-frame hover/drag cursor icon request for HUD widgets.
///
/// Systems call [`UiCursor::request`] while a surface wants a custom system
/// cursor (e.g. `Grab`, `Grabbing`, `Crosshair`, `Pointer`). [`apply_ui_cursor`]
/// applies the requested [`CursorIcon`] to the primary window and removes it
/// cleanly when no system requests one (zero writes when idle).
#[derive(Resource, Default, Debug, Clone, PartialEq, Eq)]
pub struct UiCursor {
    requested: Option<SystemCursorIcon>,
    applied: Option<SystemCursorIcon>,
}

impl UiCursor {
    /// Request `icon` for the current frame.
    pub fn request(&mut self, icon: SystemCursorIcon) {
        self.requested = Some(icon);
    }

    /// Clear any pending request for the current frame.
    pub fn clear(&mut self) {
        self.requested = None;
    }

    /// The icon requested during the current frame, if any.
    pub fn requested(&self) -> Option<SystemCursorIcon> {
        self.requested
    }

    /// The icon currently applied to the primary window, if any.
    pub fn applied(&self) -> Option<SystemCursorIcon> {
        self.applied
    }
}

/// Applies [`UiCursor`] to the primary window, or removes [`CursorIcon`] when
/// cleared. Performs zero commands when idle.
pub fn apply_ui_cursor(
    mut commands: Commands,
    mut cursor: ResMut<UiCursor>,
    windows: Query<Entity, With<PrimaryWindow>>,
) {
    if cursor.requested.is_none() && cursor.applied.is_none() {
        return;
    }
    let next = cursor.requested.take();
    if next == cursor.applied {
        return;
    }
    let Ok(window) = windows.single() else {
        return;
    };
    match next {
        Some(icon) => {
            commands.entity(window).insert(CursorIcon::System(icon));
        }
        None => {
            commands.entity(window).remove::<CursorIcon>();
        }
    }
    cursor.applied = next;
}

/// A panel header: a lit lamp, the engraved title, the speaker grille and
/// any header keys at the right.
pub(crate) fn spawn_menu_head(
    parent: &mut ChildSpawnerCommands,
    title: &str,
    keys: &[(ViewerUiButton, &str)],
) {
    spawn_menu_head_with(parent, title, |_| {}, keys);
}

/// A panel header with custom `middle` content placed between the engraved
/// title and the speaker grille (e.g. workspace tabs).
pub fn spawn_menu_head_with(
    parent: &mut ChildSpawnerCommands,
    title: &str,
    middle: impl FnOnce(&mut ChildSpawnerCommands),
    keys: &[(ViewerUiButton, &str)],
) {
    let gap = if keys.is_empty() { 30.0 } else { 4.0 };
    spawn_menu_head_slots(parent, title, middle, gap, |head| {
        for (action, label) in keys {
            spawn_key(
                head,
                HudKey::flat(),
                Node {
                    width: Val::Px(SMALL_KEY_HEIGHT + 4.0),
                    height: Val::Px(SMALL_KEY_HEIGHT),
                    flex_shrink: 0.0,
                    ..key_node()
                },
                *action,
                Text::new(*label),
            );
        }
    });
}

/// A panel header with both `middle` content (between the title and grille)
/// and `trailing` content (`gap` after the grille, e.g. a job chip and keys).
pub fn spawn_menu_head_slots(
    parent: &mut ChildSpawnerCommands,
    title: &str,
    middle: impl FnOnce(&mut ChildSpawnerCommands),
    gap: f32,
    trailing: impl FnOnce(&mut ChildSpawnerCommands),
) {
    parent
        .spawn(Node {
            width: Val::Percent(100.0),
            min_height: Val::Px(26.0),
            align_items: AlignItems::Center,
            column_gap: Val::Px(10.0),
            padding: UiRect::left(Val::Px(2.0)),
            flex_shrink: 0.0,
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
                    lit: true,
                },
            ));
            head.spawn(EngravedLabel::new(title).with_ink(LabelInk::Primary));
            middle(head);
            head.spawn((
                Node {
                    flex_grow: 1.0,
                    height: Val::Px(12.0),
                    margin: UiRect::right(Val::Px(gap)),
                    ..default()
                },
                GrilleSlot { edge_fade: 0.15 },
            ));
            trailing(head);
        });
}

/// Pixels one line of a mouse wheel scrolls a menu body.
const WHEEL_LINE_PIXELS: f32 = 28.0;
/// Width of a menu body's scroll thumb. Wide enough to grab and drag.
const SCROLL_THUMB_WIDTH: f32 = 8.0;

/// Marks a UI region (such as a 3D target viewport) that captures mouse-wheel
/// input itself: when the pointer is over any visible `WheelCaptureArea`,
/// [`scroll_menu_bodies`] skips scrolling all [`MenuScrollBody`] nodes.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct WheelCaptureArea;

/// The part of a pause screen between its header and its footer, which
/// scrolls when the screen is taller than the room above the dock; the
/// header and footer keep their size.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MenuScrollBody(pub(crate) PauseScreen);

/// Everything a [`MenuScrollBody`] holds, as tall as all of it.
#[derive(Component, Clone, Copy, Debug, Default)]
struct MenuScrollContent;

/// Shows which part of a menu body is in view, while it scrolls.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
enum MenuScrollBar {
    Track,
    Thumb,
}

/// The scrolling body of the pause screen `screen`, filled by `content`.
pub(crate) fn spawn_menu_body(
    panel: &mut ChildSpawnerCommands,
    screen: PauseScreen,
    content: impl FnOnce(&mut ChildSpawnerCommands),
) {
    panel
        .spawn(Node {
            width: Val::Percent(100.0),
            flex_shrink: 1.0,
            min_height: Val::Px(0.0),
            column_gap: Val::Px(6.0),
            ..default()
        })
        .with_children(|frame| {
            frame
                .spawn((
                    Node {
                        flex_grow: 1.0,
                        min_width: Val::Px(0.0),
                        flex_direction: FlexDirection::Column,
                        overflow: Overflow::scroll_y(),
                        ..default()
                    },
                    ScrollPosition::default(),
                    MenuScrollBody(screen),
                ))
                .with_children(|viewport| {
                    viewport
                        .spawn((
                            Node {
                                width: Val::Percent(100.0),
                                flex_shrink: 0.0,
                                flex_direction: FlexDirection::Column,
                                row_gap: Val::Px(PANEL_GAP),
                                ..default()
                            },
                            MenuScrollContent,
                        ))
                        .with_children(content);
                });
            frame
                .spawn((
                    Node {
                        display: Display::None,
                        width: Val::Px(SCROLL_THUMB_WIDTH),
                        flex_shrink: 0.0,
                        ..default()
                    },
                    Chassis::well().with_radius(SCROLL_THUMB_WIDTH * 0.5),
                    Interaction::default(),
                    FocusPolicy::Block,
                    RelativeCursorPosition::default(),
                    MenuScrollBar::Track,
                ))
                .with_child((
                    Node {
                        position_type: PositionType::Absolute,
                        width: Val::Percent(100.0),
                        ..default()
                    },
                    Chassis::raised().with_radius(SCROLL_THUMB_WIDTH * 0.5),
                    FocusPolicy::Pass,
                    MenuScrollBar::Thumb,
                ));
        });
}

type MenuBodyQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static MenuScrollBody,
        &'static ComputedNode,
        &'static UiGlobalTransform,
        Option<&'static InheritedVisibility>,
        &'static mut ScrollPosition,
        &'static Children,
        &'static ChildOf,
    ),
>;

type WheelCaptureQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static ComputedNode,
        &'static UiGlobalTransform,
        Option<&'static InheritedVisibility>,
    ),
    With<WheelCaptureArea>,
>;

type MenuScrollBarQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static MenuScrollBar,
        &'static mut Node,
        Option<&'static Children>,
    ),
    Without<MenuScrollContent>,
>;

type MenuScrollTrackDragQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static MenuScrollBar,
        &'static Interaction,
        &'static RelativeCursorPosition,
        &'static ChildOf,
    ),
>;

/// Scroll offset that puts the thumb under `cursor_y` on a track, matching
/// the controls-sheet scrollbar.
fn menu_scroll_offset_at(cursor_y: f32, view: f32, full: f32, max_offset: f32) -> f32 {
    if max_offset <= 0.0 || full <= 0.0 {
        return 0.0;
    }
    let thumb_fraction = (view / full).clamp(0.0, 1.0);
    let travel = (1.0 - thumb_fraction).max(0.0);
    if travel <= 0.0 {
        return 0.0;
    }
    let top = cursor_y.clamp(0.0, 1.0) - thumb_fraction * 0.5;
    (top / travel).clamp(0.0, 1.0) * max_offset
}

fn is_visible_rect(computed: &ComputedNode, inherited_vis: Option<&InheritedVisibility>) -> bool {
    computed.size().x > 0.0 && computed.size().y > 0.0 && inherited_vis.is_none_or(|vis| vis.get())
}

/// Scrolls only the shown [`MenuScrollBody`] currently under the pointer,
/// skips wheel scrolling while over any visible [`WheelCaptureArea`] or while
/// a combobox is open, preserves scroll offsets of zero-sized or hidden bodies
/// on the active screen (e.g. inactive workspace tabs), and resets offsets when
/// the screen itself closes.
#[allow(clippy::too_many_arguments)]
fn scroll_menu_bodies(
    mut wheel: MessageReader<MouseWheel>,
    pause_menu: Res<PauseMenuState>,
    combo: Option<Res<crate::choice_control::MenuCombobox>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    in_world: Option<Res<crate::DiscoverInWorld>>,
    discover_pointer: Option<Res<crate::DiscoverUiPointer>>,
    captures: WheelCaptureQuery,
    mut bodies: MenuBodyQuery,
    contents: Query<&ComputedNode, With<MenuScrollContent>>,
    frames: Query<&Children>,
    mut bars: MenuScrollBarQuery,
    track_drags: MenuScrollTrackDragQuery,
) {
    let discover_pointer_ref = discover_pointer.as_deref();
    let dragged_track =
        track_drags
            .iter()
            .find_map(|(entity, part, interaction, cursor, child_of)| {
                let pressed = *part == MenuScrollBar::Track
                    && (*interaction == Interaction::Pressed
                        || discover_pointer_ref
                            .is_some_and(|pointer| pointer.pressed == Some(entity)));
                pressed
                    .then(|| {
                        crate::cursor_fraction(cursor)
                            .map(|fraction| (child_of.parent(), fraction.y))
                    })
                    .flatten()
            });
    let raw_pixels: f32 = wheel
        .read()
        .map(|event| match event.unit {
            MouseScrollUnit::Line => event.y * WHEEL_LINE_PIXELS,
            MouseScrollUnit::Pixel => event.y,
        })
        .sum();
    let cursor = crate::interface_cursor_position(
        &windows,
        in_world.as_deref(),
        discover_pointer_ref,
        &pause_menu,
    );
    let top_capture_stack = cursor.and_then(|pos| {
        captures
            .iter()
            .filter(|(computed, transform, vis)| {
                is_visible_rect(computed, *vis) && logical_rect(computed, transform).contains(pos)
            })
            .map(|(computed, ..)| computed.stack_index)
            .max()
    });
    // An open combobox owns the wheel globally; a WheelCaptureArea blocks any
    // scroll body stacked at or below it while still letting scroll bodies
    // nested above it (such as an overlay's own detail rail) scroll normally.
    let pixels = if combo.is_some_and(|combo| combo.is_open()) {
        0.0
    } else {
        raw_pixels
    };

    // Route wheel input to the topmost shown MenuScrollBody under the pointer
    // that is not behind a WheelCaptureArea.
    let hovered_body = if pixels != 0.0 {
        cursor.and_then(|pos| {
            bodies
                .iter()
                .filter(|(_, body, viewport, transform, vis, ..)| {
                    (if body.0 == PauseScreen::Discover {
                        pause_menu.discovering()
                    } else {
                        pause_menu.paused && pause_menu.screen == body.0
                    }) && is_visible_rect(viewport, *vis)
                        && logical_rect(viewport, transform).contains(pos)
                        && top_capture_stack.is_none_or(|cap_idx| viewport.stack_index > cap_idx)
                })
                .max_by_key(|(_, _, viewport, ..)| viewport.stack_index)
                .map(|(entity, ..)| entity)
        })
    } else {
        None
    };

    for (entity, body, viewport, _transform, vis, mut scroll, children, frame) in &mut bodies {
        let shown = if body.0 == PauseScreen::Discover {
            pause_menu.discovering()
        } else {
            pause_menu.paused && pause_menu.screen == body.0
        };
        if !shown {
            if scroll.y != 0.0 {
                scroll.y = 0.0;
            }
            if let Ok(siblings) = frames.get(frame.parent()) {
                for sibling in siblings.iter() {
                    if let Ok((MenuScrollBar::Track, mut track, _)) = bars.get_mut(sibling) {
                        if track.display != Display::None {
                            track.display = Display::None;
                        }
                    }
                }
            }
            continue;
        }
        // Inactive workspace tabs on the open screen have Display::None (zero
        // computed size) or hidden visibility: preserve their scroll offset
        // untouched until the screen itself closes.
        if !is_visible_rect(viewport, vis) {
            continue;
        }
        let Some(content) = children.iter().find_map(|child| contents.get(child).ok()) else {
            continue;
        };
        let scale = viewport.inverse_scale_factor();
        let view = viewport.size().y * scale;
        let full = content.size().y * scale;
        let max_offset = (full - view).max(0.0);
        let delta = if hovered_body == Some(entity) {
            pixels
        } else {
            0.0
        };
        let offset = match dragged_track {
            Some((frame_entity, cursor_y)) if frame_entity == frame.parent() => {
                menu_scroll_offset_at(cursor_y, view, full, max_offset)
            }
            _ => (scroll.y - delta).clamp(0.0, max_offset),
        };
        if scroll.y != offset {
            scroll.y = offset;
        }
        let Ok(siblings) = frames.get(frame.parent()) else {
            continue;
        };
        for sibling in siblings.iter() {
            let Ok((MenuScrollBar::Track, mut track, thumbs)) = bars.get_mut(sibling) else {
                continue;
            };
            let display = crate::display_if(max_offset > 0.5);
            if track.display != display {
                track.display = display;
            }
            let Some(thumb) = thumbs.and_then(|thumbs| thumbs.first().copied()) else {
                continue;
            };
            if let Ok((_, mut thumb, _)) = bars.get_mut(thumb) {
                let (top, height) = if full > 0.0 {
                    (offset / full, view / full)
                } else {
                    (0.0, 1.0)
                };
                let (top, height) = (Val::Percent(top * 100.0), Val::Percent(height * 100.0));
                if thumb.top != top || thumb.height != height {
                    thumb.top = top;
                    thumb.height = height;
                }
            }
        }
    }
}

/// A recessed section tray with an engraved heading.
pub(crate) fn spawn_tray<'a>(
    parent: &'a mut ChildSpawnerCommands,
    heading: Option<&str>,
) -> EntityCommands<'a> {
    let mut tray = parent.spawn((
        Node {
            width: Val::Percent(100.0),
            flex_direction: FlexDirection::Column,
            padding: UiRect::all(Val::Px(12.0)),
            row_gap: Val::Px(8.0),
            ..default()
        },
        Chassis::tray(),
    ));
    if let Some(heading) = heading {
        tray.with_child(EngravedLabel::new(heading).with_ink(LabelInk::Header));
    }
    tray
}

/// The node every key starts from: its label centered.
pub(crate) fn key_node() -> Node {
    Node {
        height: Val::Px(MENU_KEY_HEIGHT),
        padding: UiRect::horizontal(Val::Px(12.0)),
        column_gap: Val::Px(7.0),
        justify_content: JustifyContent::Center,
        align_items: AlignItems::Center,
        overflow: Overflow::clip(),
        // Clipped, so flex layout would otherwise squash it to nothing
        // when its panel runs out of room.
        flex_shrink: 0.0,
        ..default()
    }
}

/// A key button carrying `marker`, labelled by the text bundle `label`,
/// which takes the key's ink and font.
pub(crate) fn spawn_key(
    parent: &mut ChildSpawnerCommands,
    key: HudKey,
    node: Node,
    marker: impl Bundle,
    label: impl Bundle,
) -> Entity {
    parent
        .spawn((Button, node, key, marker))
        .with_child((label, HudKeyLabel))
        .id()
}

/// A full-width raised menu key.
pub(crate) fn spawn_menu_key(
    parent: &mut ChildSpawnerCommands,
    action: ViewerUiButton,
    label: &str,
) {
    spawn_key(
        parent,
        HudKey::raised(),
        Node {
            width: Val::Percent(100.0),
            ..key_node()
        },
        action,
        Text::new(label),
    );
}

/// How a row of keys sits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeyRow {
    /// Flat keys in a recessed track, for picking one of several.
    Segmented,
    /// Raised keys side by side, for separate actions.
    Raised,
}

/// A row of keys sharing the width.
pub(crate) fn spawn_key_row(
    parent: &mut ChildSpawnerCommands,
    keys: &[(ViewerUiButton, &str)],
    style: KeyRow,
) {
    let (key, height) = match style {
        KeyRow::Segmented => (HudKey::flat(), MENU_KEY_HEIGHT - 6.0),
        KeyRow::Raised => (HudKey::raised(), MENU_KEY_HEIGHT),
    };
    let segmented = style == KeyRow::Segmented;
    let mut row = parent.spawn(Node {
        width: Val::Percent(100.0),
        flex_shrink: 0.0,
        padding: UiRect::all(Val::Px(if segmented { 3.0 } else { 0.0 })),
        column_gap: Val::Px(if segmented { 2.0 } else { 8.0 }),
        ..default()
    });
    if segmented {
        // Only the track: these keys are not segments, so the color
        // systems, not a press, decide which one shows as selected.
        row.insert(HudSegmented::default());
    }
    row.with_children(|row| {
        for (action, label) in keys {
            spawn_key(
                row,
                key,
                Node {
                    flex_grow: 1.0,
                    flex_basis: Val::Px(0.0),
                    height: Val::Px(height),
                    padding: UiRect::horizontal(Val::Px(8.0)),
                    ..key_node()
                },
                *action,
                Text::new(*label),
            );
        }
    });
}

/// Pill corner radius clamped by `CornerShape::fit` to half the node height.
const PILL_RADIUS_PX: f32 = 999.0;

/// An N-segment [`HudSegmented`] track containing real `HudKey::flat()` +
/// `HudSegment(i)` + `HudKeyLabel` segments sized to their labels.
pub fn spawn_segmented<B: Bundle>(
    parent: &mut ChildSpawnerCommands,
    labels: &[&str],
    accent: HudAccent,
    marker_for: impl Fn(usize) -> B,
) -> Entity {
    spawn_segmented_with(
        parent,
        labels.len(),
        HudSegmented {
            selected: 0,
            accent,
            disabled: false,
        },
        (),
        false,
        marker_for,
        |index, segment| {
            segment.spawn((
                Text::new(labels[index]),
                TextLayout::new_with_no_wrap(),
                HudKeyLabel,
            ));
        },
    )
}

/// An N-segment [`HudSegmented`] track with custom track marker, optional
/// equal-width stretching, and per-segment content closure (e.g. a label plus
/// a badge count like `Review 128`).
pub fn spawn_segmented_with<M: Bundle, B: Bundle>(
    parent: &mut ChildSpawnerCommands,
    count: usize,
    group: HudSegmented,
    track_marker: M,
    stretch: bool,
    marker_for: impl Fn(usize) -> B,
    content_for: impl Fn(usize, &mut ChildSpawnerCommands),
) -> Entity {
    parent
        .spawn((
            Node {
                width: if stretch {
                    Val::Percent(100.0)
                } else {
                    Val::Auto
                },
                height: Val::Px(26.0),
                padding: UiRect::all(Val::Px(3.0)),
                column_gap: Val::Px(2.0),
                align_items: AlignItems::Center,
                flex_shrink: 0.0,
                ..default()
            },
            group,
            track_marker,
        ))
        .with_children(|track| {
            for index in 0..count {
                let mut node = Node {
                    height: Val::Px(20.0),
                    padding: UiRect::horizontal(Val::Px(if stretch { 8.0 } else { 14.0 })),
                    column_gap: Val::Px(6.0),
                    ..key_node()
                };
                if stretch {
                    node.flex_grow = 1.0;
                    node.flex_basis = Val::Px(0.0);
                    node.flex_shrink = 1.0;
                }
                track
                    .spawn((
                        Button,
                        node,
                        HudKey::flat(),
                        HudSegment(index),
                        marker_for(index),
                    ))
                    .with_children(|segment| {
                        content_for(index, segment);
                    });
            }
        })
        .id()
}

/// A floating pill chip (`Chassis::floating().with_radius(pill)` +
/// `floating_drop_shadow()` + optional [`StatusLamp`] + [`MenuText`]).
pub fn spawn_chip(
    parent: &mut ChildSpawnerCommands,
    tone: Option<LampTone>,
    text: impl Into<String>,
) -> Entity {
    spawn_chip_with(parent, tone, text, (), (), ())
}

/// A floating pill chip with custom markers on the chip root, optional lamp,
/// and label text so callers can update or click it dynamically.
pub fn spawn_chip_with<M: Bundle, L: Bundle, T: Bundle>(
    parent: &mut ChildSpawnerCommands,
    tone: Option<LampTone>,
    text: impl Into<String>,
    chip_marker: M,
    lamp_marker: L,
    text_marker: T,
) -> Entity {
    parent
        .spawn((
            Node {
                height: Val::Px(22.0),
                padding: UiRect::horizontal(Val::Px(9.0)),
                column_gap: Val::Px(6.0),
                align_items: AlignItems::Center,
                flex_shrink: 0.0,
                overflow: Overflow::clip(),
                ..default()
            },
            Chassis::floating().with_radius(PILL_RADIUS_PX),
            floating_drop_shadow(),
            chip_marker,
        ))
        .with_children(|chip| {
            if let Some(tone) = tone {
                chip.spawn((
                    Node {
                        width: Val::Px(5.0),
                        height: Val::Px(5.0),
                        flex_shrink: 0.0,
                        ..default()
                    },
                    StatusLamp { tone, lit: true },
                    lamp_marker,
                ));
            }
            chip.spawn((
                Text::new(text),
                TextLayout::new_with_no_wrap(),
                MenuText::new(TextRole::Control, MenuInk::PRIMARY),
                text_marker,
            ));
        })
        .id()
}

/// A labelled on/off switch. The switch is the button. When supplied, `mark`
/// is hidden text for systems that write the switch's text value.
pub(crate) fn spawn_toggle_row(
    parent: &mut ChildSpawnerCommands,
    action: ViewerUiButton,
    mark: impl Into<Option<ViewerUiText>>,
    label: &str,
    label_bundle: impl Bundle,
) {
    parent
        .spawn(Node {
            width: Val::Percent(100.0),
            min_height: Val::Px(26.0),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::SpaceBetween,
            column_gap: Val::Px(12.0),
            ..default()
        })
        .with_children(|row| {
            row.spawn((
                Text::new(label),
                MenuText::body(MenuInk::PRIMARY),
                Node {
                    flex_shrink: 1.0,
                    ..default()
                },
                label_bundle,
            ));
            let mut switch = row.spawn((
                Button,
                Node {
                    width: Val::Px(TOGGLE_SIZE.x),
                    height: Val::Px(TOGGLE_SIZE.y),
                    flex_shrink: 0.0,
                    ..default()
                },
                HudToggle::default(),
                action,
            ));
            if let Some(mark) = mark.into() {
                switch.with_child((
                    Text::default(),
                    Node {
                        display: Display::None,
                        ..default()
                    },
                    mark,
                ));
            }
        });
}

/// Body text written by the system that owns `kind`.
pub(crate) fn spawn_menu_text(parent: &mut ChildSpawnerCommands, kind: ViewerUiText, ink: MenuInk) {
    parent.spawn((Text::default(), MenuText::body(ink), kind));
}

/// A sunken well row listing one item, hidden until its item exists.
pub(crate) fn well_row(marker: impl Bundle) -> impl Bundle {
    (
        Node {
            display: Display::None,
            width: Val::Percent(100.0),
            min_height: Val::Px(WELL_ROW_HEIGHT),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::SpaceBetween,
            column_gap: Val::Px(8.0),
            padding: UiRect::new(Val::Px(12.0), Val::Px(4.0), Val::Px(3.0), Val::Px(3.0)),
            ..default()
        },
        Chassis::well(),
        marker,
    )
}

/// A 16-pixel chevron icon for a pager key: left to go back a page, right
/// to go forward.
pub(crate) fn chevron(step: Step) -> (ImageNode, Node) {
    let icon = match step {
        Step::Lower => HudIcon::ChevronLeft,
        Step::Higher => HudIcon::ChevronRight,
    };
    (
        ImageNode::new(icon.handle()),
        Node {
            width: Val::Px(16.0),
            height: Val::Px(16.0),
            ..default()
        },
    )
}

/// A small square raised key, such as a stepper or a remove key.
pub(crate) fn spawn_small_key(
    parent: &mut ChildSpawnerCommands,
    action: ViewerUiButton,
    label: impl Into<String>,
) {
    spawn_small_key_content(parent, action, Text::new(label));
}

pub(crate) fn spawn_small_key_content(
    parent: &mut ChildSpawnerCommands,
    action: ViewerUiButton,
    label: impl Bundle,
) {
    spawn_key(
        parent,
        HudKey::raised(),
        Node {
            min_width: Val::Px(SMALL_KEY_HEIGHT + 6.0),
            height: Val::Px(SMALL_KEY_HEIGHT),
            padding: UiRect::horizontal(Val::Px(8.0)),
            flex_shrink: 0.0,
            ..key_node()
        },
        action,
        label,
    );
}

/// The button of a dot-matrix slider. Its rect is the LED area, so the
/// pointer's position across it is the value the slider shows there.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[require(Node)]
pub struct MenuSlider {
    /// Takes no input: the display dims and shows no hover.
    pub(crate) disabled: bool,
}

/// How far a disabled slider's display fades into the tray behind it,
/// matching the opacity disabled keys and switches take.
const DISABLED_SLIDER_FADE: f32 = 0.45;

/// Covers a disabled slider's display with the tray color, dimming it.
#[derive(Component, Clone, Copy, Debug, Default)]
struct SliderCover;

/// The LED display of a [`MenuSlider`].
#[derive(Component, Clone, Copy, Debug, Default)]
struct SliderDisplay;

/// The hidden node whose width the settings systems set to the slider's
/// value, as a percentage; the display shows that value.
#[derive(Component, Clone, Copy, Debug, Default)]
struct SliderFill;

/// A setting's value line above a dot-matrix slider. The slider's value
/// comes from `fill`, the node the setting's system sizes to it.
pub(crate) fn spawn_slider(
    parent: &mut ChildSpawnerCommands,
    summary: ViewerUiText,
    slider: ViewerUiButton,
    fill: ViewerUiPanel,
) {
    spawn_slider_with_head(
        parent,
        |column| {
            column.spawn((
                Text::default(),
                MenuText::new(TextRole::Control, MenuInk::SECONDARY),
                summary,
            ));
        },
        slider,
        fill,
    );
}

/// A dot-matrix slider with custom `head` content above the track (e.g. an
/// axis badge + growing ellipsized label + mono readout).
pub fn spawn_slider_with_head(
    parent: &mut ChildSpawnerCommands,
    head: impl FnOnce(&mut ChildSpawnerCommands),
    slider: impl Bundle,
    fill: impl Bundle,
) {
    spawn_slider_with_glass_height(parent, head, slider, fill, SLIDER_GLASS_HEIGHT);
}

pub(crate) fn spawn_compact_slider_with_head(
    parent: &mut ChildSpawnerCommands,
    head: impl FnOnce(&mut ChildSpawnerCommands),
    slider: impl Bundle,
    fill: impl Bundle,
) {
    spawn_slider_with_glass_height(parent, head, slider, fill, COMPACT_SLIDER_GLASS_HEIGHT);
}

/// A standard dot-matrix slider under the text `label` at the left and the
/// text `value` at the right.
pub(crate) fn spawn_labeled_slider(
    parent: &mut ChildSpawnerCommands,
    label: impl Bundle,
    value: impl Bundle,
    slider: impl Bundle,
    fill: impl Bundle,
) {
    spawn_slider_with_head(
        parent,
        |column| {
            column
                .spawn(Node {
                    width: Val::Percent(100.0),
                    align_items: AlignItems::Baseline,
                    justify_content: JustifyContent::SpaceBetween,
                    column_gap: Val::Px(8.0),
                    ..default()
                })
                .with_children(|head| {
                    head.spawn(label);
                    head.spawn((TextLayout::new_with_no_wrap(), value));
                });
        },
        slider,
        fill,
    );
}

/// Spawns a standalone dot-matrix slider track (no stacked header) for inline
/// toolbar rows such as Review's `Tile size` control.
pub(crate) fn spawn_inline_slider_track(
    parent: &mut ChildSpawnerCommands,
    slider: impl Bundle,
    fill: impl Bundle,
) {
    spawn_slider_track(parent, slider, fill, 16.0);
}

type CapturableSliderQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Interaction,
        &'static MenuSlider,
        &'static ComputedNode,
        &'static UiGlobalTransform,
        Option<&'static InheritedVisibility>,
    ),
>;

/// The glass past either end of a slider's travel, where half of a needle
/// at rest there is drawn. A press on it holds the slider.
#[derive(Component)]
struct SliderEnd;

/// Captures a 2D `MenuSlider` on left-button press and retains ownership until
/// release (including the release frame's final cursor sample) even if the
/// pointer leaves the slider track vertically or horizontally. A slider that
/// is hidden or disabled meanwhile is let go.
fn sync_active_menu_slider(
    mouse_buttons: Option<Res<ButtonInput<MouseButton>>>,
    discover_pointer: Option<Res<crate::DiscoverUiPointer>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut active: ResMut<ActiveMenuSlider>,
    sliders: CapturableSliderQuery,
    ends: Query<(&Interaction, &ChildOf), With<SliderEnd>>,
) {
    let cursor = windows.single().ok().and_then(Window::cursor_position);
    let left_held = mouse_buttons
        .as_deref()
        .is_some_and(|buttons| buttons.pressed(MouseButton::Left));
    let left_released = mouse_buttons
        .as_deref()
        .is_some_and(|buttons| buttons.just_released(MouseButton::Left));
    let in_world_active = discover_pointer
        .as_deref()
        .is_some_and(|pointer| pointer.pressed.is_some() || pointer.released.is_some());
    if in_world_active {
        active.clear();
        return;
    }
    let usable = |entity| {
        sliders
            .get(entity)
            .is_ok_and(|(_, _, slider, node, _, visibility)| {
                !slider.disabled && is_visible_rect(node, visibility)
            })
    };
    if left_released {
        if let Some(entity) = active.entity.filter(|_| !active.released) {
            if usable(entity) {
                active.released = true;
                active.follow(cursor);
                return;
            }
        }
        active.clear();
        return;
    }
    if !left_held {
        active.clear();
        return;
    }
    if active.released {
        active.clear();
    }
    if active.let_go {
        return;
    }
    if let Some(entity) = active.entity {
        if usable(entity) {
            active.follow(cursor);
        } else {
            *active = ActiveMenuSlider {
                let_go: true,
                ..default()
            };
        }
        return;
    }
    let pressed_end = ends
        .iter()
        .find(|(interaction, _)| **interaction == Interaction::Pressed)
        .map(|(_, slider)| slider.parent());
    for (entity, interaction, _, node, transform, _) in &sliders {
        if (*interaction == Interaction::Pressed || pressed_end == Some(entity)) && usable(entity) {
            let rect = drawn_rect(node, transform);
            let track = (rect.width() > 0.0).then(|| (rect.min.x, rect.width()));
            *active = ActiveMenuSlider {
                entity: Some(entity),
                track,
                ..default()
            };
            active.follow(cursor);
            break;
        }
    }
}

/// True when `entity` is actively pressed or captured in either 2D or in-world UI.
pub(crate) fn is_slider_captured(
    entity: Entity,
    interaction: &Interaction,
    active_slider: Option<&ActiveMenuSlider>,
    discover_pointer: Option<&crate::DiscoverUiPointer>,
) -> bool {
    *interaction == Interaction::Pressed
        || active_slider.is_some_and(|active| active.captures(entity))
        || discover_pointer.is_some_and(|pointer| {
            pointer.pressed == Some(entity) || pointer.released == Some(entity)
        })
}

/// Returns the clamped `0.0..=1.0` horizontal drag fraction for a `MenuSlider`
/// while pressed in 2D window UI (including off-track held drags and release-frame
/// motion) or via the in-world Discover pointer.
pub(crate) fn slider_drag_fraction(
    entity: Entity,
    interaction: &Interaction,
    slider: &MenuSlider,
    cursor: Option<&RelativeCursorPosition>,
    mouse_buttons: Option<&ButtonInput<MouseButton>>,
    active_slider: Option<&ActiveMenuSlider>,
    discover_pointer: Option<&crate::DiscoverUiPointer>,
) -> Option<f32> {
    if slider.disabled || active_slider.is_some_and(|active| active.let_go) {
        return None;
    }
    let released_here = active_slider.is_some_and(|active| active.released_entity(entity))
        || discover_pointer.is_some_and(|pointer| pointer.released == Some(entity));
    let left_held = mouse_buttons.is_none_or(|buttons| buttons.pressed(MouseButton::Left));
    if !left_held && !released_here {
        return None;
    }
    let captured =
        released_here || is_slider_captured(entity, interaction, active_slider, discover_pointer);
    if !captured {
        return None;
    }
    active_slider
        .filter(|active| active.captures(entity))
        .and_then(|active| active.fraction)
        .or_else(|| {
            cursor
                .and_then(crate::cursor_fraction)
                .map(|position| position.x)
        })
        .map(|fraction| fraction.clamp(0.0, 1.0))
}

fn spawn_slider_track(
    parent: &mut ChildSpawnerCommands,
    slider: impl Bundle,
    fill: impl Bundle,
    glass_height: f32,
) {
    parent
        .spawn((
            Button,
            Node {
                height: Val::Px(glass_height + 2.0 * NEEDLE_OVERHANG_PX),
                margin: UiRect::horizontal(Val::Px(MATRIX_PAD.x)),
                ..default()
            },
            RelativeCursorPosition::default(),
            MenuSlider::default(),
            slider,
        ))
        .with_children(|slider| {
            // Purely visual LED display: remove the `Button`/`Interaction`
            // required by `HudInteraction` so pointer capture stays on the
            // parent `MenuSlider` in both 2D and in-world Discover UI.
            slider
                .spawn((
                    Node {
                        position_type: PositionType::Absolute,
                        left: Val::Px(-MATRIX_PAD.x),
                        right: Val::Px(-MATRIX_PAD.x),
                        top: Val::Px(0.0),
                        bottom: Val::Px(0.0),
                        ..default()
                    },
                    FocusPolicy::Pass,
                    DotMatrix::slider(0.0),
                    HudInteraction::default(),
                    SliderDisplay,
                ))
                .remove::<(Button, Interaction)>();
            // After the display, so it draws over it.
            slider.spawn((
                Node {
                    display: Display::None,
                    position_type: PositionType::Absolute,
                    left: Val::Px(-MATRIX_PAD.x),
                    right: Val::Px(-MATRIX_PAD.x),
                    top: Val::Px(0.0),
                    bottom: Val::Px(0.0),
                    ..default()
                },
                FocusPolicy::Pass,
                SliderCover,
            ));
            for (left, right) in [
                (Val::Px(-MATRIX_PAD.x), Val::Auto),
                (Val::Auto, Val::Px(-MATRIX_PAD.x)),
            ] {
                slider.spawn((
                    Node {
                        position_type: PositionType::Absolute,
                        left,
                        right,
                        top: Val::Px(0.0),
                        bottom: Val::Px(0.0),
                        width: Val::Px(MATRIX_PAD.x),
                        ..default()
                    },
                    Interaction::default(),
                    FocusPolicy::Block,
                    SliderEnd,
                ));
            }
            slider.spawn((
                Node {
                    display: Display::None,
                    ..default()
                },
                FocusPolicy::Pass,
                SliderFill,
                fill,
            ));
        });
}

pub(crate) fn spawn_slider_with_glass_height(
    parent: &mut ChildSpawnerCommands,
    head: impl FnOnce(&mut ChildSpawnerCommands),
    slider: impl Bundle,
    fill: impl Bundle,
    glass_height: f32,
) {
    parent
        .spawn(Node {
            width: Val::Percent(100.0),
            flex_direction: FlexDirection::Column,
            row_gap: Val::Px(6.0 - NEEDLE_OVERHANG_PX),
            ..default()
        })
        .with_children(|column| {
            head(column);
            spawn_slider_track(column, slider, fill, glass_height);
        });
}

type SliderDisplayQuery<'w, 's> =
    Query<'w, 's, (&'static mut DotMatrix, &'static mut HudInteraction), With<SliderDisplay>>;

/// Fill nodes a setting resized since the last frame.
type ChangedFillQuery<'w, 's> =
    Query<'w, 's, (&'static Node, &'static ChildOf), (With<SliderFill>, Changed<Node>)>;

/// The covers that dim disabled sliders.
type SliderCoverQuery<'w, 's> = Query<
    'w,
    's,
    (&'static mut Node, &'static mut BackgroundColor),
    (With<SliderCover>, Without<SliderFill>),
>;

/// Show each slider's value and hover on its display, and dim a disabled
/// one, which shows no hover.
fn sync_menu_sliders(
    theme: Res<HudTheme>,
    active_slider: Option<Res<ActiveMenuSlider>>,
    discover_pointer: Option<Res<crate::DiscoverUiPointer>>,
    fills: ChangedFillQuery,
    sliders: Query<(Entity, Ref<Interaction>, Ref<MenuSlider>, &Children)>,
    mut displays: SliderDisplayQuery,
    mut covers: SliderCoverQuery,
) {
    let active_2d = active_slider
        .as_deref()
        .and_then(|active| active.held_entity());
    let active_2d_changed = active_slider.as_ref().is_some_and(|a| a.is_changed());
    let pointer_pressed = discover_pointer.as_deref().and_then(|p| p.pressed);
    let pointer_changed = discover_pointer.as_ref().is_some_and(|p| p.is_changed());
    for (fill, parent) in &fills {
        let Val::Percent(percent) = fill.width else {
            continue;
        };
        let Ok((_, _, _, children)) = sliders.get(parent.parent()) else {
            continue;
        };
        for child in children.iter() {
            if let Ok((mut display, _)) = displays.get_mut(child) {
                crate::hud_style::set_slider_fraction(&mut display, percent / 100.0);
            }
        }
    }
    let fade = ui_color(theme.surface.tray.bottom.with_alpha(DISABLED_SLIDER_FADE));
    for (entity, interaction, slider, children) in &sliders {
        if !interaction.is_changed()
            && !slider.is_changed()
            && !theme.is_changed()
            && !active_2d_changed
            && !pointer_changed
        {
            continue;
        }
        let state = if slider.disabled {
            HudInteraction::default()
        } else if active_2d == Some(entity) || pointer_pressed == Some(entity) {
            HudInteraction {
                hovered: true,
                pressed: true,
            }
        } else {
            HudInteraction::from_interaction(*interaction)
        };
        for child in children.iter() {
            if let Ok((mut display, mut shown)) = displays.get_mut(child) {
                if display.disabled != slider.disabled {
                    display.disabled = slider.disabled;
                }
                shown.set_if_neq(state);
            }
            if let Ok((mut node, mut color)) = covers.get_mut(child) {
                let display = crate::display_if(slider.disabled);
                if node.display != display {
                    node.display = display;
                }
                color.set_if_neq(BackgroundColor(fade));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hud_style::MatrixFill;

    fn fraction(app: &App, entity: Entity) -> f32 {
        match app.world().get::<DotMatrix>(entity).expect("display").fill {
            MatrixFill::Fraction { fraction, .. } => fraction,
            MatrixFill::Levels(_) => panic!("a slider shows a fraction"),
        }
    }

    /// A slider's entities: the button, its display, fill and cover.
    struct Slider {
        app: App,
        button: Entity,
        display: Entity,
        fill: Entity,
        cover: Entity,
    }

    fn slider() -> Slider {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<HudTheme>()
            .add_systems(Update, sync_menu_sliders);
        let world = app.world_mut();
        let button = world
            .spawn((MenuSlider::default(), Interaction::default()))
            .id();
        let display = world
            .spawn((
                DotMatrix::slider(0.0),
                HudInteraction::default(),
                SliderDisplay,
                ChildOf(button),
            ))
            .id();
        let cover = world
            .spawn((
                Node {
                    display: Display::None,
                    ..default()
                },
                SliderCover,
                ChildOf(button),
            ))
            .id();
        let fill = world
            .spawn((
                Node {
                    width: Val::Percent(40.0),
                    ..default()
                },
                SliderFill,
                ChildOf(button),
            ))
            .id();
        Slider {
            app,
            button,
            display,
            fill,
            cover,
        }
    }

    impl Slider {
        fn hover(&mut self) {
            *self
                .app
                .world_mut()
                .get_mut::<Interaction>(self.button)
                .expect("slider") = Interaction::Hovered;
        }

        fn set_disabled(&mut self, disabled: bool) {
            *self
                .app
                .world_mut()
                .get_mut::<MenuSlider>(self.button)
                .expect("slider") = MenuSlider { disabled };
        }

        fn hovered(&self) -> bool {
            self.app
                .world()
                .get::<HudInteraction>(self.display)
                .expect("state")
                .engaged()
        }

        fn dimmed(&self) -> bool {
            let world = self.app.world();
            let cover = world.get::<Node>(self.cover).expect("cover");
            let color = world.get::<BackgroundColor>(self.cover).expect("cover");
            cover.display != Display::None && color.0.alpha() > 0.0
        }
    }

    #[test]
    fn a_slider_shows_the_width_its_setting_gives_its_fill() {
        let mut slider = slider();
        slider.app.update();
        assert!((fraction(&slider.app, slider.display) - 0.4).abs() < 1e-6);

        slider
            .app
            .world_mut()
            .get_mut::<Node>(slider.fill)
            .expect("fill")
            .width = Val::Percent(75.0);
        slider.hover();
        slider.app.update();
        assert!((fraction(&slider.app, slider.display) - 0.75).abs() < 1e-6);
        assert!(slider.hovered());
        assert!(!slider.dimmed());
    }

    fn point_at(app: &mut App, x: f32) {
        let world = app.world_mut();
        let mut windows = world.query_filtered::<&mut Window, With<PrimaryWindow>>();
        let mut window = windows.single_mut(world).unwrap();
        window.set_cursor_position(Some(Vec2::new(x, 50.0)));
    }

    /// What the held slider sets on the next frame.
    fn value(app: &mut App) -> Option<f32> {
        use bevy::ecs::system::RunSystemOnce;

        app.update();
        app.world_mut()
            .run_system_once(
                |mouse: Res<ButtonInput<MouseButton>>,
                 active: Res<ActiveMenuSlider>,
                 sliders: crate::MenuSliderQuery| {
                    crate::dragged_sliders(&sliders, Some(&mouse), Some(&active))
                        .next()
                        .map(|(_, fraction)| fraction)
                },
            )
            .unwrap()
    }

    #[track_caller]
    fn close(got: Option<f32>, wanted: f32) {
        assert!(
            (got.unwrap() - wanted).abs() < 1e-4,
            "{got:?}, not {wanted}"
        );
    }

    /// A slider 200 pixels wide from x = 100, held a quarter along.
    fn held_slider() -> (App, Entity) {
        let mut app = App::new();
        app.init_resource::<ActiveMenuSlider>()
            .init_resource::<ButtonInput<MouseButton>>()
            .add_systems(PreUpdate, sync_active_menu_slider);
        app.world_mut().spawn((Window::default(), PrimaryWindow));
        let slider = app
            .world_mut()
            .spawn((
                Button,
                MenuSlider::default(),
                ViewerUiButton::SetSpeedFromSlider,
                Interaction::Pressed,
                RelativeCursorPosition::default(),
                ComputedNode {
                    size: Vec2::new(200.0, 20.0),
                    ..default()
                },
                UiGlobalTransform::from_translation(Vec2::new(200.0, 50.0)),
                InheritedVisibility::VISIBLE,
            ))
            .id();
        point_at(&mut app, 150.0);
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        close(value(&mut app), 0.25);
        (app, slider)
    }

    /// Closing the panel of a held slider ends the drag: moving on, letting
    /// go, or opening the panel again changes nothing.
    #[test]
    fn a_held_slider_keeps_its_value_when_its_panel_is_hidden() {
        for by_layout in [true, false] {
            for release_first in [true, false] {
                let (mut app, slider) = held_slider();
                let show = |app: &mut App, shown: bool| {
                    let size = Vec2::new(200.0, 20.0);
                    let mut slider = app.world_mut().entity_mut(slider);
                    if by_layout {
                        slider.insert(ComputedNode {
                            size: if shown { size } else { Vec2::ZERO },
                            ..default()
                        });
                    } else if shown {
                        slider.insert(InheritedVisibility::VISIBLE);
                    } else {
                        slider.insert(InheritedVisibility::HIDDEN);
                    }
                };
                show(&mut app, false);
                point_at(&mut app, 110.0);
                if !release_first {
                    assert_eq!(value(&mut app), None);
                    show(&mut app, true);
                    assert_eq!(value(&mut app), None, "opened again");
                }
                app.world_mut()
                    .resource_mut::<ButtonInput<MouseButton>>()
                    .release(MouseButton::Left);
                assert_eq!(value(&mut app), None, "released");
            }
        }
    }

    /// A held slider reads the pointer along the track it was pressed on, so
    /// a panel that moves or resizes under a still pointer changes nothing.
    #[test]
    fn a_held_slider_keeps_its_value_when_its_panel_moves() {
        let (mut app, slider) = held_slider();

        app.world_mut().entity_mut(slider).insert((
            ComputedNode {
                size: Vec2::new(300.0, 20.0),
                ..default()
            },
            UiGlobalTransform::from_translation(Vec2::new(420.0, 90.0)),
            RelativeCursorPosition {
                cursor_over: false,
                normalized: Some(Vec2::new(-1.4, 0.0)),
            },
        ));
        close(value(&mut app), 0.25);

        // Moving on, and letting go, still follow the track as it was.
        point_at(&mut app, 200.0);
        close(value(&mut app), 0.5);
        point_at(&mut app, 210.0);
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left);
        close(value(&mut app), 0.55);
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .clear();
        *app.world_mut().get_mut::<Interaction>(slider).unwrap() = Interaction::None;
        assert_eq!(value(&mut app), None);
    }

    /// A needle at rest at either end is drawn half past the slider's
    /// travel. A press on that half drags it like a press on the other.
    #[test]
    fn a_slider_can_be_grabbed_by_the_whole_of_a_needle_at_its_end() {
        let mut app = App::new();
        app.init_resource::<ActiveMenuSlider>()
            .init_resource::<ButtonInput<MouseButton>>()
            .add_systems(PreUpdate, sync_active_menu_slider);
        app.world_mut().spawn((Window::default(), PrimaryWindow));
        app.world_mut()
            .commands()
            .spawn(Node::default())
            .with_children(|row| {
                spawn_inline_slider_track(row, ViewerUiButton::SetSpeedFromSlider, ());
            });
        app.world_mut().flush();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        let world = app.world_mut();
        let slider = world
            .query_filtered::<Entity, With<MenuSlider>>()
            .single(world)
            .unwrap();
        world.entity_mut(slider).insert((
            ComputedNode {
                size: Vec2::new(200.0, 20.0),
                ..default()
            },
            InheritedVisibility::VISIBLE,
        ));
        let ends: Vec<Entity> = world
            .query_filtered::<Entity, With<SliderEnd>>()
            .iter(world)
            .collect();
        assert_eq!(ends.len(), 2);
        for end in ends {
            app.world_mut().entity_mut(end).insert(Interaction::Pressed);
            app.update();
            assert!(app.world().resource::<ActiveMenuSlider>().captures(slider));
            app.world_mut().entity_mut(end).insert(Interaction::None);
            app.world_mut().resource_mut::<ActiveMenuSlider>().clear();
        }
    }

    fn billboard_popup() -> App {
        use crate::{BillboardControls, BillboardFacingSettings, BillboardStats};

        let mut controls = BillboardControls::new(512, 0);
        controls.billboards_pill_expanded = true;
        let mut app = App::new();
        app.insert_resource(controls)
            .init_resource::<BillboardFacingSettings>()
            .init_resource::<BillboardStats>()
            .init_resource::<crate::ScoreHudState>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<HudTheme>()
            .add_systems(Startup, |mut commands: Commands| {
                commands
                    .spawn(Node::default())
                    .with_children(crate::spawn_billboards_pill);
            })
            .add_systems(
                Update,
                (
                    crate::handle_billboard_buttons,
                    crate::update_billboard_text,
                    crate::update_billboard_panels,
                )
                    .chain(),
            )
            .add_systems(PostUpdate, sync_menu_sliders);
        app.update();
        app
    }

    #[test]
    fn billboard_match_highlighting_collapses_without_scores() {
        let mut app = billboard_popup();
        let world = app.world_mut();
        let readout = world
            .query::<(Entity, &ViewerUiText)>()
            .iter(world)
            .find_map(|(entity, kind)| {
                matches!(kind, ViewerUiText::BillboardScoreStrength).then_some(entity)
            })
            .expect("match highlighting readout");
        let (button, children) = world
            .query::<(Entity, &ViewerUiButton, &Children)>()
            .iter(world)
            .find_map(|(entity, kind, children)| {
                matches!(kind, ViewerUiButton::SetScoreStrengthFromSlider)
                    .then_some((entity, children))
            })
            .expect("match highlighting slider");
        let display = children
            .iter()
            .find(|&child| world.get::<SliderDisplay>(child).is_some())
            .expect("match highlighting display");
        let visible = |world: &World, mut entity| {
            while let Some(parent) = world.get::<ChildOf>(entity) {
                entity = parent.parent();
                if world.get::<Node>(entity).unwrap().display == Display::None {
                    return false;
                }
            }
            true
        };

        assert!(!visible(world, readout));
        assert!(!visible(world, button));
        *world.get_mut::<Interaction>(button).unwrap() = Interaction::Pressed;
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        // No navigable matches are needed. A drag that outlives the scores must stop changing the value.
        for (has_scores, cursor_x, expected) in [
            (true, -0.5, 0.0),
            (true, 0.5, 1.0),
            (true, 0.17, 0.65),
            (false, -0.5, 0.65),
            (true, -0.5, 0.65),
        ] {
            let world = app.world_mut();
            world.resource_mut::<crate::ScoreHudState>().has_scores = has_scores;
            world
                .get_mut::<RelativeCursorPosition>(button)
                .unwrap()
                .normalized = Some(Vec2::new(cursor_x, 0.0));
            app.update();
            let world = app.world_mut();
            assert_eq!(visible(world, readout), has_scores);
            assert_eq!(visible(world, button), has_scores);
            let controls = world.resource::<crate::BillboardControls>();
            assert_eq!(controls.score_strength(), expected);
            assert_eq!(controls.texture_sharpness(), 0.5);
            assert_eq!(
                world.get::<Text>(readout).unwrap().0,
                format!("{:.0}%", expected * 100.0)
            );
            assert!((fraction(&app, display) - expected).abs() < 1e-6);
            if !has_scores {
                app.world_mut()
                    .resource_mut::<ButtonInput<MouseButton>>()
                    .release(MouseButton::Left);
            }
        }
    }

    #[test]
    fn billboard_texture_sharpness_tracks_a_held_drag_and_updates_its_display() {
        use crate::BillboardControls;

        let mut app = billboard_popup();
        let world = app.world_mut();
        let (button, children) = world
            .query::<(Entity, &ViewerUiButton, &Children)>()
            .iter(world)
            .find_map(|(entity, kind, children)| {
                matches!(kind, ViewerUiButton::SetTextureSharpnessFromSlider)
                    .then_some((entity, children))
            })
            .expect("texture sharpness slider");
        let display = children
            .iter()
            .find(|&child| world.get::<SliderDisplay>(child).is_some())
            .expect("texture sharpness display");
        let readout = world
            .query::<(Entity, &ViewerUiText)>()
            .iter(world)
            .find_map(|(entity, kind)| {
                matches!(kind, ViewerUiText::BillboardTextureSharpnessSummary).then_some(entity)
            })
            .expect("texture sharpness readout");
        let assert_value = |app: &App, expected: f32, label: &str| {
            let world = app.world();
            assert_eq!(
                world.resource::<BillboardControls>().texture_sharpness(),
                expected
            );
            assert_eq!(world.get::<Text>(readout).unwrap().0, label);
            assert!((fraction(app, display) - expected).abs() < 1e-6);
            assert!(
                (world.get::<DotMatrix>(display).unwrap().marker.unwrap() - expected).abs() < 1e-6
            );
        };
        assert_value(&app, 0.5, "50%");

        let world = app.world_mut();
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        *world.get_mut::<Interaction>(button).unwrap() = Interaction::Pressed;
        for (cursor_x, expected, label) in [
            (-0.6, 0.0, "0%"),
            (-0.18, 0.3, "30%"),
            (0.12, 0.6, "60%"),
            (0.17, 0.65, "65%"),
            (0.6, 1.0, "100%"),
        ] {
            app.world_mut()
                .get_mut::<RelativeCursorPosition>(button)
                .unwrap()
                .normalized = Some(Vec2::new(cursor_x, 0.0));
            app.update();
            assert_value(&app, expected, label);
        }

        let world = app.world_mut();
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left);
        world
            .get_mut::<RelativeCursorPosition>(button)
            .unwrap()
            .normalized = Some(Vec2::ZERO);
        app.update();
        assert_value(&app, 1.0, "100%");
    }

    #[test]
    fn a_disabled_slider_dims_and_shows_no_hover() {
        let mut slider = slider();
        slider.set_disabled(true);
        slider.app.update();
        assert!(slider.dimmed());

        slider.hover();
        slider.app.update();
        assert!(!slider.hovered(), "a disabled slider lit up on hover");
        assert!(slider.dimmed());

        // Enabled again under a pointer that is still there.
        slider.set_disabled(false);
        slider.app.update();
        assert!(slider.hovered());
        assert!(!slider.dimmed());
    }

    fn computed_rect(
        size: Vec2,
        center: Vec2,
        stack_index: u32,
    ) -> (ComputedNode, UiGlobalTransform) {
        let node = ComputedNode {
            size,
            inverse_scale_factor: 1.0,
            stack_index,
            ..default()
        };
        (
            node,
            UiGlobalTransform::from(bevy::math::Affine2::from_translation(center)),
        )
    }

    fn spawn_test_body(
        world: &mut World,
        screen: PauseScreen,
        view_size: Vec2,
        center: Vec2,
        content_height: f32,
        stack_index: u32,
    ) -> Entity {
        let frame = world.spawn(Node::default()).id();
        let (vp_computed, vp_xform) = computed_rect(view_size, center, stack_index);
        let body = world
            .spawn((
                Node::default(),
                vp_computed,
                vp_xform,
                InheritedVisibility::VISIBLE,
                ScrollPosition::default(),
                MenuScrollBody(screen),
                ChildOf(frame),
            ))
            .id();
        let content_computed = ComputedNode {
            size: Vec2::new(view_size.x, content_height),
            inverse_scale_factor: 1.0,
            ..default()
        };
        world.spawn((content_computed, MenuScrollContent, ChildOf(body)));
        body
    }

    #[test]
    fn wheel_routes_only_to_hovered_body_respects_capture_and_preserves_hidden_tab_offsets() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_message::<MouseWheel>()
            .init_resource::<PauseMenuState>()
            .add_systems(Update, scroll_menu_bodies);
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();

        let mut window = Window::default();
        window.set_cursor_position(Some(Vec2::new(100.0, 200.0)));
        let win_entity = app.world_mut().spawn((window, PrimaryWindow)).id();

        let body_a = spawn_test_body(
            app.world_mut(),
            PauseScreen::Discover,
            Vec2::new(300.0, 300.0),
            Vec2::new(150.0, 200.0),
            900.0,
            1,
        );
        let body_b = spawn_test_body(
            app.world_mut(),
            PauseScreen::Discover,
            Vec2::new(300.0, 300.0),
            Vec2::new(550.0, 200.0),
            900.0,
            1,
        );
        // WheelCaptureArea sits at x=800..1100, y=50..350.
        let (cap_computed, cap_xform) =
            computed_rect(Vec2::new(300.0, 300.0), Vec2::new(950.0, 200.0), 2);
        app.world_mut().spawn((
            WheelCaptureArea,
            cap_computed,
            cap_xform,
            InheritedVisibility::VISIBLE,
        ));

        // 1. Wheel over body_a scrolls only body_a, not body_b.
        app.world_mut().write_message(MouseWheel {
            unit: MouseScrollUnit::Pixel,
            x: 0.0,
            y: -120.0,
            window: win_entity,
        });
        app.update();
        assert_eq!(app.world().get::<ScrollPosition>(body_a).unwrap().y, 120.0);
        assert_eq!(app.world().get::<ScrollPosition>(body_b).unwrap().y, 0.0);

        // 2. Hide body_a (simulating switching workspace tabs with Display::None -> zero size):
        //    its ScrollPosition MUST be preserved (neither reset nor clamped to 0).
        app.world_mut()
            .get_mut::<ComputedNode>(body_a)
            .unwrap()
            .size = Vec2::ZERO;
        // Scroll body_b while body_a is hidden.
        app.world_mut()
            .get_mut::<Window>(win_entity)
            .unwrap()
            .set_cursor_position(Some(Vec2::new(500.0, 200.0)));
        app.world_mut().write_message(MouseWheel {
            unit: MouseScrollUnit::Pixel,
            x: 0.0,
            y: -80.0,
            window: win_entity,
        });
        app.update();
        assert_eq!(
            app.world().get::<ScrollPosition>(body_a).unwrap().y,
            120.0,
            "hidden workspace body must preserve its scroll offset"
        );
        assert_eq!(app.world().get::<ScrollPosition>(body_b).unwrap().y, 80.0);

        // 3. Wheel over WheelCaptureArea scrolls neither body.
        app.world_mut()
            .get_mut::<Window>(win_entity)
            .unwrap()
            .set_cursor_position(Some(Vec2::new(900.0, 200.0)));
        app.world_mut().write_message(MouseWheel {
            unit: MouseScrollUnit::Pixel,
            x: 0.0,
            y: -50.0,
            window: win_entity,
        });
        app.update();
        assert_eq!(app.world().get::<ScrollPosition>(body_a).unwrap().y, 120.0);
        assert_eq!(app.world().get::<ScrollPosition>(body_b).unwrap().y, 80.0);

        // 4. Closing the Discover screen resets both bodies to 0.
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .close_discovery();
        app.update();
        assert_eq!(app.world().get::<ScrollPosition>(body_a).unwrap().y, 0.0);
        assert_eq!(app.world().get::<ScrollPosition>(body_b).unwrap().y, 0.0);
    }

    #[test]
    fn focus_ring_applies_theme_outline_when_active_and_hides_when_inactive() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<HudTheme>()
            .add_systems(Update, style_focus_rings);
        let entity = app.world_mut().spawn(FocusRing::new(true)).id();
        app.update();
        let theme = app.world().resource::<HudTheme>();
        let outline = *app.world().get::<Outline>(entity).unwrap();
        assert_eq!(outline.width, Val::Px(theme.focus.width_px));
        assert_eq!(outline.offset, Val::Px(theme.focus.offset_px));
        assert_eq!(outline.color, ui_color(theme.focus.ring));

        app.world_mut().get_mut::<FocusRing>(entity).unwrap().active = false;
        app.update();
        let hidden = *app.world().get::<Outline>(entity).unwrap();
        assert_eq!(hidden.width, Val::Px(0.0));
        assert_eq!(hidden.color, Color::NONE);
    }

    #[test]
    fn ui_cursor_applies_and_reverts_cleanly() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<UiCursor>()
            .add_systems(Update, apply_ui_cursor);
        let window = app
            .world_mut()
            .spawn((Window::default(), PrimaryWindow))
            .id();

        // Idle frame: no CursorIcon inserted.
        app.update();
        assert!(app.world().get::<CursorIcon>(window).is_none());

        // Request Grab: inserts CursorIcon::System(Grab).
        app.world_mut()
            .resource_mut::<UiCursor>()
            .request(SystemCursorIcon::Grab);
        app.update();
        assert_eq!(
            app.world().get::<CursorIcon>(window),
            Some(&CursorIcon::System(SystemCursorIcon::Grab))
        );

        // Next frame with no request: reverts by removing CursorIcon.
        app.update();
        assert!(app.world().get::<CursorIcon>(window).is_none());
        assert_eq!(app.world().resource::<UiCursor>().applied(), None);
    }

    #[test]
    fn builder_helpers_spawn_expected_widgets() {
        #[derive(Component)]
        struct TabMarker(usize);
        #[derive(Component)]
        struct CustomHead;
        #[derive(Component)]
        struct CustomFill;

        let mut world = World::new();
        {
            let mut commands = world.commands();
            commands.spawn(Node::default()).with_children(|root| {
                spawn_menu_head_with(
                    root,
                    "Discover",
                    |head| {
                        spawn_segmented(
                            head,
                            &["Target", "Pools & Search", "Review"],
                            HudAccent::Hardware,
                            TabMarker,
                        );
                    },
                    &[(ViewerUiButton::PauseResume, "×")],
                );
                spawn_chip(root, Some(LampTone::Live), "Searching · 64 staged");
                spawn_chip(root, None, "17.6° from seed");
                spawn_slider_with_head(
                    root,
                    |col| {
                        col.spawn((Text::new("X"), CustomHead));
                    },
                    ViewerUiButton::SetAudioVolumeFromSlider,
                    CustomFill,
                );
            });
        }
        world.flush();

        assert_eq!(world.query::<&HudSegmented>().iter(&world).count(), 1);
        assert_eq!(world.query::<&HudSegment>().iter(&world).count(), 3);
        let mut indices: Vec<usize> = world
            .query::<&TabMarker>()
            .iter(&world)
            .map(|m| m.0)
            .collect();
        indices.sort();
        assert_eq!(indices, vec![0, 1, 2]);
        assert_eq!(world.query::<&CustomHead>().iter(&world).count(), 1);
        assert_eq!(world.query::<&CustomFill>().iter(&world).count(), 1);
        // Header lamp + 1 lit chip lamp = 2 lamps (chip without tone has none).
        assert_eq!(world.query::<&StatusLamp>().iter(&world).count(), 2);
    }

    #[test]
    fn menu_scroll_offset_at_puts_the_thumb_under_the_cursor() {
        // 300 visible of 900 full: thumb is 1/3 tall, travel is 2/3.
        let offset = |y: f32| menu_scroll_offset_at(y, 300.0, 900.0, 600.0);
        assert_eq!(offset(0.0), 0.0);
        assert_eq!(offset(1.0), 600.0);
        assert!((offset(0.5) - 300.0).abs() < 1e-3);
        assert!((offset(0.75) - 525.0).abs() < 1e-3);
        assert_eq!(offset(-2.0), 0.0);
        assert_eq!(offset(4.0), 600.0);
        assert_eq!(menu_scroll_offset_at(0.5, 300.0, 300.0, 600.0), 0.0);
        assert_eq!(menu_scroll_offset_at(0.5, 300.0, 900.0, 0.0), 0.0);
    }

    #[test]
    fn menu_scroll_track_drag_grabs_and_moves_the_body_thumb() {
        fn drag_app() -> (App, Entity, Entity) {
            let mut app = App::new();
            app.add_plugins(MinimalPlugins)
                .add_message::<MouseWheel>()
                .init_resource::<PauseMenuState>()
                .init_resource::<crate::DiscoverInWorld>()
                .init_resource::<crate::DiscoverUiPointer>()
                .add_systems(Update, scroll_menu_bodies);
            app.world_mut()
                .resource_mut::<PauseMenuState>()
                .open_discovery();
            let world = app.world_mut();
            let frame = world.spawn(Node::default()).id();
            let body = world
                .spawn((
                    Node::default(),
                    ComputedNode {
                        size: Vec2::new(300.0, 300.0),
                        inverse_scale_factor: 1.0,
                        ..default()
                    },
                    UiGlobalTransform::from(bevy::math::Affine2::from_translation(Vec2::new(
                        150.0, 200.0,
                    ))),
                    InheritedVisibility::VISIBLE,
                    ScrollPosition::default(),
                    MenuScrollBody(PauseScreen::Discover),
                    ChildOf(frame),
                ))
                .id();
            world.spawn((
                ComputedNode {
                    size: Vec2::new(300.0, 900.0),
                    inverse_scale_factor: 1.0,
                    ..default()
                },
                MenuScrollContent,
                ChildOf(body),
            ));
            let track = world
                .spawn((
                    Node::default(),
                    MenuScrollBar::Track,
                    Interaction::Pressed,
                    RelativeCursorPosition {
                        cursor_over: true,
                        normalized: Some(Vec2::new(0.0, 0.25)),
                    },
                    ChildOf(frame),
                ))
                .id();
            world.spawn((Node::default(), MenuScrollBar::Thumb, ChildOf(track)));
            (app, body, track)
        }

        // Direct press-drag: cursor_y 0.75 puts the thumb at 87.5% of travel.
        let (mut app, body, _) = drag_app();
        app.update();
        let scroll = app.world().get::<ScrollPosition>(body).unwrap().y;
        assert!((scroll - 525.0).abs() < 0.01, "drag scroll {scroll}");

        // Held drag while the pointer mapping keeps the track pressed through
        // `DiscoverUiPointer.pressed`, even though focus reset Interaction to
        // Hovered for the offscreen UI camera.
        let (mut app, body, track) = drag_app();
        {
            let world = app.world_mut();
            *world.get_mut::<Interaction>(track).unwrap() = Interaction::Hovered;
            *world.get_mut::<RelativeCursorPosition>(track).unwrap() = RelativeCursorPosition {
                cursor_over: true,
                normalized: Some(Vec2::new(0.0, 0.5)),
            };
            let mut world_resource = world.resource_mut::<crate::DiscoverInWorld>();
            world_resource.enabled = true;
            world_resource.camera = Some(Entity::PLACEHOLDER);
            world_resource.size = UVec2::new(1600, 900);
            let mut pointer = world.resource_mut::<crate::DiscoverUiPointer>();
            pointer.cursor = Some(Vec2::new(150.0, 200.0));
            pointer.pressed = Some(track);
        }
        app.update();
        let scroll = app.world().get::<ScrollPosition>(body).unwrap().y;
        assert!((scroll - 600.0).abs() < 0.01, "held pointer drag {scroll}");
    }
}
