//! Right-click menus: a small screen-space menu opened at the pointer for
//! whatever was clicked.
//!
//! The UI owns the widget and nothing about what it controls. Whoever owns
//! the clicked thing describes its menu as a [`ContextMenuModel`] whose items
//! carry that owner's own command type `C`, keeps the model current while
//! the menu is open ([`ContextMenu::update`]), and takes the commands the
//! user activates ([`ContextMenu::take_activated`]). Add one
//! [`ContextMenuPlugin`] per command type.
//!
//! The widget is rebuilt whenever what it shows changes: menus are a few
//! dozen nodes, and a press is always handled before the rebuild that
//! follows it within a frame.

use std::marker::PhantomData;

use bevy::prelude::*;
use bevy::transform::TransformSystems;
use bevy::ui::{FocusPolicy, UiSystems};
use bevy::window::PrimaryWindow;

use crate::hud_style::{
    floating_drop_shadow, Chassis, EngravedLabel, GrilleSlot, HudKey, HudKeyLabel, HudToggle,
    LabelInk, TextRole,
};
use crate::menu_style::{key_node, MenuInk, MenuText, SMALL_KEY_HEIGHT};
use crate::{
    update_ui_input_capture, Action, ControlBindings, ControlInput, ControlInputState, TypingFocus,
    UiInputCapture,
};

const MENU_WIDTH: f32 = 300.0;
const MENU_TITLE_MAX_CHARS: usize = 30;
const SUBMENU_WIDTH: f32 = 280.0;
/// Closest the menu comes to a window edge.
const WINDOW_MARGIN: f32 = 8.0;
const ROW_MIN_HEIGHT: f32 = 26.0;
const STEP_BUTTON_WIDTH: f32 = 26.0;
const RESET_BUTTON_WIDTH: f32 = 48.0;
/// Wide enough for the values steppers show, so the buttons stay put as
/// the value changes.
const STEPPER_VALUE_MIN_WIDTH: f32 = 64.0;
/// Above every other UI.
const MENU_Z_INDEX: i32 = 100;
const TEXT_INK: MenuInk = MenuInk::PRIMARY;
const VALUE_INK: MenuInk = MenuInk::Readout;
const INFO_LABEL_INK: MenuInk = MenuInk::SECONDARY;
const DISABLED_INK: MenuInk = MenuInk::Label(LabelInk::Disabled);
/// A toggle item's switch, smaller than a menu's.
const ITEM_TOGGLE_SIZE: Vec2 = Vec2::new(30.0, 16.0);

/// What a menu shows.
#[derive(Clone, Debug, PartialEq)]
pub struct ContextMenuModel<C> {
    pub title: String,
    pub sections: Vec<ContextMenuSection<C>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ContextMenuSection<C> {
    pub heading: Option<String>,
    pub items: Vec<ContextMenuItem<C>>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ContextMenuItem<C> {
    /// Runs `command` and closes the menu.
    Action { label: String, command: C },
    /// A setting shown on or off; clicking runs `command` and keeps the menu
    /// open.
    Toggle { label: String, on: bool, command: C },
    /// A row showing the current `value` that opens a submenu of
    /// `options`; picking one runs its command and closes the menu.
    Choice {
        label: String,
        value: String,
        options: Vec<ContextMenuOption<C>>,
    },
    /// A value stepped with − and + buttons, with a reset button while
    /// `reset` is offered; every button keeps the menu open.
    Stepper {
        label: String,
        value: String,
        decrease: C,
        increase: C,
        reset: Option<C>,
    },
    /// A read-only fact.
    Info { label: String, value: String },
    /// A sentence that matters as much as the rows to press.
    Note(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct ContextMenuOption<C> {
    pub label: String,
    pub selected: bool,
    /// `None` shows the option dimmed and unpickable.
    pub command: Option<C>,
}

/// The one open menu of command type `C`, and the commands activated since
/// they were last taken.
#[derive(Resource)]
pub struct ContextMenu<C> {
    open: Option<OpenContextMenu<C>>,
    activated: Vec<C>,
    /// Bumped whenever what the widget shows changes.
    revision: u64,
}

struct OpenContextMenu<C> {
    /// Where the pointer opened the menu, in logical window pixels.
    anchor: Vec2,
    /// The menu's top-left once it has been fitted inside the window.
    placed_at: Option<Vec2>,
    model: ContextMenuModel<C>,
    submenu: Option<ItemAddress>,
    /// The open submenu's offset from its row once fitted inside the
    /// window, so a rebuild shows it in place rather than fitting it again.
    submenu_offset: Option<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ItemAddress {
    section: usize,
    item: usize,
}

impl<C> Default for ContextMenu<C> {
    fn default() -> Self {
        Self {
            open: None,
            activated: Vec::new(),
            revision: 0,
        }
    }
}

impl<C: Clone + PartialEq> ContextMenu<C> {
    /// Opens the menu at `anchor` (logical window pixels), replacing any
    /// open one.
    pub fn open(&mut self, anchor: Vec2, model: ContextMenuModel<C>) {
        self.open = Some(OpenContextMenu {
            anchor,
            placed_at: None,
            model,
            submenu: None,
            submenu_offset: None,
        });
        self.revision += 1;
    }

    pub fn close(&mut self) {
        if self.open.take().is_some() {
            self.revision += 1;
        }
    }

    pub fn is_open(&self) -> bool {
        self.open.is_some()
    }

    /// Replaces what the open menu shows, keeping its place and its open
    /// submenu while that is still a choice.
    pub fn update(&mut self, model: ContextMenuModel<C>) {
        let Some(open) = self.open.as_mut() else {
            return;
        };
        if open.model == model {
            return;
        }
        open.model = model;
        if open.submenu.is_some_and(|address| {
            !matches!(
                item_at(&open.model, address),
                Some(ContextMenuItem::Choice { .. })
            )
        }) {
            open.submenu = None;
        }
        self.revision += 1;
    }

    /// The commands activated since the last call, oldest first.
    pub fn take_activated(&mut self) -> Vec<C> {
        std::mem::take(&mut self.activated)
    }

    /// Hands `command` over as if picked from the menu, closing it when
    /// `close`.
    pub fn activate(&mut self, command: C, close: bool) {
        self.activated.push(command);
        if close {
            self.close();
        }
    }

    fn show_submenu(&mut self, submenu: Option<ItemAddress>) {
        let Some(open) = self.open.as_mut() else {
            return;
        };
        if open.submenu != submenu {
            open.submenu = submenu;
            open.submenu_offset = None;
            self.revision += 1;
        }
    }
}

fn item_at<C>(model: &ContextMenuModel<C>, address: ItemAddress) -> Option<&ContextMenuItem<C>> {
    model.sections.get(address.section)?.items.get(address.item)
}

/// Orders a menu's systems: owners apply the activated commands and refresh
/// the model between the two.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContextMenuSystems {
    /// Presses, hovers and dismissals are read.
    Input,
    /// The widget catches up with the menu.
    Render,
}

#[derive(Resource)]
struct ContextMenuPlacement<C> {
    mount_in_discover_world: bool,
    _marker: PhantomData<C>,
}

pub struct ContextMenuPlugin<C> {
    mount_in_discover_world: bool,
    _marker: PhantomData<C>,
}

impl<C> Default for ContextMenuPlugin<C> {
    fn default() -> Self {
        Self {
            mount_in_discover_world: false,
            _marker: PhantomData,
        }
    }
}

impl<C> ContextMenuPlugin<C> {
    /// Mounts this menu onto the offscreen Discover UI surface when in-world
    /// Discover is active (for menus opened inside the Discover panel itself).
    pub fn in_discover_world() -> Self {
        Self {
            mount_in_discover_world: true,
            _marker: PhantomData,
        }
    }
}

impl<C: Clone + PartialEq + Send + Sync + 'static> Plugin for ContextMenuPlugin<C> {
    fn build(&self, app: &mut App) {
        // The pause key closes the menu, read through the bindings.
        app.add_message::<crate::WorldRightClick>()
            .init_resource::<ContextMenu<C>>()
            .insert_resource(ContextMenuPlacement::<C> {
                mount_in_discover_world: self.mount_in_discover_world,
                _marker: PhantomData,
            })
            .init_resource::<ControlBindings>()
            .init_resource::<ControlInputState>()
            .init_resource::<TypingFocus>()
            .configure_sets(
                Update,
                ContextMenuSystems::Input.before(ContextMenuSystems::Render),
            )
            .add_systems(
                PreUpdate,
                capture_pointer_for_context_menu::<C>.after(update_ui_input_capture),
            )
            .add_systems(
                Update,
                (
                    handle_context_menu_input::<C>.in_set(ContextMenuSystems::Input),
                    sync_context_menu_widget::<C>.in_set(ContextMenuSystems::Render),
                ),
            )
            // Fitting reads where layout put each panel on screen.
            .add_systems(
                PostUpdate,
                place_context_menu::<C>
                    .after(UiSystems::Layout)
                    .after(TransformSystems::Propagate),
            );
    }
}

/// Every node of a menu's widget; the pointer over any of them is over the
/// menu.
#[derive(Component)]
struct ContextMenuNode<C>(PhantomData<C>);

impl<C> Default for ContextMenuNode<C> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

/// The widget's outer panel, built for one revision of the menu.
#[derive(Component)]
struct ContextMenuRoot<C> {
    revision: u64,
    marker: PhantomData<C>,
}

/// Marker on every context menu root so the viewer can tell Discover-owned
/// menus apart from main-window menus when routing the in-world UI layer.
#[derive(Component)]
pub struct ContextMenuRootMarker {
    pub in_discover_world: bool,
}

/// A submenu's panel, fitted inside the window like the menu itself.
#[derive(Component)]
struct ContextMenuSubmenu<C>(PhantomData<C>);

/// A row of the main panel; hovering one shows its submenu, if any, and
/// hides any other.
#[derive(Component)]
struct ContextMenuRow<C> {
    submenu: Option<ItemAddress>,
    marker: PhantomData<C>,
}

#[derive(Component)]
struct ContextMenuButton<C> {
    press: ButtonPress<C>,
}

enum ButtonPress<C> {
    Run {
        command: C,
        close: bool,
    },
    /// Shows the row's submenu; hovering already does, so this only
    /// matters without a hover (a touch screen).
    ShowSubmenu(ItemAddress),
    /// An unavailable option.
    Nothing,
}

/// Counts the open menu as a menu that owns world clicks while it is open.
/// Right-drag camera look stays active while the scene is live and dismisses
/// the menu once the look-drag threshold is crossed.
fn capture_pointer_for_context_menu<C: Clone + PartialEq + Send + Sync + 'static>(
    menu: Res<ContextMenu<C>>,
    mut capture: ResMut<UiInputCapture>,
) {
    capture.context_menu_open |= menu.is_open();
}

type RowQuery<'w, 's, C> =
    Query<'w, 's, (&'static Interaction, &'static ContextMenuRow<C>), Changed<Interaction>>;
type ButtonQuery<'w, 's, C> =
    Query<'w, 's, (&'static Interaction, &'static ContextMenuButton<C>), Changed<Interaction>>;

#[allow(clippy::too_many_arguments)]
fn handle_context_menu_input<C: Clone + PartialEq + Send + Sync + 'static>(
    mut menu: ResMut<ContextMenu<C>>,
    input: ControlInput,
    ui_capture: Option<Res<UiInputCapture>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut right_clicks: MessageReader<crate::WorldRightClick>,
    rows: RowQuery<C>,
    buttons: ButtonQuery<C>,
    menu_nodes: Query<&Interaction, With<ContextMenuNode<C>>>,
) {
    let has_right_click = right_clicks.read().count() > 0;
    if !menu.is_open() {
        return;
    }
    if ui_capture
        .as_deref()
        .is_some_and(|capture| capture.look_dragging)
        || input.just_pressed(Action::PauseMenu)
    {
        menu.close();
        return;
    }
    for (interaction, row) in &rows {
        if *interaction != Interaction::None {
            menu.show_submenu(row.submenu);
        }
    }
    for (interaction, button) in &buttons {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match &button.press {
            ButtonPress::Run { command, close } => menu.activate(command.clone(), *close),
            ButtonPress::ShowSubmenu(address) => menu.show_submenu(Some(*address)),
            ButtonPress::Nothing => {}
        }
    }
    // While the scene is live, ignore raw right-button presses (which belong
    // to right-drag camera look) and dismiss on primary/middle press or a
    // classified `WorldRightClick`. Inside a fullscreen modal (such as 2D
    // Discover), `WorldRightClick` is suppressed so any raw button press
    // outside the menu dismisses it.
    let modal_open = ui_capture
        .as_deref()
        .is_some_and(|capture| capture.menu_open);
    let outside_click = if modal_open {
        mouse_buttons.get_just_pressed().next().is_some()
    } else {
        mouse_buttons
            .get_just_pressed()
            .any(|button| *button != MouseButton::Right)
            || has_right_click
    };
    if outside_click
        && menu.is_open()
        && menu_nodes
            .iter()
            .all(|interaction| *interaction == Interaction::None)
    {
        menu.close();
    }
}

fn sync_context_menu_widget<C: Clone + PartialEq + Send + Sync + 'static>(
    mut commands: Commands,
    menu: Res<ContextMenu<C>>,
    placement: Option<Res<ContextMenuPlacement<C>>>,
    pause_menu: Option<Res<crate::PauseMenuState>>,
    in_world: Option<Res<crate::DiscoverInWorld>>,
    roots: Query<(Entity, &ContextMenuRoot<C>)>,
    windows: Query<&Window, With<PrimaryWindow>>,
) {
    let mut current = false;
    for (entity, root) in &roots {
        if root.revision == menu.revision {
            current = true;
        } else {
            commands.entity(entity).despawn();
        }
    }
    if current {
        return;
    }
    let Some(open) = menu.open.as_ref() else {
        return;
    };
    let in_discover_world = placement.is_some_and(|p| p.mount_in_discover_world);
    let active = in_discover_world
        && crate::discover_in_world_active(
            in_world.as_deref(),
            pause_menu
                .as_deref()
                .unwrap_or(&crate::PauseMenuState::default()),
        );
    let size = if active {
        in_world
            .as_deref()
            .map(|world| world.size.as_vec2())
            .unwrap_or(Vec2::new(1640.0, 900.0))
    } else {
        let Some(window) = windows.single().ok() else {
            return;
        };
        window.size()
    };
    let parent = active
        .then(|| in_world.as_deref().and_then(|world| world.root))
        .flatten();
    spawn_menu_widget(
        &mut commands,
        open,
        menu.revision,
        size,
        parent,
        in_discover_world,
    );
}

type SubmenuPlacementQuery<'w, 's, C> = Query<
    'w,
    's,
    (
        &'static ComputedNode,
        &'static GlobalTransform,
        &'static mut Node,
        &'static mut Visibility,
    ),
    (With<ContextMenuSubmenu<C>>, Without<ContextMenuRoot<C>>),
>;

/// Fits the menu, and its open submenu, inside the window once their sizes
/// are known. Each stays hidden until it stands where it will be shown.
fn place_context_menu<C: Clone + PartialEq + Send + Sync + 'static>(
    mut menu: ResMut<ContextMenu<C>>,
    placement: Option<Res<ContextMenuPlacement<C>>>,
    pause_menu: Option<Res<crate::PauseMenuState>>,
    in_world: Option<Res<crate::DiscoverInWorld>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut roots: Query<(&ComputedNode, &mut Node, &mut Visibility), With<ContextMenuRoot<C>>>,
    mut submenus: SubmenuPlacementQuery<C>,
) {
    let active = placement.is_some_and(|p| p.mount_in_discover_world)
        && crate::discover_in_world_active(
            in_world.as_deref(),
            pause_menu
                .as_deref()
                .unwrap_or(&crate::PauseMenuState::default()),
        );
    let window_size = if active {
        in_world
            .as_deref()
            .map(|world| world.size.as_vec2())
            .unwrap_or(Vec2::new(1640.0, 900.0))
    } else {
        let Some(window) = windows.single().ok() else {
            return;
        };
        window.size()
    };
    let Some(open) = menu.open.as_mut() else {
        return;
    };
    for (computed, mut node, mut visibility) in &mut roots {
        let size = computed.size() * computed.inverse_scale_factor();
        if size == Vec2::ZERO {
            continue;
        }
        let limit = (window_size - size - WINDOW_MARGIN).max(Vec2::splat(WINDOW_MARGIN));
        let placed = open.anchor.clamp(Vec2::splat(WINDOW_MARGIN), limit);
        if node.left == Val::Px(placed.x) && node.top == Val::Px(placed.y) {
            open.placed_at = Some(placed);
            visibility.set_if_neq(Visibility::Inherited);
        } else {
            node.left = Val::Px(placed.x);
            node.top = Val::Px(placed.y);
        }
    }
    // A submenu hangs from its row, so only its vertical offset from the
    // row is moved: up when it would run off the bottom, down when off the
    // top.
    for (computed, transform, mut node, mut visibility) in &mut submenus {
        let scale = computed.inverse_scale_factor();
        let height = computed.size().y * scale;
        if height == 0.0 {
            continue;
        }
        let top = transform.translation().y * scale - height * 0.5;
        let lowest_top = (window_size.y - WINDOW_MARGIN - height).max(WINDOW_MARGIN);
        let shift = top.clamp(WINDOW_MARGIN, lowest_top) - top;
        let offset = match node.top {
            Val::Px(offset) => offset,
            _ => 0.0,
        };
        if shift.abs() < 0.5 {
            open.submenu_offset = Some(offset);
            visibility.set_if_neq(Visibility::Inherited);
        } else {
            node.top = Val::Px(offset + shift);
        }
    }
}

fn spawn_menu_widget<C: Clone + PartialEq + Send + Sync + 'static>(
    commands: &mut Commands,
    open: &OpenContextMenu<C>,
    revision: u64,
    window_size: Vec2,
    parent: Option<Entity>,
    in_discover_world: bool,
) {
    let (position, visibility) = match open.placed_at {
        Some(placed) => (placed, Visibility::Inherited),
        None => (open.anchor, Visibility::Hidden),
    };
    // Submenus open toward the side with room for them.
    let submenu_placement = SubmenuPlacement {
        open_left: position.x + MENU_WIDTH + SUBMENU_WIDTH > window_size.x,
        fitted_offset: open.submenu_offset,
    };
    let root = commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(position.x),
                top: Val::Px(position.y),
                width: Val::Px(MENU_WIDTH),
                ..panel_node()
            },
            Chassis::floating(),
            floating_drop_shadow(),
            GlobalZIndex(MENU_Z_INDEX),
            visibility,
            Interaction::default(),
            FocusPolicy::Block,
            ContextMenuNode::<C>::default(),
            ContextMenuRoot::<C> {
                revision,
                marker: PhantomData,
            },
            ContextMenuRootMarker { in_discover_world },
        ))
        .id();
    if let Some(parent) = parent {
        commands.entity(root).insert(ChildOf(parent));
    }
    commands.entity(root).with_children(|panel| {
        panel
            .spawn(Node {
                width: Val::Percent(100.0),
                padding: UiRect::new(Val::Px(8.0), Val::Px(4.0), Val::Px(2.0), Val::Px(4.0)),
                align_items: AlignItems::Center,
                column_gap: Val::Px(10.0),
                overflow: Overflow::clip_x(),
                ..default()
            })
            .with_children(|title| {
                title.spawn((
                    Text::new(crate::truncate_middle_label(
                        &open.model.title,
                        MENU_TITLE_MAX_CHARS,
                    )),
                    MenuText::new(TextRole::Control, TEXT_INK),
                    Node {
                        flex_shrink: 0.0,
                        ..default()
                    },
                ));
                title.spawn((
                    Node {
                        flex_grow: 1.0,
                        height: Val::Px(10.0),
                        ..default()
                    },
                    GrilleSlot { edge_fade: 0.2 },
                ));
            });
        for (section_index, section) in open.model.sections.iter().enumerate() {
            if let Some(heading) = &section.heading {
                panel.spawn((
                    EngravedLabel::new(heading.as_str()).with_ink(LabelInk::Header),
                    Node {
                        padding: UiRect::new(
                            Val::Px(8.0),
                            Val::Px(8.0),
                            Val::Px(8.0),
                            Val::Px(3.0),
                        ),
                        ..default()
                    },
                ));
            }
            for (item_index, item) in section.items.iter().enumerate() {
                let address = ItemAddress {
                    section: section_index,
                    item: item_index,
                };
                spawn_item(panel, item, address, open.submenu, submenu_placement);
            }
        }
    });
}

/// The node a menu panel and its submenus share.
fn panel_node() -> Node {
    Node {
        flex_direction: FlexDirection::Column,
        padding: UiRect::all(Val::Px(6.0)),
        row_gap: Val::Px(1.0),
        ..default()
    }
}

/// A key a menu row or option is drawn as: flat until hovered, glowing
/// while `selected`.
fn row_key(selected: bool, disabled: bool) -> HudKey {
    HudKey::flat()
        .with_selected(selected)
        .with_disabled(disabled)
}

fn spawn_item<C: Clone + PartialEq + Send + Sync + 'static>(
    panel: &mut ChildSpawnerCommands,
    item: &ContextMenuItem<C>,
    address: ItemAddress,
    open_submenu: Option<ItemAddress>,
    submenu_placement: SubmenuPlacement,
) {
    let row = |submenu: Option<ItemAddress>| {
        (
            Node {
                width: Val::Percent(100.0),
                min_height: Val::Px(ROW_MIN_HEIGHT),
                padding: UiRect::horizontal(Val::Px(8.0)),
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                column_gap: Val::Px(8.0),
                ..default()
            },
            Interaction::default(),
            ContextMenuNode::<C>::default(),
            ContextMenuRow::<C> {
                submenu,
                marker: PhantomData,
            },
        )
    };
    match item {
        ContextMenuItem::Action { label, command } => {
            panel
                .spawn((
                    row(None),
                    Button,
                    row_key(false, false),
                    ContextMenuButton {
                        press: ButtonPress::Run {
                            command: command.clone(),
                            close: true,
                        },
                    },
                ))
                .with_children(|row| spawn_label(row, label, TEXT_INK));
        }
        ContextMenuItem::Toggle { label, on, command } => {
            panel
                .spawn((
                    row(None),
                    Button,
                    row_key(false, false),
                    ContextMenuButton {
                        press: ButtonPress::Run {
                            command: command.clone(),
                            close: false,
                        },
                    },
                ))
                .with_children(|row| {
                    spawn_label(row, label, TEXT_INK);
                    // Shows the setting; the row takes the press.
                    row.spawn((
                        Node {
                            width: Val::Px(ITEM_TOGGLE_SIZE.x),
                            height: Val::Px(ITEM_TOGGLE_SIZE.y),
                            flex_shrink: 0.0,
                            ..default()
                        },
                        HudToggle {
                            on: *on,
                            ..default()
                        },
                    ));
                });
        }
        ContextMenuItem::Choice {
            label,
            value,
            options,
        } => {
            let submenu_open = open_submenu == Some(address);
            panel
                .spawn((
                    row(Some(address)),
                    Button,
                    row_key(submenu_open, false),
                    ContextMenuButton::<C> {
                        press: ButtonPress::ShowSubmenu(address),
                    },
                ))
                .with_children(|row| {
                    spawn_label(row, label, TEXT_INK);
                    spawn_label(row, &format!("{value}  \u{203a}"), VALUE_INK);
                    if submenu_open {
                        spawn_submenu(row, options, submenu_placement);
                    }
                });
        }
        ContextMenuItem::Stepper {
            label,
            value,
            decrease,
            increase,
            reset,
        } => {
            panel.spawn(row(None)).with_children(|row| {
                spawn_label(row, label, TEXT_INK);
                row.spawn(Node {
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(4.0),
                    ..default()
                })
                .with_children(|steps| {
                    if let Some(reset) = reset {
                        spawn_step_button(steps, "Reset", reset, RESET_BUTTON_WIDTH);
                    }
                    spawn_step_button(steps, "\u{2212}", decrease, STEP_BUTTON_WIDTH);
                    steps
                        .spawn(Node {
                            min_width: Val::Px(STEPPER_VALUE_MIN_WIDTH),
                            justify_content: JustifyContent::Center,
                            ..default()
                        })
                        .with_children(|value_box| spawn_label(value_box, value, VALUE_INK));
                    spawn_step_button(steps, "+", increase, STEP_BUTTON_WIDTH);
                });
            });
        }
        ContextMenuItem::Note(text) => {
            panel
                .spawn(row(None))
                .with_children(|row| spawn_label(row, text, TEXT_INK));
        }
        ContextMenuItem::Info { label, value } => {
            panel.spawn(row(None)).with_children(|row| {
                spawn_label(row, label, INFO_LABEL_INK);
                row.spawn((
                    Text::new(value.clone()),
                    MenuText::new(TextRole::Mono, VALUE_INK),
                    TextLayout::new_with_justify(Justify::Right),
                    Node {
                        max_width: Val::Px(MENU_WIDTH * 0.62),
                        ..default()
                    },
                ));
            });
        }
    }
}

/// Where an open submenu goes: to the side of its row with room for it,
/// and, once fitted inside the window, at the offset it was fitted to.
#[derive(Clone, Copy)]
struct SubmenuPlacement {
    open_left: bool,
    fitted_offset: Option<f32>,
}

fn spawn_submenu<C: Clone + PartialEq + Send + Sync + 'static>(
    row: &mut ChildSpawnerCommands,
    options: &[ContextMenuOption<C>],
    placement: SubmenuPlacement,
) {
    let (left, right) = if placement.open_left {
        (Val::Auto, Val::Percent(100.0))
    } else {
        (Val::Percent(100.0), Val::Auto)
    };
    row.spawn((
        Node {
            position_type: PositionType::Absolute,
            left,
            right,
            top: Val::Px(placement.fitted_offset.unwrap_or(0.0)),
            width: Val::Px(SUBMENU_WIDTH),
            ..panel_node()
        },
        Chassis::floating(),
        floating_drop_shadow(),
        // Shown once fitted inside the window.
        if placement.fitted_offset.is_some() {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        },
        Interaction::default(),
        FocusPolicy::Block,
        ContextMenuNode::<C>::default(),
        ContextMenuSubmenu::<C>(PhantomData),
    ))
    .with_children(|submenu| {
        for option in options {
            let (press, ink) = match &option.command {
                Some(command) => (
                    ButtonPress::Run {
                        command: command.clone(),
                        close: true,
                    },
                    TEXT_INK,
                ),
                None => (ButtonPress::Nothing, DISABLED_INK),
            };
            let disabled = matches!(press, ButtonPress::Nothing);
            submenu
                .spawn((
                    Button,
                    Node {
                        width: Val::Percent(100.0),
                        min_height: Val::Px(ROW_MIN_HEIGHT),
                        padding: UiRect::horizontal(Val::Px(10.0)),
                        align_items: AlignItems::Center,
                        ..default()
                    },
                    row_key(option.selected, disabled),
                    ContextMenuNode::<C>::default(),
                    ContextMenuButton { press },
                ))
                .with_children(|button| spawn_label(button, &option.label, ink));
        }
    });
}

fn spawn_step_button<C: Clone + PartialEq + Send + Sync + 'static>(
    parent: &mut ChildSpawnerCommands,
    label: &str,
    command: &C,
    width: f32,
) {
    parent
        .spawn((
            Button,
            Node {
                width: Val::Px(width),
                height: Val::Px(SMALL_KEY_HEIGHT - 2.0),
                padding: UiRect::ZERO,
                ..key_node()
            },
            HudKey::raised(),
            ContextMenuNode::<C>::default(),
            ContextMenuButton {
                press: ButtonPress::Run {
                    command: command.clone(),
                    close: false,
                },
            },
        ))
        .with_child((Text::new(label), HudKeyLabel));
}

fn spawn_label(parent: &mut ChildSpawnerCommands, label: &str, ink: MenuInk) {
    parent.spawn((Text::new(label), MenuText::body(ink)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq)]
    enum Command {
        Loop,
        Speed(u8),
    }

    fn model(speed_value: &str) -> ContextMenuModel<Command> {
        ContextMenuModel {
            title: "clip.mp4".to_owned(),
            sections: vec![ContextMenuSection {
                heading: None,
                items: vec![
                    ContextMenuItem::Toggle {
                        label: "Loop".to_owned(),
                        on: true,
                        command: Command::Loop,
                    },
                    ContextMenuItem::Choice {
                        label: "Speed".to_owned(),
                        value: speed_value.to_owned(),
                        options: vec![ContextMenuOption {
                            label: "2x".to_owned(),
                            selected: false,
                            command: Some(Command::Speed(2)),
                        }],
                    },
                ],
            }],
        }
    }

    const SPEED: ItemAddress = ItemAddress {
        section: 0,
        item: 1,
    };

    #[test]
    fn an_unchanged_model_leaves_the_widget_alone() {
        let mut menu = ContextMenu::default();
        menu.open(Vec2::ZERO, model("1x"));
        let revision = menu.revision;
        menu.update(model("1x"));
        assert_eq!(menu.revision, revision);
        menu.update(model("2x"));
        assert!(menu.revision > revision);
    }

    #[test]
    fn a_submenu_stays_open_across_updates_while_it_is_a_choice() {
        let mut menu = ContextMenu::default();
        menu.open(Vec2::ZERO, model("1x"));
        menu.show_submenu(Some(SPEED));
        menu.update(model("2x"));
        assert_eq!(menu.open.as_ref().expect("open").submenu, Some(SPEED));

        let mut shorter = model("1x");
        shorter.sections[0].items.pop();
        menu.update(shorter);
        assert_eq!(menu.open.as_ref().expect("open").submenu, None);
    }

    #[test]
    fn activating_hands_the_command_over_and_closes_only_when_asked() {
        let mut menu = ContextMenu::default();
        menu.open(Vec2::ZERO, model("1x"));
        menu.activate(Command::Loop, false);
        assert!(menu.is_open());
        menu.activate(Command::Speed(2), true);
        assert!(!menu.is_open());
        assert_eq!(menu.take_activated(), [Command::Loop, Command::Speed(2)]);
        assert!(menu.take_activated().is_empty());
    }

    #[test]
    fn long_menu_title_is_truncated_and_clipped_without_clipping_root_submenus() {
        let mut world = World::new();
        let mut long_model = model("1x");
        long_model.title =
            "01a32b3f4cb9b492c8a4945a24c1138335239a3155f6ebb5d4bacba1e5d5b3ca.png".to_owned();
        let open = OpenContextMenu {
            anchor: Vec2::ZERO,
            placed_at: Some(Vec2::ZERO),
            model: long_model,
            submenu: None,
            submenu_offset: None,
        };
        {
            let mut commands = world.commands();
            spawn_menu_widget(
                &mut commands,
                &open,
                1,
                Vec2::new(1920.0, 1080.0),
                None,
                false,
            );
        }
        world.flush();

        let mut roots = world.query::<(&Node, &Children, &ContextMenuRoot<Command>)>();
        let (root_node, root_children, _) = roots.single(&world).expect("context menu root");
        assert_eq!(root_node.overflow, Overflow::DEFAULT);

        let title_box = root_children[0];
        let title_node = world.get::<Node>(title_box).expect("title box node");
        assert_eq!(title_node.overflow, Overflow::clip_x());
        let title_child = world.get::<Children>(title_box).expect("title text")[0];
        let title_text = world.get::<Text>(title_child).expect("title text");
        assert_eq!(title_text.0.chars().count(), MENU_TITLE_MAX_CHARS);
        assert!(title_text.0.ends_with(".png"));
    }

    #[test]
    fn only_discover_scoped_context_menus_mount_onto_offscreen_discover_root() {
        #[derive(Clone, Debug, PartialEq)]
        enum SceneCommand {
            Inspect,
        }

        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            bevy::input::InputPlugin,
            ContextMenuPlugin::<SceneCommand>::default(),
            ContextMenuPlugin::<Command>::in_discover_world(),
        ))
        .init_resource::<crate::UiInputCapture>()
        .init_resource::<crate::PauseMenuState>()
        .init_resource::<crate::DiscoverInWorld>();

        let discover_root = app.world_mut().spawn_empty().id();
        app.world_mut().spawn((Window::default(), PrimaryWindow));
        {
            let mut pause = app.world_mut().resource_mut::<crate::PauseMenuState>();
            pause.open_discovery();
            let mut world = app.world_mut().resource_mut::<crate::DiscoverInWorld>();
            world.enabled = true;
            world.root = Some(discover_root);
            world.size = UVec2::new(1600, 900);
        }
        app.world_mut()
            .resource_mut::<ContextMenu<SceneCommand>>()
            .open(
                Vec2::new(40.0, 40.0),
                ContextMenuModel {
                    title: "Scene".into(),
                    sections: vec![ContextMenuSection {
                        heading: None,
                        items: vec![ContextMenuItem::Toggle {
                            label: "Inspect".into(),
                            on: false,
                            command: SceneCommand::Inspect,
                        }],
                    }],
                },
            );
        app.world_mut()
            .resource_mut::<ContextMenu<Command>>()
            .open(Vec2::new(40.0, 40.0), model("1x"));
        app.update();

        let scene_root = {
            let world = app.world_mut();
            let mut q = world.query_filtered::<(Entity, &ContextMenuRootMarker, Option<&ChildOf>), With<ContextMenuRoot<SceneCommand>>>();
            let (entity, marker, parent) = q.single(world).expect("scene menu spawned");
            assert!(!marker.in_discover_world);
            assert!(
                parent.is_none(),
                "scene context menu must stay on the main window, not DiscoverUiRoot"
            );
            entity
        };
        let discover_menu = {
            let world = app.world_mut();
            let mut q = world.query_filtered::<(Entity, &ContextMenuRootMarker, Option<&ChildOf>), With<ContextMenuRoot<Command>>>();
            let (entity, marker, parent) = q.single(world).expect("discover menu spawned");
            assert!(marker.in_discover_world);
            assert_eq!(
                parent.map(ChildOf::parent),
                Some(discover_root),
                "Discover context menu mounts onto DiscoverUiRoot"
            );
            entity
        };
        assert_ne!(scene_root, discover_menu);
    }

    #[test]
    fn secondary_click_outside_context_menu_dismisses_in_2d_modal_mode() {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            bevy::input::InputPlugin,
            ContextMenuPlugin::<Command>::default(),
        ))
        .init_resource::<crate::ControlBindings>()
        .init_resource::<crate::ControlInputState>()
        .init_resource::<crate::TypingFocus>()
        .insert_resource(crate::UiInputCapture {
            menu_open: true,
            ..default()
        });
        let window = app
            .world_mut()
            .spawn((Window::default(), PrimaryWindow))
            .id();

        app.world_mut()
            .resource_mut::<ContextMenu<Command>>()
            .open(Vec2::new(40.0, 40.0), model("1x"));
        app.update();
        assert!(app.world().resource::<ContextMenu<Command>>().is_open());

        app.world_mut()
            .write_message(bevy::input::mouse::MouseButtonInput {
                button: MouseButton::Right,
                state: bevy::input::ButtonState::Pressed,
                window,
            });
        app.update();
        assert!(
            !app.world().resource::<ContextMenu<Command>>().is_open(),
            "right-clicking outside a tile context menu in 2D Discover must still dismiss it"
        );
    }
}
