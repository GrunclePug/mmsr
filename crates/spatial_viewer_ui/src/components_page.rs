//! The Components screen of the pause menu: the optional programs the viewer
//! uses, what each is needed for, and the exact command that would install a
//! missing one. The viewer owns the list and everything it runs; this screen
//! draws [`ComponentsPage`] and passes the keys pressed back.

use std::time::Duration;

use bevy::ecs::entity::EntityHashMap;
use bevy::prelude::*;
use bevy::text::LineBreak;

use crate::hud_style::{Chassis, HudAccent, HudKey, TextRole};
use crate::menu_style::{
    key_node, menu_chassis, spawn_key, spawn_key_row, spawn_menu_body, spawn_menu_head,
    spawn_menu_text, spawn_tray, KeyRow, MenuInk, MenuText, SMALL_KEY_HEIGHT,
};
use crate::{
    display_if, set_button_color, set_disabled_switch, set_field, set_text_if_neq, ButtonFace,
    PauseMenuState, PauseScreen, UiPanelQuery, ViewerUiButton, ViewerUiPanel, ViewerUiText,
};

/// Rows the screen has room for.
pub const COMPONENT_ROWS: usize = 6;
/// How long a key of a row must have stood where it is, for the same command,
/// before a press on it counts. A click that was meant for the scene, or for
/// what was there before, then starts nothing.
const SETTLED: Duration = Duration::from_secs(1);
/// What one frame adds to that at most. The user saw nothing new during a slow
/// one, however long it took.
const LONGEST_FRAME: Duration = Duration::from_millis(100);

/// What the screen shows, and the keys pressed on it.
#[derive(Resource, Default)]
pub struct ComponentsPage {
    /// The line above the rows.
    pub intro: String,
    pub rows: Vec<ComponentRow>,
    requests: Vec<ComponentsRequest>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ComponentRow {
    /// What a request names the component by.
    pub id: &'static str,
    pub name: String,
    pub status: String,
    pub status_ink: MenuInk,
    pub used_for: String,
    /// What installing it does, costs or needs.
    pub about: String,
    /// The command as it would run or be typed.
    pub command: String,
    /// How the last thing done went, or what to do first.
    pub note: String,
    pub note_ink: MenuInk,
    /// What an installer said.
    pub output: String,
    /// The keys, with their labels.
    pub actions: Vec<(ComponentAction, String)>,
}

impl ComponentRow {
    fn label(&self, action: ComponentAction) -> Option<&String> {
        let mut actions = self.actions.iter();
        actions.find_map(|(offered, label)| (*offered == action).then_some(label))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComponentAction {
    Install,
    /// Has the plugin that needs the component start it.
    SetUp,
    /// Opens the page of the program that installs.
    GetTool,
    CopyCommand,
    OpenPage,
    NotNow,
}

impl ComponentAction {
    /// In the order of their keys.
    const ALL: [Self; 6] = [
        Self::Install,
        Self::SetUp,
        Self::GetTool,
        Self::CopyCommand,
        Self::OpenPage,
        Self::NotNow,
    ];

    /// Whether it is the next step of its row. A row offers one such at most.
    fn is_main(self) -> bool {
        matches!(self, Self::Install | Self::SetUp | Self::GetTool)
    }
}

/// A key press the viewer has to act on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComponentsRequest {
    CheckAgain,
    Row(&'static str, ComponentAction),
}

impl ComponentsPage {
    pub fn take_requests(&mut self) -> Vec<ComponentsRequest> {
        std::mem::take(&mut self.requests)
    }
}

/// A key of the Components screen, or the one in Settings that opens it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComponentsKey {
    Open,
    CheckAgain,
    Row(usize, ComponentAction),
}

/// A text of the Components screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComponentsReadout {
    Intro,
    Name(usize),
    Status(usize),
    UsedFor(usize),
    About(usize),
    Command(usize),
    Note(usize),
    Output(usize),
    Key(usize, ComponentAction),
}

/// A node of the Components screen that hides while it has nothing to show.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComponentsPart {
    Row(usize),
    Command(usize),
}

pub struct ComponentsPagePlugin;

impl Plugin for ComponentsPagePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ComponentsPage>().add_systems(
            Update,
            (
                handle_components_keys.after(crate::handle_pause_menu_buttons),
                draw_components_page.after(crate::update_pause_panels),
            )
                .chain(),
        );
    }
}

fn readout(readout: ComponentsReadout) -> ViewerUiText {
    ViewerUiText::Components(readout)
}

fn part(part: ComponentsPart) -> ViewerUiPanel {
    ViewerUiPanel::Components(part)
}

pub(crate) fn spawn_components_tray(settings: &mut ChildSpawnerCommands) {
    spawn_tray(settings, Some("Components")).with_children(|tray| {
        spawn_key_row(
            tray,
            &[(
                ViewerUiButton::Components(ComponentsKey::Open),
                "Show components",
            )],
            KeyRow::Raised,
        );
    });
}

pub(crate) fn spawn_components_screen(overlay: &mut ChildSpawnerCommands) {
    overlay
        .spawn(menu_chassis(ViewerUiPanel::PauseComponents, 640.0))
        .with_children(|screen| {
            spawn_menu_head(screen, "Components", &[]);
            spawn_menu_body(screen, PauseScreen::Components, |body| {
                spawn_menu_text(body, readout(ComponentsReadout::Intro), MenuInk::SECONDARY);
                body.spawn(Node {
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(6.0),
                    ..default()
                })
                .with_children(|rows| {
                    for row in 0..COMPONENT_ROWS {
                        spawn_component_row(rows, row);
                    }
                });
            });
            spawn_key_row(
                screen,
                &[
                    (ViewerUiButton::PauseBack, "Back"),
                    (
                        ViewerUiButton::Components(ComponentsKey::CheckAgain),
                        "Check again",
                    ),
                ],
                KeyRow::Raised,
            );
        });
}

/// One component: its name and status, what it is for, the command an
/// install runs, how that goes, and its keys.
fn spawn_component_row(parent: &mut ChildSpawnerCommands, row: usize) {
    parent
        .spawn((
            Node {
                display: Display::None,
                width: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(6.0),
                padding: UiRect::axes(Val::Px(12.0), Val::Px(10.0)),
                ..default()
            },
            Chassis::well(),
            part(ComponentsPart::Row(row)),
        ))
        .with_children(|card| {
            card.spawn(Node {
                width: Val::Percent(100.0),
                align_items: AlignItems::Center,
                justify_content: JustifyContent::SpaceBetween,
                column_gap: Val::Px(8.0),
                ..default()
            })
            .with_children(|head| {
                head.spawn((
                    Text::default(),
                    MenuText::body(MenuInk::PRIMARY),
                    readout(ComponentsReadout::Name(row)),
                ));
                head.spawn((
                    Text::default(),
                    MenuText::body(MenuInk::MUTED),
                    readout(ComponentsReadout::Status(row)),
                ));
            });
            let text = |kind, ink| {
                (
                    Text::default(),
                    MenuText::body(ink),
                    TextLayout::new_with_linebreak(LineBreak::WordOrCharacter),
                    Node {
                        max_width: Val::Percent(100.0),
                        ..default()
                    },
                    readout(kind),
                )
            };
            card.spawn(text(ComponentsReadout::UsedFor(row), MenuInk::SECONDARY));
            card.spawn(text(ComponentsReadout::About(row), MenuInk::MUTED));
            card.spawn((
                Node {
                    display: Display::None,
                    width: Val::Percent(100.0),
                    padding: UiRect::axes(Val::Px(8.0), Val::Px(6.0)),
                    ..default()
                },
                Chassis::tray(),
                part(ComponentsPart::Command(row)),
            ))
            .with_child((
                Text::default(),
                MenuText::new(TextRole::Mono, MenuInk::PRIMARY),
                TextLayout::new_with_linebreak(LineBreak::WordOrCharacter),
                Node {
                    min_width: Val::Px(0.0),
                    max_width: Val::Percent(100.0),
                    ..default()
                },
                readout(ComponentsReadout::Command(row)),
            ));
            card.spawn(text(ComponentsReadout::Note(row), MenuInk::Info));
            card.spawn(text(ComponentsReadout::Output(row), MenuInk::MUTED));
            card.spawn(Node {
                width: Val::Percent(100.0),
                flex_wrap: FlexWrap::Wrap,
                column_gap: Val::Px(6.0),
                row_gap: Val::Px(6.0),
                ..default()
            })
            .with_children(|keys| {
                for action in ComponentAction::ALL {
                    spawn_key(
                        keys,
                        // As Discover's main keys look.
                        HudKey::raised()
                            .with_accent(HudAccent::Search)
                            .with_selected(action.is_main()),
                        Node {
                            display: Display::None,
                            min_width: Val::Px(88.0),
                            height: Val::Px(SMALL_KEY_HEIGHT),
                            flex_shrink: 0.0,
                            ..key_node()
                        },
                        ViewerUiButton::Components(ComponentsKey::Row(row, action)),
                        (
                            Text::default(),
                            readout(ComponentsReadout::Key(row, action)),
                        ),
                    );
                }
            });
        });
}

/// What a key of a row is for and where it stands, for how long it was drawn
/// there, and whether a press that counts began on it.
#[derive(Default)]
struct Standing {
    shown: Option<(Vec2, &'static str, String)>,
    drawn_for: Duration,
    is_pressed: bool,
}

/// The keys of the rows act when they are let go. They are dimmed until a press
/// on them counts.
#[allow(clippy::type_complexity)]
fn handle_components_keys(
    time: Res<Time<Real>>,
    mut menu: ResMut<PauseMenuState>,
    mut page: ResMut<ComponentsPage>,
    mut keys: Query<
        (
            Entity,
            &ViewerUiButton,
            Ref<Interaction>,
            &UiGlobalTransform,
            ButtonFace,
        ),
        With<Button>,
    >,
    mut standing: Local<EntityHashMap<Standing>>,
) {
    let is_open = menu.paused && menu.screen == PauseScreen::Components;
    for (entity, button, interaction, place, face) in &mut keys {
        let ViewerUiButton::Components(key) = *button else {
            continue;
        };
        let is_press = interaction.is_changed() && *interaction == Interaction::Pressed;
        let ComponentsKey::Row(row, action) = key else {
            if is_press && key == ComponentsKey::Open {
                menu.open_components(false);
            } else if is_press {
                page.requests.push(ComponentsRequest::CheckAgain);
            }
            set_button_color(face, false, &interaction);
            continue;
        };
        let row = page
            .rows
            .get(row)
            .filter(|row| is_open && row.label(action).is_some());
        let shown = row.map(|row| (place.translation, row.id, row.command.clone()));
        let key = standing.entry(entity).or_default();
        if key.shown != shown {
            *key = Standing { shown, ..default() };
        } else {
            key.drawn_for += time.delta().min(LONGEST_FRAME);
        }
        let is_settled = key.drawn_for >= SETTLED;
        if is_press {
            key.is_pressed = is_settled;
        } else if *interaction != Interaction::Pressed && std::mem::take(&mut key.is_pressed) {
            // Let go elsewhere, it is no longer under the pointer.
            let shown = key.shown.as_ref();
            if let Some((_, id, _)) = shown.filter(|_| *interaction == Interaction::Hovered) {
                page.requests.push(ComponentsRequest::Row(id, action));
            }
        }
        if is_settled {
            set_button_color(face, action.is_main(), &interaction);
        } else {
            set_disabled_switch(face, action.is_main());
        }
    }
}

type ComponentTexts<'w, 's> = Query<
    'w,
    's,
    (
        &'static mut Text,
        &'static mut MenuText,
        &'static mut Node,
        &'static ViewerUiText,
    ),
    (Without<ViewerUiPanel>, Without<ViewerUiButton>),
>;

/// Draws the page. A text with nothing to say takes no room.
fn draw_components_page(
    menu: Res<PauseMenuState>,
    page: Res<ComponentsPage>,
    added: Query<(), Added<ViewerUiPanel>>,
    mut texts: ComponentTexts,
    mut labels: Query<(&mut Text, &ViewerUiText), Without<MenuText>>,
    mut panels: UiPanelQuery,
    mut keys: Query<(&mut Node, &ViewerUiButton), Without<ViewerUiPanel>>,
) {
    if !menu.is_changed() && !page.is_changed() && added.is_empty() {
        return;
    }
    let row = |index: usize| page.rows.get(index);
    for (mut text, mut style, mut node, kind) in &mut texts {
        let ViewerUiText::Components(kind) = *kind else {
            continue;
        };
        let value = match kind {
            ComponentsReadout::Intro => Some(&page.intro),
            ComponentsReadout::Name(index) => row(index).map(|row| &row.name),
            ComponentsReadout::Status(index) => row(index).map(|row| &row.status),
            ComponentsReadout::UsedFor(index) => row(index).map(|row| &row.used_for),
            ComponentsReadout::About(index) => row(index).map(|row| &row.about),
            ComponentsReadout::Command(index) => row(index).map(|row| &row.command),
            ComponentsReadout::Note(index) => row(index).map(|row| &row.note),
            ComponentsReadout::Output(index) => row(index).map(|row| &row.output),
            ComponentsReadout::Key(..) => continue,
        };
        let value = value.map_or("", String::as_str);
        set_text_if_neq(&mut text, value);
        let display = display_if(!value.is_empty());
        set_field(&mut node, |node| &mut node.display, display);
        let ink = match kind {
            ComponentsReadout::Status(index) => row(index).map(|row| row.status_ink),
            ComponentsReadout::Note(index) => row(index).map(|row| row.note_ink),
            _ => None,
        };
        let next = MenuText {
            ink: ink.or(style.ink),
            ..*style
        };
        style.set_if_neq(next);
    }
    for (mut text, kind) in &mut labels {
        if let ViewerUiText::Components(ComponentsReadout::Key(index, action)) = *kind {
            let label = row(index).and_then(|row| row.label(action));
            set_text_if_neq(&mut text, label.map_or("", String::as_str));
        }
    }
    for (mut node, panel) in &mut panels {
        let shown = match *panel {
            ViewerUiPanel::PauseComponents => menu.paused && menu.screen == PauseScreen::Components,
            ViewerUiPanel::Components(ComponentsPart::Row(index)) => row(index).is_some(),
            ViewerUiPanel::Components(ComponentsPart::Command(index)) => {
                row(index).is_some_and(|row| !row.command.is_empty())
            }
            _ => continue,
        };
        set_field(&mut node, |node| &mut node.display, display_if(shown));
    }
    for (mut node, button) in &mut keys {
        if let ViewerUiButton::Components(ComponentsKey::Row(index, action)) = *button {
            let is_offered = row(index).is_some_and(|row| row.label(action).is_some());
            set_field(&mut node, |node| &mut node.display, display_if(is_offered));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ComponentAction::{Install, NotNow, OpenPage};

    const INSTALL: ComponentsKey = ComponentsKey::Row(0, Install);

    fn row(actions: &[ComponentAction]) -> ComponentRow {
        ComponentRow {
            id: "tool",
            name: "Tool".to_owned(),
            status: "Not installed".to_owned(),
            status_ink: MenuInk::Warning,
            used_for: "Used for features such as tests.".to_owned(),
            about: String::new(),
            command: "installer tool".to_owned(),
            note: String::new(),
            note_ink: MenuInk::Info,
            output: String::new(),
            actions: actions
                .iter()
                .map(|&action| (action, format!("{action:?}")))
                .collect(),
        }
    }

    /// An open screen that offers `actions`, `seconds` after it opened.
    fn open_page(actions: &[ComponentAction], seconds: f32) -> App {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, ComponentsPagePlugin))
            .insert_resource(PauseMenuState::default());
        app.world_mut()
            .commands()
            .spawn(Node::default())
            .with_children(spawn_components_screen);
        app.world_mut().flush();
        app.world_mut().resource_mut::<ComponentsPage>().rows = vec![row(actions)];
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_components(true);
        frame(&mut app, 0.0);
        wait(&mut app, seconds);
        app
    }

    fn frame(app: &mut App, seconds: f32) {
        app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            Duration::from_secs_f32(seconds),
        ));
        app.update();
    }

    /// Frames of 50 ms for `seconds`.
    fn wait(app: &mut App, seconds: f32) {
        for _ in 0..(seconds * 20.0).round() as usize {
            frame(app, 0.05);
        }
    }

    /// The pointer's effect on `key`, a frame later.
    fn point(app: &mut App, key: ComponentsKey, interaction: Interaction) -> Entity {
        let world = app.world_mut();
        let button = world
            .query::<(Entity, &ViewerUiButton)>()
            .iter(world)
            .find_map(|(entity, button)| {
                matches!(button, ViewerUiButton::Components(found) if *found == key)
                    .then_some(entity)
            })
            .expect("the key exists");
        world.entity_mut(button).insert(interaction);
        frame(app, 0.016);
        button
    }

    fn click(app: &mut App, key: ComponentsKey) -> Vec<ComponentsRequest> {
        point(app, key, Interaction::Pressed);
        point(app, key, Interaction::Hovered);
        requests(app)
    }

    fn requests(app: &mut App) -> Vec<ComponentsRequest> {
        let mut page = app.world_mut().resource_mut::<ComponentsPage>();
        page.take_requests()
    }

    #[test]
    fn a_row_offers_only_its_own_actions() {
        let mut app = open_page(&[Install, NotNow], 2.0);
        let world = app.world_mut();
        let offered: Vec<_> = world
            .query::<(&Node, &ViewerUiButton)>()
            .iter(world)
            .filter(|(node, _)| node.display != Display::None)
            .filter_map(|(_, button)| match button {
                ViewerUiButton::Components(ComponentsKey::Row(row, action)) => {
                    Some((*row, *action))
                }
                _ => None,
            })
            .collect();
        assert_eq!(offered, [(0, Install), (0, NotNow)]);

        assert_eq!(
            click(&mut app, INSTALL),
            [ComponentsRequest::Row("tool", Install)]
        );
        for absent in [
            ComponentsKey::Row(0, OpenPage),
            ComponentsKey::Row(1, Install),
        ] {
            assert_eq!(click(&mut app, absent), []);
        }
        assert_eq!(
            click(&mut app, ComponentsKey::CheckAgain),
            [ComponentsRequest::CheckAgain]
        );
    }

    #[test]
    fn a_press_counts_only_on_a_key_that_has_stood_there() {
        // One meant for the scene, as the screen opens. Letting go later does
        // not make it count.
        let mut app = open_page(&[Install], 0.0);
        point(&mut app, INSTALL, Interaction::Pressed);
        wait(&mut app, 2.0);
        point(&mut app, INSTALL, Interaction::Hovered);
        assert_eq!(requests(&mut app), []);

        // It acts on being let go, over the same key.
        point(&mut app, INSTALL, Interaction::Pressed);
        assert_eq!(requests(&mut app), []);
        point(&mut app, INSTALL, Interaction::None);
        point(&mut app, INSTALL, Interaction::Hovered);
        assert_eq!(requests(&mut app), []);
        let installs = [ComponentsRequest::Row("tool", Install)];
        assert_eq!(click(&mut app, INSTALL), installs);

        // A slow frame is not a second of standing there.
        let mut app = open_page(&[Install], 0.5);
        frame(&mut app, 5.0);
        assert_eq!(click(&mut app, INSTALL), []);
        wait(&mut app, 0.5);
        assert_eq!(click(&mut app, INSTALL), installs);

        // Another command, or another place, and it has to stand again.
        for moves in [false, true] {
            let key = point(&mut app, INSTALL, Interaction::Pressed);
            if moves {
                let place = UiGlobalTransform::from_xy(0.0, 40.0);
                app.world_mut().entity_mut(key).insert(place);
            } else {
                let mut page = app.world_mut().resource_mut::<ComponentsPage>();
                page.rows[0].command = "other tool".to_owned();
            }
            point(&mut app, INSTALL, Interaction::Hovered);
            assert_eq!(requests(&mut app), [], "changed under a press");
            assert_eq!(click(&mut app, INSTALL), [], "changed just before one");
            wait(&mut app, 2.0);
            assert_eq!(click(&mut app, INSTALL), installs);
        }
    }

    #[test]
    fn leaving_goes_back_to_where_the_screen_was_opened_from() {
        let mut menu = PauseMenuState::default();
        menu.open_components(true);
        assert!(menu.paused);
        menu.escape_pressed();
        assert!(!menu.paused);

        menu.escape_pressed();
        menu.open_components(false);
        menu.escape_pressed();
        assert!(menu.paused && menu.screen == PauseScreen::Settings);
    }
}
