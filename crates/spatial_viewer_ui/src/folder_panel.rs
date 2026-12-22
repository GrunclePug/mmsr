//! The folders pill: how many folders the scene has and how many are open,
//! with buttons that open or close them all at once, and which parts of
//! every folder show.

use bevy::prelude::*;

use crate::hud_chrome::{spawn_hud_key_row, spawn_hud_toggle};
use crate::hud_style::{Chassis, HudKey, HudToggle};
use crate::{
    display_if, expanded_panel, pill_node, set_field, set_text_if_neq, spawn_pill_button,
    ButtonInteractionQuery, UiPanelQuery, UiTextQuery, ViewerUiButton, ViewerUiPanel, ViewerUiText,
};

const COLLAPSED_WIDTH: f32 = 190.0;
const EXPANDED_WIDTH: f32 = 260.0;

/// A button press waiting for the viewer, which owns the folder state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FolderRequest {
    OpenAll,
    CloseAll,
}

/// Which parts of every folder show. With all of them off a folder shows
/// nothing until it is selected or something is dragged over it, and still
/// takes presses where its cube stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FolderDisplay {
    /// Tags (count and name), unless a folder says otherwise.
    pub tags: bool,
    /// The icon that closes an open folder.
    pub close_icons: bool,
    /// The cube's walls.
    pub backgrounds: bool,
}

impl Default for FolderDisplay {
    fn default() -> Self {
        Self {
            tags: true,
            close_icons: true,
            backgrounds: true,
        }
    }
}

/// What the pill shows, published by the viewer, the press it made, and
/// which parts of every folder show.
#[derive(Resource)]
pub struct FolderControls {
    pub folder_count: usize,
    pub open_count: usize,
    pub display: FolderDisplay,
    request: Option<FolderRequest>,
    pub(crate) pill_expanded: bool,
}

impl Default for FolderControls {
    fn default() -> Self {
        Self::with_display(FolderDisplay::default())
    }
}

impl FolderControls {
    pub fn with_display(display: FolderDisplay) -> Self {
        Self {
            folder_count: 0,
            open_count: 0,
            display,
            request: None,
            pill_expanded: false,
        }
    }

    pub fn take_request(&mut self) -> Option<FolderRequest> {
        self.request.take()
    }
}

pub(crate) fn spawn_folder_pill(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn(pill_node(COLLAPSED_WIDTH, ViewerUiPanel::FolderPill))
        .with_children(|pill| {
            spawn_pill_button(
                pill,
                ViewerUiButton::ToggleFolderPill,
                ViewerUiText::FolderSummary,
                13.0,
            );
            pill.spawn(expanded_panel(ViewerUiPanel::FolderExpanded))
                .with_children(|expanded| {
                    spawn_hud_key_row(
                        expanded,
                        &[
                            (ViewerUiButton::OpenAllFolders, "Open all"),
                            (ViewerUiButton::CloseAllFolders, "Close all"),
                        ],
                    );
                    expanded
                        .spawn((
                            Node {
                                padding: UiRect::axes(Val::Px(8.0), Val::Px(4.0)),
                                flex_direction: FlexDirection::Column,
                                ..default()
                            },
                            Chassis::well(),
                        ))
                        .with_children(|display| {
                            spawn_hud_toggle(
                                display,
                                ViewerUiButton::ToggleFolderTags,
                                ViewerUiText::FolderTagsMark,
                                "Show folder tags",
                            );
                            spawn_hud_toggle(
                                display,
                                ViewerUiButton::ToggleFolderCloseIcons,
                                ViewerUiText::FolderCloseIconsMark,
                                "Show minimize icon",
                            );
                            spawn_hud_toggle(
                                display,
                                ViewerUiButton::ToggleFolderBackgrounds,
                                ViewerUiText::FolderBackgroundsMark,
                                "Show background",
                            );
                        });
                });
        });
}

pub fn handle_folder_buttons(
    mut controls: ResMut<FolderControls>,
    interaction_query: ButtonInteractionQuery,
) {
    for (interaction, button) in &interaction_query {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match *button {
            ViewerUiButton::ToggleFolderPill => controls.pill_expanded = !controls.pill_expanded,
            ViewerUiButton::OpenAllFolders if controls.folder_count > 0 => {
                controls.request = Some(FolderRequest::OpenAll);
            }
            ViewerUiButton::CloseAllFolders if controls.folder_count > 0 => {
                controls.request = Some(FolderRequest::CloseAll);
            }
            ViewerUiButton::ToggleFolderTags => {
                controls.display.tags = !controls.display.tags;
            }
            ViewerUiButton::ToggleFolderCloseIcons => {
                controls.display.close_icons = !controls.display.close_icons;
            }
            ViewerUiButton::ToggleFolderBackgrounds => {
                controls.display.backgrounds = !controls.display.backgrounds;
            }
            _ => {}
        }
    }
}

pub fn update_folder_text(
    controls: Res<FolderControls>,
    added: Query<(), Added<ViewerUiText>>,
    mut initialized: Local<bool>,
    mut was_expanded: Local<bool>,
    mut text_query: UiTextQuery,
) {
    if !controls.pill_expanded {
        *was_expanded = false;
        return;
    }
    let just_opened = !*was_expanded;
    if *initialized && !just_opened && !controls.is_changed() && added.is_empty() {
        return;
    }
    *initialized = true;
    *was_expanded = true;

    for (mut text, text_kind) in &mut text_query {
        if matches!(text_kind, ViewerUiText::FolderSummary) {
            set_text_if_neq(
                &mut text,
                folder_summary(controls.folder_count, controls.open_count),
            );
        }
    }
}

pub fn update_folder_panels(
    controls: Res<FolderControls>,
    added: Query<(), Added<ViewerUiPanel>>,
    mut initialized: Local<bool>,
    mut panel_query: UiPanelQuery,
) {
    if *initialized && !controls.is_changed() && added.is_empty() {
        return;
    }
    *initialized = true;

    for (mut node, panel) in &mut panel_query {
        match panel {
            ViewerUiPanel::FolderPill => {
                let width = Val::Px(if controls.pill_expanded {
                    EXPANDED_WIDTH
                } else {
                    COLLAPSED_WIDTH
                });
                set_field(&mut node, |node| &mut node.width, width);
            }
            ViewerUiPanel::FolderExpanded => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(controls.pill_expanded),
                );
            }
            _ => {}
        }
    }
}

pub fn update_folder_button_colors(
    controls: Res<FolderControls>,
    added: Query<(), Added<ViewerUiText>>,
    mut initialized: Local<bool>,
    mut keys: Query<(&ViewerUiButton, &mut HudKey)>,
    mut toggles: Query<(&ViewerUiText, &mut HudToggle)>,
) {
    if *initialized && !controls.is_changed() && added.is_empty() {
        return;
    }
    *initialized = true;

    for (button, key) in &mut keys {
        if matches!(
            button,
            ViewerUiButton::OpenAllFolders | ViewerUiButton::CloseAllFolders
        ) {
            key.map_unchanged(|key| &mut key.disabled)
                .set_if_neq(controls.folder_count == 0);
        }
    }
    for (mark, toggle) in &mut toggles {
        let on = match mark {
            ViewerUiText::FolderTagsMark => controls.display.tags,
            ViewerUiText::FolderCloseIconsMark => controls.display.close_icons,
            ViewerUiText::FolderBackgroundsMark => controls.display.backgrounds,
            _ => continue,
        };
        toggle.map_unchanged(|toggle| &mut toggle.on).set_if_neq(on);
    }
}

fn folder_summary(folder_count: usize, open_count: usize) -> String {
    match (folder_count, open_count) {
        (0, _) => "Folders: none".to_owned(),
        (count, 0) => format!("Folders: {count}"),
        (count, open) => format!("Folders: {open}/{count} open"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_counts_open_folders_only_when_some_are() {
        assert_eq!(folder_summary(0, 0), "Folders: none");
        assert_eq!(folder_summary(12, 0), "Folders: 12");
        assert_eq!(folder_summary(12, 3), "Folders: 3/12 open");
    }

    /// The Open all and Close all keys, and what a press on each asks for,
    /// in a scene with `folder_count` folders.
    fn all_keys(folder_count: usize) -> [(bool, Option<FolderRequest>); 2] {
        [
            ViewerUiButton::OpenAllFolders,
            ViewerUiButton::CloseAllFolders,
        ]
        .map(|button| {
            let mut app = App::new();
            app.insert_resource(FolderControls {
                folder_count,
                ..default()
            })
            .add_systems(
                Update,
                (handle_folder_buttons, update_folder_button_colors).chain(),
            );
            let key = app
                .world_mut()
                .spawn((Button, Interaction::Pressed, button, HudKey::raised()))
                .id();
            app.update();
            let request = app.world_mut().resource_mut::<FolderControls>();
            let request = request.into_inner().take_request();
            (app.world().get::<HudKey>(key).unwrap().disabled, request)
        })
    }

    #[test]
    fn open_all_and_close_all_need_a_folder() {
        assert_eq!(all_keys(0), [(true, None), (true, None)]);
        assert_eq!(
            all_keys(1),
            [
                (false, Some(FolderRequest::OpenAll)),
                (false, Some(FolderRequest::CloseAll)),
            ]
        );
    }
}
