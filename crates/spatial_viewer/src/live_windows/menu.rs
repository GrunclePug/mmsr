//! The menu a window's bar opens: fit it 1:1, pin it where it is or dock it
//! to the screen, delete it. Deleting takes the window out of the world;
//! the application keeps running. The delete key deletes the selected
//! windows the same way.

use bevy::prelude::*;
use spatial_viewer_ui::{
    Action, ContextMenu, ContextMenuItem, ContextMenuModel, ContextMenuSection, ControlInput,
    PauseMenuState,
};

use super::input::LiveWindowPointer;
use super::keyboard::LiveWindowKeyboard;
use super::placement::{dock, undock, ViewPose};
use super::{remove_window, window_geometry, LiveScreen, LiveWindow, LiveWindowAssets};
use crate::fit_view::{fly_to_pose, CameraFlight};
use crate::manual_spacing::SelectionState;
use crate::FlyCamera;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum LiveWindowMenuCommand {
    FitOneToOne,
    PinHere,
    DockToScreen,
    Delete,
}

/// The window the menu was opened on.
#[derive(Resource, Default)]
pub(crate) struct LiveWindowMenuTarget(pub(super) Option<Entity>);

pub(super) fn window_menu_model(
    title: &str,
    docked: bool,
) -> ContextMenuModel<LiveWindowMenuCommand> {
    let action = |label: &str, command| ContextMenuItem::Action {
        label: label.to_owned(),
        command,
    };
    ContextMenuModel {
        title: title.to_owned(),
        sections: vec![ContextMenuSection {
            heading: None,
            items: vec![
                action("Fit 1:1", LiveWindowMenuCommand::FitOneToOne),
                if docked {
                    action("Pin here", LiveWindowMenuCommand::PinHere)
                } else {
                    action("Dock to screen", LiveWindowMenuCommand::DockToScreen)
                },
                action("Delete", LiveWindowMenuCommand::Delete),
            ],
        }],
    }
}

/// The commands picked this frame act on the menu's window before the menu
/// is checked for a window that went away.
pub(super) fn live_window_menu_systems(
) -> bevy::ecs::schedule::ScheduleConfigs<bevy::ecs::system::ScheduleSystem> {
    (
        apply_live_window_menu_commands,
        delete_selected_windows,
        close_stale_live_window_menu,
    )
        .chain()
}

/// The delete key deletes the selected windows, outside a menu and a press.
/// (It deletes the selected folders too; see `crate::folders`.)
#[allow(clippy::too_many_arguments)]
fn delete_selected_windows(
    mut commands: Commands,
    input: ControlInput,
    pause_menu: Res<PauseMenuState>,
    mut selection: ResMut<SelectionState>,
    windows: Query<(), With<LiveWindow>>,
    mut screens: Query<&mut LiveScreen>,
    mut keyboard: ResMut<LiveWindowKeyboard>,
    mut pointer: ResMut<LiveWindowPointer>,
) {
    if pause_menu.paused || selection.pressing() || !input.just_pressed(Action::DeleteFolder) {
        return;
    }
    let deleted: Vec<Entity> = selection
        .selected_placeables()
        .filter(|entity| windows.contains(*entity))
        .collect();
    for &window in &deleted {
        remove_window(
            window,
            &mut commands,
            &mut screens,
            &mut keyboard,
            &mut pointer,
        );
    }
    selection.deselect_placeables(deleted);
}

#[allow(clippy::too_many_arguments)]
fn apply_live_window_menu_commands(
    mut commands: Commands,
    assets: Res<LiveWindowAssets>,
    view: ViewPose,
    target: Res<LiveWindowMenuTarget>,
    mut menu: ResMut<ContextMenu<LiveWindowMenuCommand>>,
    windows: Query<(&LiveWindow, &GlobalTransform)>,
    camera: Query<&Transform, With<FlyCamera>>,
    mut flight: ResMut<CameraFlight>,
    mut screens: Query<&mut LiveScreen>,
    mut keyboard: ResMut<LiveWindowKeyboard>,
    mut pointer: ResMut<LiveWindowPointer>,
) {
    for command in menu.take_activated() {
        let Some(window) = target.0 else {
            continue;
        };
        let Ok((live, pose)) = windows.get(window) else {
            continue;
        };
        match command {
            LiveWindowMenuCommand::FitOneToOne => {
                let (Some(view), Ok(camera)) = (view.geometry(), camera.single()) else {
                    continue;
                };
                // Square in front of the window, looking at its content, at
                // the distance where a window pixel is a screen pixel.
                let rotation = pose.compute_transform().rotation;
                let front = rotation * Vec3::Z;
                let content_center = pose.transform_point(
                    window_geometry(live.frame_size)
                        .content_center()
                        .extend(0.0),
                );
                let at = content_center + front * view.one_to_one_distance();
                fly_to_pose(&mut flight, camera, at, rotation);
            }
            LiveWindowMenuCommand::PinHere => undock(window, &mut screens),
            LiveWindowMenuCommand::DockToScreen => {
                let Some(view) = view.geometry() else {
                    continue;
                };
                dock(
                    window,
                    None,
                    &window_geometry(live.frame_size),
                    &view,
                    &mut screens,
                    &mut commands,
                    &assets,
                );
            }
            LiveWindowMenuCommand::Delete => remove_window(
                window,
                &mut commands,
                &mut screens,
                &mut keyboard,
                &mut pointer,
            ),
        }
    }
}

fn close_stale_live_window_menu(
    pause_menu: Res<PauseMenuState>,
    ui_capture: Option<Res<spatial_viewer_ui::UiInputCapture>>,
    target: Res<LiveWindowMenuTarget>,
    windows: Query<(), With<LiveWindow>>,
    mut menu: ResMut<ContextMenu<LiveWindowMenuCommand>>,
) {
    if menu.is_open()
        && (spatial_viewer_ui::pause_menu_captures_input(Some(&pause_menu), ui_capture.as_deref())
            || target.0.is_none_or(|window| !windows.contains(window)))
    {
        menu.close();
    }
}

#[cfg(test)]
pub(super) fn initialize_systems_for_test(world: &mut World) {
    IntoSystem::into_system(apply_live_window_menu_commands).initialize(world);
    IntoSystem::into_system(delete_selected_windows).initialize(world);
    IntoSystem::into_system(close_stale_live_window_menu).initialize(world);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_menu_offers_the_anchor_the_window_does_not_have() {
        let commands = |docked| {
            window_menu_model("w", docked).sections[0]
                .items
                .iter()
                .filter_map(|item| match item {
                    ContextMenuItem::Action { command, .. } => Some(command.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        assert!(commands(true).contains(&LiveWindowMenuCommand::PinHere));
        assert!(!commands(true).contains(&LiveWindowMenuCommand::DockToScreen));
        assert!(commands(false).contains(&LiveWindowMenuCommand::DockToScreen));
    }
}
