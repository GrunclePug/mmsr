//! The edit pill: icon-only undo and redo buttons for arrangement history.

use bevy::prelude::*;
use bevy::ui::FocusPolicy;

use crate::hover_tip::{HoverTip, TipSurface};
use crate::hud_chrome::{cap_seat, spawn_cap_icon};
use crate::hud_style::{chassis_drop_shadow, CapButton, Chassis, HudIcon};
use crate::{ButtonInteractionQuery, ViewerUiButton, ViewerUiPanel};

/// Side length of the Undo and Redo cap sockets inside the edit pill.
const EDIT_CAP_SIZE: f32 = 34.0;
/// Size of the embedded SVG glyph inside each edit cap.
const EDIT_ICON_SIZE: f32 = 16.0;

/// A button press waiting for the viewer, which owns the history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EditRequest {
    Undo,
    Redo,
}

/// Whether there is anything to undo or redo, published by the viewer, and
/// the press the pill made.
#[derive(Resource, Default)]
pub struct EditControls {
    pub can_undo: bool,
    pub can_redo: bool,
    request: Option<EditRequest>,
}

impl EditControls {
    pub fn take_request(&mut self) -> Option<EditRequest> {
        self.request.take()
    }
}

pub(crate) fn spawn_edit_pill(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn((
            Node {
                height: Val::Px(48.0),
                padding: UiRect::axes(Val::Px(8.0), Val::Px(7.0)),
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: Val::Px(6.0),
                ..default()
            },
            Chassis::panel().with_chamfer(None).with_glow(false),
            chassis_drop_shadow(),
            ViewerUiPanel::EditPill,
            TipSurface,
            crate::hud_frame::PauseOccludedPill,
            Interaction::default(),
            FocusPolicy::Block,
        ))
        .with_children(|pill| {
            for (action, icon) in [
                (ViewerUiButton::UndoArrangement, HudIcon::Undo),
                (ViewerUiButton::RedoArrangement, HudIcon::Redo),
            ] {
                pill.spawn((
                    Button,
                    action,
                    cap_seat(EDIT_CAP_SIZE),
                    CapButton {
                        disabled: true,
                        ..default()
                    },
                    HoverTip::default(),
                ))
                .with_children(|face| spawn_cap_icon(face, icon, EDIT_ICON_SIZE));
            }
        });
}

pub fn handle_edit_buttons(
    mut controls: ResMut<EditControls>,
    interaction_query: ButtonInteractionQuery,
) {
    for (interaction, button) in &interaction_query {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match *button {
            ViewerUiButton::UndoArrangement if controls.can_undo => {
                controls.request = Some(EditRequest::Undo);
            }
            ViewerUiButton::RedoArrangement if controls.can_redo => {
                controls.request = Some(EditRequest::Redo);
            }
            _ => {}
        }
    }
}

pub fn update_edit_button_colors(
    controls: Res<EditControls>,
    added: Query<(), Added<ViewerUiButton>>,
    mut initialized: Local<bool>,
    mut caps: Query<(&ViewerUiButton, &mut CapButton), With<Button>>,
) {
    if *initialized && !controls.is_changed() && added.is_empty() {
        return;
    }
    *initialized = true;

    for (button, mut cap) in &mut caps {
        let disabled = match button {
            ViewerUiButton::UndoArrangement => !controls.can_undo,
            ViewerUiButton::RedoArrangement => !controls.can_redo,
            _ => continue,
        };
        if cap.disabled != disabled {
            cap.disabled = disabled;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_pill_places_undo_left_of_redo_with_icons_and_no_labels() {
        let mut world = World::new();
        let root = world.spawn(Node::default()).id();
        world.commands().entity(root).with_children(spawn_edit_pill);
        world.flush();

        let pill = world
            .query::<(Entity, &ViewerUiPanel)>()
            .iter(&world)
            .find_map(|(entity, panel)| matches!(panel, ViewerUiPanel::EditPill).then_some(entity))
            .expect("edit pill spawned");
        let children: Vec<Entity> = world.get::<Children>(pill).expect("buttons").to_vec();
        assert_eq!(children.len(), 2);
        assert!(matches!(
            world.get::<ViewerUiButton>(children[0]),
            Some(ViewerUiButton::UndoArrangement)
        ));
        assert!(matches!(
            world.get::<ViewerUiButton>(children[1]),
            Some(ViewerUiButton::RedoArrangement)
        ));

        for (button, expected_icon) in [
            (children[0], HudIcon::Undo.handle()),
            (children[1], HudIcon::Redo.handle()),
        ] {
            let icon_children = world.get::<Children>(button).expect("icon child");
            assert_eq!(icon_children.len(), 1);
            let icon_entity = icon_children[0];
            assert!(
                world.get::<Text>(icon_entity).is_none(),
                "edit buttons should not carry text labels"
            );
            let image = world.get::<ImageNode>(icon_entity).expect("svg icon image");
            assert_eq!(image.image, expected_icon);
        }
    }

    #[test]
    fn edit_caps_enable_and_disable_with_history() {
        let mut app = App::new();
        app.insert_resource(EditControls {
            can_undo: true,
            can_redo: false,
            request: None,
        })
        .add_systems(Update, update_edit_button_colors);
        let root = app.world_mut().spawn(Node::default()).id();
        app.world_mut()
            .commands()
            .entity(root)
            .with_children(spawn_edit_pill);
        app.update();

        let mut query = app.world_mut().query::<(&ViewerUiButton, &CapButton)>();
        for (button, cap) in query.iter(app.world()) {
            match button {
                ViewerUiButton::UndoArrangement => assert!(!cap.disabled),
                ViewerUiButton::RedoArrangement => assert!(cap.disabled),
                _ => {}
            }
        }
    }
}
