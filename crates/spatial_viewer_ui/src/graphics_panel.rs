//! The viewer-wide Graphics tray on the pause menu's Settings screen.

use bevy::prelude::*;
use bevy::text::LineBreak;

use crate::hud_style::{HudToggle, LabelInk};
use crate::menu_style::{spawn_toggle_row, spawn_tray, MenuInk, MenuText};
use crate::{
    set_text_if_neq, spawn_settings_slider, ButtonInteractionQuery, GraphicsSettings,
    GraphicsStatus, PauseMenuState, PauseScreen, ViewerUiButton, ViewerUiPanel, ViewerUiText,
};

#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphicsReadout {
    Gpu,
    Lighting,
}

#[derive(Component)]
pub struct SolariLabel;

pub(crate) fn spawn_graphics_tray(parent: &mut ChildSpawnerCommands) {
    spawn_tray(parent, Some("Graphics")).with_children(|tray| {
        spawn_settings_slider(
            tray,
            ViewerUiText::ResolutionSummary,
            ViewerUiButton::SetResolutionScaleFromSlider,
            ViewerUiPanel::ResolutionScaleFill,
        );
        spawn_toggle_row(
            tray,
            ViewerUiButton::ToggleRasterShadowMaps,
            None,
            "Raster shadow maps",
            (),
        );
        spawn_toggle_row(
            tray,
            ViewerUiButton::ToggleSolariLighting,
            None,
            "Solari ray-traced lighting",
            SolariLabel,
        );
        tray.spawn(Node {
            width: Val::Percent(100.0),
            flex_direction: FlexDirection::Column,
            row_gap: Val::Px(2.0),
            ..default()
        })
        .with_children(|readouts| {
            for readout in [GraphicsReadout::Gpu, GraphicsReadout::Lighting] {
                readouts.spawn((
                    Text::default(),
                    TextLayout::new_with_linebreak(LineBreak::WordOrCharacter),
                    Node {
                        min_width: Val::Px(0.0),
                        max_width: Val::Percent(100.0),
                        ..default()
                    },
                    MenuText::body(MenuInk::SECONDARY),
                    readout,
                ));
            }
        });
    });
}

pub fn handle_graphics_buttons(
    pause_menu: Res<PauseMenuState>,
    mut settings: ResMut<GraphicsSettings>,
    status: Res<GraphicsStatus>,
    presses: ButtonInteractionQuery,
) {
    if !pause_menu.paused || pause_menu.screen != PauseScreen::Settings {
        return;
    }
    for (interaction, button) in &presses {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match button {
            ViewerUiButton::ToggleRasterShadowMaps => settings.shadows = !settings.shadows,
            ViewerUiButton::ToggleSolariLighting if status.solari_unavailable.is_none() => {
                settings.toggle_solari();
            }
            _ => {}
        }
    }
}

pub fn update_graphics_ui(
    settings: Res<GraphicsSettings>,
    status: Res<GraphicsStatus>,
    mut switches: Query<(&ViewerUiButton, &mut HudToggle)>,
    mut solari_labels: Query<&mut MenuText, With<SolariLabel>>,
    mut readouts: Query<(Ref<GraphicsReadout>, &mut Text)>,
) {
    let solari_disabled = status.solari_unavailable.is_some();
    for (button, mut switch) in &mut switches {
        let (on, disabled) = match button {
            ViewerUiButton::ToggleRasterShadowMaps => (settings.shadows, false),
            ViewerUiButton::ToggleSolariLighting => (settings.solari_requested(), solari_disabled),
            _ => continue,
        };
        let next = HudToggle {
            on,
            disabled,
            ..*switch
        };
        switch.set_if_neq(next);
    }

    let solari_ink = if solari_disabled {
        MenuInk::Label(LabelInk::Disabled)
    } else {
        MenuInk::PRIMARY
    };
    for mut label in &mut solari_labels {
        label.set_if_neq(MenuText::body(solari_ink));
    }

    for (readout, mut text) in &mut readouts {
        if !status.is_changed() && !readout.is_added() {
            continue;
        }
        match *readout {
            GraphicsReadout::Gpu if status.gpu_name.is_empty() => {
                set_text_if_neq(&mut text, "GPU: Checking adapter");
            }
            GraphicsReadout::Gpu => {
                set_text_if_neq(&mut text, format!("GPU: {}", status.gpu_name));
            }
            GraphicsReadout::Lighting => {
                set_text_if_neq(&mut text, format!("Lighting: {}", status.lighting));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings_app(status: GraphicsStatus) -> App {
        let mut app = App::new();
        app.init_resource::<GraphicsSettings>()
            .insert_resource(status)
            .insert_resource(PauseMenuState {
                paused: true,
                screen: PauseScreen::Settings,
                ..default()
            })
            .add_systems(
                Update,
                (handle_graphics_buttons, update_graphics_ui).chain(),
            );
        let world = app.world_mut();
        world
            .commands()
            .spawn(Node::default())
            .with_children(spawn_graphics_tray);
        world.flush();
        app
    }

    fn press(app: &mut App, action: ViewerUiButton) -> HudToggle {
        let world = app.world_mut();
        let switch = world
            .query::<(Entity, &ViewerUiButton)>()
            .iter(world)
            .find_map(|(entity, button)| {
                (std::mem::discriminant(button) == std::mem::discriminant(&action))
                    .then_some(entity)
            })
            .expect("switch exists");
        *world.get_mut::<Interaction>(switch).unwrap() = Interaction::Pressed;
        app.update();
        let world = app.world_mut();
        *world.get_mut::<Interaction>(switch).unwrap() = Interaction::None;
        *world.get::<HudToggle>(switch).unwrap()
    }

    #[test]
    fn graphics_switches_are_independent_and_work_with_scenery_off() {
        let mut app = settings_app(GraphicsStatus {
            solari_unavailable: None,
            ..default()
        });
        app.init_resource::<crate::scenery::ScenerySettings>();
        let shadows = ViewerUiButton::ToggleRasterShadowMaps;
        let solari = ViewerUiButton::ToggleSolariLighting;

        let shown = press(&mut app, shadows);
        assert!(!shown.on && !shown.disabled);
        assert!(!app
            .world()
            .resource::<GraphicsSettings>()
            .solari_requested());

        let shown = press(&mut app, solari);
        assert!(shown.on && !shown.disabled);
        assert!(!app.world().resource::<GraphicsSettings>().shadows);

        let shown = press(&mut app, shadows);
        assert!(shown.on);
        assert!(app
            .world()
            .resource::<GraphicsSettings>()
            .solari_requested());
        assert!(!app
            .world()
            .resource::<crate::scenery::ScenerySettings>()
            .enabled());

        app.world_mut().resource_mut::<PauseMenuState>().screen = PauseScreen::Scenery;
        let shown = press(&mut app, solari);
        assert!(shown.on);
        assert!(app
            .world()
            .resource::<GraphicsSettings>()
            .solari_requested());
    }

    #[test]
    fn an_unavailable_solari_switch_displays_the_request_and_ignores_presses() {
        let mut app = settings_app(GraphicsStatus {
            gpu_name: "Integrated GPU".to_owned(),
            solari_unavailable: Some("Solari disabled on integrated GPUs"),
            lighting: "Raster · Solari disabled on integrated GPUs",
        });
        app.insert_resource(GraphicsSettings::default().with_launch_solari(true));

        let shown = press(&mut app, ViewerUiButton::ToggleSolariLighting);
        assert!(shown.on && shown.disabled);
        assert!(app
            .world()
            .resource::<GraphicsSettings>()
            .solari_requested());

        let shown = press(&mut app, ViewerUiButton::ToggleRasterShadowMaps);
        assert!(!shown.on && !shown.disabled);
        assert!(!app.world().resource::<GraphicsSettings>().shadows);

        let world = app.world_mut();
        let mut labels = world.query_filtered::<&MenuText, With<SolariLabel>>();
        assert_eq!(
            labels.single(world).unwrap().ink,
            Some(MenuInk::Label(LabelInk::Disabled))
        );
        let mut readouts = world.query::<(&GraphicsReadout, &Text)>();
        let readouts: Vec<_> = readouts
            .iter(world)
            .map(|(kind, text)| (*kind, text.0.as_str()))
            .collect();
        assert!(readouts.contains(&(GraphicsReadout::Gpu, "GPU: Integrated GPU")));
        assert!(readouts.contains(&(
            GraphicsReadout::Lighting,
            "Lighting: Raster · Solari disabled on integrated GPUs"
        )));

        app.insert_resource(GraphicsSettings::default());
        let shown = press(&mut app, ViewerUiButton::ToggleSolariLighting);
        assert!(!shown.on && shown.disabled);
        assert!(!app
            .world()
            .resource::<GraphicsSettings>()
            .solari_requested());
    }
}
