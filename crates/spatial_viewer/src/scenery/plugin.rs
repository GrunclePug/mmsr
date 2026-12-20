//! Native end of the opt-in viewer:scenery interface. Guests can request
//! named actions on a click. Only the viewer can open a file or resolve
//! a tool's target, just as it does for its own pause screen.

use bevy::prelude::*;
use spatial_viewer_sandbox::{SceneryAvailability, SceneryCommand, SceneryPreset};
use spatial_viewer_ui::{
    scenery::{
        Background, Preset, SceneryRequest, ScenerySettings, SceneryStatus, SceneryTool,
        SceneryView,
    },
    PauseMenuState, PauseScreen,
};

use crate::{
    image_morph::ImageMorph, splat::SplatActive, viewer_plugins::bridge::ViewerPluginsRuntime,
};

fn available(scene: &ScenerySettings, blocked: bool) -> SceneryAvailability {
    let enabled = scene.enabled();
    SceneryAvailability {
        enabled,
        tools: enabled && !blocked,
        water: enabled && scene.water,
        physics: enabled && scene.physics,
        can_return: false,
        active_preset: scene.current_preset().map(|preset| match preset {
            Preset::Lagoon => SceneryPreset::Lagoon,
            Preset::Sunset => SceneryPreset::Sunset,
            Preset::Alpine => SceneryPreset::Alpine,
            Preset::Midnight => SceneryPreset::Midnight,
            Preset::BloodMoon => SceneryPreset::BloodMoon,
        }),
    }
}

fn apply(
    command: SceneryCommand,
    scene: &mut ScenerySettings,
    menu: &mut PauseMenuState,
    blocked: bool,
) -> Option<SceneryRequest> {
    use SceneryCommand as Action;
    let state = available(scene, blocked);
    match command {
        Action::Settings => {
            menu.close_discovery();
            menu.paused = true;
            menu.screen = PauseScreen::Scenery;
        }
        Action::Horizon if state.enabled => {
            return Some(SceneryRequest::View(SceneryView::Horizon))
        }
        Action::Overlook if state.enabled => {
            return Some(SceneryRequest::View(SceneryView::Overlook))
        }
        Action::ReturnView => return Some(SceneryRequest::View(SceneryView::Return)),
        Action::Off => scene.background = Background::Off,
        Action::Lagoon => scene.apply_preset(Preset::Lagoon),
        Action::Alpine => scene.apply_preset(Preset::Alpine),
        Action::Sunset => scene.apply_preset(Preset::Sunset),
        Action::Midnight => scene.apply_preset(Preset::Midnight),
        Action::BloodMoon => scene.apply_preset(Preset::BloodMoon),
        Action::Restore if state.enabled => {
            scene.physics = false;
            return Some(SceneryRequest::Tool(SceneryTool::Restore));
        }
        Action::Ignite if state.tools => return Some(SceneryRequest::Tool(SceneryTool::Ignite)),
        Action::Douse if state.tools => return Some(SceneryRequest::Tool(SceneryTool::Douse)),
        Action::Ripple if state.tools && state.water => {
            return Some(SceneryRequest::Tool(SceneryTool::Ripple))
        }
        Action::Toss if state.tools && state.physics => {
            return Some(SceneryRequest::Tool(SceneryTool::Toss))
        }
        // A layout or renderer switch can overtake a button click.
        _ => {}
    }
    None
}

pub(super) fn exchange(
    mut runtime: ResMut<ViewerPluginsRuntime>,
    mut settings: ResMut<ScenerySettings>,
    status: Res<SceneryStatus>,
    mut menu: ResMut<PauseMenuState>,
    mut requests: MessageWriter<SceneryRequest>,
    morph: Res<ImageMorph>,
    splats: Res<SplatActive>,
) {
    let blocked = morph.is_displacing() || splats.0;
    let availability = SceneryAvailability {
        can_return: status.can_return,
        ..available(&settings, blocked)
    };
    for command in runtime.scenery_commands(availability) {
        // A tool click must not commit a temporary launch preset to disk.
        let mut next = settings.clone();
        if let Some(request) = apply(command, &mut next, &mut menu, blocked) {
            requests.write(request);
        }
        settings.set_if_neq(next);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use SceneryCommand as Action;

    #[test]
    fn scenery_shortcut_closes_discover_before_pausing() {
        let mut menu = PauseMenuState::default();
        menu.open_discovery();
        apply(
            Action::Settings,
            &mut ScenerySettings::default(),
            &mut menu,
            false,
        );
        assert!(menu.paused);
        assert_eq!(menu.screen, PauseScreen::Scenery);
        assert!(!menu.discovering());
    }

    #[test]
    fn click_commands_use_current_viewer_state_and_never_choose_a_file() {
        let mut scene = ScenerySettings::default();
        let mut menu = PauseMenuState::default();
        assert_eq!(apply(Action::Toss, &mut scene, &mut menu, false), None);
        apply(Action::Lagoon, &mut scene, &mut menu, false);
        assert!(scene.water && scene.physics);
        assert_eq!(
            available(&scene, false).active_preset,
            Some(SceneryPreset::Lagoon)
        );
        scene.tide += 0.1;
        assert_eq!(available(&scene, false).active_preset, None);
        assert_eq!(
            apply(Action::Ripple, &mut scene, &mut menu, false),
            Some(SceneryRequest::Tool(SceneryTool::Ripple))
        );
        assert_eq!(apply(Action::Ignite, &mut scene, &mut menu, true), None);
        apply(Action::Alpine, &mut scene, &mut menu, false);
        assert_eq!(apply(Action::Ripple, &mut scene, &mut menu, false), None);
        assert_eq!(
            apply(Action::Toss, &mut scene, &mut menu, false),
            Some(SceneryRequest::Tool(SceneryTool::Toss))
        );
        assert_eq!(
            apply(Action::Restore, &mut scene, &mut menu, false),
            Some(SceneryRequest::Tool(SceneryTool::Restore))
        );
        assert!(!scene.physics);
        apply(Action::Off, &mut scene, &mut menu, false);
        apply(Action::Settings, &mut scene, &mut menu, false);
        assert!(menu.paused && menu.screen == PauseScreen::Scenery);
        assert!(!scene.enabled() && scene.image.is_none());
    }
}
