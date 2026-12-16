//! Optional live environment. The catalog owns layout positions. Scenery
//! owns only a temporary display pose and scene entities in the 3D view.

mod fire;
mod petals;
mod physics;
mod picture;
mod plugin;
#[cfg(feature = "solari")]
mod radiance;
#[cfg(feature = "solari")]
mod raytrace;
mod relief;
mod render;
mod simulation;
pub(crate) use simulation::Simulation;
mod surface;
mod terrain;
mod view;
pub(crate) use render::{shadows, RayLighting, Sun};

use bevy::prelude::*;
use spatial_viewer_ui::scenery::{SceneryRequest, ScenerySettings, SceneryStatus};

use crate::{session_stream::report_session_viewport, ExplorerScene};
use surface::{Basin, Ground, Waves};

pub(crate) struct SceneryPlugin;

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct SceneryUpdate;

impl Plugin for SceneryPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ScenerySettings>()
            .init_resource::<SceneryStatus>()
            .init_resource::<picture::Backdrop>()
            .init_resource::<Surface>()
            .init_resource::<Simulation>()
            .add_message::<SceneryRequest>()
            .add_plugins((
                render::EnvironmentRenderer,
                fire::FirePlugin,
                petals::PetalsPlugin,
            ))
            .add_systems(
                Update,
                (
                    plugin::exchange,
                    picture::load,
                    prepare_surface,
                    simulation::simulate,
                    view::frame,
                    render::draw,
                )
                    .chain()
                    .in_set(SceneryUpdate)
                    .before(report_session_viewport),
            );
    }
}

#[derive(Resource, Default)]
struct Surface {
    ground: Option<Ground>,
    waves: Waves,
}

fn prepare_surface(
    settings: Res<ScenerySettings>,
    scene: Res<ExplorerScene>,
    mut surface: ResMut<Surface>,
) {
    if !settings.enabled() {
        if settings.is_changed() {
            *surface = Surface::default();
        }
        return;
    }
    let basin = Basin::new(scene.bounds, scene.billboard_world_size);
    if !settings.terrain {
        surface.ground = None;
    } else if surface
        .ground
        .as_ref()
        .is_none_or(|ground| ground.basin != basin || ground.wet != settings.water)
    {
        surface.ground = Some(Ground::new(basin, settings.water));
    }
    surface.waves.set_amplitude(settings.waves);
}
