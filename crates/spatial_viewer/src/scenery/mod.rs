//! Optional live environment. The catalog owns layout positions. Scenery
//! owns only a temporary display pose and scene entities in the 3D view.

mod fire;
mod petals;
mod physics;
mod picture;
mod plugin;
#[cfg(feature = "solari")]
mod raytrace;
mod relief;
mod render;
mod simulation;
pub(crate) use simulation::Simulation;
mod surface;
mod terrain;
mod view;

use std::time::Duration;

use bevy::prelude::*;
use bevy::render::{
    extract_resource::{ExtractResource, ExtractResourcePlugin},
    Render, RenderApp, RenderSystems,
};
use spatial_viewer_ui::scenery::{SceneryRequest, ScenerySettings, SceneryStatus};

use crate::{
    graphics::ResolveLighting, session_stream::report_session_viewport,
    viewer_plugins::bridge::collect_and_apply_sandbox_outputs, ExplorerScene,
};
use surface::{Basin, Ground, Waves};

pub(crate) struct SceneryPlugin;

/// The moment `--scenery-time` holds the scenery's animation at, so two
/// captures of one scene match. `None` lets it run with the clock.
#[derive(Resource, ExtractResource, Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SceneryTime(pub Option<f32>);

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct SceneryUpdate;

/// Apply quick-access presets before the viewer chooses this frame's
/// lighting. Physics and drawing still follow the final billboard poses.
pub(crate) fn add_controls(app: &mut App) {
    app.init_resource::<ScenerySettings>()
        .init_resource::<SceneryStatus>()
        .add_message::<SceneryRequest>()
        .configure_sets(Update, SceneryUpdate.after(ResolveLighting))
        .add_systems(
            Update,
            plugin::exchange
                .after(collect_and_apply_sandbox_outputs)
                .after(crate::sync_experimental_settings)
                .before(ResolveLighting),
        );
}

impl Plugin for SceneryPlugin {
    fn build(&self, app: &mut App) {
        add_controls(app);
        app.init_resource::<picture::Backdrop>()
            .init_resource::<Surface>()
            .init_resource::<Simulation>()
            .init_resource::<SceneryTime>()
            .add_plugins((
                render::EnvironmentRenderer,
                fire::FirePlugin,
                petals::PetalsPlugin,
                ExtractResourcePlugin::<SceneryTime>::default(),
            ))
            .add_systems(
                Update,
                (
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
        #[cfg(feature = "solari")]
        raytrace::register(app);

        // The sky, fire and petal shaders animate on `globals.time`, which
        // Bevy fills from the render world's `Time` in `PrepareResources`.
        // Nothing else in the render world reads that `Time`.
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app.add_systems(
                Render,
                hold_shader_time
                    .after(RenderSystems::ExtractCommands)
                    .before(RenderSystems::Prepare),
            );
        }
    }
}

/// Replaces the extracted frame time with the held moment, standing still.
fn hold_shader_time(held: Option<Res<SceneryTime>>, mut time: ResMut<Time>) {
    if let Some(seconds) = held.and_then(|held| held.0) {
        *time = held_time(seconds);
    }
}

fn held_time(seconds: f32) -> Time {
    let mut time = Time::default();
    time.advance_to(Duration::from_secs_f32(seconds));
    time.advance_by(Duration::ZERO);
    time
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_scenery_time_replaces_the_shader_clock_and_stops_it() {
        let mut app = App::new();
        let mut time = Time::<()>::default();
        time.advance_by(Duration::from_secs(3));
        time.advance_by(Duration::from_millis(16));
        app.insert_resource(time)
            .add_systems(Update, hold_shader_time);
        app.update();
        assert_eq!(app.world().resource::<Time>().elapsed_secs(), 3.016);

        app.insert_resource(SceneryTime(Some(1234.5)));
        app.update();
        let time = app.world().resource::<Time>();
        assert_eq!(time.elapsed_secs_wrapped(), 1234.5);
        assert_eq!(time.delta_secs(), 0.0);
    }
}
