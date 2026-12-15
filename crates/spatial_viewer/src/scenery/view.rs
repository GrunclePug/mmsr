//! Explicit camera flights. Presets, image switches and restoring the layout
//! leave the user's framing alone. The two views share one return position.

use bevy::prelude::*;
use spatial_viewer_ui::scenery::{SceneryRequest, ScenerySettings, SceneryStatus, SceneryView};

use super::{
    surface::{Basin, Ground},
    Surface,
};
use crate::{
    fit_view::{fly_to_pose, CameraFlight},
    ExplorerScene, FlyCamera,
};

fn viewpoint(
    view: SceneryView,
    scene: &ExplorerScene,
    settings: &ScenerySettings,
    ground: Option<&Ground>,
) -> Transform {
    let basin = Basin::new(scene.bounds, scene.billboard_world_size);
    let unit = basin.unit;
    let level = if settings.water {
        basin.waterline(settings)
    } else {
        basin.center.y
    };
    // The lake bed becomes the floor at low tide. Conversely, at high
    // tide the surface can be above the center of a stationary catalog.
    let floor = |xz| ground.map_or(level, |g| g.height(xz).max(level));
    let subject = floor(basin.center.xz()) + 0.46 * unit;
    let mut aim = basin.center;
    aim.y = if settings.physics {
        subject
    } else {
        scene.bounds.center.y.max(subject)
    };
    // Look a little across the light so the reflection is off-center.
    let angle = (settings.azimuth - 14.).to_radians();
    let direction = Vec3::new(angle.sin(), 0., angle.cos());
    // Allow for tall stacks in flight and pictures outside the simulation
    // budget. In a wide collection the old waterline framing can put the
    // eye inside the outer rows, particularly when looking down the rows.
    let radius = if basin.spreads_rows(settings) {
        basin.layout_radius
    } else {
        (scene.bounds.maximum - scene.bounds.minimum).xz().length() * 0.5
    };
    let distance = (basin.radius * 0.78)
        .min(radius * 1.3 + unit * 3.0)
        .max(radius + unit * 2.0);
    let offset = match view {
        SceneryView::Horizon => -direction * distance + Vec3::Y * (0.058 * distance),
        SceneryView::Overlook => {
            (direction.cross(Vec3::Y) * 0.87 + Vec3::Y * 0.94) * distance.max(radius * 1.9 + unit)
        }
        SceneryView::Return => unreachable!("the return pose is saved"),
    };
    let mut eye = aim + offset;
    eye.y = eye.y.max(floor(eye.xz()) + 0.46 * unit);
    Transform::from_translation(eye).looking_at(aim, Vec3::Y)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn frame(
    mut requests: MessageReader<SceneryRequest>,
    settings: Res<ScenerySettings>,
    mut status: ResMut<SceneryStatus>,
    scene: Res<ExplorerScene>,
    surface: Res<Surface>,
    mut flight: ResMut<CameraFlight>,
    camera: Query<&Transform, With<FlyCamera>>,
    mut saved: Local<Option<(u64, Transform)>>,
) {
    if saved.is_some_and(|(generation, _)| generation != scene.folder_generation) {
        *saved = None;
    }
    for request in requests.read() {
        let SceneryRequest::View(view) = *request else {
            continue;
        };
        let Ok(camera) = camera.single() else {
            continue;
        };
        let next = if view == SceneryView::Return {
            let Some((_, pose)) = saved.take() else {
                continue;
            };
            pose
        } else if settings.enabled() {
            saved.get_or_insert((scene.folder_generation, *camera));
            viewpoint(view, &scene, &settings, surface.ground.as_ref())
        } else {
            continue;
        };
        fly_to_pose(&mut flight, camera, next.translation, next.rotation);
    }
    if status.can_return != saved.is_some() {
        status.can_return = saved.is_some();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_viewer_ui::scenery::Preset;

    #[test]
    fn camera_stops_clear_of_a_wall_of_pictures_even_while_they_fall() {
        let mut scene = crate::tests::test_scene();
        let unit = scene.billboard_world_size;
        let half = Vec3::new(24., 24., 0.) * unit;
        scene.bounds = spatial_geometry::bounds_of([-half, half]);
        let mut settings = ScenerySettings::default();
        settings.apply_preset(Preset::Lagoon);
        for azimuth in [14., 104., 194., 284.] {
            settings.azimuth = azimuth;
            for view in [SceneryView::Overlook, SceneryView::Horizon] {
                let eye = viewpoint(view, &scene, &settings, None).translation;
                assert!(
                    (eye.xz().abs() - half.xz()).max_element() >= unit,
                    "{view:?} at {azimuth} stopped inside the pictures at {eye:?}"
                );
            }
        }
    }

    #[test]
    fn the_views_face_the_catalog_from_above_the_water_at_every_tide() {
        let scene = crate::tests::test_scene();
        let mut settings = ScenerySettings::default();
        settings.apply_preset(Preset::Sunset);
        let basin = Basin::new(scene.bounds, scene.billboard_world_size);
        let ground = Ground::new(basin, true);
        for physics in [false, true] {
            settings.physics = physics;
            for tide in [-3., 0., 1., 3.] {
                settings.tide = tide;
                let low = viewpoint(SceneryView::Horizon, &scene, &settings, Some(&ground));
                let high = viewpoint(SceneryView::Overlook, &scene, &settings, Some(&ground));
                for pose in [low, high] {
                    let eye = pose.translation;
                    assert!(eye.y > ground.height(eye.xz()).max(basin.waterline(&settings)));
                }
                assert!(high.translation.y > low.translation.y);
                assert!(low.forward().y.abs() < 0.1 && high.forward().y < -0.5);
            }
        }
    }
}
