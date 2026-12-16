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
    // Keep low sun and moon reflections in frame. When the light climbs
    // out of view, turn across the range to pick out the sunlit ridges.
    let daylight = if settings.terrain && view == SceneryView::Horizon && !settings.blood_moon {
        super::relief::smooth(12., 32., settings.elevation)
    } else {
        0.
    };
    let angle = (settings.azimuth - 14. + daylight * 143.).to_radians();
    let direction = Vec3::new(angle.sin(), 0., angle.cos());
    // Allow for tall stacks in flight and pictures outside the simulation
    // budget. In a wide collection the old waterline framing can put the
    // eye inside the outer rows, particularly when looking down the rows.
    let radius = if basin.spreads_rows(settings) {
        basin.layout_radius
    } else {
        (scene.bounds.maximum - scene.bounds.minimum).xz().length() * 0.5
    };
    // Leave an extra picture width for the oblique daylight view.
    let distance = (basin.radius * 0.78)
        .min(radius * 1.3 + unit * 3.0)
        .max(radius + unit * 2.0)
        + daylight * unit * 1.2;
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
    if saved.is_some_and(|(generation, _)| generation != scene.catalog_generation) {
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
            saved.get_or_insert((scene.catalog_generation, *camera));
            viewpoint(view, &scene, &settings, surface.ground.as_ref())
        } else {
            continue;
        };
        // Two low views can be on opposite sides of the collection.
        // Orbit between them when the camera is already looking inwards.
        let center = scene.bounds.center.with_y(next.translation.y);
        let inward = (center - camera.translation).normalize_or_zero();
        if view == SceneryView::Horizon
            && camera.forward().dot(inward) > 0.98
            && inward.y.abs() < 0.15
        {
            flight.orbit_to(camera, &next, center);
        } else {
            fly_to_pose(&mut flight, camera, next.translation, next.rotation);
        }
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
    fn low_sun_and_moon_clear_the_pass_but_high_sun_lights_the_visible_faces() {
        let mut scene = crate::tests::test_scene();
        let unit = scene.billboard_world_size;
        for radius in [0., 3.5, 32., 256.] {
            let half = Vec3::X * radius * unit;
            scene.bounds = spatial_geometry::bounds_of([-half, half]);
            let basin = Basin::new(scene.bounds, unit);
            let ground = Ground::new(basin, true);
            for preset in [
                Preset::Sunset,
                Preset::Midnight,
                Preset::BloodMoon,
                Preset::Lagoon,
                Preset::Alpine,
            ] {
                let mut settings = ScenerySettings::default();
                settings.apply_preset(preset);
                let pose = viewpoint(SceneryView::Horizon, &scene, &settings, Some(&ground));
                let sun = super::super::render::sun_direction(&settings);
                let facing = pose.forward().dot(sun);
                if matches!(preset, Preset::Alpine | Preset::Lagoon) {
                    assert!(facing < 0., "backlit {preset:?}");
                    continue;
                }
                assert!(facing > 0.9);
                // The reflected lower limb is the lowest ray. The mirror
                // clips everything below the water surface.
                let limb = if settings.blood_moon { 0.068 } else { 0.0185 };
                let slope = (settings.elevation.to_radians() - limb).tan();
                let water = basin.waterline(&settings);
                let mirror_height = 2. * water - pose.translation.y;
                for i in 1..=512 {
                    let distance = basin.radius * i as f32 / 128.;
                    let at = pose.translation.xz() + sun.xz().normalize() * distance;
                    let height = mirror_height + slope * distance;
                    if height > water {
                        assert!(
                            ground.height(at) < height,
                            "{preset:?} reflection eclipsed at {at:?} for radius {radius}"
                        );
                    }
                }
            }
        }
    }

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
