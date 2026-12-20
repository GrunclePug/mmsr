//! Fitting the view to the selection, or to everything: the camera flies,
//! without turning, to where what it fits reaches the edges of the screen.

use std::collections::HashMap;

use bevy::prelude::*;
use spatial_viewer_ui::{
    Action, Animation, AnimationSettings, ControlInput, PauseMenuState, UiInputCapture,
};

use crate::folders::BillboardHover;
use crate::image_loading::{content_half_extents, MediaBillboard};
use crate::image_morph::ImageMorph;
use crate::manual_spacing::{Placeable, SelectionState};
use crate::{fly_camera_rotation, yaw_pitch_from_rotation, ExplorerScene, FlyCamera};

const FLIGHT_SECONDS: f32 = 0.35;
/// Flying by hand ends a flight.
const FLIGHT_ENDING_ACTIONS: [Action; 7] = [
    Action::MoveForward,
    Action::MoveBack,
    Action::MoveLeft,
    Action::MoveRight,
    Action::MoveUp,
    Action::MoveDown,
    Action::Look,
];
/// Closest a fit brings the camera to what it frames, in cubes.
const MIN_FIT_DISTANCE_CUBES: f32 = 0.6;

/// The camera's flight to a fitted view, while one is under way.
#[derive(Resource, Default)]
pub(crate) struct CameraFlight {
    flight: Option<Flight>,
}

struct Flight {
    from: Vec3,
    to: Vec3,
    path: Path,
    elapsed: f32,
}

enum Path {
    Straight { turn: Option<(Quat, Quat)> },
    Orbit { center: Vec3, from: Quat, to: Quat },
}

impl Flight {
    fn duration(&self) -> f32 {
        match self.path {
            Path::Straight { .. } => FLIGHT_SECONDS,
            Path::Orbit { from, to, .. } => from.angle_between(to).clamp(0.5, 2.5),
        }
    }

    fn sample(&self, progress: f32) -> (Vec3, Option<Quat>) {
        match self.path {
            Path::Straight { turn } => {
                let t = 1.0 - (1.0 - progress).powi(3);
                (
                    self.from.lerp(self.to, t),
                    turn.map(|(from, to)| from.slerp(to, t)),
                )
            }
            Path::Orbit { center, from, to } => {
                if progress >= 1. {
                    return (self.to, Some(to));
                }
                // Interpolate the offsets in camera space so even a half
                // turn keeps the subject in view and never cuts through it.
                let t = progress * progress * (3. - 2. * progress);
                let rotation = from.slerp(to, t);
                let start = from.inverse() * (self.from - center);
                let end = to.inverse() * (self.to - center);
                (center + rotation * start.lerp(end, t), Some(rotation))
            }
        }
    }
}

impl CameraFlight {
    pub(crate) fn orbit_to(&mut self, from: &Transform, to: &Transform, center: Vec3) {
        self.flight = Some(Flight {
            from: from.translation,
            to: to.translation,
            path: Path::Orbit {
                center,
                from: from.rotation,
                to: to.rotation,
            },
            elapsed: 0.,
        });
    }

    pub(crate) fn is_active(&self) -> bool {
        self.flight.is_some()
    }

    pub(crate) fn cancel(&mut self) {
        self.flight = None;
    }
}

pub(crate) fn manual_camera_input(input: &ControlInput) -> bool {
    FLIGHT_ENDING_ACTIONS
        .iter()
        .any(|&action| input.pressed(action))
        || [
            Action::StepRight,
            Action::StepLeft,
            Action::StepUp,
            Action::StepDown,
        ]
        .into_iter()
        .any(|action| input.just_pressed(action))
}

/// Starts a flight that fits the selection to the view when the fit key is
/// pressed, or everything the scene shows when the fit-all key is.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_selection_to_view(
    input: ControlInput,
    pause_menu: Res<PauseMenuState>,
    selection: Res<SelectionState>,
    scene: Res<ExplorerScene>,
    morph: Res<ImageMorph>,
    simulation: Option<Res<crate::scenery::Simulation>>,
    hover: Res<BillboardHover>,
    billboards: Query<&MediaBillboard>,
    placeables: Query<(Entity, &Placeable, &GlobalTransform, &InheritedVisibility)>,
    camera: Query<(&Transform, &Projection), With<FlyCamera>>,
    mut flight: ResMut<CameraFlight>,
) {
    let everything = input.just_pressed(Action::FitAll);
    if pause_menu.paused || !(everything || input.just_pressed(Action::FitSelection)) {
        return;
    }
    let Ok((camera_transform, Projection::Perspective(perspective))) = camera.single() else {
        return;
    };
    let cube_size = scene.billboard_world_size;
    let shown = |point: &crate::image_loading::BillboardPoint| {
        simulation
            .as_deref()
            .and_then(|sim| sim.position(point.image_id))
            .unwrap_or_else(|| morph.place_of(point))
    };
    // Each picture where it rests, square to the view, as it turns to face
    // the camera once it is centered in it.
    let right = camera_transform.rotation * Vec3::X;
    let up = camera_transform.rotation * Vec3::Y;
    let picture = |center: Vec3, half: Vec2| {
        [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            .map(|(x, y)| center + right * (x * half.x) + up * (y * half.y))
    };
    let picture_corners: Vec<Vec3> = if everything {
        // Every picture the scene shows full size, loaded or not, as large
        // as its cube.
        scene
            .image_points
            .iter()
            .filter(|point| point.scale >= 1.0)
            .flat_map(|point| picture(shown(point), Vec2::splat(cube_size * 0.5 * point.scale)))
            .collect()
    } else {
        // At the size it settles at, grown while under the pointer. What is
        // loaded may know better what shape it is.
        let loaded: HashMap<usize, Vec2> = billboards
            .iter()
            .filter(|billboard| selection.is_selected(billboard.image_id))
            .map(|billboard| {
                (
                    billboard.image_id,
                    billboard.content_half_extents(cube_size),
                )
            })
            .collect();
        scene
            .image_points
            .iter()
            .filter(|point| selection.is_selected(point.image_id))
            .flat_map(|point| {
                let half = loaded
                    .get(&point.image_id)
                    .copied()
                    .unwrap_or_else(|| content_half_extents(point.source_size, cube_size))
                    * point.scale
                    * hover.growth(point.image_id);
                picture(shown(point), half)
            })
            .collect()
    };
    let folders: Vec<_> = if everything {
        scene.folders.folders.iter().collect()
    } else {
        selection
            .selected_folders()
            .filter_map(|key| scene.folders.get(key))
            .collect()
    };
    let folder_corners = folders
        .into_iter()
        .filter(|folder| folder.visible)
        .flat_map(|folder| {
            let center = simulation
                .as_deref()
                .and_then(|sim| sim.folder_position(&scene, &folder.key))
                .unwrap_or(folder.center);
            let half = folder.size * 0.5;
            (0..8).map(move |corner| {
                let sign = Vec3::new(
                    if corner & 1 == 0 { -1.0 } else { 1.0 },
                    if corner & 2 == 0 { -1.0 } else { 1.0 },
                    if corner & 4 == 0 { -1.0 } else { 1.0 },
                );
                center + half * sign
            })
        });
    let placeable_corners = placeables
        .iter()
        .filter(|(entity, _, _, visibility)| {
            visibility.get() && (everything || selection.is_placeable_selected(*entity))
        })
        .flat_map(|(_, placeable, pose, _)| placeable.world_corners(pose));
    let corners: Vec<Vec3> = picture_corners
        .into_iter()
        .chain(folder_corners)
        .chain(placeable_corners)
        .collect();
    fly_to_fit(
        &mut flight,
        camera_transform,
        perspective,
        &corners,
        cube_size,
    );
}

/// Starts a flight, without turning, to where `corners` fill the view.
pub(crate) fn fly_to_fit(
    flight: &mut CameraFlight,
    camera_transform: &Transform,
    perspective: &PerspectiveProjection,
    corners: &[Vec3],
    cube_size: f32,
) {
    let Some((center, distance)) = fit_view(
        corners,
        camera_transform.rotation,
        (perspective.fov * 0.5).tan(),
        perspective.aspect_ratio,
    ) else {
        return;
    };
    let distance = distance.max(MIN_FIT_DISTANCE_CUBES * cube_size);
    flight.flight = Some(Flight {
        from: camera_transform.translation,
        to: center - camera_transform.forward() * distance,
        path: Path::Straight { turn: None },
        elapsed: 0.0,
    });
}

/// Starts a flight to `translation`, turning on the way to look along
/// `rotation`.
pub(crate) fn fly_to_pose(
    flight: &mut CameraFlight,
    camera_transform: &Transform,
    translation: Vec3,
    rotation: Quat,
) {
    flight.flight = Some(Flight {
        from: camera_transform.translation,
        to: translation,
        path: Path::Straight {
            turn: Some((camera_transform.rotation, rotation)),
        },
        elapsed: 0.0,
    });
}

/// Carries the camera along its flight, stilling whatever speed it had, or
/// straight to its end while [`Animation::CameraFlights`] does not play.
/// Flying by hand ends it.
pub(crate) fn fly_camera_to_fit(
    real_time: Res<Time<Real>>,
    animations: Res<AnimationSettings>,
    pause_menu: Option<Res<PauseMenuState>>,
    ui_capture: Option<Res<UiInputCapture>>,
    input: ControlInput,
    mut flight: ResMut<CameraFlight>,
    mut camera: Query<(&mut Transform, &mut FlyCamera)>,
) {
    if spatial_viewer_ui::pause_menu_captures_input(pause_menu.as_deref(), ui_capture.as_deref()) {
        return;
    }
    let Some(active) = flight.flight.as_mut() else {
        return;
    };
    let Ok((mut transform, mut fly_camera)) = camera.single_mut() else {
        return;
    };
    if FLIGHT_ENDING_ACTIONS
        .iter()
        .any(|&action| input.pressed(action))
    {
        flight.flight = None;
        return;
    }
    fly_camera.velocity = Vec3::ZERO;
    active.elapsed += animations.animation_seconds(real_time.delta_secs());
    let progress = if animations.plays(Animation::CameraFlights) {
        (active.elapsed / active.duration()).min(1.0)
    } else {
        1.0
    };
    let (translation, rotation) = active.sample(progress);
    transform.translation = translation;
    if let Some(rotation) = rotation {
        // Mouse look runs before the next flight tick. An interrupted turn
        // must resume at the orientation already on screen.
        let (yaw, pitch) = yaw_pitch_from_rotation(rotation);
        fly_camera.yaw = yaw;
        fly_camera.pitch = pitch;
        transform.rotation = fly_camera_rotation(yaw, pitch);
    }
    if progress >= 1.0 {
        flight.flight = None;
    }
}

/// Where to center a view turned by `rotation` on `corners`, and how far
/// back from that center the camera stands so every corner shows, the
/// outermost at the edge of the view. `tan_half_fov` is the tangent of half
/// the vertical field of view; `aspect` is width over height. `None`
/// without corners.
fn fit_view(
    corners: &[Vec3],
    rotation: Quat,
    tan_half_fov: f32,
    aspect: f32,
) -> Option<(Vec3, f32)> {
    let right = rotation * Vec3::X;
    let up = rotation * Vec3::Y;
    let forward = rotation * Vec3::NEG_Z;
    let origin = *corners.first()?;
    let local = |corner: Vec3| {
        let offset = corner - origin;
        Vec3::new(offset.dot(right), offset.dot(up), offset.dot(forward))
    };
    let (low, high) = corners.iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(low, high), &corner| (low.min(local(corner)), high.max(local(corner))),
    );
    let middle = (low + high) * 0.5;
    let center = origin + right * middle.x + up * middle.y + forward * middle.z;
    let tan_half_width = tan_half_fov * aspect;
    let distance = corners
        .iter()
        .map(|&corner| {
            let offset = local(corner) - middle;
            // Nearer corners need the camera further back to fit.
            let across = (offset.x.abs() / tan_half_width).max(offset.y.abs() / tan_half_fov);
            across - offset.z
        })
        .fold(0.0, f32::max);
    Some((center, distance))
}

#[cfg(test)]
impl CameraFlight {
    pub(crate) fn destination(&self) -> Option<Vec3> {
        self.flight.as_ref().map(|flight| flight.to)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changing_horizon_views_keeps_the_collection_in_frame() {
        let center = Vec3::new(100., -6., 4.);
        let facing = |angle: f32, distance: f32| {
            let (x, z) = angle.to_radians().sin_cos();
            Transform::from_translation(center + Vec3::new(x, 0.058, z) * distance)
                .looking_at(center, Vec3::Y)
        };
        let start = facing(329., 7.4);
        let end = facing(229., 6.2);
        let mut flight = CameraFlight::default();
        flight.orbit_to(&start, &end, center);
        let active = flight.flight.unwrap();
        for frame in 0..=60 {
            let (eye, facing) = active.sample(frame as f32 / 60.);
            assert!(
                eye.distance(center) >= 6.19,
                "camera cut inside the row at {eye:?}"
            );
            let target = (center - eye).normalize();
            assert!((facing.unwrap() * Vec3::NEG_Z).dot(target) > 0.999);
        }
        assert_eq!(active.sample(1.).0, end.translation);
    }

    #[test]
    fn interrupting_a_turn_resumes_look_from_the_displayed_pose() {
        use spatial_viewer_ui::{ControlBindings, ControlInputState, TypingFocus};

        let mut clock = Time::<Real>::default();
        clock.advance_by(std::time::Duration::from_millis(70));
        let mut app = App::new();
        app.insert_resource(clock)
            .init_resource::<AnimationSettings>()
            .init_resource::<ControlBindings>()
            .init_resource::<ControlInputState>()
            .init_resource::<TypingFocus>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<CameraFlight>()
            .add_systems(Update, fly_camera_to_fit);
        let camera = app
            .world_mut()
            .spawn((
                Transform::IDENTITY,
                FlyCamera {
                    yaw: 0.,
                    pitch: 0.,
                    sensitivity: 0.002,
                    velocity: Vec3::ZERO,
                    velocity_response: 6.5,
                },
            ))
            .id();
        fly_to_pose(
            &mut app.world_mut().resource_mut::<CameraFlight>(),
            &Transform::IDENTITY,
            Vec3::X,
            fly_camera_rotation(1.5, -0.25),
        );
        app.update();
        assert!(app.world().resource::<CameraFlight>().is_active());
        let shown = app.world().get::<Transform>(camera).unwrap();
        let input = app.world().get::<FlyCamera>(camera).unwrap();
        let resumed = fly_camera_rotation(input.yaw, input.pitch);
        assert!(shown.forward().dot(resumed * Vec3::NEG_Z) > 0.99999);
        assert!(
            shown.up().dot(resumed * Vec3::Y) > 0.99999,
            "horizon rolls when look resumes"
        );
    }

    #[test]
    fn a_square_facing_the_camera_fills_the_narrower_side() {
        let tan_half_fov = (30f32).to_radians().tan();
        let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            .map(|(x, y)| Vec3::new(x + 5.0, y, -20.0));
        let (center, distance) = fit_view(&corners, Quat::IDENTITY, tan_half_fov, 16.0 / 9.0)
            .expect("corners were given");
        assert!(center.distance(Vec3::new(5.0, 0.0, -20.0)) < 1e-4);
        assert!((distance - 1.0 / tan_half_fov).abs() < 1e-4);
    }

    #[test]
    fn a_deep_selection_backs_off_for_its_nearest_corner() {
        let tan_half_fov = 1.0;
        // Two unit squares, one 10 behind the other along the view.
        let corners: Vec<Vec3> = [0.0, -10.0]
            .into_iter()
            .flat_map(|z| [(-1.0, -1.0), (1.0, 1.0)].map(move |(x, y)| Vec3::new(x, y, z)))
            .collect();
        let (center, distance) =
            fit_view(&corners, Quat::IDENTITY, tan_half_fov, 1.0).expect("corners were given");
        assert!(center.distance(Vec3::new(0.0, 0.0, -5.0)) < 1e-4);
        // The near square sits 5 in front of the center.
        assert!((distance - 6.0).abs() < 1e-4);
        assert!(fit_view(&[], Quat::IDENTITY, 1.0, 1.0).is_none());
    }

    #[test]
    fn active_camera_flight_pauses_while_modal_owns_input() {
        use spatial_viewer_ui::{ControlBindings, ControlInputState, TypingFocus};

        let mut clock = Time::<Real>::default();
        clock.advance_by(std::time::Duration::from_millis(70));
        let mut app = App::new();
        app.insert_resource(clock)
            .init_resource::<AnimationSettings>()
            .init_resource::<ControlBindings>()
            .init_resource::<ControlInputState>()
            .init_resource::<TypingFocus>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<PauseMenuState>()
            .insert_resource(UiInputCapture {
                menu_open: true,
                ..default()
            })
            .init_resource::<CameraFlight>()
            .add_systems(Update, fly_camera_to_fit);
        let camera = app
            .world_mut()
            .spawn((
                Transform::IDENTITY,
                FlyCamera {
                    yaw: 0.,
                    pitch: 0.,
                    sensitivity: 0.002,
                    velocity: Vec3::ZERO,
                    velocity_response: 6.5,
                },
            ))
            .id();
        fly_to_pose(
            &mut app.world_mut().resource_mut::<CameraFlight>(),
            &Transform::IDENTITY,
            Vec3::new(10.0, 0.0, 0.0),
            fly_camera_rotation(1.0, 0.0),
        );
        app.update();
        assert_eq!(
            *app.world().get::<Transform>(camera).unwrap(),
            Transform::IDENTITY,
            "an active camera flight must not advance behind a fullscreen modal like 2D Discover"
        );
    }
}
