//! Scene-space paths and camera navigation along their waypoints.

use bevy::{math::primitives::Cuboid, prelude::*};
use spatial_api::TrajectoryPath;
use spatial_viewer_ui::{Action, ControlInput, ControlPanelState, PauseMenuState};

use crate::{
    fit_view::{fly_to_fit, manual_camera_input, CameraFlight},
    session_stream::{cube_to_world, SessionStreamTask},
    ExplorerScene, FlyCamera,
};

#[derive(Resource, Default)]
pub(crate) struct TrajectoryPaths {
    paths: Vec<TrajectoryPath>,
    revision: u64,
    current: Option<usize>,
    playing: bool,
}

impl TrajectoryPaths {
    pub(crate) fn set_paths(&mut self, paths: Vec<TrajectoryPath>) {
        if self.paths == paths {
            return;
        }
        let old_path = self.active_path().map(|(_, path)| path);
        let new_path = active_path(&paths).map(|(_, path)| path);
        if old_path.map(|path| &path.id) != new_path.map(|path| &path.id) {
            self.current = None;
            self.playing = false;
        }
        if self
            .current
            .is_some_and(|index| new_path.is_none_or(|path| index >= path.points.len()))
        {
            self.current = None;
            self.playing = false;
        }
        self.paths = paths;
        self.revision += 1;
    }

    pub(crate) fn reset(&mut self) {
        self.set_paths(Vec::new());
        self.current = None;
        self.playing = false;
    }

    fn active_path(&self) -> Option<(usize, &TrajectoryPath)> {
        active_path(&self.paths)
    }

    fn step(&mut self, forward: bool) -> Option<[f32; 3]> {
        let (_, path) = self.active_path()?;
        let last = path.points.len() - 1;
        let next = match (forward, self.current) {
            (true, None | Some(_)) => {
                self.current
                    .map_or(0, |index| if index == last { 0 } else { index + 1 })
            }
            (false, None | Some(0)) => last,
            (false, Some(index)) => index - 1,
        };
        let point = path.points[next];
        self.current = Some(next);
        Some(point)
    }
}

fn active_path(paths: &[TrajectoryPath]) -> Option<(usize, &TrajectoryPath)> {
    paths
        .iter()
        .enumerate()
        .find(|(_, path)| path.active)
        .or_else(|| paths.first().map(|path| (0, path)))
        .filter(|(_, path)| !path.points.is_empty())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn handle_trajectory_actions(
    session: Option<Res<SessionStreamTask>>,
    input: ControlInput,
    pause: Res<PauseMenuState>,
    ui_capture: Option<Res<spatial_viewer_ui::UiInputCapture>>,
    scene: Res<ExplorerScene>,
    mut controls: ResMut<ControlPanelState>,
    mut paths: ResMut<TrajectoryPaths>,
    mut flight: ResMut<CameraFlight>,
    camera: Query<(&Transform, &Projection), With<FlyCamera>>,
) {
    if session.is_none()
        || spatial_viewer_ui::pause_menu_captures_input(Some(&pause), ui_capture.as_deref())
    {
        return;
    }
    if input.just_pressed(Action::TrajectoryBookmark)
        && controls.panel().find("record_waypoint").is_some()
    {
        controls.submit(Some("record_waypoint".to_owned()));
    }
    if manual_camera_input(&input) {
        if paths.playing {
            paths.playing = false;
            flight.cancel();
        }
        return;
    }
    let step = if input.just_pressed(Action::TrajectoryNextWaypoint) {
        Some(true)
    } else if input.just_pressed(Action::TrajectoryPrevWaypoint) {
        Some(false)
    } else {
        None
    };
    let toggle = input.just_pressed(Action::TrajectoryPlayPause);
    if toggle {
        paths.playing = !paths.playing && paths.active_path().is_some();
        if !paths.playing {
            flight.cancel();
        }
    }
    let advance = paths.playing && !flight.is_active();
    if step.is_none() && !advance {
        return;
    }
    let Ok((camera, Projection::Perspective(perspective))) = camera.single() else {
        return;
    };
    if let Some(point) = paths.step(step.unwrap_or(true)) {
        let center = cube_to_world(point, &scene);
        let right = camera.right() * (0.5 * scene.billboard_world_size);
        let up = camera.up() * (0.5 * scene.billboard_world_size);
        let frame = [
            center - right - up,
            center + right - up,
            center - right + up,
            center + right + up,
        ];
        fly_to_fit(
            &mut flight,
            camera,
            perspective,
            &frame,
            scene.billboard_world_size,
        );
    }
}

#[derive(Component)]
pub(crate) struct WaypointBead {
    path: usize,
    waypoint: usize,
    normal: Handle<StandardMaterial>,
}

#[derive(Default)]
pub(crate) struct TrajectoryOverlay {
    layout: Option<(u64, Vec3, f32)>,
    selected: Option<(usize, usize)>,
    entities: Vec<Entity>,
    segments: Option<Handle<Mesh>>,
    beads: Option<Handle<Mesh>>,
    highlight: Option<Handle<StandardMaterial>>,
    colors: Vec<Handle<StandardMaterial>>,
}

fn path_color(path: &TrajectoryPath) -> Color {
    let mut color = path.color.unwrap_or(if path.active {
        [0.35, 0.86, 1.0, 1.0]
    } else {
        [0.40, 0.52, 0.65, 1.0]
    });
    if path.active && path.color.is_some() {
        for channel in &mut color[..3] {
            *channel = channel.mul_add(0.75, 0.25);
        }
    }
    #[allow(clippy::disallowed_methods)]
    Color::srgba(color[0], color[1], color[2], color[3])
}

fn rail_material(color: Color) -> StandardMaterial {
    StandardMaterial {
        base_color: color,
        unlit: true,
        alpha_mode: if color.alpha() < 1.0 {
            AlphaMode::Blend
        } else {
            AlphaMode::Opaque
        },
        ..default()
    }
}

pub(crate) fn sync_trajectory_overlay(
    mut commands: Commands,
    paths: Res<TrajectoryPaths>,
    scene: Res<ExplorerScene>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut overlay: Local<TrajectoryOverlay>,
    mut markers: Query<(
        &WaypointBead,
        &mut MeshMaterial3d<StandardMaterial>,
        &mut Transform,
    )>,
) {
    let layout = (
        paths.revision,
        scene.folders.origin,
        scene.billboard_world_size,
    );
    let selected = paths
        .active_path()
        .zip(paths.current)
        .map(|((index, _), waypoint)| (index, waypoint));
    let size = scene.billboard_world_size;
    let bead_size = |highlighted| {
        if highlighted {
            size * 0.14
        } else {
            size * 0.075
        }
    };
    if overlay.layout == Some(layout) {
        if selected != overlay.selected {
            if let Some(highlight) = &overlay.highlight {
                for (bead, mut material, mut transform) in &mut markers {
                    let selected_now = Some((bead.path, bead.waypoint)) == selected;
                    let selected_before = Some((bead.path, bead.waypoint)) == overlay.selected;
                    if selected_now != selected_before {
                        material.0 = if selected_now {
                            highlight
                        } else {
                            &bead.normal
                        }
                        .clone();
                        transform.scale = Vec3::splat(bead_size(selected_now));
                    }
                }
            }
            overlay.selected = selected;
        }
        return;
    }
    overlay.layout = Some(layout);
    overlay.selected = selected;
    for entity in overlay.entities.drain(..) {
        commands.entity(entity).despawn();
    }
    for material in overlay.colors.drain(..) {
        materials.remove(material.id());
    }
    if paths.paths.is_empty() {
        return;
    }

    let segment = overlay
        .segments
        .get_or_insert_with(|| meshes.add(Cuboid::from_size(Vec3::ONE)))
        .clone();
    let bead = overlay
        .beads
        .get_or_insert_with(|| meshes.add(Sphere::new(1.0).mesh().uv(10, 6)))
        .clone();
    #[allow(clippy::disallowed_methods)]
    let highlight_color = Color::srgb(1.0, 0.93, 0.65);
    let highlight = overlay
        .highlight
        .get_or_insert_with(|| materials.add(rail_material(highlight_color)))
        .clone();
    for (index, path) in paths.paths.iter().enumerate() {
        let color = materials.add(rail_material(path_color(path)));
        let width = size * if path.active { 0.023 } else { 0.012 };
        for window in path.points.windows(2) {
            let start = cube_to_world(window[0], &scene);
            let end = cube_to_world(window[1], &scene);
            let offset = end - start;
            let Some(direction) = offset.try_normalize() else {
                continue;
            };
            overlay.entities.push(
                commands
                    .spawn((
                        Mesh3d(segment.clone()),
                        MeshMaterial3d(color.clone()),
                        Transform {
                            translation: (start + end) * 0.5,
                            rotation: Quat::from_rotation_arc(Vec3::Y, direction),
                            scale: Vec3::new(width, offset.length(), width),
                        },
                    ))
                    .id(),
            );
        }
        for (waypoint, &point) in path.points.iter().enumerate() {
            let selected = selected == Some((index, waypoint));
            overlay.entities.push(
                commands
                    .spawn((
                        WaypointBead {
                            path: index,
                            waypoint,
                            normal: color.clone(),
                        },
                        Mesh3d(bead.clone()),
                        MeshMaterial3d(if selected {
                            highlight.clone()
                        } else {
                            color.clone()
                        }),
                        Transform::from_translation(cube_to_world(point, &scene))
                            .with_scale(Vec3::splat(bead_size(selected))),
                    ))
                    .id(),
            );
        }
        overlay.colors.push(color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_api::{HealthResponse, CAPABILITY_SESSION_VIEWPORT};
    use spatial_viewer_ui::{ControlBindings, ControlInputState, Input, TypingFocus};

    fn path(id: &str, active: bool) -> TrajectoryPath {
        TrajectoryPath {
            id: id.to_owned(),
            label: None,
            points: vec![[0.0; 3], [2.0, 0.0, 0.0]],
            active,
            color: Some([0.1, 0.4, 0.8, 1.0]),
        }
    }

    #[test]
    fn overlay_builds_depth_writing_meshes_in_cube_space_and_reuses_them() {
        let mut app = App::new();
        let mut scene = crate::tests::test_scene();
        scene.billboard_world_size = 4.0;
        scene.folders.origin = Vec3::Z * 3.0;
        let mut paths = TrajectoryPaths::default();
        paths.set_paths(vec![path("rail", true)]);
        app.insert_resource(scene)
            .insert_resource(paths)
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .add_systems(Update, sync_trajectory_overlay);
        app.update();

        let world = app.world_mut();
        let mut all = world.query::<(
            Entity,
            &Transform,
            &MeshMaterial3d<StandardMaterial>,
            Option<&WaypointBead>,
        )>();
        let mut entities = Vec::new();
        for (entity, transform, material, bead) in all.iter(world) {
            entities.push(entity);
            let material = world
                .resource::<Assets<StandardMaterial>>()
                .get(material.id())
                .unwrap();
            assert!(material.unlit);
            assert_eq!(material.alpha_mode, AlphaMode::Opaque);
            if let Some(bead) = bead {
                assert_eq!(
                    transform.translation,
                    Vec3::Z * 3.0 + Vec3::X * (bead.waypoint as f32 * 8.0)
                );
            } else {
                assert_eq!(transform.translation, Vec3::new(4.0, 0.0, 3.0));
                assert_eq!(transform.scale.y, 8.0);
                assert!((transform.rotation * Vec3::Y - Vec3::X).length() < 0.001);
            }
        }
        assert_eq!(entities.len(), 3);

        app.world_mut().resource_mut::<TrajectoryPaths>().step(true);
        app.update();
        assert!(entities
            .iter()
            .all(|entity| app.world().get_entity(*entity).is_ok()));
        let world = app.world_mut();
        let mut beads = world.query::<(&WaypointBead, &Transform)>();
        assert!(beads.iter(world).all(|(bead, transform)| {
            let scale = if bead.waypoint == 0 { 0.56 } else { 0.3 };
            (transform.scale.x - scale).abs() < 0.001
        }));
        app.world_mut()
            .resource_mut::<ExplorerScene>()
            .folders
            .origin += Vec3::X;
        app.update();
        assert!(entities
            .iter()
            .all(|entity| app.world().get_entity(*entity).is_err()));
        assert_eq!(app.world().resource::<Assets<Mesh>>().len(), 2);
    }

    pub(crate) fn press(app: &mut App, action: Action) {
        let chords = app.world().resource::<ControlBindings>().slots(action);
        let Input::Key(code) = chords[0].unwrap().input else {
            panic!("expected key binding");
        };
        let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        keys.reset_all();
        keys.press(code);
    }

    #[test]
    fn rail_actions_step_play_pause_and_submit_a_bookmark() {
        let mut app = App::new();
        let mut paths = TrajectoryPaths::default();
        let mut other = path("other", false);
        other.points.truncate(1);
        paths.set_paths(vec![other, path("active", true)]);
        let mut controls = ControlPanelState::default();
        let panel = serde_json::from_value(serde_json::json!({
            "revision": 1,
            "widgets": [{"kind": "button", "id": "record_waypoint", "label": "Record waypoint"}],
        }))
        .unwrap();
        controls.apply_panel(panel, 0, 0);
        let mut pause = PauseMenuState::default();
        pause.resume();
        app.insert_resource(paths)
            .insert_resource(controls)
            .insert_resource(pause)
            .insert_resource(crate::tests::test_scene())
            .insert_resource(
                SessionStreamTask::from_health(
                    HealthResponse {
                        status: "ok".to_owned(),
                        capabilities: vec![CAPABILITY_SESSION_VIEWPORT.to_owned()],
                    },
                    None,
                )
                .unwrap(),
            )
            .init_resource::<ControlBindings>()
            .init_resource::<ControlInputState>()
            .init_resource::<TypingFocus>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<CameraFlight>()
            .add_systems(Update, handle_trajectory_actions);
        app.world_mut().spawn((
            Transform::default(),
            Projection::default(),
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.0,
                velocity: Vec3::ZERO,
                velocity_response: 1.0,
            },
        ));

        press(&mut app, Action::TrajectoryNextWaypoint);
        app.update();
        assert_eq!(app.world().resource::<TrajectoryPaths>().current, Some(0));
        assert!(app.world().resource::<CameraFlight>().is_active());

        press(&mut app, Action::TrajectoryPrevWaypoint);
        app.update();
        assert_eq!(app.world().resource::<TrajectoryPaths>().current, Some(1));

        press(&mut app, Action::TrajectoryPlayPause);
        app.update();
        assert!(app.world().resource::<TrajectoryPaths>().playing);
        app.world_mut().resource_mut::<CameraFlight>().cancel();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        app.update();
        assert_eq!(app.world().resource::<TrajectoryPaths>().current, Some(0));

        press(&mut app, Action::TrajectoryPlayPause);
        app.update();
        assert!(!app.world().resource::<TrajectoryPaths>().playing);
        assert!(!app.world().resource::<CameraFlight>().is_active());

        press(&mut app, Action::TrajectoryPlayPause);
        app.update();
        press(&mut app, Action::MoveForward);
        app.update();
        assert!(!app.world().resource::<TrajectoryPaths>().playing);

        press(&mut app, Action::TrajectoryBookmark);
        app.update();
        let submission = app
            .world_mut()
            .resource_mut::<ControlPanelState>()
            .take_pending_submit()
            .unwrap();
        assert_eq!(submission.activated.as_deref(), Some("record_waypoint"));
    }
}
