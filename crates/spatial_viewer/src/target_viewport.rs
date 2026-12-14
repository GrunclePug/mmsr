//! Off-screen, orthographic view of the pinned local neighborhood.
use crate::{create_scene_render_target_image, image_loading::MediaBillboard};
use bevy::{
    camera::{visibility::RenderLayers, RenderTarget, ScalingMode},
    prelude::*,
    ui::RelativeCursorPosition,
};
use spatial_viewer_ui::{
    discovery_panel::{Panel, TargetView},
    PauseMenuState,
};

const SPAN: f32 = 6.8;
#[derive(Component)]
pub(crate) enum Part {
    Camera,
    Seed,
    Ring(u8, Handle<StandardMaterial>),
    Wire,
    Handle,
    Arrow,
    Tip,
    Neighbor(Vec3),
}
#[derive(Resource, Default)]
pub(crate) struct Viewport {
    key: Option<String>,
    frame: u64,
    size: UVec2,
    orbit: Quat,
    drag: Option<Drag>,
}
fn layer() -> RenderLayers {
    RenderLayers::layer(4)
}
#[derive(Clone, Copy)]
struct Drag {
    start: Vec2,
    // A grabbed handle follows the pointer from its original camera-space
    // position. A click elsewhere in the sphere aims at the front surface.
    aim: Option<(Vec2, f32)>,
}
impl Drag {
    fn begin(start: Vec2, orbit: Quat, direction: Vec3) -> Self {
        let handle = orbit.inverse() * direction;
        let aim = if direction != Vec3::ZERO && start.distance(handle.truncate()) <= 0.15 {
            Some((handle.truncate() - start, handle.z.signum()))
        } else if start.length() <= 1.18 {
            Some((Vec2::ZERO, 1.))
        } else {
            None
        };
        Self { start, aim }
    }
    fn pointing(self, local: Vec2, orbit: Quat) -> Option<Vec3> {
        let (offset, sign) = self.aim?;
        let xy = (local + offset).clamp_length_max(1.);
        Some(orbit * xy.extend(sign * (1. - xy.length_squared()).max(0.).sqrt()))
    }
}

fn spawn_scene(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    texture: Handle<Image>,
    output: Handle<Image>,
) {
    commands.spawn((
        Part::Camera,
        layer(),
        Camera3d::default(),
        Camera {
            order: -3,
            clear_color: ClearColorConfig::Custom(Color::srgb(0.035, 0.055, 0.075)),
            ..default()
        },
        RenderTarget::Image(output.into()),
        Projection::Orthographic(OrthographicProjection {
            scaling_mode: ScalingMode::AutoMin {
                min_width: SPAN,
                min_height: SPAN,
            },
            ..OrthographicProjection::default_3d()
        }),
        Transform::from_xyz(0., 0., 10.),
    ));
    let seed = materials.add(StandardMaterial {
        base_color_texture: Some(texture),
        unlit: true,
        alpha_mode: AlphaMode::Mask(0.1),
        ..default()
    });
    commands.spawn((
        Part::Seed,
        layer(),
        Mesh3d(meshes.add(Rectangle::new(1.45, 1.45))),
        MeshMaterial3d(seed),
    ));
    let accent = materials.add(StandardMaterial {
        base_color: Color::srgb(1., 0.72, 0.18),
        unlit: true,
        ..default()
    });
    for (kind, mesh) in [
        (Part::Arrow, Mesh::from(Cylinder::new(0.035, 1.))),
        (Part::Tip, Mesh::from(Cone::new(0.11, 0.24))),
        (Part::Handle, Mesh::from(Sphere::new(0.135))),
    ] {
        commands.spawn((
            kind,
            layer(),
            Mesh3d(meshes.add(mesh)),
            MeshMaterial3d(accent.clone()),
        ));
    }
    let ring = meshes.add(Torus::new(0.994, 1.006));
    for i in 1..=3 {
        let mat = materials.add(StandardMaterial {
            base_color: Color::srgb(0.14, 0.36, 0.41),
            unlit: true,
            ..default()
        });
        commands.spawn((
            Part::Ring(i, mat.clone()),
            layer(),
            Mesh3d(ring.clone()),
            MeshMaterial3d(mat),
            Transform::from_scale(Vec3::splat(i as f32)),
        ));
    }
    for (axis, color) in [
        (Vec3::X, Color::srgb(0.86, 0.34, 0.29)),
        (Vec3::Y, Color::srgb(0.36, 0.8, 0.53)),
        (Vec3::Z, Color::srgb(0.28, 0.56, 0.98)),
    ] {
        let mat = materials.add(StandardMaterial {
            base_color: color,
            unlit: true,
            ..default()
        });
        commands.spawn((
            Part::Wire,
            layer(),
            Mesh3d(ring.clone()),
            MeshMaterial3d(mat),
            Transform::from_rotation(Quat::from_rotation_arc(Vec3::Y, axis)),
        ));
    }
}
type SceneParts<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Part,
        &'static mut Transform,
        &'static mut Visibility,
        Option<(&'static mut Camera, &'static mut RenderTarget)>,
    ),
>;
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive(
    mut commands: Commands,
    mut viewport: ResMut<Viewport>,
    mut panel: ResMut<Panel>,
    pause: Res<PauseMenuState>,
    mut ui: Query<(&ComputedNode, &RelativeCursorPosition, &mut ImageNode), With<TargetView>>,
    buttons: spatial_viewer_ui::UiPointerInput,
    mut parts: SceneParts,
    billboards: Query<&MediaBillboard>,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let visible = pause.discovering() && panel.targeting();
    let Ok((node, cursor, mut image)) = ui.single_mut() else {
        for (_, _, _, _, camera) in &mut parts {
            if let Some((mut camera, _)) = camera {
                camera.is_active = false;
            }
        }
        return;
    };
    let size = node.size().as_uvec2();
    if !visible || size.min_element() == 0 {
        viewport.drag = None;
        for (entity, _, _, _, camera) in &mut parts {
            if let Some((mut camera, _)) = camera {
                camera.is_active = false;
            }
            if !pause.discovering() || panel.target.is_none() {
                commands.entity(entity).despawn();
            }
        }
        if !pause.discovering() || panel.target.is_none() {
            image.image = default();
            *viewport = default();
        }
        return;
    }
    let editor = panel.target.as_mut().unwrap();
    let resize = size != viewport.size;
    if resize {
        image.image = images.add(create_scene_render_target_image(size));
        viewport.size = size;
    }
    if viewport.key.as_ref() != Some(&editor.point_key) {
        for (entity, ..) in &parts {
            commands.entity(entity).despawn();
        }
        viewport.key = None;
        viewport.drag = None;
        let Some(texture) = billboards
            .iter()
            .find(|b| b.point_key.as_deref() == Some(&editor.point_key))
            .and_then(|b| b.surface_assets.texture_handle.clone())
        else {
            editor.waiting_for_texture = true;
            return;
        };
        editor.waiting_for_texture = false;
        spawn_scene(
            &mut commands,
            &mut meshes,
            &mut materials,
            texture,
            image.image.clone(),
        );
        viewport.key = Some(editor.point_key.clone());
        viewport.frame = 0;
        viewport.orbit = Quat::from_rotation_y(0.42) * Quat::from_rotation_x(-0.23);
        return;
    }
    if buttons.primary_just_released() {
        viewport.drag = None;
    }
    if let Some(p) = cursor.normalized {
        let local = p * node.size() * Vec2::new(1., -1.) * (SPAN / node.size().min_element());
        if cursor.cursor_over() && buttons.primary_just_pressed() {
            let direction =
                Vec3::from_array(editor.live().direction_xyz.map(|x| x as f32)).normalize_or_zero();
            viewport.drag = Some(Drag::begin(local, viewport.orbit, direction));
        }
        if let Some(drag) = viewport.drag {
            if let Some(direction) = drag.pointing(local, viewport.orbit) {
                editor.set_direction(direction.as_dvec3().to_array());
            } else {
                let delta = local - drag.start;
                viewport.orbit = (viewport.orbit
                    * Quat::from_rotation_y(-delta.x * 0.5)
                    * Quat::from_rotation_x(delta.y * 0.5))
                .normalize();
                viewport.drag = Some(Drag {
                    start: local,
                    ..drag
                });
            }
        }
    }
    let orbit = viewport.orbit;
    let direction =
        Vec3::from_array(editor.live().direction_xyz.map(|x| x as f32)).normalize_or_zero();
    let revision = editor.info.as_ref().map_or(0, |i| i.frame_revision);
    for (entity, part, mut transform, mut visibility, camera) in &mut parts {
        match part {
            Part::Camera => {
                if let Some((mut camera, mut output)) = camera {
                    camera.is_active = true;
                    if resize {
                        *output = RenderTarget::Image(image.image.clone().into());
                    }
                }
                *transform =
                    Transform::from_translation(orbit * (Vec3::Z * 10.)).with_rotation(orbit);
            }
            Part::Seed => transform.rotation = orbit,
            Part::Ring(level, material) => {
                *visibility = if *level > 1 && node.size().min_element() / SPAN < 32. {
                    Visibility::Hidden
                } else {
                    Visibility::Visible
                };
                transform.rotation = orbit * Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
                let color = if editor.force >= f64::from(*level) {
                    Color::srgb(0.21, 0.74, 0.73)
                } else {
                    Color::srgb(0.14, 0.36, 0.41)
                };
                if materials
                    .get(material)
                    .is_some_and(|m| m.base_color != color)
                {
                    materials.get_mut(material).unwrap().base_color = color;
                }
            }
            Part::Arrow | Part::Tip | Part::Handle => {
                *visibility = if direction == Vec3::ZERO {
                    Visibility::Hidden
                } else {
                    Visibility::Visible
                };
                if direction != Vec3::ZERO {
                    transform.rotation = Quat::from_rotation_arc(Vec3::Y, direction);
                    transform.translation = direction
                        * match part {
                            Part::Arrow => 0.5,
                            Part::Tip => 0.86,
                            _ => 1.,
                        };
                }
            }
            Part::Neighbor(position) => {
                if revision != viewport.frame {
                    commands.entity(entity).despawn();
                }
                transform.translation = *position;
                *visibility = if editor.show_neighbors {
                    Visibility::Visible
                } else {
                    Visibility::Hidden
                };
            }
            Part::Wire => {}
        }
    }
    if revision != viewport.frame {
        viewport.frame = revision;
        if let Some(info) = &editor.info {
            let mesh = meshes.add(Sphere::new(0.052));
            let mat = materials.add(StandardMaterial {
                base_color: Color::srgb(0.65, 0.92, 1.),
                unlit: true,
                ..default()
            });
            let positions: Vec<_> = info
                .neighbors
                .iter()
                .map(|n| Vec3::from_array(n.position.map(|x| x as f32)))
                .collect();
            let radius = positions
                .iter()
                .map(|v| v.length())
                .fold(1e-6_f32, f32::max);
            for p in positions {
                commands.spawn((
                    Part::Neighbor(p * (3. / radius)),
                    layer(),
                    Mesh3d(mesh.clone()),
                    MeshMaterial3d(mat.clone()),
                    Visibility::Hidden,
                ));
            }
        }
    }
}

#[test]
fn target_viewport_isolates_layers_and_disables_the_hidden_camera() {
    use spatial_api::CrawlerOffer;
    use spatial_viewer_ui::{Action, ControlBindings, Input};
    let Input::Mouse(primary) = ControlBindings::default()
        .chords(Action::Select)
        .next()
        .unwrap()
        .input
    else {
        panic!("expected a pointer binding")
    };
    let mut app = App::new();
    app.init_resource::<Viewport>()
        .init_resource::<Panel>()
        .init_resource::<PauseMenuState>()
        .init_resource::<ButtonInput<MouseButton>>()
        .init_resource::<Assets<Image>>()
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .add_systems(Update, drive);
    let w = app.world_mut();
    w.resource_mut::<PauseMenuState>().open_discovery();
    let mut panel = w.resource_mut::<Panel>();
    panel.offer.semantic_target = true;
    panel.offer.crawlers.push(CrawlerOffer {
        generation: (1, 1),
        plugin_id: "gallery".into(),
        label: "Photos".into(),
    });
    panel.open_target("s".into());
    panel.target.as_mut().unwrap().info = Some(spatial_api::TargetSessionInfo {
        frame_revision: 1,
        neighbors: vec![spatial_api::TargetNeighbor {
            key: "n".into(),
            position: [1., 0., 0.],
        }],
        ..default()
    });
    let view = w
        .spawn((
            TargetView,
            ComputedNode {
                size: Vec2::new(640., 320.),
                ..default()
            },
            RelativeCursorPosition::default(),
            ImageNode::default(),
        ))
        .id();
    app.update();
    let w = app.world_mut();
    assert!(
        w.resource::<Panel>()
            .target
            .as_ref()
            .unwrap()
            .waiting_for_texture
    );
    w.spawn(MediaBillboard {
        image_id: 1,
        point_key: Some("s".into()),
        primary_rev: 1,
        settings_key: "s".into(),
        path: "s".into(),
        is_video: false,
        duration_seconds: None,
        source_size: None,
        texture_side: 32,
        surface_assets: crate::image_loading::BillboardSurfaceAssets {
            texture_handle: Some(default()),
            ..default()
        },
    });
    app.update();
    app.update();
    let w = app.world_mut();
    assert!(w.query::<&Camera>().single(w).unwrap().is_active);
    let mut count = 0;
    for (_, layers) in w.query::<(&Part, Option<&RenderLayers>)>().iter(w) {
        assert_eq!(layers, Some(&RenderLayers::layer(4)));
        count += 1;
    }
    assert_eq!(count, 12);
    assert!(
        !w.resource::<Panel>()
            .target
            .as_ref()
            .unwrap()
            .waiting_for_texture
    );
    w.get_mut::<ComputedNode>(view).unwrap().size = Vec2::splat(160.);
    app.update();
    let w = app.world_mut();
    for (part, visibility) in w.query::<(&Part, &Visibility)>().iter(w) {
        if let Part::Ring(level, _) = part {
            assert_eq!(*visibility == Visibility::Hidden, *level > 1);
        }
    }
    let previous = w.get::<ImageNode>(view).unwrap().image.clone();
    w.get_mut::<ComputedNode>(view).unwrap().size = Vec2::splat(400.);
    app.update();
    let w = app.world_mut();
    assert_ne!(previous, w.get::<ImageNode>(view).unwrap().image);
    let initial = w.resource::<Viewport>().orbit;
    *w.get_mut::<RelativeCursorPosition>(view).unwrap() = RelativeCursorPosition {
        normalized: Some(Vec2::new(0.4, 0.)),
        cursor_over: true,
    };
    w.resource_mut::<ButtonInput<MouseButton>>().press(primary);
    app.update();
    let w = app.world_mut();
    w.resource_mut::<ButtonInput<MouseButton>>().clear();
    w.get_mut::<RelativeCursorPosition>(view)
        .unwrap()
        .normalized = Some(Vec2::new(0.3, 0.1));
    app.update();
    let w = app.world_mut();
    assert_ne!(w.resource::<Viewport>().orbit, initial);
    assert_eq!(
        w.resource::<Panel>()
            .target
            .as_ref()
            .unwrap()
            .live()
            .direction_xyz,
        [1., 0., 0.]
    );
    w.resource_mut::<ButtonInput<MouseButton>>().reset(primary);
    w.resource_mut::<ButtonInput<MouseButton>>().press(primary);
    w.get_mut::<RelativeCursorPosition>(view)
        .unwrap()
        .normalized = Some(Vec2::ZERO);
    app.update();
    let w = app.world_mut();
    assert_ne!(
        w.resource::<Panel>()
            .target
            .as_ref()
            .unwrap()
            .live()
            .direction_xyz,
        [1., 0., 0.]
    );
    w.resource_mut::<Panel>().target.as_mut().unwrap().visible = false;
    app.update();
    let w = app.world_mut();
    assert!(!w.query::<&Camera>().single(w).unwrap().is_active);
}

#[test]
fn target_viewport_grab_preserves_both_hemispheres() {
    let orbit = Quat::from_rotation_y(0.42) * Quat::from_rotation_x(-0.23);
    for direction in [-Vec3::Z, -Vec3::X, -Vec3::Y, Vec3::Z] {
        let projected = (orbit.inverse() * direction).truncate();
        for p in [projected, projected + Vec2::splat(0.03)] {
            let drag = Drag::begin(p, orbit, direction);
            let aimed = drag.pointing(p, orbit).unwrap();
            assert!(
                aimed.distance(direction) < 1e-6,
                "{direction:?} became {aimed:?}"
            );
            assert!(
                drag.pointing(p + Vec2::X * 0.001, orbit)
                    .unwrap()
                    .distance(direction)
                    < 0.01
            );
        }
    }
}
