//! A loaded picture participates in indirect light and casts a ray-traced
//! shadow without changing the unlit material used to show the photograph.

use crate::{graphics::Lighting, image_loading::MediaBillboard, ExplorerScene, FlyCamera};
use bevy::{
    light::SunDisk, platform::collections::HashMap, prelude::*, solari::prelude::RaytracingMesh3d,
};
use spatial_viewer_ui::scenery::ScenerySettings;

use super::{
    render::{sun_direction, tint},
    terrain, Simulation,
};

const MAX_PICTURES: usize = 256;

#[derive(Component)]
struct RayPicture;

#[derive(Default)]
struct AssetsForRays {
    sheet: Option<(f32, Handle<Mesh>)>,
    hot: Option<Handle<StandardMaterial>>,
    fill: Option<Entity>,
}

pub(super) fn register(app: &mut App) {
    // After switching to raster, run once more to retire the scene proxies.
    app.add_systems(
        Update,
        prepare
            .after(crate::apply_billboard_visibility)
            .run_if(|lighting: Res<Lighting>| lighting.ray_traced || lighting.is_changed()),
    );
}

#[allow(clippy::too_many_arguments)]
fn prepare(
    mut commands: Commands,
    scene: Res<ExplorerScene>,
    settings: Res<ScenerySettings>,
    lighting: Res<Lighting>,
    simulation: Res<Simulation>,
    mut cache: Local<AssetsForRays>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    pictures: Query<(&MediaBillboard, &Transform, &Visibility)>,
    camera: Query<&Transform, With<FlyCamera>>,
    proxies: Query<
        (
            Entity,
            &ChildOf,
            &RaytracingMesh3d,
            &MeshMaterial3d<StandardMaterial>,
        ),
        With<RayPicture>,
    >,
) {
    if !lighting.ray_traced {
        if let Some(fill) = cache.fill.take() {
            commands.entity(fill).despawn();
        }
        for (proxy, ..) in &proxies {
            commands.entity(proxy).despawn();
        }
        cache.sheet = None;
        cache.hot = None;
        return;
    }
    // Solari traces directional and emissive lights. A broad, sky-colored
    // source opposite the sun supplies soft fill in the chosen shadow color.
    if settings.is_changed() || cache.fill.is_none() {
        let direction = sun_direction(&settings);
        let fill = cache
            .fill
            .get_or_insert_with(|| commands.spawn_empty().id());
        commands.entity(*fill).insert((
            DirectionalLight {
                color: tint(settings.shadow),
                illuminance: 300.0 + 1700.0 * settings.sunlight,
                shadows_enabled: false,
                ..default()
            },
            SunDisk {
                angular_size: 1.65,
                intensity: 1.,
            },
            Transform::IDENTITY.looking_to(Vec3::new(direction.x, -1.0, direction.z), Vec3::Y),
        ));
    }
    let unit = scene.billboard_world_size;
    if cache.sheet.as_ref().is_none_or(|(size, _)| *size != unit) {
        cache.sheet = Some((unit, meshes.add(terrain::picture(unit))));
    }
    let Ok(camera) = camera.single() else { return };
    let mut visible: Vec<_> = pictures
        .iter()
        .filter_map(|(picture, pose, visibility)| {
            if *visibility == Visibility::Hidden {
                return None;
            }
            let assets = &picture.surface_assets;
            Some((
                pose.translation.distance_squared(camera.translation),
                picture.image_id,
                assets.entity?,
                assets.material_handle.as_ref()?,
            ))
        })
        .collect();
    if visible.len() > MAX_PICTURES {
        visible.select_nth_unstable_by(MAX_PICTURES, |a, b| {
            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
        });
        visible.truncate(MAX_PICTURES);
    }
    let mut existing: HashMap<_, _> = proxies
        .iter()
        .map(|(proxy, parent, mesh, material)| (parent.parent(), (proxy, &mesh.0, &material.0)))
        .collect();
    let AssetsForRays { sheet, hot, .. } = &mut *cache;
    let sheet = &sheet.as_ref().unwrap().1;
    for (_, id, surface, material) in visible {
        let material: &Handle<StandardMaterial> = if simulation.burning.contains(&id) {
            hot.get_or_insert_with(|| {
                materials.add(StandardMaterial {
                    emissive: tint([255, 96, 17]).to_linear() * 6200.,
                    ..default()
                })
            })
        } else {
            material
        };
        let proxy = match existing.remove(&surface) {
            Some((_, old_mesh, old_material)) if old_mesh == sheet && old_material == material => {
                continue
            }
            Some((entity, ..)) => entity,
            None => commands.spawn((RayPicture, ChildOf(surface))).id(),
        };
        // The surface already carries the exact crop, scale and facing. Only
        // the ray mesh is attached here. There is no second raster draw.
        commands.entity(proxy).insert((
            RaytracingMesh3d(sheet.clone()),
            MeshMaterial3d(material.clone()),
        ));
    }
    for (proxy, ..) in existing.into_values() {
        commands.entity(proxy).despawn();
    }
}
