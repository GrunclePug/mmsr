//! Procedural fire on a separate, depth-tested sheet. The source texture,
//! video and catalog files never change. Flame lights are shared with water.

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

use bevy::{
    asset::embedded_asset, ecs::system::SystemParam, light::NotShadowCaster, prelude::*,
    render::render_resource::AsBindGroup, shader::ShaderRef,
};
use spatial_viewer_ui::{BillboardFacingSettings, ControlPanelState};

use super::Simulation;
use crate::{
    base_atlas::BaseBillboardAtlas,
    folders::{face_camera, BillboardHover, FolderKey},
    image_loading::{content_half_extents, ImageLoadingState, MediaBillboard},
    manual_spacing::ImagePointIndex,
    ExplorerScene, FlyCamera,
};

pub(super) const LIGHTS: usize = 4;

#[derive(Resource, Default)]
pub(super) struct Firelight(pub [Vec4; LIGHTS]);

pub(super) struct FirePlugin;

impl Plugin for FirePlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "fire.wgsl");
        app.init_resource::<Firelight>()
            .add_plugins(MaterialPlugin::<Flame>::default())
            .add_systems(Update, draw.after(crate::apply_billboard_visibility));
    }
}

#[derive(Asset, TypePath, AsBindGroup, Clone)]
struct Flame {
    #[uniform(0)]
    phase: Vec4,
}

impl Material for Flame {
    fn fragment_shader() -> ShaderRef {
        "embedded://spatial_viewer/scenery/fire.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }

    fn enable_prepass() -> bool {
        false
    }
    fn enable_shadows() -> bool {
        false
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum FlameTarget {
    Image(usize),
    Folder(FolderKey),
}

#[derive(Default)]
struct Flames {
    mesh: Option<Handle<Mesh>>,
    sheets: BTreeMap<FlameTarget, Entity>,
}

#[derive(SystemParam)]
struct Pictures<'w, 's> {
    scene: Res<'w, ExplorerScene>,
    index: Res<'w, ImagePointIndex>,
    loading: Res<'w, ImageLoadingState>,
    heroes: Query<
        'w,
        's,
        (
            &'static MediaBillboard,
            &'static Transform,
            &'static Visibility,
        ),
    >,
    base: Option<Res<'w, BaseBillboardAtlas>>,
    cameras: Query<'w, 's, &'static Transform, With<FlyCamera>>,
    facing: Res<'w, BillboardFacingSettings>,
    hover: Res<'w, BillboardHover>,
    controls: Res<'w, ControlPanelState>,
    sim: Res<'w, Simulation>,
}

impl Pictures<'_, '_> {
    fn visible(&self, id: usize) -> Option<(Transform, Vec2)> {
        let unit = self.scene.billboard_world_size;
        if let Some(entity) = self.loading.loaded_entity(id) {
            let (hero, pose, visibility) = self.heroes.get(entity).ok()?;
            return (*visibility != Visibility::Hidden)
                .then(|| (*pose, hero.content_half_extents(unit) * pose.scale.xy()));
        }
        if !self.base.as_ref()?.is_tile_visible_on_base(id) {
            return None;
        }
        let item = self.scene.image_points.get(self.index.get(id)?)?;
        let center = self.sim.position(id).unwrap_or(item.position);
        let camera = self.cameras.single().ok()?;
        let distance = camera.translation.distance(center);
        if distance < self.controls.slice_depth_cells() * unit {
            return None;
        }
        let mut pose = Transform::from_translation(center);
        face_camera(&mut pose, camera, &self.facing);
        let half =
            content_half_extents(item.source_size, unit) * item.scale * self.hover.growth(id);
        Some((pose, half))
    }

    fn visible_folder(&self, key: &FolderKey) -> Option<(Transform, Vec2)> {
        let folder = self.scene.folders.get(key)?;
        if !folder.visible {
            return None;
        }
        let center = self
            .sim
            .folder_position(&self.scene, key)
            .unwrap_or(folder.center);
        let camera = self.cameras.single().ok()?;
        let mut pose = Transform::from_translation(center);
        face_camera(&mut pose, camera, &self.facing);
        let half = Vec2::new(folder.size.x.max(folder.size.z) * 0.5, folder.size.y * 0.5);
        Some((pose, half))
    }
}

// The shader addresses the picture from (-0.5,0) to (0.5,1). Leave room
// above it for smoke and flying sparks and a little on each side for glow.
fn sheet(pose: Transform, half: Vec2) -> Transform {
    let offset = Vec3::new(0., 0.8 * half.y, 0.004 * half.max_element());
    Transform {
        translation: pose.translation + pose.rotation * offset,
        rotation: pose.rotation,
        scale: Vec3::new(half.x * 3.2, half.y * 4., 1.),
    }
}

fn target_seed(target: &FlameTarget) -> f32 {
    match target {
        FlameTarget::Image(id) => (*id as u32).wrapping_mul(0x9e3779b9) as f32 / u32::MAX as f32,
        FlameTarget::Folder(key) => {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            key.hash(&mut h);
            (h.finish() as u32) as f32 / u32::MAX as f32
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw(
    mut commands: Commands,
    pictures: Pictures,
    time: Res<Time<Real>>,
    held: Res<super::SceneryTime>,
    mut flames: Local<Flames>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<Flame>>,
    mut glow: ResMut<Firelight>,
) {
    if !pictures.sim.has_any_fire() && flames.sheets.is_empty() {
        return;
    }
    glow.0.fill(Vec4::ZERO);
    let mut lights = 0;
    let mut stale = std::mem::take(&mut flames.sheets);
    let mut spawn_or_update = |target: FlameTarget, pose: Transform, half: Vec2| {
        let unit = pictures.scene.billboard_world_size;
        let seed = target_seed(&target);
        let entity = stale.remove(&target).unwrap_or_else(|| {
            let mesh = flames
                .mesh
                .get_or_insert_with(|| meshes.add(Rectangle::default()))
                .clone();
            let material = materials.add(Flame {
                phase: Vec4::splat(seed),
            });
            commands
                .spawn((Mesh3d(mesh), MeshMaterial3d(material), NotShadowCaster))
                .id()
        });
        commands.entity(entity).insert(sheet(pose, half));
        if lights < LIGHTS {
            let t = held.0.unwrap_or_else(|| time.elapsed_secs()) + seed * 23.;
            let intensity = 1.0 + 0.14 * (t * 7.5).sin() + 0.13 * (t * 17.8).sin();
            commands.entity(entity).insert(PointLight {
                color: Srgba::from_u8_array_no_alpha([255, 109, 37]).into(),
                intensity: 4600. * unit * unit * intensity,
                range: unit * 2.35,
                radius: unit * 0.18,
                ..default()
            });
            glow.0[lights] = pose.translation.extend(intensity);
            lights += 1;
        } else {
            commands.entity(entity).remove::<PointLight>();
        }
        flames.sheets.insert(target, entity);
    };
    for &id in &pictures.sim.burning {
        if let Some((pose, half)) = pictures.visible(id) {
            spawn_or_update(FlameTarget::Image(id), pose, half);
        }
    }
    for key in &pictures.sim.burning_folders {
        if let Some((pose, half)) = pictures.visible_folder(key) {
            spawn_or_update(FlameTarget::Folder(key.clone()), pose, half);
        }
    }
    for entity in stale.into_values() {
        commands.entity(entity).despawn();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flame_origin_tracks_the_turned_pictures_lower_edge() {
        let pose = Transform::from_xyz(3., 7., -2.).looking_at(Vec3::ZERO, Vec3::Y);
        let half = Vec2::new(1.2, 2.5);
        let flame = sheet(pose, half);
        let base = flame.transform_point(Vec3::new(0., -0.45, 0.));
        let edge = pose.transform_point(Vec3::new(0., -half.y, 0.));
        assert!((base - edge).distance(pose.rotation * Vec3::Z * 0.01) < 0.00001);
    }
}
