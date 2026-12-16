//! GPU-animated drifting cherry blossom petals for Japanese sakura scenery.

use bevy::{
    asset::{embedded_asset, RenderAssetUsages},
    camera::visibility::NoFrustumCulling,
    light::NotShadowCaster,
    mesh::{Indices, MeshVertexBufferLayoutRef, PrimitiveTopology},
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    render::render_resource::{
        AsBindGroup, RenderPipelineDescriptor, ShaderType, SpecializedMeshPipelineError,
    },
    shader::ShaderRef,
};
use spatial_viewer_ui::scenery::ScenerySettings;

use super::{render::tint, surface::Basin};
use crate::ExplorerScene;

const PETAL_COUNT: usize = 520;
const PETAL_SHADER: &str = "embedded://spatial_viewer/scenery/petals.wgsl";

pub(super) struct PetalsPlugin;

impl Plugin for PetalsPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "petals.wgsl");
        app.add_plugins(MaterialPlugin::<SakuraPetals>::default())
            .add_systems(Update, draw.after(super::render::draw));
    }
}

#[derive(Clone, Copy, PartialEq, ShaderType)]
struct PetalUniforms {
    center: Vec4,
    bounds: Vec4,
    light: Vec4,
    ambient: Vec4,
}

#[derive(Asset, TypePath, AsBindGroup, Clone)]
struct SakuraPetals {
    #[uniform(0)]
    petals: PetalUniforms,
}

impl Material for SakuraPetals {
    fn vertex_shader() -> ShaderRef {
        PETAL_SHADER.into()
    }
    fn fragment_shader() -> ShaderRef {
        PETAL_SHADER.into()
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
    fn specialize(
        _: &MaterialPipeline,
        desc: &mut RenderPipelineDescriptor,
        _: &MeshVertexBufferLayoutRef,
        _: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        desc.primitive.cull_mode = None;
        if let Some(depth) = &mut desc.depth_stencil {
            depth.depth_write_enabled = false;
        }
        Ok(())
    }
}

fn build_petal_mesh() -> Mesh {
    let mut positions = Vec::with_capacity(PETAL_COUNT * 4);
    let mut normals = Vec::with_capacity(PETAL_COUNT * 4);
    let mut uvs_a = Vec::with_capacity(PETAL_COUNT * 4);
    let mut uvs_b = Vec::with_capacity(PETAL_COUNT * 4);
    let mut indices = Vec::with_capacity(PETAL_COUNT * 6);

    let mut seed = 0x5A_CA_0A_17u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / 16_777_216.0
    };

    for i in 0..PETAL_COUNT {
        let sx = next();
        let sy = next();
        let sz = next();
        let size_seed = next();
        let phase_seed = next();
        let base = (i * 4) as u32;
        for uv in [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]] {
            positions.push([sx, sy, sz]);
            normals.push([0.0, 0.0, 1.0]);
            uvs_a.push(uv);
            uvs_b.push([size_seed, phase_seed]);
        }
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs_a);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_1, uvs_b);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

#[derive(Default)]
struct DrawnPetals {
    entity: Option<(Entity, Handle<SakuraPetals>)>,
    mesh: Option<Handle<Mesh>>,
    last_uniforms: Option<PetalUniforms>,
}

fn uniforms_for(basin: Basin, settings: &ScenerySettings) -> PetalUniforms {
    let waterline = if settings.water {
        basin.waterline(settings)
    } else {
        basin.center.y
    };
    let spread = (basin.radius * 0.92).max(basin.unit * 6.0);
    let height = (basin.radius * 0.34).max(basin.unit * 3.0);
    let center = Vec3::new(basin.center.x, waterline + height * 0.85, basin.center.z);
    let petal_size = (basin.unit * 0.068).min(basin.radius * 0.012).max(0.08);
    let sun_rgb = tint(settings.sun).to_linear().to_vec3() * settings.sunlight.max(0.25);
    let sky_rgb = tint(settings.sky).to_linear().to_vec3()
        + tint(settings.shadow).to_linear().to_vec3() * 0.6;
    PetalUniforms {
        center: center.extend(petal_size),
        bounds: Vec4::new(spread, height, spread, 0.55 + 0.45 * settings.waves),
        light: sun_rgb.extend(f32::from(settings.blood_moon)),
        ambient: sky_rgb.extend(1.0),
    }
}

fn draw(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<SakuraPetals>>,
    mut drawn: Local<DrawnPetals>,
    scene: Res<ExplorerScene>,
    settings: Res<ScenerySettings>,
) {
    let active = settings.enabled() && settings.sakura;
    if !active {
        if let Some((entity, _)) = drawn.entity.take() {
            commands.entity(entity).despawn();
        }
        drawn.last_uniforms = None;
        return;
    }
    let basin = Basin::new(scene.bounds, scene.billboard_world_size);
    let uniforms = uniforms_for(basin, &settings);
    if let Some((_, handle)) = &drawn.entity {
        if drawn.last_uniforms != Some(uniforms) {
            if let Some(mat) = materials.get_mut(handle) {
                mat.petals = uniforms;
            }
            drawn.last_uniforms = Some(uniforms);
        }
    } else {
        let mesh = drawn
            .mesh
            .get_or_insert_with(|| meshes.add(build_petal_mesh()))
            .clone();
        let material = materials.add(SakuraPetals { petals: uniforms });
        let entity = commands
            .spawn((
                Mesh3d(mesh),
                MeshMaterial3d(material.clone()),
                NoFrustumCulling,
                NotShadowCaster,
            ))
            .id();
        drawn.entity = Some((entity, material));
        drawn.last_uniforms = Some(uniforms);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn petal_mesh_has_valid_indexed_quads_and_seeds() {
        let mesh = build_petal_mesh();
        assert_eq!(mesh.count_vertices(), PETAL_COUNT * 4);
        let Some(Indices::U32(indices)) = mesh.indices() else {
            panic!("missing indices");
        };
        assert_eq!(indices.len(), PETAL_COUNT * 6);
        assert!(indices
            .iter()
            .all(|&i| (i as usize) < mesh.count_vertices()));
    }
}
