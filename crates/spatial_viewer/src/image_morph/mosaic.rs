//! Drawing the whole catalog at once while it morphs.
//!
//! Loading a texture for every item is out of the question, and loading and
//! dropping them as items fly past would be worse. Each item is instead drawn
//! from its thumbnail, all of them in one draw call, and only those large
//! enough on screen for it to show keep their real picture.

use std::collections::BTreeSet;

use bevy::{
    asset::{embedded_asset, RenderAssetUsages},
    camera::visibility::NoFrustumCulling,
    light::{NotShadowCaster, NotShadowReceiver},
    mesh::{Indices, MeshVertexBufferLayoutRef, PrimitiveTopology},
    pbr::{MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    render::{
        render_asset::RenderAssets,
        render_resource::{
            AsBindGroup, BufferUsages, RenderPipelineDescriptor, ShaderType,
            SpecializedMeshPipelineError,
        },
        renderer::RenderQueue,
        storage::{GpuShaderStorageBuffer, ShaderStorageBuffer},
        ExtractSchedule, MainWorld, Render, RenderApp, RenderSystems,
    },
    shader::{ShaderDefVal, ShaderRef},
};
use spatial_morph::{Thumbnail, THUMBNAIL_CELLS, THUMBNAIL_SIDE};

/// Color of an item whose picture was not read yet, in RGB565.
const UNKNOWN_CELL: u16 = 0x2965;
/// Colors are written to their buffer for this many items at a time.
const ITEMS_PER_WRITE: usize = 256;

pub(super) struct MosaicPlugin;

impl Plugin for MosaicPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "mosaic.wgsl");
        app.add_plugins(MaterialPlugin::<MosaicMaterial>::default())
            .init_resource::<Mosaic>();
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .init_resource::<PendingWrites>()
                .add_systems(ExtractSchedule, extract_writes)
                .add_systems(
                    Render,
                    write_buffers.in_set(RenderSystems::PrepareResources),
                );
        }
    }
}

/// New contents for the buffers, which are written to in place: replacing one
/// would leave the material bound to the old one for a frame.
#[derive(Default)]
struct Writes {
    places: Option<Vec<u8>>,
    half_extents: Option<Vec<u8>>,
    /// Colors, and where in their buffer they go.
    cells: Vec<(u64, Vec<u8>)>,
}

/// What did not reach the buffers yet: places, half extents, then cells.
#[derive(Resource, Default)]
struct PendingWrites {
    buffers: Option<[AssetId<ShaderStorageBuffer>; 3]>,
    writes: Writes,
}

fn extract_writes(mut main_world: ResMut<MainWorld>, mut pending: ResMut<PendingWrites>) {
    let mut mosaic = main_world.resource_mut::<Mosaic>();
    let buffers = mosaic
        .parts
        .as_ref()
        .map(|parts| [&parts.places, &parts.half_extents, &parts.cells].map(Handle::id));
    if pending.buffers != buffers {
        *pending = PendingWrites {
            buffers,
            ..default()
        };
    }
    let writes = std::mem::take(&mut mosaic.writes);
    if writes.places.is_some() {
        pending.writes.places = writes.places;
    }
    if writes.half_extents.is_some() {
        pending.writes.half_extents = writes.half_extents;
    }
    pending.writes.cells.extend(writes.cells);
}

fn write_buffers(
    mut pending: ResMut<PendingWrites>,
    buffers: Res<RenderAssets<GpuShaderStorageBuffer>>,
    queue: Res<RenderQueue>,
) {
    let Some([Some(places), Some(half_extents), Some(cells)]) =
        pending.buffers.map(|ids| ids.map(|id| buffers.get(id)))
    else {
        return;
    };
    let writes = std::mem::take(&mut pending.writes);
    if let Some(contents) = writes.places {
        queue.write_buffer(&places.buffer, 0, &contents);
    }
    if let Some(contents) = writes.half_extents {
        queue.write_buffer(&half_extents.buffer, 0, &contents);
    }
    for (offset, contents) in writes.cells {
        queue.write_buffer(&cells.buffer, offset, &contents);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
pub(super) struct MosaicSettings {
    /// The axis pictures turn around, or zero when they face the view plane.
    pub axis: Vec3,
    /// How far the rim of a selected item reaches around it.
    pub rim: f32,
    pub rim_color: LinearRgba,
}

#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub(super) struct MosaicMaterial {
    #[uniform(0)]
    settings: MosaicSettings,
    #[storage(1, read_only)]
    places: Handle<ShaderStorageBuffer>,
    #[storage(2, read_only)]
    half_extents: Handle<ShaderStorageBuffer>,
    #[storage(3, read_only)]
    cells: Handle<ShaderStorageBuffer>,
}

impl Material for MosaicMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://spatial_viewer/image_morph/mosaic.wgsl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://spatial_viewer/image_morph/mosaic.wgsl".into()
    }

    fn enable_prepass() -> bool {
        false
    }

    fn enable_shadows() -> bool {
        false
    }

    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        descriptor.primitive.cull_mode = None;
        let side = ShaderDefVal::UInt("THUMBNAIL_SIDE".into(), THUMBNAIL_SIDE as u32);
        descriptor.vertex.shader_defs.push(side.clone());
        if let Some(fragment) = &mut descriptor.fragment {
            fragment.shader_defs.push(side);
        }
        Ok(())
    }
}

/// What draws the items, while there is a morph.
#[derive(Resource, Default)]
pub(super) struct Mosaic {
    parts: Option<Parts>,
    writes: Writes,
}

struct Parts {
    entity: Entity,
    mesh: Handle<Mesh>,
    material: Handle<MosaicMaterial>,
    places: Handle<ShaderStorageBuffer>,
    half_extents: Handle<ShaderStorageBuffer>,
    cells: Handle<ShaderStorageBuffer>,
    /// RGB565 cells of every item, as last uploaded.
    cell_data: Vec<u16>,
}

impl Mosaic {
    pub(super) fn remove(
        &mut self,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        materials: &mut Assets<MosaicMaterial>,
        buffers: &mut Assets<ShaderStorageBuffer>,
    ) {
        self.writes = Writes::default();
        let Some(parts) = self.parts.take() else {
            return;
        };
        commands.entity(parts.entity).despawn();
        meshes.remove(&parts.mesh);
        materials.remove(&parts.material);
        for buffer in [&parts.places, &parts.half_extents, &parts.cells] {
            buffers.remove(buffer);
        }
    }

    /// Starts drawing items of these half sizes, none of them colored yet.
    pub(super) fn rebuild(
        &mut self,
        half_extents: &[Vec2],
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        materials: &mut Assets<MosaicMaterial>,
        buffers: &mut Assets<ShaderStorageBuffer>,
    ) {
        self.remove(commands, meshes, materials, buffers);
        if half_extents.is_empty() {
            return;
        }
        let cell_data = vec![UNKNOWN_CELL; half_extents.len() * THUMBNAIL_CELLS];
        let mut buffer = |data: &[u8]| {
            let mut buffer = ShaderStorageBuffer::new(data, RenderAssetUsages::RENDER_WORLD);
            buffer.buffer_description.usage |= BufferUsages::COPY_DST;
            buffers.add(buffer)
        };
        let places = buffer(bytemuck::cast_slice(&vec![[0f32; 4]; half_extents.len()]));
        let cells = buffer(bytemuck::cast_slice(&cell_data));
        let half_extents = buffer(bytemuck::cast_slice(
            &half_extents
                .iter()
                .map(|half| half.to_array())
                .collect::<Vec<_>>(),
        ));
        let mesh = meshes.add(quads(cell_data.len() / THUMBNAIL_CELLS));
        let material = materials.add(MosaicMaterial {
            settings: MosaicSettings::default(),
            places: places.clone(),
            half_extents: half_extents.clone(),
            cells: cells.clone(),
        });
        let entity = commands
            .spawn((
                Mesh3d(mesh.clone()),
                MeshMaterial3d(material.clone()),
                Transform::IDENTITY,
                NoFrustumCulling,
                NotShadowCaster,
                NotShadowReceiver,
                Name::new("image morph mosaic"),
            ))
            .id();
        self.parts = Some(Parts {
            entity,
            mesh,
            material,
            places,
            half_extents,
            cells,
            cell_data,
        });
    }

    pub(super) fn set_colors<'a>(
        &mut self,
        colors: impl IntoIterator<Item = (usize, &'a Thumbnail)>,
    ) {
        let Some(parts) = &mut self.parts else {
            return;
        };
        let mut changed = BTreeSet::new();
        for (item, thumbnail) in colors {
            let cells = &mut parts.cell_data[item * THUMBNAIL_CELLS..][..THUMBNAIL_CELLS];
            for (cell, &rgb) in cells.iter_mut().zip(&thumbnail.0) {
                *cell = rgb565(rgb);
            }
            changed.insert(item / ITEMS_PER_WRITE);
        }
        const CELLS_PER_WRITE: usize = ITEMS_PER_WRITE * THUMBNAIL_CELLS;
        for start in changed.into_iter().map(|write| write * CELLS_PER_WRITE) {
            let end = (start + CELLS_PER_WRITE).min(parts.cell_data.len());
            let contents = bytemuck::cast_slice(&parts.cell_data[start..end]).to_vec();
            let offset = (start * size_of::<u16>()) as u64;
            self.writes.cells.push((offset, contents));
        }
    }

    /// Puts every item at `places`: its position, then how large it is drawn.
    /// That is 0 when something else draws it, and negative when it gets a
    /// rim.
    pub(super) fn set_places(&mut self, places: &[[f32; 4]]) {
        if self.parts.is_some() {
            self.writes.places = Some(bytemuck::cast_slice(places).to_vec());
        }
    }

    pub(super) fn set_half_extents(&mut self, half_extents: impl Iterator<Item = Vec2>) {
        if self.parts.is_some() {
            let contents: Vec<[f32; 2]> = half_extents.map(|half| half.to_array()).collect();
            self.writes.half_extents = Some(bytemuck::cast_slice(&contents).to_vec());
        }
    }

    /// The half sizes that were set since the items were last rebuilt, before
    /// a renderer takes them.
    #[cfg(test)]
    pub(super) fn half_extents_set(&self) -> Option<&[[f32; 2]]> {
        Some(bytemuck::cast_slice(self.writes.half_extents.as_ref()?))
    }

    pub(super) fn set_settings(
        &self,
        settings: MosaicSettings,
        materials: &mut Assets<MosaicMaterial>,
    ) {
        let material = self
            .parts
            .as_ref()
            .and_then(|parts| materials.get_mut(&parts.material));
        if let Some(material) = material {
            material.settings = settings;
        }
    }
}

/// One quad per item. The shader looks the item up by the third coordinate:
/// a vertex's index also counts the other meshes sharing its buffer.
fn quads(count: usize) -> Mesh {
    let positions: Vec<[f32; 3]> = (0..count)
        .flat_map(|item| {
            [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
                .map(|[x, y]: [f32; 2]| [x, y, item as f32])
        })
        .collect();
    let indices = (0..count as u32)
        .flat_map(|item| [0, 1, 2, 0, 2, 3].map(|corner| item * 4 + corner))
        .collect();
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_indices(Indices::U32(indices))
}

fn rgb565([red, green, blue]: [u8; 3]) -> u16 {
    let scale = |value: u8, steps: u32| (u32::from(value) * steps + 127) / 255;
    (scale(red, 31) << 11 | scale(green, 63) << 5 | scale(blue, 31)) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Plays writes back onto a buffer, as the GPU does.
    #[test]
    fn colors_that_arrive_late_are_all_that_is_sent() {
        const ITEMS: usize = 1000;
        let mut mosaic = Mosaic::default();
        let (mut meshes, mut materials) = (Assets::default(), Assets::default());
        let mut buffers = Assets::default();
        let mut world = World::new();
        mosaic.rebuild(
            &[Vec2::ONE; ITEMS],
            &mut world.commands(),
            &mut meshes,
            &mut materials,
            &mut buffers,
        );
        let thumbnails: Vec<Thumbnail> = (0..ITEMS)
            .map(|item| Thumbnail::flat([(item % 251) as u8, (item / 4) as u8, 7]))
            .collect();
        let mut sent = vec![0u8; ITEMS * THUMBNAIL_CELLS * size_of::<u16>()];
        let mut receive = |mosaic: &mut Mosaic| {
            let mut bytes = 0;
            for (offset, contents) in std::mem::take(&mut mosaic.writes).cells {
                sent[offset as usize..][..contents.len()].copy_from_slice(&contents);
                bytes += contents.len();
            }
            (sent.clone(), bytes)
        };
        mosaic.set_colors(thumbnails.iter().enumerate().skip(1));
        receive(&mut mosaic);
        mosaic.set_colors([(0, &thumbnails[0])]);
        let (sent, bytes) = receive(&mut mosaic);
        assert_eq!(bytes, ITEMS_PER_WRITE * THUMBNAIL_CELLS * size_of::<u16>());
        let expected: Vec<u16> = thumbnails
            .iter()
            .flat_map(|thumbnail| thumbnail.0.map(rgb565))
            .collect();
        assert_eq!(sent, bytemuck::cast_slice::<u16, u8>(&expected));
    }
}
