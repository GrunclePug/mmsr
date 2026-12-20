//! Scene-camera rendering. Layer zero contains the catalog and landscape.
//! Water alone occupies a second layer, so its reflected view cannot recurse.

use bevy::{
    asset::embedded_asset,
    camera::{
        visibility::{NoFrustumCulling, RenderLayers},
        RenderTarget,
    },
    core_pipeline::tonemapping::Tonemapping,
    ecs::system::SystemParam,
    light::{CascadeShadowConfigBuilder, NotShadowCaster},
    mesh::MeshVertexBufferLayoutRef,
    pbr::{MaterialPipeline, MaterialPipelineKey, OpaqueRendererMethod},
    prelude::*,
    render::{
        render_resource::{
            AsBindGroup, RenderPipelineDescriptor, ShaderType, SpecializedMeshPipelineError,
            TextureFormat,
        },
        renderer::{RenderAdapterInfo, RenderDevice},
        settings::WgpuFeatures,
    },
    shader::ShaderRef,
};
use spatial_viewer_ui::{
    scenery::{Background, ScenerySettings, SceneryStatus},
    ExperimentalSettings, ViewerNotices,
};
use wgpu_types::DeviceType;

use super::{
    picture::Backdrop,
    surface::{Basin, MAX_RIPPLES},
    terrain, Surface,
};
use crate::{ExplorerScene, FlyCamera, SceneRenderTarget};

const WATER_LAYER: usize = 5;
const SKY_SHADER: &str = "embedded://spatial_viewer/scenery/sky.wgsl";
const WATER_SHADER: &str = "embedded://spatial_viewer/scenery/water.wgsl";

pub(super) struct EnvironmentRenderer;

impl Plugin for EnvironmentRenderer {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "sky.wgsl");
        embedded_asset!(app, "water.wgsl");
        embedded_asset!(app, "haze.wgsl");
        app.add_plugins((
            MaterialPlugin::<Sky>::default(),
            MaterialPlugin::<Ocean>::default(),
            MaterialPlugin::<Haze>::default(),
        ))
        .init_resource::<RayLighting>()
        .add_systems(
            Update,
            configure_lighting
                .after(crate::sync_experimental_settings)
                .before(crate::sync_scene_camera_experimental_pipeline),
        );
    }

    fn finish(&self, app: &mut App) {
        // RenderPlugin publishes the final adapter here, including when DLSS
        // falls back to automatic device selection.
        let adapter = app.world().resource::<RenderAdapterInfo>();
        let features = app.world().resource::<RenderDevice>().features();
        let kind = adapter.device_type;
        if kind == DeviceType::IntegratedGpu {
            // A broken driver may hide the discrete adapter from enumeration.
            let solari = if cfg!(feature = "solari") {
                " Solari is disabled."
            } else {
                ""
            };
            let message = format!(
                "Using integrated graphics ({}).{solari} If you expected a dedicated GPU, check its driver.",
                adapter.name
            );
            warn!("{message}");
            if !app
                .world()
                .contains_resource::<crate::ui_gallery::UiGalleryRun>()
            {
                app.world_mut()
                    .resource_mut::<ViewerNotices>()
                    .post(message);
            }
        }
        let available = install_solari(app, kind, features);
        app.world_mut()
            .resource_mut::<SceneryStatus>()
            .solari_available = available;
    }
}

/// Marks only the original scene light, never a gizmo or a plugin's light.
#[derive(Component)]
pub(crate) struct Sun;

#[derive(Resource, Default)]
pub(crate) struct RayLighting(pub bool);

fn solari_supported(adapter: DeviceType, features: WgpuFeatures) -> bool {
    // Some integrated adapters advertise ray queries but lose the device
    // at desktop resolutions when ray tracing is active.
    if adapter == DeviceType::IntegratedGpu {
        return false;
    }
    #[cfg(feature = "solari")]
    {
        features.contains(bevy::solari::prelude::SolariPlugins::required_wgpu_features())
    }
    #[cfg(not(feature = "solari"))]
    {
        let _ = features;
        false
    }
}

fn install_solari(app: &mut App, adapter: DeviceType, features: WgpuFeatures) -> bool {
    if !solari_supported(adapter, features) {
        return false;
    }
    #[cfg(feature = "solari")]
    {
        use bevy::solari::{realtime::SolariLightingPlugin, scene::RaytracingScenePlugin};

        // Bevy sets up ray pipelines and acceleration structures even with
        // no ray-lit cameras. Defer the whole group until the adapter is
        // known. App::finish only visits plugins present when it began.
        let plugins: &[&dyn Plugin] = &[
            &RaytracingScenePlugin,
            &SolariLightingPlugin,
            &super::raytrace::TracedPictures,
            &super::radiance::FilterPlugin,
        ];
        for plugin in plugins {
            plugin.build(app);
        }
        // Solari defaults all opaque materials to deferred. Only the landscape opts in.
        app.insert_resource(bevy::pbr::DefaultOpaqueRendererMethod::forward());
        for plugin in plugins {
            plugin.finish(app);
        }
    }
    #[cfg(not(feature = "solari"))]
    let _ = app;
    true
}

#[cfg(feature = "solari")]
#[derive(SystemParam)]
struct TextureBudget<'w, 's> {
    materials: Res<'w, Assets<StandardMaterial>>,
    changes: MessageReader<'w, 's, AssetEvent<StandardMaterial>>,
    last: Local<'s, Option<(usize, bool)>>,
}

#[cfg(feature = "solari")]
impl TextureBudget<'_, '_> {
    fn exceeded(&mut self, requested: bool) -> bool {
        if !requested {
            *self.last = None;
            return false;
        }
        let count = self.materials.len();
        if let Some((previous, exceeded)) = *self.last {
            if previous == count && self.changes.is_empty() {
                return exceeded;
            }
        }
        self.changes.clear();
        let exceeded =
            texture_budget_exceeded(&self.materials, self.last.is_some_and(|(_, full)| full));
        *self.last = Some((count, exceeded));
        exceeded
    }
}

#[cfg(feature = "solari")]
fn texture_budget_exceeded(materials: &Assets<StandardMaterial>, was_full: bool) -> bool {
    // Bevy Solari 0.18's scene binder includes *all* standard materials,
    // even on pictures without a ray mesh. Allow room for the pending
    // billboard uploads and the landscape between Update and extraction.
    // Wait for an additional batch to leave before rebuilding the traced
    // landscape. Streaming a few pictures at the limit mustn't flip modes.
    let limit = 5_000 - 64 - if was_full { 256 } else { 0 };
    if materials.len() <= limit / 4 {
        return false;
    }
    let mut textures = bevy::platform::collections::HashSet::<AssetId<Image>>::default();
    for (_, material) in materials.iter() {
        for handle in [
            &material.base_color_texture,
            &material.normal_map_texture,
            &material.emissive_texture,
            &material.metallic_roughness_texture,
        ]
        .into_iter()
        .flatten()
        {
            textures.insert(handle.id());
        }
        if textures.len() > limit {
            return true;
        }
    }
    false
}

fn configure_lighting(
    settings: Res<ScenerySettings>,
    experimental: Res<ExperimentalSettings>,
    mut status: ResMut<SceneryStatus>,
    mut rays: ResMut<RayLighting>,
    #[cfg(feature = "solari")] mut commands: Commands,
    #[cfg(feature = "solari")] mut camera: Query<
        (Entity, Option<&mut bevy::solari::prelude::SolariLighting>),
        With<FlyCamera>,
    >,
    #[cfg(feature = "solari")] mut budget: TextureBudget,
) {
    let requested = settings.enabled()
        && settings.solari
        && status.solari_available
        && settings.terrain
        && settings.shadows
        && !experimental.splats_active();
    #[cfg(feature = "solari")]
    let over_budget = budget.exceeded(requested);
    #[cfg(not(feature = "solari"))]
    let over_budget = false;
    let active = requested && !over_budget;
    let description = if !settings.enabled() {
        "Scenery off · default lighting"
    } else if !status.solari_available {
        if cfg!(feature = "solari") {
            "Solari unavailable on this GPU"
        } else {
            "Solari unavailable · built without the 'solari' feature"
        }
    } else if !settings.solari {
        if settings.shadows {
            "Raster · shadow maps"
        } else {
            "Raster · shadows off"
        }
    } else if !settings.terrain || !settings.shadows {
        "Solari needs terrain and shadows"
    } else if experimental.splats_active() {
        "Raster · Solari needs billboards"
    } else if over_budget {
        "Raster · too many textures for Solari"
    } else if experimental
        .status
        .dlss_active
        .is_some_and(|(_, _, f)| f == spatial_viewer_ui::DlssFeature::RayReconstruction)
    {
        "Solari + DLSS Ray Reconstruction"
    } else {
        "Solari · native ray tracing"
    };
    if status.lighting != description {
        status.lighting = description.into();
    }
    if rays.0 == active {
        #[cfg(feature = "solari")]
        if active && settings.is_changed() {
            if let Ok((_, Some(mut lighting))) = camera.single_mut() {
                lighting.reset = true;
            }
        }
        return;
    }
    #[cfg(feature = "solari")]
    {
        use bevy::{
            camera::CameraMainTextureUsages,
            core_pipeline::prepass::{
                DeferredPrepass, DeferredPrepassDoubleBuffer, DepthPrepassDoubleBuffer,
            },
            render::render_resource::TextureUsages,
            solari::prelude::SolariLighting,
        };
        let Ok((camera, _)) = camera.single_mut() else {
            return;
        };
        let mut entity = commands.entity(camera);
        if active {
            entity.insert((
                SolariLighting::default(),
                CameraMainTextureUsages::default().with(TextureUsages::STORAGE_BINDING),
            ));
        } else {
            entity
                .remove::<(
                    SolariLighting,
                    DeferredPrepass,
                    DeferredPrepassDoubleBuffer,
                    DepthPrepassDoubleBuffer,
                )>()
                .insert(CameraMainTextureUsages::default());
        }
    }
    rays.0 = active;
}

pub(super) fn sun_direction(settings: &ScenerySettings) -> Vec3 {
    let (x, z) = settings.azimuth.to_radians().sin_cos();
    let (y, horizon) = settings.elevation.to_radians().sin_cos();
    Vec3::new(x * horizon, y, z * horizon)
}

pub(super) fn tint(rgb: [u8; 3]) -> Color {
    Srgba::from_u8_array_no_alpha(rgb).into()
}

#[derive(Clone, Copy, ShaderType)]
struct Atmosphere {
    zenith: Vec4,
    sunlight: Vec4,
    shadow: Vec4,
    direction: Vec4,
    params: Vec4,
    style: Vec4,
}

#[derive(Asset, TypePath, AsBindGroup, Clone)]
struct Sky {
    #[uniform(0)]
    sky: Atmosphere,
    #[texture(1)]
    #[sampler(2)]
    picture: Option<Handle<Image>>,
}

impl Material for Sky {
    fn vertex_shader() -> ShaderRef {
        SKY_SHADER.into()
    }
    fn fragment_shader() -> ShaderRef {
        SKY_SHADER.into()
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

#[derive(Clone, Copy, ShaderType)]
struct Water {
    sun: Vec4,
    direction: Vec4,
    zenith: Vec4,
    deep: Vec4,
    shadow: Vec4,
    origin: Vec4,
    clock: Vec4,
    style: Vec4,
    swell: [Vec4; 3],
    rings: [Vec4; MAX_RIPPLES],
    fire: [Vec4; super::fire::LIGHTS],
}

#[derive(Asset, TypePath, AsBindGroup, Clone)]
struct Ocean {
    #[uniform(0)]
    water: Water,
    #[texture(1)]
    #[sampler(2)]
    reflection: Handle<Image>,
}

impl Material for Ocean {
    fn vertex_shader() -> ShaderRef {
        WATER_SHADER.into()
    }
    fn fragment_shader() -> ShaderRef {
        WATER_SHADER.into()
    }
    fn prepass_vertex_shader() -> ShaderRef {
        WATER_SHADER.into()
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
        Ok(())
    }
}

/// Share the terrain mesh. Blending here gives raster, mirror and traced
/// views the same air without adding a light source to the traced scene.
#[derive(Asset, TypePath, AsBindGroup, Clone)]
struct Haze {
    #[uniform(0)]
    origin: Vec4,
    #[uniform(0)]
    shadow: Vec4,
    #[uniform(0)]
    zenith: Vec4,
    #[uniform(0)]
    sun: Vec4,
    #[uniform(0)]
    direction: Vec4,
}

impl Haze {
    fn new(basin: Basin, settings: &ScenerySettings) -> Self {
        let linear = |color| tint(color).to_linear().to_vec4();
        Self {
            origin: basin.center.extend(basin.radius),
            shadow: linear(settings.shadow),
            zenith: linear(settings.sky),
            sun: linear(settings.sun),
            direction: sun_direction(settings).extend(settings.sunlight),
        }
    }
}

impl Material for Haze {
    fn fragment_shader() -> ShaderRef {
        "embedded://spatial_viewer/scenery/haze.wgsl".into()
    }
    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }
    fn depth_bias(&self) -> f32 {
        // Draw the atmosphere before transparent objects such as flames.
        -10. * self.origin.w
    }
    fn enable_prepass() -> bool {
        false
    }
    fn enable_shadows() -> bool {
        false
    }
}

#[derive(SystemParam)]
pub(super) struct Art<'w> {
    meshes: ResMut<'w, Assets<Mesh>>,
    materials: ResMut<'w, Assets<StandardMaterial>>,
    skies: ResMut<'w, Assets<Sky>>,
    oceans: ResMut<'w, Assets<Ocean>>,
    haze: ResMut<'w, Assets<Haze>>,
    fire: Res<'w, super::fire::Firelight>,
    images: ResMut<'w, Assets<Image>>,
}

#[derive(PartialEq)]
struct Landscape {
    basin: Basin,
    wet: bool,
    traced: bool,
    sakura: bool,
}

struct DrawnLandscape {
    key: Landscape,
    entities: [Entity; 2],
    haze: Handle<Haze>,
}

#[derive(PartialEq)]
struct ShrineKey {
    basin: Basin,
    traced: bool,
    waterline_bits: u32,
}

struct DrawnShrine {
    key: ShrineKey,
    entities: Vec<Entity>,
}

struct Lake {
    plane: Entity,
    camera: Entity,
    material: Handle<Ocean>,
    resolution: UVec2,
    traced: bool,
}

#[derive(Default)]
pub(super) struct Drawn {
    sky: Option<(Entity, Handle<Sky>)>,
    lake: Option<Lake>,
    landscape: Option<DrawnLandscape>,
    shrine: Option<DrawnShrine>,
    // Dry meadow and sandy shore. Retain only while terrain is enabled.
    ground_textures: [Option<Handle<Image>>; 2],
    original_light: Option<(DirectionalLight, Transform)>,
}

fn reflected_view(pose: &Transform, level: f32) -> Transform {
    let reflect = |v: Vec3| v * Vec3::new(1.0, -1.0, 1.0);
    let eye = reflect(pose.translation) + 2.0 * level * Vec3::Y;
    // Flipping the up vector maintains a right-handed basis. Water samples
    // the result with the inverse vertical flip.
    Transform::from_translation(eye).looking_to(reflect(*pose.forward()), -reflect(*pose.up()))
}

fn mirror_projection(mirror: &Transform, level: f32, projection: &Projection) -> Projection {
    let mut lens = projection.clone();
    if let Projection::Perspective(perspective) = &mut lens {
        // In the mirror's view space the lake itself is the near plane.
        // Keep only the half-space on the viewer's side of the water.
        let height = level - mirror.translation.y;
        let normal = mirror.rotation.inverse() * (Vec3::Y * height.signum());
        // A plane through the eye, or parallel to the outermost view ray,
        // would make the oblique projection singular.
        let slope = (perspective.fov * 0.5).tan();
        let furthest_ray =
            slope * (normal.x.abs() * perspective.aspect_ratio + normal.y.abs()) - normal.z;
        if height.abs() > 1e-4 && furthest_ray > 1e-4 {
            perspective.near_clip_plane = normal.extend(-height.abs());
        }
    }
    lens
}

fn mirror_size(size: UVec2) -> UVec2 {
    // Keep HDR reflections crisp up to 1280px wide so bright celestial discs
    // and lantern reflections stay sharp without full-4K fillrate cost.
    let factor = (1280.0 / size.x.max(1) as f32).min(1.0);
    (size.as_vec2() * factor).round().as_uvec2().max(UVec2::ONE)
}

type MainView = (With<FlyCamera>, Without<Sun>);

#[allow(clippy::too_many_arguments)]
pub(super) fn draw(
    mut commands: Commands,
    mut art: Art,
    mut drawn: Local<Drawn>,
    scene: Res<ExplorerScene>,
    target: Res<SceneRenderTarget>,
    settings: Res<ScenerySettings>,
    surface: Res<Surface>,
    picture: Res<Backdrop>,
    rays: Res<RayLighting>,
    view: Query<(Entity, &Transform, &Projection), MainView>,
    mut sun: Query<(&mut DirectionalLight, &mut Transform), With<Sun>>,
) {
    let Ok((camera, pose, projection)) = view.single() else {
        return;
    };
    let Ok((mut light, mut orientation)) = sun.single_mut() else {
        return;
    };
    let enabled = settings.enabled();
    let basin = Basin::new(scene.bounds, scene.billboard_world_size);
    let resolution = art
        .images
        .get(&target.image)
        .map_or(UVec2::ONE, |i| mirror_size(i.size()));
    if drawn.lake.as_ref().is_some_and(|lake| {
        !enabled || !settings.water || lake.resolution != resolution || lake.traced != rays.0
    }) {
        let lake = drawn.lake.take().unwrap();
        commands.entity(lake.plane).despawn();
        commands.entity(lake.camera).despawn();
        commands.entity(camera).remove::<RenderLayers>();
    }
    let waterline = basin.waterline(&settings);
    let landscape = surface.ground.as_ref().map(|ground| Landscape {
        basin,
        wet: ground.wet,
        traced: rays.0,
        sakura: settings.sakura,
    });
    if drawn.landscape.as_ref().map(|land| &land.key) != landscape.as_ref() {
        if let Some(land) = drawn.landscape.take() {
            for entity in land.entities {
                commands.entity(entity).despawn();
            }
        }
        if let (Some(key), Some(ground)) = (landscape, &surface.ground) {
            let ground_texture = drawn.ground_textures[usize::from(ground.wet)]
                .get_or_insert_with(|| art.images.add(terrain::ground_texture(ground.wet)))
                .clone();
            let (trees, foliage) = if settings.sakura {
                terrain::sakura_forest(ground, rays.0)
            } else {
                terrain::forest(ground, rays.0)
            };
            let haze = art.haze.add(Haze::new(basin, &settings));
            let entities = [
                (terrain::landscape(ground, rays.0), ground_texture, 0.87),
                (
                    trees,
                    art.images.add(foliage),
                    if settings.sakura { 0.72 } else { 0.87 },
                ),
            ]
            .map(|(mesh, texture, roughness)| {
                let material = art.materials.add(StandardMaterial {
                    base_color_texture: Some(texture),
                    perceptual_roughness: roughness,
                    // The main deferred lighting pass uses id 1. Solari
                    // owns these pixels. Only the mirror lights id 2 with PBR.
                    deferred_lighting_pass_id: 2,
                    opaque_render_method: if rays.0 {
                        OpaqueRendererMethod::Deferred
                    } else {
                        OpaqueRendererMethod::Forward
                    },
                    ..default()
                });
                let mesh = art.meshes.add(mesh);
                let entity = commands
                    .spawn((Mesh3d(mesh.clone()), MeshMaterial3d(material)))
                    .id();
                commands.entity(entity).with_child((
                    Mesh3d(mesh.clone()),
                    MeshMaterial3d(haze.clone()),
                    NotShadowCaster,
                ));
                #[cfg(feature = "solari")]
                if rays.0 {
                    commands
                        .entity(entity)
                        .insert(bevy::solari::prelude::RaytracingMesh3d(mesh));
                }
                entity
            });
            drawn.landscape = Some(DrawnLandscape {
                key,
                entities,
                haze,
            });
        } else {
            drawn.ground_textures = default();
        }
    } else if settings.is_changed() {
        if let Some(haze) = drawn
            .landscape
            .as_ref()
            .and_then(|land| art.haze.get_mut(&land.haze))
        {
            *haze = Haze::new(basin, &settings);
        }
    }

    // Track the lightweight Japanese shrine (Torii gate + stone lanterns)
    // independently so adjusting Tide never rebuilds terrain or sakura groves.
    let shrine_key = surface
        .ground
        .as_ref()
        .filter(|_| settings.sakura)
        .map(|_| ShrineKey {
            basin,
            traced: rays.0,
            waterline_bits: (waterline * 20.0).round().to_bits(),
        });
    if drawn.shrine.as_ref().map(|s| &s.key) != shrine_key.as_ref() {
        if let Some(old) = drawn.shrine.take() {
            for entity in old.entities {
                commands.entity(entity).despawn();
            }
        }
        if let (Some(key), Some(ground)) = (shrine_key, &surface.ground) {
            let (shrine_mesh, mut shrine_tex, glow_mesh) =
                terrain::shrine(ground, waterline, rays.0);
            shrine_tex.sampler = bevy::image::ImageSampler::nearest();
            let shrine_mat = art.materials.add(StandardMaterial {
                base_color_texture: Some(art.images.add(shrine_tex)),
                perceptual_roughness: 0.42,
                deferred_lighting_pass_id: 2,
                opaque_render_method: if rays.0 {
                    OpaqueRendererMethod::Deferred
                } else {
                    OpaqueRendererMethod::Forward
                },
                ..default()
            });
            let mesh = art.meshes.add(shrine_mesh);
            let shrine_entity = commands
                .spawn((Mesh3d(mesh.clone()), MeshMaterial3d(shrine_mat)))
                .id();
            if let Some(haze) = drawn.landscape.as_ref().map(|land| land.haze.clone()) {
                commands.entity(shrine_entity).with_child((
                    Mesh3d(mesh.clone()),
                    MeshMaterial3d(haze),
                    NotShadowCaster,
                ));
            }
            #[cfg(feature = "solari")]
            if rays.0 {
                commands
                    .entity(shrine_entity)
                    .insert(bevy::solari::prelude::RaytracingMesh3d(mesh));
            }
            let glow_base = tint([255, 198, 108]);
            let glow_mat = art.materials.add(StandardMaterial {
                base_color: glow_base,
                emissive: tint([255, 142, 48]).to_linear() * 3.6,
                perceptual_roughness: 0.6,
                opaque_render_method: OpaqueRendererMethod::Forward,
                ..default()
            });
            let glow_entity = commands
                .spawn((
                    Mesh3d(art.meshes.add(glow_mesh)),
                    MeshMaterial3d(glow_mat),
                    NotShadowCaster,
                ))
                .id();
            drawn.shrine = Some(DrawnShrine {
                key,
                entities: vec![shrine_entity, glow_entity],
            });
        }
    }
    if !enabled {
        if let Some((entity, _)) = drawn.sky.take() {
            commands.entity(entity).despawn();
        }
        if let Some((original, pose)) = drawn.original_light.take() {
            *light = original;
            *orientation = pose;
            commands.entity(camera).remove::<AmbientLight>();
        }
        return;
    }
    let direction = sun_direction(&settings);
    if drawn.original_light.is_none() || settings.is_changed() || rays.is_changed() {
        drawn
            .original_light
            .get_or_insert_with(|| (*light, *orientation));
        light.color = tint(settings.sun);
        // The viewer leaves photos ungraded. Keep direct illumination
        // within that range even with Solari's additional indirect bounce.
        light.illuminance = if rays.0 { 5_500.0 } else { 12_000.0 } * settings.sunlight;
        light.shadows_enabled = settings.shadows && (settings.terrain && !rays.0 || settings.water);
        *orientation = Transform::IDENTITY.looking_to(-direction, Vec3::Y);
        commands.entity(camera).insert(AmbientLight {
            color: tint(settings.shadow),
            brightness: 500.0 + 1200.0 * settings.sunlight,
            ..default()
        });
    }
    let waves = &surface.waves;
    let linear = |color| tint(color).to_linear().to_vec4();
    let mode = match (settings.background, picture.texture.is_some()) {
        (Background::Panorama, true) => 1.0,
        (Background::Image, true) => 2.0,
        _ => 0.0,
    };
    let style = Vec4::new(
        f32::from(settings.blood_moon),
        f32::from(settings.sakura),
        0.0,
        0.0,
    );
    let sky = Atmosphere {
        zenith: linear(settings.sky),
        sunlight: linear(settings.sun),
        shadow: linear(settings.shadow),
        direction: direction.extend(settings.sunlight),
        params: Vec4::new(
            mode,
            settings.rotation.to_radians(),
            picture.aspect,
            settings.clouds,
        ),
        style,
    };
    let next = Sky {
        sky,
        picture: picture.texture.clone(),
    };
    if let Some((_, handle)) = &drawn.sky {
        if settings.is_changed() || picture.is_changed() {
            if let Some(existing) = art.skies.get_mut(handle) {
                *existing = next;
            }
        }
    } else {
        let material = art.skies.add(next);
        let entity = commands
            .spawn((
                Mesh3d(art.meshes.add(Rectangle::default())),
                MeshMaterial3d(material.clone()),
                NoFrustumCulling,
                NotShadowCaster,
            ))
            .id();
        drawn.sky = Some((entity, material));
    }
    if !settings.water {
        return;
    }
    let level = basin.waterline(&settings);
    let data = Water {
        sun: sky.sunlight,
        direction: sky.direction,
        zenith: sky.zenith,
        deep: linear(settings.sea),
        shadow: sky.shadow,
        origin: Vec4::new(basin.center.x, level, basin.center.z, basin.unit),
        clock: Vec4::new(
            waves.time,
            basin.extent(),
            settings.waves,
            f32::from(settings.shadows),
        ),
        style,
        swell: waves.swell,
        rings: waves.rings,
        fire: art.fire.0,
    };
    let reflected = reflected_view(pose, level);
    let mirror_lens = mirror_projection(&reflected, level, projection);
    if let Some(lake) = &drawn.lake {
        if let Some(ocean) = art.oceans.get_mut(&lake.material) {
            ocean.water = data;
        }
        commands
            .entity(lake.camera)
            .insert((reflected, mirror_lens));
    } else {
        let mut reflection_img =
            Image::new_target_texture(resolution.x, resolution.y, TextureFormat::Rgba16Float, None);
        reflection_img.sampler = bevy::image::ImageSampler::linear();
        let reflection = art.images.add(reflection_img);
        let mirror = commands
            .spawn((
                Camera3d::default(),
                Camera {
                    order: -3,
                    ..default()
                },
                bevy::render::view::Hdr,
                RenderTarget::Image(reflection.clone().into()),
                mirror_lens,
                reflected,
                Msaa::Off,
                Tonemapping::None,
            ))
            .id();
        #[cfg(feature = "solari")]
        if rays.0 {
            use bevy::{
                core_pipeline::prepass::{DeferredPrepass, DepthPrepass},
                pbr::deferred::PbrDeferredLightingDepthId,
            };
            commands.entity(mirror).insert((
                DeferredPrepass,
                DepthPrepass,
                PbrDeferredLightingDepthId::new(2),
            ));
        }
        commands
            .entity(camera)
            .insert(RenderLayers::default().with(WATER_LAYER));
        let material = art.oceans.add(Ocean {
            water: data,
            reflection,
        });
        let grid = Plane3d::default().mesh().size(2., 2.).subdivisions(192);
        let plane = commands
            .spawn((
                Mesh3d(art.meshes.add(grid)),
                MeshMaterial3d(material.clone()),
                RenderLayers::layer(WATER_LAYER),
                NoFrustumCulling,
                NotShadowCaster,
            ))
            .id();
        drawn.lake = Some(Lake {
            plane,
            camera: mirror,
            material,
            resolution,
            traced: rays.0,
        });
    }
}

/// Keep the first cascade detailed around floating pictures, but cover the
/// shoreline too. The light is shared with the normal viewer scene.
pub(crate) fn shadows() -> bevy::light::CascadeShadowConfig {
    CascadeShadowConfigBuilder {
        first_cascade_far_bound: 16.0,
        maximum_distance: 320.0,
        ..default()
    }
    .build()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "solari")]
    #[test]
    fn integrated_gpus_stay_on_raster_even_when_they_support_ray_queries() {
        let features = bevy::solari::prelude::SolariPlugins::required_wgpu_features();
        // A bare app has no RenderApp, shaders or mesh allocator. Even the
        // setup hooks must be skipped on this adapter.
        let mut app = App::new();
        assert!(!install_solari(
            &mut app,
            DeviceType::IntegratedGpu,
            features
        ));
        assert!(!app
            .world()
            .contains_resource::<bevy::pbr::DefaultOpaqueRendererMethod>());
        assert!(solari_supported(DeviceType::DiscreteGpu, features));
        assert!(!solari_supported(
            DeviceType::DiscreteGpu,
            WgpuFeatures::empty()
        ));
    }

    #[cfg(feature = "solari")]
    #[test]
    fn tracing_resumes_only_after_texture_pressure_drops() {
        let mut materials = Assets::default();
        let mut images = Assets::<Image>::default();
        let mut handles = Vec::new();
        for _ in 0..4_937 {
            handles.push(materials.add(StandardMaterial {
                base_color_texture: Some(images.add(Image::default())),
                ..default()
            }));
        }
        assert!(texture_budget_exceeded(&materials, false));
        materials.remove(handles.pop().unwrap().id());
        assert!(!texture_budget_exceeded(&materials, false));
        assert!(texture_budget_exceeded(&materials, true));
        for handle in &handles[..256] {
            materials.remove(handle.id());
        }
        assert!(!texture_budget_exceeded(&materials, true));
    }

    #[test]
    fn reflections_exclude_the_submerged_part_of_a_picture() {
        let lens = Projection::Perspective(default());
        for side in [-1., 1.] {
            let pose = Transform::from_xyz(0., 1. + side * 2., 8.).looking_at(Vec3::Y, Vec3::Y);
            let mirror = reflected_view(&pose, 1.);
            let lens = mirror_projection(&mirror, 1., &lens);
            let clip_from_world = lens.get_clip_from_view() * mirror.to_matrix().inverse();
            let depth = |height| clip_from_world.project_point3(Vec3::Y * height).z;
            assert!((0.0..1.0).contains(&depth(1. + side * 0.5)));
            assert!(depth(1. - side * 0.5) > 1.0);
        }
    }

    #[test]
    fn mirror_is_an_involution_and_the_waterline_stays_fixed() {
        let pose = Transform::from_xyz(-2., 4., 7.).looking_at(Vec3::ZERO, Vec3::Y);
        let mirror = reflected_view(&pose, 1.0);
        assert_eq!(mirror.translation.y, -2.0);
        let restored = reflected_view(&mirror, 1.0);
        assert!(pose.rotation.dot(restored.rotation).abs() > 0.99999);
        assert_eq!(pose.translation, restored.translation);
        assert_eq!(mirror_size(UVec2::new(3840, 2160)), UVec2::new(1280, 720));
        assert_eq!(mirror_size(UVec2::new(1280, 720)), UVec2::new(1280, 720));
    }
}
