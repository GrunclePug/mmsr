//! The viewer owns rendering policy. Scenery supplies the landscape and
//! consumes the effective lighting mode when building its scene entities.

#[cfg(feature = "solari")]
mod radiance;

#[cfg(feature = "solari")]
use bevy::ecs::system::SystemParam;
use bevy::{
    light::CascadeShadowConfigBuilder,
    prelude::*,
    render::{
        renderer::{RenderAdapterInfo, RenderDevice},
        settings::WgpuFeatures,
    },
};
use spatial_viewer_ui::{
    scenery::ScenerySettings, ExperimentalSettings, GraphicsSettings, GraphicsStatus, ViewerNotices,
};
use wgpu_types::DeviceType;

use crate::ui_gallery::UiGalleryRun;

#[cfg(feature = "solari")]
use crate::FlyCamera;

pub(crate) struct GraphicsPlugin;

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ResolveLighting;

impl Plugin for GraphicsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<GraphicsSettings>()
            .init_resource::<GraphicsStatus>()
            .init_resource::<Lighting>()
            .add_systems(
                Update,
                configure_lighting
                    .in_set(ResolveLighting)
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
        let gpu_name = adapter.name.clone();
        let gallery = app.world().contains_resource::<UiGalleryRun>();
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
            if !gallery {
                app.world_mut()
                    .resource_mut::<ViewerNotices>()
                    .post(message);
            }
        }
        // The offline gallery uses its own repeatable adapter and lighting readout.
        if gallery {
            return;
        }
        let solari_unavailable = install_solari(app, kind, features).err();
        app.insert_resource(GraphicsStatus {
            gpu_name,
            solari_unavailable,
            lighting: "Raster · default lighting",
        });
    }
}

/// Marks only the original scene light, never a gizmo or a plugin's light.
#[derive(Component)]
pub(crate) struct Sun;

/// Water can still need shadow maps when the terrain is ray traced.
#[derive(Resource, Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Lighting {
    pub ray_traced: bool,
    pub shadow_maps: bool,
}

fn solari_support(adapter: DeviceType, features: WgpuFeatures) -> Result<(), &'static str> {
    // Some integrated adapters advertise ray queries but lose the device
    // at desktop resolutions when ray tracing is active.
    if adapter == DeviceType::IntegratedGpu {
        return Err("Raster · Solari disabled on integrated GPUs");
    }
    #[cfg(feature = "solari")]
    {
        if features.contains(bevy::solari::prelude::SolariPlugins::required_wgpu_features()) {
            Ok(())
        } else {
            Err("Raster · GPU lacks required Solari features")
        }
    }
    #[cfg(not(feature = "solari"))]
    {
        let _ = features;
        Err("Raster · built without Solari")
    }
}

fn install_solari(
    app: &mut App,
    adapter: DeviceType,
    features: WgpuFeatures,
) -> Result<(), &'static str> {
    solari_support(adapter, features)?;
    #[cfg(feature = "solari")]
    {
        use bevy::solari::{realtime::SolariLightingPlugin, scene::RaytracingScenePlugin};

        // Bevy sets up ray pipelines and acceleration structures even with
        // no ray-lit cameras. Defer the whole group until the adapter is
        // known. App::finish only visits plugins present when it began.
        let plugins: &[&dyn Plugin] = &[
            &RaytracingScenePlugin,
            &SolariLightingPlugin,
            &radiance::FilterPlugin,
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
    Ok(())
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

/// Only the landscape uses deferred lighting. Keep the preference while
/// its surfaces are absent so a later scene can honor it.
fn raster_reason(
    settings: &GraphicsSettings,
    scene: Option<&ScenerySettings>,
    unavailable: Option<&'static str>,
    splats: bool,
) -> Option<&'static str> {
    if unavailable.is_some() {
        return unavailable;
    }
    let Some(scene) = scene.filter(|scene| scene.enabled()) else {
        return Some(if settings.solari_requested() {
            "Raster · enable Scenery and terrain for Solari"
        } else {
            "Raster · default lighting"
        });
    };
    if !settings.solari_requested() {
        return Some(if settings.shadows && (scene.terrain || scene.water) {
            "Raster · shadow maps"
        } else {
            "Raster · shadows off"
        });
    }
    if !scene.terrain {
        return Some("Raster · enable terrain in Scenery for Solari");
    }
    if splats {
        return Some("Raster · Solari needs billboards");
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn configure_lighting(
    settings: Res<GraphicsSettings>,
    scene: Option<Res<ScenerySettings>>,
    experimental: Res<ExperimentalSettings>,
    mut status: ResMut<GraphicsStatus>,
    mut lighting: ResMut<Lighting>,
    #[cfg(feature = "solari")] mut commands: Commands,
    #[cfg(feature = "solari")] mut camera: Query<
        (Entity, Option<&mut bevy::solari::prelude::SolariLighting>),
        With<FlyCamera>,
    >,
    #[cfg(feature = "solari")] mut budget: TextureBudget,
) {
    let raster = raster_reason(
        &settings,
        scene.as_deref(),
        status.solari_unavailable,
        experimental.splats_active(),
    );
    #[cfg(feature = "solari")]
    let over_budget = budget.exceeded(raster.is_none());
    #[cfg(not(feature = "solari"))]
    let over_budget = false;
    let active = raster.is_none() && !over_budget;
    let description = if let Some(reason) = raster {
        reason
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
    let shadow_maps = settings.shadows
        && scene
            .as_deref()
            .is_some_and(|scene| scene.enabled() && (scene.terrain && !active || scene.water));
    #[cfg(feature = "solari")]
    if lighting.ray_traced == active {
        if active && scene.is_some_and(|scene| scene.is_changed()) {
            if let Ok((_, Some(mut lighting))) = camera.single_mut() {
                lighting.reset = true;
            }
        }
    } else {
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
    lighting.set_if_neq(Lighting {
        ray_traced: active,
        shadow_maps,
    });
    if status.lighting != description {
        status.lighting = description;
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

    #[test]
    fn hardware_and_scene_fallbacks_keep_the_requested_preference() {
        let settings = GraphicsSettings::default().with_launch_solari(true);
        let mut scene = ScenerySettings::default();
        let reason = |scene: Option<&ScenerySettings>, unavailable, splats| {
            raster_reason(&settings, scene, unavailable, splats)
        };
        assert!(reason(None, None, false).is_some());
        assert!(reason(Some(&scene), None, false).is_some());
        scene.apply_preset(spatial_viewer_ui::scenery::Preset::Lagoon);
        let integrated =
            solari_support(DeviceType::IntegratedGpu, WgpuFeatures::empty()).unwrap_err();
        assert_eq!(
            reason(Some(&scene), Some(integrated), false),
            Some(integrated)
        );
        assert!(reason(Some(&scene), None, true)
            .unwrap()
            .contains("billboards"));
        scene.terrain = false;
        assert!(reason(Some(&scene), None, false)
            .unwrap()
            .contains("terrain"));
        scene.terrain = true;
        assert_eq!(reason(Some(&scene), None, false), None);
        assert!(settings.solari_requested());
    }

    #[cfg(not(feature = "solari"))]
    #[test]
    fn raster_build_never_installs_solari() {
        let reason = install_solari(
            &mut App::new(),
            DeviceType::DiscreteGpu,
            WgpuFeatures::all(),
        )
        .unwrap_err();
        assert!(reason.contains("built without Solari"));
    }

    #[cfg(feature = "solari")]
    #[test]
    fn ray_tracing_and_water_shadows_switch_independently_on_the_viewer_camera() {
        use bevy::core_pipeline::prepass::DeferredPrepass;
        use bevy::solari::prelude::SolariLighting;
        use spatial_viewer_ui::scenery::Preset;
        let mut settings = GraphicsSettings::default();
        settings.shadows = false;
        settings.toggle_solari();
        let mut app = App::new();
        app.init_resource::<Lighting>()
            .init_resource::<ExperimentalSettings>()
            .init_resource::<Assets<StandardMaterial>>()
            .add_message::<AssetEvent<StandardMaterial>>()
            .insert_resource(settings)
            .insert_resource(GraphicsStatus {
                solari_unavailable: None,
                ..default()
            })
            .add_systems(Update, configure_lighting);
        let camera = app
            .world_mut()
            .spawn(FlyCamera {
                yaw: 0.,
                pitch: 0.,
                sensitivity: 0.002,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            })
            .id();
        let check = |app: &mut App, ray_traced, shadow_maps| {
            app.update();
            let world = app.world();
            assert_eq!(
                *world.resource::<Lighting>(),
                Lighting {
                    ray_traced,
                    shadow_maps
                }
            );
            assert_eq!(world.get::<SolariLighting>(camera).is_some(), ray_traced);
            assert_eq!(world.get::<DeferredPrepass>(camera).is_some(), ray_traced);
            assert_eq!(
                world
                    .resource::<GraphicsStatus>()
                    .lighting
                    .starts_with("Solari"),
                ray_traced
            );
        };

        // No scenery plugin or surface has been added yet.
        check(&mut app, false, false);
        let mut scene = ScenerySettings::default();
        scene.apply_preset(Preset::Lagoon);
        app.insert_resource(scene);
        check(&mut app, true, false);
        app.world_mut().resource_mut::<GraphicsSettings>().shadows = true;
        check(&mut app, true, true);
        app.world_mut().resource_mut::<ScenerySettings>().water = false;
        check(&mut app, true, false);
        app.world_mut()
            .resource_mut::<ExperimentalSettings>()
            .gaussian_splats = true;
        check(&mut app, false, true);
        app.world_mut()
            .resource_mut::<ExperimentalSettings>()
            .gaussian_splats = false;
        check(&mut app, true, false);
        app.world_mut()
            .resource_mut::<GraphicsSettings>()
            .toggle_solari();
        check(&mut app, false, true);
        app.world_mut().resource_mut::<GraphicsSettings>().shadows = false;
        app.world_mut()
            .resource_mut::<ScenerySettings>()
            .apply_preset(Preset::Midnight);
        check(&mut app, false, false);
    }

    #[cfg(feature = "solari")]
    #[test]
    fn integrated_gpus_stay_on_raster_even_when_they_support_ray_queries() {
        let features = bevy::solari::prelude::SolariPlugins::required_wgpu_features();
        // A bare app has no RenderApp, shaders or mesh allocator. Even the
        // setup hooks must be skipped on this adapter.
        let mut app = App::new();
        assert!(install_solari(&mut app, DeviceType::IntegratedGpu, features).is_err());
        assert!(!app
            .world()
            .contains_resource::<bevy::pbr::DefaultOpaqueRendererMethod>());
        assert!(solari_support(DeviceType::DiscreteGpu, features).is_ok());
        assert!(solari_support(DeviceType::DiscreteGpu, WgpuFeatures::empty()).is_err());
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
}
