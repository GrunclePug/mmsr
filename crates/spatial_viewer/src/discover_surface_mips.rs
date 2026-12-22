//! True 3D perspective-projected rendering for the in-world Discover panel.
//!
//! Rather than rasterizing Discover onto a fixed flat 2D texture and stretching
//! that sheet across a 3D quad, `DiscoverUiCamera` renders `DiscoverUiRoot`
//! into a screen-resolution target using the main 3D `FlyCamera`'s exact
//! perspective projection (including DLSS/TAA temporal jitter when active)
//! composed with `DiscoverGallerySurface`'s world transform. The 3D quad then
//! composites that screen-aligned buffer 1:1 inside the 3D scene pass via
//! [`DiscoverSurfaceMaterial`], preserving full 3D depth testing and occlusion
//! against popped-out cards, live windows, gizmos, and scenery while keeping
//! text, controls, and Review images crisp at every distance and grazing angle.

use bevy::asset::embedded_asset;
use bevy::camera::{MainPassResolutionOverride, Viewport};
use bevy::mesh::MeshVertexBufferLayoutRef;
use bevy::pbr::{MaterialPipeline, MaterialPipelineKey};
use bevy::prelude::*;
use bevy::render::camera::{ExtractedCamera, TemporalJitter};
use bevy::render::extract_component::{ExtractComponent, ExtractComponentPlugin};
use bevy::render::extract_resource::{extract_resource, ExtractResource};
use bevy::render::render_resource::{
    AsBindGroup, Face, RenderPipelineDescriptor, ShaderType, SpecializedMeshPipelineError,
    TextureFormat,
};
use bevy::render::view::{prepare_view_uniforms, ExtractedView};
use bevy::render::{ExtractSchedule, Render, RenderApp, RenderSystems};
use bevy::shader::ShaderRef;
use bevy::ui_render::UiCameraView;

use crate::discover_world::DiscoverUiCamera;

pub(crate) const DISCOVER_SURFACE_FORMAT: TextureFormat = TextureFormat::Bgra8UnormSrgb;

/// Marker placed on the main 3D `FlyCamera` so the render world can read its
/// exact `ExtractedView`, `TemporalJitter`, and `MainPassResolutionOverride`
/// when projecting the 3D Discover UI pass.
#[derive(Component, Clone, Copy, Default, ExtractComponent)]
pub(crate) struct DiscoverSceneCamera;

/// Current frame's world-space transform and virtual UI layout dimensions of
/// `DiscoverGallerySurface`, extracted to the render world so `DiscoverUiCamera`
/// projects UI vertices straight into the 3D `FlyCamera`'s clip space.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, ExtractResource)]
pub(crate) struct DiscoverSurfacePerspective {
    pub surface_world: Mat4,
    pub virtual_size: Vec2,
    pub active: bool,
}

/// Custom unlit 3D material for `DiscoverGallerySurface` that composites the
/// perspective-projected `DiscoverUiCamera` render target 1:1 in screen space.
///
/// It takes two quads in the same place. The solid one draws the pixels the
/// panel covers whole, in the opaque passes and the prepasses temporal
/// upscaling reads. The `edge` one blends those it covers in part over the
/// scene, so the panel's cut corners show what is behind them.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub(crate) struct DiscoverSurfaceMaterial {
    #[texture(0)]
    #[sampler(1)]
    pub surface_tex: Handle<Image>,
    #[uniform(2)]
    pub look: DiscoverSurfaceLook,
}

#[derive(ShaderType, Debug, Default, Clone, Copy)]
pub(crate) struct DiscoverSurfaceLook {
    /// Color behind a translucent panel, and the panel's own alpha.
    pub backing: LinearRgba,
    /// 1 for the edge quad, 0 for the solid one.
    pub edge: f32,
}

impl Material for DiscoverSurfaceMaterial {
    fn fragment_shader() -> ShaderRef {
        "embedded://spatial_viewer/discover_surface.wgsl".into()
    }

    fn prepass_fragment_shader() -> ShaderRef {
        Self::fragment_shader()
    }

    fn alpha_mode(&self) -> AlphaMode {
        if self.look.edge > 0.5 {
            AlphaMode::Premultiplied
        } else {
            // The shader decides what to discard.
            AlphaMode::Mask(0.5)
        }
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
        // `double_sided_unit_quad()` emits separate front (+Z) and back (-Z)
        // CCW faces, so backface culling rasterizes only the facing side on
        // both the forward pass and opaque prepasses.
        descriptor.primitive.cull_mode = Some(Face::Back);
        Ok(())
    }
}

/// Computes the exact 4x4 matrix transforming Discover UI layout coordinates
/// `(x, y) in [0..virtual_size.x] x [0..virtual_size.y]` directly into the
/// 3D `FlyCamera`'s clip space on the plane of `DiscoverGallerySurface`
/// (`[-0.5, 0.5]^2` in `surface_world` space).
///
/// Column 2 is zero so any non-zero UI Z coordinate stays strictly coplanar
/// with the 3D billboard quad.
pub(crate) fn discover_clip_from_ui(
    fly_clip_from_world: Mat4,
    surface_world: Mat4,
    virtual_size: Vec2,
) -> Mat4 {
    let w = virtual_size.x.max(1.0);
    let h = virtual_size.y.max(1.0);
    let panel_to_local_quad = Mat4::from_cols(
        Vec4::new(1.0 / w, 0.0, 0.0, 0.0),
        Vec4::new(0.0, -1.0 / h, 0.0, 0.0),
        Vec4::ZERO,
        Vec4::new(-0.5, 0.5, 0.0, 1.0),
    );
    fly_clip_from_world * surface_world * panel_to_local_quad
}

/// Resolves the physical `[0..w, 0..h]` viewport that `DiscoverUiCamera`
/// renders into so it matches `FlyCamera`'s active `main_pass_viewport` 1:1
/// (including under DLSS `MainPassResolutionOverride`), clamped to the
/// allocated render target size.
pub(crate) fn resolve_discover_ui_viewport(
    main_pass_size: UVec2,
    rt_target_size: Option<UVec2>,
) -> UVec2 {
    let target = rt_target_size.unwrap_or(main_pass_size).max(UVec2::ONE);
    main_pass_size.min(target).max(UVec2::ONE)
}

pub(crate) struct DiscoverPerspectiveSurfacePlugin;

impl Plugin for DiscoverPerspectiveSurfacePlugin {
    fn build(&self, app: &mut App) {
        if app
            .world()
            .contains_resource::<bevy::asset::io::embedded::EmbeddedAssetRegistry>()
        {
            embedded_asset!(app, "discover_surface.wgsl");
        }
        if app.world().contains_resource::<Assets<Shader>>() {
            app.add_plugins(MaterialPlugin::<DiscoverSurfaceMaterial>::default());
        } else {
            app.init_resource::<Assets<DiscoverSurfaceMaterial>>();
        }
        app.init_resource::<DiscoverSurfacePerspective>()
            .add_plugins((
                ExtractComponentPlugin::<DiscoverUiCamera>::default(),
                ExtractComponentPlugin::<DiscoverSceneCamera>::default(),
            ));
    }

    fn finish(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .add_systems(
                ExtractSchedule,
                extract_resource::<DiscoverSurfacePerspective>,
            )
            .add_systems(
                Render,
                apply_discover_perspective_projection
                    .in_set(RenderSystems::PrepareResources)
                    .before(prepare_view_uniforms),
            );
    }
}

#[allow(clippy::type_complexity)]
fn apply_discover_perspective_projection(
    perspective: Res<DiscoverSurfacePerspective>,
    fly_views: Query<
        (
            &ExtractedView,
            Option<&TemporalJitter>,
            Option<&MainPassResolutionOverride>,
        ),
        With<DiscoverSceneCamera>,
    >,
    mut ui_cameras: Query<(&UiCameraView, &mut ExtractedCamera), With<DiscoverUiCamera>>,
    mut views: Query<&mut ExtractedView, Without<DiscoverSceneCamera>>,
) {
    if !perspective.active || perspective.virtual_size.x < 1.0 || perspective.virtual_size.y < 1.0 {
        return;
    }
    let Ok((fly_view, fly_jitter, main_res_override)) = fly_views.single() else {
        return;
    };
    let main_pass_vp = main_res_override.map_or(fly_view.viewport, |override_res| {
        UVec4::new(
            fly_view.viewport.x,
            fly_view.viewport.y,
            override_res.0.x,
            override_res.0.y,
        )
    });
    let mut fly_clip_from_view = fly_view.clip_from_view;
    if let Some(jitter) = fly_jitter {
        jitter.jitter_projection(&mut fly_clip_from_view, main_pass_vp.zw().as_vec2());
    }
    let fly_clip_from_world = fly_clip_from_view * fly_view.world_from_view.to_matrix().inverse();
    let clip_from_ui = discover_clip_from_ui(
        fly_clip_from_world,
        perspective.surface_world,
        perspective.virtual_size,
    );
    for (ui_view, mut ui_cam) in &mut ui_cameras {
        let active_size =
            resolve_discover_ui_viewport(main_pass_vp.zw(), ui_cam.physical_target_size);
        ui_cam.viewport = Some(Viewport {
            physical_position: UVec2::ZERO,
            physical_size: active_size,
            ..default()
        });
        ui_cam.physical_viewport_size = Some(active_size);
        if let Ok(mut view) = views.get_mut(ui_view.0) {
            view.viewport = UVec4::new(0, 0, active_size.x, active_size.y);
            view.clip_from_world = Some(clip_from_ui);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discover_clip_from_ui_matches_3d_quad_corners_at_grazing_angle() {
        let proj = Projection::Perspective(PerspectiveProjection {
            fov: 45.0_f32.to_radians(),
            aspect_ratio: 16.0 / 9.0,
            near: 0.1,
            ..default()
        });
        let cam_tf =
            Transform::from_xyz(1.9, 0.3, 0.65).looking_at(Vec3::new(-0.8, 0.2, 0.0), Vec3::Y);
        let fly_clip_from_world = proj.get_clip_from_view() * cam_tf.to_matrix().inverse();
        let surface_world = Transform::from_scale(Vec3::new(3.5, 1.96875, 1.0)).to_matrix();
        let virtual_size = Vec2::new(12800.0, 7200.0);

        let clip_from_ui = discover_clip_from_ui(fly_clip_from_world, surface_world, virtual_size);

        let corners = [
            (Vec3::new(0.0, 0.0, 0.0), Vec3::new(-0.5, 0.5, 0.0)),
            (
                Vec3::new(virtual_size.x, 0.0, 0.0),
                Vec3::new(0.5, 0.5, 0.0),
            ),
            (
                Vec3::new(virtual_size.x, virtual_size.y, 0.0),
                Vec3::new(0.5, -0.5, 0.0),
            ),
            (
                Vec3::new(0.0, virtual_size.y, 0.0),
                Vec3::new(-0.5, -0.5, 0.0),
            ),
            // Non-zero Z must flatten strictly onto the quad plane.
            (
                Vec3::new(virtual_size.x * 0.75, virtual_size.y * 0.25, 42.0),
                Vec3::new(0.25, 0.25, 0.0),
            ),
        ];
        for (ui_pos, local_3d) in corners {
            let from_ui = clip_from_ui * ui_pos.extend(1.0);
            let from_3d = fly_clip_from_world * (surface_world * local_3d.extend(1.0));
            assert!(
                from_ui.distance(from_3d) < 1e-4,
                "UI point {ui_pos:?} projected to {from_ui:?}, expected 3D quad {from_3d:?}"
            );
        }
    }

    #[test]
    fn resolve_discover_ui_viewport_matches_main_pass_under_dlss_and_clamps_to_rt() {
        // Native 1:1 resolution
        assert_eq!(
            resolve_discover_ui_viewport(UVec2::new(1920, 1080), Some(UVec2::new(1920, 1080))),
            UVec2::new(1920, 1080)
        );
        // DLSS quality tier: main_pass_viewport is smaller than the full output RT,
        // so DiscoverUiCamera must render strictly into [0..1280, 0..720] for exact
        // 1:1 `textureLoad` without 1-tap bilinear downscaling.
        assert_eq!(
            resolve_discover_ui_viewport(UVec2::new(1280, 720), Some(UVec2::new(1920, 1080))),
            UVec2::new(1280, 720)
        );
        // Transient resize frame where main_pass_viewport exceeds old RT size: clamp cleanly.
        assert_eq!(
            resolve_discover_ui_viewport(UVec2::new(2560, 1440), Some(UVec2::new(1920, 1080))),
            UVec2::new(1920, 1080)
        );
    }
}
