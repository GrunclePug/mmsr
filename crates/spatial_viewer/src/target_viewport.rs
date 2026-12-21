//! Dedicated 3D perspective Target Viewport on `RenderLayers::layer(4)`.
//!
//! Renders the target sphere, unlit camera-facing backdrop gradient, linear
//! depth-fogged graticule/axes/locked vectors/neighbor cards, un-fogged seed
//! image + live vector/handle into an `ImageRenderTarget` whose physical size
//! and `scale_factor` track the UI container's exact logical box.
//!
//! Zero GPU work runs when the Target workspace is hidden or unseeded
//! (`Camera::is_active == false`). Every color comes strictly from
//! `spatial_theme::Theme` via `HudTheme`.

use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;

use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::RenderLayers;
use bevy::camera::{ClearColorConfig, ImageRenderTarget, RenderTarget};
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::math::primitives::{Capsule3d, Cylinder, Rectangle, Torus};
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::pbr::{DistanceFog, FogFalloff};
use bevy::prelude::*;
use bevy::render::render_resource::{
    Extent3d, Face, TextureDimension, TextureFormat, TextureUsages,
};
use bevy::window::PrimaryWindow;
use spatial_api::DisplayCoord;
use spatial_viewer_ui::discovery_panel::math::{
    fov_y, place_neighbors, v_mul, v_norm, Box2, CameraSnapshot, DEFAULT_NEIGHBOR_CAP,
    MAX_DIRECTIONS, NEIGHBOR_LONG_SIDE, SEED_LONG_SIDE,
};
use spatial_viewer_ui::discovery_panel::state::ViewportDrag;
use spatial_viewer_ui::discovery_panel::target::TargetViewportOverlayLayout;
use spatial_viewer_ui::discovery_panel::{destination_leaf, Panel, TargetViewportTexture};
use spatial_viewer_ui::hud_style::{ui_color, ui_color_scaled, HudTheme};
use spatial_viewer_ui::PauseMenuState;

use crate::image_loading::MediaBillboard;
use crate::ExplorerScene;

/// Dedicated render layer for the Discover Target 3D viewport (0=scene, 1=axis gizmo,
/// 2=presentation quad, 3=translate gizmo, 4=Discover Target viewport).
pub const TARGET_RENDER_LAYER: usize = 4;

const MAX_NEIGHBOR_CARDS: usize = DEFAULT_NEIGHBOR_CAP;
const INITIAL_TARGET_PX: u32 = 512;

/// Marker on the dedicated Target viewport 3D camera. Excluded from
/// `disable_camera_msaa` so it preserves `Msaa::Sample4` (§6.1).
#[derive(Component)]
pub struct TargetViewportCamera;

#[derive(Component)]
pub struct TargetViewportSceneEntity;

#[derive(Component)]
struct TargetBackdropQuad;

#[derive(Component)]
struct TargetGraticuleRing(usize);

#[derive(Component)]
struct TargetLimbRing;

#[derive(Component)]
struct TargetHalfAxis {
    axis: usize,
    positive: bool,
}

#[derive(Component)]
struct TargetSeedPlane;

#[derive(Component)]
struct TargetSeedFrame;

#[derive(Component)]
struct TargetNeighborCard(usize);

#[derive(Component)]
struct TargetNeighborFrame(usize);

#[derive(Component)]
struct TargetLockedVector(usize);

#[derive(Component)]
struct TargetLiveShaft;

#[derive(Component)]
struct TargetLiveCasing;

#[derive(Component)]
struct TargetLiveCone;

#[derive(Component)]
struct TargetLiveHandle;

#[derive(Component)]
struct TargetLiveHandleRing;

#[derive(Component)]
struct TargetLiveHalo;

#[derive(Resource, Default)]
struct TargetViewportRenderState {
    physical_size: UVec2,
    scale_factor: f32,
    graticule_minor: f32,
    limb_minor: f32,
    backdrop_top: [f32; 4],
    backdrop_bottom: [f32; 4],
    seed_key: Option<String>,
    neighbor_textures: HashMap<String, Handle<Image>>,
    neighbor_aspects: HashMap<String, f32>,
}

pub struct TargetViewportPlugin;

impl Plugin for TargetViewportPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<TargetViewportRenderState>()
            .add_systems(Startup, setup_target_viewport_scene)
            .add_systems(
                Update,
                (
                    sync_billboard_textures,
                    sync_target_viewport_camera_and_target,
                    sync_backdrop_and_rings,
                    sync_neighbors_and_locked,
                    sync_live_vector,
                )
                    .chain(),
            );
    }
}

fn create_render_target_image(size: UVec2) -> Image {
    let mut image = Image::new_fill(
        Extent3d {
            width: size.x.max(1),
            height: size.y.max(1),
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[0, 0, 0, 255],
        TextureFormat::Bgra8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.texture_descriptor.usage =
        TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::RENDER_ATTACHMENT;
    image
}

/// Builds an unlit unit quad (`[-0.5, 0.5]^2` in XY, facing +Z) with vertical
/// vertex colors from `top` (y = +0.5) to `bottom` (y = -0.5).
fn backdrop_gradient_mesh(top: Color, bottom: Color) -> Mesh {
    let top_lin = top.to_linear().to_f32_array();
    let bot_lin = bottom.to_linear().to_f32_array();
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
        ],
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 0.0, 1.0]; 4]);
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_UV_0,
        vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
    );
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_COLOR,
        vec![bot_lin, bot_lin, top_lin, top_lin],
    );
    mesh.insert_indices(Indices::U32(vec![0, 1, 2, 0, 2, 3]));
    mesh
}

fn ring_torus_mesh(major_radius: f32, minor_radius: f32) -> Mesh {
    let r = minor_radius.clamp(0.0015, 0.04);
    let inner = (major_radius - r).max(0.01);
    let outer = major_radius + r;
    Torus::new(inner, outer)
        .mesh()
        .major_resolution(192)
        .minor_resolution(6)
        .build()
}

/// Builds a 4-wing swept-back stylized split-tip 3D arrowhead aligned along `+Y`.
///
/// The sharp apex sits at `y = tip_y`, four swept split chevron barbs flare out
/// to radius `barb_r` at `y = barb_y`, deep V-notches recess to `(notch_r, notch_y)`,
/// and the rear collar meets the shaft at `(0, collar_y)`. When `shaded` is true,
/// subtle directional facet intensities are baked into vertex colors so split wings
/// stay crisply sculpted even with unlit theme materials.
fn stylized_split_arrow_head_mesh(
    tip_y: f32,
    barb_y: f32,
    notch_y: f32,
    collar_y: f32,
    barb_r: f32,
    notch_r: f32,
    shaded: bool,
) -> Mesh {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut colors: Vec<[f32; 4]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    append_split_arrow_head(
        &mut positions,
        &mut normals,
        &mut colors,
        &mut indices,
        tip_y,
        barb_y,
        notch_y,
        collar_y,
        barb_r,
        notch_r,
        shaded,
    );

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

#[allow(clippy::too_many_arguments)]
fn append_split_arrow_head(
    positions: &mut Vec<[f32; 3]>,
    normals: &mut Vec<[f32; 3]>,
    colors: &mut Vec<[f32; 4]>,
    indices: &mut Vec<u32>,
    tip_y: f32,
    barb_y: f32,
    notch_y: f32,
    collar_y: f32,
    barb_r: f32,
    notch_r: f32,
    shaded: bool,
) {
    let apex = Vec3::new(0.0, tip_y, 0.0);
    let collar = Vec3::new(0.0, collar_y, 0.0);
    let mut wings = [Vec3::ZERO; 4];
    let mut notches = [Vec3::ZERO; 4];
    for k in 0..4 {
        let a = k as f32 * FRAC_PI_2;
        wings[k] = Vec3::new(barb_r * a.cos(), barb_y, barb_r * a.sin());
        let b = (k as f32 + 0.5) * FRAC_PI_2;
        notches[k] = Vec3::new(notch_r * b.cos(), notch_y, notch_r * b.sin());
    }

    let mut push_tri = |p0: Vec3, p1: Vec3, p2: Vec3, shade: f32| {
        let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
        let s = if shaded { shade } else { 1.0 };
        let col = [s, s, s, 1.0];
        let base = positions.len() as u32;
        positions.push(p0.to_array());
        positions.push(p1.to_array());
        positions.push(p2.to_array());
        normals.push(n.to_array());
        normals.push(n.to_array());
        normals.push(n.to_array());
        colors.push(col);
        colors.push(col);
        colors.push(col);
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    };

    for k in 0..4 {
        let prev_v = notches[(k + 3) % 4];
        let wing = wings[k];
        let next_v = notches[k];
        // Leading left and right split-chevron facets (contrasting shades sharpen the central fin ridge).
        push_tri(apex, wing, prev_v, 1.00);
        push_tri(apex, next_v, wing, 0.84);
        // Swept-back trailing chevron undercut facets into the collar notch.
        push_tri(collar, prev_v, wing, 0.66);
        push_tri(collar, wing, next_v, 0.58);
    }
}

/// Builds a combined sleek shaft + mini split-tip arrowhead mesh from `y = 0` to `y = 1.03`
/// for locked Mix direction vectors.
fn locked_arrow_mesh() -> Mesh {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut colors: Vec<[f32; 4]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    const SEGMENTS: usize = 12;
    let r = 0.009_f32;
    let shaft_top = 0.88_f32;
    for i in 0..SEGMENTS {
        let a0 = (i as f32 / SEGMENTS as f32) * std::f32::consts::TAU;
        let a1 = ((i + 1) as f32 / SEGMENTS as f32) * std::f32::consts::TAU;
        let (c0, s0) = (a0.cos(), a0.sin());
        let (c1, s1) = (a1.cos(), a1.sin());
        let p00 = Vec3::new(r * c0, 0.0, r * s0);
        let p10 = Vec3::new(r * c1, 0.0, r * s1);
        let p11 = Vec3::new(r * c1, shaft_top, r * s1);
        let p01 = Vec3::new(r * c0, shaft_top, r * s0);
        let n = Vec3::new((c0 + c1) * 0.5, 0.0, (s0 + s1) * 0.5).normalize_or_zero();
        let base = positions.len() as u32;
        for p in [p00, p10, p11, p01] {
            positions.push(p.to_array());
            normals.push(n.to_array());
            colors.push([0.92, 0.92, 0.92, 1.0]);
        }
        indices.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
    }

    append_split_arrow_head(
        &mut positions,
        &mut normals,
        &mut colors,
        &mut indices,
        1.03,
        0.80,
        0.89,
        0.86,
        0.052,
        0.014,
        true,
    );

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

fn setup_target_viewport_scene(
    mut commands: Commands,
    theme: Res<HudTheme>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut viewport_tex: ResMut<TargetViewportTexture>,
    mut render_state: ResMut<TargetViewportRenderState>,
) {
    let layer = RenderLayers::layer(TARGET_RENDER_LAYER);
    let init_size = UVec2::splat(INITIAL_TARGET_PX);
    let rt_handle = images.add(create_render_target_image(init_size));
    viewport_tex.handle = Some(rt_handle.clone());
    render_state.physical_size = init_size;
    render_state.scale_factor = 1.0;
    render_state.graticule_minor = 0.006;
    render_state.limb_minor = 0.007;
    render_state.backdrop_top = theme.void.background.top.0;
    render_state.backdrop_bottom = theme.void.background.bottom.0;

    let clear_col = ui_color(theme.void.background.bottom);

    // Dedicated perspective camera (layer 4, order -3, Tonemapping::None, Msaa::Sample4,
    // opaque solid clear color, linear DistanceFog). Starts inactive until modal opens!
    commands.spawn((
        Camera3d::default(),
        Camera {
            order: -3,
            is_active: false,
            clear_color: ClearColorConfig::Custom(clear_col),
            ..default()
        },
        RenderTarget::Image(ImageRenderTarget {
            handle: rt_handle,
            scale_factor: 1.0,
        }),
        Projection::from(PerspectiveProjection {
            fov: (35.0_f32).to_radians(),
            near: 0.05,
            far: 120.0,
            ..default()
        }),
        Tonemapping::None,
        Msaa::Sample4,
        DistanceFog {
            color: clear_col,
            falloff: FogFalloff::Linear {
                start: 2.0,
                end: 7.0,
            },
            ..default()
        },
        Transform::from_xyz(0.0, 1.5, 4.5).looking_at(Vec3::ZERO, Vec3::Y),
        layer.clone(),
        TargetViewportCamera,
        TargetViewportSceneEntity,
        Name::new("discover target viewport camera"),
    ));

    // 1. Unlit camera-facing backdrop gradient quad (fog_enabled: false).
    let backdrop_mesh = meshes.add(backdrop_gradient_mesh(
        ui_color(theme.void.background.top),
        ui_color(theme.void.background.bottom),
    ));
    let backdrop_mat = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        unlit: true,
        fog_enabled: false,
        cull_mode: None,
        ..default()
    });
    commands.spawn((
        Mesh3d(backdrop_mesh),
        MeshMaterial3d(backdrop_mat),
        Transform::from_xyz(0.0, 0.0, -10.0),
        layer.clone(),
        TargetBackdropQuad,
        TargetViewportSceneEntity,
        Name::new("discover target backdrop"),
    ));

    // 2. Three orthogonal 192-segment graticule toruses colored by normal axis (fog_enabled: true):
    //    X (YZ plane) = axis 0, Y (XZ equator) = axis 1, Z (XY meridian) = axis 2.
    let grat_mesh = meshes.add(ring_torus_mesh(1.0, render_state.graticule_minor));
    for (axis, rot, name) in [
        (
            0usize,
            Quat::from_rotation_z(FRAC_PI_2),
            "discover graticule yz",
        ),
        (1usize, Quat::IDENTITY, "discover graticule xz"),
        (
            2usize,
            Quat::from_rotation_x(FRAC_PI_2),
            "discover graticule xy",
        ),
    ] {
        let grat_mat = materials.add(StandardMaterial {
            base_color: axis_ring_color(&theme, axis),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            fog_enabled: true,
            ..default()
        });
        commands.spawn((
            Mesh3d(grat_mesh.clone()),
            MeshMaterial3d(grat_mat),
            Transform::from_rotation(rot),
            layer.clone(),
            TargetGraticuleRing(axis),
            TargetViewportSceneEntity,
            Name::new(name),
        ));
    }

    // 3. Camera-facing 192-segment silhouette limb ring (fog_enabled: false).
    let limb_mesh = meshes.add(ring_torus_mesh(1.0, render_state.limb_minor));
    let limb_mat = materials.add(StandardMaterial {
        base_color: ui_color(theme.border.specular),
        alpha_mode: AlphaMode::Blend,
        unlit: true,
        fog_enabled: false,
        ..default()
    });
    commands.spawn((
        Mesh3d(limb_mesh),
        MeshMaterial3d(limb_mat),
        Transform::IDENTITY,
        layer.clone(),
        TargetLimbRing,
        TargetViewportSceneEntity,
        Name::new("discover silhouette limb"),
    ));

    // 4. Six 16-sided half-axis capsules (±0.74..±1.30, never crossing seed; fog_enabled: true).
    let capsule_mesh = meshes.add(
        Capsule3d::new(0.009, 0.542)
            .mesh()
            .longitudes(16)
            .latitudes(8)
            .build(),
    );
    let axis_dirs = [Vec3::X, Vec3::Y, Vec3::Z];
    for (axis, dir) in axis_dirs.iter().enumerate() {
        for positive in [false, true] {
            let signed = if positive { *dir } else { -*dir };
            let col = axis_capsule_color(&theme, axis, positive);
            let mat = materials.add(StandardMaterial {
                base_color: col,
                alpha_mode: AlphaMode::Blend,
                unlit: true,
                fog_enabled: true,
                ..default()
            });
            let rot = Quat::from_rotation_arc(Vec3::Y, signed);
            commands.spawn((
                Mesh3d(capsule_mesh.clone()),
                MeshMaterial3d(mat),
                Transform::from_translation(signed * 1.02).with_rotation(rot),
                layer.clone(),
                TargetHalfAxis { axis, positive },
                TargetViewportSceneEntity,
                Name::new("discover half-axis"),
            ));
        }
    }

    // 5. Seed image quad + 1.5 px backing frame (fog_enabled: false).
    let quad_mesh = meshes.add(Rectangle::new(1.0, 1.0));
    let seed_frame_mat = materials.add(StandardMaterial {
        base_color: ui_color(theme.search.highlight),
        unlit: true,
        fog_enabled: false,
        cull_mode: None,
        ..default()
    });
    commands.spawn((
        Mesh3d(quad_mesh.clone()),
        MeshMaterial3d(seed_frame_mat),
        Transform::IDENTITY,
        layer.clone(),
        TargetSeedFrame,
        TargetViewportSceneEntity,
        Name::new("discover seed frame"),
    ));
    let seed_mat = materials.add(StandardMaterial {
        base_color: ui_color(theme.surface.raised.top),
        unlit: true,
        fog_enabled: false,
        cull_mode: None,
        ..default()
    });
    commands.spawn((
        Mesh3d(quad_mesh.clone()),
        MeshMaterial3d(seed_mat),
        Transform::IDENTITY,
        layer.clone(),
        TargetSeedPlane,
        TargetViewportSceneEntity,
        Name::new("discover seed plane"),
    ));

    // 6. Up to 32 pooled neighbor thumbnail cards + backing border frames (fog_enabled: true).
    for idx in 0..MAX_NEIGHBOR_CARDS {
        let frame_mat = materials.add(StandardMaterial {
            base_color: ui_color(theme.border.specular),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            fog_enabled: true,
            cull_mode: None,
            ..default()
        });
        commands.spawn((
            Mesh3d(quad_mesh.clone()),
            MeshMaterial3d(frame_mat),
            Transform::IDENTITY,
            Visibility::Hidden,
            layer.clone(),
            TargetNeighborFrame(idx),
            TargetViewportSceneEntity,
            Name::new("discover neighbor frame"),
        ));
        let card_mat = materials.add(StandardMaterial {
            base_color: ui_color(theme.surface.raised.top),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            fog_enabled: true,
            cull_mode: None,
            ..default()
        });
        commands.spawn((
            Mesh3d(quad_mesh.clone()),
            MeshMaterial3d(card_mat),
            Transform::IDENTITY,
            Visibility::Hidden,
            layer.clone(),
            TargetNeighborCard(idx),
            TargetViewportSceneEntity,
            Name::new("discover neighbor card"),
        ));
    }

    // 7. Up to 64 pooled locked-direction stylized mini arrows (fog_enabled: true).
    let locked_mesh = meshes.add(locked_arrow_mesh());
    for idx in 0..MAX_DIRECTIONS {
        let mat = materials.add(StandardMaterial {
            base_color: ui_color(theme.search.domain.accent.with_alpha(0.5)),
            alpha_mode: AlphaMode::Blend,
            unlit: true,
            fog_enabled: true,
            cull_mode: Some(Face::Back),
            ..default()
        });
        commands.spawn((
            Mesh3d(locked_mesh.clone()),
            MeshMaterial3d(mat),
            Transform::IDENTITY,
            Visibility::Hidden,
            layer.clone(),
            TargetLockedVector(idx),
            TargetViewportSceneEntity,
            Name::new("discover locked vector"),
        ));
    }

    // 8. Live vector: 24-sided shaft + inverted-hull ink.inverse casing + stylized split-tip 3D
    //    arrowhead + inverted-hull dark silhouette casing + hover/drag reticle ring + soft radial
    //    halo (ALL fog_enabled: false).
    //    `Face::Front` culling on the enlarged casing renders only its far interior walls, so the
    //    amber shaft and highlighted split arrowhead stay 100% uncovered from every viewing angle
    //    (including head-on) while retaining a crisp dark outline around the silhouette.
    let casing_mesh = meshes.add(Cylinder::new(0.029, 0.876).mesh().resolution(24).build());
    let casing_mat = materials.add(StandardMaterial {
        base_color: ui_color(theme.ink.inverse),
        unlit: true,
        fog_enabled: false,
        cull_mode: Some(Face::Front),
        ..default()
    });
    commands.spawn((
        Mesh3d(casing_mesh),
        MeshMaterial3d(casing_mat.clone()),
        Transform::IDENTITY,
        Visibility::Hidden,
        layer.clone(),
        TargetLiveCasing,
        TargetViewportSceneEntity,
        Name::new("discover live shaft casing"),
    ));

    let shaft_mesh = meshes.add(Cylinder::new(0.021, 0.87).mesh().resolution(24).build());
    let live_shaft_mat = materials.add(StandardMaterial {
        base_color: ui_color(theme.search.domain.accent),
        unlit: true,
        fog_enabled: false,
        ..default()
    });
    commands.spawn((
        Mesh3d(shaft_mesh),
        MeshMaterial3d(live_shaft_mat),
        Transform::IDENTITY,
        Visibility::Hidden,
        layer.clone(),
        TargetLiveShaft,
        TargetViewportSceneEntity,
        Name::new("discover live shaft"),
    ));

    let split_head_mesh = meshes.add(stylized_split_arrow_head_mesh(
        0.23, -0.12, 0.02, -0.02, 0.112, 0.026, true,
    ));
    let live_tip_mat = materials.add(StandardMaterial {
        base_color: ui_color(theme.search.highlight),
        unlit: true,
        fog_enabled: false,
        cull_mode: Some(Face::Back),
        ..default()
    });
    commands.spawn((
        Mesh3d(split_head_mesh),
        MeshMaterial3d(live_tip_mat.clone()),
        Transform::IDENTITY,
        Visibility::Hidden,
        layer.clone(),
        TargetLiveCone,
        TargetViewportSceneEntity,
        Name::new("discover live split arrowhead"),
    ));

    let split_casing_mesh = meshes.add(stylized_split_arrow_head_mesh(
        0.23, -0.12, 0.02, -0.02, 0.112, 0.026, false,
    ));
    commands.spawn((
        Mesh3d(split_casing_mesh),
        MeshMaterial3d(casing_mat),
        Transform::IDENTITY,
        Visibility::Hidden,
        layer.clone(),
        TargetLiveHandle,
        TargetViewportSceneEntity,
        Name::new("discover live split arrowhead casing"),
    ));

    // Tactile hover/drag reticle ring shown around the split tip only while hovering or dragging.
    let hover_ring_mesh = meshes.add(
        Torus::new(0.098, 0.109)
            .mesh()
            .major_resolution(64)
            .minor_resolution(6)
            .build(),
    );
    let hover_ring_mat = materials.add(StandardMaterial {
        base_color: ui_color(theme.search.highlight.with_alpha(0.75)),
        alpha_mode: AlphaMode::Blend,
        unlit: true,
        fog_enabled: false,
        ..default()
    });
    commands.spawn((
        Mesh3d(hover_ring_mesh),
        MeshMaterial3d(hover_ring_mat),
        Transform::IDENTITY,
        Visibility::Hidden,
        layer.clone(),
        TargetLiveHandleRing,
        TargetViewportSceneEntity,
        Name::new("discover live hover reticle"),
    ));

    let halo_tex = images.add(build_radial_halo_image());
    let halo_mat = materials.add(StandardMaterial {
        base_color: ui_color(theme.search.domain.glow),
        base_color_texture: Some(halo_tex),
        alpha_mode: AlphaMode::Blend,
        unlit: true,
        fog_enabled: false,
        cull_mode: None,
        ..default()
    });
    commands.spawn((
        Mesh3d(quad_mesh),
        MeshMaterial3d(halo_mat),
        Transform::IDENTITY,
        Visibility::Hidden,
        layer,
        TargetLiveHalo,
        TargetViewportSceneEntity,
        Name::new("discover live handle halo"),
    ));
}

/// Generates a smooth circular radial-glow texture (white RGB, radial alpha
/// falloff reaching zero strictly inside the quad border) so the aim handle's
/// halo renders as a soft circular bloom with no square quad edges.
fn build_radial_halo_image() -> Image {
    const SIZE: usize = 64;
    let mut data = Vec::with_capacity(SIZE * SIZE * 4);
    let half = (SIZE as f32 - 1.0) * 0.5;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let dx = (x as f32 - half) / half;
            let dy = (y as f32 - half) / half;
            let r = (dx * dx + dy * dy).sqrt().min(1.0);
            let alpha = ((1.0 - r).powf(2.2) * 255.0).round().clamp(0.0, 255.0) as u8;
            data.extend_from_slice(&[255, 255, 255, alpha]);
        }
    }
    Image::new(
        Extent3d {
            width: SIZE as u32,
            height: SIZE as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    )
}

fn axis_ring_color(theme: &HudTheme, axis: usize) -> Color {
    ui_color(theme.axes.colors[axis.min(2)].with_alpha(0.56))
}

fn axis_capsule_color(theme: &HudTheme, axis: usize, positive: bool) -> Color {
    let base = theme.axes.colors[axis.min(2)];
    if positive {
        ui_color(base)
    } else {
        ui_color_scaled(base, theme.axes.neg_axis_scale)
    }
}

/// Syncs seed and neighbor textures, aspect ratios, and display names from the
/// main scene's loaded `MediaBillboard` entities and `ExplorerScene.image_points`
/// into `TargetViewportTexture`.
fn sync_billboard_textures(
    mut panel: ResMut<Panel>,
    pause: Res<PauseMenuState>,
    scene: Option<Res<ExplorerScene>>,
    billboards: Query<&MediaBillboard>,
    mut viewport_tex: ResMut<TargetViewportTexture>,
    mut render_state: ResMut<TargetViewportRenderState>,
) {
    if !pause.discovering() {
        return;
    }

    // 1. Seed texture, aspect, and friendly display name.
    // Immediately clear stale seed texture whenever `seed_key` changes (M10).
    if render_state.seed_key != panel.target.seed_key {
        render_state.seed_key = panel.target.seed_key.clone();
        viewport_tex.seed_texture = None;
        viewport_tex.seed_aspect = 0.0;
        panel.target.seed_texture_loaded = false;
    }

    if let Some(seed_key) = panel.target.seed_key.clone() {
        let mut found_tex: Option<Handle<Image>> = None;
        let mut found_aspect: Option<f32> = None;
        let mut found_name: Option<String> = None;

        for bb in &billboards {
            if bb.point_key.as_deref() == Some(seed_key.as_str()) {
                if let Some(h) = &bb.surface_assets.texture_handle {
                    found_tex = Some(h.clone());
                }
                if let Some(sz) = bb.source_size {
                    if sz.x > 0 && sz.y > 0 {
                        found_aspect = Some(sz.x as f32 / sz.y as f32);
                    }
                }
                if !bb.path.is_empty() {
                    found_name = Some(destination_leaf(&bb.path).to_owned());
                }
                break;
            }
        }
        if found_name.is_none() || found_aspect.is_none() {
            if let Some(scene) = scene.as_deref() {
                if let Some(pt) = scene
                    .image_points
                    .iter()
                    .find(|p| p.point_key.as_deref() == Some(seed_key.as_str()))
                {
                    if found_aspect.is_none() {
                        if let Some(sz) = pt.source_size {
                            if sz.x > 0 && sz.y > 0 {
                                found_aspect = Some(sz.x as f32 / sz.y as f32);
                            }
                        }
                    }
                    if found_name.is_none() && !pt.path.is_empty() {
                        found_name = Some(destination_leaf(&pt.path).to_owned());
                    }
                }
            }
        }

        if let Some(tex) = found_tex {
            viewport_tex.seed_texture = Some(tex);
            panel.target.seed_texture_loaded = true;
        } else {
            viewport_tex.seed_texture = None;
            panel.target.seed_texture_loaded = false;
        }
        if let Some(asp) = found_aspect {
            viewport_tex.seed_aspect = asp;
        }
        if panel.target.seed_name.is_empty() {
            if let Some(name) = found_name {
                panel.target.seed_name = name;
            }
        }
    }

    // 2. Neighbor textures, aspects, and display names (up to 32 placed neighbors).
    if let Some(session) = &panel.target.session {
        let placed = place_neighbors(
            session
                .neighbors
                .iter()
                .map(|n| (n.key.as_str(), n.distance, n.position)),
            session.mean_neighbor_angle,
            MAX_NEIGHBOR_CARDS,
        );
        if placed.is_empty() {
            return;
        }
        for bb in &billboards {
            let Some(key) = bb.point_key.as_deref() else {
                continue;
            };
            if !placed.iter().any(|nb| nb.key == key) {
                continue;
            }
            if let Some(h) = &bb.surface_assets.texture_handle {
                render_state
                    .neighbor_textures
                    .insert(key.to_owned(), h.clone());
            }
            if let Some(sz) = bb.source_size {
                if sz.x > 0 && sz.y > 0 {
                    render_state
                        .neighbor_aspects
                        .insert(key.to_owned(), sz.x as f32 / sz.y as f32);
                }
            }
            if !bb.path.is_empty() {
                viewport_tex
                    .neighbor_names
                    .insert(key.to_owned(), destination_leaf(&bb.path).to_owned());
            }
        }
        if let Some(scene) = scene.as_deref() {
            for nb in &placed {
                if viewport_tex.neighbor_names.contains_key(&nb.key)
                    && render_state.neighbor_aspects.contains_key(&nb.key)
                {
                    continue;
                }
                if let Some(pt) = scene
                    .image_points
                    .iter()
                    .find(|p| p.point_key.as_deref() == Some(nb.key.as_str()))
                {
                    if let Some(sz) = pt.source_size {
                        if sz.x > 0 && sz.y > 0 {
                            render_state
                                .neighbor_aspects
                                .entry(nb.key.clone())
                                .or_insert(sz.x as f32 / sz.y as f32);
                        }
                    }
                    if !pt.path.is_empty() {
                        viewport_tex
                            .neighbor_names
                            .entry(nb.key.clone())
                            .or_insert_with(|| destination_leaf(&pt.path).to_owned());
                    }
                }
            }
        }
    }
}

/// Maximum physical edge of the 4x MSAA Target 3D sphere render target so
/// zooming into the 3D Discover panel stays crisp without unbounded VRAM growth.
const MAX_TARGET_VIEWPORT_SIDE: u32 = 2048;

/// Computes physical render-target dimensions for logical viewport `(w, h)` and
/// `scale_factor`, clamping the longest edge aspect-preservingly to
/// `MAX_TARGET_VIEWPORT_SIDE`.
pub fn target_physical_size(logical_size: Vec2, scale_factor: f32) -> UVec2 {
    let sf = scale_factor.max(0.5);
    let raw_w = (logical_size.x * sf).round().max(1.0);
    let raw_h = (logical_size.y * sf).round().max(1.0);
    let max_dim = raw_w.max(raw_h);
    let clamp = if max_dim > MAX_TARGET_VIEWPORT_SIDE as f32 {
        MAX_TARGET_VIEWPORT_SIDE as f32 / max_dim
    } else {
        1.0
    };
    UVec2::new(
        (raw_w * clamp).round().max(1.0) as u32,
        (raw_h * clamp).round().max(1.0) as u32,
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn sync_target_viewport_camera_and_target(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    in_world: Option<Res<spatial_viewer_ui::DiscoverInWorld>>,
    theme: Res<HudTheme>,
    overlay_layout: Res<TargetViewportOverlayLayout>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut images: ResMut<Assets<Image>>,
    mut viewport_tex: ResMut<TargetViewportTexture>,
    mut render_state: ResMut<TargetViewportRenderState>,
    mut cam_q: Query<
        (
            &mut Camera,
            &mut RenderTarget,
            &mut Projection,
            &mut Transform,
            &mut DistanceFog,
            &mut Msaa,
        ),
        With<TargetViewportCamera>,
    >,
) {
    let Ok((mut camera, mut target, mut projection, mut transform, mut fog, mut msaa)) =
        cam_q.single_mut()
    else {
        return;
    };

    let live = pause.discovering() && panel.is_target_viewport_live();
    let vp_size = overlay_layout.viewport_size;
    let active = live && vp_size.x >= 16.0 && vp_size.y >= 16.0;
    if camera.is_active != active {
        camera.is_active = active;
    }
    if viewport_tex.active != active {
        viewport_tex.active = active;
    }
    if viewport_tex.logical_size != vp_size {
        viewport_tex.logical_size = vp_size;
    }
    msaa.set_if_neq(Msaa::Sample4);

    let clear_col = ui_color(theme.void.background.bottom);
    if !matches!(camera.clear_color, ClearColorConfig::Custom(c) if c == clear_col) {
        camera.clear_color = ClearColorConfig::Custom(clear_col);
    }
    if !active {
        return;
    }

    let scale_factor = in_world
        .as_deref()
        .filter(|world| world.enabled && pause.discovering())
        .map(spatial_viewer_ui::DiscoverInWorld::effective_scale_factor)
        .unwrap_or_else(|| windows.single().ok().map_or(1.0, Window::scale_factor));
    viewport_tex.scale_factor = scale_factor;
    let phys = target_physical_size(vp_size, scale_factor);
    if phys != render_state.physical_size {
        let old_handle = viewport_tex.handle.take();
        let new_handle = images.add(create_render_target_image(phys));
        *target = RenderTarget::Image(ImageRenderTarget {
            handle: new_handle.clone(),
            scale_factor,
        });
        viewport_tex.handle = Some(new_handle);
        if let Some(old) = old_handle {
            images.remove(old.id());
        }
        render_state.physical_size = phys;
        render_state.scale_factor = scale_factor;
    } else if (scale_factor - render_state.scale_factor).abs() > 1e-4 {
        if let RenderTarget::Image(ref mut img_target) = *target {
            img_target.scale_factor = scale_factor;
        }
        render_state.scale_factor = scale_factor;
    }

    let w = vp_size.x as f64;
    let h = vp_size.y as f64;
    let snap = CameraSnapshot::build(panel.target.cam, w, h);

    transform.translation = Vec3::new(snap.pos[0] as f32, snap.pos[1] as f32, snap.pos[2] as f32);
    transform.look_at(Vec3::ZERO, Vec3::Y);

    let fy = fov_y(w, h) as f32;
    if let Projection::Perspective(ref mut p) = *projection {
        p.fov = fy;
        p.aspect_ratio = (w / h) as f32;
        p.near = 0.05;
        p.far = ((snap.d * 5.0) as f32).max(100.0);
    }

    fog.color = clear_col;
    fog.falloff = FogFalloff::Linear {
        start: (snap.d - snap.frame).max(0.05) as f32,
        end: (snap.d + 2.2 * snap.frame) as f32,
    };
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn sync_backdrop_and_rings(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    theme: Res<HudTheme>,
    viewport_tex: Res<TargetViewportTexture>,
    overlay_layout: Res<TargetViewportOverlayLayout>,
    mut render_state: ResMut<TargetViewportRenderState>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut backdrop_and_rings: ParamSet<(
        Query<(&mut Transform, &mut Mesh3d), With<TargetBackdropQuad>>,
        Query<(
            &TargetGraticuleRing,
            &mut Mesh3d,
            &MeshMaterial3d<StandardMaterial>,
        )>,
        Query<
            (
                &mut Transform,
                &mut Mesh3d,
                &MeshMaterial3d<StandardMaterial>,
            ),
            With<TargetLimbRing>,
        >,
        Query<(&TargetHalfAxis, &MeshMaterial3d<StandardMaterial>)>,
        Query<(&mut Transform, &MeshMaterial3d<StandardMaterial>), With<TargetSeedPlane>>,
        Query<(&mut Transform, &MeshMaterial3d<StandardMaterial>), With<TargetSeedFrame>>,
    )>,
) {
    let active = pause.discovering()
        && panel.is_target_viewport_live()
        && overlay_layout.viewport_size.x >= 16.0
        && overlay_layout.viewport_size.y >= 16.0;
    if !active {
        return;
    }

    let w = overlay_layout.viewport_size.x as f64;
    let h = overlay_layout.viewport_size.y as f64;
    let snap = CameraSnapshot::build(panel.target.cam, w, h);
    let cam_pos = Vec3::new(snap.pos[0] as f32, snap.pos[1] as f32, snap.pos[2] as f32);
    let cam_rot = Transform::from_translation(cam_pos)
        .looking_at(Vec3::ZERO, Vec3::Y)
        .rotation;
    let cam_v = Vec3::new(snap.v[0] as f32, snap.v[1] as f32, snap.v[2] as f32);
    let cam_f = -cam_v;
    let s0 = (snap.focal / snap.d) as f32;

    // 1. Backdrop gradient quad at 2.5 * d behind origin (3.5 * d from camera).
    let fy = fov_y(w, h) as f32;
    let dist_from_cam = (3.5 * snap.d) as f32;
    let quad_h = 2.0 * dist_from_cam * (fy * 0.5).tan() * 1.15;
    let quad_w = quad_h * (w / h) as f32;
    let theme_bg_changed = render_state.backdrop_top != theme.void.background.top.0
        || render_state.backdrop_bottom != theme.void.background.bottom.0;
    for (mut tf, mut mesh3d) in &mut backdrop_and_rings.p0() {
        tf.translation = cam_f * (2.5 * snap.d) as f32;
        tf.rotation = cam_rot;
        tf.scale = Vec3::new(quad_w, quad_h, 1.0);
        if theme_bg_changed {
            let old_id = mesh3d.0.id();
            mesh3d.0 = meshes.add(backdrop_gradient_mesh(
                ui_color(theme.void.background.top),
                ui_color(theme.void.background.bottom),
            ));
            meshes.remove(old_id);
        }
    }
    if theme_bg_changed {
        render_state.backdrop_top = theme.void.background.top.0;
        render_state.backdrop_bottom = theme.void.background.bottom.0;
    }

    // 2. Graticule toruses: minor radius `0.625 * d / F` rebuilt only on >5% change.
    let want_grat_minor = (0.625 * snap.d / snap.focal) as f32;
    let rebuild_grat = (want_grat_minor - render_state.graticule_minor).abs()
        / render_state.graticule_minor.max(1e-4)
        > 0.05;
    let new_grat_mesh = rebuild_grat.then(|| {
        render_state.graticule_minor = want_grat_minor;
        meshes.add(ring_torus_mesh(1.0, want_grat_minor))
    });
    for (ring, mut mesh3d, mat_h) in &mut backdrop_and_rings.p1() {
        if let Some(ref h) = new_grat_mesh {
            mesh3d.0 = h.clone();
        }
        if let Some(mat) = materials.get_mut(&mat_h.0) {
            mat.base_color = axis_ring_color(&theme, ring.0);
        }
    }

    // 3. Camera-facing silhouette limb ring at `v / d`, radius `sqrt(1 - 1/d²)`.
    let limb_r = (1.0 - 1.0 / (snap.d * snap.d)).max(0.01).sqrt() as f32;
    let want_limb_minor = (0.75 * snap.d / snap.focal) as f32;
    let rebuild_limb = (want_limb_minor - render_state.limb_minor).abs()
        / render_state.limb_minor.max(1e-4)
        > 0.05;
    let limb_col = ui_color(theme.border.specular);
    for (mut tf, mut mesh3d, mat_h) in &mut backdrop_and_rings.p2() {
        tf.translation = cam_v * (1.0 / snap.d) as f32;
        tf.rotation = cam_rot * Quat::from_rotation_x(FRAC_PI_2);
        tf.scale = Vec3::splat(limb_r);
        if rebuild_limb {
            render_state.limb_minor = want_limb_minor;
            let old_id = mesh3d.0.id();
            mesh3d.0 = meshes.add(ring_torus_mesh(1.0, want_limb_minor / limb_r.max(0.1)));
            meshes.remove(old_id);
        }
        if let Some(mat) = materials.get_mut(&mat_h.0) {
            mat.base_color = limb_col;
        }
    }

    // 4. Half-axis capsule colors synced with live theme.
    for (ha, mat_h) in &mut backdrop_and_rings.p3() {
        if let Some(mat) = materials.get_mut(&mat_h.0) {
            mat.base_color = axis_capsule_color(&theme, ha.axis, ha.positive);
        }
    }

    // 5. Seed image quad & 1.5 px backing frame.
    let aspect = if viewport_tex.seed_aspect > 0.01 {
        viewport_tex.seed_aspect
    } else {
        1.5
    };
    let (seed_w, seed_h) = if aspect >= 1.0 {
        (SEED_LONG_SIDE as f32, (SEED_LONG_SIDE as f32) / aspect)
    } else {
        ((SEED_LONG_SIDE as f32) * aspect, SEED_LONG_SIDE as f32)
    };
    let border_world = (3.0 / s0.max(1.0)).clamp(0.012, 0.08);
    for (mut tf, mat_h) in &mut backdrop_and_rings.p4() {
        tf.translation = Vec3::ZERO;
        tf.rotation = cam_rot;
        tf.scale = Vec3::new(seed_w, seed_h, 1.0);
        if let Some(mat) = materials.get_mut(&mat_h.0) {
            if let Some(tex) = &viewport_tex.seed_texture {
                mat.base_color_texture = Some(tex.clone());
                mat.base_color = Color::WHITE;
            } else {
                mat.base_color_texture = None;
                mat.base_color = ui_color(theme.surface.raised.top);
            }
        }
    }
    let frame_col = ui_color(theme.search.highlight);
    for (mut tf, mat_h) in &mut backdrop_and_rings.p5() {
        tf.translation = cam_f * 0.004;
        tf.rotation = cam_rot;
        tf.scale = Vec3::new(seed_w + border_world, seed_h + border_world, 1.0);
        if let Some(mat) = materials.get_mut(&mat_h.0) {
            mat.base_color = frame_col;
        }
    }
}

/// Computes neighbor card opacity: drops to 50% ONLY when the card is in front
/// of the seed AND overlaps the seed's screen-space footprint (L3).
pub(crate) fn neighbor_card_alpha(
    outlier: bool,
    in_front_of_seed: bool,
    card_box: Box2,
    seed_box: Box2,
) -> f32 {
    let mut alpha = if outlier { 0.55 } else { 1.0 };
    if in_front_of_seed && card_box.hits(seed_box) {
        alpha *= 0.50;
    }
    alpha
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn sync_neighbors_and_locked(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    theme: Res<HudTheme>,
    viewport_tex: Res<TargetViewportTexture>,
    overlay_layout: Res<TargetViewportOverlayLayout>,
    render_state: Res<TargetViewportRenderState>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut nb_and_locked: ParamSet<(
        Query<(
            &TargetNeighborCard,
            &mut Transform,
            &mut Visibility,
            &MeshMaterial3d<StandardMaterial>,
        )>,
        Query<(
            &TargetNeighborFrame,
            &mut Transform,
            &mut Visibility,
            &MeshMaterial3d<StandardMaterial>,
        )>,
        Query<(
            &TargetLockedVector,
            &mut Transform,
            &mut Visibility,
            &MeshMaterial3d<StandardMaterial>,
        )>,
    )>,
) {
    let active = pause.discovering()
        && panel.is_target_viewport_live()
        && overlay_layout.viewport_size.x >= 16.0
        && overlay_layout.viewport_size.y >= 16.0;
    if !active {
        return;
    }

    let w = overlay_layout.viewport_size.x as f64;
    let h = overlay_layout.viewport_size.y as f64;
    let snap = CameraSnapshot::build(panel.target.cam, w, h);
    let cam_pos = Vec3::new(snap.pos[0] as f32, snap.pos[1] as f32, snap.pos[2] as f32);
    let cam_rot = Transform::from_translation(cam_pos)
        .looking_at(Vec3::ZERO, Vec3::Y)
        .rotation;
    let cam_v = Vec3::new(snap.v[0] as f32, snap.v[1] as f32, snap.v[2] as f32);
    let cam_f = -cam_v;
    let s0 = (snap.focal / snap.d) as f32;

    // 6. Up to 32 neighbor thumbnail cards (fog_enabled: true).
    let placed_neighbors = if panel.target.show_neighbors {
        panel
            .target
            .session
            .as_ref()
            .map(|session| {
                place_neighbors(
                    session
                        .neighbors
                        .iter()
                        .map(|n| (n.key.as_str(), n.distance, n.position)),
                    session.mean_neighbor_angle,
                    MAX_NEIGHBOR_CARDS,
                )
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let max_r = (snap.frame - 0.05).max(0.35);
    let hover_idx = panel.target.hovered_neighbor;
    let raised_col = theme.surface.raised.top;
    let nb_border_idle = theme.border.specular;
    let nb_border_hover = theme.search.highlight;

    let seed_aspect = if viewport_tex.seed_aspect > 0.01 {
        viewport_tex.seed_aspect as f64
    } else {
        1.5
    };
    let seed_box = overlay_layout
        .seed_rect
        .unwrap_or_else(|| snap.seed_rect(seed_aspect));

    let card_geom = |idx: usize| -> Option<(Vec3, Vec2, f32, bool, &str)> {
        let nb = placed_neighbors.get(idx)?;
        let outlier = nb.radius > max_r;
        let r = nb.radius.min(max_r);
        let p = v_mul(nb.dir, r);
        let pos = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
        let asp = render_state
            .neighbor_aspects
            .get(&nb.key)
            .copied()
            .filter(|a| *a > 0.01)
            .unwrap_or(1.25);
        let long = NEIGHBOR_LONG_SIDE as f32;
        let size = if asp >= 1.0 {
            Vec2::new(long, long / asp)
        } else {
            Vec2::new(long * asp, long)
        };
        let q = snap.project(p);
        let in_front_of_seed = pos.dot(cam_v) > 0.0 && q.z > 0.05;
        let card_box = Box2::from_center(q.x, q.y, size.x as f64 * q.s, size.y as f64 * q.s);
        let alpha = neighbor_card_alpha(outlier, in_front_of_seed, card_box, seed_box);
        Some((pos, size, alpha, hover_idx == Some(idx), nb.key.as_str()))
    };

    for (card, mut tf, mut vis, mat_h) in &mut nb_and_locked.p0() {
        if let Some((pos, size, alpha, _hovered, key)) = card_geom(card.0) {
            *vis = Visibility::Visible;
            tf.translation = pos;
            tf.rotation = cam_rot;
            tf.scale = Vec3::new(size.x, size.y, 1.0);
            if let Some(mat) = materials.get_mut(&mat_h.0) {
                if let Some(tex) = render_state.neighbor_textures.get(key) {
                    mat.base_color_texture = Some(tex.clone());
                    mat.base_color = Color::WHITE.with_alpha(alpha);
                } else {
                    mat.base_color_texture = None;
                    mat.base_color = ui_color(raised_col.with_alpha(raised_col.0[3] * alpha));
                }
            }
        } else {
            *vis = Visibility::Hidden;
        }
    }
    let nb_border_pad = (2.5 / s0.max(1.0)).clamp(0.01, 0.05);
    for (frame, mut tf, mut vis, mat_h) in &mut nb_and_locked.p1() {
        if let Some((pos, size, alpha, hovered, _key)) = card_geom(frame.0) {
            *vis = Visibility::Visible;
            tf.translation = pos + cam_f * 0.003;
            tf.rotation = cam_rot;
            tf.scale = Vec3::new(size.x + nb_border_pad, size.y + nb_border_pad, 1.0);
            if let Some(mat) = materials.get_mut(&mat_h.0) {
                let c = if hovered {
                    nb_border_hover
                } else {
                    nb_border_idle
                };
                mat.base_color = ui_color(c.with_alpha(c.0[3] * alpha));
            }
        } else {
            *vis = Visibility::Hidden;
        }
    }

    // 7. Locked-direction thin cylinders (ONLY DisplayCoord::Available, §6.2).
    let accent = theme.search.domain.accent;
    for (lv, mut tf, mut vis, mat_h) in &mut nb_and_locked.p2() {
        let shown = panel.target.directions.get(lv.0).and_then(|d| {
            if lv.0 == panel.target.live_index || !d.aimed {
                return None;
            }
            match d.display_coord {
                DisplayCoord::Available(xyz) => {
                    let n = v_norm(xyz);
                    Some((Vec3::new(n[0] as f32, n[1] as f32, n[2] as f32), d.weight))
                }
                _ => None,
            }
        });
        if let Some((dir, weight)) = shown {
            *vis = Visibility::Visible;
            tf.translation = Vec3::ZERO;
            tf.rotation = Quat::from_rotation_arc(Vec3::Y, dir);
            tf.scale = Vec3::ONE;
            if let Some(mat) = materials.get_mut(&mat_h.0) {
                let a = (0.35 + 0.45 * weight).clamp(0.25, 0.90) as f32;
                mat.base_color = ui_color(accent.with_alpha(a));
            }
        } else {
            *vis = Visibility::Hidden;
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn sync_live_vector(
    panel: Res<Panel>,
    pause: Res<PauseMenuState>,
    theme: Res<HudTheme>,
    overlay_layout: Res<TargetViewportOverlayLayout>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut live_q: ParamSet<(
        Query<
            (
                &mut Transform,
                &mut Visibility,
                &MeshMaterial3d<StandardMaterial>,
            ),
            With<TargetLiveShaft>,
        >,
        Query<
            (
                &mut Transform,
                &mut Visibility,
                &MeshMaterial3d<StandardMaterial>,
            ),
            With<TargetLiveCasing>,
        >,
        Query<
            (
                &mut Transform,
                &mut Visibility,
                &MeshMaterial3d<StandardMaterial>,
            ),
            With<TargetLiveCone>,
        >,
        Query<
            (
                &mut Transform,
                &mut Visibility,
                &MeshMaterial3d<StandardMaterial>,
            ),
            With<TargetLiveHandle>,
        >,
        Query<
            (
                &mut Transform,
                &mut Visibility,
                &MeshMaterial3d<StandardMaterial>,
            ),
            With<TargetLiveHandleRing>,
        >,
        Query<
            (
                &mut Transform,
                &mut Visibility,
                &MeshMaterial3d<StandardMaterial>,
            ),
            With<TargetLiveHalo>,
        >,
    )>,
) {
    let active = pause.discovering()
        && panel.is_target_viewport_live()
        && overlay_layout.viewport_size.x >= 16.0
        && overlay_layout.viewport_size.y >= 16.0;
    if !active {
        return;
    }

    let w = overlay_layout.viewport_size.x as f64;
    let h = overlay_layout.viewport_size.y as f64;
    let snap = CameraSnapshot::build(panel.target.cam, w, h);
    let cam_pos = Vec3::new(snap.pos[0] as f32, snap.pos[1] as f32, snap.pos[2] as f32);
    let cam_rot = Transform::from_translation(cam_pos)
        .looking_at(Vec3::ZERO, Vec3::Y)
        .rotation;
    let cam_v = Vec3::new(snap.v[0] as f32, snap.v[1] as f32, snap.v[2] as f32);
    let cam_f = -cam_v;

    // 8. Live vector (shaft + casing + cone + ico-sphere handle + inner ring + halo).
    let live_dir = panel.target.live_row().filter(|r| r.aimed).map(|r| {
        let n = v_norm(r.display_xyz);
        Vec3::new(n[0] as f32, n[1] as f32, n[2] as f32)
    });
    let vector_col = ui_color(theme.search.domain.accent);
    let handle_col = ui_color(theme.search.highlight);
    let casing_col = ui_color(theme.ink.inverse);
    let halo_col = ui_color(theme.search.domain.glow);

    if let Some(dir) = live_dir {
        let rot = Quat::from_rotation_arc(Vec3::Y, dir);
        let is_aiming = matches!(panel.target.drag, Some(ViewportDrag::Aim(_)));
        let is_hovering_tip = panel.target.drag.is_none()
            && panel
                .target
                .pointer_vp_px
                .is_some_and(|p| overlay_layout.hits_handle(&snap, p));
        let active_tip = is_aiming || is_hovering_tip;

        for (mut tf, mut vis, mat_h) in &mut live_q.p0() {
            *vis = Visibility::Visible;
            tf.translation = dir * 0.435;
            tf.rotation = rot;
            if let Some(mat) = materials.get_mut(&mat_h.0) {
                mat.base_color = vector_col;
            }
        }
        for (mut tf, mut vis, mat_h) in &mut live_q.p1() {
            *vis = Visibility::Visible;
            tf.translation = dir * 0.435;
            tf.rotation = rot;
            if let Some(mat) = materials.get_mut(&mat_h.0) {
                mat.base_color = casing_col;
            }
        }
        for (mut tf, mut vis, mat_h) in &mut live_q.p2() {
            *vis = Visibility::Visible;
            tf.translation = dir * 0.90;
            tf.rotation = rot;
            tf.scale = if active_tip {
                Vec3::splat(1.08)
            } else {
                Vec3::ONE
            };
            if let Some(mat) = materials.get_mut(&mat_h.0) {
                mat.base_color = handle_col;
            }
        }
        for (mut tf, mut vis, mat_h) in &mut live_q.p3() {
            *vis = Visibility::Visible;
            tf.translation = dir * 0.90;
            tf.rotation = rot;
            // Uniform scale strictly inflates every face of the star-shaped split arrowhead
            // outward around local origin (0, 0, 0) so front-culled back faces never clip the tip.
            let k = if active_tip { 1.08 } else { 1.0 };
            tf.scale = Vec3::splat(1.16 * k);
            if let Some(mat) = materials.get_mut(&mat_h.0) {
                mat.base_color = casing_col;
            }
        }
        for (mut tf, mut vis, mat_h) in &mut live_q.p4() {
            *vis = if active_tip {
                Visibility::Visible
            } else {
                Visibility::Hidden
            };
            tf.translation = dir * 0.96 + cam_v * 0.02;
            tf.rotation = cam_rot * Quat::from_rotation_x(FRAC_PI_2);
            if let Some(mat) = materials.get_mut(&mat_h.0) {
                mat.base_color = ui_color(theme.search.highlight.with_alpha(if is_aiming {
                    0.92
                } else {
                    0.65
                }));
            }
        }
        for (mut tf, mut vis, mat_h) in &mut live_q.p5() {
            *vis = Visibility::Visible;
            tf.translation = dir * 0.94 + cam_f * 0.04;
            tf.rotation = cam_rot;
            tf.scale = Vec3::splat(if active_tip { 0.42 } else { 0.28 });
            if let Some(mat) = materials.get_mut(&mat_h.0) {
                mat.base_color = halo_col;
            }
        }
    } else {
        for (_, mut vis, _) in &mut live_q.p0() {
            *vis = Visibility::Hidden;
        }
        for (_, mut vis, _) in &mut live_q.p1() {
            *vis = Visibility::Hidden;
        }
        for (_, mut vis, _) in &mut live_q.p2() {
            *vis = Visibility::Hidden;
        }
        for (_, mut vis, _) in &mut live_q.p3() {
            *vis = Visibility::Hidden;
        }
        for (_, mut vis, _) in &mut live_q.p4() {
            *vis = Visibility::Hidden;
        }
        for (_, mut vis, _) in &mut live_q.p5() {
            *vis = Visibility::Hidden;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_api::{TargetAxes, TargetSessionInfo};
    use spatial_viewer_ui::discovery_panel::DiscoveryWorkspace;

    fn test_app() -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<Assets<Image>>()
            .init_resource::<HudTheme>()
            .init_resource::<PauseMenuState>()
            .init_resource::<Panel>()
            .init_resource::<TargetViewportTexture>()
            .init_resource::<TargetViewportOverlayLayout>()
            .add_plugins(TargetViewportPlugin);
        app
    }

    #[test]
    fn target_viewport_camera_inactive_when_hidden_layer_4_opaque_no_tonemapping() {
        let mut app = test_app();
        app.update();

        let world = app.world_mut();
        // Every scene entity must carry RenderLayers::layer(4).
        let mut scene_q = world.query_filtered::<&RenderLayers, With<TargetViewportSceneEntity>>();
        let count = scene_q.iter(world).count();
        assert!(
            count > 100,
            "expected pooled viewport entities, got {count}"
        );
        for layers in scene_q.iter(world) {
            assert_eq!(
                *layers,
                RenderLayers::layer(TARGET_RENDER_LAYER),
                "every viewport entity must be isolated on layer 4"
            );
        }

        // Camera properties: inactive when hidden, order -3, Tonemapping::None, Msaa::Sample4, opaque clear.
        let mut cam_q = world.query_filtered::<
            (&Camera, &Tonemapping, &Msaa, &RenderLayers),
            With<TargetViewportCamera>,
        >();
        let (cam, tonemap, msaa, layers) = cam_q.single(world).expect("camera spawned");
        assert!(
            !cam.is_active,
            "camera must be inactive while modal is closed"
        );
        assert_eq!(cam.order, -3);
        assert_eq!(*tonemap, Tonemapping::None);
        assert_eq!(*msaa, Msaa::Sample4);
        assert_eq!(*layers, RenderLayers::layer(TARGET_RENDER_LAYER));
        let theme = world.resource::<HudTheme>();
        assert!(
            matches!(
                cam.clear_color,
                ClearColorConfig::Custom(c) if c == ui_color(theme.void.background.bottom)
            ),
            "camera must use opaque void.background.bottom clear color"
        );

        // Open Discover on Target with seeded session and non-zero viewport -> camera activates!
        world.resource_mut::<PauseMenuState>().open_discovery();
        {
            let mut panel = world.resource_mut::<Panel>();
            panel.offer.semantic_target = true;
            panel.workspace = DiscoveryWorkspace::Target;
            panel.target.seed_key = Some("seed.png".into());
            panel.target.apply_session_info(
                TargetSessionInfo {
                    target_id: "t1".into(),
                    frame_revision: 1,
                    target_revision: 1,
                    space_label: "Image space".into(),
                    axes: TargetAxes::default(),
                    mean_neighbor_angle: 0.4,
                    ..TargetSessionInfo::default()
                },
                false,
            );
        }
        world
            .resource_mut::<TargetViewportOverlayLayout>()
            .viewport_size = Vec2::new(640.0, 520.0);

        app.update();
        let mut cam_q = app
            .world_mut()
            .query_filtered::<&Camera, With<TargetViewportCamera>>();
        assert!(
            cam_q.single(app.world()).unwrap().is_active,
            "camera must activate when Target workspace is visible and seeded"
        );

        // Switch to Pools -> camera turns back off!
        app.world_mut().resource_mut::<Panel>().workspace = DiscoveryWorkspace::Pools;
        app.update();
        let mut cam_q = app
            .world_mut()
            .query_filtered::<&Camera, With<TargetViewportCamera>>();
        assert!(
            !cam_q.single(app.world()).unwrap().is_active,
            "camera must deactivate when switching away from Target workspace"
        );
    }

    #[test]
    fn physical_render_target_tracks_1x_and_2x_scale_factor() {
        assert_eq!(
            target_physical_size(Vec2::new(640.5, 480.0), 1.0),
            UVec2::new(641, 480)
        );
        assert_eq!(
            target_physical_size(Vec2::new(640.5, 480.0), 2.0),
            UVec2::new(1281, 960)
        );
    }

    #[test]
    fn orbit_leaves_direction_unchanged_and_yaw_unbounded() {
        let mut panel = Panel::default();
        panel.target.apply_session_info(
            TargetSessionInfo {
                target_id: "t1".into(),
                frame_revision: 1,
                target_revision: 1,
                space_label: "Image space".into(),
                axes: TargetAxes::default(),
                mean_neighbor_angle: 0.4,
                ..TargetSessionInfo::default()
            },
            false,
        );
        let dir_before = [0.6, 0.8, 0.0];
        panel.target.set_live_direction(dir_before);
        // Simulate orbiting past +-2*PI in yaw.
        panel.target.cam.yaw += 12.0;
        panel.target.cam.yaw -= 25.0;
        assert!(panel.target.cam.yaw.abs() > std::f64::consts::TAU);
        assert_eq!(panel.target.live_row().unwrap().display_xyz, dir_before);
    }

    #[test]
    fn changing_seed_key_immediately_clears_stale_seed_texture() {
        let mut app = test_app();
        app.update();
        let fake_tex = app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .add(Image::default());
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel.offer.semantic_target = true;
            panel.workspace = DiscoveryWorkspace::Target;
            panel.target.seed_key = Some("seed-a.png".into());
            panel.target.seed_texture_loaded = true;
        }
        app.world_mut()
            .resource_mut::<TargetViewportTexture>()
            .seed_texture = Some(fake_tex.clone());
        app.update();
        // Switch seed to seed-b.png (not loaded in billboards): stale seed_texture must clear immediately!
        app.world_mut().resource_mut::<Panel>().target.seed_key = Some("seed-b.png".into());
        app.update();
        let vt = app.world().resource::<TargetViewportTexture>();
        assert!(
            vt.seed_texture.is_none(),
            "stale seed texture leaked across seeds"
        );
        assert!(!app.world().resource::<Panel>().target.seed_texture_loaded);
    }

    #[test]
    fn live_vector_uses_domain_accent_shaft_highlight_split_tip_and_dark_casing() {
        let mut app = test_app();
        app.update();
        let w = app.world_mut();
        let theme = w.resource::<HudTheme>().clone();
        let shaft_mat = w
            .query_filtered::<&MeshMaterial3d<StandardMaterial>, With<TargetLiveShaft>>()
            .single(w)
            .unwrap()
            .0
            .clone();
        let shaft_casing_mat = w
            .query_filtered::<&MeshMaterial3d<StandardMaterial>, With<TargetLiveCasing>>()
            .single(w)
            .unwrap()
            .0
            .clone();
        let tip_mat = w
            .query_filtered::<&MeshMaterial3d<StandardMaterial>, With<TargetLiveCone>>()
            .single(w)
            .unwrap()
            .0
            .clone();
        let tip_casing_mat = w
            .query_filtered::<&MeshMaterial3d<StandardMaterial>, With<TargetLiveHandle>>()
            .single(w)
            .unwrap()
            .0
            .clone();
        let mats = w.resource::<Assets<StandardMaterial>>();
        assert_eq!(
            mats.get(&shaft_mat).unwrap().base_color,
            ui_color(theme.search.domain.accent)
        );
        let tip = mats.get(&tip_mat).unwrap();
        assert_eq!(tip.base_color, ui_color(theme.search.highlight));
        assert_eq!(
            tip.cull_mode,
            Some(Face::Back),
            "split arrowhead must draw outward faces only"
        );
        for (label, mat_h) in [
            ("shaft casing", &shaft_casing_mat),
            ("tip casing", &tip_casing_mat),
        ] {
            let casing = mats.get(mat_h).unwrap();
            assert_eq!(casing.base_color, ui_color(theme.ink.inverse));
            assert_eq!(
                casing.cull_mode,
                Some(Face::Front),
                "{label} must use inverted-hull front-face culling so it never covers the arrow"
            );
        }
    }

    #[test]
    fn stylized_split_arrow_and_locked_arrow_have_outward_winding() {
        // 1. Live split arrowhead: closed star-shaped manifold around local origin (0, 0, 0)
        //    with strictly positive p . n on every triangle so uniform inverted-hull scaling
        //    strictly encloses the inner head from every viewing angle.
        let head = stylized_split_arrow_head_mesh(0.23, -0.12, 0.02, -0.02, 0.112, 0.026, true);
        let pos = head
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .and_then(|a| a.as_float3())
            .expect("positions");
        let Indices::U32(idx) = head.indices().expect("indices") else {
            panic!("expected u32 indices");
        };
        let mut signed_vol6 = 0.0_f32;
        for tri in idx.as_chunks::<3>().0 {
            let p0 = Vec3::from_array(pos[tri[0] as usize]);
            let p1 = Vec3::from_array(pos[tri[1] as usize]);
            let p2 = Vec3::from_array(pos[tri[2] as usize]);
            let n = (p1 - p0).cross(p2 - p0);
            assert!(
                p0.dot(n) > 0.0,
                "split arrowhead triangle must wind outward and stay strictly star-shaped about origin"
            );
            signed_vol6 += p0.dot(p1.cross(p2));
        }
        assert!(
            signed_vol6 > 0.0,
            "split arrowhead must have positive signed volume, got {signed_vol6}"
        );

        // 2. Locked arrow mesh: cylinder shaft triangles must also wind outward matching their
        //    stored outward radial normals (since locked arrows use Face::Back culling).
        let locked = locked_arrow_mesh();
        let lpos = locked
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .and_then(|a| a.as_float3())
            .expect("locked positions");
        let lnorm = locked
            .attribute(Mesh::ATTRIBUTE_NORMAL)
            .and_then(|a| a.as_float3())
            .expect("locked normals");
        let Indices::U32(lidx) = locked.indices().expect("locked indices") else {
            panic!("expected u32 indices");
        };
        for tri in lidx.as_chunks::<3>().0 {
            let p0 = Vec3::from_array(lpos[tri[0] as usize]);
            let p1 = Vec3::from_array(lpos[tri[1] as usize]);
            let p2 = Vec3::from_array(lpos[tri[2] as usize]);
            let geo_n = (p1 - p0).cross(p2 - p0);
            let stored_n = Vec3::from_array(lnorm[tri[0] as usize]);
            assert!(
                geo_n.dot(stored_n) > 0.0,
                "locked arrow triangle winding disagrees with stored outward normal"
            );
        }
    }

    #[test]
    fn graticule_rings_are_colored_by_normal_axis() {
        let mut app = test_app();
        app.update();
        let w = app.world_mut();
        let theme = w.resource::<HudTheme>().clone();
        let mut rings: Vec<(usize, Handle<StandardMaterial>)> = w
            .query::<(&TargetGraticuleRing, &MeshMaterial3d<StandardMaterial>)>()
            .iter(w)
            .map(|(r, m)| (r.0, m.0.clone()))
            .collect();
        rings.sort_by_key(|(axis, _)| *axis);
        assert_eq!(rings.len(), 3);
        let mats = w.resource::<Assets<StandardMaterial>>();
        for (axis, mat_h) in rings {
            assert_eq!(
                mats.get(&mat_h).unwrap().base_color,
                axis_ring_color(&theme, axis),
                "ring for axis {axis} did not match axis color"
            );
        }
    }

    #[test]
    fn stylized_split_arrow_head_is_pointed_with_swept_barbs() {
        let mesh = stylized_split_arrow_head_mesh(0.23, -0.12, 0.02, -0.02, 0.112, 0.026, true);
        let positions = mesh
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .and_then(|a| a.as_float3())
            .expect("positions");
        let max_y = positions
            .iter()
            .map(|p| p[1])
            .fold(f32::NEG_INFINITY, f32::max);
        let min_y = positions.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        assert!((max_y - 0.23).abs() < 1e-5, "apex should sit at +0.23");
        assert!(
            (min_y - (-0.12)).abs() < 1e-5,
            "barbs should sweep back to -0.12"
        );
        assert!(mesh.attribute(Mesh::ATTRIBUTE_COLOR).is_some());
        assert_eq!(positions.len(), 4 * 4 * 3);
    }

    #[test]
    fn show_neighbors_defaults_to_true() {
        let panel = Panel::default();
        assert!(
            panel.target.show_neighbors,
            "Target view should display catalog neighbors by default"
        );
    }

    #[test]
    fn neighbor_card_dims_only_when_overlapping_seed_from_in_front() {
        let seed_box = Box2::from_center(300.0, 250.0, 120.0, 80.0);
        let overlapping = Box2::from_center(320.0, 260.0, 60.0, 50.0);
        let side = Box2::from_center(500.0, 250.0, 60.0, 50.0);
        // Front + overlapping -> 50% alpha
        assert!((neighbor_card_alpha(false, true, overlapping, seed_box) - 0.50).abs() < 1e-6);
        // Front + NOT overlapping -> 100% alpha!
        assert!((neighbor_card_alpha(false, true, side, seed_box) - 1.0).abs() < 1e-6);
        // Behind seed + overlapping -> 100% alpha!
        assert!((neighbor_card_alpha(false, false, overlapping, seed_box) - 1.0).abs() < 1e-6);
        // Outlier + front + overlapping -> 0.55 * 0.50
        assert!((neighbor_card_alpha(true, true, overlapping, seed_box) - 0.275).abs() < 1e-6);
    }

    #[test]
    fn radial_halo_image_has_transparent_corners_and_lit_center() {
        let img = build_radial_halo_image();
        let data = img.data.as_ref().expect("rgba pixel data");
        assert_eq!(data.len(), 64 * 64 * 4);
        // Corner (0, 0) must be fully transparent so no square quad outline renders.
        assert_eq!(data[3], 0);
        // Center (32, 32) must be brightly lit.
        let center_a = data[(32 * 64 + 32) * 4 + 3];
        assert!(
            center_a > 230,
            "expected bright center alpha, got {center_a}"
        );
    }

    #[test]
    fn target_physical_size_tracks_virtual_scale_and_caps_longest_side() {
        assert_eq!(
            target_physical_size(Vec2::new(640.0, 480.0), 2.0),
            UVec2::new(1280, 960)
        );
        let capped = target_physical_size(Vec2::new(800.0, 400.0), 12.0);
        assert_eq!(capped, UVec2::new(2048, 1024));
        let capped_tall = target_physical_size(Vec2::new(300.0, 600.0), 10.0);
        assert_eq!(capped_tall, UVec2::new(1024, 2048));
    }

    #[test]
    fn capped_target_viewport_reuses_render_target_image_across_scale_tiers() {
        let mut app = test_app();
        app.world_mut()
            .insert_resource(spatial_viewer_ui::DiscoverInWorld {
                enabled: true,
                size: UVec2::new(1600, 900),
                base_scale_factor: 2.0,
                scale_factor: 8.0,
                ..default()
            });
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        {
            let mut panel = app.world_mut().resource_mut::<Panel>();
            panel.offer.semantic_target = true;
            panel.workspace = DiscoveryWorkspace::Target;
            panel.target.apply_session_info(
                TargetSessionInfo {
                    target_id: "t1".into(),
                    frame_revision: 1,
                    target_revision: 1,
                    space_label: "Image space".into(),
                    axes: TargetAxes::default(),
                    mean_neighbor_angle: 0.4,
                    ..TargetSessionInfo::default()
                },
                false,
            );
            panel.target.seed_key = Some("seed-a.png".into());
        }
        app.world_mut()
            .resource_mut::<TargetViewportOverlayLayout>()
            .viewport_size = Vec2::new(600.0, 400.0);
        app.update();

        let handle_at_8x = app
            .world()
            .resource::<TargetViewportTexture>()
            .handle
            .clone()
            .expect("render target handle at 8x");
        assert_eq!(
            app.world()
                .resource::<TargetViewportRenderState>()
                .physical_size,
            UVec2::new(2048, 1365)
        );

        app.world_mut()
            .resource_mut::<spatial_viewer_ui::DiscoverInWorld>()
            .scale_factor = 12.0;
        app.update();

        let handle_at_12x = app
            .world()
            .resource::<TargetViewportTexture>()
            .handle
            .clone()
            .expect("render target handle at 12x");
        assert_eq!(
            handle_at_8x.id(),
            handle_at_12x.id(),
            "capped target viewport must reuse the same GPU image when only virtual scale changes"
        );
        assert_eq!(
            app.world()
                .resource::<TargetViewportRenderState>()
                .scale_factor,
            12.0
        );
    }
}
