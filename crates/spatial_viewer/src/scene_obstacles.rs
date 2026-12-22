//! What stands in the scene where a panel or card is about to open, so it can
//! open clear of it.

use std::collections::HashMap;

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use spatial_viewer_ui::{
    BillboardFacingAxis, BillboardFacingSettings, ControlPanelState, FolderControls,
};

use crate::discover_world::DiscoverBillboard;
use crate::fit_view::billboard_view_corners;
use crate::image_loading::{
    billboard_rotation, content_half_extents, BillboardPoint, MediaBillboard,
};
use crate::image_morph::ImageMorph;
use crate::manual_spacing::Placeable;
use crate::point_cloud::ViewBounds;
use crate::ExplorerScene;

/// Sine of the turn (30 degrees) a picture may make after something opened in
/// front of it without swinging through it. Pictures turn with the camera and
/// the Discover panel does not. Past this the panel itself leaves the view.
const TURN_ALLOWANCE: f32 = 0.5;

/// Something in the scene, as a quad facing the way it is drawn.
pub(crate) struct Obstacle {
    pub(crate) quad: [Vec3; 4],
    /// Whether it turns with the camera, as pictures do.
    pub(crate) turns: bool,
}

impl Obstacle {
    /// Its quad for something that is to stand in front of it and does not
    /// turn with it.
    pub(crate) fn with_room_to_turn(&self, camera: &Transform, near: f32) -> [Vec3; 4] {
        if self.turns {
            let radius = self.quad[0].distance(self.quad[2]) * 0.5;
            allow_for_turning(self.quad, radius, camera, near)
        } else {
            self.quad
        }
    }
}

/// Every catalog picture, closed folder and live window.
#[derive(SystemParam)]
pub(crate) struct SceneObstacles<'w, 's> {
    scene: Option<Res<'w, ExplorerScene>>,
    simulation: Option<Res<'w, crate::scenery::Simulation>>,
    morph: Option<Res<'w, ImageMorph>>,
    facing: Option<Res<'w, BillboardFacingSettings>>,
    controls: Option<Res<'w, ControlPanelState>>,
    folder_controls: Option<Res<'w, FolderControls>>,
    view_bounds: Option<Res<'w, ViewBounds>>,
    placeables: Query<
        'w,
        's,
        (
            &'static Placeable,
            &'static GlobalTransform,
            &'static InheritedVisibility,
        ),
        Without<DiscoverBillboard>,
    >,
    loaded: Query<'w, 's, &'static MediaBillboard, Without<DiscoverBillboard>>,
}

impl SceneObstacles<'_, '_> {
    pub(crate) fn collect(&self, camera: &Transform) -> Vec<Obstacle> {
        let still = |quad| Obstacle { quad, turns: false };
        let windows = self
            .placeables
            .iter()
            .filter(|(_, _, visibility)| visibility.get())
            .map(|(placeable, pose, _)| still(placeable.world_corners(pose)));
        let Some(scene) = self.scene.as_deref() else {
            return windows.collect();
        };
        let cube = scene.billboard_world_size;
        let axis = self
            .facing
            .as_deref()
            .map_or(BillboardFacingAxis::All, |facing| facing.axis);
        // Nothing is cut from the picture a morph makes.
        let morphing = self.morph.as_deref().is_some_and(ImageMorph::is_displacing);
        let sliced = self
            .controls
            .as_deref()
            .filter(|_| !morphing)
            .map_or(0.0, |controls| controls.slice_depth_cells() * cube);
        let shown = |center: Vec3, scale: f32| {
            center.distance_squared(camera.translation) >= sliced * sliced
                && self.view_bounds.as_deref().is_none_or(|bounds| {
                    bounds.drawn_elsewhere.is_some()
                        || !bounds.is_beyond(camera.translation, center, scale)
                })
        };
        // What is loaded or morphing is drawn by the size its picture turned
        // out to have, which the catalog may not know.
        let loaded: HashMap<usize, Vec2> = self
            .loaded
            .iter()
            .map(|picture| (picture.image_id, picture.content_half_extents(cube)))
            .collect();
        let half_extent = |point: &BillboardPoint| {
            let morphed = || self.morph.as_deref()?.half_extent_of(point.image_id);
            loaded
                .get(&point.image_id)
                .map(|half| *half * point.scale)
                .or_else(morphed)
                .unwrap_or_else(|| content_half_extents(point.source_size, cube) * point.scale)
        };
        let pictures = scene.image_points.iter().filter_map(|point| {
            let center = self
                .simulation
                .as_deref()
                .and_then(|simulation| simulation.position(point.image_id))
                .unwrap_or_else(|| match self.morph.as_deref() {
                    Some(morph) => morph.place_of(point),
                    None => point.position,
                });
            shown(center, point.scale).then(|| {
                let rotation = billboard_rotation(
                    (camera.translation - center).normalize_or(*camera.back()),
                    *camera.back(),
                    *camera.up(),
                    axis,
                );
                Obstacle {
                    quad: billboard_view_corners(center, rotation, half_extent(point)),
                    turns: true,
                }
            })
        });
        let folders_drawn = self
            .folder_controls
            .as_deref()
            .is_none_or(|controls| controls.display.backgrounds);
        // An open folder's walls are drawn behind everything else.
        let folders = scene
            .folders
            .folders
            .iter()
            .filter(|folder| folders_drawn && folder.visible && !folder.open)
            .flat_map(|folder| {
                let center = self
                    .simulation
                    .as_deref()
                    .and_then(|simulation| simulation.folder_position(scene, &folder.key))
                    .unwrap_or(folder.center);
                box_faces(center, folder.size * 0.5).map(still)
            });
        windows.chain(pictures).chain(folders).collect()
    }
}

/// `quad` drawn toward the camera by as far as one with corners `radius` from
/// its center swings when the view turns. Every corner stays on its own line
/// of sight, so the quad still covers the same part of the view, and none
/// comes so near that the near plane would hide the obstacle.
pub(crate) fn allow_for_turning(
    quad: [Vec3; 4],
    radius: f32,
    camera: &Transform,
    near: f32,
) -> [Vec3; 4] {
    let eye = camera.translation;
    let nearest = quad
        .iter()
        .map(|corner| (*corner - eye).dot(*camera.forward()))
        .fold(f32::INFINITY, f32::min);
    let swing = (radius * TURN_ALLOWANCE).min(nearest - near * 2.0);
    if swing <= 0.0 {
        return quad;
    }
    let kept = 1.0 - swing / nearest;
    quad.map(|corner| eye + (corner - eye) * kept)
}

/// The six sides of a box, as quads.
pub(crate) fn box_faces(center: Vec3, half: Vec3) -> [[Vec3; 4]; 6] {
    [
        (Vec3::X, Vec3::Y, Vec3::Z),
        (Vec3::Y, Vec3::Z, Vec3::X),
        (Vec3::Z, Vec3::X, Vec3::Y),
    ]
    .into_iter()
    .flat_map(|(normal, across, up)| {
        [-1.0, 1.0].map(|side| {
            [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
                .map(|(x, y)| center + (normal * side + across * x + up * y) * half)
        })
    })
    .collect::<Vec<_>>()
    .try_into()
    .expect("three axes with two faces each")
}
