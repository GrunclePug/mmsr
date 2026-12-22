//! Manual spacing: click-to-select billboards and drag the selection toward
//! the mouse to re-space items by hand.
//!
//! Selection: a click on an unselected item selects only it, Shift+click
//! adds it instead, and a click on a selected item (with or without Shift)
//! deselects it. A click on empty world clears the selection (Shift+click
//! there keeps it). Pressing a selected item keeps the whole selection so it
//! can be dragged as a group, and a press held past `CLICK_HOLD_SECONDS`
//! without moving counts as a hold, not a click, so it deselects nothing.
//!
//! Selection is data-oriented to stay proportional to what the user can
//! actually interact with, not the catalog size: selected items live in one
//! id set inside [`SelectionState`], hit-testing only walks the loaded
//! billboard entities (bounded by the texture cache limit), and drag edits
//! write straight into the existing flat position stores — the loaded record
//! in [`ImageLoadingState`], the chunked [`PointCloud`] arrays, and
//! `ExplorerScene::image_points` via the [`ImagePointIndex`] id map — so a
//! catalog of tens of thousands of points never pays per-point cost for a
//! drag of a few items.
//!
//! Dragging is anchored to the cursor's projection into the world: each
//! frame the selection rotates around the player by the delta between the
//! total arcs from the drag-start cursor ray to the previous and current
//! rays (see [`cursor_drag_rotation`]), so the grabbed item stays glued
//! under the cursor 1:1 regardless of FOV, window size, render-target
//! scale, or perspective nonlinearity, and the accumulated rotation is
//! path-independent — no twist builds up along curved cursor paths. The
//! rotation is rigid — depth stays normalized and relative spacing is
//! preserved, so a group never collapses into a stack. Flying while
//! dragging carries the selection with the player, and the scroll wheel
//! pushes the selection away (up) or pulls it closer (down).
//!
//! A world-space translate gizmo — three world-axis arrows at the selection
//! centroid, distance-scaled to constant screen size — offers precise
//! single-axis moves, Blender-style: dragging an arrow tracks the point on
//! that axis closest to the cursor ray, leaving the other two coordinates
//! untouched. With "Snap drag to grid" enabled the gizmo steps live on the
//! layout grid — one cube per step — so separately placed items sit flush,
//! exactly as far apart as the layout's own neighbours; a free drag snaps to
//! the same grid on release.
//!
//! A press on a folder toggles it instead of selecting anything (see
//! [`crate::folders`]), and Shift+click selects or deselects the folder
//! instead. Selected folders move with the selection, everything inside
//! them included; pressing one grabs the selection, and clicking it still
//! opens or closes it. A dropped item or folder belongs to the folder whose
//! cube it was dropped in, or to none, and is remembered that way: out of
//! every folder it stays where it was put while folders open and close
//! around it, and in one it moves with that folder.
//!
//! Beside pictures and folders, any entity carrying [`Placeable`] is an item
//! the same tools take whole (a live window by its bar): pressed, it
//! selects as a picture does, and the selection moves it by its transform,
//! keeping its orientation steady under cursor drags and turning roll-free
//! only when the camera itself turns while carrying it. Its owner hears when
//! it starts and stops moving ([`PlaceableMoved`]).

use std::collections::{HashMap, HashSet};

use std::f32::consts::FRAC_PI_2;

use bevy::camera::primitives::Aabb;
use bevy::camera::visibility::RenderLayers;
use bevy::camera::{ClearColorConfig, RenderTarget};
use bevy::ecs::system::SystemParam;
use bevy::input::mouse::{MouseMotion, MouseWheel};
use bevy::math::primitives::{Cone, Cuboid, Rectangle};
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use spatial_viewer_ui::{
    Action, BillboardControls, BillboardFacingAxis, BillboardFacingSettings, ControlInput,
    ControlPanelState, NavigationTargets, PauseMenuState, RenderResolutionSettings, SelectionBox,
    UiInputCapture,
};

use crate::axis_gizmo::cursor_over_axis_gizmo;
use crate::base_atlas::{combine_billboard_hit, BaseAtlasChunkEntity, BaseBillboardAtlas};
use crate::catalog_load::CatalogLoadTask;
use crate::folder_labels::{FolderHandleKind, FolderHandles};
use crate::folders::{
    settle_drops, DropTargets, FolderKey, FolderScene, FolderShell, FolderViewState,
    ManualPlacement,
};
use crate::image_loading::{
    billboard_rotation, BillboardPoint, BillboardWorldSize, ImageLoadingState, MediaBillboard,
};
use crate::image_morph::ImageMorph;
use crate::point_cloud::{PointCloud, ViewBounds};
use crate::tier_classifier::BillboardTierStore;
use crate::video_controls::{ray_plane_hit, ray_rect_hit};
use crate::video_strip::{nearest_strip_hit, VideoStripHitQuery};
use crate::{
    cursor_to_render_target_position, fly_camera_rotation, yaw_pitch_from_rotation, ExplorerScene,
    FlyCamera, SceneRenderTarget, MAX_CAMERA_PITCH,
};

/// Raw mouse motion (device pixels) a held left button must accumulate over
/// an item before the press counts as a drag; below this it is a plain click
/// that only changes the selection. Matches the right-drag look threshold.
const SELECTION_DRAG_MOTION_THRESHOLD: f32 = 4.0;
/// A motionless press held at least this long is a hold rather than a
/// click, so releasing it leaves the selection as the press made it.
const CLICK_HOLD_SECONDS: f32 = 0.35;
/// Distance multiplier per scroll-wheel notch while dragging: up pushes the
/// selection away from the player, down pulls it closer.
const DRAG_DISTANCE_SCROLL_FACTOR: f32 = 1.12;
/// Width of the accent rim a highlight quad leaves visible around the
/// selected picture, as a fraction of the billboard's edge (split between
/// opposite sides).
pub(crate) const HIGHLIGHT_RIM_FRACTION: f32 = 0.03;
/// How far behind the billboard plane (toward -Z in billboard-local space,
/// away from the camera) the highlight quad sits to avoid z-fighting.
pub(crate) const HIGHLIGHT_BEHIND_OFFSET_FACTOR: f32 = 0.02;
/// Matches the point cloud's `SELECTED` palette entry.
#[allow(clippy::disallowed_methods)]
pub(crate) const HIGHLIGHT_COLOR: Color = Color::srgba(1.0, 0.86, 0.24, 0.9);
/// Fraction of the camera distance the translate gizmo spans, keeping its
/// on-screen size constant while flying.
const TRANSLATE_GIZMO_SCREEN_FACTOR: f32 = 0.09;
/// Arrow shaft length in gizmo-local units (the root scales them to world
/// size).
const TRANSLATE_GIZMO_SHAFT_LENGTH: f32 = 0.78;
const TRANSLATE_GIZMO_SHAFT_THICKNESS: f32 = 0.035;
const TRANSLATE_GIZMO_HEAD_LENGTH: f32 = 0.22;
const TRANSLATE_GIZMO_HEAD_RADIUS: f32 = 0.07;
/// Grab distance around an arrow, in gizmo-local units.
const TRANSLATE_GIZMO_GRAB_RADIUS: f32 = 0.14;
/// Total arrow reach in gizmo-local units (shaft plus head).
const TRANSLATE_GIZMO_ARROW_LENGTH: f32 =
    TRANSLATE_GIZMO_SHAFT_LENGTH + TRANSLATE_GIZMO_HEAD_LENGTH;
/// Blender-style axis colors: X red, Y green, Z blue.
#[allow(clippy::disallowed_methods)]
const TRANSLATE_GIZMO_AXIS_COLORS: [Color; 3] = [
    Color::srgb(0.93, 0.29, 0.33),
    Color::srgb(0.38, 0.85, 0.42),
    Color::srgb(0.32, 0.56, 1.0),
];
const WORLD_AXES: [Vec3; 3] = [Vec3::X, Vec3::Y, Vec3::Z];
/// Render layer for the gizmo and its overlay camera (0 is the scene, 1 the
/// corner axis gizmo, 2 the presentation quad).
const TRANSLATE_GIZMO_RENDER_LAYER: usize = 3;
/// Width of the rim a placeable's highlight leaves visible around it, in
/// world units (the rim a picture's highlight has).
const PLACEABLE_HIGHLIGHT_RIM: f32 = crate::BILLBOARD_WORLD_SIZE * HIGHLIGHT_RIM_FRACTION;
/// How far behind a placeable's plane its highlight sits: behind what the
/// item draws just behind itself (a window's focus outline), in front of
/// what holds it (the screen's panel).
const PLACEABLE_HIGHLIGHT_DEPTH: f32 = 0.006;

/// A world item the selection tools take whole: a press on its grab area
/// selects it as one on a picture does, drags, the gizmo and the wheel move
/// it, and it is highlighted, boxed and framed like a picture. The selection
/// moves it by writing its `Transform`, so it must have no parent; what it
/// is made of hangs under it as children.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub(crate) struct Placeable {
    /// The area a press grabs it by, in its own plane (local XY, front +Z).
    pub(crate) grab: Rect,
    /// All of it, in the same plane: what is highlighted, boxed and fitted.
    pub(crate) bounds: Rect,
}

impl Placeable {
    /// The corners of its bounds, in the world.
    pub(crate) fn world_corners(&self, pose: &GlobalTransform) -> [Vec3; 4] {
        let Rect { min, max } = self.bounds;
        [
            Vec2::new(min.x, min.y),
            Vec2::new(max.x, min.y),
            Vec2::new(max.x, max.y),
            Vec2::new(min.x, max.y),
        ]
        .map(|corner| pose.transform_point(corner.extend(0.0)))
    }

    /// The center of its bounds, in the world.
    pub(crate) fn world_center(&self, pose: &GlobalTransform) -> Vec3 {
        pose.transform_point(self.bounds.center().extend(0.0))
    }
}

/// A placeable starting or stopping to move under the selection tools, for
/// whatever owns it to follow (a live window leaves its screen as it starts,
/// and docks if dropped on one).
#[derive(Message, Clone, Copy, Debug, PartialEq)]
pub(crate) enum PlaceableMoved {
    /// It began moving under a press: a drag or a gizmo arrow.
    Lifted(Entity),
    /// The press that moved it ended. `followed_pointer` when it was a free
    /// drag, which drops it where the pointer is.
    Settled {
        entity: Entity,
        followed_pointer: bool,
    },
}

/// Every placeable as the pointer sees it.
pub(crate) type PlaceablePoses<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Placeable,
        &'static GlobalTransform,
        &'static InheritedVisibility,
    ),
>;

/// A cursor ray landing on a placeable's grab area.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlaceableHit {
    pub(crate) entity: Entity,
    pub(crate) distance: f32,
    /// Grab point in the placeable's local XY plane (`z = 0`).
    pub(crate) local: Vec2,
}

/// The nearest shown placeable whose grab area is under the cursor ray.
pub(crate) fn nearest_placeable_hit(
    ray_origin: Vec3,
    ray_direction: Vec3,
    placeables: &PlaceablePoses,
) -> Option<PlaceableHit> {
    placeables
        .iter()
        .filter(|(_, _, _, visibility)| visibility.get())
        .filter_map(|(entity, placeable, pose, _)| {
            let local = ray_plane_hit(ray_origin, ray_direction, pose)?;
            placeable.grab.contains(local).then(|| PlaceableHit {
                entity,
                distance: pose.transform_point(local.extend(0.0)).distance(ray_origin),
                local,
            })
        })
        .min_by(|left, right| left.distance.total_cmp(&right.distance))
}
/// Minimum on-screen length (render-target pixels) an arrow must project to
/// before axis dragging responds; below this the axis points so directly
/// at or away from the viewer that no meaningful drag direction exists.
const TRANSLATE_GIZMO_MIN_SCREEN_LENGTH: f32 = 4.0;

/// One active left press: what it grabbed and the state of its drag.
struct PressState {
    kind: PressKind,
    /// Any selected item actually moved during this press, so the navigation
    /// targets need a rebuild on release.
    moved_any: bool,
    /// The placeables moving with this press, once they have been told they
    /// were lifted ([`PlaceableMoved::Lifted`]); told they settled on release.
    lifted_placeables: Vec<Entity>,
}

impl PressState {
    fn new(kind: PressKind) -> Self {
        Self {
            kind,
            moved_any: false,
            lifted_placeables: Vec::new(),
        }
    }
}

/// What a press on the selection grabbed.
enum Grabbed {
    /// A billboard: the selection changed on press (see
    /// [`SelectionState::press_billboard`]), and a click applies `release`.
    Billboard {
        image_id: usize,
        release: ClickRelease,
    },
    /// A selected folder, by its cube (a click opens or closes it, as on any
    /// folder) or by its tag (a click leaves it as it is).
    Folder { key: FolderKey, click_toggles: bool },
    /// A placeable, by its grab area: as a billboard.
    Placeable {
        entity: Entity,
        /// Grabbed point in the placeable's local XY plane (`z = 0`), kept
        /// under the cursor ray when orientation stays steady during a drag.
        grab_local: Vec2,
        release: ClickRelease,
    },
}

enum PressKind {
    /// A press over a billboard or a selected folder: a quick motionless
    /// release is a click on it, and a drag past the motion threshold
    /// free-moves the selection around the player, glued to the cursor ray.
    Item {
        grabbed: Grabbed,
        /// Real-time seconds when the press began, telling a click from a
        /// hold.
        pressed_at_seconds: f32,
        accumulated_motion: f32,
        dragging: bool,
        /// Cursor ray direction when the drag began. Each frame's rotation
        /// is the delta between total-from-anchor arcs, which telescopes to
        /// one twist-free arc — chaining raw frame-to-frame arcs instead
        /// would accumulate roll along curved cursor paths (spherical
        /// holonomy), visibly orbiting off-center items around the grabbed
        /// one.
        drag_anchor_direction: Vec3,
        /// World-space cursor ray direction last frame; the drag rotation is
        /// the arc delta from here to the current frame's ray, keeping the
        /// grabbed item glued under the cursor. Held unchanged while the
        /// cursor is outside the window, so the selection re-syncs the
        /// moment it returns.
        last_cursor_direction: Vec3,
        /// Where the player was last frame, so flight during the drag
        /// carries the selection by the same displacement.
        last_camera_position: Vec3,
        /// Camera rotation last frame, so carried placeables turn roll-free
        /// only when the player turns the camera rather than rotating under
        /// cursor drags.
        last_camera_rotation: Quat,
        /// Logical window cursor position where the held item was last placed
        /// by a non-look-drag frame (or initially pressed). Kept untouched
        /// while look-drag warps or moves the pointer so releasing look-drag
        /// restores the cursor onto the grabbed handle even when the first
        /// right-drag motion arrived in the same frame as right press.
        last_pointer_logical: Option<Vec2>,
        /// Whether right-drag camera look was active last frame (locking and
        /// warping the cursor to center), so cursor-ray dragging skips the
        /// warp jump and re-anchors cleanly on look-drag exit.
        was_look_dragging: bool,
    },
    /// A press on empty world: a click clears the selection (unless it
    /// extends it), and a drag selects what the box dragged out holds.
    Box {
        /// Where the press began, in logical window pixels.
        start: Vec2,
        /// Adds to the selection held when the press began, instead of
        /// replacing it.
        extend: bool,
        before_images: HashSet<usize>,
        before_folders: HashSet<FolderKey>,
        before_placeables: HashSet<Entity>,
        accumulated_motion: f32,
        dragging: bool,
    },
    /// A press on a translate-gizmo arrow: the selection translates rigidly
    /// along one world axis. Cursor motion is projected onto the axis's
    /// on-screen direction (Blender-style), so motion perpendicular to the
    /// axis line contributes nothing — the closest-point-on-axis approach
    /// swung wildly along depth-facing axes once the cursor left the axis's
    /// screen line. World-anchored — player flight does not carry it.
    GizmoAxis {
        axis_index: usize,
        /// Gizmo origin when the arrow was grabbed; the axis line stays
        /// anchored here for the whole drag.
        origin: Vec3,
        /// Cursor position (render-target pixels) last frame; only the
        /// frame-to-frame delta along the axis's screen direction moves the
        /// selection.
        last_cursor: Vec2,
        /// Accumulated unsnapped axis offset driven by the cursor; the grid
        /// target quantizes from this, so steps don't ratchet.
        raw_offset: f32,
        /// Offset already applied to the selection, so each frame only adds
        /// the difference toward the (possibly grid-snapped) target.
        applied_offset: f32,
    },
}

/// What a click (a quick, motionless release) on a billboard or placeable
/// does to the selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClickRelease {
    Keep,
    /// A click on a selected item removes it.
    Deselect,
}

/// Which items are selected and the state of the in-progress press/drag.
#[derive(Resource, Default)]
pub struct SelectionState {
    selected: HashSet<usize>,
    /// Folders selected to be moved.
    folders: HashSet<FolderKey>,
    /// [`Placeable`] entities selected.
    placeables: HashSet<Entity>,
    press: Option<PressState>,
}

impl SelectionState {
    pub fn is_selected(&self, image_id: usize) -> bool {
        self.selected.contains(&image_id)
    }

    pub(crate) fn is_folder_selected(&self, key: &FolderKey) -> bool {
        self.folders.contains(key)
    }

    pub(crate) fn is_placeable_selected(&self, entity: Entity) -> bool {
        self.placeables.contains(&entity)
    }

    pub(crate) fn is_dragging(&self) -> bool {
        self.press.is_some()
    }

    /// The selected image, when nothing else is selected.
    pub(crate) fn only_image(&self) -> Option<usize> {
        let mut selected = self.selected.iter().copied();
        (self.selected.len() == 1 && self.folders.is_empty() && self.placeables.is_empty())
            .then(|| selected.next())
            .flatten()
    }

    /// Whether a morph has what is selected. Where items stand during one is
    /// no part of the arrangement, so nothing moves them.
    fn is_held_by(&self, morph: &ImageMorph) -> bool {
        morph.is_displacing() && !(self.selected.is_empty() && self.folders.is_empty())
    }

    fn held_by_physics(&self, simulation: Option<&crate::scenery::Simulation>) -> bool {
        simulation.is_some_and(|sim| sim.is_displacing())
            && !(self.selected.is_empty() && self.folders.is_empty())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.selected.is_empty() && self.folders.is_empty() && self.placeables.is_empty()
    }

    /// Selects the folder and nothing else.
    pub(crate) fn select_only_folder(&mut self, key: FolderKey) {
        self.clear();
        self.folders.insert(key);
    }

    /// Selects these images and nothing else.
    pub(crate) fn select_only_images(&mut self, image_ids: impl IntoIterator<Item = usize>) {
        self.clear();
        self.selected = image_ids.into_iter().collect();
    }

    /// Selects these images, folders and placeables and nothing else.
    pub(crate) fn select_only(
        &mut self,
        image_ids: impl IntoIterator<Item = usize>,
        folders: impl IntoIterator<Item = FolderKey>,
        placeables: impl IntoIterator<Item = Entity>,
    ) {
        self.selected = image_ids.into_iter().collect();
        self.folders = folders.into_iter().collect();
        self.placeables = placeables.into_iter().collect();
    }

    pub(crate) fn selected_placeables(&self) -> impl Iterator<Item = Entity> + '_ {
        self.placeables.iter().copied()
    }

    pub(crate) fn deselect_placeables(&mut self, entities: impl IntoIterator<Item = Entity>) {
        for entity in entities {
            self.placeables.remove(&entity);
        }
    }

    /// Applies a press on a placeable, as [`Self::press_billboard`] does for
    /// a picture.
    fn press_placeable(&mut self, entity: Entity, extend: bool) -> ClickRelease {
        if self.placeables.contains(&entity) {
            return ClickRelease::Deselect;
        }
        if !extend {
            self.clear();
        }
        self.placeables.insert(entity);
        ClickRelease::Keep
    }

    /// Shift+click on a folder: adds it to the selection, or takes it out.
    fn toggle_folder(&mut self, key: FolderKey) {
        if !self.folders.remove(&key) {
            self.folders.insert(key);
        }
    }

    pub(crate) fn selected_folders(&self) -> impl Iterator<Item = &FolderKey> + '_ {
        self.folders.iter()
    }

    pub(crate) fn deselect_folder(&mut self, key: &FolderKey) {
        self.folders.remove(key);
    }

    /// Applies a press on a billboard and returns what a click then does. An
    /// unselected item becomes the only selected one, or joins the selection
    /// with Shift (`extend`). A selected item keeps the whole selection so it
    /// can be dragged as a group; removing it waits for the release, since
    /// only a click (not a drag or a hold) deselects it.
    fn press_billboard(&mut self, image_id: usize, extend: bool) -> ClickRelease {
        if self.selected.contains(&image_id) {
            return ClickRelease::Deselect;
        }
        if !extend {
            self.clear();
        }
        self.selected.insert(image_id);
        ClickRelease::Keep
    }

    /// Settles a click on what `grabbed` names: deselects it when the click
    /// does, opens or closes a folder whose cube was clicked.
    fn release_click(&mut self, grabbed: Grabbed, folder_view: &mut FolderViewState, now: f32) {
        match grabbed {
            Grabbed::Billboard {
                image_id,
                release: ClickRelease::Deselect,
            } => {
                self.selected.remove(&image_id);
            }
            Grabbed::Placeable {
                entity,
                release: ClickRelease::Deselect,
                ..
            } => {
                self.placeables.remove(&entity);
            }
            Grabbed::Folder {
                key,
                click_toggles: true,
            } => folder_view.toggle(&key, now),
            Grabbed::Billboard { .. } | Grabbed::Placeable { .. } | Grabbed::Folder { .. } => {}
        }
    }

    pub(crate) fn selected(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.selected.iter().copied()
    }

    pub(crate) fn deselect(&mut self, image_ids: impl IntoIterator<Item = usize>) {
        for image_id in image_ids {
            self.selected.remove(&image_id);
        }
    }

    /// Clears the selection, returning whether anything was selected.
    pub(crate) fn clear(&mut self) -> bool {
        let had_any = !self.is_empty();
        self.selected.clear();
        self.folders.clear();
        self.placeables.clear();
        had_any
    }

    /// A press on empty world clears the selection unless Shift extends it.
    fn press_empty(&mut self, extend: bool) {
        if !extend {
            self.clear();
        }
    }

    /// A press is held: a drag may still be changing the arrangement.
    pub(crate) fn pressing(&self) -> bool {
        self.press.is_some()
    }

    /// Presses on empty space, or lets go.
    #[cfg(test)]
    pub(crate) fn set_pressing(&mut self, pressing: bool) {
        self.press = pressing.then(|| {
            PressState::new(PressKind::Box {
                start: Vec2::ZERO,
                extend: true,
                before_images: HashSet::new(),
                before_folders: HashSet::new(),
                before_placeables: HashSet::new(),
                accumulated_motion: 0.0,
                dragging: false,
            })
        });
    }

    /// Something selected has moved during the press still held.
    fn moved_this_press(&self) -> bool {
        self.press.as_ref().is_some_and(|press| press.moved_any)
    }

    /// A free left-drag of the selection is currently live.
    pub fn drag_active(&self) -> bool {
        self.press
            .as_ref()
            .is_some_and(|press| matches!(press.kind, PressKind::Item { dragging: true, .. }))
    }

    /// A left press is currently holding an item (billboard, folder, or
    /// placeable), before or after crossing the drag motion threshold; the
    /// scroll wheel then adjusts distance instead of fly speed. (An axis-gizmo
    /// drag does not use the wheel, so it leaves fly speed alone.)
    pub fn holds_item(&self) -> bool {
        self.press
            .as_ref()
            .is_some_and(|press| matches!(press.kind, PressKind::Item { .. }))
    }

    /// Logical window cursor position of the held item before any right-drag
    /// camera look began, so releasing look-drag restores the cursor directly
    /// onto the carried handle.
    pub(crate) fn drag_cursor_anchor(&self) -> Option<Vec2> {
        match self.press.as_ref()?.kind {
            PressKind::Item {
                last_pointer_logical,
                ..
            } => last_pointer_logical,
            _ => None,
        }
    }

    /// What a drag of the selection moves: the selected folders that show
    /// and are not inside another selected folder, and the selected images
    /// not inside any of those. Everything else selected moves with its
    /// folder.
    fn moving(&self, folders: &FolderScene) -> MovingSelection {
        let selected: Vec<usize> = self
            .folders
            .iter()
            .filter_map(|key| folders.index_of(key))
            .filter(|&index| folders.folders[index].visible)
            .collect();
        let outermost: Vec<usize> = selected
            .iter()
            .copied()
            .filter(|&index| {
                !selected
                    .iter()
                    .any(|&other| other != index && folders.is_within(index, other))
            })
            .collect();
        let images = self
            .selected
            .iter()
            .copied()
            .filter(|&image_id| {
                !outermost
                    .iter()
                    .any(|&folder| folders.image_within(image_id, folder))
            })
            .collect();
        MovingSelection {
            images,
            folders: outermost,
            placeables: self.placeables.clone(),
        }
    }
}

/// What a drag of the selection moves; see [`SelectionState::moving`].
struct MovingSelection {
    images: HashSet<usize>,
    /// Indices into the scene's folders.
    folders: Vec<usize>,
    placeables: HashSet<Entity>,
}

impl MovingSelection {
    fn is_empty(&self) -> bool {
        self.images.is_empty() && self.folders.is_empty() && self.placeables.is_empty()
    }
}

/// The camera a dragged billboard is re-faced toward.
struct DragPose {
    camera_position: Vec3,
    viewport_normal: Vec3,
    camera_up: Vec3,
    facing_axis: BillboardFacingAxis,
}

impl DragPose {
    fn of(camera: &Transform, facing_axis: BillboardFacingAxis) -> Self {
        Self {
            camera_position: camera.translation,
            viewport_normal: camera.rotation.mul_vec3(Vec3::Z),
            camera_up: camera.rotation.mul_vec3(Vec3::Y),
            facing_axis,
        }
    }

    /// Puts a billboard at `position`, facing the camera: the facing
    /// system skips work while the camera holds still, so a moved billboard
    /// has to be re-faced here.
    fn place(&self, transform: &mut Transform, position: Vec3) {
        transform.translation = position;
        let to_camera = self.camera_position - position;
        if to_camera.length_squared() > f32::EPSILON {
            transform.rotation = billboard_rotation(
                to_camera.normalize(),
                self.viewport_normal,
                self.camera_up,
                self.facing_axis,
            );
        }
    }
}

/// Marker for the translate gizmo's root entity.
#[derive(Component)]
pub struct TranslateGizmoRoot;

/// Marker for the overlay camera that draws the gizmo's render layer into
/// the scene render target on top of the already-rendered scene.
#[derive(Component)]
pub struct TranslateGizmoCamera;

/// The world-space translate gizmo shown on the current selection. `origin`
/// and `scale` mirror the spawned root's transform so press hit-testing can
/// run from data, without querying the arrow entities.
#[derive(Resource, Default)]
pub struct TranslateGizmo {
    root: Option<Entity>,
    camera: Option<Entity>,
    origin: Vec3,
    scale: f32,
}

impl TranslateGizmo {
    /// The arrow under the ray while the gizmo is shown. The gizmo draws
    /// over the whole scene, so every press handler asks this first.
    pub(crate) fn axis_under_ray(&self, ray_origin: Vec3, ray_direction: Vec3) -> Option<usize> {
        self.root?;
        hit_translate_gizmo_axis(self.origin, self.scale, ray_origin, ray_direction)
    }

    #[cfg(test)]
    pub(crate) fn set_for_test(&mut self, root: Entity, origin: Vec3, scale: f32) {
        self.root = Some(root);
        self.origin = origin;
        self.scale = scale;
    }
}

/// Marker for the accent quad parented under each selected billboard.
#[derive(Component)]
pub struct SelectionHighlight;

/// Highlight entities keyed by image id and by placeable, plus the one
/// mesh/material every highlight quad shares.
#[derive(Resource, Default)]
pub struct SelectionHighlights {
    by_image_id: HashMap<usize, Entity>,
    by_placeable: HashMap<Entity, Entity>,
    mesh: Option<Handle<Mesh>>,
    material: Option<Handle<StandardMaterial>>,
}

impl SelectionHighlights {
    /// A unit quad, scaled per highlight to its picture, and the accent
    /// material.
    fn shared_assets(
        &mut self,
        meshes: &mut Assets<Mesh>,
        materials: &mut Assets<StandardMaterial>,
    ) -> (Handle<Mesh>, Handle<StandardMaterial>) {
        let mesh = self
            .mesh
            .get_or_insert_with(|| meshes.add(Rectangle::new(1.0, 1.0)))
            .clone();
        let material = self
            .material
            .get_or_insert_with(|| {
                materials.add(StandardMaterial {
                    base_color: HIGHLIGHT_COLOR,
                    alpha_mode: AlphaMode::Blend,
                    cull_mode: None,
                    unlit: true,
                    ..default()
                })
            })
            .clone();
        (mesh, material)
    }
}

/// Image id -> index into `ExplorerScene::image_points`, rebuilt whenever a
/// projection is (re)loaded, so drag edits write the canonical point store
/// without a linear scan per moved item.
#[derive(Resource, Default)]
pub struct ImagePointIndex(HashMap<usize, usize>);

impl ImagePointIndex {
    pub fn new(points: &[BillboardPoint]) -> Self {
        Self(
            points
                .iter()
                .enumerate()
                .map(|(index, point)| (point.image_id, index))
                .collect(),
        )
    }

    pub(crate) fn get(&self, image_id: usize) -> Option<usize> {
        self.0.get(&image_id).copied()
    }
}

/// Every flat position store a drag edit must keep coherent.
#[derive(SystemParam)]
pub struct SelectionDragStores<'w> {
    scene: ResMut<'w, ExplorerScene>,
    index: Res<'w, ImagePointIndex>,
    loading: ResMut<'w, ImageLoadingState>,
    cloud: ResMut<'w, PointCloud>,
    navigation_targets: ResMut<'w, NavigationTargets>,
    catalog_load_task: ResMut<'w, CatalogLoadTask>,
    folder_view: ResMut<'w, FolderViewState>,
    placeable_moves: MessageWriter<'w, PlaceableMoved>,
    morph: Res<'w, ImageMorph>,
    simulation: Option<Res<'w, crate::scenery::Simulation>>,
    base_atlas: Option<ResMut<'w, BaseBillboardAtlas>>,
    tiers: ResMut<'w, BillboardTierStore>,
    control_panel: Option<Res<'w, ControlPanelState>>,
    view_bounds: Option<Res<'w, ViewBounds>>,
}

/// Every placeable's transform and bounds, which the selection writes to move it.
type PlaceableTransforms<'w, 's> = Query<
    'w,
    's,
    (&'static mut Transform, &'static Placeable),
    (
        With<Placeable>,
        Without<MediaBillboard>,
        Without<FolderShell>,
        Without<FlyCamera>,
    ),
>;

/// Every folder cube, which a dragged folder carries along directly.
type FolderShellQuery<'w, 's> = Query<
    'w,
    's,
    (&'static mut Transform, &'static mut FolderShell),
    (Without<MediaBillboard>, Without<FlyCamera>),
>;

/// Bundled so `handle_selection_and_drag` stays within Bevy's supported
/// system-function parameter arity.
#[derive(SystemParam)]
pub struct SelectionDragQueries<'w, 's> {
    window: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
    camera: Query<
        'w,
        's,
        (
            &'static Camera,
            &'static GlobalTransform,
            &'static Transform,
        ),
        With<FlyCamera>,
    >,
    billboards: Query<
        'w,
        's,
        (
            &'static MediaBillboard,
            &'static GlobalTransform,
            &'static Visibility,
        ),
    >,
    billboard_transforms:
        Query<'w, 's, (&'static MediaBillboard, &'static mut Transform), Without<FlyCamera>>,
    shells: FolderShellQuery<'w, 's>,
    video_strips: VideoStripHitQuery<'w, 's>,
    placeable_poses: PlaceablePoses<'w, 's>,
    placeable_transforms: PlaceableTransforms<'w, 's>,
    base_chunk_aabbs: Query<'w, 's, &'static mut Aabb, With<BaseAtlasChunkEntity>>,
}

/// Selects every picture the scene shows full size, every closed folder
/// that shows and every placeable that shows, when the select-all key is
/// pressed outside a menu and a drag.
pub(crate) fn select_everything_shown(
    input: ControlInput,
    pause_menu: Res<PauseMenuState>,
    scene: Res<ExplorerScene>,
    placeables: Query<(Entity, &InheritedVisibility), With<Placeable>>,
    mut selection: ResMut<SelectionState>,
) {
    if pause_menu.paused || selection.pressing() || !input.just_pressed(Action::SelectAll) {
        return;
    }
    selection.select_only(
        scene
            .image_points
            .iter()
            .filter(|point| point.scale >= 1.0)
            .map(|point| point.image_id),
        scene
            .folders
            .folders
            .iter()
            .filter(|folder| folder.visible && !folder.open)
            .map(|folder| folder.key.clone()),
        placeables
            .iter()
            .filter(|(_, visibility)| visibility.get())
            .map(|(entity, _)| entity),
    );
}

/// Forgets selected placeables that are gone (a closed window), so nothing
/// keeps acting on an entity that no longer exists.
pub(crate) fn forget_vanished_placeables(
    mut selection: ResMut<SelectionState>,
    placeables: Query<(), With<Placeable>>,
) {
    if selection
        .placeables
        .iter()
        .any(|entity| !placeables.contains(*entity))
    {
        selection
            .placeables
            .retain(|entity| placeables.contains(*entity));
    }
}

/// The scene target of a press after the UI and translate gizmo get first refusal.
enum SelectionHit {
    VideoStrip,
    Folder {
        key: FolderKey,
        handle: Option<FolderHandleKind>,
    },
    Placeable {
        entity: Entity,
        local: Vec2,
    },
    Billboard(usize),
    Empty,
}

fn selection_hit(
    ray: Ray3d,
    camera_pose: &GlobalTransform,
    facing: &BillboardFacingSettings,
    handles: &FolderHandles,
    stores: &SelectionDragStores,
    queries: &SelectionDragQueries,
) -> SelectionHit {
    let (ray_origin, ray_direction) = (ray.origin, *ray.direction);
    let hero_hit = nearest_picture_hit(
        ray_origin,
        ray_direction,
        stores.scene.billboard_world_size,
        &queries.billboards,
        &stores.morph,
    );
    let billboard_hit = if stores.morph.is_displacing() {
        hero_hit
    } else {
        combine_billboard_hit(
            stores.base_atlas.as_deref(),
            Some(facing),
            stores.control_panel.as_deref(),
            stores.view_bounds.as_deref(),
            hero_hit,
            ray_origin,
            ray_direction,
            camera_pose,
        )
    };
    let placeable_hit = nearest_placeable_hit(ray_origin, ray_direction, &queries.placeable_poses)
        .filter(|hit| billboard_hit.is_none_or(|picture| hit.distance < picture.distance));
    // Presses on a visible video control strip belong to playback, which
    // already acted on them this frame, and never touch the selection. A
    // placeable handle (Discover gallery bar or live-window bar) in front of
    // a video strip occludes it.
    let occluder_distance = match (
        billboard_hit.map(|hit| hit.distance),
        placeable_hit.map(|hit| hit.distance),
    ) {
        (Some(b), Some(p)) => Some(b.min(p)),
        (Some(b), None) => Some(b),
        (None, Some(p)) => Some(p),
        (None, None) => None,
    };
    if nearest_strip_hit(
        ray_origin,
        ray_direction,
        &queries.video_strips,
        occluder_distance,
    )
    .is_some()
    {
        return SelectionHit::VideoStrip;
    }
    // A folder's handle in front of every picture and placeable stands in
    // for the folder, or closes it.
    let handle = handles.hit(ray_origin, ray_direction).filter(|handle| {
        billboard_hit.is_none_or(|hit| handle.distance < hit.distance)
            && placeable_hit.is_none_or(|hit| handle.distance < hit.distance)
    });
    if let Some(handle) = handle {
        return SelectionHit::Folder {
            key: handle.key,
            handle: Some(handle.kind),
        };
    }
    // Folders cannot be seen while a morph has their images.
    let pressed_folder = if stores.morph.is_displacing() {
        None
    } else {
        stores
            .scene
            .folders
            .pressed_folder_at(
                ray_origin,
                ray_direction,
                billboard_hit.map(|hit| (hit.image_id, hit.distance)),
                placeable_hit.map(|hit| hit.distance),
                |folder| {
                    stores
                        .simulation
                        .as_deref()
                        .and_then(|sim| sim.folder_position(&stores.scene, &folder.key))
                        .unwrap_or(folder.center)
                },
            )
            .cloned()
    };
    match (pressed_folder, placeable_hit, billboard_hit) {
        (Some(key), _, _) => SelectionHit::Folder { key, handle: None },
        // Only nearer than any picture, as filtered above.
        (None, Some(hit), _) => SelectionHit::Placeable {
            entity: hit.entity,
            local: hit.local,
        },
        (None, None, Some(hit)) => SelectionHit::Billboard(hit.image_id),
        (None, None, None) => SelectionHit::Empty,
    }
}

/// Left-click selection and drag-to-move. A press over a billboard selects
/// it following the conventions in the module docs (Shift extends), a press
/// over empty world clears the selection, and holding the press past
/// the motion threshold drags every selected item rigidly around the player,
/// glued to the cursor's world ray, with player flight carrying the
/// selection and the scroll wheel controlling its distance. A press on a
/// translate-gizmo arrow instead starts a world-axis-constrained drag (grid
/// stepped when "Snap drag to grid" is on). Presses on a video control strip
/// never reach here: screen strips are UI and world strips are hit-tested
/// first.
#[allow(clippy::too_many_arguments)]
pub fn handle_selection_and_drag(
    real_time: Res<Time<Real>>,
    input: ControlInput,
    mut mouse_motion: MessageReader<MouseMotion>,
    mut mouse_wheel: MessageReader<MouseWheel>,
    pause_menu: Res<PauseMenuState>,
    ui_capture: Res<UiInputCapture>,
    right_drag: Option<Res<crate::RightDragCursorState>>,
    render_resolution: Res<RenderResolutionSettings>,
    facing: Res<BillboardFacingSettings>,
    billboard_controls: Res<BillboardControls>,
    gizmo: Res<TranslateGizmo>,
    handles: Res<FolderHandles>,
    mut selection_box: ResMut<SelectionBox>,
    mut selection: ResMut<SelectionState>,
    mut stores: SelectionDragStores,
    mut queries: SelectionDragQueries,
) {
    if spatial_viewer_ui::pause_menu_captures_input(Some(&pause_menu), Some(&ui_capture)) {
        mouse_motion.clear();
        mouse_wheel.clear();
        if selection.press.is_some() {
            selection.press = None;
        }
        if selection_box.rect.is_some() {
            selection_box.rect = None;
        }
        return;
    }

    // Fast path when idle: avoid mutably dereferencing `SelectionState` on
    // every frame when Select is not held and no press is active.
    if !input.pressed(Action::Select) {
        if selection.press.is_none() {
            mouse_motion.clear();
            mouse_wheel.clear();
            return;
        }
        let selection = &mut *selection;
        if let Some(press) = selection.press.take() {
            if let PressKind::Box {
                extend, dragging, ..
            } = press.kind
            {
                if selection_box.rect.is_some() {
                    selection_box.rect = None;
                }
                if !dragging {
                    selection.press_empty(extend);
                }
                mouse_motion.clear();
                mouse_wheel.clear();
                return;
            }
            let moving = selection.moving(&stores.scene.folders);
            let snap = billboard_controls.snap_to_grid;
            let followed_pointer = matches!(press.kind, PressKind::Item { .. });
            if let PressKind::Item {
                grabbed,
                pressed_at_seconds,
                dragging,
                ..
            } = press.kind
            {
                let held = real_time.elapsed_secs() - pressed_at_seconds >= CLICK_HOLD_SECONDS;
                if !dragging && !held {
                    selection.release_click(
                        grabbed,
                        &mut stores.folder_view,
                        real_time.elapsed_secs(),
                    );
                }
                if press.moved_any
                    && snap
                    && !selection.held_by_physics(stores.simulation.as_deref())
                {
                    snap_images_to_grid(&moving.images, &mut stores, &mut queries, facing.axis);
                    snap_placeables_to_grid(
                        &moving.placeables,
                        stores.scene.billboard_world_size,
                        &mut queries.placeable_transforms,
                    );
                }
            }
            for entity in press.lifted_placeables {
                stores.placeable_moves.write(PlaceableMoved::Settled {
                    entity,
                    followed_pointer,
                });
            }
            // Placeables are no part of the catalog's arrangement.
            let arranged_moved = !(moving.images.is_empty() && moving.folders.is_empty());
            if press.moved_any
                && arranged_moved
                && !selection.held_by_physics(stores.simulation.as_deref())
            {
                stores.navigation_targets.replace_positions(
                    stores.scene.image_points.iter().map(|point| point.position),
                );
                let cell = Vec3::splat(stores.scene.billboard_world_size);
                let images: Vec<(usize, Vec3)> = moving
                    .images
                    .iter()
                    .filter_map(|&image_id| {
                        Some((image_id, stores.loading.loaded_point(image_id)?.position))
                    })
                    .collect();
                let folders: Vec<(usize, Vec3)> = moving
                    .folders
                    .iter()
                    .map(|&index| {
                        let home = stores.scene.folders.folders[index].home;
                        let dropped_at = if snap {
                            snap_position_to_grid(home, cell)
                        } else {
                            home
                        };
                        (index, dropped_at)
                    })
                    .collect();
                settle_drops(
                    images,
                    folders,
                    &stores.scene,
                    &mut stores.catalog_load_task.arrangement(),
                    &mut stores.folder_view,
                );
            }
        }
        mouse_motion.clear();
        mouse_wheel.clear();
        return;
    }

    let selection = &mut *selection;

    if input.just_pressed(Action::Select) {
        mouse_motion.clear();
        // A click the UI owns or a click inside the axis gizmo canvas must
        // neither select nor clear.
        if ui_capture.blocks_world_clicks() {
            mouse_wheel.clear();
            return;
        }
        let Ok(window) = queries.window.single() else {
            mouse_wheel.clear();
            return;
        };
        if cursor_over_axis_gizmo(window) {
            mouse_wheel.clear();
            return;
        }
        let Ok((camera, camera_global, camera_transform)) = queries.camera.single() else {
            mouse_wheel.clear();
            return;
        };
        let Some(pointer) = GesturePointer::at(window) else {
            mouse_wheel.clear();
            return;
        };
        let Some((render_position, ray)) =
            pointer.world_ray(camera, camera_global, &render_resolution)
        else {
            mouse_wheel.clear();
            return;
        };
        // The translate gizmo draws over everything around the selection,
        // so its arrows win the press over strips and billboards alike.
        // Hit-tested with the same (lagged) camera pose the gizmo was
        // rendered with.
        if !selection.is_empty() {
            if let Some(axis_index) = gizmo.axis_under_ray(ray.origin, *ray.direction) {
                selection.press = Some(PressState::new(PressKind::GizmoAxis {
                    axis_index,
                    origin: gizmo.origin,
                    last_cursor: render_position,
                    raw_offset: 0.0,
                    applied_offset: 0.0,
                }));
                mouse_wheel.clear();
                return;
            }
        }
        let extend = input.pressed(Action::AddToSelection);
        let grabbed = match selection_hit(ray, camera_global, &facing, &handles, &stores, &queries)
        {
            SelectionHit::VideoStrip => {
                mouse_wheel.clear();
                return;
            }
            SelectionHit::Folder { key, .. } if extend => {
                selection.toggle_folder(key);
                mouse_wheel.clear();
                return;
            }
            // A tag selects its folder, ready to drag, and never opens it.
            SelectionHit::Folder {
                key,
                handle: Some(FolderHandleKind::Label),
            } => {
                if !selection.is_folder_selected(&key) {
                    selection.select_only_folder(key.clone());
                }
                Grabbed::Folder {
                    key,
                    click_toggles: false,
                }
            }
            SelectionHit::Folder { key, handle: None } if selection.is_folder_selected(&key) => {
                Grabbed::Folder {
                    key,
                    click_toggles: true,
                }
            }
            SelectionHit::Folder { key, .. } => {
                stores.folder_view.toggle(&key, real_time.elapsed_secs());
                mouse_wheel.clear();
                return;
            }
            SelectionHit::Placeable { entity, local } => Grabbed::Placeable {
                entity,
                grab_local: local,
                release: selection.press_placeable(entity, extend),
            },
            SelectionHit::Billboard(image_id) => Grabbed::Billboard {
                image_id,
                release: selection.press_billboard(image_id, extend),
            },
            SelectionHit::Empty => {
                selection.press = Some(PressState::new(PressKind::Box {
                    start: pointer.logical_position,
                    extend,
                    before_images: selection.selected.clone(),
                    before_folders: selection.folders.clone(),
                    before_placeables: selection.placeables.clone(),
                    accumulated_motion: 0.0,
                    dragging: false,
                }));
                mouse_wheel.clear();
                return;
            }
        };
        // The drag anchor lives in the fresh camera pose so the
        // first drag frame starts without the propagation lag.
        let Some((_, anchor_ray)) = pointer.world_ray(
            camera,
            &GlobalTransform::from(*camera_transform),
            &render_resolution,
        ) else {
            mouse_wheel.clear();
            return;
        };
        let anchor_direction = *anchor_ray.direction;
        selection.press = Some(PressState::new(PressKind::Item {
            grabbed,
            pressed_at_seconds: real_time.elapsed_secs(),
            accumulated_motion: 0.0,
            dragging: false,
            drag_anchor_direction: anchor_direction,
            last_cursor_direction: anchor_direction,
            last_camera_position: camera_transform.translation,
            last_camera_rotation: camera_transform.rotation,
            last_pointer_logical: Some(pointer.logical_position),
            was_look_dragging: right_drag
                .as_deref()
                .is_some_and(crate::RightDragCursorState::cursor_locked_or_restoring),
        }));
        // If no wheel tick arrived on the grab frame itself, finish here; if
        // one did, fall straight through so it adjusts distance immediately
        // (`apply_fly_speed_wheel` runs after selection and sees the hold).
        if mouse_wheel.is_empty() {
            return;
        }
    }

    if selection.press.is_none() {
        mouse_motion.clear();
        mouse_wheel.clear();
        return;
    }
    if let Some(PressState {
        kind: PressKind::Box { .. },
        ..
    }) = selection.press
    {
        let motion: f32 = mouse_motion
            .read()
            .map(|motion| motion.delta.length())
            .sum();
        mouse_wheel.clear();
        box_select(selection, motion, &stores, &queries, &mut selection_box);
        return;
    }
    if selection.is_held_by(&stores.morph)
        || selection.held_by_physics(stores.simulation.as_deref())
    {
        mouse_motion.clear();
        mouse_wheel.clear();
        return;
    }
    let moving = selection.moving(&stores.scene.folders);
    let Some(press) = selection.press.as_mut() else {
        return;
    };
    let Ok((camera, _, camera_transform)) = queries.camera.single() else {
        return;
    };
    let camera_position = camera_transform.translation;
    let fresh_camera_pose = GlobalTransform::from(*camera_transform);
    let pose = DragPose::of(camera_transform, facing.axis);
    let pointer = queries.window.single().ok().and_then(GesturePointer::at);

    match &mut press.kind {
        PressKind::Item {
            grabbed,
            accumulated_motion,
            dragging,
            drag_anchor_direction,
            last_cursor_direction,
            last_camera_position,
            last_camera_rotation,
            last_pointer_logical,
            was_look_dragging,
            ..
        } => {
            let look_dragging = right_drag
                .as_deref()
                .is_some_and(crate::RightDragCursorState::cursor_locked_or_restoring);
            let scroll_steps: f32 = mouse_wheel.read().map(|wheel| wheel.y).sum();
            if !*dragging {
                *accumulated_motion += mouse_motion
                    .read()
                    .map(|motion| motion.delta.length())
                    .sum::<f32>();
                if scroll_steps == 0.0 && *accumulated_motion < SELECTION_DRAG_MOTION_THRESHOLD {
                    // Flight or camera look before the drag threshold is crossed
                    // must not later count as a carry displacement or turn, so
                    // keep the anchors fresh while still below the threshold.
                    *last_camera_position = camera_position;
                    *last_camera_rotation = camera_transform.rotation;
                    *was_look_dragging = look_dragging;
                    return;
                }
                *dragging = true;
            }
            if moving.is_empty() {
                return;
            }

            // The mouse's contribution comes from the cursor ray, not
            // motion deltas.
            mouse_motion.clear();
            let distance_scale = DRAG_DISTANCE_SCROLL_FACTOR.powf(scroll_steps);
            // Flying while dragging carries the selection: every item keeps
            // its camera-relative offset, which adds the player's velocity
            // to it.
            let player_delta = camera_position - *last_camera_position;
            *last_camera_position = camera_position;
            let prev_camera_rotation = *last_camera_rotation;
            let camera_turn = if camera_transform.rotation == prev_camera_rotation {
                Quat::IDENTITY
            } else {
                *last_camera_rotation = camera_transform.rotation;
                camera_transform.rotation * prev_camera_rotation.inverse()
            };

            // Rotate the selection by the arc the cursor ray swept since
            // last frame; while the cursor is outside the window the ray is
            // unavailable, so the stored direction holds and the selection
            // re-syncs on return. The ray is built from the camera's fresh
            // `Transform` — its `GlobalTransform` is only propagated in
            // PostUpdate, and anchoring to that lagged pose made the
            // selection stutter one frame behind view movement mid-drag.
            //
            // While right-drag camera look is active, `manage_right_drag_cursor`
            // locks and warps `window.cursor_position()` to screen center; carry
            // purely by `camera_turn` and re-anchor the cursor ray so look-drag
            // never snaps a held item toward screen center on entry or exit.
            let cursor_direction = pointer
                .as_ref()
                .and_then(|pointer| {
                    pointer.world_ray(camera, &fresh_camera_pose, &render_resolution)
                })
                .map(|(_, ray)| *ray.direction);
            let rotation = if look_dragging || *was_look_dragging {
                if let Some(cursor_direction) = cursor_direction {
                    *drag_anchor_direction = cursor_direction;
                    *last_cursor_direction = cursor_direction;
                }
                *was_look_dragging = look_dragging;
                camera_turn
            } else {
                match cursor_direction {
                    Some(cursor_direction) if cursor_direction != *last_cursor_direction => {
                        // Re-anchor before the anchor arc nears 180°, where
                        // `from_rotation_arc` degenerates; path independence
                        // is only interrupted across this rare boundary.
                        if drag_anchor_direction.dot(cursor_direction) < 0.0 {
                            *drag_anchor_direction = *last_cursor_direction;
                        }
                        let rotation = cursor_drag_rotation(
                            *drag_anchor_direction,
                            *last_cursor_direction,
                            cursor_direction,
                        );
                        *last_cursor_direction = cursor_direction;
                        if let Some(pointer) = pointer {
                            *last_pointer_logical = Some(pointer.logical_position);
                        }
                        rotation
                    }
                    // A still cursor (or one outside the window) contributes
                    // no rotation; flight carry and scroll still apply.
                    _ => Quat::IDENTITY,
                }
            };

            if rotation == Quat::IDENTITY
                && player_delta == Vec3::ZERO
                && camera_turn == Quat::IDENTITY
                && scroll_steps == 0.0
            {
                return;
            }

            let min_distance = stores.scene.billboard_world_size;
            let rot_offset =
                |position: Vec3| rotation * (position + player_delta - camera_position);
            // When an off-center Placeable handle is grabbed, solve its exact
            // closed-form upright camera-facing rotation and sweep along the
            // cursor ray to the first feasible depth >= desired_depth where
            // every moving member clears its minimum camera distance floor
            // (preserving rigid pairwise spacing and exact cursor alignment).
            let dominant_floor_blocker =
                |total_shift: Vec3, dir: Vec3| -> Option<(Vec3, f32, f32)> {
                    let mut worst: Option<(Vec3, f32, f32)> = None;
                    let mut check = |position: Vec3| {
                        let before = position + player_delta - camera_position;
                        let floor = min_distance.min(before.length());
                        let rot_before = rotation * before;
                        let after = rot_before + total_shift;
                        let dist_sq = after.length_squared();
                        let floor_tol = (floor - 1e-5).max(0.0);
                        if dist_sq < floor_tol * floor_tol {
                            // Unique positive root of `|after + s * dir|^2 = floor^2`,
                            // rationalized for `b >= 0` to avoid cancellation.
                            let b = f64::from(after.dot(dir));
                            let gap =
                                (f64::from(floor) * f64::from(floor) - f64::from(dist_sq)).max(0.0);
                            let root = (b * b + gap).sqrt();
                            let s = if b >= 0.0 {
                                gap / (b + root)
                            } else {
                                -b + root
                            };
                            let s = s.max(1e-5) as f32;
                            if worst.is_none_or(|(_, _, prev)| s > prev) {
                                worst = Some((rot_before, floor, s));
                            }
                        }
                    };
                    for (billboard, transform) in &queries.billboard_transforms {
                        if moving.images.contains(&billboard.image_id) {
                            check(transform.translation);
                        }
                    }
                    for &image_id in &moving.images {
                        if stores.loading.loaded_entity(image_id).is_some() {
                            continue;
                        }
                        if let Some(current) = stores
                            .index
                            .get(image_id)
                            .and_then(|idx| stores.scene.image_points.get(idx))
                            .filter(|point| point.image_id == image_id)
                            .map(|point| point.position)
                        {
                            check(current);
                        }
                    }
                    for &folder in &moving.folders {
                        check(stores.scene.folders.folders[folder].home);
                    }
                    for &entity in &moving.placeables {
                        if let Ok((transform, _)) = queries.placeable_transforms.get(entity) {
                            check(transform.translation);
                        }
                    }
                    worst
                };
            let moving_count = moving.images.len() + moving.folders.len() + moving.placeables.len();
            let mut off_center_infeasible = false;
            let off_center_solution =
                match *grabbed {
                    Grabbed::Placeable {
                        entity, grab_local, ..
                    } if grab_local != Vec2::ZERO => {
                        queries.placeable_transforms.get(entity).ok().map(
                            |(transform, placeable)| {
                                let scaled_local = grab_local.extend(0.0) * transform.scale;
                                let middle_local =
                                    placeable.bounds.center().extend(0.0) * transform.scale;
                                let grabbed_world =
                                    transform.translation + transform.rotation * scaled_local;
                                let grab_offset = rot_offset(grabbed_world);
                                let desired_depth =
                                    scale_offset_depth(grab_offset, distance_scale, min_distance)
                                        .length();
                                let grab_dir = grab_offset.try_normalize();
                                let solve_at_depth = |depth: f32| {
                                    let target_offset =
                                        grab_dir.map_or(grab_offset, |dir| dir * depth.max(1e-4));
                                    let wheel_shift = target_offset - grab_offset;
                                    let next_rotation = upright_placeable_rotation_around_anchor(
                                        target_offset,
                                        scaled_local,
                                        middle_local,
                                        transform.rotation,
                                    );
                                    let rot_shift = rotation * (transform.rotation * scaled_local)
                                        - next_rotation * scaled_local;
                                    (next_rotation, rot_shift + wheel_shift)
                                };
                                let mut depth = desired_depth;
                                let mut solution = solve_at_depth(depth);
                                if let Some(dir) = grab_dir {
                                    // Event-driven 1D interval sweep preserving the invariant
                                    // that no feasible depth exists in `[desired_depth, depth)`:
                                    // whenever the dominant blocker `k` clears before `depth + s`,
                                    // bisect `k`'s exact exit depth so we never jump over a
                                    // feasible gap between disjoint blocked intervals.
                                    let max_iters = 64 + moving_count.saturating_mul(2);
                                    for _ in 0..max_iters {
                                        let Some((rot_before_k, floor_k, exit_step)) =
                                            dominant_floor_blocker(solution.1, dir)
                                        else {
                                            break;
                                        };
                                        let floor_tol_sq = (floor_k - 1e-5).max(0.0).powi(2);
                                        let blocker_clears = |shift: Vec3| {
                                            (rot_before_k + shift).length_squared() >= floor_tol_sq
                                        };
                                        let probe_depth = depth + exit_step;
                                        let probe_solution = solve_at_depth(probe_depth);
                                        if blocker_clears(probe_solution.1) {
                                            let mut lo = depth;
                                            let mut hi = probe_depth;
                                            let mut best = probe_solution;
                                            for _ in 0..20 {
                                                let mid = 0.5 * (lo + hi);
                                                let cand = solve_at_depth(mid);
                                                if blocker_clears(cand.1) {
                                                    hi = mid;
                                                    best = cand;
                                                } else {
                                                    lo = mid;
                                                }
                                            }
                                            depth = hi;
                                            solution = best;
                                        } else {
                                            depth = probe_depth;
                                            solution = probe_solution;
                                        }
                                    }
                                    // Validate feasibility before applying; if many overlapping
                                    // members still block after the sweep, expand outward to
                                    // guarantee clearance and bisect to the boundary.
                                    if dominant_floor_blocker(solution.1, dir).is_some() {
                                        let mut lo = depth;
                                        let mut step = 1.0_f32.max(min_distance * 0.25);
                                        let mut found = None;
                                        for _ in 0..24 {
                                            let hi = lo + step;
                                            let cand = solve_at_depth(hi);
                                            if dominant_floor_blocker(cand.1, dir).is_none() {
                                                found = Some((lo, hi, cand));
                                                break;
                                            }
                                            lo = hi;
                                            step *= 2.0;
                                        }
                                        if let Some((mut b_lo, mut b_hi, mut best)) = found {
                                            for _ in 0..24 {
                                                let mid = 0.5 * (b_lo + b_hi);
                                                let cand = solve_at_depth(mid);
                                                if dominant_floor_blocker(cand.1, dir).is_none() {
                                                    b_hi = mid;
                                                    best = cand;
                                                } else {
                                                    b_lo = mid;
                                                }
                                            }
                                            solution = best;
                                        } else {
                                            off_center_infeasible = true;
                                        }
                                    }
                                }
                                (entity, solution.0, solution.1)
                            },
                        )
                    }
                    _ => None,
                };
            if off_center_infeasible {
                return;
            }
            let grabbed_placeable_rotation =
                off_center_solution.map(|(entity, next_rotation, _)| (entity, next_rotation));
            let shared_shift = off_center_solution.map(|(_, _, shift)| shift);
            let dragged_to = |position: Vec3| match shared_shift {
                Some(shift) => camera_position + rot_offset(position) + shift,
                None => {
                    camera_position
                        + scale_offset_depth(rot_offset(position), distance_scale, min_distance)
                }
            };
            for (billboard, mut transform) in &mut queries.billboard_transforms {
                if !moving.images.contains(&billboard.image_id) {
                    continue;
                }
                let position = dragged_to(transform.translation);
                if position.distance_squared(transform.translation) <= f32::EPSILON {
                    continue;
                }
                place_item(
                    &mut transform,
                    billboard.image_id,
                    position,
                    &pose,
                    &mut stores,
                    Some(&mut queries.base_chunk_aabbs),
                );
                press.moved_any = true;
            }
            for &image_id in &moving.images {
                if stores.loading.loaded_entity(image_id).is_some() {
                    continue;
                }
                let Some(current) = stores
                    .index
                    .get(image_id)
                    .and_then(|idx| stores.scene.image_points.get(idx))
                    .filter(|point| point.image_id == image_id)
                    .map(|point| point.position)
                else {
                    continue;
                };
                let position = dragged_to(current);
                if position.distance_squared(current) <= f32::EPSILON {
                    continue;
                }
                move_point(
                    image_id,
                    position,
                    &mut stores,
                    Some(&mut queries.base_chunk_aabbs),
                );
                stores
                    .catalog_load_task
                    .arrangement()
                    .place(image_id, ManualPlacement::Loose(position));
                press.moved_any = true;
            }
            for &folder in &moving.folders {
                let home = stores.scene.folders.folders[folder].home;
                shift_folder(
                    folder,
                    dragged_to(home) - home,
                    &pose,
                    &mut stores,
                    &mut queries,
                );
                press.moved_any = true;
            }
            for &entity in &moving.placeables {
                let Ok((mut transform, placeable)) = queries.placeable_transforms.get_mut(entity)
                else {
                    continue;
                };
                let new_translation = dragged_to(transform.translation);
                transform.translation = new_translation;
                // Keep dragged UI surfaces pointed squarely toward the user
                // while staying strictly upright (horizon-level +X, zero roll).
                transform.rotation = match grabbed_placeable_rotation {
                    Some((grabbed_entity, next_rotation)) if grabbed_entity == entity => {
                        next_rotation
                    }
                    _ => {
                        let middle_local = placeable.bounds.center().extend(0.0) * transform.scale;
                        upright_placeable_rotation_around_anchor(
                            new_translation - camera_position,
                            Vec3::ZERO,
                            middle_local,
                            transform.rotation,
                        )
                    }
                };
                lift_placeable(
                    entity,
                    &mut press.lifted_placeables,
                    &mut stores.placeable_moves,
                );
                press.moved_any = true;
            }
        }
        PressKind::Box { .. } => {}
        PressKind::GizmoAxis {
            axis_index,
            origin,
            last_cursor,
            raw_offset,
            applied_offset,
        } => {
            mouse_motion.clear();
            mouse_wheel.clear();
            if moving.is_empty() {
                return;
            }
            let Some(cursor_position) =
                pointer.and_then(|pointer| pointer.render_position(&render_resolution))
            else {
                return;
            };
            let cursor_delta = cursor_position - *last_cursor;
            *last_cursor = cursor_position;
            if cursor_delta == Vec2::ZERO {
                return;
            }
            // Only cursor travel along the axis's on-screen direction moves
            // the selection; the world amount comes from how many world
            // units one on-screen pixel of the axis represents right now.
            let axis = WORLD_AXES[*axis_index];
            let anchor = *origin + axis * *applied_offset;
            let probe_length = (gizmo.scale * TRANSLATE_GIZMO_ARROW_LENGTH).max(f32::EPSILON);
            let Some((screen_direction, units_per_pixel)) =
                axis_screen_mapping(camera, &fresh_camera_pose, anchor, axis, probe_length)
            else {
                return;
            };
            *raw_offset += cursor_delta.dot(screen_direction) * units_per_pixel;
            let snap_cell = billboard_controls
                .snap_to_grid
                .then_some(stores.scene.billboard_world_size);
            let target_offset = axis_drag_offset(*raw_offset, origin[*axis_index], snap_cell);
            let step = target_offset - *applied_offset;
            if step.abs() <= f32::EPSILON {
                return;
            }
            *applied_offset = target_offset;
            let delta = axis * step;

            for (billboard, mut transform) in &mut queries.billboard_transforms {
                if !moving.images.contains(&billboard.image_id) {
                    continue;
                }
                let position = transform.translation + delta;
                place_item(
                    &mut transform,
                    billboard.image_id,
                    position,
                    &pose,
                    &mut stores,
                    Some(&mut queries.base_chunk_aabbs),
                );
                press.moved_any = true;
            }
            for &image_id in &moving.images {
                if stores.loading.loaded_entity(image_id).is_some() {
                    continue;
                }
                let Some(current) = stores
                    .index
                    .get(image_id)
                    .and_then(|idx| stores.scene.image_points.get(idx))
                    .filter(|point| point.image_id == image_id)
                    .map(|point| point.position)
                else {
                    continue;
                };
                let position = current + delta;
                move_point(
                    image_id,
                    position,
                    &mut stores,
                    Some(&mut queries.base_chunk_aabbs),
                );
                stores
                    .catalog_load_task
                    .arrangement()
                    .place(image_id, ManualPlacement::Loose(position));
                press.moved_any = true;
            }
            for &folder in &moving.folders {
                shift_folder(folder, delta, &pose, &mut stores, &mut queries);
                press.moved_any = true;
            }
            for &entity in &moving.placeables {
                let Ok((mut transform, _)) = queries.placeable_transforms.get_mut(entity) else {
                    continue;
                };
                transform.translation += delta;
                lift_placeable(
                    entity,
                    &mut press.lifted_placeables,
                    &mut stores.placeable_moves,
                );
                press.moved_any = true;
            }
        }
    }
}

/// Solves analytically in closed form for the upright camera-facing rotation
/// (`fly_camera_rotation(yaw, pitch)`, strictly horizon-level `+X` with zero
/// roll and `up.y > 0`) of a [`Placeable`] whose anchor point (`anchor_local`,
/// in local scaled units) sits at `anchor_offset` relative to the camera, so
/// the surface middle (`middle_local`) faces straight toward the camera.
///
/// With orthonormal basis `(r, u, n) = R_y(yaw) * R_x(pitch)` and
/// `d = middle_local - anchor_local`:
/// - `dot(anchor_offset + R * d, r) = 0` decouples `yaw` directly:
///   `anchor_offset.x * cos(yaw) - anchor_offset.z * sin(yaw) = -d.x`
///   `=> yaw = atan2(-anchor_offset.x, -anchor_offset.z) + asin(-d.x / rho)`
/// - `dot(anchor_offset + R * d, u) = 0` then solves `pitch` directly:
///   `s_h * sin(pitch) + anchor_offset.y * cos(pitch) = -d.y`
///   `=> pitch = asin(d.y / r_p) - atan2(-anchor_offset.y, -s_h)`.
fn upright_placeable_rotation_around_anchor(
    anchor_offset: Vec3,
    anchor_local: Vec3,
    middle_local: Vec3,
    fallback: Quat,
) -> Quat {
    if anchor_offset.length_squared() <= 1e-6 {
        return fallback;
    }
    let delta_local = middle_local - anchor_local;
    let rho = anchor_offset.x.hypot(anchor_offset.z);
    let yaw = if rho > 1e-4 {
        let phi = (-anchor_offset.x).atan2(-anchor_offset.z);
        phi + (-delta_local.x / rho).clamp(-1.0, 1.0).asin()
    } else {
        yaw_pitch_from_rotation(fallback).0
    };
    let s_h = anchor_offset.x * yaw.sin() + anchor_offset.z * yaw.cos();
    let r_p = anchor_offset.y.hypot(-s_h);
    let pitch = if r_p > 1e-4 {
        let psi = (-anchor_offset.y).atan2(-s_h);
        ((delta_local.y / r_p).clamp(-1.0, 1.0).asin() - psi)
            .clamp(-MAX_CAMERA_PITCH, MAX_CAMERA_PITCH)
    } else if anchor_offset.y > 0.0 {
        MAX_CAMERA_PITCH
    } else {
        -MAX_CAMERA_PITCH
    };
    fly_camera_rotation(yaw, pitch)
}

/// Tells a placeable's owner it started moving, the first time it moves
/// under a press.
fn lift_placeable(
    entity: Entity,
    lifted: &mut Vec<Entity>,
    moves: &mut MessageWriter<PlaceableMoved>,
) {
    if !lifted.contains(&entity) {
        lifted.push(entity);
        moves.write(PlaceableMoved::Lifted(entity));
    }
}

/// Marks the folders the selection would drop into were the press
/// released now.
pub(crate) fn update_drop_targets(
    selection: Res<SelectionState>,
    scene: Res<ExplorerScene>,
    loading: Res<ImageLoadingState>,
    mut drop_targets: ResMut<DropTargets>,
) {
    let targets: HashSet<FolderKey> = if selection.moved_this_press() {
        let moving = selection.moving(&scene.folders);
        let folders = &scene.folders;
        let images = moving.images.iter().filter_map(|&image_id| {
            let position = loading.loaded_point(image_id)?.position;
            folders.image_drop_target(image_id, position)
        });
        let nested = moving
            .folders
            .iter()
            .filter_map(|&index| folders.folder_drop_target(index, folders.folders[index].home));
        images.chain(nested).cloned().collect()
    } else {
        HashSet::new()
    };
    if drop_targets.0 != targets {
        drop_targets.0 = targets;
    }
}

/// Grows a box press into a box selection once it has moved far enough,
/// and selects what the box holds: every full-size picture, closed folder
/// and placeable whose center it covers, and every open folder it covers
/// whole.
fn box_select(
    selection: &mut SelectionState,
    motion: f32,
    stores: &SelectionDragStores,
    queries: &SelectionDragQueries,
    selection_box: &mut SelectionBox,
) {
    let Some(PressState {
        kind:
            PressKind::Box {
                start,
                extend,
                before_images,
                before_folders,
                before_placeables,
                accumulated_motion,
                dragging,
            },
        ..
    }) = selection.press.as_mut()
    else {
        return;
    };
    if !*dragging {
        *accumulated_motion += motion;
        if *accumulated_motion < SELECTION_DRAG_MOTION_THRESHOLD {
            return;
        }
        *dragging = true;
    }
    let (Ok(window), Ok((camera, camera_pose, _))) =
        (queries.window.single(), queries.camera.single())
    else {
        return;
    };
    let Some(pointer) = GesturePointer::at(window) else {
        return;
    };
    let rect = Rect::from_corners(*start, pointer.logical_position);
    selection_box.rect = Some(rect);
    let Some(viewport_size) = camera.logical_viewport_size() else {
        return;
    };
    // The scene renders to an offscreen target stretched over the window.
    let viewport_per_window = viewport_size / Vec2::new(window.width(), window.height());
    let covers = |point: Vec3| {
        camera
            .world_to_viewport(camera_pose, point)
            .is_ok_and(|viewport| rect.contains(viewport / viewport_per_window))
    };
    let (mut images, mut folders, mut placeables) = if *extend {
        (
            before_images.clone(),
            before_folders.clone(),
            before_placeables.clone(),
        )
    } else {
        (HashSet::new(), HashSet::new(), HashSet::new())
    };
    for (entity, placeable, pose, visibility) in &queries.placeable_poses {
        if visibility.get() && covers(placeable.world_center(pose)) {
            placeables.insert(entity);
        }
    }
    if stores.morph.is_displacing() {
        let covered = stores.morph.shown().filter(|(_, place)| covers(*place));
        images.extend(covered.map(|(image_id, _)| image_id));
    } else {
        for (billboard, transform, visibility) in &queries.billboards {
            let full_size = stores
                .loading
                .loaded_point(billboard.image_id)
                .is_some_and(|point| point.scale >= 1.0);
            if *visibility != Visibility::Hidden && full_size && covers(transform.translation()) {
                images.insert(billboard.image_id);
            }
        }
    }
    if let Some(atlas) = stores.base_atlas.as_deref() {
        for (image_id, position) in atlas.iter_visible_full_size_points() {
            if covers(position) {
                images.insert(image_id);
            }
        }
    }
    for folder in stores
        .scene
        .folders
        .folders
        .iter()
        .filter(|folder| folder.visible)
    {
        let center = stores
            .simulation
            .as_deref()
            .and_then(|sim| sim.folder_position(&stores.scene, &folder.key))
            .unwrap_or(folder.center);
        let covered = if folder.open {
            (0..8).all(|corner| {
                let sign = Vec3::new(
                    if corner & 1 == 0 { -1.0 } else { 1.0 },
                    if corner & 2 == 0 { -1.0 } else { 1.0 },
                    if corner & 4 == 0 { -1.0 } else { 1.0 },
                );
                covers(center + folder.size * 0.5 * sign)
            })
        } else {
            covers(center)
        };
        if covered {
            folders.insert(folder.key.clone());
        }
    }
    selection.selected = images;
    selection.folders = folders;
    selection.placeables = placeables;
}

/// Writes a manually placed position into the billboard entity and every
/// flat store that mirrors it, and remembers the image as out of every
/// folder until it is dropped.
fn place_item(
    transform: &mut Transform,
    image_id: usize,
    position: Vec3,
    pose: &DragPose,
    stores: &mut SelectionDragStores,
    base_chunk_aabbs: Option<&mut Query<&mut Aabb, With<BaseAtlasChunkEntity>>>,
) {
    pose.place(transform, position);
    move_point(image_id, position, stores, base_chunk_aabbs);
    stores
        .catalog_load_task
        .arrangement()
        .place(image_id, ManualPlacement::Loose(position));
}

/// Writes an image's new position into every flat store that mirrors it.
fn move_point(
    image_id: usize,
    position: Vec3,
    stores: &mut SelectionDragStores,
    base_chunk_aabbs: Option<&mut Query<&mut Aabb, With<BaseAtlasChunkEntity>>>,
) {
    stores.loading.update_loaded_position(image_id, position);
    stores.cloud.set_point_position(image_id, position);
    if let Some(atlas) = stores.base_atlas.as_deref_mut() {
        atlas.set_position(image_id, position, base_chunk_aabbs);
    }
    stores.tiers.set_position(image_id, position);
    if let Some(point_index) = stores.index.get(image_id) {
        if let Some(point) = stores.scene.image_points.get_mut(point_index) {
            if point.image_id == image_id {
                point.position = position;
            }
        }
    }
}

/// Moves a folder by `delta` with everything in it: the folders nested in
/// it, their cubes, and every image of theirs the scene shows. The images
/// stay in their folders, so their placements are left alone.
fn shift_folder(
    index: usize,
    delta: Vec3,
    pose: &DragPose,
    stores: &mut SelectionDragStores,
    queries: &mut SelectionDragQueries,
) {
    if delta == Vec3::ZERO {
        return;
    }
    for image_id in stores.scene.folders.shift_subtree(index, delta) {
        let Some(point) = stores.loading.loaded_point(image_id).or_else(|| {
            let point_index = stores.index.get(image_id)?;
            stores
                .scene
                .image_points
                .get(point_index)
                .filter(|point| point.image_id == image_id)
        }) else {
            // Hidden in a closed folder: nothing shows to move.
            continue;
        };
        let position = point.position + delta;
        if let Some(entity) = stores.loading.loaded_entity(image_id) {
            if let Ok((_, mut transform)) = queries.billboard_transforms.get_mut(entity) {
                pose.place(&mut transform, position);
            }
        }
        move_point(
            image_id,
            position,
            stores,
            Some(&mut queries.base_chunk_aabbs),
        );
    }
    let folders = &stores.scene.folders;
    for (mut transform, mut shell) in &mut queries.shells {
        let Some(folder) = folders.index_of(shell.key()) else {
            continue;
        };
        if folders.is_within(folder, index) {
            shell.place_at(&mut transform, folders.folders[folder].center);
        }
    }
}

/// Snaps dropped placeables (such as popped-out Discover billboards) onto the
/// same layout lattice as catalog billboards without touching catalog
/// arrangement persistence.
fn snap_placeables_to_grid(
    placeables: &HashSet<Entity>,
    billboard_world_size: f32,
    transforms: &mut PlaceableTransforms,
) {
    let cell = Vec3::splat(billboard_world_size);
    for &entity in placeables {
        let Ok((mut transform, _)) = transforms.get_mut(entity) else {
            continue;
        };
        let snapped = snap_position_to_grid(transform.translation, cell);
        if snapped != transform.translation {
            transform.translation = snapped;
        }
    }
}

/// Snaps the dropped billboards onto the nearest point of the layout grid
/// when a free drag is released with "Snap drag to grid" enabled. A cell is
/// one cube, so any two separately dropped items sit flush, exactly as far
/// apart as neighbours in the layout.
fn snap_images_to_grid(
    images: &HashSet<usize>,
    stores: &mut SelectionDragStores,
    queries: &mut SelectionDragQueries,
    facing_axis: BillboardFacingAxis,
) {
    let Ok((_, _, camera_transform)) = queries.camera.single() else {
        return;
    };
    let pose = DragPose::of(camera_transform, facing_axis);
    let cell = Vec3::splat(stores.scene.billboard_world_size);

    for (billboard, mut transform) in &mut queries.billboard_transforms {
        if !images.contains(&billboard.image_id) {
            continue;
        }
        let snapped = snap_position_to_grid(transform.translation, cell);
        if snapped == transform.translation {
            continue;
        }
        place_item(
            &mut transform,
            billboard.image_id,
            snapped,
            &pose,
            stores,
            Some(&mut queries.base_chunk_aabbs),
        );
    }
    for &image_id in images {
        if stores.loading.loaded_entity(image_id).is_some() {
            continue;
        }
        let Some(current) = stores
            .index
            .get(image_id)
            .and_then(|idx| stores.scene.image_points.get(idx))
            .filter(|point| point.image_id == image_id)
            .map(|point| point.position)
        else {
            continue;
        };
        let snapped = snap_position_to_grid(current, cell);
        if snapped.distance_squared(current) <= f32::EPSILON {
            continue;
        }
        move_point(
            image_id,
            snapped,
            stores,
            Some(&mut queries.base_chunk_aabbs),
        );
        stores
            .catalog_load_task
            .arrangement()
            .place(image_id, ManualPlacement::Loose(snapped));
    }
}

/// Nearest lattice point of the grid with a `cell`-sized cell per axis.
fn snap_position_to_grid(position: Vec3, cell: Vec3) -> Vec3 {
    if cell.min_element() <= f32::EPSILON {
        return position;
    }
    (position / cell).round() * cell
}

/// Target offset of a gizmo axis drag: the raw cursor-derived offset or,
/// with grid snapping, the offset that lands the gizmo origin's coordinate
/// on the layout grid — so an item stepped along an axis sits exactly one
/// layout neighbour away from any other grid-placed item.
fn axis_drag_offset(raw_offset: f32, origin_coordinate: f32, snap_cell: Option<f32>) -> f32 {
    match snap_cell {
        Some(cell) if cell > f32::EPSILON => {
            ((origin_coordinate + raw_offset) / cell).round() * cell - origin_coordinate
        }
        _ => raw_offset,
    }
}

/// Parameter `s` of the point on the line `origin + s * axis` closest to
/// the cursor ray (`axis` and `ray_direction` unit length); `None` when the
/// axis is (nearly) parallel to the ray and every point is equally close.
fn closest_axis_parameter(
    origin: Vec3,
    axis: Vec3,
    ray_origin: Vec3,
    ray_direction: Vec3,
) -> Option<f32> {
    let to_origin = origin - ray_origin;
    let alignment = axis.dot(ray_direction);
    let denominator = 1.0 - alignment * alignment;
    if denominator <= 1.0e-5 {
        return None;
    }
    let along_axis = axis.dot(to_origin);
    let along_ray = ray_direction.dot(to_origin);
    Some((alignment * along_ray - along_axis) / denominator)
}

/// Which arrow (index into [`WORLD_AXES`]) of the translate gizmo the cursor
/// ray grabs, if any: the ray must pass within the grab radius of an arrow's
/// segment; the closest approach wins.
fn hit_translate_gizmo_axis(
    origin: Vec3,
    scale: f32,
    ray_origin: Vec3,
    ray_direction: Vec3,
) -> Option<usize> {
    let grab_radius = scale * TRANSLATE_GIZMO_GRAB_RADIUS;
    let arrow_length = scale * TRANSLATE_GIZMO_ARROW_LENGTH;
    let mut best: Option<(usize, f32)> = None;
    for (axis_index, axis) in WORLD_AXES.iter().enumerate() {
        let Some(parameter) = closest_axis_parameter(origin, *axis, ray_origin, ray_direction)
        else {
            continue;
        };
        let arrow_point = origin + *axis * parameter.clamp(0.0, arrow_length);
        let to_point = arrow_point - ray_origin;
        let along_ray = to_point.dot(ray_direction).max(0.0);
        let distance = (to_point - ray_direction * along_ray).length();
        if distance <= grab_radius && best.is_none_or(|(_, best_distance)| distance < best_distance)
        {
            best = Some((axis_index, distance));
        }
    }
    best.map(|(axis_index, _)| axis_index)
}

type GizmoCameraQuery<'w, 's> = Query<
    'w,
    's,
    (&'static Transform, &'static Projection),
    (
        With<FlyCamera>,
        Without<TranslateGizmoRoot>,
        Without<TranslateGizmoCamera>,
    ),
>;
type GizmoBillboardQuery<'w, 's> = Query<
    'w,
    's,
    (&'static MediaBillboard, &'static Transform),
    (
        Without<TranslateGizmoRoot>,
        Without<TranslateGizmoCamera>,
        Without<FlyCamera>,
    ),
>;
/// Placeables have no parent, so their `Transform` is where they are now,
/// not where they were last frame.
type GizmoPlaceableQuery<'w, 's> = Query<
    'w,
    's,
    (&'static Placeable, &'static Transform),
    (
        Without<TranslateGizmoRoot>,
        Without<TranslateGizmoCamera>,
        Without<FlyCamera>,
    ),
>;
type GizmoRootQuery<'w, 's> = Query<
    'w,
    's,
    &'static mut Transform,
    (With<TranslateGizmoRoot>, Without<TranslateGizmoCamera>),
>;
type GizmoOverlayCameraQuery<'w, 's> = Query<
    'w,
    's,
    (&'static mut Transform, &'static mut Projection),
    (
        With<TranslateGizmoCamera>,
        Without<TranslateGizmoRoot>,
        Without<FlyCamera>,
    ),
>;

/// Keeps the translate gizmo attached to the selection: spawned while any
/// selected billboard is loaded, positioned at the selection's centroid, and
/// scaled with camera distance for a constant on-screen size. Despawned when
/// the selection empties (including on projection reloads, which reset
/// [`SelectionState`]). Also owns the overlay camera that renders the gizmo
/// layer into the scene render target on top of the scene, keeping its pose
/// and projection locked to the fly camera's.
#[allow(clippy::too_many_arguments)]
pub fn sync_translate_gizmo(
    mut commands: Commands,
    selection: Res<SelectionState>,
    scene: Res<ExplorerScene>,
    mut gizmo: ResMut<TranslateGizmo>,
    render_target: Res<SceneRenderTarget>,
    morph: Res<ImageMorph>,
    simulation: Option<Res<crate::scenery::Simulation>>,
    camera_query: GizmoCameraQuery,
    billboards: GizmoBillboardQuery,
    placeables: GizmoPlaceableQuery,
    mut roots: GizmoRootQuery,
    mut overlay_cameras: GizmoOverlayCameraQuery,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let mut centroid_sum = Vec3::ZERO;
    let mut selected_count = 0;
    if !selection.selected.is_empty() {
        for (billboard, transform) in &billboards {
            if selection.selected.contains(&billboard.image_id) {
                centroid_sum += transform.translation;
                selected_count += 1;
            }
        }
    }
    for folder in &selection.folders {
        if let Some(folder) = scene.folders.get(folder).filter(|folder| folder.visible) {
            centroid_sum += simulation
                .as_deref()
                .and_then(|sim| sim.folder_position(&scene, &folder.key))
                .unwrap_or(folder.center);
            selected_count += 1;
        }
    }
    for &entity in &selection.placeables {
        if let Ok((placeable, transform)) = placeables.get(entity) {
            centroid_sum += placeable.world_center(&GlobalTransform::from(*transform));
            selected_count += 1;
        }
    }
    // Arrows only show where pulling one moves something.
    if selected_count == 0
        || selection.is_held_by(&morph)
        || selection.held_by_physics(simulation.as_deref())
    {
        if let Some(root) = gizmo.root.take() {
            commands.entity(root).despawn();
        }
        if let Some(camera) = gizmo.camera.take() {
            commands.entity(camera).despawn();
        }
        return;
    }
    let Ok((camera_transform, camera_projection)) = camera_query.single() else {
        return;
    };

    let origin = centroid_sum / selected_count as f32;
    let scale = (camera_transform.translation.distance(origin) * TRANSLATE_GIZMO_SCREEN_FACTOR)
        .max(f32::EPSILON);
    gizmo.origin = origin;
    gizmo.scale = scale;

    if let Some(root) = gizmo.root {
        // The root spawned via commands last frame may not be queryable for
        // one frame; skip the update rather than spawning a duplicate.
        if let Ok(mut transform) = roots.get_mut(root) {
            transform.translation = origin;
            transform.scale = Vec3::splat(scale);
        }
    } else {
        gizmo.root = Some(spawn_translate_gizmo(
            &mut commands,
            &mut meshes,
            &mut materials,
            origin,
            scale,
        ));
    }

    if let Some(camera) = gizmo.camera {
        if let Ok((mut transform, mut projection)) = overlay_cameras.get_mut(camera) {
            *transform = *camera_transform;
            // Only the far plane of the fly camera's projection ever changes
            // (scene reloads); the aspect ratio tracks the shared render
            // target automatically on both cameras.
            if let (Projection::Perspective(fly), Projection::Perspective(overlay)) =
                (camera_projection, &mut *projection)
            {
                if overlay.far != fly.far || overlay.fov != fly.fov || overlay.near != fly.near {
                    overlay.far = fly.far;
                    overlay.fov = fly.fov;
                    overlay.near = fly.near;
                }
            }
        }
    } else {
        gizmo.camera = Some(spawn_translate_gizmo_camera(
            &mut commands,
            render_target.image.clone(),
            *camera_transform,
            camera_projection.clone(),
        ));
    }
}

/// Spawns the overlay camera: same pose and projection as the fly camera,
/// rendering only the gizmo's layer into the scene render target after the
/// main camera, with its own depth buffer and no clear — so the gizmo draws
/// on top of everything the scene already drew.
fn spawn_translate_gizmo_camera(
    commands: &mut Commands,
    render_target_image: Handle<Image>,
    camera_transform: Transform,
    projection: Projection,
) -> Entity {
    commands
        .spawn((
            Camera3d::default(),
            Camera {
                order: -1,
                clear_color: ClearColorConfig::None,
                ..default()
            },
            RenderTarget::Image(render_target_image.into()),
            projection,
            Msaa::Off,
            camera_transform,
            RenderLayers::layer(TRANSLATE_GIZMO_RENDER_LAYER),
            TranslateGizmoCamera,
            Name::new("translate gizmo overlay camera"),
        ))
        .id()
}

/// Spawns the translate gizmo: three unit-length world-axis arrows (shaft
/// plus cone head) under one root that carries the world position and the
/// distance-dependent scale.
fn spawn_translate_gizmo(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    origin: Vec3,
    scale: f32,
) -> Entity {
    let shaft_mesh = meshes.add(Cuboid::new(
        TRANSLATE_GIZMO_SHAFT_THICKNESS,
        TRANSLATE_GIZMO_SHAFT_LENGTH,
        TRANSLATE_GIZMO_SHAFT_THICKNESS,
    ));
    let head_mesh = meshes.add(Cone {
        radius: TRANSLATE_GIZMO_HEAD_RADIUS,
        height: TRANSLATE_GIZMO_HEAD_LENGTH,
    });
    // Arrows are authored pointing +Y, then rotated onto their world axis.
    let axis_rotations = [
        Quat::from_rotation_z(-FRAC_PI_2),
        Quat::IDENTITY,
        Quat::from_rotation_x(FRAC_PI_2),
    ];

    commands
        .spawn((
            Transform {
                translation: origin,
                scale: Vec3::splat(scale),
                ..default()
            },
            Visibility::default(),
            TranslateGizmoRoot,
            Name::new("translate gizmo"),
        ))
        .with_children(|root| {
            for (axis_index, rotation) in axis_rotations.into_iter().enumerate() {
                let material = materials.add(StandardMaterial {
                    base_color: TRANSLATE_GIZMO_AXIS_COLORS[axis_index],
                    unlit: true,
                    ..default()
                });
                root.spawn((
                    Transform::from_rotation(rotation),
                    Visibility::default(),
                    Name::new(format!(
                        "translate gizmo {} arrow",
                        ['x', 'y', 'z'][axis_index]
                    )),
                ))
                .with_children(|arrow| {
                    // `RenderLayers` does not inherit, so every mesh entity
                    // carries the overlay layer itself.
                    arrow.spawn((
                        Mesh3d(shaft_mesh.clone()),
                        MeshMaterial3d(material.clone()),
                        Transform::from_xyz(0.0, TRANSLATE_GIZMO_SHAFT_LENGTH * 0.5, 0.0),
                        RenderLayers::layer(TRANSLATE_GIZMO_RENDER_LAYER),
                    ));
                    arrow.spawn((
                        Mesh3d(head_mesh.clone()),
                        MeshMaterial3d(material),
                        Transform::from_xyz(
                            0.0,
                            TRANSLATE_GIZMO_SHAFT_LENGTH + TRANSLATE_GIZMO_HEAD_LENGTH * 0.5,
                            0.0,
                        ),
                        RenderLayers::layer(TRANSLATE_GIZMO_RENDER_LAYER),
                    ));
                });
            }
        })
        .id()
}

/// This frame's rigid rotation of the dragged selection around the player:
/// the delta between the total arcs from the drag anchor to the current and
/// previous cursor rays. It still carries the previous ray exactly onto the
/// current one (1:1 cursor sync, no sensitivity constant, immune to FOV,
/// window size, and render-target scale), but because the per-frame deltas
/// telescope to `from_rotation_arc(anchor, current)`, the accumulated
/// rotation is path-independent and twist-free — raw frame-to-frame arcs
/// pick up roll along curved cursor paths, which orbited off-center items
/// around the grabbed one on diagonal drags. A pure rotation, so every
/// item's depth is preserved exactly.
fn cursor_drag_rotation(
    anchor_direction: Vec3,
    previous_direction: Vec3,
    current_direction: Vec3,
) -> Quat {
    Quat::from_rotation_arc(anchor_direction, current_direction)
        * Quat::from_rotation_arc(anchor_direction, previous_direction).inverse()
}

/// Rescales a camera-relative offset's length by `distance_scale` for the
/// scroll-wheel distance control. The depth never drops below `min_distance`
/// — and an item already inside it only holds or grows — so the selection
/// cannot be scrolled into the player.
fn scale_offset_depth(offset: Vec3, distance_scale: f32, min_distance: f32) -> Vec3 {
    if distance_scale == 1.0 {
        return offset;
    }
    let depth = offset.length();
    if depth <= f32::EPSILON {
        return offset;
    }
    let scaled_depth = (depth * distance_scale).max(min_distance.min(depth));
    offset * (scaled_depth / depth)
}

/// A cursor ray landing on a billboard.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BillboardHit {
    pub image_id: usize,
    /// World distance from the ray origin, for occlusion against other
    /// hit-testable geometry.
    pub distance: f32,
}

/// Nearest visible billboard (image or video) whose picture is under the
/// cursor ray. The see-through letterbox padding around a picture is not
/// part of it, so it neither takes the pointer nor shields what lies behind.
pub(crate) fn nearest_billboard_hit(
    ray_origin: Vec3,
    ray_direction: Vec3,
    billboard_size: f32,
    billboards: &Query<(&MediaBillboard, &GlobalTransform, &Visibility)>,
) -> Option<BillboardHit> {
    billboards
        .iter()
        .filter(|(_, _, visibility)| **visibility != Visibility::Hidden)
        .filter_map(|(billboard, transform, _)| {
            let half_extents = billboard.content_half_extents(billboard_size);
            let (distance, _) = ray_rect_hit(ray_origin, ray_direction, transform, half_extents)?;
            Some(BillboardHit {
                image_id: billboard.image_id,
                distance,
            })
        })
        .min_by(|left, right| left.distance.total_cmp(&right.distance))
}

/// As [`nearest_billboard_hit`], but among all items while a morph shows them,
/// loaded or not.
pub(crate) fn nearest_picture_hit(
    ray_origin: Vec3,
    ray_direction: Vec3,
    billboard_size: f32,
    billboards: &Query<(&MediaBillboard, &GlobalTransform, &Visibility)>,
    morph: &ImageMorph,
) -> Option<BillboardHit> {
    // A loaded one may have grown past its place in the morph.
    let loaded = nearest_billboard_hit(ray_origin, ray_direction, billboard_size, billboards);
    let morphed = morph.nearest_hit(ray_origin, ray_direction);
    [loaded, morphed]
        .into_iter()
        .flatten()
        .min_by(|left, right| left.distance.total_cmp(&right.distance))
}

/// World-space cursor ray through `camera_pose`. Hit tests pass the camera's
/// propagated `GlobalTransform` so the ray lives in the same (one frame
/// lagged) space as the billboards' own global transforms; the drag anchor
/// instead passes a pose built from the camera's fresh `Transform`, because
/// anchoring to the lagged pose made the selection visibly stutter one frame
/// behind any view movement during a drag.
pub(crate) fn cursor_world_ray(
    window: &Window,
    camera: &Camera,
    camera_pose: &GlobalTransform,
    render_resolution: &RenderResolutionSettings,
) -> Option<(Vec3, Vec3)> {
    let cursor = window.cursor_position()?;
    cursor_world_ray_at(window, cursor, camera, camera_pose, render_resolution)
}

pub(crate) fn cursor_world_ray_at(
    window: &Window,
    logical_position: Vec2,
    camera: &Camera,
    camera_pose: &GlobalTransform,
    render_resolution: &RenderResolutionSettings,
) -> Option<(Vec3, Vec3)> {
    let (_, ray) = GesturePointer {
        window,
        logical_position,
    }
    .world_ray(camera, camera_pose, render_resolution)?;
    Some((ray.origin, *ray.direction))
}

/// A gesture's cursor sample in logical window pixels. Box selection uses
/// it directly, while ray and gizmo calculations use render-target pixels.
struct GesturePointer<'a> {
    window: &'a Window,
    logical_position: Vec2,
}

impl<'a> GesturePointer<'a> {
    fn at(window: &'a Window) -> Option<Self> {
        Some(Self {
            window,
            logical_position: window.cursor_position()?,
        })
    }

    fn render_position(&self, resolution: &RenderResolutionSettings) -> Option<Vec2> {
        cursor_to_render_target_position(
            self.window,
            self.logical_position,
            resolution.target_size(self.window.resolution.physical_size()),
        )
    }

    /// The ray and the render-target position it came from.
    fn world_ray(
        &self,
        camera: &Camera,
        camera_pose: &GlobalTransform,
        resolution: &RenderResolutionSettings,
    ) -> Option<(Vec2, Ray3d)> {
        let position = self.render_position(resolution)?;
        let ray = camera.viewport_to_world(camera_pose, position).ok()?;
        Some((position, ray))
    }
}

/// On-screen direction (render-target pixels, unit length) of `axis` seen
/// from the camera at `anchor`, and how many world units one pixel of cursor
/// travel along it is worth. `None` when the axis projects to almost nothing
/// on screen — pointing (nearly) straight at or away from the viewer — where
/// no meaningful drag direction exists.
fn axis_screen_mapping(
    camera: &Camera,
    camera_pose: &GlobalTransform,
    anchor: Vec3,
    axis: Vec3,
    probe_length: f32,
) -> Option<(Vec2, f32)> {
    let anchor_screen = camera.world_to_viewport(camera_pose, anchor).ok()?;
    let probe_screen = camera
        .world_to_viewport(camera_pose, anchor + axis * probe_length)
        .ok()?;
    let screen_step = probe_screen - anchor_screen;
    let screen_length = screen_step.length();
    if screen_length < TRANSLATE_GIZMO_MIN_SCREEN_LENGTH {
        return None;
    }
    Some((screen_step / screen_length, probe_length / screen_length))
}

/// Keeps one highlight quad parented under every selected, loaded billboard
/// and every selected placeable: spawns quads for newly selected or freshly
/// (re)loaded billboards, drops them on deselection, and forgets entries
/// whose quad died with an evicted billboard so a later reload gets its
/// highlight back. A highlight follows changes to the picture or placeable
/// bounds.
#[allow(clippy::too_many_arguments)]
pub fn sync_selection_highlights(
    mut commands: Commands,
    selection: Res<SelectionState>,
    billboard_size: Res<BillboardWorldSize>,
    mut highlights: ResMut<SelectionHighlights>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    billboards: Query<(Entity, &MediaBillboard)>,
    placeables: Query<&Placeable>,
    live_highlights: Query<(), With<SelectionHighlight>>,
    mut highlight_transforms: Query<&mut Transform, With<SelectionHighlight>>,
) {
    sync_placeable_highlights(
        &mut commands,
        &selection,
        &mut highlights,
        &mut meshes,
        &mut materials,
        &placeables,
        &live_highlights,
        &mut highlight_transforms,
    );
    if selection.selected.is_empty() && highlights.by_image_id.is_empty() {
        return;
    }

    highlights
        .by_image_id
        .retain(|_, entity| live_highlights.get(*entity).is_ok());

    let deselected: Vec<usize> = highlights
        .by_image_id
        .keys()
        .filter(|image_id| !selection.selected.contains(image_id))
        .copied()
        .collect();
    for image_id in deselected {
        if let Some(entity) = highlights.by_image_id.remove(&image_id) {
            commands.entity(entity).despawn();
        }
    }

    if selection.selected.is_empty() {
        return;
    }
    for (entity, billboard) in &billboards {
        if !selection.selected.contains(&billboard.image_id) {
            continue;
        }
        // Rims the picture, not the letterboxed square: the see-through
        // padding is not part of what was selected.
        let size = billboard.content_half_extents(billboard_size.0) * 2.0
            + Vec2::splat(billboard_size.0 * HIGHLIGHT_RIM_FRACTION);
        let pose =
            Transform::from_xyz(0.0, 0.0, -billboard_size.0 * HIGHLIGHT_BEHIND_OFFSET_FACTOR)
                .with_scale(size.extend(1.0));
        if let Some(&highlight) = highlights.by_image_id.get(&billboard.image_id) {
            if let Ok(mut transform) = highlight_transforms.get_mut(highlight) {
                transform.set_if_neq(pose);
            }
            continue;
        }
        let (mesh, material) = highlights.shared_assets(&mut meshes, &mut materials);
        let highlight = commands
            .spawn((
                Mesh3d(mesh),
                MeshMaterial3d(material),
                pose,
                SelectionHighlight,
                ChildOf(entity),
                Name::new("selection highlight"),
            ))
            .id();
        highlights.by_image_id.insert(billboard.image_id, highlight);
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_placeable_highlights(
    commands: &mut Commands,
    selection: &SelectionState,
    highlights: &mut SelectionHighlights,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    placeables: &Query<&Placeable>,
    live_highlights: &Query<(), With<SelectionHighlight>>,
    highlight_transforms: &mut Query<&mut Transform, With<SelectionHighlight>>,
) {
    if selection.placeables.is_empty() && highlights.by_placeable.is_empty() {
        return;
    }
    highlights
        .by_placeable
        .retain(|_, highlight| live_highlights.contains(*highlight));
    let deselected: Vec<Entity> = highlights
        .by_placeable
        .keys()
        .filter(|entity| !selection.placeables.contains(entity))
        .copied()
        .collect();
    for entity in deselected {
        if let Some(highlight) = highlights.by_placeable.remove(&entity) {
            commands.entity(highlight).despawn();
        }
    }
    for &entity in &selection.placeables {
        let Ok(placeable) = placeables.get(entity) else {
            continue;
        };
        let pose = placeable_highlight_pose(placeable);
        if let Some(&highlight) = highlights.by_placeable.get(&entity) {
            if let Ok(mut transform) = highlight_transforms.get_mut(highlight) {
                transform.set_if_neq(pose);
            }
            continue;
        }
        let (mesh, material) = highlights.shared_assets(meshes, materials);
        let highlight = commands
            .spawn((
                Mesh3d(mesh),
                MeshMaterial3d(material),
                pose,
                SelectionHighlight,
                ChildOf(entity),
                Name::new("selection highlight"),
            ))
            .id();
        highlights.by_placeable.insert(entity, highlight);
    }
}

/// A placeable's highlight: its bounds grown by the rim, just behind it.
fn placeable_highlight_pose(placeable: &Placeable) -> Transform {
    let size = placeable.bounds.size() + Vec2::splat(PLACEABLE_HIGHLIGHT_RIM);
    Transform::from_translation(placeable.bounds.center().extend(-PLACEABLE_HIGHLIGHT_DEPTH))
        .with_scale(size.extend(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_drag_rotation_keeps_grabbed_item_under_cursor() {
        // An item sitting on the previous cursor ray lands exactly on the
        // current one, at unchanged depth — the 1:1 sync guarantee — even
        // when the drag anchor lies elsewhere.
        let anchor = Vec3::NEG_Z;
        let previous = Vec3::new(0.1, -0.05, -1.0).normalize();
        let current = Vec3::new(-0.2, 0.15, -1.0).normalize();
        let grabbed = previous * 12.5;

        let moved = cursor_drag_rotation(anchor, previous, current) * grabbed;

        assert!(moved.normalize().dot(current) > 0.9999);
        assert!((moved.length() - grabbed.length()).abs() < 0.0001);
    }

    #[test]
    fn cursor_drag_rotation_preserves_depth_and_relative_spacing() {
        // Rigid rotation: every item keeps its distance from the player and
        // from each other, so a dragged group can never stack.
        let anchor = Vec3::NEG_Z;
        let current = Vec3::new(0.3, 0.2, -1.0).normalize();
        let rotation = cursor_drag_rotation(anchor, anchor, current);
        let first = Vec3::new(0.0, 0.0, -10.0);
        let second = Vec3::new(2.0, 1.0, -9.0);

        assert!(((rotation * first).length() - first.length()).abs() < 0.0001);
        let separation = first.distance(second);
        assert!(((rotation * first).distance(rotation * second) - separation).abs() < 0.0001);
    }

    fn selection_of(ids: &[usize]) -> SelectionState {
        SelectionState {
            selected: ids.iter().copied().collect(),
            ..default()
        }
    }

    fn click(selection: &mut SelectionState, image_id: usize, extend: bool) {
        let release = selection.press_billboard(image_id, extend);
        selection.release_click(
            Grabbed::Billboard { image_id, release },
            &mut FolderViewState::default(),
            0.0,
        );
    }

    fn click_placeable(selection: &mut SelectionState, entity: Entity, extend: bool) {
        let release = selection.press_placeable(entity, extend);
        selection.release_click(
            Grabbed::Placeable {
                entity,
                grab_local: Vec2::ZERO,
                release,
            },
            &mut FolderViewState::default(),
            0.0,
        );
    }

    #[test]
    fn placeables_select_as_pictures_do_and_share_the_selection() {
        let window = Entity::from_raw_u32(7).unwrap();
        let other = Entity::from_raw_u32(8).unwrap();
        let mut selection = selection_of(&[1]);
        click_placeable(&mut selection, window, false);
        assert!(
            selected_ids(&selection).is_empty(),
            "a plain click replaces"
        );
        assert!(selection.is_placeable_selected(window));

        click(&mut selection, 2, true);
        click_placeable(&mut selection, other, true);
        assert_eq!(selected_ids(&selection), [2]);
        assert!(selection.is_placeable_selected(window) && selection.is_placeable_selected(other));

        click_placeable(&mut selection, window, false);
        assert!(
            !selection.is_placeable_selected(window),
            "a click deselects"
        );
        assert!(selection.is_placeable_selected(other));

        selection.press_empty(false);
        assert!(selection.is_empty());
    }

    #[test]
    fn a_placeable_is_grabbed_by_its_grab_area_and_bounded_by_its_bounds() {
        let placeable = Placeable {
            grab: Rect::from_center_size(Vec2::ZERO, Vec2::new(2.0, 0.5)),
            bounds: Rect::new(-3.0, -0.25, 3.0, 4.0),
        };
        let pose = GlobalTransform::from_translation(Vec3::new(10.0, 0.0, 0.0));
        assert_eq!(placeable.world_center(&pose), Vec3::new(10.0, 1.875, 0.0));
        let corners = placeable.world_corners(&pose);
        assert!(corners.contains(&Vec3::new(7.0, -0.25, 0.0)));
        assert!(corners.contains(&Vec3::new(13.0, 4.0, 0.0)));
        let highlight = placeable_highlight_pose(&placeable);
        assert!(highlight.translation.z < 0.0, "the highlight sits behind");
        assert!(highlight.scale.x > placeable.bounds.width());
    }

    fn selected_ids(selection: &SelectionState) -> Vec<usize> {
        let mut ids: Vec<usize> = selection.selected.iter().copied().collect();
        ids.sort_unstable();
        ids
    }

    #[test]
    fn a_morph_holds_images_and_folders_but_not_placeables() {
        let points = crate::image_morph::tests::scattered(1);
        let morph = ImageMorph::displacing(&points, Transform::IDENTITY);
        let mut selection = SelectionState::default();
        assert!(!selection.is_held_by(&morph));
        selection.placeables.insert(Entity::PLACEHOLDER);
        assert!(!selection.is_held_by(&morph));
        selection.selected.insert(1);
        assert!(selection.is_held_by(&morph));
        assert!(!selection.is_held_by(&ImageMorph::default()));
    }

    /// Scrolling while an item is held moves it, unless a morph holds it.
    #[test]
    fn nothing_drags_an_item_out_of_a_morph() {
        let mut point = crate::image_morph::tests::scattered(1).remove(0);
        point.position = Vec3::NEG_Z * 50.0;
        let points = vec![point.clone()];
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_message::<MouseMotion>()
            .add_message::<MouseWheel>()
            .add_message::<PlaceableMoved>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<spatial_viewer_ui::ControlBindings>()
            .init_resource::<spatial_viewer_ui::ControlInputState>()
            .init_resource::<spatial_viewer_ui::TypingFocus>()
            .init_resource::<Assets<Image>>()
            .init_resource::<PauseMenuState>()
            .init_resource::<UiInputCapture>()
            .init_resource::<RenderResolutionSettings>()
            .insert_resource(BillboardFacingSettings {
                axis: BillboardFacingAxis::All,
            })
            .insert_resource(BillboardControls {
                grow_on_hover: false,
                score_strength: 0.0,
                ..BillboardControls::new(1, 0)
            })
            .init_resource::<TranslateGizmo>()
            .init_resource::<FolderHandles>()
            .init_resource::<SelectionBox>()
            .init_resource::<SelectionState>()
            .insert_resource(crate::tests::test_scene())
            .insert_resource(ImagePointIndex::new(&points))
            .insert_resource(ImageLoadingState::new(Vec::new(), 1 << 30, 1, 0))
            .init_resource::<PointCloud>()
            .insert_resource(NavigationTargets::from_positions([]))
            .init_resource::<CatalogLoadTask>()
            .init_resource::<FolderViewState>()
            .init_resource::<ImageMorph>()
            .init_resource::<BillboardTierStore>()
            .add_systems(Update, handle_selection_and_drag);
        app.world_mut().spawn((
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.002,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            },
            Camera::default(),
            Transform::IDENTITY,
        ));
        app.world_mut()
            .resource_mut::<ExplorerScene>()
            .image_points
            .clone_from(&points);
        let (billboard, _) = crate::image_loading::make_test_resident(app.world_mut(), point);
        let select = app
            .world()
            .resource::<spatial_viewer_ui::ControlBindings>()
            .chords(Action::Select)
            .find_map(|chord| match chord.input {
                spatial_viewer_ui::Input::Mouse(button) => Some(button),
                _ => None,
            })
            .expect("a mouse button selects");
        let mut buttons = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
        buttons.press(select);
        buttons.clear();

        let mut moved_with = |morph: ImageMorph| {
            let before = app.world().get::<Transform>(billboard).unwrap().translation;
            app.insert_resource(morph);
            let mut selection = app.world_mut().resource_mut::<SelectionState>();
            selection.selected.insert(1);
            selection.press = Some(PressState::new(PressKind::Item {
                grabbed: Grabbed::Billboard {
                    image_id: 1,
                    release: ClickRelease::Deselect,
                },
                pressed_at_seconds: 0.0,
                accumulated_motion: 0.0,
                dragging: true,
                drag_anchor_direction: Vec3::NEG_Z,
                last_cursor_direction: Vec3::NEG_Z,
                last_camera_position: Vec3::ZERO,
                last_camera_rotation: Quat::IDENTITY,
                last_pointer_logical: None,
                was_look_dragging: false,
            }));
            app.world_mut().write_message(MouseWheel {
                unit: bevy::input::mouse::MouseScrollUnit::Line,
                x: 0.0,
                y: 1.0,
                window: Entity::PLACEHOLDER,
            });
            app.update();
            app.world().get::<Transform>(billboard).unwrap().translation != before
        };
        assert!(moved_with(ImageMorph::default()));
        let morph = ImageMorph::displacing(&points, Transform::IDENTITY);
        assert!(!moved_with(morph));
    }

    #[test]
    fn scrolling_while_holding_moves_placeable_identically_to_billboard() {
        let mut point = crate::image_morph::tests::scattered(1).remove(0);
        point.position = Vec3::new(0.0, 0.0, -20.0);
        let points = vec![point.clone()];
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_message::<MouseMotion>()
            .add_message::<MouseWheel>()
            .add_message::<PlaceableMoved>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<spatial_viewer_ui::ControlBindings>()
            .init_resource::<spatial_viewer_ui::ControlInputState>()
            .init_resource::<spatial_viewer_ui::TypingFocus>()
            .init_resource::<Assets<Image>>()
            .init_resource::<PauseMenuState>()
            .init_resource::<UiInputCapture>()
            .init_resource::<RenderResolutionSettings>()
            .insert_resource(BillboardFacingSettings {
                axis: BillboardFacingAxis::All,
            })
            .insert_resource(BillboardControls {
                grow_on_hover: false,
                score_strength: 0.0,
                ..BillboardControls::new(1, 0)
            })
            .init_resource::<TranslateGizmo>()
            .init_resource::<FolderHandles>()
            .init_resource::<SelectionBox>()
            .init_resource::<SelectionState>()
            .insert_resource(crate::tests::test_scene())
            .insert_resource(ImagePointIndex::new(&points))
            .insert_resource(ImageLoadingState::new(Vec::new(), 1 << 30, 1, 0))
            .init_resource::<PointCloud>()
            .insert_resource(NavigationTargets::from_positions([]))
            .init_resource::<CatalogLoadTask>()
            .init_resource::<FolderViewState>()
            .init_resource::<ImageMorph>()
            .insert_resource(spatial_viewer_ui::NavigationSettings::new(10.0, 10.0))
            .init_resource::<BillboardTierStore>()
            .add_systems(
                Update,
                (handle_selection_and_drag, crate::apply_fly_speed_wheel).chain(),
            );
        app.world_mut().spawn((
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.002,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            },
            Camera::default(),
            Transform::IDENTITY,
        ));
        app.world_mut()
            .resource_mut::<ExplorerScene>()
            .image_points
            .clone_from(&points);
        let (billboard, _) = crate::image_loading::make_test_resident(app.world_mut(), point);
        let start = Vec3::new(0.0, 0.0, -20.0);
        let placeable_bounds = Rect::from_center_size(Vec2::ZERO, Vec2::splat(4.68));
        let placeable = app
            .world_mut()
            .spawn((
                Placeable {
                    grab: placeable_bounds,
                    bounds: placeable_bounds,
                },
                Transform::from_translation(start),
                GlobalTransform::from_translation(start),
                InheritedVisibility::VISIBLE,
            ))
            .id();
        let select = app
            .world()
            .resource::<spatial_viewer_ui::ControlBindings>()
            .chords(Action::Select)
            .find_map(|chord| match chord.input {
                spatial_viewer_ui::Input::Mouse(button) => Some(button),
                _ => None,
            })
            .expect("a mouse button selects");

        // A scroll event that arrived while idle must not leak into a later hold.
        app.world_mut().write_message(MouseWheel {
            unit: bevy::input::mouse::MouseScrollUnit::Line,
            x: 0.0,
            y: 3.0,
            window: Entity::PLACEHOLDER,
        });
        app.update();

        // Hold the placeable with zero mouse motion and verify no stale scroll jumps it.
        {
            let mut buttons = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            buttons.press(select);
            buttons.clear();
            let mut selection = app.world_mut().resource_mut::<SelectionState>();
            selection.placeables.insert(placeable);
            selection.press = Some(PressState::new(PressKind::Item {
                grabbed: Grabbed::Placeable {
                    entity: placeable,
                    grab_local: Vec2::ZERO,
                    release: ClickRelease::Keep,
                },
                pressed_at_seconds: 0.0,
                accumulated_motion: 0.0,
                dragging: false,
                drag_anchor_direction: Vec3::NEG_Z,
                last_cursor_direction: Vec3::NEG_Z,
                last_camera_position: Vec3::ZERO,
                last_camera_rotation: Quat::IDENTITY,
                last_pointer_logical: None,
                was_look_dragging: false,
            }));
        }
        assert!(app.world().resource::<SelectionState>().holds_item());
        app.update();
        assert_eq!(
            app.world().get::<Transform>(placeable).unwrap().translation,
            start,
            "idle scroll before holding must not move the placeable"
        );

        // Scrolling while holding (still 0px mouse motion, dragging=false) adjusts
        // the placeable's distance immediately by DRAG_DISTANCE_SCROLL_FACTOR^y.
        app.world_mut().write_message(MouseWheel {
            unit: bevy::input::mouse::MouseScrollUnit::Line,
            x: 0.0,
            y: 2.0,
            window: Entity::PLACEHOLDER,
        });
        app.update();
        let placeable_after = app.world().get::<Transform>(placeable).unwrap().translation;

        // Repeat with the exact same starting pose and wheel tick on a normal billboard.
        {
            let mut selection = app.world_mut().resource_mut::<SelectionState>();
            selection.clear();
            selection.selected.insert(1);
            selection.press = Some(PressState::new(PressKind::Item {
                grabbed: Grabbed::Billboard {
                    image_id: 1,
                    release: ClickRelease::Keep,
                },
                pressed_at_seconds: 0.0,
                accumulated_motion: 0.0,
                dragging: false,
                drag_anchor_direction: Vec3::NEG_Z,
                last_cursor_direction: Vec3::NEG_Z,
                last_camera_position: Vec3::ZERO,
                last_camera_rotation: Quat::IDENTITY,
                last_pointer_logical: None,
                was_look_dragging: false,
            }));
        }
        app.world_mut().write_message(MouseWheel {
            unit: bevy::input::mouse::MouseScrollUnit::Line,
            x: 0.0,
            y: 2.0,
            window: Entity::PLACEHOLDER,
        });
        app.update();
        let billboard_after = app.world().get::<Transform>(billboard).unwrap().translation;

        let expected_z = -20.0 * DRAG_DISTANCE_SCROLL_FACTOR.powf(2.0);
        assert!(
            (placeable_after.z - expected_z).abs() < 1e-4,
            "placeable moved to {placeable_after:?}, expected z={expected_z}"
        );
        assert!(
            placeable_after.abs_diff_eq(billboard_after, 1e-4),
            "placeable {placeable_after:?} must move identically to billboard {billboard_after:?}"
        );

        // With snap-to-grid enabled, releasing a free drag snaps placeables onto
        // the same layout lattice as catalog billboards without touching catalog
        // arrangement history.
        {
            let mut controls = app.world_mut().resource_mut::<BillboardControls>();
            controls.snap_to_grid = true;
            let mut selection = app.world_mut().resource_mut::<SelectionState>();
            selection.clear();
            selection.placeables.insert(placeable);
            let mut press = PressState::new(PressKind::Item {
                grabbed: Grabbed::Placeable {
                    entity: placeable,
                    grab_local: Vec2::ZERO,
                    release: ClickRelease::Keep,
                },
                pressed_at_seconds: 0.0,
                accumulated_motion: 10.0,
                dragging: true,
                drag_anchor_direction: Vec3::NEG_Z,
                last_cursor_direction: Vec3::NEG_Z,
                last_camera_position: Vec3::ZERO,
                last_camera_rotation: Quat::IDENTITY,
                last_pointer_logical: None,
                was_look_dragging: false,
            });
            press.moved_any = true;
            selection.press = Some(press);
            app.world_mut()
                .get_mut::<Transform>(placeable)
                .unwrap()
                .translation = Vec3::new(3.0, 1.5, -10.0);
            let mut buttons = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            buttons.release(select);
        }
        app.update();
        let snapped = app.world().get::<Transform>(placeable).unwrap().translation;
        let expected_snap = snap_position_to_grid(
            Vec3::new(3.0, 1.5, -10.0),
            Vec3::splat(app.world().resource::<ExplorerScene>().billboard_world_size),
        );
        assert!(
            snapped.abs_diff_eq(expected_snap, 1e-4),
            "free-drag release with snap_to_grid must snap placeable: got {snapped:?}, expected {expected_snap:?}"
        );

        // Same-frame press + wheel tick on a Placeable must move it immediately
        // instead of discarding the wheel tick on the grab frame.
        {
            use bevy::camera::RenderTargetInfo;
            use bevy::window::WindowResolution;

            let mut window = Window {
                resolution: WindowResolution::new(800, 600),
                ..default()
            };
            window.set_cursor_position(Some(Vec2::new(400.0, 300.0)));
            app.world_mut().spawn((window, PrimaryWindow));
            let projection = Projection::Perspective(PerspectiveProjection::default());
            let mut cam_q = app
                .world_mut()
                .query_filtered::<&mut Camera, With<FlyCamera>>();
            let mut cam = cam_q.single_mut(app.world_mut()).unwrap();
            cam.computed.target_info = Some(RenderTargetInfo {
                physical_size: UVec2::new(800, 600),
                scale_factor: 1.0,
            });
            cam.computed.clip_from_view = projection.get_clip_from_view();
            let cam_entity = app
                .world_mut()
                .query_filtered::<Entity, With<FlyCamera>>()
                .single(app.world())
                .unwrap();
            app.world_mut()
                .entity_mut(cam_entity)
                .insert((projection, GlobalTransform::IDENTITY));
            app.world_mut().entity_mut(placeable).insert((
                Transform::from_xyz(0.0, 0.0, -10.0),
                GlobalTransform::from_xyz(0.0, 0.0, -10.0),
            ));
            app.world_mut().resource_mut::<SelectionState>().clear();
            app.world_mut()
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(select);
            app.world_mut().write_message(MouseWheel {
                unit: bevy::input::mouse::MouseScrollUnit::Line,
                x: 0.0,
                y: 1.0,
                window: Entity::PLACEHOLDER,
            });
        }
        let speed_before_grab = app
            .world()
            .resource::<spatial_viewer_ui::NavigationSettings>()
            .base_speed;
        app.update();
        let same_frame_z = app
            .world()
            .get::<Transform>(placeable)
            .unwrap()
            .translation
            .z;
        let expected_same_frame = -10.0 * DRAG_DISTANCE_SCROLL_FACTOR;
        assert!(
            (same_frame_z - expected_same_frame).abs() < 1e-4,
            "same-frame grab + wheel must adjust distance immediately: got z={same_frame_z}, expected {expected_same_frame}"
        );
        assert_eq!(
            app.world()
                .resource::<spatial_viewer_ui::NavigationSettings>()
                .base_speed,
            speed_before_grab,
            "same-frame grab + wheel must not alter fly speed"
        );

        // Same-frame empty-space press + wheel must NOT discard the wheel tick:
        // fly speed still updates.
        {
            let mut buttons = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            buttons.release(select);
            buttons.clear_just_released(select);
        }
        app.update();
        {
            let world = app.world_mut();
            world
                .query_filtered::<&mut Window, With<PrimaryWindow>>()
                .single_mut(world)
                .unwrap()
                .set_cursor_position(Some(Vec2::new(50.0, 50.0)));
            world.resource_mut::<SelectionState>().clear();
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(select);
            world.write_message(MouseWheel {
                unit: bevy::input::mouse::MouseScrollUnit::Line,
                x: 0.0,
                y: 2.0,
                window: Entity::PLACEHOLDER,
            });
        }
        app.update();
        let speed_after_empty = app
            .world()
            .resource::<spatial_viewer_ui::NavigationSettings>()
            .base_speed;
        assert!(
            speed_after_empty > speed_before_grab,
            "same-frame empty-space press + wheel must still update fly speed"
        );

        // Same-frame translate-gizmo press + wheel must also preserve fly-speed wheel ticks.
        {
            let mut buttons = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            buttons.release(select);
            buttons.clear_just_released(select);
        }
        app.update();
        {
            let gizmo_root = app.world_mut().spawn_empty().id();
            app.world_mut()
                .resource_mut::<TranslateGizmo>()
                .set_for_test(gizmo_root, Vec3::new(0.0, 0.0, -5.0), 2.0);
            let arrow_screen = {
                let world = app.world_mut();
                let mut cam_q =
                    world.query_filtered::<(&Camera, &GlobalTransform), With<FlyCamera>>();
                let (cam, cam_pose) = cam_q.single(world).unwrap();
                cam.world_to_viewport(cam_pose, Vec3::new(1.2, 0.0, -5.0))
                    .expect("gizmo arrow on screen")
            };
            let world = app.world_mut();
            world
                .query_filtered::<&mut Window, With<PrimaryWindow>>()
                .single_mut(world)
                .unwrap()
                .set_cursor_position(Some(arrow_screen));
            world.resource_mut::<SelectionState>().clear();
            world
                .resource_mut::<SelectionState>()
                .placeables
                .insert(placeable);
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(select);
            world.write_message(MouseWheel {
                unit: bevy::input::mouse::MouseScrollUnit::Line,
                x: 0.0,
                y: 2.0,
                window: Entity::PLACEHOLDER,
            });
        }
        app.update();
        assert!(
            matches!(
                app.world().resource::<SelectionState>().press,
                Some(PressState {
                    kind: PressKind::GizmoAxis { .. },
                    ..
                })
            ),
            "expected translate-gizmo press"
        );
        assert!(
            app.world()
                .resource::<spatial_viewer_ui::NavigationSettings>()
                .base_speed
                > speed_after_empty,
            "same-frame translate-gizmo press + wheel must still update fly speed"
        );
    }

    #[test]
    fn a_plain_click_selects_only_the_clicked_item() {
        let mut selection = selection_of(&[1, 2]);
        click(&mut selection, 3, false);
        assert_eq!(selected_ids(&selection), [3]);
    }

    #[test]
    fn a_click_on_a_selected_item_deselects_it() {
        let mut selection = selection_of(&[1]);
        click(&mut selection, 1, false);
        assert!(selected_ids(&selection).is_empty());

        let mut selection = selection_of(&[1, 2]);
        click(&mut selection, 2, false);
        assert_eq!(selected_ids(&selection), [1]);
    }

    #[test]
    fn pressing_a_selected_item_keeps_the_group_for_a_drag() {
        let mut selection = selection_of(&[1, 2]);
        selection.press_billboard(2, false);
        assert_eq!(selected_ids(&selection), [1, 2]);
        let mut selection = selection_of(&[1, 2]);
        selection.press_billboard(2, true);
        assert_eq!(selected_ids(&selection), [1, 2]);
    }

    #[test]
    fn shift_click_toggles_one_item() {
        let mut selection = selection_of(&[1]);
        click(&mut selection, 2, true);
        assert_eq!(selected_ids(&selection), [1, 2]);
        click(&mut selection, 1, true);
        assert_eq!(selected_ids(&selection), [2]);
    }

    #[test]
    fn empty_clicks_clear_unless_shift_is_held() {
        let mut selection = selection_of(&[1, 2]);
        selection.press_empty(true);
        assert_eq!(selected_ids(&selection), [1, 2]);
        selection.press_empty(false);
        assert!(selected_ids(&selection).is_empty());
    }

    #[test]
    fn cursor_drag_rotation_is_path_independent() {
        // Stepping through an intermediate direction composes to exactly the
        // direct anchor-to-final arc, so the accumulated rotation depends
        // only on where the cursor is, not on the path it took.
        let anchor = Vec3::NEG_Z;
        let via = Vec3::new(0.5, 0.0, -1.0).normalize();
        let final_direction = Vec3::new(0.5, 0.4, -1.0).normalize();
        let offset = Vec3::new(2.0, 1.0, -9.0);

        let stepped = cursor_drag_rotation(anchor, via, final_direction)
            * cursor_drag_rotation(anchor, anchor, via);
        let direct = cursor_drag_rotation(anchor, anchor, final_direction);

        assert!((stepped * offset - direct * offset).length() < 0.0001);
    }

    #[test]
    fn cursor_drag_rotation_accumulates_no_twist_on_closed_path() {
        // A round trip along a curved cursor path returns every item exactly
        // home; chaining raw frame-to-frame arcs instead leaves a residual
        // roll here (spherical holonomy) that visibly orbited off-center
        // items around the grabbed one.
        let anchor = Vec3::NEG_Z;
        let first_stop = Vec3::new(0.4, 0.0, -1.0).normalize();
        let second_stop = Vec3::new(0.4, 0.4, -1.0).normalize();
        let offset = Vec3::new(2.0, 1.0, -9.0);

        let round_trip = cursor_drag_rotation(anchor, second_stop, anchor)
            * cursor_drag_rotation(anchor, first_stop, second_stop)
            * cursor_drag_rotation(anchor, anchor, first_stop);

        assert!((round_trip * offset - offset).length() < 0.0001);
    }

    #[test]
    fn closest_axis_parameter_finds_point_under_ray() {
        // Ray dropping straight down from (5, 5, 0) meets the X axis at 5.
        let parameter =
            closest_axis_parameter(Vec3::ZERO, Vec3::X, Vec3::new(5.0, 5.0, 0.0), Vec3::NEG_Y);
        assert!((parameter.unwrap() - 5.0).abs() < 0.0001);

        // Anchoring the axis line elsewhere shifts the parameter.
        let parameter = closest_axis_parameter(
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::X,
            Vec3::new(5.0, 5.0, 0.0),
            Vec3::NEG_Y,
        );
        assert!((parameter.unwrap() - 3.0).abs() < 0.0001);

        // A ray parallel to the axis has no unique closest point.
        assert_eq!(
            closest_axis_parameter(Vec3::ZERO, Vec3::X, Vec3::new(0.0, 5.0, 0.0), Vec3::X),
            None
        );
    }

    #[test]
    fn axis_drag_offset_steps_onto_layout_grid() {
        // An item at 6.0 dragged toward a neighbor at the origin lands
        // exactly one layout cell (4.68) away from it.
        let offset = axis_drag_offset(-0.9, 6.0, Some(4.68));
        assert!((6.0 + offset - 4.68).abs() < 0.0001);

        // Without snapping the raw offset passes through.
        assert_eq!(axis_drag_offset(-0.9, 6.0, None), -0.9);
        // A degenerate cell disables snapping instead of dividing by zero.
        assert_eq!(axis_drag_offset(-0.9, 6.0, Some(0.0)), -0.9);
    }

    #[test]
    fn gizmo_hit_grabs_the_pointed_at_arrow() {
        // Gizmo at the origin, scale 2 (arrow reach 2.0): a ray aimed at the
        // middle of the X arrow from the front hits it.
        let hit = hit_translate_gizmo_axis(Vec3::ZERO, 2.0, Vec3::new(1.2, 0.0, 10.0), Vec3::NEG_Z);
        assert_eq!(hit, Some(0));

        // Aimed above the Y arrow's reach: no grab.
        let miss =
            hit_translate_gizmo_axis(Vec3::ZERO, 2.0, Vec3::new(0.0, 3.5, 10.0), Vec3::NEG_Z);
        assert_eq!(miss, None);

        // Between arrows but outside every grab radius: no grab.
        let miss =
            hit_translate_gizmo_axis(Vec3::ZERO, 2.0, Vec3::new(1.2, 1.2, 10.0), Vec3::NEG_Z);
        assert_eq!(miss, None);
    }

    #[test]
    fn snap_position_to_grid_rounds_to_nearest_lattice_point() {
        assert_eq!(
            snap_position_to_grid(Vec3::new(7.1, -4.0, 0.4), Vec3::splat(6.0)),
            Vec3::new(6.0, -6.0, 0.0)
        );
        // Each axis snaps to its own cell.
        assert_eq!(
            snap_position_to_grid(Vec3::new(9.1, 3.1, -9.1), Vec3::new(6.0, 2.0, 4.0)),
            Vec3::new(12.0, 4.0, -8.0)
        );
        // A degenerate cell leaves positions untouched.
        let position = Vec3::new(1.2, 3.4, 5.6);
        assert_eq!(
            snap_position_to_grid(position, Vec3::new(1.0, 0.0, 1.0)),
            position
        );
    }

    #[test]
    fn scale_offset_depth_scales_and_clamps() {
        let offset = Vec3::X * 10.0;
        assert!((scale_offset_depth(offset, 1.2, 2.0).length() - 12.0).abs() < 0.0001);
        assert!((scale_offset_depth(offset, 0.05, 2.0).length() - 2.0).abs() < 0.0001);
        assert_eq!(scale_offset_depth(offset, 1.0, 2.0), offset);
        assert_eq!(scale_offset_depth(Vec3::ZERO, 0.5, 2.0), Vec3::ZERO);
    }

    #[test]
    fn scale_offset_depth_inside_minimum_holds_or_grows() {
        let near = Vec3::X;
        assert_eq!(scale_offset_depth(near, 0.5, 2.0), near);
        assert!((scale_offset_depth(near, 3.0, 2.0).length() - 3.0).abs() < 0.0001);
    }

    #[test]
    fn image_point_index_maps_ids_to_indices() {
        let points = vec![
            BillboardPoint {
                semantic_target_eligible: false,
                image_id: 42,
                point_key: None,
                status: spatial_api::PointStatus::Ready,
                path: "".into(),
                display_face_path: None,
                position: Vec3::ZERO,
                metric_position: None,
                scale: 1.0,
                score: None,
                is_query: false,
                is_video: false,
                duration_seconds: None,
                source_size: None,
                coordinate_labels: [None, None, None],
                media_rev: 0,
                primary_rev: 0,
                tile: None,
            },
            BillboardPoint {
                semantic_target_eligible: false,
                image_id: 7,
                point_key: None,
                status: spatial_api::PointStatus::Ready,
                path: "".into(),
                display_face_path: None,
                position: Vec3::ONE,
                metric_position: None,
                scale: 1.0,
                score: None,
                is_query: false,
                is_video: false,
                duration_seconds: None,
                source_size: None,
                coordinate_labels: [None, None, None],
                media_rev: 0,
                primary_rev: 0,
                tile: None,
            },
        ];
        let index = ImagePointIndex::new(&points);
        assert_eq!(index.get(42), Some(0));
        assert_eq!(index.get(7), Some(1));
        assert_eq!(index.get(999), None);
    }

    #[test]
    fn dragging_placeable_with_stationary_camera_moves_without_rotating() {
        use bevy::camera::{Projection, RenderTargetInfo, Viewport};
        use bevy::window::WindowResolution;

        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_message::<MouseMotion>()
            .add_message::<MouseWheel>()
            .add_message::<PlaceableMoved>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<spatial_viewer_ui::ControlBindings>()
            .init_resource::<spatial_viewer_ui::ControlInputState>()
            .init_resource::<spatial_viewer_ui::TypingFocus>()
            .init_resource::<Assets<Image>>()
            .init_resource::<PauseMenuState>()
            .init_resource::<UiInputCapture>()
            .init_resource::<RenderResolutionSettings>()
            .insert_resource(BillboardFacingSettings {
                axis: BillboardFacingAxis::All,
            })
            .insert_resource(BillboardControls::new(1, 0))
            .init_resource::<TranslateGizmo>()
            .init_resource::<FolderHandles>()
            .init_resource::<SelectionBox>()
            .init_resource::<SelectionState>()
            .insert_resource(crate::tests::test_scene())
            .insert_resource(ImagePointIndex::new(&[]))
            .insert_resource(ImageLoadingState::new(Vec::new(), 1 << 30, 1, 0))
            .init_resource::<PointCloud>()
            .insert_resource(NavigationTargets::from_positions([]))
            .init_resource::<CatalogLoadTask>()
            .init_resource::<FolderViewState>()
            .init_resource::<ImageMorph>()
            .init_resource::<BillboardTierStore>()
            .add_systems(Update, handle_selection_and_drag);

        let mut window = Window {
            resolution: WindowResolution::new(1280, 720),
            ..default()
        };
        window.set_cursor_position(Some(Vec2::new(640.0, 500.0)));
        let window_entity = app.world_mut().spawn((window, PrimaryWindow)).id();

        let mut camera = Camera {
            viewport: Some(Viewport {
                physical_size: UVec2::new(1280, 720),
                ..default()
            }),
            ..default()
        };
        camera.computed.target_info = Some(RenderTargetInfo {
            physical_size: UVec2::new(1280, 720),
            scale_factor: 1.0,
        });
        let camera_entity = app
            .world_mut()
            .spawn((
                FlyCamera {
                    yaw: 0.25,
                    pitch: -0.1,
                    sensitivity: 0.002,
                    velocity: Vec3::ZERO,
                    velocity_response: 6.5,
                },
                camera,
                Projection::Perspective(PerspectiveProjection {
                    aspect_ratio: 1280.0 / 720.0,
                    ..default()
                }),
                Transform::from_rotation(fly_camera_rotation(0.25, -0.1)),
                GlobalTransform::from(Transform::from_rotation(fly_camera_rotation(0.25, -0.1))),
            ))
            .id();

        // Model the Discover gallery: drag bar below center, upright facing camera.
        let initial_rotation = fly_camera_rotation(0.25, -0.1);
        let initial_translation = initial_rotation * Vec3::new(0.0, -3.5, -15.0);
        let placeable = app
            .world_mut()
            .spawn((
                Transform::from_translation(initial_translation).with_rotation(initial_rotation),
                GlobalTransform::from(
                    Transform::from_translation(initial_translation)
                        .with_rotation(initial_rotation),
                ),
                InheritedVisibility::VISIBLE,
                Placeable {
                    grab: Rect::from_center_size(Vec2::ZERO, Vec2::new(3.0, 0.3)),
                    bounds: Rect::new(-5.0, -0.15, 5.0, 6.0),
                },
            ))
            .id();

        let select = app
            .world()
            .resource::<spatial_viewer_ui::ControlBindings>()
            .chords(Action::Select)
            .find_map(|chord| match chord.input {
                spatial_viewer_ui::Input::Mouse(button) => Some(button),
                _ => None,
            })
            .expect("a mouse button selects");
        let anchor_dir = Vec3::new(0.0, -0.2, -1.0).normalize();
        {
            let mut selection = app.world_mut().resource_mut::<SelectionState>();
            selection.placeables.insert(placeable);
            selection.press = Some(PressState::new(PressKind::Item {
                grabbed: Grabbed::Placeable {
                    entity: placeable,
                    grab_local: Vec2::ZERO,
                    release: ClickRelease::Keep,
                },
                pressed_at_seconds: 0.0,
                accumulated_motion: SELECTION_DRAG_MOTION_THRESHOLD,
                dragging: true,
                drag_anchor_direction: anchor_dir,
                last_cursor_direction: anchor_dir,
                last_camera_position: Vec3::ZERO,
                last_camera_rotation: initial_rotation,
                last_pointer_logical: None,
                was_look_dragging: false,
            }));
            let mut buttons = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            buttons.press(select);
            buttons.clear();
        }

        // Drag right, up, left, diagonally, and back to center while the camera
        // stays stationary: the UI surface must continuously point its front
        // face straight toward the user from its middle while staying strictly
        // upright (horizon-level +X, zero roll, zero loop holonomy twist).
        let placeable_bounds = app.world().get::<Placeable>(placeable).unwrap().bounds;
        let middle_local = placeable_bounds.center().extend(0.0);
        for pos in [
            Vec2::new(980.0, 500.0),
            Vec2::new(980.0, 180.0),
            Vec2::new(260.0, 220.0),
            Vec2::new(1040.0, 620.0),
            Vec2::new(640.0, 360.0),
        ] {
            app.world_mut()
                .get_mut::<Window>(window_entity)
                .unwrap()
                .set_cursor_position(Some(pos));
            app.update();
            let transform = *app.world().get::<Transform>(placeable).unwrap();
            let middle_world = transform.transform_point(middle_local);
            let to_camera = (-middle_world).normalize();
            let front = transform.rotation * Vec3::Z;
            assert!(
                front.dot(to_camera) > 0.9999,
                "dragged UI surface must point directly toward the user (cursor {pos:?}, front={front:?}, to_camera={to_camera:?})"
            );
            assert!(
                (transform.rotation * Vec3::X).y.abs() < 1e-5,
                "dragged UI surface must stay strictly level with zero roll (cursor {pos:?})"
            );
            assert!(
                (transform.rotation * Vec3::Y).y > 0.0,
                "dragged UI surface must stay upright (cursor {pos:?})"
            );
        }
        // Dragging away from center still translates the Placeable across the view.
        app.world_mut()
            .get_mut::<Window>(window_entity)
            .unwrap()
            .set_cursor_position(Some(Vec2::new(1040.0, 620.0)));
        app.update();
        let moved_translation = app.world().get::<Transform>(placeable).unwrap().translation;
        assert!(
            moved_translation.distance(initial_translation) > 1.0,
            "the drag must still translate the Placeable across the view"
        );

        // Turning the camera while holding the Placeable keeps it pointed
        // toward the user and strictly upright.
        let turned_rotation = fly_camera_rotation(0.25 + 0.6, -0.1 + 0.2);
        *app.world_mut().get_mut::<Transform>(camera_entity).unwrap() =
            Transform::from_rotation(turned_rotation);
        *app.world_mut()
            .get_mut::<GlobalTransform>(camera_entity)
            .unwrap() = GlobalTransform::from(Transform::from_rotation(turned_rotation));
        app.update();
        let after_turn = *app.world().get::<Transform>(placeable).unwrap();
        let after_turn_middle = after_turn.transform_point(middle_local);
        assert!(
            (after_turn.rotation * Vec3::Z).dot((-after_turn_middle).normalize()) > 0.9999,
            "carried Placeable keeps pointing directly toward the user after camera turn"
        );
        assert!(
            (after_turn.rotation * Vec3::X).y.abs() < 1e-5,
            "carried Placeable stays roll-free (horizon level)"
        );
        assert!(
            (after_turn.rotation * Vec3::Y).y > 0.0,
            "carried Placeable stays upright"
        );
    }

    #[test]
    fn off_center_placeable_grab_stays_glued_and_look_drag_does_not_snap() {
        use bevy::camera::CameraProjection;

        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_message::<MouseMotion>()
            .add_message::<MouseWheel>()
            .add_message::<PlaceableMoved>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<spatial_viewer_ui::ControlBindings>()
            .init_resource::<spatial_viewer_ui::ControlInputState>()
            .init_resource::<spatial_viewer_ui::TypingFocus>()
            .init_resource::<Assets<Image>>()
            .init_resource::<PauseMenuState>()
            .init_resource::<UiInputCapture>()
            .init_resource::<crate::RightDragCursorState>()
            .init_resource::<RenderResolutionSettings>()
            .insert_resource(BillboardFacingSettings {
                axis: BillboardFacingAxis::All,
            })
            .insert_resource(BillboardControls::new(1, 0))
            .init_resource::<TranslateGizmo>()
            .init_resource::<FolderHandles>()
            .init_resource::<SelectionBox>()
            .init_resource::<SelectionState>()
            .insert_resource(crate::tests::test_scene())
            .insert_resource(ImagePointIndex::new(&[]))
            .insert_resource(ImageLoadingState::new(Vec::new(), 1 << 30, 1, 0))
            .init_resource::<PointCloud>()
            .insert_resource(NavigationTargets::from_positions([]))
            .init_resource::<CatalogLoadTask>()
            .init_resource::<FolderViewState>()
            .init_resource::<ImageMorph>()
            .init_resource::<BillboardTierStore>()
            .add_systems(Update, handle_selection_and_drag);

        let mut window = Window {
            resolution: bevy::window::WindowResolution::new(1280, 720),
            ..default()
        };
        window.set_cursor_position(Some(Vec2::new(640.0, 360.0)));
        let window_entity = app.world_mut().spawn((window, PrimaryWindow)).id();

        let projection = PerspectiveProjection {
            fov: std::f32::consts::FRAC_PI_4,
            aspect_ratio: 1280.0 / 720.0,
            ..default()
        };
        let camera_component = Camera {
            computed: bevy::camera::ComputedCameraValues {
                target_info: Some(bevy::camera::RenderTargetInfo {
                    physical_size: UVec2::new(1280, 720),
                    scale_factor: 1.0,
                }),
                clip_from_view: projection.get_clip_from_view(),
                ..default()
            },
            ..default()
        };
        let camera_pose = GlobalTransform::from(Transform::IDENTITY);
        let camera_entity = app
            .world_mut()
            .spawn((
                FlyCamera {
                    yaw: 0.0,
                    pitch: 0.0,
                    sensitivity: 0.002,
                    velocity: Vec3::ZERO,
                    velocity_response: 6.5,
                },
                camera_component.clone(),
                Projection::Perspective(projection),
                Transform::IDENTITY,
                camera_pose,
            ))
            .id();

        // Grab near the right edge (98% of bar half-width = 1.47 of 1.5).
        let bar_half_width = 1.5;
        let grab_local = Vec2::new(bar_half_width * 0.98, 0.0);
        let initial_translation = Vec3::new(0.0, -2.5, -15.0);
        let grabbed_world_start = initial_translation + grab_local.extend(0.0);
        let placeable = app
            .world_mut()
            .spawn((
                Transform::from_translation(initial_translation),
                GlobalTransform::from(Transform::from_translation(initial_translation)),
                InheritedVisibility::VISIBLE,
                Placeable {
                    grab: Rect::from_center_size(Vec2::ZERO, Vec2::new(bar_half_width * 2.0, 0.3)),
                    bounds: Rect::new(-5.0, -0.15, 5.0, 6.0),
                },
            ))
            .id();

        let select = app
            .world()
            .resource::<spatial_viewer_ui::ControlBindings>()
            .chords(Action::Select)
            .find_map(|chord| match chord.input {
                spatial_viewer_ui::Input::Mouse(button) => Some(button),
                _ => None,
            })
            .expect("a mouse button selects");
        let start_screen = camera_component
            .world_to_viewport(&camera_pose, grabbed_world_start)
            .expect("start point in view");
        let anchor_dir = grabbed_world_start.normalize();
        app.world_mut()
            .get_mut::<Window>(window_entity)
            .unwrap()
            .set_cursor_position(Some(start_screen));
        {
            let mut selection = app.world_mut().resource_mut::<SelectionState>();
            selection.placeables.insert(placeable);
            selection.press = Some(PressState::new(PressKind::Item {
                grabbed: Grabbed::Placeable {
                    entity: placeable,
                    grab_local,
                    release: ClickRelease::Keep,
                },
                pressed_at_seconds: 0.0,
                accumulated_motion: SELECTION_DRAG_MOTION_THRESHOLD,
                dragging: true,
                drag_anchor_direction: anchor_dir,
                last_cursor_direction: anchor_dir,
                last_camera_position: Vec3::ZERO,
                last_camera_rotation: Quat::IDENTITY,
                last_pointer_logical: None,
                was_look_dragging: false,
            }));
            let mut buttons = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            buttons.press(select);
            buttons.clear();
        }

        // Sweep across the screen (~20+ degrees horizontally and diagonally).
        let target_cursor = Vec2::new(220.0, 200.0);
        app.world_mut()
            .get_mut::<Window>(window_entity)
            .unwrap()
            .set_cursor_position(Some(target_cursor));
        app.update();

        let after_sweep = *app.world().get::<Transform>(placeable).unwrap();
        let middle_local = app
            .world()
            .get::<Placeable>(placeable)
            .unwrap()
            .bounds
            .center()
            .extend(0.0);
        let sweep_middle = after_sweep.transform_point(middle_local);
        assert!(
            (after_sweep.rotation * Vec3::Z).dot((-sweep_middle).normalize()) > 0.9999,
            "off-center bar sweep turns the UI surface directly toward the user"
        );
        assert!(
            (after_sweep.rotation * Vec3::X).y.abs() < 1e-5
                && (after_sweep.rotation * Vec3::Y).y > 0.0,
            "off-center bar sweep keeps the UI surface strictly upright with zero roll"
        );
        let moved_grab_world =
            after_sweep.translation + after_sweep.rotation * grab_local.extend(0.0);
        let expected_ray = camera_component
            .viewport_to_world(&camera_pose, target_cursor)
            .unwrap();
        assert!(
            moved_grab_world.normalize().dot(*expected_ray.direction) > 0.9999,
            "off-center grabbed bar point must stay glued on the cursor ray (no slip)"
        );

        // Engage right-drag camera look (which warps cursor to screen center)
        // while still holding left-click drag: must NOT snap placeable to center!
        app.world_mut()
            .resource_mut::<crate::RightDragCursorState>()
            .set_look_dragging_for_test(true);
        app.world_mut()
            .get_mut::<Window>(window_entity)
            .unwrap()
            .set_cursor_position(Some(Vec2::new(640.0, 360.0)));
        app.update();

        let after_look_start = *app.world().get::<Transform>(placeable).unwrap();
        assert_eq!(
            after_look_start.translation, after_sweep.translation,
            "warping cursor to center on look-drag entry must not snap carried Placeable"
        );

        // Turn camera during look-drag: carried Placeable moves rigidly with the
        // view so the grabbed bar point stays at the exact same screen pixel,
        // while the surface continues facing the user upright.
        let turned_rot = fly_camera_rotation(0.4, 0.0);
        *app.world_mut().get_mut::<Transform>(camera_entity).unwrap() =
            Transform::from_rotation(turned_rot);
        *app.world_mut()
            .get_mut::<GlobalTransform>(camera_entity)
            .unwrap() = GlobalTransform::from(Transform::from_rotation(turned_rot));
        app.update();

        let after_look_turn = *app.world().get::<Transform>(placeable).unwrap();
        let expected_grab_carried = turned_rot * moved_grab_world;
        let actual_grab_carried =
            after_look_turn.translation + after_look_turn.rotation * grab_local.extend(0.0);
        assert!(
            actual_grab_carried.distance(expected_grab_carried) < 1e-3,
            "turning camera during look-drag carries the grabbed point without snapping to center"
        );
        assert!(
            (after_look_turn.rotation * Vec3::Z)
                .dot((-after_look_turn.transform_point(middle_local)).normalize())
                > 0.9999,
            "carried Placeable keeps facing the user after look turn"
        );
        assert!(
            (after_look_turn.rotation * Vec3::X).y.abs() < 1e-5
                && (after_look_turn.rotation * Vec3::Y).y > 0.0,
            "carried Placeable stays strictly upright after look turn"
        );

        // Exit look-drag while restoring cursor to the grabbed bar point (as
        // `manage_right_drag_cursor` does while a selection drag is active):
        // re-anchors cleanly with zero jump, and the next left-drag frame tracks
        // the grabbed bar point 1:1 with no detachment!
        let post_turn_grab_world =
            after_look_turn.translation + after_look_turn.rotation * grab_local.extend(0.0);
        let post_turn_camera_pose = GlobalTransform::from(Transform::from_rotation(turned_rot));
        let restored_cursor = camera_component
            .world_to_viewport(&post_turn_camera_pose, post_turn_grab_world)
            .expect("grabbed point stays at anchor screen pixel");
        assert!(
            restored_cursor.distance(target_cursor) < 1.0,
            "the grabbed bar point projects back to the pre-look cursor anchor ({restored_cursor:?} vs {target_cursor:?})"
        );
        app.world_mut()
            .resource_mut::<crate::RightDragCursorState>()
            .set_look_dragging_for_test(false);
        app.world_mut()
            .get_mut::<Window>(window_entity)
            .unwrap()
            .set_cursor_position(Some(restored_cursor));
        app.update();
        let after_look_exit = *app.world().get::<Transform>(placeable).unwrap();
        assert_eq!(
            after_look_exit.translation, after_look_turn.translation,
            "exiting look-drag must re-anchor cursor without jumping the carried Placeable"
        );

        // Next left-drag frame after look-drag ends: grabbed bar point tracks the new cursor ray 1:1.
        let next_cursor = restored_cursor + Vec2::new(140.0, -60.0);
        app.world_mut()
            .get_mut::<Window>(window_entity)
            .unwrap()
            .set_cursor_position(Some(next_cursor));
        app.update();
        let after_resumed_drag = *app.world().get::<Transform>(placeable).unwrap();
        let resumed_grab_world =
            after_resumed_drag.translation + after_resumed_drag.rotation * grab_local.extend(0.0);
        let resumed_ray = camera_component
            .viewport_to_world(&post_turn_camera_pose, next_cursor)
            .unwrap();
        assert!(
            resumed_grab_world.normalize().dot(*resumed_ray.direction) > 0.9999,
            "left-drag after releasing look-drag must track the grabbed bar point 1:1"
        );

        // Carrying a sideways Placeable (yaw differs by 90° from camera) while
        // pitching the camera turns it upright directly toward the user rather
        // than introducing roll or pitching around its local X axis.
        let sideways_rot = fly_camera_rotation(0.4 + std::f32::consts::FRAC_PI_2, 0.0);
        app.world_mut()
            .get_mut::<Transform>(placeable)
            .unwrap()
            .rotation = sideways_rot;
        app.world_mut()
            .resource_mut::<crate::RightDragCursorState>()
            .set_look_dragging_for_test(true);
        let pitched_cam = fly_camera_rotation(0.4, 0.35);
        *app.world_mut().get_mut::<Transform>(camera_entity).unwrap() =
            Transform::from_rotation(pitched_cam);
        *app.world_mut()
            .get_mut::<GlobalTransform>(camera_entity)
            .unwrap() = GlobalTransform::from(Transform::from_rotation(pitched_cam));
        app.update();
        let after_sideways_pitch = *app.world().get::<Transform>(placeable).unwrap();
        let sideways_middle = after_sideways_pitch.transform_point(middle_local);
        assert!(
            (after_sideways_pitch.rotation * Vec3::Z).dot((-sideways_middle).normalize()) > 0.9999,
            "carried Placeable must face directly toward the user after camera pitch"
        );
        assert!(
            (after_sideways_pitch.rotation * Vec3::X).y.abs() < 1e-5
                && (after_sideways_pitch.rotation * Vec3::Y).y > 0.0,
            "carried Placeable stays strictly upright and roll-free"
        );
    }

    #[test]
    fn scaled_off_center_placeable_drag_preserves_rigid_multi_item_spacing() {
        use bevy::camera::CameraProjection;

        let p_grabbed_start = Vec3::new(0.0, -2.0, -15.0);
        let p_other_start = Vec3::new(2.0, -2.0, -15.0);
        let p_billboard_start = Vec3::new(-2.0, -1.0, -15.0);
        let mut point = crate::image_morph::tests::scattered(1).remove(0);
        point.position = p_billboard_start;
        let billboard_image_id = point.image_id;
        let points = vec![point.clone()];

        let mut app = App::new();
        let mut scene = crate::tests::test_scene();
        scene.image_points.clone_from(&points);
        let index = ImagePointIndex::new(&points);
        app.add_plugins(MinimalPlugins)
            .add_message::<MouseMotion>()
            .add_message::<MouseWheel>()
            .add_message::<PlaceableMoved>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<spatial_viewer_ui::ControlBindings>()
            .init_resource::<spatial_viewer_ui::ControlInputState>()
            .init_resource::<spatial_viewer_ui::TypingFocus>()
            .init_resource::<Assets<Image>>()
            .init_resource::<PauseMenuState>()
            .init_resource::<UiInputCapture>()
            .init_resource::<crate::RightDragCursorState>()
            .init_resource::<RenderResolutionSettings>()
            .insert_resource(BillboardFacingSettings {
                axis: BillboardFacingAxis::All,
            })
            .insert_resource(BillboardControls::new(1, 0))
            .init_resource::<TranslateGizmo>()
            .init_resource::<FolderHandles>()
            .init_resource::<SelectionBox>()
            .init_resource::<SelectionState>()
            .insert_resource(scene)
            .insert_resource(index)
            .insert_resource(ImageLoadingState::new(Vec::new(), 1 << 30, 1, 0))
            .init_resource::<PointCloud>()
            .insert_resource(NavigationTargets::from_positions([]))
            .init_resource::<CatalogLoadTask>()
            .init_resource::<FolderViewState>()
            .init_resource::<ImageMorph>()
            .init_resource::<BillboardTierStore>()
            .add_systems(Update, handle_selection_and_drag);

        let mut window = Window {
            resolution: bevy::window::WindowResolution::new(1280, 720),
            ..default()
        };
        window.set_cursor_position(Some(Vec2::new(640.0, 360.0)));
        let window_entity = app.world_mut().spawn((window, PrimaryWindow)).id();

        let projection = PerspectiveProjection {
            fov: std::f32::consts::FRAC_PI_4,
            aspect_ratio: 1280.0 / 720.0,
            ..default()
        };
        let camera_component = Camera {
            computed: bevy::camera::ComputedCameraValues {
                target_info: Some(bevy::camera::RenderTargetInfo {
                    physical_size: UVec2::new(1280, 720),
                    scale_factor: 1.0,
                }),
                clip_from_view: projection.get_clip_from_view(),
                ..default()
            },
            ..default()
        };
        let camera_pose = GlobalTransform::from(Transform::IDENTITY);
        app.world_mut().spawn((
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.002,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            },
            camera_component.clone(),
            Projection::Perspective(projection),
            Transform::IDENTITY,
            camera_pose,
        ));

        // Spawn a non-unit-scaled Placeable (like popped-out Discover cards),
        // a co-selected Placeable, and a co-selected billboard.
        let scale = Vec3::new(2.0, 1.5, 1.0);
        let grab_local = Vec2::new(0.49, 0.2);
        let grabbed_transform = Transform::from_translation(p_grabbed_start).with_scale(scale);
        let grabbed_world_start = grabbed_transform.transform_point(grab_local.extend(0.0));

        let grabbed_entity = app
            .world_mut()
            .spawn((
                grabbed_transform,
                GlobalTransform::from(grabbed_transform),
                InheritedVisibility::VISIBLE,
                Placeable {
                    grab: Rect::from_center_size(Vec2::ZERO, Vec2::ONE),
                    bounds: Rect::from_center_size(Vec2::ZERO, Vec2::ONE),
                },
            ))
            .id();
        let other_placeable = app
            .world_mut()
            .spawn((
                Transform::from_translation(p_other_start),
                GlobalTransform::from(Transform::from_translation(p_other_start)),
                InheritedVisibility::VISIBLE,
                Placeable {
                    grab: Rect::from_center_size(Vec2::ZERO, Vec2::ONE),
                    bounds: Rect::from_center_size(Vec2::ZERO, Vec2::ONE),
                },
            ))
            .id();
        let (billboard_entity, _) =
            crate::image_loading::make_test_resident(app.world_mut(), point);

        let select = app
            .world()
            .resource::<spatial_viewer_ui::ControlBindings>()
            .chords(Action::Select)
            .find_map(|chord| match chord.input {
                spatial_viewer_ui::Input::Mouse(button) => Some(button),
                _ => None,
            })
            .expect("a mouse button selects");
        let start_screen = camera_component
            .world_to_viewport(&camera_pose, grabbed_world_start)
            .expect("grabbed point visible");
        let anchor_dir = grabbed_world_start.normalize();
        app.world_mut()
            .get_mut::<Window>(window_entity)
            .unwrap()
            .set_cursor_position(Some(start_screen));
        {
            let mut selection = app.world_mut().resource_mut::<SelectionState>();
            selection.placeables.insert(grabbed_entity);
            selection.placeables.insert(other_placeable);
            selection.selected.insert(billboard_image_id);
            selection.press = Some(PressState::new(PressKind::Item {
                grabbed: Grabbed::Placeable {
                    entity: grabbed_entity,
                    grab_local,
                    release: ClickRelease::Keep,
                },
                pressed_at_seconds: 0.0,
                accumulated_motion: SELECTION_DRAG_MOTION_THRESHOLD,
                dragging: true,
                drag_anchor_direction: anchor_dir,
                last_cursor_direction: anchor_dir,
                last_camera_position: Vec3::ZERO,
                last_camera_rotation: Quat::IDENTITY,
                last_pointer_logical: None,
                was_look_dragging: false,
            }));
            let mut buttons = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            buttons.press(select);
            buttons.clear();
        }

        // Sweep ~30 degrees across the view.
        let target_cursor = Vec2::new(140.0, 170.0);
        app.world_mut()
            .get_mut::<Window>(window_entity)
            .unwrap()
            .set_cursor_position(Some(target_cursor));
        app.update();

        let g_after = *app.world().get::<Transform>(grabbed_entity).unwrap();
        let o_after = *app.world().get::<Transform>(other_placeable).unwrap();
        let b_after = *app.world().get::<Transform>(billboard_entity).unwrap();

        assert!(
            (g_after.rotation * Vec3::Z).dot((-g_after.translation).normalize()) > 0.9999
                && (g_after.rotation * Vec3::X).y.abs() < 1e-5
                && (g_after.rotation * Vec3::Y).y > 0.0,
            "grabbed scaled Placeable must face the user upright with zero roll"
        );
        assert!(
            (o_after.rotation * Vec3::Z).dot((-o_after.translation).normalize()) > 0.9999
                && (o_after.rotation * Vec3::X).y.abs() < 1e-5
                && (o_after.rotation * Vec3::Y).y > 0.0,
            "co-selected Placeable must face the user upright with zero roll"
        );

        // Scaled local grab point stays glued to the cursor ray.
        let moved_grab_world = g_after.transform_point(grab_local.extend(0.0));
        let expected_ray = camera_component
            .viewport_to_world(&camera_pose, target_cursor)
            .unwrap();
        assert!(
            moved_grab_world.normalize().dot(*expected_ray.direction) > 0.9999,
            "scaled off-center Placeable grab must stay glued to the cursor ray without drift"
        );

        // Rigid pairwise spacing is preserved across the entire selection.
        let d_go_before = p_grabbed_start.distance(p_other_start);
        let d_gb_before = p_grabbed_start.distance(p_billboard_start);
        let d_ob_before = p_other_start.distance(p_billboard_start);
        let d_go_after = g_after.translation.distance(o_after.translation);
        let d_gb_after = g_after.translation.distance(b_after.translation);
        let d_ob_after = o_after.translation.distance(b_after.translation);
        assert!(
            (d_go_after - d_go_before).abs() < 1e-3,
            "co-selected Placeable spacing must stay rigid ({d_go_before} -> {d_go_after})"
        );
        assert!(
            (d_gb_after - d_gb_before).abs() < 1e-3,
            "co-selected billboard spacing must stay rigid ({d_gb_before} -> {d_gb_after})"
        );
        assert!(
            (d_ob_after - d_ob_before).abs() < 1e-3,
            "pairwise spacing between co-selected items must stay rigid ({d_ob_before} -> {d_ob_after})"
        );
    }

    #[test]
    fn simultaneous_left_hold_and_right_drag_from_rest_and_deferred_restore() {
        use bevy::camera::CameraProjection;
        use bevy::input::{mouse::MouseButtonInput, ButtonState, InputPlugin};
        use bevy::window::{CursorGrabMode, CursorOptions};

        for defer_restore in [false, true] {
            let mut app = App::new();
            app.add_plugins((MinimalPlugins, InputPlugin))
                .add_message::<MouseMotion>()
                .add_message::<MouseWheel>()
                .add_message::<PlaceableMoved>()
                .add_message::<spatial_viewer_ui::WorldRightClick>()
                .init_resource::<spatial_viewer_ui::ControlBindings>()
                .init_resource::<spatial_viewer_ui::ControlInputState>()
                .init_resource::<spatial_viewer_ui::TypingFocus>()
                .init_resource::<Assets<Image>>()
                .init_resource::<PauseMenuState>()
                .init_resource::<UiInputCapture>()
                .init_resource::<crate::RightDragCursorState>()
                .init_resource::<crate::live_windows::ViewPointer>()
                .insert_resource(spatial_viewer_ui::NavigationSettings::new(20.0, 20.0))
                .init_resource::<spatial_viewer_ui::AxisGizmoState>()
                .init_resource::<RenderResolutionSettings>()
                .insert_resource(BillboardFacingSettings {
                    axis: BillboardFacingAxis::All,
                })
                .insert_resource(BillboardControls::new(1, 0))
                .init_resource::<TranslateGizmo>()
                .init_resource::<FolderHandles>()
                .init_resource::<SelectionBox>()
                .init_resource::<SelectionState>()
                .insert_resource(crate::tests::test_scene())
                .insert_resource(ImagePointIndex::new(&[]))
                .insert_resource(ImageLoadingState::new(Vec::new(), 1 << 30, 1, 0))
                .init_resource::<PointCloud>()
                .insert_resource(NavigationTargets::from_positions([]))
                .init_resource::<CatalogLoadTask>()
                .init_resource::<FolderViewState>()
                .init_resource::<ImageMorph>()
                .init_resource::<BillboardTierStore>()
                .add_systems(
                    PreUpdate,
                    (
                        spatial_viewer_ui::update_ui_input_capture,
                        spatial_viewer_ui::update_control_input_state
                            .after(bevy::input::InputSystems),
                    )
                        .chain(),
                )
                .add_systems(
                    Update,
                    (
                        crate::manage_right_drag_cursor,
                        crate::show_look_crosshair,
                        crate::fly_camera_controls,
                        handle_selection_and_drag,
                    )
                        .chain(),
                );
            app.world_mut()
                .resource_mut::<crate::RightDragCursorState>()
                .set_defer_cursor_restore_for_test(defer_restore);

            let projection = PerspectiveProjection {
                fov: std::f32::consts::FRAC_PI_4,
                aspect_ratio: 1280.0 / 720.0,
                ..default()
            };
            let camera_component = Camera {
                computed: bevy::camera::ComputedCameraValues {
                    target_info: Some(bevy::camera::RenderTargetInfo {
                        physical_size: UVec2::new(1280, 720),
                        scale_factor: 1.0,
                    }),
                    clip_from_view: projection.get_clip_from_view(),
                    ..default()
                },
                ..default()
            };
            let camera_pose = GlobalTransform::from(Transform::IDENTITY);
            let camera_entity = app
                .world_mut()
                .spawn((
                    FlyCamera {
                        yaw: 0.0,
                        pitch: 0.0,
                        sensitivity: 0.01,
                        velocity: Vec3::ZERO,
                        velocity_response: 6.5,
                    },
                    camera_component.clone(),
                    Projection::Perspective(projection),
                    Transform::IDENTITY,
                    camera_pose,
                ))
                .id();

            let bar_half_width = 1.5;
            let grab_local = Vec2::new(1.1, 0.0);
            let initial_translation = Vec3::new(0.0, -2.5, -15.0);
            let grabbed_world_start = initial_translation + grab_local.extend(0.0);
            let start_screen = camera_component
                .world_to_viewport(&camera_pose, grabbed_world_start)
                .expect("start grab point in view");

            let placeable = app
                .world_mut()
                .spawn((
                    Transform::from_translation(initial_translation),
                    GlobalTransform::from(Transform::from_translation(initial_translation)),
                    InheritedVisibility::VISIBLE,
                    Placeable {
                        grab: Rect::from_center_size(
                            Vec2::ZERO,
                            Vec2::new(bar_half_width * 2.0, 0.3),
                        ),
                        bounds: Rect::new(-5.0, -0.15, 5.0, 6.0),
                    },
                ))
                .id();

            let mut window = Window {
                resolution: bevy::window::WindowResolution::new(1280, 720),
                ..default()
            };
            window.set_cursor_position(Some(start_screen));
            let window_entity = app
                .world_mut()
                .spawn((window, CursorOptions::default(), PrimaryWindow))
                .id();

            let mouse_button_for = |app: &App, action: Action| {
                app.world()
                    .resource::<spatial_viewer_ui::ControlBindings>()
                    .chords(action)
                    .find_map(|chord| match chord.input {
                        spatial_viewer_ui::Input::Mouse(button) => Some(button),
                        _ => None,
                    })
                    .expect("mouse action binding")
            };
            let select = mouse_button_for(&app, Action::Select);
            let look = mouse_button_for(&app, Action::Look);

            // 1. Fresh left press on stationary gallery bar (`dragging` starts false!).
            app.world_mut().write_message(MouseButtonInput {
                button: select,
                state: ButtonState::Pressed,
                window: window_entity,
            });
            app.update();
            assert!(
                matches!(
                    app.world()
                        .resource::<SelectionState>()
                        .press
                        .as_ref()
                        .map(|press| &press.kind),
                    Some(PressKind::Item {
                        dragging: false,
                        ..
                    })
                ),
                "fresh left press holds bar while still below drag threshold"
            );

            // 2. Immediately press right button and move past both 4px thresholds
            //    together, updating BOTH `Window.cursor_position()` (as Bevy does
            //    before `Update`) and `MouseMotion`.
            let first_look_delta = Vec2::new(24.0, -6.0);
            app.world_mut()
                .get_mut::<Window>(window_entity)
                .unwrap()
                .set_cursor_position(Some(start_screen + first_look_delta));
            app.world_mut().write_message(MouseButtonInput {
                button: look,
                state: ButtonState::Pressed,
                window: window_entity,
            });
            app.world_mut().write_message(MouseMotion {
                delta: first_look_delta,
            });
            app.update();

            let cam_after_first = *app.world().get::<Transform>(camera_entity).unwrap();
            let bar_after_first = *app.world().get::<Transform>(placeable).unwrap();
            assert!(
                cam_after_first.rotation.angle_between(Quat::IDENTITY) > 0.1,
                "first camera turn must occur on the threshold-crossing frame"
            );
            assert!(
                matches!(
                    app.world()
                        .resource::<SelectionState>()
                        .press
                        .as_ref()
                        .map(|press| &press.kind),
                    Some(PressKind::Item { dragging: true, .. })
                ),
                "selection drag must enter dragging on the threshold-crossing frame"
            );
            let grab_world_after_first = bar_after_first.transform_point(grab_local.extend(0.0));
            let screen_after_first = camera_component
                .world_to_viewport(
                    &GlobalTransform::from(cam_after_first),
                    grab_world_after_first,
                )
                .expect("grabbed point stays in view after first turn");
            assert!(
                screen_after_first.distance(start_screen) < 2.0,
                "gallery must carry on the very first camera turn (defer={defer_restore}, {screen_after_first:?} vs {start_screen:?})"
            );

            // 3. Release right button WITH final release-frame motion while holding left click.
            let yaw_before_release = app.world().get::<FlyCamera>(camera_entity).unwrap().yaw;
            app.world_mut().write_message(MouseMotion {
                delta: Vec2::new(14.0, 0.0),
            });
            app.world_mut().write_message(MouseButtonInput {
                button: look,
                state: ButtonState::Released,
                window: window_entity,
            });
            app.update();

            let yaw_after_release = app.world().get::<FlyCamera>(camera_entity).unwrap().yaw;
            assert!(
                (yaw_after_release - yaw_before_release).abs() > 0.08,
                "releasing an established look-drag must still apply release-frame motion (defer={defer_restore})"
            );
            assert_eq!(
                app.world()
                    .get::<CursorOptions>(window_entity)
                    .unwrap()
                    .grab_mode,
                CursorGrabMode::None,
                "cursor grab releases on unlock frame"
            );

            let cam_after_release = *app.world().get::<Transform>(camera_entity).unwrap();
            let bar_after_release = *app.world().get::<Transform>(placeable).unwrap();
            let grab_world_after_release =
                bar_after_release.transform_point(grab_local.extend(0.0));
            let screen_after_release = camera_component
                .world_to_viewport(
                    &GlobalTransform::from(cam_after_release),
                    grab_world_after_release,
                )
                .expect("grabbed point stays in view after release-frame turn");
            assert!(
                screen_after_release.distance(start_screen) < 2.0,
                "release-frame turn must keep the grabbed bar point at the anchor ({screen_after_release:?} vs {start_screen:?})"
            );

            if defer_restore {
                // Windows path: unlock frame leaves cursor position untouched until post-unlock frame.
                assert_eq!(
                    app.world()
                        .get::<Window>(window_entity)
                        .unwrap()
                        .cursor_position(),
                    Some(Vec2::new(640.0, 360.0)),
                    "deferred restore must not move cursor before native unlock finishes"
                );
                app.update();
                assert_eq!(
                    app.world().get::<Transform>(placeable).unwrap().translation,
                    bar_after_release.translation,
                    "post-unlock cursor restore must not jump the carried gallery"
                );
            }

            let restored_pos = app
                .world()
                .get::<Window>(window_entity)
                .unwrap()
                .cursor_position()
                .expect("cursor restored");
            assert!(
                restored_pos.distance(start_screen) < 1.0,
                "cursor must restore onto the grabbed bar anchor (defer={defer_restore}, {restored_pos:?} vs {start_screen:?})"
            );

            // 4. Next left-drag frame after unlock/restore tracks the grabbed bar point 1:1.
            let next_cursor = restored_pos + Vec2::new(110.0, -55.0);
            app.world_mut()
                .get_mut::<Window>(window_entity)
                .unwrap()
                .set_cursor_position(Some(next_cursor));
            app.update();

            let bar_after_resumed = *app.world().get::<Transform>(placeable).unwrap();
            let resumed_grab_world = bar_after_resumed.transform_point(grab_local.extend(0.0));
            let resumed_ray = camera_component
                .viewport_to_world(&GlobalTransform::from(cam_after_release), next_cursor)
                .unwrap();
            assert!(
                resumed_grab_world.normalize().dot(*resumed_ray.direction) > 0.9999,
                "resumed left-drag after look-drag release must track the grabbed point 1:1 (defer={defer_restore})"
            );
        }
    }

    #[test]
    fn mixed_selection_inward_wheel_with_off_center_placeable_respects_min_distance() {
        use bevy::camera::CameraProjection;

        let min_distance = crate::BILLBOARD_WORLD_SIZE;
        let p_placeable_start = Vec3::new(0.0, 0.0, -10.0);
        let p_billboard_start = Vec3::new(2.4, 0.0, -4.1);
        assert!(
            p_billboard_start.length() > min_distance,
            "billboard starts just outside min_distance ({} > {min_distance})",
            p_billboard_start.length()
        );
        let mut point = crate::image_morph::tests::scattered(1).remove(0);
        point.position = p_billboard_start;
        let billboard_image_id = point.image_id;
        let points = vec![point.clone()];

        let mut app = App::new();
        let mut scene = crate::tests::test_scene();
        scene.image_points.clone_from(&points);
        let index = ImagePointIndex::new(&points);
        app.add_plugins(MinimalPlugins)
            .add_message::<MouseMotion>()
            .add_message::<MouseWheel>()
            .add_message::<PlaceableMoved>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<spatial_viewer_ui::ControlBindings>()
            .init_resource::<spatial_viewer_ui::ControlInputState>()
            .init_resource::<spatial_viewer_ui::TypingFocus>()
            .init_resource::<Assets<Image>>()
            .init_resource::<PauseMenuState>()
            .init_resource::<UiInputCapture>()
            .init_resource::<crate::RightDragCursorState>()
            .init_resource::<RenderResolutionSettings>()
            .insert_resource(BillboardFacingSettings {
                axis: BillboardFacingAxis::All,
            })
            .insert_resource(BillboardControls::new(1, 0))
            .init_resource::<TranslateGizmo>()
            .init_resource::<FolderHandles>()
            .init_resource::<SelectionBox>()
            .init_resource::<SelectionState>()
            .insert_resource(scene)
            .insert_resource(index)
            .insert_resource(ImageLoadingState::new(Vec::new(), 1 << 30, 1, 0))
            .init_resource::<PointCloud>()
            .insert_resource(NavigationTargets::from_positions([]))
            .init_resource::<CatalogLoadTask>()
            .init_resource::<FolderViewState>()
            .init_resource::<ImageMorph>()
            .init_resource::<BillboardTierStore>()
            .add_systems(Update, handle_selection_and_drag);

        let projection = PerspectiveProjection {
            fov: std::f32::consts::FRAC_PI_4,
            aspect_ratio: 1280.0 / 720.0,
            ..default()
        };
        let camera_component = Camera {
            computed: bevy::camera::ComputedCameraValues {
                target_info: Some(bevy::camera::RenderTargetInfo {
                    physical_size: UVec2::new(1280, 720),
                    scale_factor: 1.0,
                }),
                clip_from_view: projection.get_clip_from_view(),
                ..default()
            },
            ..default()
        };
        let camera_pose = GlobalTransform::from(Transform::IDENTITY);
        app.world_mut().spawn((
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.002,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            },
            camera_component.clone(),
            Projection::Perspective(projection),
            Transform::IDENTITY,
            camera_pose,
        ));

        let grab_local = Vec2::new(0.75, 0.0);
        let grabbed_world_start = p_placeable_start + grab_local.extend(0.0);
        let start_screen = camera_component
            .world_to_viewport(&camera_pose, grabbed_world_start)
            .expect("grabbed point in view");
        let mut window = Window {
            resolution: bevy::window::WindowResolution::new(1280, 720),
            ..default()
        };
        window.set_cursor_position(Some(start_screen));
        let window_entity = app.world_mut().spawn((window, PrimaryWindow)).id();

        let placeable = app
            .world_mut()
            .spawn((
                Transform::from_translation(p_placeable_start),
                GlobalTransform::from(Transform::from_translation(p_placeable_start)),
                InheritedVisibility::VISIBLE,
                Placeable {
                    grab: Rect::from_center_size(Vec2::ZERO, Vec2::new(2.0, 0.3)),
                    bounds: Rect::from_center_size(Vec2::ZERO, Vec2::new(2.0, 2.0)),
                },
            ))
            .id();
        let (billboard, _) = crate::image_loading::make_test_resident(app.world_mut(), point);

        let select = app
            .world()
            .resource::<spatial_viewer_ui::ControlBindings>()
            .chords(Action::Select)
            .find_map(|chord| match chord.input {
                spatial_viewer_ui::Input::Mouse(button) => Some(button),
                _ => None,
            })
            .expect("a mouse button selects");
        let anchor_dir = grabbed_world_start.normalize();
        {
            let mut selection = app.world_mut().resource_mut::<SelectionState>();
            selection.placeables.insert(placeable);
            selection.selected.insert(billboard_image_id);
            selection.press = Some(PressState::new(PressKind::Item {
                grabbed: Grabbed::Placeable {
                    entity: placeable,
                    grab_local,
                    release: ClickRelease::Keep,
                },
                pressed_at_seconds: 0.0,
                accumulated_motion: SELECTION_DRAG_MOTION_THRESHOLD,
                dragging: true,
                drag_anchor_direction: anchor_dir,
                last_cursor_direction: anchor_dir,
                last_camera_position: Vec3::ZERO,
                last_camera_rotation: Quat::IDENTITY,
                last_pointer_logical: Some(start_screen),
                was_look_dragging: false,
            }));
            let mut buttons = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            buttons.press(select);
            buttons.clear();
        }

        let spacing_before = p_placeable_start.distance(p_billboard_start);

        // One inward wheel step must stop at `min_distance` for the nearest
        // member without pulling the billboard inside 4.68, while keeping
        // rigid spacing and keeping the grabbed point on the cursor ray.
        app.world_mut().write_message(MouseWheel {
            unit: bevy::input::mouse::MouseScrollUnit::Line,
            x: 0.0,
            y: -1.0,
            window: window_entity,
        });
        app.update();

        let p_after_in = *app.world().get::<Transform>(placeable).unwrap();
        let b_after_in = *app.world().get::<Transform>(billboard).unwrap();
        assert!(
            b_after_in.translation.length() >= min_distance - 1e-4,
            "inward wheel with off-center Placeable must never pull co-selected billboard inside min_distance ({} < {min_distance})",
            b_after_in.translation.length()
        );
        assert!(
            (p_after_in.translation.distance(b_after_in.translation) - spacing_before).abs() < 1e-3,
            "mixed-selection wheel scroll must preserve rigid pairwise spacing"
        );
        let grab_after_in = p_after_in.transform_point(grab_local.extend(0.0));
        assert!(
            grab_after_in.normalize().dot(anchor_dir) > 0.9999,
            "grabbed off-center point must remain strictly on the cursor ray"
        );

        // One outward wheel step pushes the mixed selection smoothly away.
        app.world_mut().write_message(MouseWheel {
            unit: bevy::input::mouse::MouseScrollUnit::Line,
            x: 0.0,
            y: 1.0,
            window: window_entity,
        });
        app.update();

        let p_after_out = *app.world().get::<Transform>(placeable).unwrap();
        let b_after_out = *app.world().get::<Transform>(billboard).unwrap();
        assert!(
            b_after_out.translation.length() > b_after_in.translation.length() + 0.5,
            "outward wheel step must move the selection away from the camera"
        );
        assert!(
            (p_after_out.translation.distance(b_after_out.translation) - spacing_before).abs()
                < 1e-3,
            "outward wheel scroll must preserve rigid pairwise spacing"
        );
    }

    #[test]
    fn deferred_restore_ordinary_look_release_preserves_free_pointer_movement() {
        use bevy::input::{mouse::MouseButtonInput, ButtonState, InputPlugin};
        use bevy::window::{CursorGrabMode, CursorOptions};

        let mut app = App::new();
        app.add_plugins((MinimalPlugins, InputPlugin))
            .add_message::<MouseMotion>()
            .add_message::<spatial_viewer_ui::WorldRightClick>()
            .init_resource::<spatial_viewer_ui::ControlBindings>()
            .init_resource::<spatial_viewer_ui::ControlInputState>()
            .init_resource::<spatial_viewer_ui::TypingFocus>()
            .init_resource::<PauseMenuState>()
            .init_resource::<UiInputCapture>()
            .init_resource::<SelectionState>()
            .init_resource::<crate::RightDragCursorState>()
            .init_resource::<crate::live_windows::ViewPointer>()
            .add_systems(
                PreUpdate,
                (
                    spatial_viewer_ui::update_ui_input_capture,
                    spatial_viewer_ui::update_control_input_state.after(bevy::input::InputSystems),
                )
                    .chain(),
            )
            .add_systems(Update, crate::manage_right_drag_cursor);
        app.world_mut()
            .resource_mut::<crate::RightDragCursorState>()
            .set_defer_cursor_restore_for_test(true);

        let mut window = Window {
            resolution: bevy::window::WindowResolution::new(1280, 720),
            ..default()
        };
        window.set_cursor_position(Some(Vec2::new(300.0, 200.0)));
        let window_entity = app
            .world_mut()
            .spawn((window, CursorOptions::default(), PrimaryWindow))
            .id();

        let look = app
            .world()
            .resource::<spatial_viewer_ui::ControlBindings>()
            .chords(Action::Look)
            .find_map(|chord| match chord.input {
                spatial_viewer_ui::Input::Mouse(button) => Some(button),
                _ => None,
            })
            .expect("look mouse binding");

        // Start and establish an ordinary look-drag with NO selection held.
        app.world_mut().write_message(MouseButtonInput {
            button: look,
            state: ButtonState::Pressed,
            window: window_entity,
        });
        app.world_mut().write_message(MouseMotion {
            delta: Vec2::new(20.0, 0.0),
        });
        app.update();
        assert!(
            app.world()
                .resource::<crate::RightDragCursorState>()
                .look_dragging(),
            "ordinary look-drag engages"
        );

        // Release right button: cursor unlocks at center and must NOT queue a
        // deferred next-frame center warp.
        app.world_mut().write_message(MouseButtonInput {
            button: look,
            state: ButtonState::Released,
            window: window_entity,
        });
        app.update();
        assert_eq!(
            app.world()
                .get::<CursorOptions>(window_entity)
                .unwrap()
                .grab_mode,
            CursorGrabMode::None
        );
        assert!(
            !app.world()
                .resource::<crate::RightDragCursorState>()
                .cursor_locked_or_restoring(),
            "ordinary look release on Windows must not queue a deferred center warp"
        );

        // Next frame: genuine free pointer movement must be preserved untouched.
        let free_pos = Vec2::new(820.0, 410.0);
        app.world_mut()
            .get_mut::<Window>(window_entity)
            .unwrap()
            .set_cursor_position(Some(free_pos));
        app.update();
        assert_eq!(
            app.world()
                .get::<Window>(window_entity)
                .unwrap()
                .cursor_position(),
            Some(free_pos),
            "post-release free pointer movement must not be discarded by a spurious center warp"
        );
    }

    #[test]
    fn off_center_placeable_wheel_drag_solves_facing_at_clamped_final_depth() {
        use bevy::camera::CameraProjection;

        // Exercise both:
        // (1) an unconstrained close-range inward wheel step (anchor 2 units away
        //     and 0.5 units below the surface middle), and
        // (2) a mixed selection where a co-selected billboard clamps the inward
        //     wheel step at `min_distance` while cursor drag + scroll occur together.
        for clamped_by_billboard in [false, true] {
            let min_distance = if clamped_by_billboard {
                crate::BILLBOARD_WORLD_SIZE
            } else {
                1.0
            };
            let grab_local = Vec2::new(0.4, -0.5);
            let bounds = Rect::from_center_size(Vec2::ZERO, Vec2::new(2.0, 1.4));
            let middle_local = bounds.center().extend(0.0);
            let p_placeable_start = if clamped_by_billboard {
                Vec3::new(1.2, -1.8, -6.5)
            } else {
                // Anchor sits ~2.0 units from camera, 0.5 units below surface middle.
                Vec3::new(-0.4, 0.0, -2.0)
            };
            let initial_rot = upright_placeable_rotation_around_anchor(
                p_placeable_start + grab_local.extend(0.0),
                grab_local.extend(0.0),
                middle_local,
                Quat::IDENTITY,
            );
            let p_billboard_start = Vec3::new(2.4, 0.0, -4.1);

            let mut point = crate::image_morph::tests::scattered(1).remove(0);
            point.position = p_billboard_start;
            let billboard_image_id = point.image_id;
            let points = vec![point.clone()];

            let mut app = App::new();
            let mut scene = crate::tests::test_scene();
            scene.billboard_world_size = min_distance;
            scene.image_points.clone_from(&points);
            let index = ImagePointIndex::new(&points);
            app.add_plugins(MinimalPlugins)
                .add_message::<MouseMotion>()
                .add_message::<MouseWheel>()
                .add_message::<PlaceableMoved>()
                .init_resource::<ButtonInput<KeyCode>>()
                .init_resource::<ButtonInput<MouseButton>>()
                .init_resource::<spatial_viewer_ui::ControlBindings>()
                .init_resource::<spatial_viewer_ui::ControlInputState>()
                .init_resource::<spatial_viewer_ui::TypingFocus>()
                .init_resource::<Assets<Image>>()
                .init_resource::<PauseMenuState>()
                .init_resource::<UiInputCapture>()
                .init_resource::<crate::RightDragCursorState>()
                .init_resource::<RenderResolutionSettings>()
                .insert_resource(BillboardFacingSettings {
                    axis: BillboardFacingAxis::All,
                })
                .insert_resource(BillboardControls::new(1, 0))
                .init_resource::<TranslateGizmo>()
                .init_resource::<FolderHandles>()
                .init_resource::<SelectionBox>()
                .init_resource::<SelectionState>()
                .insert_resource(scene)
                .insert_resource(index)
                .insert_resource(ImageLoadingState::new(Vec::new(), 1 << 30, 1, 0))
                .init_resource::<PointCloud>()
                .insert_resource(NavigationTargets::from_positions([]))
                .init_resource::<CatalogLoadTask>()
                .init_resource::<FolderViewState>()
                .init_resource::<ImageMorph>()
                .init_resource::<BillboardTierStore>()
                .add_systems(Update, handle_selection_and_drag);

            let projection = PerspectiveProjection {
                fov: std::f32::consts::FRAC_PI_4,
                aspect_ratio: 1280.0 / 720.0,
                ..default()
            };
            let camera_component = Camera {
                computed: bevy::camera::ComputedCameraValues {
                    target_info: Some(bevy::camera::RenderTargetInfo {
                        physical_size: UVec2::new(1280, 720),
                        scale_factor: 1.0,
                    }),
                    clip_from_view: projection.get_clip_from_view(),
                    ..default()
                },
                ..default()
            };
            let camera_pose = GlobalTransform::from(Transform::IDENTITY);
            app.world_mut().spawn((
                FlyCamera {
                    yaw: 0.0,
                    pitch: 0.0,
                    sensitivity: 0.002,
                    velocity: Vec3::ZERO,
                    velocity_response: 6.5,
                },
                camera_component.clone(),
                Projection::Perspective(projection),
                Transform::IDENTITY,
                camera_pose,
            ));

            let placeable_transform =
                Transform::from_translation(p_placeable_start).with_rotation(initial_rot);
            let grabbed_world_start = placeable_transform.transform_point(grab_local.extend(0.0));
            let start_screen = camera_component
                .world_to_viewport(&camera_pose, grabbed_world_start)
                .expect("grabbed point in view");
            let mut window = Window {
                resolution: bevy::window::WindowResolution::new(1280, 720),
                ..default()
            };
            window.set_cursor_position(Some(start_screen));
            let window_entity = app.world_mut().spawn((window, PrimaryWindow)).id();

            let placeable = app
                .world_mut()
                .spawn((
                    placeable_transform,
                    GlobalTransform::from(placeable_transform),
                    InheritedVisibility::VISIBLE,
                    Placeable {
                        grab: Rect::from_center_size(Vec2::new(0.0, -0.5), Vec2::new(2.0, 0.3)),
                        bounds,
                    },
                ))
                .id();
            let billboard = if clamped_by_billboard {
                Some(crate::image_loading::make_test_resident(app.world_mut(), point).0)
            } else {
                None
            };

            let select = app
                .world()
                .resource::<spatial_viewer_ui::ControlBindings>()
                .chords(Action::Select)
                .find_map(|chord| match chord.input {
                    spatial_viewer_ui::Input::Mouse(button) => Some(button),
                    _ => None,
                })
                .expect("a mouse button selects");
            let anchor_dir = grabbed_world_start.normalize();
            {
                let mut selection = app.world_mut().resource_mut::<SelectionState>();
                selection.placeables.insert(placeable);
                if clamped_by_billboard {
                    selection.selected.insert(billboard_image_id);
                }
                selection.press = Some(PressState::new(PressKind::Item {
                    grabbed: Grabbed::Placeable {
                        entity: placeable,
                        grab_local,
                        release: ClickRelease::Keep,
                    },
                    pressed_at_seconds: 0.0,
                    accumulated_motion: SELECTION_DRAG_MOTION_THRESHOLD,
                    dragging: true,
                    drag_anchor_direction: anchor_dir,
                    last_cursor_direction: anchor_dir,
                    last_camera_position: Vec3::ZERO,
                    last_camera_rotation: Quat::IDENTITY,
                    last_pointer_logical: Some(start_screen),
                    was_look_dragging: false,
                }));
                let mut buttons = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
                buttons.press(select);
                buttons.clear();
            }

            let spacing_before = p_placeable_start.distance(p_billboard_start);
            let target_screen = if clamped_by_billboard {
                start_screen + Vec2::new(90.0, -40.0)
            } else {
                start_screen
            };
            app.world_mut()
                .get_mut::<Window>(window_entity)
                .unwrap()
                .set_cursor_position(Some(target_screen));
            app.world_mut().write_message(MouseWheel {
                unit: bevy::input::mouse::MouseScrollUnit::Line,
                x: 0.0,
                y: -1.0,
                window: window_entity,
            });
            app.update();

            let p_after = *app.world().get::<Transform>(placeable).unwrap();
            let grab_after = p_after.transform_point(grab_local.extend(0.0));
            let middle_after = p_after.transform_point(middle_local);
            let expected_ray = camera_component
                .viewport_to_world(&camera_pose, target_screen)
                .expect("target cursor ray");
            assert!(
                grab_after.normalize().dot(*expected_ray.direction) > 0.99999,
                "grabbed point must stay glued to cursor ray on wheel-drag frame (clamped={clamped_by_billboard})"
            );

            let face_normal = (p_after.rotation * Vec3::Z).normalize();
            let to_camera = (-middle_after).normalize();
            assert!(
                face_normal.dot(to_camera) > 0.99999,
                "surface middle must face the camera at final clamped depth (clamped={clamped_by_billboard}, dot={}, angle_deg={})",
                face_normal.dot(to_camera),
                face_normal.angle_between(to_camera).to_degrees()
            );
            assert!(
                (p_after.rotation * Vec3::X).y.abs() < 1e-5,
                "surface must stay strictly level with zero roll (clamped={clamped_by_billboard})"
            );
            assert!(
                (p_after.rotation * Vec3::Y).y > 0.0,
                "surface must stay upright (clamped={clamped_by_billboard})"
            );

            if let Some(billboard_entity) = billboard {
                let b_after = *app.world().get::<Transform>(billboard_entity).unwrap();
                assert!(
                    b_after.translation.length() >= min_distance - 1e-4,
                    "co-selected billboard must respect min_distance ({} < {min_distance})",
                    b_after.translation.length()
                );
                assert!(
                    (p_after.translation.distance(b_after.translation) - spacing_before).abs()
                        < 1e-3,
                    "wheel-drag frame must preserve rigid pairwise spacing"
                );
            }
        }

        // Close-range shipped-gallery geometry regression: grab 0.7 units off
        // center on the drag bar (bar_drop ~ 2.2 below surface middle) with a
        // large 32.1-degree cursor-ray swing at close range (where fixed-point
        // iteration stalled ~48.8 deg off target). Closed-form anchor solving
        // must align the surface middle squarely to the camera with zero roll.
        let gallery_geom = crate::discover_world::gallery_geometry(
            crate::discover_world::DISCOVER_UI_LOGICAL_SIZE,
            crate::BILLBOARD_WORLD_SIZE,
        );
        let grab_local = Vec2::new(0.7, 0.0);
        let middle_local = gallery_geom.placeable().bounds.center().extend(0.0);
        let start_anchor = Vec3::new(0.7, -gallery_geom.bar_drop, -3.1);
        let swing_rot = Quat::from_rotation_y(32.1_f32.to_radians());
        let swung_anchor = swing_rot * start_anchor;
        let solved = upright_placeable_rotation_around_anchor(
            swung_anchor,
            grab_local.extend(0.0),
            middle_local,
            Quat::IDENTITY,
        );
        let middle_world = swung_anchor + solved * (middle_local - grab_local.extend(0.0));
        let face_normal = (solved * Vec3::Z).normalize();
        let to_camera = (-middle_world).normalize();
        assert!(
            face_normal.dot(to_camera) > 0.99999,
            "close-range shipped-gallery 32.1-deg drag must face camera exactly (angle_deg={})",
            face_normal.angle_between(to_camera).to_degrees()
        );
        assert!(
            (solved * Vec3::X).y.abs() < 1e-5,
            "close-range shipped-gallery drag must have zero roll"
        );
        assert!(
            (solved * Vec3::Y).y > 0.0,
            "close-range shipped-gallery drag must stay upright"
        );

        // Regression: shipped gallery geometry grabbed 0.7 units off center with
        // a co-selected billboard sitting right at `min_distance` (4.680), then
        // swung 20 degrees with one inward wheel step. Rotation shift alone would
        // pull the billboard below 4.680 at zero wheel, so the depth solver must
        // find a feasible outward depth along the cursor ray that keeps the
        // billboard >= 4.680 while preserving facing, cursor alignment, and
        // rigid pairwise spacing.
        let min_distance = crate::BILLBOARD_WORLD_SIZE;
        let gallery_placeable = gallery_geom.placeable();
        let gallery_start_pos = Vec3::new(0.0, -gallery_geom.bar_drop, -7.0);
        let gallery_start_rot = upright_placeable_rotation_around_anchor(
            gallery_start_pos + grab_local.extend(0.0),
            grab_local.extend(0.0),
            middle_local,
            Quat::IDENTITY,
        );
        let billboard_start_pos = Vec3::new(
            min_distance * 0.45,
            0.0,
            -(min_distance * min_distance - (min_distance * 0.45).powi(2)).sqrt(),
        );
        assert!((billboard_start_pos.length() - min_distance).abs() < 1e-4);

        let mut pt = crate::image_morph::tests::scattered(1).remove(0);
        pt.position = billboard_start_pos;
        let bb_id = pt.image_id;
        let pts = vec![pt.clone()];

        let mut app = App::new();
        let mut scene = crate::tests::test_scene();
        scene.billboard_world_size = min_distance;
        scene.image_points.clone_from(&pts);
        let index = ImagePointIndex::new(&pts);
        app.add_plugins(MinimalPlugins)
            .add_message::<MouseMotion>()
            .add_message::<MouseWheel>()
            .add_message::<PlaceableMoved>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<spatial_viewer_ui::ControlBindings>()
            .init_resource::<spatial_viewer_ui::ControlInputState>()
            .init_resource::<spatial_viewer_ui::TypingFocus>()
            .init_resource::<Assets<Image>>()
            .init_resource::<PauseMenuState>()
            .init_resource::<UiInputCapture>()
            .init_resource::<crate::RightDragCursorState>()
            .init_resource::<RenderResolutionSettings>()
            .insert_resource(BillboardFacingSettings {
                axis: BillboardFacingAxis::All,
            })
            .insert_resource(BillboardControls::new(1, 0))
            .init_resource::<TranslateGizmo>()
            .init_resource::<FolderHandles>()
            .init_resource::<SelectionBox>()
            .init_resource::<SelectionState>()
            .insert_resource(scene)
            .insert_resource(index)
            .insert_resource(ImageLoadingState::new(Vec::new(), 1 << 30, 1, 0))
            .init_resource::<PointCloud>()
            .insert_resource(NavigationTargets::from_positions([]))
            .init_resource::<CatalogLoadTask>()
            .init_resource::<FolderViewState>()
            .init_resource::<ImageMorph>()
            .init_resource::<BillboardTierStore>()
            .add_systems(Update, handle_selection_and_drag);

        let projection = PerspectiveProjection {
            fov: std::f32::consts::FRAC_PI_4,
            aspect_ratio: 16.0 / 9.0,
            ..default()
        };
        let camera_component = Camera {
            computed: bevy::camera::ComputedCameraValues {
                target_info: Some(bevy::camera::RenderTargetInfo {
                    physical_size: UVec2::new(1920, 1080),
                    scale_factor: 1.0,
                }),
                clip_from_view: projection.get_clip_from_view(),
                ..default()
            },
            ..default()
        };
        let camera_pose = GlobalTransform::from(Transform::IDENTITY);
        app.world_mut().spawn((
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.002,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            },
            camera_component.clone(),
            Projection::Perspective(projection),
            Transform::IDENTITY,
            camera_pose,
        ));

        let gallery_tf =
            Transform::from_translation(gallery_start_pos).with_rotation(gallery_start_rot);
        let grab_world_0 = gallery_tf.transform_point(grab_local.extend(0.0));
        let start_screen = camera_component
            .world_to_viewport(&camera_pose, grab_world_0)
            .expect("gallery bar start in view");
        let target_world_dir = Quat::from_rotation_y(-20.0_f32.to_radians()) * grab_world_0;
        let target_screen = camera_component
            .world_to_viewport(&camera_pose, target_world_dir)
            .expect("20-deg swung bar target in view");

        let mut window = Window {
            resolution: bevy::window::WindowResolution::new(1920, 1080),
            ..default()
        };
        window.set_cursor_position(Some(start_screen));
        let window_entity = app.world_mut().spawn((window, PrimaryWindow)).id();

        let gallery_entity = app
            .world_mut()
            .spawn((
                gallery_tf,
                GlobalTransform::from(gallery_tf),
                InheritedVisibility::VISIBLE,
                gallery_placeable,
            ))
            .id();
        let (bb_entity, _) = crate::image_loading::make_test_resident(app.world_mut(), pt);

        let select = app
            .world()
            .resource::<spatial_viewer_ui::ControlBindings>()
            .chords(Action::Select)
            .find_map(|chord| match chord.input {
                spatial_viewer_ui::Input::Mouse(button) => Some(button),
                _ => None,
            })
            .expect("select mouse binding");
        let anchor_dir_0 = grab_world_0.normalize();
        {
            let mut selection = app.world_mut().resource_mut::<SelectionState>();
            selection.placeables.insert(gallery_entity);
            selection.selected.insert(bb_id);
            selection.press = Some(PressState::new(PressKind::Item {
                grabbed: Grabbed::Placeable {
                    entity: gallery_entity,
                    grab_local,
                    release: ClickRelease::Keep,
                },
                pressed_at_seconds: 0.0,
                accumulated_motion: SELECTION_DRAG_MOTION_THRESHOLD,
                dragging: true,
                drag_anchor_direction: anchor_dir_0,
                last_cursor_direction: anchor_dir_0,
                last_camera_position: Vec3::ZERO,
                last_camera_rotation: Quat::IDENTITY,
                last_pointer_logical: Some(start_screen),
                was_look_dragging: false,
            }));
            let mut buttons = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            buttons.press(select);
            buttons.clear();
        }

        let spacing_0 = gallery_start_pos.distance(billboard_start_pos);
        app.world_mut()
            .get_mut::<Window>(window_entity)
            .unwrap()
            .set_cursor_position(Some(target_screen));
        app.world_mut().write_message(MouseWheel {
            unit: bevy::input::mouse::MouseScrollUnit::Line,
            x: 0.0,
            y: -1.0,
            window: window_entity,
        });
        app.update();

        let g_after = *app.world().get::<Transform>(gallery_entity).unwrap();
        let b_after = *app.world().get::<Transform>(bb_entity).unwrap();
        assert!(
            b_after.translation.length() >= min_distance - 1e-4,
            "20-deg swing + inward wheel must never pull co-selected billboard inside min_distance ({} < {min_distance})",
            b_after.translation.length()
        );
        assert!(
            (g_after.translation.distance(b_after.translation) - spacing_0).abs() < 1e-3,
            "feasible outward depth must preserve rigid pairwise spacing"
        );
        let grab_after = g_after.transform_point(grab_local.extend(0.0));
        let expected_ray = camera_component
            .viewport_to_world(&camera_pose, target_screen)
            .expect("target ray");
        assert!(
            grab_after.normalize().dot(*expected_ray.direction) > 0.99999,
            "feasible outward depth must keep grabbed point glued to cursor ray"
        );
        let mid_after = g_after.transform_point(middle_local);
        let normal_after = (g_after.rotation * Vec3::Z).normalize();
        assert!(
            normal_after.dot((-mid_after).normalize()) > 0.99999,
            "gallery middle must face camera squarely at feasible depth"
        );
        assert!(
            (g_after.rotation * Vec3::X).y.abs() < 1e-5 && (g_after.rotation * Vec3::Y).y > 0.0,
            "gallery must stay strictly upright with zero roll"
        );

        // Two-billboard disjoint blocked-intervals regression: Billboard A blocks
        // depths below ~7.45 while Billboard B (behind the camera along -grab_dir)
        // blocks a second deeper interval starting around depth ~8.1..17.4. The
        // solver must land in the FIRST feasible interval (~7.45) rather than
        // jumping over it into the far ~17.4 branch!
        let mut pts2 = crate::image_morph::tests::scattered(2);
        let bb_a_pos = billboard_start_pos;
        let swing_inv = Quat::from_rotation_y(20.0_f32.to_radians());
        let bb_b_pos = swing_inv * (-target_world_dir.normalize() * (min_distance + 0.72));
        pts2[0].position = bb_a_pos;
        pts2[1].position = bb_b_pos;
        let (bb_a_id, bb_b_id) = (pts2[0].image_id, pts2[1].image_id);

        let mut app2 = App::new();
        let mut scene2 = crate::tests::test_scene();
        scene2.billboard_world_size = min_distance;
        scene2.image_points.clone_from(&pts2);
        let index2 = ImagePointIndex::new(&pts2);
        app2.add_plugins(MinimalPlugins)
            .add_message::<MouseMotion>()
            .add_message::<MouseWheel>()
            .add_message::<PlaceableMoved>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<spatial_viewer_ui::ControlBindings>()
            .init_resource::<spatial_viewer_ui::ControlInputState>()
            .init_resource::<spatial_viewer_ui::TypingFocus>()
            .init_resource::<Assets<Image>>()
            .init_resource::<PauseMenuState>()
            .init_resource::<UiInputCapture>()
            .init_resource::<crate::RightDragCursorState>()
            .init_resource::<RenderResolutionSettings>()
            .insert_resource(BillboardFacingSettings {
                axis: BillboardFacingAxis::All,
            })
            .insert_resource(BillboardControls::new(1, 0))
            .init_resource::<TranslateGizmo>()
            .init_resource::<FolderHandles>()
            .init_resource::<SelectionBox>()
            .init_resource::<SelectionState>()
            .insert_resource(scene2)
            .insert_resource(index2)
            .insert_resource(ImageLoadingState::new(Vec::new(), 1 << 30, 1, 0))
            .init_resource::<PointCloud>()
            .insert_resource(NavigationTargets::from_positions([]))
            .init_resource::<CatalogLoadTask>()
            .init_resource::<FolderViewState>()
            .init_resource::<ImageMorph>()
            .init_resource::<BillboardTierStore>()
            .add_systems(Update, handle_selection_and_drag);

        app2.world_mut().spawn((
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.002,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            },
            camera_component.clone(),
            Projection::Perspective(PerspectiveProjection {
                fov: std::f32::consts::FRAC_PI_4,
                aspect_ratio: 16.0 / 9.0,
                ..default()
            }),
            Transform::IDENTITY,
            camera_pose,
        ));
        let mut window2 = Window {
            resolution: bevy::window::WindowResolution::new(1920, 1080),
            ..default()
        };
        window2.set_cursor_position(Some(start_screen));
        let window2_entity = app2.world_mut().spawn((window2, PrimaryWindow)).id();
        let gallery2 = app2
            .world_mut()
            .spawn((
                gallery_tf,
                GlobalTransform::from(gallery_tf),
                InheritedVisibility::VISIBLE,
                gallery_geom.placeable(),
            ))
            .id();
        let (bb_a_ent, _) =
            crate::image_loading::make_test_resident(app2.world_mut(), pts2[0].clone());
        let (bb_b_ent, _) =
            crate::image_loading::make_test_resident(app2.world_mut(), pts2[1].clone());
        {
            let mut selection = app2.world_mut().resource_mut::<SelectionState>();
            selection.placeables.insert(gallery2);
            selection.selected.insert(bb_a_id);
            selection.selected.insert(bb_b_id);
            selection.press = Some(PressState::new(PressKind::Item {
                grabbed: Grabbed::Placeable {
                    entity: gallery2,
                    grab_local,
                    release: ClickRelease::Keep,
                },
                pressed_at_seconds: 0.0,
                accumulated_motion: SELECTION_DRAG_MOTION_THRESHOLD,
                dragging: true,
                drag_anchor_direction: anchor_dir_0,
                last_cursor_direction: anchor_dir_0,
                last_camera_position: Vec3::ZERO,
                last_camera_rotation: Quat::IDENTITY,
                last_pointer_logical: Some(start_screen),
                was_look_dragging: false,
            }));
            let mut buttons = app2.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            buttons.press(select);
            buttons.clear();
        }

        let spacing_ab_0 = bb_a_pos.distance(bb_b_pos);
        app2.world_mut()
            .get_mut::<Window>(window2_entity)
            .unwrap()
            .set_cursor_position(Some(target_screen));
        app2.world_mut().write_message(MouseWheel {
            unit: bevy::input::mouse::MouseScrollUnit::Line,
            x: 0.0,
            y: -1.0,
            window: window2_entity,
        });
        app2.update();

        let g2 = *app2.world().get::<Transform>(gallery2).unwrap();
        let ba2 = *app2.world().get::<Transform>(bb_a_ent).unwrap();
        let bb2 = *app2.world().get::<Transform>(bb_b_ent).unwrap();
        let grab2_depth = g2.transform_point(grab_local.extend(0.0)).length();
        assert!(
            ba2.translation.length() >= min_distance - 1e-4
                && bb2.translation.length() >= min_distance - 1e-4,
            "both co-selected billboards must clear min_distance (a={}, b={})",
            ba2.translation.length(),
            bb2.translation.length()
        );
        assert!(
            grab2_depth < 8.0,
            "solver must land in the FIRST feasible depth interval (~7.45), not skip past billboard B's blocked interval (got depth={grab2_depth:.4})"
        );
        assert!(
            (ba2.translation.distance(bb2.translation) - spacing_ab_0).abs() < 1e-3,
            "two-billboard drag must preserve rigid pairwise spacing"
        );
        assert!(
            g2.transform_point(grab_local.extend(0.0))
                .normalize()
                .dot(*expected_ray.direction)
                > 0.99999,
            "two-billboard drag must keep grabbed point glued to cursor ray"
        );

        // 12-billboard stacked-intervals regression: even when 12 co-selected
        // billboards block staggered intervals along the cursor ray, the sweep
        // must never exhaust early and leave any billboard inside `min_distance`.
        let mut pts12 = crate::image_morph::tests::scattered(12);
        let dir_after = target_world_dir.normalize();
        for (idx, pt) in pts12.iter_mut().enumerate() {
            let offset_along = -(min_distance + 0.35 + (idx as f32) * 0.55);
            pt.position = swing_inv
                * (dir_after * offset_along + Vec3::new(0.0, 0.2 * (idx as f32 - 5.5), 0.0));
        }
        let mut app12 = App::new();
        let mut scene12 = crate::tests::test_scene();
        scene12.billboard_world_size = min_distance;
        scene12.image_points.clone_from(&pts12);
        let index12 = ImagePointIndex::new(&pts12);
        app12
            .add_plugins(MinimalPlugins)
            .add_message::<MouseMotion>()
            .add_message::<MouseWheel>()
            .add_message::<PlaceableMoved>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<spatial_viewer_ui::ControlBindings>()
            .init_resource::<spatial_viewer_ui::ControlInputState>()
            .init_resource::<spatial_viewer_ui::TypingFocus>()
            .init_resource::<Assets<Image>>()
            .init_resource::<PauseMenuState>()
            .init_resource::<UiInputCapture>()
            .init_resource::<crate::RightDragCursorState>()
            .init_resource::<RenderResolutionSettings>()
            .insert_resource(BillboardFacingSettings {
                axis: BillboardFacingAxis::All,
            })
            .insert_resource(BillboardControls::new(1, 0))
            .init_resource::<TranslateGizmo>()
            .init_resource::<FolderHandles>()
            .init_resource::<SelectionBox>()
            .init_resource::<SelectionState>()
            .insert_resource(scene12)
            .insert_resource(index12)
            .insert_resource(ImageLoadingState::new(Vec::new(), 1 << 30, 1, 0))
            .init_resource::<PointCloud>()
            .insert_resource(NavigationTargets::from_positions([]))
            .init_resource::<CatalogLoadTask>()
            .init_resource::<FolderViewState>()
            .init_resource::<ImageMorph>()
            .init_resource::<BillboardTierStore>()
            .add_systems(Update, handle_selection_and_drag);
        app12.world_mut().spawn((
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.002,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            },
            camera_component.clone(),
            Projection::Perspective(PerspectiveProjection {
                fov: std::f32::consts::FRAC_PI_4,
                aspect_ratio: 16.0 / 9.0,
                ..default()
            }),
            Transform::IDENTITY,
            camera_pose,
        ));
        let mut window12 = Window {
            resolution: bevy::window::WindowResolution::new(1920, 1080),
            ..default()
        };
        window12.set_cursor_position(Some(start_screen));
        let window12_entity = app12.world_mut().spawn((window12, PrimaryWindow)).id();
        let gallery12 = app12
            .world_mut()
            .spawn((
                gallery_tf,
                GlobalTransform::from(gallery_tf),
                InheritedVisibility::VISIBLE,
                gallery_geom.placeable(),
            ))
            .id();
        let mut bb12_entities = Vec::new();
        for pt in &pts12 {
            let (ent, _) = crate::image_loading::make_test_resident(app12.world_mut(), pt.clone());
            bb12_entities.push((ent, pt.image_id, pt.position.length().min(min_distance)));
        }
        {
            let mut selection = app12.world_mut().resource_mut::<SelectionState>();
            selection.placeables.insert(gallery12);
            for &(_, id, _) in &bb12_entities {
                selection.selected.insert(id);
            }
            selection.press = Some(PressState::new(PressKind::Item {
                grabbed: Grabbed::Placeable {
                    entity: gallery12,
                    grab_local,
                    release: ClickRelease::Keep,
                },
                pressed_at_seconds: 0.0,
                accumulated_motion: SELECTION_DRAG_MOTION_THRESHOLD,
                dragging: true,
                drag_anchor_direction: anchor_dir_0,
                last_cursor_direction: anchor_dir_0,
                last_camera_position: Vec3::ZERO,
                last_camera_rotation: Quat::IDENTITY,
                last_pointer_logical: Some(start_screen),
                was_look_dragging: false,
            }));
            let mut buttons = app12.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            buttons.press(select);
            buttons.clear();
        }
        app12
            .world_mut()
            .get_mut::<Window>(window12_entity)
            .unwrap()
            .set_cursor_position(Some(target_screen));
        app12.world_mut().write_message(MouseWheel {
            unit: bevy::input::mouse::MouseScrollUnit::Line,
            x: 0.0,
            y: 1.0,
            window: window12_entity,
        });
        app12.update();
        for (ent, _, floor) in bb12_entities {
            let tf = *app12.world().get::<Transform>(ent).unwrap();
            assert!(
                tf.translation.length() >= floor - 1e-4,
                "12-billboard drag must never leave any member inside its distance floor ({} < {floor})",
                tf.translation.length()
            );
        }
    }
}
