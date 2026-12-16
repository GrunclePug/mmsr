//! Loading a catalog and turning it into the live scene.
//!
//! A load runs on a background thread that streams NDJSON snapshots from the
//! API; each snapshot is a complete view of everything discovered so
//! far, so coordinates move as dimension extents grow. Whatever can be
//! derived without ECS or asset access (bounds, billboard points, the point
//! cloud partition, the pending spatial index) is computed off-thread in
//! [`PreparedProjection`] so the main thread only has to swap the results in.
//!
//! Applying a snapshot avoids a full teardown whenever it can:
//! [`projection_preserves_billboards`] checks that every retained record kept
//! its identity and label contract, and only a genuine change (new axes, a
//! changed path) tears down decoded textures. Positions are pinned per image
//! for the lifetime of a load by [`stabilize_streamed_projection_positions`],
//! so a partial catalog never shuffles the scene around the player.
//!
//! The API places points in cube units and names their groups; the viewer
//! lays them out under its own folder state ([`lay_out_points`]). Opening or
//! closing a folder re-derives the current projection on a background
//! thread ([`CatalogLoadTask::start_relayout`]) and applies it like a
//! snapshot, so textures survive.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, sync_channel, Receiver, TryRecvError};
use std::sync::{Arc, Mutex, MutexGuard};

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::render::storage::ShaderStorageBuffer;
use bevy::winit::{EventLoopProxyWrapper, WinitUserEvent};
use spatial_api::{
    CatalogStreamEvent, ControlPanel, PointStatus, ProjectionPage, ProjectionPoint,
    ProjectionRequest, SourceEntry,
};
use spatial_geometry::{bounds_of, estimate_smallest_axis_gap, Bounds3};
use spatial_viewer_ui::{
    Animation, AnimationSettings, BillboardControls, BillboardStats, ControlPanelState,
    NavigationSettings, NavigationTargets, PauseMenuState, PendingSubmit, StartMenuState,
    ViewSettings,
};

use crate::arrangement_store::{ArrangementStore, SavedCamera};
use crate::axis_gizmo::AxisGizmoLabels;
use crate::base_atlas::{
    BaseAtlasChunkEntity, BaseAtlasRenderBridge, BaseBillboardAtlas, BaseBillboardMaterial,
};
use crate::base_tile_loader::BaseTileLoader;
use crate::folders::{
    lay_out_points, BillboardGrowth, BillboardMotion, FolderLayoutInput, FolderScene,
    FolderViewState, LaidOutProjection, ManualArrangement, RetiringBillboard,
};
use crate::image_loading::{
    BillboardPoint, ImageLoadingState, MediaBillboard, PreparedPendingIndex,
};
use crate::manual_spacing::{ImagePointIndex, SelectionHighlights, SelectionState};
use crate::mid_tile_loader::MidTileLoader;
use crate::point_cloud::{
    PointCloud, PointCloudLayout, PointCloudMaterial, PointCloudPoint, PointCloudRenderBridge,
    ViewBounds,
};
use crate::scores::scored_point_color;
use crate::session_stream::SessionStreamTask;
use crate::sources_store::{assign_entry_ids, legacy_url_catalogs, local_roots, save_last_sources};
use crate::{
    axis_label, billboard_axis_labels, drop_in_background, initial_camera_distance,
    navigation_speed, place_camera_at_initial_view, place_camera_at_pose, point_cloud_point_size,
    set_scene_camera_far_plane, ExplorerScene, FlyCamera, FlyCameraProjectionQuery,
    FlyCameraTransformQuery,
};

/// Result of a background catalog load kicked off from the start menu.
pub(crate) struct LoadedCatalog {
    /// `None` for a relayout, which changes positions and nothing else.
    pub panel: Option<ControlPanel>,
    pub projection: ProjectionPage,
    pub complete: bool,
    pub roots: Option<Vec<String>>,
}

/// Everything a scene needs from a projection that can be derived without
/// touching ECS or assets. Built on the catalog load thread so applying a
/// snapshot on the main thread costs O(chunks), not O(points).
pub(crate) struct PreparedProjection {
    pub panel: Option<ControlPanel>,
    pub projection: ProjectionPage,
    pub complete: bool,
    pub roots: Option<Vec<String>>,
    /// The folder state `image_points` were laid out under; a snapshot
    /// prepared under an outdated one is re-derived.
    folders: FolderScene,
    /// Likewise the [`ManualArrangement`] revision.
    arrangement_revision: u64,
    bounds: Bounds3,
    image_points: Vec<BillboardPoint>,
    nearest_gap: Option<f32>,
    navigation_targets: NavigationTargets,
    point_index: ImagePointIndex,
    metadata_slots: ProjectionMetadataSlots,
    point_cloud_layout: PointCloudLayout,
    /// Pending-load index over every point, used when the snapshot resets
    /// the billboard cache (first snapshot or changed identity contract).
    /// Streaming snapshots that preserve billboards reconcile in place
    /// instead and leave this unused.
    pending_index: PreparedPendingIndex,
}

impl PreparedProjection {
    pub(crate) fn new(loaded: LoadedCatalog, input: &FolderLayoutInput) -> Self {
        let projection = loaded.projection;
        let LaidOutProjection {
            points: image_points,
            folders,
        } = lay_out_points(&projection, input);
        let positions = || image_points.iter().map(|point| point.position);
        let bounds = bounds_of(positions());
        let nearest_gap = estimate_smallest_axis_gap(positions());
        let navigation_targets = NavigationTargets::from_positions(positions());
        let point_index = ImagePointIndex::new(&image_points);
        let metadata_slots = ProjectionMetadataSlots::new(&projection, &image_points, &folders);
        let point_cloud_layout = PointCloudLayout::new(
            point_cloud_points(&image_points),
            point_cloud_point_size(&bounds),
        );
        let pending_index = PreparedPendingIndex::new(image_points.clone());
        Self {
            panel: loaded.panel,
            projection,
            complete: loaded.complete,
            roots: loaded.roots,
            folders,
            arrangement_revision: input.arrangement.revision,
            bounds,
            image_points,
            nearest_gap,
            navigation_targets,
            point_index,
            metadata_slots,
            point_cloud_layout,
            pending_index,
        }
    }

    /// Re-derives the snapshot under `input`. O(points), so callers reserve
    /// it for the rare case of a manual drag or a folder change while a
    /// snapshot was in flight.
    fn relaid_out(self, input: &FolderLayoutInput) -> Self {
        Self::new(
            LoadedCatalog {
                panel: self.panel,
                projection: self.projection,
                complete: self.complete,
                roots: self.roots,
            },
            input,
        )
    }
}

#[derive(Resource, Default)]
pub(crate) struct DynamicSources(pub bool);

fn with_catalog_sources(
    request: ProjectionRequest,
    sources: &[SourceEntry],
    dynamic: bool,
) -> ProjectionRequest {
    if dynamic {
        request.with_sources(sources.to_vec())
    } else {
        request
            .with_roots(local_roots(sources))
            .with_url_catalogs(legacy_url_catalogs(sources))
    }
}

/// Receiver for the catalog load running on a background thread, so the
/// blocking HTTP requests cannot freeze the UI. The `Mutex` only satisfies
/// the `Sync` bound resources need; systems access it via `get_mut`.
///
/// The load thread also owns streamed-position stabilisation and the
/// derived-data precomputation ([`PreparedProjection`]).
#[derive(Resource, Default)]
pub(crate) struct CatalogLoadTask {
    receiver: Mutex<Option<Receiver<Result<PreparedProjection, String>>>>,
    first_snapshot: bool,
    catalog: bool,
    /// Control submissions waiting for the in-flight load to finish, oldest
    /// first. A newer one for the same control replaces the last in line.
    pending_submits: VecDeque<PendingSubmit>,
    /// The [`PendingSubmit::seq`] the running load answers, when it is a
    /// control submission rather than a catalog load or relayout.
    answering_submit: Option<u64>,
    /// Newest [`PendingSubmit::seq`] dropped without an answer, settled on
    /// the next control poll.
    abandoned_submit: Option<u64>,
    /// What the user arranged by hand since this load began, laid out over
    /// every later snapshot of it and every folder change.
    arrangement: Arc<Mutex<ManualArrangement>>,
    /// The sources the current catalog was loaded with. Control changes send
    /// these rather than the screen's list: only a load fetches, so a source
    /// added since has nothing to show until the next one.
    loaded_sources: Vec<SourceEntry>,
    /// Set while a catalog load runs, to remember its sources for the next
    /// launch once it completes.
    sources_to_remember: Option<Vec<SourceEntry>>,
    /// Shared with the running catalog load's stream thread.
    stream: Option<Arc<CatalogStreamControl>>,
}

/// What a catalog load's stream thread and the main thread share: whether
/// the viewer gave the load up, and what the server last said it is doing.
#[derive(Default)]
pub(crate) struct CatalogStreamControl {
    stopped: AtomicBool,
    progress: Mutex<Option<String>>,
}

impl CatalogStreamControl {
    fn stop(&self) {
        self.stopped.store(true, Ordering::Relaxed);
    }

    fn stopped(&self) -> bool {
        self.stopped.load(Ordering::Relaxed)
    }

    fn report_progress(&self, message: String) {
        *self.progress.lock().expect("catalog progress lock") = Some(message);
    }

    fn take_progress(&self) -> Option<String> {
        self.progress.lock().expect("catalog progress lock").take()
    }
}

impl CatalogLoadTask {
    pub(crate) fn arrangement(&self) -> MutexGuard<'_, ManualArrangement> {
        self.arrangement.lock().expect("manual arrangement lock")
    }

    /// Gives up whatever is in flight: a catalog load's stream closes at its
    /// next event or heartbeat, which cancels the load on the server, and a
    /// pending relayout or control submission is dropped. What already
    /// arrived stays on screen.
    pub(crate) fn stop(&mut self) {
        if let Some(stream) = self.stream.take() {
            stream.stop();
        }
        *self.receiver.get_mut().expect("catalog load task lock") = None;
        let queued = self.pending_submits.drain(..).map(|submit| submit.seq);
        let newest_dropped = queued.chain(self.answering_submit.take()).max();
        self.abandoned_submit = self.abandoned_submit.max(newest_dropped);
    }

    /// The sources to remember for the next launch, once, when the load that
    /// named them has succeeded.
    pub(crate) fn take_sources_to_remember(&mut self) -> Option<Vec<SourceEntry>> {
        self.sources_to_remember.take()
    }

    /// No load or relayout is in flight.
    pub(crate) fn is_idle(&mut self) -> bool {
        self.receiver
            .get_mut()
            .expect("catalog load task lock")
            .is_none()
    }

    /// Re-derives `projection` under `input` on a background thread. It
    /// arrives through [`poll_catalog_load_task`] as a snapshot that changes
    /// which images show and where, and nothing else. Only call while idle.
    pub(crate) fn start_relayout(&mut self, projection: ProjectionPage, input: FolderLayoutInput) {
        let relayout = LoadedCatalog {
            panel: None,
            projection,
            complete: true,
            roots: None,
        };
        let (sender, receiver) = sync_channel(1);
        std::thread::spawn(move || {
            let _ = sender.send(Ok(PreparedProjection::new(relayout, &input)));
        });
        *self.receiver.get_mut().expect("catalog load task lock") = Some(receiver);
        self.first_snapshot = false;
        self.catalog = false;
    }
}

/// Runs on the catalog load thread: pins every ungrouped image to its first
/// streamed coordinate, then derives the scene data the main thread would
/// otherwise compute per snapshot. Returns `false` when the viewer dropped
/// the load.
pub(crate) fn prepare_loaded_catalog(
    sender: &std::sync::mpsc::SyncSender<Result<PreparedProjection, String>>,
    stable_positions: &mut StablePositions,
    mut loaded: LoadedCatalog,
    input: &FolderLayoutInput,
) -> bool {
    stabilize_streamed_projection_positions(&mut loaded.projection, stable_positions);
    sender
        .send(Ok(PreparedProjection::new(loaded, input)))
        .is_ok()
}

/// Exact world-space camera state written by automatic placement. While the
/// live camera still holds these exact values, no user camera edit has
/// happened yet, so `remember_camera_pose` skips saving (preventing both
/// premature default-pose saves and `(origin + pos) - origin` rounding echo).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PlacedCamera {
    pub translation: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub base_speed: f32,
}

/// Lifetime guard for automatic player placement. The camera may be placed
/// when the first non-empty coordinate set arrives, but catalog streaming,
/// reloads, and projection changes never own its position afterward.
#[derive(Resource, Default)]
pub(crate) struct InitialPlayerPlacement {
    pub positioned: bool,
    /// Where the camera was left in the view being loaded, placed instead of
    /// the initial view.
    pub remembered: Option<SavedCamera>,
    /// The exact camera state written by the most recent automatic placement,
    /// cleared once the camera moves or its speed changes.
    pub placed: Option<PlacedCamera>,
}

impl InitialPlayerPlacement {
    /// The camera stands where the current view put it: no load is still
    /// to place it.
    pub(crate) fn settled(&self) -> bool {
        self.positioned && self.remembered.is_none()
    }

    pub(crate) fn reset(&mut self, remembered: Option<SavedCamera>) {
        self.positioned = false;
        self.remembered = remembered;
        self.placed = None;
    }

    pub(crate) fn record_placed(
        &mut self,
        translation: Vec3,
        yaw: f32,
        pitch: f32,
        base_speed: f32,
    ) {
        self.placed = Some(PlacedCamera {
            translation,
            yaw,
            pitch,
            base_speed,
        });
    }

    pub(crate) fn for_projection(
        &mut self,
        has_points: bool,
        complete: bool,
        camera: Option<(&Transform, &FlyCamera)>,
        base_speed: f32,
    ) -> Option<PlayerPlacement> {
        if !has_points {
            return None;
        }
        if self.positioned
            && camera.is_some_and(|(transform, camera)| {
                !self.untouched(transform.translation, camera.yaw, camera.pitch, base_speed)
            })
        {
            self.remembered = None;
        }
        if complete {
            if let Some(saved) = self.remembered.take() {
                self.positioned = true;
                return Some(PlayerPlacement::Remembered(saved));
            }
        }
        if self.positioned {
            return None;
        }
        // Keep the first arriving images in view while the saved location
        // may still be empty. A settled load can restore the saved pose.
        self.positioned = true;
        Some(PlayerPlacement::Initial)
    }

    /// True before the view has placed the camera, or while the camera still
    /// sits at the exact automatically placed pose.
    pub(crate) fn untouched(
        &self,
        translation: Vec3,
        yaw: f32,
        pitch: f32,
        base_speed: f32,
    ) -> bool {
        !self.positioned
            || self.placed
                == Some(PlacedCamera {
                    translation,
                    yaw,
                    pitch,
                    base_speed,
                })
    }
}

/// Where a load puts the camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum PlayerPlacement {
    /// Looking at the first image, as a catalog first opens.
    Initial,
    /// Where it was left in this view.
    Remembered(SavedCamera),
}

/// Result of asking the OS for a folder or a file, via [`pick_folder_dialog`]
/// or [`pick_image_dialog`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FolderPickOutcome {
    Selected(String),
    Cancelled,
    Unavailable(String),
}

/// Receiver for the native folder picker dialog running on a background
/// thread.
#[derive(Resource, Default)]
pub(crate) struct FolderPickTask(pub Mutex<Option<Receiver<FolderPickOutcome>>>);

/// Folder the picker dialog opened last time, so re-opening it starts where
/// the user left off.
#[derive(Resource, Default)]
pub(crate) struct LastPickedFolder(pub Option<String>);

/// The catalog sources saved by the previous session. Consumed once by
/// `restore_last_catalog` on the first frame to kick off the initial load.
#[derive(Resource, Default)]
pub(crate) struct RestoredCatalog {
    pub sources: Vec<SourceEntry>,
    pub startup_loaded: bool,
    pub automatic_load_requested: bool,
}

/// Bundled so `poll_catalog_load_task` stays within Bevy's supported
/// system-function parameter arity.
#[derive(SystemParam)]
pub(crate) struct CatalogMenuState<'w> {
    pub(crate) start_menu: ResMut<'w, StartMenuState>,
    pub(crate) pause_menu: ResMut<'w, PauseMenuState>,
    pub(crate) initial_player_placement: ResMut<'w, InitialPlayerPlacement>,
}

/// Billboards with what a relayout moves them by: where and how large they
/// are drawn, and any motion they are already in.
type BillboardMotionQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static mut MediaBillboard,
        &'static Transform,
        &'static BillboardGrowth,
        Option<&'static mut BillboardMotion>,
    ),
    Without<FlyCamera>,
>;

#[derive(SystemParam)]
pub(crate) struct SceneReloadQueries<'w, 's> {
    /// Retained billboards spring to where a relayout moved them.
    billboard_motion: BillboardMotionQuery<'w, 's>,
    /// Whether a toggled folder's images leave in a stagger.
    animations: Res<'w, AnimationSettings>,
    pub(crate) camera: FlyCameraTransformQuery<'w, 's>,
    camera_projection: FlyCameraProjectionQuery<'w, 's>,
    pub(crate) metadata_slots: Option<ResMut<'w, ProjectionMetadataSlots>>,
    pub(crate) base_chunk_vis: Query<'w, 's, &'static mut Visibility, With<BaseAtlasChunkEntity>>,
    pub(crate) video_still_times: crate::video_controls::OptionalVideoStillTimes<'w>,
    pub(crate) simulation: Option<Res<'w, crate::scenery::Simulation>>,
}

pub(crate) type CoordinateValues = [Option<String>; 3];

#[derive(Resource)]
pub(crate) struct ProjectionMetadataSlots {
    points: HashMap<usize, usize>,
    billboards: HashMap<usize, usize>,
    folder_coordinates: Vec<[HashMap<Arc<str>, usize>; 3]>,
}

impl ProjectionMetadataSlots {
    pub(crate) fn new(
        projection: &ProjectionPage,
        billboards: &[BillboardPoint],
        folders: &FolderScene,
    ) -> Self {
        let mut slots = Self {
            points: projection
                .points
                .iter()
                .enumerate()
                .map(|(i, point)| (point.image_id, i))
                .collect(),
            billboards: billboards
                .iter()
                .enumerate()
                .map(|(i, point)| (point.image_id, i))
                .collect(),
            folder_coordinates: (0..folders.folders.len())
                .map(|_| Default::default())
                .collect(),
        };
        // Duplicate ids cannot safely address a billboard by id.
        if slots.points.len() != projection.points.len() {
            slots.points.clear();
        }
        for point in &projection.points {
            let mut folder = folders
                .folder_of(point.image_id)
                .and_then(|f| folders.index_of(&f.key));
            while let Some(index) = folder {
                for (counts, value) in slots.folder_coordinates[index]
                    .iter_mut()
                    .zip(&point.coordinate_labels)
                {
                    if let Some(value) = value {
                        *counts.entry(Arc::from(value.as_str())).or_default() += 1;
                    }
                }
                folder = folders.folders[index].parent;
            }
        }
        slots
    }

    pub(crate) fn point<'a>(
        &self,
        projection: &'a ProjectionPage,
        id: usize,
    ) -> Option<&'a ProjectionPoint> {
        projection.points.get(*self.points.get(&id)?)
    }

    fn patch_folder_coordinates(
        &mut self,
        folders: &mut FolderScene,
        image_id: usize,
        previous: &CoordinateValues,
        latest: &CoordinateValues,
    ) {
        let mut folder = folders
            .folder_of(image_id)
            .and_then(|f| folders.index_of(&f.key));
        while let Some(index) = folder {
            let current = &mut folders.folders[index];
            for axis in 0..3 {
                if previous[axis] == latest[axis] {
                    continue;
                }
                let counts = &mut self.folder_coordinates[index][axis];
                if let Some(value) = previous[axis].as_deref() {
                    if let Some(count) = counts.get_mut(value) {
                        *count -= 1;
                        if *count == 0 {
                            counts.remove(value);
                        }
                    }
                }
                if let Some(value) = latest[axis].as_deref() {
                    *counts.entry(Arc::from(value)).or_default() += 1;
                }
                current.shared_coordinates[axis] = if counts.len() == 1 {
                    counts.iter().next().and_then(|(value, count)| {
                        (*count == current.image_count).then(|| value.clone())
                    })
                } else {
                    None
                };
            }
            folder = current.parent;
        }
    }
}

impl SceneReloadQueries<'_, '_> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn patch_point_metadata(
        &mut self,
        commands: &mut Commands,
        scene: &mut ExplorerScene,
        loading: &mut ImageLoadingState,
        cloud: &mut PointCloud,
        stats: &mut BillboardStats,
        assets: &mut SceneReloadAssets,
        edits: HashMap<usize, CoordinateValues>,
        score_strength: f32,
    ) {
        let Some(slots) = self.metadata_slots.as_deref_mut() else {
            return;
        };
        for (id, previous_coordinates) in edits {
            let Some(point) = slots.point(&scene.projection, id) else {
                continue;
            };
            let coordinates = point.coordinate_labels.clone();
            if previous_coordinates != coordinates {
                slots.patch_folder_coordinates(
                    &mut scene.folders,
                    id,
                    &previous_coordinates,
                    &coordinates,
                );
            }
            let Some(&slot) = slots.billboards.get(&id) else {
                continue;
            };
            let point = slots
                .point(&scene.projection, id)
                .expect("indexed projection point");
            let drawn = &mut scene.image_points[slot];
            let previous = drawn.clone();
            drawn.update_projection_metadata(point);
            let atlas_pipeline_ready = assets
                .hero_readiness
                .as_deref()
                .is_none_or(crate::image_loading::HeroSurfaceReadinessBridge::atlas_pipeline_ready);
            let retired = patch_billboard_point_stores(
                commands,
                &previous,
                drawn,
                loading,
                cloud,
                &mut assets.images,
                &mut assets.materials,
                assets.base_atlas.as_deref_mut(),
                assets.base_loader.as_deref_mut(),
                assets.mid_loader.as_deref_mut(),
                Some(&mut self.base_chunk_vis),
                Some(&self.video_still_times),
                atlas_pipeline_ready,
                &mut assets.tiers,
            );
            if !retired {
                if let Some(entity) = loading.loaded_entity(id) {
                    if let Ok((_, mut billboard, ..)) = self.billboard_motion.get_mut(entity) {
                        loading.sync_resident_billboard_metadata(&mut billboard, drawn);
                    }
                }
            }
            if previous.is_decodable() != drawn.is_decodable() {
                if drawn.is_decodable() {
                    stats.entity_count += 1;
                } else {
                    stats.entity_count = stats.entity_count.saturating_sub(1);
                }
            }
            cloud.update_colors(&[(id, scored_point_color(drawn, score_strength))]);
        }
    }
}

/// Applies one in-place metadata patch across `BaseBillboardAtlas`,
/// `BaseTileLoader`, `ImageLoadingState`, `PointCloud`, and
/// `BillboardTierStore` while preserving the point's displayed position
/// (e.g. during a settled morph). Returns `true` if a resident Hero billboard
/// was retired and despawned.
#[allow(clippy::too_many_arguments)]
pub(crate) fn patch_billboard_point_stores(
    commands: &mut Commands,
    previous: &BillboardPoint,
    drawn: &BillboardPoint,
    loading: &mut ImageLoadingState,
    cloud: &mut PointCloud,
    images: &mut Assets<Image>,
    materials: &mut Assets<StandardMaterial>,
    mut base_atlas: Option<&mut BaseBillboardAtlas>,
    base_loader: Option<&mut BaseTileLoader>,
    mid_loader: Option<&mut MidTileLoader>,
    base_chunk_vis: Option<&mut Query<&mut Visibility, With<BaseAtlasChunkEntity>>>,
    video_still_times: Option<&crate::video_controls::OptionalVideoStillTimes>,
    atlas_pipeline_ready: bool,
    tiers: &mut crate::tier_classifier::BillboardTierStore,
) -> bool {
    let id = drawn.image_id;
    // Resolve the displayed position before patching either store so a
    // nonresident Hero that previously failed (and therefore has no
    // `loading.place_of`) retries at the settled morph's displayed position
    // instead of reverting to its catalog layout position.
    let mut drawn_at_display = drawn.clone();
    if let Some(place) = loading.place_of(id).or_else(|| tiers.position_of(id)) {
        drawn_at_display.position = place;
    }
    if previous.score.is_none() != drawn.score.is_none() {
        if let Some(atlas) = base_atlas.as_deref_mut() {
            atlas.set_score_dimmed(id, drawn.score.is_none());
        }
    }
    let visual_changed = previous.display_face_path != drawn.display_face_path
        || previous.media_rev != drawn.media_rev
        || previous.tile != drawn.tile
        || previous.status != drawn.status
        || previous.is_video != drawn.is_video;
    if !drawn_at_display.is_decodable() {
        if let Some(loader) = base_loader {
            loader.remove_point(id, tiers);
        }
        if let Some(loader) = mid_loader {
            loader.remove_point(id, tiers);
        }
        if let Some(atlas) = base_atlas.as_deref_mut() {
            atlas.invalidate_tile(id, &drawn_at_display, base_chunk_vis, tiers);
        }
        if loading.loaded_entity(id).is_none() {
            cloud.set_point_visible(id, true);
        }
    } else if visual_changed {
        if let Some(atlas) = base_atlas.as_deref_mut() {
            atlas.invalidate_tile(id, &drawn_at_display, base_chunk_vis, tiers);
        }
        if let Some(loader) = base_loader {
            loader.enqueue_revised(&drawn_at_display, video_still_times, tiers);
        }
        if let Some(loader) = mid_loader {
            loader.enqueue_revised(&drawn_at_display, video_still_times, tiers);
        }
        if loading.loaded_entity(id).is_none() {
            cloud.set_point_visible(id, true);
        }
    }
    let retired = if let Some(retired) = loading.patch_point_metadata(previous, &drawn_at_display) {
        retired.surface_assets.remove(images, materials);
        commands.entity(retired.entity).despawn();
        if let Some(atlas) = base_atlas.as_deref_mut() {
            atlas.set_hidden_by_hero(id, false);
        }
        let has_drawable_atlas = atlas_pipeline_ready
            && base_atlas
                .as_deref()
                .is_some_and(|atlas| atlas.is_active() && atlas.has_any_tile(id));
        if !has_drawable_atlas {
            cloud.set_point_visible(id, true);
        }
        true
    } else {
        false
    };
    tiers.patch_point(
        &drawn_at_display,
        loading.any_scored(),
        loading.point_texture_bytes(&drawn_at_display),
        visual_changed,
    );
    loading.sync_hero_bits_for_id(id, tiers);
    retired
}

/// Executes the shared 5-step derivation rebuild contract after
/// `ImageLoadingState` (`update_points` / `reset_with_pending`) has reconciled
/// Hero ownership:
/// 2. Rebuilds `BillboardTierStore` cleanly with ALL state bits zeroed.
/// 3. Rebuilds `BaseBillboardAtlas` (deriving `ST_RESIDENT_BASE` and
///    `ST_RESIDENT_MID` only for kept tiles, hiding Hero tiles, and hiding
///    point-cloud markers for preserved Base/Mid tiles once atlas pipelines are
///    ready).
/// 4. Resets or cancels `BaseTileLoader` (deriving `ST_CACHED_BASE`) and
///    `MidTileLoader`.
/// 5. Derives all Hero residency/work/failure/revision bits and actual
///    resident bytes via `ImageLoadingState::sync_hero_bits`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sync_billboard_tier_stores_for_points(
    commands: &mut Commands,
    image_points: &[BillboardPoint],
    world_size: f32,
    image_concurrency: usize,
    preserve_tiles: bool,
    begin_new_session: bool,
    atlas_pipeline_ready: bool,
    loading_state: &ImageLoadingState,
    mut cloud: Option<&mut PointCloud>,
    meshes: Option<&mut Assets<Mesh>>,
    images: &Assets<Image>,
    base_atlas: Option<&mut BaseBillboardAtlas>,
    base_bridge: Option<&mut BaseAtlasRenderBridge>,
    base_materials: Option<&mut Assets<BaseBillboardMaterial>>,
    storage_buffers: Option<&Assets<ShaderStorageBuffer>>,
    base_loader: Option<&mut BaseTileLoader>,
    mid_loader: Option<&mut MidTileLoader>,
    video_still_times: Option<&crate::video_controls::OptionalVideoStillTimes>,
    tiers: &mut crate::tier_classifier::BillboardTierStore,
) {
    tiers.rebuild_for_points(image_points, loading_state.any_scored(), |point| {
        loading_state.point_texture_bytes(point)
    });
    let hero_side_cap = loading_state.effective_hero_side_cap();
    if let (Some(atlas), Some(bridge), Some(base_mats), Some(meshes), Some(storage_buffers)) = (
        base_atlas,
        base_bridge,
        base_materials,
        meshes,
        storage_buffers,
    ) {
        if atlas.is_active() {
            atlas.set_pipeline_ready_flag(atlas_pipeline_ready);
            atlas.rebuild_for_points_with_cap(
                commands,
                meshes,
                images,
                storage_buffers,
                base_mats,
                bridge,
                image_points,
                world_size,
                loading_state.total_texture_budget_bytes(),
                hero_side_cap,
                preserve_tiles,
                tiers,
            );
            if preserve_tiles {
                for point in image_points {
                    if loading_state.is_drawable(point.image_id) {
                        atlas.set_hidden_by_hero(point.image_id, true);
                    } else if atlas_pipeline_ready && atlas.has_any_tile(point.image_id) {
                        if let Some(cloud) = cloud.as_deref_mut() {
                            cloud.set_point_visible(point.image_id, false);
                        }
                    }
                }
            }
            if let Some(loader) = base_loader {
                let _ = loader.reset_for_points(
                    image_points,
                    video_still_times,
                    atlas,
                    image_concurrency,
                    begin_new_session,
                    loading_state.uploads_paused(),
                    tiers,
                );
            }
            if let Some(loader) = mid_loader {
                loader.reset_for_points(image_points, video_still_times, atlas, tiers);
            }
        } else {
            atlas.rebuild_for_points_with_cap(
                commands,
                meshes,
                images,
                storage_buffers,
                base_mats,
                bridge,
                image_points,
                world_size,
                loading_state.total_texture_budget_bytes(),
                hero_side_cap,
                false,
                tiers,
            );
            if let Some(loader) = base_loader {
                loader.cancel_all(tiers);
            }
            if let Some(loader) = mid_loader {
                loader.cancel_all(tiers);
            }
        }
    } else {
        if let Some(loader) = base_loader {
            loader.cancel_all(tiers);
        }
        if let Some(loader) = mid_loader {
            loader.cancel_all(tiers);
        }
    }
    loading_state.sync_hero_bits(tiers);
}

/// Asset stores a scene reload writes to; bundled so
/// `poll_catalog_load_task` stays within Bevy's supported system-function
/// parameter arity.
#[derive(SystemParam)]
pub(crate) struct SceneReloadAssets<'w> {
    pub(crate) meshes: ResMut<'w, Assets<Mesh>>,
    pub(crate) materials: ResMut<'w, Assets<StandardMaterial>>,
    pub(crate) point_cloud_materials: ResMut<'w, Assets<PointCloudMaterial>>,
    pub(crate) point_cloud_bridge: ResMut<'w, PointCloudRenderBridge>,
    pub(crate) images: ResMut<'w, Assets<Image>>,
    pub(crate) base_atlas: Option<ResMut<'w, BaseBillboardAtlas>>,
    pub(crate) base_bridge: Option<ResMut<'w, BaseAtlasRenderBridge>>,
    pub(crate) base_loader: Option<ResMut<'w, BaseTileLoader>>,
    pub(crate) mid_loader: Option<ResMut<'w, MidTileLoader>>,
    pub(crate) hero_readiness: Option<Res<'w, crate::image_loading::HeroSurfaceReadinessBridge>>,
    pub(crate) tiers: ResMut<'w, crate::tier_classifier::BillboardTierStore>,
    pub(crate) base_materials: Option<ResMut<'w, Assets<BaseBillboardMaterial>>>,
    pub(crate) storage_buffers: Res<'w, Assets<ShaderStorageBuffer>>,
}

pub(crate) fn point_cloud_points(image_points: &[BillboardPoint]) -> Vec<PointCloudPoint> {
    image_points
        .iter()
        .map(|point| PointCloudPoint {
            image_id: point.image_id,
            position: point.position,
            color: scored_point_color(point, 0.0),
        })
        .collect()
}

/// First-frame hook: if the previous session saved catalog sources, put
/// them in the start menu and request a load exactly as "Load selected"
/// would, so the window opens on the last-used catalog without blocking
/// startup.
pub(crate) fn restore_last_catalog(
    mut restored: ResMut<RestoredCatalog>,
    mut start_menu: ResMut<StartMenuState>,
    mut pause_menu: ResMut<PauseMenuState>,
) {
    if restored.startup_loaded {
        return;
    }
    restored.startup_loaded = true;
    if restored.sources.is_empty() {
        pause_menu.open_catalog_options_screen();
        if start_menu.rootless {
            restored.automatic_load_requested = true;
            start_menu.request_load();
        }
        return;
    }
    restored.automatic_load_requested = true;
    for entry in std::mem::take(&mut restored.sources) {
        start_menu.add_source(entry);
    }
    start_menu.request_load();
    pause_menu.resume();
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn handle_start_menu_requests(
    mut start_menu: ResMut<StartMenuState>,
    mut pause_menu: ResMut<PauseMenuState>,
    scene: Res<ExplorerScene>,
    dynamic_sources: Option<Res<DynamicSources>>,
    controls: Res<ControlPanelState>,
    mut folder_view: ResMut<FolderViewState>,
    mut folder_pick_task: ResMut<FolderPickTask>,
    mut catalog_load_task: ResMut<CatalogLoadTask>,
    mut arrangements: ResMut<ArrangementStore>,
    last_folder: Res<LastPickedFolder>,
    view_settings: Res<ViewSettings>,
    mut initial_player_placement: ResMut<InitialPlayerPlacement>,
    mut session: Option<ResMut<SessionStreamTask>>,
    proxy: Option<Res<EventLoopProxyWrapper>>,
    mut restored: ResMut<RestoredCatalog>,
) {
    if start_menu.take_use_current_request() {
        pause_menu.back();
    }

    if start_menu.take_stop_load_request() && start_menu.loading {
        if let Some(session) = session.as_deref_mut() {
            session.stop_loading(&scene.client);
        }
        catalog_load_task.stop();
        catalog_load_task.sources_to_remember = None;
        start_menu.loading = false;
        start_menu.set_status("Loading stopped; what arrived so far stays.");
    }

    if start_menu.take_clear_request() {
        start_menu.sources.clear();
        start_menu.set_status("Sources cleared.");
    }

    let pick_slot = folder_pick_task.0.get_mut().expect("folder pick task lock");
    if start_menu.take_add_folder_request() && pick_slot.is_none() {
        let (sender, receiver) = channel();
        let initial_directory = last_folder
            .0
            .clone()
            .or_else(|| local_roots(&start_menu.sources).last().cloned());
        let wake_proxy = proxy.as_deref().map(|proxy| (**proxy).clone());
        // The native dialog blocks until dismissed, so it runs on its own
        // thread and reports back through the channel.
        std::thread::spawn(move || {
            let _ = sender.send(pick_folder_dialog(initial_directory.as_deref()));
            if let Some(wake_proxy) = wake_proxy {
                let _ = wake_proxy.send_event(WinitUserEvent::WakeUp);
            }
        });
        *pick_slot = Some(receiver);
        start_menu.picking_folder = true;
        start_menu.set_status("Choose a folder in the system dialog...");
    }

    if !start_menu.take_load_request() {
        return;
    }
    if !start_menu.has_sources() {
        start_menu.set_status("Add a source first.");
        return;
    }
    assign_entry_ids(&mut start_menu.sources);
    // Loading again replaces a load still running, and whatever else is
    // in flight: the new load lays everything out afresh.
    catalog_load_task.stop();
    let automatic = std::mem::take(&mut restored.automatic_load_requested);
    catalog_load_task.sources_to_remember = (!automatic).then(|| start_menu.sources.clone());

    // Catalog reload + projection are blocking HTTP calls that can take
    // seconds; running them inline froze the whole app on "Load selected".
    let client = scene.client.clone();
    // A fresh load starts from the controls the server holds or was sent,
    // so reloading a catalog keeps the view the user set up; unapplied
    // edits stay drafts.
    let submitted_values = controls.submitted_values();
    let dynamic = dynamic_sources.as_deref().is_some_and(|support| support.0);
    let mut request =
        with_catalog_sources(scene.projection_request(), &start_menu.sources, dynamic)
            .with_controls(submitted_values.clone(), None);
    request.force_reload = !automatic;
    if let Some(session) = session.as_deref_mut() {
        session.start(client, request, proxy.map(|proxy| (**proxy).clone()));
        start_menu.loading = true;
        start_menu.set_status("Connecting to session...");
        return;
    }
    let (sender, receiver) = sync_channel(1);
    // A catalog opens with every folder closed, arranged as the user left
    // this view.
    folder_view.reset();
    arrangements.switch_view(
        ArrangementStore::view_key(
            &local_roots(&start_menu.sources),
            &legacy_url_catalogs(&start_menu.sources),
            &submitted_values,
        ),
        &mut catalog_load_task.arrangement(),
        &scene.projection,
        scene.folders.origin,
    );
    // Back where the camera was left in this view, once its layout arrives.
    let remembered = arrangements
        .current_camera()
        .filter(|_| view_settings.remember_camera);
    if remembered.is_some() {
        initial_player_placement.positioned = false;
        initial_player_placement.placed = None;
    }
    initial_player_placement.remembered = remembered;
    let input = folder_view.layout_input(
        scene.billboard_world_size,
        &FolderScene::default(),
        &catalog_load_task.arrangement(),
    );
    let arrangement = catalog_load_task.arrangement.clone();
    let stream = Arc::new(CatalogStreamControl::default());
    catalog_load_task.stream = Some(stream.clone());
    std::thread::spawn(move || {
        let mut stable_positions = HashMap::new();
        let result = client.stream_catalog(&request, |event| match event {
            _ if stream.stopped() => false,
            CatalogStreamEvent::Snapshot {
                panel,
                projection,
                complete,
                roots,
                ..
            } => prepare_loaded_catalog(
                &sender,
                &mut stable_positions,
                LoadedCatalog {
                    panel: Some(panel),
                    projection: *projection,
                    complete,
                    roots: Some(roots),
                },
                &input.with_arrangement(&arrangement.lock().expect("manual arrangement lock")),
            ),
            CatalogStreamEvent::Error { message, .. } => sender.send(Err(message)).is_ok(),
            CatalogStreamEvent::Progress { message, .. }
            | CatalogStreamEvent::Warning { message, .. } => {
                stream.report_progress(message);
                true
            }
            CatalogStreamEvent::SessionExpired { reason, .. } => {
                let message = if reason.is_empty() {
                    "Session expired.".to_owned()
                } else {
                    reason
                };
                let _ = sender.send(Err(message));
                false
            }
            CatalogStreamEvent::Heartbeat
            | CatalogStreamEvent::Delta { .. }
            | CatalogStreamEvent::Activity { .. }
            | CatalogStreamEvent::ActionState { .. }
            | CatalogStreamEvent::DiscoveryOffer { .. }
            | CatalogStreamEvent::SourcesUpdated { .. }
            | CatalogStreamEvent::SourceApprovalRequest { .. }
            | CatalogStreamEvent::Unknown => true,
        });
        if let Err(error) = result {
            if !stream.stopped() {
                let _ = sender.send(Err(error));
            }
        }
    });
    *catalog_load_task
        .receiver
        .get_mut()
        .expect("catalog load task lock") = Some(receiver);
    catalog_load_task.first_snapshot = true;
    catalog_load_task.catalog = true;
    catalog_load_task.loaded_sources = start_menu.sources.clone();
    start_menu.loading = true;
    let status = match start_menu.sources.len() {
        0 | 1 => "Loading catalog...".to_owned(),
        count => format!("Loading catalog from {count} sources; fetching can take minutes..."),
    };
    start_menu.set_status(status);
}

/// Puts the catalog back as it first opened when "Reset layout" is pressed:
/// nothing arranged by hand in this view (one undo step brings it back),
/// every folder closed and laid out from the layout's own origin, nothing
/// selected, and the camera placed again once the new layout arrives.
pub(crate) fn reset_catalog_layout(
    mut start_menu: ResMut<StartMenuState>,
    task: Res<CatalogLoadTask>,
    mut folder_view: ResMut<FolderViewState>,
    mut selection: ResMut<SelectionState>,
    mut initial_player_placement: ResMut<InitialPlayerPlacement>,
) {
    if !start_menu.take_reset_layout_request() {
        return;
    }
    task.arrangement().clear();
    folder_view.reset_to_first_open();
    selection.clear();
    initial_player_placement.reset(None);
    start_menu.set_status(
        "Layout reset as the catalog first opened. Undo brings back what you arranged.",
    );
}

pub(crate) fn poll_folder_pick_task(
    mut start_menu: ResMut<StartMenuState>,
    mut folder_pick_task: ResMut<FolderPickTask>,
    mut last_folder: ResMut<LastPickedFolder>,
) {
    let pick_slot = folder_pick_task.0.get_mut().expect("folder pick task lock");
    let Some(receiver) = pick_slot.as_ref() else {
        return;
    };
    match receiver.try_recv() {
        Ok(FolderPickOutcome::Selected(folder)) => {
            last_folder.0 = Some(folder.clone());
            start_menu.add_root(folder);
            start_menu.set_status("Folder added.");
        }
        Ok(FolderPickOutcome::Cancelled) => start_menu.set_status("No folder selected."),
        Ok(FolderPickOutcome::Unavailable(message)) => start_menu.set_status(message),
        Err(TryRecvError::Empty) => return,
        Err(TryRecvError::Disconnected) => {
            start_menu.set_status("Folder dialog failed.");
        }
    }
    *pick_slot = None;
    start_menu.picking_folder = false;
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn poll_catalog_load_task(
    mut commands: Commands,
    mut catalog_load_task: ResMut<CatalogLoadTask>,
    mut menu: CatalogMenuState,
    mut controls: ResMut<ControlPanelState>,
    mut folder_view: ResMut<FolderViewState>,
    mut scene: ResMut<ExplorerScene>,
    billboard_controls: Res<BillboardControls>,
    mut loading_state: ResMut<ImageLoadingState>,
    mut navigation_settings: ResMut<NavigationSettings>,
    mut navigation_targets: ResMut<NavigationTargets>,
    mut billboard_stats: ResMut<BillboardStats>,
    mut cloud: ResMut<PointCloud>,
    mut view_bounds: ResMut<ViewBounds>,
    mut gizmo_labels: ResMut<AxisGizmoLabels>,
    mut assets: SceneReloadAssets,
    mut scene_queries: SceneReloadQueries,
) {
    if let Some(progress) = catalog_load_task
        .stream
        .as_ref()
        .and_then(|stream| stream.take_progress())
    {
        menu.start_menu
            .set_status(format!("Loading catalog: {progress}"));
    }
    let load_slot = catalog_load_task
        .receiver
        .get_mut()
        .expect("catalog load task lock");
    let Some(receiver) = load_slot.as_ref() else {
        return;
    };
    let result = match receiver.try_recv() {
        Ok(result) => result,
        Err(TryRecvError::Empty) => return,
        Err(TryRecvError::Disconnected) => Err("Catalog load thread failed.".to_owned()),
    };
    match result {
        Ok(mut loaded) => {
            let relayout = loaded.panel.is_none();
            let metadata_changed =
                relayout && preserve_live_metadata(&mut loaded.projection, &scene.projection);
            // An image may have been moved, or a folder made, opened or
            // closed, while the snapshot was being laid out; only then is it
            // laid out again, here.
            if metadata_changed
                || loaded.arrangement_revision != catalog_load_task.arrangement().revision()
                || loaded.folders.revision != folder_view.revision()
            {
                let input = folder_view.layout_input(
                    scene.billboard_world_size,
                    &scene.folders,
                    &catalog_load_task.arrangement(),
                );
                loaded = loaded.relaid_out(&input);
            }
            let first_snapshot = catalog_load_task.first_snapshot;
            let player_placement = if relayout {
                None
            } else {
                menu.initial_player_placement.for_projection(
                    !loaded.projection.points.is_empty(),
                    loaded.complete,
                    scene_queries.camera.single().ok(),
                    navigation_settings.base_speed,
                )
            };
            catalog_load_task.first_snapshot = false;
            if loaded.complete {
                *catalog_load_task
                    .receiver
                    .get_mut()
                    .expect("catalog load task lock") = None;
                catalog_load_task.stream = None;
                if !relayout {
                    menu.start_menu.loading = false;
                }
            }
            // Preserve textures while coordinates move. A changed identity or
            // label contract requires recreating the outgoing billboards.
            let reset = if first_snapshot {
                catalog_load_task.catalog
                    || !projection_updates_scores(&scene.projection, &loaded.projection)
            } else {
                !projection_preserves_billboards(&scene.projection, &loaded.projection)
            };
            let complete = loaded.complete;
            catalog_load_task
                .arrangement()
                .index_points(&loaded.projection, false);
            let was_empty = scene.projection.points.is_empty();
            let placed = apply_projection_to_scene(
                &mut commands,
                &mut scene,
                &mut controls,
                &billboard_controls,
                &mut loading_state,
                &mut navigation_settings,
                &mut navigation_targets,
                &mut billboard_stats,
                &mut cloud,
                &mut view_bounds,
                &mut gizmo_labels,
                &mut assets,
                &mut scene_queries,
                loaded,
                reset,
                was_empty,
                player_placement,
            );
            if let Some(placed) = placed {
                menu.initial_player_placement.placed = Some(placed);
            }
            if let Some(seq) = catalog_load_task.answering_submit.take() {
                controls.settle_submit(seq);
            }
            if !relayout {
                menu.start_menu.set_status(catalog_load_status(
                    scene.projection.points.len(),
                    scene.projection.total,
                    complete,
                ));
            }
            if complete && std::env::var_os("SPATIAL_VIEWER_PERF_CONFIG").is_none() {
                if let Some(sources) = catalog_load_task.sources_to_remember.take() {
                    if let Err(error) = save_last_sources(&sources) {
                        eprintln!("Failed to remember sources: {error}");
                    }
                }
            }
            if catalog_load_task.catalog
                && first_snapshot
                && menu.pause_menu.catalog_options_open()
                && (!scene.projection.points.is_empty() || complete)
            {
                menu.pause_menu.resume();
            }
        }
        Err(error) => {
            *catalog_load_task
                .receiver
                .get_mut()
                .expect("catalog load task lock") = None;
            catalog_load_task.sources_to_remember = None;
            catalog_load_task.stream = None;
            menu.start_menu.loading = false;
            match catalog_load_task.answering_submit.take() {
                Some(seq) => controls.fail_submit(seq, error.clone()),
                None => controls.set_request_error(error.clone()),
            }
            menu.start_menu.set_status(error);
        }
    }
}

/// Whether `next` promotes a non-`Ready` placeholder with no backing primary
/// file into a `Ready` media item in place.
pub(crate) fn is_placeholder_promotion(previous: &ProjectionPoint, next: &ProjectionPoint) -> bool {
    previous.path.is_empty()
        && previous.status != PointStatus::Ready
        && next.status == PointStatus::Ready
        && !next.path.is_empty()
}

/// Whether `point` should freeze its streamed cube coordinate in
/// [`StablePositions`].
///
/// Grouped points are positioned from their folder slot, non-`Ready`
/// placeholders move until generated, and `mutable_position` or
/// `position_provisional` points remain free to settle onto their final layout
/// coordinate before pinning.
pub(crate) fn point_pins_streamed_position(point: &ProjectionPoint) -> bool {
    point.group.is_none()
        && point.status == PointStatus::Ready
        && !point.mutable_position
        && !point.position_provisional
}

/// Effective cube position `point` will take after [`stabilize_streamed_point`]
/// runs, without mutating `stable_positions`.
#[allow(dead_code)]
pub(crate) fn effective_streamed_position(
    point: &ProjectionPoint,
    stable_positions: &StablePositions,
) -> [f32; 3] {
    if point_pins_streamed_position(point) {
        stable_positions
            .get(&StreamPointIdentity::of(point))
            .copied()
            .unwrap_or(point.position)
    } else {
        point.position
    }
}

/// Whether `point` produces a decodable [`BillboardPoint`] (matching
/// [`BillboardPoint::is_decodable`] identically so decodability flips never
/// take the metadata-only fast path and drift `BaseBillboardAtlas` from
/// `BillboardTierStore`).
pub(crate) fn projection_point_is_decodable(point: &ProjectionPoint) -> bool {
    point.media_type != "query"
        && (crate::kind_tile::needs_tile(point)
            || (matches!(point.status, PointStatus::Ready | PointStatus::Generating)
                && point.display_face_path().is_some()))
}

/// Whether updating `previous` to `next` preserves the scene layout and can
/// take the O(1) in-place metadata-patch path without rebuilding the scene or
/// moving the camera.
///
/// Permits placeholder status/progress/preview transitions and in-place
/// placeholder-to-`Ready` promotions (`is_placeholder_promotion`) whenever
/// identity (`image_id`, `point_key`), effective stabilized position, group,
/// query kind, and decodability (`BaseBillboardAtlas` / `BillboardTierStore`
/// row membership) are unchanged.
#[allow(dead_code)]
pub(crate) fn point_update_preserves_layout(
    previous: &ProjectionPoint,
    next: &ProjectionPoint,
    stable_positions: &StablePositions,
) -> bool {
    if previous.image_id != next.image_id
        || previous.point_key.is_none()
        || previous.point_key != next.point_key
    {
        return false;
    }
    let position = effective_streamed_position(next, stable_positions);
    previous.position == position
        && previous.group == next.group
        && (previous.path == next.path || is_placeholder_promotion(previous, next))
        && (previous.media_type == "query") == (next.media_type == "query")
        && projection_point_is_decodable(previous) == projection_point_is_decodable(next)
}

/// Whether a stream delta (`upserts`, `removals`) can patch existing points in
/// O(delta) via [`SceneReloadQueries::patch_point_metadata`] without triggering
/// a full scene rebuild.
#[allow(dead_code)]
pub(crate) fn delta_preserves_layout(
    upserts: &[ProjectionPoint],
    removals: &[String],
    projection: &ProjectionPage,
    slots: Option<&ProjectionMetadataSlots>,
    stable_positions: &StablePositions,
) -> bool {
    if !removals.is_empty() {
        return false;
    }
    let Some(slots) = slots else {
        return false;
    };
    let mut seen = HashSet::with_capacity(upserts.len());
    upserts.iter().all(|point| {
        let Some((previous, key)) = slots
            .point(projection, point.image_id)
            .zip(point.point_key.as_deref())
        else {
            return false;
        };
        // A duplicate upsert in one batch can change position pinning for later rows.
        if !seen.insert(key) {
            return false;
        }
        point_update_preserves_layout(previous, point, stable_positions)
    })
}

pub(crate) fn projection_preserves_billboards(
    previous: &ProjectionPage,
    next: &ProjectionPage,
) -> bool {
    // Axis meaning is the label contract: when a server relabels an axis,
    // every billboard's coordinate label changes with it.
    if previous.axis_labels != next.axis_labels {
        return false;
    }
    let next_by_id: HashMap<_, _> = next
        .points
        .iter()
        .map(|point| (point.image_id, point))
        .collect();
    previous.points.iter().all(|point| {
        next_by_id.get(&point.image_id).is_some_and(|next| {
            let promotes_placeholder = (point.path.is_empty()
                || point.status != PointStatus::Ready)
                && next.status == PointStatus::Ready
                && !next.path.is_empty();
            promotes_placeholder
                || (point.path == next.path && point.coordinate_labels == next.coordinate_labels)
        })
    })
}

/// A controls submission may refresh score metadata on the current view.
fn projection_updates_scores(previous: &ProjectionPage, next: &ProjectionPage) -> bool {
    previous.axis_labels == next.axis_labels
        && previous.points.len() == next.points.len()
        && previous.points.iter().zip(&next.points).all(|(old, new)| {
            old.image_id == new.image_id
                && old.point_key == new.point_key
                && old.position == new.position
                && old.metric_position == new.metric_position
                && old.path == new.path
                && old.group == new.group
                && old.width == new.width
                && old.height == new.height
                && old.media_type == new.media_type
                && old.duration_seconds == new.duration_seconds
                && old.coordinate_labels == new.coordinate_labels
                && old.web == new.web
                && old.status == new.status
                && old.mutable_position == new.mutable_position
                && old.position_provisional == new.position_provisional
        })
        && (previous.score_label != next.score_label
            || previous
                .points
                .iter()
                .zip(&next.points)
                .any(|(old, new)| old.score != new.score))
}

/// A partial catalog does not yet know its final extents, so a freshly
/// recomputed projection may move records that were already shown. Give every
/// ungrouped image its first streamed coordinate for the lifetime of this
/// load; newly discovered images still appear immediately at their own first
/// coordinate without shifting the existing scene around the player.
///
/// Grouped images are laid out by the viewer from their group's slot, which
/// a newly discovered value can shift: pinning them would stack two groups
/// in one slot. They move instead, springing to their new places.
#[derive(Hash, Eq, PartialEq)]
pub(crate) enum StreamPointIdentity {
    Key(String),
    Id(usize),
}

impl StreamPointIdentity {
    pub(crate) fn of(point: &spatial_api::ProjectionPoint) -> Self {
        match &point.point_key {
            Some(key) => Self::Key(key.clone()),
            None => Self::Id(point.image_id),
        }
    }
}

pub(crate) type StablePositions = HashMap<StreamPointIdentity, [f32; 3]>;

pub(crate) fn stabilize_streamed_projection_positions(
    projection: &mut ProjectionPage,
    stable_positions: &mut StablePositions,
) {
    for point in &mut projection.points {
        stabilize_streamed_point(point, stable_positions);
    }
}

/// [`stabilize_streamed_projection_positions`] for one point.
pub(crate) fn stabilize_streamed_point(
    point: &mut spatial_api::ProjectionPoint,
    stable_positions: &mut StablePositions,
) {
    let identity = StreamPointIdentity::of(point);
    if !point_pins_streamed_position(point) {
        stable_positions.remove(&identity);
    } else {
        point.position = *stable_positions.entry(identity).or_insert(point.position);
    }
}

fn preserve_live_metadata(relayout: &mut ProjectionPage, current: &ProjectionPage) -> bool {
    if relayout.points.len() != current.points.len()
        || relayout
            .points
            .iter()
            .zip(&current.points)
            .any(|(point, latest)| {
                point.point_key != latest.point_key || point.image_id != latest.image_id
            })
    {
        return false;
    }
    relayout.cap_table.clone_from(&current.cap_table);
    relayout.score_label.clone_from(&current.score_label);
    relayout.total = current.total;
    let mut reprepare = false;
    for (point, latest) in relayout.points.iter_mut().zip(&current.points) {
        point.caps.clone_from(&latest.caps);
        if *point != *latest {
            point.clone_from(latest);
            reprepare = true;
        }
    }
    reprepare
}

/// Tears down the current projection scene (markers, billboards, gizmo) and
/// rebuilds it for `projection`, updating navigation, loading, and camera
/// state to match. Shared by catalog reloads and dimension changes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_projection_to_scene(
    commands: &mut Commands,
    scene: &mut ExplorerScene,
    controls: &mut ControlPanelState,
    billboard_controls: &BillboardControls,
    loading_state: &mut ImageLoadingState,
    navigation_settings: &mut NavigationSettings,
    navigation_targets: &mut NavigationTargets,
    billboard_stats: &mut BillboardStats,
    cloud: &mut PointCloud,
    view_bounds: &mut ViewBounds,
    gizmo_labels: &mut AxisGizmoLabels,
    assets: &mut SceneReloadAssets,
    scene_queries: &mut SceneReloadQueries,
    prepared: PreparedProjection,
    reset_billboards: bool,
    was_empty: bool,
    player_placement: Option<PlayerPlacement>,
) -> Option<PlacedCamera> {
    let PreparedProjection {
        panel,
        projection,
        folders,
        bounds,
        image_points,
        nearest_gap,
        navigation_targets: prepared_targets,
        point_index,
        metadata_slots,
        point_cloud_layout,
        pending_index,
        ..
    } = prepared;
    let cell = scene.billboard_world_size;
    let nearest_gap = nearest_gap.unwrap_or(cell);
    let camera_speed = navigation_speed(nearest_gap, cell);
    let navigation_reference_distance = cell.max(scene.billboard_world_size).max(1.0);
    let initial_view_distance = initial_camera_distance(cell, scene.billboard_world_size);
    let axis_labels = projection.axis_labels.clone().map(axis_label);

    cloud.rebuild_from_layout(
        commands,
        &mut assets.meshes,
        &assets.storage_buffers,
        &mut assets.point_cloud_materials,
        &mut assets.point_cloud_bridge,
        point_cloud_layout,
    );
    *gizmo_labels = AxisGizmoLabels::new(axis_labels.clone(), projection.axis_pole_labels.clone());
    if was_empty && !projection.points.is_empty() {
        *view_bounds = ViewBounds::default();
    }
    let retired = if reset_billboards {
        None
    } else {
        loading_state.update_points(image_points.clone())
    };
    let reset_billboards = retired.is_none();
    if reset_billboards {
        for (entity, billboard, ..) in scene_queries.billboard_motion.iter() {
            billboard.remove_assets(&mut assets.images, &mut assets.materials);
            commands.entity(entity).despawn();
        }
        *view_bounds = ViewBounds::default();
        loading_state.clear_staged_uploads(&mut assets.images, &mut assets.materials);
        loading_state.reset_with_pending(
            pending_index,
            billboard_controls.texture_budget_bytes(),
            scene.image_concurrency,
            billboard_controls.max_texture_side,
        );
    } else if let Some(retired) = retired {
        drop_in_background(pending_index);
        for billboard in retired {
            // Back into the folder that now hides it, from the size it is
            // drawn at, grown or part way through a move.
            let Some(folder) = folders.folder_of(billboard.image_id) else {
                billboard
                    .surface_assets
                    .remove(&mut assets.images, &mut assets.materials);
                commands.entity(billboard.entity).despawn();
                continue;
            };
            let target = scene_queries
                .simulation
                .as_deref()
                .and_then(|sim| sim.folder_position(scene, &folder.key))
                .unwrap_or(folder.center);
            let drawn_scale = scene_queries
                .billboard_motion
                .get(billboard.entity)
                .map_or(billboard.scale, |(_, _, transform, _, _)| transform.scale.x);
            commands
                .entity(billboard.entity)
                .remove::<(MediaBillboard, BillboardMotion, BillboardGrowth)>()
                .insert(RetiringBillboard::new(
                    target,
                    drawn_scale,
                    billboard.surface_assets,
                ));
        }
        for (_, billboard, ..) in scene_queries.billboard_motion.iter() {
            if loading_state.loaded_point(billboard.image_id).is_some() {
                cloud.set_point_visible(billboard.image_id, false);
            }
        }
        follow_loaded_points(commands, loading_state, &folders, cell, scene_queries);
    }
    let atlas_pipeline_ready = assets
        .hero_readiness
        .as_deref()
        .is_none_or(crate::image_loading::HeroSurfaceReadinessBridge::atlas_pipeline_ready);
    sync_billboard_tier_stores_for_points(
        commands,
        &image_points,
        cell,
        scene.image_concurrency,
        !reset_billboards,
        reset_billboards,
        atlas_pipeline_ready,
        loading_state,
        Some(cloud),
        Some(&mut assets.meshes),
        &assets.images,
        assets.base_atlas.as_deref_mut(),
        assets.base_bridge.as_deref_mut(),
        assets.base_materials.as_deref_mut(),
        Some(&assets.storage_buffers),
        assets.base_loader.as_deref_mut(),
        assets.mid_loader.as_deref_mut(),
        Some(&scene_queries.video_still_times),
        &mut assets.tiers,
    );
    drop_in_background(std::mem::replace(navigation_targets, prepared_targets));
    // Manual selection state points at billboards of the outgoing projection;
    // start the new scene with a clean slate and a matching id index.
    commands.insert_resource(point_index);
    commands.insert_resource(metadata_slots);
    if reset_billboards {
        commands.insert_resource(SelectionState::default());
        commands.insert_resource(SelectionHighlights::default());
    }
    let decodable = image_points
        .iter()
        .filter(|point| point.is_decodable())
        .count();
    *billboard_stats = BillboardStats {
        entity_count: decodable,
        pending: decodable,
        ..default()
    };

    scene.folders = folders;
    scene.folder_generation += 1;
    if reset_billboards {
        scene.catalog_generation += 1;
    }
    scene.bounds = bounds;
    drop_in_background(std::mem::replace(&mut scene.image_points, image_points));
    scene.camera_speed = camera_speed;
    scene.navigation_reference_distance = navigation_reference_distance;
    scene.initial_view_distance = initial_view_distance;
    scene.axis_labels = axis_labels;
    commands.insert_resource(billboard_axis_labels(&projection.axis_labels));
    drop_in_background(std::mem::replace(&mut scene.projection, projection));
    controls.projected_points = scene.projection.points.len();
    controls.projected_total = scene.projection.total;
    if let Some(panel) = panel {
        controls.apply_panel(panel, scene.projection.points.len(), scene.projection.total);
        // A `--control` naming something this server does not publish would
        // otherwise be silently ignored, leaving a scripted run looking
        // correct while using a different value than it asked for.
        let unknown = controls.take_unknown_initial_controls();
        if !unknown.is_empty() {
            controls.set_request_error(format!("Unknown --control: {}", unknown.join(", ")));
            eprintln!(
                "This API does not offer these controls: {}. Open the View pill to see what it does offer.",
                unknown.join(", ")
            );
        }
    }

    if let Ok(mut camera_projection) = scene_queries.camera_projection.single_mut() {
        set_scene_camera_far_plane(&mut camera_projection, scene.bounds.max_extent);
    }
    player_placement
        .and_then(|placement| place_player(scene, navigation_settings, scene_queries, placement))
}

pub(crate) fn place_player(
    scene: &ExplorerScene,
    navigation: &mut NavigationSettings,
    queries: &mut SceneReloadQueries,
    placement: PlayerPlacement,
) -> Option<PlacedCamera> {
    match placement {
        PlayerPlacement::Initial => navigation.base_speed = scene.camera_speed,
        PlayerPlacement::Remembered(camera) => navigation.set_base_speed(camera.base_speed),
    }
    navigation.retarget_reference_distance(scene.navigation_reference_distance);
    navigation.status.effective_speed = navigation.base_speed;

    let (mut transform, mut camera) = queries.camera.single_mut().ok()?;
    match placement {
        PlayerPlacement::Initial => {
            if let Some(point) = scene.image_points.first() {
                place_camera_at_initial_view(
                    &mut transform,
                    &mut camera,
                    point.position,
                    scene.initial_view_distance,
                );
            }
        }
        PlayerPlacement::Remembered(saved) => place_camera_at_pose(
            &mut transform,
            &mut camera,
            scene.folders.origin + Vec3::from_array(saved.position),
            saved.yaw,
            saved.pitch,
        ),
    }
    Some(PlacedCamera {
        translation: transform.translation,
        yaw: camera.yaw,
        pitch: camera.pitch,
        base_speed: navigation.base_speed,
    })
}

/// Starts every retained billboard springing to where and how large its
/// loaded record now says it belongs. The images of a folder just toggled
/// leave in a stagger, nearest to its center first, while folders animate
/// opening and closing.
fn follow_loaded_points(
    commands: &mut Commands,
    loading_state: &ImageLoadingState,
    folders: &FolderScene,
    cube_size: f32,
    scene_queries: &mut SceneReloadQueries,
) {
    let staggers = scene_queries.animations.plays(Animation::FolderSlide);
    for (entity, mut billboard, transform, growth, motion) in &mut scene_queries.billboard_motion {
        let Some(point) = loading_state.loaded_point(billboard.image_id) else {
            continue;
        };
        loading_state.sync_resident_billboard_metadata(&mut billboard, point);
        let layout_scale = transform.scale.x / growth.factor();
        if point.position == transform.translation && point.scale == layout_scale {
            continue;
        }
        let delay = if staggers {
            folders.stagger_seconds(billboard.image_id, point.position, cube_size)
        } else {
            0.0
        };
        BillboardMotion::retarget(commands, entity, motion, delay);
    }
}

/// Turns a control submission from the panel into a projection request.
///
/// The server owns control identity, so unlike the dimension-index remapping
/// this replaced, a submission needs no translation between snapshots: the
/// values go out exactly as the panel holds them.
pub(crate) fn apply_control_submit_requests(
    mut controls: ResMut<ControlPanelState>,
    mut folder_view: ResMut<FolderViewState>,
    scene: Res<ExplorerScene>,
    dynamic_sources: Option<Res<DynamicSources>>,
    mut task: ResMut<CatalogLoadTask>,
    mut arrangements: ResMut<ArrangementStore>,
    mut session: Option<ResMut<SessionStreamTask>>,
) {
    if let Some(seq) = task.abandoned_submit.take() {
        controls.abandon_submit(seq);
    }
    if let Some(session) = session.as_deref_mut() {
        session.poll_control_submissions(&scene, &mut controls);
        return;
    }
    // Submissions for distinct controls each get their own request, one at a
    // time. Repeats for the same control keep only the newest, so holding down
    // a button cannot queue a backlog of reprojections.
    controls.drain_pending_submits(&mut task.pending_submits);
    if task
        .receiver
        .get_mut()
        .expect("catalog load task lock")
        .is_some()
    {
        return;
    }
    let Some(mut submit) = task.pending_submits.pop_front() else {
        return;
    };
    controls.refresh_queued_submit(&mut submit);
    let seq = submit.seq;

    // A new projection starts from the origin, arranged as the user left
    // this view; folders that keep their key under it stay open.
    arrangements.switch_view(
        ArrangementStore::view_key(
            &local_roots(&task.loaded_sources),
            &legacy_url_catalogs(&task.loaded_sources),
            &submit.values,
        ),
        &mut task.arrangement(),
        &scene.projection,
        scene.folders.origin,
    );
    let request = with_catalog_sources(
        scene.projection_request(),
        &task.loaded_sources,
        dynamic_sources.as_deref().is_some_and(|support| support.0),
    )
    .with_controls(submit.values, submit.activated);
    let client = scene.client.clone();
    let input = folder_view.layout_input(
        scene.billboard_world_size,
        &FolderScene::default(),
        &task.arrangement(),
    );
    let (sender, receiver) = sync_channel(1);
    std::thread::spawn(move || match client.projection(&request) {
        Ok(snapshot) => {
            prepare_loaded_catalog(
                &sender,
                &mut HashMap::new(),
                LoadedCatalog {
                    panel: Some(snapshot.panel),
                    projection: snapshot.projection,
                    complete: true,
                    roots: None,
                },
                &input,
            );
        }
        Err(error) => {
            let _ = sender.send(Err(format!("Projection reload failed: {error}")));
        }
    });
    *task.receiver.get_mut().expect("catalog load task lock") = Some(receiver);
    task.first_snapshot = true;
    task.catalog = false;
    task.answering_submit = Some(seq);
}

/// What a native dialog asks the user to choose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DialogKind {
    Folder,
    Image,
}

impl DialogKind {
    #[cfg(unix)]
    fn title(self) -> &'static str {
        match self {
            Self::Folder => "Select media folder",
            Self::Image => "Choose an image",
        }
    }

    /// Choosing folders came to the file chooser portal later than files.
    #[cfg(all(unix, not(target_os = "macos")))]
    fn min_portal_version(self) -> u32 {
        match self {
            Self::Folder => 3,
            Self::Image => 1,
        }
    }
}

/// Resolves an initial directory hint for the folder picker to an existing
/// absolute directory, falling back to its parent when the hint points to a
/// file or a removed leaf folder.
fn resolve_initial_directory(initial: Option<&str>) -> Option<PathBuf> {
    let raw = initial?;
    if raw.is_empty() {
        return None;
    }
    let path = Path::new(raw);
    let candidate = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    if candidate.is_dir() {
        Some(candidate)
    } else {
        candidate
            .parent()
            .filter(|parent| parent.is_dir())
            .map(Path::to_path_buf)
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
fn percent_decode_uri_path(encoded: &str) -> Result<Vec<u8>, String> {
    let input = encoded.as_bytes();
    let mut out = Vec::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        if input[i] == b'%' {
            if i + 2 >= input.len() {
                return Err("Selected URI has an incomplete percent-escape.".to_owned());
            }
            let (Some(hi), Some(lo)) = (hex_nibble(input[i + 1]), hex_nibble(input[i + 2])) else {
                return Err("Selected URI has an invalid percent-escape.".to_owned());
            };
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(input[i]);
            i += 1;
        }
    }
    Ok(out)
}

#[cfg(all(unix, not(target_os = "macos")))]
fn file_uri_to_local_path(uri: &str) -> Result<String, String> {
    let Some((scheme, rest)) = uri.split_once("://") else {
        return Err(format!(
            "Selected location is not on this computer ({uri})."
        ));
    };
    if !scheme.eq_ignore_ascii_case("file") {
        return Err(format!(
            "Selected location is not on this computer ({uri})."
        ));
    }
    let Some(slash) = rest.find('/') else {
        return Err(format!(
            "Selected location is not on this computer ({uri})."
        ));
    };
    let authority = &rest[..slash];
    if !authority.is_empty() && !authority.eq_ignore_ascii_case("localhost") {
        return Err(format!(
            "Selected location is not on this computer ({uri})."
        ));
    }
    let encoded_path = &rest[slash..];
    if encoded_path.contains(['?', '#']) {
        return Err(format!(
            "Selected location is not on this computer ({uri})."
        ));
    }
    let bytes = percent_decode_uri_path(encoded_path)?;
    if bytes.contains(&0) {
        return Err("Selected path contains a NUL byte.".to_owned());
    }
    let decoded =
        String::from_utf8(bytes).map_err(|_| "Selected path is not valid UTF-8.".to_owned())?;
    let trimmed = if decoded.len() > 1 {
        decoded.trim_end_matches('/')
    } else {
        decoded.as_str()
    };
    let normalized = if trimmed.is_empty() { "/" } else { trimmed };
    if !Path::new(normalized).is_absolute() {
        return Err(format!(
            "Selected location is not on this computer ({uri})."
        ));
    }
    Ok(normalized.to_owned())
}

#[cfg(all(unix, not(target_os = "macos")))]
fn portal_uris_to_outcome(uris: &[ashpd::Uri]) -> FolderPickOutcome {
    let Some(first) = uris.first() else {
        return FolderPickOutcome::Cancelled;
    };
    match file_uri_to_local_path(first.as_str()) {
        Ok(path) => FolderPickOutcome::Selected(path),
        Err(message) => FolderPickOutcome::Unavailable(message),
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
const PORTAL_DESTINATION: &str = "org.freedesktop.portal.Desktop";
#[cfg(all(unix, not(target_os = "macos")))]
const PORTAL_PATH: &str = "/org/freedesktop/portal/desktop";
#[cfg(all(unix, not(target_os = "macos")))]
const FILE_CHOOSER_INTERFACE: &str = "org.freedesktop.portal.FileChooser";
#[cfg(all(unix, not(target_os = "macos")))]
const NO_PORTAL_MESSAGE: &str =
    "No desktop file-chooser portal available (install xdg-desktop-portal and a portal backend).";

#[cfg(all(unix, not(target_os = "macos")))]
fn is_missing_portal_dbus_error(error_name: &str, detail: Option<&str>) -> bool {
    matches!(
        error_name,
        "org.freedesktop.DBus.Error.ServiceUnknown"
            | "org.freedesktop.DBus.Error.NameHasNoOwner"
            | "org.freedesktop.DBus.Error.UnknownObject"
            | "org.freedesktop.DBus.Error.UnknownInterface"
            | "org.freedesktop.DBus.Error.UnknownProperty"
    ) || (error_name == "org.freedesktop.DBus.Error.InvalidArgs"
        && detail.is_some_and(|message| message.contains(FILE_CHOOSER_INTERFACE)))
}

#[cfg(all(unix, not(target_os = "macos")))]
fn portal_dbus_error_to_outcome(error: ashpd::zbus::Error) -> FolderPickOutcome {
    let missing_portal = match &error {
        ashpd::zbus::Error::FDO(fdo) => {
            matches!(
                fdo.as_ref(),
                ashpd::zbus::fdo::Error::ServiceUnknown(_)
                    | ashpd::zbus::fdo::Error::NameHasNoOwner(_)
                    | ashpd::zbus::fdo::Error::UnknownObject(_)
                    | ashpd::zbus::fdo::Error::UnknownInterface(_)
                    | ashpd::zbus::fdo::Error::UnknownProperty(_)
            ) || matches!(
                fdo.as_ref(),
                ashpd::zbus::fdo::Error::InvalidArgs(detail)
                    if detail.contains(FILE_CHOOSER_INTERFACE)
            )
        }
        ashpd::zbus::Error::MethodError(name, detail, _) => {
            is_missing_portal_dbus_error(name.as_str(), detail.as_deref())
        }
        _ => false,
    };
    if missing_portal {
        return FolderPickOutcome::Unavailable(NO_PORTAL_MESSAGE.to_owned());
    }
    FolderPickOutcome::Unavailable(format!("File dialog failed ({error})."))
}

#[cfg(all(unix, not(target_os = "macos")))]
fn portal_error_to_outcome(error: ashpd::Error) -> FolderPickOutcome {
    match error {
        ashpd::Error::Response(ashpd::desktop::ResponseError::Cancelled)
        | ashpd::Error::Portal(ashpd::PortalError::Cancelled(_)) => FolderPickOutcome::Cancelled,
        ashpd::Error::PortalNotFound(_) => FolderPickOutcome::Unavailable(NO_PORTAL_MESSAGE.to_owned()),
        ashpd::Error::RequiresVersion(required, current) => FolderPickOutcome::Unavailable(format!(
            "Desktop file-chooser portal is too old for folder selection (v{current}, needs v{required}+)."
        )),
        ashpd::Error::Zbus(zbus_error) => portal_dbus_error_to_outcome(zbus_error),
        other => FolderPickOutcome::Unavailable(format!("File dialog failed ({other}).")),
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
async fn wait_for_portal_owner_change(
    owner_changes: &mut ashpd::zbus::fdo::NameOwnerChangedStream,
    initial_owner: &str,
) {
    use futures_lite::StreamExt;

    while let Some(signal) = owner_changes.next().await {
        let Ok(args) = signal.args() else {
            return;
        };
        if args.name().as_str() != PORTAL_DESTINATION {
            continue;
        }
        let new_owner = args.new_owner().as_ref().map(|owner| owner.as_str());
        if new_owner != Some(initial_owner) {
            return;
        }
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
async fn pick_via_portal_async(
    kind: DialogKind,
    initial_directory: Option<&Path>,
) -> FolderPickOutcome {
    use std::future::Future;

    // Open a dedicated session bus connection inside this runtime: ashpd's
    // default cached connection stops working once the first per-call runtime
    // is dropped.
    let connection = match ashpd::zbus::Connection::session().await {
        Ok(connection) => connection,
        Err(error) => return portal_dbus_error_to_outcome(error),
    };

    // Query `FileChooser.version` directly instead of relying on `ashpd`'s
    // proxy constructor, which falls back to v1 when the service is absent.
    let raw_proxy: ashpd::zbus::Proxy<'_> = match ashpd::zbus::proxy::Builder::new(&connection)
        .destination(PORTAL_DESTINATION)
        .path(PORTAL_PATH)
        .interface(FILE_CHOOSER_INTERFACE)
        .cache_properties(ashpd::zbus::proxy::CacheProperties::No)
        .build()
        .await
    {
        Ok(proxy) => proxy,
        Err(error) => return portal_dbus_error_to_outcome(error),
    };
    let version = match raw_proxy.get_property::<u32>("version").await {
        Ok(version) => version,
        Err(error) => return portal_dbus_error_to_outcome(error),
    };
    if version < kind.min_portal_version() {
        return portal_error_to_outcome(ashpd::Error::RequiresVersion(
            kind.min_portal_version(),
            version,
        ));
    }

    // Watch the portal's bus owner before sending `OpenFile` so a portal crash
    // or restart cannot leave the picker thread waiting forever.
    let dbus_proxy = match ashpd::zbus::fdo::DBusProxy::new(&connection).await {
        Ok(proxy) => proxy,
        Err(error) => return portal_dbus_error_to_outcome(error),
    };
    let mut owner_changes = match dbus_proxy
        .receive_name_owner_changed_with_args(&[(0, PORTAL_DESTINATION)])
        .await
    {
        Ok(stream) => stream,
        Err(error) => return portal_dbus_error_to_outcome(error),
    };
    let portal_bus_name: ashpd::zbus::names::BusName<'_> =
        PORTAL_DESTINATION.try_into().expect("valid D-Bus name");
    let initial_owner = match dbus_proxy.get_name_owner(portal_bus_name).await {
        Ok(owner) => owner.to_string(),
        Err(error) => return portal_dbus_error_to_outcome(error.into()),
    };

    let mut request = ashpd::desktop::file_chooser::SelectedFiles::open_file()
        .title(kind.title())
        .directory(kind == DialogKind::Folder)
        .connection(Some(connection));
    if kind == DialogKind::Image {
        request = request.filter(
            ["image/png", "image/jpeg", "image/webp", "image/bmp"]
                .into_iter()
                .fold(
                    ashpd::desktop::file_chooser::FileFilter::new("Images"),
                    |filter, mimetype| filter.mimetype(mimetype),
                ),
        );
    }
    if let Some(dir) = initial_directory {
        request = match request.current_folder(dir) {
            Ok(request) => request,
            Err(error) => return portal_error_to_outcome(error),
        };
    }

    let mut response_fut = std::pin::pin!(async { request.send().await?.response() });
    let mut owner_lost_fut = std::pin::pin!(wait_for_portal_owner_change(
        &mut owner_changes,
        &initial_owner
    ));

    match std::future::poll_fn(|cx| {
        if let std::task::Poll::Ready(result) = response_fut.as_mut().poll(cx) {
            return std::task::Poll::Ready(Ok(result));
        }
        if let std::task::Poll::Ready(()) = owner_lost_fut.as_mut().poll(cx) {
            return std::task::Poll::Ready(Err(()));
        }
        std::task::Poll::Pending
    })
    .await
    {
        Ok(Ok(selected)) => portal_uris_to_outcome(selected.uris()),
        Ok(Err(error)) => portal_error_to_outcome(error),
        Err(()) => FolderPickOutcome::Unavailable(
            "Desktop file-chooser portal closed before responding.".to_owned(),
        ),
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
fn pick_via_portal(kind: DialogKind, initial_directory: Option<&Path>) -> FolderPickOutcome {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            return FolderPickOutcome::Unavailable(format!("File dialog failed ({error})."));
        }
    };
    runtime.block_on(pick_via_portal_async(kind, initial_directory))
}

/// Opens a native folder picker. `initial_directory` re-opens the dialog where
/// the user last picked.
pub(crate) fn pick_folder_dialog(initial_directory: Option<&str>) -> FolderPickOutcome {
    pick_path_dialog(DialogKind::Folder, initial_directory)
}

/// Opens a native dialog to choose one image file.
pub(crate) fn pick_image_dialog(initial_directory: Option<&str>) -> FolderPickOutcome {
    pick_path_dialog(DialogKind::Image, initial_directory)
}

/// On Windows, prefers `pwsh` (PowerShell 7 / .NET Core), where
/// `FolderBrowserDialog` is the modern Vista-style dialog with an editable
/// path bar, falling back to legacy `powershell -STA`. On Linux and other
/// Unix desktops, calls the Freedesktop XDG Desktop Portal `FileChooser`
/// interface over D-Bus so the user's configured portal backend handles the
/// dialog. On macOS, uses `osascript`.
fn pick_path_dialog(kind: DialogKind, initial_directory: Option<&str>) -> FolderPickOutcome {
    let initial_directory = resolve_initial_directory(initial_directory);

    #[cfg(target_os = "windows")]
    {
        let image_script = r#"
Add-Type -AssemblyName System.Windows.Forms
$dialog = New-Object System.Windows.Forms.OpenFileDialog
$dialog.Title = 'Choose an image'
$dialog.Filter = 'Images|*.png;*.jpg;*.jpeg;*.webp;*.bmp|All files|*.*'
if ($env:SPATIAL_VIEWER_PICKER_START) {
    $dialog.InitialDirectory = $env:SPATIAL_VIEWER_PICKER_START
}
if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
    [Console]::Out.Write($dialog.FileName)
}
"#;
        let folder_script = r#"
Add-Type -AssemblyName System.Windows.Forms
$dialog = New-Object System.Windows.Forms.FolderBrowserDialog
$dialog.ShowNewFolderButton = $false
try {
    $dialog.Description = 'Select media folder'
    $dialog.UseDescriptionForTitle = $true
} catch {}
if ($env:SPATIAL_VIEWER_PICKER_START) {
    try { $dialog.InitialDirectory = $env:SPATIAL_VIEWER_PICKER_START }
    catch { $dialog.SelectedPath = $env:SPATIAL_VIEWER_PICKER_START }
}
if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
    [Console]::Out.Write($dialog.SelectedPath)
}
"#;
        let script = match kind {
            DialogKind::Folder => folder_script,
            DialogKind::Image => image_script,
        };
        for (shell, extra_args) in [("pwsh", [].as_slice()), ("powershell", ["-STA"].as_slice())] {
            let mut command = std::process::Command::new(shell);
            command.arg("-NoProfile");
            command.args(extra_args);
            command.args(["-Command", script]);
            if let Some(initial) = initial_directory.as_deref() {
                command.env("SPATIAL_VIEWER_PICKER_START", initial);
            }
            let Ok(output) = command.output() else {
                continue;
            };
            if !output.status.success() {
                continue;
            }
            let selected = String::from_utf8_lossy(&output.stdout)
                .trim_end_matches(['\r', '\n'])
                .to_owned();
            return if selected.is_empty() {
                FolderPickOutcome::Cancelled
            } else {
                FolderPickOutcome::Selected(selected)
            };
        }
        FolderPickOutcome::Unavailable(
            "No file dialog available (PowerShell could not be started).".to_owned(),
        )
    }

    #[cfg(target_os = "macos")]
    {
        let title = kind.title();
        let choose = match kind {
            DialogKind::Folder => format!("choose folder with prompt \"{title}\""),
            DialogKind::Image => {
                format!("choose file of type {{\"public.image\"}} with prompt \"{title}\"")
            }
        };
        let script = format!(
            "on run argv\n\
             if (count of argv) > 0 then\n\
               set chosen to {choose} default location (POSIX file (item 1 of argv))\n\
             else\n\
               set chosen to {choose}\n\
             end if\n\
             return POSIX path of chosen\n\
             end run"
        );
        let mut command = std::process::Command::new("osascript");
        command.args(["-e", &script]);
        if let Some(initial) = initial_directory.as_deref() {
            command.arg(initial);
        }
        let output = match command.output() {
            Ok(output) => output,
            Err(error) => {
                return FolderPickOutcome::Unavailable(format!(
                    "File dialog failed (osascript: {error})."
                ));
            }
        };
        if output.status.success() {
            let trimmed = output.stdout.strip_suffix(b"\n").unwrap_or(&output.stdout);
            if trimmed.is_empty() {
                return FolderPickOutcome::Cancelled;
            }
            let Ok(path_str) = std::str::from_utf8(trimmed) else {
                return FolderPickOutcome::Unavailable(
                    "Selected path is not valid UTF-8.".to_owned(),
                );
            };
            let selected = if path_str.len() > 1 {
                path_str.strip_suffix('/').unwrap_or(path_str)
            } else {
                path_str
            };
            if !Path::new(selected).is_absolute() {
                return FolderPickOutcome::Unavailable(format!(
                    "Selected location is not on this computer ({selected})."
                ));
            }
            return FolderPickOutcome::Selected(selected.to_owned());
        }
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("(-128)") {
            return FolderPickOutcome::Cancelled;
        }
        let detail = stderr
            .lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .map(str::trim)
            .unwrap_or("unexpected exit");
        FolderPickOutcome::Unavailable(format!("File dialog failed (osascript: {detail})."))
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        pick_via_portal(kind, initial_directory.as_deref())
    }

    #[cfg(not(any(target_os = "windows", unix)))]
    {
        let _ = (kind, initial_directory);
        FolderPickOutcome::Unavailable("File dialog is not supported on this platform.".to_owned())
    }
}

/// While streaming, `total` counts only the points discovered so far, so it
/// must not read as the catalog's size. `shown` falls below `total` only when
/// the projection limit caps the page.
fn catalog_load_status(shown: usize, total: usize, complete: bool) -> String {
    let progress = if complete {
        format!("Loaded {total} points")
    } else {
        format!("Streaming: {total} points found so far")
    };
    if shown < total {
        format!("{progress}; showing {shown} (--limit).")
    } else {
        format!("{progress}.")
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn finite_catalog_requests_use_the_sources_supported_by_the_server() {
        let root = crate::sources_store::local_root_entry("/media/one");
        let catalog = spatial_api::UrlCatalog::new("https://example.test/gallery/*");
        let sources = [root, catalog.to_source_entry()];
        let legacy = with_catalog_sources(ProjectionRequest::new(10), &sources, false);
        assert_eq!(legacy.roots, ["/media/one"]);
        assert_eq!(legacy.url_catalogs, [catalog]);
        assert!(legacy.sources.is_empty());

        let dynamic = with_catalog_sources(ProjectionRequest::new(10), &sources, true);
        assert_eq!(dynamic.sources, sources);
        assert!(dynamic.roots.is_empty() && dynamic.url_catalogs.is_empty());
    }

    #[test]
    fn load_status_marks_streamed_totals_as_partial_and_reports_the_limit() {
        assert_eq!(
            catalog_load_status(1024, 1024, false),
            "Streaming: 1024 points found so far."
        );
        assert_eq!(catalog_load_status(85, 85, true), "Loaded 85 points.");
        assert_eq!(
            catalog_load_status(10_000, 52_000, true),
            "Loaded 52000 points; showing 10000 (--limit)."
        );
    }
    use crate::folders::{apply_folder_changes, FolderKey, ManualPlacement, FOLDER_PREVIEW_SCALE};
    use crate::tests::test_scene;
    use crate::{FlyCamera, CAMERA_VELOCITY_RESPONSE_PER_SECOND};
    use spatial_api::{ControlValue, PointGroup};
    use spatial_viewer_ui::BillboardFacingSettings;
    use std::sync::mpsc::sync_channel;

    pub(crate) fn test_snapshot(points: &[(usize, [f32; 3])], complete: bool) -> LoadedCatalog {
        let mut projection = test_scene().projection;
        projection.points = points
            .iter()
            .map(|&(image_id, position)| spatial_api::ProjectionPoint {
                image_id,
                point_key: None,
                position,
                metric_position: None,
                group: None,
                path: format!("{image_id}.png"),
                width: Some(64),
                height: Some(64),
                media_type: "image".to_owned(),
                duration_seconds: None,
                coordinate_labels: [None, None, None],
                web: None,
                score: None,
                status: Default::default(),
                semantic_target_eligible: false,
                mutable_position: false,
                media_rev: 0,
                primary_rev: 0,
                caps: Vec::new(),
                face_path: None,
                face_label: None,
                score_detail: None,
                progress: None,
                position_provisional: false,
            })
            .collect();
        projection.total = points.len();
        LoadedCatalog {
            panel: Some(ControlPanel::default()),
            projection,
            complete,
            roots: None,
        }
    }

    /// Everything `poll_catalog_load_task` and `apply_folder_changes` read,
    /// with a camera and a load task fed by the returned sender.
    pub(crate) fn catalog_app() -> (
        App,
        Entity,
        std::sync::mpsc::SyncSender<Result<PreparedProjection, String>>,
    ) {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.insert_resource(test_scene());
        app.insert_resource(ControlPanelState::default());
        app.init_resource::<FolderViewState>();
        app.init_resource::<StartMenuState>();
        app.init_resource::<PauseMenuState>();
        app.init_resource::<AnimationSettings>();
        app.insert_resource(BillboardControls::new(8, 64));
        app.init_resource::<BillboardFacingSettings>();
        app.init_resource::<BillboardStats>();
        app.insert_resource(NavigationSettings::new(2.0, 6.0));
        app.insert_resource(NavigationTargets::from_positions([]));
        app.insert_resource(ImageLoadingState::new(Vec::new(), 8, 1, 64));
        app.init_resource::<crate::tier_classifier::BillboardTierStore>();
        app.init_resource::<PointCloud>();
        app.init_resource::<PointCloudRenderBridge>();
        app.init_resource::<ViewBounds>();
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<StandardMaterial>>();
        app.init_resource::<Assets<PointCloudMaterial>>();
        app.init_resource::<Assets<ShaderStorageBuffer>>();
        app.init_resource::<Assets<Image>>();
        let camera = app
            .world_mut()
            .spawn((
                Transform::default(),
                FlyCamera {
                    yaw: 0.0,
                    pitch: 0.0,
                    sensitivity: 0.0025,
                    velocity: Vec3::ZERO,
                    velocity_response: CAMERA_VELOCITY_RESPONSE_PER_SECOND,
                },
                Projection::default(),
            ))
            .id();
        let (sender, receiver) = sync_channel(1);
        app.insert_resource(CatalogLoadTask {
            receiver: Mutex::new(Some(receiver)),
            first_snapshot: true,
            catalog: true,
            ..CatalogLoadTask::default()
        });
        app.init_resource::<InitialPlayerPlacement>();
        app.init_resource::<AxisGizmoLabels>();
        app.add_systems(
            Update,
            (poll_catalog_load_task, apply_folder_changes).chain(),
        );
        (app, camera, sender)
    }

    #[test]
    fn submits_for_distinct_controls_wait_in_line_behind_a_running_load() {
        let (mut app, _, _sender) = catalog_app();
        app.insert_resource(ArrangementStore::in_memory())
            .add_systems(Update, apply_control_submit_requests);
        let panel: ControlPanel = serde_json::from_str(
            r#"{"revision": 1, "widgets": [
                {"kind": "text", "id": "neg", "label": "Neg", "value": "", "submits": true},
                {"kind": "toggle", "id": "grid", "label": "Grid", "value": false, "submits": true}
            ]}"#,
        )
        .expect("test panel parses");
        app.world_mut()
            .resource_mut::<ControlPanelState>()
            .apply_panel(panel, 0, 0);
        let text = |value: &str| ControlValue::Text(value.to_owned());

        // Submits that arrive in separate frames coalesce per control too.
        for (control_id, value) in [
            ("neg", text("warm")),
            ("neg", text("warmer")),
            ("grid", ControlValue::Bool(true)),
            ("neg", text("warmest")),
        ] {
            app.world_mut()
                .resource_mut::<ControlPanelState>()
                .set_value(control_id, value);
            app.update();
        }
        let mut task = app.world_mut().resource_mut::<CatalogLoadTask>();
        let queued: Vec<_> = task
            .pending_submits
            .iter()
            .map(|submit| {
                (
                    submit.activated.as_deref().unwrap_or_default(),
                    submit.values["neg"].as_text(),
                    submit.values["grid"].as_bool(),
                )
            })
            .collect();
        assert_eq!(
            queued,
            [
                ("neg", "warmer".to_owned(), false),
                ("grid", "warmer".to_owned(), true),
                ("neg", "warmest".to_owned(), true),
            ]
        );

        // Giving the load up brings every queued edit back as a draft.
        task.stop();
        assert!(task.pending_submits.is_empty());
        app.update();
        let controls = app.world().resource::<ControlPanelState>();
        assert_eq!(controls.value("neg"), Some(&text("warmest")));
        assert!(controls.is_edited("neg") && controls.is_edited("grid"));
    }

    #[test]
    fn startup_with_saved_sources_loads_in_the_scene_and_empty_sources_open_options() {
        for (saved, rootless) in [(true, false), (false, false), (false, true)] {
            let mut app = App::new();
            let sources = saved.then(|| crate::sources_store::local_root_entry("/media/catalog"));
            app.insert_resource(RestoredCatalog {
                sources: sources.into_iter().collect(),
                ..default()
            })
            .init_resource::<StartMenuState>()
            .init_resource::<PauseMenuState>()
            .add_systems(Update, restore_last_catalog);
            app.world_mut().resource_mut::<StartMenuState>().rootless = rootless;
            app.update();

            let world = app.world_mut();
            let pause = world.resource::<PauseMenuState>();
            assert_eq!(pause.paused, !saved);
            assert_eq!(pause.catalog_options_open(), !saved);
            let mut start = world.resource_mut::<StartMenuState>();
            assert_eq!(start.take_load_request(), saved || rootless);
            assert_eq!(start.sources.len(), usize::from(saved));
            assert_eq!(
                world.resource::<RestoredCatalog>().automatic_load_requested,
                saved || rootless
            );
        }
    }

    #[test]
    fn stopping_a_load_closes_its_stream_and_shows_its_progress_no_more() {
        let (_sender, receiver) = sync_channel(1);
        let stream = Arc::new(CatalogStreamControl::default());
        let mut task = CatalogLoadTask {
            receiver: Mutex::new(Some(receiver)),
            sources_to_remember: Some(Vec::new()),
            stream: Some(stream.clone()),
            ..CatalogLoadTask::default()
        };
        stream.report_progress("Reading https://site.example/".to_owned());
        assert_eq!(
            stream.take_progress().as_deref(),
            Some("Reading https://site.example/")
        );
        assert_eq!(stream.take_progress(), None);

        task.stop();

        assert!(stream.stopped());
        assert!(task.is_idle());
        assert!(task.stream.is_none());
        assert_eq!(task.take_sources_to_remember(), Some(Vec::new()));
    }

    #[test]
    fn a_remembered_camera_is_placed_instead_of_the_initial_view() {
        let (mut app, camera, sender) = catalog_app();
        let saved = SavedCamera {
            position: [3.0, -2.0, 40.0],
            yaw: 0.7,
            pitch: -0.3,
            base_speed: 9.0,
        };
        app.world_mut()
            .resource_mut::<InitialPlayerPlacement>()
            .remembered = Some(saved);
        let input = FolderViewState::default().layout_input(
            test_scene().billboard_world_size,
            &FolderScene::default(),
            &ManualArrangement::default(),
        );
        assert!(prepare_loaded_catalog(
            &sender,
            &mut HashMap::new(),
            test_snapshot(&[(0, [100.0, 20.0, 30.0])], true),
            &input,
        ));
        app.update();
        let transform = app.world().get::<Transform>(camera).unwrap();
        let origin = app.world().resource::<ExplorerScene>().folders.origin;
        assert!(
            transform
                .translation
                .distance(origin + Vec3::new(3.0, -2.0, 40.0))
                < 1e-4
        );
        let fly_camera = app.world().get::<FlyCamera>(camera).unwrap();
        assert_eq!((fly_camera.yaw, fly_camera.pitch), (0.7, -0.3));
        assert_eq!(app.world().resource::<NavigationSettings>().base_speed, 9.0);
        let placement = app.world().resource::<InitialPlayerPlacement>();
        assert!(placement.settled());
    }

    #[test]
    fn streamed_snapshots_position_player_once_and_keep_camera_during_updates() {
        let (mut app, camera, sender) = catalog_app();
        let cube_size = test_scene().billboard_world_size;
        let input = FolderViewState::default().layout_input(
            cube_size,
            &FolderScene::default(),
            &ManualArrangement::default(),
        );
        // Snapshots go through the same stabilising preparation the load
        // thread applies, sharing one pin map across the stream.
        let mut stable_positions = HashMap::new();
        assert!(prepare_loaded_catalog(
            &sender,
            &mut stable_positions,
            test_snapshot(&[(0, [100.0, 20.0, 30.0])], false),
            &input,
        ));
        app.update();
        let first_world = Vec3::new(100.0, 20.0, 30.0) * cube_size;
        let distance = initial_camera_distance(cube_size, cube_size);
        let initial = *app.world().get::<Transform>(camera).unwrap();
        assert!(
            initial
                .translation
                .distance(first_world + Vec3::new(distance, distance * 0.45, distance))
                < 1e-3
        );
        assert_eq!(
            app.world()
                .resource::<ExplorerScene>()
                .projection
                .points
                .len(),
            1
        );
        assert!(!app.world().resource::<PauseMenuState>().paused);
        let moved = Vec3::new(101.0, 25.0, 55.0);
        app.world_mut()
            .get_mut::<Transform>(camera)
            .unwrap()
            .translation = moved;
        assert!(prepare_loaded_catalog(
            &sender,
            &mut stable_positions,
            test_snapshot(&[(0, [200.0, 20.0, 30.0]), (1, [300.0, 20.0, 30.0])], true,),
            &input,
        ));
        app.update();
        assert_eq!(
            app.world().get::<Transform>(camera).unwrap().translation,
            moved
        );
        assert_eq!(
            app.world().resource::<ExplorerScene>().image_points[0].position,
            first_world
        );
        assert_eq!(app.world().resource::<PointCloud>().point_count(), 2);
        assert!(!app.world().resource::<StartMenuState>().loading);
    }

    /// Runs frames until the scene has caught up with the folder state.
    fn settle_folders(app: &mut App) {
        for _ in 0..500 {
            app.update();
            let revision = app.world().resource::<FolderViewState>().revision();
            if app.world().resource::<ExplorerScene>().folders.revision == revision {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        panic!("the folder relayout never arrived");
    }

    #[test]
    fn opening_a_folder_reveals_its_images_and_keeps_drags() {
        let (mut app, _camera, sender) = catalog_app();
        let mut snapshot = test_snapshot(
            &[
                (0, [0.0; 3]),
                (1, [0.0; 3]),
                (2, [0.0; 3]),
                (3, [0.0; 3]),
                (4, [0.0; 3]),
            ],
            true,
        );
        for (point, offset) in snapshot
            .projection
            .points
            .iter_mut()
            .zip([-2.0, -1.0, 0.0, 1.0, 2.0])
        {
            point.group = Some(PointGroup {
                key: "folder".to_owned(),
                index: [0, 0, 0],
                offset: [offset, 0.0, 0.0],
            });
        }
        let cube_size = test_scene().billboard_world_size;
        let input = FolderViewState::default().layout_input(
            cube_size,
            &FolderScene::default(),
            &ManualArrangement::default(),
        );
        assert!(prepare_loaded_catalog(
            &sender,
            &mut HashMap::new(),
            snapshot,
            &input
        ));
        app.update();

        // Closed: four previews, small, and the fifth image hidden.
        let scene = app.world().resource::<ExplorerScene>();
        assert_eq!(scene.image_points.len(), 4);
        assert!(scene.image_points.iter().all(|point| point.scale < 1.0));
        let folder = scene
            .folders
            .get(&FolderKey::group("folder"))
            .unwrap()
            .clone();
        let hidden = (0..5)
            .find(|image_id| !folder.previews.contains(image_id))
            .unwrap();

        let dragged = Vec3::new(0.0, 40.0, 0.0);
        app.world()
            .resource::<CatalogLoadTask>()
            .arrangement()
            .place(folder.previews[0], ManualPlacement::Loose(dragged));
        app.world_mut()
            .resource_mut::<FolderViewState>()
            .toggle(&folder.key, 0.0);
        settle_folders(&mut app);

        let scene = app.world().resource::<ExplorerScene>();
        let point = |image_id: usize| {
            scene
                .image_points
                .iter()
                .find(|point| point.image_id == image_id)
                .unwrap()
        };
        assert_eq!(scene.image_points.len(), 5);
        assert_eq!(point(hidden).scale, 1.0);
        // Where its folder, now four images wide, packs it.
        let opened = scene.folders.get(&folder.key).unwrap();
        let (_, offset) = opened
            .members
            .iter()
            .find(|(image_id, _)| *image_id == hidden)
            .unwrap();
        assert_eq!(point(hidden).position, opened.home + *offset * cube_size);
        // The toggled folder stays where it was.
        assert_eq!(
            scene
                .folders
                .get(&FolderKey::group("folder"))
                .unwrap()
                .center,
            folder.center
        );
        assert_eq!(point(folder.previews[0]).position, dragged);
        assert_eq!(app.world().resource::<PointCloud>().point_count(), 5);

        // Closed again, the folder holds the four images left in it, all of
        // them previews now; the dragged one stays where it was put.
        app.world_mut()
            .resource_mut::<FolderViewState>()
            .toggle(&folder.key, 1.0);
        settle_folders(&mut app);
        let scene = app.world().resource::<ExplorerScene>();
        let closed = scene.folders.get(&folder.key).unwrap();
        assert_eq!(closed.members.len(), 4);
        assert!(closed.previews.contains(&hidden));
        assert!(!closed.previews.contains(&folder.previews[0]));
        let point = |image_id: usize| {
            scene
                .image_points
                .iter()
                .find(|point| point.image_id == image_id)
                .unwrap()
        };
        assert_eq!(point(hidden).scale, FOLDER_PREVIEW_SCALE);
        assert_eq!(point(folder.previews[0]).position, dragged);
    }

    #[test]
    fn score_only_snapshots_keep_billboard_identity() {
        let previous = test_snapshot(&[(0, [0.0; 3])], true).projection;
        let mut next = previous.clone();
        next.score_label = Some("Scored matches".to_owned());
        assert!(projection_updates_scores(&previous, &next));
        next.points[0].score = Some(0.8);
        assert!(projection_updates_scores(&previous, &next));
        assert!(projection_preserves_billboards(&previous, &next));

        next.points[0].position = [1.0; 3];
        assert!(!projection_updates_scores(&previous, &next));
    }

    #[test]
    fn billboard_stats_count_kind_tiles_and_exclude_query_markers() {
        let (mut app, _camera, sender) = catalog_app();
        let mut snapshot = test_snapshot(
            &[(0, [0.0; 3]), (1, [1.0, 0.0, 0.0]), (2, [2.0, 0.0, 0.0])],
            true,
        );
        snapshot.projection.points[1].media_type = "query".to_owned();
        snapshot.projection.points[1].path.clear();
        snapshot.projection.points[2].path.clear();
        let input = FolderViewState::default().layout_input(
            test_scene().billboard_world_size,
            &FolderScene::default(),
            &ManualArrangement::default(),
        );
        assert!(prepare_loaded_catalog(
            &sender,
            &mut HashMap::new(),
            snapshot,
            &input,
        ));
        app.update();
        let stats = app.world().resource::<BillboardStats>();
        // The picture, and the item with no file, which is drawn as a tile;
        // the query marker is neither.
        assert_eq!(stats.entity_count, 2);
        assert_eq!(stats.pending, 2);
    }

    #[test]
    fn streaming_identity_check_allows_coordinate_changes_but_rejects_id_reuse() {
        let previous = test_snapshot(&[(0, [0.0; 3])], false).projection;
        let mut next = test_snapshot(&[(0, [100.0; 3]), (1, [200.0; 3])], true).projection;
        assert!(projection_preserves_billboards(&previous, &next));
        next.points[0].path = "different.png".into();
        assert!(!projection_preserves_billboards(&previous, &next));
    }

    struct OwnedEmptyTempDir(PathBuf);

    impl OwnedEmptyTempDir {
        fn new(prefix: &str) -> Self {
            use std::sync::atomic::AtomicU64;
            use std::time::{SystemTime, UNIX_EPOCH};

            static NEXT_ID: AtomicU64 = AtomicU64::new(0);
            let pid = std::process::id();
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            for _ in 0..64 {
                let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
                let path = std::env::temp_dir().join(format!("{prefix}_{pid}_{nanos}_{seq}"));
                match std::fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(error) => panic!("failed to create temp test directory: {error}"),
                }
            }
            panic!("failed to allocate unique temp test directory");
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for OwnedEmptyTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir(&self.0);
        }
    }

    #[test]
    fn resolve_initial_directory_handles_existing_dir_missing_leaf_and_empty() {
        let base_dir = OwnedEmptyTempDir::new("spatial_viewer_picker_test");
        let base = base_dir.path();

        assert_eq!(resolve_initial_directory(None), None);
        assert_eq!(resolve_initial_directory(Some("")), None);
        assert_eq!(
            resolve_initial_directory(Some(base.to_str().unwrap())),
            Some(base.to_path_buf())
        );
        let missing_leaf = base.join("deleted_leaf");
        assert_eq!(
            resolve_initial_directory(Some(missing_leaf.to_str().unwrap())),
            Some(base.to_path_buf())
        );
        let missing_tree = base.join("missing_parent").join("missing_leaf");
        assert_eq!(
            resolve_initial_directory(Some(missing_tree.to_str().unwrap())),
            None
        );

        let cwd = std::env::current_dir().unwrap();
        let relative_missing_leaf = format!(
            "__nonexistent_picker_hint_{}_{}",
            std::process::id(),
            base.file_name().unwrap().to_str().unwrap()
        );
        assert_eq!(
            resolve_initial_directory(Some(&relative_missing_leaf)),
            Some(cwd)
        );
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn file_uri_to_local_path_decodes_local_uris_and_rejects_remote_or_invalid() {
        assert_eq!(
            file_uri_to_local_path("file:///tmp/my%20folder%20"),
            Ok("/tmp/my folder ".to_owned())
        );
        assert_eq!(
            file_uri_to_local_path("file:///tmp/media%0A"),
            Ok("/tmp/media\n".to_owned())
        );
        assert_eq!(
            file_uri_to_local_path("file:///tmp/a%3Fb%23c%2520/"),
            Ok("/tmp/a?b#c%20".to_owned())
        );
        assert_eq!(file_uri_to_local_path("file:///"), Ok("/".to_owned()));
        assert_eq!(
            file_uri_to_local_path("file://localhost/tmp/dir"),
            Ok("/tmp/dir".to_owned())
        );
        assert_eq!(
            file_uri_to_local_path("FILE:///tmp/dir"),
            Ok("/tmp/dir".to_owned())
        );

        assert!(file_uri_to_local_path("smb://host/share").is_err());
        assert!(file_uri_to_local_path("file://remote-host/share").is_err());
        assert!(file_uri_to_local_path("file:///tmp/a?query").is_err());
        assert!(file_uri_to_local_path("file:///tmp/a#frag").is_err());
        assert_eq!(
            file_uri_to_local_path("file:///tmp/%FF"),
            Err("Selected path is not valid UTF-8.".to_owned())
        );
        assert_eq!(
            file_uri_to_local_path("file:///tmp/a%00b"),
            Err("Selected path contains a NUL byte.".to_owned())
        );
        assert!(file_uri_to_local_path("file:///tmp/bad%2").is_err());
        assert!(file_uri_to_local_path("file:///tmp/bad%ZZ").is_err());
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn portal_outcomes_map_uris_cancellations_and_errors() {
        assert_eq!(portal_uris_to_outcome(&[]), FolderPickOutcome::Cancelled);
        let local = ashpd::Uri::parse("file:///media/my%20catalog").unwrap();
        assert_eq!(
            portal_uris_to_outcome(&[local]),
            FolderPickOutcome::Selected("/media/my catalog".to_owned())
        );
        let remote = ashpd::Uri::parse("smb://host/share").unwrap();
        assert_eq!(
            portal_uris_to_outcome(&[remote]),
            FolderPickOutcome::Unavailable(
                "Selected location is not on this computer (smb://host/share).".to_owned()
            )
        );

        assert_eq!(
            portal_error_to_outcome(ashpd::Error::Response(
                ashpd::desktop::ResponseError::Cancelled
            )),
            FolderPickOutcome::Cancelled
        );
        assert_eq!(
            portal_error_to_outcome(ashpd::Error::Portal(ashpd::PortalError::Cancelled(
                "cancelled".to_owned()
            ))),
            FolderPickOutcome::Cancelled
        );
        match portal_error_to_outcome(ashpd::Error::Response(ashpd::desktop::ResponseError::Other))
        {
            FolderPickOutcome::Unavailable(message) => {
                assert!(message.starts_with("File dialog failed ("));
            }
            other => panic!("expected Unavailable on ResponseError::Other, got {other:?}"),
        }
        assert_eq!(
            portal_error_to_outcome(ashpd::Error::RequiresVersion(3, 2)),
            FolderPickOutcome::Unavailable(
                "Desktop file-chooser portal is too old for folder selection (v2, needs v3+)."
                    .to_owned()
            )
        );
        assert!(is_missing_portal_dbus_error(
            "org.freedesktop.DBus.Error.ServiceUnknown",
            None
        ));
        assert!(is_missing_portal_dbus_error(
            "org.freedesktop.DBus.Error.UnknownInterface",
            None
        ));
        assert!(is_missing_portal_dbus_error(
            "org.freedesktop.DBus.Error.InvalidArgs",
            Some("No such interface 'org.freedesktop.portal.FileChooser'")
        ));
        assert!(!is_missing_portal_dbus_error(
            "org.freedesktop.DBus.Error.AccessDenied",
            None
        ));
        assert_eq!(
            portal_dbus_error_to_outcome(ashpd::zbus::Error::FDO(Box::new(
                ashpd::zbus::fdo::Error::ServiceUnknown(
                    "The name org.freedesktop.portal.Desktop was not provided".to_owned()
                )
            ))),
            FolderPickOutcome::Unavailable(NO_PORTAL_MESSAGE.to_owned())
        );
        assert_eq!(
            portal_dbus_error_to_outcome(ashpd::zbus::Error::FDO(Box::new(
                ashpd::zbus::fdo::Error::InvalidArgs(
                    "No such interface 'org.freedesktop.portal.FileChooser'".to_owned()
                )
            ))),
            FolderPickOutcome::Unavailable(NO_PORTAL_MESSAGE.to_owned())
        );
        match portal_dbus_error_to_outcome(ashpd::zbus::Error::FDO(Box::new(
            ashpd::zbus::fdo::Error::AccessDenied("denied".to_owned()),
        ))) {
            FolderPickOutcome::Unavailable(message) => {
                assert!(message.starts_with("File dialog failed ("));
                assert!(message.contains("denied"));
            }
            other => panic!("expected generic Unavailable for AccessDenied, got {other:?}"),
        }
    }

    #[test]
    fn poll_folder_pick_task_updates_menu_for_selected_cancelled_and_unavailable() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins);
        app.init_resource::<StartMenuState>();
        app.init_resource::<FolderPickTask>();
        app.init_resource::<LastPickedFolder>();
        app.add_systems(Update, poll_folder_pick_task);

        let (sender, receiver) = channel();
        *app.world_mut()
            .resource_mut::<FolderPickTask>()
            .0
            .get_mut()
            .unwrap() = Some(receiver);
        app.world_mut()
            .resource_mut::<StartMenuState>()
            .picking_folder = true;
        sender
            .send(FolderPickOutcome::Selected("/media/catalog".to_owned()))
            .unwrap();
        app.update();
        assert_eq!(
            crate::sources_store::local_roots(&app.world().resource::<StartMenuState>().sources),
            vec!["/media/catalog"]
        );
        assert_eq!(
            app.world().resource::<StartMenuState>().status,
            "Folder added."
        );
        assert!(!app.world().resource::<StartMenuState>().picking_folder);
        assert_eq!(
            app.world().resource::<LastPickedFolder>().0.as_deref(),
            Some("/media/catalog")
        );

        let (sender, receiver) = channel();
        *app.world_mut()
            .resource_mut::<FolderPickTask>()
            .0
            .get_mut()
            .unwrap() = Some(receiver);
        app.world_mut()
            .resource_mut::<StartMenuState>()
            .picking_folder = true;
        sender.send(FolderPickOutcome::Cancelled).unwrap();
        app.update();
        assert_eq!(
            app.world().resource::<StartMenuState>().status,
            "No folder selected."
        );
        assert!(!app.world().resource::<StartMenuState>().picking_folder);

        let (sender, receiver) = channel();
        *app.world_mut()
            .resource_mut::<FolderPickTask>()
            .0
            .get_mut()
            .unwrap() = Some(receiver);
        app.world_mut()
            .resource_mut::<StartMenuState>()
            .picking_folder = true;
        sender
            .send(FolderPickOutcome::Unavailable(
                "No folder dialog available.".to_owned(),
            ))
            .unwrap();
        app.update();
        assert_eq!(
            app.world().resource::<StartMenuState>().status,
            "No folder dialog available."
        );
        assert!(!app.world().resource::<StartMenuState>().picking_folder);
    }

    #[test]
    fn provisional_ready_position_is_not_pinned_until_settled() {
        let mut stable = StablePositions::default();
        let mut point = test_snapshot(&[(1, [1.0, 2.0, 3.0])], false)
            .projection
            .points
            .remove(0);
        point.point_key = Some("reactive:p:1".to_owned());
        point.path.clear();
        point.status = PointStatus::Queued;
        point.position_provisional = true;

        stabilize_streamed_point(&mut point, &mut stable);
        assert!(stable.is_empty());

        // Promoted to Ready while still awaiting layout placement (`position_provisional = true`):
        // must remain unpinned so the layout can settle it once enriched.
        point.status = PointStatus::Ready;
        point.path = "/out/gen_1.png".to_owned();
        stabilize_streamed_point(&mut point, &mut stable);
        assert!(stable.is_empty());

        // Layout places it at its true settled position (`position_provisional = false`):
        // adopts the settled position and freezes it for subsequent updates.
        point.position = [4.5, 2.5, 3.5];
        point.position_provisional = false;
        stabilize_streamed_point(&mut point, &mut stable);
        assert_eq!(point.position, [4.5, 2.5, 3.5]);
        assert_eq!(
            stable.get(&StreamPointIdentity::Key("reactive:p:1".to_owned())),
            Some(&[4.5, 2.5, 3.5])
        );

        let mut drifted = point.clone();
        drifted.position = [9.0, 9.0, 9.0];
        stabilize_streamed_point(&mut drifted, &mut stable);
        assert_eq!(
            drifted.position,
            [4.5, 2.5, 3.5],
            "settled Ready point stays pinned after settling"
        );
    }

    #[test]
    fn delta_preserves_layout_allows_in_place_placeholder_promotion_and_rejects_layout_changes() {
        let mut snapshot = test_snapshot(&[(1, [1.0, 2.0, 3.0]), (2, [5.0, 0.0, 0.0])], false);
        snapshot.projection.points[0].point_key = Some("reactive:p:1".to_owned());
        snapshot.projection.points[0].path.clear();
        snapshot.projection.points[0].status = PointStatus::Queued;
        snapshot.projection.points[0].position_provisional = true;
        snapshot.projection.points[1].point_key = Some("file:/m/2.png".to_owned());

        let input = FolderViewState::default().layout_input(
            test_scene().billboard_world_size,
            &FolderScene::default(),
            &ManualArrangement::default(),
        );
        let prepared = PreparedProjection::new(snapshot, &input);
        let projection = prepared.projection;
        let slots = prepared.metadata_slots;
        let stable = StablePositions::default();

        // Queued -> Generating with live preview at identical position & group preserves layout.
        let mut generating = projection.points[0].clone();
        generating.status = PointStatus::Generating;
        generating.progress = Some(0.5);
        generating.face_path = Some("/cache/preview_1.png".to_owned());
        generating.media_rev = 1;
        assert!(delta_preserves_layout(
            std::slice::from_ref(&generating),
            &[],
            &projection,
            Some(&slots),
            &stable,
        ));

        // Placeholder -> Ready promotion with new primary path at same position preserves layout.
        let mut promoted = generating.clone();
        promoted.status = PointStatus::Ready;
        promoted.path = "/out/gen_1.png".to_owned();
        promoted.face_path = None;
        promoted.media_rev = 2;
        assert!(is_placeholder_promotion(&projection.points[0], &promoted));
        assert!(delta_preserves_layout(
            std::slice::from_ref(&promoted),
            &[],
            &projection,
            Some(&slots),
            &stable,
        ));

        // Settling to a different coordinate triggers a layout update instead of fast-pathing.
        let mut settled_moved = promoted.clone();
        settled_moved.position = [2.0, 2.0, 3.0];
        settled_moved.position_provisional = false;
        assert!(!delta_preserves_layout(
            &[settled_moved],
            &[],
            &projection,
            Some(&slots),
            &stable,
        ));

        // Duplicate key in one batch, non-empty removals, or replacing a Ready item's primary path
        // must not fast-path.
        assert!(!delta_preserves_layout(
            &[promoted.clone(), promoted.clone()],
            &[],
            &projection,
            Some(&slots),
            &stable,
        ));
        assert!(!delta_preserves_layout(
            std::slice::from_ref(&promoted),
            &["file:/m/2.png".to_owned()],
            &projection,
            Some(&slots),
            &stable,
        ));
        let mut ready_repath = projection.points[1].clone();
        ready_repath.path = "/m/other.png".to_owned();
        assert!(!delta_preserves_layout(
            &[ready_repath],
            &[],
            &projection,
            Some(&slots),
            &stable,
        ));
    }

    #[test]
    fn in_place_promotion_metadata_patch_swaps_existing_billboard_without_rebuild_or_camera_jump() {
        let (mut app, camera, sender) = catalog_app();
        let mut snapshot = test_snapshot(&[(1, [1.0, 2.0, 3.0])], true);
        snapshot.projection.points[0].point_key = Some("reactive:p:1".to_owned());
        snapshot.projection.points[0].path.clear();
        snapshot.projection.points[0].status = PointStatus::Queued;
        snapshot.projection.points[0].position_provisional = true;
        snapshot.projection.points[0].coordinate_labels =
            [Some("style:ink".to_owned()), None, None];

        let input = FolderViewState::default().layout_input(
            test_scene().billboard_world_size,
            &FolderScene::default(),
            &ManualArrangement::default(),
        );
        assert!(prepare_loaded_catalog(
            &sender,
            &mut HashMap::new(),
            snapshot,
            &input,
        ));
        app.update();

        // Move the camera to a user-chosen pose; O(1) promotion must not touch it.
        let user_pose = Vec3::new(12.0, -4.0, 19.0);
        app.world_mut()
            .get_mut::<Transform>(camera)
            .unwrap()
            .translation = user_pose;

        let queued_point = app.world().resource::<ExplorerScene>().image_points[0].clone();
        assert_eq!(queued_point.status, PointStatus::Queued);
        assert!(queued_point.is_decodable());
        let (resident_entity, _) =
            crate::image_loading::make_test_resident(app.world_mut(), queued_point);

        // Apply O(1) in-place promotion directly on `scene.projection` + `patch_point_metadata`.
        let mut promoted_api = app.world().resource::<ExplorerScene>().projection.points[0].clone();
        let previous_coords = promoted_api.coordinate_labels.clone();
        promoted_api.status = PointStatus::Ready;
        promoted_api.path = "/out/final.png".to_owned();
        promoted_api.media_rev = 2;
        promoted_api.primary_rev = 2;
        promoted_api.width = Some(1024);
        promoted_api.height = Some(1024);
        promoted_api.coordinate_labels = [
            Some("style:ink".to_owned()),
            Some("mood:calm".to_owned()),
            None,
        ];
        app.world_mut()
            .resource_mut::<ExplorerScene>()
            .projection
            .points[0] = promoted_api;

        let mut patch_state = bevy::ecs::system::SystemState::<(
            Commands,
            ResMut<ExplorerScene>,
            ResMut<ImageLoadingState>,
            ResMut<PointCloud>,
            ResMut<BillboardStats>,
            SceneReloadAssets,
            SceneReloadQueries,
        )>::new(app.world_mut());
        {
            let (
                mut commands,
                mut scene,
                mut loading,
                mut cloud,
                mut stats,
                mut assets,
                mut queries,
            ) = patch_state.get_mut(app.world_mut());
            let mut edits = HashMap::new();
            edits.insert(1, previous_coords);
            queries.patch_point_metadata(
                &mut commands,
                &mut scene,
                &mut loading,
                &mut cloud,
                &mut stats,
                &mut assets,
                edits,
                0.0,
            );
        }
        patch_state.apply(app.world_mut());

        // Existing billboard entity survived with updated metadata and queued texture reload.
        assert_eq!(
            app.world().resource::<ImageLoadingState>().loaded_entity(1),
            Some(resident_entity)
        );
        assert!(app
            .world()
            .resource::<ImageLoadingState>()
            .is_revised_resident(1));
        let billboard = app.world().get::<MediaBillboard>(resident_entity).unwrap();
        assert_eq!(billboard.path.as_ref(), "/out/final.png");
        assert_eq!(billboard.point_key.as_deref(), Some("reactive:p:1"));
        assert_eq!(billboard.primary_rev, 2);
        // The attached surface is still the square StatusCard until `/out/final.png` finishes
        // uploading, while `loaded_point` already tracks the target 1024x1024 metadata.
        assert_eq!(
            billboard.source_size,
            Some(UVec2::splat(crate::kind_tile::TILE_SIDE))
        );
        assert_eq!(
            app.world()
                .resource::<ImageLoadingState>()
                .loaded_point(1)
                .unwrap()
                .source_size,
            Some(UVec2::new(1024, 1024))
        );
        assert_eq!(
            app.world().resource::<ExplorerScene>().image_points[0].status,
            PointStatus::Ready
        );
        assert_eq!(app.world().resource::<BillboardStats>().entity_count, 1);
        assert_eq!(
            app.world().get::<Transform>(camera).unwrap().translation,
            user_pose
        );

        // `follow_loaded_points` during a subsequent snapshot/relayout must also preserve the
        // attached surface's `source_size` while the replacement texture is pending.
        let mut follow_state = bevy::ecs::system::SystemState::<(
            Commands,
            Res<ImageLoadingState>,
            SceneReloadQueries,
        )>::new(app.world_mut());
        {
            let (mut commands, loading, mut queries) = follow_state.get_mut(app.world_mut());
            let folders = FolderScene::default();
            follow_loaded_points(&mut commands, &loading, &folders, 10.0, &mut queries);
        }
        follow_state.apply(app.world_mut());
        assert_eq!(
            app.world()
                .get::<MediaBillboard>(resident_entity)
                .unwrap()
                .source_size,
            Some(UVec2::splat(crate::kind_tile::TILE_SIDE))
        );
    }

    #[test]
    fn unknown_to_ready_decodability_flip_forces_full_rebuild_keeping_atlas_and_tier_store_in_lockstep(
    ) {
        let (mut app, _camera, sender) = catalog_app();
        app.init_resource::<BaseBillboardAtlas>()
            .init_resource::<BaseAtlasRenderBridge>()
            .init_resource::<Assets<BaseBillboardMaterial>>()
            .init_resource::<Assets<ShaderStorageBuffer>>()
            .insert_resource(BaseTileLoader::in_memory(4));
        app.world_mut()
            .resource_mut::<BaseBillboardAtlas>()
            .configure_device(
                crate::media_decode::BillboardTextureEncoding {
                    format: crate::media_decode::BillboardTextureFormat::Bc7,
                    max_texture_side: 256,
                },
                4,
            );

        let mut snapshot = test_snapshot(&[(1, [1.0, 2.0, 3.0]), (2, [5.0, 0.0, 0.0])], false);
        snapshot.projection.points[0].point_key = Some("file:/m/1.png".to_owned());
        snapshot.projection.points[0].path = "/m/1.png".to_owned();
        snapshot.projection.points[0].status = PointStatus::Unknown;
        snapshot.projection.points[1].point_key = Some("file:/m/2.png".to_owned());
        snapshot.projection.points[1].path = "/m/2.png".to_owned();
        snapshot.projection.points[1].status = PointStatus::Ready;

        let input = FolderViewState::default().layout_input(
            test_scene().billboard_world_size,
            &FolderScene::default(),
            &ManualArrangement::default(),
        );
        assert!(prepare_loaded_catalog(
            &sender,
            &mut HashMap::new(),
            snapshot,
            &input,
        ));
        app.update();

        // Point 1 started `Unknown` (non-decodable) so neither `BaseBillboardAtlas`
        // nor `BillboardTierStore` holds a row for it.
        {
            let tiers = app
                .world()
                .resource::<crate::tier_classifier::BillboardTierStore>();
            let atlas = app.world().resource::<BaseBillboardAtlas>();
            let loading = app.world().resource::<ImageLoadingState>();
            let loader = app.world().resource::<BaseTileLoader>();
            assert!(!tiers.contains(1));
            assert!(atlas.visual_hash_of(1).is_none());
            assert!(tiers.contains(2));
            assert!(atlas.visual_hash_of(2).is_some());
            crate::tier_classifier::audit_state_consistency(tiers, loading, atlas, Some(loader));
        }

        // Same-path `Unknown -> Ready` flips decodability, so `delta_preserves_layout`
        // MUST reject the metadata-only fast path (and likewise for `Ready -> Unknown`).
        let mut ready_1 = app.world().resource::<ExplorerScene>().projection.points[0].clone();
        ready_1.status = PointStatus::Ready;
        let mut unknown_2 = app.world().resource::<ExplorerScene>().projection.points[1].clone();
        unknown_2.status = PointStatus::Unknown;
        {
            let scene = app.world().resource::<ExplorerScene>();
            let slots = app.world().resource::<ProjectionMetadataSlots>();
            let stable = StablePositions::default();
            assert!(
                !delta_preserves_layout(
                    std::slice::from_ref(&ready_1),
                    &[],
                    &scene.projection,
                    Some(slots),
                    &stable,
                ),
                "Unknown -> Ready decodability flip must route through full projection rebuild"
            );
            assert!(
                !delta_preserves_layout(
                    std::slice::from_ref(&unknown_2),
                    &[],
                    &scene.projection,
                    Some(slots),
                    &stable,
                ),
                "Ready -> Unknown decodability flip must route through full projection rebuild"
            );
        }

        // Apply the same-path `Unknown -> Ready` projection via the full rebuild
        // path and confirm `BaseBillboardAtlas`, `BaseTileLoader`, and
        // `BillboardTierStore` stay in exact lockstep.
        let mut rebuilt = app.world().resource::<ExplorerScene>().projection.clone();
        rebuilt.points[0] = ready_1;
        assert!(prepare_loaded_catalog(
            &sender,
            &mut HashMap::new(),
            LoadedCatalog {
                panel: Some(ControlPanel::default()),
                projection: rebuilt,
                complete: true,
                roots: None,
            },
            &input,
        ));
        app.update();

        let tiers = app
            .world()
            .resource::<crate::tier_classifier::BillboardTierStore>();
        let atlas = app.world().resource::<BaseBillboardAtlas>();
        let loading = app.world().resource::<ImageLoadingState>();
        let loader = app.world().resource::<BaseTileLoader>();
        assert!(tiers.contains(1));
        assert!(
            atlas.visual_hash_of(1).is_some(),
            "BaseBillboardAtlas must contain a row matching BillboardTierStore after Unknown -> Ready"
        );
        assert!(loader.is_tracked(1));
        crate::tier_classifier::audit_state_consistency(tiers, loading, atlas, Some(loader));
    }

    #[test]
    fn settled_morph_failed_generating_hero_retries_at_displayed_position_on_ready_patch() {
        use bevy::ecs::system::RunSystemOnce;

        let (mut app, _camera, sender) = catalog_app();
        let catalog_pos = [100.0, 0.0, -200.0];
        let morphed_pos = Vec3::new(1.5, 2.0, -5.0);
        let mut snapshot = test_snapshot(&[(7, catalog_pos)], true);
        snapshot.projection.points[0].point_key = Some("file:/m/7.png".to_owned());
        snapshot.projection.points[0].path = "/m/7.png".to_owned();
        snapshot.projection.points[0].status = PointStatus::Generating;

        let input = FolderViewState::default().layout_input(
            test_scene().billboard_world_size,
            &FolderScene::default(),
            &ManualArrangement::default(),
        );
        assert!(prepare_loaded_catalog(
            &sender,
            &mut HashMap::new(),
            snapshot,
            &input,
        ));
        app.update();

        let generating = app.world().resource::<ExplorerScene>().image_points[0].clone();
        assert_eq!(generating.image_id, 7);
        let mut ready = generating.clone();
        ready.status = PointStatus::Ready;

        // Simulate a settled morph landing at `morphed_pos` and the Generating
        // Hero failing before promotion to Ready (removing it from `pending`).
        {
            let mut loading = app.world_mut().resource_mut::<ImageLoadingState>();
            loading.mark_failed_for_test(&generating);
            assert!(
                loading.place_of(7).is_none(),
                "failed nonresident Hero has no entry in pending/loaded/in_flight"
            );
        }
        {
            let mut tiers = app
                .world_mut()
                .resource_mut::<crate::tier_classifier::BillboardTierStore>();
            tiers.set_position(7, morphed_pos);
            tiers.set_hero_failed(7, true);
        }

        // Apply the in-place `Generating -> Ready` metadata patch while morph is settled.
        app.world_mut()
            .run_system_once(
                move |mut commands: Commands,
                      mut loading: ResMut<ImageLoadingState>,
                      mut cloud: ResMut<PointCloud>,
                      mut images: ResMut<Assets<Image>>,
                      mut materials: ResMut<Assets<StandardMaterial>>,
                      mut tiers: ResMut<crate::tier_classifier::BillboardTierStore>| {
                    let retired = patch_billboard_point_stores(
                        &mut commands,
                        &generating,
                        &ready,
                        &mut loading,
                        &mut cloud,
                        &mut images,
                        &mut materials,
                        None,
                        None,
                        None,
                        None,
                        None,
                        true,
                        &mut tiers,
                    );
                    assert!(!retired);
                },
            )
            .unwrap();

        let loading = app.world().resource::<ImageLoadingState>();
        let tiers = app
            .world()
            .resource::<crate::tier_classifier::BillboardTierStore>();
        assert_eq!(
            loading.place_of(7),
            Some(morphed_pos),
            "retried Hero must enter pending at the settled morph's displayed position, not catalog_pos"
        );
        assert_eq!(tiers.position_of(7), Some(morphed_pos));
        assert!(!loading.is_failed(7));
        assert!(!tiers.is_hero_failed(7));
    }
}
