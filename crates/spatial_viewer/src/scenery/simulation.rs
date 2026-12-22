//! Temporary picture and folder poses. Only the display stores follow the
//! simulation. The catalog, placement history and saved folder layout keep
//! their anchors.

use std::collections::BTreeSet;
use std::hash::{Hash, Hasher};

use bevy::{
    camera::primitives::Aabb, ecs::system::SystemParam, platform::collections::HashMap, prelude::*,
};
use spatial_viewer_ui::{
    scenery::{SceneryRequest, ScenerySettings, SceneryStatus, SceneryTool},
    BillboardFacingSettings, ControlPanelState, NavigationTargets,
};

use super::{
    physics::{Body, Solver},
    surface::{Basin, Waves},
    Surface,
};
use crate::{
    base_atlas::{BaseAtlasChunkEntity, BaseBillboardAtlas},
    folders::{face_camera, FolderKey, FolderScene, RetiringBillboard},
    image_loading::{content_half_extents, BillboardPoint, ImageLoadingState, MediaBillboard},
    image_morph::ImageMorph,
    manual_spacing::{ImagePointIndex, SelectionState},
    point_cloud::PointCloud,
    splat::SplatActive,
    tier_classifier::BillboardTierStore,
    ExplorerScene, FlyCamera,
};

const MAX_FIRES: usize = 32;

#[derive(Clone, Debug, PartialEq, Eq)]
enum BodyTarget {
    Image(usize),
    Folder(FolderKey),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ToolTarget {
    Auto,
    Image(usize),
    Folder(FolderKey),
}

#[derive(Resource, Default)]
pub(crate) struct Simulation {
    bodies: Vec<Body>,
    targets: Vec<BodyTarget>,
    image_slots: HashMap<usize, usize>,
    folder_slots: HashMap<FolderKey, usize>,
    /// Last displayed world position of loose bodies, to skip redundant display
    /// updates when a body has settled.
    last_placed: HashMap<usize, Vec3>,
    /// Live world position of every billboard contained inside a physics folder
    /// (both closed-folder previews and open-folder members).
    contained_positions: HashMap<usize, Vec3>,
    /// Live world center of every visible folder (top-level and nested).
    contained_folder_positions: HashMap<FolderKey, Vec3>,
    solver: Solver,
    catalog_generation: Option<u64>,
    folder_generation: Option<u64>,
    /// Cached `(image_id, root_folder_slot, layout_offset_from_root_center)` so
    /// per-frame containment updates touch only folder members rather than scanning
    /// the entire catalog.
    contained_member_cache: Vec<(usize, usize, Vec3)>,
    /// Cached `(subfolder_key, root_folder_slot, layout_offset_from_root_center)`.
    contained_folder_cache: Vec<(FolderKey, usize, Vec3)>,
    /// Last seen `(point_count, folder_count)` to avoid redundant rebuilds when
    /// unrelated fields on `ExplorerScene` mutate.
    last_scene_counts: (usize, usize),
    running: bool,
    pub(super) burning: BTreeSet<usize>,
    pub(super) burning_folders: BTreeSet<FolderKey>,
    actions: Vec<(ToolTarget, SceneryTool)>,
}

fn eligible(point: &BillboardPoint) -> bool {
    point.scale >= 1.0 && point.is_decodable()
}

fn folder_body_id(key: &FolderKey) -> usize {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    key.hash(&mut hasher);
    let raw = hasher.finish() as usize;
    (1usize << (usize::BITS - 1)) | (raw & ((1usize << (usize::BITS - 1)) - 1))
}

fn top_level_folder_index(folders: &FolderScene, mut index: usize) -> usize {
    while let Some(parent) = folders.folders[index].parent {
        index = parent;
    }
    index
}

struct ToolView {
    pose: Transform,
    clip_from_world: Mat4,
    cutaway: f32,
}

impl ToolView {
    fn new(pose: Transform, projection: &Projection, cutaway: f32) -> Self {
        Self {
            pose,
            clip_from_world: projection.get_clip_from_view() * pose.to_matrix().inverse(),
            cutaway,
        }
    }

    fn in_view(&self, position: Vec3) -> bool {
        let clip = self.clip_from_world * position.extend(1.);
        clip.w > 0.
            && clip.z > 0.
            && clip.z <= clip.w
            && clip.xy().abs().max_element() < clip.w
            && position.distance_squared(self.pose.translation) >= self.cutaway.powi(2)
    }
}

impl Simulation {
    pub(crate) fn request(&mut self, id: usize, tool: SceneryTool) {
        self.actions.push((ToolTarget::Image(id), tool));
    }

    pub(crate) fn request_folder(&mut self, key: FolderKey, tool: SceneryTool) {
        self.actions.push((ToolTarget::Folder(key), tool));
    }

    pub(crate) fn is_displacing(&self) -> bool {
        !self.bodies.is_empty()
    }

    pub(crate) fn is_burning_image(&self, id: usize) -> bool {
        self.burning.contains(&id)
    }

    pub(crate) fn is_burning_folder(&self, key: &FolderKey) -> bool {
        self.burning_folders.contains(key)
    }

    pub(crate) fn has_any_fire(&self) -> bool {
        !self.burning.is_empty() || !self.burning_folders.is_empty()
    }

    pub(crate) fn position(&self, id: usize) -> Option<Vec3> {
        self.image_slots
            .get(&id)
            .map(|&slot| self.bodies[slot].position)
            .or_else(|| self.contained_positions.get(&id).copied())
    }

    pub(crate) fn folder_position(&self, scene: &ExplorerScene, key: &FolderKey) -> Option<Vec3> {
        if let Some(&pos) = self.contained_folder_positions.get(key) {
            return Some(pos);
        }
        let idx = scene.folders.index_of(key)?;
        let root_idx = top_level_folder_index(&scene.folders, idx);
        let root = &scene.folders.folders[root_idx];
        let &slot = self.folder_slots.get(&root.key)?;
        let delta = self.bodies[slot].position - root.center;
        Some(scene.folders.folders[idx].center + delta)
    }

    pub(crate) fn aim(&self, scene: &ExplorerScene, targets: &mut NavigationTargets) {
        if self.is_displacing() {
            targets.replace_positions(
                scene
                    .image_points
                    .iter()
                    .map(|p| self.position(p.image_id).unwrap_or(p.position)),
            );
        }
    }

    fn resolve_targets(
        &mut self,
        scene: &ExplorerScene,
        selected: &SelectionState,
        view: &ToolView,
        same_catalog: bool,
    ) {
        let automatic = |(target, tool): &(ToolTarget, SceneryTool)| {
            *target == ToolTarget::Auto
                && matches!(
                    tool,
                    SceneryTool::Ignite | SceneryTool::Toss | SceneryTool::Ripple
                )
        };
        if !self.actions.iter().any(automatic)
            || selected.selected().next().is_some()
            || selected.selected_folders().next().is_some()
        {
            return;
        }
        let shown_image = |p: &BillboardPoint| {
            if same_catalog {
                self.position(p.image_id).unwrap_or(p.position)
            } else {
                p.position
            }
        };
        let mut best: Option<(bool, f32, u8, usize, ToolTarget)> = None;
        for p in scene.image_points.iter().filter(|p| eligible(p)) {
            let pos = shown_image(p);
            let candidate = (
                view.in_view(pos),
                pos.distance_squared(view.pose.translation),
                0u8,
                p.image_id,
                ToolTarget::Image(p.image_id),
            );
            let better = best.as_ref().is_none_or(|cur| {
                candidate
                    .0
                    .cmp(&cur.0)
                    .reverse()
                    .then_with(|| candidate.1.total_cmp(&cur.1))
                    .then_with(|| candidate.2.cmp(&cur.2))
                    .then_with(|| candidate.3.cmp(&cur.3))
                    .is_lt()
            });
            if better {
                best = Some(candidate);
            }
        }
        for (idx, folder) in scene.folders.folders.iter().enumerate() {
            if !folder.visible || folder.parent.is_some() {
                continue;
            }
            let pos = if same_catalog {
                self.folder_position(scene, &folder.key)
                    .unwrap_or(folder.center)
            } else {
                folder.center
            };
            let candidate = (
                view.in_view(pos),
                pos.distance_squared(view.pose.translation),
                1u8,
                idx,
                ToolTarget::Folder(folder.key.clone()),
            );
            let better = best.as_ref().is_none_or(|cur| {
                candidate
                    .0
                    .cmp(&cur.0)
                    .reverse()
                    .then_with(|| candidate.1.total_cmp(&cur.1))
                    .then_with(|| candidate.2.cmp(&cur.2))
                    .then_with(|| candidate.3.cmp(&cur.3))
                    .is_lt()
            });
            if better {
                best = Some(candidate);
            }
        }
        if let Some((_, _, _, _, resolved)) = best {
            for action in &mut self.actions {
                if automatic(action) {
                    action.0 = resolved.clone();
                }
            }
        }
    }

    /// Rebuilds the active physics body set for all eligible loose billboards
    /// and all visible top-level folders (never capping or evicting bodies).
    /// Returns the IDs of billboards whose poses should be restored to anchors
    /// (only when physics stops or an item leaves simulation).
    fn rebuild(
        &mut self,
        scene: &ExplorerScene,
        unit: f32,
        running: bool,
        same_catalog: bool,
    ) -> Vec<usize> {
        let mut next_bodies = Vec::new();
        let mut next_targets = Vec::new();
        let mut next_image_slots = HashMap::default();
        let mut next_folder_slots = HashMap::default();
        self.running = running;

        if running {
            // 1. Visible top-level folders are full physics bodies. Opening or
            //    closing a folder keeps its live position and velocity while
            //    updating its box half-extents and keeping its members inside.
            let mut top_folders: Vec<_> = scene
                .folders
                .folders
                .iter()
                .filter(|f| f.visible && f.parent.is_none())
                .collect();
            top_folders.sort_unstable_by(|a, b| a.key.cmp(&b.key));
            for folder in top_folders {
                let half = Vec2::new(
                    (folder.size.x.max(folder.size.z) * 0.5).max(0.15 * unit),
                    (folder.size.y * 0.5).max(0.15 * unit),
                );
                let mut body = Body::new(folder_body_id(&folder.key), folder.center, half);
                if same_catalog {
                    if let Some(&old_slot) = self.folder_slots.get(&folder.key) {
                        let old = self.bodies[old_slot];
                        body = Body {
                            anchor: folder.center,
                            half,
                            ..old
                        };
                    }
                }
                let slot = next_bodies.len();
                next_bodies.push(body);
                next_targets.push(BodyTarget::Folder(folder.key.clone()));
                next_folder_slots.insert(folder.key.clone(), slot);
            }

            // 2. All eligible loose billboards (not inside any folder) simulate
            //    with no arbitrary count cap and no spot-stealing eviction.
            let mut loose: Vec<_> = scene
                .image_points
                .iter()
                .filter(|p| eligible(p) && scene.folders.folder_of(p.image_id).is_none())
                .collect();
            loose.sort_unstable_by_key(|p| p.image_id);
            next_bodies.reserve(loose.len());
            next_targets.reserve(loose.len());
            for p in loose {
                let half = content_half_extents(p.source_size, unit * p.scale);
                let mut body = Body::new(p.image_id, p.position, half);
                if same_catalog {
                    if let Some(&old_slot) = self.image_slots.get(&p.image_id) {
                        let old = self.bodies[old_slot];
                        body = Body {
                            anchor: p.position,
                            half,
                            ..old
                        };
                    } else if let Some(&prev_pos) = self.contained_positions.get(&p.image_id) {
                        // Released out of a folder: start where the folder actually was.
                        body.position = prev_pos;
                    }
                }
                let slot = next_bodies.len();
                next_bodies.push(body);
                next_targets.push(BodyTarget::Image(p.image_id));
                next_image_slots.insert(p.image_id, slot);
            }
        }

        let prev_images: Vec<usize> = self
            .image_slots
            .keys()
            .copied()
            .chain(self.contained_positions.keys().copied())
            .collect();

        self.bodies = next_bodies;
        self.targets = next_targets;
        self.image_slots = next_image_slots;
        self.folder_slots = next_folder_slots;
        self.last_placed.clear();
        self.contained_member_cache.clear();
        self.contained_folder_cache.clear();
        self.last_scene_counts = (scene.image_points.len(), scene.folders.folders.len());

        if !running {
            self.contained_positions.clear();
            self.contained_folder_positions.clear();
            return prev_images;
        }

        if !self.folder_slots.is_empty() {
            let mut root_slot_for_folder: Vec<Option<(usize, Vec3)>> =
                vec![None; scene.folders.folders.len()];
            for (idx, folder) in scene.folders.folders.iter().enumerate() {
                let root_idx = top_level_folder_index(&scene.folders, idx);
                let root = &scene.folders.folders[root_idx];
                if let Some(&slot) = self.folder_slots.get(&root.key) {
                    root_slot_for_folder[idx] = Some((slot, root.center));
                    if folder.visible {
                        self.contained_folder_cache.push((
                            folder.key.clone(),
                            slot,
                            folder.center - root.center,
                        ));
                    }
                }
            }
            for p in &scene.image_points {
                if let Some(folder) = scene.folders.folder_of(p.image_id) {
                    if let Some(idx) = scene.folders.index_of(&folder.key) {
                        if let Some((slot, root_center)) = root_slot_for_folder[idx] {
                            self.contained_member_cache.push((
                                p.image_id,
                                slot,
                                p.position - root_center,
                            ));
                        }
                    }
                }
            }
        }

        // Refresh contained maps right away so queries this frame see live poses.
        self.sync_contained_maps();

        let mut removed = Vec::new();
        for id in prev_images {
            if !self.image_slots.contains_key(&id) && !self.contained_positions.contains_key(&id) {
                removed.push(id);
            }
        }
        removed
    }

    fn sync_contained_maps(&mut self) {
        self.contained_folder_positions.clear();
        self.contained_positions.clear();
        if self.folder_slots.is_empty() {
            return;
        }
        for (key, slot, offset) in &self.contained_folder_cache {
            if let Some(body) = self.bodies.get(*slot) {
                self.contained_folder_positions
                    .insert(key.clone(), body.position + *offset);
            }
        }
        for &(id, slot, offset) in &self.contained_member_cache {
            if let Some(body) = self.bodies.get(slot) {
                self.contained_positions.insert(id, body.position + offset);
            }
        }
    }

    fn apply_tool(
        &mut self,
        target: ToolTarget,
        tool: SceneryTool,
        scene: &ExplorerScene,
        selected: &SelectionState,
        view: &ToolView,
        mut water: Option<&mut Waves>,
    ) {
        let unit = scene.billboard_world_size;
        let basin_center = scene.bounds.center.xz();
        let emit_ripple = |water: &mut Option<&mut Waves>, world_pos: Vec3, amp: f32| {
            if let Some(waves) = water.as_deref_mut() {
                waves.ripple((world_pos.xz() - basin_center) / unit, amp);
            }
        };

        if tool == SceneryTool::Restore {
            self.burning.clear();
            self.burning_folders.clear();
            return;
        }

        if tool == SceneryTool::Douse {
            let mut extinguished: Vec<Vec3> = Vec::new();
            match target {
                ToolTarget::Image(id) => {
                    if self.burning.remove(&id) {
                        if let Some(pos) = self.image_world_pos(scene, id) {
                            extinguished.push(pos);
                        }
                    }
                }
                ToolTarget::Folder(ref key) => {
                    if self.burning_folders.remove(key) {
                        if let Some(pos) = self.folder_world_pos(scene, key) {
                            extinguished.push(pos);
                        }
                    }
                    if let Some(idx) = scene.folders.index_of(key) {
                        let member_ids: Vec<usize> = self
                            .burning
                            .iter()
                            .copied()
                            .filter(|&id| scene.folders.image_within(id, idx))
                            .collect();
                        for id in member_ids {
                            if self.burning.remove(&id) {
                                if let Some(pos) = self.image_world_pos(scene, id) {
                                    extinguished.push(pos);
                                }
                            }
                        }
                    }
                }
                ToolTarget::Auto => {
                    let selected_burning_images: Vec<usize> = selected
                        .selected()
                        .filter(|id| self.burning.contains(id))
                        .collect();
                    let selected_burning_folders: Vec<FolderKey> = selected
                        .selected_folders()
                        .filter(|key| {
                            self.burning_folders.contains(*key)
                                || scene.folders.index_of(key).is_some_and(|idx| {
                                    self.burning
                                        .iter()
                                        .any(|&id| scene.folders.image_within(id, idx))
                                })
                        })
                        .cloned()
                        .collect();
                    for id in selected_burning_images {
                        if self.burning.remove(&id) {
                            if let Some(pos) = self.image_world_pos(scene, id) {
                                extinguished.push(pos);
                            }
                        }
                    }
                    for key in selected_burning_folders {
                        if self.burning_folders.remove(&key) {
                            if let Some(pos) = self.folder_world_pos(scene, &key) {
                                extinguished.push(pos);
                            }
                        }
                        if let Some(idx) = scene.folders.index_of(&key) {
                            let member_ids: Vec<usize> = self
                                .burning
                                .iter()
                                .copied()
                                .filter(|&id| scene.folders.image_within(id, idx))
                                .collect();
                            for id in member_ids {
                                if self.burning.remove(&id) {
                                    if let Some(pos) = self.image_world_pos(scene, id) {
                                        extinguished.push(pos);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // If the targeted or selected items weren't burning, extinguish
            // EVERY active fire so clicking Douse always has an immediate effect.
            if extinguished.is_empty() && self.has_any_fire() {
                for id in std::mem::take(&mut self.burning) {
                    if let Some(pos) = self.image_world_pos(scene, id) {
                        extinguished.push(pos);
                    }
                }
                for key in std::mem::take(&mut self.burning_folders) {
                    if let Some(pos) = self.folder_world_pos(scene, &key) {
                        extinguished.push(pos);
                    }
                }
            }
            for pos in extinguished.into_iter().take(super::surface::MAX_RIPPLES) {
                emit_ripple(&mut water, pos, 0.14);
            }
            return;
        }

        let mut image_targets: Vec<usize> = Vec::new();
        let mut folder_targets: Vec<FolderKey> = Vec::new();
        match target {
            ToolTarget::Image(id) => {
                if scene
                    .image_points
                    .iter()
                    .any(|p| p.image_id == id && eligible(p))
                {
                    image_targets.push(id);
                }
            }
            ToolTarget::Folder(key) => {
                if scene.folders.get(&key).is_some_and(|f| f.visible) {
                    folder_targets.push(key);
                }
            }
            ToolTarget::Auto => {
                image_targets.extend(
                    scene
                        .image_points
                        .iter()
                        .filter(|p| eligible(p) && selected.is_selected(p.image_id))
                        .map(|p| p.image_id),
                );
                folder_targets.extend(
                    selected
                        .selected_folders()
                        .filter(|key| scene.folders.get(key).is_some_and(|f| f.visible))
                        .cloned(),
                );
            }
        }
        image_targets.sort_unstable();
        image_targets.dedup();
        folder_targets.sort();
        folder_targets.dedup();

        match tool {
            SceneryTool::Ignite => {
                for id in image_targets {
                    if self.burning.len() + self.burning_folders.len() >= MAX_FIRES {
                        break;
                    }
                    self.burning.insert(id);
                }
                for key in folder_targets {
                    if self.burning.len() + self.burning_folders.len() >= MAX_FIRES {
                        break;
                    }
                    self.burning_folders.insert(key);
                }
            }
            SceneryTool::Toss => {
                let mut tossed_slots = BTreeSet::new();
                for id in image_targets {
                    if let Some(&slot) = self.image_slots.get(&id) {
                        tossed_slots.insert(slot);
                    } else if let Some(folder) = scene.folders.folder_of(id) {
                        // Tossing an item contained inside an open folder
                        // tosses the containing folder together with its items.
                        if let Some(idx) = scene.folders.index_of(&folder.key) {
                            let root =
                                &scene.folders.folders[top_level_folder_index(&scene.folders, idx)];
                            if let Some(&slot) = self.folder_slots.get(&root.key) {
                                tossed_slots.insert(slot);
                            }
                        }
                    }
                }
                for key in folder_targets {
                    if let Some(idx) = scene.folders.index_of(&key) {
                        let root =
                            &scene.folders.folders[top_level_folder_index(&scene.folders, idx)];
                        if let Some(&slot) = self.folder_slots.get(&root.key) {
                            tossed_slots.insert(slot);
                        }
                    }
                }
                let forward = view.pose.forward().as_vec3();
                for slot in tossed_slots {
                    self.bodies[slot].toss(unit, forward);
                }
            }
            SceneryTool::Ripple => {
                let mut positions = Vec::new();
                for id in image_targets {
                    if let Some(pos) = self.image_world_pos(scene, id) {
                        positions.push(pos);
                    }
                }
                for key in folder_targets {
                    if let Some(pos) = self.folder_world_pos(scene, &key) {
                        positions.push(pos);
                    }
                }
                for pos in positions.into_iter().take(super::surface::MAX_RIPPLES) {
                    emit_ripple(&mut water, pos, 0.19);
                }
            }
            SceneryTool::Douse | SceneryTool::Restore => unreachable!(),
        }
    }

    fn image_world_pos(&self, scene: &ExplorerScene, id: usize) -> Option<Vec3> {
        self.position(id).or_else(|| {
            scene
                .image_points
                .iter()
                .find(|p| p.image_id == id)
                .map(|p| p.position)
        })
    }

    fn folder_world_pos(&self, scene: &ExplorerScene, key: &FolderKey) -> Option<Vec3> {
        self.folder_position(scene, key)
            .or_else(|| scene.folders.get(key).map(|f| f.center))
    }
}

type ActiveBillboard = (Without<FlyCamera>, Without<RetiringBillboard>);

#[derive(SystemParam)]
pub(super) struct Display<'w, 's> {
    index: Res<'w, ImagePointIndex>,
    loading: ResMut<'w, ImageLoadingState>,
    cloud: ResMut<'w, PointCloud>,
    navigation: ResMut<'w, NavigationTargets>,
    atlas: Option<ResMut<'w, BaseBillboardAtlas>>,
    tiers: Option<ResMut<'w, BillboardTierStore>>,
    aabbs: Query<'w, 's, &'static mut Aabb, With<BaseAtlasChunkEntity>>,
    billboards: Query<'w, 's, (&'static MediaBillboard, &'static mut Transform), ActiveBillboard>,
    camera: Query<'w, 's, (&'static Transform, &'static Projection), With<FlyCamera>>,
    controls: Res<'w, ControlPanelState>,
    facing: Res<'w, BillboardFacingSettings>,
}

impl Display<'_, '_> {
    fn place(&mut self, id: usize, position: Vec3, move_hero: bool, camera: &Transform) {
        if let Some(atlas) = self.atlas.as_deref_mut() {
            atlas.set_position(id, position, Some(&mut self.aabbs));
        }
        if let Some(tiers) = self.tiers.as_deref_mut() {
            tiers.set_position(id, position);
        }
        self.cloud.set_point_position(id, position);
        if move_hero {
            if self.loading.place_of(id) != Some(position) {
                self.loading.update_loaded_position(id, position);
            }
            if let Some(entity) = self.loading.loaded_entity(id) {
                if let Ok((billboard, mut transform)) = self.billboards.get_mut(entity) {
                    if billboard.image_id == id && transform.translation != position {
                        transform.translation = position;
                        face_camera(&mut transform, camera, &self.facing);
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn simulate(
    mut simulation: ResMut<Simulation>,
    mut surface: ResMut<Surface>,
    mut display: Display,
    scene: Res<ExplorerScene>,
    selected: Res<SelectionState>,
    morph: Res<ImageMorph>,
    splats: Res<SplatActive>,
    settings: Res<ScenerySettings>,
    mut status: ResMut<SceneryStatus>,
    mut requests: MessageReader<SceneryRequest>,
    time: Res<Time<Real>>,
    held: Res<super::SceneryTime>,
) {
    surface.waves.hold(held.0);
    let sim = &mut *simulation;
    for request in requests.read() {
        if let SceneryRequest::Tool(tool) = request {
            sim.actions.push((ToolTarget::Auto, *tool));
        }
    }
    let enabled = settings.enabled();
    let morphing = morph.is_displacing();
    let blocked = morphing || splats.0;
    if status.tools_paused != blocked {
        status.tools_paused = blocked;
    }
    if !enabled && !sim.running && !sim.has_any_fire() {
        sim.actions.clear();
        if !status.simulation.is_empty() {
            status.simulation.clear();
        }
        return;
    }
    let Ok((&camera, projection)) = display.camera.single() else {
        return;
    };
    let available = enabled && !blocked;
    let running = available && settings.physics;
    let unit = scene.billboard_world_size;
    let view = ToolView::new(
        camera,
        projection,
        display.controls.slice_depth_cells() * unit,
    );

    // Key catalog identity on `catalog_generation` (NOT `folder_generation`) so
    // opening, closing, renaming, or reorganizing folders never turns back time
    // or extinguishes fires.
    let same_catalog = sim.catalog_generation == Some(scene.catalog_generation);
    let folders_changed = sim.folder_generation != Some(scene.folder_generation);
    if available {
        sim.resolve_targets(&scene, &selected, &view, same_catalog);
    }
    if !same_catalog || !available {
        sim.burning.clear();
        sim.burning_folders.clear();
        sim.catalog_generation = Some(scene.catalog_generation);
    }
    let counts_changed =
        sim.last_scene_counts != (scene.image_points.len(), scene.folders.folders.len());
    let mut rebuilt = false;
    if running != sim.running || (running && (!same_catalog || folders_changed || counts_changed)) {
        rebuilt = true;
        sim.folder_generation = Some(scene.folder_generation);
        let removed = sim.rebuild(&scene, unit, running, same_catalog);
        for old_id in &removed {
            if let Some(p) = display
                .index
                .get(*old_id)
                .and_then(|i| scene.image_points.get(i))
                .filter(|p| p.image_id == *old_id)
            {
                display.place(*old_id, p.position, !morphing, &camera);
            }
        }
        if !running && !removed.is_empty() && !morphing {
            display
                .navigation
                .replace_positions(scene.image_points.iter().map(|p| p.position));
        }
    }
    for (target, tool) in std::mem::take(&mut sim.actions) {
        if available || tool == SceneryTool::Restore {
            sim.apply_tool(
                target,
                tool,
                &scene,
                &selected,
                &view,
                settings.water.then_some(&mut surface.waves),
            );
            if tool == SceneryTool::Restore {
                surface.waves.rings.fill(Vec4::ZERO);
            }
        }
    }
    if enabled {
        let basin = Basin::new(scene.bounds, unit);
        sim.solver.tick(
            time.delta_secs(),
            &mut sim.bodies,
            &mut surface,
            basin,
            &settings,
        );
        sim.sync_contained_maps();

        for (slot, body) in sim.bodies.iter().enumerate() {
            if let BodyTarget::Image(id) = sim.targets[slot] {
                let moved = rebuilt
                    || sim
                        .last_placed
                        .get(&id)
                        .is_none_or(|&prev| prev.distance_squared(body.position) > 1e-10);
                if moved {
                    display.place(id, body.position, true, &camera);
                    sim.last_placed.insert(id, body.position);
                }
            }
        }
        for (&id, &pos) in &sim.contained_positions {
            let moved = rebuilt
                || sim
                    .last_placed
                    .get(&id)
                    .is_none_or(|&prev| prev.distance_squared(pos) > 1e-10);
            if moved {
                display.place(id, pos, true, &camera);
                sim.last_placed.insert(id, pos);
            }
        }
    }
    let description = if !enabled {
        String::new()
    } else if morphing {
        "Physics paused during Image Morph".into()
    } else if splats.0 {
        "Switch to billboards for physics".into()
    } else {
        let mut line = if !running {
            "Layout fixed".into()
        } else {
            format!("{} simulated", sim.bodies.len())
        };
        if running && settings.water {
            line.push_str(&format!(
                " · {} afloat",
                sim.bodies.iter().filter(|b| b.wet).count()
            ));
        }
        let fires = sim.burning.len() + sim.burning_folders.len();
        if fires > 0 {
            line.push_str(&format!(" · {fires} burning"));
        }
        line
    };
    if status.simulation != description {
        status.simulation = description;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::folders::{FolderLayoutInput, ManualArrangement};
    use crate::image_morph::tests::scattered;
    use spatial_api::{PointGroup, ProjectionPage, ProjectionPoint};
    use SceneryTool::*;

    fn floating_scene(anchor: Vec3) -> App {
        let mut scene = crate::tests::test_scene();
        scene.image_points = scattered(1);
        scene.image_points[0].position = anchor;
        let mut settings = ScenerySettings::default();
        settings.apply_preset(spatial_viewer_ui::scenery::Preset::Lagoon);
        settings.terrain = false;
        let mut clock = Time::<Real>::default();
        clock.advance_by(std::time::Duration::from_millis(50));
        let mut app = App::new();
        app.insert_resource(ImagePointIndex::new(&scene.image_points))
            .insert_resource(ImageLoadingState::new(
                scene.image_points.clone(),
                1 << 30,
                1,
                0,
            ))
            .insert_resource(NavigationTargets::from_positions([anchor]))
            .init_resource::<PointCloud>()
            .insert_resource(ControlPanelState::new(Default::default()))
            .insert_resource(scene)
            .insert_resource(settings)
            .insert_resource(clock)
            .insert_resource(SplatActive(false))
            .init_resource::<BillboardFacingSettings>()
            .init_resource::<SelectionState>()
            .init_resource::<Simulation>()
            .init_resource::<super::super::SceneryTime>()
            .init_resource::<Surface>()
            .init_resource::<SceneryStatus>()
            .init_resource::<ImageMorph>()
            .add_message::<SceneryRequest>()
            .add_systems(Update, (super::super::prepare_surface, simulate).chain());
        app.world_mut().spawn((
            FlyCamera {
                yaw: 0.,
                pitch: 0.,
                sensitivity: 0.002,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            },
            Transform::from_xyz(0., 0., 24.),
            Projection::Perspective(default()),
        ));
        app
    }

    fn grouped_projection(count: usize, y_slot: u32) -> ProjectionPage {
        let offsets = [
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [-0.5, 0.5, 0.0],
            [0.5, 0.5, 0.0],
        ];
        let points: Vec<ProjectionPoint> = (1..=count)
            .map(|id| ProjectionPoint {
                image_id: id,
                point_key: None,
                path: format!("img_{id}.png"),
                position: [0.0; 3],
                metric_position: None,
                group: Some(PointGroup {
                    key: "album".to_owned(),
                    index: [0, y_slot, 0],
                    offset: offsets[(id - 1) % offsets.len()],
                }),
                width: Some(100),
                height: Some(100),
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
        ProjectionPage {
            points,
            total: count,
            offset: 0,
            limit: count,
            axis_labels: [None, None, None],
            axis_pole_labels: None,
            score_label: None,
            cap_table: Default::default(),
        }
    }

    fn apply_folder_layout(
        app: &mut App,
        projection: &ProjectionPage,
        open_album: bool,
        bump_catalog: bool,
    ) {
        let mut open = std::collections::HashSet::new();
        if open_album {
            open.insert(FolderKey::group("album"));
        }
        let unit = app.world().resource::<ExplorerScene>().billboard_world_size;
        let input = FolderLayoutInput {
            cube_size: unit,
            open: std::sync::Arc::new(open),
            origin: Vec3::ZERO,
            anchor: None,
            revision: u64::from(open_album),
            arrangement: ManualArrangement::default().snapshot(),
        };
        let laid_out = crate::folders::lay_out_points(projection, &input);
        let bounds = spatial_geometry::bounds_of(laid_out.points.iter().map(|p| p.position));
        app.insert_resource(ImagePointIndex::new(&laid_out.points));
        app.insert_resource(ImageLoadingState::new(
            laid_out.points.clone(),
            1 << 30,
            1,
            0,
        ));
        let mut scene = app.world_mut().resource_mut::<ExplorerScene>();
        scene.projection = projection.clone().into();
        scene.folders = laid_out.folders;
        scene.image_points = laid_out.points;
        scene.bounds = bounds;
        scene.folder_generation += 1;
        if bump_catalog {
            scene.catalog_generation += 1;
        }
    }

    #[test]
    fn loading_and_navigation_follow_physics_and_restore_without_moving_the_catalog() {
        let anchor = Vec3::Y * 9.;
        let mut app = floating_scene(anchor);
        for _ in 0..100 {
            app.update();
        }
        let world = app.world();
        let sim = world.resource::<Simulation>();
        let shown = sim.position(1).unwrap();
        assert!(sim.bodies[0].wet && shown.y < anchor.y);
        assert_eq!(
            world.resource::<ImageLoadingState>().place_of(1),
            Some(shown)
        );
        assert_eq!(
            world.resource::<ExplorerScene>().image_points[0].position,
            anchor
        );
        let mut navigation = NavigationTargets::from_positions([anchor]);
        sim.aim(world.resource::<ExplorerScene>(), &mut navigation);
        assert_eq!(navigation.nearest_to(Vec3::ZERO), Some(shown));
        app.insert_resource(navigation);
        for tool in [Ignite, Toss] {
            app.world_mut().write_message(SceneryRequest::Tool(tool));
        }
        app.update();
        let sim = app.world().resource::<Simulation>();
        assert!(sim.position(1).unwrap().y > shown.y);
        assert!(sim.burning.contains(&1));
        app.world_mut().resource_mut::<ScenerySettings>().background =
            spatial_viewer_ui::scenery::Background::Off;
        app.update();
        let world = app.world();
        let sim = world.resource::<Simulation>();
        assert!(sim.burning.is_empty() && !sim.is_displacing());
        assert_eq!(
            world.resource::<ImageLoadingState>().place_of(1),
            Some(anchor)
        );
        assert_eq!(
            world.resource::<NavigationTargets>().nearest_to(shown),
            Some(anchor)
        );
        assert_eq!(
            world.resource::<ExplorerScene>().image_points[0].position,
            anchor
        );
    }

    #[test]
    fn held_scenery_time_stills_the_swell_the_pictures_float_on() {
        let mut app = floating_scene(Vec3::ZERO);
        app.update();
        assert!(app.world().resource::<Surface>().waves.time > 0.0);
        app.insert_resource(super::super::SceneryTime(Some(12.0)));
        for _ in 0..5 {
            app.update();
            assert_eq!(app.world().resource::<Surface>().waves.time, 12.0);
        }
    }

    #[test]
    fn new_catalog_resets_fire_and_momentum_but_folder_relayout_preserves_time() {
        let mut app = floating_scene(Vec3::Y * 6.);
        app.world_mut().write_message(SceneryRequest::Tool(Ignite));
        app.world_mut().write_message(SceneryRequest::Tool(Toss));
        app.update();
        let pos_before_relayout = app.world().resource::<Simulation>().position(1).unwrap();
        assert!(app.world().resource::<Simulation>().burning.contains(&1));

        // Folder open/close bumps `folder_generation` only -> preserves fires,
        // momentum, and displaced positions (does NOT turn back time!).
        app.world_mut()
            .resource_mut::<ExplorerScene>()
            .folder_generation += 1;
        app.update();
        let sim = app.world().resource::<Simulation>();
        assert!(
            sim.burning.contains(&1),
            "folder relayout must not extinguish fires"
        );
        assert!(
            sim.position(1).unwrap().y > pos_before_relayout.y - 1.0,
            "folder relayout must not rewind position back to starting anchor"
        );

        // Loading a brand new catalog bumps `catalog_generation` -> cleanly resets.
        app.world_mut()
            .resource_mut::<ExplorerScene>()
            .catalog_generation += 1;
        app.update();
        let sim = app.world().resource::<Simulation>();
        assert!(sim.burning.is_empty());
        assert_eq!(sim.position(1).unwrap().z, 0.);
        assert!(sim.bodies[0].velocity.y < 0.);

        app.world_mut().resource_mut::<SplatActive>().0 = true;
        app.update();
        assert!(!app.world().resource::<Simulation>().is_displacing());
        assert_eq!(
            app.world().resource::<ImageLoadingState>().place_of(1),
            Some(Vec3::Y * 6.)
        );
    }

    #[test]
    fn folders_are_physics_bodies_and_open_folder_keeps_its_items_contained() {
        let mut app = floating_scene(Vec3::ZERO);
        let projection = grouped_projection(4, 3);
        apply_folder_layout(&mut app, &projection, false, true);
        let key = FolderKey::group("album");
        let start_center = app
            .world()
            .resource::<ExplorerScene>()
            .folders
            .get(&key)
            .unwrap()
            .center;

        // Closed folder falls under gravity and floats on water with its preview inside.
        for _ in 0..80 {
            app.update();
        }
        let closed_pos = {
            let world = app.world();
            let scene = world.resource::<ExplorerScene>();
            let sim = world.resource::<Simulation>();
            let pos = sim.folder_position(scene, &key).expect("folder simulated");
            assert!(
                pos.y < start_center.y - 0.5,
                "closed folder must fall under gravity (start={}, now={})",
                start_center.y,
                pos.y
            );
            let preview_pos = sim.position(1).expect("preview follows closed folder");
            let delta = pos - start_center;
            let layout_preview = scene
                .image_points
                .iter()
                .find(|p| p.image_id == 1)
                .unwrap()
                .position;
            assert!(preview_pos.distance(layout_preview + delta) < 1e-4);
            pos
        };

        // Open the folder: it must keep its physics pose (no time rewind) AND
        // keep all 4 items contained inside the floating open folder!
        apply_folder_layout(&mut app, &projection, true, false);
        app.update();
        let open_pos_after_open = {
            let world = app.world();
            let scene = world.resource::<ExplorerScene>();
            let sim = world.resource::<Simulation>();
            let pos = sim
                .folder_position(scene, &key)
                .expect("open folder simulated");
            // Did not snap back up to start_center!
            assert!(
                (pos.y - closed_pos.y).abs() < 3.5,
                "opening folder must continue from its floating height"
            );
            pos
        };
        let _ = open_pos_after_open;

        // Run 60 more frames: every member must remain rigidly contained inside
        // the open folder box rather than falling out through the bottom.
        for _ in 0..60 {
            app.update();
        }
        let world = app.world();
        let scene = world.resource::<ExplorerScene>();
        let sim = world.resource::<Simulation>();
        let folder = scene.folders.get(&key).unwrap();
        let live_folder_pos = sim.folder_position(scene, &key).unwrap();
        let expected_delta = live_folder_pos - folder.center;
        for id in 1..=4 {
            let live_item = sim.position(id).expect("open folder item tracked");
            let layout_item = scene
                .image_points
                .iter()
                .find(|p| p.image_id == id)
                .unwrap()
                .position;
            assert!(
                live_item.distance(layout_item + expected_delta) < 1e-4,
                "item {id} must stay contained inside the open folder"
            );
            let local = (live_item - live_folder_pos).abs();
            assert!(
                local.x <= folder.size.x * 0.5 + 1e-3
                    && local.y <= folder.size.y * 0.5 + 1e-3
                    && local.z <= folder.size.z * 0.5 + 1e-3,
                "item {id} escaped open folder bounds: local={local:?}, half={:?}",
                folder.size * 0.5
            );
        }
    }

    #[test]
    fn large_catalog_simulates_every_element_without_spot_stealing_eviction() {
        let mut app = floating_scene(Vec3::ZERO);
        let count = 2_400usize;
        let mut items = scattered(count);
        for (i, point) in items.iter_mut().enumerate() {
            point.position = Vec3::new((i % 40) as f32 * 5., 8.0, (i / 40) as f32 * 5.);
        }
        app.insert_resource(ImagePointIndex::new(&items));
        app.insert_resource(ImageLoadingState::new(items.clone(), 1 << 30, 1, 0));
        {
            let mut scene = app.world_mut().resource_mut::<ExplorerScene>();
            scene.image_points = items;
            scene.catalog_generation += 1;
        }
        for _ in 0..20 {
            app.update();
        }
        assert_eq!(app.world().resource::<Simulation>().bodies.len(), count);
        let first_fallen_y = app.world().resource::<Simulation>().position(1).unwrap().y;
        assert!(first_fallen_y < 8.0);

        // Moving the camera far away and tossing the last item must NEVER evict
        // item 1 or snap it back to its starting height.
        app.world_mut()
            .query_filtered::<&mut Transform, With<FlyCamera>>()
            .single_mut(app.world_mut())
            .unwrap()
            .translation = Vec3::new(500., 0., 500.);
        app.world_mut()
            .resource_mut::<SelectionState>()
            .select_only_images([count]);
        app.world_mut().write_message(SceneryRequest::Tool(Toss));
        app.update();

        let sim = app.world().resource::<Simulation>();
        assert_eq!(sim.bodies.len(), count);
        let after_y = sim.position(1).unwrap().y;
        assert!(
            after_y <= first_fallen_y,
            "item 1 must not snap back to anchor when item {count} animates (was {first_fallen_y}, now {after_y})"
        );
    }

    #[test]
    fn douse_extinguishes_all_fires_even_when_a_non_burning_billboard_is_selected() {
        let mut scene = crate::tests::test_scene();
        scene.image_points = scattered(4);
        let mut sim = Simulation::default();
        let view = ToolView::new(Transform::IDENTITY, &Projection::Perspective(default()), 0.);
        // Ignite billboard 1 and 2, then select non-burning billboard 3 and click Douse.
        sim.apply_tool(
            ToolTarget::Image(1),
            Ignite,
            &scene,
            &SelectionState::default(),
            &view,
            None,
        );
        sim.apply_tool(
            ToolTarget::Image(2),
            Ignite,
            &scene,
            &SelectionState::default(),
            &view,
            None,
        );
        assert_eq!(sim.burning, BTreeSet::from([1, 2]));

        let mut selected = SelectionState::default();
        selected.select_only_images([3]);
        sim.apply_tool(ToolTarget::Auto, Douse, &scene, &selected, &view, None);
        assert!(
            sim.burning.is_empty(),
            "Douse with only non-burning selection must extinguish all fires"
        );
    }

    #[test]
    fn automatic_tools_prefer_the_nearest_picture_in_view() {
        let mut scene = crate::tests::test_scene();
        scene.image_points = scattered(3);
        scene.image_points[0].position = Vec3::new(0., 0., -12.);
        scene.image_points[1].position = Vec3::new(0., 0., 3.);
        scene.image_points[2].position = Vec3::new(-7., 0., -2.);
        let mut sim = Simulation::default();
        let selected = SelectionState::default();
        let view = ToolView::new(Transform::IDENTITY, &Projection::Perspective(default()), 0.);
        sim.actions.push((ToolTarget::Auto, Ignite));
        sim.resolve_targets(&scene, &selected, &view, true);
        let (target, tool) = sim.actions.pop().unwrap();
        sim.apply_tool(target, tool, &scene, &selected, &view, None);
        assert_eq!(sim.burning, BTreeSet::from([1]));
    }

    #[test]
    fn selecting_and_right_clicking_override_automatic_targets_and_dousing_is_reversible() {
        let mut scene = crate::tests::test_scene();
        scene.image_points = scattered(5);
        scene.image_points[4].scale = 0.2;
        let mut sim = Simulation::default();
        let mut selected = SelectionState::default();
        selected.select_only_images([1, 3, 5]);
        let view = ToolView::new(Transform::IDENTITY, &Projection::Perspective(default()), 0.);
        sim.apply_tool(ToolTarget::Auto, Ignite, &scene, &selected, &view, None);
        sim.apply_tool(ToolTarget::Image(2), Ignite, &scene, &selected, &view, None);
        assert_eq!(sim.burning, BTreeSet::from([1, 2, 3]));
        sim.apply_tool(ToolTarget::Auto, Douse, &scene, &selected, &view, None);
        assert_eq!(sim.burning, BTreeSet::from([2]));
        sim.apply_tool(
            ToolTarget::Auto,
            Douse,
            &scene,
            &SelectionState::default(),
            &view,
            None,
        );
        assert!(sim.burning.is_empty());
    }
}
