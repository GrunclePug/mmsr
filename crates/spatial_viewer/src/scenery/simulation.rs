//! Temporary picture poses. Only the display stores follow the simulation.
//! The catalog, placement history and saved folder layout keep their anchors.

use std::collections::BTreeSet;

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
    base_tile_loader::BaseTileLoader,
    folders::{face_camera, RetiringBillboard},
    image_loading::{content_half_extents, BillboardPoint, ImageLoadingState, MediaBillboard},
    image_morph::ImageMorph,
    manual_spacing::{ImagePointIndex, SelectionState},
    point_cloud::PointCloud,
    splat::SplatActive,
    ExplorerScene, FlyCamera,
};

/// Limit the changing part of a large, streamed catalog. The rest remains
/// visible in its normal layout. Recenter only after moving a few widths.
const MAX_BODIES: usize = 2048;
const MAX_FIRES: usize = 32;

#[derive(Resource, Default)]
pub(crate) struct Simulation {
    bodies: Vec<Body>,
    slots: HashMap<usize, usize>,
    solver: Solver,
    generation: Option<u64>,
    running: bool,
    capped_at: Option<Vec3>,
    prioritized: Vec<usize>,
    pub(super) burning: BTreeSet<usize>,
    actions: Vec<(Option<usize>, SceneryTool)>,
}

fn eligible(point: &BillboardPoint) -> bool {
    point.scale >= 1.0 && point.is_decodable()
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
        self.actions.push((Some(id), tool));
    }

    pub(crate) fn is_displacing(&self) -> bool {
        !self.bodies.is_empty()
    }

    pub(crate) fn position(&self, id: usize) -> Option<Vec3> {
        self.slots.get(&id).map(|&slot| self.bodies[slot].position)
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

    /// Decide on a picture before budgeting bodies. The nearest picture
    /// *in view* may be farther away than thousands behind the camera.
    fn resolve_targets(
        &mut self,
        points: &[BillboardPoint],
        selected: &SelectionState,
        view: &ToolView,
        same_catalog: bool,
    ) {
        let automatic = |(id, tool): &(Option<usize>, SceneryTool)| {
            id.is_none()
                && matches!(
                    tool,
                    SceneryTool::Ignite | SceneryTool::Toss | SceneryTool::Ripple
                )
        };
        if !self.actions.iter().any(automatic) || selected.selected().next().is_some() {
            return;
        }
        let shown = |p: &BillboardPoint| {
            if same_catalog {
                self.position(p.image_id).unwrap_or(p.position)
            } else {
                p.position
            }
        };
        let nearest = points
            .iter()
            .filter(|p| eligible(p))
            .min_by(|a, b| {
                let (pa, pb) = (shown(a), shown(b));
                view.in_view(pb)
                    .cmp(&view.in_view(pa))
                    .then_with(|| {
                        pa.distance_squared(view.pose.translation)
                            .total_cmp(&pb.distance_squared(view.pose.translation))
                    })
                    .then_with(|| a.image_id.cmp(&b.image_id))
            })
            .map(|p| p.image_id);
        for action in &mut self.actions {
            if automatic(action) {
                action.0 = nearest;
            }
        }
    }

    fn rebuild(
        &mut self,
        points: &[BillboardPoint],
        unit: f32,
        camera: Vec3,
        selected: &SelectionState,
        running: bool,
        same_catalog: bool,
    ) -> Vec<Body> {
        let mut next = Vec::new();
        self.running = running;
        self.capped_at = None;
        self.prioritized.clear();
        if running {
            let mut items: Vec<_> = points.iter().filter(|p| eligible(p)).collect();
            if items.len() > MAX_BODIES {
                self.capped_at = Some(camera);
                self.prioritized.extend(selected.selected());
                let priority = |p: &BillboardPoint| {
                    (
                        self.actions.iter().any(|(id, _)| *id == Some(p.image_id)),
                        selected.is_selected(p.image_id),
                    )
                };
                items.select_nth_unstable_by(MAX_BODIES, |a, b| {
                    priority(b)
                        .cmp(&priority(a))
                        .then_with(|| {
                            a.position
                                .distance_squared(camera)
                                .total_cmp(&b.position.distance_squared(camera))
                        })
                        .then_with(|| a.image_id.cmp(&b.image_id))
                });
                items.truncate(MAX_BODIES);
            }
            items.sort_unstable_by_key(|point| point.image_id);
            next.reserve(items.len());
            for p in items {
                let half = content_half_extents(p.source_size, unit * p.scale);
                let mut body = Body::new(p.image_id, p.position, half);
                if let Some(&i) = self.slots.get(&p.image_id) {
                    let old = self.bodies[i];
                    if same_catalog && old.anchor == p.position {
                        body = Body { half, ..old };
                    }
                }
                next.push(body);
            }
        }
        self.slots.clear();
        self.slots
            .extend(next.iter().enumerate().map(|(i, b)| (b.id, i)));
        let mut removed = std::mem::replace(&mut self.bodies, next);
        removed.retain(|old| !self.slots.contains_key(&old.id));
        removed
    }

    fn apply_tool(
        &mut self,
        target: Option<usize>,
        tool: SceneryTool,
        scene: &ExplorerScene,
        selected: &SelectionState,
        view: &ToolView,
        water: Option<&mut Waves>,
    ) {
        if tool == SceneryTool::Restore
            || (tool == SceneryTool::Douse
                && target.is_none()
                && selected.selected().next().is_none())
        {
            self.burning.clear();
            return;
        }
        let mut targets: Vec<_> = scene
            .image_points
            .iter()
            .filter(|p| {
                eligible(p)
                    && target
                        .map_or_else(|| selected.is_selected(p.image_id), |id| p.image_id == id)
            })
            .collect();
        let shown = |p: &BillboardPoint| self.position(p.image_id).unwrap_or(p.position);
        targets.sort_unstable_by_key(|p| p.image_id);
        let unit = scene.billboard_world_size;
        match tool {
            SceneryTool::Ignite => {
                for p in targets {
                    if self.burning.len() == MAX_FIRES {
                        break;
                    }
                    self.burning.insert(p.image_id);
                }
            }
            SceneryTool::Douse => {
                for p in targets {
                    self.burning.remove(&p.image_id);
                }
            }
            SceneryTool::Toss => {
                for p in targets {
                    if let Some(&i) = self.slots.get(&p.image_id) {
                        self.bodies[i].toss(unit, view.pose.forward().as_vec3());
                    }
                }
            }
            SceneryTool::Ripple => {
                if let Some(waves) = water {
                    let center = scene.bounds.center.xz();
                    for p in targets.into_iter().take(super::surface::MAX_RIPPLES) {
                        waves.ripple((shown(p).xz() - center) / unit, 0.19);
                    }
                }
            }
            SceneryTool::Restore => unreachable!(),
        }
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
    loader: Option<ResMut<'w, BaseTileLoader>>,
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
        if let Some(loader) = self.loader.as_deref_mut() {
            loader.update_pending_position(id, position);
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
) {
    let sim = &mut *simulation;
    for request in requests.read() {
        if let SceneryRequest::Tool(tool) = request {
            sim.actions.push((None, *tool));
        }
    }
    let enabled = settings.enabled();
    let morphing = morph.is_displacing();
    let blocked = morphing || splats.0;
    if status.tools_paused != blocked {
        status.tools_paused = blocked;
    }
    if !enabled && !sim.running && sim.burning.is_empty() {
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
    let same_catalog = sim.generation == Some(scene.folder_generation);
    if available {
        sim.resolve_targets(&scene.image_points, &selected, &view, same_catalog);
    }
    if !same_catalog || !available {
        sim.burning.clear();
        sim.generation = Some(scene.folder_generation);
    }
    let recenter = sim.capped_at.is_some_and(|pos| {
        pos.distance_squared(camera.translation) > (unit * 2.).powi(2)
            // Press state and folder selection share this resource with
            // the picture IDs. Only a change to the IDs affects priority.
            || (selected.is_changed()
                && (selected.selected().len() != sim.prioritized.len()
                    || sim.prioritized.iter().any(|&id| !selected.is_selected(id))))
            // Only Toss needs to admit a new body. A visual effect or
            // Douse must never evict a picture that is still in flight.
            || sim.actions.iter().any(|(id, tool)| {
                *tool == SceneryTool::Toss && id.is_some_and(|id| !sim.slots.contains_key(&id))
            })
    });
    if running != sim.running || (running && (!same_catalog || recenter || scene.is_changed())) {
        let removed = sim.rebuild(
            &scene.image_points,
            unit,
            camera.translation,
            &selected,
            running,
            same_catalog,
        );
        for old in &removed {
            if let Some(p) = display
                .index
                .get(old.id)
                .and_then(|i| scene.image_points.get(i))
                .filter(|p| p.image_id == old.id)
            {
                display.place(old.id, p.position, !morphing, &camera);
            }
        }
        if !removed.is_empty() && !morphing {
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
        for body in &sim.bodies {
            display.place(body.id, body.position, true, &camera);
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
        } else if sim.capped_at.is_some() {
            format!("{} nearby bodies", sim.bodies.len())
        } else {
            format!("{} simulated", sim.bodies.len())
        };
        if running && settings.water {
            line.push_str(&format!(
                " · {} afloat",
                sim.bodies.iter().filter(|b| b.wet).count()
            ));
        }
        if !sim.burning.is_empty() {
            line.push_str(&format!(" · {} burning", sim.burning.len()));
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
    use crate::image_morph::tests::scattered;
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
    fn reusing_a_picture_id_in_a_new_folder_does_not_inherit_fire_or_momentum() {
        let mut app = floating_scene(Vec3::Y * 6.);
        app.world_mut().write_message(SceneryRequest::Tool(Ignite));
        app.world_mut().write_message(SceneryRequest::Tool(Toss));
        app.update();
        assert!(app.world().resource::<Simulation>().burning.contains(&1));
        app.world_mut()
            .resource_mut::<ExplorerScene>()
            .folder_generation += 1;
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
    fn automatic_tools_prefer_the_nearest_picture_in_view() {
        let mut scene = crate::tests::test_scene();
        scene.image_points = scattered(3);
        scene.image_points[0].position = Vec3::new(0., 0., -12.);
        scene.image_points[1].position = Vec3::new(0., 0., 3.);
        scene.image_points[2].position = Vec3::new(-7., 0., -2.);
        let mut sim = Simulation::default();
        let selected = SelectionState::default();
        let view = ToolView::new(Transform::IDENTITY, &Projection::Perspective(default()), 0.);
        sim.actions.push((None, Ignite));
        sim.resolve_targets(&scene.image_points, &selected, &view, true);
        let (id, tool) = sim.actions.pop().unwrap();
        sim.apply_tool(id, tool, &scene, &selected, &view, None);
        assert_eq!(sim.burning, BTreeSet::from([1]));
    }

    fn capped_scene() -> App {
        let mut app = floating_scene(Vec3::ZERO);
        let mut items = scattered(MAX_BODIES + 1);
        for (i, point) in items.iter_mut().enumerate() {
            point.position = Vec3::new((i % 64) as f32 * 5., 0., 32. + (i / 64) as f32 * 5.);
        }
        items[MAX_BODIES].position = Vec3::NEG_Z * 500.;
        app.insert_resource(ImagePointIndex::new(&items));
        app.insert_resource(ImageLoadingState::new(items.clone(), 1 << 30, 1, 0));
        app.world_mut().resource_mut::<ExplorerScene>().image_points = items;
        app.update();
        app
    }

    #[test]
    fn capped_scene_keeps_its_center_until_selected_images_or_distance_change() {
        let mut app = capped_scene();
        let center = app.world().resource::<Simulation>().capped_at.unwrap();
        let mut cameras = app
            .world_mut()
            .query_filtered::<&mut Transform, With<FlyCamera>>();
        cameras.single_mut(app.world_mut()).unwrap().translation.x += 0.25;
        // A click on a folder or the start of a press also marks SelectionState changed.
        app.world_mut()
            .resource_mut::<SelectionState>()
            .set_changed();
        app.update();
        assert_eq!(app.world().resource::<Simulation>().capped_at, Some(center));
        let id = MAX_BODIES + 1;
        app.world_mut()
            .resource_mut::<SelectionState>()
            .select_only_images([id]);
        app.update();
        assert!(app.world().resource::<Simulation>().position(id).is_some());
        let moved = center + Vec3::X * 100.;
        cameras.single_mut(app.world_mut()).unwrap().translation = moved;
        app.update();
        assert_eq!(app.world().resource::<Simulation>().capped_at, Some(moved));
    }

    #[test]
    fn toss_and_ignite_reach_the_only_visible_item_beyond_the_body_limit() {
        let mut app = capped_scene();
        let id = MAX_BODIES + 1;
        assert!(app.world().resource::<Simulation>().position(id).is_none());
        for tool in [Ignite, Toss] {
            app.world_mut().write_message(SceneryRequest::Tool(tool));
            app.update();
        }
        let sim = app.world().resource::<Simulation>();
        assert_eq!(sim.burning, BTreeSet::from([id]));
        let height = sim.position(id).unwrap().y;
        assert!(height > 0.);
        assert_eq!(sim.bodies.len(), MAX_BODIES);
        app.world_mut().write_message(SceneryRequest::Tool(Douse));
        app.update();
        let sim = app.world().resource::<Simulation>();
        assert!(sim.burning.is_empty());
        assert!(sim.position(id).unwrap().y > height);
    }

    #[test]
    fn selecting_and_right_clicking_override_automatic_targets_and_dousing_is_reversible() {
        let mut scene = crate::tests::test_scene();
        scene.image_points = scattered(5);
        scene.image_points[4].scale = 0.2;
        let mut sim = Simulation::default();
        let mut selected = SelectionState::default();
        selected.select_only_images([1, 3, 5]);
        let mut use_tool = |id, tool| {
            sim.apply_tool(
                id,
                tool,
                &scene,
                &selected,
                &ToolView::new(Transform::IDENTITY, &Projection::Perspective(default()), 0.),
                None,
            )
        };
        use_tool(None, Ignite);
        use_tool(Some(2), Ignite);
        assert_eq!(sim.burning, BTreeSet::from([1, 2, 3]));
        sim.apply_tool(
            None,
            Douse,
            &scene,
            &selected,
            &ToolView::new(Transform::IDENTITY, &Projection::Perspective(default()), 0.),
            None,
        );
        assert_eq!(sim.burning, BTreeSet::from([2]));
        sim.apply_tool(
            None,
            Douse,
            &scene,
            &SelectionState::default(),
            &ToolView::new(Transform::IDENTITY, &Projection::Perspective(default()), 0.),
            None,
        );
        assert!(sim.burning.is_empty());
    }

    #[test]
    fn large_scenes_have_a_bounded_set_with_stable_poses_and_restorable_anchors() {
        let points = scattered(MAX_BODIES + 32);
        let mut sim = Simulation::default();
        let mut selection = SelectionState::default();
        selection.select_only_images([1]);
        sim.rebuild(&points, 4., Vec3::ZERO, &selection, true, false);
        assert_eq!(sim.bodies.len(), MAX_BODIES);
        sim.bodies[sim.slots[&1]].position = Vec3::Y;
        sim.rebuild(&points, 4., Vec3::X * 100., &selection, true, true);
        assert_eq!(sim.position(1), Some(Vec3::Y));
        sim.rebuild(&points, 4., Vec3::X * 100., &selection, true, false);
        assert_eq!(sim.position(1), Some(points[0].position));
        let removed = sim.rebuild(&points, 4., Vec3::ZERO, &selection, false, true);
        assert_eq!(removed.len(), MAX_BODIES);
        assert!(!sim.is_displacing() && sim.position(1).is_none());
    }
}
