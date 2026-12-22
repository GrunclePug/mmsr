use bevy::{math::primitives::Rectangle, prelude::*};
use spatial_api::ProjectionPage;
use spatial_viewer_ui::{
    Action, BillboardControls, ControlInput, PauseMenuState, ScoreHudState, ScoreNavigationRequest,
};

use crate::base_atlas::BaseBillboardAtlas;
use crate::fit_view::CameraFlight;
use crate::folders::FolderViewState;
use crate::image_loading::{BillboardPoint, BillboardWorldSize, ImageLoadingState, MediaBillboard};
use crate::image_morph::ImageMorph;
use crate::manual_spacing::{
    SelectionState, HIGHLIGHT_BEHIND_OFFSET_FACTOR, HIGHLIGHT_RIM_FRACTION,
};
use crate::point_cloud::{point_color, PointCloud};
use crate::search::focus_match;
use crate::{ExplorerScene, FlyCamera};

#[allow(clippy::disallowed_methods)]
const LOW_SCORE: Color = Color::srgb(0.07, 0.66, 0.88);
#[allow(clippy::disallowed_methods)]
const HIGH_SCORE: Color = Color::srgb(1.0, 0.63, 0.09);
#[allow(clippy::disallowed_methods)]
const MUTED: Color = Color::srgb(0.23, 0.25, 0.28);
#[allow(clippy::disallowed_methods)]
const QUERY_MARKER: Color = Color::srgb(0.76, 1.0, 1.0);
const RIM_MATERIAL_COUNT: usize = 16;

pub(crate) fn normalized_score(score: Option<f32>) -> Option<f32> {
    score.filter(|value| value.is_finite()).map(
        |value| {
            if value <= 0.0 {
                0.0
            } else {
                value.min(1.0)
            }
        },
    )
}

fn score_ramp(score: f32) -> LinearRgba {
    LOW_SCORE.to_linear().mix(&HIGH_SCORE.to_linear(), score)
}

#[allow(clippy::disallowed_methods)]
pub(crate) fn scored_point_color(point: &BillboardPoint, strength: f32) -> [f32; 4] {
    use spatial_api::PointStatus;
    let placeholder = match point.status {
        PointStatus::Unexplored => Color::srgb(0.38, 0.47, 0.65),
        PointStatus::Queued => Color::srgb(0.52, 0.82, 0.87),
        PointStatus::Generating => Color::srgb(0.96, 0.67, 0.30),
        PointStatus::Failed => Color::srgb(0.93, 0.40, 0.38),
        PointStatus::Unknown => Color::srgb(0.65, 0.57, 0.73),
        PointStatus::Ready if point.is_query => QUERY_MARKER,
        PointStatus::Ready => return ready_point_color(point, strength),
    };
    placeholder.to_linear().to_f32_array()
}

fn ready_point_color(point: &BillboardPoint, strength: f32) -> [f32; 4] {
    let base = point_color(point.image_id);
    if strength == 0.0 {
        return base;
    }
    let target = point.score.map_or_else(|| MUTED.to_linear(), score_ramp);
    LinearRgba::from_f32_array(base)
        .mix(&target, strength)
        .to_f32_array()
}

#[derive(Resource, Default)]
pub(crate) struct ScoreMatches {
    generation: Option<u64>,
    ids: Vec<usize>,
    current: Option<usize>,
    pending: Option<usize>,
}

fn ranked_matches(projection: &ProjectionPage) -> (bool, Vec<usize>) {
    let mut has_scores = false;
    let mut ranked = Vec::new();
    for point in &projection.points {
        if let Some(score) = normalized_score(point.score) {
            has_scores = true;
            if point.media_type != "query" {
                ranked.push((score, point.image_id));
            }
        }
    }
    ranked.sort_unstable_by(|(left_score, left_id), (right_score, right_id)| {
        right_score
            .total_cmp(left_score)
            .then_with(|| left_id.cmp(right_id))
    });
    (has_scores, ranked.into_iter().map(|(_, id)| id).collect())
}

impl ScoreMatches {
    fn refresh(&mut self, projection: &ProjectionPage, generation: u64, hud: &mut ScoreHudState) {
        let (has_scores, ids) = ranked_matches(projection);
        let current_id = self.current.map(|index| self.ids[index]);
        self.current = current_id.and_then(|id| ids.iter().position(|&candidate| candidate == id));
        self.pending = self.pending.filter(|id| ids.contains(id));
        self.ids = ids;
        self.generation = Some(generation);
        hud.label.clone_from(&projection.score_label);
        hud.match_count = self.ids.len();
        hud.current_index = self.current;
        hud.has_scores = has_scores;
    }

    fn step(&mut self, request: ScoreNavigationRequest) {
        let count = self.ids.len();
        if count == 0 {
            return;
        }
        let index = match (request, self.current) {
            (ScoreNavigationRequest::Next, None) => 0,
            (ScoreNavigationRequest::Next, Some(index)) => (index + 1) % count,
            (ScoreNavigationRequest::Prev, None | Some(0)) => count - 1,
            (ScoreNavigationRequest::Prev, Some(index)) => index - 1,
        };
        self.current = Some(index);
        self.pending = Some(self.ids[index]);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn navigate_scores(
    input: ControlInput,
    pause_menu: Res<PauseMenuState>,
    real_time: Res<Time<Real>>,
    scene: Res<ExplorerScene>,
    morph: Res<ImageMorph>,
    mut state: ResMut<ScoreMatches>,
    mut hud: ResMut<ScoreHudState>,
    mut folders: ResMut<FolderViewState>,
    mut flight: ResMut<CameraFlight>,
    mut selection: ResMut<SelectionState>,
    camera: Query<(&Transform, &Projection), With<FlyCamera>>,
) {
    if state.generation != Some(scene.folder_generation) {
        state.refresh(&scene.projection, scene.folder_generation, &mut hud);
    }
    if pause_menu.paused {
        return;
    }

    let request = hud.bypass_change_detection().take_request();
    let request = request.or_else(|| {
        if input.just_pressed(Action::NextScoreMatch) {
            Some(ScoreNavigationRequest::Next)
        } else if input.just_pressed(Action::PrevScoreMatch) {
            Some(ScoreNavigationRequest::Prev)
        } else {
            None
        }
    });
    if let Some(request) = request {
        state.step(request);
        hud.current_index = state.current;
    }

    if let Some(image_id) = state.pending {
        if focus_match(
            image_id,
            &scene,
            &morph,
            &mut folders,
            &mut flight,
            &mut selection,
            real_time.elapsed_secs(),
            camera.single().ok(),
        ) {
            state.pending = None;
        }
    }
}

pub(crate) fn effective_strength(hud: &ScoreHudState, controls: &BillboardControls) -> f32 {
    if hud.has_scores {
        controls.score_strength()
    } else {
        0.0
    }
}

/// Linear-light brightness multiplier applied to unmatched billboards (both
/// Hero `StandardMaterial.base_color` and Base `pass_params.w`) when scores are
/// active.
pub(crate) fn unmatched_brightness(strength: f32) -> f32 {
    if strength > 0.0 {
        1.0 - 0.65 * strength
    } else {
        1.0
    }
}

/// Linear-light surface tint applied to a Hero billboard's `StandardMaterial`
/// for `score` at score overlay `strength`.
pub(crate) fn billboard_surface_color(strength: f32, score: Option<f32>) -> Color {
    if strength > 0.0 && score.is_none() {
        let brightness = unmatched_brightness(strength);
        #[allow(clippy::disallowed_methods)]
        Color::linear_rgb(brightness, brightness, brightness)
    } else {
        Color::WHITE
    }
}

pub(crate) fn update_score_point_colors(
    scene: Res<ExplorerScene>,
    hud: Res<ScoreHudState>,
    controls: Res<BillboardControls>,
    mut cloud: ResMut<PointCloud>,
    mut applied: Local<(Option<u64>, f32)>,
) {
    let strength = effective_strength(&hud, &controls);
    let current = (Some(scene.folder_generation), strength);
    if *applied == current {
        return;
    }
    let restore = applied.0 == current.0 && applied.1 > 0.0;
    *applied = current;
    // Every new layout starts with the original palette and query marker color.
    if strength == 0.0 && !restore {
        return;
    }
    let colors = scene
        .image_points
        .iter()
        .map(|point| (point.image_id, scored_point_color(point, strength)))
        .collect::<Vec<_>>();
    cloud.update_colors(&colors);
}

#[derive(Component)]
pub(crate) struct ScoreRim;

#[derive(Resource, Default)]
pub(crate) struct ScoreRimAssets {
    mesh: Option<Handle<Mesh>>,
    materials: Vec<Handle<StandardMaterial>>,
    strength: Option<f32>,
}

impl ScoreRimAssets {
    fn handles(
        &mut self,
        meshes: &mut Assets<Mesh>,
        materials: &mut Assets<StandardMaterial>,
        score: f32,
        strength: f32,
    ) -> (Handle<Mesh>, Handle<StandardMaterial>) {
        let mesh = self
            .mesh
            .get_or_insert_with(|| meshes.add(Rectangle::new(1.0, 1.0)))
            .clone();
        if self.strength != Some(strength) {
            for index in 0..RIM_MATERIAL_COUNT {
                let stop = index as f32 / (RIM_MATERIAL_COUNT - 1) as f32;
                let color = MUTED.to_linear().mix(&score_ramp(stop), strength);
                if let Some(handle) = self.materials.get(index) {
                    if let Some(material) = materials.get_mut(handle) {
                        material.base_color = color.into();
                    }
                } else {
                    self.materials.push(materials.add(StandardMaterial {
                        base_color: color.into(),
                        unlit: true,
                        cull_mode: None,
                        ..default()
                    }));
                }
            }
            self.strength = Some(strength);
        }
        let index = (score * (RIM_MATERIAL_COUNT - 1) as f32).round() as usize;
        (mesh, self.materials[index].clone())
    }
}

type RimQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static ChildOf,
        &'static mut MeshMaterial3d<StandardMaterial>,
        &'static mut Transform,
    ),
    With<ScoreRim>,
>;

#[allow(clippy::too_many_arguments)]
pub(crate) fn sync_score_rims(
    mut commands: Commands,
    hud: Res<ScoreHudState>,
    controls: Res<BillboardControls>,
    size: Res<BillboardWorldSize>,
    loading: Res<ImageLoadingState>,
    mut base_atlas: Option<ResMut<BaseBillboardAtlas>>,
    mut assets: ResMut<ScoreRimAssets>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    billboards: Query<(Entity, Ref<MediaBillboard>, Option<&Children>)>,
    mut rims: RimQuery,
    mut applied: Local<(u64, f32)>,
) {
    let strength = effective_strength(&hud, &controls);
    let current = (loading.points_revision(), strength);
    let prev = *applied;
    let refresh = prev != current;
    let revision_changed = prev.0 != current.0;
    let was_active = prev.1 > 0.0;
    *applied = current;

    if let Some(atlas) = base_atlas.as_deref_mut() {
        atlas.set_score_dim_factor(unmatched_brightness(strength));
        if revision_changed {
            loading.for_each_known_point(|point| {
                atlas.set_score_dimmed(point.image_id, point.score.is_none());
            });
        }
    }

    if strength == 0.0 && !was_active {
        return;
    }

    if refresh {
        for (rim, parent, _, _) in &rims {
            if !billboards.contains(parent.parent()) {
                commands.entity(rim).despawn();
            }
        }
    }
    for (entity, billboard, children) in &billboards {
        if !refresh && !billboard.is_changed() {
            continue;
        }
        let score = loading
            .loaded_point(billboard.image_id)
            .and_then(|point| point.score);
        let rim = children
            .into_iter()
            .flatten()
            .find(|&&child| rims.contains(child))
            .copied();

        if let Some(surface) = &billboard.surface_assets.material_handle {
            let surface_color = billboard_surface_color(strength, score);
            if materials
                .get(surface)
                .is_some_and(|material| material.base_color != surface_color)
            {
                if let Some(material) = materials.get_mut(surface) {
                    material.base_color = surface_color;
                }
            }
        }

        let Some(score) =
            score.filter(|_| strength > 0.0 && billboard.surface_assets.entity.is_some())
        else {
            if let Some(rim) = rim {
                commands.entity(rim).despawn();
            }
            continue;
        };
        let (mesh, material) = assets.handles(&mut meshes, &mut materials, score, strength);
        let extent = billboard.content_half_extents(size.0) * 2.0
            + Vec2::splat(size.0 * HIGHLIGHT_RIM_FRACTION * 0.8);
        let transform =
            Transform::from_xyz(0.0, 0.0, -size.0 * (HIGHLIGHT_BEHIND_OFFSET_FACTOR + 0.002))
                .with_scale(extent.extend(1.0));
        if let Some(rim) = rim {
            if let Ok((_, _, mut old_material, mut old_transform)) = rims.get_mut(rim) {
                if old_material.0 != material {
                    old_material.0 = material;
                }
                old_transform.set_if_neq(transform);
            }
        } else {
            commands.spawn((
                ScoreRim,
                Mesh3d(mesh),
                MeshMaterial3d(material),
                transform,
                ChildOf(entity),
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::folders::{lay_out_points, FolderKey, FolderScene, ManualArrangement};
    use spatial_api::ProjectionPoint;
    use spatial_viewer_ui::{
        handle_score_buttons, ControlBindings, ControlInputState, Input, TypingFocus,
        ViewerUiButton,
    };

    fn point(image_id: usize, score: Option<f32>, media_type: &str) -> ProjectionPoint {
        ProjectionPoint {
            image_id,
            score,
            media_type: media_type.to_owned(),
            path: format!("{image_id}.png"),
            point_key: None,
            position: [image_id as f32, 0.0, 0.0],
            metric_position: None,
            group: None,
            width: None,
            height: None,
            duration_seconds: None,
            coordinate_labels: [None, None, None],
            web: None,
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
        }
    }

    #[test]
    fn cloud_colors_use_full_partial_and_unscored_projections() {
        let mut projection = ProjectionPage {
            points: vec![
                point(1, None, "image"),
                point(2, None, "image"),
                point(3, None, "image"),
                point(4, None, "query"),
            ],
            ..default()
        };
        let input = FolderViewState::default().layout_input(
            1.0,
            &FolderScene::default(),
            &ManualArrangement::default(),
        );
        let mut hud = ScoreHudState::default();
        let mut matches = ScoreMatches::default();
        let mut controls = BillboardControls::new(64, 0);
        controls.score_strength = 1.0;

        let mut colors = |projection: &ProjectionPage, controls: &BillboardControls| {
            let laid_out = lay_out_points(projection, &input);
            matches.refresh(projection, 0, &mut hud);
            let strength = effective_strength(&hud, controls);
            laid_out
                .points
                .iter()
                .map(|point| scored_point_color(point, strength))
                .collect::<Vec<_>>()
        };
        let query_color = QUERY_MARKER.to_linear().to_f32_array();
        let palette = vec![point_color(1), point_color(2), point_color(3), query_color];
        assert_eq!(colors(&projection, &controls), palette);

        projection.points[0].score = Some(-0.5);
        projection.points[1].score = Some(2.0);
        projection.points[2].score = Some(0.5);
        let low = score_ramp(0.0).to_f32_array();
        let high = score_ramp(1.0).to_f32_array();
        assert_eq!(
            colors(&projection, &controls),
            vec![low, high, score_ramp(0.5).to_f32_array(), query_color]
        );

        projection.points[2].score = Some(f32::INFINITY);
        assert_eq!(
            colors(&projection, &controls),
            vec![low, high, MUTED.to_linear().to_f32_array(), query_color]
        );
        controls.score_strength = 0.0;
        assert_eq!(colors(&projection, &controls), palette);
    }

    #[test]
    fn score_navigation_wraps_breaks_ties_by_id_and_skips_query_markers() {
        let projection = ProjectionPage {
            score_label: Some("Matches for sunset".to_owned()),
            points: vec![
                point(9, Some(0.75), "image"),
                point(2, Some(0.75), "image"),
                point(4, Some(1.0), "query"),
                point(3, Some(f32::NAN), "image"),
                point(7, Some(0.1), "image"),
                point(1, None, "image"),
            ],
            ..default()
        };
        let mut hud = ScoreHudState::default();
        let mut state = ScoreMatches::default();
        state.refresh(&projection, 0, &mut hud);
        assert_eq!(hud.label, projection.score_label);
        assert!(hud.has_scores);
        assert_eq!(hud.match_count, 3);
        assert_eq!(hud.current_index, None);
        for (request, expected) in [
            (ScoreNavigationRequest::Next, 2),
            (ScoreNavigationRequest::Next, 9),
            (ScoreNavigationRequest::Next, 7),
            (ScoreNavigationRequest::Next, 2),
            (ScoreNavigationRequest::Prev, 7),
            (ScoreNavigationRequest::Prev, 9),
        ] {
            state.step(request);
            assert_eq!(state.pending, Some(expected));
        }
        state.refresh(&projection, 1, &mut hud);
        assert_eq!(hud.current_index, Some(1));
        state.refresh(&ProjectionPage::default(), 2, &mut hud);
        assert!(!hud.has_scores);
        assert_eq!(hud.label, None);
        assert_eq!(hud.match_count, 0);
        assert_eq!(state.pending, None);
    }

    #[test]
    fn score_button_opens_a_closed_folder_and_bound_action_steps_back() {
        fn relayout(scene: &mut ExplorerScene, folders: &mut FolderViewState) {
            let input = folders.layout_input(1.0, &scene.folders, &ManualArrangement::default());
            let layout = lay_out_points(&scene.projection, &input);
            scene.image_points = layout.points;
            scene.folders = layout.folders;
            scene.folder_generation += 1;
        }

        let mut scene = crate::tests::test_scene();
        let mut folders = FolderViewState::default();
        let mut grouped = point(2, Some(1.0), "image");
        grouped.group = Some(spatial_api::PointGroup {
            key: "landscapes".to_owned(),
            index: [0; 3],
            offset: [0.0; 3],
        });
        let mut other = grouped.clone();
        other.image_id = 3;
        other.score = None;
        std::sync::Arc::make_mut(&mut scene.projection).points =
            vec![point(1, Some(0.75), "image"), grouped, other];
        relayout(&mut scene, &mut folders);
        let key = FolderKey::group("landscapes");
        assert!(!folders.is_open(&key));

        let mut app = App::new();
        let mut pause = PauseMenuState::default();
        pause.resume();
        app.insert_resource(pause)
            .insert_resource(scene)
            .insert_resource(folders)
            .init_resource::<Time<Real>>()
            .init_resource::<ControlBindings>()
            .init_resource::<ControlInputState>()
            .init_resource::<TypingFocus>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<ScoreMatches>()
            .init_resource::<ScoreHudState>()
            .init_resource::<SelectionState>()
            .init_resource::<CameraFlight>()
            .init_resource::<ImageMorph>()
            .add_systems(Update, (handle_score_buttons, navigate_scores).chain());
        let world = app.world_mut();
        world.spawn((
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.0,
                velocity: Vec3::ZERO,
                velocity_response: 0.0,
            },
            Transform::from_xyz(0.0, 0.0, 15.0),
            Projection::default(),
        ));
        let button = world
            .spawn((
                Button,
                ViewerUiButton::NavigateScores(ScoreNavigationRequest::Next),
            ))
            .id();
        app.update();
        *app.world_mut().get_mut::<Interaction>(button).unwrap() = Interaction::Pressed;
        app.update();
        assert!(app.world().resource::<FolderViewState>().is_open(&key));
        assert!(!app.world().resource::<SelectionState>().is_selected(2));

        app.world_mut()
            .resource_scope(|world, mut folders: Mut<FolderViewState>| {
                relayout(&mut world.resource_mut::<ExplorerScene>(), &mut folders);
            });
        app.update();
        assert!(app.world().resource::<SelectionState>().is_selected(2));

        let bound = app
            .world()
            .resource::<ControlBindings>()
            .chords(Action::PrevScoreMatch)
            .next()
            .unwrap();
        let Input::Key(key) = bound.input else {
            panic!("expected a keyboard binding");
        };
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(key);
        app.update();
        assert!(app.world().resource::<SelectionState>().is_selected(1));
        assert_eq!(
            app.world().resource::<ScoreHudState>().current_index,
            Some(1)
        );
    }
}
