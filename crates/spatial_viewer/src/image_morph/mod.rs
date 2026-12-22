//! Morphing the catalog into another picture.
//!
//! A viewer plugin holding `viewer:morph` chooses the picture and starts,
//! stops and undoes the morph (see [`exchange_with_plugins`]). The viewer does
//! the rest: it reads a few colors of every item ([`thumbnails`]), has
//! `spatial_morph` arrange them for the view the morph started from, flies the
//! items there ([`run`]) and draws them on the way ([`mosaic`]).
//!
//! A morph never touches the layout: `ExplorerScene` keeps it all along, and
//! only what has to follow the items on screen is told where they are. Nothing
//! new is loaded while they are in flight. The loader learns their places once
//! they rest, and from then on loads real pictures only for those near enough
//! to show more than their thumbnail does.

mod mosaic;
mod run;
mod target;
mod thumbnails;
mod video;
pub(crate) use video::{Playback as MorphPlayback, CHANNEL as MORPH_CHANNEL};

use std::{
    collections::HashSet,
    path::PathBuf,
    sync::{
        mpsc::{Receiver, TryRecvError},
        Mutex, PoisonError,
    },
};

use bevy::{
    ecs::system::SystemParam, prelude::*, render::storage::ShaderStorageBuffer,
    winit::EventLoopProxyWrapper,
};
use spatial_morph::{Framing, Stage};
use spatial_viewer_sandbox::{MorphActivity, MorphCommand, MorphFraming, MorphStatus};
use spatial_viewer_ui::{BillboardFacingAxis, BillboardFacingSettings, ViewerNotices};

use self::{
    mosaic::{Mosaic, MosaicMaterial, MosaicPlugin, MosaicSettings},
    run::{Run, Viewpoint},
    target::{ChosenTarget, TargetMedia, TargetOutcome, TargetSource},
    thumbnails::{Face, Thumbnails},
};
use crate::{
    apply_billboard_visibility,
    billboard_menu::apply_billboard_menu_commands,
    folders::{animate_retiring_billboards, face_camera, BillboardGrowth},
    image_loading::{BillboardPoint, ImageLoadingState, MediaBillboard},
    manual_spacing::{
        BillboardHit, ImagePointIndex, SelectionState, HIGHLIGHT_COLOR, HIGHLIGHT_RIM_FRACTION,
    },
    point_cloud::{update_view_bounds, ViewBounds},
    session_stream::report_session_viewport,
    splat::SplatActive,
    tier_classifier::BillboardTierStore,
    video_controls::ray_rect_hit,
    video_stream::VideoPlaybackState,
    viewer_plugins::bridge::{collect_and_apply_sandbox_outputs, ViewerPluginsRuntime},
    ExplorerScene, FlyCamera, NavigationTargets,
};

/// An item this tall or wide on screen, in pixels, shows more in its real
/// picture than in its thumbnail. The lower bound keeps one at the limit from
/// switching back and forth.
const DETAIL_PIXELS: f32 = 64.0;
const DETAIL_PIXELS_KEPT: f32 = 56.0;
/// Frames longer than this advance the flight by only this much.
const MAX_STEP_SECONDS: f32 = 0.1;
const COLOR_UPLOAD_SECONDS: f32 = 0.5;
/// What fits in a storage buffer everywhere, at half a kilobyte per item.
const MAX_ITEMS: usize = 200_000;

pub(crate) struct ImageMorphPlugin;

impl Plugin for ImageMorphPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(MosaicPlugin);
        add_systems(app);
    }
}

/// Everything but what needs a renderer.
fn add_systems(app: &mut App) {
    app.init_resource::<ImageMorph>()
        .add_systems(
            Update,
            (exchange_with_plugins, receive_target, drive_morph)
                .chain()
                .after(collect_and_apply_sandbox_outputs)
                .after(apply_billboard_menu_commands)
                // The last word on where billboards are, before anything is
                // placed next to them.
                .after(animate_retiring_billboards)
                .before(crate::scenery::SceneryUpdate)
                .before(report_session_viewport),
        )
        .add_systems(
            Update,
            draw_mosaic
                .after(apply_billboard_visibility)
                .before(update_view_bounds),
        );
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Request {
    Start(Framing),
    Stop,
    Restore,
}

/// The state of the one morph there can be.
#[derive(Resource, Default)]
pub(crate) struct ImageMorph {
    /// A running viewer plugin can start morphs.
    offered: bool,
    requests: Vec<Request>,
    wanted: Option<TargetSource>,
    /// A dialog that is open or a picture being read.
    choosing: Option<Mutex<Receiver<TargetOutcome>>>,
    last_folder: Option<PathBuf>,
    target: Option<ChosenTarget>,
    targets_chosen: u32,
    thumbnails: Thumbnails,
    run: Option<Run>,
    /// How the items were last turned towards the camera.
    turned: Option<(Transform, BillboardFacingSettings)>,
    /// Plugins get to see this, so it never names more than a file.
    notice: Option<String>,
}

impl ImageMorph {
    pub(crate) fn video(&self) -> Option<&MorphPlayback> {
        self.run.as_ref()?.video.as_ref()
    }

    pub(crate) fn video_mut(&mut self) -> Option<&mut MorphPlayback> {
        self.run.as_mut()?.video.as_mut()
    }

    /// Whether items are somewhere else than their layout has them.
    pub(crate) fn is_displacing(&self) -> bool {
        self.run.is_some()
    }

    /// Whether the loader still has to be told where the items of `scene` are.
    pub(crate) fn is_unsettled(&self, scene: &ExplorerScene) -> bool {
        self.run
            .as_ref()
            .is_some_and(|run| run.is_moving() || run.generation != scene.folder_generation)
    }

    /// Has navigation aim at where items are, which it is otherwise only told
    /// once they rest.
    pub(crate) fn aim(&self, targets: &mut NavigationTargets) {
        if let Some(run) = self.run.as_ref().filter(|run| run.is_moving()) {
            targets.replace_positions(run.shown.iter().copied());
        }
    }

    /// Where an item is on screen, which a morph makes another place than the
    /// layout's.
    pub(crate) fn place_of(&self, point: &BillboardPoint) -> Vec3 {
        let run = self.run.as_ref();
        run.and_then(|run| run.place_of(point.image_id))
            .unwrap_or(point.position)
    }

    /// Half the size a morph shows an item at, if it shows it.
    pub(crate) fn half_extent_of(&self, image_id: usize) -> Option<Vec2> {
        let run = self.run.as_ref()?;
        Some(run.items[*run.item_of.get(&image_id)?].half_extent)
    }

    pub(crate) fn is_offered(&self) -> bool {
        self.offered
    }

    /// Makes an item's picture the one to morph into.
    pub(crate) fn use_item(&mut self, point: Option<&BillboardPoint>) {
        self.notice = None;
        match point.map(TargetSource::item) {
            Some(Some(source)) => self.wanted = Some(source),
            Some(None) => self.notice = Some("That item has no picture to morph into.".to_owned()),
            None => self.notice = Some("That item is no longer here.".to_owned()),
        }
    }

    /// Every item a morph shows, loaded or not, and where.
    pub(crate) fn shown(&self) -> impl Iterator<Item = (usize, Vec3)> + '_ {
        self.run.iter().flat_map(|run| {
            let ids = run.items.iter().map(|item| item.image_id);
            ids.zip(run.shown.iter().copied())
        })
    }

    /// The nearest item under a ray, of all a morph shows.
    pub(crate) fn nearest_hit(&self, origin: Vec3, direction: Vec3) -> Option<BillboardHit> {
        let run = self.run.as_ref()?;
        let (camera, facing) = self.turned.as_ref()?;
        run.items
            .iter()
            .zip(&run.shown)
            .filter(|(item, position)| {
                let offset = **position - origin;
                let aside = offset - direction * offset.dot(direction);
                aside.length_squared() <= item.half_extent.length_squared()
            })
            .filter_map(|(item, &position)| {
                let mut place = Transform::from_translation(position);
                face_camera(&mut place, camera, facing);
                let (distance, _) =
                    ray_rect_hit(origin, direction, &place.into(), item.half_extent)?;
                Some(BillboardHit {
                    image_id: item.image_id,
                    distance,
                })
            })
            .min_by(|left, right| left.distance.total_cmp(&right.distance))
    }

    fn activity(&self) -> MorphActivity {
        match &self.run {
            None => MorphActivity::Idle,
            Some(run) if run.returning => MorphActivity::Returning,
            Some(run) => match run.stage() {
                Some(Stage::Fitted | Stage::Matching) => MorphActivity::Matching,
                Some(Stage::Refining | Stage::Settled) => MorphActivity::Refining,
                None => MorphActivity::Holding,
            },
        }
    }

    fn status(&self, can_use_selection: bool) -> MorphStatus {
        let (sampled, total) = self.thumbnails.progress();
        MorphStatus {
            activity: self.activity(),
            target: self
                .target
                .as_ref()
                .map(|target| target.description.clone()),
            likeness: self.run.as_ref().and_then(|run| run.likeness),
            sampled_items: sampled as u32,
            total_items: total as u32,
            can_use_selection,
            notice: self.notice.clone(),
        }
    }
}

/// Carries out what plugins asked for, and tells them how it is going.
fn exchange_with_plugins(
    mut runtime: ResMut<ViewerPluginsRuntime>,
    mut morph: ResMut<ImageMorph>,
    scene: Res<ExplorerScene>,
    index: Res<ImagePointIndex>,
    selection: Res<SelectionState>,
) {
    let offered = runtime.offers_morphs();
    if morph.offered != offered {
        morph.offered = offered;
        // With nobody left to undo it, the layout comes back by itself.
        if !offered {
            runtime.take_morph_commands();
            morph.requests.push(Request::Restore);
        }
    }
    let selected = selection
        .only_image()
        .and_then(|image_id| scene.image_points.get(index.get(image_id)?));
    // What is being dragged settles in the layout before a morph takes it.
    let commands = if selection.pressing() {
        Vec::new()
    } else {
        runtime.take_morph_commands()
    };
    for command in commands {
        morph.notice = None;
        match command {
            MorphCommand::ChooseTarget => {
                morph.wanted = Some(TargetSource::Dialog(morph.last_folder.clone()));
            }
            MorphCommand::UseSelection if selected.is_none() => {
                morph.notice = Some("Select a single item first.".to_owned());
            }
            MorphCommand::UseSelection => morph.use_item(selected),
            MorphCommand::Start(framing) => morph.requests.push(Request::Start(match framing {
                MorphFraming::Whole => Framing::Whole,
                MorphFraming::Fill => Framing::Fill,
            })),
            MorphCommand::Stop => morph.requests.push(Request::Stop),
            MorphCommand::Restore => morph.requests.push(Request::Restore),
        }
    }
    let can_use_selection = selected.is_some_and(BillboardPoint::is_decodable);
    runtime.set_morph_status(morph.status(can_use_selection));
}

/// Has the wanted target read, and takes it in once it is there.
fn receive_target(
    mut morph: ResMut<ImageMorph>,
    scene: Res<ExplorerScene>,
    mut notices: ResMut<ViewerNotices>,
    proxy: Option<Res<EventLoopProxyWrapper>>,
) {
    if let Some(source) = morph.wanted.take() {
        if morph.choosing.is_some() {
            morph.notice = Some("A target is already being chosen.".to_owned());
        } else {
            morph.choosing = Some(source.read_in_background(proxy.as_deref()));
        }
    }

    let Some(choosing) = &mut morph.choosing else {
        return;
    };
    let outcome = match choosing
        .get_mut()
        .unwrap_or_else(PoisonError::into_inner)
        .try_recv()
    {
        Ok(outcome) => outcome,
        Err(TryRecvError::Empty) => return,
        Err(TryRecvError::Disconnected) => Err("The target could not be read.".to_owned()),
    };
    morph.choosing = None;
    morph.notice = None;
    match outcome {
        Ok(Some(mut target)) => {
            morph.targets_chosen += 1;
            target.description.revision = morph.targets_chosen;
            if target.folder.is_some() {
                morph.last_folder = target.folder.take();
            }
            if let Some(run) = morph.run.as_mut().filter(|run| run.video.is_some()) {
                run.stop();
            }
            morph.target = Some(target);
            // The morph is likely next, and reading takes the longest.
            morph
                .thumbnails
                .read(scene.image_points.iter().filter_map(Face::of));
        }
        Ok(None) => {}
        Err(message) => {
            notices.post(message);
            morph.notice = Some("That target could not be opened.".to_owned());
        }
    }
}

type ViewCamera<'w, 's> = Query<
    'w,
    's,
    (
        &'static Transform,
        &'static Projection,
        Option<&'static Camera>,
    ),
    (With<FlyCamera>, Without<MediaBillboard>),
>;

/// Half the view's width and height at a distance of one.
fn half_extent_of(perspective: &PerspectiveProjection) -> Vec2 {
    let half_height = (perspective.fov / 2.0).tan();
    Vec2::new(half_height * perspective.aspect_ratio, half_height)
}

/// How the catalog is being looked at.
#[derive(SystemParam)]
struct Surroundings<'w, 's> {
    camera: ViewCamera<'w, 's>,
    facing: Res<'w, BillboardFacingSettings>,
    background: Res<'w, ClearColor>,
    splats: Option<Res<'w, SplatActive>>,
    playback: Option<Res<'w, VideoPlaybackState>>,
    audio: Res<'w, crate::audio_stream::AudioPlaybackState>,
    settings: Res<'w, crate::media_settings::MediaSettings>,
    volume: Res<'w, spatial_viewer_ui::AudioSettings>,
    pause: Res<'w, spatial_viewer_ui::PauseMenuState>,
}

impl Surroundings<'_, '_> {
    fn viewpoint(&self) -> Result<Viewpoint, &'static str> {
        let (camera, projection, _) = self
            .camera
            .single()
            .map_err(|_| "There is no view to morph in.")?;
        let Projection::Perspective(perspective) = projection else {
            return Err("Morphing needs a perspective view.");
        };
        Ok(Viewpoint {
            transform: Transform {
                scale: Vec3::ONE,
                ..*camera
            },
            half_extent: half_extent_of(perspective),
            near: perspective.near,
        })
    }

    /// Splats are shown instead of the catalog's images.
    fn splats_active(&self) -> bool {
        self.splats.as_ref().is_some_and(|splats| splats.0)
    }
}

/// Starts and ends morphs, and moves what is loaded along with them.
#[allow(clippy::too_many_arguments)]
fn drive_morph(
    time: Res<Time<Real>>,
    mut morph: ResMut<ImageMorph>,
    scene: Res<ExplorerScene>,
    mut loading: ResMut<ImageLoadingState>,
    mut tiers: ResMut<BillboardTierStore>,
    mut navigation_targets: ResMut<NavigationTargets>,
    surroundings: Surroundings,
    mut billboards: Query<(&MediaBillboard, &mut Transform), Without<FlyCamera>>,
) {
    let morph = &mut *morph;
    morph.thumbnails.receive();
    morph
        .thumbnails
        .set_paused(morph.run.is_none() && loading.decode_backlog_with_tiers(Some(&tiers)) > 0);

    let mut over = surroundings.splats_active();
    if let Some(run) = &mut morph.run {
        if scene.is_changed() && !run.shows(&scene.image_points, scene.folder_generation) {
            run.adopt(&scene.image_points, scene.folder_generation);
            morph
                .thumbnails
                .read(run.items.iter().map(|item| item.face.clone()));
            over |= !run.takes_part() || run.items.len() > MAX_ITEMS;
        }
    }
    for request in std::mem::take(&mut morph.requests) {
        if let Request::Start(framing) = request {
            if let Err(message) = start(morph, &scene, framing, &surroundings, &billboards) {
                morph.notice = Some(message.to_owned());
            }
        } else if let Some(run) = &mut morph.run {
            if request == Request::Stop {
                run.stop();
            } else {
                run.go_home();
            }
        }
    }

    let Some(run) = &mut morph.run else {
        return;
    };
    run.follow_loaded(billboards.iter().map(|(billboard, _)| billboard));
    let seconds = time.delta_secs().min(MAX_STEP_SECONDS);
    if let Some(video) = run.video.as_ref().filter(|_| !over) {
        let step = video::Step {
            seconds: time.delta_secs(),
            settings: surroundings.settings.video(&video.clip.settings_key),
            master_volume: surroundings.volume.volume(),
            paused: surroundings.pause.paused,
        };
        if let Err(message) = surroundings
            .viewpoint()
            .and_then(|viewpoint| run.play_frame(step, viewpoint, &morph.thumbnails))
        {
            run.stop();
            morph.notice = Some(message.to_owned());
        }
    } else {
        run.exchange(seconds, &morph.thumbnails);
    }
    let mut landed = run.advance(seconds);
    if over {
        run.go_home();
        run.land();
        landed = true;
    }

    if let Ok((camera, ..)) = surroundings.camera.single() {
        for (billboard, mut transform) in &mut billboards {
            let Some(&index) = run.item_of.get(&billboard.image_id) else {
                continue;
            };
            let position = run.shown[index];
            if transform.translation != position {
                transform.translation = position;
                face_camera(&mut transform, camera, &surroundings.facing);
            }
        }
        morph.turned = Some((*camera, *surroundings.facing));
    }

    if landed {
        let points = run.as_shown(&scene.image_points);
        navigation_targets.replace_positions(points.iter().map(|point| point.position));
        for point in &points {
            tiers.set_position(point.image_id, point.position);
        }
        let dropped = loading.update_points(points);
        debug_assert!(dropped.is_some_and(|dropped| dropped.is_empty()));
        loading.sync_hero_bits_for_loaded(&mut tiers);
        if run.returning {
            morph.run = None;
        }
    }
}

fn start(
    morph: &mut ImageMorph,
    scene: &ExplorerScene,
    framing: Framing,
    surroundings: &Surroundings,
    billboards: &Query<(&MediaBillboard, &mut Transform), Without<FlyCamera>>,
) -> Result<(), &'static str> {
    let target = morph
        .target
        .as_ref()
        .ok_or("Choose an image or video first.")?;
    if surroundings.splats_active() {
        return Err("Morphing needs the image view; switch off Gaussian splats first.");
    }
    let viewpoint = surroundings.viewpoint()?;
    let video = match &target.media {
        TargetMedia::Video(clip) => {
            let cap = surroundings
                .playback
                .as_ref()
                .map_or(crate::media_decode::DEFAULT_MAX_VIDEO_FPS, |state| {
                    state.max_fps()
                });
            Some(clip.play(framing, cap, &surroundings.audio)?)
        }
        TargetMedia::Picture(_) => None,
    };
    let run = match &mut morph.run {
        Some(run) => run,
        None => {
            let run = Run::new(
                &scene.image_points,
                scene.folder_generation,
                scene.billboard_world_size,
                viewpoint,
            );
            match run.items.len() {
                0 => return Err("There are no images to morph."),
                count if count > MAX_ITEMS => {
                    return Err("There are too many images to morph at once.")
                }
                _ => morph.run.insert(run),
            }
        }
    };
    run.follow_loaded(billboards.iter().map(|(billboard, _)| billboard));
    if let Some(video) = video {
        run.play(video, viewpoint);
    } else if let TargetMedia::Picture(picture) = &target.media {
        run.start(
            picture.clone(),
            framing,
            viewpoint,
            surroundings.background.to_srgba().to_u8_array_no_alpha(),
        );
    }
    morph
        .thumbnails
        .read(run.items.iter().map(|item| item.face.clone()));
    Ok(())
}

/// What is on screen for the run in progress.
#[derive(Default)]
struct Drawn {
    /// Which of the run's lists of items the mosaic was built for.
    items_revision: Option<u64>,
    sizes_revision: u64,
    places: Vec<[f32; 4]>,
    settings: MosaicSettings,
    /// Items drawn from their real picture.
    detailed: HashSet<usize>,
    /// Items still drawn without their colors.
    uncolored: Vec<usize>,
    since_colors: f32,
}

/// Draws every item from its thumbnail, except those whose real picture is
/// loaded and large enough on screen to be worth it.
#[allow(clippy::too_many_arguments)]
fn draw_mosaic(
    time: Res<Time<Real>>,
    morph: Res<ImageMorph>,
    mut mosaic: ResMut<Mosaic>,
    mut drawn: Local<Drawn>,
    mut bounds: ResMut<ViewBounds>,
    facing: Res<BillboardFacingSettings>,
    selection: Res<SelectionState>,
    scene: Res<ExplorerScene>,
    camera: ViewCamera,
    billboards: Query<(&MediaBillboard, &Transform, &BillboardGrowth), Without<FlyCamera>>,
    mut surfaces: Query<&mut Visibility, Without<MediaBillboard>>,
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<MosaicMaterial>>,
    mut buffers: ResMut<Assets<ShaderStorageBuffer>>,
) {
    let mut show_surface = |billboard: &MediaBillboard, shown: bool| {
        let surface = billboard.surface_assets.entity;
        if let Some(mut visibility) = surface.and_then(|entity| surfaces.get_mut(entity).ok()) {
            visibility.set_if_neq(if shown {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            });
        }
    };
    let (Some(run), Ok((camera_transform, projection, camera))) = (&morph.run, camera.single())
    else {
        if drawn.items_revision.take().is_some() {
            mosaic.remove(&mut commands, &mut meshes, &mut materials, &mut buffers);
            bounds.drawn_elsewhere = None;
            for (billboard, ..) in &billboards {
                show_surface(billboard, true);
            }
            *drawn = Drawn::default();
        }
        return;
    };

    if drawn.items_revision != Some(run.items_revision) {
        let half_extents: Vec<Vec2> = run.items.iter().map(|item| item.half_extent).collect();
        mosaic.rebuild(
            &half_extents,
            &mut commands,
            &mut meshes,
            &mut materials,
            &mut buffers,
        );
        *drawn = Drawn {
            items_revision: Some(run.items_revision),
            sizes_revision: run.sizes_revision,
            uncolored: (0..run.items.len()).collect(),
            since_colors: COLOR_UPLOAD_SECONDS,
            ..default()
        };
    }

    if drawn.sizes_revision != run.sizes_revision {
        mosaic.set_half_extents(run.items.iter().map(|item| item.half_extent));
        drawn.sizes_revision = run.sizes_revision;
    }

    let half_height = match projection {
        Projection::Perspective(perspective) => half_extent_of(perspective).y,
        _ => 1.0,
    };
    let pixels = camera
        .and_then(Camera::physical_viewport_size)
        .map_or(1080.0, |size| size.y as f32);
    // Pixels covered by one world unit at a distance of one.
    let pixels_per_unit = pixels / (2.0 * half_height);
    bounds.drawn_elsewhere = Some(scene.billboard_world_size * pixels_per_unit / DETAIL_PIXELS);

    // Whatever is loaded brings its own rim when it is selected.
    let mut places: Vec<[f32; 4]> = run
        .items
        .iter()
        .zip(&run.shown)
        .map(|(item, position)| {
            let selected = selection.is_selected(item.image_id);
            position
                .extend(if selected { -1.0 } else { 1.0 })
                .to_array()
        })
        .collect();
    let was_detailed = std::mem::take(&mut drawn.detailed);
    for (billboard, transform, growth) in &billboards {
        let Some(&index) = run.item_of.get(&billboard.image_id) else {
            continue;
        };
        let size = run.items[index].half_extent.max_element() * 2.0 * growth.factor();
        let distance = transform.translation.distance(camera_transform.translation);
        let on_screen = size * pixels_per_unit / distance.max(f32::EPSILON);
        let needed = if was_detailed.contains(&index) {
            DETAIL_PIXELS_KEPT
        } else {
            DETAIL_PIXELS
        };
        let detailed = billboard.surface_assets.entity.is_some() && on_screen >= needed;
        show_surface(billboard, detailed);
        places[index][3] = growth.factor();
        if detailed {
            places[index][3] = 0.0;
            drawn.detailed.insert(index);
        }
    }
    if places != drawn.places {
        mosaic.set_places(&places);
        drawn.places = places;
    }
    let settings = MosaicSettings {
        axis: match facing.axis {
            BillboardFacingAxis::All => Vec3::ZERO,
            BillboardFacingAxis::X => Vec3::X,
            BillboardFacingAxis::Y => Vec3::Y,
            BillboardFacingAxis::Z => Vec3::Z,
        },
        rim: scene.billboard_world_size * HIGHLIGHT_RIM_FRACTION * 0.5,
        rim_color: HIGHLIGHT_COLOR.to_linear(),
    };
    if settings != drawn.settings {
        mosaic.set_settings(settings, &mut materials);
        drawn.settings = settings;
    }

    drawn.since_colors += time.delta_secs();
    if drawn.uncolored.is_empty() || drawn.since_colors < COLOR_UPLOAD_SECONDS {
        return;
    }
    drawn.since_colors = 0.0;
    let mut colors = Vec::new();
    drawn.uncolored.retain(|&index| {
        let read = morph.thumbnails.get(&run.items[index].face.key);
        if let Some(Some(thumbnail)) = read {
            colors.push((index, thumbnail));
        }
        read.is_none()
    });
    mosaic.set_colors(colors);
}

#[cfg(test)]
pub(crate) mod tests;
