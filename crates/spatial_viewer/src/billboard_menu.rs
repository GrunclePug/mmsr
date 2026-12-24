//! The right-click menu of a billboard, or of the empty space around them.
//!
//! A right press released before it turns into a look-drag is a right-click
//! ([`WorldRightClick`]). On a video (its picture or its control strip) it
//! opens a menu offering what the control strip does not: looping, speed,
//! sound and subtitle tracks and their delays, the file's details, and a few
//! file actions. Everything that changes is a per-file setting in
//! [`MediaSettings`], so it applies whether or not the video is playing. On
//! an image it offers the file's details and actions. On an item whose file
//! cannot be shown it starts with why. Any of them can put the billboard in a
//! new folder. What the host's plugins offer for an item (a download,
//! its source address, a link to open) comes from the item actions, which
//! the menu lists after the viewer's own rows. On a folder it offers to
//! rename, move or delete the folder and whether it shows its tag, and on
//! empty space to make an empty folder there.

use std::{
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
    thread,
};

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use spatial_api::{ActionTargetScope, ProjectionPoint};
use spatial_viewer_ui::{
    ContextMenu, ContextMenuItem, ContextMenuModel, ContextMenuOption, ContextMenuSection,
    FolderControls, PauseMenuState, RenderResolutionSettings, UiInputCapture,
};

use crate::arrangement_history::ArrangementHistory;
use crate::base_atlas::BasePickContext;
use crate::broken_files::FileProblem;
use crate::discover_world::DiscoverCardSurface;
use crate::folder_labels::FolderHandles;
use crate::folders::{new_folder_center, Folder, FolderCommand, FolderKey};
use crate::image_loading::{BillboardPoint, ImageLoadingState, MediaBillboard};
use crate::image_morph::ImageMorph;
use crate::item_actions::{drive_item_actions, ItemActionCommand, ItemActionParams, ItemActions};
use crate::manual_spacing::cursor_world_ray;
use crate::media_decode::{still_frame_arguments, MediaLocation, VideoSource};
use crate::media_probe::{MediaInfo, MediaProbe, MediaProbes};
use crate::media_settings::{MediaSettings, SubtitleChoice, VideoFileSettings};
use crate::scenery::Simulation;
use crate::ui_gallery::UiGalleryRun;
use crate::video_controls::{
    format_seconds_mmss, ray_rect_hit, VideoControlsOwner, VideoControlsState,
};
use crate::video_stream::VideoPlaybackState;
use crate::video_strip::{nearest_strip_hit, VideoStripHitQuery};
use crate::{ExplorerScene, FlyCamera};
use spatial_viewer_ui::scenery::{ScenerySettings, SceneryTool};

const VIDEO_SPEEDS: [f32; 7] = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0];
const AUDIO_DELAY_STEP_MS: i32 = 50;
const SUBTITLE_DELAY_STEP_MS: i32 = 100;
/// Delays past this are a wrong file, not a sync fix.
const MAX_DELAY_MS: i32 = 10_000;
const SCREENSHOT_DIRECTORY_NAME: &str = "Mixed Media Spatial Renderer";

pub(crate) use spatial_viewer_ui::WorldRightClick;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum BillboardMenuCommand {
    Discover,
    FindSimilar,
    SetLooping(bool),
    SetSpeed(f32),
    /// The sound stream at this index in the file.
    SetAudioTrack(usize),
    ShiftAudioDelay(i32),
    ResetAudioDelay,
    SetSubtitles(SubtitleChoice),
    ShiftSubtitleDelay(i32),
    ResetSubtitleDelay,
    ResetVideoSettings,
    SaveFrame,
    RevealInFileBrowser,
    OpenInDefaultApp,
    CopyPath,
    /// Copies why the file cannot be shown.
    CopyError(String),
    /// Reads a file that could not be shown again.
    RetryFile,
    Download,
    RevealDownload,
    CopySourceAddress,
    OpenLinkedPage,
    /// Makes the item's picture the one a plugin morphs the catalog into.
    UseAsMorphTarget,
    Scenery(SceneryTool),
    /// A row of what the host's plugins offer.
    Action(ItemActionCommand),
    Folder(FolderCommand),
}

/// What the menu was last opened on; the commands it hands over act on it.
#[derive(Resource, Default)]
pub(crate) struct BillboardMenuTarget(Option<MenuTarget>);

/// The system clipboard, kept open for the app's lifetime: on X11 and
/// Wayland, copied text disappears when the handle that copied it closes.
/// Not `Send` on every platform, so a main-thread resource.
#[derive(Default)]
pub(crate) struct ClipboardHandle(Option<arboard::Clipboard>);

/// The menu's systems, in the order they must run within the frame: the
/// commands picked this frame act on the menu's target before a right-click
/// may retarget it, and before the refresh redraws the menu with their
/// effect.
pub(crate) fn billboard_menu_systems(
) -> bevy::ecs::schedule::ScheduleConfigs<bevy::ecs::system::ScheduleSystem> {
    (
        apply_billboard_menu_commands,
        drive_item_actions.run_if(not(resource_exists::<UiGalleryRun>)),
        open_billboard_menu,
        refresh_billboard_menu,
    )
        .chain()
}

#[derive(Clone)]
enum MenuTarget {
    Billboard(MenuItem),
    Morph(Arc<str>),
    Folder(FolderKey),
    Space,
    /// Nothing in the scene: the menu asks the user about a plugin's effect.
    Question,
}

#[derive(Clone)]
struct MenuItem {
    image_id: usize,
    /// The item's key and media revision: what a menu row acts on, and
    /// what tells the menu the item was replaced under it.
    point_key: Option<Arc<str>>,
    primary_rev: u64,
    /// What the item's saved settings are kept under.
    settings_key: Arc<str>,
    path: Arc<str>,
    is_video: bool,
}

impl MenuItem {
    fn was_replaced_by(&self, current: &Self) -> bool {
        self.path != current.path
            || self.point_key != current.point_key
            || self.primary_rev != current.primary_rev
    }
}

impl From<&MediaBillboard> for MenuItem {
    fn from(billboard: &MediaBillboard) -> Self {
        Self {
            image_id: billboard.image_id,
            point_key: billboard.point_key.clone(),
            primary_rev: billboard.primary_rev,
            settings_key: billboard.settings_key.clone(),
            path: billboard.path.clone(),
            is_video: billboard.is_video,
        }
    }
}

impl From<&BillboardPoint> for MenuItem {
    fn from(point: &BillboardPoint) -> Self {
        Self {
            image_id: point.image_id,
            point_key: point.point_key.clone(),
            primary_rev: point.primary_rev,
            settings_key: point.settings_key(),
            path: point.path.clone(),
            is_video: point.is_video,
        }
    }
}

/// The item as it is now. A morph or a resident Tier-0 base tile also shows
/// items that do not currently have a full-resolution Hero billboard entity.
fn find_item<'a>(
    image_id: usize,
    mut billboards: impl Iterator<Item = &'a MediaBillboard>,
    scene: &ExplorerScene,
    morph: &ImageMorph,
    base_atlas: Option<&crate::base_atlas::BaseBillboardAtlas>,
) -> Option<MenuItem> {
    let loaded = billboards.find(|billboard| billboard.image_id == image_id);
    loaded.map(MenuItem::from).or_else(|| {
        let mut points = scene.image_points.iter();
        let point = points.find(|point| point.image_id == image_id);
        let shown_by_base = !morph.is_displacing()
            && base_atlas.is_some_and(|atlas| atlas.is_active() && atlas.has_tile(image_id));
        point
            .filter(|_| morph.is_displacing() || shown_by_base)
            .map(MenuItem::from)
    })
}

impl BillboardMenuTarget {
    pub(crate) fn point_key(&self) -> Option<&str> {
        match self.0.as_ref()? {
            MenuTarget::Billboard(item) => item.point_key.as_deref(),
            MenuTarget::Folder(_)
            | MenuTarget::Space
            | MenuTarget::Morph(_)
            | MenuTarget::Question => None,
        }
    }

    /// Lets go of what was right-clicked, so the menu can ask a question.
    pub(crate) fn set_question(&mut self) {
        self.0 = Some(MenuTarget::Question);
    }

    /// A target as a right-click on the video would set it.
    #[cfg(test)]
    pub(crate) fn video(image_id: usize, path: &str) -> Self {
        Self(Some(MenuTarget::Billboard(MenuItem {
            image_id,
            point_key: None,
            primary_rev: 0,
            settings_key: path.into(),
            path: path.into(),
            is_video: true,
        })))
    }
}

#[derive(SystemParam)]
pub(crate) struct BillboardMenuMedia<'w> {
    discovery: Option<Res<'w, spatial_viewer_ui::discovery_panel::Panel>>,
    probes: ResMut<'w, MediaProbes>,
    settings: Res<'w, MediaSettings>,
    actions: ResMut<'w, ItemActions>,
    proxy: Option<Res<'w, bevy::winit::EventLoopProxyWrapper>>,
    morph: Res<'w, ImageMorph>,
    scenery: Option<Res<'w, ScenerySettings>>,
    simulation: Option<Res<'w, Simulation>>,
    loading: Option<Res<'w, ImageLoadingState>>,
}

/// Finds the point for a menu target, including finite catalogs without keys.
fn find_point<'a>(
    projection: &'a spatial_api::ProjectionPage,
    image_id: usize,
    key: Option<&str>,
) -> Option<&'a ProjectionPoint> {
    projection
        .points
        .iter()
        .find(|point| point.image_id == image_id && point.point_key.as_deref() == key)
}

fn right_click_blocked_by_surface(ui_capture: &UiInputCapture) -> bool {
    ui_capture.blocks_world_clicks()
        || ui_capture.pointer_over_live_window_bar
        || ui_capture.pointer_over_discover_bar
}

/// Opens the menu of what is under a right-click: a folder, as a left press
/// there would find it (its cube while closed, its name, badge or close
/// icons at any time); else a video's control strip, failing that the
/// nearest picture under the pointer, and failing that the empty space
/// there.
#[allow(clippy::too_many_arguments)]
fn open_billboard_menu(
    mut right_clicks: MessageReader<WorldRightClick>,
    ui_capture: Res<UiInputCapture>,
    render_resolution: Res<RenderResolutionSettings>,
    scene: Res<ExplorerScene>,
    window_query: Query<&Window, With<PrimaryWindow>>,
    camera_query: Query<(&Camera, &GlobalTransform), With<FlyCamera>>,
    strip_parts: VideoStripHitQuery,
    billboards: Query<(&MediaBillboard, &GlobalTransform, &Visibility)>,
    discover_cards: Query<(&GlobalTransform, &InheritedVisibility), With<DiscoverCardSurface>>,
    handles: Res<FolderHandles>,
    history: Res<ArrangementHistory>,
    folder_controls: Res<FolderControls>,
    mut media: BillboardMenuMedia,
    mut target: ResMut<BillboardMenuTarget>,
    mut menu: ResMut<ContextMenu<BillboardMenuCommand>>,
    base_pick: BasePickContext,
) {
    if right_clicks.read().count() == 0 {
        return;
    }
    // A window or interactive plugin surface in the world takes its own right clicks.
    if right_click_blocked_by_surface(&ui_capture) {
        return;
    }
    let Ok(window) = window_query.single() else {
        return;
    };
    let (Some(cursor), Ok((camera, camera_global))) =
        (window.cursor_position(), camera_query.single())
    else {
        return;
    };
    let Some((ray_origin, ray_direction)) =
        cursor_world_ray(window, camera, camera_global, &render_resolution)
    else {
        return;
    };
    let billboard_hit = base_pick.nearest_shown_picture(
        ray_origin,
        ray_direction,
        camera_global,
        scene.billboard_world_size,
        &billboards,
        &media.morph,
    );
    let card_distance = discover_cards
        .iter()
        .filter(|(_, visibility)| visibility.get())
        .filter_map(|(transform, _)| {
            ray_rect_hit(ray_origin, ray_direction, transform, Vec2::splat(0.5))
                .map(|(distance, _)| distance)
        })
        .min_by(f32::total_cmp)
        .filter(|distance| billboard_hit.is_none_or(|picture| *distance < picture.distance));
    let occluder_distance = match (billboard_hit.map(|hit| hit.distance), card_distance) {
        (Some(b), Some(c)) => Some(b.min(c)),
        (Some(b), None) => Some(b),
        (None, Some(c)) => Some(c),
        (None, None) => None,
    };
    let strip = nearest_strip_hit(ray_origin, ray_direction, &strip_parts, occluder_distance)
        .map(|hit| hit.owner);
    let image_id = match strip {
        Some(VideoControlsOwner::Morph) => {
            if let Some(video) = media.morph.video() {
                target.0 = Some(MenuTarget::Morph(video.clip.settings_key.clone()));
                menu.open(cursor, morph_menu_model(video, &media.settings));
            }
            return;
        }
        Some(VideoControlsOwner::Billboard(id)) => Some(id),
        None => billboard_hit.map(|hit| hit.image_id),
    };
    let handle = handles.hit(ray_origin, ray_direction).filter(|handle| {
        billboard_hit.is_none_or(|hit| handle.distance < hit.distance)
            && card_distance.is_none_or(|distance| handle.distance < distance)
    });
    let pressed_folder = match &handle {
        Some(handle) => Some(&handle.key),
        None if media.morph.is_displacing() => None,
        None => scene.folders.pressed_folder_at(
            ray_origin,
            ray_direction,
            billboard_hit.map(|hit| (hit.image_id, hit.distance)),
            card_distance,
            |folder| {
                media
                    .simulation
                    .as_deref()
                    .and_then(|sim| sim.folder_position(&scene, &folder.key))
                    .unwrap_or(folder.center)
            },
        ),
    };
    if let Some(folder) = pressed_folder.and_then(|key| scene.folders.get(key)) {
        target.0 = Some(MenuTarget::Folder(folder.key.clone()));
        media.actions.remember_anchor(cursor);
        let mut model = folder_menu_model(
            folder,
            folder_controls.display.tags,
            media.scenery.as_deref(),
            media.simulation.as_deref(),
        );
        model.sections.extend(media.actions.sections_for(
            ActionTargetScope::Folder,
            None,
            &scene.projection.cap_table,
        ));
        menu.open(cursor, model);
        return;
    }
    if strip.is_none() && card_distance.is_some() {
        // A foreground popped-out Discover card occludes background catalog
        // items and empty space on right-click without blocking empty space
        // beside composite placeable drag handles (such as the Discover bar).
        return;
    }
    let item = image_id.and_then(|image_id| {
        let loaded = billboards.iter().map(|(billboard, _, _)| billboard);
        find_item(
            image_id,
            loaded,
            &scene,
            &media.morph,
            base_pick.atlas.as_deref(),
        )
    });
    let Some(item) = item else {
        let shown_positions = billboards
            .iter()
            .filter(|(_, _, visibility)| **visibility != Visibility::Hidden)
            .map(|(_, transform, _)| transform.translation());
        let folder_center = new_folder_center(
            ray_origin,
            ray_direction,
            shown_positions,
            scene.billboard_world_size,
        );
        target.0 = Some(MenuTarget::Space);
        media.actions.remember_anchor(cursor);
        let mut model = space_menu_model(
            folder_center,
            history.can_undo(),
            history.can_redo(),
            media.actions.engine.navigator.can_go_back(),
            media.discovery.as_ref().is_some_and(|p| p.available()),
        );
        model.sections.extend(media.actions.sections_for(
            ActionTargetScope::Space,
            None,
            &scene.projection.cap_table,
        ));
        menu.open(cursor, model);
        return;
    };
    let problem = media
        .loading
        .as_deref()
        .and_then(|loading| loading.broken.problem(item.image_id));
    if item.is_video {
        media
            .probes
            .request(&item.settings_key, Path::new(&*item.path));
    } else if !item.path.is_empty()
        && (problem.is_some()
            || find_point(&scene.projection, item.image_id, item.point_key.as_deref())
                .is_some_and(|point| point.media_type == "image"))
    {
        media.probes.request_image(&item.path);
    }
    if let Some(key) = item.point_key.as_deref() {
        let wake = media.proxy.as_ref().map(|proxy| (***proxy).clone());
        media.actions.fetch_live(&scene.client, key, wake);
    }
    media.actions.remember_anchor(cursor);
    let model = billboard_menu_model(
        &item,
        &media.probes,
        &media.settings,
        &media.actions,
        &scene.projection,
        media.discovery.as_deref(),
        media.morph.is_offered(),
        media
            .scenery
            .as_deref()
            .filter(|_| !media.morph.is_displacing()),
        media.simulation.as_deref(),
        problem,
    );
    target.0 = Some(MenuTarget::Billboard(item));
    menu.open(cursor, model);
}

/// Keeps the open menu showing its video's current settings and tracks, and
/// closes it once its billboard unloads, its folder is gone, or the pause
/// menu opens.
#[allow(clippy::too_many_arguments)]
pub(crate) fn refresh_billboard_menu(
    discovery: Option<Res<spatial_viewer_ui::discovery_panel::Panel>>,
    pause_menu: Res<PauseMenuState>,
    ui_capture: Option<Res<UiInputCapture>>,
    scene: Res<ExplorerScene>,
    probes: Res<MediaProbes>,
    media_settings: Res<MediaSettings>,
    actions: Res<ItemActions>,
    morph: Res<ImageMorph>,
    scenery: Option<Res<ScenerySettings>>,
    simulation: Option<Res<Simulation>>,
    billboards: Query<&MediaBillboard>,
    base_atlas: Option<Res<crate::base_atlas::BaseBillboardAtlas>>,
    target: Res<BillboardMenuTarget>,
    loading: Option<Res<ImageLoadingState>>,
    mut menu: ResMut<ContextMenu<BillboardMenuCommand>>,
) {
    if !menu.is_open() {
        return;
    }
    let Some(current) = target.0.as_ref() else {
        menu.close();
        return;
    };
    if spatial_viewer_ui::pause_menu_captures_input(Some(&pause_menu), ui_capture.as_deref()) {
        menu.close();
        return;
    }
    let item = match current {
        MenuTarget::Billboard(item) => item,
        MenuTarget::Morph(key) => {
            if let Some(video) = morph
                .video()
                .filter(|video| *key == video.clip.settings_key)
            {
                menu.update(morph_menu_model(video, &media_settings));
            } else {
                menu.close();
            }
            return;
        }
        MenuTarget::Folder(folder) => {
            if scene
                .folders
                .get(folder)
                .is_none_or(|folder| !folder.visible)
            {
                menu.close();
            }
            return;
        }
        MenuTarget::Space | MenuTarget::Question => return,
    };
    // An item replaced under the menu (a new revision of its media) is not
    // the item the menu was opened for.
    let now = find_item(
        item.image_id,
        billboards.iter(),
        &scene,
        &morph,
        base_atlas.as_deref(),
    );
    if now.is_none_or(|now| item.was_replaced_by(&now)) {
        menu.close();
        return;
    }
    menu.update(billboard_menu_model(
        item,
        &probes,
        &media_settings,
        &actions,
        &scene.projection,
        discovery.as_deref(),
        morph.is_offered(),
        scenery.as_deref().filter(|_| !morph.is_displacing()),
        simulation.as_deref(),
        loading
            .as_deref()
            .and_then(|loading| loading.broken.problem(item.image_id)),
    ));
}

/// A billboard's menu: a video's or an image's, then what the host's
/// plugins offer for it.
fn billboard_menu_model(
    item: &MenuItem,
    probes: &MediaProbes,
    media_settings: &MediaSettings,
    actions: &ItemActions,
    projection: &spatial_api::ProjectionPage,
    discovery: Option<&spatial_viewer_ui::discovery_panel::Panel>,
    offers_morph: bool,
    scenery: Option<&ScenerySettings>,
    simulation: Option<&Simulation>,
    problem: Option<&FileProblem>,
) -> ContextMenuModel<BillboardMenuCommand> {
    let mut model = if item.is_video {
        video_menu_model(
            item.image_id,
            &item.path,
            probes.get(&item.settings_key),
            &media_settings.video_or_path(&item.settings_key, &item.path),
        )
    } else {
        let format = problem.and_then(|problem| problem.format.as_deref());
        image_menu_model(item.image_id, &item.path, probes.image(&item.path), format)
    };
    if let Some(problem) = problem {
        model
            .sections
            .insert(0, problem_section(problem, &model.title));
    }
    let point = find_point(projection, item.image_id, item.point_key.as_deref());
    if discovery
        .is_some_and(|panel| panel.can_target(point.is_some_and(|p| p.semantic_target_eligible)))
    {
        model.sections.push(ContextMenuSection {
            heading: None,
            items: vec![ContextMenuItem::Action {
                label: "Find similar images…".into(),
                command: BillboardMenuCommand::FindSimilar,
            }],
        });
    }
    if item.path.is_empty() {
        if let Some(label) = point.and_then(|point| point.face_label.as_ref()) {
            model.title.clone_from(label);
        }
    }
    if let Some(detail) = point.and_then(|point| point.score_detail.as_deref()) {
        model.title = format!("{} · {detail}", model.title);
    }
    if let Some(scene) = scenery.filter(|s| s.enabled()) {
        let can_douse =
            simulation.is_none_or(|sim| sim.is_burning_image(item.image_id) || sim.has_any_fire());
        let actions = [
            ("Ignite", SceneryTool::Ignite, true),
            ("Douse", SceneryTool::Douse, can_douse),
            ("Toss", SceneryTool::Toss, scene.physics),
            ("Ripple", SceneryTool::Ripple, scene.water),
        ];
        model.sections.push(ContextMenuSection {
            heading: Some("Scenery".to_owned()),
            items: actions
                .into_iter()
                .filter(|(_, _, on)| *on)
                .map(|(label, tool, _)| ContextMenuItem::Action {
                    label: label.to_owned(),
                    command: BillboardMenuCommand::Scenery(tool),
                })
                .collect(),
        });
    }
    if offers_morph {
        model.sections.push(ContextMenuSection {
            heading: Some("Morph".to_owned()),
            items: vec![ContextMenuItem::Action {
                label: "Use as morph target".to_owned(),
                command: BillboardMenuCommand::UseAsMorphTarget,
            }],
        });
    }
    if let Some(section) = point
        .and_then(|point| point.web.as_ref())
        .and_then(|web| actions.legacy_web_section(&item.settings_key, web))
    {
        model.sections.push(section);
    }
    model.sections.extend(actions.sections_for(
        ActionTargetScope::SingleBillboard,
        point,
        &projection.cap_table,
    ));
    model
}

#[derive(bevy::ecs::system::SystemParam)]
pub(crate) struct BillboardDiscoveryParams<'w> {
    pause: Option<ResMut<'w, spatial_viewer_ui::PauseMenuState>>,
    panel: Option<ResMut<'w, spatial_viewer_ui::discovery_panel::Panel>>,
    in_world: Option<Res<'w, spatial_viewer_ui::DiscoverInWorld>>,
    ui_capture: Option<ResMut<'w, UiInputCapture>>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_billboard_menu_commands(
    mut discovery: BillboardDiscoveryParams,
    controls: Res<VideoControlsState>,
    video_playback: Res<VideoPlaybackState>,
    probes: Res<MediaProbes>,
    mut media_settings: ResMut<MediaSettings>,
    mut item_actions: ItemActionParams,
    mut clipboard: NonSendMut<ClipboardHandle>,
    target: Res<BillboardMenuTarget>,
    mut menu: ResMut<ContextMenu<BillboardMenuCommand>>,
    mut folder_commands: MessageWriter<FolderCommand>,
    mut morph: ResMut<ImageMorph>,
    mut simulation: Option<ResMut<Simulation>>,
    mut loading: Option<ResMut<ImageLoadingState>>,
    scene: Res<ExplorerScene>,
) {
    for command in menu.take_activated() {
        if command == BillboardMenuCommand::FindSimilar {
            if let (
                Some(pause),
                Some(panel),
                Some(MenuTarget::Billboard(MenuItem {
                    path,
                    point_key: Some(key),
                    ..
                })),
            ) = (
                discovery.pause.as_deref_mut(),
                discovery.panel.as_deref_mut(),
                target.0.as_ref(),
            ) {
                if panel.can_target(true) {
                    let display = (!path.is_empty()).then(|| file_name(path));
                    panel.open_target_named(key.to_string(), display);
                    spatial_viewer_ui::open_discovery_with_capture(
                        pause,
                        discovery.in_world.as_deref(),
                        discovery.ui_capture.as_deref_mut(),
                    );
                }
            }
            continue;
        }
        if command == BillboardMenuCommand::Discover {
            if let (Some(pause), Some(panel)) = (
                discovery.pause.as_deref_mut(),
                discovery.panel.as_deref_mut(),
            ) {
                if panel.available() {
                    panel.open_plain();
                    spatial_viewer_ui::open_discovery_with_capture(
                        pause,
                        discovery.in_world.as_deref(),
                        discovery.ui_capture.as_deref_mut(),
                    );
                }
            }
            continue;
        }
        // Folder commands name what they act on themselves.
        if let BillboardMenuCommand::Folder(folder_command) = command {
            folder_commands.write(folder_command);
            continue;
        }
        if let (BillboardMenuCommand::Scenery(tool), Some(MenuTarget::Folder(folder_key))) =
            (command.clone(), target.0.as_ref())
        {
            if let Some(simulation) = simulation.as_deref_mut() {
                if scene.folders.get(folder_key).is_some() {
                    simulation.request_folder(folder_key.clone(), tool);
                }
            }
            continue;
        }
        if let BillboardMenuCommand::Action(action) = command {
            let (scope, point_key) = match target.0.as_ref() {
                Some(MenuTarget::Billboard(item)) => (
                    ActionTargetScope::SingleBillboard,
                    item.point_key.as_deref(),
                ),
                Some(MenuTarget::Space | MenuTarget::Question) => (ActionTargetScope::Space, None),
                Some(MenuTarget::Folder(_)) => (ActionTargetScope::Folder, None),
                None | Some(MenuTarget::Morph(_)) => continue,
            };
            item_actions.handle_command(action, scope, point_key);
            continue;
        }
        let settings_key = match target.0.as_ref() {
            Some(MenuTarget::Billboard(item)) => &item.settings_key,
            Some(MenuTarget::Morph(key))
                if morph.video().is_some_and(|v| v.clip.settings_key == *key) =>
            {
                key
            }
            _ => continue,
        };
        if apply_video_setting(&mut media_settings, settings_key, command.clone()) {
            continue;
        }
        let Some(MenuTarget::Billboard(MenuItem {
            image_id,
            path,
            point_key,
            primary_rev,
            ..
        })) = target.0.as_ref()
        else {
            continue;
        };
        match command {
            BillboardMenuCommand::SaveFrame => {
                // The frame on screen, not the clock's exact time, which
                // is usually part way to the next frame.
                let time_seconds = video_playback
                    .shown_frame_seek_seconds(*image_id)
                    .or_else(|| controls.clock(*image_id).map(|clock| clock.time_seconds()))
                    .unwrap_or(0.0);
                let info = probes.info(settings_key);
                let source = VideoSource {
                    location: info.map_or_else(
                        || MediaLocation::File(PathBuf::from(&**path)),
                        |info| info.video_location(Path::new(&**path)),
                    ),
                    video_stream_index: info
                        .and_then(|info| info.video.as_ref())
                        .map(|video| video.stream_index),
                    subtitles: info
                        .and_then(|info| media_settings.video(settings_key).subtitle_burn(info)),
                };
                save_frame(source, Path::new(&**path), time_seconds);
            }
            BillboardMenuCommand::RevealInFileBrowser => reveal_in_file_browser(path),
            BillboardMenuCommand::OpenInDefaultApp => open_in_default_app(path),
            BillboardMenuCommand::CopyPath => clipboard.copy(path),
            BillboardMenuCommand::CopyError(error) => clipboard.copy(&error),
            BillboardMenuCommand::RetryFile => {
                if let Some(loading) = loading.as_deref_mut() {
                    loading.broken.retry(*image_id);
                }
            }
            BillboardMenuCommand::Scenery(tool) => {
                if let Some(simulation) = simulation.as_deref_mut() {
                    if scene.image_points.iter().any(|p| {
                        p.image_id == *image_id
                            && p.primary_rev == *primary_rev
                            && p.point_key == *point_key
                            && p.path == *path
                    }) {
                        simulation.request(*image_id, tool);
                    }
                }
            }
            BillboardMenuCommand::UseAsMorphTarget => {
                let point = scene
                    .image_points
                    .iter()
                    .find(|point| point.image_id == *image_id && point.point_key == *point_key);
                morph.use_item(point);
            }
            BillboardMenuCommand::Download
            | BillboardMenuCommand::RevealDownload
            | BillboardMenuCommand::CopySourceAddress
            | BillboardMenuCommand::OpenLinkedPage => item_actions.handle_legacy_web(
                command,
                *image_id,
                point_key.as_deref(),
                settings_key,
                &mut clipboard,
            ),
            // Handled before a billboard was required.
            _ => {}
        }
    }
}

fn apply_video_setting(
    media_settings: &mut MediaSettings,
    settings_key: &Arc<str>,
    command: BillboardMenuCommand,
) -> bool {
    let shift_delay =
        |delay_ms: i32, step_ms: i32| (delay_ms + step_ms).clamp(-MAX_DELAY_MS, MAX_DELAY_MS);
    match command {
        BillboardMenuCommand::SetLooping(looping) => {
            media_settings.update(settings_key, |video| video.looping = looping);
        }
        BillboardMenuCommand::SetSpeed(speed) => {
            media_settings.update(settings_key, |video| video.speed = speed);
        }
        BillboardMenuCommand::SetAudioTrack(stream_index) => {
            media_settings.update(settings_key, |video| video.audio_track = Some(stream_index));
        }
        BillboardMenuCommand::ShiftAudioDelay(step_ms) => {
            media_settings.update(settings_key, |video| {
                video.audio_delay_ms = shift_delay(video.audio_delay_ms, step_ms);
            })
        }
        BillboardMenuCommand::ResetAudioDelay => {
            media_settings.update(settings_key, |video| video.audio_delay_ms = 0);
        }
        BillboardMenuCommand::SetSubtitles(choice) => {
            media_settings.update(settings_key, |video| video.subtitles = choice);
        }
        BillboardMenuCommand::ShiftSubtitleDelay(step_ms) => {
            media_settings.update(settings_key, |video| {
                video.subtitle_delay_ms = shift_delay(video.subtitle_delay_ms, step_ms);
            });
        }
        BillboardMenuCommand::ResetSubtitleDelay => {
            media_settings.update(settings_key, |video| video.subtitle_delay_ms = 0);
        }
        BillboardMenuCommand::ResetVideoSettings => {
            media_settings.update(settings_key, VideoFileSettings::reset_playback);
        }
        _ => return false,
    }
    true
}

/// Why the file `name` cannot be shown.
fn problem_section(problem: &FileProblem, name: &str) -> ContextMenuSection<BillboardMenuCommand> {
    let action = |label: &str, command| ContextMenuItem::Action {
        label: label.to_owned(),
        command,
    };
    let mut items = vec![ContextMenuItem::Note(problem.explanation.clone())];
    items.extend(problem.cause.as_ref().map(|cause| ContextMenuItem::Info {
        label: cause.clone(),
        value: String::new(),
    }));
    items.push(action(
        "Copy error",
        BillboardMenuCommand::CopyError(format!("{name}: {}", problem.full_text())),
    ));
    items.push(action("Try again", BillboardMenuCommand::RetryFile));
    ContextMenuSection {
        heading: Some("Failed".to_owned()),
        items,
    }
}

/// The menu of an image, or a file that cannot be shown, in file `path`.
/// `format` is what is known of a picture whose header is not.
fn image_menu_model(
    image_id: usize,
    path: &str,
    probe: Option<&MediaProbe>,
    format: Option<&str>,
) -> ContextMenuModel<BillboardMenuCommand> {
    let unknown = format.unwrap_or("Unknown");
    let row = |label: &str, value: &str| ContextMenuItem::Info {
        label: label.to_owned(),
        value: value.to_owned(),
    };
    // Always the same rows, so none moves under the pointer.
    let mut file_items = match probe {
        Some(MediaProbe::Pending) => {
            let reading = "Reading file...";
            vec![row("Picture", reading), row("Size", reading)]
        }
        Some(MediaProbe::Ready(info)) => {
            let unread = info.video.is_none().then(|| row("Picture", unknown));
            unread.into_iter().chain(file_details(info)).collect()
        }
        Some(MediaProbe::Failed) => vec![row("Picture", unknown), row("Size", "Unknown")],
        None => Vec::new(),
    };
    file_items.extend(file_actions());
    ContextMenuModel {
        title: file_name(path),
        sections: vec![
            folder_section(image_id),
            ContextMenuSection {
                heading: Some("File".to_owned()),
                items: file_items,
            },
        ],
    }
}

/// The menu of empty space, where a folder made from it stands at
/// `folder_center`, with undo and redo while there is something to undo or
/// redo.
fn space_menu_model(
    folder_center: Vec3,
    can_undo: bool,
    can_redo: bool,
    can_go_back: bool,
    discovery: bool,
) -> ContextMenuModel<BillboardMenuCommand> {
    let action = |label: &str, command: FolderCommand| ContextMenuItem::Action {
        label: label.to_owned(),
        command: BillboardMenuCommand::Folder(command),
    };
    let mut items = vec![action(
        "Create folder",
        FolderCommand::Create {
            center: folder_center,
        },
    )];
    if can_undo {
        items.push(action("Undo", FolderCommand::Undo));
    }
    if can_redo {
        items.push(action("Redo", FolderCommand::Redo));
    }
    if discovery {
        items.push(ContextMenuItem::Action {
            label: "Discover images…".into(),
            command: BillboardMenuCommand::Discover,
        });
    }
    if can_go_back {
        items.push(ContextMenuItem::Action {
            label: "Back to previous sources".to_owned(),
            command: BillboardMenuCommand::Action(ItemActionCommand::GoBack),
        });
    }
    ContextMenuModel {
        title: "Empty space".to_owned(),
        sections: vec![ContextMenuSection {
            heading: None,
            items,
        }],
    }
}

/// The menu of a folder, where folders show their tags unless they say
/// otherwise while `show_tags`.
fn folder_menu_model(
    folder: &Folder,
    show_tags: bool,
    scenery: Option<&ScenerySettings>,
    simulation: Option<&Simulation>,
) -> ContextMenuModel<BillboardMenuCommand> {
    let command = |label: &str, command: FolderCommand| ContextMenuItem::Action {
        label: label.to_owned(),
        command: BillboardMenuCommand::Folder(command),
    };
    let tag_label = |shown: Option<bool>| match shown {
        None if show_tags => "As all folders (shown)",
        None => "As all folders (hidden)",
        Some(true) => "Shown",
        Some(false) => "Hidden",
    };
    let tag = ContextMenuItem::Choice {
        label: "Tag".to_owned(),
        value: tag_label(folder.tag_override).to_owned(),
        options: [None, Some(true), Some(false)]
            .into_iter()
            .map(|shown| ContextMenuOption {
                label: tag_label(shown).to_owned(),
                selected: folder.tag_override == shown,
                command: Some(BillboardMenuCommand::Folder(FolderCommand::SetTagShown {
                    folder: folder.key.clone(),
                    shown,
                })),
            })
            .collect(),
    };
    let mut sections = vec![ContextMenuSection {
        heading: None,
        items: vec![
            command(
                "Rename folder",
                FolderCommand::Rename {
                    folder: folder.key.clone(),
                },
            ),
            command(
                "Move folder",
                FolderCommand::Move {
                    folder: folder.key.clone(),
                },
            ),
            command(
                "Delete folder",
                FolderCommand::Delete {
                    folder: folder.key.clone(),
                },
            ),
            tag,
        ],
    }];
    if let Some(scene) = scenery.filter(|s| s.enabled()) {
        let can_douse =
            simulation.is_none_or(|sim| sim.is_burning_folder(&folder.key) || sim.has_any_fire());
        let actions = [
            ("Ignite", SceneryTool::Ignite, true),
            ("Douse", SceneryTool::Douse, can_douse),
            ("Toss", SceneryTool::Toss, scene.physics),
            ("Ripple", SceneryTool::Ripple, scene.water),
        ];
        sections.push(ContextMenuSection {
            heading: Some("Scenery".to_owned()),
            items: actions
                .into_iter()
                .filter(|(_, _, on)| *on)
                .map(|(label, tool, _)| ContextMenuItem::Action {
                    label: label.to_owned(),
                    command: BillboardMenuCommand::Scenery(tool),
                })
                .collect(),
        });
    }
    ContextMenuModel {
        title: folder.name(),
        sections,
    }
}

fn folder_section(image_id: usize) -> ContextMenuSection<BillboardMenuCommand> {
    ContextMenuSection {
        heading: Some("Folder".to_owned()),
        items: vec![ContextMenuItem::Action {
            label: "Add to new folder".to_owned(),
            command: BillboardMenuCommand::Folder(FolderCommand::AddToNew { image_id }),
        }],
    }
}

/// What any billboard's file offers.
fn file_actions() -> impl Iterator<Item = ContextMenuItem<BillboardMenuCommand>> {
    [
        (
            "Show in file browser",
            BillboardMenuCommand::RevealInFileBrowser,
        ),
        (
            "Open in default app",
            BillboardMenuCommand::OpenInDefaultApp,
        ),
        ("Copy path", BillboardMenuCommand::CopyPath),
    ]
    .into_iter()
    .map(|(label, command)| ContextMenuItem::Action {
        label: label.to_owned(),
        command,
    })
}

fn morph_menu_model(
    video: &crate::image_morph::MorphPlayback,
    media: &MediaSettings,
) -> ContextMenuModel<BillboardMenuCommand> {
    let clip = &video.clip;
    let mut sections = playback_sections(Some(&clip.info), false, &media.video(&clip.settings_key));
    sections.push(reset_video_section());
    ContextMenuModel {
        title: file_name(&clip.path.to_string_lossy()),
        sections,
    }
}

fn playback_sections(
    info: Option<&MediaInfo>,
    reading: bool,
    settings: &VideoFileSettings,
) -> Vec<ContextMenuSection<BillboardMenuCommand>> {
    vec![
        ContextMenuSection {
            heading: Some("Playback".to_owned()),
            items: vec![
                ContextMenuItem::Toggle {
                    label: "Loop".to_owned(),
                    on: settings.looping,
                    command: BillboardMenuCommand::SetLooping(!settings.looping),
                },
                ContextMenuItem::Choice {
                    label: "Speed".to_owned(),
                    value: speed_label(settings.speed),
                    options: VIDEO_SPEEDS
                        .iter()
                        .map(|&speed| ContextMenuOption {
                            label: speed_label(speed),
                            selected: speed == settings.speed,
                            command: Some(BillboardMenuCommand::SetSpeed(speed)),
                        })
                        .collect(),
                },
            ],
        },
        ContextMenuSection {
            heading: Some("Audio".to_owned()),
            items: vec![
                track_item(reading, info.map(|info| audio_track_item(info, settings))),
                ContextMenuItem::Stepper {
                    label: "Delay".to_owned(),
                    value: delay_label(settings.audio_delay_ms),
                    decrease: BillboardMenuCommand::ShiftAudioDelay(-AUDIO_DELAY_STEP_MS),
                    increase: BillboardMenuCommand::ShiftAudioDelay(AUDIO_DELAY_STEP_MS),
                    reset: (settings.audio_delay_ms != 0)
                        .then_some(BillboardMenuCommand::ResetAudioDelay),
                },
            ],
        },
    ]
}

/// The menu of the video in file `path`.
fn video_menu_model(
    image_id: usize,
    path: &str,
    probe: Option<&MediaProbe>,
    settings: &VideoFileSettings,
) -> ContextMenuModel<BillboardMenuCommand> {
    let info = probe.and_then(MediaProbe::info);
    let reading = matches!(probe, None | Some(MediaProbe::Pending));
    let mut sections = playback_sections(info, reading, settings);
    sections.push(ContextMenuSection {
        heading: Some("Subtitles".to_owned()),
        items: vec![
            track_item(
                reading,
                info.map(|info| subtitle_track_item(info, settings)),
            ),
            ContextMenuItem::Stepper {
                label: "Delay".to_owned(),
                value: delay_label(settings.subtitle_delay_ms),
                decrease: BillboardMenuCommand::ShiftSubtitleDelay(-SUBTITLE_DELAY_STEP_MS),
                increase: BillboardMenuCommand::ShiftSubtitleDelay(SUBTITLE_DELAY_STEP_MS),
                reset: (settings.subtitle_delay_ms != 0)
                    .then_some(BillboardMenuCommand::ResetSubtitleDelay),
            },
        ],
    });
    let mut file_items = info.map(file_details).unwrap_or_default();
    if !path.is_empty() {
        file_items.push(ContextMenuItem::Action {
            label: "Save frame as PNG".to_owned(),
            command: BillboardMenuCommand::SaveFrame,
        });
        file_items.extend(file_actions());
    }
    sections.push(folder_section(image_id));
    if !file_items.is_empty() {
        sections.push(ContextMenuSection {
            heading: Some("File".to_owned()),
            items: file_items,
        });
    }
    sections.push(reset_video_section());
    ContextMenuModel {
        title: file_name(path),
        sections,
    }
}

fn reset_video_section() -> ContextMenuSection<BillboardMenuCommand> {
    ContextMenuSection {
        heading: None,
        items: vec![ContextMenuItem::Action {
            label: "Reset video settings".to_owned(),
            command: BillboardMenuCommand::ResetVideoSettings,
        }],
    }
}

/// A track choice once the file is probed; until then, or when it could not
/// be read, a note in its place.
fn track_item(
    reading: bool,
    item: Option<ContextMenuItem<BillboardMenuCommand>>,
) -> ContextMenuItem<BillboardMenuCommand> {
    item.unwrap_or_else(|| ContextMenuItem::Info {
        label: "Track".to_owned(),
        value: if reading {
            "Reading file...".to_owned()
        } else {
            "Unknown".to_owned()
        },
    })
}

fn audio_track_item(
    info: &MediaInfo,
    settings: &VideoFileSettings,
) -> ContextMenuItem<BillboardMenuCommand> {
    let Some(playing) = settings.audio_track(info) else {
        return ContextMenuItem::Info {
            label: "Track".to_owned(),
            value: "None in this file".to_owned(),
        };
    };
    ContextMenuItem::Choice {
        label: "Track".to_owned(),
        value: playing.label(),
        options: info
            .audio_tracks
            .iter()
            .map(|track| ContextMenuOption {
                label: track.label(),
                selected: track.stream_index == playing.stream_index,
                command: Some(BillboardMenuCommand::SetAudioTrack(track.stream_index)),
            })
            .collect(),
    }
}

fn subtitle_track_item(
    info: &MediaInfo,
    settings: &VideoFileSettings,
) -> ContextMenuItem<BillboardMenuCommand> {
    let shown_track = settings.subtitle_track(info);
    let shown = shown_track.map(|track| track.stream_index);
    let off = ContextMenuOption {
        label: "Off".to_owned(),
        selected: shown.is_none(),
        command: Some(BillboardMenuCommand::SetSubtitles(SubtitleChoice::Off)),
    };
    let tracks = info.subtitle_tracks.iter().map(|track| {
        if track.is_text_subtitle() {
            ContextMenuOption {
                label: track.label(),
                selected: shown == Some(track.stream_index),
                command: Some(BillboardMenuCommand::SetSubtitles(SubtitleChoice::Track(
                    track.stream_index,
                ))),
            }
        } else {
            ContextMenuOption {
                label: format!("{} (image subtitles, unsupported)", track.label()),
                selected: false,
                command: None,
            }
        }
    });
    ContextMenuItem::Choice {
        label: "Track".to_owned(),
        value: shown_track.map_or_else(|| "Off".to_owned(), |track| track.label()),
        options: std::iter::once(off).chain(tracks).collect(),
    }
}

fn file_details(info: &MediaInfo) -> Vec<ContextMenuItem<BillboardMenuCommand>> {
    let info_item = |label: &str, value: String| ContextMenuItem::Info {
        label: label.to_owned(),
        value,
    };
    let mut items = Vec::new();
    if let Some(video) = info.video.as_ref() {
        let rate = video
            .frame_rate
            .map_or_else(String::new, |fps| format!(", {} fps", trimmed(fps, 3)));
        items.push(info_item(
            "Picture",
            format!(
                "{}x{} {}{rate}",
                video.width,
                video.height,
                video.codec.to_uppercase()
            ),
        ));
    }
    if let Some(duration) = info.duration_seconds {
        items.push(info_item("Length", format_seconds_mmss(duration)));
    }
    if let Some(size) = info.size_bytes {
        items.push(info_item("Size", file_size_label(size)));
    }
    items
}

/// The last path component, splitting on both `/` and `\` so a path reported
/// by a server on another OS still shows its bare file name.
fn file_name(path: &str) -> String {
    path.trim_end_matches(['/', '\\'])
        .rsplit(['/', '\\'])
        .next()
        .filter(|name| !name.is_empty())
        .unwrap_or(path)
        .to_owned()
}

/// `1x`, `0.75x`.
fn speed_label(speed: f32) -> String {
    format!("{}x", trimmed(speed, 2))
}

/// `0 ms`, `+150 ms`, `-50 ms`.
fn delay_label(delay_ms: i32) -> String {
    if delay_ms == 0 {
        "0 ms".to_owned()
    } else {
        format!("{delay_ms:+} ms")
    }
}

/// `value` with at most `decimals` decimals and no trailing zeros.
fn trimmed(value: f32, decimals: usize) -> String {
    let fixed = format!("{value:.decimals$}");
    if fixed.contains('.') {
        fixed.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        fixed
    }
}

fn file_size_label(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["KB", "MB", "GB", "TB"];
    let mut size = bytes as f64;
    if size < 1024.0 {
        return format!("{bytes} B");
    }
    let mut unit = 0;
    size /= 1024.0;
    while size >= 1024.0 && unit + 1 < UNITS.len() {
        size /= 1024.0;
        unit += 1;
    }
    format!("{size:.1} {}", UNITS[unit])
}

/// Writes the frame at `time_seconds`, with the subtitles playback shows,
/// to the screenshot directory, off the main thread. The picture is named
/// after the file at `path`, which for a streamed video is its thumbnail.
fn save_frame(source: VideoSource, path: &Path, time_seconds: f32) {
    let Some(directory) = screenshot_directory() else {
        eprintln!("No pictures directory to save the frame to");
        return;
    };
    let stem = path.file_stem().map_or_else(
        || "frame".to_owned(),
        |stem| stem.to_string_lossy().into_owned(),
    );
    let output = directory.join(format!("{stem} {}.png", timestamp_label(time_seconds)));
    thread::spawn(move || {
        if let Err(error) = std::fs::create_dir_all(&directory) {
            eprintln!("Failed to create {}: {error}", directory.display());
            return;
        }
        let result = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-nostdin"])
            .args(still_frame_arguments(&source, time_seconds, &output))
            .output();
        match result {
            Ok(done) if done.status.success() => println!("Saved frame to {}", output.display()),
            Ok(done) => eprintln!(
                "Failed to save frame: {}",
                String::from_utf8_lossy(&done.stderr)
            ),
            Err(error) => eprintln!("Failed to start ffmpeg to save the frame: {error}"),
        }
    });
}

/// `12-34.567`, or `1-02-03.456` past an hour: sortable and valid in file
/// names.
fn timestamp_label(seconds: f32) -> String {
    let milliseconds = (seconds.max(0.0) * 1000.0).round() as u64;
    let (hours, minutes, seconds, millis) = (
        milliseconds / 3_600_000,
        milliseconds / 60_000 % 60,
        milliseconds / 1000 % 60,
        milliseconds % 1000,
    );
    if hours > 0 {
        format!("{hours}-{minutes:02}-{seconds:02}.{millis:03}")
    } else {
        format!("{minutes:02}-{seconds:02}.{millis:03}")
    }
}

/// The user's pictures directory, in a folder of the viewer's own.
fn screenshot_directory() -> Option<PathBuf> {
    dirs::picture_dir().map(|pictures| pictures.join(SCREENSHOT_DIRECTORY_NAME))
}

pub(crate) fn reveal_in_file_browser(path: &str) {
    #[cfg(target_os = "windows")]
    let result = {
        use std::os::windows::process::CommandExt;
        // Explorer parses its own command line: the path after `/select,`
        // must be quoted as-is, not as one quoted argument, and with
        // backslashes, or it opens the default folder instead.
        Command::new("explorer")
            .raw_arg(format!("/select,\"{}\"", path.replace('/', "\\")))
            .spawn()
    };
    #[cfg(target_os = "macos")]
    let result = Command::new("open").arg("-R").arg(path).spawn();
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let result = Command::new("xdg-open")
        .arg(Path::new(path).parent().unwrap_or(Path::new(path)))
        .spawn();
    if let Err(error) = result {
        eprintln!("Failed to show {path} in the file browser: {error}");
    }
}

pub(crate) fn open_in_default_app(path: &str) {
    #[cfg(target_os = "windows")]
    let result = {
        use std::os::windows::process::CommandExt;
        Command::new("explorer")
            .raw_arg(format!("\"{}\"", path.replace('/', "\\")))
            .spawn()
    };
    #[cfg(target_os = "macos")]
    let result = Command::new("open").arg(path).spawn();
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let result = Command::new("xdg-open").arg(path).spawn();
    if let Err(error) = result {
        eprintln!("Failed to open {path}: {error}");
    }
}

/// Opens `url`, which the caller has checked is an `http` or `https`
/// address, in the default browser.
pub(crate) fn open_url_in_browser(url: &str) {
    #[cfg(target_os = "windows")]
    let result = Command::new("rundll32")
        .arg("url.dll,FileProtocolHandler")
        .arg(url)
        .spawn();
    #[cfg(target_os = "macos")]
    let result = Command::new("open").arg(url).spawn();
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let result = Command::new("xdg-open").arg(url).spawn();
    if let Err(error) = result {
        eprintln!("Failed to open {url}: {error}");
    }
}

impl ClipboardHandle {
    pub(crate) fn copy(&mut self, text: &str) {
        let clipboard = match self.0.as_mut() {
            Some(clipboard) => clipboard,
            None => match arboard::Clipboard::new() {
                Ok(clipboard) => self.0.insert(clipboard),
                Err(error) => {
                    eprintln!("Failed to open the clipboard: {error}");
                    return;
                }
            },
        };
        if let Err(error) = clipboard.set_text(text) {
            eprintln!("Failed to copy to the clipboard: {error}");
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_web_point_without_a_key_has_the_legacy_menu_when_item_actions_are_absent() {
        let mut projection =
            crate::catalog_load::tests::test_snapshot(&[(1, [0.0; 3])], true).projection;
        let point = &mut projection.points[0];
        point.point_key = None;
        point.web = Some(spatial_api::WebMedia {
            source_url: "https://example.test/video".into(),
            streamed: true,
            links_to: Some("https://example.test/gallery".into()),
        });
        let item = MenuItem {
            image_id: point.image_id,
            point_key: None,
            primary_rev: 0,
            settings_key: point.path.as_str().into(),
            path: point.path.as_str().into(),
            is_video: false,
        };
        for supported in [false, true] {
            let model = billboard_menu_model(
                &item,
                &MediaProbes::default(),
                &MediaSettings::in_memory(),
                &ItemActions::new(supported),
                &projection,
                None,
                supported,
                None,
                None,
                None,
            );
            let offers_morph = model.sections.iter().any(|section| {
                section.items.iter().any(|item| {
                    matches!(
                        item,
                        ContextMenuItem::Action {
                            command: BillboardMenuCommand::UseAsMorphTarget,
                            ..
                        }
                    )
                })
            });
            assert_eq!(offers_morph, supported);
            let web = model
                .sections
                .iter()
                .find(|section| section.heading.as_deref() == Some("Web"));
            if supported {
                assert!(web.is_none());
                continue;
            }
            let items = &web.unwrap().items;
            for (wanted, expected) in [
                ("Download video", BillboardMenuCommand::Download),
                (
                    "Copy source address",
                    BillboardMenuCommand::CopySourceAddress,
                ),
                ("Open linked page", BillboardMenuCommand::OpenLinkedPage),
            ] {
                assert!(items.iter().any(|item| matches!(item,
                    ContextMenuItem::Action { label, command } if label == wanted && command == &expected
                )));
            }
        }
    }

    use std::sync::Arc;

    use super::*;
    use crate::media_probe::{MediaTrack, VideoStreamInfo};

    fn track(stream_index: usize, kind_index: usize, codec: &str, default: bool) -> MediaTrack {
        MediaTrack {
            stream_index,
            kind_index,
            codec: codec.to_owned(),
            language: Some("eng".to_owned()),
            title: Some(format!("Track {stream_index}")),
            default,
        }
    }

    fn probe() -> MediaProbe {
        MediaProbe::Ready(Arc::new(MediaInfo {
            video: Some(VideoStreamInfo {
                stream_index: 0,
                codec: "hevc".to_owned(),
                width: 1920,
                height: 1080,
                frame_rate: Some(24000.0 / 1001.0),
                opaque: true,
            }),
            audio_tracks: vec![track(1, 0, "aac", true), track(2, 1, "ac3", false)],
            subtitle_tracks: vec![
                track(3, 0, "ass", true),
                track(4, 1, "hdmv_pgs_subtitle", false),
            ],
            duration_seconds: Some(1441.5),
            size_bytes: Some(851_673_088),
            start_seconds: 0.0,
            playback: None,
        }))
    }

    fn section<'model>(
        model: &'model ContextMenuModel<BillboardMenuCommand>,
        heading: &str,
    ) -> &'model [ContextMenuItem<BillboardMenuCommand>] {
        &model
            .sections
            .iter()
            .find(|section| section.heading.as_deref() == Some(heading))
            .expect("section present")
            .items
    }

    #[test]
    fn the_menu_marks_what_plays_and_dims_what_cannot() {
        let model = video_menu_model(
            0,
            r"E:\a\ep.mkv",
            Some(&probe()),
            &VideoFileSettings::default(),
        );
        assert_eq!(model.title, "ep.mkv");
        let ContextMenuItem::Choice { options, .. } = &section(&model, "Audio")[0] else {
            panic!("audio track is a choice");
        };
        assert!(options[0].selected && !options[1].selected);

        let ContextMenuItem::Choice { value, options, .. } = &section(&model, "Subtitles")[0]
        else {
            panic!("subtitle track is a choice");
        };
        assert_eq!(value, "English (Track 3)");
        assert_eq!(options.len(), 3);
        assert!(!options[0].selected, "Off is not what shows");
        assert!(options[1].selected);
        assert_eq!(options[2].command, None);
    }

    #[test]
    fn until_the_file_is_read_tracks_show_a_note() {
        let model = video_menu_model(
            0,
            "ep.mkv",
            Some(&MediaProbe::Pending),
            &VideoFileSettings::default(),
        );
        assert!(matches!(
            &section(&model, "Audio")[0],
            ContextMenuItem::Info { value, .. } if value == "Reading file..."
        ));
    }

    #[test]
    fn a_file_without_sound_says_so_instead_of_an_empty_choice() {
        let MediaProbe::Ready(info) = probe() else {
            unreachable!()
        };
        let silent = MediaProbe::Ready(Arc::new(MediaInfo {
            audio_tracks: Vec::new(),
            ..(*info).clone()
        }));
        let model = video_menu_model(0, "ep.mkv", Some(&silent), &VideoFileSettings::default());
        assert!(matches!(
            &section(&model, "Audio")[0],
            ContextMenuItem::Info { value, .. } if value == "None in this file"
        ));
    }

    #[test]
    fn a_delay_offers_its_reset_only_once_moved() {
        let mut settings = VideoFileSettings::default();
        let delay_reset = |settings: &VideoFileSettings| {
            let model = video_menu_model(0, "ep.mkv", Some(&probe()), settings);
            match &section(&model, "Audio")[1] {
                ContextMenuItem::Stepper { value, reset, .. } => (value.clone(), reset.clone()),
                _ => panic!("delay is a stepper"),
            }
        };
        assert_eq!(delay_reset(&settings), ("0 ms".to_owned(), None));
        settings.audio_delay_ms = -150;
        assert_eq!(
            delay_reset(&settings),
            (
                "-150 ms".to_owned(),
                Some(BillboardMenuCommand::ResetAudioDelay)
            )
        );
    }

    #[test]
    fn labels_read_naturally() {
        assert_eq!(speed_label(1.0), "1x");
        assert_eq!(speed_label(0.75), "0.75x");
        assert_eq!(delay_label(150), "+150 ms");
        assert_eq!(file_size_label(851_673_088), "812.2 MB");
        assert_eq!(file_size_label(512), "512 B");
        assert_eq!(timestamp_label(754.5), "12-34.500");
        assert_eq!(timestamp_label(3723.456), "1-02-03.456");
        assert_eq!(trimmed(23.976_025, 3), "23.976");
    }

    #[test]
    fn right_click_menu_yields_to_plugin_surfaces_and_live_windows() {
        assert!(!right_click_blocked_by_surface(&UiInputCapture::default()));
        assert!(right_click_blocked_by_surface(&UiInputCapture {
            pointer_over_ui: true,
            ..default()
        }));
        assert!(right_click_blocked_by_surface(&UiInputCapture {
            menu_open: true,
            ..default()
        }));
        assert!(right_click_blocked_by_surface(&UiInputCapture {
            context_menu_open: true,
            ..default()
        }));
        assert!(right_click_blocked_by_surface(&UiInputCapture {
            pointer_over_plugin_surface: true,
            ..default()
        }));
        assert!(right_click_blocked_by_surface(&UiInputCapture {
            pointer_over_live_window: true,
            ..default()
        }));
        assert!(right_click_blocked_by_surface(&UiInputCapture {
            pointer_over_live_window_bar: true,
            ..default()
        }));
        assert!(right_click_blocked_by_surface(&UiInputCapture {
            pointer_over_discover_bar: true,
            ..default()
        }));
    }

    #[test]
    fn refresh_billboard_menu_stays_open_for_tier0_only_billboard_and_closes_on_revision_change() {
        let mut app = App::new();
        let point = crate::image_loading::BillboardPoint {
            image_id: 7,
            point_key: Some("k7".into()),
            status: spatial_api::PointStatus::Ready,
            path: "photo.png".into(),
            display_face_path: Some("photo.png".into()),
            position: Vec3::new(0.0, 0.0, -5.0),
            metric_position: None,
            scale: 1.0,
            score: None,
            is_query: false,
            semantic_target_eligible: false,
            is_video: false,
            duration_seconds: None,
            source_size: Some(UVec2::splat(512)),
            coordinate_labels: [None, None, None],
            media_rev: 1,
            primary_rev: 1,
            tile: None,
        };
        let mut atlas = crate::base_atlas::BaseBillboardAtlas::default();
        let mut bridge = crate::base_atlas::BaseAtlasRenderBridge::default();
        let mut tiers = crate::tier_classifier::BillboardTierStore::default();
        tiers.rebuild_for_points(std::slice::from_ref(&point), false, |_| 4 * 1024 * 1024);
        let mut meshes = Assets::<Mesh>::default();
        let images = Assets::<Image>::default();
        let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
        let mut materials = Assets::<crate::base_atlas::BaseBillboardMaterial>::default();
        {
            let mut commands = app.world_mut().commands();
            atlas.rebuild_for_points(
                &mut commands,
                &mut meshes,
                &images,
                &buffers,
                &mut materials,
                &mut bridge,
                std::slice::from_ref(&point),
                4.0,
                64 * 1024 * 1024,
                false,
                &mut tiers,
            );
        }
        let img = image::RgbaImage::from_pixel(16, 16, image::Rgba([200, 100, 50, 255]));
        let tile = crate::media_decode::encode_base_tile_from_rgba(
            img.as_raw(),
            16,
            16,
            UVec2::splat(512),
            true,
        );
        atlas.install_tile(7, tile, &mut bridge, None, Vec3::ZERO, &mut tiers);

        let mut menu = ContextMenu::<BillboardMenuCommand>::default();
        menu.open(
            Vec2::ZERO,
            ContextMenuModel {
                title: "photo.png".to_owned(),
                sections: Vec::new(),
            },
        );
        app.insert_resource(PauseMenuState::default())
            .insert_resource(ExplorerScene {
                projection: Default::default(),
                bounds: spatial_geometry::bounds_of([point.position]),
                image_points: vec![point],
                client: crate::SpatialApiClient::new("http://127.0.0.1:0".to_owned()),
                projection_limit: 100,
                folders: crate::folders::FolderScene::default(),
                folder_generation: 0,
                catalog_generation: 0,
                texture_budget_mib: 512,
                image_concurrency: 2,
                max_texture_side: 0,
                billboard_world_size: 4.0,
                camera_speed: 10.0,
                navigation_reference_distance: 10.0,
                initial_view_distance: 10.0,
                axis_labels: ["X".into(), "Y".into(), "Z".into()],
                debug_probe_billboard: false,
            })
            .insert_resource(MediaProbes::default())
            .insert_resource(MediaSettings::in_memory())
            .insert_resource(ItemActions::new(false))
            .init_resource::<ImageMorph>()
            .insert_resource(atlas)
            .insert_resource(BillboardMenuTarget(Some(MenuTarget::Billboard(MenuItem {
                image_id: 7,
                point_key: Some("k7".into()),
                primary_rev: 1,
                settings_key: "k7".into(),
                path: "photo.png".into(),
                is_video: false,
            }))))
            .insert_resource(menu)
            .add_systems(Update, refresh_billboard_menu);

        // Tier-0-only image (no MediaBillboard entity) must keep its context menu open.
        app.update();
        assert!(
            app.world()
                .resource::<ContextMenu<BillboardMenuCommand>>()
                .is_open(),
            "right-click menu must stay open on Tier-0-only billboards"
        );

        // Once primary_rev changes under the open menu, refresh closes it.
        app.world_mut().resource_mut::<ExplorerScene>().image_points[0].primary_rev = 2;
        app.update();
        assert!(
            !app.world()
                .resource::<ContextMenu<BillboardMenuCommand>>()
                .is_open(),
            "right-click menu must close when primary_rev changes"
        );
    }

    #[test]
    fn foreground_placeable_blocks_right_click_menu_for_billboard_behind_it() {
        use crate::image_loading::BillboardSurfaceAssets;
        use crate::manual_spacing::Placeable;
        use bevy::camera::RenderTargetInfo;
        use bevy::window::WindowResolution;

        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_message::<WorldRightClick>()
            .init_resource::<UiInputCapture>()
            .init_resource::<RenderResolutionSettings>()
            .insert_resource(crate::tests::test_scene())
            .init_resource::<FolderHandles>()
            .init_resource::<ArrangementHistory>()
            .init_resource::<FolderControls>()
            .init_resource::<MediaProbes>()
            .insert_resource(MediaSettings::in_memory())
            .insert_resource(ItemActions::new(false))
            .init_resource::<ImageMorph>()
            .init_resource::<BillboardMenuTarget>()
            .init_resource::<ContextMenu<BillboardMenuCommand>>()
            .add_systems(Update, open_billboard_menu);

        let mut window = Window {
            resolution: WindowResolution::new(800, 600),
            ..default()
        };
        window.set_cursor_position(Some(Vec2::new(400.0, 300.0)));
        app.world_mut().spawn((window, PrimaryWindow));
        let camera_pose = Transform::from_xyz(0.0, 0.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y);
        let projection = Projection::Perspective(PerspectiveProjection::default());
        let mut camera_component = Camera::default();
        camera_component.computed.target_info = Some(RenderTargetInfo {
            physical_size: UVec2::new(800, 600),
            scale_factor: 1.0,
        });
        camera_component.computed.clip_from_view = projection.get_clip_from_view();
        app.world_mut().spawn((
            camera_component,
            projection,
            camera_pose,
            GlobalTransform::from(camera_pose),
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.002,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            },
        ));

        // Catalog billboard behind at z = 0.
        let bg_pose = Transform::from_xyz(0.0, 0.0, 0.0);
        app.world_mut().spawn((
            MediaBillboard {
                image_id: 1,
                point_key: None,
                primary_rev: 0,
                settings_key: Arc::from("bg.png"),
                path: Arc::from("bg.png"),
                is_video: false,
                duration_seconds: None,
                source_size: Some(UVec2::splat(256)),
                texture_side: 256,
                surface_assets: BillboardSurfaceAssets {
                    entity: None,
                    texture_handle: None,
                    material_handle: None,
                },
            },
            bg_pose,
            GlobalTransform::from(bg_pose),
            Visibility::Visible,
        ));

        // Popped-out Discover card surface in front at z = 4.
        let card_pose = Transform::from_xyz(0.0, 0.0, 4.0).with_scale(Vec3::new(4.68, 4.68, 1.0));
        let card = app
            .world_mut()
            .spawn((
                DiscoverCardSurface,
                card_pose,
                GlobalTransform::from(card_pose),
                InheritedVisibility::VISIBLE,
            ))
            .id();

        app.world_mut().write_message(WorldRightClick);
        app.update();
        assert!(
            !app.world()
                .resource::<ContextMenu<BillboardMenuCommand>>()
                .is_open(),
            "right-clicking a foreground popped-out card must not open a hidden background menu"
        );

        // Once the foreground card is gone, an unrelated Placeable whose
        // aggregate bounds include empty space beside a narrow drag bar must
        // NOT block right-clicking the visible billboard behind it.
        app.world_mut().despawn(card);
        let composite_bounds = Rect::from_center_size(Vec2::ZERO, Vec2::splat(6.0));
        let narrow_bar = Rect::from_center_size(Vec2::new(0.0, -2.5), Vec2::new(1.0, 0.2));
        let composite_pose = Transform::from_xyz(0.0, 0.0, 4.0);
        app.world_mut().spawn((
            Placeable {
                grab: narrow_bar,
                bounds: composite_bounds,
            },
            composite_pose,
            GlobalTransform::from(composite_pose),
            InheritedVisibility::VISIBLE,
        ));
        app.world_mut().write_message(WorldRightClick);
        app.update();
        assert!(
            app.world()
                .resource::<ContextMenu<BillboardMenuCommand>>()
                .is_open(),
            "empty space inside a composite Placeable's aggregate bounds must not block right-click"
        );
    }

    #[test]
    fn billboard_menu_opening_2d_discover_sets_modal_capture_before_camera_flight() {
        for command in [
            BillboardMenuCommand::Discover,
            BillboardMenuCommand::FindSimilar,
        ] {
            let mut app = App::new();
            app.add_plugins(MinimalPlugins)
                .add_message::<FolderCommand>()
                .add_message::<WorldRightClick>()
                .init_resource::<ButtonInput<KeyCode>>()
                .init_resource::<ButtonInput<MouseButton>>()
                .init_resource::<spatial_viewer_ui::ControlBindings>()
                .init_resource::<spatial_viewer_ui::ControlInputState>()
                .init_resource::<spatial_viewer_ui::TypingFocus>()
                .init_resource::<spatial_viewer_ui::AnimationSettings>()
                .init_resource::<spatial_viewer_ui::PauseMenuState>()
                .insert_resource(spatial_viewer_ui::DiscoverInWorld {
                    enabled: false,
                    ..default()
                })
                .init_resource::<UiInputCapture>()
                .init_resource::<crate::RightDragCursorState>()
                .insert_resource(spatial_viewer_ui::NavigationSettings::new(20.0, 20.0))
                .init_resource::<spatial_viewer_ui::AxisGizmoState>()
                .init_resource::<crate::manual_spacing::SelectionState>()
                .init_resource::<VideoControlsState>()
                .init_resource::<VideoPlaybackState>()
                .init_resource::<MediaProbes>()
                .insert_resource(MediaSettings::in_memory())
                .insert_resource(ItemActions::new(false))
                .init_resource::<spatial_viewer_ui::StartMenuState>()
                .init_resource::<spatial_viewer_ui::DownloadSettings>()
                .insert_resource(crate::tests::test_scene())
                .init_non_send_resource::<ClipboardHandle>()
                .insert_resource(BillboardMenuTarget(Some(MenuTarget::Billboard(MenuItem {
                    image_id: 1,
                    point_key: Some(Arc::from("seed.png")),
                    primary_rev: 0,
                    settings_key: Arc::from("seed.png"),
                    path: Arc::from("seed.png"),
                    is_video: false,
                }))))
                .init_resource::<ContextMenu<BillboardMenuCommand>>()
                .init_resource::<ImageMorph>()
                .init_resource::<crate::fit_view::CameraFlight>()
                .insert_resource({
                    let mut panel = spatial_viewer_ui::discovery_panel::Panel::default();
                    panel.offer.crawlers.push(spatial_api::CrawlerOffer {
                        generation: (1, 1),
                        plugin_id: "gallery".into(),
                        label: "Photos".into(),
                    });
                    panel.offer.semantic_target = true;
                    panel
                })
                .add_systems(
                    Update,
                    (
                        apply_billboard_menu_commands,
                        crate::fly_camera_controls,
                        crate::fit_view::fly_camera_to_fit,
                    )
                        .chain(),
                );

            let start_pose = Transform::from_xyz(0.0, 0.0, 10.0);
            let camera_entity = app
                .world_mut()
                .spawn((
                    start_pose,
                    FlyCamera {
                        yaw: 0.0,
                        pitch: 0.0,
                        sensitivity: 0.01,
                        velocity: Vec3::ZERO,
                        velocity_response: 6.5,
                    },
                ))
                .id();
            app.world_mut()
                .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
                    std::time::Duration::from_millis(50),
                ));
            // Warm up one tick with no active flight, then start a flight and open 2D Discover
            // on the very same frame.
            app.update();
            {
                let mut flight = app
                    .world_mut()
                    .resource_mut::<crate::fit_view::CameraFlight>();
                crate::fit_view::fly_to_pose(
                    &mut flight,
                    &start_pose,
                    Vec3::new(0.0, 0.0, -20.0),
                    Quat::IDENTITY,
                );
            }
            app.world_mut()
                .resource_mut::<ContextMenu<BillboardMenuCommand>>()
                .activate(command.clone(), true);

            app.update();

            assert!(
                app.world()
                    .resource::<spatial_viewer_ui::PauseMenuState>()
                    .discovering(),
                "{command:?} must open Discover"
            );
            assert!(
                app.world().resource::<UiInputCapture>().menu_open,
                "{command:?} opening 2D Discover must set UiInputCapture::menu_open immediately"
            );
            assert_eq!(
                app.world()
                    .get::<Transform>(camera_entity)
                    .unwrap()
                    .translation,
                start_pose.translation,
                "{command:?} opening 2D Discover must halt active camera flight on the opening frame"
            );
        }
    }
}

#[test]
fn discovery_space_entry_is_gated() {
    for ready in [false, true] {
        let menu = space_menu_model(Vec3::ZERO, false, false, false, ready);
        assert_eq!(
            menu.sections
                .iter()
                .flat_map(|s| &s.items)
                .any(|item| matches!(
                    item,
                    ContextMenuItem::Action {
                        command: BillboardMenuCommand::Discover,
                        ..
                    }
                )),
            ready
        );
    }
}

#[test]
fn discovery_target_menu_requires_all_three_gates() {
    let mut projection =
        crate::catalog_load::tests::test_snapshot(&[(1, [0.; 3])], true).projection;
    let path = Arc::<str>::from("seed.png");
    let item = MenuItem {
        image_id: 1,
        point_key: projection.points[0].point_key.as_deref().map(Arc::from),
        primary_rev: 0,
        settings_key: path.clone(),
        path,
        is_video: false,
    };
    for mask in 0..8 {
        let mut panel = spatial_viewer_ui::discovery_panel::Panel::default();
        if mask & 1 != 0 {
            panel.offer.crawlers.push(spatial_api::CrawlerOffer {
                generation: (1, 1),
                plugin_id: "gallery".into(),
                label: "Photos".into(),
            });
        }
        panel.offer.semantic_target = mask & 2 != 0;
        projection.points[0].semantic_target_eligible = mask & 4 != 0;
        let model = billboard_menu_model(
            &item,
            &MediaProbes::default(),
            &MediaSettings::in_memory(),
            &ItemActions::new(false),
            &projection,
            Some(&panel),
            false,
            None,
            None,
            None,
        );
        assert_eq!(model.sections.iter().flat_map(|s|&s.items).any(|i|matches!(i,ContextMenuItem::Action{label,command:BillboardMenuCommand::FindSimilar} if label=="Find similar images…")),mask==7);
    }
}

#[test]
fn an_image_menu_shows_its_details_as_a_video_menu_does_and_why_it_is_broken() {
    use crate::ffmpeg_pipe::test_support::TempDirGuard;
    bevy::tasks::AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
    let folder = TempDirGuard::new("image_details");
    let info_rows = |path: &Path, problem: Option<&FileProblem>| {
        let path: Arc<str> = path.to_string_lossy().into();
        let mut projection =
            crate::catalog_load::tests::test_snapshot(&[(1, [0.; 3])], true).projection;
        projection.points[0].path = path.to_string();
        let item = MenuItem {
            image_id: 1,
            point_key: None,
            primary_rev: 0,
            settings_key: path.clone(),
            path: path.clone(),
            is_video: false,
        };
        let mut probes = MediaProbes::default();
        let rows = |probes: &MediaProbes| {
            let model = billboard_menu_model(
                &item,
                probes,
                &MediaSettings::in_memory(),
                &ItemActions::new(false),
                &projection,
                None,
                false,
                None,
                None,
                problem,
            );
            let items = model.sections.into_iter().flat_map(|section| section.items);
            items
                .filter_map(|item| match item {
                    ContextMenuItem::Note(text) => Some((text, "note".to_owned())),
                    ContextMenuItem::Info { label, value } => Some((label, value)),
                    ContextMenuItem::Action { label, command } => {
                        let copied = match command {
                            BillboardMenuCommand::CopyError(error) => error,
                            BillboardMenuCommand::RetryFile => String::new(),
                            _ => return None,
                        };
                        Some((label, copied))
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        probes.request_image(&path);
        let reading = rows(&probes);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while matches!(probes.image(&path), Some(MediaProbe::Pending)) {
            assert!(std::time::Instant::now() < deadline);
            thread::sleep(std::time::Duration::from_millis(1));
            probes.receive();
        }
        let known = rows(&probes);
        let labels = |rows: &[(String, String)]| {
            let labels: Vec<_> = rows.iter().map(|(label, _)| label.clone()).collect();
            labels
        };
        assert_eq!(labels(&reading), labels(&known), "no row moves");
        known
    };
    let row = |label: &str, value: &str| (label.to_owned(), value.to_owned());

    let picture = folder.path().join("picture.webp");
    // The header decides, not the name.
    image::RgbImage::new(40, 30)
        .save_with_format(&picture, image::ImageFormat::Bmp)
        .unwrap();
    assert_eq!(
        info_rows(&picture, None),
        [row("Picture", "40x30 BMP"), row("Size", "3.6 KB")]
    );

    let broken = folder.path().join("broken.png");
    std::fs::write(&broken, b"not a picture").unwrap();
    let error = crate::media_decode::open_image_dynamic(&broken).unwrap_err();
    let problem = FileProblem::new(&error, &broken, crate::broken_files::FileRole::Image);
    let explanation = "The image is damaged or incomplete, so it can't be opened.";
    let cause = "Invalid PNG signature";
    assert_eq!(
        info_rows(&broken, Some(&problem)),
        [
            row(explanation, "note"),
            row(cause, ""),
            row(
                "Copy error",
                &format!("broken.png: {explanation} (Format error decoding Png: {cause}.)")
            ),
            row("Try again", ""),
            row("Picture", "Unknown"),
            row("Size", "13 B"),
        ]
    );

    // The type the explanation names is not unknown below it.
    let moving = folder.path().join("moving.gif");
    std::fs::write(&moving, b"GIF89a\x01\0\x01\0\0\0\0;").unwrap();
    let error = crate::media_decode::open_image_dynamic(&moving).unwrap_err();
    let problem = FileProblem::new(&error, &moving, crate::broken_files::FileRole::Image);
    let rows = info_rows(&moving, Some(&problem));
    assert!(rows[0].0.contains("GIF"));
    assert_eq!(
        rows[rows.len() - 2..],
        [row("Picture", "GIF"), row("Size", "14 B")]
    );
}
