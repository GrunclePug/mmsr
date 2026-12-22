//! Search: finds the images and folders whose name holds the query, selects
//! the ones the scene shows, and steps the view from one match to the next or
//! the one before, opening the folders a match is hidden in on the way.
//!
//! A folder of the scene is a match of its own: stepping to it selects it and
//! fits its cube to the view, closed or open as it is. A folder on disk has no
//! cube, so its name matches the images in it instead.

use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::path::Path;
use std::sync::Arc;

use bevy::prelude::*;
use spatial_api::ProjectionPage;
use spatial_viewer_ui::{SearchControls, SearchRequest, StartMenuState};

use crate::fit_view::{billboard_view_corners, fly_to_fit, folder_corners, CameraFlight};
use crate::folders::{FolderKey, FolderScene, FolderViewState};
use crate::image_morph::ImageMorph;
use crate::manual_spacing::SelectionState;
use crate::sources_store::local_roots;
use crate::{ExplorerScene, FlyCamera};

/// Something whose name holds the query.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Match {
    Folder(FolderKey),
    Image {
        id: usize,
        /// The folder on disk whose name it is, when the file's own is not.
        in_folder: Option<Arc<str>>,
    },
}

#[derive(Resource, Default)]
pub(crate) struct SearchState {
    /// The matches, in the order they are stepped through, and the query and
    /// layout they were found for.
    matches: Vec<Match>,
    found_for: Option<(String, u64)>,
    /// The match last stepped to. When it is gone, the one after it stands
    /// in its place.
    at: Option<usize>,
    at_is_gone: bool,
    /// The match the view flies to once the scene shows it.
    pending: Option<Match>,
}

impl SearchState {
    /// Takes `matches` for the same query, keeping its place among them.
    fn refresh(&mut self, matches: Vec<Match>) {
        if let Some(at) = self.at.filter(|_| !self.at_is_gone) {
            let kept = matches.iter().position(|found| *found == self.matches[at]);
            self.at = Some(kept.unwrap_or(at));
            self.at_is_gone = kept.is_none();
        }
        // Past the end stands for the first one.
        self.at = self.at.map(|at| at.min(matches.len()));
        self.matches = matches;
    }

    fn current(&self) -> Option<usize> {
        self.at.filter(|_| !self.at_is_gone)
    }

    /// The folder on disk the current match was found by.
    fn current_folder(&self) -> Option<&str> {
        match &self.matches[self.current()?] {
            Match::Image { in_folder, .. } => in_folder.as_deref(),
            Match::Folder(_) => None,
        }
    }

    /// Goes to the next match or the one before, round from either end.
    fn step(&mut self, back: bool) {
        let count = self.matches.len();
        if count == 0 {
            return;
        }
        let to = match (self.at, back) {
            (Some(at), false) => at + usize::from(!self.at_is_gone),
            (None, false) => 0,
            (at, true) => at.unwrap_or(0).min(count) + count - 1,
        } % count;
        self.at = Some(to);
        self.at_is_gone = false;
        self.pending = Some(self.matches[to].clone());
    }
}

/// The names of the folders the file at `path` is in on disk, below the source
/// it was loaded from. With several sources, the source's own name tells them
/// apart. Outside every source, only the folder that holds the file.
fn disk_folders<'a>(path: &'a Path, roots: &[String]) -> Vec<&'a str> {
    let Some(parent) = path.parent() else {
        return Vec::new();
    };
    let below = roots.iter().map(Path::new).find_map(|root| {
        let base = match root.parent() {
            Some(above) if roots.len() > 1 => above,
            _ => root,
        };
        path.starts_with(root)
            .then(|| parent.strip_prefix(base).ok())
            .flatten()
    });
    match below {
        Some(below) => below.iter().filter_map(|name| name.to_str()).collect(),
        None => parent
            .file_name()
            .and_then(|name| name.to_str())
            .into_iter()
            .collect(),
    }
}

/// What has `query` in its name, ignoring case: the folders of the scene,
/// then the images with it in their file name, then those with it in the name
/// of a folder they are in on disk, each in name order. Nothing matches an
/// empty query.
fn find_matches(
    projection: &ProjectionPage,
    folders: &FolderScene,
    roots: &[String],
    query: &str,
) -> Vec<Match> {
    let needle = query.trim().to_lowercase();
    if needle.is_empty() {
        return Vec::new();
    }
    let mut named: Vec<(String, &FolderKey)> = folders
        .folders
        .iter()
        .map(|folder| (folder.name().to_lowercase(), &folder.key))
        .filter(|(name, _)| name.contains(&needle))
        .collect();
    named.sort();
    // Images share few folders, so each folder is looked at once.
    let mut directories: HashMap<&OsStr, Option<Arc<str>>> = HashMap::new();
    let mut images: Vec<(bool, String, usize, Option<Arc<str>>)> = projection
        .points
        .iter()
        .filter_map(|point| {
            let path = Path::new(&point.path);
            let name = path.file_name()?.to_string_lossy().to_lowercase();
            if name.contains(&needle) {
                return Some((false, name, point.image_id, None));
            }
            // A page's files are kept in the cache, in folders nobody named.
            if point.web.is_some() {
                return None;
            }
            let found = directories
                .entry(path.parent()?.as_os_str())
                .or_insert_with(|| {
                    disk_folders(path, roots)
                        .into_iter()
                        .rfind(|folder| folder.to_lowercase().contains(&needle))
                        .map(Arc::from)
                });
            let in_folder = Some(found.clone()?);
            Some((true, point.path.to_lowercase(), point.image_id, in_folder))
        })
        .collect();
    images.sort();
    named
        .into_iter()
        .map(|(_, key)| Match::Folder(key.clone()))
        .chain(
            images
                .into_iter()
                .map(|(_, _, id, in_folder)| Match::Image { id, in_folder }),
        )
        .collect()
}

/// Keeps the search pill's counts current and carries out its buttons.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_search(
    real_time: Res<Time<Real>>,
    mut controls: ResMut<SearchControls>,
    mut state: ResMut<SearchState>,
    scene: Res<ExplorerScene>,
    start_menu: Res<StartMenuState>,
    morph: Res<ImageMorph>,
    mut selection: ResMut<SelectionState>,
    mut folder_view: ResMut<FolderViewState>,
    mut flight: ResMut<CameraFlight>,
    camera: Query<(&Transform, &Projection), With<FlyCamera>>,
) {
    let found_for = (controls.query().to_owned(), scene.folder_generation);
    // Full size in the scene, so neither hidden nor a closed folder's
    // preview.
    let shown: HashSet<usize> = scene
        .image_points
        .iter()
        .filter(|point| point.scale >= 1.0)
        .map(|point| point.image_id)
        .collect();
    let is_shown = |found: &&Match| match found {
        Match::Folder(key) => scene.folders.get(key).is_some_and(|folder| folder.visible),
        Match::Image { id, .. } => shown.contains(id),
    };
    if state.found_for.as_ref() != Some(&found_for) {
        if state
            .found_for
            .as_ref()
            .is_none_or(|(query, _)| *query != found_for.0)
        {
            state.at = None;
            state.at_is_gone = false;
        }
        let matches = find_matches(
            &scene.projection,
            &scene.folders,
            &local_roots(&start_menu.sources),
            &found_for.0,
        );
        state.refresh(matches);
        state.found_for = Some(found_for);
        let shown_count = state.matches.iter().filter(is_shown).count();
        if controls.match_count != state.matches.len() || controls.shown_count != shown_count {
            controls.match_count = state.matches.len();
            controls.shown_count = shown_count;
        }
    }

    match controls.bypass_change_detection().take_request() {
        Some(SearchRequest::SelectShown) => {
            let (mut images, mut folders) = (Vec::new(), Vec::new());
            for found in state.matches.iter().filter(is_shown) {
                match found {
                    Match::Folder(key) => folders.push(key.clone()),
                    Match::Image { id, .. } => images.push(*id),
                }
            }
            selection.select_only(images, folders, []);
        }
        Some(SearchRequest::Next) => state.step(false),
        Some(SearchRequest::Previous) => state.step(true),
        None => {}
    }
    if controls.current != state.current() {
        controls.current = state.current();
    }
    if controls.current_folder.as_deref() != state.current_folder() {
        controls.current_folder = state.current_folder().map(str::to_owned);
    }

    let Some(found) = state.pending.clone() else {
        return;
    };
    if !state.matches.contains(&found) {
        // Gone from the scene, or no longer a match.
        state.pending = None;
        return;
    }
    let now_seconds = real_time.elapsed_secs();
    let camera = camera.single().ok();
    let focused = match &found {
        Match::Image { id, .. } => focus_match(
            *id,
            &scene,
            &morph,
            &mut folder_view,
            &mut flight,
            &mut selection,
            now_seconds,
            camera,
        ),
        Match::Folder(key) => focus_folder(
            key,
            &scene,
            &mut folder_view,
            &mut flight,
            &mut selection,
            now_seconds,
            camera,
        ),
    };
    if focused {
        state.pending = None;
    }
}

/// [`focus_match`] for a folder. The folders around it open; it does not.
fn focus_folder(
    key: &FolderKey,
    scene: &ExplorerScene,
    folder_view: &mut FolderViewState,
    flight: &mut CameraFlight,
    selection: &mut SelectionState,
    now_seconds: f32,
    camera: Option<(&Transform, &Projection)>,
) -> bool {
    let Some(index) = scene.folders.index_of(key) else {
        return true;
    };
    let folder = &scene.folders.folders[index];
    if !folder.visible {
        return !open_folders(
            scene.folders.ancestry_keys(index).skip(1).collect(),
            scene,
            folder_view,
            now_seconds,
        );
    }
    let Some((camera_transform, Projection::Perspective(perspective))) = camera else {
        return true;
    };
    fly_to_fit(
        flight,
        camera_transform,
        perspective,
        &folder_corners(folder.center, folder.size),
        scene.billboard_world_size,
    );
    selection.select_only_folder(key.clone());
    true
}

/// Opens the folders of `keys` that are closed. Returns whether the scene
/// has yet to show them open.
fn open_folders(
    keys: Vec<&FolderKey>,
    scene: &ExplorerScene,
    folder_view: &mut FolderViewState,
    now_seconds: f32,
) -> bool {
    if keys.iter().any(|key| !folder_view.is_open(key)) {
        folder_view.open_all(keys, now_seconds);
        return true;
    }
    scene.folders.revision != folder_view.revision()
}

/// Flies to and selects `image_id`, returning `true` once focused or when
/// focusing cannot proceed, and `false` only while waiting for an enclosing
/// folder to finish opening.
#[allow(clippy::too_many_arguments)]
pub(crate) fn focus_match(
    image_id: usize,
    scene: &ExplorerScene,
    morph: &ImageMorph,
    folder_view: &mut FolderViewState,
    flight: &mut CameraFlight,
    selection: &mut SelectionState,
    now_seconds: f32,
    camera: Option<(&Transform, &Projection)>,
) -> bool {
    let Some(point) = scene
        .image_points
        .iter()
        .find(|point| point.image_id == image_id && point.scale >= 1.0)
    else {
        // A folder preview also needs to open before the view can fly to
        // the image's full-size position.
        if let Some(index) = scene
            .folders
            .folder_of(image_id)
            .and_then(|folder| scene.folders.index_of(&folder.key))
        {
            let folders = scene.folders.ancestry_keys(index).collect();
            return !open_folders(folders, scene, folder_view, now_seconds);
        }
        return true;
    };
    let Some((camera_transform, Projection::Perspective(perspective))) = camera else {
        return true;
    };
    let half = Vec2::splat(scene.billboard_world_size * 0.5);
    let place = morph.place_of(point);
    let corners = billboard_view_corners(place, camera_transform.rotation, half);
    fly_to_fit(
        flight,
        camera_transform,
        perspective,
        &corners,
        scene.billboard_world_size,
    );
    selection.select_only_images([image_id]);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_api::ProjectionPoint;

    fn image(id: usize) -> Match {
        Match::Image {
            id,
            in_folder: None,
        }
    }

    #[test]
    fn file_names_match_before_the_folders_they_are_in() {
        let point = |image_id: usize, path: &str| ProjectionPoint {
            image_id,
            point_key: None,
            path: path.to_owned(),
            position: [0.0; 3],
            metric_position: None,
            group: None,
            width: None,
            height: None,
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
        };
        let projection = ProjectionPage {
            points: vec![
                point(0, "/media/cats/Zebra_cat.png"),
                point(1, "/media/cats/dog.png"),
                point(2, "/media/dogs/a_CAT.jpg"),
                point(3, "/media/trips/2024/IMG_1.jpg"),
            ],
            ..default()
        };
        let find = |query: &str, roots: &[&str]| {
            let roots: Vec<String> = roots.iter().map(ToString::to_string).collect();
            find_matches(&projection, &FolderScene::default(), &roots, query)
        };
        let inside = |id: usize, folder: &str| Match::Image {
            id,
            in_folder: Some(folder.into()),
        };
        // Those found by a folder say which.
        assert_eq!(
            find(" Cat ", &["/media"]),
            [image(2), image(0), inside(1, "cats")]
        );
        assert_eq!(
            find("cats", &["/media"]),
            [inside(1, "cats"), inside(0, "cats")]
        );
        assert!(find("", &["/media"]).is_empty());

        // Folders below the source count however deep, those above never do.
        assert_eq!(find("2024", &["/media"]), [inside(3, "2024")]);
        assert_eq!(find("trips", &["/media"]), [inside(3, "trips")]);
        assert!(find("med", &["/media"]).is_empty());
        assert!(find("trips", &["/media/trips"]).is_empty());
        // Several sources are told apart by name.
        assert_eq!(
            find("trips", &["/media/trips", "/media/cats"]),
            [inside(3, "trips")]
        );
        assert!(find("med", &["/media/trips", "/media/cats", "/media/dogs"]).is_empty());
        // Outside every source, the folder that holds the file.
        assert_eq!(find("2024", &[]), [inside(3, "2024")]);
        assert!(find("trips", &[]).is_empty());
    }

    #[test]
    fn stepping_goes_round_both_ways_and_keeps_its_place() {
        let images = |ids: &[usize]| ids.iter().copied().map(image).collect::<Vec<_>>();
        let mut state = SearchState::default();
        state.step(false);
        assert_eq!(state.current(), None);
        state.refresh(images(&[7, 8, 9]));
        assert_eq!(state.current(), None);
        let mut walk = |back: &[bool]| {
            let mut seen = Vec::new();
            for &back in back {
                state.step(back);
                seen.push(state.current().unwrap());
            }
            seen
        };
        assert_eq!(walk(&[true, false, false, true, true]), [2, 0, 1, 0, 2]);
        assert_eq!(walk(&[false, false]), [0, 1]);

        // More arrive ahead of the match the view is on.
        state.refresh(images(&[5, 6, 7, 8, 9]));
        assert_eq!(state.current(), Some(3));
        // It goes: no number until the next step, which skips nothing.
        for (back, to) in [(false, 9), (true, 7)] {
            state.at = Some(3);
            state.at_is_gone = false;
            state.matches = images(&[5, 6, 7, 8, 9]);
            state.refresh(images(&[5, 6, 7, 9]));
            assert_eq!(state.current(), None);
            state.step(back);
            assert_eq!(state.pending, Some(image(to)));
        }
        // The list ends before the place it had: next is the first again.
        for (back, to) in [(false, 5), (true, 7)] {
            state.at = Some(4);
            state.at_is_gone = false;
            state.matches = images(&[5, 6, 7, 8, 9]);
            state.refresh(images(&[5, 6, 7, 8]));
            state.refresh(images(&[5, 6, 7]));
            state.step(back);
            assert_eq!(state.pending, Some(image(to)));
        }
    }

    #[test]
    fn a_folder_match_is_fitted_and_selected_without_opening() {
        use crate::folders::{lay_out_points, ManualArrangement};
        let mut scene = crate::tests::test_scene();
        scene.projection =
            crate::catalog_load::tests::test_snapshot(&[(1, [0.0; 3]), (2, [1.0; 3])], true)
                .projection
                .into();
        for point in &mut Arc::make_mut(&mut scene.projection).points {
            point.group = Some(spatial_api::PointGroup {
                key: "beach".to_owned(),
                index: [0; 3],
                offset: [0.0; 3],
            });
            point.coordinate_labels[0] = Some("Beach day".to_owned());
        }
        let mut folders = FolderViewState::default();
        let input = folders.layout_input(
            scene.billboard_world_size,
            &FolderScene::default(),
            &ManualArrangement::default(),
        );
        let laid_out = lay_out_points(&scene.projection, &input);
        scene.image_points = laid_out.points;
        scene.folders = laid_out.folders;

        let found = find_matches(&scene.projection, &scene.folders, &[], "BEACH");
        let key = FolderKey::group("beach");
        assert_eq!(found, [Match::Folder(key.clone())]);

        let mut flight = CameraFlight::default();
        let mut selection = SelectionState::default();
        let camera = (Transform::default(), Projection::default());
        assert!(focus_folder(
            &key,
            &scene,
            &mut folders,
            &mut flight,
            &mut selection,
            0.0,
            Some((&camera.0, &camera.1)),
        ));
        assert!(flight.is_active() && selection.is_folder_selected(&key));
        assert!(!folders.is_open(&key));
    }

    #[test]
    fn focus_match_clears_unfocusable_targets_instead_of_spinning() {
        let scene = crate::tests::test_scene();
        let mut folders = FolderViewState::default();
        let mut flight = CameraFlight::default();
        let mut selection = SelectionState::default();
        // Missing point with no enclosing folder resolves immediately.
        assert!(focus_match(
            999,
            &scene,
            &ImageMorph::default(),
            &mut folders,
            &mut flight,
            &mut selection,
            0.0,
            None,
        ));
    }
}
