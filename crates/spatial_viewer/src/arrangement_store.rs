//! Arrangements kept between sessions, one per view: a catalog's roots and
//! the server's control values together name a view, and whatever the user
//! arranged in it comes back when it is loaded again.
//!
//! Images are kept by path, which outlasts the ids a server hands out for
//! one load, and loose positions relative to the layout's origin, where a
//! new load starts. Changes are saved in the background shortly after they
//! happen, and once more on exit.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bevy::prelude::*;
use serde::{Deserialize, Serialize};
use spatial_api::{
    ControlValue, ControlValues, PluginPreviewResponse, ProjectionPage, UrlCatalog, ViewKeyInput,
};
use spatial_viewer_ui::{FolderControls, FolderDisplay, NavigationSettings, ViewSettings};

use crate::catalog_load::{CatalogLoadTask, InitialPlayerPlacement, PlacedCamera};
use crate::catalog_session::user_state_directory;
use crate::folders::{ArrangedContents, FolderKey, ManualArrangement, ManualPlacement};
use crate::legacy_axes::resolve_url_axis;
use crate::manual_spacing::SelectionState;
use crate::media_settings::{read_state_file, SettingsWriter};
use crate::{ExplorerScene, FlyCamera};

const STORE_FILE_NAME: &str = "arrangements.json";
/// How long after the first unsaved change the arrangements are written.
const SAVE_DELAY: Duration = Duration::from_secs(1);

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "snake_case")]
enum SavedFolderKey {
    Group(String),
    Manual(u64),
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "snake_case")]
enum SavedPlacement {
    /// Relative to the layout's origin.
    Loose([f32; 3]),
    InFolder {
        folder: SavedFolderKey,
        offset: [f32; 3],
    },
}

/// One view's arrangement as the file holds it. Missing fields load empty,
/// so a file written by an older viewer still loads.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
struct SavedArrangement {
    /// Where images stand, by path.
    images: BTreeMap<String, SavedPlacement>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    keyed_images: BTreeMap<String, SavedPlacement>,
    made_folders: Vec<u64>,
    folders: Vec<(SavedFolderKey, SavedPlacement)>,
    deleted_groups: Vec<String>,
    names: Vec<(SavedFolderKey, String)>,
    tag_overrides: Vec<(SavedFolderKey, bool)>,
    folders_made: u64,
}

impl SavedArrangement {
    fn translate_group_keys(&mut self, axes: &[Option<String>; 3], url_alias: Option<&str>) {
        let axes = axes.each_ref().map(|axis| {
            resolve_url_axis(
                axis.as_deref().unwrap_or("none"),
                url_alias.unwrap_or("url-catalog"),
            )
        });
        let translate = |key: &mut String| {
            let parts: Vec<_> = key.split('\x1f').collect();
            let Ok(parts) = <[_; 3]>::try_from(parts) else {
                return;
            };
            let labels = std::array::from_fn::<_, 3, _>(|index| {
                parts[index].strip_prefix('=').filter(|label| {
                    axes[index] != "none"
                        && !(axes[index] == "std.media_length_bucket"
                            && matches!(*label, "no length" | "(no length)"))
                })
            });
            *key = serde_json::to_string(&(&axes, labels)).expect("group key encodes");
        };
        let folder_key = |key: &mut SavedFolderKey| {
            if let SavedFolderKey::Group(key) = key {
                translate(key);
            }
        };
        let placement = |placement: &mut SavedPlacement| {
            if let SavedPlacement::InFolder { folder, .. } = placement {
                folder_key(folder);
            }
        };
        for item in self
            .images
            .values_mut()
            .chain(self.keyed_images.values_mut())
        {
            placement(item);
        }
        for (key, item) in &mut self.folders {
            folder_key(key);
            placement(item);
        }
        for key in &mut self.deleted_groups {
            translate(key);
        }
        for (key, _) in &mut self.names {
            folder_key(key);
        }
        for (key, _) in &mut self.tag_overrides {
            folder_key(key);
        }
    }

    fn is_empty(&self) -> bool {
        self.images.is_empty()
            && self.keyed_images.is_empty()
            && self.made_folders.is_empty()
            && self.folders.is_empty()
            && self.deleted_groups.is_empty()
            && self.names.is_empty()
            && self.tag_overrides.is_empty()
    }
}

#[derive(Serialize, Deserialize)]
#[serde(default)]
struct StoreFile {
    /// Whether folders show their tags, unless one says otherwise.
    show_folder_tags: bool,
    /// Whether open folders show the icon that closes them.
    show_folder_close_icons: bool,
    /// Whether folders show their cubes' walls.
    show_folder_backgrounds: bool,
    /// By view key; see [`ArrangementStore::view_key`].
    views: BTreeMap<String, SavedArrangement>,
    /// Where the camera was left in each view, by view key.
    cameras: BTreeMap<String, SavedCamera>,
    /// How each view that was opened without an entry of its own got its
    /// arrangement from an older key. Kept so the lookup runs once.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    migrations: BTreeMap<String, MigrationOutcome>,
    /// What each partially migrated view was given, as
    /// [`ArrangementStore::entry_json`] writes it. A later, better copy may
    /// only replace an entry that still reads the same.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    partial_baselines: BTreeMap<String, String>,
}

impl Default for StoreFile {
    fn default() -> Self {
        Self::new(
            FolderDisplay::default(),
            BTreeMap::new(),
            BTreeMap::new(),
            BTreeMap::new(),
            BTreeMap::new(),
        )
    }
}

impl StoreFile {
    fn new(
        display: FolderDisplay,
        views: BTreeMap<String, SavedArrangement>,
        cameras: BTreeMap<String, SavedCamera>,
        migrations: BTreeMap<String, MigrationOutcome>,
        partial_baselines: BTreeMap<String, String>,
    ) -> Self {
        Self {
            show_folder_tags: display.tags,
            show_folder_close_icons: display.close_icons,
            show_folder_backgrounds: display.backgrounds,
            views,
            cameras,
            migrations,
            partial_baselines,
        }
    }

    fn display(&self) -> FolderDisplay {
        FolderDisplay {
            tags: self.show_folder_tags,
            close_icons: self.show_folder_close_icons,
            backgrounds: self.show_folder_backgrounds,
        }
    }
}

/// Where the camera was left in one view: its position relative to the
/// layout's origin (where a load starts), where it looked, and how fast it
/// flew.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub(crate) struct SavedCamera {
    pub position: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub base_speed: f32,
}

#[cfg(test)]
fn arranged_for_test(path: &str, at: [f32; 3]) -> SavedArrangement {
    SavedArrangement {
        images: BTreeMap::from([(path.to_owned(), SavedPlacement::Loose(at))]),
        folders_made: 1,
        made_folders: vec![0],
        folders: vec![(SavedFolderKey::Manual(0), SavedPlacement::Loose(at))],
        names: vec![(SavedFolderKey::Manual(0), "Kept".to_owned())],
        ..Default::default()
    }
}

/// How a view's saved arrangement was found under an older key.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum MigrationOutcome {
    /// A key built from the same sources and control values held it.
    Migrated,
    /// Only a key built from the same sources held it, under other control
    /// values, so the arrangement may not match every control.
    Partial,
    /// No older key held anything for this view.
    Orphaned,
}

/// Control ids as older keys wrote them, by the namespaced id a plugin host
/// publishes them under now.
#[derive(Clone, Debug, Default)]
pub(crate) struct LegacyControlIds {
    namespaced_to_legacy: BTreeMap<String, String>,
}

impl LegacyControlIds {
    /// The shape source's controls, which older hosts published without a
    /// namespace.
    pub(crate) fn shapes() -> Self {
        Self::default().with_namespace(
            "shapes",
            ["shape", "fill", "radius", "debug_scores", "jitter", "seed"],
        )
    }

    /// Adds `ids` as controls of `namespace`, for a plugin whose manifest
    /// names the ids it used to publish without one.
    pub(crate) fn with_namespace<'a>(
        mut self,
        namespace: &str,
        ids: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        for id in ids {
            self.namespaced_to_legacy
                .insert(format!("{namespace}::{id}"), id.to_owned());
        }
        self
    }

    fn legacy_values(&self, values: &ControlValues) -> ControlValues {
        values
            .iter()
            .map(|(id, value)| {
                let id = self.namespaced_to_legacy.get(id).unwrap_or(id);
                (id.clone(), value.clone())
            })
            .collect()
    }
}

/// What an older viewer would have keyed a view by, for finding what it
/// saved when a view opens under a view key for the first time.
#[derive(Clone, Debug, Default)]
pub(crate) struct LegacyViewSources {
    pub roots: Vec<String>,
    pub url_catalogs: Vec<UrlCatalog>,
    pub url_alias: Option<String>,
    pub values: ControlValues,
}

/// How much of the saved arrangements a plugin change would strand.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ArrangementLoss {
    pub arrangements: usize,
    pub cameras: usize,
    /// Arrangements and cameras the preview cannot vouch for: their layout
    /// stays, but the controls its new version publishes are not known yet.
    pub possible_arrangements: usize,
    pub possible_cameras: usize,
}

impl ArrangementLoss {
    pub(crate) fn message(&self) -> Option<String> {
        let mut parts = Vec::new();
        if self.arrangements != 0 || self.cameras != 0 {
            parts.push(format!(
                "{} saved arrangements ({} cameras) won't carry over",
                self.arrangements, self.cameras
            ));
        }
        if self.possible_arrangements != 0 || self.possible_cameras != 0 {
            parts.push(format!(
                "{} saved arrangements ({} cameras) may not carry over",
                self.possible_arrangements, self.possible_cameras
            ));
        }
        (!parts.is_empty()).then(|| parts.join("; "))
    }
}

/// A key as an older viewer wrote it, decoded.
#[derive(Debug)]
struct DecodedLegacyKey {
    roots: Vec<String>,
    url_catalogs: Vec<UrlCatalog>,
    values: ControlValues,
}

/// Control ids an older viewer saved its three axes under, by number.
const LEGACY_AXIS_IDS: [&str; 3] = ["x", "y", "z"];
/// What a view's axis controls end in, once a plugin namespaced them.
const AXIS_CONTROL_IDS: [&str; 3] = ["x_axis", "y_axis", "z_axis"];

/// An older arrangement whose key identifies its axes.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LegacyAxesProbe {
    pub legacy_key: String,
    /// The number each axis was saved under, where it had one.
    pub indices: [Option<i64>; 3],
    pub named: [Option<String>; 3],
}

fn legacy_axis_index(value: &ControlValue) -> Option<i64> {
    match value {
        ControlValue::Number(index) if index.fract() == 0.0 && *index >= 0.0 => Some(*index as i64),
        ControlValue::Text(index) => index.trim().parse().ok().filter(|index| *index >= 0),
        _ => None,
    }
}

fn dimensions_view_axes(view: &str) -> Option<[Option<String>; 3]> {
    let (_, layout, values) =
        serde_json::from_str::<(Vec<(String, ControlValues)>, String, ControlValues)>(view).ok()?;
    (layout.rsplit("::").next() == Some("dimensions")).then(|| {
        AXIS_CONTROL_IDS.map(|axis| {
            let suffix = format!("::{axis}");
            values
                .iter()
                .find(|(id, _)| *id == axis || id.ends_with(&suffix))
                .map(|(_, value)| value.as_text())
        })
    })
}

fn legacy_url_sources(catalogs: &[UrlCatalog]) -> Vec<UrlCatalog> {
    let mut catalogs = catalogs.to_vec();
    for catalog in &mut catalogs {
        catalog.page_step = catalog.page_step.filter(|step| *step != 1);
        catalog.max_items = catalog.max_items.filter(|limit| *limit != 0);
        catalog.cookies_from_browser = catalog
            .cookies_from_browser
            .take()
            .filter(|browser| !browser.eq_ignore_ascii_case("default"));
    }
    catalogs.sort_by_cached_key(|catalog| serde_json::to_string(catalog).expect("catalog encodes"));
    catalogs
}

/// `input` with its three axis controls set to `axes`, where there is one.
fn with_axes(input: &ViewKeyInput, axes: &[Option<String>; 3]) -> ViewKeyInput {
    let mut input = input.clone();
    for (axis, wanted) in AXIS_CONTROL_IDS.iter().zip(axes) {
        let suffix = format!("::{axis}");
        let id = input
            .view_values
            .keys()
            .find(|id| *id == axis || id.ends_with(&suffix))
            .cloned();
        if let Some(wanted) = wanted {
            let id = id.unwrap_or_else(|| (*axis).to_owned());
            input
                .view_values
                .insert(id, ControlValue::Text(wanted.clone()));
        } else if let Some(id) =
            id.filter(|_| input.layout_id.rsplit("::").next() == Some("dimensions"))
        {
            input
                .view_values
                .insert(id, ControlValue::Text("none".into()));
        }
    }
    input
}

pub(crate) fn legacy_axes_target(input: &ViewKeyInput, axes: &[Option<String>; 3]) -> String {
    with_axes(input, axes).canonical_json()
}

/// Decodes `(roots, values)`, `(roots, url_catalogs, values)`, and either one
/// wrapped as `(session_id, view)`.
fn decode_legacy_key(key: &str) -> Option<DecodedLegacyKey> {
    if let Ok((roots, values)) = serde_json::from_str::<(Vec<String>, ControlValues)>(key) {
        return Some(DecodedLegacyKey {
            roots,
            url_catalogs: Vec::new(),
            values,
        });
    }
    if let Ok((roots, url_catalogs, values)) =
        serde_json::from_str::<(Vec<String>, Vec<UrlCatalog>, ControlValues)>(key)
    {
        return Some(DecodedLegacyKey {
            roots,
            url_catalogs,
            values,
        });
    }
    let (_, inner) = serde_json::from_str::<(String, String)>(key).ok()?;
    decode_legacy_key(&inner)
}

/// The view an older viewer wrapped in a session id.
fn unwrap_session_key(key: &str) -> Option<String> {
    serde_json::from_str::<(String, String)>(key)
        .ok()
        .map(|(_, view)| view)
}

/// The inputs of a view key: its sources as plugin id and config, its layout,
/// and its view values.
#[derive(Deserialize)]
struct DecodedViewKey(Vec<(String, ControlValues)>, String, ControlValues);

fn decode_view_key(key: &str) -> Option<DecodedViewKey> {
    serde_json::from_str(key).ok()
}

fn saved_key(key: &FolderKey) -> SavedFolderKey {
    match key {
        FolderKey::Group(key) => SavedFolderKey::Group(key.to_string()),
        FolderKey::Manual(number) => SavedFolderKey::Manual(*number),
    }
}

fn live_key(key: &SavedFolderKey) -> FolderKey {
    match key {
        SavedFolderKey::Group(key) => FolderKey::group(key),
        SavedFolderKey::Manual(number) => FolderKey::Manual(*number),
    }
}

fn saved_placement(placement: &ManualPlacement, origin: Vec3) -> SavedPlacement {
    match placement {
        ManualPlacement::Loose(position) => SavedPlacement::Loose((*position - origin).to_array()),
        ManualPlacement::InFolder { folder, offset } => SavedPlacement::InFolder {
            folder: saved_key(folder),
            offset: offset.to_array(),
        },
    }
}

fn live_placement(placement: &SavedPlacement, origin: Vec3) -> ManualPlacement {
    match placement {
        SavedPlacement::Loose(position) => {
            ManualPlacement::Loose(Vec3::from_array(*position) + origin)
        }
        SavedPlacement::InFolder { folder, offset } => ManualPlacement::InFolder {
            folder: live_key(folder),
            offset: Vec3::from_array(*offset),
        },
    }
}

/// `contents` as the file keeps it: images by path, found in `projection`,
/// and loose positions relative to `origin`.
fn save_contents(
    contents: &ArrangedContents,
    folders_made: u64,
    projection: &ProjectionPage,
    origin: Vec3,
) -> SavedArrangement {
    let paths: HashMap<usize, &str> = projection
        .points
        .iter()
        .filter(|point| point.point_key.is_none() && !point.path.is_empty())
        .map(|point| (point.image_id, point.path.as_str()))
        .collect();
    let mut images: BTreeMap<String, SavedPlacement> = contents
        .saved_placements
        .iter()
        .filter(|(path, _)| !path.is_empty())
        .map(|(path, placement)| (path.to_string(), saved_placement(placement, origin)))
        .collect();
    for (image_id, placement) in contents.placements.iter() {
        if let Some(path) = paths.get(image_id) {
            images.insert((*path).to_owned(), saved_placement(placement, origin));
        }
    }
    let mut folders: Vec<(SavedFolderKey, SavedPlacement)> = contents
        .folder_placements
        .iter()
        .map(|(key, placement)| (saved_key(key), saved_placement(placement, origin)))
        .collect();
    folders.sort_by(|left, right| format!("{:?}", left.0).cmp(&format!("{:?}", right.0)));
    let mut deleted_groups: Vec<String> = contents
        .deleted_groups
        .iter()
        .filter_map(|key| match key {
            FolderKey::Group(key) => Some(key.to_string()),
            FolderKey::Manual(_) => None,
        })
        .collect();
    deleted_groups.sort();
    let mut names: Vec<(SavedFolderKey, String)> = contents
        .names
        .iter()
        .map(|(key, name)| (saved_key(key), name.clone()))
        .collect();
    names.sort_by(|left, right| format!("{:?}", left.0).cmp(&format!("{:?}", right.0)));
    let mut tag_overrides: Vec<(SavedFolderKey, bool)> = contents
        .tag_overrides
        .iter()
        .map(|(key, shown)| (saved_key(key), *shown))
        .collect();
    tag_overrides.sort_by(|left, right| format!("{:?}", left.0).cmp(&format!("{:?}", right.0)));
    SavedArrangement {
        images,
        keyed_images: contents
            .keyed_placements
            .iter()
            .map(|(key, placement)| (key.to_string(), saved_placement(placement, origin)))
            .collect(),
        made_folders: contents
            .made_folders
            .iter()
            .filter_map(|key| match key {
                FolderKey::Manual(number) => Some(*number),
                FolderKey::Group(_) => None,
            })
            .collect(),
        folders,
        deleted_groups,
        names,
        tag_overrides,
        folders_made,
    }
}

/// What the file kept, as a new view starts it: every image placement by
/// path, and loose positions relative to `origin`.
fn live_contents(saved: &SavedArrangement, origin: Vec3) -> ArrangedContents {
    ArrangedContents {
        placements: Arc::default(),
        keyed_placements: Arc::new(
            saved
                .keyed_images
                .iter()
                .map(|(key, placement)| {
                    (Arc::from(key.as_str()), live_placement(placement, origin))
                })
                .collect(),
        ),
        saved_placements: Arc::new(
            saved
                .images
                .iter()
                .map(|(path, placement)| {
                    (Arc::from(path.as_str()), live_placement(placement, origin))
                })
                .collect(),
        ),
        made_folders: Arc::new(
            saved
                .made_folders
                .iter()
                .map(|&number| FolderKey::Manual(number))
                .collect(),
        ),
        folder_placements: Arc::new(
            saved
                .folders
                .iter()
                .map(|(key, placement)| (live_key(key), live_placement(placement, origin)))
                .collect(),
        ),
        deleted_groups: Arc::new(
            saved
                .deleted_groups
                .iter()
                .map(|key| FolderKey::group(key))
                .collect::<HashSet<_>>(),
        ),
        names: Arc::new(
            saved
                .names
                .iter()
                .map(|(key, name)| (live_key(key), name.clone()))
                .collect(),
        ),
        tag_overrides: Arc::new(
            saved
                .tag_overrides
                .iter()
                .map(|(key, shown)| (live_key(key), *shown))
                .collect(),
        ),
    }
}

/// Every view's arrangement, which view the live one belongs to, and
/// which parts of every folder show.
#[derive(Resource)]
pub(crate) struct ArrangementStore {
    folder_display: FolderDisplay,
    views: BTreeMap<String, SavedArrangement>,
    cameras: BTreeMap<String, SavedCamera>,
    migrations: BTreeMap<String, MigrationOutcome>,
    partial_baselines: BTreeMap<String, String>,
    /// Where the arrangements are saved; `None` keeps them in memory only.
    file: Option<PathBuf>,
    /// The view the live arrangement belongs to.
    current_view: Option<String>,
    /// The live arrangement's revision last kept in `views`.
    kept_revision: Option<u64>,
    /// Views whose numeric axes got a definite answer in this run.
    axes_asked: HashSet<String>,
    unsaved_since: Option<Instant>,
    /// A pose this run remembered and has yet to log, for `--camera`.
    unlogged_camera: Option<SavedCamera>,
    writer: SettingsWriter,
}

impl ArrangementStore {
    /// The saved arrangements, or none when there are none. A file that
    /// cannot be read is moved aside rather than overwritten.
    pub(crate) fn load() -> Self {
        let file = user_state_directory().map(|directory| directory.join(STORE_FILE_NAME));
        let (saved, file) = match file {
            Some(file) => match read_state_file::<StoreFile>(&file, "arrangements") {
                Ok(saved) => (saved.unwrap_or_default(), Some(file)),
                Err(()) => (StoreFile::default(), None),
            },
            None => (StoreFile::default(), None),
        };
        Self::from_file(saved, file)
    }

    /// Arrangements kept in memory only, for runs (benchmarks, the
    /// performance harness) that must neither follow nor change the user's.
    pub(crate) fn in_memory() -> Self {
        Self::from_file(StoreFile::default(), None)
    }

    fn from_file(saved: StoreFile, file: Option<PathBuf>) -> Self {
        Self {
            folder_display: saved.display(),
            views: saved.views,
            cameras: saved.cameras,
            migrations: saved.migrations,
            partial_baselines: saved.partial_baselines,
            file,
            current_view: None,
            kept_revision: None,
            axes_asked: HashSet::new(),
            unsaved_since: None,
            unlogged_camera: None,
            writer: SettingsWriter::new("arrangements"),
        }
    }

    /// Where the camera was left in the current view, if it was kept.
    pub(crate) fn current_camera(&self) -> Option<SavedCamera> {
        self.cameras.get(self.current_view.as_ref()?).copied()
    }

    /// Keeps where the camera stands in the current view.
    fn remember_camera(&mut self, camera: SavedCamera) {
        let Some(view) = &self.current_view else {
            return;
        };
        if self.cameras.get(view) != Some(&camera) {
            self.cameras.insert(view.clone(), camera);
            self.unlogged_camera = Some(camera);
            self.unsaved_since.get_or_insert_with(Instant::now);
        }
    }

    pub(crate) fn folder_display(&self) -> FolderDisplay {
        self.folder_display
    }

    fn set_folder_display(&mut self, display: FolderDisplay) {
        if self.folder_display != display {
            self.folder_display = display;
            self.unsaved_since.get_or_insert_with(Instant::now);
        }
    }

    /// Names the view `roots` and `url_catalogs` shown under `values` give.
    /// A view of folders alone keeps the name it had before URL catalogs
    /// existed, so arrangements kept then still open.
    pub(crate) fn view_key(
        roots: &[String],
        url_catalogs: &[UrlCatalog],
        values: &ControlValues,
    ) -> String {
        let mut roots = roots.to_vec();
        roots.sort();
        if url_catalogs.is_empty() {
            return serde_json::to_string(&(roots, values))
                .expect("roots and control values encode");
        }
        let mut url_catalogs = url_catalogs.to_vec();
        url_catalogs.sort_by(|left, right| left.url.cmp(&right.url));
        serde_json::to_string(&(roots, url_catalogs, values))
            .expect("roots, URL catalogs and control values encode")
    }

    /// Names the view a session shows. A server that sends a view key names
    /// it by that, which holds no session id, so the arrangement outlives
    /// reconnects and host restarts, and changes with the sources, layout and
    /// view values. Any other server's view is named by what the session was
    /// opened with.
    pub(crate) fn session_view_key(
        view_key: Option<&ViewKeyInput>,
        roots: &[String],
        url_catalogs: &[UrlCatalog],
        values: &ControlValues,
    ) -> String {
        match view_key {
            Some(view_key) => view_key.canonical_json(),
            None => Self::view_key(roots, url_catalogs, values),
        }
    }

    /// The view the live arrangement belongs to.
    pub(crate) fn current_view(&self) -> Option<&str> {
        self.current_view.as_deref()
    }

    /// How `view` got its arrangement from an older key, if it needed to.
    #[cfg(test)]
    pub(crate) fn migration_outcome(&self, view: &str) -> Option<MigrationOutcome> {
        self.migrations.get(view).copied()
    }

    /// Saves a one-image arrangement under `view`.
    #[cfg(test)]
    pub(crate) fn insert_test_view(&mut self, view: String) {
        self.views
            .insert(view, arranged_for_test("kept.png", [1.0, 0.0, 0.0]));
    }

    /// What `view` holds: its images, its manual folders and its camera.
    #[cfg(test)]
    pub(crate) fn test_contents(&self, view: &str) -> Option<(usize, usize, Option<SavedCamera>)> {
        let camera = self.cameras.get(view).copied();
        match self.views.get(view) {
            Some(saved) => Some((saved.images.len(), saved.made_folders.len(), camera)),
            None => camera.map(|camera| (0, 0, Some(camera))),
        }
    }

    /// Saves `camera` under `view`.
    #[cfg(test)]
    pub(crate) fn insert_test_camera(&mut self, view: String, camera: SavedCamera) {
        self.cameras.insert(view, camera);
    }

    /// Like [`Self::switch_view`], first filling a view that has nothing
    /// saved yet from what an older key held. Older entries are only read.
    pub(crate) fn switch_view_migrating(
        &mut self,
        view: String,
        legacy: &LegacyViewSources,
        ids: &LegacyControlIds,
        arrangement: &mut ManualArrangement,
        projection: &ProjectionPage,
        origin: Vec3,
    ) {
        self.migrate_legacy(&view, legacy, ids);
        self.switch_view(view, arrangement, projection, origin);
    }

    /// Copies what an older key saved for `legacy` to `view`, once: only a
    /// view with no entry and no recorded outcome looks.
    fn migrate_legacy(&mut self, view: &str, legacy: &LegacyViewSources, ids: &LegacyControlIds) {
        if self.views.contains_key(view)
            || self.cameras.contains_key(view)
            || self.migrations.contains_key(view)
        {
            return;
        }
        let dimensions = dimensions_view_axes(view);
        let outcome = if let Some(key) = self.find_legacy_key(legacy, ids, dimensions.is_some()) {
            if let Some(mut saved) = self.views.get(&key).cloned() {
                if let Some(axes) = dimensions {
                    saved.translate_group_keys(&axes, legacy.url_alias.as_deref());
                }
                self.views.insert(view.to_owned(), saved);
            }
            if let Some(camera) = self.cameras.get(&key).copied() {
                self.cameras.insert(view.to_owned(), camera);
            }
            MigrationOutcome::Migrated
        } else {
            MigrationOutcome::Orphaned
        };
        self.migrations.insert(view.to_owned(), outcome);
        self.unsaved_since.get_or_insert_with(Instant::now);
    }

    /// What `view` holds, its arrangement and camera, written one way.
    fn entry_json(&self, view: &str) -> String {
        serde_json::to_string(&(self.views.get(view), self.cameras.get(view)))
            .expect("arrangements and cameras encode")
    }

    /// How much an entry has, to pick the fullest of several candidates.
    fn weight(&self, key: &str) -> usize {
        let arranged = self.views.get(key).map_or(0, |saved| {
            saved.images.len()
                + saved.keyed_images.len()
                + saved.folders.len()
                + saved.made_folders.len()
        });
        arranged + usize::from(self.cameras.contains_key(key))
    }

    /// The stored key whose arrangement an older viewer saved for `legacy`:
    /// by matching the saved control values.
    fn find_legacy_key(
        &self,
        legacy: &LegacyViewSources,
        ids: &LegacyControlIds,
        resolve_axes: bool,
    ) -> Option<String> {
        let mut value_sets = vec![legacy.values.clone(), ids.legacy_values(&legacy.values)];
        value_sets.dedup();
        let candidates: Vec<String> = value_sets
            .iter()
            .filter(|values| {
                !resolve_axes
                    || !LEGACY_AXIS_IDS
                        .iter()
                        .any(|id| values.get(*id).and_then(legacy_axis_index).is_some())
            })
            .map(|values| Self::view_key(&legacy.roots, &legacy.url_catalogs, values))
            .collect();
        let fullest = |keys: Vec<&String>| {
            keys.into_iter()
                .max_by_key(|key| (self.weight(key), std::cmp::Reverse((*key).clone())))
                .cloned()
        };
        let exact: Vec<&String> = self
            .views
            .keys()
            .chain(self.cameras.keys())
            .filter(|stored| {
                candidates.iter().any(|candidate| {
                    candidate == *stored
                        || unwrap_session_key(stored).is_some_and(|inner| &inner == candidate)
                })
            })
            .collect();
        fullest(exact)
    }

    /// The stored older keys built from the sources of `legacy`, whatever
    /// their control values.
    fn same_source_keys(&self, legacy: &LegacyViewSources) -> Vec<&String> {
        let mut roots = legacy.roots.clone();
        roots.sort();
        let url_catalogs = legacy_url_sources(&legacy.url_catalogs);
        self.views
            .keys()
            .chain(self.cameras.keys())
            .filter(|stored| {
                decode_legacy_key(stored).is_some_and(|decoded| {
                    let mut stored_roots = decoded.roots;
                    stored_roots.sort();
                    stored_roots == roots
                        && legacy_url_sources(&decoded.url_catalogs) == url_catalogs
                })
            })
            .collect()
    }

    /// Older arrangements for these sources whose axes can be matched.
    pub(crate) fn legacy_axes_probes(
        &self,
        view: &str,
        legacy: &LegacyViewSources,
    ) -> Vec<LegacyAxesProbe> {
        let outcome = self.migrations.get(view).copied();
        let copied_without_axes = outcome == Some(MigrationOutcome::Partial);
        let has_entry = self.views.contains_key(view) || self.cameras.contains_key(view);
        if outcome == Some(MigrationOutcome::Migrated)
            || (has_entry && !copied_without_axes)
            || self.axes_asked.contains(view)
        {
            return Vec::new();
        }
        self.same_source_keys(legacy)
            .into_iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .filter_map(|key| {
                let values = decode_legacy_key(key)?.values;
                let indices = LEGACY_AXIS_IDS.map(|id| values.get(id).and_then(legacy_axis_index));
                let named = std::array::from_fn(|axis| {
                    if indices[axis].is_some() {
                        return None;
                    }
                    let ControlValue::Text(key) = values.get(LEGACY_AXIS_IDS[axis])? else {
                        return None;
                    };
                    let key = key.trim();
                    if key.is_empty() || key.eq_ignore_ascii_case("none") {
                        return None;
                    }
                    Some(
                        legacy
                            .url_alias
                            .as_deref()
                            .map_or_else(|| key.to_owned(), |alias| resolve_url_axis(key, alias)),
                    )
                });
                (named.iter().any(Option::is_some) || indices.iter().any(Option::is_some)).then(
                    || LegacyAxesProbe {
                        legacy_key: key.clone(),
                        indices,
                        named,
                    },
                )
            })
            .collect()
    }

    pub(crate) fn discard_partial(&mut self, view: &str, view_unchanged: bool) -> bool {
        let live = self.current_view() == Some(view);
        if self.migrations.get(view) != Some(&MigrationOutcome::Partial)
            || self.partial_baselines.get(view) != Some(&self.entry_json(view))
            || (live && !view_unchanged)
        {
            return false;
        }
        self.views.remove(view);
        self.cameras.remove(view);
        self.partial_baselines.remove(view);
        self.migrations
            .insert(view.to_owned(), MigrationOutcome::Orphaned);
        self.unsaved_since.get_or_insert_with(Instant::now);
        live
    }

    #[cfg(test)]
    pub(crate) fn insert_test_partial(&mut self, view: &str, from: &str) {
        if let Some(saved) = self.views.get(from).cloned() {
            self.views.insert(view.to_owned(), saved);
        }
        if let Some(camera) = self.cameras.get(from).copied() {
            self.cameras.insert(view.to_owned(), camera);
        }
        self.partial_baselines
            .insert(view.to_owned(), self.entry_json(view));
        self.migrations
            .insert(view.to_owned(), MigrationOutcome::Partial);
    }

    /// Records that `view`'s numeric axes got a definite answer.
    pub(crate) fn mark_axes_asked(&mut self, view: &str) {
        self.axes_asked.insert(view.to_owned());
    }

    /// Copies what the older arrangement of `probe` saved to the view the
    /// resolved `axes` name, which is `input` with those axes. The older
    /// entry stays. A view with an arrangement of its own is left alone. A
    /// partial copy is replaced only while it still reads as it was made,
    /// and, for the view on show, while no change waits to be kept
    /// (`view_unchanged`). Returns the key the arrangement went to.
    pub(crate) fn migrate_legacy_axes(
        &mut self,
        input: &ViewKeyInput,
        probe: &LegacyAxesProbe,
        axes: &[Option<String>; 3],
        view_unchanged: bool,
    ) -> Option<String> {
        let target = legacy_axes_target(input, axes);
        let live = self.current_view() == Some(target.as_str());
        let blocked = match self.migrations.get(&target) {
            Some(MigrationOutcome::Migrated) => true,
            Some(MigrationOutcome::Partial) => {
                self.partial_baselines.get(&target) != Some(&self.entry_json(&target))
            }
            _ => self.views.contains_key(&target) || self.cameras.contains_key(&target),
        };
        if blocked || (live && !view_unchanged) {
            return None;
        }
        let saved = self.views.get(&probe.legacy_key).cloned();
        let camera = self.cameras.get(&probe.legacy_key).copied();
        if saved.is_none() && camera.is_none() {
            return None;
        }
        match saved {
            Some(mut saved) => {
                if input.layout_id.rsplit("::").next() == Some("dimensions") {
                    saved.translate_group_keys(axes, None);
                }
                self.views.insert(target.clone(), saved);
            }
            None => {
                self.views.remove(&target);
            }
        }
        match camera {
            Some(camera) => {
                self.cameras.insert(target.clone(), camera);
            }
            None => {
                self.cameras.remove(&target);
            }
        }
        self.partial_baselines.remove(&target);
        self.migrations
            .insert(target.clone(), MigrationOutcome::Migrated);
        self.unsaved_since.get_or_insert_with(Instant::now);
        Some(target)
    }

    /// Whether the live arrangement is as its view last kept it.
    pub(crate) fn unchanged_since_kept(&self, arrangement: &ManualArrangement) -> bool {
        self.kept_revision == Some(arrangement.revision())
    }

    /// Starts the live arrangement again from what its view now holds,
    /// positioned relative to `origin` so an active scene keeps its origin.
    pub(crate) fn reload_current(&mut self, arrangement: &mut ManualArrangement, origin: Vec3) {
        let Some(view) = &self.current_view else {
            return;
        };
        let saved = self.views.get(view).cloned().unwrap_or_default();
        arrangement.start_view(live_contents(&saved, origin), saved.folders_made);
        self.kept_revision = Some(arrangement.revision());
    }

    /// How much of what is saved a plugin change would strand, from the
    /// server's preview of it. Reads only: a disabled plugin's arrangements
    /// stay saved, and come back when it is enabled again.
    ///
    /// An arrangement is stranded when its layout is not among
    /// `proposed_layout_ids`, when it names a view control its layout would no
    /// longer publish, or when a source or layout of it changes how items are
    /// keyed. A preview that lists no layouts says nothing about them.
    ///
    /// A layout in `changed_layout_ids` that lists no controls has controls
    /// the preview cannot tell before that version runs, so the arrangements
    /// of it that carry a view control count as possibly lost. Any other
    /// layout without a list is untouched.
    pub(crate) fn arrangement_loss(&self, preview: &PluginPreviewResponse) -> ArrangementLoss {
        let mut loss = ArrangementLoss::default();
        for key in self.views.keys().chain(
            self.cameras
                .keys()
                .filter(|key| !self.views.contains_key(*key)),
        ) {
            let Some(DecodedViewKey(sources, layout_id, view_values)) = decode_view_key(key) else {
                continue;
            };
            let unlisted_layout = !preview.proposed_layout_ids.is_empty()
                && !layout_id.is_empty()
                && !preview.proposed_layout_ids.contains(&layout_id);
            let dropped_control = preview
                .proposed_view_controls
                .get(&layout_id)
                .is_some_and(|controls| view_values.keys().any(|id| !controls.contains(id)));
            let rekeyed = preview.item_key_scheme_changes.iter().any(|changed| {
                *changed == layout_id || sources.iter().any(|(plugin_id, _)| plugin_id == changed)
            });
            let unknown_controls = !view_values.is_empty()
                && preview.changed_layout_ids.contains(&layout_id)
                && !preview.proposed_view_controls.contains_key(&layout_id);
            if unlisted_layout || dropped_control || rekeyed {
                if self.views.contains_key(key) {
                    loss.arrangements += 1;
                }
                if self.cameras.contains_key(key) {
                    loss.cameras += 1;
                }
            } else if unknown_controls {
                if self.views.contains_key(key) {
                    loss.possible_arrangements += 1;
                }
                if self.cameras.contains_key(key) {
                    loss.possible_cameras += 1;
                }
            }
        }
        loss
    }

    /// Keeps the live arrangement for the view it belongs to, then starts
    /// `view` arranged as it was kept. `projection` and `origin` are the
    /// scene's as the live arrangement was laid out in it; the new view
    /// starts at the origin.
    pub(crate) fn switch_view(
        &mut self,
        view: String,
        arrangement: &mut ManualArrangement,
        projection: &ProjectionPage,
        origin: Vec3,
    ) {
        self.keep(arrangement, projection, origin);
        let saved = self.views.get(&view).cloned().unwrap_or_default();
        arrangement.start_view(live_contents(&saved, Vec3::ZERO), saved.folders_made);
        self.current_view = Some(view);
        self.kept_revision = Some(arrangement.revision());
    }

    /// What `view` would start out arranged as; see [`Self::switch_view`].
    pub(crate) fn saved_contents(&self, view: &str, origin: Vec3) -> ArrangedContents {
        self.views
            .get(view)
            .map(|saved| live_contents(saved, origin))
            .unwrap_or_default()
    }

    pub(crate) fn end_view(
        &mut self,
        arrangement: &mut ManualArrangement,
        projection: &ProjectionPage,
        origin: Vec3,
    ) {
        self.keep(arrangement, projection, origin);
        self.current_view = None;
        self.kept_revision = None;
        arrangement.start_view(ArrangedContents::default(), 0);
    }

    /// Keeps the live arrangement for its view, when it changed since it was
    /// last kept.
    fn keep(&mut self, arrangement: &ManualArrangement, projection: &ProjectionPage, origin: Vec3) {
        let Some(view) = self.current_view.clone() else {
            return;
        };
        if self.kept_revision == Some(arrangement.revision()) {
            return;
        }
        self.kept_revision = Some(arrangement.revision());
        let saved = save_contents(
            &arrangement.snapshot().contents,
            arrangement.folders_made(),
            projection,
            origin,
        );
        let changed = if saved.is_empty() {
            self.views.remove(&view).is_some()
        } else {
            self.views.get(&view) != Some(&saved) && {
                self.views.insert(view, saved);
                true
            }
        };
        if changed {
            self.unsaved_since.get_or_insert_with(Instant::now);
        }
    }

    fn save(&mut self, blocking: bool) {
        if self.writer.take_failure() {
            self.unsaved_since.get_or_insert_with(Instant::now);
        }
        if self.unsaved_since.take().is_none() {
            return;
        }
        // Logged with the save rather than on every stop, so a slow pan
        // writes one line, not one a frame.
        if let Some(camera) = self.unlogged_camera.take() {
            info!(
                "The camera rests at --camera {}",
                crate::cli::camera_argument(camera.position, camera.yaw, camera.pitch)
            );
        }
        let Some(file) = self.file.clone() else {
            return;
        };
        let store = StoreFile::new(
            self.folder_display,
            self.views.clone(),
            self.cameras.clone(),
            self.migrations.clone(),
            self.partial_baselines.clone(),
        );
        match serde_json::to_string_pretty(&store) {
            Ok(contents) => self.writer.write(file, contents, blocking),
            Err(error) => eprintln!("Failed to encode arrangements: {error}"),
        }
    }
}

/// Keeps where the camera rests in the current view while the setting says
/// so: once it has held still for a frame, so flying costs nothing. Waits
/// while a load is yet to place the camera in the view.
pub(crate) fn remember_camera_pose(
    view_settings: Res<ViewSettings>,
    mut placement: ResMut<InitialPlayerPlacement>,
    scene: Res<ExplorerScene>,
    navigation: Res<NavigationSettings>,
    camera: Query<(&Transform, &FlyCamera)>,
    mut store: ResMut<ArrangementStore>,
    mut last_frame: Local<Option<SavedCamera>>,
) {
    let Ok((transform, camera)) = camera.single() else {
        return;
    };
    if !view_settings.remember_camera || !placement.settled() || scene.projection.points.is_empty()
    {
        *last_frame = None;
        return;
    }
    let current = PlacedCamera {
        translation: transform.translation,
        yaw: camera.yaw,
        pitch: camera.pitch,
        base_speed: navigation.base_speed,
    };
    if placement.placed == Some(current) {
        *last_frame = None;
        return;
    }
    placement.placed = None;
    let pose = SavedCamera {
        position: (transform.translation - scene.folders.origin).to_array(),
        yaw: camera.yaw,
        pitch: camera.pitch,
        base_speed: navigation.base_speed,
    };
    if *last_frame == Some(pose) {
        store.remember_camera(pose);
    }
    *last_frame = Some(pose);
}

/// Keeps the live arrangement whenever no drag is moving it, and which
/// parts of every folder show, and saves them shortly after they change.
pub(crate) fn keep_arrangements(
    mut store: ResMut<ArrangementStore>,
    task: Res<CatalogLoadTask>,
    scene: Res<ExplorerScene>,
    selection: Res<SelectionState>,
    folder_controls: Res<FolderControls>,
) {
    store.set_folder_display(folder_controls.display);
    if !selection.pressing() {
        store.keep(&task.arrangement(), &scene.projection, scene.folders.origin);
    }
    if store
        .unsaved_since
        .is_some_and(|since| since.elapsed() >= SAVE_DELAY)
    {
        store.save(false);
    }
}

/// Keeps and writes the live arrangement before the app closes.
pub(crate) fn keep_arrangements_on_exit(
    mut exit: MessageReader<AppExit>,
    mut store: ResMut<ArrangementStore>,
    task: Res<CatalogLoadTask>,
    scene: Res<ExplorerScene>,
) {
    if exit.read().count() > 0 {
        store.keep(&task.arrangement(), &scene.projection, scene.folders.origin);
        store.save(true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_api::{ControlValue, ProjectionPoint, SourceEntry};

    fn view_input(layout_id: &str) -> ViewKeyInput {
        ViewKeyInput {
            sources: vec![SourceEntry {
                plugin_id: "core.local_fs".to_owned(),
                entry_id: "one".to_owned(),
                config: ControlValues::from([(
                    "path".to_owned(),
                    ControlValue::Text("E:/images".to_owned()),
                )]),
            }],
            layout_id: layout_id.to_owned(),
            view_values: ControlValues::new(),
        }
    }

    fn arranged(path: &str, at: [f32; 3]) -> SavedArrangement {
        arranged_for_test(path, at)
    }

    fn camera(x: f32) -> SavedCamera {
        SavedCamera {
            position: [x, 0.0, 0.0],
            yaw: 0.0,
            pitch: 0.0,
            base_speed: 1.0,
        }
    }

    fn store_with(
        views: impl IntoIterator<Item = (String, SavedArrangement)>,
        cameras: impl IntoIterator<Item = (String, SavedCamera)>,
    ) -> ArrangementStore {
        let mut store = ArrangementStore::in_memory();
        store.views.extend(views);
        store.cameras.extend(cameras);
        store
    }

    fn legacy_sources(values: ControlValues) -> LegacyViewSources {
        LegacyViewSources {
            roots: vec!["E:/b".to_owned(), "E:/a".to_owned()],
            values,
            ..default()
        }
    }

    fn projection() -> ProjectionPage {
        ProjectionPage {
            points: (0..3)
                .map(|image_id| ProjectionPoint {
                    image_id,
                    point_key: None,
                    path: format!("image_{image_id}.png"),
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
                })
                .collect(),
            ..default()
        }
    }

    #[test]
    fn keyed_placements_survive_shared_paths_empty_paths_and_new_ids() {
        let mut store = ArrangementStore::in_memory();
        let mut arrangement = ManualArrangement::default();
        let values = ControlValues::new();
        let first =
            ArrangementStore::session_view_key(Some(&view_input("shapes")), &[], &[], &values);
        let second =
            ArrangementStore::session_view_key(Some(&view_input("dimensions")), &[], &[], &values);
        assert_ne!(first, second);
        assert_eq!(
            ArrangementStore::view_key(&["folder".to_owned()], &[], &values),
            r#"[["folder"],{}]"#
        );
        let mut page = projection();
        for (point, (key, path)) in page.points.iter_mut().zip([
            ("one", "shared.png"),
            ("two", "shared.png"),
            ("three", ""),
        ]) {
            point.point_key = Some(key.to_owned());
            point.path = path.to_owned();
        }
        store.switch_view(first.clone(), &mut arrangement, &page, Vec3::ZERO);
        arrangement.index_points(&page, true);
        for (id, position) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
            arrangement.place(id, ManualPlacement::Loose(position));
        }
        // A point may be absent from the snapshot when its placement is saved.
        let removed = page.points.pop().unwrap();
        store.switch_view(second, &mut arrangement, &page, Vec3::ZERO);
        assert!(arrangement.snapshot().contents.keyed_placements.is_empty());
        store.switch_view(first, &mut arrangement, &page, Vec3::ZERO);
        page.points.push(removed);
        for point in &mut page.points {
            point.image_id += 10;
        }
        page.points[2].path = "shared.png".to_owned();
        arrangement.index_points(&page, true);
        for (id, position) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
            assert_eq!(
                arrangement.placement(id + 10),
                Some(&ManualPlacement::Loose(position))
            );
        }
        assert!(arrangement.snapshot().contents.saved_placements.is_empty());
    }

    #[test]
    fn unkeyed_session_placements_follow_nonempty_paths_only() {
        let mut arrangement = ManualArrangement::default();
        let mut page = projection();
        page.points[1].path.clear();
        arrangement.index_points(&page, true);
        arrangement.place(0, ManualPlacement::Loose(Vec3::X));
        arrangement.place(1, ManualPlacement::Loose(Vec3::Y));

        page.points[0].image_id = 10;
        page.points[1].image_id = 11;
        arrangement.index_points(&page, true);
        assert_eq!(
            arrangement.placement(10),
            Some(&ManualPlacement::Loose(Vec3::X))
        );
        assert_eq!(arrangement.placement(11), None);
        let saved = save_contents(&arrangement.snapshot().contents, 0, &page, Vec3::ZERO);
        assert_eq!(saved.images.len(), 1);
        assert_eq!(
            saved.images.get("image_0.png"),
            Some(&SavedPlacement::Loose(Vec3::X.to_array()))
        );
    }

    #[test]
    fn a_view_comes_back_as_it_was_left_and_another_starts_empty() {
        let mut store = ArrangementStore::in_memory();
        let mut arrangement = ManualArrangement::default();
        let projection = projection();
        let origin = Vec3::new(10.0, 0.0, 0.0);
        store.switch_view("first".to_owned(), &mut arrangement, &projection, origin);
        let folder = arrangement.make_folder(ManualPlacement::Loose(Vec3::new(14.0, 1.0, 0.0)));
        arrangement.place(
            1,
            ManualPlacement::InFolder {
                folder: folder.clone(),
                offset: Vec3::X,
            },
        );
        arrangement.place(2, ManualPlacement::Loose(Vec3::new(12.0, 0.0, 0.0)));
        arrangement.rename_folder(&folder, "Kept");

        store.switch_view("second".to_owned(), &mut arrangement, &projection, origin);
        assert_eq!(arrangement.snapshot().contents, ArrangedContents::default());

        store.switch_view("first".to_owned(), &mut arrangement, &projection, origin);
        let contents = arrangement.snapshot().contents;
        // Relative to the new view's origin, where loads start.
        assert_eq!(
            contents.folder_placements.get(&folder),
            Some(&ManualPlacement::Loose(Vec3::new(4.0, 1.0, 0.0)))
        );
        assert_eq!(
            contents.saved_placements.get("image_2.png"),
            Some(&ManualPlacement::Loose(Vec3::new(2.0, 0.0, 0.0)))
        );
        assert_eq!(
            contents.saved_placements.get("image_1.png"),
            Some(&ManualPlacement::InFolder {
                folder: folder.clone(),
                offset: Vec3::X,
            })
        );
        assert_eq!(
            contents.names.get(&folder).map(String::as_str),
            Some("Kept")
        );
        // A folder made next never reuses a kept one's number.
        assert_ne!(
            arrangement.make_folder(ManualPlacement::Loose(Vec3::ZERO)),
            folder
        );
    }

    #[test]
    fn the_file_round_trips() {
        let saved = SavedArrangement {
            images: BTreeMap::from([("a.png".to_owned(), SavedPlacement::Loose([1.0, 2.0, 3.0]))]),
            keyed_images: BTreeMap::new(),
            made_folders: vec![0],
            folders: vec![(
                SavedFolderKey::Manual(0),
                SavedPlacement::InFolder {
                    folder: SavedFolderKey::Group("\u{1f}=2024".to_owned()),
                    offset: [1.0, 0.0, 0.0],
                },
            )],
            deleted_groups: vec!["=x".to_owned()],
            names: vec![(SavedFolderKey::Manual(0), "Mine".to_owned())],
            tag_overrides: vec![(SavedFolderKey::Manual(0), false)],
            folders_made: 1,
        };
        let display = FolderDisplay {
            tags: false,
            close_icons: true,
            backgrounds: false,
        };
        let camera = SavedCamera {
            position: [1.0, 2.0, -3.0],
            yaw: 0.5,
            pitch: -0.25,
            base_speed: 4.0,
        };
        let file = StoreFile::new(
            display,
            BTreeMap::from([("view".to_owned(), saved.clone())]),
            BTreeMap::from([("view".to_owned(), camera)]),
            BTreeMap::from([("view".to_owned(), MigrationOutcome::Partial)]),
            BTreeMap::from([("view".to_owned(), "[null,null]".to_owned())]),
        );
        let text = serde_json::to_string(&file).expect("encodes");
        let read: StoreFile = serde_json::from_str(&text).expect("decodes");
        assert_eq!(read.views.get("view"), Some(&saved));
        assert_eq!(read.cameras.get("view"), Some(&camera));
        assert_eq!(read.partial_baselines, file.partial_baselines);
        assert_eq!(read.display(), display);
        // A file from before the settings existed shows everything.
        let older: StoreFile = serde_json::from_str(r#"{"views": {}}"#).expect("decodes");
        assert_eq!(older.display(), FolderDisplay::default());
    }

    #[test]
    fn view_keys_ignore_root_order() {
        let values = ControlValues::new();
        assert_eq!(
            ArrangementStore::view_key(&["b".to_owned(), "a".to_owned()], &[], &values),
            ArrangementStore::view_key(&["a".to_owned(), "b".to_owned()], &[], &values)
        );
    }

    #[test]
    fn url_catalogs_name_their_own_view_and_folders_keep_theirs() {
        let values = ControlValues::new();
        let roots = ["a".to_owned()];
        let folders_only = ArrangementStore::view_key(&roots, &[], &values);
        assert_eq!(
            folders_only,
            serde_json::to_string(&(roots.to_vec(), &values)).unwrap()
        );
        let one = UrlCatalog::new("https://one.example");
        let two = UrlCatalog::new("https://two.example");
        let with_urls = ArrangementStore::view_key(&roots, &[one.clone(), two.clone()], &values);
        assert_ne!(with_urls, folders_only);
        assert_eq!(
            with_urls,
            ArrangementStore::view_key(&roots, &[two, one.clone()], &values)
        );
        let deeper = UrlCatalog {
            search_depth: 2,
            ..one
        };
        assert_ne!(
            ArrangementStore::view_key(&roots, &[deeper], &values),
            ArrangementStore::view_key(&roots, &[UrlCatalog::new("https://one.example")], &values)
        );
    }

    #[test]
    fn session_view_keys_hold_no_session_and_follow_the_layout() {
        let values = ControlValues::new();
        let shapes = ArrangementStore::session_view_key(
            Some(&view_input("shapes")),
            &["ignored".to_owned()],
            &[],
            &values,
        );
        assert_eq!(shapes, view_input("shapes").canonical_json());
        assert_ne!(
            shapes,
            ArrangementStore::session_view_key(Some(&view_input("embeddings")), &[], &[], &values)
        );
        // A server without view keys keeps the name its view always had.
        assert_eq!(
            ArrangementStore::session_view_key(None, &["a".to_owned()], &[], &values),
            ArrangementStore::view_key(&["a".to_owned()], &[], &values)
        );
    }

    #[test]
    fn embedding_grid_orders_have_distinct_arrangement_keys() {
        let base = view_input("embeddings::embeddings");
        let projection_key =
            ArrangementStore::session_view_key(Some(&base), &[], &[], &ControlValues::new());
        let mut tight = base.clone();
        tight.view_values.insert(
            "embeddings::grid_order".into(),
            ControlValue::Text("tight_neighbors".into()),
        );
        let tight_key =
            ArrangementStore::session_view_key(Some(&tight), &[], &[], &ControlValues::new());
        assert_ne!(projection_key, tight_key);
    }

    #[test]
    fn only_poses_this_run_remembered_are_logged() {
        let mut store = ArrangementStore::in_memory();
        let mut arrangement = ManualArrangement::default();
        let page = projection();
        let view = view_input("shapes").canonical_json();
        // Kept by an earlier run: the camera may not be there now.
        store.cameras.insert(view.clone(), camera(1.0));
        store.switch_view(view, &mut arrangement, &page, Vec3::ZERO);
        assert_eq!(store.current_camera(), Some(camera(1.0)));
        assert_eq!(store.unlogged_camera.take(), None);
        store.remember_camera(camera(1.0));
        assert_eq!(store.unlogged_camera.take(), None, "unchanged");
        store.remember_camera(camera(2.0));
        store.save(false);
        assert_eq!(store.unlogged_camera, None, "logged with the save");
        store.remember_camera(camera(3.0));
        assert_eq!(store.unlogged_camera, Some(camera(3.0)));
    }

    #[test]
    fn layouts_switch_and_restore_their_own_arrangement_and_camera() {
        let mut store = ArrangementStore::in_memory();
        let mut arrangement = ManualArrangement::default();
        let page = projection();
        let shapes = view_input("shapes").canonical_json();
        let dimensions = view_input("dimensions").canonical_json();
        store.switch_view(shapes.clone(), &mut arrangement, &page, Vec3::ZERO);
        arrangement.index_points(&page, true);
        arrangement.place(0, ManualPlacement::Loose(Vec3::X));
        store.remember_camera(camera(1.0));
        store.switch_view(dimensions.clone(), &mut arrangement, &page, Vec3::ZERO);
        arrangement.index_points(&page, true);
        assert_eq!(arrangement.snapshot().contents, ArrangedContents::default());
        assert_eq!(store.current_camera(), None);
        arrangement.place(1, ManualPlacement::Loose(Vec3::Y));
        store.remember_camera(camera(2.0));
        store.switch_view(shapes, &mut arrangement, &page, Vec3::ZERO);
        arrangement.index_points(&page, true);
        assert_eq!(
            arrangement.placement(0),
            Some(&ManualPlacement::Loose(Vec3::X))
        );
        assert_eq!(arrangement.placement(1), None);
        assert_eq!(store.current_camera(), Some(camera(1.0)));
        store.switch_view(dimensions, &mut arrangement, &page, Vec3::ZERO);
        arrangement.index_points(&page, true);
        assert_eq!(
            arrangement.placement(1),
            Some(&ManualPlacement::Loose(Vec3::Y))
        );
        assert_eq!(store.current_camera(), Some(camera(2.0)));
    }

    #[test]
    fn legacy_arrangements_migrate_by_exact_key_and_stay_in_place() {
        let values = ControlValues::from([("seed".to_owned(), ControlValue::Number(3.0))]);
        let legacy = legacy_sources(values.clone());
        let plain = ArrangementStore::view_key(&legacy.roots, &[], &values);
        let mut store = store_with(
            [(plain.clone(), arranged("a.png", [1.0, 0.0, 0.0]))],
            [(plain.clone(), camera(5.0))],
        );
        let view = "new-view".to_owned();
        let mut arrangement = ManualArrangement::default();
        store.switch_view_migrating(
            view.clone(),
            &legacy,
            &LegacyControlIds::shapes(),
            &mut arrangement,
            &projection(),
            Vec3::ZERO,
        );
        assert_eq!(
            store.migration_outcome(&view),
            Some(MigrationOutcome::Migrated)
        );
        assert_eq!(store.current_camera(), Some(camera(5.0)));
        let contents = arrangement.snapshot().contents;
        assert_eq!(
            contents.saved_placements.get("a.png"),
            Some(&ManualPlacement::Loose(Vec3::X))
        );
        assert_eq!(
            contents
                .names
                .get(&FolderKey::Manual(0))
                .map(String::as_str),
            Some("Kept")
        );
        assert!(contents
            .folder_placements
            .contains_key(&FolderKey::Manual(0)));
        // Nothing was removed.
        assert_eq!(
            store.views.get(&plain),
            Some(&arranged("a.png", [1.0, 0.0, 0.0]))
        );
        assert_eq!(store.cameras.get(&plain), Some(&camera(5.0)));
    }

    #[test]
    fn legacy_url_catalog_and_session_wrapped_keys_migrate() {
        let values = ControlValues::new();
        let mut legacy = legacy_sources(values.clone());
        legacy.url_catalogs = vec![UrlCatalog::new("https://one.example")];
        let inner = ArrangementStore::view_key(&legacy.roots, &legacy.url_catalogs, &values);
        let wrapped = serde_json::to_string(&("old-session", &inner)).unwrap();
        let mut store = store_with([(wrapped.clone(), arranged("w.png", [2.0, 0.0, 0.0]))], []);
        store.migrate_legacy("v", &legacy, &LegacyControlIds::shapes());
        assert_eq!(
            store.migration_outcome("v"),
            Some(MigrationOutcome::Migrated)
        );
        assert_eq!(
            store.views.get("v"),
            Some(&arranged("w.png", [2.0, 0.0, 0.0]))
        );
        assert!(store.views.contains_key(&wrapped));
    }

    #[test]
    fn unprefixed_shape_ids_map_to_their_namespaced_ids() {
        let legacy_values = ControlValues::from([
            ("shape".to_owned(), ControlValue::Text("sphere".to_owned())),
            ("seed".to_owned(), ControlValue::Number(7.0)),
            ("other".to_owned(), ControlValue::Bool(true)),
        ]);
        let namespaced = ControlValues::from([
            (
                "shapes::shape".to_owned(),
                ControlValue::Text("sphere".to_owned()),
            ),
            ("shapes::seed".to_owned(), ControlValue::Number(7.0)),
            ("other".to_owned(), ControlValue::Bool(true)),
        ]);
        let legacy = legacy_sources(namespaced);
        let key = ArrangementStore::view_key(&legacy.roots, &[], &legacy_values);
        let mut store = store_with([(key, arranged("s.png", [0.0, 3.0, 0.0]))], []);
        store.migrate_legacy("v", &legacy, &LegacyControlIds::shapes());
        assert_eq!(
            store.migration_outcome("v"),
            Some(MigrationOutcome::Migrated)
        );
        // A manifest can name more ids to map.
        let mut store = store_with(
            [(
                ArrangementStore::view_key(
                    &legacy.roots,
                    &[],
                    &ControlValues::from([("mode".to_owned(), ControlValue::Bool(true))]),
                ),
                arranged("m.png", [0.0; 3]),
            )],
            [],
        );
        let legacy = legacy_sources(ControlValues::from([(
            "plug::mode".to_owned(),
            ControlValue::Bool(true),
        )]));
        store.migrate_legacy(
            "v",
            &legacy,
            &LegacyControlIds::shapes().with_namespace("plug", ["mode"]),
        );
        assert_eq!(
            store.migration_outcome("v"),
            Some(MigrationOutcome::Migrated)
        );
    }

    #[test]
    fn same_sources_under_other_values_wait_for_a_compatible_match() {
        let legacy = legacy_sources(ControlValues::from([(
            "seed".to_owned(),
            ControlValue::Number(1.0),
        )]));
        let other_values = ControlValues::from([("seed".to_owned(), ControlValue::Number(9.0))]);
        let stored = ArrangementStore::view_key(&legacy.roots, &[], &other_values);
        let mut store = store_with([(stored, arranged("p.png", [1.0; 3]))], []);
        store.migrate_legacy("partial", &legacy, &LegacyControlIds::shapes());
        assert_eq!(
            store.migration_outcome("partial"),
            Some(MigrationOutcome::Orphaned)
        );
        assert!(!store.views.contains_key("partial"));

        let unrelated = LegacyViewSources {
            roots: vec!["E:/elsewhere".to_owned()],
            ..default()
        };
        store.migrate_legacy("orphan", &unrelated, &LegacyControlIds::shapes());
        assert_eq!(
            store.migration_outcome("orphan"),
            Some(MigrationOutcome::Orphaned)
        );
        assert!(!store.views.contains_key("orphan"));
    }

    #[test]
    fn a_view_with_an_entry_or_a_recorded_outcome_is_never_migrated_over() {
        let values = ControlValues::new();
        let legacy = legacy_sources(values.clone());
        let plain = ArrangementStore::view_key(&legacy.roots, &[], &values);
        let own = arranged("own.png", [9.0; 3]);
        let mut store = store_with(
            [
                (plain, arranged("old.png", [1.0; 3])),
                ("v".to_owned(), own.clone()),
            ],
            [],
        );
        store.migrate_legacy("v", &legacy, &LegacyControlIds::shapes());
        assert_eq!(store.views.get("v"), Some(&own));
        assert_eq!(store.migration_outcome("v"), None);
        store
            .migrations
            .insert("w".to_owned(), MigrationOutcome::Orphaned);
        store.migrate_legacy("w", &legacy, &LegacyControlIds::shapes());
        assert!(!store.views.contains_key("w"));
    }

    fn keyed(layout: &str, plugin: &str, view_values: ControlValues) -> String {
        ViewKeyInput {
            sources: vec![SourceEntry {
                plugin_id: plugin.to_owned(),
                entry_id: String::new(),
                config: ControlValues::new(),
            }],
            layout_id: layout.to_owned(),
            view_values,
        }
        .canonical_json()
    }

    #[test]
    fn the_dry_run_counts_the_arrangements_and_cameras_a_change_strands() {
        let gone = keyed("embeddings", "core.local_fs", ControlValues::new());
        let kept = keyed("shapes", "core.local_fs", ControlValues::new());
        let control = keyed(
            "shapes",
            "core.local_fs",
            ControlValues::from([("shapes::seed".to_owned(), ControlValue::Number(1.0))]),
        );
        let rekeyed = keyed("shapes", "core.web", ControlValues::new());
        let camera_only = keyed("embeddings", "core.web", ControlValues::new());
        let store = store_with(
            [
                (gone.clone(), arranged("a.png", [0.0; 3])),
                (kept.clone(), arranged("b.png", [0.0; 3])),
                (control.clone(), arranged("c.png", [0.0; 3])),
                (rekeyed.clone(), arranged("d.png", [0.0; 3])),
                ("legacy-key".to_owned(), arranged("e.png", [0.0; 3])),
            ],
            [
                (gone, camera(1.0)),
                (kept, camera(2.0)),
                (camera_only, camera(3.0)),
            ],
        );
        let preview = PluginPreviewResponse {
            proposed_layout_ids: vec!["shapes".to_owned()],
            proposed_view_controls: BTreeMap::from([("shapes".to_owned(), Vec::new())]),
            item_key_scheme_changes: vec!["core.web".to_owned()],
            ..default()
        };
        let loss = store.arrangement_loss(&preview);
        // embeddings (+camera), the dropped control, the re-keyed source, and a
        // camera whose arrangement was empty.
        assert_eq!(
            loss,
            ArrangementLoss {
                arrangements: 3,
                cameras: 2,
                ..default()
            }
        );
        assert_eq!(
            loss.message().as_deref(),
            Some("3 saved arrangements (2 cameras) won't carry over")
        );
        // Keeping everything the views name loses nothing, and the store is
        // never changed, so disabling then enabling restores them.
        let kept_all = PluginPreviewResponse {
            proposed_layout_ids: vec!["shapes".to_owned(), "embeddings".to_owned()],
            ..default()
        };
        assert_eq!(
            store.arrangement_loss(&kept_all),
            ArrangementLoss::default()
        );
        // A change to a layout that does not list its new controls cannot
        // vouch for the arrangements that carry one of them; a listed
        // layout is still matched exactly, and a view with no controls is safe.
        let changing = PluginPreviewResponse {
            changed_layout_ids: vec!["shapes".to_owned()],
            ..kept_all.clone()
        };
        let update = store.arrangement_loss(&changing);
        assert_eq!(
            update,
            ArrangementLoss {
                possible_arrangements: 1,
                ..default()
            }
        );
        assert_eq!(
            update.message().as_deref(),
            Some("1 saved arrangements (0 cameras) may not carry over")
        );
        let known_unchanged = PluginPreviewResponse {
            proposed_view_controls: BTreeMap::from([(
                "shapes".to_owned(),
                vec!["shapes::seed".to_owned()],
            )]),
            ..changing.clone()
        };
        assert_eq!(
            store.arrangement_loss(&known_unchanged),
            ArrangementLoss::default()
        );
        let known_dropped = PluginPreviewResponse {
            proposed_view_controls: BTreeMap::from([("shapes".to_owned(), Vec::new())]),
            ..changing.clone()
        };
        assert_eq!(
            store.arrangement_loss(&known_dropped),
            ArrangementLoss {
                arrangements: 1,
                ..default()
            }
        );
        let mixed = ArrangementLoss {
            arrangements: 2,
            cameras: 1,
            possible_arrangements: 3,
            possible_cameras: 0,
        };
        assert_eq!(
            mixed.message().as_deref(),
            Some(
                "2 saved arrangements (1 cameras) won't carry over; \
                 3 saved arrangements (0 cameras) may not carry over"
            )
        );
        assert_eq!(
            store.arrangement_loss(&PluginPreviewResponse::default()),
            ArrangementLoss::default()
        );
        assert!(store.views.contains_key(&rekeyed));
        assert!(ArrangementLoss::default().message().is_none());
    }

    #[test]
    fn legacy_group_keys_migrate_in_all_folder_references() {
        let key = "=The gallery\x1f#-1\x1f";
        let old = SavedFolderKey::Group(key.into());
        let placement = SavedPlacement::InFolder {
            folder: old.clone(),
            offset: [1., 2., 3.],
        };
        let saved = SavedArrangement {
            images: BTreeMap::from([("image.png".into(), placement.clone())]),
            keyed_images: BTreeMap::from([("item".into(), placement.clone())]),
            folders: vec![(old.clone(), placement)],
            deleted_groups: vec![key.into()],
            names: vec![(old.clone(), "Renamed".into())],
            tag_overrides: vec![(old, true)],
            ..Default::default()
        };
        let mut store = store_with([("legacy".into(), saved.clone())], []);
        let input = view_input("dimensions::dimensions");
        let probe = LegacyAxesProbe {
            legacy_key: "legacy".into(),
            indices: [Some(2), Some(3), None],
            named: [None, None, None],
        };
        let axes = [Some("web.catalog".into()), Some("web.page".into()), None];
        let target = store
            .migrate_legacy_axes(&input, &probe, &axes, false)
            .unwrap();
        let mapped = &store.views[&target];
        let expected = serde_json::json!([
            ["web.catalog", "web.page", "none"],
            ["The gallery", null, null]
        ])
        .to_string();
        let encoded = SavedFolderKey::Group(expected.clone());
        assert_eq!(mapped.deleted_groups, [expected]);
        assert_eq!(mapped.folders[0].0, encoded);
        assert_eq!(mapped.names[0].0, encoded);
        assert_eq!(mapped.tag_overrides[0].0, encoded);
        for placement in [
            &mapped.images["image.png"],
            &mapped.keyed_images["item"],
            &mapped.folders[0].1,
        ] {
            assert!(
                matches!(placement, SavedPlacement::InFolder { folder, .. } if *folder == encoded)
            );
        }
        assert_eq!(store.views["legacy"], saved);
    }

    #[test]
    fn legacy_named_url_axes_use_the_current_alias_in_group_keys() {
        let values = ControlValues::new();
        let mut legacy = legacy_sources(values.clone());
        legacy.url_catalogs = vec![UrlCatalog::new("https://example.test")];
        legacy.url_alias = Some("web".into());
        let old = ArrangementStore::view_key(&legacy.roots, &legacy.url_catalogs, &values);
        let saved = SavedArrangement {
            deleted_groups: vec!["=Gallery\x1f=2\x1f=Linked".into()],
            ..Default::default()
        };
        let mut store = store_with([(old, saved)], []);
        let mut input = view_input("dimensions::dimensions");
        input.view_values = ControlValues::from([
            (
                "dimensions::x_axis".into(),
                ControlValue::Text("std.url_catalog".into()),
            ),
            (
                "dimensions::y_axis".into(),
                ControlValue::Text("url-catalog.page".into()),
            ),
            (
                "dimensions::z_axis".into(),
                ControlValue::Text("std.url_linked_page".into()),
            ),
        ]);
        let target = input.canonical_json();
        store.migrate_legacy(&target, &legacy, &LegacyControlIds::shapes());
        assert_eq!(
            store.views[&target].deleted_groups,
            [serde_json::json!([
                ["web.catalog", "web.page", "web.linked_page"],
                ["Gallery", "2", "Linked"]
            ])
            .to_string()]
        );
    }

    #[test]
    fn a_late_axis_answer_replaces_a_partial_copy_only_while_it_reads_as_copied() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Meanwhile {
            Nothing,
            MovedAnImage,
            MovedTheCamera,
            ClearedEverything,
        }
        let legacy = legacy_sources(ControlValues::new());
        let numbered = ArrangementStore::view_key(
            &legacy.roots,
            &[],
            &ControlValues::from([("x".to_owned(), ControlValue::Text("0".into()))]),
        );
        // A fuller older entry that older builds copied based on sources alone.
        let fuller = ArrangementStore::view_key(
            &legacy.roots,
            &[],
            &ControlValues::from([("other".to_owned(), ControlValue::Bool(true))]),
        );
        let mut guess = arranged("image_1.png", [5.0; 3]);
        guess
            .images
            .insert("image_2.png".to_owned(), SavedPlacement::Loose([6.0; 3]));
        let axes = [Some("std.created_at".to_owned()), None, None];
        let mut input = view_input("dimensions::dimensions");
        input.view_values.insert(
            "dimensions::x_axis".to_owned(),
            ControlValue::Text("std.created_at".to_owned()),
        );
        let view = input.canonical_json();

        for meanwhile in [
            Meanwhile::Nothing,
            Meanwhile::MovedAnImage,
            Meanwhile::MovedTheCamera,
            Meanwhile::ClearedEverything,
        ] {
            let mut store = store_with(
                [
                    (numbered.clone(), arranged("image_0.png", [1.0; 3])),
                    (fuller.clone(), guess.clone()),
                ],
                [
                    (numbered.clone(), camera(1.0)),
                    (fuller.clone(), camera(5.0)),
                ],
            );
            store.insert_test_partial(&view, &fuller);
            let mut arrangement = ManualArrangement::default();
            let page = projection();
            store.switch_view_migrating(
                view.clone(),
                &legacy,
                &LegacyControlIds::shapes(),
                &mut arrangement,
                &page,
                Vec3::ZERO,
            );
            assert_eq!(
                store.migration_outcome(&view),
                Some(MigrationOutcome::Partial)
            );
            arrangement.index_points(&page, true);
            let probe = store
                .legacy_axes_probes(&view, &legacy)
                .pop()
                .expect("numbered axes");

            match meanwhile {
                Meanwhile::Nothing => {}
                Meanwhile::MovedAnImage => {
                    arrangement.place(1, ManualPlacement::Loose(Vec3::splat(9.0)));
                }
                Meanwhile::MovedTheCamera => store.remember_camera(camera(9.0)),
                Meanwhile::ClearedEverything => {
                    arrangement.clear();
                    store.cameras.remove(&view);
                }
            }
            // The save loop runs before the answer arrives.
            store.keep(&arrangement, &page, Vec3::ZERO);
            store.save(false);
            let unchanged = store.unchanged_since_kept(&arrangement);
            assert!(unchanged);
            let edited = store.entry_json(&view);

            let target = store.migrate_legacy_axes(&input, &probe, &axes, unchanged);
            if meanwhile == Meanwhile::Nothing {
                assert_eq!(target.as_deref(), Some(view.as_str()));
                assert_eq!(store.views.get(&view), store.views.get(&numbered));
                assert_eq!(store.cameras.get(&view), Some(&camera(1.0)));
            } else {
                assert_eq!(target, None, "{meanwhile:?}");
                assert_eq!(store.entry_json(&view), edited, "{meanwhile:?}");
            }
        }
    }
}
