//! Files the viewer cannot show: why, and the FAILED card each one gets.
//!
//! A decode that fails names its [`FileProblem`]. [`show_broken_files`] then
//! draws the item as a status card, the one a host's failed item has, so the
//! item keeps its place, its tile in the shared atlas and its right-click
//! menu. The card says the reason alone, so that drawing it is done once for
//! every file that failed the same way. Each card still has a tile of its own.
//!
//! A card stands for one version of a file. A new media revision, a reloaded
//! catalog or "Try again" in the menu reads the file anew. A video stays a
//! video behind its card: FFmpeg says the same of a bad file and of a good one
//! on a disk that went away, so it can be played for another try.

use std::collections::HashMap;
use std::fs;
use std::io::{self, Read};
use std::path::Path;
use std::sync::Arc;

use bevy::prelude::*;
use image::error::{ImageError, ImageFormatHint, UnsupportedError, UnsupportedErrorKind};
use image::ImageFormat;
use spatial_viewer_ui::{BillboardControls, BillboardStats, ScoreHudState};

use crate::base_atlas::point_visual_hash;
use crate::catalog_load::{SceneReloadAssets, SceneReloadQueries};
use crate::components::{NEEDS_FFMPEG, VIDEOS_NEED_FFMPEG};
use crate::ffmpeg_pipe::CommandTimedOut;
use crate::image_loading::{BillboardPoint, ImageLoadingState, PreparedPendingIndex};
use crate::kind_tile::{StatusCardFace, StatusCardKind, TileFace, TILE_SIDE};
use crate::manual_spacing::ImagePointIndex;
use crate::media_decode::MAX_IMAGE_FILE_BYTES;
use crate::point_cloud::PointCloud;
use crate::ExplorerScene;

/// Broken files named in the log per catalog. The rest are only counted, on
/// their cards.
const LOGGED_PROBLEMS: usize = 20;
/// Longest cause kept from a decoder, in characters.
const CAUSE_CHARS: usize = 240;
const CAUSE_LINES: usize = 2;

/// What the file that failed is to its item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FileRole {
    Image,
    Video,
    /// A picture that stands for the item, whose own file may be fine.
    Preview,
}

impl FileRole {
    pub(crate) fn of(point: &BillboardPoint) -> Self {
        if point.decodes_video_still() {
            Self::Video
        } else if point.display_face_path.as_deref() == Some(&*point.path) {
            Self::Image
        } else {
            Self::Preview
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
            Self::Preview => "preview",
        }
    }
}

/// Why a file cannot be shown. Holds no path but in `log`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FileProblem {
    /// A few words, for the card.
    pub short: Arc<str>,
    /// The same as a sentence.
    pub explanation: String,
    /// What the decoder said, in short, when that says more.
    pub cause: Option<String>,
    /// All it said.
    full_cause: Option<String>,
    /// The type of an image the viewer does not open for its type.
    pub format: Option<String>,
    /// The whole error, until it is logged.
    log: String,
}

/// What a [`FileProblem`] says, before what the decoder said.
struct Reason {
    short: String,
    explanation: String,
}

impl Reason {
    fn new(short: impl Into<String>, explanation: impl Into<String>) -> Self {
        Self {
            short: short.into(),
            explanation: explanation.into(),
        }
    }
}

impl FileProblem {
    /// Reads the file's state on disk, so it runs where the decode did.
    pub(crate) fn new(error: &anyhow::Error, path: &Path, role: FileRole) -> Self {
        // A disk that kept FFmpeg waiting would keep this waiting too, with
        // no limit.
        let access = match error.downcast_ref::<CommandTimedOut>() {
            Some(_) => None,
            None => access_problem(error, path, role),
        };
        let full_cause = match access {
            Some(_) => None,
            None => cause_of(error, path),
        };
        let cause = match role {
            FileRole::Video => full_cause.clone(),
            FileRole::Image | FileRole::Preview => full_cause.as_deref().and_then(short_cause),
        };
        let reason = access.unwrap_or_else(|| match role {
            FileRole::Video => video_problem(error),
            FileRole::Image | FileRole::Preview => image_problem(error, path, role.name()),
        });
        Self {
            short: reason.short.into(),
            explanation: reason.explanation,
            cause,
            full_cause,
            format: unsupported(error)
                .filter(|_| role == FileRole::Image)
                .and_then(|unsupported| format_of(unsupported, path)),
            log: format!("{error:#}"),
        }
    }

    /// The decoder itself crashed on the file.
    pub(crate) fn decoder_crash(role: FileRole) -> Self {
        let name = role.name();
        Self {
            short: format!("{} can't be opened", capitalized(name)).into(),
            explanation: format!("The viewer hit an error of its own while opening the {name}."),
            cause: None,
            full_cause: None,
            format: None,
            log: "decode worker panicked".to_owned(),
        }
    }

    /// What the card's menu says and all the decoder said, on one line.
    pub(crate) fn full_text(&self) -> String {
        match &self.full_cause {
            Some(cause) => format!("{} ({cause})", self.explanation),
            None => self.explanation.clone(),
        }
    }
}

/// Why a Hero decode ended without a picture.
#[derive(Debug)]
pub(crate) enum LoadError {
    /// The load was given up; the file may be fine.
    Stopped(&'static str),
    File(FileProblem),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Stopped(reason) => reason,
            Self::File(problem) => &problem.log,
        })
    }
}

fn capitalized(word: &str) -> String {
    let mut characters = word.chars();
    characters.next().map_or_else(String::new, |first| {
        first.to_uppercase().chain(characters).collect()
    })
}

/// What keeps the file from being read at all, whatever is in it.
fn access_problem(error: &anyhow::Error, path: &Path, role: FileRole) -> Option<Reason> {
    let noun = match role {
        FileRole::Preview => "preview",
        FileRole::Image | FileRole::Video => "file",
    };
    let of_error = |error: &io::Error| match error.kind() {
        io::ErrorKind::NotFound => Reason::new(
            format!("{} is missing", capitalized(noun)),
            format!(
                "The {noun} is no longer where it was. It may have been moved, renamed or deleted."
            ),
        ),
        io::ErrorKind::PermissionDenied => Reason::new(
            format!("No permission to open the {noun}"),
            format!("You don't have permission to open this {noun}."),
        ),
        _ => unreachable_file(noun),
    };
    let link = fs::symlink_metadata(path);
    let metadata = match fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) => return Some(of_error(&error)),
    };
    // Images are opened without following links.
    if role != FileRole::Video && link.is_ok_and(|link| link.file_type().is_symlink()) {
        return Some(Reason::new(
            "Links are not opened",
            format!("This {noun} is a link to another file. The viewer opens only real files."),
        ));
    }
    if !metadata.is_file() {
        return None;
    }
    if metadata.len() == 0 {
        return Some(Reason::new(
            format!("{} is empty", capitalized(noun)),
            format!("The {noun} holds no data (0 bytes)."),
        ));
    }
    if let Err(error) = fs::File::open(path).and_then(|mut file| file.read(&mut [0])) {
        return Some(of_error(&error));
    }
    if role == FileRole::Video {
        return None;
    }
    if metadata.len() > MAX_IMAGE_FILE_BYTES {
        return Some(too_large(role.name()));
    }
    // An image is decoded from memory, so an error of the decoder's own is not
    // the disk's.
    let of_disk = image_error(error).is_none();
    let read_error = error.chain().find_map(|cause| cause.downcast_ref());
    read_error.filter(|_| of_disk).map(of_error)
}

fn unreachable_file(noun: &str) -> Reason {
    Reason::new(
        format!("{} can't be reached", capitalized(noun)),
        format!("The disk or network the {noun} is on may be unavailable."),
    )
}

fn too_large(name: &str) -> Reason {
    Reason::new(
        format!("{} is too large to open", capitalized(name)),
        format!("The {name} is larger than the viewer can open."),
    )
}

fn image_error(error: &anyhow::Error) -> Option<&ImageError> {
    error.chain().find_map(|cause| cause.downcast_ref())
}

fn unsupported(error: &anyhow::Error) -> Option<&UnsupportedError> {
    match image_error(error) {
        Some(ImageError::Unsupported(unsupported)) => Some(unsupported),
        _ => None,
    }
}

fn format_of(unsupported: &UnsupportedError, path: &Path) -> Option<String> {
    match unsupported.format_hint() {
        ImageFormatHint::Exact(format) => Some(image_format_name(format)),
        _ => path
            .extension()
            .map(|extension| extension.to_string_lossy().to_uppercase())
            .filter(|extension| (1..=5).contains(&extension.chars().count())),
    }
}

fn image_problem(error: &anyhow::Error, path: &Path, name: &str) -> Reason {
    match image_error(error) {
        Some(ImageError::Unsupported(unsupported)) => {
            match (unsupported.kind(), format_of(unsupported, path)) {
                (UnsupportedErrorKind::Format(_), Some(format)) => Reason::new(
                    format!("{format} files are not supported"),
                    format!(
                        "The viewer opens PNG, JPEG, WebP and BMP images, but not {format} files."
                    ),
                ),
                (UnsupportedErrorKind::Format(_), None) => Reason::new(
                    "File type is not supported",
                    "The viewer opens PNG, JPEG, WebP and BMP images. This is another type of file.",
                ),
                (_, format) => {
                    let format = format.unwrap_or_else(|| name.to_owned());
                    Reason::new(
                        format!("This kind of {format} is not supported"),
                        format!("This {format} uses a feature the viewer doesn't support."),
                    )
                }
            }
        }
        Some(ImageError::Limits(_)) => too_large(name),
        Some(_) => Reason::new(
            format!("{} is damaged or incomplete", capitalized(name)),
            format!("The {name} is damaged or incomplete, so it can't be opened."),
        ),
        None => not_opened(name),
    }
}

fn not_opened(name: &str) -> Reason {
    Reason::new(
        format!("{} can't be opened", capitalized(name)),
        format!("The {name} could not be opened."),
    )
}

pub(crate) fn is_not_found(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause
            .downcast_ref::<io::Error>()
            .is_some_and(|error| error.kind() == io::ErrorKind::NotFound)
    })
}

fn video_problem(error: &anyhow::Error) -> Reason {
    if error.downcast_ref::<CommandTimedOut>().is_some() {
        return Reason::new(
            "Video took too long to open",
            "Opening the video took too long, so the viewer gave up.",
        );
    }
    if is_not_found(error) {
        // The video is there, so what is missing is the program.
        return Reason::new(NEEDS_FFMPEG, VIDEOS_NEED_FFMPEG);
    }
    let said = format!("{error:#}");
    if said.contains("matches no streams") {
        Reason::new(
            "No picture in this video",
            "The file has no video track to show.",
        )
    } else if said.contains("Input/output error") {
        unreachable_file("file")
    } else if said.contains("Invalid data found") {
        Reason::new(
            "Video is damaged or not supported",
            "The video is damaged, or in a format FFmpeg can't open.",
        )
    } else {
        not_opened(FileRole::Video.name())
    }
}

/// What the decoder said, without the file's path or ffmpeg's own prefixes.
fn cause_of(error: &anyhow::Error, path: &Path) -> Option<String> {
    let wrong_type = unsupported(error)
        .is_some_and(|error| matches!(error.kind(), UnsupportedErrorKind::Format(_)));
    if wrong_type || is_not_found(error) {
        // Says no more than the explanation.
        return None;
    }
    let said = image_error(error)
        .map_or_else(|| error.root_cause().to_string(), ToString::to_string)
        .replace(&*path.to_string_lossy(), "the file");
    let said = said
        .strip_prefix("ffmpeg failed for the file: ")
        .unwrap_or(&said);
    let mut lines: Vec<&str> = Vec::new();
    for line in said.lines() {
        // `[mov,mp4,m4a @ 0x55d0c8] moov atom not found`
        let line = match line
            .strip_prefix('[')
            .and_then(|line| line.split_once("] "))
        {
            Some((context, message)) if context.contains(" @ 0x") => message,
            _ => line,
        }
        .trim();
        // The first lines name the fault; the rest repeat that opening failed.
        let repeats = line.starts_with("Error opening input") && !lines.is_empty();
        if !line.is_empty() && !repeats && lines.len() < CAUSE_LINES {
            lines.push(line);
        }
    }
    let said = lines.join("; ");
    let kept: String = said.chars().take(CAUSE_CHARS).collect();
    match (kept.is_empty(), kept.len() < said.len()) {
        (true, _) => None,
        (false, true) => Some(format!("{kept}\u{2026}")),
        (false, false) => Some(kept),
    }
}

/// `CRC error` of `Format error decoding Png: CRC error: expected 0x5a have
/// 0x3c while decoding ChunkType { .. } chunk.` Nothing when even the start is
/// a dump of values.
fn short_cause(cause: &str) -> Option<String> {
    let named = match cause.split_once(": ") {
        Some((wrapper, named)) if wrapper.starts_with("Format error decoding") => named,
        _ => cause,
    };
    let short = named.split(':').next()?;
    (!short.contains('{')).then(|| short.trim_end_matches('.').to_owned())
}

/// `PNG`, `JPEG`, `X-ICON`: what its media type calls it.
pub(crate) fn image_format_name(format: ImageFormat) -> String {
    let media_type = format.to_mime_type();
    media_type
        .strip_prefix("image/")
        .unwrap_or(media_type)
        .to_uppercase()
}

/// A file that failed, and the version of it that did.
struct BrokenFile {
    visual_hash: u64,
    problem: FileProblem,
}

/// The files of the catalog that failed, by the image id of their item.
#[derive(Default)]
pub(crate) struct BrokenFiles {
    files: HashMap<usize, BrokenFile>,
    /// Failed since the cards were last brought up to date, with the visual
    /// hash of what was decoded.
    found: Vec<(usize, u64, FileProblem)>,
    retried: Vec<usize>,
    logged: usize,
}

impl BrokenFiles {
    pub(crate) fn len(&self) -> usize {
        self.files.len()
    }

    pub(crate) fn note(&mut self, image_id: usize, visual_hash: u64, problem: FileProblem) {
        self.found.push((image_id, visual_hash, problem));
    }

    pub(crate) fn problem(&self, image_id: usize) -> Option<&FileProblem> {
        self.files.get(&image_id).map(|file| &file.problem)
    }

    /// Reads the file again.
    pub(crate) fn retry(&mut self, image_id: usize) {
        self.retried.push(image_id);
    }

    /// Draws `point`, fresh from the catalog, as its card while the file it
    /// names is one that failed, and forgets the failure once it is not.
    pub(crate) fn mark(&mut self, point: &mut BillboardPoint) {
        let Some(file) = self.files.get(&point.image_id) else {
            return;
        };
        if point.tile.is_some() || point_visual_hash(point) != file.visual_hash {
            self.files.remove(&point.image_id);
            return;
        }
        point.tile = Some(TileFace::StatusCard(StatusCardFace::new(
            StatusCardKind::Failed,
            file.problem.short.clone(),
            None,
        )));
        point.source_size = Some(UVec2::splat(TILE_SIDE));
    }

    /// Forgets the files of the items `is_present` does not have.
    pub(crate) fn retain(&mut self, is_present: impl Fn(usize) -> bool) {
        self.files.retain(|&image_id, _| is_present(image_id));
    }

    /// [`Self::mark`] for a whole new layout of the catalog, and for the index
    /// built from it ahead.
    pub(crate) fn mark_all(
        &mut self,
        points: &mut [BillboardPoint],
        pending: &mut PreparedPendingIndex,
    ) {
        if self.files.is_empty() {
            return;
        }
        for image_id in self.files.keys().copied().collect::<Vec<_>>() {
            pending.change(image_id, |point| self.mark(point));
        }
        for point in points {
            self.mark(point);
        }
    }

    /// Takes the whole error off `problem`: FFmpeg can say a lot, and a card
    /// may stand for as long as the catalog.
    fn log(&mut self, image_id: usize, problem: &mut FileProblem) {
        let error = std::mem::take(&mut problem.log);
        // Said once, for all of them, as FFmpeg was looked for.
        if &*problem.short == NEEDS_FFMPEG {
            return;
        }
        self.logged += 1;
        if self.logged <= LOGGED_PROBLEMS {
            eprintln!("Failed to load image {image_id}: {error}");
        }
        if self.logged == LOGGED_PROBLEMS {
            eprintln!("Further files that fail are not logged; their cards say why.");
        }
    }
}

/// Gives the files that failed since the last frame their cards, and takes
/// the cards off those to try again.
#[allow(clippy::too_many_arguments)]
pub(crate) fn show_broken_files(
    mut commands: Commands,
    mut scene: ResMut<ExplorerScene>,
    mut loading: ResMut<ImageLoadingState>,
    mut cloud: ResMut<PointCloud>,
    mut stats: ResMut<BillboardStats>,
    mut assets: SceneReloadAssets,
    mut queries: SceneReloadQueries,
    index: Option<Res<ImagePointIndex>>,
    controls: Res<BillboardControls>,
    score_hud: Option<Res<ScoreHudState>>,
) {
    if let Some(loader) = assets.base_loader.as_deref_mut() {
        for (image_id, visual_hash, problem) in loader.take_problems() {
            loading.broken.note(image_id, visual_hash, problem);
        }
    }
    if loading.broken.found.is_empty() && loading.broken.retried.is_empty() {
        return;
    }
    let found = std::mem::take(&mut loading.broken.found);
    let mut changed = std::mem::take(&mut loading.broken.retried);
    for image_id in &changed {
        loading.broken.files.remove(image_id);
        loading.forget_failure(*image_id);
    }
    for (image_id, visual_hash, mut problem) in found {
        let shown = index
            .as_deref()
            .and_then(|index| scene.image_points.get(index.get(image_id)?));
        // The item changed since, or another tier's decode said so first.
        if shown
            .filter(|point| point.tile.is_none() && point_visual_hash(point) == visual_hash)
            .is_none()
            || loading.broken.files.contains_key(&image_id)
        {
            continue;
        }
        loading.broken.log(image_id, &mut problem);
        // What another tier did decode is a better picture than a card.
        let has_tile = assets
            .base_atlas
            .as_deref()
            .is_some_and(|atlas| atlas.has_any_tile(image_id));
        if has_tile || loading.shows_newest(image_id) {
            continue;
        }
        let file = BrokenFile {
            visual_hash,
            problem,
        };
        loading.broken.files.insert(image_id, file);
        changed.push(image_id);
    }
    let edits = changed
        .into_iter()
        .filter_map(|image_id| {
            let slots = queries.metadata_slots.as_deref()?;
            let point = slots.point(&scene.projection, image_id)?;
            Some((image_id, point.coordinate_labels.clone()))
        })
        .collect::<HashMap<_, _>>();
    if edits.is_empty() {
        return;
    }
    let strength = score_hud
        .as_deref()
        .map_or(0.0, |hud| crate::scores::effective_strength(hud, &controls));
    queries.patch_point_metadata(
        &mut commands,
        &mut scene,
        &mut loading,
        &mut cloud,
        &mut stats,
        &mut assets,
        edits,
        strength,
    );
}

#[cfg(test)]
mod tests {
    use bevy::ecs::system::RunSystemOnce;
    use image::codecs::png::PngEncoder;
    use image::error::DecodingError;
    use image::ImageEncoder;
    use spatial_viewer_ui::{ControlPanelState, NavigationSettings, NavigationTargets};

    use super::*;
    use crate::axis_gizmo::AxisGizmoLabels;
    use crate::catalog_load::tests::{catalog_app, test_snapshot};
    use crate::catalog_load::{apply_projection_to_scene, PreparedProjection};
    use crate::ffmpeg_pipe::test_support::TempDirGuard;
    use crate::folders::{FolderScene, FolderViewState, ManualArrangement};
    #[cfg(unix)]
    use crate::media_decode::VideoStillFfmpegGuard;
    use crate::media_decode::{decode_video_still, open_image_dynamic};
    use crate::point_cloud::ViewBounds;

    fn png() -> Vec<u8> {
        let mut bytes = Vec::new();
        let pixels: Vec<u8> = (0..64 * 64 * 3).map(|i| (i * 7 % 251) as u8).collect();
        PngEncoder::new(&mut bytes)
            .write_image(&pixels, 64, 64, image::ExtendedColorType::Rgb8)
            .unwrap();
        bytes
    }

    #[test]
    fn a_card_names_what_is_wrong_with_the_file_and_never_its_path() {
        let folder = TempDirGuard::new("broken_files");
        let png = png();
        #[cfg_attr(not(unix), expect(unused_mut))]
        let mut unreadable = vec![
            ("missing.png", None, "File is missing"),
            ("empty.png", Some(&[][..]), "File is empty"),
            (
                "cut.png",
                Some(&png[..png.len() / 2]),
                "Image is damaged or incomplete",
            ),
            (
                "text.jpg",
                Some(b"not a picture"),
                "Image is damaged or incomplete",
            ),
            (
                "moving.gif",
                Some(b"GIF89a\x01\0\x01\0\0\0\0;"),
                "GIF files are not supported",
            ),
            (
                "scan.heic",
                Some(b"\0\0\0\x18ftypheic"),
                "HEIC files are not supported",
            ),
        ];
        // Whoever runs the tests may be allowed to read everything.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let path = folder.path().join("locked.png");
            fs::write(&path, &png).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o000)).unwrap();
            if fs::File::open(&path).is_err() {
                unreadable.push(("locked.png", None, "No permission to open the file"));
            }
        }
        for (name, contents, short) in unreadable {
            let path = folder.path().join(name);
            if let Some(contents) = contents {
                fs::write(&path, contents).unwrap();
            }
            let error = open_image_dynamic(&path).expect_err(name);
            let problem = FileProblem::new(&error, &path, FileRole::Image);
            assert_eq!(&*problem.short, short, "{name}: {error:#}");
            // It all fits on the card.
            let lines = crate::kind_tile::wrap_label(short);
            assert_eq!(lines.join(" "), short);
            let folder = folder.path().to_string_lossy();
            assert!(!problem.full_text().contains(&*folder), "{problem:?}");
        }
    }

    #[test]
    fn the_menu_has_the_cause_in_short_and_a_copy_has_it_all() {
        let folder = TempDirGuard::new("broken_cause");
        let path = folder.path().join("corrupt.png");
        let mut damaged = png();
        let middle = damaged.len() / 2;
        damaged[middle] ^= 0xff;
        fs::write(&path, damaged).unwrap();
        let error = open_image_dynamic(&path).unwrap_err();
        let problem = FileProblem::new(&error, &path, FileRole::Image);
        assert_eq!(problem.cause.as_deref(), Some("CRC error"));
        assert!(problem.full_text().contains("expected 0x"), "{problem:?}");

        for (said, short) in [
            ("Invalid PNG signature.", Some("Invalid PNG signature")),
            ("unexpected end of file", Some("unexpected end of file")),
            (
                "Chunk ChunkType { type: IDAT } is invalid after IDAT chunk.",
                None,
            ),
        ] {
            assert_eq!(short_cause(said).as_deref(), short);
        }

        // FFmpeg repeats that opening failed, after what made it fail.
        let cause = |said: &str| {
            let error = anyhow::anyhow!("ffmpeg failed for {}: {said}", path.display());
            cause_of(&error, &path)
        };
        let failed =
            "[in#0 @ 0x55d0] Error opening input: Invalid data found when processing input\n\
                      Error opening input file corrupt.png.\n";
        assert_eq!(
            cause(&format!("[in#0 @ 0x55d0] moov atom not found\n{failed}")).as_deref(),
            Some("moov atom not found")
        );
        assert_eq!(
            cause(failed).as_deref(),
            Some("Error opening input: Invalid data found when processing input")
        );
    }

    #[test]
    fn a_broken_video_says_so_without_ffmpegs_own_prefixes() {
        if std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .is_err()
        {
            eprintln!("Skipping without ffmpeg");
            return;
        }
        let folder = TempDirGuard::new("broken_videos");
        let path = folder.path().join("clip.mp4");
        fs::write(
            &path,
            [b"\0\0\0\x18ftypisom".as_slice(), &[7; 400]].concat(),
        )
        .unwrap();
        #[cfg(unix)]
        let guard = VideoStillFfmpegGuard::new("ffmpeg", std::time::Duration::from_secs(60));
        let error = decode_video_still(&path, 0.0, 64).expect_err("not a video");
        let problem = FileProblem::new(&error, &path, FileRole::Video);
        assert_eq!(&*problem.short, "Video is damaged or not supported");
        let text = problem.full_text();
        assert!(text.ends_with("(moov atom not found)"), "{text}");
        assert!(!text.contains(" @ 0x"), "{text}");
        assert!(!text.contains(&*folder.path().to_string_lossy()), "{text}");

        #[cfg(unix)]
        {
            drop(guard);
            let _guard = VideoStillFfmpegGuard::new(
                folder.path().join("no-ffmpeg"),
                std::time::Duration::from_secs(60),
            );
            let error = decode_video_still(&path, 0.0, 64).expect_err("no ffmpeg");
            let problem = FileProblem::new(&error, &path, FileRole::Video);
            assert_eq!(&*problem.short, "Needs FFmpeg to play");
        }
    }

    #[test]
    fn a_disk_that_went_away_is_not_a_damaged_file() {
        let folder = TempDirGuard::new("unreachable");
        let path = folder.path().join("clip.mp4");
        fs::write(&path, b"a video").unwrap();
        let short = |error: anyhow::Error, path: &Path, role: FileRole| {
            FileProblem::new(&error, path, role).short.to_string()
        };
        let disk_error = || io::Error::other("the share is gone");
        let read = anyhow::Error::from(disk_error()).context("failed to read image");
        assert_eq!(short(read, &path, FileRole::Image), "File can't be reached");
        // One the decoder makes of what was read is not the disk's.
        let cut_off = io::Error::from(io::ErrorKind::UnexpectedEof);
        let hint = ImageFormatHint::Exact(ImageFormat::Png);
        let decoded = ImageError::Decoding(DecodingError::new(hint, cut_off));
        assert_eq!(
            short(decoded.into(), &path, FileRole::Image),
            "Image is damaged or incomplete"
        );
        let ffmpeg = || anyhow::anyhow!("ffmpeg failed: Not a directory");
        // Neither a missing file nor one there is no permission for.
        #[cfg(unix)]
        assert_eq!(
            short(ffmpeg(), &path.join("clip.mp4"), FileRole::Video),
            "File can't be reached"
        );
        let said = anyhow::anyhow!("ffmpeg failed: Error opening input: Input/output error");
        assert_eq!(short(said, &path, FileRole::Video), "File can't be reached");
        assert_eq!(
            short(ffmpeg(), &path, FileRole::Video),
            "Video can't be opened"
        );
        // Without a look at the disk, which would find nothing here.
        let timed_out = anyhow::Error::from(CommandTimedOut).context("ffmpeg timed out");
        assert_eq!(
            short(timed_out, &folder.path().join("gone.mp4"), FileRole::Video),
            "Video took too long to open"
        );
    }

    fn broken_app(folder: &TempDirGuard) -> (App, impl Fn(&mut App, &[usize], u64, bool)) {
        let path = folder.path().join("clip.mp4");
        fs::write(&path, b"a video").unwrap();
        let (app, ..) = catalog_app();
        let send = move |app: &mut App, ids: &[usize], media_rev: u64, reset: bool| {
            let points: Vec<_> = ids.iter().map(|&id| (id, [id as f32; 3])).collect();
            let mut snapshot = test_snapshot(&points, false);
            for point in &mut snapshot.projection.points {
                point.path = path.to_string_lossy().into_owned();
                point.media_type = "video".to_owned();
                point.media_rev = media_rev;
            }
            let input = FolderViewState::default().layout_input(
                10.0,
                &FolderScene::default(),
                &ManualArrangement::default(),
            );
            let mut prepared = Some(PreparedProjection::new(snapshot, &input));
            let apply = move |mut commands: Commands,
                              mut scene: ResMut<ExplorerScene>,
                              mut controls: ResMut<ControlPanelState>,
                              billboard_controls: Res<BillboardControls>,
                              mut loading: ResMut<ImageLoadingState>,
                              mut navigation: ResMut<NavigationSettings>,
                              mut targets: ResMut<NavigationTargets>,
                              mut stats: ResMut<BillboardStats>,
                              mut cloud: ResMut<PointCloud>,
                              mut view_bounds: ResMut<ViewBounds>,
                              mut gizmo_labels: ResMut<AxisGizmoLabels>,
                              mut assets: SceneReloadAssets,
                              mut queries: SceneReloadQueries| {
                apply_projection_to_scene(
                    &mut commands,
                    &mut scene,
                    &mut controls,
                    &billboard_controls,
                    &mut loading,
                    &mut navigation,
                    &mut targets,
                    &mut stats,
                    &mut cloud,
                    &mut view_bounds,
                    &mut gizmo_labels,
                    &mut assets,
                    &mut queries,
                    prepared.take().expect("the system runs once"),
                    reset,
                    false,
                    None,
                );
            };
            app.world_mut().run_system_once(apply).unwrap();
        };
        (app, send)
    }

    fn drawn(app: &App, image_id: usize) -> BillboardPoint {
        let scene = app.world().resource::<ExplorerScene>();
        let mut points = scene.image_points.iter();
        points
            .find(|point| point.image_id == image_id)
            .unwrap()
            .clone()
    }

    fn card(app: &App) -> Option<String> {
        let tile = drawn(app, 1).tile?;
        assert_eq!(tile.badge(), "FAILED");
        Some(tile.label().to_owned())
    }

    fn fail(app: &mut App, error: &anyhow::Error) {
        let point = drawn(app, 1);
        let problem = FileProblem::new(error, Path::new(&*point.path), FileRole::Video);
        let visual_hash = point_visual_hash(&point);
        let mut loading = app.world_mut().resource_mut::<ImageLoadingState>();
        // Both tiers report the one file.
        loading.broken.note(1, visual_hash, problem.clone());
        loading.broken.note(1, visual_hash, problem);
        app.world_mut().run_system_once(show_broken_files).unwrap();
    }

    fn bad_file() -> anyhow::Error {
        anyhow::anyhow!("ffmpeg failed: Invalid data found when processing input")
    }

    #[test]
    fn a_broken_file_has_a_card_until_it_changes_or_is_tried_again() {
        let folder = TempDirGuard::new("broken_card");
        let (mut app, send) = broken_app(&folder);
        let damaged = Some("Video is damaged or not supported".to_owned());

        send(&mut app, &[1, 2], 0, false);
        assert_eq!(card(&app), None);
        fail(&mut app, &bad_file());
        assert_eq!(card(&app), damaged);
        assert_eq!(
            drawn(&app, 1).source_size,
            Some(UVec2::splat(TILE_SIDE)),
            "a card costs a card's texture"
        );
        assert!(drawn(&app, 2).tile.is_none());

        // A new layout keeps the card; a new version of the file drops it.
        send(&mut app, &[1, 2], 0, false);
        assert_eq!(card(&app), damaged);
        let loading = app.world().resource::<ImageLoadingState>();
        let to_load = loading.pending_point(1).unwrap();
        assert!(to_load.tile.is_some(), "the file would be read again");
        send(&mut app, &[1, 2], 1, false);
        assert_eq!(card(&app), None);

        fail(&mut app, &bad_file());
        assert_eq!(card(&app), damaged);
        let mut loading = app.world_mut().resource_mut::<ImageLoadingState>();
        loading.broken.retry(1);
        app.world_mut().run_system_once(show_broken_files).unwrap();
        assert_eq!(card(&app), None);
    }

    #[test]
    fn a_video_stays_one_after_a_failure_of_any_kind() {
        let folder = TempDirGuard::new("broken_video");
        let (mut app, send) = broken_app(&folder);
        for (media_rev, error) in [
            bad_file(),
            CommandTimedOut.into(),
            anyhow::anyhow!("ffmpeg failed: Stream map '' matches no streams."),
            io::Error::from(io::ErrorKind::NotFound).into(),
            io::Error::other("the share is gone").into(),
        ]
        .into_iter()
        .enumerate()
        {
            send(&mut app, &[1, 2], media_rev as u64, false);
            fail(&mut app, &error);
            assert!(card(&app).is_some() && drawn(&app, 1).is_video, "{error}");
            // The whole error is not kept with the card.
            let loading = app.world().resource::<ImageLoadingState>();
            assert_eq!(loading.broken.problem(1).unwrap().log, "");
        }
    }

    #[test]
    fn a_new_layout_forgets_the_files_that_left_and_a_reset_all_of_them() {
        let folder = TempDirGuard::new("broken_reload");
        let (mut app, send) = broken_app(&folder);
        let count = |app: &App| app.world().resource::<ImageLoadingState>().broken.len();

        send(&mut app, &[1, 2], 0, false);
        fail(&mut app, &bad_file());
        assert_eq!(count(&app), 1);
        send(&mut app, &[2], 0, false);
        assert_eq!(count(&app), 0);

        // Items that share an id cannot be updated in place.
        send(&mut app, &[1, 2], 0, false);
        fail(&mut app, &bad_file());
        assert_eq!(count(&app), 1);
        send(&mut app, &[1, 2, 2], 0, false);
        assert_eq!((count(&app), card(&app)), (0, None));

        // A catalog loaded again reads every file again.
        send(&mut app, &[1, 2], 0, false);
        fail(&mut app, &CommandTimedOut.into());
        assert_eq!(count(&app), 1);
        send(&mut app, &[1, 2], 0, true);
        assert_eq!((count(&app), card(&app)), (0, None));
    }

    #[test]
    fn a_loaded_picture_outlives_a_failure_until_its_file_changes() {
        let folder = TempDirGuard::new("broken_loaded");
        let (mut app, send) = broken_app(&folder);
        send(&mut app, &[1, 2], 0, false);
        let shown = drawn(&app, 1);
        app.world_mut()
            .resource_mut::<ImageLoadingState>()
            .insert_loaded_for_test(shown);
        fail(&mut app, &bad_file());
        assert_eq!(card(&app), None);

        send(&mut app, &[1, 2], 1, false);
        fail(&mut app, &bad_file());
        assert!(card(&app).is_some());
    }
}
