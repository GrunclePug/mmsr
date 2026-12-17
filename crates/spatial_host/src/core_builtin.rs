//! Local source, file metadata, and the fallback layout.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::json;
use sha2::{Digest, Sha256};
use spatial_api::{ControlValue, ControlValues, SourceSchema};
use spatial_plugin_protocol::{
    ContentStamp, FacetValue, ItemKey, LayoutPointOutput, LayoutProjectResult, Representation,
    RepresentationAccess, RepresentationRole, SourceItem, SourceValidateResult,
};
use walkdir::WalkDir;

pub const LOCAL_FS: &str = "core.local_fs";
pub const PROBE: &str = "core.probe";
pub const GRID: &str = "core.grid";
pub const SPACING: &str = "__grid_spacing";
pub const COLUMNS: &str = "__grid_columns";
const LOCAL_MAX_DEPTH: usize = 24;
const LOCAL_MAX_ITEMS: usize = 200_000;

pub fn file_stamp(path: &Path) -> std::io::Result<ContentStamp> {
    stamp_from_metadata(&fs::metadata(path)?)
}

pub fn stamp_from_metadata(metadata: &fs::Metadata) -> std::io::Result<ContentStamp> {
    #[cfg(unix)]
    let (dev, ino) = {
        use std::os::unix::fs::MetadataExt;
        (metadata.dev(), metadata.ino())
    };
    #[cfg(not(unix))]
    let (dev, ino) = (0, 0);
    let modified = metadata.modified()?;
    let nanos = match modified.duration_since(UNIX_EPOCH) {
        Ok(duration) => duration.as_nanos() as i128,
        Err(error) => -(error.duration().as_nanos() as i128),
    };
    Ok(ContentStamp::File {
        dev,
        ino,
        size: metadata.len(),
        mtime_ns: nanos.clamp(i64::MIN as i128, i64::MAX as i128) as i64,
    })
}

pub fn local_schema() -> SourceSchema {
    SourceSchema {
        plugin_id: LOCAL_FS.into(),
        alias: LOCAL_FS.into(),
        label: "Local folder".into(),
        description: "Images, videos, and file types accepted by enabled enrichers".into(),
        widgets: serde_json::from_value(json!([{
            "kind": "text", "id": "path", "label": "Folder", "value": ""
        }]))
        .expect("local source schema"),
        visible_when: BTreeMap::new(),
        numeric_presets: Default::default(),
        uses_browser_cookies: false,
    }
}

pub fn local_path(values: &ControlValues) -> Option<&str> {
    match values.get("path") {
        Some(ControlValue::Text(path)) => Some(path),
        _ => None,
    }
}

pub fn local_recursive(values: &ControlValues) -> bool {
    match values.get("recursive") {
        Some(ControlValue::Bool(recursive)) => *recursive,
        _ => true,
    }
}

pub fn canonical_local_root(path: &Path) -> io::Result<PathBuf> {
    let canonical = path.canonicalize()?;
    let metadata = fs::metadata(&canonical)?;
    if !(metadata.is_dir() || metadata.is_file()) || canonical.to_str().is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a file or directory with a UTF-8 path",
        ));
    }
    Ok(canonical)
}

pub fn validate_local(values: &ControlValues) -> SourceValidateResult {
    let path = local_path(values).and_then(|path| canonical_local_root(Path::new(path)).ok());
    SourceValidateResult {
        valid: path.is_some(),
        error: path
            .is_none()
            .then(|| "Choose an existing file or folder".into()),
        normalized: path.map(|path| {
            BTreeMap::from([(
                "path".into(),
                ControlValue::Text(path.to_string_lossy().into_owned()),
            )])
        }),
    }
}

pub fn source_item(path: &Path, extra_extensions: &BTreeSet<String>) -> Option<SourceItem> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    let mime = mime_for_extension(&extension);
    if extension == "json"
        || (!mime.is_some_and(builtin_extensions) && !extra_extensions.contains(&extension))
    {
        return None;
    }
    let stamp = file_stamp(path).ok()?;
    let mime = mime.unwrap_or("application/octet-stream");
    let kind = match extension.as_str() {
        "pdf" => "pdf",
        "doc" | "docx" | "odt" | "rtf" => "document",
        "xls" | "xlsx" | "ods" => "spreadsheet",
        "ppt" | "pptx" | "odp" => "presentation",
        _ => mime.split('/').next().unwrap_or("file"),
    };
    let file = path.to_str()?.to_owned();
    Some(SourceItem {
        item_key: ItemKey::file(path),
        primary_kind: kind.into(),
        status: spatial_api::PointStatus::Ready,
        local_file: Some(file.clone()),
        face_label: path
            .file_name()
            .and_then(|name| name.to_str())
            .map(str::to_owned),
        representations: vec![Representation {
            role: RepresentationRole::Primary,
            mime: mime.into(),
            access: RepresentationAccess::FilePath { path: file },
            stamp: Some(stamp),
            width: None,
            height: None,
            duration_seconds: None,
        }],
        facets: BTreeMap::from([
            (
                "std.path".into(),
                FacetValue::Text(path.to_string_lossy().into_owned()),
            ),
            ("std.media_type".into(), FacetValue::Text(kind.into())),
        ]),
        caps: vec!["origin:core.local_fs".into(), "file:local".into()],
    })
}

pub fn walk_local(
    root: &Path,
    extensions: &BTreeSet<String>,
    excluded: &BTreeSet<PathBuf>,
    cancelled: impl Fn() -> bool,
    visit: impl FnMut(SourceItem) -> bool,
) -> Vec<String> {
    walk_local_recursive(root, true, extensions, excluded, cancelled, visit)
}

pub fn walk_local_recursive(
    root: &Path,
    recursive: bool,
    extensions: &BTreeSet<String>,
    excluded: &BTreeSet<PathBuf>,
    cancelled: impl Fn() -> bool,
    visit: impl FnMut(SourceItem) -> bool,
) -> Vec<String> {
    let max_depth = if recursive { LOCAL_MAX_DEPTH } else { 1 };
    walk_local_limited(
        root,
        extensions,
        excluded,
        max_depth,
        LOCAL_MAX_ITEMS,
        cancelled,
        visit,
    )
}

fn walk_local_limited(
    root: &Path,
    extensions: &BTreeSet<String>,
    excluded: &BTreeSet<PathBuf>,
    max_depth: usize,
    max_items: usize,
    cancelled: impl Fn() -> bool,
    mut visit: impl FnMut(SourceItem) -> bool,
) -> Vec<String> {
    let mut unreadable = None;
    let mut depth_limited = false;
    let mut item_limited = false;
    let mut seen = BTreeSet::new();
    let root_is_file = root.is_file();
    if !root_is_file {
        if let Err(error) = crate::fs_watch::open_approved_dir(root) {
            return vec![format!("Could not read local source: {error}")];
        }
    }
    for entry in WalkDir::new(root)
        .follow_root_links(false)
        .max_depth(max_depth + 1)
        .sort_by_file_name()
        .into_iter()
        .filter_entry(|entry| {
            if excluded.contains(entry.path())
                || (entry.depth() > 0
                    && entry
                        .file_name()
                        .to_string_lossy()
                        .starts_with(".discovery-"))
            {
                return false;
            }
            if !root_is_file
                && entry.file_type().is_dir()
                && entry.depth() <= max_depth
                && crate::fs_watch::open_approved_dir(entry.path()).is_err()
            {
                return false;
            }
            true
        })
        .take_while(|_| !cancelled())
    {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                unreadable.get_or_insert_with(|| format!("Could not read local source: {error}"));
                continue;
            }
        };
        if entry.depth() > max_depth {
            depth_limited = true;
            continue;
        }
        if !(entry.file_type().is_file() || entry.file_type().is_symlink()) {
            continue;
        }
        let Ok(file) = entry.path().canonicalize() else {
            continue;
        };
        if !file.is_file()
            || (root_is_file && file != root)
            || (!root_is_file && (file == root || !file.starts_with(root)))
            || excluded.iter().any(|path| file.starts_with(path))
            || seen.contains(&file)
        {
            continue;
        }
        let Some(mut item) = source_item(&file, extensions) else {
            if root_is_file {
                unreadable.get_or_insert_with(|| {
                    format!(
                        "Local source file is unsupported or unreadable: {}",
                        root.display()
                    )
                });
            }
            continue;
        };
        if seen.len() == max_items {
            item_limited = true;
            break;
        }
        item.facets.insert(
            "std.folder_root".into(),
            FacetValue::Text(root.to_string_lossy().into_owned()),
        );
        item.facets.insert(
            "std.source".into(),
            FacetValue::Text(relative_parent_label(root, &file)),
        );
        item.facets.insert(
            "std.hierarchy".into(),
            FacetValue::List(hierarchy_for_path(root, &file)),
        );
        seen.insert(file);
        if !visit(item) {
            break;
        }
    }
    let mut notices: Vec<_> = unreadable.into_iter().collect();
    if depth_limited {
        notices.push(format!(
            "Local scan truncated at depth {max_depth}: {}",
            root.display()
        ));
    }
    if item_limited {
        notices.push(format!(
            "Local scan truncated after {max_items} items: {}",
            root.display()
        ));
    }
    notices
}

fn relative_parent_label(root: &Path, file: &Path) -> String {
    let parent = file.parent().unwrap_or(root);
    if let Some(relative) = parent
        .strip_prefix(root)
        .ok()
        .filter(|path| !path.as_os_str().is_empty())
    {
        return relative
            .components()
            .map(|part| part.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
    }
    parent
        .file_name()
        .unwrap_or(parent.as_os_str())
        .to_string_lossy()
        .into_owned()
}

pub fn hierarchy_for_path(root: &Path, file: &Path) -> Vec<String> {
    let source = root
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| root.display().to_string());
    let mut parts: Vec<String> = file
        .strip_prefix(root)
        .ok()
        .and_then(Path::parent)
        .into_iter()
        .flat_map(Path::components)
        .map(|part| part.as_os_str().to_string_lossy().into_owned())
        .collect();
    if parts.is_empty() {
        vec![source]
    } else if parts.len() == 1 {
        vec![source, parts.remove(0)]
    } else {
        let section = parts.remove(0);
        vec![source, section, parts.join("/")]
    }
}

pub fn mime_for_extension(extension: &str) -> Option<&'static str> {
    Some(match extension {
        "avif" => "image/avif",
        "bmp" => "image/bmp",
        "gif" => "image/gif",
        "jpeg" | "jpg" => "image/jpeg",
        "png" => "image/png",
        "tif" | "tiff" => "image/tiff",
        "webp" => "image/webp",
        "avi" => "video/x-msvideo",
        "m4v" | "mp4" => "video/mp4",
        "mkv" => "video/x-matroska",
        "mov" => "video/quicktime",
        "ogv" => "video/ogg",
        "webm" => "video/webm",
        "aac" => "audio/aac",
        "flac" => "audio/flac",
        "m4a" => "audio/mp4",
        "mp3" => "audio/mpeg",
        "ogg" => "audio/ogg",
        "opus" => "audio/opus",
        "wav" => "audio/wav",
        "csv" => "text/csv",
        "htm" | "html" => "text/html",
        "json" => "application/json",
        "md" | "markdown" => "text/markdown",
        "txt" => "text/plain",
        "pdf" => "application/pdf",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "pptx" => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        _ => return None,
    })
}

pub fn builtin_extensions(mime: &str) -> bool {
    mime.starts_with("image/") || mime.starts_with("video/")
}

pub fn probe_file(
    repr: &Representation,
    cache: &Path,
) -> (BTreeMap<String, FacetValue>, Vec<Representation>) {
    probe_file_cancellable(repr, cache, || false)
}

pub(crate) fn probe_file_cancellable(
    repr: &Representation,
    cache: &Path,
    cancelled: impl Fn() -> bool,
) -> (BTreeMap<String, FacetValue>, Vec<Representation>) {
    let RepresentationAccess::FilePath { path } = &repr.access else {
        return Default::default();
    };
    let path = Path::new(path);
    let mut facets = BTreeMap::new();
    let mut representations = Vec::new();
    if let Ok(metadata) = fs::metadata(path) {
        if let Some(created) = acquisition_time(
            metadata.created().ok(),
            || inode_change_time(&metadata),
            || metadata.modified().ok().map(epoch_seconds),
        ) {
            facets.insert("std.created_at".into(), FacetValue::Float(created));
        }
    }
    if repr.mime.starts_with("image/") {
        if let Ok(size) = imagesize::size(path) {
            facets.insert("std.width".into(), FacetValue::Int(size.width as i64));
            facets.insert("std.height".into(), FacetValue::Int(size.height as i64));
        }
        if !cancelled() {
            if let Some(duration) = animation_duration(path, &repr.mime, &cancelled) {
                facets.insert("std.duration_s".into(), FacetValue::Float(duration));
            }
        }
    } else if repr.mime.starts_with("video/") || repr.mime.starts_with("audio/") {
        if let Some(metadata) = av_metadata(path, &cancelled) {
            facets.extend(metadata);
        }
        if repr.mime.starts_with("video/") && !cancelled() {
            if let Some(poster) = video_poster(path, cache, &cancelled) {
                // The first decoded frame can carry a display matrix that
                // ffprobe's stream metadata never sees. Keep the intrinsic
                // resolution and take its orientation from the poster.
                if let (
                    Some(&FacetValue::Int(width)),
                    Some(&FacetValue::Int(height)),
                    Some(picture_width),
                    Some(picture_height),
                ) = (
                    facets.get("std.width"),
                    facets.get("std.height"),
                    poster.width,
                    poster.height,
                ) {
                    if picture_width != picture_height
                        && (width > height) != (picture_width > picture_height)
                    {
                        facets.insert("std.width".into(), FacetValue::Int(height));
                        facets.insert("std.height".into(), FacetValue::Int(width));
                    }
                }
                representations.push(poster);
            }
        }
    }
    (facets, representations)
}

fn epoch_seconds(timestamp: SystemTime) -> f64 {
    match timestamp.duration_since(UNIX_EPOCH) {
        Ok(duration) => duration.as_secs_f64(),
        Err(error) => -error.duration().as_secs_f64(),
    }
}

fn acquisition_time(
    created: Option<SystemTime>,
    changed: impl FnOnce() -> Option<f64>,
    modified: impl FnOnce() -> Option<f64>,
) -> Option<f64> {
    created
        .map(epoch_seconds)
        .or_else(changed)
        .or_else(modified)
}

#[cfg(unix)]
fn inode_change_time(metadata: &fs::Metadata) -> Option<f64> {
    use std::os::unix::fs::MetadataExt;
    Some(metadata.ctime() as f64 + metadata.ctime_nsec() as f64 / 1e9)
}

#[cfg(not(unix))]
fn inode_change_time(_metadata: &fs::Metadata) -> Option<f64> {
    None
}

fn animation_duration(path: &Path, mime: &str, cancelled: &impl Fn() -> bool) -> Option<f64> {
    let milliseconds = match mime {
        "image/gif" => {
            let mut options = gif::DecodeOptions::new();
            options.skip_frame_decoding(true);
            let mut decoder = options.read_info(fs::File::open(path).ok()?).ok()?;
            let mut count = 0;
            let mut milliseconds = 0_u64;
            while let Some(frame) = decoder.read_next_frame().ok()? {
                if cancelled() {
                    return None;
                }
                count += 1;
                let delay = if frame.delay < 2 { 10 } else { frame.delay };
                milliseconds += u64::from(delay) * 10;
            }
            (count > 1).then_some(milliseconds)?
        }
        "image/webp" => {
            let decoder =
                image_webp::WebPDecoder::new(BufReader::new(fs::File::open(path).ok()?)).ok()?;
            (decoder.num_frames() > 1).then(|| decoder.loop_duration())?
        }
        _ => return None,
    };
    (milliseconds > 0).then_some(milliseconds as f64 / 1000.0)
}

fn av_metadata(path: &Path, cancelled: &impl Fn() -> bool) -> Option<BTreeMap<String, FacetValue>> {
    let entries = format!(
        "stream=width,height:{}:format=duration",
        spatial_api::FFPROBE_DISPLAY_MATRIX_ENTRIES
    );
    let mut child = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-show_entries",
            &entries,
            "-select_streams",
            "V:0",
            "-of",
            "json",
        ])
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => break,
            Ok(None) if !cancelled() && Instant::now() < deadline => {
                thread::sleep(Duration::from_millis(20))
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    let output = child.wait_with_output().ok()?;
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).ok()?;
    let mut facets = BTreeMap::new();
    if let Some(duration) = report["format"]["duration"]
        .as_str()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value >= 0.0)
    {
        facets.insert("std.duration_s".into(), FacetValue::Float(duration));
    }
    if let Some(stream) = report["streams"].get(0) {
        if let Some((width, height)) = spatial_api::ffprobe_stream_displayed_dimensions(stream) {
            facets.insert("std.width".into(), FacetValue::Int(i64::from(width)));
            facets.insert("std.height".into(), FacetValue::Int(i64::from(height)));
        } else {
            for (field, facet) in [("width", "std.width"), ("height", "std.height")] {
                if let Some(size) = stream[field].as_i64().filter(|size| *size > 0) {
                    facets.insert(facet.into(), FacetValue::Int(size));
                }
            }
        }
    }
    Some(facets)
}

fn video_poster(
    path: &Path,
    cache: &Path,
    cancelled: &impl Fn() -> bool,
) -> Option<Representation> {
    let stamp = file_stamp(path).ok()?;
    let fingerprint = serde_json::to_vec(&("first-video-stream", path, &stamp)).ok()?;
    let key = hex::encode(Sha256::digest(fingerprint));
    fs::create_dir_all(cache).ok()?;
    let poster = cache.join(format!("{key}.jpg"));
    if !poster.is_file() {
        let temp = tempfile::Builder::new()
            .suffix(".jpg")
            .tempfile_in(cache)
            .ok()?;
        let mut child = Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-protocol_whitelist",
                "file",
                "-threads",
                "1",
                "-filter_threads",
                "1",
                "-i",
            ])
            .arg(path)
            .args([
                "-map",
                "0:V:0",
                "-frames:v",
                "1",
                "-vf",
                "scale=512:512:force_original_aspect_ratio=decrease",
            ])
            .arg(temp.path())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match child.try_wait() {
                Ok(Some(status)) if status.success() => break,
                Ok(None) if !cancelled() && Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(20))
                }
                _ => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
            }
        }
        if file_stamp(path).ok().as_ref() != Some(&stamp) {
            return None;
        }
        temp.persist(&poster).ok()?;
    }
    let size = imagesize::size(&poster).ok()?;
    Some(Representation {
        role: RepresentationRole::Poster,
        mime: "image/jpeg".into(),
        stamp: file_stamp(&poster).ok(),
        access: RepresentationAccess::FilePath {
            path: poster.to_str()?.into(),
        },
        width: u32::try_from(size.width).ok(),
        height: u32::try_from(size.height).ok(),
        duration_seconds: None,
    })
}

pub fn number(values: &ControlValues, key: &str, default: f64) -> f64 {
    match values.get(key) {
        Some(ControlValue::Number(value)) if value.is_finite() => *value,
        _ => default,
    }
}

pub fn grid(ids: &[u64], values: &ControlValues, offset: usize) -> LayoutProjectResult {
    let columns = number(values, COLUMNS, 12.0).clamp(1.0, 512.0) as usize;
    let spacing = number(values, SPACING, 1.2).clamp(1.0, 10.0) as f32;
    LayoutProjectResult {
        frame_id: format!("{GRID}:{columns}:{spacing}"),
        summary: format!("{} items", ids.len()),
        points: ids
            .iter()
            .enumerate()
            .map(|(index, &item_id)| {
                let index = index + offset.min(usize::MAX - ids.len());
                LayoutPointOutput {
                    item_id,
                    position: [
                        (index % columns) as f32 * spacing,
                        (index / columns) as f32 * spacing,
                        0.0,
                    ],
                    metric_position: None,
                    group: None,
                    coordinate_labels: [None, None, None],
                    semantic_target_eligible: false,
                    mutable_position: true,
                }
            })
            .collect(),
        ..Default::default()
    }
}

pub fn grid_section(values: &ControlValues) -> serde_json::Value {
    json!({
        "id": "__grid_controls", "label": "Grid", "children": [
            {"kind": "slider", "id": SPACING, "label": "Spacing", "minimum": 1.0,
             "maximum": 10.0, "step": 0.1, "value": number(values, SPACING, 1.2).clamp(1.0, 10.0),
             "submits": true, "persist": "view"},
            {"kind": "slider", "id": COLUMNS, "label": "Columns", "minimum": 1.0,
             "maximum": 512.0, "step": 1.0, "value": number(values, COLUMNS, 12.0).clamp(1.0, 512.0).floor(),
             "submits": true, "persist": "view"}
        ]
    })
}

pub fn legacy_url_cache() -> Option<PathBuf> {
    spatial_plugin_url_catalog::media::legacy_cache_dir()
        .canonicalize()
        .ok()
}

pub fn canonical_roots(paths: impl IntoIterator<Item = String>) -> Vec<PathBuf> {
    let mut seen = BTreeSet::new();
    paths
        .into_iter()
        .filter_map(|path| canonical_local_root(Path::new(&path)).ok())
        .filter(|path| seen.insert(path.clone()))
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn acquisition_prefers_birth_then_inode_change_then_modification() {
        let birth = UNIX_EPOCH + Duration::from_secs_f64(1_700_000_000.125);
        assert_eq!(
            acquisition_time(Some(birth), || panic!(), || panic!()),
            Some(1_700_000_000.125)
        );
        assert_eq!(acquisition_time(None, || Some(2.5), || panic!()), Some(2.5));
        assert_eq!(acquisition_time(None, || None, || Some(3.5)), Some(3.5));
    }

    #[test]
    fn animated_gif_probe_sums_frame_delays_without_changing_media_kind() {
        let dir = tempfile::tempdir().unwrap();
        for (name, delays, expected) in [
            ("animated.gif", &[10, 31][..], Some(FacetValue::Float(0.41))),
            ("short.gif", &[0, 1, 2][..], Some(FacetValue::Float(0.22))),
            ("still.gif", &[20][..], None),
        ] {
            let path = dir.path().join(name);
            let file = fs::File::create(&path).unwrap();
            let mut encoder = gif::Encoder::new(file, 1, 1, &[0, 0, 0, 255, 255, 255]).unwrap();
            for &delay in delays {
                encoder
                    .write_frame(&gif::Frame {
                        width: 1,
                        height: 1,
                        delay,
                        buffer: std::borrow::Cow::Borrowed(&[0]),
                        ..Default::default()
                    })
                    .unwrap();
            }
            drop(encoder);
            let item = source_item(&path, &BTreeSet::new()).unwrap();
            let (facets, extra) = probe_file(&item.representations[0], dir.path());
            assert_eq!(facets.get("std.duration_s"), expected.as_ref());
            assert_eq!(item.primary_kind, "image");
            assert!(extra.is_empty());
        }
    }

    #[test]
    fn source_uses_clean_relative_parent_and_root_name() {
        let root = Path::new("library");
        assert_eq!(
            relative_parent_label(root, &root.join("a/b/example.png")),
            "a/b"
        );
        assert_eq!(
            relative_parent_label(root, &root.join("example.png")),
            "library"
        );
    }

    use super::*;

    #[test]
    fn local_walk_skips_data_files_and_owned_subtrees() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        let plot = root.join("separate-source");
        let cache = root.join("managed-cache");
        for folder in [&plot, &cache] {
            fs::create_dir(folder).unwrap();
            fs::write(folder.join("hidden.png"), b"image").unwrap();
        }
        fs::write(root.join("one.png"), b"image").unwrap();
        fs::write(root.join("data.json"), b"{}").unwrap();
        let mut files = Vec::new();
        walk_local(
            &root,
            &BTreeSet::from(["json".to_owned()]),
            &BTreeSet::from([plot, cache]),
            || false,
            |item| {
                files.push(item.face_label.unwrap());
                true
            },
        );
        assert_eq!(files, ["one.png"]);
    }

    #[test]
    fn a_single_file_root_uses_media_admission() {
        let directory = tempfile::tempdir().unwrap();
        let image = directory.path().join("one.png");
        let json = directory.path().join("data.json");
        fs::write(&image, b"picture").unwrap();
        fs::write(&json, b"{}").unwrap();
        let config = |path: &Path| {
            BTreeMap::from([(
                "path".into(),
                ControlValue::Text(path.to_string_lossy().into_owned()),
            )])
        };
        assert!(validate_local(&config(&image)).valid);
        let image = canonical_local_root(&image).unwrap();
        let mut items = Vec::new();
        assert!(walk_local(
            &image,
            &BTreeSet::new(),
            &BTreeSet::new(),
            || false,
            |item| {
                items.push(item);
                true
            }
        )
        .is_empty());
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].local_file.as_deref(), image.to_str());
        let json = canonical_local_root(&json).unwrap();
        let notices = walk_local(
            &json,
            &BTreeSet::new(),
            &BTreeSet::new(),
            || false,
            |_| panic!("data files are not media"),
        );
        assert!(notices[0].contains("unsupported"));
    }

    #[cfg(unix)]
    #[test]
    fn file_links_resolve_inside_the_root_without_following_directory_links() {
        use std::os::unix::fs::symlink;
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap().join("media");
        let nested = root.join("nested");
        fs::create_dir_all(&nested).unwrap();
        let photo = nested.join("one.png");
        let outside = directory.path().join("outside.png");
        fs::write(&photo, b"picture").unwrap();
        fs::write(&outside, b"picture").unwrap();
        symlink(&photo, root.join("inside.png")).unwrap();
        symlink(&outside, root.join("escape.png")).unwrap();
        symlink(&root, root.join("loop")).unwrap();
        let mut paths = Vec::new();
        walk_local_limited(
            &root,
            &BTreeSet::new(),
            &BTreeSet::new(),
            1,
            LOCAL_MAX_ITEMS,
            || false,
            |item| {
                paths.push(item.local_file.unwrap());
                true
            },
        );
        assert_eq!(paths, [photo.to_str().unwrap()]);
    }

    #[cfg(unix)]
    #[test]
    fn walk_local_recursive_enforces_strict_nofollow_on_dir_symlinks_and_root() {
        use std::os::unix::fs::symlink;
        let directory = tempfile::tempdir().unwrap();
        let outside = directory.path().canonicalize().unwrap().join("outside");
        let root = directory.path().canonicalize().unwrap().join("root");
        let real_sub = root.join("real_sub");
        fs::create_dir_all(&outside).unwrap();
        fs::create_dir_all(&real_sub).unwrap();
        fs::write(outside.join("secret.png"), b"picture").unwrap();
        fs::write(real_sub.join("ok.png"), b"picture").unwrap();
        // Symlinked directory inside recursive root pointing outside must never be traversed.
        symlink(&outside, root.join("linked_dir")).unwrap();

        let mut paths = Vec::new();
        let notices = walk_local_recursive(
            &root,
            true,
            &BTreeSet::new(),
            &BTreeSet::new(),
            || false,
            |item| {
                paths.push(item.local_file.unwrap());
                true
            },
        );
        assert!(notices.is_empty(), "unexpected notices: {notices:?}");
        assert_eq!(paths, [real_sub.join("ok.png").to_str().unwrap()]);

        // A symlinked root itself must be rejected via O_NOFOLLOW with an unreadable notice.
        let linked_root = directory.path().canonicalize().unwrap().join("linked_root");
        symlink(&root, &linked_root).unwrap();
        let mut linked_paths = Vec::new();
        let linked_notices = walk_local_recursive(
            &linked_root,
            true,
            &BTreeSet::new(),
            &BTreeSet::new(),
            || false,
            |item| {
                linked_paths.push(item.local_file.unwrap());
                true
            },
        );
        assert!(linked_paths.is_empty());
        assert!(
            linked_notices
                .iter()
                .any(|n| n.contains("Could not read local source")),
            "expected unreadable notice for symlinked root: {linked_notices:?}"
        );
    }

    #[test]
    fn a_bounded_walk_reports_depth_and_item_truncation() {
        assert_eq!((LOCAL_MAX_DEPTH, LOCAL_MAX_ITEMS), (24, 200_000));
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        fs::create_dir(root.join("a-nested")).unwrap();
        for name in ["a-nested/deep.png", "one.png", "two.png"] {
            fs::write(root.join(name), b"picture").unwrap();
        }
        let mut count = 0;
        let notices = walk_local_limited(
            &root,
            &BTreeSet::new(),
            &BTreeSet::new(),
            1,
            1,
            || false,
            |_| {
                count += 1;
                true
            },
        );
        assert_eq!(count, 1);
        assert!(notices.iter().any(|notice| notice.contains("depth 1")));
        assert!(notices
            .iter()
            .any(|notice| notice.contains("after 1 items")));
    }

    #[test]
    fn hierarchy_matches_three_level_folder_layout() {
        let root = Path::new("/media/library");
        assert_eq!(
            hierarchy_for_path(root, Path::new("/media/library/top.png")),
            vec!["library"]
        );
        assert_eq!(
            hierarchy_for_path(root, Path::new("/media/library/a/one.png")),
            vec!["library", "a"]
        );
        assert_eq!(
            hierarchy_for_path(root, Path::new("/media/library/a/b/c/deep.png")),
            vec!["library", "a", "b/c"]
        );
    }

    #[test]
    fn mime_covers_common_plugin_extensions_without_admitting_by_default() {
        for (ext, expected) in [
            ("json", "application/json"),
            ("mp3", "audio/mpeg"),
            ("wav", "audio/wav"),
            ("flac", "audio/flac"),
            ("md", "text/markdown"),
            ("pdf", "application/pdf"),
        ] {
            let mime = mime_for_extension(ext).expect("known mime");
            assert_eq!(mime, expected);
            assert!(!builtin_extensions(mime));
        }
    }
}
