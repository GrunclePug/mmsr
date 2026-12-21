//! Local source, file metadata, and the fallback layout.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::json;
use sha2::{Digest, Sha256};
use spatial_api::{ControlValue, ControlValues, SourceSchema};
use spatial_plugin_protocol::{
    FacetValue, ItemKey, LayoutPointOutput, LayoutProjectResult, Representation,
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

pub use spatial_sdk::file_stamp;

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

/// Maximum JSON payload drained from `ffprobe` stdout (2 MiB) so pathological
/// container metadata cannot cause unbounded allocations.
const MAX_FFPROBE_JSON_BYTES: usize = 2 << 20;

/// Runs `ffprobe` while concurrently draining bounded stdout on a worker thread
/// so containers with large metadata (> 64 KiB OS pipe buffer) can never
/// deadlock and time out before `ffprobe` exits.
fn run_ffprobe_json(
    path: &Path,
    entries: &str,
    cancelled: &impl Fn() -> bool,
) -> Option<serde_json::Value> {
    use std::io::Read;
    use std::sync::atomic::{AtomicBool, Ordering};

    let mut child = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-show_entries",
            entries,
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
    let stdout = child.stdout.take()?;
    let overflowed = AtomicBool::new(false);
    let deadline = Instant::now() + Duration::from_secs(3);

    let json_bytes: Option<Vec<u8>> = thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut buf = Vec::new();
            let mut limited = stdout.take((MAX_FFPROBE_JSON_BYTES as u64) + 1);
            if limited.read_to_end(&mut buf).is_err() {
                return None;
            }
            if buf.len() > MAX_FFPROBE_JSON_BYTES {
                overflowed.store(true, Ordering::Release);
                return None;
            }
            Some(buf)
        });
        let child_ok = loop {
            if overflowed.load(Ordering::Acquire) {
                let _ = child.kill();
                let _ = child.wait();
                break false;
            }
            match child.try_wait() {
                Ok(Some(status)) => break status.success(),
                Ok(None) if !cancelled() && Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(10));
                }
                _ => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break false;
                }
            }
        };
        let bytes = reader.join().ok().flatten();
        if child_ok {
            bytes
        } else {
            None
        }
    });

    serde_json::from_slice(&json_bytes?).ok()
}

pub(crate) fn av_metadata(
    path: &Path,
    cancelled: &impl Fn() -> bool,
) -> Option<BTreeMap<String, FacetValue>> {
    let entries = format!(
        "stream=width,height:{}:format=duration",
        spatial_api::FFPROBE_DISPLAY_MATRIX_ENTRIES
    );
    let report = run_ffprobe_json(path, &entries, cancelled)?;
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

/// Process-wide host static-image decode budget (256 MiB).
pub(crate) const DECODE_MEMORY: u64 = 256 << 20;
/// Bounded video-poster subprocess decode budget (1.75 GiB), sized so a single
/// DCI 16K video frame decode + PAM packet + resampler strip fits exclusively
/// while preventing concurrent 8K/16K FFmpeg subprocesses from stacking RAM.
pub(crate) const VIDEO_POSTER_MEMORY: u64 = 1792 << 20;

pub(crate) struct DecodeGate {
    limit: u64,
    used: Mutex<u64>,
    ready: Condvar,
}

pub(crate) struct DecodeReservation<'a> {
    gate: &'a DecodeGate,
    weight: u64,
}

impl DecodeGate {
    pub(crate) const fn new(limit: u64) -> Self {
        Self {
            limit,
            used: Mutex::new(0),
            ready: Condvar::new(),
        }
    }

    pub(crate) fn acquire(
        &self,
        weight: u64,
        cancel: &impl Fn() -> bool,
    ) -> anyhow::Result<DecodeReservation<'_>> {
        anyhow::ensure!(weight <= self.limit, "Image exceeds decode memory limit");
        let mut used = self.used.lock().unwrap();
        loop {
            anyhow::ensure!(!cancel(), "Cancelled");
            if *used <= self.limit - weight {
                *used += weight;
                return Ok(DecodeReservation { gate: self, weight });
            }
            used = self
                .ready
                .wait_timeout(used, Duration::from_millis(50))
                .unwrap()
                .0;
        }
    }

    #[cfg(test)]
    pub(crate) fn used_bytes(&self) -> u64 {
        *self.used.lock().unwrap()
    }
}

impl Drop for DecodeReservation<'_> {
    fn drop(&mut self) {
        *self.gate.used.lock().unwrap() -= self.weight;
        self.gate.ready.notify_all();
    }
}

pub(crate) static DECODE: DecodeGate = DecodeGate::new(DECODE_MEMORY);
pub(crate) static VIDEO_POSTER_DECODE: DecodeGate = DecodeGate::new(VIDEO_POSTER_MEMORY);

/// Maximum admitted video poster frame pixel count (DCI 16K = 16384x9216).
const MAX_VIDEO_POSTER_PIXELS: u64 = 16_384 * 9_216;

struct VideoStreamInfo {
    width: Option<u32>,
    height: Option<u32>,
    codec_name: Option<String>,
    pix_fmt: Option<String>,
    alpha_mode: bool,
}

fn pix_fmt_may_have_alpha(pix_fmt: Option<&str>) -> bool {
    let Some(fmt) = pix_fmt else {
        return true;
    };
    let lower = fmt.to_ascii_lowercase();
    lower == "pal8"
        || lower.starts_with("rgba")
        || lower.starts_with("bgra")
        || lower.starts_with("argb")
        || lower.starts_with("abgr")
        || lower.starts_with("yuva")
        || lower.starts_with("gbrap")
        || lower.starts_with("ya")
        || lower.starts_with("ayuv")
        || lower.starts_with("vuya")
}

/// Parses `ffmpeg -hide_banner -pix_fmts` output into a per-format decoded
/// frame bytes-per-pixel table (`BITS_PER_PIXEL` scaled by per-component
/// byte-aligned storage, plus 3-component padded packed formats and `pal8`).
pub(crate) fn parse_ffmpeg_pix_fmts_table(text: &str) -> BTreeMap<String, u64> {
    let mut map = BTreeMap::new();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let (Some(flags), Some(name), Some(_nb_comp), Some(bpp_s), Some(depths_s)) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            continue;
        };
        if flags == "FLAGS" || flags.starts_with('-') || flags.contains('H') {
            continue;
        }
        let Ok(bpp) = bpp_s.parse::<u64>() else {
            continue;
        };
        let mut nominal_bits = 0u64;
        let mut storage_bits = 0u64;
        for d_str in depths_s.split('-') {
            let Ok(d) = d_str.parse::<u64>() else {
                nominal_bits = 0;
                break;
            };
            nominal_bits = nominal_bits.saturating_add(d);
            storage_bits = storage_bits.saturating_add(d.div_ceil(8).saturating_mul(8));
        }
        if nominal_bits == 0 {
            continue;
        }
        let lower = name.to_ascii_lowercase();
        let mut bytes = bpp
            .saturating_mul(storage_bits)
            .div_ceil(nominal_bits.saturating_mul(8));
        if matches!(lower.as_str(), "0rgb" | "rgb0" | "0bgr" | "bgr0" | "vuyx") {
            bytes = bytes.max(4);
        } else if lower.starts_with("xv36") || lower.starts_with("xv48") {
            bytes = bytes.max(8);
        } else if lower == "pal8" {
            bytes = bytes.max(2);
        }
        map.insert(lower, bytes.max(1));
    }
    map
}

fn ffmpeg_pix_fmt_bytes_per_pixel_table() -> &'static BTreeMap<String, u64> {
    static TABLE: std::sync::OnceLock<BTreeMap<String, u64>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let Ok(output) = Command::new("ffmpeg")
            .args(["-nostdin", "-hide_banner", "-v", "error", "-pix_fmts"])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
        else {
            return BTreeMap::new();
        };
        if !output.status.success() {
            return BTreeMap::new();
        }
        parse_ffmpeg_pix_fmts_table(&String::from_utf8_lossy(&output.stdout))
    })
}

/// Exact-or-conservative per-pixel decoded source-frame footprint (bytes/pixel)
/// using FFmpeg's own pixel format descriptors (falling back conservatively to
/// 8 B/px, or 16 B/px for float formats, if FFmpeg is unavailable).
pub(crate) fn source_frame_bytes_per_pixel(pix_fmt: Option<&str>) -> u64 {
    let Some(fmt) = pix_fmt else {
        return 8;
    };
    let lower = fmt.to_ascii_lowercase();
    if let Some(&bytes) = ffmpeg_pix_fmt_bytes_per_pixel_table().get(&lower) {
        return bytes;
    }
    if lower.contains("f32") || lower.contains("32f") {
        16
    } else {
        8
    }
}

fn probe_video_stream_info(path: &Path, cancelled: &impl Fn() -> bool) -> Option<VideoStreamInfo> {
    // Request ONLY `alpha_mode` stream tags (plus dimensions, codec, pix_fmt,
    // and display matrix) so unrelated long stream titles/metadata are never
    // serialized, while `run_ffprobe_json` also drains bounded stdout concurrently.
    let entries = format!(
        "stream=width,height,codec_name,pix_fmt:stream_tags=alpha_mode,ALPHA_MODE:{}",
        spatial_api::FFPROBE_DISPLAY_MATRIX_ENTRIES
    );
    let report = run_ffprobe_json(path, &entries, cancelled)?;
    let stream = report["streams"].get(0)?;
    let (width, height) =
        if let Some((w, h)) = spatial_api::ffprobe_stream_displayed_dimensions(stream) {
            (Some(w), Some(h))
        } else {
            (
                stream["width"].as_u64().and_then(|v| u32::try_from(v).ok()),
                stream["height"]
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok()),
            )
        };
    let codec_name = stream["codec_name"].as_str().map(str::to_ascii_lowercase);
    let pix_fmt = stream["pix_fmt"].as_str().map(str::to_owned);
    let alpha_mode = stream["tags"].as_object().is_some_and(|tags| {
        tags.iter().any(|(k, v)| {
            k.eq_ignore_ascii_case("alpha_mode") && v.as_str().is_some_and(|s| s.trim() == "1")
        })
    });
    Some(VideoStreamInfo {
        width,
        height,
        codec_name,
        pix_fmt,
        alpha_mode,
    })
}

/// Estimates combined FFmpeg subprocess RSS (source pixel layout + codec
/// reference/scratch buffers + swscale RGB/RGBA frame + PAM packet) plus
/// host-side streaming resampler memory for a video poster extraction.
pub(crate) fn estimated_video_poster_bytes(
    raw_w: u32,
    raw_h: u32,
    max_side: u32,
    pix_fmt: Option<&str>,
    need_alpha: bool,
) -> u64 {
    let pixels = u64::from(raw_w).saturating_mul(u64::from(raw_h));
    let src_bpp = source_frame_bytes_per_pixel(pix_fmt);
    let bpp_out = if need_alpha { 4u64 } else { 3u64 };
    // Charge 2x source frame (decoded frame + reference/decompression scratch)
    // plus 2x output frame (swscale RGB/RGBA + PAM packet) plus base process RSS.
    let ffmpeg_bytes = (96 << 20) + pixels.saturating_mul(src_bpp.saturating_mul(2) + 2 * bpp_out);
    let (dst_w, dst_h) = spatial_api::resample::fit_dimensions_in_cap(raw_w, raw_h, max_side);
    let host_bytes = if dst_w == raw_w && dst_h == raw_h {
        pixels.saturating_mul(4)
    } else {
        spatial_api::resample::resample_scratch_bytes(raw_w, raw_h, dst_w, dst_h)
    };
    ffmpeg_bytes.saturating_add(host_bytes)
}

/// Maximum single allocation permitted inside FFmpeg (`-max_alloc`), sized so
/// one DCI 16K `rgba` frame (~576 MiB) succeeds while a single 16K `rgba64`
/// frame (~1.15 GiB) is rejected inside `av_malloc` on every platform.
const FFMPEG_MAX_SINGLE_ALLOC_BYTES: u64 = 640 << 20;

#[cfg(target_os = "linux")]
fn child_rss_bytes(pid: u32) -> Option<u64> {
    let status = fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return kb.checked_mul(1024);
        }
    }
    None
}

fn encode_bounded_poster_png(
    mut rgba: Vec<u8>,
    mut width: u32,
    mut height: u32,
) -> Option<Vec<u8>> {
    use image::{
        codecs::png::{CompressionType, FilterType, PngEncoder},
        ExtendedColorType, ImageEncoder,
    };
    let min_side = spatial_api::THUMBNAIL_BUCKETS[0];
    loop {
        let has_alpha = rgba.chunks_exact(4).any(|px| px[3] < 255);
        let rgb_buf;
        let (pixels, color) = if has_alpha {
            (rgba.as_slice(), ExtendedColorType::Rgba8)
        } else {
            let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
            for px in rgba.chunks_exact(4) {
                rgb.extend_from_slice(&px[..3]);
            }
            rgb_buf = rgb;
            (rgb_buf.as_slice(), ExtendedColorType::Rgb8)
        };
        for compression in [CompressionType::Fast, CompressionType::Default] {
            let mut out = Vec::new();
            let encoder = PngEncoder::new_with_quality(&mut out, compression, FilterType::Adaptive);
            if encoder.write_image(pixels, width, height, color).is_ok()
                && out.len() as u64 <= spatial_api::MAX_PREVIEW_BYTES
            {
                return Some(out);
            }
        }
        let current_max = width.max(height);
        if current_max <= min_side {
            return None;
        }
        let next_side = (current_max * 3 / 4).max(min_side);
        let (dst_w, dst_h) = spatial_api::resample::fit_dimensions_in_cap(width, height, next_side);
        rgba = spatial_api::resample::downsample_rgba8_linear_antiring(
            &rgba, width, height, dst_w, dst_h,
        );
        width = dst_w;
        height = dst_h;
    }
}

pub(crate) fn video_poster(
    path: &Path,
    cache: &Path,
    cancelled: &impl Fn() -> bool,
) -> Option<Representation> {
    video_poster_sized(path, cache, spatial_api::MAX_THUMBNAIL_SIDE, cancelled)
}

/// Parses a Netpbm PAM (`P7`) header from `reader` (bounded to 4 KiB) and
/// returns the post-rotation decoded `(width, height, channels)` for 8-bit
/// `RGB` (`DEPTH 3`) or `RGB_ALPHA` (`DEPTH 4`, `MAXVAL 255`).
fn read_pam_header<R: std::io::BufRead>(reader: &mut R) -> Option<(u32, u32, u8)> {
    let mut line = String::new();
    let mut total_bytes = 0usize;
    const MAX_HEADER_BYTES: usize = 4096;

    let read_line = |reader: &mut R, line: &mut String, total: &mut usize| -> Option<bool> {
        line.clear();
        let n = reader.read_line(line).ok()?;
        if n == 0 {
            return Some(false);
        }
        *total = total.checked_add(n)?;
        if *total > MAX_HEADER_BYTES {
            return None;
        }
        Some(true)
    };

    if !read_line(reader, &mut line, &mut total_bytes)? || line.trim() != "P7" {
        return None;
    }
    let mut width = None;
    let mut height = None;
    let mut depth = None;
    let mut maxval = None;
    let mut tupltype: Option<String> = None;
    let mut saw_endhdr = false;
    while read_line(reader, &mut line, &mut total_bytes)? {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed == "ENDHDR" {
            saw_endhdr = true;
            break;
        }
        let mut parts = trimmed.split_whitespace();
        let key = parts.next()?;
        let val = parts.next()?;
        match key {
            "WIDTH" => width = val.parse::<u32>().ok(),
            "HEIGHT" => height = val.parse::<u32>().ok(),
            "DEPTH" => depth = val.parse::<u32>().ok(),
            "MAXVAL" => maxval = val.parse::<u32>().ok(),
            "TUPLTYPE" => tupltype = Some(val.to_owned()),
            _ => {}
        }
    }
    if !saw_endhdr || maxval != Some(255) {
        return None;
    }
    let channels = match (depth, tupltype.as_deref()) {
        (Some(4), Some("RGB_ALPHA") | None) => 4u8,
        (Some(3), Some("RGB") | None) => 3u8,
        _ => return None,
    };
    let w = width.filter(|&v| v > 0)?;
    let h = height.filter(|&v| v > 0)?;
    Some((w, h, channels))
}

pub(crate) fn video_poster_sized(
    path: &Path,
    cache: &Path,
    max_side: u32,
    cancelled: &impl Fn() -> bool,
) -> Option<Representation> {
    use std::io::Read;
    use std::sync::atomic::{AtomicBool, Ordering};

    let max_side = max_side.max(1);
    let stamp = file_stamp(path).ok()?;
    let fingerprint =
        serde_json::to_vec(&("first-video-stream-lossless-v5", max_side, path, &stamp)).ok()?;
    let key = hex::encode(Sha256::digest(fingerprint));
    fs::create_dir_all(cache).ok()?;
    let poster = cache.join(format!("{key}.png"));
    if !poster.is_file() {
        // Probe stream dimensions, codec, pixel format, and WebM `alpha_mode`
        // BEFORE selecting a decoder or spawning ffmpeg. Fail closed if probing
        // fails so we never silently downgrade alpha-tagged WebM streams to an
        // opaque decoder or bypass pixel-format-aware memory admission.
        let info = probe_video_stream_info(path, cancelled)?;
        let (probed_w, probed_h) = (info.width?, info.height?);
        let probed_pixels = u64::from(probed_w).checked_mul(u64::from(probed_h))?;
        if !(1..=MAX_VIDEO_POSTER_PIXELS).contains(&probed_pixels) {
            return None;
        }
        let alpha_mode = info.alpha_mode;
        let need_alpha = alpha_mode || pix_fmt_may_have_alpha(info.pix_fmt.as_deref());
        let input_decoder = if alpha_mode {
            match info.codec_name.as_deref() {
                Some("vp9") => Some("libvpx-vp9"),
                Some("vp8") => Some("libvpx"),
                _ => None,
            }
        } else {
            None
        };
        let poster_weight = estimated_video_poster_bytes(
            probed_w,
            probed_h,
            max_side,
            info.pix_fmt.as_deref(),
            need_alpha,
        );
        // Acquire VIDEO_POSTER_DECODE before DECODE (strict DAG, deadlock-free):
        // serializes heavy 8K/16K FFmpeg subprocesses exclusively while sharing
        // up to DECODE_MEMORY with concurrent static image decodes.
        let _video_reservation = VIDEO_POSTER_DECODE.acquire(poster_weight, cancelled).ok()?;
        let _decode_reservation = DECODE
            .acquire(poster_weight.min(DECODE_MEMORY), cancelled)
            .ok()?;

        let max_alloc_arg = FFMPEG_MAX_SINGLE_ALLOC_BYTES.to_string();
        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-nostdin",
            "-v",
            "error",
            "-max_alloc",
            &max_alloc_arg,
            "-protocol_whitelist",
            "file",
            "-threads",
            "1",
            "-filter_threads",
            "1",
        ]);
        if let Some(decoder) = input_decoder {
            cmd.args(["-c:v", decoder]);
        }
        let mut child = cmd
            .arg("-i")
            .arg(path)
            .args([
                "-map",
                "0:V:0",
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "pam",
                "-pix_fmt",
                if need_alpha { "rgba" } else { "rgb24" },
                "pipe:1",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;

        let stdout = child.stdout.take()?;
        let aborted = AtomicBool::new(false);
        let reader_done = AtomicBool::new(false);
        let timeout = if probed_pixels > 16_000_000 {
            if cfg!(debug_assertions) {
                Duration::from_secs(90)
            } else {
                Duration::from_secs(15)
            }
        } else {
            Duration::from_secs(5)
        };
        let deadline = Instant::now() + timeout;

        let rgba_result: Option<(Vec<u8>, u32, u32)> = thread::scope(|scope| {
            let reader = scope.spawn(|| {
                let mut reader = BufReader::with_capacity(256 << 10, stdout);
                let out = (|| -> Option<(Vec<u8>, u32, u32)> {
                    let (raw_w, raw_h, channels) = read_pam_header(&mut reader)?;
                    let pixels = u64::from(raw_w).checked_mul(u64::from(raw_h))?;
                    if !(1..=MAX_VIDEO_POSTER_PIXELS).contains(&pixels) {
                        return None;
                    }
                    let (dst_w, dst_h) =
                        spatial_api::resample::fit_dimensions_in_cap(raw_w, raw_h, max_side);
                    let src_row_bytes = (raw_w as usize).checked_mul(usize::from(channels))?;
                    let res = if dst_w == raw_w && dst_h == raw_h {
                        let out_row_bytes = (raw_w as usize).checked_mul(4)?;
                        let mut out = vec![0u8; out_row_bytes.checked_mul(raw_h as usize)?];
                        if channels == 4 {
                            for sy in 0..raw_h as usize {
                                if aborted.load(Ordering::Relaxed) {
                                    return None;
                                }
                                let dst = &mut out[sy * out_row_bytes..(sy + 1) * out_row_bytes];
                                if reader.read_exact(dst).is_err() {
                                    return None;
                                }
                            }
                        } else {
                            let mut raw_row = vec![0u8; src_row_bytes];
                            for sy in 0..raw_h as usize {
                                if aborted.load(Ordering::Relaxed) {
                                    return None;
                                }
                                if reader.read_exact(&mut raw_row).is_err() {
                                    return None;
                                }
                                let dst = &mut out[sy * out_row_bytes..(sy + 1) * out_row_bytes];
                                for (dst_px, px) in
                                    dst.chunks_exact_mut(4).zip(raw_row.chunks_exact(3))
                                {
                                    dst_px[0] = px[0];
                                    dst_px[1] = px[1];
                                    dst_px[2] = px[2];
                                    dst_px[3] = 255;
                                }
                            }
                        }
                        Some(out)
                    } else {
                        let lut = spatial_api::resample::srgb_u8_to_linear_lut();
                        let mut raw_row = vec![0u8; src_row_bytes];
                        let mut next_row = 0u32;
                        spatial_api::resample::try_downsample_rows_linear_antiring(
                            raw_w,
                            raw_h,
                            dst_w,
                            dst_h,
                            |sy, dst_row| {
                                if aborted.load(Ordering::Relaxed) || sy != next_row {
                                    return Err(());
                                }
                                reader.read_exact(&mut raw_row).map_err(|_| ())?;
                                next_row += 1;
                                if channels == 4 {
                                    for (out_px, px) in
                                        dst_row.iter_mut().zip(raw_row.chunks_exact(4))
                                    {
                                        let a = f32::from(px[3]) * (1.0 / 255.0);
                                        *out_px = [
                                            lut[px[0] as usize] * a,
                                            lut[px[1] as usize] * a,
                                            lut[px[2] as usize] * a,
                                            a,
                                        ];
                                    }
                                } else {
                                    for (out_px, px) in
                                        dst_row.iter_mut().zip(raw_row.chunks_exact(3))
                                    {
                                        *out_px = [
                                            lut[px[0] as usize],
                                            lut[px[1] as usize],
                                            lut[px[2] as usize],
                                            1.0,
                                        ];
                                    }
                                }
                                Ok(())
                            },
                        )
                        .ok()
                        .and_then(|out| {
                            // Drain any remaining tail rows (e.g. if the last output
                            // pixel's support ended before raw_h - 1) so ffmpeg sees
                            // clean pipe consumption rather than SIGPIPE.
                            while next_row < raw_h {
                                if aborted.load(Ordering::Relaxed) {
                                    return None;
                                }
                                if reader.read_exact(&mut raw_row).is_err() {
                                    return None;
                                }
                                next_row += 1;
                            }
                            Some(out)
                        })
                    }?;
                    // Reject unexpected trailing bytes (frame dimension mismatch).
                    let mut extra = [0u8; 1];
                    if matches!(reader.read(&mut extra), Ok(0)) {
                        Some((res, dst_w, dst_h))
                    } else {
                        None
                    }
                })();
                drop(reader);
                reader_done.store(true, Ordering::Release);
                out
            });

            let child_ok = loop {
                let over_rss = {
                    #[cfg(target_os = "linux")]
                    {
                        child_rss_bytes(child.id()).is_some_and(|rss| rss > VIDEO_POSTER_MEMORY)
                    }
                    #[cfg(not(target_os = "linux"))]
                    {
                        false
                    }
                };
                if over_rss {
                    aborted.store(true, Ordering::Relaxed);
                    let _ = child.kill();
                    let _ = child.wait();
                    break false;
                }
                match child.try_wait() {
                    Ok(Some(status)) => break status.success(),
                    Ok(None) if !cancelled() && Instant::now() < deadline => {
                        if reader_done.load(Ordering::Acquire) {
                            // Give ffmpeg a short moment to flush exit cleanly.
                            thread::sleep(Duration::from_millis(10));
                        } else {
                            thread::sleep(Duration::from_millis(20));
                        }
                    }
                    _ => {
                        aborted.store(true, Ordering::Release);
                        let _ = child.kill();
                        let _ = child.wait();
                        break false;
                    }
                }
            };

            let frame = reader.join().ok().flatten();
            if child_ok {
                frame
            } else {
                None
            }
        });

        let (rgba, dst_w, dst_h) = rgba_result?;
        if file_stamp(path).ok().as_ref() != Some(&stamp) {
            return None;
        }
        let png_bytes = encode_bounded_poster_png(rgba, dst_w, dst_h)?;
        let mut temp = tempfile::Builder::new()
            .suffix(".png")
            .tempfile_in(cache)
            .ok()?;
        std::io::Write::write_all(temp.as_file_mut(), &png_bytes).ok()?;
        temp.persist(&poster).ok()?;
    }
    let size = imagesize::size(&poster).ok()?;
    Some(Representation {
        role: RepresentationRole::Poster,
        mime: "image/png".into(),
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
