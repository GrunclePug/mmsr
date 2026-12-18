//! Recursive local directory watcher with `O_NOFOLLOW` manual BFS registration,
//! pre-`ENOSPC` watch caps, transparent `PollWatcher` fallback, and O(1)
//! settled-file media trailer verification.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, UNIX_EPOCH};

use notify::event::{AccessKind, AccessMode, CreateKind, ModifyKind, RemoveKind, RenameMode};
use notify::{
    Config as NotifyConfig, ErrorKind as NotifyErrorKind, Event, EventKind, PollWatcher,
    RecommendedWatcher, RecursiveMode, Watcher,
};
use spatial_plugin_protocol::{FacetValue, SourceItem};

use crate::core_builtin;
use crate::transport;

/// Maximum per-root OS watch descriptors before falling back to `PollWatcher`.
pub const MAX_WATCHES_PER_ROOT: usize = 2_048;

/// Maximum host-wide OS watch descriptors across all watched roots.
pub const MAX_WATCHES_GLOBAL: usize = 4_096;

/// Maximum subdirectory traversal depth (mirrors `core_builtin::LOCAL_MAX_DEPTH`).
pub const LOCAL_MAX_DEPTH: usize = 24;

/// Maximum tracked pending-write candidates before coalescing into a targeted rescan.
pub const MAX_PENDING_WRITES: usize = 4_096;

const DEFAULT_COALESCE_WINDOW: Duration = Duration::from_millis(50);
const DEFAULT_IMAGE_SETTLE_WINDOW: Duration = Duration::from_millis(200);
const DEFAULT_VIDEO_SETTLE_WINDOW: Duration = Duration::from_millis(500);
const DEFAULT_UNCLOSED_FALLBACK: Duration = Duration::from_secs(5);
const DEFAULT_POLL_INTERVAL: Duration = Duration::from_secs(5);
const DEFAULT_TICK_INTERVAL: Duration = Duration::from_millis(50);
const DEFAULT_SLOW_RETRY_INTERVAL: Duration = Duration::from_secs(1);
const DEFAULT_MAX_PENDING_AGE: Duration = Duration::from_secs(30);
const FAST_RETRY_LIMIT: u32 = 10;

/// Exact 12-byte PNG `IEND` chunk (`length=0`, `"IEND"`, CRC-32 `AE 42 60 82`).
const PNG_IEND_CHUNK: [u8; 12] = [
    0x00, 0x00, 0x00, 0x00, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82,
];

/// Temporary filename suffixes ignored during live directory watching.
const IGNORED_SUFFIXES: &[&str] = &[
    ".part",
    ".partial",
    ".tmp",
    ".temp",
    ".crdownload",
    ".swp",
    ".swx",
    ".bak",
    "~",
];

/// File/directory identity pinned across TOCTOU boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct DirIdentity {
    pub dev: u64,
    pub ino: u64,
}

/// Events emitted by [`LocalWatchManager`] to the session pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FsWatchEvent {
    /// Settled media files discovered or updated under `root`.
    Upserted { root: PathBuf, paths: Vec<PathBuf> },
    /// Individual files deleted or moved out of `root`.
    Removed { root: PathBuf, paths: Vec<PathBuf> },
    /// An entire subdirectory under `root` was deleted or moved out.
    RemovedPrefix { root: PathBuf, dir: PathBuf },
    /// Watcher queue overflowed (`Flag::Rescan`) or hit a transient error;
    /// callers should run a targeted non-destructive rescan.
    RescanNeeded { root: PathBuf, reason: String },
    /// A root exceeded its watch cap or hit OS `ENOSPC` and switched to
    /// `PollWatcher` fallback.
    WatcherDegraded { root: PathBuf, reason: String },
}

/// Tuning knobs for [`LocalWatchManager`] (defaults match production limits).
#[derive(Debug, Clone)]
pub struct WatchConfig {
    pub max_watches_per_root: usize,
    pub max_watches_global: usize,
    pub max_depth: usize,
    pub max_pending: usize,
    pub coalesce_window: Duration,
    pub image_settle_window: Duration,
    pub video_settle_window: Duration,
    pub unclosed_fallback: Duration,
    pub poll_interval: Duration,
    pub tick_interval: Duration,
}

impl Default for WatchConfig {
    fn default() -> Self {
        Self {
            max_watches_per_root: MAX_WATCHES_PER_ROOT,
            max_watches_global: MAX_WATCHES_GLOBAL,
            max_depth: LOCAL_MAX_DEPTH,
            max_pending: MAX_PENDING_WRITES,
            coalesce_window: DEFAULT_COALESCE_WINDOW,
            image_settle_window: DEFAULT_IMAGE_SETTLE_WINDOW,
            video_settle_window: DEFAULT_VIDEO_SETTLE_WINDOW,
            unclosed_fallback: DEFAULT_UNCLOSED_FALLBACK,
            poll_interval: DEFAULT_POLL_INTERVAL,
            tick_interval: DEFAULT_TICK_INTERVAL,
        }
    }
}

/// Summary of a bounded local scan used to guard destructive reconciliation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScanOutcome {
    pub truncated: bool,
    pub notices: Vec<String>,
}

/// Returns `true` only when a local scan completed without cancellation,
/// unreadability errors, depth truncation, or item-limit truncation.
///
/// Callers MUST NOT run destructive `Catalog::reconcile()` after a truncated
/// (e.g. 200k-item capped) or errored scan, or live-watched items past the cap
/// would be deleted.
pub fn should_reconcile_after_scan(notices: &[String], cancelled: bool) -> bool {
    if cancelled {
        return false;
    }
    !notices.iter().any(|notice| {
        notice.contains("truncated")
            || notice.contains("Could not read local source")
            || notice.contains("unavailable")
    })
}

/// Opens an absolute directory path with no `.` or `..` components strictly
/// without following symlinks at any component: each component is opened
/// inside the one before it, with `O_DIRECTORY | O_NOFOLLOW` on Unix and
/// `FILE_OPEN_REPARSE_POINT` on Windows (see `open_approved_dir_windows`).
pub fn open_approved_dir(path: &Path) -> io::Result<File> {
    if !path.is_absolute() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "directory path must be absolute",
        ));
    }
    // Refuse a malformed path before the file system interprets any of it.
    #[cfg(windows)]
    let (root, names) = windows_components(path)?;
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "path is not a real directory",
        ));
    }

    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::fd::{AsRawFd, FromRawFd};
        use std::os::unix::ffi::OsStrExt;

        let mut dir = File::open("/")?;
        for component in path.components() {
            match component {
                Component::RootDir => {}
                Component::Normal(part) => {
                    let name = CString::new(part.as_bytes()).map_err(|_| {
                        io::Error::new(io::ErrorKind::InvalidInput, "NUL byte in path component")
                    })?;
                    let flags =
                        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
                    let fd = unsafe { libc::openat(dir.as_raw_fd(), name.as_ptr(), flags) };
                    if fd < 0 {
                        return Err(io::Error::last_os_error());
                    }
                    dir = unsafe { File::from_raw_fd(fd) };
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "non-canonical path component",
                    ));
                }
            }
        }
        Ok(dir)
    }

    #[cfg(windows)]
    {
        open_approved_dir_windows(root, &names)
    }

    #[cfg(not(any(unix, windows)))]
    {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "strict directory opens are unavailable on this platform",
        ))
    }
}

/// Splits `path` into the root of its drive or share and the names below
/// it. Refuses `.` and `..`, device (`\\.\`) and bare verbatim
/// (`\\?\GLOBALROOT`) prefixes, and names that hold a stream
/// (`dir::$INDEX_ALLOCATION` is `dir` itself) or, in a verbatim path where
/// `/` is no separator, a slash.
#[cfg(windows)]
fn windows_components(path: &Path) -> io::Result<(std::ffi::OsString, Vec<&std::ffi::OsStr>)> {
    use std::os::windows::ffi::OsStrExt;
    use std::path::Prefix;

    let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
    let mut components = path.components();
    let root = match (components.next(), components.next()) {
        (Some(Component::Prefix(prefix)), Some(Component::RootDir))
            if matches!(
                prefix.kind(),
                Prefix::Disk(_)
                    | Prefix::VerbatimDisk(_)
                    | Prefix::UNC(..)
                    | Prefix::VerbatimUNC(..)
            ) =>
        {
            let mut root = prefix.as_os_str().to_os_string();
            root.push("\\");
            root
        }
        _ => {
            return Err(invalid(
                "directory path must start at a drive or share root",
            ))
        }
    };
    components
        .map(|component| match component {
            Component::Normal(name)
                if !name
                    .encode_wide()
                    .any(|unit| [0, u16::from(b':'), u16::from(b'/')].contains(&unit)) =>
            {
                Ok(name)
            }
            Component::Normal(_) => Err(invalid("invalid character in path component")),
            _ => Err(invalid("non-canonical path component")),
        })
        .collect::<io::Result<_>>()
        .map(|names| (root, names))
}

/// Walks from `root` through `names` one component at a time, opening each
/// inside the handle of the one before, like the Unix `openat` walk. Any
/// symlink, junction or mount point along the way is refused: those are the
/// reparse points that redirect to another name. Others, such as OneDrive
/// placeholders, are ordinary folders and pass. The path need not be spelled
/// canonically (case, 8.3 names, `\\?\` prefix), since no spelling can lead
/// through a link, but callers that compare path strings must canonicalize
/// first.
#[cfg(windows)]
fn open_approved_dir_windows(
    root: std::ffi::OsString,
    names: &[&std::ffi::OsStr],
) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Wdk::Storage::FileSystem::{
        FILE_DIRECTORY_FILE, FILE_OPEN, FILE_OPEN_REPARSE_POINT, FILE_SYNCHRONOUS_IO_NONALERT,
    };
    use windows_sys::Win32::Foundation::OBJ_CASE_INSENSITIVE;
    use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_BACKUP_SEMANTICS, FILE_GENERIC_READ};

    let mut dir = fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(root)?;
    for name in names {
        dir = crate::nt_open::open_relative(
            &dir,
            name,
            &crate::nt_open::Relative {
                attributes: OBJ_CASE_INSENSITIVE,
                access: FILE_GENERIC_READ,
                disposition: FILE_OPEN,
                options: FILE_DIRECTORY_FILE
                    | FILE_OPEN_REPARSE_POINT
                    | FILE_SYNCHRONOUS_IO_NONALERT,
            },
        )?;
        // std reports name-surrogate reparse points as symlinks.
        if dir.metadata()?.file_type().is_symlink() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "path is not a real directory",
            ));
        }
    }
    Ok(dir)
}

/// Returns the pinned `(dev, ino)` identity of an already-opened directory or file.
pub fn file_identity(file: &File) -> io::Result<DirIdentity> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let metadata = file.metadata()?;
        Ok(DirIdentity {
            dev: metadata.dev(),
            ino: metadata.ino(),
        })
    }
    #[cfg(windows)]
    {
        use std::mem::MaybeUninit;
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::{
            GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION,
        };
        let mut info = MaybeUninit::<BY_HANDLE_FILE_INFORMATION>::zeroed();
        let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), info.as_mut_ptr()) };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        let info = unsafe { info.assume_init() };
        Ok(DirIdentity {
            dev: u64::from(info.dwVolumeSerialNumber),
            ino: (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow),
        })
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = file;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "file identity unavailable on this platform",
        ))
    }
}

/// Opens `path` via [`open_approved_dir`] and returns its pinned `(dev, ino)`.
pub fn dir_identity(path: &Path) -> io::Result<DirIdentity> {
    let dir = open_approved_dir(path)?;
    file_identity(&dir)
}

/// Returns `true` if `path` has a hidden component (under `root`), dot-file name,
/// temporary suffix (`.part`, `.tmp`, etc.), or lies under `exclusions`.
pub fn is_excluded_path(root: &Path, path: &Path, exclusions: &BTreeSet<PathBuf>) -> bool {
    if exclusions.iter().any(|excluded| path.starts_with(excluded)) {
        return true;
    }
    if path == root {
        return false;
    }
    let Ok(rel) = path.strip_prefix(root) else {
        return true;
    };
    for component in rel.components() {
        if let Component::Normal(name) = component {
            let Some(text) = name.to_str() else {
                return true;
            };
            if text.starts_with('.') {
                return true;
            }
        }
    }
    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        let lower = name.to_ascii_lowercase();
        if IGNORED_SUFFIXES
            .iter()
            .any(|suffix| lower.ends_with(suffix))
        {
            return true;
        }
    }
    false
}

/// Returns `true` if `path`'s extension is accepted as a supported media file.
pub fn is_supported_media_path(path: &Path, extra_extensions: &BTreeSet<String>) -> bool {
    let Some(ext) = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
    else {
        return false;
    };
    if ext == "json" {
        return false;
    }
    let mime = core_builtin::mime_for_extension(&ext);
    mime.is_some_and(core_builtin::builtin_extensions) || extra_extensions.contains(&ext)
}

/// Returns `true` if `path` has a video file extension.
pub fn is_video_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .and_then(|ext| core_builtin::mime_for_extension(&ext))
        .is_some_and(|mime| mime.starts_with("video/"))
}

/// Converts a newly settled media file under `root` into a [`SourceItem`] with
/// identical standard folder facets (`std.folder_root`, `std.source`,
/// `std.hierarchy`) to `core_builtin::walk_local`.
pub fn source_item_in_root(
    root: &Path,
    file: &Path,
    extra_extensions: &BTreeSet<String>,
) -> Option<SourceItem> {
    let canonical_root = root.canonicalize().ok()?;
    let meta = fs::symlink_metadata(file).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    let canonical_file = file.canonicalize().ok()?;
    if !canonical_file.is_file()
        || canonical_file == canonical_root
        || !canonical_file.starts_with(&canonical_root)
    {
        return None;
    }
    let mut item = core_builtin::source_item(&canonical_file, extra_extensions)?;
    item.facets.insert(
        "std.folder_root".into(),
        FacetValue::Text(canonical_root.to_string_lossy().into_owned()),
    );
    item.facets.insert(
        "std.source".into(),
        FacetValue::Text(relative_parent_label(&canonical_root, &canonical_file)),
    );
    item.facets.insert(
        "std.hierarchy".into(),
        FacetValue::List(core_builtin::hierarchy_for_path(
            &canonical_root,
            &canonical_file,
        )),
    );
    Some(item)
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

/// Performs an O(1) header + trailer / container-length completeness check on a
/// safely opened canonical media path without calling `canonicalize()` first
/// (so intermediate symlink swaps fail with `ELOOP` / `PermissionDenied`) and
/// without depending on the `image` crate.
///
/// - PNG: header dimensions via `imagesize` + exact 12-byte `IEND` chunk at EOF.
/// - JPEG: `0xFF 0xD8` SOI + `imagesize` + `0xFF 0xD9` EOI trailer at EOF.
/// - WebP: `RIFF....WEBP` header + `8 + u32_le(hdr[4..8]) == file_len` + `imagesize`.
/// - GIF: `GIF87a`/`GIF89a` + `imagesize` + `0x3B` trailer byte at EOF.
/// - MP4/MOV/M4V: top-level box walk verifying `moov` atom is complete within `file_len`.
pub fn verify_settled_media(path: &Path) -> io::Result<bool> {
    if !path.is_absolute() {
        return Ok(false);
    }
    let mut file = transport::open_approved(path)?;
    let opened_meta = file.metadata()?;
    if !opened_meta.is_file() {
        return Ok(false);
    }
    let file_len = opened_meta.len();
    if file_len == 0 {
        return Ok(false);
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    verify_settled_media_file(&mut file, file_len, &ext)
}

/// Verifies `path` lies strictly inside canonical `root` and passes
/// [`verify_settled_media`] without calling `canonicalize()` before
/// `transport::open_approved`.
pub fn verify_settled_media_in_root(root: &Path, path: &Path) -> io::Result<bool> {
    if !root.is_absolute() || !path.is_absolute() || path == root || !path.starts_with(root) {
        return Ok(false);
    }
    verify_settled_media(path)
}

fn verify_settled_media_file(file: &mut File, file_len: u64, ext: &str) -> io::Result<bool> {
    match ext {
        "png" => {
            // Minimum valid PNG: 8-byte sig + 25-byte IHDR + 12-byte IEND = 45 bytes.
            if file_len < 45 {
                return Ok(false);
            }
            let mut sig = [0u8; 8];
            file.seek(SeekFrom::Start(0))?;
            file.read_exact(&mut sig)?;
            if sig != *b"\x89PNG\r\n\x1a\n" {
                return Ok(false);
            }
            let mut trailer = [0u8; 12];
            file.seek(SeekFrom::End(-12))?;
            file.read_exact(&mut trailer)?;
            if trailer != PNG_IEND_CHUNK {
                return Ok(false);
            }
            check_imagesize_header(file)
        }
        "jpg" | "jpeg" => {
            if file_len < 4 {
                return Ok(false);
            }
            let mut soi = [0u8; 2];
            file.seek(SeekFrom::Start(0))?;
            file.read_exact(&mut soi)?;
            if soi != [0xFF, 0xD8] {
                return Ok(false);
            }
            let mut eoi = [0u8; 2];
            file.seek(SeekFrom::End(-2))?;
            file.read_exact(&mut eoi)?;
            if eoi != [0xFF, 0xD9] {
                return Ok(false);
            }
            check_imagesize_header(file)
        }
        "webp" => {
            if file_len < 12 {
                return Ok(false);
            }
            let mut hdr = [0u8; 12];
            file.seek(SeekFrom::Start(0))?;
            file.read_exact(&mut hdr)?;
            if &hdr[0..4] != b"RIFF" || &hdr[8..12] != b"WEBP" {
                return Ok(false);
            }
            let declared = 8u64 + u64::from(u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]));
            let padded = declared + (declared & 1);
            if file_len != declared && file_len != padded {
                return Ok(false);
            }
            check_imagesize_header(file)
        }
        "gif" => {
            if file_len < 14 {
                return Ok(false);
            }
            let mut hdr = [0u8; 6];
            file.seek(SeekFrom::Start(0))?;
            file.read_exact(&mut hdr)?;
            if &hdr != b"GIF87a" && &hdr != b"GIF89a" {
                return Ok(false);
            }
            let mut trailer = [0u8; 1];
            file.seek(SeekFrom::End(-1))?;
            file.read_exact(&mut trailer)?;
            if trailer[0] != 0x3B {
                return Ok(false);
            }
            check_imagesize_header(file)
        }
        "bmp" => {
            if file_len < 18 {
                return Ok(false);
            }
            let mut hdr = [0u8; 6];
            file.seek(SeekFrom::Start(0))?;
            file.read_exact(&mut hdr)?;
            if &hdr[0..2] != b"BM" {
                return Ok(false);
            }
            let declared = u64::from(u32::from_le_bytes([hdr[2], hdr[3], hdr[4], hdr[5]]));
            if declared > 0 && file_len < declared {
                return Ok(false);
            }
            check_imagesize_header(file)
        }
        "tif" | "tiff" | "avif" => check_imagesize_header(file),
        "mp4" | "m4v" | "mov" => verify_isobmff_complete(file, file_len),
        _ => Ok(file_len > 0),
    }
}

fn check_imagesize_header(file: &mut File) -> io::Result<bool> {
    file.seek(SeekFrom::Start(0))?;
    let mut reader = BufReader::new(file);
    Ok(imagesize::reader_size(&mut reader).is_ok_and(|size| size.width > 0 && size.height > 0))
}

/// Walks top-level ISO BMFF (MP4/MOV/M4V) atoms in O(atoms) to verify an `ftyp`
/// box and a complete `moov` box lie inside `file_len`.
fn verify_isobmff_complete(file: &mut File, file_len: u64) -> io::Result<bool> {
    let mut offset = 0u64;
    let mut saw_ftyp = false;
    let mut saw_moov = false;
    let mut atoms = 0usize;
    while offset + 8 <= file_len && atoms < 256 {
        atoms += 1;
        file.seek(SeekFrom::Start(offset))?;
        let mut hdr = [0u8; 8];
        file.read_exact(&mut hdr)?;
        let size32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let kind = &hdr[4..8];
        let atom_size = if size32 == 1 {
            if offset + 16 > file_len {
                return Ok(false);
            }
            let mut ext = [0u8; 8];
            file.read_exact(&mut ext)?;
            let size64 = u64::from_be_bytes(ext);
            if size64 < 16 {
                return Ok(false);
            }
            size64
        } else if size32 == 0 {
            file_len - offset
        } else if size32 < 8 {
            return Ok(false);
        } else {
            u64::from(size32)
        };
        let Some(next) = offset.checked_add(atom_size) else {
            return Ok(false);
        };
        if next > file_len {
            return Ok(false);
        }
        if kind == b"ftyp" {
            saw_ftyp = true;
        } else if kind == b"moov" {
            saw_moov = true;
        }
        offset = next;
    }
    Ok(saw_ftyp && saw_moov)
}

/// Walks `dir` (a real directory inside `root`) without following symlinks and
/// returns candidate non-excluded media files up to `max_depth`.
pub fn walk_subtree_files(
    root: &Path,
    dir: &Path,
    extra_extensions: &BTreeSet<String>,
    exclusions: &BTreeSet<PathBuf>,
    max_depth: usize,
) -> Vec<PathBuf> {
    let Ok(canonical_root) = root.canonicalize() else {
        return Vec::new();
    };
    let Ok(canonical_dir) = dir.canonicalize() else {
        return Vec::new();
    };
    if !canonical_dir.starts_with(&canonical_root)
        || is_excluded_path(&canonical_root, &canonical_dir, exclusions)
    {
        return Vec::new();
    }
    let start_depth = relative_depth(&canonical_root, &canonical_dir);
    let mut queue = VecDeque::new();
    queue.push_back((canonical_dir, start_depth));
    let mut visited_dirs = BTreeSet::new();
    let mut visited_ids: HashSet<DirIdentity> = HashSet::new();
    let mut files = Vec::new();

    while let Some((current, depth)) = queue.pop_front() {
        if depth > max_depth || !visited_dirs.insert(current.clone()) {
            continue;
        }
        let Ok(dir_file) = open_approved_dir(&current) else {
            continue;
        };
        let Ok(dir_id) = file_identity(&dir_file) else {
            continue;
        };
        if !visited_ids.insert(dir_id) {
            continue;
        }
        let Ok(entries) = fs::read_dir(&current) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            let path = entry.path();
            if is_excluded_path(&canonical_root, &path, exclusions) {
                continue;
            }
            if ft.is_dir() {
                if depth < max_depth {
                    queue.push_back((path, depth + 1));
                }
            } else if ft.is_file() && is_supported_media_path(&path, extra_extensions) {
                if let Ok(canon) = path.canonicalize() {
                    if canon.starts_with(&canonical_root)
                        && relative_depth(&canonical_root, &canon) <= max_depth
                        && !is_excluded_path(&canonical_root, &canon, exclusions)
                    {
                        files.push(canon);
                    }
                }
            }
        }
    }
    files.sort();
    files
}

fn relative_depth(root: &Path, dir: &Path) -> usize {
    dir.strip_prefix(root)
        .map(|rel| rel.components().count())
        .unwrap_or(0)
}

fn is_watch_limit_io_error(io_err: &io::Error) -> bool {
    #[cfg(unix)]
    {
        matches!(io_err.raw_os_error(), Some(libc::ENOSPC | libc::EMFILE))
    }
    #[cfg(not(unix))]
    {
        let _ = io_err;
        false
    }
}

fn file_size_and_mtime(path: &Path) -> io::Result<(u64, i64)> {
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "not a regular file",
        ));
    }
    let mtime_ns = meta
        .modified()
        .ok()
        .map(|t| match t.duration_since(UNIX_EPOCH) {
            Ok(d) => d.as_nanos().min(i64::MAX as u128) as i64,
            Err(e) => -(e.duration().as_nanos().min(i64::MAX as u128) as i64),
        })
        .unwrap_or(0);
    Ok((meta.len(), mtime_ns))
}

enum ControlMsg {
    AddRoot {
        root: PathBuf,
        recursive: bool,
        reply: Sender<io::Result<WatchRootStatus>>,
    },
    RemoveRoot {
        root: PathBuf,
        reply: Sender<bool>,
    },
    SetExtensions(BTreeSet<String>),
    SetExclusions(BTreeSet<PathBuf>),
    QueryStatus {
        reply: Sender<BTreeMap<PathBuf, WatchRootStatus>>,
    },
    Shutdown,
}

/// Active watching mode for a registered root.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchMode {
    Native,
    PollFallback,
}

/// Diagnostic snapshot for one watched root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WatchRootStatus {
    pub mode: WatchMode,
    pub watched_dirs: usize,
    pub recursive: bool,
}

enum RawNotifyMsg {
    Native(notify::Result<Event>),
    Poll {
        root: PathBuf,
        event: notify::Result<Event>,
    },
}

struct RootWatchState {
    canonical_root: PathBuf,
    recursive: bool,
    mode: WatchMode,
    watched_dirs: BTreeMap<PathBuf, DirIdentity>,
    watched_identities: HashSet<DirIdentity>,
    poll_watcher: Option<PollWatcher>,
}

struct PendingWrite {
    root: PathBuf,
    size: u64,
    mtime_ns: i64,
    first_seen: Instant,
    stable_since: Instant,
    next_check: Instant,
    closed: bool,
    retries: u32,
}

/// Cross-platform recursive local directory watcher running on one dedicated
/// background thread, emitting batched [`FsWatchEvent`]s.
pub struct LocalWatchManager {
    control_tx: Sender<ControlMsg>,
    event_rx: Receiver<FsWatchEvent>,
    shutdown: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl LocalWatchManager {
    /// Starts a watch manager with default production configuration and optional wake callback.
    pub fn start(
        extra_extensions: BTreeSet<String>,
        exclusions: BTreeSet<PathBuf>,
        on_event: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> io::Result<Self> {
        Self::start_with_config(
            WatchConfig::default(),
            extra_extensions,
            exclusions,
            on_event,
        )
    }

    /// Starts a watch manager with explicit [`WatchConfig`] (useful for tests).
    pub fn start_with_config(
        config: WatchConfig,
        extra_extensions: BTreeSet<String>,
        exclusions: BTreeSet<PathBuf>,
        on_event: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> io::Result<Self> {
        let (control_tx, control_rx) = mpsc::channel();
        let (event_tx, event_rx) = mpsc::channel();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_flag = Arc::clone(&shutdown);

        let worker = thread::Builder::new()
            .name("spatial-fs-watch".into())
            .spawn(move || {
                run_worker(
                    config,
                    extra_extensions,
                    exclusions,
                    control_rx,
                    event_tx,
                    on_event,
                    shutdown_flag,
                );
            })?;

        Ok(Self {
            control_tx,
            event_rx,
            shutdown,
            worker: Some(worker),
        })
    }

    /// Registers `root` for live watching (canonicalized and verified with
    /// `O_NOFOLLOW` before any watch descriptor is added).
    pub fn add_root(&self, root: PathBuf, recursive: bool) -> io::Result<WatchRootStatus> {
        let canonical = root.canonicalize()?;
        open_approved_dir(&canonical)?;
        let (reply_tx, reply_rx) = mpsc::channel();
        self.control_tx
            .send(ControlMsg::AddRoot {
                root: canonical,
                recursive,
                reply: reply_tx,
            })
            .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "fs_watch worker stopped"))?;
        reply_rx
            .recv()
            .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "fs_watch worker stopped"))?
    }

    /// Removes `root` and releases all of its watch descriptors.
    pub fn remove_root(&self, root: &Path) -> bool {
        let canonical = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
        let (reply_tx, reply_rx) = mpsc::channel();
        if self
            .control_tx
            .send(ControlMsg::RemoveRoot {
                root: canonical,
                reply: reply_tx,
            })
            .is_err()
        {
            return false;
        }
        reply_rx.recv().unwrap_or(false)
    }

    /// Replaces the dynamic extra-extension allowlist (e.g. when enrichers change).
    pub fn set_extensions(&self, extensions: BTreeSet<String>) {
        let _ = self.control_tx.send(ControlMsg::SetExtensions(extensions));
    }

    /// Replaces the canonical excluded directory set (`Pipeline::scan_exclusions()`).
    pub fn set_exclusions(&self, exclusions: BTreeSet<PathBuf>) {
        let _ = self.control_tx.send(ControlMsg::SetExclusions(exclusions));
    }

    /// Returns a snapshot of currently watched roots and their active mode.
    pub fn status(&self) -> BTreeMap<PathBuf, WatchRootStatus> {
        let (reply_tx, reply_rx) = mpsc::channel();
        if self
            .control_tx
            .send(ControlMsg::QueryStatus { reply: reply_tx })
            .is_err()
        {
            return BTreeMap::new();
        }
        reply_rx.recv().unwrap_or_default()
    }

    /// Non-blocking poll for the next [`FsWatchEvent`].
    pub fn try_recv(&self) -> Result<FsWatchEvent, TryRecvError> {
        self.event_rx.try_recv()
    }

    /// Blocking wait with timeout (convenient for tests and synchronous consumers).
    pub fn recv_timeout(&self, timeout: Duration) -> Result<FsWatchEvent, mpsc::RecvTimeoutError> {
        self.event_rx.recv_timeout(timeout)
    }

    /// Idempotently shuts down the background watcher thread and joins it.
    pub fn shutdown(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        let _ = self.control_tx.send(ControlMsg::Shutdown);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Drop for LocalWatchManager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct WorkerState {
    config: WatchConfig,
    extensions: BTreeSet<String>,
    exclusions: BTreeSet<PathBuf>,
    native_watcher: Option<RecommendedWatcher>,
    raw_tx: Sender<RawNotifyMsg>,
    event_tx: Sender<FsWatchEvent>,
    on_event: Option<Arc<dyn Fn() + Send + Sync>>,
    roots: BTreeMap<PathBuf, RootWatchState>,
    total_native_watches: usize,
    pending: HashMap<PathBuf, PendingWrite>,
    ready_upserts: BTreeMap<PathBuf, BTreeSet<PathBuf>>,
    ready_removals: BTreeMap<PathBuf, BTreeSet<PathBuf>>,
    ready_removed_prefixes: BTreeMap<PathBuf, BTreeSet<PathBuf>>,
    flush_deadline: Option<Instant>,
}

impl WorkerState {
    fn emit(&self, event: FsWatchEvent) {
        if self.event_tx.send(event).is_ok() {
            if let Some(cb) = &self.on_event {
                cb();
            }
        }
    }

    fn root_for_path(&self, path: &Path) -> Option<PathBuf> {
        self.roots
            .keys()
            .filter(|root| path.starts_with(root))
            .max_by_key(|root| root.as_os_str().len())
            .cloned()
    }

    fn add_root(
        &mut self,
        canonical_root: PathBuf,
        recursive: bool,
    ) -> io::Result<WatchRootStatus> {
        open_approved_dir(&canonical_root)?;
        if let Some(existing) = self.roots.get(&canonical_root) {
            if existing.recursive || !recursive {
                return Ok(WatchRootStatus {
                    mode: existing.mode,
                    watched_dirs: existing.watched_dirs.len(),
                    recursive: existing.recursive,
                });
            }
            // Upgrading non-recursive -> recursive: tear down and re-register cleanly.
            self.remove_root(&canonical_root);
        }

        let mut state = RootWatchState {
            canonical_root: canonical_root.clone(),
            recursive,
            mode: WatchMode::Native,
            watched_dirs: BTreeMap::new(),
            watched_identities: HashSet::new(),
            poll_watcher: None,
        };

        let result = self.register_subtree_watches(&mut state, &canonical_root, 0);
        if let Err(reason) = result {
            self.degrade_root(&mut state, reason);
        }

        let status = WatchRootStatus {
            mode: state.mode,
            watched_dirs: state.watched_dirs.len(),
            recursive: state.recursive,
        };
        self.roots.insert(canonical_root, state);
        Ok(status)
    }

    fn remove_root(&mut self, canonical_root: &Path) -> bool {
        let Some(mut state) = self.roots.remove(canonical_root) else {
            return false;
        };
        self.unwatch_all_native(&mut state);
        state.poll_watcher = None;
        self.pending.retain(|_, item| item.root != canonical_root);
        self.ready_upserts.remove(canonical_root);
        self.ready_removals.remove(canonical_root);
        self.ready_removed_prefixes.remove(canonical_root);
        true
    }

    /// Manually registers `NonRecursive` OS watches using `O_NOFOLLOW` BFS so
    /// symlinks are never traversed and OS watch caps are enforced BEFORE `ENOSPC`.
    fn register_subtree_watches(
        &mut self,
        state: &mut RootWatchState,
        start_dir: &Path,
        start_depth: usize,
    ) -> Result<(), String> {
        if state.mode == WatchMode::PollFallback {
            return Ok(());
        }
        if self.native_watcher.is_none() {
            return Err("native filesystem watcher unavailable".into());
        }
        let mut queue = VecDeque::new();
        queue.push_back((start_dir.to_path_buf(), start_depth));
        let mut visited_ids: HashSet<DirIdentity> = HashSet::new();

        while let Some((dir, depth)) = queue.pop_front() {
            if depth > self.config.max_depth {
                continue;
            }
            if state.watched_dirs.contains_key(&dir) {
                continue;
            }
            if dir != state.canonical_root
                && is_excluded_path(&state.canonical_root, &dir, &self.exclusions)
            {
                continue;
            }
            let Ok(dir_file) = open_approved_dir(&dir) else {
                continue;
            };
            let Ok(dir_id) = file_identity(&dir_file) else {
                continue;
            };
            if !visited_ids.insert(dir_id) || state.watched_identities.contains(&dir_id) {
                continue;
            }
            if state.watched_dirs.len() >= self.config.max_watches_per_root {
                return Err(format!(
                    "watch count exceeded per-root limit ({})",
                    self.config.max_watches_per_root
                ));
            }
            if self.total_native_watches >= self.config.max_watches_global {
                return Err(format!(
                    "watch count exceeded global limit ({})",
                    self.config.max_watches_global
                ));
            }

            let Some(watcher) = self.native_watcher.as_mut() else {
                return Err("native filesystem watcher unavailable".into());
            };
            if let Err(err) = watcher.watch(&dir, RecursiveMode::NonRecursive) {
                return Err(format!("OS watcher failed for {}: {err}", dir.display()));
            }
            state.watched_dirs.insert(dir.clone(), dir_id);
            state.watched_identities.insert(dir_id);
            self.total_native_watches += 1;

            if !state.recursive || depth >= self.config.max_depth {
                continue;
            }
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let Ok(ft) = entry.file_type() else {
                    continue;
                };
                if ft.is_symlink() || !ft.is_dir() {
                    continue;
                }
                let child = entry.path();
                if is_excluded_path(&state.canonical_root, &child, &self.exclusions) {
                    continue;
                }
                if let Ok(canon) = child.canonicalize() {
                    if canon.starts_with(&state.canonical_root)
                        && !is_excluded_path(&state.canonical_root, &canon, &self.exclusions)
                    {
                        queue.push_back((canon, depth + 1));
                    }
                }
            }
        }
        Ok(())
    }

    fn unwatch_all_native(&mut self, state: &mut RootWatchState) {
        if let Some(watcher) = self.native_watcher.as_mut() {
            for dir in state.watched_dirs.keys() {
                let _ = watcher.unwatch(dir);
            }
        }
        self.total_native_watches = self
            .total_native_watches
            .saturating_sub(state.watched_dirs.len());
        state.watched_dirs.clear();
        state.watched_identities.clear();
    }

    fn unwatch_prefix_native(&mut self, root: &Path, prefix: &Path) -> bool {
        let Some(state) = self.roots.get_mut(root) else {
            return false;
        };
        let matching: Vec<PathBuf> = state
            .watched_dirs
            .keys()
            .filter(|dir| *dir == prefix || dir.starts_with(prefix))
            .cloned()
            .collect();
        if matching.is_empty() {
            return false;
        }
        for dir in &matching {
            if let Some(watcher) = self.native_watcher.as_mut() {
                let _ = watcher.unwatch(dir);
            }
            if let Some(dir_id) = state.watched_dirs.remove(dir) {
                state.watched_identities.remove(&dir_id);
            }
            self.total_native_watches = self.total_native_watches.saturating_sub(1);
        }
        true
    }

    fn degrade_root(&mut self, state: &mut RootWatchState, reason: String) {
        self.unwatch_all_native(state);
        state.mode = WatchMode::PollFallback;

        let poll_root = state.canonical_root.clone();
        let raw_tx = self.raw_tx.clone();
        let poll_config = NotifyConfig::default()
            .with_poll_interval(self.config.poll_interval)
            .with_follow_symlinks(false);

        match PollWatcher::new(
            move |event| {
                let _ = raw_tx.send(RawNotifyMsg::Poll {
                    root: poll_root.clone(),
                    event,
                });
            },
            poll_config,
        ) {
            Ok(mut poll) => {
                let mode = if state.recursive {
                    RecursiveMode::Recursive
                } else {
                    RecursiveMode::NonRecursive
                };
                if let Err(err) = poll.watch(&state.canonical_root, mode) {
                    self.emit(FsWatchEvent::WatcherDegraded {
                        root: state.canonical_root.clone(),
                        reason: format!("{reason}; poll fallback watch error: {err}"),
                    });
                    return;
                }
                state.poll_watcher = Some(poll);
            }
            Err(err) => {
                self.emit(FsWatchEvent::WatcherDegraded {
                    root: state.canonical_root.clone(),
                    reason: format!("{reason}; poll fallback init error: {err}"),
                });
                return;
            }
        }

        self.emit(FsWatchEvent::WatcherDegraded {
            root: state.canonical_root.clone(),
            reason,
        });
    }

    fn handle_raw_event(&mut self, msg: RawNotifyMsg, now: Instant) {
        let (forced_root, event_res, from_poll) = match msg {
            RawNotifyMsg::Native(res) => (None, res, false),
            RawNotifyMsg::Poll { root, event } => (Some(root), event, true),
        };

        let event = match event_res {
            Ok(event) => event,
            Err(err) => {
                self.handle_notify_error(forced_root, err);
                return;
            }
        };

        if event.need_rescan() {
            let roots: Vec<PathBuf> = if let Some(root) = forced_root {
                vec![root]
            } else if !event.paths.is_empty() {
                event
                    .paths
                    .iter()
                    .filter_map(|p| self.root_for_path(p))
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect()
            } else {
                self.roots.keys().cloned().collect()
            };
            for root in roots {
                self.emit(FsWatchEvent::RescanNeeded {
                    root,
                    reason: "OS watcher queue overflow (Flag::Rescan)".into(),
                });
            }
            return;
        }

        let paths = event.paths.clone();
        match event.kind {
            EventKind::Remove(RemoveKind::Folder) => {
                for path in paths {
                    self.handle_path_removed(&path, forced_root.as_deref(), true, now);
                }
            }
            EventKind::Remove(_) => {
                for path in paths {
                    self.handle_path_removed(&path, forced_root.as_deref(), false, now);
                }
            }
            EventKind::Modify(ModifyKind::Name(RenameMode::From)) => {
                for path in paths {
                    if !path.exists() {
                        self.handle_path_removed(&path, forced_root.as_deref(), false, now);
                    }
                }
            }
            EventKind::Modify(ModifyKind::Name(RenameMode::Both)) => {
                if paths.len() >= 2 {
                    self.handle_path_removed(&paths[0], forced_root.as_deref(), false, now);
                    self.handle_path_appeared(
                        &paths[1],
                        forced_root.as_deref(),
                        true,
                        from_poll,
                        now,
                    );
                } else if let Some(path) = paths.first() {
                    if path.exists() {
                        self.handle_path_appeared(
                            path,
                            forced_root.as_deref(),
                            true,
                            from_poll,
                            now,
                        );
                    } else {
                        self.handle_path_removed(path, forced_root.as_deref(), false, now);
                    }
                }
            }
            EventKind::Modify(ModifyKind::Name(RenameMode::To | RenameMode::Any)) => {
                for path in paths {
                    if path.exists() {
                        self.handle_path_appeared(
                            &path,
                            forced_root.as_deref(),
                            true,
                            from_poll,
                            now,
                        );
                    } else {
                        self.handle_path_removed(&path, forced_root.as_deref(), false, now);
                    }
                }
            }
            EventKind::Create(CreateKind::Folder | CreateKind::Any) => {
                for path in paths {
                    self.handle_path_appeared(&path, forced_root.as_deref(), false, from_poll, now);
                }
            }
            EventKind::Create(CreateKind::File) | EventKind::Modify(ModifyKind::Data(_)) => {
                for path in paths {
                    self.handle_file_activity(&path, forced_root.as_deref(), false, from_poll, now);
                }
            }
            EventKind::Access(AccessKind::Close(AccessMode::Write)) => {
                for path in paths {
                    self.handle_file_activity(&path, forced_root.as_deref(), true, from_poll, now);
                }
            }
            EventKind::Modify(_) => {
                for path in paths {
                    self.handle_file_activity(&path, forced_root.as_deref(), false, from_poll, now);
                }
            }
            _ => {}
        }
    }

    fn handle_notify_error(&mut self, forced_root: Option<PathBuf>, err: notify::Error) {
        let is_enospc = matches!(err.kind, NotifyErrorKind::MaxFilesWatch)
            || matches!(&err.kind, NotifyErrorKind::Io(io_err) if is_watch_limit_io_error(io_err));
        let affected_roots: Vec<PathBuf> = if let Some(root) = forced_root {
            vec![root]
        } else {
            let mut set: BTreeSet<PathBuf> = err
                .paths
                .iter()
                .filter_map(|p| self.root_for_path(p))
                .collect();
            if set.is_empty() {
                set.extend(self.roots.keys().cloned());
            }
            set.into_iter().collect()
        };
        for root in affected_roots {
            if is_enospc {
                if let Some(mut state) = self.roots.remove(&root) {
                    if state.mode == WatchMode::Native {
                        self.degrade_root(&mut state, format!("OS watch limit reached: {err}"));
                    }
                    self.roots.insert(root, state);
                }
            } else {
                self.emit(FsWatchEvent::RescanNeeded {
                    root,
                    reason: format!("watcher error: {err}"),
                });
            }
        }
    }

    fn handle_path_removed(
        &mut self,
        path: &Path,
        forced_root: Option<&Path>,
        known_folder: bool,
        now: Instant,
    ) {
        let Some(root) = forced_root
            .map(Path::to_path_buf)
            .or_else(|| self.root_for_path(path))
        else {
            return;
        };
        let was_watched_dir = self.unwatch_prefix_native(&root, path);
        if known_folder || was_watched_dir {
            self.pending
                .retain(|candidate, _| candidate != path && !candidate.starts_with(path));
            if let Some(upserts) = self.ready_upserts.get_mut(&root) {
                upserts.retain(|candidate| candidate != path && !candidate.starts_with(path));
            }
            self.ready_removed_prefixes
                .entry(root)
                .or_default()
                .insert(path.to_path_buf());
            self.schedule_flush(now);
            return;
        }
        self.pending.remove(path);
        if let Some(upserts) = self.ready_upserts.get_mut(&root) {
            upserts.remove(path);
        }
        if is_excluded_path(&root, path, &self.exclusions) {
            return;
        }
        if is_supported_media_path(path, &self.extensions) {
            self.ready_removals
                .entry(root)
                .or_default()
                .insert(path.to_path_buf());
            self.schedule_flush(now);
        }
    }

    fn handle_path_appeared(
        &mut self,
        path: &Path,
        forced_root: Option<&Path>,
        closed_write: bool,
        from_poll: bool,
        now: Instant,
    ) {
        let Ok(meta) = fs::symlink_metadata(path) else {
            return;
        };
        if meta.file_type().is_symlink() {
            return;
        }
        if meta.is_dir() {
            self.handle_dir_appeared(path, forced_root, now);
        } else if meta.is_file() {
            self.handle_file_activity(path, forced_root, closed_write, from_poll, now);
        }
    }

    fn handle_dir_appeared(&mut self, dir: &Path, forced_root: Option<&Path>, now: Instant) {
        let Some(root) = forced_root
            .map(Path::to_path_buf)
            .or_else(|| self.root_for_path(dir))
        else {
            return;
        };
        let Ok(canonical_dir) = dir.canonicalize() else {
            return;
        };
        if !canonical_dir.starts_with(&root)
            || is_excluded_path(&root, &canonical_dir, &self.exclusions)
            || open_approved_dir(&canonical_dir).is_err()
        {
            return;
        }
        let Some(mut state) = self.roots.remove(&root) else {
            return;
        };
        if !state.recursive {
            self.roots.insert(root, state);
            return;
        }
        let depth = relative_depth(&state.canonical_root, &canonical_dir);
        if depth <= self.config.max_depth && state.mode == WatchMode::Native {
            if let Err(reason) = self.register_subtree_watches(&mut state, &canonical_dir, depth) {
                self.degrade_root(&mut state, reason);
            }
        }
        let is_poll = state.mode == WatchMode::PollFallback;
        self.roots.insert(root.clone(), state);

        // Backfill any files created inside the new/moved-in directory before
        // the OS watch descriptor finished registering.
        let backfilled = walk_subtree_files(
            &root,
            &canonical_dir,
            &self.extensions,
            &self.exclusions,
            self.config.max_depth,
        );
        for file in backfilled {
            self.enqueue_candidate(&root, file, false, is_poll, now);
        }
    }

    fn handle_file_activity(
        &mut self,
        path: &Path,
        forced_root: Option<&Path>,
        closed_write: bool,
        from_poll: bool,
        now: Instant,
    ) {
        let Some(root) = forced_root
            .map(Path::to_path_buf)
            .or_else(|| self.root_for_path(path))
        else {
            return;
        };
        if is_excluded_path(&root, path, &self.exclusions)
            || !is_supported_media_path(path, &self.extensions)
        {
            return;
        }
        let Ok(meta) = fs::symlink_metadata(path) else {
            return;
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            return;
        }
        let Ok(canonical) = path.canonicalize() else {
            return;
        };
        if !canonical.starts_with(&root) || is_excluded_path(&root, &canonical, &self.exclusions) {
            return;
        }
        let root_is_poll = from_poll
            || self
                .roots
                .get(&root)
                .is_some_and(|s| s.mode == WatchMode::PollFallback);
        if root_is_poll && relative_depth(&root, &canonical) > self.config.max_depth {
            return;
        }
        self.enqueue_candidate(&root, canonical, closed_write, root_is_poll, now);
    }

    fn enqueue_candidate(
        &mut self,
        root: &Path,
        canonical: PathBuf,
        closed_write: bool,
        root_is_poll: bool,
        now: Instant,
    ) {
        let Ok((size, mtime_ns)) = file_size_and_mtime(&canonical) else {
            return;
        };
        // Fast path: Linux CLOSE_WRITE or atomic RenameMode::To with valid trailer.
        if closed_write
            && !root_is_poll
            && size > 0
            && !is_video_path(&canonical)
            && verify_settled_media_in_root(root, &canonical).unwrap_or(false)
        {
            self.pending.remove(&canonical);
            self.ready_upserts
                .entry(root.to_path_buf())
                .or_default()
                .insert(canonical);
            self.schedule_flush(now);
            return;
        }

        if !self.pending.contains_key(&canonical) && self.pending.len() >= self.config.max_pending {
            let mut affected_roots: BTreeSet<PathBuf> = self
                .pending
                .values()
                .map(|entry| entry.root.clone())
                .collect();
            affected_roots.insert(root.to_path_buf());
            self.pending.clear();
            for affected_root in affected_roots {
                self.emit(FsWatchEvent::RescanNeeded {
                    root: affected_root,
                    reason: format!(
                        "pending write queue exceeded cap ({})",
                        self.config.max_pending
                    ),
                });
            }
            return;
        }

        let entry = self
            .pending
            .entry(canonical)
            .or_insert_with(|| PendingWrite {
                root: root.to_path_buf(),
                size,
                mtime_ns,
                first_seen: now,
                stable_since: now,
                next_check: now,
                closed: closed_write,
                retries: 0,
            });
        if entry.size != size || entry.mtime_ns != mtime_ns {
            entry.size = size;
            entry.mtime_ns = mtime_ns;
            entry.stable_since = now;
            entry.retries = 0;
        }
        if closed_write {
            entry.closed = true;
        }
        entry.next_check = now;
    }

    fn schedule_flush(&mut self, now: Instant) {
        let target = now + self.config.coalesce_window;
        self.flush_deadline = Some(match self.flush_deadline {
            Some(existing) => existing.min(target),
            None => target,
        });
    }

    fn poll_pending(&mut self, now: Instant) {
        let keys: Vec<PathBuf> = self.pending.keys().cloned().collect();
        for path in keys {
            let Some(entry) = self.pending.get(&path) else {
                continue;
            };
            if now < entry.next_check {
                continue;
            }
            let root = entry.root.clone();
            let root_is_poll = self
                .roots
                .get(&root)
                .is_none_or(|s| s.mode == WatchMode::PollFallback);

            let Ok((size, mtime_ns)) = file_size_and_mtime(&path) else {
                self.pending.remove(&path);
                continue;
            };
            let entry = self.pending.get_mut(&path).expect("checked entry");
            if entry.size != size || entry.mtime_ns != mtime_ns {
                entry.size = size;
                entry.mtime_ns = mtime_ns;
                entry.stable_since = now;
                entry.retries = 0;
                entry.next_check = now + self.config.tick_interval;
                continue;
            }

            if size == 0 {
                if now.duration_since(entry.first_seen) >= DEFAULT_MAX_PENDING_AGE {
                    self.pending.remove(&path);
                } else {
                    entry.next_check = now + DEFAULT_SLOW_RETRY_INTERVAL;
                }
                continue;
            }

            let is_video = is_video_path(&path);
            let settle_needed = if is_video {
                self.config.video_settle_window
            } else if cfg!(target_os = "linux") && !root_is_poll && !entry.closed {
                // On healthy Linux inotify, never admit an unclosed write on the
                // short 200 ms timer; wait for CLOSE_WRITE or the long fallback.
                self.config.unclosed_fallback
            } else if entry.closed && !root_is_poll {
                self.config.coalesce_window
            } else {
                self.config.image_settle_window
            };

            if now.duration_since(entry.stable_since) < settle_needed {
                entry.next_check = entry.stable_since + settle_needed;
                continue;
            }

            match verify_settled_media_in_root(&root, &path) {
                Ok(true) => {
                    self.pending.remove(&path);
                    self.ready_upserts.entry(root).or_default().insert(path);
                    self.schedule_flush(now);
                }
                Ok(false) | Err(_) => {
                    entry.retries = entry.retries.saturating_add(1);
                    if now.duration_since(entry.stable_since) >= DEFAULT_MAX_PENDING_AGE {
                        // Drop only after prolonged unchanged failure; a future
                        // modify event will re-enqueue immediately.
                        self.pending.remove(&path);
                    } else if entry.retries <= FAST_RETRY_LIMIT {
                        entry.next_check = now + self.config.image_settle_window;
                    } else {
                        entry.next_check = now + DEFAULT_SLOW_RETRY_INTERVAL;
                    }
                }
            }
        }
    }

    fn flush_ready(&mut self, now: Instant) {
        let Some(deadline) = self.flush_deadline else {
            return;
        };
        if now < deadline {
            return;
        }
        self.flush_deadline = None;

        for (root, dirs) in std::mem::take(&mut self.ready_removed_prefixes) {
            for dir in dirs {
                self.emit(FsWatchEvent::RemovedPrefix {
                    root: root.clone(),
                    dir,
                });
            }
        }
        for (root, paths) in std::mem::take(&mut self.ready_removals) {
            if !paths.is_empty() {
                self.emit(FsWatchEvent::Removed {
                    root,
                    paths: paths.into_iter().collect(),
                });
            }
        }
        for (root, paths) in std::mem::take(&mut self.ready_upserts) {
            if !paths.is_empty() {
                self.emit(FsWatchEvent::Upserted {
                    root,
                    paths: paths.into_iter().collect(),
                });
            }
        }
    }
}

fn run_worker(
    config: WatchConfig,
    extensions: BTreeSet<String>,
    exclusions: BTreeSet<PathBuf>,
    control_rx: Receiver<ControlMsg>,
    event_tx: Sender<FsWatchEvent>,
    on_event: Option<Arc<dyn Fn() + Send + Sync>>,
    shutdown: Arc<AtomicBool>,
) {
    let (raw_tx, raw_rx) = mpsc::channel();
    let native_tx = raw_tx.clone();
    let native_config = NotifyConfig::default().with_follow_symlinks(false);
    let native_watcher = RecommendedWatcher::new(
        move |res| {
            let _ = native_tx.send(RawNotifyMsg::Native(res));
        },
        native_config,
    )
    .ok();

    let mut state = WorkerState {
        config,
        extensions,
        exclusions,
        native_watcher,
        raw_tx,
        event_tx,
        on_event,
        roots: BTreeMap::new(),
        total_native_watches: 0,
        pending: HashMap::new(),
        ready_upserts: BTreeMap::new(),
        ready_removals: BTreeMap::new(),
        ready_removed_prefixes: BTreeMap::new(),
        flush_deadline: None,
    };

    while !shutdown.load(Ordering::Acquire) {
        // Drain control messages first.
        while let Ok(msg) = control_rx.try_recv() {
            match msg {
                ControlMsg::AddRoot {
                    root,
                    recursive,
                    reply,
                } => {
                    let _ = reply.send(state.add_root(root, recursive));
                }
                ControlMsg::RemoveRoot { root, reply } => {
                    let _ = reply.send(state.remove_root(&root));
                }
                ControlMsg::SetExtensions(exts) => {
                    state.extensions = exts;
                }
                ControlMsg::SetExclusions(excl) => {
                    state.exclusions = excl;
                }
                ControlMsg::QueryStatus { reply } => {
                    let snapshot = state
                        .roots
                        .iter()
                        .map(|(root, rs)| {
                            (
                                root.clone(),
                                WatchRootStatus {
                                    mode: rs.mode,
                                    watched_dirs: rs.watched_dirs.len(),
                                    recursive: rs.recursive,
                                },
                            )
                        })
                        .collect();
                    let _ = reply.send(snapshot);
                }
                ControlMsg::Shutdown => return,
            }
        }

        // Wait up to tick_interval for raw notify events.
        match raw_rx.recv_timeout(state.config.tick_interval) {
            Ok(first) => {
                let now = Instant::now();
                state.handle_raw_event(first, now);
                while let Ok(more) = raw_rx.try_recv() {
                    state.handle_raw_event(more, Instant::now());
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        }

        let now = Instant::now();
        state.poll_pending(now);
        state.flush_ready(now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a valid minimal 1x1 RGB PNG byte sequence (complete with IEND).
    fn valid_png_bytes() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        // IHDR: 1x1, 8-bit RGB (color type 2)
        let ihdr_data = [0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0];
        append_png_chunk(&mut out, *b"IHDR", &ihdr_data);
        // Minimal zlib stream for 1 scanline (filter 0 + 3 zero bytes)
        let idat_data = [
            0x78, 0x01, 0x63, 0x60, 0x60, 0x60, 0x00, 0x00, 0x00, 0x05, 0x00, 0x01,
        ];
        append_png_chunk(&mut out, *b"IDAT", &idat_data);
        out.extend_from_slice(&PNG_IEND_CHUNK);
        out
    }

    fn append_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(&chunk_type);
        out.extend_from_slice(data);
        // CRC placeholder (imagesize only parses IHDR length/width/height; IEND has real CRC)
        out.extend_from_slice(&[0u8; 4]);
    }

    fn valid_gif_bytes() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GIF89a");
        out.extend_from_slice(&1u16.to_le_bytes()); // width
        out.extend_from_slice(&1u16.to_le_bytes()); // height
        out.extend_from_slice(&[0x00, 0x00, 0x00]); // GCT flags, bg, aspect
        out.push(0x3B); // GIF trailer
        out
    }

    fn valid_jpeg_bytes() -> Vec<u8> {
        // Minimal SOI + SOF0 (1x1 grayscale) + EOI for imagesize + 0xFFD9 trailer check.
        vec![
            0xFF, 0xD8, // SOI
            0xFF, 0xC0, // SOF0
            0x00, 0x0B, // length = 11
            0x08, // 8-bit precision
            0x00, 0x01, // height = 1
            0x00, 0x01, // width = 1
            0x01, // 1 component
            0x01, 0x11, 0x00, // component spec
            0xFF, 0xD9, // EOI
        ]
    }

    fn valid_webp_bytes() -> Vec<u8> {
        // Minimal VP8X WebP header with exact RIFF declared size.
        let mut payload = Vec::new();
        payload.extend_from_slice(b"WEBP");
        payload.extend_from_slice(b"VP8X");
        payload.extend_from_slice(&10u32.to_le_bytes());
        payload.extend_from_slice(&[0u8; 4]); // flags
        payload.extend_from_slice(&[0u8, 0, 0]); // width - 1 = 0 => 1px
        payload.extend_from_slice(&[0u8, 0, 0]); // height - 1 = 0 => 1px
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    fn fast_test_config() -> WatchConfig {
        WatchConfig {
            coalesce_window: Duration::from_millis(20),
            image_settle_window: Duration::from_millis(40),
            video_settle_window: Duration::from_millis(80),
            unclosed_fallback: Duration::from_millis(400),
            poll_interval: Duration::from_millis(80),
            tick_interval: Duration::from_millis(15),
            ..WatchConfig::default()
        }
    }

    fn drain_events_until(
        mgr: &LocalWatchManager,
        timeout: Duration,
        mut stop: impl FnMut(&[FsWatchEvent]) -> bool,
    ) -> Vec<FsWatchEvent> {
        let deadline = Instant::now() + timeout;
        let mut events = Vec::new();
        while Instant::now() < deadline {
            if stop(&events) {
                break;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            match mgr.recv_timeout(remaining.min(Duration::from_millis(50))) {
                Ok(evt) => events.push(evt),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        events
    }

    #[test]
    fn trailer_verification_rejects_partial_png_gif_webp_and_accepts_complete() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let png = valid_png_bytes();

        // Truncated PNG (IHDR complete, IEND missing) MUST be rejected!
        let partial_png = root.join("partial.png");
        fs::write(&partial_png, &png[..png.len() - 4]).unwrap();
        assert!(!verify_settled_media(&partial_png).unwrap());

        // Complete PNG with IEND passes.
        fs::write(&partial_png, &png).unwrap();
        assert!(verify_settled_media(&partial_png).unwrap());

        // Truncated GIF without 0x3B fails; complete GIF passes.
        let gif = valid_gif_bytes();
        let gif_path = root.join("anim.gif");
        fs::write(&gif_path, &gif[..gif.len() - 1]).unwrap();
        assert!(!verify_settled_media(&gif_path).unwrap());
        fs::write(&gif_path, &gif).unwrap();
        assert!(verify_settled_media(&gif_path).unwrap());

        // Truncated WebP fails RIFF length check; complete WebP passes.
        let webp = valid_webp_bytes();
        let webp_path = root.join("frame.webp");
        fs::write(&webp_path, &webp[..webp.len() - 2]).unwrap();
        assert!(!verify_settled_media(&webp_path).unwrap());
        fs::write(&webp_path, &webp).unwrap();
        assert!(verify_settled_media(&webp_path).unwrap());

        // Truncated JPEG without 0xFFD9 EOI fails; complete JPEG passes.
        let jpeg = valid_jpeg_bytes();
        let jpeg_path = root.join("photo.jpg");
        fs::write(&jpeg_path, &jpeg[..jpeg.len() - 2]).unwrap();
        assert!(!verify_settled_media(&jpeg_path).unwrap());
        fs::write(&jpeg_path, &jpeg).unwrap();
        assert!(verify_settled_media(&jpeg_path).unwrap());
    }

    /// `dirs::data_local_dir()` and temporary directories are plain drive
    /// paths, while callers that canonicalize pass verbatim `\\?\` paths.
    #[cfg(windows)]
    #[test]
    fn approved_dir_opens_plain_and_verbatim_windows_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let media = tmp.path().join("media");
        fs::create_dir(&media).unwrap();
        for path in [media.clone(), media.canonicalize().unwrap()] {
            let dir = open_approved_dir(&path)
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            assert!(dir.metadata().unwrap().is_dir());
        }
    }

    #[cfg(windows)]
    #[test]
    fn approved_dir_refuses_junctions_parent_components_and_streams_on_windows() {
        let tmp = tempfile::tempdir().unwrap();
        let real = tmp.path().join("real");
        fs::create_dir_all(real.join("inner")).unwrap();
        let link = tmp.path().join("link");
        let made = std::process::Command::new("cmd")
            .arg("/C")
            .arg("mklink")
            .arg("/J")
            .arg(&link)
            .arg(&real)
            .status()
            .unwrap();
        assert!(made.success(), "mklink /J failed: {made}");
        assert!(
            fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink(),
            "mklink /J made no junction"
        );

        let verbatim_link = tmp.path().canonicalize().unwrap().join("link");
        for (path, refusal) in [
            (link.clone(), io::ErrorKind::PermissionDenied),
            (link.join("inner"), io::ErrorKind::PermissionDenied),
            (verbatim_link.join("inner"), io::ErrorKind::PermissionDenied),
            (real.join("..").join("real"), io::ErrorKind::InvalidInput),
            (
                real.join("inner::$INDEX_ALLOCATION"),
                io::ErrorKind::InvalidInput,
            ),
        ] {
            match open_approved_dir(&path) {
                Ok(_) => panic!("{} was opened", path.display()),
                Err(error) => assert_eq!(error.kind(), refusal, "{}: {error}", path.display()),
            }
        }
        open_approved_dir(&real.join("inner")).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn symlink_directories_are_never_traversed_or_watched() {
        use std::os::unix::fs::symlink;

        let outside = tempfile::tempdir().unwrap();
        let outside_file = outside.path().join("secret.png");
        fs::write(&outside_file, valid_png_bytes()).unwrap();

        let root = tempfile::tempdir().unwrap();
        let link = root.path().join("escape_link");
        symlink(outside.path(), &link).unwrap();

        let mgr = LocalWatchManager::start_with_config(
            fast_test_config(),
            BTreeSet::new(),
            BTreeSet::new(),
            None,
        )
        .unwrap();
        let status = mgr.add_root(root.path().to_path_buf(), true).unwrap();
        assert_eq!(status.mode, WatchMode::Native);
        // Only the real root itself is watched; the symlinked dir is skipped.
        assert_eq!(status.watched_dirs, 1);

        // Writing inside the symlink target MUST NOT emit any event.
        fs::write(outside.path().join("secret2.png"), valid_png_bytes()).unwrap();
        let events = drain_events_until(&mgr, Duration::from_millis(200), |evts| !evts.is_empty());
        assert!(
            events.is_empty(),
            "symlinked outside directory must never emit events: {events:?}"
        );

        // Subtree walker also refuses symlinked directories.
        let walked = walk_subtree_files(
            root.path(),
            root.path(),
            &BTreeSet::new(),
            &BTreeSet::new(),
            LOCAL_MAX_DEPTH,
        );
        assert!(walked.is_empty());
    }

    #[test]
    fn dotfiles_part_files_and_exclusions_are_ignored() {
        let root = tempfile::tempdir().unwrap();
        let excluded_dir = root.path().join("cache");
        fs::create_dir_all(&excluded_dir).unwrap();
        let canonical_excluded = excluded_dir.canonicalize().unwrap();
        let exclusions = BTreeSet::from([canonical_excluded]);

        let mgr = LocalWatchManager::start_with_config(
            fast_test_config(),
            BTreeSet::new(),
            exclusions,
            None,
        )
        .unwrap();
        mgr.add_root(root.path().to_path_buf(), true).unwrap();

        // Hidden file, .part file, .tmp file, hidden directory, and excluded dir.
        let hidden_dir = root.path().join(".hidden");
        fs::create_dir_all(&hidden_dir).unwrap();
        fs::write(root.path().join(".dot.png"), valid_png_bytes()).unwrap();
        fs::write(root.path().join("gen.png.part"), valid_png_bytes()).unwrap();
        fs::write(root.path().join("gen.png.tmp"), valid_png_bytes()).unwrap();
        fs::write(hidden_dir.join("inside.png"), valid_png_bytes()).unwrap();
        fs::write(excluded_dir.join("cached.png"), valid_png_bytes()).unwrap();

        // One legitimate file so we confirm the watcher is alive and responsive.
        let good = root.path().join("good.png");
        fs::write(&good, valid_png_bytes()).unwrap();
        let good_canon = good.canonicalize().unwrap();

        let events = drain_events_until(&mgr, Duration::from_secs(3), |evts| {
            evts.iter().any(|e| match e {
                FsWatchEvent::Upserted { paths, .. } => paths.contains(&good_canon),
                _ => false,
            })
        });

        let upserted: Vec<PathBuf> = events
            .iter()
            .filter_map(|e| match e {
                FsWatchEvent::Upserted { paths, .. } => Some(paths.clone()),
                _ => None,
            })
            .flatten()
            .collect();
        assert_eq!(upserted, vec![good_canon]);
    }

    #[test]
    fn partial_png_is_deferred_until_iend_completes() {
        use std::io::Write;

        let root = tempfile::tempdir().unwrap();
        let mgr = LocalWatchManager::start_with_config(
            fast_test_config(),
            BTreeSet::new(),
            BTreeSet::new(),
            None,
        )
        .unwrap();
        mgr.add_root(root.path().to_path_buf(), true).unwrap();

        let png = valid_png_bytes();
        let target = root.path().join("streaming.png");
        {
            let mut file = File::create(&target).unwrap();
            // Write everything EXCEPT the final 6 bytes of IEND and close!
            file.write_all(&png[..png.len() - 6]).unwrap();
            file.flush().unwrap();
        }
        let target_canon = target.canonicalize().unwrap();

        // Must NOT be admitted while truncated.
        let early = drain_events_until(&mgr, Duration::from_millis(250), |evts| {
            evts.iter().any(|e| match e {
                FsWatchEvent::Upserted { paths, .. } => paths.contains(&target_canon),
                _ => false,
            })
        });
        assert!(
            early.is_empty(),
            "truncated PNG without IEND must not be admitted: {early:?}"
        );

        // Now complete the IEND trailer.
        {
            let mut file = fs::OpenOptions::new().append(true).open(&target).unwrap();
            file.write_all(&png[png.len() - 6..]).unwrap();
            file.flush().unwrap();
        }

        let settled = drain_events_until(&mgr, Duration::from_secs(3), |evts| {
            evts.iter().any(|e| match e {
                FsWatchEvent::Upserted { paths, .. } => paths.contains(&target_canon),
                _ => false,
            })
        });
        assert!(
            settled.iter().any(|e| match e {
                FsWatchEvent::Upserted { paths, .. } => paths.contains(&target_canon),
                _ => false,
            }),
            "completed PNG should be admitted promptly, got: {settled:?}"
        );
    }

    #[test]
    fn watch_cap_exceeded_falls_back_to_poll_watcher() {
        let root = tempfile::tempdir().unwrap();
        for idx in 0..5 {
            fs::create_dir_all(root.path().join(format!("sub_{idx}"))).unwrap();
        }

        let mut cfg = fast_test_config();
        cfg.max_watches_per_root = 3; // root + 2 subdirs -> 3rd subdir triggers fallback!
        let mgr = LocalWatchManager::start_with_config(cfg, BTreeSet::new(), BTreeSet::new(), None)
            .unwrap();
        let status = mgr.add_root(root.path().to_path_buf(), true).unwrap();
        assert_eq!(status.mode, WatchMode::PollFallback);
        assert_eq!(status.watched_dirs, 0);

        let root_canon = root.path().canonicalize().unwrap();
        let degraded = drain_events_until(&mgr, Duration::from_secs(2), |evts| {
            evts.iter().any(
                |e| matches!(e, FsWatchEvent::WatcherDegraded { root, .. } if *root == root_canon),
            )
        });
        assert!(degraded.iter().any(|e| matches!(
            e,
            FsWatchEvent::WatcherDegraded { root, .. } if *root == root_canon
        )));

        // PollWatcher still detects new settled files in nested subdirectories!
        let nested_file = root.path().join("sub_4").join("polled.png");
        fs::write(&nested_file, valid_png_bytes()).unwrap();
        let nested_canon = nested_file.canonicalize().unwrap();

        let events = drain_events_until(&mgr, Duration::from_secs(3), |evts| {
            evts.iter().any(|e| match e {
                FsWatchEvent::Upserted { paths, .. } => paths.contains(&nested_canon),
                _ => false,
            })
        });
        assert!(
            events.iter().any(|e| match e {
                FsWatchEvent::Upserted { paths, .. } => paths.contains(&nested_canon),
                _ => false,
            }),
            "PollWatcher fallback must still ingest nested files: {events:?}"
        );
    }

    #[test]
    fn subdir_creation_and_removal_emit_upserts_and_prefix_removal() {
        let root = tempfile::tempdir().unwrap();
        let mgr = LocalWatchManager::start_with_config(
            fast_test_config(),
            BTreeSet::new(),
            BTreeSet::new(),
            None,
        )
        .unwrap();
        mgr.add_root(root.path().to_path_buf(), true).unwrap();

        // Create a nested subdirectory and write a settled PNG inside it.
        let batch = root.path().join("2026-12-12").join("batch_01");
        fs::create_dir_all(&batch).unwrap();
        let img = batch.join("shot.png");
        fs::write(&img, valid_png_bytes()).unwrap();
        let img_canon = img.canonicalize().unwrap();

        let created = drain_events_until(&mgr, Duration::from_secs(3), |evts| {
            evts.iter().any(|e| match e {
                FsWatchEvent::Upserted { paths, .. } => paths.contains(&img_canon),
                _ => false,
            })
        });
        assert!(
            created.iter().any(|e| match e {
                FsWatchEvent::Upserted { paths, .. } => paths.contains(&img_canon),
                _ => false,
            }),
            "nested subdir write should be ingested: {created:?}"
        );

        // Verify source_item_in_root sets std.folder_root, std.source, std.hierarchy.
        let item = source_item_in_root(root.path(), &img_canon, &BTreeSet::new()).unwrap();
        assert_eq!(
            item.facets.get("std.source"),
            Some(&FacetValue::Text("2026-12-12/batch_01".into()))
        );
        assert!(item.facets.contains_key("std.folder_root"));
        assert!(matches!(
            item.facets.get("std.hierarchy"),
            Some(FacetValue::List(parts)) if parts.len() == 3 && parts[1] == "2026-12-12" && parts[2] == "batch_01"
        ));

        // Remove the nested directory; must emit RemovedPrefix or Removed.
        let batch_canon = batch.canonicalize().unwrap();
        fs::remove_dir_all(&batch).unwrap();
        let removed = drain_events_until(&mgr, Duration::from_secs(3), |evts| {
            evts.iter().any(|e| match e {
                FsWatchEvent::RemovedPrefix { dir, .. } => *dir == batch_canon,
                FsWatchEvent::Removed { paths, .. } => paths.contains(&img_canon),
                _ => false,
            })
        });
        assert!(
            removed.iter().any(|e| match e {
                FsWatchEvent::RemovedPrefix { dir, .. } => *dir == batch_canon,
                FsWatchEvent::Removed { paths, .. } => paths.contains(&img_canon),
                _ => false,
            }),
            "removing subdir must emit RemovedPrefix or Removed: {removed:?}"
        );
    }

    #[test]
    fn truncated_scan_never_allows_destructive_reconcile() {
        assert!(should_reconcile_after_scan(&[], false));
        assert!(!should_reconcile_after_scan(&[], true));
        assert!(!should_reconcile_after_scan(
            &["Local scan truncated after 200000 items: /media".into()],
            false
        ));
        assert!(!should_reconcile_after_scan(
            &["Local scan truncated at depth 24: /media".into()],
            false
        ));
        assert!(!should_reconcile_after_scan(
            &["Could not read local source: permission denied".into()],
            false
        ));
    }

    #[cfg(unix)]
    #[test]
    fn verify_settled_media_in_root_rejects_intermediate_symlink_swap_and_outside_paths() {
        use std::os::unix::fs::symlink;

        let outside = tempfile::tempdir().unwrap();
        let outside_canon = outside.path().canonicalize().unwrap();
        let outside_img = outside_canon.join("shot.png");
        fs::write(&outside_img, valid_png_bytes()).unwrap();

        let root_tmp = tempfile::tempdir().unwrap();
        let root = root_tmp.path().canonicalize().unwrap();
        let sub = root.join("sub");
        fs::create_dir_all(&sub).unwrap();
        let img = sub.join("shot.png");
        fs::write(&img, valid_png_bytes()).unwrap();
        assert!(verify_settled_media_in_root(&root, &img).unwrap());
        // Outside path fails containment immediately.
        assert!(!verify_settled_media_in_root(&root, &outside_img).unwrap());

        // Swap intermediate directory `sub` to a symlink pointing outside `root`.
        fs::remove_dir_all(&sub).unwrap();
        symlink(&outside_canon, &sub).unwrap();

        // Direct open_approved without canonicalize MUST fail with ELOOP/ENOTDIR, never Ok(true).
        let err = verify_settled_media_in_root(&root, &img).unwrap_err();
        assert!(
            matches!(err.raw_os_error(), Some(libc::ELOOP | libc::ENOTDIR)),
            "expected ELOOP or ENOTDIR on intermediate symlink swap, got: {err:?}"
        );

        // Leaf symlink pointing outside root also fails with ELOOP.
        let leaf_link = root.join("leaf_link.png");
        symlink(&outside_img, &leaf_link).unwrap();
        let leaf_err = verify_settled_media_in_root(&root, &leaf_link).unwrap_err();
        assert_eq!(leaf_err.raw_os_error(), Some(libc::ELOOP));
    }

    #[test]
    fn hidden_root_directory_itself_is_not_excluded() {
        let base = tempfile::tempdir().unwrap();
        let hidden_root = base.path().join(".hidden_outputs");
        fs::create_dir_all(&hidden_root).unwrap();
        let canon_root = hidden_root.canonicalize().unwrap();

        let good = canon_root.join("render.png");
        let dot = canon_root.join(".dot.png");
        fs::write(&good, valid_png_bytes()).unwrap();
        fs::write(&dot, valid_png_bytes()).unwrap();

        let empty_excl = BTreeSet::new();
        assert!(!is_excluded_path(&canon_root, &canon_root, &empty_excl));
        assert!(!is_excluded_path(&canon_root, &good, &empty_excl));
        assert!(is_excluded_path(&canon_root, &dot, &empty_excl));

        // Explicit exclusion of the hidden root itself is still honored.
        let excl = BTreeSet::from([canon_root.clone()]);
        assert!(is_excluded_path(&canon_root, &canon_root, &excl));

        // Subtree walker discovers valid files inside a hidden root while skipping dotfiles.
        let walked = walk_subtree_files(
            &canon_root,
            &canon_root,
            &BTreeSet::new(),
            &empty_excl,
            LOCAL_MAX_DEPTH,
        );
        assert_eq!(walked, vec![good]);
    }

    #[test]
    fn pending_overflow_emits_rescan_for_all_affected_roots_poll_depth_and_shutdown() {
        let root_a_tmp = tempfile::tempdir().unwrap();
        let root_b_tmp = tempfile::tempdir().unwrap();
        let root_a = root_a_tmp.path().canonicalize().unwrap();
        let root_b = root_b_tmp.path().canonicalize().unwrap();

        let file_a = root_a.join("a.png");
        let file_b = root_b.join("b.png");
        let file_c = root_a.join("c.png");
        let deep_dir = root_b.join("d1").join("d2").join("d3");
        fs::create_dir_all(&deep_dir).unwrap();
        let deep_file = deep_dir.join("too_deep.png");

        // Write partial PNG bytes so enqueue_candidate places files into `pending`.
        let png = valid_png_bytes();
        let partial = &png[..png.len() - 6];
        fs::write(&file_a, partial).unwrap();
        fs::write(&file_b, partial).unwrap();
        fs::write(&file_c, partial).unwrap();
        fs::write(&deep_file, &png).unwrap();

        let (raw_tx, _raw_rx) = mpsc::channel();
        let (event_tx, event_rx) = mpsc::channel();
        let mut cfg = fast_test_config();
        cfg.max_pending = 2;
        cfg.max_depth = 2;

        let mut worker = WorkerState {
            config: cfg,
            extensions: BTreeSet::new(),
            exclusions: BTreeSet::new(),
            native_watcher: None,
            raw_tx,
            event_tx,
            on_event: None,
            roots: BTreeMap::new(),
            total_native_watches: 0,
            pending: HashMap::new(),
            ready_upserts: BTreeMap::new(),
            ready_removals: BTreeMap::new(),
            ready_removed_prefixes: BTreeMap::new(),
            flush_deadline: None,
        };
        worker.roots.insert(
            root_b.clone(),
            RootWatchState {
                canonical_root: root_b.clone(),
                recursive: true,
                mode: WatchMode::PollFallback,
                watched_dirs: BTreeMap::new(),
                watched_identities: HashSet::new(),
                poll_watcher: None,
            },
        );

        // PollFallback depth enforcement ignores files deeper than max_depth (depth 4 > 2).
        let now = Instant::now();
        worker.handle_file_activity(&deep_file, Some(&root_b), false, true, now);
        assert!(worker.pending.is_empty());
        assert!(worker.ready_upserts.is_empty());

        // Fill pending across root_a and root_b, then overflow with file_c.
        worker.enqueue_candidate(&root_a, file_a, false, true, now);
        worker.enqueue_candidate(&root_b, file_b, false, true, now);
        assert_eq!(worker.pending.len(), 2);
        worker.enqueue_candidate(&root_a, file_c, false, true, now);
        assert!(worker.pending.is_empty());

        let mut rescanned = BTreeSet::new();
        while let Ok(evt) = event_rx.try_recv() {
            if let FsWatchEvent::RescanNeeded { root, .. } = evt {
                rescanned.insert(root);
            }
        }
        assert_eq!(rescanned, BTreeSet::from([root_a, root_b]));

        #[cfg(unix)]
        {
            assert!(is_watch_limit_io_error(&io::Error::from_raw_os_error(
                libc::ENOSPC
            )));
            assert!(is_watch_limit_io_error(&io::Error::from_raw_os_error(
                libc::EMFILE
            )));
            assert!(!is_watch_limit_io_error(&io::Error::from_raw_os_error(
                libc::EACCES
            )));
        }

        // Idempotent explicit shutdown on LocalWatchManager.
        let mut mgr = LocalWatchManager::start_with_config(
            fast_test_config(),
            BTreeSet::new(),
            BTreeSet::new(),
            None,
        )
        .unwrap();
        mgr.shutdown();
        mgr.shutdown();
    }
}
