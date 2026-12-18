//! The constrained effects an item action may ask the viewer to perform.
//!
//! A plugin never touches the machine directly: it names a typed effect and
//! this module decides whether the viewer performs it. Nothing here runs a
//! process or opens anything; [`EffectEngine::handle`] returns the
//! [`SideEffect`] to perform, a [`PendingConfirmation`] to put to the user, or
//! a refusal. That keeps every rule below testable without a window.
//!
//! The rules:
//! - `open_url` opens `http` and `https` addresses only, and only after the
//!   user has confirmed the exact address: the first time a plugin asks, and
//!   every time when the plugin is sandboxed (Luau or Wasm), triggered from a
//!   sandboxed viewer module, or its runtime is unknown.
//! - `reveal_path` and `open_path` act on a path only once it is canonical
//!   (so a symlink resolves to where it really points) and inside a root the
//!   user already trusts: the download folder, a folder added as a source, a
//!   folder the host reported, or a result the host reported for an action
//!   job that itself lies in one of those.
//! - `open_path` never opens an executable or a script, whatever its root.
//!   Only images, videos, audio and PDFs open directly; any other plain
//!   file is shown in the file browser instead.
//! - `open_sources` waits for the user's word whenever it would add a local
//!   folder or an address the user's sources do not already hold.

use std::collections::{HashSet, VecDeque};
use std::path::{Component, Path, PathBuf};

use spatial_api::{
    ActionJobState, ActionJobStatus, ControlValues, OpenSourcesMode, PluginRuntimeKind,
    SourceApprovalDecision, SourceApprovalSubmit, SourceEntry, TypedEffect,
};
use spatial_viewer_ui::sanitize_plugin_text;

use crate::sources_store::{entry_references, SourceReference};

/// Extensions of files the OS would run, or that a shell or interpreter
/// takes as a program. Refused outright by `open_path`, in either case.
const EXECUTABLE_EXTENSIONS: [&str; 30] = [
    "exe", "bat", "cmd", "com", "msi", "ps1", "vbs", "js", "mjs", "sh", "bash", "zsh", "py", "rb",
    "pl", "app", "appimage", "desktop", "dll", "so", "dylib", "jar", "scr", "lnk", "bin", "run",
    "command", "wsf", "reg", "hta",
];

/// Extensions `open_path` hands to the default application: images, videos,
/// audio and PDF.
const OPENABLE_EXTENSIONS: [&str; 33] = [
    "png", "jpg", "jpeg", "gif", "webp", "bmp", "avif", "tif", "tiff", "heic", "mp4", "mkv",
    "webm", "mov", "avi", "m4v", "wmv", "flv", "mpg", "mpeg", "ogv", "mp3", "flac", "wav", "ogg",
    "opus", "m4a", "aac", "wma", "aiff", "mka", "pdf", "jxl",
];

/// How many earlier source lists "back" can return to.
const SOURCE_HISTORY_DEPTH: usize = 32;
/// Longest run of an address one prompt line shows.
const PROMPT_LINE_CHARS: usize = 64;

/// `url` as it will be opened, when it names a web page: an `http` or
/// `https` address with a host. Anything else (`file:`, `javascript:`,
/// `data:`, an application's own scheme, a bare string) is refused.
pub(crate) fn validate_open_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("The link is empty.".to_owned());
    }
    if trimmed.chars().any(|character| character.is_control()) {
        return Err("The link holds control characters.".to_owned());
    }
    let parsed =
        reqwest::Url::parse(trimmed).map_err(|_| "The link is not a valid web address.")?;
    match parsed.scheme() {
        "http" | "https" => {}
        other => return Err(format!("Links of kind \"{other}\" are not opened.")),
    }
    if parsed.host_str().is_none_or(str::is_empty) {
        return Err("The link has no host.".to_owned());
    }
    Ok(parsed.to_string())
}

fn lowercase_extension(path: &Path) -> Option<String> {
    path.extension()
        .map(|extension| extension.to_string_lossy().to_ascii_lowercase())
}

fn is_executable_extension(path: &Path) -> bool {
    lowercase_extension(path)
        .is_some_and(|extension| EXECUTABLE_EXTENSIONS.contains(&extension.as_str()))
}

fn is_openable_extension(path: &Path) -> bool {
    lowercase_extension(path)
        .is_some_and(|extension| OPENABLE_EXTENSIONS.contains(&extension.as_str()))
}

#[cfg(unix)]
fn has_execute_bit(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path).is_ok_and(|metadata| metadata.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn has_execute_bit(_path: &Path) -> bool {
    false
}

/// What `open_path` does with a path that passed the root check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PathDisposition {
    /// Hand the file to the default application.
    Open(PathBuf),
    /// Show it in the file browser.
    Reveal(PathBuf),
}

/// The folders (and the exact files) a plugin may point the viewer at.
#[derive(Debug, Default, Clone)]
pub(crate) struct AllowedRoots {
    download_directory: Option<PathBuf>,
    source_roots: Vec<PathBuf>,
    host_directories: Vec<PathBuf>,
    job_results: HashSet<PathBuf>,
}

impl AllowedRoots {
    pub(crate) fn set_download_directory(&mut self, directory: Option<PathBuf>) {
        self.download_directory = directory;
    }

    /// The local folders among the user's sources.
    pub(crate) fn set_source_roots(&mut self, roots: Vec<PathBuf>) {
        self.source_roots = roots;
    }

    /// Replace the download directory advertised by the connected host.
    pub(crate) fn set_host_download_directory(&mut self, directory: Option<PathBuf>) {
        self.host_directories = directory
            .into_iter()
            .filter(|path| {
                path.is_absolute()
                    && path
                        .canonicalize()
                        .is_ok_and(|canonical| canonical == *path && canonical.is_dir())
            })
            .collect();
        let directories: Vec<_> = self
            .directories()
            .filter_map(|root| root.canonicalize().ok())
            .chain(self.host_directories.iter().cloned())
            .collect();
        self.job_results
            .retain(|path| directories.iter().any(|root| path.starts_with(root)));
    }

    fn directories(&self) -> impl Iterator<Item = &PathBuf> {
        self.download_directory.iter().chain(&self.source_roots)
    }

    /// Whether canonical `path` lies in a trusted folder or is a recorded
    /// job result.
    fn contains(&self, canonical: &Path) -> bool {
        self.job_results.contains(canonical)
            || self
                .host_directories
                .iter()
                .any(|root| canonical.starts_with(root))
            || self.directories().any(|root| {
                std::fs::canonicalize(root).is_ok_and(|root| canonical.starts_with(root))
            })
    }

    /// The canonical form of `raw`, if the path exists and lies in a trusted
    /// folder. A path through a symlink is judged by where it ends up.
    pub(crate) fn resolve(&self, raw: &str) -> Result<PathBuf, String> {
        if raw.trim().is_empty() || raw.contains('\0') {
            return Err("The path is empty.".to_owned());
        }
        let canonical =
            std::fs::canonicalize(raw).map_err(|_| "The path does not exist.".to_owned())?;
        if self.contains(&canonical) {
            Ok(canonical)
        } else {
            Err("The path is outside the folders the viewer may act on.".to_owned())
        }
    }

    /// Remembers the result of an action job, when it lies in a trusted
    /// folder. A result anywhere else is not recorded and cannot be shown.
    pub(crate) fn record_job_result(&mut self, raw: &str) -> Result<PathBuf, String> {
        let canonical = self.resolve_in_directories(raw)?;
        self.job_results.insert(canonical.clone());
        Ok(canonical)
    }

    fn resolve_in_directories(&self, raw: &str) -> Result<PathBuf, String> {
        let canonical =
            std::fs::canonicalize(raw).map_err(|_| "The result does not exist.".to_owned())?;
        if self
            .host_directories
            .iter()
            .any(|root| canonical.starts_with(root))
            || self.directories().any(|root| {
                std::fs::canonicalize(root).is_ok_and(|root| canonical.starts_with(root))
            })
        {
            Ok(canonical)
        } else {
            Err("The result is outside the download and source folders.".to_owned())
        }
    }

    /// Where `open_path` on `raw` leads: the file opened, or shown instead.
    pub(crate) fn plan_open(&self, raw: &str) -> Result<PathDisposition, String> {
        let canonical = self.resolve(raw)?;
        if canonical.is_dir() {
            return Ok(PathDisposition::Reveal(canonical));
        }
        if !std::fs::metadata(&canonical).is_ok_and(|metadata| metadata.is_file()) {
            return Err("Only regular files are opened.".to_owned());
        }
        // Both names are judged: a link named like a picture that leads to a
        // script is refused by where it leads, and the reverse by its name.
        // Nothing runnable is handed on, whatever its extension says.
        if is_executable_extension(Path::new(raw))
            || is_executable_extension(&canonical)
            || has_execute_bit(&canonical)
        {
            return Err("Programs and scripts are never opened.".to_owned());
        }
        if is_openable_extension(&canonical) && is_openable_extension(Path::new(raw)) {
            return Ok(PathDisposition::Open(canonical));
        }
        Ok(PathDisposition::Reveal(canonical))
    }
}

/// A change to the user's sources an `open_sources` effect asks for, applied
/// by the viewer once any confirmation is given.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SourceChange {
    pub entries: Vec<SourceEntry>,
    pub mode: OpenSourcesMode,
    pub push_history: bool,
}

/// What the viewer does once an effect passed every rule.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum SideEffect {
    CopyText(String),
    OpenUrl(String),
    Reveal(PathBuf),
    Open(PathBuf),
    Toast {
        message: String,
        is_error: bool,
    },
    ApplySources(SourceChange),
    PatchLayoutControls {
        layout_id: String,
        values: ControlValues,
    },
    JobState {
        job_id: String,
        state: ActionJobState,
    },
}

/// A question put to the user before an effect runs.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ConfirmationKind {
    OpenUrl {
        url: String,
    },
    OpenSources {
        change: SourceChange,
        additions: Vec<String>,
    },
    SourceApproval {
        session_id: String,
        request_id: String,
        plugin_label: String,
        canonical_path: String,
        recursive: bool,
        os_trusted: bool,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PendingConfirmation {
    pub id: u64,
    pub plugin_id: String,
    /// Optional qualified viewer module id when triggered via a Wasm viewer module.
    pub viewer_module_id: Option<String>,
    pub kind: ConfirmationKind,
}

impl PendingConfirmation {
    fn origin_label(&self) -> String {
        match self.viewer_module_id.as_deref() {
            Some(module_id) if !module_id.is_empty() => {
                format!("{} (viewer module {module_id})", self.plugin_id)
            }
            _ => self.plugin_id.clone(),
        }
    }

    /// What the prompt says, one line per row, with the exact address or
    /// location in full.
    pub(crate) fn prompt_lines(&self) -> Vec<String> {
        match &self.kind {
            ConfirmationKind::OpenUrl { url } => {
                let mut lines = vec![format!("{} wants to open this link:", self.origin_label())];
                lines.extend(wrap_chars(url, PROMPT_LINE_CHARS));
                lines
            }
            ConfirmationKind::OpenSources { additions, .. } => {
                let mut lines = vec![format!(
                    "{} wants to add to your sources:",
                    self.origin_label()
                )];
                for addition in additions {
                    lines.extend(wrap_chars(addition, PROMPT_LINE_CHARS));
                }
                lines
            }
            ConfirmationKind::SourceApproval {
                plugin_label,
                canonical_path,
                recursive,
                os_trusted,
                ..
            } => {
                let clean_label = sanitize_plugin_text(plugin_label, 80);
                let clean_id = sanitize_plugin_text(&self.plugin_id, 80);
                let label = if !clean_label.is_empty() {
                    clean_label
                } else if !clean_id.is_empty() {
                    clean_id
                } else {
                    "Unknown plugin".to_owned()
                };
                let trust = if *os_trusted {
                    "OS-trusted plugin"
                } else {
                    "sandboxed plugin"
                };
                let scope = if *recursive {
                    "and its subfolders"
                } else {
                    "top level only"
                };
                let mut lines = vec![format!(
                    "{label} ({trust}) wants to add this local folder ({scope}):"
                )];
                lines.extend(wrap_chars(canonical_path, PROMPT_LINE_CHARS));
                lines.push("Allowing shares this folder for this session only.".to_owned());
                lines
            }
        }
    }

    pub(crate) fn title(&self) -> &'static str {
        match self.kind {
            ConfirmationKind::OpenUrl { .. } => "Open link?",
            ConfirmationKind::OpenSources { .. } => "Change sources?",
            ConfirmationKind::SourceApproval { .. } => "Add local folder?",
        }
    }
}

fn wrap_chars(text: &str, width: usize) -> Vec<String> {
    let characters: Vec<char> = text.chars().collect();
    characters
        .chunks(width.max(1))
        .map(|chunk| chunk.iter().collect())
        .collect()
}

/// Who asked: the plugin behind the action, its runtime when known, and the
/// sources the user holds now.
pub(crate) struct EffectContext<'a> {
    pub plugin_id: &'a str,
    pub runtime: Option<PluginRuntimeKind>,
    pub current_sources: &'a [SourceEntry],
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum EffectOutcome {
    Run(SideEffect),
    /// Waits for [`EffectEngine::answer`].
    Confirm(u64),
    Refused(String),
}

/// The earlier source lists "back" returns to, newest last.
#[derive(Debug, Default, Clone)]
pub(crate) struct SourceNavigator {
    history: Vec<Vec<SourceEntry>>,
}

impl SourceNavigator {
    pub(crate) fn can_go_back(&self) -> bool {
        !self.history.is_empty()
    }

    /// The sources after `change` is applied to `current`. With
    /// `push_history`, `current` joins the back stack, unless the change
    /// leaves it as it is.
    pub(crate) fn apply(
        &mut self,
        current: &[SourceEntry],
        change: &SourceChange,
    ) -> Vec<SourceEntry> {
        let next = match change.mode {
            OpenSourcesMode::Add => {
                let mut next = current.to_vec();
                for entry in &change.entries {
                    if !next.iter().any(|held| same_source(held, entry)) {
                        next.push(entry.clone());
                    }
                }
                next
            }
            OpenSourcesMode::Replace | OpenSourcesMode::Unknown => {
                dedupe_sources(change.entries.clone())
            }
        };
        if change.push_history && !same_sources(current, &next) {
            self.history.push(current.to_vec());
            if self.history.len() > SOURCE_HISTORY_DEPTH {
                self.history.remove(0);
            }
        }
        next
    }

    /// The sources "back" returns to, leaving the stack one shorter.
    pub(crate) fn back(&mut self) -> Option<Vec<SourceEntry>> {
        self.history.pop()
    }

    #[cfg(test)]
    pub(crate) fn depth(&self) -> usize {
        self.history.len()
    }
}

fn same_source(left: &SourceEntry, right: &SourceEntry) -> bool {
    left.plugin_id == right.plugin_id && left.config == right.config
}

pub(crate) fn same_sources(left: &[SourceEntry], right: &[SourceEntry]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| same_source(left, right))
}

fn dedupe_sources(entries: Vec<SourceEntry>) -> Vec<SourceEntry> {
    let mut kept: Vec<SourceEntry> = Vec::with_capacity(entries.len());
    for entry in entries {
        if !kept.iter().any(|held| same_source(held, &entry)) {
            kept.push(entry);
        }
    }
    kept
}

/// Decides what each typed effect does.
#[derive(Debug, Default)]
pub(crate) struct EffectEngine {
    pub(crate) roots: AllowedRoots,
    pub(crate) navigator: SourceNavigator,
    confirmed_url_plugins: HashSet<String>,
    /// Locations the user confirmed adding, so a plugin asking again for the
    /// same ones is not asked again.
    approved_references: HashSet<SourceReference>,
    pending: VecDeque<PendingConfirmation>,
    /// Host dynamic-source approval modals presented independently of
    /// `item_actions_v1` support.
    pending_source_approvals: VecDeque<PendingConfirmation>,
    /// Resolved host dynamic-source approval decisions waiting to be posted to
    /// `POST /sources/approval`.
    resolved_source_approvals: VecDeque<SourceApprovalSubmit>,
    next_id: u64,
}

/// Validates a host-provided `SourceApprovalRequest::canonical_path` before it
/// may be displayed to the user. Rejects empty, relative, traversal (`.` / `..`),
/// NUL, ASCII control, and Unicode BiDi override/isolate characters.
pub(crate) fn validate_source_approval_path(canonical_path: &str) -> Result<(), &'static str> {
    if canonical_path.trim().is_empty() {
        return Err("source approval path is empty");
    }
    if canonical_path.chars().any(is_forbidden_approval_path_char) {
        return Err("source approval path contains control or BiDi formatting characters");
    }
    let path = Path::new(canonical_path);
    if !path.is_absolute() {
        return Err("source approval path must be absolute");
    }
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir | Component::CurDir))
        || canonical_path
            .split(['/', '\\'])
            .any(|segment| segment == "." || segment == "..")
    {
        return Err("source approval path must not contain relative traversal segments");
    }
    Ok(())
}

fn is_forbidden_approval_path_char(ch: char) -> bool {
    ch == '\0'
        || ch.is_control()
        || matches!(
            ch,
            '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
        )
}

impl EffectEngine {
    /// Whether `open_url` from this plugin needs the user's word now.
    fn url_needs_confirmation(
        &self,
        plugin_id: &str,
        runtime: Option<PluginRuntimeKind>,
        viewer_module_id: Option<&str>,
    ) -> bool {
        if viewer_module_id.is_some() {
            return true;
        }
        match runtime {
            Some(PluginRuntimeKind::Luau)
            | Some(PluginRuntimeKind::Wasm)
            | Some(PluginRuntimeKind::Unknown)
            | None => true,
            Some(_) => !self.confirmed_url_plugins.contains(plugin_id),
        }
    }

    fn queue(
        &mut self,
        plugin_id: &str,
        viewer_module_id: Option<&str>,
        kind: ConfirmationKind,
    ) -> u64 {
        self.next_id += 1;
        let id = self.next_id;
        self.pending.push_back(PendingConfirmation {
            id,
            plugin_id: plugin_id.to_owned(),
            viewer_module_id: viewer_module_id.map(str::to_owned),
            kind,
        });
        id
    }

    /// Queues a host-requested dynamic local source approval for explicit user
    /// confirmation (never auto-approving untrusted plugin paths).
    ///
    /// Drops requests with empty `session_id` or `request_id`. Fails closed by
    /// queuing an immediate `SourceApprovalDecision::Deny` (and returning `None`
    /// with no modal) if `canonical_path` fails strict validation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn queue_source_approval(
        &mut self,
        session_id: String,
        request_id: String,
        plugin_id: String,
        plugin_label: String,
        canonical_path: String,
        recursive: bool,
        os_trusted: bool,
    ) -> Option<u64> {
        if session_id.trim().is_empty() || request_id.trim().is_empty() {
            return None;
        }
        if validate_source_approval_path(&canonical_path).is_err() {
            let already_resolved = self
                .resolved_source_approvals
                .iter()
                .any(|item| item.session_id == session_id && item.request_id == request_id);
            if !already_resolved {
                self.resolved_source_approvals
                    .push_back(SourceApprovalSubmit {
                        session_id,
                        request_id,
                        decision: SourceApprovalDecision::Deny,
                    });
            }
            return None;
        }
        if let Some(existing) = self.pending_source_approvals.iter().find(|item| {
            matches!(
                &item.kind,
                ConfirmationKind::SourceApproval {
                    session_id: sid,
                    request_id: rid,
                    ..
                } if *sid == session_id && *rid == request_id
            )
        }) {
            return Some(existing.id);
        }
        self.next_id += 1;
        let id = self.next_id;
        self.pending_source_approvals
            .push_back(PendingConfirmation {
                id,
                plugin_id,
                viewer_module_id: None,
                kind: ConfirmationKind::SourceApproval {
                    session_id,
                    request_id,
                    plugin_label,
                    canonical_path,
                    recursive,
                    os_trusted,
                },
            });
        Some(id)
    }

    /// Drops pending and resolved host source approvals belonging to other sessions.
    pub(crate) fn clear_source_approvals_for_session(&mut self, keep_session_id: Option<&str>) {
        self.pending.retain(|item| match &item.kind {
            ConfirmationKind::SourceApproval { session_id, .. } => {
                keep_session_id == Some(session_id.as_str())
            }
            _ => true,
        });
        self.pending_source_approvals
            .retain(|item| match &item.kind {
                ConfirmationKind::SourceApproval { session_id, .. } => {
                    keep_session_id == Some(session_id.as_str())
                }
                _ => true,
            });
        self.resolved_source_approvals
            .retain(|submit| keep_session_id == Some(submit.session_id.as_str()));
    }

    /// The oldest host dynamic-source approval waiting for an explicit user answer.
    pub(crate) fn next_source_approval(&self) -> Option<&PendingConfirmation> {
        self.pending_source_approvals.front()
    }

    /// Returns whether source approval `id` is still awaiting a user answer.
    pub(crate) fn has_pending_source_approval(&self, id: u64) -> bool {
        self.pending_source_approvals
            .iter()
            .any(|pending| pending.id == id)
    }

    /// Fails closed by denying all currently pending host source approvals
    /// (for example when no confirmation UI is available to present them).
    pub(crate) fn deny_all_pending_source_approvals(&mut self) {
        while let Some(pending) = self.pending_source_approvals.pop_front() {
            if let ConfirmationKind::SourceApproval {
                session_id,
                request_id,
                ..
            } = pending.kind
            {
                self.resolved_source_approvals
                    .push_back(SourceApprovalSubmit {
                        session_id,
                        request_id,
                        decision: SourceApprovalDecision::Deny,
                    });
            }
        }
    }

    /// Drains user-answered host source approvals ready to submit via `POST /sources/approval`.
    pub(crate) fn drain_source_approvals(&mut self) -> Vec<SourceApprovalSubmit> {
        self.resolved_source_approvals.drain(..).collect()
    }

    /// Answers a pending `SourceApproval` confirmation with an explicit
    /// [`SourceApprovalDecision`] (`AllowOnce`, `AllowAlways`, or `Deny`).
    pub(crate) fn answer_source_approval(
        &mut self,
        id: u64,
        decision: SourceApprovalDecision,
    ) -> bool {
        let Some(at) = self
            .pending_source_approvals
            .iter()
            .position(|pending| pending.id == id)
        else {
            return false;
        };
        let Some(pending) = self.pending_source_approvals.remove(at) else {
            return false;
        };
        if let ConfirmationKind::SourceApproval {
            session_id,
            request_id,
            ..
        } = pending.kind
        {
            self.resolved_source_approvals
                .push_back(SourceApprovalSubmit {
                    session_id,
                    request_id,
                    decision,
                });
            true
        } else {
            false
        }
    }

    /// The oldest confirmation waiting for an answer.
    pub(crate) fn next_confirmation(&self) -> Option<&PendingConfirmation> {
        self.pending.front()
    }

    #[cfg(test)]
    pub(crate) fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// The user's answer to confirmation `id`. `Allow` yields what the
    /// confirmation held back.
    pub(crate) fn answer(&mut self, id: u64, allow: bool) -> Option<SideEffect> {
        let Some(at) = self.pending.iter().position(|pending| pending.id == id) else {
            let decision = if allow {
                SourceApprovalDecision::AllowOnce
            } else {
                SourceApprovalDecision::Deny
            };
            let _ = self.answer_source_approval(id, decision);
            return None;
        };
        let pending = self.pending.remove(at)?;
        match pending.kind {
            ConfirmationKind::SourceApproval {
                session_id,
                request_id,
                ..
            } => {
                self.resolved_source_approvals
                    .push_back(SourceApprovalSubmit {
                        session_id,
                        request_id,
                        decision: if allow {
                            SourceApprovalDecision::AllowOnce
                        } else {
                            SourceApprovalDecision::Deny
                        },
                    });
                None
            }
            ConfirmationKind::OpenUrl { url } => {
                if !allow {
                    return None;
                }
                if pending.viewer_module_id.is_none() {
                    self.confirmed_url_plugins.insert(pending.plugin_id);
                }
                Some(SideEffect::OpenUrl(url))
            }
            ConfirmationKind::OpenSources { change, .. } => {
                if !allow {
                    return None;
                }
                for entry in &change.entries {
                    self.approved_references.extend(entry_references(entry));
                }
                Some(SideEffect::ApplySources(change))
            }
        }
    }

    /// What `effect` from `context` leads to.
    pub(crate) fn handle(
        &mut self,
        context: &EffectContext<'_>,
        effect: TypedEffect,
    ) -> EffectOutcome {
        self.handle_internal(None, context, effect)
    }

    /// What `effect` leads to when dispatched via a sandboxed viewer module.
    /// Always records viewer-module provenance on confirmations and never skips
    /// `open_url` confirmation.
    pub(crate) fn handle_from_viewer_module(
        &mut self,
        viewer_module_id: &str,
        context: &EffectContext<'_>,
        effect: TypedEffect,
    ) -> EffectOutcome {
        self.handle_internal(Some(viewer_module_id), context, effect)
    }

    fn handle_internal(
        &mut self,
        viewer_module_id: Option<&str>,
        context: &EffectContext<'_>,
        effect: TypedEffect,
    ) -> EffectOutcome {
        match effect {
            TypedEffect::CopyText { text } => EffectOutcome::Run(SideEffect::CopyText(text)),
            TypedEffect::Toast { message, is_error } => {
                EffectOutcome::Run(SideEffect::Toast { message, is_error })
            }
            TypedEffect::OpenUrl { url } => match validate_open_url(&url) {
                Ok(url) => {
                    if self.url_needs_confirmation(
                        context.plugin_id,
                        context.runtime,
                        viewer_module_id,
                    ) {
                        EffectOutcome::Confirm(self.queue(
                            context.plugin_id,
                            viewer_module_id,
                            ConfirmationKind::OpenUrl { url },
                        ))
                    } else {
                        EffectOutcome::Run(SideEffect::OpenUrl(url))
                    }
                }
                Err(reason) => EffectOutcome::Refused(reason),
            },
            TypedEffect::RevealPath { path } => match self.roots.resolve(&path) {
                Ok(path) => EffectOutcome::Run(SideEffect::Reveal(path)),
                Err(reason) => EffectOutcome::Refused(reason),
            },
            TypedEffect::OpenPath { path } => match self.roots.plan_open(&path) {
                Ok(PathDisposition::Open(path)) => EffectOutcome::Run(SideEffect::Open(path)),
                Ok(PathDisposition::Reveal(path)) => EffectOutcome::Run(SideEffect::Reveal(path)),
                Err(reason) => EffectOutcome::Refused(reason),
            },
            TypedEffect::OpenSources {
                entries,
                mode,
                push_history,
            } => {
                if entries.is_empty() && mode != OpenSourcesMode::Replace {
                    return EffectOutcome::Refused("The action named no sources.".to_owned());
                }
                let change = SourceChange {
                    entries,
                    mode,
                    push_history,
                };
                let additions = self.unapproved_references(context.current_sources, &change);
                if additions.is_empty() {
                    EffectOutcome::Run(SideEffect::ApplySources(change))
                } else {
                    EffectOutcome::Confirm(self.queue(
                        context.plugin_id,
                        viewer_module_id,
                        ConfirmationKind::OpenSources { change, additions },
                    ))
                }
            }
            TypedEffect::PatchLayoutControls { layout_id, values } => {
                if layout_id.trim().is_empty() || values.is_empty() {
                    EffectOutcome::Refused(
                        "The layout control patch did not name a layout and values.".to_owned(),
                    )
                } else {
                    EffectOutcome::Run(SideEffect::PatchLayoutControls { layout_id, values })
                }
            }
            TypedEffect::SetActionState { job_id, mut state } => {
                if let Some(result) = state.result_path.clone() {
                    if state.status == ActionJobStatus::Completed {
                        if let Err(reason) = self.roots.record_job_result(&result) {
                            state.result_path = None;
                            state.detail = Some(reason);
                        }
                    } else {
                        state.result_path = None;
                    }
                }
                EffectOutcome::Run(SideEffect::JobState { job_id, state })
            }
            TypedEffect::Unknown => {
                EffectOutcome::Refused("The viewer does not know this effect.".to_owned())
            }
        }
    }

    /// The local folders and addresses `change` would add that neither the
    /// user's sources, nor the earlier lists "back" reaches, nor an earlier
    /// confirmation already hold.
    fn unapproved_references(&self, current: &[SourceEntry], change: &SourceChange) -> Vec<String> {
        let mut known: HashSet<SourceReference> = self.approved_references.clone();
        for entry in current
            .iter()
            .chain(self.navigator.history.iter().flatten())
        {
            known.extend(entry_references(entry));
        }
        let mut additions: Vec<String> = Vec::new();
        for entry in &change.entries {
            for reference in entry_references(entry) {
                if !known.contains(&reference) && !additions.contains(&reference.describe()) {
                    additions.push(reference.describe());
                }
            }
        }
        additions
    }
}

/// `posix` made absolute on this platform, for source-approval fixtures that
/// never touch the disk. The host only sends canonical paths, and on Windows
/// a path needs a drive to be absolute.
#[cfg(test)]
pub(crate) fn absolute_test_path(posix: &str) -> String {
    if cfg!(windows) {
        format!("C:{posix}")
    } else {
        posix.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_api::{ControlValue, ControlValues};
    use std::sync::atomic::{AtomicU32, Ordering};

    static COUNTER: AtomicU32 = AtomicU32::new(0);

    /// A scratch folder removed when dropped.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "spatial-viewer-effects-{}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&path).expect("scratch folder");
            Self(std::fs::canonicalize(path).expect("canonical scratch folder"))
        }

        fn file(&self, relative: &str) -> PathBuf {
            let path = self.0.join(relative);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).expect("parent folder");
            }
            std::fs::write(&path, b"x").expect("scratch file");
            path
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn context<'a>(
        runtime: Option<PluginRuntimeKind>,
        sources: &'a [SourceEntry],
    ) -> EffectContext<'a> {
        EffectContext {
            plugin_id: "example.plugin",
            runtime,
            current_sources: sources,
        }
    }

    fn engine_with_download(scratch: &Scratch) -> EffectEngine {
        let mut engine = EffectEngine::default();
        engine
            .roots
            .set_download_directory(Some(scratch.0.join("downloads")));
        std::fs::create_dir_all(scratch.0.join("downloads")).expect("downloads");
        engine
    }

    fn local(path: &str) -> SourceEntry {
        SourceEntry {
            plugin_id: "core.local_fs".to_owned(),
            entry_id: String::new(),
            config: ControlValues::from([("path".to_owned(), ControlValue::Text(path.to_owned()))]),
        }
    }

    fn page(url: &str) -> SourceEntry {
        SourceEntry {
            plugin_id: "builtin:url-catalog".to_owned(),
            entry_id: String::new(),
            config: ControlValues::from([("url".to_owned(), ControlValue::Text(url.to_owned()))]),
        }
    }

    #[test]
    fn reveal_allows_a_canonical_catalog_download_and_rejects_traversal() {
        let temp = Scratch::new();
        let downloads = temp.0.join("downloads");
        std::fs::create_dir(&downloads).unwrap();
        let media = downloads.join("image.png");
        std::fs::write(&media, b"image").unwrap();
        std::fs::write(temp.0.join("secret"), b"secret").unwrap();

        let mut roots = AllowedRoots::default();
        roots.set_host_download_directory(Some(downloads.canonicalize().unwrap()));
        assert_eq!(
            roots.record_job_result(media.to_str().unwrap()).unwrap(),
            media.canonicalize().unwrap()
        );
        assert!(roots
            .resolve(downloads.join("../secret").to_str().unwrap())
            .is_err());
        roots.set_host_download_directory(None);
        assert!(roots.resolve(media.to_str().unwrap()).is_err());
    }

    #[test]
    fn only_http_and_https_links_are_opened() {
        assert_eq!(
            validate_open_url(" https://example.com/a b ").as_deref(),
            Ok("https://example.com/a%20b")
        );
        assert!(validate_open_url("http://example.com").is_ok());
        for refused in [
            "file:///etc/passwd",
            "javascript:alert(1)",
            "data:text/html,<b>x</b>",
            "xdg-open:something",
            "custom://foo",
            "ftp://example.com/file",
            "",
            "   ",
            "example.com",
            "https://",
            "https://exa\nmple.com",
        ] {
            assert!(
                validate_open_url(refused).is_err(),
                "{refused:?} must be refused"
            );
        }
    }

    #[test]
    fn a_first_link_from_a_native_plugin_asks_once_then_goes_ahead() {
        let mut engine = EffectEngine::default();
        let runtime = Some(PluginRuntimeKind::Rust);
        let open = || TypedEffect::OpenUrl {
            url: "https://example.com/page".to_owned(),
        };
        let EffectOutcome::Confirm(id) = engine.handle(&context(runtime, &[]), open()) else {
            panic!("the first link asks");
        };
        let prompt = engine
            .next_confirmation()
            .expect("prompt waits")
            .prompt_lines();
        assert!(prompt
            .iter()
            .any(|line| line.contains("https://example.com/page")));
        assert_eq!(
            engine.answer(id, true),
            Some(SideEffect::OpenUrl("https://example.com/page".to_owned()))
        );
        assert_eq!(
            engine.handle(&context(runtime, &[]), open()),
            EffectOutcome::Run(SideEffect::OpenUrl("https://example.com/page".to_owned()))
        );
    }

    #[test]
    fn a_declined_link_is_not_opened_and_is_asked_again() {
        let mut engine = EffectEngine::default();
        let runtime = Some(PluginRuntimeKind::Python);
        let open = || TypedEffect::OpenUrl {
            url: "https://example.com".to_owned(),
        };
        let EffectOutcome::Confirm(id) = engine.handle(&context(runtime, &[]), open()) else {
            panic!("asks");
        };
        assert_eq!(engine.answer(id, false), None);
        assert!(matches!(
            engine.handle(&context(runtime, &[]), open()),
            EffectOutcome::Confirm(_)
        ));
    }

    #[test]
    fn links_from_sandboxed_or_unknown_plugins_always_ask() {
        for runtime in [
            Some(PluginRuntimeKind::Luau),
            Some(PluginRuntimeKind::Unknown),
            None,
        ] {
            let mut engine = EffectEngine::default();
            for _ in 0..3 {
                let outcome = engine.handle(
                    &context(runtime, &[]),
                    TypedEffect::OpenUrl {
                        url: "https://example.com".to_owned(),
                    },
                );
                let EffectOutcome::Confirm(id) = outcome else {
                    panic!("{runtime:?} must be asked every time");
                };
                assert!(engine.answer(id, true).is_some());
            }
        }
    }

    #[test]
    fn refused_links_never_reach_the_prompt() {
        let mut engine = EffectEngine::default();
        for url in [
            "file:///etc/passwd",
            "javascript:alert(1)",
            "xdg-open:x",
            "custom://foo",
        ] {
            let outcome = engine.handle(
                &context(Some(PluginRuntimeKind::Rust), &[]),
                TypedEffect::OpenUrl {
                    url: url.to_owned(),
                },
            );
            assert!(matches!(outcome, EffectOutcome::Refused(_)), "{url}");
        }
        assert!(!engine.has_pending());
    }

    #[test]
    fn open_path_opens_media_in_an_allowed_root() {
        let scratch = Scratch::new();
        let engine = engine_with_download(&scratch);
        let picture = scratch.file("downloads/site/a.PNG");
        let outcome = engine.roots.plan_open(&picture.to_string_lossy());
        assert_eq!(outcome, Ok(PathDisposition::Open(picture)));
        for name in ["clip.mp4", "song.flac", "doc.pdf"] {
            let path = scratch.file(&format!("downloads/{name}"));
            assert_eq!(
                engine.roots.plan_open(&path.to_string_lossy()),
                Ok(PathDisposition::Open(path))
            );
        }
    }

    #[test]
    fn open_path_never_opens_programs_or_scripts() {
        let scratch = Scratch::new();
        let engine = engine_with_download(&scratch);
        for name in [
            "a.exe",
            "a.sh",
            "a.py",
            "a.desktop",
            "a.AppImage",
            "a.BAT",
            "a.cmd",
            "a.ps1",
            "a.jar",
            "a.lnk",
            "a.dll",
            "a.so",
            "a.js",
            "a.vbs",
            "a.msi",
            "a.scr",
            "a.rb",
            "a.pl",
            "a.zsh",
            "a.bash",
            "a.dylib",
            "a.app",
            "a.com",
            "a.mjs",
        ] {
            let path = scratch.file(&format!("downloads/{name}"));
            assert!(
                engine.roots.plan_open(&path.to_string_lossy()).is_err(),
                "{name} must be refused"
            );
        }
    }

    #[test]
    fn other_plain_files_fall_back_to_the_file_browser() {
        let scratch = Scratch::new();
        let engine = engine_with_download(&scratch);
        for name in ["notes.txt", "data.json", "archive.zip", "noextension"] {
            let path = scratch.file(&format!("downloads/{name}"));
            assert_eq!(
                engine.roots.plan_open(&path.to_string_lossy()),
                Ok(PathDisposition::Reveal(path)),
                "{name}"
            );
        }
        let folder = scratch.0.join("downloads/folder");
        std::fs::create_dir_all(&folder).expect("folder");
        assert_eq!(
            engine.roots.plan_open(&folder.to_string_lossy()),
            Ok(PathDisposition::Reveal(folder))
        );
    }

    #[cfg(unix)]
    #[test]
    fn an_executable_file_without_a_known_extension_is_refused() {
        use std::os::unix::fs::PermissionsExt;
        let scratch = Scratch::new();
        let engine = engine_with_download(&scratch);
        let tool = scratch.file("downloads/tool");
        std::fs::set_permissions(&tool, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        assert!(engine.roots.plan_open(&tool.to_string_lossy()).is_err());
        let picture = scratch.file("downloads/picture.png");
        std::fs::set_permissions(&picture, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        assert_eq!(
            engine.roots.plan_open(&picture.to_string_lossy()),
            Err("Programs and scripts are never opened.".to_owned()),
            "an executable mode bit is judged before the media extension"
        );
        std::fs::set_permissions(&picture, std::fs::Permissions::from_mode(0o644)).expect("chmod");
        assert_eq!(
            engine.roots.plan_open(&picture.to_string_lossy()),
            Ok(PathDisposition::Open(picture))
        );
    }

    #[cfg(unix)]
    #[test]
    fn special_files_are_never_handed_on() {
        let scratch = Scratch::new();
        let engine = engine_with_download(&scratch);
        let socket = scratch.0.join("downloads/picture.png");
        let _listener = std::os::unix::net::UnixListener::bind(&socket).expect("socket");
        assert_eq!(
            engine.roots.plan_open(&socket.to_string_lossy()),
            Err("Only regular files are opened.".to_owned())
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_cannot_escape_the_allowed_roots() {
        use std::os::unix::fs::symlink;
        let scratch = Scratch::new();
        let engine = engine_with_download(&scratch);
        let outside = scratch.file("outside/secret.png");
        symlink(&outside, scratch.0.join("downloads/link.png")).expect("symlink");
        let link = scratch.0.join("downloads/link.png");
        assert!(engine.roots.plan_open(&link.to_string_lossy()).is_err());
        assert!(engine.roots.resolve(&link.to_string_lossy()).is_err());
        let script = scratch.file("outside/run.sh");
        symlink(&script, scratch.0.join("downloads/pretty.png")).expect("symlink");
        let pretty = scratch.0.join("downloads/pretty.png");
        assert!(engine.roots.plan_open(&pretty.to_string_lossy()).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn a_link_inside_the_root_to_a_script_in_the_root_is_still_refused() {
        use std::os::unix::fs::symlink;
        let scratch = Scratch::new();
        let engine = engine_with_download(&scratch);
        let script = scratch.file("downloads/run.sh");
        symlink(&script, scratch.0.join("downloads/pretty.png")).expect("symlink");
        let pretty = scratch.0.join("downloads/pretty.png");
        assert!(engine.roots.plan_open(&pretty.to_string_lossy()).is_err());
    }

    #[test]
    fn reveal_refuses_missing_and_outside_paths() {
        let scratch = Scratch::new();
        let mut engine = engine_with_download(&scratch);
        let inside = scratch.file("downloads/a.txt");
        let outside = scratch.file("elsewhere/b.txt");
        let ctx = context(Some(PluginRuntimeKind::Rust), &[]);
        assert_eq!(
            engine.handle(
                &ctx,
                TypedEffect::RevealPath {
                    path: inside.to_string_lossy().into_owned()
                }
            ),
            EffectOutcome::Run(SideEffect::Reveal(inside.clone()))
        );
        for path in [
            outside.to_string_lossy().into_owned(),
            scratch
                .0
                .join("downloads/missing.txt")
                .to_string_lossy()
                .into_owned(),
            "/etc/passwd".to_owned(),
            String::new(),
            scratch
                .0
                .join("downloads/../elsewhere/b.txt")
                .to_string_lossy()
                .into_owned(),
        ] {
            assert!(
                matches!(
                    engine.handle(&ctx, TypedEffect::RevealPath { path: path.clone() }),
                    EffectOutcome::Refused(_)
                ),
                "{path:?} must be refused"
            );
        }
    }

    #[test]
    fn a_folder_the_user_added_as_a_source_is_an_allowed_root() {
        let scratch = Scratch::new();
        let mut engine = EffectEngine::default();
        let path = scratch.file("library/a.png");
        assert!(engine.roots.resolve(&path.to_string_lossy()).is_err());
        engine
            .roots
            .set_source_roots(vec![scratch.0.join("library")]);
        assert_eq!(engine.roots.resolve(&path.to_string_lossy()), Ok(path));
    }

    #[test]
    fn a_folder_the_host_reported_is_an_allowed_root() {
        let scratch = Scratch::new();
        let mut engine = EffectEngine::default();
        let path = scratch.file("host-cache/a.json");
        assert!(engine.roots.resolve(&path.to_string_lossy()).is_err());
        engine
            .roots
            .set_host_download_directory(Some(scratch.0.join("host-cache")));
        assert_eq!(engine.roots.resolve(&path.to_string_lossy()), Ok(path));
    }

    #[test]
    fn a_job_result_is_recorded_only_inside_a_trusted_folder() {
        let scratch = Scratch::new();
        let mut engine = engine_with_download(&scratch);
        let saved = scratch.file("downloads/site/video.mp4");
        let stray = scratch.file("elsewhere/video.mp4");
        let ctx = context(Some(PluginRuntimeKind::Rust), &[]);
        let state = |path: &Path| ActionJobState {
            status: ActionJobStatus::Completed,
            label: None,
            detail: None,
            result_path: Some(path.to_string_lossy().into_owned()),
            progress: None,
        };
        let EffectOutcome::Run(SideEffect::JobState { state: kept, .. }) = engine.handle(
            &ctx,
            TypedEffect::SetActionState {
                job_id: "1".to_owned(),
                state: state(&saved),
            },
        ) else {
            panic!("state runs");
        };
        assert_eq!(kept.result_path, Some(saved.to_string_lossy().into_owned()));
        let EffectOutcome::Run(SideEffect::JobState { state: dropped, .. }) = engine.handle(
            &ctx,
            TypedEffect::SetActionState {
                job_id: "2".to_owned(),
                state: state(&stray),
            },
        ) else {
            panic!("state runs");
        };
        assert_eq!(dropped.result_path, None);
        assert!(dropped.detail.is_some());
    }

    #[test]
    fn a_running_job_cannot_smuggle_in_a_result_path() {
        let scratch = Scratch::new();
        let mut engine = engine_with_download(&scratch);
        let saved = scratch.file("downloads/a.mp4");
        let EffectOutcome::Run(SideEffect::JobState { state, .. }) = engine.handle(
            &context(Some(PluginRuntimeKind::Rust), &[]),
            TypedEffect::SetActionState {
                job_id: "1".to_owned(),
                state: ActionJobState {
                    status: ActionJobStatus::Running,
                    label: Some("Saving...".to_owned()),
                    detail: None,
                    result_path: Some(saved.to_string_lossy().into_owned()),
                    progress: Some(0.5),
                },
            },
        ) else {
            panic!("state runs");
        };
        assert_eq!(state.result_path, None);
    }

    #[test]
    fn adding_a_new_folder_or_address_asks_and_known_ones_do_not() {
        let mut engine = EffectEngine::default();
        // Canonical and absolute on every platform, as the host's own paths are.
        let scratch = Scratch::new();
        let folder = |name: &str| scratch.0.join(name).to_string_lossy().into_owned();
        let current = vec![local(&folder("one")), page("https://example.com/a")];
        let ctx_sources = current.clone();
        let ctx = context(Some(PluginRuntimeKind::Rust), &ctx_sources);

        let known = TypedEffect::OpenSources {
            entries: vec![page("https://example.com/a")],
            mode: OpenSourcesMode::Replace,
            push_history: true,
        };
        assert!(matches!(
            engine.handle(&ctx, known),
            EffectOutcome::Run(SideEffect::ApplySources(_))
        ));

        let new_folder = TypedEffect::OpenSources {
            entries: vec![local(&folder("two"))],
            mode: OpenSourcesMode::Add,
            push_history: false,
        };
        let EffectOutcome::Confirm(id) = engine.handle(&ctx, new_folder.clone()) else {
            panic!("a new folder asks");
        };
        let prompt = engine.next_confirmation().expect("prompt").prompt_lines();
        // The prompt wraps long paths, such as the Windows runner's temp folder.
        assert!(prompt.concat().contains(&folder("two")));
        assert!(matches!(
            engine.answer(id, true),
            Some(SideEffect::ApplySources(_))
        ));
        // Confirmed once: not asked about the same folder again.
        assert!(matches!(
            engine.handle(&ctx, new_folder),
            EffectOutcome::Run(SideEffect::ApplySources(_))
        ));

        let new_page = TypedEffect::OpenSources {
            entries: vec![page("https://other.example/x")],
            mode: OpenSourcesMode::Replace,
            push_history: true,
        };
        assert!(matches!(
            engine.handle(&ctx, new_page),
            EffectOutcome::Confirm(_)
        ));
    }

    fn with_key(key: &str, value: &str) -> SourceEntry {
        SourceEntry {
            plugin_id: "example.plugin".to_owned(),
            entry_id: String::new(),
            config: ControlValues::from([(key.to_owned(), ControlValue::Text(value.to_owned()))]),
        }
    }

    fn replace_with(entry: SourceEntry) -> TypedEffect {
        TypedEffect::OpenSources {
            entries: vec![entry],
            mode: OpenSourcesMode::Replace,
            push_history: true,
        }
    }

    fn scratch_folder(scratch: &Scratch, name: &str) -> PathBuf {
        let path = scratch.0.join(name);
        std::fs::create_dir_all(&path).expect("scratch folder");
        path
    }

    fn joined(paths: &[&Path]) -> String {
        std::env::join_paths(paths)
            .expect("joinable paths")
            .to_string_lossy()
            .into_owned()
    }

    fn asks(engine: &mut EffectEngine, current: &[SourceEntry], effect: TypedEffect) -> bool {
        match engine.handle(&context(Some(PluginRuntimeKind::Rust), current), effect) {
            EffectOutcome::Confirm(_) => true,
            EffectOutcome::Run(SideEffect::ApplySources(_)) => false,
            other => panic!("unexpected outcome {other:?}"),
        }
    }

    #[test]
    fn every_root_key_a_plugin_can_read_is_confirmed_when_new() {
        let scratch = Scratch::new();
        let approved = scratch_folder(&scratch, "approved");
        let fresh = scratch_folder(&scratch, "fresh");
        let current = vec![local(approved.to_str().unwrap())];
        for key in ["path", "root", "local_root"] {
            let mut engine = EffectEngine::default();
            assert!(
                asks(
                    &mut engine,
                    &current,
                    replace_with(with_key(key, fresh.to_str().unwrap()))
                ),
                "{key}"
            );
            let prompt = engine.next_confirmation().unwrap().prompt_lines();
            assert!(prompt.iter().any(|line| line.contains("fresh")), "{key}");
            let mut engine = EffectEngine::default();
            assert!(
                !asks(
                    &mut engine,
                    &current,
                    replace_with(with_key(key, approved.to_str().unwrap()))
                ),
                "{key} already approved"
            );
        }
    }

    #[test]
    fn os_path_lists_are_confirmed_for_each_new_folder() {
        let scratch = Scratch::new();
        let approved = scratch_folder(&scratch, "approved");
        let fresh = scratch_folder(&scratch, "fresh");
        let current = vec![local(approved.to_str().unwrap())];
        for key in ["roots", "local_roots"] {
            let mut engine = EffectEngine::default();
            let mixed = joined(&[&approved, &fresh]);
            assert!(
                asks(&mut engine, &current, replace_with(with_key(key, &mixed))),
                "{key}"
            );
            let prompt = engine
                .next_confirmation()
                .unwrap()
                .prompt_lines()
                .join("\n");
            assert!(prompt.contains("fresh"), "{key}");
            assert!(!prompt.contains("approved"), "{key}");
            let mut engine = EffectEngine::default();
            let known = joined(&[&approved]);
            assert!(
                !asks(&mut engine, &current, replace_with(with_key(key, &known))),
                "{key}"
            );
        }
    }

    #[test]
    fn dot_segments_and_missing_folders_cannot_hide_a_new_location() {
        let scratch = Scratch::new();
        let approved = scratch_folder(&scratch, "approved");
        let current = vec![local(approved.to_str().unwrap())];
        let mut engine = EffectEngine::default();
        let sibling = format!("{}/../elsewhere", approved.display());
        assert!(asks(
            &mut engine,
            &current,
            replace_with(with_key("local_root", &sibling))
        ));
        let mut engine = EffectEngine::default();
        let not_yet = format!("{}/not/yet/created/../there", approved.display());
        assert!(asks(
            &mut engine,
            &current,
            replace_with(with_key("root", &not_yet))
        ));
        let Some(ConfirmationKind::OpenSources { additions, .. }) =
            engine.next_confirmation().map(|pending| &pending.kind)
        else {
            panic!("asks about sources");
        };
        let resolved = approved.join("not/yet/there");
        assert_eq!(additions, &[format!("folder {}", resolved.display())]);
        let same = format!("{}/./sub/../", approved.display());
        let mut engine = EffectEngine::default();
        assert!(!asks(
            &mut engine,
            &current,
            replace_with(with_key("path", &same))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn a_link_to_a_new_folder_is_confirmed_and_a_link_to_a_known_one_is_not() {
        let scratch = Scratch::new();
        let approved = scratch_folder(&scratch, "approved");
        let fresh = scratch_folder(&scratch, "fresh");
        let to_fresh = scratch.0.join("to_fresh");
        let to_approved = scratch.0.join("to_approved");
        std::os::unix::fs::symlink(&fresh, &to_fresh).expect("link");
        std::os::unix::fs::symlink(&approved, &to_approved).expect("link");
        let current = vec![local(approved.to_str().unwrap())];
        for key in ["path", "local_root", "roots"] {
            let mut engine = EffectEngine::default();
            assert!(
                asks(
                    &mut engine,
                    &current,
                    replace_with(with_key(key, to_fresh.to_str().unwrap()))
                ),
                "{key}"
            );
            let prompt = engine
                .next_confirmation()
                .unwrap()
                .prompt_lines()
                .join("\n");
            assert!(
                prompt.contains("fresh") && !prompt.contains("to_fresh"),
                "{prompt}"
            );
            let mut engine = EffectEngine::default();
            assert!(
                !asks(
                    &mut engine,
                    &current,
                    replace_with(with_key(key, to_approved.to_str().unwrap()))
                ),
                "{key}"
            );
        }
    }

    #[test]
    fn a_new_address_in_a_list_key_is_confirmed() {
        let current = vec![page("https://example.com/a")];
        let mut engine = EffectEngine::default();
        assert!(!asks(
            &mut engine,
            &current,
            replace_with(with_key("urls", "https://example.com/a"))
        ));
        let mixed = "https://example.com/a, https://other.example/b".to_owned();
        assert!(asks(
            &mut engine,
            &current,
            replace_with(with_key("urls", &mixed))
        ));
        let prompt = engine
            .next_confirmation()
            .unwrap()
            .prompt_lines()
            .join("\n");
        assert!(prompt.contains("other.example") && !prompt.contains("example.com/a"));
    }

    #[test]
    fn sources_without_locations_need_no_confirmation() {
        let mut engine = EffectEngine::default();
        let neutral = SourceEntry {
            plugin_id: "example.plugin".to_owned(),
            entry_id: String::new(),
            config: ControlValues::from([("depth".to_owned(), ControlValue::Number(2.0))]),
        };
        let outcome = engine.handle(
            &context(Some(PluginRuntimeKind::Rust), &[]),
            TypedEffect::OpenSources {
                entries: vec![neutral],
                mode: OpenSourcesMode::Replace,
                push_history: false,
            },
        );
        assert!(matches!(
            outcome,
            EffectOutcome::Run(SideEffect::ApplySources(_))
        ));
    }

    #[test]
    fn declining_a_source_change_changes_nothing() {
        let mut engine = EffectEngine::default();
        let EffectOutcome::Confirm(id) = engine.handle(
            &context(Some(PluginRuntimeKind::Luau), &[]),
            TypedEffect::OpenSources {
                entries: vec![local("/data/secret")],
                mode: OpenSourcesMode::Replace,
                push_history: true,
            },
        ) else {
            panic!("asks");
        };
        assert_eq!(engine.answer(id, false), None);
        assert!(!engine.has_pending());
        assert_eq!(engine.navigator.depth(), 0);
    }

    #[test]
    fn the_back_stack_returns_to_earlier_sources() {
        let mut navigator = SourceNavigator::default();
        let first = vec![page("https://example.com/1")];
        let second = vec![page("https://example.com/2")];
        let third = vec![page("https://example.com/3")];

        let after_first = navigator.apply(
            &first,
            &SourceChange {
                entries: second.clone(),
                mode: OpenSourcesMode::Replace,
                push_history: true,
            },
        );
        assert_eq!(after_first, second);
        let after_second = navigator.apply(
            &second,
            &SourceChange {
                entries: third.clone(),
                mode: OpenSourcesMode::Add,
                push_history: true,
            },
        );
        assert_eq!(after_second.len(), 2);
        assert_eq!(navigator.depth(), 2);
        assert_eq!(navigator.back(), Some(second));
        assert_eq!(navigator.back(), Some(first));
        assert_eq!(navigator.back(), None);
    }

    #[test]
    fn a_change_without_history_or_without_effect_pushes_nothing() {
        let mut navigator = SourceNavigator::default();
        let current = vec![page("https://example.com/1")];
        navigator.apply(
            &current,
            &SourceChange {
                entries: vec![page("https://example.com/2")],
                mode: OpenSourcesMode::Replace,
                push_history: false,
            },
        );
        assert_eq!(navigator.depth(), 0);
        let same = navigator.apply(
            &current,
            &SourceChange {
                entries: current.clone(),
                mode: OpenSourcesMode::Replace,
                push_history: true,
            },
        );
        assert_eq!(same, current);
        assert_eq!(
            navigator.depth(),
            0,
            "a change that changes nothing is not history"
        );
    }

    #[test]
    fn adding_sources_skips_duplicates_and_replacing_dedupes() {
        let mut navigator = SourceNavigator::default();
        let current = vec![page("https://example.com/1")];
        let added = navigator.apply(
            &current,
            &SourceChange {
                entries: vec![page("https://example.com/1"), page("https://example.com/2")],
                mode: OpenSourcesMode::Add,
                push_history: false,
            },
        );
        assert_eq!(added.len(), 2);
        let replaced = navigator.apply(
            &current,
            &SourceChange {
                entries: vec![page("https://example.com/9"), page("https://example.com/9")],
                mode: OpenSourcesMode::Replace,
                push_history: false,
            },
        );
        assert_eq!(replaced.len(), 1);
    }

    #[test]
    fn going_back_returns_without_asking_and_a_confirmed_address_is_not_asked_again() {
        let mut engine = EffectEngine::default();
        let first = vec![local("/data/one")];
        let ctx = context(Some(PluginRuntimeKind::Rust), &first);
        let open_page = || TypedEffect::OpenSources {
            entries: vec![page("https://example.com")],
            mode: OpenSourcesMode::Replace,
            push_history: true,
        };
        let EffectOutcome::Confirm(id) = engine.handle(&ctx, open_page()) else {
            panic!("a new address asks");
        };
        let Some(SideEffect::ApplySources(change)) = engine.answer(id, true) else {
            panic!("confirmed");
        };
        let now = engine.navigator.apply(&first, &change);
        assert_eq!(now, vec![page("https://example.com")]);

        // Going back is the user's own step and asks nothing.
        assert_eq!(engine.navigator.back(), Some(first.clone()));

        // The same address from the same plugin was confirmed; the user's
        // sources are the first folder again.
        let outcome = engine.handle(&context(Some(PluginRuntimeKind::Rust), &first), open_page());
        assert!(matches!(outcome, EffectOutcome::Run(_)));
    }

    #[test]
    fn plain_effects_run_and_unknown_effects_are_refused() {
        let mut engine = EffectEngine::default();
        let ctx = context(Some(PluginRuntimeKind::Rust), &[]);
        assert_eq!(
            engine.handle(
                &ctx,
                TypedEffect::CopyText {
                    text: "abc".to_owned()
                }
            ),
            EffectOutcome::Run(SideEffect::CopyText("abc".to_owned()))
        );
        assert_eq!(
            engine.handle(
                &ctx,
                TypedEffect::Toast {
                    message: "Saved".to_owned(),
                    is_error: false
                }
            ),
            EffectOutcome::Run(SideEffect::Toast {
                message: "Saved".to_owned(),
                is_error: false
            })
        );
        assert!(matches!(
            engine.handle(&ctx, TypedEffect::Unknown),
            EffectOutcome::Refused(_)
        ));
    }

    // Elsewhere the filesystem itself drops a trailing space.
    #[cfg(unix)]
    #[test]
    fn a_folder_differing_only_by_a_trailing_space_is_still_asked_about() {
        let scratch = Scratch::new();
        let images = scratch.0.join("images").to_string_lossy().into_owned();
        let spaced = format!("{images} ");
        std::fs::create_dir_all(&images).expect("approved folder");
        // Whether or not the other folder is there yet.
        for exists in [false, true] {
            if exists {
                std::fs::create_dir_all(&spaced).expect("spaced folder");
            }
            let mut engine = EffectEngine::default();
            let current = vec![local(&images)];
            let outcome = engine.handle(
                &context(Some(PluginRuntimeKind::Rust), &current),
                TypedEffect::OpenSources {
                    entries: vec![local(&spaced)],
                    mode: OpenSourcesMode::Replace,
                    push_history: true,
                },
            );
            assert!(matches!(outcome, EffectOutcome::Confirm(_)), "{outcome:?}");
        }
    }

    #[test]
    fn wasm_runtime_and_viewer_module_effects_always_confirm_open_url() {
        let mut engine = EffectEngine::default();
        let wasm_ctx = context(Some(PluginRuntimeKind::Wasm), &[]);
        let open = || TypedEffect::OpenUrl {
            url: "https://example.org/docs".to_owned(),
        };

        let EffectOutcome::Confirm(first) = engine.handle(&wasm_ctx, open()) else {
            panic!("wasm open_url must confirm");
        };
        assert_eq!(
            engine.answer(first, true),
            Some(SideEffect::OpenUrl("https://example.org/docs".to_owned()))
        );
        // Wasm stays sandboxed even after an earlier confirmation.
        assert!(matches!(
            engine.handle(&wasm_ctx, open()),
            EffectOutcome::Confirm(_)
        ));

        // Even if the backing plugin is Rust, triggering via a viewer module records provenance
        // and still requires explicit confirmation every time.
        let rust_ctx = context(Some(PluginRuntimeKind::Rust), &[]);
        let EffectOutcome::Confirm(mod_confirm) =
            engine.handle_from_viewer_module("inspector::lens", &rust_ctx, open())
        else {
            panic!("viewer-module open_url must confirm");
        };
        let pending = engine
            .pending
            .iter()
            .find(|p| p.id == mod_confirm)
            .expect("pending confirmation recorded");
        assert_eq!(pending.viewer_module_id.as_deref(), Some("inspector::lens"));
        assert!(pending
            .prompt_lines()
            .iter()
            .any(|l| l.contains("inspector::lens")));
        assert_eq!(
            engine.answer(mod_confirm, true),
            Some(SideEffect::OpenUrl("https://example.org/docs".to_owned()))
        );
        assert!(matches!(
            engine.handle_from_viewer_module("inspector::lens", &rust_ctx, open()),
            EffectOutcome::Confirm(_)
        ));
    }

    #[test]
    fn source_approval_modal_never_auto_approves_and_records_allow_and_deny() {
        let mut engine = EffectEngine::default();
        let id = engine
            .queue_source_approval(
                "sess-1".to_owned(),
                "req-allow".to_owned(),
                "builtin:generator".to_owned(),
                "Image Generator".to_owned(),
                absolute_test_path("/var/data/outputs"),
                true,
                false,
            )
            .expect("valid path must queue");
        // Duplicate request_id deduplicates without queuing a second modal.
        let dup = engine
            .queue_source_approval(
                "sess-1".to_owned(),
                "req-allow".to_owned(),
                "builtin:generator".to_owned(),
                "Image Generator".to_owned(),
                absolute_test_path("/var/data/outputs"),
                true,
                false,
            )
            .expect("duplicate returns existing id");
        assert_eq!(id, dup);

        let pending = engine.next_source_approval().expect("modal queued");
        assert_eq!(pending.title(), "Add local folder?");
        assert!(pending
            .prompt_lines()
            .iter()
            .any(|l| l.contains(&absolute_test_path("/var/data/outputs"))));
        assert!(engine.drain_source_approvals().is_empty());

        // Answering allow queues AllowOnce (never local SideEffect).
        assert_eq!(engine.answer(id, true), None);
        let submits = engine.drain_source_approvals();
        assert_eq!(
            submits,
            vec![SourceApprovalSubmit {
                session_id: "sess-1".to_owned(),
                request_id: "req-allow".to_owned(),
                decision: SourceApprovalDecision::AllowOnce,
            }]
        );

        // Answering deny records explicit Deny so the host does not hang.
        let deny_id = engine
            .queue_source_approval(
                "sess-1".to_owned(),
                "req-deny".to_owned(),
                "builtin:generator".to_owned(),
                "Image Generator".to_owned(),
                absolute_test_path("/etc/secret"),
                false,
                false,
            )
            .expect("valid absolute path queues for explicit decision");
        assert_eq!(engine.answer(deny_id, false), None);
        assert_eq!(
            engine.drain_source_approvals(),
            vec![SourceApprovalSubmit {
                session_id: "sess-1".to_owned(),
                request_id: "req-deny".to_owned(),
                decision: SourceApprovalDecision::Deny,
            }]
        );

        // Explicit AllowAlways helper works too.
        let always_id = engine
            .queue_source_approval(
                "sess-1".to_owned(),
                "req-always".to_owned(),
                "builtin:generator".to_owned(),
                "Image Generator".to_owned(),
                absolute_test_path("/var/data/outputs"),
                true,
                true,
            )
            .expect("valid path queues");
        assert!(engine.answer_source_approval(always_id, SourceApprovalDecision::AllowAlways));
        assert_eq!(
            engine.drain_source_approvals(),
            vec![SourceApprovalSubmit {
                session_id: "sess-1".to_owned(),
                request_id: "req-always".to_owned(),
                decision: SourceApprovalDecision::AllowAlways,
            }]
        );
    }

    #[test]
    fn source_approval_rejects_malformed_paths_and_fails_closed_with_deny() {
        let mut engine = EffectEngine::default();
        let bad_paths = [
            ("req-empty", ""),
            ("req-ws", "   "),
            ("req-rel", "relative/outputs"),
            ("req-parent", "/var/data/../etc/shadow"),
            ("req-cur", "/var/data/./outputs"),
            ("req-win-parent", "/var/data\\..\\etc"),
            ("req-nul", "/var/data\0/outputs"),
            ("req-ctrl", "/var/data\n/outputs"),
            ("req-bidi-rlo", "/var/data/\u{202E}txt.exe"),
            ("req-bidi-lri", "/var/data/\u{2066}hidden"),
            ("req-bidi-alm", "/var/data/\u{061C}dir"),
        ];

        for (req_id, path) in bad_paths {
            // Rooted fixtures get a drive on Windows, so each one is refused
            // for its own flaw and not only for being relative.
            let path = if path.starts_with('/') {
                absolute_test_path(path)
            } else {
                path.to_owned()
            };
            let queued = engine.queue_source_approval(
                "sess-1".to_owned(),
                req_id.to_owned(),
                "builtin:gen".to_owned(),
                "Generator".to_owned(),
                path.clone(),
                true,
                false,
            );
            assert_eq!(
                queued, None,
                "malformed path {path:?} must never queue a user modal"
            );
        }
        assert!(engine.next_source_approval().is_none());

        let submits = engine.drain_source_approvals();
        assert_eq!(submits.len(), bad_paths.len());
        for (submit, (req_id, _)) in submits.iter().zip(bad_paths.iter()) {
            assert_eq!(submit.session_id, "sess-1");
            assert_eq!(submit.request_id, *req_id);
            assert_eq!(submit.decision, SourceApprovalDecision::Deny);
        }

        // Empty session_id or request_id are dropped silently without submitting.
        assert_eq!(
            engine.queue_source_approval(
                "".to_owned(),
                "req-x".to_owned(),
                "builtin:gen".to_owned(),
                "Generator".to_owned(),
                absolute_test_path("/var/data"),
                false,
                false,
            ),
            None
        );
        assert_eq!(
            engine.queue_source_approval(
                "sess-1".to_owned(),
                "   ".to_owned(),
                "builtin:gen".to_owned(),
                "Generator".to_owned(),
                absolute_test_path("/var/data"),
                false,
                false,
            ),
            None
        );
        assert!(engine.drain_source_approvals().is_empty());
    }

    #[test]
    fn source_approval_sanitizes_plugin_labels_and_clears_stale_resolved_sessions() {
        let mut engine = EffectEngine::default();
        let id = engine
            .queue_source_approval(
                "sess-old".to_owned(),
                "req-label".to_owned(),
                "builtin:\u{202E}evil\nid".to_owned(),
                "Bad\n\u{202E}Label\x1b[31m".to_owned(),
                absolute_test_path("/var/data/album"),
                false,
                false,
            )
            .expect("valid path queues");
        let lines = engine
            .next_source_approval()
            .expect("pending approval")
            .prompt_lines();
        assert!(lines
            .iter()
            .all(|l| !l.contains('\u{202E}') && !l.contains('\n') && !l.contains('\x1b')));
        assert!(lines[0].contains("Bad"));

        // Queue a resolved Deny for sess-old AND a pending+resolved pair for sess-new.
        assert_eq!(
            engine.queue_source_approval(
                "sess-old".to_owned(),
                "req-old-bad".to_owned(),
                "builtin:gen".to_owned(),
                "Gen".to_owned(),
                "../escape".to_owned(),
                false,
                false,
            ),
            None
        );
        let new_id = engine
            .queue_source_approval(
                "sess-new".to_owned(),
                "req-new".to_owned(),
                "builtin:gen".to_owned(),
                "Gen".to_owned(),
                absolute_test_path("/var/data/new"),
                true,
                false,
            )
            .expect("new session approval");
        assert_eq!(
            engine.queue_source_approval(
                "sess-new".to_owned(),
                "req-new-bad".to_owned(),
                "builtin:gen".to_owned(),
                "Gen".to_owned(),
                "relative/path".to_owned(),
                false,
                false,
            ),
            None
        );

        engine.clear_source_approvals_for_session(Some("sess-new"));
        assert!(!engine.has_pending_source_approval(id));
        assert!(engine.has_pending_source_approval(new_id));
        let resolved = engine.drain_source_approvals();
        assert_eq!(
            resolved,
            vec![SourceApprovalSubmit {
                session_id: "sess-new".to_owned(),
                request_id: "req-new-bad".to_owned(),
                decision: SourceApprovalDecision::Deny,
            }]
        );
    }

    #[test]
    fn patch_layout_controls_runs_when_non_empty_and_refuses_blank_patches() {
        let mut engine = EffectEngine::default();
        let ctx = EffectContext {
            plugin_id: "builtin:embeddings",
            runtime: Some(PluginRuntimeKind::Rust),
            current_sources: &[],
        };
        let mut values = ControlValues::new();
        values.insert(
            "embeddings::text_axis_x_exclude".into(),
            spatial_api::ControlValue::Text("item.png".into()),
        );
        assert_eq!(
            engine.handle(
                &ctx,
                TypedEffect::PatchLayoutControls {
                    layout_id: "embeddings::embeddings".into(),
                    values: values.clone(),
                },
            ),
            EffectOutcome::Run(SideEffect::PatchLayoutControls {
                layout_id: "embeddings::embeddings".into(),
                values,
            })
        );
        assert!(matches!(
            engine.handle(
                &ctx,
                TypedEffect::PatchLayoutControls {
                    layout_id: String::new(),
                    values: ControlValues::new(),
                },
            ),
            EffectOutcome::Refused(_)
        ));
    }
}
