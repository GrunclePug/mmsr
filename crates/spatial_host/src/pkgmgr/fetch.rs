//! Plugin sources: specifier parsing, remote tag listing, pinned sparse
//! checkouts and checked release-asset downloads.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use semver::{Version, VersionReq};
use sha2::{Digest, Sha256};
use spatial_plugin_protocol::{CanonicalPluginId, PluginManifest};
use walkdir::WalkDir;

use super::lockfile::{id_hash, MANIFEST};

const GIT_TIMEOUT: Duration = Duration::from_secs(120);
const ASSET_TIMEOUT: Duration = Duration::from_secs(600);
const MAX_ASSET_BYTES: u64 = 1024 * 1024 * 1024;
const MAX_VIEWER_MODULE_BYTES: u64 = crate::viewer_modules::MAX_VIEWER_MODULE_BYTES as u64;

/// A parsed install request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spec {
    pub id: CanonicalPluginId,
    pub req: VersionReq,
}

/// Parses `owner/repo[@ref]`, `owner/repo//subdir[@ref]` or, to update a
/// bundled plugin, `builtin:<name>[@ref]`. A ref is a release version
/// (`1.2.0`, `v1.2.0`) or a SemVer range (`^1`).
pub fn parse_spec(raw: &str) -> Result<Spec> {
    let raw = raw.trim();
    if raw.is_empty() {
        bail!("Enter a plugin as owner/repo or owner/repo//subdir");
    }
    if raw.starts_with("builtin:") {
        let (name, reference) = split_reference(raw)?;
        let id = CanonicalPluginId::parse(name).map_err(|error| anyhow!("{error}"))?;
        return Ok(Spec {
            req: version_req(&id, reference)?,
            id,
        });
    }
    if raw.starts_with("path:") {
        bail!(
            "Local path plugins are registered with --path-plugin at launch; \
             the package manager only installs GitHub plugins"
        );
    }
    let (location, reference) = split_reference(raw)?;
    let qualified = if location.starts_with("github.com/")
        || location.starts_with("https://github.com/")
        || location.starts_with("github:")
    {
        location.to_owned()
    } else {
        format!("github:{location}")
    };
    if location.ends_with("//") {
        bail!("The subdirectory after `//` must not be empty");
    }
    let id = CanonicalPluginId::parse(&qualified).map_err(|error| anyhow!("{error}"))?;
    if !matches!(id, CanonicalPluginId::GitHub { .. }) {
        bail!("Only GitHub plugins can be installed");
    }
    Ok(Spec {
        req: version_req(&id, reference)?,
        id,
    })
}

fn split_reference(raw: &str) -> Result<(&str, Option<&str>)> {
    match raw.rsplit_once('@') {
        Some((location, reference)) if !reference.is_empty() && !location.is_empty() => {
            Ok((location, Some(reference)))
        }
        Some(_) => bail!("Missing version after `@`"),
        None => Ok((raw, None)),
    }
}

fn version_req(id: &CanonicalPluginId, reference: Option<&str>) -> Result<VersionReq> {
    let Some(reference) = reference else {
        return Ok(VersionReq::STAR);
    };
    let trimmed = id
        .subdir()
        .and_then(|subdir| reference.strip_prefix(&format!("{subdir}/")))
        .unwrap_or(reference);
    let bare = trimmed.strip_prefix('v').unwrap_or(trimmed);
    match Version::parse(bare) {
        Ok(version) => Ok(VersionReq::parse(&format!("={version}"))?),
        Err(_) => VersionReq::parse(trimmed).map_err(|_| {
            anyhow!(
                "Unknown version `{reference}`; use a release such as 1.2.0 or a range such as ^1"
            )
        }),
    }
}

/// The repository a bundled plugin updates from. `bundled` is the manifest
/// the host ships for `id`, or `None` when the host does not bundle it.
pub fn builtin_update_source(
    id: &CanonicalPluginId,
    bundled: Option<&PluginManifest>,
) -> Result<CanonicalPluginId> {
    let Some(manifest) = bundled else {
        bail!("Built-in plugin {id} is not bundled with this host");
    };
    manifest.update_source_id().ok_or_else(|| {
        anyhow!(
            "Built-in plugin {id} declares no update_source, so it ships with the host and \
             cannot be installed or replaced from GitHub"
        )
    })
}

/// One release tag of a plugin repository, resolved to its commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteTag {
    pub tag: String,
    pub sha: String,
}

/// Read access to a plugin repository, enough to resolve versions.
pub trait PluginSource: Send + Sync {
    /// Every tag of the repository with the commit it points at.
    fn tags(&self, id: &CanonicalPluginId) -> Result<Vec<RemoteTag>>;
    /// The raw `spatial-plugin.toml` of `id` at commit `sha`.
    fn manifest(&self, id: &CanonicalPluginId, sha: &str) -> Result<String>;
}

/// A plugin source that can also materialize files.
pub trait RepoFetcher: PluginSource {
    /// Checks out commit `sha` (only `id`'s subdirectory for a monorepo
    /// plugin) into `dest` without git metadata.
    fn checkout(&self, id: &CanonicalPluginId, sha: &str, dest: &Path) -> Result<()>;
    /// Downloads a release asset to `dest` and checks its pinned SHA-256.
    fn download_asset(&self, url: &str, dest: &Path, sha256: &str) -> Result<()>;
    /// Downloads under the canonical plugin root after verifying every component.
    fn download_asset_in(&self, url: &str, root: &Path, entry: &Path, sha256: &str) -> Result<()> {
        let dest = asset_path(root, entry, true)?;
        self.download_asset(url, &dest, sha256)?;
        asset_path(root, entry, false)?;
        Ok(())
    }
    /// Downloads a viewer-side `.wasm` module into `root/entry` atomically,
    /// non-executably (`0o644`), capped at 16 MiB, allowing at most one
    /// unauthenticated hop to GitHub's signed release CDN for repo-scoped
    /// GitHub release URLs tied strictly to `source_id` (all other redirects
    /// disabled).
    fn download_viewer_module_in(
        &self,
        source_id: &CanonicalPluginId,
        url: &str,
        root: &Path,
        entry: &Path,
        sha256: &str,
    ) -> Result<()>;
    /// Whether a manifest's asset URL may be used by this fetcher.
    fn accepts_asset_url(&self, url: &str) -> bool {
        url.starts_with("https://")
    }
}

#[derive(Debug, Clone)]
enum Remote {
    GitHub,
    Local(PathBuf),
}

/// Fetches through the system `git`. Production use is restricted to
/// `https://github.com`.
#[derive(Debug, Clone)]
pub struct GitFetcher {
    remote: Remote,
    cache: PathBuf,
}

impl GitFetcher {
    /// The only constructor production code uses.
    pub fn github(state: &Path) -> Self {
        Self {
            remote: Remote::GitHub,
            cache: state.join("cache").join("git"),
        }
    }

    /// Serves `owner/repo` from `<root>/<owner>/<repo>.git` over `file://`
    /// and accepts plain-HTTP assets, so tests run without a network.
    #[doc(hidden)]
    pub fn with_local_remotes(root: impl Into<PathBuf>, state: &Path) -> Self {
        Self {
            remote: Remote::Local(root.into()),
            cache: state.join("cache").join("git"),
        }
    }

    fn repo(id: &CanonicalPluginId) -> Result<(&str, &str)> {
        match id {
            CanonicalPluginId::GitHub { owner, repo, .. } => Ok((owner, repo)),
            _ => bail!("{id} is not a GitHub plugin"),
        }
    }

    fn url(&self, id: &CanonicalPluginId) -> Result<String> {
        let (owner, repo) = Self::repo(id)?;
        Ok(match &self.remote {
            Remote::GitHub => format!("https://github.com/{owner}/{repo}.git"),
            Remote::Local(root) => {
                format!("file://{}/{owner}/{repo}.git", root.display())
            }
        })
    }

    fn git(&self, cwd: Option<&Path>, args: &[&str]) -> Result<String> {
        let mut command = Command::new("git");
        for variable in [
            "GIT_DIR",
            "GIT_WORK_TREE",
            "GIT_INDEX_FILE",
            "GIT_OBJECT_DIRECTORY",
        ] {
            command.env_remove(variable);
        }
        command
            .env("GIT_TERMINAL_PROMPT", "0")
            .env(
                "GIT_ALLOW_PROTOCOL",
                match self.remote {
                    Remote::GitHub => "https",
                    Remote::Local(_) => "https:file",
                },
            )
            .args(["-c", "core.hooksPath=", "-c", "advice.detachedHead=false"])
            .args(args);
        if let Some(cwd) = cwd {
            command.current_dir(cwd);
        }
        let output = output_with_timeout(command, GIT_TIMEOUT)
            .with_context(|| format!("Run git {}", args.first().copied().unwrap_or_default()))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!("{}", explain_git_failure(args, &stderr));
        }
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    }

    fn promisor_repo(&self, repo: &Path, url: &str, bare: bool) -> Result<()> {
        fs::create_dir_all(repo)?;
        if bare {
            self.git(Some(repo), &["init", "--bare", "--quiet"])?;
        } else {
            self.git(Some(repo), &["init", "--quiet"])?;
        }
        self.git(Some(repo), &["remote", "add", "origin", url])?;
        for (key, value) in [
            ("core.repositoryformatversion", "1"),
            ("extensions.partialClone", "origin"),
            ("remote.origin.promisor", "true"),
            ("remote.origin.partialclonefilter", "blob:none"),
        ] {
            self.git(Some(repo), &["config", key, value])?;
        }
        Ok(())
    }

    fn fetch_commit(&self, repo: &Path, sha: &str) -> Result<()> {
        let filtered = [
            "fetch",
            "--quiet",
            "--depth=1",
            "--filter=blob:none",
            "origin",
            sha,
        ];
        if self.git(Some(repo), &filtered).is_ok() {
            return Ok(());
        }
        self.git(
            Some(repo),
            &["fetch", "--quiet", "--depth=1", "origin", sha],
        )
        .map(drop)
    }
}

fn explain_git_failure(args: &[&str], stderr: &str) -> String {
    let lower = stderr.to_ascii_lowercase();
    if lower.contains("could not read username")
        || lower.contains("terminal prompts disabled")
        || lower.contains("authentication failed")
        || lower.contains("repository not found")
    {
        return "The repository was not found or is private. For a private repository, sign in \
                with `gh auth login` and `gh auth setup-git` so git can authenticate without \
                prompting."
            .to_owned();
    }
    format!(
        "git {} failed: {}",
        args.first().copied().unwrap_or_default(),
        stderr.trim()
    )
}

/// Runs `command` to completion, killing it when `timeout` passes.
pub fn output_with_timeout(mut command: Command, timeout: Duration) -> Result<Output> {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn()?;
    let drain = |pipe: Option<Box<dyn Read + Send>>| {
        thread::spawn(move || {
            let mut bytes = Vec::new();
            if let Some(mut pipe) = pipe {
                let _ = pipe.read_to_end(&mut bytes);
            }
            bytes
        })
    };
    let stdout = drain(child.stdout.take().map(|pipe| Box::new(pipe) as _));
    let stderr = drain(child.stderr.take().map(|pipe| Box::new(pipe) as _));
    let deadline = Instant::now() + timeout;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            bail!("Timed out after {} seconds", timeout.as_secs());
        }
        thread::sleep(Duration::from_millis(20));
    };
    Ok(Output {
        status,
        stdout: stdout.join().unwrap_or_default(),
        stderr: stderr.join().unwrap_or_default(),
    })
}

/// Parses `git ls-remote --tags` output; an annotated tag's peeled commit
/// wins over the tag object itself.
pub fn parse_ls_remote(output: &str) -> Vec<RemoteTag> {
    let mut tags: BTreeMap<String, String> = BTreeMap::new();
    let mut peeled: BTreeMap<String, String> = BTreeMap::new();
    for line in output.lines() {
        let Some((sha, name)) = line.split_once('\t') else {
            continue;
        };
        let Some(tag) = name.strip_prefix("refs/tags/") else {
            continue;
        };
        if sha.len() != 40 || !sha.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            continue;
        }
        match tag.strip_suffix("^{}") {
            Some(tag) => peeled.insert(tag.to_owned(), sha.to_ascii_lowercase()),
            None => tags.insert(tag.to_owned(), sha.to_ascii_lowercase()),
        };
    }
    tags.extend(peeled);
    tags.into_iter()
        .map(|(tag, sha)| RemoteTag { tag, sha })
        .collect()
}

fn is_commit(sha: &str) -> bool {
    sha.len() == 40 && sha.bytes().all(|byte| byte.is_ascii_hexdigit())
}

impl PluginSource for GitFetcher {
    fn tags(&self, id: &CanonicalPluginId) -> Result<Vec<RemoteTag>> {
        let url = self.url(id)?;
        Ok(parse_ls_remote(&self.git(
            None,
            &["ls-remote", "--tags", "--quiet", "--", &url],
        )?))
    }

    fn manifest(&self, id: &CanonicalPluginId, sha: &str) -> Result<String> {
        if !is_commit(sha) {
            bail!("Invalid commit `{sha}`");
        }
        let (owner, repo) = Self::repo(id)?;
        let cache = self
            .cache
            .join(id_hash(&CanonicalPluginId::github(owner, repo, None)?));
        if !cache.join("HEAD").exists() {
            self.promisor_repo(&cache, &self.url(id)?, true)?;
        }
        let object = format!("{sha}^{{commit}}");
        if self
            .git(Some(&cache), &["cat-file", "-e", &object])
            .is_err()
        {
            self.fetch_commit(&cache, sha)?;
        }
        let relative = id.subdir().map_or_else(
            || MANIFEST.to_owned(),
            |subdir| format!("{subdir}/{MANIFEST}"),
        );
        let tree = self.git(
            Some(&cache),
            &["--literal-pathspecs", "ls-tree", sha, "--", &relative],
        )?;
        if !tree.starts_with("100644 blob ") && !tree.starts_with("100755 blob ") {
            bail!("{id} has no regular {MANIFEST} at {}", &sha[..12]);
        }
        let object = format!("{sha}:{relative}");
        self.git(Some(&cache), &["show", &object, "--"])
            .with_context(|| format!("{id} has no {MANIFEST} at {}", &sha[..12]))
    }
}

impl RepoFetcher for GitFetcher {
    fn accepts_asset_url(&self, url: &str) -> bool {
        url.starts_with("https://")
            || (matches!(self.remote, Remote::Local(_)) && url.starts_with("http://"))
    }

    fn checkout(&self, id: &CanonicalPluginId, sha: &str, dest: &Path) -> Result<()> {
        if !is_commit(sha) {
            bail!("Invalid commit `{sha}`");
        }
        self.promisor_repo(dest, &self.url(id)?, false)?;
        if let Some(subdir) = id.subdir() {
            self.git(Some(dest), &["sparse-checkout", "init", "--cone"])?;
            self.git(Some(dest), &["sparse-checkout", "set", "--", subdir])?;
        }
        self.fetch_commit(dest, sha)?;
        self.git(Some(dest), &["checkout", "--quiet", "--detach", sha, "--"])?;
        let head = self.git(Some(dest), &["rev-parse", "HEAD"])?;
        if head.trim() != sha {
            bail!("Checked out {} instead of {sha}", head.trim());
        }
        fs::remove_dir_all(dest.join(".git")).context("Remove git metadata")?;
        verify_tree(dest)
    }

    fn download_asset(&self, url: &str, dest: &Path, sha256: &str) -> Result<()> {
        let parent = dest
            .parent()
            .context("Release asset has no parent directory")?
            .canonicalize()?;
        let entry = Path::new(dest.file_name().context("Release asset has no file name")?);
        self.download_asset_in(url, &parent, entry, sha256)
    }

    fn download_asset_in(&self, url: &str, root: &Path, entry: &Path, sha256: &str) -> Result<()> {
        let allow_http = matches!(self.remote, Remote::Local(_));
        let scheme_ok = url.starts_with("https://") || (allow_http && url.starts_with("http://"));
        if !scheme_ok {
            bail!("Release assets must be downloaded over https: {url}");
        }
        asset_path(root, entry, true)?;
        let anonymous = download(url, None, root, entry);
        let (actual, file) = match anonymous {
            Ok(downloaded) => downloaded,
            Err(Rejected::Status(code @ (401 | 403 | 404))) if is_github_host(url) => {
                let token = github_token().ok_or_else(|| {
                    anyhow!(
                        "The asset answered {code}. For a private release, sign in with \
                         `gh auth login` so the host can read it."
                    )
                })?;
                download(url, Some(&token), root, entry).map_err(|error| anyhow!("{error}"))?
            }
            Err(error) => return Err(anyhow!("{error}")),
        };
        if !actual.eq_ignore_ascii_case(sha256) {
            bail!("Release asset digest mismatch: expected {sha256}, downloaded {actual}");
        }
        set_executable(&file)?;
        Ok(())
    }

    fn download_viewer_module_in(
        &self,
        source_id: &CanonicalPluginId,
        url: &str,
        root: &Path,
        entry: &Path,
        sha256: &str,
    ) -> Result<()> {
        if !crate::viewer_modules::is_sha256_hex(sha256) {
            bail!("Viewer module digest must be 64 lowercase hexadecimal characters");
        }
        let allow_http = matches!(self.remote, Remote::Local(_));
        if !is_allowed_viewer_module_download_url(url, allow_http) {
            bail!("Viewer module URL is not allowed for download: {url}");
        }
        let dest = asset_path(root, entry, true)?;
        let parent = dest
            .parent()
            .context("Viewer module destination has no parent directory")?;
        let is_gh_release = is_github_repo_release_url(url, source_id);
        let attempt = download_viewer_module_atomic(
            url,
            None,
            is_gh_release,
            root,
            entry,
            parent,
            &dest,
            sha256,
        );
        match attempt {
            Ok(()) => Ok(()),
            Err(Rejected::Status(code @ (401 | 403 | 404))) if is_gh_release => {
                let token = github_token().ok_or_else(|| {
                    anyhow!(
                        "The viewer module asset answered {code}. For a private release, sign in \
                         with `gh auth login` so the host can read it."
                    )
                })?;
                download_viewer_module_atomic(
                    url,
                    Some(&token),
                    true,
                    root,
                    entry,
                    parent,
                    &dest,
                    sha256,
                )
                .map_err(|error| anyhow!("{error}"))
            }
            Err(error) => Err(anyhow!("{error}")),
        }
    }
}

fn is_github_host(url: &str) -> bool {
    ["https://github.com/", "https://api.github.com/"]
        .iter()
        .any(|prefix| url.starts_with(prefix))
}

/// Returns `true` ONLY when `url` is a GitHub release asset URL belonging to
/// the exact `owner/repo` of `source_id` (preventing `gh` tokens from ever
/// leaking to arbitrary hosts or unrelated repositories).
pub(crate) fn is_github_repo_release_url(url: &str, source_id: &CanonicalPluginId) -> bool {
    let CanonicalPluginId::GitHub { owner, repo, .. } = source_id else {
        return false;
    };
    if url
        .bytes()
        .any(|byte| byte.is_ascii_control() || byte.is_ascii_whitespace())
        || url.contains('\\')
        || url.contains('#')
    {
        return false;
    }
    let path_without_query = url.split('?').next().unwrap_or(url);
    let check_segments =
        |rest: &str, expected: &[&str], min_trailing: usize, numeric_last: bool| -> bool {
            let segments: Vec<&str> = rest.split('/').collect();
            if segments.len() < expected.len() + min_trailing {
                return false;
            }
            if numeric_last && segments.len() != expected.len() + 1 {
                return false;
            }
            if segments.iter().any(|segment| {
                segment.is_empty() || matches!(*segment, "." | "..") || segment.contains('%')
            }) {
                return false;
            }
            if numeric_last && !segments[expected.len()].bytes().all(|b| b.is_ascii_digit()) {
                return false;
            }
            segments[0].eq_ignore_ascii_case(expected[0])
                && segments[1].eq_ignore_ascii_case(expected[1])
                && segments[2..expected.len()] == expected[2..]
        };
    if let Some(rest) = path_without_query.strip_prefix("https://github.com/") {
        return check_segments(rest, &[owner, repo, "releases", "download"], 2, false);
    }
    if let Some(rest) = path_without_query.strip_prefix("https://api.github.com/repos/") {
        return check_segments(rest, &[owner, repo, "releases", "assets"], 1, true);
    }
    false
}

fn is_allowed_viewer_module_download_url(url: &str, allow_loopback_http: bool) -> bool {
    if url
        .bytes()
        .any(|byte| byte.is_ascii_control() || byte.is_ascii_whitespace())
    {
        return false;
    }
    let (is_https, rest) = if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else if allow_loopback_http {
        let Some(r) = url.strip_prefix("http://") else {
            return false;
        };
        (false, r)
    } else {
        return false;
    };
    let Some((authority, path)) = rest.split_once('/') else {
        return false;
    };
    if authority.is_empty()
        || path.is_empty()
        || authority.contains('@')
        || authority.contains('\\')
        || authority.contains('?')
        || authority.contains('#')
    {
        return false;
    }
    if is_https {
        return true;
    }
    let (host, port) = if let Some(after_bracket) = authority.strip_prefix("[::1]") {
        if after_bracket.is_empty() {
            ("[::1]", None)
        } else if let Some(port_str) = after_bracket.strip_prefix(':') {
            ("[::1]", Some(port_str))
        } else {
            return false;
        }
    } else if let Some((h, p)) = authority.split_once(':') {
        (h, Some(p))
    } else {
        (authority, None)
    };
    if !matches!(host, "127.0.0.1" | "[::1]" | "localhost") {
        return false;
    }
    match port {
        None => true,
        Some(p) => {
            !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) && p.parse::<u16>().is_ok()
        }
    }
}

/// The user's GitHub token from the `gh` CLI. It is read only to download a
/// release asset and is never passed to a build or a plugin.
fn github_token() -> Option<String> {
    let mut command = Command::new("gh");
    command.args(["auth", "token"]);
    let output = output_with_timeout(command, Duration::from_secs(10)).ok()?;
    let token = String::from_utf8(output.stdout).ok()?.trim().to_owned();
    (output.status.success() && !token.is_empty()).then_some(token)
}

#[derive(Debug)]
enum Rejected {
    Status(u16),
    Redirect(u16),
    Other(String),
}

impl std::fmt::Display for Rejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Status(code) => write!(f, "The asset server answered {code}"),
            Self::Redirect(code) => {
                write!(f, "Viewer module download refused redirect (HTTP {code})")
            }
            Self::Other(message) => f.write_str(message),
        }
    }
}

fn is_allowed_github_release_redirect_url(url: &str) -> bool {
    if url
        .bytes()
        .any(|byte| byte.is_ascii_control() || byte.is_ascii_whitespace())
    {
        return false;
    }
    let Some(rest) = url.strip_prefix("https://") else {
        return false;
    };
    let Some((authority, path)) = rest.split_once('/') else {
        return false;
    };
    if path.is_empty()
        || authority.contains('@')
        || authority.contains('\\')
        || authority.contains('?')
        || authority.contains('#')
        || url.contains('\\')
        || url.contains('#')
    {
        return false;
    }
    authority.eq_ignore_ascii_case("objects.githubusercontent.com")
        || authority.eq_ignore_ascii_case("release-assets.githubusercontent.com")
}

#[allow(clippy::too_many_arguments)]
fn download_viewer_module_atomic(
    url: &str,
    token: Option<&str>,
    allow_github_cdn_redirect: bool,
    root: &Path,
    entry: &Path,
    parent: &Path,
    dest: &Path,
    expected_sha256: &str,
) -> Result<(), Rejected> {
    download_viewer_module_atomic_with_redirect_policy(
        url,
        token,
        allow_github_cdn_redirect,
        is_allowed_github_release_redirect_url,
        root,
        entry,
        parent,
        dest,
        expected_sha256,
    )
}

#[allow(clippy::too_many_arguments)]
fn download_viewer_module_atomic_with_redirect_policy(
    url: &str,
    token: Option<&str>,
    allow_github_cdn_redirect: bool,
    is_allowed_redirect: impl Fn(&str) -> bool,
    root: &Path,
    entry: &Path,
    parent: &Path,
    dest: &Path,
    expected_sha256: &str,
) -> Result<(), Rejected> {
    let other =
        |error: &dyn std::fmt::Display| Rejected::Other(format!("Download failed: {error}"));
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .max_redirects(0)
        .timeout_global(Some(ASSET_TIMEOUT))
        .http_status_as_error(false)
        .build()
        .into();
    let mut request = agent.get(url).header("Accept", "application/octet-stream");
    if let Some(token) = token {
        request = request.header("Authorization", format!("Bearer {token}"));
    }
    let response = request.call().map_err(|error| other(&error))?;
    let status = response.status().as_u16();
    let response = if allow_github_cdn_redirect && matches!(status, 302 | 303 | 307) {
        let Some(location) = response
            .headers()
            .get("location")
            .and_then(|value| value.to_str().ok())
        else {
            return Err(Rejected::Redirect(status));
        };
        if !is_allowed_redirect(location) {
            return Err(Rejected::Redirect(status));
        }
        // Single unauthenticated hop to GitHub's signed release CDN with max_redirects(0)
        // so Authorization is NEVER forwarded off github.com / api.github.com.
        let cdn_response = agent
            .get(location)
            .header("Accept", "application/octet-stream")
            .call()
            .map_err(|error| other(&error))?;
        let cdn_status = cdn_response.status().as_u16();
        if (300..400).contains(&cdn_status) {
            return Err(Rejected::Redirect(cdn_status));
        }
        if !(200..300).contains(&cdn_status) {
            return Err(Rejected::Status(cdn_status));
        }
        cdn_response
    } else if (300..400).contains(&status) {
        return Err(Rejected::Redirect(status));
    } else if !(200..300).contains(&status) {
        return Err(Rejected::Status(status));
    } else {
        response
    };
    let mut reader = response
        .into_body()
        .into_reader()
        .take(MAX_VIEWER_MODULE_BYTES + 1);
    let mut temp = tempfile::NamedTempFile::new_in(parent).map_err(|error| other(&error))?;
    let mut hasher = Sha256::new();
    let mut size = 0_u64;
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = reader.read(&mut buffer).map_err(|error| other(&error))?;
        if count == 0 {
            break;
        }
        size += count as u64;
        if size > MAX_VIEWER_MODULE_BYTES {
            return Err(Rejected::Other(format!(
                "Viewer module exceeds maximum size of {MAX_VIEWER_MODULE_BYTES} bytes"
            )));
        }
        hasher.update(&buffer[..count]);
        temp.write_all(&buffer[..count])
            .map_err(|error| other(&error))?;
    }
    if size == 0 {
        return Err(Rejected::Other(
            "Viewer module download was empty".to_owned(),
        ));
    }
    let actual = hex::encode(hasher.finalize());
    if !actual.eq_ignore_ascii_case(expected_sha256) {
        return Err(Rejected::Other(format!(
            "Viewer module digest mismatch: expected {expected_sha256}, downloaded {actual}"
        )));
    }
    set_non_executable(temp.as_file()).map_err(|error| other(&error))?;
    temp.as_file().sync_all().map_err(|error| other(&error))?;
    asset_path(root, entry, false).map_err(|error| other(&error))?;
    temp.persist(dest).map_err(|error| other(&error.error))?;
    Ok(())
}

fn download(
    url: &str,
    token: Option<&str>,
    root: &Path,
    entry: &Path,
) -> Result<(String, fs::File), Rejected> {
    let other =
        |error: &dyn std::fmt::Display| Rejected::Other(format!("Download failed: {error}"));
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(ASSET_TIMEOUT))
        .http_status_as_error(false)
        .build()
        .into();
    let mut request = agent.get(url).header("Accept", "application/octet-stream");
    if let Some(token) = token {
        request = request.header("Authorization", format!("Bearer {token}"));
    }
    let response = request.call().map_err(|error| other(&error))?;
    let status = response.status().as_u16();
    if !(200..300).contains(&status) {
        return Err(Rejected::Status(status));
    }
    let mut reader = response.into_body().into_reader().take(MAX_ASSET_BYTES + 1);
    let mut file = open_asset(root, entry).map_err(|error| other(&error))?;
    let mut hasher = Sha256::new();
    let mut size = 0_u64;
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = reader.read(&mut buffer).map_err(|error| other(&error))?;
        if count == 0 {
            break;
        }
        size += count as u64;
        if size > MAX_ASSET_BYTES {
            return Err(Rejected::Other("The release asset is too large".to_owned()));
        }
        hasher.update(&buffer[..count]);
        file.write_all(&buffer[..count])
            .map_err(|error| other(&error))?;
    }
    file.sync_all().map_err(|error| other(&error))?;
    Ok((hex::encode(hasher.finalize()), file))
}

#[cfg(unix)]
fn set_executable(file: &fs::File) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    file.set_permissions(fs::Permissions::from_mode(0o755))?;
    Ok(())
}

#[cfg(not(unix))]
fn set_executable(_file: &fs::File) -> Result<()> {
    Ok(())
}

#[cfg(unix)]
fn set_non_executable(file: &fs::File) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    file.set_permissions(fs::Permissions::from_mode(0o644))?;
    Ok(())
}

#[cfg(not(unix))]
fn set_non_executable(_file: &fs::File) -> Result<()> {
    Ok(())
}

/// Checks each existing component, allowing build outputs to be absent before a build.
pub(crate) fn contained_path(root: &Path, relative: &Path, allow_missing: bool) -> Result<PathBuf> {
    if relative.as_os_str().is_empty() {
        bail!("Expected a relative path inside the plugin");
    }
    let mut path = root.to_owned();
    for component in relative.components() {
        let Component::Normal(part) = component else {
            bail!(
                "{} must be a relative path inside the plugin",
                relative.display()
            );
        };
        path.push(part);
        match fs::symlink_metadata(&path) {
            Ok(_) => {
                if !path.canonicalize()?.starts_with(root) {
                    bail!("{} leaves the plugin", path.display());
                }
            }
            Err(error) if allow_missing && error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error).with_context(|| format!("Resolve {}", path.display())),
        }
    }
    Ok(path)
}

/// Verifies symlink targets through the filesystem, including chains of links.
pub fn verify_tree(root: &Path) -> Result<()> {
    let root = root.canonicalize()?;
    for entry in WalkDir::new(&root).follow_links(false) {
        let entry = entry?;
        if entry.path_is_symlink()
            && !entry
                .path()
                .canonicalize()
                .is_ok_and(|target| target.starts_with(&root))
        {
            bail!(
                "{} is an invalid symbolic link or leaves the plugin",
                entry.path().display()
            );
        }
    }
    Ok(())
}

fn asset_path(root: &Path, entry: &Path, create_parents: bool) -> Result<PathBuf> {
    let path = contained_path(root, entry, true)?;
    let mut current = root.to_owned();
    for component in entry.components() {
        current.push(component);
        match fs::symlink_metadata(&current) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                bail!(
                    "Release asset path contains a symbolic link: {}",
                    current.display()
                );
            }
            Ok(metadata) if current == path && !metadata.is_file() => {
                bail!("Release asset is not a regular file: {}", current.display());
            }
            Ok(metadata) if current != path && !metadata.is_dir() => {
                bail!(
                    "Release asset parent is not a directory: {}",
                    current.display()
                );
            }
            Ok(_) => {}
            Err(error)
                if error.kind() == std::io::ErrorKind::NotFound
                    && create_parents
                    && current != path =>
            {
                fs::create_dir(&current)?;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound && current == path => {}
            Err(error) => {
                return Err(error).with_context(|| format!("Resolve {}", current.display()))
            }
        }
    }
    Ok(path)
}

fn open_asset(root: &Path, entry: &Path) -> Result<fs::File> {
    let path = asset_path(root, entry, true)?;
    let mut options = fs::OpenOptions::new();
    options.write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    let file = options.open(&path)?;
    asset_path(root, entry, false)?;
    let metadata = fs::metadata(&path)?;
    if !metadata.is_file() {
        bail!("Release asset is not a regular file: {}", path.display());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let opened = file.metadata()?;
        if (opened.dev(), opened.ino()) != (metadata.dev(), metadata.ino()) {
            bail!(
                "Release asset path changed while opening {}",
                path.display()
            );
        }
    }
    file.set_len(0)?;
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(raw: &str) -> Spec {
        parse_spec(raw).unwrap()
    }

    #[test]
    fn specs_name_repositories_subdirectories_and_versions() {
        let plain = spec("Owner/Repo");
        assert_eq!(plain.id.to_string(), "github.com/owner/repo");
        assert_eq!(plain.req, VersionReq::STAR);
        let sub = spec("owner/repo//tools/one@v1.2.3");
        assert_eq!(sub.id.to_string(), "github.com/owner/repo//tools/one");
        assert_eq!(sub.req, VersionReq::parse("=1.2.3").unwrap());
        assert_eq!(
            spec("owner/repo@1.2.3").req,
            VersionReq::parse("=1.2.3").unwrap()
        );
        assert_eq!(spec("owner/repo@^1").req, VersionReq::parse("^1").unwrap());
        assert_eq!(
            spec("owner/repo//tools/one@tools/one/v2.0.0").req,
            VersionReq::parse("=2.0.0").unwrap()
        );
        assert_eq!(
            spec("https://github.com/o/r.git@1.0.0").id.to_string(),
            "github.com/o/r"
        );
    }

    #[test]
    fn unsafe_or_unsupported_specs_are_refused_with_a_reason() {
        for (raw, needle) in [
            ("", "Enter a plugin"),
            ("builtin:Bad Name", "invalid canonical plugin id"),
            ("builtin:shapes@banana", "Unknown version"),
            ("path:/tmp/x", "--path-plugin"),
            ("owner", "owner/repo"),
            ("owner/repo//../escape", "subdirectory"),
            ("owner/repo//a/.git/b", "subdirectory"),
            ("owner/repo//a//b", "subdirectory"),
            ("owner/repo//", "subdirectory"),
            ("owner/repo@", "Missing version"),
            ("owner/repo@banana", "Unknown version"),
        ] {
            let error = parse_spec(raw).unwrap_err().to_string();
            assert!(error.contains(needle), "{raw}: {error}");
        }
    }

    #[test]
    fn builtin_specs_update_only_bundled_plugins_that_declare_a_source() {
        let shapes = CanonicalPluginId::builtin("shapes").unwrap();
        assert_eq!(spec("builtin:shapes").id, shapes);
        assert_eq!(spec("builtin:shapes").req, VersionReq::STAR);
        assert_eq!(
            spec("builtin:shapes@v0.2.0").req,
            VersionReq::parse("=0.2.0").unwrap()
        );
        let manifest = |extra: &str| {
            PluginManifest::parse_toml(&format!(
                "id = \"shapes\"\nversion = \"0.1.0\"\nruntime = \"rust\"\n\
                 entry = \"shapes\"\nhost_api = \"^1\"\n{extra}"
            ))
            .unwrap()
        };
        let opted_in = manifest("update_source = \"github.com/o/mono//plugins/shapes\"\n");
        assert_eq!(
            builtin_update_source(&shapes, Some(&opted_in))
                .unwrap()
                .to_string(),
            "github.com/o/mono//plugins/shapes"
        );
        let error = builtin_update_source(&shapes, Some(&manifest("")))
            .unwrap_err()
            .to_string();
        assert!(error.contains("declares no update_source"), "{error}");
        assert!(
            error.starts_with("Built-in plugin builtin:shapes"),
            "{error}"
        );
        let error = builtin_update_source(&shapes, None)
            .unwrap_err()
            .to_string();
        assert!(error.contains("not bundled"), "{error}");
    }

    #[test]
    fn ls_remote_prefers_the_peeled_commit_of_annotated_tags() {
        let a = "a".repeat(40);
        let b = "b".repeat(40);
        let c = "c".repeat(40);
        let output = format!(
            "{a}\trefs/tags/v1.0.0\n{b}\trefs/tags/v2.0.0\n{c}\trefs/tags/v2.0.0^{{}}\njunk\n{a}\trefs/heads/main\n"
        );
        assert_eq!(
            parse_ls_remote(&output),
            vec![
                RemoteTag {
                    tag: "v1.0.0".into(),
                    sha: a
                },
                RemoteTag {
                    tag: "v2.0.0".into(),
                    sha: c
                },
            ]
        );
    }

    #[cfg(unix)]
    #[test]
    fn plugin_paths_cannot_follow_links_to_checkout_siblings() {
        use std::os::unix::fs::symlink;

        let checkout = tempfile::tempdir().unwrap();
        let plugin = checkout.path().join("plugin");
        let sibling = checkout.path().join("sibling");
        fs::create_dir(&plugin).unwrap();
        fs::create_dir(&sibling).unwrap();
        fs::write(sibling.join("fixture"), "unchanged").unwrap();
        symlink("../sibling", plugin.join("alias")).unwrap();
        symlink("alias/fixture", plugin.join(MANIFEST)).unwrap();
        symlink("alias", plugin.join("bin")).unwrap();
        let plugin = plugin.canonicalize().unwrap();

        verify_tree(checkout.path()).unwrap();
        assert!(verify_tree(&plugin).is_err());
        assert!(contained_path(&plugin, Path::new(MANIFEST), false).is_err());
        assert!(contained_path(&plugin, Path::new("bin/fixture"), false).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn asset_paths_check_parents_before_creating_directories() {
        use std::os::unix::fs::symlink;

        let checkout = tempfile::tempdir().unwrap();
        let plugin = checkout.path().join("plugin");
        let sibling = checkout.path().join("sibling");
        fs::create_dir(&plugin).unwrap();
        fs::create_dir(&sibling).unwrap();
        fs::create_dir(plugin.join("assets")).unwrap();
        symlink("../sibling", plugin.join("alias")).unwrap();
        symlink("alias", plugin.join("bin")).unwrap();
        symlink("assets", plugin.join("local")).unwrap();
        let plugin = plugin.canonicalize().unwrap();

        assert!(asset_path(&plugin, Path::new("bin/nested/worker"), true).is_err());
        assert!(!sibling.join("nested").exists());
        assert!(asset_path(&plugin, Path::new("local/nested/worker"), true).is_err());
        assert!(!plugin.join("assets/nested").exists());
        let path = open_asset(&plugin, Path::new("assets/nested/worker")).unwrap();
        assert!(path.metadata().unwrap().is_file());
    }

    #[cfg(unix)]
    #[test]
    fn symbolic_links_may_not_leave_the_checkout() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("plugin");
        fs::create_dir_all(root.join("lib")).unwrap();
        fs::write(root.join("lib/real"), "x").unwrap();
        fs::write(root.join("real"), "x").unwrap();
        std::os::unix::fs::symlink("lib/real", root.join("inside")).unwrap();
        std::os::unix::fs::symlink("../real", root.join("lib/up-but-inside")).unwrap();
        verify_tree(&root).unwrap();
        fs::write(dir.path().join("outside"), "fixture").unwrap();
        std::os::unix::fs::symlink("../../outside", root.join("lib/out")).unwrap();
        assert!(verify_tree(&root)
            .unwrap_err()
            .to_string()
            .contains("leaves the plugin"));
        fs::remove_file(root.join("lib/out")).unwrap();
        std::os::unix::fs::symlink(dir.path().join("outside"), root.join("abs")).unwrap();
        assert!(verify_tree(&root).is_err());
    }

    #[test]
    fn github_token_scoping_allows_only_exact_source_repo_release_urls() {
        let source = CanonicalPluginId::github("Owner", "Repo", Some("plugins/radar")).unwrap();
        for good in [
            "https://github.com/owner/repo/releases/download/v1.0.0/radar.wasm",
            "https://github.com/Owner/Repo/releases/download/v1.0.0/radar.wasm",
            "https://api.github.com/repos/owner/repo/releases/assets/987654",
            "https://api.github.com/repos/Owner/Repo/releases/assets/42?foo=bar",
        ] {
            assert!(
                is_github_repo_release_url(good, &source),
                "expected repo-scoped URL to match: {good}"
            );
        }
        for bad in [
            "https://github.com/other/repo/releases/download/v1.0.0/radar.wasm",
            "https://github.com/owner/other/releases/download/v1.0.0/radar.wasm",
            "https://github.com/owner/repo/archive/refs/tags/v1.0.0.tar.gz",
            "https://github.com/owner/repo/releases/download/v1.0.0/../../other/repo/x.wasm",
            "https://github.com/owner/repo/releases/download/v1.0.0/%2e%2e/x.wasm",
            "https://github.com/owner/repo/releases/download/v1.0.0",
            "https://api.github.com/repos/owner/repo/releases/assets/not-digits",
            "https://evil.example.com/owner/repo/releases/download/v1.0.0/radar.wasm",
            "https://github.com@evil.com/owner/repo/releases/download/v1.0.0/radar.wasm",
            "http://github.com/owner/repo/releases/download/v1.0.0/radar.wasm",
        ] {
            assert!(
                !is_github_repo_release_url(bad, &source),
                "expected URL to be denied repo-scoped gh auth: {bad}"
            );
        }
        let builtin = CanonicalPluginId::builtin("radar").unwrap();
        assert!(!is_github_repo_release_url(
            "https://github.com/owner/repo/releases/download/v1.0.0/radar.wasm",
            &builtin
        ));
    }

    #[test]
    fn download_viewer_module_is_atomic_non_exec_capped_and_no_redirect() {
        let dir = tempfile::tempdir().unwrap();
        let plugin_root = dir.path().join("plugin");
        fs::create_dir_all(&plugin_root).unwrap();
        let plugin_root = plugin_root.canonicalize().unwrap();
        let source = CanonicalPluginId::github("o", "radar", None).unwrap();

        let payload = crate::viewer_modules::test_wasm::valid_viewer_component();
        let payload_sha = crate::viewer_modules::test_wasm::sha256_hex(&payload);

        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let addr = server.server_addr().to_ip().unwrap();
        let served_payload = payload.clone();
        let handle = thread::spawn(move || {
            for _ in 0..4 {
                let Ok(req) = server.recv() else {
                    break;
                };
                match req.url() {
                    "/good.wasm" => {
                        let _ = req.respond(tiny_http::Response::from_data(served_payload.clone()));
                    }
                    "/redirect.wasm" => {
                        let header =
                            tiny_http::Header::from_bytes("Location", "/good.wasm").unwrap();
                        let _ = req.respond(tiny_http::Response::empty(302).with_header(header));
                    }
                    "/oversized.wasm" => {
                        let huge =
                            vec![0x42_u8; crate::viewer_modules::MAX_VIEWER_MODULE_BYTES + 1];
                        let _ = req.respond(tiny_http::Response::from_data(huge));
                    }
                    "/wrong.wasm" => {
                        let _ =
                            req.respond(tiny_http::Response::from_data(b"wrong bytes".to_vec()));
                    }
                    _ => {
                        let _ = req.respond(tiny_http::Response::empty(404));
                    }
                }
            }
        });

        let fetcher = GitFetcher::with_local_remotes(dir.path(), dir.path());

        // 1. Valid download writes atomically with 0o644 non-executable mode.
        fetcher
            .download_viewer_module_in(
                &source,
                &format!("http://{addr}/good.wasm"),
                &plugin_root,
                Path::new("viewer/good.wasm"),
                &payload_sha,
            )
            .unwrap();
        let dest = plugin_root.join("viewer/good.wasm");
        assert_eq!(fs::read(&dest).unwrap(), payload);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&dest).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o644, "downloaded .wasm must be 0o644 non-executable");
            assert_eq!(mode & 0o111, 0);
        }

        // 2. Redirect is refused and leaves no file.
        let err = fetcher
            .download_viewer_module_in(
                &source,
                &format!("http://{addr}/redirect.wasm"),
                &plugin_root,
                Path::new("viewer/redirect.wasm"),
                &payload_sha,
            )
            .unwrap_err()
            .to_string();
        assert!(err.contains("redirect"), "{err}");
        assert!(!plugin_root.join("viewer/redirect.wasm").exists());

        // 3. > 16 MiB body is refused and leaves no file.
        let err = fetcher
            .download_viewer_module_in(
                &source,
                &format!("http://{addr}/oversized.wasm"),
                &plugin_root,
                Path::new("viewer/oversized.wasm"),
                &payload_sha,
            )
            .unwrap_err()
            .to_string();
        assert!(err.contains("maximum size"), "{err}");
        assert!(!plugin_root.join("viewer/oversized.wasm").exists());

        // 4. Digest mismatch is refused and never writes target.
        let err = fetcher
            .download_viewer_module_in(
                &source,
                &format!("http://{addr}/wrong.wasm"),
                &plugin_root,
                Path::new("viewer/wrong.wasm"),
                &payload_sha,
            )
            .unwrap_err()
            .to_string();
        assert!(err.contains("digest mismatch"), "{err}");
        assert!(!plugin_root.join("viewer/wrong.wasm").exists());

        handle.join().unwrap();

        // 5. Production GitFetcher::github refuses loopback http:// URLs outright.
        let prod = GitFetcher::github(dir.path());
        assert!(prod
            .download_viewer_module_in(
                &source,
                &format!("http://{addr}/good.wasm"),
                &plugin_root,
                Path::new("viewer/prod.wasm"),
                &payload_sha,
            )
            .is_err());
    }

    #[test]
    fn github_release_redirect_url_allowlist_rejects_spoofs_and_downgrades() {
        assert!(is_allowed_github_release_redirect_url(
            "https://objects.githubusercontent.com/github-production-release-asset-2e65be/123/asset.wasm?X-Amz-Signature=deadbeef"
        ));
        assert!(is_allowed_github_release_redirect_url(
            "https://release-assets.githubusercontent.com/github-production-release-asset-2e65be/123/asset.wasm?sig=abc"
        ));
        assert!(is_allowed_github_release_redirect_url(
            "https://OBJECTS.GITHUBUSERCONTENT.COM/asset.wasm"
        ));
        // Reject HTTP downgrade, userinfo spoofs, lookalike hosts, ports, backslashes, fragments, empty paths, and control/whitespace chars.
        for bad in [
            "http://objects.githubusercontent.com/asset.wasm",
            "https://objects.githubusercontent.com/",
            "https://objects.githubusercontent.com",
            "https://objects.githubusercontent.com:443/asset.wasm",
            "https://objects.githubusercontent.com@evil.example/asset.wasm",
            "https://user@objects.githubusercontent.com/asset.wasm",
            "https://objects.githubusercontent.com.evil.example/asset.wasm",
            "https://evil.example/objects.githubusercontent.com/asset.wasm",
            "https://objects.githubusercontent.com/asset.wasm#frag",
            "https://objects.githubusercontent.com/asset\\wasm",
            "https://objects.githubusercontent.com/asset.wasm\r\nX-Inject: 1",
            "https://objects.githubusercontent.com/asset.wasm ",
        ] {
            assert!(
                !is_allowed_github_release_redirect_url(bad),
                "redirect URL must be rejected: {bad}"
            );
        }
    }

    #[test]
    fn download_viewer_module_allows_single_unauthenticated_cdn_hop_and_rejects_bad_or_double_redirects(
    ) {
        let dir = tempfile::tempdir().unwrap();
        let plugin_root = dir.path().join("plugin");
        fs::create_dir_all(plugin_root.join("viewer")).unwrap();
        let plugin_root = plugin_root.canonicalize().unwrap();
        let payload = crate::viewer_modules::test_wasm::valid_viewer_component();
        let payload_sha = crate::viewer_modules::test_wasm::sha256_hex(&payload);

        let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
        let addr = server.server_addr().to_ip().unwrap();
        let served_payload = payload.clone();
        let cdn_prefix = format!("http://{addr}/cdn/");
        let handle = thread::spawn(move || {
            for _ in 0..5 {
                let Ok(req) = server.recv() else {
                    break;
                };
                let has_auth = req.headers().iter().any(|h| h.field.equiv("Authorization"));
                let auth_val = req
                    .headers()
                    .iter()
                    .find(|h| h.field.equiv("Authorization"))
                    .map(|h| h.value.as_str().to_owned());
                match req.url() {
                    "/release.wasm" => {
                        assert_eq!(auth_val.as_deref(), Some("Bearer secret-gh-token"));
                        let header = tiny_http::Header::from_bytes(
                            "Location",
                            format!("http://{addr}/cdn/asset.wasm"),
                        )
                        .unwrap();
                        let _ = req.respond(tiny_http::Response::empty(302).with_header(header));
                    }
                    "/cdn/asset.wasm" => {
                        assert!(
                            !has_auth,
                            "Authorization header must NEVER be forwarded on CDN redirect hop"
                        );
                        let _ = req.respond(tiny_http::Response::from_data(served_payload.clone()));
                    }
                    "/bad-location.wasm" => {
                        let header = tiny_http::Header::from_bytes(
                            "Location",
                            format!("http://{addr}/evil/asset.wasm"),
                        )
                        .unwrap();
                        let _ = req.respond(tiny_http::Response::empty(302).with_header(header));
                    }
                    "/double-hop.wasm" => {
                        let header = tiny_http::Header::from_bytes(
                            "Location",
                            format!("http://{addr}/cdn/hop2.wasm"),
                        )
                        .unwrap();
                        let _ = req.respond(tiny_http::Response::empty(302).with_header(header));
                    }
                    "/cdn/hop2.wasm" => {
                        assert!(!has_auth);
                        let header = tiny_http::Header::from_bytes(
                            "Location",
                            format!("http://{addr}/cdn/asset.wasm"),
                        )
                        .unwrap();
                        let _ = req.respond(tiny_http::Response::empty(302).with_header(header));
                    }
                    _ => {
                        let _ = req.respond(tiny_http::Response::empty(404));
                    }
                }
            }
        });

        let allow_cdn = |loc: &str| loc.starts_with(&cdn_prefix);
        let parent = plugin_root.join("viewer");

        // 1. Single allowed 302 hop succeeds and strips Authorization on hop 2.
        let good_dest = parent.join("hop-ok.wasm");
        download_viewer_module_atomic_with_redirect_policy(
            &format!("http://{addr}/release.wasm"),
            Some("secret-gh-token"),
            true,
            allow_cdn,
            &plugin_root,
            Path::new("viewer/hop-ok.wasm"),
            &parent,
            &good_dest,
            &payload_sha,
        )
        .unwrap();
        assert_eq!(fs::read(&good_dest).unwrap(), payload);

        // 2. Disallowed Location is refused even when allow_github_cdn_redirect == true.
        let bad_dest = parent.join("bad-loc.wasm");
        let err = download_viewer_module_atomic_with_redirect_policy(
            &format!("http://{addr}/bad-location.wasm"),
            Some("secret-gh-token"),
            true,
            allow_cdn,
            &plugin_root,
            Path::new("viewer/bad-loc.wasm"),
            &parent,
            &bad_dest,
            &payload_sha,
        )
        .unwrap_err();
        assert!(matches!(err, Rejected::Redirect(302)), "{err}");
        assert!(!bad_dest.exists());

        // 3. Second redirect on hop 2 is refused as Rejected::Redirect.
        let dbl_dest = parent.join("double.wasm");
        let err = download_viewer_module_atomic_with_redirect_policy(
            &format!("http://{addr}/double-hop.wasm"),
            Some("secret-gh-token"),
            true,
            allow_cdn,
            &plugin_root,
            Path::new("viewer/double.wasm"),
            &parent,
            &dbl_dest,
            &payload_sha,
        )
        .unwrap_err();
        assert!(matches!(err, Rejected::Redirect(302)), "{err}");
        assert!(!dbl_dest.exists());

        handle.join().unwrap();
    }
}
