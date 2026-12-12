//! The plugin package manager: resolves GitHub plugins and their
//! dependencies, binds the user's consent to an exact plan, and installs,
//! updates, uninstalls and rolls back plugins as atomic lockfile changes.
//!
//! A bundled `builtin:` plugin that declares an `update_source` is updated the
//! same way: its newer release is pinned in the lockfile under the built-in's
//! own id and runs in place of the bundled copy, which stays on disk as the
//! fallback that uninstall and rollback return to.

pub mod build;
pub mod fetch;
mod install;
pub mod lock;
pub mod lockfile;
mod probe;
pub mod resolve;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use semver::Version;
use sha2::{Digest, Sha256};
use spatial_api::{
    PluginInstallPlanNode, PluginPreviewOp, PluginPreviewRequest, PluginPreviewResponse,
    PluginResolveRequest, PluginResolveResponse, PluginsListResponse,
};
use spatial_plugin_protocol::{
    CanonicalPluginId, LockedPlugin, PluginAlias, PluginManifest, PluginsConfig, PluginsLockfile,
    ReleaseAssetDecl,
};

pub use build::{Builder, CommandBuilder};
pub use fetch::{GitFetcher, PluginSource, RemoteTag, RepoFetcher};
pub use install::InstallJob;
pub use lock::InstallLock;

use crate::registry::{overrides_bundled, Plugin};
use crate::supervisor::Supervisor;

/// The host API version plugins declare compatibility with.
pub const HOST_API_VERSION: &str = "1.0.0";

/// Shown whenever an install runs native, Python or Go code.
pub const DISCLOSURE: &str =
    "Building and running native, Python or Go plugins executes their code with your user privileges.";

const BUSY: &str = "Another plugin install, update, uninstall or rollback is already running.";
const PLAN_TTL: Duration = Duration::from_secs(30 * 60);
const MAX_PLANS: usize = 32;

/// Why a package-manager request was refused, with the HTTP status it maps to.
#[derive(Debug)]
pub enum PkgError {
    BadRequest(String),
    NotFound(String),
    Conflict(String),
    Internal(String),
}

impl PkgError {
    pub fn status(&self) -> u16 {
        match self {
            Self::BadRequest(_) => 400,
            Self::NotFound(_) => 404,
            Self::Conflict(_) => 409,
            Self::Internal(_) => 500,
        }
    }

    pub fn message(&self) -> &str {
        match self {
            Self::BadRequest(message)
            | Self::NotFound(message)
            | Self::Conflict(message)
            | Self::Internal(message) => message,
        }
    }
}

impl std::fmt::Display for PkgError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for PkgError {}

impl From<anyhow::Error> for PkgError {
    fn from(error: anyhow::Error) -> Self {
        Self::Internal(format!("{error:#}"))
    }
}

impl From<std::io::Error> for PkgError {
    fn from(error: std::io::Error) -> Self {
        Self::Internal(error.to_string())
    }
}

/// Injection points. The defaults fetch from GitHub with the system `git`
/// and build with the system toolchains.
#[derive(Clone)]
pub struct PkgOptions {
    pub fetcher: Option<Arc<dyn RepoFetcher>>,
    pub builder: Option<Arc<dyn Builder>>,
    /// Longest an install may run.
    pub install_timeout: Duration,
}

impl Default for PkgOptions {
    fn default() -> Self {
        Self {
            fetcher: None,
            builder: None,
            install_timeout: Duration::from_secs(30 * 60),
        }
    }
}

/// A resolved node as it will be installed.
#[derive(Debug, Clone)]
pub(crate) struct PlanNode {
    pub locked: LockedPlugin,
    pub manifest: PluginManifest,
    /// Needs fetching and building; false for an installed plugin that is
    /// only being marked as installed by the user.
    pub fetch: bool,
    pub asset: Option<ReleaseAssetDecl>,
    /// The version this node replaces, when it is an update.
    pub prior: Option<Prior>,
}

/// The running version an update replaces: an installed release, or the
/// bundled copy of a built-in plugin.
#[derive(Debug, Clone)]
pub(crate) struct Prior {
    pub version: Version,
    pub permissions: Vec<String>,
    /// Copied into the new version's data directory.
    pub data_dir: PathBuf,
}

#[derive(Debug, Clone)]
pub(crate) struct StoredPlan {
    pub generation: u64,
    pub created: Instant,
    pub nodes: Vec<PlanNode>,
    /// The whole lockfile content after the install.
    pub lockfile: Vec<LockedPlugin>,
}

pub(crate) struct Inner {
    pub state: PathBuf,
    pub supervisor: Supervisor,
    pub fetcher: Arc<dyn RepoFetcher>,
    pub builder: Arc<dyn Builder>,
    pub timeout: Duration,
    plans: Mutex<BTreeMap<String, StoredPlan>>,
}

#[derive(Clone)]
pub struct PackageManager {
    pub(crate) inner: Arc<Inner>,
}

/// Cleans up what a crash may have left behind. Runs before plugins load.
pub fn startup(state: &Path) {
    lockfile::startup_cleanup(state);
}

/// Whether a rollback target exists and which plugins it would change.
pub fn rollback_state(state: &Path) -> (bool, BTreeSet<String>) {
    let Ok((current, Some(previous))) = lockfile::load_generations(state) else {
        return (false, BTreeSet::new());
    };
    let differing = current
        .plugins
        .iter()
        .chain(&previous.plugins)
        .map(|entry| &entry.id)
        .filter(|id| {
            let key = |lockfile: &PluginsLockfile| {
                lockfile
                    .find(id)
                    .map(|entry| (entry.version.clone(), entry.commit_sha.clone()))
            };
            key(&current) != key(&previous)
        })
        .map(ToString::to_string)
        .collect();
    (true, differing)
}

pub(crate) fn read_config(state: &Path) -> PluginsConfig {
    std::fs::read_to_string(state.join("plugins.toml"))
        .ok()
        .and_then(|text| toml::from_str(&text).ok())
        .unwrap_or_default()
}

fn target_matches(target: &str) -> bool {
    let target = target.to_ascii_lowercase();
    let os = match std::env::consts::OS {
        "linux" => target.contains("linux"),
        "macos" => target.contains("darwin") || target.contains("apple"),
        "windows" => target.contains("windows"),
        _ => false,
    };
    os && target.starts_with(std::env::consts::ARCH)
}

/// The release asset to use instead of building, when the manifest offers a
/// raw executable for this platform.
fn usable_asset(manifest: &PluginManifest, fetcher: &dyn RepoFetcher) -> Option<ReleaseAssetDecl> {
    manifest
        .assets
        .iter()
        .find(|asset| {
            asset.binary_path.is_empty()
                && target_matches(&asset.target)
                && fetcher.accepts_asset_url(&asset.url)
                && asset.sha256.len() == 64
                && asset.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
        })
        .cloned()
}

fn field(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

/// The digest the user's consent is bound to: the lockfile generation and,
/// for every node in canonical order, exactly what will be fetched (from
/// which repository) and run.
pub(crate) fn plan_digest(
    generation: u64,
    nodes: &[PluginInstallPlanNode],
    permissions: &BTreeMap<String, String>,
    sources: &BTreeMap<String, String>,
) -> String {
    let mut sorted: Vec<_> = nodes.iter().collect();
    sorted.sort_by(|left, right| left.id.cmp(&right.id));
    let mut hasher = Sha256::new();
    hasher.update(b"spatial-plugin-plan-v1\0");
    hasher.update(generation.to_le_bytes());
    for node in sorted {
        field(&mut hasher, node.id.as_bytes());
        field(&mut hasher, node.commit_sha.as_bytes());
        field(&mut hasher, node.manifest_sha256.as_bytes());
        field(
            &mut hasher,
            node.asset_url.as_deref().unwrap_or_default().as_bytes(),
        );
        field(
            &mut hasher,
            node.asset_sha256.as_deref().unwrap_or_default().as_bytes(),
        );
        field(
            &mut hasher,
            permissions
                .get(&node.id)
                .map_or("", String::as_str)
                .as_bytes(),
        );
        field(&mut hasher, node.build_recipe.as_bytes());
        field(
            &mut hasher,
            sources.get(&node.id).map_or("", String::as_str).as_bytes(),
        );
    }
    hex::encode(hasher.finalize())
}

impl PackageManager {
    pub fn new(state: &Path, supervisor: Supervisor, options: PkgOptions) -> Self {
        let fetcher = options
            .fetcher
            .unwrap_or_else(|| Arc::new(GitFetcher::github(state)));
        let builder = options.builder.unwrap_or_else(|| Arc::new(CommandBuilder));
        Self {
            inner: Arc::new(Inner {
                state: state.to_path_buf(),
                supervisor,
                fetcher,
                builder,
                timeout: options.install_timeout,
                plans: Mutex::new(BTreeMap::new()),
            }),
        }
    }

    fn lock(&self) -> Result<InstallLock, PkgError> {
        InstallLock::try_acquire(&self.inner.state)?
            .ok_or_else(|| PkgError::Conflict(BUSY.to_owned()))
    }

    /// Resolves a request into a plan the user can approve.
    pub fn resolve(
        &self,
        request: PluginResolveRequest,
    ) -> Result<PluginResolveResponse, PkgError> {
        let inner = &self.inner;
        let current = lockfile::load_current(&inner.state)?;
        let mut preflight = Vec::new();
        if !inner.builder.has_tool("git") {
            preflight.push(format!("git was not found. {}", build::install_hint("git")));
            return Ok(PluginResolveResponse {
                plan_id: String::new(),
                lockfile_generation: current.generation,
                nodes: Vec::new(),
                disclosure: String::new(),
                preflight_errors: preflight,
            });
        }
        let bundled_plugins: BTreeMap<CanonicalPluginId, Plugin> = inner
            .supervisor
            .bundled_plugins()?
            .into_iter()
            .map(|plugin| (plugin.id.clone(), plugin))
            .collect();
        let spec = if request.spec.trim().is_empty() {
            if !request.update_all {
                return Err(PkgError::BadRequest(
                    "Enter a plugin as owner/repo or owner/repo//subdir".to_owned(),
                ));
            }
            None
        } else {
            let spec = fetch::parse_spec(&request.spec)
                .map_err(|error| PkgError::BadRequest(error.to_string()))?;
            if spec.id.is_builtin() {
                fetch::builtin_update_source(
                    &spec.id,
                    bundled_plugins.get(&spec.id).map(|plugin| &plugin.manifest),
                )
                .map_err(|error| PkgError::BadRequest(error.to_string()))?;
            }
            Some(spec)
        };

        let plugins = inner.supervisor.plugins()?;
        let builtins: BTreeMap<CanonicalPluginId, Version> = plugins
            .iter()
            .filter(|plugin| plugin.id.is_builtin())
            .map(|plugin| (plugin.id.clone(), plugin.manifest.version.clone()))
            .collect();
        let bundled: BTreeMap<CanonicalPluginId, resolve::Bundled> = bundled_plugins
            .iter()
            .map(|(id, plugin)| {
                let bundled = resolve::Bundled {
                    manifest: plugin.manifest.clone(),
                    source: plugin.manifest.update_source_id(),
                };
                (id.clone(), bundled)
            })
            .collect();
        // An update of a built-in that does not override its bundled copy (no
        // newer, or not from its declared source) is not running, so it is
        // resolved as if it were not installed.
        let locked = current
            .plugins
            .iter()
            .filter(|entry| {
                !entry.id.is_builtin()
                    || bundled_plugins
                        .get(&entry.id)
                        .is_some_and(|plugin| overrides_bundled(entry, &plugin.manifest))
            })
            .map(|entry| {
                let manifest = lockfile::load_manifest(&inner.state, entry)?;
                Ok(resolve::LockedNode {
                    entry: entry.clone(),
                    manifest,
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let host_api = Version::parse(HOST_API_VERSION).expect("valid host API version");
        let resolution = resolve::resolve(&resolve::Request {
            source: inner.fetcher.as_ref(),
            requested: spec,
            locked: &locked,
            update_all: request.update_all,
            builtins: &builtins,
            bundled: &bundled,
            host_api: &host_api,
            os: std::env::consts::OS,
        })
        .map_err(|error| match error {
            resolve::ResolveError::Conflict(message) => PkgError::Conflict(message),
            resolve::ResolveError::Failed(error) => PkgError::BadRequest(format!("{error:#}")),
        })?;

        let config = read_config(&inner.state);
        let mut taken: BTreeSet<String> = config
            .aliases
            .values()
            .map(ToString::to_string)
            .chain(
                current
                    .plugins
                    .iter()
                    .map(|plugin| plugin.alias.to_string()),
            )
            .chain(
                plugins
                    .iter()
                    .filter(|plugin| !matches!(plugin.id, CanonicalPluginId::GitHub { .. }))
                    .map(|plugin| plugin.alias.to_string()),
            )
            .collect();
        let mut nodes = Vec::new();
        let mut lockfile_after = Vec::new();
        for (id, node) in resolution.nodes.iter().filter(|(_, node)| !node.bundled) {
            let installed = locked.iter().find(|locked| &locked.entry.id == id);
            let previous = installed.map(|locked| locked.entry.clone());
            let prior = match (installed, bundled_plugins.get(id)) {
                (Some(installed), _) => Some(Prior {
                    version: installed.entry.version.clone(),
                    permissions: installed.manifest.permissions.display_lines(),
                    data_dir: lockfile::data_path(&inner.state, &installed.entry)?,
                }),
                (None, Some(plugin)) => Some(Prior {
                    version: plugin.manifest.version.clone(),
                    permissions: plugin.manifest.permissions.display_lines(),
                    data_dir: plugin.data_dir.clone(),
                }),
                (None, None) => None,
            };
            let root = resolution.roots.contains(id)
                || previous
                    .as_ref()
                    .is_some_and(|entry| entry.root && !node.locked);
            let dependencies = node
                .manifest
                .dependencies
                .keys()
                .filter_map(|key| CanonicalPluginId::parse(key).ok())
                .collect();
            let unchanged = previous
                .as_ref()
                .is_some_and(|entry| entry.version == node.version && entry.commit_sha == node.sha);
            if node.locked || unchanged {
                let mut entry = previous.clone().expect("an unchanged node has an entry");
                let promoted = root && !entry.root;
                entry.root = root || entry.root;
                entry.dependencies = dependencies;
                if promoted {
                    nodes.push(PlanNode {
                        locked: entry.clone(),
                        manifest: node.manifest.clone(),
                        fetch: false,
                        asset: None,
                        prior,
                    });
                }
                lockfile_after.push(entry);
                continue;
            }
            let alias = match previous
                .as_ref()
                .map(|entry| entry.alias.clone())
                .or_else(|| config.aliases.get(&id.to_string()).cloned())
            {
                Some(alias) => alias,
                None => {
                    let alias = PluginAlias::assign(&node.manifest.id, id, |candidate| {
                        taken.contains(candidate)
                    });
                    taken.insert(alias.to_string());
                    alias
                }
            };
            // Only the bundled manifest names where a built-in updates from.
            let source = if id.is_builtin() {
                let source = bundled
                    .get(id)
                    .and_then(|bundled| bundled.source.clone())
                    .ok_or_else(|| {
                        PkgError::Internal(format!("{id} has no repository to update from"))
                    })?;
                Some(source)
            } else {
                None
            };
            let asset = usable_asset(&node.manifest, inner.fetcher.as_ref());
            let layout = lockfile::version_path(id, &node.version, &node.sha);
            let entry = LockedPlugin {
                id: id.clone(),
                alias,
                version: node.version.clone(),
                commit_sha: node.sha.clone(),
                manifest_sha256: node.manifest_sha256.clone(),
                permissions_digest: node.manifest.permissions.digest(),
                asset_url: asset.as_ref().map(|asset| asset.url.clone()),
                asset_sha256: asset
                    .as_ref()
                    .map(|asset| asset.sha256.to_ascii_lowercase()),
                build_recipe: build::recipe(
                    node.manifest.runtime,
                    &node.manifest.entry,
                    asset.is_some(),
                ),
                install_dir: layout.clone(),
                data_dir: layout,
                dependencies,
                root,
                source,
                viewer_module_digests: BTreeMap::new(),
            };
            nodes.push(PlanNode {
                locked: entry.clone(),
                manifest: node.manifest.clone(),
                fetch: true,
                asset,
                prior,
            });
            lockfile_after.push(entry);
        }
        lockfile_after.sort_by(|left, right| left.id.cmp(&right.id));

        for node in nodes.iter().filter(|node| node.fetch) {
            for tool in build::required_tools(&node.manifest, node.asset.is_some()) {
                if !inner.builder.has_tool(&tool) {
                    let message = format!(
                        "{} needs `{tool}` on PATH. {}",
                        node.locked.id,
                        build::install_hint(&tool)
                    );
                    if !preflight.contains(&message) {
                        preflight.push(message);
                    }
                }
            }
        }

        let mut plan_nodes = Vec::new();
        let mut permission_digests = BTreeMap::new();
        let mut sources = BTreeMap::new();
        for node in &nodes {
            let lines = node.manifest.permissions.display_lines();
            let added = match &node.prior {
                Some(prior) => lines
                    .iter()
                    .filter(|line| !prior.permissions.contains(line))
                    .cloned()
                    .collect(),
                None => Vec::new(),
            };
            sources.insert(
                node.locked.id.to_string(),
                node.locked.fetched_from().to_string(),
            );
            permission_digests.insert(
                node.locked.id.to_string(),
                node.locked.permissions_digest.clone(),
            );
            plan_nodes.push(PluginInstallPlanNode {
                id: node.locked.id.to_string(),
                alias: node.locked.alias.to_string(),
                name: node.manifest.name.clone(),
                version: node.locked.version.to_string(),
                commit_sha: node.locked.commit_sha.clone(),
                runtime: node.manifest.runtime,
                manifest_sha256: node.locked.manifest_sha256.clone(),
                asset_url: node.locked.asset_url.clone(),
                asset_sha256: node.locked.asset_sha256.clone(),
                build_recipe: node.locked.build_recipe.clone(),
                permissions: lines,
                added_permissions: added,
                os_trusted: node.manifest.os_trusted(),
                digest_verified: true,
                is_update: node.prior.is_some(),
                previous_version: node.prior.as_ref().map(|prior| prior.version.to_string()),
                viewer_module_count: node.manifest.viewer_modules.len(),
                viewer_modules: Vec::new(),
            });
        }
        plan_nodes.sort_by(|left, right| left.id.cmp(&right.id));
        let content_digest = plan_digest(
            current.generation,
            &plan_nodes,
            &permission_digests,
            &sources,
        );
        let plan_id = format!("{content_digest}.{}", crate::token()?);
        let disclosure = if plan_nodes.iter().any(|node| node.os_trusted) {
            DISCLOSURE.to_owned()
        } else {
            String::new()
        };
        {
            let mut plans = self
                .inner
                .plans
                .lock()
                .map_err(|_| PkgError::Internal("Plan store unavailable".into()))?;
            plans.retain(|_, plan| plan.created.elapsed() < PLAN_TTL);
            while plans.len() >= MAX_PLANS {
                let Some(oldest) = plans
                    .iter()
                    .min_by_key(|(_, plan)| plan.created)
                    .map(|(id, _)| id.clone())
                else {
                    break;
                };
                plans.remove(&oldest);
            }
            plans.insert(
                plan_id.clone(),
                StoredPlan {
                    generation: current.generation,
                    created: Instant::now(),
                    nodes,
                    lockfile: lockfile_after,
                },
            );
        }
        Ok(PluginResolveResponse {
            plan_id,
            lockfile_generation: current.generation,
            nodes: plan_nodes,
            disclosure,
            preflight_errors: preflight,
        })
    }

    /// Takes the install lock and spends the plan. Everything that can be
    /// refused with a status code is refused here, before any streaming.
    pub fn begin_install(&self, plan_id: &str) -> Result<InstallJob, PkgError> {
        let lock = self.lock()?;
        let plan = self
            .inner
            .plans
            .lock()
            .map_err(|_| PkgError::Internal("Plan store unavailable".into()))?
            .remove(plan_id)
            .filter(|plan| plan.created.elapsed() < PLAN_TTL)
            .ok_or_else(|| {
                PkgError::Conflict(
                    "This plan was already used, has expired or does not exist; resolve it again."
                        .to_owned(),
                )
            })?;
        let current = lockfile::load_current(&self.inner.state)?;
        if current.generation != plan.generation {
            return Err(PkgError::Conflict(
                "The installed plugins changed after this plan was made; resolve it again."
                    .to_owned(),
            ));
        }
        let unsourced_builtin = plan.nodes.iter().any(|node| {
            node.locked.id.is_builtin()
                && !matches!(node.locked.source, Some(CanonicalPluginId::GitHub { .. }))
        });
        if unsourced_builtin {
            return Err(PkgError::BadRequest(
                "Built-in plugins are only updated from their declared update source.".to_owned(),
            ));
        }
        self.inner.reconcile(&current)?;
        Ok(InstallJob::new(self.inner.clone(), plan, current, lock))
    }

    pub fn uninstall(&self, id: &str, _cascade: bool) -> Result<PluginsListResponse, PkgError> {
        install::uninstall(&self.inner, self.lock()?, id)
    }

    pub fn rollback(&self) -> Result<PluginsListResponse, PkgError> {
        install::rollback(&self.inner, self.lock()?)
    }

    /// Previews package changes against the same on-disk snapshot as resolution.
    pub fn preview(
        &self,
        request: &PluginPreviewRequest,
    ) -> Result<Option<PluginPreviewResponse>, PkgError> {
        let (current, previous) = lockfile::load_generations(&self.inner.state)?;
        let preview = match request.op {
            PluginPreviewOp::Update => {
                let plan_id = request.plan_id.as_deref().ok_or_else(|| {
                    PkgError::BadRequest("An update preview needs the plan to preview.".to_owned())
                })?;
                let plan = self
                    .inner
                    .plans
                    .lock()
                    .map_err(|_| PkgError::Internal("Plan store unavailable".into()))?
                    .get(plan_id)
                    .filter(|plan| {
                        plan.generation == current.generation && plan.created.elapsed() < PLAN_TTL
                    })
                    .cloned()
                    .ok_or_else(|| {
                        PkgError::Conflict("Unknown, stale or expired plan.".to_owned())
                    })?;
                install::preview_change(&self.inner, &current, &plan.lockfile, &plan.nodes)?
            }
            PluginPreviewOp::Rollback => {
                let previous = previous.ok_or_else(|| {
                    PkgError::NotFound(
                        "There is no earlier plugin state to roll back to.".to_owned(),
                    )
                })?;
                install::preview_change(&self.inner, &current, &previous.plugins, &[])?
            }
            _ => self
                .inner
                .supervisor
                .preview_locked(request.clone(), &current)
                .map_err(|error| PkgError::BadRequest(error.to_string()))?,
        };
        Ok(Some(preview))
    }
}

impl Inner {
    fn reconcile(&self, current: &PluginsLockfile) -> Result<(), PkgError> {
        let (rollback_available, rollback_ids) = rollback_state(&self.state);
        self.supervisor
            .reconcile(current, rollback_available, rollback_ids)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_api::PluginRuntimeKind;

    #[test]
    fn the_consent_digest_binds_the_repository_a_node_is_fetched_from() {
        let node = PluginInstallPlanNode {
            id: "builtin:shapes".into(),
            alias: "shapes".into(),
            name: "Shapes".into(),
            version: "0.2.0".into(),
            commit_sha: "a".repeat(40),
            runtime: PluginRuntimeKind::Rust,
            manifest_sha256: "b".repeat(64),
            asset_url: None,
            asset_sha256: None,
            build_recipe: "prebuilt-asset".into(),
            permissions: Vec::new(),
            added_permissions: Vec::new(),
            os_trusted: true,
            digest_verified: true,
            is_update: true,
            previous_version: Some("0.1.0".into()),
            viewer_module_count: 0,
            viewer_modules: Vec::new(),
        };
        let digest = |source: &str| {
            plan_digest(
                3,
                std::slice::from_ref(&node),
                &BTreeMap::new(),
                &BTreeMap::from([(node.id.clone(), source.to_owned())]),
            )
        };
        assert_eq!(
            digest("github.com/o/mono//plugins/shapes"),
            digest("github.com/o/mono//plugins/shapes")
        );
        assert_ne!(
            digest("github.com/o/mono//plugins/shapes"),
            digest("github.com/o/fork//plugins/shapes")
        );
    }
}
