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
    PluginResolveRequest, PluginResolveResponse, PluginsListResponse, ViewerModuleSummary,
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
    if !manifest.has_host_worker() {
        return None;
    }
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
/// which repository) and run, including every pinned viewer-module digest.
pub(crate) fn plan_digest(
    generation: u64,
    nodes: &[PluginInstallPlanNode],
    permissions: &BTreeMap<String, String>,
    sources: &BTreeMap<String, String>,
    viewer_module_digests: &BTreeMap<String, BTreeMap<String, String>>,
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
        let empty = BTreeMap::new();
        let digests = viewer_module_digests.get(&node.id).unwrap_or(&empty);
        hasher.update((digests.len() as u64).to_le_bytes());
        for (module_id, sha256) in digests {
            field(&mut hasher, module_id.as_bytes());
            field(&mut hasher, sha256.as_bytes());
        }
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
            let mut viewer_module_digests = BTreeMap::new();
            for module in &node.manifest.viewer_modules {
                let Some(sha) = module.sha256.as_deref() else {
                    return Err(PkgError::BadRequest(format!(
                        "{id} viewer module `{}` is missing a pinned sha256",
                        module.id
                    )));
                };
                if let Some(url) = &module.url {
                    if !inner.fetcher.accepts_asset_url(url) {
                        return Err(PkgError::BadRequest(format!(
                            "{id} viewer module `{}` URL `{url}` is not allowed by this fetcher",
                            module.id
                        )));
                    }
                }
                viewer_module_digests.insert(module.id.clone(), sha.to_ascii_lowercase());
            }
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
                build_recipe: build::recipe_for_manifest(&node.manifest, asset.is_some()),
                install_dir: layout.clone(),
                data_dir: layout,
                dependencies,
                root,
                source,
                viewer_module_digests,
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
        let mut viewer_digests_by_id = BTreeMap::new();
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
            viewer_digests_by_id.insert(
                node.locked.id.to_string(),
                node.locked.viewer_module_digests.clone(),
            );
            let viewer_modules = node
                .manifest
                .viewer_modules
                .iter()
                .map(|module| ViewerModuleSummary {
                    id: module.id.clone(),
                    label: if module.label.trim().is_empty() {
                        module.id.clone()
                    } else {
                        module.label.clone()
                    },
                    surfaces: module.surfaces.clone(),
                    error: None,
                })
                .collect();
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
                viewer_modules,
            });
        }
        plan_nodes.sort_by(|left, right| left.id.cmp(&right.id));
        let content_digest = plan_digest(
            current.generation,
            &plan_nodes,
            &permission_digests,
            &sources,
            &viewer_digests_by_id,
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
                &BTreeMap::new(),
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

    #[test]
    fn the_consent_digest_binds_viewer_module_digests() {
        let node = PluginInstallPlanNode {
            id: "github.com/o/radar".into(),
            alias: "radar".into(),
            name: "Radar".into(),
            version: "1.0.0".into(),
            commit_sha: "a".repeat(40),
            runtime: PluginRuntimeKind::Wasm,
            manifest_sha256: "b".repeat(64),
            asset_url: None,
            asset_sha256: None,
            build_recipe: "none".into(),
            permissions: vec!["viewer:ui".into()],
            added_permissions: Vec::new(),
            os_trusted: false,
            digest_verified: true,
            is_update: false,
            previous_version: None,
            viewer_module_count: 1,
            viewer_modules: Vec::new(),
        };
        let digest = |module_sha: &str| {
            plan_digest(
                1,
                std::slice::from_ref(&node),
                &BTreeMap::new(),
                &BTreeMap::from([(node.id.clone(), node.id.clone())]),
                &BTreeMap::from([(
                    node.id.clone(),
                    BTreeMap::from([("radar".to_owned(), module_sha.to_owned())]),
                )]),
            )
        };
        assert_eq!(digest(&"1".repeat(64)), digest(&"1".repeat(64)));
        assert_ne!(digest(&"1".repeat(64)), digest(&"2".repeat(64)));
    }

    #[cfg(unix)]
    mod wasm_e2e {
        use super::*;
        use crate::pkgmgr::build::{BuildJob, Builder};
        use crate::viewer_modules::test_wasm::{
            build_component, build_core_module, sha256_hex, valid_viewer_component_tagged,
            ComponentSpec, CoreModuleSpec,
        };
        use spatial_api::PluginInstallEvent;
        use std::fs;
        use std::os::unix::fs::PermissionsExt;
        use std::process::Command;

        /// Simulates an environment with `git` installed and ZERO compilers (`cargo`/`go`/`uv`).
        struct NoCompilerBuilder;

        impl Builder for NoCompilerBuilder {
            fn has_tool(&self, name: &str) -> bool {
                name == "git"
            }

            fn build(&self, _job: &mut BuildJob<'_>) -> anyhow::Result<()> {
                panic!("builder must never be invoked for runtime = \"wasm\" plugins")
            }
        }

        fn git(dir: &Path, args: &[&str]) -> String {
            let output = Command::new("git")
                .args(args)
                .current_dir(dir)
                .env("GIT_CONFIG_GLOBAL", "/dev/null")
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .env("GIT_AUTHOR_NAME", "Test")
                .env("GIT_AUTHOR_EMAIL", "test@example.invalid")
                .env("GIT_COMMITTER_NAME", "Test")
                .env("GIT_COMMITTER_EMAIL", "test@example.invalid")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "git {args:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            String::from_utf8_lossy(&output.stdout).trim().to_owned()
        }

        fn init_bare_repo(root: &Path, owner: &str, repo: &str) -> (PathBuf, PathBuf) {
            let bare = root.join(owner).join(format!("{repo}.git"));
            let work = root.join("work").join(owner).join(repo);
            fs::create_dir_all(&bare).unwrap();
            fs::create_dir_all(&work).unwrap();
            git(&bare, &["init", "--bare", "--quiet"]);
            git(&work, &["init", "--quiet"]);
            git(&work, &["remote", "add", "origin", bare.to_str().unwrap()]);
            (bare, work)
        }

        fn commit_tag(work: &Path, version: &str, manifest: &str, files: &[(&str, &[u8])]) {
            // Clear previous non-.git entries so every tag has an exact tree.
            for entry in fs::read_dir(work).unwrap() {
                let entry = entry.unwrap();
                if entry.file_name() == ".git" {
                    continue;
                }
                let path = entry.path();
                if path.is_dir() {
                    fs::remove_dir_all(path).unwrap();
                } else {
                    fs::remove_file(path).unwrap();
                }
            }
            fs::write(work.join("spatial-plugin.toml"), manifest).unwrap();
            for (rel, bytes) in files {
                let target = work.join(rel);
                if let Some(parent) = target.parent() {
                    fs::create_dir_all(parent).unwrap();
                }
                fs::write(target, bytes).unwrap();
            }
            git(work, &["add", "-A"]);
            git(work, &["commit", "--quiet", "-m", version]);
            let tag = format!("v{version}");
            git(work, &["tag", &tag]);
            git(work, &["push", "--quiet", "origin", "HEAD", &tag]);
        }

        fn run_install(packages: &PackageManager, plan_id: &str) -> Result<(), String> {
            let job = packages
                .begin_install(plan_id)
                .map_err(|err| err.to_string())?;
            let mut result = Err("install ended without terminal event".to_owned());
            job.run(|event| {
                match event {
                    PluginInstallEvent::Done { .. } => result = Ok(()),
                    PluginInstallEvent::Error { message } => result = Err(message),
                    _ => {}
                }
                true
            });
            result
        }

        #[test]
        fn wasm_plugin_installs_updates_rolls_back_without_compilers_and_rejects_reused_tamper() {
            let tmp = tempfile::tempdir().unwrap();
            let remotes = tmp.path().join("remotes");
            let state = tmp.path().join("state");
            fs::create_dir_all(&state).unwrap();

            let v1_bytes = valid_viewer_component_tagged("v1");
            let v1_sha = sha256_hex(&v1_bytes);
            let v2_bytes = valid_viewer_component_tagged("v2");
            let v2_sha = sha256_hex(&v2_bytes);

            // Serve v2 .wasm over local HTTP so url+sha256 download is exercised end-to-end.
            let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
            let addr = server.server_addr().to_ip().unwrap();
            let v2_served = v2_bytes.clone();
            let http_thread = std::thread::spawn(move || {
                if let Ok(req) = server.recv() {
                    let _ = req.respond(tiny_http::Response::from_data(v2_served));
                }
            });

            let (_bare, work) = init_bare_repo(&remotes, "o", "radar");
            let v1_manifest = format!(
                "id = \"radar\"\nname = \"Radar\"\nversion = \"1.0.0\"\nruntime = \"wasm\"\n\
                 host_api = \"^1\"\ndefault_enabled = false\n\
                 [[viewer_modules]]\nid = \"main\"\nlabel = \"Radar\"\n\
                 path = \"viewer/radar.wasm\"\nsha256 = \"{v1_sha}\"\nsurfaces = [\"ui\"]\n\
                 [permissions]\nviewer_ui = true\n"
            );
            commit_tag(
                &work,
                "1.0.0",
                &v1_manifest,
                &[("viewer/radar.wasm", &v1_bytes)],
            );

            let v2_manifest = format!(
                "id = \"radar\"\nname = \"Radar\"\nversion = \"2.0.0\"\nruntime = \"wasm\"\n\
                 host_api = \"^1\"\ndefault_enabled = false\n\
                 [[viewer_modules]]\nid = \"main\"\nlabel = \"Radar\"\n\
                 path = \"viewer/radar.wasm\"\nsha256 = \"{v2_sha}\"\n\
                 url = \"http://{addr}/radar-v2.wasm\"\nsurfaces = [\"ui\"]\n\
                 [permissions]\nviewer_ui = true\n"
            );
            commit_tag(&work, "2.0.0", &v2_manifest, &[]);

            let supervisor = Supervisor::start(&state, None, &[]).unwrap();
            let packages = PackageManager::new(
                &state,
                supervisor,
                PkgOptions {
                    fetcher: Some(Arc::new(GitFetcher::with_local_remotes(&remotes, &state))),
                    builder: Some(Arc::new(NoCompilerBuilder)),
                    install_timeout: Duration::from_secs(60),
                },
            );

            // 1. Resolve & install v1.0.0 with zero compilers on PATH.
            let plan_v1 = packages
                .resolve(PluginResolveRequest {
                    spec: "o/radar@1.0.0".into(),
                    update_all: false,
                })
                .unwrap();
            assert!(
                plan_v1.preflight_errors.is_empty(),
                "{:?}",
                plan_v1.preflight_errors
            );
            assert!(
                plan_v1.disclosure.is_empty(),
                "Wasm must not trigger OS-trusted disclosure"
            );
            assert_eq!(plan_v1.nodes.len(), 1);
            assert!(!plan_v1.nodes[0].os_trusted);
            assert_eq!(plan_v1.nodes[0].build_recipe, "none");
            assert_eq!(plan_v1.nodes[0].viewer_module_count, 1);
            assert_eq!(plan_v1.nodes[0].viewer_modules.len(), 1);

            run_install(&packages, &plan_v1.plan_id).unwrap();
            let lock_v1 = lockfile::load_current(&state).unwrap();
            assert_eq!(lock_v1.plugins.len(), 1);
            assert_eq!(lock_v1.plugins[0].viewer_module_digests["main"], v1_sha);
            let v1_dir = lockfile::plugin_dir(&state, &lock_v1.plugins[0]).unwrap();

            // 2. Update to v2.0.0 (downloads .wasm from url with 0o644 non-exec mode).
            let plan_v2 = packages
                .resolve(PluginResolveRequest {
                    spec: "o/radar@2.0.0".into(),
                    update_all: false,
                })
                .unwrap();
            assert!(plan_v2.preflight_errors.is_empty());
            assert!(plan_v2.disclosure.is_empty());
            assert_eq!(plan_v2.nodes[0].build_recipe, "prebuilt-wasm-asset");
            run_install(&packages, &plan_v2.plan_id).unwrap();
            http_thread.join().unwrap();

            let lock_v2 = lockfile::load_current(&state).unwrap();
            assert_eq!(lock_v2.plugins[0].version, Version::new(2, 0, 0));
            assert_eq!(lock_v2.plugins[0].viewer_module_digests["main"], v2_sha);
            let v2_wasm = lockfile::plugin_dir(&state, &lock_v2.plugins[0])
                .unwrap()
                .join("viewer/radar.wasm");
            let mode = fs::metadata(&v2_wasm).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o644);

            // 3. Roll back cleanly to v1.0.0.
            packages.rollback().unwrap();
            let lock_rb = lockfile::load_current(&state).unwrap();
            assert_eq!(lock_rb.plugins[0].version, Version::new(1, 0, 0));
            assert_eq!(lock_rb.plugins[0].viewer_module_digests["main"], v1_sha);

            // 4. Roll forward to v2.0.0, then tamper with v1.0.0's preserved directory on disk!
            packages.rollback().unwrap();
            assert_eq!(
                lockfile::load_current(&state).unwrap().plugins[0].version,
                Version::new(2, 0, 0)
            );
            fs::write(
                v1_dir.join("viewer/radar.wasm"),
                valid_viewer_component_tagged("tampered-v1"),
            )
            .unwrap();

            // 4a. Rollback to tampered v1.0.0 MUST fail cleanly and keep v2.0.0 locked!
            let rb_err = packages.rollback().unwrap_err();
            assert_eq!(rb_err.status(), 409, "{rb_err}");
            assert_eq!(
                lockfile::load_current(&state).unwrap().plugins[0].version,
                Version::new(2, 0, 0)
            );

            // 4b. Reinstalling v1.0.0 hits `reused == true` (v1_dir still exists on disk) and
            // MUST reject the tampered .wasm BEFORE committing the lockfile!
            let plan_reinstall_v1 = packages
                .resolve(PluginResolveRequest {
                    spec: "o/radar@1.0.0".into(),
                    update_all: false,
                })
                .unwrap();
            let err = run_install(&packages, &plan_reinstall_v1.plan_id).unwrap_err();
            assert!(
                err.contains("SHA-256 mismatch") || err.contains("Verify viewer modules"),
                "{err}"
            );
            assert_eq!(
                lockfile::load_current(&state).unwrap().plugins[0].version,
                Version::new(2, 0, 0)
            );
        }

        #[test]
        fn wasm_install_rejects_wasi_component_before_lockfile_commit() {
            let tmp = tempfile::tempdir().unwrap();
            let remotes = tmp.path().join("remotes");
            let state = tmp.path().join("state");
            fs::create_dir_all(&state).unwrap();

            let wasi_bytes = build_component(&ComponentSpec {
                imports: &["wasi:cli/environment@0.2.0"],
                core_modules: vec![build_core_module(&CoreModuleSpec {
                    export_init_and_on_event: true,
                    ..Default::default()
                })],
                nested_components: 0,
                export_world_funcs: true,
                export_lifecycle_instance: false,
            });
            let wasi_sha = sha256_hex(&wasi_bytes);

            let (_bare, work) = init_bare_repo(&remotes, "o", "evil");
            let manifest = format!(
                "id = \"evil\"\nversion = \"1.0.0\"\nruntime = \"wasm\"\n\
                 host_api = \"^1\"\ndefault_enabled = false\n\
                 [[viewer_modules]]\nid = \"main\"\npath = \"viewer/evil.wasm\"\n\
                 sha256 = \"{wasi_sha}\"\nsurfaces = [\"ui\"]\n\
                 [permissions]\nviewer_ui = true\n"
            );
            commit_tag(
                &work,
                "1.0.0",
                &manifest,
                &[("viewer/evil.wasm", &wasi_bytes)],
            );

            let supervisor = Supervisor::start(&state, None, &[]).unwrap();
            let packages = PackageManager::new(
                &state,
                supervisor,
                PkgOptions {
                    fetcher: Some(Arc::new(GitFetcher::with_local_remotes(&remotes, &state))),
                    builder: Some(Arc::new(NoCompilerBuilder)),
                    install_timeout: Duration::from_secs(60),
                },
            );

            let plan = packages
                .resolve(PluginResolveRequest {
                    spec: "o/evil@1.0.0".into(),
                    update_all: false,
                })
                .unwrap();
            let err = run_install(&packages, &plan.plan_id).unwrap_err();
            assert!(err.contains("WASI"), "{err}");

            // Lockfile must remain completely untouched at generation 0.
            let lock = lockfile::load_current(&state).unwrap();
            assert_eq!(lock.generation, 0);
            assert!(lock.plugins.is_empty());
        }
    }
}
