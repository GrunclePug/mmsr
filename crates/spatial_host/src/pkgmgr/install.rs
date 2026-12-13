//! The install transaction and the uninstall and rollback operations.
//!
//! Every change follows the same shape: stage new directories next to the
//! live ones, start the new version alongside the old, commit the lockfile
//! atomically, and only then swap the supervisor over and stop what was
//! replaced. A failure before the commit deletes what was staged and leaves
//! everything that was running untouched.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use spatial_api::{
    PluginInstallEvent, PluginPreviewOp, PluginPreviewRequest, PluginPreviewResponse,
    PluginSummary, PluginsListResponse,
};
use spatial_plugin_protocol::{
    manifest::LOCKFILE_SCHEMA_VERSION, CanonicalPluginId, LockedPlugin, PluginManifest,
    PluginsLockfile,
};

use super::build::{self, BuildJob, Tick};
use super::fetch::{contained_path, verify_tree};
use super::lock::InstallLock;
use super::{lockfile, probe, read_config, Inner, PkgError, PlanNode, StoredPlan};
use crate::registry::{Plugin, PluginChange};
use crate::supervisor::PublishOutcome;

const MAX_CONFIG_RETRIES: usize = 8;

#[derive(Debug)]
struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Install cancelled")
    }
}

impl std::error::Error for Cancelled {}

struct Out<'a> {
    sink: &'a mut dyn FnMut(PluginInstallEvent) -> bool,
    /// Set once the receiver asked to stop; every later step then stops too.
    cancelled: bool,
}

impl Out<'_> {
    fn emit(&mut self, event: PluginInstallEvent) -> Result<()> {
        if !self.cancelled && !(self.sink)(event) {
            self.cancelled = true;
        }
        if self.cancelled {
            Err(Cancelled.into())
        } else {
            Ok(())
        }
    }

    fn progress(
        &mut self,
        id: Option<&CanonicalPluginId>,
        message: impl Into<String>,
    ) -> Result<()> {
        self.emit(PluginInstallEvent::Progress {
            plugin_id: id.map(ToString::to_string),
            message: message.into(),
        })
    }

    fn tick(&mut self, id: &CanonicalPluginId, tick: Tick) -> bool {
        self.emit(match tick {
            Tick::Line(line) => PluginInstallEvent::Log {
                plugin_id: id.to_string(),
                line,
            },
            Tick::Idle => PluginInstallEvent::Heartbeat,
        })
        .is_ok()
    }
}

/// An install that has taken the install lock and spent its plan.
pub struct InstallJob {
    inner: Arc<Inner>,
    plan: StoredPlan,
    current: PluginsLockfile,
    _lock: InstallLock,
}

impl InstallJob {
    pub(super) fn new(
        inner: Arc<Inner>,
        plan: StoredPlan,
        current: PluginsLockfile,
        lock: InstallLock,
    ) -> Self {
        Self {
            inner,
            plan,
            current,
            _lock: lock,
        }
    }

    /// Runs the install, reporting through `sink`; `sink` returning `false`
    /// cancels it. Ends with exactly one `Done` or `Error` event unless
    /// cancelled.
    pub fn run(self, mut sink: impl FnMut(PluginInstallEvent) -> bool) {
        let mut out = Out {
            sink: &mut sink,
            cancelled: false,
        };
        match self.execute(&mut out) {
            Ok(plugins) => {
                let _ = out.emit(PluginInstallEvent::Done { plugins });
            }
            Err(error) if error.is::<Cancelled>() => {}
            Err(error) => {
                let _ = out.emit(PluginInstallEvent::Error {
                    message: format!("{error:#}"),
                });
            }
        }
    }

    fn execute(&self, out: &mut Out<'_>) -> Result<Vec<PluginSummary>> {
        let inner = &self.inner;
        let deadline = Instant::now() + inner.timeout;
        let mut created: Vec<PathBuf> = Vec::new();
        let staged = self.stage(out, deadline, &mut created);
        let mut plugins = match staged {
            Ok(plugins) => plugins,
            Err(error) => {
                discard(&created);
                return Err(error);
            }
        };
        let next = PluginsLockfile {
            schema_version: LOCKFILE_SCHEMA_VERSION,
            generation: self.current.generation + 1,
            plugins: self.plan.lockfile.clone(),
        };
        let removes = removed_ids(&self.current, &next);
        let committed = Arc::new(AtomicBool::new(false));
        let published = out
            .progress(None, "Committing the new plugin set")
            .and_then(|()| {
                publish_probed(
                    inner,
                    &mut plugins,
                    &removes,
                    &next,
                    Some(deadline),
                    inner.timeout.as_secs(),
                    &committed,
                    |plugin| {
                        out.progress(
                            Some(&plugin.id),
                            format!(
                                "Re-checking {} with updated settings",
                                plugin.manifest.version
                            ),
                        )
                    },
                )
                .map_err(PublishError::into_anyhow)
            });
        let (list, publication) = match published {
            Ok(result) => result,
            Err(error) => {
                if !committed.load(Ordering::Acquire) {
                    discard(&created);
                }
                return Err(error);
            }
        };
        let _ = out.progress(None, "Switching to the new versions");
        if let Err(error) = publication.collect_garbage(&inner.state) {
            let _ = out.progress(None, format!("Cleanup skipped: {error:#}"));
        }
        Ok(list.plugins)
    }

    /// Fetches, builds and starts every changed node. Directories created
    /// along the way are recorded in `created`.
    fn stage(
        &self,
        out: &mut Out<'_>,
        deadline: Instant,
        created: &mut Vec<PathBuf>,
    ) -> Result<Vec<Plugin>> {
        let mut plugins = Vec::new();
        for node in self.plan.nodes.iter().filter(|node| node.fetch) {
            if Instant::now() >= deadline {
                bail!(
                    "The install ran longer than {} seconds and was stopped",
                    self.inner.timeout.as_secs()
                );
            }
            let id = &node.locked.id;
            out.progress(Some(id), format!("Installing {id} {}", node.locked.version))?;
            self.fetch_and_build(node, out, deadline, created)?;
            let config = read_config(&self.inner.state);
            let plugin = lockfile::plugin_from_lock(&self.inner.state, &node.locked, &config)?;
            out.progress(
                Some(id),
                format!(
                    "Starting {} alongside the running version",
                    node.locked.version
                ),
            )?;
            probe::probe(&plugin)
                .with_context(|| format!("{id} {} did not start", node.locked.version))?;
            plugins.push(plugin);
        }
        Ok(plugins)
    }

    fn fetch_and_build(
        &self,
        node: &PlanNode,
        out: &mut Out<'_>,
        deadline: Instant,
        created: &mut Vec<PathBuf>,
    ) -> Result<()> {
        let inner = &self.inner;
        let state = &inner.state;
        let id = &node.locked.id;
        let root = lockfile::code_root(state, &node.locked)?;
        let data = lockfile::data_path(state, &node.locked)?;
        let reused = root.exists();
        if !reused {
            if let Some(parent) = root.parent() {
                fs::create_dir_all(parent)?;
            }
            created.push(root.clone());
            out.progress(
                Some(id),
                format!("Fetching commit {}", &node.locked.commit_sha[..12]),
            )?;
            inner
                .fetcher
                .checkout(node.locked.fetched_from(), &node.locked.commit_sha, &root)
                .with_context(|| format!("Fetch {id}"))?;
        }
        let dir = lockfile::verified_plugin_dir(state, &node.locked)?;
        verify_tree(&dir)?;
        let manifest_path = contained_path(&dir, Path::new(lockfile::MANIFEST), false)?;
        let raw = fs::read_to_string(manifest_path).with_context(|| {
            format!("{id} has no {} at the approved commit", lockfile::MANIFEST)
        })?;
        if PluginManifest::sha256_of_raw(&raw) != node.locked.manifest_sha256 {
            bail!("The manifest of {id} changed after the plan was approved");
        }
        let manifest = PluginManifest::parse_toml(&raw)?;
        if manifest.version != node.locked.version
            || manifest.permissions.digest() != node.locked.permissions_digest
        {
            bail!("{id} no longer matches the approved plan");
        }
        if manifest.viewer_modules.len() != node.locked.viewer_module_digests.len() {
            bail!("{id} viewer modules no longer match the approved plan");
        }
        if manifest.has_host_worker() {
            let entry = &build::executable_entry(id, &manifest)?;
            contained_path(&dir, entry, true)?;
            if !reused {
                if let Some(asset) = &node.asset {
                    out.progress(Some(id), "Downloading the prebuilt release asset")?;
                    inner
                        .fetcher
                        .download_asset_in(&asset.url, &dir, entry, &asset.sha256)
                        .with_context(|| format!("Download the release asset of {id}"))?;
                    out.progress(Some(id), "Release asset digest verified")?;
                } else {
                    build::validate_packaging(manifest.runtime, &dir)?;
                    out.progress(Some(id), format!("Building: {}", node.locked.build_recipe))?;
                    let mut tick = |tick: Tick| out.tick(id, tick);
                    inner.builder.build(&mut BuildJob {
                        id,
                        manifest: &manifest,
                        dir: &dir,
                        deadline,
                        tick: &mut tick,
                    })?;
                }
            }
            if !contained_path(&dir, entry, true)?.is_file() {
                bail!(
                    "{id} has no runnable entry `{}` after {}",
                    entry.display(),
                    node.locked.build_recipe
                );
            }
        }
        for module in &manifest.viewer_modules {
            let expected_sha = node
                .locked
                .viewer_module_digests
                .get(&module.id)
                .with_context(|| {
                    format!(
                        "{id} viewer module `{}` is missing from the approved plan",
                        module.id
                    )
                })?;
            if module.sha256.as_deref() != Some(expected_sha.as_str()) {
                bail!(
                    "{id} viewer module `{}` digest changed after the plan was approved",
                    module.id
                );
            }
            if !reused {
                if let Some(url) = &module.url {
                    out.progress(
                        Some(id),
                        format!("Downloading viewer module `{}`", module.id),
                    )?;
                    inner
                        .fetcher
                        .download_viewer_module_in(
                            node.locked.fetched_from(),
                            url,
                            &dir,
                            Path::new(&module.path),
                            expected_sha,
                        )
                        .with_context(|| {
                            format!("Download viewer module `{}` of {id}", module.id)
                        })?;
                    out.progress(
                        Some(id),
                        format!("Viewer module `{}` digest verified", module.id),
                    )?;
                }
            }
        }
        if !manifest.viewer_modules.is_empty() {
            // Unconditionally verify on-disk `.wasm` artifacts even when `reused == true`
            // so tampered cached directories can never bypass SHA-256 or wasmparser gates.
            crate::viewer_modules::verify_locked_viewer_modules(
                &dir,
                id,
                &manifest,
                &node.locked.viewer_module_digests,
            )
            .with_context(|| format!("Verify viewer modules of {id}"))?;
        }
        if !data.exists() {
            created.push(data.clone());
            match &node.prior {
                Some(prior) if prior.data_dir.is_dir() => {
                    out.progress(Some(id), "Copying the previous version's data")?;
                    lockfile::copy_tree(&prior.data_dir, &data)?;
                }
                _ => fs::create_dir_all(&data)?,
            }
        }
        Ok(())
    }
}

fn discard(created: &[PathBuf]) {
    for dir in created.iter().rev() {
        let _ = fs::remove_dir_all(dir);
        if let Some(parent) = dir.parent() {
            let _ = fs::remove_dir(parent);
        }
    }
}

fn removed_ids(before: &PluginsLockfile, after: &PluginsLockfile) -> Vec<String> {
    before
        .plugins
        .iter()
        .filter(|entry| after.find(&entry.id).is_none())
        .map(|entry| entry.id.to_string())
        .collect()
}

/// Drops entries no root reaches.
fn prune_unreachable(plugins: &mut Vec<LockedPlugin>) {
    let mut reachable: BTreeSet<CanonicalPluginId> = plugins
        .iter()
        .filter(|entry| entry.root)
        .map(|entry| entry.id.clone())
        .collect();
    loop {
        let before = reachable.len();
        let next: Vec<_> = plugins
            .iter()
            .filter(|entry| reachable.contains(&entry.id))
            .flat_map(|entry| entry.dependencies.iter().cloned())
            .collect();
        reachable.extend(next);
        if reachable.len() == before {
            break;
        }
    }
    plugins.retain(|entry| reachable.contains(&entry.id));
}

pub(super) fn uninstall(
    inner: &Arc<Inner>,
    _lock: InstallLock,
    raw: &str,
) -> Result<PluginsListResponse, PkgError> {
    let id =
        CanonicalPluginId::parse(raw).map_err(|error| PkgError::BadRequest(error.to_string()))?;
    if let CanonicalPluginId::LocalPath(_) = &id {
        return Err(PkgError::BadRequest(
            "Local path plugins are registered with --path-plugin; stop passing it to remove one."
                .to_owned(),
        ));
    }
    let current = lockfile::load_current(&inner.state)?;
    inner.reconcile(&current)?;
    let Some(entry) = current.find(&id) else {
        return Err(if id.is_builtin() {
            PkgError::BadRequest(
                "Built-in plugins ship with the host and cannot be uninstalled.".to_owned(),
            )
        } else {
            PkgError::NotFound(format!("{id} is not installed."))
        });
    };
    let dependents = if id.is_builtin() {
        // Uninstalling an update of a built-in returns to its bundled copy;
        // only plugins that copy does not satisfy are in the way.
        builtin_revert_blockers(inner, &id)?
    } else {
        match inner.supervisor.preview(PluginPreviewRequest {
            op: PluginPreviewOp::Uninstall,
            plugin_ids: vec![id.to_string()],
            plan_id: None,
        }) {
            Ok(preview) => preview.blocked_by_dependents,
            Err(_) => current
                .plugins
                .iter()
                .filter(|other| other.id != id && other.dependencies.contains(&id))
                .map(|other| other.id.to_string())
                .collect(),
        }
    };
    if !dependents.is_empty() {
        return Err(PkgError::Conflict(format!(
            "Cannot uninstall {} because these installed plugins depend on it: {}.",
            entry.id,
            dependents.join(", ")
        )));
    }
    let mut plugins: Vec<_> = current
        .plugins
        .iter()
        .filter(|other| other.id != id)
        .cloned()
        .collect();
    prune_unreachable(&mut plugins);
    let next = PluginsLockfile {
        schema_version: LOCKFILE_SCHEMA_VERSION,
        generation: current.generation + 1,
        plugins,
    };
    let publication = lockfile::commit(&inner.state, &next)?;
    let (rollback_available, rollback_ids) = super::rollback_state(&inner.state);
    let list = inner.supervisor.apply(PluginChange {
        upserts: Vec::new(),
        removes: removed_ids(&current, &next),
        rollback_available,
        rollback_ids,
    })?;
    if let Err(error) = publication.collect_garbage(&inner.state) {
        eprintln!("Plugin cleanup skipped: {error:#}");
    }
    Ok(list)
}

/// Enabled plugins whose requirement on `id` its bundled copy does not meet.
fn builtin_revert_blockers(
    inner: &Arc<Inner>,
    id: &CanonicalPluginId,
) -> Result<Vec<String>, PkgError> {
    let key = id.to_string();
    let Some(bundled) = inner
        .supervisor
        .bundled_plugins()?
        .into_iter()
        .find(|plugin| &plugin.id == id)
    else {
        return Ok(Vec::new());
    };
    Ok(inner
        .supervisor
        .plugins()?
        .into_iter()
        .filter(|plugin| {
            plugin.enabled
                && plugin
                    .manifest
                    .dependencies
                    .get(&key)
                    .is_some_and(|spec| !spec.version.matches(&bundled.manifest.version))
        })
        .map(|plugin| plugin.id.to_string())
        .collect())
}

/// Whether `entry` runs: every installed plugin does, except an update of a
/// built-in that does not override the copy bundled with this host.
fn runs(entry: &LockedPlugin, bundled: &[Plugin]) -> bool {
    !entry.id.is_builtin()
        || bundled.iter().any(|plugin| {
            plugin.id == entry.id && crate::registry::overrides_bundled(entry, &plugin.manifest)
        })
}

pub(super) fn rollback(
    inner: &Arc<Inner>,
    _lock: InstallLock,
) -> Result<PluginsListResponse, PkgError> {
    let (current, previous) = lockfile::load_generations(&inner.state)?;
    inner.reconcile(&current)?;
    let previous = previous.ok_or_else(|| {
        PkgError::NotFound("There is no earlier plugin state to roll back to.".to_owned())
    })?;
    let bundled = inner.supervisor.bundled_plugins()?;
    let mut upserts = Vec::new();
    for entry in previous
        .plugins
        .iter()
        .filter(|entry| runs(entry, &bundled))
    {
        let unchanged = current
            .find(&entry.id)
            .is_some_and(|now| same_install(now, entry) && runs(now, &bundled));
        if unchanged {
            continue;
        }
        let config = read_config(&inner.state);
        let plugin = lockfile::plugin_from_lock(&inner.state, entry, &config).map_err(|error| {
            PkgError::Conflict(format!(
                "The earlier state of {} is no longer complete: {error:#}",
                entry.id
            ))
        })?;
        probe::probe(&plugin).map_err(|error| {
            PkgError::Conflict(format!(
                "{} {} did not start: {error:#}",
                entry.id, entry.version
            ))
        })?;
        upserts.push(plugin);
    }
    let next = PluginsLockfile {
        schema_version: LOCKFILE_SCHEMA_VERSION,
        generation: current.generation + 1,
        plugins: previous.plugins.clone(),
    };
    // A built-in whose earlier entry does not run goes back to its bundled copy.
    let mut removes = removed_ids(&current, &next);
    removes.extend(
        next.plugins
            .iter()
            .filter(|entry| !runs(entry, &bundled) && current.find(&entry.id).is_some())
            .map(|entry| entry.id.to_string()),
    );
    let committed = Arc::new(AtomicBool::new(false));
    let (list, publication) = publish_probed(
        inner,
        &mut upserts,
        &removes,
        &next,
        None,
        0,
        &committed,
        |_| Ok(()),
    )
    .map_err(PublishError::into_pkg_error)?;
    if let Err(error) = publication.collect_garbage(&inner.state) {
        eprintln!("Plugin cleanup skipped: {error:#}");
    }
    Ok(list)
}

enum PublishError {
    Conflict(anyhow::Error),
    Internal(anyhow::Error),
}

impl PublishError {
    fn into_anyhow(self) -> anyhow::Error {
        match self {
            Self::Conflict(error) | Self::Internal(error) => error,
        }
    }

    fn into_pkg_error(self) -> PkgError {
        match self {
            Self::Conflict(error) => PkgError::Conflict(format!("{error:#}")),
            Self::Internal(error) => PkgError::from(error),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn publish_probed(
    inner: &Inner,
    plugins: &mut [Plugin],
    removes: &[String],
    next: &PluginsLockfile,
    deadline: Option<Instant>,
    timeout_secs: u64,
    committed: &Arc<AtomicBool>,
    mut on_reprobe: impl FnMut(&Plugin) -> Result<()>,
) -> std::result::Result<(PluginsListResponse, lockfile::Publication), PublishError> {
    for _ in 0..MAX_CONFIG_RETRIES {
        if deadline.is_some_and(|limit| Instant::now() >= limit) {
            return Err(PublishError::Internal(anyhow::anyhow!(
                "The install ran longer than {timeout_secs} seconds and was stopped"
            )));
        }
        let state = inner.state.clone();
        let lock_next = next.clone();
        let flag = Arc::clone(committed);
        let change = PluginChange {
            upserts: plugins.to_vec(),
            removes: removes.to_vec(),
            rollback_available: false,
            rollback_ids: BTreeSet::new(),
        };
        let outcome = inner
            .supervisor
            .publish_change(change, move || {
                let publication = lockfile::commit(&state, &lock_next)?;
                flag.store(true, Ordering::Release);
                let (rollback_available, rollback_ids) = super::rollback_state(&state);
                Ok((publication, rollback_available, rollback_ids))
            })
            .map_err(PublishError::Internal)?;
        match outcome {
            PublishOutcome::Applied {
                plugins,
                publication,
            } => return Ok((plugins, publication)),
            PublishOutcome::ConfigChanged(current) => {
                for plugin in plugins.iter_mut() {
                    let live = current.settings_for(&plugin.id);
                    if live != plugin.settings {
                        plugin.settings = live;
                        plugin.enabled = current.is_enabled(&plugin.id, &plugin.manifest);
                        on_reprobe(plugin).map_err(PublishError::Internal)?;
                        probe::probe(plugin)
                            .with_context(|| {
                                format!("{} {} did not start", plugin.id, plugin.manifest.version)
                            })
                            .map_err(PublishError::Conflict)?;
                    }
                }
            }
        }
    }
    Err(PublishError::Conflict(anyhow::anyhow!(
        "Plugin settings kept changing while switching versions; try again"
    )))
}

fn same_install(left: &LockedPlugin, right: &LockedPlugin) -> bool {
    left.version == right.version
        && left.install_dir == right.install_dir
        && left.manifest_sha256 == right.manifest_sha256
        && left.alias == right.alias
        && left.commit_sha == right.commit_sha
        && left.viewer_module_digests == right.viewer_module_digests
}

/// What the proposed package set does to the layouts and controls saved
/// arrangements depend on.
pub(super) fn preview_change(
    inner: &Arc<Inner>,
    current: &PluginsLockfile,
    next: &[LockedPlugin],
    planned: &[PlanNode],
) -> Result<PluginPreviewResponse, PkgError> {
    let mut response = inner.supervisor.preview_locked(
        PluginPreviewRequest {
            op: PluginPreviewOp::Enable,
            plugin_ids: Vec::new(),
            plan_id: None,
        },
        current,
    )?;
    // Compare what runs before and after: an update of a built-in runs only
    // while it overrides the bundled copy, which runs on the other side.
    let bundled = inner.supervisor.bundled_plugins()?;
    let copy_of = |id: &CanonicalPluginId| bundled.iter().find(|plugin| &plugin.id == id);
    let before: Vec<&LockedPlugin> = current
        .plugins
        .iter()
        .filter(|entry| runs(entry, &bundled))
        .collect();
    let after: Vec<&LockedPlugin> = next.iter().filter(|entry| runs(entry, &bundled)).collect();
    let kept = |entry: &LockedPlugin, side: &[&LockedPlugin]| {
        side.iter()
            .any(|other| other.id == entry.id && same_install(other, entry))
    };
    let on = |id: &CanonicalPluginId, side: &[&LockedPlugin]| side.iter().any(|e| &e.id == id);
    let registration = |plugin: &Plugin| {
        (
            plugin.id.clone(),
            plugin.alias.clone(),
            plugin.manifest.clone(),
        )
    };
    let mut leaving = Vec::new();
    let mut arriving = Vec::new();
    for entry in before.iter().filter(|entry| !kept(entry, &after)) {
        let manifest = lockfile::load_manifest(&inner.state, entry)?;
        leaving.push((entry.id.clone(), entry.alias.clone(), manifest));
        if let Some(copy) = copy_of(&entry.id).filter(|_| !on(&entry.id, &after)) {
            arriving.push(registration(copy));
        }
    }
    for entry in after.iter().filter(|entry| !kept(entry, &before)) {
        let manifest = match planned
            .iter()
            .find(|node| node.locked.id == entry.id && node.fetch)
        {
            Some(node) => node.manifest.clone(),
            None => lockfile::load_manifest(&inner.state, entry)
                .map_err(|error| PkgError::Conflict(error.to_string()))?,
        };
        arriving.push((entry.id.clone(), entry.alias.clone(), manifest));
        if let Some(copy) = copy_of(&entry.id).filter(|_| !on(&entry.id, &before)) {
            leaving.push(registration(copy));
        }
    }
    let config = read_config(&inner.state);
    for (id, alias, manifest) in &leaving {
        let prefix = format!("{alias}::");
        response
            .proposed_layout_ids
            .retain(|layout| !layout.starts_with(&prefix));
        response
            .proposed_view_controls
            .retain(|layout, _| !layout.starts_with(&prefix));
        if !manifest.sources.is_empty() {
            response.item_key_scheme_changes.push(id.to_string());
        }
    }
    for (id, alias, manifest) in &arriving {
        if config.is_enabled(id, manifest) {
            for layout in &manifest.layouts {
                let layout = format!("{alias}::{}", layout.id);
                response.changed_layout_ids.push(layout.clone());
                response.proposed_layout_ids.push(layout);
            }
        }
        if !manifest.sources.is_empty() {
            response.item_key_scheme_changes.push(id.to_string());
        }
    }
    if !leaving.is_empty() {
        let mut ids: Vec<String> = leaving.iter().map(|(id, ..)| id.to_string()).collect();
        ids.sort();
        ids.dedup();
        response.affected_dependents = inner
            .supervisor
            .preview_locked(
                PluginPreviewRequest {
                    op: PluginPreviewOp::Disable,
                    plugin_ids: ids,
                    plan_id: None,
                },
                current,
            )?
            .affected_dependents;
    }
    response.item_key_scheme_changes.sort();
    response.item_key_scheme_changes.dedup();
    Ok(response)
}
