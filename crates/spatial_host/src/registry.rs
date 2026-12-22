use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use spatial_api::{
    ControlPanel, ControlValues, PluginPreviewOp, PluginPreviewRequest, PluginPreviewResponse,
    PluginRole, PluginRuntimeKind, PluginStatus, PluginSummary, PluginsListResponse,
    ViewerModuleSummary,
};
use spatial_plugin_protocol::{
    CanonicalPluginId, HttpMethod, LockedPlugin, PluginAlias, PluginManifest, PluginsConfig,
    PluginsLockfile,
};

use crate::core_builtin::{COLUMNS, GRID, LOCAL_FS, PROBE, SPACING};

const MANIFEST: &str = "spatial-plugin.toml";

#[derive(Debug, Clone)]
pub struct Plugin {
    pub id: CanonicalPluginId,
    pub alias: PluginAlias,
    pub dir: PathBuf,
    pub data_dir: PathBuf,
    pub manifest: PluginManifest,
    pub enabled: bool,
    pub settings: ControlValues,
    pub config_rev: u64,
    pub worker_gen: u64,
    pub status: PluginStatus,
    pub message: Option<String>,
    /// Set once the live worker has missed several health checks in a row
    /// (the supervisor's `MAX_MISSED_CHECKS`), and shown in place of `message`
    /// until it answers one or stops.
    pub missed_health: Option<MissedHealth>,
}

/// Health checks that a live worker missed in a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissedHealth {
    pub checks: u32,
    /// When the worker missed the last one.
    pub last: SystemTime,
}

impl fmt::Display for MissedHealth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Not responding: missed {} health checks in a row, last at {} UTC",
            self.checks,
            utc_clock_time(self.last)
        )
    }
}

/// `at` as `HH:MM:SS` in UTC.
fn utc_clock_time(at: SystemTime) -> String {
    let seconds = at
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs())
        % 86_400;
    format!(
        "{:02}:{:02}:{:02}",
        seconds / 3600,
        seconds / 60 % 60,
        seconds % 60
    )
}

impl Plugin {
    /// What the plugin's status says: a run of missed health checks, or else
    /// the status message.
    pub fn status_message(&self) -> Option<String> {
        match &self.missed_health {
            Some(missed) => Some(missed.to_string()),
            None => self.message.clone(),
        }
    }

    pub fn layout_id(&self, local: &str) -> String {
        format!("{}::{local}", self.alias)
    }
}

/// A set of installed-plugin changes the supervisor applies together.
pub struct PluginChange {
    /// Plugins to add, or whose installed version to replace.
    pub upserts: Vec<Plugin>,
    /// Canonical ids to remove.
    pub removes: Vec<String>,
    pub rollback_available: bool,
    /// Plugins a rollback would change.
    pub rollback_ids: BTreeSet<String>,
}

/// Whether an installed update of a built-in plugin runs instead of its
/// bundled copy: only when it came from the repository the bundled copy
/// declares as its `update_source`, and only while it is newer, so a host
/// upgrade that bundles a newer version is never downgraded by an older
/// installed update.
pub(crate) fn overrides_bundled(entry: &LockedPlugin, bundled: &PluginManifest) -> bool {
    entry.version > bundled.version
        && bundled
            .update_source_id()
            .is_some_and(|source| entry.source.as_ref() == Some(&source))
}

#[derive(Clone)]
pub struct Registry {
    pub plugins: BTreeMap<String, Plugin>,
    /// The bundled copies of `builtin:` plugins, kept while an installed
    /// update runs in their place.
    bundled: BTreeMap<String, Plugin>,
    config: PluginsConfig,
    path: PathBuf,
    pub view_controls: BTreeMap<String, Vec<String>>,
    pub viewer_module_summaries: BTreeMap<String, Vec<ViewerModuleSummary>>,
    pub dynamic_config_panels: BTreeMap<String, ControlPanel>,
    rollback_available: bool,
    rollback_ids: BTreeSet<String>,
}

impl Registry {
    pub fn load(state_dir: &Path, bundled: Option<&Path>, paths: &[PathBuf]) -> Result<Self> {
        fs::create_dir_all(state_dir)?;
        let config_lock = crate::pkgmgr::lock::ConfigLock::acquire(state_dir)?;
        let path = state_dir.join("plugins.toml");
        let (config, existed) = match fs::read_to_string(&path) {
            Ok(text) => (
                toml::from_str(&text).with_context(|| format!("Parse {}", path.display()))?,
                true,
            ),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                (PluginsConfig::default(), false)
            }
            Err(error) => return Err(error.into()),
        };
        let initial_config = config.clone();
        let mut registry = Self {
            plugins: BTreeMap::new(),
            bundled: BTreeMap::new(),
            config,
            path,
            view_controls: BTreeMap::new(),
            viewer_module_summaries: BTreeMap::new(),
            dynamic_config_panels: BTreeMap::new(),
            rollback_available: false,
            rollback_ids: BTreeSet::new(),
        };
        let mut dirs = Vec::new();
        if let Some(bundled) = bundled {
            if bundled.join(MANIFEST).is_file() {
                dirs.push((true, bundled.to_path_buf()));
            } else {
                dirs.extend(
                    fs::read_dir(bundled)?
                        .filter_map(Result::ok)
                        .map(|entry| (true, entry.path()))
                        .filter(|(_, path)| path.join(MANIFEST).is_file()),
                );
            }
        }
        dirs.sort();
        dirs.extend(paths.iter().map(|path| (false, path.clone())));
        for (builtin, dir) in dirs {
            let dir = dir
                .canonicalize()
                .with_context(|| format!("Resolve plugin {}", dir.display()))?;
            let raw = fs::read_to_string(dir.join(MANIFEST))
                .with_context(|| format!("Read manifest in {}", dir.display()))?;
            let manifest = PluginManifest::parse_toml(&raw)
                .with_context(|| format!("Parse manifest in {}", dir.display()))?;
            let id = if builtin {
                CanonicalPluginId::builtin(&manifest.id)?
            } else {
                CanonicalPluginId::local_path(&dir)?
            };
            let key = id.to_string();
            if registry.plugins.contains_key(&key) {
                bail!("Duplicate plugin {id}")
            }
            let alias = registry
                .config
                .aliases
                .get(&key)
                .cloned()
                .unwrap_or_else(|| {
                    let preferred = manifest.id.rsplit([':', '/']).next().unwrap_or_default();
                    PluginAlias::assign(preferred, &id, |candidate| {
                        registry
                            .config
                            .aliases
                            .values()
                            .any(|alias| alias.as_str() == candidate)
                    })
                });
            if registry
                .plugins
                .values()
                .any(|plugin| plugin.alias == alias)
            {
                bail!("Duplicate configured plugin alias {alias}");
            }
            registry.config.aliases.insert(key.clone(), alias.clone());
            let data_dir = state_dir.join("plugins").join(id.short_hash());
            fs::create_dir_all(data_dir.join("cache"))?;
            let enabled = registry.config.is_enabled(&id, &manifest);
            let settings = registry.config.settings_for(&id);
            let plugin = Plugin {
                id,
                alias,
                dir,
                data_dir,
                manifest,
                enabled,
                settings,
                config_rev: 1,
                worker_gen: 0,
                status: if enabled {
                    PluginStatus::Starting
                } else {
                    PluginStatus::Disabled
                },
                message: None,
                missed_health: None,
            };
            if builtin {
                registry.bundled.insert(key.clone(), plugin.clone());
            }
            registry.plugins.insert(key, plugin);
        }
        registry.load_installed(state_dir)?;
        if !existed || registry.config != initial_config {
            registry.save(&registry.config)?;
        }
        registry.disable_unsatisfied(&config_lock)?;
        (registry.rollback_available, registry.rollback_ids) =
            crate::pkgmgr::rollback_state(state_dir);
        Ok(registry)
    }

    /// Whether `entry` runs: every installed plugin does, except an update of
    /// a built-in that does not override its bundled copy.
    fn runs(&self, entry: &LockedPlugin) -> bool {
        !entry.id.is_builtin()
            || self
                .bundled
                .get(&entry.id.to_string())
                .is_some_and(|bundled| overrides_bundled(entry, &bundled.manifest))
    }

    /// Whether `id` runs as the copy bundled with the host.
    pub fn origin(&self, id: &str) -> crate::transport::Origin {
        let bundled = self.bundled.get(id).is_some_and(|bundled| {
            self.plugins
                .get(id)
                .is_some_and(|plugin| plugin.dir == bundled.dir)
        });
        if bundled {
            crate::transport::Origin::Bundled
        } else {
            crate::transport::Origin::Installed
        }
    }

    /// Whether an installed update runs in place of the bundled copy of `id`.
    fn overridden(&self, id: &str) -> bool {
        self.bundled.get(id).is_some_and(|bundled| {
            self.plugins
                .get(id)
                .is_some_and(|plugin| plugin.dir != bundled.dir)
        })
    }

    /// The bundled copies of the `builtin:` plugins.
    pub fn bundled(&self) -> impl Iterator<Item = &Plugin> {
        self.bundled.values()
    }

    /// Registers the plugins the lockfile pins; an update of a built-in
    /// replaces its bundled copy. One that cannot be loaded is reported and
    /// left out rather than failing the whole host.
    fn load_installed(&mut self, state_dir: &Path) -> Result<()> {
        let lockfile = crate::pkgmgr::lockfile::load_current(state_dir)?;
        for entry in &lockfile.plugins {
            let key = entry.id.to_string();
            if !self.runs(entry) {
                eprintln!(
                    "Keeping the bundled {} instead of its installed {} update",
                    entry.id, entry.version
                );
                continue;
            }
            if !entry.id.is_builtin() && self.plugins.contains_key(&key) {
                bail!("Duplicate plugin {}", entry.id)
            }
            let plugin =
                match crate::pkgmgr::lockfile::plugin_from_lock(state_dir, entry, &self.config) {
                    Ok(plugin) => plugin,
                    Err(error) => {
                        eprintln!("Skipping installed plugin {}: {error:#}", entry.id);
                        continue;
                    }
                };
            if self
                .plugins
                .iter()
                .any(|(other_key, other)| *other_key != key && other.alias == plugin.alias)
            {
                bail!("Duplicate configured plugin alias {}", plugin.alias);
            }
            self.config
                .aliases
                .insert(key.clone(), plugin.alias.clone());
            fs::create_dir_all(&plugin.data_dir)?;
            self.plugins.insert(key, plugin);
        }
        Ok(())
    }

    /// Disables installed plugins whose dependency on a bundled plugin the
    /// bundled version no longer satisfies, and says why on each.
    fn disable_unsatisfied(&mut self, config_lock: &crate::pkgmgr::lock::ConfigLock) -> Result<()> {
        let mut reasons: BTreeMap<String, String> = BTreeMap::new();
        for (id, plugin) in &self.plugins {
            if plugin.id.is_builtin() || !plugin.enabled {
                continue;
            }
            for (key, spec) in &plugin.manifest.dependencies {
                let Ok(dependency) = CanonicalPluginId::parse(key) else {
                    continue;
                };
                if !dependency.is_builtin() {
                    continue;
                }
                let reason = match self.plugins.get(key) {
                    None => Some(format!(
                        "Disabled: requires {key}, which this host does not bundle"
                    )),
                    Some(bundled) if !spec.version.matches(&bundled.manifest.version) => {
                        Some(format!(
                            "Disabled: requires {key} {} but {} is bundled",
                            spec.version, bundled.manifest.version
                        ))
                    }
                    Some(_) => None,
                };
                if let Some(reason) = reason {
                    reasons.insert(id.clone(), reason);
                    break;
                }
            }
        }
        for (id, reason) in reasons {
            let affected = self.enabled_locked(&id, false, true, config_lock)?;
            for dependent in affected.iter().filter(|dependent| **dependent != id) {
                let plugin = self.plugins.get_mut(dependent).expect("affected plugin");
                plugin.status = PluginStatus::Error;
                plugin.message = Some(format!("Disabled: {id} is disabled"));
            }
            let plugin = self.plugins.get_mut(&id).expect("unsatisfied plugin");
            plugin.status = PluginStatus::Error;
            plugin.message = Some(reason);
        }
        Ok(())
    }

    pub fn installed_change(
        &self,
        lock: &PluginsLockfile,
        rollback_available: bool,
        rollback_ids: BTreeSet<String>,
    ) -> Result<PluginChange> {
        let state = self.path.parent().expect("config parent");
        let config = crate::pkgmgr::read_config(state);
        let mut upserts = Vec::new();
        for entry in lock.plugins.iter().filter(|entry| self.runs(entry)) {
            let plugin = crate::pkgmgr::lockfile::plugin_from_lock(state, entry, &config)?;
            let unchanged = self.plugins.get(&entry.id.to_string()).is_some_and(|old| {
                old.dir == plugin.dir
                    && old.data_dir == plugin.data_dir
                    && old.alias == plugin.alias
                    && old.manifest == plugin.manifest
                    && old.enabled == plugin.enabled
                    && old.settings == plugin.settings
            });
            if !unchanged {
                upserts.push(plugin);
            }
        }
        let removes = self
            .plugins
            .iter()
            .filter(|(key, plugin)| match plugin.id {
                CanonicalPluginId::GitHub { .. } => lock.find(&plugin.id).is_none(),
                CanonicalPluginId::Builtin(_) => {
                    self.overridden(key) && !lock.find(&plugin.id).is_some_and(|e| self.runs(e))
                }
                CanonicalPluginId::LocalPath(_) => false,
            })
            .map(|(key, _)| key.clone())
            .collect();
        Ok(PluginChange {
            upserts,
            removes,
            rollback_available,
            rollback_ids,
        })
    }

    pub fn preview_locked(
        &self,
        request: PluginPreviewRequest,
        lock: &PluginsLockfile,
    ) -> Result<PluginPreviewResponse> {
        let mut change = self.installed_change(lock, false, BTreeSet::new())?;
        self.restore_bundled(&mut change);
        let mut snapshot = self.clone();
        snapshot.apply_plugins(&change);
        snapshot.preview(request)
    }

    /// State directory holding `plugins.toml`, lockfiles, and advisory locks.
    pub fn state_dir(&self) -> &Path {
        self.path.parent().expect("config parent")
    }

    /// Reads and parses the latest `plugins.toml` snapshot from disk, returning
    /// an empty config only when the file does not exist yet.
    pub fn read_live_config(&self) -> Result<PluginsConfig> {
        match fs::read_to_string(&self.path) {
            Ok(text) => {
                toml::from_str(&text).with_context(|| format!("Parse {}", self.path.display()))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                Ok(PluginsConfig::default())
            }
            Err(error) => Err(error).with_context(|| format!("Read {}", self.path.display())),
        }
    }

    /// Turns the removal of an installed update of a built-in into a return
    /// to its bundled copy, which is never removed.
    pub fn restore_bundled(&self, change: &mut PluginChange) {
        let upserts = &mut change.upserts;
        change.removes.retain(|id| {
            let Some(bundled) = self.bundled.get(id) else {
                return true;
            };
            let running = self
                .plugins
                .get(id)
                .is_some_and(|plugin| plugin.dir == bundled.dir);
            if !running && !upserts.iter().any(|plugin| plugin.id == bundled.id) {
                let mut plugin = bundled.clone();
                plugin.enabled = self.config.is_enabled(&plugin.id, &plugin.manifest);
                plugin.settings = self.config.settings_for(&plugin.id);
                plugin.status = if plugin.enabled {
                    PluginStatus::Starting
                } else {
                    PluginStatus::Disabled
                };
                plugin.message = None;
                upserts.push(plugin);
            }
            false
        });
    }

    /// Applies installs, replacements and removals using a validated configuration snapshot.
    pub fn apply(&mut self, change: &mut PluginChange, current: PluginsConfig) -> Result<()> {
        let mut config = current.clone();
        for plugin in &mut change.upserts {
            plugin.enabled = current.is_enabled(&plugin.id, &plugin.manifest);
            plugin.settings = current.settings_for(&plugin.id);
            plugin.status = if plugin.enabled {
                PluginStatus::Starting
            } else {
                PluginStatus::Disabled
            };
            config
                .aliases
                .insert(plugin.id.to_string(), plugin.alias.clone());
        }
        if config.aliases != current.aliases {
            self.save(&config)?;
        }
        self.config = config;
        self.apply_plugins(change);
        Ok(())
    }

    fn apply_plugins(&mut self, change: &PluginChange) {
        for id in &change.removes {
            if let Some(plugin) = self.plugins.remove(id) {
                self.view_controls
                    .retain(|layout, _| !layout.starts_with(&format!("{}::", plugin.alias)));
                self.viewer_module_summaries.remove(id);
                self.dynamic_config_panels.remove(id);
            }
        }
        for plugin in &change.upserts {
            let key = plugin.id.to_string();
            let mut plugin = plugin.clone();
            if let Some(existing) = self.plugins.get(&key) {
                self.view_controls
                    .retain(|layout, _| !layout.starts_with(&format!("{}::", existing.alias)));
                plugin.config_rev = existing.config_rev + 1;
                plugin.worker_gen = existing.worker_gen;
            }
            self.viewer_module_summaries.remove(&key);
            self.dynamic_config_panels.remove(&key);
            self.plugins.insert(key, plugin);
        }
        self.rollback_available = change.rollback_available;
        self.rollback_ids = change.rollback_ids.clone();
    }

    fn save(&self, config: &PluginsConfig) -> Result<()> {
        let parent = self.path.parent().expect("config parent");
        let mut file = tempfile::NamedTempFile::new_in(parent)?;
        file.write_all(toml::to_string_pretty(config)?.as_bytes())?;
        file.as_file().sync_all()?;
        file.persist(&self.path)?;
        Ok(())
    }

    pub fn dependents(&self, ids: &[String]) -> BTreeSet<String> {
        let mut all: BTreeSet<_> = ids.iter().cloned().collect();
        loop {
            let found: Vec<_> = self
                .plugins
                .iter()
                .filter_map(|(id, plugin)| {
                    (!all.contains(id)
                        && plugin
                            .manifest
                            .dependencies
                            .keys()
                            .any(|dependency| all.contains(dependency)))
                    .then_some(id.clone())
                })
                .collect();
            if found.is_empty() {
                break;
            }
            all.extend(found);
        }
        for id in ids {
            all.remove(id);
        }
        all
    }

    pub fn dependency_error(&self, plugin: &Plugin) -> Option<String> {
        plugin
            .manifest
            .dependencies
            .iter()
            .find_map(|(id, spec)| match self.plugins.get(id) {
                Some(dependency)
                    if dependency.enabled && spec.version.matches(&dependency.manifest.version) =>
                {
                    None
                }
                _ => Some(format!("Requires enabled {id} {}", spec.version)),
            })
    }

    pub fn enabled(&mut self, id: &str, enabled: bool, cascade: bool) -> Result<Vec<String>> {
        let config_lock = crate::pkgmgr::lock::ConfigLock::acquire(self.state_dir())?;
        self.enabled_locked(id, enabled, cascade, &config_lock)
    }

    fn enabled_locked(
        &mut self,
        id: &str,
        enabled: bool,
        cascade: bool,
        _config_lock: &crate::pkgmgr::lock::ConfigLock,
    ) -> Result<Vec<String>> {
        let plugin = self
            .plugins
            .get(id)
            .with_context(|| format!("Unknown plugin {id}"))?;
        let mut affected = vec![id.to_owned()];
        if enabled {
            if let Some(error) = self.dependency_error(plugin) {
                bail!("{error}")
            }
        } else {
            let dependents: Vec<_> = self
                .dependents(&affected)
                .into_iter()
                .filter(|id| self.plugins[id].enabled)
                .collect();
            if !cascade && !dependents.is_empty() {
                bail!("Enabled dependents: {}", dependents.join(", "));
            }
            affected.extend(dependents);
        }
        let mut config = self.read_live_config()?;
        for id in &affected {
            config.set_enabled(&self.plugins[id].id, enabled);
        }
        self.save(&config)?;
        self.config = config;
        for id in &affected {
            let plugin = self.plugins.get_mut(id).expect("affected plugin");
            if plugin.enabled != enabled {
                plugin.enabled = enabled;
                plugin.status = if enabled {
                    PluginStatus::Starting
                } else {
                    PluginStatus::Disabled
                };
                plugin.message = None;
            }
        }
        Ok(affected)
    }

    /// The page of settings that plugin `id` shows for `settings`.
    fn config_panel(&self, id: &str, settings: &ControlValues) -> Option<ControlPanel> {
        self.dynamic_config_panels
            .get(id)
            .cloned()
            .or_else(|| builtin_config_panel(id, settings))
    }

    /// Saves `values` as the settings of plugin `id`. A stored setting that
    /// its page does not show stays unless `values` has it: a client that knows
    /// only the page cannot send it back.
    pub fn set_config(&mut self, id: &str, mut values: ControlValues) -> Result<()> {
        if !self.plugins.contains_key(id) {
            bail!("Unknown plugin {id}");
        }
        let _config_lock = crate::pkgmgr::lock::ConfigLock::acquire(self.state_dir())?;
        let mut config = self.read_live_config()?;
        let entry = config.plugins.entry(id.to_owned()).or_default();
        let page = self.config_panel(id, &entry.settings);
        let shown: BTreeSet<_> = page
            .iter()
            .flat_map(ControlPanel::walk)
            // An info line can bear the name of a setting it only tells about.
            .filter(|(widget, _)| widget.value().is_some())
            .map(|(widget, _)| widget.id())
            .collect();
        for (setting, value) in std::mem::take(&mut entry.settings) {
            if !shown.contains(setting.as_str()) {
                values.entry(setting).or_insert(value);
            }
        }
        entry.settings = values.clone();
        self.save(&config)?;
        self.config = config;
        let plugin = self.plugins.get_mut(id).expect("checked plugin");
        plugin.config_rev += 1;
        plugin.settings = values;
        Ok(())
    }

    pub fn http_route(&self, method: HttpMethod, path: &str) -> Option<String> {
        self.plugins
            .iter()
            .filter(|(_, plugin)| plugin.enabled)
            .flat_map(|(id, plugin)| {
                plugin
                    .manifest
                    .http_routes
                    .iter()
                    .map(move |route| (id, route))
            })
            .filter(|(_, route)| route.matches(method, path))
            .min_by(|(a_id, a), (b_id, b)| b.prefix.len().cmp(&a.prefix.len()).then(a_id.cmp(b_id)))
            .map(|(id, _)| id.clone())
    }

    pub fn list(&self) -> PluginsListResponse {
        let mut plugins = vec![
            builtin(LOCAL_FS, "Local folder", PluginRole::Source),
            builtin(PROBE, "File metadata", PluginRole::Enricher),
            builtin(GRID, "Grid", PluginRole::Layout),
        ];
        plugins.extend(self.plugins.iter().map(|(id, plugin)| {
            PluginSummary {
                id: id.clone(),
                alias: plugin.alias.to_string(),
                name: plugin.manifest.name.clone(),
                version: plugin.manifest.version.to_string(),
                description: plugin.manifest.description.clone(),
                runtime: plugin.manifest.runtime,
                roles: plugin.manifest.roles(),
                enabled: plugin.enabled,
                builtin: plugin.id.is_builtin(),
                status: plugin.status,
                status_message: plugin.status_message(),
                not_responding: plugin.missed_health.is_some(),
                dependencies: plugin.manifest.dependencies.keys().cloned().collect(),
                dependents: self
                    .dependents(std::slice::from_ref(id))
                    .into_iter()
                    .collect(),
                permissions: plugin.manifest.permissions.display_lines(),
                os_trusted: plugin.manifest.os_trusted(),
                config_panel: self.config_panel(id, &plugin.settings),
                can_rollback: self.rollback_available && self.rollback_ids.contains(id),
                updatable: match &plugin.id {
                    CanonicalPluginId::GitHub { .. } => true,
                    CanonicalPluginId::Builtin(_) => {
                        self.overridden(id)
                            || self.bundled.get(id).is_some_and(|bundled| {
                                bundled.manifest.update_source_id().is_some()
                            })
                    }
                    CanonicalPluginId::LocalPath(_) => false,
                },
                bundled_override: self.overridden(id),
                viewer_modules: self
                    .viewer_module_summaries
                    .get(id)
                    .cloned()
                    .unwrap_or_else(|| default_viewer_module_summaries(plugin)),
            }
        }));
        PluginsListResponse {
            plugins,
            rollback_available: self.rollback_available,
        }
    }

    pub fn preview(&self, request: PluginPreviewRequest) -> Result<PluginPreviewResponse> {
        for id in &request.plugin_ids {
            if !self.plugins.contains_key(id) {
                bail!("Unknown or non-removable plugin {id}")
            }
        }
        if request.op == PluginPreviewOp::Uninstall {
            for id in &request.plugin_ids {
                if self.plugins[id].id.is_builtin() && !self.overridden(id) {
                    bail!("Built-in plugin {id} cannot be uninstalled")
                }
            }
        }
        // Uninstalling updates of built-ins returns them to their bundled copies.
        let reverting = request.op == PluginPreviewOp::Uninstall
            && !request.plugin_ids.is_empty()
            && request
                .plugin_ids
                .iter()
                .all(|id| self.bundled.contains_key(id));
        let dependents = self.dependents(&request.plugin_ids);
        let disabling = !reverting
            && matches!(
                request.op,
                PluginPreviewOp::Disable | PluginPreviewOp::Uninstall
            );
        let enabling = request.op == PluginPreviewOp::Enable;
        let blocked: Vec<_> = if reverting {
            self.plugins
                .iter()
                .filter(|(_, plugin)| {
                    plugin.enabled
                        && request.plugin_ids.iter().any(|id| {
                            plugin.manifest.dependencies.get(id).is_some_and(|spec| {
                                !spec.version.matches(&self.bundled[id].manifest.version)
                            })
                        })
                })
                .map(|(id, _)| id.clone())
                .collect()
        } else {
            dependents
                .iter()
                .filter(|id| {
                    disabling
                        && (request.op == PluginPreviewOp::Uninstall || self.plugins[*id].enabled)
                })
                .cloned()
                .collect()
        };
        let mut response = PluginPreviewResponse {
            proposed_layout_ids: vec![GRID.into()],
            proposed_view_controls: BTreeMap::from([(
                GRID.into(),
                vec![SPACING.into(), COLUMNS.into()],
            )]),
            affected_dependents: dependents.iter().cloned().collect(),
            blocked_by_dependents: blocked,
            ..Default::default()
        };
        for (id, plugin) in &self.plugins {
            let selected = request.plugin_ids.contains(id);
            let will_enable = (plugin.enabled || (enabling && selected))
                && !(disabling && (selected || dependents.contains(id)));
            let manifest = match self.bundled.get(id) {
                Some(bundled) if reverting && selected => &bundled.manifest,
                _ => &plugin.manifest,
            };
            if will_enable {
                response.proposed_layout_ids.extend(
                    manifest
                        .layouts
                        .iter()
                        .map(|layout| plugin.layout_id(&layout.id)),
                );
            }
            if will_enable != plugin.enabled && !plugin.manifest.sources.is_empty() {
                response.item_key_scheme_changes.push(id.clone());
            }
        }
        for layout in &response.proposed_layout_ids {
            if let Some(controls) = self.view_controls.get(layout) {
                response
                    .proposed_view_controls
                    .insert(layout.clone(), controls.clone());
            }
        }
        Ok(response)
    }
}

fn default_viewer_module_summaries(plugin: &Plugin) -> Vec<ViewerModuleSummary> {
    plugin
        .manifest
        .viewer_modules
        .iter()
        .map(|decl| ViewerModuleSummary {
            id: decl.id.clone(),
            label: if decl.label.trim().is_empty() {
                decl.id.clone()
            } else {
                decl.label.clone()
            },
            surfaces: decl.surfaces.clone(),
            error: None,
        })
        .collect()
}

fn builtin_config_panel(id: &str, settings: &ControlValues) -> Option<spatial_api::ControlPanel> {
    match id {
        "builtin:embeddings" => Some(spatial_plugin_embeddings::config_panel(settings)),
        "builtin:url-catalog" => Some(spatial_plugin_url_catalog::config_panel(settings)),
        _ => None,
    }
}

fn builtin(id: &str, name: &str, role: PluginRole) -> PluginSummary {
    PluginSummary {
        id: id.into(),
        alias: id.into(),
        name: name.into(),
        version: env!("CARGO_PKG_VERSION").into(),
        description: String::new(),
        runtime: PluginRuntimeKind::Rust,
        roles: vec![role],
        enabled: true,
        builtin: true,
        status: PluginStatus::Running,
        status_message: None,
        not_responding: false,
        dependencies: Vec::new(),
        dependents: Vec::new(),
        permissions: Vec::new(),
        os_trusted: true,
        config_panel: None,
        can_rollback: false,
        updatable: false,
        bundled_override: false,
        viewer_modules: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_api::ControlValue;
    use std::time::Duration;

    #[test]
    fn missed_health_checks_name_the_time_of_the_last_miss() {
        let last = UNIX_EPOCH + Duration::from_secs(3 * 86_400 + 3600 + 2 * 60 + 3);
        let missed = MissedHealth { checks: 4, last };
        assert_eq!(
            missed.to_string(),
            "Not responding: missed 4 health checks in a row, last at 01:02:03 UTC"
        );
        assert_eq!(utc_clock_time(UNIX_EPOCH), "00:00:00");
    }

    #[test]
    fn saving_a_plugins_page_keeps_the_settings_it_does_not_show() {
        const ID: &str = "builtin:embeddings";
        let state = tempfile::tempdir().unwrap();
        let bundled = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../plugins/embeddings");
        let text = |value: &str| ControlValue::Text(value.to_owned());
        let settings = |values: &[(&str, &str)]| -> ControlValues {
            values
                .iter()
                .map(|(key, value)| ((*key).to_owned(), text(value)))
                .collect()
        };
        fs::write(
            state.path().join("plugins.toml"),
            "[plugins.\"builtin:embeddings\".settings]\n\
             roots = \"/media\"\nyield_timeout_ms = 900\ndevice = \"cpu\"\nsocket_path = \"/run/a\"\n",
        )
        .unwrap();
        let load = || Registry::load(state.path(), Some(&bundled), &[]).unwrap();
        let mut registry = load();

        // What the page's Save sends: the settings on it, and no others.
        registry
            .set_config(ID, settings(&[("device", "gpu")]))
            .unwrap();
        let mut kept = settings(&[("device", "gpu"), ("roots", "/media")]);
        kept.insert("yield_timeout_ms".to_owned(), ControlValue::Number(900.0));
        assert_eq!(registry.plugins[ID].settings, kept);
        assert_eq!(load().plugins[ID].settings, kept);

        // A client that knows of one can still change it.
        registry
            .set_config(ID, settings(&[("roots", "/other")]))
            .unwrap();
        assert_eq!(registry.plugins[ID].settings["roots"], text("/other"));
        assert!(!registry.plugins[ID].settings.contains_key("device"));

        // A line that only tells about a setting does not offer it.
        let page = serde_json::json!({"revision": 1, "title": "Page", "widgets": [
            {"kind": "info", "id": "roots", "label": "Folders", "value": "1 folder"}
        ]});
        let page = serde_json::from_value(page).unwrap();
        registry.dynamic_config_panels.insert(ID.to_owned(), page);
        registry.set_config(ID, ControlValues::new()).unwrap();
        assert_eq!(registry.plugins[ID].settings["roots"], text("/other"));
    }
}
