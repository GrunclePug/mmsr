//! On-disk layout of installed plugins and the atomic, two-generation
//! lockfile. Legacy individual lockfiles are read until the first commit.

use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use anyhow::{bail, Context, Result};
use semver::Version;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use spatial_api::PluginStatus;
use spatial_plugin_protocol::{CanonicalPluginId, LockedPlugin, PluginManifest, PluginsLockfile};

use crate::registry::Plugin;

pub const LOCKFILE: &str = "plugins.lock.toml";
pub const PREV_LOCKFILE: &str = "plugins.lock.prev.toml";
const LOCK_STATE: &str = "plugins.lock.state.toml";
pub const MANIFEST: &str = "spatial-plugin.toml";
const CODE_ROOT: &str = "plugins";
const DATA_ROOT: &str = "data";

/// Sixteen hex characters of the SHA-256 of the canonical id.
pub fn id_hash(id: &CanonicalPluginId) -> String {
    let digest = hex::encode(Sha256::digest(id.to_string().as_bytes()));
    digest[..16].to_owned()
}

/// `<id-hash>/<version>+<commit12>`: the relative name shared by the code and
/// data directories of one installed version.
pub fn version_path(id: &CanonicalPluginId, version: &Version, commit: &str) -> String {
    format!(
        "{}/{version}+{}",
        id_hash(id),
        &commit[..commit.len().min(12)]
    )
}

fn checked_relative(raw: &str) -> Result<PathBuf> {
    let path = Path::new(raw);
    let components: Vec<_> = path.components().collect();
    if components.len() != 2
        || components
            .iter()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        bail!("Unsafe plugin directory `{raw}` in the lockfile");
    }
    Ok(path.to_path_buf())
}

pub fn code_root(state: &Path, entry: &LockedPlugin) -> Result<PathBuf> {
    Ok(state
        .join(CODE_ROOT)
        .join(checked_relative(&entry.install_dir)?))
}

/// The directory holding `spatial-plugin.toml` (the checkout root, or its
/// subdirectory for a monorepo plugin).
pub fn plugin_dir(state: &Path, entry: &LockedPlugin) -> Result<PathBuf> {
    let root = code_root(state, entry)?;
    Ok(match entry.fetched_from().subdir() {
        Some(subdir) => root.join(subdir),
        None => root,
    })
}

pub(super) fn verified_plugin_dir(state: &Path, entry: &LockedPlugin) -> Result<PathBuf> {
    let code = state.join(CODE_ROOT).canonicalize()?;
    let root = super::fetch::contained_path(&code, &checked_relative(&entry.install_dir)?, false)?
        .canonicalize()?;
    match entry.fetched_from().subdir() {
        Some(subdir) => super::fetch::contained_path(&root, Path::new(subdir), false)?
            .canonicalize()
            .map_err(Into::into),
        None => Ok(root),
    }
}

pub fn data_path(state: &Path, entry: &LockedPlugin) -> Result<PathBuf> {
    Ok(state
        .join(DATA_ROOT)
        .join(checked_relative(&entry.data_dir)?))
}

pub fn read_optional(path: &Path) -> Result<Option<PluginsLockfile>> {
    match fs::read_to_string(path) {
        Ok(text) => Ok(Some(
            PluginsLockfile::from_toml_str(&text)
                .with_context(|| format!("Parse {}", path.display()))?,
        )),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).with_context(|| format!("Read {}", path.display())),
    }
}

#[derive(Serialize, Deserialize)]
struct LockState {
    current: String,
    previous: String,
}

pub fn load_generations(state: &Path) -> Result<(PluginsLockfile, Option<PluginsLockfile>)> {
    let path = state.join(LOCK_STATE);
    match fs::read_to_string(&path) {
        Ok(text) => {
            let bundle: LockState =
                toml::from_str(&text).with_context(|| format!("Parse {}", path.display()))?;
            Ok((
                PluginsLockfile::from_toml_str(&bundle.current)
                    .context("Parse current lockfile")?,
                Some(
                    PluginsLockfile::from_toml_str(&bundle.previous)
                        .context("Parse previous lockfile")?,
                ),
            ))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok((
            read_optional(&state.join(LOCKFILE))?.unwrap_or_default(),
            read_optional(&state.join(PREV_LOCKFILE))?,
        )),
        Err(error) => Err(error).with_context(|| format!("Read {}", path.display())),
    }
}

pub fn load_current(state: &Path) -> Result<PluginsLockfile> {
    Ok(load_generations(state)?.0)
}

pub fn load_prev(state: &Path) -> Result<Option<PluginsLockfile>> {
    Ok(load_generations(state)?.1)
}

#[cfg(unix)]
pub fn sync_dir(path: &Path) -> Result<()> {
    fs::File::open(path)?.sync_all()?;
    Ok(())
}

#[cfg(not(unix))]
pub fn sync_dir(_path: &Path) -> Result<()> {
    Ok(())
}

/// Writes `bytes` through a temporary file in the same directory, flushes it
/// to disk and renames it over `path`.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().context("Lockfile has no directory")?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    file.write_all(bytes)?;
    file.as_file().sync_all()?;
    file.persist(path)
        .map_err(|error| error.error)
        .with_context(|| format!("Replace {}", path.display()))?;
    Ok(())
}

/// Publishes the current and rollback generations in a single rename.
pub fn commit(state: &Path, next: &PluginsLockfile) -> Result<Publication> {
    commit_with_sync(state, next, sync_dir)
}

#[must_use]
pub struct Publication {
    durable: bool,
}

impl Publication {
    pub fn collect_garbage(self, state: &Path) -> Result<()> {
        // Following a failed directory sync, a crash could restore the older
        // snapshot and still need its rollback directories.
        if self.durable {
            collect_garbage(state)?;
        }
        Ok(())
    }
}

fn commit_with_sync(
    state: &Path,
    next: &PluginsLockfile,
    sync: impl FnOnce(&Path) -> Result<()>,
) -> Result<Publication> {
    let current = next.to_toml_string()?;
    let previous = load_current(state)?.to_toml_string()?;
    let bytes = toml::to_string(&LockState { current, previous })?;
    write_atomic(&state.join(LOCK_STATE), bytes.as_bytes())?;
    let durable = match sync(state) {
        Ok(()) => true,
        Err(error) => {
            eprintln!("Plugin lockfile published, but directory sync failed: {error:#}");
            false
        }
    };
    Ok(Publication { durable })
}

/// Reads and validates the manifest of an installed version.
pub fn load_manifest(state: &Path, entry: &LockedPlugin) -> Result<PluginManifest> {
    let dir = verified_plugin_dir(state, entry)?;
    let path = super::fetch::contained_path(&dir, Path::new(MANIFEST), false)?;
    let raw = fs::read_to_string(&path).with_context(|| format!("Read {}", path.display()))?;
    if PluginManifest::sha256_of_raw(&raw) != entry.manifest_sha256 {
        bail!(
            "Installed manifest of {} does not match the lockfile digest",
            entry.id
        );
    }
    let manifest =
        PluginManifest::parse_toml(&raw).with_context(|| format!("Parse {}", path.display()))?;
    if entry.viewer_module_digests.len() != manifest.viewer_modules.len() {
        bail!(
            "Installed manifest of {} viewer modules do not match lockfile digests",
            entry.id
        );
    }
    for module in &manifest.viewer_modules {
        let Some(manifest_sha) = module.sha256.as_deref() else {
            bail!(
                "Installed viewer module `{}` of {} is missing a pinned sha256",
                module.id,
                entry.id
            );
        };
        if entry
            .viewer_module_digests
            .get(&module.id)
            .map(String::as_str)
            != Some(manifest_sha)
        {
            bail!(
                "Installed viewer module `{}` of {} does not match the lockfile digest",
                module.id,
                entry.id
            );
        }
    }
    Ok(manifest)
}

/// Builds the runtime registration of an installed version.
pub fn plugin_from_lock(
    state: &Path,
    entry: &LockedPlugin,
    config: &spatial_plugin_protocol::PluginsConfig,
) -> Result<Plugin> {
    let manifest = load_manifest(state, entry)?;
    let dir = verified_plugin_dir(state, entry)
        .with_context(|| format!("Resolve installed plugin {}", entry.id))?;
    if !manifest.viewer_modules.is_empty() || !entry.viewer_module_digests.is_empty() {
        crate::viewer_modules::verify_locked_viewer_modules(
            &dir,
            &entry.id,
            &manifest,
            &entry.viewer_module_digests,
        )
        .with_context(|| format!("Verify viewer modules of {}", entry.id))?;
    }
    let enabled = config.is_enabled(&entry.id, &manifest);
    Ok(Plugin {
        id: entry.id.clone(),
        alias: entry.alias.clone(),
        dir,
        data_dir: data_path(state, entry)?,
        manifest,
        enabled,
        settings: config.settings_for(&entry.id),
        config_rev: 1,
        worker_gen: 0,
        status: if enabled {
            PluginStatus::Starting
        } else {
            PluginStatus::Disabled
        },
        message: None,
        missed_health: None,
    })
}

fn referenced(lockfiles: &[&PluginsLockfile], pick: fn(&LockedPlugin) -> &str) -> BTreeSet<String> {
    lockfiles
        .iter()
        .flat_map(|lockfile| lockfile.plugins.iter().map(pick))
        .map(str::to_owned)
        .collect()
}

fn is_hash_dir(name: &str) -> bool {
    name.len() == 16 && name.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn sweep(root: &Path, keep: &BTreeSet<String>) {
    let Ok(groups) = fs::read_dir(root) else {
        return;
    };
    for group in groups.filter_map(Result::ok) {
        let name = group.file_name().to_string_lossy().into_owned();
        if !is_hash_dir(&name) || !group.path().is_dir() {
            continue;
        }
        let Ok(children) = fs::read_dir(group.path()) else {
            continue;
        };
        for child in children.filter_map(Result::ok) {
            let relative = format!("{name}/{}", child.file_name().to_string_lossy());
            if !keep.contains(&relative) {
                let _ = fs::remove_dir_all(child.path());
            }
        }
        // Only succeeds when nothing is left in it.
        let _ = fs::remove_dir(group.path());
    }
}

fn sweep_temporaries(state: &Path) {
    let Ok(entries) = fs::read_dir(state) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        let name = entry.file_name().to_string_lossy().into_owned();
        if (name.starts_with(".tmp") || name.ends_with(".tmp")) && entry.path().is_file() {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Deletes every installed-plugin and data directory that neither lockfile
/// references, plus stray temporary files. The caller holds the install lock.
///
/// Both lockfiles are read first and nothing is deleted if either is unreadable.
pub fn collect_garbage(state: &Path) -> Result<()> {
    let (current, previous) = load_generations(state)?;
    sync_dir(state)?;
    let mut lockfiles = vec![&current];
    lockfiles.extend(previous.as_ref());
    sweep(
        &state.join(CODE_ROOT),
        &referenced(&lockfiles, |entry| &entry.install_dir),
    );
    sweep(
        &state.join(DATA_ROOT),
        &referenced(&lockfiles, |entry| &entry.data_dir),
    );
    sweep_temporaries(state);
    Ok(())
}

/// Startup cleanup after a crash: runs only when no other process holds the
/// install lock.
pub fn startup_cleanup(state: &Path) {
    match super::lock::InstallLock::try_acquire(state) {
        Ok(Some(_lock)) => {
            if let Err(error) = collect_garbage(state) {
                eprintln!("Plugin cleanup skipped: {error:#}");
            }
        }
        Ok(None) => {}
        Err(error) => eprintln!("Plugin cleanup skipped: {error}"),
    }
}

/// Recursively copies `from` into `to` (created if needed). Symbolic links
/// are not followed or recreated.
pub fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let target = to.join(entry.file_name());
        if kind.is_dir() {
            copy_tree(&entry.path(), &target)?;
        } else if kind.is_file() {
            fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: &CanonicalPluginId, version: &str, commit: &str) -> LockedPlugin {
        let version = Version::parse(version).unwrap();
        let relative = version_path(id, &version, commit);
        LockedPlugin {
            id: id.clone(),
            alias: spatial_plugin_protocol::PluginAlias::new("demo").unwrap(),
            version,
            commit_sha: commit.to_owned(),
            manifest_sha256: String::new(),
            permissions_digest: String::new(),
            asset_url: None,
            asset_sha256: None,
            build_recipe: "none".to_owned(),
            install_dir: relative.clone(),
            data_dir: relative,
            dependencies: Vec::new(),
            root: true,
            source: None,
            viewer_module_digests: Default::default(),
        }
    }

    #[test]
    fn layout_names_carry_the_version_and_short_commit() {
        let id = CanonicalPluginId::github("Owner", "Repo", None).unwrap();
        let path = version_path(&id, &Version::parse("1.2.3").unwrap(), &"ab".repeat(20));
        let (hash, version) = path.split_once('/').unwrap();
        assert_eq!(hash.len(), 16);
        assert_eq!(version, "1.2.3+abababababab");
    }

    #[test]
    fn unsafe_lockfile_directories_are_refused() {
        let id = CanonicalPluginId::github("o", "r", None).unwrap();
        let mut bad = entry(&id, "1.0.0", &"a".repeat(40));
        for raw in ["../x/y", "/abs/path", "one", "a/b/c", "a/../b"] {
            bad.install_dir = raw.to_owned();
            assert!(code_root(Path::new("/state"), &bad).is_err(), "{raw}");
        }
    }

    #[test]
    fn garbage_collection_keeps_directories_of_either_lockfile() {
        let state = tempfile::tempdir().unwrap();
        let id = CanonicalPluginId::github("o", "r", None).unwrap();
        let old = entry(&id, "1.0.0", &"a".repeat(40));
        let new = entry(&id, "2.0.0", &"b".repeat(40));
        let orphan = entry(&id, "9.0.0", &"c".repeat(40));
        for item in [&old, &new, &orphan] {
            fs::create_dir_all(code_root(state.path(), item).unwrap()).unwrap();
            fs::create_dir_all(data_path(state.path(), item).unwrap()).unwrap();
        }
        let hash = state.path().join("plugins").join(id_hash(&id));
        fs::create_dir_all(hash.join(".tmp-partial")).unwrap();
        fs::write(state.path().join(".tmpAbC123"), "x").unwrap();
        fs::write(state.path().join("plugins.lock.toml.tmp"), "x").unwrap();
        // Directories that are not installed-plugin groups are never touched.
        fs::create_dir_all(state.path().join("plugins/0123456789ab")).unwrap();
        write_atomic(
            &state.path().join(LOCKFILE),
            PluginsLockfile {
                generation: 2,
                plugins: vec![new.clone()],
                ..Default::default()
            }
            .to_toml_string()
            .unwrap()
            .as_bytes(),
        )
        .unwrap();
        write_atomic(
            &state.path().join(PREV_LOCKFILE),
            PluginsLockfile {
                generation: 1,
                plugins: vec![old.clone()],
                ..Default::default()
            }
            .to_toml_string()
            .unwrap()
            .as_bytes(),
        )
        .unwrap();
        collect_garbage(state.path()).unwrap();
        for kept in [&old, &new] {
            assert!(code_root(state.path(), kept).unwrap().is_dir());
            assert!(data_path(state.path(), kept).unwrap().is_dir());
        }
        assert!(!code_root(state.path(), &orphan).unwrap().exists());
        assert!(!data_path(state.path(), &orphan).unwrap().exists());
        assert!(!hash.join(".tmp-partial").exists());
        assert!(!state.path().join(".tmpAbC123").exists());
        assert!(!state.path().join("plugins.lock.toml.tmp").exists());
        assert!(state.path().join("plugins/0123456789ab").is_dir());
    }

    #[test]
    fn a_corrupt_lockfile_stops_the_sweep_before_deleting_anything() {
        let state = tempfile::tempdir().unwrap();
        let id = CanonicalPluginId::github("o", "r", None).unwrap();
        let held = entry(&id, "1.0.0", &"a".repeat(40));
        fs::create_dir_all(code_root(state.path(), &held).unwrap()).unwrap();
        fs::write(state.path().join(LOCKFILE), "generation = [").unwrap();
        assert!(collect_garbage(state.path()).is_err());
        assert!(code_root(state.path(), &held).unwrap().is_dir());
    }

    #[test]
    fn serialization_failure_preserves_both_generations() {
        let state = tempfile::tempdir().unwrap();
        for (file, generation) in [(LOCKFILE, 2), (PREV_LOCKFILE, 1)] {
            fs::write(
                state.path().join(file),
                format!("generation = {generation}\n"),
            )
            .unwrap();
        }
        let invalid = PluginsLockfile {
            generation: u64::MAX,
            ..Default::default()
        };
        assert!(commit(state.path(), &invalid).is_err());
        assert_eq!(load_current(state.path()).unwrap().generation, 2);
        assert_eq!(load_prev(state.path()).unwrap().unwrap().generation, 1);
        assert!(!state.path().join(LOCK_STATE).exists());
    }

    #[test]
    fn a_failed_directory_sync_leaves_the_publication_and_directories_intact() {
        let state = tempfile::tempdir().unwrap();
        let id = CanonicalPluginId::github("o", "r", None).unwrap();
        let old = entry(&id, "1.0.0", &"a".repeat(40));
        let current = entry(&id, "2.0.0", &"b".repeat(40));
        let next = entry(&id, "3.0.0", &"c".repeat(40));
        for (generation, plugin) in [(1, &old), (2, &current), (3, &next)] {
            fs::create_dir_all(code_root(state.path(), plugin).unwrap()).unwrap();
            fs::create_dir_all(data_path(state.path(), plugin).unwrap()).unwrap();
            let lockfile = PluginsLockfile {
                generation,
                plugins: vec![plugin.clone()],
                ..Default::default()
            };
            let publication = commit_with_sync(state.path(), &lockfile, |_| {
                if generation == 3 {
                    bail!("injected directory sync failure");
                }
                Ok(())
            })
            .unwrap();
            publication.collect_garbage(state.path()).unwrap();
        }
        assert_eq!(
            load_current(state.path()).unwrap().plugins,
            std::slice::from_ref(&next)
        );
        assert_eq!(
            load_prev(state.path()).unwrap().unwrap().plugins,
            std::slice::from_ref(&current)
        );
        for plugin in [&old, &current, &next] {
            assert!(code_root(state.path(), plugin).unwrap().is_dir());
            assert!(data_path(state.path(), plugin).unwrap().is_dir());
        }
    }

    #[test]
    fn commit_keeps_the_replaced_lockfile_as_the_rollback_target() {
        let state = tempfile::tempdir().unwrap();
        let first = PluginsLockfile {
            generation: 1,
            ..Default::default()
        };
        let second = PluginsLockfile {
            generation: 2,
            ..Default::default()
        };
        let _publication = commit(state.path(), &first).unwrap();
        assert_eq!(load_prev(state.path()).unwrap().unwrap().generation, 0);
        let _publication = commit(state.path(), &second).unwrap();
        assert_eq!(load_current(state.path()).unwrap().generation, 2);
        assert_eq!(load_prev(state.path()).unwrap().unwrap().generation, 1);
    }

    #[test]
    fn plugin_from_lock_verifies_viewer_modules_at_startup_and_rejects_tampering() {
        let state = tempfile::tempdir().unwrap();
        let id = CanonicalPluginId::github("o", "radar", None).unwrap();
        let commit = "a".repeat(40);
        let bytes = crate::viewer_modules::test_wasm::valid_viewer_component();
        let sha = crate::viewer_modules::test_wasm::sha256_hex(&bytes);
        let manifest_raw = format!(
            "id = \"radar\"\nversion = \"1.0.0\"\nruntime = \"wasm\"\nhost_api = \"^1\"\n\
             [[viewer_modules]]\nid = \"main\"\npath = \"viewer/radar.wasm\"\nsha256 = \"{sha}\"\n\
             surfaces = [\"ui\"]\n[permissions]\nviewer_ui = true\n"
        );
        let manifest_sha = PluginManifest::sha256_of_raw(&manifest_raw);

        let mut locked = entry(&id, "1.0.0", &commit);
        locked.manifest_sha256 = manifest_sha;
        locked
            .viewer_module_digests
            .insert("main".into(), sha.clone());

        let dir = code_root(state.path(), &locked).unwrap();
        fs::create_dir_all(dir.join("viewer")).unwrap();
        fs::write(dir.join(MANIFEST), &manifest_raw).unwrap();
        fs::write(dir.join("viewer/radar.wasm"), &bytes).unwrap();

        let config = spatial_plugin_protocol::PluginsConfig::default();
        let plugin = plugin_from_lock(state.path(), &locked, &config).unwrap();
        assert_eq!(plugin.id, id);
        assert!(!plugin.manifest.os_trusted());

        // Mismatched lockfile digest vs manifest fails load_manifest & plugin_from_lock.
        let mut bad_lock = locked.clone();
        bad_lock
            .viewer_module_digests
            .insert("main".into(), "f".repeat(64));
        assert!(load_manifest(state.path(), &bad_lock).is_err());
        assert!(plugin_from_lock(state.path(), &bad_lock, &config).is_err());

        // Tampering with on-disk .wasm bytes after install fails startup plugin_from_lock.
        fs::write(
            dir.join("viewer/radar.wasm"),
            crate::viewer_modules::test_wasm::valid_viewer_component_tagged("tampered"),
        )
        .unwrap();
        let err = plugin_from_lock(state.path(), &locked, &config)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Verify viewer modules"), "{err}");
    }
}
