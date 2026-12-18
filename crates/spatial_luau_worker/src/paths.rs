use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use spatial_sdk::api::{ControlValue, SourceEntry};
use spatial_sdk::protocol::{RepresentationAccess, SourceItemsBatchParams};

const MAX_SCRIPT_BYTES: u64 = 2 * 1024 * 1024;

pub fn script_path(root: &Path, path: &Path) -> Result<PathBuf> {
    ensure!(
        !path.components().any(|part| part == Component::ParentDir),
        "script path contains parent traversal"
    );
    let absolute = root.join(path);
    let path = absolute
        .canonicalize()
        .context("cannot resolve plugin script")?;
    ensure!(
        path.starts_with(root) && path != root,
        "script path is outside the plugin directory"
    );
    ensure!(path.is_file(), "plugin script must be a regular file");
    Ok(path)
}

pub fn canonical_dirs(roots: &[PathBuf]) -> Result<Vec<PathBuf>> {
    roots
        .iter()
        .map(|root| {
            let path = root
                .canonicalize()
                .with_context(|| format!("cannot resolve directory {}", root.display()))?;
            ensure!(path.is_dir(), "root must be a directory");
            Ok(path)
        })
        .collect()
}

pub fn read_script(path: &Path) -> Result<String> {
    let mut file = File::open(path)?.take(MAX_SCRIPT_BYTES + 1);
    let mut source = String::new();
    let size = file.read_to_string(&mut source)?;
    ensure!(
        size as u64 <= MAX_SCRIPT_BYTES,
        "plugin script exceeds size limit"
    );
    Ok(source)
}

pub fn require_path(root: &Path, name: &str) -> Result<PathBuf> {
    ensure!(
        !name.is_empty() && !name.contains(['\0', '\\', ':']),
        "invalid module name"
    );
    let relative = Path::new(name);
    // Only names and `.`: on Windows a rooted path such as `/absolute` is not
    // `is_absolute()`, since it has no drive, yet still leaves the root.
    ensure!(
        relative
            .components()
            .all(|part| matches!(part, Component::Normal(_) | Component::CurDir)),
        "module name must stay inside the plugin directory"
    );
    if name.ends_with(".lua") || name.ends_with(".luau") {
        return script_path(root, relative);
    }
    for extension in [".luau", ".lua"] {
        let candidate = PathBuf::from(format!("{name}{extension}"));
        match fs::symlink_metadata(root.join(&candidate)) {
            Ok(_) => return script_path(root, &candidate),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    bail!("plugin module does not exist")
}

pub fn inside_roots(path: &Path, roots: &[PathBuf]) -> Result<PathBuf> {
    if path.is_absolute() {
        let canonical = path.canonicalize().context("cannot resolve local file")?;
        ensure!(
            roots
                .iter()
                .any(|root| canonical != *root && canonical.starts_with(root)),
            "local file is outside configured roots"
        );
        ensure!(canonical.is_file(), "local file must be a regular file");
        return Ok(canonical);
    }
    for root in roots {
        if let Ok(canonical) = root.join(path).canonicalize() {
            if canonical != *root && canonical.starts_with(root) && canonical.is_file() {
                return Ok(canonical);
            }
        }
    }
    bail!("local file is outside configured roots")
}

pub fn source_roots(entry: &SourceEntry) -> Result<Vec<PathBuf>> {
    // Source controls carry scalar values. Each recognized root field contains
    // one absolute directory or an OS path list when the field is "roots".
    let mut roots = Vec::new();
    for key in ["root", "local_root", "path", "roots", "local_roots"] {
        if let Some(ControlValue::Text(value)) = entry.config.get(key) {
            if value.is_empty() {
                continue;
            }
            match key {
                "roots" | "local_roots" => roots.extend(std::env::split_paths(value)),
                _ => roots.push(PathBuf::from(value)),
            }
        }
    }
    ensure!(
        roots.iter().all(|root| root.is_absolute()),
        "source roots must be absolute"
    );
    canonical_dirs(&roots)
}

pub fn validate_source_items(batch: &mut SourceItemsBatchParams, roots: &[PathBuf]) -> Result<()> {
    for item in &mut batch.items {
        if let Some(path) = &mut item.local_file {
            canonical_file(path, roots)?;
        }
        for repr in &mut item.representations {
            if let RepresentationAccess::FilePath { path } = &mut repr.access {
                canonical_file(path, roots)?;
            }
        }
    }
    Ok(())
}

fn canonical_file(path: &mut String, roots: &[PathBuf]) -> Result<()> {
    let canonical = inside_roots(Path::new(path), roots)?;
    *path = canonical
        .to_str()
        .context("local file path is not UTF-8")?
        .to_owned();
    Ok(())
}
