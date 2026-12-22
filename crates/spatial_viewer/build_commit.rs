//! Which commit the viewer is built from, for benchmark reports. Shared by the
//! build script and its tests.

use std::path::{Component, Path, PathBuf};
use std::process::Command;

/// Everything in this repository that goes into the viewer, relative to `root`:
/// the crate, the crates here it depends on, and the workspace's own settings.
///
/// A commit is only known for sure while these are watched, so that no change
/// to them can leave an older commit in a newer binary. Watching more, such as
/// Git's HEAD, would build the viewer again after every commit.
pub fn viewer_inputs(root: &Path) -> Vec<PathBuf> {
    let mut crates = vec![PathBuf::from("crates/spatial_viewer")];
    let mut next = 0;
    while let Some(krate) = crates.get(next).cloned() {
        let manifest = std::fs::read_to_string(root.join(&krate).join("Cargo.toml"));
        for dependency in path_dependencies(&manifest.unwrap_or_default()) {
            let dependency = without_parents(&krate.join(dependency));
            if !crates.contains(&dependency) {
                crates.push(dependency);
            }
        }
        next += 1;
    }
    crates
        .iter()
        .flat_map(|krate| ["Cargo.toml", "build.rs", "src", "wit"].map(|part| krate.join(part)))
        .chain(
            [
                "crates/spatial_viewer/build_commit.rs",
                "assets/fonts",
                "assets/icons",
                "vendor/naga",
                ".cargo/config.toml",
                "Cargo.lock",
                "Cargo.toml",
                "rust-toolchain.toml",
            ]
            .map(PathBuf::from),
        )
        .filter(|input| root.join(input).exists())
        .collect()
}

/// The `path` of each dependency in a crate's manifest, except those of its
/// tests alone.
fn path_dependencies(manifest: &str) -> Vec<&str> {
    let mut in_dependencies = false;
    let mut paths = Vec::new();
    for line in manifest.lines().map(str::trim) {
        if line.starts_with('[') {
            in_dependencies = line.ends_with("dependencies]") && !line.contains("dev-dependencies");
        } else if in_dependencies && !line.starts_with('#') {
            let path = line.split_once("path = \"").map(|(_, rest)| rest);
            paths.extend(path.and_then(|rest| rest.split('"').next()));
        }
    }
    paths
}

/// `path` with each `..` taken out along with the folder it leaves.
fn without_parents(path: &Path) -> PathBuf {
    let mut plain = PathBuf::new();
    for component in path.components() {
        if component == Component::ParentDir {
            plain.pop();
        } else {
            plain.push(component);
        }
    }
    plain
}

/// The commit checked out in `root`, and whether any of `inputs` differs from
/// it. `None` where Git cannot say: it is missing, or `root` is not a checkout.
pub fn commit_and_dirty(root: &Path, inputs: &[PathBuf]) -> Option<(String, bool)> {
    // Fails for a copy of the source inside some other repository.
    git(
        root,
        &["ls-files", "--error-unmatch", "--"],
        &["Cargo.toml".into()],
    )?;
    let commit = git(root, &["rev-parse", "HEAD"], &[])?;
    let changes = git(root, &["status", "--porcelain", "--"], inputs)?;
    Some((commit, !changes.is_empty()))
}

fn git(root: &Path, args: &[&str], paths: &[PathBuf]) -> Option<String> {
    let output = Command::new("git")
        .arg("--no-optional-locks")
        .args(args)
        .args(paths)
        .current_dir(root)
        // A Git hook sets these for its own repository.
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .output()
        .ok()?;
    let text = String::from_utf8(output.stdout).ok()?;
    output.status.success().then(|| text.trim().to_owned())
}
