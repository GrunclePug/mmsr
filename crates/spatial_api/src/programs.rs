//! Where programs are on this machine.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// The program called `name` in `PATH`. Relative `PATH` entries are skipped:
/// what they mean depends on the current folder.
pub fn find_program(name: &str) -> Option<PathBuf> {
    first_program(name, path_folders(std::env::var_os("PATH")))
}

/// [`find_program`], then the folders `uv tool install` puts programs in,
/// which the `PATH` of a desktop session may lack.
pub fn find_user_program(name: &str) -> Option<PathBuf> {
    find_program(name).or_else(|| {
        first_program(
            name,
            user_program_folders(std::env::home_dir(), |variable| std::env::var_os(variable)),
        )
    })
}

fn path_folders(path: Option<OsString>) -> Vec<PathBuf> {
    std::env::split_paths(&path.unwrap_or_default()).collect()
}

/// The places uv documents for tool executables, in its order.
fn user_program_folders(
    home: Option<PathBuf>,
    variable: impl Fn(&str) -> Option<OsString>,
) -> Vec<PathBuf> {
    let folder = |name: &str| variable(name).map(PathBuf::from);
    [
        folder("UV_TOOL_BIN_DIR"),
        folder("XDG_BIN_HOME"),
        folder("XDG_DATA_HOME").and_then(|data| Some(data.parent()?.join("bin"))),
        home.map(|home| home.join(".local").join("bin")),
    ]
    .into_iter()
    .flatten()
    .collect()
}

fn first_program(name: &str, folders: Vec<PathBuf>) -> Option<PathBuf> {
    let file_name = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    folders
        .into_iter()
        .filter(|folder| folder.is_absolute())
        .map(|folder| folder.join(&file_name))
        .find(|path| is_program(path))
}

/// Whether `path` is a file this machine can run.
#[cfg(unix)]
pub fn is_program(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;

    path.metadata()
        .is_ok_and(|file| file.is_file() && file.permissions().mode() & 0o111 != 0)
}

/// Whether `path` is a file this machine can run. The link itself is read,
/// because following one of Windows' app aliases, such as winget's, fails.
#[cfg(not(unix))]
pub fn is_program(path: &Path) -> bool {
    path.symlink_metadata().is_ok_and(|file| !file.is_dir())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn only_runnable_files_in_absolute_folders_are_found() {
        use std::os::unix::fs::PermissionsExt;

        let root = std::env::temp_dir().join(format!("spatial-programs-{}", std::process::id()));
        let (plain, runnable) = (root.join("plain"), root.join("runnable"));
        for (folder, mode) in [(&plain, 0o644), (&runnable, 0o755)] {
            std::fs::create_dir_all(folder).unwrap();
            let file = folder.join("tool");
            std::fs::write(&file, "").unwrap();
            std::fs::set_permissions(&file, std::fs::Permissions::from_mode(mode)).unwrap();
        }
        std::fs::create_dir_all(root.join("folder").join("tool")).unwrap();

        let search = |folders: &[PathBuf]| first_program("tool", folders.to_vec());
        assert_eq!(
            search(&[root.join("folder"), plain.clone(), runnable.clone()]),
            Some(runnable.join("tool"))
        );
        assert_eq!(search(&[plain, root.join("folder")]), None);
        assert_eq!(search(&[PathBuf::from("."), PathBuf::new()]), None);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn uv_folders_follow_its_variables_then_the_home_folder() {
        let home = || Some(PathBuf::from("/home/me"));
        assert_eq!(
            user_program_folders(home(), |_| None),
            [PathBuf::from("/home/me/.local/bin")]
        );
        assert_eq!(
            user_program_folders(home(), |name| match name {
                "UV_TOOL_BIN_DIR" => Some("/tools".into()),
                "XDG_DATA_HOME" => Some("/data/share".into()),
                _ => None,
            }),
            ["/tools", "/data/bin", "/home/me/.local/bin"].map(PathBuf::from)
        );
    }
}
