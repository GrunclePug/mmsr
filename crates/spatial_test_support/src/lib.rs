//! Programs a test creates and then runs.
//!
//! A child process writes them, so this process never holds a writable
//! descriptor to one. If it did, a `fork` in another test thread could keep a
//! copy open, and running the program would fail with "Text file busy".

use std::path::Path;
use std::process::Command;

fn run(command: &mut Command) {
    let output = command.output().expect("start the writing process");
    assert!(
        output.status.success(),
        "{command:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Writes `script`, which starts with its `#!` line, to `path` and makes it
/// executable.
#[cfg(unix)]
pub fn write_script(path: impl AsRef<Path>, script: &str) {
    run(Command::new("/bin/sh")
        .args([
            "-c",
            r#"printf %s "$2" > "$1" && chmod 755 -- "$1""#,
            "write_script",
        ])
        .arg(path.as_ref())
        .arg(script));
}

/// Copies the executable `from` to `to`.
pub fn copy_program(from: impl AsRef<Path>, to: impl AsRef<Path>) {
    if cfg!(unix) {
        run(Command::new("cp")
            .arg("--")
            .arg(from.as_ref())
            .arg(to.as_ref()));
    } else {
        // Windows has no `fork` to leak the descriptor through.
        std::fs::copy(from, to).expect("copy the program");
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// Creates and runs programs on several threads at once, so each thread
    /// forks while the others have just written theirs.
    fn stress(create: impl Fn(&Path) + Sync) {
        let scratch = tempfile::tempdir().unwrap();
        std::thread::scope(|scope| {
            for thread in 0..8 {
                let (create, scratch) = (&create, scratch.path());
                scope.spawn(move || {
                    for round in 0..100 {
                        let program = scratch.join(format!("{thread}-{round}"));
                        create(&program);
                        let status = Command::new(&program).status().unwrap();
                        assert!(status.success());
                    }
                });
            }
        });
    }

    #[test]
    fn written_scripts_run_while_other_threads_fork() {
        stress(|path| write_script(path, "#!/bin/sh\nexit 0\n"));
    }

    #[test]
    fn copied_programs_run_while_other_threads_fork() {
        stress(|path| copy_program("/bin/true", path));
    }

    #[test]
    fn scripts_keep_their_exact_text() {
        let scratch = tempfile::tempdir().unwrap();
        let path = scratch.path().join("it's a script");
        let script = "#!/bin/sh\nprintf '%s\\n' \"$0\" \\\\ $1";
        write_script(&path, script);
        assert_eq!(std::fs::read_to_string(path).unwrap(), script);
    }

    fn rust_sources(dir: &Path, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            if entry.file_type().unwrap().is_dir() {
                if entry.file_name() != "target" && entry.file_name() != "spatial_test_support" {
                    rust_sources(&path, found);
                }
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                found.push(path);
            }
        }
    }

    /// Looks for a file that holds a script and sets an executable mode. It does
    /// not notice programs that are copied; those belong in [`copy_program`].
    #[test]
    fn no_other_source_makes_its_own_scripts_executable() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut sources = Vec::new();
        for dir in ["crates", "plugins"] {
            rust_sources(&root.join(dir), &mut sources);
        }
        assert!(sources.len() > 100, "found only {}", sources.len());
        let offenders: Vec<_> = sources
            .into_iter()
            .filter(|path| {
                let source = std::fs::read_to_string(path).unwrap();
                source.contains("#!/")
                    && ["from_mode(0o7", "set_mode(0o7", ".mode(0o7"]
                        .iter()
                        .any(|mode| source.contains(mode))
            })
            .collect();
        assert!(
            offenders.is_empty(),
            "if a test here runs a script it wrote, write it with \
             spatial_test_support::write_script; otherwise narrow this check: {offenders:#?}"
        );
    }
}
