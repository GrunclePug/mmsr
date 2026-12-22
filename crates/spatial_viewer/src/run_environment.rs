//! What a benchmark run really used: the build, and the window and monitor it
//! was shown on. Frame times from two runs compare only when these match.
//!
//! What the system does not report is `null`, never a default.

use bevy::{
    ecs::system::{NonSendMarker, SystemParam},
    prelude::*,
    window::PrimaryWindow,
    winit::WINIT_WINDOWS,
};
use serde_json::{json, Value};

/// The commit is the one checked out when the viewer was last compiled, and
/// `dirty` says whether the viewer's own files differed from it then.
pub fn build_json() -> Value {
    let commit = env!("SPATIAL_VIEWER_COMMIT");
    json!({
        "commit": (!commit.is_empty()).then_some(commit),
        "dirty": env!("SPATIAL_VIEWER_DIRTY").parse::<bool>().ok(),
        "profile": env!("SPATIAL_VIEWER_PROFILE"),
    })
}

#[derive(SystemParam)]
pub struct DisplayProbe<'w, 's> {
    window: Query<'w, 's, (Entity, &'static Window), With<PrimaryWindow>>,
    /// winit keeps its windows on the main thread.
    _main_thread: NonSendMarker,
}

impl DisplayProbe<'_, '_> {
    pub fn to_json(&self) -> Value {
        let Ok((entity, window)) = self.window.single() else {
            return Value::Null;
        };
        let monitor = WINIT_WINDOWS.with_borrow(|windows| {
            let monitor = windows.get_window(entity)?.current_monitor()?;
            Some((monitor.scale_factor(), monitor.refresh_rate_millihertz()))
        });
        display_json(window, monitor)
    }
}

/// `monitor` is its scale and its refresh rate in millihertz.
fn display_json(window: &Window, monitor: Option<(f64, Option<u32>)>) -> Value {
    json!({
        "window": {
            "physical_size": [window.physical_width(), window.physical_height()],
            "logical_size": [window.width(), window.height()],
            "scale_factor": window.scale_factor(),
        },
        "monitor": monitor.map(|(scale_factor, refresh_rate)| json!({
            "scale_factor": scale_factor,
            // A headless output has a rate of zero.
            "refresh_rate_hz": refresh_rate
                .filter(|rate| *rate > 0)
                .map(|rate| f64::from(rate) / 1_000.0),
        })),
    })
}

#[cfg(test)]
#[path = "../build_commit.rs"]
mod build_commit;

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    #[test]
    fn a_display_reports_the_scale_and_sizes_in_use() {
        let mut window = Window {
            resolution: (2000u32, 1250u32).into(),
            ..default()
        };
        window.resolution.set_scale_factor(1.25);
        assert_eq!(
            display_json(&window, Some((2.0, Some(164_917)))),
            json!({
                "window": {
                    "physical_size": [2000, 1250],
                    "logical_size": [1600.0, 1000.0],
                    "scale_factor": 1.25,
                },
                "monitor": {"scale_factor": 2.0, "refresh_rate_hz": 164.917},
            })
        );
    }

    #[test]
    fn what_the_system_does_not_say_stays_unknown() {
        let window = Window::default();
        assert_eq!(display_json(&window, None)["monitor"], Value::Null);
        for refresh_rate in [None, Some(0)] {
            let monitor = &display_json(&window, Some((1.0, refresh_rate)))["monitor"];
            assert_eq!(monitor["refresh_rate_hz"], Value::Null);
        }
    }

    #[test]
    fn a_build_names_its_profile_and_a_whole_commit_or_none() {
        let build = build_json();
        assert!(["debug", "release"].contains(&build["profile"].as_str().unwrap()));
        match build["commit"].as_str() {
            Some(commit) => {
                assert!(commit.len() >= 40 && commit.chars().all(|c| c.is_ascii_hexdigit()));
                assert!(build["dirty"].is_boolean());
            }
            None => assert!(build["dirty"].is_null()),
        }
    }

    /// A crate left out could change without the recorded commit changing, and
    /// one too many would build the viewer again for nothing.
    #[test]
    fn the_watched_files_are_the_ones_the_viewer_is_built_from() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let inputs = build_commit::viewer_inputs(&root);
        for watched in [
            "Cargo.lock",
            "crates/spatial_viewer/src",
            "crates/spatial_viewer_ui/src",
            // Reached through the UI and the plugin sandbox.
            "crates/spatial_theme/src",
            "crates/spatial_thread_time/src",
            "crates/spatial_viewer_sandbox/wit",
        ] {
            assert!(inputs.contains(&PathBuf::from(watched)), "{watched}");
        }
        for other in ["crates/spatial_host/src", "crates/spatial_test_support/src"] {
            assert!(!inputs.contains(&PathBuf::from(other)), "{other}");
        }
    }

    #[test]
    fn the_commit_is_known_only_inside_the_viewer_s_own_checkout() {
        let scratch =
            std::env::temp_dir().join(format!("spatial-viewer-commit-{}", std::process::id()));
        let source = scratch.join("source");
        std::fs::create_dir_all(source.join("src")).unwrap();
        std::fs::write(source.join("Cargo.toml"), "").unwrap();
        std::fs::write(source.join("src/main.rs"), "").unwrap();
        std::fs::write(source.join("notes.md"), "").unwrap();
        let inputs = [PathBuf::from("Cargo.toml"), PathBuf::from("src")];
        let read = || build_commit::commit_and_dirty(&source, &inputs);
        let git = |folder: &Path, args: &[&str]| {
            let status = Command::new("git")
                .args(["-c", "user.name=Test", "-c", "user.email=test@example.com"])
                .args(["-c", "commit.gpgsign=false", "-c", "core.hooksPath=none"])
                .args(args)
                .current_dir(folder)
                .env_remove("GIT_DIR")
                .env_remove("GIT_WORK_TREE")
                .env_remove("GIT_INDEX_FILE")
                .output()
                .unwrap();
            assert!(status.status.success(), "{status:?}");
        };

        // Not in a checkout, then copied into someone else's.
        assert_eq!(read(), None);
        git(&scratch, &["init", "--quiet"]);
        git(
            &scratch,
            &["commit", "--quiet", "--allow-empty", "--message=other"],
        );
        assert_eq!(read(), None);

        git(&source, &["init", "--quiet"]);
        git(&source, &["add", "."]);
        git(&source, &["commit", "--quiet", "--message=first"]);
        let (first, dirty) = read().unwrap();
        assert!(!dirty);
        // Only the files that go into the viewer count.
        std::fs::write(source.join("notes.md"), "changed").unwrap();
        assert_eq!(read(), Some((first.clone(), false)));
        std::fs::write(source.join("src/new.rs"), "").unwrap();
        assert_eq!(read(), Some((first, true)));
        let _ = std::fs::remove_dir_all(&scratch);
    }
}
