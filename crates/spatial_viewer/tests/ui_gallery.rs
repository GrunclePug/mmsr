//! Keeps `target/ui-gallery/` fresh whenever UI sources change.
//!
//! When `stamp.json` already matches the current UI source hash, this check
//! completes in a few milliseconds. When missing or stale and an isolated
//! headless compositor (`sway`) and GPU are available (unless
//! `SPATIAL_SKIP_UI_GALLERY` is set), it invokes `scripts/ui_gallery.sh` to
//! regenerate all pages, `sheet.png`, `index.html`, and `stamp.json` without
//! touching the live desktop.

use std::path::Path;
use std::process::Command;

use spatial_viewer_ui::gallery_stamp::{compute_ui_stamp, is_gallery_fresh};

/// Exit code returned by `scripts/ui_gallery.sh` when the environment lacks a
/// headless compositor or usable GPU adapter.
const SKIP_EXIT_CODE: i32 = 77;

fn viewer_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("viewer workspace root")
}

fn has_headless_sway() -> bool {
    Command::new("sway")
        .arg("--version")
        .output()
        .is_ok_and(|out| out.status.success())
}

#[test]
fn ui_gallery_refreshes_when_stale() {
    let root = viewer_root();
    let gallery_dir = root.join("target/ui-gallery");
    let expected_hash = compute_ui_stamp(root).expect("compute UI gallery stamp hash");

    if is_gallery_fresh(&gallery_dir, &expected_hash) {
        return;
    }

    if std::env::var_os("SPATIAL_SKIP_UI_GALLERY").is_some() {
        eprintln!("Skipping UI gallery refresh (SPATIAL_SKIP_UI_GALLERY is set).");
        return;
    }

    if !cfg!(target_os = "linux") || !has_headless_sway() {
        eprintln!(
            "Skipping headless UI gallery render (no isolated sway compositor available); \
             run ./scripts/ui_gallery.sh locally to refresh {}.",
            gallery_dir.display()
        );
        return;
    }

    let script = root.join("scripts/ui_gallery.sh");
    let bin = env!("CARGO_BIN_EXE_spatial_viewer");
    let output = Command::new("bash")
        .arg(&script)
        .arg("--bin")
        .arg(bin)
        .arg("--out")
        .arg(&gallery_dir)
        .output()
        .expect("run scripts/ui_gallery.sh");

    if output.status.code() == Some(SKIP_EXIT_CODE) {
        eprintln!(
            "Skipping headless UI gallery render (compositor or GPU unavailable):\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    assert!(
        output.status.success(),
        "ui_gallery.sh failed (status {:?}):\nstdout:\n{}\nstderr:\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    assert!(
        is_gallery_fresh(&gallery_dir, &expected_hash),
        "UI gallery at {} is still missing or stale after regeneration",
        gallery_dir.display()
    );
}
