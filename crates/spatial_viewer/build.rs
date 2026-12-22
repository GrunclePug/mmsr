//! Embeds the UI gallery content stamp computed from the exact sources this
//! `spatial_viewer` binary was built from, so `--ui-gallery` can never stamp
//! old pixels with newer on-disk source edits. Also embeds the commit and
//! profile of the build, which benchmark reports name.

use std::path::{Path, PathBuf};

mod build_commit;

include!("../spatial_viewer_ui/src/gallery_stamp_hash.rs");

fn resolve_env_path(var: &str, base: &Path) -> Option<PathBuf> {
    let val = std::env::var_os(var)?;
    if val.is_empty() || val.to_str().is_some_and(|s| s.trim().is_empty()) {
        return None;
    }
    let path = PathBuf::from(val);
    Some(if path.is_absolute() {
        path
    } else {
        base.join(path)
    })
}

fn has_dlss5_model(dir: &Path) -> bool {
    dir.join("model").join("manifest.json").is_file() && dir.join("runtime").is_dir()
}

fn resolve_dlss5_default_dir(viewer_root: &Path) -> PathBuf {
    for var in ["SPATIAL_DLSS5_DIR", "DLSS5_DIR"] {
        if let Some(value) = resolve_env_path(var, viewer_root) {
            return value;
        }
    }
    if let Some(sdk_dir) = resolve_env_path("SPATIAL_VIEWER_SDK_DIR", viewer_root) {
        let candidate = sdk_dir.join("dlss5");
        if has_dlss5_model(&candidate) {
            return candidate;
        }
    }
    let local = viewer_root.join(".sdks").join("dlss5");
    if has_dlss5_model(&local) {
        return local;
    }
    if let Some(dlss_sdk) = resolve_env_path("DLSS_SDK", viewer_root) {
        if let Some(parent) = dlss_sdk.parent() {
            let sibling = parent.join("dlss5");
            if has_dlss5_model(&sibling) {
                return sibling;
            }
        }
    }
    local
}

fn main() {
    // `intel_tex_2` compiles a C++ file (`ispc_texcomp_astc.cpp`) without
    // emitting `stdc++`; link it explicitly on Linux so mold/lld resolve
    // `__gxx_personality_v0`.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-lib=stdc++");
    }

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../spatial_viewer_ui/src/gallery_stamp_hash.rs");
    for var in [
        "SPATIAL_DLSS5_DIR",
        "DLSS5_DIR",
        "SPATIAL_VIEWER_SDK_DIR",
        "DLSS_SDK",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let viewer_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("viewer workspace root");

    let hash = compute_ui_stamp_with_visitor(viewer_root, |path| {
        println!("cargo:rerun-if-changed={}", path.display());
    })
    .expect("compute compile-time UI gallery stamp");

    println!("cargo:rustc-env=SPATIAL_UI_GALLERY_STAMP={hash}");

    // A change to any of these builds the viewer again anyway, except for the
    // few that only tests or other systems use.
    let inputs = build_commit::viewer_inputs(viewer_root);
    for input in &inputs {
        println!(
            "cargo:rerun-if-changed={}",
            viewer_root.join(input).display()
        );
    }
    let (commit, dirty) = build_commit::commit_and_dirty(viewer_root, &inputs)
        .map(|(commit, dirty)| (commit, dirty.to_string()))
        .unwrap_or_default();
    println!("cargo:rustc-env=SPATIAL_VIEWER_COMMIT={commit}");
    println!("cargo:rustc-env=SPATIAL_VIEWER_DIRTY={dirty}");
    let profile = std::env::var("PROFILE").expect("cargo sets PROFILE");
    println!("cargo:rustc-env=SPATIAL_VIEWER_PROFILE={profile}");
    let dlss5_default_dir = resolve_dlss5_default_dir(viewer_root);
    println!(
        "cargo:rustc-env=SPATIAL_DLSS5_DEFAULT_DIR={}",
        dlss5_default_dir.display()
    );
}
