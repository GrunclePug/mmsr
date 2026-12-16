//! Embeds the UI gallery content stamp computed from the exact sources this
//! `spatial_viewer` binary was built from, so `--ui-gallery` can never stamp
//! old pixels with newer on-disk source edits.

use std::path::Path;

include!("../spatial_viewer_ui/src/gallery_stamp_hash.rs");

fn main() {
    // `intel_tex_2` compiles a C++ file (`ispc_texcomp_astc.cpp`) without
    // emitting `stdc++`; link it explicitly on Linux so mold/lld resolve
    // `__gxx_personality_v0`.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-lib=stdc++");
    }

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../spatial_viewer_ui/src/gallery_stamp_hash.rs");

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
    println!(
        "cargo:rustc-env=SPATIAL_DLSS5_DEFAULT_DIR={}",
        viewer_root.join(".sdks").join("dlss5").display()
    );
}
