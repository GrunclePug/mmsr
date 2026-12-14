// Shared deterministic 128-bit FNV-1a UI gallery stamp computation.
// Included by both `spatial_viewer_ui::gallery_stamp` and `spatial_viewer/build.rs`
// so the compile-time embedded stamp and runtime freshness check can never drift.

fn compute_ui_stamp_with_visitor(
    viewer_root: &std::path::Path,
    mut on_input: impl FnMut(&std::path::Path),
) -> std::io::Result<String> {
    let mut files = Vec::new();
    for rel_dir in [
        "crates/spatial_viewer_ui/src",
        "crates/spatial_theme/src",
        "crates/spatial_viewer/src",
        "assets/fonts",
        "assets/icons",
    ] {
        let dir = viewer_root.join(rel_dir);
        if dir.is_dir() {
            on_input(&dir);
            collect_stamp_files(&dir, &mut files, &mut on_input)?;
        }
    }
    let lock_file = viewer_root.join("Cargo.lock");
    if lock_file.is_file() {
        on_input(&lock_file);
        files.push(lock_file);
    }
    files.sort();

    // Two independent 64-bit FNV-1a lanes for 128-bit collision resistance.
    const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;

    let mix = |h1: &mut u64, h2: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h1 ^= u64::from(b);
            *h1 = h1.wrapping_mul(FNV_PRIME);
            *h2 ^= u64::from(b.rotate_left(3));
            *h2 = h2.wrapping_mul(FNV_PRIME);
        }
    };

    for path in files {
        let rel = path
            .strip_prefix(viewer_root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        mix(&mut h1, &mut h2, rel.as_bytes());
        mix(&mut h1, &mut h2, &[0]);
        let bytes = std::fs::read(&path)?;
        mix(&mut h1, &mut h2, &bytes);
        mix(&mut h1, &mut h2, &[0xff]);
    }
    Ok(format!("{h1:016x}{h2:016x}"))
}

fn collect_stamp_files(
    dir: &std::path::Path,
    out: &mut Vec<std::path::PathBuf>,
    on_input: &mut impl FnMut(&std::path::Path),
) -> std::io::Result<()> {
    let mut entries: Vec<std::path::PathBuf> = std::fs::read_dir(dir)?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<std::io::Result<_>>()?;
    entries.sort();
    for path in entries {
        if path.is_dir() {
            on_input(&path);
            collect_stamp_files(&path, out, on_input)?;
        } else if path.is_file() {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !name.ends_with("tests.rs") {
                on_input(&path);
                out.push(path);
            }
        }
    }
    Ok(())
}
