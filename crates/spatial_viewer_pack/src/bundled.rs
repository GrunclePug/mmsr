//! Bundled viewer-plugin manifest and artifact verifier (`check-bundled`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{anyhow, bail, Context, Result};

use crate::pack::{pack_guest, PackOptions};
use crate::verify::{is_sha256_hex, verify_file_with_forbid, SUPPORTED_WIT_WORLD};

static REBUILD_SEQ: AtomicU64 = AtomicU64::new(0);

/// Verification report for one bundled `[[viewer_modules]]` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundledCheckReport {
    pub plugin_id: String,
    pub module_id: String,
    pub wasm_path: PathBuf,
    pub sha256: String,
    pub byte_len: usize,
    pub rebuilt: bool,
}

/// Scans `<viewer_root>/plugins/*/spatial-plugin.toml` and verifies every declared
/// `[[viewer_modules]]` `.wasm` binary matches its pinned `sha256`, passes strict
/// component + zero-WASI + complexity + private-path checks, and (when `rebuild == true`)
/// cleanly rebuilds from `viewer-guest/Cargo.toml`.
pub fn check_bundled(viewer_root: &Path, rebuild: bool) -> Result<Vec<BundledCheckReport>> {
    check_bundled_with_forbid(viewer_root, rebuild, &[])
}

/// Same as [`check_bundled`], plus extra caller-supplied forbidden byte markers.
pub fn check_bundled_with_forbid(
    viewer_root: &Path,
    rebuild: bool,
    extra_forbidden: &[&str],
) -> Result<Vec<BundledCheckReport>> {
    let plugins_dir = viewer_root.join("plugins");
    if !plugins_dir.is_dir() {
        bail!(
            "plugins directory not found at `{}` (pass `--viewer-root <viewer dir>`)",
            plugins_dir.display()
        );
    }

    let mut plugin_dirs = Vec::new();
    for entry in std::fs::read_dir(&plugins_dir)
        .with_context(|| format!("failed to read `{}`", plugins_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() && path.join("spatial-plugin.toml").is_file() {
            plugin_dirs.push(path);
        }
    }
    plugin_dirs.sort();

    let mut reports = Vec::new();
    for plugin_dir in plugin_dirs {
        let manifest_path = plugin_dir.join("spatial-plugin.toml");
        let raw = std::fs::read_to_string(&manifest_path)
            .with_context(|| format!("failed to read `{}`", manifest_path.display()))?;
        let manifest: toml::Value = raw
            .parse()
            .with_context(|| format!("failed to parse `{}`", manifest_path.display()))?;

        let plugin_id = manifest
            .get("id")
            .and_then(toml::Value::as_str)
            .ok_or_else(|| anyhow!("missing `id` in `{}`", manifest_path.display()))?
            .to_owned();

        let Some(modules) = manifest
            .get("viewer_modules")
            .and_then(toml::Value::as_array)
        else {
            continue;
        };

        for module in modules {
            let module_id = module
                .get("id")
                .and_then(toml::Value::as_str)
                .ok_or_else(|| {
                    anyhow!(
                        "missing `viewer_modules.id` in `{}`",
                        manifest_path.display()
                    )
                })?
                .to_owned();

            let rel_path = module
                .get("path")
                .and_then(toml::Value::as_str)
                .ok_or_else(|| {
                    anyhow!("missing `viewer_modules.path` for `{plugin_id}::{module_id}`")
                })?;
            validate_rel_wasm_path(rel_path).with_context(|| {
                format!("invalid `viewer_modules.path` for `{plugin_id}::{module_id}`")
            })?;

            let wit_world = module
                .get("wit_world")
                .and_then(toml::Value::as_str)
                .unwrap_or(SUPPORTED_WIT_WORLD);
            if wit_world != SUPPORTED_WIT_WORLD {
                bail!(
                    "unsupported `wit_world` `{wit_world}` in `{plugin_id}::{module_id}` (expected `{SUPPORTED_WIT_WORLD}`)"
                );
            }

            let pinned_sha = module
                .get("sha256")
                .and_then(toml::Value::as_str)
                .ok_or_else(|| {
                    anyhow!("bundled viewer module `{plugin_id}::{module_id}` must pin `sha256`")
                })?;
            if !is_sha256_hex(pinned_sha) {
                bail!(
                    "invalid `sha256` `{pinned_sha}` in `{plugin_id}::{module_id}` (expected 64 lowercase hex)"
                );
            }

            let wasm_path = plugin_dir.join(rel_path);
            let verified = verify_file_with_forbid(&wasm_path, Some(pinned_sha), extra_forbidden)
                .with_context(|| {
                format!("bundled viewer module `{plugin_id}::{module_id}` failed verification")
            })?;

            let mut rebuilt = false;
            if rebuild {
                let guest_manifest = plugin_dir.join("viewer-guest").join("Cargo.toml");
                if guest_manifest.is_file() {
                    let seq = REBUILD_SEQ.fetch_add(1, Ordering::Relaxed);
                    let tmp_out = std::env::temp_dir().join(format!(
                        "spatial-viewer-pack-rebuild-{}-{}-{seq}.wasm",
                        module_id,
                        std::process::id()
                    ));
                    let pack_res = pack_guest(&PackOptions {
                        manifest_path: guest_manifest,
                        out_path: tmp_out.clone(),
                        target_dir: None,
                        update_manifest: None,
                        module_id: None,
                        extra_forbidden: extra_forbidden.iter().map(|s| (*s).to_owned()).collect(),
                    });
                    let _ = std::fs::remove_file(&tmp_out);
                    let output = pack_res.with_context(|| {
                        format!("deterministic rebuild failed for `{plugin_id}::{module_id}`")
                    })?;
                    if output.verified.sha256 != pinned_sha {
                        bail!(
                            "non-deterministic rebuild for `{plugin_id}::{module_id}`: pinned `{pinned_sha}`, rebuilt `{}`",
                            output.verified.sha256
                        );
                    }
                    rebuilt = true;
                }
            }

            reports.push(BundledCheckReport {
                plugin_id: plugin_id.clone(),
                module_id,
                wasm_path,
                sha256: verified.sha256,
                byte_len: verified.byte_len,
                rebuilt,
            });
        }
    }

    if reports.is_empty() {
        bail!(
            "no bundled `[[viewer_modules]]` found under `{}`",
            plugins_dir.display()
        );
    }

    Ok(reports)
}

fn validate_rel_wasm_path(path: &str) -> Result<()> {
    if path.is_empty()
        || !path.is_ascii()
        || path.starts_with('/')
        || path.ends_with('/')
        || path.contains('\\')
        || path.contains(':')
        || !path.ends_with(".wasm")
    {
        bail!("expected relative ASCII `.wasm` path, got `{path}`");
    }
    for seg in path.split('/') {
        if seg.is_empty() || matches!(seg, "." | "..") {
            bail!("path traversal or empty segment in `{path}`");
        }
    }
    Ok(())
}
