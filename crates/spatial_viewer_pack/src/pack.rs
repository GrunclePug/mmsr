//! Deterministic guest compilation, `wit-component` encoding, scrubbing, and atomic `.wasm` output.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use anyhow::{anyhow, bail, Context, Result};
use wit_component::ComponentEncoder;

use crate::verify::{
    strip_custom_sections, verify_component_bytes_with_extra_scan, VerifiedComponent,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static ENABLE_RUSTC_WRAPPER: AtomicBool = AtomicBool::new(false);

const RUSTC_WRAP_ENV: &str = "SPATIAL_VIEWER_PACK_RUSTC_WRAP";

/// Enables self-wrapping `RUSTC_WRAPPER` mode inside [`pack_guest`] (called by the CLI
/// entrypoint so `-C metadata` is normalized to path-independent values without re-entering
/// unit-test runner binaries).
pub fn enable_rustc_wrapper() {
    ENABLE_RUSTC_WRAPPER.store(true, Ordering::Relaxed);
}

/// When invoked as Cargo's `RUSTC_WRAPPER` (`SPATIAL_VIEWER_PACK_RUSTC_WRAP=1`), normalizes
/// Cargo's path-hashed `-C metadata=<hex>` flag on `wasm32-unknown-unknown` targets to
/// `<crate_name>-<CARGO_PKG_VERSION>` so `.wasm` output is bit-for-bit identical across
/// arbitrary checkout directory paths (monorepo, standalone subtree repo, and CI runners).
pub fn maybe_run_rustc_wrapper() -> Option<i32> {
    std::env::var_os(RUSTC_WRAP_ENV)?;
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let Some((rustc, rest)) = args.split_first() else {
        eprintln!("spatial-viewer-pack rustc wrapper: missing rustc path");
        return Some(2);
    };
    let pkg_version = std::env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0".to_owned());
    let rewritten = rewrite_wasm_rustc_args(rest, &pkg_version);

    let mut cmd = Command::new(rustc);
    cmd.args(&rewritten).env_remove(RUSTC_WRAP_ENV);

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let err = cmd.exec();
        eprintln!(
            "spatial-viewer-pack rustc wrapper: failed to exec `{}`: {err}",
            Path::new(rustc).display()
        );
        Some(127)
    }

    #[cfg(not(unix))]
    {
        match cmd.status() {
            Ok(status) => Some(status.code().unwrap_or(1)),
            Err(err) => {
                eprintln!(
                    "spatial-viewer-pack rustc wrapper: failed to spawn `{}`: {err}",
                    Path::new(rustc).display()
                );
                Some(127)
            }
        }
    }
}

/// Normalizes `-C metadata=<hash>` to `-C metadata=<crate_name>-<pkg_version>` for
/// `wasm32-unknown-unknown` invocations while leaving `-C extra-filename=...`, host
/// proc-macros, and probe commands (`rustc -vV`) completely untouched.
pub(crate) fn rewrite_wasm_rustc_args(args: &[OsString], pkg_version: &str) -> Vec<OsString> {
    let mut is_wasm = false;
    let mut crate_name: Option<String> = None;

    let mut idx = 0;
    while idx < args.len() {
        if args[idx] == "--target" && idx + 1 < args.len() {
            if args[idx + 1] == "wasm32-unknown-unknown" {
                is_wasm = true;
            }
            idx += 2;
            continue;
        }
        if args[idx] == "--crate-name" && idx + 1 < args.len() {
            if let Some(name) = args[idx + 1].to_str() {
                crate_name = Some(name.to_owned());
            }
            idx += 2;
            continue;
        }
        idx += 1;
    }

    let Some(crate_name) = crate_name.filter(|_| is_wasm) else {
        return args.to_vec();
    };

    let normalized = format!("{crate_name}-{pkg_version}");
    let mut out = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-C" && i + 1 < args.len() {
            if let Some(val) = args[i + 1].to_str() {
                if val.starts_with("metadata=") {
                    out.push(OsString::from("-C"));
                    out.push(OsString::from(format!("metadata={normalized}")));
                    i += 2;
                    continue;
                }
            }
        }
        if let Some(arg_str) = args[i].to_str() {
            if arg_str.starts_with("-Cmetadata=") {
                out.push(OsString::from(format!("-Cmetadata={normalized}")));
                i += 1;
                continue;
            }
        }
        out.push(args[i].clone());
        i += 1;
    }
    out
}

/// Options controlling [`pack_guest`].
#[derive(Debug, Clone)]
pub struct PackOptions {
    pub manifest_path: PathBuf,
    pub out_path: PathBuf,
    pub target_dir: Option<PathBuf>,
    pub update_manifest: Option<PathBuf>,
    pub module_id: Option<String>,
    pub extra_forbidden: Vec<String>,
}

/// Output produced by [`pack_guest`].
#[derive(Debug, Clone)]
pub struct PackOutput {
    pub out_path: PathBuf,
    pub verified: VerifiedComponent,
}

/// Compiles a Rust viewer-plugin guest crate to `wasm32-unknown-unknown --release`,
/// encodes it into a `spatial:viewer/plugin@1.0.0` WebAssembly Component, strips all
/// custom/debug/name/producers sections, verifies zero-WASI & clean byte-scan,
/// writes atomically with `0o644` permissions, and optionally pins its SHA-256 in
/// `spatial-plugin.toml`.
pub fn pack_guest(opts: &PackOptions) -> Result<PackOutput> {
    let manifest_path = std::fs::canonicalize(&opts.manifest_path).with_context(|| {
        format!(
            "guest Cargo.toml not found: `{}`",
            opts.manifest_path.display()
        )
    })?;
    let guest_dir = manifest_path
        .parent()
        .ok_or_else(|| anyhow!("invalid guest manifest path: `{}`", manifest_path.display()))?;

    let lib_name = resolve_guest_lib_name(&manifest_path)?;
    let target_dir = match &opts.target_dir {
        Some(dir) => dir.clone(),
        None => std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| guest_dir.join("target")),
    };

    let (encoded_rustflags, extra_forbidden) = build_deterministic_rustflags(guest_dir);

    let mut cmd = Command::new("cargo");
    cmd.current_dir(guest_dir)
        .arg("build")
        .arg("--manifest-path")
        .arg(&manifest_path);
    if guest_dir.join("Cargo.lock").is_file() {
        cmd.arg("--locked");
    }
    cmd.arg("--target")
        .arg("wasm32-unknown-unknown")
        .arg("--release")
        .arg("--target-dir")
        .arg(&target_dir)
        .env("CARGO_INCREMENTAL", "0")
        .env("CARGO_ENCODED_RUSTFLAGS", &encoded_rustflags)
        .env_remove("RUSTFLAGS");

    if ENABLE_RUSTC_WRAPPER.load(Ordering::Relaxed) {
        if let Ok(exe) = std::env::current_exe() {
            cmd.env("RUSTC_WRAPPER", exe)
                .env(RUSTC_WRAP_ENV, "1")
                .env_remove("RUSTC_WORKSPACE_WRAPPER");
        }
    }

    let status = cmd.status().context("failed to execute `cargo build`")?;
    if !status.success() {
        bail!(
            "`cargo build --target wasm32-unknown-unknown --release` failed for `{}` (ensure `rustup target add wasm32-unknown-unknown` is installed)",
            manifest_path.display()
        );
    }

    let core_wasm_path = target_dir
        .join("wasm32-unknown-unknown")
        .join("release")
        .join(format!("{lib_name}.wasm"));
    let core_bytes = std::fs::read(&core_wasm_path).with_context(|| {
        format!(
            "compiled core Wasm artifact not found at `{}` (ensure crate sets `crate-type = [\"cdylib\", ...]`) ",
            core_wasm_path.display()
        )
    })?;

    let component_bytes = ComponentEncoder::default()
        .module(&core_bytes)
        .context("failed to load core module into wit-component encoder")?
        .validate(true)
        .encode()
        .context("failed to encode WebAssembly Component")?;

    let scrubbed = strip_custom_sections(&component_bytes)
        .context("failed to strip custom sections from WebAssembly Component")?;

    let mut extra_refs: Vec<&str> = extra_forbidden.iter().map(String::as_str).collect();
    extra_refs.extend(opts.extra_forbidden.iter().map(String::as_str));
    let verified = verify_component_bytes_with_extra_scan(&scrubbed, &extra_refs)
        .context("packed WebAssembly Component failed verification")?;

    write_atomic_0644(&opts.out_path, &scrubbed)?;

    if let Some(plugin_manifest) = &opts.update_manifest {
        update_manifest_sha256(plugin_manifest, opts.module_id.as_deref(), &verified.sha256)?;
    }

    Ok(PackOutput {
        out_path: opts.out_path.clone(),
        verified,
    })
}

fn resolve_guest_lib_name(manifest_path: &Path) -> Result<String> {
    let raw = std::fs::read_to_string(manifest_path)
        .with_context(|| format!("failed to read `{}`", manifest_path.display()))?;
    let doc: toml::Value = raw
        .parse()
        .with_context(|| format!("failed to parse `{}`", manifest_path.display()))?;
    let raw_name = doc
        .get("lib")
        .and_then(|lib| lib.get("name"))
        .and_then(toml::Value::as_str)
        .or_else(|| {
            doc.get("package")
                .and_then(|pkg| pkg.get("name"))
                .and_then(toml::Value::as_str)
        })
        .ok_or_else(|| {
            anyhow!(
                "missing `[package].name` or `[lib].name` in `{}`",
                manifest_path.display()
            )
        })?;
    Ok(raw_name.replace('-', "_"))
}

fn build_deterministic_rustflags(guest_dir: &Path) -> (String, Vec<String>) {
    let mut remaps: Vec<(String, &'static str)> = Vec::new();
    let mut forbidden_env: BTreeSet<String> = BTreeSet::new();

    let push_path = |remaps: &mut Vec<(String, &'static str)>,
                     forbidden: &mut BTreeSet<String>,
                     path: &Path,
                     target: &'static str,
                     record_forbidden: bool| {
        let mut variants = Vec::new();
        variants.push(path.to_path_buf());
        if let Ok(canon) = std::fs::canonicalize(path) {
            if canon != path {
                variants.push(canon);
            }
        }
        for variant in variants {
            let s = variant.to_string_lossy().into_owned();
            if s.is_empty() {
                continue;
            }
            if record_forbidden && s.len() >= 6 {
                forbidden.insert(s.clone());
            }
            remaps.push((s, target));
        }
    };

    // Broadest prefixes first; rustc applies the last matching `--remap-path-prefix`.
    if let Ok(home) = std::env::var("HOME") {
        let home_path = PathBuf::from(&home);
        push_path(&mut remaps, &mut forbidden_env, &home_path, "/user", true);
        let default_cargo = home_path.join(".cargo");
        push_path(
            &mut remaps,
            &mut forbidden_env,
            &default_cargo,
            "/cargo",
            true,
        );
        let default_rustup = home_path.join(".rustup");
        push_path(
            &mut remaps,
            &mut forbidden_env,
            &default_rustup,
            "/rustup",
            true,
        );
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let profile_path = PathBuf::from(&profile);
        push_path(
            &mut remaps,
            &mut forbidden_env,
            &profile_path,
            "/user",
            true,
        );
    }
    if let Ok(cargo_home) = std::env::var("CARGO_HOME") {
        push_path(
            &mut remaps,
            &mut forbidden_env,
            Path::new(&cargo_home),
            "/cargo",
            true,
        );
    }
    if let Ok(rustup_home) = std::env::var("RUSTUP_HOME") {
        push_path(
            &mut remaps,
            &mut forbidden_env,
            Path::new(&rustup_home),
            "/rustup",
            true,
        );
    }

    // Walk ancestors for workspace / git repository roots (broadest ancestor first).
    // Automatically forbid enclosing git root / worktree path prefixes above the viewer
    // workspace so private parent repository names can never leak into public `.wasm` blobs.
    let mut ancestors: Vec<PathBuf> = guest_dir
        .ancestors()
        .skip(1)
        .map(Path::to_path_buf)
        .collect();
    ancestors.reverse();
    for anc in ancestors {
        let is_git_root = anc.join(".git").exists();
        let is_cargo_root = anc.join("Cargo.toml").exists();
        if is_git_root {
            if !is_cargo_root {
                push_path(&mut remaps, &mut forbidden_env, &anc, "/repo", true);
            }
            if let Some(parent_name) = anc
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
            {
                if parent_name.len() >= 6
                    && !matches!(parent_name, "worktrees" | "projects" | "repos")
                {
                    forbidden_env.insert(parent_name.to_owned());
                }
            }
            if let Some(repo_name) = anc.file_name().and_then(|n| n.to_str()) {
                if repo_name.len() >= 6 && !matches!(repo_name, "viewer") {
                    forbidden_env.insert(repo_name.to_owned());
                }
            }
        }
        // Always map the enclosing Cargo workspace root to `/workspace` even when `.git`
        // lives in the same directory (standalone public repo layout).
        if is_cargo_root {
            push_path(&mut remaps, &mut forbidden_env, &anc, "/workspace", true);
        }
    }
    push_path(&mut remaps, &mut forbidden_env, guest_dir, "/guest", true);

    let mut flags: Vec<String> = Vec::new();
    let mut seen_flags = BTreeSet::new();
    for (from, to) in remaps {
        let flag = format!("--remap-path-prefix={from}={to}");
        if seen_flags.insert(flag.clone()) {
            flags.push(flag);
        }
    }
    flags.push("-C".to_owned());
    flags.push("strip=symbols".to_owned());
    flags.push("-C".to_owned());
    flags.push("debuginfo=0".to_owned());
    flags.push("-C".to_owned());
    flags.push("panic=abort".to_owned());

    // CARGO_ENCODED_RUSTFLAGS uses ASCII Unit Separator (0x1f).
    (flags.join("\x1f"), forbidden_env.into_iter().collect())
}

/// Atomically writes `bytes` to `dest` with `0o644` (non-executable) permissions on Unix.
pub fn write_atomic_0644(dest: &Path, bytes: &[u8]) -> Result<()> {
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)
        .with_context(|| format!("failed to create directory `{}`", parent.display()))?;

    let file_name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| anyhow!("invalid output filename: `{}`", dest.display()))?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(
        ".{file_name}.pack-tmp-{}-{seq}",
        std::process::id()
    ));

    let write_res = (|| -> Result<()> {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp_path)
            .with_context(|| format!("failed to create temp file `{}`", tmp_path.display()))?;
        file.write_all(bytes)
            .with_context(|| format!("failed to write `{}`", tmp_path.display()))?;
        file.sync_all()
            .with_context(|| format!("failed to flush `{}`", tmp_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = std::fs::Permissions::from_mode(0o644);
            std::fs::set_permissions(&tmp_path, perms)
                .with_context(|| format!("failed to chmod 0644 `{}`", tmp_path.display()))?;
        }
        std::fs::rename(&tmp_path, dest).with_context(|| {
            format!(
                "failed to atomically rename `{}` to `{}`",
                tmp_path.display(),
                dest.display()
            )
        })?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_res
}

/// Updates the `sha256 = "..."` entry for a `[[viewer_modules]]` block inside `spatial-plugin.toml`
/// while preserving comments and surrounding formatting.
pub fn update_manifest_sha256(
    manifest_path: &Path,
    module_id: Option<&str>,
    new_sha256: &str,
) -> Result<()> {
    if !crate::verify::is_sha256_hex(new_sha256) {
        bail!(
            "invalid sha256 digest `{new_sha256}` (expected 64 lowercase hexadecimal characters)"
        );
    }
    let raw = std::fs::read_to_string(manifest_path)
        .with_context(|| format!("failed to read `{}`", manifest_path.display()))?;
    let mut lines: Vec<String> = raw.lines().map(ToOwned::to_owned).collect();
    let had_trailing_newline = raw.ends_with('\n');

    struct ModuleBlock {
        id: Option<String>,
        sha_line_idx: Option<usize>,
    }

    let mut blocks: Vec<ModuleBlock> = Vec::new();
    let mut in_module_top = false;

    for (idx, line) in lines.iter().enumerate() {
        let trimmed = strip_toml_comment(line).trim();
        if trimmed == "[[viewer_modules]]" {
            blocks.push(ModuleBlock {
                id: None,
                sha_line_idx: None,
            });
            in_module_top = true;
            continue;
        }
        if trimmed.starts_with('[') {
            // Stay attached to the current `[[viewer_modules]]` block across subtables
            // like `[viewer_modules.limits]`, but only read top-level `id`/`sha256` keys.
            in_module_top = false;
            continue;
        }
        if !in_module_top {
            continue;
        }
        let Some(current) = blocks.last_mut() else {
            continue;
        };
        if let Some((key, val)) = trimmed.split_once('=') {
            let key = key.trim();
            let val = val.trim();
            if key == "id" {
                if let Some(parsed) = parse_toml_string_literal(val) {
                    current.id = Some(parsed);
                }
            } else if key == "sha256" {
                current.sha_line_idx = Some(idx);
            }
        }
    }

    let matching: Vec<usize> = blocks
        .into_iter()
        .filter(|block| match module_id {
            Some(target) => block.id.as_deref() == Some(target),
            None => true,
        })
        .filter_map(|block| block.sha_line_idx)
        .collect();

    if matching.is_empty() {
        bail!(
            "no matching `[[viewer_modules]]` `sha256` field found in `{}`",
            manifest_path.display()
        );
    }
    if matching.len() > 1 {
        bail!(
            "multiple `[[viewer_modules]]` entries in `{}`; pass `--module-id <id>`",
            manifest_path.display()
        );
    }

    let idx = matching[0];
    lines[idx] = format!("sha256 = \"{new_sha256}\"");
    let mut updated = lines.join("\n");
    if had_trailing_newline {
        updated.push('\n');
    }
    write_atomic_0644(manifest_path, updated.as_bytes())?;
    Ok(())
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if in_double {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else if ch == '"' {
            in_double = true;
        } else if ch == '\'' {
            in_single = true;
        } else if ch == '#' {
            return &line[..idx];
        }
    }
    line
}

fn parse_toml_string_literal(raw: &str) -> Option<String> {
    let is_double = raw.starts_with('"') && raw.ends_with('"');
    let is_single = raw.starts_with('\'') && raw.ends_with('\'');
    if raw.len() >= 2 && (is_double || is_single) {
        Some(raw[1..raw.len() - 1].to_owned())
    } else {
        None
    }
}
