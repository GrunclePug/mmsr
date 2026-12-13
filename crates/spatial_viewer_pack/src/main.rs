//! CLI entrypoint for `spatial-viewer-pack`.

use std::path::PathBuf;

use anyhow::{anyhow, bail, Result};
use spatial_viewer_pack::{
    check_bundled_with_forbid, pack_guest, verify_file_with_forbid, PackOptions,
};

fn main() -> Result<()> {
    if let Some(code) = spatial_viewer_pack::pack::maybe_run_rustc_wrapper() {
        std::process::exit(code);
    }
    spatial_viewer_pack::pack::enable_rustc_wrapper();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(subcommand) = args.first().map(String::as_str) else {
        print_usage();
        bail!("missing subcommand (expected `pack`, `verify`, or `check-bundled`)");
    };

    match subcommand {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "pack" => cmd_pack(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        "check-bundled" => cmd_check_bundled(&args[1..]),
        other => {
            print_usage();
            bail!("unknown subcommand `{other}`");
        }
    }
}

fn cmd_pack(args: &[String]) -> Result<()> {
    let mut manifest_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut target_dir: Option<PathBuf> = None;
    let mut update_manifest: Option<PathBuf> = None;
    let mut module_id: Option<String> = None;
    let mut extra_forbidden: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest-path" => {
                i += 1;
                manifest_path = Some(PathBuf::from(next_arg(args, i, "--manifest-path")?));
            }
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(next_arg(args, i, "--out")?));
            }
            "--target-dir" => {
                i += 1;
                target_dir = Some(PathBuf::from(next_arg(args, i, "--target-dir")?));
            }
            "--update-manifest" => {
                i += 1;
                update_manifest = Some(PathBuf::from(next_arg(args, i, "--update-manifest")?));
            }
            "--module-id" => {
                i += 1;
                module_id = Some(next_arg(args, i, "--module-id")?.to_owned());
            }
            "--forbid" => {
                i += 1;
                extra_forbidden.push(next_arg(args, i, "--forbid")?.to_owned());
            }
            other => bail!("unexpected argument for `pack`: `{other}`"),
        }
        i += 1;
    }

    let opts = PackOptions {
        manifest_path: manifest_path
            .ok_or_else(|| anyhow!("missing `--manifest-path <Cargo.toml>`"))?,
        out_path: out_path.ok_or_else(|| anyhow!("missing `--out <dest.wasm>`"))?,
        target_dir,
        update_manifest,
        module_id,
        extra_forbidden,
    };

    let output = pack_guest(&opts)?;
    println!(
        "{}  {} ({} bytes)",
        output.verified.sha256,
        output.out_path.display(),
        output.verified.byte_len
    );
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<()> {
    let mut path: Option<PathBuf> = None;
    let mut expected_sha256: Option<String> = None;
    let mut extra_forbidden: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--sha256" => {
                i += 1;
                expected_sha256 = Some(next_arg(args, i, "--sha256")?.to_owned());
            }
            "--forbid" => {
                i += 1;
                extra_forbidden.push(next_arg(args, i, "--forbid")?.to_owned());
            }
            flag if flag.starts_with('-') => {
                bail!("unexpected option for `verify`: `{flag}`");
            }
            positional if path.is_none() => {
                path = Some(PathBuf::from(positional));
            }
            extra => bail!("unexpected positional argument for `verify`: `{extra}`"),
        }
        i += 1;
    }

    let path = path.ok_or_else(|| anyhow!("missing `<path.wasm>` argument"))?;
    let extra_refs: Vec<&str> = extra_forbidden.iter().map(String::as_str).collect();
    let verified = verify_file_with_forbid(&path, expected_sha256.as_deref(), &extra_refs)?;
    println!(
        "OK  {}  {} ({} bytes, {} fns, imports: [{}], exports: [{}])",
        verified.sha256,
        path.display(),
        verified.byte_len,
        verified.function_count,
        verified.imports.join(", "),
        verified.exports.join(", "),
    );
    Ok(())
}

fn cmd_check_bundled(args: &[String]) -> Result<()> {
    let mut viewer_root = PathBuf::from(".");
    let mut rebuild = false;
    let mut extra_forbidden: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--viewer-root" => {
                i += 1;
                viewer_root = PathBuf::from(next_arg(args, i, "--viewer-root")?);
            }
            "--rebuild" => {
                rebuild = true;
            }
            "--forbid" => {
                i += 1;
                extra_forbidden.push(next_arg(args, i, "--forbid")?.to_owned());
            }
            other => bail!("unexpected argument for `check-bundled`: `{other}`"),
        }
        i += 1;
    }

    let extra_refs: Vec<&str> = extra_forbidden.iter().map(String::as_str).collect();
    let reports = check_bundled_with_forbid(&viewer_root, rebuild, &extra_refs)?;
    for report in &reports {
        let mode = if report.rebuilt {
            "verified+rebuilt"
        } else {
            "verified"
        };
        println!(
            "OK [{mode}] {}::{}  {}  ({} bytes)",
            report.plugin_id, report.module_id, report.sha256, report.byte_len
        );
    }
    Ok(())
}

fn next_arg<'a>(args: &'a [String], index: usize, flag: &str) -> Result<&'a str> {
    args.get(index)
        .map(String::as_str)
        .ok_or_else(|| anyhow!("missing value after `{flag}`"))
}

fn print_usage() {
    eprintln!(
        "Usage:\n\
         \x20 spatial-viewer-pack pack --manifest-path <guest Cargo.toml> --out <dest.wasm> [--target-dir <dir>] [--update-manifest <spatial-plugin.toml>] [--module-id <id>] [--forbid <text>]...\n\
         \x20 spatial-viewer-pack verify <path.wasm> [--sha256 <expected>] [--forbid <text>]...\n\
         \x20 spatial-viewer-pack check-bundled [--viewer-root <dir>] [--rebuild] [--forbid <text>]..."
    );
}
