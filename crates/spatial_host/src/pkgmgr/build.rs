//! Locked builds with a scrubbed environment, toolchain detection and
//! packaging checks for plugins that are built from source.

use std::ffi::OsString;
use std::io::{BufRead, BufReader, Read};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use spatial_api::PluginRuntimeKind;
use spatial_plugin_protocol::{CanonicalPluginId, PluginManifest};

/// What a long-running step reports back to its caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tick {
    /// One line of tool output.
    Line(String),
    /// Nothing happened for a few seconds; the step is still alive.
    Idle,
}

/// Receives ticks; returning `false` cancels the step.
pub type TickFn<'a> = &'a mut dyn FnMut(Tick) -> bool;

const IDLE_TICK: Duration = Duration::from_secs(5);
const TAIL_LINES: usize = 60;

/// Variables a build or plugin process may inherit. Everything else —
/// notably every credential variable — is dropped.
const INHERITED: &[&str] = &[
    "PATH",
    "PATHEXT",
    "HOME",
    "USERPROFILE",
    "TMPDIR",
    "TMP",
    "TEMP",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "CARGO_HOME",
    "RUSTUP_HOME",
    "RUSTUP_TOOLCHAIN",
    "GOPATH",
    "GOROOT",
    "GOCACHE",
    "GOMODCACHE",
    "GOPROXY",
    "GOSUMDB",
    "UV_CACHE_DIR",
    "UV_PYTHON_INSTALL_DIR",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "XDG_CONFIG_HOME",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
];

fn looks_secret(name: &str) -> bool {
    [
        "TOKEN",
        "SECRET",
        "PASSWORD",
        "CREDENTIAL",
        "ASKPASS",
        "SSH_",
    ]
    .iter()
    .any(|word| name.contains(word))
}

/// The subset of `vars` a build may see.
pub fn scrubbed_env(
    vars: impl IntoIterator<Item = (OsString, OsString)>,
) -> Vec<(OsString, OsString)> {
    vars.into_iter()
        .filter(|(name, _)| {
            let upper = name.to_string_lossy().to_ascii_uppercase();
            INHERITED.contains(&upper.as_str()) && !looks_secret(&upper)
        })
        .collect()
}

/// A command that starts from an empty environment holding only the scrubbed
/// subset of `vars`.
pub fn scrubbed_command(
    program: impl AsRef<std::ffi::OsStr>,
    vars: impl IntoIterator<Item = (OsString, OsString)>,
) -> Command {
    let mut command = Command::new(program);
    command.env_clear().envs(scrubbed_env(vars));
    command
}

/// Whether `name` is an executable file somewhere on `PATH`.
pub fn on_path(name: &str) -> bool {
    let Some(path) = std::env::var_os("PATH") else {
        return false;
    };
    let suffixes: &[&str] = if cfg!(windows) {
        &["", ".exe", ".cmd", ".bat"]
    } else {
        &[""]
    };
    std::env::split_paths(&path).any(|directory| {
        suffixes.iter().any(|suffix| {
            let candidate = directory.join(format!("{name}{suffix}"));
            candidate.is_file() && is_executable(&candidate)
        })
    })
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.metadata()
        .is_ok_and(|metadata| metadata.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn is_executable(_path: &Path) -> bool {
    true
}

/// The file a plugin's `entry` names inside its directory. A built-in's
/// native (Rust or Go) executable on Windows always ends in `.exe`, so
/// installing, checking and starting an update all use one exact path and
/// Windows never picks a different file by appending the suffix itself. Other
/// plugins keep `entry` exactly as written, as their installs always have.
pub fn executable_entry(id: &CanonicalPluginId, manifest: &PluginManifest) -> Result<PathBuf> {
    if !manifest.has_host_worker() {
        bail!("Wasm plugins run in the viewer sandbox and have no host worker executable");
    }
    native_entry(
        id.is_builtin(),
        manifest.runtime,
        &manifest.entry,
        cfg!(windows),
    )
}

fn native_entry(
    builtin: bool,
    runtime: PluginRuntimeKind,
    entry: &str,
    windows: bool,
) -> Result<PathBuf> {
    let path = PathBuf::from(entry);
    let native = matches!(runtime, PluginRuntimeKind::Rust | PluginRuntimeKind::Go);
    if !builtin || !windows || !native {
        return Ok(path);
    }
    match path.extension() {
        None => {
            let mut name = path.into_os_string();
            name.push(".exe");
            Ok(PathBuf::from(name))
        }
        Some(extension) if extension.eq_ignore_ascii_case("exe") => Ok(path),
        Some(_) => bail!("The Windows executable `{entry}` must end in .exe or have no extension"),
    }
}

/// The build recipe recorded in the lockfile for a runtime.
pub fn recipe(runtime: PluginRuntimeKind, entry: &str, prebuilt: bool) -> String {
    if prebuilt {
        return "prebuilt-asset".to_owned();
    }
    match runtime {
        PluginRuntimeKind::Rust => "cargo build --release --locked".to_owned(),
        PluginRuntimeKind::Go => format!("go build -mod=readonly -o {entry} ."),
        PluginRuntimeKind::Python => "uv sync --frozen --no-dev".to_owned(),
        PluginRuntimeKind::Luau | PluginRuntimeKind::Wasm | PluginRuntimeKind::Unknown => {
            "none".to_owned()
        }
    }
}

/// The build recipe recorded in the lockfile for a manifest, distinguishing
/// viewer-only Wasm plugins that fetch remote `.wasm` release assets.
pub fn recipe_for_manifest(manifest: &PluginManifest, prebuilt: bool) -> String {
    if !manifest.has_host_worker() {
        return if manifest.viewer_modules.iter().any(|m| m.url.is_some()) {
            "prebuilt-wasm-asset".to_owned()
        } else {
            "none".to_owned()
        };
    }
    recipe(manifest.runtime, &manifest.entry, prebuilt)
}

/// The toolchains a manifest needs on `PATH`; a verified prebuilt asset or
/// viewer-only Wasm plugin needs no compiler.
pub fn required_tools(manifest: &PluginManifest, prebuilt: bool) -> Vec<String> {
    let mut tools: Vec<String> = manifest.requires.keys().cloned().collect();
    if !prebuilt && manifest.has_host_worker() {
        tools.push(
            match manifest.runtime {
                PluginRuntimeKind::Rust => "cargo",
                PluginRuntimeKind::Go => "go",
                PluginRuntimeKind::Python => "uv",
                PluginRuntimeKind::Luau | PluginRuntimeKind::Wasm | PluginRuntimeKind::Unknown => {
                    ""
                }
            }
            .to_owned(),
        );
    } else if prebuilt {
        tools.retain(|tool| tool != "cargo" && tool != "go");
    }
    tools.retain(|tool| !tool.is_empty());
    tools.sort();
    tools.dedup();
    tools
}

pub fn install_hint(tool: &str) -> &'static str {
    match tool {
        "git" => "Install git (https://git-scm.com/downloads) and make sure it is on PATH.",
        "cargo" => "Install Rust with rustup (https://rustup.rs) and make sure cargo is on PATH.",
        "go" => "Install Go (https://go.dev/dl) and make sure go is on PATH.",
        "uv" | "python" => "Install uv (https://docs.astral.sh/uv) and make sure uv is on PATH.",
        "ffmpeg" => {
            "Install ffmpeg (https://ffmpeg.org/download.html) and make sure it is on PATH."
        }
        _ => "Install it and make sure it is on PATH.",
    }
}

/// One plugin to build.
pub struct BuildJob<'a> {
    pub id: &'a CanonicalPluginId,
    pub manifest: &'a PluginManifest,
    /// Directory holding the manifest.
    pub dir: &'a Path,
    pub deadline: Instant,
    pub tick: TickFn<'a>,
}

/// Turns a fetched source tree into a runnable plugin.
pub trait Builder: Send + Sync {
    fn has_tool(&self, name: &str) -> bool {
        on_path(name)
    }
    fn build(&self, job: &mut BuildJob<'_>) -> Result<()>;
}

/// Runs the locked toolchain commands with a scrubbed environment.
#[derive(Debug, Default)]
pub struct CommandBuilder;

impl Builder for CommandBuilder {
    fn build(&self, job: &mut BuildJob<'_>) -> Result<()> {
        let (program, args): (&str, Vec<String>) = match job.manifest.runtime {
            PluginRuntimeKind::Rust => (
                "cargo",
                ["build", "--release", "--locked"]
                    .map(String::from)
                    .to_vec(),
            ),
            PluginRuntimeKind::Go => {
                let output = executable_entry(job.id, job.manifest)?;
                if let Some(parent) = job.dir.join(&output).parent() {
                    std::fs::create_dir_all(parent)?;
                }
                (
                    "go",
                    vec![
                        "build".into(),
                        "-mod=readonly".into(),
                        "-o".into(),
                        output.to_string_lossy().into_owned(),
                        ".".into(),
                    ],
                )
            }
            PluginRuntimeKind::Python => (
                "uv",
                ["sync", "--frozen", "--no-dev"].map(String::from).to_vec(),
            ),
            PluginRuntimeKind::Luau | PluginRuntimeKind::Wasm => return Ok(()),
            PluginRuntimeKind::Unknown => bail!("Unsupported plugin runtime"),
        };
        let mut command = scrubbed_command(program, std::env::vars_os());
        command.args(&args).current_dir(job.dir);
        let mut tail = Vec::new();
        let status = run_streaming(command, job.deadline, &mut *job.tick, &mut tail)
            .with_context(|| format!("Run {program}"))?;
        if status.success() {
            return Ok(());
        }
        let culprit = failing_dependency(job.manifest.runtime, &tail)
            .map(|name| format!(" while fetching dependency `{name}`"))
            .unwrap_or_default();
        let shown: Vec<_> = tail.iter().rev().take(8).rev().cloned().collect();
        Err(anyhow!(
            "`{program} {}` failed for {}{culprit} ({status}). Private dependencies cannot be \
             fetched because build credentials are withheld.\n{}",
            args.join(" "),
            job.id,
            shown.join("\n")
        ))
    }
}

/// Runs `command`, streaming its output lines to `tick`, until it exits, the
/// deadline passes or `tick` asks for cancellation.
pub fn run_streaming(
    mut command: Command,
    deadline: Instant,
    tick: TickFn<'_>,
    tail: &mut Vec<String>,
) -> Result<ExitStatus> {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let mut child = command.spawn()?;
    let (send, lines) = mpsc::channel::<String>();
    let pipes: [Option<Box<dyn Read + Send>>; 2] = [
        child.stdout.take().map(|pipe| Box::new(pipe) as _),
        child.stderr.take().map(|pipe| Box::new(pipe) as _),
    ];
    let mut readers = Vec::new();
    for pipe in pipes.into_iter().flatten() {
        let send = send.clone();
        readers.push(thread::spawn(move || {
            for line in BufReader::new(pipe).lines().map_while(Result::ok) {
                if send.send(line).is_err() {
                    return;
                }
            }
        }));
    }
    drop(send);
    let mut last_activity = Instant::now();
    let mut exited = None;
    let mut disconnected = false;
    let kill = |child: &mut std::process::Child| {
        #[cfg(unix)]
        // The child leads its own process group.
        unsafe {
            libc::kill(-(child.id() as i32), libc::SIGKILL);
        }
        let _ = child.kill();
        let _ = child.wait();
    };
    loop {
        if disconnected {
            thread::sleep(
                deadline
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(10)),
            );
            if last_activity.elapsed() >= IDLE_TICK {
                last_activity = Instant::now();
                if !tick(Tick::Idle) {
                    if exited.is_none() {
                        kill(&mut child);
                    }
                    bail!("Cancelled");
                }
            }
        } else {
            let wait = deadline
                .saturating_duration_since(Instant::now())
                .min(Duration::from_millis(200));
            match lines.recv_timeout(wait) {
                Ok(line) => {
                    last_activity = Instant::now();
                    if tail.len() >= TAIL_LINES {
                        tail.remove(0);
                    }
                    tail.push(line.clone());
                    if !tick(Tick::Line(line)) {
                        if exited.is_none() {
                            kill(&mut child);
                        }
                        bail!("Cancelled");
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if last_activity.elapsed() >= IDLE_TICK {
                        last_activity = Instant::now();
                        if !tick(Tick::Idle) {
                            if exited.is_none() {
                                kill(&mut child);
                            }
                            bail!("Cancelled");
                        }
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    disconnected = true;
                }
            }
        }
        if exited.is_none() {
            exited = child.try_wait()?;
        }
        if let Some(status) = exited.filter(|_| disconnected) {
            for reader in readers {
                let _ = reader.join();
            }
            return Ok(status);
        }
        if Instant::now() >= deadline {
            if exited.is_none() {
                kill(&mut child);
            }
            bail!("Timed out");
        }
    }
}

fn first_quoted(line: &str) -> Option<String> {
    let start = line.find('`')? + 1;
    let end = line[start..].find('`')? + start;
    Some(line[start..end].to_owned())
}

/// Names the dependency a failed locked build could not fetch, from the tail
/// of its output.
pub fn failing_dependency(runtime: PluginRuntimeKind, tail: &[String]) -> Option<String> {
    tail.iter().find_map(|line| {
        let lower = line.to_ascii_lowercase();
        match runtime {
            PluginRuntimeKind::Rust => [
                "failed to get `",
                "failed to load source for dependency `",
                "failed to download `",
                "no matching package named `",
            ]
            .iter()
            .any(|marker| lower.contains(marker))
            .then(|| first_quoted(line))
            .flatten(),
            PluginRuntimeKind::Go => {
                let rest = line.strip_prefix("go: ")?;
                let reading = rest.contains(": reading ")
                    || rest.contains("terminal prompts disabled")
                    || rest.contains("invalid version")
                    || rest.contains("could not read Username");
                if let Some(path) = rest
                    .strip_prefix("module ")
                    .or_else(|| rest.strip_prefix("cannot find module providing package "))
                {
                    return path
                        .split([':', ' '])
                        .next()
                        .map(|name| name.split('@').next().unwrap_or(name).to_owned());
                }
                (reading && !rest.starts_with("downloading"))
                    .then(|| rest.split([':', ' ']).next().unwrap_or(rest))
                    .map(|name| name.split('@').next().unwrap_or(name).to_owned())
            }
            PluginRuntimeKind::Python => {
                if lower.contains("failed to download")
                    || lower.contains("failed to fetch")
                    || lower.contains("failed to resolve")
                {
                    first_quoted(line)
                } else if let Some(index) = lower.find(" was not found in the package registry") {
                    line[..index]
                        .rsplit(' ')
                        .next()
                        .map(|name| name.trim_matches('`').to_owned())
                } else {
                    None
                }
            }
            _ => None,
        }
    })
}

fn escapes(path: &str) -> bool {
    let path = Path::new(path);
    path.is_absolute()
        || path.has_root()
        || path
            .components()
            .any(|component| matches!(component, Component::ParentDir | Component::Prefix(_)))
}

fn path_dependencies(table: &toml::Table, found: &mut Vec<String>) {
    for key in ["dependencies", "dev-dependencies", "build-dependencies"] {
        let Some(dependencies) = table.get(key).and_then(toml::Value::as_table) else {
            continue;
        };
        for (name, spec) in dependencies {
            if let Some(path) = spec.get("path").and_then(toml::Value::as_str) {
                if escapes(path) {
                    found.push(format!("{name} (path `{path}`)"));
                }
            }
        }
    }
    if let Some(targets) = table.get("target").and_then(toml::Value::as_table) {
        for target in targets.values().filter_map(toml::Value::as_table) {
            path_dependencies(target, found);
        }
    }
    if let Some(workspace) = table.get("workspace").and_then(toml::Value::as_table) {
        path_dependencies(workspace, found);
    }
    if let Some(patches) = table.get("patch").and_then(toml::Value::as_table) {
        for registry in patches.values().filter_map(toml::Value::as_table) {
            for (name, spec) in registry {
                if let Some(path) = spec.get("path").and_then(toml::Value::as_str) {
                    if escapes(path) {
                        found.push(format!("[patch] {name} (path `{path}`)"));
                    }
                }
            }
        }
    }
}

/// Checks that a source tree builds on its own, with locked dependencies and
/// nothing outside its directory.
pub fn validate_packaging(runtime: PluginRuntimeKind, dir: &Path) -> Result<()> {
    match runtime {
        PluginRuntimeKind::Rust => {
            let raw = std::fs::read_to_string(dir.join("Cargo.toml"))
                .context("A Rust plugin needs a Cargo.toml next to its manifest")?;
            let cargo: toml::Table = toml::from_str(&raw).context("Parse Cargo.toml")?;
            if !dir.join("Cargo.lock").is_file() {
                bail!("A Rust plugin must ship its own Cargo.lock");
            }
            if !cargo.contains_key("workspace") {
                bail!("A Rust plugin must detach from any parent workspace with an empty [workspace] table");
            }
            let mut escaping = Vec::new();
            path_dependencies(&cargo, &mut escaping);
            if !escaping.is_empty() {
                bail!(
                    "A Rust plugin must be self-contained; these dependencies reach outside it: {}",
                    escaping.join(", ")
                );
            }
        }
        PluginRuntimeKind::Go => {
            let raw = std::fs::read_to_string(dir.join("go.mod"))
                .context("A Go plugin needs a go.mod next to its manifest")?;
            for line in raw.lines() {
                if let Some((_, target)) = line.split_once("=>") {
                    let target = target.split_whitespace().next().unwrap_or_default();
                    if (target.starts_with('.') || target.starts_with('/')) && escapes(target) {
                        bail!("A Go plugin must be self-contained; replace target `{target}` reaches outside it");
                    }
                }
            }
        }
        PluginRuntimeKind::Python => {
            if !dir.join("pyproject.toml").is_file() || !dir.join("uv.lock").is_file() {
                bail!("A Python plugin needs a pyproject.toml and a uv.lock next to its manifest");
            }
        }
        PluginRuntimeKind::Luau | PluginRuntimeKind::Wasm | PluginRuntimeKind::Unknown => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn native_entries_name_one_exact_windows_executable() {
        let rust = PluginRuntimeKind::Rust;
        let entry = |raw: &str, windows: bool| native_entry(true, rust, raw, windows);
        assert_eq!(
            entry("bin/worker", true).unwrap(),
            PathBuf::from("bin/worker.exe")
        );
        assert_eq!(
            entry("worker.EXE", true).unwrap(),
            PathBuf::from("worker.EXE")
        );
        assert!(entry("worker.sh", true).is_err());
        assert_eq!(entry("worker", false).unwrap(), PathBuf::from("worker"));
        assert_eq!(
            native_entry(true, PluginRuntimeKind::Go, "plugin", true).unwrap(),
            PathBuf::from("plugin.exe")
        );
        assert_eq!(
            native_entry(true, PluginRuntimeKind::Python, "main.py", true).unwrap(),
            PathBuf::from("main.py")
        );
        // Other plugins keep the exact paths they were installed and started at.
        for raw in ["bin/worker", "worker.sh", "worker.exe"] {
            assert_eq!(
                native_entry(false, rust, raw, true).unwrap(),
                PathBuf::from(raw)
            );
        }

        let manifest = |entry: &str| {
            PluginManifest::parse_toml(&format!(
                "id = \"demo\"\nversion = \"0.1.0\"\nruntime = \"rust\"\n\
                 entry = \"{entry}\"\nhost_api = \"^1\"\n"
            ))
            .unwrap()
        };
        let builtin = CanonicalPluginId::builtin("demo").unwrap();
        let third_party = CanonicalPluginId::github("o", "demo", None).unwrap();
        let suffix = if cfg!(windows) { ".exe" } else { "" };
        assert_eq!(
            executable_entry(&builtin, &manifest("worker")).unwrap(),
            PathBuf::from(format!("worker{suffix}"))
        );
        assert_eq!(
            executable_entry(&third_party, &manifest("worker")).unwrap(),
            PathBuf::from("worker")
        );
    }

    fn os(pairs: &[(&str, &str)]) -> Vec<(OsString, OsString)> {
        pairs
            .iter()
            .map(|(name, value)| ((*name).into(), (*value).into()))
            .collect()
    }

    #[test]
    fn credentials_never_reach_build_processes() {
        let vars = os(&[
            ("PATH", "/usr/bin"),
            ("HOME", "/home/me"),
            ("GITHUB_TOKEN", "ghs_secret"),
            ("GH_TOKEN", "gho_secret"),
            ("GIT_ASKPASS", "/bin/askpass"),
            ("SSH_AUTH_SOCK", "/run/ssh"),
            ("CARGO_REGISTRIES_PRIVATE_TOKEN", "x"),
            ("NPM_TOKEN", "x"),
            ("AWS_SECRET_ACCESS_KEY", "x"),
            ("CARGO_HOME", "/home/me/.cargo"),
        ]);
        let kept: Vec<String> = scrubbed_env(vars)
            .into_iter()
            .map(|(name, _)| name.to_string_lossy().into_owned())
            .collect();
        assert_eq!(kept, ["PATH", "HOME", "CARGO_HOME"]);
    }

    #[cfg(unix)]
    #[test]
    fn a_real_subprocess_starts_without_the_stripped_variables() {
        let vars = os(&[
            ("PATH", "/usr/bin:/bin"),
            ("GITHUB_TOKEN", "ghs_secret"),
            ("GH_TOKEN", "gho_secret"),
            ("GIT_ASKPASS", "/bin/askpass"),
        ]);
        let mut command = scrubbed_command("sh", vars);
        command.args(["-c", "env"]);
        let mut seen = Vec::new();
        let status = run_streaming(
            command,
            Instant::now() + Duration::from_secs(10),
            &mut |tick| {
                if let Tick::Line(line) = tick {
                    seen.push(line);
                }
                true
            },
            &mut Vec::new(),
        )
        .unwrap();
        assert!(status.success());
        let output = seen.join("\n");
        assert!(output.contains("PATH=/usr/bin:/bin"), "{output}");
        for stripped in ["GITHUB_TOKEN", "GH_TOKEN", "GIT_ASKPASS", "ghs_secret"] {
            assert!(!output.contains(stripped), "{stripped} leaked: {output}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn cancellation_and_deadlines_stop_the_process() {
        let mut command = Command::new("sh");
        command.args(["-c", "echo started; sleep 30"]);
        let started = Instant::now();
        let error = run_streaming(
            command,
            Instant::now() + Duration::from_secs(30),
            &mut |tick| !matches!(tick, Tick::Line(_)),
            &mut Vec::new(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("Cancelled"));
        assert!(started.elapsed() < Duration::from_secs(10));
        let mut command = Command::new("sh");
        command.args(["-c", "sleep 30"]);
        let error = run_streaming(
            command,
            Instant::now() + Duration::from_millis(300),
            &mut |_| true,
            &mut Vec::new(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("Timed out"));
    }

    #[test]
    fn failed_dependency_fetches_are_named() {
        let lines = |text: &[&str]| {
            text.iter()
                .map(|line| (*line).to_owned())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            failing_dependency(
                PluginRuntimeKind::Rust,
                &lines(&[
                    "error: failed to get `private-crate` as a dependency of package `demo v0.1.0`"
                ])
            )
            .as_deref(),
            Some("private-crate")
        );
        assert_eq!(
            failing_dependency(
                PluginRuntimeKind::Go,
                &lines(&[
                    "go: github.com/acme/secret@v1.2.0: reading https://proxy/x: 404 Not Found"
                ])
            )
            .as_deref(),
            Some("github.com/acme/secret")
        );
        assert_eq!(
            failing_dependency(
                PluginRuntimeKind::Python,
                &lines(&["  × Failed to download `private-pkg==1.0.0`"])
            )
            .as_deref(),
            Some("private-pkg==1.0.0")
        );
        assert_eq!(
            failing_dependency(
                PluginRuntimeKind::Python,
                &lines(&["Because acme-internal was not found in the package registry"])
            )
            .as_deref(),
            Some("acme-internal")
        );
        assert_eq!(
            failing_dependency(PluginRuntimeKind::Rust, &lines(&["warning: unused"])),
            None
        );
    }

    fn cargo_plugin(manifest: &str, lock: bool) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("Cargo.toml"), manifest).unwrap();
        if lock {
            fs::write(dir.path().join("Cargo.lock"), "").unwrap();
        }
        dir
    }

    #[test]
    fn rust_packaging_must_be_self_contained() {
        let good = "[package]\nname=\"a\"\nversion=\"0.1.0\"\n[workspace]\n[dependencies]\nserde=\"1\"\nlocal={path=\"vendor/local\"}\n";
        let dir = cargo_plugin(good, true);
        validate_packaging(PluginRuntimeKind::Rust, dir.path()).unwrap();

        let no_lock = cargo_plugin(good, false);
        assert!(validate_packaging(PluginRuntimeKind::Rust, no_lock.path())
            .unwrap_err()
            .to_string()
            .contains("Cargo.lock"));

        let attached = cargo_plugin("[package]\nname=\"a\"\nversion=\"0.1.0\"\n", true);
        assert!(validate_packaging(PluginRuntimeKind::Rust, attached.path())
            .unwrap_err()
            .to_string()
            .contains("[workspace]"));

        for bad in [
            "[dependencies]\nshared={path=\"../shared\"}\n",
            "[build-dependencies]\nshared={path=\"/abs/shared\"}\n",
            "[target.'cfg(unix)'.dependencies]\nshared={path=\"../x\"}\n",
            "[patch.crates-io]\nserde={path=\"../serde\"}\n",
        ] {
            let manifest = format!("[package]\nname=\"a\"\nversion=\"0.1.0\"\n[workspace]\n{bad}");
            let dir = cargo_plugin(&manifest, true);
            let error = validate_packaging(PluginRuntimeKind::Rust, dir.path())
                .unwrap_err()
                .to_string();
            assert!(error.contains("self-contained"), "{bad}: {error}");
        }
    }

    #[test]
    fn go_and_python_packaging_are_checked() {
        let go = tempfile::tempdir().unwrap();
        fs::write(
            go.path().join("go.mod"),
            "module x\nreplace a => ./vendor/a\n",
        )
        .unwrap();
        validate_packaging(PluginRuntimeKind::Go, go.path()).unwrap();
        fs::write(go.path().join("go.mod"), "module x\nreplace a => ../a\n").unwrap();
        assert!(validate_packaging(PluginRuntimeKind::Go, go.path()).is_err());
        let py = tempfile::tempdir().unwrap();
        assert!(validate_packaging(PluginRuntimeKind::Python, py.path()).is_err());
        fs::write(py.path().join("pyproject.toml"), "").unwrap();
        fs::write(py.path().join("uv.lock"), "").unwrap();
        validate_packaging(PluginRuntimeKind::Python, py.path()).unwrap();
    }

    #[test]
    fn a_prebuilt_asset_needs_no_compiler_but_still_needs_other_tools() {
        let manifest = PluginManifest::parse_toml(
            "id=\"demo\"\nversion=\"1.0.0\"\nruntime=\"rust\"\nentry=\"bin/demo\"\nhost_api=\"^1\"\n[requires]\ncargo=\"*\"\nffmpeg=\"*\"\n",
        )
        .unwrap();
        assert_eq!(required_tools(&manifest, false), ["cargo", "ffmpeg"]);
        assert_eq!(required_tools(&manifest, true), ["ffmpeg"]);
        assert_eq!(
            recipe(PluginRuntimeKind::Rust, "bin/demo", false),
            "cargo build --release --locked"
        );
        assert_eq!(
            recipe(PluginRuntimeKind::Rust, "bin/demo", true),
            "prebuilt-asset"
        );
    }

    #[cfg(unix)]
    #[test]
    fn run_streaming_drains_output_written_right_before_exit() {
        for iteration in 0..25 {
            let mut command = Command::new("sh");
            command.args(["-c", "printf 'first\\nlast\\n'"]);
            let mut seen = Vec::new();
            let status = run_streaming(
                command,
                Instant::now() + Duration::from_secs(10),
                &mut |tick| {
                    if let Tick::Line(line) = tick {
                        seen.push(line);
                    }
                    true
                },
                &mut Vec::new(),
            )
            .unwrap();
            assert!(status.success());
            assert_eq!(seen, ["first", "last"], "iteration {iteration}");
        }
    }

    #[test]
    fn wasm_runtime_needs_no_compiler_and_rejects_executable_entry() {
        let sha = "a".repeat(64);
        let checked_in = PluginManifest::parse_toml(&format!(
            "id = \"radar\"\nversion = \"1.0.0\"\nruntime = \"wasm\"\nhost_api = \"^1\"\n\
             [[viewer_modules]]\nid = \"radar\"\npath = \"viewer/radar.wasm\"\nsha256 = \"{sha}\"\n\
             surfaces = [\"ui\"]\n[permissions]\nviewer_ui = true\n"
        ))
        .unwrap();
        assert!(required_tools(&checked_in, false).is_empty());
        assert_eq!(recipe_for_manifest(&checked_in, false), "none");
        assert!(!checked_in.os_trusted());
        assert!(!checked_in.has_host_worker());

        let remote_wasm = PluginManifest::parse_toml(&format!(
            "id = \"radar\"\nversion = \"1.0.0\"\nruntime = \"wasm\"\nhost_api = \"^1\"\n\
             [[viewer_modules]]\nid = \"radar\"\npath = \"viewer/radar.wasm\"\nsha256 = \"{sha}\"\n\
             url = \"https://example.com/radar.wasm\"\nsurfaces = [\"ui\"]\n\
             [permissions]\nviewer_ui = true\n"
        ))
        .unwrap();
        assert!(required_tools(&remote_wasm, false).is_empty());
        assert_eq!(
            recipe_for_manifest(&remote_wasm, false),
            "prebuilt-wasm-asset"
        );

        let id = CanonicalPluginId::github("o", "radar", None).unwrap();
        assert!(executable_entry(&id, &checked_in).is_err());

        let dir = tempfile::tempdir().unwrap();
        validate_packaging(PluginRuntimeKind::Wasm, dir.path()).unwrap();
        let mut tick = |_: Tick| true;
        CommandBuilder
            .build(&mut BuildJob {
                id: &id,
                manifest: &checked_in,
                dir: dir.path(),
                deadline: Instant::now() + Duration::from_secs(5),
                tick: &mut tick,
            })
            .unwrap();
    }
}
