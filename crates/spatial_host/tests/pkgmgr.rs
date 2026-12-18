//! End-to-end package-manager tests against real local bare git repositories
//! served over `file://`; nothing here touches the network.
#![cfg(unix)]

use std::collections::BTreeSet;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::os::fd::FromRawFd;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use reqwest::blocking::Client;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use spatial_api::{
    ControlValue, ControlValues, LegacyAxesResponse, PluginInstallEvent, PluginInstallRequest,
    PluginPreviewOp, PluginPreviewRequest, PluginResolveRequest, PluginResolveResponse,
    PluginStatus, PluginsListResponse, SpatialApiClient,
};
use spatial_host::pkgmgr::build::{BuildJob, Builder, Tick};
use spatial_host::pkgmgr::lockfile;
use spatial_host::pkgmgr::{GitFetcher, InstallLock, PackageManager, PkgOptions, HOST_API_VERSION};
use spatial_host::server::Host;
use spatial_host::supervisor::Supervisor;
use spatial_plugin_protocol::content::methods::*;
use spatial_plugin_protocol::{
    read_frame, write_json_rpc, CanonicalPluginId, MemoryBudget, RpcError, RpcMessage, RpcResponse,
};
use tiny_http::Server;

const TOKEN: &str = "fixture-host-token";

// ---------------------------------------------------------------------------
// The plugin process: every installed fixture release runs this test binary.
// ---------------------------------------------------------------------------

#[test]
fn plugin_process() {
    let Ok(raw) = std::env::var("SPATIAL_HOST_FD") else {
        return;
    };
    let mut socket = unsafe { UnixStream::from_raw_fd(raw.parse().unwrap()) };
    let data = PathBuf::from(std::env::var_os("SPATIAL_DATA_DIR").unwrap());
    let version = std::env::var("PLUGIN_VERSION").unwrap_or_default();
    if let Ok(delay) = std::env::var("PLUGIN_START_DELAY_MS") {
        thread::sleep(Duration::from_millis(delay.parse().unwrap()));
    }
    let mut runs = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(data.join("runs"))
        .unwrap();
    writeln!(runs, "{version}").unwrap();
    let names: Vec<String> = std::env::vars().map(|(name, _)| name).collect();
    fs::write(data.join(format!("env-{version}")), names.join("\n")).unwrap();
    if version == "2.0.0" {
        fs::write(data.join("important.txt"), "mutated by v2").unwrap();
    }
    let healthy = std::env::var("PLUGIN_HEALTH").map_or(true, |value| value != "bad");
    let budget = MemoryBudget::default_plugin();
    while let Ok(Some(frame)) = read_frame(&mut socket, Some(&budget)) {
        let Ok(message) = frame.decode_json_rpc() else {
            continue;
        };
        match message {
            RpcMessage::Request(request) => {
                let result = match request.method.as_str() {
                    PLUGIN_HELLO => json!({"protocol_version": 1, "plugin_version": version}),
                    PLUGIN_HEALTH if healthy => json!({"ok": true}),
                    PLUGIN_HEALTH => json!({"ok": false, "message": "broken on purpose"}),
                    PLUGIN_CONFIGURE => {
                        if version == "2.0.0"
                            && request.params["settings"]["mode"].as_str() == Some("reject-v2")
                        {
                            write_json_rpc(
                                &mut socket,
                                &RpcMessage::Response(RpcResponse::err(
                                    request.id,
                                    RpcError::new(
                                        RpcError::INVALID_PARAMS,
                                        "mode=reject-v2 is unsupported in 2.0.0",
                                    ),
                                )),
                            )
                            .unwrap();
                            continue;
                        }
                        let deadline = Instant::now() + Duration::from_secs(4);
                        let hold = data.join("hold-config");
                        if hold.exists() {
                            fs::write(data.join("config-started"), "").unwrap();
                        }
                        while hold.exists() {
                            assert!(Instant::now() < deadline, "fixture config timed out");
                            thread::sleep(Duration::from_millis(10));
                        }
                        Value::Null
                    }
                    ACTION_EXECUTE => {
                        let job_id = match request.params["value"].as_str() {
                            Some("qualified") => {
                                let alias = std::env::var("SPATIAL_PLUGIN_ALIAS").unwrap();
                                format!("{alias}::J1")
                            }
                            _ => "J1".into(),
                        };
                        json!({
                            "effects": [{"kind": "set_action_state", "job_id": job_id, "state": {"status": "running"}}]
                        })
                    }
                    ACTION_CANCEL => {
                        fs::write(
                            data.join("cancelled-job"),
                            request.params["job_id"].as_str().unwrap(),
                        )
                        .unwrap();
                        Value::Null
                    }
                    PLUGIN_LEGACY_AXES if request.params["axes"]["x"] == "crash" => {
                        std::process::exit(17);
                    }
                    PLUGIN_LEGACY_AXES if request.params["axes"]["x"] != "unsupported" => {
                        json!({"axes": [request.params["axes"]["x"]], "ambiguous": []})
                    }
                    PLUGIN_LEGACY_AXES => {
                        write_json_rpc(
                            &mut socket,
                            &RpcMessage::Response(RpcResponse::err(
                                request.id,
                                RpcError::new(RpcError::METHOD_NOT_FOUND, "Unsupported"),
                            )),
                        )
                        .unwrap();
                        continue;
                    }
                    _ => Value::Null,
                };
                write_json_rpc(
                    &mut socket,
                    &RpcMessage::Response(RpcResponse::ok(request.id, result)),
                )
                .unwrap();
            }
            RpcMessage::Notification(note) if note.method == "plugin.shutdown" => {
                std::process::exit(0)
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Fixtures: bare repositories, release helpers and a builder that records.
// ---------------------------------------------------------------------------

fn git(dir: &Path, args: &[&str]) -> String {
    let output = Command::new("git")
        .args(args)
        .current_dir(dir)
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_AUTHOR_NAME", "Fixture")
        .env("GIT_AUTHOR_EMAIL", "fixture@example.invalid")
        .env("GIT_COMMITTER_NAME", "Fixture")
        .env("GIT_COMMITTER_EMAIL", "fixture@example.invalid")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).trim().to_owned()
}

struct Remotes {
    root: PathBuf,
    scratch: PathBuf,
}

struct Repo {
    bare: PathBuf,
    work: PathBuf,
    subdir: Option<String>,
}

#[derive(Clone)]
struct Release {
    version: String,
    runtime: &'static str,
    deps: Vec<(String, String)>,
    network: Vec<String>,
    healthy: bool,
    start_delay_ms: u64,
    requires: Vec<String>,
    asset: Option<(String, String)>,
    entry: Option<String>,
    layout: Option<String>,
    action: bool,
}

impl Release {
    fn new(version: &str) -> Self {
        Self {
            version: version.to_owned(),
            runtime: "rust",
            deps: Vec::new(),
            network: Vec::new(),
            healthy: true,
            start_delay_ms: 0,
            requires: Vec::new(),
            asset: None,
            entry: None,
            layout: None,
            action: false,
        }
    }

    fn dep(mut self, id: &str, req: &str) -> Self {
        self.deps.push((id.to_owned(), req.to_owned()));
        self
    }

    fn network(mut self, host: &str) -> Self {
        self.network.push(host.to_owned());
        self
    }

    fn layout(mut self, id: &str) -> Self {
        self.layout = Some(id.to_owned());
        self
    }

    /// Starts this long after spawning, as on a machine with slow disks.
    fn slow_start(mut self, millis: u64) -> Self {
        self.start_delay_ms = millis;
        self
    }

    fn unhealthy(mut self) -> Self {
        self.healthy = false;
        self
    }

    fn luau(mut self) -> Self {
        self.runtime = "luau";
        self
    }
}

fn worker_script(release: &Release) -> String {
    let exe = std::env::current_exe().unwrap();
    let escaped = exe.to_str().unwrap().replace('\'', "'\"'\"'");
    format!(
        "#!/bin/sh\nPLUGIN_VERSION={} PLUGIN_HEALTH={} PLUGIN_START_DELAY_MS={} exec '{escaped}' --exact plugin_process --nocapture\n",
        release.version,
        if release.healthy { "ok" } else { "bad" },
        release.start_delay_ms,
    )
}

impl Remotes {
    fn new(scratch: &Path) -> Self {
        Self {
            root: scratch.join("remotes"),
            scratch: scratch.join("work"),
        }
    }

    fn repo(&self, owner: &str, name: &str, subdir: Option<&str>) -> Repo {
        let bare = self.root.join(owner).join(format!("{name}.git"));
        let work = self.scratch.join(format!("{owner}-{name}"));
        if !bare.exists() {
            fs::create_dir_all(&bare).unwrap();
            git(&bare, &["init", "--bare", "-q"]);
            git(&bare, &["config", "uploadpack.allowFilter", "true"]);
            git(&bare, &["config", "uploadpack.allowAnySHA1InWant", "true"]);
            fs::create_dir_all(&work).unwrap();
            git(&work, &["init", "-q", "-b", "main"]);
        }
        Repo {
            bare,
            work,
            subdir: subdir.map(str::to_owned),
        }
    }
}

impl Repo {
    fn write(&self, relative: &str, content: &str, executable: bool) {
        let path = match &self.subdir {
            Some(subdir) => self.work.join(subdir).join(relative),
            None => self.work.join(relative),
        };
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, content).unwrap();
        if executable {
            fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        }
    }

    /// Commits and tags `release`; returns the commit.
    fn publish(&self, release: &Release) -> String {
        let mut manifest = format!(
            "schema_version = 1\nid = \"demo\"\nversion = \"{}\"\nhost_api = \"^1\"\nruntime = \"{}\"\nentry = \"{}\"\n",
            release.version,
            release.runtime,
            release
                .entry
                .as_deref()
                .unwrap_or(if release.runtime == "luau" { "main.lua" } else { "worker" }),
        );
        if !release.requires.is_empty() {
            manifest.push_str("[requires]\n");
            for tool in &release.requires {
                manifest.push_str(&format!("{tool} = \"*\"\n"));
            }
        }
        manifest.push_str("[permissions]\n");
        manifest.push_str(&format!(
            "network = [{}]\n",
            release
                .network
                .iter()
                .map(|host| format!("\"{host}\""))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        manifest.push_str("[dependencies]\n");
        for (id, req) in &release.deps {
            manifest.push_str(&format!("\"{id}\" = {{ version = \"{req}\" }}\n"));
        }
        if let Some(layout) = &release.layout {
            manifest.push_str(&format!(
                "[[layouts]]\nid = \"{layout}\"\nlabel = \"Fixture layout\"\n"
            ));
        }
        if release.action {
            manifest.push_str("[[actions]]\nid = \"save\"\nlabel = \"Save\"\nscope = \"space\"\neffects = [\"set_action_state\"]\n");
        }
        if let Some((url, sha)) = &release.asset {
            manifest.push_str(&format!(
                "[[assets]]\ntarget = \"{}-unknown-linux-gnu\"\nurl = \"{url}\"\nsha256 = \"{sha}\"\n",
                std::env::consts::ARCH
            ));
        }
        self.write("spatial-plugin.toml", &manifest, false);
        if release.runtime == "luau" {
            self.write("main.lua", "-- fixture\n", false);
        } else {
            self.write(
                "Cargo.toml",
                "[package]\nname = \"demo\"\nversion = \"0.0.0\"\n[workspace]\n",
                false,
            );
            self.write("Cargo.lock", "", false);
            if release.asset.is_none() {
                self.write("worker", &worker_script(release), true);
            }
        }
        git(&self.work, &["add", "-A"]);
        git(
            &self.work,
            &[
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                &format!("release {}", release.version),
            ],
        );
        let tag = match &self.subdir {
            Some(subdir) => format!("{subdir}/v{}", release.version),
            None => format!("v{}", release.version),
        };
        if tag.starts_with('-') {
            git(
                &self.work,
                &["update-ref", &format!("refs/tags/{tag}"), "HEAD"],
            );
        } else {
            git(&self.work, &["tag", "-a", "-m", &tag, &tag]);
        }
        let bare = self.bare.to_str().unwrap().to_owned();
        git(
            &self.work,
            &["push", "-q", &bare, "HEAD:refs/heads/main", "--tags"],
        );
        git(&self.work, &["rev-parse", "HEAD"])
    }
}

/// Stands in for the toolchains and records what it was asked to build.
#[derive(Default)]
struct FixtureBuilder {
    missing: Mutex<BTreeSet<String>>,
    built: Mutex<Vec<String>>,
}

impl Builder for FixtureBuilder {
    fn has_tool(&self, name: &str) -> bool {
        if name == "git" {
            return spatial_host::pkgmgr::build::on_path("git");
        }
        !self.missing.lock().unwrap().contains(name)
    }

    fn build(&self, job: &mut BuildJob<'_>) -> anyhow::Result<()> {
        (job.tick)(Tick::Line(format!("compiling {}", job.id)));
        self.built.lock().unwrap().push(job.id.to_string());
        Ok(())
    }
}

struct Harness {
    url: String,
    client: Client,
    api: SpatialApiClient,
    state: PathBuf,
    builder: Arc<FixtureBuilder>,
    server: Arc<Server>,
    done: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Harness {
    fn new(scratch: &Path, bundled: Option<&Path>) -> Self {
        let state = scratch.join("state");
        let remotes = scratch.join("remotes");
        fs::create_dir_all(&remotes).unwrap();
        fs::create_dir_all(&state).unwrap();
        let builder = Arc::new(FixtureBuilder::default());
        let options = PkgOptions {
            fetcher: Some(Arc::new(GitFetcher::with_local_remotes(&remotes, &state))),
            builder: Some(builder.clone()),
            install_timeout: Duration::from_secs(120),
        };
        let server = Arc::new(Server::http("127.0.0.1:0").unwrap());
        let address = server.server_addr().to_ip().unwrap();
        let host =
            Arc::new(Host::with_options(TOKEN.into(), &state, bundled, &[], options).unwrap());
        let done = Arc::new(AtomicBool::new(false));
        let listening = server.clone();
        let stop = done.clone();
        let thread = thread::spawn(move || {
            while !stop.load(Ordering::Acquire) {
                if let Ok(Some(request)) = listening.recv_timeout(Duration::from_millis(100)) {
                    let host = host.clone();
                    thread::spawn(move || {
                        let _ = host.handle(request, address);
                    });
                }
            }
        });
        let url = format!("http://{address}");
        Self {
            client: Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(60))
                .build()
                .unwrap(),
            api: SpatialApiClient::new(&url).with_token(TOKEN),
            url,
            state: state.canonicalize().unwrap(),
            builder,
            server,
            done,
            thread: Some(thread),
        }
    }

    fn packages(&self, supervisor: Supervisor) -> PackageManager {
        PackageManager::new(
            &self.state,
            supervisor,
            PkgOptions {
                fetcher: Some(Arc::new(GitFetcher::with_local_remotes(
                    self.state.parent().unwrap().join("remotes"),
                    &self.state,
                ))),
                builder: Some(self.builder.clone()),
                ..Default::default()
            },
        )
    }

    fn post(&self, route: &str, body: Value) -> (u16, Value) {
        let response = self
            .client
            .post(format!("{}{route}", self.url))
            .header("X-Spatial-Token", TOKEN)
            .json(&body)
            .send()
            .unwrap();
        let status = response.status().as_u16();
        (status, response.json().unwrap_or(Value::Null))
    }

    fn resolve(&self, spec: &str) -> PluginResolveResponse {
        self.api
            .resolve_plugin(&PluginResolveRequest {
                spec: spec.to_owned(),
                update_all: false,
            })
            .unwrap()
    }

    fn install_plan(&self, plan: &PluginResolveResponse) -> Vec<PluginInstallEvent> {
        let mut events = Vec::new();
        self.api
            .install_plugin_stream(
                &PluginInstallRequest {
                    plan_id: plan.plan_id.clone(),
                },
                |event| {
                    events.push(event);
                    true
                },
            )
            .unwrap();
        events
    }

    fn install(&self, spec: &str) -> PluginsListResponse {
        let plan = self.resolve(spec);
        assert!(
            plan.preflight_errors.is_empty(),
            "{:?}",
            plan.preflight_errors
        );
        match self.install_plan(&plan).pop() {
            Some(PluginInstallEvent::Done { plugins }) => PluginsListResponse {
                plugins,
                rollback_available: true,
            },
            other => panic!("install of {spec} did not finish: {other:?}"),
        }
    }

    fn running(&self, id: &str, version: &str) {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let list = self.api.list_plugins().unwrap();
            if list.plugins.iter().any(|plugin| {
                plugin.id == id
                    && plugin.version == version
                    && plugin.status == PluginStatus::Running
            }) {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "{id} {version} never ran: {:?}",
                list.plugins
                    .iter()
                    .map(|p| (&p.id, &p.version, p.status, &p.status_message))
                    .collect::<Vec<_>>()
            );
            thread::sleep(Duration::from_millis(50));
        }
    }

    fn lockfile(&self) -> spatial_plugin_protocol::PluginsLockfile {
        lockfile::load_current(&self.state).unwrap()
    }

    fn entry(&self, id: &str) -> spatial_plugin_protocol::LockedPlugin {
        let id = CanonicalPluginId::parse(id).unwrap();
        self.lockfile().find(&id).cloned().unwrap()
    }

    fn data_dir(&self, id: &str) -> PathBuf {
        lockfile::data_path(&self.state, &self.entry(id)).unwrap()
    }

    fn code_root(&self, id: &str) -> PathBuf {
        lockfile::code_root(&self.state, &self.entry(id)).unwrap()
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Release);
        self.server.unblock();
        self.thread.take().unwrap().join().unwrap();
    }
}

fn id_of(owner: &str, repo: &str, subdir: Option<&str>) -> String {
    CanonicalPluginId::github(owner, repo, subdir)
        .unwrap()
        .to_string()
}

const APP: &str = "github.com/o/app";
const DEP: &str = "github.com/o/dep";

fn setup() -> (tempfile::TempDir, Remotes) {
    let scratch = tempfile::tempdir().unwrap();
    let remotes = Remotes::new(scratch.path());
    (scratch, remotes)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn a_subdirectory_plugin_installs_with_its_transitive_dependency_and_streams_progress() {
    let (scratch, remotes) = setup();
    let dep = remotes.repo("o", "dep", None);
    dep.publish(&Release::new("1.0.0"));
    dep.publish(&Release::new("1.1.0"));
    let mono = remotes.repo("o", "mono", Some("tools/app"));
    let commit = mono.publish(&Release::new("1.0.0").dep(DEP, "^1"));
    let harness = Harness::new(scratch.path(), None);

    let plan = harness.resolve("o/mono//tools/app");
    let app = id_of("o", "mono", Some("tools/app"));
    assert_eq!(plan.lockfile_generation, 0);
    assert_eq!(plan.nodes.len(), 2, "{:?}", plan.nodes);
    assert_eq!(plan.nodes[0].id, DEP);
    assert_eq!(plan.nodes[0].version, "1.1.0");
    assert_eq!(plan.nodes[1].id, app);
    assert_eq!(plan.nodes[1].commit_sha, commit);
    for node in &plan.nodes {
        assert!(node.os_trusted && node.digest_verified && !node.is_update);
        assert!(node.added_permissions.is_empty());
        assert_eq!(node.build_recipe, "cargo build --release --locked");
    }
    assert!(plan
        .disclosure
        .contains("executes their code with your user privileges"));
    assert!(plan.preflight_errors.is_empty());

    let response = harness
        .client
        .post(format!("{}/plugins/install", harness.url))
        .header(spatial_api::AUTH_TOKEN_HEADER, TOKEN)
        .json(&PluginInstallRequest {
            plan_id: plan.plan_id.clone(),
        })
        .send()
        .unwrap()
        .error_for_status()
        .unwrap();
    assert_eq!(response.headers()["cache-control"], "no-store");
    assert_eq!(response.headers()["x-content-type-options"], "nosniff");
    let events: Vec<PluginInstallEvent> = response
        .text()
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(matches!(
        events.first(),
        Some(PluginInstallEvent::Progress { .. })
    ));
    assert!(events.iter().any(|event| matches!(
        event,
        PluginInstallEvent::Log { line, .. } if line.starts_with("compiling")
    )));
    let Some(PluginInstallEvent::Done { plugins }) = events.last() else {
        panic!("{events:?}")
    };
    assert!(plugins.iter().any(|plugin| plugin.id == app));
    harness.running(&app, "1.0.0");
    harness.running(DEP, "1.1.0");

    let lock = harness.lockfile();
    assert_eq!(lock.generation, 1);
    assert_eq!(lock.plugins.len(), 2);
    assert!(harness.entry(&app).root && !harness.entry(DEP).root);
    assert_eq!(
        harness.entry(&app).dependencies,
        vec![CanonicalPluginId::parse(DEP).unwrap()]
    );
    let root = harness.code_root(&app);
    assert!(root.join("tools/app/spatial-plugin.toml").is_file());
    assert!(!root.join(".git").exists(), "git metadata is removed");
    assert!(harness.data_dir(&app).is_dir());
    let relative = harness.entry(&app).install_dir;
    let (hash, name) = relative.split_once('/').unwrap();
    assert_eq!(hash.len(), 16);
    assert_eq!(name, format!("1.0.0+{}", &commit[..12]));
    let mut built = harness.builder.built.lock().unwrap().clone();
    built.sort();
    assert_eq!(built, [DEP.to_owned(), app]);
}

#[test]
fn an_update_that_adds_a_permission_needs_a_new_approval_and_plans_are_single_use() {
    let (scratch, remotes) = setup();
    let repo = remotes.repo("o", "app", None);
    repo.publish(&Release::new("1.0.0"));
    let harness = Harness::new(scratch.path(), None);
    let first = harness.resolve("o/app");
    harness.install_plan(&first);
    harness.running(APP, "1.0.0");

    repo.publish(&Release::new("1.1.0").network("example.com"));
    let update = harness.resolve("o/app");
    assert_ne!(update.plan_id, first.plan_id);
    assert_eq!(update.lockfile_generation, 1);
    let node = &update.nodes[0];
    assert!(node.is_update);
    assert_eq!(node.previous_version.as_deref(), Some("1.0.0"));
    assert_eq!(node.added_permissions, ["network:example.com"]);
    assert_eq!(node.permissions, ["network:example.com"]);

    // The spent plan of the first install cannot be replayed.
    let (status, body) = harness.post("/plugins/install", json!({"plan_id": first.plan_id}));
    assert_eq!(status, 409, "{body}");

    // A plan goes stale when the installed set changes after it was made.
    remotes
        .repo("o", "other", None)
        .publish(&Release::new("1.0.0"));
    let stale = harness.resolve("o/other");
    harness.install_plan(&update);
    harness.running(APP, "1.1.0");
    let (status, body) = harness.post("/plugins/install", json!({"plan_id": stale.plan_id}));
    assert_eq!(status, 409, "{body}");
    assert!(
        body["error"].as_str().unwrap().contains("changed"),
        "{body}"
    );
    // Spent plans do not come back.
    let (status, _) = harness.post("/plugins/install", json!({"plan_id": update.plan_id}));
    assert_eq!(status, 409);
    assert_eq!(harness.lockfile().generation, 2);
}

#[test]
fn resolving_again_cannot_revive_a_spent_plan() {
    let (scratch, remotes) = setup();
    remotes
        .repo("owner", "demo", None)
        .publish(&Release::new("1.0.0").unhealthy());
    let harness = Harness::new(scratch.path(), None);
    let first = harness.resolve("owner/demo");
    let events = harness.install_plan(&first);
    assert!(matches!(
        events.last(),
        Some(PluginInstallEvent::Error { .. })
    ));
    assert_eq!(harness.lockfile().generation, first.lockfile_generation);
    let second = harness.resolve("owner/demo");
    assert_ne!(first.plan_id, second.plan_id);
    assert_eq!(
        harness
            .post("/plugins/install", json!({"plan_id": first.plan_id}))
            .0,
        409
    );
}

#[test]
fn a_hyphen_prefixed_subdirectory_is_a_literal_git_path() {
    let (scratch, remotes) = setup();
    remotes
        .repo("owner", "demo", Some("-examples"))
        .publish(&Release::new("1.0.0"));
    let harness = Harness::new(scratch.path(), None);
    harness.install("owner/demo//-examples");
    assert_eq!(harness.lockfile().plugins.len(), 1);
}

#[test]
fn a_second_host_resolves_using_the_current_installed_manifest() {
    let (scratch, remotes) = setup();
    let app = remotes.repo("owner", "app", None);
    app.publish(&Release::new("1.0.0"));
    remotes
        .repo("owner", "dep", None)
        .publish(&Release::new("1.0.0"));
    remotes
        .repo("owner", "other", None)
        .publish(&Release::new("1.0.0"));
    let first = Harness::new(scratch.path(), None);
    first.install("owner/app");
    let second = Harness::new(scratch.path(), None);
    app.publish(&Release::new("2.0.0").dep("github.com/owner/dep", "^1"));
    first.install("owner/app");
    second.install("owner/other");
    let lock = second.lockfile();
    assert_eq!(lock.plugins.len(), 3);
    assert_eq!(
        second.entry("github.com/owner/app").dependencies,
        [CanonicalPluginId::parse("github.com/owner/dep").unwrap()]
    );
    second.running("github.com/owner/app", "2.0.0");
    second.running("github.com/owner/dep", "1.0.0");
}

#[test]
fn permission_diff_uses_the_shared_pinned_manifest() {
    let (scratch, remotes) = setup();
    let app = remotes.repo("o", "app", None);
    app.publish(&Release::new("1.0.0").network("restored.example"));
    let first = Harness::new(scratch.path(), None);
    first.install("o/app");
    let second = Harness::new(scratch.path(), None);
    app.publish(&Release::new("2.0.0").network("retained.example"));
    first.install("o/app");
    app.publish(
        &Release::new("3.0.0")
            .network("retained.example")
            .network("restored.example"),
    );

    let plan = second.resolve("o/app");
    let node = &plan.nodes[0];
    assert_eq!(node.previous_version.as_deref(), Some("2.0.0"));
    assert_eq!(node.added_permissions.len(), 1);
    assert!(node.added_permissions[0].contains("restored.example"));
}

#[test]
fn action_execute_qualifies_worker_ids_and_cancel_routes_raw_ids() {
    let (scratch, remotes) = setup();
    let mut release = Release::new("1.0.0");
    release.action = true;
    remotes.repo("o", "app", None).publish(&release);
    let harness = Harness::new(scratch.path(), None);
    harness.install("o/app");
    harness.running(APP, "1.0.0");
    let alias = harness.entry(APP).alias;
    let action = format!("{alias}::save");
    for (value, raw_job) in [
        ("raw", "J1".to_owned()),
        ("qualified", format!("{alias}::J1")),
    ] {
        let expected_qualified = format!("{alias}::{raw_job}");
        let (status, response) = harness.post(
            "/items/action",
            json!({"action_id": action, "value": value}),
        );
        assert_eq!(status, 200, "{response}");
        assert_eq!(response["job_id"], expected_qualified);
        assert_eq!(response["effects"][0]["job_id"], expected_qualified);
        let encoded = expected_qualified.replace("::", "%3A%3A");
        let route = format!("/items/action/{encoded}/cancel");
        assert_eq!(harness.post(&route, json!({})).0, 200);
        assert_eq!(
            fs::read_to_string(harness.data_dir(APP).join("cancelled-job")).unwrap(),
            raw_job
        );
    }
    let raw_job = "never-seen::worker-job";
    let route = format!("/items/action/{alias}%3A%3A{raw_job}/cancel");
    assert_eq!(harness.post(&route, json!({})).0, 200);
    assert_eq!(
        fs::read_to_string(harness.data_dir(APP).join("cancelled-job")).unwrap(),
        raw_job
    );
}

#[test]
fn legacy_axes_queues_during_startup_and_reports_worker_errors() {
    let (scratch, remotes) = setup();
    remotes
        .repo("o", "app", None)
        .publish(&Release::new("1.0.0"));
    let route = "/plugins/github.com%2Fo%2Fapp/legacy-axes";
    let body = json!({"axes": {"x": "width"}, "source_entries": []});
    let installed = Harness::new(scratch.path(), None);
    assert_eq!(installed.post(route, body.clone()).0, 404);
    installed.install("o/app");
    installed.running(APP, "1.0.0");
    let data = installed.data_dir(APP);
    drop(installed);

    let hold = data.join("hold-config");
    fs::write(&hold, "").unwrap();
    let harness = Harness::new(scratch.path(), None);
    let deadline = Instant::now() + Duration::from_secs(3);
    while !data.join("config-started").exists() {
        assert!(Instant::now() < deadline, "worker did not begin configure");
        thread::sleep(Duration::from_millis(10));
    }
    thread::scope(|scope| {
        let (respond, response) = mpsc::channel();
        let harness = &harness;
        scope.spawn(move || respond.send(harness.post(route, body)).unwrap());
        let early = response.recv_timeout(Duration::from_millis(150));
        fs::remove_file(&hold).unwrap();
        assert!(
            matches!(early, Err(mpsc::RecvTimeoutError::Timeout)),
            "{early:?}"
        );
        let (status, result) = response.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(status, 200, "{result}");
        let mapped: LegacyAxesResponse = serde_json::from_value(result).unwrap();
        assert_eq!(mapped.axes, [Some("width".into())]);
        assert!(mapped.ambiguous.is_empty());
    });
    assert_eq!(
        harness.post(route, json!({"axes": {"x": "unsupported"}})).0,
        501
    );
    assert_eq!(harness.post(route, json!({"axes": "invalid"})).0, 400);
    assert_eq!(harness.post(route, json!({"axes": {"x": "crash"}})).0, 503);
    assert_eq!(
        harness
            .post("/plugins/github.com%2Fo%2Fapp/disable", json!({}))
            .0,
        200
    );
    assert_eq!(harness.post(route, json!({})).0, 404);
}

#[test]
fn install_applies_live_configuration_after_staging() {
    let (scratch, remotes) = setup();
    let app = remotes.repo("o", "app", None);
    app.publish(&Release::new("1.0.0"));
    let harness = Harness::new(scratch.path(), None);
    harness.install("o/app");

    let supervisor = Supervisor::start(&harness.state, None, &[]).unwrap();
    let packages = harness.packages(supervisor.clone());
    app.publish(&Release::new("2.0.0"));
    let plan = packages
        .resolve(PluginResolveRequest {
            spec: "o/app".into(),
            update_all: false,
        })
        .unwrap();
    let values = ControlValues::from([("style".into(), ControlValue::Text("current".into()))]);
    let mut changed_config = false;
    packages.begin_install(&plan.plan_id).unwrap().run(|event| {
        assert!(
            !matches!(event, PluginInstallEvent::Error { .. }),
            "{event:?}"
        );
        if matches!(event, PluginInstallEvent::Log { .. }) && !changed_config {
            supervisor.set_enabled(APP, false, false).unwrap();
            supervisor.configure(APP, values.clone()).unwrap();
            changed_config = true;
        }
        true
    });
    assert!(changed_config);
    let plugin = supervisor
        .plugins()
        .unwrap()
        .into_iter()
        .find(|plugin| plugin.id.to_string() == APP)
        .unwrap();
    assert_eq!(plugin.manifest.version.to_string(), "2.0.0");
    assert!(!plugin.enabled);
    assert_eq!(plugin.status, PluginStatus::Disabled);
    assert_eq!(plugin.settings, values);
}

#[test]
fn install_reprobes_updated_settings_and_keeps_v1_when_v2_rejects_them() {
    let (scratch, remotes) = setup();
    let app = remotes.repo("o", "app", None);
    app.publish(&Release::new("1.0.0"));
    let harness = Harness::new(scratch.path(), None);
    harness.install("o/app");

    let supervisor = Supervisor::start(&harness.state, None, &[]).unwrap();
    let packages = harness.packages(supervisor.clone());
    app.publish(&Release::new("2.0.0"));
    let plan = packages
        .resolve(PluginResolveRequest {
            spec: "o/app".into(),
            update_all: false,
        })
        .unwrap();
    let rejected = ControlValues::from([("mode".into(), ControlValue::Text("reject-v2".into()))]);
    let mut changed_config = false;
    let mut saw_error = false;
    packages.begin_install(&plan.plan_id).unwrap().run(|event| {
        match &event {
            PluginInstallEvent::Progress { message, .. }
                if message.contains("Committing") && !changed_config =>
            {
                supervisor.configure(APP, rejected.clone()).unwrap();
                changed_config = true;
            }
            PluginInstallEvent::Error { .. } => saw_error = true,
            _ => {}
        }
        true
    });
    assert!(changed_config);
    assert!(
        saw_error,
        "update must fail when v2 rejects settings changed after staging"
    );
    let plugin = supervisor
        .plugins()
        .unwrap()
        .into_iter()
        .find(|plugin| plugin.id.to_string() == APP)
        .unwrap();
    assert_eq!(plugin.manifest.version.to_string(), "1.0.0");
    assert_eq!(plugin.settings, rejected);
    assert_eq!(harness.entry(APP).version.to_string(), "1.0.0");
}

#[test]
fn publish_change_serializes_with_settings_writes_across_hosts() {
    use spatial_host::supervisor::{PluginChange, PublishOutcome};

    let (scratch, remotes) = setup();
    remotes
        .repo("o", "app", None)
        .publish(&Release::new("1.0.0"));
    let harness = Harness::new(scratch.path(), None);
    harness.install("o/app");

    let host_a = Supervisor::start(&harness.state, None, &[]).unwrap();
    let host_b = Supervisor::start(&harness.state, None, &[]).unwrap();
    let current_plugin = host_a
        .plugins()
        .unwrap()
        .into_iter()
        .find(|plugin| plugin.id.to_string() == APP)
        .unwrap();

    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (writer_done_tx, writer_done_rx) = std::sync::mpsc::channel();
    let rejected = ControlValues::from([("mode".into(), ControlValue::Text("reject-v2".into()))]);
    let host_b_writer = host_b.clone();
    let rejected_writer = rejected.clone();
    let writer = thread::spawn(move || {
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        host_b_writer.configure(APP, rejected_writer).unwrap();
        let _ = writer_done_tx.send(());
    });

    let state = harness.state.clone();
    let lock = spatial_host::pkgmgr::lockfile::load_current(&state).unwrap();
    let outcome = host_a
        .publish_change(
            PluginChange {
                upserts: vec![current_plugin.clone()],
                removes: Vec::new(),
                rollback_available: false,
                rollback_ids: std::collections::BTreeSet::new(),
            },
            move || {
                entered_tx.send(()).unwrap();
                // While host_a holds the cross-process config/publication lock,
                // host_b's settings write must block instead of interleaving.
                assert!(
                    writer_done_rx
                        .recv_timeout(Duration::from_millis(120))
                        .is_err(),
                    "second host wrote plugins.toml mid-publication"
                );
                let publication = spatial_host::pkgmgr::lockfile::commit(&state, &lock)?;
                Ok((publication, false, std::collections::BTreeSet::new()))
            },
        )
        .unwrap();
    assert!(matches!(outcome, PublishOutcome::Applied { .. }));
    writer.join().unwrap();

    // Once host_b's write commits, a subsequent publish carrying the stale
    // probed settings snapshot must observe ConfigChanged without committing.
    let commit_ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let commit_flag = std::sync::Arc::clone(&commit_ran);
    let stale = host_a
        .publish_change(
            PluginChange {
                upserts: vec![current_plugin],
                removes: Vec::new(),
                rollback_available: false,
                rollback_ids: std::collections::BTreeSet::new(),
            },
            move || {
                commit_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                unreachable!("commit closure must not run when settings changed")
            },
        )
        .unwrap();
    assert!(
        matches!(stale, PublishOutcome::ConfigChanged(cfg) if cfg.settings_for(&harness.entry(APP).id) == rejected)
    );
    assert!(!commit_ran.load(std::sync::atomic::Ordering::SeqCst));
}

#[test]
fn registry_load_serializes_with_config_lock_and_preserves_live_settings() {
    use spatial_host::pkgmgr::lock::ConfigLock;

    let (scratch, remotes) = setup();
    remotes
        .repo("o", "app", None)
        .publish(&Release::new("1.0.0"));
    let harness = Harness::new(scratch.path(), None);
    harness.install("o/app");

    let held = ConfigLock::acquire(&harness.state).unwrap();
    let state_b = harness.state.clone();
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let host_b = thread::spawn(move || {
        let supervisor = Supervisor::start(&state_b, None, &[]).unwrap();
        let _ = started_tx.send(());
        supervisor
    });
    assert!(
        started_rx.recv_timeout(Duration::from_millis(100)).is_err(),
        "Registry::load must wait for ConfigLock before reading plugins.toml"
    );

    let saved = ControlValues::from([("shape".into(), ControlValue::Text("sphere".into()))]);
    let config_path = harness.state.join("plugins.toml");
    let mut on_disk: spatial_plugin_protocol::PluginsConfig =
        toml::from_str(&fs::read_to_string(&config_path).unwrap()).unwrap();
    on_disk.plugins.entry(APP.to_owned()).or_default().settings = saved.clone();
    fs::write(&config_path, toml::to_string_pretty(&on_disk).unwrap()).unwrap();
    drop(held);

    let host_b = host_b.join().unwrap();
    let loaded = host_b
        .plugins()
        .unwrap()
        .into_iter()
        .find(|plugin| plugin.id.to_string() == APP)
        .unwrap();
    assert_eq!(loaded.settings, saved);
    let after: spatial_plugin_protocol::PluginsConfig =
        toml::from_str(&fs::read_to_string(&config_path).unwrap()).unwrap();
    assert_eq!(after.settings_for(&harness.entry(APP).id), saved);
}

#[test]
fn update_preview_drops_pruned_layouts_and_keeps_known_controls() {
    let (scratch, remotes) = setup();
    let app = remotes.repo("o", "app", None);
    app.publish(
        &Release::new("1.0.0")
            .dep("github.com/o/dep", "^1")
            .layout("app"),
    );
    remotes
        .repo("o", "dep", None)
        .publish(&Release::new("1.0.0").layout("dependency"));
    remotes
        .repo("o", "other", None)
        .publish(&Release::new("1.0.0").layout("unchanged"));
    remotes
        .repo("o", "unprojected", None)
        .publish(&Release::new("1.0.0").layout("idle"));
    let harness = Harness::new(scratch.path(), None);
    harness.install("o/app");
    harness.install("o/other");
    harness.install("o/unprojected");
    remotes
        .repo("o", "new-dep", None)
        .publish(&Release::new("1.0.0").layout("replacement"));
    app.publish(
        &Release::new("2.0.0")
            .dep("github.com/o/new-dep", "^1")
            .layout("app"),
    );

    let supervisor = Supervisor::start(&harness.state, None, &[]).unwrap();
    let layout = |plugin, layout| format!("{}::{layout}", harness.entry(plugin).alias);
    let dep_layout = layout("github.com/o/dep", "dependency");
    let app_layout = layout(APP, "app");
    let survivor = layout("github.com/o/other", "unchanged");
    let unprojected = layout("github.com/o/unprojected", "idle");
    let controls = vec!["fixture::zoom".to_owned()];
    supervisor.view_controls(&survivor, controls.clone());
    supervisor.view_controls(&app_layout, vec!["fixture::retired".to_owned()]);

    let packages = harness.packages(supervisor);
    let plan = packages
        .resolve(PluginResolveRequest {
            spec: "o/app".into(),
            update_all: false,
        })
        .unwrap();
    let preview = packages
        .preview(&PluginPreviewRequest {
            op: PluginPreviewOp::Update,
            plugin_ids: Vec::new(),
            plan_id: Some(plan.plan_id.clone()),
        })
        .unwrap()
        .unwrap();
    assert!(!preview.proposed_layout_ids.contains(&dep_layout));
    assert!(preview.proposed_layout_ids.contains(&app_layout));
    assert!(preview.proposed_layout_ids.contains(&survivor));
    assert_eq!(preview.proposed_view_controls[&survivor], controls);
    assert!(!preview.proposed_view_controls.contains_key(&app_layout));

    packages.begin_install(&plan.plan_id).unwrap().run(|event| {
        assert!(
            !matches!(event, PluginInstallEvent::Error { .. }),
            "{event:?}"
        );
        true
    });
    let replacement = layout("github.com/o/new-dep", "replacement");
    assert!(preview.proposed_layout_ids.contains(&replacement));
    assert!(preview.changed_layout_ids.contains(&replacement));
    assert!(!preview.proposed_view_controls.contains_key(&replacement));
    let rollback = packages
        .preview(&PluginPreviewRequest {
            op: PluginPreviewOp::Rollback,
            plugin_ids: Vec::new(),
            plan_id: None,
        })
        .unwrap()
        .unwrap();
    assert!(rollback.proposed_layout_ids.contains(&dep_layout));
    assert!(!rollback.proposed_layout_ids.contains(&replacement));
    assert_eq!(rollback.proposed_view_controls[&survivor], controls);
    for preview in [preview, rollback] {
        assert!(preview.proposed_layout_ids.contains(&unprojected));
        assert!(!preview.proposed_view_controls.contains_key(&unprojected));
        assert!(!preview.changed_layout_ids.contains(&unprojected));
        assert!(!preview.changed_layout_ids.contains(&survivor));
        assert!(preview.changed_layout_ids.contains(&app_layout));
    }
}

#[test]
fn a_second_install_is_refused_immediately_while_the_install_lock_is_held() {
    let (scratch, remotes) = setup();
    remotes
        .repo("o", "app", None)
        .publish(&Release::new("1.0.0"));
    let harness = Harness::new(scratch.path(), None);
    let plan = harness.resolve("o/app");
    let held = InstallLock::try_acquire(&harness.state).unwrap().unwrap();
    let started = Instant::now();
    let (status, body) = harness.post("/plugins/install", json!({"plan_id": plan.plan_id}));
    assert_eq!(status, 409, "{body}");
    assert!(body["error"].as_str().unwrap().contains("already running"));
    assert_eq!(harness.post("/plugins/rollback", json!({})).0, 409);
    assert_eq!(
        harness
            .post(
                &format!("/plugins/{}/uninstall", "github.com%2Fo%2Fapp"),
                json!({})
            )
            .0,
        409
    );
    assert!(started.elapsed() < Duration::from_secs(5));
    drop(held);
    // The refused plan was not spent.
    harness.install_plan(&plan);
    harness.running(APP, "1.0.0");
}

#[test]
fn directories_no_lockfile_references_are_removed_at_startup_and_both_lockfiles_protect_theirs() {
    let (scratch, remotes) = setup();
    let repo = remotes.repo("o", "app", None);
    repo.publish(&Release::new("1.0.0"));
    repo.publish(&Release::new("2.0.0"));
    let (v1_code, v1_data, v2_code, v2_data, hash);
    {
        let harness = Harness::new(scratch.path(), None);
        harness.install("o/app@1.0.0");
        harness.running(APP, "1.0.0");
        v1_code = harness.code_root(APP);
        v1_data = harness.data_dir(APP);
        harness.install("o/app@2.0.0");
        harness.running(APP, "2.0.0");
        v2_code = harness.code_root(APP);
        v2_data = harness.data_dir(APP);
        hash = lockfile::id_hash(&CanonicalPluginId::parse(APP).unwrap());
        // What a SIGKILL in the middle of an install leaves behind.
        let state = &harness.state;
        for orphan in [
            state.join("plugins").join(&hash).join("9.9.9+deadbeef0000"),
            state.join("plugins").join(&hash).join(".tmp-half-written"),
            state.join("data").join(&hash).join("9.9.9+deadbeef0000"),
            state.join("plugins/ffffffffffffffff/1.0.0+aaaaaaaaaaaa"),
        ] {
            fs::create_dir_all(&orphan).unwrap();
            fs::write(orphan.join("partial"), "x").unwrap();
        }
        fs::write(state.join(".tmpAbCdEf"), "x").unwrap();
        fs::write(state.join("plugins.lock.toml.tmp"), "x").unwrap();
    }
    let harness = Harness::new(scratch.path(), None);
    let state = &harness.state;
    assert!(!state
        .join("plugins")
        .join(&hash)
        .join("9.9.9+deadbeef0000")
        .exists());
    assert!(!state
        .join("plugins")
        .join(&hash)
        .join(".tmp-half-written")
        .exists());
    assert!(!state
        .join("data")
        .join(&hash)
        .join("9.9.9+deadbeef0000")
        .exists());
    assert!(!state.join("plugins/ffffffffffffffff").exists());
    assert!(!state.join(".tmpAbCdEf").exists());
    assert!(!state.join("plugins.lock.toml.tmp").exists());
    // v2 is in plugins.lock.toml, v1 only in plugins.lock.prev.toml.
    for kept in [&v1_code, &v1_data, &v2_code, &v2_data] {
        assert!(kept.is_dir(), "{} was deleted", kept.display());
    }
    harness.running(APP, "2.0.0");
}

#[test]
fn a_new_version_that_fails_its_health_check_leaves_the_old_one_running_and_untouched() {
    let (scratch, remotes) = setup();
    let repo = remotes.repo("o", "app", None);
    repo.publish(&Release::new("1.0.0"));
    let harness = Harness::new(scratch.path(), None);
    harness.install("o/app");
    harness.running(APP, "1.0.0");
    let old_data = harness.data_dir(APP);
    fs::write(old_data.join("important.txt"), "original").unwrap();
    let old_runs = fs::read_to_string(old_data.join("runs")).unwrap();
    let before = harness.lockfile();

    let bad = repo.publish(&Release::new("2.0.0").unhealthy());
    let plan = harness.resolve("o/app");
    assert_eq!(plan.nodes[0].commit_sha, bad);
    let events = harness.install_plan(&plan);
    let Some(PluginInstallEvent::Error { message }) = events.last() else {
        panic!("{events:?}")
    };
    assert!(message.contains("unhealthy"), "{message}");
    assert!(message.contains("broken on purpose"), "{message}");

    assert_eq!(harness.lockfile(), before, "the lockfile did not move");
    harness.running(APP, "1.0.0");
    let hash = lockfile::id_hash(&CanonicalPluginId::parse(APP).unwrap());
    let leftovers = |root: &str| -> Vec<String> {
        fs::read_dir(harness.state.join(root).join(&hash))
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect()
    };
    assert_eq!(leftovers("plugins").len(), 1, "{:?}", leftovers("plugins"));
    assert_eq!(leftovers("data").len(), 1, "{:?}", leftovers("data"));
    assert_eq!(
        fs::read_to_string(old_data.join("important.txt")).unwrap(),
        "original"
    );
    assert_eq!(fs::read_to_string(old_data.join("runs")).unwrap(), old_runs);
}

#[test]
fn rollback_after_a_full_restart_runs_the_old_version_on_its_own_uncorrupted_data() {
    let (scratch, remotes) = setup();
    let repo = remotes.repo("o", "app", None);
    repo.publish(&Release::new("1.0.0"));
    repo.publish(&Release::new("2.0.0"));
    let v1_data;
    {
        let harness = Harness::new(scratch.path(), None);
        harness.install("o/app@1.0.0");
        harness.running(APP, "1.0.0");
        v1_data = harness.data_dir(APP);
        fs::write(v1_data.join("important.txt"), "original").unwrap();
        let list = harness.install("o/app@2.0.0");
        assert!(list
            .plugins
            .iter()
            .any(|plugin| plugin.id == APP && plugin.can_rollback));
        harness.running(APP, "2.0.0");
        let v2_data = harness.data_dir(APP);
        assert_ne!(v1_data, v2_data);
        // The new version started from a copy and then changed it.
        assert_eq!(
            fs::read_to_string(v2_data.join("important.txt")).unwrap(),
            "mutated by v2"
        );
        assert_eq!(
            fs::read_to_string(v1_data.join("important.txt")).unwrap(),
            "original"
        );
    }
    let harness = Harness::new(scratch.path(), None);
    harness.running(APP, "2.0.0");
    let listed = harness.api.list_plugins().unwrap();
    assert!(listed.rollback_available);
    let preview = harness
        .api
        .preview_plugins(&PluginPreviewRequest {
            op: PluginPreviewOp::Rollback,
            plugin_ids: Vec::new(),
            plan_id: None,
        })
        .unwrap();
    assert!(preview.blocked_by_dependents.is_empty());

    let rolled = harness.api.rollback_plugins().unwrap();
    assert!(rolled
        .plugins
        .iter()
        .any(|plugin| plugin.id == APP && plugin.version == "1.0.0"));
    harness.running(APP, "1.0.0");
    assert_eq!(harness.entry(APP).version.to_string(), "1.0.0");
    assert_eq!(harness.data_dir(APP), v1_data);
    assert_eq!(
        fs::read_to_string(v1_data.join("important.txt")).unwrap(),
        "original"
    );

    // Rolling back again undoes the rollback.
    harness.api.rollback_plugins().unwrap();
    harness.running(APP, "2.0.0");
    assert_eq!(
        fs::read_to_string(v1_data.join("important.txt")).unwrap(),
        "original"
    );
}

#[test]
fn rollback_without_history_is_not_found() {
    let (scratch, _remotes) = setup();
    let harness = Harness::new(scratch.path(), None);
    assert_eq!(harness.post("/plugins/rollback", json!({})).0, 404);
}

#[test]
fn uninstall_is_blocked_by_dependents_and_disabling_cascades_on_request() {
    let (scratch, remotes) = setup();
    remotes
        .repo("o", "dep", None)
        .publish(&Release::new("1.0.0"));
    remotes
        .repo("o", "app", None)
        .publish(&Release::new("1.0.0").dep(DEP, "^1"));
    let bundled = scratch.path().join("bundled");
    fs::create_dir_all(bundled.join("demo")).unwrap();
    fs::write(
        bundled.join("demo/spatial-plugin.toml"),
        "id = \"demo\"\nversion = \"1.0.0\"\nhost_api = \"^1\"\nruntime = \"rust\"\nentry = \"worker\"\n",
    )
    .unwrap();
    fs::write(bundled.join("demo/worker"), "").unwrap();
    let harness = Harness::new(scratch.path(), Some(&bundled));
    harness.install("o/app");
    harness.running(APP, "1.0.0");
    harness.running(DEP, "1.0.0");

    let preview = harness
        .api
        .preview_plugins(&PluginPreviewRequest {
            op: PluginPreviewOp::Uninstall,
            plugin_ids: vec![DEP.to_owned()],
            plan_id: None,
        })
        .unwrap();
    assert_eq!(preview.blocked_by_dependents, [APP]);
    let (status, body) = harness.post("/plugins/github.com%2Fo%2Fdep/uninstall", json!({}));
    assert_eq!(status, 409, "{body}");
    assert!(body["error"].as_str().unwrap().contains(APP), "{body}");
    assert_eq!(harness.lockfile().plugins.len(), 2);

    // Disabling a dependency needs the cascade and then takes its dependents along.
    assert!(harness.api.disable_plugin(DEP, false).is_err());
    let list = harness.api.disable_plugin(DEP, true).unwrap();
    for id in [APP, DEP] {
        assert!(
            !list
                .plugins
                .iter()
                .find(|plugin| plugin.id == id)
                .unwrap()
                .enabled
        );
    }
    harness.api.enable_plugin(DEP).unwrap();
    harness.api.enable_plugin(APP).unwrap();

    // A built-in plugin cannot be uninstalled or replaced.
    assert_eq!(
        harness
            .post("/plugins/builtin%3Ademo/uninstall", json!({}))
            .0,
        400
    );
    let (status, body) = harness.post("/plugins/resolve", json!({"spec": "builtin:demo"}));
    assert_eq!(status, 400);
    assert!(
        body["error"].as_str().unwrap().contains("Built-in"),
        "{body}"
    );
    assert_eq!(
        harness
            .post("/plugins/github.com%2Fo%2Fnone/uninstall", json!({}))
            .0,
        404
    );

    // Removing the root also removes the dependency only it needed.
    let list = harness.api.uninstall_plugin(APP, false).unwrap();
    assert!(!list
        .plugins
        .iter()
        .any(|plugin| plugin.id == APP || plugin.id == DEP));
    assert!(harness.lockfile().plugins.is_empty());
    assert!(harness.api.list_plugins().unwrap().rollback_available);
    // ... and the removal can be rolled back.
    harness.api.rollback_plugins().unwrap();
    harness.running(APP, "1.0.0");
    harness.running(DEP, "1.0.0");
}

#[test]
fn bundled_dependencies_gate_resolution_and_a_changed_bundle_disables_at_startup() {
    let (scratch, remotes) = setup();
    let repo = remotes.repo("o", "app", None);
    // Slower than the time a crash-looping dependency takes to be disabled.
    repo.publish(
        &Release::new("1.0.0")
            .dep("builtin:demo", "^1")
            .slow_start(1500),
    );
    repo.publish(&Release::new("2.0.0").dep("builtin:demo", "^2"));
    let bundled = scratch.path().join("bundled");
    let write_demo = |version: &str| {
        fs::create_dir_all(bundled.join("demo")).unwrap();
        fs::write(
            bundled.join("demo/spatial-plugin.toml"),
            format!("id = \"demo\"\nversion = \"{version}\"\nhost_api = \"^1\"\nruntime = \"rust\"\nentry = \"worker\"\n"),
        )
        .unwrap();
        // A working dependency, so only the version gate decides the outcome.
        let worker = bundled.join("demo/worker");
        fs::write(&worker, worker_script(&Release::new(version))).unwrap();
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o755)).unwrap();
    };
    write_demo("1.0.0");
    {
        let harness = Harness::new(scratch.path(), Some(&bundled));
        // 2.0.0 needs a bundled demo ^2, so the older release is chosen.
        let plan = harness.resolve("o/app");
        assert_eq!(plan.nodes[0].version, "1.0.0");
        let (status, body) = harness.post("/plugins/resolve", json!({"spec": "o/app@2.0.0"}));
        assert_eq!(status, 409, "{body}");
        assert!(
            body["error"]
                .as_str()
                .unwrap()
                .contains("bundled version is 1.0.0"),
            "{body}"
        );
        harness.install_plan(&plan);
        harness.running(APP, "1.0.0");
    }
    write_demo("3.0.0");
    let harness = Harness::new(scratch.path(), Some(&bundled));
    let list = harness.api.list_plugins().unwrap();
    let app = list.plugins.iter().find(|plugin| plugin.id == APP).unwrap();
    assert!(!app.enabled);
    assert_eq!(app.status, PluginStatus::Error);
    let message = app.status_message.as_deref().unwrap();
    assert!(
        message.contains("builtin:demo") && message.contains("3.0.0"),
        "{message}"
    );
}

#[test]
fn builds_and_plugins_never_see_forge_credentials() {
    let (scratch, remotes) = setup();
    remotes
        .repo("o", "app", None)
        .publish(&Release::new("1.0.0"));
    // SAFETY-free in this edition; only children can observe it and they start from an empty environment.
    std::env::set_var("GITHUB_TOKEN", "ghs_secret");
    std::env::set_var("GH_TOKEN", "gho_secret");
    let harness = Harness::new(scratch.path(), None);
    harness.install("o/app");
    harness.running(APP, "1.0.0");
    let seen = fs::read_to_string(harness.data_dir(APP).join("env-1.0.0")).unwrap();
    std::env::remove_var("GITHUB_TOKEN");
    std::env::remove_var("GH_TOKEN");
    assert!(seen.contains("SPATIAL_DATA_DIR"));
    for stripped in ["GITHUB_TOKEN", "GH_TOKEN", "GIT_ASKPASS", "SSH_AUTH_SOCK"] {
        assert!(
            !seen.lines().any(|name| name == stripped),
            "{stripped} leaked: {seen}"
        );
    }
}

#[test]
fn preflight_names_missing_toolchains_and_a_verified_asset_needs_no_compiler() {
    let (scratch, remotes) = setup();
    let mut needs = Release::new("1.0.0");
    needs.requires.push("ffmpeg".to_owned());
    remotes.repo("o", "app", None).publish(&needs);

    // A prebuilt executable served over plain HTTP (the test fetcher allows it).
    let asset = worker_script(&Release::new("1.0.0"));
    let digest = hex::encode(Sha256::digest(asset.as_bytes()));
    let served = Arc::new(Mutex::new(asset.clone().into_bytes()));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let body = served.clone();
    thread::spawn(move || {
        // Stop at the first failed accept: one that keeps failing would
        // spin this thread (#53).
        for stream in listener.incoming().map_while(Result::ok) {
            let mut stream = stream;
            let mut request = [0_u8; 2048];
            let _ = stream.read(&mut request);
            let bytes = body.lock().unwrap().clone();
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                bytes.len()
            );
            let _ = stream.write_all(&bytes);
        }
    });
    let mut prebuilt = Release::new("1.0.0");
    prebuilt.requires.push("ffmpeg".to_owned());
    prebuilt.asset = Some((format!("http://127.0.0.1:{port}/worker"), digest));
    remotes.repo("o", "fast", None).publish(&prebuilt);

    let harness = Harness::new(scratch.path(), None);
    for tool in ["cargo", "ffmpeg"] {
        harness
            .builder
            .missing
            .lock()
            .unwrap()
            .insert(tool.to_owned());
    }
    let plan = harness.resolve("o/app");
    assert_eq!(
        plan.preflight_errors.len(),
        2,
        "{:?}",
        plan.preflight_errors
    );
    assert!(plan
        .preflight_errors
        .iter()
        .any(|error| error.contains("`cargo`") && error.contains("rustup")));
    assert!(plan
        .preflight_errors
        .iter()
        .any(|error| error.contains("`ffmpeg`")));

    let fast = harness.resolve("o/fast");
    let node = &fast.nodes[0];
    assert_eq!(node.build_recipe, "prebuilt-asset");
    assert!(node
        .asset_url
        .as_deref()
        .unwrap()
        .starts_with("http://127.0.0.1"));
    assert_eq!(
        fast.preflight_errors.len(),
        1,
        "{:?}",
        fast.preflight_errors
    );
    assert!(fast.preflight_errors[0].contains("`ffmpeg`"));
    harness.builder.missing.lock().unwrap().clear();

    // A tampered asset is refused and leaves nothing behind.
    *served.lock().unwrap() = b"#!/bin/sh\necho tampered\n".to_vec();
    let events = harness.install_plan(&fast);
    let Some(PluginInstallEvent::Error { message }) = events.last() else {
        panic!("{events:?}")
    };
    assert!(message.contains("digest mismatch"), "{message}");
    assert!(harness.lockfile().plugins.is_empty());
    let leftovers = |root: &str| {
        fs::read_dir(harness.state.join(root))
            .map(|entries| entries.flatten().count())
            .unwrap_or(0)
    };
    assert_eq!(leftovers("plugins"), 0);
    assert_eq!(leftovers("data"), 0);

    // The genuine asset installs without invoking any build.
    *served.lock().unwrap() = asset.into_bytes();
    let fast = harness.resolve("o/fast");
    let events = harness.install_plan(&fast);
    assert!(
        matches!(events.last(), Some(PluginInstallEvent::Done { .. })),
        "{events:?}"
    );
    harness.running(&id_of("o", "fast", None), "1.0.0");
    assert!(harness.builder.built.lock().unwrap().is_empty());
}

#[test]
fn sandboxed_plugins_carry_no_native_disclosure_and_bad_requests_are_refused() {
    let (scratch, remotes) = setup();
    remotes
        .repo("o", "lua", None)
        .publish(&Release::new("1.0.0").luau());
    let harness = Harness::new(scratch.path(), None);
    let plan = harness.resolve("o/lua");
    assert!(!plan.nodes[0].os_trusted);
    assert!(plan.disclosure.is_empty());
    assert!(plan.nodes[0].permissions.is_empty());
    assert_eq!(plan.nodes[0].build_recipe, "none");

    for spec in [
        "",
        "path:/tmp/x",
        "builtin:shapes",
        "o/lua@banana",
        "o/missing",
    ] {
        let (status, body) = harness.post("/plugins/resolve", json!({"spec": spec}));
        assert_eq!(status, 400, "{spec}: {body}");
    }
    let (status, body) = harness.post("/plugins/resolve", json!({"spec": ""}));
    assert_eq!(status, 400);
    assert!(body["error"].as_str().is_some());
    // update_all with nothing installed is an empty plan, not an error.
    let all = harness
        .api
        .resolve_plugin(&PluginResolveRequest {
            spec: String::new(),
            update_all: true,
        })
        .unwrap();
    assert!(all.nodes.is_empty());
}

#[test]
fn a_cancelled_install_removes_what_it_staged_and_keeps_the_lockfile() {
    let (scratch, remotes) = setup();
    remotes
        .repo("o", "app", None)
        .publish(&Release::new("1.0.0"));
    let state = scratch.path().join("state");
    fs::create_dir_all(&state).unwrap();
    let state = state.canonicalize().unwrap();
    let options = PkgOptions {
        fetcher: Some(Arc::new(GitFetcher::with_local_remotes(
            scratch.path().join("remotes"),
            &state,
        ))),
        builder: Some(Arc::new(FixtureBuilder::default())),
        install_timeout: Duration::from_secs(60),
    };
    let supervisor = Supervisor::start(&state, None, &[]).unwrap();
    let packages = PackageManager::new(&state, supervisor, options);
    let plan = packages
        .resolve(PluginResolveRequest {
            spec: "o/app".to_owned(),
            update_all: false,
        })
        .unwrap();
    let job = packages.begin_install(&plan.plan_id).unwrap();
    let mut seen = 0;
    job.run(|event| {
        seen += 1;
        // Refuse everything after the checkout began, as a closed connection would.
        !matches!(event, PluginInstallEvent::Log { .. })
    });
    assert!(seen >= 1);
    assert!(lockfile::load_current(&state).unwrap().plugins.is_empty());
    assert!(!state.join("plugins.lock.toml").exists());
    let leftover = fs::read_dir(state.join("plugins"))
        .map(|entries| entries.flatten().count())
        .unwrap_or(0);
    assert_eq!(leftover, 0);
    // The lock was released with the job.
    assert!(InstallLock::try_acquire(&state).unwrap().is_some());
    assert_eq!(HOST_API_VERSION, "1.0.0");
}

#[test]
fn an_entry_that_points_outside_the_plugin_is_refused_before_anything_is_written() {
    let (scratch, remotes) = setup();
    let victim = scratch.path().join("outside-file");
    let digest = hex::encode(Sha256::digest(b"payload"));
    let mut release = Release::new("1.0.0");
    release.entry = Some(victim.to_string_lossy().into_owned());
    release.asset = Some(("http://127.0.0.1:9/never-fetched".to_owned(), digest));
    remotes.repo("o", "app", None).publish(&release);
    let harness = Harness::new(scratch.path(), None);
    let plan = harness.resolve("o/app");
    let events = harness.install_plan(&plan);
    let Some(PluginInstallEvent::Error { message }) = events.last() else {
        panic!("{events:?}")
    };
    assert!(message.contains("relative path"), "{message}");
    assert!(!victim.exists());
    assert!(harness.lockfile().plugins.is_empty());
}
