//! Updates of bundled `builtin:` plugins through the package manager, against
//! a real local bare monorepo served over `file://`; nothing here touches the
//! network.
#![cfg(unix)]

use std::fs;
use std::os::fd::FromRawFd;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use spatial_api::{
    ControlValue, ControlValues, PluginInstallEvent, PluginPreviewOp, PluginPreviewRequest,
    PluginResolveRequest, PluginResolveResponse, PluginStatus, PluginSummary,
};
use spatial_host::pkgmgr::build::{BuildJob, Builder, Tick};
use spatial_host::pkgmgr::{lockfile, GitFetcher, PackageManager, PkgOptions};
use spatial_host::supervisor::Supervisor;
use spatial_plugin_protocol::content::methods::*;
use spatial_plugin_protocol::{
    read_frame, write_json_rpc, CanonicalPluginId, MemoryBudget, PluginManifest, RpcMessage,
    RpcResponse,
};

const SHAPES: &str = "builtin:shapes";
const PLAIN: &str = "builtin:plain";
const SOURCE: &str = "github.com/o/mono//plugins/shapes";

/// Every fixture version, bundled or installed, runs this test binary.
#[test]
fn plugin_process() {
    let Ok(raw) = std::env::var("SPATIAL_HOST_FD") else {
        return;
    };
    let mut socket = unsafe { UnixStream::from_raw_fd(raw.parse().unwrap()) };
    let data = PathBuf::from(std::env::var_os("SPATIAL_DATA_DIR").unwrap());
    let version = std::env::var("PLUGIN_VERSION").unwrap_or_default();
    if std::env::var("PLUGIN_MUTATE").is_ok_and(|value| value == "1") {
        fs::write(data.join("important.txt"), format!("written by {version}")).unwrap();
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

fn write_worker(dir: &Path, version: &str, mutate: bool, healthy: bool) {
    let exe = std::env::current_exe().unwrap();
    let escaped = exe.to_str().unwrap().replace('\'', "'\"'\"'");
    let script = format!(
        "#!/bin/sh\nPLUGIN_VERSION={version} PLUGIN_MUTATE={} PLUGIN_HEALTH={} \
         exec '{escaped}' --exact plugin_process --nocapture\n",
        u8::from(mutate),
        if healthy { "ok" } else { "bad" },
    );
    spatial_test_support::write_script(dir.join("worker"), &script);
}

fn manifest(id: &str, version: &str, update_source: Option<&str>, network: &[&str]) -> String {
    let mut raw = format!(
        "id = \"{id}\"\nversion = \"{version}\"\nhost_api = \"^1\"\nruntime = \"rust\"\nentry = \"worker\"\n"
    );
    if let Some(source) = update_source {
        raw.push_str(&format!("update_source = \"{source}\"\n"));
    }
    let hosts: Vec<_> = network.iter().map(|host| format!("\"{host}\"")).collect();
    raw.push_str(&format!(
        "[permissions]\nnetwork = [{}]\n[[layouts]]\nid = \"{id}\"\nlabel = \"Fixture\"\n",
        hosts.join(", ")
    ));
    raw
}

/// One release of the shapes plugin in the monorepo.
struct Release {
    version: &'static str,
    network: &'static [&'static str],
    healthy: bool,
    id: &'static str,
}

impl Release {
    fn new(version: &'static str) -> Self {
        Self {
            version,
            network: &[],
            healthy: true,
            id: "shapes",
        }
    }
}

/// Bundled plugins, the monorepo their releases are tagged in, and the
/// package manager's state directory.
struct Fixture {
    _scratch: tempfile::TempDir,
    state: PathBuf,
    bundled: PathBuf,
    remotes: PathBuf,
    bare: PathBuf,
    work: PathBuf,
}

/// Stands in for the toolchains; nothing needs compiling.
struct NoopBuilder;

impl Builder for NoopBuilder {
    fn has_tool(&self, name: &str) -> bool {
        name != "git" || spatial_host::pkgmgr::build::on_path("git")
    }

    fn build(&self, job: &mut BuildJob<'_>) -> anyhow::Result<()> {
        (job.tick)(Tick::Line(format!("building {}", job.id)));
        Ok(())
    }
}

/// A running host: its supervisor and package manager.
struct Running {
    supervisor: Supervisor,
    packages: PackageManager,
}

impl Fixture {
    fn new() -> Self {
        let scratch = tempfile::tempdir().unwrap();
        let root = scratch.path();
        let state = root.join("state");
        fs::create_dir_all(&state).unwrap();
        let state = state.canonicalize().unwrap();
        let remotes = root.join("remotes");
        let bare = remotes.join("o/mono.git");
        let work = root.join("work");
        fs::create_dir_all(&bare).unwrap();
        git(&bare, &["init", "--bare", "-q"]);
        git(&bare, &["config", "uploadpack.allowFilter", "true"]);
        git(&bare, &["config", "uploadpack.allowAnySHA1InWant", "true"]);
        fs::create_dir_all(&work).unwrap();
        git(&work, &["init", "-q", "-b", "main"]);
        let fixture = Self {
            bundled: root.join("bundled"),
            _scratch: scratch,
            state,
            remotes,
            bare,
            work,
        };
        fixture.bundle("shapes", "0.1.0", Some(SOURCE));
        fixture.bundle("plain", "1.0.0", None);
        fixture
    }

    /// Ships `name` at `version` with the host, as a host upgrade would.
    fn bundle(&self, name: &str, version: &str, update_source: Option<&str>) {
        let dir = self.bundled.join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("spatial-plugin.toml"),
            manifest(name, version, update_source, &[]),
        )
        .unwrap();
        write_worker(&dir, version, false, true);
    }

    /// Commits and tags a release under `plugins/shapes`; returns the commit.
    fn publish(&self, release: &Release) -> String {
        let dir = self.work.join("plugins/shapes");
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("spatial-plugin.toml"),
            manifest(release.id, release.version, Some(SOURCE), release.network),
        )
        .unwrap();
        fs::write(
            dir.join("Cargo.toml"),
            "[package]\nname = \"shapes\"\nversion = \"0.0.0\"\n[workspace]\n",
        )
        .unwrap();
        fs::write(dir.join("Cargo.lock"), "").unwrap();
        write_worker(&dir, release.version, true, release.healthy);
        fs::write(self.work.join("README"), release.version).unwrap();
        git(&self.work, &["add", "-A"]);
        git(
            &self.work,
            &[
                "commit",
                "-q",
                "-m",
                &format!("release {}", release.version),
            ],
        );
        let tag = format!("plugins/shapes/v{}", release.version);
        git(&self.work, &["tag", "-a", "-m", &tag, &tag]);
        let bare = self.bare.to_str().unwrap().to_owned();
        git(
            &self.work,
            &["push", "-q", &bare, "HEAD:refs/heads/main", "--tags"],
        );
        git(&self.work, &["rev-parse", "HEAD"])
    }

    /// Starts a host the way the server does, after startup cleanup.
    fn start(&self) -> Running {
        spatial_host::pkgmgr::startup(&self.state);
        let supervisor = Supervisor::start(&self.state, Some(&self.bundled), &[]).unwrap();
        let packages = PackageManager::new(
            &self.state,
            supervisor.clone(),
            PkgOptions {
                fetcher: Some(Arc::new(GitFetcher::with_local_remotes(
                    &self.remotes,
                    &self.state,
                ))),
                builder: Some(Arc::new(NoopBuilder)),
                install_timeout: Duration::from_secs(120),
            },
        );
        Running {
            supervisor,
            packages,
        }
    }

    fn lockfile(&self) -> spatial_plugin_protocol::PluginsLockfile {
        lockfile::load_current(&self.state).unwrap()
    }

    fn entry(&self) -> Option<spatial_plugin_protocol::LockedPlugin> {
        self.lockfile()
            .find(&CanonicalPluginId::parse(SHAPES).unwrap())
            .cloned()
    }

    /// The data directory of the bundled copy.
    fn bundled_data(&self) -> PathBuf {
        let id = CanonicalPluginId::parse(SHAPES).unwrap();
        self.state.join("plugins").join(id.short_hash())
    }

    fn installed_data(&self) -> PathBuf {
        lockfile::data_path(&self.state, &self.entry().unwrap()).unwrap()
    }
}

impl Running {
    fn resolve(&self, spec: &str, update_all: bool) -> PluginResolveResponse {
        self.packages
            .resolve(PluginResolveRequest {
                spec: spec.to_owned(),
                update_all,
            })
            .unwrap()
    }

    /// Installs a plan; returns its last event.
    fn install(&self, plan: &PluginResolveResponse) -> PluginInstallEvent {
        assert!(
            plan.preflight_errors.is_empty(),
            "{:?}",
            plan.preflight_errors
        );
        let mut last = None;
        self.packages
            .begin_install(&plan.plan_id)
            .unwrap()
            .run(|event| {
                last = Some(event);
                true
            });
        last.unwrap()
    }

    fn update(&self, spec: &str) {
        let plan = self.resolve(spec, false);
        let event = self.install(&plan);
        assert!(
            matches!(event, PluginInstallEvent::Done { .. }),
            "{event:?}"
        );
    }

    fn summary(&self, id: &str) -> PluginSummary {
        self.supervisor
            .list()
            .unwrap()
            .plugins
            .into_iter()
            .find(|plugin| plugin.id == id)
            .unwrap()
    }

    fn running(&self, id: &str, version: &str) -> PluginSummary {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let summary = self.summary(id);
            if summary.version == version && summary.status == PluginStatus::Running {
                return summary;
            }
            assert!(
                Instant::now() < deadline,
                "{id} {version} never ran: {summary:?}"
            );
            thread::sleep(Duration::from_millis(50));
        }
    }

    fn dir(&self, id: &str) -> PathBuf {
        self.supervisor
            .plugins()
            .unwrap()
            .into_iter()
            .find(|plugin| plugin.id.to_string() == id)
            .unwrap()
            .dir
    }
}

fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap()
}

#[test]
fn an_opted_in_builtin_updates_in_place_and_keeps_its_identity_across_a_restart() {
    let fixture = Fixture::new();
    let commit = fixture.publish(&Release::new("0.2.0"));
    let settings = ControlValues::from([("style".into(), ControlValue::Text("round".into()))]);
    {
        let host = fixture.start();
        let bundled = host.running(SHAPES, "0.1.0");
        assert!(bundled.updatable && !bundled.bundled_override);
        assert!(!host.running(PLAIN, "1.0.0").updatable);
        host.supervisor.configure(SHAPES, settings.clone()).unwrap();
        fs::write(fixture.bundled_data().join("important.txt"), "bundled").unwrap();

        let plan = host.resolve(SHAPES, false);
        assert_eq!(plan.nodes.len(), 1, "{:?}", plan.nodes);
        let node = &plan.nodes[0];
        assert_eq!(node.id, SHAPES);
        assert_eq!(node.alias, bundled.alias);
        assert_eq!(node.version, "0.2.0");
        assert_eq!(node.commit_sha, commit);
        assert!(node.is_update);
        assert_eq!(node.previous_version.as_deref(), Some("0.1.0"));
        let event = host.install(&plan);
        assert!(
            matches!(event, PluginInstallEvent::Done { .. }),
            "{event:?}"
        );

        let updated = host.running(SHAPES, "0.2.0");
        assert_eq!(updated.alias, bundled.alias);
        assert!(updated.builtin && updated.bundled_override && updated.updatable);
        let entry = fixture.entry().unwrap();
        assert_eq!(entry.source.unwrap().to_string(), SOURCE);
        assert!(entry.root);
        // Copy-on-upgrade: the update started from the bundled data, which
        // stays untouched for the bundled copy.
        assert_eq!(
            read(&fixture.installed_data().join("important.txt")),
            "written by 0.2.0"
        );
        assert_eq!(
            read(&fixture.bundled_data().join("important.txt")),
            "bundled"
        );
        assert!(fixture.bundled.join("shapes/spatial-plugin.toml").is_file());
        // Nothing newer: the update is current.
        assert!(host.resolve(SHAPES, false).nodes.is_empty());
    }

    let host = fixture.start();
    let restarted = host.running(SHAPES, "0.2.0");
    assert!(restarted.bundled_override);
    let plugin = host
        .supervisor
        .plugins()
        .unwrap()
        .into_iter()
        .find(|plugin| plugin.id.to_string() == SHAPES)
        .unwrap();
    assert_eq!(plugin.settings, settings);
    assert_eq!(plugin.alias.as_str(), "shapes");
    assert_eq!(plugin.data_dir, fixture.installed_data());
}

#[test]
fn update_all_finds_opted_in_and_updated_builtins_and_skips_the_rest() {
    let fixture = Fixture::new();
    let host = fixture.start();
    host.running(SHAPES, "0.1.0");
    // No release newer than the bundled copy yet.
    fixture.publish(&Release::new("0.1.0"));
    assert!(host.resolve("", true).nodes.is_empty());

    fixture.publish(&Release::new("0.2.0"));
    let plan = host.resolve("", true);
    let ids: Vec<_> = plan.nodes.iter().map(|node| node.id.as_str()).collect();
    assert_eq!(ids, [SHAPES]);
    host.install(&plan);
    host.running(SHAPES, "0.2.0");

    fixture.publish(&Release::new("0.3.0"));
    let plan = host.resolve("", true);
    assert_eq!(plan.nodes.len(), 1);
    assert_eq!(plan.nodes[0].version, "0.3.0");
    assert_eq!(plan.nodes[0].previous_version.as_deref(), Some("0.2.0"));
    host.install(&plan);
    host.running(SHAPES, "0.3.0");
    assert!(host.resolve("", true).nodes.is_empty());

    let error = host
        .packages
        .resolve(PluginResolveRequest {
            spec: PLAIN.into(),
            update_all: false,
        })
        .unwrap_err();
    assert_eq!(error.status(), 400);
    assert!(
        error.message().contains("declares no update_source"),
        "{error}"
    );
    let error = host
        .packages
        .resolve(PluginResolveRequest {
            spec: "builtin:missing".into(),
            update_all: false,
        })
        .unwrap_err();
    assert_eq!(error.status(), 400);
}

#[test]
fn a_release_that_claims_another_plugin_is_never_offered() {
    let fixture = Fixture::new();
    let host = fixture.start();
    fixture.publish(&Release {
        id: "impostor",
        ..Release::new("0.2.0")
    });
    assert!(host.resolve(SHAPES, false).nodes.is_empty());
}

#[test]
fn new_permissions_need_approval_and_a_failed_activation_keeps_the_running_version() {
    let fixture = Fixture::new();
    let host = fixture.start();
    host.running(SHAPES, "0.1.0");

    fixture.publish(&Release {
        healthy: false,
        ..Release::new("0.2.0")
    });
    let plan = host.resolve(SHAPES, false);
    let PluginInstallEvent::Error { message } = host.install(&plan) else {
        panic!("an unhealthy update must fail")
    };
    assert!(message.contains("broken on purpose"), "{message}");
    assert!(fixture.lockfile().plugins.is_empty());
    host.running(SHAPES, "0.1.0");
    assert_eq!(host.dir(SHAPES), fixture.bundled.join("shapes"));
    assert!(!host.summary(SHAPES).bundled_override);

    fixture.publish(&Release {
        network: &["example.com"],
        ..Release::new("0.3.0")
    });
    let plan = host.resolve(SHAPES, false);
    assert_eq!(plan.nodes[0].added_permissions, ["network:example.com"]);
    assert!(!plan.disclosure.is_empty());
    host.install(&plan);
    host.running(SHAPES, "0.3.0");
    let before = fixture.lockfile();

    fixture.publish(&Release {
        healthy: false,
        ..Release::new("0.4.0")
    });
    let plan = host.resolve(SHAPES, false);
    assert!(plan.nodes[0].added_permissions.is_empty());
    assert!(matches!(
        host.install(&plan),
        PluginInstallEvent::Error { .. }
    ));
    assert_eq!(fixture.lockfile(), before);
    host.running(SHAPES, "0.3.0");
}

#[test]
fn rollback_returns_to_the_previous_update_and_then_to_the_bundled_copy() {
    let fixture = Fixture::new();
    fixture.publish(&Release::new("0.2.0"));
    fixture.publish(&Release::new("0.3.0"));
    let host = fixture.start();
    host.running(SHAPES, "0.1.0");
    fs::write(fixture.bundled_data().join("important.txt"), "bundled").unwrap();

    host.update("builtin:shapes@0.2.0");
    host.running(SHAPES, "0.2.0");
    let v2_data = fixture.installed_data();
    fs::write(v2_data.join("kept.txt"), "kept by 0.2.0").unwrap();
    host.update(SHAPES);
    host.running(SHAPES, "0.3.0");
    assert!(host.summary(SHAPES).can_rollback);
    let v3_data = fixture.installed_data();
    assert_ne!(v3_data, v2_data);
    assert_eq!(read(&v3_data.join("kept.txt")), "kept by 0.2.0");
    fs::write(v3_data.join("kept.txt"), "changed by 0.3.0").unwrap();

    let list = host.packages.rollback().unwrap();
    assert!(list
        .plugins
        .iter()
        .any(|plugin| plugin.id == SHAPES && plugin.version == "0.2.0"));
    host.running(SHAPES, "0.2.0");
    assert_eq!(fixture.installed_data(), v2_data);
    assert_eq!(read(&v2_data.join("kept.txt")), "kept by 0.2.0");

    // From a first update, rollback returns to the bundled copy and its data.
    let fixture = Fixture::new();
    fixture.publish(&Release::new("0.2.0"));
    let host = fixture.start();
    host.running(SHAPES, "0.1.0");
    fs::write(fixture.bundled_data().join("important.txt"), "bundled").unwrap();
    host.update(SHAPES);
    host.running(SHAPES, "0.2.0");
    host.packages.rollback().unwrap();
    let summary = host.running(SHAPES, "0.1.0");
    assert!(!summary.bundled_override);
    assert_eq!(host.dir(SHAPES), fixture.bundled.join("shapes"));
    assert!(fixture.entry().is_none());
    assert_eq!(
        read(&fixture.bundled_data().join("important.txt")),
        "bundled"
    );
    drop(host);
    let host = fixture.start();
    host.running(SHAPES, "0.1.0");
}

#[test]
fn uninstalling_an_update_returns_to_the_bundled_copy_and_bundled_plugins_stay() {
    let fixture = Fixture::new();
    fixture.publish(&Release::new("0.2.0"));
    let host = fixture.start();
    host.running(SHAPES, "0.1.0");
    let refused = host.packages.uninstall(SHAPES, false).unwrap_err();
    assert_eq!(refused.status(), 400);
    assert_eq!(
        host.packages.uninstall(PLAIN, false).unwrap_err().status(),
        400
    );

    host.update(SHAPES);
    host.running(SHAPES, "0.2.0");
    let preview = host
        .supervisor
        .preview(PluginPreviewRequest {
            op: PluginPreviewOp::Uninstall,
            plugin_ids: vec![SHAPES.to_owned()],
            plan_id: None,
        })
        .unwrap();
    assert!(preview.blocked_by_dependents.is_empty());
    assert!(preview
        .proposed_layout_ids
        .contains(&"shapes::shapes".to_owned()));

    let list = host.packages.uninstall(SHAPES, false).unwrap();
    let summary = list
        .plugins
        .iter()
        .find(|plugin| plugin.id == SHAPES)
        .unwrap();
    assert_eq!(summary.version, "0.1.0");
    assert!(!summary.bundled_override);
    host.running(SHAPES, "0.1.0");
    assert_eq!(host.dir(SHAPES), fixture.bundled.join("shapes"));
    assert!(fixture.bundled.join("shapes/worker").is_file());
    assert!(fixture.lockfile().plugins.is_empty());
    assert_eq!(
        host.packages.uninstall(SHAPES, false).unwrap_err().status(),
        400
    );
}

#[test]
fn update_sources_must_name_github_repositories() {
    for bad in ["path:/tmp/shapes", "builtin:shapes", "github:o/mono"] {
        let raw = manifest("shapes", "0.1.0", Some(bad), &[]);
        let error = PluginManifest::parse_toml(&raw).unwrap_err().to_string();
        assert!(error.contains("update_source"), "{bad}: {error}");
    }
    let fixture = Fixture::new();
    fixture.bundle("shapes", "0.1.0", Some("path:/tmp/shapes"));
    let error = Supervisor::start(&fixture.state, Some(&fixture.bundled), &[])
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("update_source"), "{error:#}");
}

#[test]
fn a_newer_bundled_copy_wins_over_a_stale_installed_update() {
    let fixture = Fixture::new();
    fixture.publish(&Release::new("0.2.0"));
    {
        let host = fixture.start();
        host.update(SHAPES);
        host.running(SHAPES, "0.2.0");
    }
    // The host is upgraded and now bundles a newer version.
    fixture.bundle("shapes", "0.3.0", Some(SOURCE));
    fs::write(
        fixture.bundled_data().join("important.txt"),
        "bundled 0.3.0",
    )
    .unwrap();
    let host = fixture.start();
    let summary = host.running(SHAPES, "0.3.0");
    assert!(!summary.bundled_override);
    assert_eq!(host.dir(SHAPES), fixture.bundled.join("shapes"));
    assert_eq!(fixture.entry().unwrap().version.to_string(), "0.2.0");
    // The stale update is never offered as a downgrade ...
    assert!(host.resolve("", true).nodes.is_empty());
    assert!(host.resolve(SHAPES, false).nodes.is_empty());
    assert_eq!(
        host.packages
            .uninstall(SHAPES, false)
            .unwrap()
            .plugins
            .len(),
        host.supervisor.list().unwrap().plugins.len()
    );
    host.running(SHAPES, "0.3.0");
    assert!(fixture.entry().is_none());

    // ... while a release newer than the bundled copy is, starting from its data.
    fixture.publish(&Release::new("0.4.0"));
    let plan = host.resolve("", true);
    assert_eq!(plan.nodes[0].version, "0.4.0");
    assert_eq!(plan.nodes[0].previous_version.as_deref(), Some("0.3.0"));
    host.install(&plan);
    host.running(SHAPES, "0.4.0");
    assert_eq!(
        read(&fixture.bundled_data().join("important.txt")),
        "bundled 0.3.0"
    );
}

#[test]
fn an_update_runs_and_updates_only_from_the_bundled_update_source() {
    let fixture = Fixture::new();
    fixture.publish(&Release::new("0.2.0"));
    {
        let host = fixture.start();
        host.update(SHAPES);
        host.running(SHAPES, "0.2.0");
    }

    // The bundled copy now names another repository: the installed update
    // came from elsewhere, so it neither runs nor steers where updates come from.
    let other = "github.com/o/other//plugins/shapes";
    fixture.bundle("shapes", "0.1.0", Some(other));
    {
        let host = fixture.start();
        assert!(!host.running(SHAPES, "0.1.0").bundled_override);
        assert_eq!(host.dir(SHAPES), fixture.bundled.join("shapes"));
        for (spec, update_all) in [("", true), (SHAPES, false)] {
            let error = host
                .packages
                .resolve(PluginResolveRequest {
                    spec: spec.into(),
                    update_all,
                })
                .unwrap_err();
            assert!(error.message().contains(other), "{error}");
        }
    }

    // Without an update source, the update is ignored and nothing is offered.
    fixture.bundle("shapes", "0.1.0", None);
    {
        let host = fixture.start();
        assert!(!host.running(SHAPES, "0.1.0").bundled_override);
        assert!(host.resolve("", true).nodes.is_empty());
        let error = host
            .packages
            .resolve(PluginResolveRequest {
                spec: SHAPES.into(),
                update_all: false,
            })
            .unwrap_err();
        assert!(
            error.message().contains("declares no update_source"),
            "{error}"
        );
    }

    // With its source declared again, the same lockfile entry runs.
    fixture.bundle("shapes", "0.1.0", Some(SOURCE));
    let host = fixture.start();
    assert!(host.running(SHAPES, "0.2.0").bundled_override);
}

#[test]
fn previews_compare_the_bundled_copy_with_the_update_that_replaces_it() {
    let fixture = Fixture::new();
    fixture.publish(&Release::new("0.2.0"));
    let host = fixture.start();
    host.running(SHAPES, "0.1.0");
    let layout = "shapes::shapes".to_owned();
    let count = |layouts: &[String]| layouts.iter().filter(|id| **id == layout).count();

    let plan = host.resolve(SHAPES, false);
    let update = host
        .packages
        .preview(&PluginPreviewRequest {
            op: PluginPreviewOp::Update,
            plugin_ids: vec![SHAPES.to_owned()],
            plan_id: Some(plan.plan_id.clone()),
        })
        .unwrap()
        .unwrap();
    assert_eq!(count(&update.proposed_layout_ids), 1, "{update:?}");
    host.install(&plan);
    host.running(SHAPES, "0.2.0");

    // Rolling the first update back restores the bundled copy's layout.
    let rollback = host
        .packages
        .preview(&PluginPreviewRequest {
            op: PluginPreviewOp::Rollback,
            plugin_ids: Vec::new(),
            plan_id: None,
        })
        .unwrap()
        .unwrap();
    assert_eq!(count(&rollback.proposed_layout_ids), 1, "{rollback:?}");
    assert!(rollback.changed_layout_ids.contains(&layout));
}
