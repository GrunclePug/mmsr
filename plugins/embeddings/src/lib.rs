//! Bundled multimodal embedding, search, and layout worker.

mod actions;
#[cfg(unix)]
mod client;
mod enricher;
#[cfg_attr(not(unix), allow(dead_code))]
mod exemplar;
#[cfg(unix)]
mod fitting;
mod grid;
mod layout;
#[cfg(unix)]
pub use layout::target::TargetOwner;
#[cfg_attr(not(unix), allow(dead_code))]
mod manifold;
mod modality;
mod panel;
#[cfg_attr(not(unix), allow(dead_code))]
mod spaces;
mod store;

#[cfg(unix)]
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
#[cfg(unix)]
use std::time::Duration;

#[cfg(unix)]
use anyhow::ensure;
use spatial_plugin_protocol::{
    PluginConfigureParams, PluginHealthResult, ResourcePauseParams, ResourcePauseResult,
    ResourceReclaimParams, ResourceReclaimResult, ResourceResumeParams,
};
use spatial_sdk::api::{ControlValues, TextCommitMode};
use spatial_sdk::{PluginContext, PluginLifecycle, PluginServer, Result};

pub use panel::config_panel;

pub const MANIFEST: &str = include_str!("../spatial-plugin.toml");
const CACHE_VERSION: &str = "1";

#[cfg(unix)]
#[derive(Clone, PartialEq, Eq)]
struct Config {
    socket_path: Option<PathBuf>,
    daemon_command: String,
    device: String,
    gpu_contention: String,
    auto_index: String,
    roots: Vec<String>,
    batch_time: Duration,
    yield_timeout: Duration,
}

#[cfg(unix)]
fn default_socket_path(mut env: impl FnMut(&str) -> Option<std::ffi::OsString>) -> Option<PathBuf> {
    let mut path = |key| {
        env(key)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    };
    path("MEDIA_INDEX_SOCKET")
        .or_else(|| path("XDG_RUNTIME_DIR").map(|dir| dir.join("media-index.sock")))
        .or_else(|| {
            path("XDG_CACHE_HOME")
                .or_else(|| path("HOME").map(|home| home.join(".cache")))
                .map(|dir| dir.join("media-index/media-index.sock"))
        })
}

impl Config {
    fn read(values: &ControlValues) -> Result<(Self, TextCommitMode)> {
        let mode = panel::axis_apply_mode(values)?;
        #[cfg(unix)]
        let config = Self::daemon_settings(values)?;
        #[cfg(not(unix))]
        let config = Self;
        Ok((config, mode))
    }

    #[cfg(unix)]
    fn daemon_settings(values: &ControlValues) -> Result<Self> {
        let socket_path = panel::read(values, "socket_path");
        let socket_path = if socket_path.is_empty() {
            default_socket_path(|key| std::env::var_os(key))
        } else {
            Some(PathBuf::from(socket_path))
        };
        let device = panel::read(values, "device");
        ensure!(
            matches!(device.as_str(), "" | "auto" | "cpu" | "gpu"),
            "Device must be auto, cpu, or gpu"
        );
        let gpu_contention = panel::read(values, "gpu_contention");
        ensure!(
            matches!(
                gpu_contention.as_str(),
                "" | "wait" | "cpu" | "borrow_viewer"
            ),
            "GPU contention must be wait, cpu, or borrow_viewer"
        );
        let auto_index = panel::read(values, "auto_index");
        ensure!(
            matches!(auto_index.as_str(), "" | "idle" | "always" | "off"),
            "Automatic indexing must be idle, always, or off"
        );
        Ok(Self {
            socket_path,
            gpu_contention: if gpu_contention.is_empty() {
                "wait".into()
            } else {
                gpu_contention
            },
            auto_index: if auto_index.is_empty() {
                "idle".into()
            } else {
                auto_index
            },
            daemon_command: panel::read(values, "daemon_command"),
            device: if device.is_empty() {
                "auto".into()
            } else {
                device
            },
            roots: panel::roots(values),
            batch_time: Duration::from_millis(panel::number(
                values,
                "batch_time_ms",
                2000.0,
                50.0,
                10_000.0,
            ) as u64),
            yield_timeout: Duration::from_millis(panel::number(
                values,
                "yield_timeout_ms",
                5000.0,
                0.0,
                5000.0,
            ) as u64),
        })
    }
}

#[cfg(not(unix))]
#[derive(PartialEq, Eq)]
struct Config;

struct Runtime {
    axis_apply_mode: Mutex<TextCommitMode>,
    config: Config,
    store: Mutex<store::Store>,
    layout: Mutex<layout::LayoutState>,
    #[cfg(unix)]
    targets: layout::target::Targets,
    #[cfg(unix)]
    daemon: Arc<client::Daemon>,
    #[cfg(unix)]
    blends: Mutex<spaces::BlendCache>,
    #[cfg(unix)]
    bulk: Mutex<enricher::BulkState>,
    #[cfg(unix)]
    enrich_query: Mutex<store::QuerySessions>,
    layout_query: Mutex<store::QuerySessions>,
    layout_request: std::sync::atomic::AtomicU64,
}

impl Runtime {
    fn new(
        (config, mode): (Config, TextCommitMode),
        #[cfg(unix)] gpu: Arc<client::GpuGate>,
    ) -> Self {
        Self {
            axis_apply_mode: Mutex::new(mode),
            #[cfg(unix)]
            daemon: Arc::new(client::Daemon::new(config.clone(), gpu)),
            config,
            store: Mutex::default(),
            layout: Mutex::default(),
            #[cfg(unix)]
            targets: Default::default(),
            #[cfg(unix)]
            blends: Mutex::default(),
            #[cfg(unix)]
            bulk: Mutex::default(),
            #[cfg(unix)]
            enrich_query: Mutex::default(),
            layout_query: Mutex::default(),
            layout_request: 0.into(),
        }
    }
}

#[derive(Clone)]
struct Embeddings(Arc<Mutex<PluginState>>);

struct PluginState {
    config_rev: u64,
    runtime: Arc<Runtime>,
    daemon_started: bool,
}

impl Embeddings {
    fn runtime(&self) -> Arc<Runtime> {
        self.0.lock().unwrap().runtime.clone()
    }
}

impl PluginLifecycle for Embeddings {
    fn plugin_version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    fn capabilities(&self) -> Vec<String> {
        let mut caps = vec![
            "enricher".into(),
            "layout".into(),
            "layout_unproject".into(),
            "action".into(),
        ];
        // The daemon that owns the GPU memory runs only on Unix.
        if cfg!(unix) {
            caps.push("resource_pause".into());
            caps.push("resource_reclaim".into());
        }
        caps
    }

    fn cache_version(&self) -> Option<&str> {
        Some(CACHE_VERSION)
    }

    fn configure(&self, ctx: &PluginContext, params: PluginConfigureParams) -> Result<()> {
        let replaced = {
            let mut current = self.0.lock().unwrap();
            if params.config_rev >= current.config_rev {
                let (config, mode) = Config::read(&params.settings)?;
                #[cfg(unix)]
                if !current.daemon_started && !ctx.data_dir().as_os_str().is_empty() {
                    layout::target::sweep(ctx.data_dir())?;
                }
                if current.daemon_started && current.runtime.config == config {
                    *current.runtime.axis_apply_mode.lock().unwrap() = mode;
                    current.config_rev = params.config_rev;
                    return Ok(());
                }
                let runtime = Arc::new(Runtime::new(
                    (config, mode),
                    #[cfg(unix)]
                    Arc::clone(&current.runtime.daemon.gpu),
                ));
                runtime
                    .layout
                    .lock()
                    .unwrap()
                    .copy_sessions_from(&current.runtime.layout.lock().unwrap());
                #[cfg(unix)]
                runtime.daemon.start_in_background()?;
                current.daemon_started = true;
                let old = std::mem::replace(&mut current.runtime, runtime);
                current.config_rev = params.config_rev;
                Some(old)
            } else {
                None
            }
        };
        #[cfg(unix)]
        if let Some(old) = replaced {
            old.daemon.shutdown_background(ctx);
        }
        #[cfg(not(unix))]
        let _ = (ctx, replaced);
        Ok(())
    }

    fn health(&self, _ctx: &PluginContext) -> Result<PluginHealthResult> {
        #[cfg(unix)]
        let message = self.runtime().daemon.health();
        #[cfg(not(unix))]
        let message = Some(enricher::UNIX_ONLY.to_owned());
        Ok(PluginHealthResult { ok: true, message })
    }

    fn on_resource_pause(
        &self,
        ctx: &PluginContext,
        params: ResourcePauseParams,
    ) -> Result<ResourcePauseResult> {
        #[cfg(unix)]
        {
            self.runtime().daemon.handle_resource_pause(ctx, params)
        }
        #[cfg(not(unix))]
        {
            let _ = (ctx, params);
            Ok(ResourcePauseResult {
                paused: true,
                retained_vram_mib: 0,
                retained_ram_mib: 0,
                message: None,
            })
        }
    }

    fn on_resource_resume(&self, ctx: &PluginContext, params: ResourceResumeParams) {
        #[cfg(unix)]
        self.runtime().daemon.handle_resource_resume(ctx, params);
        #[cfg(not(unix))]
        let _ = (ctx, params);
    }

    fn on_resource_reclaim(
        &self,
        ctx: &PluginContext,
        params: ResourceReclaimParams,
    ) -> Result<ResourceReclaimResult> {
        #[cfg(unix)]
        {
            self.runtime().daemon.handle_resource_reclaim(ctx, params)
        }
        #[cfg(not(unix))]
        {
            let _ = (ctx, params);
            Ok(ResourceReclaimResult::default())
        }
    }
}

pub fn server() -> PluginServer {
    let runtime = Runtime::new(
        Config::read(&ControlValues::new()).expect("default config"),
        #[cfg(unix)]
        Arc::default(),
    );
    let plugin = Embeddings(Arc::new(Mutex::new(PluginState {
        config_rev: 0,
        runtime: Arc::new(runtime),
        daemon_started: false,
    })));
    let server = PluginServer::new(plugin.clone())
        .with_enricher(plugin.clone())
        .with_layout(plugin.clone())
        .with_action(plugin.clone());
    #[cfg(unix)]
    let server = server.with_semantic_target(plugin);
    server
}

#[cfg(all(test, unix))]
mod socket_tests {
    use super::*;

    #[test]
    fn daemon_socket_discovery_follows_environment_priority() {
        let vars = [
            ("MEDIA_INDEX_SOCKET", "/custom.sock"),
            ("XDG_RUNTIME_DIR", "/runtime"),
            ("XDG_CACHE_HOME", "/cache"),
            ("HOME", "/home/user"),
        ];
        let expected = [
            "/custom.sock",
            "/runtime/media-index.sock",
            "/cache/media-index/media-index.sock",
            "/home/user/.cache/media-index/media-index.sock",
        ];
        for (start, expected) in expected.into_iter().enumerate() {
            let socket = default_socket_path(|key| {
                vars[start..]
                    .iter()
                    .find(|(name, _)| *name == key)
                    .map(|(_, value)| (*value).into())
            });
            assert_eq!(socket.unwrap(), PathBuf::from(expected));
        }
    }
}

#[cfg(test)]
mod config_tests {
    use super::*;
    use spatial_sdk::api::ControlValue;

    #[test]
    fn validates_axis_commit_modes_and_separates_daemon_settings() {
        let mut values = ControlValues::new();
        let (config, default) = Config::read(&values).unwrap();
        assert_eq!(default, TextCommitMode::BlurOrIdle);
        for mode in [
            TextCommitMode::Enter,
            TextCommitMode::Blur,
            TextCommitMode::BlurOrIdle,
            TextCommitMode::Keypress,
        ] {
            values.insert(
                "axis_apply_mode".into(),
                ControlValue::Text(mode.as_wire_str().into()),
            );
            let (unchanged, parsed) = Config::read(&values).unwrap();
            assert!(unchanged == config);
            assert_eq!(parsed, mode);
        }
        values.insert(
            "axis_apply_mode".into(),
            ControlValue::Text("unexpected".into()),
        );
        assert!(Config::read(&values).is_err());
    }
}
