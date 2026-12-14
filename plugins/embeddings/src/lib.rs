//! Bundled multimodal embedding, search, and layout worker.

#[cfg(unix)]
mod client;
mod enricher;
#[cfg_attr(not(unix), allow(dead_code))]
mod exemplar;
#[cfg(unix)]
mod fitting;
mod grid;
mod layout;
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
use spatial_sdk::api::ControlValues;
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

#[cfg(unix)]
impl Config {
    fn read(values: &ControlValues) -> Result<Self> {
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
struct Config;

#[cfg(not(unix))]
impl Config {
    fn read(_values: &ControlValues) -> Result<Self> {
        Ok(Self)
    }
}

struct Runtime {
    #[cfg(unix)]
    config: Config,
    store: Mutex<store::Store>,
    layout: Mutex<layout::LayoutState>,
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
    fn new(config: Config, #[cfg(unix)] gpu: Arc<client::GpuGate>) -> Self {
        #[cfg(not(unix))]
        let _ = config;
        Self {
            #[cfg(unix)]
            daemon: Arc::new(client::Daemon::new(config.clone(), gpu)),
            #[cfg(unix)]
            config,
            store: Mutex::default(),
            layout: Mutex::default(),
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
struct Embeddings(Arc<Mutex<(u64, Arc<Runtime>)>>);

impl Embeddings {
    fn runtime(&self) -> Arc<Runtime> {
        self.0.lock().unwrap().1.clone()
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
        ];
        #[cfg(unix)]
        {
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
            if params.config_rev >= current.0 {
                let runtime = Arc::new(Runtime::new(
                    Config::read(&params.settings)?,
                    #[cfg(unix)]
                    Arc::clone(&current.1.daemon.gpu),
                ));
                #[cfg(unix)]
                runtime.daemon.start_in_background()?;
                let old = std::mem::replace(&mut current.1, runtime);
                current.0 = params.config_rev;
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
    let plugin = Embeddings(Arc::new(Mutex::new((0, Arc::new(runtime)))));
    PluginServer::new(plugin.clone())
        .with_enricher(plugin.clone())
        .with_layout(plugin)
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
