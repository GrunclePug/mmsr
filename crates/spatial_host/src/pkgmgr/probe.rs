//! Starts a candidate plugin version next to whatever is running and proves
//! it works: `plugin.hello`, `plugin.configure` and one `plugin.health`.

use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde::de::DeserializeOwned;
use serde_json::{json, Value};
use spatial_plugin_protocol::content::methods::{
    PLUGIN_CONFIGURE, PLUGIN_HEALTH, PLUGIN_HELLO, PLUGIN_SHUTDOWN,
};
use spatial_plugin_protocol::{
    FrameKind, PluginConfigureParams, PluginHealthResult, PluginHelloParams, PluginHelloResult,
    RpcMessage, RpcNotification, RpcRequest, PROTOCOL_VERSION,
};

use crate::registry::Plugin;
use crate::transport::{self, Emit, Event, Packet};

const STEP_TIMEOUT: Duration = Duration::from_secs(10);
const SHUTDOWN_GRACE: Duration = Duration::from_millis(1500);
const LOG_TAIL: usize = 6;

/// Runs the candidate through the startup checks and shuts it down again.
/// Validates all `[[viewer_modules]]` `.wasm` artifacts before starting any
/// host worker, and returns immediately for worker-less `Wasm` plugins.
/// The error carries the tail of the plugin's own output.
pub fn probe(plugin: &Plugin) -> Result<()> {
    if !plugin.manifest.viewer_modules.is_empty() {
        crate::viewer_modules::validate_plugin(plugin)
            .with_context(|| format!("Validate viewer modules of {}", plugin.id))?;
    }
    if !plugin.manifest.has_host_worker() {
        return Ok(());
    }
    let (send, events) = mpsc::channel::<Event>();
    let send = Mutex::new(send);
    let emit: Emit = Arc::new(move |event| {
        send.lock()
            .map(|send| send.send(event).is_ok())
            .unwrap_or(false)
    });
    let mut process = transport::spawn(plugin, transport::Origin::Installed, emit)?;
    let mut logs: VecDeque<String> = VecDeque::new();
    let result = exchange(plugin, &events, &mut logs);
    if let Ok(writer) = &result {
        let _ = writer.try_send(Packet {
            message: RpcMessage::Notification(RpcNotification::new(PLUGIN_SHUTDOWN, json!({}))),
            attachments: Vec::new(),
            msg_id: 0,
        });
        let deadline = Instant::now() + SHUTDOWN_GRACE;
        while Instant::now() < deadline && matches!(process.exited(), Ok(None)) {
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    drop(process);
    result.map(drop).map_err(|error| {
        if logs.is_empty() {
            error
        } else {
            anyhow!(
                "{error}\n{}",
                logs.iter().cloned().collect::<Vec<_>>().join("\n")
            )
        }
    })
}

fn exchange(
    plugin: &Plugin,
    events: &Receiver<Event>,
    logs: &mut VecDeque<String>,
) -> Result<std::sync::mpsc::SyncSender<Packet>> {
    let writer = loop {
        match next(events, logs)? {
            Event::Connected(writer) => break writer,
            _ => continue,
        }
    };
    let hello: PluginHelloResult = call(
        &writer,
        events,
        logs,
        1,
        PLUGIN_HELLO,
        json!(PluginHelloParams {
            protocol_version: PROTOCOL_VERSION,
            host_version: env!("CARGO_PKG_VERSION").into(),
            plugin_id: plugin.id.to_string(),
            alias: plugin.alias.to_string(),
            data_dir: plugin.data_dir.to_string_lossy().into(),
            token: None,
            host_capabilities: Vec::new(),
        }),
    )?;
    if hello.protocol_version != PROTOCOL_VERSION {
        bail!(
            "The plugin speaks protocol {} but this host speaks {PROTOCOL_VERSION}",
            hello.protocol_version
        );
    }
    let _: Value = call(
        &writer,
        events,
        logs,
        2,
        PLUGIN_CONFIGURE,
        json!(PluginConfigureParams {
            settings: plugin.settings.clone(),
            config_rev: plugin.config_rev,
        }),
    )?;
    let health: PluginHealthResult = call(&writer, events, logs, 3, PLUGIN_HEALTH, json!({}))?;
    if !health.ok {
        bail!(
            "The plugin reported itself unhealthy: {}",
            health.message.as_deref().unwrap_or("no reason given")
        );
    }
    Ok(writer)
}

fn next(events: &Receiver<Event>, logs: &mut VecDeque<String>) -> Result<Event> {
    let deadline = Instant::now() + STEP_TIMEOUT;
    loop {
        let wait = deadline.saturating_duration_since(Instant::now());
        match events.recv_timeout(wait) {
            Ok(Event::Log(line)) => {
                if logs.len() >= LOG_TAIL {
                    logs.pop_front();
                }
                logs.push_back(line);
            }
            Ok(Event::Closed(reason)) => bail!("The plugin stopped: {reason}"),
            Ok(event) => return Ok(event),
            Err(_) => bail!(
                "The plugin did not answer within {} seconds",
                STEP_TIMEOUT.as_secs()
            ),
        }
    }
}

fn call<T: DeserializeOwned>(
    writer: &std::sync::mpsc::SyncSender<Packet>,
    events: &Receiver<Event>,
    logs: &mut VecDeque<String>,
    id: u64,
    method: &str,
    params: Value,
) -> Result<T> {
    writer
        .send(Packet {
            message: RpcMessage::Request(RpcRequest::new(id, method, params)),
            attachments: Vec::new(),
            msg_id: id,
        })
        .map_err(|_| anyhow!("The plugin closed its connection"))?;
    loop {
        let Event::Frame(frame) = next(events, logs)? else {
            continue;
        };
        if frame.kind != FrameKind::JsonRpc {
            continue;
        }
        let Ok(RpcMessage::Response(response)) = frame.decode_json_rpc() else {
            continue;
        };
        if response.id.as_u64() != Some(id) {
            continue;
        }
        if let Some(error) = response.error {
            bail!("{method} was rejected: {}", error.message);
        }
        return serde_json::from_value(response.result.unwrap_or(Value::Null))
            .map_err(|error| anyhow!("{method} returned an unexpected answer: {error}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::viewer_modules::test_wasm::{
        build_component, build_core_module, sha256_hex, valid_viewer_component, ComponentSpec,
        CoreModuleSpec,
    };
    use spatial_api::{ControlValues, PluginStatus};
    use spatial_plugin_protocol::{CanonicalPluginId, PluginAlias, PluginManifest};
    use std::fs;

    fn wasm_plugin(dir: &std::path::Path, wasm_bytes: &[u8], pinned_sha: &str) -> Plugin {
        fs::create_dir_all(dir.join("viewer")).unwrap();
        fs::write(dir.join("viewer/mod.wasm"), wasm_bytes).unwrap();
        let manifest = PluginManifest::parse_toml(&format!(
            "id = \"radar\"\nversion = \"1.0.0\"\nruntime = \"wasm\"\nhost_api = \"^1\"\n\
             [[viewer_modules]]\nid = \"main\"\npath = \"viewer/mod.wasm\"\n\
             sha256 = \"{pinned_sha}\"\nsurfaces = [\"ui\"]\n[permissions]\nviewer_ui = true\n"
        ))
        .unwrap();
        Plugin {
            id: CanonicalPluginId::github("o", "radar", None).unwrap(),
            alias: PluginAlias::new("radar").unwrap(),
            dir: dir.to_path_buf(),
            data_dir: dir.join("data"),
            manifest,
            enabled: true,
            settings: ControlValues::new(),
            config_rev: 1,
            worker_gen: 0,
            status: PluginStatus::Starting,
            message: None,
            missed_health: None,
        }
    }

    #[test]
    fn probe_validates_wasm_plugin_without_spawning_worker_and_rejects_bad_modules() {
        let dir = tempfile::tempdir().unwrap();
        let good = valid_viewer_component();
        let good_sha = sha256_hex(&good);
        let plugin = wasm_plugin(dir.path(), &good, &good_sha);
        probe(&plugin).unwrap();

        // Digest mismatch fails probe.
        let bad_sha = wasm_plugin(dir.path(), &good, &"0".repeat(64));
        assert!(probe(&bad_sha).is_err());

        // WASI-importing component fails probe even when sha256 matches!
        let wasi = build_component(&ComponentSpec {
            imports: &["wasi:io/streams@0.2.0"],
            core_modules: vec![build_core_module(&CoreModuleSpec {
                export_init_and_on_event: true,
                ..Default::default()
            })],
            nested_components: 0,
            export_world_funcs: true,
            export_lifecycle_instance: false,
        });
        let wasi_sha = sha256_hex(&wasi);
        let wasi_plugin = wasm_plugin(dir.path(), &wasi, &wasi_sha);
        let err = format!("{:#}", probe(&wasi_plugin).unwrap_err());
        assert!(err.contains("WASI"), "{err}");

        // Core module (non-component) fails probe even when sha256 matches!
        let core = build_core_module(&CoreModuleSpec {
            export_init_and_on_event: true,
            ..Default::default()
        });
        let core_sha = sha256_hex(&core);
        let core_plugin = wasm_plugin(dir.path(), &core, &core_sha);
        let err = format!("{:#}", probe(&core_plugin).unwrap_err());
        assert!(err.contains("Component Model"), "{err}");
    }
}
