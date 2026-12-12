//! Starts a candidate plugin version next to whatever is running and proves
//! it works: `plugin.hello`, `plugin.configure` and one `plugin.health`.

use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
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
/// The error carries the tail of the plugin's own output.
pub fn probe(plugin: &Plugin) -> Result<()> {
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
