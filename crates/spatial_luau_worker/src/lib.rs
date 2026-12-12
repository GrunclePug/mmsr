//! Run a Luau plugin as a sandboxed host worker.

mod network;
mod paths;
mod runtime;
mod sandbox;

use std::io::{Read, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use spatial_sdk::{connect_from_env, PluginIdentity, PluginServer};

#[derive(Debug, Clone)]
pub struct LuaWorkerConfig {
    pub plugin_dir: PathBuf,
    pub entry: PathBuf,
    pub data_dir: PathBuf,
    pub plugin_id: String,
    pub alias: String,
    pub memory_limit_bytes: usize,
    pub timeout_ms: u64,
    pub allow_network: bool,
    pub allowed_network_hosts: Vec<String>,
    pub approved_roots: Vec<PathBuf>,
}

impl Default for LuaWorkerConfig {
    fn default() -> Self {
        Self {
            plugin_dir: PathBuf::from("."),
            entry: PathBuf::from("main.lua"),
            data_dir: PathBuf::new(),
            plugin_id: String::new(),
            alias: String::new(),
            memory_limit_bytes: 64 * 1024 * 1024,
            timeout_ms: 5_000,
            allow_network: false,
            allowed_network_hosts: Vec::new(),
            approved_roots: Vec::new(),
        }
    }
}

impl LuaWorkerConfig {
    fn validate(&self) -> Result<()> {
        ensure!(self.memory_limit_bytes > 0, "memory limit must be positive");
        ensure!(self.timeout_ms > 0, "timeout must be positive");
        self.deadline()?;
        Ok(())
    }

    fn deadline(&self) -> Result<Instant> {
        Instant::now()
            .checked_add(Duration::from_millis(self.timeout_ms))
            .context("timeout too large")
    }
}

/// Parse worker options, beginning at the first flag after the executable or subcommand.
pub fn parse_args(args: &[String]) -> Result<LuaWorkerConfig> {
    let mut config = LuaWorkerConfig::default();
    let identity = PluginIdentity::from_env();
    if !identity.plugin_dir.as_os_str().is_empty() {
        config.plugin_dir = identity.plugin_dir;
    }
    config.data_dir = identity.data_dir;
    config.plugin_id = identity.plugin_id;
    config.alias = identity.alias;
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .filter(|value| !value.starts_with("--") && !value.is_empty())
                .with_context(|| format!("missing value for {flag}"))
        };
        match flag.as_str() {
            "--plugin-dir" => config.plugin_dir = value()?.into(),
            "--entry" => config.entry = value()?.into(),
            "--data-dir" => config.data_dir = value()?.into(),
            "--plugin-id" => config.plugin_id = value()?.clone(),
            "--alias" => config.alias = value()?.clone(),
            "--memory-limit-mb" => {
                config.memory_limit_bytes = value()?
                    .parse::<usize>()
                    .context("invalid memory limit")?
                    .checked_mul(1024 * 1024)
                    .context("memory limit too large")?;
            }
            "--timeout-ms" => config.timeout_ms = value()?.parse().context("invalid timeout")?,
            "--allow-network" => config.allow_network = true,
            "--allow-host" => config.allowed_network_hosts.push(value()?.clone()),
            "--approved-root" => config.approved_roots.push(value()?.into()),
            _ => bail!("unknown worker flag {flag}"),
        }
    }
    config.validate()?;
    Ok(config)
}

pub fn run_lua_worker(config: LuaWorkerConfig) -> Result<()> {
    let (reader, writer) = connect_from_env()?;
    run_lua_worker_over_streams(config, reader, writer)
}

pub fn run_lua_worker_from_args(args: &[String]) -> Result<()> {
    run_lua_worker(parse_args(args)?)
}

pub fn run_lua_worker_over_streams<R: Read + Send + 'static, W: Write + Send + 'static>(
    config: LuaWorkerConfig,
    reader: R,
    writer: W,
) -> Result<()> {
    config.validate()?;
    let identity = PluginIdentity {
        plugin_id: config.plugin_id.clone(),
        alias: config.alias.clone(),
        plugin_dir: config.plugin_dir.clone(),
        data_dir: config.data_dir.clone(),
        ..PluginIdentity::default()
    };
    let plugin = runtime::Plugin::load(config)?;
    let mut server = PluginServer::new(plugin.clone()).with_identity(identity);
    if plugin.has_role(runtime::Role::Source) {
        server = server.with_source(plugin.clone());
    }
    if plugin.has_role(runtime::Role::Enricher) {
        server = server.with_enricher(plugin.clone());
    }
    if plugin.has_role(runtime::Role::Layout) {
        server = server.with_layout(plugin.clone());
    }
    if plugin.has_role(runtime::Role::Action) {
        server = server.with_action(plugin);
    }
    server.run_over_streams(reader, writer)
}
