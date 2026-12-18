//! Build a spatial plugin with typed handlers and a framed host connection.

mod attachments;
mod context;
mod handlers;
mod server;
mod stamp;
mod transport;

use std::fs;
use std::io;
use std::path::{Component, Path};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub use anyhow::Result;
pub use attachments::{decode_f32_le, decode_u32_le, encode_f32_le, encode_u32_le, AttachmentMap};
pub use context::{
    PluginContext, PluginIdentity, ReadItemData, ResourceAcquireError, ResourceLeaseGuard,
};
pub use handlers::*;
pub use server::PluginServer;
pub use spatial_api as api;
pub use spatial_plugin_protocol as protocol;
pub use stamp::{file_identity, file_stamp, stamp_of};
pub use transport::{connect_from_env, connect_tcp, Transport};

#[derive(Debug, Clone, Default)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            return Err(rpc_failure(
                protocol::RpcError::CANCELLED,
                "request cancelled",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, thiserror::Error)]
#[error("{message} (RPC error {code})")]
pub struct RpcFailure {
    pub code: i64,
    pub message: String,
}

pub fn rpc_failure(code: i64, message: impl Into<String>) -> anyhow::Error {
    RpcFailure {
        code,
        message: message.into(),
    }
    .into()
}

/// Remove superseded children in a directory dedicated to versioned caches.
/// Symbolic links are removed as links and are never traversed.
pub fn cleanup_old_cache_versions(cache_root: &Path, current_version: &str) -> io::Result<usize> {
    let mut version_components = Path::new(current_version).components();
    if !matches!(version_components.next(), Some(Component::Normal(name)) if name == current_version)
        || version_components.next().is_some()
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "cache version must be a single directory entry name",
        ));
    }
    let entries = match fs::read_dir(cache_root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
    };
    let mut removed = 0;
    for entry in entries {
        let entry = entry?;
        if entry.file_name() == current_version {
            continue;
        }
        let file_type = entry.file_type()?;
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileTypeExt;
            if file_type.is_symlink_dir() {
                fs::remove_dir(entry.path())?;
                removed += 1;
                continue;
            }
        }
        if file_type.is_dir() {
            fs::remove_dir_all(entry.path())?;
        } else {
            fs::remove_file(entry.path())?;
        }
        removed += 1;
    }
    Ok(removed)
}
