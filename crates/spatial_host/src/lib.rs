//! Plugin host and viewer-facing catalog service.

pub mod catalog;
pub mod composer;
pub mod core_builtin;
mod discovery;
pub mod fs_watch;
#[cfg(windows)]
mod nt_open;
mod pipeline;
pub mod pkgmgr;
mod probe;
pub mod reactive;
mod registry;
pub mod resources;
pub mod scheduler;
pub mod server;
pub mod session;
pub mod supervisor;
mod transport;
#[cfg(unix)]
mod unix_open;
pub mod viewer_modules;
mod viewport_page;
mod wake;
mod warm_cache;

use anyhow::{anyhow, Result};

fn token() -> Result<String> {
    let mut bytes = [0; 32];
    getrandom::fill(&mut bytes).map_err(|error| anyhow!(error.to_string()))?;
    Ok(hex::encode(bytes))
}

fn tokens_match(expected: &str, actual: &str) -> bool {
    use sha2::{Digest, Sha256};
    use subtle::ConstantTimeEq;

    bool::from(Sha256::digest(expected).ct_eq(&Sha256::digest(actual)))
}

/// Creates a cryptographically random per-launch authentication token.
pub fn generate_token() -> Result<String> {
    token()
}
