//! Host-owned discovery. Providers own configuration and acquisition. Only
//! verified, content-addressed originals enter the review queue.
mod approval;
mod fingerprints;
mod jobs;
use fingerprints::CatalogHashes;
pub(crate) use fingerprints::Fingerprints;
mod pools;
mod staging;
mod targets;
pub(crate) use targets::CatalogInfo;

use crate::{
    fs_watch,
    scheduler::{Lane, Permit, Scheduler},
    session::Sessions,
    supervisor::Supervisor,
};
use anyhow::{ensure, Context, Result};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use sha2::{Digest, Sha256};
use spatial_api::*;
use spatial_plugin_protocol::content::methods::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

pub(crate) type Publish = Box<dyn FnOnce() -> Result<()> + Send>;
pub(crate) type Providers = BTreeMap<String, Provider>;
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Provider {
    pub generation: (u64, u64),
    pub data: PathBuf,
    pub label: String,
    pub crawler: bool,
    pub semantic: bool,
}
pub(crate) fn offer(providers: &Providers, layout: &str) -> DiscoveryOffer {
    DiscoveryOffer {
        crawlers: providers
            .iter()
            .filter(|(_, p)| p.crawler)
            .map(|(id, p)| CrawlerOffer {
                generation: p.generation,
                plugin_id: id.clone(),
                label: p.label.clone(),
            })
            .collect(),
        semantic_target: providers.values().any(|p| {
            p.semantic
                && layout
                    .split_once("::")
                    .is_some_and(|(alias, _)| alias == p.label)
        }),
    }
}

pub(crate) struct ContextInfo {
    pub sources: Vec<SourceEntry>,
    pub roots: Vec<PathBuf>,
    pub session: u64,
}
pub(crate) struct Discovery {
    root: PathBuf,
    supervisor: Supervisor,
    scheduler: Scheduler,
    pending: AtomicUsize,
    // Serialize decisions per digest. Only the JSONL log and review index
    // require a common lock, never a decode or the pipeline handoff.
    decisions: Mutex<BTreeMap<String, std::sync::Weak<Mutex<()>>>>,
    review_index: Mutex<staging::ReviewIndex>,
    pools: Mutex<()>,
    runs: Mutex<jobs::Runs>,
    targets: Mutex<BTreeMap<String, BTreeMap<String, Arc<targets::Handle>>>>,
}
impl Discovery {
    pub fn new(state: &Path, supervisor: Supervisor, scheduler: Scheduler) -> Self {
        let root = state.join("discovery");
        let index = staging::ReviewIndex::load(&root);
        let count = index.pending.len();
        if let Ok(plugins) = supervisor.plugins() {
            for plugin in plugins {
                if let Err(error) = staging::sweep_transfers(&plugin.data_dir) {
                    eprintln!("Discovery transfer cleanup failed: {error}");
                }
            }
        }
        Self {
            root,
            supervisor,
            scheduler,
            pending: AtomicUsize::new(count),
            decisions: Mutex::default(),
            review_index: Mutex::new(index),
            pools: Mutex::new(()),
            runs: Mutex::default(),
            targets: Default::default(),
        }
    }
    fn candidate_lock(&self, id: &str) -> Arc<Mutex<()>> {
        let mut locks = self.decisions.lock().unwrap();
        locks.retain(|_, lock| lock.strong_count() > 0);
        if let Some(lock) = locks.get(id).and_then(std::sync::Weak::upgrade) {
            return lock;
        }
        let lock = Arc::new(Mutex::new(()));
        locks.insert(id.to_owned(), Arc::downgrade(&lock));
        lock
    }
    pub fn pending_count(&self) -> usize {
        self.pending.load(Ordering::Acquire)
    }
    fn providers(&self) -> Result<Providers> {
        Ok(self
            .supervisor
            .discovery_providers()?
            .into_iter()
            .filter(|(_, p)| p.crawler)
            .collect())
    }
    fn rpc<T: DeserializeOwned>(
        &self,
        entry: &str,
        provider: &Provider,
        method: &str,
        params: &impl Serialize,
        deadline: Instant,
        permit: Option<&Permit>,
    ) -> Result<T> {
        ensure!(
            self.providers()?.get(entry) == Some(provider),
            "Crawler changed. Preview again."
        );
        let mut call = self.supervisor.call(
            entry,
            method,
            params,
            deadline.saturating_duration_since(Instant::now()),
        )?;
        loop {
            ensure!(Instant::now() < deadline, "Discovery timed out");
            ensure!(!permit.is_some_and(Permit::cancelled), "Cancelled");
            if let Some(result) = call.try_result() {
                let result = result?;
                ensure!(
                    self.providers()?.get(entry) == Some(provider),
                    "Crawler changed. Preview again."
                );
                return Ok(result);
            }
            std::thread::sleep(Duration::from_millis(15));
        }
    }
    pub fn schemas(&self, sessions: &Sessions, id: &str) -> Result<Vec<SourceSchema>> {
        sessions.discovery_context(id)?;
        let providers = self.providers()?;
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut schemas = vec![];
        let mut remaining = providers.len() as u32;
        for (id, p) in providers {
            let now = Instant::now();
            let until = now + deadline.saturating_duration_since(now) / remaining;
            remaining -= 1;
            match self.rpc::<SourceSchema>(
                &id,
                &p,
                CRAWLER_SCHEMA,
                &serde_json::json!({}),
                until,
                None,
            ) {
                Ok(mut schema) => {
                    schema.plugin_id = id;
                    schema.alias = p.label;
                    schemas.push(schema);
                }
                Err(error) => eprintln!("Skipping discovery schema for {id}: {error}"),
            }
        }
        Ok(schemas)
    }
    pub fn validate(
        &self,
        sessions: &Sessions,
        request: ValidatePool,
    ) -> Result<CrawlerValidateResult> {
        sessions.discovery_context(&request.session_id)?;
        let providers = self.providers()?;
        let p = providers
            .get(&request.plugin_id)
            .context("Crawler unavailable")?;
        self.rpc(
            &request.plugin_id,
            p,
            CRAWLER_VALIDATE,
            &CrawlerValidateParams {
                config: request.config,
            },
            Instant::now() + Duration::from_secs(10),
            None,
        )
    }
}
fn sync_dir(path: &Path) -> Result<()> {
    #[cfg(unix)]
    fs_watch::open_approved_dir(path)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}
fn atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let dir = path.parent().context("Missing parent")?;
    fs::create_dir_all(dir)?;
    let mut f = tempfile::NamedTempFile::new_in(dir)?;
    f.write_all(bytes)?;
    f.as_file().sync_all()?;
    f.persist(path)?;
    sync_dir(dir)
}
fn save(path: &Path, value: &impl Serialize) -> Result<()> {
    atomic(path, &serde_json::to_vec(value)?)
}
fn load<T: DeserializeOwned>(path: &Path) -> Result<T> {
    Ok(serde_json::from_reader(File::open(path)?)?)
}
fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}
fn valid_digest(id: &str) -> bool {
    id.len() == 64
        && id
            .bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

#[test]
fn discovery_offer_ignores_unrelated_worker_generations() {
    let p = Provider {
        generation: (1, 1),
        label: "Gallery".into(),
        data: Default::default(),
        crawler: true,
        semantic: false,
    };
    let mut providers = Providers::from([
        ("gallery".into(), p.clone()),
        (
            "unrelated".into(),
            Provider {
                crawler: false,
                ..p
            },
        ),
    ]);
    let initial = offer(&providers, "layout");
    providers.get_mut("unrelated").unwrap().generation.0 += 1;
    assert_eq!(initial, offer(&providers, "layout"));
    providers.get_mut("gallery").unwrap().generation.0 += 1;
    assert_ne!(initial, offer(&providers, "layout"));
}
