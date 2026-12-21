//! Host-owned discovery. Providers own configuration and acquisition. Only
//! verified, content-addressed originals enter the review queue.
mod approval;
mod commit;
mod crawl;
mod fingerprints;
mod jobs;
mod lru;
mod metadata;
use fingerprints::CatalogHashes;
pub(crate) use fingerprints::Fingerprints;
mod pools;
mod staging;
mod targets;
pub(crate) use targets::CatalogInfo;

use crate::{
    fs_watch,
    scheduler::{Lane, Scheduler},
    session::Sessions,
    supervisor::{Failure, Supervisor},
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
        Arc, Mutex, MutexGuard, Weak,
    },
    time::{Duration, Instant},
};

/// Kept in the data directory of every plugin that last reported itself as a
/// crawler, so it is known as one before it runs again.
const CRAWLER_MARKER: &str = ".image-crawler";
pub(crate) fn mark_crawler(data: &Path, crawler: bool) -> std::io::Result<()> {
    let path = data.join(CRAWLER_MARKER);
    match (path.try_exists()?, crawler) {
        (false, true) => fs::write(path, b""),
        (true, false) => fs::remove_file(path),
        _ => Ok(()),
    }
}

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
        batch_commit: true,
    }
}

/// An error whose HTTP status matters to the caller.
#[derive(Debug)]
pub(crate) struct Refusal {
    pub status: u16,
    pub message: String,
}
impl Refusal {
    fn new(status: u16, message: &str) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
}
impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for Refusal {}

/// How far a provider call got, which decides what it may have cost.
enum CallError {
    /// The provider never received the call.
    Unsent(anyhow::Error),
    /// The provider answered with an error, which carries no usage.
    Answered(anyhow::Error),
    /// No readable answer arrived, so the provider may have done all it was
    /// allowed.
    Lost(anyhow::Error),
}
impl CallError {
    fn into_inner(self) -> anyhow::Error {
        match self {
            Self::Unsent(error) | Self::Answered(error) | Self::Lost(error) => error,
        }
    }
    /// What a failed listing that was allowed `grant` has to be charged.
    fn listing_cost(&self, grant: CrawlUsage) -> CrawlUsage {
        match self {
            Self::Unsent(_) => CrawlUsage::default(),
            // An error lists nothing and does not say how much of the page
            // was downloaded.
            Self::Answered(_) => CrawlUsage {
                candidates: 0,
                ..grant
            },
            Self::Lost(_) => grant,
        }
    }
}
fn read_reply<T: DeserializeOwned>(
    result: Result<serde_json::Value, Failure>,
) -> Result<T, CallError> {
    let reply = result.map_err(|failure| match failure {
        Failure::NotEnabled(_) => CallError::Unsent(failure.into()),
        Failure::Rejected(_) | Failure::Protocol { .. } | Failure::MethodNotFound(_) => {
            CallError::Answered(failure.into())
        }
        Failure::ResponseTooLarge(_)
        | Failure::Crashed { .. }
        | Failure::Unavailable(_)
        | Failure::TimedOut
        | Failure::Cancelled => CallError::Lost(failure.into()),
    })?;
    serde_json::from_value(reply).map_err(|error| CallError::Lost(error.into()))
}
/// Sends a provider call unless its search was cancelled. A cancel waits for
/// the call to be on its way, so none is sent once one was answered.
fn dispatch<T>(
    crawl: Option<&crawl::Crawl>,
    send: impl FnOnce() -> Result<T>,
) -> Result<T, CallError> {
    match crawl {
        Some(crawl) => crawl
            .admit(send)
            .unwrap_or_else(|| Err(anyhow::anyhow!("Cancelled"))),
        None => send(),
    }
    .map_err(CallError::Unsent)
}
const CHANGED: &str = "Crawler changed. Preview again.";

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
    /// One batch commit approves at a time. Held for the whole commit, always
    /// before the review index.
    committing: Mutex<()>,
    thumbnails: Mutex<staging::Thumbnails>,
    /// Digests already verified/upgraded against legacy on-disk thumbnail formats
    /// (prevents duplicate or failed legacy upgrades on subsequent requests).
    checked_legacy_thumbs: Mutex<BTreeSet<String>>,
    metadata: metadata::Metadata,
    pools: Mutex<()>,
    runs: Mutex<jobs::Runs>,
    targets: Mutex<BTreeMap<String, BTreeMap<String, Arc<targets::Handle>>>>,
    self_weak: Weak<Self>,
    watched_hold: Mutex<Option<String>>,
}
impl Discovery {
    pub fn new(state: &Path, supervisor: Supervisor, scheduler: Scheduler) -> Arc<Self> {
        let root = state.join("discovery");
        let index = staging::ReviewIndex::load(&root);
        if let Ok(plugins) = supervisor.plugins() {
            for plugin in plugins {
                if let Err(error) = staging::sweep_transfers(&plugin.data_dir) {
                    eprintln!("Discovery transfer cleanup failed: {error}");
                }
            }
        }
        let service = Arc::new_cyclic(|weak| Self {
            root,
            supervisor,
            scheduler,
            pending: AtomicUsize::new(index.visible().count()),
            decisions: Mutex::default(),
            review_index: Mutex::new(index),
            committing: Mutex::default(),
            thumbnails: Mutex::new(lru::Lru::new(512, 256 << 20)),
            checked_legacy_thumbs: Mutex::default(),
            metadata: Default::default(),
            pools: Mutex::new(()),
            runs: Mutex::default(),
            targets: Default::default(),
            self_weak: weak.clone(),
            watched_hold: Mutex::default(),
        });
        drop(service.view());
        service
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
    /// Installed plugins known to crawl, running or not.
    fn crawlers(&self) -> Result<BTreeSet<String>> {
        Ok(self
            .supervisor
            .plugins()?
            .into_iter()
            .filter(|plugin| plugin.data_dir.join(CRAWLER_MARKER).exists())
            .map(|plugin| plugin.id.to_string())
            .collect())
    }
    fn current(&self, entry: &str, provider: &Provider) -> Result<()> {
        ensure!(self.providers()?.get(entry) == Some(provider), CHANGED);
        Ok(())
    }
    /// Sends one provider call and abandons it at the deadline or when its
    /// search stops.
    fn request<T: DeserializeOwned>(
        &self,
        entry: &str,
        provider: &Provider,
        method: &str,
        params: &impl Serialize,
        deadline: Instant,
        crawl: Option<&crawl::Crawl>,
    ) -> Result<T, CallError> {
        self.current(entry, provider).map_err(CallError::Unsent)?;
        let mut call = dispatch(crawl, || {
            self.supervisor.call(
                entry,
                method,
                params,
                deadline.saturating_duration_since(Instant::now()),
            )
        })?;
        loop {
            // Decoded here, because a reply that cannot be read tells less
            // about its cost than an error from the provider.
            if let Some(result) = call.try_result() {
                return read_reply(result);
            }
            if crawl.is_some_and(|crawl| crawl.stopped().is_some()) {
                return Err(CallError::Lost(anyhow::anyhow!("Cancelled")));
            }
            if Instant::now() >= deadline {
                return Err(CallError::Lost(anyhow::anyhow!("Discovery timed out")));
            }
            std::thread::sleep(Duration::from_millis(15));
        }
    }
    fn rpc<T: DeserializeOwned>(
        &self,
        entry: &str,
        provider: &Provider,
        method: &str,
        params: &impl Serialize,
        deadline: Instant,
    ) -> Result<T> {
        let result = self
            .request(entry, provider, method, params, deadline, None)
            .map_err(CallError::into_inner)?;
        self.current(entry, provider)?;
        Ok(result)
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
            match self.rpc::<SourceSchema>(&id, &p, CRAWLER_SCHEMA, &serde_json::json!({}), until) {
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
        let result: CrawlerValidateResult = self.rpc(
            &request.plugin_id,
            p,
            CRAWLER_VALIDATE,
            &CrawlerValidateParams {
                config: request.config.clone(),
            },
            Instant::now() + Duration::from_secs(10),
        )?;
        self.metadata
            .remember(&request.plugin_id, p.generation, &request.config, &result);
        Ok(result)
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
fn discovery_unreadable_listings_are_charged_in_full() {
    let grant = CrawlUsage {
        pages: 1,
        candidates: 100,
        bytes: MAX_PAGE_BYTES,
    };
    let cost = |result| {
        read_reply::<CrawlerEnumerateResult>(result)
            .err()
            .unwrap()
            .listing_cost(grant)
    };
    for unreadable in [
        Ok(serde_json::json!({"candidates": 7})),
        Ok(serde_json::Value::Null),
        Err(Failure::ResponseTooLarge("big".into())),
        Err(Failure::TimedOut),
    ] {
        assert_eq!(cost(unreadable), grant);
    }
    let failed = cost(Err(Failure::Rejected("404".into())));
    assert_eq!((failed.pages, failed.candidates), (1, 0));
    assert_eq!(failed.bytes, grant.bytes);
    let unsent = cost(Err(Failure::NotEnabled("gone".into())));
    assert_eq!(unsent, CrawlUsage::default());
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
    assert!(initial.batch_commit);
    providers.get_mut("unrelated").unwrap().generation.0 += 1;
    assert_eq!(initial, offer(&providers, "layout"));
    providers.get_mut("gallery").unwrap().generation.0 += 1;
    assert_ne!(initial, offer(&providers, "layout"));
}
