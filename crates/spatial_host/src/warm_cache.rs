//! Provisional catalog data and the last successful projections.

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant, SystemTime};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use spatial_api::SourceEntry;
use spatial_plugin_protocol::{
    ContentStamp, FacetValue, ItemKey, LayoutProjectResult, Representation, SourceItem,
};

use crate::catalog::Origin;
use crate::pipeline::SourceKey;

/// Cache format version: v2 stores displayed (rotation-adjusted) video
/// dimensions in probe facets so pre-fix v1 caches are cleanly re-probed.
const VERSION: u32 = 2;
const SAVE_INTERVAL: Duration = Duration::from_secs(30);
const MAX_BYTES: u64 = 64 * 1024 * 1024;
const MAX_CACHE_FILES: usize = 16;
pub(crate) const MAX_ITEMS: usize = 100_000;
pub(crate) const MAX_LAYOUTS: usize = 4;

#[derive(Deserialize, Serialize)]
pub(crate) struct Envelope {
    pub version: u32,
    pub origins: BTreeMap<usize, SourceKey>,
    pub identities: BTreeMap<ItemKey, u64>,
    pub items: Vec<CachedItem>,
    pub layouts: Vec<CachedProjection>,
}

#[derive(Deserialize, Serialize)]
pub(crate) struct CachedItem {
    pub key: ItemKey,
    pub sources: Vec<(Origin, SourceItem)>,
    pub primary: Option<(String, ContentStamp)>,
    pub probe: Option<(BTreeMap<String, FacetValue>, Vec<Representation>)>,
}

#[derive(Clone, Deserialize, Serialize)]
pub(crate) struct CachedProjection {
    pub id: String,
    pub request_key: String,
    pub result: LayoutProjectResult,
}

pub(crate) struct WarmCache {
    path: PathBuf,
    next_save: Instant,
    saved: Option<(u64, u64)>,
    in_flight: Option<Receiver<Option<(u64, u64)>>>,
}

impl WarmCache {
    pub(crate) fn new(dir: &Path, entries: &[SourceEntry]) -> Self {
        let encoded = serde_json::to_vec(entries).expect("serializable sources");
        let digest = Sha256::digest(encoded);
        Self {
            path: dir.join(format!("catalog-{}.json", hex::encode(&digest[..16]))),
            next_save: Instant::now() + SAVE_INTERVAL,
            saved: None,
            in_flight: None,
        }
    }

    pub(crate) fn load(&self) -> Option<Envelope> {
        let file = fs::File::open(&self.path).ok()?;
        if file.metadata().ok()?.len() > MAX_BYTES {
            return None;
        }
        let entry: Envelope = serde_json::from_reader(BufReader::new(file)).ok()?;
        (entry.version == VERSION).then_some(entry)
    }

    pub(crate) fn poll_saved(&mut self) {
        let Some(receiver) = self.in_flight.as_ref() else {
            return;
        };
        match receiver.try_recv() {
            Ok(Some(revision)) => {
                self.saved = Some(revision);
                self.in_flight = None;
            }
            Ok(None) | Err(TryRecvError::Disconnected) => {
                self.in_flight = None;
            }
            Err(TryRecvError::Empty) => {}
        }
    }

    pub(crate) fn due(&self, revision: (u64, u64), now: Instant, force: bool) -> bool {
        self.saved != Some(revision) && self.in_flight.is_none() && (force || now >= self.next_save)
    }

    pub(crate) fn next_due(&self, revision: (u64, u64)) -> Option<Instant> {
        (self.saved != Some(revision) && self.in_flight.is_none()).then_some(self.next_save)
    }

    pub(crate) fn mark_saved(&mut self, revision: (u64, u64)) {
        self.saved = Some(revision);
    }

    /// Serializes and writes the cache envelope on a background thread so
    /// periodic and source-change saves never stall the session tick.
    pub(crate) fn save_async(&mut self, revision: (u64, u64), mut envelope: Envelope) {
        self.poll_saved();
        if self.in_flight.is_some() {
            return;
        }
        self.next_save = Instant::now() + SAVE_INTERVAL;
        envelope.version = VERSION;
        let path = self.path.clone();
        let (sender, receiver) = mpsc::channel();
        self.in_flight = Some(receiver);
        std::thread::spawn(move || {
            let outcome = write_envelope(&path, &envelope, MAX_CACHE_FILES)
                .ok()
                .map(|()| revision);
            let _ = sender.send(outcome);
        });
    }

    /// Flushes synchronously during shutdown so warm state reaches disk before
    /// the host exits.
    pub(crate) fn save_sync(&mut self, revision: (u64, u64), mut envelope: Envelope) {
        if let Some(done) = self
            .in_flight
            .take()
            .and_then(|receiver| receiver.recv().ok())
            .flatten()
        {
            self.saved = Some(done);
        }
        if self.saved == Some(revision) {
            return;
        }
        self.next_save = Instant::now() + SAVE_INTERVAL;
        envelope.version = VERSION;
        if write_envelope(&self.path, &envelope, MAX_CACHE_FILES).is_ok() {
            self.mark_saved(revision);
        }
    }
}

fn write_envelope(path: &Path, envelope: &Envelope, max_files: usize) -> anyhow::Result<()> {
    let dir = path.parent().expect("cache directory");
    fs::create_dir_all(dir)?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    {
        let mut writer = BufWriter::new(file.as_file_mut());
        serde_json::to_writer(&mut writer, envelope)?;
        writer.flush()?;
    }
    anyhow::ensure!(
        file.as_file().metadata()?.len() <= MAX_BYTES,
        "Catalog cache is too large"
    );
    file.persist(path)?;
    prune_old_caches(dir, path, max_files);
    Ok(())
}

fn prune_old_caches(dir: &Path, keep: &Path, max_files: usize) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<(SystemTime, PathBuf)> = entries
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let path = entry.path();
            if path == keep {
                return None;
            }
            let name = path.file_name()?.to_str()?;
            if !(name.starts_with("catalog-") && name.ends_with(".json")) {
                return None;
            }
            let modified = entry
                .metadata()
                .ok()?
                .modified()
                .unwrap_or(SystemTime::UNIX_EPOCH);
            Some((modified, path))
        })
        .collect();
    let keep_others = max_files.saturating_sub(1);
    if files.len() <= keep_others {
        return;
    }
    files.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (_, stale) in files.into_iter().skip(keep_others) {
        let _ = fs::remove_file(stale);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_envelope(version: u32) -> Envelope {
        Envelope {
            version,
            origins: BTreeMap::new(),
            identities: BTreeMap::new(),
            items: Vec::new(),
            layouts: Vec::new(),
        }
    }

    #[test]
    fn corrupt_or_incompatible_catalogs_are_ignored() {
        let folder = tempfile::tempdir().unwrap();
        let cache = WarmCache::new(folder.path(), &[]);
        fs::write(&cache.path, b"invalid json").unwrap();
        assert!(cache.load().is_none());
        write_envelope(&cache.path, &empty_envelope(1), MAX_CACHE_FILES).unwrap();
        assert!(cache.load().is_none());
        write_envelope(&cache.path, &empty_envelope(VERSION + 1), MAX_CACHE_FILES).unwrap();
        assert!(cache.load().is_none());
    }

    #[test]
    fn save_prunes_oldest_catalog_files_to_cap() {
        let folder = tempfile::tempdir().unwrap();
        let base = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        for index in 0..5u64 {
            let path = folder.path().join(format!("catalog-{index:032x}.json"));
            fs::write(&path, b"{}").unwrap();
            let file = fs::OpenOptions::new().write(true).open(&path).unwrap();
            file.set_modified(base + Duration::from_secs(index * 10))
                .unwrap();
        }
        let newest = folder
            .path()
            .join("catalog-ffffffffffffffffffffffffffffffff.json");
        write_envelope(&newest, &empty_envelope(VERSION), 3).unwrap();
        let mut remaining: Vec<String> = fs::read_dir(folder.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter_map(|entry| entry.file_name().into_string().ok())
            .collect();
        remaining.sort();
        assert_eq!(
            remaining,
            vec![
                format!("catalog-{:032x}.json", 3),
                format!("catalog-{:032x}.json", 4),
                "catalog-ffffffffffffffffffffffffffffffff.json".to_owned(),
            ]
        );
    }

    #[test]
    fn save_async_marks_revision_once_background_write_finishes() {
        let folder = tempfile::tempdir().unwrap();
        let mut cache = WarmCache::new(folder.path(), &[]);
        cache.save_async((2, 5), empty_envelope(0));
        let deadline = Instant::now() + Duration::from_secs(3);
        while cache.saved != Some((2, 5)) && Instant::now() < deadline {
            cache.poll_saved();
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(cache.saved, Some((2, 5)));
        assert!(cache.load().is_some());
    }
}
