//! Exact matches take priority over thumbnail similarity. Blocking filesystem
//! calls and image decoding run off the crawl thread, with at most one pass
//! in flight per catalog. The caller takes whatever is ready at its deadline.
use super::*;
use std::sync::mpsc;

#[derive(Clone, PartialEq, Eq)]
struct Stamp {
    identity: fs_watch::DirIdentity,
    size: u64,
    modified: std::time::SystemTime,
    changed: i128,
}
impl Stamp {
    fn read(file: &File) -> Result<Self> {
        let m = file.metadata()?;
        ensure!(
            m.is_file() && m.len() <= MAX_ORIGINAL_BYTES,
            "Unsupported catalog file"
        );
        #[cfg(unix)]
        let changed = {
            use std::os::unix::fs::MetadataExt;
            i128::from(m.ctime()) * 1_000_000_000 + i128::from(m.ctime_nsec())
        };
        #[cfg(windows)]
        let changed = {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::Storage::FileSystem::{
                FileBasicInfo, GetFileInformationByHandleEx, FILE_BASIC_INFO,
            };
            let mut info = FILE_BASIC_INFO::default();
            // The file owns the handle for the call, and the buffer matches FileBasicInfo.
            if unsafe {
                GetFileInformationByHandleEx(
                    file.as_raw_handle(),
                    FileBasicInfo,
                    (&mut info as *mut FILE_BASIC_INFO).cast(),
                    size_of::<FILE_BASIC_INFO>() as u32,
                )
            } == 0
            {
                return Err(std::io::Error::last_os_error().into());
            }
            i128::from(info.ChangeTime)
        };
        Ok(Self {
            identity: fs_watch::file_identity(file)?,
            size: m.len(),
            modified: m.modified()?,
            changed,
        })
    }
    fn open(path: &Path) -> Result<(File, Self)> {
        ensure!(fs::symlink_metadata(path)?.is_file(), "Not a regular file");
        let mut options = File::options();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.custom_flags(
                windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OPEN_REPARSE_POINT,
            );
        }
        let file = options.open(path)?;
        let stamp = Self::read(&file)?;
        Ok((file, stamp))
    }
    fn bytes(&self, file: &File, path: &Path) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        file.take(self.size + 1).read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() as u64 == self.size
                && Self::read(file)? == *self
                && Self::open(path)?.1 == *self,
            "Catalog image changed"
        );
        Ok(bytes)
    }
}
#[derive(Clone)]
struct Entry {
    stamp: Stamp,
    digest: String,
    hash: Option<u64>,
    decoded: bool,
}
#[derive(Default)]
struct Cache {
    epoch: u64,
    entries: BTreeMap<PathBuf, Entry>,
}
#[derive(Default, Clone)]
pub(crate) struct Fingerprints {
    cache: Arc<Mutex<Cache>>,
    pass: Arc<Mutex<()>>,
}
#[derive(Default)]
pub(super) struct CatalogHashes {
    pub digests: BTreeSet<String>,
    pub hashes: Vec<u64>,
    pub partial: bool,
}
impl Fingerprints {
    pub fn invalidate(&self, path: &Path) {
        let mut cache = self.cache.lock().unwrap();
        cache.epoch += 1;
        cache.entries.remove(path);
    }
    pub fn retain(&self, keep: impl Fn(&Path) -> bool) {
        let mut cache = self.cache.lock().unwrap();
        cache.epoch += 1;
        cache.entries.retain(|p, _| keep(p));
    }
    fn exact(&self, path: &Path) -> Result<Entry> {
        let (file, stamp) = Stamp::open(path)?;
        let epoch = {
            let cache = self.cache.lock().unwrap();
            if let Some(hit) = cache.entries.get(path).filter(|e| e.stamp == stamp) {
                return Ok(hit.clone());
            }
            cache.epoch
        };
        let bytes = stamp.bytes(&file, path)?;
        let entry = Entry {
            stamp,
            digest: digest(&bytes),
            hash: None,
            decoded: false,
        };
        let mut cache = self.cache.lock().unwrap();
        if epoch == cache.epoch {
            cache.entries.insert(path.to_owned(), entry.clone());
        }
        Ok(entry)
    }
    fn perceptual(&self, path: &Path, stop: &impl Fn() -> bool) -> Result<Option<u64>> {
        let (file, stamp) = Stamp::open(path)?;
        let bytes = stamp.bytes(&file, path)?;
        let hash = staging::verify_image(&bytes, stop, false).ok().map(|v| v.4);
        ensure!(!stop(), "Comparison ended");
        let mut cache = self.cache.lock().unwrap();
        let entry = cache
            .entries
            .get_mut(path)
            .filter(|v| v.stamp == stamp)
            .context("Catalog changed")?;
        entry.hash = hash;
        entry.decoded = true;
        Ok(hash)
    }
    pub(super) fn compare(
        &self,
        files: Vec<PathBuf>,
        budget: Duration,
        cancel: impl Fn() -> bool,
        mut progress: impl FnMut(usize, usize),
    ) -> Result<CatalogHashes> {
        let total = files.len();
        let mut result = CatalogHashes::default();
        if total == 0 {
            return Ok(result);
        }
        let deadline = Instant::now() + budget;
        progress(0, total);
        let cache = self.clone();
        let (tx, rx) = mpsc::sync_channel(64);
        let stopped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop = stopped.clone();
        std::thread::spawn(move || {
            let Ok(_pass) = cache.pass.try_lock() else {
                let cached: Vec<_> = {
                    let guard = cache.cache.lock().unwrap();
                    files
                        .iter()
                        .filter_map(|p| guard.entries.get(p).cloned())
                        .collect()
                };
                for (i, entry) in cached.into_iter().enumerate() {
                    if tx.send((i + 1, Some(entry.digest), entry.hash)).is_err() {
                        break;
                    }
                }
                return;
            };
            let stop = || stop.load(Ordering::Relaxed) || Instant::now() >= deadline;
            let mut pending = vec![];
            for (i, path) in files.into_iter().enumerate() {
                if stop() {
                    return;
                }
                let entry = cache.exact(&path).ok();
                if entry.as_ref().is_some_and(|v| !v.decoded) {
                    pending.push(path);
                }
                if tx
                    .send((
                        i + 1,
                        entry.as_ref().map(|e| e.digest.clone()),
                        entry.and_then(|v| v.hash),
                    ))
                    .is_err()
                {
                    return;
                }
            }
            for path in pending {
                if stop() {
                    return;
                }
                let hash = cache.perceptual(&path, &stop).ok().flatten();
                if tx.send((total, None, hash)).is_err() {
                    return;
                }
            }
            drop(_pass);
            let _ = tx.send((0, None, None));
        });
        let mut next = Instant::now();
        result.partial = true;
        while Instant::now() < deadline && !cancel() {
            let wait = deadline
                .saturating_duration_since(Instant::now())
                .min(Duration::from_millis(50));
            match rx.recv_timeout(wait) {
                Ok((0, _, _)) => {
                    result.partial = false;
                    break;
                }
                Ok((k, id, hash)) => {
                    result.digests.extend(id);
                    result.hashes.extend(hash);
                    if Instant::now() >= next {
                        progress(k, total);
                        next = Instant::now() + Duration::from_millis(100);
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        stopped.store(true, Ordering::Relaxed);
        ensure!(!cancel(), "Cancelled");
        Ok(result)
    }
}

#[test]
fn discovery_same_inode_size_and_mtime_rewrite_cannot_suppress_unique_candidate() {
    use std::io::Cursor;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("seed.png");
    let mut image = Cursor::new(vec![]);
    image::DynamicImage::new_rgb8(12, 12)
        .write_to(&mut image, image::ImageFormat::Png)
        .unwrap();
    let candidate = image.into_inner();
    fs::write(&path, &candidate).unwrap();
    let (file, stamp) = Stamp::open(&path).unwrap();
    let cache = Fingerprints::default();
    let compare = || {
        cache
            .compare(
                vec![path.clone()],
                Duration::from_secs(2),
                || false,
                |_, _| {},
            )
            .unwrap()
    };
    assert!(compare().digests.contains(&digest(&candidate)));
    let mut changed = candidate.clone();
    changed[25] ^= 1;
    std::thread::sleep(Duration::from_millis(20));
    fs::write(&path, &changed).unwrap();
    File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_modified(stamp.modified)
        .unwrap();
    let after = Stamp::read(&file).unwrap();
    assert_eq!(
        (stamp.identity, stamp.size, stamp.modified),
        (after.identity, after.size, after.modified)
    );
    assert!(stamp.bytes(&file, &path).is_err());
    let hashes = compare();
    assert!(hashes.digests.contains(&digest(&changed)));
    assert!(!hashes.digests.contains(&digest(&candidate)));
    let service = Discovery::new(
        dir.path(),
        Supervisor::start(dir.path(), None, &[]).unwrap(),
        Scheduler::default(),
    );
    assert!(service
        .prepare(&candidate, "https://example.org/a", "test", &hashes, || {
            false
        })
        .unwrap()
        .is_some());
    cache.invalidate(&path);
    assert!(cache.cache.lock().unwrap().entries.is_empty());
}

#[test]
fn discovery_overlapping_fingerprint_pass_returns_cached_digests() {
    use std::io::Cursor;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cached.png");
    let mut image = Cursor::new(vec![]);
    image::DynamicImage::new_rgb8(8, 8)
        .write_to(&mut image, image::ImageFormat::Png)
        .unwrap();
    let bytes = image.into_inner();
    fs::write(&path, &bytes).unwrap();
    let cache = Fingerprints::default();
    let warm = cache
        .compare(
            vec![path.clone()],
            Duration::from_secs(2),
            || false,
            |_, _| {},
        )
        .unwrap();
    assert!(!warm.partial);
    assert!(warm.digests.contains(&digest(&bytes)));
    // Hold the pass mutex to simulate another comparison pass already in flight.
    let _busy = cache.pass.lock().unwrap();
    let overlap = cache
        .compare(vec![path], Duration::from_secs(2), || false, |_, _| {})
        .unwrap();
    assert!(overlap.partial);
    assert!(overlap.digests.contains(&digest(&bytes)));
}
