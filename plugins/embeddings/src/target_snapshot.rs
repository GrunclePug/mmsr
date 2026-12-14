//! A host-held lock survives a worker restart. A worker can therefore
//! distinguish targets awaiting replay from files left by a dead host.
use super::*;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
};

const HEADER: &[u8; 8] = b"SPTGT\0\0\x01";
const MAX_BYTES: u64 = 256 << 20;

pub(super) fn path(data: &Path, id: &str) -> PathBuf {
    data.join("targets")
        .join(hex::encode(Sha256::digest(id.as_bytes())))
}
pub struct TargetOwner {
    path: PathBuf,
    lock: Option<File>,
}
impl TargetOwner {
    pub fn new(data: &Path, id: &str) -> Result<Self> {
        let path = path(data, id);
        fs::create_dir_all(path.parent().unwrap())?;
        let lock = File::create_new(path.with_extension("owner"))?;
        lock.try_lock()?;
        Ok(Self {
            path,
            lock: Some(lock),
        })
    }
}
impl Drop for TargetOwner {
    fn drop(&mut self) {
        drop(self.lock.take());
        let _ = fs::remove_file(&self.path);
        let _ = fs::remove_file(self.path.with_extension("owner"));
    }
}
pub(crate) fn sweep(data: &Path) -> Result<()> {
    let dir = data.join("targets");
    if !dir.try_exists()? {
        return Ok(());
    }
    for entry in fs::read_dir(&dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let stem = name.strip_suffix(".owner").unwrap_or(&name);
        let is_owner = name.ends_with(".owner");
        if stem.len() == 64 && stem.bytes().all(|c| c.is_ascii_hexdigit()) {
            let owner = dir.join(stem).with_extension("owner");
            let lock = match File::open(&owner) {
                Ok(file) => match file.try_lock() {
                    Ok(()) => Some(file),
                    Err(std::fs::TryLockError::WouldBlock) => continue,
                    Err(e) => return Err(e.into()),
                },
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(e) => return Err(e.into()),
            };
            if is_owner {
                // Close the probe handle before removing the `.owner` file on Windows.
                drop(lock);
                if let Err(e) = fs::remove_file(entry.path()) {
                    if e.kind() != std::io::ErrorKind::NotFound {
                        return Err(e.into());
                    }
                }
                continue;
            }
            if let Err(e) = fs::remove_file(entry.path()) {
                if e.kind() != std::io::ErrorKind::NotFound {
                    return Err(e.into());
                }
            }
            drop(lock);
            continue;
        } else if !name.starts_with(".writing-") {
            continue;
        }
        if let Err(e) = fs::remove_file(entry.path()) {
            if e.kind() != std::io::ErrorKind::NotFound {
                return Err(e.into());
            }
        }
    }
    Ok(())
}
impl Snapshot {
    pub(super) fn save(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let dir = path.parent().context("Missing target directory")?;
        fs::create_dir_all(dir)?;
        let bytes = postcard::to_stdvec(self)?;
        ensure!(
            bytes.len() as u64 + 40 <= MAX_BYTES,
            "Target snapshot too large"
        );
        let mut file = tempfile::Builder::new()
            .prefix(".writing-")
            .tempfile_in(dir)?;
        file.write_all(HEADER)?;
        file.write_all(&Sha256::digest(&bytes))?;
        file.write_all(&bytes)?;
        file.as_file().sync_all()?;
        file.persist(path)?;
        File::open(dir)?.sync_all()?;
        Ok(())
    }
    pub(super) fn load(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        ensure!(
            metadata.is_file() && metadata.len() <= MAX_BYTES,
            "Invalid target snapshot size"
        );
        let mut bytes = Vec::new();
        file.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() as u64 == metadata.len() && bytes.len() > 40 && bytes.starts_with(HEADER),
            "Invalid target snapshot version or size"
        );
        let payload = &bytes[40..];
        ensure!(
            Sha256::digest(payload)[..] == bytes[8..40],
            "Corrupt target snapshot"
        );
        let (snapshot, rest): (Self, _) = postcard::take_from_bytes(payload)?;
        ensure!(rest.is_empty(), "Trailing snapshot data");
        snapshot.validate()?;
        Ok(snapshot)
    }
    fn validate(&self) -> Result<()> {
        ensure!(
            (1..=64).contains(&self.frames.len())
                && self.owned.windows(2).all(|w| w[0].0 < w[1].0)
                && eligible(&self.owned, self.seed),
            "Invalid seed or frame count"
        );
        let space = &self.owned[0].1.space;
        let dim = space.dim;
        ensure!(
            !space.id.is_empty()
                && dim > 0
                && self.aligner.as_ref().is_none_or(|a| a.valid_for(dim)),
            "Invalid target space"
        );
        for (_, v, _) in self.owned.iter() {
            ensure!(
                &v.space == space
                    && v.values.len() == dim
                    && (v.values.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() - 1.).abs()
                        < 1e-5,
                "Invalid target vector"
            );
        }
        let base = &self.frames[0];
        let mut ids = BTreeSet::new();
        for n in &base.neighbors {
            let id = n.key.parse::<u64>()?;
            ensure!(
                id != self.seed
                    && ids.insert(id)
                    && self.owned.binary_search_by_key(&id, |v| v.0).is_ok(),
                "Invalid neighbor"
            );
        }
        for f in &self.frames {
            ensure!(
                !f.axes.sampler.is_empty()
                    && (f.axes.sampler == base.axes.sampler || f.axes.sampler == "PCA")
                    && f.axes.poles().iter().all(|p| p.len() <= 1024)
                    && f.neighbors.len() <= 64
                    && f.neighbors.len() == base.neighbors.len()
                    && f.neighbors
                        .iter()
                        .zip(&base.neighbors)
                        .all(|(n, b)| n.key == b.key
                            && n.position.iter().all(|v| v.is_finite() && v.abs() <= 1e30))
                    && f.rows
                        .iter()
                        .zip(f.nonlinear)
                        .all(|(r, nonlinear)| r.as_ref().is_none_or(|r| !nonlinear
                            && r.normal.len() == dim
                            && r.offset.is_finite()
                            && r.factor.is_finite()
                            && r.factor.abs() <= 1e30
                            && r.normal.iter().all(|v| v.is_finite() && v.abs() <= 1e30))),
                "Invalid resolved target frame"
            );
        }
        Ok(())
    }
}

#[test]
fn target_snapshot_atomic_replace_corruption_limits_and_orphan_reclamation() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path();
    let owner = TargetOwner::new(data, "live").unwrap();
    let live = path(data, "live");
    let mut session = super::tests::fixture(8);
    session.snapshot.save(&live).unwrap();
    let original = fs::read(&live).unwrap();
    let old = File::open(&live).unwrap();
    session
        .update(
            TargetAxes {
                sampler: "PCA".into(),
                ..Default::default()
            },
            |_| panic!(),
        )
        .unwrap();
    session.snapshot.save(&live).unwrap();
    let mut previous = vec![];
    (&old).read_to_end(&mut previous).unwrap();
    assert_eq!(previous, original);
    assert_eq!(Snapshot::load(&live).unwrap().frames.len(), 2);
    let orphan = path(data, "abandoned");
    fs::write(&orphan, &original).unwrap();
    File::create(orphan.with_extension("owner")).unwrap();
    sweep(data).unwrap();
    assert!(live.exists() && !orphan.exists() && !orphan.with_extension("owner").exists());
    for i in [7, 40] {
        let mut corrupt = original.clone();
        corrupt[i] ^= 1;
        fs::write(&live, corrupt).unwrap();
        assert!(Snapshot::load(&live).is_err());
    }
    File::create(&live).unwrap().set_len(MAX_BYTES + 1).unwrap();
    assert!(Snapshot::load(&live).is_err());
    Arc::make_mut(&mut session.snapshot.frames[0]).rows[0]
        .as_mut()
        .unwrap()
        .normal
        .clear();
    assert!(session.snapshot.save(&live).is_err());
    assert_eq!(fs::metadata(&live).unwrap().len(), MAX_BYTES + 1);
    drop(owner);
    assert_eq!(data.join("targets").read_dir().unwrap().count(), 0);
}
