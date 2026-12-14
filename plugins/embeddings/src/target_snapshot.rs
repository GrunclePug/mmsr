//! A host-held lock survives a worker restart. A worker can therefore
//! distinguish targets awaiting replay from files left by a dead host.
use super::*;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
};

const V1: &[u8; 8] = b"SPTGT\0\0\x01";
const HEADER: &[u8; 8] = b"SPTGT\0\0\x02";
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
// Postcard is positional. Keep the exact v1 field order, including the old
// two-field neighbor, independently of serde defaults on the wire types.
#[derive(Deserialize, Serialize)]
struct LegacySnapshot {
    frames: Vec<LegacyFrame>,
    aligner: Option<Arc<ModalityAligner>>,
    owned: Arc<Vec<Owned>>,
    seed: u64,
}

#[derive(Deserialize, Serialize)]
struct LegacyFrame {
    axes: TargetAxes,
    rows: [Option<LinearAxis>; 3],
    nonlinear: [bool; 3],
    neighbors: Vec<(String, [f64; 3])>,
}

impl LegacySnapshot {
    fn upgrade(self) -> Result<Snapshot> {
        ensure!(
            (1..=64).contains(&self.frames.len()),
            "Invalid v1 frame count"
        );
        let mut snapshot = Snapshot {
            frames: Vec::new(),
            aligner: self.aligner,
            owned: self.owned,
            seed: self.seed,
            cohort: Default::default(),
            bases: Default::default(),
        };
        snapshot.validate_owned()?;
        let aligned: Cohort = snapshot
            .owned
            .iter()
            .map(|(id, v, k)| (*id, align(snapshot.aligner.as_deref(), v, *k)))
            .collect();
        let seed = unit(&aligned[aligned.binary_search_by_key(&self.seed, |v| v.0).unwrap()].1);
        for frame in self.frames {
            ensure!(frame.neighbors.len() <= 64, "Invalid v1 neighbors");
            let neighbors = frame
                .neighbors
                .into_iter()
                .map(|(key, position)| {
                    let id = key.parse::<u64>()?;
                    let i = aligned
                        .binary_search_by_key(&id, |v| v.0)
                        .map_err(|_| anyhow::anyhow!("Missing v1 neighbor"))?;
                    let distance = seed.dot(&unit(&aligned[i].1)).clamp(-1., 1.).acos();
                    Ok(TargetNeighbor {
                        key,
                        position,
                        distance,
                    })
                })
                .collect::<Result<_>>()?;
            snapshot.frames.push(Arc::new(ContinuousFrame {
                base_key: Some(fit::base_key(&frame.axes)),
                axes: frame.axes,
                rows: frame.rows,
                nonlinear: frame.nonlinear,
                neighbors,
            }));
        }
        snapshot.freeze(&aligned, &seed)?;
        // v1 kept resolved edits but no evidence of the catalog fit behind frame 1.
        for frame in snapshot.frames.iter().skip(1) {
            snapshot
                .bases
                .entry(fit::base_key(&frame.axes))
                .or_insert_with(|| frame.clone());
        }
        Ok(snapshot)
    }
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
            bytes.len() as u64 == metadata.len()
                && bytes.len() > 40
                && (bytes.starts_with(HEADER) || bytes.starts_with(V1)),
            "Invalid target snapshot version or size"
        );
        let payload = &bytes[40..];
        ensure!(
            Sha256::digest(payload)[..] == bytes[8..40],
            "Corrupt target snapshot"
        );
        let (snapshot, rest): (Self, _) = if bytes.starts_with(V1) {
            let (legacy, rest) = postcard::take_from_bytes::<LegacySnapshot>(payload)?;
            (legacy.upgrade()?, rest)
        } else {
            postcard::take_from_bytes(payload)?
        };
        ensure!(rest.is_empty(), "Trailing snapshot data");
        snapshot.validate()?;
        Ok(snapshot)
    }
    fn validate_owned(&self) -> Result<()> {
        ensure!(
            self.owned.windows(2).all(|w| w[0].0 < w[1].0) && eligible(&self.owned, self.seed),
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
        Ok(())
    }

    fn validate(&self) -> Result<()> {
        self.validate_owned()?;
        let dim = self.owned[0].1.space.dim;
        let cohort = &self.cohort;
        ensure!(
            cohort.ids.len() == self.owned.len().min(TARGET_COHORT_LIMIT)
                && cohort.ids.windows(2).all(|w| w[0] < w[1])
                && cohort.ids.binary_search(&self.seed).is_ok()
                && cohort
                    .ids
                    .iter()
                    .all(|id| self.owned.binary_search_by_key(id, |v| v.0).is_ok())
                && cohort
                    .catalog
                    .paths
                    .iter()
                    .all(|(id, path)| !path.is_empty() && cohort.ids.binary_search(id).is_ok())
                && cohort.digest == self.digest(),
            "Invalid frozen cohort"
        );
        ensure!(
            !self.frames.is_empty()
                && self.frames[0].base_key.is_some()
                && self.frames.last().unwrap().base_key.is_some()
                && self.frames.iter().filter(|f| f.base_key.is_some()).count() <= 64,
            "Invalid live frames"
        );
        let base = &self.frames[0];
        let mut ids = BTreeSet::new();
        for n in &base.neighbors {
            let id = n.key.parse::<u64>()?;
            ensure!(
                id != self.seed
                    && ids.insert(id)
                    && cohort.ids.binary_search(&id).is_ok()
                    && (0.0..=PI).contains(&n.distance),
                "Invalid neighbor"
            );
        }
        for (index, f) in self.frames.iter().enumerate() {
            // The initial catalog frame is replayable even when it cannot be reused.
            ensure!(
                f.base_key
                    .as_ref()
                    .is_none_or(|k| *k == fit::base_key(&f.axes)
                        && (index == 0 || self.bases.contains_key(k))),
                "Mismatched frame basis"
            );
        }
        for (key, basis) in &self.bases {
            ensure!(
                basis.base_key.as_ref() == Some(key) && key.1 <= 7,
                "Invalid cached basis"
            );
        }
        for f in self.frames.iter().chain(self.bases.values()) {
            ensure!(
                !f.axes.sampler.is_empty() && f.axes.poles().iter().all(|p| p.len() <= 1024),
                "Invalid target axes"
            );
            let Some(key) = &f.base_key else {
                ensure!(
                    f.neighbors.is_empty()
                        && f.rows.iter().all(Option::is_none)
                        && f.nonlinear == [false; 3],
                    "Invalid tombstone"
                );
                continue;
            };
            ensure!(
                key.0 == f.axes.sampler
                    && f.neighbors.len() <= 64
                    && f.neighbors.len() == base.neighbors.len()
                    && f.neighbors
                        .iter()
                        .zip(&base.neighbors)
                        .all(|(n, b)| n.key == b.key
                            && n.distance == b.distance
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

#[test]
fn legacy_snapshot_upgrades_distances_and_preserves_every_resolved_frame() {
    let mut s = super::tests::fixture(8);
    s.update(
        TargetAxes {
            sampler: "PCA".into(),
            ..Default::default()
        },
        |_| panic!(),
    )
    .unwrap();
    let legacy = LegacySnapshot {
        frames: s
            .snapshot
            .frames
            .iter()
            .map(|f| LegacyFrame {
                axes: f.axes.clone(),
                rows: f.rows.clone(),
                nonlinear: f.nonlinear,
                neighbors: f
                    .neighbors
                    .iter()
                    .map(|n| (n.key.clone(), n.position))
                    .collect(),
            })
            .collect(),
        aligner: None,
        owned: s.snapshot.owned.clone(),
        seed: s.snapshot.seed,
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v1");
    let payload = postcard::to_stdvec(&legacy).unwrap();
    let bytes = [V1.as_slice(), &Sha256::digest(&payload), &payload].concat();
    fs::write(&path, &bytes).unwrap();
    let upgraded = Snapshot::load(&path).unwrap();
    assert_eq!(fs::read(&path).unwrap(), bytes);
    assert_eq!(upgraded.bases.len(), 1);
    upgraded.save(&path).unwrap();
    assert!(fs::read(&path).unwrap().starts_with(HEADER));
    let mut restored = Snapshot::load(&path).unwrap();
    for (a, b) in restored.frames.iter().zip(&s.snapshot.frames) {
        assert_eq!(a.neighbors, b.neighbors);
        assert_eq!(a.rows, b.rows);
    }
    restored.bases.remove(&("PCA".into(), 7));
    assert!(restored.save(&path).is_err());
    let mut bad = Snapshot::load(&path).unwrap();
    Arc::get_mut(&mut bad.cohort).unwrap().digest[0] ^= 1;
    assert!(bad.save(&path).is_err());
}
