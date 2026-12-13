//! Nonlinear layouts fitted by the daemon, and placement of items that arrived
//! after a fit.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use spatial_sdk::{CancelToken, Result};

use crate::layout::is_outgrown;
use crate::spaces::retain_recent_mixes;
use crate::store::{dot, Vector};

const NEIGHBORS: usize = 15;
const TEMPERATURE: f64 = 0.05;
/// Fewer fitted items cannot span three dimensions.
const MIN_FITTED: usize = 4;
const CACHED_LAYOUTS: usize = 8;
/// How long a fit that failed for a passing reason is left alone.
const RETRY_AFTER: Duration = Duration::from_secs(30);
const PLACED_PER_THREAD: usize = 16;

/// Places `vector` among `points` by the softmax-weighted mean position of its
/// nearest neighbors by cosine. A vector without a direction has no neighbors
/// and lands at the center, which is the origin of a fitted layout.
pub(crate) fn barycentric<'a>(
    vector: &[f32],
    points: impl IntoIterator<Item = (&'a [f32], [f64; 3])>,
) -> Option<[f64; 3]> {
    let mut nearest: Vec<(f32, [f64; 3])> = points
        .into_iter()
        .map(|(point, position)| (dot(vector, point), position))
        .collect();
    if nearest.is_empty() {
        return None;
    }
    if vector.iter().all(|&value| value == 0.0) {
        return Some([0.0; 3]);
    }
    // Equal cosines go to the item fitted first, so the choice never varies.
    if nearest.len() > NEIGHBORS {
        let mut order: Vec<usize> = (0..nearest.len()).collect();
        let closer = |&a: &usize, &b: &usize| nearest[b].0.total_cmp(&nearest[a].0).then(a.cmp(&b));
        order.select_nth_unstable_by(NEIGHBORS - 1, closer);
        order.truncate(NEIGHBORS);
        nearest = order.into_iter().map(|index| nearest[index]).collect();
    }
    let closest = nearest
        .iter()
        .map(|(cosine, _)| *cosine)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0;
    let mut sum = [0.0; 3];
    for (cosine, position) in nearest {
        let weight = (f64::from(cosine - closest) / TEMPERATURE).exp();
        total += weight;
        for (sum, coordinate) in sum.iter_mut().zip(position) {
            *sum += weight * coordinate;
        }
    }
    Some(sum.map(|coordinate| coordinate / total))
}

type Placement = (Arc<Vector>, [f64; 3]);

/// A fitted layout with the vectors it was fitted on.
pub(crate) struct Manifold {
    pub id: u64,
    vectors: Vec<Placement>,
    by_path: HashMap<String, usize>,
    /// Placements of items outside the fit, which each scan all of it.
    placed: Mutex<HashMap<String, Placement>>,
}

impl Manifold {
    pub fn new(
        id: u64,
        cohort: &[(String, Arc<Vector>)],
        paths: Vec<String>,
        coords: Vec<[f32; 3]>,
    ) -> Result<Self> {
        let mut by_cohort: HashMap<&str, &Arc<Vector>> = cohort
            .iter()
            .map(|(path, vector)| (path.as_str(), vector))
            .collect();
        let mut vectors = Vec::with_capacity(paths.len());
        let mut by_path = HashMap::with_capacity(paths.len());
        for (path, position) in paths.into_iter().zip(coords) {
            // A path that the daemon repeats counts once.
            if let Some(vector) = by_cohort.remove(path.as_str()) {
                by_path.insert(path, vectors.len());
                vectors.push((Arc::clone(vector), position.map(f64::from)));
            }
        }
        anyhow::ensure!(
            vectors.len() >= MIN_FITTED,
            "Only {} of {} items are indexed",
            vectors.len(),
            cohort.len()
        );
        Ok(Self {
            id,
            vectors,
            by_path,
            placed: Mutex::default(),
        })
    }

    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    /// Whether every item sits at the origin, as duplicates do.
    fn is_flat(&self) -> bool {
        self.vectors
            .iter()
            .all(|(_, position)| *position == [0.0; 3])
    }

    /// The fitted position of an item, unless its file changed since the fit.
    fn fitted(&self, path: &str, vector: &Arc<Vector>) -> Option<[f64; 3]> {
        let (fitted, position) = &self.vectors[*self.by_path.get(path)?];
        (Arc::ptr_eq(fitted, vector) || fitted.values == vector.values).then_some(*position)
    }

    /// Positions in `[-12, 12]` for each item, in order.
    pub fn place(
        &self,
        items: &[(&str, &Arc<Vector>)],
        check: impl Fn() -> Result<()>,
    ) -> Result<Vec<[f64; 3]>> {
        let mut positions = Vec::with_capacity(items.len());
        let mut missing = Vec::new();
        {
            let placed = self.placed.lock().unwrap();
            for (index, &(path, vector)) in items.iter().enumerate() {
                let position = self.fitted(path, vector).or_else(|| {
                    placed
                        .get(path)
                        .filter(|(known, _)| Arc::ptr_eq(known, vector))
                        .map(|(_, position)| *position)
                });
                if position.is_none() {
                    missing.push(index);
                }
                positions.push(position.unwrap_or_default());
            }
        }
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        for block in missing.chunks(threads * PLACED_PER_THREAD) {
            check()?;
            let found: Vec<(usize, [f64; 3])> = std::thread::scope(|scope| {
                let workers: Vec<_> = block
                    .chunks(PLACED_PER_THREAD)
                    .map(|indices| {
                        scope.spawn(move || {
                            let place =
                                |&index: &usize| (index, self.project(&items[index].1.values));
                            indices.iter().map(place).collect::<Vec<_>>()
                        })
                    })
                    .collect();
                workers
                    .into_iter()
                    .flat_map(|worker| worker.join().expect("placement thread"))
                    .collect()
            });
            let mut placed = self.placed.lock().unwrap();
            for (index, position) in found {
                let (path, vector) = items[index];
                positions[index] = position;
                placed.insert(path.to_owned(), (Arc::clone(vector), position));
            }
        }
        Ok(positions)
    }

    /// Places any vector of the same space.
    pub fn project(&self, vector: &[f32]) -> [f64; 3] {
        let points = self
            .vectors
            .iter()
            .map(|(fitted, position)| (fitted.values.as_slice(), *position));
        barycentric(vector, points).expect("a layout has fitted items")
    }
}

/// What a layout is fitted for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ManifoldKey {
    pub catalog: String,
    pub space: String,
    pub method: &'static str,
    /// The method parameters as JSON.
    pub params: String,
}

#[derive(Debug)]
pub(crate) struct FitFailure {
    pub message: String,
    pub is_passing: bool,
}

pub(crate) type FitOutcome = std::result::Result<Manifold, FitFailure>;

/// How many items a fit was requested for, which decides when a catalog has
/// outgrown it. The daemon leaves out items it has not indexed.
#[derive(Clone, Copy)]
pub(crate) struct Requested {
    pub count: usize,
    pub catalog_complete: bool,
}

impl Requested {
    fn is_outgrown_by(self, other: Self) -> bool {
        is_outgrown(
            self.count,
            self.catalog_complete,
            other.count,
            other.catalog_complete,
        )
    }
}

struct Job {
    id: u64,
    /// The sessions that wait for the fit.
    sessions: BTreeSet<u64>,
    is_refit: bool,
    requested: Requested,
    started: Instant,
    cancel: CancelToken,
    reply: mpsc::Receiver<FitOutcome>,
}

impl Drop for Job {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

struct Entry {
    key: ManifoldKey,
    fit: Option<(Requested, Arc<Manifold>)>,
    failure: Option<(Requested, Instant, FitFailure)>,
    job: Option<Job>,
}

/// A fit that is still running.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Fitting {
    pub id: u64,
    pub elapsed: Duration,
}

impl Fitting {
    /// The elapsed time as the panel shows it.
    pub fn seconds(self) -> f64 {
        (self.elapsed.as_secs_f64() * 10.0).ceil() / 10.0
    }
}

#[derive(Default)]
pub(crate) struct Progress {
    /// The newest finished fit, which can be of an earlier, smaller cohort.
    pub fit: Option<Arc<Manifold>>,
    pub fitting: Option<Fitting>,
    pub failure: Option<String>,
}

#[derive(Default)]
pub(crate) struct Manifolds {
    next_id: u64,
    entries: VecDeque<Entry>,
}

impl Manifolds {
    /// Takes in a finished fit and starts the next one when it is due.
    ///
    /// `run` receives the ID of the new fit, and must send its outcome from
    /// another thread. Without `can_fit`, an earlier fit still serves. A refit
    /// replaces a running fit that nobody asked for. A session waits for one
    /// fitted layout at a time, and a fit that none waits for is cancelled.
    pub fn advance(
        &mut self,
        key: &ManifoldKey,
        session: u64,
        requested: Requested,
        can_fit: bool,
        refit: bool,
        run: impl FnOnce(u64, CancelToken, mpsc::Sender<FitOutcome>),
    ) -> Progress {
        let mut entry = match self.entries.iter().position(|entry| entry.key == *key) {
            Some(index) => self.entries.remove(index).expect("cached layout"),
            None => Entry {
                key: key.clone(),
                fit: None,
                failure: None,
                job: None,
            },
        };
        for other in &mut self.entries {
            other.job.take_if(|job| {
                job.sessions.remove(&session);
                job.sessions.is_empty()
            });
        }
        if let Some(job) = &mut entry.job {
            job.sessions.insert(session);
            let outcome = match job.reply.try_recv() {
                Ok(outcome) => Some(outcome),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => Some(Err(FitFailure {
                    message: "The fit stopped unexpectedly".into(),
                    is_passing: true,
                })),
            };
            if let Some(outcome) = outcome {
                entry.failure = None;
                match outcome {
                    Ok(manifold) => {
                        entry.fit = Some((job.requested, Arc::new(manifold)));
                    }
                    Err(failure) => {
                        entry.failure = Some((job.requested, Instant::now(), failure));
                    }
                }
                entry.job = None;
            }
        }
        if can_fit && refit {
            entry.job.take_if(|job| !job.is_refit);
        }
        let is_due = refit
            || match (&entry.failure, &entry.fit) {
                (Some((failed, at, failure)), _) => {
                    // The end of a catalog can mean that more of it is indexed.
                    failed.is_outgrown_by(requested)
                        || (requested.catalog_complete && !failed.catalog_complete)
                        || (failure.is_passing && at.elapsed() >= RETRY_AFTER)
                }
                (None, Some((fitted, fit))) => {
                    // A daemon that is still indexing leaves items out of a fit,
                    // so growth counts from those that are in it. It takes more
                    // items, or the end of the catalog, to expect another result.
                    let has_more = requested.count > fitted.count
                        || (requested.catalog_complete && !fitted.catalog_complete);
                    let placed = Requested {
                        count: fit.len(),
                        ..*fitted
                    };
                    has_more && (placed.is_outgrown_by(requested) || fit.is_flat())
                }
                (None, None) => true,
            };
        if can_fit && is_due && entry.job.is_none() {
            self.next_id += 1;
            let cancel = CancelToken::default();
            let (sender, reply) = mpsc::channel();
            run(self.next_id, cancel.clone(), sender);
            entry.job = Some(Job {
                id: self.next_id,
                sessions: BTreeSet::from([session]),
                is_refit: refit,
                requested,
                started: Instant::now(),
                cancel,
                reply,
            });
        }
        let progress = Progress {
            fit: entry.fit.as_ref().map(|(_, fit)| Arc::clone(fit)),
            fitting: entry.job.as_ref().map(|job| Fitting {
                id: job.id,
                elapsed: job.started.elapsed(),
            }),
            failure: entry
                .failure
                .as_ref()
                .filter(|_| entry.job.is_none())
                .map(|(_, _, failure)| failure.message.clone()),
        };
        if entry.fit.is_some() || entry.failure.is_some() || entry.job.is_some() {
            if self.entries.len() == CACHED_LAYOUTS {
                self.entries.pop_front();
            }
            self.entries.push_back(entry);
            retain_recent_mixes(&mut self.entries, |entry| {
                (entry.key.catalog.as_str(), entry.key.space.as_str())
            });
        }
        progress
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Space;

    fn vector(values: &[f32]) -> Arc<Vector> {
        let space = Space {
            id: "visual".into(),
            dim: values.len(),
        };
        Arc::new(Vector::normalized(space, values.to_vec(), None).unwrap())
    }

    /// Two tight clusters around orthogonal directions, at opposite corners.
    fn clusters() -> (Vec<(String, Arc<Vector>)>, Manifold) {
        let cohort: Vec<_> = (0..40)
            .map(|index| {
                let jitter = 0.02 * (index / 2) as f32;
                let values = if index % 2 == 0 {
                    [1.0, 0.0, jitter]
                } else {
                    [0.0, 1.0, jitter]
                };
                (format!("/{index}.png"), vector(&values))
            })
            .collect();
        // The daemon answers in its own order.
        let (paths, coords) = (0..40)
            .rev()
            .map(|index| {
                let corner = if index % 2 == 0 { 10.0 } else { -10.0 };
                let coords = [corner, corner, 0.1 * (index / 2) as f32];
                (format!("/{index}.png"), coords)
            })
            .unzip();
        let manifold = Manifold::new(1, &cohort, paths, coords).unwrap();
        (cohort, manifold)
    }

    #[test]
    fn new_items_land_at_the_softmax_mean_of_their_neighbors() {
        let (cohort, manifold) = clusters();
        let items: Vec<_> = cohort
            .iter()
            .map(|(path, vector)| (path.as_str(), vector))
            .collect();
        let fitted = manifold.place(&items, || Ok(())).unwrap();
        for (index, position) in fitted.iter().enumerate() {
            let corner = if index % 2 == 0 { 10.0 } else { -10.0 };
            assert_eq!(position[..2], [corner, corner]);
        }

        let new = vector(&[0.99, 0.02, 0.2]);
        let placed = manifold.place(&[("/new.png", &new)], || Ok(())).unwrap()[0];
        // The definition, computed the slow way.
        let mut cosines: Vec<_> = cohort
            .iter()
            .zip(&fitted)
            .map(|((_, vector), position)| (f64::from(vector.cosine(&new).unwrap()), position))
            .collect();
        cosines.sort_by(|a, b| b.0.total_cmp(&a.0));
        let weights: Vec<_> = cosines[..15]
            .iter()
            .map(|(cosine, _)| ((cosine - cosines[0].0) / 0.05).exp())
            .collect();
        for axis in 0..3 {
            let sum: f64 = weights
                .iter()
                .zip(&cosines)
                .map(|(weight, (_, position))| weight * position[axis])
                .sum();
            let expected = sum / weights.iter().sum::<f64>();
            assert!((placed[axis] - expected).abs() < 1e-4);
        }
        assert!(placed[0] > 9.9, "{placed:?}");

        // An exact duplicate of a lone item lands on it, and the second read
        // of a placement is the same.
        let lone = [vector(&[1.0, 0.0]), vector(&[0.0, 1.0])];
        let points = || [([1.0, 2.0, 3.0]), ([-9.0, 0.0, 0.0])];
        let at = barycentric(
            &lone[0].values,
            lone.iter()
                .map(|vector| vector.values.as_slice())
                .zip(points()),
        )
        .unwrap();
        for (coordinate, expected) in at.iter().zip(points()[0]) {
            assert!((coordinate - expected).abs() < 1e-6);
        }
        let again = manifold.place(&[("/new.png", &new)], || panic!("cached"));
        assert_eq!(again.unwrap()[0], placed);
    }

    #[test]
    fn placement_handles_empty_layouts_flat_vectors_and_replaced_files() {
        assert_eq!(barycentric(&[1.0, 0.0], []), None);
        // Neighbors can differ in their last dimensions only.
        let far = [[0.6, 0.0, 0.0, 0.0, 0.8], [0.6, 0.0, 0.0, 0.8, 0.0]];
        let points = far.iter().map(|point| point.as_slice());
        let placed = barycentric(&far[1], points.zip([[9.0; 3], [-9.0; 3]])).unwrap();
        assert!(placed[0] < -8.9, "{placed:?}");

        let (cohort, manifold) = clusters();
        assert_eq!(manifold.project(&[0.0, 0.0, 0.0]), [0.0; 3]);

        // The same file with other contents is no longer where it was fitted.
        let (path, _) = &cohort[0];
        let replaced = Arc::clone(&cohort[1].1);
        let placed = manifold.place(&[(path, &replaced)], || Ok(())).unwrap()[0];
        assert!(placed[0] < -9.0, "{placed:?}");

        // Too few indexed items, and paths the viewer did not ask for.
        let reply = |count: usize| {
            let paths = (0..count).map(|index| format!("/{index}.png"));
            let paths = paths.chain(["/other.png", "/0.png"].map(str::to_owned));
            Manifold::new(1, &cohort, paths.collect(), vec![[0.0; 3]; count + 2])
        };
        let error = reply(3).err().unwrap().to_string();
        assert_eq!(error, "Only 3 of 40 items are indexed");
        assert_eq!(reply(4).unwrap().len(), 4);
    }

    type Jobs = Vec<(u64, CancelToken, mpsc::Sender<FitOutcome>)>;

    /// Fits of one catalog, whose jobs finish when the test says so.
    #[derive(Default)]
    struct Catalog {
        manifolds: Manifolds,
        jobs: Jobs,
    }

    fn key(method: &'static str) -> ManifoldKey {
        ManifoldKey {
            catalog: "folder".into(),
            space: "visual".into(),
            method,
            params: String::new(),
        }
    }

    impl Catalog {
        fn ask(
            &mut self,
            session: u64,
            method: &'static str,
            view: (usize, bool, bool),
        ) -> Progress {
            let (count, catalog_complete, refit) = view;
            let requested = Requested {
                count,
                catalog_complete,
            };
            let jobs = &mut self.jobs;
            self.manifolds.advance(
                &key(method),
                session,
                requested,
                true,
                refit,
                |id, cancel, reply| {
                    jobs.push((id, cancel, reply));
                },
            )
        }

        fn show(&mut self, count: usize, catalog_complete: bool, refit: bool) -> Progress {
            self.ask(1, "tsne_3d", (count, catalog_complete, refit))
        }

        /// Finishes the last job with a layout of `count` items.
        fn finish(&mut self, count: usize) {
            let (id, _, reply) = self.jobs.pop().unwrap();
            let same = vector(&[1.0, 0.0]);
            let cohort: Vec<_> = (0..count)
                .map(|index| (format!("/{index}.png"), Arc::clone(&same)))
                .collect();
            let paths = cohort.iter().map(|(path, _)| path.clone()).collect();
            let manifold = Manifold::new(id, &cohort, paths, vec![[1.0; 3]; count]).unwrap();
            reply.send(Ok(manifold)).ok().unwrap();
        }

        fn fail(&mut self, message: &str) {
            let (_, _, reply) = self.jobs.pop().unwrap();
            let failure = FitFailure {
                message: message.into(),
                is_passing: false,
            };
            reply.send(Err(failure)).ok().unwrap();
        }
    }

    fn shown(progress: &Progress) -> (Option<u64>, Option<u64>) {
        (
            progress.fit.as_ref().map(|fit| fit.id),
            progress.fitting.map(|fitting| fitting.id),
        )
    }

    #[test]
    fn fits_run_once_and_repeat_for_growth_refits_and_failures() {
        let mut catalog = Catalog::default();
        assert_eq!(shown(&catalog.show(64, false, false)), (None, Some(1)));
        // A running fit is not repeated, whatever arrives meanwhile.
        assert_eq!(shown(&catalog.show(500, false, false)), (None, Some(1)));
        catalog.finish(64);
        assert_eq!(shown(&catalog.show(64, false, false)), (Some(1), None));

        // Growth follows the same rules as the linear basis.
        assert_eq!(shown(&catalog.show(255, false, false)), (Some(1), None));
        assert_eq!(shown(&catalog.show(256, false, false)), (Some(1), Some(2)));
        // A refit replaces a fit that nobody asked for, and is not repeated.
        let automatic = catalog.jobs.pop().unwrap().1;
        assert_eq!(shown(&catalog.show(256, false, true)), (Some(1), Some(3)));
        assert!(automatic.is_cancelled());
        assert_eq!(shown(&catalog.show(256, false, true)), (Some(1), Some(3)));
        catalog.finish(256);
        assert_eq!(shown(&catalog.show(256, true, false)), (Some(3), None));
        assert_eq!(shown(&catalog.show(256, true, true)), (Some(3), Some(4)));

        // A lasting failure keeps the last fit and waits for a reason to retry.
        catalog.fail("missing dependency");
        for _ in 0..2 {
            let failed = catalog.show(256, true, false);
            assert_eq!(shown(&failed), (Some(3), None));
            assert_eq!(failed.failure.as_deref(), Some("missing dependency"));
        }
        // One reason is a catalog that has outgrown the failed fit.
        assert_eq!(shown(&catalog.show(383, true, false)), (Some(3), None));
        assert_eq!(shown(&catalog.show(384, true, false)), (Some(3), Some(5)));

        // Forgetting a catalog stops its running fit.
        let cancel = catalog.jobs.pop().unwrap().1;
        assert!(!cancel.is_cancelled());
        drop(catalog.manifolds);
        assert!(cancel.is_cancelled());
    }

    #[test]
    fn growth_counts_from_the_items_that_the_daemon_had_indexed() {
        // Completion fits the items that were left out while streaming.
        let mut catalog = Catalog::default();
        catalog.show(64, false, false);
        catalog.finish(40);
        assert_eq!(shown(&catalog.show(64, false, false)), (Some(1), None));
        assert_eq!(shown(&catalog.show(64, true, false)), (Some(1), Some(2)));
        // That also holds when too few were indexed for a fit.
        let mut failed = Catalog::default();
        failed.show(64, false, false);
        failed.fail("Only 2 of 64 items are indexed");
        assert_eq!(shown(&failed.show(64, false, false)), (None, None));
        assert_eq!(shown(&failed.show(64, true, false)), (None, Some(2)));

        // Those that are still left out then stay out until more items come.
        catalog.finish(40);
        assert_eq!(shown(&catalog.show(64, true, false)), (Some(2), None));
        assert_eq!(shown(&catalog.show(65, true, false)), (Some(2), Some(3)));
    }

    #[test]
    fn a_fit_runs_while_any_session_waits_for_it() {
        let mut catalog = Catalog::default();
        let view = (64, true, false);
        for session in [1, 2] {
            let waiting = catalog.ask(session, "tsne_3d", view);
            assert_eq!(shown(&waiting), (None, Some(1)));
        }
        catalog.ask(2, "umap_3d", view);
        let cancel = catalog.jobs[0].1.clone();
        assert!(!cancel.is_cancelled());
        catalog.ask(1, "umap_3d", view);
        assert!(cancel.is_cancelled());
        assert!(!catalog.jobs[1].1.is_cancelled());
    }
}
