//! Applies a session's `delta` events to the projection's points in time
//! proportional to the delta, not to the catalog.
//!
//! The index maps each `point_key` to its slot in [`ProjectionPage::points`].
//! An upsert looks its slot up and overwrites it (or appends); a removal
//! swaps the last point into the freed slot and fixes that one point's index
//! entry. Only the points a delta names are touched: their pinned positions
//! are looked at, and the report names exactly them, so the stages after this
//! can leave everything else as it is.
//!
//! Points sit in arrival order, which is not significant: a snapshot's order
//! is the server's, and after a removal the last point takes the freed slot.

use std::collections::HashMap;

use spatial_api::{ProjectionPage, ProjectionPoint};

use crate::catalog_load::{stabilize_streamed_point, StablePositions, StreamPointIdentity};

/// What a delta did to the points.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct DeltaReport {
    /// Keys of points that were added.
    pub inserted: Vec<String>,
    /// Keys of points that were removed.
    pub removed: Vec<String>,
    /// Keys of points that were replaced by a different point.
    pub replaced: Vec<String>,
    /// Keys of replaced points whose only difference is their capability
    /// bits, which changes what their menus offer and nothing on screen.
    pub caps_only: Vec<String>,
    /// Upserts that held nothing new.
    pub unchanged: usize,
    /// Upserts or removals the delta named without a usable key.
    pub skipped: usize,
}

impl DeltaReport {
    /// Whether anything about the points changed.
    #[cfg(test)]
    pub(crate) fn changed(&self) -> bool {
        !(self.inserted.is_empty()
            && self.removed.is_empty()
            && self.replaced.is_empty()
            && self.caps_only.is_empty())
    }

    /// Whether the scene has to be laid out again: anything but capability
    /// bits changed.
    pub(crate) fn needs_scene_update(&self) -> bool {
        !(self.inserted.is_empty() && self.removed.is_empty() && self.replaced.is_empty())
    }

    /// Every key the delta touched.
    #[cfg(test)]
    pub(crate) fn touched(&self) -> impl Iterator<Item = &str> {
        self.inserted
            .iter()
            .chain(&self.removed)
            .chain(&self.replaced)
            .chain(&self.caps_only)
            .map(String::as_str)
    }
}

/// The slot of every keyed point.
#[derive(Debug, Default, Clone)]
pub(crate) struct ProjectionIndex {
    slots: HashMap<String, usize>,
}

impl ProjectionIndex {
    pub(crate) fn build(points: &[ProjectionPoint]) -> Self {
        let mut slots = HashMap::with_capacity(points.len());
        for (slot, point) in points.iter().enumerate() {
            if let Some(key) = &point.point_key {
                slots.insert(key.clone(), slot);
            }
        }
        Self { slots }
    }

    #[cfg(test)]
    pub(crate) fn slot(&self, key: &str) -> Option<usize> {
        self.slots.get(key).copied()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    #[cfg(test)]
    pub(crate) fn reserve(&mut self, additional: usize) {
        self.slots.reserve(additional);
    }

    /// Whether the index still names every keyed point's slot. Linear; for
    /// tests and debug checks.
    #[cfg(test)]
    pub(crate) fn is_coherent_with(&self, points: &[ProjectionPoint]) -> bool {
        let keyed = points
            .iter()
            .filter(|point| point.point_key.is_some())
            .count();
        keyed == self.slots.len()
            && points.iter().enumerate().all(|(slot, point)| {
                point
                    .point_key
                    .as_ref()
                    .is_none_or(|key| self.slots.get(key) == Some(&slot))
            })
    }

    /// Applies a delta's removals, then its upserts, to `page`.
    ///
    /// An upsert replaces the point under its key in place, or adds it. A
    /// point without a key is skipped: a delta names points by key.
    pub(crate) fn apply_delta(
        &mut self,
        page: &mut ProjectionPage,
        upserts: Vec<ProjectionPoint>,
        removals: &[String],
        stable_positions: &mut StablePositions,
    ) -> DeltaReport {
        let mut report = DeltaReport::default();
        let previous_count = page.points.len();

        for key in removals {
            let Some(slot) = self.slots.remove(key) else {
                report.skipped += 1;
                continue;
            };
            stable_positions.remove(&StreamPointIdentity::Key(key.clone()));
            page.points.swap_remove(slot);
            if let Some(moved) = page.points.get(slot) {
                if let Some(moved_key) = &moved.point_key {
                    self.slots.insert(moved_key.clone(), slot);
                }
            }
            report.removed.push(key.clone());
        }

        for mut point in upserts {
            let Some(key) = point.point_key.clone() else {
                report.skipped += 1;
                continue;
            };
            match self.slots.get(&key).copied() {
                Some(slot) => {
                    stabilize_streamed_point(&mut point, stable_positions);
                    let existing = &mut page.points[slot];
                    if *existing == point {
                        report.unchanged += 1;
                    } else if same_but_caps(existing, &point) {
                        report.caps_only.push(key);
                        *existing = point;
                    } else {
                        report.replaced.push(key);
                        *existing = point;
                    }
                }
                None => {
                    stabilize_streamed_point(&mut point, stable_positions);
                    self.slots.insert(key.clone(), page.points.len());
                    page.points.push(point);
                    report.inserted.push(key);
                }
            }
        }

        page.total = page
            .total
            .max(previous_count)
            .saturating_sub(previous_count)
            .saturating_add(page.points.len());
        report
    }
}

/// Whether `left` and `right` differ in nothing but their capability bits.
fn same_but_caps(left: &ProjectionPoint, right: &ProjectionPoint) -> bool {
    left.caps != right.caps
        && ProjectionPoint {
            caps: Vec::new(),
            ..left.clone()
        } == ProjectionPoint {
            caps: Vec::new(),
            ..right.clone()
        }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_api::PointStatus;
    use std::collections::BTreeMap;
    use std::time::{Duration, Instant};

    fn point(index: usize) -> ProjectionPoint {
        ProjectionPoint {
            image_id: index,
            point_key: Some(format!("k{index}")),
            path: format!("/m/{index}.png"),
            position: [index as f32, 0.0, 0.0],
            metric_position: None,
            group: None,
            width: Some(64),
            height: Some(64),
            media_type: "image".to_owned(),
            duration_seconds: None,
            coordinate_labels: [None, None, None],
            web: None,
            score: None,
            status: PointStatus::Ready,
            semantic_target_eligible: false,
            mutable_position: true,
            media_rev: 0,
            primary_rev: 0,
            caps: Vec::new(),
            face_path: None,
            face_label: None,
            score_detail: None,
            progress: None,
            position_provisional: false,
        }
    }

    fn page(count: usize) -> ProjectionPage {
        ProjectionPage {
            offset: 0,
            limit: count,
            total: count,
            points: (0..count).map(point).collect(),
            ..ProjectionPage::default()
        }
    }

    /// The reference model: points by key, applying the same rules.
    fn model(page: &ProjectionPage) -> BTreeMap<String, ProjectionPoint> {
        page.points
            .iter()
            .map(|point| (point.point_key.clone().expect("keyed"), point.clone()))
            .collect()
    }

    #[test]
    fn upserts_replace_in_place_and_new_points_append() {
        let mut page = page(3);
        let mut index = ProjectionIndex::build(&page.points);
        let mut stable = StablePositions::default();
        let mut moved = point(1);
        moved.position = [9.0, 9.0, 9.0];
        moved.score = Some(0.5);
        let report = index.apply_delta(&mut page, vec![moved.clone(), point(7)], &[], &mut stable);
        assert_eq!(report.replaced, ["k1"]);
        assert_eq!(report.inserted, ["k7"]);
        assert_eq!(report.touched().collect::<Vec<_>>(), ["k7", "k1"]);
        assert_eq!(page.points[1], moved);
        assert_eq!(page.points.len(), 4);
        assert_eq!(page.total, 4);
        assert!(index.is_coherent_with(&page.points));
    }

    #[test]
    fn removals_swap_the_last_point_into_the_slot_and_keep_the_index_coherent() {
        let mut page = page(5);
        let mut index = ProjectionIndex::build(&page.points);
        let mut stable = StablePositions::default();
        let report = index.apply_delta(
            &mut page,
            Vec::new(),
            &["k1".to_owned(), "k4".to_owned(), "missing".to_owned()],
            &mut stable,
        );
        assert_eq!(report.removed, ["k1", "k4"]);
        assert_eq!(report.skipped, 1);
        assert_eq!(page.points.len(), 3);
        assert_eq!(index.slot("k1"), None);
        assert_eq!(index.slot("k4"), None);
        assert!(index.is_coherent_with(&page.points));
        assert_eq!(page.total, 3);
    }

    #[test]
    fn removing_the_last_point_and_re_adding_a_key_in_one_delta_work() {
        let mut page = page(2);
        let mut index = ProjectionIndex::build(&page.points);
        let mut stable = StablePositions::default();
        let mut again = point(1);
        again.score = Some(1.0);
        let report = index.apply_delta(
            &mut page,
            vec![again.clone()],
            &["k1".to_owned()],
            &mut stable,
        );
        assert_eq!(report.removed, ["k1"]);
        assert_eq!(report.inserted, ["k1"]);
        assert_eq!(page.points.len(), 2);
        assert_eq!(page.points[index.slot("k1").expect("slot")], again);
        assert!(index.is_coherent_with(&page.points));
    }

    #[test]
    fn an_identical_upsert_changes_nothing_and_a_caps_change_needs_no_scene_update() {
        let mut page = page(2);
        let mut index = ProjectionIndex::build(&page.points);
        let mut stable = StablePositions::default();
        let report = index.apply_delta(&mut page, vec![point(0)], &[], &mut stable);
        assert!(!report.changed());
        assert_eq!(report.unchanged, 1);

        let mut with_caps = point(0);
        with_caps.caps = vec![3, 4];
        let report = index.apply_delta(&mut page, vec![with_caps], &[], &mut stable);
        assert!(report.changed());
        assert!(!report.needs_scene_update());
        assert_eq!(report.caps_only, ["k0"]);
        assert_eq!(page.points[0].caps, [3, 4]);

        let mut bumped = point(0);
        bumped.caps = vec![3, 4];
        bumped.media_rev = 1;
        let report = index.apply_delta(&mut page, vec![bumped], &[], &mut stable);
        assert!(
            report.needs_scene_update(),
            "a media revision reloads the face"
        );
    }

    #[test]
    fn points_without_a_key_are_skipped() {
        let mut page = page(1);
        let mut index = ProjectionIndex::build(&page.points);
        let mut stable = StablePositions::default();
        let mut keyless = point(5);
        keyless.point_key = None;
        let report = index.apply_delta(&mut page, vec![keyless], &[], &mut stable);
        assert_eq!(report.skipped, 1);
        assert_eq!(page.points.len(), 1);
    }

    #[test]
    fn ungrouped_ready_points_keep_their_first_streamed_position() {
        let mut page = page(1);
        page.points[0].mutable_position = false;
        let mut stable = StablePositions::default();
        stable.insert(
            StreamPointIdentity::Key("k0".to_owned()),
            page.points[0].position,
        );
        let mut index = ProjectionIndex::build(&page.points);
        let mut moved = point(0);
        moved.mutable_position = false;
        moved.position = [50.0, 0.0, 0.0];
        moved.score = Some(0.2);
        index.apply_delta(&mut page, vec![moved], &[], &mut stable);
        assert_eq!(page.points[0].position, [0.0, 0.0, 0.0]);
        assert_eq!(page.points[0].score, Some(0.2));
    }

    fn pseudo_random(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *seed >> 33
    }

    #[test]
    fn many_deltas_match_a_reference_model_exactly() {
        let mut page = page(200);
        let mut index = ProjectionIndex::build(&page.points);
        let mut stable = StablePositions::default();
        let mut expected = model(&page);
        let mut seed = 7_u64;
        for round in 0..300 {
            let mut upserts = Vec::new();
            for _ in 0..(pseudo_random(&mut seed) % 8) {
                let id = (pseudo_random(&mut seed) % 260) as usize;
                let mut next = point(id);
                next.position = [round as f32, id as f32, 0.0];
                next.mutable_position = true;
                if pseudo_random(&mut seed).is_multiple_of(3) {
                    next.caps = vec![(pseudo_random(&mut seed) % 5) as u16];
                }
                upserts.push(next);
            }
            let mut removals = Vec::new();
            for _ in 0..(pseudo_random(&mut seed) % 5) {
                removals.push(format!("k{}", pseudo_random(&mut seed) % 260));
            }
            for key in &removals {
                expected.remove(key);
            }
            for upsert in &upserts {
                expected.insert(upsert.point_key.clone().expect("keyed"), upsert.clone());
            }
            index.apply_delta(&mut page, upserts, &removals, &mut stable);
            assert!(index.is_coherent_with(&page.points), "round {round}");
        }
        assert_eq!(model(&page), expected);
        assert_eq!(index.len(), expected.len());
        assert_eq!(page.total, page.points.len());
    }

    fn big_delta(count: usize) -> (Vec<ProjectionPoint>, Vec<String>) {
        let upserts: Vec<ProjectionPoint> = (0..1_000)
            .map(|offset| {
                // Half move an existing point, half are new.
                let id = if offset % 2 == 0 {
                    offset * 7 % count
                } else {
                    count + offset
                };
                let mut next = point(id);
                next.position = [0.5, offset as f32, 1.0];
                next.score = Some(offset as f32);
                next
            })
            .collect();
        let removals: Vec<String> = (0..100)
            .map(|offset| format!("k{}", 50_000 + offset * 401))
            .collect();
        (upserts, removals)
    }

    /// Applies 1,000 upserts and 100 removals to a catalog of 100,000
    /// points and checks the result against a reference model. Debug builds
    /// check complexity: the best of 5 runs of the delta is far below the
    /// best of 5 rebuilds of the index. One sample of each is too noisy on a
    /// busy machine (#55). The 8 ms budget is asserted by `delta_perf_release`.
    #[test]
    fn a_thousand_upserts_and_a_hundred_removals_on_a_big_catalog_match_the_model() {
        const COUNT: usize = 100_000;
        const RUNS: usize = 5;
        let start = page(COUNT);
        let start_index = ProjectionIndex::build(&start.points);
        let (upserts, removals) = big_delta(COUNT);

        let mut expected = model(&start);
        for key in &removals {
            expected.remove(key);
        }
        for upsert in &upserts {
            expected.insert(upsert.point_key.clone().expect("keyed"), upsert.clone());
        }

        // Each run applies the delta to fresh copies, made outside the timed
        // part; a rebuild of the result is timed between runs, so a busy
        // spell slows both alike.
        //
        // `Vec::clone` allocates exact capacity (`COUNT`), so without reserve
        // every run's net +400 inserts hits an O(n) Vec doubling of the whole
        // points buffer inside the timed delta (cheap via `mremap` on Linux,
        // full allocate-and-copy on Windows). Reserve headroom outside the
        // timer so the delta measures amortized O(delta) work, and assign over
        // `index` so the timed rebuild includes dropping the old index,
        // matching `session_stream.rs`.
        let (mut best_delta, mut best_rebuild) = (Duration::MAX, Duration::MAX);
        for run in 0..RUNS {
            let mut page = start.clone();
            page.points.reserve(upserts.len());
            let mut index = start_index.clone();
            index.reserve(upserts.len());
            let mut stable = StablePositions::default();
            let upserts = upserts.clone();
            let points_ptr_before = page.points.as_ptr();

            let started = Instant::now();
            let report = index.apply_delta(&mut page, upserts, &removals, &mut stable);
            best_delta = best_delta.min(started.elapsed());

            assert_eq!(
                page.points.as_ptr(),
                points_ptr_before,
                "pre-reserved page.points must not reallocate during apply_delta"
            );
            assert_eq!(report.removed.len(), 100);
            assert_eq!(report.inserted.len(), 500);
            assert_eq!(report.replaced.len(), 500);
            assert!(report.caps_only.is_empty());
            assert_eq!(report.unchanged, 0);
            assert_eq!(report.skipped, 0);
            if run == 0 {
                assert_eq!(model(&page), expected);
                assert!(index.is_coherent_with(&page.points));
            }

            let started = Instant::now();
            // Assign over the live index so the timed rebuild includes
            // dropping the old index, matching `session_stream.rs`, while the
            // newly built index is dropped after the timer stops.
            index = std::hint::black_box(ProjectionIndex::build(&page.points));
            best_rebuild = best_rebuild.min(started.elapsed());
            std::hint::black_box(&index);
        }
        // A rebuild of the index alone costs tens of milliseconds even in a
        // release build; applying the delta must not come near it.
        assert!(
            best_delta < best_rebuild / 4,
            "applying the delta (best {best_delta:?}) must be far cheaper than rebuilding the index (best {best_rebuild:?})"
        );
    }

    /// The release-build budget: 1,000 upserts and 100 removals on 100,000
    /// points apply in under 8 ms when the points and the index have room for
    /// them. The budget leaves out allocation: a full vector must move all its
    /// points first, which the system's allocator dominates. That cost is
    /// measured the same way and printed, without a budget. Run with
    /// `cargo test --release -p spatial_viewer --bins delta_perf -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing budget; run in a release build"]
    fn delta_perf_release() {
        const COUNT: usize = 100_000;
        const RUNS: usize = 9;
        const BUDGET: Duration = Duration::from_millis(8);
        let start = page(COUNT);
        let (upserts, removals) = big_delta(COUNT);
        let mut expected = model(&start);
        for key in &removals {
            expected.remove(key);
        }
        for upsert in &upserts {
            expected.insert(upsert.point_key.clone().expect("keyed"), upsert.clone());
        }

        let timed_delta = |room: usize| {
            // A clone has no spare capacity.
            let mut page = start.clone();
            page.points.reserve_exact(room);
            let mut index = ProjectionIndex::build(&page.points);
            index.reserve(room);
            let mut stable = StablePositions::default();
            let upserts = upserts.clone();
            let capacity = page.points.capacity();
            let started = Instant::now();
            let report = index.apply_delta(&mut page, upserts, &removals, &mut stable);
            let elapsed = started.elapsed();
            assert_eq!(report.removed.len(), 100);
            assert_eq!(report.inserted.len(), 500);
            assert_eq!(report.replaced.len(), 500);
            assert_eq!(model(&page), expected);
            assert!(index.is_coherent_with(&page.points));
            (elapsed, capacity, page.points.capacity())
        };
        let (mut updates, mut growing) = (Vec::new(), Vec::new());
        for _ in 0..RUNS {
            let (elapsed, before, after) = timed_delta(upserts.len());
            assert_eq!(before, after, "the budgeted delta must not allocate points");
            updates.push(elapsed);
            let (elapsed, before, after) = timed_delta(0);
            assert_eq!(before, COUNT, "the vector must start full");
            assert!(after > before, "the full vector must grow");
            growing.push((elapsed, after));
        }
        updates.sort();
        growing.sort();
        let system = format!("{} {}", std::env::consts::OS, std::env::consts::ARCH);
        let worst = updates[RUNS - 1];
        println!(
            "delta_perf on {system}: 1000 upserts + 100 removals on {COUNT} points, {RUNS} runs each\n\
             \u{20} updates only, budget {BUDGET:?}: best {:?}, median {:?}, worst {worst:?}\n\
             \u{20} growing a full vector to {} points, no budget: best {:?}, median {:?}, worst {:?}",
            updates[0],
            updates[RUNS / 2],
            growing[0].1,
            growing[0].0,
            growing[RUNS / 2].0,
            growing[RUNS - 1].0,
        );
        assert!(
            worst < BUDGET,
            "worst run took {worst:?}, over the {BUDGET:?} budget"
        );
    }
}
