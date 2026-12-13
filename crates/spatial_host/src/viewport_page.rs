//! Camera-driven choice of which placed items stay on a capped page.

use std::collections::BTreeSet;

/// An outsider displaces a resident only when it is nearer than this fraction
/// of the resident's distance to the camera. The gap between this entry radius
/// and the resident's own distance is the page boundary's hysteresis band.
const SWAP_DISTANCE_RATIO: f32 = 0.8;

/// Squared distance between two points.
pub(crate) fn squared_distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    a.into_iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum()
}

/// Chooses the resident item IDs for a page of `capacity` items.
///
/// `candidates` pairs each distinct placed item ID with its squared distance
/// to the camera; a NaN distance ranks last. Residents that are still
/// candidates stay, free slots take the nearest outsiders, and an outsider
/// displaces the farthest remaining resident only when it is clearly nearer,
/// so camera jitter around the page boundary leaves the page unchanged. A
/// `pinned` resident is never evicted; a pin outside the page, as a report
/// about an older page can carry, is ignored. Ties break by `(distance, id)`.
///
/// The result is a fixed point: selecting again from it with the same inputs
/// returns it unchanged.
#[cfg(test)]
pub(crate) fn select_resident(
    resident: &BTreeSet<u64>,
    candidates: &[(u64, f32)],
    capacity: usize,
    pinned: Option<u64>,
) -> BTreeSet<u64> {
    select_resident_with_protected(resident, candidates, capacity, pinned, &BTreeSet::new())
}

/// Like [`select_resident`], while additionally guaranteeing that every
/// candidate in `protected` (e.g., active `Generating`/`Queued` placeholders)
/// is kept or admitted onto the page up to `capacity` regardless of camera
/// distance.
pub(crate) fn select_resident_with_protected(
    resident: &BTreeSet<u64>,
    candidates: &[(u64, f32)],
    capacity: usize,
    pinned: Option<u64>,
    protected: &BTreeSet<u64>,
) -> BTreeSet<u64> {
    if capacity == 0 {
        return BTreeSet::new();
    }
    let distance = |value: f32| if value.is_nan() { f32::INFINITY } else { value };
    let rank = |&(id, value): &(u64, f32)| (distance(value).to_bits(), id);
    let pinned = pinned.filter(|pinned| {
        resident.contains(pinned) && candidates.iter().any(|(id, _)| id == pinned)
    });
    let mut mandatory = BTreeSet::new();
    if let Some(id) = pinned {
        mandatory.insert(id);
    }
    if !protected.is_empty() && mandatory.len() < capacity {
        let mut protected_candidates: Vec<(u64, f32)> = candidates
            .iter()
            .copied()
            .filter(|(id, _)| protected.contains(id) && !mandatory.contains(id))
            .collect();
        protected_candidates.sort_unstable_by_key(rank);
        for (id, _) in protected_candidates
            .into_iter()
            .take(capacity - mandatory.len())
        {
            mandatory.insert(id);
        }
    }
    let free = capacity.saturating_sub(mandatory.len());
    if free == 0 {
        return mandatory;
    }
    let (mut kept, mut outside): (Vec<_>, Vec<_>) = candidates
        .iter()
        .copied()
        .filter(|(id, _)| !mandatory.contains(id))
        .partition(|(id, _)| resident.contains(id));
    kept.sort_unstable_by_key(rank);
    kept.truncate(free);
    // Fills and swaps together admit at most `free` outsiders.
    if outside.len() > free {
        outside.select_nth_unstable_by_key(free, rank);
        outside.truncate(free);
    }
    outside.sort_unstable_by_key(rank);
    let mut outside = outside.into_iter().peekable();
    let residents = kept.len();
    kept.extend(outside.by_ref().take(free - residents));
    // Filled slots hold the nearest outsiders, so only residents can be displaced.
    let ratio = SWAP_DISTANCE_RATIO * SWAP_DISTANCE_RATIO;
    for slot in (0..residents).rev() {
        let Some(&(_, nearest)) = outside.peek() else {
            break;
        };
        if distance(nearest) >= distance(kept[slot].1) * ratio {
            break;
        }
        kept[slot] = outside.next().expect("peeked outsider");
    }
    kept.into_iter()
        .map(|(id, _)| id)
        .chain(mandatory)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Items on a line at x = id, ranked from a camera at `camera` on that line.
    fn line(ids: impl IntoIterator<Item = u64>, camera: f32) -> Vec<(u64, f32)> {
        ids.into_iter()
            .map(|id| {
                (
                    id,
                    squared_distance([id as f32, 0.0, 0.0], [camera, 0.0, 0.0]),
                )
            })
            .collect()
    }

    fn set(ids: impl IntoIterator<Item = u64>) -> BTreeSet<u64> {
        ids.into_iter().collect()
    }

    #[test]
    fn an_empty_page_fills_with_the_nearest_candidates() {
        assert_eq!(
            select_resident(&set([]), &line(0..10, 6.2), 3, None),
            set([5, 6, 7])
        );
    }

    #[test]
    fn equal_distances_break_ties_by_item_id() {
        let candidates = [(9, 1.0), (4, 1.0), (7, 1.0), (2, 4.0)];
        assert_eq!(select_resident(&set([]), &candidates, 2, None), set([4, 7]));
    }

    #[test]
    fn jitter_around_the_boundary_keeps_the_page() {
        // Item 3 and item 7 trade places as the nearest outsider while the
        // camera jitters around x = 5, but neither beats the hysteresis band.
        let page = select_resident(&set([]), &line(0..10, 5.1), 3, None);
        assert_eq!(page, set([4, 5, 6]));
        for camera in [4.9, 5.2, 4.8, 5.1, 4.95] {
            assert_eq!(
                select_resident(&page, &line(0..10, camera), 3, None),
                page,
                "camera at {camera}"
            );
        }
    }

    #[test]
    fn a_meaningful_move_swaps_in_nearer_items() {
        let page = set([4, 5, 6]);
        assert_eq!(
            select_resident(&page, &line(0..20, 15.0), 3, None),
            set([14, 15, 16])
        );
        // A partial move swaps only the residents an outsider clearly beats.
        assert_eq!(
            select_resident(&page, &line(0..20, 7.0), 3, None),
            set([6, 7, 8])
        );
    }

    #[test]
    fn removed_residents_free_slots_for_the_nearest_outsiders() {
        let page = set([4, 5, 6]);
        let remaining = line((0..10).filter(|id| *id != 5), 5.4);
        assert_eq!(select_resident(&page, &remaining, 3, None), set([4, 6, 7]));
    }

    #[test]
    fn a_pinned_resident_is_never_evicted() {
        let page = set([4, 5, 6]);
        assert_eq!(
            select_resident(&page, &line(0..20, 18.0), 3, Some(4)),
            set([4, 17, 18])
        );
        // A shrinking page drops the farthest unpinned residents.
        assert_eq!(
            select_resident(&page, &line(0..20, 5.0), 2, Some(6)),
            set([5, 6])
        );
        // Pins outside the page or the candidates are ignored.
        let candidates = line(0..20, 5.0);
        assert_eq!(select_resident(&page, &candidates, 3, Some(19)), page);
        assert_eq!(select_resident(&page, &candidates, 3, Some(99)), page);
    }

    #[test]
    fn a_zero_capacity_page_is_empty_even_when_pinned() {
        assert!(select_resident(&set([1]), &line(0..4, 1.0), 0, Some(1)).is_empty());
    }

    #[test]
    fn selection_is_a_fixed_point_with_capacity_and_pin_invariants() {
        // Deterministic pseudo-random scenes: positions, cameras, pages and pins.
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..500 {
            let count = (next() % 40) as usize;
            let capacity = (next() % 12) as usize;
            let points: Vec<[f32; 3]> = (0..count)
                .map(|_| [0, 1, 2].map(|_| (next() % 2000) as f32 / 100.0))
                .collect();
            let camera = [0, 1, 2].map(|_| (next() % 2000) as f32 / 100.0);
            let candidates: Vec<_> = points
                .iter()
                .enumerate()
                .map(|(id, point)| (id as u64, squared_distance(*point, camera)))
                .collect();
            let resident: BTreeSet<_> = (0..count as u64 + 5).filter(|_| next() % 3 == 0).collect();
            let pinned = (next() % 2 == 0).then(|| next() % (count as u64 + 2));
            let page = select_resident(&resident, &candidates, capacity, pinned);
            assert_eq!(page.len(), capacity.min(count));
            assert!(page.iter().all(|id| (*id as usize) < count));
            if let Some(pinned) =
                pinned.filter(|id| (*id as usize) < count && capacity > 0 && resident.contains(id))
            {
                assert!(page.contains(&pinned));
            }
            assert_eq!(select_resident(&page, &candidates, capacity, pinned), page);
        }
    }

    #[test]
    fn protected_placeholders_stay_resident_and_admit_even_when_far_from_camera() {
        let candidates = line(0..20, 1.0);
        let resident = set([0, 1, 2]);
        let protected = set([18, 19]);
        let page = select_resident_with_protected(&resident, &candidates, 3, Some(0), &protected);
        assert_eq!(page, set([0, 18, 19]));
        assert_eq!(
            select_resident_with_protected(&page, &candidates, 3, Some(0), &protected),
            page
        );
        // Once protection is removed, far items can be evicted on camera move.
        let unpinned = select_resident_with_protected(&page, &candidates, 3, None, &set([]));
        assert_eq!(unpinned, set([0, 1, 2]));
    }
}
