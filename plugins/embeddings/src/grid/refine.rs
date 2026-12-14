//! Local swaps on the fixed graph of occupied grid slots.
use std::collections::HashMap;

use anyhow::Result;

use super::GridProjection;
use crate::store::Vector;

type Cell = [usize; 3];
const CACHE_LIMIT: usize = 262_144;
const DRIFT: f64 = 0.02;

#[derive(Debug, PartialEq)]
pub(crate) struct Stats {
    pub before: f64,
    pub after: f64,
    pub capped: bool,
    #[cfg(test)]
    pub proposals: usize,
    #[cfg(test)]
    pub evaluations: usize,
}

#[derive(Clone, Copy)]
struct Budget {
    proposals: usize,
    evaluations: usize,
}

impl Budget {
    fn new(n: usize) -> Self {
        Self {
            proposals: (8 * n).min(200_000),
            evaluations: (64 * n).min(1_000_000),
        }
    }

    fn axial(self) -> Self {
        Self {
            proposals: self.proposals * 3 / 4,
            evaluations: self.evaluations * 3 / 4,
        }
    }
}

struct Cosines<'a> {
    vectors: &'a [&'a Vector],
    inverse_norms: Vec<f64>,
    cache: HashMap<(usize, usize), f64>,
    evaluations: usize,
}

impl<'a> Cosines<'a> {
    fn new(vectors: &'a [&Vector], check: &impl Fn() -> Result<()>) -> Result<Option<Self>> {
        let mut inverse_norms = Vec::with_capacity(vectors.len());
        for (i, v) in vectors.iter().enumerate() {
            if i.is_multiple_of(256) {
                check()?;
            }
            if v.space != vectors[0].space || v.values.len() != v.space.dim {
                return Ok(None);
            }
            let norm = v
                .values
                .iter()
                .map(|&x| f64::from(x).powi(2))
                .sum::<f64>()
                .sqrt();
            if !norm.is_finite() || norm == 0.0 {
                return Ok(None);
            }
            inverse_norms.push(norm.recip());
        }
        Ok(Some(Self {
            vectors,
            inverse_norms,
            cache: HashMap::new(),
            evaluations: 0,
        }))
    }

    fn distance(
        &mut self,
        a: usize,
        b: usize,
        limit: usize,
        check: &impl Fn() -> Result<()>,
    ) -> Result<Option<f64>> {
        let key = (a.min(b), a.max(b));
        if let Some(&d) = self.cache.get(&key) {
            return Ok(Some(d));
        }
        if self.evaluations == limit {
            return Ok(None);
        }
        if self.evaluations.is_multiple_of(256) {
            check()?;
        }
        self.evaluations += 1;
        let dot = self.vectors[a]
            .values
            .iter()
            .zip(&self.vectors[b].values)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum::<f64>();
        let d = 1.0 - (dot * (self.inverse_norms[a] * self.inverse_norms[b])).clamp(-1.0, 1.0);
        if self.cache.len() == CACHE_LIMIT {
            self.cache.clear();
        }
        self.cache.insert(key, d);
        Ok(Some(d))
    }
}

struct Edge {
    a: usize,
    b: usize,
    weight: f64,
    distance: f64,
}

struct Graph<'a> {
    // Each slot's index is also its original occupant's immutable anchor index.
    anchors: &'a [Cell],
    occupants: Vec<usize>,
    edges: Vec<Edge>,
    incident: Vec<Vec<usize>>,
    weight: f64,
    caps: Cell,
}

impl<'a> Graph<'a> {
    fn new(
        anchors: &'a [Cell],
        caps: Cell,
        cosines: &mut Cosines,
        check: &impl Fn() -> Result<()>,
    ) -> Result<Self> {
        let mut graph = Self {
            anchors,
            occupants: (0..anchors.len()).collect(),
            edges: Vec::new(),
            incident: vec![Vec::new(); anchors.len()],
            weight: 0.0,
            caps,
        };
        // Projection breaks coordinate ties by item ID. Unique occupied cells
        // then give a total traversal order independent of input permutation.
        let mut order = graph.occupants.clone();
        order.sort_unstable_by_key(|&i| anchors[i]);
        let slots: HashMap<_, _> = anchors
            .iter()
            .copied()
            .enumerate()
            .map(|(i, c)| (c, i))
            .collect();
        for a in order {
            let [x, y, z] = anchors[a];
            for i in x..=x + 1 {
                for j in y.saturating_sub(1)..=y + 1 {
                    for k in z.saturating_sub(1)..=z + 1 {
                        let cell = [i, j, k];
                        if cell <= anchors[a] {
                            continue;
                        }
                        let Some(&b) = slots.get(&cell) else { continue };
                        let weight = squared_distance(anchors[a], cell).sqrt().recip();
                        let distance = cosines
                            .distance(a, b, usize::MAX, check)?
                            .expect("unlimited baseline");
                        let id = graph.edges.len();
                        graph.incident[a].push(id);
                        graph.incident[b].push(id);
                        graph.edges.push(Edge {
                            a,
                            b,
                            weight,
                            distance,
                        });
                        graph.weight += weight;
                    }
                }
            }
        }
        // Only evaluations beyond the mandatory initial edge measurements count.
        cosines.evaluations = 0;
        Ok(graph)
    }

    fn mean(&self) -> f64 {
        self.edges
            .iter()
            .map(|e| e.weight * e.distance)
            .sum::<f64>()
            / self.weight
    }

    fn legal(&self, a: usize, b: usize) -> bool {
        [(a, b), (b, a)].into_iter().all(|(from, to)| {
            let anchor = self.anchors[self.occupants[from]];
            (0..3).all(|axis| anchor[axis].abs_diff(self.anchors[to][axis]) <= self.caps[axis])
        })
    }

    fn delta(
        &self,
        a: usize,
        b: usize,
        cosines: &mut Cosines,
        limit: usize,
        updates: &mut Vec<(usize, f64)>,
        check: &impl Fn() -> Result<()>,
    ) -> Result<Option<f64>> {
        updates.clear();
        let swapped = |i| {
            self.occupants[if i == a {
                b
            } else if i == b {
                a
            } else {
                i
            }]
        };
        let mut change = 0.;
        // A shared edge occurs in both lists and has identical cost after the
        // swap. Visit it only in the first list.
        let unique_b = self.incident[b].iter().filter(|&&id| {
            let edge = &self.edges[id];
            edge.a != a && edge.b != a
        });
        for &id in self.incident[a].iter().chain(unique_b) {
            let edge = &self.edges[id];
            let Some(d) = cosines.distance(swapped(edge.a), swapped(edge.b), limit, check)? else {
                return Ok(None);
            };
            updates.push((id, d));
            change += edge.weight * (d - edge.distance);
        }
        let penalty = [a, b]
            .into_iter()
            .map(|i| {
                squared_distance(self.anchors[i], self.anchors[swapped(i)])
                    - squared_distance(self.anchors[i], self.anchors[self.occupants[i]])
            })
            .sum::<f64>();
        Ok(Some(
            change / self.weight + (DRIFT / self.anchors.len() as f64) * penalty,
        ))
    }

    fn commit(&mut self, a: usize, b: usize, updates: &[(usize, f64)]) {
        self.occupants.swap(a, b);
        for &(id, d) in updates {
            self.edges[id].distance = d;
        }
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Golden-ratio coprime stride visits every edge once per sweep with uniform
/// spatial spread so hitting a budget cap refines all slabs evenly.
fn traversal_stride(len: usize) -> usize {
    if len <= 2 {
        return 1;
    }
    let mut stride = ((len as f64) * 0.618_033_988_749_894_9).round() as usize;
    stride = stride.clamp(1, len - 1);
    while gcd(stride, len) != 1 {
        stride = (stride + 1) % len;
        if stride == 0 {
            stride = 1;
        }
    }
    stride
}

fn squared_distance(a: Cell, b: Cell) -> f64 {
    (0..3).map(|i| (a[i].abs_diff(b[i]) as f64).powi(2)).sum()
}

pub(crate) fn refine(
    grid: &mut GridProjection,
    vectors: &[&Vector],
    constrained: [bool; 3],
    check: impl Fn() -> Result<()>,
) -> Result<Option<Stats>> {
    // The one-dimensional fallback uses a sheet for readability but its
    // secondary coordinate is still part of a strict sort.
    if grid.active.iter().filter(|&&active| active).count() < 2 || vectors.len() != grid.cells.len()
    {
        return Ok(None);
    }
    let Some(mut cosines) = Cosines::new(vectors, &check)? else {
        return Ok(None);
    };
    let caps = std::array::from_fn(|i| {
        if !grid.active[i] {
            0
        } else if constrained[i] {
            1
        } else {
            2
        }
    });
    let mut graph = Graph::new(&grid.cells, caps, &mut cosines, &check)?;
    if graph.edges.is_empty() {
        return Ok(None);
    }
    let before = graph.mean();
    let budget = Budget::new(vectors.len());
    let stride = traversal_stride(graph.edges.len());
    let mut proposals = 0usize;
    let mut updates = Vec::with_capacity(51);
    let mut capped = false;
    let mut stalled = false;
    for sweep in 0..4 {
        let diagonal = sweep == 3;
        if stalled && !diagonal {
            continue;
        }
        if diagonal && !stalled {
            break;
        }
        let limit = if diagonal { budget } else { budget.axial() };
        let mut improved = false;
        let mut sweep_capped = false;
        let edge_count = graph.edges.len();
        for i in 0..edge_count {
            let step = if sweep % 2 == 1 {
                edge_count - 1 - i
            } else {
                i
            };
            let id = (step.wrapping_mul(stride)) % edge_count;
            let Edge { a, b, weight, .. } = graph.edges[id];
            if (weight < 1.0) != diagonal {
                continue;
            }
            if proposals >= limit.proposals {
                sweep_capped = true;
                break;
            }
            if proposals.is_multiple_of(64) {
                check()?;
            }
            proposals += 1;
            if !graph.legal(a, b) {
                continue;
            }
            let Some(delta) =
                graph.delta(a, b, &mut cosines, limit.evaluations, &mut updates, &check)?
            else {
                sweep_capped = true;
                break;
            };
            if delta.is_finite() && delta < -1e-12 {
                graph.commit(a, b, &updates);
                improved = true;
            }
        }
        if !diagonal {
            if sweep_capped {
                capped = true;
                break;
            }
            if !improved {
                stalled = true;
            }
        } else if sweep_capped {
            capped = true;
        }
    }
    let after = graph.mean();
    let mut cells = vec![[0; 3]; vectors.len()];
    for (slot, &item) in graph.occupants.iter().enumerate() {
        cells[item] = graph.anchors[slot];
    }
    check()?;
    grid.cells = cells;
    Ok(Some(Stats {
        before,
        after,
        capped,
        #[cfg(test)]
        proposals,
        #[cfg(test)]
        evaluations: cosines.evaluations,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{grid::project_even_grid, store::Space};
    use spatial_sdk::CancelToken;

    fn vector(values: Vec<f32>) -> Vector {
        Vector::normalized(
            Space {
                id: "test".into(),
                dim: values.len(),
            },
            values,
            None,
        )
        .unwrap()
    }

    fn sheet(n: usize) -> GridProjection {
        let points: Vec<_> = (0..n)
            .map(|i| (i as u64, [(i % 100) as f64, (i / 100) as f64, 0.]))
            .collect();
        project_even_grid(&points, 1., 2)
    }

    fn vectors(n: usize) -> Vec<Vector> {
        (0..n)
            .map(|i| {
                vector(
                    (0..16)
                        .map(|j| ((i * 37 + j * 23 + 3) % 101) as f32 - 50.)
                        .collect(),
                )
            })
            .collect()
    }

    #[test]
    fn exhaustive_swaps_match_full_objective_and_count_shared_edge_once() {
        let data = vectors(8);
        let vectors: Vec<_> = data.iter().collect();
        let check = || Ok(());
        for n in 3..=8 {
            let cells: Vec<_> = (0..n).map(|i| [i & 1, (i >> 1) & 1, i >> 2]).collect();
            let mut cosines = Cosines::new(&vectors, &check).unwrap().unwrap();
            let mut graph = Graph::new(&cells, [2; 3], &mut cosines, &check).unwrap();
            let objective = |items: &[usize]| {
                let mut cost = 0.;
                let mut weight = 0.;
                let mut penalty = 0.;
                for (i, &a) in items.iter().enumerate() {
                    penalty += squared_distance(cells[i], cells[a]);
                    for (j, &b) in items[..i].iter().enumerate() {
                        let w = squared_distance(cells[i], cells[j]).sqrt().recip();
                        let v = vectors[a].to_f64();
                        let u = vectors[b].to_f64();
                        let dot =
                            |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
                        cost += w
                            * (1.
                                - (dot(&v, &u) / (dot(&v, &v) * dot(&u, &u)).sqrt())
                                    .clamp(-1., 1.));
                        weight += w;
                    }
                }
                cost / weight + 0.02 * penalty / n as f64
            };
            let mut updates = vec![];
            for a in 0..n {
                for b in 0..a {
                    let delta = graph
                        .delta(a, b, &mut cosines, usize::MAX, &mut updates, &check)
                        .unwrap()
                        .unwrap();
                    assert_eq!(updates.len(), 2 * n - 3);
                    let before = objective(&graph.occupants);
                    graph.commit(a, b, &updates);
                    assert!((objective(&graph.occupants) - before - delta).abs() < 1e-10);
                }
            }
        }
    }

    #[test]
    fn diagonal_pass_escapes_axial_minimum_and_cancellation_discards_swaps() {
        let a = vector(vec![1., 0.]);
        let b = vector(vec![0., 1.]);
        let vectors = [&a, &a, &b, &b];
        let mut grid = GridProjection {
            cells: vec![[0, 0, 0], [0, 1, 0], [0, 2, 0], [1, 0, 0]],
            active: [true, true, false],
            dims: [2, 3, 1],
            step: 1.,
            half_extents: [0.5, 1., 0.],
        };
        let initial = grid.cells.clone();
        let calls = std::cell::Cell::new(0);
        let stats = refine(&mut grid, &vectors, [false; 3], || {
            calls.set(calls.get() + 1);
            Ok(())
        })
        .unwrap()
        .unwrap();
        assert_eq!(stats.proposals, 4);
        assert!(stats.after + 0.02 < stats.before);
        let mut expected = initial.clone();
        expected.swap(1, 3);
        assert_eq!(grid.cells, expected);
        for stop in 1..=calls.get() {
            let cancel = CancelToken::default();
            let checks = std::cell::Cell::new(0);
            grid.cells.clone_from(&initial);
            assert!(refine(&mut grid, &vectors, [false; 3], || {
                checks.set(checks.get() + 1);
                if checks.get() == stop {
                    cancel.cancel();
                }
                cancel.check()
            })
            .is_err());
            assert_eq!(grid.cells, initial);
        }
    }

    #[test]
    fn caps_follow_both_occupants_and_allow_return() {
        let cells = [
            [0, 0, 0],
            [1, 0, 0],
            [2, 0, 0],
            [0, 2, 0],
            [0, 3, 0],
            [0, 0, 1],
        ];
        let v = vector(vec![1.]);
        let vectors = [&v; 6];
        let mut cosines = Cosines::new(&vectors, &|| Ok(())).unwrap().unwrap();
        let mut graph = Graph::new(&cells, [1, 2, 0], &mut cosines, &|| Ok(())).unwrap();
        assert!(graph.legal(0, 3));
        assert!(!graph.legal(0, 4));
        assert!(!graph.legal(0, 5));
        graph.occupants.swap(0, 1);
        assert!(!graph.legal(1, 2));
        assert!(!graph.legal(2, 1));
        assert!(graph.legal(1, 0));
    }

    #[test]
    fn strict_sort_and_incompatible_vectors_are_untouched() {
        let points: Vec<_> = (0..24).map(|i| (i, [i as f64, 0., 0.])).collect();
        let v = vector(vec![1., 2.]);
        for dim in [1, 2, 3] {
            let mut grid = project_even_grid(&points, 1., dim);
            let original = grid.cells.clone();
            assert!(refine(&mut grid, &[&v; 24], [false; 3], || Ok(()))
                .unwrap()
                .is_none());
            assert_eq!(grid.cells, original);
        }
        let mut nan = vector(vec![1., 1.]);
        nan.values[0] = f32::NAN;
        for bad in [vector(vec![1.]), vector(vec![0.; 2]), nan] {
            let mut grid = sheet(200);
            let mut vectors = [&v; 200];
            vectors[50] = &bad;
            assert!(refine(&mut grid, &vectors, [false; 3], || Ok(()))
                .unwrap()
                .is_none());
        }
    }

    #[test]
    fn deterministic_under_input_permutations_and_decreases_objective() {
        let mut points: Vec<_> = (0..240)
            .map(|i| (i, [(i % 8) as f64, ((i / 8) % 6) as f64, (i / 48) as f64]))
            .collect();
        let data = vectors(points.len());
        let run = |points: &[(u64, [f64; 3])]| {
            let mut grid = project_even_grid(points, 1., 3);
            let vectors: Vec<_> = points.iter().map(|&(i, _)| &data[i as usize]).collect();
            let original = grid.cells.clone();
            let stats = refine(&mut grid, &vectors, [true, false, true], || Ok(()))
                .unwrap()
                .unwrap();
            let mut penalty = 0.;
            for (&c, &a) in grid.cells.iter().zip(&original) {
                for (axis, cap) in [1, 2, 1].into_iter().enumerate() {
                    assert!(c[axis].abs_diff(a[axis]) <= cap);
                }
                penalty += squared_distance(c, a);
            }
            assert!(stats.after + 0.02 * penalty / (points.len() as f64) < stats.before);
            assert!(stats.after < stats.before);
            (grid.cells, stats)
        };
        let first = run(&points);
        points.reverse();
        let (mut cells, stats) = run(&points);
        cells.reverse();
        assert_eq!(first, (cells, stats));
    }

    #[test]
    fn benchmark_refinement_budgets() {
        for n in [10_000, 50_000] {
            let mut grid = sheet(n);
            let data = vectors(n);
            let vectors: Vec<_> = data.iter().collect();
            let start = std::time::Instant::now();
            let stats = refine(&mut grid, &vectors, [false; 3], || Ok(()))
                .unwrap()
                .unwrap();
            eprintln!(
                "refinement benchmark {n} x 16D: {:?}, {stats:?}",
                start.elapsed()
            );
            assert!(stats.proposals <= (8 * n).min(200_000));
            assert!(stats.evaluations <= (64 * n).min(1_000_000));
            assert!(stats.after <= stats.before);
        }
    }

    #[test]
    fn large_3d_grid_spreads_refinement_across_every_x_decile() {
        let side = 37usize; // 50,653 points (triggers axial budget cap in 3D)
        let n = side * side * side;
        let mut cells = Vec::with_capacity(n);
        let mut data = Vec::with_capacity(n);
        for x in 0..side {
            for y in 0..side {
                for z in 0..side {
                    cells.push([x, y, z]);
                    let i = cells.len();
                    let a = ((i * 7 + y * 3) % 16) as f32;
                    let b = ((i * 11 + z * 5) % 16) as f32;
                    let mut v = vec![0.05; 16];
                    v[a as usize] = 1.0;
                    v[b as usize] += 0.6;
                    data.push(vector(v));
                }
            }
        }
        let original = cells.clone();
        let mut grid = GridProjection {
            half_extents: [1.; 3],
            step: 1.25,
            cells,
            active: [true; 3],
            dims: [side; 3],
        };
        let refs: Vec<_> = data.iter().collect();
        let stats = refine(&mut grid, &refs, [false; 3], || Ok(()))
            .unwrap()
            .unwrap();
        assert!(stats.capped);
        assert!(stats.after < stats.before);
        // Every x-decile must see movement when the budget cap triggers.
        let mut moved_by_decile = [0usize; 10];
        for (&orig, &now) in original.iter().zip(&grid.cells) {
            if orig != now {
                let decile = (orig[0] * 10 / side).min(9);
                moved_by_decile[decile] += 1;
            }
        }
        assert!(
            moved_by_decile.iter().all(|&count| count > 0),
            "expected every x-decile to be refined, got {moved_by_decile:?}"
        );
    }

    #[test]
    fn axial_budget_exhaustion_while_improving_does_not_spend_diagonal_pass() {
        let n = 6 * 6 * 6;
        let points: Vec<_> = (0..n)
            .map(|i| {
                (
                    i as u64,
                    [(i % 6) as f64, ((i / 6) % 6) as f64, (i / 36) as f64],
                )
            })
            .collect();
        let mut grid = project_even_grid(&points, 1., 3);
        let data = vectors(n);
        let refs: Vec<_> = data.iter().collect();
        let stats = refine(&mut grid, &refs, [false; 3], || Ok(()))
            .unwrap()
            .unwrap();
        if stats.capped {
            // If an axial sweep hit the cap, the diagonal pass must not run beyond axial().
            let axial = Budget::new(n).axial();
            assert!(stats.proposals <= axial.proposals);
            assert!(stats.evaluations <= axial.evaluations);
        }
    }
}
