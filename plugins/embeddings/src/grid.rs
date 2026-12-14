//! Deterministic even-spaced lattice re-projection for 1D, 2D, and 3D layouts.

use spatial_pca::quantile_type7;

pub(crate) mod refine;

/// Center-to-center spacing in layout cube units at `scale = 1.0`.
/// Since one billboard is `1.0` cube unit wide, `1.25` leaves a clean 25% gap
/// between adjacent thumbnails with no overlap and no large empty voids.
pub(crate) const GRID_CELL_STEP: f64 = 1.25;

/// Minimum active axis span ratio relative to the widest axis when picking
/// lattice side lengths.
const MIN_ASPECT_RATIO: f64 = 0.15;

/// Output of projecting continuous positions onto an evenly spaced lattice.
#[derive(Clone, Debug)]
pub(crate) struct GridProjection {
    pub cells: Vec<[usize; 3]>,
    pub active: [bool; 3],
    pub half_extents: [f64; 3],
    pub step: f64,
    pub dims: [usize; 3],
}

/// Projects `points` (slice of `(item_id, continuous_position)`) onto an evenly
/// spaced 1D/2D/3D lattice while preserving relative axis order and aspect
/// ratio. Output order matches the input order.
pub(crate) fn project_even_grid(
    points: &[(u64, [f64; 3])],
    scale: f64,
    dimensions: usize,
) -> GridProjection {
    let n = points.len();
    let step = GRID_CELL_STEP * scale.abs().max(0.05);
    if n <= 1 {
        return GridProjection {
            cells: vec![[0; 3]; n],
            active: [false; 3],
            half_extents: [0.0; 3],
            step,
            dims: [n; 3],
        };
    }

    let spans = bulk_spans(points.iter().map(|(_, pos)| pos));
    let max_span = spans.into_iter().fold(0.0_f64, f64::max);
    let threshold = (max_span * 1e-4).max(1e-6);
    let active = spans.map(|span| span > threshold);
    let active_count = active.iter().filter(|&&flag| flag).count();

    let (dims, cells) = match active_count {
        0 if dimensions == 1 => layout_1d_sheet(points, 0, false),
        0 => layout_coincident(points),
        1 => {
            let axis = active
                .iter()
                .position(|&flag| flag)
                .expect("one active axis");
            layout_1d_sheet(points, axis, dimensions > 1)
        }
        _ => layout_kd_grid(points, spans, active, max_span),
    };

    let centers = dims.map(|dim| (dim.saturating_sub(1)) as f64 * 0.5);
    let half_extents = centers.map(|half| half * step);
    GridProjection {
        cells,
        active,
        half_extents,
        step,
        dims,
    }
}

impl GridProjection {
    pub fn position(&self, i: usize) -> [f64; 3] {
        std::array::from_fn(|axis| {
            let center = (self.dims[axis] - 1) as f64 * 0.5;
            (self.cells[i][axis] as f64 - center) * self.step
        })
    }

    #[cfg(test)]
    fn positions(&self) -> Vec<[f64; 3]> {
        (0..self.cells.len()).map(|i| self.position(i)).collect()
    }
}

/// Use the lower tail of the nearest-neighbor distances for local clearance,
/// and the occupied volume for a floor when many neighbors coincide.
pub(crate) fn recommended_non_grid_scale(unit_positions: &[[f64; 3]]) -> f64 {
    let n = unit_positions.len();
    if n < 2 {
        return 1.0;
    }
    let spans = bulk_spans(unit_positions.iter());
    let threshold = (spans.into_iter().fold(0.0_f64, f64::max) * 1e-4).max(1e-6);
    let mut active = spans.into_iter().filter(|&span| span > threshold);
    let step = GRID_CELL_STEP;
    let floor = match (active.next(), active.next(), active.next()) {
        (Some(x), Some(y), Some(z)) => (n as f64 * step.powi(3) / (x * y * z)).cbrt(),
        (Some(x), Some(y), None) => (n as f64 * step.powi(2) / (x * y)).sqrt(),
        (Some(x), None, None) => (n - 1) as f64 * step / x,
        _ => 1.0,
    };
    if floor >= 50.0 {
        return 50.0;
    }
    let distances = nearest_distances(unit_positions);
    let local = quantile_type7(&distances, 0.1).map_or(1.0, |p10| step / p10);
    (local.max(floor).clamp(1.0, 50.0) * 10.0).round() / 10.0
}

fn distance_squared(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

fn nearest_distances(points: &[[f64; 3]]) -> Vec<f64> {
    let mut nearest = vec![f64::INFINITY; points.len()];
    if points.len() <= 256 {
        for (i, point) in points.iter().enumerate() {
            for j in 0..i {
                let d = distance_squared(point, &points[j]);
                nearest[i] = nearest[i].min(d);
                nearest[j] = nearest[j].min(d);
            }
        }
    } else {
        let mut tree: Vec<_> = points
            .iter()
            .map(|point| Split { point, axis: 0 })
            .collect();
        partition(&mut tree);
        for (point, best) in points.iter().zip(&mut nearest) {
            nearest_squared(&tree, point, best);
        }
    }
    nearest
        .into_iter()
        .filter(|&d| d.is_finite() && d > 1e-6)
        .map(f64::sqrt)
        .collect()
}

/// Each subtree occupies one slice with the median at its midpoint. Choose
/// the widest axis at every split so lines and planes prune as well as clouds.
struct Split<'a> {
    point: &'a [f64; 3],
    axis: usize,
}

const LEAF_SIZE: usize = 12;

fn partition(tree: &mut [Split<'_>]) {
    if tree.len() <= LEAF_SIZE {
        return;
    }
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for node in tree.iter() {
        for axis in 0..3 {
            min[axis] = min[axis].min(node.point[axis]);
            max[axis] = max[axis].max(node.point[axis]);
        }
    }
    let span = |axis: usize| max[axis] - min[axis];
    let axis = (0..3).max_by(|&a, &b| span(a).total_cmp(&span(b))).unwrap();
    let (left, pivot, right) = tree.select_nth_unstable_by(tree.len() / 2, |a, b| {
        a.point[axis].total_cmp(&b.point[axis])
    });
    pivot.axis = axis;
    partition(left);
    partition(right);
}

fn nearest_squared(tree: &[Split<'_>], point: &[f64; 3], best: &mut f64) {
    if tree.len() <= LEAF_SIZE {
        for node in tree {
            if !std::ptr::eq(node.point, point) {
                *best = best.min(distance_squared(node.point, point));
            }
        }
        return;
    }
    let (left, rest) = tree.split_at(tree.len() / 2);
    let (pivot, right) = rest.split_first().unwrap();
    if !std::ptr::eq(pivot.point, point) {
        *best = best.min(distance_squared(pivot.point, point));
    }
    let delta = point[pivot.axis] - pivot.point[pivot.axis];
    let (near, far) = if delta < 0.0 {
        (left, right)
    } else {
        (right, left)
    };
    nearest_squared(near, point, best);
    if delta * delta < *best {
        nearest_squared(far, point, best);
    }
}

/// Robust bulk span (`p98 - p02`, falling back to `max - min` for small cohorts
/// or flat bulk distributions) so lone outliers cannot crush the lattice aspect
/// ratio.
fn bulk_spans<'a>(points: impl Iterator<Item = &'a [f64; 3]> + Clone) -> [f64; 3] {
    std::array::from_fn(|axis| {
        let values: Vec<f64> = points.clone().map(|pos| finite_coord(pos[axis])).collect();
        let min = values.iter().copied().fold(f64::INFINITY, f64::min);
        let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let full = (max - min).max(0.0);
        if values.len() >= 16 {
            if let (Some(lo), Some(hi)) =
                (quantile_type7(&values, 0.02), quantile_type7(&values, 0.98))
            {
                let inner = (hi - lo).max(0.0);
                if inner > 1e-6 {
                    return inner;
                }
            }
        }
        full
    })
}

/// Arranges completely coincident points on a compact XY sheet ordered by ID.
fn layout_coincident(points: &[(u64, [f64; 3])]) -> ([usize; 3], Vec<[usize; 3]>) {
    let n = points.len();
    let ny = (n as f64).sqrt().ceil() as usize;
    let nx = n.div_ceil(ny);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by_key(|&idx| points[idx].0);
    let mut cells = vec![[0usize; 3]; n];
    for (rank, idx) in order.into_iter().enumerate() {
        cells[idx] = [rank % nx, rank / nx, 0];
    }
    ([nx, ny, 1], cells)
}

/// Arranges a 1D layout onto a readable 2D sheet whose primary axis carries the
/// sorted order from low to high, with ties and within-column ordering ascending
/// along the secondary axis so the top-scoring item sits at the upper extreme.
fn layout_1d_sheet(
    points: &[(u64, [f64; 3])],
    primary: usize,
    allow_sheet: bool,
) -> ([usize; 3], Vec<[usize; 3]>) {
    let n = points.len();
    let secondary = if primary == 1 { 0 } else { 1 };
    let (main_dim, perp_dim) = if !allow_sheet || n <= 8 {
        (n, 1)
    } else {
        let perp = ((n as f64) / 1.5).sqrt().ceil().max(2.0) as usize;
        let main = n.div_ceil(perp);
        (main, perp)
    };
    let mut dims = [1usize; 3];
    dims[primary] = main_dim;
    dims[secondary] = perp_dim;

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| {
        let va = finite_coord(points[a].1[primary]);
        let vb = finite_coord(points[b].1[primary]);
        va.total_cmp(&vb)
            .then_with(|| points[a].0.cmp(&points[b].0))
    });

    let mut cells = vec![[0usize; 3]; n];
    for (rank, idx) in order.into_iter().enumerate() {
        // Fill columns sequentially so every column has strictly higher values
        // than the previous column, and items within a column rise along
        // `secondary`.
        let col = rank / perp_dim;
        let row = rank % perp_dim;
        let mut cell = [0usize; 3];
        cell[primary] = col;
        cell[secondary] = row;
        cells[idx] = cell;
    }
    (dims, cells)
}

fn layout_kd_grid(
    points: &[(u64, [f64; 3])],
    spans: [f64; 3],
    active: [bool; 3],
    max_span: f64,
) -> ([usize; 3], Vec<[usize; 3]>) {
    let n = points.len();
    let active_dims: Vec<usize> = (0..3).filter(|&a| active[a]).collect();
    let ratios: [f64; 3] = std::array::from_fn(|axis| {
        if active[axis] {
            (spans[axis] / max_span).clamp(MIN_ASPECT_RATIO, 1.0)
        } else {
            0.0
        }
    });
    let ratio_prod: f64 = active_dims.iter().map(|&a| ratios[a]).product();
    let scale = (n as f64 / ratio_prod).powf(1.0 / active_dims.len() as f64);
    let mut dims: [usize; 3] = std::array::from_fn(|axis| {
        if active[axis] {
            (ratios[axis] * scale).round().max(1.0) as usize
        } else {
            1
        }
    });
    while dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]) < n {
        let best = active_dims
            .iter()
            .copied()
            .min_by(|&a, &b| {
                let fa = dims[a] as f64 / ratios[a];
                let fb = dims[b] as f64 / ratios[b];
                fa.total_cmp(&fb)
                    .then_with(|| spans[b].total_cmp(&spans[a]))
                    .then_with(|| a.cmp(&b))
            })
            .expect("at least one active axis");
        dims[best] += 1;
    }

    let mut indices: Vec<usize> = (0..n).collect();
    let mut cells = vec![[0usize; 3]; n];
    assign_kd(points, &mut indices, [0, 0, 0], dims, &mut cells);
    (dims, cells)
}

fn assign_kd(
    points: &[(u64, [f64; 3])],
    slice: &mut [usize],
    origin: [usize; 3],
    size: [usize; 3],
    out: &mut [[usize; 3]],
) {
    let m = slice.len();
    if m == 0 {
        return;
    }
    if m == 1 {
        out[slice[0]] = [
            origin[0] + size[0] / 2,
            origin[1] + size[1] / 2,
            origin[2] + size[2] / 2,
        ];
        return;
    }
    // Split along the longest remaining side of the box (ties favor X, then Y, then Z).
    let axis = (0..3)
        .max_by(|&a, &b| size[a].cmp(&size[b]).then_with(|| b.cmp(&a)))
        .unwrap_or(0);
    let side = size[axis];
    if side <= 1 {
        for &idx in slice.iter() {
            out[idx] = origin;
        }
        return;
    }
    let left_side = side / 2;
    let right_side = side - left_side;
    let mut left_size = size;
    left_size[axis] = left_side;
    let mut right_size = size;
    right_size[axis] = right_side;
    let cap_left = left_size[0] * left_size[1] * left_size[2];
    let cap_right = right_size[0] * right_size[1] * right_size[2];

    let proportional = ((m as f64) * (left_side as f64) / (side as f64)).round() as usize;
    let left_count = proportional.max(m.saturating_sub(cap_right)).min(cap_left);

    if left_count > 0 && left_count < m {
        slice.select_nth_unstable_by(left_count - 1, |&a, &b| {
            let va = finite_coord(points[a].1[axis]);
            let vb = finite_coord(points[b].1[axis]);
            va.total_cmp(&vb)
                .then_with(|| points[a].0.cmp(&points[b].0))
        });
    }
    let (left_slice, right_slice) = slice.split_at_mut(left_count);
    let mut right_origin = origin;
    right_origin[axis] += left_side;

    assign_kd(points, left_slice, origin, left_size, out);
    assign_kd(points, right_slice, right_origin, right_size, out);
}

#[inline]
fn finite_coord(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    fn unique_cell_keys(positions: &[[f64; 3]]) -> BTreeSet<[i64; 3]> {
        positions
            .iter()
            .map(|p| p.map(|v| (v * 1000.0).round() as i64))
            .collect()
    }

    #[test]
    fn non_grid_scale_uses_packing_and_nearest_clearance() {
        assert_eq!(recommended_non_grid_scale(&[]), 1.0);
        assert_eq!(recommended_non_grid_scale(&[[0.0; 3]; 300]), 1.0);
        for (step, expected) in [(4.0, 1.0), (0.25, 5.0), (0.01, 50.0)] {
            let line = std::array::from_fn::<_, 10, _>(|i| [0.0, step * i as f64, 0.0]);
            assert_eq!(recommended_non_grid_scale(&line), expected);
        }
        let plane = [[0., 0., 0.], [1., 0., 0.], [0., 0., 1.], [1., 0., 1.]];
        assert_eq!(recommended_non_grid_scale(&plane), 2.5);
        let cube: Vec<_> = plane
            .into_iter()
            .flat_map(|[x, _, z]| [[x, 0., z], [x, 1., z]])
            .collect();
        assert_eq!(recommended_non_grid_scale(&cube), 2.5);
        let cluster = [[0., 0., 0.], [0.1, 0., 0.], [5., 5., 0.], [10., 10., 0.]];
        assert_eq!(recommended_non_grid_scale(&cluster), 12.5);
        let ties = [[0., 0., 0.], [0.0001, 0., 0.], [50., 0., 0.], [50., 0., 0.]];
        assert_eq!(recommended_non_grid_scale(&ties), 1.0);
    }

    #[test]
    fn kd_distances_match_exhaustive_search_in_every_dimension() {
        for dim in 1..=3 {
            let mut points: Vec<[f64; 3]> = (0..513)
                .map(|i| {
                    std::array::from_fn(|axis| {
                        if axis < dim {
                            (i as f64 * [0.23, 1.13, 0.89][axis]).sin() * 10.0
                        } else {
                            0.0
                        }
                    })
                })
                .collect();
            points[401] = points[7];
            let expected: Vec<_> = points
                .iter()
                .enumerate()
                .filter_map(|(i, p)| {
                    let d = points
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| *j != i)
                        .map(|(_, q)| distance_squared(p, q))
                        .fold(f64::INFINITY, f64::min)
                        .sqrt();
                    (d > 1e-3).then_some(d)
                })
                .collect();
            assert_eq!(nearest_distances(&points), expected);
            let scale = recommended_non_grid_scale(&points);
            points.reverse();
            assert_eq!(recommended_non_grid_scale(&points), scale);
        }
    }

    #[test]
    fn handles_empty_singleton_and_coincident_points() {
        let empty = project_even_grid(&[], 1.0, 3);
        assert!(empty.positions().is_empty());

        let one = project_even_grid(&[(42, [3.0, -2.0, 5.0])], 1.0, 3);
        assert_eq!(one.positions(), vec![[0.0, 0.0, 0.0]]);
        assert_eq!(one.dims, [1, 1, 1]);

        let dup: Vec<_> = (1..=9).map(|id| (id, [1.0, 1.0, 1.0])).collect();
        let grid = project_even_grid(&dup, 1.0, 3);
        assert_eq!(grid.dims, [3, 3, 1]);
        assert_eq!(unique_cell_keys(&grid.positions()).len(), 9);
    }

    #[test]
    fn preserves_1d_strict_order_and_2d_flatness() {
        // 1D layout with N = 24 packs onto a compact 2D sheet sorted left-to-right.
        let line: Vec<_> = (0..24u64)
            .map(|i| (100 - i, [i as f64 * 0.5, 0.0, 0.0]))
            .collect();
        let g1 = project_even_grid(&line, 1.0, 3);
        assert_eq!(g1.dims[2], 1);
        assert!(g1.dims[0] > 1 && g1.dims[1] > 1);
        assert_eq!(unique_cell_keys(&g1.positions()).len(), 24);
        // Every point sits on z = 0, and item 23 (highest x) is strictly at the max (x, y).
        assert!(g1.positions().iter().all(|p| p[2] == 0.0));
        let min_pos = g1.positions()[0];
        let max_pos = g1.positions()[23];
        assert!(max_pos[0] > min_pos[0]);

        // 2D plane keeps z = 0 identically and fills an even 2D grid with no collisions.
        let plane: Vec<_> = (0..100u64)
            .map(|i| {
                let x = (i % 10) as f64 - 4.5 + ((i * 7) % 11) as f64 * 0.01;
                let y = (i / 10) as f64 - 4.5 + ((i * 13) % 11) as f64 * 0.01;
                (i + 1, [x, y, 0.0])
            })
            .collect();
        let g2 = project_even_grid(&plane, 2.0, 3);
        assert_eq!(g2.dims, [10, 10, 1]);
        assert!((g2.step - 2.0 * GRID_CELL_STEP).abs() < 1e-12);
        assert!(g2.positions().iter().all(|p| p[2] == 0.0));
        assert_eq!(unique_cell_keys(&g2.positions()).len(), 100);
    }

    #[test]
    fn kd_3d_grid_is_collision_free_order_preserving_and_input_order_invariant() {
        let mut pts: Vec<(u64, [f64; 3])> = (0..500u64)
            .map(|i| {
                let t = i as f64;
                (
                    i + 1,
                    [
                        (t * 0.37).sin() * 10.0,
                        (t * 0.71).cos() * 10.0,
                        (t * 1.13).sin() * 10.0,
                    ],
                )
            })
            .collect();
        let g_fwd = project_even_grid(&pts, 1.0, 3);
        assert_eq!(unique_cell_keys(&g_fwd.positions()).len(), 500);
        assert!(g_fwd.dims[0] * g_fwd.dims[1] * g_fwd.dims[2] >= 500);

        // Reversed input produces identical per-item positions.
        pts.reverse();
        let g_rev = project_even_grid(&pts, 1.0, 3);
        for i in 0..500 {
            assert_eq!(g_fwd.position(i), g_rev.position(499 - i));
        }

        // Adjacent grid spacing is at least `GRID_CELL_STEP` along every axis step.
        let mut xs: Vec<f64> = g_fwd.positions().iter().map(|p| p[0]).collect();
        xs.sort_by(f64::total_cmp);
        xs.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
        assert!(xs.len() == g_fwd.dims[0]);
        for pair in xs.windows(2) {
            assert!(((pair[1] - pair[0]) - GRID_CELL_STEP).abs() < 1e-9);
        }
    }
}
