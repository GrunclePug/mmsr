use nalgebra::{linalg::SVD, DMatrix};

use crate::{PcaError, MAX_COMPONENTS};

/// Matrices no larger than this on either side are cheap to decompose exactly.
const EXACT_SIDE_LIMIT: usize = 256;
const OVERSAMPLING: usize = 10;
const SKETCH_WIDTH: usize = MAX_COMPONENTS + OVERSAMPLING;
const SEED: u64 = 42;
const POWER_ITERATIONS: usize = 4;

/// Returns singular values in descending order and their right singular vectors.
///
/// Small matrices use an exact thin SVD. Larger ones use a randomized SVD that
/// reports at most `MAX_COMPONENTS + OVERSAMPLING` singular values, so their
/// numerical rank is exact below `MAX_COMPONENTS` and only an estimate from there
/// on. The number of components a frame retains is right either way.
pub(super) fn decompose(matrix: DMatrix<f64>) -> Result<(Vec<f64>, DMatrix<f64>), PcaError> {
    if matrix.iter().all(|&value| value == 0.0) {
        return Ok((Vec::new(), DMatrix::zeros(0, matrix.ncols())));
    }
    let (rows, cols) = matrix.shape();
    if rows.max(cols) <= EXACT_SIDE_LIMIT || rows.min(cols) <= SKETCH_WIDTH {
        return thin_svd(matrix);
    }
    randomized_svd(matrix)
}

pub(super) fn numerical_rank(singular_values: &[f64]) -> usize {
    let leading = singular_values.first().copied().unwrap_or(0.0);
    singular_values
        .iter()
        .take_while(|&&value| value > rank_threshold(leading))
        .count()
}

fn rank_threshold(leading: f64) -> f64 {
    (1e-6 * leading).max(1e-9)
}

fn thin_svd(matrix: DMatrix<f64>) -> Result<(Vec<f64>, DMatrix<f64>), PcaError> {
    let svd = SVD::try_new(matrix, false, true, 5.0 * f64::EPSILON, 0)
        .ok_or(PcaError::SvdDidNotConverge)?;
    Ok((
        svd.singular_values.as_slice().to_vec(),
        svd.v_t
            .expect("the decomposition requested right singular vectors"),
    ))
}

fn randomized_svd(matrix: DMatrix<f64>) -> Result<(Vec<f64>, DMatrix<f64>), PcaError> {
    let sketch = sketch_values().take(matrix.ncols() * SKETCH_WIDTH);
    let omega = DMatrix::from_iterator(matrix.ncols(), SKETCH_WIDTH, sketch);
    let mut basis = (&matrix * omega).qr().q();
    for _ in 0..POWER_ITERATIONS {
        let right_basis = matrix.tr_mul(&basis).qr().q();
        basis = (&matrix * right_basis).qr().q();
    }
    let reduced = basis.tr_mul(&matrix);
    let residual_bound = (&matrix - &basis * &reduced).norm();
    let spectrum = thin_svd(reduced)?;
    if retained_count_is_resolved(&spectrum.0, residual_bound) {
        return Ok(spectrum);
    }
    // Only a cohort with a singular value straddling the rank threshold, and
    // fewer than `MAX_COMPONENTS` clear of it, needs the exact spectrum.
    thin_svd(matrix)
}

fn retained_count_is_resolved(singular_values: &[f64], residual_bound: f64) -> bool {
    // Since XᵀX = BᵀB + EᵀE, each true sigma lies between the
    // corresponding reduced sigma and hypot(reduced sigma, ||E||_F).
    let leading = singular_values[0];
    let threshold_upper = rank_threshold(leading.hypot(residual_bound));
    if singular_values[MAX_COMPONENTS - 1] > threshold_upper {
        // Every component a frame can retain is real. Directions past the
        // sketch, which any full-rank cohort has, cannot change that.
        return true;
    }
    let rank = numerical_rank(singular_values);
    let last_retained = rank == 0 || singular_values[rank - 1] > threshold_upper;
    let next = singular_values.get(rank).copied().unwrap_or(0.0);
    last_retained && next.hypot(residual_bound) <= rank_threshold(leading)
}

fn sketch_values() -> impl Iterator<Item = f64> {
    let mut state = SEED;
    std::iter::repeat_with(move || {
        // SplitMix64, with the upper 53 bits mapped to [-1, 1).
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut bits = state;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        bits ^= bits >> 31;
        (bits >> 11) as f64 * (1.0 / (1_u64 << 52) as f64) - 1.0
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LayoutSpaceId, PcaFrame};

    #[test]
    fn rank_threshold_uses_strict_relative_and_absolute_cutoffs() {
        assert_eq!(numerical_rank(&[1.0, 1e-6, 1e-9]), 1);
        assert_eq!(numerical_rank(&[1e-5, 1e-9]), 1);
        assert_eq!(numerical_rank(&[1e-9]), 0);
    }

    fn space(dim: usize) -> LayoutSpaceId {
        LayoutSpaceId {
            model_id: "test-space".into(),
            dim,
        }
    }

    /// A full-rank cohort with a few strong directions over a decaying tail,
    /// the shape of natural high-dimensional embeddings.
    fn natural_matrix(rows: usize, dim: usize) -> DMatrix<f64> {
        let noise = DMatrix::from_iterator(rows, dim, sketch_values().take(rows * dim));
        DMatrix::from_fn(rows, dim, |row, col| {
            noise[(row, col)] / (1.0 + col as f64).sqrt()
        })
    }

    #[test]
    fn randomized_svd_resolves_low_rank_from_sketch() {
        let rows = EXACT_SIDE_LIMIT + 1;
        let dim = SKETCH_WIDTH + 2;
        let mut matrix = DMatrix::zeros(rows, dim);
        matrix[(0, 0)] = 4.0;
        matrix[(1, 1)] = 2.0;
        matrix[(2, 2)] = 1.0;

        let (values, v_t) = decompose(matrix.clone()).unwrap();
        assert_eq!(values.len(), SKETCH_WIDTH);
        assert_eq!(numerical_rank(&values), 3);
        for (&actual, expected) in values.iter().zip([4.0, 2.0, 1.0]) {
            assert!((actual - expected).abs() < 1e-10);
        }
        assert_eq!(decompose(matrix).unwrap(), (values, v_t));
    }

    #[test]
    fn full_rank_matrices_past_the_side_limit_keep_the_sketch() {
        // Either side past the limit selects the sketch, whose spectrum is
        // `SKETCH_WIDTH` long. An exact thin SVD returns the full thin side.
        for (rows, cols) in [(EXACT_SIDE_LIMIT + 1, 60), (60, EXACT_SIDE_LIMIT + 1)] {
            let (values, v_t) = decompose(natural_matrix(rows, cols)).unwrap();
            assert_eq!(values.len(), SKETCH_WIDTH, "{rows} x {cols}");
            assert_eq!(v_t.shape(), (SKETCH_WIDTH, cols));
        }
        let (values, _) = decompose(natural_matrix(EXACT_SIDE_LIMIT, 60)).unwrap();
        assert_eq!(values.len(), 60);
        let (values, _) = decompose(natural_matrix(EXACT_SIDE_LIMIT + 1, SKETCH_WIDTH)).unwrap();
        assert_eq!(values.len(), SKETCH_WIDTH);
    }

    #[test]
    fn randomized_svd_matches_the_exact_leading_subspace() {
        let matrix = natural_matrix(400, 300);
        let (exact, exact_v) = thin_svd(matrix.clone()).unwrap();
        let (sketched, sketched_v) = randomized_svd(matrix).unwrap();
        for pc in 0..3 {
            assert!((sketched[pc] / exact[pc] - 1.0).abs() < 1e-6, "PC{pc}");
            let alignment = sketched_v.row(pc).dot(&exact_v.row(pc)).abs();
            assert!(alignment > 1.0 - 1e-6, "PC{pc} alignment {alignment}");
        }
    }

    #[test]
    fn ambiguous_rank_falls_back_to_the_exact_spectrum() {
        // Ten clear directions over a tail that straddles the rank threshold.
        let dim = SKETCH_WIDTH + 8;
        let mut matrix = DMatrix::zeros(EXACT_SIDE_LIMIT + 1, dim);
        for pc in 0..dim {
            matrix[(pc, pc)] = if pc < 10 { 1.0 } else { 0.9e-6 };
        }
        let (values, _) = decompose(matrix).unwrap();
        assert_eq!(values.len(), dim);
        assert_eq!(numerical_rank(&values), 10);
    }

    #[test]
    fn full_rank_fit_retains_every_component_past_the_sketch() {
        let dim = SKETCH_WIDTH + 1;
        let mut vectors = vec![vec![0.0; dim]; EXACT_SIDE_LIMIT + 1];
        for pc in 0..dim {
            vectors[2 * pc][pc] = 1.0;
            vectors[2 * pc + 1][pc] = -1.0;
        }

        let frame = PcaFrame::fit(space(dim), &vectors).unwrap();
        assert_eq!(frame.rank, SKETCH_WIDTH);
        assert_eq!(frame.singular_values.len(), MAX_COMPONENTS);
        assert!(frame
            .components
            .iter()
            .all(|row| row.len() == MAX_COMPONENTS));
        // The denominator is the full cohort energy, so unsampled directions
        // still count against every ratio.
        for ratio in frame.explained_variance_ratio {
            assert!((ratio - 1.0 / dim as f64).abs() < 1e-10);
        }
    }
}
