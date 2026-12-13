//! Fit, persist, and reuse a PCA basis for vectors in one layout space.

mod solver;

use std::fmt;

use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

const NORMALIZATION_FLOOR: f64 = 1e-12;
const SIGN_TOLERANCE: f64 = 1e-6;
const MAX_COMPONENTS: usize = 32;
const DEFAULT_AXES: [usize; 3] = [0, 1, 2];
const MIN_CAPTURED_VARIANCE: f64 = 1e-6;
const REFIT_CAPTURED_FRACTION: f64 = 0.75;

/// Identifies vectors that share a model and dimensionality.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct LayoutSpaceId {
    pub model_id: String,
    pub dim: usize,
}

/// One linear constraint `normal^T v = target` in the layout space `R^d`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearConstraint<'a> {
    pub normal: &'a [f64],
    pub target: f64,
}

/// Solution to a small set of linear constraints projected onto the unit sphere `S^{d-1}`.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearInverseResult {
    /// Minimum-distance affine solution `v_tilde = v_parallel + v_perp` in `R^d`
    /// prior to unit-sphere projection.
    pub raw: Vec<f64>,
    /// Unit-length target vector on `S^{d-1}` (`None` only when `dim == 0` or
    /// both constraints and prior are degenerate with no fallback direction).
    pub unit: Option<Vec<f32>>,
    /// Euclidean norm `||v_tilde||_2` of the unconstrained affine solution.
    pub raw_norm: f64,
    /// Euclidean norm `||v_parallel||_2` of the minimum-norm row-space component.
    /// Exceeding `1.0` indicates the constraint plane does not intersect `S^{d-1}`.
    pub parallel_norm: f64,
    /// True when the linear constraints have no exact solution on `S^{d-1}`.
    pub infeasible_on_sphere: bool,
    /// L2 residual `||W * raw - b||_2` measured against the original unnormalized constraints.
    pub constraint_residual: f64,
    /// Number of linearly independent active constraints solved.
    pub effective_rank: usize,
}

/// Fitted PCA state. Persist this frame to preserve the orientation of tied PCs.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct PcaFrame {
    pub layout_space_id: LayoutSpaceId,
    pub mean: Vec<f64>,
    /// The matrix V, stored as one row per input feature, with PCs as columns.
    pub components: Vec<Vec<f64>>,
    /// Singular values in descending order, for retained components only.
    pub singular_values: Vec<f64>,
    pub explained_variance_ratio: Vec<f64>,
    /// Numerical rank before capping the number of retained components. Cohorts
    /// large enough for the randomized solver only estimate a rank that reaches
    /// the retained cap.
    pub rank: usize,
    pub scale: f64,
    pub fit_baseline_residual: f64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PcaError {
    EmptyCohort,
    ZeroDimension,
    DimensionMismatch { expected: usize, actual: usize },
    NonFiniteVector,
    UnavailableComponent { index: usize, retained: usize },
    InvalidFrameShape,
    SvdDidNotConverge,
}

impl fmt::Display for PcaError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyCohort => write!(formatter, "the vector cohort is empty"),
            Self::ZeroDimension => write!(formatter, "the layout space dimension is zero"),
            Self::DimensionMismatch { expected, actual } => {
                write!(
                    formatter,
                    "expected vector dimension {expected}, got {actual}"
                )
            }
            Self::NonFiniteVector => write!(formatter, "vector values must be finite"),
            Self::UnavailableComponent { index, retained } => {
                write!(
                    formatter,
                    "component index {index} is outside the {retained} retained PCs"
                )
            }
            Self::InvalidFrameShape => write!(formatter, "PCA frame dimensions are inconsistent"),
            Self::SvdDidNotConverge => write!(
                formatter,
                "PCA singular value decomposition did not converge"
            ),
        }
    }
}

impl std::error::Error for PcaError {}

impl PcaFrame {
    /// Fits a frame to a nonempty cohort from the stated layout space.
    pub fn fit(
        layout_space_id: LayoutSpaceId,
        vectors: &[impl AsRef<[f64]>],
    ) -> Result<Self, PcaError> {
        Self::fit_vectors(layout_space_id, vectors)
    }

    /// Fits a frame to compact vectors, widening each row during normalization.
    pub fn fit_f32(
        layout_space_id: LayoutSpaceId,
        vectors: &[impl AsRef<[f32]>],
    ) -> Result<Self, PcaError> {
        Self::fit_vectors(layout_space_id, vectors)
    }

    fn fit_vectors<T: Copy + Into<f64>>(
        layout_space_id: LayoutSpaceId,
        vectors: &[impl AsRef<[T]>],
    ) -> Result<Self, PcaError> {
        if vectors.is_empty() {
            return Err(PcaError::EmptyCohort);
        }
        let dim = layout_space_id.dim;
        if dim == 0 {
            return Err(PcaError::ZeroDimension);
        }

        let mut centered = vectors
            .iter()
            .map(|vector| normalize(vector.as_ref(), dim))
            .collect::<Result<Vec<_>, _>>()?;
        let mut mean = vec![0.0; dim];
        for row in &centered {
            for (sum, value) in mean.iter_mut().zip(row) {
                *sum += value;
            }
        }
        for value in &mut mean {
            *value /= centered.len() as f64;
        }
        for row in &mut centered {
            for (value, mean) in row.iter_mut().zip(&mean) {
                *value -= mean;
            }
        }

        let matrix = DMatrix::from_fn(centered.len(), dim, |row, col| centered[row][col]);
        // The full cohort energy includes discarded components and any unsampled tail.
        let total_energy = matrix.norm_squared();
        let (singular_values, v_t) = solver::decompose(matrix)?;
        let rank = solver::numerical_rank(&singular_values);
        let retained = rank.min(MAX_COMPONENTS);

        let mut components = vec![vec![0.0; retained]; dim];
        for pc in 0..retained {
            let column = v_t.row(pc);
            let max_abs = column.iter().map(|value| value.abs()).fold(0.0, f64::max);
            let pivot = column
                .iter()
                .find(|value| value.abs() >= max_abs - SIGN_TOLERANCE)
                .expect("a singular vector has a maximum absolute entry");
            let sign = if *pivot < 0.0 { -1.0 } else { 1.0 };
            for (row, value) in components.iter_mut().zip(column.iter()) {
                row[pc] = sign * value;
            }
        }

        let singular_values = singular_values[..retained].to_vec();
        let explained_variance_ratio = singular_values
            .iter()
            .map(|value| value * value / total_energy)
            .collect();
        let mut frame = Self {
            layout_space_id,
            mean,
            components,
            singular_values,
            explained_variance_ratio,
            rank,
            scale: 1.0,
            fit_baseline_residual: 0.0,
        };

        let mut radii = Vec::with_capacity(centered.len());
        let mut residual_sum = 0.0;
        for row in &centered {
            let scores = frame.scores(row, DEFAULT_AXES);
            radii.push(squared_norm(&scores).sqrt());
            residual_sum += frame.relative_residual(row, scores);
        }
        let radius = quantile_type7(&radii, 0.95).expect("fit cohort is nonempty and finite");
        if rank > 0 && radius >= 1e-9 {
            frame.scale = 12.0 / radius;
        }
        frame.fit_baseline_residual = residual_sum / centered.len() as f64;
        Ok(frame)
    }

    /// Projects a cohort onto the first three PCs with exact zero padding.
    pub fn project_3d(&self, vectors: &[impl AsRef<[f64]>]) -> Result<Vec<[f64; 3]>, PcaError> {
        self.project_selected_axes(vectors, DEFAULT_AXES)
    }

    /// Projects compact vectors onto the first three PCs with exact zero padding.
    pub fn project_3d_f32(&self, vectors: &[impl AsRef<[f32]>]) -> Result<Vec<[f64; 3]>, PcaError> {
        self.project_selected_axes_f32(vectors, DEFAULT_AXES)
    }

    /// Projects a cohort onto zero-based PC indices using the fitted scale.
    pub fn project_selected_axes(
        &self,
        vectors: &[impl AsRef<[f64]>],
        axes: [usize; 3],
    ) -> Result<Vec<[f64; 3]>, PcaError> {
        self.project_axes(vectors, axes)
    }

    /// Projects compact vectors onto zero-based PC indices using the fitted scale.
    pub fn project_selected_axes_f32(
        &self,
        vectors: &[impl AsRef<[f32]>],
        axes: [usize; 3],
    ) -> Result<Vec<[f64; 3]>, PcaError> {
        self.project_axes(vectors, axes)
    }

    fn project_axes<T: Copy + Into<f64>>(
        &self,
        vectors: &[impl AsRef<[T]>],
        axes: [usize; 3],
    ) -> Result<Vec<[f64; 3]>, PcaError> {
        self.validate_shape()?;
        self.validate_axes(axes)?;
        vectors
            .iter()
            .map(|vector| self.transform(vector.as_ref(), axes))
            .collect()
    }

    /// Transforms one out-of-sample vector from the frame's layout space.
    pub fn transform_3d(&self, vector: &[f64]) -> Result<[f64; 3], PcaError> {
        self.transform_selected_axes(vector, DEFAULT_AXES)
    }

    /// Transforms one out-of-sample vector using the selected zero-based PCs.
    pub fn transform_selected_axes(
        &self,
        vector: &[f64],
        axes: [usize; 3],
    ) -> Result<[f64; 3], PcaError> {
        self.validate_shape()?;
        self.validate_axes(axes)?;
        self.transform(vector, axes)
    }

    /// Mean relative reconstruction error against the default three-PC subspace.
    pub fn residual_energy(&self, vectors: &[impl AsRef<[f64]>]) -> Result<f64, PcaError> {
        self.residual_for(vectors)
    }

    /// Mean relative reconstruction error for compact vectors.
    pub fn residual_energy_f32(&self, vectors: &[impl AsRef<[f32]>]) -> Result<f64, PcaError> {
        self.residual_for(vectors)
    }

    fn residual_for<T: Copy + Into<f64>>(
        &self,
        vectors: &[impl AsRef<[T]>],
    ) -> Result<f64, PcaError> {
        self.validate_shape()?;
        if vectors.is_empty() {
            return Err(PcaError::EmptyCohort);
        }
        let mut sum = 0.0;
        for vector in vectors {
            let centered = self.center(vector.as_ref())?;
            sum += self.relative_residual(&centered, self.scores(&centered, DEFAULT_AXES));
        }
        Ok(sum / vectors.len() as f64)
    }

    /// Reports whether a cohort with this residual loses more than a quarter of
    /// the relative variance that the default axes captured at fit time.
    ///
    /// The comparison is relative because high-dimensional cohorts often start
    /// at a residual above 0.8, which leaves no room for a fixed margin.
    pub fn refit_recommended(&self, out_of_sample_residual: f64) -> bool {
        let captured_at_fit = 1.0 - self.fit_baseline_residual;
        let captured = 1.0 - out_of_sample_residual;
        captured_at_fit > MIN_CAPTURED_VARIANCE
            && captured < REFIT_CAPTURED_FRACTION * captured_at_fit
    }

    /// Extracts retained principal component `pc` as a unit vector in `R^d`.
    pub fn component_vector(&self, pc: usize) -> Option<Vec<f64>> {
        let retained = self.rank.min(MAX_COMPONENTS);
        if pc >= retained || self.components.len() != self.layout_space_id.dim {
            return None;
        }
        let mut out = Vec::with_capacity(self.components.len());
        for row in &self.components {
            out.push(*row.get(pc)?);
        }
        Some(out)
    }

    /// Exact inverse of [`Self::transform_3d`] around [`Self::mean`] using
    /// unit-sphere-constrained minimum-distance projection.
    pub fn inverse_transform_3d(
        &self,
        cube_point: [f32; 3],
    ) -> Result<LinearInverseResult, PcaError> {
        self.validate_shape()?;
        if cube_point.iter().any(|value| !value.is_finite()) {
            return Err(PcaError::NonFiniteVector);
        }
        let retained = self.rank.min(MAX_COMPONENTS).min(DEFAULT_AXES.len());
        let mut normals = Vec::with_capacity(retained);
        let mut targets = Vec::with_capacity(retained);
        if self.scale.is_finite() && self.scale.abs() > NORMALIZATION_FLOOR {
            for (axis, &coord) in cube_point.iter().enumerate().take(retained) {
                if let Some(normal) = self.component_vector(axis) {
                    let mean_dot = dot(&normal, &self.mean);
                    let target = mean_dot + f64::from(coord) / self.scale;
                    normals.push(normal);
                    targets.push(target);
                }
            }
        }
        let constraints: Vec<LinearConstraint<'_>> = normals
            .iter()
            .zip(targets.iter())
            .map(|(normal, &target)| LinearConstraint { normal, target })
            .collect();
        Ok(Self::solve_linear_constraints(
            &self.mean,
            &constraints,
            0.0,
        ))
    }

    /// Solves linear constraints `W v = b` around `prior` via the symmetric
    /// eigendecomposition of the row-normalized Gram matrix `G = W_hat W_hat^T`,
    /// followed by exact sphere-constrained projection onto `S^{d-1}`:
    ///
    /// - Decomposes `v_tilde = v_parallel + v_perp` with `v_parallel in row(W)`
    ///   and `v_perp in ker(W)` (`v_parallel _|_ v_perp`).
    /// - Whenever `||v_parallel||_2 <= 1`, computes
    ///   `v_hat* = v_parallel + sqrt(1 - ||v_parallel||^2) * v_perp / ||v_perp||`
    ///   (maximizing `v_hat^T prior` subject to `||v_hat||_2 = 1` and `W v_hat = b`).
    /// - When `||v_parallel||_2 > 1`, flags `infeasible_on_sphere = true` and
    ///   returns `v_parallel / ||v_parallel||_2`.
    pub fn solve_linear_constraints(
        prior: &[f64],
        constraints: &[LinearConstraint<'_>],
        ridge: f64,
    ) -> LinearInverseResult {
        const FEASIBILITY_EPS: f64 = 1e-6;
        const ZERO_EPS: f64 = 1e-9;
        const CONDITION_DAMP_THRESHOLD: f64 = 1e4;

        let dim = prior.len();
        if dim == 0 {
            return LinearInverseResult {
                raw: Vec::new(),
                unit: None,
                raw_norm: 0.0,
                parallel_norm: 0.0,
                infeasible_on_sphere: false,
                constraint_residual: 0.0,
                effective_rank: 0,
            };
        }

        let prior_clean: Vec<f64> = prior
            .iter()
            .map(|&v| if v.is_finite() { v } else { 0.0 })
            .collect();

        // Filter and row-normalize active constraints so axes with different
        // raw magnitudes share a well-scaled Gram matrix.
        struct NormalizedRow<'a> {
            orig_normal: &'a [f64],
            orig_target: f64,
            unit_normal: Vec<f64>,
            norm_target: f64,
        }

        let mut rows = Vec::with_capacity(constraints.len());
        for constraint in constraints {
            if constraint.normal.len() != dim
                || !constraint.target.is_finite()
                || constraint.normal.iter().any(|v| !v.is_finite())
            {
                continue;
            }
            let norm = squared_norm(constraint.normal).sqrt();
            if norm <= NORMALIZATION_FLOOR {
                continue;
            }
            rows.push(NormalizedRow {
                orig_normal: constraint.normal,
                orig_target: constraint.target,
                unit_normal: constraint.normal.iter().map(|&v| v / norm).collect(),
                norm_target: constraint.target / norm,
            });
        }

        let m = rows.len();
        if m == 0 {
            let raw_norm = squared_norm(&prior_clean).sqrt();
            let unit = if raw_norm > ZERO_EPS {
                to_unit_f32(&prior_clean)
            } else {
                None
            };
            return LinearInverseResult {
                raw: prior_clean,
                unit,
                raw_norm,
                parallel_norm: 0.0,
                infeasible_on_sphere: false,
                constraint_residual: 0.0,
                effective_rank: 0,
            };
        }

        // Form symmetric m x m Gram matrix G = W_hat W_hat^T and eigendecompose.
        let gram = DMatrix::from_fn(m, m, |i, j| dot(&rows[i].unit_normal, &rows[j].unit_normal));
        let eig = gram.symmetric_eigen();
        let max_eig = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
        let eig_tol = (1e-9 * max_eig).max(NORMALIZATION_FLOOR);

        let mut effective_rank = 0usize;
        let mut min_pos_eig = f64::INFINITY;
        for &lambda in eig.eigenvalues.iter() {
            if lambda > eig_tol {
                effective_rank += 1;
                min_pos_eig = min_pos_eig.min(lambda);
            }
        }
        let cond = if effective_rank > 0 && min_pos_eig > 0.0 {
            max_eig / min_pos_eig
        } else {
            f64::INFINITY
        };
        let rho = if ridge.is_finite() && ridge > 0.0 && cond > CONDITION_DAMP_THRESHOLD {
            ridge
        } else {
            0.0
        };

        // Helper: apply G^+ with optional ridge damping to a vector in R^m.
        let apply_gram_pinv = |rhs: &[f64], damping: f64| -> Vec<f64> {
            let mut alpha = vec![0.0; m];
            for k in 0..m {
                let lambda = eig.eigenvalues[k];
                if lambda <= eig_tol {
                    continue;
                }
                let q = eig.eigenvectors.column(k);
                let coeff: f64 = q.iter().zip(rhs.iter()).map(|(&qi, &ri)| qi * ri).sum();
                let scaled = coeff / (lambda + damping);
                for (a, &qi) in alpha.iter_mut().zip(q.iter()) {
                    *a += scaled * qi;
                }
            }
            alpha
        };

        // Minimum-norm row-space solution v_parallel = W_hat^T G_rho^+ b_hat.
        let b_hat: Vec<f64> = rows.iter().map(|r| r.norm_target).collect();
        let alpha_parallel = apply_gram_pinv(&b_hat, rho);
        let mut v_parallel = vec![0.0; dim];
        for (row, &a) in rows.iter().zip(alpha_parallel.iter()) {
            for (dst, &w) in v_parallel.iter_mut().zip(row.unit_normal.iter()) {
                *dst += a * w;
            }
        }

        // Exact nullspace component v_perp = (I - W_hat^T G^+ W_hat) prior.
        let w_prior: Vec<f64> = rows
            .iter()
            .map(|r| dot(&r.unit_normal, &prior_clean))
            .collect();
        let alpha_prior = apply_gram_pinv(&w_prior, 0.0);
        let mut v_perp = prior_clean.clone();
        for (row, &a) in rows.iter().zip(alpha_prior.iter()) {
            for (dst, &w) in v_perp.iter_mut().zip(row.unit_normal.iter()) {
                *dst -= a * w;
            }
        }

        let raw: Vec<f64> = v_parallel
            .iter()
            .zip(v_perp.iter())
            .map(|(&p, &q)| p + q)
            .collect();
        let raw_norm = squared_norm(&raw).sqrt();
        let parallel_norm = squared_norm(&v_parallel).sqrt();
        let perp_norm = squared_norm(&v_perp).sqrt();

        let constraint_residual = rows
            .iter()
            .map(|r| {
                let diff = dot(r.orig_normal, &raw) - r.orig_target;
                diff * diff
            })
            .sum::<f64>()
            .sqrt();

        // Exact sphere-constrained projection onto S^{d-1}.
        let (infeasible_on_sphere, unit_f64) = if parallel_norm > 1.0 + FEASIBILITY_EPS {
            (true, Some(scale_vec(&v_parallel, 1.0 / parallel_norm)))
        } else {
            let rem_sq = (1.0 - parallel_norm * parallel_norm).max(0.0);
            if rem_sq <= 1e-18 {
                let vec =
                    (parallel_norm > ZERO_EPS).then(|| scale_vec(&v_parallel, 1.0 / parallel_norm));
                (false, vec)
            } else if perp_norm > ZERO_EPS {
                let scale_perp = rem_sq.sqrt() / perp_norm;
                let combined: Vec<f64> = v_parallel
                    .iter()
                    .zip(v_perp.iter())
                    .map(|(&p, &q)| p + scale_perp * q)
                    .collect();
                (false, Some(combined))
            } else if effective_rank < dim {
                // Prior lies entirely in row(W); choose a deterministic unit vector in ker(W).
                let mut null_unit = None;
                for basis_idx in 0..dim {
                    let w_basis: Vec<f64> = rows.iter().map(|r| r.unit_normal[basis_idx]).collect();
                    let alpha_basis = apply_gram_pinv(&w_basis, 0.0);
                    let mut candidate = vec![0.0; dim];
                    candidate[basis_idx] = 1.0;
                    for (row, &a) in rows.iter().zip(alpha_basis.iter()) {
                        for (dst, &w) in candidate.iter_mut().zip(row.unit_normal.iter()) {
                            *dst -= a * w;
                        }
                    }
                    let c_norm = squared_norm(&candidate).sqrt();
                    if c_norm > 1e-6 {
                        null_unit = Some(scale_vec(&candidate, 1.0 / c_norm));
                        break;
                    }
                }
                match null_unit {
                    Some(u_perp) => {
                        let scale_perp = rem_sq.sqrt();
                        let combined: Vec<f64> = v_parallel
                            .iter()
                            .zip(u_perp.iter())
                            .map(|(&p, &u)| p + scale_perp * u)
                            .collect();
                        (false, Some(combined))
                    }
                    None => (
                        (parallel_norm - 1.0).abs() > FEASIBILITY_EPS,
                        (parallel_norm > ZERO_EPS)
                            .then(|| scale_vec(&v_parallel, 1.0 / parallel_norm)),
                    ),
                }
            } else {
                // Full rank (effective_rank == dim) with ||v_parallel|| < 1: no nullspace to reach S^{d-1}.
                (
                    (parallel_norm - 1.0).abs() > FEASIBILITY_EPS,
                    (parallel_norm > ZERO_EPS).then(|| scale_vec(&v_parallel, 1.0 / parallel_norm)),
                )
            }
        };

        let unit = unit_f64.and_then(|v| to_unit_f32(&v));

        LinearInverseResult {
            raw,
            unit,
            raw_norm,
            parallel_norm,
            infeasible_on_sphere,
            constraint_residual,
            effective_rank,
        }
    }

    fn validate_shape(&self) -> Result<(), PcaError> {
        let dim = self.layout_space_id.dim;
        let retained = self.rank.min(MAX_COMPONENTS);
        if dim == 0
            || self.rank > dim
            || self.mean.len() != dim
            || self.components.len() != dim
            || self.components.iter().any(|row| row.len() != retained)
            || self.singular_values.len() != retained
            || self.explained_variance_ratio.len() != retained
        {
            return Err(PcaError::InvalidFrameShape);
        }
        Ok(())
    }

    fn validate_axes(&self, axes: [usize; 3]) -> Result<(), PcaError> {
        let retained = self.rank.min(MAX_COMPONENTS);
        if axes != DEFAULT_AXES {
            if let Some(index) = axes.into_iter().find(|&index| index >= retained) {
                return Err(PcaError::UnavailableComponent { index, retained });
            }
        }
        Ok(())
    }

    fn center<T: Copy + Into<f64>>(&self, vector: &[T]) -> Result<Vec<f64>, PcaError> {
        let mut centered = normalize(vector, self.layout_space_id.dim)?;
        for (value, mean) in centered.iter_mut().zip(&self.mean) {
            *value -= mean;
        }
        Ok(centered)
    }

    fn transform<T: Copy + Into<f64>>(
        &self,
        vector: &[T],
        axes: [usize; 3],
    ) -> Result<[f64; 3], PcaError> {
        let centered = self.center(vector)?;
        Ok(self.scores(&centered, axes).map(|value| value * self.scale))
    }

    fn scores(&self, centered: &[f64], axes: [usize; 3]) -> [f64; 3] {
        let retained = self.rank.min(MAX_COMPONENTS);
        axes.map(|axis| {
            if axis >= retained {
                return 0.0;
            }
            self.components
                .iter()
                .zip(centered)
                .map(|(row, value)| row[axis] * value)
                .sum()
        })
    }

    fn relative_residual(&self, centered: &[f64], scores: [f64; 3]) -> f64 {
        let retained = self.rank.min(DEFAULT_AXES.len());
        let residual = self
            .components
            .iter()
            .zip(centered)
            .map(|(row, value)| {
                let reconstructed: f64 = row
                    .iter()
                    .zip(scores)
                    .take(retained)
                    .map(|(component, score)| component * score)
                    .sum();
                (value - reconstructed).powi(2)
            })
            .sum::<f64>();
        residual / squared_norm(centered).max(NORMALIZATION_FLOOR)
    }
}

/// Hyndman–Fan Type 7 quantile. Returns `None` for empty or invalid inputs.
pub fn quantile_type7(values: &[f64], probability: f64) -> Option<f64> {
    if values.is_empty()
        || !(0.0..=1.0).contains(&probability)
        || values.iter().any(|value| !value.is_finite())
    {
        return None;
    }

    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let index = (sorted.len() - 1) as f64 * probability;
    let lower = index.floor() as usize;
    let upper = index.ceil() as usize;
    let fraction = index.fract();
    Some((1.0 - fraction) * sorted[lower] + fraction * sorted[upper])
}

fn normalize<T: Copy + Into<f64>>(vector: &[T], dim: usize) -> Result<Vec<f64>, PcaError> {
    if vector.len() != dim {
        return Err(PcaError::DimensionMismatch {
            expected: dim,
            actual: vector.len(),
        });
    }
    let values = || vector.iter().copied().map(Into::into);
    if values().any(|value| !value.is_finite()) {
        return Err(PcaError::NonFiniteVector);
    }
    let largest = values().map(f64::abs).fold(0.0, f64::max);
    if largest == 0.0 {
        return Ok(vec![0.0; dim]);
    }

    // Scaling before squaring keeps the norm usable for all finite inputs.
    let scaled_norm = values()
        .map(|value| (value / largest).powi(2))
        .sum::<f64>()
        .sqrt();
    if largest < NORMALIZATION_FLOOR / scaled_norm {
        return Ok(values().map(|value| value / NORMALIZATION_FLOOR).collect());
    }
    Ok(values()
        .map(|value| (value / largest) / scaled_norm)
        .collect())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn scale_vec(v: &[f64], factor: f64) -> Vec<f64> {
    v.iter().map(|&x| x * factor).collect()
}

fn to_unit_f32(v: &[f64]) -> Option<Vec<f32>> {
    let norm = squared_norm(v).sqrt();
    if !norm.is_finite() || norm <= NORMALIZATION_FLOOR {
        return None;
    }
    let out: Vec<f32> = v.iter().map(|&x| (x / norm) as f32).collect();
    out.iter().all(|x| x.is_finite()).then_some(out)
}

fn squared_norm(values: &[f64]) -> f64 {
    values.iter().map(|value| value * value).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout_space(dim: usize) -> LayoutSpaceId {
        LayoutSpaceId {
            model_id: "test-space".into(),
            dim,
        }
    }

    #[test]
    fn validates_inputs_and_axis_selection() {
        assert_eq!(
            PcaFrame::fit(layout_space(2), &[] as &[[f64; 2]]),
            Err(PcaError::EmptyCohort)
        );
        assert_eq!(
            PcaFrame::fit(layout_space(0), &[[]]),
            Err(PcaError::ZeroDimension)
        );
        assert_eq!(
            PcaFrame::fit(layout_space(2), &[[1.0]]),
            Err(PcaError::DimensionMismatch {
                expected: 2,
                actual: 1
            }),
        );
        assert_eq!(
            PcaFrame::fit(layout_space(2), &[[1.0, f64::NAN]]),
            Err(PcaError::NonFiniteVector),
        );

        let frame = PcaFrame::fit(layout_space(2), &[[1.0, 0.0], [-1.0, 0.0]]).unwrap();
        assert_eq!(frame.transform_3d(&[1.0, 0.0]).unwrap(), [12.0, 0.0, 0.0]);
        assert_eq!(
            frame.transform_selected_axes(&[1.0, 0.0], [1, 0, 0]),
            Err(PcaError::UnavailableComponent {
                index: 1,
                retained: 1
            }),
        );
        assert_eq!(
            frame.transform_3d(&[1.0, f64::INFINITY]),
            Err(PcaError::NonFiniteVector),
        );
        assert_eq!(
            frame.residual_energy(&[] as &[[f64; 2]]),
            Err(PcaError::EmptyCohort)
        );
    }

    #[test]
    fn recommends_refit_on_relative_loss_of_captured_variance() {
        // Fifteen directions of equal weight, of which the default axes span
        // three, give the high baseline that natural embeddings show.
        let signed = |axes: std::ops::Range<usize>| -> Vec<Vec<f64>> {
            axes.flat_map(|axis| {
                [1.0, -1.0].map(|sign| {
                    let mut row = vec![0.0; 24];
                    row[axis] = sign;
                    row
                })
            })
            .collect()
        };
        let fitted = signed(0..15);
        let frame = PcaFrame::fit(layout_space(24), &fitted).unwrap();
        assert!((frame.fit_baseline_residual - 0.80).abs() < 1e-9);
        assert!(!frame.refit_recommended(frame.residual_energy(&fitted).unwrap()));

        let shifted = frame.residual_energy(&signed(15..24)).unwrap();
        assert!((shifted - 1.0).abs() < 1e-9);
        assert!(frame.refit_recommended(shifted));

        // Captured variance was 0.20, so the limit is a residual of 0.85.
        assert!(!frame.refit_recommended(0.849));
        assert!(frame.refit_recommended(0.851));
        // A partial shift stays well below baseline + 0.15 and still counts.
        let mixed: Vec<_> = fitted.iter().cloned().chain(signed(15..24)).collect();
        let mixed = frame.residual_energy(&mixed).unwrap();
        assert!(mixed < frame.fit_baseline_residual + 0.15);
        assert!(frame.refit_recommended(mixed));

        let nothing_captured = PcaFrame {
            fit_baseline_residual: 1.0,
            ..frame
        };
        assert!(!nothing_captured.refit_recommended(1.0));
    }

    #[test]
    fn computes_finite_normalization_at_large_and_small_magnitudes() {
        let frame = PcaFrame::fit(layout_space(2), &[[1.0, 1.0], [-1.0, -1.0]]).unwrap();
        let unit = frame.transform_3d(&[1.0, 1.0]).unwrap();
        assert_eq!(frame.transform_3d(&[f64::MAX, f64::MAX]).unwrap(), unit);

        let tiny = frame.transform_3d(&[1e-13, 1e-13]).unwrap();
        assert!((tiny[0] - (0.1 * 2.0_f64.sqrt() * unit[0])).abs() < 1e-12);
    }

    #[test]
    fn keeps_scale_at_one_for_a_nonzero_rank_with_small_quantile() {
        let mut vectors = [[0.0]; 50];
        vectors[0] = [1.0];
        vectors[1] = [-1.0];
        let frame = PcaFrame::fit(layout_space(1), &vectors).unwrap();
        assert_eq!(frame.rank, 1);
        assert_eq!(frame.scale, 1.0);
    }

    #[test]
    fn quantile_supports_singletons_and_endpoints() {
        assert_eq!(quantile_type7(&[5.0], 0.95), Some(5.0));
        assert_eq!(quantile_type7(&[9.0, 1.0], 0.0), Some(1.0));
        assert_eq!(quantile_type7(&[9.0, 1.0], 1.0), Some(9.0));
        assert_eq!(quantile_type7(&[], 0.95), None);
        assert_eq!(quantile_type7(&[1.0, f64::INFINITY], 0.95), None);
        assert_eq!(quantile_type7(&[1.0], f64::NAN), None);
    }

    #[test]
    fn inverse_transform_3d_round_trips_on_unit_sphere() {
        // 8-D embeddings spread around a non-zero mean so ||mean|| < 1.
        let mut cohort = Vec::new();
        for i in 0..32usize {
            let t = i as f64 * 0.37;
            let raw = [
                1.2 + 0.5 * t.cos(),
                0.8 + 0.4 * (1.7 * t).sin(),
                0.4 + 0.3 * (2.3 * t).cos(),
                0.9 + 0.15 * (0.9 * t).sin(),
                0.3 + 0.1 * (3.1 * t).cos(),
                -0.2 + 0.1 * (1.3 * t).sin(),
                0.5,
                -0.1,
            ];
            let norm = squared_norm(&raw).sqrt();
            cohort.push(raw.map(|v| v / norm));
        }
        let frame = PcaFrame::fit(layout_space(8), &cohort).unwrap();
        assert!(squared_norm(&frame.mean).sqrt() < 0.99);

        for sample in cohort.iter().step_by(4) {
            let cube = frame.transform_3d(sample).unwrap();
            let cube_f32 = [cube[0] as f32, cube[1] as f32, cube[2] as f32];
            let inv = frame.inverse_transform_3d(cube_f32).unwrap();
            assert!(!inv.infeasible_on_sphere);
            assert_eq!(inv.effective_rank, 3);
            assert!(inv.constraint_residual < 1e-10);

            let unit_f32 = inv.unit.expect("feasible inverse returns unit vector");
            let unit_f64: Vec<f64> = unit_f32.iter().map(|&x| f64::from(x)).collect();
            let unit_norm = squared_norm(&unit_f64).sqrt();
            assert!((unit_norm - 1.0).abs() < 1e-5, "unit norm {unit_norm}");

            let reprojected = frame.transform_3d(&unit_f64).unwrap();
            for axis in 0..3 {
                assert!(
                    (reprojected[axis] - cube[axis]).abs() < 1e-4,
                    "axis {axis}: got {} expected {}",
                    reprojected[axis],
                    cube[axis]
                );
            }
        }
    }

    #[test]
    fn solve_linear_constraints_handles_non_orthogonal_mixed_scale_axes() {
        // Non-orthogonal normals with vastly different magnitudes (0.05 vs 10.0).
        let w0 = [0.05, 0.0, 0.0, 0.0, 0.0, 0.0];
        let w1 = [6.0, 8.0, 0.0, 0.0, 0.0, 0.0]; // 36.87 degrees from w0, norm 10
        let w2 = [0.0, 0.5, 0.5, 0.0, 0.0, 0.0];
        let true_v = [0.3_f64, 0.4, 0.2, 0.5, 0.4, 0.547_722_557_5];
        let true_norm = squared_norm(&true_v).sqrt();
        let true_unit: Vec<f64> = true_v.iter().map(|&x| x / true_norm).collect();

        let b0 = dot(&w0, &true_unit);
        let b1 = dot(&w1, &true_unit);
        let b2 = dot(&w2, &true_unit);
        let prior = [0.1, 0.1, 0.1, 0.4, 0.2, 0.3];

        let res = PcaFrame::solve_linear_constraints(
            &prior,
            &[
                LinearConstraint {
                    normal: &w0,
                    target: b0,
                },
                LinearConstraint {
                    normal: &w1,
                    target: b1,
                },
                LinearConstraint {
                    normal: &w2,
                    target: b2,
                },
            ],
            1e-4,
        );
        assert!(!res.infeasible_on_sphere);
        assert_eq!(res.effective_rank, 3);
        let unit: Vec<f64> = res.unit.unwrap().into_iter().map(f64::from).collect();
        assert!((squared_norm(&unit).sqrt() - 1.0).abs() < 1e-5);
        assert!((dot(&w0, &unit) - b0).abs() < 1e-5);
        assert!((dot(&w1, &unit) - b1).abs() < 1e-4);
        assert!((dot(&w2, &unit) - b2).abs() < 1e-5);
    }

    #[test]
    fn solve_linear_constraints_handles_duplicate_pcs_and_infeasibility() {
        let e0 = [1.0, 0.0, 0.0, 0.0];
        let prior = [0.0, 0.0, 0.6, 0.4];

        // Duplicate identical axis with consistent targets.
        let dup_same = PcaFrame::solve_linear_constraints(
            &prior,
            &[
                LinearConstraint {
                    normal: &e0,
                    target: 0.5,
                },
                LinearConstraint {
                    normal: &e0,
                    target: 0.5,
                },
            ],
            0.0,
        );
        assert_eq!(dup_same.effective_rank, 1);
        assert!(!dup_same.infeasible_on_sphere);
        assert!(dup_same.constraint_residual < 1e-12);
        let u = dup_same.unit.unwrap();
        assert!((f64::from(u[0]) - 0.5).abs() < 1e-5);

        // Duplicate axis with conflicting targets -> least-squares midpoint 0.3.
        let dup_conflict = PcaFrame::solve_linear_constraints(
            &prior,
            &[
                LinearConstraint {
                    normal: &e0,
                    target: 0.2,
                },
                LinearConstraint {
                    normal: &e0,
                    target: 0.4,
                },
            ],
            0.0,
        );
        assert_eq!(dup_conflict.effective_rank, 1);
        assert!(dup_conflict.constraint_residual > 0.1);
        assert!((dup_conflict.raw[0] - 0.3).abs() < 1e-9);

        // Infeasible target outside S^{d-1} (||v_parallel|| = 1.5 > 1.0).
        let infeasible = PcaFrame::solve_linear_constraints(
            &prior,
            &[LinearConstraint {
                normal: &e0,
                target: 1.5,
            }],
            0.0,
        );
        assert!(infeasible.infeasible_on_sphere);
        assert!((infeasible.parallel_norm - 1.5).abs() < 1e-9);
        let u_inf = infeasible.unit.unwrap();
        assert!((u_inf[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn solve_linear_constraints_preserves_local_knn_vs_cohort_mean_prior_and_degenerate_fallback() {
        let e0 = [1.0, 0.0, 0.0, 0.0, 0.0];
        let cohort_mean = [0.1, 0.6, 0.0, 0.0, 0.0];
        let local_knn = [0.1, 0.0, 0.0, 0.6, 0.4];
        let constraint = [LinearConstraint {
            normal: &e0,
            target: 0.5,
        }];

        let from_mean = PcaFrame::solve_linear_constraints(&cohort_mean, &constraint, 0.0);
        let from_knn = PcaFrame::solve_linear_constraints(&local_knn, &constraint, 0.0);
        let u_mean: Vec<f64> = from_mean.unit.unwrap().into_iter().map(f64::from).collect();
        let u_knn: Vec<f64> = from_knn.unit.unwrap().into_iter().map(f64::from).collect();

        // Both satisfy exact x = 0.5 on the unit sphere.
        assert!((u_mean[0] - 0.5).abs() < 1e-5);
        assert!((u_knn[0] - 0.5).abs() < 1e-5);
        // Each maximizes alignment with its own nullspace prior.
        assert!(dot(&u_knn, &local_knn) > dot(&u_mean, &local_knn));
        assert!(dot(&u_mean, &cohort_mean) > dot(&u_knn, &cohort_mean));

        // Zero prior + zero constraints -> unit = None (triggers caller kNN fallback).
        let empty = PcaFrame::solve_linear_constraints(&[0.0; 4], &[], 0.0);
        assert_eq!(empty.effective_rank, 0);
        assert!(empty.unit.is_none());

        // Zero prior + valid underdetermined constraint -> deterministic nullspace unit vector.
        let zero_prior = PcaFrame::solve_linear_constraints(
            &[0.0; 4],
            &[LinearConstraint {
                normal: &[1.0, 0.0, 0.0, 0.0],
                target: 0.6,
            }],
            0.0,
        );
        assert!(!zero_prior.infeasible_on_sphere);
        let uz: Vec<f64> = zero_prior
            .unit
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect();
        assert!((squared_norm(&uz).sqrt() - 1.0).abs() < 1e-5);
        assert!((uz[0] - 0.6).abs() < 1e-5);
    }
}
