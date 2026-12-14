//! Cross-modal vector alignment and per-modality scalar calibration.
//!
//! Multimodal vision-language encoders (such as Qwen3-VL) embed videos, audio,
//! and documents in cones offset from images. Aligning minority modalities'
//! mean and RMS spread to the dominant modality removes that offset so videos
//! and images interleave by content rather than media type.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::layout::{is_outgrown, AxisCalibration, Cohort};
use crate::store::{MediaKind, Vector};

/// Item counts grouped by canonical media kind.
pub(crate) type KindCounts = BTreeMap<MediaKind, usize>;

/// Minority modality count floor below which mean shift stays at zero.
pub(crate) const MODALITY_ALIGN_MEAN_FLOOR: usize = 2;
/// Shrinkage denominator for modality mean shift (smooth ramp without a cliff).
pub(crate) const MODALITY_ALIGN_MEAN_SHRINKAGE: f64 = 4.0;
/// Minority modality count floor below which spread scaling stays at 1.0.
pub(crate) const MODALITY_ALIGN_SCALE_FLOOR: usize = 4;
/// Shrinkage denominator for modality RMS spread scaling.
pub(crate) const MODALITY_ALIGN_SCALE_SHRINKAGE: f64 = 12.0;
/// Lower/upper bounds for spread rescaling so a tight dominant burst cannot
/// collapse a diverse minority kind.
pub(crate) const MODALITY_ALIGN_SCALE_MIN: f64 = 0.5;
pub(crate) const MODALITY_ALIGN_SCALE_MAX: f64 = 2.0;

/// Returns whether a cohort contains at least two distinct media kinds.
pub(crate) fn has_mixed_modalities(cohort: &Cohort, kinds: &BTreeMap<u64, MediaKind>) -> bool {
    let mut first = None;
    for (id, _) in cohort {
        let kind = kinds.get(id).copied().unwrap_or(MediaKind::Image);
        match first {
            None => first = Some(kind),
            Some(prev) if prev != kind => return true,
            Some(_) => {}
        }
    }
    false
}

/// Counts items in `cohort` grouped by `MediaKind`.
pub(crate) fn kind_counts(cohort: &Cohort, kinds: &BTreeMap<u64, MediaKind>) -> KindCounts {
    let mut counts = KindCounts::new();
    for (id, _) in cohort {
        let kind = kinds.get(id).copied().unwrap_or(MediaKind::Image);
        *counts.entry(kind).or_insert(0) += 1;
    }
    counts
}

fn dominant_kind(counts: &KindCounts) -> Option<MediaKind> {
    counts
        .iter()
        .min_by(|(ka, &ca), (kb, &cb)| {
            cb.cmp(&ca)
                .then_with(|| ka.canonical_name().cmp(kb.canonical_name()))
        })
        .map(|(&kind, _)| kind)
}

/// Returns whether any previously non-dominant media kind in a growing mixed
/// cohort has newly crossed the modality-alignment floor or outgrown its fitted
/// count. Requires total cohort growth so alternating filtered views never
/// refit each other, and skips the fitted reference kind so near-equal counts
/// cannot flip-flop on every addition.
pub(crate) fn is_modality_outgrown(
    fitted_counts: &KindCounts,
    fitted_complete: bool,
    current_counts: &KindCounts,
    current_complete: bool,
) -> bool {
    if current_counts.len() <= 1 {
        return false;
    }
    let fitted_total: usize = fitted_counts.values().sum();
    let current_total: usize = current_counts.values().sum();
    if current_total <= fitted_total {
        return false;
    }
    let fitted_ref = dominant_kind(fitted_counts);
    for (&kind, &current) in current_counts {
        if Some(kind) == fitted_ref {
            continue;
        }
        let fitted = fitted_counts.get(&kind).copied().unwrap_or(0);
        if current <= fitted {
            continue;
        }
        if fitted <= MODALITY_ALIGN_MEAN_FLOOR {
            if current > MODALITY_ALIGN_MEAN_FLOOR {
                return true;
            }
        } else if is_outgrown(fitted, fitted_complete, current, current_complete) {
            return true;
        }
    }
    false
}

/// Frozen per-kind mean/spread shift toward the reference modality.
#[derive(Clone, Debug)]
#[cfg_attr(unix, derive(serde::Serialize, serde::Deserialize))]
struct KindTransform {
    mu_k: Vec<f64>,
    mean_shrink: f64,
    scale: f64,
}

/// Frozen cross-modal vector alignment fitted once on a cohort and reused across
/// additions, filters, and out-of-sample placement so immutable items never drift.
#[derive(Clone, Debug)]
#[cfg_attr(unix, derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct ModalityAligner {
    dim: usize,
    ref_kind: MediaKind,
    mu_ref: Vec<f64>,
    transforms: BTreeMap<MediaKind, KindTransform>,
}

impl ModalityAligner {
    #[cfg(unix)]
    pub(crate) fn valid_for(&self, dim: usize) -> bool {
        let valid = |v: &[f64]| v.len() == dim && v.iter().all(|x| x.is_finite() && x.abs() <= 1.);
        self.dim == dim
            && valid(&self.mu_ref)
            && self.transforms.iter().all(|(kind, t)| {
                *kind != self.ref_kind
                    && valid(&t.mu_k)
                    && (0.0..=1.).contains(&t.mean_shrink)
                    && (MODALITY_ALIGN_SCALE_MIN..=MODALITY_ALIGN_SCALE_MAX).contains(&t.scale)
            })
    }

    /// Fits a frozen alignment transform from `(item_id, raw_vector)` pairs and
    /// their media kinds, matching `media-index`'s `align_modality_vectors`.
    /// Returns `None` when the cohort is single-modality or no minority kind
    /// exceeds `MODALITY_ALIGN_MEAN_FLOOR`.
    pub fn fit(cohort: &Cohort, kinds: &BTreeMap<u64, MediaKind>) -> Option<Self> {
        let items: Vec<(&Arc<Vector>, MediaKind)> = cohort
            .iter()
            .map(|(id, vec)| (vec, kinds.get(id).copied().unwrap_or(MediaKind::Image)))
            .collect();
        Self::fit_slice(&items)
    }

    /// Fits a frozen alignment transform directly from `(raw_vector, kind)` pairs.
    pub fn fit_slice(items: &[(&Arc<Vector>, MediaKind)]) -> Option<Self> {
        if items.is_empty() {
            return None;
        }
        // Group all items by kind (including zero vectors) so reference kind
        // selection matches `media-index`'s `np.unique(kinds, return_counts=True)`.
        let mut by_kind: BTreeMap<MediaKind, Vec<usize>> = BTreeMap::new();
        for (idx, &(_, kind)) in items.iter().enumerate() {
            by_kind.entry(kind).or_default().push(idx);
        }
        if by_kind.len() <= 1 {
            return None;
        }
        // Largest group wins; ties break deterministically by canonical kind name.
        let (&ref_kind, ref_indices) = by_kind.iter().min_by(|(ka, ia), (kb, ib)| {
            ib.len()
                .cmp(&ia.len())
                .then_with(|| ka.canonical_name().cmp(kb.canonical_name()))
        })?;
        let dim = items[0].0.values.len();
        let (mu_ref, rms_ref) = mean_and_rms(items, ref_indices, dim)?;

        let mut transforms = BTreeMap::new();
        for (&kind, indices) in &by_kind {
            if kind == ref_kind {
                continue;
            }
            let nonzero: Vec<usize> = indices
                .iter()
                .copied()
                .filter(|&i| !items[i].0.is_zero())
                .collect();
            let n_k = nonzero.len();
            if n_k <= MODALITY_ALIGN_MEAN_FLOOR {
                continue;
            }
            let Some((mu_k, rms_k)) = mean_and_rms(items, &nonzero, dim) else {
                continue;
            };
            let mean_shrink = (n_k - MODALITY_ALIGN_MEAN_FLOOR) as f64
                / (n_k as f64 + MODALITY_ALIGN_MEAN_SHRINKAGE);
            let scale_shrink = if n_k > MODALITY_ALIGN_SCALE_FLOOR {
                (n_k - MODALITY_ALIGN_SCALE_FLOOR) as f64
                    / (n_k as f64 + MODALITY_ALIGN_SCALE_SHRINKAGE)
            } else {
                0.0
            };
            let scale = if scale_shrink > 0.0 && rms_k > 1e-6 && rms_ref > 1e-6 {
                (rms_ref / rms_k)
                    .clamp(MODALITY_ALIGN_SCALE_MIN, MODALITY_ALIGN_SCALE_MAX)
                    .powf(scale_shrink)
            } else {
                1.0
            };
            transforms.insert(
                kind,
                KindTransform {
                    mu_k,
                    mean_shrink,
                    scale,
                },
            );
        }
        if transforms.is_empty() {
            return None;
        }
        Some(Self {
            dim,
            ref_kind,
            mu_ref,
            transforms,
        })
    }

    /// Applies the frozen alignment to a single raw vector. Vectors of the
    /// reference modality, zero vectors, or kinds without a transform are
    /// returned untouched (preserving `Arc` identity).
    pub fn apply_vector(&self, orig: &Arc<Vector>, kind: MediaKind) -> Arc<Vector> {
        if kind == self.ref_kind || orig.is_zero() || orig.values.len() != self.dim {
            return Arc::clone(orig);
        }
        let Some(tr) = self.transforms.get(&kind) else {
            return Arc::clone(orig);
        };
        let mut shifted = Vec::with_capacity(self.dim);
        let mut norm_sq = 0.0_f64;
        for d in 0..self.dim {
            let x = f64::from(orig.values[d]);
            let v = self.mu_ref[d]
                + (1.0 - tr.mean_shrink) * (tr.mu_k[d] - self.mu_ref[d])
                + (x - tr.mu_k[d]) * tr.scale;
            norm_sq += v * v;
            shifted.push(v);
        }
        if norm_sq.is_finite() && norm_sq > 1e-24 {
            let inv = norm_sq.sqrt().recip();
            let values: Vec<f32> = shifted.into_iter().map(|v| (v * inv) as f32).collect();
            #[cfg(unix)]
            let sha256 = orig.sha256.clone();
            #[cfg(not(unix))]
            let sha256 = None;
            if let Ok(vec) = Vector::normalized(orig.space.clone(), values, sha256) {
                return Arc::new(vec);
            }
        }
        Arc::clone(orig)
    }

    /// Applies the frozen alignment to every item in `cohort`.
    pub fn apply_cohort(
        &self,
        cohort: &[(u64, Arc<Vector>)],
        kinds: &BTreeMap<u64, MediaKind>,
    ) -> Cohort {
        cohort
            .iter()
            .map(|(id, vector)| {
                let kind = kinds.get(id).copied().unwrap_or(MediaKind::Image);
                (*id, self.apply_vector(vector, kind))
            })
            .collect()
    }
}

/// Aligns minority media modalities' mean and RMS spread to the dominant
/// modality using smooth shrinkage and bounded spread rescaling, matching
/// `media-index`'s `align_modality_vectors`. Single-modality cohorts are
/// returned unchanged.
#[cfg(test)]
pub(crate) fn align_modality_cohort(cohort: &Cohort, kinds: &BTreeMap<u64, MediaKind>) -> Cohort {
    ModalityAligner::fit(cohort, kinds).map_or_else(
        || cohort.clone(),
        |aligner| aligner.apply_cohort(cohort, kinds),
    )
}

fn mean_and_rms(
    items: &[(&Arc<Vector>, MediaKind)],
    indices: &[usize],
    dim: usize,
) -> Option<(Vec<f64>, f64)> {
    let mut mu = vec![0.0_f64; dim];
    let mut count = 0usize;
    for &idx in indices {
        let v = items[idx].0;
        if v.is_zero() || v.values.len() != dim {
            continue;
        }
        for (dst, &val) in mu.iter_mut().zip(&v.values) {
            *dst += f64::from(val);
        }
        count += 1;
    }
    if count == 0 {
        return None;
    }
    let inv = 1.0 / count as f64;
    for dst in &mut mu {
        *dst *= inv;
    }
    let mut sum_sq = 0.0_f64;
    for &idx in indices {
        let v = items[idx].0;
        if v.is_zero() || v.values.len() != dim {
            continue;
        }
        for (d, &val) in v.values.iter().enumerate() {
            let diff = f64::from(val) - mu[d];
            sum_sq += diff * diff;
        }
    }
    Some((mu, (sum_sq * inv).sqrt()))
}

/// Per-modality calibration for scalar axes (such as daemon `score_texts`
/// single-pole scores where the daemon scored raw file vectors).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ModalityCalibration {
    pub global: AxisCalibration,
    pub per_kind: BTreeMap<MediaKind, AxisCalibration>,
}

impl ModalityCalibration {
    pub fn from_global(global: AxisCalibration) -> Self {
        Self {
            global,
            per_kind: BTreeMap::new(),
        }
    }

    /// Calibrates raw scalar values grouped by `MediaKind`, shrinking minority
    /// kinds' mean and extent toward the dominant kind. Reduces identically to
    /// `AxisCalibration::centered` when only one kind is present.
    pub fn centered(samples: &[(MediaKind, f64)]) -> Self {
        let all: Vec<f64> = samples.iter().map(|(_, v)| *v).collect();
        let global = AxisCalibration::centered(&all);
        if samples.is_empty() {
            return Self::from_global(global);
        }
        let mut by_kind: BTreeMap<MediaKind, Vec<f64>> = BTreeMap::new();
        for &(kind, value) in samples {
            by_kind.entry(kind).or_default().push(value);
        }
        if by_kind.len() <= 1 {
            return Self::from_global(global);
        }
        let Some((&ref_kind, ref_values)) = by_kind.iter().min_by(|(ka, va), (kb, vb)| {
            vb.len()
                .cmp(&va.len())
                .then_with(|| ka.canonical_name().cmp(kb.canonical_name()))
        }) else {
            return Self::from_global(global);
        };
        let has_eligible = by_kind
            .iter()
            .any(|(&kind, vals)| kind != ref_kind && vals.len() > MODALITY_ALIGN_MEAN_FLOOR);
        if !has_eligible {
            return Self::from_global(global);
        }

        let ref_cal = AxisCalibration::centered(ref_values);
        let mut per_kind = BTreeMap::new();
        per_kind.insert(ref_kind, ref_cal);
        for (&kind, vals) in &by_kind {
            if kind == ref_kind {
                continue;
            }
            let n_k = vals.len();
            if n_k <= MODALITY_ALIGN_MEAN_FLOOR {
                per_kind.insert(kind, ref_cal);
                continue;
            }
            let k_cal = AxisCalibration::centered(vals);
            let delta = k_cal.mean - ref_cal.mean;
            let df = (n_k - MODALITY_ALIGN_MEAN_FLOOR) as f64;
            let spread = k_cal.extent.max(ref_cal.extent) * 0.5;
            let se_sq = (spread * spread) / df;
            let delta_sq = delta * delta;
            let mean_shrink = if delta_sq + 2.0 * se_sq > 0.0 {
                delta_sq / (delta_sq + 2.0 * se_sq)
            } else {
                0.0
            };
            let scale_shrink = if n_k > MODALITY_ALIGN_SCALE_FLOOR {
                (n_k - MODALITY_ALIGN_SCALE_FLOOR) as f64
                    / (n_k as f64 + MODALITY_ALIGN_SCALE_SHRINKAGE)
            } else {
                0.0
            };
            let mean = ref_cal.mean + mean_shrink * delta;
            let extent = if scale_shrink > 0.0 && k_cal.extent > 0.0 && ref_cal.extent > 0.0 {
                let ratio = (k_cal.extent / ref_cal.extent)
                    .clamp(MODALITY_ALIGN_SCALE_MIN, MODALITY_ALIGN_SCALE_MAX);
                ref_cal.extent * ratio.powf(scale_shrink)
            } else {
                ref_cal.extent
            };
            per_kind.insert(kind, AxisCalibration { mean, extent });
        }
        Self {
            global: ref_cal,
            per_kind,
        }
    }

    pub fn for_kind(&self, kind: MediaKind) -> AxisCalibration {
        self.per_kind.get(&kind).copied().unwrap_or(self.global)
    }

    pub fn is_split(&self) -> bool {
        self.per_kind.len() > 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Space;

    fn make_vec(space: &Space, values: Vec<f32>) -> Arc<Vector> {
        Arc::new(Vector::normalized(space.clone(), values, None).unwrap())
    }

    #[test]
    fn align_modality_cohort_leaves_single_kind_and_small_minorities_untouched() {
        let space = Space {
            id: "test".into(),
            dim: 4,
        };
        let cohort: Cohort = (1..=20u64)
            .map(|id| (id, make_vec(&space, vec![1.0, id as f32 * 0.05, 0.0, 0.0])))
            .collect();
        let all_img: BTreeMap<_, _> = (1..=20u64).map(|id| (id, MediaKind::Image)).collect();
        let out = align_modality_cohort(&cohort, &all_img);
        for (a, b) in cohort.iter().zip(&out) {
            assert!(Arc::ptr_eq(&a.1, &b.1));
        }

        let mut few_vid = all_img;
        for id in 19..=20 {
            few_vid.insert(id, MediaKind::Video);
        }
        let out_few = align_modality_cohort(&cohort, &few_vid);
        for (a, b) in cohort.iter().zip(&out_few) {
            assert!(Arc::ptr_eq(&a.1, &b.1));
        }
    }

    #[test]
    fn frozen_aligner_keeps_existing_vectors_exact_under_cohort_changes() {
        let space = Space {
            id: "test".into(),
            dim: 8,
        };
        let mut cohort = Vec::new();
        let mut kinds = BTreeMap::new();
        for id in 1..=60u64 {
            let s = (id as f32 * 0.7).sin() * 0.25;
            let c = (id as f32 * 1.1).cos() * 0.25;
            cohort.push((
                id,
                make_vec(&space, vec![1.0, 0.0, s, c, 0.0, 0.0, 0.0, 0.0]),
            ));
            kinds.insert(id, MediaKind::Image);
        }
        for id in 61..=80u64 {
            let s = (id as f32 * 0.7).sin() * 0.08;
            let c = (id as f32 * 1.1).cos() * 0.08;
            cohort.push((
                id,
                make_vec(&space, vec![0.0, 1.0, s, c, 0.0, 0.0, 0.0, 0.0]),
            ));
            kinds.insert(id, MediaKind::Video);
        }
        let aligner = ModalityAligner::fit(&cohort, &kinds).expect("mixed aligner");
        let aligned = aligner.apply_cohort(&cohort, &kinds);
        let img_mean_x: f32 = aligned[..60].iter().map(|(_, v)| v.values[0]).sum::<f32>() / 60.0;
        let vid_mean_x: f32 = aligned[60..].iter().map(|(_, v)| v.values[0]).sum::<f32>() / 20.0;
        assert!(vid_mean_x > img_mean_x * 0.8);
        for (_, v) in &aligned[60..] {
            let norm: f32 = v.values.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-5);
        }

        // Adding new videos or hiding items yields identical aligned vectors for existing items.
        let subset = &cohort[..68];
        let aligned_subset = aligner.apply_cohort(subset, &kinds);
        for (a, b) in aligned[..68].iter().zip(&aligned_subset) {
            assert_eq!(a.1.values, b.1.values);
        }
    }

    #[test]
    fn modality_calibration_removes_additive_video_bias() {
        let mut samples = Vec::new();
        for i in 0..100 {
            samples.push((MediaKind::Image, 0.20 + 0.002 * (i as f64 - 50.0)));
        }
        for i in 0..20 {
            samples.push((MediaKind::Video, 0.47 + 0.005 * (i as f64 - 10.0)));
        }
        let cal = ModalityCalibration::centered(&samples);
        assert!(cal.is_split());
        let img_mid = cal.for_kind(MediaKind::Image).apply(0.20, 1.0);
        let vid_mid = cal.for_kind(MediaKind::Video).apply(0.47, 1.0);
        assert!(img_mid.abs() < 0.5);
        assert!((vid_mid - img_mid).abs() < 1.5);
    }

    #[test]
    fn modality_outgrown_tracks_minority_growth_without_triggering_on_dominant_or_filters() {
        let counts =
            |pairs: &[(MediaKind, usize)]| -> KindCounts { pairs.iter().copied().collect() };
        // Dominant kind growing from 2 -> 3 with 1 PDF must NOT trigger refit.
        assert!(!is_modality_outgrown(
            &counts(&[(MediaKind::Image, 2), (MediaKind::Pdf, 1)]),
            true,
            &counts(&[(MediaKind::Image, 3), (MediaKind::Pdf, 1)]),
            true,
        ));
        // Late minority videos crossing floor (0 -> 19) or growing (3 -> 19) MUST trigger refit.
        assert!(is_modality_outgrown(
            &counts(&[(MediaKind::Image, 40)]),
            true,
            &counts(&[(MediaKind::Image, 40), (MediaKind::Video, 19)]),
            true,
        ));
        assert!(is_modality_outgrown(
            &counts(&[(MediaKind::Image, 40), (MediaKind::Video, 3)]),
            true,
            &counts(&[(MediaKind::Image, 40), (MediaKind::Video, 19)]),
            true,
        ));
        // Small video addition (16 -> 19) or hiding items (40 -> 10 images, or 16 -> 0 videos) must NOT refit.
        assert!(!is_modality_outgrown(
            &counts(&[(MediaKind::Image, 40), (MediaKind::Video, 16)]),
            true,
            &counts(&[(MediaKind::Image, 40), (MediaKind::Video, 19)]),
            true,
        ));
        assert!(!is_modality_outgrown(
            &counts(&[(MediaKind::Image, 40), (MediaKind::Video, 16)]),
            true,
            &counts(&[(MediaKind::Image, 10), (MediaKind::Video, 16)]),
            true,
        ));
        assert!(!is_modality_outgrown(
            &counts(&[(MediaKind::Image, 40), (MediaKind::Video, 16)]),
            true,
            &counts(&[(MediaKind::Image, 40)]),
            true,
        ));
        // Near-equal counts (12 + 12) adding alternating items must NOT flip-flop refits.
        let equal = counts(&[(MediaKind::Image, 12), (MediaKind::Video, 12)]);
        for step in 1..=10usize {
            let imgs = 12 + step / 2;
            let vids = 12 + step.div_ceil(2);
            assert!(
                !is_modality_outgrown(
                    &equal,
                    true,
                    &counts(&[(MediaKind::Image, imgs), (MediaKind::Video, vids)]),
                    true,
                ),
                "step {step} ({imgs} imgs, {vids} vids) should not refit"
            );
        }
        // Smaller mixed filtered view (10 img + 5 vid) after 40-image fit must NOT refit.
        assert!(!is_modality_outgrown(
            &counts(&[(MediaKind::Image, 40)]),
            true,
            &counts(&[(MediaKind::Image, 10), (MediaKind::Video, 5)]),
            true,
        ));
    }
}
