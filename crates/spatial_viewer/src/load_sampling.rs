//! Utility scoring for billboard load priority and cache eviction.
//!
//! Every billboard candidate and resident is scored by one spatial utility
//! function: how much showing a billboard is worth, from its distance and from
//! where it sits relative to the view direction, measured from whichever of the
//! current and projected camera position is nearer (so an image being
//! approached scores as though already close). Utility falls off as a power of
//! distance rather than a hard cutoff, so billboards ahead dominate while
//! billboards behind stay reachable once the view ahead is filled.

#[cfg(test)]
use bevy::prelude::*;

/// Power the utility falls off with, in distance.
///
/// The number of billboards at a given distance inside the view grows with
/// the square of that distance, so the total weight of everything at one
/// distance falls only when each billboard's weight falls faster than the
/// square.
const UTILITY_DISTANCE_EXPONENT: i32 = 4;
/// How many times farther a billboard directly behind the camera counts than
/// one at the same distance straight ahead. Not infinite: turning around must
/// not find an empty cache, and a point beside the camera is one flick of the
/// mouse from being centre-screen.
const UTILITY_BEHIND_STRETCH: f32 = 8.0;

/// What showing the billboard at `offset` from the camera is worth, in
/// `(0, 1]`: 1 straight ahead within one `reference_distance`, then falling
/// with distance, faster the further the billboard sits from the view
/// direction.
#[cfg(test)]
pub fn load_utility(offset: Vec3, forward: Vec3, reference_distance: f32) -> f32 {
    let distance = offset.length();
    let alignment = if distance <= f32::EPSILON {
        1.0
    } else {
        (offset / distance).dot(forward)
    };
    load_utility_at(distance, alignment, reference_distance)
}

/// [`load_utility`] from a distance and the cosine of the angle to the view
/// direction. Increasing in `alignment` and decreasing in `distance`, so
/// evaluating it at a region's nearest distance and best alignment bounds
/// every billboard inside that region.
pub fn load_utility_at(distance: f32, alignment: f32, reference_distance: f32) -> f32 {
    let away = (1.0 - alignment.clamp(-1.0, 1.0)) * 0.5;
    let stretch = 1.0 + (UTILITY_BEHIND_STRETCH - 1.0) * away;
    // The stretch applies after the near clamp, so even a billboard
    // touching the camera ranks below one in front of it.
    let widths = (distance / reference_distance.max(1.0)).max(1.0) * stretch;
    widths.powi(-UTILITY_DISTANCE_EXPONENT)
}

/// Small deterministic PRNG (SplitMix64) used in deterministic test suites.
#[cfg(test)]
pub(crate) struct Rng(u64);

#[cfg(test)]
impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        // A zero state would make SplitMix64 emit a fixed sequence from a
        // degenerate start; the odd constant avoids that without changing
        // the distribution.
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in the open interval `(0, 1)`.
    pub(crate) fn next_unit(&mut self) -> f32 {
        let bits = self.next_u64() >> 40; // 24 bits of mantissa
        (bits as f32 + 0.5) / (1u32 << 24) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REFERENCE: f32 = 10.0;

    #[test]
    fn utility_peaks_at_the_camera_and_decays_with_distance() {
        let forward = Vec3::NEG_Z;
        let at_camera = load_utility(Vec3::ZERO, forward, REFERENCE);
        let near = load_utility(Vec3::NEG_Z * 25.0, forward, REFERENCE);
        let far = load_utility(Vec3::NEG_Z * 200.0, forward, REFERENCE);

        assert_eq!(at_camera, 1.0);
        assert!(near < at_camera);
        assert!(far < near);
        assert!(far > 0.0, "no candidate is ever forbidden outright");
    }

    #[test]
    fn total_weight_per_distance_falls_inside_the_view() {
        // A view-cone shell at distance d holds ~d^2 billboards, so the
        // per-distance total is d^2 times the utility. It must fall with
        // distance, or far billboards would outnumber near ones in the draw.
        let shell_total = |distance: f32| {
            distance * distance * load_utility(Vec3::NEG_Z * distance, Vec3::NEG_Z, REFERENCE)
        };
        let mut previous = shell_total(REFERENCE);
        for step in 2..40 {
            let current = shell_total(REFERENCE * step as f32);
            assert!(current < previous, "shell total rose at {step} widths");
            previous = current;
        }
    }

    #[test]
    fn points_ahead_outweigh_points_beside_and_behind() {
        let forward = Vec3::NEG_Z;
        let ahead = load_utility(Vec3::NEG_Z * 40.0, forward, REFERENCE);
        let beside = load_utility(Vec3::X * 40.0, forward, REFERENCE);
        let behind = load_utility(Vec3::Z * 40.0, forward, REFERENCE);

        assert!(ahead > beside);
        assert!(beside > behind);
        assert!(
            behind > 0.0,
            "turning around must not find an empty cache, so behind is down-weighted, not banned"
        );
        // Behind counts as UTILITY_BEHIND_STRETCH times farther.
        let as_far_ahead = load_utility(
            Vec3::NEG_Z * 40.0 * UTILITY_BEHIND_STRETCH,
            forward,
            REFERENCE,
        );
        assert!((behind - as_far_ahead).abs() <= as_far_ahead * 1e-4);
    }

    #[test]
    fn utility_is_bounded_by_its_value_at_nearest_distance_and_best_alignment() {
        let bound = load_utility_at(30.0, 0.5, REFERENCE);
        for (distance, alignment) in [(30.0, 0.5), (31.0, 0.5), (30.0, 0.2), (60.0, -1.0)] {
            assert!(load_utility_at(distance, alignment, REFERENCE) <= bound);
        }
    }

    #[test]
    fn a_degenerate_scene_scale_still_yields_a_usable_utility() {
        let utility = load_utility(Vec3::NEG_Z * 3.0, Vec3::NEG_Z, 0.0);
        assert!(utility > 0.0 && utility <= 1.0);
    }

    #[test]
    fn rng_stays_inside_the_open_unit_interval() {
        let mut rng = Rng::new(0);
        for _ in 0..10_000 {
            let value = rng.next_unit();
            assert!(value > 0.0 && value < 1.0, "{value} left (0, 1)");
        }
    }
}
