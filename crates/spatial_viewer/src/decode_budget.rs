use bevy::prelude::*;

/// How fast an unused budget shrinks back toward demand, in decode slots per
/// second. Growth is instant so a burst of demand is never throttled; decay
/// is slow so a brief lull doesn't tear down capacity that's about to be
/// needed again.
const DECODE_BUDGET_DECAY_PER_SECOND: f32 = 0.5;
const MIN_DECODE_BUDGET: usize = 2;

/// How the scheduler left the decode slots after starting what it could.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeSlots {
    /// What `--image-concurrency` allows.
    pub capacity: usize,
    pub used: usize,
    /// Loads that could start now if they had a slot. `None` when the
    /// scheduler has not yet looked at enough of the catalog to say.
    pub waiting: Option<usize>,
}

impl DecodeSlots {
    /// The slots once `started` loads joined those already `in_flight`.
    ///
    /// `schedulable` has the loads of each tier that could have started. Where
    /// the catalog is too large to scan in one frame, a tier has `None` or not
    /// all of them. Any load left waiting is then certain, but none left is not.
    pub fn after_starting(
        started: usize,
        in_flight: usize,
        capacity: usize,
        schedulable: [Option<usize>; 3],
    ) -> Self {
        let seen: usize = schedulable.iter().flatten().sum();
        let waiting = seen.saturating_sub(started);
        let seen_all = schedulable.iter().all(Option::is_some);
        Self {
            capacity,
            // A hovered picture's load takes the slot of one it cancels.
            used: (in_flight + started).min(capacity),
            waiting: (waiting > 0 || seen_all).then_some(waiting),
        }
    }

    /// Whether more slots would have started more loads, if that is known.
    pub fn limits_loading(self) -> Option<bool> {
        if self.used < self.capacity {
            return Some(false);
        }
        self.waiting.map(|waiting| waiting > 0)
    }
}

/// Global ceiling on concurrent background image decodes. Video playback
/// streams on threads of its own and draws nothing from it.
#[derive(Resource)]
pub struct DecodeBudget {
    /// Fractional so decay is framerate-independent; truncation gives the
    /// usable limit.
    budget: f32,
    max_budget: usize,
    /// Slots consumed by in-flight work plus grants made this frame.
    used: usize,
    /// Set by the image scheduler, and `None` in a frame it did not run.
    pub slots: Option<DecodeSlots>,
}

impl DecodeBudget {
    pub fn new(max_budget: usize) -> Self {
        Self {
            budget: MIN_DECODE_BUDGET as f32,
            max_budget: max_budget.max(MIN_DECODE_BUDGET),
            used: 0,
            slots: None,
        }
    }

    /// Adjusts the limit toward `demand` (instant growth, slow decay) and
    /// records how many slots in-flight work already holds. Called once per
    /// frame before any scheduler draws an allowance.
    pub fn update(&mut self, demand: usize, in_flight: usize, delta_seconds: f32) {
        let target = demand.clamp(MIN_DECODE_BUDGET, self.max_budget) as f32;
        if target >= self.budget {
            self.budget = target;
        } else {
            self.budget =
                (self.budget - DECODE_BUDGET_DECAY_PER_SECOND * delta_seconds.max(0.0)).max(target);
        }
        self.used = in_flight;
        self.slots = None;
    }

    pub fn limit(&self) -> usize {
        self.budget as usize
    }

    /// Slots still grantable this frame, so a caller can size a batch to the
    /// budget instead of discovering exhaustion one `take_allowance` at a
    /// time.
    pub fn remaining(&self) -> usize {
        self.limit().saturating_sub(self.used)
    }

    /// Grants up to `want` decode slots from what remains this frame.
    pub fn take_allowance(&mut self, want: usize) -> usize {
        let granted = want.min(self.limit().saturating_sub(self.used));
        self.used += granted;
        granted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_grows_instantly_and_decays_slowly() {
        let mut budget = DecodeBudget::new(20);
        budget.update(10, 0, 0.016);
        assert_eq!(budget.limit(), 10);

        budget.update(2, 0, 1.0);
        assert_eq!(budget.limit(), 9);

        for _ in 0..30 {
            budget.update(2, 0, 1.0);
        }
        assert_eq!(budget.limit(), 2);
    }

    #[test]
    fn demand_is_clamped_to_configured_maximum() {
        let mut budget = DecodeBudget::new(8);
        budget.update(100, 0, 0.016);
        assert_eq!(budget.limit(), 8);
    }

    #[test]
    fn slots_limit_loading_only_for_loads_known_to_wait() {
        let limits = |started, in_flight, schedulable| {
            let slots = DecodeSlots::after_starting(started, in_flight, 8, schedulable);
            (slots.used, slots.limits_loading())
        };
        assert_eq!(limits(6, 2, [Some(0), Some(0), Some(6)]), (8, Some(false)));
        assert_eq!(limits(6, 2, [Some(1), Some(0), Some(6)]), (8, Some(true)));
        assert_eq!(limits(1, 2, [None, None, Some(1)]), (3, Some(false)));
        // One tier has more than was scanned.
        assert_eq!(limits(6, 2, [Some(0), None, Some(6)]), (8, None));
        assert_eq!(limits(6, 2, [Some(0), None, Some(7)]), (8, Some(true)));
        // The one started took the slot of one it canceled.
        assert_eq!(limits(1, 8, [Some(2), Some(0), Some(0)]), (8, Some(true)));
    }

    #[test]
    fn allowance_is_bounded_by_limit_minus_in_flight() {
        let mut budget = DecodeBudget::new(20);
        budget.update(6, 4, 0.016);
        assert_eq!(budget.remaining(), 2);
        assert_eq!(budget.take_allowance(5), 2);
        assert_eq!(budget.remaining(), 0);
        assert_eq!(budget.take_allowance(1), 0);
    }
}
