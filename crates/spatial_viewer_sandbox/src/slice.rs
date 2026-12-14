//! The time a guest gets to run.

use std::time::{Duration, Instant};

/// A budget of time, charged only while this thread is running. On a busy
/// machine the system may set it aside for longer than the whole budget, which
/// is no fault of the guest's.
///
/// Where the system does not tell how long a thread ran, all time counts.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Slice {
    started: Instant,
    ran_before: Option<Duration>,
    budget: Duration,
}

impl Slice {
    pub(crate) fn start(budget: Duration) -> Self {
        Self {
            started: Instant::now(),
            ran_before: thread_running_time(),
            budget,
        }
    }

    fn used(&self) -> Duration {
        self.ran_before.zip(thread_running_time()).map_or_else(
            || self.started.elapsed(),
            |(before, now)| now.saturating_sub(before),
        )
    }

    pub(crate) fn is_spent(&self) -> bool {
        // Nothing runs for longer than time passes, and that is cheaper to ask.
        self.started.elapsed() >= self.budget && self.used() >= self.budget
    }

    /// What is left, or `None` once it is used up.
    pub(crate) fn remaining(&self) -> Option<Duration> {
        self.budget
            .checked_sub(self.used())
            .filter(|left| !left.is_zero())
    }
}

#[cfg(unix)]
fn thread_running_time() -> Option<Duration> {
    let time = rustix::time::clock_gettime(rustix::time::ClockId::ThreadCPUTime);
    Duration::try_from(time).ok()
}

#[cfg(not(unix))]
fn thread_running_time() -> Option<Duration> {
    None
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn only_time_spent_running_counts() {
        let slice = Slice::start(Duration::from_millis(20));
        for pause in [10, 50] {
            std::thread::sleep(Duration::from_millis(pause));
            assert!(!slice.is_spent());
            assert!(slice.remaining() > Some(Duration::from_millis(15)));
        }
        let started = Instant::now();
        while !slice.is_spent() {
            assert!(started.elapsed() < Duration::from_secs(60), "{slice:?}");
        }
        assert_eq!(slice.remaining(), None);
    }
}
