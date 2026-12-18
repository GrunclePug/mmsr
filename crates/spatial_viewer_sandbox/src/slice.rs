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
            started: now(),
            ran_before: ran(),
            budget,
        }
    }

    fn used(&self) -> Duration {
        self.ran_before.zip(ran()).map_or_else(
            || now().saturating_duration_since(self.started),
            |(before, now)| now.saturating_sub(before),
        )
    }

    pub(crate) fn is_spent(&self) -> bool {
        // Nothing runs for longer than time passes, and that is cheaper to ask.
        now().saturating_duration_since(self.started) >= self.budget && self.used() >= self.budget
    }

    /// Stops counting until [`Slice::resume`], for host work the guest did not ask for.
    pub(crate) fn pause(&self) -> Paused {
        Paused {
            at: now(),
            ran: ran(),
        }
    }

    /// Counts again, leaving out the time since `paused`.
    pub(crate) fn resume(&mut self, paused: Paused) {
        self.started += now().saturating_duration_since(paused.at);
        if let (Some(before), Some(then), Some(now)) = (self.ran_before.as_mut(), paused.ran, ran())
        {
            *before += now.saturating_sub(then);
        }
    }

    /// What is left, or `None` once it is used up.
    pub(crate) fn remaining(&self) -> Option<Duration> {
        self.budget
            .checked_sub(self.used())
            .filter(|left| !left.is_zero())
    }
}

fn now() -> Instant {
    #[cfg(test)]
    if let Some(now) = test_clock::now() {
        return now;
    }
    Instant::now()
}

fn ran() -> Option<Duration> {
    #[cfg(test)]
    if let Some(ran) = test_clock::ran() {
        return Some(ran);
    }
    thread_running_time()
}

/// A clock that tests move by hand, so what a slice is charged is exact. Once
/// installed on a thread, slices on that thread read it instead of the system's
/// clocks, and the thread runs all the time that passes.
#[cfg(test)]
pub(crate) mod test_clock {
    use std::cell::Cell;
    use std::time::{Duration, Instant};

    thread_local! {
        static CLOCK: Cell<Option<(Instant, Duration)>> = const { Cell::new(None) };
        static PREPARING_AN_EVENT_TAKES: Cell<Duration> = const { Cell::new(Duration::ZERO) };
    }

    pub(crate) fn install() {
        CLOCK.with(|clock| clock.set(Some((Instant::now(), Duration::ZERO))));
    }

    pub(crate) fn advance(by: Duration) {
        CLOCK.with(|clock| {
            let (origin, ran) = clock.get().expect("test clock installed");
            clock.set(Some((origin, ran + by)));
        });
    }

    /// Makes preparing each event take `time` on this thread's clock.
    pub(crate) fn preparing_an_event_takes(time: Duration) {
        PREPARING_AN_EVENT_TAKES.with(|takes| takes.set(time));
    }

    /// Called while an event is prepared.
    pub(crate) fn prepare_an_event() {
        let time = PREPARING_AN_EVENT_TAKES.with(Cell::get);
        if !time.is_zero() {
            advance(time);
        }
    }

    pub(super) fn now() -> Option<Instant> {
        CLOCK.with(Cell::get).map(|(origin, ran)| origin + ran)
    }

    pub(super) fn ran() -> Option<Duration> {
        CLOCK.with(Cell::get).map(|(_, ran)| ran)
    }
}

/// When a [`Slice`] was paused.
#[must_use = "a paused slice counts the pause unless resumed"]
pub(crate) struct Paused {
    at: Instant,
    ran: Option<Duration>,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_spent_paused_does_not_count() {
        let ms = Duration::from_millis;
        test_clock::install();
        let mut slice = Slice::start(ms(20));
        test_clock::advance(ms(5));
        let paused = slice.pause();
        test_clock::advance(ms(60));
        slice.resume(paused);
        assert_eq!(slice.remaining(), Some(ms(15)));
        test_clock::advance(ms(15));
        assert!(slice.is_spent());
    }

    #[cfg(unix)]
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
