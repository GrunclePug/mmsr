//! The time a guest gets to run.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use spatial_thread_time::{thread_running_time, Unavailable};

static LOGGED_WALL_CLOCK_FALLBACK: AtomicBool = AtomicBool::new(false);

/// A budget of time, charged only while this thread is running. On a busy
/// machine the system may set it aside for longer than the whole budget, which
/// is no fault of the guest's.
///
/// Where the system does not tell how long a thread ran, all time counts, and
/// a warning is logged once.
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
        return match ran {
            Ok(ran) => Some(ran),
            Err(reason) => {
                note_wall_clock_fallback(&LOGGED_WALL_CLOCK_FALLBACK, reason);
                None
            }
        };
    }
    match thread_running_time() {
        Ok(ran) => Some(ran),
        Err(reason) => {
            note_wall_clock_fallback(&LOGGED_WALL_CLOCK_FALLBACK, reason);
            None
        }
    }
}

fn note_wall_clock_fallback(logged: &AtomicBool, reason: Unavailable) {
    if !logged.swap(true, Ordering::Relaxed) {
        log::warn!("plugin frame budget fell back to wall-clock time: {reason} (logged once)");
    }
}

/// A clock that tests move by hand, so what a slice is charged is exact. Once
/// installed on a thread, slices on that thread read it instead of the system's
/// clocks, and the thread runs all the time that passes unless thread running
/// time is marked unavailable.
#[cfg(test)]
pub(crate) mod test_clock {
    use std::cell::Cell;
    use std::time::{Duration, Instant};

    use spatial_thread_time::Unavailable;

    #[derive(Clone, Copy)]
    struct State {
        origin: Instant,
        elapsed: Duration,
        thread_time_unavailable: Option<Unavailable>,
    }

    thread_local! {
        static CLOCK: Cell<Option<State>> = const { Cell::new(None) };
        static PREPARING_AN_EVENT_TAKES: Cell<Duration> = const { Cell::new(Duration::ZERO) };
    }

    pub(crate) fn install() {
        CLOCK.with(|clock| {
            clock.set(Some(State {
                origin: Instant::now(),
                elapsed: Duration::ZERO,
                thread_time_unavailable: None,
            }));
        });
    }

    #[cfg(any(unix, all(windows, any(target_arch = "x86", target_arch = "x86_64"))))]
    pub(crate) fn install_without_thread_time(reason: Unavailable) -> ClockResetGuard {
        CLOCK.with(|clock| {
            clock.set(Some(State {
                origin: Instant::now(),
                elapsed: Duration::ZERO,
                thread_time_unavailable: Some(reason),
            }));
        });
        ClockResetGuard
    }

    #[cfg(any(unix, all(windows, any(target_arch = "x86", target_arch = "x86_64"))))]
    pub(crate) struct ClockResetGuard;

    #[cfg(any(unix, all(windows, any(target_arch = "x86", target_arch = "x86_64"))))]
    impl Drop for ClockResetGuard {
        fn drop(&mut self) {
            CLOCK.with(|clock| clock.set(None));
        }
    }

    pub(crate) fn advance(by: Duration) {
        CLOCK.with(|clock| {
            let mut state = clock.get().expect("test clock installed");
            state.elapsed += by;
            clock.set(Some(state));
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
        CLOCK
            .with(Cell::get)
            .map(|state| state.origin + state.elapsed)
    }

    pub(super) fn ran() -> Option<Result<Duration, Unavailable>> {
        CLOCK
            .with(Cell::get)
            .map(|state| match state.thread_time_unavailable {
                Some(reason) => Err(reason),
                None => Ok(state.elapsed),
            })
    }
}

/// When a [`Slice`] was paused.
#[must_use = "a paused slice counts the pause unless resumed"]
pub(crate) struct Paused {
    at: Instant,
    ran: Option<Duration>,
}

#[cfg(test)]
mod tests {
    use std::sync::{Mutex, OnceLock};
    use std::thread::ThreadId;

    use super::*;

    struct CapturedRecord {
        thread: ThreadId,
        level: log::Level,
        message: String,
    }

    struct CapturingLogger {
        records: Mutex<Vec<CapturedRecord>>,
    }

    impl log::Log for CapturingLogger {
        fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
            metadata.level() <= log::Level::Warn
        }

        fn log(&self, record: &log::Record<'_>) {
            if record.target() != "spatial_viewer_sandbox::slice" {
                return;
            }
            let mut records = self
                .records
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            records.push(CapturedRecord {
                thread: std::thread::current().id(),
                level: record.level(),
                message: record.args().to_string(),
            });
        }

        fn flush(&self) {}
    }

    fn capturing_logger() -> &'static CapturingLogger {
        static LOGGER: OnceLock<CapturingLogger> = OnceLock::new();
        let logger = LOGGER.get_or_init(|| CapturingLogger {
            records: Mutex::new(Vec::new()),
        });
        static INSTALL: OnceLock<()> = OnceLock::new();
        INSTALL.get_or_init(|| {
            log::set_logger(logger).expect("install test logger");
            log::set_max_level(log::LevelFilter::Warn);
        });
        logger
    }

    fn take_current_thread_records() -> Vec<(log::Level, String)> {
        let me = std::thread::current().id();
        let mut records = capturing_logger()
            .records
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut mine = Vec::new();
        let mut i = 0;
        while i < records.len() {
            if records[i].thread == me {
                let rec = records.swap_remove(i);
                mine.push((rec.level, rec.message));
            } else {
                i += 1;
            }
        }
        mine
    }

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

    #[test]
    fn wall_clock_fallback_logs_once_with_reason() {
        let _ = capturing_logger();
        let _ = take_current_thread_records();

        let logged = AtomicBool::new(false);
        note_wall_clock_fallback(&logged, Unavailable::ImplausibleRate { hz: 42 });
        note_wall_clock_fallback(&logged, Unavailable::ImplausibleRate { hz: 42 });
        note_wall_clock_fallback(&logged, Unavailable::ReadFailed);

        let records = take_current_thread_records();
        assert_eq!(records.len(), 1, "expected one warning, got {records:?}");
        assert_eq!(records[0].0, log::Level::Warn);
        assert!(
            records[0].1.contains("wall-clock"),
            "expected wall-clock in {:?}",
            records[0].1
        );
        assert!(
            records[0].1.contains("42 Hz"),
            "expected reason in {:?}",
            records[0].1
        );
    }

    /// End-to-end check that `Slice` emits one warning through the process-wide
    /// guard when thread running time is unavailable. Gated to targets where the
    /// real clock succeeds so parallel tests cannot consume the static flag first.
    #[cfg(any(unix, all(windows, any(target_arch = "x86", target_arch = "x86_64"))))]
    #[test]
    fn slice_logs_once_when_falling_back_to_wall_clock_time() {
        let ms = Duration::from_millis;
        let _ = capturing_logger();
        let _ = take_current_thread_records();

        let _clock_guard = test_clock::install_without_thread_time(Unavailable::NoInvariantTsc);

        let first = Slice::start(ms(20));
        test_clock::advance(ms(10));
        assert!(!first.is_spent());
        test_clock::advance(ms(10));
        assert!(first.is_spent());

        let second = Slice::start(ms(20));
        test_clock::advance(ms(20));
        assert!(second.is_spent());

        let records = take_current_thread_records();
        assert_eq!(records.len(), 1, "expected one warning, got {records:?}");
        assert_eq!(records[0].0, log::Level::Warn);
        assert!(
            records[0].1.contains("wall-clock"),
            "expected wall-clock in {:?}",
            records[0].1
        );
        assert!(
            records[0]
                .1
                .contains(&Unavailable::NoInvariantTsc.to_string()),
            "expected reason in {:?}",
            records[0].1
        );
    }

    #[cfg(any(unix, all(windows, any(target_arch = "x86", target_arch = "x86_64"))))]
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
