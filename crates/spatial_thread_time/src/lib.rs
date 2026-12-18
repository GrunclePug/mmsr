//! How long the calling thread has run: the time it spent on a processor, not
//! the time that passed. The plugin sandbox counts a guest's frame budget in it.
//!
//! On Windows this needs a few system calls the sandbox crate forbids itself
//! (`unsafe_code`), so they live here.

use std::time::Duration;

/// How long the calling thread has run, or `None` where the system does not
/// tell.
pub fn thread_running_time() -> Option<Duration> {
    #[cfg(unix)]
    {
        let time = rustix::time::clock_gettime(rustix::time::ClockId::ThreadCPUTime);
        Duration::try_from(time).ok()
    }
    #[cfg(all(windows, any(target_arch = "x86", target_arch = "x86_64")))]
    {
        cycles::thread_running_time()
    }
    #[cfg(not(any(unix, all(windows, any(target_arch = "x86", target_arch = "x86_64")))))]
    {
        None
    }
}

/// Windows counts how long a thread ran in cycles (`QueryThreadCycleTime`).
/// Its own times in seconds (`GetThreadTimes`) advance only once per scheduler
/// tick, about 15.6 ms, which is coarser than a whole 4 ms frame budget.
///
/// Microsoft gives no unit for the cycles. Where the processor's time-stamp
/// counter runs at a constant rate (an invariant TSC), Windows counts them on
/// that counter, which is what Chromium's `ThreadTicks` relies on. So the
/// counter's rate is measured once against [`Instant`], and the cycles are
/// first checked to advance with the counter while this thread runs. Without
/// an invariant TSC, or if the check fails, there is no running time.
#[cfg(all(windows, any(target_arch = "x86", target_arch = "x86_64")))]
mod cycles {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{__cpuid, _rdtsc};
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{__cpuid, _rdtsc};
    use std::sync::OnceLock;
    use std::time::{Duration, Instant};

    use windows_sys::Win32::System::Threading::GetCurrentThread;
    use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;

    /// How long the counter's rate is measured over.
    const CALIBRATION: Duration = Duration::from_millis(20);

    /// Rates outside this range are a broken measurement, not a processor.
    const PLAUSIBLE_HZ: std::ops::RangeInclusive<u64> = 100_000_000..=10_000_000_000;

    static TICKS_PER_SECOND: OnceLock<Option<u64>> = OnceLock::new();

    pub(super) fn thread_running_time() -> Option<Duration> {
        let hz = (*TICKS_PER_SECOND.get_or_init(ticks_per_second))?;
        let nanos = u128::from(thread_cycles()?) * 1_000_000_000 / u128::from(hz);
        u64::try_from(nanos).ok().map(Duration::from_nanos)
    }

    fn thread_cycles() -> Option<u64> {
        let mut cycles = 0;
        // SAFETY: the current thread's pseudo-handle is always valid, and
        // `cycles` outlives the call.
        let ok = unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) };
        (ok != 0).then_some(cycles)
    }

    fn tsc() -> u64 {
        // SAFETY: every processor Windows runs on has RDTSC.
        unsafe { _rdtsc() }
    }

    fn has_invariant_tsc() -> bool {
        // SAFETY: every processor Windows runs on has CPUID, and leaf
        // 0x8000_0007 is read only once leaf 0x8000_0000 says it exists.
        unsafe {
            __cpuid(0x8000_0000).eax >= 0x8000_0007 && __cpuid(0x8000_0007).edx & (1 << 8) != 0
        }
    }

    fn ticks_per_second() -> Option<u64> {
        if !has_invariant_tsc() || !cycles_follow_the_tsc() {
            return None;
        }
        let (tsc_before, before) = read_together();
        std::thread::sleep(CALIBRATION);
        let (tsc_after, after) = read_together();
        let nanos = after.duration_since(before).as_nanos();
        let ticks = u128::from(tsc_after.checked_sub(tsc_before)?);
        let hz = u64::try_from(ticks * 1_000_000_000 / nanos.max(1)).ok()?;
        PLAUSIBLE_HZ.contains(&hz).then_some(hz)
    }

    /// The counter and the clock read at the same moment: of a few tries, the
    /// one where the counter moved least while the clock was read.
    fn read_together() -> (u64, Instant) {
        (0..8)
            .map(|_| {
                let first = tsc();
                let now = Instant::now();
                let last = tsc();
                (last.wrapping_sub(first), first / 2 + last / 2, now)
            })
            .min_by_key(|&(spread, ..)| spread)
            .map(|(_, tsc, now)| (tsc, now))
            .expect("tried at least once")
    }

    /// Whether this thread's cycles advance with the counter while it spins.
    /// The thread may be set aside during any one try, so one good try of ten
    /// is enough.
    fn cycles_follow_the_tsc() -> bool {
        (0..10).any(|_| {
            let (Some(cycles_before), tsc_before) = (thread_cycles(), tsc()) else {
                return false;
            };
            let spin = Instant::now();
            while spin.elapsed() < Duration::from_millis(1) {}
            let (Some(cycles_after), tsc_after) = (thread_cycles(), tsc()) else {
                return false;
            };
            let ran = cycles_after.wrapping_sub(cycles_before);
            let passed = tsc_after.wrapping_sub(tsc_before);
            ran >= passed / 10 * 9 && ran <= passed / 10 * 11
        })
    }
}

#[cfg(all(
    test,
    any(unix, all(windows, any(target_arch = "x86", target_arch = "x86_64")))
))]
mod tests {
    use super::*;

    /// Where the sandbox needs it, the system tells how long a thread ran.
    #[test]
    fn running_time_is_known_and_advances_while_running() {
        let before = thread_running_time().expect("thread running time");
        let spin = std::time::Instant::now();
        while spin.elapsed() < Duration::from_millis(20) {}
        let after = thread_running_time().expect("thread running time");
        assert!(after > before, "{before:?} then {after:?}");
    }

    /// Windows' own count of the thread's time, in whole scheduler ticks of
    /// about 15.6 ms, checks the scale of the cycle-based running time.
    #[cfg(all(windows, any(target_arch = "x86", target_arch = "x86_64")))]
    #[test]
    fn running_time_agrees_with_the_thread_times_windows_keeps() {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};

        fn thread_times() -> Duration {
            let mut times = [FILETIME {
                dwLowDateTime: 0,
                dwHighDateTime: 0,
            }; 4];
            let [created, exited, kernel, user] = &mut times;
            // SAFETY: the current thread's pseudo-handle is always valid, and
            // the four out pointers outlive the call.
            let ok = unsafe { GetThreadTimes(GetCurrentThread(), created, exited, kernel, user) };
            assert_ne!(ok, 0, "GetThreadTimes failed");
            let hundred_nanos = |time: &FILETIME| {
                (u64::from(time.dwHighDateTime) << 32) | u64::from(time.dwLowDateTime)
            };
            Duration::from_nanos((hundred_nanos(kernel) + hundred_nanos(user)) * 100)
        }

        let (windows_before, ran_before) = (thread_times(), thread_running_time().unwrap());
        while thread_times() - windows_before < Duration::from_millis(500) {}
        let (windows_after, ran_after) = (thread_times(), thread_running_time().unwrap());

        let windows = windows_after - windows_before;
        let ran = ran_after - ran_before;
        let tolerance = windows / 10 + Duration::from_millis(32);
        assert!(
            ran.abs_diff(windows) <= tolerance,
            "running time {ran:?}, Windows {windows:?}"
        );
    }
}
