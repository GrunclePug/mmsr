//! Wall-clock `EpochWatchdog` driving `wasmtime::Engine::increment_epoch()`.
//!
//! Parks completely on a [`Condvar`] when zero modules are active (zero idle
//! CPU wakeups) and advances the engine epoch according to actual
//! [`Instant::now`] elapsed milliseconds (1 ms tick resolution while active) so
//! OS timer coalescing never stretches preemption timeouts. On Windows, the
//! watchdog thread raises its priority to time-critical so a busy machine does
//! not leave epoch ticks waiting for another thread's quantum to end.

use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use wasmtime::Engine;

const MAX_TICKS_PER_WAKE: u64 = 1_000;

/// How long the watchdog sleeps between checks while modules are active.
const TICK: Duration = Duration::from_millis(1);

#[derive(Debug, Default)]
struct WatchdogInner {
    active_modules: usize,
    shutdown: bool,
}

struct WatchdogShared {
    inner: Mutex<WatchdogInner>,
    wake: Condvar,
}

/// Background epoch ticker bound to one [`wasmtime::Engine`].
pub struct EpochWatchdog {
    shared: Arc<WatchdogShared>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

/// RAII token keeping [`EpochWatchdog`] awake while a module is instantiated or running.
pub struct WatchdogActiveGuard {
    shared: Arc<WatchdogShared>,
}

impl Drop for WatchdogActiveGuard {
    fn drop(&mut self) {
        let mut guard = self
            .shared
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.active_modules = guard.active_modules.saturating_sub(1);
    }
}

impl EpochWatchdog {
    /// Spawns the `Condvar`-parked watchdog thread for `engine`.
    pub fn spawn(engine: Engine) -> std::io::Result<Self> {
        let shared = Arc::new(WatchdogShared {
            inner: Mutex::new(WatchdogInner::default()),
            wake: Condvar::new(),
        });
        let thread_shared = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("spatial-sandbox-epoch".to_owned())
            .spawn(move || watchdog_loop(&engine, &thread_shared))?;
        Ok(Self {
            shared,
            handle: Mutex::new(Some(handle)),
        })
    }

    /// Marks one module as active, waking the watchdog thread if it was parked.
    pub fn acquire_active(&self) -> WatchdogActiveGuard {
        let mut guard = self
            .shared
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let was_idle = guard.active_modules == 0;
        guard.active_modules = guard.active_modules.saturating_add(1);
        if was_idle {
            self.shared.wake.notify_all();
        }
        WatchdogActiveGuard {
            shared: Arc::clone(&self.shared),
        }
    }

    /// Current count of active modules keeping the watchdog awake.
    pub fn active_count(&self) -> usize {
        self.shared
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .active_modules
    }

    /// Signals the watchdog thread to exit and joins it cleanly.
    pub fn shutdown(&self) {
        {
            let mut guard = self
                .shared
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.shutdown = true;
            self.shared.wake.notify_all();
        }
        let handle = self
            .handle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }
}

impl Drop for EpochWatchdog {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn watchdog_loop(engine: &Engine, shared: &WatchdogShared) {
    // On Windows, run ahead of normal-priority threads so a busy machine does
    // not delay epoch ticks until a running thread's quantum ends. This loop
    // must never busy-wait: at priority 15 a spin would starve an entire core
    // (and hang a single-core VM). Every iteration either parks on `wake` or
    // sleeps in `thread::sleep(TICK)` before doing bounded atomic work.
    #[cfg(windows)]
    if let Err(err) = spatial_thread_time::raise_calling_thread_priority() {
        log::warn!("could not raise sandbox epoch watchdog thread priority: {err}");
    }

    let mut guard = shared
        .inner
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    loop {
        while !guard.shutdown && guard.active_modules == 0 {
            guard = shared
                .wake
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        if guard.shutdown {
            return;
        }

        let mut last = Instant::now();
        while !guard.shutdown && guard.active_modules > 0 {
            // Not a timed wait on `wake`: on Windows that wakes only on the
            // system's timer tick, about 15.6 ms, so a guest would run four
            // slices before it is checked. `thread::sleep` uses a
            // high-resolution timer there.
            drop(guard);
            thread::sleep(TICK);
            guard = shared
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if guard.shutdown {
                return;
            }
            let now = Instant::now();
            let elapsed_ms = now.saturating_duration_since(last).as_millis() as u64;
            if elapsed_ms > 0 {
                last += Duration::from_millis(elapsed_ms);
                let ticks = elapsed_ms.min(MAX_TICKS_PER_WAKE);
                for _ in 0..ticks {
                    engine.increment_epoch();
                }
            }
        }
    }
}
