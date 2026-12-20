//! Isolated stress test for the epoch watchdog while every CPU core is busy.
//!
//! Kept in its own test binary so its normal-priority spinner threads cannot
//! run beside the wall-clock timeout tests in `adversarial.rs`.

#![cfg(any(unix, all(windows, any(target_arch = "x86", target_arch = "x86_64"))))]

mod common;

use std::hint::black_box;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use common::{all_viewer_permissions, make_test_spec, spinning_component};
use spatial_api::ViewerModuleLimits;
use spatial_viewer_sandbox::{FaultKind, PluginEvent, SandboxEngine};

struct SpinnerGuard {
    stop: Arc<AtomicBool>,
    handles: Vec<JoinHandle<()>>,
}

impl SpinnerGuard {
    fn start(count: usize) -> Self {
        let mut guard = Self {
            stop: Arc::new(AtomicBool::new(false)),
            handles: Vec::with_capacity(count),
        };
        for _ in 0..count {
            let flag = Arc::clone(&guard.stop);
            guard.handles.push(thread::spawn(move || {
                let mut acc = 0u64;
                while !flag.load(Ordering::Relaxed) {
                    for _ in 0..1024 {
                        acc = acc.wrapping_add(1);
                        black_box(acc);
                    }
                }
            }));
        }
        guard
    }
}

impl Drop for SpinnerGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

fn thread_running_time() -> Duration {
    spatial_thread_time::thread_running_time().expect("thread running time")
}

/// Even when every CPU core is saturated by normal-priority work, the epoch
/// watchdog still wakes on time and stops a spinning guest within its ceiling.
/// On Windows Server without raised watchdog priority, a woken normal-priority
/// watchdog can wait up to ~187 ms for a running thread's quantum to end.
#[test]
fn spinning_guest_is_stopped_on_time_while_every_core_is_busy() {
    const RUNS: usize = 5;

    // Calibrate the running-time clock and compile/instantiate all guests
    // before starting the spinners so setup never races the load.
    let _ = thread_running_time();

    let bytes = spinning_component();
    let engine = SandboxEngine::new().expect("engine");
    let compiled = engine.compile_component(&bytes).expect("compile");
    let limits = ViewerModuleLimits {
        max_fuel_per_frame: ViewerModuleLimits::HARD_MAX_FUEL_PER_FRAME,
        ..Default::default()
    };

    let mut instances = Vec::with_capacity(RUNS);
    for i in 0..RUNS {
        let spec = make_test_spec(
            "cpu",
            &format!("spin-{i}"),
            bytes.clone(),
            all_viewer_permissions(),
            limits.clone(),
        );
        instances.push(
            engine
                .instantiate_module(spec, &compiled)
                .expect("instantiate"),
        );
    }

    let spinner_count = thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        .saturating_mul(2);
    let _spinners = SpinnerGuard::start(spinner_count);

    let budget = Duration::from_millis(spatial_viewer_sandbox::FRAME_EPOCH_MS);
    let ceiling = budget * 4;
    let mut worst = Duration::ZERO;

    for (run, instance) in instances.iter_mut().enumerate() {
        let before = thread_running_time();
        let err = instance
            .step_events(
                &[PluginEvent::FrameTick(0.05)],
                None,
                &Arc::default(),
                budget,
            )
            .expect_err("a guest that never returns must be stopped");
        let used = thread_running_time().saturating_sub(before);
        worst = worst.max(used);

        assert_eq!(err.0.kind, FaultKind::EpochTimeout, "run {run}");
        assert!(
            used >= budget,
            "run {run}: stopped after {used:?}, short of {budget:?}"
        );
        assert!(
            used <= ceiling,
            "run {run}: ran {used:?}, past {ceiling:?} (worst so far {worst:?})"
        );
    }
}
