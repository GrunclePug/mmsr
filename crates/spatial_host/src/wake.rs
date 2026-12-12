//! Coalesced lock-free wakeup handle for event-driven session workers.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Signals a waiting worker at most once per quiet-to-awake transition.
///
/// The consumer clears the armed flag before polling its queues, so any
/// producer that publishes work and calls [`Wake::wake`] after the clear is
/// guaranteed to deliver a notification without flooding the channel.
#[derive(Clone)]
pub(crate) struct Wake {
    inner: Option<Arc<WakeInner>>,
}

struct WakeInner {
    pending: AtomicBool,
    notify: Box<dyn Fn() + Send + Sync>,
}

impl Wake {
    pub(crate) fn new(notify: impl Fn() + Send + Sync + 'static) -> Self {
        Self {
            inner: Some(Arc::new(WakeInner {
                pending: AtomicBool::new(false),
                notify: Box::new(notify),
            })),
        }
    }

    pub(crate) fn noop() -> Self {
        Self { inner: None }
    }

    pub(crate) fn wake(&self) {
        if let Some(inner) = &self.inner {
            if !inner.pending.swap(true, Ordering::SeqCst) {
                (inner.notify)();
            }
        }
    }

    pub(crate) fn clear(&self) {
        if let Some(inner) = &self.inner {
            inner.pending.store(false, Ordering::SeqCst);
        }
    }
}

impl Default for Wake {
    fn default() -> Self {
        Self::noop()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn coalesces_repeated_wakes_until_cleared() {
        let count = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&count);
        let wake = Wake::new(move || {
            counter.fetch_add(1, Ordering::Relaxed);
        });
        for _ in 0..100 {
            wake.wake();
        }
        assert_eq!(count.load(Ordering::Relaxed), 1);

        wake.clear();
        wake.wake();
        wake.wake();
        assert_eq!(count.load(Ordering::Relaxed), 2);
    }
}
