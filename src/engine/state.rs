use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Shared atomic coordination state for multi-core walks.
pub struct SearchState {
    pub stop: AtomicBool,
    pub batches: AtomicU64,
}

impl SearchState {
    pub fn new() -> Self {
        Self {
            stop: AtomicBool::new(false),
            batches: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn should_abort(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn signal_found(&self) {
        self.stop.store(true, Ordering::Release);
    }

    #[inline]
    pub fn record_batches(&self, count: u64) {
        if count > 0 {
            self.batches.fetch_add(count, Ordering::Relaxed);
        }
    }
}
