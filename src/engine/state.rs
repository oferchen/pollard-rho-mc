use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Lock-free coordination state combining a scoped per-split cancellation flag
/// with a global atomic batch counter across recursive factorizations.
pub struct SearchState {
    pub stop: AtomicBool,
    pub batches: AtomicU64,
}

impl Default for SearchState {
    fn default() -> Self {
        Self::new()
    }
}

impl SearchState {
    pub const fn new() -> Self {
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
    pub fn reset_for_split(&self) {
        self.stop.store(false, Ordering::Release);
    }

    #[inline]
    pub fn record_batches(&self, count: u64) {
        if count > 0 {
            self.batches.fetch_add(count, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_abort_flag_split_reset_and_batch_counts() {
        let state = SearchState::default();
        assert!(!state.should_abort());
        assert_eq!(state.batches.load(Ordering::Relaxed), 0);

        state.record_batches(0);
        assert_eq!(state.batches.load(Ordering::Relaxed), 0);

        state.record_batches(5);
        state.record_batches(3);
        assert_eq!(state.batches.load(Ordering::Relaxed), 8);

        state.signal_found();
        assert!(state.should_abort());

        state.reset_for_split();
        assert!(!state.should_abort());
        assert_eq!(state.batches.load(Ordering::Relaxed), 8);
    }
}
