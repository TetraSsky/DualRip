//! Stop flag shared with a render in progress.

use std::sync::atomic::{AtomicBool, Ordering};

/// Flag a render checks to stop when its result is no longer wanted.
#[derive(Default)]
pub struct Cancel(AtomicBool);

impl Cancel {
    pub fn new() -> Cancel {
        Cancel(AtomicBool::new(false))
    }

    pub fn set(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    pub fn is_set(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}
