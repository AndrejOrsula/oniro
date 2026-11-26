//! A test serialization lock that a failing test cannot poison.

use std::sync::{Condvar, Mutex};

pub(crate) struct SerialLock {
    busy: Mutex<bool>,
    free: Condvar,
}

impl SerialLock {
    pub(crate) const fn new() -> Self {
        Self {
            busy: Mutex::new(false),
            free: Condvar::new(),
        }
    }

    /// Wait until no other test holds the lock, then hold it until the guard drops.
    #[must_use]
    pub(crate) fn lock(&'static self) -> SerialGuard {
        let busy = self
            .busy
            .lock()
            .expect("serial lock poisoned: it is never held across a test");
        let mut busy = self
            .free
            .wait_while(busy, |busy| *busy)
            .expect("serial lock poisoned: it is never held across a test");
        *busy = true;
        SerialGuard(self)
    }
}

/// Serializes tests without poisoning: the inner mutex is held only while the flag flips, never
/// across a test body, so a test that panics releases the lock as its guard drops and cannot
/// poison it.
/// Holds a [`SerialLock`] until dropped.
pub(crate) struct SerialGuard(&'static SerialLock);

impl Drop for SerialGuard {
    fn drop(&mut self) {
        let mut busy = self
            .0
            .busy
            .lock()
            .expect("serial lock poisoned: it is never held across a test");
        *busy = false;
        self.0.free.notify_one();
    }
}
