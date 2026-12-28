//! A write announced to the watch ([`super::Writing`]) takes the locks of its
//! stripes only where a block is guarded or a protection call may be under
//! way. DirectStorage announces each piece it streams, up to ~170 a frame in
//! the city, and most land where nothing is guarded.
//!
//! On by default; `HAYT_WATCH_QUIET=0` leaves the old always-locked behaviour.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

static ON: AtomicBool = AtomicBool::new(true);
/// Announced writes that found nothing to open, and that did not.
static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Reads the switch. `1` (default) on, `0` off.
pub(crate) fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let on = !std::env::var("HAYT_WATCH_QUIET")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "0" | "false" | "off" | "no"));
        if !on {
            tracing::info!("HAYT_WATCH_QUIET=0: announced writes always lock their stripes");
        }
        ON.store(on, Relaxed);
    });
}

pub(super) fn on() -> bool {
    #[cfg(test)]
    {
        let t = TEST_ON.get();
        if t.is_some() {
            return t.unwrap();
        }
    }
    init();
    ON.load(Relaxed)
}

pub(super) fn count(none: bool) {
    COUNTS[usize::from(!none)].fetch_add(1, Relaxed);
}

#[cfg(test)]
thread_local! {
    static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests: the switch for the calling thread. Returns nothing-to-open count so far.
#[cfg(test)]
pub(super) fn set(on: bool) -> u64 {
    TEST_ON.set(Some(on));
    COUNTS[0].load(Relaxed)
}

#[cfg(test)]
pub(super) fn reset() {
    TEST_ON.set(None);
}
