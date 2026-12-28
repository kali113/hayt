//! Threads that sleep until a fence's value changes, and the wake [`crate::fence::set`] gives them.
//!
//! A title may read a fence's value straight from memory (`ID3D12Fence` slot 0x60 hands out the address). Then no call
//! of ours tells us that it waits, and its own wait looks again and again. Always on in this A/B branch (the hook in
//! `apps/hayt/src/fence_sleep.rs`). With nobody asleep a fence's Signal costs one barrier and one load more.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};

/// Threads asleep in [`until_changed`], or about to be.
static ASLEEP: AtomicU32 = AtomicU32::new(0);

/// Sleeps until `value` is not `seen` any more and a fence's Signal said so, at most `ms`. True: woken, or the value had
/// changed already. False: the time ran out. A wake can come early, so the caller reads the value again.
#[cfg(windows)]
pub fn until_changed(value: &AtomicU64, seen: u64, ms: u32) -> bool {
    use windows_sys::Win32::System::Threading::WaitOnAddress;
    ASLEEP.fetch_add(1, Ordering::SeqCst);
    fence(Ordering::SeqCst);
    // SAFETY: both are eight aligned bytes that live through the call.
    let woken = unsafe { WaitOnAddress(value.as_ptr().cast(), (&raw const seen).cast(), 8, ms) } != 0;
    ASLEEP.fetch_sub(1, Ordering::SeqCst);
    woken
}

/// `value` was just stored: whoever sleeps on it looks again.
#[inline]
pub(crate) fn changed(value: &AtomicU64) {
    fence(Ordering::SeqCst);
    if ASLEEP.load(Ordering::Relaxed) != 0 {
        #[cfg(windows)]
        // SAFETY: only the address is used.
        unsafe {
            windows_sys::Win32::System::Threading::WakeByAddressAll(value.as_ptr().cast())
        };
    }
    #[cfg(not(windows))]
    let _ = value;
}
