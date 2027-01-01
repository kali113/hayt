//! The title's wait for a fence sleeps until the fence moves (always on in this A/B branch).
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//!
//! At the end of a frame the title's render thread waits for the GPU's fence of an earlier one: it reads the value from
//! memory and looks again after short sleeps. Here the thread looks a few times and then sleeps on the value
//! (`hayt_gpu::fence_sleep`); the fence's Signal wakes it. Should a value ever change without a Signal of ours, it is
//! seen after [`LONGEST_MS`].
//!
//! Every other kind of wait goes to the title's function: a wait with a context or a compare function of its own, a
//! fence without an address, and a value of all ones (a lost device).

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// The wait `(fence, expected, how, mode)`: eight pushes and `sub rsp, 58h`; the detour moves the first three pushes.
const WAIT_AT: usize = 0x4FB_0AD0;
const WAIT_ENTRY: [u8; 16] =
    [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x58];
const MOVED: usize = 6;
/// The compare function nearly every wait names: reached or not, over 56 bits.
const DEFAULT_COMPARE: usize = 0x10_A330;

/// Looks with a pause between them before the first sleep.
const LOOKS: u32 = 64;
/// The longest sleep before the thread looks again by itself.
const LONGEST_MS: u32 = 4;

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static COMPARE: AtomicUsize = AtomicUsize::new(0);

static ENDED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static SLEEPS: AtomicU64 = AtomicU64::new(0);
static TIMED_OUT: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum End {
    AtOnce,
    Looking,
    Slept,
    Title,
}

#[repr(C)]
struct How {
    context: usize,
    compare: usize,
}

/// As the title's default compare function: 56 bits, so that a counter may go round.
fn reached(value: u64, expected: u64) -> bool {
    value.wrapping_sub(expected) & 0x0080_0000_0000_0000 == 0
}

fn wait(value: &AtomicU64, expected: u64, mut sleep: impl FnMut(u64)) -> End {
    let look = || match value.load(Ordering::Acquire) {
        u64::MAX => Err(End::Title),
        now if reached(now, expected) => Err(End::AtOnce),
        now => Ok(now),
    };
    if let Err(end) = look() {
        return end;
    }
    for _ in 0..LOOKS {
        std::hint::spin_loop();
        match look() {
            Err(End::AtOnce) => return End::Looking,
            Err(end) => return end,
            Ok(_) => {}
        }
    }
    loop {
        match look() {
            Err(End::AtOnce) => return End::Slept,
            Err(end) => return end,
            Ok(seen) => sleep(seen),
        }
    }
}

/// # Safety
/// `fence` is null or a live fence of the title's and `how` null or what the title passes with it.
unsafe fn value_of<'a>(fence: *const c_void, how: *const How, compare: usize) -> Option<&'a AtomicU64> {
    if fence.is_null() || how.is_null() {
        return None;
    }
    // SAFETY: by contract; slot 12 of a fence's table gives its address.
    unsafe {
        if (*how).context != 0 || (*how).compare != compare {
            return None;
        }
        let table = *fence.cast::<*const usize>();
        let address: extern "system" fn(*const c_void) -> u64 = std::mem::transmute(*table.add(12));
        let at = address(fence);
        (at != 0 && at.is_multiple_of(8)).then(|| &*(at as *const AtomicU64))
    }
}

extern "system" fn waited(fence: *const c_void, expected: u64, how: *const How, mode: usize) {
    // SAFETY: the title's own arguments.
    let end = match unsafe { value_of(fence, how, COMPARE.load(Ordering::Relaxed)) } {
        None => End::Title,
        Some(value) => wait(value, expected, |seen| {
            SLEEPS.fetch_add(1, Ordering::Relaxed);
            #[cfg(windows)]
            if !hayt_gpu::fence_sleep::until_changed(value, seen, LONGEST_MS) {
                TIMED_OUT.fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(not(windows))]
            let _ = seen;
        }),
    };
    let n = ENDED[end as usize].fetch_add(1, Ordering::Relaxed) + 1;
    if end == End::Title {
        // SAFETY: the detour stored the title's function, of this signature, before the first call came here.
        let original: extern "system" fn(*const c_void, u64, *const How, usize) =
            unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
        original(fence, expected, how, mode);
    } else if end == End::Slept && (n == 1 || n.is_multiple_of(4096)) {
        let [at_once, looking, slept, title] = [0, 1, 2, 3].map(|i| ENDED[i].load(Ordering::Relaxed));
        tracing::info!(
            at_once,
            looking,
            slept,
            title,
            sleeps = SLEEPS.load(Ordering::Relaxed),
            timed_out = TIMED_OUT.load(Ordering::Relaxed),
            "fence sleep: how the title's fence waits ended"
        );
    }
}

/// # Safety
/// The title's image is mapped at `base` for `size` bytes and stays mapped; no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn install(base: usize, size: usize) {
    if size < WAIT_AT + WAIT_ENTRY.len() {
        tracing::warn!(size, "fence sleep: the image is too small to be the known build");
        return;
    }
    let at = base + WAIT_AT;
    // SAFETY: inside the image, by contract.
    if unsafe { std::slice::from_raw_parts(at as *const u8, WAIT_ENTRY.len()) } != WAIT_ENTRY {
        tracing::warn!("fence sleep: the title's code is not the code known; nothing placed");
        return;
    }
    COMPARE.store(base + DEFAULT_COMPARE, Ordering::Relaxed);
    // SAFETY: whole pushes at a function's entry, a hook of its signature, and no title thread yet.
    match unsafe { hayt_loader::detour(at, &WAIT_ENTRY[..MOVED], &[], waited as *const () as usize, &ORIGINAL) } {
        Ok(()) => println!("fence wait     sleeps until the GPU is done"),
        Err(e) => tracing::warn!("fence sleep: nothing placed: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_is_reached_as_the_title_compares() {
        assert!(reached(5, 5) && reached(6, 5) && !reached(4, 5));
        assert!(reached(3, 0x00FF_FFFF_FFFF_FFFE) && !reached(0x00FF_FFFF_FFFF_FFFE, 3));
    }

    #[test]
    fn a_wait_ends_as_soon_as_the_value_is_there() {
        let value = AtomicU64::new(9);
        assert_eq!(wait(&value, 9, |_| panic!("slept")), End::AtOnce);
        let mut sleeps = 0;
        let end = wait(&value, 12, |seen| {
            sleeps += 1;
            assert_eq!(seen, value.load(Ordering::Relaxed));
            value.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!((end, sleeps, value.load(Ordering::Relaxed)), (End::Slept, 3, 12));
    }

    #[test]
    fn a_lost_device_goes_to_the_title_before_and_during_a_wait() {
        let value = AtomicU64::new(u64::MAX);
        assert_eq!(wait(&value, 1, |_| panic!("slept")), End::Title);
        value.store(1, Ordering::Relaxed);
        assert_eq!(wait(&value, 2, |_| value.store(u64::MAX, Ordering::Relaxed)), End::Title);
    }

    extern "system" fn address(fence: *const c_void) -> u64 {
        // SAFETY: the test's fence: a table and the address after it.
        unsafe { *fence.cast::<u64>().add(1) }
    }

    #[test]
    fn only_plain_waits_are_ours() {
        let value = AtomicU64::new(4);
        let mut table = [0usize; 13];
        table[12] = address as *const () as usize;
        let fence_at = |at: u64| [table.as_ptr() as u64, at];
        let fence = fence_at(value.as_ptr() as u64);
        let find = |fence: &[u64; 2], context, compare| {
            // SAFETY: the test's own fence and arguments.
            unsafe { value_of(fence.as_ptr().cast(), &How { context, compare }, 0x77) }.map(AtomicU64::as_ptr)
        };
        assert_eq!(find(&fence, 0, 0x77), Some(value.as_ptr()));
        assert_eq!(find(&fence, 1, 0x77), None, "a context");
        assert_eq!(find(&fence, 0, 0x78), None, "another compare function");
        assert_eq!(find(&fence_at(0), 0, 0x77), None, "no address");
        assert_eq!(find(&fence_at(value.as_ptr() as u64 + 4), 0, 0x77), None, "not aligned");
        // SAFETY: nulls are allowed.
        assert!(unsafe { value_of(std::ptr::null(), &How { context: 0, compare: 0x77 }, 0x77) }.is_none());
        // SAFETY: as above.
        assert!(unsafe { value_of(fence.as_ptr().cast(), std::ptr::null(), 0x77) }.is_none());
    }
}

/// Which instructions touch the title's memory: x86's order must stay (`order_probe.rs`).
#[cfg(all(test, windows, target_arch = "arm64ec"))]
mod order_tests {
    use super::*;
    use crate::order_probe::Shared;

    #[test]
    fn a_fence_s_value_is_read_with_acquire() {
        let shared = Shared::new(1);
        // SAFETY: committed memory of ours.
        let value = unsafe { &*(shared.at as *const AtomicU64) };
        shared.assert_x86_order(1, || assert_eq!(wait(value, 0, |_| {}), End::AtOnce));
    }
}
