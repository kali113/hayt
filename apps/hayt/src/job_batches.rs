//! Room for more batches of jobs at once (always on in this A/B branch, 4×, no switch).
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//!
//! Whoever cuts work into many jobs takes a note for the batch from a pool the title makes once,
//! at the start; the last of the batch's jobs to end gives it back. With none left the title ends
//! itself. On a busy computer batches can last longer; this multiplies that pool's size by 4
//! (capped at 4096 notes = 154 MiB virtual, never touched before used).

use std::sync::atomic::{AtomicUsize, Ordering};

/// Always-on multiplier for this A/B branch (no env switch).
const TIMES: u32 = 4;

/// `call title+0x50C_EF40`, which knows the sizes of all the title's pools.
const ASKS: usize = 0x5AD_A160;
const CALL: [u8; 5] = [0xE8, 0xDB, 0x4D, 0x5F, 0xFF];
const SIZES: usize = 0x50C_EF40;
/// This pool's name there.
const POOL: u32 = 0x2B86_8553;
/// 154 MiB of notes.
const MOST: u32 = 4096;

type Sizes = extern "system" fn(usize, u32, u32, u32) -> u32;
static ENGINES: AtomicUsize = AtomicUsize::new(0);

/// Never fewer than the title asks for.
fn larger(notes: u32, times: u32) -> u32 {
    notes.saturating_mul(times).min(MOST).max(notes)
}

extern "system" fn size(table: usize, buckets: u32, pool: u32, usual: u32) -> u32 {
    // SAFETY: stored before the call was changed: the title's function, with its own arguments.
    let engines: Sizes = unsafe { std::mem::transmute(ENGINES.load(Ordering::Acquire)) };
    let its = engines(table, buckets, pool, usual);
    if pool != POOL {
        return its;
    }
    let ours = larger(its, TIMES);
    tracing::info!("job batches: room for {ours} at once, the title's own number is {its}");
    ours
}

/// # Safety
/// `base` is the mapped title image; no title thread runs yet.
pub(super) unsafe fn install(base: usize) {
    ENGINES.store(base + SIZES, Ordering::Release);
    #[cfg(windows)]
    // SAFETY: a direct call of the image, whose bytes `call_site` compares;
    // the hook has the signature of the function called there.
    match unsafe { hayt_loader::call_site(base + ASKS, &CALL, size as *const () as usize) } {
        Ok(()) => println!("job batches    room for {TIMES} times as many"),
        Err(why) => println!("job batches    as the title has them: {why}"),
    }
    #[cfg(not(windows))]
    let _ = base;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_call_is_of_the_function_that_knows_the_sizes() {
        let far = i32::from_le_bytes(CALL[1..].try_into().unwrap());
        assert_eq!((CALL[0], (ASKS + CALL.len()).wrapping_add_signed(far as isize)), (0xE8, SIZES));
    }

    #[test]
    fn the_pool_grows_within_bounds() {
        assert_eq!([larger(100, 4), larger(100, 1), larger(2000, 4), larger(5000, 4)], [400, 100, MOST, 5000]);
        assert_eq!(larger(u32::MAX, 2), u32::MAX);
    }

    #[test]
    fn only_this_pool_becomes_larger() {
        extern "system" fn engine(table: usize, buckets: u32, _pool: u32, usual: u32) -> u32 {
            assert_eq!((table, buckets), (0x1234, 7));
            usual + 99
        }
        ENGINES.store(engine as *const () as usize, Ordering::Release);
        assert_eq!(size(0x1234, 7, POOL ^ 1, 1), 100);
        assert_eq!(size(0x1234, 7, POOL, 1), 400);
    }
}
