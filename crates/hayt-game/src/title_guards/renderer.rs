//! A pass whose objects are not there is left out when the title makes its
//! renderer anew.
//!
//! When an option that needs it is changed, the title makes its targets,
//! pools and passes again: a loop of 48 functions at a frame's end. One of
//! them makes a pass's four states from its render target and its effect, and
//! reads through both pointers without asking; with either missing the title
//! ends. It is left out while one is missing. The pass keeps the states its
//! last run made, which depend on the target's format and not on its size.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};

#[cfg(windows)]
use super::Title;
use super::{Known, to_say};

/// The function, which takes nothing, whole.
const PASS: Known = Known { at: 0x577_D3C0, len: 0x1A9, fnv: 0x62D7_FE3A_3F77_D134 };
/// What it runs through to, and where it reads the target's pointer.
const KNOWN: [Known; 3] = [
    PASS,
    Known { at: 0x577_D570, len: 0x11, fnv: 0x5CCF_6243_19BC_5B30 },
    Known { at: 0x577_D590, len: 8, fnv: 0x0DAF_DAF5_E10D_237E },
];
/// Its first four instructions, all `push`.
#[cfg(windows)]
const ENTRY: usize = 5;
/// The pointers to the pass's render target and to its effect.
const POINTERS: [usize; 2] = [0x7B9_7610, 0x861_5FE8];

static POINTERS_AT: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
/// For the tests that point the statics above at their own words: one at a time.
#[cfg(test)]
static TEST_TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// In front of the function: its caller gets what it answers, and 0 where it
/// is left out.
extern "system" fn pass() -> u64 {
    // SAFETY: two aligned words of the title's data, mapped with its image
    // and stored before the detour was placed.
    let there = POINTERS_AT.each_ref().map(|at| unsafe { &*(at.load(Relaxed) as *const AtomicUsize) }.load(Acquire) != 0);
    if there != [true; 2] {
        let count = LEFT_OUT.fetch_add(1, Relaxed) + 1;
        if to_say(count) {
            tracing::info!(count, target = there[0], effect = there[1], "title guards: a pass whose objects are not there keeps its states");
        }
        return 0;
    }
    // SAFETY: stored before the detour was placed: the function as it was.
    let original: extern "system" fn() -> u64 = unsafe { std::mem::transmute(ORIGINAL.load(Acquire)) };
    original()
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare_known(&KNOWN) }?;
    for (at, rva) in POINTERS_AT.iter().zip(POINTERS) {
        at.store(title.address(rva, 8)?, Relaxed);
    }
    let entry = title.address(PASS.at, ENTRY)?;
    // SAFETY: the image's own bytes; whole instructions of the function just
    // compared, with no relative operand and no branch back to them; the hook
    // has its signature.
    unsafe {
        let pushes = std::ptr::read_unaligned(entry as *const [u8; ENTRY]);
        hayt_loader::detour(entry, &pushes, &[], pass as *const () as usize, &ORIGINAL)
    }
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pass_runs_only_with_its_target_and_its_effect() {
        let _turn = TEST_TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        static THERE: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
        static RUNS: AtomicUsize = AtomicUsize::new(0);
        const ANSWER: u64 = 0xA5A5_0004_0000_0005;
        extern "system" fn title() -> u64 {
            RUNS.fetch_add(1, Relaxed);
            ANSWER
        }
        for (at, there) in POINTERS_AT.iter().zip(&THERE) {
            at.store(there.as_ptr() as usize, Relaxed);
        }
        ORIGINAL.store(title as *const () as usize, Relaxed);
        for (target, effect, runs, left_out) in [(0, 0, 0, 1), (8, 0, 0, 2), (0, 8, 0, 3), (8, 8, 1, 3)] {
            THERE[0].store(target, Relaxed);
            THERE[1].store(effect, Relaxed);
            assert_eq!(pass(), if target != 0 && effect != 0 { ANSWER } else { 0 });
            assert_eq!((RUNS.load(Relaxed), LEFT_OUT.load(Relaxed)), (runs, left_out), "{target} {effect}");
        }
    }

    #[test]
    fn what_is_compared_lies_in_one_function() {
        assert!(KNOWN.windows(2).all(|k| k[0].at + k[0].len <= k[1].at));
    }
}

/// Which instructions touch the title's memory: x86's order must stay (`order_probe.rs`).
#[cfg(all(test, windows, target_arch = "arm64ec"))]
mod order_tests {
    use super::*;
    use crate::order_probe::Shared;

    extern "system" fn title() -> u64 {
        1
    }

    #[test]
    fn a_pass_s_two_pointers_are_read_with_acquire() {
        let _turn = TEST_TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let shared = Shared::new(1);
        for (n, at) in POINTERS_AT.iter().enumerate() {
            // SAFETY: committed memory of ours.
            unsafe { ((shared.at + 64 * n) as *mut usize).write(8) };
            at.store(shared.at + 64 * n, Relaxed);
        }
        ORIGINAL.store(title as *const () as usize, Relaxed);
        shared.assert_x86_order(2, || assert_eq!(pass(), 1));
    }
}
