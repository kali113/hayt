//! `HAYT_SPIN_FIXES` (on unless `0`): less contention on three hot paths
//! of the title's own code, for the supported build only. Adapted from
//! earlier GPL-3.0-or-later projects (see NOTICE).
//!
//! 1. The critical section's spin phase retries a `lock cmpxchg` on the owner
//!    word every round, so every waiting core takes the cache line for itself.
//!    It now reads the word first and tries the exchange only when it reads
//!    free. The rounds, the slow wait after them and everything around the
//!    loop are the title's.
//! 2. The job queue's pop retries at once when it loses a race. It now goes
//!    through a `pause` first. Order and results are the title's.
//! 3. The frame allocator works out its alignment with several 64-bit `div`s
//!    an allocation. A detour does it without for power-of-two alignments (and
//!    with one for the 0x30 class), then moves the heap's state word with the
//!    exchange the title uses. What it does not cover, or cannot place, goes
//!    to the title's allocator as it was.
//!
//! The detour also waits, with `HAYT_TITLE_GUARDS` on, where a thread asks for
//! memory of a frame pool before the title's set-up has made it: the title ends
//! there with "no room". Adapted from earlier GPL-3.0-or-later projects (see
//! NOTICE).
//!
//! The first two are written over the title's own bytes at the same length:
//! no stub, no other register touched. Each of the three is compared byte for
//! byte before anything is written, and goes in or is left out on its own.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// The spin phase, from its `test ebp, ebp` to the slow wait.
#[cfg_attr(not(windows), allow(dead_code))]
const LOCK_SPIN: u32 = 0x4B8A;
/// ```text
/// test ebp, ebp / je slow / movabs r14, FREE
/// spin: mov rax, r14 / lock cmpxchg [rsi], r15 / je taken
///       call <pause; ret> / dec ebp / jne spin
/// ```
const LOCK_SPIN_OLD: [u8; 33] = [
    0x85, 0xED, 0x74, 0x1D, 0x49, 0xBE, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x4C, 0x89, 0xF0, 0xF0, 0x4C,
    0x0F, 0xB1, 0x3E, 0x74, 0x3D, 0xE8, 0x79, 0x6A, 0xF4, 0x04, 0xFF, 0xCD, 0x75, 0xED,
];
/// ```text
/// test ebp, ebp / je slow / or r14, -1 / shl r14, 32
/// spin: mov rax, [rsi] / cmp rax, r14 / jne held
///       lock cmpxchg [rsi], r15 / je taken
/// held: pause / dec ebp / jne spin
/// ```
/// The slow wait loads r14 again and reads neither rax nor the flags.
const LOCK_SPIN_NEW: [u8; 33] = [
    0x85, 0xED, 0x74, 0x1D, 0x49, 0x83, 0xCE, 0xFF, 0x49, 0xC1, 0xE6, 0x20, 0x48, 0x8B, 0x06, 0x4C, 0x39, 0xF0, 0x75,
    0x07, 0xF0, 0x4C, 0x0F, 0xB1, 0x3E, 0x74, 0x3A, 0xF3, 0x90, 0xFF, 0xCD, 0x75, 0xEB,
];

/// The pop of the 2048-slot job queue, with the padding after it.
#[cfg_attr(not(windows), allow(dead_code))]
const JOB_POP: u32 = 0x4D9_DA60;
const JOB_POP_OLD: [u8; 80] = [
    0x8B, 0x41, 0x04, 0x41, 0x89, 0xC0, 0x89, 0xC2, 0x41, 0x81, 0xE0, 0xFF, 0x07, 0x00, 0x00, 0x8D, 0x42, 0x01, 0x46,
    0x8B, 0x4C, 0x81, 0x08, 0x41, 0x39, 0xC1, 0x75, 0x20, 0x89, 0xD0, 0xF0, 0x44, 0x0F, 0xB1, 0x49, 0x04, 0x39, 0xC2,
    0x75, 0xDB, 0x4A, 0x8B, 0x84, 0xC1, 0x08, 0x20, 0x00, 0x00, 0x81, 0xC2, 0x00, 0x08, 0x00, 0x00, 0x42, 0x89, 0x54,
    0x81, 0x08, 0xC3, 0x79, 0xC2, 0x31, 0xC0, 0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
    0xCC, 0xCC, 0xCC, 0xCC,
];
/// The same up to its first `ret`, but that a lost exchange goes to `lost`;
/// the tail is new and runs into the padding:
/// ```text
/// 3C unready: js empty / pause / jmp <read the position again>
/// 42 lost:    pause / jmp <retry with the position the exchange found>
/// 46 empty:   xor eax, eax / ret
/// ```
const JOB_POP_NEW: [u8; 80] = {
    let mut code = JOB_POP_OLD;
    code[0x27] = 0x1A;
    let tail = [0x78, 0x08, 0xF3, 0x90, 0xEB, 0xBE, 0xF3, 0x90, 0xEB, 0xBD, 0x31, 0xC0, 0xC3];
    let mut i = 0;
    while i < tail.len() {
        code[0x3C + i] = tail[i];
        i += 1;
    }
    code
};

/// `frame_alloc(size, from the top, class, alignment, heap) -> address`.
#[cfg_attr(not(windows), allow(dead_code))]
const FRAME_ALLOC: usize = 0x3_1E30;
/// Eight pushes ; sub rsp, 38h.
#[cfg_attr(not(windows), allow(dead_code))]
const FRAME_ALLOC_ENTRY: [u8; 16] =
    [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x38];
/// The `lea`s by which its body finds its tables, in the order of [`TABLES`].
const FRAME_ALLOC_TABLES: [(usize, [u8; 7]); 5] = [
    (0x3_1E45, [0x48, 0x8D, 0x15, 0x74, 0x67, 0x1D, 0x06]),
    (0x3_1EB2, [0x48, 0x8D, 0x0D, 0xE7, 0xC3, 0x77, 0x07]),
    (0x3_1EB9, [0x48, 0x8D, 0x35, 0x50, 0xC4, 0x77, 0x07]),
    (0x3_1ECE, [0x48, 0x8D, 0x0D, 0xFB, 0xC2, 0x77, 0x07]),
    (0x3_1EE0, [0x48, 0x8D, 0x05, 0x59, 0xC4, 0x77, 0x07]),
];

/// The title's tables: a class's alignment (u64), then a heap's bias (u32),
/// base (u64), buffer (the first u64 of 0x18 bytes) and state word (u64).
static TABLES: [AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5];
static FRAME_ALLOC_ORIGINAL: AtomicUsize = AtomicUsize::new(0);

/// Where a `lea` at `at` points, both as offsets in the image.
fn lea_target(at: usize, lea: &[u8; 7]) -> usize {
    (at + 7).wrapping_add_signed(i32::from_le_bytes([lea[3], lea[4], lea[5], lea[6]]) as isize)
}

/// Whether to wait for a pool that is not made yet (`HAYT_TITLE_GUARDS`).
static AWAIT_POOLS: AtomicBool = AtomicBool::new(false);
/// The title's pools.
const HEAPS: usize = 6;
/// How long to wait for the set-up, and then for the last word it writes.
const SETUP_WAIT: Duration = Duration::from_secs(10);
const LAST_WORD_WAIT: Duration = Duration::from_secs(1);

/// The set-up writes every pool's state word first, then pool by pool its
/// base and, after it, its buffer. A pool with no base is not made: wait for
/// both, before any of its words is used. Whether it had to wait.
fn await_pool(base: &AtomicU64, buffer: &AtomicU64, most: Duration, then: Duration) -> bool {
    let written = |word: &AtomicU64, most: Duration| {
        let from = Instant::now();
        loop {
            if word.load(Ordering::Acquire) != 0 {
                return true;
            }
            if from.elapsed() >= most {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    if base.load(Ordering::Acquire) != 0 {
        return false;
    }
    if written(base, most) {
        written(buffer, then);
    }
    true
}

/// The least common multiple of a class's alignment and the caller's, for the
/// pairs the title's table and callers make; `None` leaves it to the title.
fn common_alignment(class: u64, caller: u64) -> Option<u64> {
    if !caller.is_power_of_two() || caller > 1 << 24 {
        return None;
    }
    match class {
        0x30 => Some(caller.max(16) * 3),
        _ if class.is_power_of_two() && class <= 1 << 24 => Some(class.max(caller)),
        _ => None,
    }
}

fn remainder(x: u64, align: u64) -> u64 {
    if align.is_power_of_two() { x & (align - 1) } else { x % align }
}

/// Takes `size` bytes from a heap's state word (low half: the end of what is
/// taken from the bottom; high half: the start of what is taken from the
/// top), so that `delta` + the offset is aligned. `None`, with nothing
/// written, where it does not fit or an offset leaves the positive `i32`s the
/// title compares.
fn take(state: &AtomicU64, size: u32, from_top: bool, delta: u64, align: u64) -> Option<u32> {
    const MOST: u64 = i32::MAX as u64;
    let mut seen = state.load(Ordering::Acquire);
    loop {
        let (bottom, top) = (seen & 0xFFFF_FFFF, seen >> 32);
        if top > MOST || bottom > top {
            return None;
        }
        let (at, next) = if from_top {
            let below = top.checked_sub(u64::from(size))? & !0x7F;
            let at = below.checked_sub(remainder(delta.wrapping_add(below), align))?;
            if at < bottom {
                return None;
            }
            (at, at << 32 | bottom)
        } else {
            let over = remainder(delta.wrapping_add(bottom), align);
            let at = if over == 0 { bottom } else { bottom + (align - over) };
            let end = at + u64::from(size);
            if end > top {
                return None;
            }
            (at, top << 32 | end)
        };
        match state.compare_exchange_weak(seen, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Some(at as u32),
            Err(now) => {
                std::hint::spin_loop();
                seen = now;
            }
        }
    }
}

type FrameAlloc = unsafe extern "system" fn(u64, u64, u64, u64, u64) -> u64;

/// In place of the frame allocator. The title reads `size`, `class` and
/// `heap` as 32 bits and `from_top` as 8.
#[cfg_attr(not(windows), allow(dead_code))]
unsafe extern "system" fn frame_alloc(size: u64, from_top: u64, class: u64, align: u64, heap: u64) -> u64 {
    let [classes, biases, bases, buffers, states] = TABLES.each_ref().map(|t| t.load(Ordering::Relaxed));
    let at = heap as u32 as usize;
    if at < HEAPS && AWAIT_POOLS.load(Ordering::Relaxed) {
        // SAFETY: the title's own tables, at a pool it has.
        let (base, buffer) = unsafe {
            (AtomicU64::from_ptr((bases + at * 8) as *mut u64), AtomicU64::from_ptr((buffers + at * 0x18) as *mut u64))
        };
        if await_pool(base, buffer, SETUP_WAIT, LAST_WORD_WAIT) {
            tracing::info!("title guards: a thread asked frame pool {at} for memory before the title made it, and waited");
        }
    }
    // SAFETY: the title's own tables, set before the detour was placed, read
    // at the class and heap it passes, as its allocator reads them.
    let (class_align, delta, base, state) = unsafe {
        // Acquire, as the title's x86 loads: the thread that sets a frame's heaps up writes these.
        let long = |at: usize| AtomicU64::from_ptr(at as *mut u64).load(Ordering::Acquire);
        let base = long(bases + at * 8);
        let bias = u64::from(AtomicU32::from_ptr((biases + at * 4) as *mut u32).load(Ordering::Acquire));
        let buffer = long(buffers + at * 0x18);
        (
            long(classes + class as u32 as usize * 8),
            bias.wrapping_add(base).wrapping_sub(buffer),
            base,
            AtomicU64::from_ptr((states + at * 8) as *mut u64),
        )
    };
    let taken = common_alignment(class_align, align)
        .and_then(|align| take(state, size as u32, from_top as u8 != 0, delta, align));
    match taken {
        Some(offset) => base.wrapping_add(u64::from(offset)),
        // SAFETY: stored before the detour was placed, never changed after;
        // the allocator as it was, with its own arguments.
        None => unsafe {
            let original: FrameAlloc = std::mem::transmute(FRAME_ALLOC_ORIGINAL.load(Ordering::Acquire));
            original(size, from_top, class, align, heap)
        },
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
fn asked(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off" | "false" | "no"))
}

/// Places the three in the image at `base` unless `HAYT_SPIN_FIXES=0`, each
/// where the bytes it replaces match.
///
/// # Safety
/// `base` is the mapped title image; no title thread runs yet.
#[cfg(windows)]
pub unsafe fn install(base: usize) {
    if !asked(std::env::var("HAYT_SPIN_FIXES").ok().as_deref()) {
        return;
    }
    let lock = hayt_loader::patch_code(base as u64, LOCK_SPIN, &LOCK_SPIN_OLD, &LOCK_SPIN_NEW);
    let pop = hayt_loader::patch_code(base as u64, JOB_POP, &JOB_POP_OLD, &JOB_POP_NEW);
    let guards = std::env::var("HAYT_TITLE_GUARDS").ok();
    AWAIT_POOLS.store(crate::title_guards::wanted(guards.as_deref()), Ordering::Relaxed);
    // SAFETY: the caller's promise.
    let alloc = unsafe { replace_frame_alloc(base) };
    let line = |on: bool| if on { "on" } else { "left out (other bytes)" };
    println!(
        "spin fixes     lock spin {}, job queue pop {}, frame allocator {}",
        line(lock),
        line(pop),
        match &alloc {
            Ok(()) => "on",
            Err(why) => why,
        }
    );
}

#[cfg(not(windows))]
pub unsafe fn install(_base: usize) {}

/// # Safety
/// As [`install`].
#[cfg(windows)]
unsafe fn replace_frame_alloc(base: usize) -> Result<(), String> {
    for (table, (at, lea)) in TABLES.iter().zip(&FRAME_ALLOC_TABLES) {
        // SAFETY: inside the mapped image.
        if unsafe { std::slice::from_raw_parts((base + at) as *const u8, 7) } != lea {
            return Err("left out (other bytes)".to_owned());
        }
        table.store(base + lea_target(*at, lea), Ordering::Relaxed);
    }
    // SAFETY: the allocator's first instructions, compared by `detour`: whole,
    // with no RIP-relative operand, and no branch lands in them. The hook has
    // its signature; no title thread runs.
    unsafe {
        hayt_loader::detour::detour(
            base + FRAME_ALLOC,
            &FRAME_ALLOC_ENTRY,
            &[],
            frame_alloc as *const () as usize,
            &FRAME_ALLOC_ORIGINAL,
        )
    }
    .map_err(|e| format!("left out ({e})"))
}

#[cfg(test)]
mod tests;

/// Which instructions touch the title's memory: x86's order must stay (`order_probe.rs`).
#[cfg(all(test, windows, target_arch = "arm64ec"))]
mod order_tests {
    use super::*;
    use crate::order_probe::Shared;

    #[test]
    fn the_frame_allocator_reads_its_tables_and_takes_in_x86_s_order() {
        let shared = Shared::new(5);
        let tables: [usize; 5] = std::array::from_fn(|n| shared.at + n * 0x1_0000);
        let [classes, _, _, _, states] = tables;
        // SAFETY: committed memory of ours.
        unsafe { ((classes as *mut u64).write(16), (states as *mut u64).write(0x1_0000 << 32)) };
        for (table, at) in TABLES.iter().zip(tables) {
            table.store(at, Ordering::Relaxed);
        }
        // Class, bias, base, buffer and the state, which is read and then exchanged.
        // SAFETY: the tables above.
        shared.assert_x86_order(6, || assert_eq!(unsafe { frame_alloc(32, 0, 0, 16, 0) }, 0));
    }
}
