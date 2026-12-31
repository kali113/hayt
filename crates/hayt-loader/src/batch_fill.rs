//! The title's fill of its batch lists with plain stores (always on, no switch). Adapted from earlier GPL-3.0-or-later
//! projects (see NOTICE).
//!
//! For every batch that the GPU culls, the title writes one 32-bit value N times, once per 64 instances. Its compiler
//! made one loop of it (+0x25d88cd) that stores eight lanes a turn through a mask, also where the mask is full. Such a
//! store cannot be resumed after a write fault, so [`crate::masked`] sends every turn through a trampoline that tests
//! and copies lane by lane. The loop here writes the same values at the same places without a mask, in the bytes of the
//! old one: no jump away, no call.
//!
//! Goes in before [`crate::masked::patch`], which leaves alone a store that is no longer there.

use crate::detour::{DetourError, patch};

/// The last three instructions before the loop: 0 in RAX, the value in all of YMM0, and a number the old loop's mask
/// needs. Then the loop, then `jmp +2; xor ecx, ecx`, the second for an N of 0, which never reaches the loop.
const AT: usize = 0x25d_88c2;
const CODE: [u8; BEFORE + LOOP + AFTER] = [
    0x31, 0xc0, 0xc4, 0xe2, 0x7d, 0x58, 0xc0, 0xc5, 0xf5, 0xef, 0xcf, // before
    0xc4, 0xe1, 0xf9, 0x6e, 0xd0, 0xc4, 0xe2, 0x7d, 0x59, 0xd2, 0xc5, 0xed, 0xeb, 0xdc, 0xc5, 0xed, 0xeb, 0xd5, 0xc5,
    0xed, 0xef, 0xd7, 0xc5, 0xe5, 0xef, 0xdf, 0xc4, 0xe2, 0x6d, 0x37, 0xd1, 0xc4, 0xe2, 0x65, 0x37, 0xd9, 0xc5, 0xe5,
    0x6b, 0xd2, 0xc5, 0xbd, 0xef, 0xd2, 0xc4, 0xe3, 0x7d, 0x39, 0xd3, 0x01, 0xc5, 0xe9, 0x6b, 0xd3, 0xc5, 0xf9, 0x70,
    0xd2, 0xd8, 0xc4, 0xe2, 0x7d, 0x33, 0xd2, 0xc5, 0xed, 0x72, 0xf2, 0x1f, 0xc4, 0xc2, 0x6d, 0x8e, 0x04, 0x86, 0x48,
    0x83, 0xc0, 0x08, 0x48, 0x39, 0xc2, 0x75, 0xac, // the loop
    0xeb, 0x02, 0x31, 0xc9, // after
];
const BEFORE: usize = 11;
const LOOP: usize = 84;
const AFTER: usize = 4;

/// N is in RCX (at least 1, its high half 0), the list in R14. Eight numbers at a time while eight are left, then one at
/// a time, at rising addresses and nothing at or past N. Changes RAX, RDX and the flags, as the title's loop does. Each
/// eight are two stores of 16 bytes: Rosetta cannot resume one of 32 that faults in its second page ([`crate::wide`]).
/// Both ways out lead past the four bytes after the title's loop.
const PLAIN: [u8; 52] = [
    0x48, 0x89, 0xca, // mov rdx, rcx
    0x48, 0x83, 0xe2, 0xf8, // and rdx, -8
    0x74, 0x16, // je rest
    0xc4, 0xc1, 0x7a, 0x7f, 0x04, 0x86, // eight: vmovdqu [r14+rax*4], xmm0
    0xc4, 0xc1, 0x7a, 0x7f, 0x44, 0x86, 0x10, // vmovdqu [r14+rax*4+16], xmm0
    0x48, 0x83, 0xc0, 0x08, // add rax, 8
    0x48, 0x39, 0xd0, // cmp rax, rdx
    0x75, 0xea, // jne eight
    0x48, 0x39, 0xc8, // rest: cmp rax, rcx
    0x74, 0x34, // je out
    0xc4, 0xc1, 0x79, 0x7e, 0x04, 0x86, // one: vmovd [r14+rax*4], xmm0
    0x48, 0xff, 0xc0, // inc rax
    0x48, 0x39, 0xc8, // cmp rax, rcx
    0x75, 0xf2, // jne one
    0xeb, 0x24, // jmp out
];

/// The bytes of the title's loop with ours in them, and traps, never run, behind.
fn plain_loop() -> [u8; LOOP] {
    let mut new = [0xcc; LOOP];
    new[..PLAIN.len()].copy_from_slice(&PLAIN);
    new
}

/// Puts the loop in; `size` is the image's. In another build the title's code stays as it is.
///
/// # Safety
/// The title's image is mapped at `base` for `size` bytes and stays mapped; no thread runs its code yet.
pub unsafe fn install(base: usize, size: usize) {
    // SAFETY: the caller's promise.
    match unsafe { put_in(base, size) } {
        Ok(()) => tracing::info!("batch lists: the title's fill writes with plain stores"),
        Err(e) => tracing::warn!("batch lists: the title's fill left as it is: {e}"),
    }
}

/// # Safety
/// As [`install`].
unsafe fn put_in(base: usize, size: usize) -> Result<(), DetourError> {
    let at = base.wrapping_add(AT);
    if size < AT + CODE.len() {
        return Err(DetourError::OtherCode(at));
    }
    // SAFETY: inside the image, by the check above and the caller's promise. The loop's first byte is the only one of it
    // that anything jumps to, and the jump is the loop's own.
    unsafe {
        if std::slice::from_raw_parts(at as *const u8, CODE.len()) != CODE {
            return Err(DetourError::OtherCode(at));
        }
        patch(at + BEFORE, &CODE[BEFORE..BEFORE + LOOP], &plain_loop())
    }
}

#[cfg(test)]
mod tests;
