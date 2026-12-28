//! Local shadow denoiser patch: the 3x3 sum divided by 9, ported from an earlier
//! GPL-3.0-or-later project (see NOTICE).
//!
//! Two compute programs (the Poisson-disc shadow mask denoiser and its Packed twin) sum
//! a stride-2 3x3 neighbourhood and never divide by 9, so a lit sum overflows the six
//! shadow bits into the two penumbra bits. The last add of the sum branches to a tail in
//! the `s_code_end` padding behind `s_endpgm`, which adds, multiplies by 1/9 and branches
//! back. A program that differs in any of the five shipped words is left as it is.

use std::cell::Cell;

use crate::NativeProgram;

/// 1/9 as f32 bits.
const NINTH: u32 = 0x3DE3_8E39;
/// `s_code_end`: the padding behind `s_endpgm`.
const CODE_END: u32 = 0xBF9F_0000;

/// `s_branch` from `at` to `to`.
const fn branch(at: usize, to: usize) -> u32 {
    0xBF82_0000 | (((to as i32 - (at as i32 + 4)) / 4) as u16 as u32)
}

/// (byte offset, the shipped word, ours).
type Words = [(usize, u32, u32); 5];

const fn words(at: usize, add: u32, tail: usize, mul: u32) -> Words {
    [
        (at, add, branch(at, tail)),
        (tail, CODE_END, add),
        (tail + 4, CODE_END, mul),
        (tail + 8, CODE_END, NINTH),
        (tail + 12, CODE_END, branch(tail + 12, at + 4)),
    ]
}

struct Fix {
    /// The first 16 hex digits of the container's BLAKE3, as the shader cache names it.
    hash: &'static str,
    /// The length and the FNV-1a of its code as stored.
    len: usize,
    fnv: u64,
    words: Words,
}

const FIXES: &[Fix] = &[
    Fix {
        hash: "b1eb5db361c10621",
        len: 10_496,
        fnv: 0x6710_0126_c28c_052f,
        words: words(0x27a0, 0x0618_2B16, 0x2808, 0x1018_18FF),
    },
    Fix {
        hash: "c07823591d4c66c0",
        len: 10_624,
        fnv: 0xf813_6a28_f2ce_1911,
        words: words(0x2820, 0x060C_2D18, 0x2888, 0x100C_0CFF),
    },
];

thread_local! {
    /// Whether this thread's translations take the fix.
    static ON: Cell<bool> = const { Cell::new(false) };
    /// The program whose words were not the shipped ones, left as it is (for the caller's log).
    static REFUSED: Cell<Option<&'static str>> = const { Cell::new(None) };
    /// Whether the words were verified and the patch written in this translation.
    static APPLIED: Cell<bool> = const { Cell::new(false) };
}

/// The hash of a denoiser program that was matched by length and FNV-1a but not patched
/// because its words differ (taken once); the caller logs it.
pub fn take_refusal() -> Option<&'static str> {
    REFUSED.take()
}

/// Runs `f` with the denoiser patch on or off for what it translates; the setting before
/// is put back when `f` returns or unwinds. Whether the code really changed is reported
/// once by [`take_denoise_applied`].
pub fn with_shadow_denoise<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            ON.set(self.0);
        }
    }
    APPLIED.set(false);
    let _restore = Restore(ON.replace(on));
    f()
}

/// Whether a patch was really written since the last [`with_shadow_denoise`] (taken once):
/// the caller logs the change only then.
pub fn take_denoise_applied() -> bool {
    APPLIED.replace(false)
}

/// Whether the denoiser patch is for the program whose container has the BLAKE3 `hash` (its
/// first 16 hex digits): the shader cache keys its translation apart.
pub fn shadow_denoise_for(hash: &str) -> bool {
    FIXES.iter().any(|f| f.hash == hash)
}

fn code_key(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3))
}

/// Whether `f` was verified and patched over `code`; leaves `code` as it is otherwise.
fn patch(f: &Fix, code: &mut [u8]) -> bool {
    if code.len() != f.len || code_key(code) != f.fnv {
        return false;
    }
    for &(at, old, _) in &f.words {
        if at + 4 > code.len() || u32::from_le_bytes(code[at..at + 4].try_into().unwrap()) != old {
            return false;
        }
    }
    for &(at, _, new) in &f.words {
        code[at..at + 4].copy_from_slice(&new.to_le_bytes());
    }
    APPLIED.set(true);
    true
}

/// The patches for `native`, in its console code before anything reads it. Nothing unless
/// [`with_shadow_denoise`] asks. A program of the right length whose FNV-1a matches one of
/// [`FIXES`] but whose words differ is left as it is; the caller logs the one line.
pub(super) fn apply(native: &mut NativeProgram) -> Option<&'static str> {
    if !ON.get() || !FIXES.iter().any(|f| f.len == native.code.len()) {
        return None;
    }
    let len = native.code.len();
    let fnv = code_key(&native.code);
    let mut refused = None;
    for f in FIXES.iter().filter(|f| (f.len, f.fnv) == (len, fnv)) {
        if patch(f, &mut native.code) {
            return Some(f.hash);
        }
        refused = Some(f.hash);
    }
    if let Some(hash) = refused {
        REFUSED.set(Some(hash));
    }
    refused
}

#[cfg(test)]
mod tests {
    use super::*;

    fn program_at(f: &Fix) -> Vec<u8> {
        let mut code = vec![0u8; f.len];
        for &(at, old, _) in &f.words {
            code[at..at + 4].copy_from_slice(&old.to_le_bytes());
        }
        code
    }

    #[test]
    fn the_fixes_fit_and_mismatches_leave_the_code_alone() {
        for f in FIXES {
            assert_eq!(f.words.len(), 5);
            assert_eq!((f.words[0].0 % 4, f.words[1].0 % 4), (0, 0));
            assert!(f.words.iter().all(|w| w.0 + 4 <= f.len));
            let at = f.words[0].0;
            let tail = f.words[1].0;
            assert_eq!(f.words[0].2, branch(at, tail));
            assert_eq!(f.words[1].2, f.words[0].1);
            assert_eq!(f.words[3].0, f.words[1].0 + 8);
            assert_eq!(f.words[4].2 & 0xFFFF_0000, 0xBF82_0000);
            // A word that differs is refused whole, not half written.
            let mut code = program_at(f);
            let at = f.words[4].0;
            code[at] ^= 0xFF;
            let before = code.clone();
            assert!(!patch_words(f, &mut code));
            assert_eq!(code, before);
            // The shipped words bring the branch back to the add.
            let mut code = program_at(f);
            assert!(patch_words(f, &mut code));
            assert_eq!(u32::from_le_bytes(code[f.words[0].0..f.words[0].0 + 4].try_into().unwrap()), f.words[0].2);
        }
        assert!(shadow_denoise_for(FIXES[0].hash));
        assert!(shadow_denoise_for(FIXES[1].hash));
        assert!(!shadow_denoise_for("0000000000000000"));
        assert!(!ON.get());
        assert!(with_shadow_denoise(true, || ON.get()));
        assert!(!ON.get());
        // Written words report applied; a refused one does not.
        let mut code = program_at(&FIXES[0]);
        let matching = Fix { len: code.len(), fnv: code_key(&code), ..FIXES[0] };
        assert!(with_shadow_denoise(true, || {
            assert!(patch(&matching, &mut code));
            take_denoise_applied()
        }));
        assert!(!take_denoise_applied());
        // A whole program whose words are not the shipped ones is refused, not applied.
        let mut native = NativeProgram {
            stage: crate::native::HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: crate::native::StageIo::None,
            code: program_at(&FIXES[1]),
        };
        native.code[FIXES[1].words[4].0] ^= 0xFF;
        assert!(!with_shadow_denoise(false, || {
            apply(&mut native);
            take_denoise_applied()
        }));
        assert!(!with_shadow_denoise(true, || {
            apply(&mut native);
            take_denoise_applied()
        }));
    }

    /// The words check of `patch`, without the code-length and FNV checks.
    fn patch_words(f: &Fix, code: &mut [u8]) -> bool {
        if code.len() != f.len {
            return false;
        }
        for &(at, old, _) in &f.words {
            if u32::from_le_bytes(code[at..at + 4].try_into().unwrap()) != old {
                return false;
            }
        }
        for &(at, _, new) in &f.words {
            code[at..at + 4].copy_from_slice(&new.to_le_bytes());
        }
        true
    }
}
