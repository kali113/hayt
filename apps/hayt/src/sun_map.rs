//! The sun's shadow map keeps its full size (always on, every Apple GPU family).
//!
//! In some scenes, with a low sun and just after the world is entered, the title draws the sun's shadows into a map of
//! half the size, and they get blocky. It asks one function each frame whether to, and nothing else calls it. The
//! function still runs, for what it keeps for itself, and its answer is no. The map of the full size exists in any case,
//! so no memory is added; filling and reading it takes more GPU time than the half one, which has not been measured.
//!
//! The function's first bytes are compared before anything is written; other code is left alone.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

/// The function's entry: `push rsi; push rdi; sub rsp, 58h`.
#[cfg(windows)]
const HALF: (usize, [u8; 6]) = (0x328_2450, [0x56, 0x57, 0x48, 0x83, 0xEC, 0x58]);
/// Its one caller, a call.
const CALLER: usize = 0x146_E483;

/// Whether `code`, at `at`, is a call of the function at `to`.
fn calls(code: &[u8], at: usize, to: usize) -> bool {
    matches!(code, &[0xE8, a, b, c, d]
        if (at + 5).checked_add_signed(i32::from_le_bytes([a, b, c, d]) as isize) == Some(to))
}

#[cfg(windows)]
mod site {
    use std::ffi::c_void;
    use std::sync::Once;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TITLE: AtomicUsize = AtomicUsize::new(0);

    extern "system" fn half(manager: *const c_void) -> u8 {
        // SAFETY: the title's function, stored before the first call could come here.
        let title: extern "system" fn(*const c_void) -> u8 = unsafe { std::mem::transmute(TITLE.load(Ordering::Acquire)) };
        if title(manager) != 0 {
            static ONCE: Once = Once::new();
            ONCE.call_once(|| tracing::info!("sun map: the title asked for the half size, the full one stays"));
        }
        0
    }

    /// # Safety
    /// As [`super::install`].
    pub(super) unsafe fn place(base: usize, size: usize) -> Result<(), String> {
        let (at, entry) = super::HALF;
        if at + entry.len() > size || super::CALLER + 5 > size {
            return Err("the image is too small".to_owned());
        }
        // SAFETY: inside the mapped image, checked above.
        if !super::calls(unsafe { std::slice::from_raw_parts((base + super::CALLER) as *const u8, 5) }, super::CALLER, at) {
            return Err("its code is not the one expected".to_owned());
        }
        // SAFETY: by the contract; the loader compares the bytes, which are whole instructions with no operand relative
        // to their place, and the hook has the function's signature.
        unsafe { hayt_loader::detour(base + at, &entry, &[], half as *const () as usize, &TITLE) }.map_err(|e| e.to_string())
    }
}

/// # Safety
/// `base` is the mapped title image of `size` bytes; no title thread runs yet.
#[cfg(windows)]
pub(super) unsafe fn install(base: usize, size: usize) {
    // SAFETY: by the contract.
    match unsafe { site::place(base, size) } {
        Ok(()) => println!("sun map        never at half its size"),
        Err(why) => println!("sun map        left as the title has it: {why}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_call_of_that_function_counts() {
        const HALF: usize = 0x328_2450;
        let mut code = [0xE8, 0, 0, 0, 0];
        code[1..].copy_from_slice(&((HALF as i64 - (CALLER as i64 + 5)) as i32).to_le_bytes());
        assert!(calls(&code, CALLER, HALF));
        assert!(!calls(&code, CALLER + 1, HALF) && !calls(&code[..4], CALLER, HALF));
        code[0] = 0xE9;
        assert!(!calls(&code, CALLER, HALF));
    }
}
