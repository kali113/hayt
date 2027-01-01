//! The take from one of the title's element pools stops the title when no
//! element is free or the pool has no memory. The same function has a way out
//! that answers null, which its callers test for; the stop is made a jump to
//! it. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

use super::Site;
#[cfg(windows)]
use super::Title;

/// `xor edi, edi; jmp` to the end, then the `int3` and the `xor edi, edi`
/// behind it.
const TRAP: Site = Site { at: 0xC3_263B, bytes: &[0x31, 0xFF, 0xE9, 0xA6, 0x00, 0x00, 0x00, 0xCC, 0x31, 0xFF] };
const STOP: usize = 7;
/// `jmp` back to the answer of null.
const BACK: [u8; 3] = [0xEB, 0xF7, 0xCC];

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&TRAP]) }?;
    // SAFETY: compared above; branches reach the `int3` alone, and the code
    // behind it was reached through it only.
    unsafe { hayt_loader::patch(title.base + TRAP.at + STOP, &TRAP.bytes[STOP..], &BACK) }.map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_jump_goes_to_the_answer_of_null() {
        assert_eq!((STOP + 2).wrapping_add_signed(BACK[1] as i8 as isize), 0);
        assert_eq!((TRAP.bytes[STOP], TRAP.bytes.len()), (0xCC, STOP + BACK.len()));
    }

    #[cfg(windows)]
    #[test]
    fn a_full_pool_answers_null() {
        use crate::title_guards::testing::Image;
        let image = Image::new(&[&TRAP]);
        // Where the answer goes: mov rax, rdi; pop rdi; ret
        image.write(TRAP.at + 7 + 0xA6, &[0x48, 0x89, 0xF8, 0x5F, 0xC3]);
        // push rdi; mov edi, 1234h; jmp to the trap
        let enter = TRAP.at - 0x40;
        let mut code = vec![0x57, 0xBF, 0x34, 0x12, 0, 0, 0xE9];
        code.extend(((TRAP.at + STOP - (enter + 11)) as u32).to_le_bytes());
        image.write(enter, &code);
        image.refuses_other_code(&[&TRAP], place);
        // SAFETY: the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        // SAFETY: the code written above, for this signature.
        let take = unsafe { std::mem::transmute::<usize, extern "system" fn() -> usize>(image.base + enter) };
        assert_eq!(take(), 0);
    }
}
