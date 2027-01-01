//! The title asks twice whether the thread at hand is the one that may reset
//! the graphics: before it gets ready, and after, when it does the reset. A
//! yes to the second alone resets what was not made ready. The second now
//! counts only with the first. Adapted from earlier GPL-3.0-or-later projects
//! (see NOTICE).

use super::Site;
#[cfg(windows)]
use super::Title;

/// The way that needs no asking: `mov bl, 1`.
const SURE: Site = Site { at: 0x23C_F525, bytes: &[0xB3, 0x01] };
/// The first asking: `call [rax+0A0h]; mov ebx, eax; test al, al; jne`.
const FIRST: Site =
    Site { at: 0x23C_F537, bytes: &[0xFF, 0x90, 0xA0, 0x00, 0x00, 0x00, 0x89, 0xC3, 0x84, 0xC0, 0x75, 0x09] };
/// The second: `call [rax+0A0h]`.
const SECOND: Site = Site { at: 0x23C_F562, bytes: &[0xFF, 0x90, 0xA0, 0x00, 0x00, 0x00] };
/// `test al, al; je` past the reset.
const TEST: Site = Site { at: 0x23C_F568, bytes: &[0x84, 0xC0, 0x74, 0x14] };
/// `and al, bl`, which sets the flags for the `je` as the test did.
const BOTH: [u8; 2] = [0x20, 0xD8];

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&SURE, &FIRST, &SECOND, &TEST]) }?;
    // SAFETY: a whole instruction, compared above; al is not read again.
    unsafe { hayt_loader::patch(title.base + TEST.at, &TEST.bytes[..2], &BOTH) }.map_err(|e| e.to_string())
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use crate::title_guards::testing::Image;

    #[test]
    fn a_reset_needs_both_answers() {
        let sites = [&SURE, &FIRST, &SECOND, &TEST];
        let image = Image::new(&sites);
        // push rbx; sub rsp, 20h; mov ebx, ecx; mov eax, edx; jmp to the test
        let enter = TEST.at - 0x100;
        let mut code = vec![0x53, 0x48, 0x83, 0xEC, 0x20, 0x89, 0xCB, 0x89, 0xD0, 0xE9];
        code.extend(((TEST.at - (enter + 14)) as u32).to_le_bytes());
        image.write(enter, &code);
        // mov eax, answer; add rsp, 20h; pop rbx; ret
        let leave = |answer: u8| [0xB8, answer, 0, 0, 0, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3];
        image.write(TEST.at + TEST.bytes.len(), &leave(1));
        image.write(TEST.at + TEST.bytes.len() + usize::from(TEST.bytes[3]), &leave(0));
        image.refuses_other_code(&sites, place);
        let run = |first: u32, second: u32| {
            // SAFETY: the code written above, for this signature.
            unsafe {
                std::mem::transmute::<usize, extern "system" fn(u32, u32) -> u32>(image.base + enter)(first, second)
            }
        };
        let all = || [run(0, 0), run(0, 1), run(1, 0), run(1, 1)];
        assert_eq!(all(), [0, 1, 0, 1]);
        // SAFETY: the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        assert_eq!(all(), [0, 0, 0, 1]);
    }
}
