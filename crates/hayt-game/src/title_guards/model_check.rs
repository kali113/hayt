//! The title's check "is this model loaded", asked about the handle that
//! means no model, reads its table 16 GB past the end. That handle is answered
//! with "not loaded" now. Adapted from earlier GPL-3.0-or-later projects (see
//! NOTICE).

use super::Site;
#[cfg(windows)]
use super::Title;

/// `and eax, 0FFFFFFFh; cmp eax, 0FFFFFFFh; je` to the branch for no model.
const TEST: Site =
    Site { at: 0x4E6_856A, bytes: &[0x25, 0xFF, 0xFF, 0xFF, 0x0F, 0x3D, 0xFF, 0xFF, 0xFF, 0x0F, 0x74, 0x4B] };
/// `mov eax, ebx; add rsp, 28h; pop rbx; pop rsi; ret`.
const LEAVE: Site = Site { at: 0x4E6_8593, bytes: &[0x89, 0xD8, 0x48, 0x83, 0xC4, 0x28, 0x5B, 0x5E, 0xC3] };
/// That branch: `mov eax, 0FFFFFFFFh; jmp` back to the read.
const NONE: Site = Site { at: 0x4E6_85C1, bytes: &[0xB8, 0xFF, 0xFF, 0xFF, 0xFF, 0xEB, 0xAE] };
/// `xor eax, eax; jmp` to the `add rsp` of the way out.
const NOT_LOADED: [u8; 7] = [0x31, 0xC0, 0xEB, 0xD0, 0xCC, 0xCC, 0xCC];

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&TEST, &LEAVE, &NONE]) }?;
    // SAFETY: compared above; no branch enters it but at its first byte.
    unsafe { hayt_loader::patch(title.base + NONE.at, NONE.bytes, &NOT_LOADED) }.map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_answer_leaves_by_the_way_out() {
        let after = NONE.at + 4;
        assert_eq!(after.wrapping_add_signed(NOT_LOADED[3] as i8 as isize), LEAVE.at + 2);
        assert_eq!(TEST.at + TEST.bytes.len() + usize::from(TEST.bytes[11]), NONE.at);
    }

    #[cfg(windows)]
    #[test]
    fn no_model_is_not_loaded() {
        use crate::title_guards::testing::Image;
        let sites = [&TEST, &LEAVE, &NONE];
        let image = Image::new(&sites);
        // push rsi; push rbx; sub rsp, 28h; mov eax, ecx
        let enter = [0x56, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x89, 0xC8];
        image.write(TEST.at - enter.len(), &enter);
        // The read's place: mov bl, 1; jmp to the way out
        image.write(TEST.at + TEST.bytes.len(), &[0xB3, 0x01, 0xEB, 0x19]);
        image.refuses_other_code(&sites, place);
        let run = |handle: u32| {
            // SAFETY: the code written above, for this signature.
            unsafe {
                std::mem::transmute::<usize, extern "system" fn(u32) -> u8>(image.base + TEST.at - enter.len())(handle)
            }
        };
        assert_eq!((run(5), run(u32::MAX)), (1, 1), "both read the table");
        // SAFETY: the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        assert_eq!(run(5), 1);
        for top in 0..16u32 {
            assert_eq!(run(top << 28 | 0x0FFF_FFFF), 0);
        }
    }
}
