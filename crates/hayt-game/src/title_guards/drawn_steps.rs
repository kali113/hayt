//! A thing drawn beside its entity's place (caps and bags on a shop's
//! shelves) counted as moving in every frame: the title takes the entity's
//! place now less the thing's own last place, which has the offset in it. The
//! ray-traced light near it forgot what it had gathered each time, and
//! flickered. Such a thing's own place now is taken instead.
//!
//! Adapted from Tequila (GPL-3.0-or-later; see NOTICE).

use super::Site;
#[cfg(windows)]
use super::Title;

/// `vmovdqa xmm0, [rbx+70h]`: rbx the entity, rdi the thing. Behind it rax,
/// rcx and the flags are written before they are read.
const PLACE: Site = Site { at: 0x8_FAA3, bytes: &[0xC5, 0xF9, 0x6F, 0x43, 0x70] };
/// What is behind it.
const AFTER: Site = Site {
    at: 0x8_FAA8,
    bytes: &[0xC5, 0xFB, 0x10, 0x3D, 0xE0, 0xA1, 0x0C, 0x06, 0x48, 0x8B, 0x07, 0x48, 0x8D, 0x74, 0x24, 0x50, 0x48, 0x89, 0xF9],
};
/// `call [rax+B8h]`: the thing's matrix in the last frame.
const ASKED: Site = Site { at: 0x8_FAD5, bytes: &[0xFF, 0x90, 0xB8, 0x00, 0x00, 0x00] };
/// What answers that for things with a matrix of their own.
const OWN_LAST: Site =
    Site { at: 0x55B_F750, bytes: &[0xC5, 0xF8, 0x28, 0x81, 0xF0, 0x01, 0x00, 0x00, 0xC5, 0xF8, 0x28, 0x89, 0x00, 0x02, 0x00, 0x00] };

#[cfg(any(windows, test))]
fn stub(own_last: usize) -> Vec<u8> {
    let mut code = vec![0xC5, 0xF9, 0x6F, 0x43, 0x70]; // vmovdqa xmm0, [rbx+70h]
    code.extend([0x48, 0x8B, 0x07, 0x48, 0xB9]); // mov rax, [rdi]; mov rcx, own_last
    code.extend((own_last as u64).to_le_bytes());
    code.extend([0x48, 0x39, 0x88, 0xB8, 0x00, 0x00, 0x00]); // cmp [rax+B8h], rcx
    code.extend([0x75, 0x08]); // jne +8
    code.extend([0xC5, 0xF9, 0x6F, 0x87, 0x90, 0x01, 0x00, 0x00]); // vmovdqa xmm0, [rdi+190h]
    code.push(0xC3); // ret
    code
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&PLACE, &AFTER, &ASKED, &OWN_LAST]) }?;
    let stub = stub(title.base + OWN_LAST.at);
    // SAFETY: one whole instruction, compared above; the stub touches besides
    // only what the code behind the place writes first.
    unsafe { hayt_loader::call_stub(title.base + PLACE.at, PLACE.bytes, &stub) }.map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_jump_over_the_second_load_lands_on_ret() {
        let code = stub(0x1234);
        let jne = code.len() - 11;
        assert_eq!(code[jne..jne + 2], [0x75, 0x08]);
        assert_eq!(code[jne + 2 + 8], 0xC3);
    }

    #[cfg(windows)]
    #[test]
    fn goes_only_into_the_code_it_was_written_for() {
        use crate::title_guards::testing::Image;
        let sites = [&PLACE, &AFTER, &ASKED, &OWN_LAST];
        let image = Image::new(&sites);
        image.refuses_other_code(&sites, place);
        // SAFETY: the test's own image, of which nothing runs.
        unsafe { place(image.title()) }.unwrap();
    }
}
