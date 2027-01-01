//! The title looks a path node's neighbour up by the region number in a link,
//! and on one of its two ways out of a node does not test that number: past
//! the table of regions it reads something else as a region. The other way,
//! in the same function, tests the number, the region and the node. Both take
//! it now. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

use super::Site;
#[cfg(windows)]
use super::Title;

/// `movzx eax, dx`, then the untested load of the region.
const UNTESTED: Site =
    Site { at: 0x51B_69B6, bytes: &[0x0F, 0xB7, 0xC2, 0x48, 0x8B, 0x8C, 0xC1, 0x30, 0x0C, 0x00, 0x00] };
/// The tested way: `movzx eax, dx; cmp rax, 0FFFFh` ...
const TESTED: Site = Site { at: 0x51B_6966, bytes: &[0x0F, 0xB7, 0xC2, 0x48, 0x3D, 0xFF, 0xFF, 0x00, 0x00] };
/// ... `cmp eax, 12BFh; ja` to the answer of null.
const BOUND: Site = Site { at: 0x51B_6971, bytes: &[0x3D, 0xBF, 0x12, 0x00, 0x00, 0x77, 0x5B] };
/// A jump from the one to the other.
const JUMP: [u8; 3] = [0xEB, 0xAE, 0x90];

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&UNTESTED, &TESTED, &BOUND]) }?;
    // SAFETY: a whole instruction, compared above, which no branch enters but
    // at its start; the tested way begins with the same one.
    unsafe { hayt_loader::patch(title.base + UNTESTED.at, &UNTESTED.bytes[..3], &JUMP) }.map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_jump_goes_to_the_tested_way() {
        assert_eq!((UNTESTED.at + 2).wrapping_add_signed(JUMP[1] as i8 as isize), TESTED.at);
        assert_eq!(BOUND.at + BOUND.bytes.len() + usize::from(BOUND.bytes[6]), 0x51B_69D3);
    }

    #[cfg(windows)]
    #[test]
    fn a_region_past_the_table_is_none() {
        use crate::title_guards::testing::Image;
        let sites = [&UNTESTED, &TESTED, &BOUND];
        let image = Image::new(&sites);
        // mov rax, rcx; ret
        image.write(UNTESTED.at + UNTESTED.bytes.len(), &[0x48, 0x89, 0xC8, 0xC3]);
        // je to the answer of null, as between the two compared.
        image.write(TESTED.at + TESTED.bytes.len(), &[0x74, 0x62]);
        // mov rax, [rcx+rax*8+0C30h]; ret
        image.write(BOUND.at + BOUND.bytes.len(), &[0x48, 0x8B, 0x84, 0xC1, 0x30, 0x0C, 0x00, 0x00, 0xC3]);
        // xor eax, eax; ret
        image.write(0x51B_69D3, &[0x31, 0xC0, 0xC3]);
        image.refuses_other_code(&sites, place);
        // The regions, 12C0h of them, and what lies behind.
        let mut regions = vec![0x8080_8080_8080_8080u64; (0xC30 / 8) + 0x2300];
        regions[0xC30 / 8 + 7] = 0x77;
        let run = |link: u64| {
            // SAFETY: the code written above, for this signature.
            unsafe {
                std::mem::transmute::<usize, extern "system" fn(*const u64, u64) -> u64>(image.base + UNTESTED.at)(
                    regions.as_ptr(),
                    link,
                )
            }
        };
        assert_eq!((run(7), run(0x22D5)), (0x77, 0x8080_8080_8080_8080));
        // SAFETY: the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        assert_eq!((run(7), run(0x22D5), run(0x12C0), run(0xFFFF)), (0x77, 0, 0, 0));
    }
}
