//! Near geometry and props streamed into view fade in over about 15 frames instead of appearing at once.
//! Always on in this A/B branch (no HAYT_* switch): it changes the picture, so a person compares it.
//!
//! The title can start a newly loaded object at zero opacity where a mask has its level's bit, but clears that
//! mask every frame. The first patch makes that store set the bits of near geometry and of props. The levels
//! between stay out: coarse roads and walls would else remain over what replaces them. The second makes a frame's
//! step of the opacity 17 of 255 instead of 51, so 15 frames instead of 5.
//!
//! Both instructions are compared before either is written, and both are written or neither.
//! Not tried on any Apple GPU family yet.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

struct Site {
    rva: u32,
    has: &'static [u8],
    gets: &'static [u8],
}

const NEAR: u8 = 1 << 0;
const PROPS: u8 = 1 << 5;

const SITES: [Site; 2] = [
    // add ecx, 51: add ecx, 17
    Site { rva: 0x262_865B, has: &[0x83, 0xC1, 51], gets: &[0x83, 0xC1, 17] },
    // mov dword ptr [rip + mask], 0: the two bits
    Site {
        rva: 0x3E5_7175,
        has: &[0xC7, 0x05, 0xB1, 0x01, 0xFA, 0x05, 0, 0, 0, 0],
        gets: &[0xC7, 0x05, 0xB1, 0x01, 0xFA, 0x05, NEAR | PROPS, 0, 0, 0],
    },
];

/// Writes both sites or neither. `is` says whether bytes stand at an RVA; `write` replaces the first bytes by the
/// second at an RVA where the first stand, and says whether it did.
#[cfg_attr(not(windows), allow(dead_code))]
fn put(is: impl Fn(u32, &[u8]) -> bool, mut write: impl FnMut(u32, &[u8], &[u8]) -> bool) -> Result<(), String> {
    if let Some(s) = SITES.iter().find(|s| !is(s.rva, s.has)) {
        return Err(format!("title+{:#x} bytes did not match", s.rva));
    }
    let [step, mask] = &SITES;
    if !write(step.rva, step.has, step.gets) {
        return Err("the first write was refused".to_owned());
    }
    if !write(mask.rva, mask.has, mask.gets) {
        // The step alone only slows fades the title makes itself.
        return Err(if write(step.rva, step.gets, step.has) {
            "the second write was refused".to_owned()
        } else {
            "the second write was refused and the first could not be taken back".to_owned()
        });
    }
    Ok(())
}

/// # Safety
/// `base` is the mapped title image of `size_of_image` bytes; no title thread runs yet.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) unsafe fn install(base: usize, size_of_image: usize) {
    #[cfg(windows)]
    {
        let is = |rva: u32, code: &[u8]| {
            rva as usize + code.len() <= size_of_image
                // SAFETY: only read inside the mapped image.
                && unsafe { std::slice::from_raw_parts((base + rva as usize) as *const u8, code.len()) } == code
        };
        match put(is, |rva, has, gets| hayt_loader::patch_code(base as u64, rva, has, gets)) {
            Ok(()) => println!("streaming fade near geometry and props fade in over 15 frames"),
            Err(why) => println!("streaming fade left as the title has it: {why}"),
        }
    }
    #[cfg(not(windows))]
    let _ = (base, size_of_image);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// The bytes at the two sites, in the order of [`SITES`].
    type Image = RefCell<[Vec<u8>; 2]>;

    fn image() -> Image {
        RefCell::new(SITES.map(|s| s.has.to_vec()))
    }

    fn slot(rva: u32) -> usize {
        SITES.iter().position(|s| s.rva == rva).unwrap()
    }

    fn run(image: &Image, mut refuse: impl FnMut(u32) -> bool) -> Result<(), String> {
        put(
            |rva, code| image.borrow()[slot(rva)] == code,
            |rva, has, gets| {
                let at = &mut image.borrow_mut()[slot(rva)];
                if refuse(rva) || at != has {
                    return false;
                }
                *at = gets.to_vec();
                true
            },
        )
    }

    #[test]
    fn only_the_numbers_change() {
        let [step, mask] = &SITES;
        assert_eq!((step.has[..2] == step.gets[..2], step.has.len()), (true, step.gets.len()));
        assert_eq!((mask.has[..6] == mask.gets[..6], mask.has.len()), (true, mask.gets.len()));
        assert_eq!((u32::from(step.has[2]) * 5, u32::from(step.gets[2]) * 15), (255, 255));
        assert_eq!(mask.gets[6..], [0b10_0001, 0, 0, 0]);
    }

    #[test]
    fn both_are_written() {
        let image = image();
        run(&image, |_| false).unwrap();
        assert_eq!(*image.borrow(), SITES.map(|s| s.gets.to_vec()));
    }

    #[test]
    fn one_other_byte_anywhere_leaves_both() {
        for (site, expected) in SITES.iter().enumerate() {
            for byte in 0..expected.has.len() {
                let image = image();
                image.borrow_mut()[site][byte] ^= 1;
                let before = image.borrow().clone();
                assert!(run(&image, |_| panic!("a write")).is_err());
                assert_eq!(*image.borrow(), before);
            }
        }
    }

    #[test]
    fn a_refused_second_write_takes_the_first_back() {
        let image = image();
        assert!(run(&image, |rva| rva == SITES[1].rva).is_err());
        assert_eq!(*image.borrow(), SITES.map(|s| s.has.to_vec()));
    }
}
