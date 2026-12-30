//! A tree's change from its flat picture to its model takes 10 metres instead of 5.
//! Always on in this A/B branch (no HAYT_* switch): it changes the picture, so a person compares it.
//!
//! The title dithers from one to the other over a fixed band, which at driving speed is over in a few frames and
//! looks like a pop. One load, used for trees alone, reads the band's length; here it reads a 10.0 the title has
//! among its constants. Where the flat picture takes over stays the title's, so no tree is missing in between;
//! somewhat more trees are drawn both ways at once.
//!
//! The load and the constant are compared first. Not tried on any Apple GPU family yet.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

const LOAD: u32 = 0x35A_40D8;
/// vmovss xmm0, dword ptr [r15 + 0x334]
const HAS: [u8; 9] = [0xC4, 0xC1, 0x7A, 0x10, 0x87, 0x34, 0x03, 0x00, 0x00];
/// Where the title has a 10.0.
const TEN: u32 = 0x615_9BD0;
const METRES: f32 = 10.0;

/// vmovss xmm0, dword ptr [rip + (TEN - (LOAD + 8))]; nop
const GETS: [u8; 9] = {
    let [a, b, c, d] = (TEN - (LOAD + 8)).to_le_bytes();
    [0xC5, 0xFA, 0x10, 0x05, a, b, c, d, 0x90]
};

/// Changes the load where it and the constant are as expected. `is` says whether bytes stand at an RVA; `write`
/// replaces the first bytes by the second at an RVA where the first stand, and says whether it did.
#[cfg_attr(not(windows), allow(dead_code))]
fn put(is: impl Fn(u32, &[u8]) -> bool, write: impl FnOnce(u32, &[u8], &[u8]) -> bool) -> Result<(), String> {
    for (rva, bytes) in [(LOAD, &HAS[..]), (TEN, &METRES.to_le_bytes()[..])] {
        if !is(rva, bytes) {
            return Err(format!("title+{rva:#x} bytes did not match"));
        }
    }
    if write(LOAD, &HAS, &GETS) { Ok(()) } else { Err("the write was refused".to_owned()) }
}

/// # Safety
/// `base` is the mapped title image of `size_of_image` bytes; no title thread runs yet.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) unsafe fn install(base: usize, size_of_image: usize) {
    #[cfg(windows)]
    {
        let is = |rva: u32, bytes: &[u8]| {
            rva as usize + bytes.len() <= size_of_image
                // SAFETY: only read inside the mapped image.
                && unsafe { std::slice::from_raw_parts((base + rva as usize) as *const u8, bytes.len()) } == bytes
        };
        match put(is, |rva, has, gets| hayt_loader::patch_code(base as u64, rva, has, gets)) {
            Ok(()) => println!("tree fade      flat trees change to models over {METRES} m"),
            Err(why) => println!("tree fade      left as the title has it: {why}"),
        }
    }
    #[cfg(not(windows))]
    let _ = (base, size_of_image);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_new_load_reads_the_constant_into_the_same_register() {
        assert_eq!(GETS, [0xC5, 0xFA, 0x10, 0x05, 0xF0, 0x5A, 0xBB, 0x02, 0x90]);
        let far = i32::from_le_bytes(GETS[4..8].try_into().unwrap());
        assert_eq!(i64::from(LOAD) + 8 + i64::from(far), i64::from(TEN));
    }

    #[test]
    fn it_is_written_only_where_the_load_and_the_constant_are_as_expected() {
        let ten = METRES.to_le_bytes();
        let run = |load: &[u8], constant: &[u8], takes: bool| {
            let mut wrote = false;
            let made = put(
                |rva, bytes| bytes == if rva == LOAD { load } else { constant },
                |rva, has, gets| {
                    assert_eq!((rva, has, gets), (LOAD, &HAS[..], &GETS[..]));
                    wrote = takes;
                    takes
                },
            );
            assert_eq!(made.is_ok(), wrote);
            wrote
        };
        assert!(run(&HAS, &ten, true));
        assert!(!run(&HAS, &ten, false));
        assert!(!run(&HAS, &15f32.to_le_bytes(), true));
        for byte in 0..HAS.len() {
            let mut other = HAS;
            other[byte] ^= 1;
            assert!(!run(&other, &ten, true));
        }
    }
}
