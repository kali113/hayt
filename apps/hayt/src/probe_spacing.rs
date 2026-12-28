//! Keeps the light-probe secondary grid spacing limit fixed at 32 so selecting
//! the finest GI quality once does not permanently pin it to 8 until restart.
//! Always on in this A/B branch (no HAYT_* switch). Byte-checked before patching.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

const LIMIT_READ: u32 = 0x1EE_803F;
const HAS: [u8; 7] = [0x44, 0x8B, 0x3D, 0x42, 0x5C, 0xC6, 0x04];
const GETS: [u8; 7] = [0x41, 0xBF, 32, 0, 0, 0, 0x90];

#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn install(base: usize, size_of_image: usize) {
    #[cfg(windows)]
    if LIMIT_READ as usize + HAS.len() <= size_of_image
        && hayt_loader::patch_code(base as u64, LIMIT_READ, &HAS, &GETS)
    {
        println!("probe spacing  limit kept at 32 (ab/probe-spacing)");
    } else {
        println!("probe spacing  left as it is: title+{LIMIT_READ:#x} bytes did not match");
    }
    #[cfg(not(windows))]
    let _ = (base, size_of_image);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_replaces_limit_read_with_constant_32() {
        assert_eq!(HAS.len(), GETS.len());
        assert_eq!(&GETS[..2], &[0x41, 0xBF]);
        assert_eq!(u32::from_le_bytes(GETS[2..6].try_into().unwrap()), 32);
        assert_eq!(GETS[6], 0x90);
    }
}
