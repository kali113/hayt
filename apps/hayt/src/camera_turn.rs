//! Removes the camera-turn clamp (> ~330 deg/s) before motion-vector derivation
//! so fast camera pans produce full-length motion vectors for upscaling and FG.
//! Always on in this A/B branch (no HAYT_* switch). Byte-checked before patching.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

const JUMP: u32 = 0x87_52D4;
const HAS: [u8; 6] = [0x0F, 0x87, 0x26, 0x03, 0x00, 0x00];
const GETS: [u8; 6] = [0x90; 6];

#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn install(base: usize, size_of_image: usize) {
    #[cfg(windows)]
    if JUMP as usize + HAS.len() <= size_of_image
        && hayt_loader::patch_code(base as u64, JUMP, &HAS, &GETS)
    {
        println!("camera turn    whole in motion vectors (ab/camera-turn)");
    } else {
        println!("camera turn    left as it is: title+{JUMP:#x} bytes did not match");
    }
    #[cfg(not(windows))]
    let _ = (base, size_of_image);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_jump_becomes_nops() {
        assert_eq!(HAS[..2], [0x0F, 0x87]);
        assert_eq!(i32::from_le_bytes(HAS[2..].try_into().unwrap()), 0x326);
        assert_eq!((HAS.len(), GETS), (GETS.len(), [0x90; 6]));
    }
}
