//! Keeps the limit on the light probes' finest spacing at 32. The title writes
//! each quality's outcome over that limit, so after the finest GI quality was
//! chosen once it stays at 8 (16x the probes) until a restart.
//!
//! Always on and byte-checked before patching. Adapted from earlier
//! GPL-3.0-or-later projects (see NOTICE).

/// `mov r15d, [rip+04C65C42h]`: the read of the limit.
#[cfg(any(windows, test))]
const LIMIT_READ: u32 = 0x1EE_803F;
#[cfg(any(windows, test))]
const HAS: [u8; 7] = [0x44, 0x8B, 0x3D, 0x42, 0x5C, 0xC6, 0x04];
/// `mov r15d, 32` and a `nop`.
#[cfg(any(windows, test))]
const GETS: [u8; 7] = [0x41, 0xBF, 32, 0, 0, 0, 0x90];

#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn install(base: usize, size_of_image: usize) {
    #[cfg(windows)]
    if (LIMIT_READ as usize)
        .checked_add(HAS.len())
        .is_some_and(|end| end <= size_of_image)
        && hayt_loader::patch_code(base as u64, LIMIT_READ, &HAS, &GETS)
    {
        println!("probe spacing  limit kept at 32");
    } else {
        tracing::warn!("probe spacing: title+{LIMIT_READ:#x} bytes did not match; left as-is");
    }
    #[cfg(not(windows))]
    let _ = (base, size_of_image);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_read_becomes_a_constant_in_the_same_register() {
        // REX.R and REX.B name r15 in the two forms; both are seven bytes.
        assert_eq!((HAS[0], HAS[1], (HAS[2] >> 3) & 7), (0x44, 0x8B, 7));
        assert_eq!((GETS[0], GETS[1], GETS[6]), (0x41, 0xBF, 0x90));
        assert_eq!(u32::from_le_bytes(GETS[2..6].try_into().unwrap()), 32);
        assert_eq!(HAS.len(), GETS.len());
    }

    #[test]
    fn the_replaced_read_points_at_the_limit_word() {
        let disp = u32::from_le_bytes(HAS[3..].try_into().unwrap());
        assert_eq!(LIMIT_READ + HAS.len() as u32 + disp, 0x6B4_DC88);
    }
}
