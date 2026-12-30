//! Hair takes the sun's shadow with the title's own hair programs, whatever its ray-traced local shadows are set to
//! (always on, every Apple GPU family).
//!
//! The title works out the sun's shadow in tiles, and sends a tile to its four hair programs only where a box round a
//! character's hair lies. It makes that box where bit 28 of the hair's draw flags is set, which it puts together from
//! three bytes written once at the start, and only with ray-traced local shadows above their lowest setting. At the
//! lowest, the title's own on the console, no box is made and hair with the sun behind or beside it glows through.
//!
//! Here the bit is set whatever the three bytes say. The bytes stay, so the local lights' shadows are as they were, and
//! the title drops boxes over the end of its list by itself. The code is compared first; other code is left alone.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

/// The block that puts the bit together: `cmp byte [first], 0; je none; mov cl, [second]; or cl, [third];
/// mov eax, [rbp-10h]; movzx ecx, cl; and ecx, 1; shl ecx, 1Ch; jmp both`.
const BLOCK_AT: usize = 0x3B_10A5;
const BLOCK: [u8; 35] = [
    0x80, 0x3D, 0x34, 0x9A, 0x9C, 0x08, 0x00, 0x74, 0x1A, 0x8A, 0x0D, 0x75, 0x8B, 0x9A, 0x08, 0x0A, 0x0D, 0x6E, 0x8B,
    0x9A, 0x08, 0x8B, 0x45, 0xF0, 0x0F, 0xB6, 0xC9, 0x83, 0xE1, 0x01, 0xC1, 0xE1, 0x1C, 0xEB, 0x05,
];
/// `mov eax, [rbp-10h]; mov ecx, 1 << 28; jmp both`, and a nop never reached: over the block's first three instructions.
const ALWAYS: [u8; 15] = [0x8B, 0x45, 0xF0, 0xB9, 0x00, 0x00, 0x00, 0x10, 0xEB, 0x1E, 0x0F, 0x1F, 0x44, 0x00, 0x00];

fn known(image: &[u8]) -> bool {
    image.get(BLOCK_AT..BLOCK_AT + BLOCK.len()) == Some(&BLOCK[..])
}

/// # Safety
/// `base` is the mapped title image of `size` bytes; no title thread runs yet.
#[cfg(windows)]
pub(super) unsafe fn install(base: usize, size: usize) {
    // SAFETY: the mapped image, by the contract; only read, and not kept past the write below.
    if !known(unsafe { std::slice::from_raw_parts(base as *const u8, size) }) {
        println!("hair shadows   left as the title has them: the code is not the one known");
        return;
    }
    // SAFETY: three whole instructions compared above, entered only at the first, for as many bytes of whole ones that
    // end in a jump to where the block itself goes on.
    match unsafe { hayt_loader::patch(base + BLOCK_AT, &BLOCK[..ALWAYS.len()], &ALWAYS) } {
        Ok(()) => println!("hair shadows   hair takes the sun's shadow with the title's hair programs"),
        Err(why) => println!("hair shadows   left as the title has them: {why}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both ways out of the block lead to the same place, and what is replaced ends where an instruction does.
    #[test]
    fn the_jump_goes_where_the_blocks_own_does() {
        assert_eq!((BLOCK[33], ALWAYS[8]), (0xEB, 0xEB));
        let both = BLOCK.len() + usize::from(BLOCK[34]);
        assert_eq!(10 + usize::from(ALWAYS[9]), both);
        // cmp (7), je (2), mov (6).
        assert_eq!((BLOCK[7], &BLOCK[9..11], ALWAYS.len()), (0x74, &[0x8A, 0x0D][..], 7 + 2 + 6));
        assert_eq!(ALWAYS[4..8], (1u32 << 28).to_le_bytes());
    }

    #[test]
    fn one_other_byte_is_another_program() {
        let mut image = vec![0u8; BLOCK_AT + BLOCK.len()];
        assert!(!known(&image));
        image[BLOCK_AT..].copy_from_slice(&BLOCK);
        assert!(known(&image) && !known(&image[..image.len() - 1]));
        image[BLOCK_AT + 34] ^= 1;
        assert!(!known(&image));
    }
}
