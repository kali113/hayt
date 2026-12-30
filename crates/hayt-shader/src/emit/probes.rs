//! The light probes' question, asked in a loop. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//!
//! The compute program that places the light probes and sends out their rays asks, in two places, whether one of the
//! eight cells about a point is free, and sets bit 3 of its flags if so. In the console's code the question is written
//! out for every way the eight can be inside, outside, used and free, which makes some 13,500 of the program's 13,900
//! blocks. Here the eight are asked in a loop: a cell outside is passed over and the first free one ends it. The same
//! flags come out, and nothing but the flags is read behind either place.
//!
//! The words replaced are those from the first one that differs from the console's code: what runs before them
//! (the point's cell, the level and the grid's size into scalar registers) stays as the program has it. The loop ends
//! with a far jump to where the console's stretch ends; the rest of that stretch stays and nothing leads there, so it
//! is never decoded. A program is known by the length and the FNV-1a of its code as stored, and both places are
//! replaced or neither.
//!
//! On every Mac, with no switch; the picture is meant to be the same. The original author's figure (3 ms a frame, on
//! an AMD card, from registers spilled) says nothing about an Apple GPU: not measured on Apple GPU families 7 to 10,
//! and not run in the title yet. The shader cache keys on the translator's sources, so no key of its own is needed.

use crate::NativeProgram;

/// The program's code, by its length and FNV-1a.
const PROGRAM: (usize, u64) = (333_760, 0x8631_d364_a1b0_2e46);

/// The two places: the byte offset where the loop begins, and its words.
const PLACES: [(usize, &[u32]); 2] = [(0x243c, &FIRST), (0x2b3cc, &SECOND)];

#[rustfmt::skip]
const FIRST: [u32; 48] = [
    0xF408_0302, 0xFA00_0640, // s_load_dwordx4 s[12:15], s[4:5], 0x640: which cells are used
    0x934B_5C4B, // s_mul_i32 s75, s75, s92: the level's first cell
    0xBE88_0B84, // s_brev_b32 s8, 4: bit 29, a cell that is used
    0xBE93_0380, // s_mov_b32 s19, 0: the eight cells, counted in s19
    0x874C_8113, // s_and_b32 s76, s19, 1 (top of the loop: the cell across)
    0x814C_4C50, // s_add_i32 s76, s80, s76
    0xBF0B_4C5C, // s_cmp_le_u32 s92, s76: outside
    0xBF85_001B, // s_cbranch_scc1 to the next cell
    0x904D_8113, // s_lshr_b32 s77, s19, 1
    0x874D_814D, // s_and_b32 s77, s77, 1
    0x814D_4D5A, // s_add_i32 s77, s90, s77
    0xBF0B_4D5C, // s_cmp_le_u32 s92, s77
    0xBF85_0016, // s_cbranch_scc1 to the next cell
    0x904E_8213, // s_lshr_b32 s78, s19, 2
    0x814E_4E12, // s_add_i32 s78, s18, s78
    0xBF0B_4E5D, // s_cmp_le_u32 s93, s78
    0xBF85_0012, // s_cbranch_scc1 to the next cell
    0x8807_4D4C, // s_or_b32 s7, s76, s77
    0x8807_4E07, // s_or_b32 s7, s7, s78
    0xBF04_8007, // s_cmp_lt_i32 s7, 0: below zero, outside too
    0xBF85_000E, // s_cbranch_scc1 to the next cell
    0x8107_4C4B, // s_add_i32 s7, s75, s76: the cell's number
    0x9307_5C07, // s_mul_i32 s7, s7, s92
    0x8107_4D07, // s_add_i32 s7, s7, s77
    0x9307_5D07, // s_mul_i32 s7, s7, s93
    0x8107_4E07, // s_add_i32 s7, s7, s78
    0x7E1A_0207, // v_mov_b32 v13, s7
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xE000_2000, 0x8003_0D0D, // buffer_load_format_x v13, v13, s[12:15], 0 idxen
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x7E0E_050D, // v_readfirstlane_b32 s7, v13
    0x8707_0807, // s_and_b32 s7, s7, s8
    0xBF06_8007, // s_cmp_eq_u32 s7, 0
    0xBF85_0005, // s_cbranch_scc1 to "one is free"
    0x8113_8113, // s_add_i32 s19, s19, 1 (the next cell)
    0xBF0A_8813, // s_cmp_lt_u32 s19, 8
    0xBF85_FFDE, // s_cbranch_scc1 to the top of the loop
    0xBE87_031B, // s_mov_b32 s7, s27: none is free, the flags as they were
    0xBF82_0001, // s_branch over the next
    0x8807_881B, // s_or_b32 s7, s27, 8: one is free
    0x7E28_0207, // v_mov_b32 v20, s7
    0xBE8C_1F00, // s_getpc_b64 s[12:13]: on, to where the console's stretch ends
    0x800C_FF0C, 0x0002_7B7C, // s_add_u32 s12, s12, the distance
    0x820D_800D, // s_addc_u32 s13, s13, 0
    0xBE80_200C, // s_setpc_b64 s[12:13]
];

#[rustfmt::skip]
const SECOND: [u32; 48] = [
    0xF408_0302, 0xFA00_0640, // s_load_dwordx4 s[12:15], s[4:5], 0x640: which cells are used
    0x931B_541B, // s_mul_i32 s27, s27, s84: the level's first cell
    0xBE88_0B84, // s_brev_b32 s8, 4: bit 29, a cell that is used
    0xBE93_0380, // s_mov_b32 s19, 0: the eight cells, counted in s19
    0x874C_8113, // s_and_b32 s76, s19, 1 (top of the loop: the cell across)
    0x814C_4C4B, // s_add_i32 s76, s75, s76
    0xBF0B_4C54, // s_cmp_le_u32 s84, s76: outside
    0xBF85_001B, // s_cbranch_scc1 to the next cell
    0x904D_8113, // s_lshr_b32 s77, s19, 1
    0x874D_814D, // s_and_b32 s77, s77, 1
    0x814D_4D1A, // s_add_i32 s77, s26, s77
    0xBF0B_4D54, // s_cmp_le_u32 s84, s77
    0xBF85_0016, // s_cbranch_scc1 to the next cell
    0x904E_8213, // s_lshr_b32 s78, s19, 2
    0x814E_4E12, // s_add_i32 s78, s18, s78
    0xBF0B_4E55, // s_cmp_le_u32 s85, s78
    0xBF85_0012, // s_cbranch_scc1 to the next cell
    0x8807_4D4C, // s_or_b32 s7, s76, s77
    0x8807_4E07, // s_or_b32 s7, s7, s78
    0xBF04_8007, // s_cmp_lt_i32 s7, 0: below zero, outside too
    0xBF85_000E, // s_cbranch_scc1 to the next cell
    0x8107_4C1B, // s_add_i32 s7, s27, s76: the cell's number
    0x9307_5407, // s_mul_i32 s7, s7, s84
    0x8107_4D07, // s_add_i32 s7, s7, s77
    0x9307_5507, // s_mul_i32 s7, s7, s85
    0x8107_4E07, // s_add_i32 s7, s7, s78
    0x7E22_0207, // v_mov_b32 v17, s7
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xE000_2000, 0x8003_1111, // buffer_load_format_x v17, v17, s[12:15], 0 idxen
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x7E0E_0511, // v_readfirstlane_b32 s7, v17
    0x8707_0807, // s_and_b32 s7, s7, s8
    0xBF06_8007, // s_cmp_eq_u32 s7, 0
    0xBF85_0005, // s_cbranch_scc1 to "one is free"
    0x8113_8113, // s_add_i32 s19, s19, 1 (the next cell)
    0xBF0A_8813, // s_cmp_lt_u32 s19, 8
    0xBF85_FFDE, // s_cbranch_scc1 to the top of the loop
    0xBE87_0318, // s_mov_b32 s7, s24: none is free, the flags as they were
    0xBF82_0001, // s_branch over the next
    0x8807_8818, // s_or_b32 s7, s24, 8: one is free
    0x7E22_0207, // v_mov_b32 v17, s7
    0xBE8C_1F00, // s_getpc_b64 s[12:13]: on, to where the console's stretch ends
    0x800C_FF0C, 0x0002_528C, // s_add_u32 s12, s12, the distance
    0x820D_800D, // s_addc_u32 s13, s13, 0
    0xBE80_200C, // s_setpc_b64 s[12:13]
];

/// The loops written over the console's code before anything reads it; any other program stays.
pub(super) fn apply(native: &mut NativeProgram) {
    if native.code.len() != PROGRAM.0 || super::water::code_key(&native.code) != PROGRAM.1 {
        return;
    }
    for (at, words) in PLACES {
        put(&mut native.code, at, words);
    }
}

fn put(code: &mut [u8], at: usize, words: &[u32]) {
    for (to, word) in code[at..at + 4 * words.len()].as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *to = word.to_le_bytes();
    }
}

#[cfg(test)]
#[path = "probes_tests.rs"]
mod tests;
