//! Power cables at their own width (`HAYT_CRISP_CABLES`, `Options::crisp_cables`; Apple GPU families 7 and 8).
//!
//! The title draws a cable as a strip of triangles. Its mesh programs make a thin one up to half a pixel wider than
//! it is, for this frame and for the last, and its pixel programs take pixels out again by a noise that changes
//! every frame, against the cable's coverage. The console's own temporal filter smooths that; an upscaler is left
//! with loose pixels and makes a frayed, crawling line of them. Here a cable keeps its own width and its coverage
//! counts twice: from a half on no pixel goes, and what is thinner still, far away, fades as the title has it.
//!
//! Four programs, six words. A program is known by the length and the FNV-1a of its code as stored, and every word
//! must be the one expected; else the program stays whole as it is. Mirrors, the forward pass and shadows have
//! programs of their own, which are not touched.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE). Not measured or seen on any Apple GPU family yet.

use crate::NativeProgram;

/// At a byte offset, the word that stands there and the one that replaces it.
type Word = (usize, u32, u32);

struct Program {
    /// The first 16 hex digits of the container's BLAKE3, as the shader cache names it.
    container: &'static str,
    len: usize,
    fnv: u64,
    words: &'static [Word],
}

/// Behind the coverage's interpolation: a wait the translation has no use for (s_waitcnt lgkmcnt(0)) becomes
/// v_add_f32 v7, v7, v7.
const TWICE_THE_COVERAGE: Word = (0x50, 0xBF8C_C07F, 0x060E_0F07);

const PROGRAMS: [Program; 4] = [
    // The pixel program, and the one for tessellated cables.
    Program { container: "d42a2d8a9d2c954a", len: 2240, fnv: 0x9843_5f7c_a605_b139, words: &[TWICE_THE_COVERAGE] },
    Program { container: "ff25dd14b2e3c94b", len: 2240, fnv: 0x3391_05b6_bb65_7ffe, words: &[TWICE_THE_COVERAGE] },
    // The mesh program: v_fmac_f32 with 0 for 0.5, for this frame's width and for the last one's.
    Program {
        container: "38ad582f523fd7cf",
        len: 2880,
        fnv: 0x1ad5_558d_f03f_1eee,
        words: &[(0x538, 0x563E_2CF0, 0x563E_2C80), (0x724, 0x5624_3EF0, 0x5624_3E80)],
    },
    // The same for tessellated cables.
    Program {
        container: "124a1580cd80cde1",
        len: 4096,
        fnv: 0xa3b5_3569_7c89_38e3,
        words: &[(0x530, 0x5640_26F0, 0x5640_2680), (0x768, 0x5668_34F0, 0x5668_3480)],
    },
];

/// Whether the program whose container has the BLAKE3 prefix `hash` (16 hex digits) draws cables: only its
/// translation, and its cache key, change.
pub fn draws_cables(hash: &str) -> bool {
    PROGRAMS.iter().any(|p| p.container == hash)
}

/// The words of a cable program replaced in its console code before anything reads it; any other program stays.
pub(super) fn apply(native: &mut NativeProgram) {
    if let Some(p) = PROGRAMS.iter().find(|p| p.len == native.code.len() && p.fnv == super::water::code_key(&native.code)) {
        put(&mut native.code, p.words);
    }
}

/// All of `words`, or none where one is not as expected.
fn put(code: &mut [u8], words: &[Word]) -> bool {
    let expected = words.iter().all(|&(at, has, _)| code.get(at..at + 4) == Some(&has.to_le_bytes()[..]));
    if expected {
        for &(at, _, gets) in words {
            code[at..at + 4].copy_from_slice(&gets.to_le_bytes());
        }
    }
    expected
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_keeps_all_but_what_it_is_there_to_change() {
        assert_eq!(PROGRAMS.iter().map(|p| p.words.len()).sum::<usize>(), 6);
        for p in &PROGRAMS {
            assert_eq!(p.container.len(), 16);
            assert!(draws_cables(p.container));
            for &(at, has, gets) in p.words {
                assert!(at % 4 == 0 && at + 4 <= p.len);
                if (at, has, gets) == TWICE_THE_COVERAGE {
                    // v_add_f32 (VOP2 opcode 3) of v7 and v7 into v7.
                    assert_eq!((gets >> 25, gets >> 17 & 0xFF, gets >> 9 & 0xFF, gets & 0x1FF), (3, 7, 7, 0x107));
                } else {
                    // v_fmac_f32 (VOP2 opcode 43): the first source from 0.5 to 0, the registers as they were.
                    assert_eq!((has >> 25, has >> 9, has & 0x1FF, gets & 0x1FF), (43, gets >> 9, 0xF0, 0x80));
                }
            }
        }
        assert!(!draws_cables("") && !draws_cables("d42a2d8a9d2c954b"));
    }

    #[test]
    fn all_words_are_written_or_none() {
        for p in &PROGRAMS {
            let mut code = vec![0u8; p.len];
            for &(at, has, _) in p.words {
                code[at..at + 4].copy_from_slice(&has.to_le_bytes());
            }
            for &(at, ..) in p.words {
                let mut other = code.clone();
                other[at] ^= 1;
                let before = other.clone();
                assert!(!put(&mut other, p.words));
                assert_eq!(other, before);
            }
            let before = code.clone();
            assert!(put(&mut code, p.words));
            let changed: Vec<_> = (0..p.len).step_by(4).filter(|&i| code[i..i + 4] != before[i..i + 4]).collect();
            assert_eq!(changed, p.words.iter().map(|w| w.0).collect::<Vec<_>>());
            assert!(!put(&mut code, p.words), "already changed");
            assert!(!put(&mut code[..16], p.words), "too short");
        }
    }
}
