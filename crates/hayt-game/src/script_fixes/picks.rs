//! Rows for choices that the scripts make from too little: a random pick
//! whose bound leaves out the last line, place or move of its list.
//!
//! No rule in the function that draws the number can tell these calls from
//! right ones: it is handed only the bounds, the upper one is left out by
//! design, and a bound one short looks like a shorter list. So each call is
//! changed where it is made, one two-byte instruction each. Most rows put the
//! empty instruction where one took the bound down; the others load the next
//! constant up.

use super::Row;

const PICK: &str = "a random pick without the last of its list";

pub(super) const ROWS: &[Row] = &[
    Row {
        fix: PICK,
        program: 0x0b496285,
        code_len: 269558,
        at: 0x118cd,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0x0e8e47d1,
        code_len: 4507087,
        at: 0x4131c3,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0x17ca1d94,
        code_len: 3071533,
        at: 0x23d966,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0x17ca1d94,
        code_len: 3071533,
        at: 0x23d9b6,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0x17ca1d94,
        code_len: 3071533,
        at: 0x25fbc4,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0x17ca1d94,
        code_len: 3071533,
        at: 0x25fd51,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0x36e7f7bd,
        code_len: 362725,
        at: 0x2c93b,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0x3e3771a3,
        code_len: 376138,
        at: 0x124fe,
        from: &[0x94, 0x98],
        to: &[0xd1, 0x1c],
    },
    Row {
        fix: PICK,
        program: 0x50d5cf7b,
        code_len: 587434,
        at: 0x1e9e2,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0x530a87aa,
        code_len: 586151,
        at: 0x8058c,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0x5424ac9d,
        code_len: 19825,
        at: 0x1dcb,
        from: &[0x0e, 0xa1],
        to: &[0x4b, 0x25],
    },
    Row {
        fix: PICK,
        program: 0x54e02ca3,
        code_len: 248721,
        at: 0x17b1e,
        from: &[0x57, 0x14],
        to: &[0x94, 0x98],
    },
    Row {
        fix: PICK,
        program: 0x5cbda7ae,
        code_len: 152835,
        at: 0x199aa,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0x66ed5774,
        code_len: 414940,
        at: 0x3c1c,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0x71bd9cf7,
        code_len: 499925,
        at: 0x5928,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0x71bd9cf7,
        code_len: 499925,
        at: 0x25649,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0x7915dfdf,
        code_len: 195132,
        at: 0x2680f,
        from: &[0x94, 0x98],
        to: &[0xd1, 0x1c],
    },
    Row {
        fix: PICK,
        program: 0x7f9be28b,
        code_len: 115760,
        at: 0x17e26,
        from: &[0x4b, 0x25],
        to: &[0x88, 0xa9],
    },
    Row {
        fix: PICK,
        program: 0x8035bc3a,
        code_len: 384823,
        at: 0x3be8,
        from: &[0x88, 0xa9],
        to: &[0xc5, 0x2d],
    },
    Row {
        fix: PICK,
        program: 0x8035bc3a,
        code_len: 384823,
        at: 0x20d37,
        from: &[0x57, 0x14],
        to: &[0x94, 0x98],
    },
    Row {
        fix: PICK,
        program: 0x8035bc3a,
        code_len: 384823,
        at: 0x20e64,
        from: &[0x57, 0x14],
        to: &[0x94, 0x98],
    },
    Row {
        fix: PICK,
        program: 0x87478ab6,
        code_len: 399589,
        at: 0x34404,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0x87478ab6,
        code_len: 399589,
        at: 0x34526,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0x91b50d5d,
        code_len: 335885,
        at: 0xa444,
        from: &[0x57, 0x14],
        to: &[0x94, 0x98],
    },
    Row {
        fix: PICK,
        program: 0x91b50d5d,
        code_len: 335885,
        at: 0xa6dd,
        from: &[0x57, 0x14],
        to: &[0x94, 0x98],
    },
    Row {
        fix: PICK,
        program: 0x99a94129,
        code_len: 780424,
        at: 0x6c3b4,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0xa38f3719,
        code_len: 638284,
        at: 0x101f2,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0xb87825f4,
        code_len: 381901,
        at: 0x1964e,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0xb87825f4,
        code_len: 381901,
        at: 0x1c23c,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0xb87825f4,
        code_len: 381901,
        at: 0x1c759,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0xb87825f4,
        code_len: 381901,
        at: 0x1cdda,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0xba6a14dc,
        code_len: 32861,
        at: 0x28c9,
        from: &[0x57, 0x14],
        to: &[0x94, 0x98],
    },
    Row {
        fix: PICK,
        program: 0xe4553628,
        code_len: 73444,
        at: 0x6b3d,
        from: &[0x25, 0xe3],
        to: &[0x00, 0x00],
    },
    Row {
        fix: PICK,
        program: 0xee3186af,
        code_len: 490414,
        at: 0xb176,
        from: &[0x94, 0x98],
        to: &[0xd1, 0x1c],
    },
    Row {
        fix: PICK,
        program: 0xee3186af,
        code_len: 490414,
        at: 0x1bccb,
        from: &[0x94, 0x98],
        to: &[0xd1, 0x1c],
    },
];

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::super::testing::{self, op};
    use super::*;

    const PROGRAM: u32 = 0x1234_5678;
    /// Draws every number below a bound of 2 in turn for a list of three, and
    /// keeps which entry was picked last.
    const SHORT: [u8; 25] = [
        op::PUSH,
        0,
        0,
        0,
        0,
        op::STORE,
        0, // 0: drawn = 0
        op::LOAD,
        0,
        op::PUSH,
        2,
        0,
        0,
        0,
        op::LT,
        op::JZ,
        24,
        0, // 7: drawn < 2
        op::INC,
        0,
        op::JMP,
        7,
        0, // 18
        op::END,
        op::END, // 23
    ];

    #[test]
    fn a_bound_raised_by_one_reaches_the_last_entry() {
        let row = Row {
            fix: "a short pick",
            program: PROGRAM,
            code_len: 25,
            at: 10,
            from: &[2],
            to: &[3],
        };
        // The last number drawn is one less than the count of draws.
        assert_eq!(
            testing::run(&SHORT, 1).locals[0] - 1,
            1,
            "before: entry 2 is never picked"
        );
        let after = testing::run(&testing::patched(&[row], PROGRAM, &SHORT), 1);
        assert_eq!((after.locals[0] - 1, after.ended_at), (2, Some(0)));
    }

    #[test]
    fn every_shipped_row_is_written_and_only_where_all_bytes_fit() {
        let programs: BTreeSet<u32> = ROWS.iter().map(|row| row.program).collect();
        assert_eq!((ROWS.len(), programs.len()), (35, 23));
        for program in programs {
            let code = testing::image(ROWS, program);
            let mended = testing::patched(ROWS, program, &code);
            let mine: Vec<&Row> = ROWS.iter().filter(|row| row.program == program).collect();
            for row in &mine {
                assert_eq!(
                    &mended[row.at as usize..][..row.to.len()],
                    row.to,
                    "{row:?}"
                );
            }
            let last = mine[mine.len() - 1];
            let mut other = code;
            other[last.at as usize] ^= 0xff;
            let kept = testing::patched(ROWS, program, &other);
            for row in mine.iter().filter(|row| row.fix == last.fix) {
                assert_ne!(&kept[row.at as usize..][..row.to.len()], row.to, "{row:?}");
            }
        }
    }
}
