//! Rows for broken minigames.

use super::Row;

/// The twin-stick arcade shooter aims and fires straight up and down too: at
/// two places one instruction's number is changed.
const STICKS: Row = Row {
    fix: "the arcade shooter aims and fires straight up and down",
    program: 0xC8A2_CAC4,
    code_len: 691_246,
    at: 0x3_52D7,
    from: &[0xF6, 0xC2, 0xFE, 0x5B, 0xE4, 0x1B],
    to: &[0xF6, 0xC2, 0x2D, 0x29, 0x33, 0x6C],
};

pub(super) const ROWS: &[Row] = &[STICKS, Row { at: 0x5_2249, ..STICKS }];

#[cfg(test)]
mod tests {
    use super::super::testing::{self, op};
    use super::*;

    const MADE_UP: u32 = 0x1234_5678;
    /// A game of two sticks that fires while the aim is above zero, but reads
    /// the stick's sideways value (0) where up and down (1) is meant, so a
    /// push straight up does nothing.
    const AIM: [u8; 27] = [
        op::PUSH, 0, 0, 0, 0, op::STORE, 0, // 0: sideways = 0
        op::PUSH, 1, 0, 0, 0, op::STORE, 1, // 7: upwards = 1
        op::LOAD, 0, op::PUSH, 0, 0, 0, 0, op::GT, // 14: the wrong value
        op::JZ, 27, 0, op::HIT, 0, // 22
    ];

    #[test]
    fn straight_up_fires_once_the_right_value_is_read() {
        let code = [&AIM[..], &[op::END]].concat();
        assert_eq!(testing::run(&code, 10).hits[0], 0, "before");
        let row = Row {
            fix: "a minigame that cannot aim straight up",
            program: MADE_UP,
            code_len: code.len() as u32,
            at: 15,
            from: &[0],
            to: &[1],
        };
        let after = testing::run(&testing::patched(&[row], MADE_UP, &code), 10);
        assert_eq!((after.ended_at, after.hits[0]), (Some(0), 1), "after");
    }

    /// The shipped rows change both places of their program, or neither.
    #[test]
    fn the_twin_stick_rows_change_both_places_or_neither() {
        const PROGRAM: u32 = 0xC8A2_CAC4;
        let mut code = testing::image(ROWS, PROGRAM);
        let after = testing::patched(ROWS, PROGRAM, &code);
        assert_eq!(code.iter().zip(&after).filter(|(a, b)| a != b).count(), 8);
        // The second place is another build's: nothing is written.
        let second = ROWS.iter().filter(|row| row.program == PROGRAM).nth(1).expect("two places");
        code[second.at as usize] ^= 1;
        assert_eq!(testing::patched(ROWS, PROGRAM, &code), code);
    }
}
