//! A made-up interpreter for the groups' tests, and made-up programs for it.
//! Nothing of it is the title's: its opcodes are its own, one byte each.
//!
//! A group's test writes a small program with the same fault as the script it
//! mends, shows with [`run`] that it fails, changes it with [`patched`] and
//! made-up rows, and shows that it passes. [`image`] makes a program of a
//! shipped row's length that holds its signature.

use super::{Row, apply};

/// The opcodes. Numbers after them are little-endian.
pub(super) mod op {
    /// Stops.
    pub(crate) const END: u8 = 0;
    /// `i32` on the stack.
    pub(crate) const PUSH: u8 = 1;
    /// Local `u8` on the stack.
    pub(crate) const LOAD: u8 = 2;
    /// The top of the stack into local `u8`.
    pub(crate) const STORE: u8 = 3;
    /// Adds the two on top.
    pub(crate) const ADD: u8 = 4;
    /// `a b LT` is `a < b`; so are the four after it for theirs.
    pub(crate) const LT: u8 = 5;
    pub(crate) const GE: u8 = 6;
    pub(crate) const EQ: u8 = 7;
    pub(crate) const GT: u8 = 8;
    pub(crate) const LE: u8 = 9;
    /// To the `u16` address.
    pub(crate) const JMP: u8 = 10;
    /// To the `u16` address if the top of the stack is zero.
    pub(crate) const JZ: u8 = 11;
    /// The rest of the frame.
    pub(crate) const WAIT: u8 = 12;
    /// One more event of kind `u8`.
    pub(crate) const HIT: u8 = 13;
    /// One more in local `u8`.
    pub(crate) const INC: u8 = 14;
}

/// What a run came to.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Ran {
    /// The frame in which the program ended, if it did.
    pub(super) ended_at: Option<u32>,
    pub(super) locals: [i32; 16],
    /// Events by kind.
    pub(super) hits: [u32; 8],
}

/// Runs `code` from its start for at most `frames` frames.
pub(super) fn run(code: &[u8], frames: u32) -> Ran {
    let mut ran = Ran { ended_at: None, locals: [0; 16], hits: [0; 8] };
    let (mut at, mut stack) = (0usize, Vec::new());
    let mut frame = 0;
    // A loop without a wait is a fault of the test's program.
    let mut steps = 0u32;
    while frame < frames {
        let byte = |i: usize| code[at + i];
        let address = || usize::from(u16::from_le_bytes([byte(1), byte(2)]));
        let mut pop = || stack.pop().expect("a value on the stack");
        steps += 1;
        assert!(steps < 100_000, "no wait at {at}");
        at += match byte(0) {
            op::END => {
                ran.ended_at = Some(frame);
                break;
            }
            op::PUSH => {
                stack.push(i32::from_le_bytes(std::array::from_fn(|i| byte(1 + i))));
                5
            }
            op::LOAD => {
                stack.push(ran.locals[usize::from(byte(1))]);
                2
            }
            op::STORE => {
                ran.locals[usize::from(byte(1))] = pop();
                2
            }
            code @ (op::ADD | op::LT | op::GE | op::EQ | op::GT | op::LE) => {
                let (b, a): (i32, i32) = (pop(), pop());
                stack.push(match code {
                    op::ADD => a.wrapping_add(b),
                    op::LT => i32::from(a < b),
                    op::GE => i32::from(a >= b),
                    op::EQ => i32::from(a == b),
                    op::GT => i32::from(a > b),
                    _ => i32::from(a <= b),
                });
                1
            }
            op::JMP => {
                at = address();
                0
            }
            op::JZ => {
                if pop() == 0 {
                    at = address();
                    0
                } else {
                    3
                }
            }
            op::WAIT => {
                frame += 1;
                steps = 0;
                1
            }
            op::HIT => {
                ran.hits[usize::from(byte(1))] += 1;
                2
            }
            op::INC => {
                ran.locals[usize::from(byte(1))] += 1;
                2
            }
            other => panic!("no opcode {other} at {at}"),
        };
    }
    ran
}

/// `code` as it is after `rows` are applied to it as the code of `program`.
pub(super) fn patched(rows: &[Row], program: u32, code: &[u8]) -> Vec<u8> {
    let mut code = code.to_vec();
    apply(rows.iter(), program, &mut code);
    code
}

/// Code of `program` of the length its rows name, zero but for their `from`
/// bytes: for tests over shipped rows.
pub(super) fn image(rows: &[Row], program: u32) -> Vec<u8> {
    let mine = || rows.iter().filter(|row| row.program == program);
    let mut code = vec![0; mine().next().expect("a row of the program").code_len as usize];
    for row in mine() {
        code[row.at as usize..][..row.from.len()].copy_from_slice(row.from);
    }
    code
}
