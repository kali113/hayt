//! Differential tests: every instruction class the lifter supports is
//! assembled into a tiny function, run as original x86-64 (Rosetta 2) and as
//! lifted arm64 on the same pseudo-random inputs, and the outputs (result,
//! captured flags, xmm lanes) must match bit for bit.
//!
//! Snippet ABI (Windows x64): `fn(rcx = a, rdx = b, r8 = out)` for integer
//! cases and `fn(xmm0 = a, xmm1 = b, r8 = out)` for floating point ones.
//! `out[0..5]` = CF ZF SF OF PF bytes, `out[8..16]` = result, `out[16..32]` =
//! extra result, `out[32..64]` is scratch. Only flags the architecture defines
//! for the instruction are captured.
#![cfg(target_os = "macos")]

mod common;

use common::cases::{fp_cases, int_cases};
use common::*;

#[test]
fn lifted_instruction_classes_match_x86() {
    if !have_tools() {
        eprintln!("skipped: needs Rosetta 2 and clang");
        return;
    }
    let mut cases = vec![];
    int_cases(&mut cases);
    fp_cases(&mut cases);
    run_cases("diff", cases, 1);
}
