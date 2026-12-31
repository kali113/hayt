//! Differential tests for the VEX forms (AVX, AVX2, FMA, F16C): each instruction is
//! assembled in 128-bit, 256-bit and memory-operand forms, run as x86-64 under
//! Rosetta 2 and as lifted arm64, and the full 256-bit result must match bit for bit.
//!
//! Every snippet starts with a prelude that fills three 32-byte operand buffers
//! from its inputs (`out+128` A, `out+160` B, `out+192` C) and loads them into
//! ymm1, ymm2, ymm3 (ymm0 and ymm4 get C, so 128-bit forms also prove the upper
//! half is zeroed). The result ymm0 goes to `out+64`, ymm4 to `out+96`.
#![cfg(target_os = "macos")]

mod common;

use common::vex_cases::*;
use common::*;

#[test]
fn vex_moves_broadcasts_and_lane_ops_match_x86() {
    check("vex_move", |v| {
        move_cases(v);
        lane_cases(v);
    });
}

#[test]
fn vex_shifts_blends_masks_and_flags_match_x86() {
    check("vex_shift", |v| {
        shift_cases(v);
        flag_cases(v);
    });
}

#[test]
fn vex_conversions_and_fma_match_x86() {
    check("vex_cvt", |v| {
        convert_cases(v);
        fma_cases(v);
    });
}

fn check(label: &str, build: fn(&mut Vec<Case>)) {
    if !have_tools() {
        eprintln!("skipped: needs Rosetta 2 and clang");
        return;
    }
    let mut cases = vec![];
    build(&mut cases);
    run_cases(label, cases, 0);
}

#[test]
fn vex_arithmetic_and_integer_match_x86() {
    check("vex_arith", arith_cases);
}

#[test]
fn vex_immediate_forms_match_x86() {
    check("vex_imm", imm_cases);
}
