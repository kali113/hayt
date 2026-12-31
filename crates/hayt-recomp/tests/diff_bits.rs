//! Differential tests for the prefixed and bit-twiddling instructions: `lock` RMW,
//! `xchg`/`xadd`/`cmpxchg`, `cmpxchg16b`, `rep` string ops, `bt*`, BMI1/BMI2,
//! shld/shrd, flag moves (`pushfq`/`popfq`/`lahf`/`sahf`) and the small leftovers.
//! Same snippet ABI as `diff.rs`. Atomicity itself cannot be told apart in a
//! single-threaded run; these tests pin the values and flags.
#![cfg(target_os = "macos")]

mod common;

use common::bits_cases::*;
use common::*;

fn check(label: &str, tables: usize, build: fn(&mut Vec<Case>)) {
    if !have_tools() {
        eprintln!("skipped: needs Rosetta 2 and clang");
        return;
    }
    let mut cases = vec![];
    build(&mut cases);
    run_cases(label, cases, tables);
}

#[test]
fn lock_xchg_cmpxchg_match_x86() {
    check("bits_lock", 0, lock_cases);
}

#[test]
fn bit_tests_match_x86() {
    check("bits_bt", 0, bt_cases);
}

#[test]
fn bmi_match_x86() {
    check("bits_bmi", 0, bmi_cases);
}

#[test]
fn string_flags_and_misc_match_x86() {
    check("bits_misc", 0, misc_cases);
}
