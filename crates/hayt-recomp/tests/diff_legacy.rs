//! Differential tests for the legacy (non-VEX) SSE integer forms, AES-NI, PCLMULQDQ and
//! `vphminposuw`: x86-64 under Rosetta 2 against the lifted arm64 build, 300 random inputs each.
//! The operand buffers and result registers are those of `diff_vex.rs` (`pre`/`vcase`); the result
//! ymm0 is stored whole, so a legacy form that wrongly touched the upper half would show.
//! The ymm forms (VAES, VPCLMULQDQ), SSE4a and `adcx`/`adox` raise SIGILL under Rosetta 2; `kat.rs` covers them.
#![cfg(target_os = "macos")]

mod common;

use common::legacy_cases::*;
use common::*;

#[test]
fn legacy_sse_integer_forms_match_x86() {
    let mut v = vec![];
    legacy_cases(&mut v);
    run_cases("diff_legacy", v, 0);
}

#[test]
fn aes_and_clmul_match_x86() {
    let mut v = vec![];
    aes_cases(&mut v);
    run_cases("diff_aes", v, 0);
}
