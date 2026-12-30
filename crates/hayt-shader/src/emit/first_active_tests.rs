//! Tests for `Options::first_active` (`v_readfirstlane_b32` under narrowed
//! `EXEC` in 32-lane compute shaders).

use super::bitcode::opt::check;
use super::halves_local_tests::{PROLOGUE, S_ENDPGM, native, store};
use super::{lower, shader::CleanScope};
use crate::{io, ir, resource, structure};

fn first_lane(narrow: &[u32], first_active: bool) -> (Vec<u64>, Vec<u8>) {
    let mut w = PROLOGUE.to_vec();
    w.push(0x3420_0085); // v_lshlrev_b32 v16, 5, v0
    w.extend(narrow);
    w.extend([
        0x7E18_0500, // v_readfirstlane_b32 s12, v0
        0xBEFE_03C1, // s_mov_b32 exec_lo, -1
        0x7E0A_020C, // v_mov_b32 v5, s12
    ]);
    w.extend(store(5, 0));
    w.push(S_ENDPGM);
    let mut native = native(&w, 32, 0);
    native.wave64 = false;
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let _clean = CleanScope::new(super::clean::ALL);
    check::arm(true);
    let dxil = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        view_marks: false,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        narrow_waves: false,
        halves_local: Default::default(),
        mac: lower::Mac {
            first_active,
            ..Default::default()
        },
        host_wave32: true,
    })
    .expect("translated")
    .dxil;
    let threads = check::ran();
    check::arm(false);
    assert_eq!(threads.len(), 32);
    let stored = threads.iter().map(|t| {
        let store = t
            .iter()
            .rfind(|e| e.0.contains("ufferStore"))
            .unwrap_or_else(|| panic!("no store: {t:?}"));
        store.1[4]
    });
    (stored.collect(), dxil)
}

#[test]
fn first_lane_read_under_narrowed_exec_reads_first_active_lane() {
    let from_5 = [0x7DA2_0084]; // v_cmpx_lt_u32 4, v0
    assert_eq!(first_lane(&from_5, true).0, [5; 32]);
    assert_eq!(first_lane(&from_5, false).0, [0; 32]);
}

#[test]
fn first_lane_read_with_empty_or_full_exec_matches_baseline() {
    let none = [0x7DA2_00C0]; // v_cmpx_lt_u32 64, v0
    assert_eq!(first_lane(&none, true).0, first_lane(&none, false).0);
    assert!(first_lane(&[], true) == first_lane(&[], false), "the same bytes");
}
