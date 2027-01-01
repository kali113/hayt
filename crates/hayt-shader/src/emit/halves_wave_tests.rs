//! What a console wave run as two 32-lane host waves must keep of the console's
//! order, in programs of a thread group of 64. The programs are written here by
//! hand; `tools/tests/halves-wave.sh` runs them on the GPU.

use super::lower::{self, Mac};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_NOP: u32 = 0xBF80_0000;
const S_BARRIER: u32 = 0xBF8A_0000;
/// `s_waitcnt_vscnt null, 0`: the wave's stores have landed.
const STORES_DONE: u32 = 0xBBFD_0000;

const fn sop1(op: u32, d: u32, a: u32) -> u32 {
    0xBE80_0000 | d << 16 | op << 8 | a
}
const fn sop2(op: u32, d: u32, a: u32, b: u32) -> u32 {
    0x8000_0000 | op << 23 | d << 16 | b << 8 | a
}
/// `b` is a VGPR's number, `a` any source code (a VGPR is 256 on).
const fn vop2(op: u32, d: u32, a: u32, b: u32) -> u32 {
    op << 25 | d << 17 | b << 9 | a
}
const fn v_mov(d: u32, a: u32) -> u32 {
    0x7E00_0200 | d << 17 | a
}
/// `v_cmp_<op>_u32 vcc, a, v<b>`.
const fn cmp(op: u32, a: u32, b: u32) -> u32 {
    0x7C00_0000 | op << 17 | b << 9 | a
}
/// An inline constant.
const fn k(n: u32) -> u32 {
    128 + n
}

/// `buffer_load_dword` or `buffer_store_dword v<data>, v<at>, s[0:3], 0 offen`.
const fn buffer_dword(store: bool, data: u32, at: u32) -> [u32; 2] {
    let op = if store { 0x1C } else { 0x0C };
    [0xE000_1000 | op << 18, 0x8000_0000 | data << 8 | at]
}

/// `s[0:3]`: a raw view at the root address in user data. `s7`: the group.
/// `v4`: 1000 times the group plus the thread. `v1`: 4 times the thread.
/// `s13`: the byte at which the group's 128 dwords begin.
fn start() -> Vec<u32> {
    vec![
        sop1(0x03, 7, 2),   // s_mov_b32 s7, s2
        sop1(0x03, 2, 193), // s_mov_b32 s2, -1
        sop1(0x03, 3, 255), // s_mov_b32 s3, the format of a raw view
        0x2101_6FAC,
        sop2(0x26, 12, 7, 255), // s_mul_i32 s12, s7, 1000
        1000,
        vop2(0x25, 4, 12, 0),    // v_add_nc_u32 v4, s12, v0
        sop2(0x1e, 13, 7, k(9)), // s_lshl_b32 s13, s7, 9
        vop2(0x1a, 1, k(2), 0),  // v_lshlrev_b32 v1, 2, v0
    ]
}

/// Turns of [`delay`] that put one half well behind the other.
const LATE: u32 = 4000;

/// Holds back the threads from 32 on (`upper`) or below 32 for a while, so
/// that one half of the wave is well ahead of the other. The turns add up in
/// `v10`, and into `v4` where they end on one given number, which they do not:
/// no compiler takes them out.
fn delay(upper: bool, turns: u32) -> Vec<u32> {
    vec![
        v_mov(10, 256), // v_mov_b32 v10, v0
        cmp(
            if upper { 0xc3 } else { 0xc4 },
            k(31) + u32::from(!upper),
            0,
        ), // 31 < v0, or 32 > v0
        sop1(0x24, 16, 106), // s_and_saveexec_b64 s[16:17], vcc
        0xBF88_0007,    // s_cbranch_execz over
        sop1(0x03, 18, k(0)), // s_mov_b32 s18, 0
        vop2(0x0b, 10, 256 + 10, 10), // v_mul_u32_u24 v10, v10, v10
        vop2(0x25, 10, k(13), 10), // v_add_nc_u32 v10, 13, v10
        sop2(0x00, 18, 18, k(1)), // s_add_u32 s18, s18, 1
        0xBF0A_0000 | 255 << 8 | 18, // s_cmp_lt_u32 s18, the turns
        turns,
        0xBF85_FFFA, // s_cbranch_scc1 back
        // over:
        sop1(0x04, 126, 16), // s_mov_b64 exec, s[16:17]
        cmp(0xc2, 255, 10),  // v_cmp_eq_u32 vcc, ?, v10
        0x1234_5677,
        0xD501_000A, // v_cndmask_b32 v10, 0, 1, vcc
        k(0) | k(1) << 9 | 106 << 18,
        vop2(0x25, 4, 256 + 10, 4), // v_add_nc_u32 v4, v10, v4
    ]
}

/// Each thread stores `v4`, has `between`, reads what the thread 32 on stored
/// (the other half of the wave) and stores the two added up, 64 dwords on.
pub(super) fn half_reads_half(turns: u32, between: u32) -> Vec<u32> {
    let mut w = start();
    w.extend(delay(true, turns));
    w.push(vop2(0x25, 7, 13, 1)); // v_add_nc_u32 v7, s13, v1
    w.extend(buffer_dword(true, 4, 7));
    w.push(between);
    w.extend([vop2(0x1d, 2, 255, 7), 128]); // v_xor_b32 v2, 128, v7
    w.extend(buffer_dword(false, 5, 2));
    w.push(vop2(0x25, 6, 256 + 5, 4)); // v_add_nc_u32 v6, v5, v4
    w.extend([vop2(0x25, 7, 255, 7), 256]); // v_add_nc_u32 v7, 256, v7
    w.extend(buffer_dword(true, 6, 7));
    w.push(S_ENDPGM);
    w
}

/// Thread `t` reads dword `t / 16` of its group, which nothing has written;
/// then threads 0 to 3 put 7 in those four, as the console's wave does once
/// all its lanes have read; and each stores what it read, 64 dwords on. Gives
/// the byte offset of the instruction where `between` stands too.
pub(super) fn half_replaces_what_half_reads(turns: u32, between: u32) -> (Vec<u32>, usize) {
    let mut w = start();
    w.push(vop2(0x16, 2, k(4), 0)); // v_lshrrev_b32 v2, 4, v0
    w.push(vop2(0x1a, 2, k(2), 2)); // v_lshlrev_b32 v2, 2, v2
    w.push(vop2(0x25, 2, 13, 2)); // v_add_nc_u32 v2, s13, v2
    w.extend(delay(true, turns));
    w.extend(buffer_dword(false, 5, 2));
    let at = 4 * w.len();
    w.push(between);
    w.push(vop2(0x25, 7, 13, 1)); // v_add_nc_u32 v7, s13, v1
    w.push(v_mov(6, k(7))); // v_mov_b32 v6, 7
    w.push(cmp(0xd4, k(4), 0)); // v_cmpx_gt_u32 exec, 4, v0
    w.extend(buffer_dword(true, 6, 7));
    w.push(sop1(0x04, 126, 193)); // s_mov_b64 exec, -1
    w.extend([vop2(0x25, 7, 255, 7), 256]); // v_add_nc_u32 v7, 256, v7
    w.extend(buffer_dword(true, 5, 7));
    w.push(S_ENDPGM);
    (w, at)
}

/// Where the mask of [`behind_a_branch_on_vcc`] comes from.
#[derive(Clone, Copy)]
enum Mask {
    /// A word of group memory that lane 0 wrote, every lane loading it from
    /// one address: the same in both halves.
    Shared,
    /// The thread id: the lower half's lanes pass the compare, the upper's not.
    PerLane,
    /// A word of group memory each lane loads from an address of its own.
    OwnAddress,
    /// A word of a buffer every lane loads.
    Buffer,
}

/// [`half_replaces_what_half_reads`] behind a branch on VCC (no lane takes it
/// where the mask is [`Mask::Shared`] or [`Mask::Buffer`]): the console wave
/// takes it as one. Gives where the meeting goes too.
fn behind_a_branch_on_vcc(turns: u32, mask: Mask) -> (Vec<u32>, u32) {
    let (mut w, at) = half_replaces_what_half_reads(turns, S_NOP);
    let begin = start().len();
    let mut head = vec![
        v_mov(2, k(0)),                        // v_mov_b32 v2, 0
        v_mov(9, k(0)),                        // v_mov_b32 v9, 0
        cmp(0xc2, k(0), 0),                    // v_cmp_eq_u32 vcc, 0, v0
        sop1(0x24, 16, 106),                   // s_and_saveexec_b64 s[16:17], vcc
        0xD834_0000, 2 | 9 << 8,               // ds_write_b32 v2, v9
        sop1(0x04, 126, 16),                   // s_mov_b64 exec, s[16:17]
    ];
    match mask {
        Mask::Shared => head.extend([0xD8D8_0000, 9 << 24 | 2]), // ds_read_b32 v9, v2
        Mask::OwnAddress => head.extend([0xD8D8_0000, 9 << 24 | 1]), // ds_read_b32 v9, v1
        Mask::Buffer => {
            head.extend([v_mov(2, 13), vop2(0x25, 2, k(16), 2)]); // a dword nothing writes
            head.extend(buffer_dword(false, 9, 2));
        }
        Mask::PerLane => {}
    }
    head.push(match mask {
        Mask::PerLane => cmp(0xc4, k(32), 0), // v_cmp_gt_u32 vcc, 32, v0
        _ => cmp(0xc2, k(7), 9),              // v_cmp_eq_u32 vcc, 7, v9
    });
    head.push(0xBF87_0000 | (w.len() - begin - 1) as u32); // s_cbranch_vccnz to the end
    // (The meeting goes behind the `s_nop`, which `ir` drops.)
    let at = (at + 4 * head.len() + 4) as u32;
    w.splice(begin..begin, head);
    (w, at)
}

pub(super) fn native(words: &[u32]) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 32,
        layout: vec![RootParam {
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            // Two user SGPRs, then the group's x.
            // (And 512 bytes of group memory where a program writes it.)
            rsrc2: 2 << 1 | 1 << 7 | u32::from(words.contains(&0xD834_0000)) << 15,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `words` lowered to AIR for a host of 32-lane waves.
pub(super) fn lowered(words: &[u32], mac: Mac) -> Result<lower::Lowered, crate::ShaderError> {
    let native = native(words);
    let p = ir::build(&native.code, true, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    lower::lower(&lower::Parts {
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
        narrow_waves: true,
        halves_local: Default::default(),
        mac: Mac {
            air_direct: true,
            ..mac
        },
        host_wave32: true,
    })
}

fn metallib(container: &[u8]) -> Vec<u8> {
    let hair = super::air::extract_hair_part(container).expect("lowered to AIR");
    let at = hair
        .windows(4)
        .position(|w| w == b"MTLB")
        .expect("a metallib");
    hair[at..].to_vec()
}

/// [`half_replaces_what_half_reads`] as a program listed to meet behind its
/// load (`emit::Options::meet_before`).
fn listed() -> Mac {
    // (The instruction behind the `s_nop`, which `ir` drops.)
    let at = half_replaces_what_half_reads(LATE, S_NOP).1 as u32 + 4;
    Mac { meet_before: at, ..Default::default() }
}

#[test]
#[ignore = "writes the metallibs tools/tests/halves-wave.sh runs"]
fn writes_halves_wave_metallibs() {
    let dir = std::path::PathBuf::from(
        std::env::var("HAYT_AIR_DUMP_DIR").expect("HAYT_AIR_DUMP_DIR unset"),
    );
    let programs = [
        ("wait-none", half_reads_half(LATE, S_NOP), Mac::default()),
        ("wait", half_reads_half(LATE, STORES_DONE), Mac::default()),
        ("wait-barrier", half_reads_half(LATE, S_BARRIER), Mac::default()),
        ("replace", half_replaces_what_half_reads(LATE, S_NOP).0, Mac::default()),
        ("replace-listed", half_replaces_what_half_reads(LATE, S_NOP).0, listed()),
        ("replace-barrier", half_replaces_what_half_reads(LATE, S_BARRIER).0, Mac::default()),
        ("replace-branch", behind_a_branch_on_vcc(LATE, Mask::Shared).0, Mac::default()),
        ("replace-branch-listed", behind_a_branch_on_vcc(LATE, Mask::Shared).0, Mac { meet_before: behind_a_branch_on_vcc(LATE, Mask::Shared).1, ..Default::default() }),
        // For timing: nothing held back, so that a meeting's own cost shows.
        ("time-wait-none", half_reads_half(1, S_NOP), Mac::default()),
        ("time-wait", half_reads_half(1, STORES_DONE), Mac::default()),
        ("time-replace", half_replaces_what_half_reads(1, S_NOP).0, Mac::default()),
        ("time-replace-listed", half_replaces_what_half_reads(1, S_NOP).0, listed()),
    ];
    for (name, words, mac) in programs {
        match lowered(&words, mac) {
            Ok(l) => {
                eprintln!(
                    "{name}: wave {:?}, root UAVs {:?}, user data {}, split barriers {}",
                    l.wave_size,
                    l.root_uavs,
                    l.user_data.len(),
                    l.split_barriers
                );
                std::fs::write(dir.join(format!("{name}.metallib")), metallib(&l.dxil)).unwrap();
            }
            Err(e) => eprintln!("{name}: refused: {e}"),
        }
    }
}

/// The halves of a console wave meet at a wait for stores that stands alone, as
/// at the barrier it stood beside; not where nothing was stored before it.
#[test]
fn a_lone_wait_for_stores_is_where_the_halves_meet() {
    let barriers = |words: &[u32]| {
        lowered(words, Mac::default())
            .expect("lowered")
            .split_barriers
    };
    assert_eq!(barriers(&half_reads_half(LATE, S_NOP)), 0);
    assert_eq!(barriers(&half_reads_half(LATE, STORES_DONE)), 1);
    let mut unstored = start();
    unstored.extend([STORES_DONE]);
    unstored.extend(buffer_dword(false, 5, 1));
    unstored.extend(buffer_dword(true, 5, 1));
    unstored.push(S_ENDPGM);
    assert_eq!(barriers(&unstored), 0);
}

/// A listed program's halves meet ahead of the instruction at its offset, as
/// at a barrier there. An offset that is no instruction every thread runs (one
/// `ir` drops, the middle of one, or one behind a skip) places nothing, and
/// the translation says so.
#[test]
fn a_listed_program_meets_where_it_is_listed_to_or_says_not() {
    let words = half_replaces_what_half_reads(LATE, S_NOP).0;
    let barriers = |words: &[u32], meet_before| {
        let _ = lower::take_meeting_places();
        let mac = Mac { meet_before, ..Default::default() };
        let n = lowered(words, mac).expect("lowered").split_barriers;
        (n, lower::take_meeting_places())
    };
    let at = listed().meet_before;
    assert_eq!(barriers(&words, 0), (0, None));
    assert_eq!(barriers(&words, at), (1, Some(1)));
    assert_eq!(barriers(&words, at - 4), (0, Some(0)), "the s_nop");
    assert_eq!(barriers(&words, at + 2), (0, Some(0)), "inside an instruction");
    let mut skipped = start();
    skipped.extend([
        cmp(0xc4, k(32), 0), // v_cmp_gt_u32 vcc, 32, v0
        sop1(0x24, 16, 106), // s_and_saveexec_b64 s[16:17], vcc
        0xBF88_0001,         // s_cbranch_execz over
    ]);
    let inside = 4 * skipped.len() as u32;
    skipped.extend([v_mov(6, k(7)), sop1(0x04, 126, 16)]); // over: s_mov_b64 exec, s[16:17]
    skipped.extend(buffer_dword(true, 6, 1));
    skipped.push(S_ENDPGM);
    assert_eq!(barriers(&skipped, inside), (0, Some(0)), "behind a skip");
    // Behind a branch on VCC: only where both halves are shown to hold the
    // same mask. (The others are never run: a half alone at a barrier hangs.)
    let placed = |mask| {
        let (words, at) = behind_a_branch_on_vcc(LATE, mask);
        let (all, places) = barriers(&words, at);
        (all - barriers(&words, 0).0, places)
    };
    assert_eq!(placed(Mask::Shared), (1, Some(1)));
    assert_eq!(placed(Mask::PerLane), (0, Some(0)));
    assert_eq!(placed(Mask::OwnAddress), (0, Some(0)));
    assert_eq!(placed(Mask::Buffer), (0, Some(0)));
    assert_eq!(super::far_trees_meeting("1c4b3c0547e3e6fa"), 0x51f8);
    assert_eq!(super::far_trees_meeting("0000000000000000"), 0);
}
