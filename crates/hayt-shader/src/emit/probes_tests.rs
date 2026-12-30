//! A program of our own in the shape of the light probes' question: the eight cells about a point asked for in code
//! written out for every way they can lie and be used. The loop's words are written over it as over the title's
//! program, and both are run through Hayt's control flow for every such way.

use super::super::lower::{self, Mac};
use super::{FIRST, SECOND, apply, put};
use crate::ir::{self, Exit, Program};
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{io, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const LEVEL: u32 = 2;
const SIZE: [i32; 3] = [8, 8, 4];
const FLAGS: u32 = 0x41;

/// A place's registers (SGPRs by number, then the VGPRs) and how far its words jump.
struct Place {
    words: &'static [u32; 48],
    /// Scalar registers of the point's cell, the level, the flags and the grid's width and height.
    cell: [u32; 3],
    level: u32,
    flags: u32,
    wide: u32,
    high: u32,
    /// The vector register of the flags behind, and the one the buffer is read through.
    out: u32,
    temp: u32,
    /// From the first word to where the console's stretch ends.
    join: usize,
}

const PLACES: [Place; 2] = [
    Place { words: &FIRST, cell: [80, 90, 18], level: 75, flags: 27, wide: 92, high: 93, out: 20, temp: 13, join: 0x2a068 - 0x243c },
    Place { words: &SECOND, cell: [75, 26, 18], level: 27, flags: 24, wide: 84, high: 85, out: 17, temp: 17, join: 0x50708 - 0x2b3cc },
];

/// An inline constant.
const fn number(n: u32) -> u32 {
    assert!(n <= 64);
    128 + n
}

fn sop1(op: u32, to: u32, from: u32) -> u32 {
    0xBE80_0000 | to << 16 | op << 8 | from
}

fn sop2(op: u32, to: u32, a: u32, b: u32) -> u32 {
    0x8000_0000 | op << 23 | to << 16 | b << 8 | a
}

fn sopc(op: u32, a: u32, b: u32) -> u32 {
    0xBF00_0000 | op << 16 | b << 8 | a
}

const S_MOV: u32 = 0x03;
const S_ADD: u32 = 0x02;
const S_AND: u32 = 0x0E;
const S_OR: u32 = 0x10;
const S_MUL: u32 = 0x26;

/// A `s_cbranch_scc1` whose target is set later.
fn branch(w: &mut Vec<u32>) -> usize {
    w.push(0xBF85_0000);
    w.len() - 1
}

fn land(w: &mut [u32], from: usize) {
    let by = w.len() - from - 1;
    assert!(by < 0x8000);
    w[from] |= by as u32;
}

/// Sets the flags behind and jumps far, to the word `join`.
fn leaf(w: &mut Vec<u32>, p: &Place, free: bool, join: usize) {
    w.push(if free { sop2(S_OR, 7, p.flags, number(8)) } else { sop1(S_MOV, 7, p.flags) });
    w.push(0x7E00_0200 | p.out << 17 | 7); // v_mov_b32 out, s7
    w.push(0xBE8C_1F00); // s_getpc_b64 s[12:13]
    let by = 4 * (join - w.len());
    w.extend([0x800C_FF0C, by as u32, 0x820D_800D, 0xBE80_200C]);
}

/// Cell `n` and those after it, each way out with a copy of the rest of its own.
fn ask(w: &mut Vec<u32>, p: &Place, n: u32, join: usize) {
    if n == 8 {
        return leaf(w, p, false, join);
    }
    // s_load_dwordx4 s[12:15], s[4:5], 0x640 again: a far jump of another path has used s[12:13].
    w.extend([0xF408_0302, 0xFA00_0640, 0xBF8C_C07F]);
    let mut outside = Vec::new();
    for (k, to) in [76, 77, 78].into_iter().enumerate() {
        w.push(sop2(S_ADD, to, p.cell[k], number(n >> k & 1)));
        w.push(sopc(0x0B, [p.wide, p.wide, p.high][k], to)); // s_cmp_le_u32 size, place
        outside.push(branch(w));
    }
    w.extend([sop2(S_OR, 7, 76, 77), sop2(S_OR, 7, 7, 78), sopc(0x04, 7, number(0))]);
    outside.push(branch(w));
    w.extend([sop2(S_ADD, 7, p.level, 76), sop2(S_MUL, 7, 7, p.wide), sop2(S_ADD, 7, 7, 77)]);
    w.extend([sop2(S_MUL, 7, 7, p.high), sop2(S_ADD, 7, 7, 78)]);
    w.push(0x7E00_0200 | p.temp << 17 | 7); // v_mov_b32 temp, s7
    w.extend([0xE000_2000, 0x8003_0000 | p.temp << 8 | p.temp, 0xBF8C_3F70]); // buffer_load_format_x
    w.extend([0x7E00_0500 | 7 << 17 | p.temp, sop2(S_AND, 7, 7, 8), sopc(0x06, 7, number(0))]);
    let free = branch(w);
    ask(w, p, n + 1, join);
    for at in outside {
        land(w, at);
    }
    ask(w, p, n + 1, join);
    land(w, free);
    leaf(w, p, true, join);
}

/// The unrolled program of a place, and the byte offset its question begins at.
fn unrolled(p: &Place) -> (Vec<u8>, usize) {
    let mut w: Vec<u32> = (0..3).map(|k| sop1(S_MOV, p.cell[k], k as u32)).collect();
    w.extend([sop1(S_MOV, p.level, 3), sop1(S_MOV, p.wide, number(SIZE[0] as u32))]);
    w.extend([sop1(S_MOV, p.high, number(SIZE[2] as u32)), sop1(S_MOV, p.flags, 0xFF), FLAGS]);
    w.push(sop1(S_MOV, 5, number(0)));
    let at = w.len();
    let join = at + p.join / 4;
    w.extend([sop2(S_MUL, p.level, p.level, p.wide), sop1(0x0B, 8, number(4))]); // s_brev_b32 s8, 4
    ask(&mut w, p, 0, join);
    assert!(w.len() <= join, "the question fits before the join");
    w.resize(join, S_ENDPGM);
    w.push(0x3402_0082); // v_lshlrev_b32 v1, 2, v0
    w.extend([0xF408_0202, 0xFA00_0000, 0xBF8C_C07F]); // s_load_dwordx4 s[8:11], s[4:5], 0
    w.extend([0xE070_1000, 0x8002_0001 | p.out << 8]); // buffer_store_dword out, v1, s[8:11], 0 offen
    w.push(S_ENDPGM);
    (w.iter().flat_map(|w| w.to_le_bytes()).collect(), 4 * at)
}

fn native(code: Vec<u8>) -> NativeProgram {
    let resource = |kind, table_offset_dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    let param = |root, sgprs, user_data, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 32,
        layout: vec![param(RootType::Constants, 4, 0, 0), param(RootType::Table, 1, 4, 1)],
        used: vec![resource(ResourceType::Uav, 0), resource(ResourceType::Srv, 0x190)],
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [64, 1, 1] }),
        code,
    }
}

/// One lane through the blocks Hayt found: the registers in, the flags the program stores.
fn run(program: &Program, p: &Place, constants: [u32; 4], word: &dyn Fn(u32) -> u32) -> u32 {
    let (mut s, mut v) = ([0u32; 106], [0u32; 64]);
    s[..4].copy_from_slice(&constants);
    let (mut block, mut scc, mut stored) = (0, false, None);
    for _ in 0..200 {
        let b = &program.blocks[block];
        for inst in &b.insts {
            let text = inst.machine.text(false);
            let (name, rest) = text.split_once(' ').unwrap_or((&text, ""));
            let o: Vec<&str> = rest.split([',', ' ']).filter(|o| !o.is_empty()).collect();
            let index = |t: &str| t.trim_start_matches(['s', 'v', '[']).split(':').next().unwrap().parse::<usize>().unwrap();
            let of = |t: &str| {
                if t.starts_with('s') {
                    return s[index(t)];
                }
                if t.starts_with('v') {
                    return v[index(t)];
                }
                let t = t.strip_prefix("lit(").map_or(t, |t| t.trim_end_matches(')'));
                match t.strip_prefix("0x") {
                    Some(hex) => u32::from_str_radix(hex, 16).unwrap(),
                    None => t.parse::<i64>().unwrap_or_else(|_| panic!("{text}")) as u32,
                }
            };
            let put = match name {
                "s_waitcnt" | "s_load_dwordx4" | "s_branch" | "s_cbranch_scc1" | "s_setpc_b64" | "s_getpc_b64" | "s_addc_u32" | "s_endpgm" => None,
                "buffer_load_format_x" => Some(word(of(o[1]))),
                "buffer_store_dword" => {
                    stored = Some(of(o[0]));
                    None
                }
                "v_mov_b32" | "v_readfirstlane_b32" | "s_mov_b32" => Some(of(o[1])),
                "s_brev_b32" => Some(of(o[1]).reverse_bits()),
                "v_lshlrev_b32" => Some(of(o[2]) << of(o[1])),
                "s_mul_i32" => Some(of(o[1]).wrapping_mul(of(o[2]))),
                // The far jumps' own sum goes nowhere here: Hayt's blocks already say where.
                "s_add_i32" | "s_add_u32" => Some(of(o[1]).wrapping_add(of(o[2]))),
                "s_and_b32" => Some(of(o[1]) & of(o[2])),
                "s_or_b32" => Some(of(o[1]) | of(o[2])),
                "s_lshr_b32" => Some(of(o[1]) >> of(o[2])),
                "s_cmp_le_u32" => {
                    scc = of(o[0]) <= of(o[1]);
                    None
                }
                "s_cmp_lt_u32" => {
                    scc = of(o[0]) < of(o[1]);
                    None
                }
                "s_cmp_lt_i32" => {
                    scc = (of(o[0]) as i32) < of(o[1]) as i32;
                    None
                }
                "s_cmp_eq_u32" => {
                    scc = of(o[0]) == of(o[1]);
                    None
                }
                _ => panic!("{text}"),
            };
            if let Some(put) = put {
                let to = if o[0].starts_with('v') { &mut v[..] } else { &mut s[..] };
                to[index(o[0])] = put;
            }
        }
        block = match b.exit {
            Exit::Jump(to) => to,
            Exit::Branch { taken, not_taken } => {
                if scc { taken } else { not_taken }
            }
            Exit::End => {
                assert_eq!(s[p.flags as usize], FLAGS, "the flags before stay");
                return stored.expect("the flags are stored");
            }
            Exit::Indirect => panic!("a far jump left unfollowed"),
        };
    }
    panic!("it does not end");
}

/// Whether some block leads back to one on the way to it.
fn loops(program: &Program) -> bool {
    fn walk(program: &Program, b: usize, on: &mut [u8]) -> bool {
        on[b] = 1;
        let found = program.blocks[b].exit.successors().into_iter().any(|n| on[n] == 1 || on[n] == 0 && walk(program, n, on));
        on[b] = 2;
        found
    }
    walk(program, 0, &mut vec![0; program.blocks.len()])
}

#[test]
fn the_loop_answers_as_the_unrolled_question_does() {
    for p in &PLACES {
        let (mut code, at) = unrolled(p);
        let long = ir::build(&code, true, 32).expect("the unrolled program");
        put(&mut code, at, p.words);
        let short = ir::build(&code, true, 32).expect("the looped program");
        // The written-out blocks are no part of the program any more, and the loop is one.
        assert!(long.blocks.len() > 1000 && short.blocks.len() < 16, "{} and {}", long.blocks.len(), short.blocks.len());
        assert!(!loops(&long) && loops(&short));
        let dead = at + 4 * p.words.len()..at + p.join;
        assert!(short.blocks.iter().all(|b| !dead.contains(&b.offset)), "dead code was decoded");

        // Outside on either side, on the edge and inside, on each axis; every set of used cells.
        for cell in 0..64 {
            let cell: [i32; 3] = std::array::from_fn(|k| [-1, 0, SIZE[k] - 1, SIZE[k]][cell >> (2 * k) & 3]);
            for used in 0..256u32 {
                let near = |n: u32| std::array::from_fn::<i32, 3, _>(|k| cell[k] + (n >> k & 1) as i32);
                let inside = |c: [i32; 3]| (0..3).all(|k| (0..SIZE[k]).contains(&c[k]));
                let number = |[x, y, z]: [i32; 3]| (((LEVEL as i32 * SIZE[0] + x) * SIZE[1] + y) * SIZE[2] + z) as u32;
                let word = |i: u32| {
                    let n = (0..8).find(|&n| inside(near(n)) && number(near(n)) == i).expect("a cell inside");
                    0x5000_0123 | (used >> n & 1) << 29
                };
                let constants = [cell[0] as u32, cell[1] as u32, cell[2] as u32, LEVEL];
                let free = (0..8).any(|n| inside(near(n)) && used >> n & 1 == 0);
                let want = FLAGS | u32::from(free) << 3;
                assert_eq!(run(&long, p, constants, &word), want, "unrolled: {cell:?}, {used:#x}");
                assert_eq!(run(&short, p, constants, &word), want, "looped: {cell:?}, {used:#x}");
            }
        }
    }
}

#[test]
fn the_looped_program_translates() {
    for p in &PLACES {
        let (mut code, at) = unrolled(p);
        put(&mut code, at, p.words);
        let native = native(code);
        let program = ir::build(&native.code, native.wave64, native.vgprs).expect("built");
        let st = structure::structure(&program).expect("structured");
        let res = resource::track(&program, &native.layout, native.stage, Some(&st)).expect("resources");
        let io = io::raise(&program, &native).expect("io");
        for (air_direct, host_wave32) in [(false, false), (true, true)] {
            let made = lower::lower(&lower::Parts {
                native: &native,
                p: &program,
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
                host_wave32,
                narrow_waves: false,
                halves_local: Default::default(),
                mac: Mac { air_direct, ..Mac::default() },
            })
            .expect("lowered");
            assert!(!made.dxil.is_empty());
        }
    }
}

#[test]
fn only_the_one_program_is_changed() {
    // Each loop's far jump lands where its place ends, inside the program.
    for ((at, words), (p, end)) in super::PLACES.into_iter().zip(PLACES.iter().zip([0x2a068, 0x50708])) {
        assert_eq!((words, at + p.join), (&p.words[..], end));
        assert!(at + 4 * words.len() < end && end < super::PROGRAM.0);
    }
    let mut other = native(vec![0; super::PROGRAM.0]);
    apply(&mut other);
    assert!(other.code.iter().all(|&b| b == 0), "the right length, another program");
    let mut short = native(vec![0; 64]);
    apply(&mut short);
    assert!(short.code.iter().all(|&b| b == 0));
}
