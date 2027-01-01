//! The mesh program of a run of merged draws (`Options::mesh_run`) and the program that adds up
//! the run's groups, run by a small interpreter over whole tables.

use super::bitcode::{Attr, Bin, Const, Op, Term, TypeDef, V, pred};
use super::lower::{self, Mac, run_draw, run_sum};
use super::mac_tests::EARLY;
use super::shader::Shader;
use super::{RUN_DIRECT, RUN_FIRST, RUN_GROUPS, RUN_GROUPS_MOST, RUN_MOST, RUN_SOURCE, RUN_TABLE, RUN_USER};
use crate::native::{HwStage, MeshIo, NativeProgram, RootParam, RootType, StageIo};
use crate::{io, ir, resource, structure};

/// What a program sees: its constants, its thread-group number, and its root buffers in dwords.
#[derive(Default)]
pub(super) struct World {
    pub(super) constants: [u32; 12],
    pub(super) group: u32,
    pub(super) srvs: Vec<(u8, Vec<u32>)>,
    pub(super) uavs: Vec<(u8, Vec<u32>)>,
    /// `SV_VertexID`, and what a vertex program stores: (element, column, bits).
    pub(super) vertex: u32,
    pub(super) outputs: Vec<(u32, u32, u32)>,
}

/// Runs `s` (one thread) on `w`: only what these programs are made of.
pub(super) fn run(s: &Shader, w: &mut World) {
    let (insts, blocks, consts, types, funcs) = (s.m.air_insts(), s.m.air_blocks(), s.m.air_consts(), s.m.air_types(), s.m.air_funcs());
    let mut vals: Vec<Vec<u32>> = vec![Vec::new(); insts.len()];
    let eval = |vals: &[Vec<u32>], v: V| -> Vec<u32> {
        match v {
            V::Inst(i) => vals[i as usize].clone(),
            V::Const(c) => match &consts[c as usize].1 {
                Const::Int(x) if matches!(types[consts[c as usize].0.0 as usize], TypeDef::Int(1)) => vec![*x as u32 & 1],
                Const::Int(x) => vec![*x as u32],
                Const::Float(x) => vec![*x],
                _ => vec![0xBAD0_BAD0],
            },
            _ => panic!("a global or function as a value"),
        }
    };
    let (mut b, mut from) = (s.entry, usize::MAX);
    for _ in 0..1000 {
        let joined: Vec<(u32, Vec<u32>)> = blocks[b]
            .phis
            .iter()
            .map(|&p| {
                let Op::Phi(ways) = &insts[p as usize].op else { panic!("a join") };
                (p, eval(&vals, ways.iter().find(|x| x.1 == from).expect("the edge taken").0))
            })
            .collect();
        for (p, x) in joined {
            vals[p as usize] = x;
        }
        for &i in &blocks[b].body {
            let one = |v: V| eval(&vals, v)[0];
            let r = match &insts[i as usize].op {
                &Op::Bin(op, x, y) => {
                    let (x, y) = (one(x), one(y));
                    vec![match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::Shl => x << y,
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::LShr => x >> y,
                        Bin::UDiv => x / y,
                        _ => panic!("not used here"),
                    }]
                }
                &Op::Cmp(p, x, y) => {
                    let (x, y) = (one(x), one(y));
                    vec![u32::from(match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SLT => (x as i32) < y as i32,
                        _ => panic!("not used here"),
                    })]
                }
                &Op::Select(c, x, y) => eval(&vals, if one(c) != 0 { x } else { y }),
                &Op::Extract(v, k) => vec![eval(&vals, v)[k as usize]],
                Op::Call(f, args) => {
                    let name = funcs[*f as usize].name.as_str();
                    let word = |a: usize| {
                        let byte = one(args[a]);
                        assert_eq!(byte % 4, 0);
                        byte as usize / 4
                    };
                    if name.starts_with("dx.op.rawBufferLoad") {
                        let slot = |r: &&(u8, V)| r.1 == args[1];
                        let from = match s.root_srvs.iter().find(slot) {
                            Some(&(slot, _)) => &w.srvs.iter().find(|b| b.0 == slot).expect("bound").1,
                            None => {
                                let slot = s.root_uavs.iter().find(|r| r.1 == args[1]).expect("a root buffer").0;
                                &w.uavs.iter().find(|b| b.0 == slot).expect("bound").1
                            }
                        };
                        let (at, mask) = (word(2), one(args[4]));
                        (0..4).map(|k| if mask >> k & 1 != 0 { from[at + k] } else { 0xBAD0_BAD0 }).collect()
                    } else if name.starts_with("dx.op.rawBufferStore") || name.starts_with("dx.op.atomicBinOp") {
                        let slot = s.root_uavs.iter().find(|r| r.1 == args[1]).expect("a root UAV").0;
                        let atomic = name.starts_with("dx.op.atomicBinOp");
                        let (at, mask) = if atomic { (word(3), 0) } else { (word(2), one(args[8])) };
                        let values: Vec<u32> = (4..args.len().min(8)).map(|k| one(args[k])).collect();
                        let to = &mut w.uavs.iter_mut().find(|b| b.0 == slot).expect("bound").1;
                        if atomic {
                            let old = to[at];
                            to[at] = old.wrapping_add(values[2]);
                            vals[i as usize] = vec![old];
                            continue;
                        }
                        for k in (0..4).filter(|k| mask >> k & 1 != 0) {
                            to[at + k] = values[k];
                        }
                        vec![0]
                    } else if name.starts_with("dx.op.cbufferLoadLegacy") {
                        w.constants[one(args[2]) as usize * 4..][..4].to_vec()
                    } else if name.starts_with("dx.op.groupId") {
                        vec![w.group]
                    } else if name.starts_with("dx.op.loadInput") {
                        vec![w.vertex]
                    } else if name.starts_with("dx.op.storeOutput") {
                        w.outputs.push((one(args[1]), one(args[3]), one(args[4])));
                        vec![0]
                    } else {
                        // Handles, which loads and stores name by themselves.
                        assert!(name.contains("andle"), "{name}");
                        vec![0]
                    }
                }
                _ => panic!("not used here"),
            };
            vals[i as usize] = r;
        }
        from = b;
        b = match blocks[b].term.expect("an end") {
            Term::Br(to) => to,
            Term::CondBr(c, yes, no) => if eval(&vals, c)[0] != 0 { yes } else { no },
            Term::Ret => return,
        };
    }
    panic!("the program does not end");
}

/// A run's table as the host writes it, before its first groups are added up.
fn table(sources: &[u32], stride: u32) -> Vec<u32> {
    let mut t = vec![0xDEAD_BEEF; (RUN_USER + stride * sources.len() as u32) as usize];
    (t[0], t[1]) = (sources.len() as u32, stride);
    t[RUN_SOURCE as usize..][..sources.len()].copy_from_slice(sources);
    t
}

/// The table after [`run_sum`], and the draws it left out.
fn summed(table: Vec<u32>, records: Vec<u32>, n00: bool) -> (Vec<u32>, u32) {
    let mut w = World { constants: [u32::from(n00), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], srvs: vec![(0, records)], uavs: vec![(0, table), (1, vec![0])], ..World::default() };
    run(&run_sum(), &mut w);
    (w.uavs[0].1.clone(), w.uavs[1].1[0])
}

/// Every thread group of the merged draw, as (its draw, its group there).
fn walked(table: &[u32], stride: u32) -> Vec<(u32, u32)> {
    let mut s = Shader::new(false);
    s.threads = Some([1, 1, 1]);
    let (e, i32t) = (s.entry, s.t.i32);
    let zero = s.m.i32(0);
    let row = s.op(e, "groupId.i32", Attr::ReadNone, i32t, 94, &[zero]);
    let d = run_draw(&mut s, row);
    let out = s.root_uav_handle(0, false);
    let (undef, mask, align, void) = (s.m.undef(i32t), s.m.i8(3), s.m.i32(4), s.t.void);
    s.op(e, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[out, zero, undef, d.group, d.user, undef, undef, mask, align]);
    s.m.terminate(e, Term::Ret);
    (0..table[RUN_GROUPS as usize])
        .map(|group| {
            let mut w = World { group, srvs: vec![(RUN_TABLE, table.to_vec())], uavs: vec![(0, vec![0; 2])], ..World::default() };
            run(&s, &mut w);
            let [group, user] = w.uavs[0].1[..] else { unreachable!() };
            assert_eq!((user - RUN_USER) % stride, 0);
            ((user - RUN_USER) / stride, group)
        })
        .collect()
}

/// The groups of draws one after another, as the draws one by one would run them.
fn apart(groups: &[u32]) -> Vec<(u32, u32)> {
    groups.iter().zip(0..).flat_map(|(&n, draw)| (0..n).map(move |g| (draw, g))).collect()
}

#[test]
fn a_merged_run_has_the_groups_of_its_draws_in_their_order() {
    // Direct draws, and records of whole counts, of `(n, 0, 0)`, of none, 16 bytes apart.
    let sources = [RUN_DIRECT | 2, 0, 16, RUN_DIRECT, 32, 48, RUN_DIRECT | 1];
    let records = vec![3, 1, 1, 9, 0, 1, 1, 9, 4, 0, 0, 9, 5, 0, 1, 9];
    let (t, lost) = summed(table(&sources, 5), records.clone(), true);
    assert_eq!((walked(&t, 5), lost), (apart(&[2, 3, 0, 0, 4, 5, 1]), 0));
    // The merged draw's arguments.
    assert_eq!(t[RUN_GROUPS as usize..][..3], [15, 1, 1]);
    // Without that reading of `(n, 0, 0)`, a record with a zero draws nothing.
    let (t, _) = summed(table(&sources, 5), records, false);
    assert_eq!(walked(&t, 5), apart(&[2, 3, 0, 0, 0, 0, 1]));
}

#[test]
fn every_length_of_run_finds_its_draws() {
    for n in [1, 2, 3, 63, 64, 65, 127, RUN_MOST] {
        let groups: Vec<u32> = (0..n).map(|i| (i * 7 + n) % 4).collect();
        let sources: Vec<u32> = groups.iter().map(|g| RUN_DIRECT | g).collect();
        let (t, lost) = summed(table(&sources, 3), vec![0; 3], true);
        assert_eq!((walked(&t, 3), lost), (apart(&groups), 0), "{n} draws");
    }
}

/// A draw that would take the merged one past what a mesh draw may have is left out whole and
/// counted; the draws after it that fit are still there.
#[test]
fn a_draw_past_the_most_groups_is_left_out_whole_and_counted() {
    let sources = [RUN_DIRECT | 1, 0, RUN_DIRECT | 2];
    let (t, lost) = summed(table(&sources, 1), vec![u32::MAX, 1, 1], true);
    assert_eq!((t[RUN_GROUPS as usize], lost), (3, 1));
    assert_eq!(walked(&t, 1), [(0, 0), (2, 0), (2, 1)]);
    // Alone, the largest record is held to that limit as the list's clamp holds it.
    let (t, lost) = summed(table(&[0], 1), vec![u32::MAX, 1, 1], true);
    assert_eq!((t[RUN_GROUPS as usize], lost), (RUN_GROUPS_MOST, 0));
    assert_eq!(t[RUN_FIRST as usize], 0);
}

/// A mesh program whose output comes from its group number and its first root constant.
fn translated(mesh_run: bool) -> lower::Lowered {
    const PROGRAM: &[u32] = &[
        0x7E04_0208, // v_mov_b32 v2, s8: the root constant
        0x7E06_0505, // v_readfirstlane_b32 s3, v5: the group
        0x7E06_0203, // v_mov_b32 v3, s3
        0x7E0E_0280, // v_mov_b32 v7, 0
        0xF800_08CF, 0x0707_0302, // exp pos0 v2, v3, v7, v7 done
        0xF800_0941, 0x0000_0007, // exp prim v7 done
        0xBF81_0000, // s_endpgm
    ];
    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: false,
        vgprs: 256,
        layout: vec![RootParam { slot: 0, root: RootType::Constants, user_data: 0, sgprs: 1, table_offset_dwords: 0, base_register: 0 }],
        used: vec![],
        io: StageIo::Ms(MeshIo { outputs: vec![], clip_cntl: 0, threads: 3, max_vertices: 3, max_primitives: 3, topology: 2, lds_bytes: 0 }),
        code: PROGRAM.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![super::container::SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        }],
        prims: vec![],
        mesh_stride: 3,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        host_wave32: false,
        narrow_waves: false,
        halves_local: Default::default(),
        mac: Mac { air_direct: true, air_bounds_check: true, mesh_run, ..EARLY },
        view_marks: false,
    })
    .unwrap()
}

/// The merged form binds the run's table besides what the program binds, and both lower to AIR.
#[test]
fn a_merged_mesh_program_binds_its_table_alone_besides() {
    let (plain, merged) = (translated(false), translated(true));
    assert_eq!((&plain.root_srvs[..], &merged.root_srvs[..]), (&[][..], &[RUN_TABLE][..]));
    assert_eq!(plain.user_data, merged.user_data);
    assert_eq!(merged.user_data.len(), 1);
    for l in [&plain, &merged] {
        assert!(super::air::extract_hair_part(&l.dxil).is_some());
    }
    assert!(super::air::extract_hair_part(&super::mesh_run_sum(true)).is_some());
    assert!(super::air::extract_hair_part(&super::mesh_run_sum(false)).is_some());
}
