//! A mesh program as compute (`Options::mesh_pull`). The GPU comparison with the mesh route is
//! `tools/tests/mesh-pull.sh`, over the metallibs [`writes_mesh_pull_metallibs`] writes.

use super::bitcode::Term;
use super::container::SigElement;
use super::lower::{self, Mac};
use super::mac_tests::EARLY;
use super::bitcode::Attr;
use super::shader::Shader;
use crate::native::Usage;
use crate::native::{HwStage, MeshIo, NativeProgram, StageIo, VsOutput};
use crate::{io, ir, resource, structure};

/// The threads of a group of the test's mesh program, its vertices and primitives.
const THREADS: u32 = 3;

/// Three threads: thread `t` of group `g` writes the corner `(x, y, 0.5 + 0.1 x, 1)`, with `x`
/// 0.3 g - 0.7 or (thread 1) 0.3 g + 0.7 and `y` likewise for thread 2, and the parameter
/// `(t, g, 0.5 + 0.1 x, 1)`. Thread 0 exports the triangle, the others a culled primitive.
const PROGRAM: &[u32] = &[
    0xD765_0001, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
    0x7E04_0505, // v_readfirstlane_b32 s2, v5: the group
    0x7E04_0D01, // v_cvt_f32_u32 v2, v1
    0x7E06_0C02, // v_cvt_f32_u32 v3, s2
    0x7E0E_02F2, // v_mov_b32 v7, 1.0
    0x7D84_0281, // v_cmp_eq_u32 vcc, 1, v1
    0x0208_0EF3, // v_cndmask_b32 v4, -1.0, v7
    0x7D84_0282, // v_cmp_eq_u32 vcc, 2, v1
    0x0210_0EF3, // v_cndmask_b32 v8, -1.0, v7
    // (Products and sums that a fused multiply-add would round differently.)
    0x1006_06FF, 0x3E99_999A, // v_mul_f32 v3, 0.3, v3
    0x1008_08FF, 0x3F33_3333, // v_mul_f32 v4, 0.7, v4
    0x1010_10FF, 0x3F33_3333, // v_mul_f32 v8, 0.7, v8
    0x0608_0903, // v_add_f32 v4, v3, v4
    0x0610_1103, // v_add_f32 v8, v3, v8
    0x1012_08FF, 0x3DCC_CCCD, // v_mul_f32 v9, 0.1, v4
    0x0612_12FF, 0x3F00_0000, // v_add_f32 v9, 0.5, v9: a depth the vertex's bits decide
    0xF800_00CF, 0x0709_0804, // exp pos0 v4, v8, v9, v7
    0xF800_020F, 0x0709_0302, // exp param0 v2, v3, v9, v7
    0x7E14_02FF, 0x0020_0400, // v_mov_b32 v10, corners 0, 1, 2
    0x7E16_02FF, 0x8000_0000, // v_mov_b32 v11, culled
    0x7D84_0280, // v_cmp_eq_u32 vcc, 0, v1
    0x0214_150B, // v_cndmask_b32 v10, v11, v10
    0xF800_0941, 0x0000_000A, // exp prim v10 done
    0xBF81_0000, // s_endpgm
];

fn element(name: &str, kind: u8, interp: u8, row: u32) -> SigElement {
    SigElement { name: name.into(), index: 0, kind, comp: 9, interp, row: Some(row), col: 0, cols: 4, usage: 0, half: false }
}

fn signature() -> Vec<SigElement> {
    vec![element("SV_Position", 3, 4, 0), element("TEXCOORD", 0, 2, 1)]
}

fn translated(mesh_pull: bool) -> lower::Lowered {
    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: true,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(MeshIo {
            outputs: vec![VsOutput { param: 0, usage: Usage::Generic, row: 1, fp16: false, pack2: false }],
            clip_cntl: 0,
            threads: THREADS,
            max_vertices: THREADS,
            max_primitives: THREADS,
            topology: 2,
            lds_bytes: 0,
        }),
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
        outputs: signature(),
        prims: vec![],
        mesh_stride: THREADS,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        host_wave32: false,
        narrow_waves: false,
        halves_local: Default::default(),
        // (With the fast float flags the game is translated with.)
        mac: Mac { air_direct: true, air_bounds_check: true, dxil_fast_math: true, mesh_pull, ..EARLY },
        view_marks: false,
    })
    .unwrap()
}

/// A pixel program: target 0 is the parameter.
fn pixel() -> Vec<u8> {
    let mut s = Shader::new(true);
    s.inputs.push(SigElement { usage: 0xF, ..element("TEXCOORD", 0, 2, 1) });
    s.outputs.push(SigElement { usage: 0xF, ..element("SV_Target", 16, 0, 0) });
    let b = s.entry;
    let (void, i32t, f32t) = (s.t.void, s.t.i32, s.t.f32);
    for c in 0..4u8 {
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(c), s.m.undef(i32t)];
        let x = s.op(b, "loadInput.f32", Attr::ReadNone, f32t, 4, &args);
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(c), x];
        s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &args);
    }
    s.m.terminate(b, Term::Ret);
    s.finish_with_air(0, true, true)
}

fn metallib(container: &[u8]) -> Vec<u8> {
    let hair = super::air::extract_hair_part(container).expect("lowered to AIR");
    let at = hair.windows(4).position(|w| w == b"MTLB").expect("a metallib");
    hair[at..].to_vec()
}

#[test]
fn a_pulled_mesh_program_writes_only_the_ring_and_has_its_vertex_program() {
    let mesh = translated(false);
    assert!(mesh.root_uavs.is_empty() && mesh.root_srvs.is_empty());
    let mut pulled = translated(true);
    assert_eq!((&pulled.root_srvs[..], &pulled.root_uavs[..]), (&[super::PULL_RECORD][..], &[super::PULL_RING][..]));
    let mut whole = host(std::mem::take(&mut pulled.dxil));
    whole.root_uavs = pulled.root_uavs.clone();
    assert!(super::pull_only_writes_ring(&whole));
    let data = super::pull_split(&mut whole).expect("a vertex program");
    let rest = whole.dxil;
    // Position and one parameter, four floats each.
    assert_eq!(data.0, 32);
    assert!(super::air::extract_hair_part(&rest).is_some(), "the compute form lowered to AIR");
    assert!(super::air::extract_hair_part(&data.1).is_some(), "the vertex program lowered to AIR");
}

fn host(dxil: Vec<u8>) -> super::HostShader {
    super::HostShader {
        stage: HwStage::Ms,
        dxil,
        user_data: vec![],
        samplers: vec![],
        static_samplers: vec![],
        root_cbvs: vec![],
        root_srvs: vec![],
        root_uavs: vec![],
        root_srv_bytes: vec![],
        memory: false,
        memory_writes: false,
        view_addresses: false,
        heap: false,
        heap_writes: false,
        view_marks: false,
        host_reads: Default::default(),
    }
}

#[test]
fn outputs_the_ring_cannot_carry_stay_on_the_mesh_route() {
    let position = element("SV_Position", 3, 4, 0);
    let param = element("TEXCOORD", 0, 2, 1);
    let refused = |outputs: &[SigElement], prims: &[SigElement]| lower::pull_refused(outputs, prims).is_some();
    assert!(!refused(&[position.clone(), param.clone()], &[]));
    assert!(refused(std::slice::from_ref(&param), &[]), "no position");
    assert!(refused(&[position.clone(), element("SV_ClipDistance", 6, 2, 2)], &[]));
    assert!(refused(&[position.clone(), element("SV_RenderTargetArrayIndex", 4, 1, 2)], &[]));
    assert!(refused(&[position], &[param]), "a per-primitive output");
    let mut writer = host(vec![]);
    writer.root_uavs = vec![super::PULL_RING];
    assert!(super::pull_only_writes_ring(&writer));
    writer.memory_writes = true;
    assert!(!super::pull_only_writes_ring(&writer), "title memory writes");
    (writer.memory_writes, writer.heap_writes) = (false, true);
    assert!(!super::pull_only_writes_ring(&writer), "view writes");
    (writer.heap_writes, writer.root_uavs) = (false, vec![2, super::PULL_RING]);
    assert!(!super::pull_only_writes_ring(&writer), "a root UAV of its own");
}

#[test]
#[ignore = "writes the metallibs tools/tests/mesh-pull.sh runs"]
fn writes_mesh_pull_metallibs() {
    let dir = std::path::PathBuf::from(std::env::var("HAYT_AIR_DUMP_DIR").expect("HAYT_AIR_DUMP_DIR unset"));
    let mut pulled = host(translated(true).dxil);
    let (stride, vertex) = super::pull_split(&mut pulled).unwrap();
    assert_eq!(stride, 32);
    for (name, container) in [
        ("mesh", translated(false).dxil),
        ("kernel", pulled.dxil),
        ("vertex", vertex),
        ("pixel", pixel()),
        ("prep", super::mesh_pull_prep(true)),
    ] {
        std::fs::write(dir.join(format!("{name}.metallib")), metallib(&container)).unwrap();
    }
}

/// Claims for `draws` (their groups) one after another in a ring of `size` data bytes at 4096 whose
/// cursor stands at `cursor`: what each draw's record holds, and the draws counted as lost.
fn claimed(draws: &[u32], size: u32, cursor: u32) -> (Vec<Vec<u32>>, u32) {
    use super::mesh_run_tests::{World, run};
    let (threads, stride) = (3, 32);
    let most = (size - stride) / (threads * (stride + super::PULL_INDEX_BYTES));
    let prep = lower::pull_prep();
    let mut ring = vec![0; 1024];
    ring[super::PULL_CURSOR_AT as usize / 4] = cursor;
    let mut records = Vec::new();
    for (k, &groups) in draws.iter().enumerate() {
        let at = super::PULL_RECORDS_AT + k as u32 * super::PULL_RECORD_BYTES;
        // By turns direct, and from the title's record `(groups, 0, 0)`.
        let record = k as u32 % 2;
        let constants = [at, 4096, size, threads, stride, most, if record == 0 { groups } else { 7 }, 2 * record];
        let mut w = World { constants, srvs: vec![(0, vec![groups, 0, 0])], uavs: vec![(0, ring)], ..World::default() };
        run(&prep, &mut w);
        ring = w.uavs.remove(0).1;
        records.push(ring[at as usize / 4..][..16].to_vec());
    }
    (records, ring[super::PULL_OVERFLOWS_AT as usize / 4])
}

#[test]
fn draws_get_places_of_their_own_inside_the_ring() {
    let bytes = |groups: u32| (groups * 3 * 44 + 32).next_multiple_of(lower::PULL_CLAIM_BYTES);
    // Room for all but the draw of four groups, which claims nothing: the last one still fits.
    let draws = [1, 3, 0, 2, 4, 1];
    let size = bytes(1) + bytes(3) + bytes(2) + bytes(1) + 16;
    let (records, lost) = claimed(&draws, size, 0);
    assert_eq!(lost, 1);
    let mut end = 4096;
    for (k, (&groups, r)) in draws.iter().zip(&records).enumerate() {
        if groups == 0 || k == 4 {
            assert_eq!((&r[4..7], &r[8..13]), (&[0; 3][..], &[0; 5][..]), "draw {k} draws nothing");
            continue;
        }
        let (vertices, indices, first) = (r[0], r[1], r[2]);
        assert!(vertices >= end && vertices == first * 32 && indices == vertices + groups * 3 * 32, "draw {k}: {r:?}");
        assert_eq!((&r[4..7], &r[8..13]), (&[groups, 1, 1][..], &[groups * 9, 1, indices / 4, 0, 0][..]), "draw {k}");
        end = indices + groups * 3 * 12;
    }
    assert!(end <= 4096 + size);
    // A cursor past the end, as claims that lost a race leave it: nothing is placed, or claimed.
    for cursor in [size / 64 - 1, size / 64, u32::MAX / 2] {
        let (records, lost) = claimed(&[1, 2], size, cursor);
        assert_eq!(lost, 2);
        assert!(records.iter().all(|r| r[4..7] == [0; 3] && r[8..13] == [0; 5]));
    }
}
