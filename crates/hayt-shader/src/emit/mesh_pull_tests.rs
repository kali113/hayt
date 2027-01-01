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
    translated_for(mesh_pull, 0)
}

fn translated_for(mesh_pull: bool, pull_unread: u128) -> lower::Lowered {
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
        mac: Mac { air_direct: true, air_bounds_check: true, dxil_fast_math: true, mesh_pull, pull_unread, ..EARLY },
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
        reach: Default::default(),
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
    let clip = element("SV_ClipDistance", 6, 2, 2);
    assert!(!refused(&[position.clone(), clip.clone()], &[]));
    assert!(refused(&[position.clone(), clip, element("SV_CullDistance", 7, 2, 3)], &[]));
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

/// [`PROGRAM`] with four clip distances (its x, which cuts the first groups' triangles, its depth,
/// and 1.0 twice, which clips nothing) and a second parameter that [`PIXEL`] does not read.
fn clipped_program() -> Vec<u32> {
    let mut words = PROGRAM.to_vec();
    let at = words.iter().position(|&w| w == 0xF800_020F).unwrap();
    words.splice(at..at, [
        0xF800_00DF, 0x0707_0904, // exp pos1 v4, v9, v7, v7
        0xF800_021F, 0x0202_0202, // exp param1 v2, v2, v2, v2
    ]);
    words
}

/// Target 0 is the first parameter, interpolated.
const PIXEL: &[u32] = &[
    0xC808_0000, 0xC809_0001, // v_interp_p1/p2_f32 v2, attr0.x
    0xC80C_0100, 0xC80D_0101, // v3, attr0.y
    0xC810_0200, 0xC811_0201, // v4, attr0.z
    0xC814_0300, 0xC815_0301, // v5, attr0.w
    0xF800_180F, 0x0504_0302, // exp mrt0 v2, v3, v4, v5 done vm
    0xBF81_0000, // s_endpgm
];

/// What a clipped pair is translated to: on its own, as compute, and linked as the pairs over
/// Metal's limit on a mesh stage's outputs are.
struct Clipped {
    mesh: super::HostShader,
    pixel: super::HostShader,
    pulled: super::HostShader,
    /// The compute form without what the pixel program does not read.
    lean: super::HostShader,
    unread: u128,
    linked_mesh: super::HostShader,
    linked_pixel: super::HostShader,
}

fn clipped() -> Clipped {
    use crate::dxbc::{Container, FourCC};
    let native = |stage, vgprs, io, words: &[u32]| NativeProgram {
        stage,
        wave64: true,
        vgprs,
        layout: vec![],
        used: vec![],
        io,
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let param = |param, row| VsOutput { param, usage: Usage::Generic, row, fp16: false, pack2: false };
    let ms = native(
        HwStage::Ms,
        256,
        StageIo::Ms(MeshIo {
            outputs: vec![param(0, 2), param(1, 3)],
            clip_cntl: 0x0040_000F,
            threads: THREADS,
            max_vertices: THREADS,
            max_primitives: THREADS,
            topology: 2,
            lds_bytes: 0,
        }),
        &clipped_program(),
    );
    let ps = native(
        HwStage::Ps,
        8,
        StageIo::Ps {
            inputs: vec![crate::native::PsInput {
                usage: Usage::Generic,
                row: 2,
                mask: 0xF,
                attr: 0,
                flat: false,
                fp16: false,
                pack2: false,
                row2: 0,
            }],
            input_addr: 1 << 1,
            db_shader_control: 0,
            patches: vec![],
        },
        PIXEL,
    );
    let passed = |usage| {
        let mut second = element("TEXCOORD", 0, 2, 3);
        second.index = 1;
        let mut list = vec![element("SV_Position", 3, 4, 0), element("SV_ClipDistance", 6, 2, 1), element("TEXCOORD", 0, 2, 2), second];
        list.iter_mut().for_each(|e| e.usage = usage);
        list
    };
    let ms_bytes = crate::dxbc::build(&[
        (FourCC::OSG1, &super::container::signature(&passed(0xF), false)),
        (FourCC::PSG1, &super::container::signature(&[], false)),
    ]);
    let ps_bytes = crate::dxbc::build(&[
        (FourCC::ISG1, &super::container::signature(&passed(0), true)),
        (FourCC::OSG1, &super::container::signature(&[element("SV_Target", 16, 0, 0)], false)),
    ]);
    // As the game is translated.
    let options = super::Options { air_direct: true, air_bounds_check: true, dxil_fast_math: true, ..Default::default() };
    let (mc, pc) = (Container::parse(&ms_bytes).unwrap(), Container::parse(&ps_bytes).unwrap());
    let raised = |n: &NativeProgram| {
        let p = ir::build(&n.patched_code(), n.wave64, n.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).unwrap();
        let io = io::raise(&p, n).unwrap();
        (p, st, res, io)
    };
    let (m, p) = (raised(&ms), raised(&ps));
    let ms_in = super::EmitInput { c: &mc, native: &ms, p: &m.0, st: &m.1, res: &m.2, io: &m.3 };
    let ps_in = super::EmitInput { c: &pc, native: &ps, p: &p.0, st: &p.1, res: &p.2, io: &p.3 };
    let pixel = super::emit_pruned(&ps_in, options, None).unwrap();
    // As `translate_linked` plans level 8.
    let outputs = super::signature(mc.part(FourCC::OSG1).unwrap().data).unwrap();
    let live = lower::idle_clip(&m.0, &m.3, &outputs);
    assert_eq!(live, [(1, 0b0011)], "two of the distances can clip");
    let mut reads = super::pixel_input_reads(&pixel.dxil).unwrap();
    lower::plan_merge(&mut reads, &outputs, false, true, true, false, true, None, &live);
    let mesh = super::emit_pruned(&ms_in, options, None).unwrap();
    let pull_unread = super::pull_unread(&mesh.dxil, Some(&pixel.dxil));
    Clipped {
        mesh,
        lean: super::emit_pruned(&ms_in, super::Options { mesh_pull: true, pull_unread, ..options }, None).unwrap(),
        unread: pull_unread,
        pulled: super::emit_pruned(&ms_in, super::Options { mesh_pull: true, ..options }, None).unwrap(),
        linked_mesh: super::emit_pruned(&ms_in, options, Some(&reads)).unwrap(),
        linked_pixel: super::emit_pruned(&ps_in, options, Some(&reads)).unwrap(),
        pixel,
    }
}

/// The compute form of a linked pair's mesh program is made from the title's own program, so its
/// vertex program declares every output as the title's own pixel program reads it.
#[test]
fn a_clipped_or_linked_pair_has_a_compute_form_of_the_titles_own_programs() {
    use crate::dxbc::{Container, FourCC};
    let mut c = clipped();
    let declared = |dxil: &[u8], part| -> Vec<(String, u32, u8, Option<u32>, u8)> {
        let c = Container::parse(dxil).unwrap();
        let list = super::signature(c.part(part).unwrap().data).unwrap();
        list.into_iter().filter(|e| e.row.is_some()).map(|e| (e.name, e.index, e.kind, e.row, e.cols)).collect()
    };
    assert!(super::pull_only_writes_ring(&c.pulled));
    let (stride, vertex) = super::pull_split(&mut c.pulled).expect("a vertex program");
    assert_eq!(stride, 64, "position, distances and two parameters");
    let whole = declared(&c.mesh.dxil, FourCC::OSG1);
    assert_eq!(whole.iter().map(|e| e.2).collect::<Vec<_>>(), [3, 6, 0, 0]);
    assert_eq!(declared(&vertex, FourCC::OSG1), whole);
    let linked = declared(&c.linked_mesh.dxil, FourCC::OSG1);
    assert!(linked != whole && linked.iter().any(|e| (e.2, e.4) == (6, 2)) && linked.len() == 3, "{linked:?}");
    for (what, dxil) in [
        ("mesh", &c.mesh.dxil),
        ("kernel", &c.pulled.dxil),
        ("vertex", &vertex),
        ("pixel", &c.pixel.dxil),
        ("linked mesh", &c.linked_mesh.dxil),
        ("linked pixel", &c.linked_pixel.dxil),
    ] {
        assert!(super::air::extract_hair_part(dxil).is_some(), "{what} lowered to AIR");
    }
    // The pixel stage's arguments are the linked program's: the title's own takes the same.
    assert!(c.pixel.binds_as(&c.linked_pixel));
    let mut other = c.pixel.clone();
    other.root_srvs.push(3);
    assert!(!other.binds_as(&c.linked_pixel));
}

/// The ring holds only what the pixel program reads, and the vertex program declares every output.
#[test]
fn what_no_pixel_program_reads_is_not_in_the_ring() {
    use crate::dxbc::{Container, FourCC};
    let mut c = clipped();
    assert_eq!(c.unread, 0xF << (4 * 3), "the second parameter");
    assert!(super::pull_only_writes_ring(&c.lean) && c.lean.binds_as(&c.pulled));
    let (_, whole) = super::pull_split(&mut c.pulled).unwrap();
    let (stride, lean) = super::pull_split(&mut c.lean).unwrap();
    assert_eq!(stride, 48);
    let declared = |dxil: &[u8]| Container::parse(dxil).unwrap().part(FourCC::OSG1).unwrap().data.to_vec();
    assert_eq!(declared(&whole), declared(&lean));
    let code = |dxil: &[u8]| super::air::extract_hair_part(dxil).expect("lowered to AIR").len();
    assert!(code(&c.lean.dxil) < code(&c.pulled.dxil) && code(&lean) < code(&whole), "less is worked out and read");
    // No pixel program: neither parameter. What is not understood: every channel.
    assert_eq!(super::pull_unread(&c.mesh.dxil, None), 0xFF << (4 * 2));
    assert_eq!(super::pull_unread(&c.mesh.dxil, Some(b"no container")), 0);
    assert_eq!(super::pull_unread(b"no container", None), 0);
    // The same name one row on is still the one that is read.
    assert_eq!(super::pull_unread(&translated(false).dxil, Some(&c.pixel.dxil)), 0);
    // A pixel program that reads what the mesh program does not name.
    let other = crate::dxbc::build(&[(FourCC::ISG1, &super::container::signature(&[SigElement { usage: 1, ..element("COLOR", 0, 2, 2) }], true))]);
    assert_eq!(super::pull_unread(&c.mesh.dxil, Some(&other)), 0);
}

/// An element keeps its components from the first to the last that is read; the rest is 0.
#[test]
fn a_vertex_in_the_ring_has_the_components_that_are_read() {
    use super::mesh_run_tests::{World, run};
    let outputs = [
        element("SV_Position", 3, 4, 0),
        SigElement { usage: 0xF, ..element("SV_ClipDistance", 6, 2, 1) },
        element("TEXCOORD", 0, 2, 2),
        SigElement { comp: 5, ..element("TEXCOORD", 0, 1, 3) },
        SigElement { col: 1, cols: 3, ..element("TEXCOORD", 0, 2, 4) },
    ];
    // (Rows 0 and 1 are not arbitrary: kept whole whatever is said of them.)
    let unread = 0xFF | 0b1001 << 8 | 0xF << 12 | 0b1010 << 16;
    let (program, stride) = lower::pull_vertex(&outputs, unread);
    assert_eq!(stride, 4 * (4 + 4 + 2 + 1));
    let ring: Vec<u32> = (0..44).map(|k| 1000 + k).collect();
    let mut w = World { vertex: 2, srvs: vec![(super::PULL_RING, ring)], ..World::default() };
    run(&program, &mut w);
    let at = |k: u32| 1000 + 2 * 11 + k;
    let want = [
        vec![at(0), at(1), at(2), at(3)],
        vec![at(4), at(5), at(6), at(7)],
        vec![0, at(8), at(9), 0],
        vec![0, 0, 0, 0],
        vec![0, at(10), 0],
    ];
    let want: Vec<(u32, u32, u32)> =
        want.iter().zip(0..).flat_map(|(v, id)| v.iter().zip(0..).map(move |(x, c)| (id, c, *x)).collect::<Vec<_>>()).collect();
    assert_eq!(w.outputs, want);
}

/// The ring holds what earlier draws left in it: a distance the mesh program never writes must
/// not be taken from there, where it may be negative.
#[test]
fn a_clip_distance_never_written_clips_nothing() {
    use super::mesh_run_tests::{World, run};
    let outputs = [
        SigElement { usage: 0xF, ..element("SV_Position", 3, 4, 0) },
        SigElement { usage: 0b0011, ..element("SV_ClipDistance", 6, 2, 1) },
        SigElement { usage: 0b0001, ..element("TEXCOORD", 0, 2, 2) },
    ];
    let (program, stride) = lower::pull_vertex(&outputs, 0);
    assert_eq!(stride, 48);
    let ring: Vec<u32> = (0..36).map(|k| 0x8000_0000 | k).collect();
    let mut w = World { vertex: 2, srvs: vec![(super::PULL_RING, ring)], ..World::default() };
    run(&program, &mut w);
    for (element, column, bits) in &w.outputs {
        let place = 0x8000_0000 | (2 * 12 + 4 * element + column);
        assert_eq!(*bits, if *element == 1 && *column > 1 { 0 } else { place }, "element {element}, column {column}");
    }
    assert_eq!(w.outputs.len(), 12);
}

#[test]
#[ignore = "writes the metallibs tools/tests/mesh-pull.sh runs"]
fn writes_mesh_pull_metallibs() {
    let dir = std::path::PathBuf::from(std::env::var("HAYT_AIR_DUMP_DIR").expect("HAYT_AIR_DUMP_DIR unset"));
    let mut pulled = host(translated(true).dxil);
    let (stride, vertex) = super::pull_split(&mut pulled).unwrap();
    assert_eq!(stride, 32);
    let mut c = clipped();
    let (stride, clip_vertex) = super::pull_split(&mut c.pulled).unwrap();
    assert_eq!(stride, 64);
    let (stride, lean_vertex) = super::pull_split(&mut c.lean).unwrap();
    assert_eq!(stride, 48);
    for (name, container) in [
        ("mesh", translated(false).dxil),
        ("mesh-pixel", pixel()),
        ("kernel", pulled.dxil),
        ("vertex", vertex),
        ("pixel", pixel()),
        ("prep", super::mesh_pull_prep(true)),
        // The clipped pair: both stages as they are, and against the linked pair's mesh route.
        ("clip-mesh", c.mesh.dxil.clone()),
        ("clip-mesh-pixel", c.pixel.dxil.clone()),
        ("linked-mesh", c.linked_mesh.dxil),
        ("linked-mesh-pixel", c.linked_pixel.dxil),
        ("clip-kernel", c.pulled.dxil.clone()),
        ("clip-vertex", clip_vertex.clone()),
        ("clip-pixel", c.pixel.dxil.clone()),
        ("linked-kernel", c.pulled.dxil),
        ("linked-vertex", clip_vertex),
        ("linked-pixel", c.pixel.dxil.clone()),
        // And without the parameter the pixel program does not read.
        ("lean-mesh", c.mesh.dxil),
        ("lean-mesh-pixel", c.pixel.dxil.clone()),
        ("lean-kernel", c.lean.dxil),
        ("lean-vertex", lean_vertex),
        ("lean-pixel", c.pixel.dxil),
    ] {
        std::fs::write(dir.join(format!("{name}.metallib")), metallib(&container)).unwrap();
    }
}

/// The header the test's claims use: not the ring's first.
const HEADER: u32 = 16;

/// Claims for `draws` (their groups) one after another in a ring of `size` data bytes at 4096 whose
/// cursor stands at `cursor`: what each draw's record holds, the draws counted as lost and those
/// counted as past `line`.
fn claimed(draws: &[u32], size: u32, cursor: u32, line: u32) -> (Vec<Vec<u32>>, u32, u32) {
    use super::mesh_run_tests::{World, run};
    let (threads, stride) = (3, 32);
    let most = (size - stride) / (threads * (stride + super::PULL_INDEX_BYTES));
    let prep = lower::pull_prep();
    let mut ring = vec![0; 1024];
    ring[(HEADER + super::PULL_CURSOR_AT) as usize / 4] = cursor;
    let mut records = Vec::new();
    for (k, &groups) in draws.iter().enumerate() {
        let at = super::PULL_RECORDS_AT + k as u32 * super::PULL_RECORD_BYTES;
        // By turns direct, and from the title's record `(groups, 0, 0)`.
        let record = k as u32 % 2;
        let constants = [at, 4096, size, threads, stride, most, if record == 0 { groups } else { 7 }, 2 * record, HEADER, line, 0, 0];
        let mut w = World { constants, srvs: vec![(0, vec![groups, 0, 0])], uavs: vec![(0, ring)], ..World::default() };
        run(&prep, &mut w);
        ring = w.uavs.remove(0).1;
        records.push(ring[at as usize / 4..][..16].to_vec());
    }
    assert_eq!(ring[..HEADER as usize / 4], [0; 4], "another part's header");
    (records, ring[(HEADER + super::PULL_OVERFLOWS_AT) as usize / 4], ring[(HEADER + super::PULL_CROWDED_AT) as usize / 4])
}

#[test]
fn draws_get_places_of_their_own_inside_the_ring() {
    let bytes = |groups: u32| (groups * 3 * 44 + 32).next_multiple_of(lower::PULL_CLAIM_BYTES);
    // Room for all but the draw of four groups, which claims nothing: the last one still fits.
    let draws = [1, 3, 0, 2, 4, 1];
    let size = bytes(1) + bytes(3) + bytes(2) + bytes(1) + 16;
    // (The line lies where the third draw ends: the last one alone is past it.)
    let (records, lost, crowded) = claimed(&draws, size, 0, bytes(1) + bytes(3) + bytes(2));
    assert_eq!((lost, crowded), (1, 1));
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
        let (records, lost, crowded) = claimed(&[1, 2], size, cursor, 0);
        assert_eq!((lost, crowded), (2, 0));
        assert!(records.iter().all(|r| r[4..7] == [0; 3] && r[8..13] == [0; 5]));
    }
}
