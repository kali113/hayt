//! Synthetic console programs that reach their descriptors as the programs with kernels of our own do
//! (`crate::own_compute`), translated by Hayt: `tools/tests/own-compute.sh` runs the translations on the GPU beside
//! the kernels' own helpers (`bridge/metal/own/common.metal`), over the same heap and tables.

use super::{HostShader, StaticSampler, lower};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

/// SOP1 `s_mov_b32 sdst, src0` (`src0`: an SGPR, 128 + n an inline constant).
const fn mov(sdst: u32, src0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | 0x03 << 8 | src0
}

/// SMEM `s_load_dwordx{4,8}` (op 2, 3) or `s_buffer_load_dwordx4` (op 10) of `s[dst..]` from `s[base..]` at `offset`.
const fn smem(op: u32, dst: u32, base: u32, offset: u32) -> [u32; 2] {
    [0x3D << 26 | op << 18 | dst << 6 | base >> 1, 125 << 25 | offset]
}

/// `v_mov_b32 vdst, src0` (`src0`: 0..105 an SGPR, 128 + n an inline constant, 256 + n a VGPR).
const fn v_mov(vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | 0x01 << 9 | src0
}

/// MIMG `op v[vdata..], v[vaddr..], s[srsrc..] dmask:0xf dim:2D` (with `ssamp`, a sample; else unorm).
const fn mimg(op: u32, vdata: u32, vaddr: u32, srsrc: u32, ssamp: Option<u32>) -> [u32; 2] {
    let (unorm, ssamp) = match ssamp {
        Some(s) => (0, s),
        None => (1 << 12, 0),
    };
    [0x3C << 26 | op << 18 | unorm | 0xF << 8 | 1 << 3, ssamp >> 2 << 21 | srsrc >> 2 << 16 | vdata << 8 | vaddr]
}

/// The console's sampler words: clamped at the edges; linear, or the nearest texel.
const LINEAR_CLAMP: [u32; 4] = [0x92, 0, 0x0050_0000, 0];
const POINT_CLAMP: [u32; 4] = [0x92, 0, 0, 0];

/// User data dwords 4 and 5 are two tables, as in the title's programs. From the first, at byte 3232, a constant
/// buffer; from the second a constant buffer at byte 256, a texture at 32 and an unordered one at 192. Thread `x` of
/// 32 writes row 0: the texture's texel `(x, 0)`; row 1: the first constants at byte 424; row 2: the second at byte 8;
/// rows 3 and 4: the texture sampled at (0.31, 0.62), linearly and at the nearest texel.
fn tables() -> NativeProgram {
    let mut w = vec![mov(6, 4), mov(7, 128), mov(8, 5), mov(9, 128)];
    w.extend(smem(2, 12, 6, 3232));
    w.extend(smem(2, 16, 8, 256));
    w.extend(smem(3, 20, 8, 32));
    w.extend(smem(3, 28, 8, 192));
    w.push(0xBF8C_C07F); // s_waitcnt lgkmcnt(0)
    w.extend(smem(10, 36, 12, 424));
    w.extend(smem(10, 40, 16, 8));
    for (at, words) in [(44, LINEAR_CLAMP), (48, POINT_CLAMP)] {
        for (k, word) in words.into_iter().enumerate() {
            // s_mov_b32 with a literal.
            w.extend([mov(at + k as u32, 255), word]);
        }
    }
    w.push(0xBF8C_C07F);
    // v0 is the thread's x; v1 the row.
    w.push(v_mov(1, 128));
    w.extend(mimg(0x00, 2, 0, 20, None)); // image_load v[2:5], v[0:1]
    w.push(0xBF8C_3F70); // s_waitcnt vmcnt(0)
    w.extend(mimg(0x08, 2, 0, 28, None)); // image_store
    for (row, from) in [(1, 36), (2, 40)] {
        w.push(v_mov(1, 128 + row));
        w.extend((0..4).map(|k| v_mov(2 + k, from + k)));
        w.extend(mimg(0x08, 2, 0, 28, None));
    }
    // v_mov_b32 v8, 0.31; v_mov_b32 v9, 0.62
    w.extend([v_mov(8, 255), 0.31f32.to_bits(), v_mov(9, 255), 0.62f32.to_bits()]);
    for (row, sampler) in [(3, 44), (4, 48)] {
        w.extend(mimg(0x27, 2, 8, 20, Some(sampler))); // image_sample_lz
        w.push(0xBF8C_3F70);
        w.push(v_mov(1, 128 + row));
        w.extend(mimg(0x08, 2, 0, 28, None));
        w.push(0xBF8C_3F70);
    }
    w.push(0xBF81_0000); // s_endpgm

    let table = |user_data: u8, slot: u8| RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot,
    };
    let range = |kind, (user_data, slot): (u8, u8), byte: u32, dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: byte / 4,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data,
        slot,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![table(4, 0), table(5, 1)],
        used: vec![
            range(ResourceType::Cbv, (4, 0), 3232, 4),
            range(ResourceType::Cbv, (5, 1), 256, 4),
            range(ResourceType::Srv, (5, 1), 32, 8),
            range(ResourceType::Uav, (5, 1), 192, 8),
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1, threads: [32, 1, 1] }),
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// [`tables`] translated, with what it names.
pub(crate) fn translated_tables() -> (HostShader, Vec<UsedResource>) {
    let native = tables();
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let l = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        atomic_locks: false,
        halves_local: Default::default(),
        mac: lower::Mac { air_direct: true, ..Default::default() },
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        host_wave32: false,
        narrow_waves: false,
        view_marks: false,
    })
    .expect("lower");
    let host = HostShader {
        stage: HwStage::Cs,
        static_samplers: l.samplers.iter().map(|&w| StaticSampler::from_words(w)).collect(),
        dxil: l.dxil,
        user_data: l.user_data,
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_srv_bytes: l.root_srv_bytes,
        memory: l.memory,
        memory_writes: l.memory_writes,
        view_addresses: l.view_addresses,
        heap: l.heap,
        heap_writes: l.heap_writes,
        view_marks: l.view_marks,
        host_reads: Default::default(),
    };
    (host, native.used)
}

/// The translations for `tools/tests/own-compute.sh`, into `HAYT_OWN_DUMP_DIR`.
#[test]
#[ignore = "writes files for tools/tests/own-compute.sh"]
fn own_compute_dump_fixtures() {
    let dir = std::path::PathBuf::from(std::env::var_os("HAYT_OWN_DUMP_DIR").expect("HAYT_OWN_DUMP_DIR"));
    let write = |name: &str, dxil: &[u8]| {
        let hair = super::air::extract_hair_part(dxil).expect("lowered to AIR");
        std::fs::write(dir.join(name), hair).expect("write");
    };
    let mac = || lower::Mac { air_direct: true, ..Default::default() };
    let typed = super::typed_buffer_tests::lowered_with(mac());
    assert_eq!(typed.root_srvs, [super::VIEW_STRIDES]);
    write("typed.hair", &typed.dxil);
    {
        let _one = super::shader::CleanScope::new(super::clean::TYPED_ONE);
        let one = super::typed_buffer_tests::lowered_with(mac());
        assert!(one.root_srvs.is_empty());
        write("typed-one.hair", &one.dxil);
    }
    let (host, _) = translated_tables();
    assert_eq!(host.samplers, [LINEAR_CLAMP, POINT_CLAMP], "the samplers in the order first used");
    assert_eq!((host.user_data_dwords(), host.root_srvs.len()), (8, 0));
    write("tables.hair", &host.dxil);
}
