//! Point sampling with an immediate sampler rounds the coordinate up where
//! the sampler asks for rounding (`lower::image`, `nudge_point`).

use super::lower;
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{io, ir, resource, structure};

const SAMPLE_LZ: u32 = 0xF09C_0F00;
const FLAT: u32 = 1 << 3;
const CUBE: u32 = 3 << 3;
const ARRAY: u32 = 5 << 3;
/// Clamp on all three axes.
const CLAMP: u32 = 0x92;
const TRUNC_COORD: u32 = 1 << 27;
/// Magnification and minification: linear.
const LINEAR: u32 = 1 << 20 | 1 << 22;

fn program(sample: u32, word0: u32, word2: u32) -> Vec<u32> {
    vec![
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF40C_0302,
        0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0x0
        0xF408_0502,
        0xFA00_0020, // s_load_dwordx4 s[20:23], s[4:5], 0x20
        0xF408_0A02,
        0xFA00_0040, // s_load_dwordx4 s[40:43], s[4:5], 0x40
        0xBE88_03FF,
        word0, // s_mov_b32 s8, word0
        0xBE89_03FF,
        0x00FF_F000, // s_mov_b32 s9, 0xfff000
        0xBE8A_03FF,
        word2, // s_mov_b32 s10, word2
        0xBE8B_0380, // s_mov_b32 s11, 0
        0x3420_0084, // v_lshlrev_b32 v16, 4, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE038_1000,
        0x8005_0C10, // buffer_load_dwordx4 v[12:15], v16, s[20:23], 0 offen
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        sample,
        0x0043_040C, // v[4:7], v[12:], s[12:19], s[8:11]
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE078_1000,
        0x800A_0410, // buffer_store_dwordx4 v[4:7], v16, s[40:43], 0 offen
        0xBF81_0000, // s_endpgm
    ]
}

fn lowered(sample: u32, word0: u32, word2: u32) -> lower::Lowered {
    let range = |kind, table_offset_dwords, dwords, stride| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride,
        dwords,
        user_data: 0,
        slot: 0,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![
            range(ResourceType::Srv, 0, 8, 0),
            range(ResourceType::Srv, 8, 4, 16),
            range(ResourceType::Uav, 16, 4, 0),
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: 1 << 1, threads: [32, 1, 1] }),
        code: program(sample, word0, word2).iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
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
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        host_wave32: false,
        narrow_waves: false,
        halves_local: Default::default(),
        mac: Default::default(),
        view_marks: false,
    })
    .expect("lowers")
}

/// How many instructions `sample` takes with the sampler words over what it
/// takes with a linear sampler.
fn added(sample: u32, word0: u32, word2: u32) -> usize {
    lowered(sample, word0, word2).shape.instructions - lowered(sample, CLAMP, LINEAR).shape.instructions
}

#[test]
fn a_rounding_point_sampler_moves_both_coordinates_up() {
    // Per axis an absolute value, a comparison with 1, a choice of the step, a
    // product and a sum. A layer's number is not a coordinate the size divides.
    assert_eq!(added(SAMPLE_LZ | FLAT, CLAMP, 0), 10);
    assert_eq!(added(SAMPLE_LZ | ARRAY, CLAMP, 0), 10);
}

#[test]
fn truncating_linear_and_cube_samples_keep_their_coordinates() {
    assert_eq!(added(SAMPLE_LZ | FLAT, CLAMP | TRUNC_COORD, 0), 0);
    assert_eq!(added(SAMPLE_LZ | FLAT, CLAMP, 1 << 20), 0);
    assert_eq!(added(SAMPLE_LZ | CUBE, CLAMP, 0), 0);
}

/// The same sample as a console compute program of its own, the `FSPX` form
/// ([`crate::native::fspx_program`]), for the product's translator: thread `i`
/// of all groups reads the coordinate at entry `i` of the buffer at table byte
/// 0x20, samples the texture at byte 0 there and stores the texel at entry `i`
/// of the buffer at byte 0x40.
fn console_container(word0: u32) -> Vec<u8> {
    let mut code = program(SAMPLE_LZ | FLAT, word0, 0);
    // The thread's place in all groups: v16 = s1 * 512 + v0 * 16.
    let at = code.iter().position(|&w| w == 0x3420_0084).expect("v_lshlrev_b32") + 1;
    code.splice(at..at, [
        0x8F02_8901, // s_lshl_b32 s2, s1, 9
        0x4A20_2002, // v_add_nc_u32 v16, s2, v16
    ]);
    let code: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let mut packet = vec![0; 0x1c];
    for (i, n) in [32u16, 1, 1].into_iter().enumerate() {
        packet[0x0c + 2 * i..][..2].copy_from_slice(&n.to_le_bytes());
    }
    packet[0x12] = 1 << 4; // wave32
    packet[0x14..0x18].copy_from_slice(&7u32.to_le_bytes()); // 64 VGPRs
    // One user SGPR; the group's x after it.
    packet[0x18..].copy_from_slice(&(1u32 << 1 | 1 << 7).to_le_bytes());
    let mut meta = Vec::new();
    for v in [0x403, 0, code.len() as u32 / 4, 0, 0, 0] {
        word(&mut meta, v);
    }
    // Type (0 SRV, 3 UAV), its byte in the table, its dwords.
    for (kind, offset, dwords) in [(0u8, 0u32, 8u8), (0, 8, 4), (3, 16, 4)] {
        let mut r = [0u8; 32];
        r[0] = 0x41;
        (r[4], r[5], r[20]) = (kind, 3, dwords); // root type 3: a table
        r[8..12].copy_from_slice(&offset.to_le_bytes());
        meta.extend(r);
    }
    let size = meta.len() as u32 - 0x14;
    meta[4..8].copy_from_slice(&size.to_le_bytes());
    let entries: [(u32, &[u8]); 3] = [(0, &packet), (6, &code), (7, &meta)];
    let mut part = b"FSPX".to_vec();
    let mut offset = 0x10 + 16 * entries.len() as u32;
    let total = offset + entries.iter().map(|(_, d)| d.len() as u32).sum::<u32>();
    for v in [1, entries.len() as u32, total] {
        word(&mut part, v);
    }
    for (kind, data) in entries {
        for v in [kind, offset, data.len() as u32, 0] {
            word(&mut part, v);
        }
        offset += data.len() as u32;
    }
    for (_, data) in entries {
        part.extend(data);
    }
    crate::dxbc::build(&[(crate::FourCC::ACCC, &part)])
}

/// For `tools/tests/point-sample.sh`: the console program through the
/// translator as the product runs it, with a sampler that rounds and with one
/// that truncates, whose coordinates stay as they are.
#[test]
#[ignore = "run by tools/tests/point-sample.sh"]
fn point_sample_dump_fixture() {
    let dir = std::path::PathBuf::from(std::env::var("HAYT_AIR_DUMP_DIR").expect("HAYT_AIR_DUMP_DIR unset"));
    for (name, word0) in [("round", CLAMP), ("trunc", CLAMP | TRUNC_COORD)] {
        let options = super::Options { air_direct: true, ..Default::default() };
        let host = super::translate_with(&console_container(word0), options).expect("translates");
        let hair = super::air::extract_hair_part(&host.dxil).expect("lowered to AIR");
        let at = hair.windows(4).position(|w| w == b"MTLB").expect("a metallib");
        std::fs::write(dir.join(format!("{name}.metallib")), &hair[at..]).unwrap();
        println!(
            "{name}: user data {:?}, samplers {:?}, root cbvs {:?} srvs {:?} uavs {:?}, memory {}",
            host.user_data, host.static_samplers, host.root_cbvs, host.root_srvs, host.root_uavs, host.memory
        );
    }
}
