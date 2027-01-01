//! Tests for per-lane ray-query candidate, hit, and root-pointer lowering.

use super::*;
use crate::dxbc::Container;
use crate::native::{ComputeIo, NativeProgram, RootParam, StageIo};
use crate::{emit, ir};

const RULED: &[u32] = &[
    // Entry setup: thread/lane mask and ray parameters.
    0xBE81_0380,
    0xF408_0600, 0xFA00_0020,
    0x8719_FF19, 0x0000_FFFF,
    0x9088_8818,
    0x8809_FF09, 0x8000_0000,
    0xBE8A_03C1,
    0xBE8B_03FF, 0x8900_03FF,
    0x3438_0083,
    0x7E02_02FF, 0x7149_F2CA,
    // Populate ray origin, direction, and distance registers.
    0x7E04_0D00,
    0x7E06_0280,
    0x7E08_0280,
    0x7E0A_0280,
    0x7E0C_0280,
    0x7E0E_02F2,
    0x7E10_5505,
    0x7E12_5506,
    0x7E14_5507,
    0x7E16_0285,
    0x7E28_0280,
    0x7E3A_0280,
    // Guard active lanes and load BVH root descriptor.
    0xBE93_037E,
    0xBE92_037E,
    0xBF82_0001,
    0xBEFE_0312,
    0xBE8E_037E,
    0xF198_9F07, 0x0002_100B, 0x0403_0201, 0x0807_0605, 0x0000_0A09,
    0xDC38_8000, 0x1804_001C,
    0xDC38_8030, 0x1E04_001C,
    0xBF8C_3F70,
    // Traversal preparation and ray-box/triangle test loop header.
    0x361A_1687,
    0x2C30_3098,
    0x7D8A_3080,
    0x021C_20C1,
    0x7D82_1A83,
    0x0244_1CC1,
    0xBE8F_037E,
    0x7DA8_1A84,
    0xBF88_0019,
    0x7E2A_5511,
    0x102C_2B10,
    0x7C02_2C80,
    // BVH intersect step and candidate branch handling.
    0xD404_0011, 0x0002_2D01,
    0x876A_116A,
    0xD401_0011, 0x0002_2280,
    0x7E46_02FF, 0x0000_00FF,
    0xD501_0017, 0x0045_FF23, 0x0000_00FE,
    0xD4C2_0011, 0x0002_2EFF, 0x0000_00FE,
    0x3648_3C81,
    0xD4C2_0014, 0x0002_4881,
    0x8811_1411,
    0x876A_116A,
    0x877E_6A7E,
    // Hit state update, loop latch, and store result.
    0x7E02_0316,
    0x7E28_030B,
    0x7E3A_0317,
    0xBEFE_030F,
    0x7E16_0322,
    0x7D8A_44C1,
    0xD501_0025, 0x01A9_0280,
    0xBF88_0000,
    0xBEFE_030E,
    0x7DAA_4A81,
    0x8A12_7E12,
    0xBF85_FFC8,
    0xBEFE_0313,
    0x7D8A_2880,
    0x0204_3A80,
    0xDC74_8000, 0x0002_011C,
    0xBF81_0000,
];

fn first_lanes() -> Vec<u32> {
    const RULE: [u32; 11] = [
        0x7E2A_051E,
        0x8F15_8515,
        0xF40C_0A00, 0x2A00_0000,
        0xBF8C_C07F,
        0xF000_1108, 0x000A_241E,
        0xBF8C_3F70,
        0xD4C2_0014, 0x0002_3D24,
        0x8711_1411,
    ];
    let mut words = RULED.to_vec();
    *words.iter_mut().find(|w| **w == 0xBF88_0019).unwrap() += RULE.len() as u32;
    *words.iter_mut().find(|w| **w == 0xBF85_FFC8).unwrap() -= RULE.len() as u32;
    let after = words.iter().position(|&w| w == 0x8811_1411).unwrap() + 1;
    words.splice(after..after, RULE);
    words
}

fn native(words: &[u32]) -> NativeProgram {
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
        wave64: false,
        vgprs: 40,
        layout: vec![param(RootType::Table, 1, 0, 1), param(RootType::Constants, 4, 2, 0)],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1, threads: [32, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn translated(words: &[u32], options: Options) -> HostShader {
    let native = native(words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let mut empty = b"DXBC".to_vec();
    empty.extend([0; 16]);
    empty.extend([1, 0, 0, 0, 32, 0, 0, 0, 0, 0, 0, 0]);
    let c = Container::parse(&empty).unwrap();
    emit::emit_with(&c, &native, &p, &st, &io, &res, options).unwrap()
}

fn across(s: &HostShader) -> bool {
    const WAVE_OPS: u8 = 0x40;
    Container::parse(&s.dxil).unwrap().part(crate::FourCC::SFI0).unwrap().data[1] & WAVE_OPS != 0
}

fn traced(words: &[u32], ray_own_lanes: bool) -> HostShader {
    let made = translated(words, Options { ray_queries: true, ray_own_lanes, ..Options::default() });
    assert!(last_taken(), "{:?}", last_why());
    made
}

const WALK: &[u32] = &[
    // Entry setup and lane mask initialization.
    0xBE81_0380,
    0xF408_0500, 0xFA00_0020,
    0x8715_FF15, 0x0000_FFFF,
    0x9088_8814,
    0x8809_FF09, 0x8000_0000,
    0xBE8A_03C1,
    0xBE8B_03FF, 0x8900_03FF,
    0x3438_0083,
    0x7E02_02FF, 0x7149_F2CA,
    // Populate ray inputs and traversal registers.
    0x7E04_0D00,
    0x7E06_0280,
    0x7E08_0280,
    0x7E0A_0280,
    0x7E0C_0280,
    0x7E0E_02F2,
    0x7E10_5505,
    0x7E12_5506,
    0x7E14_5507,
    0x7E16_0285,
    0x7E28_0280,
    // Load root descriptor and step BVH loop.
    0xBE8E_037E,
    0xF198_9F07, 0x0002_100B, 0x0403_0201, 0x0807_0605, 0x0000_0A09,
    0xDC38_8000, 0x1804_001C,
    0xBF8C_3F70,
    0x361A_1684,
    0xBE8F_037E,
    0x7D84_1A80,
    0xBE90_3C6A,
    0x7E2A_5511,
    0x102C_2B10,
    0x7C02_2C80,
    0xD404_0011, 0x0002_2D01,
    0x876A_116A,
    0x877E_6A7E,
    // Record hit fields, loop back, and write output.
    0x7E02_0316,
    0x7E28_030B,
    0xBEFE_030F,
    0x2C30_3098,
    0x7D8A_3080,
    0x021C_20C1,
    0x7D8A_1A80,
    0x0216_1CC1,
    0x7D8A_16C1,
    0x877E_6A7E,
    0xBF89_FFE2,
    0xBEFE_030E,
    0x7D8A_2880,
    0xD501_0002, 0x01A9_0280,
    0xDC74_8000, 0x0002_011C,
    0xBF81_0000,
];

const MISSED: &[u32] = &[
    0x2C2C_2883,
    0x7E2E_0280,
    0xD6FF_0016, 0x0002_2C86,
    0xBE8F_037E,
    0x7DA4_2880,
    0x7E2C_02C1,
    0x7E2E_0280,
    0x8A7E_7E0F,
    0x382C_2CB0,
    0xDC30_8000, 0x027D_0016,
    0xBF8C_3F70,
    0xBEFE_030E,
    0xDC74_8000, 0x0002_011C,
    0xBF81_0000,
];

fn ending(end: &[u32]) -> Vec<u32> {
    let mut words = WALK[..WALK.len() - 6].to_vec();
    let keep = words.iter().position(|&w| w == 0x7E28_030B).unwrap();
    words.splice(keep..=keep, [0x363C_1687, 0x7D84_3C86, 0x0228_290B]);
    *words.iter_mut().find(|w| **w == 0xBF89_FFE2).unwrap() -= 2;
    words.extend(end);
    words
}

#[test]
fn candidate_code_reads_per_lane_descriptor() {
    let native = native(&first_lanes());
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let (p, queries) = take_all(&p).unwrap();
    let st = structure::structure(&p).unwrap();
    let mut res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    assert_eq!(res.waterfall, resource::Waterfall::default());
    own_lanes::candidates(&p, &queries, &mut res);
    assert_eq!((res.waterfall.reads.len(), res.waterfall.loads.len()), (1, 1));

    assert_eq!([false, true].map(|own| across(&traced(&first_lanes(), own))), [true, false]);
    for words in [RULED, WALK] {
        assert_eq!(traced(words, false).dxil, traced(words, true).dxil);
    }
}

#[test]
fn field_found_behind_opposing_lane_write() {
    let native = native(&ending(MISSED));
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let (_, mut queries) = take_all(&p).unwrap();
    assert!(queries[0].fields.is_empty(), "{:?}", queries[0].fields);
    own_lanes::fields(&mut queries);
    use crate::ir::sites::Field;
    assert!(matches!(queries[0].fields[..], [(_, Field::TriangleGeometry)]), "{:?}", queries[0].fields);

    let [off, on] = [false, true].map(|own| traced(&ending(MISSED), own));
    assert_ne!(off.dxil, on.dxil);
    assert!(on.dxil.len() < off.dxil.len(), "{} {}", on.dxil.len(), off.dxil.len());
}

#[test]
fn per_lane_root_pointer_load_returns_one() {
    let walk = |header: u32, load: [u32; 2], own: bool| {
        let mut words = WALK[..WALK.len() - 3].to_vec();
        words.extend([
            0x8716_FF14, 0xFFFF_FF00,
            header,
            0x7E3C_0216,
            0x7E3E_0215,
        ]);
        words.extend(load);
        words.push(0xBF8C_3F70);
        words.extend(&WALK[WALK.len() - 3..]);
        traced(&words, own).dxil
    };
    const LOAD: [u32; 2] = [0xDC30_8000, 0x027D_001E];
    const ONE: [u32; 2] = [0x7E04_0281, 0xBF80_0000];
    assert_ne!(walk(0x8816_B016, LOAD, false), walk(0x8816_B016, ONE, false));
    assert_eq!(walk(0x8816_B016, LOAD, true), walk(0x8816_B016, ONE, true));
    assert_ne!(walk(0x8816_B416, LOAD, true), walk(0x8816_B416, ONE, true));
    assert_eq!(walk(0x8816_B416, LOAD, true), walk(0x8816_B416, LOAD, false));
}

#[test]
fn direct_air_lowers_all_three_own_lane_walk_shaders() {
    let cases = [
        ("ruled", RULED.to_vec()),
        ("walk", WALK.to_vec()),
        ("missed", ending(MISSED)),
    ];
    for (name, words) in cases {
        let sh = translated(&words, Options { ray_queries: true, ray_own_lanes: true, air_direct: true, ..Options::default() });
        assert!(last_taken(), "{name}: {:?}", last_why());
        assert!(
            emit::air::extract_hair_part(&sh.dxil).is_some(),
            "{name}: expected direct AIR HAIR part"
        );
    }
}

/// A walk taken whole is one `air.intersect` in direct AIR; one whose own
/// code of a candidate stays is still a stepped query.
#[test]
fn whole_walks_take_the_intersector() {
    for (words, whole) in [(RULED.to_vec(), false), (WALK.to_vec(), true), (ending(MISSED), true), (first_lanes(), false)] {
        let sh = translated(&words, Options { ray_queries: true, ray_own_lanes: true, air_direct: true, ..Options::default() });
        let air = emit::air::extract_hair_part(&sh.dxil).unwrap();
        let has = |s: &[u8]| air.windows(s.len()).any(|w| w == s);
        assert_eq!((has(b"air.intersect."), has(b"intersection_query")), (whole, !whole));
    }
}

/// [`WALK`] with the opacity test of the console's walk: a node's bit and the
/// instance's made one number and compared with 1, so a non-opaque triangle is
/// passed over.
fn opaque_only() -> Vec<u32> {
    let mut words = WALK.to_vec();
    let at = words.iter().position(|&w| w == 0x7D84_1A80).unwrap();
    // v_and_or_b32 v39, v11, 1, 0; v_cmp_eq_u32 vcc, 1, v39
    words.splice(at..at, [0xD771_0027, 0x0201_030B, 0x7D84_4E81]);
    *words.iter_mut().find(|w| **w == 0xBF89_FFE2).unwrap() -= 3;
    words
}

/// Metal's intersector passes no non-opaque triangle over: without an
/// intersection function table `opacity_cull_mode::non_opaque` takes them as
/// hits (measured on Apple family 10; `air_direct_dump_fixture` and
/// `tools/tests/air-direct.sh`). A walk that leaves them out stays a query.
#[test]
fn a_walk_that_leaves_out_non_opaque_triangles_stays_a_query() {
    let native = native(&opaque_only());
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let (_, queries) = take_all(&p).unwrap();
    assert!(matches!(queries[..], [ref q] if q.opaque == crate::ir::sites::Opaque::Only), "not the walk meant");
    let sh = translated(&opaque_only(), Options { ray_queries: true, ray_own_lanes: true, air_direct: true, ..Options::default() });
    let air = emit::air::extract_hair_part(&sh.dxil).unwrap();
    let has = |s: &[u8]| air.windows(s.len()).any(|w| w == s);
    assert_eq!((has(b"air.intersect."), has(b"intersection_query")), (false, true));
}
