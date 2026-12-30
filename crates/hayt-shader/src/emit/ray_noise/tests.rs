use super::*;
use crate::native::{ComputeIo, HwStage, RootParam, StageIo};
use crate::{gfx10, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// Every place lies in its program, on whole words, and none over another.
#[test]
fn the_places_are_apart_and_in_their_programs() {
    for p in &PROGRAMS {
        assert_eq!(p.hash.len(), 16);
        assert!(ray_noise_for(p.hash));
        let mut spans: Vec<_> = (p.places)().iter().map(|p| (p.from, p.to)).collect();
        spans.sort_unstable();
        assert!(spans.iter().all(|&(from, to)| from % 4 == 0 && to % 4 == 0 && from < to && to < p.len), "{}", p.hash);
        assert!(spans.windows(2).all(|w| w[0].1 <= w[1].0), "{}", p.hash);
    }
    assert!(!ray_noise_for("") && !ray_noise_for("34fb51b8a0312e83"));
}

#[test]
fn only_with_the_setting_and_for_known_code() {
    let code = vec![0u8; PROGRAMS[0].len];
    let mut native = program(&[], false);
    native.code = code.clone();
    with_ray_noise(true, || apply(&mut native));
    assert_eq!(native.code, code, "another program of the same length");
    assert!(!ON.get());
}

#[test]
fn long_words_go_behind_the_code_and_come_back() {
    let mut code: Vec<u8> = [1u32, 2, 3, S_ENDPGM].iter().flat_map(|w| w.to_le_bytes()).collect();
    put(&mut code, &place(4, 8, &[7, 8]));
    put(&mut code, &place(8, 12, &[9]));
    let words: Vec<u32> = code.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    // Word 1 goes to word 4 (two on from the next); word 6 goes back to word 2.
    assert_eq!(words, [1, 0xBF82_0002, 9, S_ENDPGM, 7, 8, 0xBF82_FFFB]);
}

#[test]
fn the_added_views_are_said_once() {
    for p in &PROGRAMS {
        let more = ray_noise_reads(p.hash, &[]);
        assert_eq!(more.len(), p.reads.len());
        assert!(more.iter().all(|u| u.kind == ResourceType::Srv && u.slot == 0 && u.dwords == 8));
        assert!(ray_noise_reads(p.hash, &more).is_empty(), "the program's own already");
    }
    assert!(ray_noise_reads("0000000000000000", &[]).is_empty());
}

fn program(words: &[u32], wave64: bool) -> NativeProgram {
    let table = |slot: u8| RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data: slot,
        slot,
    };
    let range = |slot: u8, kind, table_offset_dwords, dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data: slot,
        slot,
    };
    let mut used = vec![range(0, ResourceType::Srv, 0x100 / 4, 8), range(0, ResourceType::Srv, 0x700 / 4, 8)];
    used.extend([0xC0u32, 0x100, 0x160, 0x180, 0x1A0, 0x1E0].map(|at| range(1, ResourceType::Srv, at / 4, 8)));
    used.push(range(1, ResourceType::Cbv, 0x400 / 4, 4));
    used.push(range(1, ResourceType::Uav, 0x440 / 4, 4));
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 128,
        layout: vec![table(0), table(1)],
        used,
        io: StageIo::Cs(ComputeIo { rsrc2: 2 << 1, threads: [8, 8, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The changed places of each program in a frame that gives them what they count on (the tables' addresses, constants,
/// numbers in the registers they read), as the program would have them: every added instruction is one the translator knows,
/// the branches lead where they should, the masks nest, and all views and constants are found.
#[test]
fn what_is_added_translates() {
    let mov = |to: u32, from: u32| 0xBE80_0300 | to << 16 | from;
    for (p, wave64) in PROGRAMS.iter().zip([false, true, true, false]) {
        let mut words = vec![mov(4, 0), mov(5, 128), mov(72, 1), mov(73, 128), mov(76, 1), mov(77, 128)];
        // s_load_dwordx4 of the constants' view from s[72:73] into s[56:59], s[60:63], s[64:67]; then the store's.
        for to in [56u32, 60, 64] {
            words.extend([0xF400_0000 | 2 << 18 | to << 6 | 72 >> 1, 0xFA00_0400]);
        }
        words.extend([0xF400_0000 | 2 << 18 | 108 << 6 | 72 >> 1, 0xFA00_0440]);
        // Other scalars the places read, and masks as they were.
        words.extend([12u32, 13, 16, 17, 52, 53, 74, 75].map(|s| mov(s, 242)));
        if p.hash == "4031c6c05fa7ec48" {
            words.push(0xBE80_047E | 16 << 16); // s_mov_b64 s[16:17], exec
        } else if wave64 {
            // The title's s[76:77] there are the exposure's curve, not a table.
            words.extend([mov(76, 242), 0xBE80_047E | 6 << 16]);
        }
        // v2 to v60 from the thread's place; v0 and v1 are it.
        words.extend((2..60).map(|v: u32| 0x7E00_0000 | v << 17 | 5 << 9 | 256 + v % 2)); // v_cvt_f32_i32
        for v in [2u32, 3, 6, 9, 19, 23, 31, 32] {
            words.push(0x7E00_0000 | v << 17 | 1 << 9 | 256 + v % 2); // v_mov_b32: whole numbers there
        }
        let (mut here, mut here_reads) = (Vec::new(), false);
        for place in (p.places)() {
            let from = 4 * words.len();
            words.extend(std::iter::repeat_n(S_NOP, (place.to - place.from) / 4));
            if place.words[0] == [0xF40C_0224, 0xF40C_0202][usize::from(p.hash == "4031c6c05fa7ec48")] {
                // The title's texture in s[8:15] is read (image_load v61, v[0:1]), and its scalars there come after it.
                here_reads = true;
            }
            here.push(Place { from, to: 4 * words.len(), words: place.words });
            if std::mem::take(&mut here_reads) {
                words.extend([0xF000_1108, 2 << 16 | 61 << 8]);
                words.extend((8u32..16).map(|s| mov(s, 242)));
            }
        }
        // What came of it: buffer_store_dword v<n>, v0, s[108:111] offen.
        for v in 6..36u32 {
            words.extend([0xE070_1000 | 4 * v, 0x801B_0000 | v << 8]);
        }
        words.push(S_ENDPGM);
        let mut native = program(&words, wave64);
        for place in &here {
            put(&mut native.code, place);
        }
        let more = added(p, &native.used, 0);
        native.used.extend(more);

        for inst in gfx10::decode(&native.code).expect(p.hash) {
            assert!(inst.name().is_some(), "{} at {:#x}", p.hash, inst.offset);
        }
        let ir = ir::build(&native.code, native.wave64, native.vgprs).expect(p.hash);
        let st = structure::structure(&ir).expect(p.hash);
        let res = resource::track(&ir, &native.layout, native.stage, Some(&st)).expect(p.hash);
        let io = io::raise(&ir, &native).expect(p.hash);
        let lowered = super::super::lower::lower(&super::super::lower::Parts {
            native: &native,
            p: &ir,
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
            host_wave32: wave64,
            narrow_waves: false,
            halves_local: Default::default(),
            mac: Default::default(),
            view_marks: false,
        });
        if let Err(why) = lowered {
            panic!("{}: {why:?}", p.hash);
        }
    }
}
