//! Made-up and damaged shader containers, native blobs, GFX10 code, cache
//! entries and translation traces: answered, never a crash or a huge
//! allocation.

#[path = "../../hayt-formats/tests/fuzz_common/mod.rs"]
mod common;

use common::{Capped, Rng, run};
use hayt_shader::emit::{HostShader, Reach, StaticSampler, UserData, cache, trace};
use hayt_shader::{Container, DxilProgram, HwStage, RootType, gfx10, native};

#[global_allocator]
static ALLOC: Capped = Capped;

fn words(out: &mut Vec<u8>, values: &[u32]) {
    values.iter().for_each(|v| out.extend(v.to_le_bytes()));
}
fn longs(out: &mut Vec<u8>, values: &[u64]) {
    values.iter().for_each(|v| out.extend(v.to_le_bytes()));
}
fn put(out: &mut [u8], at: usize, v: u32) {
    out[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// Stage slots of the record table, by offset in the payload.
const SLOTS: [usize; 8] = [8, 16, 24, 32, 40, 48, 56, 64];
const STAGE_DATA: usize = 0x14c + 8 * (4 + 10 * 10 * 4) + 0x100;

fn fssm(rng: &mut Rng) -> Vec<u8> {
    let mut payload = vec![];
    longs(&mut payload, &[6]);
    payload.resize(72, 0);
    for at in SLOTS {
        payload[at..at + 8].copy_from_slice(&0xDEAD_BEEF_DEAD_BEEFu64.to_le_bytes());
    }
    for &at in &SLOTS {
        if !rng.one_in(3) {
            continue;
        }
        let record = payload.len();
        payload[at..at + 8].copy_from_slice(&(record as u64).to_le_bytes());
        let mut data = vec![0u8; STAGE_DATA];
        for mrt in 0..8 {
            put(&mut data, 0x14c + mrt * 404, u32::MAX);
        }
        let code = 4 * rng.below(64);
        put(&mut data, 0x124, rng.below(5) as u32);
        put(&mut data, 0xc4, rng.below(5) as u32);
        put(&mut data, 0x188, rng.below(5) as u32);
        if code >= 40 {
            put(&mut data, 0x148, rng.below(11) as u32);
            put(&mut data, 0x14c, rng.below(code / 4) as u32);
        }
        let code_at = record + 0x54 + data.len();
        let tables = code_at + code;
        let mut head = vec![];
        longs(&mut head, &[code_at as u64, code as u64]);
        head.resize(0x54, 0);
        put(&mut head, 0x14, rng.next() as u32 & 32);
        head[0x28..0x30].copy_from_slice(&(tables as u64).to_le_bytes());
        head[0x30..0x38].copy_from_slice(&(tables as u64 + 40).to_le_bytes());
        put(&mut head, 0x38, 2);
        put(&mut head, 0x3c, 2);
        put(&mut head, 0x50, rng.below(257) as u32);
        payload.extend(head);
        payload.extend(data);
        payload.extend(rng.bytes(code));
        payload.extend(rng.bytes(80));
    }
    let mut out = b"FSSM".to_vec();
    words(&mut out, &[0x101]);
    longs(&mut out, &[payload.len() as u64]);
    out.extend(payload);
    out
}

/// A `DXIL` part with native blobs, damaged at one of its layers.
fn native_part(rng: &mut Rng) -> Vec<u8> {
    let layer = rng.below(4);
    let mut inner = fssm(rng);
    if layer == 0 {
        rng.mutate(&mut inner);
        if inner.len() >= 16 && !rng.one_in(8) {
            let n = (inner.len() - 16) as u64;
            inner[8..16].copy_from_slice(&n.to_le_bytes());
        }
    }
    let stream = miniz_oxide::deflate::compress_to_vec_zlib(&inner, 1);
    let mut blob = b"XBCH".to_vec();
    words(&mut blob, &[3]);
    longs(&mut blob, &[stream.len() as u64, inner.len() as u64]);
    blob.extend(stream);
    if layer == 1 {
        rng.mutate(&mut blob);
    }
    let count = 1 + rng.below(3);
    let mut part = vec![0u8; 0x18];
    part.extend(b"XDAT");
    words(&mut part, &[count as u32, 0x24]);
    let at = part.len() + 12 * count;
    for _ in 0..count {
        words(&mut part, &[0x0d, at as u32, blob.len() as u32]);
    }
    part.extend(blob);
    if layer == 2 {
        rng.mutate(&mut part);
    }
    part
}

fn fspx(rng: &mut Rng) -> Vec<u8> {
    let code = rng.blob(32, 4);
    let mut packet = rng.bytes(0x1c);
    packet[0x13] = 0;
    let mut meta = vec![];
    words(&mut meta, &[0x403, 0, code.len() as u32 / 4, 0, 0, 0]);
    for _ in 0..rng.below(5) {
        let mut record = vec![0u8; 32];
        record[0] = rng.pick(&[0x41, 0x41, 0x42, 0x43]);
        record[4] = rng.below(6) as u8;
        record[5] = rng.below(5) as u8;
        record[22] = rng.below(8) as u8;
        meta.extend(record);
    }
    let entries: [(u32, &[u8]); 3] = [(0, &packet), (6, &code), (7, &meta)];
    let mut part = b"FSPX".to_vec();
    words(&mut part, &[1, 3, 0]);
    let mut at = 16 + 16 * entries.len();
    for (kind, e) in entries {
        words(&mut part, &[kind, at as u32, e.len() as u32, 0]);
        at += e.len();
    }
    for (_, e) in entries {
        part.extend(e);
    }
    part
}

fn dxil_part(rng: &mut Rng) -> Vec<u8> {
    let mut bitcode = vec![0x42, 0x43, 0xc0, 0xde];
    bitcode.extend(rng.blob(16, 4));
    let mut part = vec![];
    let size = (24 + bitcode.len()) / 4;
    words(&mut part, &[0x50060, size as u32]);
    part.extend(b"DXIL");
    words(&mut part, &[0x106, 16, bitcode.len() as u32]);
    part.extend(bitcode);
    part
}

fn container(parts: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut out = b"DXBC".to_vec();
    out.resize(0x20 + 4 * parts.len(), 0);
    put(&mut out, 0x1c, parts.len() as u32);
    for (i, (name, data)) in parts.iter().enumerate() {
        let at = out.len() as u32;
        put(&mut out, 0x20 + 4 * i, at);
        out.extend(*name);
        words(&mut out, &[data.len() as u32]);
        out.extend(data);
    }
    let len = out.len() as u32;
    put(&mut out, 0x18, len);
    out
}

fn programs(part: &[u8]) {
    if let Ok(found) = native::native_programs(part) {
        for p in found {
            let code = p.patched_code();
            assert_eq!(code.len(), p.code.len());
            let _ = gfx10::decode(&p.code);
        }
    }
}

#[test]
fn damaged_containers_and_native_blobs_are_answered() {
    let mut reached = 0u64;
    run("containers", 20_000, |_, rng| {
        let part = match rng.below(4) {
            0 => fspx(rng),
            1 => dxil_part(rng),
            _ => native_part(rng),
        };
        reached += u64::from(native::native_programs(&part).is_ok_and(|p| !p.is_empty()));
        let mut part = part;
        if !rng.one_in(3) {
            rng.mutate(&mut part);
        }
        programs(&part);
        if let Ok(p) = DxilProgram::parse(&part) {
            p.xbox_extras();
        }
        let mut whole = container(&[(b"DXIL", part), (b"RTS0", rng.blob(40, 1))]);
        if rng.one_in(2) {
            rng.mutate(&mut whole);
        }
        if let Ok(c) = Container::parse(&whole) {
            for p in &c.parts {
                programs(p.data);
                let _ = DxilProgram::parse(p.data);
            }
        }
    });
    println!("containers with programs before the last damage: {reached}");
}

/// Words of every GFX10 encoding, with literals, branches and far jumps.
fn code(rng: &mut Rng) -> Vec<u8> {
    let mut out = vec![];
    for _ in 0..rng.below(80) {
        let r = rng.next() as u32;
        let w = match rng.below(9) {
            // SOPP: ends and branches near by.
            0 => {
                0xBF80_0000
                    | (rng.below(12) as u32) << 16
                    | (rng.below(40) as u16).wrapping_sub(20) as u32 & 0xFFFF
            }
            // s_getpc_b64, s_add_u32 with a literal, s_setpc_b64.
            1 => {
                let n = rng.below(4) as u32 * 2;
                words(&mut out, &[0xBE80_1F00 | n << 16]);
                words(
                    &mut out,
                    &[
                        0x8000_FF00 | n << 16 | n,
                        (rng.below(200) as i32 - 100) as u32 & !3,
                    ],
                );
                0xBE80_2000 | n
            }
            2 => r >> 1,
            3 => 0x8000_0000 | r & 0x3FFF_FFFF,
            4 => 0xC000_0000 | r & 0x3FFF_FFFF,
            5 => 0xD400_0000 | r & 0x03FF_FFFF,
            6 => r | 0xFF,
            _ => r,
        };
        words(&mut out, &[w]);
    }
    if rng.one_in(8) {
        out.truncate(out.len().saturating_sub(rng.below(6)));
    }
    out
}

#[test]
fn any_code_decodes_in_order_or_is_refused() {
    let mut whole = 0u64;
    run("gfx10 decode", 100_000, |seed, rng| {
        let code = code(rng);
        let Ok(list) = gfx10::decode(&code) else {
            return;
        };
        whole += 1;
        let mut end = 0;
        for i in list {
            assert!(i.offset >= end && i.offset % 4 == 0, "seed {seed}");
            end = i.offset + 4 * i.words.len();
            assert!(end <= code.len(), "seed {seed}");
            for (n, w) in i.words.iter().enumerate() {
                assert_eq!(
                    code[i.offset + 4 * n..][..4],
                    w.to_le_bytes(),
                    "seed {seed}"
                );
            }
            let _ = i.name();
        }
    });
    println!("programs decoded whole: {whole}");
}

fn host_shader(rng: &mut Rng) -> HostShader {
    let root = |rng: &mut Rng| {
        rng.pick(&[
            RootType::Constants,
            RootType::Descriptor,
            RootType::Table,
            RootType::ImmediateSampler,
            RootType::ResourceHeap,
            RootType::SamplerHeap,
            RootType::Other(77),
        ])
    };
    let list = |rng: &mut Rng| rng.blob(6, 1);
    let w = |rng: &mut Rng| rng.next() as u32;
    HostShader {
        stage: rng.pick(&[
            HwStage::Ls,
            HwStage::Hs,
            HwStage::Es,
            HwStage::Gs,
            HwStage::Vs,
            HwStage::Ps,
            HwStage::Ms,
            HwStage::Cs,
        ]),
        dxil: rng.blob(200, 1),
        user_data: (0..rng.below(4))
            .map(|_| UserData {
                index: w(rng),
                slot: w(rng) as u8,
                root: root(rng),
                dword: w(rng),
            })
            .collect(),
        samplers: (0..rng.below(3))
            .map(|_| [w(rng), w(rng), w(rng), w(rng)])
            .collect(),
        static_samplers: (0..rng.below(3))
            .map(|_| StaticSampler {
                filter: w(rng),
                address: [w(rng), w(rng), w(rng)],
                mip_lod_bias: rng.below(100) as f32,
                max_anisotropy: w(rng),
                comparison: w(rng),
                border: w(rng),
                min_lod: rng.below(100) as f32,
                max_lod: rng.below(100) as f32,
            })
            .collect(),
        root_cbvs: list(rng),
        root_srvs: list(rng),
        root_uavs: list(rng),
        root_srv_bytes: (0..rng.below(3)).map(|_| (w(rng) as u8, w(rng))).collect(),
        memory: rng.one_in(2),
        memory_writes: rng.one_in(2),
        view_addresses: rng.one_in(2),
        heap: rng.one_in(2),
        heap_writes: rng.one_in(2),
        reach: Reach { stores: rng.one_in(2), textures: rng.one_in(2) },
        view_marks: rng.one_in(2),
        host_reads: std::sync::Arc::new(
            (0..rng.below(3))
                .map(|_| (0..rng.below(5)).map(|_| w(rng)).collect())
                .collect(),
        ),
    }
}

#[test]
fn cache_entries_round_trip_and_cut_ones_are_refused() {
    run("shader cache", 3_000, |seed, rng| {
        let ms = host_shader(rng);
        let ps = rng.one_in(2).then(|| host_shader(rng));
        let one = Ok(ms.clone());
        let two = Ok((ms, ps));
        let (a, b) = (cache::encode(&one), cache::encode_linked(&two));
        assert_eq!(cache::decode(&a), Some(one), "seed {seed}");
        assert_eq!(cache::decode_linked(&b), Some(two), "seed {seed}");
        for n in 0..a.len() {
            assert!(
                cache::decode(&a[..n]).is_none(),
                "seed {seed}: cut at {n} believed"
            );
        }
        for n in 0..b.len() {
            assert!(
                cache::decode_linked(&b[..n]).is_none(),
                "seed {seed}: cut at {n} believed"
            );
        }
        for _ in 0..200 {
            let mut d = if rng.one_in(2) { a.clone() } else { b.clone() };
            rng.mutate(&mut d);
            let _ = cache::decode(&d);
            let _ = cache::decode_linked(&d);
        }
    });
}

#[test]
fn damaged_traces_are_answered() {
    run("trace", 20_000, |_, rng| {
        let mut data = trace::HEADER.to_vec();
        longs(&mut data, &[trace::VERSION]);
        for n in 0..rng.below(3) {
            longs(&mut data, &[n as u64, 1, 2, 3]);
            data.push(1);
            data.extend([7; 32]);
            for _ in 0..3 {
                let len = rng.below(40);
                longs(&mut data, &[len as u64]);
                data.extend(rng.bytes(len));
            }
        }
        rng.mutate(&mut data);
        let _ = trace::parse(&data);
    });
}
