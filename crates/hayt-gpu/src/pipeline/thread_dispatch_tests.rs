//! `DispatchX` counted in threads (`draw::State::dispatch_x`) with a BVH
//! builder pipeline under `HAYT_BVH_BUILDER=1` (`builder::forms`): a
//! title compute pipeline made from a console container whose bytes lie in
//! the builder's image, dispatched through a list's state, and what it
//! wrote read back. The container and the read-back are the test
//! `a_dispatch_counted_in_threads_runs_only_those_threads`'s,
//! here with the form whose lanes past the count start with EXEC off.

use super::{ ComputeHead, Bytecode, PIPELINE_IIDS, builder,  create_compute, make, pipeline};
use crate::object::{S_OK, This, guid, slot};
use hayt_shader::{FourCC, RootType, emit};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;
use windows::core::Interface;

/// A title object of ours, released as the title releases it.
struct Guest(This);

impl Drop for Guest {
    fn drop(&mut self) {
        slot::<extern "system" fn(This) -> u32>(self.0, 0x10)(self.0);
    }
}

/// RGBA32_FLOAT texels in the row written: two groups of 64 threads.
const TEXELS: usize = 128;
const TEXTURE_ALIGNMENT: usize = 64 << 10;
/// Room for a placed texture per dispatch below (placements stay live for
/// the process).
static BACKING: [u8; 6 * TEXTURE_ALIGNMENT] = [0; 6 * TEXTURE_ALIGNMENT];

/// A console container (an `ACCC` part) of a wave32 compute program of
/// groups of 64 whose thread `x` (along the dispatch) stores `[1, 0, 0, 0]`
/// at texel `x` of the 2D UAV at entry 0 of the table at user data 4 (root
/// parameter 0).
fn texel_per_thread_container() -> Vec<u8> {
    let words: [u32; 15] = [
        0xBE86_0304, // s_mov_b32 s6, s4: the table's address
        0xBE87_0380, // s_mov_b32 s7, 0
        0xF40C_0203,
        0xFA00_0000, // s_load_dwordx8 s[8:15], s[6:7], 0
        0x7E0E_0205, // v_mov_b32 v7, s5: the group id
        0x340E_0E86, // v_lshlrev_b32 v7, 6, v7
        0x4A0A_0107, // v_add_nc_u32 v5, v7, v0: the thread's x
        0x7E0C_0280, // v_mov_b32 v6, 0
        0x7E02_02F2, // v_mov_b32 v1, 1.0
        0x7E04_0280,
        0x7E06_0280,
        0x7E08_0280, // v_mov_b32 v[2:4], 0
        0xF020_1F08,
        0x0002_0105, // image_store v[1:4], v[5:6], s[8:15], dim:2D, dmask:0xf
        0xBF81_0000, // s_endpgm
    ];
    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let text: Vec<String> = hayt_shader::gfx10::decode(&code)
        .unwrap()
        .iter()
        .map(|i| i.text(true))
        .collect();
    for want in [
        "s_load_dwordx8 s[8:15], s[6:7]",
        "v_mov_b32 v7, s5",
        "v_lshlrev_b32 v7, 6, v7",
        "v_add_nc_u32 v5, v7, v0",
        "image_store v[1:4], v[5:6], s[8:15]",
    ] {
        assert!(text.iter().any(|t| t.contains(want)), "{want:?} not in {text:?}");
    }
    let le = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    // Wave32, 64 x 1 x 1 threads, 16 VGPRs; five user SGPRs, then the group
    // id in x (RSRC2 bit 7).
    let packet = le(&[0, 0, 0, 64 | 1 << 16, 1 | (1 << 4) << 16, 1, 5 << 1 | 1 << 7]);
    // The UAV: a table entry of 8 dwords, 2D, user data 4, root slot 0.
    let mut uav = [0u8; 32];
    uav[0] = 0x41;
    uav[4..6].copy_from_slice(&[3, 3]);
    uav[16] = 4;
    uav[20..23].copy_from_slice(&[8, 4, 0]);
    uav[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
    let mut hash = [0u8; 32];
    hash[0] = 0x43;
    let mut meta = le(&[0x403, 0, words.len() as u32, 0, 0]);
    meta.extend_from_slice(&[0x40, 4, 1, 0]);
    meta.extend_from_slice(&uav);
    meta.extend_from_slice(&hash);
    let len = meta.len() as u32 - 0x14;
    meta[4..8].copy_from_slice(&len.to_le_bytes());
    let blobs: [(u32, &[u8]); 4] = [(0, &packet), (1, &[0; 0x14]), (6, &code), (7, &meta)];
    let mut part = vec![0u8; 0x10 + 16 * blobs.len()];
    for (i, (kind, blob)) in blobs.iter().enumerate() {
        let at = part.len().next_multiple_of(16);
        part.resize(at, 0);
        let entry = le(&[*kind, at as u32, blob.len() as u32, 0]);
        part[0x10 + 16 * i..][..16].copy_from_slice(&entry);
        part.extend_from_slice(blob);
    }
    let header = le(&[u32::from_le_bytes(*b"FSPX"), 1, 4, part.len() as u32]);
    part[..16].copy_from_slice(&header);
    // A DXBC container of that one part: header, its offset, the part.
    let total = 0x20 + 4 + 8 + part.len();
    let mut out = b"DXBC".to_vec();
    out.extend([0; 16]);
    out.extend(le(&[1, total as u32, 1, 0x24]));
    out.extend(FourCC::ACCC.0);
    out.extend((part.len() as u32).to_le_bytes());
    out.extend(part);
    out
}

