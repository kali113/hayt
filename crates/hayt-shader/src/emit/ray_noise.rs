//! Less noise in ray-traced light and reflections ([`with_ray_noise`]; on with ray tracing, every Apple GPU family).
//!
//! Four of the title's programs, changed in their console code before anything reads it:
//!
//! - The temporal resolve of the global illumination's screen probes trusts its history less where the history's openness
//!   (how much of the sky and the room a point sees, kept in two bits) is not the frame's. In a corner the frame's own is
//!   noise: the history stayed at 4 to 7 frames there and the probes' noise came through whole. That factor is left out;
//!   depth, normal and the openness itself still count.
//! - The temporal resolve of the opaque reflections keeps a pixel's history as far as it is within the spread of the frame's
//!   own rays in the 3x3 pixels around it. Where one ray alone is there the spread is 0, and three quarters of the pixel
//!   became that one ray. What a mean of few rays does not know is added to the spread.
//! - These two and the reflections' resolve at one ray a pixel take the neighbours' light where the history is short
//!   ([`young`]).
//! - The irradiance cache's own rays mark the cells they end in for 64 frames, but come back only every 150 or so, so such
//!   cells were given up and taken back in turns, and went dark meanwhile. They are marked for 255.
//!
//! A program is known by the length and the FNV-1a of its code as stored; any other stays whole as it is. So does the
//! opaque reflections' resolve once [`super::full_reflections`] has changed it.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE). Its authors looked at it on other GPUs; not measured or seen
//! on any Apple GPU family.

mod young;

use std::cell::Cell;

use crate::NativeProgram;
use crate::native::{ResourceType, RootType, UsedResource};
use young::Place;

const S_NOP: u32 = 0xBF80_0000;

struct Program {
    /// The first 16 hex digits of the container's BLAKE3, as the shader cache names it.
    hash: &'static str,
    len: usize,
    fnv: u64,
    places: fn() -> Vec<Place>,
    /// Textures of the title's first table, by dword, that only the added code reads.
    reads: &'static [u32],
}

fn place(from: usize, to: usize, words: &[u32]) -> Place {
    Place { from, to, words: words.to_vec() }
}

const PROGRAMS: [Program; 4] = [
    // CS_ScreenProbes_TemporalResolve_ReflectiveCaustics.
    Program {
        hash: "34fb51b8a0312e82",
        len: 7808,
        fnv: 0xe36f_ad00_adf6_e332,
        places: || {
            let mut all = vec![place(0x1094, 0x1098, &[
                0x0E30_30F2, // v_mul_legacy_f32 v24, 1.0, v24 (was by v25, the change of openness)
            ])];
            all.extend(young::probes());
            all
        },
        reads: &[0xAC0 / 4],
    },
    // CS_TemporalResolve2_Opaque_FrameStatistics.
    Program {
        hash: "71883e40620a567a",
        len: 8512,
        fnv: 0x425f_4f8e_ab8c_7578,
        places: || {
            let mut all = vec![place(0x0CD4, 0x0CDC, &[
                0x5644_4927, // v_fmac_f32 v34, v39, v36 (added: v39 is 1 over the weights' sum, v36 the mean squared)
                0x7E22_6722, // v_sqrt_f32 v17, v34 (was of abs(v34))
            ])];
            all.extend(young::reflections());
            all
        },
        reads: &[0xBC0 / 4],
    },
    // The same at one ray a pixel.
    Program { hash: "4031c6c05fa7ec48", len: 8768, fnv: 0xe827_beb1_db4e_c962, places: young::full_reflections, reads: &[0xBC0 / 4] },
    // CS_IrradianceCache_GatherVBuffer_WithFar: the mark of a ray that ends on water, and of one that hits geometry.
    Program {
        hash: "b58eb3ca6ee46427",
        len: 37_440,
        fnv: 0xf3eb_404a_ec06_02bc,
        places: || {
            vec![
                place(0x633C, 0x6340, &[0x7E42_02C1]), // v_mov_b32 v33, -1 (was 64)
                place(0x819C, 0x81A0, &[0x7E22_02C1]), // v_mov_b32 v17, -1 (was 64)
            ]
        },
        reads: &[],
    },
];

thread_local! {
    /// Whether this thread's translations take it.
    static ON: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` with the four programs changed (`on`) or left as they are; the setting before is put back when `f` returns or
/// unwinds.
pub fn with_ray_noise<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            ON.set(self.0);
        }
    }
    let _restore = Restore(ON.replace(on));
    f()
}

/// Whether the program whose container has the BLAKE3 `hash` (its first 16 hex digits) is one of the four: the shader cache
/// keys its translation apart.
pub fn ray_noise_for(hash: &str) -> bool {
    PROGRAMS.iter().any(|p| p.hash == hash)
}

/// The views the program `hash` reads beside its own (`used`) once it is changed: the host has them ready for a dispatch as
/// it has the program's own.
pub fn ray_noise_reads(hash: &str, used: &[UsedResource]) -> Vec<UsedResource> {
    PROGRAMS.iter().find(|p| p.hash == hash).map_or_else(Vec::new, |p| added(p, used, 0))
}

fn added(p: &Program, used: &[UsedResource], user_data: u8) -> Vec<UsedResource> {
    let known = |dword: u32| {
        used.iter().any(|u| u.root == RootType::Table && u.slot == 0 && u.table_offset_dwords == dword)
    };
    let of = |&dword: &u32| UsedResource {
        kind: ResourceType::Srv,
        root: RootType::Table,
        table_offset_dwords: dword,
        lower_bound: 0,
        stride: 0,
        dwords: 8,
        // As the table's other views have it.
        user_data: used.iter().find(|u| u.root == RootType::Table && u.slot == 0).map_or(user_data, |u| u.user_data),
        slot: 0,
    };
    p.reads.iter().filter(|&&dword| !known(dword)).map(of).collect()
}

/// Changes `native`, in its console code before anything reads it, if it is one of the four and [`with_ray_noise`] asks.
/// After [`super::full_reflections`], whose version of a program is another.
pub(super) fn apply(native: &mut NativeProgram) {
    if !ON.get() || !PROGRAMS.iter().any(|p| p.len == native.code.len()) {
        return;
    }
    let fnv = super::water::code_key(&native.code);
    if let Some(p) = PROGRAMS.iter().find(|p| (p.len, p.fnv) == (native.code.len(), fnv)) {
        change(p, native);
    }
}

fn change(p: &Program, native: &mut NativeProgram) {
    for place in (p.places)() {
        put(&mut native.code, &place);
    }
    let first = native.layout.iter().find(|r| r.root == RootType::Table && r.slot == 0).map_or(0, |r| r.user_data);
    let more = added(p, &native.used, first);
    native.used.extend(more);
}

/// Puts the place's words in it, and `s_nop` where they are fewer. More of them go behind the code, with a branch there and
/// one back.
fn put(code: &mut Vec<u8>, place: &Place) {
    let &Place { from, to, ref words } = place;
    let fits = 4 * words.len() <= to - from;
    let aside = [branch(from, code.len())];
    let here = if fits { words } else { &aside[..] };
    for (at, word) in (from..to).step_by(4).zip(here.iter().copied().chain(std::iter::repeat(S_NOP))) {
        code[at..at + 4].copy_from_slice(&word.to_le_bytes());
    }
    if !fits {
        code.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        code.extend(branch(code.len(), to).to_le_bytes());
    }
}

/// `s_branch` at byte `at` of the code to byte `to`, both whole words.
fn branch(at: usize, to: usize) -> u32 {
    let words = (to as isize - at as isize) / 4 - 1;
    0xBF82_0000 | u32::from(i16::try_from(words).expect("within a branch's reach") as u16)
}

#[cfg(test)]
#[path = "ray_noise/tests.rs"]
mod tests;
