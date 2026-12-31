//! Specks of shadow in ray-traced reflections: what a ray hits no longer shades itself from the sun (always on in this
//! A/B branch, no switch).
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//!
//! The compute programs that light what a reflection's ray hit look the point up in the sun's shadow map three times.
//! Before each they move the point's depth towards the sun by the surface's slope, limited, times 0.25. That is too
//! little on slanted surfaces: some points lie behind their own surface and turn dark. Here the factor is 1.25.
//!
//! No program is named by a hash and none of its code is here. A program must carry the name of its family and hold
//! exactly three such places; otherwise it stays as it is. A place is a lookup with a comparison
//! (`image_sample_c_lz`) whose depth was last moved, shortly before, by `v_fmac_f32` with a `v_min_f32` result and
//! the factor, either as the instruction's own number or from a register loaded beside the `v_min_f32`.

use std::cell::Cell;

use crate::gfx10::{Fields, Instruction, Operand, Valu, decode};
use crate::{HwStage, NativeProgram};

const FAMILY: &[u8] = b"CS_RaytracingResolve";
const PLACES: usize = 3;
/// How far before the lookup the depth may be moved, in bytes.
const NEAR: usize = 0x140;
const FACTOR: f32 = 0.25;
const RAISED: f32 = 1.25;

fn valu(i: &Instruction, name: &str, wave64: bool) -> Option<Valu> {
    match i.name() {
        Some(own) if own == name => match i.fields(wave64) {
            Fields::Valu(v) => Some(v),
            _ => None,
        },
        _ => None,
    }
}

fn writes(v: &Valu, reg: u8) -> bool {
    v.dst == Some(Operand::Vector { reg, dwords: 1 })
}

/// Whether one of `code` puts a `v_min_f32` into `reg`.
fn limited(code: &[Instruction], reg: u8, wave64: bool) -> bool {
    code.iter().any(|i| valu(i, "v_min_f32", wave64).is_some_and(|v| writes(&v, reg)))
}

/// The number that `code[at]`, a `v_fmac_f32` into the depth, takes a limited slope times: its offset and its value.
fn factor(code: &[Instruction], at: usize, v: &Valu, wave64: bool) -> Option<(usize, f32)> {
    match *v.src.as_slice() {
        [Operand::Literal(bits), Operand::Vector { reg: slope, .. }] => {
            let own = bits == (-FACTOR).to_bits() && code[at].words.len() == 2;
            (own && limited(&code[at.saturating_sub(12)..at], slope, wave64)).then(|| (code[at].offset + 4, -FACTOR))
        }
        [Operand::Vector { reg: a, .. }, Operand::Vector { reg: b, .. }] if v.neg != 0 => {
            [(a, b), (b, a)].into_iter().find_map(|(slope, loaded)| {
                (at.saturating_sub(32)..at).rev().find_map(|k| {
                    let load = valu(&code[k], "v_mov_b32", wave64)?;
                    let ours = writes(&load, loaded)
                        && load.src == [Operand::Literal(FACTOR.to_bits())]
                        && code[k].words.len() == 2
                        && limited(&code[k.saturating_sub(4)..(k + 4).min(at)], slope, wave64);
                    ours.then(|| (code[k].offset + 4, FACTOR))
                })
            })
        }
        _ => None,
    }
}

/// The places of the factors, each with its value.
fn places(code: &[Instruction], wave64: bool) -> Vec<(usize, f32)> {
    let mut found: Vec<(usize, f32)> = Vec::new();
    for (n, lookup) in code.iter().enumerate() {
        if lookup.name() != Some("image_sample_c_lz") {
            continue;
        }
        let Fields::Image { addr, .. } = lookup.fields(wave64) else { continue };
        let Some(&Operand::Vector { reg: depth, .. }) = addr.first() else { continue };
        let place = (0..n).rev().take_while(|&at| lookup.offset - code[at].offset <= NEAR).find_map(|at| {
            let v = valu(&code[at], "v_fmac_f32", wave64)?;
            if writes(&v, depth) { factor(code, at, &v, wave64) } else { None }
        });
        if let Some(place) = place
            && found.iter().all(|&(at, _)| at != place.0)
        {
            found.push(place);
        }
    }
    found
}

/// Raises the factor at all the places, or changes nothing.
fn raise(code: &mut [u8], wave64: bool) -> bool {
    let Ok(decoded) = decode(code) else { return false };
    let places = places(&decoded, wave64);
    let there = |&(at, value): &(usize, f32)| code.get(at..at + 4) == Some(&value.to_le_bytes()[..]);
    if places.len() != PLACES || !places.iter().all(there) {
        return false;
    }
    for (at, value) in places {
        code[at..at + 4].copy_from_slice(&RAISED.copysign(value).to_le_bytes());
    }
    true
}

thread_local! {
    static RAISED_HERE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether the last program of the family translated on this thread was changed; asked once each.
pub fn take_hit_sun() -> Option<bool> {
    RAISED_HERE.take()
}

/// The change for `native`, from `container`, in its console code before anything reads it.
pub(super) fn apply(native: &mut NativeProgram, container: &[u8]) {
    if native.stage == HwStage::Cs && container.windows(FAMILY.len()).any(|w| w == FAMILY) {
        RAISED_HERE.set(Some(raise(&mut native.code, native.wave64)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const END: u32 = 0xBF81_0000;
    const LIT: u32 = 0xFF;

    const fn v(reg: u32) -> u32 {
        256 + reg
    }

    const fn vop2(op: u32, dst: u32, src0: u32, src1: u32) -> u32 {
        op << 25 | dst << 17 | src1 << 9 | src0
    }

    /// `v_min_f32 v5, v6, v7`
    const LIMIT: u32 = vop2(0x0F, 5, v(6), 7);
    /// `image_sample_c_lz v0, v[2:4], s[0:7], s[8:11]`, one channel of a plane.
    const LOOKUP: [u32; 2] = [0xF000_0000 | 0x2F << 18 | 1 << 8 | 1 << 3, 2 << 21 | 2];

    /// The factor in the instruction: `v_fmac_f32 v2, <factor>, v5`.
    fn own(factor: f32) -> Vec<u32> {
        [&[LIMIT, vop2(0x2B, 2, LIT, 5), factor.to_bits()][..], &LOOKUP].concat()
    }

    /// The factor in a register: `v_mov_b32 v8, <factor>`, `v_fmac_f32 v2, -v5, v8`.
    fn loaded(factor: f32) -> Vec<u32> {
        let load = 0x7E00_0000 | 8 << 17 | 1 << 9 | LIT;
        let fmac = [0xD500_0000 | 0x12B << 16 | 2, 1 << 29 | v(8) << 9 | v(5)];
        [&[LIMIT, load, factor.to_bits()][..], &fmac, &LOOKUP].concat()
    }

    fn bytes(parts: &[Vec<u32>]) -> Vec<u8> {
        parts.concat().into_iter().chain([END]).flat_map(u32::to_le_bytes).collect()
    }

    #[test]
    fn three_places_of_either_shape_are_raised_and_nothing_else() {
        // `v_mul_f32 v9, 0.25, v9`: another use of the same number.
        let other = vec![vop2(0x08, 9, LIT, 9), 0.25f32.to_bits()];
        for wave64 in [false, true] {
            let mut code = bytes(&[other.clone(), own(-0.25), loaded(0.25), own(-0.25)]);
            assert!(raise(&mut code, wave64));
            assert_eq!(code, bytes(&[other.clone(), own(-1.25), loaded(1.25), own(-1.25)]));
            assert!(!raise(&mut code, wave64), "a second time");
        }
    }

    #[test]
    fn any_other_program_stays_as_it_is() {
        let mut unlimited = own(-0.25);
        unlimited[0] = vop2(0x10, 5, v(6), 7); // v_max_f32
        let mut elsewhere = own(-0.25);
        elsewhere[1] = vop2(0x2B, 3, LIT, 5); // not the depth
        let far = [&own(-0.25)[..3], &vec![0xBF80_0000; NEAR / 4], &LOOKUP].concat();
        for parts in [
            vec![own(-0.25), loaded(0.25)],
            vec![own(-0.25), own(-0.25), loaded(0.25), loaded(0.25)],
            vec![own(-0.25), own(-0.25), own(0.25)],
            vec![own(-0.25), own(-0.25), own(-0.5)],
            vec![unlimited, own(-0.25), own(-0.25)],
            vec![elsewhere, own(-0.25), own(-0.25)],
            vec![far, own(-0.25), own(-0.25)],
            vec![],
        ] {
            let before = bytes(&parts);
            let mut code = before.clone();
            assert!(!raise(&mut code, true));
            assert_eq!(code, before);
        }
        assert!(!raise(&mut [0; 3], true));
    }

    #[test]
    fn only_compute_programs_of_the_family_are_looked_at() {
        let native = |stage| NativeProgram {
            stage,
            wave64: true,
            vgprs: 16,
            layout: Vec::new(),
            used: Vec::new(),
            io: crate::native::StageIo::Cs(crate::native::ComputeIo { rsrc2: 0, threads: [8, 8, 1] }),
            code: bytes(&[own(-0.25), loaded(0.25), own(-0.25)]),
        };
        let raised = bytes(&[own(-1.25), loaded(1.25), own(-1.25)]);
        for (stage, name, changes) in [
            (HwStage::Cs, &b"..CS_RaytracingResolve_x.."[..], true),
            (HwStage::Cs, b"..CS_Other_x..", false),
            (HwStage::Ps, b"..CS_RaytracingResolve_x..", false),
        ] {
            let mut program = native(stage);
            apply(&mut program, name);
            assert_eq!(program.code == raised, changes, "{stage:?}");
            assert_eq!(take_hit_sun(), changes.then_some(true));
        }
    }
}
