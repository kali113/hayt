//! Made-up image programs: loads, stores, size queries and point samples and
//! gathers of every dimension through translated (AIR) code on the Mac's GPU,
//! against a reference on the CPU written from the D3D11.3 functional spec's
//! addressing rules (sections 7.18, 22.4) and AMD's operand order for the
//! image instructions. Each texel holds its own place, so a wrong coordinate,
//! slice, face or level shows as itself. Only point filtering: every answer
//! is exact.
//!
//! `HAYT_FUZZ_SEEDS=a..b` runs the seeds of that range instead of the few the
//! test keeps.

use std::path::{Path, PathBuf};
use std::process::Command;

use super::lower;
use super::memory_fuzz_tests::{Asm, Rng};
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{io, ir, resource, structure};

const LANES: u32 = 64;
const OPS: usize = 20;
/// Bytes of input and of output each instruction of a lane has.
const IN: u32 = 48;
const OUT: u32 = 16;
const POISON: u32 = 0xcdcd_cdcd;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    D1,
    D2,
    D3,
    Cube,
    A1,
    A2,
}

impl Kind {
    /// AMD's `DIM` number.
    fn dim(self) -> u32 {
        match self {
            Kind::D1 => 0,
            Kind::D2 => 1,
            Kind::D3 => 2,
            Kind::Cube => 3,
            Kind::A1 => 4,
            Kind::A2 => 5,
        }
    }
    /// The sampled coordinates (not the slice).
    fn spatial(self) -> usize {
        match self {
            Kind::D1 | Kind::A1 => 1,
            Kind::D3 => 3,
            _ => 2,
        }
    }
    fn arrayed(self) -> bool {
        matches!(self, Kind::A1 | Kind::A2)
    }
}

#[derive(Clone, Copy, Debug)]
struct Tex {
    kind: Kind,
    size: [u32; 3],
    slices: u32,
    mips: u32,
}

impl Tex {
    fn level(&self, l: u32) -> [u32; 3] {
        self.size.map(|n| (n >> l).max(1))
    }
}

/// What the texel at `(x, y, z or slice, level)` of texture `t` holds.
fn texel(t: usize, x: u32, y: u32, z: u32, l: u32) -> [f32; 4] {
    [x as f32, y as f32, z as f32, (l + 16 * t as u32) as f32]
}

/// A depth texture's value: something to compare against, distinct enough.
fn depth(x: u32, y: u32, l: u32) -> f32 {
    ((x * 7 + y * 13 + l * 29) % 64) as f32 / 64.0
}

/// Address modes: Metal's numbers for clamp, repeat, mirror and zero border.
const MODES: [u32; 4] = [0, 2, 3, 4];

#[derive(Clone, Debug)]
enum Op {
    Load { t: usize, mip: bool, dmask: u32, d16: bool, a16: bool },
    ResInfo { t: usize, dmask: u32 },
    /// `image_sample_lz`, `_l` (`lod`), `_d`, each maybe `_o`.
    Sample { t: usize, mode: usize, how: How, offset: bool, dmask: u32, d16: bool, a16: bool, unorm: bool },
    /// `image_sample_c_lz` of the depth texture.
    Compare { mode: usize, func: usize, offset: bool },
    Gather { mode: usize, channel: u32, offset: bool },
    Store { t: usize, dmask: u32, d16: bool },
    /// `image_atomic_*` of the second stored texture, made 32-bit unsigned:
    /// a texel per lane, or every lane on the first.
    Atomic { code: u32, glc: bool, shared: bool },
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum How {
    /// `image_sample` in a compute program: level 0.
    Implicit,
    /// `image_sample_b` there: the bias is the level.
    Bias,
    Lz,
    Level,
    Gradient,
}

#[derive(Clone, Debug)]
struct Case {
    tex: Vec<Tex>,
    /// The textures stores write: 2D, then 3D or 2D array.
    store: [Tex; 2],
    depth: Tex,
    /// The second stored texture is an atomic one.
    atomic: bool,
    ops: Vec<Op>,
    seed: u64,
}

fn mips_of(size: [u32; 3]) -> u32 {
    32 - size.iter().max().unwrap().leading_zeros()
}

fn generate(seed: u64) -> Case {
    let mut r = Rng(seed);
    let tex = [Kind::D1, Kind::D2, Kind::D3, Kind::Cube, Kind::A1, Kind::A2]
        .into_iter()
        .map(|kind| {
            let n = |r: &mut Rng| 1 + r.below(20);
            let size = match kind {
                Kind::D1 | Kind::A1 => [n(&mut r), 1, 1],
                Kind::D2 | Kind::A2 => [n(&mut r), n(&mut r), 1],
                Kind::D3 => [n(&mut r), n(&mut r), 1 + r.below(8)],
                Kind::Cube => {
                    let e = 1 + r.below(16);
                    [e, e, 1]
                }
            };
            let slices = match kind {
                Kind::Cube => 6,
                k if k.arrayed() => 1 + r.below(5),
                _ => 1,
            };
            let mips = 1 + r.below(mips_of(size));
            Tex { kind, size, slices, mips }
        })
        .collect::<Vec<_>>();
    let small = |r: &mut Rng| 1 + r.below(12);
    let store = [
        Tex { kind: Kind::D2, size: [small(&mut r), small(&mut r), 1], slices: 1, mips: 1 },
        if r.below(2) == 0 {
            Tex { kind: Kind::D3, size: [small(&mut r), small(&mut r), small(&mut r)], slices: 1, mips: 1 }
        } else {
            Tex { kind: Kind::A2, size: [small(&mut r), small(&mut r), 1], slices: small(&mut r), mips: 1 }
        },
    ];
    let size = [2 + r.below(20), 2 + r.below(20), 1];
    let depth = Tex { kind: Kind::D2, size, slices: 1, mips: 1 };
    let atomic = r.below(2) == 0;
    let mut c = Case { tex, store, depth, atomic, ops: Vec::new(), seed };
    let mut stored = [false; 2];
    for _ in 0..OPS {
        let t = r.below(6) as usize;
        let mode = r.below(4) as usize;
        let dmask = 1 + r.below(15);
        let d16 = r.below(5) == 0;
        let a16 = r.below(4) == 0;
        let offset = r.below(3) == 0;
        let op = match r.below(8) {
            0 if c.tex[t].kind != Kind::Cube => Op::Load { t, mip: r.below(2) == 0, dmask, d16, a16 },
            1 => Op::ResInfo { t, dmask },
            2..=4 => {
                let how = r.pick(&[How::Implicit, How::Bias, How::Lz, How::Level, How::Gradient]);
                let cube = c.tex[t].kind == Kind::Cube;
                // A cube's gradients need the derivative of its face maths.
                let how = if cube && how == How::Gradient { How::Level } else { how };
                // The drop of offsets described at the gather, here too, on
                // every level it may sample.
                let odd = (0..c.tex[t].mips).any(|l| {
                    c.tex[t].level(l).iter().take(c.tex[t].kind.spatial()).any(|&n| n < 8 && !n.is_power_of_two())
                });
                let offset = offset
                    && matches!(how, How::Implicit | How::Lz | How::Level)
                    && !cube
                    && !(odd && matches!(MODES[mode], 2 | 3));
                let a16 = a16 && how != How::Gradient && !offset;
                let unorm = !cube && how != How::Gradient && !a16 && r.below(4) == 0;
                Op::Sample { t, mode, how, offset, dmask, d16, a16, unorm }
            }
            5 => {
                let odd = c.depth.size[..2].iter().any(|&n| n < 8 && !n.is_power_of_two());
                // (The case's comparisons share the first one's sampler.)
                let offset = offset && !odd;
                Op::Compare { mode, func: r.below(6) as usize, offset }
            }
            6 => {
                // Apple's GPUs drop a texel offset where the address repeats or
                // mirrors over a side under 8 texels that is no power of two
                // (seen in plain MSL on Apple 10): not ours to check.
                let odd = c.tex[1].size[..2].iter().any(|&n| n < 8 && !n.is_power_of_two());
                let offset = offset && !(odd && matches!(MODES[mode], 2 | 3));
                Op::Gather { mode, channel: r.below(2), offset }
            }
            7 => {
                // One store per texture: two lanes' order is not defined.
                let t = r.below(2) as usize;
                if std::mem::replace(&mut stored[t], true) {
                    Op::ResInfo { t: 1, dmask }
                } else if t == 1 && c.atomic {
                    // swap, cmpswap, add, sub, smin, umin, smax, umax, and, or, xor
                    let code = r.pick(&[0x0F, 0x10, 0x11, 0x12, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A]);
                    let shared = r.below(3) == 0 && code > 0x10;
                    Op::Atomic { code, glc: r.below(2) == 0, shared }
                } else {
                    Op::Store { t, dmask, d16 }
                }
            }
            _ => Op::ResInfo { t, dmask },
        };
        c.ops.push(op);
    }
    c
}

/// The operands of lane `lane` of instruction `i`, in AMD's order, as dwords.
fn operands(c: &Case, i: usize, lane: u32) -> Vec<u32> {
    let mut a = logical(c, i, lane);
    // 16-bit addresses: what a half cannot hold is rounded before both sides
    // see it.
    if matches!(c.ops[i], Op::Sample { a16: true, .. }) {
        for x in &mut a {
            *x = from_half(to_half(f32::from_bits(*x))).to_bits();
        }
    }
    a
}

/// The nearest half to `v`, which is well inside a half's range.
fn to_half(v: f32) -> u32 {
    let sign = v.to_bits() >> 16 & 0x8000;
    let m = v.abs();
    if m < 6.2e-5 {
        return sign | (m * 16_777_216.0).round() as u32;
    }
    let bits = m.to_bits();
    // Round to nearest even at the 13th bit; the exponent carries by itself.
    let rounded = bits + 0x0fff + (bits >> 13 & 1);
    sign | ((rounded >> 13) - (112 << 10))
}

fn from_half(h: u32) -> f32 {
    let (s, e, m) = (h >> 15, h >> 10 & 31, h & 0x3ff);
    let v = if e == 0 { m as f32 / 16_777_216.0 } else { f32::from_bits((e + 112) << 23 | m << 13) };
    if s == 1 { -v } else { v }
}

/// The operands as the input holds them: with 16-bit addresses, coordinates
/// (and the level) two to a dword, low half first; the bias in the low half
/// of a dword of its own.
fn packed(c: &Case, i: usize, lane: u32) -> Vec<u32> {
    let a = operands(c, i, lane);
    match c.ops[i] {
        Op::Load { a16: true, .. } => a.chunks(2).map(|p| p[0] | p.get(1).copied().unwrap_or(0) << 16).collect(),
        Op::Sample { a16: true, how, .. } => {
            let whole = usize::from(how == How::Bias);
            let mut out: Vec<u32> = a[..whole].iter().map(|&x| to_half(f32::from_bits(x))).collect();
            let halves: Vec<u32> = a[whole..].iter().map(|&x| to_half(f32::from_bits(x))).collect();
            out.extend(halves.chunks(2).map(|p| p[0] | p.get(1).copied().unwrap_or(0) << 16));
            out
        }
        _ => a,
    }
}

#[allow(clippy::needless_range_loop)] // k runs over sizes and operands alike
fn logical(c: &Case, i: usize, lane: u32) -> Vec<u32> {
    let mut r = Rng(c.seed ^ ((i as u64) << 32) ^ (u64::from(lane) << 48) ^ 0xabcd);
    let f = f32::to_bits;
    // A coordinate in texel units that stays a quarter away from any edge.
    let texels = |r: &mut Rng, n: u32| -> f32 {
        let span = 3 * n + 4;
        let k = r.below(span) as i32 - (n as i32 + 2);
        k as f32 + r.pick(&[0.25, 0.5, 0.75])
    };
    let offset = |r: &mut Rng| {
        let o = [0; 3].map(|_: i32| r.below(16) as i32 - 8);
        (o[0] & 63) as u32 | ((o[1] & 63) as u32) << 8 | ((o[2] & 63) as u32) << 16
    };
    match c.ops[i] {
        Op::Load { t, mip, .. } => {
            let t = &c.tex[t];
            let l = if mip { r.below(t.mips) } else { 0 };
            let size = t.level(l);
            let mut a: Vec<u32> = (0..t.kind.spatial()).map(|k| r.below(size[k])).collect();
            if t.kind.arrayed() {
                a.push(r.below(t.slices));
            }
            if mip {
                a.push(l);
            }
            a
        }
        Op::ResInfo { t, .. } => vec![r.below(c.tex[t].mips)],
        Op::Sample { t, how, offset: o, .. } => {
            let t = &c.tex[t];
            // Past the ends too: the level is clamped.
            let beyond = matches!(how, How::Level | How::Bias) && r.below(8) == 0;
            let past = r.pick(&[-2.0f32, 40.0]);
            let level = match how {
                How::Lz | How::Implicit => 0,
                _ if beyond && past < 0.0 => 0,
                _ if beyond => t.mips - 1,
                _ => r.below(t.mips),
            };
            let size = t.level(level);
            let mut a = Vec::new();
            if o {
                // (One offset for all lanes: the translation wants it constant.)
                a.push(offset(&mut Rng(c.seed ^ i as u64)));
            }
            if how == How::Bias {
                a.push(f(if beyond { past } else { level as f32 + r.pick(&[0.0, 0.25, -0.25]) }));
            }
            if how == How::Gradient {
                // A footprint of exactly 2^level texels along one axis.
                let n = t.kind.spatial();
                let axis = r.below(n as u32) as usize;
                let dir = r.below(2) as usize;
                for d in 0..2 {
                    for k in 0..n {
                        let g = if d == dir && k == axis { (1u32 << level) as f32 / t.size[k] as f32 } else { 0.0 };
                        a.push(f(if r.below(2) == 0 { g } else { -g }));
                    }
                }
            }
            if t.kind == Kind::Cube {
                let face = r.below(6);
                // s, t in [1, 2], at a quarter of a texel from its edges.
                for _ in 0..2 {
                    let x = r.below(size[0]) as f32 + r.pick(&[0.25, 0.5, 0.75]);
                    a.push(f(1.0 + x / size[0] as f32));
                }
                a.push(f(face as f32));
            } else {
                let unorm = matches!(c.ops[i], Op::Sample { unorm: true, .. });
                for k in 0..t.kind.spatial() {
                    // Texel coordinates count texels of level 0.
                    let x = texels(&mut r, size[k]) / size[k] as f32;
                    a.push(f(if unorm { x * t.size[k] as f32 } else { x }));
                }
                if t.kind.arrayed() {
                    let s = r.below(t.slices + 3) as f32 - 1.0;
                    a.push(f(s + r.pick(&[0.0, 0.25, -0.25])));
                }
            }
            if how == How::Level {
                let l = if beyond { past } else { level as f32 + r.pick(&[0.0, 0.25, -0.25]) };
                a.push(f(l));
            }
            a
        }
        Op::Compare { offset: o, .. } => {
            let size = c.depth.size;
            let mut a = Vec::new();
            if o {
                a.push(offset(&mut Rng(c.seed ^ i as u64)));
            }
            a.push(f(r.below(66) as f32 / 64.0 - 1.0 / 64.0));
            for k in 0..2 {
                a.push(f(texels(&mut r, size[k]) / size[k] as f32));
            }
            a
        }
        Op::Gather { offset: o, .. } => {
            let size = c.tex[1].size;
            let mut a = Vec::new();
            if o {
                // A gather's offsets have six bits each, -32 to 31.
                a.push(if r.below(2) == 0 { offset(&mut r) } else { r.next() & 0x3f3f });
            }
            for k in 0..2 {
                // A quarter of a texel from where the four texels change.
                let x = texels(&mut r, size[k]).floor() + r.pick(&[0.25, 0.75]);
                a.push(f(x / size[k] as f32));
            }
            a
        }
        Op::Atomic { shared, .. } => {
            let t = &c.store[1];
            let n = t.level(0);
            let volume = n[0] * n[1] * if t.kind == Kind::D3 { n[2] } else { t.slices };
            let at = if shared { 0 } else if lane < volume { lane } else { u32::MAX };
            let mut a = vec![at % n[0], at / n[0] % n[1]];
            if t.kind != Kind::D2 {
                a.push(at / (n[0] * n[1]));
            }
            if at == u32::MAX {
                a[0] = n[0] + lane;
            }
            a.resize(4, 0);
            // The value, and what cmpswap compares with: half the time what
            // is there.
            let edge = |r: &mut Rng| if r.below(3) == 0 { r.pick(&[0, 1, u32::MAX, 0x8000_0000, 0x7fff_ffff]) } else { r.next() };
            a.push(edge(&mut r));
            a.push(if r.below(2) == 0 && at != u32::MAX { initial(c, at) } else { edge(&mut r) });
            a
        }
        Op::Store { t, dmask, d16 } => {
            let t = &c.store[t];
            let n = t.level(0);
            let volume = n[0] * n[1] * if t.kind == Kind::D3 { n[2] } else { t.slices };
            // Each lane its own texel.
            let at = if lane < volume { lane } else { u32::MAX };
            let mut a = vec![at % n[0], at / n[0] % n[1]];
            if t.kind != Kind::D2 {
                a.push(at / (n[0] * n[1]));
            }
            if at == u32::MAX {
                // Out of the texture: dropped.
                a[0] = n[0] + lane;
            }
            // The data, after the address: halves or floats a half holds.
            let values: Vec<f32> = (0..dmask.count_ones()).map(|_| (r.below(4001) as i32 - 2000) as f32 * 0.25).collect();
            a.resize(4, 0);
            if d16 {
                let halves: Vec<u32> = values.iter().map(|&v| half(v)).collect();
                a.extend(halves.chunks(2).map(|p| p[0] | p.get(1).copied().unwrap_or(0) << 16));
            } else {
                a.extend(values.iter().map(|&v| f(v)));
            }
            a
        }
    }
}

/// What the atomic texture holds at texel `at` (in x, then y, then z or slice).
fn initial(c: &Case, at: u32) -> u32 {
    let mut r = Rng(c.seed ^ u64::from(at) << 20 ^ 0x77);
    if r.below(3) == 0 { r.pick(&[0, 1, u32::MAX, 0x8000_0000, 0x7fff_ffff]) } else { r.next() }
}

fn atomic(code: u32, old: u32, v: u32, compare: u32) -> u32 {
    match code {
        0x0F => v,
        0x10 => {
            if old == compare {
                v
            } else {
                old
            }
        }
        0x11 => old.wrapping_add(v),
        0x12 => old.wrapping_sub(v),
        0x14 => (old as i32).min(v as i32) as u32,
        0x15 => old.min(v),
        0x16 => (old as i32).max(v as i32) as u32,
        0x17 => old.max(v),
        0x18 => old & v,
        0x19 => old | v,
        _ => old ^ v,
    }
}

/// A float that a half holds exactly, as that half.
fn half(v: f32) -> u32 {
    let b = v.to_bits();
    let sign = b >> 16 & 0x8000;
    if v == 0.0 {
        return sign;
    }
    let e = (b >> 23 & 255) as i32 - 127 + 15;
    assert!((1..31).contains(&e) && b & 0x1fff == 0, "{v}");
    sign | (e as u32) << 10 | (b >> 13 & 0x3ff)
}

/// Where a point sample at texel coordinate `x` of `n` texels reads, or
/// `None` for the zero border.
fn addressed(x: i64, n: u32, mode: u32) -> Option<u32> {
    let n = i64::from(n);
    Some(match mode {
        0 => x.clamp(0, n - 1),
        2 => x.rem_euclid(n),
        3 => {
            let m = x.rem_euclid(2 * n);
            if m < n { m } else { 2 * n - 1 - m }
        }
        _ if x < 0 || x >= n => return None,
        _ => x,
    } as u32)
}

fn offsets_of(w: u32) -> [i64; 3] {
    [0, 8, 16].map(|at| i64::from(((w >> at & 63) << 26) as i32 >> 26))
}

/// The texel a point sample reads, if not the border.
fn point(t: &Tex, ti: usize, coords: &[f32], slice: u32, level: u32, mode: u32, offset: [i64; 3]) -> Option<[f32; 4]> {
    let size = t.level(level);
    let mut at = [0u32; 3];
    for k in 0..coords.len() {
        let x = (f64::from(coords[k]) * f64::from(size[k])).floor() as i64 + offset[k];
        at[k] = addressed(x, size[k], mode)?;
    }
    if t.kind == Kind::D3 {
        Some(texel(ti, at[0], at[1], at[2], level))
    } else {
        Some(texel(ti, at[0], at[1], slice, level))
    }
}

const FUNCS: [u32; 6] = [1, 2, 3, 4, 5, 6];

fn compare(func: u32, r: f32, d: f32) -> bool {
    match func {
        1 => r < d,
        2 => r == d,
        3 => r <= d,
        4 => r > d,
        5 => r != d,
        _ => r >= d,
    }
}

/// The dwords lane `lane` of instruction `i` leaves in the output.
fn expected(c: &Case, i: usize, lane: u32) -> Vec<u32> {
    let a = operands(c, i, lane);
    let fl = |k: usize| f32::from_bits(a[k]);
    // dmask channels, packed from the first register.
    let pick = |v: [u32; 4], dmask: u32, d16: bool| -> Vec<u32> {
        let chosen: Vec<u32> = (0..4).filter(|k| dmask >> k & 1 != 0).map(|k| v[k]).collect();
        if d16 {
            chosen.chunks(2).map(|p| half(f32::from_bits(p[0])) | p.get(1).map_or(0, |&h| half(f32::from_bits(h)) << 16)).collect()
        } else {
            chosen
        }
    };
    match c.ops[i] {
        Op::Load { t: ti, mip, dmask, d16, .. } => {
            let t = &c.tex[ti];
            let n = t.kind.spatial();
            let mut at = [0u32; 3];
            at[..n].copy_from_slice(&a[..n]);
            if t.kind.arrayed() {
                at[2] = a[n];
            }
            let l = if mip { *a.last().unwrap() } else { 0 };
            pick(texel(ti, at[0], at[1], at[2], l).map(f32::to_bits), dmask, d16)
        }
        Op::ResInfo { t, dmask } => {
            let t = &c.tex[t];
            let s = t.level(a[0]);
            let v = match t.kind {
                Kind::D1 => [s[0], 0, 0, t.mips],
                Kind::D2 => [s[0], s[1], 0, t.mips],
                Kind::D3 => [s[0], s[1], s[2], t.mips],
                // (The translation keeps a cube's depth at one.)
                Kind::Cube => [s[0], s[1], 1, t.mips],
                Kind::A1 => [s[0], t.slices, 0, t.mips],
                Kind::A2 => [s[0], s[1], t.slices, t.mips],
            };
            pick(v, dmask, false)
        }
        Op::Sample { t: ti, mode, how, offset, dmask, d16, unorm, .. } => {
            let t = &c.tex[ti];
            let mut k = usize::from(offset);
            let off = if offset { offsets_of(a[0]) } else { [0; 3] };
            let n = t.kind.spatial();
            let mut level = 0.0f32;
            if how == How::Bias {
                level = fl(k);
                k += 1;
            }
            if how == How::Gradient {
                let mut longest = 0.0f32;
                for d in 0..2 {
                    let len = (0..n).map(|j| (fl(k + d * n + j) * t.size[j] as f32).powi(2)).sum::<f32>().sqrt();
                    longest = longest.max(len);
                }
                level = longest.log2();
                k += 2 * n;
            }
            let v = if t.kind == Kind::Cube {
                let (s, tc, face) = (fl(k), fl(k + 1), fl(k + 2) as u32);
                if how == How::Level {
                    level = fl(k + 3);
                }
                let l = (level.max(0.0).round() as u32).min(t.mips - 1);
                // The console's s and t are the face's own, 1 to 2.
                let size = t.level(l);
                let x = (((s - 1.0) * size[0] as f32).floor() as u32).min(size[0] - 1);
                let y = (((tc - 1.0) * size[1] as f32).floor() as u32).min(size[1] - 1);
                Some(texel(ti, x, y, face, l))
            } else {
                let coords: Vec<f32> = (0..n).map(|j| if unorm { fl(k + j) / t.size[j] as f32 } else { fl(k + j) }).collect();
                k += n;
                let mut slice = 0;
                if t.kind.arrayed() {
                    slice = (fl(k).round_ties_even().max(0.0) as u32).min(t.slices - 1);
                    k += 1;
                }
                if how == How::Level {
                    level = fl(k);
                }
                let l = (level.max(0.0).round() as u32).min(t.mips - 1);
                point(t, ti, &coords, slice, l, MODES[mode], off)
            };
            pick(v.unwrap_or([0.0; 4]).map(f32::to_bits), dmask, d16)
        }
        Op::Compare { mode, func, offset } => {
            let k = usize::from(offset);
            let off = if offset { offsets_of(a[0]) } else { [0; 3] };
            let reference = fl(k);
            let size = c.depth.size;
            let at: Vec<Option<u32>> = (0..2)
                .map(|j| addressed((f64::from(fl(k + 1 + j)) * f64::from(size[j])).floor() as i64 + off[j], size[j], MODES[mode]))
                .collect();
            let d = match (at[0], at[1]) {
                (Some(x), Some(y)) => depth(x, y, 0),
                _ => 0.0,
            };
            // The reference is clamped to the depth format's range for UNORM
            // formats only; this is a float one.
            vec![if compare(FUNCS[func], reference, d) { 1f32.to_bits() } else { 0 }]
        }
        Op::Gather { mode, channel, offset } => {
            let k = usize::from(offset);
            let off = if offset { offsets_of(a[0]) } else { [0; 3] };
            let size = c.tex[1].size;
            let base: Vec<i64> = (0..2).map(|j| (f64::from(fl(k + j)) * f64::from(size[j]) - 0.5).floor() as i64 + off[j]).collect();
            // (u0, v1), (u1, v1), (u1, v0), (u0, v0): D3D11.3 7.18.7.
            [(0, 1), (1, 1), (1, 0), (0, 0)]
                .iter()
                .map(|&(du, dv)| {
                    let at = [addressed(base[0] + du, size[0], MODES[mode]), addressed(base[1] + dv, size[1], MODES[mode])];
                    match at {
                        [Some(x), Some(y)] => texel(1, x, y, 0, 0)[channel as usize].to_bits(),
                        _ => 0,
                    }
                })
                .collect()
        }
        Op::Store { .. } => Vec::new(),
        // With glc the old value (a texel outside the view: 0); without, the
        // register keeps what was sent. A shared texel's order is not defined.
        Op::Atomic { code, glc, shared } => {
            let n = c.store[1].level(0);
            let volume = n[0] * n[1] * if c.store[1].kind == Kind::D3 { n[2] } else { c.store[1].slices };
            if !glc {
                vec![a[4]]
            } else if shared || lane >= volume {
                let _ = code;
                Vec::new()
            } else {
                vec![initial(c, lane)]
            }
        }
    }
}

const NAMES: [u32; 6] = [0, 1, 2, 3, 4, 5];

/// The heap slot of each resource: output, input, six textures, two stored,
/// the depth one; samplers have their own: one per mode, one per compare.
const OUT_SLOT: u8 = 0;
const IN_SLOT: u8 = 1;
const TEX_SLOT: u8 = 2;
const STORE_SLOT: u8 = 8;
const DEPTH_SLOT: u8 = 10;
const SMP_SLOT: u8 = 11;

/// Which samplers a case's program names: its address mode and its compare.
fn assemble(c: &Case) -> (Vec<u32>, Option<(u32, u32)>) {
    let mut a = Asm::default();
    let (ptr, rsrc, smp) = (40u32, 48u32, 60u32);
    let load_desc = |a: &mut Asm, slot: u8, dwords: u32, dst: u32| {
        a.0.push(0xBE80_0300 | ptr << 16 | u32::from(slot));
        a.0.push(0xBE80_0380 | (ptr + 1) << 16);
        a.s_load(if dwords == 8 { 3 } else { 2 }, dst, ptr, 0);
        a.0.push(0xBF8C_C07F);
    };
    // One compare sampler for the case: the sampler table has four slots.
    let compare = c.ops.iter().find_map(|o| match *o {
        Op::Compare { mode, func, .. } => Some((MODES[mode], FUNCS[func])),
        _ => None,
    });
    // v[20] = lane * IN, v[21] = lane * OUT.
    a.v_const(30, IN * OPS as u32);
    a.vop2(0x0B, 20, 256, 0, 30);
    a.v_const(30, OUT * OPS as u32);
    a.vop2(0x0B, 21, 256, 0, 30);
    load_desc(&mut a, OUT_SLOT, 4, 20);
    load_desc(&mut a, IN_SLOT, 4, 24);
    for (i, op) in c.ops.iter().enumerate() {
        // The operands, v8..v19.
        for k in 0..3 {
            a.mubuf(0x0E, 8 + 4 * k, 20, 24, 128, i as u32 * IN + 16 * k, true, false, false);
        }
        for k in 0..4 {
            a.v_const(4 + k, POISON);
        }
        let mimg = |a: &mut Asm, op: u32, dim: u32, dmask: u32, addr: u32, data: u32, sampler: bool, d16: bool, a16: bool| {
            a.0.push(0xF000_0000 | op << 18 | dmask << 8 | dim << 3);
            let s = if sampler { (smp / 4) << 21 } else { 0 };
            a.0.push(u32::from(d16) << 31 | u32::from(a16) << 30 | s | (rsrc / 4) << 16 | data << 8 | addr);
            a.wait();
        };
        match *op {
            Op::Load { t, mip, dmask, d16, a16 } => {
                load_desc(&mut a, TEX_SLOT + t as u8, 8, rsrc);
                mimg(&mut a, u32::from(mip), c.tex[t].kind.dim(), dmask, 8, 4, false, d16, a16);
            }
            Op::ResInfo { t, dmask } => {
                load_desc(&mut a, TEX_SLOT + t as u8, 8, rsrc);
                mimg(&mut a, 0x0E, c.tex[t].kind.dim(), dmask, 8, 4, false, false, false);
            }
            Op::Sample { t, mode, how, offset, dmask, d16, a16, unorm } => {
                load_desc(&mut a, TEX_SLOT + t as u8, 8, rsrc);
                load_desc(&mut a, SMP_SLOT + NAMES[mode] as u8, 4, smp);
                let code = match how {
                    How::Implicit => 0x20,
                    How::Bias => 0x25,
                    How::Lz => 0x27,
                    How::Level => 0x24,
                    How::Gradient => 0x22,
                } + if offset { 0x10 } else { 0 };
                // The offset word is a constant for the translator.
                if offset {
                    a.v_const(8, operands(c, i, 0)[0]);
                }
                mimg(&mut a, code, c.tex[t].kind.dim(), dmask, 8, 4, true, d16, a16);
                if unorm {
                    // The UNORM bit of the instruction's first dword.
                    let at = a.0.len() - 4;
                    a.0[at] |= 1 << 12;
                }
            }
            Op::Compare { offset, .. } => {
                load_desc(&mut a, DEPTH_SLOT, 8, rsrc);
                load_desc(&mut a, SMP_SLOT + 4, 4, smp);
                if offset {
                    a.v_const(8, operands(c, i, 0)[0]);
                }
                mimg(&mut a, if offset { 0x3F } else { 0x2F }, 1, 1, 8, 4, true, false, false);
            }
            Op::Gather { mode, channel, offset } => {
                load_desc(&mut a, TEX_SLOT + 1, 8, rsrc);
                load_desc(&mut a, SMP_SLOT + NAMES[mode] as u8, 4, smp);
                mimg(&mut a, if offset { 0x57 } else { 0x47 }, 1, 1 << channel, 8, 4, true, false, false);
            }
            Op::Atomic { code, glc, .. } => {
                load_desc(&mut a, STORE_SLOT + 1, 8, rsrc);
                // Data: the value, then what to compare with.
                for k in 0..2 {
                    a.v_mov(4 + k, 256 + 12 + k, 0);
                }
                a.0.push(0xF000_0000 | code << 18 | u32::from(glc) << 13 | if code == 0x10 { 3 } else { 1 } << 8 | c.store[1].kind.dim() << 3);
                a.0.push((rsrc / 4) << 16 | 4 << 8 | 8);
                a.wait();
            }
            Op::Store { t, dmask, d16 } => {
                load_desc(&mut a, STORE_SLOT + t as u8, 8, rsrc);
                // Address in v8.., data in v12...
                mimg(&mut a, 0x08, c.store[t].kind.dim(), dmask, 8, 12, false, d16, false);
            }
        }
        a.mubuf(0x1E, 4, 21, 20, 128, i as u32 * OUT, true, false, false);
    }
    a.0.push(0xBF81_0000);
    (a.0, compare)
}

fn push(v: &mut Vec<u8>, words: &[u32]) {
    v.extend(words.iter().flat_map(|w| w.to_le_bytes()));
}

fn texture_record(file: &mut Vec<u8>, slot: u8, t: &Tex, ti: usize, store: bool, is_depth: bool, atomic: Option<&Case>) {
    let (mut ty, mut format, mut bytes) = match (t.kind, is_depth) {
        (_, true) => (2, 252, 4),
        (Kind::D1 | Kind::D2, _) => (2, 125, 16),
        (Kind::A1 | Kind::A2, _) => (3, 125, 16),
        (Kind::D3, _) => (7, 125, 16),
        (Kind::Cube, _) => (5, 125, 16),
    };
    if atomic.is_some() {
        (ty, format, bytes) = (ty, 53, 4); // R32Uint
    }
    let depth_count = if t.kind == Kind::D3 { t.size[2] } else { 1 };
    push(file, &[u32::from(slot) + 1, ty, format, t.size[0], t.size[1], depth_count, t.slices, t.mips, bytes, u32::from(store)]);
    for s in 0..t.slices {
        for l in 0..t.mips {
            let n = t.level(l);
            let deep = if t.kind == Kind::D3 { n[2] } else { 1 };
            for z in 0..deep {
                for y in 0..n[1] {
                    for x in 0..n[0] {
                        if let Some(c) = atomic {
                            let third = if t.kind == Kind::D3 { z } else { s };
                            push(file, &[initial(c, x + n[0] * (y + n[1] * third))]);
                        } else if is_depth {
                            push(file, &[depth(x, y, l).to_bits()]);
                        } else if store {
                            push(file, &[POISON; 4]);
                        } else {
                            let third = if t.kind == Kind::D3 { z } else { s };
                            push(file, &texel(ti, x, y, third, l).map(f32::to_bits));
                        }
                    }
                }
            }
        }
    }
}

fn build(c: &Case) -> Result<Vec<u8>, String> {
    let (code, compare) = assemble(c);
    let range = |kind, slot, dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data: slot,
        slot,
    };
    let mut used = vec![range(ResourceType::Uav, OUT_SLOT, 4), range(ResourceType::Srv, IN_SLOT, 4)];
    used.extend((0..6).map(|t| range(ResourceType::Srv, TEX_SLOT + t, 8)));
    used.extend((0..2).map(|t| range(ResourceType::Uav, STORE_SLOT + t, 8)));
    used.push(range(ResourceType::Srv, DEPTH_SLOT, 8));
    used.extend((0..5).map(|t| range(ResourceType::Sampler, SMP_SLOT + t, 4)));
    let slots = used.len() as u8;
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: (0..slots)
            .map(|slot| RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: slot,
                slot,
            })
            .collect(),
        used,
        io: StageIo::Cs(ComputeIo { rsrc2: u32::from(slots) << 1, threads: [LANES, 1, 1] }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).map_err(|e| format!("ir: {e}"))?;
    let st = structure::structure(&p).map_err(|e| format!("structure: {e}"))?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).map_err(|e| format!("track: {e}"))?;
    let io = io::raise(&p, &native).map_err(|e| format!("io: {e}"))?;
    let lowered = lower::lower(&lower::Parts {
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
        narrow_waves: false,
        halves_local: Default::default(),
        mac: lower::Mac { native_metal: true, air_direct: true, ..Default::default() },
        host_wave32: false,
        view_marks: false,
    })
    .map_err(|e| format!("lower: {e}"))?;
    let hair = super::air::extract_hair_part(&lowered.dxil).ok_or("no AIR")?;
    let head = |k: usize| u32::from_le_bytes(hair[k..k + 4].try_into().unwrap()) as usize;
    let metallib = &hair[16 + head(4) + head(8)..];
    if !lowered.root_cbvs.is_empty() || !lowered.root_srvs.is_empty() || !lowered.root_uavs.is_empty() || lowered.memory {
        return Err(format!("unexpected root views {:?} {:?}", lowered.root_srvs, lowered.root_uavs));
    }
    // Slot k's descriptor is heap entry k + 1; tables of samplers count in 16s.
    let mut top = [0u32; 20];
    for u in &lowered.user_data {
        let size = if u.slot >= SMP_SLOT { 16 } else { 32 };
        top[u.index as usize] = (u32::from(u.slot) + 1) * size;
    }
    let out = vec![POISON; (LANES * OUT) as usize * OPS / 4];
    let mut input = vec![0u32; (LANES * IN) as usize * OPS / 4];
    for lane in 0..LANES {
        for i in 0..c.ops.len() {
            let a = packed(c, i, lane);
            let at = ((lane * OPS as u32 + i as u32) * IN / 4) as usize;
            input[at..at + a.len()].copy_from_slice(&a);
        }
    }
    let mut file = Vec::new();
    push(&mut file, &[0x5a5a_0002, metallib.len() as u32, 80, 2, 9, 5]);
    file.extend_from_slice(metallib);
    push(&mut file, &top);
    for (slot, words) in [(OUT_SLOT, &out), (IN_SLOT, &input)] {
        push(&mut file, &[u32::from(slot) + 1, 4 * words.len() as u32, 4 * words.len() as u32]);
        push(&mut file, words);
    }
    for (t, tex) in c.tex.iter().enumerate() {
        texture_record(&mut file, TEX_SLOT + t as u8, tex, t, false, false, None);
    }
    for (t, tex) in c.store.iter().enumerate() {
        texture_record(&mut file, STORE_SLOT + t as u8, tex, t, true, false, (t == 1 && c.atomic).then_some(c));
    }
    texture_record(&mut file, DEPTH_SLOT, &c.depth, 0, false, true, None);
    for (k, mode) in MODES.iter().enumerate() {
        push(&mut file, &[u32::from(SMP_SLOT) + 1 + k as u32, 0, 1, *mode, 0]);
    }
    let (mode, func) = compare.unwrap_or((0, 1));
    push(&mut file, &[u32::from(SMP_SLOT) + 5, 0, 1, mode, func]);
    Ok(file)
}

fn differences(c: &Case, got: &[u8]) -> Vec<String> {
    let word = |at: usize| u32::from_le_bytes(got[at..at + 4].try_into().unwrap());
    let mut found = Vec::new();
    for (i, op) in c.ops.iter().enumerate() {
        if matches!(op, Op::Store { .. }) {
            continue;
        }
        // A comparison's sampler is the case's first comparison's.
        let shared = c.ops.iter().find_map(|o| match *o {
            Op::Compare { mode, func, .. } => Some((mode, func)),
            _ => None,
        });
        let mut case = c.clone();
        if let Op::Compare { mode, func, offset } = *op {
            let (m, f) = shared.unwrap_or((mode, func));
            case.ops[i] = Op::Compare { mode: m, func: f, offset };
        }
        'lanes: for lane in 0..LANES {
            let want = expected(&case, i, lane);
            for (k, &w) in want.iter().enumerate() {
                let g = word(((lane * OPS as u32 + i as u32) * OUT) as usize + 4 * k);
                if g != w {
                    found.push(format!(
                        "op {i} {:?} lane {lane} dword {k}: got {g:#010x}, want {w:#010x}; operands {:x?}",
                        case.ops[i],
                        operands(&case, i, lane)
                    ));
                    break 'lanes;
                }
            }
        }
    }
    // The stored textures, slice after slice.
    let mut at = (LANES * OUT) as usize * OPS;
    for (t, tex) in c.store.iter().enumerate() {
        let n = tex.level(0);
        let deep = if tex.kind == Kind::D3 { n[2] } else { tex.slices };
        let atomic_here = t == 1 && c.atomic;
        let mut want = if atomic_here {
            (0..n[0] * n[1] * deep).map(|at| initial(c, at)).collect()
        } else {
            vec![POISON; (n[0] * n[1] * deep * 4) as usize]
        };
        if atomic_here && let Some(i) = c.ops.iter().position(|o| matches!(*o, Op::Atomic { .. })) {
            let Op::Atomic { code, shared, .. } = c.ops[i] else { unreachable!() };
            for lane in 0..LANES {
                let at = if shared { 0 } else { lane };
                if at < n[0] * n[1] * deep {
                    let a = operands(c, i, lane);
                    want[at as usize] = atomic(code, want[at as usize], a[4], a[5]);
                }
            }
        }
        if let Some(i) = c.ops.iter().position(|o| matches!(*o, Op::Store { t: s, .. } if s == t)) {
            let Op::Store { dmask, d16, .. } = c.ops[i] else { unreachable!() };
            for lane in 0..LANES.min(n[0] * n[1] * deep) {
                let a = operands(c, i, lane);
                let data: Vec<u32> = (0..dmask.count_ones() as usize)
                    .map(|k| {
                        if d16 {
                            let h = a[4 + k / 2] >> (16 * (k % 2)) & 0xffff;
                            let (s, e, m) = (h >> 15, h >> 10 & 31, h & 0x3ff);
                            if e == 0 { s << 31 } else { s << 31 | (e + 112) << 23 | m << 13 }
                        } else {
                            a[4 + k]
                        }
                    })
                    .collect();
                // Enabled channels take the data in order, the others 0.
                let mut data = data.into_iter();
                let v = [0, 1, 2, 3].map(|ch| if dmask >> ch & 1 != 0 { data.next().unwrap() } else { 0 });
                want[(lane * 4) as usize..][..4].copy_from_slice(&v);
            }
        }
        for (k, &w) in want.iter().enumerate() {
            let g = word(at + 4 * k);
            if g != w {
                let op = c.ops.iter().find(|o| matches!(**o, Op::Store { t: s, .. } if s == t));
                found.push(format!("stored texture {t} ({tex:?}) dword {k}: got {g:#010x}, want {w:#010x}; {op:?}"));
                break;
            }
        }
        at += 4 * want.len();
    }
    found
}

/// The host side, in Objective-C.
const RUNNER: &str = r##"// Runs the cases image_fuzz_tests.rs wrote: one translated kernel each, over
// the buffers, textures and samplers the case names, and writes back the
// output buffer and the textures the kernel may write.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>

static const uint8_t *cursor;
static uint32_t u32(void) { uint32_t v; memcpy(&v, cursor, 4); cursor += 4; return v; }
static const uint8_t *bytes(size_t n) { const uint8_t *p = cursor; cursor += n; return p; }

int main(int argc, char **argv) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d || ![d supportsFamily:MTLGPUFamilyApple7]) { puts("SKIP"); return 0; }
        id<MTLCommandQueue> q = [d newCommandQueue];
        for (int k = 1; k < argc; k++) {
            @autoreleasepool {
                NSData *f = [NSData dataWithContentsOfFile:@(argv[k])];
                cursor = f.bytes;
                uint32_t magic = u32(), libLen = u32(), topLen = u32(), nbuf = u32(), ntex = u32(), nsmp = u32();
                (void)magic;
                NSError *e = nil;
                dispatch_data_t data = dispatch_data_create(bytes(libLen), libLen, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
                id<MTLLibrary> lib = [d newLibraryWithData:data error:&e];
                id<MTLFunction> fn = [lib newFunctionWithName:@"main"];
                id<MTLComputePipelineState> pso = fn ? [d newComputePipelineStateWithFunction:fn error:&e] : nil;
                if (!pso) { printf("FAIL pipeline %s %s\n", argv[k], e.localizedDescription.UTF8String ?: "no function"); continue; }
                id<MTLBuffer> top = [d newBufferWithBytes:bytes(topLen) length:topLen options:MTLResourceStorageModeShared];
                id<MTLBuffer> heap = [d newBufferWithLength:(32 << 20) + 4096 options:MTLResourceStorageModeShared];
                id<MTLBuffer> samplers = [d newBufferWithLength:4096 options:MTLResourceStorageModeShared];
                NSMutableArray<id<MTLBuffer>> *bufs = [NSMutableArray array];
                for (uint32_t i = 0; i < nbuf; i++) {
                    uint32_t at = u32(), view = u32(), len = u32();
                    id<MTLBuffer> b = [d newBufferWithBytes:bytes(len) length:len options:MTLResourceStorageModeShared];
                    uint64_t entry[2] = { b.gpuAddress, view };
                    memcpy((uint8_t *)heap.contents + 16 * at, entry, sizeof entry);
                    [bufs addObject:b];
                }
                NSMutableArray<id<MTLTexture>> *texs = [NSMutableArray array], *written = [NSMutableArray array];
                id<MTLCommandBuffer> up = [q commandBuffer];
                id<MTLBlitCommandEncoder> blit = [up blitCommandEncoder];
                for (uint32_t i = 0; i < ntex; i++) {
                    uint32_t at = u32(), type = u32(), format = u32(), w = u32(), h = u32(), depth = u32(), slices = u32(), mips = u32(), texel = u32(), store = u32();
                    MTLTextureDescriptor *td = [MTLTextureDescriptor new];
                    td.textureType = (MTLTextureType)type;
                    td.pixelFormat = (MTLPixelFormat)format;
                    td.width = w; td.height = h; td.depth = depth; td.mipmapLevelCount = mips;
                    td.arrayLength = (type == MTLTextureTypeCube || type == MTLTextureTypeCubeArray) ? slices / 6 : slices;
                    td.usage = MTLTextureUsageShaderRead | (store ? MTLTextureUsageShaderWrite : 0);
                    td.storageMode = MTLStorageModePrivate;
                    id<MTLTexture> t = [d newTextureWithDescriptor:td];
                    for (uint32_t s = 0; s < slices; s++) {
                        for (uint32_t l = 0; l < mips; l++) {
                            uint32_t lw = MAX(w >> l, 1u), lh = MAX(h >> l, 1u), ld = MAX(depth >> l, 1u);
                            size_t n = (size_t)lw * lh * ld * texel;
                            id<MTLBuffer> b = [d newBufferWithBytes:bytes(n) length:n options:MTLResourceStorageModeShared];
                            [blit copyFromBuffer:b sourceOffset:0 sourceBytesPerRow:lw * texel sourceBytesPerImage:(size_t)lw * lh * texel
                                      sourceSize:MTLSizeMake(lw, lh, ld) toTexture:t destinationSlice:s destinationLevel:l destinationOrigin:MTLOriginMake(0, 0, 0)];
                        }
                    }
                    MTLResourceID rid = t.gpuResourceID;
                    memcpy((uint8_t *)heap.contents + (32 << 20) + 16 * at, &rid, 8);
                    [texs addObject:t];
                    if (store) [written addObject:t];
                }
                [blit endEncoding];
                [up commit];
                NSMutableArray<id<MTLSamplerState>> *keep = [NSMutableArray array];
                for (uint32_t i = 0; i < nsmp; i++) {
                    uint32_t at = u32(), filter = u32(), mip = u32(), mode = u32(), compare = u32();
                    MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
                    sd.minFilter = sd.magFilter = (MTLSamplerMinMagFilter)filter;
                    sd.mipFilter = (MTLSamplerMipFilter)mip;
                    sd.sAddressMode = sd.tAddressMode = sd.rAddressMode = (MTLSamplerAddressMode)mode;
                    sd.compareFunction = (MTLCompareFunction)compare;
                    sd.supportArgumentBuffers = YES;
                    id<MTLSamplerState> s = [d newSamplerStateWithDescriptor:sd];
                    MTLResourceID sid = s.gpuResourceID;
                    memcpy((uint8_t *)samplers.contents + 16 * at, &sid, 8);
                    [keep addObject:s];
                }
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:pso];
                [ce setBuffer:heap offset:0 atIndex:0];
                [ce setBuffer:samplers offset:0 atIndex:1];
                [ce setBuffer:top offset:0 atIndex:2];
                for (id<MTLBuffer> b in bufs) [ce useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                for (id<MTLTexture> t in texs) [ce useResource:t usage:MTLResourceUsageRead | ([written containsObject:t] ? MTLResourceUsageWrite : 0)];
                [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [ce endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    printf("FAIL gpu %s %s\n", argv[k], cb.error.localizedDescription.UTF8String ?: "?");
                    return 1;
                }
                NSMutableData *out = [NSMutableData data];
                [out appendBytes:bufs[0].contents length:bufs[0].length];
                for (id<MTLTexture> t in written) {
                    uint32_t texel = t.pixelFormat == MTLPixelFormatR32Uint ? 4 : 16;
                    size_t row = t.width * texel, image = row * t.height;
                    for (NSUInteger s = 0; s < t.arrayLength; s++) {
                        id<MTLBuffer> b = [d newBufferWithLength:image * t.depth options:MTLResourceStorageModeShared];
                        id<MTLCommandBuffer> dl = [q commandBuffer];
                        id<MTLBlitCommandEncoder> be = [dl blitCommandEncoder];
                        [be copyFromTexture:t sourceSlice:s sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                                 sourceSize:MTLSizeMake(t.width, t.height, t.depth) toBuffer:b destinationOffset:0
                     destinationBytesPerRow:row destinationBytesPerImage:image];
                        [be endEncoding];
                        [dl commit];
                        [dl waitUntilCompleted];
                        [out appendBytes:b.contents length:b.length];
                    }
                }
                [out writeToFile:[@(argv[k]) stringByAppendingString:@".out"] atomically:NO];
            }
        }
    }
    return 0;
}
"##;

fn runner(dir: &Path) -> Option<PathBuf> {
    let source = dir.join("run.m");
    std::fs::write(&source, RUNNER).unwrap();
    let exe = dir.join("run");
    let built = Command::new("/usr/bin/clang")
        .args(["-O1", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal"])
        .arg(&source)
        .arg("-o")
        .arg(&exe)
        .status();
    built.is_ok_and(|s| s.success()).then_some(exe)
}

fn run(dir: &Path, exe: &Path, cases: &[Case]) -> Vec<Vec<String>> {
    let mut answers = vec![Vec::new(); cases.len()];
    let mut files = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        let path = dir.join(format!("{i}.case"));
        let _ = std::fs::remove_file(dir.join(format!("{i}.case.out")));
        match build(c) {
            Ok(file) => {
                std::fs::write(&path, file).unwrap();
                files.push(path);
            }
            Err(e) => answers[i].push(format!("refused: {e}")),
        }
    }
    let mut said = String::new();
    if !files.is_empty() {
        let output = Command::new(exe).args(&files).output().expect("the runner");
        said = String::from_utf8_lossy(&output.stdout).into_owned();
        let errors = String::from_utf8_lossy(&output.stderr);
        for line in errors.lines().filter(|l| !l.contains("Validation Enabled")) {
            eprintln!("runner: {line}");
        }
        if said.starts_with("SKIP") {
            eprintln!("image fuzz: no Apple GPU here, NOT CHECKED");
            return answers;
        }
    }
    for (i, c) in cases.iter().enumerate() {
        if !answers[i].is_empty() {
            continue;
        }
        match std::fs::read(dir.join(format!("{i}.case.out"))) {
            Ok(got) => answers[i] = differences(c, &got),
            Err(_) => answers[i].push(format!("no output: {said}")),
        }
    }
    answers
}

#[test]
fn made_up_image_programs_run_as_the_reference_does() {
    let seeds = match std::env::var("HAYT_FUZZ_SEEDS") {
        Ok(s) => {
            let (a, b) = s.split_once("..").expect("a..b");
            a.parse::<u64>().unwrap()..b.parse::<u64>().unwrap()
        }
        Err(_) => 0..30,
    };
    let dir = std::env::temp_dir().join(format!("hayt-image-fuzz-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let Some(exe) = runner(&dir) else {
        eprintln!("image fuzz: no clang, NOT CHECKED");
        return;
    };
    let cases: Vec<Case> = seeds.map(generate).collect();
    let mut report = Vec::new();
    let mut kinds = std::collections::BTreeMap::<String, u32>::new();
    for chunk in cases.chunks(20) {
        for (c, d) in chunk.iter().zip(run(&dir, &exe, chunk)) {
            for line in d {
                // One report per kind of difference.
                let kind: String = line.split(" lane").next().unwrap().split_once('{').map_or_else(
                    || line.chars().filter(|ch| !ch.is_ascii_digit()).collect(),
                    |(a, _)| a.chars().filter(|ch| !ch.is_ascii_digit()).collect(),
                );
                let n = kinds.entry(kind).or_default();
                *n += 1;
                if *n <= 2 {
                    report.push(format!("seed {}: {line}\n    {:?}", c.seed, c.tex));
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(report.is_empty(), "differences by kind {kinds:#?}\n{}", report.join("\n"));
}

/// `image_gather4_lz_o` takes its offsets from a register, here each lane's
/// own from a buffer: the program must still lower to AIR and gather there.
#[test]
fn a_gather_with_offsets_from_a_register_lowers_to_air() {
    let mut c = generate(0);
    c.ops = vec![Op::Gather { mode: 0, channel: 0, offset: true }];
    if let Err(e) = build(&c) {
        panic!("{e}");
    }
}

/// The offset forms of the level-zero, explicit-level and level-zero compare
/// samples (`_lz_o`, `_l_o`, `_c_lz_o`).
#[test]
fn samples_with_offsets_lower_to_air() {
    let mut c = generate(0);
    let sample = |how| Op::Sample { t: 1, mode: 0, how, offset: true, dmask: 15, d16: false, a16: false, unorm: false };
    for op in [sample(How::Lz), sample(How::Level), Op::Compare { mode: 0, func: 0, offset: true }] {
        c.ops = vec![op];
        if let Err(e) = build(&c) {
            panic!("{:?}: {e}", c.ops);
        }
    }
}
