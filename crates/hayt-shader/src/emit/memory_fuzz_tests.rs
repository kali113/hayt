//! Made-up memory programs: random buffer loads, stores, atomics and scalar
//! buffer loads, translated to AIR as the Mac runs them, run on its GPU, and
//! compared with a reference on the CPU written from the instruction
//! descriptions (AMD's RDNA2 ISA; the format numbers are LLVM's `UfmtGFX10`).
//!
//! A seed is a case. The test runs a fixed few; `HAYT_FUZZ_SEEDS=a..b` runs
//! the seeds of that range instead. A failing seed is cut down to the fewest
//! instructions that still fail. Set `MTL_DEBUG_LAYER=1
//! MTL_SHADER_VALIDATION=1` to run the same under Metal's validation.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use super::lower;
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{io, ir, resource, structure};

const LANES: u32 = 64;
/// Bytes of the output each instruction of a lane has.
const SLOT: u32 = 16;
/// Bytes of the output each lane has.
const LANE_OUT: u32 = 512;
const OPS: usize = 24;
const POISON: u32 = 0xcdcd_cdcd;

pub(super) struct Rng(pub u64);

impl Rng {
    pub(super) fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((x ^ (x >> 31)) >> 16) as u32
    }
    pub(super) fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
    pub(super) fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len() as u32) as usize]
    }
    /// A dword that is often at an end of some range.
    pub(super) fn edge(&mut self) -> u32 {
        match self.below(4) {
            0 => self.pick(&[0, 1, u32::MAX, 0x8000_0000, 0x7fff_ffff, 0x0001_0000, 0xffff, 0x8000, 0x7fff, 0xff, 0x80]),
            _ => self.next(),
        }
    }
}

/// `base + ((lane * mul) & mask)`, in bytes or elements.
#[derive(Clone, Copy, Debug)]
struct At {
    mul: u32,
    mask: u32,
}

impl At {
    fn of(self, lane: u32) -> u32 {
        lane.wrapping_mul(self.mul) & self.mask
    }
}

#[derive(Clone, Copy, Debug)]
enum Atomic {
    Swap,
    CmpSwap,
    Add,
    Smin,
    Umin,
    Smax,
    Umax,
    And,
    Or,
    Xor,
}

#[derive(Clone, Debug)]
enum Op {
    /// `buffer_load_dword*` of the raw input, by byte offset.
    Load { count: u32, at: At, soffset: u32, imm: u32 },
    /// The same of the structured input, by element (and byte in it).
    LoadIndexed { count: u32, index: At, byte: Option<At>, imm: u32 },
    /// `buffer_load_{u,s}{byte,short}`.
    LoadSmall { width: u32, signed: bool, at: At, imm: u32 },
    /// `tbuffer_load_format_*`, `d16` or not.
    LoadFormat { count: u32, format: u32, d16: bool, at: At, imm: u32 },
    /// `buffer_store_dword*`, a span per lane.
    Store { count: u32, imm: u32, values: [u32; 4] },
    /// `buffer_store_{byte,short}`, neighbouring lanes in one dword.
    StoreSmall { width: u32, imm: u32, value: u32 },
    /// An atomic per lane on a dword of its own, or all lanes on one.
    Atomic { op: Atomic, glc: bool, shared: bool, imm: u32, value: u32, compare: u32, hit: bool },
    /// `s_buffer_load_dword*` of the constant buffer.
    Scalar { count: u32, offset: u32 },
    /// `buffer_load_format_*` through a typed view (`d16` or not), of the
    /// read-only one or the writable one.
    Typed { writable: bool, count: u32, d16: bool, index: At },
    /// `buffer_store_format_(d16_)xyzw`, an element per lane.
    TypedStore { d16: bool, values: [u32; 4] },
    /// A load through a descriptor taken from the resource heap itself: the
    /// raw input by byte, or the structured one by element, whose stride the
    /// shader then reads from the host's table.
    HeapLoad { count: u32, structured: bool, index: At, imm: u32 },
}

/// Bytes of the writable buffer each writing instruction has to itself.
const REGION: u32 = 1024;

#[derive(Clone, Debug)]
struct Case {
    /// Bytes the views give: the raw input, the structured one (with its stride), the constants.
    raw: u32,
    stride: u32,
    records: u32,
    constants: u32,
    bounds: bool,
    /// The typed views' formats (indices into [`TYPED`]): read-only, writable.
    views: [usize; 2],
    ops: Vec<Op>,
    seed: u64,
}

/// A typed view's format: Metal's number, bytes per element, channels, bits
/// per channel and kind (as [`format_of`]'s).
const TYPED: [(u32, u32, u32, u32, u32); 18] = [
    (125, 16, 4, 32, 6),
    (123, 16, 4, 32, 4),
    (124, 16, 4, 32, 5),
    (115, 8, 4, 16, 6),
    (113, 8, 4, 16, 4),
    (114, 8, 4, 16, 5),
    (70, 4, 4, 8, 0),
    (73, 4, 4, 8, 4),
    (74, 4, 4, 8, 5),
    (55, 4, 1, 32, 6),
    (53, 4, 1, 32, 4),
    (54, 4, 1, 32, 5),
    (65, 4, 2, 16, 6),
    (63, 4, 2, 16, 4),
    (25, 2, 1, 16, 6),
    (23, 2, 1, 16, 4),
    (10, 1, 1, 8, 0),
    (13, 1, 1, 8, 4),
];
/// Elements of the read-only typed view; of the writable one, per instruction.
const ELEMENTS: u32 = 300;

/// The channels a typed load gives of element bytes `e` of format `f`.
fn typed_element(f: usize, e: &[u8]) -> [u32; 4] {
    let (_, _, channels, bits, kind) = TYPED[f];
    let mut out = [0, 0, 0, if matches!(kind, 4 | 5) { 1 } else { 1f32.to_bits() }];
    for k in 0..channels {
        let at = (k * bits / 8) as usize;
        let mut b = [0u8; 4];
        b[..bits as usize / 8].copy_from_slice(&e[at..at + bits as usize / 8]);
        let v = u32::from_le_bytes(b);
        out[k as usize] = match kind {
            0 => (v as f32 / ((1u32 << bits) - 1) as f32).to_bits(),
            5 => (((v << (32 - bits)) as i32) >> (32 - bits)) as u32,
            6 if bits == 16 => small_float(v, 16),
            _ => v,
        };
    }
    out
}

/// What a store of lane `lane` sends for format `f`: values the format holds
/// exactly, as 32 bits each.
fn stored_values(f: usize, values: [u32; 4], lane: u32) -> [u32; 4] {
    let (_, _, _, bits, kind) = TYPED[f];
    values.map(|v| {
        let v = v.wrapping_add(lane.wrapping_mul(0x0101_0101));
        match kind {
            0 => ((v & 0xff) as f32 / 255.0).to_bits(),
            4 if bits < 32 => v & ((1 << bits) - 1),
            5 if bits < 32 => (((v << (32 - bits)) as i32) >> (32 - bits)) as u32,
            // A quarter of a small integer: a half holds it.
            6 => (((v % 4001) as i32 - 2000) as f32 * 0.25).to_bits(),
            _ => v,
        }
    })
}

/// The element a store of `sent` leaves.
fn typed_bytes(f: usize, sent: [u32; 4]) -> Vec<u8> {
    let (_, _, channels, bits, kind) = TYPED[f];
    (0..channels as usize)
        .flat_map(|k| {
            let v = match kind {
                0 => (f32::from_bits(sent[k]) * ((1u32 << bits) - 1) as f32).round_ties_even() as u32,
                6 if bits == 16 => halves(f32::from_bits(sent[k]))[0],
                _ => sent[k],
            };
            v.to_le_bytes()[..bits as usize / 8].to_vec()
        })
        .collect()
}

fn format_of(n: u32) -> (&'static [u32], u32) {
    // (Channel widths from the lowest bit, and the numeric kind: 0 unorm,
    // 1 snorm, 2 uscaled, 3 sscaled, 4 uint, 5 sint, 6 float.)
    const N: &[u32] = &[0, 1, 2, 3, 4, 5];
    const A: &[u32] = &[0, 1, 2, 3, 4, 5, 6];
    const W: &[u32] = &[4, 5, 6];
    const T: [(&[u32], &[u32]); 14] = [
        (&[8], N),
        (&[16], A),
        (&[8, 8], N),
        (&[32], W),
        (&[16, 16], A),
        (&[11, 11, 10], A),
        (&[10, 11, 11], A),
        (&[2, 10, 10, 10], N),
        (&[10, 10, 10, 2], N),
        (&[8, 8, 8, 8], N),
        (&[32, 32], W),
        (&[16, 16, 16, 16], A),
        (&[32, 32, 32], W),
        (&[32, 32, 32, 32], W),
    ];
    let mut k = n - 1;
    for (bits, kinds) in T {
        if k < kinds.len() as u32 {
            return (bits, kinds[k as usize]);
        }
        k -= kinds.len() as u32;
    }
    unreachable!("format {n}")
}
const FORMATS: u32 = 77;

/// An unsigned or signed small float of `bits` bits (5 of exponent) as f32 bits.
fn small_float(v: u32, bits: u32) -> u32 {
    let (sign, mantissa_bits) = if bits == 16 { (v >> 15, 10) } else { (0, bits - 5) };
    let (e, m) = (v >> mantissa_bits & 31, v & ((1 << mantissa_bits) - 1));
    let x = match e {
        0 => (m as f32) * (2f32).powi(-14 - mantissa_bits as i32),
        31 if m == 0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + m as f32 / (1 << mantissa_bits) as f32) * (2f32).powi(e as i32 - 15),
    };
    x.to_bits() | sign << 31
}

/// Channel `k` of an element of `format` whose bytes are `element`, as 32 bits.
fn channel(format: u32, element: &[u8], k: u32) -> u32 {
    let (bits, kind) = format_of(format);
    if k >= bits.len() as u32 {
        return match (k, kind) {
            (3, 4 | 5) => 1,
            (3, _) => 1f32.to_bits(),
            _ => 0,
        };
    }
    let w = bits[k as usize];
    let at: u32 = bits[..k as usize].iter().sum();
    let mut v = 0u32;
    for b in 0..w {
        v |= u32::from(element[((at + b) / 8) as usize] >> ((at + b) % 8) & 1) << b;
    }
    let s = ((v << (32 - w)) as i32) >> (32 - w);
    match kind {
        0 => ((f64::from(v) / ((1u64 << w) - 1) as f64) as f32).to_bits(),
        1 => ((f64::from(s) / ((1u64 << (w - 1)) - 1) as f64).max(-1.0) as f32).to_bits(),
        2 => (v as f32).to_bits(),
        3 => (s as f32).to_bits(),
        4 => v,
        5 => s as u32,
        _ if w == 32 => v,
        _ => small_float(v, w),
    }
}

/// `f` as a half, toward zero and to nearest even.
fn halves(f: f32) -> [u32; 2] {
    let bits = f.to_bits();
    let sign = bits >> 16 & 0x8000;
    let a = f.abs();
    if a.is_nan() {
        return [u32::MAX; 2];
    }
    if a.is_infinite() {
        return [sign | 0x7c00; 2];
    }
    // The largest half not above `a`, by search over the positive halves.
    let value = |h: u32| f32::from_bits(small_float(h, 16));
    let (mut lo, mut hi) = (0u32, 0x7bffu32);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if value(mid) <= a { lo = mid } else { hi = mid - 1 }
    }
    let up = if value(lo) == a { lo } else { lo + 1 };
    let high = if up > 0x7bff { 65536.0 } else { value(up) };
    let near = if up == lo || a - value(lo) < high - a || (a - value(lo) == high - a && lo & 1 == 0) { lo } else { up };
    [sign | lo, sign | near]
}

/// What a dword of the output may be.
#[derive(Clone, Debug, PartialEq)]
enum Want {
    Is(u32),
    /// Either of two roundings (d16 of an inexact value), or either answer for
    /// a load that only partly lies past the view's end.
    Either(u32, u32),
    /// Two halves, each one of two roundings.
    Halves([u32; 2], [u32; 2]),
    /// A NaN's payload is not checked.
    Any,
}

impl Want {
    fn takes(&self, got: u32) -> bool {
        match *self {
            Want::Is(w) => got == w,
            Want::Either(a, b) => got == a || got == b,
            Want::Halves(lo, hi) => {
                let ok = |h: [u32; 2], g: u32| h[0] == u32::MAX || h.contains(&g);
                ok(lo, got & 0xffff) && ok(hi, got >> 16)
            }
            Want::Any => true,
        }
    }
}

fn float_want(bits: u32) -> Want {
    if f32::from_bits(bits).is_nan() { Want::Any } else { Want::Is(bits) }
}

struct Memory {
    raw: Vec<u8>,
    structured: Vec<u8>,
    constants: Vec<u8>,
    writable: Vec<u8>,
    typed: Vec<u8>,
    typed_writable: Vec<u8>,
}

fn word(b: &[u8], at: u32) -> u32 {
    u32::from_le_bytes(b[at as usize..at as usize + 4].try_into().unwrap())
}

/// Bytes past each view's end that are there to be seen if a bound is wrong.
const GUARD: u32 = 256;

fn memory(c: &Case) -> Memory {
    let mut r = Rng(c.seed ^ 0x55aa);
    let mut fill = |n: u32| -> Vec<u8> { (0..n / 4).flat_map(|_| r.edge().to_le_bytes()).collect() };
    let writable = c.ops.len().max(OPS) as u32 * REGION;
    Memory {
        raw: fill(c.raw + GUARD),
        structured: fill(c.stride * c.records + GUARD),
        constants: fill(c.constants + GUARD),
        writable: fill(writable),
        typed: fill(ELEMENTS * TYPED[c.views[0]].1),
        typed_writable: fill(OPS as u32 * ELEMENTS * TYPED[c.views[1]].1),
    }
}

/// `count` dwords at `at` of a view of `view` bytes of `data`.
fn dwords(data: &[u8], view: u32, at: u64, count: u32, bounds: bool) -> Vec<Want> {
    let whole = at + 4 * u64::from(count) <= u64::from(view);
    (0..count)
        .map(|k| {
            let from = at + 4 * u64::from(k);
            let inside = from + 4 <= u64::from(view);
            assert!(bounds || inside, "the generator left the view");
            match (inside, whole) {
                (true, true) => Want::Is(word(data, from as u32)),
                (true, false) => Want::Either(word(data, from as u32), 0),
                _ => Want::Is(0),
            }
        })
        .collect()
}

/// Runs `c` on the CPU: what each dword of the output and of the writable
/// buffer must be.
fn reference(c: &Case, m: &Memory) -> (Vec<Want>, Vec<Want>, Vec<u8>) {
    let mut typed_writable = m.typed_writable.clone();
    let mut out = vec![Want::Is(POISON); (LANES * LANE_OUT / 4) as usize];
    let mut writable: Vec<Want> = (0..m.writable.len() / 4).map(|i| Want::Is(word(&m.writable, 4 * i as u32))).collect();
    for (i, op) in c.ops.iter().enumerate() {
        let region = i as u32 * REGION;
        for lane in 0..LANES {
            let mut put = |k: u32, w: Want| out[((lane * LANE_OUT + i as u32 * SLOT) / 4 + k) as usize] = w;
            match *op {
                Op::Load { count, at, soffset, imm } => {
                    let from = u64::from(at.of(lane) + soffset + imm);
                    for (k, w) in dwords(&m.raw, c.raw, from, count, c.bounds).into_iter().enumerate() {
                        put(k as u32, w);
                    }
                }
                Op::LoadIndexed { count, index, byte, imm } => {
                    let element = index.of(lane);
                    let inner = imm + byte.map_or(0, |b| b.of(lane));
                    let from = u64::from(element) * u64::from(c.stride) + u64::from(inner);
                    for (k, w) in dwords(&m.structured, c.stride * c.records, from, count, c.bounds).into_iter().enumerate() {
                        put(k as u32, w);
                    }
                }
                Op::LoadSmall { width, signed, at, imm } => {
                    let from = at.of(lane) + imm;
                    let inside = from + width / 8 <= c.raw;
                    let mut v = 0u32;
                    if inside {
                        for b in 0..width / 8 {
                            v |= u32::from(m.raw[(from + b) as usize]) << (8 * b);
                        }
                    }
                    let s = (((v << (32 - width)) as i32) >> (32 - width)) as u32;
                    let x = if signed { s } else { v };
                    // The view ends inside the dword that holds the field:
                    // the dword as a whole is out of range for us.
                    if inside && (from & !3) + 4 > c.raw { put(0, Want::Either(x, 0)) } else { put(0, Want::Is(x)) }
                }
                Op::LoadFormat { count, format, d16, at, imm } => {
                    let from = at.of(lane) + imm;
                    let (bits, kind) = format_of(format);
                    let size = bits.iter().sum::<u32>() / 8;
                    assert!(from + size <= c.raw, "format loads stay inside");
                    let element = &m.raw[from as usize..(from + size) as usize];
                    let v: Vec<u32> = (0..count).map(|k| channel(format, element, k)).collect();
                    let float = !matches!(kind, 4 | 5);
                    if !d16 {
                        for (k, &x) in v.iter().enumerate() {
                            put(k as u32, if float { float_want(x) } else { Want::Is(x) });
                        }
                    } else {
                        for (k, pair) in v.chunks(2).enumerate() {
                            let half = |x: u32| if float { halves(f32::from_bits(x)) } else { [x & 0xffff; 2] };
                            let hi = pair.get(1).map_or([0; 2], |&x| half(x));
                            put(k as u32, Want::Halves(half(pair[0]), hi));
                        }
                    }
                }
                Op::Store { count, imm, values } => {
                    for k in 0..count {
                        let at = region + imm + lane * 16 + 4 * k;
                        writable[(at / 4) as usize] = Want::Is(values[k as usize].wrapping_add(lane));
                    }
                }
                Op::StoreSmall { width, imm, value } => {
                    let at = region + imm + lane * width / 8;
                    let shift = 8 * (at & 3);
                    let mask = if width == 8 { 0xff } else { 0xffff } << shift;
                    let Want::Is(old) = writable[(at / 4) as usize] else { unreachable!() };
                    writable[(at / 4) as usize] = Want::Is(old & !mask | (value.wrapping_add(lane) << shift) & mask);
                }
                Op::Atomic { op, glc, shared, imm, value, compare, hit } => {
                    let at = ((region + imm + if shared { 0 } else { lane * 4 }) / 4) as usize;
                    let Want::Is(old) = writable[at] else { unreachable!() };
                    let v = value.wrapping_add(lane);
                    let cmp = if hit { word(&m.writable, 4 * at as u32) } else { compare };
                    let new = match op {
                        Atomic::Swap => v,
                        Atomic::CmpSwap => if old == cmp { v } else { old },
                        Atomic::Add => old.wrapping_add(v),
                        Atomic::Smin => (old as i32).min(v as i32) as u32,
                        Atomic::Smax => (old as i32).max(v as i32) as u32,
                        Atomic::Umin => old.min(v),
                        Atomic::Umax => old.max(v),
                        Atomic::And => old & v,
                        Atomic::Or => old | v,
                        Atomic::Xor => old ^ v,
                    };
                    writable[at] = Want::Is(new);
                    // Without glc the data register keeps what was sent.
                    let back = if !glc { Want::Is(v) } else if shared { Want::Any } else { Want::Is(old) };
                    put(0, back);
                }
                Op::HeapLoad { count, structured, index, imm } => {
                    let (data, view, from) = if structured {
                        (&m.structured, c.stride * c.records, index.of(lane) * c.stride + imm)
                    } else {
                        (&m.raw, c.raw, index.of(lane) * 4 + imm)
                    };
                    for (k, w) in dwords(data, view, u64::from(from), count, c.bounds).into_iter().enumerate() {
                        put(k as u32, w);
                    }
                }
                Op::Typed { writable: uav, count, d16, index } => {
                    let f = c.views[usize::from(uav)];
                    let size = TYPED[f].1;
                    let (data, first) = if uav {
                        (&m.typed_writable, i as u32 * ELEMENTS)
                    } else {
                        (&m.typed, 0)
                    };
                    let at = ((first + index.of(lane)) * size) as usize;
                    let v = typed_element(f, &data[at..at + size as usize]);
                    let float = !matches!(TYPED[f].4, 4 | 5);
                    if !d16 {
                        for k in 0..count {
                            let x = v[k as usize];
                            put(k, if float { float_want(x) } else { Want::Is(x) });
                        }
                    } else {
                        for (k, pair) in v[..count as usize].chunks(2).enumerate() {
                            let half = |x: u32| if float { halves(f32::from_bits(x)) } else { [x & 0xffff; 2] };
                            let hi = pair.get(1).map_or([0; 2], |&x| half(x));
                            put(k as u32, Want::Halves(half(pair[0]), hi));
                        }
                    }
                }
                Op::TypedStore { d16, values } => {
                    let f = c.views[1];
                    let size = TYPED[f].1;
                    let mut sent = stored_values(f, values, lane);
                    // 16 bits of an integer, extended as the view's kind says.
                    if d16 && TYPED[f].4 == 4 {
                        sent = sent.map(|v| v & 0xffff);
                    } else if d16 && TYPED[f].4 == 5 {
                        sent = sent.map(|v| v as u16 as i16 as i32 as u32);
                    }
                    let element = typed_bytes(f, sent);
                    let at = ((i as u32 * ELEMENTS + lane) * size) as usize;
                    typed_writable[at..at + element.len()].copy_from_slice(&element);
                }
                Op::Scalar { count, offset } => {
                    for (k, w) in dwords(&m.constants, c.constants, u64::from(offset), count, c.bounds).into_iter().enumerate() {
                        put(k as u32, w);
                    }
                }
            }
        }
    }
    (out, writable, typed_writable)
}

pub(super) const LIT: u32 = 0xff;
pub(super) const NULL: u32 = 0x7d;

#[derive(Default)]
pub(super) struct Asm(pub Vec<u32>);

impl Asm {
    pub(super) fn vop2(&mut self, op: u32, dst: u32, src0: u32, literal: u32, v1: u32) {
        self.0.push(op << 25 | dst << 17 | v1 << 9 | src0);
        if src0 == LIT {
            self.0.push(literal);
        }
    }
    pub(super) fn v_mov(&mut self, dst: u32, src0: u32, literal: u32) {
        self.0.push(0x7E00_0200 | dst << 17 | src0);
        if src0 == LIT {
            self.0.push(literal);
        }
    }
    pub(super) fn v_const(&mut self, dst: u32, x: u32) {
        self.v_mov(dst, LIT, x);
    }
    pub(super) fn s_const(&mut self, dst: u32, x: u32) {
        self.0.extend([0xBE80_0300 | dst << 16 | LIT, x]);
    }
    /// `v[dst] = (v0 * mul) & mask`.
    fn lane(&mut self, dst: u32, at: At) {
        self.v_const(30, at.mul);
        self.vop2(0x0B, dst, 256, 0, 30); // v_mul_u32_u24 dst, v0, v30
        self.vop2(0x1B, dst, LIT, at.mask, dst); // v_and_b32
    }
    /// `v[dst] = v0 * mul + add`.
    fn lane_plus(&mut self, dst: u32, mul: u32, add: u32) {
        self.v_const(30, mul);
        self.vop2(0x0B, dst, 256, 0, 30);
        self.vop2(0x25, dst, LIT, add, dst); // v_add_nc_u32
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mubuf(&mut self, op: u32, data: u32, addr: u32, rsrc: u32, soffset: u32, offset: u32, offen: bool, idxen: bool, glc: bool) {
        assert!(offset < 4096);
        self.0.push(0xE000_0000 | op << 18 | u32::from(glc) << 14 | u32::from(idxen) << 13 | u32::from(offen) << 12 | offset);
        self.0.push(soffset << 24 | (rsrc / 4) << 16 | data << 8 | addr);
        self.wait();
    }
    fn mtbuf(&mut self, op: u32, format: u32, data: u32, addr: u32, rsrc: u32, offset: u32) {
        self.0.push(0xE800_0000 | format << 19 | (op & 7) << 16 | 1 << 12 | offset);
        self.0.push(128 << 24 | (op >> 3) << 21 | (rsrc / 4) << 16 | data << 8 | addr);
        self.wait();
    }
    pub(super) fn wait(&mut self) {
        self.0.extend([0xBF8C_3F70, 0xBBFD_0000]); // s_waitcnt vmcnt(0); s_waitcnt_vscnt null, 0
    }
    pub(super) fn s_load(&mut self, op: u32, dst: u32, base: u32, offset: u32) {
        self.0.extend([0xF400_0000 | op << 18 | dst << 6 | (base / 2), NULL << 25 | offset]);
    }
}

/// Descriptors: output, raw input, structured input, writable, constants.
const RESOURCES: usize = 8;
const DESC: [u32; RESOURCES] = [20, 24, 28, 32, 36, 52, 56, 60];
const OUT: u32 = DESC[0];
const RAW: u32 = DESC[1];
const STRUCTURED: u32 = DESC[2];
const WRITABLE: u32 = DESC[3];
const CONSTANTS: u32 = DESC[4];
const TYPED_DESC: [u32; 2] = [DESC[5], DESC[6]];
const SENT: u32 = DESC[7];

fn assemble(c: &Case, initial: &Memory) -> Vec<u32> {
    let mut a = Asm::default();
    for (k, &d) in DESC.iter().enumerate() {
        a.0.push(0xBE80_0300 | 40 << 16 | k as u32); // s_mov_b32 s40, s[k]
        a.0.push(0xBE80_0380 | 41 << 16); // s_mov_b32 s41, 0
        a.s_load(2, d, 40, 0);
    }
    a.0.push(0xBF8C_C07F); // s_waitcnt lgkmcnt(0)
    for (i, op) in c.ops.iter().enumerate() {
        let region = i as u32 * REGION;
        // Where the lane's results go.
        a.v_const(30, LANE_OUT);
        a.vop2(0x0B, 10, 256, 0, 30);
        let store_out = |a: &mut Asm, count: u32| {
            let op = [0x1C, 0x1D, 0x1F, 0x1E][count as usize - 1];
            a.mubuf(op, 4, 10, OUT, 128, i as u32 * SLOT, true, false, false);
        };
        match *op {
            Op::Load { count, at, soffset, imm } => {
                a.lane(8, at);
                let op = [0x0C, 0x0D, 0x0F, 0x0E][count as usize - 1];
                let so = match soffset {
                    0..=64 => 128 + soffset,
                    _ => {
                        a.s_const(42, soffset);
                        42
                    }
                };
                a.mubuf(op, 4, 8, RAW, so, imm, true, false, false);
                store_out(&mut a, count);
            }
            Op::LoadIndexed { count, index, byte, imm } => {
                a.lane(8, index);
                if let Some(b) = byte {
                    a.lane(9, b);
                }
                let op = [0x0C, 0x0D, 0x0F, 0x0E][count as usize - 1];
                a.mubuf(op, 4, 8, STRUCTURED, 128, imm, byte.is_some(), true, false);
                store_out(&mut a, count);
            }
            Op::LoadSmall { width, signed, at, imm } => {
                a.lane(8, at);
                let op = 0x08 + u32::from(signed) + 2 * u32::from(width == 16);
                a.mubuf(op, 4, 8, RAW, 128, imm, true, false, false);
                store_out(&mut a, 1);
            }
            Op::LoadFormat { count, format, d16, at, imm } => {
                a.lane(8, at);
                a.mtbuf(count - 1 + 8 * u32::from(d16), format, 4, 8, RAW, imm);
                store_out(&mut a, if d16 { count.div_ceil(2) } else { count });
            }
            Op::Store { count, imm, values } => {
                a.lane_plus(8, 16, region);
                for k in 0..count {
                    a.v_const(4 + k, values[k as usize]);
                    a.vop2(0x25, 4 + k, 256, 0, 4 + k); // + lane
                }
                let op = [0x1C, 0x1D, 0x1F, 0x1E][count as usize - 1];
                a.mubuf(op, 4, 8, WRITABLE, 128, imm, true, false, false);
            }
            Op::StoreSmall { width, imm, value } => {
                a.lane_plus(8, width / 8, region);
                a.v_const(4, value);
                a.vop2(0x25, 4, 256, 0, 4);
                a.mubuf(if width == 8 { 0x18 } else { 0x1A }, 4, 8, WRITABLE, 128, imm, true, false, false);
            }
            Op::Atomic { op, glc, shared, imm, value, compare, hit } => {
                a.lane_plus(8, if shared { 0 } else { 4 }, region);
                a.v_const(4, value);
                a.vop2(0x25, 4, 256, 0, 4);
                if matches!(op, Atomic::CmpSwap) {
                    if hit && !shared {
                        // The value there at the start, per lane, from a copy in code.
                        a.mubuf(0x0C, 5, 8, WRITABLE, 128, imm, true, false, false);
                    } else {
                        let at = region + imm;
                        a.v_const(5, if hit { word(&initial.writable, at) } else { compare });
                    }
                }
                let code = match op {
                    Atomic::Swap => 0x30,
                    Atomic::CmpSwap => 0x31,
                    Atomic::Add => 0x32,
                    Atomic::Smin => 0x35,
                    Atomic::Umin => 0x36,
                    Atomic::Smax => 0x37,
                    Atomic::Umax => 0x38,
                    Atomic::And => 0x39,
                    Atomic::Or => 0x3A,
                    Atomic::Xor => 0x3B,
                };
                a.mubuf(code, 4, 8, WRITABLE, 128, imm, true, false, glc);
                store_out(&mut a, 1);
            }
            Op::Typed { writable, count, d16, index } => {
                let first = if writable { i as u32 * ELEMENTS } else { 0 };
                a.lane(8, index);
                a.vop2(0x25, 8, LIT, first, 8);
                let op = count - 1 + 0x80 * u32::from(d16);
                a.mubuf(op, 4, 8, TYPED_DESC[usize::from(writable)], 128, 0, false, true, false);
                store_out(&mut a, if d16 { count.div_ceil(2) } else { count });
            }
            Op::HeapLoad { count, structured, index, imm } => {
                // s40 = the heap's address (the user data past the tables).
                a.0.push(0xBE80_0300 | 40 << 16 | RESOURCES as u32);
                a.0.push(0xBE80_0380 | 41 << 16);
                // Slot k is heap entry k + 1: 32 bytes a descriptor.
                a.s_load(2, 64, 40, (u32::from(structured) + 2) * 32);
                a.0.push(0xBF8C_C07F);
                a.lane(8, index);
                let op = [0x0C, 0x0D, 0x0F, 0x0E][count as usize - 1];
                if structured {
                    a.mubuf(op, 4, 8, 64, 128, imm, false, true, false);
                } else {
                    a.vop2(0x1A, 8, 128 + 2, 0, 8); // v_lshlrev_b32 v8, 2, v8
                    a.mubuf(op, 4, 8, 64, 128, imm, true, false, false);
                }
                store_out(&mut a, count);
            }
            Op::TypedStore { d16, .. } => {
                a.lane_plus(8, 1, i as u32 * ELEMENTS);
                // The data, each lane's own, from the input the case holds for
                // this instruction.
                a.lane_plus(9, 16, i as u32 * LANES * 16);
                a.mubuf(0x0E, 4, 9, SENT, 128, 0, true, false, false);
                a.mubuf(0x07 + 0x80 * u32::from(d16), 4, 8, TYPED_DESC[1], 128, 0, false, true, false);
            }
            Op::Scalar { count, offset } => {
                let op = match count {
                    1 => 8,
                    2 => 9,
                    _ => 10,
                };
                a.s_load(op, 44, CONSTANTS, offset);
                a.0.push(0xBF8C_C07F);
                for k in 0..count {
                    a.v_mov(4 + k, 44 + k, 0);
                }
                store_out(&mut a, count);
            }
        }
    }
    a.0.push(0xBF81_0000);
    a.0
}

fn generate(seed: u64) -> Case {
    let mut r = Rng(seed);
    let bounds = r.below(2) == 0;
    let raw = 1024 + 4 * r.below(300);
    let stride = r.pick(&[4, 8, 12, 16, 20, 32, 48, 64]);
    let records = 70 + r.below(40);
    let constants = 16 * (1 + r.below(30));
    let views = [r.below(TYPED.len() as u32) as usize, r.below(TYPED.len() as u32) as usize];
    let mut c = Case { raw, stride, records, constants, bounds, views, ops: Vec::new(), seed };
    for _ in 0..OPS {
        let op = random_op(&mut r, &c);
        c.ops.push(op);
    }
    c
}

fn random_op(r: &mut Rng, c: &Case) -> Op {
    let count = 1 + r.below(4);
    match r.below(11) {
        10 => {
            let structured = r.below(2) == 0;
            if structured {
                let count = count.min(c.stride / 4);
                let imm = 4 * r.below((c.stride - 4 * count) / 4 + 1);
                Op::HeapLoad { count, structured, index: At { mul: r.below(7), mask: 63 }, imm }
            } else {
                Op::HeapLoad { count, structured, index: At { mul: r.below(7), mask: 127 }, imm: 4 * r.below(60) }
            }
        }
        8 => {
            let writable = r.below(2) == 0;
            let index = At { mul: r.below(9), mask: 255 };
            Op::Typed { writable, count, d16: r.below(3) == 0, index }
        }
        9 => Op::TypedStore { d16: r.below(3) == 0, values: [r.edge(), r.edge(), r.edge(), r.edge()] },
        0 => {
            let at = At { mul: 4 * r.below(40), mask: 0x1fc | r.pick(&[0, 0x600]) };
            let any = r.below(200);
            let (soffset, imm) = (4 * r.pick(&[0, 1, 16, 30, any]), 4 * r.below(200));
            if c.bounds {
                // Near and past the end.
                let end = (c.raw - 4 * r.below(8)).min(4092);
                let imm = r.pick(&[imm, end]);
                Op::Load { count, at: At { mul: 4 * r.below(3), mask: at.mask }, soffset, imm }
            } else {
                let reach = soffset + imm + 4 * count;
                let mask = (c.raw.saturating_sub(reach).next_power_of_two() / 2).saturating_sub(1) & !3;
                if reach > c.raw {
                    return Op::Load { count, at: At { mul: 0, mask: 0 }, soffset: 0, imm: 0 };
                }
                Op::Load { count, at: At { mul: at.mul, mask }, soffset, imm }
            }
        }
        1 => {
            let dwords = c.stride / 4;
            let count = count.min(dwords);
            let spare = c.stride - 4 * count;
            let byte = (r.below(2) == 0).then(|| At { mul: 4 * r.below(9), mask: ((spare / 2 + 1).next_power_of_two() / 2).saturating_sub(1) & !3 });
            let imm = 4 * r.below((spare - byte.map_or(0, |b| b.mask)) / 4 + 1);
            let index = if c.bounds && r.below(3) == 0 {
                At { mul: 1, mask: u32::MAX }
            } else {
                At { mul: r.below(7), mask: 63 }
            };
            let index = if c.bounds && index.mask == u32::MAX {
                // Lanes around the last record.
                At { mul: c.records / 32, mask: u32::MAX }
            } else {
                index
            };
            Op::LoadIndexed { count, index, byte, imm }
        }
        2 => {
            let width = r.pick(&[8, 16]);
            let low = if width == 8 { 0 } else { 1 };
            let at = At { mul: r.below(23), mask: 0x1ff & !low };
            let imm = (r.below(c.raw - 516)) & !low;
            Op::LoadSmall { width, signed: r.below(2) == 0, at, imm }
        }
        3 | 4 => {
            let format = 1 + r.below(FORMATS);
            let size = format_of(format).0.iter().sum::<u32>() / 8;
            let align = size.min(4);
            let at = At { mul: size * r.below(5), mask: 0x1ff & !(align - 1) };
            let imm = (r.below(c.raw - 512 - 16)) & !(align - 1);
            Op::LoadFormat { count, format, d16: r.below(3) == 0, at, imm }
        }
        5 => {
            if r.below(3) == 0 {
                let width = r.pick(&[8, 16]);
                Op::StoreSmall { width, imm: r.below(100) * 4 + if width == 8 { r.below(4) } else { 2 * r.below(2) }, value: r.edge() }
            } else {
                Op::Store { count, imm: 0, values: [r.edge(), r.edge(), r.edge(), r.edge()] }
            }
        }
        6 => {
            use Atomic::*;
            let op = r.pick(&[Swap, CmpSwap, Add, Smin, Umin, Smax, Umax, And, Or, Xor]);
            let shared = r.below(3) == 0 && !matches!(op, Swap | CmpSwap);
            let hit = r.below(2) == 0;
            let value = r.edge();
            Op::Atomic { op, glc: r.below(2) == 0, shared, imm: 4 * r.below(64), value, compare: r.edge(), hit }
        }
        _ => {
            let count = r.pick(&[1, 2, 4]);
            let last = c.constants - 4 * count;
            let offset = if c.bounds && r.below(3) == 0 { c.constants - 4 * r.below(3).min(c.constants / 4) } else { 4 * r.below(last / 4 + 1) };
            // The console aligns a scalar load's address to its size's dwords
            // only to 4 bytes.
            Op::Scalar { count, offset }
        }
    }
}

/// The case as the runner reads it, and where the descriptors' user data is.
fn build(c: &Case) -> Result<Vec<u8>, String> {
    let m = memory(c);
    let code = assemble(c, &m);
    let range = |kind, slot, stride| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride,
        dwords: 4,
        user_data: slot,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: (0..=RESOURCES as u8)
            .map(|slot| RootParam {
                root: if usize::from(slot) == RESOURCES { RootType::ResourceHeap } else { RootType::Table },
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: slot,
                slot,
            })
            .collect(),
        used: vec![
            range(ResourceType::Uav, 0, 0),
            range(ResourceType::Srv, 1, 0),
            range(ResourceType::Srv, 2, c.stride),
            range(ResourceType::Uav, 3, 0),
            range(ResourceType::Cbv, 4, 0),
            range(ResourceType::Srv, 5, 0),
            range(ResourceType::Uav, 6, 0),
            range(ResourceType::Srv, 7, 0),
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: (RESOURCES as u32 + 1) << 1, threads: [LANES, 1, 1] }),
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
        mac: lower::Mac { native_metal: true, air_direct: true, air_bounds_check: c.bounds, ..Default::default() },
        host_wave32: false,
        view_marks: false,
    })
    .map_err(|e| format!("lower: {e}"))?;
    let hair = super::air::extract_hair_part(&lowered.dxil).ok_or("no AIR")?;
    let head = |k: usize| u32::from_le_bytes(hair[k..k + 4].try_into().unwrap()) as usize;
    let metallib = &hair[16 + head(4) + head(8)..];
    let strides = lowered.root_srvs == [super::VIEW_STRIDES];
    if !lowered.root_cbvs.is_empty() || !(strides || lowered.root_srvs.is_empty()) || !lowered.root_uavs.is_empty() || lowered.memory {
        return Err(format!("unexpected root views {:?} {:?}", lowered.root_srvs, lowered.root_uavs));
    }
    // Slot k's descriptor is heap entry k + 1.
    let mut top = [0u32; 16];
    for u in &lowered.user_data {
        top[u.index as usize] = if usize::from(u.slot) == RESOURCES { 0 } else { (u32::from(u.slot) + 1) * 32 };
    }
    let out = vec![POISON; (LANES * LANE_OUT / 4) as usize];
    let out: Vec<u8> = out.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut sent = vec![0u8; OPS * LANES as usize * 16];
    for (i, op) in c.ops.iter().enumerate() {
        if let Op::TypedStore { d16, values } = *op {
            for lane in 0..LANES {
                let v = stored_values(c.views[1], values, lane);
                let words = if d16 {
                    let float = !matches!(TYPED[c.views[1]].4, 4 | 5);
                    let h = v.map(|x| if float { halves(f32::from_bits(x))[0] } else { x & 0xffff });
                    [h[0] | h[1] << 16, h[2] | h[3] << 16, 0, 0]
                } else {
                    v
                };
                let at = (i * LANES as usize + lane as usize) * 16;
                sent[at..at + 16].copy_from_slice(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
            }
        }
    }
    let buffers: [(u32, &[u8]); RESOURCES] = [
        (LANES * LANE_OUT, &out),
        (c.raw, &m.raw),
        (c.stride * c.records, &m.structured),
        (m.writable.len() as u32, &m.writable),
        (c.constants, &m.constants),
        (m.typed.len() as u32, &m.typed),
        (m.typed_writable.len() as u32, &m.typed_writable),
        (sent.len() as u32, &sent),
    ];
    let mut file = Vec::new();
    // The view-stride table's address goes after the user data, in 8s.
    // (The heap's own base is no user data: the translation takes it as 0.)
    let dwords = lowered.user_data.iter().map(|u| u.index + 1).max().unwrap_or(0);
    let strides_at = if strides { dwords.next_multiple_of(4) * 4 } else { 0 };
    let mut table = [0u32; 16];
    // (A slot with a buffer view holds its stride; the raw one any but 0.)
    table[2] = 4;
    table[3] = c.stride;
    for (slot, f) in [(5, c.views[0]), (6, c.views[1])] {
        let (_, size, _, _, kind) = TYPED[f];
        table[slot + 1] = size
            | if matches!(kind, 4 | 5) { super::VIEW_INTEGER } else { 0 }
            | if kind == 5 { super::VIEW_SIGNED } else { 0 };
    }
    for v in [0x5a5a_0001u32, metallib.len() as u32, 64, RESOURCES as u32, 1, strides_at, TYPED[c.views[0]].0, TYPED[c.views[1]].0] {
        file.extend(v.to_le_bytes());
    }
    file.extend_from_slice(metallib);
    file.extend(top.iter().flat_map(|w| w.to_le_bytes()));
    file.extend(table.iter().flat_map(|w| w.to_le_bytes()));
    for (k, (view, data)) in buffers.into_iter().enumerate() {
        for v in [k as u32 + 1, view, data.len() as u32] {
            file.extend(v.to_le_bytes());
        }
        file.extend_from_slice(data);
    }
    Ok(file)
}

/// Where the output of case `c` differs from the reference.
fn differences(c: &Case, got: &[u8]) -> Vec<String> {
    let m = memory(c);
    let (out, writable, typed_writable) = reference(c, &m);
    let mut found = Vec::new();
    let mut seen = BTreeSet::new();
    for (i, w) in out.iter().enumerate() {
        let g = word(got, 4 * i as u32);
        if !w.takes(g) {
            let (lane, op, k) = (i as u32 * 4 / LANE_OUT, (i as u32 * 4 % LANE_OUT) / SLOT, (i as u32 * 4 % SLOT) / 4);
            if seen.insert(op) {
                found.push(format!("op {op} {:?} lane {lane} dword {k}: got {g:#010x}, want {w:x?}", c.ops.get(op as usize)));
            }
        }
    }
    // The buffers follow each other in the order of their slots.
    let at = (LANES * LANE_OUT) as usize + m.raw.len() + m.structured.len();
    for (i, w) in writable.iter().enumerate() {
        let g = word(got, (at + 4 * i) as u32);
        let op = 4 * i as u32 / REGION;
        if !w.takes(g) && seen.insert(1000 + op) {
            found.push(format!("written by op {op} {:?} byte {}: got {g:#010x}, want {w:x?}", c.ops.get(op as usize), 4 * i as u32 % REGION));
        }
    }
    let typed_at = at + m.writable.len() + m.constants.len() + m.typed.len();
    let got_typed = &got[typed_at..typed_at + typed_writable.len()];
    if let Some(k) = (0..typed_writable.len()).find(|&k| got_typed[k] != typed_writable[k]) {
        let op = k as u32 / (ELEMENTS * TYPED[c.views[1]].1);
        found.push(format!(
            "typed view written by op {op} {:?} (format {:?}) byte {k}: got {:#04x}, want {:#04x}",
            c.ops.get(op as usize),
            TYPED[c.views[1]],
            got_typed[k],
            typed_writable[k]
        ));
    }
    found
}

/// The host side, in Objective-C.
const RUNNER: &str = r##"// Runs the cases memory_fuzz_tests.rs wrote: one translated kernel each, over
// the heaps and buffers the case names, and writes the buffers back.
// Case file (little endian u32 unless said): magic, metallib bytes, top-level
// argument bytes, buffers, groups; metallib; top-level bytes; per buffer:
// heap entry index, bytes the entry gives, bytes allocated; contents.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d || ![d supportsFamily:MTLGPUFamilyApple7]) { puts("SKIP"); return 0; }
        id<MTLCommandQueue> q = [d newCommandQueue];
        for (int k = 1; k < argc; k++) {
            @autoreleasepool {
                NSData *f = [NSData dataWithContentsOfFile:@(argv[k])];
                const uint8_t *p = f.bytes;
                uint32_t h[8];
                memcpy(h, p, sizeof h);
                p += sizeof h;
                NSError *e = nil;
                dispatch_data_t data = dispatch_data_create(p, h[1], NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
                p += h[1];
                id<MTLLibrary> lib = [d newLibraryWithData:data error:&e];
                id<MTLFunction> fn = [lib newFunctionWithName:@"main"];
                id<MTLComputePipelineState> pso = fn ? [d newComputePipelineStateWithFunction:fn error:&e] : nil;
                if (!pso) { printf("FAIL pipeline %s %s\n", argv[k], e.localizedDescription.UTF8String ?: "no function"); continue; }
                id<MTLBuffer> top = [d newBufferWithLength:h[2] + 64 options:MTLResourceStorageModeShared];
                memcpy(top.contents, p, h[2]);
                p += h[2];
                id<MTLBuffer> strides = [d newBufferWithBytes:p length:64 options:MTLResourceStorageModeShared];
                p += 64;
                if (h[5]) {
                    uint64_t at = strides.gpuAddress;
                    memcpy((uint8_t *)top.contents + h[5], &at, 8);
                }
                id<MTLBuffer> heap = [d newBufferWithLength:(32 << 20) + 4096 options:MTLResourceStorageModeShared];
                NSMutableArray<id<MTLTexture>> *views = [NSMutableArray array];
                NSMutableArray<id<MTLBuffer>> *bufs = [NSMutableArray array];
                for (uint32_t i = 0; i < h[3]; i++) {
                    uint32_t m[3];
                    memcpy(m, p, sizeof m);
                    p += sizeof m;
                    id<MTLBuffer> b = [d newBufferWithBytes:p length:m[2] options:MTLResourceStorageModeShared];
                    p += m[2];
                    uint64_t entry[2] = { b.gpuAddress, m[1] };
                    memcpy((uint8_t *)heap.contents + 16 * m[0], entry, sizeof entry);
                    [bufs addObject:b];
                    if (i == 5 || i == 6) {
                        MTLPixelFormat format = (MTLPixelFormat)h[i + 1];
                        MTLTextureUsage usage = i == 6 ? MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite : MTLTextureUsageShaderRead;
                        uint32_t texel;
                        switch ((int)format) {
                            case 125: case 123: case 124: texel = 16; break;
                            case 115: case 113: case 114: texel = 8; break;
                            case 25: case 23: texel = 2; break;
                            case 10: case 13: texel = 1; break;
                            default: texel = 4;
                        }
                        MTLTextureDescriptor *td = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:format width:m[1] / texel
                                                                   resourceOptions:MTLResourceStorageModeShared usage:usage];
                        id<MTLTexture> t = [b newTextureWithDescriptor:td offset:0 bytesPerRow:m[1] / texel * texel];
                        MTLResourceID rid = t.gpuResourceID;
                        memcpy((uint8_t *)heap.contents + (32 << 20) + 16 * m[0], &rid, 8);
                        [views addObject:t];
                    }
                }
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:pso];
                [ce setBuffer:heap offset:0 atIndex:0];
                [ce setBuffer:heap offset:0 atIndex:1];
                [ce setBuffer:top offset:0 atIndex:2];
                for (id<MTLBuffer> b in bufs) [ce useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                for (id<MTLTexture> t in views) [ce useResource:t usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                [ce useResource:strides usage:MTLResourceUsageRead];
                [ce dispatchThreadgroups:MTLSizeMake(h[4], 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [ce endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    printf("FAIL gpu %s %s\n", argv[k], cb.error.localizedDescription.UTF8String ?: "?");
                    return 1;
                }
                NSMutableData *out = [NSMutableData data];
                for (id<MTLBuffer> b in bufs) [out appendBytes:b.contents length:b.length];
                [out writeToFile:[@(argv[k]) stringByAppendingString:@".out"] atomically:NO];
            }
        }
    }
    return 0;
}
"##;

/// Builds the runner once; `None` where the Mac cannot run it.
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

/// Runs `cases` on the GPU: each one's differences.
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
        for line in errors.lines().filter(|l| !l.contains("Metal API Validation Enabled") && !l.contains("Metal GPU Validation Enabled")) {
            eprintln!("runner: {line}");
        }
        if said.starts_with("SKIP") {
            eprintln!("memory fuzz: no Apple GPU here, NOT CHECKED");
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

/// `c` with as few instructions as still fail.
fn minimise(dir: &Path, exe: &Path, c: &Case) -> (Case, Vec<String>) {
    let mut c = c.clone();
    // An instruction's regions follow its place, so others become no-ops
    // (a one-dword scalar load) rather than leave.
    let idle = Op::Scalar { count: 1, offset: 0 };
    let mut said = run(dir, exe, std::slice::from_ref(&c)).remove(0);
    for i in 0..c.ops.len() {
        let mut less = c.clone();
        less.ops[i] = idle.clone();
        let d = run(dir, exe, std::slice::from_ref(&less)).remove(0);
        if !d.is_empty() {
            (c, said) = (less, d);
        }
    }
    (c, said)
}

#[test]
fn made_up_memory_programs_run_as_the_reference_does() {
    let seeds = match std::env::var("HAYT_FUZZ_SEEDS") {
        Ok(s) => {
            let (a, b) = s.split_once("..").expect("a..b");
            a.parse::<u64>().unwrap()..b.parse::<u64>().unwrap()
        }
        Err(_) => 0..40,
    };
    let dir = std::env::temp_dir().join(format!("hayt-memory-fuzz-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let Some(exe) = runner(&dir) else {
        eprintln!("memory fuzz: no clang, NOT CHECKED");
        return;
    };
    let cases: Vec<Case> = seeds.map(generate).collect();
    let mut failed = Vec::new();
    for chunk in cases.chunks(100) {
        for (c, d) in chunk.iter().zip(run(&dir, &exe, chunk)) {
            if !d.is_empty() && failed.len() < 8 {
                failed.push((c.clone(), d));
            }
        }
    }
    let report: Vec<String> = failed
        .iter()
        .map(|(c, first)| {
            let (less, said) = minimise(&dir, &exe, c);
            let kept: Vec<_> = less.ops.iter().enumerate().filter(|(_, o)| !matches!(o, Op::Scalar { count: 1, offset: 0 })).collect();
            format!(
                "seed {} (raw {}, stride {} x {}, constants {}, bounds {}):\n  {}\n  kept {kept:?}\n  {}",
                c.seed, c.raw, c.stride, c.records, c.constants, c.bounds,
                first.join("\n  "),
                said.join("\n  ")
            )
        })
        .collect();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(report.is_empty(), "{} cases differ\n{}", report.len(), report.join("\n"));
}
