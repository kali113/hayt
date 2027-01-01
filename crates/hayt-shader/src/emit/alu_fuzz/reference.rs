//! A CPU reference for the fuzzer's programs, written from AMD's RDNA2 ISA
//! document. It runs the generator's tree (not the encoded words, and with
//! none of the translator's decoder), one wave at a time.
//!
//! Denormals: 32-bit float arithmetic flushes them (in and out), 16- and
//! 64-bit keep them; round to nearest even; clamp turns NaN into 0.
//!
//! Every value carries how far it can be compared: exactly, "a NaN of any
//! payload", or not at all (a NaN's bits read as an integer, and what the
//! product's options leave open: the order of signed zeros and denormals in
//! minimum and maximum, `0 * inf` in the legacy multiply).

use super::{EXEC_LO, Inst, Node, SCC_SRC, Src, Ty, VCC_LO};

pub const EXACT: u8 = 0;
pub const NAN: u8 = 1;
pub const OPEN: u8 = 2;

pub struct Wave {
    pub wave64: bool,
    /// Lanes that exist.
    pub lanes: u32,
    pub s: [u32; 128],
    pub st: [bool; 128],
    pub v: Vec<[u32; 64]>,
    pub vt: Vec<[u8; 64]>,
    pub scc: bool,
    pub scct: bool,
    /// A branch was taken on a value that cannot be compared.
    pub lost: bool,
    /// What the product leaves open (`fast_minmax`, `fast_legacy_mul`).
    pub loose: bool,
}

pub fn ftz(x: f32) -> f32 {
    if x.is_subnormal() { f32::from_bits(x.to_bits() & 0x8000_0000) } else { x }
}

fn f(x: u64) -> f32 {
    ftz(f32::from_bits(x as u32))
}

fn fo(x: f32) -> u64 {
    u64::from(ftz(x).to_bits())
}

pub fn h2d(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from(h >> 10 & 31);
    let man = f64::from(h & 0x3FF);
    sign * match exp {
        0 => man * 2f64.powi(-24),
        31 if man == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (1024.0 + man) * 2f64.powi(exp - 25),
    }
}

/// `x` as binary16, rounded to nearest even (or toward zero).
pub fn d2h_round(x: f64, toward_zero: bool) -> u16 {
    if x.is_nan() {
        return 0x7E00;
    }
    let sign = if x.is_sign_negative() { 0x8000u16 } else { 0 };
    let a = x.abs();
    if a.is_infinite() {
        return sign | 0x7C00;
    }
    // The spacing of binary16 values around `a`.
    let mut e = if a < 2f64.powi(-14) { -14 } else { ((a.to_bits() >> 52) as i32) - 1023 };
    if e > 15 {
        return sign | if toward_zero { 0x7BFF } else { 0x7C00 };
    }
    let q = a / 2f64.powi(e - 10);
    let mut n = q.floor();
    let rest = q - n;
    if !toward_zero && (rest > 0.5 || rest == 0.5 && (n as u64) & 1 == 1) {
        n += 1.0;
    }
    let mut n = n as u32;
    if n >= 2048 {
        n >>= 1;
        e += 1;
    }
    if n < 1024 {
        return sign | n as u16;
    }
    if e > 15 {
        return sign | 0x7C00;
    }
    sign | ((e + 15) as u16) << 10 | (n & 0x3FF) as u16
}

pub fn d2h(x: f64) -> u16 {
    d2h_round(x, false)
}

/// `a * b + c` of binary16 values with one rounding.
fn fma16(a: f64, b: f64, c: f64) -> u16 {
    let p = a * b;
    let mut s = p + c;
    if s.is_finite() {
        // Round to odd, then to nearest.
        let bb = s - p;
        let err = (p - (s - bb)) + (c - bb);
        if err != 0.0 && s.to_bits() & 1 == 0 {
            let up = (err > 0.0) == (s > 0.0);
            s = f64::from_bits(if up { s.to_bits() + 1 } else { s.to_bits() - 1 });
        }
    }
    d2h(s)
}

fn clampf(x: f64) -> f64 {
    if x.is_nan() || x <= 0.0 { 0.0 } else if x >= 1.0 { 1.0 } else { x }
}

fn class_mask(neg: bool, nan: bool, quiet: bool, inf: bool, zero: bool, denorm: bool) -> u32 {
    let bit = if nan {
        u32::from(quiet)
    } else if inf {
        if neg { 2 } else { 9 }
    } else if zero {
        if neg { 5 } else { 6 }
    } else if denorm {
        if neg { 4 } else { 7 }
    } else if neg {
        3
    } else {
        8
    };
    1 << bit
}

fn fcmp(op: &str, a: f64, b: f64) -> bool {
    let un = a.is_nan() || b.is_nan();
    match op {
        "f" => false,
        "t" | "tru" => true,
        "lt" => a < b,
        "eq" => a == b,
        "le" => a <= b,
        "gt" => a > b,
        "lg" => !un && a != b,
        "ge" => a >= b,
        "o" => !un,
        "u" => un,
        "nge" => un || a < b,
        "nlg" => un || a == b,
        "ngt" => un || a <= b,
        "nle" => un || a > b,
        "neq" => un || a != b,
        "nlt" => un || a >= b,
        _ => panic!("float compare {op}"),
    }
}

fn icmp<T: Ord>(op: &str, a: T, b: T) -> bool {
    match op {
        "f" => false,
        "t" => true,
        "lt" => a < b,
        "eq" => a == b,
        "le" => a <= b,
        "gt" => a > b,
        "ne" | "lg" => a != b,
        "ge" => a >= b,
        _ => panic!("integer compare {op}"),
    }
}

/// `v_cmp_<op>_<type>` of two sources.
fn compare(name: &str, a: u64, b: u64) -> bool {
    let rest = name.strip_prefix("v_cmpx_").or_else(|| name.strip_prefix("v_cmp_")).unwrap();
    let (op, ty) = rest.rsplit_once('_').unwrap();
    if op == "class" {
        let (neg, nan, quiet, inf, zero, denorm) = match ty {
            "f32" => {
                let x = f32::from_bits(a as u32);
                (x.is_sign_negative(), x.is_nan(), a & 0x40_0000 != 0, x.is_infinite(), x == 0.0, x.is_subnormal())
            }
            "f16" => {
                let x = h2d(a as u16);
                let d = a & 0x7C00 == 0 && a & 0x3FF != 0;
                (a & 0x8000 != 0, x.is_nan(), a & 0x200 != 0, x.is_infinite(), x == 0.0, d)
            }
            _ => {
                let x = f64::from_bits(a);
                (x.is_sign_negative(), x.is_nan(), a & (1 << 51) != 0, x.is_infinite(), x == 0.0, x.is_subnormal())
            }
        };
        return class_mask(neg, nan, quiet, inf, zero, denorm) & b as u32 != 0;
    }
    match ty {
        "i32" => icmp(op, a as i32, b as i32),
        "u32" => icmp(op, a as u32, b as u32),
        "i16" => icmp(op, a as i16, b as i16),
        "u16" => icmp(op, a as u16, b as u16),
        "i64" => icmp(op, a as i64, b as i64),
        "u64" => icmp(op, a, b),
        "f32" => fcmp(op, f64::from(f(a)), f64::from(f(b))),
        "f16" => fcmp(op, h2d(a as u16), h2d(b as u16)),
        "f64" => fcmp(op, f64::from_bits(a), f64::from_bits(b)),
        _ => panic!("compare type {ty}"),
    }
}

fn med<T: Ord + Copy>(a: T, b: T, c: T) -> T {
    a.min(b).max(a.max(b).min(c))
}

fn sext24(x: u64) -> i64 {
    i64::from((x as u32 as i32) << 8 >> 8)
}

fn bfe(x: u64, off: u32, width: u32, signed: bool, bits: u32) -> u64 {
    if width == 0 {
        return 0;
    }
    let x = if bits == 32 { u64::from(x as u32) } else { x };
    let up = 64 - bits;
    let shifted = if off + width < bits {
        let l = x << (64 - off - width);
        if signed { ((l as i64) >> (64 - width)) as u64 } else { l >> (64 - width) }
    } else if signed {
        (((x << up) as i64) >> (up + off)) as u64
    } else {
        x >> off
    };
    if bits == 32 { u64::from(shifted as u32) } else { shifted }
}

fn bytes(a: u64) -> [u8; 4] {
    (a as u32).to_le_bytes()
}

/// A scalar operation: the result and SCC (`None`: SCC unchanged).
fn salu(name: &str, a: u64, b: u64, scc: bool) -> (u64, Option<bool>) {
    let (x, y) = (a as u32, b as u32);
    let (ix, iy) = (x as i32, y as i32);
    let r32 = |r: u32| u64::from(r);
    let nz = |r: u64| (r, Some(r != 0));
    match name {
        "s_add_u32" => (r32(x.wrapping_add(y)), Some(x.checked_add(y).is_none())),
        "s_sub_u32" => (r32(x.wrapping_sub(y)), Some(y > x)),
        "s_add_i32" => (r32(ix.wrapping_add(iy) as u32), Some(ix.checked_add(iy).is_none())),
        "s_sub_i32" => (r32(ix.wrapping_sub(iy) as u32), Some(ix.checked_sub(iy).is_none())),
        "s_addc_u32" => {
            let r = u64::from(x) + u64::from(y) + u64::from(scc);
            (r32(r as u32), Some(r >> 32 != 0))
        }
        "s_subb_u32" => {
            let r = x.wrapping_sub(y).wrapping_sub(u32::from(scc));
            (r32(r), Some(u64::from(y) + u64::from(scc) > u64::from(x)))
        }
        "s_min_i32" => (r32(ix.min(iy) as u32), Some(ix < iy)),
        "s_min_u32" => (r32(x.min(y)), Some(x < y)),
        "s_max_i32" => (r32(ix.max(iy) as u32), Some(ix > iy)),
        "s_max_u32" => (r32(x.max(y)), Some(x > y)),
        "s_cselect_b32" => (r32(if scc { x } else { y }), None),
        "s_cselect_b64" => (if scc { a } else { b }, None),
        "s_and_b32" => nz(r32(x & y)),
        "s_and_b64" => nz(a & b),
        "s_or_b32" => nz(r32(x | y)),
        "s_or_b64" => nz(a | b),
        "s_xor_b32" => nz(r32(x ^ y)),
        "s_xor_b64" => nz(a ^ b),
        "s_andn2_b32" => nz(r32(x & !y)),
        "s_andn2_b64" => nz(a & !b),
        "s_orn2_b32" => nz(r32(x | !y)),
        "s_orn2_b64" => nz(a | !b),
        "s_nand_b32" => nz(r32(!(x & y))),
        "s_nand_b64" => nz(!(a & b)),
        "s_nor_b32" => nz(r32(!(x | y))),
        "s_nor_b64" => nz(!(a | b)),
        "s_xnor_b32" => nz(r32(!(x ^ y))),
        "s_xnor_b64" => nz(!(a ^ b)),
        "s_lshl_b32" => nz(r32(x << (y & 31))),
        "s_lshl_b64" => nz(a << (y & 63)),
        "s_lshr_b32" => nz(r32(x >> (y & 31))),
        "s_lshr_b64" => nz(a >> (y & 63)),
        "s_ashr_i32" => nz(r32((ix >> (y & 31)) as u32)),
        "s_ashr_i64" => nz(((a as i64) >> (y & 63)) as u64),
        "s_bfm_b32" => (r32(((1u32 << (x & 31)) - 1) << (y & 31)), None),
        "s_bfm_b64" => (((1u64 << (x & 63)) - 1) << (y & 63), None),
        "s_mul_i32" => (r32(x.wrapping_mul(y)), None),
        "s_bfe_u32" => nz(bfe(a, y & 31, y >> 16 & 127, false, 32)),
        "s_bfe_i32" => nz(bfe(a, y & 31, y >> 16 & 127, true, 32)),
        "s_bfe_u64" => nz(bfe(a, y & 63, y >> 16 & 127, false, 64)),
        "s_bfe_i64" => nz(bfe(a, y & 63, y >> 16 & 127, true, 64)),
        "s_absdiff_i32" => nz(r32(ix.wrapping_sub(iy).wrapping_abs() as u32)),
        "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
            let n = u32::from(name.as_bytes()[6] - b'0');
            let r = (u64::from(x) << n) + u64::from(y);
            (r32(r as u32), Some(r >> 32 != 0))
        }
        "s_pack_ll_b32_b16" => (r32(x & 0xFFFF | y << 16), None),
        "s_pack_lh_b32_b16" => (r32(x & 0xFFFF | y & 0xFFFF_0000), None),
        "s_pack_hh_b32_b16" => (r32(x >> 16 | y & 0xFFFF_0000), None),
        "s_mul_hi_u32" => (r32((u64::from(x) * u64::from(y) >> 32) as u32), None),
        "s_mul_hi_i32" => (r32((i64::from(ix) * i64::from(iy) >> 32) as u32), None),
        // One source.
        "s_mov_b32" => (r32(x), None),
        "s_mov_b64" => (a, None),
        "s_cmov_b32" => (if scc { r32(x) } else { b }, None),
        "s_cmov_b64" => (if scc { a } else { b }, None),
        "s_not_b32" => nz(r32(!x)),
        "s_not_b64" => nz(!a),
        "s_brev_b32" => (r32(x.reverse_bits()), None),
        "s_brev_b64" => (a.reverse_bits(), None),
        "s_bcnt0_i32_b32" => nz(r32(x.count_zeros())),
        "s_bcnt0_i32_b64" => nz(r32(a.count_zeros())),
        "s_bcnt1_i32_b32" => nz(r32(x.count_ones())),
        "s_bcnt1_i32_b64" => nz(r32(a.count_ones())),
        "s_ff0_i32_b32" => (r32(if x == u32::MAX { u32::MAX } else { (!x).trailing_zeros() }), None),
        "s_ff0_i32_b64" => (r32(if a == u64::MAX { u32::MAX } else { (!a).trailing_zeros() }), None),
        "s_ff1_i32_b32" => (r32(if x == 0 { u32::MAX } else { x.trailing_zeros() }), None),
        "s_ff1_i32_b64" => (r32(if a == 0 { u32::MAX } else { a.trailing_zeros() }), None),
        "s_flbit_i32_b32" => (r32(if x == 0 { u32::MAX } else { x.leading_zeros() }), None),
        "s_flbit_i32_b64" => (r32(if a == 0 { u32::MAX } else { a.leading_zeros() }), None),
        "s_flbit_i32" => {
            let y = if ix < 0 { !x } else { x };
            (r32(if y == 0 { u32::MAX } else { y.leading_zeros() }), None)
        }
        "s_flbit_i32_i64" => {
            let y = if (a as i64) < 0 { !a } else { a };
            (r32(if y == 0 { u32::MAX } else { y.leading_zeros() }), None)
        }
        "s_sext_i32_i8" => (r32(x as i8 as u32), None),
        "s_sext_i32_i16" => (r32(x as i16 as u32), None),
        "s_bitset0_b32" => (r32(y & !(1 << (x & 31))), None),
        "s_bitset1_b32" => (r32(y | 1 << (x & 31)), None),
        "s_bitset0_b64" => (b & !(1 << (x & 63)), None),
        "s_bitset1_b64" => (b | 1 << (x & 63), None),
        "s_abs_i32" => nz(r32(ix.wrapping_abs() as u32)),
        "s_wqm_b32" | "s_wqm_b64" => {
            let mut r = 0u64;
            for q in 0..16 {
                if a >> (4 * q) & 15 != 0 {
                    r |= 15 << (4 * q);
                }
            }
            nz(if name.ends_with("32") { u64::from(r as u32) } else { r })
        }
        _ => panic!("scalar {name}"),
    }
}

/// A vector operation on one lane: the result, its comparability, and the
/// carry out. Sources have their modifiers applied; 16-bit sources are the
/// half in the low bits.
struct Out {
    r: u64,
    t: u8,
    carry: bool,
}

impl Wave {
    fn vop(&self, name: &str, a: u64, b: u64, c: u64, carry: bool) -> Out {
        let (x, y, z) = (a as u32, b as u32, c as u32);
        let (ix, iy, iz) = (x as i32, y as i32, z as i32);
        let (h, i, j) = (x as u16, y as u16, z as u16);
        let (hs, is, js) = (h as i16, i as i16, j as i16);
        let (da, db, dc) = (f64::from_bits(a), f64::from_bits(b), f64::from_bits(c));
        let mut t = EXACT;
        let mut co = false;
        let loose = self.loose;
        // Float results: any NaN.
        macro_rules! f32r {
            ($e:expr) => {{
                let r: f32 = $e;
                if r.is_nan() {
                    t = NAN;
                }
                fo(r)
            }};
        }
        macro_rules! f16r {
            ($e:expr) => {{
                let r: u16 = $e;
                if r & 0x7FFF > 0x7C00 {
                    t = NAN;
                }
                u64::from(r)
            }};
        }
        macro_rules! f64r {
            ($e:expr) => {{
                let r: f64 = $e;
                if r.is_nan() {
                    t = NAN;
                }
                r.to_bits()
            }};
        }
        // Minimum and maximum: what `fast_minmax` leaves open.
        // (Which zero is the smaller in the three-source forms the ISA leaves
        // unsaid; with `fast_minmax` also the two-source ones, and denormals.)
        let three = name.contains("min3") || name.contains("max3") || name.contains("med3");
        let minmax = |t: &mut u8, v: &[u64]| {
            if !loose && !three {
                return;
            }
            let x: Vec<f32> = v.iter().map(|&v| f32::from_bits(v as u32)).collect();
            let zeros = x.iter().any(|v| *v == 0.0 && v.is_sign_negative())
                && x.iter().any(|v| *v == 0.0 && !v.is_sign_negative());
            if zeros || x.iter().any(|v| v.is_subnormal()) {
                *t = OPEN;
            }
        };
        let legacy = |t: &mut u8, a: f32, b: f32| -> f32 {
            if a == 0.0 || b == 0.0 {
                if loose && (!a.is_finite() || !b.is_finite() || a.is_sign_negative() != b.is_sign_negative()) {
                    *t = OPEN;
                }
                0.0
            } else {
                a * b
            }
        };
        let r: u64 = match name {
            "v_mov_b32" => a,
            "v_not_b32" => u64::from(!x),
            "v_bfrev_b32" => u64::from(x.reverse_bits()),
            "v_ffbh_u32" => u64::from(if x == 0 { u32::MAX } else { x.leading_zeros() }),
            "v_ffbl_b32" => u64::from(if x == 0 { u32::MAX } else { x.trailing_zeros() }),
            "v_ffbh_i32" => {
                let y = if ix < 0 { !x } else { x };
                u64::from(if y == 0 { u32::MAX } else { y.leading_zeros() })
            }
            "v_add_nc_u32" | "v_add_nc_i32" => u64::from(x.wrapping_add(y)),
            "v_sub_nc_u32" | "v_sub_nc_i32" => u64::from(x.wrapping_sub(y)),
            "v_subrev_nc_u32" => u64::from(y.wrapping_sub(x)),
            "v_add_co_u32" => {
                co = x.checked_add(y).is_none();
                u64::from(x.wrapping_add(y))
            }
            "v_sub_co_u32" => {
                co = y > x;
                u64::from(x.wrapping_sub(y))
            }
            "v_subrev_co_u32" => {
                co = x > y;
                u64::from(y.wrapping_sub(x))
            }
            "v_add_co_ci_u32" => {
                let s = u64::from(x) + u64::from(y) + u64::from(carry);
                co = s >> 32 != 0;
                u64::from(s as u32)
            }
            "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => {
                let (p, q) = if name == "v_sub_co_ci_u32" { (x, y) } else { (y, x) };
                co = u64::from(q) + u64::from(carry) > u64::from(p);
                u64::from(p.wrapping_sub(q).wrapping_sub(u32::from(carry)))
            }
            "v_min_i32" => u64::from(ix.min(iy) as u32),
            "v_max_i32" => u64::from(ix.max(iy) as u32),
            "v_min_u32" => u64::from(x.min(y)),
            "v_max_u32" => u64::from(x.max(y)),
            "v_min3_i32" => u64::from(ix.min(iy).min(iz) as u32),
            "v_max3_i32" => u64::from(ix.max(iy).max(iz) as u32),
            "v_med3_i32" => u64::from(med(ix, iy, iz) as u32),
            "v_min3_u32" => u64::from(x.min(y).min(z)),
            "v_max3_u32" => u64::from(x.max(y).max(z)),
            "v_med3_u32" => u64::from(med(x, y, z)),
            "v_lshlrev_b32" => u64::from(y << (x & 31)),
            "v_lshrrev_b32" => u64::from(y >> (x & 31)),
            "v_ashrrev_i32" => u64::from((iy >> (x & 31)) as u32),
            "v_lshlrev_b64" => b << (x & 63),
            "v_lshrrev_b64" => b >> (x & 63),
            "v_ashrrev_i64" => ((b as i64) >> (x & 63)) as u64,
            "v_and_b32" => u64::from(x & y),
            "v_or_b32" => u64::from(x | y),
            "v_xor_b32" => u64::from(x ^ y),
            "v_xnor_b32" => u64::from(!(x ^ y)),
            "v_bfe_u32" => bfe(a, y & 31, z & 31, false, 32),
            "v_bfe_i32" => bfe(a, y & 31, z & 31, true, 32),
            "v_bfi_b32" => u64::from(x & y | !x & z),
            "v_bfm_b32" => u64::from(((1u32 << (x & 31)) - 1) << (y & 31)),
            "v_alignbit_b32" => u64::from(((u64::from(x) << 32 | u64::from(y)) >> (z & 31)) as u32),
            "v_alignbyte_b32" => u64::from(((u64::from(x) << 32 | u64::from(y)) >> (8 * (z & 3))) as u32),
            "v_mul_lo_u32" | "v_mul_lo_i32" => u64::from(x.wrapping_mul(y)),
            "v_mul_hi_u32" => u64::from((u64::from(x) * u64::from(y) >> 32) as u32),
            "v_mul_hi_i32" => u64::from((i64::from(ix) * i64::from(iy) >> 32) as u32),
            "v_mul_i32_i24" => u64::from((sext24(a) * sext24(b)) as u32),
            "v_mul_hi_i32_i24" => u64::from((sext24(a) * sext24(b) >> 32) as u32),
            "v_mul_u32_u24" => u64::from((u64::from(x & 0xFF_FFFF) * u64::from(y & 0xFF_FFFF)) as u32),
            "v_mul_hi_u32_u24" => u64::from((u64::from(x & 0xFF_FFFF) * u64::from(y & 0xFF_FFFF) >> 32) as u32),
            "v_mad_i32_i24" => u64::from(((sext24(a) * sext24(b)) as u32).wrapping_add(z)),
            "v_mad_u32_u24" => u64::from(((x & 0xFF_FFFF).wrapping_mul(y & 0xFF_FFFF)).wrapping_add(z)),
            "v_mad_u64_u32" => {
                let (r, o) = (u64::from(x) * u64::from(y)).overflowing_add(c);
                co = o;
                r
            }
            "v_mad_i64_i32" => {
                let (r, o) = (i64::from(ix) * i64::from(iy)).overflowing_add(c as i64);
                co = o;
                r as u64
            }
            "v_lerp_u8" => {
                let (p, q, s) = (bytes(a), bytes(b), bytes(c));
                u64::from(u32::from_le_bytes(std::array::from_fn(|k| {
                    ((u16::from(p[k]) + u16::from(q[k]) + u16::from(s[k] & 1)) >> 1) as u8
                })))
            }
            "v_sad_u8" | "v_sad_hi_u8" | "v_msad_u8" => {
                let (p, q) = (bytes(a), bytes(b));
                let sum: u32 = (0..4)
                    .filter(|&k| name != "v_msad_u8" || q[k] != 0)
                    .map(|k| u32::from(p[k].abs_diff(q[k])))
                    .sum();
                u64::from(if name == "v_sad_hi_u8" { (sum << 16).wrapping_add(z) } else { sum.wrapping_add(z) })
            }
            "v_sad_u16" => u64::from(
                (u32::from(h.abs_diff(i)) + u32::from(((x >> 16) as u16).abs_diff((y >> 16) as u16))).wrapping_add(z),
            ),
            "v_sad_u32" => u64::from(x.abs_diff(y).wrapping_add(z)),
            "v_lshl_add_u32" => u64::from((x << (y & 31)).wrapping_add(z)),
            "v_add_lshl_u32" => u64::from(x.wrapping_add(y) << (z & 31)),
            "v_lshl_or_b32" => u64::from(x << (y & 31) | z),
            "v_and_or_b32" => u64::from(x & y | z),
            "v_or3_b32" => u64::from(x | y | z),
            "v_xor3_b32" => u64::from(x ^ y ^ z),
            "v_add3_u32" => u64::from(x.wrapping_add(y).wrapping_add(z)),
            "v_xad_u32" => u64::from((x ^ y).wrapping_add(z)),
            "v_perm_b32" => {
                let pool = (u64::from(x) << 32 | u64::from(y)).to_le_bytes();
                let sel = bytes(c);
                u64::from(u32::from_le_bytes(std::array::from_fn(|k| match sel[k] {
                    n @ 0..=7 => pool[usize::from(n)],
                    n @ 8..=11 => {
                        let at = [1, 3, 5, 7][usize::from(n - 8)];
                        if pool[at] & 0x80 != 0 { 0xFF } else { 0 }
                    }
                    12 => 0,
                    _ => 0xFF,
                })))
            }
            "v_bcnt_u32_b32" => u64::from(x.count_ones().wrapping_add(y)),

            // 16-bit integers.
            "v_add_nc_u16" | "v_add_nc_i16" => u64::from(h.wrapping_add(i)),
            "v_sub_nc_u16" | "v_sub_nc_i16" => u64::from(h.wrapping_sub(i)),
            "v_mul_lo_u16" => u64::from(h.wrapping_mul(i)),
            "v_lshlrev_b16" => u64::from(i << (h & 15)),
            "v_lshrrev_b16" => u64::from(i >> (h & 15)),
            "v_ashrrev_i16" => u64::from((is >> (h & 15)) as u16),
            "v_min_u16" => u64::from(h.min(i)),
            "v_max_u16" => u64::from(h.max(i)),
            "v_min_i16" => u64::from(hs.min(is) as u16),
            "v_max_i16" => u64::from(hs.max(is) as u16),
            "v_mad_u16" | "v_mad_i16" => u64::from(h.wrapping_mul(i).wrapping_add(j)),
            "v_mad_u32_u16" => u64::from((u32::from(h) * u32::from(i)).wrapping_add(z)),
            "v_mad_i32_i16" => u64::from((i32::from(hs) * i32::from(is)).wrapping_add(iz) as u32),
            "v_min3_u16" => u64::from(h.min(i).min(j)),
            "v_max3_u16" => u64::from(h.max(i).max(j)),
            "v_med3_u16" => u64::from(med(h, i, j)),
            "v_min3_i16" => u64::from(hs.min(is).min(js) as u16),
            "v_max3_i16" => u64::from(hs.max(is).max(js) as u16),
            "v_med3_i16" => u64::from(med(hs, is, js) as u16),
            "v_pack_b32_f16" => u64::from(u32::from(h) | u32::from(i) << 16),

            // 32-bit floats.
            "v_add_f32" => f32r!(f(a) + f(b)),
            "v_sub_f32" => f32r!(f(a) - f(b)),
            "v_subrev_f32" => f32r!(f(b) - f(a)),
            "v_mul_f32" => f32r!(f(a) * f(b)),
            "v_mul_legacy_f32" => f32r!(legacy(&mut t, f(a), f(b))),
            "v_fma_f32" | "v_fmac_f32" | "v_fmaak_f32" | "v_fmamk_f32" => f32r!(ftz(f(a).mul_add(f(b), f(c)))),
            "v_mad_f32" | "v_mac_f32" | "v_madak_f32" | "v_madmk_f32" => f32r!(ftz(f(a) * f(b)) + f(c)),
            "v_mad_legacy_f32" | "v_mac_legacy_f32" => f32r!(ftz(legacy(&mut t, f(a), f(b))) + f(c)),
            "v_min_f32" => {
                minmax(&mut t, &[a, b]);
                let r = f32r!(min32(f(a), f(b)));
                r
            }
            "v_max_f32" => {
                minmax(&mut t, &[a, b]);
                let r = f32r!(max32(f(a), f(b)));
                r
            }
            "v_min3_f32" => {
                minmax(&mut t, &[a, b, c]);
                let r = f32r!(min32(min32(f(a), f(b)), f(c)));
                r
            }
            "v_max3_f32" => {
                minmax(&mut t, &[a, b, c]);
                let r = f32r!(max32(max32(f(a), f(b)), f(c)));
                r
            }
            "v_med3_f32" => {
                minmax(&mut t, &[a, b, c]);
                let (p, q, s) = (f(a), f(b), f(c));
                let r = f32r!(if p.is_nan() || q.is_nan() || s.is_nan() {
                    min32(min32(p, q), s)
                } else {
                    max32(min32(p, q), min32(max32(p, q), s))
                });
                r
            }
            "v_floor_f32" => f32r!(f(a).floor()),
            "v_ceil_f32" => f32r!(f(a).ceil()),
            "v_trunc_f32" => f32r!(f(a).trunc()),
            "v_rndne_f32" => f32r!(f(a).round_ties_even()),
            "v_fract_f32" => f32r!({
                let p = f(a);
                let r = p - p.floor();
                if r.is_nan() { r } else { r.min(f32::from_bits(0x3F7F_FFFF)) }
            }),
            "v_frexp_exp_i32_f32" => {
                let p = f(a);
                let e = if p == 0.0 || !p.is_finite() { 0 } else { ((p.to_bits() >> 23 & 255) as i32) - 126 };
                u64::from(e as u32)
            }
            "v_frexp_mant_f32" => f32r!({
                let p = f(a);
                if p == 0.0 || !p.is_finite() { p } else { f32::from_bits(p.to_bits() & 0x807F_FFFF | 0x3F00_0000) }
            }),
            // Whether a denormal result is flushed the ISA leaves to the
            // mode; the translator keeps it.
            "v_ldexp_f32" => {
                let x = (f64::from(f(a)) * pow2(iy)) as f32;
                if x.is_subnormal() {
                    t = OPEN;
                }
                f32r!(x)
            }
            "v_cvt_f32_i32" => fo(ix as f32),
            "v_cvt_f32_u32" => fo(x as f32),
            "v_cvt_u32_f32" => u64::from(f(a) as u32),
            "v_cvt_i32_f32" => u64::from(f(a) as i32 as u32),
            // A NaN saturates by its sign (measured on RDNA2, says the
            // translator); its sign here may not be the console's.
            "v_cvt_rpi_i32_f32" | "v_cvt_flr_i32_f32" => {
                let x = f64::from(f(a)) + if name == "v_cvt_rpi_i32_f32" { 0.5 } else { 0.0 };
                if x.is_nan() {
                    t = OPEN;
                }
                u64::from(x.floor() as i32 as u32)
            }
            "v_cvt_off_f32_i4" => fo((((x & 15) as i32) << 28 >> 28) as f32 / 16.0),
            "v_cvt_f32_ubyte0" => fo((x & 255) as f32),
            "v_cvt_f32_ubyte1" => fo((x >> 8 & 255) as f32),
            "v_cvt_f32_ubyte2" => fo((x >> 16 & 255) as f32),
            "v_cvt_f32_ubyte3" => fo((x >> 24) as f32),
            "v_cvt_f16_f32" => f16r!(d2h(f64::from(f(a)))),
            "v_cvt_f32_f16" => f32r!(ftz(h2d(h) as f32)),
            "v_cvt_f16_u16" => f16r!(d2h(f64::from(h))),
            "v_cvt_f16_i16" => f16r!(d2h(f64::from(hs))),
            "v_cvt_u16_f16" => u64::from(h2d(h) as u16),
            "v_cvt_i16_f16" => u64::from(h2d(h) as i16 as u16),
            "v_cvt_pkrtz_f16_f32" => {
                let (p, q) = (f(a), f(b));
                if p.is_nan() || q.is_nan() {
                    t = OPEN;
                }
                u64::from(u32::from(d2h_round(f64::from(p), true)) | u32::from(d2h_round(f64::from(q), true)) << 16)
            }
            "v_cvt_pk_u16_u32" => u64::from(x.min(0xFFFF) | y.min(0xFFFF) << 16),
            "v_cvt_pk_i16_i32" => {
                let s = |v: i32| u32::from(v.clamp(-32768, 32767) as i16 as u16);
                u64::from(s(ix) | s(iy) << 16)
            }

            // 16-bit floats.
            "v_add_f16" => f16r!(d2h(h2d(h) + h2d(i))),
            "v_sub_f16" => f16r!(d2h(h2d(h) - h2d(i))),
            "v_subrev_f16" => f16r!(d2h(h2d(i) - h2d(h))),
            "v_mul_f16" => f16r!(d2h(h2d(h) * h2d(i))),
            "v_fma_f16" | "v_fmac_f16" | "v_fmaak_f16" | "v_fmamk_f16" => f16r!(fma16(h2d(h), h2d(i), h2d(j))),
            "v_min_f16" | "v_max_f16" | "v_min3_f16" | "v_max3_f16" | "v_med3_f16" => {
                let v: Vec<f64> = if name.contains('3') { vec![h2d(h), h2d(i), h2d(j)] } else { vec![h2d(h), h2d(i)] };
                if (loose || name.contains('3'))
                    && v.iter().any(|v| *v == 0.0 && v.is_sign_negative())
                    && v.iter().any(|v| *v == 0.0 && !v.is_sign_negative())
                {
                    t = OPEN;
                }
                let r = match name {
                    "v_min_f16" => min64(v[0], v[1]),
                    "v_max_f16" => max64(v[0], v[1]),
                    "v_min3_f16" => min64(min64(v[0], v[1]), v[2]),
                    "v_max3_f16" => max64(max64(v[0], v[1]), v[2]),
                    _ => {
                        if v.iter().any(|v| v.is_nan()) {
                            min64(min64(v[0], v[1]), v[2])
                        } else {
                            max64(min64(v[0], v[1]), min64(max64(v[0], v[1]), v[2]))
                        }
                    }
                };
                let bits = d2h(r);
                if bits & 0x7FFF > 0x7C00 {
                    t = t.max(NAN);
                }
                u64::from(bits)
            }
            "v_floor_f16" => f16r!(d2h(h2d(h).floor())),
            "v_ceil_f16" => f16r!(d2h(h2d(h).ceil())),
            "v_trunc_f16" => f16r!(d2h(h2d(h).trunc())),
            "v_rndne_f16" => f16r!(d2h(h2d(h).round_ties_even())),
            "v_fract_f16" => f16r!({
                let p = h2d(h);
                let r = p - p.floor();
                // The largest binary16 value below 1.
                if r.is_nan() { 0x7E00 } else { d2h(r).min(0x3BFF) }
            }),
            "v_ldexp_f16" => f16r!(d2h(h2d(h) * pow2(i32::from(is)))),

            // 64-bit floats.
            "v_add_f64" => f64r!(da + db),
            "v_mul_f64" => f64r!(da * db),
            "v_fma_f64" => f64r!(da.mul_add(db, dc)),
            "v_min_f64" | "v_max_f64" => {
                if loose && da == 0.0 && db == 0.0 && da.is_sign_negative() != db.is_sign_negative() {
                    t = OPEN;
                }
                let r = if name == "v_min_f64" { min64(da, db) } else { max64(da, db) };
                if r.is_nan() {
                    t = t.max(NAN);
                }
                r.to_bits()
            }
            "v_floor_f64" => f64r!(da.floor()),
            "v_ceil_f64" => f64r!(da.ceil()),
            "v_trunc_f64" => f64r!(da.trunc()),
            "v_rndne_f64" => f64r!(da.round_ties_even()),
            "v_fract_f64" => f64r!({
                let r = da - da.floor();
                if r.is_nan() { r } else { r.min(f64::from_bits(0x3FEF_FFFF_FFFF_FFFF)) }
            }),
            "v_ldexp_f64" => f64r!(ldexp64(da, iy)),
            "v_cvt_f64_f32" => f64r!(f64::from(f(a))),
            "v_cvt_f32_f64" => {
                let x = da as f32;
                if x.is_subnormal() {
                    t = OPEN;
                }
                f32r!(x)
            }
            "v_cvt_f64_i32" => f64::from(ix).to_bits(),
            "v_cvt_f64_u32" => f64::from(x).to_bits(),
            "v_cvt_i32_f64" => u64::from(da as i32 as u32),
            "v_cvt_u32_f64" => u64::from(da as u32),
            "v_frexp_exp_i32_f64" => {
                let e = if da == 0.0 || !da.is_finite() {
                    0
                } else if da.is_subnormal() {
                    let m = a & 0xF_FFFF_FFFF_FFFF;
                    -1022 - (m.leading_zeros() as i32 - 12)
                } else {
                    ((a >> 52 & 0x7FF) as i32) - 1022
                };
                u64::from(e as u32)
            }
            _ => panic!("vector {name}"),
        };
        Out { r, t, carry: co }
    }
}

fn pow2(e: i32) -> f64 {
    2f64.powi(e.clamp(-600, 600))
}

fn ldexp64(x: f64, e: i32) -> f64 {
    let e = e.clamp(-4000, 4000);
    // In steps, so only the last one rounds.
    let first = if e > 0 { e.min(1000) } else { e.max(-960) };
    let mut r = x * 2f64.powi(first);
    let mut rest = e - first;
    while rest != 0 {
        let step = if rest > 0 { rest.min(1000) } else { rest.max(-960) };
        r *= 2f64.powi(step);
        rest -= step;
    }
    r
}

fn min32(a: f32, b: f32) -> f32 {
    min64(f64::from(a), f64::from(b)) as f32
}

fn max32(a: f32, b: f32) -> f32 {
    max64(f64::from(a), f64::from(b)) as f32
}

fn min64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() { a } else { b }
    } else if a < b {
        a
    } else {
        b
    }
}

fn max64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() { b } else { a }
    } else if a > b {
        a
    } else {
        b
    }
}

impl Wave {
    pub fn all(&self) -> u64 {
        if self.lanes >= 64 { u64::MAX } else { (1 << self.lanes) - 1 }
    }

    pub fn exec(&self) -> u64 {
        self.mask(EXEC_LO).0
    }

    /// A lane mask at scalar register `r` and which of its bits are open.
    fn mask(&self, r: u8) -> (u64, u64) {
        let r = usize::from(r);
        let open = |b: bool| if b { u64::from(u32::MAX) } else { 0 };
        if self.wave64 {
            (u64::from(self.s[r]) | u64::from(self.s[r + 1]) << 32, open(self.st[r]) | open(self.st[r + 1]) << 32)
        } else {
            (u64::from(self.s[r]), open(self.st[r]))
        }
    }

    pub fn set_mask(&mut self, r: u8, m: u64, open: bool) {
        let n = if self.wave64 { 2 } else { 1 };
        for k in 0..n {
            self.s[usize::from(r) + k] = (m >> (32 * k)) as u32;
            self.st[usize::from(r) + k] = open;
        }
    }

    /// A scalar source, with whether it is open.
    fn scalar(&self, src: Src, ty: Ty) -> (u64, bool) {
        match src {
            Src::S(r) => {
                let r = usize::from(r);
                if ty.dwords() == 2 {
                    (u64::from(self.s[r]) | u64::from(self.s[r + 1]) << 32, self.st[r] || self.st[r + 1])
                } else {
                    (u64::from(self.s[r]), self.st[r])
                }
            }
            Src::Inline(code) => (inline(code, ty), false),
            Src::Lit(x) => (
                match ty {
                    // A literal is a double's high dword.
                    Ty::F64 => u64::from(x) << 32,
                    Ty::I64 => i64::from(x as i32) as u64,
                    _ => u64::from(x),
                },
                false,
            ),
            Src::Special(SCC_SRC) => (u64::from(self.scc), self.scct),
            Src::Special(251) => (u64::from(self.mask(VCC_LO).0 == 0), self.mask(VCC_LO).1 != 0),
            Src::Special(252) => (u64::from(self.exec() == 0), self.mask(EXEC_LO).1 != 0),
            Src::Special(c) => panic!("source {c}"),
            Src::V(_) => panic!("a vector register as a scalar source"),
        }
    }

    fn lane(&self, src: Src, ty: Ty, l: usize) -> (u64, u8) {
        match src {
            Src::V(r) => {
                let r = usize::from(r);
                if ty.dwords() == 2 {
                    (u64::from(self.v[r][l]) | u64::from(self.v[r + 1][l]) << 32, self.vt[r][l].max(self.vt[r + 1][l]))
                } else {
                    (u64::from(self.v[r][l]), self.vt[r][l])
                }
            }
            _ => {
                let (x, open) = self.scalar(src, ty);
                (x, if open { OPEN } else { EXACT })
            }
        }
    }

    fn write_v(&mut self, r: u8, l: usize, x: u32, t: u8) {
        self.v[usize::from(r)][l] = x;
        self.vt[usize::from(r)][l] = t;
    }

    fn set_scc(&mut self, x: bool) {
        self.scc = x;
        self.scct = false;
    }

    pub fn run(&mut self, nodes: &[Node]) {
        for node in nodes {
            match node {
                Node::Inst(i) => self.inst(i),
                Node::If { cmp, save, then, other } => {
                    self.inst(cmp);
                    let (vcc, open) = self.mask(VCC_LO);
                    let was = self.exec();
                    self.lost |= open & was != 0 || self.mask(EXEC_LO).1 != 0;
                    let taken = was & vcc;
                    // s_and_saveexec: SCC is whether EXEC is not empty.
                    self.set_mask(*save, was, false);
                    self.set_mask(EXEC_LO, taken, false);
                    self.set_scc(taken != 0);
                    if let Some(other) = other {
                        // s_xor_b: the lanes of the else side.
                        let rest = was ^ taken;
                        self.set_mask(*save, rest, false);
                        self.set_scc(rest != 0);
                        if self.exec() != 0 {
                            self.run(then);
                        }
                        let (rest, _) = self.mask(*save);
                        // s_or_saveexec then s_xor_b exec.
                        let now = self.exec();
                        self.set_mask(*save, now, false);
                        self.set_mask(EXEC_LO, (now | rest) ^ now, false);
                        self.set_scc(self.exec() != 0);
                        if self.exec() != 0 {
                            self.run(other);
                        }
                    } else if self.exec() != 0 {
                        self.run(then);
                    }
                    let back = self.exec() | self.mask(*save).0;
                    self.set_mask(EXEC_LO, back, false);
                    // The lanes of the side not taken hold their own SGPRs in
                    // the translation, the wave one on the console.
                    if taken != was && taken != 0 {
                        self.open_scalars(then);
                        self.open_scalars(other.as_deref().unwrap_or_default());
                    }
                    self.set_scc(false);
                }
                Node::Uniform { cmp, then, other } => {
                    self.inst(cmp);
                    self.lost |= self.scct;
                    if self.scc {
                        self.run(then);
                    } else {
                        self.run(other);
                    }
                }
                Node::Loop { counter, times, body } => {
                    self.s[usize::from(*counter)] = 0;
                    self.st[usize::from(*counter)] = false;
                    loop {
                        self.run(body);
                        let c = self.s[usize::from(*counter)] + 1;
                        self.s[usize::from(*counter)] = c;
                        self.set_scc(c < *times);
                        if c >= *times {
                            break;
                        }
                    }
                }
                Node::Lanes { counter, limit, from, save, body } => {
                    let was = self.exec();
                    for l in 0..64 {
                        if was >> l & 1 != 0 {
                            let (x, t) = self.lane(Src::V(*from), Ty::B32, l);
                            self.lost |= t != EXACT;
                            self.write_v(*limit, l, x as u32 & 3, EXACT);
                            self.write_v(*counter, l, 0, EXACT);
                        }
                    }
                    self.set_mask(*save, was, false);
                    loop {
                        self.run(body);
                        let now = self.exec();
                        let mut more = 0u64;
                        for l in 0..64 {
                            if now >> l & 1 != 0 {
                                let c = self.v[usize::from(*counter)][l] + 1;
                                self.write_v(*counter, l, c, EXACT);
                                more |= u64::from(self.v[usize::from(*limit)][l] > c) << l;
                            }
                        }
                        self.set_mask(VCC_LO, more, false);
                        self.set_mask(EXEC_LO, now & more, false);
                        self.set_scc(now & more != 0);
                        if now & more == 0 {
                            break;
                        }
                    }
                    self.set_mask(EXEC_LO, was, false);
                    // (A lane that left early keeps what it saw last.)
                    self.open_scalars(body);
                    self.set_scc(false);
                }
            }
        }
    }

    /// Marks the SGPRs `nodes` write as not comparable.
    fn open_scalars(&mut self, nodes: &[Node]) {
        for node in nodes {
            match node {
                Node::Inst(i) => {
                    let name = i.name;
                    let (r, n) = if name.starts_with("s_cmp") || name.starts_with("s_bitcmp") || name.starts_with("v_cmp") {
                        (i.sdst, if name.starts_with('v') { 2 } else { 0 })
                    } else if name.starts_with("s_") || name.starts_with("v_read") {
                        (i.dst, i.dty.dwords())
                    } else if i.carry_out {
                        (i.sdst, 2)
                    } else {
                        continue;
                    };
                    // A vector instruction's VCC is one bit a lane.
                    if name.starts_with('v') && r == VCC_LO {
                        continue;
                    }
                    for k in 0..n {
                        self.st[usize::from(r) + k] = true;
                    }
                }
                Node::If { then, other, save, .. } => {
                    self.st[usize::from(*save)] = true;
                    self.open_scalars(then);
                    self.open_scalars(other.as_deref().unwrap_or_default());
                }
                Node::Uniform { then, other, .. } => {
                    self.open_scalars(then);
                    self.open_scalars(other);
                }
                Node::Loop { body, .. } | Node::Lanes { body, .. } => self.open_scalars(body),
            }
        }
    }

    pub fn inst(&mut self, i: &Inst) {
        if i.name.starts_with("s_") {
            self.scalar_inst(i);
        } else {
            self.vector_inst(i);
        }
    }

    fn scalar_inst(&mut self, i: &Inst) {
        let name = i.name;
        if let Some(rest) = name.strip_prefix("s_cmp_") {
            let (a, ta) = self.scalar(i.src[0], i.ty[0]);
            let (b, tb) = self.scalar(i.src[1], i.ty[1]);
            let (op, ty) = rest.rsplit_once('_').unwrap();
            self.scc = match ty {
                "i32" => icmp(op, a as i32, b as i32),
                "u32" => icmp(op, a as u32, b as u32),
                _ => icmp(op, a, b),
            };
            self.scct = ta || tb;
            return;
        }
        if let Some(rest) = name.strip_prefix("s_bitcmp") {
            let (a, ta) = self.scalar(i.src[0], i.ty[0]);
            let (b, tb) = self.scalar(i.src[1], i.ty[1]);
            let n = b as u32 & if rest.ends_with("b64") { 63 } else { 31 };
            self.scc = (a >> n & 1 != 0) == rest.starts_with('1');
            self.scct = ta || tb;
            return;
        }
        if let Some(op) = name.strip_prefix("s_").and_then(|n| n.strip_suffix("_saveexec_b64").or_else(|| n.strip_suffix("_saveexec_b32"))) {
            let (x, tx) = self.scalar(i.src[0], i.ty[0]);
            let was = self.exec();
            self.lost |= tx || self.mask(EXEC_LO).1 != 0;
            let mut new = match op {
                "and" => x & was,
                "or" => x | was,
                "xor" => x ^ was,
                "andn2" => x & !was,
                "orn2" => x | !was,
                "nand" => !(x & was),
                "nor" => !(x | was),
                "xnor" => !(x ^ was),
                "andn1" => !x & was,
                "orn1" => !x | was,
                _ => panic!("saveexec {name}"),
            };
            if !self.wave64 {
                new &= u64::from(u32::MAX);
            }
            self.set_mask(i.dst, was, false);
            self.set_mask(EXEC_LO, new, false);
            self.set_scc(new != 0);
            return;
        }
        // SOPK: the immediate is the second source.
        let d = usize::from(i.dst);
        let k = i32::from(i.imm as i16);
        if let Some(rest) = name.strip_prefix("s_cmpk_") {
            let (op, ty) = rest.rsplit_once('_').unwrap();
            self.scc = match ty {
                "i32" => icmp(op, self.s[d] as i32, k),
                _ => icmp(op, self.s[d], u32::from(i.imm)),
            };
            self.scct = self.st[d];
            return;
        }
        match name {
            "s_movk_i32" => {
                (self.s[d], self.st[d]) = (k as u32, false);
                return;
            }
            "s_cmovk_i32" => {
                if self.scct {
                    self.st[d] = true;
                } else if self.scc {
                    (self.s[d], self.st[d]) = (k as u32, false);
                }
                return;
            }
            "s_addk_i32" => {
                let (r, o) = (self.s[d] as i32).overflowing_add(k);
                self.s[d] = r as u32;
                (self.scc, self.scct) = (o, self.st[d]);
                return;
            }
            "s_mulk_i32" => {
                self.s[d] = (self.s[d] as i32).wrapping_mul(k) as u32;
                return;
            }
            _ => {}
        }
        let (a, ta) = self.scalar(i.src[0], i.ty[0]);
        let (mut b, tb) = if i.n > 1 { self.scalar(i.src[1], i.ty[1]) } else { (0, false) };
        let mut open = ta || tb;
        // Operations that read their destination.
        if name.starts_with("s_cmov_") || name.starts_with("s_bitset") {
            let (x, t) = self.scalar(Src::S(i.dst), i.dty);
            b = x;
            open |= t;
        }
        if matches!(name, "s_addc_u32" | "s_subb_u32" | "s_cselect_b32" | "s_cselect_b64" | "s_cmov_b32" | "s_cmov_b64") {
            open |= self.scct;
        }
        let (r, scc) = salu(name, a, b, self.scc);
        for k in 0..i.dty.dwords() {
            self.s[d + k] = (r >> (32 * k)) as u32;
            self.st[d + k] = open;
        }
        if let Some(scc) = scc {
            (self.scc, self.scct) = (scc, open);
        }
    }

    fn vector_inst(&mut self, i: &Inst) {
        let name = i.name;
        let exec = self.exec();
        self.lost |= self.mask(EXEC_LO).1 != 0;
        let lane_bits = if self.wave64 { 63 } else { 31 };
        match name {
            "v_readfirstlane_b32" | "v_readlane_b32" => {
                let l = if name == "v_readlane_b32" {
                    let (l, t) = self.scalar(i.src[1], Ty::B32);
                    self.lost |= t;
                    l as usize & lane_bits
                } else if exec == 0 {
                    0
                } else {
                    exec.trailing_zeros() as usize
                };
                let Src::V(r) = i.src[0] else { panic!("readlane of no VGPR") };
                let d = usize::from(i.dst);
                // A lane that does not exist holds anything.
                let exists = l < self.lanes as usize;
                self.s[d] = if exists { self.v[usize::from(r)][l] } else { 0 };
                self.st[d] = !exists || self.vt[usize::from(r)][l] != EXACT;
                return;
            }
            "v_writelane_b32" => {
                let (x, tx) = self.scalar(i.src[0], Ty::B32);
                let (l, tl) = self.scalar(i.src[1], Ty::B32);
                self.lost |= tl;
                self.write_v(i.dst, l as usize & lane_bits, x as u32, if tx { OPEN } else { EXACT });
                return;
            }
            _ => {}
        }
        if name.starts_with("v_cmp") {
            let (mut m, mut open) = (0u64, 0u64);
            for l in 0..64 {
                if exec >> l & 1 == 0 {
                    continue;
                }
                let (a, ta) = self.modified(i, 0, l);
                let (b, tb) = self.modified(i, 1, l);
                // A NaN compares the same whatever its payload.
                let bits = name.contains("_class_") || !matches!(i.ty[0], Ty::F16 | Ty::F32 | Ty::F64);
                open |= u64::from(ta.max(tb) == OPEN || bits && ta.max(tb) != EXACT) << l;
                m |= u64::from(compare(name, a, b)) << l;
            }
            let dst = if name.starts_with("v_cmpx") { EXEC_LO } else { i.sdst };
            self.set_mask(dst, m, open != 0);
            return;
        }
        if name.starts_with("v_pk_") {
            self.packed(i, exec);
            return;
        }
        let mut carries = 0u64;
        let mut carry_open = false;
        let mut new: Vec<(usize, u64, u8)> = Vec::new();
        for l in 0..self.lanes as usize {
            if exec >> l & 1 == 0 {
                continue;
            }
            let (mut a, mut ta) = (0, EXACT);
            let (mut b, mut tb) = (0, EXACT);
            let (mut c, mut tc) = (0, EXACT);
            // `i.n` counts the sources without a carry or select mask.
            if i.n > 0 {
                (a, ta) = self.modified(i, 0, l);
            }
            if i.n > 1 {
                (b, tb) = self.modified(i, 1, l);
            }
            if i.n > 2 {
                (c, tc) = self.modified(i, 2, l);
            }
            let (mut cin, mut cin_open) = (false, false);
            if i.carry_in {
                let r = match i.src[2] {
                    Src::S(r) => r,
                    _ => VCC_LO,
                };
                let (m, o) = self.mask(r);
                cin = m >> l & 1 != 0;
                cin_open = o >> l & 1 != 0;
            }
            // `mac` and `fmac` add to their destination.
            if name.contains("mac_") {
                let half = if i.dty.is16() { 0xFFFF } else { u32::MAX };
                (c, tc) = (u64::from(self.v[usize::from(i.dst)][l] & half), self.vt[usize::from(i.dst)][l]);
            }
            if name == "v_mbcnt_lo_u32_b32" || name == "v_mbcnt_hi_u32_b32" {
                let below = (1u64 << l) - 1;
                let half = if name.contains("_lo_") { below as u32 } else { (below >> 32) as u32 };
                let r = (a as u32 & half).count_ones().wrapping_add(b as u32);
                new.push((l, u64::from(r), if ta.max(tb) == EXACT { EXACT } else { OPEN }));
                continue;
            }
            let src_t = ta.max(tb).max(tc);
            let mut out = if name == "v_cndmask_b32" {
                let (r, t) = if cin { (b, tb) } else { (a, ta) };
                Out { r, t: if cin_open { OPEN } else { t }, carry: false }
            } else if name == "v_mov_b32" && i.sdwa.is_none() {
                Out { r: a, t: ta, carry: false }
            } else {
                let mut out = self.vop(name, a, b, c, cin);
                // A NaN reaching a float operation is a NaN of the
                // operation; anything else reads its bits.
                let float_nans = (0..i.n).all(|k| matches!(i.ty[k], Ty::F16 | Ty::F32 | Ty::F64) || [ta, tb, tc][k] == EXACT);
                if src_t == OPEN || !float_nans || cin_open {
                    out.t = OPEN;
                }
                out
            };
            if i.omod != 0 {
                out.r = self.omod(i, out.r);
            }
            if i.clamp {
                out.r = self.clamp(i, out.r, a, b, &mut out.t);
            }
            // Rounded up to the smallest normal: flushed or not by whether the
            // host looks before or after rounding.
            let scales = i.omod != 0 || ["mul", "fma", "mad", "mac"].iter().any(|n| name.contains(n));
            if i.dty == Ty::F32 && scales && out.r as u32 & 0x7FFF_FFFF == 0x0080_0000 {
                out.t = OPEN;
            }
            carries |= u64::from(out.carry) << l;
            carry_open |= src_t != EXACT || cin_open;
            new.push((l, out.r, out.t));
        }
        for (l, r, t) in new {
            self.store(i, l, r, t);
        }
        if i.carry_out {
            self.set_mask(i.sdst, carries, carry_open);
        }
    }

    fn omod(&self, i: &Inst, r: u64) -> u64 {
        let m = [1.0, 2.0, 4.0, 0.5][usize::from(i.omod)];
        match i.dty {
            Ty::F64 => (f64::from_bits(r) * m).to_bits(),
            // "Output modifiers are not IEEE compatible: -0 is flushed to
            // +0" (RDNA2 ISA, 6.2.2).
            _ => match f32::from_bits(r as u32) * m as f32 {
                x if x == 0.0 || x.is_subnormal() => 0,
                x => fo(x),
            },
        }
    }

    fn clamp(&self, i: &Inst, r: u64, a: u64, b: u64, t: &mut u8) -> u64 {
        match i.dty {
            Ty::F32 | Ty::F16 | Ty::F64 => {
                // A NaN is clamped to 0, whatever its payload.
                if *t == NAN {
                    *t = EXACT;
                }
                match i.dty {
                    Ty::F32 => u64::from((clampf(f64::from(f32::from_bits(r as u32))) as f32).to_bits()),
                    Ty::F16 => u64::from(d2h(clampf(h2d(r as u16)))),
                    _ => clampf(f64::from_bits(r)).to_bits(),
                }
            }
            _ => {
                let (x, y) = (a as u32, b as u32);
                match i.name {
                    "v_add_nc_u32" => u64::from(x.saturating_add(y)),
                    "v_sub_nc_u32" => u64::from(x.saturating_sub(y)),
                    "v_add_nc_i32" => u64::from((x as i32).saturating_add(y as i32) as u32),
                    "v_sub_nc_i32" => u64::from((x as i32).saturating_sub(y as i32) as u32),
                    _ => panic!("integer clamp {}", i.name),
                }
            }
        }
    }

    /// Source `k` of a vector instruction in lane `l`: DPP's lane, SDWA's
    /// selection or the 16-bit half, then abs and neg.
    fn modified(&mut self, i: &Inst, k: usize, l: usize) -> (u64, u8) {
        let ty = i.ty[k];
        let mut from = l;
        if k == 0
            && let Some(dpp) = i.dpp
        {
            match dpp.lane(l) {
                Some(x) if self.exec() >> x & 1 != 0 => from = x,
                _ => return (0, EXACT),
            }
        }
        let (mut x, mut t) = self.lane(i.src[k], ty, from);
        // The free payload of an f32's NaN as the low dword of a double that
        // is a number: bits of its value.
        if t == NAN && ty == Ty::F64 && !f64::from_bits(x).is_nan() {
            t = OPEN;
        }
        if let Some(s) = i.sdwa {
            let (shift, bits) = sdwa_field(s.src_sel[k]);
            if bits < 32 {
                if t != EXACT {
                    t = OPEN;
                }
                let mut part = (x as u32 >> shift) & ((1u32 << bits) - 1);
                if s.sext[k] && part >> (bits - 1) & 1 != 0 {
                    part |= !((1u32 << bits) - 1);
                }
                x = u64::from(part);
            }
            if ty.is16() {
                x &= 0xFFFF;
            }
        } else if ty.is16() {
            if i.opsel >> k & 1 != 0 {
                x >>= 16;
            }
            x &= 0xFFFF;
            if t != EXACT {
                t = OPEN;
            }
        }
        let sign = match ty {
            Ty::F16 => 0x8000,
            Ty::F64 => 1 << 63,
            _ => 0x8000_0000u64,
        };
        if i.abs >> k & 1 != 0 {
            x &= !sign;
        }
        if i.neg >> k & 1 != 0 {
            x ^= sign;
        }
        (x, t)
    }

    /// Writes a vector result: 64 bits, SDWA's destination selection or a
    /// 16-bit half.
    fn store(&mut self, i: &Inst, l: usize, r: u64, t: u8) {
        let d = usize::from(i.dst);
        if i.dty.dwords() == 2 {
            self.write_v(i.dst, l, r as u32, t);
            self.write_v(i.dst + 1, l, (r >> 32) as u32, t);
            return;
        }
        let (old, old_t) = (self.v[d][l], self.vt[d][l]);
        if let Some(s) = i.sdwa {
            let (shift, bits) = sdwa_field(s.dst_sel);
            if bits < 32 {
                let mask = (1u32 << bits) - 1;
                let part = r as u32 & mask;
                let x = match s.dst_unused {
                    // Pad, sign-extend, preserve.
                    0 => part << shift,
                    1 => {
                        let mut x = part << shift;
                        if part >> (bits - 1) & 1 != 0 && shift + bits < 32 {
                            x |= u32::MAX << (shift + bits);
                        }
                        x
                    }
                    _ => old & !(mask << shift) | part << shift,
                };
                let mut nt = if t == EXACT { EXACT } else { OPEN };
                if s.dst_unused == 2 && old_t != EXACT {
                    nt = OPEN;
                }
                self.write_v(i.dst, l, x, nt);
                return;
            }
        } else if i.dty.is16() {
            let x = if i.opsel & 8 != 0 {
                old & 0xFFFF | (r as u32) << 16
            } else {
                old & 0xFFFF_0000 | r as u32 & 0xFFFF
            };
            // A half NaN beside a half kept is compared as open.
            let nt = if t == EXACT && old_t == EXACT { EXACT } else { OPEN };
            self.write_v(i.dst, l, x, nt);
            return;
        }
        self.write_v(i.dst, l, r as u32, t);
    }

    fn packed(&mut self, i: &Inst, exec: u64) {
        // `v_pk_add_f16` and so on: the 16-bit operation on each half.
        let scalar = i.name.replacen("v_pk_", "v_", 1);
        let scalar = match scalar.as_str() {
            "v_add_i16" => "v_add_nc_i16",
            "v_sub_i16" => "v_sub_nc_i16",
            "v_add_u16" => "v_add_nc_u16",
            "v_sub_u16" => "v_sub_nc_u16",
            other => other,
        };
        for l in 0..self.lanes as usize {
            if exec >> l & 1 == 0 {
                continue;
            }
            let mut result = 0u32;
            let mut t = EXACT;
            let sources: Vec<(u64, u8)> = (0..i.n).map(|k| self.lane(i.src[k], Ty::B32, l)).collect();
            for half in 0..2 {
                let mut x = [0u64; 3];
                for (k, &(v, st)) in sources.iter().enumerate() {
                    let sel = if half == 0 { i.opsel } else { i.opsel_hi };
                    let neg = if half == 0 { i.neg } else { i.neg_hi };
                    let v = if sel >> k & 1 != 0 { v >> 16 } else { v & 0xFFFF };
                    x[k] = if neg >> k & 1 != 0 { v ^ 0x8000 } else { v };
                    if st != EXACT {
                        t = OPEN;
                    }
                }
                let out = self.vop(scalar, x[0], x[1], x[2], false);
                t = t.max(if out.t == EXACT { EXACT } else { OPEN });
                let mut r = out.r as u16;
                if i.clamp {
                    r = d2h(clampf(h2d(r)));
                }
                result |= u32::from(r) << (16 * half);
            }
            self.write_v(i.dst, l, result, t);
        }
    }
}

fn sdwa_field(sel: u8) -> (u32, u32) {
    match sel {
        0..=3 => (8 * u32::from(sel), 8),
        4 | 5 => (16 * u32::from(sel - 4), 16),
        _ => (0, 32),
    }
}

/// An inline constant's value in a source of type `ty`.
pub fn inline(code: u8, ty: Ty) -> u64 {
    match code {
        128..=192 => u64::from(code - 128),
        193..=208 => {
            let v = -(i64::from(code) - 192);
            match ty {
                Ty::B64 | Ty::I64 | Ty::F64 => v as u64,
                _ => u64::from(v as u32),
            }
        }
        240..=248 => {
            let x = [0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0, std::f64::consts::FRAC_1_PI / 2.0][usize::from(code - 240)];
            match ty {
                Ty::F16 | Ty::I16 => u64::from(if code == 248 { 0x3118 } else { d2h(x) }),
                Ty::F64 | Ty::B64 | Ty::I64 => {
                    if code == 248 { 0x3FC4_5F30_6DC9_C882 } else { x.to_bits() }
                }
                _ => u64::from(if code == 248 { 0x3E22_F983 } else { (x as f32).to_bits() }),
            }
        }
        _ => panic!("inline {code}"),
    }
}
