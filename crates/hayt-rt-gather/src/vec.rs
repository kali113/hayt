//! The packed instructions of the title's walk whose bits matter (packed
//! positions, half floats, the approximate reciprocals), one function each.
//! Named after the instruction they are.
//!
//! Written in plain Rust, so that one body serves a Hayt built for x86-64
//! and one built for ARM64EC; the tests set each beside the x86 instruction
//! itself. The two estimates are the exception: on x86-64 they are the
//! processor's, on ARM64 the exact quotient, which the walk's refinement
//! step then leaves as it is but for the last bit.

use std::array::from_fn;

use crate::sse::{self, v4, v4::V4};

/// Four floats; the same bits read as integers where the title does. Kept
/// as bits: one lane of a packed place is two words and no float.
#[derive(Clone, Copy)]
pub struct X([u32; 4]);

impl X {
    #[inline(always)]
    pub fn from(v: V4) -> Self {
        Self(v.map(f32::to_bits))
    }
    #[inline(always)]
    pub fn from_bytes(b: [u8; 16]) -> Self {
        Self(from_fn(|i| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])))
    }
    #[inline(always)]
    pub fn splat(x: f32) -> Self {
        Self([x.to_bits(); 4])
    }
    #[inline(always)]
    pub fn zero() -> Self {
        Self([0; 4])
    }
    #[inline(always)]
    pub fn get(self) -> V4 {
        self.0.map(f32::from_bits)
    }
    #[inline(always)]
    pub fn bytes(self) -> [u8; 16] {
        from_fn(|i| self.0[i / 4].to_le_bytes()[i % 4])
    }
    /// The eight 16-bit lanes.
    #[inline(always)]
    fn words(self) -> [u16; 8] {
        from_fn(|i| (self.0[i / 2] >> (16 * (i % 2))) as u16)
    }
    #[inline(always)]
    fn from_words(w: [u16; 8]) -> Self {
        Self(from_fn(|i| u32::from(w[2 * i]) | u32::from(w[2 * i + 1]) << 16))
    }
}

#[inline(always)]
pub fn add(a: X, b: X) -> X {
    X::from(v4::add(a.get(), b.get()))
}

#[inline(always)]
pub fn sub(a: X, b: X) -> X {
    X::from(v4::sub(a.get(), b.get()))
}

#[inline(always)]
pub fn mul(a: X, b: X) -> X {
    X::from(v4::mul(a.get(), b.get()))
}

/// `a * b + c`, one rounding.
#[inline(always)]
pub fn fmadd(a: X, b: X, c: X) -> X {
    X::from(v4::fma(a.get(), b.get(), c.get()))
}

/// `-(a * b) + c`, one rounding.
#[inline(always)]
pub fn fnmadd(a: X, b: X, c: X) -> X {
    X::from(v4::fma(a.get().map(|x| -x), b.get(), c.get()))
}

/// `maxps a, b`: `b` where either is NaN.
#[inline(always)]
pub fn max(a: X, b: X) -> X {
    let (a, b) = (a.get(), b.get());
    X::from(from_fn(|i| sse::max(a[i], b[i])))
}

/// `andps` with the mask that clears the sign.
#[inline(always)]
pub fn abs(a: X) -> X {
    X(a.0.map(|x| x & 0x7FFF_FFFF))
}

/// `rcpps`: the approximate reciprocal.
#[inline(always)]
pub fn rcp(a: X) -> X {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{_mm_loadu_ps, _mm_rcp_ps, _mm_storeu_ps};
        let (from, mut to) = (a.get(), [0.0; 4]);
        // SAFETY: SSE, which every x86-64 processor has; a load and a store of 16 bytes of ours.
        unsafe { _mm_storeu_ps(to.as_mut_ptr(), _mm_rcp_ps(_mm_loadu_ps(from.as_ptr()))) };
        X::from(to)
    }
    #[cfg(not(target_arch = "x86_64"))]
    X::from(a.get().map(|x| 1.0 / x))
}

/// `roundps` mode 3: toward zero.
#[inline(always)]
pub fn trunc(a: X) -> X {
    X::from(a.get().map(f32::trunc))
}

/// `psubw`: the eight 16-bit lanes subtracted.
#[inline(always)]
pub fn sub_words(a: X, b: X) -> X {
    let (a, b) = (a.words(), b.words());
    X::from_words(from_fn(|i| a[i].wrapping_sub(b[i])))
}

/// `punpckhwd a, a; psrad 16; cvtdq2ps; shufpd 3`: the four upper
/// 16-bit lanes as signed numbers, the upper two of them in all lanes.
#[inline(always)]
pub fn upper_words(a: X) -> X {
    let [low, high] = [a.0[3] as u16 as i16, (a.0[3] >> 16) as u16 as i16].map(f32::from);
    X::from([low, high, low, high])
}

/// `cvttps2dq; packssdw x, x`: truncated, then saturated to 16 bits.
#[inline(always)]
pub fn trunc_words(a: X) -> X {
    let w = a.get().map(|x| sse::trunc_i32(x).clamp(i16::MIN.into(), i16::MAX.into()) as u16);
    X::from_words(from_fn(|i| w[i % 4]))
}

/// `blendps a, b, imm`: lane `i` from `b` where bit `i` of `IMM` is set.
#[inline(always)]
pub fn blend<const IMM: i32>(a: X, b: X) -> X {
    X(from_fn(|i| if IMM >> i & 1 != 0 { b.0[i] } else { a.0[i] }))
}

/// `shufps a, b, imm`.
#[inline(always)]
pub fn shuf<const IMM: i32>(a: X, b: X) -> X {
    let i = IMM as usize;
    X([a.0[i & 3], a.0[i >> 2 & 3], b.0[i >> 4 & 3], b.0[i >> 6 & 3]])
}

/// `insertps a, b, 30h`: lane 3 of `a` becomes lane 0 of `b`.
#[inline(always)]
pub fn lane3_from_lane0(a: X, b: X) -> X {
    X([a.0[0], a.0[1], a.0[2], b.0[0]])
}

/// `cvtps2ph` with mode 3 (toward zero), the first lane.
#[inline(always)]
pub fn half(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = (bits >> 16) as u16 & 0x8000;
    let size = bits & 0x7FFF_FFFF;
    let part = size & 0x7F_FFFF;
    sign | match size {
        // NaN: quiet, with the upper bits of its payload; infinity.
        0x7F80_0001.. => 0x7E00 | (part >> 13) as u16,
        0x7F80_0000 => 0x7C00,
        // Past the largest half float: that one.
        0x4780_0000.. => 0x7BFF,
        // The exponent's bias from 127 to 15.
        0x3880_0000.. => ((size - 0x3800_0000) >> 13) as u16,
        // Below the smallest normal half float, down to 0.
        0x3380_0000.. => ((part | 0x80_0000) >> (126 - (size >> 23))) as u16,
        _ => 0,
    }
}

/// `cvtph2ps`, the first lane: a half float made single.
#[inline(always)]
pub fn unhalf(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let size = u32::from(h & 0x7FFF);
    let bits = match size {
        0x7C01.. => 0x7FC0_0000 | (size & 0x3FF) << 13,
        0x7C00 => 0x7F80_0000,
        0x400.. => (size << 13) + 0x3800_0000,
        // Whole steps of 2^-24.
        _ => (size as f32 * f32::from_bits(0x3380_0000)).to_bits(),
    };
    f32::from_bits(sign | bits)
}

/// `rsqrtss`: the approximate reciprocal square root.
#[inline(always)]
pub fn rsqrt(x: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{_mm_cvtss_f32, _mm_rsqrt_ss, _mm_set_ss};
        // SAFETY: SSE, which every x86-64 processor has.
        unsafe { _mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(x))) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        1.0 / x.sqrt()
    }
}

/// `sqrtss`.
#[inline(always)]
pub fn sqrt(x: f32) -> f32 {
    x.sqrt()
}

#[cfg(test)]
#[path = "tests/vec.rs"]
mod tests;
