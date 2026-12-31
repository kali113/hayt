// SPDX-License-Identifier: MIT OR Apache-2.0
//! The AVX2 intrinsics `avx2.rs` uses, on ARM64 NEON: a 256-bit vector is two
//! 128-bit ones, so the same lane decoder runs on Apple silicon. Each function
//! keeps the x86 meaning, per 128-bit half where AVX2 works per half.
#![allow(non_camel_case_types)]

// `arm64ec` gets the same intrinsics under this name.
use core::arch::aarch64::*;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct __m128i(uint8x16_t);
#[derive(Clone, Copy)]
#[repr(C)]
pub struct __m256i([uint8x16_t; 2]);

/// A two-operand lane operation on both halves, the bytes seen as `$from`.
macro_rules! binary {
    ($name:ident, $from:ident, $to:ident, |$a:ident, $b:ident| $op:expr) => {
        #[inline(always)]
        pub fn $name(x: __m256i, y: __m256i) -> __m256i {
            // SAFETY: NEON is part of every ARM64 target.
            let half = |x: uint8x16_t, y: uint8x16_t| unsafe {
                let ($a, $b) = ($from(x), $from(y));
                $to($op)
            };
            __m256i([half(x.0[0], y.0[0]), half(x.0[1], y.0[1])])
        }
    };
}

#[inline(always)]
unsafe fn same(a: uint8x16_t) -> uint8x16_t {
    a
}

binary!(_mm256_and_si256, same, same, |a, b| vandq_u8(a, b));
binary!(_mm256_andnot_si256, same, same, |a, b| vbicq_u8(b, a));
binary!(_mm256_or_si256, same, same, |a, b| vorrq_u8(a, b));
binary!(_mm256_xor_si256, same, same, |a, b| veorq_u8(a, b));
binary!(_mm256_add_epi16, vreinterpretq_u16_u8, vreinterpretq_u8_u16, |a, b| vaddq_u16(a, b));
binary!(_mm256_sub_epi16, vreinterpretq_u16_u8, vreinterpretq_u8_u16, |a, b| vsubq_u16(a, b));
binary!(_mm256_sub_epi32, vreinterpretq_u32_u8, vreinterpretq_u8_u32, |a, b| vsubq_u32(a, b));
binary!(_mm256_subs_epu16, vreinterpretq_u16_u8, vreinterpretq_u8_u16, |a, b| vqsubq_u16(a, b));
binary!(_mm256_max_epu16, vreinterpretq_u16_u8, vreinterpretq_u8_u16, |a, b| vmaxq_u16(a, b));
binary!(_mm256_min_epu16, vreinterpretq_u16_u8, vreinterpretq_u8_u16, |a, b| vminq_u16(a, b));
binary!(_mm256_mullo_epi16, vreinterpretq_u16_u8, vreinterpretq_u8_u16, |a, b| vmulq_u16(a, b));
binary!(_mm256_mulhi_epu16, vreinterpretq_u16_u8, vreinterpretq_u8_u16, |a, b| vuzp2q_u16(
    vreinterpretq_u16_u32(vmull_u16(vget_low_u16(a), vget_low_u16(b))),
    vreinterpretq_u16_u32(vmull_high_u16(a, b))
));
binary!(_mm256_cmpeq_epi16, vreinterpretq_u16_u8, vreinterpretq_u8_u16, |a, b| vceqq_u16(a, b));
binary!(_mm256_cmpeq_epi32, vreinterpretq_u32_u8, vreinterpretq_u8_u32, |a, b| vceqq_u32(a, b));
binary!(_mm256_cmpgt_epi16, vreinterpretq_s16_u8, vreinterpretq_u8_u16, |a, b| vcgtq_s16(a, b));
binary!(_mm256_unpacklo_epi16, vreinterpretq_u16_u8, vreinterpretq_u8_u16, |a, b| vzip1q_u16(a, b));
binary!(_mm256_unpackhi_epi16, vreinterpretq_u16_u8, vreinterpretq_u8_u16, |a, b| vzip2q_u16(a, b));
binary!(_mm256_unpacklo_epi32, vreinterpretq_u32_u8, vreinterpretq_u8_u32, |a, b| vzip1q_u32(a, b));
binary!(_mm256_unpackhi_epi32, vreinterpretq_u32_u8, vreinterpretq_u8_u32, |a, b| vzip2q_u32(a, b));
binary!(_mm256_unpacklo_epi64, vreinterpretq_u64_u8, vreinterpretq_u8_u64, |a, b| vzip1q_u64(a, b));
binary!(_mm256_unpackhi_epi64, vreinterpretq_u64_u8, vreinterpretq_u8_u64, |a, b| vzip2q_u64(a, b));
binary!(_mm256_packs_epi16, vreinterpretq_s16_u8, vreinterpretq_u8_s8, |a, b| vqmovn_high_s16(
    vqmovn_s16(a),
    b
));
binary!(_mm256_packus_epi16, vreinterpretq_s16_u8, same, |a, b| vqmovun_high_s16(
    vqmovun_s16(a),
    b
));
// Zero where the index has its top bit set: `tbl` reads zero past 15.
binary!(_mm256_shuffle_epi8, same, same, |a, b| vqtbl1q_u8(a, vandq_u8(b, vdupq_n_u8(0x8f))));

#[inline(always)]
pub fn _mm256_blendv_epi8(a: __m256i, b: __m256i, mask: __m256i) -> __m256i {
    // SAFETY: NEON is part of every ARM64 target.
    let half = |i: usize| unsafe {
        vbslq_u8(vcltzq_s8(vreinterpretq_s8_u8(mask.0[i])), b.0[i], a.0[i])
    };
    __m256i([half(0), half(1)])
}

#[inline(always)]
pub fn _mm256_slli_epi16<const N: i32>(a: __m256i) -> __m256i {
    // SAFETY: NEON is part of every ARM64 target.
    __m256i(a.0.map(|v| unsafe {
        vreinterpretq_u8_u16(vshlq_u16(vreinterpretq_u16_u8(v), vdupq_n_s16(N as i16)))
    }))
}

#[inline(always)]
pub fn _mm256_srli_epi16<const N: i32>(a: __m256i) -> __m256i {
    // SAFETY: NEON is part of every ARM64 target.
    __m256i(a.0.map(|v| unsafe {
        vreinterpretq_u8_u16(vshlq_u16(vreinterpretq_u16_u8(v), vdupq_n_s16(-N as i16)))
    }))
}

#[inline(always)]
pub fn _mm256_movemask_epi8(a: __m256i) -> i32 {
    const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: NEON is part of every ARM64 target; BITS holds 16 bytes.
    unsafe {
        let bits = vld1q_u8(BITS.as_ptr());
        let top = |v| vandq_u8(vreinterpretq_u8_s8(vshrq_n_s8::<7>(vreinterpretq_s8_u8(v))), bits);
        let p = vpaddq_u8(top(a.0[0]), top(a.0[1]));
        let p = vpaddq_u8(p, p);
        let p = vpaddq_u8(p, p);
        vgetq_lane_u32::<0>(vreinterpretq_u32_u8(p)) as i32
    }
}

/// The qwords in the order `IMM` names, two bits each.
#[inline(always)]
pub fn _mm256_permute4x64_epi64<const IMM: i32>(a: __m256i) -> __m256i {
    // SAFETY: two 128-bit vectors are four u64.
    unsafe {
        let q: [u64; 4] = core::mem::transmute(a);
        core::mem::transmute::<[u64; 4], __m256i>(std::array::from_fn(|i| {
            q[(IMM >> (2 * i) & 3) as usize]
        }))
    }
}

#[inline(always)]
pub fn _mm256_testz_si256(a: __m256i, b: __m256i) -> i32 {
    // SAFETY: NEON is part of every ARM64 target.
    unsafe {
        let both = vorrq_u8(vandq_u8(a.0[0], b.0[0]), vandq_u8(a.0[1], b.0[1]));
        i32::from(vmaxvq_u32(vreinterpretq_u32_u8(both)) == 0)
    }
}

/// The low 8 bytes into the low half as u16, the high 8 into the high half.
#[inline(always)]
pub fn _mm256_cvtepu8_epi16(a: __m128i) -> __m256i {
    // SAFETY: NEON is part of every ARM64 target.
    unsafe {
        __m256i([
            vreinterpretq_u8_u16(vmovl_u8(vget_low_u8(a.0))),
            vreinterpretq_u8_u16(vmovl_high_u8(a.0)),
        ])
    }
}

#[inline(always)]
fn from_array<T: Copy, const N: usize>(a: [T; N]) -> __m256i {
    const { assert!(core::mem::size_of::<[T; N]>() == 32) };
    // SAFETY: 32 bytes of plain integers, of the vector's size.
    unsafe { core::mem::transmute_copy(&a) }
}

#[inline(always)]
pub fn _mm256_setzero_si256() -> __m256i {
    from_array([0u64; 4])
}

#[inline(always)]
pub fn _mm256_set1_epi16(v: i16) -> __m256i {
    from_array([v; 16])
}

#[inline(always)]
pub fn _mm256_set1_epi32(v: i32) -> __m256i {
    from_array([v; 8])
}

#[inline(always)]
pub fn _mm256_set1_epi64x(v: i64) -> __m256i {
    from_array([v; 4])
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn _mm256_setr_epi16(
    a: i16, b: i16, c: i16, d: i16, e: i16, f: i16, g: i16, h: i16,
    i: i16, j: i16, k: i16, l: i16, m: i16, n: i16, o: i16, p: i16,
) -> __m256i {
    from_array([a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p])
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn _mm256_setr_epi32(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32, g: i32, h: i32) -> __m256i {
    from_array([a, b, c, d, e, f, g, h])
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn _mm256_setr_epi8(
    a: i8, b: i8, c: i8, d: i8, e: i8, f: i8, g: i8, h: i8,
    i: i8, j: i8, k: i8, l: i8, m: i8, n: i8, o: i8, p: i8,
    q: i8, r: i8, s: i8, t: i8, u: i8, v: i8, w: i8, x: i8,
    y: i8, z: i8, a1: i8, b1: i8, c1: i8, d1: i8, e1: i8, f1: i8,
) -> __m256i {
    from_array([
        a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t, u, v, w, x, y, z, a1, b1, c1,
        d1, e1, f1,
    ])
}

/// # Safety
///
/// `p` must be readable for 32 bytes.
#[inline(always)]
pub unsafe fn _mm256_load_si256(p: *const __m256i) -> __m256i {
    // SAFETY: the caller's; `ld1` needs no more than byte alignment.
    unsafe { __m256i([vld1q_u8(p.cast()), vld1q_u8(p.cast::<u8>().add(16))]) }
}

/// # Safety
///
/// `p` must be writable for 32 bytes.
#[inline(always)]
pub unsafe fn _mm256_storeu_si256(p: *mut __m256i, a: __m256i) {
    // SAFETY: the caller's.
    unsafe {
        vst1q_u8(p.cast(), a.0[0]);
        vst1q_u8(p.cast::<u8>().add(16), a.0[1]);
    }
}

/// # Safety
///
/// `p` must be writable for 32 bytes.
#[inline(always)]
pub unsafe fn _mm256_store_si256(p: *mut __m256i, a: __m256i) {
    // SAFETY: the caller's.
    unsafe { _mm256_storeu_si256(p, a) }
}

/// # Safety
///
/// `p` must be writable for 16 bytes.
#[inline(always)]
pub unsafe fn _mm_storeu_si128(p: *mut __m128i, a: __m128i) {
    // SAFETY: the caller's.
    unsafe { vst1q_u8(p.cast(), a.0) }
}

#[inline(always)]
pub fn _mm256_castsi256_si128(a: __m256i) -> __m128i {
    __m128i(a.0[0])
}

#[inline(always)]
pub fn _mm256_extracti128_si256<const IMM: i32>(a: __m256i) -> __m128i {
    __m128i(a.0[(IMM & 1) as usize])
}

#[inline(always)]
pub fn _mm_setzero_si128() -> __m128i {
    // SAFETY: NEON is part of every ARM64 target.
    unsafe { __m128i(vdupq_n_u8(0)) }
}

#[inline(always)]
pub fn _mm_set_epi64x(high: i64, low: i64) -> __m128i {
    // SAFETY: two u64 are one 128-bit vector.
    unsafe { core::mem::transmute::<[i64; 2], __m128i>([low, high]) }
}

#[inline(always)]
pub fn _mm_unpacklo_epi8(a: __m128i, b: __m128i) -> __m128i {
    // SAFETY: NEON is part of every ARM64 target.
    unsafe { __m128i(vzip1q_u8(a.0, b.0)) }
}

#[inline(always)]
pub fn _mm_unpackhi_epi8(a: __m128i, b: __m128i) -> __m128i {
    // SAFETY: NEON is part of every ARM64 target.
    unsafe { __m128i(vzip2q_u8(a.0, b.0)) }
}
