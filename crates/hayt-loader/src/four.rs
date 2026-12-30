//! Four numbers of 32 bits (or two of 64) at a time, the same sums on ARM64 and on x86-64.
//!
//! The title's processor code that Hayt replaces ([`crate::mixer_math`], [`crate::hidden_check`],
//! [`crate::bone_matrices`]) is written once in these. On ARM64 and ARM64EC they are NEON, which every Apple chip has; on
//! x86-64 they are SSE4.1 and FMA. The answers are the x86 instructions' on both, also for a NaN or two zeros, but for
//! [`F4::over_one`].
//!
//! On x86-64 whoever uses them is compiled for AVX2 and FMA and runs only where [`supported`] says so; on ARM64 nothing
//! is asked.

#[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Whether this processor has what the numbers need.
pub(crate) fn supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    true
}

/// One body for both processors: `$x86` on x86-64, `$arm` on ARM64.
macro_rules! either {
    ($x86:expr, $arm:expr) => {{
        #[cfg(target_arch = "x86_64")]
        // SAFETY: AVX2 and FMA are there ([`supported`], asked before anything of ours is put in place).
        #[allow(unused_unsafe)]
        let value = unsafe { $x86 };
        #[cfg(not(target_arch = "x86_64"))]
        // SAFETY: NEON is there on every ARM64 processor.
        #[allow(unused_unsafe)]
        let value = unsafe { $arm };
        value
    }};
}

#[cfg(target_arch = "x86_64")]
type Raw = __m128;
#[cfg(not(target_arch = "x86_64"))]
type Raw = float32x4_t;
#[cfg(target_arch = "x86_64")]
type RawMask = __m128;
#[cfg(not(target_arch = "x86_64"))]
type RawMask = uint32x4_t;
#[cfg(target_arch = "x86_64")]
type RawTwo = __m128d;
#[cfg(not(target_arch = "x86_64"))]
type RawTwo = float64x2_t;

/// Four numbers of 32 bits.
#[derive(Clone, Copy)]
pub(crate) struct F4(Raw);

/// Yes or no for each of four numbers.
#[derive(Clone, Copy)]
pub(crate) struct Mask(RawMask);

/// Two numbers of 64 bits.
#[derive(Clone, Copy)]
pub(crate) struct D2(RawTwo);

impl F4 {
    #[inline(always)]
    pub(crate) fn new(n: [f32; 4]) -> Self {
        // SAFETY: four numbers of ours.
        unsafe { Self::load(n.as_ptr()) }
    }

    #[inline(always)]
    pub(crate) fn splat(n: f32) -> Self {
        Self(either!(_mm_set1_ps(n), vdupq_n_f32(n)))
    }

    /// # Safety
    /// Four numbers at `at`, at any address.
    #[inline(always)]
    pub(crate) unsafe fn load(at: *const f32) -> Self {
        // SAFETY: the caller's promise.
        Self(either!(_mm_loadu_ps(at), vld1q_f32(at)))
    }

    /// # Safety
    /// Room for four numbers at `at`, at any address.
    #[inline(always)]
    pub(crate) unsafe fn store(self, at: *mut f32) {
        // SAFETY: the caller's promise.
        either!(_mm_storeu_ps(at, self.0), vst1q_f32(at, self.0));
    }

    #[inline(always)]
    pub(crate) fn array(self) -> [f32; 4] {
        let mut n = [0.0; 4];
        // SAFETY: four numbers of ours.
        unsafe { self.store(n.as_mut_ptr()) };
        n
    }

    /// Number `N`, four times.
    #[inline(always)]
    pub(crate) fn lane<const N: i32>(self) -> Self {
        const { assert!(N >= 0 && N < 4) };
        Self(either!(
            match N {
                0 => _mm_shuffle_ps::<0x00>(self.0, self.0),
                1 => _mm_shuffle_ps::<0x55>(self.0, self.0),
                2 => _mm_shuffle_ps::<0xaa>(self.0, self.0),
                _ => _mm_shuffle_ps::<0xff>(self.0, self.0),
            },
            vdupq_laneq_f32::<N>(self.0)
        ))
    }

    /// `[1, 2, 0, 3]` of the four.
    #[inline(always)]
    pub(crate) fn yzx(self) -> Self {
        Self(either!(_mm_shuffle_ps::<0xc9>(self.0, self.0), {
            let turned = vextq_f32::<1>(self.0, self.0); // 1 2 3 0
            vcopyq_laneq_f32::<3, 3>(vcopyq_laneq_f32::<2, 0>(turned, self.0), self.0)
        }))
    }

    /// `[2, 0, 1, 3]` of the four.
    #[inline(always)]
    pub(crate) fn zxy(self) -> Self {
        Self(either!(_mm_shuffle_ps::<0xd2>(self.0, self.0), {
            let turned = vextq_f32::<3>(self.0, self.0); // 3 0 1 2
            vcopyq_laneq_f32::<3, 3>(vcopyq_laneq_f32::<0, 2>(turned, self.0), self.0)
        }))
    }

    /// The first three of these and `last`'s last.
    #[inline(always)]
    pub(crate) fn with_last(self, last: Self) -> Self {
        Self(either!(_mm_blend_ps::<8>(self.0, last.0), vcopyq_laneq_f32::<3, 3>(self.0, last.0)))
    }

    /// These, but the third from `third`.
    #[inline(always)]
    pub(crate) fn with_third(self, third: Self) -> Self {
        Self(either!(_mm_blend_ps::<4>(self.0, third.0), vcopyq_laneq_f32::<2, 2>(self.0, third.0)))
    }

    /// These, but the second from `second`.
    #[inline(always)]
    pub(crate) fn with_second(self, second: Self) -> Self {
        Self(either!(_mm_blend_ps::<2>(self.0, second.0), vcopyq_laneq_f32::<1, 1>(self.0, second.0)))
    }

    /// These, but the first from `first`.
    #[inline(always)]
    pub(crate) fn with_first(self, first: Self) -> Self {
        Self(either!(_mm_blend_ps::<1>(self.0, first.0), vcopyq_laneq_f32::<0, 0>(self.0, first.0)))
    }

    /// `[a0, b0, a1, b1]`.
    #[inline(always)]
    pub(crate) fn zip_low(self, b: Self) -> Self {
        Self(either!(_mm_unpacklo_ps(self.0, b.0), vzip1q_f32(self.0, b.0)))
    }

    /// `[a2, b2, a3, b3]`.
    #[inline(always)]
    pub(crate) fn zip_high(self, b: Self) -> Self {
        Self(either!(_mm_unpackhi_ps(self.0, b.0), vzip2q_f32(self.0, b.0)))
    }

    /// The four rows as columns.
    #[inline(always)]
    pub(crate) fn turned([a, b, c, d]: [Self; 4]) -> [Self; 4] {
        let (low_ac, high_ac) = (a.zip_low(c), a.zip_high(c));
        let (low_bd, high_bd) = (b.zip_low(d), b.zip_high(d));
        [low_ac.zip_low(low_bd), low_ac.zip_high(low_bd), high_ac.zip_low(high_bd), high_ac.zip_high(high_bd)]
    }

    /// `self * b + c`, rounded once.
    #[inline(always)]
    pub(crate) fn times_plus(self, b: Self, c: Self) -> Self {
        Self(either!(_mm_fmadd_ps(self.0, b.0, c.0), vfmaq_f32(c.0, self.0, b.0)))
    }

    /// `c - self * b`, rounded once.
    #[inline(always)]
    pub(crate) fn times_from(self, b: Self, c: Self) -> Self {
        Self(either!(_mm_fnmadd_ps(self.0, b.0, c.0), vfmsq_f32(c.0, self.0, b.0)))
    }

    /// `self * b - c`, rounded once.
    #[inline(always)]
    pub(crate) fn times_less(self, b: Self, c: Self) -> Self {
        Self(either!(_mm_fmsub_ps(self.0, b.0, c.0), vfmaq_f32(vnegq_f32(c.0), self.0, b.0)))
    }

    /// The smaller, `b` where neither is.
    #[inline(always)]
    pub(crate) fn min(self, b: Self) -> Self {
        Self(either!(_mm_min_ps(self.0, b.0), vbslq_f32(vcltq_f32(self.0, b.0), self.0, b.0)))
    }

    /// The larger, `b` where neither is.
    #[inline(always)]
    pub(crate) fn max(self, b: Self) -> Self {
        Self(either!(_mm_max_ps(self.0, b.0), vbslq_f32(vcgtq_f32(self.0, b.0), self.0, b.0)))
    }

    #[inline(always)]
    pub(crate) fn floor(self) -> Self {
        Self(either!(_mm_round_ps::<{ _MM_FROUND_TO_NEG_INF }>(self.0), vrndmq_f32(self.0)))
    }

    #[inline(always)]
    pub(crate) fn trunc(self) -> Self {
        Self(either!(_mm_round_ps::<{ _MM_FROUND_TO_ZERO }>(self.0), vrndq_f32(self.0)))
    }

    #[inline(always)]
    pub(crate) fn less(self, b: Self) -> Mask {
        Mask(either!(_mm_cmplt_ps(self.0, b.0), vcltq_f32(self.0, b.0)))
    }

    #[inline(always)]
    pub(crate) fn at_most(self, b: Self) -> Mask {
        Mask(either!(_mm_cmple_ps(self.0, b.0), vcleq_f32(self.0, b.0)))
    }

    #[inline(always)]
    pub(crate) fn equals(self, b: Self) -> Mask {
        Mask(either!(_mm_cmpeq_ps(self.0, b.0), vceqq_f32(self.0, b.0)))
    }

    /// 1 over each. On x86-64 the processor's estimate and two Newton steps, as the title does it. How the estimate comes
    /// out under a translator isn't fixed, so on ARM64 it is the division and one such step, whose answer is the exact
    /// one rounded once or its neighbour. The step makes a NaN of 1/0 and 1/infinity, as the title's do.
    #[inline(always)]
    pub(crate) fn over_one(self) -> Self {
        let one = Self::splat(1.0);
        let step = |near: Self| near.times_less(self, one).times_from(near, near);
        let near = Self(either!(_mm_rcp_ps(self.0), vdivq_f32(one.0, self.0)));
        if cfg!(target_arch = "x86_64") { step(step(near)) } else { step(near) }
    }
}

impl std::ops::Add for F4 {
    type Output = Self;
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Self(either!(_mm_add_ps(self.0, b.0), vaddq_f32(self.0, b.0)))
    }
}

impl std::ops::Sub for F4 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        Self(either!(_mm_sub_ps(self.0, b.0), vsubq_f32(self.0, b.0)))
    }
}

impl std::ops::Mul for F4 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        Self(either!(_mm_mul_ps(self.0, b.0), vmulq_f32(self.0, b.0)))
    }
}

/// Only the sign turns, a zero's too.
impl std::ops::Neg for F4 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self(either!(_mm_xor_ps(self.0, _mm_set1_ps(-0.0)), vnegq_f32(self.0)))
    }
}

impl Mask {
    #[inline(always)]
    pub(crate) fn and(self, b: Self) -> Self {
        Self(either!(_mm_and_ps(self.0, b.0), vandq_u32(self.0, b.0)))
    }

    /// `n` where yes, 0 where no.
    #[inline(always)]
    pub(crate) fn keeps(self, n: F4) -> F4 {
        F4(either!(_mm_and_ps(self.0, n.0), vreinterpretq_f32_u32(vandq_u32(self.0, vreinterpretq_u32_f32(n.0)))))
    }

    /// 0 where yes, `n` where no.
    #[inline(always)]
    pub(crate) fn drops(self, n: F4) -> F4 {
        F4(either!(_mm_andnot_ps(self.0, n.0), vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(n.0), self.0))))
    }

    /// A bit for each, the first the lowest.
    #[inline(always)]
    pub(crate) fn bits(self) -> u32 {
        either!(_mm_movemask_ps(self.0) as u32, {
            const PLACES: [u32; 4] = [1, 2, 4, 8];
            vaddvq_u32(vandq_u32(self.0, vld1q_u32(PLACES.as_ptr())))
        })
    }

    #[inline(always)]
    pub(crate) fn any(self) -> bool {
        either!(_mm_movemask_ps(self.0) != 0, vmaxvq_u32(self.0) != 0)
    }
}

impl D2 {
    #[inline(always)]
    pub(crate) fn new(n: [f64; 2]) -> Self {
        // SAFETY: two numbers of ours.
        Self(either!(_mm_loadu_pd(n.as_ptr()), vld1q_f64(n.as_ptr())))
    }

    /// The first two and the last two of `n`.
    #[inline(always)]
    pub(crate) fn halves(n: F4) -> [Self; 2] {
        [
            Self(either!(_mm_cvtps_pd(n.0), vcvt_f64_f32(vget_low_f32(n.0)))),
            Self(either!(_mm_cvtps_pd(_mm_movehl_ps(n.0, n.0)), vcvt_high_f64_f32(n.0))),
        ]
    }

    /// `[low, high]` with 32 bits a number.
    #[inline(always)]
    pub(crate) fn join([low, high]: [Self; 2]) -> F4 {
        F4(either!(
            _mm_movelh_ps(_mm_cvtpd_ps(low.0), _mm_cvtpd_ps(high.0)),
            vcvt_high_f32_f64(vcvt_f32_f64(low.0), high.0)
        ))
    }

    /// The first, twice; the second, twice.
    #[inline(always)]
    pub(crate) fn each(self) -> [Self; 2] {
        [
            Self(either!(_mm_unpacklo_pd(self.0, self.0), vdupq_laneq_f64::<0>(self.0))),
            Self(either!(_mm_unpackhi_pd(self.0, self.0), vdupq_laneq_f64::<1>(self.0))),
        ]
    }

    /// `self * b + c`, rounded once.
    #[inline(always)]
    pub(crate) fn times_plus(self, b: Self, c: Self) -> Self {
        Self(either!(_mm_fmadd_pd(self.0, b.0, c.0), vfmaq_f64(c.0, self.0, b.0)))
    }
}

impl std::ops::Mul for D2 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        Self(either!(_mm_mul_pd(self.0, b.0), vmulq_f64(self.0, b.0)))
    }
}

/// Asks for the memory at `at` early. Reads nothing: any address will do.
#[inline(always)]
pub(crate) fn ask_for(at: usize) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a hint; no address faults.
    unsafe {
        _mm_prefetch::<_MM_HINT_T0>(at as *const i8);
    }
    #[cfg(not(target_arch = "x86_64"))]
    // SAFETY: a hint; no address faults.
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{}]", in(reg) at, options(nostack, preserves_flags, readonly));
    }
}

/// Eight neighbouring samples of 16 bits.
#[derive(Clone, Copy)]
pub(crate) struct Samples(#[cfg(target_arch = "x86_64")] __m128i, #[cfg(not(target_arch = "x86_64"))] int8x16_t);

impl Samples {
    /// # Safety
    /// Eight samples at `at`.
    #[inline(always)]
    pub(crate) unsafe fn load(at: *const i16) -> Self {
        // SAFETY: the caller's promise.
        Self(either!(_mm_loadu_si128(at.cast()), vld1q_s8(at.cast())))
    }

    /// For the four places `whole` (whole numbers), the first of which is where the eight start: each one's sample and
    /// the one after it.
    #[inline(always)]
    pub(crate) fn pairs(self, whole: Whole) -> [F4; 2] {
        // Of each place among the eight, the places of its sample's bytes and of the next one's.
        either!(
            {
                let place = _mm_sub_epi32(whole.0, _mm_shuffle_epi32::<0>(whole.0));
                let bytes = _mm_add_epi32(_mm_mullo_epi32(place, _mm_set1_epi32(0x0202_0202)), _mm_set1_epi32(0x0302_0100));
                let pairs = _mm_shuffle_epi8(self.0, bytes);
                [
                    F4(_mm_cvtepi32_ps(_mm_srai_epi32::<16>(_mm_slli_epi32::<16>(pairs)))),
                    F4(_mm_cvtepi32_ps(_mm_srai_epi32::<16>(pairs))),
                ]
            },
            {
                let place = vsubq_s32(whole.0, vdupq_laneq_s32::<0>(whole.0));
                let bytes = vmlaq_s32(vdupq_n_s32(0x0302_0100), place, vdupq_n_s32(0x0202_0202));
                let pairs = vreinterpretq_s32_s8(vqtbl1q_s8(self.0, vreinterpretq_u8_s32(bytes)));
                [
                    F4(vcvtq_f32_s32(vshrq_n_s32::<16>(vshlq_n_s32::<16>(pairs)))),
                    F4(vcvtq_f32_s32(vshrq_n_s32::<16>(pairs))),
                ]
            }
        )
    }
}

/// Four whole numbers.
#[derive(Clone, Copy)]
pub(crate) struct Whole(#[cfg(target_arch = "x86_64")] __m128i, #[cfg(not(target_arch = "x86_64"))] int32x4_t);

impl Whole {
    /// The whole parts of `n`.
    #[inline(always)]
    pub(crate) fn of(n: F4) -> Self {
        Self(either!(_mm_cvttps_epi32(n.0), vcvtq_s32_f32(n.0)))
    }

    #[inline(always)]
    pub(crate) fn first(self) -> i32 {
        either!(_mm_cvtsi128_si32(self.0), vgetq_lane_s32::<0>(self.0))
    }

    #[inline(always)]
    pub(crate) fn numbers(self) -> F4 {
        F4(either!(_mm_cvtepi32_ps(self.0), vcvtq_f32_s32(self.0)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAN: f32 = f32::NAN;

    fn all(f: impl Fn(f32, f32, f32)) {
        let n = [0.0, -0.0, 1.0, -1.0, 0.1, -2.5, 1.0e-3, 3.4e7, -7.9e12, f32::INFINITY, f32::NEG_INFINITY, NAN];
        for a in n {
            for b in n {
                for c in n {
                    f(a, b, c);
                }
            }
        }
    }

    fn same(got: F4, want: f32) {
        for got in got.array() {
            assert!(got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()), "{got} for {want}");
        }
    }

    #[test]
    fn sums_are_those_of_one_number_at_a_time() {
        if !supported() {
            return;
        }
        all(|a, b, c| {
            let [va, vb, vc] = [a, b, c].map(F4::splat);
            same(va + vb, a + b);
            same(va - vb, a - b);
            same(va * vb, a * b);
            same(-va, -a);
            same(va.times_plus(vb, vc), a.mul_add(b, c));
            same(va.times_from(vb, vc), (-a).mul_add(b, c));
            same(va.times_less(vb, vc), a.mul_add(b, -c));
            same(va.min(vb), if a < b { a } else { b });
            same(va.max(vb), if a > b { a } else { b });
            same(va.floor(), a.floor());
            same(va.trunc(), a.trunc());
            for (mask, want) in [(va.less(vb), a < b), (va.at_most(vb), a <= b), (va.equals(vb), a == b)] {
                assert_eq!(mask.bits(), if want { 15 } else { 0 });
                assert_eq!(mask.any(), want);
                same(mask.keeps(vc), if want { c } else { 0.0 });
                same(mask.drops(vc), if want { 0.0 } else { c });
            }
        });
    }

    #[test]
    fn numbers_go_where_they_say() {
        if !supported() {
            return;
        }
        let (a, b) = (F4::new([0.0, 1.0, 2.0, 3.0]), F4::new([4.0, 5.0, 6.0, 7.0]));
        assert_eq!(a.lane::<0>().array(), [0.0; 4]);
        assert_eq!(a.lane::<1>().array(), [1.0; 4]);
        assert_eq!(a.lane::<2>().array(), [2.0; 4]);
        assert_eq!(a.lane::<3>().array(), [3.0; 4]);
        assert_eq!(a.yzx().array(), [1.0, 2.0, 0.0, 3.0]);
        assert_eq!(a.zxy().array(), [2.0, 0.0, 1.0, 3.0]);
        assert_eq!(a.with_first(b).array(), [4.0, 1.0, 2.0, 3.0]);
        assert_eq!(a.with_second(b).array(), [0.0, 5.0, 2.0, 3.0]);
        assert_eq!(a.with_third(b).array(), [0.0, 1.0, 6.0, 3.0]);
        assert_eq!(a.with_last(b).array(), [0.0, 1.0, 2.0, 7.0]);
        let rows: [F4; 4] = std::array::from_fn(|r| F4::new(std::array::from_fn(|c| (r * 4 + c) as f32)));
        for (c, column) in F4::turned(rows).into_iter().enumerate() {
            assert_eq!(column.array(), std::array::from_fn::<f32, 4, _>(|r| (r * 4 + c) as f32));
        }
        for bits in 0..16u32 {
            let n = F4::new(std::array::from_fn(|i| (bits >> i & 1) as f32));
            assert_eq!(F4::splat(0.0).less(n).bits(), bits);
            assert_eq!(F4::splat(0.0).less(n).any(), bits != 0);
        }
        let [low, high] = D2::halves(b);
        assert_eq!(D2::join([low, high]).array(), b.array());
        let [first, second] = D2::new([2.0, 3.0]).each();
        assert_eq!(D2::join([first * second, first.times_plus(second, first)]).array(), [6.0, 6.0, 8.0, 8.0]);
    }

    #[test]
    fn one_over_a_number_is_within_its_last_bit() {
        if !supported() {
            return;
        }
        let mut bits = 0x3000_0001u32;
        while bits < 0x5000_0000 {
            let n = f32::from_bits(bits);
            for n in [n, -n] {
                let got = F4::splat(n).over_one().array()[0];
                assert!(got.to_bits().abs_diff((1.0 / n).to_bits()) <= 1, "1/{n}: {got}");
            }
            bits += 99_991;
        }
        for n in [0.0, f32::INFINITY, NAN] {
            assert!(F4::splat(n).over_one().array()[0].is_nan(), "1/{n}");
        }
    }
}
