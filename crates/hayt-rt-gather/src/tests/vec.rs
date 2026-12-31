use super::*;

#[test]
fn the_upper_words_are_signed_and_repeated() {
    let mut b = [0u8; 16];
    b[8..10].copy_from_slice(&3i16.to_le_bytes());
    b[10..12].copy_from_slice(&(-4i16).to_le_bytes());
    b[12..14].copy_from_slice(&5i16.to_le_bytes());
    b[14..16].copy_from_slice(&(-6i16).to_le_bytes());
    assert_eq!(upper_words(X::from_bytes(b)).get(), [5.0, -6.0, 5.0, -6.0]);
}

#[test]
fn truncated_words_saturate() {
    let w = trunc_words(X::from([2.9, -70000.0, 40000.0, -1.5])).bytes();
    let word = |i: usize| i16::from_le_bytes([w[2 * i], w[2 * i + 1]]);
    assert_eq!([word(0), word(1), word(2), word(3)], [2, i16::MIN, i16::MAX, -1]);
    assert_eq!([word(4), word(5)], [2, i16::MIN]);
}

#[test]
fn shuffles_and_blends_pick_the_instructions_lanes() {
    let a = X::from([0.0, 1.0, 2.0, 3.0]);
    let b = X::from([4.0, 5.0, 6.0, 7.0]);
    assert_eq!(shuf::<0x33>(a, b).get(), [3.0, 0.0, 7.0, 4.0]);
    assert_eq!(shuf::<0x8F>(a, b).get(), [3.0, 3.0, 4.0, 6.0]);
    assert_eq!(blend::<3>(a, b).get(), [4.0, 5.0, 2.0, 3.0]);
    assert_eq!(lane3_from_lane0(a, b).get(), [0.0, 1.0, 2.0, 4.0]);
}

#[test]
fn half_floats_go_toward_zero_and_come_back() {
    for (x, h) in [(1.0f32, 0x3C00u16), (-2.0, 0xC000), (65519.9, 0x7BFF), (1.0e9, 0x7BFF), (0.1, 0x2E66), (5.96e-8, 0), (5.97e-8, 1), (-0.0, 0x8000)] {
        assert_eq!(half(x), h, "{x}");
    }
    for h in (0..=u16::MAX).filter(|h| h & 0x7FFF <= 0x7C00) {
        assert_eq!(half(unhalf(h)), h);
    }
}

/// With either estimate the refined numbers are within a few last bits of
/// the exact ones: what an ARM64 build and an x86-64 one can differ by.
#[test]
fn a_refined_estimate_is_the_quotient_but_for_the_last_bits() {
    for i in 1..20_000u32 {
        let x = i as f32 * 0.37;
        let r = rcp(X::splat(x)).get()[0];
        let r = sse::fma(sse::fma(-x, r, 1.0), r, r);
        assert!((r * x - 1.0).abs() < 4.0e-7, "1 / {x}: {r}");
        let y = rsqrt(x);
        let y = sse::fma(sse::fma(y * y * x, -0.5, 0.5), y, y);
        assert!((y * y * x - 1.0).abs() < 1.0e-6, "1 / root {x}: {y}");
    }
}

/// Each function beside the instruction it is named after.
#[cfg(target_arch = "x86_64")]
mod beside {
    use core::arch::x86_64::*;

    use super::super::*;

    fn m(x: X) -> __m128 {
        let v = x.get();
        // SAFETY: SSE; 16 bytes of ours.
        unsafe { _mm_loadu_ps(v.as_ptr()) }
    }

    /// Equal bits, or a NaN in both: which NaN depends on the order of the operands.
    fn same(what: &str, ours: X, theirs: __m128) {
        let mut t = [0.0f32; 4];
        // SAFETY: SSE; 16 bytes of ours.
        unsafe { _mm_storeu_ps(t.as_mut_ptr(), theirs) };
        let o = ours.get();
        for i in 0..4 {
            assert!(o[i].to_bits() == t[i].to_bits() || (o[i].is_nan() && t[i].is_nan()), "{what} {i}: {o:?} {t:?}");
        }
    }

    #[target_feature(enable = "sse4.1,fma,f16c")]
    fn all(a: X, b: X, c: X) {
        let (x, y, z) = (m(a), m(b), m(c));
        same("add", add(a, b), _mm_add_ps(x, y));
        same("sub", sub(a, b), _mm_sub_ps(x, y));
        same("mul", mul(a, b), _mm_mul_ps(x, y));
        same("fmadd", fmadd(a, b, c), _mm_fmadd_ps(x, y, z));
        same("fnmadd", fnmadd(a, b, c), _mm_fnmadd_ps(x, y, z));
        same("max", max(a, b), _mm_max_ps(x, y));
        same("abs", abs(a), _mm_and_ps(x, _mm_castsi128_ps(_mm_set1_epi32(0x7FFF_FFFF))));
        same("trunc", trunc(a), _mm_round_ps::<3>(x));
        let (i, j) = (_mm_castps_si128(x), _mm_castps_si128(y));
        assert_eq!(sub_words(a, b).bytes(), raw(_mm_sub_epi16(i, j)));
        let f = _mm_cvtepi32_ps(_mm_srai_epi32::<16>(_mm_unpackhi_epi16(i, i)));
        same("upper_words", upper_words(a), _mm_castpd_ps(_mm_shuffle_pd::<3>(_mm_castps_pd(f), _mm_castps_pd(f))));
        let t = _mm_cvttps_epi32(x);
        assert_eq!(trunc_words(a).bytes(), raw(_mm_packs_epi32(t, t)));
        assert_eq!(blend::<8>(a, b).bytes(), raw(_mm_castps_si128(_mm_blend_ps::<8>(x, y))));
        assert_eq!(shuf::<0x8F>(a, b).bytes(), raw(_mm_castps_si128(_mm_shuffle_ps::<0x8F>(x, y))));
        assert_eq!(lane3_from_lane0(a, b).bytes(), raw(_mm_castps_si128(_mm_insert_ps::<0x30>(x, y))));
        let h = a.get()[0];
        assert_eq!(half(h), _mm_extract_epi16::<0>(_mm_cvtps_ph::<3>(_mm_set_ss(h))) as u16, "{h:e}");
    }

    fn raw(x: __m128i) -> [u8; 16] {
        let mut v = [0u8; 16];
        // SAFETY: SSE2; 16 bytes of ours.
        unsafe { _mm_storeu_si128(v.as_mut_ptr().cast(), x) };
        v
    }

    #[target_feature(enable = "f16c")]
    fn every_half() {
        for h in 0..=u16::MAX {
            let theirs = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h.into())));
            assert_eq!(unhalf(h).to_bits(), theirs.to_bits(), "{h:#x}");
        }
    }

    #[test]
    fn the_bits_are_the_instructions() {
        if !(is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("sse4.1")) {
            return;
        }
        let mut n = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            n ^= n << 13;
            n ^= n >> 7;
            n ^= n << 17;
            (n >> 16) as u32
        };
        for round in 0..300_000 {
            // Any bits, numbers of a scene's size, and numbers about where half floats begin and end.
            let mut one = || match round % 3 {
                0 => next(),
                1 => (next() as i32 as f32 / 65536.0).to_bits(),
                _ => next() & 0x807F_FFFF | (100 + next() % 48) << 23,
            };
            let mut four = || X(from_fn(|_| one()));
            let (a, b, c) = (four(), four(), four());
            // SAFETY: just asked for.
            unsafe { all(a, b, c) };
        }
        // SAFETY: just asked for.
        unsafe { every_half() };
    }
}
