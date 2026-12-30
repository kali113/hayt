//! Guest-side wrapper for the native ARM64 Mast MBI bridge (`hayt_native_mast.dll`).
//!
//! When running under Mast (`hayt_core::under_mast()`) and `HAYT_MAST_NATIVE != "0"`,
//! lazily loads `hayt_native_mast.dll` and dispatches hot pure-Rust / Darwin VM
//! workloads directly to native ARM64 in the shared guest address space.
//! Returns `None` / `false` outside Mast or when the bridge or capability bit is
//! unavailable so callers fall back transparently to their in-guest implementations.

#![cfg_attr(not(windows), allow(dead_code))]

pub const NATIVE_ABI_VERSION: u64 = 1;

pub const OP_VERSION: u32 = 0;
pub const OP_ZLIB_INFLATE: u32 = 1;
pub const OP_BCPACK_INIT: u32 = 2;
pub const OP_BCPACK_DECODE: u32 = 3;
pub const OP_SAFE_COPY: u32 = 4;
pub const OP_HASH_BYTES: u32 = 5;
pub const OP_COPY_AND_HASH_PAGES: u32 = 6;
pub const OP_TEXTURE_WALK: u32 = 7;
pub const OP_MEMCPY: u32 = 8;
pub const OP_MEMMOVE: u32 = 9;
pub const OP_MEMSET: u32 = 10;
pub const OP_SHADOW_SYNC_BATCH: u32 = 11;
pub const OP_SCAN_CHANGED_RANGES: u32 = 12;
pub const OP_DSP_CONVOLVE_BLOCK: u32 = 13;
pub const OP_XMA_OP: u32 = 14;

pub const XMA_OP_CREATE: u32 = 0;
pub const XMA_OP_DECODE: u32 = 1;
pub const XMA_OP_FLUSH: u32 = 2;
pub const XMA_OP_DROP: u32 = 3;

pub const CAP_ZLIB: u64 = 1 << 0;
pub const CAP_BCPACK: u64 = 1 << 1;
pub const CAP_BCPACK_READY: u64 = 1 << 2;
pub const CAP_SAFE_COPY: u64 = 1 << 3;
pub const CAP_HASH_BYTES: u64 = 1 << 4;
pub const CAP_COPY_AND_HASH_PAGES: u64 = 1 << 5;
pub const CAP_TEXTURE_WALK: u64 = 1 << 6;
pub const CAP_MEM_OPS: u64 = 1 << 7;
pub const CAP_SHADOW_SYNC: u64 = 1 << 8;
pub const CAP_SCAN_RANGES: u64 = 1 << 9;
pub const CAP_AUDIO_DSP: u64 = 1 << 10;
pub const CAP_AUDIO_XMA: u64 = 1 << 11;

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct ShadowSyncItem {
    pub src: u64,
    pub dst: u64,
    pub len: u64,
    pub widen: u32,
    pub has_widen: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct ShadowSyncBatchArgs {
    pub items_ptr: u64,
    pub items_len: u64,
    pub changed: u64,
    pub ok: u64,
}

/// Minimum byte length before crossing Mast's MBI trampoline to native ARM64
/// `memcpy` / `memmove` / `memset`. Below this threshold, inline SSE2 loops avoid
/// trampoline overhead and Mast's ERMS `rep movsb` / `rep stosb` fallback.
pub const FAST_MEM_NATIVE_THRESHOLD: usize = 512;

/// Fast `fmodf` core computed in `f64` for finite inputs whose quotient fits in
/// `|x / y| < 2^28` (where `trunc(x/y) * y` is exact in 53-bit IEEE-754 `f64`).
/// Returns `None` outside that domain so callers fall back to the host `fmodf`.
#[inline]
pub fn fast_fmodf_core(x: f32, y: f32) -> Option<f32> {
    let ax = x.to_bits() & 0x7fff_ffff;
    let ay = y.to_bits() & 0x7fff_ffff;
    if ax >= 0x7f80_0000 || ay.wrapping_sub(1) >= 0x7f7f_ffff {
        return None;
    }
    if ax < ay {
        return Some(x);
    }
    if ax == ay {
        return Some(0.0f32.copysign(x));
    }
    let xd = f64::from(x);
    let yd = f64::from(y);
    let q = xd / yd;
    if q.is_nan() || q.abs() >= 268_435_456.0 {
        return None;
    }
    let trunc_q = (q as i64) as f64;
    let mut r = xd - trunc_q * yd;
    let ayd = yd.abs();
    if r.abs() >= ayd {
        r = if r > 0.0 { r - ayd } else { r + ayd };
    }
    if r == 0.0 {
        return Some(0.0f32.copysign(x));
    }
    if (r < 0.0) != x.is_sign_negative() {
        return None;
    }
    Some(r as f32)
}

/// Shared `f64` -> `f32` `2^t` helper using a degree-7 Horner polynomial over
/// `f in [-0.5, 0.5]` (truncation error `< 2e-10`, `< 0.002` ULP of `f32`).
/// Returns `None` outside `[-126.0, 127.0]`.
#[inline(always)]
fn exp2_f64_to_f32(t: f64) -> Option<f32> {
    if !(-126.0..=127.0).contains(&t) {
        return None;
    }
    let k = if t >= 0.0 {
        (t + 0.5) as i32
    } else {
        (t - 0.5) as i32
    };
    let f = t - f64::from(k);
    let u = f * core::f64::consts::LN_2;
    let poly = 1.0
        + u * (1.0
            + u * (0.5
                + u * ((1.0 / 6.0)
                    + u * ((1.0 / 24.0)
                        + u * ((1.0 / 120.0)
                            + u * ((1.0 / 720.0) + u * (1.0 / 5040.0)))))));
    let scale = f64::from_bits(((1023 + k) as u64) << 52);
    Some((poly * scale) as f32)
}

/// Fast `exp2f` core computed in `f64` using a degree-7 Horner polynomial over
/// `f in [-0.5, 0.5]` (truncation error `< 2e-10`, `< 0.002` ULP of `f32`).
/// Returns `None` outside `[-126.0, 127.0]` so callers fall back to host `exp2f`.
#[inline]
pub fn fast_exp2f_core(x: f32) -> Option<f32> {
    exp2_f64_to_f32(f64::from(x))
}

const INV_PIO2: f64 = core::f64::consts::FRAC_2_PI;
const PIO2_1: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);
const PIO2_2: f64 = f64::from_bits(0x3dd0_b461_1a60_0000);
const PIO2_3: f64 = f64::from_bits(0x3ba3_198a_2e03_7073);

#[inline(always)]
fn sin_cos_reduced(x: f64) -> Option<(i64, f64)> {
    if !x.is_finite() || x.abs() >= 1_048_576.0 {
        return None;
    }
    let kd = x * INV_PIO2;
    let k = (if kd >= 0.0 { kd + 0.5 } else { kd - 0.5 }) as i64;
    let kf = k as f64;
    let r = ((x - kf * PIO2_1) - kf * PIO2_2) - kf * PIO2_3;
    Some((k, r))
}

#[inline(always)]
fn sin_poly(r: f64) -> f64 {
    let r2 = r * r;
    let p = 1.0 / 355_687_428_096_000.0;
    let p = p * r2 - 1.0 / 1_307_674_368_000.0;
    let p = p * r2 + 1.0 / 6_227_020_800.0;
    let p = p * r2 - 1.0 / 39_916_800.0;
    let p = p * r2 + 1.0 / 362_880.0;
    let p = p * r2 - 1.0 / 5_040.0;
    let p = p * r2 + 1.0 / 120.0;
    let p = p * r2 - 1.0 / 6.0;
    r + r * r2 * p
}

#[inline(always)]
fn cos_poly(r: f64) -> f64 {
    let r2 = r * r;
    let p = 1.0 / 20_922_789_888_000.0;
    let p = p * r2 - 1.0 / 87_178_291_200.0;
    let p = p * r2 + 1.0 / 479_001_600.0;
    let p = p * r2 - 1.0 / 3_628_800.0;
    let p = p * r2 + 1.0 / 40_320.0;
    let p = p * r2 - 1.0 / 720.0;
    let p = p * r2 + 1.0 / 24.0;
    let p = p * r2 - 0.5;
    1.0 + r2 * p
}

/// Pure-SSE2 `sin(f64)` using 3-term Cody-Waite reduction and degree-17 Taylor.
/// Returns `None` for non-finite inputs or `|x| >= 2^20`.
#[inline(always)]
pub fn fast_sin_core(x: f64) -> Option<f64> {
    if x == 0.0 {
        return Some(x);
    }
    let (k, r) = sin_cos_reduced(x)?;
    Some(match k & 3 {
        0 => sin_poly(r),
        1 => cos_poly(r),
        2 => -sin_poly(r),
        _ => -cos_poly(r),
    })
}

/// Pure-SSE2 `cos(f64)` using 3-term Cody-Waite reduction and degree-16 Taylor.
/// Returns `None` for non-finite inputs or `|x| >= 2^20`.
#[inline(always)]
pub fn fast_cos_core(x: f64) -> Option<f64> {
    if x == 0.0 {
        return Some(1.0);
    }
    let (k, r) = sin_cos_reduced(x)?;
    Some(match k & 3 {
        0 => cos_poly(r),
        1 => -sin_poly(r),
        2 => -cos_poly(r),
        _ => sin_poly(r),
    })
}

#[inline]
pub fn fast_sinf_core(x: f32) -> Option<f32> {
    if x == 0.0 {
        return Some(x);
    }
    fast_sin_core(f64::from(x)).map(|v| v as f32)
}

#[inline]
pub fn fast_cosf_core(x: f32) -> Option<f32> {
    if x == 0.0 {
        return Some(1.0);
    }
    fast_cos_core(f64::from(x)).map(|v| v as f32)
}

#[inline]
pub fn fast_tanf_core(x: f32) -> Option<f32> {
    if x == 0.0 {
        return Some(x);
    }
    let (k, r) = sin_cos_reduced(f64::from(x))?;
    let (s, c) = match k & 3 {
        0 => (sin_poly(r), cos_poly(r)),
        1 => (cos_poly(r), -sin_poly(r)),
        2 => (-sin_poly(r), -cos_poly(r)),
        _ => (-cos_poly(r), sin_poly(r)),
    };
    if c.abs() <= 1e-12 {
        return None;
    }
    Some((s / c) as f32)
}

#[inline]
pub fn fast_expf_core(x: f32) -> Option<f32> {
    if !(-87.0..=88.0).contains(&x) {
        return None;
    }
    let xd = f64::from(x);
    let kd = xd * core::f64::consts::LOG2_E;
    let k = (if kd >= 0.0 { kd + 0.5 } else { kd - 0.5 }) as i32;
    let t = xd - f64::from(k) * core::f64::consts::LN_2;
    let poly = 1.0
        + t * (1.0
            + t * (0.5
                + t * ((1.0 / 6.0)
                    + t * ((1.0 / 24.0)
                        + t * ((1.0 / 120.0)
                            + t * ((1.0 / 720.0) + t * (1.0 / 5040.0)))))));
    let scale = f64::from_bits(((1023 + k) as u64) << 52);
    Some((poly * scale) as f32)
}

#[inline(always)]
fn ln_normal_f32(x: f32) -> Option<(i32, f64)> {
    let bits = x.to_bits();
    if !(0x0080_0000..0x7f80_0000).contains(&bits) {
        return None;
    }
    let mut e = ((bits >> 23) as i32) - 127;
    let mut m_bits = (bits & 0x007f_ffff) | 0x3f80_0000;
    let mut m = f64::from(f32::from_bits(m_bits));
    if m > core::f64::consts::SQRT_2 {
        m_bits = (bits & 0x007f_ffff) | 0x3f00_0000;
        m = f64::from(f32::from_bits(m_bits));
        e += 1;
    }
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let p = 1.0 / 11.0;
    let p = p * u2 + 1.0 / 9.0;
    let p = p * u2 + 1.0 / 7.0;
    let p = p * u2 + 1.0 / 5.0;
    let p = p * u2 + 1.0 / 3.0;
    let p = p * u2 + 1.0;
    Some((e, 2.0 * u * p))
}

#[inline]
pub fn fast_log2f_core(x: f32) -> Option<f32> {
    let (e, ln_m) = ln_normal_f32(x)?;
    Some((f64::from(e) + ln_m * core::f64::consts::LOG2_E) as f32)
}

#[inline]
pub fn fast_logf_core(x: f32) -> Option<f32> {
    let (e, ln_m) = ln_normal_f32(x)?;
    Some((f64::from(e) * core::f64::consts::LN_2 + ln_m) as f32)
}

#[inline]
pub fn fast_log10f_core(x: f32) -> Option<f32> {
    let (e, ln_m) = ln_normal_f32(x)?;
    Some((f64::from(e) * core::f64::consts::LOG10_2 + ln_m * core::f64::consts::LOG10_E) as f32)
}

#[inline]
pub fn fast_powf_core(x: f32, y: f32) -> Option<f32> {
    if y == 0.0 {
        return Some(1.0);
    }
    if x == 1.0 {
        return Some(1.0);
    }
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    if y == 1.0 {
        return Some(x);
    }
    if y == 2.0 {
        let r = x * x;
        return r.is_finite().then_some(r);
    }
    if y == 0.5 && x >= 0.0 {
        return Some(if x == 0.0 { 0.0 } else { x.sqrt() });
    }
    let (e, ln_m) = ln_normal_f32(x)?;
    let t = f64::from(y) * (f64::from(e) + ln_m * core::f64::consts::LOG2_E);
    exp2_f64_to_f32(t)
}

#[inline]
pub fn fast_tan_core(x: f64) -> Option<f64> {
    if x == 0.0 {
        return Some(x);
    }
    let s = fast_sin_core(x)?;
    let c = fast_cos_core(x)?;
    (c.abs() >= 1e-3).then_some(s / c)
}

#[inline]
pub fn fast_modff_core(x: f32) -> Option<(f32, f32)> {
    if !x.is_finite() {
        return None;
    }
    if x == 0.0 {
        return Some((x, x));
    }
    if x.abs() >= 8_388_608.0 {
        return Some((0.0f32.copysign(x), x));
    }
    let int = (x as i32) as f32;
    let frac = x - int;
    Some((frac.copysign(x), int.copysign(x)))
}

#[inline]
pub fn fast_modf_core(x: f64) -> Option<(f64, f64)> {
    if !x.is_finite() {
        return None;
    }
    if x == 0.0 {
        return Some((x, x));
    }
    if x.abs() >= 4_503_599_627_370_496.0 {
        return Some((0.0f64.copysign(x), x));
    }
    let int = (x as i64) as f64;
    let frac = x - int;
    Some((frac.copysign(x), int.copysign(x)))
}

// --- Pure in-guest qsort / bsearch / ASCII string / C-locale ctype ---

#[inline(always)]
unsafe fn swap_elems(a: *mut u8, b: *mut u8, size: usize) {
    if a == b {
        return;
    }
    // SAFETY: Caller guarantees `a` and `b` are valid pointers to `size` bytes.
    unsafe {
        match size {
            8 => {
                let va = a.cast::<u64>().read_unaligned();
                let vb = b.cast::<u64>().read_unaligned();
                a.cast::<u64>().write_unaligned(vb);
                b.cast::<u64>().write_unaligned(va);
            }
            4 => {
                let va = a.cast::<u32>().read_unaligned();
                let vb = b.cast::<u32>().read_unaligned();
                a.cast::<u32>().write_unaligned(vb);
                b.cast::<u32>().write_unaligned(va);
            }
            16 => {
                let va0 = a.cast::<u64>().read_unaligned();
                let va1 = a.add(8).cast::<u64>().read_unaligned();
                let vb0 = b.cast::<u64>().read_unaligned();
                let vb1 = b.add(8).cast::<u64>().read_unaligned();
                a.cast::<u64>().write_unaligned(vb0);
                a.add(8).cast::<u64>().write_unaligned(vb1);
                b.cast::<u64>().write_unaligned(va0);
                b.add(8).cast::<u64>().write_unaligned(va1);
            }
            24 => {
                let va0 = a.cast::<u64>().read_unaligned();
                let va1 = a.add(8).cast::<u64>().read_unaligned();
                let va2 = a.add(16).cast::<u64>().read_unaligned();
                let vb0 = b.cast::<u64>().read_unaligned();
                let vb1 = b.add(8).cast::<u64>().read_unaligned();
                let vb2 = b.add(16).cast::<u64>().read_unaligned();
                a.cast::<u64>().write_unaligned(vb0);
                a.add(8).cast::<u64>().write_unaligned(vb1);
                a.add(16).cast::<u64>().write_unaligned(vb2);
                b.cast::<u64>().write_unaligned(va0);
                b.add(8).cast::<u64>().write_unaligned(va1);
                b.add(16).cast::<u64>().write_unaligned(va2);
            }
            32 => {
                let mut off = 0usize;
                while off < 32 {
                    let va = a.add(off).cast::<u64>().read_unaligned();
                    let vb = b.add(off).cast::<u64>().read_unaligned();
                    a.add(off).cast::<u64>().write_unaligned(vb);
                    b.add(off).cast::<u64>().write_unaligned(va);
                    off += 8;
                }
            }
            _ => {
                let mut off = 0usize;
                while off + 16 <= size {
                    let va0 = a.add(off).cast::<u64>().read_unaligned();
                    let va1 = a.add(off + 8).cast::<u64>().read_unaligned();
                    let vb0 = b.add(off).cast::<u64>().read_unaligned();
                    let vb1 = b.add(off + 8).cast::<u64>().read_unaligned();
                    a.add(off).cast::<u64>().write_unaligned(vb0);
                    a.add(off + 8).cast::<u64>().write_unaligned(vb1);
                    b.add(off).cast::<u64>().write_unaligned(va0);
                    b.add(off + 8).cast::<u64>().write_unaligned(va1);
                    off += 16;
                }
                while off + 8 <= size {
                    let va = a.add(off).cast::<u64>().read_unaligned();
                    let vb = b.add(off).cast::<u64>().read_unaligned();
                    a.add(off).cast::<u64>().write_unaligned(vb);
                    b.add(off).cast::<u64>().write_unaligned(va);
                    off += 8;
                }
                if off + 4 <= size {
                    let va = a.add(off).cast::<u32>().read_unaligned();
                    let vb = b.add(off).cast::<u32>().read_unaligned();
                    a.add(off).cast::<u32>().write_unaligned(vb);
                    b.add(off).cast::<u32>().write_unaligned(va);
                    off += 4;
                }
                while off < size {
                    let va = a.add(off).read_volatile();
                    let vb = b.add(off).read_volatile();
                    a.add(off).write_volatile(vb);
                    b.add(off).write_volatile(va);
                    off += 1;
                }
            }
        }
    }
}

unsafe fn sift_down(
    base: *mut u8,
    mut root: usize,
    end: usize,
    size: usize,
    compar: unsafe extern "C" fn(*const core::ffi::c_void, *const core::ffi::c_void) -> i32,
) {
    // SAFETY: Caller guarantees `base` holds `end` elements of `size` bytes and `compar` is valid for them.
    unsafe {
        loop {
            let child = root * 2 + 1;
            if child >= end {
                break;
            }
            let mut largest = child;
            let right = child + 1;
            if right < end
                && compar(base.add(right * size).cast(), base.add(largest * size).cast()) > 0
            {
                largest = right;
            }
            if compar(base.add(root * size).cast(), base.add(largest * size).cast()) >= 0 {
                break;
            }
            swap_elems(base.add(root * size), base.add(largest * size), size);
            root = largest;
        }
    }
}

unsafe fn heapsort(
    base: *mut u8,
    n: usize,
    size: usize,
    compar: unsafe extern "C" fn(*const core::ffi::c_void, *const core::ffi::c_void) -> i32,
) {
    // SAFETY: Caller guarantees `base` holds `n` elements of `size` bytes and `compar` is valid for them.
    unsafe {
        let mut start = n / 2;
        while start > 0 {
            start -= 1;
            sift_down(base, start, n, size, compar);
        }
        let mut end = n;
        while end > 1 {
            end -= 1;
            swap_elems(base, base.add(end * size), size);
            sift_down(base, 0, end, size, compar);
        }
    }
}

unsafe fn introsort(
    mut base: *mut u8,
    mut n: usize,
    size: usize,
    mut depth: usize,
    compar: unsafe extern "C" fn(*const core::ffi::c_void, *const core::ffi::c_void) -> i32,
) {
    // SAFETY: Caller guarantees `base` holds `n` elements of `size` bytes and `compar` is valid for them.
    unsafe {
        while n > 16 {
            if depth == 0 {
                heapsort(base, n, size, compar);
                return;
            }
            depth -= 1;
            let mid = n / 2;
            let last = n - 1;
            // Sort (0, mid, last) in place and move median to index 0 as pivot.
            if compar(base.add(mid * size).cast(), base.cast()) < 0 {
                swap_elems(base, base.add(mid * size), size);
            }
            if compar(base.add(last * size).cast(), base.add(mid * size).cast()) < 0 {
                swap_elems(base.add(mid * size), base.add(last * size), size);
                if compar(base.add(mid * size).cast(), base.cast()) < 0 {
                    swap_elems(base, base.add(mid * size), size);
                }
            }
            swap_elems(base, base.add(mid * size), size);

            let pivot = base;
            let mut i = 1usize;
            let mut j = n - 1;
            loop {
                while i <= j && compar(base.add(i * size).cast(), pivot.cast()) < 0 {
                    i += 1;
                }
                while j >= i && compar(base.add(j * size).cast(), pivot.cast()) > 0 {
                    j -= 1;
                }
                if i >= j {
                    break;
                }
                swap_elems(base.add(i * size), base.add(j * size), size);
                i += 1;
                j -= 1;
            }
            swap_elems(pivot, base.add(j * size), size);

            let left_len = j;
            let right_len = n - 1 - j;
            if left_len < right_len {
                if left_len > 1 {
                    introsort(base, left_len, size, depth, compar);
                }
                base = base.add((j + 1) * size);
                n = right_len;
            } else {
                if right_len > 1 {
                    introsort(base.add((j + 1) * size), right_len, size, depth, compar);
                }
                n = left_len;
            }
        }

        // Adjacent-swap insertion sort: every pointer passed to `compar` stays inside `base`.
        for i in 1..n {
            let mut j = i;
            while j > 0
                && compar(
                    base.add(j * size).cast(),
                    base.add((j - 1) * size).cast(),
                ) < 0
            {
                swap_elems(base.add(j * size), base.add((j - 1) * size), size);
                j -= 1;
            }
        }
    }
}

/// Pure in-guest introsort `qsort`, eliminating `ucrtbase!qsort` host↔guest
/// reverse-callback JIT transitions under Mast.
///
/// # Safety
/// Same contract as C `qsort`: `base` must point to `nmemb` elements of `size`
/// bytes and `compar` must define a strict weak ordering over live elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fast_qsort(
    base: *mut core::ffi::c_void,
    nmemb: usize,
    size: usize,
    compar: unsafe extern "C" fn(*const core::ffi::c_void, *const core::ffi::c_void) -> i32,
) {
    if base.is_null() || nmemb <= 1 || size == 0 {
        return;
    }
    let depth = 2 * (usize::BITS - nmemb.leading_zeros()) as usize;
    // SAFETY: Caller satisfies C `qsort` preconditions for `base`, `nmemb`, `size`, and `compar`.
    unsafe { introsort(base.cast::<u8>(), nmemb, size, depth, compar) };
}

/// Pure in-guest binary search `bsearch`, eliminating `ucrtbase!bsearch`
/// host↔guest reverse-callback JIT transitions under Mast.
///
/// # Safety
/// Same contract as C `bsearch`: `base` must hold `nmemb` sorted elements of
/// `size` bytes ordered according to `compar`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fast_bsearch(
    key: *const core::ffi::c_void,
    base: *const core::ffi::c_void,
    nmemb: usize,
    size: usize,
    compar: unsafe extern "C" fn(*const core::ffi::c_void, *const core::ffi::c_void) -> i32,
) -> *mut core::ffi::c_void {
    if key.is_null() || base.is_null() || nmemb == 0 || size == 0 {
        return core::ptr::null_mut();
    }
    let bytes = base.cast::<u8>();
    let mut lo = 0usize;
    let mut hi = nmemb;
    // SAFETY: Caller satisfies C `bsearch` preconditions for `key`, `base`, `nmemb`, `size`, and `compar`.
    unsafe {
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let elem = bytes.add(mid * size);
            let c = compar(key, elem.cast());
            if c < 0 {
                hi = mid;
            } else if c > 0 {
                lo = mid + 1;
            } else {
                return elem as *mut core::ffi::c_void;
            }
        }
    }
    core::ptr::null_mut()
}

/// Page-safe aligned 16-byte SSE2 `strlen` (portable scalar on non-x86_64).
///
/// # Safety
/// Same contract as C `strlen`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fast_strlen(s: *const u8) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{_mm_cmpeq_epi8, _mm_load_si128, _mm_movemask_epi8, _mm_setzero_si128};
        let addr = s as usize;
        let lead = addr & 15;
        let mut p = (addr & !15) as *const u8;
        // SAFETY: Aligned 16-byte load starts at or before `s` within the same page; a NUL terminates before crossing pages.
        unsafe {
            let zero = _mm_setzero_si128();
            let v = _mm_load_si128(p.cast());
            let mask = (_mm_movemask_epi8(_mm_cmpeq_epi8(v, zero)) as u32) >> lead;
            if mask != 0 {
                return mask.trailing_zeros() as usize;
            }
            p = p.add(16);
            loop {
                let v = _mm_load_si128(p.cast());
                let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, zero)) as u32;
                if mask != 0 {
                    return (p as usize - addr) + mask.trailing_zeros() as usize;
                }
                p = p.add(16);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut n = 0usize;
        // SAFETY: Caller satisfies C `strlen` precondition that `s` is NUL-terminated.
        unsafe {
            while *s.add(n) != 0 {
                n += 1;
            }
        }
        n
    }
}

#[inline(always)]
fn ascii_lower(b: u8) -> u8 {
    if b.is_ascii_uppercase() { b | 0x20 } else { b }
}

/// Pure in-guest `strcmp`.
///
/// # Safety
/// Same contract as C `strcmp`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fast_strcmp(mut a: *const u8, mut b: *const u8) -> i32 {
    // SAFETY: Caller satisfies C `strcmp` precondition that `a` and `b` are NUL-terminated.
    unsafe {
        loop {
            let ca = a.read_volatile();
            let cb = b.read_volatile();
            if ca != cb || ca == 0 {
                return i32::from(ca) - i32::from(cb);
            }
            a = a.add(1);
            b = b.add(1);
        }
    }
}

/// Pure in-guest `strncmp`.
///
/// # Safety
/// Same contract as C `strncmp`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fast_strncmp(mut a: *const u8, mut b: *const u8, mut n: usize) -> i32 {
    // SAFETY: Caller satisfies C `strncmp` preconditions for `a`, `b`, and `n`.
    unsafe {
        while n != 0 {
            let ca = a.read_volatile();
            let cb = b.read_volatile();
            if ca != cb || ca == 0 {
                return i32::from(ca) - i32::from(cb);
            }
            a = a.add(1);
            b = b.add(1);
            n -= 1;
        }
    }
    0
}

/// Pure in-guest C-locale ASCII `_stricmp`.
///
/// # Safety
/// Same contract as UCRT `_stricmp` in the `"C"` locale.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fast_stricmp(mut a: *const u8, mut b: *const u8) -> i32 {
    // SAFETY: Caller satisfies UCRT `_stricmp` precondition that `a` and `b` are NUL-terminated.
    unsafe {
        loop {
            let la = ascii_lower(a.read_volatile());
            let lb = ascii_lower(b.read_volatile());
            if la != lb || la == 0 {
                return i32::from(la) - i32::from(lb);
            }
            a = a.add(1);
            b = b.add(1);
        }
    }
}

/// Pure in-guest C-locale ASCII `_strnicmp`.
///
/// # Safety
/// Same contract as UCRT `_strnicmp` in the `"C"` locale.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fast_strnicmp(mut a: *const u8, mut b: *const u8, mut n: usize) -> i32 {
    // SAFETY: Caller satisfies UCRT `_strnicmp` preconditions for `a`, `b`, and `n`.
    unsafe {
        while n != 0 {
            let la = ascii_lower(a.read_volatile());
            let lb = ascii_lower(b.read_volatile());
            if la != lb || la == 0 {
                return i32::from(la) - i32::from(lb);
            }
            a = a.add(1);
            b = b.add(1);
            n -= 1;
        }
    }
    0
}

/// Pure in-guest `strchr`.
///
/// # Safety
/// Same contract as C `strchr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fast_strchr(mut s: *const u8, c: i32) -> *mut u8 {
    let needle = c as u8;
    // SAFETY: Caller satisfies C `strchr` precondition that `s` is NUL-terminated.
    unsafe {
        loop {
            let ch = s.read_volatile();
            if ch == needle {
                return s as *mut u8;
            }
            if ch == 0 {
                return core::ptr::null_mut();
            }
            s = s.add(1);
        }
    }
}

/// Pure in-guest `strrchr`.
///
/// # Safety
/// Same contract as C `strrchr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fast_strrchr(mut s: *const u8, c: i32) -> *mut u8 {
    let needle = c as u8;
    let mut last: *mut u8 = core::ptr::null_mut();
    // SAFETY: Caller satisfies C `strrchr` precondition that `s` is NUL-terminated.
    unsafe {
        loop {
            let ch = s.read_volatile();
            if ch == needle {
                last = s as *mut u8;
            }
            if ch == 0 {
                return last;
            }
            s = s.add(1);
        }
    }
}

/// Pure in-guest `memchr`.
///
/// # Safety
/// Same contract as C `memchr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fast_memchr(mut s: *const u8, c: i32, mut n: usize) -> *mut u8 {
    let needle = c as u8;
    // SAFETY: Caller satisfies C `memchr` preconditions for `s` and `n`.
    unsafe {
        while n != 0 {
            if s.read_volatile() == needle {
                return s as *mut u8;
            }
            s = s.add(1);
            n -= 1;
        }
    }
    core::ptr::null_mut()
}

/// Pure in-guest `strstr`.
///
/// # Safety
/// Same contract as C `strstr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fast_strstr(mut haystack: *const u8, needle: *const u8) -> *mut u8 {
    // SAFETY: Caller satisfies C `strstr` precondition that `haystack` and `needle` are NUL-terminated.
    unsafe {
        let first = needle.read_volatile();
        if first == 0 {
            return haystack as *mut u8;
        }
        loop {
            let ch = haystack.read_volatile();
            if ch == 0 {
                return core::ptr::null_mut();
            }
            if ch == first {
                let mut h = haystack.add(1);
                let mut nd = needle.add(1);
                loop {
                    let nc = nd.read_volatile();
                    if nc == 0 {
                        return haystack as *mut u8;
                    }
                    let hc = h.read_volatile();
                    if hc != nc {
                        break;
                    }
                    h = h.add(1);
                    nd = nd.add(1);
                }
            }
            haystack = haystack.add(1);
        }
    }
}

/// Pure in-guest `strcpy` (volatile writes prevent LLVM recursive `strcpy` lowering).
///
/// # Safety
/// Same contract as C `strcpy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fast_strcpy(dst: *mut u8, mut src: *const u8) -> *mut u8 {
    let mut d = dst;
    // SAFETY: Caller satisfies C `strcpy` preconditions for `dst` and `src`.
    unsafe {
        loop {
            let ch = src.read_volatile();
            d.write_volatile(ch);
            if ch == 0 {
                return dst;
            }
            d = d.add(1);
            src = src.add(1);
        }
    }
}

/// Pure in-guest `strncpy` (volatile writes prevent LLVM recursive `strncpy`/`memset` lowering).
///
/// # Safety
/// Same contract as C `strncpy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fast_strncpy(dst: *mut u8, mut src: *const u8, mut n: usize) -> *mut u8 {
    let mut d = dst;
    // SAFETY: Caller satisfies C `strncpy` preconditions for `dst`, `src`, and `n`.
    unsafe {
        while n != 0 {
            let ch = src.read_volatile();
            d.write_volatile(ch);
            d = d.add(1);
            n -= 1;
            if ch == 0 {
                break;
            }
            src = src.add(1);
        }
        while n != 0 {
            d.write_volatile(0);
            d = d.add(1);
            n -= 1;
        }
    }
    dst
}

/// Pure in-guest `wcslen`.
///
/// # Safety
/// Same contract as C `wcslen`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fast_wcslen(s: *const u16) -> usize {
    let mut n = 0usize;
    // SAFETY: Caller satisfies C `wcslen` precondition that `s` is NUL-terminated.
    unsafe {
        while s.add(n).read_volatile() != 0 {
            n += 1;
        }
    }
    n
}

/// Pure in-guest `wcscmp`.
///
/// # Safety
/// Same contract as C `wcscmp`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fast_wcscmp(mut a: *const u16, mut b: *const u16) -> i32 {
    // SAFETY: Caller satisfies C `wcscmp` precondition that `a` and `b` are NUL-terminated.
    unsafe {
        loop {
            let ca = a.read_volatile();
            let cb = b.read_volatile();
            if ca != cb || ca == 0 {
                return i32::from(ca) - i32::from(cb);
            }
            a = a.add(1);
            b = b.add(1);
        }
    }
}

/// Pure in-guest `wcsrchr`.
///
/// # Safety
/// Same contract as C `wcsrchr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fast_wcsrchr(mut s: *const u16, c: u16) -> *mut u16 {
    let mut last: *mut u16 = core::ptr::null_mut();
    // SAFETY: Caller satisfies C `wcsrchr` precondition that `s` is NUL-terminated.
    unsafe {
        loop {
            let ch = s.read_volatile();
            if ch == c {
                last = s as *mut u16;
            }
            if ch == 0 {
                return last;
            }
            s = s.add(1);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn fast_tolower(c: i32) -> i32 {
    if (b'A' as i32..=b'Z' as i32).contains(&c) {
        c | 0x20
    } else {
        c
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn fast_toupper(c: i32) -> i32 {
    if (b'a' as i32..=b'z' as i32).contains(&c) {
        c & !0x20
    } else {
        c
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn fast_isdigit(c: i32) -> i32 {
    i32::from((b'0' as i32..=b'9' as i32).contains(&c))
}

#[unsafe(no_mangle)]
pub extern "C" fn fast_isspace(c: i32) -> i32 {
    i32::from(c == 0x20 || (0x09..=0x0d).contains(&c))
}

#[unsafe(no_mangle)]
pub extern "C" fn fast_isalpha(c: i32) -> i32 {
    let lc = c | 0x20;
    i32::from((b'a' as i32..=b'z' as i32).contains(&lc))
}

#[unsafe(no_mangle)]
pub extern "C" fn fast_isalnum(c: i32) -> i32 {
    let lc = c | 0x20;
    i32::from((b'0' as i32..=b'9' as i32).contains(&c) || (b'a' as i32..=b'z' as i32).contains(&lc))
}

#[unsafe(no_mangle)]
pub extern "C" fn fast_islower(c: i32) -> i32 {
    i32::from((b'a' as i32..=b'z' as i32).contains(&c))
}

#[unsafe(no_mangle)]
pub extern "C" fn fast_isxdigit(c: i32) -> i32 {
    let lc = c | 0x20;
    i32::from((b'0' as i32..=b'9' as i32).contains(&c) || (b'a' as i32..=b'f' as i32).contains(&lc))
}

#[inline(always)]
fn atan_pos_f64(a: f64) -> f64 {
    let (base, t) = if a > 2.414_213_562_373_095 {
        (core::f64::consts::FRAC_PI_2, -1.0 / a)
    } else if a > 0.414_213_562_373_095 {
        (core::f64::consts::FRAC_PI_4, (a - 1.0) / (a + 1.0))
    } else {
        (0.0, a)
    };
    let t2 = t * t;
    let p = 1.0 / 17.0;
    let p = p * t2 - 1.0 / 15.0;
    let p = p * t2 + 1.0 / 13.0;
    let p = p * t2 - 1.0 / 11.0;
    let p = p * t2 + 1.0 / 9.0;
    let p = p * t2 - 1.0 / 7.0;
    let p = p * t2 + 1.0 / 5.0;
    let p = p * t2 - 1.0 / 3.0;
    let p = p * t2 + 1.0;
    base + t * p
}

#[inline]
pub fn fast_atanf_core(x: f32) -> Option<f32> {
    if !x.is_finite() {
        return None;
    }
    if x == 0.0 {
        return Some(x);
    }
    let v = atan_pos_f64(f64::from(x).abs());
    Some((if x.is_sign_negative() { -v } else { v }) as f32)
}

#[inline]
pub fn fast_atan2f_core(y: f32, x: f32) -> Option<f32> {
    if !y.is_finite() || !x.is_finite() || (y == 0.0 && x == 0.0) {
        return None;
    }
    let yd = f64::from(y);
    let xd = f64::from(x);
    if y == 0.0 {
        return Some(if x.is_sign_negative() {
            core::f32::consts::PI.copysign(y)
        } else {
            y
        });
    }
    if x == 0.0 {
        return Some(core::f32::consts::FRAC_PI_2.copysign(y));
    }
    let a = (yd / xd).abs();
    let base = atan_pos_f64(a);
    let mag = if xd < 0.0 {
        core::f64::consts::PI - base
    } else {
        base
    };
    Some((if yd.is_sign_negative() { -mag } else { mag }) as f32)
}

#[inline]
pub fn fast_asinf_core(x: f32) -> Option<f32> {
    let ax = f64::from(x).abs();
    if ax.is_nan() || ax > 1.0 {
        return None;
    }
    if x == 0.0 {
        return Some(x);
    }
    let mag = if ax == 1.0 {
        core::f64::consts::FRAC_PI_2
    } else {
        atan_pos_f64(ax / (1.0 - ax * ax).sqrt())
    };
    Some((if x.is_sign_negative() { -mag } else { mag }) as f32)
}

#[inline]
pub fn fast_acosf_core(x: f32) -> Option<f32> {
    let xd = f64::from(x);
    if xd.is_nan() || xd.abs() > 1.0 {
        return None;
    }
    if x == 1.0 {
        return Some(0.0);
    }
    if x == -1.0 {
        return Some(core::f32::consts::PI);
    }
    if x == 0.0 {
        return Some(core::f32::consts::FRAC_PI_2);
    }
    let s = (1.0 - xd * xd).sqrt();
    let mag = if xd > 0.0 {
        atan_pos_f64(s / xd)
    } else {
        core::f64::consts::PI - atan_pos_f64(s / (-xd))
    };
    Some(mag as f32)
}

/// Exact `lroundf` matching Windows LLP64 `long` (`i32`) half-away-from-zero
/// semantics using `f64` so `0.49999997f32` rounds to `0`, not `1`.
#[inline]
pub fn fast_lroundf_core(x: f32) -> Option<i32> {
    if !x.is_finite() || x.abs() >= 2_147_483_520.0 {
        return None;
    }
    let d = f64::from(x);
    let t = if d >= 0.0 { d + 0.5 } else { d - 0.5 };
    Some(t as i32)
}

/// Bit-exact zero-division fast path for `fmod(f64, f64)` when `|x| <= |y|`.
#[inline]
pub fn fast_fmod_core(x: f64, y: f64) -> Option<f64> {
    let ax = x.to_bits() & 0x7fff_ffff_ffff_ffff;
    let ay = y.to_bits() & 0x7fff_ffff_ffff_ffff;
    if ax >= 0x7ff0_0000_0000_0000 || ay.wrapping_sub(1) >= 0x7fef_ffff_ffff_ffff {
        return None;
    }
    if ax < ay {
        return Some(x);
    }
    if ax == ay {
        return Some(0.0f64.copysign(x));
    }
    None
}

/// Bit-exact IEEE-754 `floorf` using pure SSE2 (`cvttss2si`/`cvtsi2ss`),
/// avoiding `ucrtbase!floorf` calls under Mast.
#[inline]
pub fn fast_floorf_core(x: f32) -> f32 {
    if x == 0.0 {
        return x; // preserves +0.0 and -0.0
    }
    if x.abs() < 8_388_608.0 {
        let t = (x as i32) as f32;
        return if x < t { t - 1.0 } else { t };
    }
    // NaN (quieten via x + x), ±inf, or |x| >= 2^23 (already integral).
    if x.is_nan() { x + x } else { x }
}

/// Bit-exact IEEE-754 `ceilf` using pure SSE2 (`cvttss2si`/`cvtsi2ss`),
/// avoiding `ucrtbase!ceilf` calls under Mast.
#[inline]
pub fn fast_ceilf_core(x: f32) -> f32 {
    if x == 0.0 {
        return x;
    }
    if x.abs() < 8_388_608.0 {
        let t = (x as i32) as f32;
        let r = if x > t { t + 1.0 } else { t };
        return if r == 0.0 { 0.0f32.copysign(x) } else { r };
    }
    if x.is_nan() { x + x } else { x }
}

pub const WALK_DETILE: u32 = 0;
pub const WALK_DETILE_ROWS: u32 = 1;
pub const WALK_DETILE_ROWS_BAND: u32 = 2;
pub const WALK_TILE: u32 = 3;

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct PageVerifyReq {
    pub off_lo: u64,
    pub off_hi: u64,
    pub prev_hash: u64,
    pub out_hash: u64,
    pub zero_hit: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct TextureWalkArgs {
    pub dimension: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mips: u32,
    pub element_bytes: u32,
    pub block: u32,
    pub samples: u32,
    pub swizzle: u32,
    pub kind: u32,
    pub mip: u32,
    pub slice: u32,
    pub row_start: u32,
    pub row_end: u32,
    pub row_pitch: u64,
    pub depth_pitch: u64,
    pub tiled_ptr: u64,
    pub tiled_len: u64,
    pub linear_ptr: u64,
    pub linear_len: u64,
    pub ok: u64,
}

#[cfg(windows)]
mod imp {
    use super::*;
    use std::ffi::c_void;
    use std::sync::OnceLock;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    type NativeCall = unsafe extern "system" fn(u32, *mut c_void) -> i32;

    #[repr(C)]
    #[derive(Default)]
    struct VersionArgs {
        abi: u64,
        flags: u64,
        ok: u64,
    }

    #[repr(C)]
    struct ZlibArgs {
        src: u64,
        src_len: u64,
        dst: u64,
        dst_len: u64,
        written: u64,
        ok: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct BcpackInitArgs {
        tables: u64,
        tables_len: u64,
        ok: u64,
    }

    #[repr(C)]
    struct BcpackDecodeArgs {
        mode: u64,
        src: u64,
        src_len: u64,
        dst: u64,
        dst_len: u64,
        ok: u64,
    }

    #[repr(C)]
    struct SafeCopyArgs {
        src: u64,
        dst: u64,
        len: u64,
        ok: u64,
    }

    #[repr(C)]
    struct HashBytesArgs {
        ptr: u64,
        len: u64,
        previous: u64,
        fast: u64,
        hash: u64,
        zero_hit: u64,
        ok: u64,
    }

    #[repr(C)]
    struct CopyAndHashPagesArgs {
        src_base: u64,
        dst_base: u64,
        reqs_ptr: u64,
        reqs_len: u64,
        fast: u64,
        ok: u64,
    }

    /// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`.
    const INVALID_DATA: i32 = 0x8007_000D_u32 as i32;

    fn loaded() -> Option<(NativeCall, u64)> {
        static STATE: OnceLock<Option<(NativeCall, u64)>> = OnceLock::new();
        *STATE.get_or_init(|| {
            if !hayt_core::under_mast() {
                return None;
            }
            if std::env::var("HAYT_MAST_NATIVE").as_deref() == Ok("0") {
                tracing::info!("mast native bridge disabled (HAYT_MAST_NATIVE=0)");
                return None;
            }
            let wide: Vec<u16> = "hayt_native_mast.dll".encode_utf16().chain(Some(0)).collect();
            // SAFETY: Static NUL-terminated UTF-16 DLL name; `GetProcAddress` checks
            // for `hayt_native_call` with the proven `iIp` MBI signature.
            unsafe {
                let module = LoadLibraryW(wide.as_ptr());
                if module.is_null() {
                    tracing::debug!("mast native bridge not loaded (hayt_native_mast.dll absent)");
                    return None;
                }
                let Some(sym) = GetProcAddress(module, c"hayt_native_call".as_ptr().cast()) else {
                    tracing::warn!("hayt_native_mast.dll loaded without hayt_native_call export");
                    return None;
                };
                let f: NativeCall = std::mem::transmute(sym);
                let mut ver = VersionArgs::default();
                if f(OP_VERSION, (&raw mut ver).cast()) != 0
                    || ver.ok == 0
                    || ver.abi != NATIVE_ABI_VERSION
                {
                    tracing::warn!(
                        abi = ver.abi,
                        ok = ver.ok,
                        "mast native bridge ABI mismatch; falling back to in-guest paths"
                    );
                    return None;
                }
                tracing::info!(
                    abi = ver.abi,
                    flags = format_args!("{:#x}", ver.flags),
                    "mast native bridge active (hayt_native_mast.dll)"
                );
                Some((f, ver.flags))
            }
        })
    }

    #[inline]
    fn with_cap(cap: u64) -> Option<NativeCall> {
        let (f, flags) = loaded()?;
        (flags & cap == cap).then_some(f)
    }

    #[inline]
    pub fn active() -> bool {
        loaded().is_some()
    }

    #[inline]
    pub fn has_cap(cap: u64) -> bool {
        loaded().is_some_and(|(_, flags)| flags & cap == cap)
    }

    pub fn zlib_inflate(source: &[u8], out: &mut [u8]) -> Option<Result<usize, i32>> {
        let f = with_cap(CAP_ZLIB)?;
        let mut args = ZlibArgs {
            src: source.as_ptr() as u64,
            src_len: source.len() as u64,
            dst: out.as_mut_ptr() as u64,
            dst_len: out.len() as u64,
            written: 0,
            ok: 0,
        };
        // SAFETY: `source` and `out` are live non-aliasing slices for the call.
        let status = unsafe { f(OP_ZLIB_INFLATE, (&raw mut args).cast()) };
        if status != 0 {
            return None;
        }
        if args.ok != 0 && (args.written as usize) <= out.len() {
            Some(Ok(args.written as usize))
        } else {
            Some(Err(INVALID_DATA))
        }
    }

    fn bcpack_ready() -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| {
            let Some(f) = with_cap(CAP_BCPACK) else {
                return false;
            };
            let mut args = BcpackInitArgs::default();
            // SAFETY: `(0, 0)` asks the native bridge to parse built-in / user BCPack tables.
            let status = unsafe { f(OP_BCPACK_INIT, (&raw mut args).cast()) };
            status == 0 && args.ok != 0
        })
    }

    pub fn bcpack_decode(
        mode: u8,
        source: &[u8],
        out: &mut [u8],
    ) -> Option<Result<(), &'static str>> {
        if !bcpack_ready() {
            return None;
        }
        let f = with_cap(CAP_BCPACK)?;
        let mut args = BcpackDecodeArgs {
            mode: u64::from(mode),
            src: source.as_ptr() as u64,
            src_len: source.len() as u64,
            dst: out.as_mut_ptr() as u64,
            dst_len: out.len() as u64,
            ok: 0,
        };
        // SAFETY: `source` and `out` are live non-aliasing slices for the call.
        let status = unsafe { f(OP_BCPACK_DECODE, (&raw mut args).cast()) };
        if status != 0 {
            return None;
        }
        if args.ok != 0 {
            Some(Ok(()))
        } else {
            Some(Err("native BCPack decode failed"))
        }
    }

    #[inline]
    pub fn safe_copy(src: *const u8, dst: *mut u8, len: usize) -> Option<bool> {
        let f = with_cap(CAP_SAFE_COPY)?;
        let mut args = SafeCopyArgs {
            src: src as u64,
            dst: dst as u64,
            len: len as u64,
            ok: 0,
        };
        // SAFETY: Caller passes pointers validated by `host::read` semantics
        // (native `mach_vm_read_overwrite` handles unreadable/unwritable pages).
        let status = unsafe { f(OP_SAFE_COPY, (&raw mut args).cast()) };
        (status == 0).then_some(args.ok != 0)
    }

    #[inline]
    pub fn hash_bytes(bytes: &[u8], previous: u64, fast: bool) -> Option<(u64, bool)> {
        let f = with_cap(CAP_HASH_BYTES)?;
        let mut args = HashBytesArgs {
            ptr: bytes.as_ptr() as u64,
            len: bytes.len() as u64,
            previous,
            fast: u64::from(fast),
            hash: 0,
            zero_hit: 0,
            ok: 0,
        };
        // SAFETY: `bytes` is live and readable for `bytes.len()`.
        let status = unsafe { f(OP_HASH_BYTES, (&raw mut args).cast()) };
        (status == 0 && args.ok != 0).then_some((args.hash, args.zero_hit != 0))
    }

    pub fn copy_and_hash_pages(
        src_base: usize,
        dst_base: *mut u8,
        reqs: &mut [PageVerifyReq],
        fast: bool,
    ) -> bool {
        let Some(f) = with_cap(CAP_COPY_AND_HASH_PAGES) else {
            return false;
        };
        let mut args = CopyAndHashPagesArgs {
            src_base: src_base as u64,
            dst_base: dst_base as u64,
            reqs_ptr: reqs.as_mut_ptr() as u64,
            reqs_len: reqs.len() as u64,
            fast: u64::from(fast),
            ok: 0,
        };
        // SAFETY: `dst_base` covers all requested `[off_lo, off_hi)` ranges and
        // `reqs` is a live mutable slice; `src_base` is read via `mach_vm_read_overwrite`.
        let status = unsafe { f(OP_COPY_AND_HASH_PAGES, (&raw mut args).cast()) };
        status == 0 && args.ok != 0
    }

    pub fn texture_walk(args: &mut TextureWalkArgs) -> Option<bool> {
        let f = with_cap(CAP_TEXTURE_WALK)?;
        args.ok = 0;
        // SAFETY: Caller guarantees `tiled` and `linear` ranges are live and non-aliasing.
        let status = unsafe { f(OP_TEXTURE_WALK, (args as *mut TextureWalkArgs).cast()) };
        (status == 0).then_some(args.ok != 0)
    }

    pub fn shadow_sync_batch(items: &[ShadowSyncItem]) -> Option<u64> {
        if items.is_empty() {
            return Some(0);
        }
        let f = with_cap(CAP_SHADOW_SYNC)?;
        let mut args = ShadowSyncBatchArgs {
            items_ptr: items.as_ptr() as u64,
            items_len: items.len() as u64,
            changed: 0,
            ok: 0,
        };
        // SAFETY: Caller guarantees every item's `src`/`dst` ranges are live and non-aliasing.
        let status = unsafe { f(OP_SHADOW_SYNC_BATCH, (&raw mut args).cast()) };
        (status == 0 && args.ok != 0).then_some(args.changed)
    }

    #[repr(C)]
    struct ScanChangedRangesArgs {
        ranges_ptr: u64,
        ranges_len: u64,
        start: u64,
        step: u64,
        keys_ptr: u64,
        out_idx_ptr: u64,
        out_cap: u64,
        out_len: u64,
        count: u32,
        view_tag: u32,
        ok: u64,
    }

    pub fn scan_changed_ranges(
        ranges: &[[u32; 2]],
        start: u64,
        step: u64,
        count: u32,
        view_tag: u32,
        keys: &[std::sync::atomic::AtomicU64],
        out_idx: &mut Vec<u32>,
    ) -> Option<usize> {
        out_idx.clear();
        if ranges.is_empty() {
            return Some(0);
        }
        if keys.len() < count as usize {
            return None;
        }
        let f = with_cap(CAP_SCAN_RANGES)?;
        let max_slots = ranges
            .iter()
            .fold(0usize, |acc, &[first, last]| {
                acc.saturating_add(last.min(count).saturating_sub(first) as usize)
            })
            .min(count as usize);
        if out_idx.capacity() < max_slots {
            out_idx.reserve(max_slots - out_idx.capacity());
        }
        let mut args = ScanChangedRangesArgs {
            ranges_ptr: ranges.as_ptr() as u64,
            ranges_len: ranges.len() as u64,
            start,
            step,
            keys_ptr: keys.as_ptr() as u64,
            out_idx_ptr: out_idx.as_mut_ptr() as u64,
            out_cap: out_idx.capacity() as u64,
            out_len: 0,
            count,
            view_tag,
            ok: 0,
        };
        // SAFETY: Caller guarantees every slot covered by `ranges` (clamped to `count`) is
        // mapped and readable for 12 bytes at `start + idx * step`; native side writes at
        // most `out_cap` indices into `out_idx`'s spare capacity and sets `args.out_len`.
        let status = unsafe { f(OP_SCAN_CHANGED_RANGES, (&raw mut args).cast()) };
        if status == 0 && args.ok != 0 && args.out_len <= args.out_cap {
            let n = args.out_len as usize;
            // SAFETY: Native side initialized `out_idx[..n]`.
            unsafe { out_idx.set_len(n) };
            Some(n)
        } else {
            None
        }
    }

    #[repr(C)]
    struct DspConvolveBlockArgs {
        x_re_ptr: u64,
        x_im_ptr: u64,
        h_re_ptr: u64,
        h_im_ptr: u64,
        input_ptr: u64,
        output_ptr: u64,
        parts: u32,
        head: u32,
        gain_bits: u32,
        silent: u32,
        ok: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct XmaOpArgs {
        op: u32,
        channels: u32,
        rate: u32,
        had_err: u32,
        handle: u64,
        src_ptr: u64,
        src_len: u64,
        bits: u64,
        out_ptr: u64,
        out_cap: u64,
        out_len: u64,
        ok: u64,
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dsp_convolve_block(
        x_re: &mut [f32],
        x_im: &mut [f32],
        h_re: &[f32],
        h_im: &[f32],
        parts: usize,
        head: usize,
        input: &[f32],
        output: &mut [f32],
        gain: f32,
        silent: bool,
    ) -> bool {
        let Some(f) = with_cap(CAP_AUDIO_DSP) else {
            return false;
        };
        let mut args = DspConvolveBlockArgs {
            x_re_ptr: x_re.as_mut_ptr() as u64,
            x_im_ptr: x_im.as_mut_ptr() as u64,
            h_re_ptr: h_re.as_ptr() as u64,
            h_im_ptr: h_im.as_ptr() as u64,
            input_ptr: if silent { 0 } else { input.as_ptr() as u64 },
            output_ptr: output.as_mut_ptr() as u64,
            parts: parts as u32,
            head: head as u32,
            gain_bits: gain.to_bits(),
            silent: u32::from(silent),
            ok: 0,
        };
        // SAFETY: All slices are valid and non-aliasing for the call duration.
        let status = unsafe { f(OP_DSP_CONVOLVE_BLOCK, (&raw mut args).cast()) };
        status == 0 && args.ok != 0
    }

    pub fn xma_create(channels: usize, rate: u32) -> Option<u64> {
        let f = with_cap(CAP_AUDIO_XMA)?;
        let mut args = XmaOpArgs {
            op: XMA_OP_CREATE,
            channels: channels as u32,
            rate,
            ..Default::default()
        };
        // SAFETY: Valid `XmaOpArgs`.
        let status = unsafe { f(OP_XMA_OP, (&raw mut args).cast()) };
        (status == 0 && args.ok != 0 && args.handle != 0).then_some(args.handle)
    }

    pub fn xma_decode(
        handle: u64,
        data: &[u8],
        bits: usize,
        out: &mut Vec<i16>,
    ) -> Option<Result<(), ()>> {
        let f = with_cap(CAP_AUDIO_XMA)?;
        const MAX_SAMPLES: usize = 512 * 2;
        out.reserve(MAX_SAMPLES);
        let start = out.len();
        let cap = out.capacity() - start;
        let mut args = XmaOpArgs {
            op: XMA_OP_DECODE,
            handle,
            src_ptr: data.as_ptr() as u64,
            src_len: data.len() as u64,
            bits: bits as u64,
            // SAFETY: `start <= out.capacity()`, spare capacity of `cap` elements.
            out_ptr: unsafe { out.as_mut_ptr().add(start) } as u64,
            out_cap: cap as u64,
            ..Default::default()
        };
        // SAFETY: Valid `XmaOpArgs` with live `data` and `out` spare capacity.
        let status = unsafe { f(OP_XMA_OP, (&raw mut args).cast()) };
        if status == 0 && args.ok != 0 && args.out_len as usize <= cap {
            // SAFETY: Native side initialized `args.out_len` elements at `start`.
            unsafe { out.set_len(start + args.out_len as usize) };
            Some(if args.had_err != 0 { Err(()) } else { Ok(()) })
        } else {
            None
        }
    }

    pub fn xma_flush(handle: u64, out: &mut Vec<i16>) -> bool {
        let Some(f) = with_cap(CAP_AUDIO_XMA) else {
            return false;
        };
        const MAX_TAIL: usize = 256 * 2;
        out.reserve(MAX_TAIL);
        let start = out.len();
        let cap = out.capacity() - start;
        let mut args = XmaOpArgs {
            op: XMA_OP_FLUSH,
            handle,
            // SAFETY: `start <= out.capacity()`, spare capacity of `cap` elements.
            out_ptr: unsafe { out.as_mut_ptr().add(start) } as u64,
            out_cap: cap as u64,
            ..Default::default()
        };
        // SAFETY: Valid `XmaOpArgs` with live `out` spare capacity.
        let status = unsafe { f(OP_XMA_OP, (&raw mut args).cast()) };
        if status == 0 && args.ok != 0 && args.out_len as usize <= cap {
            // SAFETY: Native side initialized `args.out_len` elements at `start`.
            unsafe { out.set_len(start + args.out_len as usize) };
            true
        } else {
            false
        }
    }

    pub fn xma_drop(handle: u64) {
        let Some(f) = with_cap(CAP_AUDIO_XMA) else {
            return;
        };
        let mut args = XmaOpArgs {
            op: XMA_OP_DROP,
            handle,
            ..Default::default()
        };
        // SAFETY: Valid `XmaOpArgs`.
        let _ = unsafe { f(OP_XMA_OP, (&raw mut args).cast()) };
    }

    #[repr(C)]
    struct MemCopyArgs {
        dst: u64,
        src: u64,
        len: u64,
    }

    #[repr(C)]
    struct MemSetArgs {
        dst: u64,
        val: u64,
        len: u64,
    }

    /// Raw `hayt_native_call` pointer for lock-free/re-entrancy-safe CRT fast paths.
    static FAST_MEM_FN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_EXP2F: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_FMODF: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_SIN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_COS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_SINF: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_COSF: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_TANF: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_EXPF: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_LOGF: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_LOG2F: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_ATANF: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_ATAN2F: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_ASINF: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_ACOSF: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_LROUNDF: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_FMOD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_POWF: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_LOG10F: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_TAN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_MODFF: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_MODF: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// `HAYT_MAST_CRT` mode:
    /// - `0`: disabled
    /// - `1` (default under Mast): native MBI for runtime IAT (`>= 512 B`) + VEH-safe SSE2 for guest CRT + fast math
    /// - `2` (`sse2`): zero-ERMS SSE2 everywhere (no native MBI mem ops) + fast math
    /// - `3` (`all-native`): native MBI (`>= 512 B`) for both runtime IAT and guest CRT + fast math
    fn crt_mode() -> u8 {
        static MODE: OnceLock<u8> = OnceLock::new();
        *MODE.get_or_init(|| {
            if !hayt_core::under_mast() {
                return 0;
            }
            match std::env::var("HAYT_MAST_CRT").as_deref() {
                Ok("0") => 0,
                Ok("sse2") => 2,
                Ok("all-native") => 3,
                _ => 1,
            }
        })
    }

    static CRT_MODE_FAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

    #[inline]
    pub fn crt_accel_enabled() -> bool {
        crt_mode() != 0
    }

    /// Resolves and caches the native ARM64 memory-op dispatcher once. Safe to call
    /// multiple times; returns `true` when `CAP_MEM_OPS` is active for runtime IAT.
    pub fn init_fast_crt() -> bool {
        let mode = crt_mode();
        CRT_MODE_FAST.store(mode, std::sync::atomic::Ordering::Release);
        if mode == 0 || mode == 2 {
            return false;
        }
        if FAST_MEM_FN.load(std::sync::atomic::Ordering::Relaxed) != 0 {
            return true;
        }
        if let Some(f) = with_cap(CAP_MEM_OPS) {
            FAST_MEM_FN.store(f as *const () as usize, std::sync::atomic::Ordering::Release);
            return true;
        }
        false
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn copy_small_volatile(mut dst: *mut u8, mut src: *const u8, mut rem: usize) {
        // Volatile ops guarantee LLVM will not synthesize recursive `memcpy` or `rep movsb`.
        unsafe {
            while rem >= 8 {
                let v = src.cast::<u64>().read_unaligned();
                std::ptr::write_volatile(dst.cast::<u64>(), v);
                src = src.add(8);
                dst = dst.add(8);
                rem -= 8;
            }
            if rem >= 4 {
                let v = src.cast::<u32>().read_unaligned();
                std::ptr::write_volatile(dst.cast::<u32>(), v);
                src = src.add(4);
                dst = dst.add(4);
                rem -= 4;
            }
            if rem >= 2 {
                let v = src.cast::<u16>().read_unaligned();
                std::ptr::write_volatile(dst.cast::<u16>(), v);
                src = src.add(2);
                dst = dst.add(2);
                rem -= 2;
            }
            if rem != 0 {
                let v = src.read_volatile();
                dst.write_volatile(v);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn copy_forward_sse2(dst: *mut u8, src: *const u8, n: usize) {
        use core::arch::x86_64::{_mm_loadu_si128, _mm_storeu_si128};
        unsafe {
            if n < 16 {
                copy_small_volatile(dst, src, n);
                return;
            }
            let mut d = dst;
            let mut s = src;
            let mut rem = n;
            while rem >= 64 {
                let v0 = _mm_loadu_si128(s.cast());
                let v1 = _mm_loadu_si128(s.add(16).cast());
                let v2 = _mm_loadu_si128(s.add(32).cast());
                let v3 = _mm_loadu_si128(s.add(48).cast());
                _mm_storeu_si128(d.cast(), v0);
                _mm_storeu_si128(d.add(16).cast(), v1);
                _mm_storeu_si128(d.add(32).cast(), v2);
                _mm_storeu_si128(d.add(48).cast(), v3);
                s = s.add(64);
                d = d.add(64);
                rem -= 64;
            }
            while rem >= 16 {
                let v = _mm_loadu_si128(s.cast());
                _mm_storeu_si128(d.cast(), v);
                s = s.add(16);
                d = d.add(16);
                rem -= 16;
            }
            if rem != 0 {
                // Strictly forward tail: safe even when `0 < src - dst < 16`.
                copy_small_volatile(d, s, rem);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn copy_overlap_safe_sse2(dst: *mut u8, src: *const u8, n: usize) {
        use core::arch::x86_64::{_mm_loadu_si128, _mm_storeu_si128};
        let d_addr = dst as usize;
        let s_addr = src as usize;
        if d_addr.wrapping_sub(s_addr) >= n {
            unsafe { copy_forward_sse2(dst, src, n) };
        } else {
            let mut rem = n;
            unsafe {
                while rem >= 16 {
                    rem -= 16;
                    let v = _mm_loadu_si128(src.add(rem).cast());
                    _mm_storeu_si128(dst.add(rem).cast(), v);
                }
                while rem > 0 {
                    rem -= 1;
                    let b = src.add(rem).read_volatile();
                    dst.add(rem).write_volatile(b);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn set_small_volatile(mut dst: *mut u8, byte: u8, mut rem: usize) {
        let b = u64::from(byte);
        let w8 = b * 0x0101_0101_0101_0101u64;
        unsafe {
            while rem >= 8 {
                std::ptr::write_volatile(dst.cast::<u64>(), w8);
                dst = dst.add(8);
                rem -= 8;
            }
            if rem >= 4 {
                std::ptr::write_volatile(dst.cast::<u32>(), w8 as u32);
                dst = dst.add(4);
                rem -= 4;
            }
            if rem >= 2 {
                std::ptr::write_volatile(dst.cast::<u16>(), w8 as u16);
                dst = dst.add(2);
                rem -= 2;
            }
            if rem != 0 {
                dst.write_volatile(byte);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn set_sse2(dst: *mut u8, byte: u8, n: usize) {
        use core::arch::x86_64::{_mm_set1_epi8, _mm_storeu_si128};
        unsafe {
            if n < 16 {
                set_small_volatile(dst, byte, n);
                return;
            }
            let v = _mm_set1_epi8(byte as i8);
            let mut d = dst;
            let mut rem = n;
            while rem >= 64 {
                _mm_storeu_si128(d.cast(), v);
                _mm_storeu_si128(d.add(16).cast(), v);
                _mm_storeu_si128(d.add(32).cast(), v);
                _mm_storeu_si128(d.add(48).cast(), v);
                d = d.add(64);
                rem -= 64;
            }
            while rem >= 16 {
                _mm_storeu_si128(d.cast(), v);
                d = d.add(16);
                rem -= 16;
            }
            if rem != 0 {
                _mm_storeu_si128(dst.add(n - 16).cast(), v);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(never)]
    unsafe extern "C" fn fast_memcpy_small(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        if n == 0 || dst == src as *mut u8 {
            return dst;
        }
        unsafe { copy_overlap_safe_sse2(dst, src, n) };
        dst
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(never)]
    unsafe extern "C" fn fast_memset_small(dst: *mut u8, c: i32, n: usize) -> *mut u8 {
        unsafe { set_sse2(dst, c as u8, n) };
        dst
    }

    /// Pure-leaf zero-frame SSE2 `memcmp` for `hayt-rt.exe`'s own IAT and guest
    /// title imports, avoiding Mast's `ucrtbase!memcmp` trampoline.
    ///
    /// # Safety
    /// Same contract as C `memcmp`: `a` and `b` must be readable for `n` bytes.
    #[cfg(target_arch = "x86_64")]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn fast_memcmp(mut a: *const u8, mut b: *const u8, mut n: usize) -> i32 {
        use core::arch::x86_64::{
            _mm_and_si128, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8,
        };
        if n == 0 || a == b {
            return 0;
        }
        unsafe {
            while n >= 64 {
                let eq0 = _mm_cmpeq_epi8(_mm_loadu_si128(a.cast()), _mm_loadu_si128(b.cast()));
                let eq1 = _mm_cmpeq_epi8(
                    _mm_loadu_si128(a.add(16).cast()),
                    _mm_loadu_si128(b.add(16).cast()),
                );
                let eq2 = _mm_cmpeq_epi8(
                    _mm_loadu_si128(a.add(32).cast()),
                    _mm_loadu_si128(b.add(32).cast()),
                );
                let eq3 = _mm_cmpeq_epi8(
                    _mm_loadu_si128(a.add(48).cast()),
                    _mm_loadu_si128(b.add(48).cast()),
                );
                let combined = _mm_and_si128(_mm_and_si128(eq0, eq1), _mm_and_si128(eq2, eq3));
                if _mm_movemask_epi8(combined) != 0xffff {
                    break;
                }
                a = a.add(64);
                b = b.add(64);
                n -= 64;
            }
            while n >= 16 {
                let va = _mm_loadu_si128(a.cast());
                let vb = _mm_loadu_si128(b.cast());
                let eq = _mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) as u32;
                let diff = eq ^ 0xffff;
                if diff != 0 {
                    let i = diff.trailing_zeros() as usize;
                    return i32::from(a.add(i).read_volatile()) - i32::from(b.add(i).read_volatile());
                }
                a = a.add(16);
                b = b.add(16);
                n -= 16;
            }
            if n >= 8 {
                let wa = a.cast::<u64>().read_unaligned();
                let wb = b.cast::<u64>().read_unaligned();
                if wa != wb {
                    let i = ((wa ^ wb).trailing_zeros() >> 3) as usize;
                    return i32::from(a.add(i).read_volatile()) - i32::from(b.add(i).read_volatile());
                }
                a = a.add(8);
                b = b.add(8);
                n -= 8;
            }
            if n >= 4 {
                let wa = a.cast::<u32>().read_unaligned();
                let wb = b.cast::<u32>().read_unaligned();
                if wa != wb {
                    let i = ((wa ^ wb).trailing_zeros() >> 3) as usize;
                    return i32::from(a.add(i).read_volatile()) - i32::from(b.add(i).read_volatile());
                }
                a = a.add(4);
                b = b.add(4);
                n -= 4;
            }
            while n != 0 {
                let ba = a.read_volatile();
                let bb = b.read_volatile();
                if ba != bb {
                    return i32::from(ba) - i32::from(bb);
                }
                a = a.add(1);
                b = b.add(1);
                n -= 1;
            }
        }
        0
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    unsafe extern "C" fn fast_memcpy_native(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        if dst == src as *mut u8 {
            return dst;
        }
        let raw = FAST_MEM_FN.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let f: NativeCall = unsafe { std::mem::transmute(raw) };
            let mut args = MemCopyArgs {
                dst: dst as u64,
                src: src as u64,
                len: n as u64,
            };
            unsafe { f(OP_MEMMOVE, (&raw mut args).cast()) };
            return dst;
        }
        unsafe { copy_overlap_safe_sse2(dst, src, n) };
        dst
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    unsafe extern "C" fn fast_memcpy_guest_native(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        if dst == src as *mut u8 {
            return dst;
        }
        if CRT_MODE_FAST.load(std::sync::atomic::Ordering::Relaxed) == 3 {
            let raw = FAST_MEM_FN.load(std::sync::atomic::Ordering::Relaxed);
            if raw != 0 {
                let f: NativeCall = unsafe { std::mem::transmute(raw) };
                let mut args = MemCopyArgs {
                    dst: dst as u64,
                    src: src as u64,
                    len: n as u64,
                };
                unsafe { f(OP_MEMMOVE, (&raw mut args).cast()) };
                return dst;
            }
        }
        unsafe { copy_overlap_safe_sse2(dst, src, n) };
        dst
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    unsafe extern "C" fn fast_memset_native(dst: *mut u8, c: i32, n: usize) -> *mut u8 {
        let raw = FAST_MEM_FN.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let f: NativeCall = unsafe { std::mem::transmute(raw) };
            let mut args = MemSetArgs {
                dst: dst as u64,
                val: (c as u8) as u64,
                len: n as u64,
            };
            unsafe { f(OP_MEMSET, (&raw mut args).cast()) };
            return dst;
        }
        unsafe { set_sse2(dst, c as u8, n) };
        dst
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    unsafe extern "C" fn fast_memset_guest_native(dst: *mut u8, c: i32, n: usize) -> *mut u8 {
        if CRT_MODE_FAST.load(std::sync::atomic::Ordering::Relaxed) == 3 {
            let raw = FAST_MEM_FN.load(std::sync::atomic::Ordering::Relaxed);
            if raw != 0 {
                let f: NativeCall = unsafe { std::mem::transmute(raw) };
                let mut args = MemSetArgs {
                    dst: dst as u64,
                    val: (c as u8) as u64,
                    len: n as u64,
                };
                unsafe { f(OP_MEMSET, (&raw mut args).cast()) };
                return dst;
            }
        }
        unsafe { set_sse2(dst, c as u8, n) };
        dst
    }

    /// Zero-ERMS overlap-safe `memcpy` for `hayt-rt.exe`'s own IAT: 3-instruction
    /// zero-frame shim dispatching `>= FAST_MEM_NATIVE_THRESHOLD` to native ARM64
    /// `OP_MEMMOVE` and smaller copies to the pure-leaf SSE2 helper.
    ///
    /// # Safety
    /// Same contract as Windows CRT `memcpy` (overlapping ranges allowed).
    #[cfg(target_arch = "x86_64")]
    #[unsafe(naked)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn fast_memcpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        core::arch::naked_asm!(
            "cmp r8, {thresh}",
            "jae {native}",
            "jmp {small}",
            thresh = const FAST_MEM_NATIVE_THRESHOLD,
            native = sym fast_memcpy_native,
            small = sym fast_memcpy_small,
        )
    }

    /// Zero-ERMS overlap-safe `memmove` for `hayt-rt.exe`'s own IAT.
    ///
    /// # Safety
    /// Same contract as C `memmove`.
    #[cfg(target_arch = "x86_64")]
    #[unsafe(naked)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn fast_memmove(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        core::arch::naked_asm!(
            "jmp {target}",
            target = sym fast_memcpy,
        )
    }

    /// VEH-safe zero-ERMS overlap-safe `memcpy` for guest title imports.
    /// Uses pure guest SSE2 (so `PAGE_READONLY` write-watch faults deliver cleanly)
    /// unless `HAYT_MAST_CRT=all-native` is explicitly set.
    ///
    /// # Safety
    /// Same contract as Windows CRT `memcpy` (overlapping ranges allowed).
    #[cfg(target_arch = "x86_64")]
    #[unsafe(naked)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn fast_memcpy_guest(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        core::arch::naked_asm!(
            "cmp r8, {thresh}",
            "jae {native}",
            "jmp {small}",
            thresh = const FAST_MEM_NATIVE_THRESHOLD,
            native = sym fast_memcpy_guest_native,
            small = sym fast_memcpy_small,
        )
    }

    /// VEH-safe zero-ERMS `memmove` for guest title imports.
    ///
    /// # Safety
    /// Same contract as C `memmove`.
    #[cfg(target_arch = "x86_64")]
    #[unsafe(naked)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn fast_memmove_guest(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        core::arch::naked_asm!(
            "jmp {target}",
            target = sym fast_memcpy_guest,
        )
    }

    /// Zero-ERMS `memset` for `hayt-rt.exe`'s own IAT: 3-instruction zero-frame
    /// shim dispatching `>= FAST_MEM_NATIVE_THRESHOLD` to native ARM64 `OP_MEMSET`
    /// and smaller fills to the pure-leaf SSE2 helper.
    ///
    /// # Safety
    /// Same contract as C `memset`.
    #[cfg(target_arch = "x86_64")]
    #[unsafe(naked)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn fast_memset(dst: *mut u8, c: i32, n: usize) -> *mut u8 {
        core::arch::naked_asm!(
            "cmp r8, {thresh}",
            "jae {native}",
            "jmp {small}",
            thresh = const FAST_MEM_NATIVE_THRESHOLD,
            native = sym fast_memset_native,
            small = sym fast_memset_small,
        )
    }

    /// VEH-safe zero-ERMS `memset` for guest title imports.
    /// Uses pure guest SSE2 (so `PAGE_READONLY` write-watch faults deliver cleanly)
    /// unless `HAYT_MAST_CRT=all-native` is explicitly set.
    ///
    /// # Safety
    /// Same contract as C `memset`.
    #[cfg(target_arch = "x86_64")]
    #[unsafe(naked)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn fast_memset_guest(dst: *mut u8, c: i32, n: usize) -> *mut u8 {
        core::arch::naked_asm!(
            "cmp r8, {thresh}",
            "jae {native}",
            "jmp {small}",
            thresh = const FAST_MEM_NATIVE_THRESHOLD,
            native = sym fast_memset_guest_native,
            small = sym fast_memset_small,
        )
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_exp2f_hook(x: f32) -> f32 {
        if let Some(y) = fast_exp2f_core(x) {
            return y;
        }
        let raw = REAL_EXP2F.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f32) -> f32 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x) };
        }
        x.exp2()
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_fmodf_hook(x: f32, y: f32) -> f32 {
        if let Some(r) = fast_fmodf_core(x, y) {
            return r;
        }
        let raw = REAL_FMODF.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f32, f32) -> f32 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x, y) };
        }
        x % y
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_floorf_hook(x: f32) -> f32 {
        fast_floorf_core(x)
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_ceilf_hook(x: f32) -> f32 {
        fast_ceilf_core(x)
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_sin_hook(x: f64) -> f64 {
        if let Some(y) = fast_sin_core(x) {
            return y;
        }
        let raw = REAL_SIN.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f64) -> f64 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x) };
        }
        x.sin()
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_cos_hook(x: f64) -> f64 {
        if let Some(y) = fast_cos_core(x) {
            return y;
        }
        let raw = REAL_COS.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f64) -> f64 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x) };
        }
        x.cos()
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_sinf_hook(x: f32) -> f32 {
        if let Some(y) = fast_sinf_core(x) {
            return y;
        }
        let raw = REAL_SINF.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f32) -> f32 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x) };
        }
        x.sin()
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_cosf_hook(x: f32) -> f32 {
        if let Some(y) = fast_cosf_core(x) {
            return y;
        }
        let raw = REAL_COSF.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f32) -> f32 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x) };
        }
        x.cos()
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_tanf_hook(x: f32) -> f32 {
        if let Some(y) = fast_tanf_core(x) {
            return y;
        }
        let raw = REAL_TANF.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f32) -> f32 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x) };
        }
        x.tan()
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_expf_hook(x: f32) -> f32 {
        if let Some(y) = fast_expf_core(x) {
            return y;
        }
        let raw = REAL_EXPF.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f32) -> f32 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x) };
        }
        x.exp()
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_logf_hook(x: f32) -> f32 {
        if let Some(y) = fast_logf_core(x) {
            return y;
        }
        let raw = REAL_LOGF.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f32) -> f32 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x) };
        }
        x.ln()
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_log2f_hook(x: f32) -> f32 {
        if let Some(y) = fast_log2f_core(x) {
            return y;
        }
        let raw = REAL_LOG2F.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f32) -> f32 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x) };
        }
        x.log2()
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_atanf_hook(x: f32) -> f32 {
        if let Some(y) = fast_atanf_core(x) {
            return y;
        }
        let raw = REAL_ATANF.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f32) -> f32 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x) };
        }
        x.atan()
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_atan2f_hook(y: f32, x: f32) -> f32 {
        if let Some(r) = fast_atan2f_core(y, x) {
            return r;
        }
        let raw = REAL_ATAN2F.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f32, f32) -> f32 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(y, x) };
        }
        y.atan2(x)
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_asinf_hook(x: f32) -> f32 {
        if let Some(y) = fast_asinf_core(x) {
            return y;
        }
        let raw = REAL_ASINF.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f32) -> f32 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x) };
        }
        x.asin()
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_acosf_hook(x: f32) -> f32 {
        if let Some(y) = fast_acosf_core(x) {
            return y;
        }
        let raw = REAL_ACOSF.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f32) -> f32 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x) };
        }
        x.acos()
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_lroundf_hook(x: f32) -> i32 {
        if let Some(r) = fast_lroundf_core(x) {
            return r;
        }
        let raw = REAL_LROUNDF.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f32) -> i32 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x) };
        }
        let d = f64::from(x);
        (if d >= 0.0 { d + 0.5 } else { d - 0.5 }) as i32
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_fmod_hook(x: f64, y: f64) -> f64 {
        if let Some(r) = fast_fmod_core(x, y) {
            return r;
        }
        let raw = REAL_FMOD.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f64, f64) -> f64 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x, y) };
        }
        x % y
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_powf_hook(x: f32, y: f32) -> f32 {
        if let Some(r) = fast_powf_core(x, y) {
            return r;
        }
        let raw = REAL_POWF.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f32, f32) -> f32 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x, y) };
        }
        x.powf(y)
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_log10f_hook(x: f32) -> f32 {
        if let Some(r) = fast_log10f_core(x) {
            return r;
        }
        let raw = REAL_LOG10F.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f32) -> f32 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x) };
        }
        x.log10()
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_tan_hook(x: f64) -> f64 {
        if let Some(r) = fast_tan_core(x) {
            return r;
        }
        let raw = REAL_TAN.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f64) -> f64 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x) };
        }
        x.tan()
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_modff_hook(x: f32, iptr: *mut f32) -> f32 {
        if let Some((frac, int)) = fast_modff_core(x) {
            unsafe { *iptr = int };
            return frac;
        }
        let raw = REAL_MODFF.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f32, *mut f32) -> f32 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x, iptr) };
        }
        let int = x.trunc();
        unsafe { *iptr = int };
        if x.is_nan() { x } else if x.is_infinite() { 0.0f32.copysign(x) } else { x - int }
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" fn hayt_modf_hook(x: f64, iptr: *mut f64) -> f64 {
        if let Some((frac, int)) = fast_modf_core(x) {
            unsafe { *iptr = int };
            return frac;
        }
        let raw = REAL_MODF.load(std::sync::atomic::Ordering::Relaxed);
        if raw != 0 {
            let real: unsafe extern "C" fn(f64, *mut f64) -> f64 = unsafe { std::mem::transmute(raw) };
            return unsafe { real(x, iptr) };
        }
        let int = x.trunc();
        unsafe { *iptr = int };
        if x.is_nan() { x } else if x.is_infinite() { 0.0f64.copysign(x) } else { x - int }
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "system" {
        fn VirtualProtect(
            lpaddress: *const c_void,
            dwsize: usize,
            flnewprotect: u32,
            lpfloldprotect: *mut u32,
        ) -> i32;
    }

    /// Walks the current executable's PE64 IAT and redirects CRT `memcpy`,
    /// `memmove`, `memset`, `memcmp`, `exp2f`, `fmodf`, `floorf`, and `ceilf`
    /// imports to zero-ERMS / native ARM64 / pure-SSE2 fast paths.
    #[cfg(target_arch = "x86_64")]
    pub fn install_crt_iat_hooks() -> usize {
        if !crt_accel_enabled() {
            return 0;
        }
        let native_mem = init_fast_crt();
        const PAGE_READWRITE: u32 = 0x04;
        const IMAGE_DIRECTORY_ENTRY_IMPORT: usize = 1;
        let mut patched = 0usize;
        // SAFETY: Walks the mapped main PE64 module headers and updates writable
        // IAT slots temporarily marked `PAGE_READWRITE`.
        unsafe {
            let base = windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null())
                as usize;
            if base == 0 {
                return 0;
            }
            let e_lfanew = ((base + 0x3c) as *const u32).read_unaligned() as usize;
            if ((base + e_lfanew) as *const u32).read_unaligned() != 0x0000_4550 {
                return 0;
            }
            let opt = base + e_lfanew + 24;
            if (opt as *const u16).read_unaligned() != 0x020b {
                return 0;
            }
            let dir_base = opt + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
            let imp_rva = (dir_base as *const u32).read_unaligned() as usize;
            let imp_size = ((dir_base + 4) as *const u32).read_unaligned() as usize;
            if imp_rva == 0 || imp_size < 20 {
                return 0;
            }
            let mut desc = base + imp_rva;
            while desc + 20 <= base + imp_rva + imp_size {
                let ilt_rva = (desc as *const u32).read_unaligned() as usize;
                let name_rva = ((desc + 12) as *const u32).read_unaligned() as usize;
                let iat_rva = ((desc + 16) as *const u32).read_unaligned() as usize;
                if name_rva == 0 {
                    break;
                }
                let dll = std::ffi::CStr::from_ptr((base + name_rva) as *const core::ffi::c_char)
                    .to_string_lossy()
                    .to_ascii_lowercase();
                if dll.starts_with("api-ms-win-crt-")
                    || dll.starts_with("ucrtbase")
                    || dll.starts_with("vcruntime140")
                {
                    let mut thunk = base + if ilt_rva != 0 { ilt_rva } else { iat_rva };
                    let mut slot = base + iat_rva;
                    loop {
                        let ent = (thunk as *const u64).read_unaligned();
                        if ent == 0 {
                            break;
                        }
                        if (ent & (1u64 << 63)) == 0 {
                            let name_ptr = (base + (ent as usize) + 2) as *const core::ffi::c_char;
                            let sym = std::ffi::CStr::from_ptr(name_ptr).to_bytes();
                            let replacement = match sym {
                                b"memcpy" => fast_memcpy as *const () as usize,
                                b"memmove" => fast_memmove as *const () as usize,
                                b"memset" => fast_memset as *const () as usize,
                                b"memcmp" => fast_memcmp as *const () as usize,
                                b"exp2f" => {
                                    let old_fn = (slot as *const usize).read_unaligned();
                                    let _ = REAL_EXP2F.compare_exchange(
                                        0,
                                        old_fn,
                                        std::sync::atomic::Ordering::Release,
                                        std::sync::atomic::Ordering::Relaxed,
                                    );
                                    hayt_exp2f_hook as *const () as usize
                                }
                                b"fmodf" => {
                                    let old_fn = (slot as *const usize).read_unaligned();
                                    let _ = REAL_FMODF.compare_exchange(
                                        0,
                                        old_fn,
                                        std::sync::atomic::Ordering::Release,
                                        std::sync::atomic::Ordering::Relaxed,
                                    );
                                    hayt_fmodf_hook as *const () as usize
                                }
                                b"floorf" => hayt_floorf_hook as *const () as usize,
                                b"ceilf" => hayt_ceilf_hook as *const () as usize,
                                b"sin" => {
                                    let _ = REAL_SIN.compare_exchange(0, (slot as *const usize).read_unaligned(), std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed);
                                    hayt_sin_hook as *const () as usize
                                }
                                b"cos" => {
                                    let _ = REAL_COS.compare_exchange(0, (slot as *const usize).read_unaligned(), std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed);
                                    hayt_cos_hook as *const () as usize
                                }
                                b"sinf" => {
                                    let _ = REAL_SINF.compare_exchange(0, (slot as *const usize).read_unaligned(), std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed);
                                    hayt_sinf_hook as *const () as usize
                                }
                                b"cosf" => {
                                    let _ = REAL_COSF.compare_exchange(0, (slot as *const usize).read_unaligned(), std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed);
                                    hayt_cosf_hook as *const () as usize
                                }
                                b"tanf" => {
                                    let _ = REAL_TANF.compare_exchange(0, (slot as *const usize).read_unaligned(), std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed);
                                    hayt_tanf_hook as *const () as usize
                                }
                                b"expf" => {
                                    let _ = REAL_EXPF.compare_exchange(0, (slot as *const usize).read_unaligned(), std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed);
                                    hayt_expf_hook as *const () as usize
                                }
                                b"logf" => {
                                    let _ = REAL_LOGF.compare_exchange(0, (slot as *const usize).read_unaligned(), std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed);
                                    hayt_logf_hook as *const () as usize
                                }
                                b"log2f" => {
                                    let _ = REAL_LOG2F.compare_exchange(0, (slot as *const usize).read_unaligned(), std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed);
                                    hayt_log2f_hook as *const () as usize
                                }
                                b"atanf" => {
                                    let _ = REAL_ATANF.compare_exchange(0, (slot as *const usize).read_unaligned(), std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed);
                                    hayt_atanf_hook as *const () as usize
                                }
                                b"atan2f" => {
                                    let _ = REAL_ATAN2F.compare_exchange(0, (slot as *const usize).read_unaligned(), std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed);
                                    hayt_atan2f_hook as *const () as usize
                                }
                                b"asinf" => {
                                    let _ = REAL_ASINF.compare_exchange(0, (slot as *const usize).read_unaligned(), std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed);
                                    hayt_asinf_hook as *const () as usize
                                }
                                b"acosf" => {
                                    let _ = REAL_ACOSF.compare_exchange(0, (slot as *const usize).read_unaligned(), std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed);
                                    hayt_acosf_hook as *const () as usize
                                }
                                b"lroundf" => {
                                    let _ = REAL_LROUNDF.compare_exchange(0, (slot as *const usize).read_unaligned(), std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed);
                                    hayt_lroundf_hook as *const () as usize
                                }
                                b"fmod" => {
                                    let _ = REAL_FMOD.compare_exchange(0, (slot as *const usize).read_unaligned(), std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed);
                                    hayt_fmod_hook as *const () as usize
                                }
                                b"powf" => {
                                    let _ = REAL_POWF.compare_exchange(0, (slot as *const usize).read_unaligned(), std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed);
                                    hayt_powf_hook as *const () as usize
                                }
                                b"log10f" => {
                                    let _ = REAL_LOG10F.compare_exchange(0, (slot as *const usize).read_unaligned(), std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed);
                                    hayt_log10f_hook as *const () as usize
                                }
                                b"tan" => {
                                    let _ = REAL_TAN.compare_exchange(0, (slot as *const usize).read_unaligned(), std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed);
                                    hayt_tan_hook as *const () as usize
                                }
                                b"modff" => {
                                    let _ = REAL_MODFF.compare_exchange(0, (slot as *const usize).read_unaligned(), std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed);
                                    hayt_modff_hook as *const () as usize
                                }
                                b"modf" => {
                                    let _ = REAL_MODF.compare_exchange(0, (slot as *const usize).read_unaligned(), std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed);
                                    hayt_modf_hook as *const () as usize
                                }
                                b"qsort" => fast_qsort as *const () as usize,
                                b"bsearch" => fast_bsearch as *const () as usize,
                                b"strlen" => fast_strlen as *const () as usize,
                                b"strcmp" => fast_strcmp as *const () as usize,
                                b"strncmp" => fast_strncmp as *const () as usize,
                                b"_stricmp" => fast_stricmp as *const () as usize,
                                b"_strnicmp" => fast_strnicmp as *const () as usize,
                                b"strchr" => fast_strchr as *const () as usize,
                                b"strrchr" => fast_strrchr as *const () as usize,
                                b"memchr" => fast_memchr as *const () as usize,
                                b"strstr" => fast_strstr as *const () as usize,
                                _ => 0,
                            };
                            if replacement != 0 {
                                let mut old_prot = 0u32;
                                if VirtualProtect(
                                    slot as *const c_void,
                                    size_of::<usize>(),
                                    PAGE_READWRITE,
                                    &mut old_prot,
                                ) != 0
                                {
                                    (slot as *mut usize).write_volatile(replacement);
                                    let _ = VirtualProtect(
                                        slot as *const c_void,
                                        size_of::<usize>(),
                                        old_prot,
                                        &mut old_prot,
                                    );
                                    patched += 1;
                                }
                            }
                        }
                        thunk += 8;
                        slot += 8;
                    }
                }
                desc += 20;
            }
        }
        tracing::info!(
            patched,
            native_mem,
            mode = CRT_MODE_FAST.load(std::sync::atomic::Ordering::Relaxed),
            "mast CRT IAT hooks installed"
        );
        patched
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub fn install_crt_iat_hooks() -> usize {
        0
    }
}

#[cfg(windows)]
pub use imp::{
    active, bcpack_decode, copy_and_hash_pages, crt_accel_enabled, dsp_convolve_block, has_cap,
    hash_bytes, init_fast_crt, install_crt_iat_hooks, safe_copy, scan_changed_ranges,
    shadow_sync_batch, texture_walk, xma_create, xma_decode, xma_drop, xma_flush, zlib_inflate,
};
#[cfg(all(windows, target_arch = "x86_64"))]
pub use imp::{
    fast_memcmp, fast_memcpy, fast_memcpy_guest, fast_memmove, fast_memmove_guest, fast_memset,
    fast_memset_guest,
};

#[cfg(not(windows))]
pub fn active() -> bool {
    false
}

#[cfg(not(windows))]
pub fn has_cap(_cap: u64) -> bool {
    false
}

#[cfg(not(windows))]
pub fn shadow_sync_batch(_items: &[ShadowSyncItem]) -> Option<u64> {
    None
}

#[cfg(not(windows))]
pub fn scan_changed_ranges(
    _ranges: &[[u32; 2]],
    _start: u64,
    _step: u64,
    _count: u32,
    _view_tag: u32,
    _keys: &[std::sync::atomic::AtomicU64],
    _out_idx: &mut Vec<u32>,
) -> Option<usize> {
    None
}

#[cfg(not(windows))]
#[allow(clippy::too_many_arguments)]
pub fn dsp_convolve_block(
    _x_re: &mut [f32],
    _x_im: &mut [f32],
    _h_re: &[f32],
    _h_im: &[f32],
    _parts: usize,
    _head: usize,
    _input: &[f32],
    _output: &mut [f32],
    _gain: f32,
    _silent: bool,
) -> bool {
    false
}

#[cfg(not(windows))]
pub fn xma_create(_channels: usize, _rate: u32) -> Option<u64> {
    None
}

#[cfg(not(windows))]
pub fn xma_decode(
    _handle: u64,
    _data: &[u8],
    _bits: usize,
    _out: &mut Vec<i16>,
) -> Option<Result<(), ()>> {
    None
}

#[cfg(not(windows))]
pub fn xma_flush(_handle: u64, _out: &mut Vec<i16>) -> bool {
    false
}

#[cfg(not(windows))]
pub fn xma_drop(_handle: u64) {}

#[cfg(not(windows))]
pub fn zlib_inflate(_source: &[u8], _out: &mut [u8]) -> Option<Result<usize, i32>> {
    None
}

#[cfg(not(windows))]
pub fn bcpack_decode(
    _mode: u8,
    _source: &[u8],
    _out: &mut [u8],
) -> Option<Result<(), &'static str>> {
    None
}

#[cfg(not(windows))]
pub fn safe_copy(_src: *const u8, _dst: *mut u8, _len: usize) -> Option<bool> {
    None
}

#[cfg(not(windows))]
pub fn hash_bytes(_bytes: &[u8], _previous: u64, _fast: bool) -> Option<(u64, bool)> {
    None
}

#[cfg(not(windows))]
pub fn copy_and_hash_pages(
    _src_base: usize,
    _dst_base: *mut u8,
    _reqs: &mut [PageVerifyReq],
    _fast: bool,
) -> bool {
    false
}

#[cfg(not(windows))]
pub fn texture_walk(_args: &mut TextureWalkArgs) -> Option<bool> {
    None
}

#[cfg(not(windows))]
pub fn crt_accel_enabled() -> bool {
    false
}

#[cfg(not(windows))]
pub fn init_fast_crt() -> bool {
    false
}

#[cfg(not(windows))]
pub fn install_crt_iat_hooks() -> usize {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_qsort_and_bsearch_exhaustive() {
        use core::ffi::c_void;
        use std::sync::atomic::{AtomicUsize, Ordering};

        static BASE_LO: AtomicUsize = AtomicUsize::new(0);
        static BASE_HI: AtomicUsize = AtomicUsize::new(0);
        static ELEM_SIZE: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn cmp_key_checked(a: *const c_void, b: *const c_void) -> i32 {
            let lo = BASE_LO.load(Ordering::Relaxed);
            let hi = BASE_HI.load(Ordering::Relaxed);
            let sz = ELEM_SIZE.load(Ordering::Relaxed);
            let pa = a as usize;
            let pb = b as usize;
            assert!(pa >= lo && pa + sz <= hi, "compar ptr a out of bounds: {pa:#x} not in [{lo:#x}, {hi:#x})");
            assert!(pb >= lo && pb + sz <= hi, "compar ptr b out of bounds: {pb:#x} not in [{lo:#x}, {hi:#x})");
            let va = unsafe { *(a.cast::<u8>()) };
            let vb = unsafe { *(b.cast::<u8>()) };
            i32::from(va).cmp(&i32::from(vb)) as i32
        }

        unsafe extern "C" fn cmp_u32_checked(a: *const c_void, b: *const c_void) -> i32 {
            let lo = BASE_LO.load(Ordering::Relaxed);
            let hi = BASE_HI.load(Ordering::Relaxed);
            let sz = ELEM_SIZE.load(Ordering::Relaxed);
            let pa = a as usize;
            let pb = b as usize;
            assert!(pa >= lo && pa + sz <= hi);
            assert!(pb >= lo && pb + sz <= hi);
            let va = unsafe { a.cast::<u32>().read_unaligned() };
            let vb = unsafe { b.cast::<u32>().read_unaligned() };
            if va < vb { -1 } else if va > vb { 1 } else { 0 }
        }

        unsafe extern "C" fn cmp_u32_bsearch(key: *const c_void, elem: *const c_void) -> i32 {
            let va = unsafe { key.cast::<u32>().read_unaligned() };
            let vb = unsafe { elem.cast::<u32>().read_unaligned() };
            if va < vb { -1 } else if va > vb { 1 } else { 0 }
        }

        // Edge cases.
        unsafe {
            fast_qsort(core::ptr::null_mut(), 10, 8, cmp_u32_checked);
            assert!(fast_bsearch(core::ptr::null(), core::ptr::null(), 0, 8, cmp_u32_bsearch).is_null());
        }

        // Test sizes 1, 4, 8, 12, 16, 24, 32, 64, 100 across lengths 0, 1, 2, 3, 15, 16, 17, 100, 1024, 4096.
        for &sz in &[1usize, 4, 8, 12, 16, 24, 32, 64, 100] {
            for &n in &[0usize, 1, 2, 3, 15, 16, 17, 100, 1024, 4096] {
                if sz >= 32 && n > 1024 {
                    continue;
                }
                let patterns = if sz >= 4 { 6 } else { 4 };
                for pat in 0..patterns {
                    let mut buf = vec![0u8; n * sz];
                    let mut seed: u64 = 0x1234_5678_9abc_def0 ^ (n as u64) ^ ((sz as u64) << 16) ^ (pat as u64);
                    for i in 0..n {
                        let v: u32 = match pat {
                            0 => i as u32,                                         // sorted
                            1 => (n - 1 - i) as u32,                               // reverse
                            2 => 42,                                               // all equal
                            3 => (i % 2) as u32,                                   // 2-value alternating
                            4 => (i % 13) as u32,                                  // sawtooth
                            _ => {                                                 // LCG random
                                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                                (seed >> 33) as u32
                            }
                        };
                        let off = i * sz;
                        if sz >= 4 {
                            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
                            for k in 4..sz {
                                buf[off + k] = (v.wrapping_add(k as u32)) as u8;
                            }
                        } else {
                            buf[off] = v as u8;
                        }
                    }
                    let want = {
                        let mut idxs: Vec<usize> = (0..n).collect();
                        idxs.sort_by_key(|&i| {
                            if sz >= 4 {
                                u32::from_le_bytes(buf[i * sz..i * sz + 4].try_into().unwrap())
                            } else {
                                u32::from(buf[i * sz])
                            }
                        });
                        idxs.iter()
                            .map(|&i| {
                                if sz >= 4 {
                                    u32::from_le_bytes(buf[i * sz..i * sz + 4].try_into().unwrap())
                                } else {
                                    u32::from(buf[i * sz])
                                }
                            })
                            .collect::<Vec<_>>()
                    };
                    BASE_LO.store(buf.as_ptr() as usize, Ordering::Relaxed);
                    BASE_HI.store(buf.as_ptr() as usize + buf.len(), Ordering::Relaxed);
                    ELEM_SIZE.store(sz, Ordering::Relaxed);
                    unsafe {
                        let cmp = if sz >= 4 { cmp_u32_checked } else { cmp_key_checked };
                        fast_qsort(buf.as_mut_ptr().cast(), n, sz, cmp);
                    }
                    for i in 0..n {
                        let got = if sz >= 4 {
                            let val = u32::from_le_bytes(buf[i * sz..i * sz + 4].try_into().unwrap());
                            for k in 4..sz {
                                assert_eq!(buf[i * sz + k], (val.wrapping_add(k as u32)) as u8, "payload corrupted sz={sz} n={n} pat={pat} i={i}");
                            }
                            val
                        } else {
                            u32::from(buf[i * sz])
                        };
                        assert_eq!(got, want[i], "mismatch sz={sz} n={n} pat={pat} i={i}");
                    }
                    if sz >= 4 && n > 0 {
                        // Verify bsearch hits existing keys and misses absent keys.
                        for probe in [0usize, n / 2, n - 1] {
                            let key = want[probe];
                            let p = unsafe {
                                fast_bsearch((&key as *const u32).cast(), buf.as_ptr().cast(), n, sz, cmp_u32_bsearch)
                            };
                            assert!(!p.is_null(), "bsearch missed present key {key}");
                            let found = unsafe { p.cast::<u32>().read_unaligned() };
                            assert_eq!(found, key);
                        }
                        let absent = u32::MAX;
                        if want.last() != Some(&absent) {
                            let p = unsafe {
                                fast_bsearch((&absent as *const u32).cast(), buf.as_ptr().cast(), n, sz, cmp_u32_bsearch)
                            };
                            assert!(p.is_null());
                        }
                    }
                }
            }
        }

        // Median-of-3 killer sequence triggering heapsort fallback on n=4096.
        let n = 4096usize;
        let mut killer: Vec<u32> = vec![0; n];
        let mut k = n / 2;
        for i in 0..k {
            killer[i] = if i % 2 == 0 { (i + 1) as u32 } else { (k + i + 1) as u32 };
        }
        for i in k..n {
            killer[i] = ((i - k) * 2 + 1) as u32;
        }
        k = n;
        let mut want = killer.clone();
        want.sort();
        BASE_LO.store(killer.as_ptr() as usize, Ordering::Relaxed);
        BASE_HI.store(killer.as_ptr() as usize + k * 4, Ordering::Relaxed);
        ELEM_SIZE.store(4, Ordering::Relaxed);
        unsafe { fast_qsort(killer.as_mut_ptr().cast(), k, 4, cmp_u32_checked) };
        assert_eq!(killer, want);
    }

    #[test]
    fn fast_strings_ctype_and_new_math_exhaustive() {
        // fast_strlen across unaligned offsets 0..32 and lengths 0..=80.
        let mut buf = vec![b'A'; 128];
        for off in 0..32usize {
            for len in 0..=80usize {
                buf.fill(b'A');
                buf[off + len] = 0;
                let got = unsafe { fast_strlen(buf.as_ptr().add(off)) };
                assert_eq!(got, len, "strlen off={off} len={len}");
            }
        }

        unsafe {
            assert_eq!(fast_strcmp(b"abc\0".as_ptr(), b"abc\0".as_ptr()), 0);
            assert!(fast_strcmp(b"\x7f\0".as_ptr(), b"\x80\0".as_ptr()) < 0);
            assert!(fast_strcmp(b"\xff\0".as_ptr(), b"\x00\0".as_ptr()) > 0);
            assert_eq!(fast_strncmp(b"abcdef\0".as_ptr(), b"abcxyz\0".as_ptr(), 3), 0);
            assert!(fast_strncmp(b"abcdef\0".as_ptr(), b"abcxyz\0".as_ptr(), 4) < 0);
            assert_eq!(fast_stricmp(b"HeLLo\0".as_ptr(), b"hEllO\0".as_ptr()), 0);
            assert!(fast_stricmp(b"\x7f\0".as_ptr(), b"\x80\0".as_ptr()) < 0);
            assert_eq!(fast_strnicmp(b"FooBar\0".as_ptr(), b"fOObAZ\0".as_ptr(), 5), 0);
            assert!(fast_strnicmp(b"FooBar\0".as_ptr(), b"fOObAZ\0".as_ptr(), 6) < 0);

            let s = b"ababa\0";
            assert_eq!(fast_strchr(s.as_ptr(), b'b' as i32), s.as_ptr().add(1) as *mut u8);
            assert_eq!(fast_strchr(s.as_ptr(), 0), s.as_ptr().add(5) as *mut u8);
            assert!(fast_strchr(s.as_ptr(), b'z' as i32).is_null());
            assert_eq!(fast_strrchr(s.as_ptr(), b'b' as i32), s.as_ptr().add(3) as *mut u8);
            assert_eq!(fast_strrchr(s.as_ptr(), 0), s.as_ptr().add(5) as *mut u8);
            assert!(fast_strrchr(s.as_ptr(), b'z' as i32).is_null());
            assert_eq!(fast_memchr(s.as_ptr(), b'b' as i32, 5), s.as_ptr().add(1) as *mut u8);
            assert!(fast_memchr(s.as_ptr(), b'b' as i32, 1).is_null());
            assert_eq!(fast_strstr(s.as_ptr(), b"\0".as_ptr()), s.as_ptr() as *mut u8);
            assert_eq!(fast_strstr(s.as_ptr(), b"bab\0".as_ptr()), s.as_ptr().add(1) as *mut u8);
            assert!(fast_strstr(s.as_ptr(), b"bbb\0".as_ptr()).is_null());

            let mut dst = [0xaa_u8; 16];
            let ret = fast_strcpy(dst.as_mut_ptr(), b"hi!\0".as_ptr());
            assert_eq!(ret, dst.as_mut_ptr());
            assert_eq!(&dst[..5], &[b'h', b'i', b'!', 0, 0xaa]);
            dst.fill(0xbb);
            fast_strncpy(dst.as_mut_ptr(), b"hi\0".as_ptr(), 6);
            assert_eq!(&dst[..7], &[b'h', b'i', 0, 0, 0, 0, 0xbb]);
            dst.fill(0xcc);
            fast_strncpy(dst.as_mut_ptr(), b"abcdef\0".as_ptr(), 3);
            assert_eq!(&dst[..4], &[b'a', b'b', b'c', 0xcc]);

            let ws = [b'a' as u16, b'x' as u16, b'a' as u16, 0];
            assert_eq!(fast_wcslen(ws.as_ptr()), 3);
            assert_eq!(fast_wcscmp(ws.as_ptr(), ws.as_ptr()), 0);
            assert_eq!(fast_wcsrchr(ws.as_ptr(), b'a' as u16), ws.as_ptr().add(2) as *mut u16);
            assert_eq!(fast_wcsrchr(ws.as_ptr(), 0), ws.as_ptr().add(3) as *mut u16);
            assert!(fast_wcsrchr(ws.as_ptr(), b'z' as u16).is_null());
        }

        // ctype including EOF (-1).
        assert_eq!(fast_tolower(-1), -1);
        assert_eq!(fast_toupper(-1), -1);
        assert_eq!(fast_isdigit(-1), 0);
        assert_eq!(fast_isspace(-1), 0);
        assert_eq!(fast_isalpha(-1), 0);
        assert_eq!(fast_isalnum(-1), 0);
        assert_eq!(fast_islower(-1), 0);
        assert_eq!(fast_isxdigit(-1), 0);
        for c in 0..=255u8 {
            let ci = i32::from(c);
            assert_eq!(fast_tolower(ci), i32::from(c.to_ascii_lowercase()));
            assert_eq!(fast_toupper(ci), i32::from(c.to_ascii_uppercase()));
            assert_eq!(fast_isdigit(ci) != 0, c.is_ascii_digit());
            assert_eq!(fast_isspace(ci) != 0, c == b' ' || (0x09..=0x0d).contains(&c));
            assert_eq!(fast_isalpha(ci) != 0, c.is_ascii_alphabetic());
            assert_eq!(fast_isalnum(ci) != 0, c.is_ascii_alphanumeric());
            assert_eq!(fast_islower(ci) != 0, c.is_ascii_lowercase());
            assert_eq!(fast_isxdigit(ci) != 0, c.is_ascii_hexdigit());
        }

        // New math cores: powf, log10f, tan, modff, modf.
        for &x in &[0.001f32, 0.25, 0.5, 1.0, 1.5, 2.0, 3.75, 10.0, 100.0] {
            for &y in &[-3.0f32, -1.5, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0] {
                if let Some(got) = fast_powf_core(x, y) {
                    let want = x.powf(y);
                    assert!(got.to_bits().abs_diff(want.to_bits()) <= 1, "powf({x}, {y}): got={got} want={want}");
                }
            }
        }
        assert_eq!(fast_powf_core(-2.0, 0.5), None);
        assert_eq!(fast_powf_core(-2.0, 2.0), Some(4.0));
        assert_eq!(fast_powf_core(f32::NAN, 0.0), Some(1.0));
        assert_eq!(fast_powf_core(1.0, f32::NAN), Some(1.0));
        assert_eq!(fast_powf_core(2.0, 200.0), None);

        for k in 1..=10_000i32 {
            let x = (k as f32) * 0.01 * (if k % 5 == 0 { 100.0 } else { 1.0 });
            let got = fast_log10f_core(x).unwrap();
            let want = x.log10();
            assert!(got.to_bits().abs_diff(want.to_bits()) <= 1, "log10f({x}): got={got} want={want}");
        }
        assert_eq!(fast_log10f_core(0.0), None);
        assert_eq!(fast_log10f_core(-1.0), None);

        for i in -10_000..=10_000i32 {
            let x = (i as f64) * 0.01;
            if let Some(got) = fast_tan_core(x) {
                let want = x.tan();
                let ulp = got.to_bits().abs_diff(want.to_bits());
                assert!(ulp <= 4 || (got - want).abs() <= 1e-13, "tan({x}): got={got} want={want} ulp={ulp}");
            }
        }
        assert_eq!(fast_tan_core(core::f64::consts::FRAC_PI_2), None);

        for &xf in &[-10.75f32, -0.0, 0.0, 0.25, 3.5, 8_388_608.0, -8_388_608.0] {
            let (frac, int) = fast_modff_core(xf).unwrap();
            let want_int = xf.trunc().copysign(xf);
            let want_frac = (xf - want_int).copysign(xf);
            assert_eq!(frac.to_bits(), want_frac.to_bits(), "modff frac {xf}");
            assert_eq!(int.to_bits(), want_int.to_bits(), "modff int {xf}");
        }
        assert_eq!(fast_modff_core(f32::INFINITY), None);
        assert_eq!(fast_modff_core(f32::NAN), None);
        for &xd in &[-10.75f64, -0.0, 0.0, 0.25, 3.5, 4_503_599_627_370_496.0, -4_503_599_627_370_496.0] {
            let (frac, int) = fast_modf_core(xd).unwrap();
            let want_int = xd.trunc().copysign(xd);
            let want_frac = (xd - want_int).copysign(xd);
            assert_eq!(frac.to_bits(), want_frac.to_bits(), "modf frac {xd}");
            assert_eq!(int.to_bits(), want_int.to_bits(), "modf int {xd}");
        }
        assert_eq!(fast_modf_core(f64::INFINITY), None);
        assert_eq!(fast_modf_core(f64::NAN), None);
    }

    #[test]
    fn fast_fmodf_core_matches_libm_bit_exact() {
        let vals: [f32; 16] = [
            -0.0, 0.0, 0.1, -0.1, 0.37, -1.25, 3.5, -7.25, 16.0, 100.5, -1000.75, 1e6, -1e6,
            1e-5, f32::MIN_POSITIVE, 6.283_185_5,
        ];
        for &x in &vals {
            for &y in &vals {
                if let Some(got) = fast_fmodf_core(x, y) {
                    let want = x % y;
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "fmodf({x}, {y}): got={got} ({:#x}) want={want} ({:#x})",
                        got.to_bits(),
                        want.to_bits()
                    );
                }
            }
        }
        assert_eq!(fast_fmodf_core(1.0, 0.0), None);
        assert_eq!(fast_fmodf_core(f32::INFINITY, 2.0), None);
        assert_eq!(fast_fmodf_core(f32::NAN, 2.0), None);
        assert_eq!(fast_fmodf_core(1e20, 1e-3), None);
        assert_eq!(fast_fmodf_core(-4.0, 2.0).unwrap().to_bits(), (-0.0f32).to_bits());
        assert_eq!(fast_fmodf_core(4.0, -2.0).unwrap().to_bits(), (0.0f32).to_bits());
        // Subnormals, |x| == |y|, |x| < |y| with all 4 sign combos, and ±0/±inf/NaN.
        let sub_pos = f32::from_bits(1);
        let sub_neg = -sub_pos;
        assert_eq!(fast_fmodf_core(sub_pos, 1.0).unwrap().to_bits(), sub_pos.to_bits());
        assert_eq!(fast_fmodf_core(sub_neg, 1.0).unwrap().to_bits(), sub_neg.to_bits());
        assert_eq!(fast_fmodf_core(sub_pos, sub_pos).unwrap().to_bits(), 0.0f32.to_bits());
        assert_eq!(fast_fmodf_core(sub_neg, sub_pos).unwrap().to_bits(), (-0.0f32).to_bits());
        for &sx in &[1.0f32, -1.0] {
            for &sy in &[1.0f32, -1.0] {
                let x = 3.5 * sx;
                let y = 3.5 * sy;
                assert_eq!(fast_fmodf_core(x, y).unwrap().to_bits(), 0.0f32.copysign(sx).to_bits());
                let xs = 1.25 * sx;
                let ys = 3.5 * sy;
                assert_eq!(fast_fmodf_core(xs, ys).unwrap().to_bits(), xs.to_bits());
                let xz = 0.0f32.copysign(sx);
                assert_eq!(fast_fmodf_core(xz, ys).unwrap().to_bits(), xz.to_bits());
            }
        }
        assert_eq!(fast_fmodf_core(1.0, -0.0), None);
        assert_eq!(fast_fmodf_core(f32::NEG_INFINITY, 2.0), None);
        assert_eq!(fast_fmodf_core(1.0, f32::INFINITY), None);
        assert_eq!(fast_fmodf_core(1.0, f32::NEG_INFINITY), None);
        assert_eq!(fast_fmodf_core(1.0, f32::NAN), None);
        assert_eq!(fast_fmod_core(1.0, -0.0), None);
        assert_eq!(fast_fmod_core(f64::NEG_INFINITY, 2.0), None);
        assert_eq!(fast_fmod_core(1.0, f64::INFINITY), None);
        assert_eq!(fast_fmod_core(1.0, f64::NAN), None);
        assert_eq!(fast_fmod_core(10.0, 3.0), None);
        for &sx in &[1.0f64, -1.0] {
            for &sy in &[1.0f64, -1.0] {
                assert_eq!(fast_fmod_core(3.5 * sx, 3.5 * sy).unwrap().to_bits(), 0.0f64.copysign(sx).to_bits());
                assert_eq!(fast_fmod_core(1.25 * sx, 3.5 * sy).unwrap().to_bits(), (1.25 * sx).to_bits());
            }
        }
        assert_eq!(fast_lroundf_core(0.499_999_97f32), Some(0));
        assert_eq!(fast_lroundf_core(-0.499_999_97f32), Some(0));
        assert_eq!(fast_lroundf_core(0.5f32), Some(1));
        assert_eq!(fast_lroundf_core(-0.5f32), Some(-1));
        assert_eq!(fast_lroundf_core(2.5f32), Some(3));
        assert_eq!(fast_lroundf_core(-2.5f32), Some(-3));
        assert_eq!(fast_lroundf_core(f32::NAN), None);
        assert_eq!(fast_lroundf_core(f32::INFINITY), None);
        assert_eq!(fast_lroundf_core(3e9), None);
    }

    #[test]
    fn fast_trig_exp_log_match_libm_within_one_ulp() {
        for i in -20_000..=20_000i32 {
            let x = (i as f64) * 0.05;
            let s = fast_sin_core(x).unwrap();
            let c = fast_cos_core(x).unwrap();
            let ws = x.sin();
            let wc = x.cos();
            let s_ulp = s.to_bits().abs_diff(ws.to_bits());
            let c_ulp = c.to_bits().abs_diff(wc.to_bits());
            assert!(s_ulp <= 2 || (s - ws).abs() <= 1e-14, "sin({x}): got={s} want={ws} ulp={s_ulp}");
            assert!(c_ulp <= 2 || (c - wc).abs() <= 1e-14, "cos({x}): got={c} want={wc} ulp={c_ulp}");
            let xf = x as f32;
            let sf = fast_sinf_core(xf).unwrap();
            let cf = fast_cosf_core(xf).unwrap();
            assert!(sf.to_bits().abs_diff(xf.sin().to_bits()) <= 1, "sinf({xf})");
            assert!(cf.to_bits().abs_diff(xf.cos().to_bits()) <= 1, "cosf({xf})");
            if let Some(tf) = fast_tanf_core(xf) {
                assert!(tf.to_bits().abs_diff(xf.tan().to_bits()) <= 1, "tanf({xf}): got={tf} want={}", xf.tan());
            }
        }
        for &large in &[1000.0f64, -1000.0, 12345.6789, -54321.5, 99999.25] {
            let s = fast_sin_core(large).unwrap();
            let c = fast_cos_core(large).unwrap();
            assert!((s - large.sin()).abs() <= 1e-13, "sin({large})");
            assert!((c - large.cos()).abs() <= 1e-13, "cos({large})");
        }
        assert_eq!(fast_sin_core(-0.0).unwrap().to_bits(), (-0.0f64).to_bits());
        assert_eq!(fast_cos_core(-0.0).unwrap().to_bits(), 1.0f64.to_bits());
        assert_eq!(fast_sin_core(f64::NAN), None);
        assert_eq!(fast_sin_core(2e6), None);
        assert_eq!(fast_cos_core(f64::INFINITY), None);

        for i in -8700..=8800i32 {
            let x = (i as f32) * 0.01;
            let got = fast_expf_core(x).unwrap();
            assert!(got.to_bits().abs_diff(x.exp().to_bits()) <= 1, "expf({x})");
        }
        assert_eq!(fast_expf_core(-88.0), None);
        assert_eq!(fast_expf_core(89.0), None);

        for k in 1..=20_000i32 {
            let x = (k as f32) * 0.005 * (if k % 3 == 0 { 100.0 } else { 1.0 });
            let l2 = fast_log2f_core(x).unwrap();
            let ln = fast_logf_core(x).unwrap();
            assert!(l2.to_bits().abs_diff(x.log2().to_bits()) <= 1, "log2f({x})");
            assert!(ln.to_bits().abs_diff(x.ln().to_bits()) <= 1, "logf({x})");
        }
        assert_eq!(fast_logf_core(0.0), None);
        assert_eq!(fast_log2f_core(-1.0), None);
        assert_eq!(fast_logf_core(f32::from_bits(1)), None);

        for i in -5000..=5000i32 {
            let x = (i as f32) * 0.01;
            let a = fast_atanf_core(x).unwrap();
            assert!(a.to_bits().abs_diff(x.atan().to_bits()) <= 1, "atanf({x})");
            let u = (i as f32) / 5000.0;
            let s = fast_asinf_core(u).unwrap();
            let c = fast_acosf_core(u).unwrap();
            assert!(s.to_bits().abs_diff(u.asin().to_bits()) <= 1, "asinf({u})");
            assert!(c.to_bits().abs_diff(u.acos().to_bits()) <= 1, "acosf({u})");
        }
        assert_eq!(fast_asinf_core(1.1), None);
        assert_eq!(fast_acosf_core(-1.1), None);
        // Signed zero, subnormal, and near-boundary regression checks.
        assert_eq!(
            fast_acosf_core(-0.0f32).unwrap().to_bits(),
            core::f32::consts::FRAC_PI_2.to_bits()
        );
        for &u in &[
            -1.0f32,
            -f32::from_bits(0x3f7f_ffff),
            -f32::from_bits(1),
            -0.0f32,
            0.0f32,
            f32::from_bits(1),
            f32::from_bits(0x3f7f_ffff),
            1.0f32,
        ] {
            let got = fast_acosf_core(u).unwrap();
            let want = u.acos();
            assert!(
                got.to_bits().abs_diff(want.to_bits()) <= 1,
                "acosf({u:?} / {:#010x}): got={got:?} ({:#010x}) want={want:?} ({:#010x})",
                u.to_bits(),
                got.to_bits(),
                want.to_bits()
            );
        }
        assert_eq!(fast_asinf_core(-0.0f32).unwrap().to_bits(), (-0.0f32).to_bits());
        assert_eq!(fast_atanf_core(-0.0f32).unwrap().to_bits(), (-0.0f32).to_bits());
        assert_eq!(fast_sinf_core(-0.0f32).unwrap().to_bits(), (-0.0f32).to_bits());
        assert_eq!(fast_cosf_core(-0.0f32).unwrap().to_bits(), 1.0f32.to_bits());
        assert_eq!(fast_tanf_core(-0.0f32).unwrap().to_bits(), (-0.0f32).to_bits());
        assert_eq!(fast_expf_core(-0.0f32).unwrap().to_bits(), 1.0f32.to_bits());
        assert_eq!(fast_exp2f_core(-0.0f32).unwrap().to_bits(), 1.0f32.to_bits());
        assert_eq!(fast_powf_core(-0.0f32, 1.0f32).unwrap().to_bits(), (-0.0f32).to_bits());
        assert_eq!(fast_powf_core(-0.0f32, 2.0f32).unwrap().to_bits(), 0.0f32.to_bits());
        assert_eq!(fast_powf_core(-0.0f32, 0.5f32).unwrap().to_bits(), 0.0f32.to_bits());
        assert_eq!(fast_lroundf_core(-0.0f32), Some(0));
        for &y in &[-3.5f32, -1.0, -0.0, 0.0, 1.0, 3.5] {
            for &x in &[-3.5f32, -1.0, -0.0, 0.0, 1.0, 3.5] {
                if let Some(got) = fast_atan2f_core(y, x) {
                    let want = y.atan2(x);
                    assert!(got.to_bits().abs_diff(want.to_bits()) <= 1, "atan2f({y}, {x}): got={got} want={want}");
                }
            }
        }
    }

    /// Mirrors `fast_memcmp` (16-byte chunk, 8-byte, 4-byte, and 1-byte tails
    /// with unsigned byte subtraction) across lengths `0..=160` and mismatches
    /// at every offset including signed-boundary bytes (`0x7f`/`0x80`/`0x00`/`0xff`).
    #[test]
    fn fast_memcmp_algorithm_matches_slice_cmp() {
        fn ref_memcmp(a: &[u8], b: &[u8]) -> i32 {
            let mut i = 0usize;
            let mut rem = a.len();
            assert_eq!(rem, b.len());
            if rem == 0 {
                return 0;
            }
            while rem >= 64 {
                if a[i..i + 64] != b[i..i + 64] {
                    break;
                }
                i += 64;
                rem -= 64;
            }
            while rem >= 16 {
                let mut diff = 0u32;
                for k in 0..16 {
                    if a[i + k] != b[i + k] {
                        diff |= 1u32 << k;
                    }
                }
                if diff != 0 {
                    let j = diff.trailing_zeros() as usize;
                    return i32::from(a[i + j]) - i32::from(b[i + j]);
                }
                i += 16;
                rem -= 16;
            }
            if rem >= 8 {
                let wa = u64::from_le_bytes(a[i..i + 8].try_into().unwrap());
                let wb = u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
                if wa != wb {
                    let j = ((wa ^ wb).trailing_zeros() >> 3) as usize;
                    return i32::from(a[i + j]) - i32::from(b[i + j]);
                }
                i += 8;
                rem -= 8;
            }
            if rem >= 4 {
                let wa = u32::from_le_bytes(a[i..i + 4].try_into().unwrap());
                let wb = u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
                if wa != wb {
                    let j = ((wa ^ wb).trailing_zeros() >> 3) as usize;
                    return i32::from(a[i + j]) - i32::from(b[i + j]);
                }
                i += 4;
                rem -= 4;
            }
            while rem != 0 {
                if a[i] != b[i] {
                    return i32::from(a[i]) - i32::from(b[i]);
                }
                i += 1;
                rem -= 1;
            }
            0
        }

        let pairs: [(u8, u8); 6] = [
            (0x00, 0x01),
            (0x7f, 0x80),
            (0x80, 0x7f),
            (0x00, 0xff),
            (0xff, 0x00),
            (0xfe, 0xff),
        ];
        for n in 0..=256usize {
            let a: Vec<u8> = (0..n).map(|k| k.wrapping_mul(29) as u8).collect();
            let b = a.clone();
            assert_eq!(ref_memcmp(&a, &b), 0, "equal n={n}");
            for off in 0..n {
                for &(va, vb) in &pairs {
                    let mut x = a.clone();
                    let mut y = a.clone();
                    x[off] = va;
                    y[off] = vb;
                    let got = ref_memcmp(&x, &y);
                    let want = x.cmp(&y);
                    assert_eq!(got.cmp(&0), want, "n={n} off={off} {va:#x} vs {vb:#x} got={got}");
                    assert_eq!(got, i32::from(va) - i32::from(vb), "exact diff n={n} off={off}");
                }
            }
        }
    }

    #[test]
    fn fast_exp2f_core_matches_libm_within_zero_to_one_ulp() {
        let mut max_ulp = 0u32;
        for i in 0..=50_600 {
            let x = -126.0f32 + (i as f32) * (253.0f32 / 50_600.0f32);
            if !(-126.0..=127.0).contains(&x) {
                continue;
            }
            let got = fast_exp2f_core(x).expect("in range");
            let want = x.exp2();
            let ulp = got.to_bits().abs_diff(want.to_bits());
            max_ulp = max_ulp.max(ulp);
            assert!(
                ulp <= 1,
                "exp2f({x}): got={got} want={want} ulp={ulp}"
            );
        }
        assert!(max_ulp <= 1, "max_ulp={max_ulp}");
        for &k in &[-126.0f32, -10.0, -1.0, -0.5, 0.0, 0.5, 1.0, 10.0, 127.0] {
            assert_eq!(fast_exp2f_core(k).unwrap().to_bits(), k.exp2().to_bits(), "k={k}");
        }
        assert_eq!(fast_exp2f_core(-126.1), None);
        assert_eq!(fast_exp2f_core(127.1), None);
        assert_eq!(fast_exp2f_core(f32::NAN), None);
        assert_eq!(fast_exp2f_core(f32::INFINITY), None);
    }

    #[test]
    fn fast_floorf_core_bit_exact() {
        let specials: [f32; 22] = [
            0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::MIN_POSITIVE, -f32::MIN_POSITIVE,
            1e-40, -1e-40, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0, 8_388_607.5, -8_388_607.5,
            8_388_608.0, -8_388_608.0, 16_777_216.0, -16_777_216.0, f32::MAX, f32::MIN,
        ];
        for &x in &specials {
            assert_eq!(
                fast_floorf_core(x).to_bits(),
                x.floor().to_bits(),
                "floorf({x:?})"
            );
        }
        assert!(fast_floorf_core(f32::NAN).is_nan());
        for i in -50_000..=50_000i32 {
            let x = (i as f32) * 0.02;
            assert_eq!(
                fast_floorf_core(x).to_bits(),
                x.floor().to_bits(),
                "floorf({x})"
            );
        }
    }

    #[test]
    fn fast_ceilf_core_bit_exact() {
        let specials: [f32; 22] = [
            0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::MIN_POSITIVE, -f32::MIN_POSITIVE,
            1e-40, -1e-40, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0, 8_388_607.5, -8_388_607.5,
            8_388_608.0, -8_388_608.0, 16_777_216.0, -16_777_216.0, f32::MAX, f32::MIN,
        ];
        for &x in &specials {
            assert_eq!(
                fast_ceilf_core(x).to_bits(),
                x.ceil().to_bits(),
                "ceilf({x:?})"
            );
        }
        assert!(fast_ceilf_core(f32::NAN).is_nan());
        for i in -50_000..=50_000i32 {
            let x = (i as f32) * 0.02;
            assert_eq!(
                fast_ceilf_core(x).to_bits(),
                x.ceil().to_bits(),
                "ceilf({x})"
            );
        }
    }

    /// Mirrors `copy_overlap_safe_sse2` (64-byte unrolled forward, 16-byte forward,
    /// small forward tail; 16-byte backward + byte backward tail) across every length
    /// `0..=160` and every overlap shift `-64..=64` against `Vec::copy_within`.
    #[test]
    fn overlap_safe_copy_algorithm_matches_copy_within_exhaustive() {
        fn ref_copy(buf: &mut [u8], dst: usize, src: usize, n: usize) {
            if n == 0 || dst == src {
                return;
            }
            if dst <= src || dst >= src + n {
                let mut d = dst;
                let mut s = src;
                let mut rem = n;
                while rem >= 64 {
                    let mut tmp = [0u8; 64];
                    tmp.copy_from_slice(&buf[s..s + 64]);
                    buf[d..d + 64].copy_from_slice(&tmp);
                    s += 64;
                    d += 64;
                    rem -= 64;
                }
                while rem >= 16 {
                    let mut tmp = [0u8; 16];
                    tmp.copy_from_slice(&buf[s..s + 16]);
                    buf[d..d + 16].copy_from_slice(&tmp);
                    s += 16;
                    d += 16;
                    rem -= 16;
                }
                if rem != 0 {
                    for i in 0..rem {
                        let b = buf[s + i];
                        buf[d + i] = b;
                    }
                }
            } else {
                let mut rem = n;
                while rem >= 16 {
                    rem -= 16;
                    let mut tmp = [0u8; 16];
                    tmp.copy_from_slice(&buf[src + rem..src + rem + 16]);
                    buf[dst + rem..dst + rem + 16].copy_from_slice(&tmp);
                }
                while rem > 0 {
                    rem -= 1;
                    let b = buf[src + rem];
                    buf[dst + rem] = b;
                }
            }
        }

        const BASE: usize = 64;
        for n in 0..=256usize {
            let init: Vec<u8> = (0..BASE + n + 64).map(|i| (i.wrapping_mul(37) ^ 0x5a) as u8).collect();
            for shift in -64isize..=64isize {
                let src = BASE;
                let dst = (BASE as isize + shift) as usize;
                let mut got = init.clone();
                let mut want = init.clone();
                ref_copy(&mut got, dst, src, n);
                want.copy_within(src..src + n, dst);
                assert_eq!(got, want, "n={n} shift={shift}");
            }
        }
    }
}
