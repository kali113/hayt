//! Real macOS ARM64 implementations of Windows C runtime (UCRT) functions for `hayt-native`.
//!
//! ABI rules observed throughout:
//! - `wchar_t` on Windows is 16-bit (`u16`), never 32-bit macOS `wchar_t`.
//! - `long` on Windows x64 is 32-bit (`i32`/`u32`), never 64-bit LP64 `long`.
//! - All exported entries here perform real work; no fake-success stubs.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering};

use hayt_rt::{Binding, Import};

// ============================================================================
// Math (`api-ms-win-crt-math-l1-1-0.dll`)
// ============================================================================

extern "C" fn crt_acos(x: f64) -> f64 { x.acos() }
extern "C" fn crt_acosf(x: f32) -> f32 { x.acos() }
extern "C" fn crt_asin(x: f64) -> f64 { x.asin() }
extern "C" fn crt_asinf(x: f32) -> f32 { x.asin() }
extern "C" fn crt_atan(x: f64) -> f64 { x.atan() }
extern "C" fn crt_atan2(y: f64, x: f64) -> f64 { y.atan2(x) }
extern "C" fn crt_atan2f(y: f32, x: f32) -> f32 { y.atan2(x) }
extern "C" fn crt_atanf(x: f32) -> f32 { x.atan() }
extern "C" fn crt_cbrtf(x: f32) -> f32 { x.cbrt() }
extern "C" fn crt_ceilf(x: f32) -> f32 { x.ceil() }
extern "C" fn crt_cos(x: f64) -> f64 { x.cos() }
extern "C" fn crt_cosf(x: f32) -> f32 { x.cos() }
extern "C" fn crt_exp(x: f64) -> f64 { x.exp() }
extern "C" fn crt_exp2(x: f64) -> f64 { x.exp2() }
extern "C" fn crt_exp2f(x: f32) -> f32 { x.exp2() }
extern "C" fn crt_expf(x: f32) -> f32 { x.exp() }
extern "C" fn crt_fmod(x: f64, y: f64) -> f64 { x % y }
extern "C" fn crt_fmodf(x: f32, y: f32) -> f32 { x % y }
extern "C" fn crt_log(x: f64) -> f64 { x.ln() }
extern "C" fn crt_log10f(x: f32) -> f32 { x.log10() }
extern "C" fn crt_log2(x: f64) -> f64 { x.log2() }
extern "C" fn crt_log2f(x: f32) -> f32 { x.log2() }
extern "C" fn crt_logf(x: f32) -> f32 { x.ln() }
extern "C" fn crt_lroundf(x: f32) -> i32 { x.round() as i32 }
extern "C" fn crt_pow(x: f64, y: f64) -> f64 { x.powf(y) }
extern "C" fn crt_powf(x: f32, y: f32) -> f32 { x.powf(y) }
extern "C" fn crt_sin(x: f64) -> f64 { x.sin() }
extern "C" fn crt_sinf(x: f32) -> f32 { x.sin() }
extern "C" fn crt_sinhf(x: f32) -> f32 { x.sinh() }
extern "C" fn crt_tan(x: f64) -> f64 { x.tan() }
extern "C" fn crt_tanf(x: f32) -> f32 { x.tan() }

unsafe extern "C" {
    fn erff(x: f32) -> f32;
    fn modf(x: f64, iptr: *mut f64) -> f64;
    fn modff(x: f32, iptr: *mut f32) -> f32;
    fn nextafterf(x: f32, y: f32) -> f32;
    fn nexttowardf(x: f32, y: f64) -> f32;
    fn remainderf(x: f32, y: f32) -> f32;
    fn malloc(size: usize) -> *mut c_void;
    fn calloc(nmemb: usize, size: usize) -> *mut c_void;
    fn realloc(ptr: *mut c_void, size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
}

extern "C" fn crt_erff(x: f32) -> f32 {
    unsafe { erff(x) }
}
extern "C" fn crt_modf(x: f64, iptr: *mut f64) -> f64 {
    unsafe { modf(x, iptr) }
}
extern "C" fn crt_modff(x: f32, iptr: *mut f32) -> f32 {
    unsafe { modff(x, iptr) }
}
extern "C" fn crt_nextafterf(x: f32, y: f32) -> f32 {
    unsafe { nextafterf(x, y) }
}
extern "C" fn crt_nexttowardf(x: f32, y: f64) -> f32 {
    unsafe { nexttowardf(x, y) }
}
extern "C" fn crt_remainderf(x: f32, y: f32) -> f32 {
    unsafe { remainderf(x, y) }
}

/// MSVC `_dtest` classification codes (`_FPCLASS_*` short): 0=zero, 1=inf, 2=nan, -1=normal, -2=subnormal.
unsafe extern "C" fn crt_dtest(px: *const f64) -> i32 {
    let x = unsafe { *px };
    match x.classify() {
        core::num::FpCategory::Zero => 0,
        core::num::FpCategory::Infinite => 1,
        core::num::FpCategory::Nan => 2,
        core::num::FpCategory::Normal => -1,
        core::num::FpCategory::Subnormal => -2,
    }
}

unsafe extern "C" fn crt_fdtest(px: *const f32) -> i32 {
    let x = unsafe { *px };
    match x.classify() {
        core::num::FpCategory::Zero => 0,
        core::num::FpCategory::Infinite => 1,
        core::num::FpCategory::Nan => 2,
        core::num::FpCategory::Normal => -1,
        core::num::FpCategory::Subnormal => -2,
    }
}

extern "C" fn crt_fdsign(x: f32) -> i32 {
    if x.to_bits() >> 31 != 0 { 0x8000 } else { 0 }
}

// ============================================================================
// Heap (`api-ms-win-crt-heap-l1-1-0.dll`)
// ============================================================================

extern "C" fn crt_malloc(size: usize) -> *mut c_void { unsafe { malloc(size) } }
extern "C" fn crt_calloc(n: usize, sz: usize) -> *mut c_void { unsafe { calloc(n, sz) } }
extern "C" fn crt_realloc(p: *mut c_void, sz: usize) -> *mut c_void { unsafe { realloc(p, sz) } }
extern "C" fn crt_free(p: *mut c_void) { unsafe { free(p) } }

// ============================================================================
// String & ctype (`api-ms-win-crt-string-l1-1-0.dll`, 16-bit wchar_t)
// ============================================================================

unsafe fn cstr_len(s: *const u8) -> usize {
    let mut n = 0usize;
    while unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    n
}

unsafe fn wcstr_len(s: *const u16) -> usize {
    let mut n = 0usize;
    while unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    n
}

fn ascii_lower(b: u8) -> u8 {
    if b.is_ascii_uppercase() { b + 32 } else { b }
}

extern "C" fn crt_strlen(s: *const u8) -> usize { unsafe { cstr_len(s) } }
extern "C" fn crt_wcslen(s: *const u16) -> usize { unsafe { wcstr_len(s) } }

extern "C" fn crt_strcmp(a: *const u8, b: *const u8) -> i32 {
    let mut i = 0;
    loop {
        let ca = unsafe { *a.add(i) };
        let cb = unsafe { *b.add(i) };
        if ca != cb || ca == 0 {
            return i32::from(ca) - i32::from(cb);
        }
        i += 1;
    }
}

extern "C" fn crt_strncmp(a: *const u8, b: *const u8, n: usize) -> i32 {
    for i in 0..n {
        let ca = unsafe { *a.add(i) };
        let cb = unsafe { *b.add(i) };
        if ca != cb || ca == 0 {
            return i32::from(ca) - i32::from(cb);
        }
    }
    0
}

extern "C" fn crt_stricmp(a: *const u8, b: *const u8) -> i32 {
    let mut i = 0;
    loop {
        let ca = ascii_lower(unsafe { *a.add(i) });
        let cb = ascii_lower(unsafe { *b.add(i) });
        if ca != cb || ca == 0 {
            return i32::from(ca) - i32::from(cb);
        }
        i += 1;
    }
}

extern "C" fn crt_strnicmp(a: *const u8, b: *const u8, n: usize) -> i32 {
    for i in 0..n {
        let ca = ascii_lower(unsafe { *a.add(i) });
        let cb = ascii_lower(unsafe { *b.add(i) });
        if ca != cb || ca == 0 {
            return i32::from(ca) - i32::from(cb);
        }
    }
    0
}

extern "C" fn crt_wcscmp(a: *const u16, b: *const u16) -> i32 {
    let mut i = 0;
    loop {
        let ca = unsafe { *a.add(i) };
        let cb = unsafe { *b.add(i) };
        if ca != cb || ca == 0 {
            return i32::from(ca) - i32::from(cb);
        }
        i += 1;
    }
}

extern "C" fn crt_wcscoll(a: *const u16, b: *const u16) -> i32 { crt_wcscmp(a, b) }

fn w_lower(c: u16) -> u16 {
    if (b'A' as u16..=b'Z' as u16).contains(&c) { c + 32 } else { c }
}

extern "C" fn crt_wcsnicmp(a: *const u16, b: *const u16, n: usize) -> i32 {
    for i in 0..n {
        let ca = w_lower(unsafe { *a.add(i) });
        let cb = w_lower(unsafe { *b.add(i) });
        if ca != cb || ca == 0 {
            return i32::from(ca) - i32::from(cb);
        }
    }
    0
}

extern "C" fn crt_wcsicoll(a: *const u16, b: *const u16) -> i32 {
    let mut i = 0;
    loop {
        let ca = w_lower(unsafe { *a.add(i) });
        let cb = w_lower(unsafe { *b.add(i) });
        if ca != cb || ca == 0 {
            return i32::from(ca) - i32::from(cb);
        }
        i += 1;
    }
}

extern "C" fn crt_strcpy(dst: *mut u8, src: *const u8) -> *mut u8 {
    let len = unsafe { cstr_len(src) };
    unsafe { core::ptr::copy_nonoverlapping(src, dst, len + 1) };
    dst
}

extern "C" fn crt_strcpy_s(dst: *mut u8, dst_sz: usize, src: *const u8) -> i32 {
    if dst.is_null() || dst_sz == 0 { return 22; }
    if src.is_null() { unsafe { *dst = 0 }; return 22; }
    let len = unsafe { cstr_len(src) };
    if len + 1 > dst_sz { unsafe { *dst = 0 }; return 34; }
    unsafe { core::ptr::copy_nonoverlapping(src, dst, len + 1) };
    0
}

extern "C" fn crt_strncpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    let mut i = 0;
    while i < n {
        let c = unsafe { *src.add(i) };
        unsafe { dst.add(i).write(c) };
        i += 1;
        if c == 0 { break; }
    }
    while i < n {
        unsafe { dst.add(i).write(0) };
        i += 1;
    }
    dst
}

extern "C" fn crt_strncpy_s(dst: *mut u8, dst_sz: usize, src: *const u8, count: usize) -> i32 {
    if dst.is_null() || dst_sz == 0 { return 22; }
    if src.is_null() { unsafe { *dst = 0 }; return 22; }
    let truncate = count == usize::MAX;
    let max_copy = if truncate { dst_sz - 1 } else { count.min(dst_sz - 1) };
    let mut i = 0;
    while i < max_copy {
        let c = unsafe { *src.add(i) };
        if c == 0 {
            unsafe { dst.add(i).write(0) };
            return 0;
        }
        unsafe { dst.add(i).write(c) };
        i += 1;
    }
    if truncate || i == count || unsafe { *src.add(i) } == 0 {
        unsafe { dst.add(i).write(0) };
        0
    } else {
        unsafe { *dst = 0 };
        34
    }
}

extern "C" fn crt_strcat(dst: *mut u8, src: *const u8) -> *mut u8 {
    let dlen = unsafe { cstr_len(dst) };
    let slen = unsafe { cstr_len(src) };
    unsafe { core::ptr::copy_nonoverlapping(src, dst.add(dlen), slen + 1) };
    dst
}

extern "C" fn crt_strcat_s(dst: *mut u8, dst_sz: usize, src: *const u8) -> i32 {
    if dst.is_null() || dst_sz == 0 { return 22; }
    if src.is_null() { unsafe { *dst = 0 }; return 22; }
    let dlen = unsafe { cstr_len(dst) };
    let slen = unsafe { cstr_len(src) };
    if dlen + slen + 1 > dst_sz { unsafe { *dst = 0 }; return 34; }
    unsafe { core::ptr::copy_nonoverlapping(src, dst.add(dlen), slen + 1) };
    0
}

extern "C" fn crt_strncat(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    let dlen = unsafe { cstr_len(dst) };
    let mut i = 0;
    while i < n {
        let c = unsafe { *src.add(i) };
        if c == 0 { break; }
        unsafe { dst.add(dlen + i).write(c) };
        i += 1;
    }
    unsafe { dst.add(dlen + i).write(0) };
    dst
}

extern "C" fn crt_wcsncpy(dst: *mut u16, src: *const u16, n: usize) -> *mut u16 {
    let mut i = 0;
    while i < n {
        let c = unsafe { *src.add(i) };
        unsafe { dst.add(i).write(c) };
        i += 1;
        if c == 0 { break; }
    }
    while i < n {
        unsafe { dst.add(i).write(0) };
        i += 1;
    }
    dst
}

extern "C" fn crt_wcscat_s(dst: *mut u16, dst_elems: usize, src: *const u16) -> i32 {
    if dst.is_null() || dst_elems == 0 { return 22; }
    if src.is_null() { unsafe { *dst = 0 }; return 22; }
    let dlen = unsafe { wcstr_len(dst) };
    let slen = unsafe { wcstr_len(src) };
    if dlen + slen + 1 > dst_elems { unsafe { *dst = 0 }; return 34; }
    unsafe { core::ptr::copy_nonoverlapping(src, dst.add(dlen), slen + 1) };
    0
}

fn contains_byte(set: *const u8, c: u8) -> bool {
    let mut i = 0;
    loop {
        let s = unsafe { *set.add(i) };
        if s == 0 { return false; }
        if s == c { return true; }
        i += 1;
    }
}

extern "C" fn crt_strcspn(s: *const u8, reject: *const u8) -> usize {
    let mut i = 0;
    loop {
        let c = unsafe { *s.add(i) };
        if c == 0 || contains_byte(reject, c) {
            return i;
        }
        i += 1;
    }
}

extern "C" fn crt_strpbrk(s: *const u8, accept: *const u8) -> *const u8 {
    let mut i = 0;
    loop {
        let c = unsafe { *s.add(i) };
        if c == 0 { return core::ptr::null(); }
        if contains_byte(accept, c) {
            return unsafe { s.add(i) };
        }
        i += 1;
    }
}

extern "C" fn crt_strtok_s(s: *mut u8, delim: *const u8, ctx: *mut *mut u8) -> *mut u8 {
    let mut cur = if !s.is_null() { s } else { unsafe { *ctx } };
    if cur.is_null() { return core::ptr::null_mut(); }
    while unsafe { *cur } != 0 && contains_byte(delim, unsafe { *cur }) {
        cur = unsafe { cur.add(1) };
    }
    if unsafe { *cur } == 0 {
        unsafe { *ctx = cur };
        return core::ptr::null_mut();
    }
    let start = cur;
    while unsafe { *cur } != 0 && !contains_byte(delim, unsafe { *cur }) {
        cur = unsafe { cur.add(1) };
    }
    if unsafe { *cur } != 0 {
        unsafe { cur.write(0) };
        cur = unsafe { cur.add(1) };
    }
    unsafe { *ctx = cur };
    start
}

extern "C" fn crt_strtok(s: *mut u8, delim: *const u8) -> *mut u8 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut ctx = NEXT.load(Ordering::Relaxed) as *mut u8;
    let tok = crt_strtok_s(s, delim, &mut ctx);
    NEXT.store(ctx as u64, Ordering::Relaxed);
    tok
}

extern "C" fn crt_isalnum(c: i32) -> i32 { i32::from((c as u8).is_ascii_alphanumeric() && (0..=127).contains(&c)) }
extern "C" fn crt_isalpha(c: i32) -> i32 { i32::from((c as u8).is_ascii_alphabetic() && (0..=127).contains(&c)) }
extern "C" fn crt_isdigit(c: i32) -> i32 { i32::from((c as u8).is_ascii_digit() && (0..=127).contains(&c)) }
extern "C" fn crt_islower(c: i32) -> i32 { i32::from((c as u8).is_ascii_lowercase() && (0..=127).contains(&c)) }
extern "C" fn crt_isspace(c: i32) -> i32 { i32::from(matches!(c, 0x09..=0x0d | 0x20)) }
extern "C" fn crt_isxdigit(c: i32) -> i32 { i32::from((c as u8).is_ascii_hexdigit() && (0..=127).contains(&c)) }
extern "C" fn crt_tolower(c: i32) -> i32 { if (b'A' as i32..=b'Z' as i32).contains(&c) { c + 32 } else { c } }
extern "C" fn crt_toupper(c: i32) -> i32 { if (b'a' as i32..=b'z' as i32).contains(&c) { c - 32 } else { c } }

// ============================================================================
// Convert (`api-ms-win-crt-convert-l1-1-0.dll`, 32-bit Windows `long`)
// ============================================================================

fn skip_ws(s: *const u8) -> *const u8 {
    let mut p = s;
    while crt_isspace(i32::from(unsafe { *p })) != 0 {
        p = unsafe { p.add(1) };
    }
    p
}

fn parse_u64(s: *const u8, endptr: *mut *const u8, base_in: i32, signed: bool) -> u64 {
    let mut p = skip_ws(s);
    let mut neg = false;
    match unsafe { *p } {
        b'-' => { neg = true; p = unsafe { p.add(1) }; }
        b'+' => { p = unsafe { p.add(1) }; }
        _ => {}
    }
    let mut base = base_in;
    if base == 0 {
        if unsafe { *p } == b'0' {
            let next = unsafe { *p.add(1) };
            if next == b'x' || next == b'X' {
                base = 16;
                p = unsafe { p.add(2) };
            } else {
                base = 8;
            }
        } else {
            base = 10;
        }
    } else if base == 16 && unsafe { *p } == b'0' {
        let next = unsafe { *p.add(1) };
        if next == b'x' || next == b'X' {
            p = unsafe { p.add(2) };
        }
    }
    let mut acc = 0u64;
    let mut any = false;
    let mut overflow = false;
    loop {
        let c = unsafe { *p };
        let d = match c {
            b'0'..=b'9' => (c - b'0') as u32,
            b'a'..=b'z' => (c - b'a' + 10) as u32,
            b'A'..=b'Z' => (c - b'A' + 10) as u32,
            _ => break,
        };
        if d >= base as u32 { break; }
        any = true;
        match acc.checked_mul(base as u64).and_then(|v| v.checked_add(u64::from(d))) {
            Some(v) => acc = v,
            None => overflow = true,
        }
        p = unsafe { p.add(1) };
    }
    if !endptr.is_null() {
        unsafe { endptr.write(if any { p } else { s }) };
    }
    if overflow {
        return if signed {
            if neg { i64::MIN as u64 } else { i64::MAX as u64 }
        } else {
            u64::MAX
        };
    }
    if neg { acc.wrapping_neg() } else { acc }
}

extern "C" fn crt_strtoi64(s: *const u8, end: *mut *const u8, base: i32) -> i64 {
    parse_u64(s, end, base, true) as i64
}
extern "C" fn crt_strtoui64(s: *const u8, end: *mut *const u8, base: i32) -> u64 {
    parse_u64(s, end, base, false)
}
extern "C" fn crt_strtoll(s: *const u8, end: *mut *const u8, base: i32) -> i64 { crt_strtoi64(s, end, base) }
extern "C" fn crt_strtoull(s: *const u8, end: *mut *const u8, base: i32) -> u64 { crt_strtoui64(s, end, base) }
extern "C" fn crt_strtol(s: *const u8, end: *mut *const u8, base: i32) -> i32 {
    crt_strtoi64(s, end, base).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}
extern "C" fn crt_strtoul(s: *const u8, end: *mut *const u8, base: i32) -> u32 {
    crt_strtoui64(s, end, base).min(u64::from(u32::MAX)) as u32
}
extern "C" fn crt_atoi(s: *const u8) -> i32 { crt_strtol(s, core::ptr::null_mut(), 10) }
extern "C" fn crt_atoll(s: *const u8) -> i64 { crt_strtoll(s, core::ptr::null_mut(), 10) }

unsafe extern "C" {
    fn strtod(nptr: *const c_char, endptr: *mut *mut c_char) -> f64;
    fn strtof(nptr: *const c_char, endptr: *mut *mut c_char) -> f32;
}
extern "C" fn crt_strtod(s: *const c_char, end: *mut *mut c_char) -> f64 { unsafe { strtod(s, end) } }
extern "C" fn crt_strtof(s: *const c_char, end: *mut *mut c_char) -> f32 { unsafe { strtof(s, end) } }
extern "C" fn crt_atof(s: *const c_char) -> f64 { unsafe { strtod(s, core::ptr::null_mut()) } }

extern "C" fn crt_itoa(val: i32, buf: *mut u8, radix: i32) -> *mut u8 {
    if !(2..=36).contains(&radix) || buf.is_null() {
        return buf;
    }
    let neg = radix == 10 && val < 0;
    let mut u = if neg { (val as i64).unsigned_abs() } else { (val as u32) as u64 };
    let mut tmp = [0u8; 40];
    let mut n = 0usize;
    if u == 0 {
        tmp[0] = b'0';
        n = 1;
    } else {
        while u > 0 {
            let d = (u % radix as u64) as u8;
            tmp[n] = if d < 10 { b'0' + d } else { b'a' + (d - 10) };
            u /= radix as u64;
            n += 1;
        }
    }
    let mut out = 0usize;
    if neg {
        unsafe { buf.add(out).write(b'-') };
        out += 1;
    }
    for i in (0..n).rev() {
        unsafe { buf.add(out).write(tmp[i]) };
        out += 1;
    }
    unsafe { buf.add(out).write(0) };
    buf
}

// ============================================================================
// Utility (`api-ms-win-crt-utility-l1-1-0.dll`) — MSVC LCG rand/srand
// ============================================================================

static RAND_SEED: AtomicU32 = AtomicU32::new(1);

extern "C" fn crt_srand(seed: u32) {
    RAND_SEED.store(seed, Ordering::Relaxed);
}

extern "C" fn crt_rand() -> i32 {
    let mut cur = RAND_SEED.load(Ordering::Relaxed);
    loop {
        let next = cur.wrapping_mul(214013).wrapping_add(2531011);
        match RAND_SEED.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return ((next >> 16) & 0x7fff) as i32,
            Err(v) => cur = v,
        }
    }
}

// ============================================================================
// Errno & tiny runtime helpers (`api-ms-win-crt-runtime-l1-1-0.dll`)
// ============================================================================

static ERRNO: AtomicI32 = AtomicI32::new(0);

extern "C" fn crt_errno() -> *mut i32 {
    // Process-wide errno cell for single-slot lookup; upgraded to TLS once threads land.
    ERRNO.as_ptr()
}
extern "C" fn crt_get_errno(out: *mut i32) -> i32 {
    if out.is_null() { return 22; }
    unsafe { out.write(ERRNO.load(Ordering::Relaxed)) };
    0
}
extern "C" fn crt_set_errno(val: i32) -> i32 {
    ERRNO.store(val, Ordering::Relaxed);
    0
}
extern "C" fn crt_abort() -> ! {
    eprintln!("hayt-native: GUEST crt_abort()");
    #[cfg(target_os = "macos")]
    unsafe {
        unsafe extern "C" {
            fn backtrace(array: *mut *mut c_void, size: i32) -> i32;
            fn backtrace_symbols_fd(array: *const *mut c_void, size: i32, fd: i32);
        }
        let mut frames = [core::ptr::null_mut::<c_void>(); 24];
        let n = backtrace(frames.as_mut_ptr(), frames.len() as i32);
        backtrace_symbols_fd(frames.as_ptr(), n, 2);
    }
    std::process::abort()
}

/// Returns all real CRT imports provided by `hayt-native`.
pub fn imports() -> Vec<Import> {
    vec![
        // Math (40)
        Import { name: "acos", binding: Binding::Typed(crt_acos as *const c_void, "d>d") },
        Import { name: "acosf", binding: Binding::Typed(crt_acosf as *const c_void, "f>f") },
        Import { name: "asin", binding: Binding::Typed(crt_asin as *const c_void, "d>d") },
        Import { name: "asinf", binding: Binding::Typed(crt_asinf as *const c_void, "f>f") },
        Import { name: "atan", binding: Binding::Typed(crt_atan as *const c_void, "d>d") },
        Import { name: "atan2", binding: Binding::Typed(crt_atan2 as *const c_void, "dd>d") },
        Import { name: "atan2f", binding: Binding::Typed(crt_atan2f as *const c_void, "ff>f") },
        Import { name: "atanf", binding: Binding::Typed(crt_atanf as *const c_void, "f>f") },
        Import { name: "cbrtf", binding: Binding::Typed(crt_cbrtf as *const c_void, "f>f") },
        Import { name: "ceilf", binding: Binding::Typed(crt_ceilf as *const c_void, "f>f") },
        Import { name: "cos", binding: Binding::Typed(crt_cos as *const c_void, "d>d") },
        Import { name: "cosf", binding: Binding::Typed(crt_cosf as *const c_void, "f>f") },
        Import { name: "erff", binding: Binding::Typed(crt_erff as *const c_void, "f>f") },
        Import { name: "exp", binding: Binding::Typed(crt_exp as *const c_void, "d>d") },
        Import { name: "exp2", binding: Binding::Typed(crt_exp2 as *const c_void, "d>d") },
        Import { name: "exp2f", binding: Binding::Typed(crt_exp2f as *const c_void, "f>f") },
        Import { name: "expf", binding: Binding::Typed(crt_expf as *const c_void, "f>f") },
        Import { name: "fmod", binding: Binding::Typed(crt_fmod as *const c_void, "dd>d") },
        Import { name: "fmodf", binding: Binding::Typed(crt_fmodf as *const c_void, "ff>f") },
        Import { name: "log", binding: Binding::Typed(crt_log as *const c_void, "d>d") },
        Import { name: "log10f", binding: Binding::Typed(crt_log10f as *const c_void, "f>f") },
        Import { name: "log2", binding: Binding::Typed(crt_log2 as *const c_void, "d>d") },
        Import { name: "log2f", binding: Binding::Typed(crt_log2f as *const c_void, "f>f") },
        Import { name: "logf", binding: Binding::Typed(crt_logf as *const c_void, "f>f") },
        Import { name: "lroundf", binding: Binding::Typed(crt_lroundf as *const c_void, "f>w") },
        Import { name: "modf", binding: Binding::Typed(crt_modf as *const c_void, "di>d") },
        Import { name: "modff", binding: Binding::Typed(crt_modff as *const c_void, "fi>f") },
        Import { name: "nextafterf", binding: Binding::Typed(crt_nextafterf as *const c_void, "ff>f") },
        Import { name: "nexttowardf", binding: Binding::Typed(crt_nexttowardf as *const c_void, "fd>f") },
        Import { name: "pow", binding: Binding::Typed(crt_pow as *const c_void, "dd>d") },
        Import { name: "powf", binding: Binding::Typed(crt_powf as *const c_void, "ff>f") },
        Import { name: "remainderf", binding: Binding::Typed(crt_remainderf as *const c_void, "ff>f") },
        Import { name: "sin", binding: Binding::Typed(crt_sin as *const c_void, "d>d") },
        Import { name: "sinf", binding: Binding::Typed(crt_sinf as *const c_void, "f>f") },
        Import { name: "sinhf", binding: Binding::Typed(crt_sinhf as *const c_void, "f>f") },
        Import { name: "tan", binding: Binding::Typed(crt_tan as *const c_void, "d>d") },
        Import { name: "tanf", binding: Binding::Typed(crt_tanf as *const c_void, "f>f") },
        Import { name: "_dtest", binding: Binding::Typed(crt_dtest as *const c_void, "i>w") },
        Import { name: "_fdtest", binding: Binding::Typed(crt_fdtest as *const c_void, "i>w") },
        Import { name: "_fdsign", binding: Binding::Typed(crt_fdsign as *const c_void, "f>w") },
        // Heap (4)
        Import { name: "malloc", binding: Binding::Typed(crt_malloc as *const c_void, "i>i") },
        Import { name: "calloc", binding: Binding::Typed(crt_calloc as *const c_void, "ii>i") },
        Import { name: "realloc", binding: Binding::Typed(crt_realloc as *const c_void, "ii>i") },
        Import { name: "free", binding: Binding::Typed(crt_free as *const c_void, "i>v") },
        // String & ctype (31)
        Import { name: "_stricmp", binding: Binding::Typed(crt_stricmp as *const c_void, "ii>w") },
        Import { name: "_strnicmp", binding: Binding::Typed(crt_strnicmp as *const c_void, "iii>w") },
        Import { name: "_wcsicoll", binding: Binding::Typed(crt_wcsicoll as *const c_void, "ii>w") },
        Import { name: "_wcsnicmp", binding: Binding::Typed(crt_wcsnicmp as *const c_void, "iii>w") },
        Import { name: "isalnum", binding: Binding::Typed(crt_isalnum as *const c_void, "i>w") },
        Import { name: "isalpha", binding: Binding::Typed(crt_isalpha as *const c_void, "i>w") },
        Import { name: "isdigit", binding: Binding::Typed(crt_isdigit as *const c_void, "i>w") },
        Import { name: "islower", binding: Binding::Typed(crt_islower as *const c_void, "i>w") },
        Import { name: "isspace", binding: Binding::Typed(crt_isspace as *const c_void, "i>w") },
        Import { name: "isxdigit", binding: Binding::Typed(crt_isxdigit as *const c_void, "i>w") },
        Import { name: "strcat", binding: Binding::Typed(crt_strcat as *const c_void, "ii>i") },
        Import { name: "strcat_s", binding: Binding::Typed(crt_strcat_s as *const c_void, "iii>w") },
        Import { name: "strcmp", binding: Binding::Typed(crt_strcmp as *const c_void, "ii>w") },
        Import { name: "strcpy", binding: Binding::Typed(crt_strcpy as *const c_void, "ii>i") },
        Import { name: "strcpy_s", binding: Binding::Typed(crt_strcpy_s as *const c_void, "iii>w") },
        Import { name: "strcspn", binding: Binding::Typed(crt_strcspn as *const c_void, "ii>i") },
        Import { name: "strlen", binding: Binding::Typed(crt_strlen as *const c_void, "i>i") },
        Import { name: "strncat", binding: Binding::Typed(crt_strncat as *const c_void, "iii>i") },
        Import { name: "strncmp", binding: Binding::Typed(crt_strncmp as *const c_void, "iii>w") },
        Import { name: "strncpy", binding: Binding::Typed(crt_strncpy as *const c_void, "iii>i") },
        Import { name: "strncpy_s", binding: Binding::Typed(crt_strncpy_s as *const c_void, "iiii>w") },
        Import { name: "strpbrk", binding: Binding::Typed(crt_strpbrk as *const c_void, "ii>i") },
        Import { name: "strtok", binding: Binding::Typed(crt_strtok as *const c_void, "ii>i") },
        Import { name: "strtok_s", binding: Binding::Typed(crt_strtok_s as *const c_void, "iii>i") },
        Import { name: "tolower", binding: Binding::Typed(crt_tolower as *const c_void, "i>w") },
        Import { name: "toupper", binding: Binding::Typed(crt_toupper as *const c_void, "i>w") },
        Import { name: "wcscat_s", binding: Binding::Typed(crt_wcscat_s as *const c_void, "iii>w") },
        Import { name: "wcscmp", binding: Binding::Typed(crt_wcscmp as *const c_void, "ii>w") },
        Import { name: "wcscoll", binding: Binding::Typed(crt_wcscoll as *const c_void, "ii>w") },
        Import { name: "wcslen", binding: Binding::Typed(crt_wcslen as *const c_void, "i>i") },
        Import { name: "wcsncpy", binding: Binding::Typed(crt_wcsncpy as *const c_void, "iii>i") },
        // Convert (12)
        Import { name: "_itoa", binding: Binding::Typed(crt_itoa as *const c_void, "iii>i") },
        Import { name: "_strtoi64", binding: Binding::Typed(crt_strtoi64 as *const c_void, "iii>i") },
        Import { name: "_strtoui64", binding: Binding::Typed(crt_strtoui64 as *const c_void, "iii>i") },
        Import { name: "atof", binding: Binding::Typed(crt_atof as *const c_void, "i>d") },
        Import { name: "atoi", binding: Binding::Typed(crt_atoi as *const c_void, "i>w") },
        Import { name: "atoll", binding: Binding::Typed(crt_atoll as *const c_void, "i>i") },
        Import { name: "strtod", binding: Binding::Typed(crt_strtod as *const c_void, "ii>d") },
        Import { name: "strtof", binding: Binding::Typed(crt_strtof as *const c_void, "ii>f") },
        Import { name: "strtol", binding: Binding::Typed(crt_strtol as *const c_void, "iii>w") },
        Import { name: "strtoll", binding: Binding::Typed(crt_strtoll as *const c_void, "iii>i") },
        Import { name: "strtoul", binding: Binding::Typed(crt_strtoul as *const c_void, "iii>w") },
        Import { name: "strtoull", binding: Binding::Typed(crt_strtoull as *const c_void, "iii>i") },
        // Utility (2)
        Import { name: "rand", binding: Binding::Typed(crt_rand as *const c_void, ">w") },
        Import { name: "srand", binding: Binding::Typed(crt_srand as *const c_void, "i>v") },
        // Errno & abort (4)
        Import { name: "_errno", binding: Binding::Typed(crt_errno as *const c_void, ">i") },
        Import { name: "_get_errno", binding: Binding::Typed(crt_get_errno as *const c_void, "i>w") },
        Import { name: "_set_errno", binding: Binding::Typed(crt_set_errno as *const c_void, "i>w") },
        Import { name: "abort", binding: Binding::Typed(crt_abort as *const c_void, ">v") },
    ]
}
