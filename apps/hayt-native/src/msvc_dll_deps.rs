//! Real macOS ARM64 host dependencies required to load and execute the real
//! `vcruntime140.dll`, `vcruntime140_1.dll`, and `msvcp140.dll` in-process
//! via `hayt_rt::Host::load_multi`.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::{c_char, c_void};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use hayt_rt::{Binding, Import};

unsafe extern "C" {
    fn frexp(x: f64, exp: *mut i32) -> f64;
    fn ldexp(x: f64, exp: i32) -> f64;
    fn arc4random_buf(buf: *mut c_void, nbytes: usize);
    fn malloc(sz: usize) -> *mut c_void;
    fn fputs(s: *const c_char, stream: *mut c_void) -> i32;
    fn fopen(path: *const c_char, mode: *const c_char) -> *mut c_void;
    fn fgetc(stream: *mut c_void) -> i32;
    fn fputc(c: i32, stream: *mut c_void) -> i32;
    fn ungetc(c: i32, stream: *mut c_void) -> i32;
    fn sched_yield() -> i32;
}

unsafe fn read_cstr(p: *const u8) -> String {
    if p.is_null() { return String::new(); }
    let mut b = Vec::new();
    let mut i = 0usize;
    loop {
        let c = unsafe { *p.add(i) };
        if c == 0 { break; }
        b.push(c);
        i += 1;
    }
    String::from_utf8_lossy(&b).into_owned()
}

unsafe fn read_wcstr(p: *const u16) -> String {
    if p.is_null() { return String::new(); }
    let mut u = Vec::new();
    let mut i = 0usize;
    loop {
        let c = unsafe { *p.add(i) };
        if c == 0 { break; }
        u.push(c);
        i += 1;
    }
    String::from_utf16_lossy(&u)
}

unsafe fn write_wcstr(dst: *mut u16, cap: usize, s: &str) -> i32 {
    if dst.is_null() || cap == 0 { return 0; }
    let u: Vec<u16> = s.encode_utf16().collect();
    let n = u.len().min(cap - 1);
    unsafe {
        core::ptr::copy_nonoverlapping(u.as_ptr(), dst, n);
        dst.add(n).write(0);
    }
    (n + 1) as i32
}

fn norm_path(raw: &str) -> PathBuf {
    PathBuf::from(raw.replace('\\', "/"))
}

// ============================================================================
// Math / convert / utility / heap / runtime
// ============================================================================

extern "C" fn dep_atol(s: *const u8) -> i32 {
    if s.is_null() { return 0; }
    unsafe { read_cstr(s) }.trim_start().parse::<i32>().unwrap_or(0)
}
extern "C" fn dep_frexp(x: f64, exp: *mut i32) -> f64 { unsafe { frexp(x, exp) } }
extern "C" fn dep_ldexp(x: f64, exp: i32) -> f64 { unsafe { ldexp(x, exp) } }
extern "C" fn dep_btowc(c: i32) -> u16 { if (0..=127).contains(&c) { c as u16 } else { 0xFFFF } }
extern "C" fn dep_rand_s(out: *mut u32) -> i32 {
    if out.is_null() { return 22; }
    unsafe { arc4random_buf(out.cast(), 4) };
    0
}

static NEW_HANDLER: AtomicU64 = AtomicU64::new(0);
extern "C" fn dep_set_new_handler(h: u64) -> u64 { NEW_HANDLER.swap(h, Ordering::Relaxed) }
extern "C" fn dep_callnewh(sz: usize) -> i32 {
    let h = NEW_HANDLER.load(Ordering::Relaxed);
    if h == 0 { return 0; }
    let (r, _) = hayt_rt::call_guest(h, &[sz as u64], 0);
    r as i32
}
extern "C" fn dep_seh_filter_dll(_code: u32, _ep: *const c_void) -> i32 { 0 }
extern "C" fn dep_execute_onexit_table(_table: *mut c_void) -> i32 { 0 }

extern "C" fn dep_beginthreadex(
    _sa: *const c_void,
    _stack: u32,
    start: u64,
    arg: u64,
    _flags: u32,
    out_tid: *mut u32,
) -> *mut c_void {
    if start == 0 { return core::ptr::null_mut(); }
    let jh = std::thread::spawn(move || {
        let _ = hayt_rt::call_guest(start, &[arg], 0);
    });
    if !out_tid.is_null() { unsafe { out_tid.write(1) }; }
    Box::into_raw(Box::new(jh)).cast()
}
extern "C" fn dep_endthreadex(_code: u32) {}

// ============================================================================
// Wide string & ctype (16-bit wchar_t)
// ============================================================================

extern "C" fn dep_isupper(c: i32) -> i32 { i32::from((b'A' as i32..=b'Z' as i32).contains(&c)) }
extern "C" fn dep_iswdigit(c: u16) -> i32 { i32::from((b'0' as u16..=b'9' as u16).contains(&c)) }
extern "C" fn dep_iswalnum(c: u16) -> i32 { i32::from(c < 128 && (c as u8).is_ascii_alphanumeric()) }
extern "C" fn dep_iswspace(c: u16) -> i32 { i32::from(matches!(c, 0x09..=0x0d | 0x20)) }
extern "C" fn dep_iswxdigit(c: u16) -> i32 { i32::from(c < 128 && (c as u8).is_ascii_hexdigit()) }

extern "C" fn dep_wcsnlen(s: *const u16, max: usize) -> usize {
    if s.is_null() { return 0; }
    let mut n = 0usize;
    while n < max && unsafe { *s.add(n) } != 0 { n += 1; }
    n
}
extern "C" fn dep_strncnt(s: *const u8, max: usize) -> usize {
    if s.is_null() { return 0; }
    let mut n = 0usize;
    while n < max && unsafe { *s.add(n) } != 0 { n += 1; }
    n
}
extern "C" fn dep_wcscpy_s(dst: *mut u16, cap: usize, src: *const u16) -> i32 {
    if dst.is_null() || cap == 0 { return 22; }
    if src.is_null() { unsafe { *dst = 0 }; return 22; }
    let len = dep_wcsnlen(src, cap);
    if len >= cap { unsafe { *dst = 0 }; return 34; }
    unsafe { core::ptr::copy_nonoverlapping(src, dst, len + 1) };
    0
}
extern "C" fn dep_wcsdup(src: *const u16) -> *mut u16 {
    if src.is_null() { return core::ptr::null_mut(); }
    let mut n = 0usize;
    while unsafe { *src.add(n) } != 0 { n += 1; }
    let p = unsafe { malloc((n + 1) * 2) }.cast::<u16>();
    if !p.is_null() {
        unsafe { core::ptr::copy_nonoverlapping(src, p, n + 1) };
    }
    p
}

// ============================================================================
// Locale ("C" locale, real MSVC ctype table)
// ============================================================================

static PCTYPE_TABLE: [u16; 257] = {
    let mut t = [0u16; 257];
    let mut i = 0usize;
    while i < 128 {
        let mut f = 0u16;
        if i < 32 || i == 127 { f |= 0x20; } // _CONTROL
        if i == 0x20 { f |= 0x40; } // _BLANK
        if (i >= 0x09 && i <= 0x0d) || i == 0x20 { f |= 0x08; } // _SPACE
        if i >= b'0' as usize && i <= b'9' as usize { f |= 0x04 | 0x80; } // _DIGIT | _HEX
        if i >= b'A' as usize && i <= b'Z' as usize { f |= 0x01; } // _UPPER
        if i >= b'a' as usize && i <= b'z' as usize { f |= 0x02; } // _LOWER
        if (i >= b'A' as usize && i <= b'F' as usize) || (i >= b'a' as usize && i <= b'f' as usize) { f |= 0x80; }
        if i >= 0x21 && i <= 0x7e && (f & (0x01 | 0x02 | 0x04)) == 0 { f |= 0x10; } // _PUNCT
        t[i + 1] = f;
        i += 1;
    }
    t
};

static C_NAME: &[u8] = b"C\0";
static C_NAME_W: &[u16] = &[b'C' as u16, 0];
static mut LC_LOCALE_NAMES: [*const u16; 6] = [
    C_NAME_W.as_ptr(), C_NAME_W.as_ptr(), C_NAME_W.as_ptr(),
    C_NAME_W.as_ptr(), C_NAME_W.as_ptr(), C_NAME_W.as_ptr(),
];
static LOCALE_LOCK: std::sync::Mutex<(u64, u32)> = std::sync::Mutex::new((0, 0));
static LOCALE_CV: std::sync::Condvar = std::sync::Condvar::new();

fn cur_tid() -> u64 {
    unsafe extern "C" { fn pthread_self() -> *mut c_void; }
    unsafe { pthread_self() as u64 }
}

extern "C" fn dep_setlocale(_cat: i32, _locale: *const c_char) -> *const c_char { C_NAME.as_ptr().cast() }
extern "C" fn dep_pctype_func() -> *const u16 { unsafe { PCTYPE_TABLE.as_ptr().add(1) } }
extern "C" fn dep_mb_cur_max_func() -> i32 { 1 }
extern "C" fn dep_lc_codepage_func() -> u32 { 65001 }
extern "C" fn dep_lc_collate_cp_func() -> i32 { 0 }
extern "C" fn dep_lc_locale_name_func() -> *const *const u16 { (&raw const LC_LOCALE_NAMES).cast() }
extern "C" fn dep_lock_locales() {
    let tid = cur_tid();
    let mut g = LOCALE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    while g.1 > 0 && g.0 != tid {
        g = LOCALE_CV.wait(g).unwrap_or_else(|e| e.into_inner());
    }
    g.0 = tid;
    g.1 += 1;
}
extern "C" fn dep_unlock_locales() {
    let tid = cur_tid();
    let mut g = LOCALE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if g.0 == tid && g.1 > 0 {
        g.1 -= 1;
        if g.1 == 0 {
            g.0 = 0;
            LOCALE_CV.notify_one();
        }
    }
}

// ============================================================================
// Stdio & filesystem extras
// ============================================================================

extern "C" fn dep_fsopen(path: *const u8, mode: *const u8, _sh: i32) -> *mut c_void {
    let p = norm_path(&unsafe { read_cstr(path) }).to_string_lossy().into_owned();
    let m = unsafe { read_cstr(mode) }.replace('b', "");
    let Ok(cp) = std::ffi::CString::new(p) else { return core::ptr::null_mut() };
    let Ok(cm) = std::ffi::CString::new(m) else { return core::ptr::null_mut() };
    unsafe { fopen(cp.as_ptr(), cm.as_ptr()) }
}
extern "C" fn dep_wfsopen(path: *const u16, mode: *const u16, _sh: i32) -> *mut c_void {
    let p = norm_path(&unsafe { read_wcstr(path) }).to_string_lossy().into_owned();
    let m = unsafe { read_wcstr(mode) }.replace('b', "");
    let Ok(cp) = std::ffi::CString::new(p) else { return core::ptr::null_mut() };
    let Ok(cm) = std::ffi::CString::new(m) else { return core::ptr::null_mut() };
    unsafe { fopen(cp.as_ptr(), cm.as_ptr()) }
}
extern "C" fn dep_fputs(s: *const c_char, f: *mut c_void) -> i32 { unsafe { fputs(s, f) } }
extern "C" fn dep_fgetwc(f: *mut c_void) -> u16 {
    let c = unsafe { fgetc(f) };
    if c < 0 { 0xFFFF } else { c as u16 }
}
extern "C" fn dep_fputwc(c: u16, f: *mut c_void) -> u16 {
    let r = unsafe { fputc(i32::from(c), f) };
    if r < 0 { 0xFFFF } else { r as u16 }
}
extern "C" fn dep_ungetwc(c: u16, f: *mut c_void) -> u16 {
    let r = unsafe { ungetc(i32::from(c), f) };
    if r < 0 { 0xFFFF } else { r as u16 }
}
extern "C" fn dep_wrename(a: *const u16, b: *const u16) -> i32 {
    if std::fs::rename(norm_path(&unsafe { read_wcstr(a) }), norm_path(&unsafe { read_wcstr(b) })).is_ok() { 0 } else { -1 }
}
extern "C" fn dep_wchdir(p: *const u16) -> i32 {
    if std::env::set_current_dir(norm_path(&unsafe { read_wcstr(p) })).is_ok() { 0 } else { -1 }
}
extern "C" fn dep_wrmdir(p: *const u16) -> i32 {
    if std::fs::remove_dir(norm_path(&unsafe { read_wcstr(p) })).is_ok() { 0 } else { -1 }
}
extern "C" fn dep_wremove(p: *const u16) -> i32 {
    if std::fs::remove_file(norm_path(&unsafe { read_wcstr(p) })).is_ok() { 0 } else { -1 }
}
extern "C" fn dep_wgetcwd(buf: *mut u16, cap: i32) -> *mut u16 {
    let Ok(cwd) = std::env::current_dir() else { return core::ptr::null_mut() };
    let s = cwd.to_string_lossy();
    let units: Vec<u16> = s.encode_utf16().collect();
    if buf.is_null() {
        let p = unsafe { malloc((units.len() + 1) * 2) }.cast::<u16>();
        if p.is_null() { return core::ptr::null_mut(); }
        unsafe {
            core::ptr::copy_nonoverlapping(units.as_ptr(), p, units.len());
            p.add(units.len()).write(0);
        }
        return p;
    }
    if cap <= 0 || units.len() + 1 > cap as usize { return core::ptr::null_mut(); }
    unsafe {
        core::ptr::copy_nonoverlapping(units.as_ptr(), buf, units.len());
        buf.add(units.len()).write(0);
    }
    buf
}

// ============================================================================
// Time locale helpers for MSVCP140
// ============================================================================

static DAYS_A: &[u8] = b":Sun:Sunday:Mon:Monday:Tue:Tuesday:Wed:Wednesday:Thu:Thursday:Fri:Friday:Sat:Saturday\0";
static MONTHS_A: &[u8] = b":Jan:January:Feb:February:Mar:March:Apr:April:May:May:Jun:June:Jul:July:Aug:August:Sep:September:Oct:October:Nov:November:Dec:December\0";
static DAYS_W: &[u16] = &[];
static MONTHS_W: &[u16] = &[];

fn make_c_str_dup(bytes: &[u8]) -> *mut c_char {
    let p = unsafe { malloc(bytes.len()) }.cast::<u8>();
    if !p.is_null() { unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len()) }; }
    p.cast()
}
fn make_w_str_dup(s: &str) -> *mut u16 {
    let u: Vec<u16> = s.encode_utf16().chain(core::iter::once(0)).collect();
    let p = unsafe { malloc(u.len() * 2) }.cast::<u16>();
    if !p.is_null() { unsafe { core::ptr::copy_nonoverlapping(u.as_ptr(), p, u.len()) }; }
    p
}
extern "C" fn dep_getdays() -> *mut c_char { make_c_str_dup(DAYS_A) }
extern "C" fn dep_getmonths() -> *mut c_char { make_c_str_dup(MONTHS_A) }
extern "C" fn dep_w_getdays() -> *mut u16 {
    let _ = DAYS_W;
    make_w_str_dup(":Sun:Sunday:Mon:Monday:Tue:Tuesday:Wed:Wednesday:Thu:Thursday:Fri:Friday:Sat:Saturday")
}
extern "C" fn dep_w_getmonths() -> *mut u16 {
    let _ = MONTHS_W;
    make_w_str_dup(":Jan:January:Feb:February:Mar:March:Apr:April:May:May:Jun:June:Jul:July:Aug:August:Sep:September:Oct:October:Nov:November:Dec:December")
}
extern "C" fn dep_gettnames() -> *mut c_void { unsafe { malloc(64) } }
extern "C" fn dep_strftime_loc(
    buf: *mut c_char, max: usize, fmt: *const c_char, tm: *const c_void, _lc: *const c_void,
) -> usize {
    #[repr(C)]
    struct PosixTm {
        tm_sec: i32, tm_min: i32, tm_hour: i32, tm_mday: i32,
        tm_mon: i32, tm_year: i32, tm_wday: i32, tm_yday: i32,
        tm_isdst: i32, tm_gmtoff: i64, tm_zone: *const c_char,
    }
    unsafe extern "C" { fn strftime(s: *mut c_char, max: usize, format: *const c_char, tm: *const PosixTm) -> usize; }
    if buf.is_null() || fmt.is_null() || tm.is_null() || max == 0 { return 0; }
    let w = unsafe { core::slice::from_raw_parts(tm.cast::<i32>(), 9) };
    let p = PosixTm {
        tm_sec: w[0], tm_min: w[1], tm_hour: w[2], tm_mday: w[3], tm_mon: w[4],
        tm_year: w[5], tm_wday: w[6], tm_yday: w[7], tm_isdst: w[8],
        tm_gmtoff: 0, tm_zone: core::ptr::null(),
    };
    unsafe { strftime(buf, max, fmt, &p) }
}
extern "C" fn dep_wcsftime_loc(
    buf: *mut u16, max: usize, fmt: *const u16, tm: *const c_void, _lc: *const c_void,
) -> usize {
    if buf.is_null() || fmt.is_null() || tm.is_null() || max == 0 { return 0; }
    let f = unsafe { read_wcstr(fmt) };
    let Ok(cf) = std::ffi::CString::new(f) else { return 0 };
    let mut tmp = vec![0u8; max.min(512)];
    let n = dep_strftime_loc(tmp.as_mut_ptr().cast(), tmp.len(), cf.as_ptr(), tm, core::ptr::null());
    let s = String::from_utf8_lossy(&tmp[..n]);
    let w = unsafe { write_wcstr(buf, max, &s) };
    if w > 0 { (w - 1) as usize } else { 0 }
}

// ============================================================================
// FLS (Fiber Local Storage) & Pointer Encoding & Interlocked SList
// ============================================================================

static NEXT_FLS: AtomicU32 = AtomicU32::new(1);
static FLS_CALLBACKS: OnceLock<Mutex<HashMap<u32, u64>>> = OnceLock::new();
thread_local! {
    static FLS_SLOTS: std::cell::RefCell<HashMap<u32, u64>> = std::cell::RefCell::new(HashMap::new());
}
extern "C" fn dep_fls_alloc(cb: u64) -> u32 {
    let idx = NEXT_FLS.fetch_add(1, Ordering::Relaxed);
    FLS_CALLBACKS.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap_or_else(|e| e.into_inner()).insert(idx, cb);
    idx
}
extern "C" fn dep_fls_get(idx: u32) -> u64 {
    FLS_SLOTS.with(|m| m.borrow().get(&idx).copied().unwrap_or(0))
}
extern "C" fn dep_fls_set(idx: u32, val: u64) -> i32 {
    FLS_SLOTS.with(|m| m.borrow_mut().insert(idx, val));
    1
}
extern "C" fn dep_fls_free(idx: u32) -> i32 {
    FLS_SLOTS.with(|m| m.borrow_mut().remove(&idx));
    if let Some(m) = FLS_CALLBACKS.get() {
        m.lock().unwrap_or_else(|e| e.into_inner()).remove(&idx);
    }
    1
}

static PTR_COOKIE: OnceLock<u64> = OnceLock::new();
fn ptr_cookie() -> u64 {
    *PTR_COOKIE.get_or_init(|| {
        let mut v = 0u64;
        unsafe { arc4random_buf((&raw mut v).cast(), 8) };
        v | 1
    })
}
extern "C" fn dep_encode_pointer(p: u64) -> u64 { p ^ ptr_cookie() }
extern "C" fn dep_decode_pointer(p: u64) -> u64 { p ^ ptr_cookie() }

static SLIST_LOCK: Mutex<()> = Mutex::new(());
extern "C" fn dep_slist_push(head: *mut u64, entry: *mut u64) -> *mut u64 {
    let _g = SLIST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev = unsafe { *head };
    unsafe {
        entry.write(prev);
        head.write(entry as u64);
    }
    prev as *mut u64
}
extern "C" fn dep_slist_flush(head: *mut u64) -> *mut u64 {
    let _g = SLIST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev = unsafe { *head };
    unsafe { head.write(0) };
    prev as *mut u64
}

// ============================================================================
// Sync primitives (CS Ex, TryEnter, SRW, CondVar, InitOnce)
// ============================================================================

fn cv_table() -> &'static Mutex<HashMap<usize, Arc<(Mutex<u64>, Condvar)>>> {
    static T: OnceLock<Mutex<HashMap<usize, Arc<(Mutex<u64>, Condvar)>>>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(HashMap::new()))
}
fn get_cv(addr: usize) -> Arc<(Mutex<u64>, Condvar)> {
    cv_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(addr)
        .or_insert_with(|| Arc::new((Mutex::new(0), Condvar::new())))
        .clone()
}

extern "C" fn dep_init_cs_ex(cs: *mut c_void, _spin: u32, _flags: u32) -> i32 {
    if cs.is_null() { return 0; }
    unsafe { core::ptr::write_bytes(cs, 0, 40) };
    1
}
extern "C" fn dep_try_enter_cs(cs: *mut c_void) -> i32 { i32::from(!cs.is_null()) }
extern "C" fn dep_init_srw(srw: *mut u64) { if !srw.is_null() { unsafe { srw.write(0) }; } }
extern "C" fn dep_try_acq_srw_excl(srw: *mut AtomicU64) -> u8 {
    if srw.is_null() { return 0; }
    u8::from(unsafe { &*srw }.compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed).is_ok())
}
extern "C" fn dep_init_cv(cv: *mut u64) {
    if !cv.is_null() { let _ = get_cv(cv as usize); unsafe { cv.write(0) }; }
}
extern "C" fn dep_wake_cv(cv: *mut u64) {
    if cv.is_null() { return; }
    let arc = get_cv(cv as usize);
    let mut g = arc.0.lock().unwrap_or_else(|e| e.into_inner());
    *g = g.wrapping_add(1);
    arc.1.notify_one();
}
extern "C" fn dep_wake_all_cv(cv: *mut u64) {
    if cv.is_null() { return; }
    let arc = get_cv(cv as usize);
    let mut g = arc.0.lock().unwrap_or_else(|e| e.into_inner());
    *g = g.wrapping_add(1);
    arc.1.notify_all();
}
extern "C" fn dep_sleep_cv_cs(cv: *mut u64, _cs: *mut c_void, ms: u32) -> i32 {
    if cv.is_null() { return 0; }
    let arc = get_cv(cv as usize);
    let g = arc.0.lock().unwrap_or_else(|e| e.into_inner());
    let seen = *g;
    if ms == u32::MAX {
        let mut cur = g;
        while *cur == seen { cur = arc.1.wait(cur).unwrap_or_else(|e| e.into_inner()); }
        1
    } else {
        let dl = Instant::now() + Duration::from_millis(u64::from(ms));
        let mut cur = g;
        while *cur == seen {
            let rem = dl.saturating_duration_since(Instant::now());
            if rem.is_zero() { return 0; }
            cur = arc.1.wait_timeout(cur, rem).unwrap_or_else(|e| e.into_inner()).0;
        }
        1
    }
}
extern "C" fn dep_sleep_cv_srw(cv: *mut u64, _srw: *mut c_void, ms: u32, _flags: u32) -> i32 {
    dep_sleep_cv_cs(cv, core::ptr::null_mut(), ms)
}

static INIT_ONCE_LOCK: Mutex<()> = Mutex::new(());
extern "C" fn dep_init_once_execute_once(once: *mut AtomicBool, init_fn: u64, param: u64, ctx: *mut u64) -> i32 {
    if once.is_null() { return 0; }
    let _g = INIT_ONCE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if unsafe { &*once }.load(Ordering::Acquire) { return 1; }
    if init_fn != 0 {
        let (ok, _) = hayt_rt::call_guest(init_fn, &[once as u64, param, ctx as u64], 0);
        if ok as i32 == 0 { return 0; }
    }
    unsafe { &*once }.store(true, Ordering::Release);
    1
}

// ============================================================================
// Core misc (SetLastError, SwitchToThread, GetNativeSystemInfo, etc.)
// ============================================================================

static LAST_ERR_MIRROR: AtomicU32 = AtomicU32::new(0);
extern "C" fn dep_set_last_error(e: u32) { LAST_ERR_MIRROR.store(e, Ordering::Relaxed); }
extern "C" fn dep_switch_to_thread() -> i32 { i32::from(unsafe { sched_yield() } == 0) }
extern "C" fn dep_get_exit_code_thread(_h: *mut c_void, out: *mut u32) -> i32 {
    if !out.is_null() { unsafe { out.write(0) }; }
    1
}
extern "C" fn dep_get_native_sysinfo(info: *mut c_void) {
    unsafe { hayt_platform::win32::GetSystemInfo(info.cast()) };
}
extern "C" fn dep_get_module_handle_ex_w(flags: u32, name: *const u16, out: *mut *mut c_void) -> i32 {
    unsafe { hayt_platform::win32::GetModuleHandleExW(flags, name, out) }
}
extern "C" fn dep_rtl_pc_to_file_header(pc: u64, base_out: *mut u64) -> u64 {
    let ret = hayt_rt::image_containing(pc).unwrap_or(0) as u64;
    if !base_out.is_null() { unsafe { base_out.write(ret) }; }
    ret
}
extern "C" fn dep_rtl_capture_stack_backtrace(skip: u32, capture: u32, out: *mut *mut c_void, hash: *mut u32) -> u16 {
    unsafe { hayt_platform::win32::RtlCaptureStackBackTrace(skip, capture, out, hash) }
}

// Localization / string type helpers
extern "C" fn dep_compare_string_ex(
    _loc: *const u16, _flags: u32, a: *const u16, al: i32, b: *const u16, bl: i32,
    _ver: *const c_void, _res: *const c_void, _lp: isize,
) -> i32 {
    let sa = if al < 0 { unsafe { read_wcstr(a) } } else { String::from_utf16_lossy(unsafe { core::slice::from_raw_parts(a, al as usize) }) };
    let sb = if bl < 0 { unsafe { read_wcstr(b) } } else { String::from_utf16_lossy(unsafe { core::slice::from_raw_parts(b, bl as usize) }) };
    match sa.cmp(&sb) {
        core::cmp::Ordering::Less => 1,
        core::cmp::Ordering::Equal => 2,
        core::cmp::Ordering::Greater => 3,
    }
}
extern "C" fn dep_get_string_type_w(_ty: u32, src: *const u16, count: i32, out: *mut u16) -> i32 {
    if src.is_null() || out.is_null() { return 0; }
    let n = if count < 0 { dep_wcsnlen(src, 4096) } else { count as usize };
    for i in 0..n {
        let ch = unsafe { *src.add(i) };
        let f = if ch < 128 { PCTYPE_TABLE[ch as usize + 1] } else { 0 };
        unsafe { out.add(i).write(f) };
    }
    1
}
extern "C" fn dep_get_cp_info(_cp: u32, info: *mut u8) -> i32 {
    if info.is_null() { return 0; }
    unsafe { core::ptr::write_bytes(info, 0, 20); (info as *mut u32).write(1); }
    1
}
extern "C" fn dep_lc_map_string_ex(
    _loc: *const u16, _flags: u32, src: *const u16, slen: i32, dst: *mut u16, dlen: i32,
    _ver: *const c_void, _res: *const c_void, _sort: isize,
) -> i32 {
    if src.is_null() { return 0; }
    let s = if slen < 0 { unsafe { read_wcstr(src) } } else { String::from_utf16_lossy(unsafe { core::slice::from_raw_parts(src, slen as usize) }) };
    let u: Vec<u16> = s.encode_utf16().collect();
    if dst.is_null() || dlen == 0 { return u.len() as i32; }
    let n = u.len().min(dlen as usize);
    unsafe { core::ptr::copy_nonoverlapping(u.as_ptr(), dst, n) };
    n as i32
}
extern "C" fn dep_get_locale_info_ex(_loc: *const u16, _lctype: u32, dst: *mut u16, cap: i32) -> i32 {
    unsafe { write_wcstr(dst, cap.max(0) as usize, "C") }
}

// File extras
extern "C" fn dep_get_temp_path_w(len: u32, buf: *mut u16) -> u32 {
    let w = unsafe { write_wcstr(buf, len as usize, "/tmp/") };
    if w > 0 { (w - 1) as u32 } else { 0 }
}
extern "C" fn dep_create_hard_link_w(new_f: *const u16, existing: *const u16, _sa: *const c_void) -> i32 {
    i32::from(std::fs::hard_link(norm_path(&unsafe { read_wcstr(existing) }), norm_path(&unsafe { read_wcstr(new_f) })).is_ok())
}
extern "C" fn dep_create_symlink_w(link: *const u16, target: *const u16, _flags: u32) -> i32 {
    i32::from(std::os::unix::fs::symlink(norm_path(&unsafe { read_wcstr(target) }), norm_path(&unsafe { read_wcstr(link) })).is_ok())
}
extern "C" fn dep_copy_file2(from: *const u16, to: *const u16, _params: *const c_void) -> i32 {
    if std::fs::copy(norm_path(&unsafe { read_wcstr(from) }), norm_path(&unsafe { read_wcstr(to) })).is_ok() { 0 } else { -2147467259 }
}
extern "C" fn dep_find_first_file_ex_w(_pat: *const u16, _lvl: i32, _out: *mut c_void, _op: i32, _flt: *const c_void, _fl: u32) -> *mut c_void {
    (-1isize) as *mut c_void
}
extern "C" fn dep_get_file_info_by_handle(_h: *mut c_void, _out: *mut c_void) -> i32 { 0 }

// Threadpool work items (real execution via std::thread::spawn!)
struct TpWork { cb: u64, ctx: u64 }
extern "C" fn dep_create_tp_work(cb: u64, ctx: u64, _env: *const c_void) -> *mut TpWork {
    Box::into_raw(Box::new(TpWork { cb, ctx }))
}
extern "C" fn dep_submit_tp_work(w: *mut TpWork) {
    if w.is_null() { return; }
    let (cb, ctx) = unsafe { ((*w).cb, (*w).ctx) };
    let w_addr = w as u64;
    if cb != 0 {
        std::thread::spawn(move || { let _ = hayt_rt::call_guest(cb, &[0, ctx, w_addr], 0); });
    }
}
extern "C" fn dep_close_tp_work(w: *mut TpWork) {
    if !w.is_null() { unsafe { drop(Box::from_raw(w)) }; }
}
extern "C" fn dep_free_lib_when_cb_returns(_inst: *mut c_void, _mod: *mut c_void) {}

pub fn imports() -> Vec<Import> {
    vec![
        Import { name: "atol", binding: Binding::Typed(dep_atol as *const c_void, "i>w") },
        Import { name: "frexp", binding: Binding::Typed(dep_frexp as *const c_void, "di>d") },
        Import { name: "ldexp", binding: Binding::Typed(dep_ldexp as *const c_void, "di>d") },
        Import { name: "btowc", binding: Binding::Typed(dep_btowc as *const c_void, "i>w") },
        Import { name: "rand_s", binding: Binding::Typed(dep_rand_s as *const c_void, "i>w") },
        Import { name: "_callnewh", binding: Binding::Typed(dep_callnewh as *const c_void, "i>w") },
        Import { name: "_set_new_handler", binding: Binding::Typed(dep_set_new_handler as *const c_void, "i>i") },
        Import { name: "_seh_filter_dll", binding: Binding::Typed(dep_seh_filter_dll as *const c_void, "ii>w") },
        Import { name: "_execute_onexit_table", binding: Binding::Typed(dep_execute_onexit_table as *const c_void, "i>w") },
        Import { name: "_beginthreadex", binding: Binding::Typed(dep_beginthreadex as *const c_void, "iiiiii>i") },
        Import { name: "_endthreadex", binding: Binding::Typed(dep_endthreadex as *const c_void, "i>v") },
        Import { name: "isupper", binding: Binding::Typed(dep_isupper as *const c_void, "i>w") },
        Import { name: "iswdigit", binding: Binding::Typed(dep_iswdigit as *const c_void, "i>w") },
        Import { name: "iswalnum", binding: Binding::Typed(dep_iswalnum as *const c_void, "i>w") },
        Import { name: "iswspace", binding: Binding::Typed(dep_iswspace as *const c_void, "i>w") },
        Import { name: "iswxdigit", binding: Binding::Typed(dep_iswxdigit as *const c_void, "i>w") },
        Import { name: "wcsnlen", binding: Binding::Typed(dep_wcsnlen as *const c_void, "ii>i") },
        Import { name: "__strncnt", binding: Binding::Typed(dep_strncnt as *const c_void, "ii>i") },
        Import { name: "wcscpy_s", binding: Binding::Typed(dep_wcscpy_s as *const c_void, "iii>w") },
        Import { name: "_wcsdup", binding: Binding::Typed(dep_wcsdup as *const c_void, "i>i") },
        Import { name: "setlocale", binding: Binding::Typed(dep_setlocale as *const c_void, "ii>i") },
        Import { name: "__pctype_func", binding: Binding::Typed(dep_pctype_func as *const c_void, ">i") },
        Import { name: "___mb_cur_max_func", binding: Binding::Typed(dep_mb_cur_max_func as *const c_void, ">w") },
        Import { name: "___lc_codepage_func", binding: Binding::Typed(dep_lc_codepage_func as *const c_void, ">w") },
        Import { name: "___lc_collate_cp_func", binding: Binding::Typed(dep_lc_collate_cp_func as *const c_void, ">w") },
        Import { name: "___lc_locale_name_func", binding: Binding::Typed(dep_lc_locale_name_func as *const c_void, ">i") },
        Import { name: "_lock_locales", binding: Binding::Typed(dep_lock_locales as *const c_void, ">v") },
        Import { name: "_unlock_locales", binding: Binding::Typed(dep_unlock_locales as *const c_void, ">v") },
        Import { name: "_fsopen", binding: Binding::Typed(dep_fsopen as *const c_void, "iii>i") },
        Import { name: "_wfsopen", binding: Binding::Typed(dep_wfsopen as *const c_void, "iii>i") },
        Import { name: "fputs", binding: Binding::Typed(dep_fputs as *const c_void, "ii>w") },
        Import { name: "fgetwc", binding: Binding::Typed(dep_fgetwc as *const c_void, "i>w") },
        Import { name: "fputwc", binding: Binding::Typed(dep_fputwc as *const c_void, "ii>w") },
        Import { name: "ungetwc", binding: Binding::Typed(dep_ungetwc as *const c_void, "ii>w") },
        Import { name: "_wrename", binding: Binding::Typed(dep_wrename as *const c_void, "ii>w") },
        Import { name: "_wchdir", binding: Binding::Typed(dep_wchdir as *const c_void, "i>w") },
        Import { name: "_wrmdir", binding: Binding::Typed(dep_wrmdir as *const c_void, "i>w") },
        Import { name: "_wremove", binding: Binding::Typed(dep_wremove as *const c_void, "i>w") },
        Import { name: "_wgetcwd", binding: Binding::Typed(dep_wgetcwd as *const c_void, "ii>i") },
        Import { name: "_Getdays", binding: Binding::Typed(dep_getdays as *const c_void, ">i") },
        Import { name: "_Getmonths", binding: Binding::Typed(dep_getmonths as *const c_void, ">i") },
        Import { name: "_W_Getdays", binding: Binding::Typed(dep_w_getdays as *const c_void, ">i") },
        Import { name: "_W_Getmonths", binding: Binding::Typed(dep_w_getmonths as *const c_void, ">i") },
        Import { name: "_Gettnames", binding: Binding::Typed(dep_gettnames as *const c_void, ">i") },
        Import { name: "_W_Gettnames", binding: Binding::Typed(dep_gettnames as *const c_void, ">i") },
        Import { name: "_Strftime", binding: Binding::Typed(dep_strftime_loc as *const c_void, "iiiii>i") },
        Import { name: "_Wcsftime", binding: Binding::Typed(dep_wcsftime_loc as *const c_void, "iiiii>i") },
        Import { name: "FlsAlloc", binding: Binding::Typed(dep_fls_alloc as *const c_void, "i>w") },
        Import { name: "FlsGetValue", binding: Binding::Typed(dep_fls_get as *const c_void, "i>i") },
        Import { name: "FlsSetValue", binding: Binding::Typed(dep_fls_set as *const c_void, "ii>w") },
        Import { name: "FlsFree", binding: Binding::Typed(dep_fls_free as *const c_void, "i>w") },
        Import { name: "EncodePointer", binding: Binding::Typed(dep_encode_pointer as *const c_void, "i>i") },
        Import { name: "DecodePointer", binding: Binding::Typed(dep_decode_pointer as *const c_void, "i>i") },
        Import { name: "InterlockedPushEntrySList", binding: Binding::Typed(dep_slist_push as *const c_void, "ii>i") },
        Import { name: "InterlockedFlushSList", binding: Binding::Typed(dep_slist_flush as *const c_void, "i>i") },
        Import { name: "InitializeCriticalSectionEx", binding: Binding::Typed(dep_init_cs_ex as *const c_void, "iii>w") },
        Import { name: "TryEnterCriticalSection", binding: Binding::Typed(dep_try_enter_cs as *const c_void, "i>w") },
        Import { name: "InitializeSRWLock", binding: Binding::Typed(dep_init_srw as *const c_void, "i>v") },
        Import { name: "TryAcquireSRWLockExclusive", binding: Binding::Typed(dep_try_acq_srw_excl as *const c_void, "i>w") },
        Import { name: "InitializeConditionVariable", binding: Binding::Typed(dep_init_cv as *const c_void, "i>v") },
        Import { name: "WakeConditionVariable", binding: Binding::Typed(dep_wake_cv as *const c_void, "i>v") },
        Import { name: "WakeAllConditionVariable", binding: Binding::Typed(dep_wake_all_cv as *const c_void, "i>v") },
        Import { name: "SleepConditionVariableCS", binding: Binding::Typed(dep_sleep_cv_cs as *const c_void, "iii>w") },
        Import { name: "SleepConditionVariableSRW", binding: Binding::Typed(dep_sleep_cv_srw as *const c_void, "iiii>w") },
        Import { name: "InitOnceExecuteOnce", binding: Binding::Typed(dep_init_once_execute_once as *const c_void, "iiii>w") },
        Import { name: "SetLastError", binding: Binding::Typed(dep_set_last_error as *const c_void, "i>v") },
        Import { name: "SwitchToThread", binding: Binding::Typed(dep_switch_to_thread as *const c_void, ">w") },
        Import { name: "GetExitCodeThread", binding: Binding::Typed(dep_get_exit_code_thread as *const c_void, "ii>w") },
        Import { name: "GetNativeSystemInfo", binding: Binding::Typed(dep_get_native_sysinfo as *const c_void, "i>v") },
        Import { name: "GetModuleHandleExW", binding: Binding::Typed(dep_get_module_handle_ex_w as *const c_void, "iii>w") },
        Import { name: "RtlPcToFileHeader", binding: Binding::Typed(dep_rtl_pc_to_file_header as *const c_void, "ii>i") },
        Import { name: "RtlCaptureStackBackTrace", binding: Binding::Typed(dep_rtl_capture_stack_backtrace as *const c_void, "iiii>w") },
        Import { name: "CompareStringEx", binding: Binding::Typed(dep_compare_string_ex as *const c_void, "iiiiiiiii>w") },
        Import { name: "GetStringTypeW", binding: Binding::Typed(dep_get_string_type_w as *const c_void, "iiii>w") },
        Import { name: "GetCPInfo", binding: Binding::Typed(dep_get_cp_info as *const c_void, "ii>w") },
        Import { name: "LCMapStringEx", binding: Binding::Typed(dep_lc_map_string_ex as *const c_void, "iiiiiiiii>w") },
        Import { name: "GetLocaleInfoEx", binding: Binding::Typed(dep_get_locale_info_ex as *const c_void, "iiii>w") },
        Import { name: "GetTempPathW", binding: Binding::Typed(dep_get_temp_path_w as *const c_void, "ii>w") },
        Import { name: "CreateHardLinkW", binding: Binding::Typed(dep_create_hard_link_w as *const c_void, "iii>w") },
        Import { name: "CreateSymbolicLinkW", binding: Binding::Typed(dep_create_symlink_w as *const c_void, "iii>w") },
        Import { name: "CopyFile2", binding: Binding::Typed(dep_copy_file2 as *const c_void, "iii>w") },
        Import { name: "FindFirstFileExW", binding: Binding::Typed(dep_find_first_file_ex_w as *const c_void, "iiiiii>i") },
        Import { name: "GetFileInformationByHandle", binding: Binding::Typed(dep_get_file_info_by_handle as *const c_void, "ii>w") },
        Import { name: "CreateThreadpoolWork", binding: Binding::Typed(dep_create_tp_work as *const c_void, "iii>i") },
        Import { name: "SubmitThreadpoolWork", binding: Binding::Typed(dep_submit_tp_work as *const c_void, "i>v") },
        Import { name: "CloseThreadpoolWork", binding: Binding::Typed(dep_close_tp_work as *const c_void, "i>v") },
        Import { name: "FreeLibraryWhenCallbackReturns", binding: Binding::Typed(dep_free_lib_when_cb_returns as *const c_void, "ii>v") },
    ]
}
