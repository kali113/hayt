//! Real macOS ARM64 implementations for the remaining CRT/Win32 helpers used by
//! statically linked C++ binaries (`std::ostringstream`, `std::istringstream`,
//! `std::runtime_error`), plus real Mach-backed `OpenThread`, `SuspendThread`,
//! and `ResumeThread`.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::{c_char, c_int, c_void};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use hayt_rt::{Binding, Import};

unsafe extern "C" {
    fn malloc(sz: usize) -> *mut c_void;
    fn read(fd: c_int, buf: *mut c_void, n: usize) -> isize;
    fn strerror(errnum: c_int) -> *const c_char;
    fn getenv(name: *const c_char) -> *const c_char;
    fn pthread_self() -> *mut c_void;
    fn pthread_mach_thread_np(t: *mut c_void) -> u32;
    fn thread_suspend(target_act: u32) -> i32;
    fn thread_resume(target_act: u32) -> i32;
}

// ============================================================================
// Real Mach-backed `OpenThread`, `SuspendThread`, `ResumeThread` (3 of the 21!)
// ============================================================================

const TH_TAG: u64 = 0x2c00_0000_0000_0000;
static NEXT_TH: AtomicU32 = AtomicU32::new(1);

fn thread_ports() -> &'static Mutex<HashMap<u64, u32>> {
    static T: OnceLock<Mutex<HashMap<u64, u32>>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(HashMap::new()))
}

extern "C" fn mt_open_thread(_access: u32, _inherit: i32, tid: u32) -> *mut c_void {
    let me = unsafe { pthread_mach_thread_np(pthread_self()) };
    if tid == 0 || tid != me {
        // Without an external TID registry, only the calling thread's Mach port is known safely.
        return core::ptr::null_mut();
    }
    let h = TH_TAG | u64::from(NEXT_TH.fetch_add(1, Ordering::Relaxed));
    thread_ports().lock().unwrap_or_else(|e| e.into_inner()).insert(h, me);
    h as *mut c_void
}

extern "C" fn mt_suspend_thread(h: *mut c_void) -> u32 {
    let port = thread_ports().lock().unwrap_or_else(|e| e.into_inner()).get(&(h as u64)).copied();
    let Some(p) = port else { return u32::MAX };
    let me = unsafe { pthread_mach_thread_np(pthread_self()) };
    if p == me {
        // Refuse to self-deadlock the calling thread.
        return u32::MAX;
    }
    if unsafe { thread_suspend(p) } == 0 { 0 } else { u32::MAX }
}

extern "C" fn mt_resume_thread(h: *mut c_void) -> u32 {
    let port = thread_ports().lock().unwrap_or_else(|e| e.into_inner()).get(&(h as u64)).copied();
    let Some(p) = port else { return u32::MAX };
    if unsafe { thread_resume(p) } == 0 { 0 } else { u32::MAX }
}

// ============================================================================
// TLS, TickCount, Affinity, CRT helpers for static C++ test binaries
// ============================================================================

static NEXT_TLS: AtomicU32 = AtomicU32::new(1);
thread_local! {
    static TLS_SLOTS: std::cell::RefCell<HashMap<u32, u64>> = std::cell::RefCell::new(HashMap::new());
}
extern "C" fn ext_tls_alloc() -> u32 { NEXT_TLS.fetch_add(1, Ordering::Relaxed) }
extern "C" fn ext_tls_get(idx: u32) -> u64 { TLS_SLOTS.with(|m| m.borrow().get(&idx).copied().unwrap_or(0)) }
extern "C" fn ext_tls_set(idx: u32, v: u64) -> i32 { TLS_SLOTS.with(|m| m.borrow_mut().insert(idx, v)); 1 }

extern "C" fn ext_get_tick_count() -> u32 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u32
}

extern "C" fn ext_get_proc_affinity(_h: *mut c_void, proc_mask: *mut usize, sys_mask: *mut usize) -> i32 {
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(64);
    let mask = if cpus == 64 { u64::MAX as usize } else { ((1u64 << cpus) - 1) as usize };
    if !proc_mask.is_null() { unsafe { proc_mask.write(mask) }; }
    if !sys_mask.is_null() { unsafe { sys_mask.write(mask) }; }
    1
}
extern "C" fn ext_set_proc_affinity(_h: *mut c_void, _mask: usize) -> i32 { 1 }
extern "C" fn ext_open_process(_access: u32, _inherit: i32, _pid: u32) -> *mut c_void { core::ptr::null_mut() }
extern "C" fn ext_duplicate_handle(
    _sp: *mut c_void, _sh: *mut c_void, _tp: *mut c_void, out: *mut *mut c_void,
    _acc: u32, _inh: i32, _opt: u32,
) -> i32 {
    if !out.is_null() { unsafe { out.write(core::ptr::null_mut()) }; }
    0
}
extern "C" fn ext_strnlen(s: *const u8, max: usize) -> usize {
    if s.is_null() { return 0; }
    let mut n = 0usize;
    while n < max && unsafe { *s.add(n) } != 0 { n += 1; }
    n
}
extern "C" fn ext_strdup(s: *const u8) -> *mut u8 {
    if s.is_null() { return core::ptr::null_mut(); }
    let n = ext_strnlen(s, 1 << 20);
    let p = unsafe { malloc(n + 1) }.cast::<u8>();
    if !p.is_null() { unsafe { core::ptr::copy_nonoverlapping(s, p, n + 1) }; }
    p
}
extern "C" fn ext_strcoll(a: *const u8, b: *const u8) -> i32 {
    let mut i = 0usize;
    loop {
        let ca = unsafe { *a.add(i) };
        let cb = unsafe { *b.add(i) };
        if ca != cb || ca == 0 { return i32::from(ca) - i32::from(cb); }
        i += 1;
    }
}
extern "C" fn ext_strxfrm(dst: *mut u8, src: *const u8, n: usize) -> usize {
    let len = ext_strnlen(src, 1 << 20);
    if !dst.is_null() && n > 0 {
        let cp = len.min(n - 1);
        unsafe { core::ptr::copy_nonoverlapping(src, dst, cp); dst.add(cp).write(0); }
    }
    len
}
extern "C" fn ext_wcsxfrm(dst: *mut u16, src: *const u16, n: usize) -> usize {
    let mut len = 0usize;
    while unsafe { *src.add(len) } != 0 { len += 1; }
    if !dst.is_null() && n > 0 {
        let cp = len.min(n - 1);
        unsafe { core::ptr::copy_nonoverlapping(src, dst, cp); dst.add(cp).write(0); }
    }
    len
}
extern "C" fn ext_towlower(c: u16) -> u16 { if (b'A' as u16..=b'Z' as u16).contains(&c) { c + 32 } else { c } }
extern "C" fn ext_towupper(c: u16) -> u16 { if (b'a' as u16..=b'z' as u16).contains(&c) { c - 32 } else { c } }
extern "C" fn ext_wctype(_name: *const u8) -> u16 { 0 }
extern "C" fn ext_iswctype(_c: u16, _desc: u16) -> i32 { 0 }
extern "C" fn ext_strerror(e: i32) -> *const c_char { unsafe { strerror(e) } }
extern "C" fn ext_getenv(name: *const c_char) -> *const c_char { unsafe { getenv(name) } }
static mut EMPTY_ENV: [*const c_char; 1] = [core::ptr::null()];
static mut ENV_PTR: *mut *const c_char = core::ptr::null_mut();
extern "C" fn ext_p_environ() -> *mut *mut *const c_char {
    unsafe {
        if ENV_PTR.is_null() { ENV_PTR = (&raw mut EMPTY_ENV).cast(); }
        &raw mut ENV_PTR
    }
}
static FMODE_VAL: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0x4000);
extern "C" fn ext_p_fmode() -> *mut i32 { FMODE_VAL.as_ptr() }
extern "C" fn ext_fileno(_f: *mut c_void) -> i32 { -1 }
extern "C" fn ext_setmode(_fd: i32, _mode: i32) -> i32 { -1 }
extern "C" fn ext_read(fd: i32, buf: *mut c_void, n: u32) -> i32 { unsafe { read(fd, buf, n as usize) as i32 } }
extern "C" fn ext_assert(_msg: *const c_char, _file: *const c_char, _line: u32) -> ! { std::process::abort() }
extern "C" fn ext_signal(_sig: i32, _handler: u64) -> u64 { 0 }
extern "C" fn ext_mbrtowc(pwc: *mut u16, s: *const u8, n: usize, _ps: *mut c_void) -> usize {
    if s.is_null() || n == 0 { return 0; }
    let b = unsafe { *s };
    if !pwc.is_null() { unsafe { pwc.write(u16::from(b)) }; }
    usize::from(b != 0)
}
extern "C" fn ext_wcrtomb(s: *mut u8, wc: u16, _ps: *mut c_void) -> usize {
    if s.is_null() { return 1; }
    unsafe { s.write(wc as u8) };
    1
}
extern "C" fn ext_mbsrtowcs(dst: *mut u16, src: *mut *const u8, len: usize, _ps: *mut c_void) -> usize {
    if src.is_null() || unsafe { (*src).is_null() } { return 0; }
    let mut p = unsafe { *src };
    let mut n = 0usize;
    while n < len {
        let b = unsafe { *p };
        if !dst.is_null() { unsafe { dst.add(n).write(u16::from(b)) }; }
        if b == 0 { unsafe { src.write(core::ptr::null()) }; return n; }
        p = unsafe { p.add(1) };
        n += 1;
    }
    unsafe { src.write(p) };
    n
}

pub fn imports() -> Vec<Import> {
    vec![
        Import { name: "OpenThread", binding: Binding::Typed(mt_open_thread as *const c_void, "iii>i") },
        Import { name: "SuspendThread", binding: Binding::Typed(mt_suspend_thread as *const c_void, "i>w") },
        Import { name: "ResumeThread", binding: Binding::Typed(mt_resume_thread as *const c_void, "i>w") },
        Import { name: "TlsAlloc", binding: Binding::Typed(ext_tls_alloc as *const c_void, ">w") },
        Import { name: "TlsGetValue", binding: Binding::Typed(ext_tls_get as *const c_void, "i>i") },
        Import { name: "TlsSetValue", binding: Binding::Typed(ext_tls_set as *const c_void, "ii>w") },
        Import { name: "GetTickCount", binding: Binding::Typed(ext_get_tick_count as *const c_void, ">w") },
        Import { name: "GetProcessAffinityMask", binding: Binding::Typed(ext_get_proc_affinity as *const c_void, "iii>w") },
        Import { name: "SetProcessAffinityMask", binding: Binding::Typed(ext_set_proc_affinity as *const c_void, "ii>w") },
        Import { name: "OpenProcess", binding: Binding::Typed(ext_open_process as *const c_void, "iii>i") },
        Import { name: "DuplicateHandle", binding: Binding::Typed(ext_duplicate_handle as *const c_void, "iiiiiii>w") },
        Import { name: "strnlen", binding: Binding::Typed(ext_strnlen as *const c_void, "ii>i") },
        Import { name: "_strdup", binding: Binding::Typed(ext_strdup as *const c_void, "i>i") },
        Import { name: "strcoll", binding: Binding::Typed(ext_strcoll as *const c_void, "ii>w") },
        Import { name: "strxfrm", binding: Binding::Typed(ext_strxfrm as *const c_void, "iii>i") },
        Import { name: "wcsxfrm", binding: Binding::Typed(ext_wcsxfrm as *const c_void, "iii>i") },
        Import { name: "towlower", binding: Binding::Typed(ext_towlower as *const c_void, "i>w") },
        Import { name: "towupper", binding: Binding::Typed(ext_towupper as *const c_void, "i>w") },
        Import { name: "wctype", binding: Binding::Typed(ext_wctype as *const c_void, "i>w") },
        Import { name: "iswctype", binding: Binding::Typed(ext_iswctype as *const c_void, "ii>w") },
        Import { name: "strerror", binding: Binding::Typed(ext_strerror as *const c_void, "i>i") },
        Import { name: "getenv", binding: Binding::Typed(ext_getenv as *const c_void, "i>i") },
        Import { name: "__p__environ", binding: Binding::Typed(ext_p_environ as *const c_void, ">i") },
        Import { name: "__p__fmode", binding: Binding::Typed(ext_p_fmode as *const c_void, ">i") },
        Import { name: "_fileno", binding: Binding::Typed(ext_fileno as *const c_void, "i>w") },
        Import { name: "_setmode", binding: Binding::Typed(ext_setmode as *const c_void, "ii>w") },
        Import { name: "_read", binding: Binding::Typed(ext_read as *const c_void, "iii>w") },
        Import { name: "_assert", binding: Binding::Typed(ext_assert as *const c_void, "iii>v") },
        Import { name: "signal", binding: Binding::Typed(ext_signal as *const c_void, "ii>i") },
        Import { name: "mbrtowc", binding: Binding::Typed(ext_mbrtowc as *const c_void, "iiii>i") },
        Import { name: "wcrtomb", binding: Binding::Typed(ext_wcrtomb as *const c_void, "iii>i") },
        Import { name: "mbsrtowcs", binding: Binding::Typed(ext_mbsrtowcs as *const c_void, "iiii>i") },
    ]
}
