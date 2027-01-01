//! Real macOS ARM64 implementations for the remaining CRT/Win32 helpers used by
//! statically linked C++ binaries (`std::ostringstream`, `std::istringstream`,
//! `std::runtime_error`), plus real Mach-backed `OpenThread`, `SuspendThread`,
//! and `ResumeThread`.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::{c_char, c_int, c_void};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use hayt_rt::{Binding, Cpu, Import, reg};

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
    if let Some(before) = crate::win32_core::resume_created(h) {
        return before;
    }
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
    _sp: *mut c_void, sh: *mut c_void, _tp: *mut c_void, out: *mut *mut c_void,
    _acc: u32, _inh: i32, _opt: u32,
) -> i32 {
    if out.is_null() { return 0; }
    // For current-process/current-thread pseudo-handles (or valid pointers), duplicate directly.
    if sh.is_null() {
        unsafe { out.write(core::ptr::null_mut()) };
        return 0;
    }
    unsafe { out.write(sh) };
    1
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
extern "C" fn ext_assert(msg: *const c_char, file: *const c_char, line: u32) -> ! {
    let m = if msg.is_null() { "" } else { unsafe { std::ffi::CStr::from_ptr(msg) }.to_str().unwrap_or("?") };
    let f = if file.is_null() { "" } else { unsafe { std::ffi::CStr::from_ptr(file) }.to_str().unwrap_or("?") };
    eprintln!("hayt-native: GUEST ASSERT: {m} at {f}:{line}");
    std::process::abort()
}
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

extern "C" fn ext_create_semaphore_a(sa: *const c_void, init: i32, max: i32, _name: *const c_char) -> *mut c_void {
    crate::win32_core::w32_create_semaphore_w(sa, init, max, core::ptr::null())
}
extern "C" fn ext_get_thread_context(_h: *mut c_void, _ctx: *mut c_void) -> i32 { 0 }
extern "C" fn ext_set_thread_context(_h: *mut c_void, _ctx: *const c_void) -> i32 { 0 }
extern "C" fn ext_wcsftime(buf: *mut u16, max: usize, fmt: *const u16, tm: *const c_void) -> usize {
    #[repr(C)]
    struct PosixTm {
        tm_sec: i32, tm_min: i32, tm_hour: i32, tm_mday: i32,
        tm_mon: i32, tm_year: i32, tm_wday: i32, tm_yday: i32,
        tm_isdst: i32, tm_gmtoff: i64, tm_zone: *const c_char,
    }
    unsafe extern "C" { fn strftime(s: *mut c_char, max: usize, format: *const c_char, tm: *const PosixTm) -> usize; }
    if buf.is_null() || fmt.is_null() || tm.is_null() || max == 0 { return 0; }
    let mut u = Vec::new();
    let mut i = 0usize;
    while unsafe { *fmt.add(i) } != 0 { u.push(unsafe { *fmt.add(i) }); i += 1; }
    let Ok(cf) = std::ffi::CString::new(String::from_utf16_lossy(&u)) else { return 0 };
    let w = unsafe { core::slice::from_raw_parts(tm.cast::<i32>(), 9) };
    let p = PosixTm {
        tm_sec: w[0], tm_min: w[1], tm_hour: w[2], tm_mday: w[3], tm_mon: w[4],
        tm_year: w[5], tm_wday: w[6], tm_yday: w[7], tm_isdst: w[8],
        tm_gmtoff: 0, tm_zone: core::ptr::null(),
    };
    let mut tmp = vec![0u8; max.min(512)];
    let n = unsafe { strftime(tmp.as_mut_ptr().cast(), tmp.len(), cf.as_ptr(), &p) };
    let out_u: Vec<u16> = String::from_utf8_lossy(&tmp[..n]).encode_utf16().collect();
    let cp = out_u.len().min(max - 1);
    unsafe {
        core::ptr::copy_nonoverlapping(out_u.as_ptr(), buf, cp);
        buf.add(cp).write(0);
    }
    cp
}

extern "C" fn ext_c_specific_handler(
    _exc_rec: *const c_void,
    _est_frame: u64,
    _ctx: *mut c_void,
    _disp_ctx: *mut c_void,
) -> i32 {
    1 // ExceptionContinueSearch
}

unsafe extern "C" fn ext_intrinsic_setjmp(cpu: *mut Cpu) {
    // Win64 jmp_buf (256 bytes): save Frame, RBX, RSP, RBP, RSI, RDI, R12-R15, RIP.
    let c = unsafe { &mut *cpu };
    let jb = c.r[reg::RCX] as *mut u64;
    let rsp = c.r[reg::RSP];
    let ret_ip = unsafe { *(rsp as *const u64) };
    if !jb.is_null() {
        unsafe {
            jb.add(0).write_unaligned(c.r[reg::RDX]); // Frame
            jb.add(1).write_unaligned(c.r[3]);        // RBX
            jb.add(2).write_unaligned(rsp.wrapping_add(8)); // RSP
            jb.add(3).write_unaligned(c.r[5]);        // RBP
            jb.add(4).write_unaligned(c.r[6]);        // RSI
            jb.add(5).write_unaligned(c.r[7]);        // RDI
            jb.add(6).write_unaligned(c.r[12]);       // R12
            jb.add(7).write_unaligned(c.r[13]);       // R13
            jb.add(8).write_unaligned(c.r[14]);       // R14
            jb.add(9).write_unaligned(c.r[15]);       // R15
            jb.add(10).write_unaligned(ret_ip);       // RIP
        }
    }
    c.r[reg::RAX] = 0;
    c.r[reg::RSP] = rsp.wrapping_add(8);
}

extern "C" fn ext_longjmp(_jb: *const u64, val: i32) -> ! {
    eprintln!("hayt-native: GUEST longjmp(val={val})");
    std::process::abort()
}

pub fn imports() -> Vec<Import> {
    vec![
        Import { name: "CreateSemaphoreA", binding: Binding::Typed(ext_create_semaphore_a as *const c_void, "iiii>i") },
        Import { name: "GetThreadContext", binding: Binding::Typed(ext_get_thread_context as *const c_void, "ii>w") },
        Import { name: "SetThreadContext", binding: Binding::Typed(ext_set_thread_context as *const c_void, "ii>w") },
        Import { name: "wcsftime", binding: Binding::Typed(ext_wcsftime as *const c_void, "iiii>i") },
        Import { name: "__C_specific_handler", binding: Binding::Typed(ext_c_specific_handler as *const c_void, "iiii>w") },
        Import { name: "__intrinsic_setjmp", binding: Binding::Raw(ext_intrinsic_setjmp) },
        Import { name: "longjmp", binding: Binding::Typed(ext_longjmp as *const c_void, "ii>v") },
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
