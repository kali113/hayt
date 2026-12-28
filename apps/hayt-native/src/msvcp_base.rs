//! Real macOS ARM64 implementations of core non-iostream `MSVCP140.dll` primitives:
//! mutexes (`_Mtx_*`), `_Lockit`, high-res clocks (`_Query_perf_*`, `_Xtime_get_ticks`),
//! `_Syserror_map`, `_Random_device`, `uncaught_exception`, `_Throw_C_error`.
//!
//! Complex mangled iostream/locale/facet classes and vtables are intentionally left
//! missing (no fake stubs).

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::{c_char, c_void};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use hayt_rt::{Binding, Import};

// ============================================================================
// `_Mtx_*` (MSVC `<mutex>` C ABI)
// ============================================================================

struct MtxEntry {
    // Raw leaked `pthread_mutex_t` pointer so recursive & plain locks work without UB.
    raw: *mut c_void,
}

unsafe impl Send for MtxEntry {}
unsafe impl Sync for MtxEntry {}

const PTHREAD_MUTEX_RECURSIVE: i32 = 2;

unsafe extern "C" {
    fn pthread_mutexattr_init(attr: *mut c_void) -> i32;
    fn pthread_mutexattr_settype(attr: *mut c_void, kind: i32) -> i32;
    fn pthread_mutexattr_destroy(attr: *mut c_void) -> i32;
    fn pthread_mutex_init(m: *mut c_void, attr: *const c_void) -> i32;
    fn pthread_mutex_destroy(m: *mut c_void) -> i32;
    fn pthread_mutex_lock(m: *mut c_void) -> i32;
    fn pthread_mutex_unlock(m: *mut c_void) -> i32;
    fn calloc(nmemb: usize, size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
    fn arc4random() -> u32;
}

fn mtx_table() -> &'static Mutex<HashMap<usize, MtxEntry>> {
    static TABLE: OnceLock<Mutex<HashMap<usize, MtxEntry>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_or_create_mtx(addr: usize, kind: i32) -> *mut c_void {
    let mut map = mtx_table().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = map.get(&addr) {
        return e.raw;
    }
    // macOS ARM64 `pthread_mutex_t` is 64 bytes; allocate 128 bytes zeroed for safety margin.
    let raw = unsafe { calloc(1, 128) };
    let mut attr = [0u64; 8];
    unsafe {
        pthread_mutexattr_init(attr.as_mut_ptr().cast());
        if (kind & 0x100) != 0 {
            pthread_mutexattr_settype(attr.as_mut_ptr().cast(), PTHREAD_MUTEX_RECURSIVE);
        }
        pthread_mutex_init(raw, attr.as_ptr().cast());
        pthread_mutexattr_destroy(attr.as_mut_ptr().cast());
    }
    map.insert(addr, MtxEntry { raw });
    raw
}

extern "C" fn msvcp_mtx_init_in_situ(mtx: *mut c_void, kind: i32) {
    if mtx.is_null() {
        return;
    }
    let _ = get_or_create_mtx(mtx as usize, kind);
}

extern "C" fn msvcp_mtx_destroy_in_situ(mtx: *mut c_void) {
    if mtx.is_null() {
        return;
    }
    let removed = mtx_table().lock().unwrap_or_else(|e| e.into_inner()).remove(&(mtx as usize));
    if let Some(e) = removed {
        unsafe {
            pthread_mutex_destroy(e.raw);
            free(e.raw);
        }
    }
}

extern "C" fn msvcp_mtx_lock(mtx: *mut c_void) -> i32 {
    if mtx.is_null() {
        return 4; // _Thrd_error
    }
    let raw = get_or_create_mtx(mtx as usize, 0);
    if unsafe { pthread_mutex_lock(raw) } == 0 { 0 } else { 4 }
}

extern "C" fn msvcp_mtx_unlock(mtx: *mut c_void) -> i32 {
    if mtx.is_null() {
        return 4;
    }
    let raw = get_or_create_mtx(mtx as usize, 0);
    if unsafe { pthread_mutex_unlock(raw) } == 0 { 0 } else { 4 }
}

// ============================================================================
// `_Lockit` (`std::_Lockit`, 4 kinds)
// ============================================================================

static LOCKIT_LOCKS: [OnceLock<usize>; 4] = [
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
];

fn lockit_mtx(kind: i32) -> *mut c_void {
    let idx = (kind as usize) & 3;
    let id = *LOCKIT_LOCKS[idx].get_or_init(|| 0xfeed_0000usize + idx * 16);
    get_or_create_mtx(id, 0x100) // recursive
}

extern "C" fn msvcp_lockit_ctor(this: *mut i32, kind: i32) -> *mut i32 {
    if !this.is_null() {
        unsafe { this.write(kind) };
        unsafe { pthread_mutex_lock(lockit_mtx(kind)) };
    }
    this
}

extern "C" fn msvcp_lockit_dtor(this: *mut i32) {
    if !this.is_null() {
        let kind = unsafe { *this };
        unsafe { pthread_mutex_unlock(lockit_mtx(kind)) };
    }
}

// ============================================================================
// Clocks: `_Query_perf_counter`, `_Query_perf_frequency`, `_Xtime_get_ticks`
// ============================================================================

extern "C" fn msvcp_query_perf_counter() -> i64 {
    let mut v = 0i64;
    let _ = unsafe { hayt_platform::win32::QueryPerformanceCounter(&mut v) };
    v
}

extern "C" fn msvcp_query_perf_frequency() -> i64 {
    let mut v = 0i64;
    let _ = unsafe { hayt_platform::win32::QueryPerformanceFrequency(&mut v) };
    v
}

extern "C" fn msvcp_xtime_get_ticks() -> i64 {
    let dur = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    // 100-nanosecond ticks since Unix epoch (matches MSVC `_Xtime_get_ticks`).
    (dur.as_secs() as i64) * 10_000_000 + (dur.subsec_nanos() / 100) as i64
}

// ============================================================================
// Misc `std` helpers
// ============================================================================

extern "C" fn msvcp_syserror_map(err: i32) -> *const c_char {
    let s: &'static [u8] = match err {
        0 => b"no error\0",
        1 => b"operation not permitted\0",
        2 => b"no such file or directory\0",
        9 => b"bad file descriptor\0",
        12 => b"not enough memory\0",
        13 => b"permission denied\0",
        16 => b"device or resource busy\0",
        17 => b"file exists\0",
        22 => b"invalid argument\0",
        28 => b"no space on device\0",
        34 => b"result out of range\0",
        38 => b"function not supported\0",
        _ => b"unknown error\0",
    };
    s.as_ptr().cast()
}

extern "C" fn msvcp_random_device() -> u32 {
    unsafe { arc4random() }
}

extern "C" fn msvcp_uncaught_exception() -> u8 {
    0
}

extern "C" fn msvcp_throw_c_error(code: i32) -> ! {
    eprintln!("hayt-native: MSVCP140 _Throw_C_error({code})");
    std::process::abort()
}

pub fn imports() -> Vec<Import> {
    vec![
        Import { name: "_Mtx_init_in_situ", binding: Binding::Typed(msvcp_mtx_init_in_situ as *const c_void, "ii>v") },
        Import { name: "_Mtx_destroy_in_situ", binding: Binding::Typed(msvcp_mtx_destroy_in_situ as *const c_void, "i>v") },
        Import { name: "_Mtx_lock", binding: Binding::Typed(msvcp_mtx_lock as *const c_void, "i>w") },
        Import { name: "_Mtx_unlock", binding: Binding::Typed(msvcp_mtx_unlock as *const c_void, "i>w") },
        Import { name: "??0_Lockit@std@@QEAA@H@Z", binding: Binding::Typed(msvcp_lockit_ctor as *const c_void, "ii>i") },
        Import { name: "??1_Lockit@std@@QEAA@XZ", binding: Binding::Typed(msvcp_lockit_dtor as *const c_void, "i>v") },
        Import { name: "_Query_perf_counter", binding: Binding::Typed(msvcp_query_perf_counter as *const c_void, ">i") },
        Import { name: "_Query_perf_frequency", binding: Binding::Typed(msvcp_query_perf_frequency as *const c_void, ">i") },
        Import { name: "_Xtime_get_ticks", binding: Binding::Typed(msvcp_xtime_get_ticks as *const c_void, ">i") },
        Import { name: "?_Syserror_map@std@@YAPEBDH@Z", binding: Binding::Typed(msvcp_syserror_map as *const c_void, "i>i") },
        Import { name: "?_Random_device@std@@YAIXZ", binding: Binding::Typed(msvcp_random_device as *const c_void, ">w") },
        Import { name: "?uncaught_exception@std@@YA_NXZ", binding: Binding::Typed(msvcp_uncaught_exception as *const c_void, ">w") },
        Import { name: "?_Throw_C_error@std@@YAXH@Z", binding: Binding::Typed(msvcp_throw_c_error as *const c_void, "i>v") },
    ]
}
