//! Real macOS ARM64 implementations of remaining Group 1 UCRT functions:
//! - `api-ms-win-crt-utility-l1-1-0.dll`: `bsearch`, `qsort` (calling guest comparators)
//! - `api-ms-win-crt-locale-l1-1-0.dll`: `_configthreadlocale`, `localeconv`
//! - `api-ms-win-crt-heap-l1-1-0.dll`: `_set_new_mode`
//! - `api-ms-win-crt-math-l1-1-0.dll`: `__setusermatherr`
//! - `api-ms-win-crt-runtime-l1-1-0.dll`: startup, initterm, onexit, exit, terminate, argv

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::{c_char, c_void};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

use hayt_rt::{Binding, Import};

// ============================================================================
// Utility: bsearch & qsort (invoke guest x86-64 comparator via hayt_rt::call_guest)
// ============================================================================

fn call_cmp(cmp: u64, a: u64, b: u64) -> i32 {
    if cmp == 0 {
        return 0;
    }
    let (rax, _) = hayt_rt::call_guest(cmp, &[a, b], 0);
    rax as i32
}

extern "C" fn crt_bsearch(
    key: *const u8,
    base: *const u8,
    num: usize,
    width: usize,
    cmp: u64,
) -> *const u8 {
    if key.is_null() || base.is_null() || num == 0 || width == 0 {
        return core::ptr::null();
    }
    let mut lo = 0usize;
    let mut hi = num;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let elem = unsafe { base.add(mid * width) };
        let c = call_cmp(cmp, key as u64, elem as u64);
        if c < 0 {
            hi = mid;
        } else if c > 0 {
            lo = mid + 1;
        } else {
            return elem;
        }
    }
    core::ptr::null()
}

unsafe fn swap_bytes(a: *mut u8, b: *mut u8, width: usize) {
    if a == b {
        return;
    }
    for i in 0..width {
        unsafe {
            let ta = *a.add(i);
            let tb = *b.add(i);
            a.add(i).write(tb);
            b.add(i).write(ta);
        }
    }
}

unsafe fn qsort_range(base: *mut u8, lo: isize, hi: isize, width: usize, cmp: u64) {
    if lo >= hi {
        return;
    }
    // Simple deterministic Lomuto partition around middle element swapped to end.
    let mid = lo + (hi - lo) / 2;
    unsafe {
        swap_bytes(base.add(mid as usize * width), base.add(hi as usize * width), width);
    }
    let pivot = unsafe { base.add(hi as usize * width) };
    let mut i = lo;
    let mut j = lo;
    while j < hi {
        let elem = unsafe { base.add(j as usize * width) };
        if call_cmp(cmp, elem as u64, pivot as u64) < 0 {
            unsafe {
                swap_bytes(base.add(i as usize * width), elem, width);
            }
            i += 1;
        }
        j += 1;
    }
    unsafe {
        swap_bytes(base.add(i as usize * width), pivot, width);
        qsort_range(base, lo, i - 1, width, cmp);
        qsort_range(base, i + 1, hi, width, cmp);
    }
}

extern "C" fn crt_qsort(base: *mut u8, num: usize, width: usize, cmp: u64) {
    if base.is_null() || num <= 1 || width == 0 || cmp == 0 {
        return;
    }
    unsafe { qsort_range(base, 0, (num - 1) as isize, width, cmp) };
}

// ============================================================================
// Locale (`api-ms-win-crt-locale-l1-1-0.dll`) — standard "C" locale
// ============================================================================

#[repr(C)]
struct WinLconv {
    decimal_point: *const c_char,
    thousands_sep: *const c_char,
    grouping: *const c_char,
    int_curr_symbol: *const c_char,
    currency_symbol: *const c_char,
    mon_decimal_point: *const c_char,
    mon_thousands_sep: *const c_char,
    mon_grouping: *const c_char,
    positive_sign: *const c_char,
    negative_sign: *const c_char,
    int_frac_digits: i8,
    frac_digits: i8,
    p_cs_precedes: i8,
    p_sep_by_space: i8,
    n_cs_precedes: i8,
    n_sep_by_space: i8,
    p_sign_posn: i8,
    n_sign_posn: i8,
    _w_decimal_point: *const u16,
    _w_thousands_sep: *const u16,
    _w_int_curr_symbol: *const u16,
    _w_currency_symbol: *const u16,
    _w_mon_decimal_point: *const u16,
    _w_mon_thousands_sep: *const u16,
    _w_positive_sign: *const u16,
    _w_negative_sign: *const u16,
}

unsafe impl Sync for WinLconv {}

static DOT_C: &[u8] = b".\0";
static EMPTY_C: &[u8] = b"\0";
static DOT_W: &[u16] = &[b'.' as u16, 0];
static EMPTY_W: &[u16] = &[0];

static C_LCONV: WinLconv = WinLconv {
    decimal_point: DOT_C.as_ptr().cast(),
    thousands_sep: EMPTY_C.as_ptr().cast(),
    grouping: EMPTY_C.as_ptr().cast(),
    int_curr_symbol: EMPTY_C.as_ptr().cast(),
    currency_symbol: EMPTY_C.as_ptr().cast(),
    mon_decimal_point: EMPTY_C.as_ptr().cast(),
    mon_thousands_sep: EMPTY_C.as_ptr().cast(),
    mon_grouping: EMPTY_C.as_ptr().cast(),
    positive_sign: EMPTY_C.as_ptr().cast(),
    negative_sign: EMPTY_C.as_ptr().cast(),
    int_frac_digits: 127,
    frac_digits: 127,
    p_cs_precedes: 127,
    p_sep_by_space: 127,
    n_cs_precedes: 127,
    n_sep_by_space: 127,
    p_sign_posn: 127,
    n_sign_posn: 127,
    _w_decimal_point: DOT_W.as_ptr(),
    _w_thousands_sep: EMPTY_W.as_ptr(),
    _w_int_curr_symbol: EMPTY_W.as_ptr(),
    _w_currency_symbol: EMPTY_W.as_ptr(),
    _w_mon_decimal_point: EMPTY_W.as_ptr(),
    _w_mon_thousands_sep: EMPTY_W.as_ptr(),
    _w_positive_sign: EMPTY_W.as_ptr(),
    _w_negative_sign: EMPTY_W.as_ptr(),
};

static THREAD_LOCALE_MODE: AtomicI32 = AtomicI32::new(2); // _DISABLE_PER_THREAD_LOCALE

extern "C" fn crt_localeconv() -> *const WinLconv {
    &C_LCONV
}

extern "C" fn crt_configthreadlocale(flag: i32) -> i32 {
    if flag == 0 {
        return THREAD_LOCALE_MODE.load(Ordering::Relaxed);
    }
    THREAD_LOCALE_MODE.swap(flag, Ordering::Relaxed)
}

// ============================================================================
// Heap/math mode setters
// ============================================================================

static NEW_MODE: AtomicI32 = AtomicI32::new(0);
static MATH_ERR_HANDLER: AtomicU64 = AtomicU64::new(0);
static INVALID_PARAM_HANDLER: AtomicU64 = AtomicU64::new(0);
static APP_TYPE: AtomicI32 = AtomicI32::new(0);

extern "C" fn crt_set_new_mode(mode: i32) -> i32 {
    NEW_MODE.swap(mode, Ordering::Relaxed)
}
extern "C" fn crt_setusermatherr(handler: u64) {
    MATH_ERR_HANDLER.store(handler, Ordering::Relaxed);
}
extern "C" fn crt_set_invalid_parameter_handler(handler: u64) -> u64 {
    INVALID_PARAM_HANDLER.swap(handler, Ordering::Relaxed)
}
extern "C" fn crt_set_app_type(t: i32) {
    APP_TYPE.store(t, Ordering::Relaxed);
}

// ============================================================================
// Runtime startup, initterm, onexit, exit, terminate, argv
// ============================================================================

static ARGC: AtomicI32 = AtomicI32::new(1);
static EMPTY_ARGV0: &[u8] = b"program.exe\0";
static EMPTY_CMD: &[u8] = b"\0";
static mut ARGV_PTRS: [*const c_char; 2] = [EMPTY_ARGV0.as_ptr().cast(), core::ptr::null()];
static mut ARGV_PTR: *mut *const c_char = core::ptr::null_mut();

extern "C" fn crt_p_argc() -> *mut i32 {
    ARGC.as_ptr()
}
extern "C" fn crt_p_argv() -> *mut *mut *const c_char {
    unsafe {
        if ARGV_PTR.is_null() {
            ARGV_PTR = (&raw mut ARGV_PTRS).cast();
        }
        &raw mut ARGV_PTR
    }
}
extern "C" fn crt_configure_narrow_argv(_mode: i32) -> i32 { 0 }
extern "C" fn crt_initialize_narrow_environment() -> i32 { 0 }
extern "C" fn crt_get_narrow_winmain_command_line() -> *const c_char { EMPTY_CMD.as_ptr().cast() }

#[repr(C)]
struct OnexitTable {
    first: *mut u64,
    last: *mut u64,
    end: *mut u64,
}

static ATEXIT_LIST: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// What each `_onexit_table_t` holds, by its address.
static ONEXIT_TABLES: Mutex<BTreeMap<usize, Vec<u64>>> = Mutex::new(BTreeMap::new());
static THREAD_ATEXIT_LIST: Mutex<Vec<u64>> = Mutex::new(Vec::new());

extern "C" fn crt_initialize_onexit_table(table: *mut OnexitTable) -> i32 {
    if table.is_null() {
        return -1;
    }
    unsafe {
        table.write(OnexitTable {
            first: core::ptr::null_mut(),
            last: core::ptr::null_mut(),
            end: core::ptr::null_mut(),
        });
    }
    ONEXIT_TABLES.lock().unwrap_or_else(|e| e.into_inner()).remove(&(table as usize));
    0
}

extern "C" fn crt_register_onexit_function(table: *mut OnexitTable, func: u64) -> i32 {
    if table.is_null() || func == 0 {
        return -1;
    }
    let mut tables = ONEXIT_TABLES.lock().unwrap_or_else(|e| e.into_inner());
    tables.entry(table as usize).or_default().push(func);
    0
}

extern "C" fn crt_execute_onexit_table(table: *mut OnexitTable) -> i32 {
    if table.is_null() {
        return -1;
    }
    // Taken first: a function may register another, and the guest must run without the lock.
    loop {
        let next = ONEXIT_TABLES.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&(table as usize)).and_then(Vec::pop);
        let Some(f) = next else { return 0 };
        let _ = hayt_rt::call_guest(f, &[], 0);
    }
}

extern "C" fn crt_atexit(func: u64) -> i32 {
    if func == 0 {
        return -1;
    }
    ATEXIT_LIST.lock().unwrap_or_else(|e| e.into_inner()).push(func);
    0
}

extern "C" fn crt_register_thread_local_exe_atexit_callback(func: u64) {
    if func != 0 {
        THREAD_ATEXIT_LIST.lock().unwrap_or_else(|e| e.into_inner()).push(func);
    }
}

fn run_atexit_callbacks() {
    let funcs: Vec<u64> = {
        let mut list = ATEXIT_LIST.lock().unwrap_or_else(|e| e.into_inner());
        list.drain(..).rev().collect()
    };
    for f in funcs {
        let _ = hayt_rt::call_guest(f, &[], 0);
    }
    // Tables nobody executed: the host has no module unload to do it.
    loop {
        let next = ONEXIT_TABLES.lock().unwrap_or_else(|e| e.into_inner()).values_mut().find_map(Vec::pop);
        let Some(f) = next else { break };
        let _ = hayt_rt::call_guest(f, &[], 0);
    }
    let tfuncs: Vec<u64> = {
        let mut list = THREAD_ATEXIT_LIST.lock().unwrap_or_else(|e| e.into_inner());
        list.drain(..).rev().collect()
    };
    for f in tfuncs {
        let _ = hayt_rt::call_guest(f, &[], 0);
    }
}

extern "C" fn crt_initterm(first: *const u64, last: *const u64) {
    if first.is_null() || last.is_null() || first >= last {
        return;
    }
    let mut p = first;
    while p < last {
        let f = unsafe { *p };
        if f != 0 {
            let _ = hayt_rt::call_guest(f, &[], 0);
        }
        p = unsafe { p.add(1) };
    }
}

extern "C" fn crt_initterm_e(first: *const u64, last: *const u64) -> i32 {
    if first.is_null() || last.is_null() || first >= last {
        return 0;
    }
    let mut p = first;
    while p < last {
        let f = unsafe { *p };
        if f != 0 {
            let (rc, _) = hayt_rt::call_guest(f, &[], 0);
            if rc as i32 != 0 {
                return rc as i32;
            }
        }
        p = unsafe { p.add(1) };
    }
    0
}

extern "C" fn crt_cexit() { run_atexit_callbacks(); }
extern "C" fn crt_c_exit() {}
extern "C" fn crt_exit(code: i32) -> ! {
    run_atexit_callbacks();
    std::process::exit(code)
}
extern "C" fn crt_quick_exit(code: i32) -> ! {
    std::process::exit(code)
}
extern "C" fn crt_terminate() -> ! {
    eprintln!("hayt-native: GUEST crt_terminate()");
    std::process::abort()
}
extern "C" fn crt_invalid_parameter_noinfo() {
    let h = INVALID_PARAM_HANDLER.load(Ordering::Relaxed);
    if h != 0 {
        let _ = hayt_rt::call_guest(h, &[0, 0, 0, 0, 0], 0);
    }
}
extern "C" fn crt_invalid_parameter_noinfo_noreturn() -> ! {
    crt_invalid_parameter_noinfo();
    std::process::abort()
}
extern "C" fn crt_seh_filter_exe(_code: u32, _ep: *const c_void) -> i32 {
    0 // EXCEPTION_CONTINUE_SEARCH
}

pub fn imports() -> Vec<Import> {
    vec![
        // utility (2)
        Import { name: "bsearch", binding: Binding::Typed(crt_bsearch as *const c_void, "iiiii>i") },
        Import { name: "qsort", binding: Binding::Typed(crt_qsort as *const c_void, "iiii>v") },
        // locale (2)
        Import { name: "_configthreadlocale", binding: Binding::Typed(crt_configthreadlocale as *const c_void, "i>w") },
        Import { name: "localeconv", binding: Binding::Typed(crt_localeconv as *const c_void, ">i") },
        // heap / math mode (2)
        Import { name: "_set_new_mode", binding: Binding::Typed(crt_set_new_mode as *const c_void, "i>w") },
        Import { name: "__setusermatherr", binding: Binding::Typed(crt_setusermatherr as *const c_void, "i>v") },
        // runtime (21)
        Import { name: "__p___argc", binding: Binding::Typed(crt_p_argc as *const c_void, ">i") },
        Import { name: "__p___argv", binding: Binding::Typed(crt_p_argv as *const c_void, ">i") },
        Import { name: "_c_exit", binding: Binding::Typed(crt_c_exit as *const c_void, ">v") },
        Import { name: "_cexit", binding: Binding::Typed(crt_cexit as *const c_void, ">v") },
        Import { name: "_configure_narrow_argv", binding: Binding::Typed(crt_configure_narrow_argv as *const c_void, "i>w") },
        Import { name: "_crt_atexit", binding: Binding::Typed(crt_atexit as *const c_void, "i>w") },
        Import { name: "_exit", binding: Binding::Typed(crt_quick_exit as *const c_void, "i>v") },
        Import { name: "_get_narrow_winmain_command_line", binding: Binding::Typed(crt_get_narrow_winmain_command_line as *const c_void, ">i") },
        Import { name: "_initialize_narrow_environment", binding: Binding::Typed(crt_initialize_narrow_environment as *const c_void, ">w") },
        Import { name: "_initialize_onexit_table", binding: Binding::Typed(crt_initialize_onexit_table as *const c_void, "i>w") },
        Import { name: "_initterm", binding: Binding::Typed(crt_initterm as *const c_void, "ii>v") },
        Import { name: "_initterm_e", binding: Binding::Typed(crt_initterm_e as *const c_void, "ii>w") },
        Import { name: "_invalid_parameter_noinfo", binding: Binding::Typed(crt_invalid_parameter_noinfo as *const c_void, ">v") },
        Import { name: "_invalid_parameter_noinfo_noreturn", binding: Binding::Typed(crt_invalid_parameter_noinfo_noreturn as *const c_void, ">v") },
        Import { name: "_execute_onexit_table", binding: Binding::Typed(crt_execute_onexit_table as *const c_void, "i>w") },
        Import { name: "_register_onexit_function", binding: Binding::Typed(crt_register_onexit_function as *const c_void, "ii>w") },
        Import { name: "_register_thread_local_exe_atexit_callback", binding: Binding::Typed(crt_register_thread_local_exe_atexit_callback as *const c_void, "i>v") },
        Import { name: "_seh_filter_exe", binding: Binding::Typed(crt_seh_filter_exe as *const c_void, "ii>w") },
        Import { name: "_set_app_type", binding: Binding::Typed(crt_set_app_type as *const c_void, "i>v") },
        Import { name: "_set_invalid_parameter_handler", binding: Binding::Typed(crt_set_invalid_parameter_handler as *const c_void, "i>i") },
        Import { name: "exit", binding: Binding::Typed(crt_exit as *const c_void, "i>v") },
        Import { name: "terminate", binding: Binding::Typed(crt_terminate as *const c_void, ">v") },
    ]
}
