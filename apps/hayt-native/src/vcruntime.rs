//! Real macOS ARM64 implementations of `VCRUNTIME140.dll` memory, string,
//! exception-object, type-info, and purecall helpers.
//!
//! Intentionally left MISSING (so callers stop with the exact symbol name instead
//! of hitting a fake stub): `_CxxThrowException`, `__CxxFrameHandler3`,
//! `__CxxFrameHandler4`, `__C_specific_handler`, `__RTDynamicCast`,
//! `__intrinsic_setjmp`, `longjmp`.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::{c_char, c_void};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

use hayt_rt::{Binding, Import};

// ============================================================================
// Memory & string helpers (16-bit wchar_t)
// ============================================================================

extern "C" fn vc_memchr(ptr: *const u8, val: i32, n: usize) -> *const u8 {
    let needle = val as u8;
    for i in 0..n {
        let b = unsafe { *ptr.add(i) };
        if b == needle {
            return unsafe { ptr.add(i) };
        }
    }
    core::ptr::null()
}

extern "C" fn vc_memcmp(a: *const u8, b: *const u8, n: usize) -> i32 {
    for i in 0..n {
        let ca = unsafe { *a.add(i) };
        let cb = unsafe { *b.add(i) };
        if ca != cb {
            return i32::from(ca) - i32::from(cb);
        }
    }
    0
}

extern "C" fn vc_memcpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    if n > 0 {
        unsafe { core::ptr::copy(src, dst, n) };
    }
    dst
}

extern "C" fn vc_memmove(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    if n > 0 {
        unsafe { core::ptr::copy(src, dst, n) };
    }
    dst
}

extern "C" fn vc_memset(dst: *mut u8, val: i32, n: usize) -> *mut u8 {
    if n > 0 {
        unsafe { core::ptr::write_bytes(dst, val as u8, n) };
    }
    dst
}

extern "C" fn vc_strchr(s: *const u8, ch: i32) -> *const u8 {
    let target = ch as u8;
    let mut i = 0usize;
    loop {
        let c = unsafe { *s.add(i) };
        if c == target {
            return unsafe { s.add(i) };
        }
        if c == 0 {
            return core::ptr::null();
        }
        i += 1;
    }
}

extern "C" fn vc_strrchr(s: *const u8, ch: i32) -> *const u8 {
    let target = ch as u8;
    let mut last: *const u8 = core::ptr::null();
    let mut i = 0usize;
    loop {
        let c = unsafe { *s.add(i) };
        if c == target {
            last = unsafe { s.add(i) };
        }
        if c == 0 {
            return last;
        }
        i += 1;
    }
}

extern "C" fn vc_strstr(haystack: *const u8, needle: *const u8) -> *const u8 {
    if unsafe { *needle } == 0 {
        return haystack;
    }
    let mut i = 0usize;
    loop {
        let h = unsafe { *haystack.add(i) };
        if h == 0 {
            return core::ptr::null();
        }
        let mut j = 0usize;
        loop {
            let nc = unsafe { *needle.add(j) };
            if nc == 0 {
                return unsafe { haystack.add(i) };
            }
            if unsafe { *haystack.add(i + j) } != nc {
                break;
            }
            j += 1;
        }
        i += 1;
    }
}

extern "C" fn vc_wcsrchr(s: *const u16, ch: u16) -> *const u16 {
    let mut last: *const u16 = core::ptr::null();
    let mut i = 0usize;
    loop {
        let c = unsafe { *s.add(i) };
        if c == ch {
            last = unsafe { s.add(i) };
        }
        if c == 0 {
            return last;
        }
        i += 1;
    }
}

// ============================================================================
// MSVC `__std_exception_data` & `__std_type_info_data`
// ============================================================================

#[repr(C)]
struct StdExceptionData {
    what: *const c_char,
    do_free: bool,
}

#[repr(C)]
struct StdTypeInfoData {
    undecorated_name: *const c_char,
    decorated_name: [u8; 1],
}

unsafe extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
}

extern "C" fn vc_std_exception_copy(from: *const StdExceptionData, to: *mut StdExceptionData) {
    if from.is_null() || to.is_null() {
        return;
    }
    let src = unsafe { &*from };
    if src.what.is_null() {
        unsafe { to.write(StdExceptionData { what: core::ptr::null(), do_free: false }) };
        return;
    }
    if src.do_free {
        let p = src.what.cast::<u8>();
        let mut len = 0usize;
        while unsafe { *p.add(len) } != 0 {
            len += 1;
        }
        let copy = unsafe { malloc(len + 1) }.cast::<u8>();
        if !copy.is_null() {
            unsafe { core::ptr::copy_nonoverlapping(p, copy, len + 1) };
            unsafe { to.write(StdExceptionData { what: copy.cast(), do_free: true }) };
        }
    } else {
        unsafe { to.write(StdExceptionData { what: src.what, do_free: false }) };
    }
}

extern "C" fn vc_std_exception_destroy(data: *mut StdExceptionData) {
    if data.is_null() {
        return;
    }
    let d = unsafe { &mut *data };
    if d.do_free && !d.what.is_null() {
        unsafe { free(d.what as *mut c_void) };
    }
    d.what = core::ptr::null();
    d.do_free = false;
}

extern "C" fn vc_std_type_info_compare(lhs: *const StdTypeInfoData, rhs: *const StdTypeInfoData) -> i32 {
    if lhs == rhs {
        return 0;
    }
    let mut a = unsafe { (*lhs).decorated_name.as_ptr().add(1) };
    let mut b = unsafe { (*rhs).decorated_name.as_ptr().add(1) };
    loop {
        let ca = unsafe { *a };
        let cb = unsafe { *b };
        if ca != cb || ca == 0 {
            return i32::from(ca) - i32::from(cb);
        }
        a = unsafe { a.add(1) };
        b = unsafe { b.add(1) };
    }
}

// ============================================================================
// Purecall, terminate, current exception pointers
// ============================================================================

static PURECALL_HANDLER: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static CUR_EXCEPTION: Cell<u64> = const { Cell::new(0) };
    static CUR_EXCEPTION_CTX: Cell<u64> = const { Cell::new(0) };
}

extern "C" fn vc_set_purecall_handler(h: u64) -> u64 {
    PURECALL_HANDLER.swap(h, Ordering::Relaxed)
}

extern "C" fn vc_purecall() -> ! {
    let h = PURECALL_HANDLER.load(Ordering::Relaxed);
    if h != 0 {
        let _ = hayt_rt::call_guest(h, &[], 0);
    }
    std::process::abort()
}

extern "C" fn vc_std_terminate() -> ! {
    eprintln!("hayt-native: GUEST vc_std_terminate()");
    std::process::abort()
}

extern "C" fn vc_current_exception() -> *mut u64 {
    CUR_EXCEPTION.with(|c| c.as_ptr())
}

extern "C" fn vc_current_exception_context() -> *mut u64 {
    CUR_EXCEPTION_CTX.with(|c| c.as_ptr())
}

pub fn imports() -> Vec<Import> {
    vec![
        // Memory & string (9)
        Import { name: "memchr", binding: Binding::Typed(vc_memchr as *const c_void, "iii>i") },
        Import { name: "memcmp", binding: Binding::Typed(vc_memcmp as *const c_void, "iii>w") },
        Import { name: "memcpy", binding: Binding::Typed(vc_memcpy as *const c_void, "iii>i") },
        Import { name: "memmove", binding: Binding::Typed(vc_memmove as *const c_void, "iii>i") },
        Import { name: "memset", binding: Binding::Typed(vc_memset as *const c_void, "iii>i") },
        Import { name: "strchr", binding: Binding::Typed(vc_strchr as *const c_void, "ii>i") },
        Import { name: "strrchr", binding: Binding::Typed(vc_strrchr as *const c_void, "ii>i") },
        Import { name: "strstr", binding: Binding::Typed(vc_strstr as *const c_void, "ii>i") },
        Import { name: "wcsrchr", binding: Binding::Typed(vc_wcsrchr as *const c_void, "ii>i") },
        // Exception data, type_info, purecall, terminate (8)
        Import { name: "__std_exception_copy", binding: Binding::Typed(vc_std_exception_copy as *const c_void, "ii>v") },
        Import { name: "__std_exception_destroy", binding: Binding::Typed(vc_std_exception_destroy as *const c_void, "i>v") },
        Import { name: "__std_type_info_compare", binding: Binding::Typed(vc_std_type_info_compare as *const c_void, "ii>w") },
        Import { name: "__std_terminate", binding: Binding::Typed(vc_std_terminate as *const c_void, ">v") },
        Import { name: "_purecall", binding: Binding::Typed(vc_purecall as *const c_void, ">v") },
        Import { name: "_set_purecall_handler", binding: Binding::Typed(vc_set_purecall_handler as *const c_void, "i>i") },
        Import { name: "__current_exception", binding: Binding::Typed(vc_current_exception as *const c_void, ">i") },
        Import { name: "__current_exception_context", binding: Binding::Typed(vc_current_exception_context as *const c_void, ">i") },
    ]
}
