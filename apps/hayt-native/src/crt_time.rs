//! Real macOS ARM64 implementations of `api-ms-win-crt-time-l1-1-0.dll`.
//!
//! Windows x64 ABI notes:
//! - `struct tm` is 9 × `i32` (36 bytes): identical field order to POSIX, no `tm_gmtoff`/`tm_zone`.
//! - `struct __timeb64` is `{ time: i64, millitm: u16, timezone: i16, dstflag: i16, _pad: u16 }`.
//! - `__time64_t` is `i64`.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::{c_char, c_int, c_long, c_void};
use std::sync::Mutex;

use hayt_rt::{Binding, Import};

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WinTm {
    tm_sec: i32,
    tm_min: i32,
    tm_hour: i32,
    tm_mday: i32,
    tm_mon: i32,
    tm_year: i32,
    tm_wday: i32,
    tm_yday: i32,
    tm_isdst: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WinTimeb64 {
    time: i64,
    millitm: u16,
    timezone: i16,
    dstflag: i16,
    _pad: u16,
}

/// macOS ARM64 POSIX `struct tm` (56 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PosixTm {
    tm_sec: c_int,
    tm_min: c_int,
    tm_hour: c_int,
    tm_mday: c_int,
    tm_mon: c_int,
    tm_year: c_int,
    tm_wday: c_int,
    tm_yday: c_int,
    tm_isdst: c_int,
    tm_gmtoff: c_long,
    tm_zone: *const c_char,
}

#[repr(C)]
struct Timeval {
    tv_sec: i64,
    tv_usec: i32,
}

#[repr(C)]
struct Timezone {
    tz_minuteswest: c_int,
    tz_dsttime: c_int,
}

unsafe extern "C" {
    fn time(tloc: *mut i64) -> i64;
    fn gmtime_r(timep: *const i64, result: *mut PosixTm) -> *mut PosixTm;
    fn localtime_r(timep: *const i64, result: *mut PosixTm) -> *mut PosixTm;
    fn timegm(tm: *mut PosixTm) -> i64;
    fn mktime(tm: *mut PosixTm) -> i64;
    fn gettimeofday(tv: *mut Timeval, tz: *mut Timezone) -> c_int;
    fn strftime(s: *mut c_char, max: usize, format: *const c_char, tm: *const PosixTm) -> usize;
}

fn posix_to_win(p: &PosixTm) -> WinTm {
    WinTm {
        tm_sec: p.tm_sec,
        tm_min: p.tm_min,
        tm_hour: p.tm_hour,
        tm_mday: p.tm_mday,
        tm_mon: p.tm_mon,
        tm_year: p.tm_year,
        tm_wday: p.tm_wday,
        tm_yday: p.tm_yday,
        tm_isdst: p.tm_isdst,
    }
}

fn win_to_posix(w: &WinTm) -> PosixTm {
    PosixTm {
        tm_sec: w.tm_sec,
        tm_min: w.tm_min,
        tm_hour: w.tm_hour,
        tm_mday: w.tm_mday,
        tm_mon: w.tm_mon,
        tm_year: w.tm_year,
        tm_wday: w.tm_wday,
        tm_yday: w.tm_yday,
        tm_isdst: w.tm_isdst,
        tm_gmtoff: 0,
        tm_zone: core::ptr::null(),
    }
}

static GMTIME_BUF: Mutex<WinTm> = Mutex::new(WinTm {
    tm_sec: 0, tm_min: 0, tm_hour: 0, tm_mday: 0,
    tm_mon: 0, tm_year: 0, tm_wday: 0, tm_yday: 0, tm_isdst: 0,
});

extern "C" fn crt_time64(out: *mut i64) -> i64 {
    unsafe { time(out) }
}

extern "C" fn crt_difftime64(t1: i64, t0: i64) -> f64 {
    (t1 - t0) as f64
}

extern "C" fn crt_ftime64(tb: *mut WinTimeb64) {
    if tb.is_null() {
        return;
    }
    let mut tv = Timeval { tv_sec: 0, tv_usec: 0 };
    let mut tz = Timezone { tz_minuteswest: 0, tz_dsttime: 0 };
    unsafe {
        gettimeofday(&mut tv, &mut tz);
        tb.write(WinTimeb64 {
            time: tv.tv_sec,
            millitm: (tv.tv_usec / 1000).clamp(0, 999) as u16,
            timezone: tz.tz_minuteswest as i16,
            dstflag: tz.tz_dsttime as i16,
            _pad: 0,
        });
    }
}

extern "C" fn crt_gmtime64_s(out: *mut WinTm, t: *const i64) -> i32 {
    if out.is_null() || t.is_null() {
        return 22;
    }
    let mut p = PosixTm::default();
    let res = unsafe { gmtime_r(t, &mut p) };
    if res.is_null() {
        return 22;
    }
    unsafe { out.write(posix_to_win(&p)) };
    0
}

extern "C" fn crt_gmtime64(t: *const i64) -> *mut WinTm {
    if t.is_null() {
        return core::ptr::null_mut();
    }
    let mut p = PosixTm::default();
    let res = unsafe { gmtime_r(t, &mut p) };
    if res.is_null() {
        return core::ptr::null_mut();
    }
    let mut g = GMTIME_BUF.lock().unwrap_or_else(|e| e.into_inner());
    *g = posix_to_win(&p);
    &mut *g as *mut WinTm
}

extern "C" fn crt_localtime64_s(out: *mut WinTm, t: *const i64) -> i32 {
    if out.is_null() || t.is_null() {
        return 22;
    }
    let mut p = PosixTm::default();
    let res = unsafe { localtime_r(t, &mut p) };
    if res.is_null() {
        return 22;
    }
    unsafe { out.write(posix_to_win(&p)) };
    0
}

extern "C" fn crt_mkgmtime64(tm: *mut WinTm) -> i64 {
    if tm.is_null() {
        return -1;
    }
    let mut p = win_to_posix(unsafe { &*tm });
    let t = unsafe { timegm(&mut p) };
    if t != -1 {
        unsafe { tm.write(posix_to_win(&p)) };
    }
    t
}

extern "C" fn crt_mktime64(tm: *mut WinTm) -> i64 {
    if tm.is_null() {
        return -1;
    }
    let mut p = win_to_posix(unsafe { &*tm });
    let t = unsafe { mktime(&mut p) };
    if t != -1 {
        unsafe { tm.write(posix_to_win(&p)) };
    }
    t
}

extern "C" fn crt_strftime(buf: *mut c_char, max: usize, fmt: *const c_char, tm: *const WinTm) -> usize {
    if buf.is_null() || fmt.is_null() || tm.is_null() || max == 0 {
        return 0;
    }
    let p = win_to_posix(unsafe { &*tm });
    unsafe { strftime(buf, max, fmt, &p) }
}

pub fn imports() -> Vec<Import> {
    vec![
        Import { name: "_difftime64", binding: Binding::Typed(crt_difftime64 as *const c_void, "ii>d") },
        Import { name: "_ftime64", binding: Binding::Typed(crt_ftime64 as *const c_void, "i>v") },
        Import { name: "_gmtime64", binding: Binding::Typed(crt_gmtime64 as *const c_void, "i>i") },
        Import { name: "_gmtime64_s", binding: Binding::Typed(crt_gmtime64_s as *const c_void, "ii>w") },
        Import { name: "_localtime64_s", binding: Binding::Typed(crt_localtime64_s as *const c_void, "ii>w") },
        Import { name: "_mkgmtime64", binding: Binding::Typed(crt_mkgmtime64 as *const c_void, "i>i") },
        Import { name: "_mktime64", binding: Binding::Typed(crt_mktime64 as *const c_void, "i>i") },
        Import { name: "_time64", binding: Binding::Typed(crt_time64 as *const c_void, "i>i") },
        Import { name: "strftime", binding: Binding::Typed(crt_strftime as *const c_void, "iiii>i") },
    ]
}
