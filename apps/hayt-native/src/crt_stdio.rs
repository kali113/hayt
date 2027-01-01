//! Real macOS ARM64 implementations of `api-ms-win-crt-stdio-l1-1-0.dll`
//! and `api-ms-win-crt-filesystem-l1-1-0.dll`.
//!
//! ABI notes:
//! - Windows `wchar_t` is 16-bit (`u16`).
//! - Windows x64 `va_list` is a contiguous array of 8-byte slots (each integer/pointer
//!   arg occupies 1 slot; floats/doubles are promoted to `f64` and occupy 1 slot).
//! - `_lock_file` / `_unlock_file` use a real POSIX recursive mutex via `flockfile`/`funlockfile`.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::{c_char, c_int, c_long, c_void};
use std::ffi::CString;
use std::sync::atomic::{AtomicI32, Ordering};

use hayt_rt::{Binding, Import};

const SEEK_SET: c_int = 0;

unsafe extern "C" {
    static __stdinp: *mut c_void;
    static __stdoutp: *mut c_void;
    static __stderrp: *mut c_void;

    fn fopen(path: *const c_char, mode: *const c_char) -> *mut c_void;
    fn fclose(stream: *mut c_void) -> c_int;
    fn fflush(stream: *mut c_void) -> c_int;
    fn fgetc(stream: *mut c_void) -> c_int;
    fn fputc(c: c_int, stream: *mut c_void) -> c_int;
    fn ungetc(c: c_int, stream: *mut c_void) -> c_int;
    fn fread(ptr: *mut c_void, size: usize, nmemb: usize, stream: *mut c_void) -> usize;
    fn fwrite(ptr: *const c_void, size: usize, nmemb: usize, stream: *mut c_void) -> usize;
    fn fseek(stream: *mut c_void, offset: c_long, whence: c_int) -> c_int;
    fn ftell(stream: *mut c_void) -> c_long;
    fn rewind(stream: *mut c_void);
    fn setvbuf(stream: *mut c_void, buf: *mut c_char, mode: c_int, size: usize) -> c_int;
    fn flockfile(stream: *mut c_void);
    fn funlockfile(stream: *mut c_void);
    fn remove(path: *const c_char) -> c_int;
}

static COMMODE: AtomicI32 = AtomicI32::new(0);
static FMODE: AtomicI32 = AtomicI32::new(0x4000); // _O_TEXT

extern "C" fn crt_p_commode() -> *mut i32 { COMMODE.as_ptr() }
extern "C" fn crt_set_fmode(mode: i32) -> i32 { FMODE.store(mode, Ordering::Relaxed); 0 }

extern "C" fn crt_acrt_iob_func(idx: u32) -> *mut c_void {
    unsafe {
        match idx {
            0 => __stdinp,
            1 => __stdoutp,
            2 => __stderrp,
            _ => core::ptr::null_mut(),
        }
    }
}

unsafe fn read_cstr(p: *const u8) -> String {
    if p.is_null() {
        return String::new();
    }
    let mut bytes = Vec::new();
    let mut i = 0usize;
    loop {
        let b = unsafe { *p.add(i) };
        if b == 0 {
            break;
        }
        bytes.push(b);
        i += 1;
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

unsafe fn read_wcstr(p: *const u16) -> String {
    if p.is_null() {
        return String::new();
    }
    let mut units = Vec::new();
    let mut i = 0usize;
    loop {
        let u = unsafe { *p.add(i) };
        if u == 0 {
            break;
        }
        units.push(u);
        i += 1;
    }
    String::from_utf16_lossy(&units)
}

fn normalize_path(raw: &str) -> String {
    crate::win32_core::norm_path(raw).to_string_lossy().into_owned()
}

extern "C" fn crt_fopen(path: *const u8, mode: *const u8) -> *mut c_void {
    if path.is_null() || mode.is_null() {
        return core::ptr::null_mut();
    }
    let p = normalize_path(&unsafe { read_cstr(path) });
    let m = unsafe { read_cstr(mode) }.replace('b', "");
    let Ok(cp) = CString::new(p) else { return core::ptr::null_mut() };
    let Ok(cm) = CString::new(m) else { return core::ptr::null_mut() };
    unsafe { fopen(cp.as_ptr(), cm.as_ptr()) }
}

extern "C" fn crt_wfopen(path: *const u16, mode: *const u16) -> *mut c_void {
    if path.is_null() || mode.is_null() {
        return core::ptr::null_mut();
    }
    let p = normalize_path(&unsafe { read_wcstr(path) });
    let m = unsafe { read_wcstr(mode) }.replace('b', "");
    let Ok(cp) = CString::new(p) else { return core::ptr::null_mut() };
    let Ok(cm) = CString::new(m) else { return core::ptr::null_mut() };
    unsafe { fopen(cp.as_ptr(), cm.as_ptr()) }
}

extern "C" fn crt_fclose(f: *mut c_void) -> i32 {
    if f.is_null() { return -1; }
    unsafe { fclose(f) }
}
extern "C" fn crt_fflush(f: *mut c_void) -> i32 { unsafe { fflush(f) } }
extern "C" fn crt_fgetc(f: *mut c_void) -> i32 { unsafe { fgetc(f) } }
extern "C" fn crt_fputc(c: i32, f: *mut c_void) -> i32 { unsafe { fputc(c, f) } }
extern "C" fn crt_ungetc(c: i32, f: *mut c_void) -> i32 { unsafe { ungetc(c, f) } }
extern "C" fn crt_fread(buf: *mut c_void, sz: usize, n: usize, f: *mut c_void) -> usize {
    unsafe { fread(buf, sz, n, f) }
}
extern "C" fn crt_fwrite(buf: *const c_void, sz: usize, n: usize, f: *mut c_void) -> usize {
    unsafe { fwrite(buf, sz, n, f) }
}
extern "C" fn crt_fseek(f: *mut c_void, off: i32, origin: i32) -> i32 {
    unsafe { fseek(f, c_long::from(off), origin) }
}
extern "C" fn crt_fseeki64(f: *mut c_void, off: i64, origin: i32) -> i32 {
    unsafe { fseek(f, off as c_long, origin) }
}
extern "C" fn crt_ftell(f: *mut c_void) -> i32 {
    unsafe { ftell(f) as i32 }
}
extern "C" fn crt_fgetpos(f: *mut c_void, pos: *mut i64) -> i32 {
    if f.is_null() || pos.is_null() { return -1; }
    let p = unsafe { ftell(f) };
    if p < 0 { return -1; }
    unsafe { pos.write(p as i64) };
    0
}
extern "C" fn crt_fsetpos(f: *mut c_void, pos: *const i64) -> i32 {
    if f.is_null() || pos.is_null() { return -1; }
    unsafe { fseek(f, (*pos) as c_long, SEEK_SET) }
}
extern "C" fn crt_rewind(f: *mut c_void) { unsafe { rewind(f) } }
extern "C" fn crt_setvbuf(f: *mut c_void, buf: *mut c_char, mode: i32, sz: usize) -> i32 {
    unsafe { setvbuf(f, buf, mode, sz) }
}
extern "C" fn crt_lock_file(f: *mut c_void) {
    if !f.is_null() { unsafe { flockfile(f) } }
}
extern "C" fn crt_unlock_file(f: *mut c_void) {
    if !f.is_null() { unsafe { funlockfile(f) } }
}

extern "C" fn crt_get_stream_buffer_pointers(
    _f: *mut c_void,
    base: *mut *mut c_char,
    ptr: *mut *mut c_char,
    cnt: *mut i32,
) -> i32 {
    if !base.is_null() { unsafe { base.write(core::ptr::null_mut()) }; }
    if !ptr.is_null() { unsafe { ptr.write(core::ptr::null_mut()) }; }
    if !cnt.is_null() { unsafe { cnt.write(0) }; }
    0
}

extern "C" fn crt_remove(path: *const u8) -> i32 {
    if path.is_null() { return -1; }
    let p = normalize_path(&unsafe { read_cstr(path) });
    let Ok(cp) = CString::new(p) else { return -1 };
    unsafe { remove(cp.as_ptr()) }
}

/// MSVC x64 `struct __stat64` (56 bytes).
#[repr(C)]
#[derive(Default)]
struct WinStat64 {
    st_dev: u32,
    st_ino: u16,
    st_mode: u16,
    st_nlink: i16,
    st_uid: i16,
    st_gid: i16,
    _pad0: u16,
    st_rdev: u32,
    _pad1: u32,
    st_size: i64,
    st_atime: i64,
    st_mtime: i64,
    st_ctime: i64,
}

extern "C" fn crt_wstat64(path: *const u16, out: *mut WinStat64) -> i32 {
    use std::os::unix::fs::MetadataExt;
    if path.is_null() || out.is_null() {
        return -1;
    }
    let p = normalize_path(&unsafe { read_wcstr(path) });
    let Ok(meta) = std::fs::metadata(&p) else {
        return -1;
    };
    let mut mode = 0u16;
    if meta.is_dir() {
        mode |= 0o040000; // _S_IFDIR
    } else if meta.is_file() {
        mode |= 0o100000; // _S_IFREG
    }
    if meta.mode() & 0o444 != 0 { mode |= 0o444; }
    if meta.mode() & 0o222 != 0 { mode |= 0o222; }
    let st = WinStat64 {
        st_dev: meta.dev() as u32,
        st_ino: meta.ino() as u16,
        st_mode: mode,
        st_nlink: meta.nlink() as i16,
        st_uid: 0,
        st_gid: 0,
        _pad0: 0,
        st_rdev: meta.rdev() as u32,
        _pad1: 0,
        st_size: meta.len() as i64,
        st_atime: meta.atime(),
        st_mtime: meta.mtime(),
        st_ctime: meta.ctime(),
    };
    unsafe { out.write(st) };
    0
}

// ============================================================================
// Windows va_list printf formatter
// ============================================================================

struct WinVa {
    ptr: *const u64,
}

impl WinVa {
    unsafe fn next_u64(&mut self) -> u64 {
        if self.ptr.is_null() {
            return 0;
        }
        let v = unsafe { *self.ptr };
        self.ptr = unsafe { self.ptr.add(1) };
        v
    }
    unsafe fn next_f64(&mut self) -> f64 {
        f64::from_bits(unsafe { self.next_u64() })
    }
}

fn format_win_printf(fmt: &str, va_ptr: *const u64, wide_fmt: bool) -> String {
    let mut va = WinVa { ptr: va_ptr };
    let chars: Vec<char> = fmt.chars().collect();
    let mut i = 0usize;
    let mut out = String::new();
    while i < chars.len() {
        if chars[i] != '%' {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        i += 1;
        if i < chars.len() && chars[i] == '%' {
            out.push('%');
            i += 1;
            continue;
        }
        // Flags
        let mut left = false;
        let mut plus = false;
        let mut space = false;
        let mut alt = false;
        let mut zero = false;
        while i < chars.len() {
            match chars[i] {
                '-' => left = true,
                '+' => plus = true,
                ' ' => space = true,
                '#' => alt = true,
                '0' => zero = true,
                _ => break,
            }
            i += 1;
        }
        // Width
        let mut width: Option<usize> = None;
        if i < chars.len() && chars[i] == '*' {
            let w = unsafe { va.next_u64() } as i32;
            if w < 0 {
                left = true;
                width = Some((-w) as usize);
            } else {
                width = Some(w as usize);
            }
            i += 1;
        } else {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            if i > start {
                width = chars[start..i].iter().collect::<String>().parse().ok();
            }
        }
        // Precision
        let mut prec: Option<usize> = None;
        if i < chars.len() && chars[i] == '.' {
            i += 1;
            if i < chars.len() && chars[i] == '*' {
                let p = unsafe { va.next_u64() } as i32;
                prec = if p >= 0 { Some(p as usize) } else { None };
                i += 1;
            } else {
                let start = i;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                if i > start {
                    prec = chars[start..i].iter().collect::<String>().parse().ok();
                } else {
                    prec = Some(0);
                }
            }
        }
        // Length modifier
        let mut is_64 = false;
        let mut is_short = false;
        let mut is_char = false;
        let mut is_long = false;
        if i < chars.len() {
            match chars[i] {
                'h' => {
                    if i + 1 < chars.len() && chars[i + 1] == 'h' {
                        is_char = true;
                        i += 2;
                    } else {
                        is_short = true;
                        i += 1;
                    }
                }
                'l' => {
                    if i + 1 < chars.len() && chars[i + 1] == 'l' {
                        is_64 = true;
                        i += 2;
                    } else {
                        is_long = true;
                        i += 1;
                    }
                }
                'z' | 't' | 'j' => {
                    is_64 = true;
                    i += 1;
                }
                'I' => {
                    i += 1;
                    if i + 1 < chars.len() && chars[i] == '6' && chars[i + 1] == '4' {
                        is_64 = true;
                        i += 2;
                    } else if i + 1 < chars.len() && chars[i] == '3' && chars[i + 1] == '2' {
                        i += 2;
                    } else {
                        is_64 = true;
                    }
                }
                _ => {}
            }
        }
        if i >= chars.len() {
            break;
        }
        let spec = chars[i];
        i += 1;

        let mut prefix = String::new();
        let body = match spec {
            'd' | 'i' => {
                let v = unsafe { va.next_u64() };
                let sv: i64 = if is_64 {
                    v as i64
                } else if is_char {
                    (v as i8) as i64
                } else if is_short {
                    (v as i16) as i64
                } else {
                    (v as i32) as i64
                };
                if sv < 0 {
                    prefix.push('-');
                    sv.unsigned_abs().to_string()
                } else {
                    if plus { prefix.push('+'); } else if space { prefix.push(' '); }
                    sv.to_string()
                }
            }
            'u' => {
                let v = unsafe { va.next_u64() };
                let uv: u64 = if is_64 {
                    v
                } else if is_char {
                    u64::from(v as u8)
                } else if is_short {
                    u64::from(v as u16)
                } else {
                    u64::from(v as u32)
                };
                uv.to_string()
            }
            'x' | 'X' => {
                let v = unsafe { va.next_u64() };
                let uv: u64 = if is_64 { v } else { u64::from(v as u32) };
                if alt && uv != 0 {
                    prefix.push_str(if spec == 'X' { "0X" } else { "0x" });
                }
                if spec == 'X' { format!("{uv:X}") } else { format!("{uv:x}") }
            }
            'o' => {
                let v = unsafe { va.next_u64() };
                let uv: u64 = if is_64 { v } else { u64::from(v as u32) };
                if alt && uv != 0 { prefix.push('0'); }
                format!("{uv:o}")
            }
            'p' => {
                let v = unsafe { va.next_u64() };
                format!("{v:016X}")
            }
            'c' => {
                let v = unsafe { va.next_u64() } as u32;
                char::from_u32(v).unwrap_or('?').to_string()
            }
            'C' => {
                let v = unsafe { va.next_u64() } as u16;
                char::from_u32(u32::from(v)).unwrap_or('?').to_string()
            }
            's' | 'S' => {
                let p = unsafe { va.next_u64() };
                let use_wide = match (spec, wide_fmt, is_long, is_short) {
                    ('S', true, _, _) => false,
                    ('S', false, _, _) => true,
                    ('s', true, _, true) => false,
                    ('s', true, _, false) => true,
                    ('s', false, true, _) => true,
                    _ => false,
                };
                let mut s = if p == 0 {
                    "(null)".to_string()
                } else if use_wide {
                    unsafe { read_wcstr(p as *const u16) }
                } else {
                    unsafe { read_cstr(p as *const u8) }
                };
                if let Some(max) = prec {
                    s = s.chars().take(max).collect();
                }
                s
            }
            'f' | 'F' => {
                let val = unsafe { va.next_f64() };
                let p = prec.unwrap_or(6);
                let s = format!("{val:.p$}");
                if let Some(rest) = s.strip_prefix('-') {
                    prefix.push('-');
                    rest.to_string()
                } else {
                    if plus { prefix.push('+'); } else if space { prefix.push(' '); }
                    s
                }
            }
            'e' | 'E' => {
                let val = unsafe { va.next_f64() };
                let p = prec.unwrap_or(6);
                let s = if spec == 'E' { format!("{val:.p$E}") } else { format!("{val:.p$e}") };
                if let Some(rest) = s.strip_prefix('-') {
                    prefix.push('-');
                    rest.to_string()
                } else {
                    if plus { prefix.push('+'); } else if space { prefix.push(' '); }
                    s
                }
            }
            'g' | 'G' => {
                let val = unsafe { va.next_f64() };
                let s = format!("{val}");
                if let Some(rest) = s.strip_prefix('-') {
                    prefix.push('-');
                    rest.to_string()
                } else {
                    if plus { prefix.push('+'); } else if space { prefix.push(' '); }
                    s
                }
            }
            other => format!("%{other}"),
        };

        let total = prefix.len() + body.len();
        let pad = width.unwrap_or(0).saturating_sub(total);
        if left {
            out.push_str(&prefix);
            out.push_str(&body);
            for _ in 0..pad { out.push(' '); }
        } else if zero && !matches!(spec, 's' | 'S' | 'c' | 'C') {
            out.push_str(&prefix);
            for _ in 0..pad { out.push('0'); }
            out.push_str(&body);
        } else {
            for _ in 0..pad { out.push(' '); }
            out.push_str(&prefix);
            out.push_str(&body);
        }
    }
    out
}

extern "C" fn crt_stdio_common_vsprintf(
    _opts: u64,
    buf: *mut u8,
    buf_count: usize,
    fmt: *const u8,
    _locale: *const c_void,
    va: *const u64,
) -> i32 {
    if fmt.is_null() { return -1; }
    let s = format_win_printf(&unsafe { read_cstr(fmt) }, va, false);
    let bytes = s.as_bytes();
    if !buf.is_null() && buf_count > 0 {
        let n = bytes.len().min(buf_count - 1);
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), buf, n);
            buf.add(n).write(0);
        }
    }
    bytes.len() as i32
}

extern "C" fn crt_stdio_common_vsprintf_s(
    opts: u64,
    buf: *mut u8,
    buf_count: usize,
    fmt: *const u8,
    locale: *const c_void,
    va: *const u64,
) -> i32 {
    if buf.is_null() || buf_count == 0 || fmt.is_null() { return -1; }
    crt_stdio_common_vsprintf(opts, buf, buf_count, fmt, locale, va)
}

extern "C" fn crt_stdio_common_vfprintf(
    _opts: u64,
    stream: *mut c_void,
    fmt: *const u8,
    _locale: *const c_void,
    va: *const u64,
) -> i32 {
    if stream.is_null() || fmt.is_null() { return -1; }
    let s = format_win_printf(&unsafe { read_cstr(fmt) }, va, false);
    let bytes = s.as_bytes();
    let written = unsafe { fwrite(bytes.as_ptr().cast(), 1, bytes.len(), stream) };
    written as i32
}

extern "C" fn crt_stdio_common_vswprintf(
    _opts: u64,
    buf: *mut u16,
    buf_count: usize,
    fmt: *const u16,
    _locale: *const c_void,
    va: *const u64,
) -> i32 {
    if fmt.is_null() { return -1; }
    let s = format_win_printf(&unsafe { read_wcstr(fmt) }, va, true);
    let units: Vec<u16> = s.encode_utf16().collect();
    if !buf.is_null() && buf_count > 0 {
        let n = units.len().min(buf_count - 1);
        unsafe {
            core::ptr::copy_nonoverlapping(units.as_ptr(), buf, n);
            buf.add(n).write(0);
        }
    }
    units.len() as i32
}

extern "C" fn crt_stdio_common_vswprintf_s(
    opts: u64,
    buf: *mut u16,
    buf_count: usize,
    fmt: *const u16,
    locale: *const c_void,
    va: *const u64,
) -> i32 {
    if buf.is_null() || buf_count == 0 || fmt.is_null() { return -1; }
    crt_stdio_common_vswprintf(opts, buf, buf_count, fmt, locale, va)
}

extern "C" fn crt_stdio_common_vsnwprintf_s(
    opts: u64,
    buf: *mut u16,
    buf_count: usize,
    _max_count: usize,
    fmt: *const u16,
    locale: *const c_void,
    va: *const u64,
) -> i32 {
    if buf.is_null() || buf_count == 0 || fmt.is_null() { return -1; }
    crt_stdio_common_vswprintf(opts, buf, buf_count, fmt, locale, va)
}

extern "C" fn crt_stdio_common_vfwprintf(
    _opts: u64,
    stream: *mut c_void,
    fmt: *const u16,
    _locale: *const c_void,
    va: *const u64,
) -> i32 {
    if stream.is_null() || fmt.is_null() { return -1; }
    let s = format_win_printf(&unsafe { read_wcstr(fmt) }, va, true);
    let bytes = s.as_bytes();
    unsafe { fwrite(bytes.as_ptr().cast(), 1, bytes.len(), stream) as i32 }
}

// ============================================================================
// Minimal real vsscanf / vswscanf for common `%d`, `%i`, `%u`, `%x`, `%f`, `%s`, `%c`
// ============================================================================

fn scan_win(input: &str, fmt: &str, va_ptr: *const u64, wide: bool) -> i32 {
    let mut va = WinVa { ptr: va_ptr };
    let inp: Vec<char> = input.chars().collect();
    let fch: Vec<char> = fmt.chars().collect();
    let (mut ii, mut fi, mut matched) = (0usize, 0usize, 0i32);

    while fi < fch.len() {
        if fch[fi].is_ascii_whitespace() {
            while fi < fch.len() && fch[fi].is_ascii_whitespace() { fi += 1; }
            while ii < inp.len() && inp[ii].is_ascii_whitespace() { ii += 1; }
            continue;
        }
        if fch[fi] != '%' {
            if ii >= inp.len() || inp[ii] != fch[fi] { break; }
            ii += 1;
            fi += 1;
            continue;
        }
        fi += 1;
        if fi < fch.len() && fch[fi] == '%' {
            if ii >= inp.len() || inp[ii] != '%' { break; }
            ii += 1;
            fi += 1;
            continue;
        }
        let suppress = if fi < fch.len() && fch[fi] == '*' { fi += 1; true } else { false };
        let wstart = fi;
        while fi < fch.len() && fch[fi].is_ascii_digit() { fi += 1; }
        let width: Option<usize> = if fi > wstart {
            fch[wstart..fi].iter().collect::<String>().parse().ok()
        } else {
            None
        };
        let mut is_64 = false;
        if fi < fch.len() && fch[fi] == 'l' {
            fi += 1;
            if fi < fch.len() && fch[fi] == 'l' { is_64 = true; fi += 1; }
        } else if fi < fch.len() && fch[fi] == 'h' {
            fi += 1;
            if fi < fch.len() && fch[fi] == 'h' { fi += 1; }
        }
        if fi >= fch.len() { break; }
        let spec = fch[fi];
        fi += 1;

        if spec != 'c' {
            while ii < inp.len() && inp[ii].is_ascii_whitespace() { ii += 1; }
        }
        if ii >= inp.len() {
            return if matched == 0 { -1 } else { matched };
        }
        let max_len = width.unwrap_or(usize::MAX);
        match spec {
            'd' | 'i' | 'u' | 'x' | 'X' => {
                let start = ii;
                let mut taken = 0usize;
                if taken < max_len && ii < inp.len() && (inp[ii] == '-' || inp[ii] == '+') {
                    ii += 1; taken += 1;
                }
                let mut radix = if spec == 'x' || spec == 'X' { 16 } else { 10 };
                if (spec == 'i' || spec == 'x' || spec == 'X')
                    && taken + 1 < max_len
                    && ii + 1 < inp.len()
                    && inp[ii] == '0'
                    && (inp[ii + 1] == 'x' || inp[ii + 1] == 'X')
                {
                    radix = 16;
                    ii += 2;
                    taken += 2;
                }
                let dstart = ii;
                while taken < max_len && ii < inp.len() && inp[ii].is_digit(radix) {
                    ii += 1; taken += 1;
                }
                if ii == dstart { break; }
                let tok: String = inp[start..ii].iter().collect();
                let clean = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")).unwrap_or(&tok);
                if !suppress {
                    let dst = unsafe { va.next_u64() };
                    if spec == 'd' || spec == 'i' {
                        let Ok(v) = i64::from_str_radix(clean, radix) else { break; };
                        if is_64 { unsafe { (dst as *mut i64).write(v) }; }
                        else { unsafe { (dst as *mut i32).write(v as i32) }; }
                    } else {
                        let Ok(v) = u64::from_str_radix(clean, radix) else { break; };
                        if is_64 { unsafe { (dst as *mut u64).write(v) }; }
                        else { unsafe { (dst as *mut u32).write(v as u32) }; }
                    }
                    matched += 1;
                }
            }
            'f' | 'e' | 'g' => {
                let start = ii;
                let mut taken = 0usize;
                while taken < max_len && ii < inp.len() && matches!(inp[ii], '0'..='9' | '+' | '-' | '.' | 'e' | 'E') {
                    ii += 1; taken += 1;
                }
                if ii == start { break; }
                let tok: String = inp[start..ii].iter().collect();
                let Ok(v) = tok.parse::<f64>() else { break; };
                if !suppress {
                    let dst = unsafe { va.next_u64() };
                    if is_64 { unsafe { (dst as *mut f64).write(v) }; }
                    else { unsafe { (dst as *mut f32).write(v as f32) }; }
                    matched += 1;
                }
            }
            's' => {
                let start = ii;
                let mut taken = 0usize;
                while taken < max_len && ii < inp.len() && !inp[ii].is_ascii_whitespace() {
                    ii += 1; taken += 1;
                }
                if ii == start { break; }
                if !suppress {
                    let dst = unsafe { va.next_u64() };
                    let s: String = inp[start..ii].iter().collect();
                    if wide {
                        let units: Vec<u16> = s.encode_utf16().collect();
                        let out = dst as *mut u16;
                        unsafe {
                            core::ptr::copy_nonoverlapping(units.as_ptr(), out, units.len());
                            out.add(units.len()).write(0);
                        }
                    } else {
                        let bytes = s.as_bytes();
                        let out = dst as *mut u8;
                        unsafe {
                            core::ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len());
                            out.add(bytes.len()).write(0);
                        }
                    }
                    matched += 1;
                }
            }
            'c' => {
                let c = inp[ii];
                ii += 1;
                if !suppress {
                    let dst = unsafe { va.next_u64() };
                    if wide { unsafe { (dst as *mut u16).write(c as u16) }; }
                    else { unsafe { (dst as *mut u8).write(c as u8) }; }
                    matched += 1;
                }
            }
            _ => break,
        }
    }
    matched
}

extern "C" fn crt_stdio_common_vsscanf(
    _opts: u64,
    buf: *const u8,
    buf_count: usize,
    fmt: *const u8,
    _locale: *const c_void,
    va: *const u64,
) -> i32 {
    if buf.is_null() || fmt.is_null() { return -1; }
    let full = unsafe { read_cstr(buf) };
    let input = if buf_count == usize::MAX || buf_count >= full.len() {
        &full
    } else {
        &full[..buf_count]
    };
    scan_win(input, &unsafe { read_cstr(fmt) }, va, false)
}

extern "C" fn crt_stdio_common_vswscanf(
    _opts: u64,
    buf: *const u16,
    buf_count: usize,
    fmt: *const u16,
    _locale: *const c_void,
    va: *const u64,
) -> i32 {
    if buf.is_null() || fmt.is_null() { return -1; }
    let input = if buf_count == usize::MAX {
        unsafe { read_wcstr(buf) }
    } else {
        let mut units = Vec::with_capacity(buf_count.min(4096));
        for k in 0..buf_count {
            let u = unsafe { *buf.add(k) };
            if u == 0 { break; }
            units.push(u);
        }
        String::from_utf16_lossy(&units)
    };
    scan_win(&input, &unsafe { read_wcstr(fmt) }, va, true)
}

pub fn imports() -> Vec<Import> {
    vec![
        // stdio (29)
        Import { name: "__acrt_iob_func", binding: Binding::Typed(crt_acrt_iob_func as *const c_void, "i>i") },
        Import { name: "__p__commode", binding: Binding::Typed(crt_p_commode as *const c_void, ">i") },
        Import { name: "__stdio_common_vfprintf", binding: Binding::Typed(crt_stdio_common_vfprintf as *const c_void, "iiiii>w") },
        Import { name: "__stdio_common_vfwprintf", binding: Binding::Typed(crt_stdio_common_vfwprintf as *const c_void, "iiiii>w") },
        Import { name: "__stdio_common_vsnwprintf_s", binding: Binding::Typed(crt_stdio_common_vsnwprintf_s as *const c_void, "iiiiiii>w") },
        Import { name: "__stdio_common_vsprintf", binding: Binding::Typed(crt_stdio_common_vsprintf as *const c_void, "iiiiii>w") },
        Import { name: "__stdio_common_vsprintf_s", binding: Binding::Typed(crt_stdio_common_vsprintf_s as *const c_void, "iiiiii>w") },
        Import { name: "__stdio_common_vsscanf", binding: Binding::Typed(crt_stdio_common_vsscanf as *const c_void, "iiiiii>w") },
        Import { name: "__stdio_common_vswprintf", binding: Binding::Typed(crt_stdio_common_vswprintf as *const c_void, "iiiiii>w") },
        Import { name: "__stdio_common_vswprintf_s", binding: Binding::Typed(crt_stdio_common_vswprintf_s as *const c_void, "iiiiii>w") },
        Import { name: "__stdio_common_vswscanf", binding: Binding::Typed(crt_stdio_common_vswscanf as *const c_void, "iiiiii>w") },
        Import { name: "_fseeki64", binding: Binding::Typed(crt_fseeki64 as *const c_void, "iii>w") },
        Import { name: "_get_stream_buffer_pointers", binding: Binding::Typed(crt_get_stream_buffer_pointers as *const c_void, "iiii>w") },
        Import { name: "_set_fmode", binding: Binding::Typed(crt_set_fmode as *const c_void, "i>w") },
        Import { name: "_wfopen", binding: Binding::Typed(crt_wfopen as *const c_void, "ii>i") },
        Import { name: "fclose", binding: Binding::Typed(crt_fclose as *const c_void, "i>w") },
        Import { name: "fflush", binding: Binding::Typed(crt_fflush as *const c_void, "i>w") },
        Import { name: "fgetc", binding: Binding::Typed(crt_fgetc as *const c_void, "i>w") },
        Import { name: "fgetpos", binding: Binding::Typed(crt_fgetpos as *const c_void, "ii>w") },
        Import { name: "fopen", binding: Binding::Typed(crt_fopen as *const c_void, "ii>i") },
        Import { name: "fputc", binding: Binding::Typed(crt_fputc as *const c_void, "ii>w") },
        Import { name: "fread", binding: Binding::Typed(crt_fread as *const c_void, "iiii>i") },
        Import { name: "fseek", binding: Binding::Typed(crt_fseek as *const c_void, "iii>w") },
        Import { name: "fsetpos", binding: Binding::Typed(crt_fsetpos as *const c_void, "ii>w") },
        Import { name: "ftell", binding: Binding::Typed(crt_ftell as *const c_void, "i>w") },
        Import { name: "fwrite", binding: Binding::Typed(crt_fwrite as *const c_void, "iiii>i") },
        Import { name: "rewind", binding: Binding::Typed(crt_rewind as *const c_void, "i>v") },
        Import { name: "setvbuf", binding: Binding::Typed(crt_setvbuf as *const c_void, "iiii>w") },
        Import { name: "ungetc", binding: Binding::Typed(crt_ungetc as *const c_void, "ii>w") },
        // filesystem (4)
        Import { name: "_lock_file", binding: Binding::Typed(crt_lock_file as *const c_void, "i>v") },
        Import { name: "_unlock_file", binding: Binding::Typed(crt_unlock_file as *const c_void, "i>v") },
        Import { name: "_wstat64", binding: Binding::Typed(crt_wstat64 as *const c_void, "ii>w") },
        Import { name: "remove", binding: Binding::Typed(crt_remove as *const c_void, "i>w") },
    ]
}
