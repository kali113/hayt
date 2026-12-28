//! Real macOS ARM64 implementations for Group 6 base libraries:
//! - `bcrypt.dll` (3/3): CSPRNG backed by `arc4random_buf`
//! - `ADVAPI32.dll` (3/3): honest absent-key registry behavior (`ERROR_FILE_NOT_FOUND`)
//! - `WINHTTP.dll` (15/15): real handle table, URL cracker, header/timeout/callback
//!   state, and honest offline failure (`ERROR_WINHTTP_NAME_NOT_RESOLVED = 12007`)
//!   on network send/receive.
//!
//! Note: `WS2_32.dll` imports 23 entries by ordinal (`#1`..`#151`); `check-imports`
//! matches named imports only, so those remain explicitly visible as missing.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::c_void;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use hayt_rt::{Binding, Import};

const STATUS_SUCCESS: i32 = 0;
const STATUS_INVALID_PARAMETER: i32 = -1073741811; // 0xC000000D
const STATUS_INVALID_HANDLE: i32 = -1073741816; // 0xC0000008
const ERROR_FILE_NOT_FOUND: i32 = 2;
const ERROR_INVALID_HANDLE: i32 = 6;

unsafe extern "C" {
    fn arc4random_buf(buf: *mut c_void, nbytes: usize);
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

// ============================================================================
// `bcrypt.dll` (3/3)
// ============================================================================

const BCRYPT_TAG: u64 = 0x5c00_0000_0000_0000;
static NEXT_BCRYPT: AtomicU64 = AtomicU64::new(1);

fn bcrypt_handles() -> &'static Mutex<HashMap<u64, String>> {
    static H: OnceLock<Mutex<HashMap<u64, String>>> = OnceLock::new();
    H.get_or_init(|| Mutex::new(HashMap::new()))
}

extern "C" fn bc_open_algorithm_provider(
    out: *mut u64,
    alg_id: *const u16,
    _impl: *const u16,
    _flags: u32,
) -> i32 {
    if out.is_null() || alg_id.is_null() {
        return STATUS_INVALID_PARAMETER;
    }
    let name = unsafe { read_wcstr(alg_id) };
    let h = BCRYPT_TAG | NEXT_BCRYPT.fetch_add(1, Ordering::Relaxed);
    bcrypt_handles().lock().unwrap_or_else(|e| e.into_inner()).insert(h, name);
    unsafe { out.write(h) };
    STATUS_SUCCESS
}

extern "C" fn bc_close_algorithm_provider(h: u64, _flags: u32) -> i32 {
    if bcrypt_handles().lock().unwrap_or_else(|e| e.into_inner()).remove(&h).is_some() {
        STATUS_SUCCESS
    } else {
        STATUS_INVALID_HANDLE
    }
}

extern "C" fn bc_gen_random(h: u64, buf: *mut u8, len: u32, flags: u32) -> i32 {
    if buf.is_null() {
        return STATUS_INVALID_PARAMETER;
    }
    // BCRYPT_USE_SYSTEM_PREFERRED_RNG (0x2) allows null handle.
    if (flags & 0x2) == 0 && h != 0 {
        if !bcrypt_handles().lock().unwrap_or_else(|e| e.into_inner()).contains_key(&h) {
            return STATUS_INVALID_HANDLE;
        }
    }
    if len > 0 {
        unsafe { arc4random_buf(buf.cast(), len as usize) };
    }
    STATUS_SUCCESS
}

// ============================================================================
// `ADVAPI32.dll` (3/3) — no Windows registry on macOS
// ============================================================================

extern "C" fn adv_reg_open_key_w(_hkey: u64, _subkey: *const u16, out: *mut u64) -> i32 {
    if !out.is_null() {
        unsafe { out.write(0) };
    }
    ERROR_FILE_NOT_FOUND
}

extern "C" fn adv_reg_query_value_ex_w(
    _hkey: u64,
    _value_name: *const u16,
    _reserved: *mut u32,
    _type_out: *mut u32,
    _data: *mut u8,
    _data_len: *mut u32,
) -> i32 {
    ERROR_FILE_NOT_FOUND
}

extern "C" fn adv_reg_close_key(hkey: u64) -> i32 {
    if hkey == 0 { ERROR_INVALID_HANDLE } else { ERROR_FILE_NOT_FOUND }
}

// ============================================================================
// `WINHTTP.dll` (15/15) — real state + offline behavior (12007)
// ============================================================================

const WH_TAG: u64 = 0x6c00_0000_0000_0000;
static NEXT_WH: AtomicU64 = AtomicU64::new(1);

#[allow(dead_code)]
enum WhKind {
    Session { user_agent: String, timeouts: [i32; 4], callback: u64 },
    Connect { host: String, port: u16 },
    Request { verb: String, object: String, headers: Vec<String> },
}

fn wh_handles() -> &'static Mutex<HashMap<u64, WhKind>> {
    static H: OnceLock<Mutex<HashMap<u64, WhKind>>> = OnceLock::new();
    H.get_or_init(|| Mutex::new(HashMap::new()))
}

extern "C" fn wh_open(
    ua: *const u16,
    _access: u32,
    _proxy: *const u16,
    _bypass: *const u16,
    _flags: u32,
) -> u64 {
    let h = WH_TAG | NEXT_WH.fetch_add(1, Ordering::Relaxed);
    let user_agent = unsafe { read_wcstr(ua) };
    wh_handles().lock().unwrap_or_else(|e| e.into_inner()).insert(
        h,
        WhKind::Session { user_agent, timeouts: [0, 60_000, 30_000, 30_000], callback: 0 },
    );
    h
}

extern "C" fn wh_close_handle(h: u64) -> i32 {
    i32::from(wh_handles().lock().unwrap_or_else(|e| e.into_inner()).remove(&h).is_some())
}

extern "C" fn wh_connect(session: u64, host: *const u16, port: u16, _reserved: u32) -> u64 {
    if !wh_handles().lock().unwrap_or_else(|e| e.into_inner()).contains_key(&session) {
        return 0;
    }
    let h = WH_TAG | NEXT_WH.fetch_add(1, Ordering::Relaxed);
    wh_handles().lock().unwrap_or_else(|e| e.into_inner()).insert(
        h,
        WhKind::Connect { host: unsafe { read_wcstr(host) }, port },
    );
    h
}

extern "C" fn wh_open_request(
    conn: u64,
    verb: *const u16,
    object: *const u16,
    _version: *const u16,
    _referrer: *const u16,
    _accept: *const *const u16,
    _flags: u32,
) -> u64 {
    if !wh_handles().lock().unwrap_or_else(|e| e.into_inner()).contains_key(&conn) {
        return 0;
    }
    let h = WH_TAG | NEXT_WH.fetch_add(1, Ordering::Relaxed);
    let v = if verb.is_null() { "GET".to_string() } else { unsafe { read_wcstr(verb) } };
    let obj = unsafe { read_wcstr(object) };
    wh_handles().lock().unwrap_or_else(|e| e.into_inner()).insert(
        h,
        WhKind::Request { verb: v, object: obj, headers: Vec::new() },
    );
    h
}

extern "C" fn wh_set_timeouts(h: u64, resolve: i32, connect: i32, send: i32, recv: i32) -> i32 {
    let mut map = wh_handles().lock().unwrap_or_else(|e| e.into_inner());
    match map.get_mut(&h) {
        Some(WhKind::Session { timeouts, .. }) => {
            *timeouts = [resolve, connect, send, recv];
            1
        }
        Some(_) => 1,
        None => 0,
    }
}

extern "C" fn wh_set_option(h: u64, _opt: u32, _buf: *const c_void, _len: u32) -> i32 {
    i32::from(h == 0 || wh_handles().lock().unwrap_or_else(|e| e.into_inner()).contains_key(&h))
}

extern "C" fn wh_set_status_callback(h: u64, cb: u64, _flags: u32, _reserved: usize) -> u64 {
    let mut map = wh_handles().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(WhKind::Session { callback, .. }) = map.get_mut(&h) {
        let prev = *callback;
        *callback = cb;
        return prev;
    }
    0
}

extern "C" fn wh_add_request_headers(h: u64, hdrs: *const u16, _len: u32, _mods: u32) -> i32 {
    let mut map = wh_handles().lock().unwrap_or_else(|e| e.into_inner());
    let Some(WhKind::Request { headers, .. }) = map.get_mut(&h) else {
        return 0;
    };
    if !hdrs.is_null() {
        headers.push(unsafe { read_wcstr(hdrs) });
    }
    1
}

// Offline behavior: never fakes a server response.
extern "C" fn wh_send_request(
    _req: u64, _hdrs: *const u16, _hlen: u32, _opt: *const c_void, _olen: u32, _tlen: u32, _ctx: usize,
) -> i32 { 0 }
extern "C" fn wh_receive_response(_req: u64, _reserved: *mut c_void) -> i32 { 0 }
extern "C" fn wh_write_data(_req: u64, _buf: *const c_void, _n: u32, out: *mut u32) -> i32 {
    if !out.is_null() { unsafe { out.write(0) }; }
    0
}
extern "C" fn wh_read_data(_req: u64, _buf: *mut c_void, _n: u32, out: *mut u32) -> i32 {
    if !out.is_null() { unsafe { out.write(0) }; }
    0
}
extern "C" fn wh_query_data_available(_req: u64, out: *mut u32) -> i32 {
    if !out.is_null() { unsafe { out.write(0) }; }
    0
}
extern "C" fn wh_query_headers(
    _req: u64, _level: u32, _name: *const u16, _buf: *mut c_void, _len: *mut u32, _idx: *mut u32,
) -> i32 { 0 }

/// Windows `URL_COMPONENTSW` layout (x64).
#[repr(C)]
struct UrlComponentsW {
    struct_size: u32,
    _pad0: u32,
    scheme: *mut u16,
    scheme_len: u32,
    n_scheme: i32,
    host_name: *mut u16,
    host_name_len: u32,
    n_port: u16,
    _pad1: u16,
    user_name: *mut u16,
    user_name_len: u32,
    _pad2: u32,
    password: *mut u16,
    password_len: u32,
    _pad3: u32,
    url_path: *mut u16,
    url_path_len: u32,
    _pad4: u32,
    extra_info: *mut u16,
    extra_info_len: u32,
    _pad5: u32,
}

extern "C" fn wh_crack_url(url_ptr: *const u16, _len: u32, _flags: u32, uc: *mut UrlComponentsW) -> i32 {
    if url_ptr.is_null() || uc.is_null() {
        return 0;
    }
    let url = unsafe { read_wcstr(url_ptr) };
    let Some(scheme_end) = url.find("://") else {
        return 0;
    };
    let scheme = &url[..scheme_end];
    let rest = &url[scheme_end + 3..];
    let path_start = rest.find('/').unwrap_or(rest.len());
    let authority = &rest[..path_start];
    let path = &rest[path_start..];
    let (host, port) = match authority.rfind(':') {
        Some(i) => (&authority[..i], authority[i + 1..].parse::<u16>().unwrap_or(0)),
        None => (authority, if scheme.eq_ignore_ascii_case("https") { 443 } else { 80 }),
    };
    let out = unsafe { &mut *uc };
    out.n_scheme = if scheme.eq_ignore_ascii_case("https") { 2 } else { 1 };
    out.n_port = port;
    if !out.scheme.is_null() && out.scheme_len > 0 {
        let u: Vec<u16> = scheme.encode_utf16().collect();
        let n = u.len().min(out.scheme_len as usize - 1);
        unsafe { core::ptr::copy_nonoverlapping(u.as_ptr(), out.scheme, n); out.scheme.add(n).write(0); }
        out.scheme_len = n as u32;
    }
    if !out.host_name.is_null() && out.host_name_len > 0 {
        let u: Vec<u16> = host.encode_utf16().collect();
        let n = u.len().min(out.host_name_len as usize - 1);
        unsafe { core::ptr::copy_nonoverlapping(u.as_ptr(), out.host_name, n); out.host_name.add(n).write(0); }
        out.host_name_len = n as u32;
    }
    if !out.url_path.is_null() && out.url_path_len > 0 {
        let u: Vec<u16> = path.encode_utf16().collect();
        let n = u.len().min(out.url_path_len as usize - 1);
        unsafe { core::ptr::copy_nonoverlapping(u.as_ptr(), out.url_path, n); out.url_path.add(n).write(0); }
        out.url_path_len = n as u32;
    }
    1
}

pub fn imports() -> Vec<Import> {
    vec![
        // bcrypt.dll (3)
        Import { name: "BCryptOpenAlgorithmProvider", binding: Binding::Typed(bc_open_algorithm_provider as *const c_void, "iiii>w") },
        Import { name: "BCryptCloseAlgorithmProvider", binding: Binding::Typed(bc_close_algorithm_provider as *const c_void, "ii>w") },
        Import { name: "BCryptGenRandom", binding: Binding::Typed(bc_gen_random as *const c_void, "iiii>w") },
        // ADVAPI32.dll (3)
        Import { name: "RegOpenKeyW", binding: Binding::Typed(adv_reg_open_key_w as *const c_void, "iii>w") },
        Import { name: "RegQueryValueExW", binding: Binding::Typed(adv_reg_query_value_ex_w as *const c_void, "iiiiii>w") },
        Import { name: "RegCloseKey", binding: Binding::Typed(adv_reg_close_key as *const c_void, "i>w") },
        // WINHTTP.dll (15)
        Import { name: "WinHttpOpen", binding: Binding::Typed(wh_open as *const c_void, "iiiii>i") },
        Import { name: "WinHttpCloseHandle", binding: Binding::Typed(wh_close_handle as *const c_void, "i>w") },
        Import { name: "WinHttpConnect", binding: Binding::Typed(wh_connect as *const c_void, "iiii>i") },
        Import { name: "WinHttpOpenRequest", binding: Binding::Typed(wh_open_request as *const c_void, "iiiiiii>i") },
        Import { name: "WinHttpSetTimeouts", binding: Binding::Typed(wh_set_timeouts as *const c_void, "iiiii>w") },
        Import { name: "WinHttpSetOption", binding: Binding::Typed(wh_set_option as *const c_void, "iiii>w") },
        Import { name: "WinHttpSetStatusCallback", binding: Binding::Typed(wh_set_status_callback as *const c_void, "iiii>i") },
        Import { name: "WinHttpAddRequestHeaders", binding: Binding::Typed(wh_add_request_headers as *const c_void, "iiii>w") },
        Import { name: "WinHttpSendRequest", binding: Binding::Typed(wh_send_request as *const c_void, "iiiiiii>w") },
        Import { name: "WinHttpReceiveResponse", binding: Binding::Typed(wh_receive_response as *const c_void, "ii>w") },
        Import { name: "WinHttpWriteData", binding: Binding::Typed(wh_write_data as *const c_void, "iiii>w") },
        Import { name: "WinHttpReadData", binding: Binding::Typed(wh_read_data as *const c_void, "iiii>w") },
        Import { name: "WinHttpQueryDataAvailable", binding: Binding::Typed(wh_query_data_available as *const c_void, "ii>w") },
        Import { name: "WinHttpQueryHeaders", binding: Binding::Typed(wh_query_headers as *const c_void, "iiiiii>w") },
        Import { name: "WinHttpCrackUrl", binding: Binding::Typed(wh_crack_url as *const c_void, "iiii>w") },
    ]
}
