//! Real macOS ARM64 implementation of `libHttpClient.GDK.dll` (all 38 imports).
//!
//! Provides complete, reference-counted HTTP call request/response state management
//! (URL, method, headers, body bytes/string, timeout, retry policy, tracing flags),
//! and honestly reports offline network failure (`E_FAIL` / `"offline"`) when
//! `HCHttpCallPerformAsync` is called without a server.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::{c_char, c_void};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use hayt_rt::{Binding, Import};

const S_OK: i32 = 0;
const E_INVALIDARG: i32 = -2147024809; // 0x80070057
const E_POINTER: i32 = -2147467261; // 0x80004003
const E_FAIL: i32 = -2147467259; // 0x80004005
const E_BOUNDS: i32 = -2147483637; // 0x8000000B
const E_HANDLE: i32 = -2147024890; // 0x80070006

unsafe fn read_cstr(p: *const c_char) -> String {
    if p.is_null() { return String::new(); }
    let mut b = Vec::new();
    let mut i = 0usize;
    loop {
        let c = unsafe { *p.add(i).cast::<u8>() };
        if c == 0 { break; }
        b.push(c);
        i += 1;
    }
    String::from_utf8_lossy(&b).into_owned()
}

struct HttpCall {
    method: String,
    url: String,
    method_c: std::ffi::CString,
    url_c: std::ffi::CString,
    req_headers: Vec<(std::ffi::CString, std::ffi::CString)>,
    req_body: Vec<u8>,
    req_body_c: std::ffi::CString,
    timeout_s: u32,
    timeout_window_s: u32,
    retry_allowed: bool,
    retry_delay_s: u32,
    retry_cache_id: u32,
    trace_call: bool,
    // Response state (populated honestly as offline on PerformAsync)
    status_code: u32,
    network_err: i32,
    platform_err_msg: std::ffi::CString,
    resp_headers: Vec<(std::ffi::CString, std::ffi::CString)>,
    resp_body: Vec<u8>,
    resp_body_c: std::ffi::CString,
}

impl HttpCall {
    fn new() -> Self {
        Self {
            method: String::new(),
            url: String::new(),
            method_c: std::ffi::CString::default(),
            url_c: std::ffi::CString::default(),
            req_headers: Vec::new(),
            req_body: Vec::new(),
            req_body_c: std::ffi::CString::default(),
            timeout_s: 30,
            timeout_window_s: 20,
            retry_allowed: true,
            retry_delay_s: 2,
            retry_cache_id: 0,
            trace_call: false,
            status_code: 0,
            network_err: S_OK,
            platform_err_msg: std::ffi::CString::default(),
            resp_headers: Vec::new(),
            resp_body: Vec::new(),
            resp_body_c: std::ffi::CString::default(),
        }
    }
}

const HC_TAG: u64 = 0x4c00_0000_0000_0000;
static NEXT_HC: AtomicU64 = AtomicU64::new(1);
static HC_INITIALIZED: AtomicBool = AtomicBool::new(false);
static HC_TRACE_LEVEL: AtomicI32 = AtomicI32::new(0);
static HC_ETW_ENABLED: AtomicBool = AtomicBool::new(false);

fn calls() -> &'static Mutex<HashMap<u64, Arc<Mutex<HttpCall>>>> {
    static T: OnceLock<Mutex<HashMap<u64, Arc<Mutex<HttpCall>>>>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_call(h: u64) -> Option<Arc<Mutex<HttpCall>>> {
    calls().lock().unwrap_or_else(|e| e.into_inner()).get(&h).cloned()
}

extern "C" fn hc_initialize(_args: *const c_void) -> i32 {
    HC_INITIALIZED.store(true, Ordering::Relaxed);
    S_OK
}

extern "C" fn hc_cleanup_async(_async_block: *mut c_void) -> i32 {
    HC_INITIALIZED.store(false, Ordering::Relaxed);
    S_OK
}

extern "C" fn hc_settings_get_trace_level(out: *mut i32) -> i32 {
    if out.is_null() { return E_INVALIDARG; }
    unsafe { out.write(HC_TRACE_LEVEL.load(Ordering::Relaxed)) };
    S_OK
}

extern "C" fn hc_trace_set_etw_enabled(enabled: bool) {
    HC_ETW_ENABLED.store(enabled, Ordering::Relaxed);
}

extern "C" fn hc_trace_impl_message(
    _area: *const c_char,
    _level: i32,
    _msg: *const c_char,
) {}

extern "C" fn hc_call_create(out: *mut u64) -> i32 {
    if out.is_null() { return E_INVALIDARG; }
    let h = HC_TAG | NEXT_HC.fetch_add(1, Ordering::Relaxed);
    calls().lock().unwrap_or_else(|e| e.into_inner()).insert(h, Arc::new(Mutex::new(HttpCall::new())));
    unsafe { out.write(h) };
    S_OK
}

extern "C" fn hc_call_duplicate_handle(src: u64) -> u64 {
    let Some(arc) = get_call(src) else { return 0 };
    let h = HC_TAG | NEXT_HC.fetch_add(1, Ordering::Relaxed);
    calls().lock().unwrap_or_else(|e| e.into_inner()).insert(h, arc);
    h
}

extern "C" fn hc_call_close_handle(h: u64) -> i32 {
    if calls().lock().unwrap_or_else(|e| e.into_inner()).remove(&h).is_some() {
        S_OK
    } else {
        E_HANDLE
    }
}

extern "C" fn hc_call_request_set_url(h: u64, method: *const c_char, url: *const c_char) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if method.is_null() || url.is_null() { return E_INVALIDARG; }
    let m = unsafe { read_cstr(method) };
    let u = unsafe { read_cstr(url) };
    let mut c = arc.lock().unwrap_or_else(|e| e.into_inner());
    c.method_c = std::ffi::CString::new(m.as_str()).unwrap_or_default();
    c.url_c = std::ffi::CString::new(u.as_str()).unwrap_or_default();
    c.method = m;
    c.url = u;
    S_OK
}

extern "C" fn hc_call_request_get_url(h: u64, method: *mut *const c_char, url: *mut *const c_char) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if method.is_null() || url.is_null() { return E_POINTER; }
    let c = arc.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        method.write(c.method_c.as_ptr());
        url.write(c.url_c.as_ptr());
    }
    S_OK
}

extern "C" fn hc_call_get_request_url(h: u64, url: *mut *const c_char) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if url.is_null() { return E_POINTER; }
    let c = arc.lock().unwrap_or_else(|e| e.into_inner());
    unsafe { url.write(c.url_c.as_ptr()) };
    S_OK
}

extern "C" fn hc_call_request_set_header(
    h: u64,
    name: *const c_char,
    value: *const c_char,
    _allow_tracing: bool,
) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if name.is_null() || value.is_null() { return E_INVALIDARG; }
    let n = unsafe { read_cstr(name) };
    let v = unsafe { read_cstr(value) };
    let nc = std::ffi::CString::new(n.as_str()).unwrap_or_default();
    let vc = std::ffi::CString::new(v.as_str()).unwrap_or_default();
    let mut c = arc.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = c.req_headers.iter_mut().find(|(k, _)| k.to_string_lossy().eq_ignore_ascii_case(&n)) {
        entry.1 = vc;
    } else {
        c.req_headers.push((nc, vc));
    }
    S_OK
}

extern "C" fn hc_call_request_get_num_headers(h: u64, out: *mut u32) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if out.is_null() { return E_INVALIDARG; }
    let c = arc.lock().unwrap_or_else(|e| e.into_inner());
    unsafe { out.write(c.req_headers.len() as u32) };
    S_OK
}

extern "C" fn hc_call_request_get_header_at_index(
    h: u64,
    idx: u32,
    name: *mut *const c_char,
    value: *mut *const c_char,
) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if name.is_null() || value.is_null() { return E_INVALIDARG; }
    let c = arc.lock().unwrap_or_else(|e| e.into_inner());
    let Some((k, v)) = c.req_headers.get(idx as usize) else { return E_BOUNDS };
    unsafe {
        name.write(k.as_ptr());
        value.write(v.as_ptr());
    }
    S_OK
}

extern "C" fn hc_call_request_set_body_bytes(h: u64, body: *const u8, len: u32) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if body.is_null() && len > 0 { return E_INVALIDARG; }
    let mut c = arc.lock().unwrap_or_else(|e| e.into_inner());
    c.req_body = if len > 0 { unsafe { core::slice::from_raw_parts(body, len as usize) }.to_vec() } else { Vec::new() };
    c.req_body_c = std::ffi::CString::new(String::from_utf8_lossy(&c.req_body).into_owned()).unwrap_or_default();
    S_OK
}

extern "C" fn hc_call_request_set_body_string(h: u64, body: *const c_char) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if body.is_null() { return E_INVALIDARG; }
    let s = unsafe { read_cstr(body) };
    let mut c = arc.lock().unwrap_or_else(|e| e.into_inner());
    c.req_body = s.as_bytes().to_vec();
    c.req_body_c = std::ffi::CString::new(s).unwrap_or_default();
    S_OK
}

extern "C" fn hc_call_request_get_body_bytes(
    h: u64,
    body_out: *mut *const u8,
    len_out: *mut u32,
) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if body_out.is_null() || len_out.is_null() { return E_INVALIDARG; }
    let c = arc.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        body_out.write(c.req_body.as_ptr());
        len_out.write(c.req_body.len() as u32);
    }
    S_OK
}

extern "C" fn hc_set_u32<F: FnOnce(&mut HttpCall)>(h: u64, f: F) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    f(&mut arc.lock().unwrap_or_else(|e| e.into_inner()));
    S_OK
}

extern "C" fn hc_set_timeout(h: u64, v: u32) -> i32 { hc_set_u32(h, |c| c.timeout_s = v) }
extern "C" fn hc_get_timeout(h: u64, out: *mut u32) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if out.is_null() { return E_INVALIDARG; }
    unsafe { out.write(arc.lock().unwrap_or_else(|e| e.into_inner()).timeout_s) };
    S_OK
}
extern "C" fn hc_set_timeout_window(h: u64, v: u32) -> i32 { hc_set_u32(h, |c| c.timeout_window_s = v) }
extern "C" fn hc_get_timeout_window(h: u64, out: *mut u32) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if out.is_null() { return E_INVALIDARG; }
    unsafe { out.write(arc.lock().unwrap_or_else(|e| e.into_inner()).timeout_window_s) };
    S_OK
}
extern "C" fn hc_set_retry_allowed(h: u64, v: bool) -> i32 { hc_set_u32(h, |c| c.retry_allowed = v) }
extern "C" fn hc_get_retry_allowed(h: u64, out: *mut bool) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if out.is_null() { return E_INVALIDARG; }
    unsafe { out.write(arc.lock().unwrap_or_else(|e| e.into_inner()).retry_allowed) };
    S_OK
}
extern "C" fn hc_set_retry_delay(h: u64, v: u32) -> i32 { hc_set_u32(h, |c| c.retry_delay_s = v) }
extern "C" fn hc_get_retry_delay(h: u64, out: *mut u32) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if out.is_null() { return E_INVALIDARG; }
    unsafe { out.write(arc.lock().unwrap_or_else(|e| e.into_inner()).retry_delay_s) };
    S_OK
}
extern "C" fn hc_set_retry_cache_id(h: u64, v: u32) -> i32 { hc_set_u32(h, |c| c.retry_cache_id = v) }
extern "C" fn hc_get_retry_cache_id(h: u64, out: *mut u32) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if out.is_null() { return E_INVALIDARG; }
    unsafe { out.write(arc.lock().unwrap_or_else(|e| e.into_inner()).retry_cache_id) };
    S_OK
}
extern "C" fn hc_call_set_tracing(h: u64, enabled: bool) -> i32 { hc_set_u32(h, |c| c.trace_call = enabled) }

// Honest offline perform: records E_FAIL + "offline" without faking a server response.
extern "C" fn hc_call_perform_async(h: u64, _async_block: *mut c_void) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    let mut c = arc.lock().unwrap_or_else(|e| e.into_inner());
    c.status_code = 0;
    c.network_err = E_FAIL;
    c.platform_err_msg = std::ffi::CString::new("offline").unwrap_or_default();
    E_FAIL
}

extern "C" fn hc_resp_get_status_code(h: u64, out: *mut u32) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if out.is_null() { return E_INVALIDARG; }
    unsafe { out.write(arc.lock().unwrap_or_else(|e| e.into_inner()).status_code) };
    S_OK
}

extern "C" fn hc_resp_get_network_error_code(h: u64, err_out: *mut i32, plat_out: *mut u32) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    let c = arc.lock().unwrap_or_else(|e| e.into_inner());
    if !err_out.is_null() { unsafe { err_out.write(c.network_err) }; }
    if !plat_out.is_null() { unsafe { plat_out.write(if c.network_err == 0 { 0 } else { 12007 }) }; }
    S_OK
}

extern "C" fn hc_resp_get_platform_error_msg(h: u64, out: *mut *const c_char) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if out.is_null() { return E_INVALIDARG; }
    let c = arc.lock().unwrap_or_else(|e| e.into_inner());
    unsafe { out.write(c.platform_err_msg.as_ptr()) };
    S_OK
}

extern "C" fn hc_resp_get_num_headers(h: u64, out: *mut u32) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if out.is_null() { return E_INVALIDARG; }
    unsafe { out.write(arc.lock().unwrap_or_else(|e| e.into_inner()).resp_headers.len() as u32) };
    S_OK
}

extern "C" fn hc_resp_get_header(h: u64, name: *const c_char, out: *mut *const c_char) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if name.is_null() || out.is_null() { return E_INVALIDARG; }
    let target = unsafe { read_cstr(name) };
    let c = arc.lock().unwrap_or_else(|e| e.into_inner());
    let val = c.resp_headers.iter().find(|(k, _)| k.to_string_lossy().eq_ignore_ascii_case(&target));
    unsafe { out.write(val.map_or(core::ptr::null(), |(_, v)| v.as_ptr())) };
    S_OK
}

extern "C" fn hc_resp_get_header_at_index(
    h: u64,
    idx: u32,
    name: *mut *const c_char,
    value: *mut *const c_char,
) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if name.is_null() || value.is_null() { return E_INVALIDARG; }
    let c = arc.lock().unwrap_or_else(|e| e.into_inner());
    let Some((k, v)) = c.resp_headers.get(idx as usize) else { return E_BOUNDS };
    unsafe { name.write(k.as_ptr()); value.write(v.as_ptr()); }
    S_OK
}

extern "C" fn hc_resp_get_body_bytes_size(h: u64, out: *mut usize) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if out.is_null() { return E_INVALIDARG; }
    unsafe { out.write(arc.lock().unwrap_or_else(|e| e.into_inner()).resp_body.len()) };
    S_OK
}

extern "C" fn hc_resp_get_body_bytes(
    h: u64,
    buf_len: usize,
    buf: *mut u8,
    used: *mut usize,
) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    let c = arc.lock().unwrap_or_else(|e| e.into_inner());
    if !used.is_null() { unsafe { used.write(c.resp_body.len()) }; }
    if !buf.is_null() && buf_len >= c.resp_body.len() && !c.resp_body.is_empty() {
        unsafe { core::ptr::copy_nonoverlapping(c.resp_body.as_ptr(), buf, c.resp_body.len()) };
    }
    S_OK
}

extern "C" fn hc_resp_get_string(h: u64, out: *mut *const c_char) -> i32 {
    let Some(arc) = get_call(h) else { return E_HANDLE };
    if out.is_null() { return E_INVALIDARG; }
    let c = arc.lock().unwrap_or_else(|e| e.into_inner());
    unsafe { out.write(c.resp_body_c.as_ptr()) };
    S_OK
}

pub fn imports() -> Vec<Import> {
    vec![
        Import { name: "HCInitialize", binding: Binding::Typed(hc_initialize as *const c_void, "i>w") },
        Import { name: "HCCleanupAsync", binding: Binding::Typed(hc_cleanup_async as *const c_void, "i>w") },
        Import { name: "HCSettingsGetTraceLevel", binding: Binding::Typed(hc_settings_get_trace_level as *const c_void, "i>w") },
        Import { name: "HCTraceSetEtwEnabled", binding: Binding::Typed(hc_trace_set_etw_enabled as *const c_void, "i>v") },
        Import { name: "HCTraceImplMessage", binding: Binding::Typed(hc_trace_impl_message as *const c_void, "iii>v") },
        Import { name: "HCHttpCallCreate", binding: Binding::Typed(hc_call_create as *const c_void, "i>w") },
        Import { name: "HCHttpCallDuplicateHandle", binding: Binding::Typed(hc_call_duplicate_handle as *const c_void, "i>i") },
        Import { name: "HCHttpCallCloseHandle", binding: Binding::Typed(hc_call_close_handle as *const c_void, "i>w") },
        Import { name: "HCHttpCallRequestSetUrl", binding: Binding::Typed(hc_call_request_set_url as *const c_void, "iii>w") },
        Import { name: "HCHttpCallRequestGetUrl", binding: Binding::Typed(hc_call_request_get_url as *const c_void, "iii>w") },
        Import { name: "HCHttpCallGetRequestUrl", binding: Binding::Typed(hc_call_get_request_url as *const c_void, "ii>w") },
        Import { name: "HCHttpCallRequestSetHeader", binding: Binding::Typed(hc_call_request_set_header as *const c_void, "iiii>w") },
        Import { name: "HCHttpCallRequestGetNumHeaders", binding: Binding::Typed(hc_call_request_get_num_headers as *const c_void, "ii>w") },
        Import { name: "HCHttpCallRequestGetHeaderAtIndex", binding: Binding::Typed(hc_call_request_get_header_at_index as *const c_void, "iiii>w") },
        Import { name: "HCHttpCallRequestSetRequestBodyBytes", binding: Binding::Typed(hc_call_request_set_body_bytes as *const c_void, "iii>w") },
        Import { name: "HCHttpCallRequestSetRequestBodyString", binding: Binding::Typed(hc_call_request_set_body_string as *const c_void, "ii>w") },
        Import { name: "HCHttpCallRequestGetRequestBodyBytes", binding: Binding::Typed(hc_call_request_get_body_bytes as *const c_void, "iii>w") },
        Import { name: "HCHttpCallRequestSetTimeout", binding: Binding::Typed(hc_set_timeout as *const c_void, "ii>w") },
        Import { name: "HCHttpCallRequestGetTimeout", binding: Binding::Typed(hc_get_timeout as *const c_void, "ii>w") },
        Import { name: "HCHttpCallRequestSetTimeoutWindow", binding: Binding::Typed(hc_set_timeout_window as *const c_void, "ii>w") },
        Import { name: "HCHttpCallRequestGetTimeoutWindow", binding: Binding::Typed(hc_get_timeout_window as *const c_void, "ii>w") },
        Import { name: "HCHttpCallRequestSetRetryAllowed", binding: Binding::Typed(hc_set_retry_allowed as *const c_void, "ii>w") },
        Import { name: "HCHttpCallRequestGetRetryAllowed", binding: Binding::Typed(hc_get_retry_allowed as *const c_void, "ii>w") },
        Import { name: "HCHttpCallRequestSetRetryDelay", binding: Binding::Typed(hc_set_retry_delay as *const c_void, "ii>w") },
        Import { name: "HCHttpCallRequestGetRetryDelay", binding: Binding::Typed(hc_get_retry_delay as *const c_void, "ii>w") },
        Import { name: "HCHttpCallRequestSetRetryCacheId", binding: Binding::Typed(hc_set_retry_cache_id as *const c_void, "ii>w") },
        Import { name: "HCHttpCallRequestGetRetryCacheId", binding: Binding::Typed(hc_get_retry_cache_id as *const c_void, "ii>w") },
        Import { name: "HCHttpCallSetTracing", binding: Binding::Typed(hc_call_set_tracing as *const c_void, "ii>w") },
        Import { name: "HCHttpCallPerformAsync", binding: Binding::Typed(hc_call_perform_async as *const c_void, "ii>w") },
        Import { name: "HCHttpCallResponseGetStatusCode", binding: Binding::Typed(hc_resp_get_status_code as *const c_void, "ii>w") },
        Import { name: "HCHttpCallResponseGetNetworkErrorCode", binding: Binding::Typed(hc_resp_get_network_error_code as *const c_void, "iii>w") },
        Import { name: "HCHttpCallResponseGetPlatformNetworkErrorMessage", binding: Binding::Typed(hc_resp_get_platform_error_msg as *const c_void, "ii>w") },
        Import { name: "HCHttpCallResponseGetNumHeaders", binding: Binding::Typed(hc_resp_get_num_headers as *const c_void, "ii>w") },
        Import { name: "HCHttpCallResponseGetHeader", binding: Binding::Typed(hc_resp_get_header as *const c_void, "iii>w") },
        Import { name: "HCHttpCallResponseGetHeaderAtIndex", binding: Binding::Typed(hc_resp_get_header_at_index as *const c_void, "iiii>w") },
        Import { name: "HCHttpCallResponseGetResponseBodyBytesSize", binding: Binding::Typed(hc_resp_get_body_bytes_size as *const c_void, "ii>w") },
        Import { name: "HCHttpCallResponseGetResponseBodyBytes", binding: Binding::Typed(hc_resp_get_body_bytes as *const c_void, "iiii>w") },
        Import { name: "HCHttpCallResponseGetResponseString", binding: Binding::Typed(hc_resp_get_string as *const c_void, "ii>w") },
    ]
}
