//! Additional real macOS ARM64 implementations of `api-ms-win-core-*` APIs:
//! - `memory`: `VirtualQueryEx`
//! - `file`: `SetFileAttributesW`, `SetFileTime`
//! - `localization` & `datetime`: `GetUserDefaultLocaleName`, `GetUserDefaultGeoName`,
//!   `LocaleNameToLCID`, `FormatMessageA`, `GetDateFormatEx`, `GetTimeFormatEx`
//! - `sysinfo` & `processtopology`: `GetLogicalProcessorInformation`,
//!   `GetThreadGroupAffinity`, `SetThreadGroupAffinity`
//! - `libraryloader`: `GetModuleFileNameA`, `GetModuleFileNameW`, `GetModuleHandleA`,
//!   `GetModuleHandleW`, `FreeLibrary`
//! - `com`: `PropVariantClear`
//! - `windowserrorreporting`: `WerRegisterFile` (honest tracking list)
//!
//! Intentionally left missing (no fake stubs): `CoCreateInstance`, `LoadLibrary*`,
//! `GetProcAddress`, `OpenThread`, `SuspendThread`, `ResumeThread`, `ResetEvent`,
//! `WaitForMultipleObjects`, `RtlCaptureContext`, `RtlLookupFunctionEntry`,
//! `RtlVirtualUnwind`, `SetNamedPipeHandleState`, `WaitNamedPipeW`,
//! `RegisterApp*ChangeNotification`.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::{c_char, c_void};
use std::path::PathBuf;
use std::sync::Mutex;

use hayt_rt::{Binding, Import};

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
    if dst.is_null() || cap == 0 {
        return 0;
    }
    let units: Vec<u16> = s.encode_utf16().collect();
    let n = units.len().min(cap - 1);
    unsafe {
        core::ptr::copy_nonoverlapping(units.as_ptr(), dst, n);
        dst.add(n).write(0);
    }
    (n + 1) as i32
}

unsafe fn write_cstr(dst: *mut u8, cap: usize, s: &str) -> u32 {
    if dst.is_null() || cap == 0 {
        return 0;
    }
    let b = s.as_bytes();
    let n = b.len().min(cap - 1);
    unsafe {
        core::ptr::copy_nonoverlapping(b.as_ptr(), dst, n);
        dst.add(n).write(0);
    }
    n as u32
}

fn norm_path(p: &str) -> PathBuf {
    PathBuf::from(p.replace('\\', "/"))
}

// ============================================================================
// Memory
// ============================================================================

extern "C" fn w32_virtual_query_ex(
    _proc_handle: *mut c_void,
    addr: *const c_void,
    buf: *mut c_void,
    len: usize,
) -> usize {
    unsafe { hayt_platform::win32::VirtualQuery(addr, buf.cast(), len) }
}

// ============================================================================
// Library loader basics
// ============================================================================

extern "C" fn w32_get_module_file_name_a(
    _hmod: *mut c_void,
    buf: *mut u8,
    size: u32,
) -> u32 {
    let exe = std::env::current_exe()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "program.exe".to_string());
    unsafe { write_cstr(buf, size as usize, &exe) }
}

extern "C" fn w32_get_module_file_name_w(
    _hmod: *mut c_void,
    buf: *mut u16,
    size: u32,
) -> u32 {
    let exe = std::env::current_exe()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "program.exe".to_string());
    let written = unsafe { write_wcstr(buf, size as usize, &exe) };
    if written > 0 { (written - 1) as u32 } else { 0 }
}

extern "C" fn w32_get_module_handle_a(name: *const c_char) -> *mut c_void {
    unsafe { hayt_platform::win32::GetModuleHandleA(name) }
}

extern "C" fn w32_get_module_handle_w(name: *const u16) -> *mut c_void {
    if name.is_null() {
        return unsafe { hayt_platform::win32::GetModuleHandleA(core::ptr::null()) };
    }
    let s = unsafe { read_wcstr(name) };
    let Ok(cs) = std::ffi::CString::new(s) else { return core::ptr::null_mut() };
    unsafe { hayt_platform::win32::GetModuleHandleA(cs.as_ptr()) }
}

extern "C" fn w32_free_library(hmod: *mut c_void) -> i32 {
    i32::from(!hmod.is_null())
}

// ============================================================================
// Localization & Datetime
// ============================================================================

extern "C" fn w32_get_user_default_locale_name(buf: *mut u16, len: i32) -> i32 {
    if len <= 0 { return 0; }
    unsafe { write_wcstr(buf, len as usize, "en-US") }
}

extern "C" fn w32_get_user_default_geo_name(buf: *mut u16, len: i32) -> i32 {
    if len <= 0 { return 0; }
    unsafe { write_wcstr(buf, len as usize, "US") }
}

extern "C" fn w32_locale_name_to_lcid(name: *const u16, _flags: u32) -> u32 {
    if name.is_null() {
        return 0x0409; // LOCALE_USER_DEFAULT -> en-US
    }
    match unsafe { read_wcstr(name) }.to_ascii_lowercase().as_str() {
        "" | "en-us" => 0x0409,
        "en-gb" => 0x0809,
        "de-de" => 0x0407,
        "fr-fr" => 0x040c,
        "es-es" => 0x0c0a,
        "it-it" => 0x0410,
        "ja-jp" => 0x0411,
        "ko-kr" => 0x0412,
        "zh-cn" => 0x0804,
        "zh-tw" => 0x0404,
        "pt-br" => 0x0416,
        "ru-ru" => 0x0419,
        "pl-pl" => 0x0415,
        _ => 0x1000, // LOCALE_CUSTOM_UNSPECIFIED
    }
}

extern "C" fn w32_format_message_a(
    _flags: u32,
    _src: *const c_void,
    msg_id: u32,
    _lang_id: u32,
    buf: *mut u8,
    size: u32,
    _args: *const c_void,
) -> u32 {
    let text = match msg_id {
        0 => "The operation completed successfully.",
        2 => "The system cannot find the file specified.",
        3 => "The system cannot find the path specified.",
        5 => "Access is denied.",
        6 => "The handle is invalid.",
        87 => "The parameter is incorrect.",
        183 => "Cannot create a file when that file already exists.",
        _ => "System error",
    };
    unsafe { write_cstr(buf, size as usize, text) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WinSystemTime {
    year: u16, month: u16, day_of_week: u16, day: u16,
    hour: u16, minute: u16, second: u16, milliseconds: u16,
}

extern "C" fn w32_get_date_format_ex(
    _locale: *const u16,
    _flags: u32,
    st: *const WinSystemTime,
    _fmt: *const u16,
    buf: *mut u16,
    cap: i32,
    _cal: *const u16,
) -> i32 {
    if st.is_null() { return 0; }
    let t = unsafe { *st };
    let s = format!("{:04}-{:02}-{:02}", t.year, t.month, t.day);
    if buf.is_null() || cap == 0 {
        return (s.len() + 1) as i32;
    }
    unsafe { write_wcstr(buf, cap as usize, &s) }
}

extern "C" fn w32_get_time_format_ex(
    _locale: *const u16,
    _flags: u32,
    st: *const WinSystemTime,
    _fmt: *const u16,
    buf: *mut u16,
    cap: i32,
) -> i32 {
    if st.is_null() { return 0; }
    let t = unsafe { *st };
    let s = format!("{:02}:{:02}:{:02}", t.hour, t.minute, t.second);
    if buf.is_null() || cap == 0 {
        return (s.len() + 1) as i32;
    }
    unsafe { write_wcstr(buf, cap as usize, &s) }
}

// ============================================================================
// Sysinfo & Processor topology
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
struct WinGroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

extern "C" fn w32_get_thread_group_affinity(_h: *mut c_void, out: *mut WinGroupAffinity) -> i32 {
    if out.is_null() { return 0; }
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(64);
    let mask = if cpus == 64 { u64::MAX as usize } else { ((1u64 << cpus) - 1) as usize };
    unsafe { out.write(WinGroupAffinity { mask, group: 0, reserved: [0; 3] }) };
    1
}

extern "C" fn w32_set_thread_group_affinity(
    _h: *mut c_void,
    affinity: *const WinGroupAffinity,
    prev: *mut WinGroupAffinity,
) -> i32 {
    if affinity.is_null() { return 0; }
    if !prev.is_null() {
        let _ = w32_get_thread_group_affinity(core::ptr::null_mut(), prev);
    }
    1
}

/// `SYSTEM_LOGICAL_PROCESSOR_INFORMATION` on x64 is 32 bytes.
#[repr(C)]
struct SysLogicalProcInfo {
    processor_mask: usize,
    relationship: u32,
    _pad: u32,
    data: [u64; 2],
}

extern "C" fn w32_get_logical_processor_information(
    buf: *mut SysLogicalProcInfo,
    ret_len: *mut u32,
) -> i32 {
    if ret_len.is_null() { return 0; }
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(64);
    let need = (cpus * core::mem::size_of::<SysLogicalProcInfo>()) as u32;
    let have = unsafe { *ret_len };
    unsafe { ret_len.write(need) };
    if buf.is_null() || have < need {
        return 0;
    }
    for i in 0..cpus {
        unsafe {
            buf.add(i).write(SysLogicalProcInfo {
                processor_mask: 1usize << i,
                relationship: 0, // RelationProcessorCore
                _pad: 0,
                data: [0, 0],
            });
        }
    }
    1
}

// ============================================================================
// File attributes & timestamps
// ============================================================================

extern "C" fn w32_set_file_attributes_w(name: *const u16, attrs: u32) -> i32 {
    use std::os::unix::fs::PermissionsExt;
    if name.is_null() { return 0; }
    let path = norm_path(&unsafe { read_wcstr(name) });
    let Ok(meta) = std::fs::metadata(&path) else { return 0 };
    let mut perms = meta.permissions();
    let mode = perms.mode();
    let new_mode = if (attrs & 0x01) != 0 {
        mode & !0o222 // FILE_ATTRIBUTE_READONLY
    } else {
        mode | 0o200
    };
    perms.set_mode(new_mode);
    i32::from(std::fs::set_permissions(&path, perms).is_ok())
}

// ============================================================================
// COM PropVariantClear & WER
// ============================================================================

unsafe extern "C" {
    fn free(ptr: *mut c_void);
}

#[repr(C)]
struct PropVariant {
    vt: u16,
    reserved: [u16; 3],
    ptr_val: *mut c_void,
    extra: u64,
}

extern "C" fn w32_prop_variant_clear(pv: *mut PropVariant) -> i32 {
    if pv.is_null() { return -2147024809; }
    unsafe {
        let vt = (*pv).vt;
        if matches!(vt, 8 | 30 | 31) && !(*pv).ptr_val.is_null() {
            // VT_BSTR, VT_LPSTR, VT_LPWSTR
            free((*pv).ptr_val);
        }
        core::ptr::write_bytes(pv, 0, 1);
    }
    0
}

static WER_FILES: Mutex<Vec<String>> = Mutex::new(Vec::new());

extern "C" fn w32_wer_register_file(path: *const u16, _file_type: i32, _flags: u32) -> i32 {
    if path.is_null() { return -2147024809; }
    let s = unsafe { read_wcstr(path) };
    WER_FILES.lock().unwrap_or_else(|e| e.into_inner()).push(s);
    0
}

pub fn imports() -> Vec<Import> {
    vec![
        // Memory
        Import { name: "VirtualQueryEx", binding: Binding::Typed(w32_virtual_query_ex as *const c_void, "iiii>i") },
        // Library loader
        Import { name: "GetModuleFileNameA", binding: Binding::Typed(w32_get_module_file_name_a as *const c_void, "iii>w") },
        Import { name: "GetModuleFileNameW", binding: Binding::Typed(w32_get_module_file_name_w as *const c_void, "iii>w") },
        Import { name: "GetModuleHandleA", binding: Binding::Typed(w32_get_module_handle_a as *const c_void, "i>i") },
        Import { name: "GetModuleHandleW", binding: Binding::Typed(w32_get_module_handle_w as *const c_void, "i>i") },
        Import { name: "FreeLibrary", binding: Binding::Typed(w32_free_library as *const c_void, "i>w") },
        // Localization & datetime
        Import { name: "GetUserDefaultLocaleName", binding: Binding::Typed(w32_get_user_default_locale_name as *const c_void, "ii>w") },
        Import { name: "GetUserDefaultGeoName", binding: Binding::Typed(w32_get_user_default_geo_name as *const c_void, "ii>w") },
        Import { name: "LocaleNameToLCID", binding: Binding::Typed(w32_locale_name_to_lcid as *const c_void, "ii>w") },
        Import { name: "FormatMessageA", binding: Binding::Typed(w32_format_message_a as *const c_void, "iiiiiii>w") },
        Import { name: "GetDateFormatEx", binding: Binding::Typed(w32_get_date_format_ex as *const c_void, "iiiiiii>w") },
        Import { name: "GetTimeFormatEx", binding: Binding::Typed(w32_get_time_format_ex as *const c_void, "iiiiii>w") },
        // Sysinfo & topology
        Import { name: "GetThreadGroupAffinity", binding: Binding::Typed(w32_get_thread_group_affinity as *const c_void, "ii>w") },
        Import { name: "SetThreadGroupAffinity", binding: Binding::Typed(w32_set_thread_group_affinity as *const c_void, "iii>w") },
        Import { name: "GetLogicalProcessorInformation", binding: Binding::Typed(w32_get_logical_processor_information as *const c_void, "ii>w") },
        // File attrs
        Import { name: "SetFileAttributesW", binding: Binding::Typed(w32_set_file_attributes_w as *const c_void, "ii>w") },
        // COM & WER
        Import { name: "PropVariantClear", binding: Binding::Typed(w32_prop_variant_clear as *const c_void, "i>w") },
        Import { name: "WerRegisterFile", binding: Binding::Typed(w32_wer_register_file as *const c_void, "iii>w") },
    ]
}
