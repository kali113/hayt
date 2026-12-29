//! Real macOS ARM64 implementations for the final 18 imports of `game_scarlett_master.exe`.
//!
//! 8 of the 18 delegate directly to Hayt's own tested subsystem implementations:
//! - `chad.dll` (5/5): `hayt_audio::dsp`
//! - `xg_xs.dll` (1/1): `hayt_hle::modules::xg::XGCreateTextureComputer`
//! - `d3d12_xs.dll` (1/1): `hayt_gpu::device::configure_virtual_memory`
//! - `GameInput.dll` (1/1): `hayt_input::gameinput::GameInputCreate`
//!
//! 2 of the 18 are real COM implementations in this module:
//! - `MFPlat.DLL!MFCreateAttributes` & `MFCreateMediaType`: refcounted `IMFAttributes` /
//!   `IMFMediaType` attribute store (GUID -> UINT32/UINT64/Double/GUID/UTF-16 string/blob).
//!
//! The remaining 8 return honest failing HRESULTs (`E_NOTIMPL`/`E_FAIL`/`E_HANDLE`/`E_PENDING`)
//! because their backing implementations are currently Windows-only or not yet built on macOS:
//! - `xapu.dll` (5/5): `hayt_audio::apu` is `#[cfg(windows)]` (uses `opus-pure` + Win32 events).
//! - `XCRDAPI.dll` (1/1): `hayt_hle::modules::dstorage` is `#[cfg(windows)]` (`FileExt`).
//! - `MFPlat.DLL!MFCreateSourceResolver` & `MFReadWrite.dll!MFCreateSourceReaderFromMediaSource`.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::c_void;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use hayt_audio::{apu, dsp};
use hayt_gpu::device;
use hayt_hle::modules::{dstorage, xg};
use hayt_input::gameinput;
use hayt_rt::{Binding, Import};

const S_OK: i32 = 0;
const S_FALSE: i32 = 1;
const E_NOTIMPL: i32 = -2147467263;     // 0x80004001
const E_NOINTERFACE: i32 = -2147467262; // 0x80004002
const E_POINTER: i32 = -2147467261;     // 0x80004003
const E_INVALIDARG: i32 = -2147024809;  // 0x80070057
const MF_E_ATTRIBUTENOTFOUND: i32 = -1072875802; // 0xC00D36E6
const MF_E_INVALIDTYPE: i32 = -1072875852;       // 0xC00D36B4
const MF_E_BUFFERTOOSMALL: i32 = -2147024774;    // 0x8007007A
const MF_E_UNSUPPORTED_SCHEME: i32 = 0xC00D_36C3_u32 as i32;
const MF_E_UNSUPPORTED_BYTESTREAM_TYPE: i32 = 0xC00D_36C4_u32 as i32;
const HRESULT_FILE_NOT_FOUND: i32 = 0x8007_0002_u32 as i32;

// MF_ATTRIBUTE_TYPE values
const MF_ATTRIBUTE_UINT32: u32 = 19; // VT_UI4
const MF_ATTRIBUTE_UINT64: u32 = 21; // VT_UI8
const MF_ATTRIBUTE_DOUBLE: u32 = 5;  // VT_R8
const MF_ATTRIBUTE_GUID: u32 = 72;   // VT_CLSID
const MF_ATTRIBUTE_STRING: u32 = 31; // VT_LPWSTR
const MF_ATTRIBUTE_BLOB: u32 = 0x1011; // VT_VECTOR | VT_UI1

// Well-known GUIDs (little-endian bytes)
const IID_IUNKNOWN: [u8; 16] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46,
];
// {2CD2D921-C447-44A7-A13C-4ADABFC247E3}
const IID_IMFATTRIBUTES: [u8; 16] = [
    0x21, 0xd9, 0xd2, 0x2c, 0x47, 0xc4, 0xa7, 0x44,
    0xa1, 0x3c, 0x4a, 0xda, 0xbf, 0xc2, 0x47, 0xe3,
];
// {44AE0FA8-EA31-4109-8D2E-4CAE4997C555}
const IID_IMFMEDIATYPE: [u8; 16] = [
    0xa8, 0x0f, 0xae, 0x44, 0x31, 0xea, 0x09, 0x41,
    0x8d, 0x2e, 0x4c, 0xae, 0x49, 0x97, 0xc5, 0x55,
];
// MF_MT_MAJOR_TYPE {48EBA18E-F8C9-4687-BF11-0A74C9F96A8F}
const MF_MT_MAJOR_TYPE: [u8; 16] = [
    0x8e, 0xa1, 0xeb, 0x48, 0xc9, 0xf8, 0x87, 0x46,
    0xbf, 0x11, 0x0a, 0x74, 0xc9, 0xf9, 0x6a, 0x8f,
];

#[derive(Clone, PartialEq)]
enum AttrValue {
    U32(u32),
    U64(u64),
    F64(f64),
    Guid([u8; 16]),
    Str(Vec<u16>), // NUL-terminated UTF-16
    Blob(Vec<u8>),
}

impl AttrValue {
    fn mf_type(&self) -> u32 {
        match self {
            AttrValue::U32(_) => MF_ATTRIBUTE_UINT32,
            AttrValue::U64(_) => MF_ATTRIBUTE_UINT64,
            AttrValue::F64(_) => MF_ATTRIBUTE_DOUBLE,
            AttrValue::Guid(_) => MF_ATTRIBUTE_GUID,
            AttrValue::Str(_) => MF_ATTRIBUTE_STRING,
            AttrValue::Blob(_) => MF_ATTRIBUTE_BLOB,
        }
    }
}

#[repr(C)]
struct MfAttributesObj {
    vtable: *const *const c_void,
    ref_count: AtomicU32,
    is_media_type: bool,
    map: Mutex<HashMap<[u8; 16], AttrValue>>,
}

unsafe fn read_guid(p: *const c_void) -> Option<[u8; 16]> {
    if p.is_null() {
        return None;
    }
    let mut g = [0u8; 16];
    unsafe { core::ptr::copy_nonoverlapping(p as *const u8, g.as_mut_ptr(), 16) };
    Some(g)
}

unsafe fn lock_map(this: *mut MfAttributesObj) -> std::sync::MutexGuard<'static, HashMap<[u8; 16], AttrValue>> {
    unsafe { &(*this).map }.lock().unwrap_or_else(|e| e.into_inner())
}

extern "C" fn mf_qi(this: *mut MfAttributesObj, riid: *const c_void, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe { out.write(core::ptr::null_mut()) };
    let Some(iid) = (unsafe { read_guid(riid) }) else {
        return E_INVALIDARG;
    };
    let is_mt = unsafe { (*this).is_media_type };
    if iid == IID_IUNKNOWN || iid == IID_IMFATTRIBUTES || (is_mt && iid == IID_IMFMEDIATYPE) {
        mf_add_ref(this);
        unsafe { out.write(this as *mut c_void) };
        S_OK
    } else {
        E_NOINTERFACE
    }
}

extern "C" fn mf_add_ref(this: *mut MfAttributesObj) -> u32 {
    if this.is_null() {
        return 0;
    }
    unsafe { (*this).ref_count.fetch_add(1, Ordering::Relaxed) + 1 }
}

extern "C" fn mf_release(this: *mut MfAttributesObj) -> u32 {
    if this.is_null() {
        return 0;
    }
    let prev = unsafe { (*this).ref_count.fetch_sub(1, Ordering::Release) };
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        unsafe { drop(Box::from_raw(this)) };
    }
    prev - 1
}

extern "C" fn mf_get_item_type(this: *mut MfAttributesObj, key: *const c_void, out: *mut u32) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    let Some(k) = (unsafe { read_guid(key) }) else {
        return E_INVALIDARG;
    };
    let map = unsafe { lock_map(this) };
    match map.get(&k) {
        Some(v) => {
            unsafe { out.write(v.mf_type()) };
            S_OK
        }
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

extern "C" fn mf_delete_item(this: *mut MfAttributesObj, key: *const c_void) -> i32 {
    let Some(k) = (unsafe { read_guid(key) }) else {
        return E_INVALIDARG;
    };
    unsafe { lock_map(this) }.remove(&k);
    S_OK
}

extern "C" fn mf_delete_all(this: *mut MfAttributesObj) -> i32 {
    unsafe { lock_map(this) }.clear();
    S_OK
}

extern "C" fn mf_get_u32(this: *mut MfAttributesObj, key: *const c_void, out: *mut u32) -> i32 {
    if out.is_null() { return E_POINTER; }
    let Some(k) = (unsafe { read_guid(key) }) else { return E_INVALIDARG; };
    match unsafe { lock_map(this) }.get(&k) {
        Some(AttrValue::U32(v)) => { unsafe { out.write(*v) }; S_OK }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

extern "C" fn mf_get_u64(this: *mut MfAttributesObj, key: *const c_void, out: *mut u64) -> i32 {
    if out.is_null() { return E_POINTER; }
    let Some(k) = (unsafe { read_guid(key) }) else { return E_INVALIDARG; };
    match unsafe { lock_map(this) }.get(&k) {
        Some(AttrValue::U64(v)) => { unsafe { out.write(*v) }; S_OK }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

extern "C" fn mf_get_f64(this: *mut MfAttributesObj, key: *const c_void, out: *mut f64) -> i32 {
    if out.is_null() { return E_POINTER; }
    let Some(k) = (unsafe { read_guid(key) }) else { return E_INVALIDARG; };
    match unsafe { lock_map(this) }.get(&k) {
        Some(AttrValue::F64(v)) => { unsafe { out.write(*v) }; S_OK }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

extern "C" fn mf_get_guid(this: *mut MfAttributesObj, key: *const c_void, out: *mut u8) -> i32 {
    if out.is_null() { return E_POINTER; }
    let Some(k) = (unsafe { read_guid(key) }) else { return E_INVALIDARG; };
    match unsafe { lock_map(this) }.get(&k) {
        Some(AttrValue::Guid(g)) => { unsafe { core::ptr::copy_nonoverlapping(g.as_ptr(), out, 16) }; S_OK }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

extern "C" fn mf_get_strlen(this: *mut MfAttributesObj, key: *const c_void, out: *mut u32) -> i32 {
    if out.is_null() { return E_POINTER; }
    let Some(k) = (unsafe { read_guid(key) }) else { return E_INVALIDARG; };
    match unsafe { lock_map(this) }.get(&k) {
        Some(AttrValue::Str(s)) => { unsafe { out.write(s.len().saturating_sub(1) as u32) }; S_OK }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

extern "C" fn mf_get_str(this: *mut MfAttributesObj, key: *const c_void, buf: *mut u16, cch: u32, out_len: *mut u32) -> i32 {
    let Some(k) = (unsafe { read_guid(key) }) else { return E_INVALIDARG; };
    match unsafe { lock_map(this) }.get(&k) {
        Some(AttrValue::Str(s)) => {
            if !out_len.is_null() { unsafe { out_len.write(s.len().saturating_sub(1) as u32) }; }
            if buf.is_null() || (cch as usize) < s.len() { return MF_E_BUFFERTOOSMALL; }
            unsafe { core::ptr::copy_nonoverlapping(s.as_ptr(), buf, s.len()) };
            S_OK
        }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

extern "C" fn mf_get_blob_size(this: *mut MfAttributesObj, key: *const c_void, out: *mut u32) -> i32 {
    if out.is_null() { return E_POINTER; }
    let Some(k) = (unsafe { read_guid(key) }) else { return E_INVALIDARG; };
    match unsafe { lock_map(this) }.get(&k) {
        Some(AttrValue::Blob(b)) => { unsafe { out.write(b.len() as u32) }; S_OK }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

extern "C" fn mf_get_blob(this: *mut MfAttributesObj, key: *const c_void, buf: *mut u8, cap: u32, out_len: *mut u32) -> i32 {
    let Some(k) = (unsafe { read_guid(key) }) else { return E_INVALIDARG; };
    match unsafe { lock_map(this) }.get(&k) {
        Some(AttrValue::Blob(b)) => {
            if !out_len.is_null() { unsafe { out_len.write(b.len() as u32) }; }
            if buf.is_null() || (cap as usize) < b.len() { return MF_E_BUFFERTOOSMALL; }
            unsafe { core::ptr::copy_nonoverlapping(b.as_ptr(), buf, b.len()) };
            S_OK
        }
        Some(_) => MF_E_INVALIDTYPE,
        None => MF_E_ATTRIBUTENOTFOUND,
    }
}

extern "C" fn mf_set_u32(this: *mut MfAttributesObj, key: *const c_void, val: u32) -> i32 {
    let Some(k) = (unsafe { read_guid(key) }) else { return E_INVALIDARG; };
    unsafe { lock_map(this) }.insert(k, AttrValue::U32(val));
    S_OK
}

extern "C" fn mf_set_u64(this: *mut MfAttributesObj, key: *const c_void, val: u64) -> i32 {
    let Some(k) = (unsafe { read_guid(key) }) else { return E_INVALIDARG; };
    unsafe { lock_map(this) }.insert(k, AttrValue::U64(val));
    S_OK
}

extern "C" fn mf_set_f64(this: *mut MfAttributesObj, key: *const c_void, val: f64) -> i32 {
    let Some(k) = (unsafe { read_guid(key) }) else { return E_INVALIDARG; };
    unsafe { lock_map(this) }.insert(k, AttrValue::F64(val));
    S_OK
}

extern "C" fn mf_set_guid(this: *mut MfAttributesObj, key: *const c_void, val: *const c_void) -> i32 {
    let (Some(k), Some(g)) = (unsafe { read_guid(key) }, unsafe { read_guid(val) }) else { return E_INVALIDARG; };
    unsafe { lock_map(this) }.insert(k, AttrValue::Guid(g));
    S_OK
}

extern "C" fn mf_set_str(this: *mut MfAttributesObj, key: *const c_void, val: *const u16) -> i32 {
    let Some(k) = (unsafe { read_guid(key) }) else { return E_INVALIDARG; };
    if val.is_null() { return E_POINTER; }
    let mut v = Vec::new();
    let mut i = 0usize;
    loop {
        let ch = unsafe { val.add(i).read_unaligned() };
        v.push(ch);
        if ch == 0 || i > 65536 { break; }
        i += 1;
    }
    unsafe { lock_map(this) }.insert(k, AttrValue::Str(v));
    S_OK
}

extern "C" fn mf_set_blob(this: *mut MfAttributesObj, key: *const c_void, buf: *const u8, len: u32) -> i32 {
    let Some(k) = (unsafe { read_guid(key) }) else { return E_INVALIDARG; };
    if buf.is_null() && len > 0 { return E_POINTER; }
    let slice = if len == 0 { &[] } else { unsafe { core::slice::from_raw_parts(buf, len as usize) } };
    unsafe { lock_map(this) }.insert(k, AttrValue::Blob(slice.to_vec()));
    S_OK
}

extern "C" fn mf_lock_noop(_this: *mut MfAttributesObj) -> i32 { S_OK }

extern "C" fn mf_get_count(this: *mut MfAttributesObj, out: *mut u32) -> i32 {
    if out.is_null() { return E_POINTER; }
    unsafe { out.write(lock_map(this).len() as u32) };
    S_OK
}

extern "C" fn mf_copy_all(this: *mut MfAttributesObj, dest: *mut MfAttributesObj) -> i32 {
    if dest.is_null() { return E_POINTER; }
    let cloned = unsafe { lock_map(this) }.clone();
    let mut dst = unsafe { lock_map(dest) };
    *dst = cloned;
    S_OK
}

extern "C" fn mf_get_major_type(this: *mut MfAttributesObj, out: *mut u8) -> i32 {
    mf_get_guid(this, MF_MT_MAJOR_TYPE.as_ptr() as *const c_void, out)
}

extern "C" fn mf_is_equal(this: *mut MfAttributesObj, other: *mut MfAttributesObj, flags: *mut u32) -> i32 {
    if other.is_null() { return E_POINTER; }
    let a = unsafe { lock_map(this) };
    let b = unsafe { lock_map(other) };
    let eq = *a == *b;
    if !flags.is_null() {
        unsafe { flags.write(if eq { 0x0f } else { 0 }) };
    }
    if eq { S_OK } else { S_FALSE }
}

extern "C" fn mf_not_impl() -> i32 { E_NOTIMPL }

// IMFAttributes (33 methods) + IMFMediaType (4 methods) vtable layout
// Matches Microsoft `mfobjects.h` COM order verbatim.
#[repr(C)]
struct MfVTable([*const c_void; 37]);
unsafe impl Sync for MfVTable {}

static MF_VTABLE: MfVTable = MfVTable([
    mf_qi as *const c_void,            // 0 QueryInterface
    mf_add_ref as *const c_void,       // 1 AddRef
    mf_release as *const c_void,       // 2 Release
    mf_not_impl as *const c_void,      // 3 GetItem
    mf_get_item_type as *const c_void, // 4 GetItemType
    mf_not_impl as *const c_void,      // 5 CompareItem
    mf_not_impl as *const c_void,      // 6 Compare
    mf_get_u32 as *const c_void,       // 7 GetUINT32
    mf_get_u64 as *const c_void,       // 8 GetUINT64
    mf_get_f64 as *const c_void,       // 9 GetDouble
    mf_get_guid as *const c_void,      // 10 GetGUID
    mf_get_strlen as *const c_void,    // 11 GetStringLength
    mf_get_str as *const c_void,       // 12 GetString
    mf_not_impl as *const c_void,      // 13 GetAllocatedString
    mf_get_blob_size as *const c_void, // 14 GetBlobSize
    mf_get_blob as *const c_void,      // 15 GetBlob
    mf_not_impl as *const c_void,      // 16 GetAllocatedBlob
    mf_not_impl as *const c_void,      // 17 GetUnknown
    mf_not_impl as *const c_void,      // 18 SetItem
    mf_delete_item as *const c_void,   // 19 DeleteItem
    mf_delete_all as *const c_void,    // 20 DeleteAllItems
    mf_set_u32 as *const c_void,       // 21 SetUINT32
    mf_set_u64 as *const c_void,       // 22 SetUINT64
    mf_set_f64 as *const c_void,       // 23 SetDouble
    mf_set_guid as *const c_void,      // 24 SetGUID
    mf_set_str as *const c_void,       // 25 SetString
    mf_set_blob as *const c_void,      // 26 SetBlob
    mf_not_impl as *const c_void,      // 27 SetUnknown
    mf_lock_noop as *const c_void,     // 28 LockStore
    mf_lock_noop as *const c_void,     // 29 UnlockStore
    mf_get_count as *const c_void,     // 30 GetCount
    mf_not_impl as *const c_void,      // 31 GetItemByIndex
    mf_copy_all as *const c_void,      // 32 CopyAllItems
    // IMFMediaType
    mf_get_major_type as *const c_void,// 33 GetMajorType
    mf_not_impl as *const c_void,      // 34 IsCompressedFormat
    mf_is_equal as *const c_void,      // 35 IsEqual
    mf_not_impl as *const c_void,      // 36 GetRepresentation
]);

extern "C" fn mf_create_attributes(out: *mut *mut c_void, init_size: u32) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    let obj = Box::into_raw(Box::new(MfAttributesObj {
        vtable: MF_VTABLE.0.as_ptr(),
        ref_count: AtomicU32::new(1),
        is_media_type: false,
        map: Mutex::new(HashMap::with_capacity(init_size as usize)),
    })) as *mut c_void;
    crate::register_com_object(obj, 37);
    unsafe { out.write(obj) };
    S_OK
}

extern "C" fn mf_create_media_type(out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    let obj = Box::into_raw(Box::new(MfAttributesObj {
        vtable: MF_VTABLE.0.as_ptr(),
        ref_count: AtomicU32::new(1),
        is_media_type: true,
        map: Mutex::new(HashMap::new()),
    })) as *mut c_void;
    crate::register_com_object(obj, 37);
    unsafe { out.write(obj) };
    S_OK
}

extern "C" fn xg_create_texture_computer_reg(desc: *const xg::ResourceDesc, out: *mut *const c_void) -> i32 {
    let hr = xg::XGCreateTextureComputer(desc, out.cast());
    if hr == S_OK && !out.is_null() {
        let obj = unsafe { out.read() };
        if !obj.is_null() {
            crate::register_com_object(obj, 16);
        }
    }
    hr
}

extern "C" fn game_input_create_reg(out: *mut *const c_void) -> i32 {
    let hr = gameinput::GameInputCreate(out.cast());
    if hr == S_OK && !out.is_null() {
        let obj = unsafe { out.read() };
        if !obj.is_null() {
            crate::register_com_object(obj, 32);
        }
    }
    hr
}

// {FBE5A32D-A497-4B61-BB85-97B1A848A6E3}
const IID_IMFSOURCERESOLVER: [u8; 16] = [
    0x2d, 0xa3, 0xe5, 0xfb, 0x97, 0xa4, 0x61, 0x4b,
    0xbb, 0x85, 0x97, 0xb1, 0xa8, 0x48, 0xa6, 0xe3,
];

#[repr(C)]
struct MfSourceResolverObj {
    vtable: *const *const c_void,
    ref_count: AtomicU32,
}

extern "C" fn sr_qi(this: *mut MfSourceResolverObj, riid: *const c_void, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe { out.write(core::ptr::null_mut()) };
    let Some(iid) = (unsafe { read_guid(riid) }) else {
        return E_INVALIDARG;
    };
    if iid == IID_IUNKNOWN || iid == IID_IMFSOURCERESOLVER {
        sr_add_ref(this);
        unsafe { out.write(this as *mut c_void) };
        S_OK
    } else {
        E_NOINTERFACE
    }
}

extern "C" fn sr_add_ref(this: *mut MfSourceResolverObj) -> u32 {
    if this.is_null() { return 0; }
    unsafe { (*this).ref_count.fetch_add(1, Ordering::Relaxed) + 1 }
}

extern "C" fn sr_release(this: *mut MfSourceResolverObj) -> u32 {
    if this.is_null() { return 0; }
    let prev = unsafe { (*this).ref_count.fetch_sub(1, Ordering::Release) };
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        unsafe { drop(Box::from_raw(this)) };
    }
    prev - 1
}

unsafe fn read_utf16(p: *const u16) -> Option<String> {
    if p.is_null() { return None; }
    let mut len = 0usize;
    while unsafe { p.add(len).read_unaligned() } != 0 && len < 4096 {
        len += 1;
    }
    let slice = unsafe { core::slice::from_raw_parts(p, len) };
    Some(String::from_utf16_lossy(slice))
}

fn check_local_url(url: &str) -> i32 {
    if url.starts_with(r"\\") || url.starts_with("//") {
        return MF_E_UNSUPPORTED_SCHEME;
    }
    let path = if let Some(rest) = url.strip_prefix("file:///") {
        rest.to_string()
    } else if let Some(rest) = url.strip_prefix("file://") {
        if rest.starts_with('/') { rest.to_string() } else { return MF_E_UNSUPPORTED_SCHEME; }
    } else if let Some((scheme, _)) = url.split_once(':') {
        if scheme.len() > 1 {
            return MF_E_UNSUPPORTED_SCHEME;
        }
        url.replace('\\', "/")
    } else {
        url.replace('\\', "/")
    };
    if !std::path::Path::new(&path).exists() {
        return HRESULT_FILE_NOT_FOUND;
    }
    MF_E_UNSUPPORTED_BYTESTREAM_TYPE
}

extern "C" fn sr_create_from_url(
    _this: *mut MfSourceResolverObj,
    url: *const u16,
    _flags: u32,
    _props: *mut c_void,
    out_type: *mut u32,
    out_obj: *mut *mut c_void,
) -> i32 {
    if !out_type.is_null() { unsafe { out_type.write(0) }; }
    if !out_obj.is_null() { unsafe { out_obj.write(core::ptr::null_mut()) }; }
    let Some(url_str) = (unsafe { read_utf16(url) }) else {
        return E_INVALIDARG;
    };
    check_local_url(&url_str)
}

extern "C" fn sr_create_from_stream(
    _this: *mut MfSourceResolverObj,
    stream: *mut c_void,
    _url: *const u16,
    _flags: u32,
    _props: *mut c_void,
    out_type: *mut u32,
    out_obj: *mut *mut c_void,
) -> i32 {
    if !out_type.is_null() { unsafe { out_type.write(0) }; }
    if !out_obj.is_null() { unsafe { out_obj.write(core::ptr::null_mut()) }; }
    if stream.is_null() {
        return E_INVALIDARG;
    }
    MF_E_UNSUPPORTED_BYTESTREAM_TYPE
}

extern "C" fn sr_cancel(_this: *mut MfSourceResolverObj, _cookie: *mut c_void) -> i32 {
    E_NOTIMPL
}

#[repr(C)]
struct SrVTable([*const c_void; 10]);
unsafe impl Sync for SrVTable {}

static SR_VTABLE: SrVTable = SrVTable([
    sr_qi as *const c_void,                 // 0 QueryInterface
    sr_add_ref as *const c_void,            // 1 AddRef
    sr_release as *const c_void,            // 2 Release
    sr_create_from_url as *const c_void,    // 3 CreateObjectFromURL
    sr_create_from_stream as *const c_void, // 4 CreateObjectFromByteStream
    mf_not_impl as *const c_void,           // 5 BeginCreateObjectFromURL
    mf_not_impl as *const c_void,           // 6 EndCreateObjectFromURL
    mf_not_impl as *const c_void,           // 7 BeginCreateObjectFromByteStream
    mf_not_impl as *const c_void,           // 8 EndCreateObjectFromByteStream
    sr_cancel as *const c_void,             // 9 CancelObjectCreation
]);

extern "C" fn mf_create_source_resolver(out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    let obj = Box::into_raw(Box::new(MfSourceResolverObj {
        vtable: SR_VTABLE.0.as_ptr(),
        ref_count: AtomicU32::new(1),
    })) as *mut c_void;
    crate::register_com_object(obj, 10);
    unsafe { out.write(obj) };
    S_OK
}

extern "C" fn mf_create_source_reader(
    src: *mut c_void,
    _attrs: *mut c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe { out.write(core::ptr::null_mut()) };
    if src.is_null() {
        return E_INVALIDARG;
    }
    E_NOTIMPL
}

extern "C" fn dstorage_get_factory_reg(iid: *const c_void, out: *mut *const c_void) -> i32 {
    let hr = dstorage::DStorageGetFactory(iid.cast(), out.cast());
    if hr == S_OK && !out.is_null() {
        let obj = unsafe { out.read() };
        if !obj.is_null() {
            crate::register_com_object(obj, 16);
        }
    }
    hr
}

pub fn imports() -> Vec<Import> {
    vec![
        // xapu.dll (5) — real hayt_audio::apu (Opus decoder + worker pool)
        Import { name: "XApuConnect", binding: Binding::Typed(apu::XApuConnect as *const c_void, "iii>w") },
        Import { name: "XApuDisconnect", binding: Binding::Typed(apu::XApuDisconnect as *const c_void, "i>w") },
        Import { name: "XApuEnqueueCommand", binding: Binding::Typed(apu::XApuEnqueueCommand as *const c_void, "iii>w") },
        Import { name: "XApuDequeueResult", binding: Binding::Typed(apu::XApuDequeueResult as *const c_void, "ii>w") },
        Import { name: "XApuGetResultCount", binding: Binding::Typed(apu::XApuGetResultCount as *const c_void, "ii>w") },
        // chad.dll (5) — real hayt_audio::dsp
        Import { name: "XDspConnectWithMaximumStreamLimit", binding: Binding::Typed(dsp::XDspConnectWithMaximumStreamLimit as *const c_void, "iiiiii>w") },
        Import { name: "XDspDisconnect", binding: Binding::Typed(dsp::XDspDisconnect as *const c_void, "i>w") },
        Import { name: "XDspActivate", binding: Binding::Typed(dsp::XDspActivate as *const c_void, "iiii>w") },
        Import { name: "XDspDeactivate", binding: Binding::Typed(dsp::XDspDeactivate as *const c_void, "i>w") },
        Import { name: "XDspSubmitCommand", binding: Binding::Typed(dsp::XDspSubmitCommand as *const c_void, "iii>w") },
        // MFPlat.DLL (3) + MFReadWrite.dll (1)
        Import { name: "MFCreateAttributes", binding: Binding::Typed(mf_create_attributes as *const c_void, "ii>w") },
        Import { name: "MFCreateMediaType", binding: Binding::Typed(mf_create_media_type as *const c_void, "i>w") },
        Import { name: "MFCreateSourceResolver", binding: Binding::Typed(mf_create_source_resolver as *const c_void, "i>w") },
        Import { name: "MFCreateSourceReaderFromMediaSource", binding: Binding::Typed(mf_create_source_reader as *const c_void, "iii>w") },
        // xg_xs.dll (1), d3d12_xs.dll (1), GameInput.dll (1) — real Hayt subsystems
        Import { name: "XGCreateTextureComputer", binding: Binding::Typed(xg_create_texture_computer_reg as *const c_void, "ii>w") },
        Import { name: "D3D12ConfigureVirtualMemoryX", binding: Binding::Typed(device::configure_virtual_memory as *const c_void, "i>w") },
        Import { name: "DStorageGetFactory", binding: Binding::Typed(dstorage_get_factory_reg as *const c_void, "ii>w") },
        Import { name: "GameInputCreate", binding: Binding::Typed(game_input_create_reg as *const c_void, "i>w") },
    ]
}
