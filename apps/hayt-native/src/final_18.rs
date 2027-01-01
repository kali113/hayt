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
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU32, Ordering};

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
const MF_E_INVALIDSTREAMNUMBER: i32 = 0xC00D_36B3_u32 as i32;
const MF_E_NO_MORE_TYPES: i32 = 0xC00D_36B9_u32 as i32;
const MF_E_NOT_INITIALIZED: i32 = 0xC00D_36B6_u32 as i32;
const MF_VIDEO_FORMAT_NV12: [u8; 16] = [
    0x4e, 0x56, 0x31, 0x32, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];
const MF_VIDEO_FORMAT_RGB32: [u8; 16] = [
    0x16, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];
const MF_AUDIO_FORMAT_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];
const MF_MT_DEFAULT_STRIDE: [u8; 16] = [
    0x48, 0x4e, 0x4b, 0x64, 0x02, 0x1e, 0x16, 0x45,
    0xb0, 0xeb, 0xc0, 0x1c, 0xa9, 0xd4, 0x9a, 0xc6,
];
const MF_MT_AUDIO_BLOCK_ALIGNMENT: [u8; 16] = [
    0x30, 0xe2, 0x2d, 0x32, 0xeb, 0x9e, 0xbd, 0x43,
    0xab, 0x7a, 0xff, 0x41, 0x22, 0x51, 0x54, 0x1d,
];
const MF_MT_AUDIO_AVG_BYTES_PER_SECOND: [u8; 16] = [
    0xc8, 0x75, 0xab, 0x1a, 0xef, 0xcf, 0x1c, 0x45,
    0xab, 0x95, 0xac, 0x03, 0x4b, 0x8e, 0x17, 0x31,
];
const MF_PD_DURATION: [u8; 16] = [
    0x33, 0x0d, 0x99, 0x6c, 0x8e, 0xbb, 0x7a, 0x47,
    0x85, 0x98, 0x0d, 0x5d, 0x96, 0xfc, 0xd8, 0x8a,
];
const MF_SOURCE_READER_ALL_STREAMS: u32 = 0xFFFF_FFFE;
const MF_SOURCE_READER_ANY_STREAM: u32 = 0xFFFF_FFFE;
const MF_SOURCE_READER_MEDIASOURCE: u32 = 0xFFFF_FFFF;
const MF_E_INVALIDREQUEST: i32 = 0xC00D_36B2_u32 as i32;
const MF_E_UNSUPPORTED_SERVICE: i32 = 0xC00D_36BA_u32 as i32;
const MF_E_OPERATION_CANCELLED: i32 = 0xC00D_36ED_u32 as i32;
const E_FAIL: i32 = 0x8000_4005_u32 as i32;
const HRESULT_FILE_NOT_FOUND: i32 = 0x8007_0002_u32 as i32;

const MF_OBJECT_MEDIASOURCE: u32 = 0;
const MF_SOURCE_READER_FIRST_VIDEO_STREAM: u32 = 0xFFFF_FFFC;
const MF_SOURCE_READER_FIRST_AUDIO_STREAM: u32 = 0xFFFF_FFFD;
const MF_SOURCE_READERF_ENDOFSTREAM: u32 = 0x2;

// MF_ATTRIBUTE_TYPE values
const MF_ATTRIBUTE_UINT32: u32 = 19; // VT_UI4
const MF_ATTRIBUTE_UINT64: u32 = 21; // VT_UI8
const MF_ATTRIBUTE_DOUBLE: u32 = 5;  // VT_R8
const MF_ATTRIBUTE_GUID: u32 = 72;   // VT_CLSID
const MF_ATTRIBUTE_STRING: u32 = 31; // VT_LPWSTR
const MF_ATTRIBUTE_BLOB: u32 = 0x1011; // VT_VECTOR | VT_UI1
const MF_ATTRIBUTE_IUNKNOWN: u32 = 13; // VT_UNKNOWN

// Well-known GUIDs (little-endian bytes)
const MF_SOURCE_READER_ASYNC_CALLBACK: [u8; 16] = [
    0xac, 0xbe, 0x3d, 0x1e, 0x43, 0xbb, 0x35, 0x4c,
    0xb5, 0x07, 0xcd, 0x64, 0x44, 0x64, 0xc9, 0x65,
];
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
// MF_MT_SUBTYPE {F7E34C9A-42E8-4714-B74B-CB29D72C35E5}
const MF_MT_SUBTYPE: [u8; 16] = [
    0x9a, 0x4c, 0xe3, 0xf7, 0xe8, 0x42, 0x14, 0x47,
    0xb7, 0x4b, 0xcb, 0x29, 0xd7, 0x2c, 0x35, 0xe5,
];
// MF_MT_FRAME_SIZE {1652C33D-D6B2-4012-B834-72030849A37D}
const MF_MT_FRAME_SIZE: [u8; 16] = [
    0x3d, 0xc3, 0x52, 0x16, 0xb2, 0xd6, 0x12, 0x40,
    0xb8, 0x34, 0x72, 0x03, 0x08, 0x49, 0xa3, 0x7d,
];
// MF_MT_AUDIO_NUM_CHANNELS {37E48BF5-645E-4C5B-89DE-ADA9E29B696A}
const MF_MT_AUDIO_NUM_CHANNELS: [u8; 16] = [
    0xf5, 0x8b, 0xe4, 0x37, 0x5e, 0x64, 0x5b, 0x4c,
    0x89, 0xde, 0xad, 0xa9, 0xe2, 0x9b, 0x69, 0x6a,
];
// MF_MT_AUDIO_SAMPLES_PER_SECOND {5FAEEAE7-0290-4C31-9E8A-C534F68D9DBA}
const MF_MT_AUDIO_SAMPLES_PER_SECOND: [u8; 16] = [
    0xe7, 0xea, 0xae, 0x5f, 0x90, 0x02, 0x31, 0x4c,
    0x9e, 0x8a, 0xc5, 0x34, 0xf6, 0x8d, 0x9d, 0xba,
];
// MF_MT_AUDIO_BITS_PER_SAMPLE {F2DEB57F-40FA-4764-AA33-ED4F2D1FF669}
const MF_MT_AUDIO_BITS_PER_SAMPLE: [u8; 16] = [
    0x7f, 0xb5, 0xde, 0xf2, 0xfa, 0x40, 0x64, 0x47,
    0xaa, 0x33, 0xed, 0x4f, 0x2d, 0x1f, 0xf6, 0x69,
];
// MFMediaType_Video {73646976-0000-0010-8000-00AA00389B71}
const MF_MEDIA_TYPE_VIDEO: [u8; 16] = [
    0x76, 0x69, 0x64, 0x73, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];
// MFMediaType_Audio {73647561-0000-0010-8000-00AA00389B71}
const MF_MEDIA_TYPE_AUDIO: [u8; 16] = [
    0x61, 0x75, 0x64, 0x73, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];
// MFVideoFormat_ARGB32 {00000015-0000-0010-8000-00AA00389B71} (BGRA bytes on LE)
const MF_VIDEO_FORMAT_ARGB32: [u8; 16] = [
    0x15, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];
// MFAudioFormat_PCM {00000001-0000-0010-8000-00AA00389B71}
const MF_AUDIO_FORMAT_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
];
// {279A808D-AEC7-40C8-9C6B-A6B492C78A66}
const IID_IMFMEDIASOURCE: [u8; 16] = [
    0x8d, 0x80, 0x9a, 0x27, 0xc7, 0xae, 0xc8, 0x40,
    0x9c, 0x6b, 0xa6, 0xb4, 0x92, 0xc7, 0x8a, 0x66,
];
// {70AE66F2-C809-4E4F-8915-BDCB406B7993}
const IID_IMFSOURCEREADER: [u8; 16] = [
    0xf2, 0x66, 0xae, 0x70, 0x09, 0xc8, 0x4f, 0x4e,
    0x89, 0x15, 0xbd, 0xcb, 0x40, 0x6b, 0x79, 0x93,
];
// {C40A00F2-B93A-4D80-AE8C-5A1C634F58E4}
const IID_IMFSAMPLE: [u8; 16] = [
    0xf2, 0x00, 0x0a, 0xc4, 0x3a, 0xb9, 0x80, 0x4d,
    0xae, 0x8c, 0x5a, 0x1c, 0x63, 0x4f, 0x58, 0xe4,
];
// {045FA593-8799-42B8-BC8D-8968C6453507}
const IID_IMFMEDIABUFFER: [u8; 16] = [
    0x93, 0xa5, 0x5f, 0x04, 0x99, 0x87, 0xb8, 0x42,
    0xbc, 0x8d, 0x89, 0x68, 0xc6, 0x45, 0x35, 0x07,
];

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn avf_open(
        path: *const core::ffi::c_char,
        out_w: *mut i32,
        out_h: *mut i32,
        out_has_video: *mut i32,
        out_has_audio: *mut i32,
        out_audio_rate: *mut i32,
        out_audio_ch: *mut i32,
        out_duration_100ns: *mut i64,
    ) -> *mut c_void;
    fn avf_read_sample(
        handle: *mut c_void,
        stream_idx: i32,
        out_data: *mut *mut u8,
        out_len: *mut u32,
        out_ts_100ns: *mut i64,
        out_dur_100ns: *mut i64,
    ) -> i32;
    fn avf_set_format(handle: *mut c_void, stream_idx: i32, format: i32) -> i32;
    fn avf_free_buffer(ptr: *mut u8);
    fn avf_close(handle: *mut c_void);
    fn avf_seek(handle: *mut c_void, pos_100ns: i64) -> i32;
}

struct AvfShared {
    handle: Mutex<*mut c_void>,
    width: i32,
    height: i32,
    has_video: bool,
    has_audio: bool,
    audio_rate: i32,
    audio_channels: i32,
    duration_100ns: i64,
    /// Video: 0 BGRA, 1 NV12. Audio: 0 int16, 1 float32.
    video_format: AtomicU32,
    audio_format: AtomicU32,
    /// Where each stream is, to pick one for "any stream".
    video_next: AtomicI64,
    audio_next: AtomicI64,
    /// The copy of a byte stream, deleted with the source.
    _temp: Option<tempfile::TempPath>,
}

unsafe impl Send for AvfShared {}
unsafe impl Sync for AvfShared {}

impl Drop for AvfShared {
    fn drop(&mut self) {
        let mut guard = self.handle.lock().unwrap_or_else(|e| e.into_inner());
        let h = *guard;
        if !h.is_null() {
            *guard = core::ptr::null_mut();
            #[cfg(target_os = "macos")]
            unsafe {
                avf_close(h);
            }
        }
    }
}

#[repr(C)]
struct MfMediaBufferObj {
    vtable: *const *const c_void,
    ref_count: AtomicU32,
    data: *mut u8,
    max_len: u32,
    cur_len: u32,
}

extern "C" fn mb_qi(this: *mut MfMediaBufferObj, riid: *const c_void, out: *mut *mut c_void) -> i32 {
    if out.is_null() { return E_POINTER; }
    unsafe { out.write(core::ptr::null_mut()) };
    let Some(iid) = (unsafe { read_guid(riid) }) else { return E_INVALIDARG; };
    if iid == IID_IUNKNOWN || iid == IID_IMFMEDIABUFFER {
        mb_add_ref(this);
        unsafe { out.write(this as *mut c_void) };
        S_OK
    } else {
        E_NOINTERFACE
    }
}

extern "C" fn mb_add_ref(this: *mut MfMediaBufferObj) -> u32 {
    if this.is_null() { return 0; }
    unsafe { (*this).ref_count.fetch_add(1, Ordering::Relaxed) + 1 }
}

extern "C" fn mb_release(this: *mut MfMediaBufferObj) -> u32 {
    if this.is_null() { return 0; }
    let prev = unsafe { (*this).ref_count.fetch_sub(1, Ordering::Release) };
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        unsafe {
            let b = Box::from_raw(this);
            if !b.data.is_null() {
                #[cfg(target_os = "macos")]
                avf_free_buffer(b.data);
            }
        }
    }
    prev - 1
}

extern "C" fn mb_lock(
    this: *mut MfMediaBufferObj,
    out_ptr: *mut *mut u8,
    out_max: *mut u32,
    out_cur: *mut u32,
) -> i32 {
    if out_ptr.is_null() { return E_POINTER; }
    unsafe {
        out_ptr.write((*this).data);
        if !out_max.is_null() { out_max.write((*this).max_len); }
        if !out_cur.is_null() { out_cur.write((*this).cur_len); }
    }
    S_OK
}

extern "C" fn mb_unlock(_this: *mut MfMediaBufferObj) -> i32 { S_OK }

extern "C" fn mb_get_cur_len(this: *mut MfMediaBufferObj, out: *mut u32) -> i32 {
    if out.is_null() { return E_POINTER; }
    unsafe { out.write((*this).cur_len) };
    S_OK
}

extern "C" fn mb_set_cur_len(this: *mut MfMediaBufferObj, len: u32) -> i32 {
    unsafe {
        if len > (*this).max_len { return E_INVALIDARG; }
        (*this).cur_len = len;
    }
    S_OK
}

extern "C" fn mb_get_max_len(this: *mut MfMediaBufferObj, out: *mut u32) -> i32 {
    if out.is_null() { return E_POINTER; }
    unsafe { out.write((*this).max_len) };
    S_OK
}

#[repr(C)]
struct MbVTable([*const c_void; 8]);
unsafe impl Sync for MbVTable {}

static MB_VTABLE: MbVTable = MbVTable([
    mb_qi as *const c_void,          // 0 QueryInterface
    mb_add_ref as *const c_void,     // 1 AddRef
    mb_release as *const c_void,     // 2 Release
    mb_lock as *const c_void,        // 3 Lock
    mb_unlock as *const c_void,      // 4 Unlock
    mb_get_cur_len as *const c_void, // 5 GetCurrentLength
    mb_set_cur_len as *const c_void, // 6 SetCurrentLength
    mb_get_max_len as *const c_void, // 7 GetMaxLength
]);

#[repr(C)]
struct MfSampleObj {
    vtable: *const *const c_void,
    ref_count: AtomicU32,
    timestamp_100ns: i64,
    duration_100ns: i64,
    buffer: *mut MfMediaBufferObj,
}

extern "C" fn smp_qi(this: *mut MfSampleObj, riid: *const c_void, out: *mut *mut c_void) -> i32 {
    if out.is_null() { return E_POINTER; }
    unsafe { out.write(core::ptr::null_mut()) };
    let Some(iid) = (unsafe { read_guid(riid) }) else { return E_INVALIDARG; };
    if iid == IID_IUNKNOWN || iid == IID_IMFSAMPLE {
        smp_add_ref(this);
        unsafe { out.write(this as *mut c_void) };
        S_OK
    } else {
        E_NOINTERFACE
    }
}

extern "C" fn smp_add_ref(this: *mut MfSampleObj) -> u32 {
    if this.is_null() { return 0; }
    unsafe { (*this).ref_count.fetch_add(1, Ordering::Relaxed) + 1 }
}

extern "C" fn smp_release(this: *mut MfSampleObj) -> u32 {
    if this.is_null() { return 0; }
    let prev = unsafe { (*this).ref_count.fetch_sub(1, Ordering::Release) };
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        unsafe {
            let s = Box::from_raw(this);
            if !s.buffer.is_null() {
                mb_release(s.buffer);
            }
        }
    }
    prev - 1
}

extern "C" fn smp_get_time(this: *mut MfSampleObj, out: *mut i64) -> i32 {
    if out.is_null() { return E_POINTER; }
    unsafe { out.write((*this).timestamp_100ns) };
    S_OK
}

extern "C" fn smp_set_time(this: *mut MfSampleObj, ts: i64) -> i32 {
    unsafe { (*this).timestamp_100ns = ts };
    S_OK
}

extern "C" fn smp_get_duration(this: *mut MfSampleObj, out: *mut i64) -> i32 {
    if out.is_null() { return E_POINTER; }
    unsafe { out.write((*this).duration_100ns) };
    S_OK
}

extern "C" fn smp_set_duration(this: *mut MfSampleObj, duration: i64) -> i32 {
    unsafe { (*this).duration_100ns = duration };
    S_OK
}

extern "C" fn smp_contiguous(this: *mut MfSampleObj, out: *mut *mut c_void) -> i32 {
    smp_get_buf_by_idx(this, 0, out)
}

extern "C" fn smp_get_buf_count(this: *mut MfSampleObj, out: *mut u32) -> i32 {
    if out.is_null() { return E_POINTER; }
    unsafe { out.write(if (*this).buffer.is_null() { 0 } else { 1 }) };
    S_OK
}

extern "C" fn smp_get_buf_by_idx(this: *mut MfSampleObj, idx: u32, out: *mut *mut c_void) -> i32 {
    if out.is_null() { return E_POINTER; }
    unsafe { out.write(core::ptr::null_mut()) };
    if idx != 0 || unsafe { (*this).buffer.is_null() } {
        return E_INVALIDARG;
    }
    let b = unsafe { (*this).buffer };
    mb_add_ref(b);
    unsafe { out.write(b as *mut c_void) };
    S_OK
}

extern "C" fn smp_get_total_len(this: *mut MfSampleObj, out: *mut u32) -> i32 {
    if out.is_null() { return E_POINTER; }
    let b = unsafe { (*this).buffer };
    if b.is_null() {
        unsafe { out.write(0) };
        S_OK
    } else {
        mb_get_cur_len(b, out)
    }
}

#[repr(C)]
struct SmpVTable([*const c_void; 47]);
unsafe impl Sync for SmpVTable {}

static SMP_VTABLE: SmpVTable = SmpVTable([
    smp_qi as *const c_void,           // 0 QueryInterface
    smp_add_ref as *const c_void,      // 1 AddRef
    smp_release as *const c_void,      // 2 Release
    mf_not_impl as *const c_void,      // 3..32 IMFAttributes
    mf_not_impl as *const c_void,      // 4
    mf_not_impl as *const c_void,      // 5
    mf_not_impl as *const c_void,      // 6
    mf_not_impl as *const c_void,      // 7
    mf_not_impl as *const c_void,      // 8
    mf_not_impl as *const c_void,      // 9
    mf_not_impl as *const c_void,      // 10
    mf_not_impl as *const c_void,      // 11
    mf_not_impl as *const c_void,      // 12
    mf_not_impl as *const c_void,      // 13
    mf_not_impl as *const c_void,      // 14
    mf_not_impl as *const c_void,      // 15
    mf_not_impl as *const c_void,      // 16
    mf_not_impl as *const c_void,      // 17
    mf_not_impl as *const c_void,      // 18
    mf_not_impl as *const c_void,      // 19
    mf_not_impl as *const c_void,      // 20
    mf_not_impl as *const c_void,      // 21
    mf_not_impl as *const c_void,      // 22
    mf_not_impl as *const c_void,      // 23
    mf_not_impl as *const c_void,      // 24
    mf_not_impl as *const c_void,      // 25
    mf_not_impl as *const c_void,      // 26
    mf_not_impl as *const c_void,      // 27
    mf_not_impl as *const c_void,      // 28
    mf_not_impl as *const c_void,      // 29
    mf_not_impl as *const c_void,      // 30
    mf_not_impl as *const c_void,      // 31
    mf_not_impl as *const c_void,      // 32
    mf_not_impl as *const c_void,      // 33 GetSampleFlags
    mf_not_impl as *const c_void,      // 34 SetSampleFlags
    smp_get_time as *const c_void,     // 35 GetSampleTime
    smp_set_time as *const c_void,     // 36 SetSampleTime
    smp_get_duration as *const c_void, // 37 GetSampleDuration
    smp_set_duration as *const c_void, // 38 SetSampleDuration
    smp_get_buf_count as *const c_void,// 39 GetBufferCount
    smp_get_buf_by_idx as *const c_void,// 40 GetBufferByIndex
    smp_contiguous as *const c_void,   // 41 ConvertToContiguousBuffer (the single buffer)
    mf_not_impl as *const c_void,      // 42 AddBuffer
    mf_not_impl as *const c_void,      // 43 RemoveBufferByIndex
    mf_not_impl as *const c_void,      // 44 RemoveAllBuffers
    smp_get_total_len as *const c_void,// 45 GetTotalLength
    mf_not_impl as *const c_void,      // 46 CopyToBuffer
]);

#[repr(C)]
struct MfMediaSourceObj {
    vtable: *const *const c_void,
    ref_count: AtomicU32,
    shared: std::sync::Arc<AvfShared>,
}

extern "C" fn ms_qi(this: *mut MfMediaSourceObj, riid: *const c_void, out: *mut *mut c_void) -> i32 {
    if out.is_null() { return E_POINTER; }
    unsafe { out.write(core::ptr::null_mut()) };
    let Some(iid) = (unsafe { read_guid(riid) }) else { return E_INVALIDARG; };
    if iid == IID_IUNKNOWN || iid == IID_IMFMEDIASOURCE {
        ms_add_ref(this);
        unsafe { out.write(this as *mut c_void) };
        S_OK
    } else {
        E_NOINTERFACE
    }
}

extern "C" fn ms_add_ref(this: *mut MfMediaSourceObj) -> u32 {
    if this.is_null() { return 0; }
    unsafe { (*this).ref_count.fetch_add(1, Ordering::Relaxed) + 1 }
}

extern "C" fn ms_release(this: *mut MfMediaSourceObj) -> u32 {
    if this.is_null() { return 0; }
    let prev = unsafe { (*this).ref_count.fetch_sub(1, Ordering::Release) };
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        unsafe { drop(Box::from_raw(this)) };
    }
    prev - 1
}

extern "C" fn ms_shutdown(this: *mut MfMediaSourceObj) -> i32 {
    if this.is_null() { return E_INVALIDARG; }
    let shared = unsafe { &(*this).shared };
    let mut guard = shared.handle.lock().unwrap_or_else(|e| e.into_inner());
    let h = *guard;
    if !h.is_null() {
        *guard = core::ptr::null_mut();
        #[cfg(target_os = "macos")]
        unsafe {
            avf_close(h);
        }
    }
    S_OK
}

extern "C" fn ms_get_characteristics(_this: *mut MfMediaSourceObj, out: *mut u32) -> i32 {
    if out.is_null() { return E_POINTER; }
    // MFMEDIASOURCE_CAN_SEEK | MFMEDIASOURCE_CAN_PAUSE
    unsafe { out.write(0x2 | 0x4) };
    S_OK
}

#[repr(C)]
struct MsVTable([*const c_void; 13]);
unsafe impl Sync for MsVTable {}

static MS_VTABLE: MsVTable = MsVTable([
    ms_qi as *const c_void,       // 0 QueryInterface
    ms_add_ref as *const c_void,  // 1 AddRef
    ms_release as *const c_void,  // 2 Release
    mf_not_impl as *const c_void, // 3 GetEvent
    mf_not_impl as *const c_void, // 4 BeginGetEvent
    mf_not_impl as *const c_void, // 5 EndGetEvent
    mf_not_impl as *const c_void, // 6 QueueEvent
    ms_get_characteristics as *const c_void, // 7 GetCharacteristics
    mf_not_impl as *const c_void, // 8 CreatePresentationDescriptor
    mf_not_impl as *const c_void, // 9 Start
    mf_not_impl as *const c_void, // 10 Stop
    mf_not_impl as *const c_void, // 11 Pause
    ms_shutdown as *const c_void, // 12 Shutdown
]);

#[repr(C)]
struct MfSourceReaderObj {
    vtable: *const *const c_void,
    ref_count: AtomicU32,
    state: std::sync::Arc<ReaderState>,
    /// With `MF_SOURCE_READER_ASYNC_CALLBACK`: the queue of the thread that reads and calls back. Dropping it
    /// with the reader ends that thread, which lets go of the callback.
    queue: Option<std::sync::mpsc::Sender<Request>>,
}

/// What reading needs, shared with the reader's thread.
struct ReaderState {
    shared: std::sync::Arc<AvfShared>,
    video_selected: AtomicBool,
    audio_selected: AtomicBool,
    video_ended: AtomicBool,
    audio_ended: AtomicBool,
    /// Bumped by `Flush`: reads asked for before it are dropped.
    flushes: AtomicU32,
}

enum Request {
    Read { stream_idx: u32, flushes: u32 },
    Flush { stream_idx: u32 },
}

/// Our stream number (0 video, 1 audio) for a reader stream index. Streams are numbered from 0 as the file has
/// them, so the audio of an audio-only file is stream 0.
fn map_stream_index(shared: &AvfShared, stream_idx: u32) -> Option<i32> {
    match stream_idx {
        MF_SOURCE_READER_FIRST_VIDEO_STREAM if shared.has_video => Some(0),
        MF_SOURCE_READER_FIRST_AUDIO_STREAM if shared.has_audio => Some(1),
        0 if shared.has_video => Some(0),
        0 if shared.has_audio => Some(1),
        1 if shared.has_video && shared.has_audio => Some(1),
        _ => None,
    }
}

fn build_stream_media_type(shared: &AvfShared, mapped: i32, out: *mut *mut c_void) -> i32 {
    let mut mt_ptr: *mut c_void = core::ptr::null_mut();
    let hr = mf_create_media_type(&mut mt_ptr);
    if hr != S_OK { return hr; }
    let mt = mt_ptr as *mut MfAttributesObj;
    let guid = |key: &[u8; 16], val: &[u8; 16]| {
        mf_set_guid(mt, key.as_ptr().cast(), val.as_ptr().cast());
    };
    let num = |key: &[u8; 16], val: u32| {
        mf_set_u32(mt, key.as_ptr().cast(), val);
    };
    if mapped == 0 {
        let nv12 = shared.video_format.load(Ordering::Relaxed) == 1;
        let width = shared.width.max(0) as u32;
        guid(&MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO);
        guid(&MF_MT_SUBTYPE, if nv12 { &MF_VIDEO_FORMAT_NV12 } else { &MF_VIDEO_FORMAT_ARGB32 });
        let frame_size = (u64::from(width) << 32) | (shared.height.max(0) as u64);
        mf_set_u64(mt, MF_MT_FRAME_SIZE.as_ptr().cast(), frame_size);
        num(&MF_MT_DEFAULT_STRIDE, if nv12 { width } else { width * 4 });
    } else {
        let float = shared.audio_format.load(Ordering::Relaxed) == 1;
        let rate = shared.audio_rate.max(0) as u32;
        let channels = shared.audio_channels.max(0) as u32;
        let bits = if float { 32 } else { 16 };
        guid(&MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO);
        guid(&MF_MT_SUBTYPE, if float { &MF_AUDIO_FORMAT_FLOAT } else { &MF_AUDIO_FORMAT_PCM });
        num(&MF_MT_AUDIO_SAMPLES_PER_SECOND, rate);
        num(&MF_MT_AUDIO_NUM_CHANNELS, channels);
        num(&MF_MT_AUDIO_BITS_PER_SAMPLE, bits);
        num(&MF_MT_AUDIO_BLOCK_ALIGNMENT, channels * bits / 8);
        num(&MF_MT_AUDIO_AVG_BYTES_PER_SECOND, rate * channels * bits / 8);
    }
    unsafe { out.write(mt_ptr) };
    S_OK
}

/// The output format a requested media type asks for. Anything we would not actually deliver is refused.
fn requested_format(shared: &AvfShared, mapped: i32, mt: *mut c_void) -> Result<i32, i32> {
    if mt.is_null() {
        return Err(E_POINTER);
    }
    // SAFETY: a COM object starts with its vtable pointer; only our own attribute objects are read further.
    if unsafe { *(mt as *const *const *const c_void) } != MF_VTABLE.0.as_ptr() {
        return Err(E_INVALIDARG);
    }
    let map = unsafe { lock_map(mt as *mut MfAttributesObj) };
    let guid = |key: &[u8; 16]| match map.get(key) {
        Some(AttrValue::Guid(g)) => Some(*g),
        _ => None,
    };
    let differs = |key: &[u8; 16], have: u32| matches!(map.get(key), Some(AttrValue::U32(v)) if *v != have);
    let major = if mapped == 0 { MF_MEDIA_TYPE_VIDEO } else { MF_MEDIA_TYPE_AUDIO };
    if guid(&MF_MT_MAJOR_TYPE).is_some_and(|g| g != major) {
        return Err(MF_E_INVALIDTYPE);
    }
    let subtype = guid(&MF_MT_SUBTYPE);
    // No scaling here.
    let size = ((shared.width.max(0) as u64) << 32) | shared.height.max(0) as u64;
    if mapped == 0 && matches!(map.get(&MF_MT_FRAME_SIZE), Some(AttrValue::U64(v)) if *v != size) {
        return Err(MF_E_INVALIDTYPE);
    }
    let format = if mapped == 0 {
        match subtype {
            None => shared.video_format.load(Ordering::Relaxed) as i32,
            Some(g) if g == MF_VIDEO_FORMAT_ARGB32 || g == MF_VIDEO_FORMAT_RGB32 => 0,
            Some(g) if g == MF_VIDEO_FORMAT_NV12 => 1,
            Some(_) => return Err(MF_E_INVALIDTYPE),
        }
    } else {
        let format = match subtype {
            None => shared.audio_format.load(Ordering::Relaxed) as i32,
            Some(g) if g == MF_AUDIO_FORMAT_PCM => 0,
            Some(g) if g == MF_AUDIO_FORMAT_FLOAT => 1,
            Some(_) => return Err(MF_E_INVALIDTYPE),
        };
        // No resampling or downmix here.
        if differs(&MF_MT_AUDIO_SAMPLES_PER_SECOND, shared.audio_rate as u32)
            || differs(&MF_MT_AUDIO_NUM_CHANNELS, shared.audio_channels as u32)
            || differs(&MF_MT_AUDIO_BITS_PER_SAMPLE, if format == 1 { 32 } else { 16 })
        {
            return Err(MF_E_INVALIDTYPE);
        }
        format
    };
    Ok(format)
}

extern "C" fn srr_qi(this: *mut MfSourceReaderObj, riid: *const c_void, out: *mut *mut c_void) -> i32 {
    if out.is_null() { return E_POINTER; }
    unsafe { out.write(core::ptr::null_mut()) };
    let Some(iid) = (unsafe { read_guid(riid) }) else { return E_INVALIDARG; };
    if iid == IID_IUNKNOWN || iid == IID_IMFSOURCEREADER {
        srr_add_ref(this);
        unsafe { out.write(this as *mut c_void) };
        S_OK
    } else {
        E_NOINTERFACE
    }
}

extern "C" fn srr_add_ref(this: *mut MfSourceReaderObj) -> u32 {
    if this.is_null() { return 0; }
    unsafe { (*this).ref_count.fetch_add(1, Ordering::Relaxed) + 1 }
}

extern "C" fn srr_release(this: *mut MfSourceReaderObj) -> u32 {
    if this.is_null() { return 0; }
    let prev = unsafe { (*this).ref_count.fetch_sub(1, Ordering::Release) };
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        unsafe { drop(Box::from_raw(this)) };
    }
    prev - 1
}

extern "C" fn srr_get_stream_selection(
    this: *mut MfSourceReaderObj,
    stream_idx: u32,
    out_sel: *mut i32,
) -> i32 {
    if out_sel.is_null() { return E_POINTER; }
    let r = &unsafe { &*this }.state;
    match map_stream_index(&r.shared, stream_idx) {
        Some(0) => { unsafe { out_sel.write(i32::from(r.video_selected.load(Ordering::Relaxed))) }; S_OK }
        Some(_) => { unsafe { out_sel.write(i32::from(r.audio_selected.load(Ordering::Relaxed))) }; S_OK }
        None => MF_E_INVALIDSTREAMNUMBER,
    }
}

extern "C" fn srr_set_stream_selection(
    this: *mut MfSourceReaderObj,
    stream_idx: u32,
    sel: i32,
) -> i32 {
    let r = &unsafe { &*this }.state;
    if stream_idx == MF_SOURCE_READER_ALL_STREAMS {
        r.video_selected.store(sel != 0 && r.shared.has_video, Ordering::Relaxed);
        r.audio_selected.store(sel != 0 && r.shared.has_audio, Ordering::Relaxed);
        return S_OK;
    }
    match map_stream_index(&r.shared, stream_idx) {
        Some(0) => { r.video_selected.store(sel != 0, Ordering::Relaxed); S_OK }
        Some(_) => { r.audio_selected.store(sel != 0, Ordering::Relaxed); S_OK }
        None => MF_E_INVALIDSTREAMNUMBER,
    }
}

extern "C" fn srr_get_native_media_type(
    this: *mut MfSourceReaderObj,
    stream_idx: u32,
    type_idx: u32,
    out_mt: *mut *mut c_void,
) -> i32 {
    if out_mt.is_null() { return E_POINTER; }
    unsafe { out_mt.write(core::ptr::null_mut()) };
    let r = &unsafe { &*this }.state;
    let Some(mapped) = map_stream_index(&r.shared, stream_idx) else {
        return MF_E_INVALIDSTREAMNUMBER;
    };
    if type_idx != 0 {
        return MF_E_NO_MORE_TYPES;
    }
    build_stream_media_type(&r.shared, mapped, out_mt)
}

extern "C" fn srr_get_current_media_type(
    this: *mut MfSourceReaderObj,
    stream_idx: u32,
    out_mt: *mut *mut c_void,
) -> i32 {
    if out_mt.is_null() { return E_POINTER; }
    unsafe { out_mt.write(core::ptr::null_mut()) };
    let r = &unsafe { &*this }.state;
    let Some(mapped) = map_stream_index(&r.shared, stream_idx) else {
        return MF_E_INVALIDSTREAMNUMBER;
    };
    build_stream_media_type(&r.shared, mapped, out_mt)
}

extern "C" fn srr_set_current_media_type(
    this: *mut MfSourceReaderObj,
    stream_idx: u32,
    _reserved: *mut u32,
    mt: *mut c_void,
) -> i32 {
    let r = &unsafe { &*this }.state;
    let Some(mapped) = map_stream_index(&r.shared, stream_idx) else {
        return MF_E_INVALIDSTREAMNUMBER;
    };
    let format = match requested_format(&r.shared, mapped, mt) {
        Ok(f) => f,
        Err(hr) => return hr,
    };
    let guard = r.shared.handle.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_null() {
        return MF_E_NOT_INITIALIZED;
    }
    #[cfg(target_os = "macos")]
    if unsafe { avf_set_format(*guard, mapped, format) } != 0 {
        return MF_E_INVALIDTYPE;
    }
    let slot = if mapped == 0 { &r.shared.video_format } else { &r.shared.audio_format };
    slot.store(format as u32, Ordering::Relaxed);
    S_OK
}

extern "C" fn srr_set_current_position(
    this: *mut MfSourceReaderObj,
    _guid_fmt: *const c_void,
    var_pos: *const c_void,
) -> i32 {
    if this.is_null() || var_pos.is_null() {
        return E_POINTER;
    }
    // PROPVARIANT: u16 vt at offset 0 (VT_I8 = 20), i64 hVal at offset 8.
    let vt = unsafe { (var_pos as *const u16).read_unaligned() };
    if vt != 20 {
        return E_INVALIDARG;
    }
    let pos_100ns = unsafe { (var_pos as *const u8).add(8).cast::<i64>().read_unaligned() };
    if pos_100ns < 0 {
        return E_INVALIDARG;
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = pos_100ns;
        return E_NOTIMPL;
    }
    #[cfg(target_os = "macos")]
    {
        let r = &unsafe { &*this }.state;
        let guard = r.shared.handle.lock().unwrap_or_else(|e| e.into_inner());
        let h = *guard;
        if h.is_null() {
            return MF_E_NOT_INITIALIZED;
        }
        if unsafe { avf_seek(h, pos_100ns) } != 0 {
            return E_INVALIDARG;
        }
        r.shared.video_next.store(pos_100ns, Ordering::Relaxed);
        r.shared.audio_next.store(pos_100ns, Ordering::Relaxed);
        r.video_ended.store(false, Ordering::Relaxed);
        r.audio_ended.store(false, Ordering::Relaxed);
        S_OK
    }
}

struct ReadOutcome {
    actual: u32,
    flags: u32,
    ts: i64,
    /// Holds one reference, or is null.
    sample: *mut MfSampleObj,
}

/// Reads the next sample of `stream_idx`; the HRESULT with what there is to report either way.
fn read_next(r: &ReaderState, stream_idx: u32) -> (i32, ReadOutcome) {
    let mut out = ReadOutcome { actual: 0, flags: 0, ts: 0, sample: core::ptr::null_mut() };
    let video_on = r.video_selected.load(Ordering::Relaxed);
    let audio_on = r.audio_selected.load(Ordering::Relaxed);
    let mapped = if stream_idx == MF_SOURCE_READER_ANY_STREAM {
        if !video_on && !audio_on {
            return (MF_E_INVALIDREQUEST, out);
        }
        // The selected stream that is furthest behind and not at its end.
        let video = video_on && !r.video_ended.load(Ordering::Relaxed);
        let audio = audio_on && !r.audio_ended.load(Ordering::Relaxed);
        let behind = r.shared.video_next.load(Ordering::Relaxed) <= r.shared.audio_next.load(Ordering::Relaxed);
        i32::from(!video_on || (audio && (!video || !behind)))
    } else {
        match map_stream_index(&r.shared, stream_idx) {
            Some(m) => m,
            None => return (MF_E_INVALIDSTREAMNUMBER, out),
        }
    };
    out.actual = if r.shared.has_video { mapped as u32 } else { 0 };
    if !(if mapped == 0 { video_on } else { audio_on }) {
        return (MF_E_INVALIDREQUEST, out);
    }

    #[cfg(not(target_os = "macos"))]
    {
        (E_NOTIMPL, out)
    }

    #[cfg(target_os = "macos")]
    {
        let guard = r.shared.handle.lock().unwrap_or_else(|e| e.into_inner());
        let h = *guard;
        if h.is_null() {
            return (MF_E_NOT_INITIALIZED, out);
        }
        let mut data: *mut u8 = core::ptr::null_mut();
        let mut len: u32 = 0;
        let mut ts: i64 = 0;
        let mut duration: i64 = 0;
        let rc = unsafe { avf_read_sample(h, mapped, &mut data, &mut len, &mut ts, &mut duration) };
        if rc == 0 {
            let next = if mapped == 0 { &r.shared.video_next } else { &r.shared.audio_next };
            next.store(ts + duration, Ordering::Relaxed);
        }
        drop(guard);

        if rc == 1 {
            let ended = if mapped == 0 { &r.video_ended } else { &r.audio_ended };
            ended.store(true, Ordering::Relaxed);
            out.flags = MF_SOURCE_READERF_ENDOFSTREAM;
            return (S_OK, out);
        }
        if rc != 0 {
            return (E_FAIL, out);
        }
        out.ts = ts;
        let buf_obj = Box::into_raw(Box::new(MfMediaBufferObj {
            vtable: MB_VTABLE.0.as_ptr(),
            ref_count: AtomicU32::new(1),
            data,
            max_len: len,
            cur_len: len,
        }));
        crate::register_com_object(buf_obj as *const c_void, 8);
        out.sample = Box::into_raw(Box::new(MfSampleObj {
            vtable: SMP_VTABLE.0.as_ptr(),
            ref_count: AtomicU32::new(1),
            timestamp_100ns: ts,
            duration_100ns: duration,
            buffer: buf_obj,
        }));
        crate::register_com_object(out.sample as *const c_void, 47);
        (S_OK, out)
    }
}

extern "C" fn srr_read_sample(
    this: *mut MfSourceReaderObj,
    stream_idx: u32,
    _control_flags: u32,
    out_actual_idx: *mut u32,
    out_flags: *mut u32,
    out_ts: *mut i64,
    out_sample: *mut *mut c_void,
) -> i32 {
    let r = unsafe { &*this };
    if let Some(queue) = &r.queue {
        if !out_actual_idx.is_null() || !out_flags.is_null() || !out_ts.is_null() || !out_sample.is_null() {
            return E_INVALIDARG;
        }
        let flushes = r.state.flushes.load(Ordering::Acquire);
        return match queue.send(Request::Read { stream_idx, flushes }) {
            Ok(()) => S_OK,
            Err(_) => E_FAIL,
        };
    }
    let (hr, out) = read_next(&r.state, stream_idx);
    if !out_actual_idx.is_null() { unsafe { out_actual_idx.write(out.actual) }; }
    if !out_flags.is_null() { unsafe { out_flags.write(out.flags) }; }
    if !out_ts.is_null() { unsafe { out_ts.write(out.ts) }; }
    if !out_sample.is_null() {
        unsafe { out_sample.write(out.sample.cast()) };
    } else if !out.sample.is_null() {
        smp_release(out.sample);
    }
    hr
}

/// The thread of a reader with a callback: reads in the order asked and reports through
/// `IMFSourceReaderCallback` (3 `OnReadSample`, 4 `OnFlush`) until the reader is released.
fn reader_thread(state: &ReaderState, callback: &ComRef, requests: std::sync::mpsc::Receiver<Request>) {
    for request in requests {
        // SAFETY: a COM object starts with its vtable pointer, and `callback` holds a reference.
        let vtbl = unsafe { *(callback.0 as *const *const u64) };
        let this = callback.0 as u64;
        match request {
            Request::Read { stream_idx, flushes } => {
                if flushes != state.flushes.load(Ordering::Acquire) {
                    continue;
                }
                let (hr, out) = read_next(state, stream_idx);
                let args = [
                    this,
                    u64::from(hr as u32),
                    u64::from(out.actual),
                    u64::from(out.flags),
                    out.ts as u64,
                    out.sample as u64,
                ];
                // SAFETY: slot 3 of the callback's table.
                let _ = hayt_rt::call_guest(unsafe { *vtbl.add(3) }, &args, 0);
                if !out.sample.is_null() {
                    smp_release(out.sample);
                }
            }
            Request::Flush { stream_idx } => {
                // SAFETY: slot 4 of the callback's table.
                let _ = hayt_rt::call_guest(unsafe { *vtbl.add(4) }, &[this, u64::from(stream_idx)], 0);
            }
        }
    }
}

extern "C" fn srr_flush(this: *mut MfSourceReaderObj, stream_idx: u32) -> i32 {
    let r = unsafe { &*this };
    // Without a callback nothing is queued: each `ReadSample` has already returned.
    if let Some(queue) = &r.queue {
        r.state.flushes.fetch_add(1, Ordering::AcqRel);
        if queue.send(Request::Flush { stream_idx }).is_err() {
            return E_FAIL;
        }
    }
    S_OK
}

extern "C" fn srr_get_service_for_stream(
    _this: *mut MfSourceReaderObj,
    _stream_idx: u32,
    _service: *const c_void,
    _iid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if !out.is_null() { unsafe { out.write(core::ptr::null_mut()) }; }
    MF_E_UNSUPPORTED_SERVICE
}

extern "C" fn srr_get_presentation_attribute(
    this: *mut MfSourceReaderObj,
    stream_idx: u32,
    key: *const c_void,
    out_var: *mut u8,
) -> i32 {
    if out_var.is_null() { return E_POINTER; }
    let Some(key) = (unsafe { read_guid(key) }) else { return E_INVALIDARG; };
    if stream_idx != MF_SOURCE_READER_MEDIASOURCE || key != MF_PD_DURATION {
        return MF_E_ATTRIBUTENOTFOUND;
    }
    let duration = unsafe { &*this }.state.shared.duration_100ns.max(0) as u64;
    // PROPVARIANT: 24 bytes, u16 vt at 0 (VT_UI8 = 21), the value at 8.
    unsafe {
        out_var.write_bytes(0, 24);
        out_var.cast::<u16>().write_unaligned(21);
        out_var.add(8).cast::<u64>().write_unaligned(duration);
    }
    S_OK
}

#[repr(C)]
struct SrrVTable([*const c_void; 13]);
unsafe impl Sync for SrrVTable {}

static SRR_VTABLE: SrrVTable = SrrVTable([
    srr_qi as *const c_void,                   // 0 QueryInterface
    srr_add_ref as *const c_void,              // 1 AddRef
    srr_release as *const c_void,              // 2 Release
    srr_get_stream_selection as *const c_void, // 3 GetStreamSelection
    srr_set_stream_selection as *const c_void, // 4 SetStreamSelection
    srr_get_native_media_type as *const c_void,// 5 GetNativeMediaType
    srr_get_current_media_type as *const c_void,// 6 GetCurrentMediaType
    srr_set_current_media_type as *const c_void,// 7 SetCurrentMediaType
    srr_set_current_position as *const c_void, // 8 SetCurrentPosition
    srr_read_sample as *const c_void,          // 9 ReadSample
    srr_flush as *const c_void,                // 10 Flush
    srr_get_service_for_stream as *const c_void, // 11 GetServiceForStream
    srr_get_presentation_attribute as *const c_void, // 12 GetPresentationAttribute
]);

/// A reference to a guest COM object, held by an attribute or a reader's thread.
#[derive(PartialEq)]
struct ComRef(*mut c_void);

// SAFETY: COM objects handed to Media Foundation are used from its own threads.
unsafe impl Send for ComRef {}

impl ComRef {
    fn new(obj: *mut c_void) -> Self {
        // SAFETY: `obj` is a live COM object the caller passed in.
        unsafe { com_add_ref_raw(obj) };
        ComRef(obj)
    }
}

impl Clone for ComRef {
    fn clone(&self) -> Self {
        Self::new(self.0)
    }
}

impl Drop for ComRef {
    fn drop(&mut self) {
        // SAFETY: this holds one reference.
        unsafe { com_release_raw(self.0) };
    }
}

/// The object stored under `key` in one of our attribute stores.
fn attribute_object(attrs: *mut c_void, key: &[u8; 16]) -> Option<ComRef> {
    // SAFETY: a COM object starts with its vtable pointer; only our own attribute objects are read further.
    if attrs.is_null() || unsafe { *(attrs as *const *const *const c_void) } != MF_VTABLE.0.as_ptr() {
        return None;
    }
    match unsafe { lock_map(attrs as *mut MfAttributesObj) }.get(key) {
        Some(AttrValue::Unknown(obj)) => Some(obj.clone()),
        _ => None,
    }
}

extern "C" fn mf_set_unknown(this: *mut MfAttributesObj, key: *const c_void, val: *mut c_void) -> i32 {
    let Some(key) = (unsafe { read_guid(key) }) else { return E_INVALIDARG; };
    let new = (!val.is_null()).then(|| AttrValue::Unknown(ComRef::new(val)));
    // What was there is released after the lock: `Release` is the guest's code.
    let old = {
        let mut map = unsafe { lock_map(this) };
        match new {
            Some(v) => map.insert(key, v),
            None => map.remove(&key),
        }
    };
    drop(old);
    S_OK
}

extern "C" fn mf_get_unknown(
    this: *mut MfAttributesObj,
    key: *const c_void,
    riid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() { return E_POINTER; }
    unsafe { out.write(core::ptr::null_mut()) };
    let Some(key) = (unsafe { read_guid(key) }) else { return E_INVALIDARG; };
    let Some(obj) = attribute_object(this.cast(), &key) else { return MF_E_ATTRIBUTENOTFOUND; };
    // SAFETY: slot 0 of any COM object is `QueryInterface`.
    let query = unsafe { **(obj.0 as *const *const u64) };
    let (hr, _) = hayt_rt::call_guest(query, &[obj.0 as u64, riid as u64, out as u64], 0);
    hr as i32
}

#[derive(Clone, PartialEq)]
enum AttrValue {
    Unknown(ComRef),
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
            AttrValue::Unknown(_) => MF_ATTRIBUTE_IUNKNOWN,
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
    let old = unsafe { lock_map(this) }.remove(&k);
    drop(old);
    S_OK
}

extern "C" fn mf_delete_all(this: *mut MfAttributesObj) -> i32 {
    let old = std::mem::take(&mut *unsafe { lock_map(this) });
    drop(old);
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
    let old = std::mem::replace(&mut *unsafe { lock_map(dest) }, cloned);
    drop(old);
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
    mf_get_unknown as *const c_void,   // 17 GetUnknown
    mf_not_impl as *const c_void,      // 18 SetItem
    mf_delete_item as *const c_void,   // 19 DeleteItem
    mf_delete_all as *const c_void,    // 20 DeleteAllItems
    mf_set_u32 as *const c_void,       // 21 SetUINT32
    mf_set_u64 as *const c_void,       // 22 SetUINT64
    mf_set_f64 as *const c_void,       // 23 SetDouble
    mf_set_guid as *const c_void,      // 24 SetGUID
    mf_set_str as *const c_void,       // 25 SetString
    mf_set_blob as *const c_void,      // 26 SetBlob
    mf_set_unknown as *const c_void,   // 27 SetUnknown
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

fn resolve_local_path(url: &str) -> Result<String, i32> {
    if url.starts_with(r"\\") || url.starts_with("//") {
        return Err(MF_E_UNSUPPORTED_SCHEME);
    }
    let path = if let Some(rest) = url.strip_prefix("file:///") {
        let decoded = rest.replace("%20", " ");
        if decoded.len() >= 2 && decoded.as_bytes()[1] == b':' {
            decoded.replace('\\', "/")
        } else {
            format!("/{decoded}")
        }
    } else if let Some(rest) = url.strip_prefix("file://") {
        if rest.starts_with('/') {
            rest.replace("%20", " ")
        } else {
            return Err(MF_E_UNSUPPORTED_SCHEME);
        }
    } else if let Some((scheme, _)) = url.split_once(':') {
        if scheme.len() > 1 {
            return Err(MF_E_UNSUPPORTED_SCHEME);
        }
        url.replace('\\', "/")
    } else {
        url.replace('\\', "/")
    };
    let path = crate::win32_core::norm_path(&path).to_string_lossy().into_owned();
    if !std::path::Path::new(&path).exists() {
        return Err(HRESULT_FILE_NOT_FOUND);
    }
    Ok(path)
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
    match resolve_local_path(&url_str) {
        Ok(path) => open_media_source(path, None, out_type, out_obj),
        Err(hr) => hr,
    }
}

/// A media source over a local file; `temp` is that file when it is our copy of a byte stream.
fn open_media_source(
    path: String,
    temp: Option<tempfile::TempPath>,
    out_type: *mut u32,
    out_obj: *mut *mut c_void,
) -> i32 {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (path, temp, out_type, out_obj);
        return MF_E_UNSUPPORTED_BYTESTREAM_TYPE;
    }
    #[cfg(target_os = "macos")]
    {
        let Ok(cpath) = std::ffi::CString::new(path) else {
            return E_INVALIDARG;
        };
        let mut w = 0i32;
        let mut h = 0i32;
        let mut has_v = 0i32;
        let mut has_a = 0i32;
        let mut rate = 0i32;
        let mut ch = 0i32;
        let mut duration = 0i64;
        let handle = unsafe {
            avf_open(cpath.as_ptr(), &mut w, &mut h, &mut has_v, &mut has_a, &mut rate, &mut ch, &mut duration)
        };
        if handle.is_null() {
            return MF_E_UNSUPPORTED_BYTESTREAM_TYPE;
        }
        let shared = std::sync::Arc::new(AvfShared {
            handle: Mutex::new(handle),
            width: w,
            height: h,
            has_video: has_v != 0,
            has_audio: has_a != 0,
            audio_rate: rate,
            audio_channels: ch,
            duration_100ns: duration,
            video_format: AtomicU32::new(0),
            audio_format: AtomicU32::new(0),
            video_next: AtomicI64::new(0),
            audio_next: AtomicI64::new(0),
            _temp: temp,
        });
        let ms = Box::into_raw(Box::new(MfMediaSourceObj {
            vtable: MS_VTABLE.0.as_ptr(),
            ref_count: AtomicU32::new(1),
            shared,
        })) as *mut c_void;
        crate::register_com_object(ms, 13);
        if !out_type.is_null() {
            unsafe { out_type.write(MF_OBJECT_MEDIASOURCE) };
        }
        if !out_obj.is_null() {
            unsafe { out_obj.write(ms) };
        } else {
            ms_release(ms as *mut MfMediaSourceObj);
        }
        S_OK
    }
}

/// The file type AVFoundation needs in the name, from the first bytes.
fn media_extension(head: &[u8]) -> &'static str {
    match head {
        [_, _, _, _, b'f', b't', b'y', b'p', b'q', b't', ..] => ".mov",
        [_, _, _, _, b'f', b't', b'y', b'p', b'M', b'4', b'A', ..] => ".m4a",
        [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'A', b'V', b'E', ..] => ".wav",
        [b'I', b'D', b'3', ..] | [0xFF, 0xFB, ..] => ".mp3",
        _ => ".mp4",
    }
}

/// Copies a guest `IMFByteStream` from its start into a temporary file: AVFoundation reads files.
fn copy_byte_stream(stream: *mut c_void) -> Result<tempfile::TempPath, i32> {
    use std::io::Write;
    // SAFETY: a COM object starts with its vtable pointer; IMFByteStream has 18 entries.
    let vtbl = unsafe { *(stream as *const *const u64) };
    let method = |slot: usize| unsafe { *vtbl.add(slot) };
    // SetCurrentPosition(0). A stream that cannot seek is read from where it is.
    let _ = hayt_rt::call_guest(method(7), &[stream as u64, 0], 0);
    let mut chunk = vec![0u8; 1 << 20];
    let mut file: Option<tempfile::NamedTempFile> = None;
    loop {
        let mut read = 0u32;
        // Read(pb, cb, pcbRead)
        let args = [stream as u64, chunk.as_mut_ptr() as u64, chunk.len() as u64, (&raw mut read) as u64];
        let (hr, _) = hayt_rt::call_guest(method(9), &args, 0);
        if (hr as i32) < 0 {
            return Err(hr as i32);
        }
        if read == 0 {
            break;
        }
        let Some(data) = chunk.get(..read as usize) else { return Err(E_INVALIDARG); };
        if file.is_none() {
            let new = tempfile::Builder::new().suffix(media_extension(data)).tempfile();
            file = Some(new.map_err(|_| E_FAIL)?);
        }
        if let Some(f) = file.as_mut() {
            f.write_all(data).map_err(|_| E_FAIL)?;
        }
    }
    file.map(tempfile::NamedTempFile::into_temp_path).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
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
    match copy_byte_stream(stream) {
        Ok(temp) => {
            let Some(path) = temp.to_str().map(str::to_owned) else { return E_FAIL; };
            open_media_source(path, Some(temp), out_type, out_obj)
        }
        Err(hr) => hr,
    }
}

// {AC6B7889-0740-4D51-8619-905994A55CC6}
const IID_IMFASYNCRESULT: [u8; 16] = [
    0x89, 0x78, 0x6b, 0xac, 0x40, 0x07, 0x51, 0x4d,
    0x86, 0x19, 0x90, 0x59, 0x94, 0xa5, 0x5c, 0xc6,
];

#[repr(C)]
struct MfAsyncResultObj {
    vtable: *const *const c_void,
    ref_count: AtomicU32,
    state: *mut c_void,
    status: AtomicI32,
    cancelled: AtomicBool,
    obj_type: u32,
    media_source: *mut c_void,
}

unsafe fn com_add_ref_raw(obj: *mut c_void) {
    if obj.is_null() { return; }
    let vtbl = unsafe { *(obj as *const *const *const c_void) };
    let add_ref = unsafe { *vtbl.add(1) } as u64;
    if add_ref != 0 {
        let _ = hayt_rt::call_guest(add_ref, &[obj as u64], 0);
    }
}

unsafe fn com_release_raw(obj: *mut c_void) {
    if obj.is_null() { return; }
    let vtbl = unsafe { *(obj as *const *const *const c_void) };
    let rel = unsafe { *vtbl.add(2) } as u64;
    if rel != 0 {
        let _ = hayt_rt::call_guest(rel, &[obj as u64], 0);
    }
}

extern "C" fn ar_qi(this: *mut MfAsyncResultObj, riid: *const c_void, out: *mut *mut c_void) -> i32 {
    if out.is_null() { return E_POINTER; }
    unsafe { out.write(core::ptr::null_mut()) };
    let Some(iid) = (unsafe { read_guid(riid) }) else { return E_INVALIDARG };
    if iid == IID_IUNKNOWN || iid == IID_IMFASYNCRESULT {
        ar_add_ref(this);
        unsafe { out.write(this as *mut c_void) };
        S_OK
    } else {
        E_NOINTERFACE
    }
}

extern "C" fn ar_add_ref(this: *mut MfAsyncResultObj) -> u32 {
    if this.is_null() { return 0; }
    unsafe { (*this).ref_count.fetch_add(1, Ordering::Relaxed) + 1 }
}

extern "C" fn ar_release(this: *mut MfAsyncResultObj) -> u32 {
    if this.is_null() { return 0; }
    let prev = unsafe { (*this).ref_count.fetch_sub(1, Ordering::Release) };
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        let obj = unsafe { Box::from_raw(this) };
        if !obj.media_source.is_null() {
            ms_release(obj.media_source as *mut MfMediaSourceObj);
        }
        if !obj.state.is_null() {
            unsafe { com_release_raw(obj.state) };
        }
    }
    prev - 1
}

extern "C" fn ar_get_state(this: *mut MfAsyncResultObj, out: *mut *mut c_void) -> i32 {
    if out.is_null() { return E_POINTER; }
    let s = unsafe { (*this).state };
    if !s.is_null() {
        unsafe { com_add_ref_raw(s) };
    }
    unsafe { out.write(s) };
    S_OK
}

extern "C" fn ar_get_status(this: *mut MfAsyncResultObj) -> i32 {
    unsafe { (*this).status.load(Ordering::Acquire) }
}

extern "C" fn ar_set_status(this: *mut MfAsyncResultObj, status: i32) -> i32 {
    unsafe { (*this).status.store(status, Ordering::Release) };
    S_OK
}

extern "C" fn ar_get_object(this: *mut MfAsyncResultObj, out: *mut *mut c_void) -> i32 {
    if out.is_null() { return E_POINTER; }
    let ms = unsafe { (*this).media_source };
    if ms.is_null() {
        unsafe { out.write(core::ptr::null_mut()) };
        return E_POINTER;
    }
    ms_add_ref(ms as *mut MfMediaSourceObj);
    unsafe { out.write(ms) };
    S_OK
}

extern "C" fn ar_get_state_no_add_ref(this: *mut MfAsyncResultObj) -> *mut c_void {
    unsafe { (*this).state }
}

#[repr(C)]
struct ArVTable([*const c_void; 8]);
unsafe impl Sync for ArVTable {}

static AR_VTABLE: ArVTable = ArVTable([
    ar_qi as *const c_void,                 // 0 QueryInterface
    ar_add_ref as *const c_void,            // 1 AddRef
    ar_release as *const c_void,            // 2 Release
    ar_get_state as *const c_void,          // 3 GetState
    ar_get_status as *const c_void,         // 4 GetStatus
    ar_set_status as *const c_void,         // 5 SetStatus
    ar_get_object as *const c_void,         // 6 GetObject
    ar_get_state_no_add_ref as *const c_void,// 7 GetStateNoAddRef
]);

/// Runs `open` on its own thread and then calls the callback's `Invoke`, as a `Begin...` call does.
fn begin_create(
    cancel_cookie: *mut *mut c_void,
    callback: *mut c_void,
    state: *mut c_void,
    open: impl FnOnce(*mut u32, *mut *mut c_void) -> i32 + Send + 'static,
) -> i32 {
    if !state.is_null() {
        unsafe { com_add_ref_raw(state) };
    }
    unsafe { com_add_ref_raw(callback) };
    let ar = Box::into_raw(Box::new(MfAsyncResultObj {
        vtable: AR_VTABLE.0.as_ptr(),
        ref_count: AtomicU32::new(1),
        state,
        status: AtomicI32::new(S_OK),
        cancelled: AtomicBool::new(false),
        obj_type: 0,
        media_source: core::ptr::null_mut(),
    }));
    crate::register_com_object(ar as *const c_void, 8);
    if !cancel_cookie.is_null() {
        ar_add_ref(ar);
        unsafe { cancel_cookie.write(ar.cast()) };
    }
    let (ar, callback) = (ar as usize, callback as usize);
    std::thread::spawn(move || {
        let ar = ar as *mut MfAsyncResultObj;
        let mut obj_type = 0u32;
        let mut ms: *mut c_void = core::ptr::null_mut();
        let mut hr = open(&mut obj_type, &mut ms);
        // SAFETY: this thread holds a reference and is the only writer before `Invoke`.
        unsafe {
            if (*ar).cancelled.load(Ordering::Acquire) {
                if !ms.is_null() {
                    ms_release(ms as *mut MfMediaSourceObj);
                    ms = core::ptr::null_mut();
                }
                hr = MF_E_OPERATION_CANCELLED;
            }
            (*ar).obj_type = obj_type;
            (*ar).media_source = ms;
            (*ar).status.store(hr, Ordering::Release);
        }
        // IMFAsyncCallback vtable: 0 QI, 1 AddRef, 2 Release, 3 GetParameters, 4 Invoke
        let cb_vtbl = unsafe { *(callback as *const *const u64) };
        let invoke = unsafe { *cb_vtbl.add(4) };
        if invoke != 0 {
            let _ = hayt_rt::call_guest(invoke, &[callback as u64, ar as u64], 0);
        }
        unsafe { com_release_raw(callback as *mut c_void) };
        ar_release(ar);
    });
    S_OK
}

extern "C" fn sr_begin_create_from_url(
    _this: *mut MfSourceResolverObj,
    url: *const u16,
    _flags: u32,
    _props: *mut c_void,
    cancel_cookie: *mut *mut c_void,
    callback: *mut c_void,
    state: *mut c_void,
) -> i32 {
    if !cancel_cookie.is_null() {
        unsafe { cancel_cookie.write(core::ptr::null_mut()) };
    }
    if callback.is_null() {
        return E_POINTER;
    }
    let Some(url_str) = (unsafe { read_utf16(url) }) else {
        return E_INVALIDARG;
    };
    let path = match resolve_local_path(&url_str) {
        Ok(p) => p,
        Err(hr) => return hr,
    };
    begin_create(cancel_cookie, callback, state, move |t, o| open_media_source(path, None, t, o))
}

extern "C" fn sr_begin_create_from_stream(
    this: *mut MfSourceResolverObj,
    stream: *mut c_void,
    _url: *const u16,
    _flags: u32,
    _props: *mut c_void,
    cancel_cookie: *mut *mut c_void,
    callback: *mut c_void,
    state: *mut c_void,
) -> i32 {
    if !cancel_cookie.is_null() {
        unsafe { cancel_cookie.write(core::ptr::null_mut()) };
    }
    if callback.is_null() {
        return E_POINTER;
    }
    if stream.is_null() {
        return E_INVALIDARG;
    }
    unsafe { com_add_ref_raw(stream) };
    let (this, stream_addr) = (this as usize, stream as usize);
    begin_create(cancel_cookie, callback, state, move |t, o| {
        let stream = stream_addr as *mut c_void;
        let hr = sr_create_from_stream(this as *mut _, stream, core::ptr::null(), 0, core::ptr::null_mut(), t, o);
        unsafe { com_release_raw(stream) };
        hr
    })
}

extern "C" fn sr_end_create_from_url(
    _this: *mut MfSourceResolverObj,
    result: *mut c_void,
    out_type: *mut u32,
    out_obj: *mut *mut c_void,
) -> i32 {
    if !out_type.is_null() { unsafe { out_type.write(0) }; }
    if !out_obj.is_null() { unsafe { out_obj.write(core::ptr::null_mut()) }; }
    if result.is_null() {
        return E_POINTER;
    }
    let vtbl = unsafe { *(result as *const *const *const c_void) };
    if vtbl != AR_VTABLE.0.as_ptr() {
        return E_INVALIDARG;
    }
    let ar = unsafe { &*(result as *const MfAsyncResultObj) };
    let status = ar.status.load(Ordering::Acquire);
    if status != S_OK {
        return status;
    }
    if ar.media_source.is_null() {
        return E_POINTER;
    }
    ms_add_ref(ar.media_source as *mut MfMediaSourceObj);
    if !out_type.is_null() {
        unsafe { out_type.write(ar.obj_type) };
    }
    if !out_obj.is_null() {
        unsafe { out_obj.write(ar.media_source) };
    } else {
        ms_release(ar.media_source as *mut MfMediaSourceObj);
    }
    S_OK
}

extern "C" fn sr_cancel(_this: *mut MfSourceResolverObj, cookie: *mut c_void) -> i32 {
    if cookie.is_null() {
        return E_POINTER;
    }
    // SAFETY: the cookie is a COM object; only our own result objects are read further.
    if unsafe { *(cookie as *const *const *const c_void) } != AR_VTABLE.0.as_ptr() {
        return E_INVALIDARG;
    }
    unsafe { &*(cookie as *const MfAsyncResultObj) }.cancelled.store(true, Ordering::Release);
    S_OK
}

#[repr(C)]
struct SrVTable([*const c_void; 10]);
unsafe impl Sync for SrVTable {}

static SR_VTABLE: SrVTable = SrVTable([
    sr_qi as *const c_void,                  // 0 QueryInterface
    sr_add_ref as *const c_void,             // 1 AddRef
    sr_release as *const c_void,             // 2 Release
    sr_create_from_url as *const c_void,     // 3 CreateObjectFromURL
    sr_create_from_stream as *const c_void,  // 4 CreateObjectFromByteStream
    sr_begin_create_from_url as *const c_void,// 5 BeginCreateObjectFromURL
    sr_end_create_from_url as *const c_void, // 6 EndCreateObjectFromURL
    sr_begin_create_from_stream as *const c_void, // 7 BeginCreateObjectFromByteStream
    sr_end_create_from_url as *const c_void, // 8 EndCreateObjectFromByteStream
    sr_cancel as *const c_void,              // 9 CancelObjectCreation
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
    attrs: *mut c_void,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe { out.write(core::ptr::null_mut()) };
    if src.is_null() {
        return E_INVALIDARG;
    }
    let vtbl = unsafe { *(src as *const *const *const c_void) };
    if vtbl != MS_VTABLE.0.as_ptr() {
        return E_INVALIDARG;
    }
    let ms = unsafe { &*(src as *const MfMediaSourceObj) };
    let state = std::sync::Arc::new(ReaderState {
        shared: std::sync::Arc::clone(&ms.shared),
        video_selected: AtomicBool::new(ms.shared.has_video),
        audio_selected: AtomicBool::new(ms.shared.has_audio),
        video_ended: AtomicBool::new(false),
        audio_ended: AtomicBool::new(false),
        flushes: AtomicU32::new(0),
    });
    let queue = attribute_object(attrs, &MF_SOURCE_READER_ASYNC_CALLBACK).map(|callback| {
        let (queue, requests) = std::sync::mpsc::channel();
        let state = std::sync::Arc::clone(&state);
        std::thread::spawn(move || reader_thread(&state, &callback, requests));
        queue
    });
    let reader = Box::into_raw(Box::new(MfSourceReaderObj {
        vtable: SRR_VTABLE.0.as_ptr(),
        ref_count: AtomicU32::new(1),
        state,
        queue,
    })) as *mut c_void;
    crate::register_com_object(reader, 13);
    unsafe { out.write(reader) };
    S_OK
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
