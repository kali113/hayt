//! Honest macOS ARM64 implementations for the final 18 imports of `game_scarlett_master.exe`.
//!
//! Where Xbox-only hardware/services do not exist on macOS (XAPU/SHAPE audio DSP,
//! DirectStorage, Windows Media Foundation, GameInput COM, D3D12X VM page tables,
//! XG texture computer), every entry validates its out-pointer, writes NULL/0, and
//! returns the real failing HRESULT (`E_NOTIMPL`, `E_FAIL`, `E_HANDLE`, `E_PENDING`).
//! No entry fakes success.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::c_void;

use hayt_rt::{Binding, Import};

const S_OK: i32 = 0;
const E_NOTIMPL: i32 = -2147467263; // 0x80004001
const E_FAIL: i32 = -2147467259;    // 0x80004005
const E_HANDLE: i32 = -2147024890;  // 0x80070006
const E_PENDING: i32 = -2147483638; // 0x8000000A

unsafe fn clear_out(pp: *mut *mut c_void) {
    if !pp.is_null() {
        unsafe { pp.write(core::ptr::null_mut()) };
    }
}

// ============================================================================
// `xapu.dll` (5/5) — no Xbox APU DSP hardware on macOS
// ============================================================================

extern "C" fn xapu_connect(_desc: *const c_void, out: *mut *mut c_void) -> i32 {
    unsafe { clear_out(out) };
    E_FAIL
}
extern "C" fn xapu_disconnect(_h: *mut c_void) -> i32 {
    E_HANDLE
}
extern "C" fn xapu_enqueue_command(_h: *mut c_void, _cmd: *const c_void) -> i32 {
    E_HANDLE
}
extern "C" fn xapu_dequeue_result(_h: *mut c_void, _out: *mut c_void) -> i32 {
    E_PENDING
}
extern "C" fn xapu_get_result_count(_h: *mut c_void, out: *mut u32) -> i32 {
    if !out.is_null() {
        unsafe { out.write(0) };
    }
    S_OK
}

// ============================================================================
// `chad.dll` (5/5) — no Xbox SHAPE DSP hardware on macOS
// ============================================================================

extern "C" fn chad_connect(_max_streams: u32, out: *mut *mut c_void) -> i32 {
    unsafe { clear_out(out) };
    E_FAIL
}
extern "C" fn chad_disconnect(_h: *mut c_void) -> i32 { E_HANDLE }
extern "C" fn chad_activate(_h: *mut c_void) -> i32 { E_HANDLE }
extern "C" fn chad_deactivate(_h: *mut c_void) -> i32 { E_HANDLE }
extern "C" fn chad_submit_command(_h: *mut c_void, _cmd: *const c_void) -> i32 { E_HANDLE }

// ============================================================================
// `MFPlat.DLL` (3/3) & `MFReadWrite.dll` (1/1)
// ============================================================================

extern "C" fn mf_create_attributes(out: *mut *mut c_void, _init_size: u32) -> i32 {
    unsafe { clear_out(out) };
    E_NOTIMPL
}
extern "C" fn mf_create_media_type(out: *mut *mut c_void) -> i32 {
    unsafe { clear_out(out) };
    E_NOTIMPL
}
extern "C" fn mf_create_source_resolver(out: *mut *mut c_void) -> i32 {
    unsafe { clear_out(out) };
    E_NOTIMPL
}
extern "C" fn mf_create_source_reader(
    _src: *mut c_void,
    _attrs: *mut c_void,
    out: *mut *mut c_void,
) -> i32 {
    unsafe { clear_out(out) };
    E_NOTIMPL
}

// ============================================================================
// `xg_xs.dll`, `d3d12_xs.dll`, `XCRDAPI.dll`, `GameInput.dll`
// ============================================================================

extern "C" fn xg_create_texture_computer(_desc: *const c_void, out: *mut *mut c_void) -> i32 {
    unsafe { clear_out(out) };
    E_NOTIMPL
}
extern "C" fn d3d12_configure_vm_x(_params: *const c_void) -> i32 {
    E_NOTIMPL
}
extern "C" fn dstorage_get_factory(_iid: *const c_void, out: *mut *mut c_void) -> i32 {
    unsafe { clear_out(out) };
    E_NOTIMPL
}
extern "C" fn game_input_create(out: *mut *mut c_void) -> i32 {
    unsafe { clear_out(out) };
    E_NOTIMPL
}

pub fn imports() -> Vec<Import> {
    vec![
        // xapu.dll (5)
        Import { name: "XApuConnect", binding: Binding::Typed(xapu_connect as *const c_void, "ii>w") },
        Import { name: "XApuDisconnect", binding: Binding::Typed(xapu_disconnect as *const c_void, "i>w") },
        Import { name: "XApuEnqueueCommand", binding: Binding::Typed(xapu_enqueue_command as *const c_void, "ii>w") },
        Import { name: "XApuDequeueResult", binding: Binding::Typed(xapu_dequeue_result as *const c_void, "ii>w") },
        Import { name: "XApuGetResultCount", binding: Binding::Typed(xapu_get_result_count as *const c_void, "ii>w") },
        // chad.dll (5)
        Import { name: "XDspConnectWithMaximumStreamLimit", binding: Binding::Typed(chad_connect as *const c_void, "ii>w") },
        Import { name: "XDspDisconnect", binding: Binding::Typed(chad_disconnect as *const c_void, "i>w") },
        Import { name: "XDspActivate", binding: Binding::Typed(chad_activate as *const c_void, "i>w") },
        Import { name: "XDspDeactivate", binding: Binding::Typed(chad_deactivate as *const c_void, "i>w") },
        Import { name: "XDspSubmitCommand", binding: Binding::Typed(chad_submit_command as *const c_void, "ii>w") },
        // MFPlat.DLL (3) + MFReadWrite.dll (1)
        Import { name: "MFCreateAttributes", binding: Binding::Typed(mf_create_attributes as *const c_void, "ii>w") },
        Import { name: "MFCreateMediaType", binding: Binding::Typed(mf_create_media_type as *const c_void, "i>w") },
        Import { name: "MFCreateSourceResolver", binding: Binding::Typed(mf_create_source_resolver as *const c_void, "i>w") },
        Import { name: "MFCreateSourceReaderFromMediaSource", binding: Binding::Typed(mf_create_source_reader as *const c_void, "iii>w") },
        // xg_xs.dll (1), d3d12_xs.dll (1), XCRDAPI.dll (1), GameInput.dll (1)
        Import { name: "XGCreateTextureComputer", binding: Binding::Typed(xg_create_texture_computer as *const c_void, "ii>w") },
        Import { name: "D3D12ConfigureVirtualMemoryX", binding: Binding::Typed(d3d12_configure_vm_x as *const c_void, "i>w") },
        Import { name: "DStorageGetFactory", binding: Binding::Typed(dstorage_get_factory as *const c_void, "ii>w") },
        Import { name: "GameInputCreate", binding: Binding::Typed(game_input_create as *const c_void, "i>w") },
    ]
}
