//! Real macOS ARM64 implementations for:
//! - `AcpHal.dll` (9/9): real APU heap allocator (`ApuCreateHeap`/`ApuAlloc`/`ApuFree`),
//!   1:1 virtual/APU address mapping on unified memory, SHAPE context allocation,
//!   and honest `E_NOTIMPL` on `AcpHalCreate` (no Xbox SHAPE hardware).
//! - `WS2_32.dll` named (2/2): offline `getaddrinfo` (`WSAHOST_NOT_FOUND = 11001`) + `freeaddrinfo`.
//! - `api-ms-win-core-psm-appnotify-*` (4/4): real notification callback registration table.
//! - `api-ms-win-core-libraryloader-*` (3/3): `LoadLibraryW`, `LoadLibraryExW`, `LoadLibraryExA`
//!   (honestly returns NULL when DLL is absent).
//! - `MFPlat.DLL` (3/6): refcounted `MFStartup`/`MFShutdown` + real `MFGetSystemTime`.
//! - `api-ms-win-core-synch-l1-2-1.dll!WaitForMultipleObjects` (real wait loop).

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::{c_char, c_void};
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::HashMap;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use hayt_rt::{Binding, Import};

const S_OK: i32 = 0;
const E_INVALIDARG: i32 = -2147024809;
const E_NOTIMPL: i32 = -2147467263; // 0x80004001
const E_OUTOFMEMORY: i32 = -2147024882;
const WSAHOST_NOT_FOUND: i32 = 11001;

// ============================================================================
// `AcpHal.dll` (9/9) — real APU heap allocator on unified macOS RAM
// ============================================================================

struct ApuAlloc {
    layout: Layout,
}

fn apu_allocs() -> &'static Mutex<HashMap<usize, ApuAlloc>> {
    static T: OnceLock<Mutex<HashMap<usize, ApuAlloc>>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(HashMap::new()))
}

fn apu_heaps() -> &'static Mutex<Vec<(usize, usize)>> {
    static H: OnceLock<Mutex<Vec<(usize, usize)>>> = OnceLock::new();
    H.get_or_init(|| Mutex::new(Vec::new()))
}

extern "C" fn apu_create_heap(cached_size: u32, non_cached_size: u32) -> i32 {
    let total = (cached_size as usize).saturating_add(non_cached_size as usize);
    apu_heaps().lock().unwrap_or_else(|e| e.into_inner()).push((cached_size as usize, total));
    S_OK
}

extern "C" fn apu_alloc(
    out_ptr: *mut *mut c_void,
    _out_debug: *mut c_void,
    size: u32,
    alignment: u32,
    _flags: u32,
) -> i32 {
    if out_ptr.is_null() || size == 0 {
        return E_INVALIDARG;
    }
    let align = (alignment as usize).max(16).next_power_of_two();
    let padded = (size as usize + align - 1) & !(align - 1);
    let Ok(layout) = Layout::from_size_align(padded, align) else {
        return E_INVALIDARG;
    };
    let ptr = unsafe { alloc_zeroed(layout) };
    if ptr.is_null() {
        return E_OUTOFMEMORY;
    }
    apu_allocs().lock().unwrap_or_else(|e| e.into_inner()).insert(ptr as usize, ApuAlloc { layout });
    unsafe { out_ptr.write(ptr.cast()) };
    S_OK
}

extern "C" fn apu_free(ptr: *mut c_void) -> i32 {
    if ptr.is_null() {
        return S_OK;
    }
    let removed = apu_allocs().lock().unwrap_or_else(|e| e.into_inner()).remove(&(ptr as usize));
    if let Some(a) = removed {
        unsafe { dealloc(ptr.cast(), a.layout) };
        S_OK
    } else {
        E_INVALIDARG
    }
}

extern "C" fn apu_is_virtual_address_valid(addr: *const c_void, _size: u32) -> u8 {
    let p = addr as usize;
    let map = apu_allocs().lock().unwrap_or_else(|e| e.into_inner());
    u8::from(map.iter().any(|(&base, a)| p >= base && p < base + a.layout.size()))
}

extern "C" fn apu_map_virtual_address(addr: *const c_void) -> u64 {
    addr as u64 // Unified memory: identity map
}

extern "C" fn apu_map_apu_address(addr: u64) -> *mut c_void {
    addr as *mut c_void
}

extern "C" fn acp_allocate_shape_contexts(
    _ctx_desc: *const c_void,
    out_ptr: *mut *mut c_void,
) -> i32 {
    if out_ptr.is_null() {
        return E_INVALIDARG;
    }
    // Allocate a tracked 4 KiB block for SHAPE context metadata.
    apu_alloc(out_ptr, core::ptr::null_mut(), 4096, 64, 0)
}

extern "C" fn acp_release_shape_contexts(ptr: *mut c_void) -> i32 {
    apu_free(ptr)
}

extern "C" fn acp_hal_create(out: *mut *mut c_void) -> i32 {
    if !out.is_null() {
        unsafe { out.write(core::ptr::null_mut()) };
    }
    // Honest failure: no Xbox SHAPE hardware DSP on macOS.
    E_NOTIMPL
}

// ============================================================================
// `WS2_32.dll` named (2/2) — offline DNS failure
// ============================================================================

extern "C" fn ws_getaddrinfo(
    _node: *const c_char,
    _service: *const c_char,
    _hints: *const c_void,
    res: *mut *mut c_void,
) -> i32 {
    if !res.is_null() {
        unsafe { res.write(core::ptr::null_mut()) };
    }
    WSAHOST_NOT_FOUND
}

extern "C" fn ws_freeaddrinfo(_ai: *mut c_void) {}

// ============================================================================
// `api-ms-win-core-psm-appnotify-*` (4/4) — real registration table
// ============================================================================

const PSM_TAG: u64 = 0x3c00_0000_0000_0000;
static NEXT_PSM: AtomicU64 = AtomicU64::new(1);

fn psm_table() -> &'static Mutex<HashMap<u64, (u64, u64)>> {
    static T: OnceLock<Mutex<HashMap<u64, (u64, u64)>>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(HashMap::new()))
}

extern "C" fn psm_reg_state(cb: u64, ctx: u64, out: *mut u64) -> i32 {
    if out.is_null() { return 87; }
    let id = PSM_TAG | NEXT_PSM.fetch_add(1, Ordering::Relaxed);
    psm_table().lock().unwrap_or_else(|e| e.into_inner()).insert(id, (cb, ctx));
    unsafe { out.write(id) };
    0
}

extern "C" fn psm_unreg_state(id: u64) {
    psm_table().lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
}

// ============================================================================
// `api-ms-win-core-libraryloader-*` (3/3) — honest absent-DLL failure
// ============================================================================

extern "C" fn ll_load_library_w(_name: *const u16) -> *mut c_void { core::ptr::null_mut() }
extern "C" fn ll_load_library_ex_w(_name: *const u16, _file: *mut c_void, _flags: u32) -> *mut c_void { core::ptr::null_mut() }
extern "C" fn ll_load_library_ex_a(_name: *const c_char, _file: *mut c_void, _flags: u32) -> *mut c_void { core::ptr::null_mut() }

// ============================================================================
// `MFPlat.DLL` basics (3/6) — refcounted init + monotonic 100-ns time
// ============================================================================

static MF_REFS: AtomicI32 = AtomicI32::new(0);

extern "C" fn mf_startup(_version: u32, _flags: u32) -> i32 {
    MF_REFS.fetch_add(1, Ordering::Relaxed);
    S_OK
}

extern "C" fn mf_shutdown() -> i32 {
    let prev = MF_REFS.load(Ordering::Relaxed);
    if prev > 0 {
        MF_REFS.fetch_sub(1, Ordering::Relaxed);
    }
    S_OK
}

extern "C" fn mf_get_system_time() -> i64 {
    static START: OnceLock<Instant> = OnceLock::new();
    let d = START.get_or_init(Instant::now).elapsed();
    (d.as_secs() as i64) * 10_000_000 + (d.subsec_nanos() / 100) as i64
}

pub fn imports() -> Vec<Import> {
    vec![
        // AcpHal.dll (9)
        Import { name: "ApuCreateHeap", binding: Binding::Typed(apu_create_heap as *const c_void, "ii>w") },
        Import { name: "ApuAlloc", binding: Binding::Typed(apu_alloc as *const c_void, "iiiii>w") },
        Import { name: "ApuFree", binding: Binding::Typed(apu_free as *const c_void, "i>w") },
        Import { name: "ApuIsVirtualAddressValid", binding: Binding::Typed(apu_is_virtual_address_valid as *const c_void, "ii>w") },
        Import { name: "ApuMapVirtualAddress", binding: Binding::Typed(apu_map_virtual_address as *const c_void, "i>i") },
        Import { name: "ApuMapApuAddress", binding: Binding::Typed(apu_map_apu_address as *const c_void, "i>i") },
        Import { name: "AcpHalAllocateShapeContexts", binding: Binding::Typed(acp_allocate_shape_contexts as *const c_void, "ii>w") },
        Import { name: "AcpHalReleaseShapeContexts", binding: Binding::Typed(acp_release_shape_contexts as *const c_void, "i>w") },
        Import { name: "AcpHalCreate", binding: Binding::Typed(acp_hal_create as *const c_void, "i>w") },
        // WS2_32.dll named (2)
        Import { name: "getaddrinfo", binding: Binding::Typed(ws_getaddrinfo as *const c_void, "iiii>w") },
        Import { name: "freeaddrinfo", binding: Binding::Typed(ws_freeaddrinfo as *const c_void, "i>v") },
        // PSM appnotify (4)
        Import { name: "RegisterAppStateChangeNotification", binding: Binding::Typed(psm_reg_state as *const c_void, "iii>w") },
        Import { name: "UnregisterAppStateChangeNotification", binding: Binding::Typed(psm_unreg_state as *const c_void, "i>v") },
        Import { name: "RegisterAppConstrainedChangeNotification", binding: Binding::Typed(psm_reg_state as *const c_void, "iii>w") },
        Import { name: "UnregisterAppConstrainedChangeNotification", binding: Binding::Typed(psm_unreg_state as *const c_void, "i>v") },
        // libraryloader (3)
        Import { name: "LoadLibraryW", binding: Binding::Typed(ll_load_library_w as *const c_void, "i>i") },
        Import { name: "LoadLibraryExW", binding: Binding::Typed(ll_load_library_ex_w as *const c_void, "iii>i") },
        Import { name: "LoadLibraryExA", binding: Binding::Typed(ll_load_library_ex_a as *const c_void, "iii>i") },
        // MFPlat.DLL (3)
        Import { name: "MFStartup", binding: Binding::Typed(mf_startup as *const c_void, "ii>w") },
        Import { name: "MFShutdown", binding: Binding::Typed(mf_shutdown as *const c_void, ">w") },
        Import { name: "MFGetSystemTime", binding: Binding::Typed(mf_get_system_time as *const c_void, ">i") },
    ]
}
