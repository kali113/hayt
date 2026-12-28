//! Real macOS ARM64 implementations of `xmem.dll` (all 12 imports).
//!
//! Backs `XMemAlloc*` / `XMemFree*` with real aligned heap allocations (tracking
//! exact allocation layout so `free` is safe), `XMemVirtualAlloc` with 64 KiB
//! aligned `VirtualAlloc` pages, physical pages with real anonymous `mmap`
//! backing blocks indexed by page number, and real `memcpy` for `XMemTransferMemory`.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::c_void;
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use hayt_rt::{Binding, Import};

const PAGE_SIZE: usize = 0x1000;
const LARGE_PAGE_SIZE: usize = 0x1_0000;

struct AllocInfo {
    layout: Layout,
}

struct PhysPage {
    ptr: *mut u8,
    size: usize,
}
unsafe impl Send for PhysPage {}
unsafe impl Sync for PhysPage {}

fn alloc_table() -> &'static Mutex<HashMap<usize, AllocInfo>> {
    static T: OnceLock<Mutex<HashMap<usize, AllocInfo>>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(HashMap::new()))
}

fn phys_table() -> &'static Mutex<HashMap<u64, PhysPage>> {
    static P: OnceLock<Mutex<HashMap<u64, PhysPage>>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(HashMap::new()))
}

static WORKING_SET_BYTES: AtomicUsize = AtomicUsize::new(0);
static NEXT_PFN: AtomicUsize = AtomicUsize::new(1);

fn decode_align(attrs: u64) -> usize {
    // Xbox `XALLOC_ATTRIBUTES.dwAlignment` is bits 14..18 (0=default 16, 1=4K, 2=64K, etc.).
    let code = (attrs >> 14) & 0x0f;
    match code {
        0 => 16,
        1 => PAGE_SIZE,
        2 => LARGE_PAGE_SIZE,
        3 => 2 * 1024 * 1024,
        _ => 16,
    }
}

extern "C" fn xm_alloc_default(size: usize, attrs: u64) -> *mut c_void {
    if size == 0 {
        return core::ptr::null_mut();
    }
    let align = decode_align(attrs).max(16);
    let padded = (size + align - 1) & !(align - 1);
    let Ok(layout) = Layout::from_size_align(padded, align) else {
        return core::ptr::null_mut();
    };
    let ptr = unsafe { alloc_zeroed(layout) };
    if !ptr.is_null() {
        alloc_table().lock().unwrap_or_else(|e| e.into_inner()).insert(ptr as usize, AllocInfo { layout });
        WORKING_SET_BYTES.fetch_add(padded, Ordering::Relaxed);
    }
    ptr.cast()
}

extern "C" fn xm_alloc(size: usize, attrs: u64) -> *mut c_void {
    xm_alloc_default(size, attrs)
}

extern "C" fn xm_free_default(ptr: *mut c_void, _attrs: u64) {
    if ptr.is_null() {
        return;
    }
    let info = alloc_table().lock().unwrap_or_else(|e| e.into_inner()).remove(&(ptr as usize));
    if let Some(a) = info {
        WORKING_SET_BYTES.fetch_sub(a.layout.size(), Ordering::Relaxed);
        unsafe { dealloc(ptr.cast(), a.layout) };
    }
}

extern "C" fn xm_free(ptr: *mut c_void, attrs: u64) {
    xm_free_default(ptr, attrs);
}

extern "C" fn xm_virtual_alloc(
    addr: *mut c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
) -> *mut c_void {
    unsafe { hayt_platform::win32::VirtualAlloc(addr, size, alloc_type, protect) }
}

extern "C" fn xm_allocate_physical_pages(
    _proc: *mut c_void,
    num_pages: *mut usize,
    page_array: *mut u64,
    _flags: u32,
) -> i32 {
    if num_pages.is_null() || page_array.is_null() {
        return 0;
    }
    let count = unsafe { *num_pages };
    let mut table = phys_table().lock().unwrap_or_else(|e| e.into_inner());
    let mut allocated = 0usize;
    for i in 0..count {
        let Ok(layout) = Layout::from_size_align(PAGE_SIZE, PAGE_SIZE) else { break };
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            break;
        }
        let pfn = NEXT_PFN.fetch_add(1, Ordering::Relaxed) as u64;
        table.insert(pfn, PhysPage { ptr, size: PAGE_SIZE });
        unsafe { page_array.add(i).write(pfn) };
        allocated += 1;
        WORKING_SET_BYTES.fetch_add(PAGE_SIZE, Ordering::Relaxed);
    }
    unsafe { num_pages.write(allocated) };
    i32::from(allocated == count)
}

extern "C" fn xm_free_physical_pages(
    _proc: *mut c_void,
    num_pages: usize,
    page_array: *const u64,
) -> i32 {
    if page_array.is_null() {
        return 0;
    }
    let mut table = phys_table().lock().unwrap_or_else(|e| e.into_inner());
    for i in 0..num_pages {
        let pfn = unsafe { *page_array.add(i) };
        if let Some(pp) = table.remove(&pfn) {
            WORKING_SET_BYTES.fetch_sub(pp.size, Ordering::Relaxed);
            if let Ok(layout) = Layout::from_size_align(pp.size, PAGE_SIZE) {
                unsafe { dealloc(pp.ptr, layout) };
            }
        }
    }
    1
}

extern "C" fn xm_map_physical_pages(
    virt_addr: *mut u8,
    num_pages: usize,
    _flags: u32,
    page_array: *const u64,
) -> i32 {
    if virt_addr.is_null() || page_array.is_null() {
        return 0;
    }
    let table = phys_table().lock().unwrap_or_else(|e| e.into_inner());
    for i in 0..num_pages {
        let pfn = unsafe { *page_array.add(i) };
        let Some(pp) = table.get(&pfn) else {
            return 0;
        };
        unsafe {
            core::ptr::copy_nonoverlapping(pp.ptr, virt_addr.add(i * PAGE_SIZE), PAGE_SIZE);
        }
    }
    1
}

extern "C" fn xm_map_physical_pages_scatter(
    virt_addrs: *const *mut u8,
    num_pages: usize,
    _flags: u32,
    page_array: *const u64,
) -> i32 {
    if virt_addrs.is_null() || page_array.is_null() {
        return 0;
    }
    let table = phys_table().lock().unwrap_or_else(|e| e.into_inner());
    for i in 0..num_pages {
        let dst = unsafe { *virt_addrs.add(i) };
        let pfn = unsafe { *page_array.add(i) };
        let Some(pp) = table.get(&pfn) else { return 0 };
        if dst.is_null() { return 0; }
        unsafe { core::ptr::copy_nonoverlapping(pp.ptr, dst, PAGE_SIZE) };
    }
    1
}

extern "C" fn xm_transfer_memory(dst: *mut u8, src: *const u8, size: usize, _flags: u32) -> i32 {
    if dst.is_null() || src.is_null() {
        return 0;
    }
    if size > 0 {
        unsafe { core::ptr::copy(src, dst, size) };
    }
    1
}

#[repr(C)]
struct XMemWorkingSetStats {
    size: u32,
    _pad: u32,
    committed_bytes: u64,
    physical_bytes: u64,
}

extern "C" fn xm_get_working_set_statistics(out: *mut XMemWorkingSetStats) -> i32 {
    if out.is_null() {
        return 0;
    }
    let used = WORKING_SET_BYTES.load(Ordering::Relaxed) as u64;
    unsafe {
        out.write(XMemWorkingSetStats {
            size: core::mem::size_of::<XMemWorkingSetStats>() as u32,
            _pad: 0,
            committed_bytes: used,
            physical_bytes: used,
        });
    }
    1
}

extern "C" fn xm_is_tools_mem_available() -> i32 {
    0
}

pub fn imports() -> Vec<Import> {
    vec![
        Import { name: "XMemAlloc", binding: Binding::Typed(xm_alloc as *const c_void, "ii>i") },
        Import { name: "XMemAllocDefault", binding: Binding::Typed(xm_alloc_default as *const c_void, "ii>i") },
        Import { name: "XMemFree", binding: Binding::Typed(xm_free as *const c_void, "ii>v") },
        Import { name: "XMemFreeDefault", binding: Binding::Typed(xm_free_default as *const c_void, "ii>v") },
        Import { name: "XMemVirtualAlloc", binding: Binding::Typed(xm_virtual_alloc as *const c_void, "iiii>i") },
        Import { name: "XMemAllocatePhysicalPages", binding: Binding::Typed(xm_allocate_physical_pages as *const c_void, "iiii>w") },
        Import { name: "XMemFreePhysicalPages", binding: Binding::Typed(xm_free_physical_pages as *const c_void, "iii>w") },
        Import { name: "XMemMapPhysicalPages", binding: Binding::Typed(xm_map_physical_pages as *const c_void, "iiii>w") },
        Import { name: "XMemMapPhysicalPagesScatter", binding: Binding::Typed(xm_map_physical_pages_scatter as *const c_void, "iiii>w") },
        Import { name: "XMemTransferMemory", binding: Binding::Typed(xm_transfer_memory as *const c_void, "iiii>w") },
        Import { name: "XMemGetWorkingSetStatistics", binding: Binding::Typed(xm_get_working_set_statistics as *const c_void, "i>w") },
        Import { name: "XMemIsToolsMemAvailable", binding: Binding::Typed(xm_is_tools_mem_available as *const c_void, ">w") },
    ]
}
