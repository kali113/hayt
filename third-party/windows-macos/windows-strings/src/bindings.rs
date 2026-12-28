#![allow(non_snake_case)]
// macOS ARM64 backing for windows-strings allocator bindings (uses libc malloc/free).

pub type BSTR = *const u16;
pub type HANDLE = *mut core::ffi::c_void;
pub type BOOL = i32;

unsafe extern "C" {
    fn malloc(size: usize) -> *mut core::ffi::c_void;
    fn calloc(nmemb: usize, size: usize) -> *mut core::ffi::c_void;
    fn free(ptr: *mut core::ffi::c_void);
}

pub unsafe fn GetProcessHeap() -> HANDLE {
    1usize as HANDLE
}

pub unsafe fn HeapAlloc(_hheap: HANDLE, dwflags: u32, dwbytes: usize) -> *mut core::ffi::c_void {
    if dwflags & 0x0000_0008 != 0 {
        unsafe { calloc(1, dwbytes.max(1)) }
    } else {
        unsafe { malloc(dwbytes.max(1)) }
    }
}

pub unsafe fn HeapFree(_hheap: HANDLE, _dwflags: u32, lpmem: *const core::ffi::c_void) -> BOOL {
    if !lpmem.is_null() {
        unsafe { free(lpmem as *mut core::ffi::c_void) };
    }
    1
}

pub unsafe fn SysAllocStringLen(strin: *const u16, ui: u32) -> BSTR {
    let bytes = (ui as usize) * 2;
    let total = 4 + bytes + 2;
    let raw = unsafe { malloc(total) } as *mut u8;
    if raw.is_null() {
        return core::ptr::null();
    }
    unsafe {
        (raw as *mut u32).write_unaligned(bytes as u32);
        let dst = raw.add(4) as *mut u16;
        if !strin.is_null() && ui > 0 {
            core::ptr::copy_nonoverlapping(strin, dst, ui as usize);
        } else {
            core::ptr::write_bytes(dst, 0, ui as usize);
        }
        dst.add(ui as usize).write(0);
        dst
    }
}

pub unsafe fn SysFreeString(bstrstring: BSTR) {
    if !bstrstring.is_null() {
        unsafe {
            let raw = (bstrstring as *mut u8).sub(4);
            free(raw as *mut core::ffi::c_void);
        }
    }
}

pub unsafe fn SysStringLen(pbstr: BSTR) -> u32 {
    if pbstr.is_null() {
        return 0;
    }
    unsafe { ((pbstr as *const u8).sub(4) as *const u32).read_unaligned() / 2 }
}
