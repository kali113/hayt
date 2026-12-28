//! macOS ARM64 backing for the core Win32 functions used by `hayt-gpu` and `hayt-hle`,
//! implemented directly over `hayt-platform`. Exported by name so `windows-sys` calls
//! link straight into these functions on `aarch64-apple-darwin`.

#![allow(non_snake_case, non_camel_case_types, clippy::missing_safety_doc)]

use core::ffi::c_void;
use std::sync::atomic::AtomicU32;
use std::time::Duration;

use crate::mem::{Protect, alloc, decommit, protect, query, release};
use crate::sync;

pub const MEM_COMMIT: u32 = 0x1000;
pub const MEM_RESERVE: u32 = 0x2000;
pub const MEM_DECOMMIT: u32 = 0x4000;
pub const MEM_RELEASE: u32 = 0x8000;

pub const PAGE_NOACCESS: u32 = 0x01;
pub const PAGE_READONLY: u32 = 0x02;
pub const PAGE_READWRITE: u32 = 0x04;
pub const PAGE_EXECUTE_READ: u32 = 0x20;
pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MEMORY_BASIC_INFORMATION {
    pub BaseAddress: *mut c_void,
    pub AllocationBase: *mut c_void,
    pub AllocationProtect: u32,
    pub PartitionId: u16,
    pub RegionSize: usize,
    pub State: u32,
    pub Protect: u32,
    pub Type: u32,
}

fn to_protect(p: u32) -> Protect {
    match p & 0xff {
        PAGE_NOACCESS => Protect::NO_ACCESS,
        PAGE_READONLY => Protect::READ,
        PAGE_READWRITE => Protect::READ_WRITE,
        PAGE_EXECUTE_READ => Protect::READ_EXECUTE,
        PAGE_EXECUTE_READWRITE => Protect::READ_WRITE_EXECUTE,
        other => panic!("hayt-platform::win32: unsupported page protection {other:#x}"),
    }
}

fn from_protect(p: Protect) -> u32 {
    match p {
        Protect::NO_ACCESS => PAGE_NOACCESS,
        Protect::READ => PAGE_READONLY,
        Protect::READ_WRITE => PAGE_READWRITE,
        Protect::READ_EXECUTE => PAGE_EXECUTE_READ,
        Protect::READ_WRITE_EXECUTE => PAGE_EXECUTE_READWRITE,
        _ => PAGE_READWRITE,
    }
}

#[unsafe(export_name = "VirtualAlloc")]
pub unsafe extern "C" fn VirtualAlloc(
    addr: *const c_void,
    size: usize,
    alloc_type: u32,
    fl_protect: u32,
) -> *mut c_void {
    let at = if addr.is_null() {
        None
    } else {
        Some(addr as usize)
    };
    let prot = to_protect(fl_protect);
    if alloc_type & (MEM_RESERVE | MEM_COMMIT) != 0 {
        // SAFETY: forwarded to `hayt_platform::mem::alloc`.
        unsafe { alloc(at, size, prot) }.map_or(core::ptr::null_mut(), |p| p.cast())
    } else if alloc_type & MEM_COMMIT != 0 && !addr.is_null() {
        // SAFETY: forwarded to `hayt_platform::mem::commit`.
        unsafe { crate::mem::commit(addr as *mut u8, size, prot) }
            .map_or(core::ptr::null_mut(), |()| addr as *mut c_void)
    } else {
        panic!("hayt-platform::win32::VirtualAlloc: unsupported flags {alloc_type:#x}");
    }
}

#[unsafe(export_name = "VirtualFree")]
pub unsafe extern "C" fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32 {
    if addr.is_null() {
        return 0;
    }
    if free_type & MEM_DECOMMIT != 0 {
        // SAFETY: forwarded to `hayt_platform::mem::decommit`.
        i32::from(unsafe { decommit(addr.cast(), size) }.is_ok())
    } else if free_type & MEM_RELEASE != 0 {
        let len = if size != 0 {
            size
        } else {
            query(addr as usize).map_or(0, |r| r.len)
        };
        if len == 0 {
            return 0;
        }
        // SAFETY: forwarded to `hayt_platform::mem::release`.
        i32::from(unsafe { release(addr.cast(), len) }.is_ok())
    } else {
        panic!("hayt-platform::win32::VirtualFree: unsupported flags {free_type:#x}");
    }
}

#[unsafe(export_name = "VirtualProtect")]
pub unsafe extern "C" fn VirtualProtect(
    addr: *const c_void,
    size: usize,
    new_protect: u32,
    old_protect: *mut u32,
) -> i32 {
    // SAFETY: forwarded to `hayt_platform::mem::protect`.
    match unsafe { protect(addr as *mut u8, size, to_protect(new_protect)) } {
        Ok(old) => {
            if !old_protect.is_null() {
                // SAFETY: caller supplied writable `old_protect`.
                unsafe { old_protect.write(from_protect(old)) };
            }
            1
        }
        Err(_) => 0,
    }
}

#[unsafe(export_name = "VirtualQuery")]
pub unsafe extern "C" fn VirtualQuery(
    addr: *const c_void,
    buf: *mut MEMORY_BASIC_INFORMATION,
    len: usize,
) -> usize {
    if buf.is_null() || len < core::mem::size_of::<MEMORY_BASIC_INFORMATION>() {
        return 0;
    }
    let Some(r) = query(addr as usize) else {
        return 0;
    };
    let info = MEMORY_BASIC_INFORMATION {
        BaseAddress: r.base as *mut c_void,
        AllocationBase: r.base as *mut c_void,
        AllocationProtect: from_protect(r.protect),
        PartitionId: 0,
        RegionSize: r.len,
        State: MEM_COMMIT,
        Protect: from_protect(r.protect),
        Type: 0x20000, // MEM_PRIVATE
    };
    // SAFETY: caller supplied writable `buf` of at least `size_of::<MEMORY_BASIC_INFORMATION>()`.
    unsafe { buf.write(info) };
    core::mem::size_of::<MEMORY_BASIC_INFORMATION>()
}

#[unsafe(export_name = "GetCurrentProcess")]
pub extern "C" fn GetCurrentProcess() -> *mut c_void {
    (-1isize) as *mut c_void
}

#[unsafe(export_name = "CloseHandle")]
pub unsafe extern "C" fn CloseHandle(_handle: *mut c_void) -> i32 {
    1
}

#[unsafe(export_name = "QueryPerformanceFrequency")]
pub unsafe extern "C" fn QueryPerformanceFrequency(freq: *mut i64) -> i32 {
    if !freq.is_null() {
        // SAFETY: caller supplied writable `freq`.
        unsafe { freq.write(1_000_000_000) };
    }
    1
}

#[unsafe(export_name = "QueryPerformanceCounter")]
pub unsafe extern "C" fn QueryPerformanceCounter(count: *mut i64) -> i32 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let ns = START.get_or_init(std::time::Instant::now).elapsed().as_nanos() as i64;
    if !count.is_null() {
        // SAFETY: caller supplied writable `count`.
        unsafe { count.write(ns) };
    }
    1
}

#[unsafe(export_name = "WaitOnAddress")]
pub unsafe extern "C" fn WaitOnAddress(
    address: *const c_void,
    compare: *const c_void,
    size: usize,
    timeout_ms: u32,
) -> i32 {
    let timeout = if timeout_ms == u32::MAX {
        None
    } else {
        Some(Duration::from_millis(u64::from(timeout_ms)))
    };
    if size != 4 || address.is_null() || compare.is_null() {
        panic!("hayt-platform::win32::WaitOnAddress: unsupported size {size}");
    }
    // SAFETY: caller guarantees live 4-byte aligned `address` and readable `compare`.
    let atom = unsafe { &*address.cast::<AtomicU32>() };
    let expected = unsafe { compare.cast::<u32>().read_unaligned() };
    i32::from(sync::wait_on_address(atom, expected, timeout))
}

#[unsafe(export_name = "WakeByAddressSingle")]
pub unsafe extern "C" fn WakeByAddressSingle(address: *const c_void) {
    if !address.is_null() {
        // SAFETY: caller guarantees live 4-byte aligned `address`.
        sync::wake_one(unsafe { &*address.cast::<AtomicU32>() });
    }
}

#[unsafe(export_name = "WakeByAddressAll")]
pub unsafe extern "C" fn WakeByAddressAll(address: *const c_void) {
    if !address.is_null() {
        // SAFETY: caller guarantees live 4-byte aligned `address`.
        sync::wake_all(unsafe { &*address.cast::<AtomicU32>() });
    }
}

#[unsafe(export_name = "Sleep")]
pub extern "C" fn Sleep(ms: u32) {
    std::thread::sleep(Duration::from_millis(u64::from(ms)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_alloc_protect_query_free_work_on_macos() {
        // SAFETY: allocates, protects, queries, and releases a private 64 KiB region.
        unsafe {
            let p = VirtualAlloc(
                core::ptr::null(),
                64 * 1024,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            );
            assert!(!p.is_null());
            (p as *mut u8).write(0x42);
            let mut old = 0u32;
            assert_eq!(VirtualProtect(p, 64 * 1024, PAGE_READONLY, &mut old), 1);
            assert_eq!(old, PAGE_READWRITE);
            let mut mbi = MEMORY_BASIC_INFORMATION::default();
            assert_eq!(
                VirtualQuery(p, &mut mbi, core::mem::size_of::<MEMORY_BASIC_INFORMATION>()),
                core::mem::size_of::<MEMORY_BASIC_INFORMATION>()
            );
            assert_eq!(mbi.Protect, PAGE_READONLY);
            assert_eq!(VirtualFree(p, 64 * 1024, MEM_RELEASE), 1);
        }
    }

    #[test]
    fn qpc_advances_monotonically() {
        let (mut f, mut t0, mut t1) = (0i64, 0i64, 0i64);
        // SAFETY: local stack outputs.
        unsafe {
            assert_eq!(QueryPerformanceFrequency(&mut f), 1);
            assert!(f > 0);
            assert_eq!(QueryPerformanceCounter(&mut t0), 1);
            Sleep(1);
            assert_eq!(QueryPerformanceCounter(&mut t1), 1);
        }
        assert!(t1 >= t0);
    }
}
