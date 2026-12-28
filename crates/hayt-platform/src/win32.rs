//! macOS ARM64 backing for the core Win32 functions used by `hayt-gpu` and `hayt-hle`,
//! implemented directly over `hayt-platform`. Exported by name so `windows-sys` calls
//! link straight into these functions on `aarch64-apple-darwin`.

#![allow(non_snake_case, non_camel_case_types, clippy::missing_safety_doc)]

use core::ffi::c_void;
use std::collections::BTreeMap;
use std::sync::atomic::AtomicU32;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use crate::mem::{Protect, alloc, commit, decommit, page_size, protect, query, release, reserve};
use crate::sync;

pub const MEM_COMMIT: u32 = 0x1000;
pub const MEM_RESERVE: u32 = 0x2000;
pub const MEM_DECOMMIT: u32 = 0x4000;
pub const MEM_RELEASE: u32 = 0x8000;
pub const MEM_FREE: u32 = 0x1_0000;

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

#[derive(Clone, Debug)]
struct Reservation {
    len: usize,
    alloc_protect: u32,
    /// Sorted, non-overlapping committed ranges `[start, end)` inside this reservation.
    committed: Vec<(usize, usize)>,
}

impl Reservation {
    fn mark_committed(&mut self, start: usize, end: usize) {
        self.committed.push((start, end));
        self.committed.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(self.committed.len());
        for (s, e) in self.committed.drain(..) {
            if let Some(last) = merged.last_mut()
                && s <= last.1
            {
                last.1 = last.1.max(e);
            } else {
                merged.push((s, e));
            }
        }
        self.committed = merged;
    }

    fn mark_decommitted(&mut self, start: usize, end: usize) {
        let mut out = Vec::with_capacity(self.committed.len() + 1);
        for (s, e) in self.committed.drain(..) {
            if e <= start || s >= end {
                out.push((s, e));
            } else {
                if s < start {
                    out.push((s, start));
                }
                if e > end {
                    out.push((end, e));
                }
            }
        }
        self.committed = out;
    }

    fn is_committed(&self, addr: usize) -> bool {
        self.committed.iter().any(|&(s, e)| addr >= s && addr < e)
    }
}

fn reservations() -> &'static Mutex<BTreeMap<usize, Reservation>> {
    static TABLE: OnceLock<Mutex<BTreeMap<usize, Reservation>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn find_reservation(table: &BTreeMap<usize, Reservation>, addr: usize) -> Option<(usize, &Reservation)> {
    let (&base, res) = table.range(..=addr).next_back()?;
    if addr < base.saturating_add(res.len) {
        Some((base, res))
    } else {
        None
    }
}

fn find_reservation_mut(
    table: &mut BTreeMap<usize, Reservation>,
    addr: usize,
) -> Option<(usize, &mut Reservation)> {
    let (&base, res) = table.range_mut(..=addr).next_back()?;
    if addr < base.saturating_add(res.len) {
        Some((base, res))
    } else {
        None
    }
}

fn round_range(addr: usize, size: usize) -> (usize, usize) {
    let ps = page_size();
    let start = addr & !(ps - 1);
    let end = addr.saturating_add(size).div_ceil(ps).saturating_mul(ps);
    (start, end)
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
    if size == 0 {
        return core::ptr::null_mut();
    }
    let ps = page_size();
    let want_reserve = alloc_type & MEM_RESERVE != 0;
    let want_commit = alloc_type & MEM_COMMIT != 0;
    let prot = to_protect(fl_protect);

    if want_reserve {
        let at = if addr.is_null() {
            None
        } else {
            Some(addr as usize)
        };
        let rounded = size.div_ceil(ps).saturating_mul(ps);
        let ptr = if want_commit {
            // SAFETY: fresh anonymous RW/prot region owned by the reservation table.
            unsafe { alloc(at, rounded, prot) }
        } else {
            // SAFETY: fresh anonymous reserved region with NO_ACCESS pages.
            unsafe { reserve(at, rounded) }
        };
        let Ok(p) = ptr else {
            return core::ptr::null_mut();
        };
        let base = p as usize;
        let committed = if want_commit {
            vec![(base, base + rounded)]
        } else {
            Vec::new()
        };
        reservations()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                base,
                Reservation {
                    len: rounded,
                    alloc_protect: fl_protect & 0xff,
                    committed,
                },
            );
        p.cast()
    } else if want_commit && !addr.is_null() {
        let (start, end) = round_range(addr as usize, size);
        // SAFETY: commits pages within an existing reservation.
        if unsafe { commit(start as *mut u8, end - start, prot) }.is_err() {
            return core::ptr::null_mut();
        }
        let mut table = reservations().lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, res)) = find_reservation_mut(&mut table, start) {
            res.mark_committed(start, end);
        }
        start as *mut c_void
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
        let (start, end) = round_range(addr as usize, size);
        // SAFETY: caller decommits pages inside a live reservation.
        let ok = unsafe { decommit(start as *mut u8, end - start) }.is_ok();
        if ok {
            let mut table = reservations().lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, res)) = find_reservation_mut(&mut table, start) {
                res.mark_decommitted(start, end);
            }
        }
        i32::from(ok)
    } else if free_type & MEM_RELEASE != 0 {
        let key = addr as usize;
        let tracked = reservations()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
        let len = if let Some(res) = tracked {
            res.len
        } else if size != 0 {
            size
        } else {
            query(key).map_or(0, |r| r.len)
        };
        if len == 0 {
            return 0;
        }
        // SAFETY: releases the full tracked reservation range.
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
    let a = addr as usize;
    let table = reservations().lock().unwrap_or_else(|e| e.into_inner());
    let tracked = find_reservation(&table, a).map(|(b, r)| (b, r.clone()));
    drop(table);

    let Some(r) = query(a) else {
        if let Some((base, res)) = tracked {
            let state = if res.is_committed(a) {
                MEM_COMMIT
            } else {
                MEM_RESERVE
            };
            let info = MEMORY_BASIC_INFORMATION {
                BaseAddress: base as *mut c_void,
                AllocationBase: base as *mut c_void,
                AllocationProtect: res.alloc_protect,
                PartitionId: 0,
                RegionSize: res.len.saturating_sub(a - base),
                State: state,
                Protect: if state == MEM_COMMIT {
                    res.alloc_protect
                } else {
                    0
                },
                Type: 0x20000,
            };
            // SAFETY: caller supplied writable `buf` of sufficient size.
            unsafe { buf.write(info) };
            return core::mem::size_of::<MEMORY_BASIC_INFORMATION>();
        }
        return 0;
    };

    let (alloc_base, alloc_protect, state, prot) = if let Some((base, res)) = tracked {
        let is_comm = res.is_committed(a);
        (
            base as *mut c_void,
            res.alloc_protect,
            if is_comm { MEM_COMMIT } else { MEM_RESERVE },
            if is_comm {
                from_protect(r.protect)
            } else {
                0
            },
        )
    } else {
        (
            r.base as *mut c_void,
            from_protect(r.protect),
            MEM_COMMIT,
            from_protect(r.protect),
        )
    };

    let info = MEMORY_BASIC_INFORMATION {
        BaseAddress: r.base as *mut c_void,
        AllocationBase: alloc_base,
        AllocationProtect: alloc_protect,
        PartitionId: 0,
        RegionSize: r.len,
        State: state,
        Protect: prot,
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
            assert_eq!(mbi.State, MEM_COMMIT);
            assert_eq!(mbi.AllocationBase, p);
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 1);
        }
    }

    #[test]
    fn reserve_partial_commit_protect_query_and_release_size_zero() {
        let total = 256 * 1024;
        let second_64k = 64 * 1024;
        let ps = page_size();
        // SAFETY: owns the 256 KiB reservation throughout this test.
        unsafe {
            let base = VirtualAlloc(core::ptr::null(), total, MEM_RESERVE, PAGE_NOACCESS);
            assert!(!base.is_null());

            let mut mbi = MEMORY_BASIC_INFORMATION::default();
            let sz = core::mem::size_of::<MEMORY_BASIC_INFORMATION>();
            assert_eq!(VirtualQuery(base, &mut mbi, sz), sz);
            assert_eq!(mbi.AllocationBase, base);
            assert_eq!(mbi.State, MEM_RESERVE);

            let commit_at = (base as *mut u8).add(second_64k) as *mut c_void;
            let got = VirtualAlloc(commit_at, 64 * 1024, MEM_COMMIT, PAGE_READWRITE);
            assert_eq!(got, commit_at);

            (commit_at as *mut u8).write(0x7f);
            assert_eq!((commit_at as *mut u8).read(), 0x7f);

            let mut old = 0u32;
            assert_eq!(VirtualProtect(commit_at, ps, PAGE_READONLY, &mut old), 1);
            assert_eq!(old, PAGE_READWRITE);

            let mut mbi2 = MEMORY_BASIC_INFORMATION::default();
            assert_eq!(VirtualQuery(commit_at, &mut mbi2, sz), sz);
            assert_eq!(mbi2.AllocationBase, base);
            assert_eq!(mbi2.State, MEM_COMMIT);
            assert_eq!(mbi2.Protect, PAGE_READONLY);

            assert_eq!(VirtualFree(base, 0, MEM_RELEASE), 1);

            // Verify every 64 KiB chunk of the released 256 KiB range is now free.
            for off in (0..total).step_by(64 * 1024) {
                let mut mbi_after = MEMORY_BASIC_INFORMATION::default();
                let addr = (base as *mut u8).add(off) as *const c_void;
                let r = VirtualQuery(addr, &mut mbi_after, sz);
                assert_eq!(r, 0, "region at offset {off:#x} is still mapped after MEM_RELEASE");
            }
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
