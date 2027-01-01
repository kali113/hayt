//! macOS ARM64 backing for the core Win32 functions used by `hayt-gpu` and `hayt-hle`,
//! implemented directly over `hayt-platform`. Exported by name so `windows-sys` calls
//! link straight into these functions on `aarch64-apple-darwin`.

#![allow(non_snake_case, non_camel_case_types, clippy::missing_safety_doc)]

use core::ffi::c_void;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use crate::mem::{
    PagePool, Protect, alloc, commit, decommit, footprint, next_region, page_size, protect, query,
    release, reserve, reserve_in,
};
use crate::sync;
pub use crate::fault::{EXCEPTION_POINTERS, EXCEPTION_RECORD};

pub const MEM_COMMIT: u32 = 0x1000;
pub const MEM_RESERVE: u32 = 0x2000;
pub const MEM_DECOMMIT: u32 = 0x4000;
pub const MEM_RELEASE: u32 = 0x8000;
pub const MEM_FREE: u32 = 0x1_0000;
pub const MEM_RESERVE_PLACEHOLDER: u32 = 0x4_0000;
pub const MEM_WRITE_WATCH: u32 = 0x20_0000;
pub const MEM_PRESERVE_PLACEHOLDER: u32 = 0x2;
pub const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
pub const MEM_EXTENDED_PARAMETER_ADDRESS_REQUIREMENTS: u64 = 1;

const INVALID_HANDLE_VALUE: *mut c_void = (-1isize) as *mut c_void;
const WAIT_OBJECT_0: u32 = 0;
const WAIT_TIMEOUT: u32 = 0x102;
const WAIT_FAILED: u32 = 0xFFFF_FFFF;
const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;
const ERROR_FILE_NOT_FOUND: u32 = 2;

const FILE_MAP_READ: u32 = 0x4;
const FILE_MAP_WRITE: u32 = 0x2;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MEMORY_MAPPED_VIEW_ADDRESS {
    pub Value: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MEM_ADDRESS_REQUIREMENTS {
    pub LowestStartingAddress: *mut c_void,
    pub HighestEndingAddress: *mut c_void,
    pub Alignment: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MEM_EXTENDED_PARAMETER {
    pub Type: u64,
    pub Pointer: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SYSTEM_INFO {
    pub dwOemId: u32,
    pub dwPageSize: u32,
    pub lpMinimumApplicationAddress: *mut c_void,
    pub lpMaximumApplicationAddress: *mut c_void,
    pub dwActiveProcessorMask: usize,
    pub dwNumberOfProcessors: u32,
    pub dwProcessorType: u32,
    pub dwAllocationGranularity: u32,
    pub wProcessorLevel: u16,
    pub wProcessorRevision: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MEMORYSTATUSEX {
    pub dwLength: u32,
    pub dwMemoryLoad: u32,
    pub ullTotalPhys: u64,
    pub ullAvailPhys: u64,
    pub ullTotalPageFile: u64,
    pub ullAvailPageFile: u64,
    pub ullTotalVirtual: u64,
    pub ullAvailVirtual: u64,
    pub ullAvailExtendedVirtual: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PROCESS_MEMORY_COUNTERS {
    pub cb: u32,
    pub PageFaultCount: u32,
    pub PeakWorkingSetSize: usize,
    pub WorkingSetSize: usize,
    pub QuotaPeakPagedPoolUsage: usize,
    pub QuotaPagedPoolUsage: usize,
    pub QuotaPeakNonPagedPoolUsage: usize,
    pub QuotaNonPagedPoolUsage: usize,
    pub PagefileUsage: usize,
    pub PeakPagefileUsage: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct FILETIME {
    pub dwLowDateTime: u32,
    pub dwHighDateTime: u32,
}

enum HandleObj {
    Event(Arc<sync::Event>),
    Section(Arc<PagePool>),
}

/// Handle values start high and remain 4-byte aligned so they never collide with
/// null (0) or pseudo-handles (`-1` process, `-2` thread).
fn next_handle() -> usize {
    static NEXT: AtomicU64 = AtomicU64::new(0x1000_0000);
    NEXT.fetch_add(4, Ordering::Relaxed) as usize
}

fn handles() -> &'static Mutex<BTreeMap<usize, HandleObj>> {
    static TABLE: OnceLock<Mutex<BTreeMap<usize, HandleObj>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

#[derive(Clone, Copy)]
struct MappedView {
    len: usize,
    preserve_placeholder: bool,
}

fn mapped_views() -> &'static Mutex<BTreeMap<usize, MappedView>> {
    static TABLE: OnceLock<Mutex<BTreeMap<usize, MappedView>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

unsafe extern "C" {
    static mach_task_self_: u32;
    fn getpid() -> i32;
    fn sched_yield() -> i32;
    fn backtrace(array: *mut *mut c_void, size: i32) -> i32;
    fn sysctlbyname(
        name: *const core::ffi::c_char,
        oldp: *mut c_void,
        oldlenp: *mut usize,
        newp: *mut c_void,
        newlen: usize,
    ) -> i32;
    fn mach_vm_read_overwrite(
        target_task: u32,
        address: u64,
        size: u64,
        data: u64,
        outsize: *mut u64,
    ) -> i32;
    fn clock_gettime_nsec_np(clock_id: u32) -> u64;
}

const CLOCK_THREAD_CPUTIME_ID: u32 = 16;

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
    /// Made with `MEM_WRITE_WATCH`.
    write_watch: bool,
    /// Sorted, non-overlapping committed ranges `[start, end)` inside this reservation.
    committed: Vec<(usize, usize)>,
}

impl Reservation {
    /// Whether all of `[start, end)` is committed (the ranges are merged).
    fn covers(&self, start: usize, end: usize) -> bool {
        self.committed.iter().any(|&(s, e)| s <= start && end <= e)
    }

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

/// The mapped view holding `addr`: its base and length.
fn view_of(addr: usize) -> Option<(usize, usize)> {
    let views = mapped_views().lock().unwrap_or_else(|e| e.into_inner());
    let (&base, view) = views.range(..=addr).next_back()?;
    (addr < base.saturating_add(view.len)).then_some((base, view.len))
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

    let rounded = size.div_ceil(ps).saturating_mul(ps);
    if want_reserve {
        let ptr = if addr.is_null() {
            // Windows `VirtualAlloc` always returns 64 KiB-aligned addresses
            // (`dwAllocationGranularity = 0x1_0000`), which `hayt-gpu` relies on.
            let gran = 0x1_0000usize;
            // SAFETY: fresh reservation aligned to 64 KiB.
            unsafe { reserve_in(gran, usize::MAX, rounded, gran) }.and_then(|p| {
                if want_commit {
                    // SAFETY: commit the newly reserved pages.
                    unsafe { commit(p, rounded, prot) }?;
                }
                Ok(p)
            })
        } else {
            let at = Some(addr as usize);
            if want_commit {
                // SAFETY: fresh anonymous RW/prot region owned by the reservation table.
                unsafe { alloc(at, rounded, prot) }
            } else {
                // SAFETY: fresh anonymous reserved region with NO_ACCESS pages.
                unsafe { reserve(at, rounded) }
            }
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
                    write_watch: alloc_type & MEM_WRITE_WATCH != 0,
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
        if free_type & MEM_PRESERVE_PLACEHOLDER != 0 {
            // Split/coalesce placeholder: leave the range mapped as NO_ACCESS.
            let len = if size != 0 {
                size
            } else {
                reservations()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&key)
                    .map_or(0, |r| r.len)
            };
            if len == 0 {
                return 0;
            }
            // SAFETY: keeps the reservation backed by NO_ACCESS pages.
            return i32::from(unsafe { decommit(addr.cast(), len) }.is_ok());
        }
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
        // Views that filled placeholders in the range go with it.
        mapped_views()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|&base, _| !(key..key.saturating_add(len)).contains(&base));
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
    // As Windows: pages not committed take no protection (`mprotect` would open them).
    let (start, end) = round_range(addr as usize, size);
    let reserved_only = view_of(start).is_none()
        && find_reservation(&reservations().lock().unwrap_or_else(|e| e.into_inner()), start)
            .is_some_and(|(_, res)| !res.covers(start, end));
    if reserved_only {
        SetLastError(487); // ERROR_INVALID_ADDRESS
        return 0;
    }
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

thread_local! {
    static LAST_ERROR: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[unsafe(export_name = "GetLastError")]
pub extern "C" fn GetLastError() -> u32 {
    LAST_ERROR.with(|c| c.get())
}

#[unsafe(export_name = "SetLastError")]
pub extern "C" fn SetLastError(err: u32) {
    LAST_ERROR.with(|c| c.set(err));
}

#[unsafe(export_name = "VirtualQueryEx")]
pub unsafe extern "C" fn VirtualQueryEx(
    _process: *mut c_void,
    addr: *const c_void,
    buf: *mut c_void,
    len: usize,
) -> usize {
    // SAFETY: the caller's buffer, as for `VirtualQuery`; there is one process.
    unsafe { VirtualQuery(addr, buf.cast(), len) }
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

    let next = next_region(a);
    let r_opt = next.filter(|r| r.base <= a);
    let Some(r) = r_opt else {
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
        let end = next.map_or(1usize << 47, |nr| nr.base).max(a);
        let info = MEMORY_BASIC_INFORMATION {
            BaseAddress: a as *mut c_void,
            AllocationBase: core::ptr::null_mut(),
            AllocationProtect: 0,
            PartitionId: 0,
            RegionSize: end.saturating_sub(a),
            State: MEM_FREE,
            Protect: PAGE_NOACCESS,
            Type: 0,
        };
        // SAFETY: caller supplied writable `buf` of sufficient size.
        unsafe { buf.write(info) };
        return core::mem::size_of::<MEMORY_BASIC_INFORMATION>();
    };

    // As Windows: the region starts at the page asked about and ends where its allocation does (the
    // host joins neighbours of one protection). A view is mapped memory, an allocation of its own.
    let page = a & !0xfff;
    let view = view_of(a);
    let mut end = r.base.saturating_add(r.len);
    let (alloc_base, alloc_protect, state, prot, kind) = if let Some((base, len)) = view {
        end = end.min(base + len);
        let protect = from_protect(r.protect);
        (base, protect, MEM_COMMIT, protect, 0x4_0000) // MEM_MAPPED
    } else if let Some((base, res)) = tracked {
        end = end.min(base.saturating_add(res.len));
        let is_comm = res.is_committed(a);
        (
            base,
            res.alloc_protect,
            if is_comm { MEM_COMMIT } else { MEM_RESERVE },
            if is_comm { from_protect(r.protect) } else { 0 },
            0x2_0000, // MEM_PRIVATE
        )
    } else {
        let is_none = r.protect == Protect::NO_ACCESS;
        (
            r.base,
            from_protect(r.protect),
            if is_none { MEM_RESERVE } else { MEM_COMMIT },
            if is_none { 0 } else { from_protect(r.protect) },
            0x2_0000,
        )
    };

    let info = MEMORY_BASIC_INFORMATION {
        BaseAddress: page as *mut c_void,
        AllocationBase: alloc_base as *mut c_void,
        AllocationProtect: alloc_protect,
        PartitionId: 0,
        RegionSize: end.saturating_sub(page),
        State: state,
        Protect: prot,
        Type: kind,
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
pub unsafe extern "C" fn CloseHandle(handle: *mut c_void) -> i32 {
    if handle.is_null() || handle == INVALID_HANDLE_VALUE {
        return 0;
    }
    let key = handle as usize;
    if handles()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key)
        .is_some()
    {
        return 1;
    }
    // Unknown handle (e.g. a pseudo-handle): succeed only for process/thread.
    i32::from(key == (-2isize) as usize)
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
    // SAFETY: as above.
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

// ============================================================================
// Additional real macOS implementations (memory, sections, events, threads)
// ============================================================================

#[unsafe(export_name = "VirtualAlloc2")]
pub unsafe extern "C" fn VirtualAlloc2(
    _process: *mut c_void,
    base_address: *const c_void,
    size: usize,
    allocation_type: u32,
    page_protection: u32,
    extended_parameters: *mut MEM_EXTENDED_PARAMETER,
    parameter_count: u32,
) -> *mut c_void {
    if size == 0 {
        return core::ptr::null_mut();
    }
    let ps = page_size();
    // `MEM_RESERVE_PLACEHOLDER` needs nothing at allocation time.
    let want_reserve = allocation_type & MEM_RESERVE != 0;
    let want_commit = allocation_type & MEM_COMMIT != 0;
    let prot = to_protect(page_protection);

    let mut req: Option<(usize, usize, usize)> = None;
    if !extended_parameters.is_null() && parameter_count > 0 {
        // SAFETY: caller supplied `parameter_count` valid parameters.
        let params = unsafe {
            core::slice::from_raw_parts(extended_parameters, parameter_count as usize)
        };
        for p in params {
            if (p.Type & 0xFF) == MEM_EXTENDED_PARAMETER_ADDRESS_REQUIREMENTS && !p.Pointer.is_null()
            {
                // SAFETY: `p.Pointer` points to a valid `MEM_ADDRESS_REQUIREMENTS`.
                let r = unsafe { &*(p.Pointer as *const MEM_ADDRESS_REQUIREMENTS) };
                let low = r.LowestStartingAddress as usize;
                let high = if r.HighestEndingAddress.is_null() {
                    usize::MAX
                } else {
                    r.HighestEndingAddress as usize
                };
                req = Some((low, high, r.Alignment));
            }
        }
    }

    let rounded = size.div_ceil(ps).saturating_mul(ps);
    if want_reserve {
        let ptr = if let Some((low, high, align)) = req {
            // SAFETY: fresh reservation inside caller-requested bounds.
            unsafe { reserve_in(low, high, rounded, align.max(0x1_0000)) }.and_then(|p| {
                if want_commit {
                    // SAFETY: commit the newly reserved pages.
                    unsafe { commit(p, rounded, prot) }?;
                }
                Ok(p)
            })
        } else {
            let at = (!base_address.is_null()).then_some(base_address as usize);
            match (at, want_commit) {
                // 64 KiB aligned, as Windows allocates.
                // SAFETY: a fresh reservation anywhere, committed if asked.
                (None, _) => unsafe { reserve_in(0x1_0000, usize::MAX, rounded, 0x1_0000) }.and_then(|p| {
                    if want_commit {
                        // SAFETY: the pages just reserved.
                        unsafe { commit(p, rounded, prot) }?;
                    }
                    Ok(p)
                }),
                // SAFETY: fresh anonymous committed region.
                (Some(_), true) => unsafe { alloc(at, rounded, prot) },
                // SAFETY: fresh anonymous reserved region with NO_ACCESS pages.
                (Some(_), false) => unsafe { reserve(at, rounded) },
            }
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
                    alloc_protect: page_protection & 0xff,
                    write_watch: allocation_type & MEM_WRITE_WATCH != 0,
                    committed,
                },
            );
        p.cast()
    } else if want_commit && !base_address.is_null() {
        let (start, end) = round_range(base_address as usize, size);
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
        core::ptr::null_mut()
    }
}

#[unsafe(export_name = "CreateFileMappingW")]
pub unsafe extern "C" fn CreateFileMappingW(
    h_file: *mut c_void,
    _security_attributes: *const c_void,
    _fl_protect: u32,
    max_size_high: u32,
    max_size_low: u32,
    _name: *const u16,
) -> *mut c_void {
    if h_file != INVALID_HANDLE_VALUE {
        // File-backed mappings are not implemented here; fail honestly.
        return core::ptr::null_mut();
    }
    let size = ((max_size_high as usize) << 32) | (max_size_low as usize);
    if size == 0 {
        return core::ptr::null_mut();
    }
    let Ok(pool) = PagePool::new(size) else {
        return core::ptr::null_mut();
    };
    let h = next_handle();
    handles()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(h, HandleObj::Section(Arc::new(pool)));
    h as *mut c_void
}

fn get_section(h: *mut c_void) -> Option<Arc<PagePool>> {
    let table = handles().lock().unwrap_or_else(|e| e.into_inner());
    match table.get(&(h as usize)) {
        Some(HandleObj::Section(pool)) => Some(Arc::clone(pool)),
        _ => None,
    }
}

fn file_map_protect(access: u32) -> Protect {
    if access & FILE_MAP_WRITE != 0 {
        Protect::READ_WRITE
    } else if access & FILE_MAP_READ != 0 {
        Protect::READ
    } else {
        Protect::READ_WRITE
    }
}

#[unsafe(export_name = "MapViewOfFile")]
pub unsafe extern "C" fn MapViewOfFile(
    h_file_mapping_object: *mut c_void,
    desired_access: u32,
    file_offset_high: u32,
    file_offset_low: u32,
    bytes_to_map: usize,
) -> MEMORY_MAPPED_VIEW_ADDRESS {
    let Some(pool) = get_section(h_file_mapping_object) else {
        return MEMORY_MAPPED_VIEW_ADDRESS {
            Value: core::ptr::null_mut(),
        };
    };
    let offset = ((file_offset_high as usize) << 32) | (file_offset_low as usize);
    let len = if bytes_to_map == 0 {
        pool.len().saturating_sub(offset)
    } else {
        bytes_to_map
    };
    // SAFETY: maps a fresh view of `pool` anywhere in the address space.
    let Ok(ptr) = (unsafe { pool.map(offset, len, None, file_map_protect(desired_access)) }) else {
        return MEMORY_MAPPED_VIEW_ADDRESS {
            Value: core::ptr::null_mut(),
        };
    };
    mapped_views()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(
            ptr as usize,
            MappedView {
                len,
                preserve_placeholder: false,
            },
        );
    MEMORY_MAPPED_VIEW_ADDRESS { Value: ptr.cast() }
}

#[unsafe(export_name = "MapViewOfFile3")]
pub unsafe extern "C" fn MapViewOfFile3(
    file_mapping: *mut c_void,
    _process: *mut c_void,
    base_address: *const c_void,
    offset: u64,
    view_size: usize,
    allocation_type: u32,
    page_protection: u32,
    _extended_parameters: *mut MEM_EXTENDED_PARAMETER,
    _parameter_count: u32,
) -> MEMORY_MAPPED_VIEW_ADDRESS {
    let Some(pool) = get_section(file_mapping) else {
        return MEMORY_MAPPED_VIEW_ADDRESS {
            Value: core::ptr::null_mut(),
        };
    };
    let off = offset as usize;
    let len = if view_size == 0 {
        pool.len().saturating_sub(off)
    } else {
        view_size
    };
    let at = (!base_address.is_null()).then_some(base_address as usize);
    let prot = to_protect(page_protection);
    // SAFETY: maps `[off, off + len)` of `pool` at `at` (replacing a placeholder if given).
    let Ok(ptr) = (unsafe { pool.map(off, len, at, prot) }) else {
        return MEMORY_MAPPED_VIEW_ADDRESS {
            Value: core::ptr::null_mut(),
        };
    };
    let preserve = (allocation_type & MEM_REPLACE_PLACEHOLDER) != 0;
    {
        let mut table = reservations().lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_b, res)) = find_reservation_mut(&mut table, ptr as usize) {
            res.mark_committed(ptr as usize, (ptr as usize).saturating_add(len));
        }
    }
    mapped_views()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(
            ptr as usize,
            MappedView {
                len,
                preserve_placeholder: preserve,
            },
        );
    MEMORY_MAPPED_VIEW_ADDRESS { Value: ptr.cast() }
}

#[unsafe(export_name = "UnmapViewOfFile")]
pub unsafe extern "C" fn UnmapViewOfFile(base_address: MEMORY_MAPPED_VIEW_ADDRESS) -> i32 {
    if base_address.Value.is_null() {
        return 0;
    }
    let key = base_address.Value as usize;
    let view = mapped_views()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key);
    let Some(v) = view else {
        return 0;
    };
    // SAFETY: unmaps the exact view range previously recorded.
    i32::from(unsafe { release(base_address.Value.cast(), v.len) }.is_ok())
}

#[unsafe(export_name = "UnmapViewOfFile2")]
pub unsafe extern "C" fn UnmapViewOfFile2(
    _process: *mut c_void,
    base_address: MEMORY_MAPPED_VIEW_ADDRESS,
    unmap_flags: u32,
) -> i32 {
    if base_address.Value.is_null() {
        return 0;
    }
    let key = base_address.Value as usize;
    let view = mapped_views()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key);
    let Some(v) = view else {
        return 0;
    };
    if unmap_flags & MEM_PRESERVE_PLACEHOLDER != 0 || v.preserve_placeholder {
        {
            let mut table = reservations().lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_b, res)) = find_reservation_mut(&mut table, key) {
                res.mark_decommitted(key, key.saturating_add(v.len));
            }
        }
        // SAFETY: replaces view back with NO_ACCESS placeholder pages.
        i32::from(unsafe { decommit(base_address.Value.cast(), v.len) }.is_ok())
    } else {
        // SAFETY: unmaps the exact view range previously recorded.
        i32::from(unsafe { release(base_address.Value.cast(), v.len) }.is_ok())
    }
}

/// A watched allocation (`MEM_WRITE_WATCH`) answers for a range inside it; macOS keeps no record of
/// which pages were written, so the whole range asked about is reported as written, as one page of
/// its length: never less than what was written. What tracks changes finely does it with page
/// protection (`AddVectoredExceptionHandler`), and asks this only whether the memory is watched.
#[unsafe(export_name = "GetWriteWatch")]
pub unsafe extern "C" fn GetWriteWatch(
    _flags: u32,
    base_address: *const c_void,
    region_size: usize,
    addresses: *mut *mut c_void,
    count: *mut usize,
    granularity: *mut u32,
) -> u32 {
    const ERROR_INVALID_PARAMETER: u32 = 87;
    let start = base_address as usize & !0xfff;
    let Some(end) = (base_address as usize)
        .checked_add(region_size)
        .and_then(|end| end.checked_next_multiple_of(0x1000))
    else {
        return ERROR_INVALID_PARAMETER;
    };
    let inside = {
        let table = reservations().lock().unwrap_or_else(|e| e.into_inner());
        find_reservation(&table, start)
            .is_some_and(|(base, res)| res.write_watch && end <= base.saturating_add(res.len))
    };
    let Ok(length) = u32::try_from(end - start) else {
        return ERROR_INVALID_PARAMETER;
    };
    if !inside || count.is_null() || granularity.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: the caller's `count` addresses, and its two results.
    unsafe {
        let fits = usize::from(length != 0 && *count != 0 && !addresses.is_null());
        if fits != 0 {
            addresses.write(start as *mut c_void);
        }
        count.write(fits);
        granularity.write(length.max(0x1000));
    }
    0
}

#[unsafe(export_name = "ReadProcessMemory")]
pub unsafe extern "C" fn ReadProcessMemory(
    h_process: *mut c_void,
    base_address: *const c_void,
    buffer: *mut c_void,
    size: usize,
    bytes_read: *mut usize,
) -> i32 {
    if h_process != GetCurrentProcess() || buffer.is_null() {
        return 0;
    }
    let mut out_size = 0u64;
    // SAFETY: kernel-checked copy within our own task; bad source addresses return non-zero kr.
    let kr = unsafe {
        mach_vm_read_overwrite(
            mach_task_self_,
            base_address as u64,
            size as u64,
            buffer as u64,
            &mut out_size,
        )
    };
    if !bytes_read.is_null() {
        // SAFETY: caller supplied writable `bytes_read`.
        unsafe { bytes_read.write(out_size as usize) };
    }
    i32::from(kr == 0)
}

#[unsafe(export_name = "CreateEventW")]
pub unsafe extern "C" fn CreateEventW(
    _security_attributes: *const c_void,
    manual_reset: i32,
    initial_state: i32,
    _name: *const u16,
) -> *mut c_void {
    let Ok(ev) = sync::Event::new(manual_reset != 0, initial_state != 0) else {
        return core::ptr::null_mut();
    };
    let h = next_handle();
    handles()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(h, HandleObj::Event(Arc::new(ev)));
    h as *mut c_void
}

#[unsafe(export_name = "SetEvent")]
pub unsafe extern "C" fn SetEvent(h_event: *mut c_void) -> i32 {
    let ev = {
        let table = handles().lock().unwrap_or_else(|e| e.into_inner());
        match table.get(&(h_event as usize)) {
            Some(HandleObj::Event(ev)) => Some(Arc::clone(ev)),
            _ => None,
        }
    };
    let Some(ev) = ev else {
        return 0;
    };
    ev.set();
    1
}

#[unsafe(export_name = "ResetEvent")]
pub unsafe extern "C" fn ResetEvent(h_event: *mut c_void) -> i32 {
    let ev = {
        let table = handles().lock().unwrap_or_else(|e| e.into_inner());
        match table.get(&(h_event as usize)) {
            Some(HandleObj::Event(ev)) => Some(Arc::clone(ev)),
            _ => None,
        }
    };
    let Some(ev) = ev else {
        return 0;
    };
    ev.reset();
    1
}

#[unsafe(export_name = "WaitForSingleObject")]
pub unsafe extern "C" fn WaitForSingleObject(h_handle: *mut c_void, milliseconds: u32) -> u32 {
    let ev = {
        let table = handles().lock().unwrap_or_else(|e| e.into_inner());
        match table.get(&(h_handle as usize)) {
            Some(HandleObj::Event(ev)) => Some(Arc::clone(ev)),
            _ => None,
        }
    };
    let Some(ev) = ev else {
        return WAIT_FAILED;
    };
    let timeout = if milliseconds == u32::MAX {
        None
    } else {
        Some(Duration::from_millis(u64::from(milliseconds)))
    };
    if ev.wait(timeout) {
        WAIT_OBJECT_0
    } else {
        WAIT_TIMEOUT
    }
}

#[unsafe(export_name = "SwitchToThread")]
pub extern "C" fn SwitchToThread() -> i32 {
    // SAFETY: yields CPU to another runnable thread.
    let _ = unsafe { sched_yield() };
    1
}

#[unsafe(export_name = "GetCurrentProcessId")]
pub extern "C" fn GetCurrentProcessId() -> u32 {
    // SAFETY: always succeeds on POSIX.
    unsafe { getpid() as u32 }
}

#[unsafe(export_name = "GetCurrentThread")]
pub extern "C" fn GetCurrentThread() -> *mut c_void {
    (-2isize) as *mut c_void
}

#[unsafe(export_name = "SetThreadPriority")]
pub unsafe extern "C" fn SetThreadPriority(_h_thread: *mut c_void, _priority: i32) -> i32 {
    // Windows thread priority classes have no direct 1:1 macOS equivalent here.
    0
}

#[unsafe(export_name = "GetThreadTimes")]
pub unsafe extern "C" fn GetThreadTimes(
    h_thread: *mut c_void,
    creation_time: *mut FILETIME,
    exit_time: *mut FILETIME,
    kernel_time: *mut FILETIME,
    user_time: *mut FILETIME,
) -> i32 {
    if h_thread != GetCurrentThread() {
        return 0;
    }
    // SAFETY: returns monotonic thread CPU time in nanoseconds.
    let ns = unsafe { clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) };
    let ticks_100ns = ns / 100;
    let ft = FILETIME {
        dwLowDateTime: ticks_100ns as u32,
        dwHighDateTime: (ticks_100ns >> 32) as u32,
    };
    let zero = FILETIME::default();
    if !creation_time.is_null() {
        // SAFETY: caller supplied writable pointer.
        unsafe { creation_time.write(zero) };
    }
    if !exit_time.is_null() {
        // SAFETY: caller supplied writable pointer.
        unsafe { exit_time.write(zero) };
    }
    if !kernel_time.is_null() {
        // SAFETY: caller supplied writable pointer.
        unsafe { kernel_time.write(zero) };
    }
    if !user_time.is_null() {
        // SAFETY: caller supplied writable pointer.
        unsafe { user_time.write(ft) };
    }
    1
}

#[unsafe(export_name = "GetSystemInfo")]
pub unsafe extern "C" fn GetSystemInfo(info: *mut SYSTEM_INFO) {
    if info.is_null() {
        return;
    }
    let ps = page_size() as u32;
    let ncpu = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
    let mask = if ncpu >= usize::BITS {
        usize::MAX
    } else {
        (1usize << ncpu) - 1
    };
    // SAFETY: caller supplied writable `SYSTEM_INFO`.
    unsafe {
        info.write(SYSTEM_INFO {
            dwOemId: 0,
            dwPageSize: ps,
            lpMinimumApplicationAddress: 0x1_0000 as *mut c_void,
            lpMaximumApplicationAddress: 0x7FFF_FFFF_FFFFusize as *mut c_void,
            dwActiveProcessorMask: mask,
            dwNumberOfProcessors: ncpu,
            dwProcessorType: 0,
            dwAllocationGranularity: 0x1_0000,
            wProcessorLevel: 0,
            wProcessorRevision: 0,
        });
    }
}

#[unsafe(export_name = "GlobalMemoryStatusEx")]
pub unsafe extern "C" fn GlobalMemoryStatusEx(status: *mut MEMORYSTATUSEX) -> i32 {
    if status.is_null() {
        return 0;
    }
    let mut total: u64 = 0;
    let mut len = core::mem::size_of::<u64>();
    // SAFETY: valid NUL-terminated sysctl name and output pointer.
    let rc = unsafe {
        sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut total).cast(),
            &mut len,
            core::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || total == 0 {
        return 0;
    }
    let used = footprint() as u64;
    let avail = total.saturating_sub(used);
    let load = ((used.saturating_mul(100)) / total.max(1)).min(100) as u32;
    // SAFETY: caller supplied writable `MEMORYSTATUSEX`.
    unsafe {
        status.write(MEMORYSTATUSEX {
            dwLength: core::mem::size_of::<MEMORYSTATUSEX>() as u32,
            dwMemoryLoad: load,
            ullTotalPhys: total,
            ullAvailPhys: avail,
            ullTotalPageFile: total,
            ullAvailPageFile: avail,
            ullTotalVirtual: 1u64 << 47,
            ullAvailVirtual: 1u64 << 47,
            ullAvailExtendedVirtual: 0,
        });
    }
    1
}

#[unsafe(export_name = "K32GetProcessMemoryInfo")]
pub unsafe extern "C" fn K32GetProcessMemoryInfo(
    process: *mut c_void,
    counters: *mut PROCESS_MEMORY_COUNTERS,
    cb: u32,
) -> i32 {
    if process != GetCurrentProcess()
        || counters.is_null()
        || (cb as usize) < core::mem::size_of::<PROCESS_MEMORY_COUNTERS>()
    {
        return 0;
    }
    let rss = footprint();
    // SAFETY: caller supplied writable `PROCESS_MEMORY_COUNTERS` of size `cb`.
    unsafe {
        counters.write(PROCESS_MEMORY_COUNTERS {
            cb: core::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
            WorkingSetSize: rss,
            PeakWorkingSetSize: rss,
            PagefileUsage: rss,
            PeakPagefileUsage: rss,
            ..Default::default()
        });
    }
    1
}

#[unsafe(export_name = "RtlCaptureStackBackTrace")]
pub unsafe extern "C" fn RtlCaptureStackBackTrace(
    frames_to_skip: u32,
    frames_to_capture: u32,
    back_trace: *mut *mut c_void,
    back_trace_hash: *mut u32,
) -> u16 {
    if back_trace.is_null() || frames_to_capture == 0 {
        return 0;
    }
    let skip = frames_to_skip as usize + 1;
    let want = (frames_to_capture as usize).min(128);
    let mut buf = [core::ptr::null_mut::<c_void>(); 128];
    let max_n = (skip + want).min(buf.len()) as i32;
    // SAFETY: `buf` holds `max_n` frame pointers.
    let got = unsafe { backtrace(buf.as_mut_ptr(), max_n) };
    if got <= skip as i32 {
        return 0;
    }
    let n = ((got as usize) - skip).min(want);
    let mut hash = 0u32;
    for i in 0..n {
        let addr = buf[skip + i];
        // SAFETY: caller supplied writable array of `frames_to_capture` pointers.
        unsafe { back_trace.add(i).write(addr) };
        hash = hash.wrapping_mul(31).wrapping_add(addr as usize as u32);
    }
    if !back_trace_hash.is_null() {
        // SAFETY: caller supplied writable hash output.
        unsafe { back_trace_hash.write(hash) };
    }
    n as u16
}

// ============================================================================
// Documented failure stubs: Window / DXGI / D3D12 / Win32 Loader / Registry
// Never return fake success.
// ============================================================================

#[unsafe(export_name = "AddVectoredExceptionHandler")]
pub unsafe extern "C" fn AddVectoredExceptionHandler(
    first: u32,
    handler: *const c_void,
) -> *mut c_void {
    crate::fault::add(first != 0, handler)
}

#[unsafe(export_name = "RemoveVectoredExceptionHandler")]
pub unsafe extern "C" fn RemoveVectoredExceptionHandler(handle: *mut c_void) -> u32 {
    u32::from(crate::fault::remove(handle))
}

#[unsafe(export_name = "GetModuleHandleA")]
pub unsafe extern "C" fn GetModuleHandleA(_name: *const core::ffi::c_char) -> *mut c_void {
    core::ptr::null_mut()
}

#[unsafe(export_name = "GetModuleHandleExW")]
pub unsafe extern "C" fn GetModuleHandleExW(
    _flags: u32,
    _name: *const u16,
    module: *mut *mut c_void,
) -> i32 {
    if !module.is_null() {
        // SAFETY: caller supplied writable output pointer.
        unsafe { module.write(core::ptr::null_mut()) };
    }
    0
}

#[unsafe(export_name = "LoadLibraryExW")]
pub unsafe extern "C" fn LoadLibraryExW(
    _lib_file_name: *const u16,
    _h_file: *mut c_void,
    _flags: u32,
) -> *mut c_void {
    core::ptr::null_mut()
}

#[unsafe(export_name = "GetProcAddress")]
pub unsafe extern "C" fn GetProcAddress(
    _module: *mut c_void,
    _proc_name: *const core::ffi::c_char,
) -> *const c_void {
    core::ptr::null()
}

#[unsafe(export_name = "RegGetValueW")]
pub unsafe extern "C" fn RegGetValueW(
    _hkey: *mut c_void,
    _sub_key: *const u16,
    _value: *const u16,
    _flags: u32,
    _type: *mut u32,
    _data: *mut c_void,
    _data_size: *mut u32,
) -> u32 {
    ERROR_FILE_NOT_FOUND
}

#[unsafe(export_name = "CreateDXGIFactory2")]
pub unsafe extern "C" fn CreateDXGIFactory2(
    _flags: u32,
    _riid: *const c_void,
    pp_factory: *mut *mut c_void,
) -> i32 {
    if !pp_factory.is_null() {
        // SAFETY: clear output pointer on failure.
        unsafe { pp_factory.write(core::ptr::null_mut()) };
    }
    E_NOTIMPL
}

#[unsafe(export_name = "D3D12CreateDevice")]
pub unsafe extern "C" fn D3D12CreateDevice(
    _adapter: *mut c_void,
    _min_feature_level: u32,
    _riid: *const c_void,
    pp_device: *mut *mut c_void,
) -> i32 {
    if !pp_device.is_null() {
        // SAFETY: clear output pointer on failure.
        unsafe { pp_device.write(core::ptr::null_mut()) };
    }
    E_NOTIMPL
}

#[unsafe(export_name = "D3D12GetDebugInterface")]
pub unsafe extern "C" fn D3D12GetDebugInterface(
    _riid: *const c_void,
    ppv_debug: *mut *mut c_void,
) -> i32 {
    if !ppv_debug.is_null() {
        // SAFETY: clear output pointer on failure.
        unsafe { ppv_debug.write(core::ptr::null_mut()) };
    }
    E_NOTIMPL
}

#[unsafe(export_name = "D3D12SerializeVersionedRootSignature")]
pub unsafe extern "C" fn D3D12SerializeVersionedRootSignature(
    _root_sig: *const c_void,
    pp_blob: *mut *mut c_void,
    pp_error_blob: *mut *mut c_void,
) -> i32 {
    if !pp_blob.is_null() {
        // SAFETY: clear output pointer on failure.
        unsafe { pp_blob.write(core::ptr::null_mut()) };
    }
    if !pp_error_blob.is_null() {
        // SAFETY: clear output pointer on failure.
        unsafe { pp_error_blob.write(core::ptr::null_mut()) };
    }
    E_NOTIMPL
}

#[unsafe(export_name = "D3DCompile")]
pub unsafe extern "C" fn D3DCompile(
    _src_data: *const c_void,
    _src_data_size: usize,
    _source_name: *const core::ffi::c_char,
    _defines: *const c_void,
    _include: *mut c_void,
    _entrypoint: *const core::ffi::c_char,
    _target: *const core::ffi::c_char,
    _flags1: u32,
    _flags2: u32,
    pp_code: *mut *mut c_void,
    pp_error_msgs: *mut *mut c_void,
) -> i32 {
    if !pp_code.is_null() {
        // SAFETY: clear output pointer on failure.
        unsafe { pp_code.write(core::ptr::null_mut()) };
    }
    if !pp_error_msgs.is_null() {
        // SAFETY: clear output pointer on failure.
        unsafe { pp_error_msgs.write(core::ptr::null_mut()) };
    }
    E_NOTIMPL
}

#[unsafe(export_name = "CreateWindowExW")]
pub unsafe extern "C" fn CreateWindowExW(
    _ex_style: u32,
    _class_name: *const u16,
    _window_name: *const u16,
    _style: u32,
    _x: i32,
    _y: i32,
    _width: i32,
    _height: i32,
    _hwnd_parent: *mut c_void,
    _h_menu: *mut c_void,
    _h_instance: *mut c_void,
    _lp_param: *const c_void,
) -> *mut c_void {
    core::ptr::null_mut()
}

#[unsafe(export_name = "DestroyWindow")]
pub unsafe extern "C" fn DestroyWindow(_hwnd: *mut c_void) -> i32 {
    0
}

#[unsafe(export_name = "DispatchMessageW")]
pub unsafe extern "C" fn DispatchMessageW(_msg: *const c_void) -> isize {
    0
}

/// The one window the native host has: `(hwnd, width, height, visible)`.
static NATIVE_WINDOW: std::sync::Mutex<Option<(u64, i32, i32, bool)>> = std::sync::Mutex::new(None);
static WINDOW_FACTORY: std::sync::OnceLock<fn(u32, u32) -> u64> = std::sync::OnceLock::new();

fn native_window() -> Option<(u64, i32, i32, bool)> {
    *NATIVE_WINDOW.lock().unwrap_or_else(|e| e.into_inner())
}

/// Tells the window queries below about the host's window.
pub fn set_native_window(hwnd: u64, width: i32, height: i32, visible: bool) {
    *NATIVE_WINDOW.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd, width, height, visible));
}

/// Sets how [`open_native_window`] makes a window.
pub fn set_window_factory(factory: fn(u32, u32) -> u64) {
    let _ = WINDOW_FACTORY.set(factory);
}

/// A new window for the host, `None` in a program that shows none.
pub fn open_native_window(width: u32, height: u32) -> Option<u64> {
    WINDOW_FACTORY.get().map(|factory| factory(width, height))
}

#[unsafe(export_name = "EnumWindows")]
pub unsafe extern "C" fn EnumWindows(enum_func: *const c_void, lparam: isize) -> i32 {
    if let Some((hwnd, _, _, true)) = native_window()
        && !enum_func.is_null()
    {
        // SAFETY: the caller passes a `WNDENUMPROC`.
        let visit: unsafe extern "C" fn(*mut c_void, isize) -> i32 = unsafe { core::mem::transmute(enum_func) };
        // SAFETY: a plain call of it.
        unsafe { visit(hwnd as *mut c_void, lparam) };
    }
    1
}

#[unsafe(export_name = "GetClientRect")]
pub unsafe extern "C" fn GetClientRect(hwnd: *mut c_void, rect: *mut c_void) -> i32 {
    match native_window() {
        Some((h, width, height, _)) if h == hwnd as u64 && !rect.is_null() => {
            // SAFETY: the caller passes a `RECT`.
            unsafe { rect.cast::<[i32; 4]>().write_unaligned([0, 0, width, height]) };
            1
        }
        _ => 0,
    }
}

#[unsafe(export_name = "GetMessageW")]
pub unsafe extern "C" fn GetMessageW(
    _msg: *mut c_void,
    _hwnd: *mut c_void,
    _msg_filter_min: u32,
    _msg_filter_max: u32,
) -> i32 {
    // `WM_QUIT`: AppKit's loop handles the window, so a Win32 message loop ends at once.
    0
}

#[unsafe(export_name = "GetWindowThreadProcessId")]
pub unsafe extern "C" fn GetWindowThreadProcessId(
    hwnd: *mut c_void,
    process_id: *mut u32,
) -> u32 {
    if native_window().is_none_or(|w| w.0 != hwnd as u64) {
        return 0;
    }
    if !process_id.is_null() {
        // SAFETY: the caller's out-parameter.
        unsafe { process_id.write(std::process::id()) };
    }
    1
}

#[unsafe(export_name = "InternalGetWindowText")]
pub unsafe extern "C" fn InternalGetWindowText(
    _hwnd: *mut c_void,
    _string: *mut u16,
    _max_count: i32,
) -> i32 {
    0
}

#[unsafe(export_name = "IsWindowVisible")]
pub unsafe extern "C" fn IsWindowVisible(hwnd: *mut c_void) -> i32 {
    i32::from(native_window().is_some_and(|w| w.0 == hwnd as u64 && w.3))
}

#[unsafe(export_name = "SetWindowPos")]
pub unsafe extern "C" fn SetWindowPos(
    _hwnd: *mut c_void,
    _hwnd_insert_after: *mut c_void,
    _x: i32,
    _y: i32,
    _cx: i32,
    _cy: i32,
    _flags: u32,
) -> i32 {
    0
}

#[unsafe(export_name = "SetWindowTextW")]
pub unsafe extern "C" fn SetWindowTextW(_hwnd: *mut c_void, _string: *const u16) -> i32 {
    0
}

#[unsafe(export_name = "TranslateMessage")]
pub unsafe extern "C" fn TranslateMessage(_msg: *const c_void) -> i32 {
    0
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
                // As on Windows, a free region answers the query, as `MEM_FREE`.
                assert!(
                    r == 0 || mbi_after.State == MEM_FREE,
                    "region at offset {off:#x} is still mapped after MEM_RELEASE"
                );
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
