//! Zero-copy title buffers on Apple Silicon through D3DMetal (`mach_vm_remap`
//! aliasing).
//!
//! D3DMetal refuses `OpenExistingHeapFromAddress*`, so Hayt normally keeps
//! host copies of title buffers (`crate::shadow`) and copies pages back and
//! forth. On Apple Silicon (unified memory), D3DMetal's own mapped write-back
//! L0 buffers are backed by the same physical RAM. Under Wine + Rosetta 2, raw
//! `mach_msg2_trap` MIG calls (`mach_vm_remap` with `copy = FALSE`,
//! `VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE`) point the title's `VirtualAlloc`
//! virtual address range directly at the D3DMetal buffer's physical pages.
//!
//! On by default on Rosetta + D3DMetal (never WARP); `HAYT_ALIAS_BUFFERS=0`
//! keeps the host copies. The probe at start-up ([`supported`]) still falls
//! back to the copies where the remap does not work. (mac: unset is off on
//! this line, [`UNSET_HERE`].)
//!
//! mac: GPU writes into aliased memory mark the
//! other trackers over it without opening their guards
//! (`crate::watch::notify_written`), and only where the writes were not
//! marked; a commit that brings back memory the title released or
//! decommitted through the host puts its aliases right
//! (`crate::alias_plan`); and the frame line counts both paths
//! ([`frame_line`]); it needs `HAYT_COPY_ORDER=split`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::System::Memory::MEM_COMMIT;

use crate::watch::PAGE;

use windows::Win32::Graphics::Direct3D12::*;

#[cfg(target_arch = "x86_64")]
mod mach {
    use core::arch::asm;
    use std::sync::{Mutex, OnceLock};

    const MACH: u64 = 0x0100_0000;
    const TRAP_REPLY_PORT: u64 = 26;
    const TRAP_TASK_SELF: u64 = 28;
    /// `mach_msg2_trap` (8 arguments). `mach_msg_trap` (31) is fatal on
    /// macOS 27+ for kernel-object calls (`EXC_GUARD`).
    const TRAP_MSG2: u64 = 47;
    const MACH64_SEND_KOBJECT_CALL: u64 = 0x0000_0002_0000_0000;

    pub const VM_FLAGS_FIXED: i32 = 0;
    pub const VM_FLAGS_OVERWRITE: i32 = 0x4000;

    unsafe fn trap(n: u64, a: [u64; 6]) -> u64 {
        // SAFETY: forwarded to `trap8`.
        unsafe { trap8(n, a, 0, 0) }
    }

    unsafe fn trap8(n: u64, a: [u64; 6], a7: u64, a8: u64) -> u64 {
        let ret: u64;
        // SAFETY: x86-64 XNU Mach trap ABI under Rosetta 2; 7th and 8th args
        // sit at `[rsp + 8]` and `[rsp + 16]`.
        unsafe {
            asm!(
                "sub rsp, 32",
                "mov qword ptr [rsp], 0",
                "mov qword ptr [rsp + 8], {a7}",
                "mov qword ptr [rsp + 16], {a8}",
                "syscall",
                "add rsp, 32",
                inlateout("rax") MACH | n => ret,
                in("rdi") a[0],
                in("rsi") a[1],
                in("rdx") a[2],
                in("r10") a[3],
                in("r8") a[4],
                in("r9") a[5],
                a7 = in(reg) a7,
                a8 = in(reg) a8,
                lateout("rcx") _,
                lateout("r11") _,
            );
        }
        ret
    }

    pub fn task_self() -> u32 {
        // SAFETY: argument-less Mach trap.
        unsafe { trap(TRAP_TASK_SELF, [0; 6]) as u32 }
    }

    fn reply_port() -> u32 {
        static PORT: OnceLock<u32> = OnceLock::new();
        *PORT.get_or_init(|| {
            // SAFETY: argument-less Mach trap.
            unsafe { trap(TRAP_REPLY_PORT, [0; 6]) as u32 }
        })
    }

    #[repr(C, packed(4))]
    #[derive(Default, Clone, Copy)]
    struct Header {
        bits: u32,
        size: u32,
        remote: u32,
        local: u32,
        voucher: u32,
        id: i32,
    }

    /// `mach_vm_remap` MIG request (`msgh_id = 4813`, `#pragma pack(4)`).
    #[repr(C, packed(4))]
    #[derive(Default, Clone, Copy)]
    struct RemapRequest {
        head: Header,
        descriptors: u32,
        src_task: u32,
        pad1: u32,
        disp_type: u32,
        ndr: [u8; 8],
        target_address: u64,
        size: u64,
        mask: u64,
        flags: i32,
        src_address: u64,
        copy: u32,
        inheritance: u32,
    }

    #[repr(C, packed(4))]
    #[derive(Clone, Copy)]
    struct RemapReply {
        head: Header,
        ndr: [u8; 8],
        ret: i32,
        target_address: u64,
        cur_protection: i32,
        max_protection: i32,
        trailer: [u8; 128],
    }

    #[derive(Debug)]
    pub struct Remapped {
        pub msg: u32,
        pub kr: i32,
        pub address: u64,
    }

    static REMAP_LOCK: Mutex<()> = Mutex::new(());

    /// Maps `[src, src + size)` of this task at `target`, sharing physical
    /// pages (`copy = FALSE`).
    ///
    /// # Safety
    /// Replaces whatever is mapped at `target`; both ranges must be page
    /// aligned and owned by the caller.
    pub unsafe fn remap_shared(target: u64, src: u64, size: u64, flags: i32) -> Remapped {
        let _guard = REMAP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let task = task_self();
        let reply = reply_port();
        let mut msg = [0u8; size_of::<RemapReply>()];
        let req = RemapRequest {
            head: Header {
                // MACH_MSGH_BITS(COPY_SEND=19, MAKE_SEND_ONCE=21) | MACH_MSGH_BITS_COMPLEX
                bits: 19 | (21 << 8) | 0x8000_0000,
                size: size_of::<RemapRequest>() as u32,
                remote: task,
                local: reply,
                voucher: 0,
                id: 4813,
            },
            descriptors: 1,
            src_task: task,
            pad1: 0,
            disp_type: 19 << 16,
            ndr: [0, 0, 0, 0, 1, 0, 0, 0],
            target_address: target,
            size,
            mask: 0,
            flags,
            src_address: src,
            copy: 0,
            inheritance: 1,
        };
        // SAFETY: `req` and `msg` are plain-old-data structs of known size.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const req).cast::<u8>(),
                msg.as_mut_ptr(),
                size_of::<RemapRequest>(),
            );
        }
        let pack = |lo: u32, hi: u32| (u64::from(hi) << 32) | u64::from(lo);
        let args = [
            msg.as_mut_ptr() as u64,
            3 | MACH64_SEND_KOBJECT_CALL,
            pack(req.head.bits, size_of::<RemapRequest>() as u32),
            pack(task, reply),
            pack(0, 4813),
            pack(1, reply),
        ];
        // SAFETY: `msg` holds the request and space for the reply and trailer.
        let r = unsafe { trap8(TRAP_MSG2, args, pack(msg.len() as u32, 0), 0) } as u32;
        // SAFETY: the kernel wrote at most `msg.len()` bytes into `msg`.
        let rep: RemapReply = unsafe { std::ptr::read_unaligned(msg.as_ptr().cast()) };
        Remapped {
            msg: r,
            kr: rep.ret,
            address: rep.target_address,
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod mach {
    pub const VM_FLAGS_FIXED: i32 = 0;
    pub const VM_FLAGS_OVERWRITE: i32 = 0x4000;

    #[derive(Debug)]
    pub struct Remapped {
        pub msg: u32,
        pub kr: i32,
        pub address: u64,
    }

    pub fn task_self() -> u32 {
        0
    }

    pub unsafe fn remap_shared(_target: u64, _src: u64, _size: u64, _flags: i32) -> Remapped {
        Remapped {
            msg: 1,
            kr: -1,
            address: 0,
        }
    }
}

/// `asked`: `Some(on)` when `HAYT_ALIAS_BUFFERS` is set (`0` is off, any
/// other value on), `None` when it is not: then on.
fn decide_enabled(asked: Option<bool>, rosetta: bool, warp: bool) -> bool {
    asked.unwrap_or(true) && rosetta && !warp
}

/// mac: what an unset `HAYT_ALIAS_BUFFERS` asks for on this line: off
/// ([`decide_enabled`]). Here the line runs
/// with fault tracking and its copy-order split, which the aliasing as
/// merged does not follow (a title copy lands in aliased memory before the
/// commands recorded ahead of it have run; an alias the title freed through
/// the host stays registered): the adaptation is prepared apart (branch
/// `prep24/zero-copy`) and the default waits for it and for an A/B run.
/// `HAYT_ALIAS_BUFFERS=1` turns the aliasing on as the Mac port has it.
const UNSET_HERE: bool = false;

/// Whether title buffers are aliased on this host: Rosetta + D3DMetal, with
/// `HAYT_ALIAS_BUFFERS=1` (mac: unset is off here, [`UNSET_HERE`]), and
/// the copy-order split on (mac). Asked first by the title's first
/// `XMemVirtualAlloc`, which prints the switch's one line.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // Metal wraps title memory directly with shared MTLBuffers and
        // MetalPhysicalHeaps; D3D12 buffer aliasing does not apply.
        if crate::metal::on() {
            return false;
        }
        let asked = std::env::var_os("HAYT_ALIAS_BUFFERS")
            .map(|_| crate::switch::on("HAYT_ALIAS_BUFFERS"))
            .or(Some(UNSET_HERE));
        let wanted = asked == Some(true);
        let warp = cfg!(feature = "diagnostics") && crate::switch::on("HAYT_D3D12_WARP");
        let rosetta = crate::watch::rosetta();
        // Title copies are made on the CPU while their submission is
        // prepared. Into aliased memory, every command of that submission
        // reads their bytes, also the commands before them, unless the
        // copy-order split (`HAYT_COPY_ORDER=split`) has run those first.
        let split = crate::mac_switches::copy_order_split();
        // With flights the next submission is prepared while the one left
        // on the GPU still writes: its texture uploads can read aliased
        // memory those shaders are writing, which host copies only see when
        // the copy-back lands (`crate::host::unwaited::flights`). mac:
        // unless `HAYT_FLIGHTS_WITH=alias` checks the uploads against
        // what that one may write first (`Host::beside_texture_reads`).
        let flights = crate::host::unwaited::flights::on() && !crate::host::unwaited::flights::with_alias();
        let on = decide_enabled(asked, rosetta, warp) && split.is_some() && !flights;
        if on {
            tracing::info!(
                "HAYT_ALIAS_BUFFERS: read-write title memory committed in 64 KiB pages shares its pages with host \
                 buffers (mach_vm_remap): title buffers there are neither copied nor copied \
                 back; shaders' writes there mark the other trackers without opening guards (fault tracking {}); \
                 writes the runtime withholds land in title memory there all the same; counters at the end of the \
                 frame line",
                if crate::watch::fault_tracking() { "on" } else { "off" }
            );
            if split != Some(usize::MAX) {
                tracing::warn!(
                    "HAYT_ALIAS_BUFFERS with HAYT_COPY_ORDER=split:<bytes>: a title copy into aliased memory that \
                     earlier commands read through a longer range is not cut, and those commands read its new bytes"
                );
            }
        } else if wanted {
            tracing::warn!(
                "HAYT_ALIAS_BUFFERS refused: {}; title buffers keep their host copies",
                if !rosetta {
                    "not under Rosetta"
                } else if warp {
                    "WARP draws in software, its buffers are not the GPU's memory"
                } else if flights {
                    "HAYT_FLIGHTS is on: the next submission is prepared while the one on the GPU still writes \
                     aliased memory, and its texture uploads could read those writes half done \
                     (HAYT_FLIGHTS_WITH=alias checks them)"
                } else {
                    "HAYT_COPY_ORDER is not split: without its cuts every command of a submission would read the \
                     bytes of the submission's last title copy into aliased memory, also the commands before the copy"
                }
            );
        }
        on
    })
}

/// Counts since the last frame line, by [`C`].
static COUNTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

/// What [`COUNTS`] holds.
#[derive(Clone, Copy)]
enum C {
    /// Bytes of aliased memory submissions asked to have up to date, each
    /// byte once per submission, and the ranges and regions they make.
    AskedBytes,
    AskedRanges,
    AskedRegions,
    /// Host copies (not aliased) the same submissions brought up to date,
    /// and the bytes copied into them.
    Copies,
    CopiedBytes,
    /// Bytes of aliased memory shaders wrote (told to the other trackers),
    /// the tracked pages that marked, and the bytes of withheld writes.
    WrittenBytes,
    MarkedPages,
    WithheldBytes,
    /// Commits that came back over a stale or decommitted alias.
    Mended,
    /// Title copies into aliased memory, their bytes, and those of them
    /// that open a host list the copy-order split cut ([`title_copy`]).
    CopiesIn,
    CopiedIn,
    CopiesCut,
}

/// Since the start: aliases made, refused by the remap, found stale, and
/// runs pointed back at their buffers.
static TOTALS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn add(c: C, n: u64) {
    COUNTS[c as usize].fetch_add(n, Ordering::Relaxed);
}

/// mac: the bytes of aliased memory told to the other trackers so far,
/// since the last frame line ([`noted`]; tests).
#[cfg(test)]
pub(crate) fn noted_bytes() -> u64 {
    COUNTS[C::WrittenBytes as usize].load(Ordering::Relaxed)
}







/// The runs of `[at, at + len)` not committed now, for a commit at a given
/// address (asked before it, [`committed`]).
pub fn uncommitted(at: usize, len: usize) -> Vec<(usize, usize)> {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let end = at.saturating_add(len);
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut p = at;
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) } == 0 {
            runs.push((p, end));
            break;
        }
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).clamp(p + 1, end);
        if info.State != MEM_COMMIT {
            match runs.last_mut() {
                Some((_, e)) if *e == p => *e = next,
                _ => runs.push((p, next)),
            }
        }
        p = next;
    }
    runs
}

/// After a successful `XMemVirtualAlloc` of `[at, at + len)` (switch on):
/// `fresh` for a new reservation, `eligible` for read-write memory committed
/// in whole 64 KiB pages (not a placeholder), `before` what of a commit at a
/// given address was not committed before it ([`uncommitted`]). Drops aliases
/// the reservation shows stale, points recommitted runs of aliases back at
/// their buffers, and aliases fresh memory (`crate::alias_plan`).
pub fn committed(at: usize, len: usize, fresh: bool, eligible: bool, before: Option<&[(usize, usize)]>) {
    let end = at.saturating_add(len);
    let whole = [(at, end)];
    let uncommitted = if fresh { &whole[..] } else { before.unwrap_or(&[]) };
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let aliases: Vec<(usize, usize)> = crate::shadow::aliased_between(at as u64, end as u64)
        .into_iter()
        .map(|(s, e)| (s as usize, e as usize))
        .collect();
    let plan = crate::alias_plan::plan(at, len, fresh, eligible, uncommitted, &aliases);
    if !plan.stale.is_empty() || !plan.again.is_empty() {
        add(C::Mended, 1);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                len,
                stale = plan.stale.len(),
                again = plan.again.len(),
                "HAYT_ALIAS_BUFFERS: the title released or decommitted aliased memory through the host and committed \
                 it again; its aliases were put right (counted in the frame line, logged once)"
            );
        });
    }
    for start in plan.stale {
        if crate::shadow::unregister_aliased(start as u64) {
            TOTALS[2].fetch_add(1, Ordering::Relaxed);
        }
    }
    for (from, to) in plan.again {
        if point_back(from, to) {
            TOTALS[3].fetch_add(1, Ordering::Relaxed);
        }
    }
    if plan.new {
        alias_locked(at, len, false);
    }
}

/// Points the recommitted run `[from, to)` of an aliased region back at the
/// region's buffer, zeroed (as recommitted memory reads). The run was not
/// committed before, so no title buffer in use is there.
fn point_back(from: usize, to: usize) -> bool {
    let Some(shadow) = crate::shadow::find_aliased(from as u64, to as u64) else {
        return false;
    };
    let at = shadow.host_ptr(from as u64);
    // SAFETY: `[from, to)` is inside the region, so `at` has `to - from`
    // bytes of its mapping; both are 64 KiB aligned (`alias_plan`).
    let r = unsafe {
        std::ptr::write_bytes(at, 0, to - from);
        mach::remap_shared(
            from as u64,
            at as u64,
            (to - from) as u64,
            mach::VM_FLAGS_FIXED | mach::VM_FLAGS_OVERWRITE,
        )
    };
    if r.msg != 0 || r.kr != 0 || r.address != from as u64 {
        tracing::warn!(
            from = format_args!("{from:#x}"),
            to = format_args!("{to:#x}"),
            ?r,
            "mach_vm_remap of a recommitted run failed: its title buffers would read stale bytes"
        );
        return false;
    }
    crate::watch::title_memory_remapped(from, to - from);
    true
}

/// Serializes aliasing and its registry changes.
static LOCK: Mutex<()> = Mutex::new(());

/// Probes once whether `mach_vm_remap` onto a D3DMetal write-back L0 buffer
/// works and whether fresh buffers arrive zero-initialized.
fn supported() -> Option<bool> {
    static PROBE: OnceLock<Option<bool>> = OnceLock::new();
    *PROBE.get_or_init(|| {
        let warp = cfg!(feature = "diagnostics") && crate::switch::on("HAYT_D3D12_WARP");
        if !crate::watch::rosetta() || warp || mach::task_self() == 0 {
            return None;
        }
        return None;
    })
}

/// CPU-visible backing for XMem physical pages. The placed buffer keeps a
/// CPU mapping of the heap from which reserved resources can take tiles.
///
/// mac: in every build, with `HAYT_ALIAS_PHYSICAL=cpu` ([`physical_heap`]).
pub struct PhysicalHeap {
    backing: ID3D12Resource,
    // A placed buffer must keep its heap alive.
    pub(crate) _heap: ID3D12Heap,
    address: usize,
    len: usize,
    /// mac: made by [`physical_heap`], so counted in stage 2's line until
    /// dropped (the probes make their own).
    counted: bool,
    /// mac: with `HAYT_ALIAS_PHYSICAL=gpu`, its number among the heaps the
    /// reservations' pieces are tiled from (`crate::alias_physical`); its
    /// last tile, past the section's pages, is then the sink.
    id: Option<u32>,
}

impl PhysicalHeap {

    /// mac: its number among the heaps the reservations' pieces are tiled
    /// from (`HAYT_ALIAS_PHYSICAL=gpu`), if it is one.
    pub fn id(&self) -> Option<u32> {
        self.id
    }

    /// The CPU view, valid for the lifetime of this heap.
    pub fn cpu_address(&self) -> usize {
        self.address
    }

    /// Replaces a Windows file view with the corresponding heap pages.
    ///
    /// # Safety
    /// The caller owns the destination view and keeps this heap alive as
    /// long as the view is mapped.
    pub unsafe fn alias_view(&self, at: usize, offset: usize, len: usize) -> bool {
        if at == 0
            || len == 0
            || [at, offset, len].iter().any(|n| !n.is_multiple_of(PAGE))
            || offset.checked_add(len).is_none_or(|end| end > self.len)
        {
            return false;
        }
        // SAFETY: the caller owns the view; the source range is in the
        // live placed buffer and checked above.
        let remap = unsafe {
            mach::remap_shared(
                at as u64,
                (self.address + offset) as u64,
                len as u64,
                mach::VM_FLAGS_FIXED | mach::VM_FLAGS_OVERWRITE,
            )
        };
        remap.msg == 0 && remap.kr == 0 && remap.address == at as u64
    }
}

impl Drop for PhysicalHeap {
    fn drop(&mut self) {
        // SAFETY: unmapped once, while the placed buffer still owns the view.
        unsafe { self.backing.Unmap(0, None) };
        if let Some(id) = self.id {
            crate::alias_physical::heap_dropped(id);
        }
        if self.counted {
            // The section's bytes, without the sink tile `=gpu` adds.
            crate::physical_runs::heap_freed(self.len - if self.id.is_some() { PAGE } else { 0 });
        }
    }
}

/// mac: whether the title's physical sections get heaps
/// (`HAYT_ALIAS_PHYSICAL=cpu`, `gpu` or `gpu-single`, or the diagnostics trial
/// `HAYT_PHYSICAL_TILES=1`), asked once, at the title's first physical
/// allocation. The switch needs the aliasing on ([`enabled`]: Rosetta, the
/// copy-order split, no flights). Both need
/// the remap probe ([`supported`]), which makes the host device if nothing
/// has yet: a heap needs it, whatever came first.
pub(crate) fn physical_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let mode = crate::mac_switches::alias_physical();
        let asked = mode.heaps();
        let trial = cfg!(feature = "diagnostics") && crate::switch::on("HAYT_PHYSICAL_TILES");
        if !asked && !trial {
            return false;
        }
        let name = if asked { mode.name() } else { "HAYT_PHYSICAL_TILES=1" };
        let refused = if asked && !enabled() {
            Some(
                "it needs HAYT_ALIAS_BUFFERS on (Rosetta, HAYT_COPY_ORDER=split, no HAYT_FLIGHTS), which is off \
                 or refused",
            )
        } else if supported().is_none() {
            Some("the mach_vm_remap probe failed or could not run (not Rosetta, or no host device)")
        } else {
            None
        };
        if let Some(why) = refused {
            tracing::warn!("{name} refused: {why}; the title's physical pages stay in pagefile sections");
            return false;
        }
        crate::physical_runs::backing_on();
        tracing::info!(
            "{name}: each of the title's physical-page allocations is backed by a CPU-visible D3D12 heap, and every \
             title view of its pages is remapped onto it (mach_vm_remap); DirectStorage writes \
             go to the heap; {}; a view that cannot be remapped fails the title's map; counters at the end of the \
             physical pages line",
            if mode.gpu() {
                "the GPU reads them through reserved buffers tiled from the heaps (stage 2's GPU side)"
            } else {
                "the GPU still reads the pages through host copies (stage 2's heap backing alone)"
            }
        );
        true
    })
}

/// CPU-visible Metal backing for XMem physical pages (`HAYT_GPU=metal`):
/// one shared `MTLBuffer` per physical section, with mapped title views
/// remapped directly onto it via `mach_vm_remap` instead of wrapping each
/// 64 KiB view separately.
pub struct MetalPhysicalHeap {
    handle: crate::metal::Handle,
    gpu: u64,
    address: usize,
    len: usize,
    placing: bool,
}

/// mac: live `MetalPhysicalHeap`s, (count, bytes), for the frame summary: a
/// count that only grows while the title's own use does not is a leak.
static METAL_PHYSICAL_LIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// mac: where the live sections are, (address, bytes), for the count of
/// their untouched pages (`HAYT_METAL_ZERO_SCAN`).
static METAL_PHYSICAL_RANGES: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());

pub(crate) fn metal_physical_ranges() -> Vec<(usize, usize)> {
    METAL_PHYSICAL_RANGES.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// (count, bytes) of the Metal physical sections alive now.
pub(crate) fn metal_physical_live() -> (u64, u64) {
    (METAL_PHYSICAL_LIVE[0].load(Ordering::Relaxed), METAL_PHYSICAL_LIVE[1].load(Ordering::Relaxed))
}

impl MetalPhysicalHeap {
    /// Allocates a zeroed, resident shared Metal buffer of `len` bytes
    /// (64 KiB aligned).
    pub fn new(len: usize) -> Option<Self> {
        if len == 0 || !len.is_multiple_of(PAGE) {
            return None;
        }
        Some(Self::over(crate::metal::metal()?.new_buffer(len)?, len, false))
    }

    /// mac (`HAYT_METAL_ALIAS_LAZY`, and the pieces of `crate::pager`): as [`MetalPhysicalHeap::new`], but
    /// the buffer is of its own and not resident until something hands a
    /// view of it to GPU work (`crate::metal::memory::section_lazy`): a
    /// page of it the title never writes is never wired, so it does not
    /// exist.
    pub fn new_lazy(len: usize) -> Option<Self> {
        if len == 0 || !len.is_multiple_of(PAGE) {
            return None;
        }
        let buf = crate::metal::metal()?.new_buffer_deferred(len)?;
        crate::metal::memory::section_lazy(buf.handle, len);
        Some(Self::over(buf, len, false))
    }

    /// mac (`HAYT_DIRECT_TEXTURES`): as [`MetalPhysicalHeap::new`], the
    /// buffer lying over the whole of a placement heap of its own, in which
    /// textures can be placed over its bytes (`crate::metal::direct`).
    pub(crate) fn new_placing(len: usize) -> Option<Self> {
        if len == 0 || !len.is_multiple_of(PAGE) {
            return None;
        }
        Some(Self::over(crate::metal::metal()?.direct_heap(len)?, len, true))
    }

    /// The section of `buf`, counted while it lives.
    fn over(buf: crate::metal::SharedBuffer, len: usize, placing: bool) -> Self {
        METAL_PHYSICAL_LIVE[0].fetch_add(1, Ordering::Relaxed);
        METAL_PHYSICAL_LIVE[1].fetch_add(len as u64, Ordering::Relaxed);
        METAL_PHYSICAL_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((buf.cpu, len));
        Self { handle: buf.handle, gpu: buf.gpu, address: buf.cpu, len, placing }
    }

    /// One over a test's own memory at `address`: no Metal object.
    #[cfg(test)]
    pub(crate) fn for_test(address: usize, len: usize) -> Self {
        Self::over(crate::metal::SharedBuffer { handle: 0, gpu: 0, cpu: address }, len, true)
    }

    /// Whether textures can be placed over its bytes ([`MetalPhysicalHeap::new_placing`]).
    pub(crate) fn placing(&self) -> bool {
        self.placing
    }

    /// Its bytes.
    pub(crate) fn size(&self) -> usize {
        self.len
    }

    /// The CPU view, valid for the lifetime of this heap.
    pub fn cpu_address(&self) -> usize {
        self.address
    }

    /// The backing `(handle, byte_offset, gpu_address)` for a mapped slice at
    /// `offset` bytes into this section.
    pub fn slice(&self, offset: usize) -> (crate::metal::Handle, usize, u64) {
        (self.handle, offset, self.gpu + offset as u64)
    }

    /// Replaces a Windows file view with the corresponding Metal buffer pages.
    ///
    /// # Safety
    /// The caller owns the destination view and keeps this heap alive as
    /// long as the view is mapped.
    pub unsafe fn alias_view(&self, at: usize, offset: usize, len: usize) -> bool {
        if at == 0
            || len == 0
            || [at, offset, len].iter().any(|n| !n.is_multiple_of(PAGE))
            || offset.checked_add(len).is_none_or(|end| end > self.len)
        {
            return false;
        }
        // SAFETY: the caller owns the view; the source range is in the live
        // shared Metal buffer and checked above.
        let Some(m) = crate::metal::metal() else {
            return false;
        };
        let (ok, _kr, _out) = unsafe {
            m.vm_remap(
                at as u64,
                (self.address + offset) as u64,
                len as u64,
                mach::VM_FLAGS_FIXED | mach::VM_FLAGS_OVERWRITE,
            )
        };
        ok
    }
}

/// Detaches a direct-mapped Metal physical view `[at, at + len)` back to fresh
/// private zeroed anonymous pages without touching Wine's wineserver.
///
/// # Safety
/// The caller owns the committed reservation covering `[at, at + len)`.
pub unsafe fn metal_detach_view(at: usize, len: usize) -> bool {
    if at == 0 || len == 0 || !at.is_multiple_of(PAGE) || !len.is_multiple_of(PAGE) {
        return false;
    }
    // SAFETY: caller owns `[at, at + len)`, 64 KiB aligned.
    crate::metal::metal().is_some_and(|m| unsafe { m.vm_detach(at as u64, len as u64) })
}

impl Drop for MetalPhysicalHeap {
    fn drop(&mut self) {
        METAL_PHYSICAL_LIVE[0].fetch_sub(1, Ordering::Relaxed);
        METAL_PHYSICAL_LIVE[1].fetch_sub(self.len as u64, Ordering::Relaxed);
        METAL_PHYSICAL_RANGES.lock().unwrap_or_else(|e| e.into_inner()).retain(|&(at, _)| at != self.address);
        crate::metal::memory::section_gone(self.handle);
        crate::metal::memory::bury(self.handle);
    }
}

/// Whether Metal backs XMem physical-page sections with shared `MTLBuffer`s
/// remapped via `mach_vm_remap`.
pub fn metal_physical_heaps() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = crate::metal::on() && crate::watch::wine_darwin() && crate::metal::metal().is_some();
        if on {
            tracing::info!("Metal physical-section heaps enabled (mach_vm_remap onto shared MTLBuffers)");
        }
        on
    })
}

/// CPU-visible backing for a physical section of `len` bytes
/// (`hayt_hle`'s `XMemAllocatePhysicalPages`), when [`physical_on`];
/// `None` keeps the section a pagefile section.
pub fn physical_heap(len: usize) -> Option<PhysicalHeap> {
    if len == 0 || !len.is_multiple_of(PAGE) || !physical_on() {
        return None;
    }
    return None;
}

/// Aliases `[base, base + len)` onto a new write-back L0 D3D12 buffer so CPU
/// and GPU share physical pages with zero copy.
pub fn alias_region(base: usize, len: usize, preserve_contents: bool) -> bool {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    alias_locked(base, len, preserve_contents)
}


/// [`alias_region`], under [`LOCK`].
fn alias_locked(base: usize, len: usize, preserve_contents: bool) -> bool {
    let Some(zeroed) = supported() else {
        return false;
    };
    if base == 0 || len < PAGE || !base.is_multiple_of(PAGE) || !len.is_multiple_of(PAGE) {
        return false;
    }
    let Some(end) = base.checked_add(len) else {
        return false;
    };
    if crate::shadow::has_aliased_overlap(base as u64, end as u64) {
        return false;
    }
    return false;
}

/// Removes an aliased region registered at `base`.
pub fn unalias_region(base: usize) -> bool {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    crate::shadow::unregister_aliased(base as u64)
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use windows_sys::Win32::System::Memory::MEM_RELEASE;
    #[allow(unused_imports)]
    use windows_sys::Win32::System::Memory::MEM_RESERVE;
    #[allow(unused_imports)]
    use windows_sys::Win32::System::Memory::PAGE_READWRITE;
    #[allow(unused_imports)]
    use windows_sys::Win32::System::Memory::VirtualAlloc;
    #[allow(unused_imports)]
    use windows_sys::Win32::System::Memory::VirtualFree;
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, RemoveVectoredExceptionHandler, EXCEPTION_POINTERS,
    };
    use std::sync::Arc;
    use windows_sys::Win32::System::Memory::{
        VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_DECOMMIT, PAGE_READONLY,
    };

    struct AliasedAlloc {
        ptr: *mut u8,
        aliased: bool,
    }

    impl AliasedAlloc {
        fn new(len: usize, init: Option<&dyn Fn(*mut u8)>, preserve: bool) -> Self {
            // SAFETY: allocating `len` bytes of RW memory for the test.
            let ptr = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    len,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
            }
            .cast::<u8>();
            assert!(!ptr.is_null());
            if let Some(f) = init {
                f(ptr);
            }
            let aliased = alias_region(ptr as usize, len, preserve);
            assert!(aliased, "alias_region failed");
            Self { ptr, aliased }
        }
    }

    impl Drop for AliasedAlloc {
        /// The alias goes, then the copies this thread's lookups keep (the
        /// alias's among them, with its tracker), then the memory, unless the
        /// guards still name it ([`crate::watch::tests::free`]). Freed with
        /// the alias's tracker still in the lookup cache, the pages stayed
        /// guarded or held until the test's thread ended, and a test given
        /// the same addresses meanwhile had its guard skipped or opened: its
        /// writes went unseen.
        fn drop(&mut self) {
            if self.aliased {
                unalias_region(self.ptr as usize);
            }
            crate::shadow::tests::forget_lookups();
            crate::watch::tests::free(self.ptr as usize);
        }
    }

    fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        }
    }

    fn committed(
        device: &ID3D12Device,
        heap_type: D3D12_HEAP_TYPE,
        size: u64,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let props = D3D12_HEAP_PROPERTIES {
            Type: heap_type,
            ..Default::default()
        };
        let mut res = None;
        // SAFETY: valid committed buffer description.
        unsafe {
            device
                .CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &buffer_desc(size),
                    state,
                    None,
                    &mut res,
                )
                .unwrap();
        }
        res.unwrap()
    }

    fn run_copy(device: &ID3D12Device, f: impl FnOnce(&ID3D12GraphicsCommandList)) {
        // SAFETY: standalone queue/list/fence for test verification.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .unwrap();
            f(&list);
            list.Close().unwrap();
            let cmd: ID3D12CommandList = windows::core::Interface::cast(&list).unwrap();
            queue.ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            queue.Signal(&fence, 1).unwrap();
            if fence.GetCompletedValue() < 1 {
                fence.SetEventOnCompletion(1, event).unwrap();
                WaitForSingleObject(event, 5000);
            }
            let _ = windows::Win32::Foundation::CloseHandle(event);
        }
    }

    fn gpu_read(device: &ID3D12Device, src: &ID3D12Resource, offset: u64, len: usize) -> Vec<u8> {
        let back = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            len as u64,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        // SAFETY: `back` and `src` are valid buffers of sufficient size.
        run_copy(device, |l| unsafe {
            l.CopyBufferRegion(&back, 0, src, offset, len as u64)
        });
        let mut out = vec![0u8; len];
        // SAFETY: `back` is a readback buffer of `len` bytes.
        unsafe {
            let mut ptr = std::ptr::null_mut();
            back.Map(0, None, Some(&mut ptr)).unwrap();
            std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), out.as_mut_ptr(), len);
            back.Unmap(0, None);
        }
        out
    }

    fn gpu_write(device: &ID3D12Device, dst: &ID3D12Resource, offset: u64, bytes: &[u8]) {
        let up = committed(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            bytes.len() as u64,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        // SAFETY: `up` is an upload buffer of `bytes.len()` bytes.
        unsafe {
            let mut ptr = std::ptr::null_mut();
            up.Map(0, None, Some(&mut ptr)).unwrap();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            up.Unmap(0, None);
        }
        // SAFETY: `dst` and `up` are valid buffers of sufficient size.
        run_copy(device, |l| unsafe {
            l.CopyBufferRegion(dst, offset, &up, 0, bytes.len() as u64)
        });
    }

    #[test]
    fn switch_respects_rosetta_and_warp() {
        assert!(!decide_enabled(Some(false), true, false));
        assert!(!decide_enabled(Some(true), false, false));
        assert!(!decide_enabled(Some(true), true, true));
        assert!(decide_enabled(Some(true), true, false));
    }

    #[test]
    fn unset_is_on_under_rosetta_only() {
        assert!(decide_enabled(None, true, false));
        assert!(!decide_enabled(None, false, false));
        assert!(!decide_enabled(None, true, true));
    }




    fn protection(at: usize) -> u32 {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        assert_ne!(unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) }, 0);
        info.Protect
    }







}
