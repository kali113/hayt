//! mac: multi-page parallel heap sync with staged CPU descriptors
//! (`HAYT_HEAP_SYNC_FAST=1`, `crate::mac_switches::heap_sync_fast`).
//!
//! Kept in its own file, apart from `descriptor/host.rs` and
//! `descriptor/host/quick.rs`.
//!
//! What changes when `HAYT_HEAP_SYNC_FAST=1` is on:
//! 1. Dirty 64 KiB heap pages of a submission are scanned together instead of
//!    one page at a time, skipping empty slots (`tag != VIEW_TAG` with
//!    `made == 0`) and already-verified slots (`block_forgot == views_forgot()`
//!    with `made == key`) without taking `VIEWS.read()` or allocating per page.
//! 2. Buffer SRVs and buffer UAVs are resolved into a non-shader-visible CPU
//!    staging `ID3D12DescriptorHeap` (cached across passes via `Weak<Shadow>`
//!    and `shadow::lookup_epoch()`) and copied into the shader-visible heap via
//!    `CopyDescriptorsSimple` (~0.01 us/view on D3DMetal vs ~0.12-0.41 us for
//!    `CreateShaderResourceView`), with slot 0 holding `null_view` for cleared
//!    records. Workers read `StagedState` directly without per-pass cloning.
//!    A cached view found at another `LOOKUP_EPOCH` (any buffer made or
//!    released since) is looked up again and kept if the same copy comes
//!    back. Found views are checked under one shared hold of `VIEWS` before
//!    anything of them is used, and only views still current there have
//!    their resources pinned (`try_add_ref`), as `view_at` pins; the others
//!    are misses. A miss drops the view's old entry before its slot is
//!    claimed again.
//! 3. `descriptor_as_data` address words (`[u32; 4]`) are precomputed once per
//!    cached record instead of per slot.
//! 4. Ring-heap overwrites whose `kept` slot already holds the exact same
//!    `(ID3D12Resource, None)` skip COM `AddRef`/`Release` and global
//!    `RETIRED` lock traffic; actual retirements flush in batches via
//!    `crate::host::retire_many`.
//! 5. The census goes in place (`bindless::Inner::enter_batch`), chosen by
//!    the pass for every batch its workers make, whatever the switch reads
//!    meanwhile (`crate::ab`).
//!
//! The frame line's "heap sync fast" line ([`log`]) counts, with the switch
//! or its A/B: heap sync time on either path, slots looked at, synced and
//! skipped, and staged views found, looked up again, missed and dropped.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex,   Weak};

use windows::Win32::Graphics::Direct3D12::*;

use super::{
     HostHeap,  SYNC_BLOCK_SLOTS};
use crate::census_maps::Hashing;
use crate::descriptor::pool::Pool;
use crate::descriptor::{
    VIEW_TAG,     views_current_into, views_forgot};
use crate::shadow::Shadow;


/// Minimum pages before parallelizing the slot scan across `Pool` workers
/// (16 pages = 32,768 slots = 1 MiB; smaller scans finish in ~15 us on the
/// calling thread without a Wine Condvar round-trip).
const PARALLEL_SCAN_PAGES: usize = 16;



/// Since the last frame line ([`log`]): fast passes and their nanoseconds;
/// slots they looked at, passed by as verified (`block_forgot`, `made`)
/// and as empty, and made (stale); staged views found, missed, and found
/// but dropped under `VIEWS` (released since their lookup), and of those
/// found the ones looked up again at a new `LOOKUP_EPOCH`; waits for a
/// heap's `staged_fast` and their nanoseconds; heap syncs' nanoseconds
/// before submissions and ahead of them (both paths, [`Timed`]). Log only.
static COUNTS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];
const PASSES: usize = 0;
const PASS_NANOS: usize = 1;
const LOOKED: usize = 2;
const VERIFIED: usize = 3;
const EMPTY: usize = 4;
const SYNCED: usize = 5;
const SYNC_NANOS: usize = 11;
const AHEAD_NANOS: usize = 12;

#[inline]
fn count(at: usize, n: u64) {
    if n != 0 {
        COUNTS[at].fetch_add(n, Relaxed);
    }
}


/// Whether [`log`] shows its line: with `HAYT_HEAP_SYNC_FAST=1`, or while
/// `HAYT_AB` flips it.
fn shown() -> bool {
    crate::mac_switches::heap_sync_fast() || crate::ab::names("HAYT_HEAP_SYNC_FAST")
}

/// mac: the time of one heap sync (`crate::descriptor::sync`), whichever
/// path it takes, so that both sides of `HAYT_AB=HAYT_HEAP_SYNC_FAST`
/// show it ([`log`]); `ahead`: a round while the GPU runs.
pub(crate) struct Timed {
    began: std::time::Instant,
    ahead: bool,
}

impl Timed {
    /// None, and nothing timed, where the line is not shown.
    pub(crate) fn start(ahead: bool) -> Option<Self> {
        shown().then(|| Timed { began: std::time::Instant::now(), ahead })
    }
}

impl Drop for Timed {
    fn drop(&mut self) {
        let at = if self.ahead { AHEAD_NANOS } else { SYNC_NANOS };
        count(at, self.began.elapsed().as_nanos() as u64);
    }
}


type CandidateScratch = (Vec<(u32, [u32; 3])>, Vec<bool>);

thread_local! {
    static SCAN_SCRATCH: Cell<CandidateScratch> = const { Cell::new((Vec::new(), Vec::new())) };
}

fn with_scan_scratch<R>(f: impl FnOnce(&mut Vec<(u32, [u32; 3])>, &mut Vec<bool>) -> R) -> R {
    let (mut candidates, mut current) = SCAN_SCRATCH.take();
    candidates.clear();
    current.clear();
    let out = f(&mut candidates, &mut current);
    candidates.clear();
    current.clear();
    SCAN_SCRATCH.set((candidates, current));
    out
}




/// Persistent cached metadata for a staged buffer SRV/UAV (`own == false`,
/// `widened == None`). Holds only a `Weak<Shadow>`, never extending the
/// lifetime of any `Shadow` or `ID3D12Resource`.
struct CachedView {
    record: [u32; 3],
    slot: u32,
    raw_buffer: usize,
    shadow: Weak<Shadow>,
    /// `crate::shadow::lookup_epoch` before the lookup it was resolved (or
    /// last looked up again) from; a hit at another epoch looks it up again.
    lookup_epoch: u64,
    /// The `crate::shadow::find` it was resolved from (address, bytes).
    lookup: (u64, u64),
    descriptor_as_data: bool,
    stride: u32,
    mark: Option<(u32, u32)>,
    addr_words: [u32; 4],
    seen_addr: u64,
    seen_len: u64,
    seen_uav: bool,
}



pub(super) struct StagedState {
    #[allow(dead_code)] // keeps the D3D12 CPU descriptor heap alive
    heap: ID3D12DescriptorHeap,
    cpu_start: usize,
    step: usize,
    pass_id: u64,
    clock: u32,
    slot_owner: Box<[u64]>,
    slot_pass: Box<[u64]>,
    /// Index into `pass_shadows` for each staging slot active in `pass_id`.
    slot_shadow_idx: Box<[u32]>,
    /// Upgraded `Arc<Shadow>`s kept alive for the duration of the current pass.
    pass_shadows: Vec<Arc<Shadow>>,
    by_key: HashMap<u64, CachedView, Hashing>,
}







impl HostHeap {
    /// Scans `pages` (`(first_slot, last_slot)` ranges) and updates all stale
    /// slots in one combined pass (`HAYT_HEAP_SYNC_FAST=1`).
    pub(crate) fn sync_pages_fast(&self, pages: &[(u32, u32)], start: u64, step: u64) {
        self.sync_pages_fast_with(pages, start, step, crate::descriptor::pool::get());
    }

    pub(crate) fn sync_pages_fast_with(
        &self,
        pages: &[(u32, u32)],
        start: u64,
        step: u64,
        pool: Option<&Pool>,
    ) {
        if pages.is_empty() {
            return;
        }
        let began = std::time::Instant::now();
        let forgot = views_forgot();
        let split_pool = pool.filter(|_| self.made.split());
        let stale = match split_pool {
            Some(pool) if pages.len() >= PARALLEL_SCAN_PAGES => {
                let parts = pages.len().min(pool.threads() * 2).max(2);
                let each = pages.len().div_ceil(parts);
                let out: Vec<Mutex<Vec<u32>>> = (0..parts).map(|_| Mutex::new(Vec::new())).collect();
                pool.run(parts, &|k| {
                    let lo = (k * each).min(pages.len());
                    let hi = ((k + 1) * each).min(pages.len());
                    if lo < hi {
                        let v = self.scan_pages_slice(&pages[lo..hi], start, step, forgot);
                        *out[k].lock().unwrap_or_else(|e| e.into_inner()) = v;
                    }
                });
                let total: usize = out
                    .iter()
                    .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()).len())
                    .sum();
                let mut merged = Vec::with_capacity(total);
                for m in out {
                    merged.extend(m.into_inner().unwrap_or_else(|e| e.into_inner()));
                }
                merged
            }
            _ => self.scan_pages_slice(pages, start, step, forgot),
        };

        count(SYNCED, stale.len() as u64);
        if !stale.is_empty() {
            let can_stage = !self.sampler
                && super::quick::on()
                && !crate::alias_physical::verifying()
                && false;
            if can_stage {
                self.make_stale_staged(&stale, start, step, split_pool);
            } else {
                self.make_stale(stale, start, step);
            }
        }

        // As of the pass's start: a `forget` during it leaves the blocks to
        // be looked at again.
        for &(first, last) in pages {
            self.verified(first, last.min(self.count), forgot);
        }
        count(PASSES, 1);
        count(PASS_NANOS, began.elapsed().as_nanos() as u64);
    }


    fn scan_pages_slice(
        &self,
        pages: &[(u32, u32)],
        start: u64,
        step: u64,
        forgot: u64,
    ) -> Vec<u32> {
        let mut stale = Vec::new();
        let (mut looked, mut verified_skips, mut empty_skips) = (0u64, 0u64, 0u64);
        // mac (`HAYT_PREP_NULLS`, `crate::prep_cut`): slots whose record
        // is no view any more keep the view they have, unless it marks
        // shader writes; with `verify` their read marks are cleared, so that
        // a shader reading one through the heap is seen.
        let lazy = crate::prep_cut::nulls();
        let (mut left, mut left_writes) = (Vec::new(), 0u64);
        with_scan_scratch(|candidates, current| {
            for &(first, last) in pages {
                looked += u64::from(last.saturating_sub(first));
                let mut cur = first;
                while cur < last {
                    let block_end = if cur < self.count {
                        let b = cur / SYNC_BLOCK_SLOTS;
                        ((b + 1) * SYNC_BLOCK_SLOTS).min(last).min(self.count)
                    } else {
                        last
                    };
                    let verified = cur < self.count
                        && self.block_forgot[(cur / SYNC_BLOCK_SLOTS) as usize]
                            .load(Ordering::Acquire)
                            == forgot;
                    for i in cur..block_end {
                        let addr = start + u64::from(i) * step;
                        // SAFETY: caller verified the heap page is mapped.
                        let record = unsafe { (addr as *const [u32; 3]).read_unaligned() };
                        let [tag, view, generation] = record;
                        if tag != VIEW_TAG {
                            match self.made.peek(i) {
                                Some(0) => empty_skips += 1,
                                Some(_) if lazy != crate::prep_cut::Mode::Off => {
                                    if self.marks_writes(i) {
                                        left_writes += 1;
                                        stale.push(i);
                                    } else {
                                        left.push(i);
                                    }
                                }
                                _ => stale.push(i),
                            }
                            continue;
                        }
                        let key = u64::from(generation) << 32 | u64::from(view);
                        if verified && key != 0 && self.made.peek(i) == Some(key) {
                            verified_skips += 1;
                            continue;
                        }
                        candidates.push((i, record));
                    }
                    cur = block_end;
                }
            }
            if !candidates.is_empty() {
                let records: Vec<[u32; 3]> = candidates.iter().map(|&(_, r)| r).collect();
                views_current_into(&records, current);
                let _held = (!self.made.split()).then(|| self.made.lock(0));
                for (&(i, [_, view, generation]), &is_current) in candidates.iter().zip(current.iter()) {
                    if crate::descriptor::slots::stale(is_current, view, generation, self.made.peek(i)) {
                        stale.push(i);
                    }
                }
                stale.sort_unstable();
            }
        });
        count(LOOKED, looked);
        count(VERIFIED, verified_skips);
        count(EMPTY, empty_skips);
        if lazy != crate::prep_cut::Mode::Off {
            crate::prep_cut::add(crate::prep_cut::C::Left, left.len() as u64);
            crate::prep_cut::add(crate::prep_cut::C::LeftWrites, left_writes);
            if lazy == crate::prep_cut::Mode::Verify && !left.is_empty() {
                crate::shadow::forget_reads(&left);
            }
        }
        stale
    }

    fn make_stale_staged(&self, stale: &[u32], start: u64, step: u64, split_pool: Option<&Pool>) {
        return;
    }





}


#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use crate::object::This;
    #[allow(unused_imports)]
    use super::super::HeldSource;
    #[allow(unused_imports)]
    use windows::core::Interface;
    use std::cell::RefCell;
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    use super::*;
    use crate::descriptor::host::split_tests::{Title, random, shown};

    /// Where a pass is (`HostHeap::make_stale_staged`): at the lookup of
    /// stale slot `index`, or between the lookups and the pins under `VIEWS`.
    pub(super) enum Stage {
        Lookup(u32),
        Pin,
    }

    type Hook = Box<dyn FnMut(Stage)>;

    thread_local! {
        /// What a test runs at each [`Stage`] of the passes on its thread.
        static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
        /// The last pass on this thread: staged views found, missed, found
        /// but released before their pin, and found after a new lookup.
        pub(super) static LAST_PASS: Cell<[u64; 4]> = const { Cell::new([0; 4]) };
    }

    pub(super) fn hook(stage: Stage) {
        HOOK.with(|h| {
            if let Some(f) = h.borrow_mut().as_mut() {
                f(stage);
            }
        });
    }

    fn set_hook(f: Option<Hook>) {
        HOOK.with(|h| *h.borrow_mut() = f);
    }

    /// A title resource's release, through its own table.
    fn release_of(resource: This) -> extern "system" fn(This) -> u32 {
        crate::object::slot::<extern "system" fn(This) -> u32>(resource, 0x10)
    }

    /// The shader view record of `count` raw words of `resource` from word
    /// `first`, as the title writes it.
    fn srv_record(resource: This, first: u32, count: u32) -> [u32; 8] {
        let mut record = [0u32; 8];
        crate::descriptor::create_srv(
            std::ptr::null(),
            resource,
            &[62, 1, 0x1688, 0, first, 0, count, 0, 0, 0],
            record.as_mut_ptr() as u64,
        );
        record
    }

    /// What slot `index` keeps: the host resource, and as what (0 alone, 1
    /// with its copy, 2 widened).
    fn kept_of(heap: &HostHeap, index: u32) -> Option<(usize, u8)> {
        heap.kept.get(index as usize, |held| {
            held.map(|(buffer, source)| {
                let kind = match source {
                    None => 0,
                    Some(HeldSource::Shadow(_)) => 1,
                    Some(HeldSource::Widened(..)) => 2,
                };
                (Interface::as_raw(buffer) as usize, kind)
            })
        })
    }

    /// Slot `index`'s mark words, if the heap has marks.
    fn mark_of(heap: &HostHeap, index: u32) -> Option<(u32, u32)> {
        heap.marks.as_ref().map(|(_, data)| {
            // SAFETY: 2 dwords per slot in the mapped `marks` buffer.
            unsafe {
                let p = (*data as *const u32).add(2 * index as usize);
                (p.read_volatile(), p.add(1).read_volatile())
            }
        })
    }


    /// The default path's sync of `pages`, as `sync_slots` makes them
    /// (several threads for a wide page).
    fn sync_default(heap: &HostHeap, pool: &Pool, pages: &[(u32, u32)], start: u64, step: u64) {
        let at = |i: u32| start + u64::from(i) * step;
        for &(first, last) in pages {
            let stale = heap.stale_slots(first, last, start, step);
            if stale.len() >= crate::descriptor::pool::WORTH {
                heap.sync_wide(pool, &stale, &at);
            } else {
                heap.make_stale(stale, start, step);
            }
        }
    }




    /// Copies the first 16 words of the raw view at a table's first slot
    /// into `dst` at `slot * 64` bytes. (Wine's compiler takes no
    /// `GetDimensions` of a raw buffer.)
    const READ_SOURCE: &str = r#"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
cbuffer Slot : register(b0) { uint slot; };
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    dst.Store(slot * 64 + id.x * 4, src.Load(id.x * 4));
}
"#;

    /// A queue, a list and a fence of our own, to run a list and wait.
    struct Runner {
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        done: Cell<u64>,
    }

    impl Runner {
        fn new(device: &ID3D12Device) -> Runner {
            // SAFETY: plain creation of objects of our own.
            unsafe {
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                    .unwrap();
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
                list.Close().unwrap();
                let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                Runner { queue, allocator, list, fence, done: Cell::new(0) }
            }
        }

        /// Records with `record`, runs it and waits for it (10 s at most).
        fn run(&self, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
            // SAFETY: our own list, queue and fence, one run at a time.
            unsafe {
                self.allocator.Reset().unwrap();
                self.list.Reset(&self.allocator, None).unwrap();
                record(&self.list);
                self.list.Close().unwrap();
                self.queue.ExecuteCommandLists(&[Some(self.list.cast().unwrap())]);
                self.done.set(self.done.get() + 1);
                self.queue.Signal(&self.fence, self.done.get()).unwrap();
                let began = Instant::now();
                while self.fence.GetCompletedValue() < self.done.get() {
                    assert!(began.elapsed().as_secs() < 10, "the list ran");
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        }
    }




}
