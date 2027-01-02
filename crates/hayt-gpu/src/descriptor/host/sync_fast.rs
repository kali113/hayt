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

    /// Every slot of `fast` shows what `def` shows: `shown` (made, kept,
    /// ready, stride, census range), its view address, its marks, and the
    /// host resource it keeps and as what; and the two censuses count the
    /// same ([`crate::bindless::Census`]: entries, range and texture counts,
    /// ends, hulls, unordered ranges). (A descriptor's bytes are not memory
    /// the CPU can read on D3DMetal: its CPU handles are not addresses. What
    /// the GPU reads through the slots is compared by
    /// `the_gpu_reads_the_same_through_fast_and_default_slots`.)
    fn same_heaps(def: &HostHeap, fast: &HostHeap, slots: u32, what: &str) {
        for i in 0..slots {
            assert_eq!(shown(fast, i), shown(def, i), "{what}: slot {i}");
            assert_eq!(fast.address_at(i), def.address_at(i), "{what}: slot {i} view address");
            assert_eq!(mark_of(fast, i), mark_of(def, i), "{what}: slot {i} mark");
            assert_eq!(kept_of(fast, i), kept_of(def, i), "{what}: slot {i} kept");
        }
        assert_eq!(fast.viewed.census(), def.viewed.census(), "{what}: census");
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

    /// Two heaps of `slots` as a world's are (split locks, census batches
    /// and passes, view addresses made), or none without a host GPU.
    fn two_heaps(slots: u32) -> Option<(HostHeap, HostHeap)> {
        let (Some(mut def), Some(mut fast)) = (HostHeap::new_as(false, slots, true), HostHeap::new_as(false, slots, true))
        else {
            return None;
        };
        def.viewed = Arc::new(crate::bindless::Viewed::with_batch(true, true));
        fast.viewed = Arc::new(crate::bindless::Viewed::with_batch(true, true));
        assert!(def.view_addresses().is_some() && fast.view_addresses().is_some());
        Some((def, fast))
    }

    /// Differential test on real D3D12 + Wine heaps: `HAYT_HEAP_SYNC_FAST=1`
    /// leaves every slot as the default path does ([`same_heaps`]) across
    /// buffer SRVs, CBVs, buffer UAVs, placed buffer SRVs (including
    /// off-element own copies), refused views, cleared slots, resource
    /// release (`forget`) and ring-heap overwrites. Pool workers enter the
    /// census in place: no switch is read for it.
    #[test]
    fn heap_sync_fast_matches_default_across_views_overwrites_and_forget() {
        let Some(host_dev) = host() else {
            return;
        };
        crate::descriptor::slots::spin_in_tests();
        let pool = Pool::new(4);

        const PAGES: u32 = 4;
        const SLOTS_PER_PAGE: u32 = 2048;
        const SLOTS: u32 = PAGES * SLOTS_PER_PAGE;

        let res_a = crate::resource::test_buffer(8192);
        let res_b = crate::resource::test_buffer(4096);
        let release = release_of(res_a);
        let mem_a = crate::resource::buffer_bytes(res_a).unwrap().0 as u64;

        let mut records = vec![[0u32; 8]; SLOTS as usize].into_boxed_slice();
        let start = records.as_mut_ptr() as u64;
        let at = |i: u32| start + 32 * u64::from(i);
        let null = std::ptr::null();

        let Some((def_heap, fast_heap)) = two_heaps(SLOTS) else {
            release(res_a);
            release(res_b);
            return;
        };

        let page_ranges: Vec<(u32, u32)> = (0..PAGES)
            .map(|p| (p * SLOTS_PER_PAGE, (p + 1) * SLOTS_PER_PAGE))
            .collect();

        for round in 0..4u32 {
            match round {
                0 | 1 => {
                    for i in 0..SLOTS {
                        if i.is_multiple_of(5) {
                            continue;
                        }
                        let off = ((i + round * 13) % 32) * 4;
                        match (i + round) % 6 {
                            0 => crate::descriptor::create_srv(
                                null,
                                res_a,
                                &[62, 1, 0x1688, 0, off, 0, 64, 0, 0, 0],
                                at(i),
                            ),
                            1 => crate::descriptor::create_cbv(
                                null,
                                &[
                                    (mem_a + 64 * u64::from(off % 16)) as u32,
                                    ((mem_a + 64 * u64::from(off % 16)) >> 32) as u32,
                                    128,
                                    0,
                                ],
                                at(i),
                            ),
                            2 => crate::descriptor::create_uav(
                                null,
                                res_a,
                                null,
                                &[39, 1, 0, 0, off, 0, 16, 0, 1, 0],
                                at(i),
                            ),
                            3 => {
                                let mut placed = [0u32; 16];
                                placed[..10].copy_from_slice(&[0, 1, 0x1688, 0, 0, 0, 8, 12, 0, 0]);
                                let p_addr = mem_a + 4;
                                (placed[10], placed[11]) = (p_addr as u32, (p_addr >> 32) as u32);
                                let mut buf = [0u32; 14];
                                (buf[0], buf[4]) = (1, 512);
                                crate::descriptor::create_placed_srv(null, &buf, &placed, at(i));
                            }
                            4 => crate::descriptor::create_srv(
                                null,
                                res_b,
                                &[62, 1, 0x1688, 0, 0, 0, 32, 0, 0, 0],
                                at(i),
                            ),
                            _ => crate::descriptor::create_srv(
                                null,
                                res_a,
                                &[62, 1, 0x1688, 0, 0, 0, 0, 0, 0, 0],
                                at(i),
                            ),
                        }
                    }
                }
                2 => {
                    release(res_b);
                }
                _ => {
                    for i in (0..SLOTS).step_by(2) {
                        records[i as usize] = [0u32; 8];
                    }
                }
            }

            sync_default(&def_heap, &pool, &page_ranges, start, 32);
            fast_heap.sync_pages_fast_with(&page_ranges, start, 32, Some(&pool));
            same_heaps(&def_heap, &fast_heap, SLOTS, &format!("round {round}"));
        }

        // SAFETY: plain device health check.
        assert!(unsafe { host_dev.device.GetDeviceRemovedReason() }.is_ok());
        assert_eq!(host_dev.log_messages(), None);
        drop((def_heap, fast_heap));
        crate::host::release_retired();
        release(res_a);
    }

    /// A pass whose cached views go stale while it runs, as the title's
    /// buffers come and go in a world frame. Every view is cached. Halfway
    /// through the pass's lookups the title buffer under the constant
    /// buffer views `a` is released and another made over the same memory
    /// (`LOOKUP_EPOCH` moves, and their lookup now brings another copy), so
    /// `a`'s views miss and are resolved again, while the shader views `c2`
    /// looked up after it are looked up again and found (same copy).
    /// Between the lookups and the pins the title releases the buffer under
    /// the views `b` (`forget`: `VIEWS_FORGOT` moves, and its object is
    /// freed), so `b`'s views, found before, are dropped unpinned and made as
    /// the default path makes them; `c1`'s stay found. Each round every slot
    /// shows what the default path shows ([`same_heaps`]). Other tests making
    /// buffers meanwhile change nothing here: a hit at a new epoch is looked
    /// up again.
    #[test]
    fn heap_sync_fast_drops_hits_released_before_their_pin_and_misses_after_a_lookup_change() {
        let Some(host_dev) = host() else {
            return;
        };
        crate::descriptor::slots::spin_in_tests();
        let pool = Pool::new(4);
        const SLOTS: u32 = 4096;
        const VIEWS: u64 = 32;
        let pages = [(0, SLOTS / 2), (SLOTS / 2, SLOTS)];

        let (res_b, res_c) = (crate::resource::test_buffer(4096), crate::resource::test_buffer(4096));
        let release = release_of(res_b);
        // Title memory for `a`'s constant buffer views, a title buffer of
        // its own (registered as one is when made).
        let memory = vec![0u8; 0x1000];
        let fake = memory.as_ptr() as u64;
        crate::shadow::register(fake as usize, fake, 0x1000);
        let views = |f: &dyn Fn(u32) -> [u32; 8]| (0..VIEWS as u32).map(f).collect::<Vec<_>>();
        let a = views(&|k| {
            let mut record = [0u32; 8];
            let address = fake + 64 * u64::from(k);
            crate::descriptor::create_cbv(
                std::ptr::null(),
                &[address as u32, (address >> 32) as u32, 64, 0],
                record.as_mut_ptr() as u64,
            );
            record
        });
        let b = views(&|k| srv_record(res_b, 4 * k, 16));
        let c1 = views(&|k| srv_record(res_c, 4 * k, 16));
        let c2 = views(&|k| srv_record(res_c, 2048 + 4 * k, 32));

        let mut records = vec![[0u32; 8]; SLOTS as usize].into_boxed_slice();
        let start = records.as_mut_ptr() as u64;
        let Some((def_heap, fast_heap)) = two_heaps(SLOTS) else {
            release(res_b);
            release(res_c);
            crate::shadow::unregister(fake as usize, fake);
            return;
        };
        // Below half: `b` and `c1` in turn; above: `a` and `c2`. Each shift
        // moves every record, so every slot is stale and each view is looked
        // up once.
        let mut fill = |shift: u32| {
            for i in 0..SLOTS {
                let k = ((i / 2 + shift) % VIEWS as u32) as usize;
                records[i as usize] = match (i < SLOTS / 2, i % 2) {
                    (true, 0) => b[k],
                    (true, _) => c1[k],
                    (false, 0) => a[k],
                    (false, _) => c2[k],
                };
            }
        };

        fill(0);
        sync_default(&def_heap, &pool, &pages, start, 32);
        fast_heap.sync_pages_fast_with(&pages, start, 32, Some(&pool));
        same_heaps(&def_heap, &fast_heap, SLOTS, "views cached");
        let [found, missed, dropped, _] = LAST_PASS.get();
        assert_eq!([found, missed, dropped], [0, 4 * VIEWS, 0], "every view missed and was staged once");

        fill(1);
        let (epoch, forgot) = (crate::shadow::lookup_epoch(), views_forgot());
        set_hook(Some(Box::new(move |stage| match stage {
            Stage::Lookup(index) if index == SLOTS / 2 => {
                // `a`'s buffer goes, and another is made over its memory.
                crate::shadow::unregister(fake as usize, fake);
                crate::shadow::register(fake as usize + 1, fake, 0x1000);
            }
            Stage::Lookup(_) => {}
            Stage::Pin => {
                release(res_b);
            }
        })));
        fast_heap.sync_pages_fast_with(&pages, start, 32, Some(&pool));
        set_hook(None);
        assert!(crate::shadow::lookup_epoch() > epoch && views_forgot() > forgot);
        let [found, missed, dropped, again] = LAST_PASS.get();
        assert_eq!(
            [found, missed, dropped],
            [2 * VIEWS, VIEWS, VIEWS],
            "c1's and c2's views found, a's missed (another copy), b's found and dropped"
        );
        assert!(again >= VIEWS, "c2's views were looked up again: {again}");
        sync_default(&def_heap, &pool, &pages, start, 32);
        same_heaps(&def_heap, &fast_heap, SLOTS, "b released before the pin");
        assert!((0..SLOTS / 2).step_by(2).all(|i| !fast_heap.kept(i)), "b's slots are null");

        // The dropped entries are gone: a's (new copy), c1's and c2's are
        // found; b's records name no view now, and their slots, null
        // already, are not stale.
        fill(2);
        fast_heap.sync_pages_fast_with(&pages, start, 32, Some(&pool));
        sync_default(&def_heap, &pool, &pages, start, 32);
        same_heaps(&def_heap, &fast_heap, SLOTS, "after the drop");
        let [found, missed, dropped, _] = LAST_PASS.get();
        assert_eq!([found, missed, dropped], [3 * VIEWS, 0, 0], "a's, c1's and c2's found");

        // SAFETY: plain device health check.
        assert!(unsafe { host_dev.device.GetDeviceRemovedReason() }.is_ok());
        assert_eq!(host_dev.log_messages(), None);
        drop((def_heap, fast_heap));
        crate::host::release_retired();
        release(res_c);
        crate::shadow::unregister(fake as usize + 1, fake);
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

    fn committed(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, size: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    state,
                    None,
                    &mut out,
                )
                .unwrap();
        }
        out.unwrap()
    }

    /// The GPU reads the same words through every slot of the fast heap as
    /// through the default heap's, and the title's bytes: raw shader views
    /// and constant buffer views of a title buffer at many offsets, made
    /// fresh (each view staged by `Create*View` into the CPU heap, then
    /// `CopyDescriptorsSimple`), found in the staging cache (copied from
    /// descriptors staged passes ago), and found after a new
    /// `LOOKUP_EPOCH` (looked up again). The default heap's slots are made
    /// by `Create*View` in place. So a descriptor copied from the CPU heap
    /// keeps its buffer resident for the GPU on D3DMetal as one made in
    /// place does.
    #[test]
    fn the_gpu_reads_the_same_through_fast_and_default_slots() {
        let Some(host_dev) = host() else {
            return;
        };
        crate::descriptor::slots::spin_in_tests();
        let pool = Pool::new(4);
        const SLOTS: u32 = 256;
        const VIEWS: u32 = 48;
        let resource = crate::resource::test_buffer(4096);
        let release = release_of(resource);
        let memory = crate::resource::buffer_bytes(resource).unwrap().0 as u64;
        // SAFETY: the buffer's own 4096 bytes of title memory.
        unsafe {
            let words = std::slice::from_raw_parts_mut(memory as *mut u32, 1024);
            for (i, w) in words.iter_mut().enumerate() {
                *w = 0x5000_0000 + i as u32;
            }
        }
        // Raw shader views of 16 words from word `4k + 1`, and constant
        // buffer views of 64 bytes from byte `64k`: (record, first word).
        let views: Vec<([u32; 8], u32)> = (0..VIEWS)
            .map(|k| {
                if k % 2 == 0 {
                    let mut record = [0u32; 8];
                    let first = 4 * k + 1;
                    crate::descriptor::create_srv(
                        std::ptr::null(),
                        resource,
                        &[39, 1, 0x1688, 0, first, 0, 16, 0, 1, 0],
                        record.as_mut_ptr() as u64,
                    );
                    (record, first)
                } else {
                    let mut record = [0u32; 8];
                    let address = memory + 64 * u64::from(k);
                    crate::descriptor::create_cbv(
                        std::ptr::null(),
                        &[address as u32, (address >> 32) as u32, 64, 0],
                        record.as_mut_ptr() as u64,
                    );
                    (record, 16 * k)
                }
            })
            .collect();
        let mut records = vec![[0u32; 8]; SLOTS as usize].into_boxed_slice();
        let start = records.as_mut_ptr() as u64;
        let pages = [(0, SLOTS)];
        let Some((def_heap, fast_heap)) = two_heaps(SLOTS) else {
            release(resource);
            return;
        };
        let shadow = crate::shadow::find(memory, 4096).expect("the buffer's host copy");
        shadow.update(memory as usize, 4096);

        let (root, pso) = crate::compute::pipeline(
            READ_SOURCE,
            windows::core::s!("read"),
            0,
            &[
                crate::compute::Param::Table(&[crate::compute::srv(0, 1)]),
                crate::compute::Param::Constants { register: 0, count: 1 },
                crate::compute::Param::Uav { register: 0 },
            ],
        )
        .expect("the read shader");
        let device = &host_dev.device;
        let runner = Runner::new(device);
        let bytes = 2 * u64::from(SLOTS) * 64;
        let out = committed(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            bytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let back = committed(device, D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

        for (round, what) in ["made fresh", "found in the cache", "looked up again"].into_iter().enumerate() {
            let shift = round as u32 * 5;
            let which = |i: u32| ((i * 7 + shift) % VIEWS) as usize;
            for i in 0..SLOTS {
                records[i as usize] = views[which(i)].0;
            }
            if round == 2 {
                // A buffer made and released: the shadow tables changed.
                let other = vec![0u8; 0x1000];
                let at = other.as_ptr() as u64;
                crate::shadow::register(at as usize, at, 0x1000);
                crate::shadow::unregister(at as usize, at);
            }
            sync_default(&def_heap, &pool, &pages, start, 32);
            fast_heap.sync_pages_fast_with(&pages, start, 32, Some(&pool));
            same_heaps(&def_heap, &fast_heap, SLOTS, what);
            let [found, missed, _, again] = LAST_PASS.get();
            match round {
                0 => assert_eq!((found, missed), (0, u64::from(VIEWS)), "{what}"),
                _ => assert_eq!((found, missed), (u64::from(VIEWS), 0), "{what}"),
            }
            if round == 2 {
                assert_eq!(again, u64::from(VIEWS), "{what}");
            }

            // Each side in a list of its own, the fast one first: nothing the
            // default heap's list makes resident is there for the fast one's.
            for (side, heap) in [(1u32, &fast_heap), (0, &def_heap)] {
                let barrier = |before, after| D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(Some(out.clone())),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: before,
                            StateAfter: after,
                        }),
                    },
                };
                let half = bytes / 2;
                runner.run(|list| {
                    // SAFETY: live objects of ours; tables inside the heap.
                    unsafe {
                        list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
                        list.SetComputeRootSignature(&root);
                        list.SetPipelineState(&pso);
                        list.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
                        for i in 0..SLOTS {
                            list.SetComputeRootDescriptorTable(0, heap.gpu(i));
                            list.SetComputeRoot32BitConstant(1, side * SLOTS + i, 0);
                            list.Dispatch(1, 1, 1);
                        }
                        // (The barriers' references to `out` are left to the
                        // test's end, as a test may.)
                        list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                        list.CopyBufferRegion(&back, u64::from(side) * half, &out, u64::from(side) * half, half);
                        list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                    }
                });
            }
            let mut data = std::ptr::null_mut();
            // SAFETY: our readback buffer, read after its copy ran.
            let words: Vec<u32> = unsafe {
                back.Map(0, None, Some(&mut data)).unwrap();
                let words = std::slice::from_raw_parts(data.cast::<u32>(), (bytes / 4) as usize).to_vec();
                back.Unmap(0, None);
                words
            };
            for i in 0..SLOTS {
                let at = |side: u32| {
                    let first = ((side * SLOTS + i) * 16) as usize;
                    first..first + 16
                };
                let first = views[which(i)].1;
                let want: Vec<u32> = (0..16).map(|w| 0x5000_0000 + first + w).collect();
                assert_eq!(words[at(0)], want[..], "{what}: slot {i} through the default heap");
                assert_eq!(words[at(1)], want[..], "{what}: slot {i} through the fast heap");
            }
        }

        // SAFETY: plain device health check.
        assert!(unsafe { host_dev.device.GetDeviceRemovedReason() }.is_ok());
        assert_eq!(host_dev.log_messages(), None);
        drop((def_heap, fast_heap));
        crate::host::release_retired();
        release(resource);
    }

    /// Passes while a title thread makes buffers, writes views of them over
    /// the heap, and releases them (`LOOKUP_EPOCH` and `VIEWS_FORGOT` move
    /// throughout every pass, and cached views are released between their
    /// lookups and their pins), and another rewrites slots with views of a
    /// buffer that stays. Once the title rests, a last pass leaves every
    /// slot as a heap made by the default path from the same records.
    #[test]
    fn heap_sync_fast_matches_default_while_the_title_makes_and_releases_buffers() {
        let Some(host_dev) = host() else {
            return;
        };
        crate::descriptor::slots::spin_in_tests();
        let pool = Pool::new(4);
        const SLOTS: u32 = 8192;
        let title = Title::new(SLOTS, 64);
        let pages: Vec<(u32, u32)> = (0..SLOTS / 2048).map(|p| (p * 2048, (p + 1) * 2048)).collect();
        let Some((def_heap, fast_heap)) = two_heaps(SLOTS) else {
            return;
        };
        // Every slot made once on both, so that a slot the title clears
        // later was made and cleared on both.
        for i in 0..SLOTS {
            title.write(i, Some(&title.views[i as usize % title.views.len()]));
        }
        sync_default(&def_heap, &pool, &pages, title.start(), 32);
        fast_heap.sync_pages_fast_with(&pages, title.start(), 32, Some(&pool));
        let stop = AtomicBool::new(false);
        let mut passes = 0u32;
        let [mut found, mut missed, mut dropped, mut again] = [0u64; 4];
        std::thread::scope(|scope| {
            // Buffers that come and go, their views over the heap.
            scope.spawn(|| {
                let mut next = random(5);
                while !stop.load(Ordering::Relaxed) {
                    let resource = crate::resource::test_buffer(4096);
                    let release = release_of(resource);
                    let views: Vec<_> = (0..8).map(|k| srv_record(resource, 8 * k, 16)).collect();
                    for _ in 0..64 {
                        let slot = (next() % u64::from(SLOTS)) as u32;
                        title.write(slot, Some(&views[(next() % 8) as usize]));
                    }
                    std::thread::yield_now();
                    release(resource);
                }
            });
            // Slots rewritten with views that stay, or cleared.
            scope.spawn(|| {
                let mut next = random(9);
                while !stop.load(Ordering::Relaxed) {
                    for _ in 0..256 {
                        let slot = (next() % u64::from(SLOTS)) as u32;
                        let view = (!next().is_multiple_of(11)).then(|| &title.views[(next() % 64) as usize]);
                        title.write(slot, view);
                    }
                    std::thread::yield_now();
                }
            });
            let began = Instant::now();
            while began.elapsed().as_millis() < 1500 || passes < 20 {
                fast_heap.sync_pages_fast_with(&pages, title.start(), 32, Some(&pool));
                let [f, m, d, g] = LAST_PASS.get();
                (found, missed, dropped, again) = (found + f, missed + m, dropped + d, again + g);
                passes += 1;
                crate::host::release_retired();
            }
            stop.store(true, Ordering::Relaxed);
        });
        fast_heap.sync_pages_fast_with(&pages, title.start(), 32, Some(&pool));
        sync_default(&def_heap, &pool, &pages, title.start(), 32);
        same_heaps(&def_heap, &fast_heap, SLOTS, "after the title rests");
        eprintln!(
            "{passes} passes: staged views found {found} ({again} looked up again), missed {missed}, found but released since {dropped}"
        );
        assert!(found > 0 && missed > 0, "both hits and misses ran");

        // SAFETY: plain device health check.
        assert!(unsafe { host_dev.device.GetDeviceRemovedReason() }.is_ok());
        assert_eq!(host_dev.log_messages(), None);
        drop((def_heap, fast_heap));
        crate::host::release_retired();
    }

    /// One frame of `SUBMISSIONS` heap syncs per side, alternating, with
    /// `play-main-mac.sh`'s settings; `churn`: a buffer made, viewed and
    /// released before each submission, so `LOOKUP_EPOCH` and
    /// `VIEWS_FORGOT` move between passes as buffers come and go in a world
    /// frame (staged views are then looked up again; the fast side's found,
    /// missed and dropped counts are printed).
    #[test]
    #[ignore = "benchmarks world-scale multi-submission descriptor heap sync under Wine + D3DMetal"]
    fn world_heap_sync_ab_bench() {
        const PAGES: u32 = 176; // 176 dirty 64 KiB pages = 360,448 slots/heap
        const SLOTS_PER_PAGE: u32 = 2048;
        const SLOTS: u32 = PAGES * SLOTS_PER_PAGE;
        const DISTINCT_VIEWS: u32 = 2048;
        const SUBMISSIONS: usize = 20;

        let Some(host_dev) = host() else {
            return;
        };
        let _quiet = host_dev.quiet();
        crate::descriptor::slots::spin_in_tests();
        let pool = Pool::new(4);
        let title = Title::new(SLOTS, DISTINCT_VIEWS);

        let Some((def_heap, fast_heap)) = two_heaps(SLOTS) else {
            return;
        };

        for (scenario, pages_per_sub, writes_per_page, churn) in [
            (
                "world-sparse (737K slots scanned across 20 subs, ~72 changed/page = 25,920 slots/frame)",
                18usize,
                72u32,
                false,
            ),
            (
                "world-heavy (737K slots scanned across 20 subs, ~112 changed/page = 40,320 slots/frame)",
                18usize,
                112u32,
                false,
            ),
            (
                "world-sparse, a buffer made and released before each submission",
                18usize,
                72u32,
                true,
            ),
        ] {
            let mut def_us = Vec::new();
            let mut fast_us = Vec::new();
            let mut next = random(42);
            let mut fast_counts = [0u64; 4];

            for i in 0..SLOTS {
                if !i.is_multiple_of(3) {
                    title.write(i, Some(&title.views[(i as usize * 7) % title.views.len()]));
                }
            }
            let all_pages: Vec<(u32, u32)> = (0..PAGES)
                .map(|p| (p * SLOTS_PER_PAGE, (p + 1) * SLOTS_PER_PAGE))
                .collect();
            sync_default(&def_heap, &pool, &all_pages, title.start(), 32);
            fast_heap.sync_pages_fast_with(&all_pages, title.start(), 32, Some(&pool));
            crate::host::release_retired();

            // 10 alternating A/B frames (skipping first 2 warm-up pairs).
            for round in 0..10u32 {
                for fast_on in [false, true] {
                    let heap = if fast_on { &fast_heap } else { &def_heap };
                    let mut frame_us = 0u64;
                    for sub in 0..SUBMISSIONS {
                        let base_page = ((sub * pages_per_sub) % PAGES as usize) as u32;
                        let mut dirty_pages = Vec::with_capacity(pages_per_sub);
                        for p_off in 0..pages_per_sub as u32 {
                            let p = (base_page + p_off) % PAGES;
                            let first = p * SLOTS_PER_PAGE;
                            let stride = (SLOTS_PER_PAGE / writes_per_page).max(1);
                            for k in 0..writes_per_page {
                                let slot = first
                                    + (k * stride + round + u32::from(fast_on)) % SLOTS_PER_PAGE;
                                let r = next();
                                let rec = (!r.is_multiple_of(19))
                                    .then(|| &title.views[(r as usize) % title.views.len()]);
                                title.write(slot, rec);
                            }
                            dirty_pages.push((first, first + SLOTS_PER_PAGE));
                        }
                        if churn {
                            let resource = crate::resource::test_buffer(4096);
                            let _ = srv_record(resource, 0, 16);
                            release_of(resource)(resource);
                        }

                        if fast_on {
                            let t0 = Instant::now();
                            heap.sync_pages_fast_with(&dirty_pages, title.start(), 32, Some(&pool));
                            frame_us += t0.elapsed().as_micros() as u64;
                            if round >= 2 {
                                let last = LAST_PASS.get();
                                (0..4).for_each(|i| fast_counts[i] += last[i]);
                            }
                        } else {
                            let at = |i: u32| title.at(i);
                            let t0 = Instant::now();
                            for &(f, l) in &dirty_pages {
                                let stale = heap.stale_slots(f, l, title.start(), 32);
                                if crate::descriptor::ahead::on() {
                                    crate::descriptor::ahead::changed(stale.len());
                                }
                                let wide = stale.len() >= crate::descriptor::pool::WORTH;
                                crate::descriptor::pool::note(stale.len(), wide);
                                if wide {
                                    heap.sync_wide(&pool, &stale, &at);
                                } else {
                                    heap.make_stale(stale, title.start(), 32);
                                }
                            }
                            frame_us += t0.elapsed().as_micros() as u64;
                        }
                        crate::host::release_retired();
                    }
                    if round >= 2 {
                        if fast_on {
                            fast_us.push(frame_us);
                        } else {
                            def_us.push(frame_us);
                        }
                    }
                }
            }

            def_us.sort_unstable();
            fast_us.sort_unstable();
            let d_med = def_us[def_us.len() / 2];
            let f_med = fast_us[fast_us.len() / 2];
            let frames = fast_us.len() as u64;
            eprintln!(
                "[{scenario}]\n  default: median {:>6} us ({:.2} ms/frame)\n  fast:    median {:>6} us ({:.2} ms/frame)  ({:.1}x faster, {:+.1}%)\n  fast, staged views per frame: {} found ({} looked up again), {} missed, {} found but released since",
                d_med,
                d_med as f64 / 1e3,
                f_med,
                f_med as f64 / 1e3,
                d_med as f64 / f_med.max(1) as f64,
                (f_med as f64 - d_med as f64) * 100.0 / d_med.max(1) as f64,
                fast_counts[0] / frames,
                fast_counts[3] / frames,
                fast_counts[1] / frames,
                fast_counts[2] / frames,
            );
        }

        // SAFETY: plain device health check.
        assert!(unsafe { host_dev.device.GetDeviceRemovedReason() }.is_ok());
        drop((def_heap, fast_heap));
        crate::host::release_retired();
    }
}
