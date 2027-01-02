//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::slots::{Made, Pieces};
use super::{VIEW_TAG, View, ViewPin, view_at, views_current_into, views_forgot};

mod quick;
pub(crate) mod sync_fast;
#[cfg(test)]
mod split_tests;

const SYNC_BLOCK_SLOTS: u32 = 128;

thread_local! {
    /// True while this thread is inside [`HostHeap::publish`], preventing
    /// `mirror(..., true)` from re-enqueuing the slot being published.
    static PUBLISHING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}







#[derive(Clone, Copy)]
struct QueuedSlot {
    write: u64,
    due_frame: u64,
    looks: u32,
    urgent: bool,
}

/// Queue of shader-visible texture slots waiting for background creation and
/// detiling (`crate::heap_worker`).
///
/// Serves GPU read-marked (`urgent`) slots first, then alternates previously
/// retried slots (`again`, newest write first) 1:1 with never-looked-at slots
/// (`fresh`, alternating newest/oldest write) so streaming backlogs never
/// starve newly visible textures.
#[derive(Default)]
pub(crate) struct UploadQueue {
    next_write: u64,
    slots: HashMap<u32, QueuedSlot>,
}

impl UploadQueue {
    pub(crate) fn written(&mut self, index: u32, frame: u64) {
        self.next_write += 1;
        self.slots.insert(
            index,
            QueuedSlot {
                write: self.next_write,
                due_frame: frame,
                looks: 0,
                urgent: false,
            },
        );
    }


    #[allow(dead_code)] // hook for urgent bake-source pre-upload
    pub(crate) fn requeue(&mut self, indices: &[u32], frame: u64) {
        for &index in indices {
            if !self.slots.contains_key(&index) {
                self.next_write += 1;
                self.slots.insert(
                    index,
                    QueuedSlot {
                        write: self.next_write,
                        due_frame: frame,
                        looks: 0,
                        urgent: true,
                    },
                );
            }
        }
    }

    #[allow(dead_code)] // hook for urgent bake-source pre-upload
    pub(crate) fn queued(&self, indices: &[u32]) -> Vec<(u32, u64)> {
        indices
            .iter()
            .filter_map(|&index| self.slots.get(&index).map(|w| (index, w.write)))
            .collect()
    }

    pub(crate) fn remove(&mut self, index: u32) {
        self.slots.remove(&index);
    }





}

pub(crate) struct HostHeap {
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count` (none in sampler heaps): [`DYNAMIC`]
    /// where the host takes them, else [`MIN_DYNAMIC`].
    dynamic: u32,
    sampler: bool,
    /// The record (view index and generation) each slot was last made from,
    /// and the lock a slot is made under: one for the heap, or (mac:
    /// `HAYT_HEAP_LOCKS=1`, `super::slots`) one of many by the slot.
    made: Made,
    /// mac: what heap syncs ahead of a submission left for a later sync
    /// (`super::ahead`): slots found rewritten whose views are left for a
    /// read to make ([`HostHeap::mirror`], for the sync before the
    /// submission), and runs of title heap memory a round took as written
    /// and did not look at (for the next sync of any kind).
    left: Mutex<Left>,
    /// Per `SYNC_BLOCK_SLOTS` block, the `views_forgot()` epoch last verified
    /// (the quick look, `HAYT_HEAP_FAST_SKIP=1`; the
    /// records themselves are atomics here, so its bit per made slot is
    /// [`Made::peek`]).
    block_forgot: Box<[AtomicU64]>,
    /// Per title slot, its record once the slot is made from it and holds
    /// what a draw reads (a texture's view not left null), else 0: what
    /// [`HostHeap::mirror`] finds without the `made` lock, which every
    /// title thread binding or writing views would otherwise wait on. Set
    /// last, under that lock, once the slot is made; cleared first.
    ready: Box<[AtomicU64]>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    /// With it the view's own copy of title memory, if it has one. Paged:
    /// The title views through a fraction of the slots, and a dense table
    /// of them all was 37.7 MB, written when the heap was made. Behind one
    /// lock, or (mac: `HAYT_HEAP_LOCKS=1`) in pieces with a lock each.
    kept: Pieces<Held>,
    /// Unordered views of textures left null by [`HostHeap::evict`]
    /// (`HAYT_EVICT_HEAP_UAV`), made again by
    /// [`HostHeap::remake_unordered`] once shaders write through heaps.
    nulled_unordered: Mutex<Vec<u32>>,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset), a bit for each.
    next: Mutex<(u32, Vec<u64>)>,
    /// Slot pairs kept for host copies' views (`crate::memory`), past the
    /// dynamic slots and below the null buffer views: the next never
    /// taken, those given back, and where they end.
    pairs: Mutex<(u32, Vec<u32>)>,
    pairs_end: u32,
    /// Null raw SRV for explicitly bound root descriptors. Its UAV is one slot below.
    null_root_srv: Option<u32>,
    /// View heaps: the view-stride table translated shaders read
    /// (`hayt_shader::emit::VIEW_STRIDES`), a dword per title slot: the
    /// byte stride of the buffer view there, 0 for none. Mapped at the
    /// address kept beside it.
    strides: Option<(ID3D12Resource, usize)>,
    /// The native Metal backend's mirror of the view table (`HAYT_METAL_MIRROR=1`).
    mirror: Option<crate::native_metal::mirror::Mirror>,
    /// Native copies of the view-stride and view-mark tables, for native
    /// argument buffers (`HAYT_METAL_ARGS=1`).
    native_strides: Option<crate::native_metal::args::Table>,
    native_marks: Option<crate::native_metal::args::Table>,
    /// View heaps: the view-mark table translated shaders read
    /// (`hayt_shader::emit`, "Write marks"), two dwords per slot as the
    /// stride table has one: the mark bit and phase of the unordered buffer
    /// view there, `VIEW_MARK_NONE` for none. Mapped at the address kept
    /// beside it.
    marks: Option<(ID3D12Resource, usize)>,
    /// Per title slot and per dynamic slot (tables made afresh lie there,
    /// and shaders index the view addresses at the slots their tables are
    /// in), the console descriptor's dwords 0-3 as far as the host knows
    /// them (shaders reading a descriptor as data, `crate::memory`;
    /// [`write_address`]): the buffer, its mapping and host address, made on
    /// first use.
    addresses: std::sync::OnceLock<Option<(ID3D12Resource, usize, u64)>>,
    /// The native backend's copy of the view addresses (the same title
    /// dwords; `HAYT_METAL_ARGS=1`), made with them.
    native_addresses: std::sync::OnceLock<Option<crate::native_metal::args::Table>>,
    /// What the title slots view that title memory feeds (`crate::bindless`).
    pub(crate) viewed: std::sync::Arc<crate::bindless::Viewed>,
    /// Live widened SRV buffers, by host address, with the number of slots
    /// showing each. Heap-indexing shaders can read any of them.
    widened: Mutex<HashMap<usize, (usize, std::sync::Weak<crate::shadow::Widened>)>>,
    /// Slots queued for background texture upload (`crate::heap_worker`).
    uploads: Mutex<UploadQueue>,
    /// mac (`HAYT_HEAP_SYNC_FAST=1`): staged CPU descriptors for buffer
    /// views and `null_view`, copied via `CopyDescriptorsSimple`.
    staged_fast: Mutex<Option<sync_fast::StagedState>>,
}

/// mac: slots, and runs of title heap memory (`HostHeap::left`).
type Left = (Vec<u32>, Vec<(usize, usize)>);






impl HostHeap {




    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.cpu(index));
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    return
}





impl HostHeap {







    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if self.sampler {
            self.null_sampler(index);
        } else {
            null_view(self.cpu(index));
        }
        self.keep(index, None);
        self.set_stride(index, None);
        self.set_mark(index, None);
        self.note_address(index, None);
        if index < self.count {
            self.viewed.set(index, None, false);
        }
    }

    /// Enters the byte stride of `view` (0 for none or not a buffer view)
    /// for slot `index` in the view-stride table, with the integer-format
    /// bits of a typed buffer view ([`view_kind`]).
    fn set_stride(&self, index: u32, view: Option<&View>) {
        let gap = self.mirror.as_ref().map_or(0, |m| m.write(index, view));
        self.write_stride(index, view.map_or(0, |v| view_stride(v) | view_kind(v)), gap);
    }

    /// Enters `stride` (a [`view_stride`] word) for slot `index`: the
    /// host's table as it is, the native copy with the typed view's `gap`
    /// ([`hayt_shader::emit::VIEW_GAP_SHIFT`]): the host's views have no
    /// gap, the native ones the texture buffer views'.
    fn write_stride(&self, index: u32, stride: u32, gap: u32) {
        let Some((_, data)) = &self.strides else { return };
        if index >= self.count.max(hayt_shader::emit::HEAP_VIEWS) {
            return;
        }
        if let Some(t) = &self.native_strides {
            t.write(index as usize, stride | gap << hayt_shader::emit::VIEW_GAP_SHIFT);
        }
        // SAFETY: a dword of the mapped table, which has one per slot below
        // the larger of the title's count and `HEAP_VIEWS`.
        unsafe { (*data as *mut u32).add(index as usize).write_volatile(stride) };
    }


    /// Enters slot `index`'s view-mark entry: the mark bit and phase of the
    /// unordered buffer view there ([`crate::shadow::Shadow::mark_entry`]),
    /// none for anything else.
    pub(crate) fn set_mark(&self, index: u32, entry: Option<(u32, u32)>) {
        let Some((_, data)) = &self.marks else { return };
        if index >= self.count.max(hayt_shader::emit::HEAP_VIEWS) {
            return;
        }
        let entry = entry.unwrap_or((hayt_shader::emit::VIEW_MARK_NONE, 0));
        if let Some(t) = &self.native_marks {
            t.write(2 * index as usize, entry.0);
            t.write(2 * index as usize + 1, entry.1);
        }
        // SAFETY: two dwords of the mapped table, which has two per slot
        // below the larger of the title's count and `HEAP_VIEWS`.
        unsafe {
            let at = (*data as *mut u32).add(2 * index as usize);
            at.write_volatile(entry.0);
            at.add(1).write_volatile(entry.1);
        }
    }

    /// mac (`HAYT_PREP_NULLS`): whether the view slot `index` holds marks
    /// shader writes (an unordered buffer view's mark bit); true where the
    /// heap has no mark table, or the slot lies past it.
    fn marks_writes(&self, index: u32) -> bool {
        let Some((_, data)) = &self.marks else {
            return true;
        };
        if index >= self.count.max(hayt_shader::emit::HEAP_VIEWS) {
            return true;
        }
        // SAFETY: the first of the slot's two dwords in the mapped table
        // (two per slot below the larger of the title's count and
        // `HEAP_VIEWS`, as `set_mark` writes them).
        let word = unsafe { (*data as *const u32).add(2 * index as usize).read_volatile() };
        word != hayt_shader::emit::VIEW_MARK_NONE
    }



    /// The native heap to bind for shaders that index this one: its mirror's
    /// buffer and offset (`Mirror::native_buffer`), for
    /// `hayt_metal_proto::native::Env::heaps` (`HEAP_INDEX`). `None`
    /// without a mirror (`HAYT_METAL_MIRROR` off, or a sampler heap).
    #[allow(dead_code)] // for the native list encoder
    pub(crate) fn native_heap(&self) -> Option<(u32, u64)> {
        self.mirror.as_ref().map(|m| m.native_buffer())
}








    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Kept) {
        let split = self.kept.split();
        let old = self.kept.with(index as usize, |kept, at| {
            // A slot that held nothing and gets nothing is left alone (no page).
            let slot = kept.slot(at, resource.is_some())?;
            let old_widened = slot.as_ref().and_then(|(_, source)| match source {
                Some(HeldSource::Widened(view, _)) => Some(view.clone()),
                _ => None,
            });
            let new_widened = resource.as_ref().and_then(|(_, source)| match source {
                Some(HeldSource::Widened(view, _)) => Some(view.clone()),
                _ => None,
            });
            let old = std::mem::replace(slot, resource);
            self.note_widened(old_widened.as_ref(), false);
            self.note_widened(new_widened.as_ref(), true);
            #[cfg(feature = "diagnostics")]
            if let Some((old, _)) = &old
                && !self.sampler
                && slot.as_ref().map(|s| windows::core::Interface::as_raw(&s.0)) != Some(windows::core::Interface::as_raw(old))
                // SAFETY: a live resource.
                && unsafe { old.GetDesc() }.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
            {
                use windows::core::Interface;
                let left = crate::resource::life::holders(old);
                crate::resource::life::note(old.as_raw() as usize, crate::resource::life::SLOT, u64::from(index), left);
            }
            // mac: in pieces, the old one is retired once the piece's lock
            // is let go (below); behind the one lock, under it, as before.
            if split {
                return old;
            }
            // Title threads rewrite slots while the GPU runs a submission;
            // one of its shaders may hold the old descriptor (or read the
            // slot at an index from wrong data): what it views is freed
            // only once that work has run.
            if let Some((old, _)) = old {
                crate::host::retire(old);
            }
            None
        });
        if let Some((old, _)) = old {
            crate::host::retire(old);
        }
    }

    fn note_widened(&self, view: Option<&std::sync::Arc<crate::shadow::Widened>>, add: bool) {
        let Some(view) = view else { return };
        let key = std::sync::Arc::as_ptr(view) as usize;
        let mut widened = self.widened.lock().unwrap_or_else(|e| e.into_inner());
        if add {
            let entry = widened.entry(key).or_insert_with(|| (0, std::sync::Arc::downgrade(view)));
            entry.0 += 1;
        } else if let Some((count, _)) = widened.get_mut(&key) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                widened.remove(&key);
            }
        }
    }




    /// The slots the view addresses have an entry for: the title's and the
    /// dynamic ones.
    fn address_slots(&self) -> u32 {
        self.count + self.dynamic
    }

    /// Slot `index` now holds `view` (or no view): its view address.
    fn note_address(&self, index: u32, view: Option<&View>) {
        if index < self.address_slots()
            && let Some(Some((_, data, _))) = self.addresses.get()
        {
            write_address(*data, index as usize, view);
            if let Some(Some(t)) = self.native_addresses.get() {
                let words = address_words(view, crate::shader_cache::descriptor_as_data());
                for (k, w) in words.into_iter().enumerate() {
                    t.write(4 * index as usize + k, w);
                }
            }
        }
    }

    /// The view address entered for slot `index`; none for a slot past the
    /// view addresses' buffer (tests).
    #[cfg(test)]
    fn address_at(&self, index: u32) -> Option<u64> {
        let (buffer, data, _) = self.addresses.get()?.as_ref()?;
        // SAFETY: a live buffer.
        if 16 * u64::from(index) + 16 > unsafe { buffer.GetDesc() }.Width {
            return None;
        }
        // SAFETY: an entry of the mapped view addresses (checked).
        let [lo, hi] = unsafe { ((data + 16 * index as usize) as *const [u32; 2]).read_unaligned() };
        Some(u64::from(hi) << 32 | u64::from(lo))
    }



    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// Whether slot `index` is made from a record (a bit
    /// per slot; here the records are atomics, read without a lock).
    fn made_is_nonzero(&self, index: u32) -> bool {
        self.made.peek(index).is_some_and(|m| m != 0)
    }

    /// A heap sync of slots `first..last`, whose records are at `start` +
    /// index × `step`: [`HostHeap::mirror`] of each slot whose record
    /// differs from what the slot holds, the rest passed by as `mirror`
    /// would, with one lock of each kind for them all instead of two per slot
    /// (a world frame looks at ~700,000 slots, run perf3: ~75 ms).
    pub(crate) fn sync_slots(&self, first: u32, last: u32, start: u64, step: u64) {
        if crate::mac_switches::heap_sync_fast() {
            let last = last.min(self.count);
            if first < last {
                self.sync_pages_fast(&[(first, last)], start, step);
            }
            return;
        }
        let stale = self.stale_slots(first, last, start, step);
        self.make_stale(stale, start, step);
    }

    /// Like [`HostHeap::sync_slots`], with the quick look
    /// ([`HostHeap::stale_slots_bytes`]): records that lie inside `buf`
    /// (`[buf_start, buf_start + buf.len())`) are read from it, and empty
    /// and already-verified slots are passed by without the view lock when
    /// no views were forgotten. On this line only with
    /// `HAYT_HEAP_FAST_SKIP=1` (`super::fast_skip`).
    pub(crate) fn sync_slots_bytes(
        &self,
        first: u32,
        last: u32,
        start: u64,
        step: u64,
        buf_start: u64,
        buf: &[u8],
    ) {
        let last = last.min(self.count);
        if first >= last {
            return;
        }
        let forgot = views_forgot();
        let stale = self.stale_slots_bytes(first, last, start, step, buf_start, buf, forgot);
        self.make_stale(stale, start, step);
        self.verified(first, last, forgot);
    }

    /// The look of [`HostHeap::sync_slots_bytes`] (`first < last <= count`;
    /// `forgot`: [`views_forgot`] read before the look).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stale_slots_bytes(
        &self,
        first: u32,
        last: u32,
        start: u64,
        step: u64,
        buf_start: u64,
        buf: &[u8],
        forgot: u64,
    ) -> Vec<u32> {
        let at = |i: u32| start + u64::from(i) * step;
        let b_first = first / SYNC_BLOCK_SLOTS;
        let b_last = (last - 1) / SYNC_BLOCK_SLOTS;
        let blocks_verified = (b_first..=b_last)
            .all(|b| self.block_forgot[b as usize].load(Ordering::Acquire) == forgot);

        let buf_end = buf_start.saturating_add(buf.len() as u64);
        let mut stale: Vec<u32> = Vec::new();
        let mut candidates: Vec<(u32, [u32; 3])> = Vec::new();

        for i in first..last {
            let addr = at(i);
            let record = if addr >= buf_start && addr.saturating_add(12) <= buf_end {
                let off = (addr - buf_start) as usize;
                // SAFETY: `off + 12 <= buf.len()`, unaligned copy of 12 bytes.
                unsafe { buf.as_ptr().add(off).cast::<[u32; 3]>().read_unaligned() }
            } else {
                // SAFETY: record in title heap memory the caller found mapped.
                unsafe { (addr as *const [u32; 3]).read_unaligned() }
            };
            let [tag, view, generation] = record;
            if tag != VIEW_TAG {
                if self.made_is_nonzero(i) {
                    stale.push(i);
                }
                continue;
            }
            let key = u64::from(generation) << 32 | u64::from(view);
            if blocks_verified && self.ready[i as usize].load(Ordering::Acquire) == key {
                continue;
            }
            candidates.push((i, record));
        }

        if !candidates.is_empty() {
            let records: Vec<[u32; 3]> = candidates.iter().map(|&(_, r)| r).collect();
            let mut current = Vec::with_capacity(records.len());
            views_current_into(&records, &mut current);
            // mac: behind the one lock the look is under it; with locks of
            // their own the records are read without one (`stale_slots`).
            let _held = (!self.made.split()).then(|| self.made.lock(first));
            for (&(i, [_, view, generation]), is_current) in candidates.iter().zip(current) {
                if super::slots::stale(is_current, view, generation, self.made.peek(i)) {
                    stale.push(i);
                }
            }
        }
        // In slot order, as `stale_slots` gives them.
        stale.sort_unstable();
        stale
    }

    /// After a look of `first..last` and the making of what it found: the
    /// blocks wholly inside are verified as of `forgot`.
    pub(crate) fn verified(&self, first: u32, last: u32, forgot: u64) {
        if first >= last {
            return;
        }
        let b_first = first / SYNC_BLOCK_SLOTS;
        let b_last = (last - 1) / SYNC_BLOCK_SLOTS;
        for b in b_first..=b_last {
            let b_start = b * SYNC_BLOCK_SLOTS;
            let b_end = ((b + 1) * SYNC_BLOCK_SLOTS).min(self.count);
            if first <= b_start && last >= b_end {
                self.block_forgot[b as usize].store(forgot, Ordering::Release);
            }
        }
    }

    /// The look of [`HostHeap::sync_slots`]: the slots of `first..last`
    /// whose record differs from what the slot holds (mac: apart, for the
    /// syncs that compare what they find with what was told,
    /// `super::reports`).
    pub(crate) fn stale_slots(&self, first: u32, last: u32, start: u64, step: u64) -> Vec<u32> {
        let at = |i: u32| start + u64::from(i) * step;
        // SAFETY: records in title heap memory the caller found mapped.
        let records: Vec<[u32; 3]> =
            (first..last).map(|i| unsafe { (at(i) as *const [u32; 3]).read_unaligned() }).collect();
        let mut current = Vec::with_capacity(records.len());
        views_current_into(&records, &mut current);
        let stale: Vec<u32> = {
            // mac: behind the one lock the look is under it, as before.
            // With locks of their own the slots' records are read without
            // one: a slot found stale is looked at again under its lock
            // (`mirror`), and one found made from its record is made from
            // it or being made from it by a thread that holds its lock
            // until it is (`mirror` notes the record and makes the view in
            // one hold).
            let _held = (!self.made.split()).then(|| self.made.lock(first));
            (first..last)
                .zip(records.iter().zip(current))
                .filter(|&(i, (&[_, view, generation], current))| {
                    super::slots::stale(current, view, generation, self.made.peek(i))
                })
                .map(|(i, _)| i)
                .collect()
        };
        stale
    }

    /// The making of [`HostHeap::sync_slots`]: [`HostHeap::mirror`] of each
    /// slot of `stale`, in order.
    pub(crate) fn make_stale(&self, stale: Vec<u32>, start: u64, step: u64) {
        let at = |i: u32| start + u64::from(i) * step;
        // mac: the census updates of the slots made here held and entered a
        // batch at a time, all of them before this returns
        // (`HAYT_CENSUS_BATCH=1`, `crate::bindless::Pass`).
        let pass = self.viewed.pass();
        if super::ahead::on() {
            super::ahead::changed(stale.len());
        }
        // mac: the changed slots of a pass made on several threads, where
        // slots have locks of their own (`super::pool`).
        if self.made.split()
            && let Some(pool) = super::pool::get()
        {
            let wide = stale.len() >= super::pool::WORTH;
            super::pool::note(stale.len(), wide);
            if wide {
                return self.sync_wide(pool, &stale, &at);
            }
        }
        // mac: a view heap's buffer shader views from one lookup per record.
        if !self.sampler && quick::on() {
            return self.sync_quick(&stale, at);
        }
        for i in stale {
            self.mirror(i, at(i), false);
            pass.enter_if_full();
        }
    }

    /// Whether the view made in slot `index` must be made again for a draw
    /// that reads it: a placed texture's view left null is made when a draw
    /// reads the slot through a table (heap syncs revisit it at every
    /// submission), a texture's unordered view left null when the texture was
    /// given up (`HAYT_EVICT_HEAP_UAV`) is made again like a shader view (a
    /// table copying the null slot loses writes), and a later unordered or
    /// renderable view that upgraded the memory's `HostTexture` leaves the
    /// made view on the old one.
    fn needs_remake(&self, index: u32, view: &View, for_draw: bool) -> bool {
        if !for_draw || !(is_texture(view) || is_unordered_texture(view)) {
            return false;
        }
        let held = self.kept.get(index as usize, |held| held.map(|(res, _)| windows::core::Interface::as_raw(res)));
        let Some(held) = held else {
            return true;
        };
        is_placed_texture(view)
            && placed_texture(view).is_some_and(|p| {
                let (View::Shader(r, _) | View::Unordered(r, ..)) = p else {
                    return false;
                };
                !crate::resource::host_copy(r as crate::object::This).is_some_and(|copy| {
                    windows::core::Interface::as_raw(&copy.texture) == held
                        || copy.twin.get().and_then(Option::as_ref).is_some_and(|t| {
                            t.planes
                                .iter()
                                .any(|p| windows::core::Interface::as_raw(&p.texture) == held)
                        })
                })
            })
    }

    /// mac: what [`HostHeap::sync_slots`] does with the slots of `stale`,
    /// on the threads of `pool` and this one: the slots in parts, each part
    /// made in order by one thread the way the pass alone makes them (the
    /// quick way or `mirror`), the parts side by side. A slot is made under
    /// its own lock whichever thread makes it, so every slot ends as the
    /// pass alone leaves it; only the order between parts is free, as it is
    /// between this pass and the title's threads making slots meanwhile.
    ///
    /// A thread of the pool works in this thread's name: in a round ahead
    /// of a submission if this is one (it leaves the slots a round leaves),
    /// as a holder of the submission lock if this thread holds it, and
    /// counted as a heap sync.
    fn sync_wide(&self, pool: &super::pool::Pool, stale: &[u32], at: &(impl Fn(u32) -> u64 + Sync)) {
        // A few parts a thread: slots differ in what they cost to make.
        let part = stale.len().div_ceil(pool.threads() * 4).max(16);
        let parts: Vec<&[u32]> = stale.chunks(part).collect();
        let (round, holds) = (super::ahead::running(), crate::host::holds_submissions());
        let quick = !self.sampler && quick::on();
        pool.run(parts.len(), &|k| {
            let _syncing = super::slots::Syncing::enter();
            // mac: each thread's part holds its census updates, entered
            // before the part ends (`HAYT_CENSUS_BATCH=1`).
            let pass = self.viewed.pass();
            super::ahead::as_round(round, || {
                crate::host::as_holder(holds, || {
                    if quick {
                        self.sync_quick(parts[k], at);
                    } else {
                        for &i in parts[k] {
                            self.mirror(i, at(i), false);
                            pass.enter_if_full();
                        }
                    }
                })
            });
        });
    }

    /// mac: `runs` (title heap memory a sync took as written), after the
    /// runs a round ahead took and did not look at.
    pub(crate) fn with_left(&self, runs: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        let mut left = std::mem::take(&mut self.left.lock().unwrap_or_else(|e| e.into_inner()).1);
        if left.is_empty() {
            return runs;
        }
        left.extend(runs);
        left
    }

    /// mac: a round ahead ends with `runs` taken and not looked at.
    pub(crate) fn leave(&self, runs: impl Iterator<Item = (usize, usize)>) {
        self.left.lock().unwrap_or_else(|e| e.into_inner()).1.extend(runs);
    }

    /// mac: the sync before a submission, of the slots rounds ahead of it
    /// left ([`HostHeap::mirror`]): each made from the record it holds now,
    /// as a sync that had found it rewritten would. A slot whose heap page
    /// The title has unmapped since holds no record (the sync asks the same
    /// of every page it looks at), and one left by several rounds is made
    /// once.
    pub(crate) fn sync_left(&self, start: u64, step: u64) {
        let mut left = std::mem::take(&mut self.left.lock().unwrap_or_else(|e| e.into_inner()).0);
        left.sort_unstable();
        left.dedup();
        super::ahead::changed(left.len());
        // mac: as a sync pass's (`HAYT_CENSUS_BATCH=1`).
        let pass = self.viewed.pass();
        for i in left {
            let at = start + u64::from(i) * step;
            if crate::host::read_into(at as *const u8, &mut [0u8; 4]) {
                self.mirror(i, at, false);
                pass.enter_if_full();
            }
        }
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there, pinned for
    /// as long as the caller uses it. Buffer views are made only for draws
    /// (`for_draw`), which also copy their data: a host copy of a buffer is
    /// made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<ViewPin> {
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return None;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        // Made from this record already and readable as it is (what the
        // checks below find under the lock): nothing to make. Not for a
        // draw's read of a placed texture: its host texture may have been
        // replaced since (`needs_remake` below), which only the slow path
        // looks at.
        if tag == VIEW_TAG
            && self.ready[index as usize].load(Ordering::Acquire) == key
            && let Some(view) = view_at(i, generation)
            && !(for_draw && is_placed_texture(&view))
        {
            return Some(view);
        }
        let mut made = self.made.lock(index);
        // A second recorder may have replaced the slot while this thread waited.
        // SAFETY: the caller holds the heap alive until the update completes.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if made.get(index) != 0 {
                self.ready[index as usize].store(0, Ordering::Relaxed);
                made.set(index, 0);
                super::slots::made();
                self.make_null(index);
                self.note_address(index, None);
            }
            return None;
        };
        // A placed texture's view left null below is made when a draw reads
        // the slot through a table; until then the slot is not made again
        // (heap syncs revisit it at every submission). Also re-mirror if a
        // later unordered or renderable view upgraded the memory's HostTexture.
        let needs_remake = || self.needs_remake(index, &view, for_draw);
        if made.get(index) == key && !needs_remake() {
            return Some(view);
        }
        // Shaders index the heap itself (`crate::bindless`): buffer views
        // are made when written.
        // shortcut: views of textures the title placed itself are made
        // when a draw reads them through a table: a host texture (and a
        // staging copy) for each of the ~20,000 the title has views of
        // ran the host out of memory (run b2).
        // mac: with `HAYT_PLACED_AT_ONCE=1` (or `keep`), not when the
        // texture's host texture is made already: then the view makes nothing
        // new; with `=all`, never; with `=read`, not when a shader read the
        // slot through the heap lately (`crate::placed_read`).
        let at_once = crate::mac_switches::placed_at_once();
        let later = !for_draw
            && is_placed_texture(&view)
            && at_once != crate::mac_switches::PlacedAtOnce::All
            && !made_at_once(&view, at_once)
            && !(at_once == crate::mac_switches::PlacedAtOnce::Read && crate::placed_read::at_once(index));
        // mac: a heap sync ahead of the submission leaves the slot as it is,
        // for the sync before it: made now, its read mark would be forgotten
        // under the running submission's shaders (`super::ahead`).
        if later && super::ahead::running() {
            self.left.lock().unwrap_or_else(|e| e.into_inner()).0.push(index);
            super::ahead::left();
            return Some(view);
        }
        if later && at_once == crate::mac_switches::PlacedAtOnce::Read {
            crate::placed_read::skipped();
        }
        if !later {
            // What the view needs (the texture it views, the copy of the
            // memory) is made without the slot lock, which title threads
            // binding and writing views wait on (run evict5).
            drop(made);
            prepare(&view);
            made = self.made.lock(index);
            // The title may have written another record there meanwhile (and
            // another thread made it): that one is the slot's.
            // SAFETY: as above.
            if unsafe { (handle as *const [u32; 3]).read_unaligned() } != [tag, i, generation] {
                drop(made);
                drop(view);
                return self.mirror(index, handle, for_draw);
            }
            if made.get(index) == key && !needs_remake() {
                return Some(view);
            }
        }
        {
            // mac: with `HAYT_PLACED_AT_ONCE=keep`, a slot left for later
            // that holds a host view keeps it (and its mark) until a shader
            // reads the slot: `make_read` then makes it, as the held texture
            // is not the view's (`needs_remake`).
            let keep_old = later
                && at_once.keeps()
                && self.kept.get(index as usize, |held| held.is_some());
            self.ready[index as usize].store(0, Ordering::Relaxed);
            self.set_stride(index, Some(&view));
            self.note_address(index, Some(&view));
            if later {
                // Made once a shader reads it (`crate::shadow::take_reads`).
                crate::shadow::forget_read(index);
                // mac: `HAYT_FLICKER_WATCH=1`: why it is null when read.
                if crate::flicker::on() && !keep_old {
                    let shown = self.kept.get(index as usize, |held| held.is_some());
                    crate::flicker::nulled(index, if shown { crate::flicker::Why::Shown } else { crate::flicker::Why::Fresh });
                }
            }
            made.set(index, key);
            super::slots::made();
            let (kept, mark) = if later {
                (None, None)
            } else {
                make_marked(&view, self.cpu(index))
            };
            if !keep_old {
                self.set_mark(index, mark);
            }
            if kept.is_none() && !self.sampler && !keep_old {
                null_for(&view, self.cpu(index));
            }
            if !self.sampler {
                self.viewed.set(index, Some(&view), kept.is_some());
            }
            let kept = kept.flatten();
            // A texture's view left null is made again when a draw reads it.
            let ready = if is_texture(&view) && kept.is_none() { 0 } else { key };
            if keep_old {
                crate::flicker::kept_old();
            } else {
                self.keep(index, kept);
            }
            self.ready[index as usize].store(ready, Ordering::Release);
        }
        drop(made);
        if !self.sampler && !PUBLISHING.get() && crate::heap_worker::on() {
            let mut uploads = self.uploads.lock().unwrap_or_else(|e| e.into_inner());
            if !for_draw && is_texture_view(&view) {
                uploads.written(index, crate::queue::presented());
            } else {
                uploads.remove(index);
            }
        }
        Some(view)
    }







    #[allow(dead_code)] // hook for urgent bake-source pre-upload
    pub(crate) fn requeue_texture_slots(&self, indices: &[u32], frame: u64) {
        self.uploads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .requeue(indices, frame);
    }

    #[allow(dead_code)] // hook for urgent bake-source pre-upload
    pub(crate) fn texture_slots_queued(&self, indices: &[u32]) -> Vec<(u32, u64)> {
        self.uploads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .queued(indices)
    }


    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = self.made.lock(index).find(index)?;
        // A view the host could not make leaves a null view, its record
        // noted all the same; it keeps no resource.
        let kept = self.kept.get(index as usize, |held| held.is_some());
        if key == 0 || (!kept && !self.sampler) {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }









    /// Whether slot `index` was made from a record (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        self.made.lock(index).get(index) != 0
    }

    /// Whether slot `index` holds a host view of a resource (tests).
    #[cfg(test)]
    pub(crate) fn kept(&self, index: u32) -> bool {
        self.kept.get(index as usize, |held| held.is_some())
    }
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// The byte stride of a buffer view (its element size, at least 1), 0 for
/// other views: what the view-stride table holds for it.
pub(super) fn view_stride(view: &View) -> u32 {
    let (unordered, words): (bool, &[u32; 10]) = match view {
        // Read as raw buffers (`make`).
        View::Constant(..) => return 4,
        View::Shader(_, Some(desc)) => (false, desc),
        View::Unordered(_, _, Some(desc)) => (true, desc),
        View::Placed(unordered, resource, desc) if resource[0] == 1 => {
            match desc[..10].try_into() {
                Ok(words) => (*unordered, words),
                Err(_) => return 0,
            }
        }
        _ => return 0,
    };
    // The view dimension: buffer (1) for shader and unordered views alike.
    if words[1] != 1 {
        return 0;
    }
    let element = if unordered {
        let desc = uav_desc(words);
        // SAFETY: a buffer view's union member.
        let buffer = unsafe { desc.Anonymous.Buffer };
        let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
        buffer_element(buffer.StructureByteStride, raw, desc.Format.0).unwrap_or(0)
    } else {
        element_size(&srv_desc(words))
    };
    // Nonzero: shaders taking views at computed indices read the null buffer
    // view where the table holds 0 (`hayt_shader::emit`).
    element.max(1) as u32
}

/// The view-stride table's format-kind bits of a buffer view: a typed view
/// (no structure stride, not raw) of an integer format gets
/// `VIEW_INTEGER`, a signed one also `VIEW_SIGNED`; anything else none.
/// Translated shaders select integer typed-buffer overloads for such views,
/// and pass their 16-bit typed data as bits (`hayt_shader::emit`, "d16").
pub(super) fn view_kind(view: &View) -> u32 {
    use hayt_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    let (unordered, words): (bool, &[u32; 10]) = match view {
        View::Shader(_, Some(desc)) => (false, desc),
        View::Unordered(_, _, Some(desc)) => (true, desc),
        View::Placed(unordered, resource, desc) if resource[0] == 1 => match desc[..10].try_into() {
            Ok(words) => (*unordered, words),
            Err(_) => return 0,
        },
        _ => return 0,
    };
    // Buffer views only (dimension 1); a structured or raw one is no typed view.
    let (format, typed) = if unordered {
        let desc = uav_desc(words);
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        let raw = b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
        (desc.Format.0 as u32, typed_buffer(b.StructureByteStride, raw))
    } else {
        let desc = srv_desc(words);
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        let raw = b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
        (desc.Format.0 as u32, typed_buffer(b.StructureByteStride, raw))
    };
    match (words[1] == 1 && typed).then(|| integer_format(format)).flatten() {
        Some(true) => VIEW_INTEGER | VIEW_SIGNED,
        Some(false) => VIEW_INTEGER,
        None => 0,
    }
}

/// The four-channel host format for a three-channel 32-bit typed SRV.
fn widened_format(format: i32) -> Option<DXGI_FORMAT> {
    match format {
        6 => Some(DXGI_FORMAT_R32G32B32A32_FLOAT),
        7 => Some(DXGI_FORMAT_R32G32B32A32_UINT),
        8 => Some(DXGI_FORMAT_R32G32B32A32_SINT),
        _ => None,
    }
}

/// The fourth component's bits for a widened three-channel SRV. Integer
/// formats must not receive the bit pattern of floating-point 1.0.
fn widened_w(format: i32) -> Option<u32> {
    match format {
        6 => Some(1.0f32.to_bits()),
        7 | 8 => Some(1),
        _ => None,
    }
}


/// Whether a DXGI format is an integer one, and if so whether signed:
/// `Some(false)` for `UINT`, `Some(true)` for `SINT`, `None` otherwise.
pub(crate) fn integer_format(format: u32) -> Option<bool> {
    match format {
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => Some(false),
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => Some(true),
        _ => None,
    }
}

/// Bytes per element of a buffer view: its structure stride if it has one,
/// 4 for a raw view, else its format's element size (`None` if the format
/// has none).
fn buffer_element(stride: u32, raw: bool, format: i32) -> Option<u64> {
    if stride > 0 {
        Some(u64::from(stride))
    } else if raw {
        Some(4)
    } else {
        crate::resource::element(format as u32).map(|(bytes, _)| bytes)
    }
}

/// Whether a buffer view is typed: no structure stride, not raw.
fn typed_buffer(stride: u32, raw: bool) -> bool {
    stride == 0 && !raw
}

/// Bytes per element of a shader resource buffer view, 0 for a format with
/// none.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    buffer_element(buffer.StructureByteStride, raw, desc.Format.0).unwrap_or(0)
}

/// Writes slot `index`'s words into the view addresses at `data` (the
/// caller keeps `index` below [`HostHeap::address_slots`]), 16 bytes a
/// slot: a buffer view's title address (dword 0 low, dword 1 bits 0-15
/// high) and, with `HAYT_DESCRIPTOR_AS_DATA=1`, its record count (dword
/// 2), a texture view's size fields ([`texture_words`]), zeros for
/// anything else.
fn write_address(data: usize, index: usize, view: Option<&View>) {
    let words = address_words(view, crate::shader_cache::descriptor_as_data());
    // SAFETY: the mapped view addresses hold 16 bytes per title and dynamic
    // slot (below `address_slots`).
    unsafe { ((data + 16 * index) as *mut [u32; 4]).write_unaligned(words) };
}

/// The four dwords [`write_address`] leaves for a slot of `view`; `records`:
/// a buffer view's dword 2 is its record count (for programs that read a descriptor's dwords as data,
/// `hayt_shader::emit::Options::descriptor_as_data`), else 0 as before.
#[inline]
pub(super) fn address_words(view: Option<&View>, records: bool) -> [u32; 4] {
    address_words_as(view, records, crate::mac_switches::structure_views())
}

/// [`address_words`] with `structures`: a ray-tracing structure's view
/// gives its structure's address ([`structure_location`]; Mac,
/// `HAYT_STRUCTURE_VIEWS=1`), else 0 as before.
#[inline]
fn address_words_as(view: Option<&View>, records: bool, structures: bool) -> [u32; 4] {
    if structures
        && let Some(location) = view.and_then(structure_location)
    {
        return [location as u32, (location >> 32) as u32 & 0xFFFF, 0, 0];
    }
    let address = view.and_then(buffer_range).map_or(0, |(a, _)| a);
    match view.and_then(texture_words) {
        Some(words) => words,
        None => [
            address as u32,
            (address >> 32) as u32 & 0xFFFF,
            if records {
                view.and_then(buffer_records).unwrap_or(0)
            } else {
                0
            },
            0,
        ],
    }
}

/// A buffer view's size as the console's
/// descriptor dword 2 holds it, its record count: its bytes for a raw view,
/// its elements for a structured or typed one (`None` for anything else).
/// The value a size query on the view answers with, so a program reading
/// the dword out of the descriptor computes with what it would have asked.
fn buffer_records(view: &View) -> Option<u32> {
    let (_, len) = buffer_range(view)?;
    let element = u64::from(view_stride(view));
    if element == 0 {
        return None;
    }
    // A raw view's count is in bytes (`buffer_element` reads it as 4-byte
    // elements), a structured or typed one's in those elements.
    let count = if raw_buffer(view) { len } else { len / element };
    u32::try_from(count).ok()
}

/// A ray-tracing acceleration structure's shader view (dimension 11, made
/// with no resource): the structure's address, its description's words 4-5
/// (`RaytracingAccelerationStructure.Location`). Such a view is no buffer
/// view, so without this a shader that reads its descriptor's address as a
/// number (the structure's root, `emit` "View addresses") reads 0, and
/// every ray it traces misses. Used under
/// `HAYT_STRUCTURE_VIEWS=1` ([`address_words`], `metal::entry`).
pub(crate) fn structure_location(view: &View) -> Option<u64> {
    const STRUCTURE: u32 = 11;
    let View::Shader(_, Some(desc)) = view else {
        return None;
    };
    if desc[1] != STRUCTURE {
        return None;
    }
    let location = u64::from(desc[4]) | u64::from(desc[5]) << 32;
    (location != 0).then_some(location)
}

/// Whether a buffer view is raw: no format of its own, its elements 4 bytes
/// wide whatever its stride field says.
fn raw_buffer(view: &View) -> bool {
    let (unordered, words): (bool, &[u32; 10]) = match view {
        View::Constant(..) => return true,
        View::Shader(_, Some(desc)) => (false, desc),
        View::Unordered(_, _, Some(desc)) => (true, desc),
        View::Placed(unordered, resource, desc) if resource[0] == 1 => match desc[..10].try_into() {
            Ok(words) => (*unordered, words),
            Err(_) => return false,
        },
        _ => return false,
    };
    if words[1] != 1 {
        return false;
    }
    if unordered {
        let desc = uav_desc(words);
        // SAFETY: a buffer view's union member.
        let buffer = unsafe { desc.Anonymous.Buffer };
        buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0
    } else {
        // SAFETY: a buffer view's union member.
        let buffer = unsafe { srv_desc(words).Anonymous.Buffer };
        buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0
    }
}

/// A texture view's console image descriptor dwords 0-3 as far as its size
/// goes: width - 1 and height - 1 of the resource's level 0 (dword 1 bits
/// 30-31, dword 2 bits 0-13 and 14-29), dword 3 an identity swizzle, the
/// view's first and last level (bits 12-15, 16-19) and the image type (bits
/// 28-31). `None` for buffers and samplers.
// shortcut: the address, format and tiling fields read 0 (no translated
// shader reads them: the shader refuses such reads where it can tell),
// and the swizzle is the identity whatever the view's component mapping.
fn texture_words(view: &View) -> Option<[u32; 4]> {
    let (resource, desc, unordered) = match view {
        View::Shader(r, desc) => (crate::resource::texture_desc(*r as crate::object::This)?, *desc, false),
        View::Unordered(r, _, desc) => (crate::resource::texture_desc(*r as crate::object::This)?, *desc, true),
        View::Placed(unordered, resource, desc) if resource[0] != 1 => {
            (*resource, desc[..10].try_into().ok(), *unordered)
        }
        _ => return None,
    };
    Some(image_words(&resource, desc.as_ref(), unordered))
}

/// [`texture_words`] of a texture of resource description `resource` (as
/// words) through a view of description `desc` (none: the resource's own).
fn image_words(resource: &[u32; 14], desc: Option<&[u32; 10]>, unordered: bool) -> [u32; 4] {
    let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
    let height = resource[6];
    let (depth, mips) = (resource[7] & 0xFFFF, resource[7] >> 16);
    let (samples, dimension) = (resource[9], resource[0]);
    // Mip count 0: the whole chain.
    let deepest = if dimension == 4 { depth } else { 1 };
    let chain = 64 - (width.max(u64::from(height)).max(u64::from(deepest)) | 1).leading_zeros();
    let mips = if mips == 0 { chain } else { mips };
    // Image types: 8 1D, 9 2D, 10 3D, 11 cube, 12 1D array, 13 2D array,
    // 14 2D MSAA, 15 2D MSAA array.
    let (ty, first, count) = match desc {
        // Shader and unordered view dimensions number alike up to 3D (8).
        Some(d) => {
            let ty = [0, 0, 8, 12, 9, 13, 14, 15, 10, 11, 11].get(d[1] as usize).copied().unwrap_or(0);
            match (unordered, d[1]) {
                (_, 6 | 7) => (ty, 0, 1),
                // An unordered view's one level is its third word (its
                // union starts at byte 8: `MipSlice` of every texture
                // member, as `uav_desc` hands it to the host); a shader
                // view's first level and count are words 4 and 5 (its union
                // starts at byte 16). Word 4 of an unordered view is an
                // array's size or a 3D view's depth.
                (true, _) => (ty, d[2], 1),
                (false, _) => (ty, d[4], if d[5] == u32::MAX { mips.saturating_sub(d[4]) } else { d[5] }),
            }
        }
        None => {
            let array = depth > 1;
            let ty = match dimension {
                2 if array => 12,
                2 => 8,
                3 if samples > 1 => 14 + u32::from(array),
                3 => 9 + 4 * u32::from(array),
                _ => 10,
            };
            (ty, 0, if unordered { 1 } else { mips })
        }
    };
    let (w, h) = (width.saturating_sub(1) as u32, height.saturating_sub(1));
    let last = first + count.max(1) - 1;
    [
        0,
        (w & 3) << 30,
        (w >> 2 & 0x3FFF) | (h & 0xFFFF) << 14,
        0xFAC | (first & 0xF) << 12 | (last & 0xF) << 16 | ty << 28,
    ]
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// mac: a buffer view's title range and its element's bytes, as
/// [`view_copy`] asks [`crate::shadow::for_view`] for them
/// (`crate::alias_verify`, `HAYT_ALIAS_PHYSICAL=verify`).
pub(crate) fn view_layout(view: &View) -> Option<(u64, u64, u64)> {
    let (address, len) = buffer_range(view)?;
    Some((address, len, u64::from(view_stride(view))))
}

/// The host copy a buffer view's bytes are in (the one its host view
/// reads, [`crate::shadow::for_view`]) and the view's title range.
pub(crate) fn view_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let (address, len) = buffer_range(view)?;
    let (shadow, _) = crate::shadow::for_view(address, len, u64::from(view_stride(view)))?;
    Some((shadow, address, len))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    let element = buffer_element(buffer.StructureByteStride, raw, desc.Format.0)?;
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, and the view's own copy
/// of title memory ([`crate::shadow::for_view`]): the slot holds it, so that
/// draws reading the view find and refresh that copy.
type Held = (ID3D12Resource, Option<HeldSource>);

/// The fields keep the normal and widened copies alive for as long as the
/// slot shows them.
#[allow(dead_code)]
enum HeldSource {
    Shadow(std::sync::Arc<crate::shadow::Shadow>),
    /// A widened three-channel view and the normal shadow it reads.
    Widened(
        std::sync::Arc<crate::shadow::Widened>,
        std::sync::Arc<crate::shadow::Shadow>,
    ),
}

/// What a slot made by [`make`] holds, if anything.
type Kept = Option<Held>;

/// Buffer views refused so far (diagnostics: the first are logged).
#[cfg(feature = "diagnostics")]
static REFUSED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);


/// [`crate::shader_cache::under_wine`], asked once. That function asks the
/// loader for ntdll and for an export of it by name at every call, under
/// Wine's loader lock, and [`buffer_srv`] asked it for every buffer view made:
/// each slot a heap sync makes again (25,000 to 40,000 a frame in the
/// world) and each view of a draw's fresh table, on the recording threads at
/// the same time. The answer cannot change while the process runs.
fn under_wine() -> bool {
    static UNDER_WINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *UNDER_WINE.get_or_init(crate::shader_cache::under_wine)
}

/// Whether `count` elements of `element` bytes from element `first` lie in
/// `buffer`. The console takes a view that is empty or runs past its
/// memory; the host removes the device for one.
fn in_buffer(buffer: &ID3D12Resource, first: u64, count: u32, element: u64) -> bool {
    // SAFETY: a live buffer.
    within(unsafe { buffer.GetDesc() }.Width, first, count, element)
}

fn within(width: u64, first: u64, count: u32, element: u64) -> bool {
    count > 0 && first.saturating_add(u64::from(count)).saturating_mul(element) <= width
}


thread_local! {
    /// The view-mark entry of the unordered buffer view [`make`] last made
    /// on this thread ([`make_marked`]).
    static MARK: std::cell::Cell<Option<(u32, u32)>> = const { std::cell::Cell::new(None) };
}

/// [`make`], and the view-mark entry of the view if it is an unordered
/// buffer view whose writes shaders mark (`hayt_shader::emit`, "Write
/// marks").
fn make_marked(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> (Option<Kept>, Option<(u32, u32)>) {
    crate::native_metal::census::note(view);
    MARK.with(|m| m.set(None));
    let kept = make(view, at);
    (kept, MARK.with(std::cell::Cell::take))
}





/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    return None;
}

/// Whether `view` is an unordered view of a resource object's texture.
fn is_unordered_texture(view: &View) -> bool {
    matches!(view, View::Unordered(r, _, _) if crate::resource::texture_memory(*r as crate::object::This).is_some())
}

/// Whether `view` is a view of a texture the title placed in memory itself.
fn is_placed_texture(view: &View) -> bool {
    matches!(view, View::Placed(_, resource, _) if resource[0] != 1)
}

/// mac: whether a heap sync makes the slot of placed texture view `view` at
/// once (`HAYT_PLACED_AT_ONCE=1` or `keep`, `at_once` as the caller read
/// it): its host texture is made already (`crate::resource::placed_made`),
/// so making the view makes no texture.
fn made_at_once(view: &View, at_once: crate::mac_switches::PlacedAtOnce) -> bool {
    if !at_once.made() {
        return false;
    }
    let View::Placed(_, resource, desc) = view else {
        return false;
    };
    crate::resource::placed_made(u64::from(desc[10]) | u64::from(desc[11]) << 32, resource)
}

/// Makes what a host view of `view` needs, if it is not made yet: the
/// texture it views (made on first use) or the host copy of the buffer
/// memory it views. The slot's view is then quick to make.
fn prepare(view: &View) {
    #[cfg(test)]
    tests::while_preparing();
    match view {
        View::Placed(..) if is_placed_texture(view) => {
            let _ = placed_texture(view);
        }
        View::Shader(r, _) | View::Unordered(r, _, _) if crate::resource::texture_memory(*r as crate::object::This).is_some() => {
            let _ = crate::resource::host_resource(*r as crate::object::This);
        }
        _ => {
            let _ = view_copy(view);
        }
    }
}

/// Whether `view` is a shader view of a texture (one placed in memory, or a
/// resource object's): such a slot left null is made when read.
fn is_texture(view: &View) -> bool {
    is_placed_texture(view)
        || matches!(view, View::Shader(r, _) if crate::resource::texture_memory(*r as crate::object::This).is_some())
}

/// Whether `view` is a read-only (SRV) texture view suitable for background
/// creation and upload (`View::Placed(false, ..)` texture or `View::Shader` of
/// a title texture).
pub(crate) fn is_texture_view(view: &View) -> bool {
    matches!(view, View::Placed(false, resource, _) if resource[0] != 1)
        || matches!(view, View::Shader(r, _) if crate::resource::texture_memory(*r as crate::object::This).is_some())
}

/// A view of a texture the title placed in memory itself, as a view of the
/// resource made for that memory (on first use).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let View::Placed(unordered, resource, desc) = view else {
        return None;
    };
    if resource[0] == BUFFER {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let texture = crate::resource::texture_at(address, resource)?;
    let view_desc = desc[..10].try_into().ok();
    Some(if *unordered {
        View::Unordered(texture as usize, 0, view_desc)
    } else {
        View::Shader(texture as usize, view_desc)
    })
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    return
}




/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    return
}



#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use super::*;



    /// Typed buffer views of integer formats carry their kind in the
    /// view-stride table; float, normalized, raw and structured ones none.
    #[test]
    fn integer_typed_buffer_views_are_marked_in_the_stride_table() {
        use hayt_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        // Format, dimension (buffer), first element, count, stride, counter, flags.
        let uav = |format, stride, flags| View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
        assert_eq!(view_kind(&uav(12, 0, 0)), VIEW_INTEGER, "R16G16B16A16_UINT");
        assert_eq!(view_kind(&uav(7, 0, 0)), VIEW_INTEGER, "R32G32B32_UINT");
        assert_eq!(view_kind(&uav(8, 0, 0)), VIEW_INTEGER | VIEW_SIGNED, "R32G32B32_SINT");
        assert_eq!(view_kind(&uav(57, 0, 0)), VIEW_INTEGER, "R16_UINT");
        assert_eq!(view_kind(&uav(59, 0, 0)), VIEW_INTEGER | VIEW_SIGNED, "R16_SINT");
        assert_eq!(view_kind(&uav(64, 0, 0)), VIEW_INTEGER | VIEW_SIGNED, "R8_SINT");
        assert_eq!(view_kind(&uav(10, 0, 0)), 0, "R16G16B16A16_FLOAT");
        assert_eq!(view_kind(&uav(58, 0, 0)), 0, "R16_SNORM");
        assert_eq!(view_kind(&uav(39, 0, 1)), 0, "raw");
        assert_eq!(view_kind(&uav(0, 16, 0)), 0, "structured");
        // Format, dimension, mapping, first element, count, stride, flags.
        let srv = View::Shader(0, Some([62, 1, 5768, 0, 0, 0, 64, 0, 0, 0]));
        assert_eq!(view_kind(&srv), VIEW_INTEGER, "R8_UINT");
        assert_eq!(view_stride(&uav(12, 0, 0)) | view_kind(&uav(12, 0, 0)), 8 | VIEW_INTEGER);
        assert_eq!(widened_format(6), Some(DXGI_FORMAT_R32G32B32A32_FLOAT));
        assert_eq!(widened_format(7), Some(DXGI_FORMAT_R32G32B32A32_UINT));
        assert_eq!(widened_format(8), Some(DXGI_FORMAT_R32G32B32A32_SINT));
        assert_eq!(widened_format(2), None);
        assert_eq!(widened_w(6), Some(0x3f80_0000));
        assert_eq!(widened_w(7), Some(1));
        assert_eq!(widened_w(8), Some(1));
        assert_eq!(widened_w(2), None);
    }




    thread_local! {
        /// Work to run on this thread while a view's texture is prepared, once
        /// (tests). Thread-local so parallel tests calling `mirror` cannot
        /// steal or overwrite another test's hook.
        static WHILE_PREPARING: std::cell::RefCell<Option<crate::descriptor::tests::Work>> =
            const { std::cell::RefCell::new(None) };
    }

    /// Installs a one-shot [`WHILE_PREPARING`] hook for the current thread and
    /// clears it on drop.
    struct PreparingHook;

    impl PreparingHook {
        fn set(work: crate::descriptor::tests::Work) -> Self {
            WHILE_PREPARING.with(|hook| *hook.borrow_mut() = Some(work));
            PreparingHook
        }

        fn ran(&self) -> bool {
            WHILE_PREPARING.with(|hook| hook.borrow().is_none())
        }
    }

    impl Drop for PreparingHook {
        fn drop(&mut self) {
            WHILE_PREPARING.with(|hook| {
                hook.borrow_mut().take();
            });
        }
    }

    pub(crate) fn while_preparing() {
        let work = WHILE_PREPARING.with(|hook| hook.borrow_mut().take());
        if let Some(work) = work {
            work();
        }
    }







    /// The world's 16-byte view of 0 elements removed the device.
    #[test]
    fn empty_and_overlong_buffer_views_are_refused() {
        assert!(within(64, 0, 4, 16));
        assert!(within(64, 3, 1, 16));
        assert!(!within(64, 0, 0, 16));
        assert!(!within(64, 3, 2, 16));
        assert!(!within(64, u64::MAX, 1, 16));
    }




    /// A buffer view's record count, which the
    /// view addresses carry in a descriptor's dword 2 for shaders that read
    /// it as data (`HAYT_DESCRIPTOR_AS_DATA=1`): its elements for a
    /// structured or typed view, its bytes for a raw one; and 0 there, as
    /// before, without the switch.
    #[test]
    fn a_buffer_views_record_count_is_its_size() {
        let address = 0xd_6013_e000u64;
        let placed = |stride: u32, elements: u32, raw: bool| {
            let mut resource = [0u32; 14];
            (resource[0], resource[4]) = (1, 64);
            let mut desc = [0u32; 16];
            (desc[1], desc[6], desc[7]) = (1, elements, stride);
            desc[8] = if raw { D3D12_BUFFER_SRV_FLAG_RAW.0 as u32 } else { 0 };
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, resource, desc)
        };
        assert_eq!(buffer_records(&placed(4, 16, false)), Some(16));
        assert_eq!(buffer_records(&placed(16, 4, false)), Some(4));
        // A raw view counts its bytes: 16 elements of 4.
        assert_eq!(buffer_records(&placed(0, 16, true)), Some(64));
        // Not a buffer view: no record count.
        assert_eq!(buffer_records(&View::Constant(address, 64)), None);
        assert_eq!(buffer_records(&View::Sampler([0; 13])), None);
        // The slot's words: the count only when asked for.
        let view = placed(16, 4, false);
        let [lo, hi, two, three] = address_words(Some(&view), true);
        assert_eq!((u64::from(lo) | u64::from(hi) << 32, two, three), (address, 4, 0));
        assert_eq!(address_words(Some(&view), false), [lo, hi, 0, 0], "as before without it");
        assert_eq!(address_words(None, true), [0; 4]);
    }

    /// A ray-tracing structure's view (no resource) is told by its
    /// description: dimension 11 and a location.
    #[test]
    fn a_structure_views_address_is_its_location() {
        let location = 0x1_2345_6700u64;
        let mut desc = [0u32; 10];
        (desc[1], desc[4], desc[5]) = (11, location as u32, (location >> 32) as u32);
        let view = View::Shader(0, Some(desc));
        assert_eq!(structure_location(&view), Some(location));
        assert_eq!(address_words_as(Some(&view), true, true), [location as u32, 1, 0, 0]);
        assert_eq!(address_words_as(Some(&view), true, false), [0; 4], "as before without the switch");
        // Another dimension, or no location: not a structure.
        desc[1] = 1;
        assert_eq!(structure_location(&View::Shader(0, Some(desc))), None);
        assert_eq!(structure_location(&View::Shader(0, Some([0, 11, 0, 0, 0, 0, 0, 0, 0, 0]))), None);
        assert_eq!(structure_location(&View::Shader(0, None)), None);
    }




    /// A texture view's size words are the console image descriptor's
    /// fields: level 0's size of the resource, the view's levels, its type.
    #[test]
    fn a_texture_view_gives_its_image_descriptor_size_fields() {
        // A 1000x600 2D texture of 10 levels, then an array of 6 with the
        // whole chain (mip count 0, 1024 wide: 11 levels).
        let mut texture = [0u32; 14];
        (texture[0], texture[4], texture[6], texture[7], texture[9]) = (3, 1000, 600, 1 | 10 << 16, 1);
        let mut array = texture;
        (array[4], array[7]) = (1024, 6);
        let mut view = [0u32; 10];
        // Levels 2-4 of the texture: width - 1 = 999 (0b11_1110_0111).
        (view[1], view[4], view[5]) = (4, 2, 3);
        let words = image_words(&texture, Some(&view), false);
        assert_eq!(words, [0, 3 << 30, 249 | 599 << 14, 0xFAC | 2 << 12 | 4 << 16 | 9 << 28]);
        // Its whole chain from level 1.
        (view[4], view[5]) = (1, u32::MAX);
        assert_eq!(image_words(&texture, Some(&view), false)[3], 0xFAC | 1 << 12 | 9 << 16 | 9 << 28);
        // An unordered view of level 3: that level alone.
        let uav = [0, 4, 3, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(image_words(&texture, Some(&uav), true)[3], 0xFAC | 3 << 12 | 3 << 16 | 9 << 28);
        // An unordered view of level 2 of six array slices: the level is
        // not the slice count (word 4).
        let uav = [0, 5, 2, 0, 6, 0, 0, 0, 0, 0];
        assert_eq!(image_words(&array, Some(&uav), true)[3], 0xFAC | 2 << 12 | 2 << 16 | 13 << 28);
        // The array's own view: a 2D array, levels 0-10.
        let words = image_words(&array, None, false);
        assert_eq!(words[1..], [3 << 30, 255 | 599 << 14, 0xFAC | 10 << 16 | 13 << 28]);
    }

    /// The words `image_words` reads are where the host's view descriptions
    /// have their levels: an unordered view's `MipSlice` in word 2, a shader
    /// view's `MostDetailedMip` and `MipLevels` in words 4 and 5.
    #[test]
    fn view_description_words_hold_the_levels_where_image_words_reads_them() {
        let words = |uav: &D3D12_UNORDERED_ACCESS_VIEW_DESC| -> [u32; 10] {
            // SAFETY: 40 plain bytes.
            unsafe { std::ptr::from_ref(uav).cast::<[u32; 10]>().read_unaligned() }
        };
        assert_eq!(std::mem::size_of::<D3D12_UNORDERED_ACCESS_VIEW_DESC>(), 40);
        assert_eq!(std::mem::size_of::<D3D12_SHADER_RESOURCE_VIEW_DESC>(), 40);
        let mut uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        uav.Anonymous.Texture2D = D3D12_TEX2D_UAV { MipSlice: 3, PlaneSlice: 0 };
        assert_eq!(words(&uav)[1..5], [4, 3, 0, 0]);
        uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
        uav.Anonymous.Texture2DArray =
            D3D12_TEX2D_ARRAY_UAV { MipSlice: 2, FirstArraySlice: 1, ArraySize: 6, PlaneSlice: 0 };
        assert_eq!(words(&uav)[1..5], [5, 2, 1, 6]);
        uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
        uav.Anonymous.Texture3D = D3D12_TEX3D_UAV { MipSlice: 1, FirstWSlice: 0, WSize: 32 };
        assert_eq!(words(&uav)[1..5], [8, 1, 0, 32]);
        let mut srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        srv.Anonymous.Texture2D = D3D12_TEX2D_SRV { MostDetailedMip: 2, MipLevels: 3, ..Default::default() };
        // SAFETY: 40 plain bytes.
        let w = unsafe { std::ptr::from_ref(&srv).cast::<[u32; 10]>().read_unaligned() };
        assert_eq!((w[1], w[4], w[5]), (4, 2, 3));
    }

    fn placed_memory() -> u64 {
        let layout = std::alloc::Layout::from_size_align(1 << 16, 1 << 16).unwrap();
        // SAFETY: non-zero size and power-of-two alignment; leaked for the test.
        unsafe { std::alloc::alloc_zeroed(layout) as u64 }
    }

    fn placed_tex_desc(width: u64, height: u32, format: u32, flags: u32) -> [u32; 14] {
        [
            3,
            0,
            0,
            0,
            width as u32,
            (width >> 32) as u32,
            height,
            1 | (1 << 16),
            format,
            1,
            0,
            0,
            flags,
            0,
        ]
    }

    fn placed_tex_uav_desc(va: u64, view_format: u32) -> [u32; 16] {
        let mut desc = [0u32; 16];
        desc[0] = view_format;
        desc[1] = 4; // D3D12_UAV_DIMENSION_TEXTURE2D
        desc[10] = va as u32;
        desc[11] = (va >> 32) as u32;
        desc
    }

    fn placed_tex_srv_desc(va: u64, view_format: u32) -> [u32; 16] {
        let mut desc = [0u32; 16];
        desc[0] = view_format;
        desc[1] = 4; // D3D12_SRV_DIMENSION_TEXTURE2D
        desc[2] = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        desc[5] = 1; // MipLevels
        desc[10] = va as u32;
        desc[11] = (va >> 32) as u32;
        desc
    }










}
