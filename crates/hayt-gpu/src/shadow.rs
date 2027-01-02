//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! The title wrote since they were last copied ([`crate::watch`]: read-only
//! guards and the runtime's reports), all of it where the memory is not the
//! runtime's. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! The ranges brought up to date are those draws are known to read (vertex
//! and index buffer views, constant buffers in tables, root descriptors,
//! buffer views in tables) and, for shaders that index the heap
//! themselves, every buffer range the heap's views reach
//! (`crate::bindless`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;




/// A title buffer's host copy.
pub(crate) struct Shadow {
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// The pages changed since the copy took them (none: the memory is not
    /// the runtime's, copied whole each time).
    tracked: Option<crate::watch::Tracked>,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy. mac: each counted once per
    /// submission that declared it (the count, the last submission), freed
    /// when the last of them is copied back ([`release_pending`]). Only the relay
    /// (`HAYT_LANDER=2`) numbers submissions; elsewhere every count is 1,
    /// as the set it was.
    pending: Mutex<Pending>,
    /// The copy's bytes before the submission ran where its shaders write:
    /// what the GPU wrote differs. Disjoint segments (offset, bytes) in
    /// order, and the 64 KiB pieces (by title address) already compared.
    before: Mutex<Snapshot>,
    /// Its first bit in the buffer views' written-pages bitmap, one per
    /// 64 KiB title page it touches (tracked memory only): writes through
    /// views of it are marked there ([`Shadow::mark_entry`]).
    marks: Option<u32>,
    /// Widened three-channel views reading this copy, refreshed when their
    /// source bytes change. The fourth component is part of the key: float
    /// views need the bits of 1.0, integer views need the integer 1.
    widened: Mutex<WidenedViews>,
    /// Serializes source mutations with widened-cache construction and refresh.
    ///
    /// Lock order, outermost first: `widened_source`, then `before` and
    /// `pending`, then `widened`. `Shadow::widened` holds `widened_source`
    /// across `upload_buffer`, which takes no lock of ours (a plain D3D12
    /// resource creation), and takes `widened` only for short lookups
    /// inside it. Every path that writes the copy's bytes (`update`,
    /// `copy_back_or_not`, `copy_back_marked`, `copy_back_page`) takes
    /// `widened_source` first and then calls `refresh_widened`, which takes
    /// only `widened`; none of them calls another that takes it again, as
    /// the mutex is not reentrant.
    widened_source: Mutex<()>,
    has_widened: AtomicBool,
    /// Where it starts in `buffer` (0 but for copies sharing a buffer), and
    /// the run of the shared buffer it holds ([`Arena`]), given back when it
    /// goes.
    base: u64,
    slice: Option<Slice>,
    /// True when the title's virtual range `[start, start + len)` is
    /// `mach_vm_remap`-aliased onto `buffer`'s physical pages (zero-copy).
    aliased: bool,
    /// The last presented frame a view or a list asked for it
    /// ([`Shadow::touch`]), for [`release_idle`].
    used: AtomicU64,
    /// mac: a view of a piece of a reservation or of a section's heap
    /// (`crate::alias_physical`, `HAYT_ALIAS_PHYSICAL=gpu`): aliased, at
    /// `base` in the piece's or section's buffer, with `data` the title's own
    /// address; and its claim on the heap tiles it reaches, given back when
    /// it goes. Never given up by [`release_idle`] (it is aliased).
    view: bool,
    hold: Option<crate::alias_physical::Hold>,
    /// mac: a view's reach: what its buffer's bytes show (`crate::verify_plan`).
    reach: Option<crate::verify_plan::Reach>,
    /// mac: with `HAYT_ALIAS_PHYSICAL=verify`, the view `=gpu` would bind
    /// in this copy's place, which `crate::alias_verify` checks.
    pub(crate) verify: crate::alias_verify::Attached,
    /// mac: a copy the GPU side made over title memory, under the one-range
    /// rule (`crate::alias_physical::copy_made`): its pages are reached
    /// through a copy while it lives, so no view reaches their heap tiles.
    copied: std::sync::OnceLock<crate::alias_physical::CopyHold>,
}

/// A 16-byte-element host copy of a three-channel 32-bit buffer view. D3DMetal
/// reads R32G32B32 typed SRVs as R32G32; an R32G32B32A32 view over this copy
/// keeps the title's 12-byte stride and supplies `w` in the source format.
pub(crate) struct Widened {
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    pub(crate) start: u64,
    pub(crate) len: u64,
    pub(crate) w: u32,
    source: Arc<Shadow>,
}

// SAFETY: the resource is free-threaded; `data` is a persistent mapping
// written only by the submitting thread.
unsafe impl Send for Widened {}
// SAFETY: as above.
unsafe impl Sync for Widened {}

/// Widened views by source range and fourth-component bits.
type WidenedViews = Vec<(u64, u64, u32, std::sync::Weak<Widened>)>;





#[cfg(test)]
type WidenedPause = (Arc<std::sync::Barrier>, Arc<std::sync::Barrier>);
#[cfg(test)]
static WIDENED_AFTER_REFRESH: Mutex<Vec<(u64, WidenedPause)>> = Mutex::new(Vec::new());

impl Widened {



    #[cfg(test)]
    pub(crate) fn read_host(&self, n: usize) -> Vec<u32> {
        assert!(4 * n <= (self.len / 12 * 16) as usize);
        // SAFETY: inside the mapped widened buffer; the GPU is done with it.
        unsafe { std::slice::from_raw_parts(self.data.cast::<u32>(), n).to_vec() }
    }
}

/// Snapshot segments (offset, bytes), the pieces compared, and (mac:
/// `HAYT_SNAPSHOT_SPANS=1`) the same bytes as spans
/// that never copy what an earlier declaration took. A submission's snapshot
/// uses one form: the one its first capture chose.
#[derive(Default)]
struct Snapshot(Vec<(usize, Vec<u8>)>, std::collections::HashSet<usize>, crate::snapshot_spans::Spans);

/// [`Shadow::pending`]: per range, how many submissions not copied back
/// declared it, and the last that did.
type Pending = std::collections::HashMap<(usize, usize), (u32, u64)>;




/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<crate::recent::Pool> = Mutex::new(crate::recent::Pool::new());






/// At each present: frees the largest pooled buffer no snapshot took lately
/// (the peak of a heavy frame, which `pooled` never picks again once lighter
/// frames fit smaller ones), outside the pool's lock.
pub(crate) fn trim_pool() {
    let now = std::time::Instant::now();
    let freed = POOL.lock().unwrap_or_else(|e| e.into_inner()).trim(now);
    drop(freed);
}


// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// `n` dwords of the copy at title address `address` (tests).
    #[cfg(test)]
    pub(crate) fn read_host(&self, address: u64, n: usize) -> Vec<u32> {
        let at = (address - self.start) as usize;
        assert!(at + 4 * n <= self.len as usize);
        // SAFETY: inside the mapping (checked); the GPU is done with it.
        unsafe { std::slice::from_raw_parts(self.data.add(at).cast::<u32>(), n).to_vec() }
    }


    /// Up to 64 bytes of the copy at title address `address`, as floats, and
    /// which copy it is (diagnostics: what shaders see there).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn peek(&self, address: u64, len: u64) -> String {
        let at = address.saturating_sub(self.start) as usize;
        let n = (len.min(64) as usize).min((self.len as usize).saturating_sub(at)) / 4;
        // SAFETY: inside the mapping (checked); a racing GPU write only makes
        // the logged value stale.
        let v = unsafe { std::slice::from_raw_parts(self.data.add(at).cast::<f32>(), n) };
        format!("copy {:#x}+{:#x} {v:?}", self.start, self.len)
    }

    /// Up to `len` bytes of the copy at title address `address`, as hex
    /// dwords (diagnostics: `HAYT_TRACE_READS`).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn peek_words(&self, address: u64, len: u64) -> String {
        let at = address.saturating_sub(self.start) as usize;
        let n = (len as usize).min((self.len as usize).saturating_sub(at)) / 4;
        let words: Vec<String> = (0..n)
            // SAFETY: inside the mapping (checked); a racing GPU write only
            // makes the logged value stale.
            .map(|i| format!("{:x}", unsafe { self.data.add(at + 4 * i).cast::<u32>().read_unaligned() }))
            .collect();
        words.join(" ")
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.base
    }

    /// Where the title memory it copies starts, and its length.
    pub(crate) fn range(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// A widened copy of `len` bytes at `address` for a three-channel
    /// 32-bit typed SRV. The source stays in its normal 12-byte layout;
    /// this copy has 16-byte elements with the requested `w` bits.
    pub(crate) fn widened(
        self: &Arc<Self>,
        address: u64,
        len: u64,
        w: u32,
    ) -> Option<Arc<Widened>> {
        if len == 0 || !len.is_multiple_of(12) {
            return None;
        }
        let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
        let found = || {
            self.widened
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .find(|&&(start, size, fourth, _)| {
                    start == address && size == len && fourth == w
                })
                .and_then(|(_, _, _, view)| view.upgrade())
        };
        if let Some(view) = found() {
            return Some(view);
        }
        let count = len / 12;
        None
    }




    /// A view or a list asks for the copy in this frame. The refresh of
    /// every copy a page table names does not count: it would keep them all.
    pub(crate) fn touch(&self) {
        let frame = crate::queue::presented();
        if self.used.load(Ordering::Relaxed) != frame {
            self.used.store(frame, Ordering::Relaxed);
        }
    }


    /// [`Shadow::new`] of a copy in a run of a shared buffer (`data` and
    /// `gpu` are the run's).
    fn new_at(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64, slice: Option<Slice>) -> Arc<Shadow> {
        let tracked = crate::watch::track_copy(start as usize, len as usize, true);
        let marks = tracked.as_ref().and_then(|_| marks().take(pages(start, len)));
        let shadow = Arc::new(Shadow {
            buffer,
            data,
            gpu,
            start,
            len,
            tracked,
            pending: Mutex::default(),
            before: Mutex::default(),
            marks,
            widened: Mutex::default(),
            widened_source: Mutex::default(),
            has_widened: AtomicBool::new(false),
            base: slice.map_or(0, |s| s.offset),
            slice,
            aliased: false,
            used: AtomicU64::new(crate::queue::presented()),
            view: false,
            hold: None,
            reach: None,
            verify: crate::alias_verify::Attached::default(),
            copied: std::sync::OnceLock::new(),
        });
        if let Some(base) = marks {
            self::marks().owners.insert(base, Arc::downgrade(&shadow));
        }
        shadow
    }


    /// mac: a view of title memory in a piece of a reservation or in a
    /// section's heap (`crate::alias_physical`, I4 and I4b): the buffer from
    /// byte `base` on, whose GPU address there is `gpu`, for the view's title
    /// range. Its bytes are the title's pages (one RAM), so it is aliased:
    /// nothing is copied or copied back, and writes through it are only told
    /// to the other trackers, as for an aliased region.
    pub(crate) fn new_view(view: crate::alias_physical::View) -> Arc<Shadow> {
        Shadow::view_marked(view, true)
    }

    /// mac: [`Shadow::new_view`] for `crate::alias_verify` (`=verify`): the
    /// view the copy in its place stands for, never bound, so with no marks
    /// (the bitmap is the copies').
    pub(crate) fn new_view_checked(view: crate::alias_physical::View) -> Arc<Shadow> {
        Shadow::view_marked(view, false)
    }

    fn view_marked(view: crate::alias_physical::View, marked: bool) -> Arc<Shadow> {
        let crate::alias_physical::View {
            buffer,
            gpu,
            base,
            range,
            hold,
            reach,
        } = view;
        let (start, len) = (range.start as u64, range.len() as u64);
        let marks = if marked { marks().take(pages(start, len)) } else { None };
        let shadow = Arc::new(Shadow {
            buffer,
            data: start as *mut u8,
            gpu,
            start,
            len,
            tracked: None,
            pending: Mutex::default(),
            before: Mutex::default(),
            marks,
            widened: Mutex::default(),
            widened_source: Mutex::default(),
            has_widened: AtomicBool::new(false),
            base,
            slice: None,
            aliased: true,
            used: AtomicU64::new(crate::queue::presented()),
            view: true,
            hold: Some(hold),
            reach: Some(reach),
            verify: crate::alias_verify::Attached::default(),
            copied: std::sync::OnceLock::new(),
        });
        if let Some(base) = marks {
            self::marks().owners.insert(base, Arc::downgrade(&shadow));
        }
        shadow
    }

    /// mac: this copy is one the GPU side made over title memory (the
    /// one-range rule, `crate::alias_physical::copy_made`): it holds its pages
    /// while it lives. The views the rule makes leave go now, outside the
    /// registries' locks (callers hold none). A second hold is dropped.
    pub(crate) fn hold_copy(&self, made: Option<(crate::alias_physical::CopyHold, crate::alias_physical::Leave)>) {
        if let Some((hold, leave)) = made {
            let _ = self.copied.set(hold);
            leave.now();
        }
    }

    /// mac: whether this copy holds its pages for the one-range rule.
    pub(crate) fn holds_copy(&self) -> bool {
        self.copied.get().is_some()
    }

    /// mac: whether this is a view of a piece of a reservation or of a
    /// section ([`Shadow::new_view`]).
    pub(crate) fn is_view(&self) -> bool {
        self.view
    }

    /// mac: what a view reaches its pages through (`None`: not a view).
    pub(crate) fn view_kind(&self) -> Option<crate::alias_physical::Kind> {
        self.hold.as_ref().map(crate::alias_physical::Hold::kind)
    }

    /// mac: what a view's buffer bytes show (`None`: not a view).
    pub(crate) fn reach(&self) -> Option<crate::verify_plan::Reach> {
        self.reach
    }


    /// Where the title buffer starts in `buffer`: 0 but for runs of a shared
    /// buffer and views of a piece. Views of the buffer start there.
    pub(crate) fn base(&self) -> u64 {
        self.base
    }




    /// Where title address `address` is in the copy's mapping.
    ///
    /// mac: from `data`, which is where the copy starts (a run's start in a
    /// shared buffer, the title's address in a view), without `base`.
    pub(crate) fn host_ptr(&self, address: u64) -> *mut u8 {
        // SAFETY: the caller asks about an address inside the copy.
        unsafe { self.data.add((address - self.start) as usize) }
    }

















    /// Its tracker's bit: `crate::watch::clean_bit` of it is
    /// [`Shadow::clean`] (none for memory that is not tracked: never clean).
    pub(crate) fn dirty_bit(&self) -> Option<u32> {
        self.tracked.as_ref().and_then(crate::watch::Tracked::bit)
    }










    /// Tests: how many submissions not copied back hold `[from, to)`
    /// pending (mac, [`hold_pending`]).
    #[cfg(test)]
    pub(crate) fn pending_count(&self, from: usize, to: usize) -> u32 {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).get(&(from, to)).map_or(0, |p| p.0)
    }








}





impl Drop for Shadow {
    fn drop(&mut self) {
        crate::host::relay::declare_all::clear(std::ptr::from_ref(self) as usize);
        if let Some(slice) = self.slice {
            arena().give_back(slice);
        }
        if let Some(base) = self.marks {
            let mut m = marks();
            m.owners.remove(&base);
            m.give_back(base, pages(self.start, self.len));
        }
        // mac: `HAYT_COPY_BACK_RACE_COUNT`: its stale pages go with it.
        if crate::copy_back_race::on() {
            crate::copy_back_race::forget_copy(std::ptr::from_ref(self) as usize);
        }
    }
}

/// The 64 KiB title pages `[start, start + len)` touches.
fn pages(start: u64, len: u64) -> u32 {
    ((start + len.max(1) - 1) >> 16).saturating_sub(start >> 16) as u32 + 1
}

/// The bits of the buffer views' written-pages bitmap (`hayt_shader::
/// emit`, "Write marks"): a run per tracked copy, a bit per title page it
/// touches, for as long as it lives.
#[derive(Default)]
struct Marks {
    /// Free runs below `end`, by first bit: their length.
    free: BTreeMap<u32, u32>,
    /// Bits handed out at some time: those past it are clear.
    end: u32,
    /// The copy holding each run, by its first bit.
    owners: BTreeMap<u32, std::sync::Weak<Shadow>>,
}

static MARKS: Mutex<Marks> = Mutex::new(Marks {
    free: BTreeMap::new(),
    end: 0,
    owners: BTreeMap::new(),
});

fn marks() -> std::sync::MutexGuard<'static, Marks> {
    MARKS.lock().unwrap_or_else(|e| e.into_inner())
}

impl Marks {
    /// A run of `n` bits: its first. None when the bitmap is full (the last
    /// bit takes the marks of offsets past it, so it is never handed out).
    fn take(&mut self, n: u32) -> Option<u32> {
        if let Some((&at, &len)) = self.free.iter().find(|&(_, &len)| len >= n) {
            self.free.remove(&at);
            if len > n {
                self.free.insert(at + n, len - n);
            }
            return Some(at);
        }
        if self.end + n < hayt_shader::emit::VIEW_WRITE_BITS {
            self.end += n;
            return Some(self.end - n);
        }
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("no bits left in the views' written-pages bitmap: copies made now declare their shaders' writes"));
        None
    }

    /// The run of `n` bits at `at` is free again (joined to its neighbours).
    fn give_back(&mut self, mut at: u32, mut n: u32) {
        if let Some((&before, &len)) = self.free.range(..at).next_back()
            && before + len == at
        {
            self.free.remove(&before);
            (at, n) = (before, n + len);
        }
        if let Some(len) = self.free.remove(&(at + n)) {
            n += len;
        }
        self.free.insert(at, n);
    }
}







thread_local! {
    /// mac (`crate::host::relay::marks`): the next [`take_marks`] on this
    /// thread takes nothing and leaves the marks set.
    static LEAVE_MARKS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// mac (`crate::host::relay::marks`, `HAYT_RELAY_MARKS`): the next
    /// [`take_marks`] on this thread reads the written pages from these
    /// mappings (a marks slot's copies of each bitmap's), not the bitmaps.
    static TAKE_COPIES: std::cell::Cell<[usize; 2]> = const { std::cell::Cell::new([0; 2]) };
}








/// Heap slots whose texture views shaders read: the marks seen so far (a
/// slot's stays set in the bitmap until [`forget_read`]), and the slots to
/// clear at the next [`take_reads`].
static READS: Mutex<(Vec<u32>, Vec<u32>)> = Mutex::new((Vec::new(), Vec::new()));



/// Heap slot `slot` now holds a texture view left null: its next read is
/// marked again.
pub(crate) fn forget_read(slot: u32) {
    READS.lock().unwrap_or_else(|e| e.into_inner()).1.push(slot);
}

/// [`forget_read`] of each of `slots`, under one hold of the lock (mac,
/// `HAYT_PREP_NULLS=verify`).
pub(crate) fn forget_reads(slots: &[u32]) {
    READS.lock().unwrap_or_else(|e| e.into_inner()).1.extend_from_slice(slots);
}







#[cfg(test)]
thread_local! {
    static MARKED_COPY_BACK_PARALLEL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}




#[cfg(test)]
thread_local! {
    /// A test's choice, whatever the environment says.
    static SPLIT_FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static MARKED_SPLIT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Per-thread `(blocks_changed, blocks_compared)` tally from the last
    /// `copy_back_marked` call, isolated from concurrent tests.
    static LAST_MARKED_BLOCKS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}



#[cfg(test)]
pub(super) fn take_last_marked_blocks() -> (u64, u64) {
    LAST_MARKED_BLOCKS.with(|c| c.replace((0, 0)))
}










struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
}

/// Title buffers by (start address, resource), with their copy once made.
/// Read by every draw's views (`find`) on the title's threads, at once.
static BUFFERS: RwLock<BTreeMap<(u64, usize), Entry>> = RwLock::new(BTreeMap::new());

fn buffers() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.write().unwrap_or_else(|e| e.into_inner())
}

fn buffers_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// Counts copies made and title buffers released: [`all`] may differ when
/// it changed.
static GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);


/// Epoch for [`find`]'s per-thread lookup cache; bumped on every change to
/// `BUFFERS`, `ALIASED`, or `LOOSE` (while holding that table's write lock).
static LOOKUP_EPOCH: AtomicU64 = AtomicU64::new(1);

pub(crate) fn lookup_epoch() -> u64 {
    LOOKUP_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}

fn lookup_changed() {
    LOOKUP_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
}

fn changed() {
    GENERATION.fetch_add(1, std::sync::atomic::Ordering::Release);
    lookup_changed();
}

/// The longest title buffer registered so far (it stays after the buffer is
/// released): a buffer starting further below an address than this cannot
/// hold it. Changed under `BUFFERS`' lock.
static MAX_SPAN: AtomicU64 = AtomicU64::new(0);

/// Title buffers longer than [`BIG_THRESHOLD`], indexed identically to
/// [`BUFFERS`], so [`buffer_holding`] scans only a small window of `BUFFERS`
/// and falls back here instead of walking across thousands of smaller placed
/// buffers. Always locked after `BUFFERS` (never before).
const BIG_THRESHOLD: u64 = 256 << 10;
static BIG_BUFFERS: RwLock<BTreeMap<(u64, usize), u64>> = RwLock::new(BTreeMap::new());

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let mut map = buffers();
    let end = start.saturating_add(len);
    MAX_SPAN.fetch_max(len, Ordering::Relaxed);
    map.insert(
        (start, resource),
        Entry {
            end,
            shadow: None,
        },
    );
    if len > BIG_THRESHOLD {
        BIG_BUFFERS
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert((start, resource), end);
    }
    lookup_changed();
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    let mut map = buffers();
    if let Some(entry) = map.remove(&(start, resource)) {
        if entry.end.saturating_sub(start) > BIG_THRESHOLD {
            BIG_BUFFERS
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&(start, resource));
        }
        #[cfg(windows)]
        if crate::metal::on() {
            crate::metal::pages::buffer_released(start, entry.end - start);
        }
        if entry.shadow.is_some() {
            changed();
        } else {
            lookup_changed();
        }
    }
}

/// Slow path for [`buffer_holding`] returning `(result, valid_lo, valid_hi)`
/// where `[valid_lo, valid_hi)` is safe to cache under the current lookup epoch
/// when `valid_lo < valid_hi`.
pub(crate) fn buffer_holding_interval(address: u64, len: u64) -> (Option<(u64, u64)>, u64, u64) {
    let Some(end) = address.checked_add(len.max(1)) else {
        return (None, 0, 0);
    };
    let map = buffers_read();
    let ceil_small = map.range((address.saturating_add(1), 0)..).next().map_or(u64::MAX, |(k, _)| k.0);
    let lowest = end.saturating_sub(BIG_THRESHOLD);
    let mut small_hit: Option<(u64, u64, u64, u64)> = None;
    let mut small_skipped_max_end = 0u64;
    if lowest <= address {
        for (k, e) in map.range((lowest, 0)..=(address, usize::MAX)).rev() {
            if e.end >= end {
                let lo = k.0.max(small_skipped_max_end);
                let hi = ceil_small.min(e.end).min(k.0.saturating_add(BIG_THRESHOLD));
                small_hit = Some((k.0, e.end - k.0, lo, hi));
                break;
            }
            small_skipped_max_end = small_skipped_max_end.max(e.end);
        }
    }
    drop(map);
    if let Some((start, blen, lo, hi)) = small_hit {
        let (vlo, vhi) = if small_skipped_max_end <= address && lo <= address && end <= hi {
            (lo, hi)
        } else {
            (0, 0)
        };
        (Some((start, blen)), vlo, vhi)
    } else {
        let big = BIG_BUFFERS.read().unwrap_or_else(|e| e.into_inner());
        let big_ceil = big.range((address.saturating_add(1), 0)..).next().map_or(u64::MAX, |(k, _)| k.0);
        let max_span = MAX_SPAN.load(Ordering::Relaxed);
        let big_low = end.saturating_sub(max_span);
        let mut big_hit: Option<(u64, u64, u64)> = None;
        let mut big_skipped_max_end = 0u64;
        if big_low <= address {
            for (k, &e) in big.range((big_low, 0)..=(address, usize::MAX)).rev() {
                if e >= end {
                    big_hit = Some((k.0, e - k.0, e));
                    break;
                }
                big_skipped_max_end = big_skipped_max_end.max(e);
            }
        }
        match big_hit {
            Some((start, blen, bend)) => {
                let can_cache = end == address.saturating_add(1)
                    && small_skipped_max_end <= address
                    && big_skipped_max_end <= address;
                let hi = ceil_small.min(big_ceil).min(bend);
                if can_cache && end <= hi {
                    (Some((start, blen)), address, hi)
                } else {
                    (Some((start, blen)), 0, 0)
                }
            }
            None => {
                let can_cache = end == address.saturating_add(1)
                    && small_skipped_max_end <= address
                    && big_skipped_max_end <= address;
                let hi = ceil_small.min(big_ceil);
                if can_cache && end <= hi {
                    (None, address, hi)
                } else {
                    (None, 0, 0)
                }
            }
        }
    }
}

/// The innermost title buffer `(start, len)` holding `[address, address + len)`.
pub(crate) fn buffer_holding(address: u64, len: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(len.max(1))?;
    let epoch = LOOKUP_EPOCH.load(Ordering::Acquire);
    #[derive(Clone, Copy, Default)]
    struct HoldInterval {
        valid_lo: u64,
        valid_hi: u64,
        found_start: u64,
        found_len: u64, // u64::MAX => cached None
    }
    thread_local! {
        // 16-entry (512 B) ring valid-interval cache of `(epoch, next, entries)`.
        static HOLD_CACHE: std::cell::RefCell<(u64, usize, [HoldInterval; 16])> =
            const { std::cell::RefCell::new((0, 0, [HoldInterval { valid_lo: 0, valid_hi: 0, found_start: 0, found_len: 0 }; 16])) };
    }
    let cached = HOLD_CACHE.with(|c| {
        let mut g = c.borrow_mut();
        if g.0 != epoch {
            g.0 = epoch;
            g.1 = 0;
            g.2.fill(HoldInterval::default());
            return None;
        }
        for e in &g.2 {
            if e.valid_hi != 0 && address >= e.valid_lo && end <= e.valid_hi {
                return Some(if e.found_len == u64::MAX { None } else { Some((e.found_start, e.found_len)) });
            }
        }
        None
    });
    if let Some(res) = cached {
        return res;
    }
    let (res, valid_lo, valid_hi) = buffer_holding_interval(address, len);
    if valid_lo < valid_hi {
        HOLD_CACHE.with(|c| {
            let mut g = c.borrow_mut();
            if g.0 == epoch {
                let idx = g.1 & 15;
                g.2[idx] = match res {
                    Some((s, l)) => HoldInterval { valid_lo, valid_hi, found_start: s, found_len: l },
                    None => HoldInterval { valid_lo, valid_hi, found_start: 0, found_len: u64::MAX },
                };
                g.1 = g.1.wrapping_add(1);
            }
        });
    }
    res
}

/// The innermost entry holding `[address, end)`: the one starting closest
/// below `address` that reaches `end`, among those starting at most `span`
/// (the longest entry's length) below `end`. Big buffers hold many smaller
/// ones (a heap's placed buffers), so the one holding an address past
/// those can be any number of entries back.
///
/// The cost is the entries starting within `span` below `end`, which a
/// single very long buffer makes many: the lookup walks back until one
/// reaches `end`, where the old search stopped after 64 entries. It runs
/// under the buffers' lock on every lookup.
fn enclosing(map: &BTreeMap<(u64, usize), Entry>, span: u64, address: u64, end: u64) -> Option<(u64, usize)> {
    let lowest = end.saturating_sub(span);
    if lowest > address {
        return None;
    }
    map.range((lowest, 0)..=(address, usize::MAX))
        .rev()
        .find(|(_, e)| e.end >= end)
        .map(|(k, _)| *k)
}

/// mac: title ranges carved out of aliasing for withheld writes
/// (`HAYT_WITHHELD_COPIES`, `crate::carve_set`): a lookup overlapping one
/// is served by a host copy, never an aliased region or a view.
static CARVED: RwLock<crate::carve_set::Carved> = RwLock::new(crate::carve_set::Carved::new());
static ANY_CARVED: AtomicBool = AtomicBool::new(false);

/// mac: whether any of `[from, to)` is carved out of aliasing.
pub(crate) fn carved(from: u64, to: u64) -> bool {
    ANY_CARVED.load(Ordering::Acquire) && CARVED.read().unwrap_or_else(|e| e.into_inner()).overlaps(from..to)
}



/// Zero-copy title regions aliased onto host buffers (`crate::alias`), by start address.
static ALIASED: RwLock<BTreeMap<u64, Arc<Shadow>>> = RwLock::new(BTreeMap::new());
static ALIASED_SPAN: AtomicU64 = AtomicU64::new(0);
static ALIASED_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(crate) fn has_aliased_overlap(start: u64, end: u64) -> bool {
    if ALIASED_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    let map = ALIASED.read().unwrap_or_else(|e| e.into_inner());
    let span = ALIASED_SPAN.load(Ordering::Relaxed);
    let lowest = start.saturating_sub(span);
    if map
        .range(lowest..=start)
        .rev()
        .any(|(&s, sh)| s + sh.len > start)
    {
        return true;
    }
    map.range(start..end).next().is_some()
}

/// mac (`HAYT_NMT_PAGES`, the write-fault handler): [`has_aliased_overlap`]
/// without waiting for the registry's lock: `None` if it is held for writing.
pub(crate) fn try_aliased_overlap(start: u64, end: u64) -> Option<bool> {
    if ALIASED_COUNT.load(Ordering::Acquire) == 0 {
        return Some(false);
    }
    let map = match ALIASED.try_read() {
        Ok(map) => map,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    let lowest = start.saturating_sub(ALIASED_SPAN.load(Ordering::Relaxed));
    Some(map.range(lowest..end).any(|(&s, sh)| s + sh.len > start))
}


pub(crate) fn unregister_aliased(start: u64) -> bool {
    let mut map = ALIASED.write().unwrap_or_else(|e| e.into_inner());
    let removed = map.remove(&start).is_some();
    if removed {
        ALIASED_COUNT.fetch_sub(1, Ordering::Release);
        changed();
    }
    removed
}

/// The aliased regions `(start, end)` overlapping `[start, end)`, in order.
pub(crate) fn aliased_between(start: u64, end: u64) -> Vec<(u64, u64)> {
    if ALIASED_COUNT.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let map = ALIASED.read().unwrap_or_else(|e| e.into_inner());
    let lowest = start.saturating_sub(ALIASED_SPAN.load(Ordering::Relaxed));
    map.range(lowest..end)
        .map(|(&s, sh)| (s, s + sh.len))
        .filter(|&(_, e)| e > start)
        .collect()
}


/// The aliased region holding all of `[address, end)`.
pub(crate) fn find_aliased(address: u64, end: u64) -> Option<Arc<Shadow>> {
    if ALIASED_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    let map = ALIASED.read().unwrap_or_else(|e| e.into_inner());
    if map.is_empty() {
        return None;
    }
    let span = ALIASED_SPAN.load(Ordering::Relaxed);
    let lowest = end.saturating_sub(span);
    if lowest > address {
        return None;
    }
    map.range(lowest..=address)
        .rev()
        .find(|(_, s)| s.start + s.len >= end)
        .map(|(_, s)| s.clone())
}



/// Number of sets in the per-thread 2-way lookup cache (power of two).
const LOOKUP_SETS: usize = 2048;

#[derive(Default)]
struct LookupSlot {
    address: u64,
    end: u64,
    shadow: std::sync::Weak<Shadow>,
}

struct LookupCache {
    epoch: u64,
    dirty: bool,
    slots: Box<[[LookupSlot; 2]]>,
}

impl LookupCache {
    fn new(epoch: u64) -> Self {
        let slots = std::iter::repeat_with(|| [LookupSlot::default(), LookupSlot::default()])
            .take(LOOKUP_SETS)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            epoch,
            dirty: false,
            slots,
        }
    }

    fn clear_if_stale(&mut self, epoch: u64) {
        if self.epoch != epoch {
            if self.dirty {
                for pair in &mut self.slots {
                    *pair = [LookupSlot::default(), LookupSlot::default()];
                }
                self.dirty = false;
            }
            self.epoch = epoch;
        }
    }

    fn get(&mut self, epoch: u64, address: u64, end: u64) -> Option<Arc<Shadow>> {
        if self.epoch != epoch {
            self.clear_if_stale(epoch);
            return None;
        }
        let pair = &mut self.slots[lookup_set(address, end)];
        for way in 0..2 {
            if pair[way].address == address && pair[way].end == end {
                if let Some(shadow) = pair[way].shadow.upgrade() {
                    if way == 1 {
                        pair.swap(0, 1);
                    }
                    return Some(shadow);
                }
                pair[way] = LookupSlot::default();
            }
        }
        None
    }

    fn insert(&mut self, epoch: u64, address: u64, end: u64, shadow: &Arc<Shadow>) {
        self.clear_if_stale(epoch);
        let pair = &mut self.slots[lookup_set(address, end)];
        let entry = LookupSlot {
            address,
            end,
            shadow: Arc::downgrade(shadow),
        };
        if pair[0].address == address && pair[0].end == end {
            pair[0] = entry;
        } else {
            pair[1] = std::mem::replace(&mut pair[0], entry);
        }
        self.dirty = true;
    }
}

fn lookup_set(address: u64, end: u64) -> usize {
    let mut h = address ^ end.rotate_left(29);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    (h as usize) & (LOOKUP_SETS - 1)
}

fn lookup_cache_enabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    value != Some(std::ffi::OsStr::new("0"))
}

fn lookup_cache_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| lookup_cache_enabled_value(std::env::var_os("HAYT_LOOKUP_CACHE").as_deref()))
}

std::thread_local! {
    static LOOKUP_CACHE: std::cell::RefCell<Option<LookupCache>> = const { std::cell::RefCell::new(None) };
}

/// Hits and misses of [`find`]'s per-thread lookup cache (diagnostics).
#[cfg(feature = "diagnostics")]
static LOOKUP_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Logs [`LOOKUP_STATS`] per frame over `frames`.
#[cfg(feature = "diagnostics")]
pub(crate) fn log_lookups(frames: f64) {
    let hits = LOOKUP_STATS[0].swap(0, Ordering::Relaxed);
    let misses = LOOKUP_STATS[1].swap(0, Ordering::Relaxed);
    let total = hits + misses;
    if total > 0 {
        tracing::info!(
            "shadow lookup cache: {:.0} hits/frame, {:.0} misses/frame ({:.1}% hit)",
            hits as f64 / frames,
            misses as f64 / frames,
            hits as f64 * 100.0 / total as f64
        );
    }
}

/// Logs the host buffers the copies of title memory hold, once per report:
/// one per title buffer and one per window of loose memory, and the
/// zero-copy aliases, whose host buffers are the title's own memory
/// (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn log_held() {
    // SAFETY: live buffers.
    let size = |s: &Arc<Shadow>| unsafe { s.buffer.GetDesc() }.Width;
    let held = |sizes: Vec<u64>| (sizes.len(), sizes.iter().sum::<u64>() as f64 / 1e6);
    let buffers = held(
        buffers_read()
            .values()
            .filter_map(|e| e.shadow.as_ref().map(size))
            .collect(),
    );
    let loose = held(
        LOOSE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(size)
            .collect(),
    );
    let aliased = held(
        ALIASED
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(size)
            .collect(),
    );
    tracing::info!(
        "host buffer copies held: {:.0} MB in all: title buffers {} ({:.0} MB), loose windows {} ({:.0} MB); \
         aliased regions {} ({:.0} MB, the title's own memory, not extra)",
        buffers.1 + loose.1,
        buffers.0,
        buffers.1,
        loose.0,
        loose.1,
        aliased.0,
        aliased.1,
    );
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use.
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    if !lookup_cache_enabled() {
        let shadow = find_uncached(address, end)?;
        shadow.touch();
        return Some(shadow);
    }
    let epoch = LOOKUP_EPOCH.load(Ordering::Acquire);
    let hit = LOOKUP_CACHE.with(|cell| {
        let mut guard = cell.borrow_mut();
        guard.as_mut().and_then(|cache| cache.get(epoch, address, end))
    });
    if let Some(shadow) = hit {
        #[cfg(feature = "diagnostics")]
        LOOKUP_STATS[0].fetch_add(1, Ordering::Relaxed);
        shadow.touch();
        return Some(shadow);
    }
    #[cfg(feature = "diagnostics")]
    LOOKUP_STATS[1].fetch_add(1, Ordering::Relaxed);
    let shadow = find_uncached(address, end)?;
    shadow.touch();
    LOOKUP_CACHE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let cache = guard.get_or_insert_with(|| LookupCache::new(epoch));
        cache.insert(epoch, address, end, &shadow);
    });
    Some(shadow)
}

fn find_uncached(address: u64, end: u64) -> Option<Arc<Shadow>> {
    // mac: a range carved out of aliasing (`HAYT_WITHHELD_COPIES`) gets
    // its title buffer's copy, or its window's.
    if !carved(address, end)
        && let Some(shadow) = find_aliased(address, end)
    {
        return Some(shadow);
    }
    {
        let map = buffers_read();
        let Some(key) = enclosing(&map, MAX_SPAN.load(Ordering::Relaxed), address, end) else {
            drop(map);
            return loose(address, end);
        };
        if let Some(shadow) = map.get(&key).and_then(|entry| entry.shadow.clone()) {
            return Some(shadow);
        }
    }
    let mut map = buffers();
    let key = enclosing(&map, MAX_SPAN.load(Ordering::Relaxed), address, end);
    let Some(key) = key else {
        drop(map);
        return loose(address, end);
    };
    let entry = map.get_mut(&key)?;
    if entry.shadow.is_none() {
        // mac: in one piece of a reservation (`HAYT_ALIAS_PHYSICAL=gpu`,
        // `crate::alias_physical`): a view of the piece, no copy. With
        // `=verify` the view is only kept beside the copy, to be checked
        // (`crate::alias_verify`).
        let checked = if crate::alias_physical::verifying() {
            Some(crate::alias_physical::view(key.0 as usize, entry.end as usize).map(Shadow::new_view_checked))
        } else {
            if let Some(view) = crate::alias_physical::view(key.0 as usize, entry.end as usize) {
                entry.shadow = Some(Shadow::new_view(view));
                changed();
                return entry.shadow.clone();
            }
            None
        };
        // No view: there is no copy to make without a host.
        return None;
    }
    let found = entry.shadow.clone();
    drop(map);
    found
}

/// Titles also use memory outside any buffer object as GPU memory (Grand
/// Theft Auto VI's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches. Smaller windows retain
/// fewer unused bytes and require more host buffers and page-table entries.
pub(crate) fn loose_window_bytes() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        if crate::switch::on("HAYT_SMALL_LOOSE_WINDOWS") {
            256 << 10
        } else {
            4 << 20
        }
    })
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: Mutex<BTreeMap<(u64, u64), Arc<Shadow>>> = Mutex::new(BTreeMap::new());

/// The longest window in `LOOSE`. Changed under its lock.
static LOOSE_SPAN: AtomicU64 = AtomicU64::new(0);

/// Below this nothing is ever mapped (the null page and its guard area).
const LOWEST_MAPPED: u64 = 0x10000;

/// The window copy holding `[address, end)` among `windows` (by start and
/// length, none longer than `span`), the innermost if several do.
fn enclosing_window<V>(windows: &BTreeMap<(u64, u64), V>, span: u64, address: u64, end: u64) -> Option<&V> {
    let lowest = end.saturating_sub(span);
    if lowest > address {
        return None;
    }
    windows
        .range((lowest, 0)..=(address, u64::MAX))
        .rev()
        .find(|&(&(s, l), _)| s.saturating_add(l) >= end)
        .map(|(_, v)| v)
}

/// The window copy for `[address, end)` outside buffers: one already made
/// that holds it (a range spanning two windows has one of its own, which
/// later ranges in it share), else a new one. None for memory that is not
/// committed (a stale or null address): 4 MiB of zeros would not help.
fn loose(address: u64, end: u64) -> Option<Arc<Shadow>> {
    if address < LOWEST_MAPPED {
        return None;
    }
    let window = loose_window_bytes();
    let start = address & !(window - 1);
    let len = end.checked_next_multiple_of(window)? - start;
    let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(shadow) = enclosing_window(&map, LOOSE_SPAN.load(Ordering::Relaxed), address, end) {
        return Some(shadow.clone());
    }
    // mac: in a piece of a reservation (`HAYT_ALIAS_PHYSICAL=gpu`): a
    // view, no copy. With `=gpu`, of the section for a run of a section's
    // pages (the run inside the window and its heap piece), else of the piece
    // over the range's own pages; with `=gpu-tiles`, of the piece over the
    // 256 MiB block holding the range, cut to the piece.
    // (With `=verify` the copy below is made, and `crate::alias_verify` asks
    // for the view at each check of a range in it.)
    if !crate::alias_physical::verifying()
        && let Some(view) = crate::alias_physical::window(address as usize, end as usize, window as usize)
    {
        let (from, n) = (view.range.start as u64, view.range.len() as u64);
        let shadow = Shadow::new_view(view);
        LOOSE_SPAN.fetch_max(n, Ordering::Relaxed);
        map.insert((from, n), shadow.clone());
        changed();
        return Some(shadow);
    }
    if !crate::texture::committed(address as *const u8, 1) {
        return None;
    }
    None
}

/// The copy a buffer view of `len` bytes at `address`, whose elements are
/// `element` bytes, reads: the innermost title buffer's ([`find`]), unless
/// the view does not start on an element of that copy. A host view counts
/// its first element from its buffer's start; a console view starts at any
/// address, and the title places structured views at ring positions inside
/// its big GPU heap (the meshlet culling's 456-byte constants, the colour
/// bakes' parameter blocks: refused, their slots read zeros, every meshlet
/// culled). Such a view gets a copy of its own bytes, starting at its
/// address (`true` with it), which lives while a heap slot made from the
/// view or a list holds it.
pub(crate) fn for_view(address: u64, len: u64, element: u64) -> Option<(Arc<Shadow>, bool)> {
    let shadow = find(address, len)?;
    if element == 0 || shadow.offset(address).is_multiple_of(element) {
        return Some((shadow, false));
    }
    #[cfg(feature = "diagnostics")]
    VIEWS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    exact(address, len, element).map(|s| (s, true))
}

/// Asks for, and copies made of, views off their copy's elements, the
/// copies' bytes and the largest (diagnostics).
#[cfg(feature = "diagnostics")]
static VIEWS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Logs [`VIEWS`] per frame over `frames`.
#[cfg(feature = "diagnostics")]
pub(crate) fn log_views(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [asks, made, bytes, largest] = [0, 1, 2, 3].map(|i| VIEWS[i].swap(0, Relaxed));
    let live = EXACT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .1
        .values()
        .filter(|w| w.strong_count() > 0)
        .count();
    let (chunks, held) = {
        let a = arena();
        // SAFETY: live buffers.
        let size = |c: &(ID3D12Resource, usize, u64, BTreeMap<u64, u64>)| unsafe { c.0.GetDesc() }.Width;
        let held: u64 = a.chunks.iter().map(|c| size(c) - c.3.values().sum::<u64>()).sum();
        (a.chunks.len(), held)
    };
    if asks > 0 {
        tracing::info!(
            "buffer views off their copy's elements: {:.0} asked for/frame, {:.0} copies made/frame ({:.1} KB), largest {largest} bytes, {live} live in {chunks} shared buffers ({:.1} MB held)",
            asks as f64 / frames,
            made as f64 / frames,
            bytes as f64 / frames / 1e3,
            held as f64 / 1e6
        );
    }
}

/// Copies of single views' bytes ([`for_view`]), by (start, length), held
/// by the heap slots made from them and the lists that use them: a copy is
/// found again for as long as a slot shows it, so draws refresh the copy
/// the GPU reads (a capped cache dropped copies slots still showed, and a
/// new copy of the same bytes took the refreshes). With the size the map
/// is next pruned of dead entries at.
#[allow(clippy::type_complexity)]
static EXACT: Mutex<(usize, BTreeMap<(u64, u64, u64), std::sync::Weak<Shadow>>)> = Mutex::new((0, BTreeMap::new()));

fn exact(address: u64, len: u64, element: u64) -> Option<Arc<Shadow>> {
    let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
    let (prune_at, map) = &mut *guard;
    if let Some(shadow) = map.get(&(address, len, element)).and_then(std::sync::Weak::upgrade) {
        return Some(shadow);
    }
    // Ring positions change every frame: entries die by the hundred.
    if map.len() >= *prune_at {
        map.retain(|_, w| w.strong_count() > 0);
        *prune_at = (2 * map.len()).max(1024);
    }
    // A run of a shared buffer, its start a whole number of elements in.
    let (buffer, data, gpu, slice) = arena().take(len, element)?;
    let shadow = Shadow::new_at(buffer, data, gpu, address, len, Some(slice));
    map.insert((address, len, element), Arc::downgrade(&shadow));
    // mac: a copy of the view's own bytes holds its pages for the one-range
    // rule (with `=verify`, `crate::alias_verify` does as `=gpu` would).
    let made = if crate::alias_physical::verifying() {
        None
    } else {
        crate::alias_physical::copy_made(address as usize, address.saturating_add(len) as usize)
    };
    drop(guard);
    shadow.hold_copy(made);
    #[cfg(feature = "diagnostics")]
    {
        use std::sync::atomic::Ordering::Relaxed;
        VIEWS[1].fetch_add(1, Relaxed);
        VIEWS[2].fetch_add(len, Relaxed);
        VIEWS[3].fetch_max(len, Relaxed);
    }
    Some(shadow)
}

/// A run of an [`Arena`] buffer: the buffer, where the run starts, its
/// bytes.
#[derive(Clone, Copy)]
struct Slice {
    chunk: usize,
    offset: u64,
    len: u64,
}

/// Shared buffers for the copies of single views ([`exact`]): they are
/// small (~2 KB on average) and come and go by the hundred a frame, and a
/// buffer of their own each cost a kernel call to make and one to free on
/// The title's threads and the submitting one (300-820 a frame), and 64 KiB
/// of memory each (~5,000 live).
#[derive(Default)]
struct Arena {
    /// Each buffer, its mapping and host address, and its free runs
    /// (offset → bytes).
    chunks: Vec<(ID3D12Resource, usize, u64, BTreeMap<u64, u64>)>,
}


static ARENA: Mutex<Arena> = Mutex::new(Arena { chunks: Vec::new() });

fn arena() -> std::sync::MutexGuard<'static, Arena> {
    ARENA.lock().unwrap_or_else(|e| e.into_inner())
}

impl Arena {
    /// A run of `len` bytes starting at a multiple of `element` (and of 256)
    /// in a shared buffer: the buffer, the run's mapping and host address.
    fn take(&mut self, len: u64, element: u64) -> Option<(ID3D12Resource, *mut u8, u64, Slice)> {
        let gcd = |mut a: u64, mut b: u64| {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        };
        let align = 256 / gcd(256, element.max(1)) * element.max(1);
        let len = len.max(1).next_multiple_of(4);
        let fits = |free: &BTreeMap<u64, u64>| {
            free.iter().find_map(|(&at, &n)| {
                let start = at.next_multiple_of(align);
                (start + len <= at + n).then_some((at, n, start))
            })
        };
        let found = self.chunks.iter().enumerate().find_map(|(c, chunk)| fits(&chunk.3).map(|f| (c, f)));
        let (chunk, (at, n, start)) = match found {
            Some(found) => found,
            None => return None,
        };
        let (buffer, data, gpu, free) = &mut self.chunks[chunk];
        free.remove(&at);
        if start > at {
            free.insert(at, start - at);
        }
        if at + n > start + len {
            free.insert(start + len, at + n - start - len);
        }
        let slice = Slice { chunk, offset: start, len };
        Some((buffer.clone(), (*data + start as usize) as *mut u8, *gpu + start, slice))
    }

    /// A run goes back, joined to its free neighbours.
    fn give_back(&mut self, slice: Slice) {
        let Some((_, _, _, free)) = self.chunks.get_mut(slice.chunk) else { return };
        let (mut at, mut n) = (slice.offset, slice.len);
        if let Some((&before, &m)) = free.range(..at).next_back()
            && before + m == at
        {
            free.remove(&before);
            (at, n) = (before, n + m);
        }
        if let Some(m) = free.remove(&(at + n)) {
            n += m;
        }
        free.insert(at, n);
    }
}

/// mac: the views (`crate::alias_physical`) over any of title memory
/// `[from, to)`, of kind `kind` or (`None`) of either, leave the registries:
/// their piece fell back to copies, the title reserved that memory again, or
/// remapped a page under them. New copies or views take their ranges at the
/// next lookups; lists holding them keep them. How many left.
pub(crate) fn drop_views(from: u64, to: u64, kind: Option<crate::alias_physical::Kind>) -> usize {
    drop_views_counted(from, to, kind).0
}

/// mac: [`drop_views`], with the bytes of the views that left.
pub(crate) fn drop_views_counted(from: u64, to: u64, kind: Option<crate::alias_physical::Kind>) -> (usize, u64) {
    if crate::alias_physical::verifying() {
        return drop_checked(from, to, kind);
    }
    let over = |s: &Shadow| {
        s.view && s.start < to && from < s.start + s.len && (kind.is_none() || s.view_kind() == kind)
    };
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = buffers();
        let lowest = from.saturating_sub(MAX_SPAN.load(Ordering::Relaxed));
        for (_, entry) in map.range_mut((lowest, 0)..(to, 0)) {
            if entry.shadow.as_deref().is_some_and(over) {
                gone.extend(entry.shadow.take());
            }
        }
    }
    {
        let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        let lowest = from.saturating_sub(LOOSE_SPAN.load(Ordering::Relaxed));
        let keys: Vec<(u64, u64)> = map
            .range((lowest, 0)..(to, 0))
            .filter(|(_, s)| over(s))
            .map(|(&k, _)| k)
            .collect();
        for key in keys {
            gone.extend(map.remove(&key));
        }
    }
    if !gone.is_empty() {
        changed();
    }
    for shadow in &gone {
        if let Some(hold) = &shadow.hold {
            crate::alias_physical::left(hold);
        }
    }
    // The last references may go here, outside the registries' locks.
    (gone.len(), gone.iter().map(|s| s.len).sum())
}

/// mac, tests: the windows (views and copies) over `[from, to)` leave the
/// registries, `crate::alias_verify`'s too, so that later tests' memory there
/// starts clean.
#[cfg(test)]
pub(crate) fn forget_windows(from: u64, to: u64) {
    let gone: Vec<Arc<Shadow>> = {
        let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(u64, u64)> = map.keys().filter(|&&(s, n)| s < to && from < s + n).copied().collect();
        keys.into_iter().filter_map(|k| map.remove(&k)).collect()
    };
    changed();
    drop(gone);
    crate::alias_verify::forget_windows(from, to);
}

/// mac: [`drop_views`] with `=verify`: the views kept beside title buffers'
/// copies (`crate::alias_verify::Attached`) and windows' (`crate::alias_verify`'s
/// own registry) over `[from, to)` leave, as views leave the registries with
/// `=gpu`. The copies stay. How many left.
fn drop_checked(from: u64, to: u64, kind: Option<crate::alias_physical::Kind>) -> (usize, u64) {
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let map = buffers_read();
        let lowest = from.saturating_sub(MAX_SPAN.load(Ordering::Relaxed));
        for (_, entry) in map.range((lowest, 0)..(to, 0)) {
            if let Some(copy) = &entry.shadow
                && copy.start < to
                && from < copy.start + copy.len
                && let Some(view) = copy.verify.drop_over(from, to, kind)
            {
                gone.push(view);
            }
        }
    }
    gone.extend(crate::alias_verify::drop_windows(from, to, kind));
    for view in &gone {
        if let Some(hold) = &view.hold {
            crate::alias_physical::left(hold);
        }
    }
    (gone.len(), gone.iter().map(|s| s.len).sum())
}












mod copy_back_fast;

#[cfg(test)]
mod copy_back_bench;
#[cfg(test)]
mod parallel_copy_tests;
#[cfg(test)]
mod snapshot_bench;
#[cfg(test)]
mod widened_bench;

#[cfg(test)]
pub(crate) mod tests {
    #[allow(unused_imports)]
    use crate::watch::PAGE;
    use super::*;

    /// Lets go of the copies this thread's lookups keep ([`find`]'s cache),
    /// as a thread that ends does. A copy the title gave up stays alive in
    /// that cache, and its tracker with it, until the thread looks something
    /// up again: a test that frees the memory under it first leaves the
    /// guards naming pages another test may be given next.
    pub(crate) fn forget_lookups() {
        let kept = LOOKUP_CACHE.with(|cell| cell.borrow_mut().take());
        drop(kept);
    }




















    /// The widened-view tests make shadows of the same title addresses
    /// (from 0x1000), which the crate's widened views find by address: run
    /// in parallel, one test's shadows were patched into another's. Each
    /// test with a widened view at 0x1000 takes this first.
    static WIDENED_AT_0X1000: std::sync::Mutex<()> = std::sync::Mutex::new(());


















    /// Mark bits are handed out in runs and come back joined.
    #[test]
    fn mark_runs_are_reused_and_joined() {
        let mut m = Marks::default();
        assert_eq!((m.take(3), m.take(2)), (Some(0), Some(3)));
        m.give_back(0, 3);
        assert_eq!(m.take(1), Some(0), "first fit");
        m.give_back(3, 2);
        assert_eq!(m.free.iter().collect::<Vec<_>>(), [(&1, &4)], "3-4 joins the free 1-2");
        m.give_back(0, 1);
        assert_eq!(m.free.iter().collect::<Vec<_>>(), [(&0, &5)], "and 0 joins them");
        assert_eq!(m.take(5), Some(0));
        assert_eq!(pages(0x1_fff0, 0x20), 2, "a range across a page boundary");
        assert_eq!(pages(0x2_0000, 0x1_0000), 1);
    }

    const MIB: u64 = 1 << 20;

    fn entry(start: u64, len: u64) -> Entry {
        Entry {
            end: start + len,
            shadow: None,
        }
    }

    /// A 256 MiB parent with `children` 64 KiB buffers placed in its first
    /// part, as a heap's placed buffers.
    fn heap(base: u64, children: u64) -> BTreeMap<(u64, usize), Entry> {
        let mut map = BTreeMap::new();
        map.insert((base, 1), entry(base, 256 * MIB));
        for i in 0..children {
            map.insert((base + i * 0x10000, 100 + i as usize), entry(base + i * 0x10000, 0x10000));
        }
        map
    }

    #[test]
    fn a_parent_is_found_past_many_children() {
        let base = 0x10_0000_0000;
        let map = heap(base, 200);
        let span = 256 * MIB;
        // Past all 200 children (and the 64 entries looked at before).
        let at = base + 200 * 0x10000 + 0x100;
        assert_eq!(enclosing(&map, span, at, at + 16), Some((base, 1)));
        let first_64 = map.range(..=(at, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= at + 16);
        assert!(first_64.is_none(), "the parent is more than 64 entries back");
        // Near the parent's end.
        let at = base + 256 * MIB - 16;
        assert_eq!(enclosing(&map, span, at, at + 16), Some((base, 1)));
        // Inside a child: the child, the innermost.
        let at = base + 150 * 0x10000 + 8;
        assert_eq!(enclosing(&map, span, at, at + 8), Some((base + 150 * 0x10000, 250)));
        // Across two children: only the parent holds it.
        let at = base + 151 * 0x10000 - 8;
        assert_eq!(enclosing(&map, span, at, at + 16), Some((base, 1)));
        // Past the parent, and before it.
        let at = base + 256 * MIB;
        assert_eq!(enclosing(&map, span, at, at + 1), None);
        assert_eq!(enclosing(&map, span, base - 16, base + 16), None);
        // Longer than any buffer: none, without looking.
        assert_eq!(enclosing(&map, span, base, base + span + 1), None);
        assert_eq!(enclosing(&map, 0, base, base + 1), None);
    }

    #[test]
    fn registered_buffers_widen_the_search() {
        // High above anything a test maps; resource numbers no live
        // resource has.
        let base = 0x7f00_0000_0000;
        let len = 512 * MIB;
        register(1, base, len);
        for i in 0..100u64 {
            register(2 + i as usize, base + i * 0x1000, 0x1000);
        }
        assert!(MAX_SPAN.load(Ordering::Relaxed) >= len);
        let at = base + len - 64;
        let found = enclosing(&buffers(), MAX_SPAN.load(Ordering::Relaxed), at, at + 64);
        for i in 0..100u64 {
            unregister(2 + i as usize, base + i * 0x1000);
        }
        unregister(1, base);
        assert_eq!(found, Some((base, 1)));
        assert!(buffers().range((base, 0)..=(base + len, usize::MAX)).next().is_none());
    }

    #[test]
    fn loose_windows_are_reused_for_ranges_inside_them() {
        let w = loose_window_bytes();
        let base = 0x20_0000_0000;
        let mut windows = BTreeMap::new();
        windows.insert((base, w), "first");
        // A range across the next two windows got one of its own.
        windows.insert((base + w, 2 * w), "spanning");
        let span = 2 * w;
        let find = |address: u64, len: u64| enclosing_window(&windows, span, address, address + len).copied();
        assert_eq!(find(base, 1), Some("first"));
        assert_eq!(find(base + w - 16, 16), Some("first"));
        // Inside the spanning window, also in its second half.
        assert_eq!(find(base + w + 8, 64), Some("spanning"));
        assert_eq!(find(base + 2 * w + 8, 64), Some("spanning"));
        assert_eq!(find(base + 3 * w - 8, 8), Some("spanning"));
        // Across the first window's end: none holds it whole.
        assert_eq!(find(base + w - 8, 16), None);
        // Past every window, before them, longer than any.
        assert_eq!(find(base + 3 * w, 1), None);
        assert_eq!(find(base - 8, 4), None);
        assert_eq!(find(base, 3 * w), None);
    }


    #[test]
    fn loose_memory_must_be_committed() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // The null page and its guard area.
        assert!(loose(0, 16).is_none());
        assert!(loose(0x1000, 0x1010).is_none());
        assert!(loose(LOWEST_MAPPED - 1, LOWEST_MAPPED + 1).is_none());
        // Reserved, not committed.
        // SAFETY: a fresh reservation, released below.
        let p = unsafe { VirtualAlloc(std::ptr::null(), loose_window_bytes() as usize, MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(p, 0);
        assert!(loose(p + 64, p + 128).is_none());
        // SAFETY: our reservation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        // Too close to the top to round up to a window.
        assert!(loose(u64::MAX - 8, u64::MAX).is_none());
    }

    #[test]
    fn lookup_cache_switch_defaults_on_and_disables_with_zero() {
        use std::ffi::OsStr;
        assert!(lookup_cache_enabled_value(None));
        assert!(lookup_cache_enabled_value(Some(OsStr::new("1"))));
        assert!(lookup_cache_enabled_value(Some(OsStr::new(""))));
        assert!(!lookup_cache_enabled_value(Some(OsStr::new("0"))));
    }

    #[test]
    fn lookup_cache_hits_and_invalidates_on_register_and_unregister() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let len = 0x20000usize;
        // SAFETY: fresh committed range, freed below.
        let base = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        let outer_id = 0x7001usize;
        let inner_id = 0x7002usize;
        register(outer_id, base, len as u64);
        let Some(outer) = find(base + 0x1000, 256) else {
            unregister(outer_id, base);
            // SAFETY: our allocation.
            unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
            return;
        };
        let outer_hit = find(base + 0x1000, 256).expect("outer cache hit");
        assert!(Arc::ptr_eq(&outer, &outer_hit));

        // Registering an overlapping inner buffer without a shadow must invalidate
        // the cached outer hit on this thread.
        register(inner_id, base + 0x1000, 0x10000);
        let inner = find(base + 0x1000, 256).expect("inner shadow");
        assert!(!Arc::ptr_eq(&outer, &inner));

        // Unregistering the inner buffer restores the outer shadow.
        unregister(inner_id, base + 0x1000);
        let restored = find(base + 0x1000, 256).expect("restored outer shadow");
        assert!(Arc::ptr_eq(&outer, &restored));

        unregister(outer_id, base);
        // SAFETY: our allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }


    #[test]
    fn lookup_cache_does_not_keep_released_shadow_alive() {
        let base = 0x7000_2000_0000u64;
        let id = 0x7004usize;
        register(id, base, 0x10000);
        let Some(shadow) = find(base + 64, 64) else {
            unregister(id, base);
            return;
        };
        let weak = Arc::downgrade(&shadow);
        drop(shadow);
        unregister(id, base);
        assert_eq!(weak.strong_count(), 0, "TLS cache must not keep released shadow alive");
    }

    #[test]
    fn lookup_cache_concurrent_register_stays_coherent() {
        let base = 0x7000_3000_0000u64;
        let outer_id = 0x7005usize;
        let inner_id = 0x7006usize;
        register(outer_id, base, 0x20000);
        let Some(outer) = find(base + 0x1000, 64) else {
            unregister(outer_id, base);
            return;
        };
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let readers: Vec<_> = (0..4)
            .map(|_| {
                let done = done.clone();
                std::thread::spawn(move || {
                    while !done.load(Ordering::Relaxed) {
                        let _ = find(base + 0x1000, 64);
                    }
                    find(base + 0x1000, 64)
                })
            })
            .collect();

        for _ in 0..50 {
            register(inner_id, base + 0x1000, 0x10000);
            let _ = find(base + 0x1000, 64);
            unregister(inner_id, base + 0x1000);
        }
        // Leave inner registered as the final state and verify every reader converges to it.
        register(inner_id, base + 0x1000, 0x10000);
        let expected = find(base + 0x1000, 64).expect("final inner shadow");
        assert!(!Arc::ptr_eq(&outer, &expected));
        done.store(true, Ordering::Release);

        for r in readers {
            let seen = r.join().expect("reader thread").expect("final shadow");
            assert!(Arc::ptr_eq(&expected, &seen), "reader must not hold stale TLS entry");
        }
        unregister(inner_id, base + 0x1000);
        unregister(outer_id, base);
    }



    #[test]
    fn buffer_holding_interval_cache_matches_oracle() {
        let oracle = |address: u64, len: u64| -> Option<(u64, u64)> {
            let end = address.checked_add(len.max(1))?;
            let map = buffers_read();
            let lowest = end.saturating_sub(BIG_THRESHOLD);
            if lowest <= address
                && let Some(hit) = map
                    .range((lowest, 0)..=(address, usize::MAX))
                    .rev()
                    .find(|(_, e)| e.end >= end)
                    .map(|(k, e)| (k.0, e.end - k.0))
            {
                return Some(hit);
            }
            let big = BIG_BUFFERS.read().unwrap_or_else(|e| e.into_inner());
            let max_span = MAX_SPAN.load(Ordering::Relaxed);
            let big_low = end.saturating_sub(max_span);
            if big_low <= address {
                big.range((big_low, 0)..=(address, usize::MAX))
                    .rev()
                    .find(|&(_, &e)| e >= end)
                    .map(|(k, &e)| (k.0, e - k.0))
            } else {
                None
            }
        };

        let base = 0x5_0000_0000u64;
        let big_len = BIG_THRESHOLD + 0x10_0000;
        let regs = [
            (0x9001usize, base, big_len),                      // big parent
            (0x9002usize, base + 0x1000, 0x2000),              // nested small 1
            (0x9003usize, base + 0x1000, 0x4000),              // same-start larger small
            (0x9004usize, base + 0x3000, 0x1000),              // adjacent small
            (0x9005usize, base + 0x1_0000, 0x8000),            // separated small
            (0x9006usize, base + 0x1_4000, 0x2000),            // inner overlapping small
            (0x9007usize, base + big_len + 0x2000, 0x1000),    // past big parent
        ];
        for &(id, start, len) in &regs {
            register(id, start, len);
        }

        let probes = [
            (base.saturating_sub(0x100), 1),
            (base, 1),
            (base + 0x0800, 1),
            (base + 0x0fff, 1),
            (base + 0x0fff, 2),
            (base + 0x1000, 1),
            (base + 0x1000, 0x2000),
            (base + 0x1000, 0x2001),
            (base + 0x2fff, 1),
            (base + 0x2fff, 2),
            (base + 0x3000, 1),
            (base + 0x3fff, 1),
            (base + 0x4000, 1),
            (base + 0x4fff, 1),
            (base + 0x5000, 1),
            (base + 0x1_0000, 1),
            (base + 0x1_3fff, 1),
            (base + 0x1_3fff, 2),
            (base + 0x1_4000, 1),
            (base + 0x1_5fff, 1),
            (base + 0x1_6000, 1),
            (base + 0x1_7fff, 1),
            (base + 0x1_8000, 1),
            (base + big_len - 1, 1),
            (base + big_len, 1),
            (base + big_len + 0x1fff, 1),
            (base + big_len + 0x2000, 1),
            (base + big_len + 0x3000, 1),
        ];

        // Forward then backward twice to exercise both warm hits and boundary transitions.
        for _ in 0..2 {
            for &(addr, len) in &probes {
                assert_eq!(buffer_holding(addr, len), oracle(addr, len), "fwd addr={addr:#x} len={len}");
            }
            for &(addr, len) in probes.iter().rev() {
                assert_eq!(buffer_holding(addr, len), oracle(addr, len), "rev addr={addr:#x} len={len}");
            }
        }

        // Unregister one nested buffer and re-verify invalidation.
        unregister(0x9006usize, base + 0x1_4000);
        for &(addr, len) in &probes {
            assert_eq!(buffer_holding(addr, len), oracle(addr, len), "post-unreg addr={addr:#x} len={len}");
        }

        for &(id, start, _) in &regs {
            if id != 0x9006usize {
                unregister(id, start);
            }
        }
    }
}
