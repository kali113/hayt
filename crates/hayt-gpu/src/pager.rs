//! macOS port: the layer's allocator of streamed memory, in place of the
//! title's pager (`HAYT_PAGER_ARENA=1`, with `HAYT_MIPS_ON_CARD`; off
//! unless set).
//!
//! **What it replaces.** The title's pager hands streamed resources
//! address ranges in two windows (A for the CPU, B for the GPU) and maps
//! pool pages under them with page-mapping calls on its own copy queue.
//! Here the pool is one section of physical pages, 3,977 MiB as a Series S,
//! that the Metal backend wraps and keeps wired whole. With this the
//! windows are one arena of ordinary title memory and no pool is made: the
//! front end replaces the pager's entry points whole (`apps/hayt`
//! `pager.rs`) and they call this module. `xmem_pager_init` publishes the
//! arena as both windows, so every address the title derives from them
//! (window B to A and back) is the arena address itself; the title's own
//! windows stay reserved and idle. It can only stand with the title's mip
//! streaming replaced (`crate::mips`), which otherwise asks the pager's
//! allocator for ranges and maps pool pages under them.
//!
//! **The shapes.** As the title's pager hands them out:
//! - A chunk of over 61441 bytes gets a block of its own: 64 KiB pages, a
//!   power of two of them, aligned to the block's size, from a buddy
//!   allocator over its half's pages ([`Buddy`]); the lowest free address
//!   that fits is taken.
//! - A smaller chunk gets 4 KiB slots in a small page (one 64 KiB page of 16
//!   slots); a chunk of the CPU (a resource map's virtual chunk) and one of
//!   the GPU (a physical chunk) never share a page. The first run of free
//!   slots that fits is taken, in the lowest page that has one.
//! - A map with a page count (`small_pages`, the trim of its last virtual
//!   chunk) gives back all of that chunk but its first slots: its page
//!   becomes a small page whose first `small_pages` slots stay handed out.
//!
//! **The budget.** The title's counter `g_mem_stream_pool_used` is kept as
//! The title's pager keeps it, under the title's own lock
//! (`g_xmem_pager_lock`, through the title's lock functions): a block adds
//! its chunk's size rounded to 64 KiB at the map's success, a new small
//! page adds 64 KiB, a small page emptied takes it back. A map whose
//! estimate does not fit under `g_mem_stream_pool_budget` is refused and
//! sets `g_mem_stream_starved`; a new small page is refused when the
//! counter stands at the budget. The peak is kept.
//!
//! **Reads in flight.** The title's pager counts a block's users: a storage
//! read into a block holds it from its enqueue to its batch's poll, so a
//! block released meanwhile is not handed out again until the read is done.
//! Here a block or an emptied small page that a read the layer serves still
//! writes ([`read_enqueued`], [`read_finished`], told by the storage queue)
//! rests until it does not, and is looked at again before the next block is
//! taken.
//!
//! **Checks.** A wrong hand-out corrupts memory silently. Every hand-out is
//! taken from free space only, so two live ones cannot overlap; every
//! release is checked against what is live there (a block of that shape, or
//! slots all handed out), and one that does not match is refused and said
//! loudly ([`breach`]).
//!
//! **On Metal: the steps and the halves.** A D3D12 backend can
//! commit a block's pages at its hand-out and decommit them at its
//! release, where the card never reads the arena (its buffers there have
//! pieces of the layer's own). On Metal the GPU reads title memory in
//! place, through a Metal buffer over its pages, and a buffer per hand-out
//! would be ten thousand and more. So the arena is cut in steps of 2 MiB
//! ([`step_pages`]), and what is committed at once, with one buffer, is a
//! [`Piece`]: one step, or for a block of more than a step the steps its
//! chunk lies in, so that nothing handed out lies across two buffers (a
//! second GPU address of the same memory). Blocks of up to 2 MiB and small
//! pages share steps page by page ([`Shared`]): a step stays in memory whole
//! while one page of it is handed out, and a block of a power of two of
//! pages for a chunk that fills part of it kept the rest from everyone. A
//! piece that has stood empty for [`IDLE`] goes back to the system, but for
//! the newest [`keep_steps`], on a thread of the allocator's ([`reaper`]),
//! under no lock of the title's ([`commit_step`], [`decommit_step`]). A
//! hand-out that needs the range of an empty piece in another shape replaces
//! it at once only where that needs no wait ([`replaceable`]); else it takes
//! another place and the thread gives the piece back ([`Commit`]). Fresh
//! pages mapped over a range are the one way pages go back here: Wine makes
//! `MEM_RESET` and `DiscardVirtualMemory` a `madvise(MADV_DONTNEED)`, which
//! on macOS under Rosetta frees nothing.
//!
//! A piece's buffer is not in the GPU's memory until something hands it to
//! GPU work (`HAYT_METAL_LAZY_RESIDENCY`), so what the title never gives the
//! GPU is never wired; one that textures can be placed in
//! (`HAYT_DIRECT_TEXTURES`) is resident from the start.
//! The small steps, the shared ones and the empty ones kept are adapted from
//! earlier GPL-3.0-or-later projects (see NOTICE).
//!
//! The CPU's chunks come from the arena's lower half and the GPU's from its
//! upper half, each half with a buddy allocator of its own, not
//! one over all of it. A piece of the GPU's half shows the pages of a Metal
//! buffer of its own, as the pool's pages were shown in the title's
//! windows. A piece of the CPU's half is the title's own pages under a wrap
//! that is not resident until handed to GPU work, which most never are:
//! ordinary memory, not wired.
//!
//! Not here: pieces, ray-tracing structures' ends and
//! texture events at a release (this
//! line reads buffers in place and learns of a texture's end from the
//! title's release of its resource), and the automatic budget for small
//! cards.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering::{self, Relaxed}};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::cut_judge::CutJudge;

/// The pager's page and a small page's slot.
pub const PAGE: usize = 64 << 10;
const SLOT: usize = 4 << 10;
/// The smallest chunk that gets a block of its own (the title's
/// `xmem_pager_alloc_resource_map`: a chunk of 0 to 61441 bytes gets slots).
const BIG: u64 = 61442;
/// Orders of the buddy allocator: blocks of 1 to 2^MAX_ORDER pages.
const MAX_ORDER: usize = 20;

/// Where the title keeps what the allocator works with: offsets resolved to
/// addresses in its image.
#[derive(Clone, Copy, Debug)]
pub struct Title {
    /// `g_xmem_pager_lock` and the title's functions that take and give
    /// it (`fn(&lock)`).
    pub lock: usize,
    pub lock_fn: usize,
    pub unlock_fn: usize,
    /// `g_mem_stream_pool_used`, `g_mem_stream_pool_budget` (eight bytes
    /// each), `g_mem_stream_starved` (a byte) and the peak of the used
    /// count (eight bytes).
    pub used: usize,
    pub budget: usize,
    pub starved: usize,
    pub peak: usize,
    /// `g_mem_stream_category_budgets`: [`CATEGORIES`] budgets of eight
    /// bytes each.
    pub categories: usize,
}

/// The title's streaming categories, each with a budget of its own.
const CATEGORIES: usize = 10;

/// Where the title keeps the allocator's lock and counters ([`install`]).
static TITLE: OnceLock<Title> = OnceLock::new();
/// The pool budget the launch asked for, in bytes; 0 for the title's own
/// ([`install`], [`lower_budget`]).
static ASKED: AtomicU64 = AtomicU64::new(0);
/// The address destinations in the arena of the storage reads enqueued and
/// not finished (`hayt_hle` dstorage tells: [`read_enqueued`],
/// [`read_finished`]), and how many: with none nothing is locked.
// shortcut: a read dropped unrun (its queue closed) stays here, and a block
// it named rests for the run; the title closes no queue with reads waiting.
static READS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static READS_NOW: AtomicUsize = AtomicUsize::new(0);

/// The storage queue took a read whose destination is `len` bytes at the
/// address `at`.
pub fn read_enqueued(at: usize, len: usize) {
    if !in_arena(at, len) {
        return;
    }
    // `HAYT_DIRECT_TEXTURES`: a texture the GPU reads there ends before the read writes over it.
    if in_gpu_half(at) {
        crate::metal::direct::overwritten(at, len);
    }
    READS.lock().unwrap_or_else(|e| e.into_inner()).push((at, len));
    READS_NOW.fetch_add(1, Relaxed);
}

/// That read has run (or failed).
pub fn read_finished(at: usize, len: usize) {
    if READS_NOW.load(Relaxed) == 0 || !in_arena(at, len) {
        return;
    }
    let mut reads = READS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = reads.iter().position(|&r| r == (at, len)) {
        reads.swap_remove(i);
        READS_NOW.fetch_sub(1, Relaxed);
    }
}

/// Whether a storage read not finished writes `[at, at + len)`.
pub(crate) fn in_flight(at: usize, len: usize) -> bool {
    if READS_NOW.load(Relaxed) == 0 {
        return false;
    }
    let end = at.saturating_add(len.max(1));
    READS.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, n)| a < end && at < a.saturating_add(n.max(1)))
}
/// The arena's start and length, from [`open`].
static ARENA: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
/// The length of the reservation [`open`] was given, which the title is told as its windows'
/// size (the arena is its whole 64 KiB pages).
static RESERVED: AtomicUsize = AtomicUsize::new(0);

/// Whether `[at, at + len)` lies in the arena (none before [`open`]).
pub(crate) fn in_arena(at: usize, len: usize) -> bool {
    let (base, size) = (ARENA[0].load(Relaxed), ARENA[1].load(Relaxed));
    size != 0 && at >= base && at.checked_add(len).is_some_and(|end| end <= base + size)
}

/// Whether `at`, in the arena, lies in its GPU half (as [`State::new`] halves it).
fn in_gpu_half(at: usize) -> bool {
    let (base, pages) = (ARENA[0].load(Relaxed), (ARENA[1].load(Relaxed) / PAGE) as u32);
    at.wrapping_sub(base) >= half_of(pages) as usize * PAGE
}

/// The first page of the GPU's half of an arena of `pages`: a multiple of 32 MiB, the largest step, whatever the step is,
/// so that a large block of either half starts at a multiple of its own size (up to 32 MiB) as it did in steps of that.
fn half_of(pages: u32) -> u32 {
    const EDGE: u32 = (32 << 20) / PAGE as u32;
    pages / 2 / EDGE * EDGE
}

/// The address in the arena of `at`, which the title may name in its GPU window ([`WINDOW_B`]); any
/// other as it is.
pub(crate) fn arena_address(at: usize) -> usize {
    let (base, size, b) = (ARENA[0].load(Relaxed), ARENA[1].load(Relaxed), WINDOW_B.load(Relaxed));
    if b != 0 && at >= b && at - b < size { base + (at - b) } else { at }
}

/// The addresses the title may name the bytes at `at` by: in the arena, and in its GPU window (the
/// same where there is none).
pub(crate) fn names(at: usize) -> [usize; 2] {
    let at = arena_address(at);
    [at, if in_arena(at, 1) { in_window_b(at).unwrap_or(at) } else { at }]
}

/// mac (`HAYT_DIRECT_TEXTURES`): where the `len` bytes at `at` lie, if wholly in one committed piece
/// of the arena's GPU half in whose buffer textures can be placed.
pub(crate) fn placing(at: usize, len: usize) -> Option<crate::metal::direct::Place> {
    let at = arena_address(at);
    if !in_arena(at, len) {
        return None;
    }
    let (start, heap) = HEAPS.lock().unwrap_or_else(|e| e.into_inner()).range(..=at).next_back().map(|(&s, h)| (s, h.clone()))?;
    let offset = at - start;
    (heap.placing() && offset + len <= heap.size()).then_some(crate::metal::direct::Place { at, heap, offset })
}

/// Whether a texture still holds the buffer of the piece at `at` (`HAYT_DIRECT_TEXTURES`).
fn held(at: usize) -> bool {
    HEAPS.lock().unwrap_or_else(|e| e.into_inner()).get(&at).is_some_and(|h| Arc::strong_count(h) > 1)
}

/// The empty pieces kept for a texture in them when the reaper last looked.
static HELD_STEPS: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn held_steps() -> usize {
    HELD_STEPS.load(Relaxed)
}

/// Whether the title has memory at `at` handed out; none while the allocator is at work (nothing waits
/// for it here).
pub(crate) fn handed_out(at: usize) -> Option<bool> {
    let st = match STATE.try_lock() {
        Ok(st) => st,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    let Some(st) = st.as_ref() else { return Some(false) };
    let Some(page) = st.page_of(arena_address(at)) else { return Some(false) };
    let slot = (arena_address(at) - st.address(page)) / SLOT;
    let small = st.small.get(&page).is_some_and(|s| s.used & 1 << slot != 0);
    Some(small || st.blocks.range(..=page).next_back().is_some_and(|(&first, b)| page < first + st.held(b.order as usize, b.committed)))
}

/// The front end replaced the pager's entry points; `title` is where the
/// title keeps its lock and counters, `budget` the pool budget the launch
/// asked for in place of the title's ([`lower_budget`]). Call before the
/// title runs.
pub fn install(title: Title, budget: Option<u64>) {
    let _ = TITLE.set(title);
    ASKED.store(budget.unwrap_or(0), Relaxed);
    INSTALLED.store(true, Relaxed);
}

/// Whether the allocator stands in the pager's place ([`install`]).
pub fn on() -> bool {
    INSTALLED.load(Relaxed)
}
static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Where the title's pool budget came from: [`BUDGET_TITLES`] until
/// [`lower_budget`] lowers it.
static BUDGET_FROM: AtomicU8 = AtomicU8::new(BUDGET_TITLES);
const BUDGET_TITLES: u8 = 0;
const BUDGET_ASKED: u8 = 1;
const BUDGET_ELASTIC: u8 = 2;

/// The baseline pool budget (after `HAYT_STREAM_BUDGET` if any) and category
/// budgets captured at [`lower_budget`], used by elastic headroom scaling.
static BUDGET_BASE: AtomicU64 = AtomicU64::new(0);
static BASE_CATEGORIES: Mutex<[u64; CATEGORIES]> = Mutex::new([0; CATEGORIES]);
static LAST_BUDGET_FRAME: AtomicU64 = AtomicU64::new(0);

/// [`BUDGET_FROM`] in words, for the refusal line.
fn budget_from(from: u8) -> &'static str {
    match from {
        BUDGET_ASKED => "asked for at launch",
        BUDGET_ELASTIC => "adjusted for memory headroom",
        _ => "the title's own",
    }
}

/// Captures the effective baseline pool and category budgets after launch-time
/// lowering so elastic headroom scaling can shrink and restore them cleanly.
fn record_base_budgets(t: &Title, current: u64) {
    if current == 0 {
        return;
    }
    let mut cats = [0u64; CATEGORIES];
    for (i, slot) in cats.iter_mut().enumerate() {
        let at = (t.categories + i * 8) as *const u64;
        // SAFETY: the title's category budget table in its mapped image.
        *slot = unsafe { at.read_volatile() };
    }
    *BASE_CATEGORIES.lock().unwrap_or_else(|e| e.into_inner()) = cats;
    BUDGET_BASE.store(current, Ordering::Release);
}

#[cfg(any(windows, test))]
const ELASTIC_SHRINK_STEP: u64 = 64 << 20;
#[cfg(any(windows, test))]
const ELASTIC_GROW_STEP: u64 = 32 << 20;
#[cfg(any(windows, test))]
const ELASTIC_GROW_HEADROOM: u64 = 256 << 20;
#[cfg(any(windows, test))]
const ELASTIC_MIN_FLOOR: u64 = 512 << 20;
#[cfg(any(windows, test))]
const ELASTIC_LIVE_CUSHION: u64 = 128 << 20;

#[cfg(windows)]
fn elastic_budget_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAYT_ELASTIC_STREAM_BUDGET").as_deref() != Ok("0"))
}

/// Computes the next elastic stream-pool budget given the baseline `base`,
/// current pool budget `current`, live title stream usage `title_used`, and
/// Metal device usage `dev_used` vs governor `target`.
///
/// Keeps a 128 MiB streaming cushion above `title_used` (clamped to `base`).
/// If `current` was shrunk during a temporary low-usage dip and `title_used`
/// later rises, lifts `current` back up to the live floor even while
/// `dev_used` remains near or over `target` so streaming cannot lock out.
#[cfg(any(windows, test))]
fn next_elastic_budget(base: u64, current: u64, title_used: u64, dev_used: u64, target: u64) -> u64 {
    let live_floor = title_used.saturating_add(ELASTIC_LIVE_CUSHION).min(base) & !0xFFFF;
    let floor = ELASTIC_MIN_FLOOR
        .min(base)
        .max((base / 2) & !0xFFFF)
        .max(live_floor);
    if current < floor {
        return floor;
    }
    if dev_used > target {
        current.saturating_sub(ELASTIC_SHRINK_STEP).max(floor) & !0xFFFF
    } else if dev_used.saturating_add(ELASTIC_GROW_HEADROOM) <= target && current < base {
        current.saturating_add(ELASTIC_GROW_STEP).min(base) & !0xFFFF
    } else {
        current
    }
}

/// Adjusts the title's stream pool budget elastically based on Metal governor
/// headroom so the title throttles streaming before hitting macOS working-set
/// limits, and steps back up smoothly once headroom recovers.
/// Cuts that do not bring the device's use down stop for a while, and the
/// budget grows back meanwhile ([`crate::cut_judge`]).
/// Set `HAYT_ELASTIC_STREAM_BUDGET=0` to disable elastic shrinking while
/// keeping `HAYT_METAL_GOVERNOR=1` texture/RT eviction active.
#[cfg(windows)]
pub(crate) fn adjust_budget_for_headroom(frame: u64, used: u64, target: u64) {
    const GROW_EVERY_FRAMES: u64 = 30;
    const SHRINK_EVERY_FRAMES: u64 = 5;

    if !elastic_budget_enabled() {
        return;
    }
    let base = BUDGET_BASE.load(Ordering::Acquire);
    if base == 0 || target == 0 {
        return;
    }
    let Some(t) = TITLE.get() else {
        return;
    };
    // SAFETY: the title's pool budget and live stream usage, eight bytes each in its mapped image.
    let current = unsafe { (t.budget as *const u64).read_volatile() };
    let title_used = unsafe { (t.used as *const u64).read_volatile() };
    static JUDGE: Mutex<CutJudge> = Mutex::new(CutJudge::new());
    let mut judge = JUDGE.lock().unwrap_or_else(|e| e.into_inner());
    let (verdict, freed_little) = judge.look(frame, used, title_used, Instant::now());
    if let Some(m) = freed_little {
        tracing::info!(
            "streamed memory: {} MiB less budget brought Metal's use down by {} MiB only: the budget grows back, no \
             cuts for {} frames or {} s",
            m.cut >> 20,
            m.fell >> 20,
            m.frames,
            m.time.as_secs()
        );
    }
    let next = next_elastic_budget(base, current, title_used, used, target);
    let next = verdict.budget(base, current, next, used > target, ELASTIC_GROW_STEP);
    if next == current {
        return;
    }
    let live_floor = title_used.saturating_add(ELASTIC_LIVE_CUSHION).min(base) & !0xFFFF;
    let rescue = current < live_floor;
    if !rescue {
        let last = LAST_BUDGET_FRAME.load(Relaxed);
        let interval = if next < current { SHRINK_EVERY_FRAMES } else { GROW_EVERY_FRAMES };
        if frame < last.saturating_add(interval) {
            return;
        }
    }
    LAST_BUDGET_FRAME.store(frame, Relaxed);
    if next < current {
        judge.note(frame, used, title_used, current - next);
    }
    drop(judge);
    let cats = *BASE_CATEGORIES.lock().unwrap_or_else(|e| e.into_inner());
    let _lock = Locked::take();
    for (i, &base_cat) in cats.iter().enumerate() {
        let at = (t.categories + i * 8) as *mut u64;
        let scaled = ((u128::from(base_cat) * u128::from(next) / u128::from(base)) as u64) & !0xFFFF;
        // SAFETY: the title's category budgets in its mapped image, under the pager lock.
        unsafe { at.write_volatile(scaled) };
    }
    // SAFETY: the title's pool budget in its mapped image, under the pager lock.
    unsafe { (t.budget as *mut u64).write_volatile(next) };
    if next < base {
        BUDGET_FROM.store(BUDGET_ELASTIC, Relaxed);
    } else {
        BUDGET_FROM.store(if ASKED.load(Relaxed) != 0 { BUDGET_ASKED } else { BUDGET_TITLES }, Relaxed);
    }
    if next > current {
        notify_freed(true, FreedSlots::default());
    }
}

/// The budget the launch asked for (`HAYT_STREAM_BUDGET`) takes the place
/// of the title's, with the category budgets lowered in its ratio (as
/// `hayt_loader::stream_budget` does at the title's own pager init, which
/// is not run here). Called from [`open`]: the title's init calls the
/// pager's init right after it has set the budgets, and no hand-out comes
/// before it. Only lower: one at or above the title's leaves the title's.
fn lower_budget() {
    let t = title();
    // SAFETY: the title's pool budget, eight bytes in its mapped image.
    let own = unsafe { (t.budget as *const u64).read_volatile() };
    let asked = ASKED.load(Relaxed) & !0xFFFF;
    if asked == 0 {
        record_base_budgets(t, own);
        return;
    }
    if own == 0 || asked >= own {
        tracing::warn!(
            asked_mb = asked >> 20,
            title_mb = own >> 20,
            "streamed memory: the budget asked for (HAYT_STREAM_BUDGET) is not below the title's, which stays"
        );
        record_base_budgets(t, own);
        return;
    }
    for i in 0..CATEGORIES {
        let at = (t.categories + i * 8) as *mut u64;
        // SAFETY: the title's ten budgets, eight bytes each, in its mapped
        // image; its init thread is in the pager's init and nothing reads
        // them before a hand-out.
        unsafe { at.write_volatile(((u128::from(at.read_volatile()) * u128::from(asked) / u128::from(own)) as u64) & !0xFFFF) };
    }
    // SAFETY: the title's pool budget, as above.
    unsafe { (t.budget as *mut u64).write_volatile(asked) };
    BUDGET_FROM.store(BUDGET_ASKED, Relaxed);
    record_base_budgets(t, asked);
    tracing::info!(
        "streamed memory: the title's pool budget lowered from {} MB to {} MB (HAYT_STREAM_BUDGET), its category \
         budgets in the same ratio",
        own >> 20,
        asked >> 20
    );
}

/// The arena `[base, base + len)` was reserved (in place of
/// `xmem_pager_init`): hand-outs come from it from now on.
///
/// mac: `direct`: the reservation is one the runtime committed whole for
/// Metal buffers' pages to be shown in; then the GPU's half shows such
/// buffers ([`commit_step`]). Else it is only reserved, and every step is
/// The title's own pages committed and wrapped.
///
/// mac: `window_b`: a second reservation of the same kind and size, which
/// The title is told as its GPU window (0: none, the arena is both
/// windows). A step of the GPU's half then shows its Metal
/// buffer at both addresses, as the pool's pages were shown in both
/// windows. With one window for both the title runs in a mode this line
/// had never run it in (its code tests whether the windows are one in more
/// places than the replaced functions), and it went to a black screen again
/// and again.
pub fn open(base: usize, len: usize, direct: bool, window_b: usize) {
    DIRECT.store(direct, Relaxed);
    WINDOW_B.store(if direct { window_b } else { 0 }, Relaxed);
    let pages = (len / PAGE) as u32;
    RESERVED.store(len, Relaxed);
    ARENA[0].store(base, Relaxed);
    ARENA[1].store(pages as usize * PAGE, Relaxed);
    *state() = Some(State::new(base, pages));
    lower_budget();
    if let Err(e) = std::thread::Builder::new().name("hayt pager steps".into()).spawn(reaper) {
        tracing::error!(%e, "streamed memory: no thread to give the arena's empty steps back; they stay committed");
    }
    tracing::info!(
        base = format_args!("{base:#x}"),
        len = format_args!("{:#x}", pages as usize * PAGE),
        direct,
        "streamed memory: the layer's allocator serves the pager's hand-outs from this arena (both of the pager's \
         windows; HAYT_PAGER_ARENA), the CPU's chunks from its lower half, the GPU's from its upper; no pool is made"
    );
}

/// The arena of `len` bytes could not be reserved: the pager's windows
/// stay unset (said).
pub fn not_reserved(len: usize) {
    tracing::error!(
        len = format_args!("{len:#x}"),
        "streamed memory: the arena could not be reserved; the pager's windows stay unset"
    );
}

fn title() -> &'static Title {
    TITLE.get().expect("the allocator is installed before the title runs")
}

/// The title's lock, held while this lives.
struct Locked(&'static Title);

impl Locked {
    fn take() -> Locked {
        Locked::of(title())
    }

    /// The lock of `t`, taken (none where it names no lock function: tests).
    fn of(t: &'static Title) -> Locked {
        if t.lock_fn != 0 {
            // SAFETY: the title's lock function on its lock, as its pager calls it.
            let lock: extern "system" fn(usize) = unsafe { std::mem::transmute(t.lock_fn) };
            lock(t.lock);
        }
        Locked(t)
    }
}

impl Drop for Locked {
    fn drop(&mut self) {
        if self.0.unlock_fn != 0 {
            // SAFETY: as above.
            let unlock: extern "system" fn(usize) = unsafe { std::mem::transmute(self.0.unlock_fn) };
            unlock(self.0.lock);
        }
    }
}

impl Locked {
    fn used(&self) -> u64 {
        // SAFETY: the title's counter, eight bytes in its image; written
        // under the lock this holds.
        unsafe { (self.0.used as *const u64).read_volatile() }
    }
    fn set_used(&self, v: u64) {
        // SAFETY: as above.
        unsafe { (self.0.used as *mut u64).write_volatile(v) }
    }
    fn budget(&self) -> u64 {
        // SAFETY: as above.
        unsafe { (self.0.budget as *const u64).read_volatile() }
    }
    fn starve(&self) {
        // SAFETY: the title's flag, a byte in its image.
        unsafe { (self.0.starved as *mut u8).write_volatile(1) }
    }
    fn peak(&self) {
        let used = self.used();
        // SAFETY: the title's peak, eight bytes in its image.
        unsafe {
            let peak = self.0.peak as *mut u64;
            if peak.read_volatile() < used {
                peak.write_volatile(used);
            }
        }
    }
}

/// What a block was handed out for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// A resource map's virtual chunk: the CPU's.
    Cpu,
    /// A physical chunk: the GPU's.
    Gpu,
}

#[derive(Clone, Copy, Debug)]
struct Block {
    order: u8,
    kind: Kind,
    /// Its first pages that are committed: its chunk's.
    committed: u32,
}

/// A small page: whether it holds GPU chunks, and which of its 16 slots are
/// handed out.
#[derive(Clone, Copy, Debug)]
struct Small {
    gpu: bool,
    used: u16,
}

/// The longest run of free slots in a small page's bitmap: its start and
/// length.
fn longest_free(used: u16) -> (u32, u32) {
    let (mut best, mut at, mut run) = ((0, 0), 0, 0);
    for slot in 0..16 {
        if used >> slot & 1 == 0 {
            if run == 0 {
                at = slot;
            }
            run += 1;
            if run > best.1 {
                best = (at, run);
            }
        } else {
            run = 0;
        }
    }
    best
}

/// The first run of `n` free slots in a small page's bitmap.
fn first_fit(used: u16, n: u32) -> Option<u32> {
    let mask = ((1u32 << n) - 1) as u16;
    (0..=16 - n).find(|&slot| used & (mask << slot) == 0)
}

/// The buddy allocator over the arena's pages: free blocks by order, each
/// at a page aligned to its size.
struct Buddy {
    free: Vec<BTreeSet<u32>>,
}

impl Buddy {
    fn new(pages: u32) -> Buddy {
        let mut free = vec![BTreeSet::new(); MAX_ORDER + 1];
        let mut at = 0u32;
        while at < pages {
            let order = (0..=MAX_ORDER as u32)
                .rev()
                .find(|&k| at % (1 << k) == 0 && at as u64 + (1u64 << k) <= pages as u64)
                .unwrap_or(0);
            free[order as usize].insert(at);
            at += 1 << order;
        }
        Buddy { free }
    }

    /// A block of 2^`order` pages: the lowest free one that fits.
    fn take(&mut self, order: usize) -> Option<u32> {
        let (mut k, at) =
            (order..=MAX_ORDER).filter_map(|k| Some((k, *self.free[k].first()?))).min_by_key(|&(_, at)| at)?;
        self.free[k].remove(&at);
        while k > order {
            k -= 1;
            self.free[k].insert(at + (1 << k));
        }
        Some(at)
    }

    fn give(&mut self, mut at: u32, mut order: usize) {
        while order < MAX_ORDER {
            let buddy = at ^ (1 << order);
            if !self.free[order].remove(&buddy) {
                break;
            }
            at = at.min(buddy);
            order += 1;
        }
        self.free[order].insert(at);
    }
}

/// The order of the block for `bytes`: the power of two of pages that holds
/// them.
fn order_for(bytes: u64) -> usize {
    let pages = bytes.div_ceil(PAGE as u64).max(1);
    pages.next_power_of_two().trailing_zeros() as usize
}

fn round64k(bytes: u64) -> u64 {
    bytes.wrapping_add(0xFFFF) & !0xFFFF
}

/// mac: the pages of a step, the grain the arena is committed in ([`Piece`]): `HAYT_ARENA_STEP_MB`, a power of two
/// from 1 to 32 MiB, 2 unless set. A step stays in memory whole while one page of it is handed out; the earlier
/// projects measured (16 GB Mac, one drive each) 2650 MB held in steps of 2 MiB against 3090 in steps of 32.
fn step_pages() -> u32 {
    static PAGES: OnceLock<u32> = OnceLock::new();
    *PAGES.get_or_init(|| step_asked(std::env::var("HAYT_ARENA_STEP_MB").ok().as_deref()))
}

/// `HAYT_ARENA_STEP_MB` as pages; what is no power of two from 1 to 32 is 2 MiB.
fn step_asked(value: Option<&str>) -> u32 {
    let mb = value.and_then(|v| v.trim().parse::<u32>().ok()).filter(|mb| mb.is_power_of_two() && *mb <= 32);
    mb.unwrap_or(2) * ((1 << 20) / PAGE) as u32
}

/// mac: how long a piece stands with no page handed out before it goes back
/// to the system ([`reaper`]).
const IDLE: std::time::Duration = std::time::Duration::from_secs(2);

/// mac: how many empty steps stay committed for the next hand-outs instead of going back after [`IDLE`]:
/// `HAYT_ARENA_KEEP_MB`, 128 unless set (`HardwarePolicy`: more with more memory). With small steps driving gives
/// memory back and takes it again within seconds, and each commit is made under the title's lock.
fn keep_steps() -> usize {
    let mb: usize = std::env::var("HAYT_ARENA_KEEP_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(128);
    mb.min(1 << 20) * (1 << 20) / (step_pages() as usize * PAGE)
}

/// mac: the pieces of 2 MiB (a step's, if that is smaller) that blocks of up to that size and small pages share page by
/// page, by their first page, with the pages handed out in each. A block still starts at a multiple of its power of two
/// of pages, and takes its chunk's pages only. The fullest piece it fits in is taken, so that the emptier ones run
/// empty and go back, and a new one of the buddy allocator's only if none has room.
#[derive(Default)]
struct Shared {
    used: BTreeMap<u32, u32>,
}

impl Shared {
    fn bits(pages: u32) -> u32 {
        u32::MAX >> (32 - pages)
    }

    /// Where `pages` pages (1 to 2^`order`) at a multiple of 2^`order` fit in a piece of `size` pages.
    fn fit(used: u32, size: u32, order: usize, pages: u32) -> Option<u32> {
        (0..size).step_by(1 << order).find(|&at| used & Self::bits(pages) << at == 0)
    }

    fn take(&mut self, size: u32, order: usize, pages: u32) -> Option<u32> {
        let room = |(&first, &used): (&u32, &u32)| Some((first, used.count_ones(), Self::fit(used, size, order, pages)?));
        // Of equally full ones the lowest.
        let (first, _, at) =
            self.used.iter().filter_map(room).max_by_key(|&(first, full, _)| (full, std::cmp::Reverse(first)))?;
        *self.used.get_mut(&first)? |= Self::bits(pages) << at;
        Some(first + at)
    }

    /// The pages go back; true if the piece from `first` is empty by that, and gone from here.
    fn give(&mut self, first: u32, page: u32, pages: u32) -> bool {
        let Some(used) = self.used.get_mut(&first) else { return false };
        *used &= !(Self::bits(pages) << (page - first));
        let empty = *used == 0;
        if empty {
            self.used.remove(&first);
        }
        empty
    }
}

/// mac: the places a hand-out tries when the lowest one is over a piece that cannot be used now ([`Commit::Busy`]).
const TRIES: usize = 8;

/// mac: what [`State::commit`] did with a hand-out's pages.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Commit {
    Done,
    /// The place holds a piece that is being decommitted, or an empty one of another shape that cannot be
    /// replaced yet: another place may do.
    Busy,
    /// The host would not give or take back the memory.
    Refused,
}

/// mac: a run of steps committed at once, which has one buffer.
#[derive(Clone, Copy)]
struct Piece {
    steps: u32,
    /// Its pages handed out (or resting).
    live: u32,
    decommitting: bool,
    /// Since when it has had none handed out.
    idle: Option<std::time::Instant>,
    /// It stood in the way of a hand-out: it goes back with the next round, idle or kept as it may be.
    wanted: bool,
}

struct State {
    base: usize,
    pages: u32,
    /// mac: the first page of the GPU's half; the CPU's is `[0, half)`.
    half: u32,
    /// The halves' allocators (CPU, GPU), each over its own pages from 0.
    buddy: [Buddy; 2],
    /// mac: the pages of a step ([`step_pages`]) and the empty steps kept ([`keep_steps`]).
    grain: u32,
    keep: usize,
    /// mac: the shared pieces of the halves (CPU, GPU).
    shared: [Shared; 2],
    /// mac: what is committed, by its first step.
    pieces: BTreeMap<u32, Piece>,
    /// mac: how a piece is committed and wrapped, and unwrapped and
    /// decommitted ([`commit_step`], [`decommit_step`]; tests count instead);
    /// `reshaper`: the same with no wait for the GPU ([`reshape_step`]),
    /// for the pieces `replaceable` names ([`replaceable`]).
    committer: fn(usize, usize, bool) -> bool,
    decommitter: fn(usize, usize) -> bool,
    reshaper: fn(usize, usize) -> bool,
    replaceable: fn(usize) -> bool,
    /// Live blocks by first page.
    blocks: BTreeMap<u32, Block>,
    /// Small pages by page, and per class (CPU 0, GPU 1) and longest free
    /// run (1 to 16) the pages that have it.
    small: BTreeMap<u32, Small>,
    runs: [[BTreeSet<u32>; 17]; 2],
    /// Blocks given back while a storage read still wrote them (first
    /// page, order and committed pages): free again once it does not
    /// ([`State::settle`]).
    resting: Vec<(u32, usize, u32)>,
    /// What is handed out, by the allocator's own count: blocks of chunks
    /// (their chunks' bytes rounded to 64 KiB), small pages (64 KiB each).
    counted: u64,
}

/// Settles resting blocks in place, keeping the vector's allocation for later waits.
fn settle_resting(
    resting: &mut Vec<(u32, usize, u32)>,
    mut written: impl FnMut(u32, usize, u32) -> bool,
    mut release: impl FnMut(u32, usize, u32),
) {
    let mut i = 0;
    while i < resting.len() {
        let (page, order, committed) = resting[i];
        if written(page, order, committed) {
            i += 1;
        } else {
            // Resting ranges are independent; their order does not affect release.
            resting.swap_remove(i);
            release(page, order, committed);
        }
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

impl State {
    fn new(base: usize, pages: u32) -> State {
        // The halves meet on a step's edge.
        let grain = step_pages();
        let half = half_of(pages);
        State {
            base,
            pages,
            half,
            buddy: [Buddy::new(half), Buddy::new(pages - half)],
            grain,
            keep: keep_steps(),
            shared: Default::default(),
            pieces: BTreeMap::new(),
            committer: commit_step,
            decommitter: decommit_step,
            reshaper: reshape_step,
            replaceable,
            blocks: BTreeMap::new(),
            small: BTreeMap::new(),
            runs: std::array::from_fn(|_| std::array::from_fn(|_| BTreeSet::new())),
            resting: Vec::new(),
            counted: 0,
        }
    }

    /// A block of 2^`order` pages of the half (the GPU's or the CPU's): the
    /// lowest free one that fits.
    fn take(&mut self, order: usize, gpu: bool) -> Option<u32> {
        let at = self.buddy[usize::from(gpu)].take(order)?;
        Some(if gpu { at + self.half } else { at })
    }

    /// The block at `page` goes back to its half's free ones.
    fn free(&mut self, page: u32, order: usize) {
        if page >= self.half {
            self.buddy[1].give(page - self.half, order);
        } else {
            self.buddy[0].give(page, order);
        }
    }

    /// The pages of a shared piece, which lies in one step.
    fn shared_pages(&self) -> u32 {
        self.grain.min(32)
    }

    fn shares(&self, order: usize) -> bool {
        1u32 << order <= self.shared_pages()
    }

    /// The pages a block of 2^`order` pages keeps from others: its chunk's `committed` ones in a shared piece, else all.
    fn held(&self, order: usize, committed: u32) -> u32 {
        if self.shares(order) { committed } else { 1 << order }
    }

    /// Room for a block of 2^`order` pages with a chunk of `committed`: in a shared piece, or one of its own.
    fn take_room(&mut self, order: usize, committed: u32, gpu: bool) -> Option<u32> {
        if !self.shares(order) {
            return self.take(order, gpu);
        }
        let size = self.shared_pages();
        if let Some(page) = self.shared[usize::from(gpu)].take(size, order, committed) {
            return Some(page);
        }
        let first = self.take(size.trailing_zeros() as usize, gpu)?;
        self.shared[usize::from(gpu)].used.insert(first, Shared::bits(committed));
        Some(first)
    }

    /// The room of such a block goes back.
    fn free_room(&mut self, page: u32, order: usize, committed: u32) {
        if !self.shares(order) {
            return self.free(page, order);
        }
        // The halves meet on a step's edge, so a shared piece starts at a multiple of its pages in both.
        let first = page / self.shared_pages() * self.shared_pages();
        if self.shared[usize::from(page >= self.half)].give(first, page, committed) {
            self.free(first, self.shared_pages().trailing_zeros() as usize);
        }
    }

    /// Takes a room a hand-out cannot use now out of the way until it has its place: the whole step of a shared
    /// piece that holds nothing else, so that no other room in it is tried. What [`State::give_back`] takes.
    fn set_aside(&mut self, page: u32, order: usize, committed: u32) -> (u32, usize, u32) {
        if self.shares(order) {
            let size = self.shared_pages();
            let first = page / size * size;
            let shared = &mut self.shared[usize::from(page >= self.half)];
            if shared.used.get(&first) == Some(&(Shared::bits(committed) << (page - first))) {
                shared.used.remove(&first);
                // No committed pages: a block of the buddy allocator's.
                return (first, size.trailing_zeros() as usize, 0);
            }
        }
        (page, order, committed)
    }

    /// A room set aside goes back.
    fn give_back(&mut self, (page, order, committed): (u32, usize, u32)) {
        if committed == 0 {
            self.free(page, order);
        } else {
            self.free_room(page, order, committed);
        }
    }

    /// Room for a block of 2^`order` pages with a chunk of `committed`, its pages committed: the lowest such place,
    /// or where that one is busy the next, up to [`TRIES`] of them. None (nothing taken) if there is none.
    fn place(&mut self, order: usize, committed: u32, gpu: bool) -> Option<u32> {
        let mut aside = Vec::new();
        let mut placed = None;
        for _ in 0..TRIES {
            let Some(page) = self.take_room(order, committed, gpu) else { break };
            match self.commit(page, committed) {
                Commit::Done => {
                    placed = Some(page);
                    break;
                }
                Commit::Busy => aside.push(self.set_aside(page, order, committed)),
                Commit::Refused => {
                    self.free_room(page, order, committed);
                    break;
                }
            }
        }
        for room in aside {
            self.give_back(room);
        }
        placed
    }

    fn address(&self, page: u32) -> usize {
        self.base + page as usize * PAGE
    }

    /// The arena page of `address`, if it lies in the arena.
    fn page_of(&self, address: usize) -> Option<u32> {
        let off = address.checked_sub(self.base)?;
        let page = (off / PAGE) as u32;
        (page < self.pages).then_some(page)
    }

    /// Whether a storage read still writes one of the `pages` pages from
    /// `page`. Asks the scheduler's destination index with the allocator's
    /// lock held: counted, with its time.
    fn written_at(base: usize, page: u32, pages: u32) -> bool {
        add(IN_FLIGHT_ASKS, 1);
        in_flight(base + page as usize * PAGE, pages as usize * PAGE)
    }

    /// A block nothing holds any more, its first `committed` pages
    /// committed, goes back to the free ones and its pages to the system,
    /// unless a storage read still writes it: then it rests as it is.
    fn give(&mut self, page: u32, order: usize, committed: u32) {
        if Self::written_at(self.base, page, self.held(order, committed)) {
            self.resting.push((page, order, committed));
            add(RESTED, 1);
        } else {
            self.decommit(page, committed);
            self.free_room(page, order, committed);
        }
    }

    /// The resting blocks whose reads are done go back to the free ones.
    fn settle(&mut self) {
        if self.resting.is_empty() {
            return;
        }
        let base = self.base;
        let mut resting = std::mem::take(&mut self.resting);
        let mut done = Vec::new();
        let written = |page, order, committed| Self::written_at(base, page, self.held(order, committed));
        settle_resting(&mut resting, written, |page, order, committed| done.push((page, order, committed)));
        self.resting = resting;
        for (page, order, committed) in done {
            self.decommit(page, committed);
            self.free_room(page, order, committed);
        }
    }

    /// The range of `steps` steps from `first` in the arena.
    fn piece_range(&self, first: u32, steps: u32) -> (usize, usize) {
        let step = self.grain as usize * PAGE;
        let from = first as usize * step;
        (self.base + from, (steps as usize * step).min(self.pages as usize * PAGE - from))
    }

    /// The pieces the steps `[from, to)` touch, by their first step.
    fn pieces_in(&self, from: u32, to: u32) -> Vec<(u32, Piece)> {
        let before = self.pieces.range(..from).next_back().filter(|&(&first, p)| first + p.steps > from);
        before.into_iter().chain(self.pieces.range(from..to)).map(|(&first, &p)| (first, p)).collect()
    }

    /// A piece that is not committed yet: `steps` steps from `first`, with nothing handed out. False if the host
    /// refused.
    fn add_piece(&mut self, first: u32, steps: u32) -> bool {
        let (at, len) = self.piece_range(first, steps);
        if !(self.committer)(at, len, first * self.grain >= self.half) {
            return false;
        }
        let piece = Piece { steps, live: 0, decommitting: false, idle: Some(std::time::Instant::now()), wanted: false };
        self.pieces.insert(first, piece);
        IDLE_PIECES.fetch_add(1, Relaxed);
        note_piece(first, steps, true);
        add(COMMITS, 1);
        COMMITTED.fetch_add(len as u64, Relaxed);
        true
    }

    /// The piece at `first` went back to the system.
    fn drop_piece(&mut self, first: u32) {
        let Some(p) = self.pieces.remove(&first) else { return };
        note_piece(first, p.steps, false);
        add(DECOMMITS, 1);
        COMMITTED.fetch_sub(self.piece_range(first, p.steps).1 as u64, Relaxed);
    }

    /// Counts `pages` pages from `page`, which a hand-out takes from the
    /// free ones, as handed out, in one piece that holds them all: the one
    /// there, or a new one of just the steps they lie in, the empty ones over
    /// those going first (mac: not the pages themselves). Unless done,
    /// nothing is counted. Busy: nothing is changed either, but the empty
    /// ones in the way that cannot be replaced yet are marked for the reaper.
    fn commit(&mut self, page: u32, pages: u32) -> Commit {
        let (from, to) = (page / self.grain, (page + pages).div_ceil(self.grain));
        let there = self.pieces_in(from, to);
        if there.iter().any(|(_, p)| p.decommitting) {
            return Commit::Busy;
        }
        // One in use that holds them all, or an empty one of just these steps, stays as it is.
        let holds = |&(first, p): &(u32, Piece)| {
            if p.live != 0 { first <= from && first + p.steps >= to } else { first == from && p.steps == to - from }
        };
        let kept = match there.as_slice() {
            [one] if holds(one) => Some(one.0),
            _ => None,
        };
        let first = match kept {
            Some(first) => first,
            None => {
                // A piece in use that holds only some of them cannot be: the buddy allocator's blocks are aligned.
                let mut busy = false;
                for &(first, p) in &there {
                    if p.live != 0 {
                        busy = true;
                    } else if !(self.replaceable)(self.piece_range(first, p.steps).0) {
                        busy = true;
                        if let Some(p) = self.pieces.get_mut(&first) {
                            p.wanted = true;
                        }
                    }
                }
                if busy {
                    return Commit::Busy;
                }
                for &(first, p) in &there {
                    let (at, len) = self.piece_range(first, p.steps);
                    let gone = (self.reshaper)(at, len);
                    // Forgotten also where the host refused: what it was is half gone, and its next use makes it anew.
                    IDLE_PIECES.fetch_sub(1, Relaxed);
                    self.drop_piece(first);
                    if !gone {
                        return Commit::Refused;
                    }
                }
                if !self.add_piece(from, to - from) {
                    return Commit::Refused;
                }
                from
            }
        };
        if let Some(p) = self.pieces.get_mut(&first) {
            if p.live == 0 && p.idle.take().is_some() {
                IDLE_PIECES.fetch_sub(1, Relaxed);
            }
            p.wanted = false;
            p.live += pages;
        }
        Commit::Done
    }

    /// The `pages` pages from `page`, of a block that goes back to the free
    /// ones, are handed out no more; a piece left with none stands idle from
    /// now, and goes back to the system after [`IDLE`] ([`reaper`]).
    fn decommit(&mut self, page: u32, pages: u32) {
        let step = page / self.grain;
        if let Some((_, p)) = self.pieces.range_mut(..=step).next_back() {
            p.live = p.live.saturating_sub(pages);
            if p.live == 0 && p.idle.is_none() {
                p.idle = Some(std::time::Instant::now());
                IDLE_PIECES.fetch_add(1, Relaxed);
            }
        }
    }

    /// Marks up to `most` idle pieces as going back and returns their `(first step, at, len)` plus the decommitter,
    /// so that the caller can invoke `VirtualFree` / Metal unwrap outside the pager lock. The longest idle go first,
    /// but [`State::keep`] empty steps stay committed for the next hand-outs; one that stood in the way of a hand-out
    /// ([`Piece::wanted`]) goes first, however new.
    fn collect_reap(&mut self, before: std::time::Instant, most: usize) -> (Vec<(u32, usize, usize)>, fn(usize, usize) -> bool) {
        let mut held_count = 0usize;
        let mut left = 0usize;
        let mut idle = Vec::new();
        for (&first, p) in self.pieces.iter().filter(|(_, p)| !p.decommitting && p.live == 0) {
            // One a texture still lies in stays until the texture is gone (`HAYT_DIRECT_TEXTURES`).
            if held(self.piece_range(first, p.steps).0) {
                held_count += 1;
                continue;
            }
            left += p.steps as usize;
            if let Some(since) = p.idle.filter(|&since| p.wanted || since <= before) {
                idle.push((!p.wanted, since, first, p.steps));
            }
        }
        HELD_STEPS.store(held_count, Relaxed);
        idle.sort_unstable();
        let mut due = Vec::new();
        for (unwanted, _, first, steps) in idle {
            if due.len() == most {
                break;
            }
            if unwanted && left.saturating_sub(steps as usize) < self.keep {
                continue;
            }
            left -= steps as usize;
            if let Some(p) = self.pieces.get_mut(&first) {
                p.decommitting = true;
                p.idle = None;
                IDLE_PIECES.fetch_sub(1, Relaxed);
            }
            let (at, len) = self.piece_range(first, steps);
            due.push((first, at, len));
        }
        (due, self.decommitter)
    }

    /// Finalizes pieces whose off-lock decommit completed. One the host refused (said) is unwrapped and forgotten
    /// too: its next hand-out makes it anew.
    fn finish_reap(&mut self, results: &[(u32, bool)]) -> usize {
        for &(first, _) in results {
            self.drop_piece(first);
        }
        results.iter().filter(|r| r.1).count()
    }

    /// Gives the pieces with no page handed out since before `before` back
    /// to the system: unwrapped, then decommitted. How many went.
    #[cfg(test)]
    fn reap(&mut self, before: std::time::Instant) -> usize {
        let (due, decommitter) = self.collect_reap(before, usize::MAX);
        let results: Vec<(u32, bool)> = due.into_iter().map(|(first, at, len)| (first, decommitter(at, len))).collect();
        self.finish_reap(&results)
    }

    /// A block that holds `bytes`, handed out as `kind`: it counts `bytes`
    /// (a multiple of 64 KiB).
    fn block(&mut self, bytes: u64, kind: Kind) -> Option<usize> {
        let order = order_for(bytes);
        self.settle();
        let committed = (round64k(bytes) / PAGE as u64) as u32;
        let Some(page) = self.place(order, committed, kind == Kind::Gpu) else {
            refuse(REFUSED_ROOM, round64k(bytes));
            return None;
        };
        self.blocks.insert(page, Block { order: order as u8, kind, committed });
        self.counted += round64k(bytes);
        Some(self.address(page))
    }

    /// Gives back the block at `address` that was handed out as `kind` for
    /// `bytes`: its bytes counted, or None (said) if no such block is live.
    fn unblock(&mut self, address: usize, bytes: u64, kind: Kind, what: &str) -> Option<Block> {
        let page = self.page_of(address).filter(|&p| self.address(p) == address);
        let Some((page, b)) = page.and_then(|p| Some((p, *self.blocks.get(&p)?))) else {
            breach(format_args!("{what}: {address:#x}+{bytes:#x} is no block handed out; nothing is given back"));
            return None;
        };
        if b.kind != kind || (PAGE << b.order) < round64k(bytes) as usize {
            breach(format_args!(
                "{what}: {address:#x}+{bytes:#x} does not match the block handed out there ({:?}, {:#x} bytes); \
                 nothing is given back",
                b.kind,
                PAGE << b.order
            ));
            return None;
        }
        self.blocks.remove(&page);
        // In a shared piece the pages past the chunk's are others'.
        let len = self.held(b.order as usize, b.committed) as usize * PAGE;
        self.give(page, b.order as usize, b.committed);
        self.counted = self.counted.saturating_sub(round64k(bytes));
        // The Metal ray-tracing structures named in the block end (`HAYT_METAL_RT_FREE`).
        crate::metal::rt::released(address, len);
        if kind == Kind::Gpu {
            crate::metal::direct::released(address, len);
        }
        Some(b)
    }

    fn index(&mut self, page: u32, s: Small, on: bool) {
        let run = if s.used == u16::MAX { 0 } else { longest_free(s.used).1 } as usize;
        if run == 0 {
            return;
        }
        let set = &mut self.runs[usize::from(s.gpu)][run];
        if on {
            set.insert(page);
        } else {
            set.remove(&page);
        }
    }

    fn set_small(&mut self, page: u32, s: Small) {
        if let Some(old) = self.small.insert(page, s) {
            self.index(page, old, false);
        }
        self.index(page, s, true);
    }

    /// `n` slots (1 to 16) in a small page of the class, from an existing
    /// page if one has them; a new page adds 64 KiB to the title's count,
    /// unless it stands at the budget.
    fn slots(&mut self, t: &Locked, n: u32, gpu: bool) -> Option<usize> {
        if n <= 15 {
            let found = (n as usize..=16)
                .filter_map(|run| self.runs[usize::from(gpu)][run].first().copied())
                .min();
            if let Some(page) = found {
                let mut s = self.small[&page];
                let slot = first_fit(s.used, n).expect("a page indexed by its longest free run has it");
                s.used |= (((1u32 << n) - 1) as u16) << slot;
                self.set_small(page, s);
                return Some(self.address(page) + slot as usize * SLOT);
            }
        }
        let asked = u64::from(n) * SLOT as u64;
        if t.used() == t.budget() {
            refuse(REFUSED_BUDGET, asked);
            return None;
        }
        self.settle();
        let Some(page) = self.place(0, 1, gpu) else {
            refuse(REFUSED_ROOM, asked);
            return None;
        };
        t.set_used(t.used() + PAGE as u64);
        self.counted += PAGE as u64;
        self.set_small(page, Small { gpu, used: ((1u32 << n) - 1) as u16 });
        add(SMALL_PAGES, 1);
        Some(self.address(page))
    }

    /// Gives back `n` slots from `address` (the title's
    /// `xmem_pager_free_small`): a page handed out as a one-page block
    /// becomes a small page first, all of its slots handed out; a small page
    /// emptied goes back, and takes 64 KiB from the title's count.
    fn unslot(&mut self, t: &Locked, address: usize, n: u32, what: &str) -> (bool, Option<(bool, u32)>) {
        let Some(page) = self.page_of(address) else {
            breach(format_args!("{what}: {address:#x} is outside the arena; nothing is given back"));
            return (false, None);
        };
        let slot = ((address - self.address(page)) / SLOT) as u32;
        if n == 0 || slot + n > 16 || address % SLOT != 0 {
            breach(format_args!(
                "{what}: {n} slots from {address:#x} do not lie in one small page; nothing is given back"
            ));
            return (false, None);
        }
        if !self.small.contains_key(&page) {
            match self.blocks.get(&page) {
                Some(b) if b.order == 0 => {
                    let gpu = b.kind == Kind::Gpu;
                    self.blocks.remove(&page);
                    // Its 64 KiB stay counted, as the small page's.
                    self.set_small(page, Small { gpu, used: u16::MAX });
                    add(MADE_SMALL, 1);
                }
                _ => {
                    breach(format_args!(
                        "{what}: {n} slots from {address:#x}, a page that is no small page; nothing is given back"
                    ));
                    return (false, None);
                }
            }
        }
        let mut s = self.small[&page];
        let mask = (((1u32 << n) - 1) as u16) << slot;
        if s.used & mask != mask {
            breach(format_args!(
                "{what}: {n} slots from {address:#x}, of which some were not handed out (page {:#06x}); nothing is \
                 given back",
                s.used
            ));
            return (false, None);
        }
        s.used &= !mask;
        // The Metal ray-tracing structures named in the slots end (`HAYT_METAL_RT_FREE`).
        crate::metal::rt::released(address, (n as usize) << 12);
        if s.gpu {
            crate::metal::direct::released(address, (n as usize) << 12);
        }
        if s.used != 0 {
            let run = longest_free(s.used).1;
            let gpu = s.gpu;
            self.set_small(page, s);
            return (false, Some((gpu, run)));
        }
        self.index(page, self.small[&page], false);
        self.small.remove(&page);
        self.give(page, 0, 1);
        t.set_used(t.used().wrapping_sub(PAGE as u64));
        self.counted = self.counted.saturating_sub(PAGE as u64);
        add(SMALL_EMPTIED, 1);
        (true, None)
    }
}

/// A chunk of a resource map, 24 bytes from +16: `{source, destination,
/// size}`; the virtual chunks first.
///
/// # Safety
/// `map` is a live resource map with at least `i + 1` chunks.
unsafe fn chunk(map: *mut u8, i: usize) -> *mut u64 {
    // SAFETY: by the contract.
    unsafe { map.add(16 + 24 * i).cast::<u64>() }
}

const MAX_REUSABLE_SLOTS: usize = 15;
const REFUSAL_KINDS: usize = 1 + 2 * MAX_REUSABLE_SLOTS;

struct FreeSignal<const N: usize> {
    generations: [AtomicU64; N],
    waiters: [AtomicUsize; N],
    wait: (Mutex<()>, Condvar),
}

impl<const N: usize> FreeSignal<N> {
    const fn new() -> Self {
        Self {
            generations: [const { AtomicU64::new(0) }; N],
            waiters: [const { AtomicUsize::new(0) }; N],
            wait: (Mutex::new(()), Condvar::new()),
        }
    }

    fn epoch(&self, idx: usize) -> u64 {
        self.generations[idx].load(Ordering::Acquire)
    }

    fn notify_up_to(&self, count: usize) {
        let limit = count.min(N);
        let mut any_waiters = false;
        for i in 0..limit {
            self.generations[i].fetch_add(1, Ordering::SeqCst);
            if self.waiters[i].load(Ordering::SeqCst) != 0 {
                any_waiters = true;
            }
        }
        if any_waiters {
            let _guard = self.wait.0.lock().unwrap_or_else(|e| e.into_inner());
            self.wait.1.notify_all();
        }
    }

    fn wait_timeout(&self, idx: usize, epoch: u64, backoff: Duration) {
        let guard = self.wait.0.lock().unwrap_or_else(|e| e.into_inner());
        self.waiters[idx].fetch_add(1, Ordering::SeqCst);
        if self.generations[idx].load(Ordering::SeqCst) == epoch {
            let (_guard, _) = self
                .wait
                .1
                .wait_timeout_while(guard, backoff, |_| {
                    self.generations[idx].load(Ordering::Acquire) == epoch
                })
                .unwrap_or_else(|e| e.into_inner());
        }
        self.waiters[idx].fetch_sub(1, Ordering::Release);
    }
}

static BUDGET_FREE: FreeSignal<1> = FreeSignal::new();
static CPU_SLOT_FREE: FreeSignal<MAX_REUSABLE_SLOTS> = FreeSignal::new();
static GPU_SLOT_FREE: FreeSignal<MAX_REUSABLE_SLOTS> = FreeSignal::new();

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RefusalKind {
    Budget,
    CpuSlots(u32),
    GpuSlots(u32),
}

impl RefusalKind {
    fn for_failed_chunk(size: u64, gpu: bool) -> Self {
        if size >= BIG {
            return Self::Budget;
        }
        let slots = slots_for(size);
        if slots > MAX_REUSABLE_SLOTS as u32 {
            return Self::Budget;
        }
        if gpu { Self::GpuSlots(slots) } else { Self::CpuSlots(slots) }
    }

    fn slot_index(n: u32) -> usize {
        (n as usize).saturating_sub(1).min(MAX_REUSABLE_SLOTS - 1)
    }

    fn spin_index(self) -> usize {
        match self {
            Self::Budget => 0,
            Self::CpuSlots(n) => 1 + Self::slot_index(n),
            Self::GpuSlots(n) => 1 + MAX_REUSABLE_SLOTS + Self::slot_index(n),
        }
    }

    fn epoch(self) -> u64 {
        match self {
            Self::Budget => BUDGET_FREE.epoch(0),
            Self::CpuSlots(n) => CPU_SLOT_FREE.epoch(Self::slot_index(n)),
            Self::GpuSlots(n) => GPU_SLOT_FREE.epoch(Self::slot_index(n)),
        }
    }

    fn wait_timeout(self, epoch: u64, backoff: Duration) {
        match self {
            Self::Budget => BUDGET_FREE.wait_timeout(0, epoch, backoff),
            Self::CpuSlots(n) => CPU_SLOT_FREE.wait_timeout(Self::slot_index(n), epoch, backoff),
            Self::GpuSlots(n) => GPU_SLOT_FREE.wait_timeout(Self::slot_index(n), epoch, backoff),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct FreedSlots {
    cpu_run: u32,
    gpu_run: u32,
}

impl FreedSlots {
    fn record(&mut self, freed: Option<(bool, u32)>) {
        if let Some((gpu, run)) = freed {
            if gpu {
                self.gpu_run = self.gpu_run.max(run);
            } else {
                self.cpu_run = self.cpu_run.max(run);
            }
        }
    }
}

fn notify_freed(freed_budget: bool, freed_slots: FreedSlots) {
    if freed_budget {
        BUDGET_FREE.notify_up_to(1);
        CPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS);
        GPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS);
    } else {
        if freed_slots.cpu_run != 0 {
            CPU_SLOT_FREE.notify_up_to(freed_slots.cpu_run as usize);
        }
        if freed_slots.gpu_run != 0 {
            GPU_SLOT_FREE.notify_up_to(freed_slots.gpu_run as usize);
        }
    }
}

const REFUSAL_SPIN_THRESHOLD: u32 = 16;
const REFUSAL_YIELD_THRESHOLD: u32 = 64;

#[derive(Debug, PartialEq, Eq)]
enum RefusalBackoff {
    Spin,
    Yield,
    Sleep(Duration),
}

fn refusal_backoff(streak: u32) -> RefusalBackoff {
    match streak {
        ..=REFUSAL_SPIN_THRESHOLD => RefusalBackoff::Spin,
        ..=REFUSAL_YIELD_THRESHOLD => RefusalBackoff::Yield,
        _ => RefusalBackoff::Sleep(Duration::from_millis(1)),
    }
}

#[derive(Clone, Copy, Default)]
struct RefusalSpin {
    epoch: u64,
    streak: u32,
}

thread_local! {
    static REFUSAL_SPIN: std::cell::RefCell<[RefusalSpin; REFUSAL_KINDS]> = const {
        std::cell::RefCell::new([RefusalSpin { epoch: 0, streak: 0 }; REFUSAL_KINDS])
    };
    static REFUSAL_SPIN_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn reset_refusal_spin() {
    if REFUSAL_SPIN_ACTIVE.replace(false) {
        REFUSAL_SPIN.with(|cell| {
            for spin in cell.borrow_mut().iter_mut() {
                spin.streak = 0;
            }
        });
    }
}

/// Counts one refusal of `kind` against this thread's streak at `epoch`.
fn note_refusal(kind: RefusalKind, epoch: u64) -> u32 {
    let idx = kind.spin_index();
    let streak = REFUSAL_SPIN.with(|cell| {
        let mut spins = cell.borrow_mut();
        let spin = &mut spins[idx];
        if spin.streak == 0 || spin.epoch != epoch {
            spin.epoch = epoch;
            spin.streak = 1;
        } else {
            spin.streak = spin.streak.saturating_add(1);
        }
        spin.streak
    });
    REFUSAL_SPIN_ACTIVE.set(true);
    streak
}

/// Graded backoff after repeated refusals: brief spin, then yield, then timed
/// `Condvar` wait woken immediately when matching memory or slots are freed.
/// Called after both pager locks are released.
fn backoff_refusal(kind: RefusalKind) {
    let epoch = kind.epoch();
    match refusal_backoff(note_refusal(kind, epoch)) {
        RefusalBackoff::Spin => {}
        RefusalBackoff::Yield => std::thread::yield_now(),
        RefusalBackoff::Sleep(duration) => kind.wait_timeout(epoch, duration),
    }
}

/// In place of `xmem_pager_alloc_resource_map(cmds, map)`: every chunk of
/// the map gets its memory (the destination of each written in the map,
/// the map's base the first chunk's), or none does. True if they did.
///
/// # Safety
/// `map` is the title's resource map (`virtual_count` at +0,
/// `physical_count` at +1, the base at +8, the chunks from +16), alive and
/// the caller's for the call.
pub unsafe fn alloc_map(map: *mut u8) -> bool {
    // SAFETY: by the contract.
    match unsafe { alloc_map_locked(map, Locked::take()) } {
        Ok(()) => {
            reset_refusal_spin();
            true
        }
        Err(kind) => {
            backoff_refusal(kind);
            false
        }
    }
}

/// [`alloc_map`] with the title's lock taken.
unsafe fn alloc_map_locked(map: *mut u8, t: Locked) -> Result<(), RefusalKind> {
    // SAFETY: the map's header and chunks, by the contract.
    let (virtuals, physicals) = unsafe { (usize::from(map.read()), usize::from(map.add(1).read())) };
    let count = virtuals + physicals;
    // SAFETY: as above.
    let size = |i: usize| unsafe { chunk(map, i).add(2).read_unaligned() };
    // The title's estimate before any hand-out: blocks by their 64 KiB, the
    // slots of the small chunks (4 KiB each, summed in 32 bits) by the 64
    // KiB pages they would fill together.
    let (mut slots, mut blocks) = (0u32, 0u64);
    for i in 0..count {
        let s = size(i);
        if s.wrapping_add(4095) < 0x10000 {
            slots = slots.wrapping_add((s.wrapping_add(4095) & 0xF000) as u32);
        } else {
            blocks = blocks.wrapping_add(round64k(s));
        }
    }
    let total = blocks.wrapping_add(u64::from(slots.wrapping_add(0xFFFF) & 0xFFFF_0000));
    if t.used().wrapping_add(total) > t.budget() {
        t.starve();
        refuse(REFUSED_BUDGET, total);
        return Err(RefusalKind::Budget);
    }
    let mut g = state();
    let Some(st) = g.as_mut() else {
        breach(format_args!("a resource map's hand-out before the arena was opened; it is refused"));
        return Err(RefusalKind::Budget);
    };
    let mut done = 0;
    let mut refused_kind = RefusalKind::Budget;
    for i in 0..count {
        let s = size(i);
        let gpu = i >= virtuals;
        let at = if s < BIG {
            st.slots(&t, slots_for(s), gpu)
        } else {
            st.block(round64k(s), if gpu { Kind::Gpu } else { Kind::Cpu })
        };
        let Some(at) = at else {
            refused_kind = RefusalKind::for_failed_chunk(s, gpu);
            break;
        };
        // SAFETY: as above.
        unsafe { chunk(map, i).add(1).write_unaligned(at as u64) };
        done += 1;
    }
    if done < count {
        // What was handed out goes back, the last first; the title's count
        // keeps only what its small pages did.
        for i in (0..done).rev() {
            let s = size(i);
            // SAFETY: as above.
            let at = unsafe { chunk(map, i).add(1).read_unaligned() } as usize;
            if s < BIG {
                let _ = st.unslot(&t, at, slots_for(s), "a refused map's hand-out back");
            } else {
                let kind = if i >= virtuals { Kind::Gpu } else { Kind::Cpu };
                let _ = st.unblock(at, round64k(s), kind, "a refused map's hand-out back");
            }
        }
        add(REFUSED_MAPS, 1);
        return Err(refused_kind);
    }
    for i in 0..count {
        let s = size(i);
        let gpu = i >= virtuals;
        if s >= BIG {
            t.set_used(t.used().wrapping_add(round64k(s)));
            add(if gpu { BLOCKS_GPU } else { BLOCKS_CPU }, 1);
        } else {
            add(if gpu { SLOTS_GPU } else { SLOTS_CPU }, 1);
        }
    }
    t.peak();
    // SAFETY: as above; the title's map takes its first chunk's address as
    // its base (whatever +24 holds when the map is empty).
    unsafe { map.add(8).cast::<u64>().write_unaligned(map.add(24).cast::<u64>().read_unaligned()) };
    Ok(())
}

/// The slots of a small chunk of `size` bytes; a chunk of no bytes takes
/// one, so that its address is its own.
fn slots_for(size: u64) -> u32 {
    (size.wrapping_add(4095) >> 12).clamp(1, 16) as u32
}

/// In place of `xmem_pager_free_resource_map(cmds, map)`: the map's chunks
/// go back, but with a page count at +2 (`small_pages`) the last virtual
/// chunk keeps its first `small_pages` slots (as a small page), and the
/// title's loop then walks one chunk fewer from the first.
///
/// # Safety
/// As [`alloc_map`].
pub unsafe fn free_map(map: *mut u8) {
    // SAFETY: by the contract.
    let (freed_budget, freed_slots) = unsafe { free_map_locked(map, Locked::take()) };
    notify_freed(freed_budget, freed_slots);
}

/// [`free_map`] with the title's lock taken.
unsafe fn free_map_locked(map: *mut u8, t: Locked) -> (bool, FreedSlots) {
    // SAFETY: the map's header, by the contract.
    let (mut virtuals, physicals, kept) =
        unsafe { (usize::from(map.read()), usize::from(map.add(1).read()), map.add(2).cast::<u16>().read_unaligned()) };
    // SAFETY: the map's chunks.
    let field = |i: usize, f: usize| unsafe { chunk(map, i).add(f).read_unaligned() };
    let mut g = state();
    let Some(st) = g.as_mut() else {
        breach(format_args!("a resource map's release before the arena was opened; nothing is given back"));
        return (false, FreedSlots::default());
    };
    let mut freed_budget = false;
    let mut freed_slots = FreedSlots::default();
    // The first physical chunk, as the header says.
    let first_physical = virtuals;
    if kept != 0 && virtuals != 0 {
        let i = virtuals - 1;
        let (at, size) = (field(i, 1) as usize, field(i, 2));
        let (b, s) = trim(st, &t, at, size, kept);
        freed_budget |= b;
        freed_slots.record(s);
        virtuals -= 1;
    } else if kept != 0 {
        breach(format_args!("a map with a page count and no virtual chunk; the count is not read"));
    }
    if kept != 0 && physicals != 0 {
        breach(format_args!(
            "a map with a page count and {physicals} physical chunks: the title's release walks its chunks from the \
             first to one before the last, as here"
        ));
    }
    for i in 0..virtuals + physicals {
        let (at, size) = (field(i, 1) as usize, field(i, 2));
        let gpu = i >= first_physical;
        if size < BIG {
            let (b, s) = st.unslot(&t, at, slots_for(size), "a map's small chunk");
            freed_budget |= b;
            freed_slots.record(s);
            add(if gpu { FREED_SLOTS_GPU } else { FREED_SLOTS_CPU }, 1);
            continue;
        }
        let bytes = round64k(size);
        if st.unblock(at, bytes, if gpu { Kind::Gpu } else { Kind::Cpu }, "a map's chunk").is_none() {
            continue;
        }
        t.set_used(t.used().wrapping_sub(bytes));
        freed_budget = true;
        add(if gpu { FREED_GPU } else { FREED_CPU }, 1);
    }
    (freed_budget, freed_slots)
}

/// The trim of the chunk at `at`, `size` bytes, to its first `kept` slots
/// (the title's release of a map with a page count): the 64 KiB pages past
/// the kept slots' go back (and leave the title's count), and the kept
/// slots' last page becomes a small page whose slots past them go back.
fn trim(st: &mut State, t: &Locked, at: usize, size: u64, kept: u16) -> (bool, Option<(bool, u32)>) {
    add(TRIMS, 1);
    let keep = (u64::from(kept) << 12).wrapping_add(0xFFFF) & 0x1FFF_0000;
    let gone = (size.wrapping_add(4095) & !0xFFFF).wrapping_sub(keep);
    if size >= BIG {
        let Some(page) = st.page_of(at).filter(|&p| st.address(p) == at) else {
            breach(format_args!("a trim of {at:#x}+{size:#x}, which is no block; nothing is given back"));
            return (false, None);
        };
        let Some(b) = st.blocks.get(&page).copied() else {
            breach(format_args!("a trim of {at:#x}+{size:#x}, which is no block; nothing is given back"));
            return (false, None);
        };
        if b.order != 0 || gone != 0 {
            // The title's trim writer trims chunks of at most 64 KiB, which
            // are one page.
            breach(format_args!(
                "a trim of {at:#x}+{size:#x} to {kept} slots, a block of {} pages: not a shape the title makes; the \
                 chunk is kept whole",
                1u32 << b.order
            ));
            return (false, None);
        }
        if kept & 0xF != 0 {
            return st.unslot(t, at + (usize::from(kept) << 12), 16 - u32::from(kept & 0xF), "a trim");
        }
        return (false, None);
    }
    // A chunk of slots: the slots past the kept ones go back. Under 61441
    // bytes the title's own arithmetic would also give back a range of
    // pages that is not there (its 64 KiB rounding of the size is 0 and of
    // the kept slots is not).
    if gone != 0 {
        breach(format_args!(
            "a trim of the small chunk {at:#x}+{size:#x} to {kept} slots, which the title's release would mishandle; \
             its slots past those go back"
        ));
    }
    let n = slots_for(size);
    if u32::from(kept) < n {
        return st.unslot(t, at + (usize::from(kept) << 12), n - u32::from(kept), "a trim of a small chunk");
    }
    (false, None)
}

/// Something the allocator was asked that does not match what it holds:
/// said loudly (the first [`SAID`] of them), counted for the report.
fn breach(what: std::fmt::Arguments) {
    const SAID: u64 = 64;
    let n = BREACHES.fetch_add(1, Relaxed);
    if n < SAID {
        tracing::error!("streamed memory: {what} (an invariant of the allocator broken; {} so far)", n + 1);
    } else if n == SAID {
        tracing::error!("streamed memory: further broken invariants are counted in the report only");
    }
}

// Per-frame counts.
const BLOCKS_CPU: usize = 0;
const BLOCKS_GPU: usize = 1;
const SLOTS_CPU: usize = 2;
const SLOTS_GPU: usize = 3;
const FREED_CPU: usize = 5;
const FREED_GPU: usize = 6;
const FREED_SLOTS_CPU: usize = 7;
const FREED_SLOTS_GPU: usize = 8;
const SMALL_PAGES: usize = 10;
const SMALL_EMPTIED: usize = 11;
const MADE_SMALL: usize = 12;
const TRIMS: usize = 13;
const REFUSED_BUDGET: usize = 14;
const REFUSED_MAPS: usize = 15;
const REFUSED_ROOM: usize = 16;
const RESTED: usize = 21;
const COMMITS: usize = 22;
const DECOMMITS: usize = 23;
/// Nanoseconds in the system's commits and decommits.
const SYSTEM_NS: usize = 24;
/// Asks whether a storage read writes a block ([`State::written`]).
const IN_FLIGHT_ASKS: usize = 25;
/// The bytes asked for by the hand-outs refused for the budget and for room
/// (a refused map's estimate; a refused chunk's blocks or slots).
const REFUSED_BUDGET_BYTES: usize = 27;
const REFUSED_ROOM_BYTES: usize = 28;
const COUNTS: usize = 29;

static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static BREACHES: AtomicU64 = AtomicU64::new(0);
/// Bytes of the arena committed now.
static COMMITTED: AtomicU64 = AtomicU64::new(0);

fn add(i: usize, n: u64) {
    FRAME[i].fetch_add(n, Relaxed);
}

/// A hand-out of `bytes` refused for the reason `i` ([`REFUSED_BUDGET`] or
/// [`REFUSED_ROOM`]): counted, and its bytes summed.
fn refuse(i: usize, bytes: u64) {
    add(i, 1);
    add(if i == REFUSED_BUDGET { REFUSED_BUDGET_BYTES } else { REFUSED_ROOM_BYTES }, bytes);
}

/// The shortest time between two INFO lines of refused hand-outs.
const REFUSALS_EVERY: std::time::Duration = std::time::Duration::from_secs(60);

/// Hand-outs refused for the title's budget and for room in the arena: how
/// many, and the bytes they asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Refused {
    budget: u64,
    budget_bytes: u64,
    room: u64,
    room_bytes: u64,
}

/// Hand-outs refused since the last INFO line about them, so a pool held at
/// its budget shows in the log of every build (the frame line below is DEBUG
/// only) without a line each frame.
struct Refusals {
    /// When the last line was said; `None` before the first.
    said: Option<std::time::Instant>,
    sum: Refused,
}

impl Refusals {
    const fn new() -> Self {
        Self {
            said: None,
            sum: Refused { budget: 0, budget_bytes: 0, room: 0, room_bytes: 0 },
        }
    }

    /// Adds the refusals of one report. Returns the refusals to say now and
    /// the time since the last line (`None` for the first), at most once a
    /// [`REFUSALS_EVERY`]; the sums start again from zero once said.
    fn note(
        &mut self,
        now: std::time::Instant,
        r: Refused,
    ) -> Option<(Refused, Option<std::time::Duration>)> {
        let sum = &mut self.sum;
        // Saturating: a garbage estimate must not panic a debug build.
        sum.budget = sum.budget.saturating_add(r.budget);
        sum.budget_bytes = sum.budget_bytes.saturating_add(r.budget_bytes);
        sum.room = sum.room.saturating_add(r.room);
        sum.room_bytes = sum.room_bytes.saturating_add(r.room_bytes);
        if sum.budget == 0 && sum.room == 0 {
            return None;
        }
        let since = self.said.map(|s| now.saturating_duration_since(s));
        if since.is_some_and(|d| d < REFUSALS_EVERY) {
            return None;
        }
        self.said = Some(now);
        Some((std::mem::take(&mut self.sum), since))
    }

    /// Whether refusals are summed but not said yet.
    fn held(&self) -> bool {
        self.sum != Refused::default()
    }
}

/// Whether a report must take [`REFUSALS`]' lock: it has refusals (or their
/// bytes) to add, or some are held for a later line.
fn must_note(r: Refused, held: bool) -> bool {
    held || r != Refused::default()
}

/// The INFO line of the refusals `r` said `since` the last (`None`: since
/// the start), with the title's pool's use and budget in bytes and where
/// the budget came from ([`budget_from`]).
fn refusals_line(
    r: Refused,
    since: Option<std::time::Duration>,
    used: u64,
    budget: u64,
    from: &str,
) -> String {
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let since = since.map_or_else(
        || "since the start".to_owned(),
        |d| format!("in the last {} s", d.as_secs()),
    );
    let refusals = if r.budget == 1 { "refusal" } else { "refusals" };
    format!(
        "streamed memory: {} {refusals} of {:.1} MB in all for the title's budget and {} of {:.1} MB \
         for room in the arena {since} (in use {:.1} MB of a {:.1} MB budget, {from}); while \
         refused, the title may show lower-detail or missing streamed models and textures",
        r.budget,
        mb(r.budget_bytes),
        r.room,
        mb(r.room_bytes),
        mb(used),
        mb(budget),
    )
}

static REFUSALS: Mutex<Refusals> = Mutex::new(Refusals::new());
/// [`Refusals::held`] as of the last report, so a report with nothing
/// refused and nothing held skips the lock.
static REFUSALS_HELD: AtomicBool = AtomicBool::new(false);

/// The title's streamed pool's use and budget, in bytes.
fn title_use() -> (u64, u64) {
    let t = title();
    // SAFETY: the title's counters, eight bytes each in its image; read
    // without its lock, for the log.
    unsafe {
        (
            (t.used as *const u64).read_volatile(),
            (t.budget as *const u64).read_volatile(),
        )
    }
}

/// The allocator's frame line, in every build, beside the line of changes
/// of title memory's mapping (`crate::host`).
pub(crate) fn line(frames: f64) {
    if ARENA[1].load(Relaxed) == 0 {
        return;
    }
    let n: [u64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed));
    let c: [f64; COUNTS] = n.map(|n| n as f64 / frames);
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let refused = Refused {
        budget: n[REFUSED_BUDGET],
        budget_bytes: n[REFUSED_BUDGET_BYTES],
        room: n[REFUSED_ROOM],
        room_bytes: n[REFUSED_ROOM_BYTES],
    };
    let said = if must_note(refused, REFUSALS_HELD.load(Relaxed)) {
        let mut r = REFUSALS.lock().unwrap_or_else(|e| e.into_inner());
        let said = r.note(std::time::Instant::now(), refused);
        REFUSALS_HELD.store(r.held(), Relaxed);
        said
    } else {
        None
    };
    if let Some((r, since)) = said {
        let (used, budget) = title_use();
        let from = budget_from(BUDGET_FROM.load(Relaxed));
        tracing::info!("{}", refusals_line(r, since, used, budget, from));
    }
    // Not waited for: the thread that gives steps back holds the lock while it waits for the GPU.
    let Ok(g) = STATE.try_lock() else { return };
    let (counted, resting, pieces) = g.as_ref().map_or((0, 0, [0usize; 6]), |s| {
        let mut pieces = [0usize; 6];
        for (&first, p) in &s.pieces {
            let gpu = usize::from(first * s.grain >= s.half);
            pieces[gpu] += 1;
            if p.live == 0 {
                pieces[2 + gpu] += 1;
            }
            if !waits(s.piece_range(first, p.steps).0) {
                pieces[4 + gpu] += 1;
            }
        }
        (s.counted, s.resting.len(), pieces)
    });
    drop(g);
    let (used, budget) = title_use();
    tracing::info!(
        "streamed memory per frame (the layer's allocator, HAYT_PAGER_ARENA): handed out {:.1} CPU blocks, {:.1} GPU \
         blocks, {:.1} CPU slot runs, {:.1} GPU slot runs ({:.1} new small pages); given back {:.1} CPU blocks, {:.1} GPU \
         blocks, {:.1} CPU slot runs, {:.1} GPU slot runs ({:.1} small pages emptied, {:.2} trims, {:.2} blocks made \
         small pages); refused {:.2} for the budget, {:.2} maps undone, {:.2} for room in the arena; blocks given back \
         under a read {:.2} (resting now {}, {:.1} asks whether a read writes a block); now in use {:.1} MB by its \
         count, {:.1} MB by the title's (g_mem_stream_pool_used, budget {:.1} MB); the arena's pieces (steps of {} \
         MiB) committed now: {} of the CPU's half ({} of them empty, {} resident), {} of the \
         GPU's half ({} empty, {} resident), {:.0} MB in all; \
         since the last line {} pieces committed and {} given back, {:.1} ms in the system's and the bridge's calls; \
         broken invariants since the start {}",
        c[BLOCKS_CPU],
        c[BLOCKS_GPU],
        c[SLOTS_CPU],
        c[SLOTS_GPU],
        c[SMALL_PAGES],
        c[FREED_CPU],
        c[FREED_GPU],
        c[FREED_SLOTS_CPU],
        c[FREED_SLOTS_GPU],
        c[SMALL_EMPTIED],
        c[TRIMS],
        c[MADE_SMALL],
        c[REFUSED_BUDGET],
        c[REFUSED_MAPS],
        c[REFUSED_ROOM],
        c[RESTED],
        resting,
        c[IN_FLIGHT_ASKS],
        mb(counted),
        mb(used),
        mb(budget),
        (step_pages() as usize * PAGE) >> 20,
        pieces[0],
        pieces[2],
        pieces[4],
        pieces[1],
        pieces[3],
        pieces[5],
        mb(COMMITTED.load(Relaxed)),
        n[COMMITS],
        n[DECOMMITS],
        n[SYSTEM_NS] as f64 / 1e6,
        BREACHES.load(Relaxed),
    );
}

/// mac: by step, the piece that holds it: its first step (high half) and its steps; 0 for none. Read by
/// [`within_step`] with no lock.
static PIECE_AT: [AtomicU64; STEPS_NOTED] = [const { AtomicU64::new(0) }; STEPS_NOTED];
/// The steps there are entries for: an arena of 64 GiB in steps of 2 MiB.
const STEPS_NOTED: usize = 1 << 15;

/// Notes in [`PIECE_AT`] that the piece of `steps` steps from `first` is there, or is gone.
fn note_piece(first: u32, steps: u32, there: bool) {
    let piece = if there { u64::from(first) << 32 | u64::from(steps) } else { 0 };
    for at in PIECE_AT.iter().skip(first as usize).take(steps as usize) {
        at.store(piece, Relaxed);
    }
}

/// mac: the window `[lo, hi)` the Metal backend would look for wraps in
/// around the address `at` of a view whose length it does not know
/// (`crate::metal::memory::translate_root_view`), cut to the piece `at` lies
/// in (its step, if none) for an address in the arena: nothing handed out
/// lies across a piece's edge. Otherwise as it came. The pieces are buffers
/// of their own, wrapped side by side, and a window that ran over two had a
/// third buffer made over both (steps of 32 MiB then): 64 MiB each, made and
/// released as the wraps changed, which the GPU's driver answered by
/// unwiring and wiring gigabytes (the picture went black or white, and
/// command buffers faulted).
pub(crate) fn within_step(at: usize, lo: usize, hi: usize) -> (usize, usize) {
    let (mut base, size) = (ARENA[0].load(Relaxed), ARENA[1].load(Relaxed));
    // An address in the GPU window is cut the same way, there.
    let b = WINDOW_B.load(Relaxed);
    if b != 0 && at >= b && at - b < size {
        base = b;
    }
    if size == 0 || at < base || at - base >= size {
        return (lo, hi);
    }
    let step = step_pages() as usize * PAGE;
    let i = (at - base) / step;
    let Some(piece) = PIECE_AT.get(i).map(|p| p.load(Relaxed)) else { return (lo, hi) };
    let (first, steps) = if piece == 0 { (i, 1) } else { ((piece >> 32) as usize, piece as u32 as usize) };
    (lo.max(base + first * step), hi.min(base + (first + steps) * step))
}

/// mac (diagnostics): the Metal backend makes a buffer over the run of
/// wraps `[first, first + run)` for a range of `len` bytes at `at` that one
/// wrap does not hold. In the arena that is a range across a piece's edge:
/// the first 48 are said, with what the allocator handed out there.
pub(crate) fn span_made(at: usize, len: usize, first: usize, run: usize) {
    static SAID: AtomicUsize = AtomicUsize::new(0);
    // Outside the arena only the large ones.
    let least = if in_arena(at, 1) { 2 * step_pages() as usize * PAGE } else { 32 << 20 };
    if ARENA[1].load(Relaxed) == 0 || run < least || SAID.fetch_add(1, Relaxed) >= 48 {
        return;
    }
    if !in_arena(at, 1) {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            len = format_args!("{len:#x}"),
            run = format_args!("{first:#x}+{run:#x}"),
            "streamed memory: a buffer of 32 MiB or more made over a run of wraps outside the arena"
        );
        return;
    }
    // Not waited for: the caller holds the wraps' lock, which a hand-out
    // takes with the allocator's held.
    let Ok(g) = STATE.try_lock() else { return };
    let (held, gpu_half) = g.as_ref().map_or_else(|| (String::new(), false), |s| {
        let Some(page) = s.page_of(at) else { return ("no page".into(), false) };
        let held = if let Some(small) = s.small.get(&page) {
            format!("a small page (GPU {}, slots {:#06x})", small.gpu, small.used)
        } else {
            match s.blocks.range(..=page).next_back() {
                Some((&p, b)) if page - p < 1 << b.order => format!(
                    "a block of {:?} at {:#x}, {} pages of which {} are its chunk's",
                    b.kind,
                    s.address(p),
                    1u32 << b.order,
                    b.committed
                ),
                _ => "nothing handed out (free, or resting)".into(),
            }
        };
        (held, page >= s.half)
    });
    drop(g);
    tracing::warn!(
        at = format_args!("{at:#x}"),
        len = format_args!("{len:#x}"),
        run = format_args!("{first:#x}+{run:#x}"),
        gpu_half,
        "streamed memory: a range that runs over a piece's edge of the arena got a buffer of its own over the pieces it \
         lies in; at its start lies {held}"
    );
}

/// mac: pieces standing idle now ([`State::decommit`]): with none [`reaper`]
/// takes no lock.
static IDLE_PIECES: AtomicUsize = AtomicUsize::new(0);

/// mac: the thread that gives pieces back: twice a second, those that have
/// stood empty for [`IDLE`] go back to the system. A thread of its own,
/// under no lock of the title's: the unwrap waits for the GPU's work that
/// names the piece, and on the presenting thread that wait never ended (the
/// work it waited for is submitted by that thread).
fn reaper() {
    loop {
        std::thread::sleep(std::time::Duration::from_millis(500));
        if IDLE_PIECES.load(Relaxed) == 0 {
            HELD_STEPS.store(0, Relaxed);
            continue;
        }
        let Some(before) = std::time::Instant::now().checked_sub(IDLE) else { continue };
        // A few at a time: a hand-out that comes to lie in one of them meanwhile is refused.
        loop {
            let started = std::time::Instant::now();
            let batch = state().as_mut().map(|s| s.collect_reap(before, 8));
            let Some((due, decommitter)) = batch.filter(|(due, _)| !due.is_empty()) else { break };
            let results: Vec<(u32, bool)> =
                due.into_iter().map(|(first, at, len)| (first, decommitter(at, len))).collect();
            let gone = state().as_mut().map_or(0, |s| s.finish_reap(&results));
            if gone == 0 {
                break;
            }
            add(SYSTEM_NS, started.elapsed().as_nanos() as u64);
        }
    }
}

/// mac: whether the arena is a reservation the runtime committed whole for
/// Metal buffers' pages to be shown in (`hayt_hle` xmem's direct
/// reservation, as the title's own windows are; [`open`]).
static DIRECT: AtomicBool = AtomicBool::new(false);
/// mac: the title's GPU window where it is a reservation of its own
/// ([`open`]); 0 where the arena is both windows.
static WINDOW_B: AtomicUsize = AtomicUsize::new(0);

/// mac: where the piece at `at` is shown in the GPU window, if that is a
/// reservation of its own.
fn in_window_b(at: usize) -> Option<usize> {
    let b = WINDOW_B.load(Relaxed);
    (b != 0).then(|| b + (at - ARENA[0].load(Relaxed)))
}

/// mac: the Metal buffers whose pages the committed pieces of the GPU's half
/// show, by the piece's address.
static HEAPS: Mutex<BTreeMap<usize, Arc<crate::alias::MetalPhysicalHeap>>> = Mutex::new(BTreeMap::new());

/// mac: whether the piece at `at` is not in the GPU's memory: nothing has handed it to GPU work yet.
fn waits(at: usize) -> bool {
    match HEAPS.lock().unwrap_or_else(|e| e.into_inner()).get(&at) {
        Some(heap) => crate::metal::memory::section_waits(heap.slice(0).0),
        None => crate::metal::memory::step_waits(at),
    }
}

/// mac: makes the piece `[at, at + len)` of the arena memory the title and
/// the GPU can use; false if the host refused (said).
///
/// One of the GPU's half (`gpu`), in a direct reservation: a Metal buffer of
/// the piece's size is made, of its own, so that its memory goes back to the
/// system with it, resident from the first GPU work that is handed it
/// (`HAYT_METAL_LAZY_RESIDENCY`) and for its life; its pages are shown in the
/// piece, as the pool's pages were shown in the title's windows; the GPU
/// reads the buffer, not a wrap of the title's pages. (As first built every
/// step was the title's own committed pages under a wrap. With 1.5 GiB of
/// such wraps for the GPU's half, macOS took them out of memory for seconds
/// at a time in every run, 3.3 GiB at once, and the picture was black
/// meanwhile.)
///
/// One of the CPU's half: its pages committed (they are, in a direct
/// reservation) and wrapped, not resident until something hands it to GPU
/// work, which most never are.
fn commit_step(at: usize, len: usize, gpu: bool) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
    let started = std::time::Instant::now();
    let direct = DIRECT.load(Relaxed);
    if gpu && direct {
        // `HAYT_DIRECT_TEXTURES`: one that textures can be placed in; the ordinary one if the device refuses.
        let placing = if crate::metal::direct::on() { crate::alias::MetalPhysicalHeap::new_placing(len) } else { None };
        let own = || {
            let heap = crate::alias::MetalPhysicalHeap::new_lazy(len)?;
            if !crate::metal::memory::lazy_residency() {
                crate::metal::memory::resident_now(heap.slice(0).0, 0);
            }
            Some(heap)
        };
        let Some(heap) = placing.or_else(own) else {
            tracing::error!(len, "streamed memory: no Metal buffer for a step of the arena; the hand-out is refused");
            return false;
        };
        // SAFETY: the step lies in the arena's reservation, which is ours and committed, and nothing is handed
        // out in it; the buffer lives in `HEAPS` while its pages are shown.
        if !unsafe { heap.alias_view(at, 0, len) } {
            tracing::error!(
                at = format_args!("{at:#x}"),
                "streamed memory: a Metal buffer's pages could not be shown in a step of the arena; the hand-out is \
                 refused"
            );
            return false;
        }
        crate::watch::title_memory_remapped(at, len);
        let (handle, offset, gpu_at) = heap.slice(0);
        crate::metal::memory::wrap_slice(at, len, handle, offset, gpu_at);
        // The same pages in the GPU window, and the write watch told that each is shown twice.
        if let Some(b) = in_window_b(at) {
            // SAFETY: as above, in the second reservation.
            if !unsafe { heap.alias_view(b, 0, len) } {
                tracing::error!(
                    at = format_args!("{b:#x}"),
                    "streamed memory: a Metal buffer's pages could not be shown in the GPU window; the hand-out is refused"
                );
                let _ = crate::metal::memory::unwrap_deferred(at, len);
                // SAFETY: the step shown just above, ours.
                unsafe { crate::alias::metal_detach_view(at, len) };
                return false;
            }
            crate::watch::title_memory_remapped(b, len);
            crate::metal::memory::wrap_slice(b, len, handle, offset, gpu_at);
            let twice: Vec<(usize, Vec<usize>)> = (0..len / PAGE).map(|i| (b + i * PAGE, vec![at + i * PAGE])).collect();
            crate::watch::title_memory_aliased_many(&twice);
        }
        HEAPS.lock().unwrap_or_else(|e| e.into_inner()).insert(at, Arc::new(heap));
        add(SYSTEM_NS, started.elapsed().as_nanos() as u64);
        return true;
    }
    if !direct {
        // SAFETY: inside the arena's reservation, which is ours.
        let done = unsafe { VirtualAlloc(at as *const _, len, MEM_COMMIT, PAGE_READWRITE) };
        if done.is_null() {
            tracing::error!(
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                error = std::io::Error::last_os_error().to_string(),
                "streamed memory: the host refused to commit a step of the arena; the hand-out is refused"
            );
            return false;
        }
    }
    crate::metal::memory::wrap_step(at, len, !gpu);
    add(SYSTEM_NS, started.elapsed().as_nanos() as u64);
    true
}

/// mac: the piece `[at, at + len)`, in which nothing is handed out and no
/// storage read writes, goes back to the system. One that shows a Metal
/// buffer's pages: no new GPU work finds it from now, fresh pages take its
/// place in the reservation, and the buffer is released once the GPU's work
/// is past it. One of the title's own pages: its wrap goes (after the GPU's
/// work that names it), then its pages. False if the host refused (said).
fn decommit_step(at: usize, len: usize) -> bool {
    give_step(at, len, true)
}

/// mac: whether the empty piece at `at` can go back with no wait for the GPU: a Metal buffer of the GPU's half in a
/// direct reservation, which lives until the GPU's work is past it, or a wrap of the title's pages that no GPU work
/// was ever handed. None where CPU completion writes are drained at an unwrap (`HAYT_CPU_WRITE_DRAIN=1`): that waits.
fn replaceable(at: usize) -> bool {
    if crate::metal::queue::cpu_write_drain_on() {
        return false;
    }
    let own = DIRECT.load(Relaxed) && HEAPS.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&at);
    own || crate::metal::memory::step_never_handed(at)
}

/// mac: [`decommit_step`] for a hand-out that needs the range in a piece of another shape, under the title's lock:
/// only for a piece [`replaceable`] names, so with no wait for the GPU ([`reaper`] says why none may be there).
fn reshape_step(at: usize, len: usize) -> bool {
    give_step(at, len, false)
}

fn give_step(at: usize, len: usize, wait: bool) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};
    let heap = HEAPS.lock().unwrap_or_else(|e| e.into_inner()).remove(&at);
    if heap.is_some() {
        let _ = crate::metal::memory::unwrap_deferred(at, len);
        if let Some(b) = in_window_b(at) {
            let _ = crate::metal::memory::unwrap_deferred(b, len);
            crate::watch::title_memory_remapped(b, len);
            // SAFETY: the piece's place in the second reservation, ours.
            unsafe { crate::alias::metal_detach_view(b, len) };
        }
    } else if wait {
        crate::metal_memory_unmapping(at, len);
    } else {
        let _ = crate::metal::memory::unwrap_deferred(at, len);
    }
    crate::watch::title_memory_remapped(at, len);
    let done = if DIRECT.load(Relaxed) {
        // SAFETY: a piece of the arena's committed reservation that nothing is handed out in.
        unsafe { crate::alias::metal_detach_view(at, len) }
    } else {
        // SAFETY: as above, of the arena's reservation.
        unsafe { VirtualFree(at as *mut _, len, MEM_DECOMMIT) != 0 }
    };
    drop(heap);
    if !done {
        tracing::error!(
            at = format_args!("{at:#x}"),
            len = format_args!("{len:#x}"),
            "streamed memory: the host refused to give a step of the arena back"
        );
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// The allocator's state is the process's: the tests that use it take turns.
    static TURN: Mutex<()> = Mutex::new(());
    /// The pieces committed (address, length, of the GPU's half), and those gone (address, length, waited for).
    static MADE: Mutex<Vec<(usize, usize, bool)>> = Mutex::new(Vec::new());
    static GONE: Mutex<Vec<(usize, usize, bool)>> = Mutex::new(Vec::new());
    /// The pieces (by address) the GPU was handed, and whether the host refuses to take one back.
    static HANDED: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());
    static HOST_REFUSES: AtomicBool = AtomicBool::new(false);

    fn counted_replaceable(at: usize) -> bool {
        !HANDED.lock().unwrap().contains(&at)
    }

    fn counted_commit(at: usize, len: usize, gpu: bool) -> bool {
        MADE.lock().unwrap().push((at, len, gpu));
        true
    }

    fn counted_decommit(at: usize, len: usize) -> bool {
        GONE.lock().unwrap().push((at, len, true));
        true
    }

    fn counted_reshape(at: usize, len: usize) -> bool {
        GONE.lock().unwrap().push((at, len, false));
        !HOST_REFUSES.load(Relaxed)
    }

    const MIB: usize = 1 << 20;

    /// An arena of 1 GiB at an address nothing is read at, in steps of 2 MiB, its pieces counted instead of
    /// committed and none kept, and a title whose counters are ours, with a budget of `budget` bytes and no lock.
    fn arena(budget: u64) -> (&'static Title, usize) {
        const BASE: usize = 0x70_0000_0000;
        let counters: &'static mut [u64; 3] = Box::leak(Box::new([0, budget, 0]));
        let starved: &'static mut u8 = Box::leak(Box::new(0));
        let at = counters.as_mut_ptr() as usize;
        let title: &'static Title = Box::leak(Box::new(Title {
            lock: 0,
            lock_fn: 0,
            unlock_fn: 0,
            used: at,
            budget: at + 8,
            starved: starved as *mut u8 as usize,
            peak: at + 16,
            categories: 0,
        }));
        let mut st = State::new(BASE, (1 << 30) / PAGE as u32);
        assert_eq!(st.grain as usize * PAGE, 2 * MIB, "the tests are of steps of 2 MiB");
        (st.committer, st.decommitter, st.reshaper) = (counted_commit, counted_decommit, counted_reshape);
        st.replaceable = counted_replaceable;
        HANDED.lock().unwrap().clear();
        HOST_REFUSES.store(false, Relaxed);
        COMMITTED.store(0, Relaxed);
        st.keep = 0;
        ARENA[0].store(BASE, Relaxed);
        ARENA[1].store(1 << 30, Relaxed);
        *state() = Some(st);
        IDLE_PIECES.store(0, Relaxed);
        PIECE_AT.iter().for_each(|p| p.store(0, Relaxed));
        MADE.lock().unwrap().clear();
        GONE.lock().unwrap().clear();
        BREACHES.store(0, Relaxed);
        (title, BASE)
    }

    fn close() {
        *state() = None;
        ARENA[1].store(0, Relaxed);
    }

    /// The halves meet on an edge that a block of up to 32 MiB keeps its alignment over, and that every step has.
    #[test]
    fn the_gpus_half_starts_where_large_blocks_can() {
        for pages in [0u32, 1023, 1024, 16384, 63632, 131072, 131073] {
            let half = half_of(pages);
            assert!(half <= pages / 2 && pages / 2 - half < 512, "{pages}");
            assert!((half as usize * PAGE).is_multiple_of(32 * MIB), "{pages}");
        }
    }

    /// A resource map of the title's shape: the chunks' sizes, the virtual
    /// ones first.
    fn map(virtuals: &[u64], physicals: &[u64]) -> Vec<u8> {
        let mut m = vec![0u8; 16 + 24 * (virtuals.len() + physicals.len())];
        m[0] = virtuals.len() as u8;
        m[1] = physicals.len() as u8;
        for (i, size) in virtuals.iter().chain(physicals).enumerate() {
            m[16 + 24 * i + 16..16 + 24 * i + 24].copy_from_slice(&size.to_le_bytes());
        }
        m
    }

    fn destination(m: &[u8], i: usize) -> usize {
        u64::from_le_bytes(m[16 + 24 * i + 8..16 + 24 * i + 16].try_into().unwrap()) as usize
    }

    fn used(t: &Title) -> u64 {
        // SAFETY: the test's own counter.
        unsafe { (t.used as *const u64).read() }
    }

    fn block(bytes: usize, kind: Kind) -> usize {
        state().as_mut().unwrap().block(bytes as u64, kind).unwrap()
    }

    fn unblock(at: usize, bytes: usize, kind: Kind) {
        assert!(state().as_mut().unwrap().unblock(at, bytes as u64, kind, "test").is_some());
    }

    fn reap_all() -> usize {
        state().as_mut().unwrap().reap(Instant::now() + Duration::from_secs(1))
    }

    /// mac: the CPU's chunks come from the lower half and the GPU's from the upper, a block of more than a step
    /// has one piece of just the steps its chunk lies in, smaller ones share a step, and the title's count is kept
    /// as its pager keeps it.
    #[test]
    fn chunks_come_from_their_halves_and_commit_their_pieces() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let (title, base) = arena(64 << 20);
        let half = base + 512 * MIB;
        // A virtual block of 100 KiB and a small one; a physical block of 39 MiB and a small one.
        let mut m = map(&[100 << 10, 5000], &[39 << 20, 9000]);
        // SAFETY: a map of the title's shape, ours.
        assert!(unsafe { alloc_map_locked(m.as_mut_ptr(), Locked::of(title)) }.is_ok());
        let at: Vec<usize> = (0..4).map(|i| destination(&m, i)).collect();
        assert_eq!(at[0], base);
        assert!(at[1] > base && at[1] < base + 2 * MIB, "the small page lies in the block's step: {:#x}", at[1]);
        assert_eq!(at[2], half, "the lowest free block that fits");
        assert_eq!(at[3], half + 64 * MIB, "a step of its own after the large block");
        assert_eq!(destination(&m, 0), u64::from_le_bytes(m[8..16].try_into().unwrap()) as usize, "the map's base");
        assert_eq!(used(title), (128 << 10) + (39 << 20) + 2 * (64 << 10));
        // One step for the CPU's two; the block's 20 (of the buddy block's 32) in one piece, and the small page's.
        assert_eq!(
            *MADE.lock().unwrap(),
            [(base, 2 * MIB, false), (half, 40 * MIB, true), (half + 64 * MIB, 2 * MIB, true)]
        );
        // A window inside the large piece is cut at its edges only, also away from its first step.
        assert_eq!(within_step(half + 100, half - 8 * MIB, half + 80 * MIB), (half, half + 40 * MIB));
        assert_eq!(within_step(half + 11 * MIB, half + 8 * MIB, half + 80 * MIB), (half + 8 * MIB, half + 40 * MIB));
        // With no piece it is cut at the step.
        assert_eq!(within_step(half + 50 * MIB, half, half + 80 * MIB), (half + 50 * MIB, half + 52 * MIB));
        assert_eq!(within_step(base - 1, 0, usize::MAX), (0, usize::MAX), "outside the arena as it came");
        // Given back: the count goes to nothing and every piece stands idle.
        // SAFETY: as above.
        unsafe { free_map_locked(m.as_mut_ptr(), Locked::of(title)) };
        assert_eq!(used(title), 0);
        assert_eq!(IDLE_PIECES.load(Relaxed), 3);
        let st_reaped = |before| state().as_mut().unwrap().reap(before);
        assert_eq!(st_reaped(Instant::now() - Duration::from_secs(3600)), 0, "not before they have stood idle");
        assert_eq!(reap_all(), 3);
        assert_eq!((GONE.lock().unwrap().len(), IDLE_PIECES.load(Relaxed)), (3, 0));
        assert_eq!(within_step(half + 11 * MIB, half, half + 80 * MIB), (half + 10 * MIB, half + 12 * MIB));
        assert_eq!(BREACHES.load(Relaxed), 0);
        close();
    }

    /// Blocks of less than a step share it page by page, in the fullest one they fit in, and one given back takes
    /// nothing of its neighbours with it.
    #[test]
    fn blocks_share_the_fullest_step_page_by_page() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let (_, base) = arena(64 << 20);
        // 20 pages (a block of 32 by the buddy allocator), then 12 (of 16), which does not fit behind them.
        let a = block(20 * PAGE, Kind::Cpu);
        let b = block(12 * PAGE, Kind::Cpu);
        assert_eq!((a, b), (base, base + 2 * MIB));
        // 8 pages fit in both: behind the 20 (the fuller), at a multiple of 8.
        let c = block(8 * PAGE, Kind::Cpu);
        assert_eq!(c, base + 24 * PAGE);
        let held = |at: usize| handed_out(at).unwrap();
        assert_eq!([a + 20 * PAGE - 1, a + 20 * PAGE, c, b + 12 * PAGE].map(held), [true, false, true, false]);
        // The first goes: its step stays for the neighbour, its pages are free for the next of that size.
        unblock(a, 20 * PAGE, Kind::Cpu);
        assert!(!held(a) && held(c));
        assert_eq!(reap_all(), 0, "both steps have pages handed out");
        // 16 pages fit in either step: the fuller one now (12 pages against 8).
        let d = block(16 * PAGE, Kind::Cpu);
        assert_eq!(d, b + 16 * PAGE);
        unblock(c, 8 * PAGE, Kind::Cpu);
        unblock(d, 16 * PAGE, Kind::Cpu);
        unblock(b, 12 * PAGE, Kind::Cpu);
        assert_eq!(reap_all(), 2);
        // The emptied steps are the buddy allocator's again.
        assert_eq!(block(4 * MIB, Kind::Cpu), base);
        assert_eq!(BREACHES.load(Relaxed), 0);
        close();
    }

    /// An empty piece of another shape makes way with no wait for the GPU, and one a storage read still writes
    /// does not: its block rests until the read is done.
    #[test]
    fn an_empty_piece_of_another_shape_makes_way() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let (title, base) = arena(64 << 20);
        let half = base + 512 * MIB;
        let big = block(20 * MIB, Kind::Gpu);
        unblock(big, 20 * MIB, Kind::Gpu);
        MADE.lock().unwrap().clear();
        let small = block(3 * MIB, Kind::Gpu);
        assert_eq!(small, half);
        assert_eq!(*GONE.lock().unwrap(), [(half, 20 * MIB, false)], "not waited for");
        assert_eq!(*MADE.lock().unwrap(), [(half, 4 * MIB, true)]);
        // The same shape again stays as it is.
        unblock(small, 3 * MIB, Kind::Gpu);
        assert_eq!(IDLE_PIECES.load(Relaxed), 1);
        assert_eq!(block(3 * MIB, Kind::Gpu), half);
        assert_eq!((MADE.lock().unwrap().len(), GONE.lock().unwrap().len(), IDLE_PIECES.load(Relaxed)), (1, 1, 0));
        // A read into it, not finished: given back, it rests and its piece is neither reaped nor reshaped.
        read_enqueued(half + 4096, 65536);
        unblock(half, 3 * MIB, Kind::Gpu);
        let other = block(MIB, Kind::Gpu);
        assert!(other >= half + 4 * MIB, "not handed out again under the read: {other:#x}");
        assert_eq!(reap_all(), 0);
        read_finished(half + 4096, 65536);
        assert_eq!(block(3 * MIB, Kind::Gpu), half, "free again once the read is done");
        // Over the budget: refused, the title told, nothing handed out.
        // SAFETY: the test's own counter.
        unsafe { (title.budget as *mut u64).write(2 << 20) };
        let mut over = map(&[4 << 20], &[4 << 20]);
        // SAFETY: a map of the title's shape, ours.
        assert!(unsafe { alloc_map_locked(over.as_mut_ptr(), Locked::of(title)) }.is_err());
        // SAFETY: the test's own flag.
        assert_eq!(unsafe { (title.starved as *const u8).read() }, 1);
        assert_eq!(BREACHES.load(Relaxed), 0);
        close();
    }

    /// The pieces' counters are what the pieces say, and no live page lies outside one.
    fn balanced() {
        let g = state();
        let st = g.as_ref().unwrap();
        assert_eq!(IDLE_PIECES.load(Relaxed), st.pieces.values().filter(|p| p.idle.is_some()).count());
        let bytes: usize = st.pieces.iter().map(|(&f, p)| st.piece_range(f, p.steps).1).sum();
        assert_eq!(COMMITTED.load(Relaxed), bytes as u64);
        assert!(st.pieces.values().all(|p| p.live != 0 || p.idle.is_some() || p.decommitting));
    }

    /// With everything given back and reaped, nothing is committed and the allocators are as new.
    fn as_new() {
        reap_all();
        balanced();
        let g = state();
        let st = g.as_ref().unwrap();
        assert_eq!((st.pieces.len(), COMMITTED.load(Relaxed), IDLE_PIECES.load(Relaxed)), (0, 0, 0));
        assert!(st.shared.iter().all(|s| s.used.is_empty()), "a shared step left taken");
        assert_eq!(st.buddy[0].free, Buddy::new(st.half).free, "the CPU's half has all its room back");
        assert_eq!(st.buddy[1].free, Buddy::new(st.pages - st.half).free, "and the GPU's");
    }

    /// An empty piece the GPU was handed is not replaced in place: the block lands elsewhere, and the piece goes
    /// with the reaper's next round, waited for, however new it is.
    #[test]
    fn a_piece_the_gpu_was_handed_is_left_to_the_reaper() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let (_, base) = arena(64 << 20);
        let a = block(2 * MIB, Kind::Cpu);
        assert_eq!(a, base);
        HANDED.lock().unwrap().insert(a);
        unblock(a, 2 * MIB, Kind::Cpu);
        state().as_mut().unwrap().keep = 100;
        let b = block(4 * MIB, Kind::Cpu);
        assert_eq!(b, base + 4 * MIB, "not over the piece");
        assert!(GONE.lock().unwrap().is_empty(), "nothing replaced");
        balanced();
        // The room set aside came back.
        assert_eq!(block(PAGE, Kind::Gpu), base + 512 * MIB);
        let long_ago = Instant::now() - Duration::from_secs(3600);
        assert_eq!(state().as_mut().unwrap().reap(long_ago), 1);
        assert_eq!(*GONE.lock().unwrap(), [(a, 2 * MIB, true)], "waited for");
        unblock(b, 4 * MIB, Kind::Cpu);
        unblock(base + 512 * MIB, PAGE, Kind::Gpu);
        state().as_mut().unwrap().keep = 0;
        as_new();
        assert_eq!(BREACHES.load(Relaxed), 0);
        close();
    }

    /// Small blocks and slots set the whole step aside, not one room of it after another.
    #[test]
    fn a_busy_step_is_set_aside_whole() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let (title, base) = arena(64 << 20);
        let big = block(4 * MIB, Kind::Cpu);
        HANDED.lock().unwrap().insert(big);
        unblock(big, 4 * MIB, Kind::Cpu);
        let small = state().as_mut().unwrap().slots(&Locked::of(title), 1, false).unwrap();
        assert_eq!(small, base + 4 * MIB);
        unslot_one(title, small);
        as_new();
        close();
    }

    fn unslot_one(title: &'static Title, at: usize) {
        state().as_mut().unwrap().unslot(&Locked::of(title), at, 1, "test");
    }

    /// The tries are bounded: past them the hand-out is refused, and every room set aside comes back.
    #[test]
    fn a_hand_out_gives_up_and_gives_back_every_room() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let (_, base) = arena(64 << 20);
        let at: Vec<usize> = (0..TRIES + 1).map(|_| block(2 * MIB, Kind::Cpu)).collect();
        at.iter().for_each(|&a| unblock(a, 2 * MIB, Kind::Cpu));
        let due = state().as_mut().unwrap().collect_reap(Instant::now() + Duration::from_secs(1), usize::MAX).0;
        assert_eq!(due.len(), TRIES + 1);
        assert_eq!(state().as_mut().unwrap().block(2 * MIB as u64, Kind::Cpu), None);
        state().as_mut().unwrap().finish_reap(&due.iter().map(|d| (d.0, true)).collect::<Vec<_>>());
        assert_eq!(block(2 * MIB, Kind::Cpu), base);
        unblock(base, 2 * MIB, Kind::Cpu);
        as_new();
        close();
    }

    /// A reshape or a commit the host refuses leaves the maps and counts whole, and the room free.
    #[test]
    fn a_refused_reshape_leaves_the_counts_whole() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let (_, base) = arena(64 << 20);
        let a = block(2 * MIB, Kind::Cpu);
        let b = block(2 * MIB, Kind::Cpu);
        unblock(a, 2 * MIB, Kind::Cpu);
        unblock(b, 2 * MIB, Kind::Cpu);
        HOST_REFUSES.store(true, Relaxed);
        assert_eq!(state().as_mut().unwrap().block(4 * MIB as u64, Kind::Cpu), None);
        balanced();
        assert_eq!(state().as_ref().unwrap().pieces.len(), 1, "the one tried is gone, the other stays");
        HOST_REFUSES.store(false, Relaxed);
        state().as_mut().unwrap().committer = |_, _, _| false;
        assert_eq!(state().as_mut().unwrap().block(4 * MIB as u64, Kind::Cpu), None);
        balanced();
        state().as_mut().unwrap().committer = counted_commit;
        assert_eq!(block(4 * MIB, Kind::Cpu), base);
        unblock(base, 4 * MIB, Kind::Cpu);
        as_new();
        close();
    }

    /// The newest empty steps stay for the next hand-outs, and one on its way back is passed over.
    #[test]
    fn empty_steps_are_kept_and_one_going_back_is_not_handed_out() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let (_, base) = arena(64 << 20);
        state().as_mut().unwrap().keep = 3;
        let at: Vec<usize> = (0..6).map(|_| block(2 * MIB, Kind::Cpu)).collect();
        at.iter().for_each(|&a| unblock(a, 2 * MIB, Kind::Cpu));
        assert_eq!(reap_all(), 3);
        // The longest idle went.
        assert_eq!(GONE.lock().unwrap().iter().map(|g| g.0).collect::<Vec<_>>(), at[..3]);
        assert_eq!(reap_all(), 0, "three stay");
        state().as_mut().unwrap().keep = 0;
        let due = state().as_mut().unwrap().collect_reap(Instant::now() + Duration::from_secs(1), 8).0;
        assert_eq!(due.len(), 3);
        // Three are gone; the next three places are on their way back, and the fourth hand-out goes past them.
        let got: Vec<usize> = (0..4).map(|_| block(2 * MIB, Kind::Cpu)).collect();
        assert_eq!(got, [base, at[1], at[2], base + 12 * MIB]);
        state().as_mut().unwrap().finish_reap(&due.iter().map(|d| (d.0, true)).collect::<Vec<_>>());
        got.iter().for_each(|&a| unblock(a, 2 * MIB, Kind::Cpu));
        as_new();
        close();
    }

    /// Random hand-outs and releases: every live one lies whole in one piece, no two overlap, and each piece's
    /// count is the pages handed out in it.
    #[test]
    fn every_hand_out_lies_in_one_piece() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let (_, base) = arena(1 << 40);
        state().as_mut().unwrap().keep = 4;
        let mut seed = 0x9e37_79b9_u64;
        let mut next = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let mut live: Vec<(usize, usize, Kind)> = Vec::new();
        let mut going: Vec<(u32, usize, usize)> = Vec::new();
        let (mut waited, mut reshaped) = (0, 0);
        for turn in 0..3000 {
            // The GPU is handed pieces now and then, and the reaper's rounds overlap hand-outs.
            if turn % 11 == 0 {
                let g = state();
                let st = g.as_ref().unwrap();
                let at: Vec<usize> = st.pieces.iter().map(|(&f, p)| st.piece_range(f, p.steps).0).collect();
                let mut handed = HANDED.lock().unwrap();
                if !at.is_empty() {
                    handed.insert(at[next(at.len() as u64) as usize]);
                }
                if turn % 55 == 0 {
                    handed.clear();
                }
            }
            if turn % 53 == 0 {
                let done: Vec<(u32, bool)> = going.drain(..).map(|d| (d.0, true)).collect();
                waited += done.len();
                state().as_mut().unwrap().finish_reap(&done);
            }
            if live.len() < 40 || next(2) == 0 && live.len() < 120 {
                let pages = 1 + if next(10) == 0 { next(200) } else { next(32) } as usize;
                let kind = if next(2) == 0 { Kind::Cpu } else { Kind::Gpu };
                if let Some(at) = state().as_mut().unwrap().block((pages * PAGE) as u64, kind) {
                    live.push((at, pages * PAGE, kind));
                }
            } else {
                let (at, len, kind) = live.swap_remove(next(live.len() as u64) as usize);
                unblock(at, len, kind);
            }
            if turn % 97 == 0 {
                going.extend(state().as_mut().unwrap().collect_reap(Instant::now() + Duration::from_secs(1), 8).0);
            }
            balanced();
            reshaped = GONE.lock().unwrap().len();
            let g = state();
            let st = g.as_ref().unwrap();
            let pieces: Vec<(usize, usize, u32)> =
                st.pieces.iter().map(|(&f, p)| (st.piece_range(f, p.steps).0, st.piece_range(f, p.steps).1, p.live)).collect();
            assert!(pieces.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0), "pieces overlap");
            let mut sorted = live.clone();
            sorted.sort_unstable_by_key(|l| l.0);
            assert!(sorted.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0), "hand-outs overlap at turn {turn}");
            for &(at, len, _) in &pieces {
                let held: usize = live.iter().filter(|l| l.0 >= at && l.0 < at + len).map(|l| l.1).sum();
                let counted: u32 = st.pieces[&(((at - base) / (2 * MIB)) as u32)].live;
                assert_eq!(held, counted as usize * PAGE, "turn {turn}");
            }
            for &(at, len, _) in &live {
                assert!(pieces.iter().any(|p| at >= p.0 && at + len <= p.0 + p.1), "{at:#x}+{len:#x} at turn {turn}");
                assert!(within_step(at, 0, usize::MAX).1 >= at + len);
            }
        }
        assert!(waited > 0 && reshaped > 0, "both ways a piece goes were taken: {waited}, {reshaped}");
        state().as_mut().unwrap().finish_reap(&going.iter().map(|d| (d.0, true)).collect::<Vec<_>>());
        live.drain(..).for_each(|(at, len, kind)| unblock(at, len, kind));
        state().as_mut().unwrap().keep = 0;
        as_new();
        assert_eq!(BREACHES.load(Relaxed), 0);
        close();
    }

    #[test]
    fn a_step_is_a_power_of_two_up_to_32_mib() {
        assert_eq!(step_asked(None), 32);
        assert_eq!(step_asked(Some("32")), 512);
        assert_eq!(step_asked(Some(" 4 ")), 64);
        for wrong in ["0", "3", "64", "x", ""] {
            assert_eq!(step_asked(Some(wrong)), 32, "{wrong:?}");
        }
    }

    fn refused(budget: u64, budget_bytes: u64, room: u64, room_bytes: u64) -> Refused {
        Refused { budget, budget_bytes, room, room_bytes }
    }

    #[test]
    fn settling_resting_entries_reuses_capacity_while_reads_remain_in_flight() {
        let mut resting = Vec::with_capacity(8);
        resting.extend([(1u32, 0usize, 1u32), (2, 0, 1), (3, 0, 1), (4, 0, 1)]);
        let capacity = resting.capacity();
        let mut released = [0u32; 2];
        let mut released_count = 0;

        settle_resting(
            &mut resting,
            |page, _, _| page % 2 == 0,
            |page, _, _| {
                released[released_count] = page;
                released_count += 1;
            },
        );

        released.sort_unstable();
        assert_eq!(released, [1, 3]);
        assert_eq!(resting.len(), 2);
        assert!(resting.iter().all(|(page, _, _)| page % 2 == 0));
        assert_eq!(resting.capacity(), capacity);

        for _ in 0..32 {
            settle_resting(
                &mut resting,
                |_, _, _| true,
                |_, _, _| panic!("in-flight entries must remain"),
            );
            assert_eq!(resting.capacity(), capacity);
        }
    }

    #[test]
    fn refusals_quiet_until_a_hand_out_is_refused() {
        let mut r = Refusals::new();
        let t0 = Instant::now();
        assert_eq!(r.note(t0, Refused::default()), None);
        assert_eq!(r.note(t0 + Duration::from_secs(600), Refused::default()), None);
    }

    #[test]
    fn first_refusal_said_at_once_then_at_most_once_a_period() {
        let mut r = Refusals::new();
        let t0 = Instant::now();
        assert_eq!(
            r.note(t0, refused(3, 3 << 20, 1, 64 << 10)),
            Some((refused(3, 3 << 20, 1, 64 << 10), None))
        );
        // Within the period: counted and summed, not said.
        assert_eq!(
            r.note(t0 + Duration::from_secs(1), refused(5, 5 << 20, 0, 0)),
            None
        );
        assert_eq!(
            r.note(
                t0 + REFUSALS_EVERY - Duration::from_millis(1),
                refused(2, 8 << 10, 4, 4 << 20)
            ),
            None
        );
        // At the period: the sums since the last line, per reason, and the time since it.
        assert_eq!(
            r.note(t0 + REFUSALS_EVERY, Refused::default()),
            Some((refused(7, (5 << 20) + (8 << 10), 4, 4 << 20), Some(REFUSALS_EVERY)))
        );
        // Counts and bytes start again from zero.
        assert_eq!(r.note(t0 + 3 * REFUSALS_EVERY, Refused::default()), None);
        assert_eq!(
            r.note(t0 + 3 * REFUSALS_EVERY, refused(0, 0, 2, 128 << 10)),
            Some((refused(0, 0, 2, 128 << 10), Some(2 * REFUSALS_EVERY)))
        );
    }

    #[test]
    fn refusals_line_says_the_bytes_refused_per_reason() {
        let line = refusals_line(
            refused(12, 48 << 20, 3, 1_258_291),
            Some(REFUSALS_EVERY),
            1998 << 20,
            2000 << 20,
            budget_from(BUDGET_ASKED),
        );
        assert_eq!(
            line,
            "streamed memory: 12 refusals of 48.0 MB in all for the title's budget and 3 of 1.2 MB \
             for room in the arena in the last 60 s (in use 1998.0 MB of a 2000.0 MB budget, \
             asked for at launch); while refused, the title may show lower-detail or \
             missing streamed models and textures"
        );
        let first = refusals_line(
            refused(1, 64 << 10, 0, 0),
            None,
            0,
            0,
            budget_from(BUDGET_TITLES),
        );
        assert!(first.contains(
            "1 refusal of 0.1 MB in all for the title's budget and 0 of 0.0 MB for room in the \
             arena since the start (in use 0.0 MB of a 0.0 MB budget, the title's own)"
        ));
        assert_eq!(budget_from(BUDGET_ASKED), "asked for at launch");
    }

    #[test]
    fn the_lock_is_taken_only_with_refusals_new_or_held() {
        assert!(!must_note(Refused::default(), false));
        assert!(must_note(Refused::default(), true));
        assert!(must_note(refused(0, 0, 1, 0), false));
        // Bytes swapped in the report after their count still go in.
        assert!(must_note(refused(0, 64 << 10, 0, 0), false));
        let mut r = Refusals::new();
        let t0 = Instant::now();
        assert!(!r.held());
        assert!(r.note(t0, refused(1, 1, 0, 0)).is_some());
        assert!(!r.held());
        assert_eq!(r.note(t0, refused(0, 0, 1, 1)), None);
        assert!(r.held());
        assert!(r.note(t0 + REFUSALS_EVERY, Refused::default()).is_some());
        assert!(!r.held());
    }

    #[test]
    fn refusal_sums_saturate() {
        let mut r = Refusals::new();
        let t0 = Instant::now();
        assert!(r.note(t0, refused(1, 1, 0, 0)).is_some());
        assert_eq!(r.note(t0, refused(1, u64::MAX, 0, 0)), None);
        assert_eq!(
            r.note(t0 + REFUSALS_EVERY, Refused::default()),
            Some((refused(1, u64::MAX, 0, 0), Some(REFUSALS_EVERY)))
        );
    }

    #[test]
    fn refusal_spin_grades_spin_yield_sleep_and_resets_on_epoch_or_success() {
        reset_refusal_spin();
        let kind = RefusalKind::Budget;
        let epoch = 42;
        for _ in 0..REFUSAL_SPIN_THRESHOLD {
            assert_eq!(refusal_backoff(note_refusal(kind, epoch)), RefusalBackoff::Spin);
        }
        for _ in REFUSAL_SPIN_THRESHOLD..REFUSAL_YIELD_THRESHOLD {
            assert_eq!(refusal_backoff(note_refusal(kind, epoch)), RefusalBackoff::Yield);
        }
        assert!(matches!(refusal_backoff(note_refusal(kind, epoch)), RefusalBackoff::Sleep(_)));
        // A release advancing the epoch resets the streak.
        assert_eq!(refusal_backoff(note_refusal(kind, epoch + 1)), RefusalBackoff::Spin);
        // A successful allocation resets the streak too.
        reset_refusal_spin();
        assert_eq!(refusal_backoff(note_refusal(kind, epoch + 1)), RefusalBackoff::Spin);
        reset_refusal_spin();
    }

    #[test]
    fn elastic_budget_lifts_out_of_low_water_ratchet_and_recovers() {
        const MIB: u64 = 1 << 20;
        let base = 3977 * MIB;
        let target = 11_100 * MIB;
        let over = target + 200 * MIB;
        let near_target = target - 100 * MIB; // under target, but inside 256 MiB GROW_HEADROOM
        let clear = target - 300 * MIB;

        // 1. Over target, shrinks in 64 MiB steps and stops at live_floor (title_used + 128 MiB).
        let mut cur = base;
        for _ in 0..40 {
            cur = next_elastic_budget(base, cur, 2500 * MIB, over, target);
        }
        assert_eq!(cur, (2500 + 128) * MIB);

        // 2. Low-water ratchet recovery: shrunk to base/2 during a quiet 1500 MiB dip,
        // then live usage climbs to 2200 MiB while still over target (and also near target).
        let shrunk = (base / 2) & !0xFFFF;
        assert_eq!(next_elastic_budget(base, shrunk, 1500 * MIB, over, target), shrunk);
        assert_eq!(next_elastic_budget(base, shrunk, 2200 * MIB, over, target), (2200 + 128) * MIB);
        assert_eq!(next_elastic_budget(base, shrunk, 2200 * MIB, near_target, target), (2200 + 128) * MIB);

        // 3. Never exceeds base even when title_used + 128 MiB > base.
        assert_eq!(next_elastic_budget(base, shrunk, base - 32 * MIB, over, target), base);

        // 4. Steps back up by 32 MiB toward base once headroom exceeds 256 MiB.
        assert_eq!(next_elastic_budget(base, 2500 * MIB, 2000 * MIB, clear, target), 2532 * MIB);
    }
}
