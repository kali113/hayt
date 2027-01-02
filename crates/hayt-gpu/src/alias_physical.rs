//! mac: stage 2's GPU side (`HAYT_ALIAS_PHYSICAL=gpu`,
//! `notes/alias-physical-design.md` §2, increment I3b).
//!
//! Each placeholder reservation of the title's (`hayt_hle`'s `xmem`) gets
//! one reserved buffer per piece of at most 4 GiB less one tile
//! (`crate::tile_plan`), and each heap-backed section (`crate::alias::
//! PhysicalHeap`) a number and a sink tile past its pages. As `xmem` maps and
//! unmaps the title's physical pages, after its CPU remap, the plan records
//! which heap tile each tile of a piece is to show. The submitting thread
//! drains it on the host queue just before the title's lists run
//! (`Host::run`): per piece one null `UpdateTileMappings` of the tiles that
//! change from a mapping, then one call per heap. The sink is zeroed before
//! each submission. A page from a section without a heap makes the pieces it
//! lands in fall back to copies.
//!
//! A start check before use: one tile of a reserved buffer over a small
//! heap, written on the CPU and copied out on the GPU, and the other way. If
//! it fails, the GPU side stays off (the heap backing stays).
//!
//! Views of the pieces are for `crate::shadow` (increment I4): [`view`].
//!
//! Canonical views (`=gpu`, I4b; `=gpu-tiles` leaves them out): each
//! heap-backed section also gets placed buffers over its heap, one per heap
//! piece (consecutive spans of at most 4 GiB less one tile), and a range that
//! is one unbroken run of one section's pages inside one heap piece is a view
//! of that buffer, so every title address of a page reaches one GPU range.
//! Views of pieces are left for scattered ranges. While views live, a page
//! is reached through one kind of range: each view holds its heap tiles
//! ([`Hold`]), and a range over tiles held by the other kind keeps a copy
//! ("mixed"). Section views do not follow remaps: a map or unmap of a page
//! under one drops it from `crate::shadow`'s registries. Piece views follow
//! (the flush remaps their tiles), but leave the registries when a remap
//! brings them a heap tile that section views hold.
//!
//! Sections alone (`=gpu-sections`, `=verify-sections`): no pieces. The plan
//! still records the title's mappings (runs are read from it), but no
//! reserved buffer is made, no tile is ever mapped, no sink is zeroed and no
//! `UpdateTileMappings` is issued: the flush only settles the plan. A run is
//! a view of its section; every other range keeps its copy. The start check
//! reads and writes a placed buffer over a heap instead of a reserved one.
//!
//! One range per page (`crate::one_range`; all canonical modes but
//! `=gpu-ranges-old` and `=verify-ranges-old`): while a view reaches a heap
//! tile, no other GPU range does. Copies the GPU side makes over title
//! memory ([`copy_made`]: title buffers and windows with no view, views'
//! own bytes off their elements) hold their pages ([`CopyHold`]); a tile
//! shown at a page under one gets no view, and views reaching it leave the
//! registries when the copy is made or the title maps it there. A piece view
//! may not reach a tile shown at two or more addresses.

use std::collections::{BTreeSet, HashMap};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, MutexGuard, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::one_range::{self as rule, Cause, Copies, Refusal};
use crate::tile_plan::{HeapTile, Never, PAGE, Plan};

/// A piece's reserved buffer and its GPU address.
struct Piece {
    buffer: ID3D12Resource,
    gpu: u64,
}

/// A section's heap: the heap, its pages and its sink tile's CPU address;
/// with canonical views (`=gpu`) its section buffers, placed buffers over its
/// pages, one per heap piece of `per` tiles from its start, with their GPU
/// addresses.
struct Heap {
    heap: ID3D12Heap,
    tiles: u32,
    sink: usize,
    sections: Vec<(ID3D12Resource, u64)>,
    per: u32,
}

/// What a view of title memory reaches its pages through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// A placed buffer over a section's heap (canonical, `=gpu`).
    Section,
    /// A reservation's piece (its reserved buffer, tiled from the heaps).
    Piece,
}

/// A live view's claim on the heap tiles it reaches (canonical views,
/// `=gpu`): counted while its `crate::shadow::Shadow` lives, given back when
/// it goes. A section view's are heap tiles `first..first + n` of heap
/// `owner`; a piece view's the tiles `first..first + n` of piece `owner`,
/// counted against whatever heap tiles they are to show.
pub(crate) struct Hold {
    id: u64,
    kind: Kind,
    owner: usize,
    first: u32,
    n: u32,
    tracked: bool,
}

impl Hold {
    fn untracked(kind: Kind) -> Hold {
        Hold {
            id: 0,
            kind,
            owner: 0,
            first: 0,
            n: 0,
            tracked: false,
        }
    }

    pub(crate) fn kind(&self) -> Kind {
        self.kind
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        if self.tracked {
            release(self);
        }
    }
}

struct State {
    plan: Plan,
    /// By piece: its buffer, unless it could not be made or was dropped.
    pieces: Vec<Option<Piece>>,
    /// Pieces that fell back to copies.
    fallen: BTreeSet<usize>,
    /// By heap number.
    heaps: Vec<Option<Heap>>,
    /// Buffers of dropped pieces, kept until the next flush: the
    /// submission before it may still read them.
    graveyard: Vec<ID3D12Resource>,
    /// Canonical views (`=gpu`): live views per heap tile, of sections and
    /// of pieces.
    holds: HashMap<HeapTile, [u32; 2]>,
    /// Live piece views per piece tile, and the heap tile they are counted
    /// against (what the tile is to show; `None`: nothing).
    piece_held: HashMap<(usize, u32), (u32, Option<HeapTile>)>,
    /// Section views still in `crate::shadow`'s registries, by hold: their
    /// title pages; and those pages, with how many such views each.
    section_live: HashMap<u64, Range<usize>>,
    section_pages: HashMap<usize, u32>,
    next_hold: u64,
    /// The one-range rule: title pages under live copies the GPU side made.
    copies: Copies,
}

// SAFETY: D3D12 objects are free-threaded, and the state is only used
// under its lock.
unsafe impl Send for State {}

static STATE: LazyLock<Mutex<State>> = LazyLock::new(|| {
    Mutex::new(State {
        plan: Plan::new(Never::Untouched),
        pieces: Vec::new(),
        fallen: BTreeSet::new(),
        heaps: Vec::new(),
        graveyard: Vec::new(),
        holds: HashMap::new(),
        piece_held: HashMap::new(),
        section_live: HashMap::new(),
        section_pages: HashMap::new(),
        next_hold: 1,
        copies: Copies::default(),
    })
});

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The counts of the physical pages line (`crate::physical_runs::GpuCounts`),
/// by index: up to [`SINCE_START`], since the last line; from it, since the
/// start.
static COUNTS: [AtomicU64; 18] = [const { AtomicU64::new(0) }; 18];
const SECTION_VIEWS: usize = 5;
const SECTION_BYTES: usize = 6;
const PIECE_VIEWS: usize = 7;
const MIXED: usize = 8;
const SECTION_DROPS: usize = 9;
const PIECE_DROPS: usize = 10;
const FALLEN: usize = 12;
const SECTION_TOTAL: usize = 13;
const PIECE_TOTAL: usize = 14;
const SHARED: usize = 15;
const KEPT: usize = 16;
const MIXED_TOTAL: usize = 17;

fn count(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
}

/// Whether views of sections come first (`=gpu`).
fn canonical() -> bool {
    crate::mac_switches::alias_physical().canonical()
}

/// Whether the reservations get pieces tiled from the heaps (all GPU modes
/// but `=gpu-sections` and `=verify-sections`).
fn pieces() -> bool {
    crate::mac_switches::alias_physical().pieces()
}

/// Whether the one-range rule holds (`crate::one_range`; canonical modes but
/// `=gpu-ranges-old` and `=verify-ranges-old`).
fn one_range() -> bool {
    crate::mac_switches::alias_physical().one_range()
}

/// The one-range rule's counts, since the last line, then since the start:
/// lookups it gave a copy for a page a copy reaches, for a piece view's page
/// shown twice, their bytes; views it made leave, their bytes.
static RULE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const RULE_COPIED: usize = 0;
const RULE_TWICE: usize = 1;
const RULE_REFUSED_BYTES: usize = 2;
const RULE_DROPS: usize = 3;
const RULE_DROP_BYTES: usize = 4;
const RULE_SINCE_START: usize = 5;

fn rule_count(i: usize, n: u64) {
    RULE[i].fetch_add(n, Relaxed);
    RULE[RULE_SINCE_START + i].fetch_add(n, Relaxed);
}

/// The rule refused a view of `bytes` bytes.
fn refused(why: Refusal, bytes: usize) {
    rule_count(
        match why {
            Refusal::Copied => RULE_COPIED,
            Refusal::TwoAddresses => RULE_TWICE,
        },
        1,
    );
    rule_count(RULE_REFUSED_BYTES, bytes as u64);
}

/// A copy the GPU side made over title memory, under the one-range rule: its
/// pages in the reservations count as reached through a copy while it lives
/// (`crate::shadow::Shadow` holds it).
pub(crate) struct CopyHold {
    runs: rule::Counted,
}

impl Drop for CopyHold {
    fn drop(&mut self) {
        state().copies.remove(&self.runs);
    }
}

/// Title ranges whose views the one-range rule makes leave the registries:
/// [`Leave::now`], with no lock of `crate::shadow`'s held.
#[must_use]
pub(crate) struct Leave(Vec<Range<usize>>);

impl Leave {
    /// The views over the ranges leave the registries (counted).
    pub(crate) fn now(self) {
        for range in self.0 {
            let (n, bytes) = crate::shadow::drop_views_counted(range.start as u64, range.end as u64, None);
            rule_count(RULE_DROPS, n as u64);
            rule_count(RULE_DROP_BYTES, bytes);
        }
    }
}

/// The GPU side made a copy of title memory `[from, to)` (a title buffer or a
/// window `view` and `window` gave none, or a view's own bytes off its
/// elements): under the one-range rule its pages in the reservations count
/// as reached through a copy while the hold lives, and the views reaching
/// the heap tiles they show leave (the [`Leave`], once the caller's locks are
/// gone). `None` when the rule is off or no page is in a reservation.
pub(crate) fn copy_made(from: usize, to: usize) -> Option<(CopyHold, Leave)> {
    if !on() || !one_range() || to <= from {
        return None;
    }
    let mut st = state();
    let State { plan, copies, holds, .. } = &mut *st;
    let runs = copies.add(plan, from, to);
    if runs.is_empty() {
        return None;
    }
    let gone = rule::leaving(plan, copies, from, to, Cause::Copy, pieces(), |t| {
        holds.get(&t).copied().unwrap_or_default()
    });
    Some((CopyHold { runs }, Leave(gone)))
}


/// Whether the GPU side is on: `HAYT_ALIAS_PHYSICAL=gpu` (or
/// `gpu-single`), the heap backing on (`crate::alias::physical_on`), and the
/// start check passed. Decided once, at the title's first reservation or
/// physical allocation.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let mode = crate::mac_switches::alias_physical();
        if !mode.gpu() {
            return false;
        }
        if !crate::alias::physical_on() {
            tracing::warn!(
                "{}: the GPU side stays off: the heap backing is off (its own line says why)",
                mode.name()
            );
            return false;
        }
        // It counts on `Host::run` finishing each submission before it
        // prepares the next: then a CPU wait drops the GPU's lines of every
        // range between them. With flights a page shown at two addresses,
        // two pieces, would read stale across submissions (probes 5 and 8;
        // `notes/alias-physical-design.md` §3, stage 3's job). The aliasing,
        // and with it the heap backing, may be on with flights since
        // `HAYT_FLIGHTS_WITH=alias`; this side stays off.
        if crate::host::unwaited::flights::on() {
            tracing::warn!(
                "{}: the GPU side stays off: HAYT_FLIGHTS is on, and pages shown at two addresses would read stale \
                 across submissions (stage 3); the heap backing stays",
                mode.name()
            );
            return false;
        }
        let checked = if mode.pieces() {
            start_check()
        } else {
            start_check_placed()
        };
        match checked {
            Ok(()) => {
                crate::physical_runs::gpu_on();
                let checked = if mode.verify() {
                    " to be checked, not drawn through: every lookup keeps its host copy, and each view the \
                     GPU side would have bound is compared on the CPU with the title's bytes (alias verify lines)"
                } else {
                    ""
                };
                if mode.pieces() {
                    tracing::info!(
                        "{}: the GPU side is on{checked}: one reserved buffer per piece of at most 4 GiB less a tile \
                         of each placeholder reservation, tiled from the sections' heaps as the title maps its pages, \
                         flushed before each submission (nulls first, unmapped tiles on a zeroed sink){}; the start \
                         check passed",
                        mode.name(),
                        if mode.canonical() {
                            "; a range that is one run of a section's pages is a view of a placed buffer over the \
                             section's heap (canonical views), other ranges in one piece views of the piece"
                        } else {
                            "; ranges in one piece are views of the piece"
                        }
                    );
                } else {
                    tracing::info!(
                        "{}: the GPU side is on{checked}, views of sections only: a range that is one run of a \
                         section's pages is a view of a placed buffer over the section's heap, every other range keeps \
                         its host copy; no reserved pieces, no tile mappings, no sink; the start check (a placed \
                         buffer) passed",
                        mode.name()
                    );
                }
                true
            }
            Err(why) => {
                tracing::warn!(
                    "{}: the GPU side stays off: the start check failed: {why} (the heap backing stays)",
                    mode.name()
                );
                false
            }
        }
    })
}

/// Whether the GPU side runs only to be checked (`=verify`, `=verify-tiles`):
/// [`view`] and [`window`] answer as with `=gpu`, but `crate::shadow` keeps
/// its copies and hands the views to `crate::alias_verify`, which checks them
/// on the CPU. One load and a branch after the first call.
pub(crate) fn verifying() -> bool {
    static VERIFY: OnceLock<bool> = OnceLock::new();
    *VERIFY.get_or_init(|| on() && crate::mac_switches::alias_physical().verify())
}

/// `f` with the plan as xmem maps it now and a reader of heap tiles' bytes
/// through their heaps' CPU mappings (`tile`, offset in it, out; false for
/// a heap that is gone or a tile past it): the verify mode's compare
/// (`crate::alias_verify`). Under the state lock: `f` must take none of
/// `crate::shadow`'s.
pub(crate) fn with_plan<R>(f: impl FnOnce(&Plan, &dyn Fn(HeapTile, usize, &mut [u8]) -> bool) -> R) -> R {
    let st = state();
    let heaps: Vec<Option<(usize, u32)>> = st
        .heaps
        .iter()
        .map(|h| h.as_ref().map(|h| (h.sink - h.tiles as usize * PAGE, h.tiles)))
        .collect();
    let read = |t: HeapTile, offset: usize, out: &mut [u8]| {
        let Some(Some((cpu, tiles))) = heaps.get(t.heap as usize).copied() else {
            return false;
        };
        if t.tile >= tiles || offset + out.len() > PAGE {
            return false;
        }
        // SAFETY: inside heap `t.heap`'s CPU mapping, alive while the state
        // lock holds its entry; the GPU may write it meanwhile (then the
        // bytes are as racy as the title's own reads).
        unsafe {
            std::ptr::copy_nonoverlapping(
                (cpu + t.tile as usize * PAGE + offset) as *const u8,
                out.as_mut_ptr(),
                out.len(),
            )
        };
        true
    };
    f(&st.plan, &read)
}



/// The heap numbered `id` is released (its section's views are gone).
pub(crate) fn heap_dropped(id: u32) {
    let mut st = state();
    if let Some(heap) = st.heaps.get_mut(id as usize) {
        *heap = None;
    }
}


/// A placeholder reservation of 64 KiB pages at `[at, at + len)`: its pieces'
/// reserved buffers (address space only until mapped).
pub fn reserved(at: usize, len: usize) {
    if !on() {
        return;
    }
    return;
}

/// `xmem` mapped `[at, at + len)` (whole pages) to the pages from `first` on
/// of the heap numbered `heap`, or of a section without one (`None`).
pub fn mapped(at: usize, len: usize, heap: Option<u32>, first: u32) {
    if !on() {
        return;
    }
    let mut st = state();
    let mut fell = Vec::new();
    let mut drops = Vec::new();
    let mut leave = Vec::new();
    match heap.filter(|&h| st.heaps.get(h as usize).is_some_and(Option::is_some)) {
        Some(heap) => {
            if canonical() {
                drops = changing(&mut st, at, len, |k| {
                    Some(HeapTile {
                        heap,
                        tile: first + k as u32,
                    })
                });
            }
            st.plan.map(at, len, HeapTile { heap, tile: first });
            // One range per page: a tile views reach, now shown under a copy
            // (or, for piece views, shown twice), takes them out.
            if one_range() {
                let State { plan, copies, holds, .. } = &*st;
                leave = rule::leaving(plan, copies, at, at + len, Cause::Map, pieces(), |t| {
                    holds.get(&t).copied().unwrap_or_default()
                });
            }
        }
        None => {
            for id in st.plan.pieces_of(at, len) {
                if st.fallen.insert(id) {
                    fell.extend(st.plan.piece(id));
                    count(FALLEN, 1);
                    tracing::warn!(
                        at = format_args!("{at:#x}"),
                        len,
                        piece = id,
                        "HAYT_ALIAS_PHYSICAL=gpu: a page of a section without a heap is mapped in a piece of a \
                         reservation: that piece keeps copies"
                    );
                }
            }
        }
    }
    drop(st);
    // Its views leave the registries; new copies take their ranges.
    for range in fell {
        crate::shadow::drop_views(range.start as u64, range.end as u64, None);
    }
    dropped(drops);
    Leave(leave).now();
}

/// `xmem` unmapped `[at, at + len)` (whole pages).
pub fn unmapped(at: usize, len: usize) {
    if !on() {
        return;
    }
    let mut st = state();
    let drops = if canonical() {
        changing(&mut st, at, len, |_| None)
    } else {
        Vec::new()
    };
    st.plan.unmap(at, len);
    drop(st);
    dropped(drops);
}

/// Before the plan takes a change of title pages `[at, at + len)` (page `k`
/// to show `to(k)`), with canonical views: the live views it affects. A
/// section view over a page that changes is to leave the registries. Piece
/// views follow: their counts move to the tile's new heap tile, and they are
/// to leave the registries when section views hold that one. The title
/// ranges to drop, by kind.
fn changing(
    st: &mut State,
    at: usize,
    len: usize,
    to: impl Fn(usize) -> Option<HeapTile>,
) -> Vec<(Range<usize>, Kind)> {
    let mut out: Vec<(Range<usize>, Kind)> = Vec::new();
    if st.section_pages.is_empty() && st.piece_held.is_empty() {
        return out;
    }
    let push = |out: &mut Vec<(Range<usize>, Kind)>, page: usize, kind: Kind| {
        if let Some((range, _)) = out.iter_mut().rev().find(|(_, k)| *k == kind)
            && range.end == page
        {
            range.end += PAGE;
            return;
        }
        out.push((page..page + PAGE, kind));
    };
    let State {
        plan,
        holds,
        piece_held,
        section_pages,
        ..
    } = st;
    for k in 0..len / PAGE {
        let page = at + k * PAGE;
        let Some((id, tile)) = plan.tile_of(page) else {
            continue;
        };
        let new = to(k);
        if plan.current(id, tile) == new {
            continue;
        }
        if section_pages.get(&(page / PAGE)).is_some_and(|&n| n > 0) {
            push(&mut out, page, Kind::Section);
        }
        if let Some(entry) = piece_held.get_mut(&(id, tile)) {
            let (n, old) = *entry;
            entry.1 = new;
            if let Some(old) = old {
                take(holds, old, 1, n);
            }
            if let Some(new) = new {
                let held = holds.entry(new).or_default();
                held[1] += n;
                if held[0] > 0 {
                    push(&mut out, page, Kind::Piece);
                }
            }
        }
    }
    out
}

/// The views [`changing`] found leave the registries (no lock of ours held).
fn dropped(drops: Vec<(Range<usize>, Kind)>) {
    for (range, kind) in drops {
        let n = crate::shadow::drop_views(range.start as u64, range.end as u64, Some(kind));
        count(
            if kind == Kind::Section {
                SECTION_DROPS
            } else {
                PIECE_DROPS
            },
            n as u64,
        );
    }
}

/// `n` fewer live views of kind `kind` (0 sections, 1 pieces) reach heap
/// tile `t`.
fn take(holds: &mut HashMap<HeapTile, [u32; 2]>, t: HeapTile, kind: usize, n: u32) {
    if let Some(held) = holds.get_mut(&t) {
        held[kind] = held[kind].saturating_sub(n);
        if *held == [0, 0] {
            holds.remove(&t);
        }
    }
}

/// A section view's title pages are no longer in the registries.
fn leave(st: &mut State, id: u64) {
    if let Some(range) = st.section_live.remove(&id) {
        for page in range {
            if let Some(n) = st.section_pages.get_mut(&page) {
                *n -= 1;
                if *n == 0 {
                    st.section_pages.remove(&page);
                }
            }
        }
    }
}

/// `crate::shadow` dropped the view holding `hold` from its registries; it
/// may live on in lists.
pub(crate) fn left(hold: &Hold) {
    if hold.tracked && hold.kind == Kind::Section {
        leave(&mut state(), hold.id);
    }
}

/// A view is gone: its tiles are given back.
fn release(hold: &Hold) {
    let mut st = state();
    match hold.kind {
        Kind::Section => {
            for k in 0..hold.n {
                let t = HeapTile {
                    heap: hold.owner as u32,
                    tile: hold.first + k,
                };
                take(&mut st.holds, t, 0, 1);
            }
            leave(&mut st, hold.id);
        }
        Kind::Piece => {
            let State {
                holds, piece_held, ..
            } = &mut *st;
            for tile in hold.first..hold.first + hold.n {
                let key = (hold.owner, tile);
                let Some(entry) = piece_held.get_mut(&key) else {
                    continue;
                };
                if let Some(t) = entry.1 {
                    take(holds, t, 1, 1);
                }
                entry.0 -= 1;
                if entry.0 == 0 {
                    piece_held.remove(&key);
                }
            }
        }
    }
}



/// A view of title memory (I4, I4b): the buffer it is in (a piece's
/// reserved buffer, or a section buffer), the GPU address of the range's
/// first byte, its offset in the buffer, the title range it covers, and its
/// claim on the tiles.
pub(crate) struct View {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) gpu: u64,
    pub(crate) base: u64,
    pub(crate) range: Range<usize>,
    pub(crate) hold: Hold,
    /// What its buffer's bytes show (`crate::verify_plan::Reach`): the
    /// piece's tiles, or the section buffer's heap tiles.
    pub(crate) reach: crate::verify_plan::Reach,
}

/// The view title memory `[from, to)` (a title buffer) gets, if any
/// (`crate::shadow`). With `=gpu` first a view of its section, when the range
/// is one unbroken run of one section's pages inside one heap piece. Else a
/// view of the piece it lies in wholly, if that has a buffer and has not
/// fallen back, and (`gpu-single`) has no page shown at two or more
/// addresses as last flushed. `None` (a copy) also when the range's tiles
/// are held by live views of the other kind (mixed, `=gpu`).
pub(crate) fn view(from: usize, to: usize) -> Option<View> {
    if !on() || to <= from {
        return None;
    }
    // Carved out of aliasing for withheld writes (`HAYT_WITHHELD_COPIES`).
    if crate::shadow::carved(from as u64, to as u64) {
        return None;
    }
    let mut st = state();
    // A range that starts in no piece is not ours to count.
    st.plan.locate(from, from + 1)?;
    if canonical() {
        match section_view(&mut st, from, to) {
            Some(Ok(view)) => return Some(view),
            Some(Err(Mixed)) => return None,
            None => {}
        }
    }
    // Sections alone: not one run, a copy.
    if !pieces() {
        return None;
    }
    piece_view(&mut st, from, to)
}

/// The view a range outside title buffers around `[address, end)` gets
/// (`crate::shadow`'s windows), if any: with `=gpu`, for a run, a view of its
/// section over the longest run holding it inside the `block`-aligned window
/// around it and inside its heap piece; else a view of its piece over its own
/// pages. With `=gpu-tiles` and `=gpu-single`, a view of its piece over the
/// 256 MiB block holding it, cut to the piece.
pub(crate) fn window(address: usize, end: usize, block: usize) -> Option<View> {
    if !on() || end <= address || crate::shadow::carved(address as u64, end as u64) {
        return None;
    }
    let mut st = state();
    let (id, _) = st.plan.locate(address, address + 1)?;
    if st.fallen.contains(&id) || (pieces() && st.pieces.get(id).is_none_or(Option::is_none)) {
        return None;
    }
    let piece = st.plan.piece(id)?;
    let (from, to) = if canonical() {
        let lo = address / block * block;
        let hi = end.checked_next_multiple_of(block)?;
        if let Some(run) = section_run(&st, address, end, lo, hi) {
            match section_view(&mut st, run.start, run.end) {
                Some(Ok(view)) => return Some(view),
                Some(Err(Mixed)) => return None,
                None => {}
            }
        }
        // Sections alone: not one run, a copy.
        if !pieces() {
            return None;
        }
        (
            (address / PAGE * PAGE).max(piece.start),
            end.checked_next_multiple_of(PAGE)?.min(piece.end),
        )
    } else {
        const BLOCK: usize = 256 << 20;
        (
            (address & !(BLOCK - 1)).max(piece.start),
            end.checked_next_multiple_of(BLOCK)?.min(piece.end),
        )
    };
    if end > to {
        return None;
    }
    piece_view(&mut st, from, to)
}

/// A range's tiles are held by live views of the other kind: it keeps a copy.
struct Mixed;

/// The longest run holding `[address, end)` within `[lo, hi)` and its heap
/// piece, if `[address, end)` is a run whose section has section buffers.
fn section_run(st: &State, address: usize, end: usize, lo: usize, hi: usize) -> Option<Range<usize>> {
    let (first, _) = st.plan.run(address, end)?;
    let heap = st.heaps.get(first.heap as usize)?.as_ref()?;
    if heap.sections.is_empty() {
        return None;
    }
    let j = first.tile / heap.per;
    let tiles = j * heap.per..((j + 1) * heap.per).min(heap.tiles);
    Some(st.plan.run_around(address, end, lo, hi, tiles)?.0)
}

/// `[from, to)` as a view of its section: `None` if it is not one run of a
/// section with section buffers inside one heap piece (or a page of it is in
/// a piece that fell back), and also when piece views hold its tiles only
/// through the range's own piece tiles (a title buffer inside a bigger one
/// that is a view of the piece: a view of the piece then reaches the same GPU
/// range those views do, no new one); `Mixed` if piece views hold one of its
/// tiles through other title addresses.
fn section_view(st: &mut State, from: usize, to: usize) -> Option<Result<View, Mixed>> {
    let (first, n) = st.plan.run(from, to)?;
    let heap = st.heaps.get(first.heap as usize)?.as_ref()?;
    let j = crate::tile_plan::heap_piece(first.tile, n, heap.per)?;
    if first.tile + n > heap.tiles {
        return None;
    }
    let (buffer, gpu) = heap.sections.get(j as usize)?.clone();
    let base = u64::from(first.tile - j * heap.per) * PAGE as u64 + (from % PAGE) as u64;
    let reach = crate::verify_plan::Reach::Section {
        heap: first.heap,
        tile0: j * heap.per,
        tiles: heap.per.min(heap.tiles - j * heap.per),
    };
    let pages = from / PAGE * PAGE..to.next_multiple_of(PAGE);
    if st
        .plan
        .pieces_of(pages.start, pages.len())
        .iter()
        .any(|id| st.fallen.contains(id))
    {
        return None;
    }
    // One range per page: no view where a copy reaches a tile.
    if one_range()
        && let Some(why) = rule::refuse(&st.plan, &st.copies, from, to, false)
    {
        refused(why, to - from);
        return Some(Err(Mixed));
    }
    let tiles = (0..n).map(|k| HeapTile {
        heap: first.heap,
        tile: first.tile + k,
    });
    let mut held = false;
    for (k, t) in tiles.clone().enumerate() {
        let Some(pieces) = st.holds.get(&t).map(|h| h[1]).filter(|&n| n > 0) else {
            continue;
        };
        held = true;
        let own = st
            .plan
            .tile_of(pages.start + k * PAGE)
            .and_then(|key| st.piece_held.get(&key))
            .map_or(0, |entry| entry.0);
        if own != pieces {
            count(MIXED, 1);
            count(MIXED_TOTAL, 1);
            return Some(Err(Mixed));
        }
    }
    if held {
        return None;
    }
    for t in tiles {
        st.holds.entry(t).or_default()[0] += 1;
    }
    let id = st.next_hold;
    st.next_hold += 1;
    for page in pages.start / PAGE..pages.end / PAGE {
        *st.section_pages.entry(page).or_default() += 1;
    }
    st.section_live.insert(id, pages.start / PAGE..pages.end / PAGE);
    count(SECTION_VIEWS, 1);
    count(SECTION_TOTAL, 1);
    count(SECTION_BYTES, (to - from) as u64);
    Some(Ok(View {
        buffer,
        gpu: gpu + base,
        base,
        range: from..to,
        hold: Hold {
            id,
            kind: Kind::Section,
            owner: first.heap as usize,
            first: first.tile,
            n,
            tracked: true,
        },
        reach,
    }))
}

/// `[from, to)` as a view of the piece it lies in wholly (I4's views), with
/// its tiles held when views of sections are on.
fn piece_view(st: &mut State, from: usize, to: usize) -> Option<View> {
    let kept = || {
        count(KEPT, 1);
        None
    };
    let Some((id, offset)) = st.plan.locate(from, to) else {
        return kept();
    };
    if st.fallen.contains(&id) {
        return kept();
    }
    let Some((buffer, gpu)) = st
        .pieces
        .get(id)
        .and_then(Option::as_ref)
        .map(|p| (p.buffer.clone(), p.gpu))
    else {
        return kept();
    };
    let (first, last) = (
        offset / PAGE as u32,
        (offset as usize + (to - from)).div_ceil(PAGE) as u32,
    );
    let shared = st.plan.shared(id, first, last - first);
    if shared
        && crate::mac_switches::alias_physical() == crate::mac_switches::AliasPhysical::GpuSingle
    {
        return kept();
    }
    // One range per page: no piece view where a copy reaches a tile, or over
    // a tile shown at another address (another piece tile, another range).
    if one_range()
        && let Some(why) = rule::refuse(&st.plan, &st.copies, from, to, true)
    {
        refused(why, to - from);
        return None;
    }
    let hold = if canonical() {
        let held = |t: u32| {
            st.plan
                .current(id, t)
                .is_some_and(|h| st.holds.get(&h).is_some_and(|h| h[0] > 0))
        };
        if (first..last).any(held) {
            count(MIXED, 1);
            count(MIXED_TOTAL, 1);
            return None;
        }
        for tile in first..last {
            let now = st.plan.current(id, tile);
            let entry = st.piece_held.entry((id, tile)).or_insert((0, now));
            entry.0 += 1;
            if let Some(t) = entry.1 {
                st.holds.entry(t).or_default()[1] += 1;
            }
        }
        let hold = st.next_hold;
        st.next_hold += 1;
        Hold {
            id: hold,
            kind: Kind::Piece,
            owner: id,
            first,
            n: last - first,
            tracked: true,
        }
    } else {
        Hold::untracked(Kind::Piece)
    };
    count(PIECE_VIEWS, 1);
    count(PIECE_TOTAL, 1);
    if shared {
        count(SHARED, 1);
    }
    Some(View {
        buffer,
        gpu: gpu + u64::from(offset),
        base: u64::from(offset),
        range: from..to,
        hold,
        reach: crate::verify_plan::Reach::Piece { piece: id },
    })
}



/// Live views holding heap tile `(heap, tile)`: of sections, of pieces.
#[cfg(test)]
fn holds_at(heap: u32, tile: u32) -> [u32; 2] {
    state()
        .holds
        .get(&HeapTile { heap, tile })
        .copied()
        .unwrap_or_default()
}

/// The heap tile `at`'s page shows through its piece, as last flushed:
/// (heap number, tile); `None` for the sink or a tile never mapped. Tests.
pub fn tile_at(at: usize) -> Option<(u32, u32)> {
    let st = state();
    let (id, offset) = st.plan.locate(at, at + 1)?;
    st.plan
        .shows(id, offset / PAGE as u32)
        .map(|t| (t.heap, t.tile))
}

/// Flushes every change, lazy or not, on a queue of the host device's own
/// (tests of `hayt_hle`'s hooks, which have no submission).
pub fn flush_now() -> bool {
    return false;
}







/// One tile of a reserved buffer over a heap: the CPU's words read by a GPU
/// copy, a GPU copy's words read by the CPU, and a tile never mapped reads
/// zero (as the design takes it, `tile_plan::Never::Untouched`).
fn start_check() -> Result<(), String> {
    Err("no host device".into())
}

/// The start check of sections alone (`=gpu-sections`): a placed buffer over
/// a heap, as the section buffers are, not CPU-mapped: the CPU's words read by
/// a GPU copy out of it, a GPU copy's words into it read by the CPU through
/// the heap's own mapping. No tile is mapped.
fn start_check_placed() -> Result<(), String> {
    Err("no host device".into())
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::time::Instant;
    use super::*;
    use windows::core::s;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    use std::sync::Arc;
    use std::sync::atomic::AtomicU32;

    /// The tiles of a heap piece for heaps made while it is set (0: the
    /// default), to make heaps of a few pages with more than one piece.
    pub(super) static HEAP_PIECE_TILES: AtomicU32 = AtomicU32::new(0);

    /// Canonical views are on (`HAYT_ALIAS_PHYSICAL=gpu` under Wine).
    fn canonical_on() -> bool {
        if on() && canonical() && !verifying() {
            return true;
        }
        eprintln!("skipped: HAYT_ALIAS_PHYSICAL=gpu (canonical views) is not on here");
        false
    }

    /// The GPU side is on with pieces (all GPU modes but `=gpu-sections`), not
    /// to verify.
    fn pieces_on() -> bool {
        if on() && !verifying() && pieces() {
            return true;
        }
        eprintln!("skipped: needs the GPU side with pieces (HAYT_ALIAS_PHYSICAL=gpu or =gpu-tiles) under Wine");
        false
    }

    /// `HAYT_ALIAS_PHYSICAL=verify` is on (under Wine).
    fn verify_on() -> bool {
        if verifying() && canonical() {
            return true;
        }
        eprintln!("skipped: HAYT_ALIAS_PHYSICAL=verify is not on here");
        false
    }

    const SHADER: &str = r"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
cbuffer Params : register(b0) { uint words; uint add; uint pad0; uint pad1; };
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint i = id.x;
    if (i >= words) return;
    dst.Store(i * 4, src.Load(i * 4) + add);
}
";
    const WORDS: usize = PAGE / 4;

    fn word(i: usize, seed: u32) -> u32 {
        (i as u32).wrapping_mul(0x9e37_79b1) ^ seed
    }

    /// Title memory of `pages` pages, its own reservation in the plan.
    struct Title {
        at: usize,
        pages: usize,
    }

    impl Title {
        fn new(pages: usize) -> Title {
            // SAFETY: a fresh allocation for the test.
            let at = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    pages * PAGE,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
            } as usize;
            assert_ne!(at, 0);
            reserved(at, pages * PAGE);
            Title { at, pages }
        }

        fn page(&self, k: usize) -> usize {
            assert!(k < self.pages);
            self.at + k * PAGE
        }

        /// Page `k` shows heap page `p`, on the CPU (as `xmem` remaps its
        /// views) and in the plan.
        fn show(&self, heap: &crate::alias::PhysicalHeap, k: usize, p: usize) {
            // SAFETY: our own title memory.
            assert!(unsafe { heap.alias_view(self.page(k), p * PAGE, PAGE) });
            mapped(self.page(k), PAGE, heap.id(), p as u32);
        }

        /// The CPU's words at page `k`.
        fn words(&self, k: usize) -> &[u32] {
            // SAFETY: a mapped page of ours.
            unsafe { std::slice::from_raw_parts(self.page(k) as *const u32, WORDS) }
        }

        fn fill(&self, k: usize, seed: u32) {
            // SAFETY: a mapped page of ours.
            let page = unsafe { std::slice::from_raw_parts_mut(self.page(k) as *mut u32, WORDS) };
            for (i, w) in page.iter_mut().enumerate() {
                *w = word(i, seed);
            }
        }
    }

    impl Drop for Title {
        fn drop(&mut self) {
            // SAFETY: our own allocation.
            unsafe { VirtualFree(self.at as *mut _, 0, MEM_RELEASE) };
        }
    }

    /// The GPU address of title page `at` through its piece (with `=gpu` too,
    /// where a lookup would give a single page a view of its section).
    fn gpu_at(at: usize) -> u64 {
        let st = state();
        let (id, offset) = st.plan.locate(at, at + PAGE).expect("in a piece");
        st.pieces[id].as_ref().expect("a piece's buffer").gpu + u64::from(offset)
    }




    /// A range across the line between two pieces keeps a copy; one inside
    /// the second piece is a view.
    #[test]
    fn a_straddling_range_keeps_a_copy() {
        if !pieces_on() {
            return;
        }
        use windows_sys::Win32::System::Memory::PAGE_NOACCESS;
        let len = crate::tile_plan::PIECE + 4 * PAGE;
        // SAFETY: address space for the test, two pages at the line committed.
        let at =
            unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        reserved(at, len);
        let line = at + crate::tile_plan::PIECE;
        // SAFETY: inside the reservation above.
        assert!(
            !unsafe {
                VirtualAlloc(
                    (line - PAGE) as *const _,
                    2 * PAGE,
                    MEM_COMMIT,
                    PAGE_READWRITE,
                )
            }
            .is_null()
        );
        // Inside first: the copy window the range across would make holds it.
        let inside = crate::shadow::find(line as u64 + 64, 16).expect("a view");
        assert!(inside.is_view(), "inside the second piece: a view");
        assert!(inside.range().0 >= line as u64);
        let across = crate::shadow::find(line as u64 - 64, 128).expect("a copy");
        assert!(!across.is_view(), "across the pieces' line: a copy");
        // Its window copy goes, so that later tests' memory there starts clean.
        drop((inside, across));
        crate::shadow::forget_windows(at as u64, (at + len) as u64);
        // SAFETY: our reservation.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }





    /// I4b: a remap of a page under a view of its section drops the view
    /// from the registry (it does not follow remaps); while it lives on, a
    /// new lookup there keeps a copy (mixed). A view of a piece follows
    /// remaps and stays.
    #[test]
    fn a_remap_drops_a_section_view() {
        if !canonical_on() {
            return;
        }
        let heap = crate::alias::physical_heap(4 * PAGE).expect("a heap");
        let t = Title::new(2);
        t.show(&heap, 0, 0);
        t.show(&heap, 1, 1);
        let start = t.page(0) as u64;
        crate::shadow::register(0xa1_0040, start, 2 * PAGE as u64);
        let section = crate::shadow::find(start + 8, 8).expect("a view");
        assert_eq!(section.view_kind(), Some(Kind::Section));
        assert_eq!(section.base(), 0);
        // Page 1 shows heap page 2 now: no run, and the old view is out.
        t.show(&heap, 1, 2);
        let next = crate::shadow::find(start + 8, 8).expect("a copy");
        assert!(!Arc::ptr_eq(&section, &next), "the section view left the registry");
        assert!(!next.is_view(), "the old view still holds heap page 0: a copy (mixed)");
        crate::shadow::unregister(0xa1_0040, start);
        drop((section, next));
        if !pieces() {
            return;
        }
        // A view of the piece, then a remap under it: it follows, and stays.
        crate::shadow::register(0xa1_0041, start, 2 * PAGE as u64);
        let piece = crate::shadow::find(start + 8, 8).expect("a view");
        assert_eq!(piece.view_kind(), Some(Kind::Piece));
        t.show(&heap, 1, 3);
        let again = crate::shadow::find(start + 8, 8).expect("a view");
        assert!(Arc::ptr_eq(&piece, &again), "the piece view stays");
        let id = heap.id().expect("a heap of the pieces'");
        assert_eq!(holds_at(id, 3), [0, 1], "its hold moved to the new heap tile");
        assert_eq!(holds_at(id, 2), [0, 0]);
        crate::shadow::unregister(0xa1_0041, start);
    }





    /// Where the window starts that holds a test's loose ranges: the first
    /// 4 MiB line in `t` (of 192 pages, so one window and the next lie in it).
    fn window_in(t: &Title) -> usize {
        let block = crate::shadow::loose_window_bytes() as usize;
        let w0 = t.at.next_multiple_of(block);
        assert!(w0 + 2 * block <= t.at + t.pages * PAGE);
        w0
    }


}
