//! mac: the relay
//! (`HAYT_LANDER=2`; off by default, and `=1` or unset behave as
//! before): several title submissions are on the host GPU at once.
//!
//! - [`crate::host::Host::run`] gives submission N+1 to the GPU without
//!   waiting for N. Each submission given joins a line of flights in send
//!   order ([`fly`]), with what it may write (its declared ranges, in whole
//!   pages where its writes are marked, what its work for after and its
//!   texture copy-backs land in; every copy if it runs title-memory
//!   programs), what it reads through copies, and the Signals put behind
//!   it.
//! - Once the GPU has run a flight, its look is done under the submission
//!   lock (by whoever holds it at a gate or the hand-over, or by our
//!   thread when the lock is free, `Host::relay_looks`): its write set
//!   becomes exact (the marked pages) and its landing goes to our thread.
//! - Our thread ([`thread`]) lands flights in send order: copy-back, work
//!   for after, bottom-of-pipe words, then the title's Signals behind the
//!   flight ([`tell`]). The title is never told of a flight before its
//!   copy-back is in title memory.
//! - Settle points ([`wait_upto`], counted by [`Why`] on the `lander:`
//!   line): what could see or change what a flight owes waits until the
//!   flights concerned have landed. No speculation: a title copy or fill
//!   that only reads a range a flight may write waits too, and a refresh
//!   where the title wrote under a flight's writes waits (no byte merge).
//!
//! Declared writes ([`declare`]): pending ranges are counted per flight
//! (`crate::shadow::Shadow::writing_by`), so on an
//! aliased copy several flights in the air may declare writes. On a copy
//! that is not aliased (a snapshot or armed pages per copy, and a landing
//! that writes the copy) a declaration still waits for the last flight that
//! may write it ([`Why::Declare`]).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::Ordering::{Acquire, Relaxed};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Instant;

use super::lander::{self, Why, join, touches};
use crate::shadow::Shadow;

mod ahead;
pub(crate) mod declare_all;
pub(crate) mod gpu_copies;
pub(crate) mod outside_views;
pub(crate) mod heaps;
pub(crate) mod marks;
mod programs;
pub(crate) mod textures_ahead;
pub(crate) mod uploads;
#[cfg(test)]
pub(crate) use ahead::{FORCED as AHEAD_FORCED, counts as ahead_counts, reset as ahead_reset};

/// Whether the relay is on (`HAYT_LANDER=2`, [`lander::mode`]).
pub(crate) fn on() -> bool {
    lander::mode() == lander::Mode::Relay
}


/// Tests: the cap, if not 0.
#[cfg(test)]
pub(crate) static FORCED_CAP: AtomicU64 = AtomicU64::new(0);

/// Copies with their ranges (from, to) at title addresses.
pub(crate) type ByCopy = Vec<(Arc<Shadow>, Vec<(usize, usize)>)>;

/// What is known of a submission when it is given (from its lists' steps).
#[derive(Default)]
pub(crate) struct Plan {
    /// Its title lists (addresses): one given again waits for it.
    pub(crate) lists: Vec<usize>,
    /// Host lists it holds (the cap).
    pub(crate) host_lists: usize,
    /// It runs an upload list of ours (one per submission, reset by the next).
    pub(crate) uploads: bool,
    /// mac (`HAYT_RELAY_UPLOADS`, [`uploads`]): the upload slot its
    /// upload list and staging took.
    pub(crate) upload_slot: Option<usize>,
    /// It runs title-memory programs: they write copies at addresses they
    /// compute, so until its look it may write every copy, and their tables
    /// are rewritten in place by the next one's `Step::Memory`.
    pub(crate) memory: bool,
    /// mac (title-memory programs, 30 November): with [`Plan::memory`],
    /// what those programs can write, per page table they use: the copies
    /// the table names at the hand-over, in whole pages
    /// (`crate::memory::reach`). Kept until the landing, which copies their
    /// marked pages back (the look does not read their bitmaps). `None`: a
    /// table not found, then every copy until the look, as before.
    pub(crate) programs: Option<Vec<Arc<Vec<(usize, usize)>>>>,
    /// It may set marks in the shared written-pages bitmaps (taken whole
    /// by a look, `crate::shadow::take_marks`).
    pub(crate) marks: bool,
    /// mac (`HAYT_RELAY_MARKS`, [`marks`]): with [`Plan::marks`], the
    /// marks slot it took: its lists are followed by the slot's tail, which
    /// moves the bitmaps' written pages into the slot, and its look reads
    /// them there.
    pub(crate) marks_slot: Option<usize>,
    /// Per copy, what its shaders may write (declared; in whole pages where
    /// marked).
    pub(crate) copies: ByCopy,
    /// Title memory its landing writes outside the copies.
    pub(crate) lands: Vec<(usize, usize)>,
    /// What its shaders read through copies (made current in its
    /// preparation, also in-place memory): a CPU title copy into it waits
    /// for its GPU run.
    pub(crate) reads: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes: address, the value if known, bytes.
    pub(crate) values: Vec<(usize, Option<u64>, usize)>,
    /// `verify2` only: what its lists declare and land, joined, without the
    /// copies the heaps' unordered views reach (`Host::relay_plan`).
    pub(crate) declared: Vec<(usize, usize)>,
    /// mac (the first runs' settles, 29 November; counts only): which part
    /// of the plan each range is ([`KIND_DECLARED`], [`KIND_MARKED`],
    /// [`KIND_HEAPS`]), from, to; cleared at the look.
    pub(crate) kinds: Vec<(usize, usize, u8)>,
    /// mac (`verify2` only, marks past a view's end at the boat, 30
    /// November): the censuses its lists' `Step::Slot` and `Step::Heap`
    /// name, each with the table slots its lists read
    /// ([`outside_views::log`]).
    pub(crate) censuses: outside_views::Censuses,
    /// `verify2` only (30 November, [`heaps`]): what the unordered views of
    /// the heaps its pipelines only read reach (left out of the plan),
    /// joined.
    pub(crate) heaps_left: Vec<(usize, usize)>,
}

/// [`Plan::kinds`]: a declared range or a land (the exact range).
pub(crate) const KIND_DECLARED: u8 = 1;
/// [`Plan::kinds`]: a marked declaration, in whole pages (until 29
/// November its whole copy; the `lander:` line keeps that name).
pub(crate) const KIND_MARKED: u8 = 2;
/// [`Plan::kinds`]: a whole copy the heaps' unordered views reach.
pub(crate) const KIND_HEAPS: u8 = 3;

struct Flight {
    seq: u64,
    /// Its value on the host fence.
    value: u64,
    plan: Plan,
    /// By copy (its `Arc` pointer): its index in `plan.copies`.
    index: HashMap<usize, usize>,
    /// All it may write and what its landing lands in, joined.
    written: Vec<(usize, usize)>,
    /// Until its look: it may write any copy ([`Plan::memory`]).
    everywhere: bool,
    /// Its look is done (its landing handed to our thread).
    looked: bool,
    /// The title's Signals behind it; `None` once they are told.
    signals: Option<Vec<(usize, u64, Instant)>>,
    /// mac: the value waits met ahead by what its landing will leave
    /// ([`met_ahead`]), read back at its landing ([`check_ahead`]).
    ahead: Vec<Ahead>,
    /// mac (`HAYT_RELAY_GPU_COPIES`): title memory its landing writes on
    /// the CPU (what it lands, its bottom-of-pipe writes; after its look,
    /// the write set's part outside the copies), joined.
    landing: Vec<(usize, usize)>,
}

/// mac: a value wait met ahead by a flight's bottom-of-pipe write.
struct Ahead {
    at: usize,
    bytes: usize,
    /// What the `bytes` at `at` hold once the flight has landed.
    value: u64,
    /// The write is a fence word of a Signal behind the flight (set when
    /// the Signals are told, after its bottom-of-pipe writes).
    by_signal: bool,
}


struct Line {
    flights: VecDeque<Flight>,
    /// The number of the last flight given, and of the last landed.
    given: u64,
    landed: u64,
    /// Landings to run, in order.
    jobs: VecDeque<(u64, Box<dyn FnOnce() + Send>)>,
    /// Host lists in the air.
    lists: usize,
    /// A look found a flight that did not run to its mark: told at the
    /// next hand-over (`Host::relay_lost`).
    lost: bool,
}

static LINE: Mutex<Line> =
    Mutex::new(Line { flights: VecDeque::new(), given: 0, landed: 0, jobs: VecDeque::new(), lists: 0, lost: false });
/// Told when a flight joins, a landing is handed, or a look is done.
static MOVED: Condvar = Condvar::new();
/// Told when a flight lands.
static LANDED: Condvar = Condvar::new();
/// Whether anything is in the air (asked without the lock).
static AIR: AtomicBool = AtomicBool::new(false);

thread_local! {
    static IS_RELAY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn line() -> MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Since the last line: flights given, the flights and host lists in the
/// air at each hand-over (summed) and their peaks, landings, landing ns,
/// looks, look ns; title copies and fills that only read what a flight may
/// write (speculation candidates); refreshes where the title wrote under a
/// flight's writes (byte-merge candidates); value waits met by a flight's
/// bottom-of-pipe write.
static STATS: [AtomicU64; 22] = [const { AtomicU64::new(0) }; 22];
const LOOKS: usize = 7;
const LOOK_NS: usize = 8;
const AHEAD_OTHERWISE: usize = 18;
static MET_AHEAD_OTHERWISE_ALL: AtomicU64 = AtomicU64::new(0);


/// [`slots_planned`]'s views no list declared, over the run (tests).
#[cfg(test)]
pub(crate) fn slots_changed() -> u64 {
    SLOTS_CHANGED_ALL.load(Relaxed)
}


/// Sample lines logged so far (the first few of each gate, and of value
/// waits nothing in the air writes).
static SAMPLES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const SAMPLES_MOST: u64 = 8;






/// The `bytes` (1 to 8) of title memory at `at`, if they can be read.
fn read_word(at: usize, bytes: usize) -> Option<u64> {
    let mut word = [0u8; 8];
    crate::host::read_into(at as *const u8, &mut word[..bytes.min(8)]).then(|| u64::from_le_bytes(word))
}

/// Flight `seq`'s waits met ahead ([`met_ahead`]), read back at its landing:
/// with `signals` those its Signals' fence words hold (once they are set),
/// else those of its bottom-of-pipe writes (before the Signals are told, so
/// The title has not acted on them). Counted where memory holds another
/// value (must be none), the first few logged.
fn check_ahead(seq: u64, signals: bool) {
    let taken: Vec<Ahead> = {
        let mut l = line();
        let Some(f) = l.flights.iter_mut().find(|f| f.seq == seq) else { return };
        if f.ahead.is_empty() {
            return;
        }
        let (taken, kept) = std::mem::take(&mut f.ahead).into_iter().partition(|a| a.by_signal == signals);
        f.ahead = kept;
        taken
    };
    for a in taken {
        let found = read_word(a.at, a.bytes);
        if found == Some(a.value) {
            continue;
        }
        STATS[AHEAD_OTHERWISE].fetch_add(1, Relaxed);
        MET_AHEAD_OTHERWISE_ALL.fetch_add(1, Relaxed);
        if SAMPLES[4].fetch_add(1, Relaxed) < SAMPLES_MOST {
            tracing::warn!(
                at = %format!("{:#x}", a.at),
                bytes = a.bytes,
                value = %format!("{:#x}", a.value),
                found = ?found.map(|v| format!("{v:#x}")),
                seq,
                by_signal = a.by_signal,
                "HAYT_LANDER=2: a value wait met ahead found another value at the landing"
            );
        }
    }
}

/// Tests: value waits met ahead, and words their landing found otherwise,
/// over the run.
#[cfg(test)]
pub(crate) fn met_ahead_counts() -> (u64, u64) {
    (MET_AHEAD_ALL.load(Relaxed), MET_AHEAD_OTHERWISE_ALL.load(Relaxed))
}

/// Whether a flight is in the air (given and not landed).
pub(crate) fn in_air() -> bool {
    AIR.load(Acquire)
}

/// The host fence value of the last flight in the air, if any (the GPU
/// alone: `Host::quiet`).
pub(crate) fn last_value() -> Option<u64> {
    line().flights.back().map(|f| f.value)
}


/// The first flight whose look is not done: its number and fence value.
pub(crate) fn next_unlooked() -> Option<(u64, u64)> {
    line().flights.iter().find(|f| !f.looked).map(|f| (f.seq, f.value))
}

/// Whether a flight after `seq` is in the air.
pub(crate) fn any_after(seq: u64) -> bool {
    line().flights.back().is_some_and(|f| f.seq > seq)
}

/// Flight `seq`'s look is done: its exact write set (`set`), its landing
/// (`work`) handed to our thread. `lost`: it did not run to its mark.
pub(crate) fn looked(seq: u64, set: lander::WriteSet, work: Box<dyn FnOnce() + Send>, lost: bool, started: Instant) {
    let (mut copies, extra) = set.into_parts();
    for (_, list) in copies.iter_mut() {
        join(list, std::iter::empty());
    }
    let mut landing = extra.clone();
    let mut written = extra;
    join(&mut written, copies.iter().flat_map(|(_, l)| l.iter().copied()));
    let mut l = line();
    l.lost |= lost;
    if let Some(f) = l.flights.iter_mut().find(|f| f.seq == seq) {
        join(&mut landing, f.plan.values.iter().map(|&(at, _, n)| (at, at.saturating_add(n))));
        f.landing = landing;
        f.index = copies.iter().enumerate().map(|(i, (c, _))| (Arc::as_ptr(c) as usize, i)).collect();
        f.plan.copies = copies;
        f.written = written;
        f.everywhere = false;
        // The GPU has run it: it reads nothing any more.
        f.plan.reads.clear();
        f.plan.kinds = Vec::new();
        f.looked = true;
    }
    l.jobs.push_back((seq, work));
    drop(l);
    STATS[LOOKS].fetch_add(1, Relaxed);
    STATS[LOOK_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    MOVED.notify_all();
}

/// Whether a look found a flight that did not run to its mark (cleared).
pub(crate) fn take_lost() -> bool {
    std::mem::take(&mut line().lost)
}



/// On our thread, after flight `seq`'s copy-back and bottom-of-pipe
/// writes: the Signals that stood behind it are set, in order, also those
/// put behind it meanwhile; from then on a Signal goes behind a later
/// flight or is set at once. The value waits met ahead by its writes are
/// read back before and after ([`check_ahead`]).
pub(crate) fn tell(seq: u64, mut set: impl FnMut(usize, u64, Instant)) {
    check_ahead(seq, false);
    // mac (`HAYT_RELAY_READ_AHEAD`): what was read ahead of it, before
    // The title is told.
    ahead::landed(seq);
    // mac (`HAYT_RELAY_TEXTURES_AHEAD`): texture refreshes gone ahead of
    // it, made stale where it wrote.
    textures_ahead::landed(seq);
    loop {
        let more = {
            let mut l = line();
            let Some(f) = l.flights.iter_mut().find(|f| f.seq == seq) else { break };
            match f.signals.as_mut().map(std::mem::take) {
                Some(more) if !more.is_empty() => more,
                _ => {
                    f.signals = None;
                    break;
                }
            }
        };
        for (fence, value, since) in more {
            set(fence, value, since);
        }
    }
    check_ahead(seq, true);
}


/// The last flight in the air for which `hit` holds.
fn last(hit: impl Fn(&Flight) -> bool) -> Option<u64> {
    line().flights.iter().rev().find(|f| hit(f)).map(|f| f.seq)
}

/// Waits until every flight up to `seq` has landed, counted for `why`.
/// On the thread that holds the submission lock their looks are done here
/// first (waiting for the GPU); never on our thread. Whether it waited.
pub(crate) fn wait_upto(why: Why, seq: u64) -> bool {
    if seq == 0 || IS_RELAY.with(std::cell::Cell::get) || line().landed >= seq {
        return false;
    }
    let started = Instant::now();
    if crate::host::holds_submissions()
        && let Some(host) = crate::host::host()
    {
        host.relay_looks(seq);
    }
    {
        let mut l = line();
        while l.landed < seq {
            l = LANDED.wait(l).unwrap_or_else(|e| e.into_inner());
        }
    }
    lander::count(why, started);
    true
}

/// Waits until everything in the air has landed (a settle), for `why`.
pub(crate) fn settle(why: Why) -> bool {
    if !in_air() {
        return false;
    }
    let seq = line().given;
    wait_upto(why, seq)
}

/// Waits for the last flight in the air for which `hit` holds.
fn wait_for(why: Why, hit: impl Fn(&Flight) -> bool) -> bool {
    if !in_air() {
        return false;
    }
    last(hit).is_some_and(|seq| wait_upto(why, seq))
}



/// Title memory `[from, from + len)` read or written on the CPU: waits for
/// the flights that may write it.
pub(crate) fn range(why: Why, from: usize, len: usize) {
    if len == 0 || !in_air() {
        return;
    }
    let to = from.saturating_add(len);
    wait_for(why, |f| f.everywhere || touches(&f.written, from, to));
}













/// Tests: declarations gone ahead of a flight writing their copy, and those
/// that still waited, over the run.
#[cfg(test)]
pub(crate) fn declare_counts() -> (u64, u64) {
    (DECLARE_ALL[0].load(Relaxed), DECLARE_ALL[1].load(Relaxed))
}










/// Tests: flight `seq` lands without a landing (a flight made by hand,
/// whose fence value the GPU never reaches).
#[cfg(test)]
pub(crate) fn land_by_hand(seq: u64) {
    let mut l = line();
    if let Some(at) = l.flights.iter().position(|f| f.seq == seq) {
        let f = l.flights.remove(at).expect("found");
        l.lists = l.lists.saturating_sub(f.plan.host_lists);
    }
    l.landed = l.landed.max(seq);
    AIR.store(!l.flights.is_empty(), Release);
    drop(l);
    LANDED.notify_all();
}


/// Flights given while another was in the air so far (tests).
#[cfg(test)]
pub(crate) fn ahead() -> u64 {
    AHEAD_ALL.load(Relaxed)
}

// mac (`HAYT_LANDER=verify2`): the plain finish, with the relay's
// bookkeeping beside it. Each submission left is planned as the relay plans
// it ([`verify_give`]: the plan the relay's gates use until its look); at
// its plain finish ([`verify_landed`]) what it wrote (the look's exact write
// set) is checked against that plan, and the pages that go back are watched
// until the next hand-over: with the relay the next submission is prepared
// while this one lands, so a title write to them meanwhile would come
// before its landing. Nothing waits and nothing lands differently: this
// only counts.

/// Whether `HAYT_LANDER=verify2` is on.
pub(crate) fn verifying() -> bool {
    lander::mode() == lander::Mode::VerifyRelay
}

/// A submission given, as the relay would have planned it.
struct Planned {
    /// Its value on the host fence.
    value: u64,
    /// What it may write (joined).
    written: Vec<(usize, usize)>,
    /// Of it, what its lists declare and land (without the copies the
    /// heaps' unordered views reach).
    declared: Vec<(usize, usize)>,
    /// Its ranges by kind ([`Plan::kinds`]; the detail lines).
    kinds: Vec<(usize, usize, u8)>,
    /// It may write every copy until its look.
    everywhere: bool,
    /// Its title-memory programs' reach ([`Plan::programs`]).
    programs: Option<Vec<Arc<Vec<(usize, usize)>>>>,
    /// It may set marks.
    marks: bool,
    /// [`Plan::censuses`].
    censuses: outside_views::Censuses,
    /// [`Plan::heaps_left`].
    heaps_left: Vec<(usize, usize)>,
}

/// Bits of 4-byte words of a 64 KiB page.
type Words = Box<[u64; 256]>;

/// A page watched until the next hand-over.
struct WatchedPage {
    copy: Arc<Shadow>,
    from: usize,
    to: usize,
    /// The words of its page whose bytes the plain landing took from the
    /// GPU (the copy differed from what it held before the submission);
    /// none: the GPU changed nothing there.
    gpu: Option<Words>,
    /// In a declared range of the copy: bytes are kept for a landing after
    /// a title write (a snapshot, or the page armed). Else (a marked page
    /// no list declared, e.g. through the heap's views) a title write
    /// before the landing has the marked copy-back keep the title's page
    /// and drop the GPU's bytes (`Shadow::marked_pages`).
    kept: bool,
}

type Watched = Vec<WatchedPage>;

struct Verify {
    /// Given, not finished yet, in send order.
    given: VecDeque<Planned>,
    /// The pages that went back since the last hand-over.
    watched: Watched,
    /// The words the plain landing's copy-backs took from the GPU, by page
    /// ([`verify_changed`]), until [`verify_landed`] takes them.
    changed: std::collections::BTreeMap<usize, Words>,
    /// mac (30 November): the copies (`Arc` pointers) the last submission
    /// given may write, and whether it runs title-memory programs: a
    /// declaration on one of them would have waited before.
    last: Vec<usize>,
    last_everywhere: bool,
    /// The relay's count of aliased pending ranges in its order
    /// ([`verify_declare`], [`verify_released`]): per (copy, from, to), the
    /// submissions holding it and the last; the copy-backs since the last
    /// hand-over, released at the next (after its declarations, as the
    /// relay lands them); the number of the declaring preparation, and
    /// whether a copy-back came since its last declaration.
    held: std::collections::BTreeMap<(usize, usize, usize), (u32, u64)>,
    released: Vec<(usize, usize, usize)>,
    preparing: u64,
    released_since: bool,
    /// The pages title-memory programs wrote, by page table
    /// ([`verify_by_table`]), until [`verify_landed`] takes them.
    by_table: Vec<usize>,
}

static VERIFY: Mutex<Verify> = Mutex::new(Verify {
    given: VecDeque::new(),
    watched: Vec::new(),
    changed: std::collections::BTreeMap::new(),
    last: Vec::new(),
    last_everywhere: false,
    held: std::collections::BTreeMap::new(),
    released: Vec::new(),
    preparing: 0,
    released_since: false,
    by_table: Vec::new(),
});

fn verify() -> MutexGuard<'static, Verify> {
    VERIFY.lock().unwrap_or_else(|e| e.into_inner())
}

/// Since the last line (`verify2`).
static VSTATS: [AtomicU64; 22] = [const { AtomicU64::new(0) }; 22];
/// Submissions that wrote outside their plan, their pages, those that
/// marked with no marks planned.
const V_MISSED: usize = 3;
const V_MISSED_PAGES: usize = 4;
const V_MISSED_MARKS: usize = 5;
/// The plain landing's ns, and finishes with no plan (not paired).
const V_LANDING_NS: usize = 6;
const V_UNPAIRED: usize = 7;
/// Of the pages outside the plan: marked pages, declared ranges, lands.
const V_OUT_MARKED: usize = 8;
const V_OUT_DECLARED: usize = 9;
const V_OUT_LANDS: usize = 10;
/// Pages written that the plan covers only through the copies the heaps'
/// unordered views reach.
const V_HEAPS: usize = 11;
/// Of the pages outside the plan: pages title-memory programs wrote by
/// page table outside their reach (30 November).
const V_OUT_TABLE: usize = 21;
static V_MISSED_ALL: AtomicU64 = AtomicU64::new(0);
/// Detail lines of pages outside the plan, over the run.
static V_DETAILS: AtomicU64 = AtomicU64::new(0);



/// `verify2`, from an aliased copy-back (`Shadow::copy_back_or_not`): the
/// pending range `[from, to)` of copy `key` released; in the relay's order
/// at the next hand-over.
pub(crate) fn verify_released(key: usize, from: usize, to: usize) {
    let mut v = verify();
    v.released.push((key, from, to));
    v.released_since = true;
}

/// `verify2`, tests: pages a copy-back in the relay's order found released
/// already, over the run.
#[cfg(test)]
pub(crate) fn verify_freed_early() -> u64 {
    V_FREED_EARLY_ALL.load(Relaxed)
}

/// `verify2`, tests: the relay-order counts emptied (what earlier tests left
/// when they changed modes with ranges pending).
#[cfg(test)]
pub(crate) fn verify_held_clear() {
    let mut v = verify();
    v.held.clear();
    v.released.clear();
}

/// `verify2`, tests: declarations the relay lets go ahead and that still
/// wait, since the last line (taken).
#[cfg(test)]
pub(crate) fn verify_declare_counts() -> (u64, u64) {
    (VSTATS[V_DECLARE_AHEAD].swap(0, Relaxed), VSTATS[V_DECLARE_WAIT].swap(0, Relaxed))
}

/// `verify2`, from the plain landing (`crate::memory::bind`'s work for
/// after): the pages title-memory programs wrote through the page table.
pub(crate) fn verify_by_table(pages: impl Iterator<Item = usize>) {
    verify().by_table.extend(pages);
}

/// `verify2`, from the plain landing's copy-backs (`crate::shadow`): the
/// copy's bytes `host` at title address `at`, which held `old` before the
/// submission, are about to be merged into title memory there. The words
/// where they differ are noted for [`verify_landed`].
pub(crate) fn verify_changed(at: usize, host: &[u8], old: &[u8]) {
    const CHUNK: usize = 64;
    let page = crate::watch::PAGE;
    let n = host.len().min(old.len());
    if host[..n] == old[..n] {
        return;
    }
    let mut words: Vec<usize> = Vec::new();
    for i in (0..n).step_by(CHUNK) {
        let e = (i + CHUNK).min(n);
        if host[i..e] == old[i..e] {
            continue;
        }
        for k in i..e {
            if host[k] != old[k] && words.last() != Some(&((at + k) / 4)) {
                words.push((at + k) / 4);
            }
        }
    }
    if words.is_empty() {
        return;
    }
    let mut v = verify();
    for w in words {
        let a = w * 4;
        let bits = v.changed.entry(a / page * page).or_insert_with(|| Box::new([0; 256]));
        let d = a % page / 4;
        bits[d / 64] |= 1 << (d % 64);
    }
}


/// 64 KiB pages of `[from, to)`, each cut to it.
fn pages(from: usize, to: usize) -> impl Iterator<Item = (usize, usize)> {
    let page = crate::watch::PAGE;
    (from / page * page..to).step_by(page).map(move |p| (p.max(from), (p + page).min(to)))
}

/// `verify2`: submission `value` was finished plainly (its landing took
/// `landing`); `set`: what it wrote (the look's write set). Counted: (b)
/// what it wrote outside the relay's plan of it (pages, by kind; marks with
/// none planned), which the relay's gates before its look would have
/// missed, and what the plan covers only through the heaps' copies; and
/// the pages that go back are watched until the next hand-over (a).
pub(crate) fn verify_landed(value: u64, set: lander::WriteSet, landing: std::time::Duration) {
    let page = crate::watch::PAGE;
    let set = set.into_verify();
    // What this landing took from the GPU (also any waited finish's before).
    let changed = std::mem::take(&mut verify().changed);
    let by_table = std::mem::take(&mut verify().by_table);
    // mac (30 November): texture refreshes that could have gone ahead of it.
    textures_ahead::verify_landed(value, &set.copies, &set.extra, &by_table);
    VSTATS[V_LANDING_NS].fetch_add(landing.as_nanos() as u64, Relaxed);
    let planned = {
        let mut v = verify();
        while v.given.front().is_some_and(|p| p.value < value) {
            v.given.pop_front();
            VSTATS[V_UNPAIRED].fetch_add(1, Relaxed);
        }
        if v.given.front().is_some_and(|p| p.value == value) { v.given.pop_front() } else { None }
    };
    let Some(planned) = planned else {
        VSTATS[V_UNPAIRED].fetch_add(1, Relaxed);
        return;
    };
    // mac (30 November): a flight with title-memory programs is checked
    // against its programs' reach too (with a table not found, not at all).
    if !planned.everywhere || planned.programs.is_some() {
        let (mut outside, mut heaps) = (0u64, 0u64);
        let mut kinds = [0u64; 4];
        // mac (the boat's pages outside the plan, 30 November): the first
        // and last page outside, and in how many runs.
        let (mut first, mut last, mut runs) = (usize::MAX, 0usize, 0u64);
        let declared_by = &set.declared;
        let reach = planned.programs.as_deref().unwrap_or_default();
        let mut found = |x: usize, y: usize, kind: usize, copy: Option<&Arc<Shadow>>| {
            if !lander::covers(&planned.written, x, y) && !reach.iter().any(|r| lander::covers(r, x, y)) {
                outside += 1;
                heaps::verify_outside(touches(&planned.heaps_left, x, y));
                kinds[kind] += 1;
                runs += u64::from(x != last);
                (first, last) = (first.min(x), y);
                if V_DETAILS.fetch_add(1, Relaxed) < 8 {
                    let (start, len) = copy.map_or((0, 0), |c| c.range());
                    // What it was tested against: the plan's ranges beside
                    // it (the one below with its kinds), and the declared
                    // range of the look on its copy reaching furthest from
                    // at or below it, with how many the copy has.
                    let at = planned.written.partition_point(|r| r.1 <= x);
                    let below = at.checked_sub(1).map(|i| planned.written[i]);
                    let above = planned.written.get(at).copied();
                    let below_kinds: Vec<&str> = below.map_or(Vec::new(), |(a, b)| {
                        let mut k: Vec<&str> = planned
                            .kinds
                            .iter()
                            .filter(|r| r.0 < b && a < r.1)
                            .map(|r| match r.2 {
                                KIND_DECLARED => "declared or landed",
                                KIND_MARKED => "a marked write's pages",
                                KIND_HEAPS => "the heaps' unordered views",
                                _ => "other",
                            })
                            .collect();
                        k.sort_unstable();
                        k.dedup();
                        k
                    });
                    let declared = copy.and_then(|c| declared_by.get(&(Arc::as_ptr(c) as usize)));
                    let near = declared.and_then(|l| l.iter().filter(|r| r.0 <= x).max_by_key(|r| r.1).copied());
                    let range = |r: Option<(usize, usize)>| r.map_or("none".to_owned(), |(a, b)| format!("{a:#x}..{b:#x}"));
                    tracing::warn!(
                        value,
                        page = format_args!("{x:#x}..{y:#x}"),
                        kind = ["a marked page", "a declared range", "a landing", "a page by page table"][kind],
                        copy = format_args!("{start:#x}+{len:#x}"),
                        marked_copy = copy.is_some_and(|c| c.marked()),
                        aliased = copy.is_some_and(|c| c.is_aliased()),
                        planned_below = %range(below),
                        planned_below_kinds = ?below_kinds,
                        planned_above = %range(above),
                        declared_near = %range(near),
                        declared_on_copy = declared.map_or(0, Vec::len),
                        "HAYT_LANDER=verify2: a page written outside what the relay planned"
                    );
                }
            } else if !lander::covers(&planned.declared, x, y) {
                heaps += 1;
            }
        };
        for (copy, list) in &set.copies {
            let (start, len) = copy.range();
            let (start, end) = (start as usize, (start + len) as usize);
            let marked = set.marked.get(&(Arc::as_ptr(copy) as usize));
            for &(a, b) in list {
                for (x, y) in pages(a.max(start), b.min(end)).filter(|r| r.0 < r.1) {
                    let kind = usize::from(!marked.is_some_and(|m| m.contains(&(x / page * page))));
                    found(x, y, kind, Some(copy));
                }
            }
        }
        for &(a, b) in &set.extra {
            for (x, y) in pages(a, b).filter(|r| r.0 < r.1) {
                found(x, y, 2, None);
            }
        }
        for &at in &by_table {
            found(at, at + page, 3, None);
        }
        let marks = !set.marked.is_empty() && !planned.marks;
        VSTATS[V_HEAPS].fetch_add(heaps, Relaxed);
        if outside > 0 || marks {
            VSTATS[V_MISSED].fetch_add(1, Relaxed);
            VSTATS[V_MISSED_PAGES].fetch_add(outside, Relaxed);
            VSTATS[V_MISSED_MARKS].fetch_add(u64::from(marks), Relaxed);
            for (at, n) in [(V_OUT_MARKED, kinds[0]), (V_OUT_DECLARED, kinds[1]), (V_OUT_LANDS, kinds[2]), (V_OUT_TABLE, kinds[3])] {
                VSTATS[at].fetch_add(n, Relaxed);
            }
            if V_MISSED_ALL.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(
                    value,
                    outside,
                    marks,
                    first = format_args!("{first:#x}"),
                    last = format_args!("{last:#x}"),
                    runs,
                    "HAYT_LANDER=verify2: a submission wrote outside what the relay planned for it"
                );
            }
            if outside > 0 {
                outside_views::log(value, first, &planned.censuses);
            }
        }
    }
    // The pages that went back, the title having written none since the
    // copy took them (the copy-back included), with the words the landing
    // took from the GPU and whether a declared range keeps their bytes.
    let mut watched = Watched::new();
    for (copy, ranges) in set.check {
        let Some(t) = copy.tracker().filter(|_| !copy.is_aliased()) else { continue };
        let (start, len) = copy.range();
        let (start, end) = (start as usize, (start + len) as usize);
        let mut declared = set.declared.get(&(Arc::as_ptr(&copy) as usize)).cloned().unwrap_or_default();
        join(&mut declared, std::iter::empty());
        for &(a, b) in &ranges {
            for (x, y) in pages(a.max(start), b.min(end)) {
                if x < y && t.untracked(x, y).is_empty() && t.unchanged(x, y) {
                    let gpu = changed.get(&(x / page * page)).filter(|bits| {
                        let (d, e) = ((x % page) / 4, (y - 1) % page / 4);
                        (d..=e).any(|d| bits[d / 64] >> (d % 64) & 1 == 1)
                    });
                    let kept = lander::covers(&declared, x, y);
                    watched.push(WatchedPage { copy: copy.clone(), from: x, to: y, gpu: gpu.cloned(), kept });
                }
            }
        }
    }
    verify().watched.extend(watched);
}

/// `verify2`, over the run (tests; the pages still watched are looked at
/// first): watched pages the title wrote, submissions that wrote outside
/// their plan, pages where the title wrote over the GPU's bytes, pages the
/// title wrote with GPU bytes no declared range keeps.
#[cfg(test)]
pub(crate) fn verify_found() -> (u64, u64, u64, u64) {
    let watched = std::mem::take(&mut verify().watched);
    verify_watched(&watched);
    (V_WRITTEN_ALL.load(Relaxed), V_MISSED_ALL.load(Relaxed), V_OVERLAP_ALL.load(Relaxed), V_UNKEPT_ALL.load(Relaxed))
}

/// `verify2`, tests: pages written that the plan covered only through the
/// heaps' copies, since the last line (taken).
#[cfg(test)]
pub(crate) fn verify_heaps() -> u64 {
    VSTATS[V_HEAPS].swap(0, Relaxed)
}




/// `verify2`, tests: value waits the relay would meet ahead, since the last
/// line (taken).
#[cfg(test)]
pub(crate) fn verify_ahead_count() -> u64 {
    VSTATS[V_AHEAD].swap(0, Relaxed)
}
