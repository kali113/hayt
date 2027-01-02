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
use std::sync::atomic::Ordering::Acquire;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Instant;

use super::lander::{self, Why};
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



/// [`slots_planned`]'s views no list declared, over the run (tests).
#[cfg(test)]
pub(crate) fn slots_changed() -> u64 {
    SLOTS_CHANGED_ALL.load(Relaxed)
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












/// Waits until every flight up to `seq` has landed, counted for `why`.
/// On the thread that holds the submission lock their looks are done here
/// first (waiting for the GPU); never on our thread. Whether it waited.
pub(crate) fn wait_upto(why: Why, seq: u64) -> bool {
    if seq == 0 || IS_RELAY.with(std::cell::Cell::get) || line().landed >= seq {
        return false;
    }
    let started = Instant::now();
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
