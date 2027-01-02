//! mac: the lander
//! (`HAYT_LANDER=1`, or `=verify`; off by default, and nothing changes
//! without it): a thread of its own lands a
//! submission the GPU has run, in the order its finish always had, while
//! the submitting thread prepares the next; who could see what it owes
//! waits for the landing. Our own code: still one submission in the air
//! (no line of flights, no card copies, no merge of title bytes under
//! shader writes).
//!
//! A submission N left to the host GPU (`crate::host::unwaited`) is
//! finished in two halves:
//!
//! 1. the look, under the submission lock, by whoever finishes it today
//!    (the next submission, a settle, our idle thread), once the GPU has run
//!    it (`Host::finish_look`): the device check, the withheld checks, the
//!    marked pages taken from the bitmaps (`crate::shadow::take_marks`), the
//!    views shaders read made, the retired objects released. It ends with
//!    N's write set handed here ([`hand`]);
//! 2. the landing, on the lander's thread (`Host::finish_land`): the
//!    marked pages' copy-back, the declared ranges', the textures the title
//!    reads, the lists' work for after, then the bottom-of-pipe writes, then
//!    The title's fence signals behind N ([`tell`]), then N's lists given
//!    back and its count (`unwaited::finished`).
//!
//! The title is never told of N's completion (fence, bottom-of-pipe word)
//! before what N's shaders wrote is in title memory: both come after the
//! copy-back, on the lander's thread, in that order. While N is not landed
//! (its write set is published from the end of the look to the end of the
//! landing):
//!
//! - a refresh of a range N wrote leaves the copy alone where the copy is
//!   the one N wrote, its memory is tracked and the title wrote no page of
//!   the range since; else it waits for the landing ([`refresh`], counted);
//! - a title copy, move or fill, a texture upload, or a step of ours that
//!   reads title memory there waits ([`range`], [`textures`], counted);
//! - a write declared on a copy N writes waits: snapshots, pending ranges
//!   and armed pages are per copy, not per submission ([`declare`]);
//! - N+1 is not given to the GPU before N has landed ([`Why::Give`]);
//! - a settle (a synchronous submission of ours, a read-back, a Signal or
//!   wait that settles, a present, a page mapping) waits.
//!
//! N's write set: its declared ranges (also those withheld, whose copies'
//! state the landing changes), its marked pages (known exactly, as the
//! bitmaps are read in the look, after the GPU ran), what its work for
//! after and its texture copy-backs land in. No walk of heaps or hulls.

use std::collections::HashMap;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use crate::shadow::Shadow;

/// What the switch asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    On,
    /// On, and each landing's written pages compared with title memory at
    /// the next hand-over ([`verify_at_give`]).
    Verify,
    /// mac (`HAYT_LANDER=2`, `super::relay`): several submissions in
    /// the air, landed in send order.
    Relay,
    /// mac (`HAYT_LANDER=verify2`, `super::relay::verifying`): the plain
    /// finish (the lander off), with the relay's bookkeeping beside it.
    VerifyRelay,
}

/// Tests: 0 the environment, 1 off, 2 on, 3 verify, 4 the relay, 5 the
/// relay's verify.
#[cfg(test)]
pub(crate) static FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `HAYT_LANDER`: `1` or `verify`; only with `HAYT_ASYNC_SUBMIT=1`
/// and not with `HAYT_FLIGHTS` (which finishes beside the next one its
/// own way).
pub(crate) fn mode() -> Mode {
    #[cfg(test)]
    match FORCED.load(Relaxed) {
        1 => return Mode::Off,
        2 => return Mode::On,
        3 => return Mode::Verify,
        4 => return Mode::Relay,
        5 => return Mode::VerifyRelay,
        // A test that forces flights on (asked each time: the switch below
        // is read once, with whatever test came first).
        _ if super::unwaited::flights::on() => return Mode::Off,
        _ => {}
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let asked = match std::env::var("HAYT_LANDER").as_deref() {
            Ok("1") => Mode::On,
            Ok("verify") => Mode::Verify,
            Ok("2") => Mode::Relay,
            Ok("verify2") => Mode::VerifyRelay,
            _ => Mode::Off,
        };
        if asked == Mode::Off {
            return Mode::Off;
        }
        if !super::unwaited::on() || super::unwaited::flights::on() {
            tracing::warn!("HAYT_LANDER: needs HAYT_ASYNC_SUBMIT=1 and no HAYT_FLIGHTS; off");
            return Mode::Off;
        }
        // mac (R2): the relay frees lock words and changes tiles only with
        // nothing in the air, which these switches do after every submission.
        if matches!(asked, Mode::Relay | Mode::VerifyRelay) && (super::free_locks::on() || crate::alias_physical::on()) {
            tracing::warn!("HAYT_LANDER=2|verify2: not with HAYT_FREE_LOCKS or HAYT_ALIAS_PHYSICAL=gpu; off");
            return Mode::Off;
        }
        if asked == Mode::VerifyRelay {
            tracing::info!(
                "HAYT_LANDER=verify2: the plain finish, with the relay's bookkeeping beside it (what each \
                 submission may write as the relay plans it, against what it wrote; title writes under where the \
                 relay would still be landing)"
            );
            return asked;
        }
        if asked == Mode::Relay {
            tracing::info!(
                "HAYT_LANDER=2: several submissions on the host GPU at once, landed in send order by a thread \
                 of their own; the title is told after each landing"
            );
            return asked;
        }
        tracing::info!(
            verify = asked == Mode::Verify,
            "HAYT_LANDER: what a submission's shaders wrote is copied back by a thread of its own \
             while the next is prepared; the title is told after it"
        );
        asked
    })
}

/// The lander or the relay finishes submissions (not with `verify2`,
/// which finishes them plainly).
pub(crate) fn on() -> bool {
    !matches!(mode(), Mode::Off | Mode::VerifyRelay)
}

/// Why the submitting thread (or another) waited for a landing.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Why {
    Refresh,
    Copy,
    Texture,
    Give,
    Sync,
    Signal,
    Present,
    Declare,
    Other,
    // mac (R2, `super::relay`): settles of the relay only.
    /// A title copy into what a flight's shaders read.
    CopyRead,
    /// A title copy or fill that only reads what a flight may write.
    ReadOnly,
    /// A title list given again while in the air.
    List,
    /// The shared written-pages bitmaps (a look before the hand-over).
    Marks,
    /// The cap on lists in the air.
    Cap,
    /// Texture uploads (one upload list and staging pool).
    Uploads,
    /// Title-memory tables rewritten in place.
    Memory,
    /// The eviction pass, or unordered views made again.
    Evict,
    /// A queue's value wait no flight's bottom-of-pipe write meets.
    Value,
    /// A later part of a copy-order split (it starts once the part before
    /// it has run).
    Split,
}

const WHYS: usize = 19;

/// Since the last line: waits and their nanoseconds, by [`Why`].
static WAITS: [AtomicU64; WHYS] = [const { AtomicU64::new(0) }; WHYS];
static WAITED_NS: [AtomicU64; WHYS] = [const { AtomicU64::new(0) }; WHYS];
/// Since the last line: landings, their nanoseconds on the lander's
/// thread, the looks' nanoseconds (on the finishing thread), refreshes cut
/// around a landing, verify's pages compared and pages differing, and
/// landings done inline (no thread), pages landed outside the write set.
static STATS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
const LANDINGS: usize = 0;
const LANDING_NS: usize = 1;
const LOOK_NS: usize = 2;
const INLINE: usize = 6;
const OUTSIDE: usize = 7;
/// Verify, at the landing's end (before the title is told): marked pages
/// compared, differing; and the verify time on the submitting thread.
const END_COMPARED: usize = 11;
const END_DIFFERING: usize = 12;

/// Copies with their ranges (from, to) at title addresses.
type ByCopy = Vec<(Arc<Shadow>, Vec<(usize, usize)>)>;

/// A submission's write set while it lands (title addresses, joined).
struct Landing {
    /// By copy (its `Arc` pointer): its index in `copies`.
    index: HashMap<usize, usize>,
    /// Each copy with its ranges (from, to), joined; marked pages whole.
    copies: ByCopy,
    /// All of them and what the work for after lands in, joined.
    written: Vec<(usize, usize)>,
    /// The title's Signals put behind it while it lands: fence, value,
    /// since when; `None` once they are told ([`tell`]).
    signals: Option<Vec<(usize, u64, Instant)>>,
    /// Verify: what to compare at the landing's end and the next hand-over.
    check: Option<Arc<Checked>>,
}

/// Verify: a landing's pages to compare (copies whose bytes go back, not
/// aliased), with what the detail lines name.
struct Checked {
    /// By copy: the ranges (declared ranges and marked pages, joined).
    ranges: ByCopy,
    /// By copy (its `Arc` pointer): the marked pages (page addresses,
    /// sorted), which the landing's marked copy-back writes back.
    marked: HashMap<usize, Vec<usize>>,
    /// The submission: lists, whether one has programs using title memory
    /// (`crate::memory`), declared ranges, the frame it was handed over in.
    lists: usize,
    memory: bool,
    declared: usize,
    frame: u64,
    /// At the landing's end ([`verify_at_end`]), by (copy, page): the
    /// digests of the copy's and title memory's bytes, if they were read.
    end: Mutex<HashMap<(usize, usize), (u64, u64)>>,
}


struct State {
    landing: Option<Landing>,
    job: Option<Box<dyn FnOnce() + Send>>,
    /// Verify: the last landing's pages, for the hand-over after it.
    landed: Option<Arc<Checked>>,
}

static STATE: Mutex<State> = Mutex::new(State { landing: None, job: None, landed: None });
/// Told when a job is handed over.
static HANDED: Condvar = Condvar::new();
/// Told when a landing ends.
static LANDED: Condvar = Condvar::new();
/// Whether a landing is in progress (asked without the lock).
static LANDING: AtomicBool = AtomicBool::new(false);

thread_local! {
    static IS_LANDER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Verify: nanoseconds of [`verify_at_end`] in the landing running here.
    static END_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
pub(crate) fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
pub(crate) fn join(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(from, to) in ranges.iter() {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    *ranges = out;
}

/// Whether `ranges` (in order, joined) cover all of `[from, to)`.
pub(crate) fn covers(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 <= from && to <= r.1)
}

/// A write set being made in the look.
#[derive(Default)]
pub(crate) struct WriteSet {
    copies: ByCopy,
    extra: Vec<(usize, usize)>,
    check: ByCopy,
    /// Verify: marked pages by copy, and the submission ([`WriteSet::kind`]).
    marked: HashMap<usize, Vec<usize>>,
    kind: (usize, bool, usize),
    /// `verify2`: the declared ranges by copy (where a landing has kept
    /// bytes: a snapshot, or armed pages).
    declared: HashMap<usize, Vec<(usize, usize)>>,
}

/// mac (`verify2`, [`WriteSet::into_verify`]): a write set's parts.
pub(crate) struct ForVerify {
    /// The copies' ranges (declared, marked pages), and the rest.
    pub(crate) copies: ByCopy,
    pub(crate) extra: Vec<(usize, usize)>,
    /// The ranges whose bytes go back (not aliased).
    pub(crate) check: ByCopy,
    /// Marked pages and declared ranges, by copy (`Arc::as_ptr`).
    pub(crate) marked: HashMap<usize, Vec<usize>>,
    pub(crate) declared: HashMap<usize, Vec<(usize, usize)>>,
}

impl WriteSet {
    /// `[at, at + len)` of `copy` (a declared range, or a marked page);
    /// `back`: its bytes go back to title memory (checked by verify).
    pub(crate) fn copy(&mut self, copy: &Arc<Shadow>, at: usize, len: usize, back: bool) {
        self.push(copy, at, len, back);
        if mode() == Mode::VerifyRelay {
            self.declared.entry(Arc::as_ptr(copy) as usize).or_default().push((at, at + len));
        }
    }

    fn push(&mut self, copy: &Arc<Shadow>, at: usize, len: usize, back: bool) {
        let list = match self.copies.iter_mut().find(|(c, _)| Arc::ptr_eq(c, copy)) {
            Some((_, list)) => list,
            None => {
                self.copies.push((copy.clone(), Vec::new()));
                &mut self.copies.last_mut().expect("just pushed").1
            }
        };
        list.push((at, at + len));
        if back && !copy.is_aliased() && matches!(mode(), Mode::Verify | Mode::VerifyRelay) {
            match self.check.iter_mut().find(|(c, _)| Arc::ptr_eq(c, copy)) {
                Some((_, list)) => list.push((at, at + len)),
                None => self.check.push((copy.clone(), vec![(at, at + len)])),
            }
        }
    }

    /// Title memory `[from, to)` the landing writes outside any copy.
    pub(crate) fn lands(&mut self, from: usize, to: usize) {
        self.extra.push((from, to));
    }

    /// The page at `page` of `copy`, which its shaders marked as written.
    pub(crate) fn marked_page(&mut self, copy: &Arc<Shadow>, page: usize) {
        self.push(copy, page, crate::watch::PAGE, true);
        // mac (the boat's pages outside the plan, 30 November): `verify2`
        // keeps an aliased copy's too, so that its (b) tells a marked page
        // from a declared range there (it called the boat's marked pages of
        // an aliased region "a declared range").
        if (!copy.is_aliased() || mode() == Mode::VerifyRelay) && matches!(mode(), Mode::Verify | Mode::VerifyRelay) {
            self.marked.entry(Arc::as_ptr(copy) as usize).or_default().push(page);
        }
    }

    /// Verify's detail lines: the submission's lists, whether one has
    /// programs using title memory, its declared ranges.
    pub(crate) fn kind(&mut self, lists: usize, memory: bool, declared: usize) {
        self.kind = (lists, memory, declared);
    }

    /// mac (R2): the copies' ranges and the rest (`super::relay::looked`).
    pub(crate) fn into_parts(self) -> (ByCopy, Vec<(usize, usize)>) {
        (self.copies, self.extra)
    }

    /// mac (`verify2`, `super::relay::verify_landed`): its parts.
    pub(crate) fn into_verify(self) -> ForVerify {
        ForVerify {
            copies: self.copies,
            extra: self.extra,
            check: self.check,
            marked: self.marked,
            declared: self.declared,
        }
    }
}

/// From the look: N's write set, published until `work` (the landing) has
/// run on the lander's thread. R1: the landing before was waited for when
/// N was given to the GPU.
pub(crate) fn hand(set: WriteSet, work: Box<dyn FnOnce() + Send>) {
    let WriteSet { mut copies, extra, mut check, mut marked, kind, declared: _ } = set;
    let mut written = extra;
    for (_, list) in copies.iter_mut().chain(check.iter_mut()) {
        join(list, std::iter::empty());
    }
    join(&mut written, copies.iter().flat_map(|(_, l)| l.iter().copied()));
    let index = copies.iter().enumerate().map(|(i, (c, _))| (Arc::as_ptr(c) as usize, i)).collect();
    let check = (mode() == Mode::Verify).then(|| {
        marked.values_mut().for_each(|p| {
            p.sort_unstable();
            p.dedup();
        });
        Arc::new(Checked {
            ranges: check,
            marked,
            lists: kind.0,
            memory: kind.1,
            declared: kind.2,
            frame: crate::queue::presented(),
            end: Mutex::default(),
        })
    });
    let landing = Landing { index, copies, written, signals: Some(Vec::new()), check };
    let thread = lander_thread();
    {
        let mut s = state();
        debug_assert!(s.landing.is_none(), "R1: one landing at a time");
        s.landing = Some(landing);
        LANDING.store(true, Release);
        if thread {
            s.job = Some(work);
            drop(s);
            HANDED.notify_all();
            return;
        }
    }
    // No thread: landed here, as before.
    STATS[INLINE].fetch_add(1, Relaxed);
    land(work);
}

/// Whether the lander's thread runs (made at the first landing).
fn lander_thread() -> bool {
    static MADE: OnceLock<bool> = OnceLock::new();
    *MADE.get_or_init(|| {
        std::thread::Builder::new()
            .name("hayt lander".into())
            .spawn(|| {
                IS_LANDER.with(|l| l.set(true));
                loop {
                    let work = {
                        let mut s = state();
                        loop {
                            if let Some(work) = s.job.take() {
                                break work;
                            }
                            s = HANDED.wait(s).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    land(work);
                }
            })
            .inspect_err(|e| tracing::warn!(error = %e, "HAYT_LANDER: no thread to land on; landed inline"))
            .is_ok()
    })
}

/// Runs a landing and ends it.
fn land(work: Box<dyn FnOnce() + Send>) {
    let started = Instant::now();
    work();
    STATS[LANDINGS].fetch_add(1, Relaxed);
    // Verify's compare at the landing's end is not the landing's time.
    let checking = END_NS.with(|n| n.replace(0));
    STATS[LANDING_NS].fetch_add((started.elapsed().as_nanos() as u64).saturating_sub(checking), Relaxed);
    let mut s = state();
    let landing = s.landing.take();
    s.landed = landing.and_then(|l| l.check);
    LANDING.store(false, Release);
    drop(s);
    LANDED.notify_all();
}

/// Pages written back on the lander's thread by the title-memory page-table
/// path (`crate::memory::bind`'s work for after): known only there, from
/// the list's page bitmap, so not in the write set and not waited for.
/// Counted: the write set is whole only while this stays 0.
pub(crate) fn landed_outside(pages: u64) {
    // mac (`verify2`): the plain finish's, where the relay would land it.
    if pages > 0 && (IS_LANDER.with(std::cell::Cell::get) || mode() == Mode::VerifyRelay) {
        STATS[OUTSIDE].fetch_add(pages, Relaxed);
    }
}

/// The look's time, on the finishing thread.
pub(crate) fn looked(started: Instant) {
    STATS[LOOK_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
}

/// On the lander's thread, after the copy-back and the bottom-of-pipe
/// writes: the Signals that stood behind N (`behind`) and those put behind
/// it while it landed ([`signal_behind`]) are set, in order.
pub(crate) fn tell(behind: Vec<(usize, u64, Instant)>, mut set: impl FnMut(usize, u64, Instant)) {
    for (fence, value, since) in behind {
        set(fence, value, since);
    }
    loop {
        let more = {
            let mut s = state();
            let Some(landing) = s.landing.as_mut() else { return };
            match landing.signals.as_mut().map(std::mem::take) {
                Some(more) if !more.is_empty() => more,
                // None more: from now on a Signal is set at once.
                _ => {
                    landing.signals = None;
                    return;
                }
            }
        };
        for (fence, value, since) in more {
            set(fence, value, since);
        }
    }
}



/// mac (R2): a wait for `why` since `started`, counted.
pub(crate) fn count(why: Why, started: Instant) {
    WAITS[why as usize].fetch_add(1, Relaxed);
    WAITED_NS[why as usize].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
}



/// Waits until no landing is in progress, counted for `why`. Whether it
/// waited. Never on the lander's thread.
pub(crate) fn wait(why: Why) -> bool {
    // mac (R2): everything in the air (a settle).
    if mode() == Mode::Relay {
        return super::relay::settle(why);
    }
    if !LANDING.load(Acquire) || IS_LANDER.with(std::cell::Cell::get) {
        return false;
    }
    let started = Instant::now();
    {
        let mut s = state();
        if s.landing.is_none() {
            return false;
        }
        while s.landing.is_some() {
            s = LANDED.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }
    WAITS[why as usize].fetch_add(1, Relaxed);
    WAITED_NS[why as usize].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    true
}

/// Title memory `[from, from + len)` read or written on the CPU (for
/// `why`): waits if N's write set touches it.
pub(crate) fn range(why: Why, from: usize, len: usize) {
    if mode() == Mode::Relay {
        return super::relay::range(why, from, len);
    }
    if len == 0 || !LANDING.load(Acquire) {
        return;
    }
    let hit = state().landing.as_ref().is_some_and(|l| touches(&l.written, from, from.saturating_add(len)));
    if hit {
        wait(why);
    }
}






/// The copy's bytes of `[at, end)` (title addresses): cut to the copy
/// `[start, start_end)`, as `Shadow::host_bytes` cuts them. The title bytes
/// they are compared with start there too: a marked page is a whole 64 KiB
/// page, and a copy may start inside its first one.
fn cut(start: usize, start_end: usize, at: usize, end: usize) -> Option<(usize, usize)> {
    let (a, b) = (at.max(start), end.min(start_end));
    (a < b).then_some((a, b))
}


/// Verify, at the landing's end on the lander's thread, before the title
/// is told: the marked pages it wrote back must equal title memory where
/// The title has not written them (its digests kept for the hand-over).
pub(crate) fn verify_at_end() {
    if mode() != Mode::Verify {
        return;
    }
    let Some(check) = state().landing.as_ref().and_then(|l| l.check.clone()) else {
        return;
    };
    let started = Instant::now();
    let page = crate::watch::PAGE;
    let mut title = vec![0u8; page];
    let (mut compared, mut differing) = (0u64, 0u64);
    let mut end = HashMap::new();
    for (copy, _) in &check.ranges {
        let (Some(t), Some(pages)) = (copy.tracker(), check.marked.get(&(Arc::as_ptr(copy) as usize))) else {
            continue;
        };
        let (start, len) = copy.range();
        let (start, start_end) = (start as usize, (start + len) as usize);
        for &p in pages {
            let Some((a, b)) = cut(start, start_end, p, p + page) else { continue };
            let host = copy.host_bytes(a, b);
            let title = &mut title[..host.len()];
            if !t.unchanged(a, b) || !crate::host::read_into(a as *const u8, title) {
                continue;
            }
            compared += 1;
            if *host != *title && t.unchanged(a, b) {
                differing += 1;
            }
            let digest = crate::copy_back_race::digest;
            end.insert((Arc::as_ptr(copy) as usize, a), (digest(host), digest(title)));
        }
    }
    *check.end.lock().unwrap_or_else(|e| e.into_inner()) = end;
    STATS[END_COMPARED].fetch_add(compared, Relaxed);
    STATS[END_DIFFERING].fetch_add(differing, Relaxed);
    END_NS.with(|n| n.set(n.get() + started.elapsed().as_nanos() as u64));
}





/// Tests: verify's compare of `copy`'s marked page at `page` (a whole
/// 64 KiB page) with title memory: (pages differing, differing as the first
/// runs counted).
#[cfg(test)]
pub(crate) fn compare_marked_page(copy: &Arc<Shadow>, page: usize) -> (u64, u64) {
    let check = Checked {
        ranges: vec![(copy.clone(), vec![(page, page + crate::watch::PAGE)])],
        marked: HashMap::from([(Arc::as_ptr(copy) as usize, vec![page])]),
        lists: 1,
        memory: false,
        declared: 0,
        frame: 0,
        end: Mutex::default(),
    };
    let found = compare(&check, false);
    (found.differing, found.as_first)
}


/// Waits for `why` so far, not taken by the line (tests).
#[cfg(test)]
pub(crate) fn waits(why: Why) -> u64 {
    WAITS[why as usize].load(Relaxed)
}

/// Verify's differing pages so far (tests).
#[cfg(test)]
pub(crate) fn differing() -> u64 {
    DIFFERING_ALL.load(Relaxed)
}



#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_touch_join_and_cover() {
        let mut r = vec![(10, 20), (30, 40)];
        join(&mut r, [(18, 25), (40, 45), (50, 50)]);
        assert_eq!(r, vec![(10, 25), (30, 45)]);
        assert!(touches(&r, 24, 26));
        assert!(!touches(&r, 25, 30));
        assert!(covers(&r, 31, 45));
        assert!(!covers(&r, 20, 31));
    }

    /// Verify compares a copy's bytes with title memory from the same title
    /// address: a whole marked page cut to a copy that starts (or ends)
    /// inside it.
    #[test]
    fn verify_compares_from_where_the_copy_starts() {
        let page = crate::watch::PAGE;
        let (start, end) = (10 * page + 32, 12 * page - 64);
        assert_eq!(cut(start, end, 10 * page, 11 * page), Some((start, 11 * page)), "first page: from the copy's start");
        assert_eq!(cut(start, end, 11 * page, 12 * page), Some((11 * page, end)), "last page: to its end");
        assert_eq!(cut(start, end, 12 * page, 13 * page), None, "after it");
    }

    #[test]
    fn the_line_names_every_reason() {
        let line = line(1.0);
        for name in &NAMES[..R1_WHYS] {
            assert!(line.contains(name), "{line}");
        }
    }
}
