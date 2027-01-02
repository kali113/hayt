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
use std::sync::atomic::Ordering::{Acquire, Relaxed};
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
