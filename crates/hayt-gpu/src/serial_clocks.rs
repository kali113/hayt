//! mac: the serial path's clocks, log only (`notes/serial-path-budget.md`,
//! "Clocks that are missing"). Nothing here changes what runs or when.
//!
//! The frame line's "preparing" is the wall time of [`crate::host`]'s
//! `Host::run` from `started` to `prepared`, summed over host submissions.
//! The clocks the log had named only 17 to 31% of it. Here it is split into
//! the parts that run one after the other on the thread that prepares
//! (evict, remake, heap sync, uploads, the lists' steps by kind, preludes,
//! the last refresh flush, the zero-copy count, the give), and what lies
//! between them is "not accounted": preparing less the parts. Beside it,
//! the waits around it: for the texture workers and the heap sync threads,
//! for the submission lock (by what its holder was doing), for the guard
//! lock (by thread), the tail of a round ahead after the GPU finished, and
//! the finish's work before and after its copying back.
//!
//! All of it is wall time on the thread that runs it (summed over threads
//! when several do), but the guard lock's waits, which are thread time as
//! in the frame line. One line every five seconds, `serial path:`.
//!
//! The parts of a submission's preparing are kept on the preparing thread
//! ([`open`] to [`commit`]) and added to the totals with that submission's
//! own preparing time, so that a line never has a submission's parts
//! without its preparing or the other way round.
//!
//! Cost: a clock read (`Instant::now`) is a Wine call. Most regions reuse a
//! read the code made already; adjacent regions share theirs (one read
//! each, [`lap`]); a list's steps are timed from one step's start to the
//! next one's, which the loop read already, so thousands of steps a frame
//! cost one read a list. About 10 + 3 per list reads a host submission, two
//! per parallel call from outside the texture workers and per heap-pass
//! wait, one or two per finish and per round ahead: some 1,300 a frame at
//! the boat (42 host submissions). A read costs 59 ns under this Wine
//! (`tests::a_clock_read_costs`, 29 November): some 0.08 ms a frame, so
//! there is no switch. No lock and no allocation: atomic adds, and
//! thread-local cells on the preparing thread. Plain std, so its tests run
//! everywhere.

#![cfg_attr(not(windows), allow(dead_code))]

use std::cell::Cell;
use std::sync::atomic::{ AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Whether the clocks run: always (some 0.08 ms a frame, see the module's
/// text). One place to put a switch, should a later count need one.
pub(crate) fn on() -> bool {
    true
}

const PARTS: usize = 8;

const STEPS: usize = 8;

const PARALLEL: usize = 5;

const HOLDERS: usize = 7;

/// The thread that waited for the guard lock ([`guard_wait`]).
#[derive(Clone, Copy)]
pub(crate) enum Role {
    /// In the title's write fault.
    Fault,
    /// A texture worker (rayon).
    Worker,
    /// A thread holding the submission lock: preparing, finishing, or the heap
    /// sync threads working for it.
    Holder,
    Other,
}
const ROLES: usize = 4;

const PART0: usize = 2;
const STEP0: usize = PART0 + PARTS;
/// Of the uploads, `crate::texture::refresh_all`.
const TEXTURES: usize = STEP0 + STEPS;
/// Asleep in preparing: for the texture workers by caller, for the heap sync
/// threads, and those waits' count.
const ASLEEP_IN0: usize = TEXTURES + 1;
const POOL_IN: usize = ASLEEP_IN0 + PARALLEL;
const POOL_IN_N: usize = POOL_IN + 1;
/// The totals a preparing thread keeps (all those above).
const KEPT: usize = POOL_IN_N + 1;
// Beside preparing.
/// `Host::run`'s unwaited path, from `prepared` to `Host::leave`.
const BEFORE_GIVING: usize = KEPT;
/// `Host::finish` before its copying back, after it.
const FINISH_HEAD: usize = BEFORE_GIVING + 1;
const FINISH_TAIL: usize = FINISH_HEAD + 1;
/// Rounds ahead from the GPU's finish (as the round's `ran` first saw it) to
/// the round's end, and their count.
const ROUND_TAIL: usize = FINISH_TAIL + 1;
const ROUND_TAILS_N: usize = ROUND_TAIL + 1;
const ASLEEP_OUT0: usize = ROUND_TAILS_N + 1;
const POOL_OUT: usize = ASLEEP_OUT0 + PARALLEL;
const POOL_OUT_N: usize = POOL_OUT + 1;
/// Waits for the submission lock to prepare, by the holder's state when they
/// began; the other waits for it (settles).
const LOCK0: usize = POOL_OUT_N + 1;
const LOCK_OTHER: usize = LOCK0 + HOLDERS;
/// Guard lock waits by thread (thread time).
const GUARD0: usize = LOCK_OTHER + 1;
const TOTALS_LEN: usize = GUARD0 + ROLES;

/// Since the last line, nanoseconds (or counts, [`COUNTS`]).
static TOTALS: [AtomicU64; TOTALS_LEN] = [const { AtomicU64::new(0) }; TOTALS_LEN];


struct Kept {
    /// The thread is in a submission's preparing.
    open: Cell<bool>,
    totals: [Cell<u64>; KEPT],
}

thread_local! {
    static KEEP: Kept = const { Kept { open: Cell::new(false), totals: [const { Cell::new(0) }; KEPT] } };
    /// The round ahead on this thread: when its `ran` first said the GPU had run.
    static ROUND_RAN: Cell<Option<Instant>> = const { Cell::new(None) };
}

fn nanos(d: Duration) -> u64 {
    d.as_nanos().min(u64::MAX as u128) as u64
}

fn total(i: usize, n: u64) {
    if n != 0 {
        TOTALS[i].fetch_add(n, Relaxed);
    }
}

/// Into this thread's preparing if open (then whether it was).
fn keep(i: usize, n: u64) -> bool {
    KEEP.with(|k| {
        let open = k.open.get();
        if open {
            k.totals[i].set(k.totals[i].get() + n);
        }
        open
    })
}

/// A clock read for a region's start, if the clocks run.
pub(crate) fn now() -> Option<Instant> {
    on().then(Instant::now)
}









/// The heap sync pool's caller waited since `at` for its workers to leave
/// a pass (`crate::descriptor::pool`).
pub(crate) fn pool_wait(at: Option<Instant>) {
    if let Some(from) = at {
        let n = nanos(from.elapsed());
        if keep(POOL_IN, n) {
            keep(POOL_IN_N, 1);
        } else {
            total(POOL_OUT, n);
            total(POOL_OUT_N, 1);
        }
    }
}










/// A contended wait for the guard lock of `us` microseconds by `role`.
pub(crate) fn guard_wait(role: Role, us: u64) {
    if on() {
        total(GUARD0 + role as usize, us.saturating_mul(1000));
    }
}











#[cfg(test)]
mod tests {
    use super::*;

    /// Taken by the tests that take the totals: each would take the other's.
    static TAKING: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The numbers after `from` up to `to` in `line`, each a tenth count,
    /// with the name before each.
    fn numbers(line: &str, from: &str, to: &str) -> Vec<(String, i64)> {
        let start = line.find(from).unwrap() + from.len();
        let end = start + line[start..].find(to).unwrap();
        let mut out = Vec::new();
        let mut name = String::new();
        for word in line[start..end].split([' ', ',', '(', ')', '+', '=']).filter(|w| !w.is_empty()) {
            match word.parse::<f64>() {
                Ok(n) => out.push((std::mem::take(&mut name), (n * 10.0).round() as i64)),
                Err(_) => {
                    name = if name.is_empty() { word.to_owned() } else { format!("{name} {word}") };
                }
            }
        }
        out
    }




    /// What a clock read costs here (printed; under Wine, the cost of the
    /// clocks: some 1,300 reads a frame).
    #[test]
    fn a_clock_read_costs() {
        const READS: u32 = 200_000;
        let started = Instant::now();
        let mut last = started;
        for _ in 0..READS {
            last = std::hint::black_box(Instant::now());
        }
        let ns = (last - started).as_nanos() as f64 / f64::from(READS);
        eprintln!("serial_clocks: a clock read {ns:.0} ns; 1,300 reads {:.3} ms", ns * 1300.0 / 1e6);
        assert!(ns < 100_000.0);
    }
}
