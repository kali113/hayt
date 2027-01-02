//! mac (`HAYT_LANDER=2`, 30 November): the shared written-pages marks
//! at flights' looks (`notes/relay.md` "Marks per flight").
//!
//! Shaders of every submission set bits in one bitmap per kind
//! (`crate::shadow::take_marks`), and a look takes all bits set so far and
//! clears them. A flight that may mark is not given while an earlier one
//! that may mark is not looked at (`relay::before_give`), but a flight that
//! plans no marks was looked at like any other: if a later flight that may
//! mark was in the air then, its look took that flight's marks set so far
//! (pages copied back at the wrong landing, maybe with bytes the GPU had
//! not finished; the later flight's look and landing without them). Now
//! such a look leaves the shared marks set for the later flight's look.
//!
//! With `HAYT_RELAY_MARKS=1` (off by default; `=2` to `=4`: that many
//! slots, `=1`: 4) a submission that may mark takes a marks slot in turn
//! and is given without waiting for an earlier one's look. The bitmaps
//! stay where the lists bind them (a root UAV recorded with each draw on
//! The title's threads, before the submission is known, so it cannot point
//! elsewhere per flight). Instead the submission's lists are followed, in
//! an `ExecuteCommandLists` of their own, by the slot's tail: the bitmaps'
//! written pages copied into the slot's two buffers, then zeroed (the read
//! marks, lock words and give-up count after them are not touched). The
//! GPU runs the flights' calls in send order on one queue, so each slot
//! holds exactly the marks set since the tail before, which are its
//! flight's (and those of flights before it that plan none, whose looks
//! left them). Its look reads the slot. A slot is taken again only once its
//! last flight has been looked at; that wait remains ("a look for the
//! shared marks").





/// Tests: the take before 30 November (every look takes the marks).
#[cfg(test)]
pub(crate) static OLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tests: the pages (title addresses) each look took, in order.
#[cfg(test)]
pub(crate) static LOOKS: std::sync::Mutex<Vec<Vec<usize>>> = std::sync::Mutex::new(Vec::new());

/// Tests: the slots' tails given.
#[cfg(test)]
static TAILS: AtomicU64 = AtomicU64::new(0);



/// Tests: the slots plus 1 (1: off; 0: the environment).
#[cfg(test)]
pub(crate) static FORCED: AtomicU64 = AtomicU64::new(0);













/// Tests: (looks that left the marks, pages found at the look of a flight
/// that planned none since the start), not taken.
#[cfg(test)]
pub(crate) fn counts() -> (u64, u64) {
    (COUNTS[LEFT].load(Relaxed), STRAY_ALL.load(Relaxed))
}

/// Tests: (submissions given a slot, given while an earlier one that may
/// mark was not looked at, waited for the slot's last flight's look, slots
/// taken early since the start, tails given), not taken.
#[cfg(test)]
pub(crate) fn slot_counts() -> (u64, u64, u64, u64, u64) {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    (c(ASKED), c(AHEAD), c(WAITED), EARLY_ALL.load(Relaxed), TAILS.load(Relaxed))
}

