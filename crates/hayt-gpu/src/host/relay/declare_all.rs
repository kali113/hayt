//! mac (30 November, prep79aa): `HAYT_LANDER=2` with
//! `HAYT_RELAY_DECLARE_ALL=1` (off by default): a marked write declared
//! on a host copy that is not aliased, which a flight in the air may write
//! but holds no declaration on (it has the copy only through the heaps'
//! unordered views, its programs' reach or its marks), goes ahead of that
//! flight's landing instead of waiting for it.
//!
//! Why it waited: the copy's armed pages are per copy, in its tracker
//! (`crate::watch::Tracked::arm`, the pages' saved bytes), and an earlier
//! flight's landing of its marked pages unarms each page it looks at and
//! takes its saved bytes (`Shadow::marked_pages`), which would undo the
//! later declaration's arming. Here the copy is noted as armed ahead for
//! the declaring submission (under the copy's `widened_source`, which a
//! copy-back of marked pages holds throughout), and a landing of an earlier
//! flight leaves the pages alone as the plain order finds them (nothing
//! armed): no unarm, no saved bytes taken (they are the later one's), and
//! its own writes into title memory laid over any saved bytes there
//! (`Tracked::refreshed`). When nothing pending is left on the copy (the
//! later one's copy-back), the note goes with the arming.
//!
//! Two declarers on one copy (a flight in the air holds a pending range on
//! it), unmarked declarations (a snapshot), copy-back spans and pages left
//! open (`HAYT_NMT_PAGES`) still wait, counted apart.

use std::collections::HashMap;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::Mutex;


/// Tests: 1 on, 2 off, else the environment.
#[cfg(test)]
pub(crate) static FORCED: AtomicU64 = AtomicU64::new(0);


/// Copies armed ahead (by address) for the submission that declared there.
static ARMED: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);
static ANY: AtomicBool = AtomicBool::new(false);
/// The flight whose landing runs now on the lander's thread (0: none).
static LANDING: AtomicU64 = AtomicU64::new(0);

const LEFT: usize = 6;
const KEPT: usize = 7;
const BROKEN: usize = 8;
static COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
/// Over the run: gone ahead, waited as two declarers, must-be-0 (tests and the line).
static ALL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];


/// Tests: as [`landing`], for flights landed by hand.
#[cfg(test)]
pub(crate) fn landing_by_hand(seq: u64) {
    landing(seq);
}

/// The submission `copy` (its address) is armed ahead for, 0 if none.
pub(crate) fn armed_for(key: usize) -> u64 {
    if !ANY.load(Acquire) {
        return 0;
    }
    ARMED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&key).copied()).unwrap_or(0)
}


/// Nothing pending is left on the copy at `key` (or it goes): not armed ahead.
pub(crate) fn clear(key: usize) {
    if !ANY.load(Acquire) {
        return;
    }
    let mut m = ARMED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = m.as_mut() {
        map.remove(&key);
        ANY.store(!map.is_empty(), Release);
    }
}

/// Whether a copy-back of the copy at `key` now is an earlier flight's
/// landing while its pages are armed for a later submission (`pages`:
/// how many it looks at, counted).
pub(crate) fn later(key: usize, pages: usize) -> bool {
    let by = armed_for(key);
    let now = LANDING.load(Acquire);
    let later = by != 0 && now != 0 && now < by;
    if later {
        COUNTS[LEFT].fetch_add(pages as u64, Relaxed);
    }
    later
}

/// A page an earlier landing skipped (the title wrote it since its take)
/// whose bytes the later submission's arming saved: kept for its landing,
/// which then puts this flight's writes in too (the plain order keeps the
/// title's bytes there, losing them).
pub(crate) fn kept() {
    COUNTS[KEPT].fetch_add(1, Relaxed);
}

/// A declared range of the copy at `key` copied back: by a flight earlier
/// than the one it is armed ahead for, the rule's premise broke (must be 0).
pub(crate) fn released(key: usize) {
    let by = armed_for(key);
    let now = LANDING.load(Acquire);
    if by != 0 && now != 0 && now < by {
        COUNTS[BROKEN].fetch_add(1, Relaxed);
        if ALL[2].fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                "HAYT_RELAY_DECLARE_ALL: an earlier flight copied back a declared range of a copy armed ahead for a later one"
            );
        }
    }
}


/// Tests: (gone ahead, waited as two declarers, premise broken) over the run.
#[cfg(test)]
pub(crate) fn counts() -> (u64, u64, u64) {
    (ALL[0].load(Relaxed), ALL[1].load(Relaxed), ALL[2].load(Relaxed))
}

