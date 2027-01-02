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
use std::sync::atomic::Ordering::{Acquire,  Release};
use std::sync::atomic::AtomicBool;
use std::sync::Mutex;


/// Tests: 1 on, 2 off, else the environment.
#[cfg(test)]
pub(crate) static FORCED: AtomicU64 = AtomicU64::new(0);


/// Copies armed ahead (by address) for the submission that declared there.
static ARMED: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);
static ANY: AtomicBool = AtomicBool::new(false);



/// Tests: as [`landing`], for flights landed by hand.
#[cfg(test)]
pub(crate) fn landing_by_hand(seq: u64) {
    landing(seq);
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





/// Tests: (gone ahead, waited as two declarers, premise broken) over the run.
#[cfg(test)]
pub(crate) fn counts() -> (u64, u64, u64) {
    (ALL[0].load(Relaxed), ALL[1].load(Relaxed), ALL[2].load(Relaxed))
}

