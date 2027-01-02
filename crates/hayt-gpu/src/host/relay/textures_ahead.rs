//! mac (30 November): texture refreshes ahead of a flight. The texture gate
//! (`texture::refresh_all` -> `lander::textures` -> `relay::textures`)
//! waits for the last flight in the air that may write a texture's memory.
//! Nearly all of those waits met a flight that has the memory only through
//! the heaps' unordered views or its title-memory programs' reach, where
//! the plan is far wider than what runs write.
//!
//! This file counts, per texture refresh that meets a flight, whether it
//! could go ahead (every flight it meets has its memory only through the
//! heaps' views or the programs' reach) and, once each such flight's exact
//! write set is known, whether that set touched the refreshed range (a
//! refresh that went ahead would have to be done again: the redo rate).
//! `HAYT_LANDER=verify2` counts against the plain order's landings; `=2`
//! counts what could go ahead. Its own file and log parts, so the relay's
//! long format strings stay as other changes left them.
//!
//! The rule (`HAYT_LANDER=2` with `HAYT_RELAY_TEXTURES_AHEAD=1`, off
//! by default): such a refresh does not wait; it reads title memory as it
//! is, and its upload goes into the submission being prepared, behind the
//! flights on the GPU queue as before. The textures it met are kept (weakly:
//! an evicted or dropped one is let go) with the flights met. At each such
//! flight's landing, after its copy-back, its work for after and its
//! bottom-of-pipe writes and before the Signals behind it are told, its exact
//! write set (the look's: declared ranges, marked pages, lands; and the pages
//! its title-memory programs wrote back during the landing, which the look
//! does not have) is tested against each texture's range: where it touches,
//! the texture is made stale for that part ([`Stale`]: its tracker's pages
//! changed again, or the whole texture refreshed), so its next refresh reads
//! the landed bytes. Until then the submissions prepared meanwhile sample the
//! bytes from before (counted: "touched").

use std::sync::{ Mutex,  Weak};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicBool, AtomicU64};

use super::{     join, line,  touches};


/// Counts since the last line, per mode (0 `=2`, 1 `verify2`): refreshes
/// that met a flight; of them, by [`class`] + 1, could go ahead (programs,
/// heaps' views) or waited (looked, declared, marked, other); refreshes
/// gone ahead and their textures; ranges checked against an exact write
/// set; of them touched (to be done again) and their pages; refreshes that
/// could go ahead and waited (too many kept, switch off).
static COUNTS: [[AtomicU64; 14]; 2] = [const { [const { AtomicU64::new(0) }; 14] }; 2];
const CHECKED: usize = 9;
const REDONE: usize = 10;
const PAGES: usize = 11;
/// Ranges touched by the exact write set over the run, per mode (tests).
static REDONE_ALL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A texture brought up to date from title memory, which can be told that
/// part of that memory changed after it was read (`texture::Staging`).
pub(crate) trait Stale: Send + Sync {
    /// `[from, to)` of its memory changed after it was read: its next
    /// refresh reads it again.
    fn stale(&self, from: usize, to: usize);
}

/// Tests: 1 on, 2 off; 0 the variable.
#[cfg(test)]
pub(crate) static FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);



/// A refresh that could go ahead: the flights (`=2`: numbers; verify2:
/// fence values) whose exact write sets are still to be tested, and the
/// texture ranges it met (`=2`: with their textures).
struct Kept {
    of: Vec<u64>,
    ranges: Vec<(usize, usize)>,
    textures: Vec<Weak<dyn Stale>>,
}

/// `=2`: pages the title-memory programs of the landing in progress wrote
/// back ([`by_table`]), taken by [`landed`].
static BY_TABLE: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Per mode (0 `=2`, 1 `verify2`).
static KEPT: [Mutex<Vec<Kept>>; 2] = [const { Mutex::new(Vec::new()) }; 2];
static ANY: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];









/// Tests the kept refreshes of flight `of` (mode `mode`) against its exact
/// write set `exact` (joined): a range it touches would be done again
/// (counted, with its pages); the rest was exact. Those of flights before
/// `of` (never paired) are dropped. The parts touched with their textures
/// (`=2`), for the caller.
fn check(mode: usize, of: u64, exact: &[(usize, usize)]) -> Vec<(Weak<dyn Stale>, usize, usize)> {
    if !ANY[mode].load(Relaxed) {
        return Vec::new();
    }
    let page = crate::watch::PAGE;
    let mut touched = Vec::new();
    let mut kept = KEPT[mode].lock().unwrap_or_else(|e| e.into_inner());
    for k in kept.iter_mut() {
        let had = k.of.contains(&of);
        k.of.retain(|&x| x > of);
        if !had {
            continue;
        }
        for (i, &(a, b)) in k.ranges.iter().enumerate() {
            COUNTS[mode][CHECKED].fetch_add(1, Relaxed);
            if !touches(exact, a, b) {
                continue;
            }
            COUNTS[mode][REDONE].fetch_add(1, Relaxed);
            REDONE_ALL[mode].fetch_add(1, Relaxed);
            let at = exact.partition_point(|r| r.1 <= a);
            for &(x, y) in exact[at..].iter().take_while(|r| r.0 < b) {
                let (x, y) = (x.max(a), y.min(b));
                COUNTS[mode][PAGES].fetch_add((y.div_ceil(page) - x / page) as u64, Relaxed);
                if let Some(t) = k.textures.get(i) {
                    touched.push((t.clone(), x, y));
                }
            }
        }
    }
    kept.retain(|k| !k.of.is_empty());
    ANY[mode].store(!kept.is_empty(), Relaxed);
    touched
}

/// `=2`, from `memory::bind`'s work for after (a landing, on the relay's
/// thread): pages its title-memory programs wrote back into title memory.
pub(crate) fn by_table(pages: impl Iterator<Item = usize>) {
    if ANY[0].load(Relaxed) {
        BY_TABLE.lock().unwrap_or_else(|e| e.into_inner()).extend(pages);
    }
}

/// `=2`, from `relay::tell` and `relay::land`: flight `seq` has landed (its
/// bytes are in title memory, the Signals behind it not told yet). The
/// refreshes kept that met it are tested against its exact write set; a
/// texture whose range it touched is made stale there.
pub(super) fn landed(seq: u64) {
    if !ANY[0].load(Relaxed) {
        return;
    }
    let page = crate::watch::PAGE;
    let mut exact = line().flights.iter().find(|f| f.seq == seq).map(|f| f.written.clone()).unwrap_or_default();
    join(&mut exact, std::mem::take(&mut *BY_TABLE.lock().unwrap_or_else(|e| e.into_inner())).into_iter().map(|p| (p, p + page)));
    for (texture, from, to) in check(0, seq, &exact) {
        if let Some(t) = texture.upgrade() {
            t.stale(from, to);
        }
    }
}

/// `verify2`, from `relay::verify_landed`: submission `value` has landed in
/// the plain order with its exact write set (`copies`, `extra`) and the
/// pages its title-memory programs wrote (`by_table`, `memory::bind`).
pub(crate) fn verify_landed(
    value: u64,
    copies: &[(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)],
    extra: &[(usize, usize)],
    by_table: &[usize],
) {
    if !ANY[1].load(Relaxed) {
        return;
    }
    let page = crate::watch::PAGE;
    let mut exact = Vec::new();
    join(&mut exact, copies.iter().flat_map(|(_, l)| l.iter().copied()));
    join(&mut exact, extra.iter().copied());
    join(&mut exact, by_table.iter().map(|&p| (p, p + page)));
    check(1, value, &exact);
}

/// Tests: refreshes that could go ahead, and ranges touched by an exact
/// write set, over the run, per mode (0 `=2`, 1 `verify2`).
#[cfg(test)]
pub(crate) fn counts(mode: usize) -> (u64, u64) {
    (COULD_ALL[mode].load(Relaxed), REDONE_ALL[mode].load(Relaxed))
}



