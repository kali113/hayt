//! mac: three cuts of the submitting thread's preparing,
//! aimed at its three largest parts at the prison cell, each behind its own
//! switch, all off by default, and one line beside the `serial path` one
//! that counts what they did.
//!
//! - `HAYT_PREP_FLUSH=1`: a refresh flush in two phases. First every
//!   page the flush's copies take is guarded in one hold of the guard lock,
//!   the pages of all copies joined into runs (a page several copies hold
//!   is guarded once, pages next to each other in one call); then the copies
//!   are made with no guard lock, on the texture workers and the submitting
//!   thread together. Before, each copy's take held the lock on its own
//!   (about 3,000 takes a frame at the cell, the workers waiting 40 ms of
//!   thread time for it) and the submitting thread slept meanwhile. Same
//!   pages guarded, same bytes copied, the copy after its guard as before.
//! - `HAYT_PREP_NULLS=1`: in the heap sync, a slot whose record is no
//!   view any more (the title's frame allocator reused the memory for other
//!   data: about 21,000 slots a frame at the cell, 26 November's
//!   `HAYT_HEAP_REPORTS=check`) keeps the host view it had instead of
//!   being made null, until a view record comes there again (made then as
//!   ever), a draw reads it through a table (made null there, as before) or
//!   its texture is given up. No shader reads such a slot as a descriptor:
//!   The title wrote none there. Slots whose view marks shader writes are
//!   made null as before, so no write set changes. `verify`: the same, and
//!   every such slot a shader reads through the heap afterwards is counted
//!   (texture views: the read marks; 0 if the rule holds).
//! - `HAYT_PREP_GATHER=1`: the upload list's walk of the textures the
//!   heaps view (`crate::bindless::uploads_after`, under each heap's census
//!   lock, at every submission) is made once and reused until a heap's
//!   textures, a texture's host copy or a frame change; what can change
//!   between submissions (read lately, written by the host, staging made)
//!   is looked at again each time. `verify`: both, the walk's result used,
//!   the differences counted (0 if the rule holds).
//!
//! Plain std, so its tests run everywhere.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// A switch's forms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    /// On, with the differences counted (where the switch has a check).
    Verify,
}

/// A switch's rule: unset, empty, `0` or `off` off; `verify` (where
/// `verify` is allowed) verify; anything else on.
fn rule(value: Option<&str>, verify: bool) -> Mode {
    match value.map(str::trim) {
        None | Some("" | "0" | "off") => Mode::Off,
        Some("verify") if verify => Mode::Verify,
        Some(_) => Mode::On,
    }
}

fn name(mode: Mode) -> &'static str {
    match mode {
        Mode::Off => "off",
        Mode::On => "1",
        Mode::Verify => "verify",
    }
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<[Option<Mode>; 3]> = const { std::cell::Cell::new([None; 3]) };
}

fn mode(which: usize) -> Mode {
    #[cfg(test)]
    if let Some(m) = FORCED.with(std::cell::Cell::get)[which] {
        return m;
    }
    static MODES: [OnceLock<Mode>; 3] = [const { OnceLock::new() }; 3];
    const NAMES: [&str; 3] = ["HAYT_PREP_FLUSH", "HAYT_PREP_NULLS", "HAYT_PREP_GATHER"];
    const WHAT: [&str; 3] = [
        "refresh flushes in two phases: every page of the flush guarded in one hold of the guard lock, then the copies \
         made with no lock on the texture workers and the submitting thread",
        "heap syncs leave a slot whose record is no view any more with the view it had (slots marking shader writes \
         made null as before; verify: such slots read through the heap afterwards counted)",
        "the upload list's walk of the heaps' textures made once and reused until a heap's textures, a host texture \
         or the frame change (verify: both, the walk's result used, differences counted)",
    ];
    *MODES[which].get_or_init(|| {
        let mode = rule(std::env::var(NAMES[which]).ok().as_deref(), which != 0);
        if mode != Mode::Off {
            tracing::info!(mode = name(mode), "{}: {}", NAMES[which], WHAT[which]);
        }
        mode
    })
}


/// `HAYT_PREP_NULLS`: slots whose record is no view keep their view.
pub(crate) fn nulls() -> Mode {
    mode(1)
}

/// `HAYT_PREP_GATHER`: the heaps' textures walked once and reused.
pub(crate) fn gather() -> Mode {
    mode(2)
}

/// What is counted between two lines.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum C {
    /// Refresh flushes made in two phases.
    Flushes,
    /// Ranges they asked of tracked copies with changed pages (taken in
    /// the first phase).
    Takes,
    /// Holds of the guard lock for writing in the first phase.
    Holds,
    /// Whole pages the takes asked to guard, summed over the copies, and
    /// after joining them.
    PagesAsked,
    PagesJoined,
    /// Nanoseconds of the first phase and of the second, by the clock on
    /// the submitting thread.
    TakeNs,
    CopyNs,
    /// Copies made in the second phase, and those of them the submitting
    /// thread made itself.
    Copies,
    CopiesHere,
    /// Heap sync: slots whose record is no view any more left with their
    /// view; non-view slots made null as before as their view marks shader
    /// writes; (verify) left slots read through the heap afterwards.
    Left,
    LeftWrites,
    LeftRead,
    /// Upload list: walks of the heaps' textures and their nanoseconds;
    /// reuses of a walk and theirs; (verify) submissions whose reuse
    /// differed from the walk, and the textures that differed.
    Walks,
    WalkNs,
    Reuses,
    ReuseNs,
    Differed,
    DifferedTextures,
}

const N: usize = C::DifferedTextures as usize + 1;

static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

pub(crate) fn add(c: C, n: u64) {
    if n != 0 {
        COUNTS[c as usize].fetch_add(n, Relaxed);
    }
}





/// Upload list (`HAYT_PREP_GATHER`): a generation that changes whenever
/// what a walk of the heaps' textures finds can change other than through
/// what is looked at each time: a heap gains or loses a texture, a host
/// texture is made, replaced or given up, the title releases a texture.
static TEXTURES: AtomicU64 = AtomicU64::new(1);

pub(crate) fn textures_changed() {
    TEXTURES.fetch_add(1, Relaxed);
}


#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Forces the modes on this thread (flush, nulls, gather).
    pub(crate) fn force(modes: [Option<Mode>; 3]) {
        FORCED.with(|m| m.set(modes));
    }

    #[test]
    fn the_rule_reads_off_on_and_verify() {
        for off in [None, Some(""), Some("0"), Some("off"), Some(" off ")] {
            assert_eq!(rule(off, true), Mode::Off);
        }
        assert_eq!(rule(Some("1"), true), Mode::On);
        assert_eq!(rule(Some("verify"), true), Mode::Verify);
        // No check: verify is on.
        assert_eq!(rule(Some("verify"), false), Mode::On);
    }

    #[test]
    fn turns_take_every_item_once() {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let seen: Vec<AtomicU64> = (0..100).map(|_| AtomicU64::new(0)).collect();
        let run = |i: usize| {
            seen[i].fetch_add(1, Relaxed);
        };
        let ran = std::thread::scope(|s| {
            let others: Vec<_> = (0..3).map(|_| s.spawn(|| take_turns(&next, 100, &run))).collect();
            let here = take_turns(&next, 100, &run);
            here + others.into_iter().map(|h| h.join().unwrap()).sum::<usize>()
        });
        assert_eq!(ran, 100);
        assert!(seen.iter().all(|n| n.load(Relaxed) == 1));
    }

    #[test]
    fn the_line_shows_only_what_is_on() {
        let mut n = [0u64; N];
        n[C::Flushes as usize] = 300;
        n[C::Left as usize] = 2_000_000;
        n[C::LeftRead as usize] = 0;
        n[C::Walks as usize] = 10;
        n[C::Reuses as usize] = 290;
        let all = line([Mode::On, Mode::Verify, Mode::Verify], &n, 10.0);
        assert!(all.contains("refresh flushes in two phases 30.0 a frame"), "{all}");
        assert!(all.contains("200000 slots a frame whose record is no view any more kept their view"), "{all}");
        assert!(all.contains("0.0 kept ones read by shaders"), "{all}");
        assert!(all.contains("1.0 walks of the heaps' textures a frame"), "{all}");
        assert!(all.contains("differed from the walk"), "{all}");
        let flush_only = line([Mode::On, Mode::Off, Mode::Off], &n, 10.0);
        assert!(!flush_only.contains("heap syncs") && !flush_only.contains("upload list"), "{flush_only}");
        let nulls_on = line([Mode::Off, Mode::On, Mode::Off], &n, 10.0);
        assert!(!nulls_on.contains("read by shaders") && !nulls_on.contains("two phases"), "{nulls_on}");
    }

    #[test]
    fn forced_modes_answer() {
        force([Some(Mode::On), Some(Mode::Verify), Some(Mode::Off)]);
        assert!(flush());
        assert_eq!(nulls(), Mode::Verify);
        assert_eq!(gather(), Mode::Off);
        force([None; 3]);
    }
}
