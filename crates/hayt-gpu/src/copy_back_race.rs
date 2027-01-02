//! mac: title writes that land inside a copy-back's window
//! (`HAYT_COPY_BACK_RACE_COUNT=1`, a count only, off by default;
//! `notes/copy-back-race.md`). After a submission, `crate::shadow` reads a
//! page of title memory, writes the copy's bytes over it, and makes it
//! read-only again; the title's threads may write the page in between,
//! and nothing stops them. Counted, per path (marked pages, snapshots, pages
//! shaders wrote at computed addresses), of the pages read:
//!
//! - reverted: title memory changed between our look and our write (its
//!   digest differs from our read's, or, where nothing was saved, the page
//!   faulted since the look found it unchanged), so our write put older
//!   bytes over the title's;
//! - stale: once read-only again, title memory differs from the copy and
//!   nothing marks the page changed, so no refresh brings the title's bytes
//!   into the copy;
//! - lost: a page left stale that a later copy-back writes over title
//!   memory where nothing tells the GPU's bytes from the title's (the copy's
//!   bytes still hold what they held then, title memory still holds the
//!   title's write), so the title's write is gone from both.
//!
//! Nothing written changes. Unset, the copy-back asks [`on`] once a call
//! (a loaded flag) and does nothing more.
//!
//! Plain std, so its tests run everywhere.

#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};


/// Whether the count is on (`HAYT_COPY_BACK_RACE_COUNT=1`).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = tests::FORCED.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("HAYT_COPY_BACK_RACE_COUNT");
        if on {
            tracing::info!(
                "HAYT_COPY_BACK_RACE_COUNT=1: copy-backs count the title writes that land between their read of a page and its re-guard (a count only)"
            );
        }
        on
    })
}











/// Stale pages by (copy, page number): sampled (offset in the page, title
/// byte, copy byte) where they differed when the page was made read-only.
type StaleMap = BTreeMap<(usize, usize), Vec<(u16, u8, u8)>>;
static STALE: Mutex<StaleMap> = Mutex::new(BTreeMap::new());

fn stale() -> std::sync::MutexGuard<'static, StaleMap> {
    STALE.lock().unwrap_or_else(|e| e.into_inner())
}




/// Copy `copy` goes: its stale pages with it.
pub(crate) fn forget_copy(copy: usize) {
    let mut map = stale();
    let keys: Vec<(usize, usize)> = map
        .range((copy, 0)..=(copy, usize::MAX))
        .map(|(k, _)| *k)
        .collect();
    for k in keys {
        map.remove(&k);
    }
}

thread_local! {
    /// Room for a page of title memory read again.
    static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}



/// A test's way into a copy-back's window: [`hook`] runs the thread's
/// callback at each [`Stage`].
#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Stage {
    /// Marked and memory paths: after the changed check, before our read.
    BeforeRead,
    /// After our read of the page at the address given.
    Read,
    /// After the writes, before the re-guard (the address: the marked
    /// copy's start, the snapshot range's, or the page's).
    Wrote,
}

/// Runs this thread's [`tests::HOOK`] (none: nothing), outside its cell, so
/// that it may fault into the guard handler.
#[cfg(test)]
pub(crate) fn hook(stage: Stage, at: usize) {
    let taken = tests::HOOK.with(|h| h.borrow_mut().take());
    if let Some(mut f) = taken {
        f(stage, at);
        tests::HOOK.with(|h| *h.borrow_mut() = Some(f));
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    type Hook = Box<dyn FnMut(Stage, usize)>;

    thread_local! {
        /// A test's choice, whatever the environment says.
        pub(crate) static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
        pub(crate) static HOOK: std::cell::RefCell<Option<Hook>> = const { std::cell::RefCell::new(None) };
    }

    /// The count on for this thread, and `hook` in the window, while it lives.
    pub(crate) struct Here;

    impl Here {
        pub(crate) fn new(hook: impl FnMut(Stage, usize) + 'static) -> Self {
            FORCED.with(|f| f.set(Some(true)));
            HOOK.with(|h| *h.borrow_mut() = Some(Box::new(hook)));
            Here
        }
    }

    impl Drop for Here {
        fn drop(&mut self) {
            FORCED.with(|f| f.set(None));
            HOOK.with(|h| *h.borrow_mut() = None);
        }
    }

    /// The counts ([`NOW`], [`ALL`]) are the process's: a test that asserts
    /// by how much they moved holds this first, so that no other such test
    /// moves them meanwhile on another thread (a poisoned lock still serves).
    pub(crate) static SERIAL: Mutex<()> = Mutex::new(());

    /// The counts since the start: per path looked, reverted, stale; lost.
    pub(crate) fn counts() -> [u64; 10] {
        let all = ALL.each_ref().map(|n| n.load(Relaxed));
        std::array::from_fn(|i| all[i])
    }

    /// What `after` adds to `before`.
    pub(crate) fn since(before: [u64; 10], after: [u64; 10]) -> [u64; 10] {
        std::array::from_fn(|i| after[i] - before[i])
    }

    #[test]
    fn a_digest_changes_with_any_one_word_or_tail_byte() {
        let page: Vec<u8> = (0..PAGE + 5).map(|i| (i * 7 + i / 251) as u8).collect();
        let base = digest(&page);
        assert_eq!(digest(&page), base, "the same bytes, the same digest");
        for at in [0, 7, 8, 31, 32, 4095, PAGE - 1, PAGE, PAGE + 4] {
            let mut changed = page.clone();
            changed[at] ^= 0x40;
            assert_ne!(digest(&changed), base, "byte {at}");
        }
        assert_ne!(
            digest(&page[..PAGE]),
            digest(&page[..PAGE + 1]),
            "the length counts"
        );
        // Two words swapped between lanes.
        let mut swapped = page.clone();
        swapped.copy_within(0..8, 8);
        swapped[..8].copy_from_slice(&page[8..16]);
        assert_ne!(digest(&swapped), base);
    }

    /// A stale page is lost when a later write puts the copy's old bytes over
    /// The title's write that is still there; healed, refreshed or rewritten
    /// by the title, it is not; equal bytes are never stale; a copy that goes
    /// takes its pages; the counts move by exactly those, and the line shows
    /// them only with the count on.
    #[test]
    fn stale_pages_are_lost_only_while_the_copy_still_lacks_the_titles_write() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let before = counts();
        let (copy, other) = (0x5a5a_0000usize, 0x5a5b_0000usize);
        let at = 0x7_0000_0000usize + 3 * PAGE;
        let held = vec![0x11u8; PAGE];
        let mut title = held.clone();
        title[100] = 0x22;
        title[40_000] = 0x33;
        // Equal: not stale; changed since: not stale.
        assert!(!after_reguard(Path::Marked, copy, at, &held, &held, || {
            false
        }));
        assert!(!after_reguard(
            Path::Marked,
            copy,
            at,
            &title,
            &held,
            || true
        ));
        assert!(
            !lost_if_stale(copy, at, &title, &held),
            "nothing remembered"
        );
        // Stale, then written over while the copy still lacks the write: lost, once.
        assert!(after_reguard(Path::Marked, copy, at, &title, &held, || {
            false
        }));
        assert!(lost_if_stale(copy, at, &title, &held));
        assert!(
            !lost_if_stale(copy, at, &title, &held),
            "forgotten once checked"
        );
        // Stale, then the copy took the title's bytes: not lost.
        assert!(after_reguard(
            Path::Snapshot,
            copy,
            at,
            &title,
            &held,
            || false
        ));
        assert!(!lost_if_stale(copy, at, &title, &title));
        // Stale, then the title wrote the bytes back: not lost.
        assert!(after_reguard(Path::Memory, copy, at, &title, &held, || {
            false
        }));
        assert!(!lost_if_stale(copy, at, &held, &held));
        // Healed, or the copy gone: not lost.
        assert!(after_reguard(Path::Marked, copy, at, &title, &held, || {
            false
        }));
        healed(copy, at / PAGE);
        assert!(!lost_if_stale(copy, at, &title, &held));
        assert!(after_reguard(Path::Marked, copy, at, &title, &held, || {
            false
        }));
        assert!(after_reguard(
            Path::Marked,
            other,
            at,
            &title,
            &held,
            || false
        ));
        forget_copy(copy);
        assert!(!lost_if_stale(copy, at, &title, &held));
        // Another copy's stale page is its own; a part of a page counts
        // by its offsets in the page.
        assert!(lost_if_stale(other, at, &title, &held));
        assert!(after_reguard(
            Path::Marked,
            copy,
            at + 64,
            &title[64..],
            &held[64..],
            || false
        ));
        assert!(lost_if_stale(copy, at, &title, &held));
        // Reverted: a digest that moved, or a fault.
        let read = digest(&held);
        assert!(!before_write(Path::Marked, read, Some(read), false));
        assert!(!before_write(Path::Marked, read, None, false));
        assert!(before_write(
            Path::Marked,
            read,
            Some(digest(&title)),
            false
        ));
        assert!(before_write(Path::Snapshot, read, Some(read), true));
        looked(Path::Memory);
        let got = since(before, counts());
        // looked, reverted, stale: marked, snapshot, memory; lost.
        assert_eq!(got, [0, 1, 5, 0, 1, 1, 1, 0, 1, 3]);
        FORCED.with(|f| f.set(Some(false)));
        assert_eq!(line(1.0), "");
        FORCED.with(|f| f.set(Some(true)));
        let shown = line(1.0);
        assert!(
            shown.starts_with("; copy-back races (HAYT_COPY_BACK_RACE_COUNT) a frame: marked "),
            "{shown}"
        );
        assert!(shown.contains(" lost; since the start: marked "), "{shown}");
        assert!(
            line(1.0).contains("marked 0 looked 0.00 reverted 0.00 stale"),
            "the frame part starts again"
        );
        FORCED.with(|f| f.set(None));
    }
}
