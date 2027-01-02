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
    #[allow(unused_imports)]
    use std::sync::atomic::Ordering::Relaxed;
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


    /// What `after` adds to `before`.
    pub(crate) fn since(before: [u64; 10], after: [u64; 10]) -> [u64; 10] {
        std::array::from_fn(|i| after[i] - before[i])
    }


}
