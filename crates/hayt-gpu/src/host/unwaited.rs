//! Title submissions the host GPU is not waited for
//! (`HAYT_ASYNC_SUBMIT=1`; off by default, and then nothing here runs
//! but the submission lock, [`Host::submissions`], and the counting of
//! [`lines`]).
//!
//! [`Host::run`] prepares a submission of the title's, gives it to the host
//! GPU and returns ([`Host::leave`]), so the title's thread goes on while
//! the GPU runs it. What the submission still owes (the check that it ran,
//! what its shaders wrote copied back into title memory, its lists' work
//! for after, their bottom-of-pipe writes, the retired resources, its lists
//! given back) is done by [`Host::finish`], the same code as for a
//! submission that was waited for, when something waits for it:
//!
//! - the next submission, the title's or ours (the present's copy, texture
//!   uploads, captures), before anything of it is prepared
//!   ([`Host::submissions`]): one submission at a time from preparation to
//!   copy-back, as before, and ours always wait, as they read or free what
//!   they made as soon as they return;
//! - a queue's Signal, before the title's fence moves (`crate::queue`),
//!   if the submission is that queue's ([`settle_signal`]); or, with
//!   `HAYT_ASYNC_SIGNALS=1`, the Signal returns and the fence moves when
//!   the submission is finished by something else ([`signal_behind`]);
//! - a queue's head whose wait does not hold, if the submission owes a
//!   bottom-of-pipe write where the wait reads (`crate::hold::World::owed`,
//!   [`settle_waits`]); with `HAYT_ASYNC_SETTLE_ALL=1` every Signal and
//!   every such head;
//! - a present, before the picture is looked at (`crate::queue`);
//! - a queue's page mapping (`CopyPageMappingsBatchX`), which the console
//!   does after the queue's work before it: what that work owes title
//!   memory goes where the pages still are;
//! - [`Host::quiet`], which waits for the GPU alone ([`Host::stand`]): the
//!   rest is left to the next of the above, as its caller holds locks;
//! - failing all of those, a thread of ours ([`idle`]) once the GPU has
//!   run it: the title may read memory for a bottom-of-pipe write (or for
//!   what its shaders wrote) without calling us, as it may on the console,
//!   where the GPU writes it with nobody waiting.
//!
//! At most one submission is left so, and the submission lock is taken by
//! nobody without one of these, so everything that says "the last
//! submission has run" under that lock still holds. Its lists stay held
//! here until it is finished: a title list reset or released meanwhile
//! leaves its host list to us (`crate::list::restart`), as for a list a
//! queue holds.
//!
//! The next submission's buffer copies could be refreshed while the
//! one before runs, with `Shadow::update` going around the ranges a running
//! submission's shaders write; here it copies under them and into their
//! snapshot, which is right only once that submission has been copied back
//! (`crate::shadow::Shadow::update_tracked`). So only the copies the
//! running submission cannot write are refreshed early, and only with
//! `HAYT_ASYNC_PREWARM=1` ([`Host::prewarm`]).
#[cfg(test)]
use std::sync::atomic::Ordering::Relaxed;

use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Acquire;

use super::*;

/// mac: the next submission prepared while this one runs (`HAYT_FLIGHTS`).
pub(crate) mod flights;
/// mac: the overlap line's counts (E1 of `notes/overlap-stages-design.md`).
pub(crate) mod lines;

/// Whether the title's submissions may return before the host GPU has run
/// them (`HAYT_ASYNC_SUBMIT=1`).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if tests::FORCED.load(Relaxed) && tests::ours() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("HAYT_ASYNC_SUBMIT");
        if on {
            tracing::info!(
                "HAYT_ASYNC_SUBMIT: the title's submissions return before the host GPU has run them, \
                 and are finished when something waits for them"
            );
        }
        on
    })
}





/// What finished a submission left to the host GPU.
#[derive(Clone, Copy, Debug)]
pub(crate) enum By {
    /// The title's next submission.
    Next,
    /// A submission of ours.
    Ours,
    /// A queue's Signal.
    Signal,
    /// A queue's head whose wait did not hold.
    Wait,
    /// A present.
    Present,
    /// A queue's page mapping.
    Mapping,
    /// A view heap being made (the wait for the GPU alone).
    Quiet,
    /// Nothing: our thread, once the host GPU had run it.
    Idle,
}





/// Its fence value while it is not finished, else 0: read without a lock.
static VALUE: AtomicU64 = AtomicU64::new(0);










/// Finishes the submission left to the host GPU, if there is one: waits
/// for it and does what it owes. Whether there was one. Nothing on a thread
/// that holds the submission lock (inside a submission none is left).
pub(crate) fn settle(by: By) -> bool {
    settle_before(by, &[])
}

/// [`settle`], when the lists that run next are known (`next`, else none).
fn settle_before(by: By, next: &[&HostList]) -> bool {
    // mac (`super::relay`): everything in the air lands first.
    if super::relay::on() {
        return lander_why(by).is_some_and(relay_settle);
    }
    if VALUE.load(Acquire) == 0 || HOLDS_SUBMISSIONS.with(std::cell::Cell::get) {
        // mac: with the lander, what tells the title or reads what the
        // submission wrote waits for its landing too.
        return lander_why(by).is_some_and(super::lander::wait);
    }
    return false
}















/// Tests: taken by what waits for the submission lock ([`Host::run`],
/// [`settle`], [`Host::quiet`]), so that it stays out while a test here has
/// the submissions to itself.
#[cfg(test)]
pub(super) use tests::{Shared, shared};


/// mac (`super::relay`): a settle for `why` by any thread: as the
/// submission lock's holder (which looks at the flights the GPU has run),
/// taking the lock if this thread does not hold it. Whether it waited.
fn relay_settle(why: super::lander::Why) -> bool {
    if !super::relay::in_air() {
        return false;
    }
    if HOLDS_SUBMISSIONS.with(std::cell::Cell::get) {
        return super::relay::settle(why);
    }
    return false
}


/// mac: with the lander on, what a settle by `by` waits for the landing as.
fn lander_why(by: By) -> Option<super::lander::Why> {
    use super::lander::Why;
    if !super::lander::on() {
        return None;
    }
    match by {
        By::Ours => Some(Why::Sync),
        By::Signal | By::Wait => Some(Why::Signal),
        By::Present => Some(Why::Present),
        By::Mapping => Some(Why::Other),
        By::Next | By::Quiet | By::Idle => None,
    }
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::sync::atomic::Ordering::Relaxed;
    #[allow(unused_imports)]
    use std::sync::atomic::Ordering::Release;
    #[allow(unused_imports)]
    use std::time::Duration;
    #[allow(unused_imports)]
    use super::super::lander::Why;
    use super::*;

    /// Turns the switch on for the tests here, whatever the environment.
    pub(super) static FORCED: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    /// Our thread leaves the submission left alone while set.
    pub(super) static IDLE_HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    /// Keeps concurrent GPU tests from settling or standing an in-flight
    /// submission while an `unwaited::tests` test mutates the global
    /// switches and asserts on in-flight submission counters. Normal GPU
    /// tests take a shared read lock (no contention with each other); tests
    /// here take the exclusive write lock.
    static EXCLUSIVE: std::sync::RwLock<()> = std::sync::RwLock::new(());

    thread_local! {
        static OWNS_EXCLUSIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        static HOLDS_SHARED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        pub(super) static IS_IDLER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// The shared side of [`EXCLUSIVE`], until dropped. Nothing for the test
    /// that holds it exclusively, for our thread (which finishes what that
    /// test leaves), and for a thread that holds it already (a submission's
    /// dumps submit lists of their own, diagnostics): a second shared lock
    /// would wait behind a test that waits for the first to go.
    pub(in crate::host) struct Shared(Option<std::sync::RwLockReadGuard<'static, ()>>);

    pub(in crate::host) fn shared() -> Shared {
        if OWNS_EXCLUSIVE.with(std::cell::Cell::get)
            || IS_IDLER.with(std::cell::Cell::get)
            || HOLDS_SHARED.with(|h| h.replace(true))
        {
            return Shared(None);
        }
        Shared(Some(EXCLUSIVE.read().unwrap_or_else(|e| e.into_inner())))
    }

    impl Drop for Shared {
        fn drop(&mut self) {
            if self.0.is_some() {
                HOLDS_SHARED.with(|h| h.set(false));
            }
        }
    }

    /// Whether the forced switches are this thread's to see: the test that
    /// set them (they are set only under [`Exclusive`]), a thread that works
    /// under the submission lock (while they are set, only that test's
    /// work), and our thread. Another test's Signals and waits go on
    /// meanwhile as with the switches off.
    pub(super) fn ours() -> bool {
        OWNS_EXCLUSIVE.with(std::cell::Cell::get) || IS_IDLER.with(std::cell::Cell::get) || holds_submissions()
    }

    /// Exclusive access to the host submission path for tests that toggle
    /// `FORCED`, `flights::FORCED`, or `IDLE_HELD` (and, under them,
    /// `flights::FORCED_ALIAS`, `FORCED_WRITES`, `FORCED_UPLOADS(2)`). Settles
    /// any in-flight submission and resets all switches on drop, even on
    /// panic: memory a test's submission writes is declared before this, to
    /// outlive it.
    struct Exclusive(std::sync::RwLockWriteGuard<'static, ()>);

    impl Exclusive {
        fn enter(forced: bool, flights_on: bool, idle_held: bool) -> Exclusive {
            let guard = EXCLUSIVE.write().unwrap_or_else(|e| e.into_inner());
            OWNS_EXCLUSIVE.with(|f| f.set(true));
            settle(By::Signal);
            IDLE_HELD.store(idle_held, Relaxed);
            flights::FORCED.store(flights_on, Relaxed);
            FORCED.store(forced, Relaxed);
            Exclusive(guard)
        }
    }

    impl Drop for Exclusive {
        fn drop(&mut self) {
            // What the test left is finished before another test runs, and
            // the switches are off again whatever that does. A panic from
            // it (its lists' work for after runs here) goes on after
            // them, but not in a test that failed already: one that left
            // this drop while the first unwinds would abort the whole
            // test binary.
            let settled = std::panic::catch_unwind(|| settle(By::Signal));
            IDLE_HELD.store(false, Relaxed);
            // mac: a test that failed with one of these on (they are set
            // under this guard) leaves it on no longer than the guard.
            flights::FORCED_ALIAS.store(false, Relaxed);
            flights::FORCED_WRITES.store(false, Relaxed);
            flights::FORCED_UPLOADS.store(false, Relaxed);
            flights::FORCED_UPLOADS2.store(false, Relaxed);
            flights::FORCED.store(false, Relaxed);
            FORCED.store(false, Relaxed);
            // mac: after the settle, which waited for a landing.
            crate::host::lander::FORCED.store(0, Relaxed);
            crate::host::relay::FORCED_CAP.store(0, Relaxed);
            OWNS_EXCLUSIVE.with(|f| f.set(false));
            let _ = &self.0;
            if let Err(panic) = settled
                && !std::thread::panicking()
            {
                std::panic::resume_unwind(panic);
            }
        }
    }

    /// mac: both switches on (`HAYT_ASYNC_SUBMIT`, `HAYT_FLIGHTS`),
    /// and our thread held off, exclusively, until dropped.
    struct Flights {
        _exclusive: Exclusive,
    }

    impl Flights {
        fn on() -> Flights {
            Flights {
                _exclusive: Exclusive::enter(true, true, true),
            }
        }
    }











    /// mac: the two rules for the texture uploads beside the one left that
    /// never finish it: E2b (`uploads`) and E2c (`uploads2`).
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Rule {
        E2b,
        E2c,
    }

    /// mac: a rule's switches for a test (flights, `alias`, `uploads` or
    /// `uploads2`), off again when dropped; `None` (and a line) where the
    /// test cannot run: it needs Rosetta (the aliasing) and the heap sync
    /// ahead (`HAYT_ASYNC_HEAP_SYNC=1`, else every flight is finished at
    /// the heap sync, before the uploads).
    struct E2b(#[allow(dead_code)] Flights);

    impl E2b {
        fn on(rule: Rule) -> Option<E2b> {
            let flights = Flights::on();
            if !crate::watch::rosetta() || !crate::descriptor::ahead::on() {
                eprintln!("skipped: needs Rosetta and HAYT_ASYNC_HEAP_SYNC=1");
                return None;
            }
            flights::FORCED_ALIAS.store(true, Relaxed);
            match rule {
                Rule::E2b => flights::FORCED_UPLOADS.store(true, Relaxed),
                Rule::E2c => flights::FORCED_UPLOADS2.store(true, Relaxed),
            }
            Some(E2b(flights))
        }
    }

    impl Drop for E2b {
        fn drop(&mut self) {
            flights::FORCED_UPLOADS2.store(false, Relaxed);
            flights::FORCED_UPLOADS.store(false, Relaxed);
            flights::FORCED_ALIAS.store(false, Relaxed);
        }
    }


































    /// mac (texture refreshes ahead): a texture for the relay's tests,
    /// holding what its refreshes read of title memory (256 bytes); made
    /// stale by the relay's check, then read again.
    struct FakeTexture {
        at: usize,
        held: Mutex<Vec<u8>>,
        stale: std::sync::atomic::AtomicU64,
        due: std::sync::atomic::AtomicBool,
    }


    impl FakeTexture {
        fn new(at: usize) -> std::sync::Arc<FakeTexture> {
            std::sync::Arc::new(FakeTexture {
                at,
                held: Mutex::new(Vec::new()),
                stale: std::sync::atomic::AtomicU64::new(0),
                due: std::sync::atomic::AtomicBool::new(true),
            })
        }

        /// Its refresh: title memory read if due (the first, or made stale).
        fn refresh(&self) {
            if self.due.swap(false, Relaxed) {
                // SAFETY: the test's own buffer, alive while the texture is used.
                let now = unsafe { std::slice::from_raw_parts(self.at as *const u8, 256) }.to_vec();
                *self.held.lock().unwrap_or_else(|e| e.into_inner()) = now;
            }
        }

        fn holds(&self, v: u8) -> bool {
            let held = self.held.lock().unwrap_or_else(|e| e.into_inner());
            held.len() == 256 && held.iter().all(|&b| b == v)
        }
    }









}
