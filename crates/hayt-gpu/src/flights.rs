//! mac: the plain arithmetic of the flights (`crate::host::unwaited::flights`,
//! `HAYT_FLIGHTS=1`) and of their frame lines: plain std, so its tests
//! run everywhere.

/// Title memory as ranges `[from, to)`: after [`Spans::join`], in order,
/// none touching the next.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Spans(Vec<(usize, usize)>);

impl Spans {







    #[cfg(test)]
    fn ranges(&self) -> &[(usize, usize)] {
        &self.0
    }
}





/// mac: the names `HAYT_FLIGHTS_WITH=<list>` takes, each building on the
/// ones before it (`notes/overlap-stages-design.md` §6), but `uploads`
/// (E2b, a refinement of `alias`) and `uploads2` (E2c, the same at a cost
/// proportional to what changed), which need `alias` only ([`NEEDS`]) and
/// do not go together ([`EXCLUDES`]).
pub(crate) const WITH: [&str; 8] = ["alias", "writes", "copies", "ring", "relay", "present", "uploads", "uploads2"];

/// The names each of [`WITH`] needs taken first (bits).
const NEEDS: [u32; 8] = [0, 0b1, 0b11, 0b111, 0b1111, 0b1_1111, 0b1, 0b1];

/// The names each of [`WITH`] cannot be taken with (bits): `uploads2` is
/// refused beside `uploads` (one rule for the texture uploads at a time).
const EXCLUDES: [u32; 8] = [0, 0, 0, 0, 0, 0, 0, 1 << 6];












/// `HAYT_FLIGHTS_WITH`'s rule: of the comma list `value`, the names taken
/// (bit `i` for [`WITH`]`[i]`), and a line for each one refused: unknown, not
/// in this build (`built`, the bits it has), asked without every name it
/// needs ([`NEEDS`]: the ones before it), asked with one it cannot go with
/// ([`EXCLUDES`], taken before it), or refused by `refuse(i)` for a reason
/// of its own.
pub(crate) fn with_names(value: &str, built: u32, refuse: impl Fn(usize) -> Option<&'static str>) -> (u32, Vec<String>) {
    let mut asked = 0u32;
    let mut refused = Vec::new();
    for name in value.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        match WITH.iter().position(|w| w.eq_ignore_ascii_case(name)) {
            Some(i) => asked |= 1 << i,
            None => refused.push(format!("{name}: not a name it takes ({})", WITH.join(","))),
        }
    }
    let mut taken = 0u32;
    for (i, name) in WITH.iter().enumerate().filter(|&(i, _)| asked & 1 << i != 0) {
        let why = if built & 1 << i == 0 {
            Some("not in this build".to_owned())
        } else if taken & NEEDS[i] != NEEDS[i] {
            let needed: Vec<&str> = (0..WITH.len()).filter(|&k| NEEDS[i] & 1 << k != 0).map(|k| WITH[k]).collect();
            Some(format!("it needs {} first", needed.join(",")))
        } else if taken & EXCLUDES[i] != 0 {
            let with: Vec<&str> = (0..WITH.len()).filter(|&k| taken & EXCLUDES[i] & 1 << k != 0).map(|k| WITH[k]).collect();
            Some(format!("it does not go with {}", with.join(",")))
        } else {
            refuse(i).map(str::to_owned)
        };
        match why {
            Some(why) => refused.push(format!("{name}: {why}")),
            None => taken |= 1 << i,
        }
    }
    (taken, refused)
}

/// mac: E1 of `notes/overlap-stages-design.md` (lines only): per thread that
/// calls us, the microseconds inside our queue calls (the outermost one),
/// waiting for the held-work lock and waiting for the submission lock, since
/// the last frame line. This counting runs on every queue call whatever the
/// switches (only the line needs `HAYT_ASYNC_SUBMIT=1`;
/// `crate::host::unwaited::lines` has its cost).
///
/// A thread takes one of [`threads::SLOTS`] rows at its first count (under
/// a lock, once) and gives it back when it ends; what it counted since the
/// last line is then kept under its id for that line, and the row starts
/// again at zero for the next thread. A count itself is a thread-local read
/// and an atomic add, as before. The threads past the rows at once count
/// together in one more row, with how many shared it (a thread there stays
/// there), as do threads that end past [`threads::ENDED`] since the last
/// line (so that nothing grows while no line is made).
pub(crate) mod threads {
    use std::cell::Cell;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Instant;

    /// Threads with a row of their own at once.
    pub(crate) const SLOTS: usize = 16;

    /// Threads that ended since the last line kept under their own ids.
    pub(crate) const ENDED: usize = 64;

    /// The row the threads past [`SLOTS`] share.
    const SHARED: usize = SLOTS;

    /// No row yet (or given back).
    const NONE: usize = usize::MAX;

    /// What a thread's time went on.
    #[derive(Clone, Copy)]
    pub(crate) enum Spent {
        Inside = 0,
        Held = 1,
        Lock = 2,
    }

    /// Per row, microseconds by [`Spent`]: [`SLOTS`] rows of one thread
    /// each, then [`SHARED`].
    static US: [[AtomicU64; 3]; SLOTS + 1] = [const { [const { AtomicU64::new(0) }; 3] }; SLOTS + 1];

    /// Who holds the rows: taken when a thread takes or gives back its row,
    /// and by [`take`]; never on a count.
    static ROWS: Mutex<Rows> =
        Mutex::new(Rows { ids: [None; SLOTS], ended: Vec::new(), shared_now: 0, shared_ended: 0 });

    struct Rows {
        /// Per row, the id of the thread that holds it.
        ids: [Option<u64>; SLOTS],
        /// Threads that ended since the last take: id, microseconds.
        ended: Vec<(u64, [u64; 3])>,
        /// Threads counting in [`SHARED`] now,
        shared_now: usize,
        /// and those that counted there and ended since the last take.
        shared_ended: usize,
    }

    fn rows() -> std::sync::MutexGuard<'static, Rows> {
        ROWS.lock().unwrap_or_else(|e| e.into_inner())
    }

    thread_local! {
        /// The thread's row, read on every count (nothing to drop, so the
        /// read costs what it did).
        static SLOT: Cell<usize> = const { Cell::new(NONE) };
        /// Gives the row back when the thread ends (touched once, when the
        /// thread takes its row).
        static GIVE_BACK: GiveBack = const { GiveBack(Cell::new(NONE)) };
        static DEPTH: Cell<u32> = const { Cell::new(0) };
    }

    /// Gives the thread's row (`.0`) back when the thread ends.
    struct GiveBack(Cell<usize>);

    impl Drop for GiveBack {
        fn drop(&mut self) {
            // A count after this (from another local's drop) takes a row
            // again, and as it can no longer give one back, shares one.
            let _ = SLOT.try_with(|s| s.set(NONE));
            let row = self.0.get();
            let mut rows = rows();
            if row == SHARED {
                rows.shared_now = rows.shared_now.saturating_sub(1);
                rows.shared_ended += 1;
            } else if let Some(id) = rows.ids.get_mut(row).and_then(Option::take) {
                // Its row starts again at zero; what it counted stays its own.
                let us = US[row].each_ref().map(|u| u.swap(0, Relaxed));
                if us != [0; 3] {
                    if rows.ended.len() < ENDED {
                        rows.ended.push((id, us));
                    } else {
                        for (k, u) in us.into_iter().enumerate() {
                            US[SHARED][k].fetch_add(u, Relaxed);
                        }
                        rows.shared_ended += 1;
                    }
                }
            }
        }
    }

    /// The row for the thread's first count: a free one, or the shared one.
    #[cold]
    fn claim() -> usize {
        let id = id();
        let mut rows = rows();
        // Its own row only if it can be given back (not from the drop of
        // another of the thread's locals once this one is gone).
        match rows.ids.iter().position(Option::is_none) {
            Some(i) if GIVE_BACK.try_with(|g| g.0.set(i)).is_ok() => {
                rows.ids[i] = Some(id);
                i
            }
            _ if GIVE_BACK.try_with(|g| g.0.set(SHARED)).is_ok() => {
                rows.shared_now += 1;
                SHARED
            }
            _ => {
                rows.shared_ended += 1;
                SHARED
            }
        }
    }

    /// The thread's id as the table shows it (the Windows thread id).
    pub(crate) fn id() -> u64 {
        #[cfg(windows)]
        // SAFETY: a plain query.
        return u64::from(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() });
        #[cfg(not(windows))]
        {
            static NEXT: AtomicU64 = AtomicU64::new(1);
            thread_local!(static ID: u64 = NEXT.fetch_add(1, Relaxed));
            ID.with(|i| *i)
        }
    }

    fn slot() -> usize {
        SLOT.with(|s| {
            if s.get() == NONE {
                s.set(claim());
            }
            s.get()
        })
    }

    pub(crate) fn add(spent: Spent, us: u64) {
        US[slot()][spent as usize].fetch_add(us, Relaxed);
    }

    /// Times the thread's outermost call of ours while it lives.
    pub(crate) struct Inside(Option<Instant>);

    impl Inside {
        pub(crate) fn enter() -> Inside {
            let outermost = DEPTH.with(|d| {
                d.set(d.get() + 1);
                d.get() == 1
            });
            Inside(outermost.then(Instant::now))
        }
    }

    impl Drop for Inside {
        fn drop(&mut self) {
            DEPTH.with(|d| d.set(d.get() - 1));
            if let Some(at) = self.0 {
                add(Spent::Inside, at.elapsed().as_micros() as u64);
            }
        }
    }


}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use super::*;


    /// `HAYT_FLIGHTS_WITH`: names in their order, each needing those
    /// before it; unknown, unbuilt and otherwise refused names named.
    #[test]
    fn flights_with_takes_each_name_after_the_ones_before_it() {
        let none = |_: usize| None;
        assert_eq!(with_names("", 1, none), (0, vec![]));
        assert_eq!(with_names(" alias , ", 1, none), (1, vec![]));
        assert_eq!(with_names("ALIAS", 1, none).0, 1);
        let (taken, refused) = with_names("alias,writes", 1, none);
        assert_eq!(taken, 1);
        assert_eq!(refused, ["writes: not in this build"]);
        let (taken, refused) = with_names("writes", 0b11, none);
        assert_eq!(taken, 0);
        assert_eq!(refused, ["writes: it needs alias first"]);
        assert_eq!(with_names("writes,alias", 0b11, none), (0b11, vec![]));
        let (taken, refused) = with_names("alias,copies", 0b111, none);
        assert_eq!(taken, 1);
        assert_eq!(refused, ["copies: it needs alias,writes first"]);
        let (taken, refused) = with_names("alias,bogus", 1, none);
        assert_eq!(taken, 1);
        assert!(refused[0].starts_with("bogus: not a name"), "{refused:?}");
        let (taken, refused) = with_names("alias,writes", 0b11, |i| (i == 0).then_some("the heap worker"));
        assert_eq!(taken, 0);
        assert_eq!(refused, ["alias: the heap worker", "writes: it needs alias first"]);
        // E2b's `uploads` needs `alias` only, wherever it is in the list.
        let built = 0b100_0011;
        assert_eq!(with_names("alias,uploads", built, none), (0b100_0001, vec![]));
        assert_eq!(with_names("uploads,writes,alias", built, none), (0b100_0011, vec![]));
        let (taken, refused) = with_names("uploads", built, none);
        assert_eq!(taken, 0);
        assert_eq!(refused, ["uploads: it needs alias first"]);
        let (taken, refused) = with_names("alias,uploads", 0b11, none);
        assert_eq!(taken, 1);
        assert_eq!(refused, ["uploads: not in this build"]);
        // E2c's `uploads2` needs `alias` only, and not with `uploads`.
        let built = 0b1100_0011;
        assert_eq!(with_names("alias,writes,uploads2", built, none), (0b1000_0011, vec![]));
        assert_eq!(with_names("uploads2,alias", built, none), (0b1000_0001, vec![]));
        let (taken, refused) = with_names("uploads2", built, none);
        assert_eq!(taken, 0);
        assert_eq!(refused, ["uploads2: it needs alias first"]);
        let (taken, refused) = with_names("alias,uploads2,uploads", built, none);
        assert_eq!(taken, 0b100_0001, "the first of the two rules kept");
        assert_eq!(refused, ["uploads2: it does not go with uploads"]);
        let (taken, refused) = with_names("alias,uploads2", 0b100_0011, none);
        assert_eq!(taken, 1);
        assert_eq!(refused, ["uploads2: not in this build"]);
    }






    /// The tests of E1's table, one at a time (a take takes what all counted).
    static THREADS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn threads_alone() -> std::sync::MutexGuard<'static, ()> {
        THREADS.lock().unwrap_or_else(|e| e.into_inner())
    }






}
