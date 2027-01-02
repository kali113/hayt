//! mac: `HAYT_CENSUS_FAST=1` (`crate::mac_switches::census_fast`, off by
//! default): a view heap's census (`crate::bindless::Viewed`) held under its
//! lock for less time and taken less often.
//!
//! The census lock was the largest serial resource of a frame at the prison
//! cell (`notes/profile-first-run.md`: per frame 1,025 waits for 243.9 ms by
//! The title's threads, 1,405 for 117.5 ms by heap syncs). Two users held or
//! took it most:
//!
//! 1. The ranges a heap's unordered views write (`bindless::widened_writes`)
//!    were found by walking every range of the census (130,000 to 150,000
//!    in the world, five in six of them not unordered) under the lock, once
//!    for every heap-writing draw of a list at its next barrier. Here the
//!    census keeps its unordered ranges apart ([`Unordered`], changed
//!    exactly where its ranges come and go) and the last answer
//!    ([`Fast::kept`]), valid while the census's unordered ranges stay as
//!    they were: a generation counted up under the lock at each change of
//!    them ([`Fast::changed`]). A query whose generation is the kept
//!    answer's does not take the census lock at all.
//! 2. A heap sync entered every slot it made under the census lock, one
//!    lock a slot (25,000 to 35,000 a frame). Here the slots of a pass made
//!    the quick way are entered [`BATCH`] at a time
//!    (`bindless::Batch`). A slot's lock is then let go before its census
//!    entry is in, so another thread can make the slot again in between;
//!    every census update therefore carries a ticket drawn where the slot
//!    was made ([`Fast::ticket`], under the slot's lock), and an update older
//!    than the one a slot's entry is from is dropped ([`Tickets::newer`]).
//!    The census so ends with what the slot was made from last, as it did
//!    when the update went in under the slot's lock. With
//!    `HAYT_CENSUS_BATCH=1` a pass also holds the updates of the slots
//!    `mirror` and `make_null` make in it ([`Hold`]).
//!
//! Plain std, outside the Windows-only census, so that the tests run on any
//! host.

#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::BTreeMap;
use std::sync::atomic::{
    AtomicU64,
    Ordering::{ Relaxed, Release}};
use std::sync::{Arc, Mutex};

/// A range key as the census has them: copy, start, end, unordered access.
pub(crate) type Range = (usize, u64, u64, bool);

/// A range unordered views write: the copy, the title address, the bytes
/// (what `bindless::widened_writes` gives).
pub(crate) type Write<S> = (Arc<S>, usize, usize);

/// Census updates of a heap sync pass entered under one hold of the lock.
/// A pass is up to 2,048 slots; a hold of this many keeps the title's
/// threads waiting for it some tens of microseconds at most.
pub(crate) const BATCH: usize = 256;

/// The census's unordered ranges alone, with their copies, kept under the
/// census lock where its range counts change (`bindless::Inner::count`).
pub(crate) struct Unordered<S> {
    ranges: BTreeMap<Range, Arc<S>>,
}

impl<S> Unordered<S> {
    pub(crate) fn new() -> Self {
        Unordered { ranges: BTreeMap::new() }
    }

    /// Unordered range `key` of `copy` is viewed now (it was not).
    pub(crate) fn came(&mut self, key: Range, copy: &Arc<S>) {
        self.ranges.insert(key, copy.clone());
    }

    /// Unordered range `key` is viewed by no slot any more.
    pub(crate) fn went(&mut self, key: &Range) {
        self.ranges.remove(key);
    }


    #[cfg(test)]
    fn len(&self) -> usize {
        self.ranges.len()
    }
}

/// The parts of a census outside its lock.
pub(crate) struct Fast<S> {
    /// Counted up, under the census lock, at every change of the census's
    /// unordered ranges ([`Unordered`]).
    generation: AtomicU64,
    /// The last answer of [`Fast::answer`] and the generation it is of;
    /// none since the last change.
    kept: Mutex<Option<(u64, Arc<[Write<S>]>)>>,
    /// The last ticket drawn ([`Fast::ticket`]).
    tickets: AtomicU64,
}

impl<S> Default for Fast<S> {
    fn default() -> Self {
        Fast { generation: AtomicU64::new(0), kept: Mutex::new(None), tickets: AtomicU64::new(0) }
    }
}

impl<S> Fast<S> {
    /// Under the census lock: its unordered ranges changed. Every change of
    /// them must be told before the lock is let go, or [`Fast::kept`] goes
    /// on answering what they were. The kept answer goes with it, so that
    /// it holds no copy the census let go of (a copy no slot views any more
    /// is given back when its last holder goes, `crate::shadow`).
    pub(crate) fn changed(&self) {
        self.generation.fetch_add(1, Release);
        *self.kept.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }



    /// A ticket for a census update of a slot, drawn under the slot's lock
    /// where the slot is made: of two makings of a slot, the later one has
    /// the larger ticket (the slot's lock orders them, and every ticket is
    /// drawn from this one counter).
    pub(crate) fn ticket(&self) -> u64 {
        self.tickets.fetch_add(1, Relaxed) + 1
    }
}

/// Per slot, the ticket of the update its census entry is from (0: none
/// yet). Kept under the census lock.
#[derive(Default)]
pub(crate) struct Tickets(Vec<u64>);

impl Tickets {
    /// Whether an update of slot `index` with `ticket` is later than the one
    /// the slot's entry is from; if it is, it becomes the slot's. An update
    /// that is not is dropped by the caller: the slot was made again since,
    /// and that making's update is in or on its way.
    pub(crate) fn newer(&mut self, index: u32, ticket: u64) -> bool {
        let i = index as usize;
        if self.0.len() <= i {
            self.0.resize(i + 1, 0);
        }
        if ticket <= self.0[i] {
            return false;
        }
        self.0[i] = ticket;
        true
    }
}

/// mac: `HAYT_CENSUS_BATCH=1` (`crate::mac_switches::census_batch`, only
/// with `HAYT_CENSUS_FAST=1`): the census updates a thread holds for the
/// heap sync pass it is in (`bindless::Pass`), for one census (`owner`, its
/// address). `HostHeap::mirror` and `HostHeap::make_null` enter one update
/// a slot under the census lock (13.7 ms a frame of lock work at the cell,
/// `notes/profile-second-run.md` 2b row 2); in a pass they are held here and
/// entered [`BATCH`] at a time, and in full when the pass ends.
///
/// The rule that keeps readers right: **every update a pass holds is
/// entered before the pass returns.** The census's readers that must see
/// the pass (a submission's refreshes, uploads, `written` and slot
/// refreshes) run on the submitting thread after the heap sync has
/// returned, or under the submission lock that the sync's rounds ahead
/// hold; so they find every slot the pass made. Each update carries its
/// making's ticket ([`Fast::ticket`], drawn under the slot's lock), so one
/// held past a later making by another thread is dropped ([`Tickets`]).
pub(crate) struct Hold<U> {
    owner: usize,
    updates: Vec<U>,
}

impl<U> Hold<U> {
    pub(crate) fn new(owner: usize) -> Self {
        Hold { owner, updates: Vec::new() }
    }

    /// Holds `update` if it is for this hold's census; gives it back if not.
    pub(crate) fn hold(&mut self, owner: usize, update: U) -> Result<(), U> {
        if owner != self.owner {
            return Err(update);
        }
        self.updates.push(update);
        HELD[0].fetch_add(1, Relaxed);
        Ok(())
    }

    /// Whether this hold is for census `owner`.
    pub(crate) fn is_for(&self, owner: usize) -> bool {
        owner == self.owner
    }

    /// The updates to enter now: all of them (`all`, the pass ends), or a
    /// batch's once there are [`BATCH`]; none otherwise.
    pub(crate) fn take(&mut self, all: bool) -> Vec<U> {
        if self.updates.is_empty() || (!all && self.updates.len() < BATCH) {
            return Vec::new();
        }
        std::mem::take(&mut self.updates)
    }
}

/// Since the last frame line: census updates held by passes, census lock
/// takes that entered them, and updates that went in at once while a pass
/// held (texture views, `bindless::Viewed::set_seen`).
static HELD: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `n` held updates were entered under one take of the census lock.
pub(crate) fn entered(n: usize) {
    if n > 0 {
        HELD[1].fetch_add(1, Relaxed);
    }
}

/// An update went in at once while the thread's pass held others.
pub(crate) fn at_once() {
    HELD[2].fetch_add(1, Relaxed);
}



#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::sync::atomic::Ordering::Acquire;
    use super::*;
    use std::collections::HashMap;

    /// A host copy, as far as the census cares.
    #[derive(Debug)]
    struct Copy(#[allow(dead_code)] u32);

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// A census as `bindless::Inner` counts it, with the fast parts: the
    /// slots, how many slots view each range (and its copy), the unordered
    /// ranges apart, the tickets.
    struct Census {
        slots: HashMap<u32, (Range, Arc<Copy>)>,
        counts: HashMap<Range, (u32, Arc<Copy>)>,
        unordered: Unordered<Copy>,
        tickets: Tickets,
        /// Whether a change of the unordered ranges is told (false: the
        /// negative control of the tests below).
        tell: bool,
    }

    impl Census {
        fn new() -> Self {
            Census {
                slots: HashMap::new(),
                counts: HashMap::new(),
                unordered: Unordered::new(),
                tickets: Tickets::default(),
                tell: true,
            }
        }

        /// `bindless::Inner::count`: whether the unordered ranges changed.
        fn count(&mut self, key: Range, copy: &Arc<Copy>, add: bool) -> bool {
            let e = self.counts.entry(key).or_insert_with(|| (0, copy.clone()));
            let was = e.0;
            e.0 = if add { e.0 + 1 } else { e.0.saturating_sub(1) };
            let now = e.0;
            if now == 0 {
                self.counts.remove(&key);
            }
            if (was == 0) != (now == 0) && key.3 {
                if now > 0 {
                    self.unordered.came(key, copy);
                } else {
                    self.unordered.went(&key);
                }
                return true;
            }
            false
        }

        /// `bindless::Viewed::set_seen` (with the switch, ticket `ticket`).
        fn set(&mut self, fast: &Fast<Copy>, index: u32, ticket: u64, seen: Option<(Range, Arc<Copy>)>) {
            if !self.tickets.newer(index, ticket) {
                return;
            }
            let mut changed = false;
            if let Some((key, copy)) = self.slots.remove(&index) {
                changed |= self.count(key, &copy, false);
            }
            if let Some((key, copy)) = seen {
                changed |= self.count(key, &copy, true);
                self.slots.insert(index, (key, copy));
            }
            if changed && self.tell {
                fast.changed();
            }
        }

        /// The old walk of every range (`bindless::widened_writes`), sorted.
        fn walked(&self) -> Vec<(usize, usize, usize)> {
            let mut w: Vec<_> = self
                .counts
                .iter()
                .filter(|((_, address, end, uav), _)| *uav && address < end)
                .map(|((_, address, end, _), (_, copy))| (Arc::as_ptr(copy) as usize, *address as usize, (end - address) as usize))
                .collect();
            w.sort_unstable();
            w
        }
    }

    /// An answer as (copy, start, bytes), sorted.
    fn plain(writes: &[Write<Copy>]) -> Vec<(usize, usize, usize)> {
        let mut w: Vec<_> = writes.iter().map(|(c, a, l)| (Arc::as_ptr(c) as usize, *a, *l)).collect();
        w.sort_unstable();
        w
    }








    /// Census updates entered late (a pass's batch) and at once (the title's
    /// threads), in an order of makings the slot locks give: each slot ends
    /// with what its last making entered, and without the tickets it would
    /// not (the order of this test has late updates entered after a later
    /// making's).
    #[test]
    fn late_updates_older_than_a_slots_last_making_are_dropped() {
        let copy = Arc::new(Copy(0));
        let pc = Arc::as_ptr(&copy) as usize;
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        for with_tickets in [true, false] {
            let fast = Fast::default();
            let mut census = Census::new();
            // The last making of each slot, in the order of the makings.
            let mut last: HashMap<u32, Option<Range>> = HashMap::new();
            let mut batch: Vec<(u32, u64, Option<(Range, Arc<Copy>)>)> = Vec::new();
            let mut late_after_newer = 0;
            // Without tickets every update wins as it is entered: each gets
            // a ticket of its own at entry.
            let mut entered = 0u64;
            for step in 0..40_000u64 {
                let slot = (rng.next() % 64) as u32;
                let seen = (rng.next() % 5 != 0).then(|| {
                    let start = (rng.next() % 32) * 16;
                    ((pc, start, start + 16, rng.next() % 4 == 0), copy.clone())
                });
                last.insert(slot, seen.as_ref().map(|s| s.0));
                // The making draws its ticket (under the slot's lock).
                let ticket = fast.ticket();
                if rng.next() % 2 == 0 {
                    batch.push((slot, ticket, seen));
                } else {
                    if batch.iter().any(|(s, ..)| *s == slot) {
                        late_after_newer += 1;
                    }
                    entered += 1;
                    census.set(&fast, slot, if with_tickets { ticket } else { entered }, seen);
                }
                if rng.next() % 16 == 0 || step == 39_999 {
                    for (slot, ticket, seen) in batch.drain(..) {
                        entered += 1;
                        census.set(&fast, slot, if with_tickets { ticket } else { entered }, seen);
                    }
                }
            }
            let ends: HashMap<u32, Option<Range>> =
                last.keys().map(|&s| (s, census.slots.get(&s).map(|(k, _)| *k))).collect();
            assert!(late_after_newer > 100, "late updates entered after a later making's: {late_after_newer}");
            assert_eq!(ends == last, with_tickets, "with tickets each slot ends with its last making");
            if with_tickets {
                // And the counts and unordered ranges are those of the slots.
                let mut model = Census::new();
                for (&slot, key) in &last {
                    let ticket = fast.ticket();
                    model.set(&fast, slot, ticket, key.map(|k| (k, copy.clone())));
                }
                assert_eq!(census.walked(), model.walked());
                let mut counts: Vec<_> = census.counts.iter().map(|(k, (n, _))| (*k, *n)).collect();
                let mut want: Vec<_> = model.counts.iter().map(|(k, (n, _))| (*k, *n)).collect();
                counts.sort_unstable();
                want.sort_unstable();
                assert_eq!(counts, want);
            }
        }
    }

    /// The same with threads: a "sync" making slots and entering them in
    /// batches, a "title thread" making the same slots and entering each at
    /// once, each making under the slot's own lock. Afterwards every slot's
    /// census entry is what the slot was made from last.
    #[test]
    fn threads_making_the_same_slots_leave_the_census_with_the_slots() {
        const SLOTS: usize = 128;
        let fast = Fast::default();
        let census = Mutex::new(Census::new());
        let made: Vec<Mutex<u64>> = (0..SLOTS).map(|_| Mutex::new(0)).collect();
        let next = AtomicU64::new(1);
        let copy = Arc::new(Copy(0));
        let pc = Arc::as_ptr(&copy) as usize;
        let range = |v: u64| ((pc, 16 * (v % 997), 16 * (v % 997) + 16, v % 3 == 0), copy.clone());
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut batch = Vec::new();
                for round in 0..4_000usize {
                    let slot = (round * 7) % SLOTS;
                    {
                        let mut m = made[slot].lock().unwrap();
                        let v = next.fetch_add(1, Relaxed);
                        *m = v;
                        batch.push((slot as u32, fast.ticket(), Some(range(v))));
                    }
                    if batch.len() >= 16 {
                        let mut c = census.lock().unwrap();
                        for (slot, ticket, seen) in batch.drain(..) {
                            c.set(&fast, slot, ticket, seen);
                        }
                    }
                }
                let mut c = census.lock().unwrap();
                for (slot, ticket, seen) in batch.drain(..) {
                    c.set(&fast, slot, ticket, seen);
                }
            });
            s.spawn(|| {
                for round in 0..4_000usize {
                    let slot = (round * 5) % SLOTS;
                    let mut m = made[slot].lock().unwrap();
                    let v = next.fetch_add(1, Relaxed);
                    *m = v;
                    let ticket = fast.ticket();
                    census.lock().unwrap().set(&fast, slot as u32, ticket, Some(range(v)));
                }
            });
        });
        let c = census.lock().unwrap();
        for (slot, m) in made.iter().enumerate() {
            let v = *m.lock().unwrap();
            if v == 0 {
                continue;
            }
            assert_eq!(c.slots.get(&(slot as u32)).map(|(k, _)| *k), Some(range(v).0), "slot {slot}");
        }
    }

    /// A hold takes only its own census's updates, gives a batch once it
    /// has [`BATCH`], everything when asked for all, and nothing when empty.
    #[test]
    fn a_hold_keeps_its_own_censuses_updates_and_gives_them_by_batch() {
        let mut hold = Hold::new(1);
        assert!(hold.is_for(1) && !hold.is_for(2));
        assert_eq!(hold.hold(2, 7u32), Err(7), "another census's update goes back");
        assert!(hold.take(true).is_empty(), "nothing held");
        for k in 0..BATCH as u32 - 1 {
            assert_eq!(hold.hold(1, k), Ok(()));
        }
        assert!(hold.take(false).is_empty(), "one short of a batch");
        assert_eq!(hold.hold(1, 999), Ok(()));
        let batch = hold.take(false);
        assert_eq!(batch.len(), BATCH);
        assert_eq!(batch.last(), Some(&999), "in the order held");
        assert_eq!(hold.hold(1, 5), Ok(()));
        assert_eq!(hold.take(true), [5], "the rest when the pass ends");
        assert!(hold.take(true).is_empty());
    }

    /// An update as a pass holds it: slot, ticket, range and copy.
    type Held = (u32, u64, Option<(Range, Arc<Copy>)>);

    /// The pass rule (`Hold`): a "pass" thread makes slots and holds their
    /// census updates, entering a batch now and then, while a "title thread"
    /// makes the same slots and enters each at once, every making under the
    /// slot's lock. When the pass has returned, a reader ordered after it
    /// (here: after the join) finds each slot as its last making left it.
    /// The negative control: a pass that returns with updates still held
    /// leaves slots the reader misses (its last 200 makings come after all
    /// of the title thread's, so some held ones are the slots' last).
    fn pass_then_read(enter_at_end: bool) -> Result<usize, String> {
        const SLOTS: usize = 600;
        let fast = Fast::default();
        let census = Mutex::new(Census::new());
        let made: Vec<Mutex<Option<u64>>> = (0..SLOTS).map(|_| Mutex::new(None)).collect();
        let next = AtomicU64::new(1);
        let title_done = std::sync::atomic::AtomicBool::new(false);
        let copy = Arc::new(Copy(0));
        let pc = Arc::as_ptr(&copy) as usize;
        // A making's value: none (a cleared record, `make_null`) or a range.
        let range =
            |v: u64| (!v.is_multiple_of(5)).then(|| ((pc, 16 * (v % 499), 16 * (v % 499) + 16, v.is_multiple_of(3)), copy.clone()));
        let enter = |updates: Vec<Held>| {
            let mut c = census.lock().unwrap();
            for (slot, ticket, seen) in updates {
                c.set(&fast, slot, ticket, seen);
            }
        };
        let mut late = 0;
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut hold = Hold::new(1);
                for round in 0..3_000usize {
                    if round == 2_800 {
                        while !title_done.load(Acquire) {
                            std::thread::yield_now();
                        }
                    }
                    let slot = (round * 7) % SLOTS;
                    {
                        let mut m = made[slot].lock().unwrap();
                        let v = next.fetch_add(1, Relaxed);
                        *m = Some(v);
                        let held = hold.hold(1, (slot as u32, fast.ticket(), range(v)));
                        assert!(held.is_ok());
                    }
                    // With no slot lock held.
                    enter(hold.take(false));
                }
                if enter_at_end {
                    enter(hold.take(true));
                }
            });
            s.spawn(|| {
                for round in 0..3_000usize {
                    let slot = (round * 11) % SLOTS;
                    let mut m = made[slot].lock().unwrap();
                    let v = next.fetch_add(1, Relaxed);
                    *m = Some(v);
                    let ticket = fast.ticket();
                    census.lock().unwrap().set(&fast, slot as u32, ticket, range(v));
                }
                title_done.store(true, Release);
            });
        });
        let c = census.lock().unwrap();
        for (slot, m) in made.iter().enumerate() {
            let Some(v) = *m.lock().unwrap() else { continue };
            let want = range(v).map(|r| r.0);
            let got = c.slots.get(&(slot as u32)).map(|(k, _)| *k);
            if got != want {
                late += 1;
                if enter_at_end {
                    return Err(format!("slot {slot}: {got:?}, its last making {want:?}"));
                }
            }
        }
        Ok(late)
    }

    #[test]
    fn a_pass_that_returned_has_entered_every_slot_it_made() {
        assert_eq!(pass_then_read(true), Ok(0));
        let missed = pass_then_read(false).unwrap();
        assert!(missed > 0, "the negative control: updates still held are missed ({missed})");
    }



    #[test]
    fn tickets_grow_with_the_slots_and_keep_the_latest() {
        let mut t = Tickets::default();
        assert!(t.newer(10, 5));
        assert!(!t.newer(10, 5), "the same update twice");
        assert!(!t.newer(10, 4), "an older one");
        assert!(t.newer(10, 6));
        assert!(t.newer(3, 1), "slots below grown ones start empty");
        assert!(t.newer(100_000, 1));
    }
}
