//! mac: things kept by record that go with their own wrap of title memory (`crate::metal::memory`), and not
//! whenever any wrap does. Plain std, so its tests run everywhere.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

use std::cell::Cell;
use std::collections::{HashSet, VecDeque};
use std::hash::BuildHasher;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// The last wraps that went, the newest at the back, and a count that moves with each of them. An id is never
/// given twice.
pub(crate) struct GoneWraps {
    count: AtomicU64,
    ids: RwLock<VecDeque<u64>>,
}

/// Wraps [`GoneWraps`] names at most: who is further behind trusts nothing kept.
const GONE_KEPT: usize = 4096;

impl GoneWraps {
    pub(crate) const fn new() -> Self {
        Self { count: AtomicU64::new(1), ids: RwLock::new(VecDeque::new()) }
    }

    pub(crate) fn went(&self, wrap_ids: &[u64]) {
        if wrap_ids.is_empty() {
            return;
        }
        let mut ids = self.ids.write().unwrap_or_else(|e| e.into_inner());
        for &id in wrap_ids {
            if ids.len() == GONE_KEPT {
                ids.pop_front();
            }
            ids.push_back(id);
        }
        self.count.fetch_add(wrap_ids.len() as u64, Ordering::Release);
    }

    /// Every entry kept before now is void.
    pub(crate) fn all_went(&self) {
        let mut ids = self.ids.write().unwrap_or_else(|e| e.into_inner());
        ids.clear();
        self.count.fetch_add(1, Ordering::Release);
    }

    pub(crate) fn stamp(&self) -> u64 {
        self.count.load(Ordering::Acquire)
    }

    /// Hands `gone` the ids of the wraps that went since `stamp`; returns the stamp now, and false where they
    /// are not known (too many, or all did): then nothing older holds.
    fn since(&self, stamp: u64, mut gone: impl FnMut(u64)) -> (u64, bool) {
        let ids = self.ids.read().unwrap_or_else(|e| e.into_inner());
        // Read under the lock: it moves only under it.
        let now = self.count.load(Ordering::Acquire);
        let missed = now.wrapping_sub(stamp);
        if missed > ids.len() as u64 {
            return (now, false);
        }
        ids.iter().rev().take(missed as usize).for_each(|&id| gone(id));
        (now, true)
    }
}

/// What was made from a wrap.
pub(crate) trait OfWrap {
    fn wrap_id(&self) -> u64;
}

/// Two-way sets of a [`Shard`] (32,768 entries): a lookup is one probe, with no hash map walked.
const SETS: usize = 16384;
/// Wraps gone a [`Shard`] remembers before it drops their entries.
const REMEMBERED: usize = 1024;

#[inline(always)]
fn set_of(key: u64) -> usize {
    ((key ^ (key >> 29)).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SETS.trailing_zeros())) as usize
}

/// One thread's kept entries, two ways a set: the one looked up longer ago makes room.
pub(crate) struct Shard<V, S> {
    /// The [`GoneWraps::stamp`] the entries were last held against.
    stamp: u64,
    /// Whether any entry may be here.
    populated: bool,
    /// Apart from `vals`, so that a lookup that misses reads no entry (0: empty, never a key).
    keys: Box<[[u64; 2]]>,
    vals: Box<[[Option<V>; 2]]>,
    /// The way to replace next in each set.
    older: Box<[Cell<u8>]>,
    /// Wraps that went while entries of them may still be here.
    gone: HashSet<u64, S>,
}

impl<V: OfWrap, S: BuildHasher + Default> Shard<V, S> {
    pub(crate) fn new(stamp: u64) -> Self {
        Self {
            stamp,
            populated: false,
            keys: vec![[0; 2]; SETS].into_boxed_slice(),
            vals: std::iter::repeat_with(|| [None, None]).take(SETS).collect(),
            older: vec![Cell::new(0); SETS].into_boxed_slice(),
            gone: HashSet::default(),
        }
    }

    #[inline]
    pub(crate) fn stamp(&self) -> u64 {
        self.stamp
    }

    /// Learns which wraps went since the last call; false: it is not known, and every entry went.
    pub(crate) fn catch_up(&mut self, wraps: &GoneWraps) -> bool {
        let Self { stamp, gone, .. } = self;
        let (now, known) = wraps.since(*stamp, |id| {
            gone.insert(id);
        });
        *stamp = now;
        if !known {
            self.drop_where(|_| true);
        } else if self.gone.len() > REMEMBERED {
            let gone = std::mem::take(&mut self.gone);
            self.drop_where(|v| gone.contains(&v.wrap_id()));
            self.gone = gone;
            self.gone.clear();
        }
        known
    }

    /// Drops the entries `void` names, and with all of them the wraps remembered.
    fn drop_where(&mut self, void: impl Fn(&V) -> bool) {
        if self.populated {
            let mut left = false;
            for (keys, vals) in self.keys.iter_mut().zip(self.vals.iter_mut()) {
                for (key, val) in keys.iter_mut().zip(vals.iter_mut()) {
                    if val.as_ref().is_some_and(&void) {
                        (*key, *val) = (0, None);
                    }
                    left |= val.is_some();
                }
            }
            self.populated = left;
        }
        if !self.populated {
            self.gone.clear();
        }
    }

    /// The entry of `key` if its wrap did not go.
    #[inline(always)]
    pub(crate) fn get(&self, key: u64) -> Option<&V> {
        if key == 0 || !self.populated {
            return None;
        }
        let set = set_of(key);
        let keys = &self.keys[set];
        let way = if keys[0] == key {
            0
        } else if keys[1] == key {
            1
        } else {
            return None;
        };
        let v = self.vals[set][way].as_ref()?;
        if !self.gone.is_empty() && self.gone.contains(&v.wrap_id()) {
            return None;
        }
        self.older[set].set(1 - way as u8);
        Some(v)
    }

    #[inline]
    pub(crate) fn insert(&mut self, key: u64, v: V) {
        if key == 0 {
            return;
        }
        let set = set_of(key);
        let keys = &mut self.keys[set];
        // The key's own way first: a dropped entry leaves its way empty, before one that holds the key.
        let way = if keys[0] == key {
            0
        } else if keys[1] == key {
            1
        } else if keys[0] == 0 {
            0
        } else if keys[1] == 0 {
            1
        } else {
            usize::from(self.older[set].get() & 1)
        };
        keys[way] = key;
        self.vals[set][way] = Some(v);
        self.older[set].set(1 - way as u8);
        self.populated = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Of(u64, u64);

    impl OfWrap for Of {
        fn wrap_id(&self) -> u64 {
            self.0
        }
    }

    type Entries = Shard<Of, std::hash::RandomState>;

    fn look(s: &Entries, key: u64) -> Option<u64> {
        s.get(key).map(|v| v.1)
    }

    /// `n` keys of one set, ascending.
    fn colliding(n: usize) -> Vec<u64> {
        (1u64..).filter(|&k| set_of(k) == set_of(1)).take(n).collect()
    }

    #[test]
    fn wraps_that_went_are_told_until_too_many_did() {
        let log = GoneWraps::new();
        let since = |stamp: u64| {
            let mut ids = Vec::new();
            let (now, known) = log.since(stamp, |id| ids.push(id));
            (now, known, ids)
        };
        let (first, known, ids) = since(1);
        assert!(known && ids.is_empty());
        log.went(&[]);
        log.went(&[7, 8]);
        log.went(&[9]);
        assert_eq!(since(first), (first + 3, true, vec![9, 8, 7]));
        assert_eq!(since(first + 2), (first + 3, true, vec![9]));
        // Memory got another buffer: nothing from before holds, what is kept since does.
        log.all_went();
        assert!(!since(first + 3).1);
        let after = since(first + 3).0;
        log.went(&[10]);
        assert_eq!(since(after), (after + 1, true, vec![10]));
        assert!(!since(first + 3).1);
        log.went(&(0..GONE_KEPT as u64 + 1).collect::<Vec<_>>());
        assert!(!since(after + 1).1, "more went than are remembered");
        assert!(since(after + 2).1);
    }

    #[test]
    fn an_entry_goes_with_its_own_wrap_only() {
        let log = GoneWraps::new();
        let mut s = Entries::new(log.stamp());
        s.insert(1, Of(10, 100));
        s.insert(2, Of(20, 200));
        log.went(&[20, 30]);
        assert_ne!(s.stamp(), log.stamp());
        assert!(s.catch_up(&log));
        assert_eq!(s.stamp(), log.stamp());
        assert_eq!((look(&s, 1), look(&s, 2)), (Some(100), None));
        // The same record made again, from the wrap that came in the other's place.
        s.insert(2, Of(21, 201));
        assert_eq!(look(&s, 2), Some(201));
        log.all_went();
        assert!(!s.catch_up(&log));
        assert_eq!((look(&s, 1), look(&s, 2)), (None, None));
    }

    #[test]
    fn a_full_set_loses_the_entry_looked_up_longer_ago() {
        let mut s = Entries::new(1);
        let k = colliding(3);
        s.insert(k[0], Of(1, 10));
        s.insert(k[1], Of(1, 11));
        assert_eq!(look(&s, k[0]), Some(10));
        s.insert(k[2], Of(1, 12));
        assert_eq!((look(&s, k[0]), look(&s, k[1]), look(&s, k[2])), (Some(10), None, Some(12)));
        // The same key again takes its own way.
        s.insert(k[2], Of(1, 13));
        assert_eq!((look(&s, k[0]), look(&s, k[2])), (Some(10), Some(13)));
        s.insert(0, Of(1, 14));
        assert_eq!(look(&s, 0), None);
    }

    #[test]
    fn past_what_is_remembered_a_gone_wraps_entries_themselves_go() {
        let log = GoneWraps::new();
        let mut s = Entries::new(log.stamp());
        let k = colliding(2);
        s.insert(k[0], Of(1, 10));
        s.insert(k[1], Of(2, 11));
        log.went(&[1]);
        assert!(s.catch_up(&log));
        log.went(&(100..100 + REMEMBERED as u64).collect::<Vec<_>>());
        assert!(s.catch_up(&log));
        assert_eq!((s.gone.len(), look(&s, k[0]), look(&s, k[1])), (0, None, Some(11)));
        // The way left empty stands before the key's own: the key's is written, not a second one.
        s.insert(k[1], Of(3, 12));
        assert_eq!((s.keys[set_of(k[1])], look(&s, k[1])), ([0, k[1]], Some(12)));
    }
}
