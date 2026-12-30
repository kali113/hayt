//! mac: things kept by record that go with their own wrap of title memory (`crate::metal::memory`), and not
//! whenever any wrap does. Plain std, so its tests run everywhere.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

use std::collections::{HashMap, HashSet, VecDeque};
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

/// Entries a generation of a [`Shard`] holds: when `active` is full it becomes `prev`, and those in use move
/// back.
const GENERATION: usize = 16384;
/// Wraps gone a [`Shard`] remembers before it drops their entries.
const REMEMBERED: usize = 1024;

/// One thread's kept entries, in two generations.
pub(crate) struct Shard<V, S> {
    /// The [`GoneWraps::stamp`] the entries were last held against.
    stamp: u64,
    active: HashMap<u64, V, S>,
    prev: HashMap<u64, V, S>,
    /// Wraps that went while entries of them may still be here.
    gone: HashSet<u64, S>,
}

impl<V: OfWrap, S: BuildHasher + Default> Shard<V, S> {
    pub(crate) fn new(stamp: u64) -> Self {
        Self { stamp, active: HashMap::default(), prev: HashMap::default(), gone: HashSet::default() }
    }

    #[inline]
    pub(crate) fn stamp(&self) -> u64 {
        self.stamp
    }

    /// Learns which wraps went since the last call; false: it is not known, and every entry went.
    pub(crate) fn catch_up(&mut self, wraps: &GoneWraps) -> bool {
        let Self { stamp, active, prev, gone } = self;
        let (now, known) = wraps.since(*stamp, |id| {
            gone.insert(id);
        });
        *stamp = now;
        if !known {
            active.clear();
            prev.clear();
            gone.clear();
        } else if gone.len() > REMEMBERED {
            active.retain(|_, v| !gone.contains(&v.wrap_id()));
            prev.retain(|_, v| !gone.contains(&v.wrap_id()));
            gone.clear();
        }
        known
    }

    /// The entry of `key` if its wrap did not go, and whether it is of the older generation.
    #[inline]
    pub(crate) fn get(&self, key: &u64) -> Option<(&V, bool)> {
        let (v, from_prev) = match self.active.get(key) {
            Some(v) => (v, false),
            None if self.prev.is_empty() => return None,
            None => (self.prev.get(key)?, true),
        };
        (self.gone.is_empty() || !self.gone.contains(&v.wrap_id())).then_some((v, from_prev))
    }

    #[inline]
    pub(crate) fn insert(&mut self, key: u64, v: V) {
        if self.active.len() >= GENERATION {
            std::mem::swap(&mut self.active, &mut self.prev);
            self.active.clear();
        }
        self.active.insert(key, v);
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

    fn look(s: &Entries, key: u64) -> Option<(u64, bool)> {
        s.get(&key).map(|(v, from_prev)| (v.1, from_prev))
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
        assert_eq!((look(&s, 1), look(&s, 2)), (Some((100, false)), None));
        // The same record made again, from the wrap that came in the other's place.
        s.insert(2, Of(21, 201));
        assert_eq!(look(&s, 2), Some((201, false)));
        log.all_went();
        assert!(!s.catch_up(&log));
        assert_eq!((look(&s, 1), look(&s, 2)), (None, None));
    }

    #[test]
    fn a_full_generation_becomes_the_older_one_and_both_lose_a_gone_wraps_entries() {
        let log = GoneWraps::new();
        let mut s = Entries::new(log.stamp());
        let newest = GENERATION as u64 + 1;
        for key in 1..=newest {
            s.insert(key, Of(key % 2, key));
        }
        assert_eq!((s.active.len(), s.prev.len()), (1, GENERATION));
        assert_eq!((look(&s, 1), look(&s, newest)), (Some((1, true)), Some((newest, false))));
        log.went(&[1]);
        assert!(s.catch_up(&log));
        assert_eq!((look(&s, 1), look(&s, newest), look(&s, 2)), (None, None, Some((2, true))));
        // Past what it remembers, the entries themselves go.
        log.went(&(100..100 + REMEMBERED as u64).collect::<Vec<_>>());
        assert!(s.catch_up(&log));
        assert_eq!((s.active.len(), s.prev.len(), s.gone.len()), (0, GENERATION / 2, 0));
        assert_eq!(look(&s, 2), Some((2, true)));
    }
}
