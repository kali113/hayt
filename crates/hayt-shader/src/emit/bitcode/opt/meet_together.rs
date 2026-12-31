//! Opt-in (`HAYT_MEET_TOGETHER=1`, `emit::Options::meet_together`): coalesce
//! consecutive independent thread-group hand-overs within the same block onto
//! a single group barrier.
//!
//! When two wave-half hand-overs in one block use disjoint threadgroup arrays
//! and the second's stores depend only on pure or wave operations between the
//! barriers (with no intervening side effects or loads), both sets of stores
//! are hoisted before the first barrier so the group synchronizes once.
//! Runs at the end of [`super::MEET`].

use std::collections::{HashMap, HashSet};

use super::super::{Meeting, Module, Op, V, for_each_operand};
use super::{Effect, successors};

impl Module {
    /// Merges adjacent independent hand-overs in each reachable block; returns
    /// the number of barriers eliminated.
    pub(super) fn meet_together(&mut self) -> usize {
        if self.meetings.len() < 2 || self.blocks.is_empty() {
            return 0;
        }
        let reached = self.reached();
        let effects = self.effects();
        let candidate = |m: &Meeting| {
            matches!(m.barriers.len(), 1 | 2) && !m.stores.is_empty() && !m.loads.is_empty()
        };
        // A coalesced hand-over keeps the first barrier of its predecessor.
        // No rewrite can make a block gain a candidate first barrier.
        let first_barriers: HashSet<u32> = self
            .meetings
            .iter()
            .filter(|m| candidate(m))
            .map(|m| m.barriers[0])
            .collect();
        let mut gone = 0;
        for b in (0..self.blocks.len()).filter(|&b| reached[b]) {
            let firsts = self.blocks[b].body.iter().filter(|i| first_barriers.contains(i));
            if firsts.take(2).count() < 2 {
                continue;
            }
            let mut from = 0;
            loop {
                let at: HashMap<u32, usize> = self.blocks[b]
                    .body
                    .iter()
                    .enumerate()
                    .map(|(k, &i)| (i, k))
                    .collect();
                let mut here: Vec<(usize, usize)> = self
                    .meetings
                    .iter()
                    .enumerate()
                    .filter(|(_, x)| candidate(x))
                    .filter(|(_, x)| {
                        x.stores
                            .iter()
                            .chain(&x.barriers)
                            .chain(&x.loads)
                            .all(|i| at.contains_key(i))
                    })
                    .map(|(n, x)| (at[&x.barriers[0]], n))
                    .collect();
                here.sort_unstable();
                // A rejected pair leaves the body and meeting list intact.
                // Refresh positions and indices only after a successful rewrite.
                let Some(merged) = here.windows(2).enumerate().skip(from).find_map(|(at_pair, pair)| {
                    self.one_wait(b, &at, pair[0].1, pair[1].1, &effects).then_some(at_pair)
                }) else {
                    break;
                };
                from = merged;
                gone += 1;
            }
        }
        gone
    }

    /// Combines hand-over `y` into the preceding hand-over `x` in block `b` when safe.
    fn one_wait(
        &mut self,
        b: usize,
        at: &HashMap<u32, usize>,
        x: usize,
        y: usize,
        effects: &[Effect],
    ) -> bool {
        let (one, two) = (self.meetings[x].clone(), self.meetings[y].clone());
        let body = self.blocks[b].body.clone();
        let (wait, second) = (at[&one.barriers[0]], at[&two.barriers[0]]);
        let in_order = |m: &Meeting| {
            let w = at[&m.barriers[0]];
            let last = m.barriers.get(1).map_or(usize::MAX, |i| at[i]);
            m.stores.iter().all(|i| at[i] < w) && m.loads.iter().all(|i| w < at[i] && at[i] < last)
        };
        let (Some(ours), Some(theirs)) = (self.slots_of(&one), self.slots_of(&two)) else {
            return false;
        };
        if wait >= second
            || !in_order(&one)
            || !in_order(&two)
            || two.stores.iter().any(|i| at[i] < wait)
            || one
                .loads
                .iter()
                .chain(one.barriers.get(1))
                .any(|i| at[i] > second)
            || !ours.is_disjoint(&theirs)
            || !one
                .barriers
                .iter()
                .chain(&two.barriers)
                .all(|&i| self.waits(i))
        {
            return false;
        }
        let part: HashSet<u32> = one
            .stores
            .iter()
            .chain(&one.barriers)
            .chain(&one.loads)
            .chain(&two.stores)
            .copied()
            .collect();
        for &i in &body[wait + 1..second] {
            if !part.contains(&i)
                && (self.has_effect(effects, i)
                    || matches!(self.insts[i as usize].op, Op::Load(_)))
            {
                return false;
            }
        }
        // Gather the pure/lane-only dependency slice of the second hand-over's stores.
        let mut moves: HashSet<u32> = two.stores.iter().copied().collect();
        let mut work = two.stores.clone();
        while let Some(i) = work.pop() {
            let mut fine = true;
            for_each_operand(&self.insts[i as usize].op, |v| {
                let V::Inst(j) = v else { return };
                if at.get(&j).is_some_and(|&k| k > wait) && moves.insert(j) {
                    fine &= !part.contains(&j)
                        && matches!(self.class(effects, j), Effect::Pure | Effect::Lanes)
                        && !matches!(self.insts[j as usize].op, Op::Load(_));
                    work.push(j);
                }
            });
            if !fine {
                return false;
            }
        }
        let last = two.barriers.get(1).or(one.barriers.get(1)).copied();
        let after = two.loads.iter().map(|i| at[i]).max().expect("a load");
        let after = two.barriers.get(1).map_or(after, |i| at[i]);
        let out: HashSet<u32> = [Some(two.barriers[0]), one.barriers.get(1).copied(), last]
            .into_iter()
            .flatten()
            .collect();
        let mut new: Vec<u32> = Vec::with_capacity(body.len());
        new.extend(&body[..wait]);
        new.extend(body[wait..].iter().filter(|i| moves.contains(i)));
        for (k, &i) in body.iter().enumerate().skip(wait) {
            if !moves.contains(&i) && !out.contains(&i) {
                new.push(i);
            }
            if k == after {
                new.extend(last);
            }
        }
        self.blocks[b].body = new;
        if self.overtakes(b, &one, &ours) || self.overtakes(b, &two, &theirs) {
            self.blocks[b].body = body;
            return false;
        }
        let mut both = one;
        both.stores.extend(two.stores);
        both.loads.extend(two.loads);
        both.barriers.truncate(1);
        both.barriers.extend(last);
        (both.skip, both.first) = (None, None);
        self.meetings[x] = both;
        self.meetings.remove(y);
        true
    }

    fn slots_of(&self, m: &Meeting) -> Option<HashSet<V>> {
        m.stores
            .iter()
            .chain(&m.loads)
            .map(|&i| self.array_of(i))
            .collect()
    }

    fn array_of(&self, i: u32) -> Option<V> {
        let (Op::Store(p, _) | Op::Load(p)) = self.insts[i as usize].op else {
            return None;
        };
        match p {
            V::Inst(p) => match self.insts[p as usize].op {
                Op::Gep(_, base @ V::Global(_), _) => Some(base),
                _ => None,
            },
            V::Global(_) => Some(p),
            _ => None,
        }
    }

    /// Returns true if a load from `arrays` can reach a store to them without a barrier.
    fn overtakes(&self, b: usize, m: &Meeting, arrays: &HashSet<V>) -> bool {
        let reached = self.reached();
        let uses = |i: u32| self.array_of(i).is_none_or(|a| arrays.contains(&a));
        let is_store = |i: u32| {
            matches!(
                self.insts[i as usize].op,
                Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..)
            )
        };
        let ahead = |from: usize, k: usize, counts: &dyn Fn(u32) -> bool| -> bool {
            let run = |body: &[u32]| {
                body.iter().find_map(|&i| {
                    if self.waits(i) {
                        Some(false)
                    } else {
                        counts(i).then_some(true)
                    }
                })
            };
            if let Some(found) = run(&self.blocks[from].body[k + 1..]) {
                return found;
            }
            let mut seen = HashSet::new();
            let mut work: Vec<usize> = successors(self.blocks[from].term).to_vec();
            while let Some(x) = work.pop() {
                if seen.insert(x) {
                    match run(&self.blocks[x].body) {
                        Some(true) => return true,
                        Some(false) => {}
                        None => work.extend_from_slice(&successors(self.blocks[x].term)),
                    }
                }
            }
            false
        };
        for (c, blk) in self.blocks.iter().enumerate().filter(|(c, _)| reached[*c]) {
            for (k, &i) in blk.body.iter().enumerate() {
                let load = matches!(self.insts[i as usize].op, Op::Load(_)) && uses(i);
                if load
                    && (ahead(c, k, &|s| m.stores.contains(&s))
                        || (c == b
                            && m.loads.contains(&i)
                            && ahead(c, k, &|s| is_store(s) && uses(s))))
                {
                    return true;
                }
            }
        }
        false
    }
}
