//! Lane writes in a branch, to a lane that went round it.
//!
//! `v_writelane_b32 v, s, K` writes lane `K` of `v` whatever EXEC is. In the
//! per-lane form a lane outside an `if` goes round its code, so where that
//! code holds such a write lane `K` may not be there to take it: it reads its
//! old register after the `if`, and the console's compiler wrote it.
//!
//! Here the lanes that ran the write keep what they wrote beside the register
//! (whether a write to `K` was run, and the value, as SSA values through the
//! region), and where the region's way out meets the lanes that went round
//! it, lane `K` takes the value if any lane ran the write:
//!
//! ```text
//! ran   = WaveActiveBitOr(ran here)
//! value = WaveActiveBitOr(ran here ? value : 0)
//! v     = went round && this lane is K && ran ? value : v
//! ```
//!
//! The value is a scalar of the console's wave, so every lane that ran the
//! last write holds the same one and the OR of them is that value. A lane
//! that ran the region has done to its register what the console did, and is
//! left alone. Of two writes on the way, one in an `if` of the region, the
//! later counts: where that inner `if` ends, its value replaces the earlier
//! one in every lane that is there. `if`s in `if`s hand it on outwards, each
//! to the lanes that wait at its own end; an `else` is a region of its own,
//! whose lanes wait at the end of the first part (the console's code goes
//! through both).
//!
//! In halves (wave64 on 32-lane host waves) the two host waves pass each
//! other both dwords where the region ends, if the group can meet there
//! ([`Lower::exchange_halves_in`]); else the register is refused, as other
//! reads across the halves are.
//!
//! Only where lane `K` can read the register again in the lanes that went
//! round ([`Lower::lane_read_after`]). The stack of a BVH walk and spilled
//! SGPRs live in lanes nothing reads as a vector, so they cost nothing.

use super::*;
use crate::resource::lane_of;

/// Why a program is refused whose lane writes [`Lower::lane_regions`] cannot
/// follow to every lane they write.
pub(super) const MISSED: Why = "a lane write some lanes of the wave leave before";

/// A VGPR and the console lane written.
type Key = (u8, u32);

/// An `if` with lane writes in it: a branch some lanes take round `inside`.
pub(super) struct Region {
    /// The block where its way out meets the lanes that went round it.
    at: usize,
    /// The edge of `at`, by predecessor, that they come along.
    round: usize,
    inside: Vec<bool>,
    size: usize,
    keys: Vec<Key>,
}

/// What each kept write is in the lane: whether one was run, and the value.
type Kept = (V, V);

#[derive(Default)]
pub(super) struct State {
    now: Map<(usize, Key), Kept>,
    /// The same at the end of each IR block.
    end: Map<(usize, usize, Key), Kept>,
    /// Phis to fill, with the one for "went round" at a region's end.
    phis: Vec<(Kept, Option<V>, usize, usize, Key)>,
}

/// The constant lane `inst` writes of a VGPR.
fn lane_write(inst: &Inst) -> Option<(u8, Option<u32>)> {
    let Fields::Valu(w) = &inst.fields else { return None };
    match (inst.name(), w.dst) {
        ("v_writelane_b32", Some(Operand::Vector { reg, .. })) => Some((reg, w.src.get(1).and_then(|&l| lane_of(l)))),
        _ => None,
    }
}

impl Lower<'_> {
    /// Whether the lanes of a wave may part at the end of block `b`.
    fn parts(&self, b: usize) -> bool {
        matches!(self.x.st.exits[b], LaneExit::Branch { when, taken, not_taken } if taken != not_taken
            && !self.x.st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_))))
    }

    /// The code between a branch at `q` and `at`, which its other way leads
    /// to: one way in, and no way out but `at`.
    fn round_region(&self, q: usize, at: usize, next: usize) -> Option<Vec<bool>> {
        let blocks = &self.x.p.blocks;
        let mut inside = vec![false; blocks.len()];
        let mut stack = vec![next];
        while let Some(b) = stack.pop() {
            if b == at || inside[b] {
                continue;
            }
            if b == q || matches!(blocks[b].exit, Exit::End | Exit::Indirect) {
                return None;
            }
            inside[b] = true;
            stack.extend(blocks[b].exit.successors());
        }
        let alone = (0..blocks.len())
            .filter(|&b| inside[b])
            .all(|b| blocks[b].preds.iter().all(|&p| p == q || inside[p] || self.block[p].is_none()));
        (self.rpo[q] < self.rpo[at] && alone).then_some(inside)
    }

    /// Whether lane `lane` can read VGPR `reg` as it is on entry to block
    /// `b` from its `n`th predecessor: as a vector operand, a part a write
    /// keeps, or a lane read of that lane.
    fn lane_read_after(&self, b: usize, n: usize, reg: u8, lane: u32) -> bool {
        let p = self.x.p;
        let mut seen = vec![false; p.blocks.len()];
        let mut stack = vec![b];
        let mut read = false;
        'blocks: while let Some(b) = stack.pop() {
            if std::mem::replace(&mut seen[b], true) {
                continue;
            }
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                let writes = inst.write(Reg::V(reg)).is_some();
                if !writes && inst.read(Reg::V(reg)).is_none() {
                    continue;
                }
                match (lane_write(inst), inst.name()) {
                    (Some((_, Some(k))), _) if k == lane => continue 'blocks,
                    (Some(_), _) => continue,
                    (_, "v_readlane_b32") => {
                        let Fields::Valu(v) = &inst.fields else { continue };
                        let spilled = inst.writes.first().is_some_and(|w| self.x.st.restored.contains_key(&w.1));
                        let other = v.src.get(1).and_then(|&l| lane_of(l)).is_some_and(|k| k != lane);
                        read |= !spilled && !other;
                    }
                    _ => {
                        let kept = writes && super::super::walk::keeps_some_of_destination(inst);
                        let named = crate::ir::walk::operand_vgprs(inst, p.wave64).is_none_or(|v| v.contains(&reg));
                        read |= kept || named;
                    }
                }
                if read {
                    break 'blocks;
                }
                if writes && self.x.st.guards[b][i].is_none() {
                    continue 'blocks;
                }
            }
            stack.extend(p.blocks[b].exit.successors());
        }
        read && !self.dead_on_edge(b, n, Reg::V(reg), 4)
    }

    /// The regions of this program that hand a lane write on, or the write
    /// (by its offset) that a lane may miss in a way this does not follow.
    pub(super) fn lane_regions(&self) -> Result<Vec<Region>, usize> {
        let blocks = &self.x.p.blocks;
        let here = |b: usize| self.block[b].is_some();
        let writes: Vec<(usize, u8, Option<u32>, usize)> = (0..blocks.len())
            .filter(|&b| here(b) && self.x.st.reach[b] != Bool::TRUE)
            .flat_map(|b| blocks[b].insts.iter().map(move |i| (b, i)))
            .filter_map(|(b, i)| lane_write(i).map(|(reg, lane)| (b, reg, lane, i.machine.offset)))
            .collect();
        let mut regions: Vec<Region> = Vec::new();
        let mut needed: Vec<(usize, Key)> = Vec::new();
        for &(at, reg, lane, offset) in &writes {
            // The branches that decide whether a lane comes to the write.
            let mut decided = vec![at];
            let mut n = 0;
            while n < decided.len() {
                let x = decided[n];
                n += 1;
                // Blocks with a way to an end of the program without `x`.
                let mut avoids = vec![false; blocks.len()];
                let mut stack: Vec<usize> = (0..blocks.len()).filter(|&b| here(b) && b != x && matches!(blocks[b].exit, Exit::End | Exit::Indirect)).collect();
                while let Some(b) = stack.pop() {
                    if !std::mem::replace(&mut avoids[b], true) {
                        stack.extend(blocks[b].preds.iter().copied().filter(|&q| q != x && here(q)));
                    }
                }
                for q in (0..blocks.len()).filter(|&q| here(q)) {
                    let Exit::Branch { taken, not_taken } = blocks[q].exit else { continue };
                    for (to, other) in [(taken, not_taken), (not_taken, taken)] {
                        if to == other || avoids[to] && to != x || to != x && !self.reaches(to, x) || other == x || !avoids[other] {
                            continue;
                        }
                        if !decided.contains(&q) {
                            decided.push(q);
                        }
                        if !self.parts(q) {
                            continue;
                        }
                        let round = blocks[other].preds.iter().position(|&p| p == q).expect("an edge");
                        let read = |k| self.lane_read_after(other, round, reg, k);
                        let region = self.round_region(q, other, to).filter(|r| r[at]);
                        match (region, lane) {
                            (Some(inside), Some(k)) => {
                                let id = regions.iter().position(|r| r.at == other && r.round == round).unwrap_or_else(|| {
                                    let size = inside.iter().filter(|i| **i).count();
                                    regions.push(Region { at: other, round, inside, size, keys: Vec::new() });
                                    regions.len() - 1
                                });
                                if !regions[id].keys.contains(&(reg, k)) {
                                    regions[id].keys.push((reg, k));
                                }
                                if !needed.contains(&(id, (reg, k))) && read(k) {
                                    needed.push((id, (reg, k)));
                                }
                            }
                            (_, Some(k)) if read(k) => return Err(offset),
                            (_, None) if (0..self.wave()).any(read) => return Err(offset),
                            _ => {}
                        }
                    }
                }
            }
        }
        // An `if` inside a region that hands on tells the later write apart.
        let mut keep: Vec<(usize, Key)> = needed.clone();
        for &(outer, key) in &needed {
            for (id, r) in regions.iter().enumerate() {
                let within = (0..blocks.len()).all(|b| !r.inside[b] || regions[outer].inside[b]);
                if within && r.keys.contains(&key) && !keep.contains(&(id, key)) {
                    keep.push((id, key));
                }
            }
        }
        for (id, r) in regions.iter_mut().enumerate() {
            r.keys.retain(|&k| keep.contains(&(id, k)));
        }
        regions.retain(|r| !r.keys.is_empty());
        regions.sort_by_key(|r| r.size);
        Ok(regions)
    }

    fn reaches(&self, from: usize, to: usize) -> bool {
        let blocks = &self.x.p.blocks;
        let mut seen = vec![false; blocks.len()];
        let mut stack = vec![from];
        while let Some(b) = stack.pop() {
            if b == to {
                return true;
            }
            if !std::mem::replace(&mut seen[b], true) {
                stack.extend(blocks[b].exit.successors());
            }
        }
        false
    }

    /// At the start of IR block `b`, after its phis: what the lanes kept of
    /// the writes on the way here, and the hand-over where a region ends.
    pub(super) fn enter_lane_regions(&mut self, b: usize, regions: &[Region]) {
        let preds: Vec<usize> = self.x.p.blocks[b].preds.iter().copied().filter(|&q| self.block[q].is_some()).collect();
        self.lane_handover.now.clear();
        let mut ends = Vec::new();
        for (id, r) in regions.iter().enumerate() {
            if !(r.inside[b] || r.at == b) {
                continue;
            }
            for &key in &r.keys {
                let kept = match preds[..] {
                    [q] if r.at != b => match self.lane_handover.end.get(&(q, id, key)) {
                        Some(&kept) => kept,
                        None => (self.s.m.bool(false), self.s.m.i32(0)),
                    },
                    _ => {
                        let kept = (self.s.m.phi(self.cur, self.s.t.i1), self.s.m.phi(self.cur, self.s.t.i32));
                        let round = (r.at == b).then(|| self.s.m.phi(self.cur, self.s.t.i1));
                        self.lane_handover.phis.push((kept, round, b, id, key));
                        if let Some(round) = round {
                            ends.push((id, key, round));
                        }
                        kept
                    }
                };
                self.lane_handover.now.insert((id, key), kept);
            }
        }
        for (id, key, round) in ends {
            self.hand_lane_on(b, regions, id, key, round);
        }
        let now: Vec<_> = self.lane_handover.now.iter().map(|(&(id, key), &kept)| ((b, id, key), kept)).collect();
        self.lane_handover.end.extend(now);
    }

    fn hand_lane_on(&mut self, b: usize, regions: &[Region], id: usize, key: Key, round: V) {
        let c = self.cur;
        let (i32t, zero) = (self.s.t.i32, self.s.m.i32(0));
        let (ran, value) = self.lane_handover.now[&(id, key)];
        self.s.flags |= flags::WAVE_OPS;
        let or = |l: &mut Self, x: V| {
            let k = l.s.m.i8(1);
            l.s.op(c, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, &[x, k])
        };
        let bit = self.s.m.cast(c, Cast::ZExt, ran, i32t);
        let mine = self.s.m.select(c, ran, value, zero);
        let (mut any, mut value) = (or(self, bit), or(self, mine));
        let mut refused = None;
        if self.halves && !self.one_host_wave() {
            const ACROSS: Why = "a lane write some lanes went round, across 32-lane halves (wave64 on a 32-lane host)";
            for x in [&mut any, &mut value] {
                let both = if self.exchange_halves_in(b) {
                    Ok(Some(self.exchanged_halves(c, *x, zero)))
                } else if self.across_first() && self.step.get(b).copied().unwrap_or(false) {
                    self.exchange_halves(*x, zero, c).map(Some)
                } else {
                    self.same_half(ACROSS).map(|()| None)
                };
                match both {
                    Ok(Some((lo, hi))) => *x = self.s.m.bin(c, Bin::Or, lo, hi),
                    Ok(None) => {}
                    Err(why) => refused = Some(why),
                }
            }
        }
        let any = self.s.m.cmp(c, pred::NE, any, zero);
        // For the regions around this one it is what every lane here ran.
        for (other, r) in regions.iter().enumerate() {
            if other != id
                && r.size >= regions[id].size
                && (r.inside[b] || r.at == b)
                && let Some(&(ran, old)) = self.lane_handover.now.get(&(other, key))
            {
                let ran = self.s.m.bin(c, Bin::Or, ran, any);
                let value = self.s.m.select(c, any, value, old);
                self.lane_handover.now.insert((other, key), (ran, value));
            }
        }
        let Some(phi) = self.x.p.blocks[b].phis.iter().find(|f| f.reg == Reg::V(key.0)) else { return };
        if let Some(why) = refused {
            self.vals.insert(phi.value, Val::Missing(why));
            return;
        }
        let Some(&Val::I32(old)) = self.vals.get(&phi.value) else { return };
        self.read_phis.insert(phi.value);
        let lane = self.console_lane();
        let k = self.s.m.i32(key.1);
        let me = self.s.m.cmp(c, pred::EQ, lane, k);
        let take = self.s.m.bin(c, Bin::And, me, round);
        let take = self.s.m.bin(c, Bin::And, take, any);
        let new = self.s.m.select(c, take, value, old);
        self.vals.insert(phi.value, Val::I32(new));
    }

    /// A write of `value` to a lane by every lane that is here.
    pub(super) fn keep_lane_write(&mut self, key: Key, value: V) {
        let yes = self.s.m.bool(true);
        let ids: Vec<usize> = self.lane_handover.now.keys().filter(|k| k.1 == key).map(|k| k.0).collect();
        for id in ids {
            self.lane_handover.now.insert((id, key), (yes, value));
            self.lane_handover.end.insert((self.cur_ir, id, key), (yes, value));
        }
    }

    pub(super) fn fill_lane_handover(&mut self, regions: &[Region]) {
        for ((ran, value), round, b, id, key) in std::mem::take(&mut self.lane_handover.phis) {
            let (mut rans, mut values, mut rounds) = (Vec::new(), Vec::new(), Vec::new());
            for (n, &q) in self.x.p.blocks[b].preds.iter().enumerate() {
                let Some(qb) = self.tail[q] else { continue };
                let qb = self.edges.get(&(q, b)).copied().unwrap_or(qb);
                let kept = self.lane_handover.end.get(&(q, id, key)).copied().filter(|_| regions[id].inside[q]);
                let (r, v) = kept.unwrap_or((self.s.m.bool(false), self.s.m.i32(0)));
                rans.push((r, qb));
                values.push((v, qb));
                rounds.push((self.s.m.bool(n == regions[id].round), qb));
            }
            self.s.m.set_phi(ran, rans);
            self.s.m.set_phi(value, values);
            if let Some(round) = round {
                self.s.m.set_phi(round, rounds);
            }
        }
    }
}
