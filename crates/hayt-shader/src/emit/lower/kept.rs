//! What the lanes outside a guarded VGPR write keep, where the translator has
//! no form for it (a value refused only where it is read): zero where none of
//! those lanes reads the register before something overwrites it, else the
//! write's result is refused too, so that no reader takes the zero for the
//! console's value.

use super::*;

/// Conditions a lane meets: each holds, or does not.
type Known = Vec<(Bool, bool)>;

/// The most conditions followed along a path; older ones are dropped, which
/// only finds more lanes.
const MOST: usize = 12;

/// [`Lower::get`] of a value nothing made: as good as undefined.
pub(super) const NOT_YET: Why = "a value defined after its use";

/// A guarded write over a join: what it wrote, the join, where, the register.
pub(super) type KeptJoin = (Value, Value, Site, Reg);

impl Lower<'_> {
    /// Why the result of the guarded write of `reg` at `site` is refused:
    /// what its other lanes keep was (`why`), and one of them reads it.
    pub(super) fn kept_refused(&self, site: Site, reg: Reg, why: Why) -> Option<Why> {
        (why != NOT_YET && self.keeper_reads(site, reg, Vec::new())).then_some(why)
    }

    /// Whether a lane the guarded write of `reg` at `site` leaves out, for
    /// which `known` holds too, reads what it keeps.
    fn keeper_reads(&self, (b, i): Site, reg: Reg, mut known: Known) -> bool {
        let st = self.x.st;
        known.push((st.reach[b], true));
        if let Some(g) = st.guards[b][i].filter(|_| !partial(&self.x.p.blocks[b].insts[i])) {
            known.push((g, false));
        }
        self.read_after((b, i), reg, known)
    }

    /// Whether a lane for which all of `known` holds reads what `reg` has
    /// after the instruction at `site`, before something overwrites it.
    fn read_after(&self, (b, i): Site, reg: Reg, known: Known) -> bool {
        let (p, st) = (self.x.p, self.x.st);
        if !st.bools.meet(&known) {
            return false;
        }
        let lanes = if self.x.native.wave64 { 2 } else { 1 };
        // Per block entered, the conditions it was entered with.
        let mut seen: HashMap<usize, Vec<Known>> = HashMap::new();
        let mut visits = 16 * p.blocks.len() + 256;
        let mut work = vec![(b, i + 1, known)];
        'paths: while let Some((b, from, mut known)) = work.pop() {
            visits -= 1;
            if visits == 0 {
                return true;
            }
            for (i, inst) in p.blocks[b].insts.iter().enumerate().skip(from) {
                let guard = st.guards[b][i];
                let name = inst.name();
                // (A spilled scalar read back is not read from the VGPR.)
                let restored = name == "v_readlane_b32"
                    && inst.writes.first().is_some_and(|w| st.restored.contains_key(&w.1));
                if !restored && inst.read(reg).is_some() && reads(inst, reg, lanes) {
                    let any = name == "v_readlane_b32" || fetches_inactive(inst);
                    let mut all = known.clone();
                    all.extend(guard.filter(|_| !any).map(|g| (g, true)));
                    if any || st.bools.meet(&all) {
                        return true;
                    }
                }
                // (A lane write leaves the other lanes what they have.)
                if inst.write(reg).is_none() || name == "v_writelane_b32" || partial(inst) {
                    continue;
                }
                let Some(g) = guard else { continue 'paths };
                known.push((g, false));
                if !st.bools.meet(&known) {
                    continue 'paths;
                }
            }
            let mut go = |to: usize, when: Option<(Bool, bool)>| {
                let mut next = known.clone();
                next.extend(when);
                if !st.bools.meet(&next) {
                    return;
                }
                // Another round of a loop makes its conditions anew.
                if self.rpo[to] <= self.rpo[b] {
                    next.clear();
                }
                next.sort_unstable();
                next.dedup();
                next.drain(..next.len().saturating_sub(MOST));
                let before = seen.entry(to).or_default();
                if !before.iter().any(|k| k.iter().all(|c| next.contains(c))) {
                    before.push(next.clone());
                    work.push((to, 0, next));
                }
            };
            match st.exits[b] {
                LaneExit::End => {}
                LaneExit::Indirect => return true,
                LaneExit::Jump(to) => go(to, None),
                LaneExit::Branch { when, taken, not_taken } => {
                    go(taken, Some((when, true)));
                    go(not_taken, Some((when, false)));
                }
            }
        }
        false
    }

    /// The guarded writes over a join ([`Lower::kept_joins`]) whose other
    /// lanes keep a refused value the join brings them, and read it.
    pub(super) fn refused_joins(&self) -> Vec<(Value, Why)> {
        let p = self.x.p;
        let refused = |v: &Value| match self.vals.get(v) {
            Some(&Val::Missing(why)) if why != NOT_YET => Some(why),
            _ => None,
        };
        // The joins a refused value reaches.
        let phis = || {
            p.blocks
                .iter()
                .flat_map(|b| &b.phis)
                .filter(|f| matches!(f.reg, Reg::V(_)))
        };
        let mut reached: Set<Value> = Set::default();
        loop {
            let n = reached.len();
            for f in phis() {
                if f.args.iter().any(|a| reached.contains(a) || refused(a).is_some()) {
                    reached.insert(f.value);
                }
            }
            if reached.len() == n {
                break;
            }
        }
        if reached.is_empty() {
            return Vec::new();
        }
        let mut found = Vec::new();
        'writes: for &(new, join, site, reg) in &self.kept_joins {
            if !reached.contains(&join) {
                continue;
            }
            // Back along the edges, with what holds for the lanes coming
            // that way; not past a loop's back edge, which made it anew.
            let mut seen: HashMap<Value, Vec<Known>> = HashMap::new();
            let mut work = vec![(join, Vec::new(), false)];
            while let Some((v, known, round)) = work.pop() {
                let (b, n) = self.phi_at[&v];
                for (&a, &q) in p.blocks[b].phis[n].args.iter().zip(&p.blocks[b].preds) {
                    if self.block[q].is_none() || refused(&a).is_none() && !reached.contains(&a) {
                        continue;
                    }
                    let round = round || self.rpo[b] <= self.rpo[q];
                    let mut known = if round { Vec::new() } else { known.clone() };
                    let edge = self.lane_edge(q, b);
                    if !self.x.st.bools.meet(&edge) {
                        continue;
                    }
                    if !round {
                        known.extend(edge);
                        known.sort_unstable();
                        known.dedup();
                        known.drain(..known.len().saturating_sub(MOST));
                    }
                    if let Some(why) = refused(&a) {
                        if self.keeper_reads(site, reg, known) {
                            found.push((new, why));
                            continue 'writes;
                        }
                        continue;
                    }
                    let before = seen.entry(a).or_default();
                    if !before.iter().any(|k| k.iter().all(|c| known.contains(c))) {
                        before.push(known.clone());
                        work.push((a, known, round));
                    }
                }
            }
        }
        found
    }
}

/// Whether `inst` reads `reg` as an operand, not only as what the lanes
/// outside EXEC keep.
fn reads(inst: &Inst, reg: Reg, lanes: u8) -> bool {
    // (The second half of an interpolation starts from the barycentrics again.)
    if inst.name().starts_with("v_interp_p2") {
        return false;
    }
    let keeps = matches!(&inst.fields, Fields::Valu(v) if v.sdwa.is_some_and(|s| s.dst_sel < 6 && s.dst_unused == 2));
    inst.write(reg).is_none()
        || keeps
        || halves::reads_destination(inst.name())
        || crate::ir::operands(inst, lanes).is_none_or(|r| r.contains(&reg))
}

/// Whether `inst` reads other lanes of its operands whatever EXEC is (`FI`).
fn fetches_inactive(inst: &Inst) -> bool {
    let Fields::Valu(v) = &inst.fields else {
        return false;
    };
    inst.name().starts_with("v_permlane") && v.opsel & 1 != 0
        || matches!(v.dpp, Some(Dpp::Row { fi: true, .. } | Dpp::Lanes { fi: true, .. }))
}

/// Whether `inst` may leave lanes in EXEC without a result (DPP, a permute
/// whose source is switched off).
fn partial(inst: &Inst) -> bool {
    inst.name().starts_with("v_permlane") || matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some())
}
