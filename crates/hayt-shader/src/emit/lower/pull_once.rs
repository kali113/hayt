//! Single-write primitive index emission for compute mesh-pull
//! (`HAYT_METAL_PULL_ONCE=1`, `emit::Options::mesh_pull_once`).
//! Adapted from earlier GPL-3.0-or-later compatibility-layer projects (see NOTICE).
//!
//! Without this pass, each mesh thread writes a culled placeholder triangle in
//! the entry block and then overwrites it at every `Target::Primitive` export
//! (often 2–3 ring stores per thread). With it, each export updates a packed
//! primitive word (three 9-bit indices spaced 10 bits apart; bit 31 = culled),
//! starting from [`CULLED`] and merging at CFG joins. The single ring store is
//! emitted once per path at the earliest post-export frontier block, exit edge,
//! loop-limit abort block, or program return.
use super::*;

/// Packed primitive word marking a culled (zero-area) triangle.
const CULLED: u32 = 1 << 31;

/// Backward reachability plan over IR blocks indicating where the packed
/// primitive word is carried and where it is stored to the pull ring.
#[derive(Debug)]
struct Plan {
    /// Block contains a primitive export or can reach one downstream.
    carries: Vec<bool>,
    /// Block cannot reach any further export and every reachable predecessor carries.
    stores: Vec<bool>,
}

fn plan<P: Iterator<Item = usize>>(
    sites: &[usize],
    count: usize,
    preds: impl Fn(usize) -> P,
) -> Plan {
    let mut carries = vec![false; count];
    let mut work = sites.to_vec();
    while let Some(b) = work.pop() {
        if !std::mem::replace(&mut carries[b], true) {
            work.extend(preds(b));
        }
    }
    let stores = (0..count)
        .map(|b| {
            let mut from = preds(b).peekable();
            !carries[b] && from.peek().is_some() && from.all(|q| carries[q])
        })
        .collect();
    Plan { carries, stores }
}

impl Plan {
    /// Whether the CFG edge `from -> to` must emit the ring store itself.
    fn edge_stores(&self, from: usize, to: usize) -> bool {
        self.carries[from] && !self.carries[to] && !self.stores[to]
    }
}

/// Active single-write primitive state tracked during mesh-pull lowering.
#[derive(Debug)]
pub(super) struct Once {
    plan: Plan,
    word: V,
    out: Vec<Option<V>>,
    phis: Vec<(V, usize)>,
}

impl Lower<'_> {
    /// Initializes single-write primitive tracking in the entry block.
    /// Returns `false` if disabled or if the shader has no reachable primitive export.
    pub(super) fn pull_once_begin(&mut self) -> bool {
        if !self.x.mac.mesh_pull_once {
            return false;
        }
        let (p, block) = (self.x.p, &self.block);
        let sites: Vec<usize> = self
            .exports
            .iter()
            .filter(|(s, e)| e.target == Target::Primitive && block[s.0].is_some())
            .map(|(s, _)| s.0)
            .collect();
        if sites.is_empty() {
            return false;
        }
        let count = p.blocks.len();
        let plan = plan(&sites, count, |b| {
            p.blocks[b]
                .preds
                .iter()
                .copied()
                .filter(move |&q| block[q].is_some())
        });
        let word = self.s.m.i32(CULLED);
        self.pull_once = Some(Once {
            plan,
            word,
            out: vec![None; count],
            phis: Vec::new(),
        });
        // Ensure ring base calculations live in the entry block for all store sites.
        self.pull_base();
        true
    }

    /// Propagates or joins the packed primitive word on entry to IR block `b`,
    /// emitting the ring store immediately if `b` is a frontier store block.
    pub(super) fn pull_once_enter(&mut self, b: usize, preds: &[usize]) {
        let Some(once) = &mut self.pull_once else {
            return;
        };
        let stores = once.plan.stores[b];
        if !once.plan.carries[b] && !stores {
            return;
        }
        match *preds {
            [] => {}
            [q] => once.word = once.out[q].expect("carrying predecessor lowered first"),
            _ => {
                let phi = self.s.m.phi(self.cur, self.s.t.i32);
                once.word = phi;
                once.phis.push((phi, b));
            }
        }
        if stores {
            self.pull_once_store(self.cur);
        }
    }

    /// Records a primitive export word for the current lane (guarded if conditional).
    pub(super) fn pull_once_export(&mut self, word: V, guard: Option<V>) {
        let c = self.cur;
        let once = self.pull_once.as_mut().expect("pull_once active");
        once.word = match guard {
            Some(g) => self.s.m.select(c, g, word, once.word),
            None => word,
        };
    }

    /// Saves the outgoing packed primitive word for carrying IR block `b`.
    pub(super) fn pull_once_leave(&mut self, b: usize) {
        if let Some(once) = self.pull_once.as_mut().filter(|o| o.plan.carries[b]) {
            once.out[b] = Some(once.word);
        }
    }

    /// Emits the ring store on edge block `via` when leaving the carrying region.
    pub(super) fn pull_once_edge(&mut self, from: usize, to: usize, via: usize) {
        if self
            .pull_once
            .as_ref()
            .is_some_and(|o| o.plan.edge_stores(from, to))
        {
            self.pull_once_store(via);
        }
    }

    /// Emits the ring store before `Term::Ret` if IR block `b` still carries.
    pub(super) fn pull_once_end(&mut self, b: usize) {
        if self.pull_once.as_ref().is_some_and(|o| o.plan.carries[b]) {
            self.pull_once_store(self.cur);
        }
    }

    /// Creates a loop-limit abort block that stores the carried primitive word first.
    pub(super) fn pull_once_abort(&mut self, b: usize) -> Option<usize> {
        self.pull_once.as_ref().filter(|o| o.plan.carries[b])?;
        let a = self.s.m.new_block();
        self.pull_once_store(a);
        self.s.m.terminate(a, Term::Ret);
        Some(a)
    }

    /// Populates incoming operands for all primitive-word phi nodes after block lowering.
    pub(super) fn pull_once_fill(&mut self) {
        let Some(once) = &mut self.pull_once else {
            return;
        };
        for (phi, b) in std::mem::take(&mut once.phis) {
            let mut incoming = Vec::new();
            for &q in &self.x.p.blocks[b].preds {
                let Some(end) = self.tail[q] else {
                    continue;
                };
                let via = self.edges.get(&(q, b)).copied().unwrap_or(end);
                incoming.push((once.out[q].expect("carrying predecessor"), via));
            }
            self.s.m.set_phi(phi, incoming);
        }
    }

    fn pull_once_store(&mut self, c: usize) {
        let word = self.pull_once.as_ref().expect("pull_once active").word;
        let first = self.pull_base().3;
        let z = self.s.m.i32(0);
        let culled = self.s.m.cmp(c, pred::SLT, word, z);
        let mut indices = [first; 3];
        for (k, slot) in indices.iter_mut().enumerate() {
            let (shift, mask) = (self.s.m.i32(10 * k as u32), self.s.m.i32(0x1FF));
            let i = self.s.m.bin(c, Bin::LShr, word, shift);
            let i = self.s.m.bin(c, Bin::And, i, mask);
            let i = self.s.m.select(c, culled, z, i);
            *slot = self.s.m.bin(c, Bin::Add, first, i);
        }
        let saved = std::mem::replace(&mut self.cur, c);
        self.pull_indices(indices);
        self.cur = saved;
    }
}

#[cfg(test)]
mod tests {
    use super::{Plan, plan};

    fn plan_of(count: usize, edges: &[(usize, usize)], sites: &[usize]) -> Plan {
        plan(sites, count, |b| edges.iter().filter(move |e| e.1 == b).map(|e| e.0))
    }

    fn stored(
        count: usize,
        edges: &[(usize, usize)],
        sites: &[usize],
    ) -> (Vec<usize>, Vec<(usize, usize)>) {
        let p = plan_of(count, edges, sites);
        let blocks = (0..count).filter(|&b| p.stores[b]).collect();
        let edge_list = edges
            .iter()
            .copied()
            .filter(|&(q, b)| p.edge_stores(q, b))
            .collect();
        (blocks, edge_list)
    }

    #[test]
    fn frontier_places_store_where_paths_leave_exports() {
        assert_eq!(stored(1, &[], &[0]), (vec![], vec![]));
        assert_eq!(stored(3, &[(0, 1), (1, 2)], &[1]), (vec![2], vec![]));
        assert_eq!(stored(3, &[(0, 1), (0, 2), (1, 2)], &[1]), (vec![2], vec![]));
        // Two exports separated by a branch: single store at merge block 4.
        assert_eq!(
            stored(
                5,
                &[(0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4)],
                &[1, 3]
            ),
            (vec![4], vec![])
        );
        // Edge leaving carrying region to a block reachable after the store.
        assert_eq!(
            stored(4, &[(0, 1), (0, 3), (1, 2), (2, 3)], &[1]),
            (vec![2], vec![(0, 3)])
        );
        // Export inside a loop stores only after exiting.
        assert_eq!(stored(4, &[(0, 1), (1, 2), (2, 1), (1, 3)], &[2]), (vec![3], vec![]));
    }

    #[test]
    fn every_random_path_stores_exactly_once_after_last_export() {
        let mut seed = 7u32;
        let mut next = |limit: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) % limit
        };
        let (mut walked, mut on_edges) = (0, 0);
        for _ in 0..2000 {
            let count = 3 + next(7) as usize;
            let mut edges = Vec::new();
            for b in 0..count - 1 {
                edges.push((b, b + 1));
                if next(3) != 0 {
                    let to = 1 + next(count as u32 - 1) as usize;
                    if to != b + 1 {
                        edges.push((b, to));
                    }
                }
            }
            let sites: Vec<usize> = (0..1 + next(3)).map(|_| next(count as u32) as usize).collect();
            let p = plan_of(count, &edges, &sites);
            for _ in 0..20 {
                let (mut b, mut stores, mut steps) = (0, 0, 0);
                loop {
                    stores += u32::from(p.stores[b]);
                    assert!(
                        stores == 0 || !sites.contains(&b),
                        "{edges:?}, {sites:?}: export after store"
                    );
                    if b == count - 1 || steps == 200 {
                        break;
                    }
                    let outs: Vec<_> = edges.iter().filter(|e| e.0 == b).collect();
                    let &&(from, to) = &outs[next(outs.len() as u32) as usize];
                    let e = p.edge_stores(from, to);
                    stores += u32::from(e);
                    on_edges += u32::from(e);
                    (b, steps) = (to, steps + 1);
                }
                stores += u32::from(p.carries[b]);
                assert_eq!(stores, 1, "{edges:?}, {sites:?}");
                walked += 1;
            }
        }
        assert!(walked == 40_000 && on_edges > 100, "{walked} walks, {on_edges} edge stores");
    }
}
