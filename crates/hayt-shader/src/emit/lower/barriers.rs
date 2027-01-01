//! Where group barriers can go when the host splits a compute group into
//! waves the console's lockstep did not have: the blocks every lane of the
//! group runs together ([`in_step`]), and the barriers a group that is one
//! console wave needs between its lanes' LDS accesses
//! ([`split_wave_barriers`]).

use super::*;

/// Where a compute group that is one console wave needs group barriers
/// when the host splits it into narrower waves: (block, instruction) to
/// sync before, instruction index = the block's length for its end.
///
/// The console runs such a group in lockstep, so its compiler leaves out
/// the barriers between one lane's LDS access and another's. Here a read
/// (or atomic) of LDS that a write or atomic may have changed since the last
/// barrier gets one before it, and so does a write (or atomic) after a read
/// or atomic since then, so that it cannot overwrite what another lane has
/// yet to read. (A write after a write, which the console orders too, gets
/// none.) Barriers need every lane of the group, so they go only in blocks
/// every lane runs together, the same number of times ([`in_step`]): once,
/// or in a loop on a count every host wave computes alike. Such a block that
/// leads into code only some lanes run syncs at its end where that code
/// could otherwise read a write, or overwrite a read, made before it.
///
/// `None`: a read in divergent code may see a write made in divergent code
/// since the last barrier. A write in divergent code after a read there gets
/// no barrier, as before.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn split_wave_barriers(p: &Program, st: &Structured) -> Option<Set<(usize, usize)>> {
    split_wave_barriers_with(p, st, None)
}

pub(crate) fn split_wave_barriers_with(
    p: &Program,
    st: &Structured,
    lockstep: Option<&super::super::lockstep::Plan>,
) -> Option<Set<(usize, usize)>> {
    split_wave_barriers_in(p, &in_step_with(p, st, lockstep), false)
}

/// [`split_wave_barriers`] with the blocks barriers may go in given
/// (`step`: every thread of the group that runs on runs them as often as
/// every other, [`super::lds_rounds`]); `strict`: also `None` where a write
/// in divergent code may overwrite what a read there has yet to see.
pub(crate) fn split_wave_barriers_in(
    p: &Program,
    step: &[bool],
    strict: bool,
) -> Option<Set<(usize, usize)>> {
    /// LDS accesses since the last barrier.
    #[derive(Clone, Copy, Default, PartialEq)]
    struct Since {
        read: bool,
        written: bool,
    }
    impl Since {
        fn or(self, o: Since) -> Since {
            Since {
                read: self.read || o.read,
                written: self.written || o.written,
            }
        }
    }
    // (reads, writes) of an LDS access; an atomic does both.
    let access = |inst: &Inst| {
        let name = inst.name();
        if !matches!(inst.fields, Fields::Ds { .. })
            || name.starts_with("ds_swizzle")
            || name.contains("permute")
        {
            return None;
        }
        Some((
            !name.starts_with("ds_write"),
            !name.starts_with("ds_read"),
        ))
    };
    let n = p.blocks.len();
    let succ = |b: usize| p.blocks[b].exit.successors();
    let divergent_writes = (0..n).any(|b| {
        !step[b]
            && p.blocks[b]
                .insts
                .iter()
                .any(|i| access(i).is_some_and(|(_, w)| w))
    });
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut out = vec![Since::default(); n];
    loop {
        let mut at = Set::default();
        let mut changed = false;
        for &b in &order {
            let mut since = p.blocks[b]
                .preds
                .iter()
                .fold(Since::default(), |a, &q| a.or(out[q]));
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if inst.name() == "s_barrier" {
                    since = Since::default();
                }
                let Some((reads, writes)) = access(inst) else {
                    continue;
                };
                // A read of what another lane may have written; a write over
                // what another lane may have yet to read.
                let stale = reads && since.written;
                let early = writes && since.read;
                if stale || early {
                    if step[b] {
                        at.insert((b, i));
                        since = Since::default();
                    } else if stale || strict {
                        return None;
                    }
                }
                since = since.or(Since {
                    read: reads,
                    written: writes,
                });
            }
            if step[b]
                && succ(b).iter().any(|&s| !step[s])
                && (since.written || since.read && divergent_writes)
            {
                at.insert((b, p.blocks[b].insts.len()));
                since = Since::default();
            }
            // What reaches a block only grows, so this ends; barriers placed
            // for more than reaches it are still right.
            let since = out[b].or(since);
            changed |= std::mem::replace(&mut out[b], since) != since;
        }
        if !changed {
            return Some(at);
        }
    }
}

/// Mac (`emit::Options::fenced_counts`): the ends of the blocks from which some
/// lanes alone go to a write of group memory. The lanes meet there, so that
/// what the others stored or added before is done when those lanes go on. Not a
/// rule for any program: what some lanes alone add between the meeting and the
/// write is not waited for, so each program added to the list has to be read
/// for it (its six have none).
pub(crate) fn before_lone_writes(p: &Program, st: &Structured) -> Set<(usize, usize)> {
    let step = in_step(p, st);
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    order.iter().enumerate().for_each(|(n, &b)| index[b] = n);
    let above = crate::ir::idoms(&p.blocks, &order, &index);
    let lone = |b: &&usize| !step[**b] && p.blocks[**b].insts.iter().any(|i| i.name().starts_with("ds_write") || i.name().starts_with("ds_append"));
    let met = |&b: &usize| {
        let mut at = b;
        while !step[at] {
            // (The entry, which every lane runs, ends this.)
            if above[at] == at {
                return None;
            }
            at = above[at];
        }
        Some((at, p.blocks[at].insts.len()))
    };
    order.iter().filter(lone).filter_map(met).collect()
}

/// The instructions at byte offset `at` that every lane of the group runs
/// together, as (block, instruction): where a listed program's halves meet
/// (`emit::Options::meet_before`). As [`in_step`], but a branch on VCC whose
/// mask is shown to be the same in both halves ([`same_in_both_halves`]) is
/// taken together too: `in_step` sees no such thing of a mask. A group barrier
/// one half alone reaches would hang the GPU, so what is not shown is none.
/// `syncs`: the barriers already placed.
pub(crate) fn at_offset(
    p: &Program,
    st: &Structured,
    at: usize,
    syncs: &Set<(usize, usize)>,
    lockstep: Option<&super::super::lockstep::Plan>,
) -> Set<(usize, usize)> {
    let place = |b: usize, i: usize| p.blocks[b].insts.get(i).is_some_and(|n| n.machine.offset == at);
    let mut shown: Vec<usize> = (0..p.blocks.len())
        .filter(|&d| same_in_both_halves(p, st, d, syncs, &place))
        .collect();
    // (A branch only counts where both halves come to it.)
    let step = loop {
        let step = in_step_past(p, st, lockstep, &shown);
        let before = shown.len();
        shown.retain(|&d| step[d]);
        if shown.len() == before {
            break step;
        }
    };
    let here = |b: usize| p.blocks[b].insts.iter().position(|i| i.machine.offset == at);
    (0..p.blocks.len())
        .filter(|&b| step[b])
        .filter_map(|b| Some((b, here(b)?)))
        .collect()
}

/// Per block, whether every lane of the group runs it together, the same
/// number of times, however the host splits the group into waves, so that a
/// group barrier can go there: outside the region of every branch whose
/// condition may differ between waves ([`halves::branch_regions`]). That is
/// a per-lane branch, or one on a scalar not computed alike in every wave.
/// Every block each lane runs once ([`once_per_lane`]) is one; so is a loop
/// whose count every wave computes alike, from the group's inputs,
/// constants and scalar loads through scalar code (not from lane masks,
/// other lanes' values or hardware state). Such a scalar is the same in
/// every console wave of the group too.
///
/// Scalars are assumed alike until shown otherwise (a loop counter needs
/// itself), and the regions and the scalars are narrowed together to a
/// fixed point. With an indirect branch, the blocks each lane runs once.
#[allow(dead_code)]
pub(crate) fn in_step(p: &Program, st: &Structured) -> Vec<bool> {
    in_step_with(p, st, None)
}

pub(crate) fn in_step_with(
    p: &Program,
    st: &Structured,
    lockstep: Option<&super::super::lockstep::Plan>,
) -> Vec<bool> {
    in_step_past(p, st, lockstep, &[])
}

/// Whether block `d` ends in a branch on VCC that both halves of a console
/// wave are shown to take alike. Shown only for this: the mask is a compare,
/// in that block, that every lane reaching it runs, of constants, user SGPRs
/// and words of group memory, each loaded there by every such lane from one
/// constant address; between the last barrier of the group and such a load
/// nothing writes group memory, and nothing does after it before the next
/// barrier (or `place`, where one is about to go), so the half that comes
/// later reads what the earlier one did.
fn same_in_both_halves(
    p: &Program,
    st: &Structured,
    d: usize,
    syncs: &Set<(usize, usize)>,
    place: &dyn Fn(usize, usize) -> bool,
) -> bool {
    let block = &p.blocks[d];
    let Some(branch) = block.insts.last().filter(|i| i.name().starts_with("s_cbranch_vcc")) else {
        return false;
    };
    // The instruction of the block that gave `reg` the value read, if every
    // lane reaching the block runs it.
    let made = |reg: Reg, value: Option<Value>| {
        let value = value?;
        let i = block.insts.iter().position(|i| i.writes.contains(&(reg, value)))?;
        st.guards[d][i].is_none().then_some(i)
    };
    let user = |code: u8, dwords: u8, value: Option<Value>| {
        dwords == 1 && value.is_some_and(|v| p.inputs.contains(&(Reg::S(code), v)))
    };
    let constant = |op: &Operand| matches!(op, Operand::Const(128..=208 | 240..=248) | Operand::Literal(_));
    // A VGPR set to a constant or a user SGPR.
    let set = |reg: u8, value: Option<Value>| {
        made(Reg::V(reg), value).is_some_and(|i| {
            let inst = &block.insts[i];
            inst.name() == "v_mov_b32"
                && matches!(&inst.fields, Fields::Valu(v) if match v.src[..] {
                    [ref op @ Operand::Scalar { code, dwords }] => constant(op) || user(code, dwords, inst.read(Reg::S(code))),
                    [ref op] => constant(op),
                    _ => false,
                })
        })
    };
    let writes_lds = |i: &Inst| match i.fields {
        Fields::Ds { .. } => {
            let name = i.name();
            !(name.starts_with("ds_read") || name.starts_with("ds_swizzle") || name.contains("permute"))
        }
        Fields::Buffer { lds, .. } | Fields::Flat { lds, .. } => lds,
        _ => false,
    };
    let barrier = |b: usize, i: usize| {
        syncs.contains(&(b, i)) || p.blocks[b].insts.get(i).is_some_and(|n| n.name() == "s_barrier")
    };
    // Nothing writes group memory around the load at `at` of this block.
    let quiet = |at: usize| {
        let mut i = at;
        loop {
            if syncs.contains(&(d, i)) {
                break;
            }
            let Some(before) = i.checked_sub(1) else {
                return false;
            };
            i = before;
            if block.insts[i].name() == "s_barrier" {
                break;
            }
            if writes_lds(&block.insts[i]) {
                return false;
            }
        }
        let mut seen = vec![false; p.blocks.len()];
        let mut next = vec![(d, at + 1)];
        'paths: while let Some((b, from)) = next.pop() {
            for i in from..=p.blocks[b].insts.len() {
                if barrier(b, i) || place(b, i) {
                    continue 'paths;
                }
                if p.blocks[b].insts.get(i).is_some_and(writes_lds) {
                    return false;
                }
            }
            for t in p.blocks[b].exit.successors() {
                if !std::mem::replace(&mut seen[t], true) {
                    next.push((t, 0));
                }
            }
        }
        true
    };
    // A word of group memory from a constant address.
    let loaded = |reg: u8, value: Option<Value>| {
        made(Reg::V(reg), value).is_some_and(|i| {
            let inst = &block.insts[i];
            inst.name() == "ds_read_b32"
                && matches!(inst.fields, Fields::Ds { addr: Some(Operand::Vector { reg, .. }), gds: false, .. }
                    if set(reg, inst.read(Reg::V(reg))))
                && quiet(i)
        })
    };
    let Some(compare) = made(Reg::S(VCC), branch.read(Reg::S(VCC))) else {
        return false;
    };
    let compare = &block.insts[compare];
    let Fields::Valu(v) = &compare.fields else {
        return false;
    };
    compare.name().starts_with("v_cmp_")
        && v.src.iter().all(|op| match *op {
            Operand::Vector { reg, dwords: 1 } => {
                let value = compare.read(Reg::V(reg));
                set(reg, value) || loaded(reg, value)
            }
            Operand::Scalar { code, dwords } => constant(op) || user(code, dwords, compare.read(Reg::S(code))),
            _ => constant(op),
        })
}

/// [`in_step_with`], the branches closing the blocks `together` taken together
/// by every lane whatever they are on.
fn in_step_past(
    p: &Program,
    st: &Structured,
    lockstep: Option<&super::super::lockstep::Plan>,
    taken_together: &[usize],
) -> Vec<bool> {
    let Some(regions) = halves::branch_regions(st) else {
        return once_per_lane(p);
    };
    let n = p.blocks.len();
    let scalar = |r: Reg| matches!(r, Reg::S(_) | Reg::Scc);
    // Not EXEC or VCC: lane masks.
    let mask = |r: Reg| matches!(r, Reg::S(k) if [EXEC, EXEC + 1, VCC, VCC + 1].contains(&k));
    // Scalar writes no host wave can compute alike: other lanes' values,
    // hardware state, atomics, coherent loads (the group may write them).
    let own = |inst: &Inst| {
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { .. } => {
                name.starts_with("s_getreg")
                    || name.starts_with("s_sendmsg")
                    || name.contains("waveid")
            }
            Fields::Smem { cache, .. } => {
                !(name.starts_with("s_load") || name.starts_with("s_buffer_load")) || cache.glc
            }
            _ => true,
        }
    };
    let mut alike: Set<Value> = p
        .inputs
        .iter()
        .filter(|(r, _)| scalar(*r))
        .map(|(_, v)| *v)
        .chain(p.blocks.iter().flat_map(|b| {
            b.phis
                .iter()
                .filter(|f| scalar(f.reg))
                .map(|f| f.value)
                .chain(
                    b.insts
                        .iter()
                        .flat_map(|i| i.writes.iter().filter(|w| scalar(w.0)).map(|w| w.1)),
                )
        }))
        .collect();
    loop {
        let mut step = vec![true; n];
        for (d, region) in &regions {
            let LaneExit::Branch { when, .. } = st.exits[*d] else {
                continue;
            };
            if lockstep.is_some_and(|l| l.branches.contains_key(d)) || taken_together.contains(d) {
                continue;
            }
            let together = st
                .bools
                .support(when)
                .iter()
                .all(|a| matches!(a, Atom::Uniform(v) if alike.contains(v)));
            if !together {
                for (b, &r) in region.iter().enumerate() {
                    step[b] &= !r;
                }
            }
        }
        let mut next: Set<Value> = p
            .inputs
            .iter()
            .filter(|(r, _)| scalar(*r))
            .map(|(_, v)| *v)
            .collect();
        for (b, block) in p.blocks.iter().enumerate() {
            // Every host wave enters by the same edge.
            let entered = step[b] && block.preds.iter().all(|&q| step[q]);
            for phi in &block.phis {
                if scalar(phi.reg) && entered && phi.args.iter().all(|a| alike.contains(a)) {
                    next.insert(phi.value);
                }
            }
            for inst in &block.insts {
                let from = inst
                    .reads
                    .iter()
                    .all(|&(r, v)| scalar(r) && !mask(r) && alike.contains(&v));
                if from && !own(inst) {
                    next.extend(inst.writes.iter().filter(|w| scalar(w.0)).map(|w| w.1));
                }
            }
        }
        if next.len() == alike.len() {
            return step;
        }
        alike = next;
    }
}

/// Per block, whether each lane of the group runs it exactly once: no cycle
/// passes through it, and every path from the entry to an end does. A group
/// barrier needs every lane of the group, so it can go only in these.
pub(crate) fn once_per_lane(p: &Program) -> Vec<bool> {
    let n = p.blocks.len();
    let succ = |b: usize| p.blocks[b].exit.successors();
    // Blocks reachable from `from`'s successors (or from `from` itself when
    // `start`), never entering `avoid`.
    let reach = |from: usize, start: bool, avoid: Option<usize>| {
        let mut seen = vec![false; n];
        let mut stack = if start { vec![from] } else { succ(from) };
        while let Some(b) = stack.pop() {
            if Some(b) == avoid || std::mem::replace(&mut seen[b], true) {
                continue;
            }
            stack.extend(succ(b));
        }
        seen
    };
    (0..n)
        .map(|b| {
            let ends_around = b != 0
                && reach(0, true, Some(b))
                    .iter()
                    .enumerate()
                    .any(|(q, &r)| r && succ(q).is_empty());
            !reach(b, false, None)[b] && !ends_around
        })
        .collect()
}

pub(crate) fn collect_source_load_keys(src: &Source, out: &mut Set<(Site, u8)>) {
    match src {
        Source::Loaded { load, first } | Source::Fetched { load, first } => {
            out.insert((*load, *first));
        }
        Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } => {
            for a in args {
                collect_source_load_keys(a, out);
            }
        }
        Source::LanePhi { args, .. } => {
            for a in args.iter().flatten() {
                collect_source_load_keys(a, out);
            }
        }
        _ => {}
    }
}

pub(crate) fn has_source_load_key(src: &Source, set: &Set<(Site, u8)>) -> bool {
    if set.is_empty() {
        return false;
    }
    match src {
        Source::Loaded { load, first } | Source::Fetched { load, first } => {
            set.contains(&(*load, *first))
        }
        Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } => {
            args.iter().any(|a| has_source_load_key(a, set))
        }
        Source::LanePhi { args, .. } => {
            args.iter().flatten().any(|a| has_source_load_key(a, set))
        }
        _ => false,
    }
}

/// Detects cross-threadgroup device synchronization (globally coherent
/// buffer/flat/SMEM ops, `image_store` `glc`, cache invalidations,
/// `s_waitcnt_vscnt` with atomics, or returning atomics with UAV writes +
/// `s_barrier`).
pub(crate) fn needs_device_sync(p: &Program, writes_uavs: bool) -> bool {
    let insts = || p.blocks.iter().flat_map(|b| &b.insts);
    let has_glc_mem = insts().any(|i| {
        let n = i.name();
        !n.contains("atomic")
            && match &i.fields {
                Fields::Buffer { cache, .. }
                | Fields::Flat { cache, .. }
                | Fields::Smem { cache, .. } => cache.glc,
                Fields::Image { cache, .. } => cache.glc && n.starts_with("image_store"),
                _ => false,
            }
    });
    let has_cache_inv = insts().any(|i| matches!(i.name(), "buffer_gl0_inv" | "buffer_gl1_inv"));
    let has_vscnt = insts().any(|i| i.name() == "s_waitcnt_vscnt");
    let has_mem_atomic = insts().any(|i| {
        let n = i.name();
        n.starts_with("buffer_atomic_")
            || n.starts_with("global_atomic_")
            || n.starts_with("image_atomic_")
    });
    let has_returning_atomic = insts().any(|i| {
        let n = i.name();
        (n.starts_with("buffer_atomic_")
            || n.starts_with("global_atomic_")
            || n.starts_with("image_atomic_"))
            && match &i.fields {
                Fields::Buffer { cache, .. }
                | Fields::Flat { cache, .. }
                | Fields::Image { cache, .. } => cache.glc,
                _ => false,
            }
    });
    let has_barrier = insts().any(|i| i.name() == "s_barrier");
    has_glc_mem
        || has_cache_inv
        || (has_vscnt && has_mem_atomic)
        || (has_returning_atomic && writes_uavs && has_barrier)
}

/// Collects descriptor load keys used by `image_store*` or `image_atomic_*`
/// so non-mip `image_load`s sharing the same handle inherit UAV classification.
pub(crate) fn uav_image_loads(p: &Program, descriptors: &[crate::resource::Descriptor]) -> Set<(Site, u8)> {
    let mut set = Set::default();
    for d in descriptors {
        if d.role != Role::Sampler
            && let Some(inst) = p.blocks.get(d.site.0).and_then(|b| b.insts.get(d.site.1))
            && (inst.name().starts_with("image_store") || inst.name().starts_with("image_atomic_"))
        {
            collect_source_load_keys(&d.source, &mut set);
        }
    }
    set
}
