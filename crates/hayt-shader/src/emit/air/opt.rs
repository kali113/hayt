//! AGX-targeted AIR 2.7 optimization passes run after block-order finalization
//! and before LLVM bitcode serialization.
//!
//! Passes (all preserving strict SSA dominance and block indices):
//! 1. [`peephole`]: identity/chained casts, constant-cast folding, `load`+`bitcast` folding,
//!    zero/chained constant byte GEPs, trivial phis.
//! 2. [`narrow_half`]: precision-safe native `half` narrowing for comparisons, selects,
//!    `fabs`/`saturate`/`fmin`/`fmax`, and (`fast_math != 0`) `fadd`/`fsub`/`fmul`/`fneg`/`fma`
//!    whose uses are exclusively `fptrunc float -> half`.
//! 3. [`licm`]: natural-loop hoisting of immutable `addrspace(2)` loads and pure address
//!    arithmetic/calls into dedicated loop preheaders.
//! 4. [`coalesce_loads`]: per-block coalescing of consecutive 4-byte non-volatile
//!    `addrspace(1)` scalar loads into vector `<2/3/4 x float|i32>` loads (`align 4`).
//! 5. [`shrink_live_ranges`]: dom-tree & post-stall sinking of `addrspace(2)` loads and
//!    pure defs, plus bounded rematerialization of cheap `addrspace(2)` chains across
//!    `air.next_intersection_query*`, `air.wg.barrier`, and dense texture-stall bursts.
//! 6. [`dce`]: conservative dead-code elimination preserving all side effects, barriers,
//!    convergent ops, and helper-lane ops.

use std::collections::{HashMap, HashSet};

use super::bitcode::{AirModule, BinOp, CastOp, Op, Term, TypeDef, V};
use crate::emit::bitcode::opt::exact_f16_bits;

/// Runs all AGX AIR optimization passes on `air` before `air.write()`.
pub(crate) fn optimise(air: &mut AirModule, fast_math: u64) {
    if air.blocks.is_empty() {
        return;
    }
    if peephole(air, fast_math) {
        dce(air);
    }
    for _ in 0..3 {
        if !narrow_half(air, fast_math) {
            break;
        }
        dce(air);
    }
    licm(air);
    if coalesce_loads(air) {
        dce(air);
    }
    shrink_live_ranges(air);
    dce(air);
}

fn succs_of(term: Option<Term>) -> [Option<usize>; 2] {
    match term {
        Some(Term::Br(t)) => [Some(t), None],
        Some(Term::CondBr(_, t, f)) => {
            if t == f {
                [Some(t), None]
            } else {
                [Some(t), Some(f)]
            }
        }
        _ => [None, None],
    }
}

fn for_each_op_val(op: &Op, mut f: impl FnMut(V)) {
    match op {
        Op::Bin { a, b, .. } | Op::Cmp { a, b, .. } => {
            f(*a);
            f(*b);
        }
        Op::Cast { v, .. } | Op::ExtractValue { agg: v, .. } => f(*v),
        Op::Select { cond, t, f: fl } => {
            f(*cond);
            f(*t);
            f(*fl);
        }
        Op::ExtractElement { vec, idx } => {
            f(*vec);
            f(*idx);
        }
        Op::InsertElement { vec, elt, idx } => {
            f(*vec);
            f(*elt);
            f(*idx);
        }
        Op::InsertValue { agg, elt, .. } => {
            f(*agg);
            f(*elt);
        }
        Op::Gep { ptr, indices, .. } => {
            f(*ptr);
            for &ix in indices {
                f(ix);
            }
        }
        Op::Load { ptr, .. } => f(*ptr),
        Op::Store { ptr, val, .. } => {
            f(*ptr);
            f(*val);
        }
        Op::Alloca { size, .. } => f(*size),
        Op::AtomicRmw { ptr, val, .. } => {
            f(*ptr);
            f(*val);
        }
        Op::CmpXchg { ptr, cmp, new, .. } => {
            f(*ptr);
            f(*cmp);
            f(*new);
        }
        Op::Call { args, .. } => {
            for &a in args {
                f(a);
            }
        }
        Op::Phi(inc) => {
            for &(v, _) in inc {
                f(v);
            }
        }
    }
}

fn map_op_vals(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin { a, b, .. } | Op::Cmp { a, b, .. } => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast { v, .. } | Op::ExtractValue { agg: v, .. } => *v = f(*v),
        Op::Select { cond, t, f: fl } => {
            *cond = f(*cond);
            *t = f(*t);
            *fl = f(*fl);
        }
        Op::ExtractElement { vec, idx } => {
            *vec = f(*vec);
            *idx = f(*idx);
        }
        Op::InsertElement { vec, elt, idx } => {
            *vec = f(*vec);
            *elt = f(*elt);
            *idx = f(*idx);
        }
        Op::InsertValue { agg, elt, .. } => {
            *agg = f(*agg);
            *elt = f(*elt);
        }
        Op::Gep { ptr, indices, .. } => {
            *ptr = f(*ptr);
            for ix in indices {
                *ix = f(*ix);
            }
        }
        Op::Load { ptr, .. } => *ptr = f(*ptr),
        Op::Store { ptr, val, .. } => {
            *ptr = f(*ptr);
            *val = f(*val);
        }
        Op::Alloca { size, .. } => *size = f(*size),
        Op::AtomicRmw { ptr, val, .. } => {
            *ptr = f(*ptr);
            *val = f(*val);
        }
        Op::CmpXchg { ptr, cmp, new, .. } => {
            *ptr = f(*ptr);
            *cmp = f(*cmp);
            *new = f(*new);
        }
        Op::Call { args, .. } => {
            for a in args {
                *a = f(*a);
            }
        }
        Op::Phi(inc) => {
            for (v, _) in inc {
                *v = f(*v);
            }
        }
    }
}

fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl.get(i as usize).copied().flatten() {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

fn apply_repl(air: &mut AirModule, repl: &[Option<V>]) {
    for blk in &mut air.blocks {
        blk.phis.retain(|&p| repl.get(p as usize).copied().flatten().is_none());
        blk.body.retain(|&i| repl.get(i as usize).copied().flatten().is_none());
        blk.term = blk.term.map(|t| match t {
            Term::Ret => Term::Ret,
            Term::RetVal(v) => Term::RetVal(resolve(repl, v)),
            Term::Br(dst) => Term::Br(dst),
            Term::CondBr(c, tr, fl) => Term::CondBr(resolve(repl, c), tr, fl),
        });
    }
    for id in 0..air.insts_len() as u32 {
        if repl.get(id as usize).copied().flatten().is_none() {
            map_op_vals(&mut air.inst_mut(id).op, |v| resolve(repl, v));
        }
    }
}

struct NaturalLoop {
    header: usize,
    preheader: Option<usize>,
    blocks: HashSet<usize>,
}

struct AirDom {
    order: Vec<usize>,
    reached: Vec<bool>,
    preds: Vec<Vec<usize>>,
    idom: Vec<usize>,
    rpo_num: Vec<usize>,
    loop_depth: Vec<u32>,
}

impl AirDom {
    fn compute(air: &AirModule) -> Self {
        let n = air.blocks.len();
        let mut seen = vec![false; n];
        let mut post = Vec::with_capacity(n);
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            let succs = succs_of(air.blocks[b].term);
            match succs.get(k).copied().flatten() {
                Some(s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    if k < 2 && succs[k].is_some() {
                        continue;
                    }
                    if k >= 2 || succs[k].is_none() {
                        post.push(b);
                        stack.pop();
                    }
                }
            }
        }
        post.reverse();
        let order = post;
        let mut rpo_num = vec![usize::MAX; n];
        for (i, &b) in order.iter().enumerate() {
            rpo_num[b] = i;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for s in succs_of(air.blocks[b].term).into_iter().flatten() {
                preds[s].push(b);
            }
        }
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while rpo_num[x] > rpo_num[y] {
                            x = idom[x];
                        }
                        while rpo_num[y] > rpo_num[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut dom = Self {
            order,
            reached: seen,
            preds,
            idom,
            rpo_num,
            loop_depth: vec![0; n],
        };
        let loops = dom.natural_loops(air);
        for lp in &loops {
            for &b in &lp.blocks {
                dom.loop_depth[b] = dom.loop_depth[b].saturating_add(1);
            }
        }
        dom
    }

    fn dominates(&self, a: usize, mut b: usize) -> bool {
        if self.rpo_num[a] == usize::MAX || self.rpo_num[b] == usize::MAX {
            return false;
        }
        loop {
            if a == b {
                return true;
            }
            let next = self.idom[b];
            if next == usize::MAX || next == b || self.rpo_num[a] > self.rpo_num[b] {
                return false;
            }
            b = next;
        }
    }

    fn lca(&self, mut a: usize, mut b: usize) -> usize {
        while a != b {
            while self.rpo_num[a] > self.rpo_num[b] {
                a = self.idom[a];
            }
            while self.rpo_num[b] > self.rpo_num[a] {
                b = self.idom[b];
            }
        }
        a
    }

    fn natural_loops(&self, air: &AirModule) -> Vec<NaturalLoop> {
        let mut by_header: HashMap<usize, HashSet<usize>> = HashMap::new();
        for &tail in &self.order {
            for hdr in succs_of(air.blocks[tail].term).into_iter().flatten() {
                if !self.dominates(hdr, tail) {
                    continue;
                }
                let set = by_header.entry(hdr).or_insert_with(|| {
                    let mut s = HashSet::new();
                    s.insert(hdr);
                    s
                });
                let mut stack = vec![tail];
                while let Some(cur) = stack.pop() {
                    if set.insert(cur) {
                        for &p in &self.preds[cur] {
                            if !set.contains(&p) {
                                stack.push(p);
                            }
                        }
                    }
                }
            }
        }
        let mut loops: Vec<NaturalLoop> = by_header
            .into_iter()
            .map(|(header, blocks)| {
                let mut outside = self.preds[header]
                    .iter()
                    .copied()
                    .filter(|p| !blocks.contains(p));
                let preheader = match (outside.next(), outside.next()) {
                    (Some(pre), None)
                        if matches!(air.blocks[pre].term, Some(Term::Br(h)) if h == header) =>
                    {
                        Some(pre)
                    }
                    _ => None,
                };
                NaturalLoop { header, preheader, blocks }
            })
            .collect();
        loops.sort_by_key(|l| l.blocks.len());
        loops
    }
}

fn is_pure_dceable(air: &AirModule, id: u32) -> bool {
    let inst = air.inst(id);
    match &inst.op {
        Op::Bin { .. }
        | Op::Cast { .. }
        | Op::Cmp { .. }
        | Op::Select { .. }
        | Op::ExtractElement { .. }
        | Op::InsertElement { .. }
        | Op::ExtractValue { .. }
        | Op::InsertValue { .. }
        | Op::Gep { .. }
        | Op::Phi(_) => true,
        Op::Load { ptr, volatile: false, .. } => air.is_addrspace2_ptr(*ptr),
        Op::Call { func, .. } => matches!(air.funcs()[*func as usize].param_attr, 3 | 4),
        _ => false,
    }
}

fn is_stall_inst(air: &AirModule, id: u32) -> bool {
    let Op::Call { func, .. } = air.inst(id).op else { return false };
    let name = air.funcs()[func as usize].name.as_str();
    name.starts_with("air.next_intersection_query")
        || name.starts_with("air.intersect.")
        || name.starts_with("air.sample_texture_")
        || name.starts_with("air.sample_compare_")
        || name.starts_with("air.gather_texture_")
        || name.starts_with("air.read_texture_")
        || name == "air.wg.barrier"
}

fn is_tex_stall(air: &AirModule, id: u32) -> bool {
    let Op::Call { func, .. } = air.inst(id).op else { return false };
    let name = air.funcs()[func as usize].name.as_str();
    name.starts_with("air.sample_texture_")
        || name.starts_with("air.sample_compare_")
        || name.starts_with("air.gather_texture_")
        || name.starts_with("air.read_texture_")
}

fn is_heavy_stall(air: &AirModule, id: u32) -> bool {
    let Op::Call { func, .. } = air.inst(id).op else { return false };
    let name = air.funcs()[func as usize].name.as_str();
    name.starts_with("air.next_intersection_query") || name.starts_with("air.intersect.") || name == "air.wg.barrier"
}

fn is_arg_rooted_ptr(air: &AirModule, mut v: V) -> bool {
    for _ in 0..8 {
        match v {
            V::Arg(_) => return true,
            V::Inst(id) => match &air.inst(id).op {
                Op::Cast { op: CastOp::Bitcast, v: inner } => v = *inner,
                Op::Gep { ptr, .. } => v = *ptr,
                _ => return false,
            },
            _ => return false,
        }
    }
    false
}

/// Folds constant scalar `zext`/`sext`/`trunc`/`bitcast` (i1..i64 and float).
fn fold_const_cast(air: &mut AirModule, op: CastOp, v: V, dst_ty: super::bitcode::Ty) -> Option<V> {
    let src_ty = air.value_ty(v)?;
    let src_def = air.type_def(src_ty).clone();
    let dst_def = air.type_def(dst_ty).clone();
    match (op, src_def, dst_def) {
        (CastOp::ZExt, TypeDef::Int(sb), TypeDef::Int(db)) if sb > 0 && sb < db && db <= 64 => {
            let n = air.const_int(v)? as u64;
            let mask = if sb == 64 { u64::MAX } else { (1u64 << sb) - 1 };
            Some(air.const_val(dst_ty, super::bitcode::Const::Int((n & mask) as i64)))
        }
        (CastOp::SExt, TypeDef::Int(sb), TypeDef::Int(db)) if sb > 0 && sb < db && db <= 64 => {
            let n = air.const_int(v)? as u64;
            let shift = 64 - sb;
            let sext = ((n << shift) as i64) >> shift;
            Some(air.const_val(dst_ty, super::bitcode::Const::Int(sext)))
        }
        (CastOp::Trunc, TypeDef::Int(sb), TypeDef::Int(db)) if db > 0 && db < sb && sb <= 64 => {
            let n = air.const_int(v)? as u64;
            let mask = (1u64 << db) - 1;
            Some(air.const_val(dst_ty, super::bitcode::Const::Int((n & mask) as i64)))
        }
        (CastOp::Bitcast, TypeDef::Int(32), TypeDef::Float) => {
            let bits = air.const_int(v)? as u32;
            Some(air.c_f32(bits))
        }
        (CastOp::Bitcast, TypeDef::Float, TypeDef::Int(32)) => {
            let bits = air.const_f32(v)?;
            Some(air.c_i32(bits as i32))
        }
        _ => None,
    }
}

/// Pass A: peepholes (identity/double casts, const-cast folding, single-use
/// `load float <-> i32` + `bitcast` folding, zero/chained constant byte GEPs,
/// trivial single-value phis).
fn peephole(air: &mut AirModule, fast_math: u64) -> bool {
    let dom = AirDom::compute(air);
    let n_insts = air.insts_len();
    let mut use_count = vec![0u32; n_insts];
    for &b in &dom.order {
        for &id in air.blocks[b].phis.iter().chain(&air.blocks[b].body) {
            for_each_op_val(&air.inst(id).op, |v| {
                if let V::Inst(u) = v {
                    use_count[u as usize] = use_count[u as usize].saturating_add(1);
                }
            });
        }
        match air.blocks[b].term {
            Some(Term::CondBr(V::Inst(c), ..)) | Some(Term::RetVal(V::Inst(c))) => {
                use_count[c as usize] = use_count[c as usize].saturating_add(1);
            }
            _ => {}
        }
    }

    let mut repl: Vec<Option<V>> = vec![None; n_insts];
    let mut changed = false;

    for &b in &dom.order {
        let phis = air.blocks[b].phis.clone();
        for p in phis {
            let Op::Phi(inc) = &air.inst(p).op else { continue };
            let mut one = None;
            let mut same = true;
            for &(v, _) in inc {
                let v = resolve(&repl, v);
                if v == V::Inst(p) {
                    continue;
                }
                match one {
                    None => one = Some(v),
                    Some(o) if o == v => {}
                    Some(_) => {
                        same = false;
                        break;
                    }
                }
            }
            if let (true, Some(v)) = (same, one) {
                repl[p as usize] = Some(v);
                changed = true;
            }
        }

        let body = air.blocks[b].body.clone();
        for id in body {
            map_op_vals(&mut air.inst_mut(id).op, |v| resolve(&repl, v));
            let ty = air.inst(id).ty;
            let op_snap = air.inst(id).op.clone();
            let simple = match op_snap {
                Op::Cast { op: cop @ (CastOp::ZExt | CastOp::SExt | CastOp::Trunc | CastOp::Bitcast), v }
                    if matches!(v, V::Const(_)) =>
                {
                    fold_const_cast(air, cop, v, ty)
                }
                Op::Cast { op: CastOp::Bitcast, v } => {
                    if air.value_ty(v) == Some(ty) {
                        Some(v)
                    } else if let V::Inst(inner) = v
                        && let Op::Cast { op: CastOp::Bitcast, v: orig } = air.inst(inner).op
                        && air.value_ty(orig) == Some(ty)
                    {
                        Some(orig)
                    } else if let V::Inst(inner) = v
                        && use_count[inner as usize] == 1
                        && let Op::Load { ptr, align_log2, volatile: false } = air.inst(inner).op
                        && let inner_ty = air.inst(inner).ty
                        && matches!(
                            (air.type_def(inner_ty), air.type_def(ty)),
                            (TypeDef::Float, TypeDef::Int(32)) | (TypeDef::Int(32), TypeDef::Float)
                        )
                        && let Some(space) = air.ptr_space(ptr)
                        && let Some(pos) = air.blocks[b].body.iter().position(|&k| k == inner)
                    {
                        let new_pty = air.ptr(ty, space);
                        let bc_id = air.new_inst(new_pty, Op::Cast { op: CastOp::Bitcast, v: ptr });
                        air.blocks[b].body.insert(pos, bc_id);
                        air.inst_mut(inner).ty = ty;
                        air.inst_mut(inner).op =
                            Op::Load { ptr: V::Inst(bc_id), align_log2, volatile: false };
                        use_count[inner as usize] = use_count[id as usize];
                        changed = true;
                        Some(V::Inst(inner))
                    } else {
                        None
                    }
                }
                Op::Cast { op: CastOp::Trunc, v: V::Inst(inner) } => {
                    if let Op::Cast { op: CastOp::ZExt | CastOp::SExt, v: orig } =
                        air.inst(inner).op
                        && air.value_ty(orig) == Some(ty)
                    {
                        Some(orig)
                    } else {
                        None
                    }
                }
                Op::Cast { op: CastOp::FpTrunc, v: V::Inst(inner) } if fast_math != 0 => {
                    if let Op::Cast { op: CastOp::FpExt, v: orig } = air.inst(inner).op
                        && air.value_ty(orig) == Some(ty)
                    {
                        Some(orig)
                    } else {
                        None
                    }
                }
                Op::Gep { inbounds, pointee, ptr, indices } => {
                    if indices.len() == 1
                        && air.const_int(indices[0]) == Some(0)
                        && air.value_ty(ptr) == Some(ty)
                    {
                        Some(ptr)
                    } else if indices.len() == 1
                        && matches!(air.type_def(pointee), TypeDef::Int(8))
                        && let Some(k2) = air.const_int(indices[0])
                        && let V::Inst(inner) = ptr
                        && let Op::Gep {
                            inbounds: ib2,
                            pointee: p2,
                            ptr: base,
                            indices: idx2,
                        } = &air.inst(inner).op
                        && idx2.len() == 1
                        && matches!(air.type_def(*p2), TypeDef::Int(8))
                        && let Some(k1) = air.const_int(idx2[0])
                    {
                        let sum = k1.saturating_add(k2);
                        let base = *base;
                        let ib = inbounds && *ib2;
                        if sum == 0 && air.value_ty(base) == Some(ty) {
                            Some(base)
                        } else {
                            let csum = air.c_i64(sum);
                            air.inst_mut(id).op = Op::Gep {
                                inbounds: ib,
                                pointee,
                                ptr: base,
                                indices: vec![csum],
                            };
                            changed = true;
                            None
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(r) = simple {
                repl[id as usize] = Some(r);
                changed = true;
            }
        }
    }
    if changed {
        apply_repl(air, &repl);
    }
    changed
}

fn half_src(air: &mut AirModule, v: V) -> Option<(V, bool)> {
    if let V::Inst(id) = v
        && let Op::Cast { op: CastOp::FpExt, v: src } = air.inst(id).op
        && air.value_ty(src).is_some_and(|t| matches!(air.type_def(t), TypeDef::Half))
    {
        return Some((src, true));
    }
    let bits = air.const_f32(v)?;
    let h = exact_f16_bits(bits)?;
    Some((air.c_f16(h), false))
}

fn is_half_ty(air: &AirModule, v: V) -> bool {
    air.value_ty(v)
        .is_some_and(|t| matches!(air.type_def(t), TypeDef::Half))
}

fn can_narrow_chain(air: &AirModule, id: u32, total_uses: &[u32], depth: u32) -> bool {
    if depth == 0 {
        return false;
    }
    let is_src = |v: V| -> bool {
        if let V::Inst(i) = v {
            if matches!(air.inst(i).op, Op::Cast { op: CastOp::FpExt, v: s } if is_half_ty(air, s)) {
                return true;
            }
            return total_uses[i as usize] == 1 && can_narrow_chain(air, i, total_uses, depth - 1);
        }
        air.const_f32(v).and_then(exact_f16_bits).is_some()
    };
    let has_ext = |v: V| -> bool {
        if let V::Inst(i) = v {
            return matches!(air.inst(i).op, Op::Cast { op: CastOp::FpExt, v: s } if is_half_ty(air, s))
                || (total_uses[i as usize] == 1 && can_narrow_chain(air, i, total_uses, depth - 1));
        }
        false
    };
    match &air.inst(id).op {
        Op::Bin { op: BinOp::Add | BinOp::Sub | BinOp::Mul, a, b, .. } => {
            is_src(*a) && is_src(*b) && (has_ext(*a) || has_ext(*b))
        }
        Op::Call { func, args } => match (air.funcs()[*func as usize].name.as_str(), args.as_slice()) {
            ("air.fma.f32", &[a, b, c]) => {
                is_src(a) && is_src(b) && is_src(c) && (has_ext(a) || has_ext(b) || has_ext(c))
            }
            ("air.fast_fabs.f32" | "air.fabs.f32" | "air.fast_saturate.f32" | "air.saturate.f32", &[a]) => {
                has_ext(a)
            }
            ("air.fast_fmin.f32" | "air.fmin.f32" | "air.fast_fmax.f32" | "air.fmax.f32", &[a, b]) => {
                is_src(a) && is_src(b) && (has_ext(a) || has_ext(b))
            }
            _ => false,
        },
        Op::Select { t, f, .. } => is_src(*t) && is_src(*f) && (has_ext(*t) || has_ext(*f)),
        _ => false,
    }
}

/// Pass B: precision-safe native `half` narrowing for comparisons, selects,
/// `fabs`/`saturate`/`fmin`/`fmax`, and (`fast_math != 0`) `fadd`/`fsub`/`fmul`/`fneg`/`fma`
/// whose uses are exclusively `fptrunc float -> half`.
fn narrow_half(air: &mut AirModule, fast_math: u64) -> bool {
    let dom = AirDom::compute(air);
    let has_any_half = (0..air.insts_len() as u32).any(|id| {
        matches!(air.type_def(air.inst(id).ty), TypeDef::Half)
            || matches!(air.inst(id).op, Op::Cast { op: CastOp::FpExt, v } if is_half_ty(air, v))
    });
    if !has_any_half {
        return false;
    }

    let n = air.insts_len();
    let mut total_uses = vec![0u32; n];
    let mut trunc_uses = vec![0u32; n];
    for &b in &dom.order {
        for &id in air.blocks[b].phis.iter().chain(&air.blocks[b].body) {
            let is_half_trunc = matches!(air.inst(id).op, Op::Cast { op: CastOp::FpTrunc, .. })
                && matches!(air.type_def(air.inst(id).ty), TypeDef::Half);
            for_each_op_val(&air.inst(id).op, |v| {
                if let V::Inst(u) = v {
                    total_uses[u as usize] = total_uses[u as usize].saturating_add(1);
                    if is_half_trunc {
                        trunc_uses[u as usize] = trunc_uses[u as usize].saturating_add(1);
                    }
                }
            });
        }
        match air.blocks[b].term {
            Some(Term::CondBr(V::Inst(c), ..)) | Some(Term::RetVal(V::Inst(c))) => {
                total_uses[c as usize] = total_uses[c as usize].saturating_add(1);
            }
            _ => {}
        }
    }

    let ht = air.half();
    let mut narrowed = vec![false; n];
    let mut repl: Vec<Option<V>> = vec![None; n];
    let mut changed = false;

    for &b in &dom.order {
        let body = air.blocks[b].body.clone();
        for id in body {
            let op_snap = air.inst(id).op.clone();
            let ty = air.inst(id).ty;
            match op_snap {
                // Bit-exact: fcmp of two fpext(half) values.
                Op::Cmp { pred, a, b: rhs } if pred <= 15 => {
                    let a_is_f32 = air
                        .value_ty(a)
                        .is_some_and(|t| matches!(air.type_def(t), TypeDef::Float));
                    let b_is_f32 = air
                        .value_ty(rhs)
                        .is_some_and(|t| matches!(air.type_def(t), TypeDef::Float));
                    if a_is_f32
                        && b_is_f32
                        && let (Some((ha, ea)), Some((hb, eb))) =
                            (half_src(air, a), half_src(air, rhs))
                        && (ea || eb)
                    {
                        air.inst_mut(id).op = Op::Cmp { pred, a: ha, b: hb };
                        changed = true;
                    }
                }
                // Bit-exact: fptrunc(select / fabs / saturate / fmin / fmax) -> half.
                // Also handles chained narrowable f32 ops (e.g. fma -> sat -> fptrunc)
                // by rewriting `op` only when every input is already `half_src` OR a
                // single-use narrowable f32 op (under `fast_math`).
                Op::Cast { op: CastOp::FpTrunc, v: V::Inst(x) }
                    if matches!(air.type_def(ty), TypeDef::Half) =>
                {
                    let xop = air.inst(x).op.clone();
                    match xop {
                        Op::Select { cond, t, f } => {
                            if let (Some((ht_v, et)), Some((hf_v, ef))) =
                                (half_src(air, t), half_src(air, f))
                                && (et || ef)
                            {
                                air.inst_mut(id).op = Op::Select { cond, t: ht_v, f: hf_v };
                                changed = true;
                            }
                        }
                        Op::Call { func, args } => {
                            let fname = air.funcs()[func as usize].name.clone();
                            match (fname.as_str(), args.as_slice()) {
                                (
                                    "air.fast_fabs.f32"
                                    | "air.fabs.f32"
                                    | "air.fast_saturate.f32"
                                    | "air.saturate.f32",
                                    &[a0],
                                ) => {
                                    let h0_opt = if let Some((h0, true)) = half_src(air, a0) {
                                        Some(h0)
                                    } else if fast_math != 0
                                        && total_uses[x as usize] == 1
                                        && let V::Inst(a0_id) = a0
                                        && total_uses[a0_id as usize] == 1
                                        && can_narrow_chain(air, a0_id, &total_uses, 4)
                                    {
                                        // Emit `fptrunc a0 -> half` right before `id` and
                                        // let the next round narrow `a0` directly to `half`.
                                        let tr_id = air.new_inst(ht, Op::Cast { op: CastOp::FpTrunc, v: a0 });
                                        if let Some(pos) = air.blocks[b].body.iter().position(|&k| k == id) {
                                            air.blocks[b].body.insert(pos, tr_id);
                                        }
                                        Some(V::Inst(tr_id))
                                    } else {
                                        None
                                    };
                                    if let Some(h0) = h0_opt {
                                        let hname = fname.replacen(".f32", ".f16", 1);
                                        let fn_id =
                                            air.declare_fn(&hname, ht, vec![ht], 3);
                                        air.inst_mut(id).op =
                                            Op::Call { func: fn_id, args: vec![h0] };
                                        changed = true;
                                    }
                                }
                                (
                                    "air.fast_fmin.f32"
                                    | "air.fmin.f32"
                                    | "air.fast_fmax.f32"
                                    | "air.fmax.f32",
                                    &[a0, a1],
                                ) => {
                                    if let (Some((h0, e0)), Some((h1, e1))) =
                                        (half_src(air, a0), half_src(air, a1))
                                        && (e0 || e1)
                                    {
                                        let hname = fname.replacen(".f32", ".f16", 1);
                                        let fn_id =
                                            air.declare_fn(&hname, ht, vec![ht, ht], 3);
                                        air.inst_mut(id).op =
                                            Op::Call { func: fn_id, args: vec![h0, h1] };
                                        changed = true;
                                    }
                                }
                                _ => {}
                            }
                        }
                        _ => {}
                    }
                }
                // fast_math: fadd/fsub/fmul/fma whose ALL uses are fptrunc -> half.
                Op::Bin { op: bop @ (BinOp::Add | BinOp::Sub | BinOp::Mul), a, b: rhs, fast_math: fm }
                    if fast_math != 0
                        && matches!(air.type_def(ty), TypeDef::Float)
                        && total_uses[id as usize] > 0
                        && total_uses[id as usize] == trunc_uses[id as usize] =>
                {
                    let a_neg0 = air.const_f32(a) == Some(0x8000_0000);
                    let src_pair = if bop == BinOp::Sub && a_neg0 {
                        half_src(air, rhs).map(|(hb, eb)| ((air.c_f16(0x8000), false), (hb, eb)))
                    } else {
                        let pa = if let Some(x) = half_src(air, a) {
                            Some(x)
                        } else if let V::Inst(ai) = a
                            && total_uses[ai as usize] == 1
                            && matches!(air.inst(ai).op, Op::Bin { op: BinOp::Sub, a: na, .. } if air.const_f32(na) == Some(0x8000_0000))
                        {
                            let tr_id = air.new_inst(ht, Op::Cast { op: CastOp::FpTrunc, v: a });
                            if let Some(pos) = air.blocks[b].body.iter().position(|&k| k == id) {
                                air.blocks[b].body.insert(pos, tr_id);
                            }
                            Some((V::Inst(tr_id), true))
                        } else {
                            None
                        };
                        let pb = if let Some(x) = half_src(air, rhs) {
                            Some(x)
                        } else if let V::Inst(bi) = rhs
                            && total_uses[bi as usize] == 1
                            && matches!(air.inst(bi).op, Op::Bin { op: BinOp::Sub, a: na, .. } if air.const_f32(na) == Some(0x8000_0000))
                        {
                            let tr_id = air.new_inst(ht, Op::Cast { op: CastOp::FpTrunc, v: rhs });
                            if let Some(pos) = air.blocks[b].body.iter().position(|&k| k == id) {
                                air.blocks[b].body.insert(pos, tr_id);
                            }
                            Some((V::Inst(tr_id), true))
                        } else {
                            None
                        };
                        match (pa, pb) {
                            (Some(x), Some(y)) => Some((x, y)),
                            _ => None,
                        }
                    };
                    if let Some(((ha, ea), (hb, eb))) = src_pair
                        && (ea || eb)
                    {
                        air.inst_mut(id).ty = ht;
                        air.inst_mut(id).op = Op::Bin { op: bop, a: ha, b: hb, fast_math: fm };
                        narrowed[id as usize] = true;
                        changed = true;
                    }
                }
                Op::Call { func, args }
                    if fast_math != 0
                        && matches!(air.type_def(ty), TypeDef::Float)
                        && total_uses[id as usize] > 0
                        && total_uses[id as usize] == trunc_uses[id as usize]
                        && args.len() == 3
                        && air.funcs()[func as usize].name == "air.fma.f32" =>
                {
                    if let (Some((h0, e0)), Some((h1, e1)), Some((h2, e2))) = (
                        half_src(air, args[0]),
                        half_src(air, args[1]),
                        half_src(air, args[2]),
                    ) && (e0 || e1 || e2)
                    {
                        let fma16 = air.declare_fn("air.fma.f16", ht, vec![ht, ht, ht], 3);
                        air.inst_mut(id).ty = ht;
                        air.inst_mut(id).op = Op::Call { func: fma16, args: vec![h0, h1, h2] };
                        narrowed[id as usize] = true;
                        changed = true;
                    }
                }
                _ => {}
            }
        }
    }
    if !changed {
        return false;
    }
    let mut repl_any = false;
    for &b in &dom.order {
        for &id in &air.blocks[b].body {
            if let Op::Cast { op: CastOp::FpTrunc, v: V::Inst(src) } = air.inst(id).op
                && narrowed[src as usize]
                && matches!(air.type_def(air.inst(id).ty), TypeDef::Half)
            {
                repl[id as usize] = Some(V::Inst(src));
                repl_any = true;
            }
        }
    }
    if repl_any {
        apply_repl(air, &repl);
    }
    true
}

/// Pass C: natural-loop LICM for immutable `addrspace(2)` loads and pure
/// address arithmetic into dedicated `Term::Br(header)` preheaders.
fn licm(air: &mut AirModule) {
    if air.blocks.len() < 2 {
        return;
    }
    let dom = AirDom::compute(air);
    let loops = dom.natural_loops(air);
    if loops.is_empty() {
        return;
    }
    let mut def_bb = vec![usize::MAX; air.insts_len()];
    for &b in &dom.order {
        for &id in air.blocks[b].phis.iter().chain(&air.blocks[b].body) {
            def_bb[id as usize] = b;
        }
    }
    for lp in loops {
        let Some(pre) = lp.preheader else { continue };
        let mut order_blks: Vec<usize> = dom
            .order
            .iter()
            .copied()
            .filter(|b| lp.blocks.contains(b))
            .collect();
        order_blks.sort_by_key(|&b| (b != lp.header, dom.rpo_num[b]));

        let mut inv: HashSet<u32> = HashSet::new();
        let mut moved: Vec<u32> = Vec::new();
        let mut hoisted_loads = 0u32;
        loop {
            let before = inv.len();
            for &b in &order_blks {
                for &id in &air.blocks[b].body {
                    if inv.contains(&id) {
                        continue;
                    }
                    let hoistable = match &air.inst(id).op {
                        Op::Gep { .. }
                        | Op::Cast { .. }
                        | Op::Cmp { .. }
                        | Op::Select { .. }
                        | Op::ExtractElement { .. }
                        | Op::InsertElement { .. }
                        | Op::ExtractValue { .. }
                        | Op::InsertValue { .. } => true,
                        Op::Bin { op, b: rhs, .. } => {
                            if matches!(
                                op,
                                BinOp::UDiv | BinOp::SDiv | BinOp::URem | BinOp::SRem
                            ) {
                                air.const_int(*rhs).is_some_and(|k| k != 0)
                            } else {
                                true
                            }
                        }
                        Op::Load { ptr, volatile: false, .. } => {
                            hoisted_loads < 32
                                && air.is_addrspace2_ptr(*ptr)
                                && (b == lp.header || is_arg_rooted_ptr(air, *ptr))
                        }
                        Op::Call { func, .. } => {
                            let f = &air.funcs()[*func as usize];
                            f.param_attr == 3
                                && (b == lp.header
                                    || f.name == "llvm.umin.i32"
                                    || f.name == "air.fast_fmax.f32"
                                    || f.name == "air.fmax.f32"
                                    || f.name == "air.fast_fmin.f32"
                                    || f.name == "air.fmin.f32")
                        }
                        _ => false,
                    };
                    if !hoistable {
                        continue;
                    }
                    let mut ok = true;
                    for_each_op_val(&air.inst(id).op, |v| {
                        if let V::Inst(op) = v {
                            if inv.contains(&op) {
                                return;
                            }
                            let db = def_bb[op as usize];
                            if db == usize::MAX
                                || lp.blocks.contains(&db)
                                || (db != pre && !dom.dominates(db, pre))
                            {
                                ok = false;
                            }
                        }
                    });
                    if ok {
                        if matches!(air.inst(id).op, Op::Load { .. }) {
                            hoisted_loads += 1;
                        }
                        inv.insert(id);
                        moved.push(id);
                    }
                }
            }
            if inv.len() == before {
                break;
            }
        }
        if moved.is_empty() {
            continue;
        }
        for &b in &order_blks {
            air.blocks[b].body.retain(|id| !inv.contains(id));
        }
        for &id in &moved {
            def_bb[id as usize] = pre;
        }
        air.blocks[pre].body.extend(moved);
    }
}

fn is_sinkable(air: &AirModule, id: u32) -> bool {
    match &air.inst(id).op {
        Op::Gep { .. }
        | Op::Cast { .. }
        | Op::ExtractElement { .. }
        | Op::ExtractValue { .. }
        | Op::Cmp { .. }
        | Op::Select { .. } => true,
        Op::Bin { op, b: rhs, .. } => {
            if matches!(op, BinOp::UDiv | BinOp::SDiv | BinOp::URem | BinOp::SRem) {
                air.const_int(*rhs).is_some_and(|k| k != 0)
            } else {
                true
            }
        }
        Op::Load { ptr, volatile: false, .. } => air.is_addrspace2_ptr(*ptr),
        Op::Call { func, .. } => air.funcs()[*func as usize].param_attr == 3,
        _ => false,
    }
}

/// Returns topological clone order of a tiny (<= 4 insts) arg-rooted DAG of
/// `Cast::Bitcast`, constant-index `Gep`, and at most one non-volatile
/// `addrspace(2)` `Load`.
fn remat_chain(air: &AirModule, root_id: u32) -> Option<Vec<u32>> {
    fn visit(
        air: &AirModule,
        id: u32,
        seen: &mut HashSet<u32>,
        out: &mut Vec<u32>,
        loads: &mut u32,
    ) -> bool {
        if seen.contains(&id) {
            return true;
        }
        if out.len() >= 4 {
            return false;
        }
        let ok = match &air.inst(id).op {
            Op::Cast { op: CastOp::Bitcast, v } => match *v {
                V::Arg(_) | V::Const(_) => true,
                V::Inst(inner) => visit(air, inner, seen, out, loads),
                _ => false,
            },
            Op::Gep { ptr, indices, .. } => {
                if !indices.iter().all(|&ix| air.const_int(ix).is_some()) {
                    return false;
                }
                match *ptr {
                    V::Arg(_) | V::Const(_) => true,
                    V::Inst(inner) => visit(air, inner, seen, out, loads),
                    _ => false,
                }
            }
            Op::Load { ptr, volatile: false, .. } if air.is_addrspace2_ptr(*ptr) => {
                if *loads >= 1 {
                    return false;
                }
                *loads += 1;
                match *ptr {
                    V::Arg(_) | V::Const(_) => true,
                    V::Inst(inner) => visit(air, inner, seen, out, loads),
                    _ => false,
                }
            }
            _ => false,
        };
        if !ok || out.len() >= 4 {
            return false;
        }
        seen.insert(id);
        out.push(id);
        true
    }
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(4);
    let mut loads = 0u32;
    if visit(air, root_id, &mut seen, &mut out, &mut loads) {
        Some(out)
    } else {
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct AddrKey {
    base_ptr: V,
    dyn_i32: Option<V>,
}

/// Decomposes an `addrspace(1)` pointer into `(base_ptr, dyn_i32_base, const_byte_off)`
/// through `Bitcast`, byte `Gep`, `ZExt(Add(dyn, c))`, and `ZExt(dyn)`.
fn decompose_as1_addr(air: &AirModule, mut p: V) -> Option<(AddrKey, i64)> {
    let mut off = 0i64;
    let mut dyn_i32: Option<V> = None;
    for _ in 0..8 {
        let V::Inst(id) = p else { break };
        match &air.inst(id).op {
            Op::Cast { op: CastOp::Bitcast, v } => {
                p = *v;
            }
            Op::Gep { pointee, ptr, indices, .. }
                if indices.len() == 1 && matches!(air.type_def(*pointee), TypeDef::Int(8)) =>
            {
                let idx = indices[0];
                if let Some(k) = air.const_int(idx) {
                    off = off.checked_add(k)?;
                    p = *ptr;
                } else if dyn_i32.is_none()
                    && let V::Inst(zi) = idx
                    && let Op::Cast { op: CastOp::ZExt, v: zv } = air.inst(zi).op
                    && air.value_ty(zv).is_some_and(|t| matches!(air.type_def(t), TypeDef::Int(32)))
                {
                    if let V::Inst(ai) = zv
                        && let Op::Bin { op: BinOp::Add, a, b, .. } = air.inst(ai).op
                    {
                        if let Some(k) = air.const_int(b) {
                            off = off.checked_add(k)?;
                            dyn_i32 = Some(a);
                            p = *ptr;
                        } else if let Some(k) = air.const_int(a) {
                            off = off.checked_add(k)?;
                            dyn_i32 = Some(b);
                            p = *ptr;
                        } else {
                            dyn_i32 = Some(zv);
                            p = *ptr;
                        }
                    } else {
                        dyn_i32 = Some(zv);
                        p = *ptr;
                    }
                } else {
                    break;
                }
            }
            Op::Gep { pointee, ptr, indices, .. }
                if indices.len() == 1 && matches!(air.type_def(*pointee), TypeDef::Int(32) | TypeDef::Float) =>
            {
                let idx = indices[0];
                if let Some(k) = air.const_int(idx) {
                    off = off.checked_add(k.checked_mul(4)?)?;
                    p = *ptr;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    Some((AddrKey { base_ptr: p, dyn_i32 }, off))
}

fn is_as1_aliasing_barrier(air: &AirModule, id: u32) -> bool {
    match &air.inst(id).op {
        Op::Store { ptr, .. } => matches!(air.ptr_space(*ptr), Some(0 | 1) | None),
        Op::AtomicRmw { .. } | Op::CmpXchg { .. } => true,
        Op::Call { func, .. } => {
            let f = &air.funcs()[*func as usize];
            if f.name == "air.wg.barrier"
                || f.name.starts_with("air.next_intersection_query")
                || f.name.starts_with("air.intersect.")
                || f.name.contains("atomic")
                || f.name.starts_with("air.write_texture_")
            {
                return true;
            }
            !matches!(f.param_attr, 3 | 4)
        }
        _ => false,
    }
}

/// Pass C2: per-block coalescing of consecutive 4-byte non-volatile `addrspace(1)`
/// scalar loads (`float` or `i32`, `align >= 4`) into a single `<2/3/4 x float|i32>`
/// load (`align_log2 = 2`, i.e., align 4 — never 16!) placed at the earliest load.
fn coalesce_loads(air: &mut AirModule) -> bool {
    let mut repl: Vec<Option<V>> = vec![None; air.insts_len()];
    let mut changed = false;

    for b in 0..air.blocks.len() {
        let body = air.blocks[b].body.clone();
        // Split basic block into alias-free segments.
        let mut segs: Vec<Vec<(u32, AddrKey, i64, bool, super::bitcode::Ty)>> = Vec::new();
        let mut cur: Vec<(u32, AddrKey, i64, bool, super::bitcode::Ty)> = Vec::new();
        for id in body {
            if is_as1_aliasing_barrier(air, id) {
                if cur.len() >= 2 {
                    segs.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
                continue;
            }
            if let Op::Load { ptr, align_log2, volatile: false } = air.inst(id).op
                && align_log2 >= 2
                && air.ptr_space(ptr) == Some(1)
                && matches!(air.type_def(air.inst(id).ty), TypeDef::Float | TypeDef::Int(32))
                && let Some((key, off)) = decompose_as1_addr(air, ptr)
                && let Some(is_f32) = match air.type_def(air.inst(id).ty) {
                    TypeDef::Float => Some(true),
                    TypeDef::Int(32) => Some(false),
                    _ => None,
                }
            {
                cur.push((id, key, off, is_f32, air.inst(id).ty));
            }
        }
        if cur.len() >= 2 {
            segs.push(cur);
        }

        for seg in segs {
            let mut by_key: HashMap<AddrKey, Vec<(u32, i64, bool, super::bitcode::Ty)>> = HashMap::new();
            for (id, key, off, is_f32, ty) in seg {
                by_key.entry(key).or_default().push((id, off, is_f32, ty));
            }
            let pos_map: HashMap<u32, usize> = air.blocks[b]
                .body
                .iter()
                .enumerate()
                .map(|(i, &id)| (id, i))
                .collect();

            let mut groups: Vec<(usize, Vec<(u32, i64, bool, super::bitcode::Ty)>)> = Vec::new();
            for mut list in by_key.into_values() {
                if list.len() < 2 {
                    continue;
                }
                // Deduplicate exact same offset (keep earliest), then sort by byte offset.
                list.sort_by_key(|&(id, off, _, _)| (off, *pos_map.get(&id).unwrap_or(&usize::MAX)));
                list.dedup_by_key(|entry| entry.1);
                let mut i = 0usize;
                while i < list.len() {
                    let mut run = vec![list[i]];
                    let mut j = i + 1;
                    while j < list.len() && run.len() < 4 && list[j].1 == run.last().unwrap().1 + 4 {
                        run.push(list[j]);
                        j += 1;
                    }
                    if run.len() >= 2 {
                        let earliest_pos = run
                            .iter()
                            .filter_map(|&(id, _, _, _)| pos_map.get(&id).copied())
                            .min()
                            .unwrap_or(usize::MAX);
                        groups.push((earliest_pos, run));
                    }
                    i = j;
                }
            }
            // Apply in descending body position order so earlier indices stay valid.
            groups.sort_by(|a, b| b.0.cmp(&a.0));
            for (_, run) in groups {
                let Some(earliest_id) = run
                    .iter()
                    .min_by_key(|&&(id, _, _, _)| {
                        air.blocks[b].body.iter().position(|&x| x == id).unwrap_or(usize::MAX)
                    })
                    .map(|&(id, _, _, _)| id)
                else {
                    continue;
                };
                let Some(ins_pos) = air.blocks[b].body.iter().position(|&x| x == earliest_id) else {
                    continue;
                };
                // Find the load with the lowest byte offset (first lane's address pointer).
                let first_id = run[0].0;
                let Op::Load { ptr: first_ptr, .. } = air.inst(first_id).op else { continue };
                let f32_votes = run.iter().filter(|x| x.2).count();
                let vec_is_f32 = f32_votes * 2 >= run.len();
                let elem_ty = if vec_is_f32 { air.f32() } else { air.i32() };
                let nlanes = run.len() as u32;
                let vec_ty = air.vec(nlanes, elem_ty);
                let vec_p1 = air.ptr(vec_ty, 1);

                let mut to_insert = Vec::with_capacity(2 + run.len() * 2);
                let base_ptr = if first_id != earliest_id {
                    // `first_ptr` might be defined AFTER `earliest_id`; recompute offset from `earliest_id` if needed.
                    let earliest_pos = ins_pos;
                    let first_pos = air.blocks[b].body.iter().position(|&x| x == first_id).unwrap_or(earliest_pos);
                    if first_pos > earliest_pos {
                        let delta = run[0].1 - run.iter().find(|x| x.0 == earliest_id).unwrap().1;
                        let Op::Load { ptr: e_ptr, .. } = air.inst(earliest_id).op else { continue };
                        let i8t = air.i8();
                        let i8_p1 = air.ptr(i8t, 1);
                        let e_i8 = air.new_inst(i8_p1, Op::Cast { op: CastOp::Bitcast, v: e_ptr });
                        let d_c = air.c_i64(delta);
                        let g_i8 = air.new_inst(
                            i8_p1,
                            Op::Gep { inbounds: true, pointee: i8t, ptr: V::Inst(e_i8), indices: vec![d_c] },
                        );
                        to_insert.push(e_i8);
                        to_insert.push(g_i8);
                        V::Inst(g_i8)
                    } else {
                        first_ptr
                    }
                } else {
                    first_ptr
                };

                let vptr = air.new_inst(vec_p1, Op::Cast { op: CastOp::Bitcast, v: base_ptr });
                // CRITICAL: align_log2 = 2 (align 4) — NEVER align 16 on arbitrary byte offsets!
                let vld = air.new_inst(vec_ty, Op::Load { ptr: V::Inst(vptr), align_log2: 2, volatile: false });
                to_insert.push(vptr);
                to_insert.push(vld);
                for (lane_i, &(old_id, _, lane_f32, lane_ty)) in run.iter().enumerate() {
                    let ci = air.c_i32(lane_i as i32);
                    let ext = air.new_inst(elem_ty, Op::ExtractElement { vec: V::Inst(vld), idx: ci });
                    to_insert.push(ext);
                    if lane_f32 != vec_is_f32 {
                        let bc = air.new_inst(lane_ty, Op::Cast { op: CastOp::Bitcast, v: V::Inst(ext) });
                        to_insert.push(bc);
                        repl[old_id as usize] = Some(V::Inst(bc));
                    } else {
                        repl[old_id as usize] = Some(V::Inst(ext));
                    }
                }
                for (k, nid) in to_insert.into_iter().enumerate() {
                    air.blocks[b].body.insert(ins_pos + k, nid);
                }
                changed = true;
            }
        }
    }
    if changed {
        apply_repl(air, &repl);
    }
    changed
}

/// Pass D: dom-tree & post-stall sinking + bounded rematerialization of cheap
/// `addrspace(2)` chains across `air.next_intersection_query*`, `air.wg.barrier`,
/// and dense texture-stall bursts.
fn shrink_live_ranges(air: &mut AirModule) {
    let dom = AirDom::compute(air);
    let n = air.insts_len();
    let mut def_bb = vec![usize::MAX; n];
    for &b in &dom.order {
        for &id in air.blocks[b].phis.iter().chain(&air.blocks[b].body) {
            def_bb[id as usize] = b;
        }
    }

    // Build effective use-block lists (for Phi incoming `(v, pred)`, use block is `pred`).
    let mut use_blocks: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &b in &dom.order {
        for &p in &air.blocks[b].phis {
            if let Op::Phi(inc) = &air.inst(p).op {
                for &(v, pred) in inc {
                    if let V::Inst(u) = v
                        && dom.reached[pred]
                    {
                        use_blocks[u as usize].push(pred);
                    }
                }
            }
        }
        for &id in &air.blocks[b].body {
            for_each_op_val(&air.inst(id).op, |v| {
                if let V::Inst(u) = v {
                    use_blocks[u as usize].push(b);
                }
            });
        }
        match air.blocks[b].term {
            Some(Term::CondBr(V::Inst(c), ..)) | Some(Term::RetVal(V::Inst(c))) => {
                use_blocks[c as usize].push(b);
            }
            _ => {}
        }
    }

    // Step D1: Reverse RPO, reverse body walk so users sink before operands.
    let mut rev_order = dom.order.clone();
    rev_order.reverse();
    for b in rev_order {
        let body_snap = air.blocks[b].body.clone();
        for id in body_snap.into_iter().rev() {
            if !is_sinkable(air, id) {
                continue;
            }
            let uses = &use_blocks[id as usize];
            if uses.is_empty() {
                continue;
            }
            let mut target = uses[0];
            for &ub in &uses[1..] {
                target = dom.lca(target, ub);
            }
            while dom.loop_depth[target] > dom.loop_depth[b] {
                let next = dom.idom[target];
                if next == target || next == usize::MAX {
                    break;
                }
                target = next;
            }
            if !dom.dominates(b, target) {
                continue;
            }
            if target != b {
                if let Some(cur_pos) = air.blocks[b].body.iter().position(|&x| x == id) {
                    air.blocks[b].body.remove(cur_pos);
                } else {
                    continue;
                }
                let ins_pos = air.blocks[target]
                    .body
                    .iter()
                    .position(|&uid| {
                        let mut hit = false;
                        for_each_op_val(&air.inst(uid).op, |v| {
                            if v == V::Inst(id) {
                                hit = true;
                            }
                        });
                        hit
                    })
                    .unwrap_or(air.blocks[target].body.len());
                air.blocks[target].body.insert(ins_pos, id);
                def_bb[id as usize] = target;
            } else {
                // Intra-block post-stall sinking.
                let Some(cur_pos) = air.blocks[b].body.iter().position(|&x| x == id) else {
                    continue;
                };
                let first_use_pos = air.blocks[b]
                    .body
                    .iter()
                    .enumerate()
                    .skip(cur_pos + 1)
                    .find_map(|(k, &uid)| {
                        let mut hit = false;
                        for_each_op_val(&air.inst(uid).op, |v| {
                            if v == V::Inst(id) {
                                hit = true;
                            }
                        });
                        hit.then_some(k)
                    })
                    .unwrap_or(air.blocks[b].body.len());
                let crosses_stall = air.blocks[b].body[cur_pos + 1..first_use_pos]
                    .iter()
                    .any(|&mid| is_stall_inst(air, mid));
                if crosses_stall && first_use_pos > cur_pos + 1 {
                    air.blocks[b].body.remove(cur_pos);
                    let dest = first_use_pos - 1;
                    air.blocks[b].body.insert(dest, id);
                }
            }
        }
    }

    // Step D2: Bounded rematerialization across heavy stalls (RT/barrier) and
    // dense texture-stall bursts (>= 4 texture stalls in the same block).
    let mut blk_has_heavy = vec![false; air.blocks.len()];
    let mut blk_tex_burst = vec![false; air.blocks.len()];
    let mut any_heavy = false;
    for &b in &dom.order {
        let mut tex_cnt = 0usize;
        for &id in &air.blocks[b].body {
            if is_heavy_stall(air, id) {
                blk_has_heavy[b] = true;
                any_heavy = true;
            }
            if is_tex_stall(air, id) {
                tex_cnt += 1;
            }
        }
        if tex_cnt >= 4 {
            blk_tex_burst[b] = true;
            any_heavy = true;
        }
    }
    if !any_heavy {
        return;
    }

    let is_remat_stall = |air: &AirModule, b: usize, id: u32| -> bool {
        is_heavy_stall(air, id) || (blk_tex_burst[b] && is_tex_stall(air, id))
    };

    let dom_path_has_heavy = |def_b: usize, use_b: usize| -> bool {
        let mut cur = dom.idom[use_b];
        while cur != usize::MAX && cur != def_b {
            if blk_has_heavy[cur] {
                return true;
            }
            let next = dom.idom[cur];
            if next == cur {
                break;
            }
            cur = next;
        }
        false
    };

    let mut total_clones = 0usize;
    const MAX_CLONES: usize = 96;
    let mut clone_cache: HashMap<(usize, u32), V> = HashMap::new();
    for &b in &dom.order {
        if total_clones >= MAX_CLONES {
            break;
        }
        let mut seen_heavy_in_b = false;
        let mut idx = 0usize;
        while idx < air.blocks[b].body.len() {
            if total_clones >= MAX_CLONES {
                break;
            }
            let uid = air.blocks[b].body[idx];
            if is_remat_stall(air, b, uid) {
                seen_heavy_in_b = true;
                idx += 1;
                continue;
            }
            let mut ops_to_remat = Vec::new();
            for_each_op_val(&air.inst(uid).op, |v| {
                if let V::Inst(op) = v {
                    let db = def_bb[op as usize];
                    if db == usize::MAX || dom.loop_depth[b] > dom.loop_depth[db] {
                        return;
                    }
                    let crossed = if db == b {
                        seen_heavy_in_b
                            && air.blocks[b].body[..idx]
                                .iter()
                                .position(|&x| x == op)
                                .is_some_and(|op_pos| {
                                    air.blocks[b].body[op_pos + 1..idx]
                                        .iter()
                                        .any(|&mid| is_remat_stall(air, b, mid))
                                })
                    } else {
                        blk_has_heavy[db] || dom_path_has_heavy(db, b)
                    };
                    if crossed && !ops_to_remat.contains(&op) {
                        ops_to_remat.push(op);
                    }
                }
            });
            if ops_to_remat.is_empty() {
                idx += 1;
                continue;
            }
            let mut remap: HashMap<u32, V> = HashMap::new();
            let mut inserted = 0usize;
            for op in ops_to_remat {
                if total_clones >= MAX_CLONES {
                    break;
                }
                if let Some(&cached) = clone_cache.get(&(b, op)) {
                    remap.insert(op, cached);
                    continue;
                }
                let Some(chain) = remat_chain(air, op) else { continue };
                if total_clones + chain.len() > MAX_CLONES {
                    continue;
                }
                let mut local_map: HashMap<u32, V> = HashMap::new();
                let mut new_ids = Vec::with_capacity(chain.len());
                for old_id in chain {
                    let ty = air.inst(old_id).ty;
                    let mut cloned_op = air.inst(old_id).op.clone();
                    map_op_vals(&mut cloned_op, |v| match v {
                        V::Inst(k) => local_map.get(&k).copied().unwrap_or(v),
                        other => other,
                    });
                    let new_id = air.new_inst(ty, cloned_op);
                    local_map.insert(old_id, V::Inst(new_id));
                    new_ids.push(new_id);
                }
                let cloned_v = *local_map.get(&op).unwrap();
                clone_cache.insert((b, op), cloned_v);
                remap.insert(op, cloned_v);
                total_clones += new_ids.len();
                for nid in new_ids {
                    air.blocks[b].body.insert(idx + inserted, nid);
                    inserted += 1;
                }
            }
            idx += inserted;
            if !remap.is_empty() {
                let target_uid = air.blocks[b].body[idx];
                map_op_vals(&mut air.inst_mut(target_uid).op, |v| match v {
                    V::Inst(k) => remap.get(&k).copied().unwrap_or(v),
                    other => other,
                });
            }
            idx += 1;
        }
    }
}

/// Pass E: conservative dead-code elimination preserving side effects, barriers,
/// convergent ops, and helper-lane ops.
fn dce(air: &mut AirModule) {
    let dom = AirDom::compute(air);
    let mut live = vec![false; air.insts_len()];
    let mut work = Vec::new();
    let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
        if let V::Inst(id) = v
            && !live[id as usize]
        {
            live[id as usize] = true;
            work.push(id);
        }
    };
    for &b in &dom.order {
        for &id in &air.blocks[b].body {
            if !is_pure_dceable(air, id) {
                mark(&mut live, &mut work, V::Inst(id));
            }
        }
        match air.blocks[b].term {
            Some(Term::CondBr(c, ..)) | Some(Term::RetVal(c)) => {
                mark(&mut live, &mut work, c);
            }
            _ => {}
        }
    }
    while let Some(id) = work.pop() {
        for_each_op_val(&air.inst(id).op, |v| mark(&mut live, &mut work, v));
    }
    for (b, blk) in air.blocks.iter_mut().enumerate() {
        if dom.reached[b] {
            blk.phis.retain(|&id| live[id as usize]);
            blk.body.retain(|&id| live[id as usize]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::air::bitcode::AirModule;
    use crate::emit::air::lower::{lower_compute_module_opts, GfxSpec};
    use crate::emit::air::{RootKind, TopAbSlot};
    use crate::emit::bitcode::{Attr, Module as DxModule, Term as DxTerm};

    fn verify_and_dis(tag: &str, bc: &[u8]) -> Option<String> {
        let opt = "/opt/homebrew/opt/llvm/bin/opt";
        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        if !std::path::Path::new(opt).exists() || !std::path::Path::new(dis).exists() {
            return None;
        }
        let tmp = std::env::temp_dir().join(format!("hayt-air-m8-{tag}.bc"));
        std::fs::write(&tmp, bc).unwrap();
        let v = std::process::Command::new(opt)
            .args(["-mtriple=aarch64-apple-macosx", "-passes=verify", "-disable-output"])
            .arg(&tmp)
            .output()
            .unwrap();
        let d = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(
            v.status.success(),
            "{tag} LLVM verify failed: {}",
            String::from_utf8_lossy(&v.stderr)
        );
        assert!(
            d.status.success(),
            "{tag} llvm-dis failed: {}",
            String::from_utf8_lossy(&d.stderr)
        );
        Some(String::from_utf8_lossy(&d.stdout).into_owned())
    }

    #[test]
    fn air_emits_invariant_load_and_argmemonly_attrs_and_skips_umin() {
        let mut m = DxModule::default();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let void_t = m.void();
        let bb = m.new_block();

        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let ch_ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let ch_f = m.function("dx.op.createHandleFromHeap", ch_ty, Some(Attr::ReadNone), false);
        let bh_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let bh_f = m.function("dx.op.createHandleFromBinding", bh_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann_f = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let rbl_ty = m.func_ty(res_i32, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let rbl_f = m.function("dx.op.rawBufferLoad.i32", rbl_ty, Some(Attr::ReadOnly), false);
        let rbs_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let rbs_f = m.function("dx.op.rawBufferStore.i32", rbs_ty, Some(Attr::NoUnwind), false);
        let ab32_ty = m.func_ty(i32t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t]);
        let ab32_f = m.function("dx.op.atomicBinOp.i32", ab32_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c93 = m.i32(93);
        let c78 = m.i32(78);
        let c139 = m.i32(139);
        let c140 = m.i32(140);
        let c216 = m.i32(216);
        let c217 = m.i32(217);
        let c218 = m.i32(218);
        let cmax = m.i32(2_097_151);
        let c1_i8 = m.i8(1);
        let fl = m.bool(false);
        let iu = m.undef(i32t);

        let tid = m.call(bb, tid_f, vec![c93, c0]);
        // Pre-clamped DXIL pattern: select(icmp ugt tid, 2097151, 2097151, tid)
        let gt = m.cmp(bb, 34, tid, cmax);
        let clamped = m.select(bb, gt, cmax, tid);
        let h_raw = m.call(bb, ch_f, vec![c218, clamped, fl, fl]);
        let pk = m.i32(11);
        let p_buf = m.aggregate(props_t, &[pk, c0]);
        let h_srv = m.call(bb, ann_f, vec![c216, h_raw, p_buf]);
        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_uav = m.call(bb, bh_f, vec![c217, uav_bind, c0, fl]);

        let ld = m.call(bb, rbl_f, vec![c139, h_srv, c0, iu, c1_i8, c4]);
        let v = m.extract(bb, ld, 0);
        let old = m.call(bb, ab32_f, vec![c78, h_uav, c0, c0, iu, iu, v]);
        let _ = m.call(bb, rbs_f, vec![c140, h_uav, c4, iu, old, iu, iu, iu, c1_i8, c4]);
        m.terminate(bb, DxTerm::Ret);

        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        let bc = lower_compute_module_opts(&m, [64, 1, 1], &slots, false).expect("lower");
        if let Some(ll) = verify_and_dis("inv_attr_umin", &bc) {
            assert!(ll.contains("!invariant.load"), "missing !invariant.load in:\n{ll}");
            assert!(
                !ll.contains("llvm.umin.i32"),
                "redundant llvm.umin.i32 should be skipped on pre-clamped index:\n{ll}"
            );
            assert!(
                ll.contains("nounwind memory(argmem: readwrite)"),
                "atomic global should carry argmemonly nounwind:\n{ll}"
            );
            // addrspace(1) *source* loads must NOT have !invariant.load
            for line in ll.lines() {
                if line.contains("load ") && line.contains(", ptr addrspace(1)") {
                    assert!(!line.contains("!invariant.load"), "addrspace(1) load must not be invariant: {line}");
                }
            }
        }
        let _ = std::marker::PhantomData::<GfxSpec<'static>>;
    }

    #[test]
    fn air_opt_narrows_half_and_legacy_f16() {
        let mut m = DxModule::default();
        m.fast_math_flags = 1;
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i16t = m.int(16);
        let i32t = m.int(32);
        let f16t = m.half();
        let f32t = m.float();
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let void_t = m.void();
        let bb = m.new_block();

        let bh_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let bh_f = m.function("dx.op.createHandleFromBinding", bh_ty, Some(Attr::ReadNone), false);
        let rbl_ty = m.func_ty(res_i32, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let rbl_f = m.function("dx.op.rawBufferLoad.i32", rbl_ty, Some(Attr::ReadOnly), false);
        let rbs_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let rbs_f = m.function("dx.op.rawBufferStore.i32", rbs_ty, Some(Attr::NoUnwind), false);
        let fma_ty = m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        let fma_f = m.function("dx.op.tertiary.f32", fma_ty, Some(Attr::ReadNone), false);
        let un_ty = m.func_ty(f32t, vec![i32t, f32t]);
        let un_f = m.function("dx.op.unary.f32", un_ty, Some(Attr::ReadNone), false);
        let l16_32_ty = m.func_ty(f32t, vec![i32t, i32t]);
        let l16_32 = m.function("dx.op.legacyF16ToF32", l16_32_ty, Some(Attr::ReadNone), false);
        let l32_16_ty = m.func_ty(i32t, vec![i32t, f32t]);
        let l32_16 = m.function("dx.op.legacyF32ToF16", l32_16_ty, Some(Attr::ReadNone), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c7 = m.i32(7);
        let c46 = m.i32(46);
        let c130 = m.i32(130);
        let c131 = m.i32(131);
        let c139 = m.i32(139);
        let c140 = m.i32(140);
        let c217 = m.i32(217);
        let c1_i8 = m.i8(1);
        let fl = m.bool(false);
        let iu = m.undef(i32t);

        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_uav = m.call(bb, bh_f, vec![c217, uav_bind, c0, fl]);
        let ld = m.call(bb, rbl_f, vec![c139, h_uav, c0, iu, c1_i8, c4]);
        let raw = m.extract(bb, ld, 0);
        let f_in = m.call(bb, l16_32, vec![c131, raw]);
        let two = m.f32(2.0f32.to_bits());
        let one = m.f32(1.0f32.to_bits());
        let fma = m.call(bb, fma_f, vec![c46, f_in, two, one]);
        let sat = m.call(bb, un_f, vec![c7, fma]);
        let back = m.call(bb, l32_16, vec![c130, sat]);
        let _ = m.call(bb, rbs_f, vec![c140, h_uav, c4, iu, back, iu, iu, iu, c1_i8, c4]);
        let _ = (i16t, f16t);
        m.terminate(bb, DxTerm::Ret);

        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        let bc = lower_compute_module_opts(&m, [1, 1, 1], &slots, false).expect("lower half");
        if let Some(ll) = verify_and_dis("half_narrow", &bc) {
            assert!(ll.contains("air.fast_saturate.f16"), "expected air.fast_saturate.f16:\n{ll}");
            assert!(ll.contains("air.fma.f16"), "expected air.fma.f16:\n{ll}");
        }
    }

    #[test]
    fn air_opt_licm_sinking_and_remat() {
        let mut air = AirModule::new();
        let void_ty = air.void();
        let i1_ty = air.i1();
        let i32_ty = air.i32();
        let i64_ty = air.i64();
        let i8_ty = air.i8();
        let i8_p2 = air.ptr(i8_ty, 2);
        let i32_p2 = air.ptr(i32_ty, 2);
        let i32_p1 = air.ptr(i32_ty, 1);
        let top_s = air.opaque("struct.top_level_global_ab");
        let top_p = air.ptr(top_s, 2);
        air.define_entry("main", vec![top_p, i32_p1]);

        let entry = air.add_block();
        let hdr = air.add_block();
        let exit = air.add_block();

        let top_i8 = air.emit(entry, i8_p2, Op::Cast { op: CastOp::Bitcast, v: V::Arg(0) });
        let off4 = air.c_i64(4);
        let g4 = air.emit(entry, i8_p2, Op::Gep { inbounds: true, pointee: i8_ty, ptr: top_i8, indices: vec![off4] });
        let p4 = air.emit(entry, i32_p2, Op::Cast { op: CastOp::Bitcast, v: g4 });
        // Used both BEFORE and AFTER barrier -> rematerialized across barrier!
        let k_both = air.emit(entry, i32_ty, Op::Load { ptr: p4, align_log2: 2, volatile: false });
        // Used ONLY AFTER barrier -> sunk past barrier!
        let off8 = air.c_i64(8);
        let g8 = air.emit(entry, i8_p2, Op::Gep { inbounds: true, pointee: i8_ty, ptr: top_i8, indices: vec![off8] });
        let p8 = air.emit(entry, i32_p2, Op::Cast { op: CastOp::Bitcast, v: g8 });
        let k_post = air.emit(entry, i32_ty, Op::Load { ptr: p8, align_log2: 2, volatile: false });

        air.emit(entry, void_ty, Op::Store { ptr: V::Arg(1), val: k_both, align_log2: 2, volatile: false });
        let wg = air.declare_fn("air.wg.barrier", void_ty, vec![i32_ty, i32_ty], 2);
        let c0 = air.c_i32(0);
        let c1 = air.c_i32(1);
        let c4 = air.c_i32(4);
        air.emit(entry, void_ty, Op::Call { func: wg, args: vec![c0, c1] });
        let sum_e = air.emit(entry, i32_ty, Op::Bin { op: BinOp::Add, a: k_both, b: k_post, fast_math: 0 });
        air.emit(entry, void_ty, Op::Store { ptr: V::Arg(1), val: sum_e, align_log2: 2, volatile: false });
        air.terminate(entry, Term::Br(hdr));

        let iv = air.emit(hdr, i32_ty, Op::Phi(vec![(c0, entry)]));
        // Loop-invariant addrspace(2) load -> hoisted to entry preheader!
        let off12 = air.c_i64(12);
        let g12 = air.emit(hdr, i8_p2, Op::Gep { inbounds: true, pointee: i8_ty, ptr: top_i8, indices: vec![off12] });
        let p12 = air.emit(hdr, i32_p2, Op::Cast { op: CastOp::Bitcast, v: g12 });
        let k_inv = air.emit(hdr, i32_ty, Op::Load { ptr: p12, align_log2: 2, volatile: false });
        let acc = air.emit(hdr, i32_ty, Op::Bin { op: BinOp::Add, a: iv, b: k_inv, fast_math: 0 });
        let next = air.emit(hdr, i32_ty, Op::Bin { op: BinOp::Add, a: iv, b: c1, fast_math: 0 });
        air.emit(hdr, void_ty, Op::Store { ptr: V::Arg(1), val: acc, align_log2: 2, volatile: false });
        let cond = air.emit(hdr, i1_ty, Op::Cmp { pred: 36, a: next, b: c4 });
        air.terminate(hdr, Term::CondBr(cond, hdr, exit));
        air.set_phi_incoming(iv, vec![(c0, entry), (next, hdr)]);
        air.terminate(exit, Term::Ret);
        let _ = i64_ty;

        optimise(&mut air, 0);
        // k_inv (addrspace(2) load in hdr) must have been hoisted into entry.
        let loads_in_hdr = air.blocks[hdr]
            .body
            .iter()
            .filter(|&&id| matches!(air.inst(id).op, Op::Load { .. }))
            .count();
        assert_eq!(loads_in_hdr, 0, "loop-invariant addrspace(2) load should hoist to entry");
        // Verify bitcode + metadata attachments pass LLVM verifier.
        air.finish_kernel_metadata(64, vec![]);
        let bc = air.write();
        if let Some(ll) = verify_and_dis("licm_sink_remat", &bc) {
            let bar_pos = ll.find("call void @air.wg.barrier").expect("barrier present");
            let post_gep_pos = ll.find("getelementptr inbounds i8, ptr addrspace(2) %1, i64 8")
                .or_else(|| ll.find("i64 8"));
            assert!(
                post_gep_pos.is_some_and(|p| p > bar_pos),
                "post-barrier load should sink below air.wg.barrier:\n{ll}"
            );
            assert!(
                ll.matches("i64 4").count() >= 2,
                "both-sides load should rematerialize after barrier:\n{ll}"
            );
            assert!(ll.contains("!invariant.load"), "missing !invariant.load:\n{ll}");
        }
    }

    #[test]
    fn peephole_folds_const_zext_and_load_bitcast() {
        let mut air = AirModule::new();
        let void_ty = air.void();
        let i8_ty = air.i8();
        let i32_ty = air.i32();
        let i64_ty = air.i64();
        let f32_ty = air.f32();
        let i8_p1 = air.ptr(i8_ty, 1);
        let f32_p1 = air.ptr(f32_ty, 1);
        let i32_p1 = air.ptr(i32_ty, 1);
        air.define_entry("main", vec![i8_p1, i32_p1]);
        let bb = air.add_block();
        let c68 = air.c_i32(68);
        let z68 = air.emit(bb, i64_ty, Op::Cast { op: CastOp::ZExt, v: c68 });
        let g = air.emit(bb, i8_p1, Op::Gep { inbounds: true, pointee: i8_ty, ptr: V::Arg(0), indices: vec![z68] });
        let fp = air.emit(bb, f32_p1, Op::Cast { op: CastOp::Bitcast, v: g });
        let lf = air.emit(bb, f32_ty, Op::Load { ptr: fp, align_log2: 2, volatile: false });
        let li = air.emit(bb, i32_ty, Op::Cast { op: CastOp::Bitcast, v: lf });
        air.emit(bb, void_ty, Op::Store { ptr: V::Arg(1), val: li, align_log2: 2, volatile: false });
        air.terminate(bb, Term::Ret);
        optimise(&mut air, 0);
        air.finish_kernel_metadata(32, vec![]);
        let bc = air.write();
        if let Some(ll) = verify_and_dis("d1_peephole", &bc) {
            assert!(!ll.contains("zext i32 68 to i64"), "const zext should fold:\n{ll}");
            assert!(ll.contains("i64 68"), "expected folded i64 68:\n{ll}");
            assert!(ll.contains("load i32, ptr addrspace(1)"), "load float + bitcast i32 should fold:\n{ll}");
        }
    }

    #[test]
    fn coalesce_loads_groups_runs_and_respects_store_barrier() {
        let mut air = AirModule::new();
        let void_ty = air.void();
        let i8_ty = air.i8();
        let i32_ty = air.i32();
        let f32_ty = air.f32();
        let i8_p1 = air.ptr(i8_ty, 1);
        let f32_p1 = air.ptr(f32_ty, 1);
        let i32_p1 = air.ptr(i32_ty, 1);
        air.define_entry("main", vec![i8_p1, i32_p1]);
        let bb = air.add_block();
        let mut vals = Vec::new();
        for off in [0i64, 4, 8, 12] {
            let c = air.c_i64(off);
            let g = air.emit(bb, i8_p1, Op::Gep { inbounds: true, pointee: i8_ty, ptr: V::Arg(0), indices: vec![c] });
            let p = air.emit(bb, f32_p1, Op::Cast { op: CastOp::Bitcast, v: g });
            let l = air.emit(bb, f32_ty, Op::Load { ptr: p, align_log2: 2, volatile: false });
            let bi = air.emit(bb, i32_ty, Op::Cast { op: CastOp::Bitcast, v: l });
            vals.push(bi);
        }
        // Intervening store blocks coalescing with the next segment [16, 20].
        air.emit(bb, void_ty, Op::Store { ptr: V::Arg(1), val: vals[0], align_log2: 2, volatile: false });
        let mut vals2 = Vec::new();
        for off in [16i64, 20] {
            let c = air.c_i64(off);
            let g = air.emit(bb, i8_p1, Op::Gep { inbounds: true, pointee: i8_ty, ptr: V::Arg(0), indices: vec![c] });
            let p = air.emit(bb, i32_p1, Op::Cast { op: CastOp::Bitcast, v: g });
            vals2.push(air.emit(bb, i32_ty, Op::Load { ptr: p, align_log2: 2, volatile: false }));
        }
        let s1 = air.emit(bb, i32_ty, Op::Bin { op: BinOp::Add, a: vals[0], b: vals[1], fast_math: 0 });
        let s2 = air.emit(bb, i32_ty, Op::Bin { op: BinOp::Add, a: vals[2], b: vals[3], fast_math: 0 });
        let s3 = air.emit(bb, i32_ty, Op::Bin { op: BinOp::Add, a: vals2[0], b: vals2[1], fast_math: 0 });
        let s12 = air.emit(bb, i32_ty, Op::Bin { op: BinOp::Add, a: s1, b: s2, fast_math: 0 });
        let tot = air.emit(bb, i32_ty, Op::Bin { op: BinOp::Add, a: s12, b: s3, fast_math: 0 });
        air.emit(bb, void_ty, Op::Store { ptr: V::Arg(1), val: tot, align_log2: 2, volatile: false });
        air.terminate(bb, Term::Ret);
        optimise(&mut air, 0);
        air.finish_kernel_metadata(32, vec![]);
        let bc = air.write();
        if let Some(ll) = verify_and_dis("d1_coalesce", &bc) {
            assert!(ll.contains("load <4 x i32>, ptr addrspace(1)") && ll.contains("align 4"), "expected <4 x i32> align 4:\n{ll}");
            assert!(ll.contains("load <2 x i32>, ptr addrspace(1)"), "expected <2 x i32> after store:\n{ll}");
            assert!(!ll.contains("align 16"), "coalesced load must stay align 4, never align 16:\n{ll}");
        }
    }

    #[test]
    fn narrow_half_fneg_binary_chain() {
        let mut air = AirModule::new();
        let void_ty = air.void();
        let f16_ty = air.half();
        let f32_ty = air.f32();
        let f16_p1 = air.ptr(f16_ty, 1);
        air.define_entry("main", vec![f16_ty, f16_ty, f16_p1]);
        let bb = air.add_block();
        let neg0 = air.c_f32(0x8000_0000);
        let x0 = air.emit(bb, f32_ty, Op::Cast { op: CastOp::FpExt, v: V::Arg(0) });
        let x1 = air.emit(bb, f32_ty, Op::Cast { op: CastOp::FpExt, v: V::Arg(1) });
        let fneg = air.emit(bb, f32_ty, Op::Bin { op: BinOp::Sub, a: neg0, b: x0, fast_math: 1 });
        let sum = air.emit(bb, f32_ty, Op::Bin { op: BinOp::Add, a: fneg, b: x1, fast_math: 1 });
        let out_h = air.emit(bb, f16_ty, Op::Cast { op: CastOp::FpTrunc, v: sum });
        air.emit(bb, void_ty, Op::Store { ptr: V::Arg(2), val: out_h, align_log2: 1, volatile: false });
        air.terminate(bb, Term::Ret);
        optimise(&mut air, 1);
        air.finish_kernel_metadata(32, vec![]);
        let bc = air.write();
        if let Some(ll) = verify_and_dis("d1_fneg_h", &bc) {
            assert!(!ll.contains("fptrunc"), "fptrunc chain should be eliminated:\n{ll}");
            assert!(ll.contains("fsub") && ll.contains("half"), "fneg should narrow to half:\n{ll}");
        }
    }

    #[test]
    fn narrow_half_shrinks_tex_burst_remat() {
        let mut air = AirModule::new();
        let void_ty = air.void();
        let i8_ty = air.i8();
        let i32_ty = air.i32();
        let v2i32 = air.vec(2, i32_ty);
        let f32_ty = air.f32();
        let v4f32 = air.vec(4, f32_ty);
        let i8_p2 = air.ptr(i8_ty, 2);
        let i32_p2 = air.ptr(i32_ty, 2);
        let i32_p1 = air.ptr(i32_ty, 1);
        let tex_s = air.opaque("struct._texture_2d_t");
        let tex_p = air.ptr(tex_s, 1);
        let ret_f = air.anon_struct(vec![v4f32, i8_ty]);
        air.define_entry("main", vec![tex_p, i8_p2, i32_p1]);
        let bb = air.add_block();
        let c4 = air.c_i64(4);
        let g4 = air.emit(bb, i8_p2, Op::Gep { inbounds: true, pointee: i8_ty, ptr: V::Arg(1), indices: vec![c4] });
        let p4 = air.emit(bb, i32_p2, Op::Cast { op: CastOp::Bitcast, v: g4 });
        let k = air.emit(bb, i32_ty, Op::Load { ptr: p4, align_log2: 2, volatile: false });
        let rfn = air.declare_fn("air.read_texture_2d.v4f32", ret_f, vec![tex_p, v2i32, i32_ty, i32_ty], 4);
        let uv0 = air.c_zero(v2i32);
        let z = air.c_i32(0);
        // 4 texture reads with live uses -> triggers texture-burst rematerialization for `k`
        let f32_p1 = air.ptr(f32_ty, 1);
        let c0_i = air.c_i32(0);
        let mut acc_f = air.c_f32(0);
        for _ in 0..4 {
            let rv = air.emit(bb, ret_f, Op::Call { func: rfn, args: vec![V::Arg(0), uv0, z, z] });
            let v4 = air.emit(bb, v4f32, Op::ExtractValue { agg: rv, idx: 0 });
            let e0 = air.emit(bb, f32_ty, Op::ExtractElement { vec: v4, idx: c0_i });
            acc_f = air.emit(bb, f32_ty, Op::Bin { op: BinOp::Add, a: acc_f, b: e0, fast_math: 0 });
        }
        let acc_i = air.emit(bb, i32_ty, Op::Cast { op: CastOp::Bitcast, v: acc_f });
        let out_v = air.emit(bb, i32_ty, Op::Bin { op: BinOp::Add, a: k, b: acc_i, fast_math: 0 });
        let _ = f32_p1;
        air.emit(bb, void_ty, Op::Store { ptr: V::Arg(2), val: out_v, align_log2: 2, volatile: false });
        air.terminate(bb, Term::Ret);
        optimise(&mut air, 0);
        air.finish_kernel_metadata(32, vec![]);
        let bc = air.write();
        if let Some(ll) = verify_and_dis("d1_tex_burst", &bc) {
            let last_rd = ll.rfind("call { <4 x float>, i8 } @air.read_texture_2d").expect("reads");
            let post_load = ll.rfind("load i32, ptr addrspace(2)").expect("load");
            assert!(post_load > last_rd, "addrspace(2) load should sink/remat after 4-tex burst:\n{ll}");
        }
    }
}
