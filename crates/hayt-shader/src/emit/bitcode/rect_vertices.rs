//! A vertex program that draws the console's rectangle lists by itself
//! ([`FusedGeom::RectangleVertices`](crate::emit::FusedGeom)). Adapted from
//! earlier GPL-3.0-or-later projects (see NOTICE).
//!
//! The host has no rectangle lists: a mesh program made of the vertex program
//! adds each rectangle's fourth corner (`emit::air::lower::geom`). On Apple
//! GPU families 7 and 8 mesh programs are not run by the hardware itself, and
//! an indirect mesh draw costs a pass of its own before the render pass,
//! drawn or empty.
//!
//! Here the vertex program makes the six vertices of a rectangle's two
//! triangles itself, drawn as a plain triangle list of six for every three of
//! the title's: it runs the title's program for all three corners, `3 r`,
//! `3 r + 1` and `3 r + 2` for vertex `n` of rectangle `r = n / 6`, completes
//! them as the mesh program does, with the same operations in the same order,
//! and gives the one corner `n % 6` asks for, in the mesh program's order.
//!
//! Not for every program: one with effects other than its outputs, with
//! outputs a path may pass by or make twice, with wave operations other than
//! a read of the first lane, with such a read of what may differ from vertex
//! to vertex (the lanes beside a vertex are others here), or that never asks
//! for its vertex, stays as it is (and the caller with it).

use std::collections::{HashMap, HashSet};

use super::opt::{Effect, effect, map_operands};
use super::{Bin, Module, Op, Term, V, for_each_operand, pred, successors};

/// An output element: its number in the signature, its columns, whether they
/// are floats.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Output {
    pub id: u32,
    pub cols: u8,
    pub float: bool,
}

impl Module {
    /// The change of the module notes; `vertex` is the signature's number of
    /// `SV_VertexID`, `position` the place in `outputs` of the position. Why
    /// not, and the module as it was, where it cannot be made.
    pub(crate) fn complete_rectangles(&mut self, vertex: u32, outputs: &[Output], position: usize) -> Result<(), &'static str> {
        if self.blocks.is_empty() {
            return Err("it is empty");
        }
        let forward = self.forward();
        let inside = self.in_loops(&forward);
        let live = self.live();
        let terms: Vec<Option<Term>> = (0..self.blocks.len()).map(|b| self.term(b)).collect();
        if forward.iter().filter(|&&b| matches!(terms[b], Some(Term::Ret) | None)).count() != 1 {
            return Err("it ends in more than one place");
        }
        // What it stores, by element and column; and whether that is all it does.
        let mut stored: HashMap<(u32, u32), ()> = HashMap::new();
        let mut asks = false;
        for &b in &forward {
            for &i in self.blocks[b].body.iter().filter(|&&i| live[i as usize]) {
                let Op::Call(f, args) = &self.insts[i as usize].op else {
                    if matches!(self.insts[i as usize].op, Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..)) {
                        return Err("it writes memory");
                    }
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                if name.starts_with("dx.op.storeOutput.") {
                    if name.ends_with(".f16") || name.ends_with(".i16") {
                        return Err("an output of 16 bits");
                    }
                    let at = self.output_of(args).ok_or("an output at no fixed place")?;
                    if inside[b] || !self.always_runs(b) || stored.insert(at, ()).is_some() {
                        return Err("an output not made once in every run");
                    }
                    continue;
                }
                // (Some, as the lane's own number, are declared as if their arguments alone made them.)
                let lanes = name.starts_with("dx.op.wave") || name.starts_with("dx.op.quad");
                if lanes && !name.starts_with("dx.op.waveReadLaneFirst.") {
                    return Err("it asks other lanes");
                }
                if lanes && self.may_differ(i, &forward) {
                    return Err("it takes the first lane's of a vertex's own value");
                }
                if effect(&self.funcs[*f as usize], self.read_only_textures) == Effect::Writes {
                    return Err("it has other effects");
                }
                asks |= self.reads_input(i, vertex);
            }
        }
        if !asks {
            return Err("it never asks for its vertex");
        }

        let old = std::mem::take(&mut self.blocks);
        let i32t = self.int(32);
        let entry = self.new_block();
        // The host's vertex: the title's program's own question, asked once.
        let question = forward.iter().flat_map(|&b| &old[b].body).copied().find(|&i| live[i as usize] && self.reads_input(i, vertex)).expect("asked");
        let (ty, op) = (self.insts[question as usize].ty, self.insts[question as usize].op.clone());
        let n = self.push(entry, ty, op);
        let (three, six) = (self.i32(3), self.i32(6));
        let rect = self.bin(entry, Bin::UDiv, n, six);
        let start = self.bin(entry, Bin::Mul, rect, six);
        let corner = self.bin(entry, Bin::Sub, n, start);
        let first = self.bin(entry, Bin::Mul, rect, three);

        // The program for each of the three, one after the other.
        let mut made: [HashMap<(u32, u32), V>; 3] = Default::default();
        let mut from = entry;
        for (k, made) in made.iter_mut().enumerate() {
            let number = match k {
                0 => first,
                k => {
                    let k = self.i32(k as u32);
                    self.bin(entry, Bin::Add, first, k)
                }
            };
            let mut block_of = vec![usize::MAX; old.len()];
            for &b in &forward {
                block_of[b] = self.new_block();
            }
            let next = self.new_block();
            self.terminate(from, Term::Br(block_of[0]));
            let mut value: Vec<Option<V>> = vec![None; live.len()];
            let of = |value: &[Option<V>], v: V| match v {
                V::Inst(i) => value[i as usize].expect("made before what reads it"),
                v => v,
            };
            for &b in &forward {
                for &i in old[b].phis.iter().filter(|&&i| live[i as usize]) {
                    let ty = self.insts[i as usize].ty;
                    value[i as usize] = Some(self.phi(block_of[b], ty));
                }
                for &i in old[b].body.iter().filter(|&&i| live[i as usize]) {
                    if self.reads_input(i, vertex) {
                        value[i as usize] = Some(number);
                        continue;
                    }
                    let mut inst = self.insts[i as usize].clone();
                    map_operands(&mut inst.op, |v| of(&value, v));
                    if let Op::Call(f, args) = &inst.op
                        && self.funcs[*f as usize].name.starts_with("dx.op.storeOutput.")
                    {
                        made.insert(self.output_of(args).expect("looked at"), args[4]);
                        continue;
                    }
                    value[i as usize] = Some(self.push(block_of[b], inst.ty, inst.op));
                }
            }
            for &b in &forward {
                for &i in old[b].phis.iter().filter(|&&i| live[i as usize]) {
                    let Op::Phi(incoming) = &self.insts[i as usize].op else { continue };
                    let incoming: Vec<(V, usize)> = incoming
                        .iter()
                        .filter(|(_, p)| block_of[*p] != usize::MAX && successors(terms[*p]).contains(&b))
                        .map(|&(v, p)| (of(&value, v), block_of[p]))
                        .collect();
                    self.set_phi(value[i as usize].expect("made"), incoming);
                }
                let term = match terms[b] {
                    Some(Term::Br(t)) => Term::Br(block_of[t]),
                    Some(Term::CondBr(c, t, f)) => Term::CondBr(of(&value, c), block_of[t], block_of[f]),
                    Some(Term::Ret) | None => Term::Br(next),
                };
                self.terminate(block_of[b], term);
            }
            from = next;
        }

        // The fourth corner, as the mesh program has it.
        let b = from;
        let f32t = self.float();
        let at = |m: &mut Module, k: usize, o: &Output, col: u8| match made[k].get(&(o.id, u32::from(col))) {
            Some(&v) => v,
            // (What is never made is 0 in the mesh program.)
            None if o.float => m.f32(0),
            None => m.i32(0),
        };
        let side = |m: &mut Module, i: usize, j: usize| {
            let [x, y] = [0, 1].map(|col| {
                let (p, q) = (at(m, i, &outputs[position], col), at(m, j, &outputs[position], col));
                let d = m.bin(b, Bin::Sub, p, q);
                m.bin(b, Bin::Mul, d, d)
            });
            m.bin(b, Bin::Add, x, y)
        };
        let (d12, d20, d01) = (side(self, 1, 2), side(self, 2, 0), side(self, 0, 1));
        let longest = |m: &mut Module, d: V, others: [V; 2]| {
            let [x, y] = others.map(|o| m.cmp(b, pred::OGT, d, o));
            m.bin(b, Bin::And, x, y)
        };
        let (at0, at2) = (longest(self, d12, [d20, d01]), longest(self, d01, [d12, d20]));
        // `x0` if the right angle is at corner 0, `x2` if at 2, else `x1`.
        let pick = |m: &mut Module, [x0, x1, x2]: [V; 3]| {
            let x = m.select(b, at2, x2, x1);
            m.select(b, at0, x0, x)
        };
        let is: Vec<V> = (0..5u32)
            .map(|k| {
                let k = self.i32(k);
                self.cmp(b, pred::EQ, corner, k)
            })
            .collect();
        let void = self.void();
        let i8t = self.int(8);
        for o in outputs {
            let ty = if o.float { f32t } else { i32t };
            let store = self.func_ty(void, vec![i32t, i32t, i32t, i8t, ty]);
            let store = self.function(if o.float { "dx.op.storeOutput.f32" } else { "dx.op.storeOutput.i32" }, store, Some(super::Attr::NoUnwind), false);
            for col in 0..o.cols {
                let [v0, v1, v2] = [0, 1, 2].map(|k| at(self, k, o, col));
                let va = pick(self, [v2, v0, v1]);
                let vb = pick(self, [v1, v2, v0]);
                let v3 = if o.float {
                    let vc = pick(self, [v0, v1, v2]);
                    let sum = self.bin(b, Bin::Add, va, vb);
                    self.bin(b, Bin::Sub, sum, vc)
                } else {
                    va
                };
                let mut v = v3;
                for (is, of) in is.iter().zip([v0, v1, v2, va, vb]) {
                    v = self.select(b, *is, of, v);
                }
                let (code, id, row, col) = (self.i32(5), self.i32(o.id), self.i32(0), self.i8(col));
                self.call(b, store, vec![code, id, row, col, v]);
            }
        }
        self.terminate(b, Term::Ret);
        Ok(())
    }

    /// Whether the value `i` may not be the same in every lane: an input of the
    /// signature (a vertex program of rectangle lists has its vertex and its
    /// instance alone) is among what it is made of, or decides which way to a
    /// join it is made of was taken.
    fn may_differ(&self, i: u32, forward: &[usize]) -> bool {
        let mut seen = HashSet::from([i]);
        let mut work = vec![i];
        let mut joined = false;
        while let Some(i) = work.pop() {
            if self.op_name(i).is_some_and(|n| n.starts_with("loadInput.")) {
                return true;
            }
            let mut read = |v: V| {
                if let V::Inst(of) = v
                    && seen.insert(of)
                {
                    work.push(of);
                }
            };
            for_each_operand(&self.insts[i as usize].op, &mut read);
            if matches!(self.insts[i as usize].op, Op::Phi(_)) && !std::mem::replace(&mut joined, true) {
                for &b in forward {
                    if let Some(Term::CondBr(c, ..)) = self.term(b) {
                        read(c);
                    }
                }
            }
        }
        false
    }

    /// Whether `i` reads input `id` of the signature.
    fn reads_input(&self, i: u32, id: u32) -> bool {
        self.op_name(i).is_some_and(|n| n.starts_with("loadInput."))
            && matches!(&self.insts[i as usize].op, Op::Call(_, args) if args.get(1).and_then(|&a| self.int_value(a)) == Some(i64::from(id)))
    }

    /// The element and column an output's store names (row 0 of it).
    fn output_of(&self, args: &[V]) -> Option<(u32, u32)> {
        let n = |k: usize| args.get(k).and_then(|&a| self.int_value(a)).and_then(|x| u32::try_from(x).ok());
        (n(2)? == 0).then_some(())?;
        Some((n(1)?, n(3)?))
    }

    /// The `dx.op` name of the call `i`, without the prefix.
    fn op_name(&self, i: u32) -> Option<&str> {
        match &self.insts[i as usize].op {
            Op::Call(f, _) => self.funcs[*f as usize].name.strip_prefix("dx.op."),
            _ => None,
        }
    }

    /// The blocks reached from the entry in an order in which a block comes
    /// after every block that dominates it.
    fn forward(&self) -> Vec<usize> {
        let mut seen = vec![false; self.blocks.len()];
        let (mut post, mut stack) = (Vec::new(), vec![(0usize, 0usize)]);
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match successors(self.term(b)).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        post
    }

    /// Per block, whether it can be reached from itself.
    fn in_loops(&self, forward: &[usize]) -> Vec<bool> {
        let n = self.blocks.len();
        let mut preds = vec![Vec::new(); n];
        for &b in forward {
            for &s in successors(self.term(b)).iter() {
                preds[s].push(b);
            }
        }
        // Strongly connected components (Kosaraju's: the second search goes
        // against the edges, in the first one's reverse postorder).
        let (mut done, mut inside) = (vec![false; n], vec![false; n]);
        for &root in forward {
            if done[root] {
                continue;
            }
            done[root] = true;
            let (mut part, mut next) = (vec![root], 0);
            while let Some(&b) = part.get(next) {
                next += 1;
                for &p in &preds[b] {
                    if !std::mem::replace(&mut done[p], true) {
                        part.push(p);
                    }
                }
            }
            let alone = part.len() == 1 && !preds[root].contains(&root);
            part.iter().for_each(|&b| inside[b] = !alone);
        }
        inside
    }

    /// Whether every path from the entry to the program's end goes through
    /// block `b`.
    fn always_runs(&self, b: usize) -> bool {
        if b == 0 {
            return true;
        }
        let mut seen = vec![false; self.blocks.len()];
        (seen[0], seen[b]) = (true, true);
        let mut stack = vec![0usize];
        while let Some(at) = stack.pop() {
            if matches!(self.term(at), Some(Term::Ret) | None) {
                return false;
            }
            for &s in successors(self.term(at)).iter() {
                if !std::mem::replace(&mut seen[s], true) {
                    stack.push(s);
                }
            }
        }
        true
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::{Attr, Cast, Const, TypeDef};
    use super::*;
    use crate::emit::container::SigElement;
    use crate::emit::right_angle;

    const VERTEX: u32 = 1;
    const OUTPUTS: [Output; 3] = [
        Output { id: 0, cols: 4, float: true },
        Output { id: 1, cols: 3, float: true },
        Output { id: 2, cols: 1, float: false },
    ];

    /// The signatures of [`rectangles`]: an instance and a vertex in; a position, a coordinate and a number out.
    pub(crate) fn signatures() -> (Vec<SigElement>, Vec<SigElement>) {
        let element = |name: &str, kind: u8, comp: u8, row: u32, cols: u8| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp: if comp == 9 { 2 } else { 1 },
            row: Some(row),
            col: 0,
            cols,
            usage: (1 << cols) - 1,
            half: false,
        };
        (
            vec![element("SV_InstanceID", 2, 5, 0, 1), element("SV_VertexID", 1, 5, 1, 1)],
            vec![element("SV_Position", 3, 9, 0, 4), element("TEXCOORD", 0, 9, 1, 3), element("NUMBER", 0, 5, 2, 1)],
        )
    }

    /// A vertex program of rectangle lists: vertex `n` is a corner of rectangle `n / 3`, the right angle at each of
    /// the three in turn, with places, a depth, a `w` and a coordinate that no float holds exactly, and its number.
    /// It counts its vertex up in a loop of one block, as the lighting's walks do. `how`: what else it does.
    pub(crate) fn rectangles(how: &str) -> Module {
        let mut m = Module::default();
        let (i32t, f32t, i8t, void) = (m.int(32), m.float(), m.int(8), m.void());
        let load = m.func_ty(i32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let load = m.function("dx.op.loadInput.i32", load, Some(Attr::ReadNone), false);
        let storef = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t]);
        let storef = m.function("dx.op.storeOutput.f32", storef, Some(Attr::NoUnwind), false);
        let storei = m.func_ty(void, vec![i32t, i32t, i32t, i8t, i32t]);
        let storei = m.function("dx.op.storeOutput.i32", storei, Some(Attr::NoUnwind), false);
        let [entry, body, end] = [0; 3].map(|_| m.new_block());
        let (four, zero, none, col0) = (m.i32(4), m.i32(0), m.undef(i32t), m.i8(0));
        let asked = m.i32(if how == "asks another input" { 0 } else { VERTEX });
        let vertex = m.call(entry, load, vec![four, asked, zero, col0, none]);
        let instance = m.call(entry, load, vec![four, zero, zero, col0, none]);
        m.terminate(entry, Term::Br(body));
        // Three rounds, each a third of the way: `3 * vertex`.
        let (at, sum) = (m.phi(body, i32t), m.phi(body, i32t));
        let (one, three) = (m.i32(1), m.i32(3));
        let (at1, sum1) = (m.bin(body, Bin::Add, at, one), m.bin(body, Bin::Add, sum, vertex));
        m.set_phi(at, vec![(zero, entry), (at1, body)]);
        m.set_phi(sum, vec![(zero, entry), (sum1, body)]);
        let more = m.cmp(body, pred::IULT, at1, three);
        m.terminate(body, Term::CondBr(more, body, end));
        let b = end;
        let mut n = m.bin(b, Bin::UDiv, sum1, three);
        if how == "writes" {
            let g = m.global("g", i32t, 3);
            m.store(b, g, n);
        }
        if how == "asks other lanes" {
            let ty = m.func_ty(i32t, vec![i32t]);
            let f = m.function("dx.op.waveGetLaneIndex", ty, Some(Attr::ReadNone), false);
            let code = m.i32(111);
            let lane = m.call(b, f, vec![code]);
            n = m.bin(b, Bin::Xor, n, lane);
        }
        if let Some(of) = match how {
            "takes the first lane's of a constant" => Some(three),
            "takes the first lane's of its sum" => Some(sum1),
            "takes the first lane's of a count" => Some(at),
            _ => None,
        } {
            let ty = m.func_ty(i32t, vec![i32t, i32t]);
            let f = m.function("dx.op.waveReadLaneFirst.i32", ty, None, false);
            let code = m.i32(118);
            m.call(b, f, vec![code, of]);
        }
        // Corner `(n + n / 3) % 3`: 0 the right angle, 1 beside it, 2 above it.
        let rect = m.bin(b, Bin::UDiv, n, three);
        let turned = m.bin(b, Bin::Add, n, rect);
        let corner = m.bin(b, Bin::URem, turned, three);
        let (rect, instance, number) =
            (m.cast(b, Cast::UiToFp, rect, f32t), m.cast(b, Cast::UiToFp, instance, f32t), m.cast(b, Cast::UiToFp, n, f32t));
        let line = |m: &mut Module, at: f32, step: f32, shift: f32| {
            let [at, step, shift] = [at, step, shift].map(|x| m.f32(x.to_bits()));
            let (x, y) = (m.bin(b, Bin::Mul, rect, step), m.bin(b, Bin::Mul, instance, shift));
            let x = m.bin(b, Bin::Add, x, at);
            m.bin(b, Bin::Add, x, y)
        };
        let (x0, y0) = (line(&mut m, -0.91, 0.1037, 0.0313), line(&mut m, -0.83, 0.0719, 0.2171));
        let (w, h) = (line(&mut m, 0.313, 0.0171, 0.0), line(&mut m, 0.117, 0.0293, 0.0));
        let (x1, y1) = (m.bin(b, Bin::Add, x0, w), m.bin(b, Bin::Add, y0, h));
        let two = m.i32(2);
        let (beside, above) = (m.cmp(b, pred::EQ, corner, one), m.cmp(b, pred::EQ, corner, two));
        let (x, y) = (m.select(b, beside, x1, x0), m.select(b, above, y1, y0));
        let by = |m: &mut Module, v: V, k: f32, plus: f32| {
            let [k, plus] = [k, plus].map(|x| m.f32(x.to_bits()));
            let v = m.bin(b, Bin::Mul, v, k);
            m.bin(b, Bin::Add, v, plus)
        };
        let (z, wide) = (by(&mut m, number, 0.00713, 0.0371), by(&mut m, number, 0.00317, 1.0));
        let (u, v) = (by(&mut m, x, 1.37, 0.11), by(&mut m, y, 0.77, 0.0));
        let five = m.i32(5);
        for (id, col, v) in [(0, 0, x), (0, 1, y), (0, 2, z), (0, 3, wide), (1, 0, u), (1, 1, v)] {
            let (id, c) = (m.i32(id), m.i8(col));
            let place = if how == "stores in the loop" && (id, c) == (m.i32(0), m.i8(3)) { body } else { b };
            let v = if place == body { m.f32(0) } else { v };
            m.call(place, storef, vec![five, id, zero, c, v]);
        }
        // (The coordinate's third column is never made.)
        m.call(b, storei, vec![five, two, zero, col0, n]);
        m.terminate(b, Term::Ret);
        m
    }

    /// What program `m` stores for a vertex of an instance, by element and column: run operation by operation.
    fn run(m: &Module, vertex: u32, instance: u32) -> HashMap<(u32, u32), u32> {
        let mut value = vec![0u32; m.insts.len()];
        let of = |value: &[u32], v: V| match v {
            V::Inst(i) => value[i as usize],
            V::Const(i) => match m.consts[i as usize].1 {
                Const::Int(x) => x as u32,
                Const::Float(x) => x,
                _ => 0,
            },
            _ => panic!("no value"),
        };
        let mut stored = HashMap::new();
        let (mut at, mut from) = (0, usize::MAX);
        for _ in 0..1000 {
            let joined: Vec<(u32, u32)> = m.blocks[at]
                .phis
                .iter()
                .map(|&i| {
                    let Op::Phi(incoming) = &m.insts[i as usize].op else { panic!() };
                    (i, of(&value, incoming.iter().find(|(_, p)| *p == from).expect("an edge").0))
                })
                .collect();
            joined.into_iter().for_each(|(i, v)| value[i as usize] = v);
            for &i in &m.blocks[at].body {
                let inst = &m.insts[i as usize];
                let float = |v: V| matches!(m.types[m.type_of(v).0 as usize], TypeDef::Float);
                let v = |v: V| of(&value, v);
                let f = |x: V| f32::from_bits(of(&value, x));
                value[i as usize] = match &inst.op {
                    Op::Bin(op, a, b) if float(*a) => match op {
                        Bin::Add => f(*a) + f(*b),
                        Bin::Sub => f(*a) - f(*b),
                        Bin::Mul => f(*a) * f(*b),
                        _ => panic!("{op:?}"),
                    }
                    .to_bits(),
                    Op::Bin(op, a, b) => match op {
                        Bin::Add => v(*a).wrapping_add(v(*b)),
                        Bin::Sub => v(*a).wrapping_sub(v(*b)),
                        Bin::Mul => v(*a).wrapping_mul(v(*b)),
                        Bin::UDiv => v(*a) / v(*b),
                        Bin::URem => v(*a) % v(*b),
                        Bin::And => v(*a) & v(*b),
                        _ => panic!("{op:?}"),
                    },
                    Op::Cast(Cast::UiToFp, a) => (v(*a) as f32).to_bits(),
                    Op::Cmp(p, a, b) => u32::from(match *p {
                        pred::OGT => f(*a) > f(*b),
                        pred::EQ => v(*a) == v(*b),
                        pred::IULT => v(*a) < v(*b),
                        p => panic!("{p}"),
                    }),
                    Op::Select(c, a, b) => v(if v(*c) & 1 != 0 { *a } else { *b }),
                    Op::Call(f, args) => match m.funcs[*f as usize].name.as_str() {
                        "dx.op.loadInput.i32" => [instance, vertex][v(args[1]) as usize],
                        name if name.starts_with("dx.op.storeOutput.") => {
                            assert!(stored.insert((v(args[1]), v(args[3])), v(args[4])).is_none(), "made twice");
                            0
                        }
                        name => panic!("{name}"),
                    },
                    op => panic!("{:?}", std::mem::discriminant(op)),
                };
            }
            from = at;
            at = match m.blocks[at].term {
                Some(Term::Br(t)) => t,
                Some(Term::CondBr(c, t, e)) => if of(&value, c) & 1 != 0 { t } else { e },
                _ => return stored,
            };
        }
        panic!("it does not end");
    }

    /// Every vertex is, bit for bit, the one the mesh program gives: of the title's three corners, then `va`, `vb`
    /// and the completed one.
    #[test]
    fn the_six_vertices_are_the_mesh_programs() {
        let plain = rectangles("");
        let mut whole = plain.clone();
        assert_eq!(whole.complete_rectangles(VERTEX, &OUTPUTS, 0), Ok(()));
        let mut angles = [0; 3];
        for instance in 0..3 {
            for rect in 0..24u32 {
                let corner = [0, 1, 2].map(|k| run(&plain, 3 * rect + k, instance));
                let value = |k: usize, id: u32, col: u32| corner[k].get(&(id, col)).copied().unwrap_or(0);
                let c = right_angle([0, 1, 2].map(|k| [0, 1].map(|col| f32::from_bits(value(k, 0, col)))));
                angles[c] += 1;
                let (a, b) = ((c + 2) % 3, (c + 1) % 3);
                for n in 0..6u32 {
                    let made = run(&whole, 6 * rect + n, instance);
                    assert_eq!(made.len(), 8);
                    for o in &OUTPUTS {
                        for col in 0..u32::from(o.cols) {
                            let v = |k: usize| value(k, o.id, col);
                            let want = match n {
                                0..=2 => v(n as usize),
                                3 => v(a),
                                4 => v(b),
                                _ if o.float => (f32::from_bits(v(a)) + f32::from_bits(v(b)) - f32::from_bits(v(c))).to_bits(),
                                _ => v(a),
                            };
                            assert_eq!(made[&(o.id, col)], want, "rectangle {rect}, vertex {n}, output {} column {col}", o.id);
                        }
                    }
                }
            }
        }
        assert!(angles.iter().all(|&n| n > 0), "the right angle at every corner: {angles:?}");
    }

    #[test]
    fn a_program_runs_for_each_corner_and_stores_one() {
        let mut m = rectangles("");
        assert_eq!(m.complete_rectangles(VERTEX, &OUTPUTS, 0), Ok(()));
        // The vertex once; each output column once, the one never made too.
        assert_eq!((m.written_calls("dx.op.storeOutput.f32"), m.written_calls("dx.op.storeOutput.i32")), (7, 1));
        // The entry, three times the program and the block behind each.
        assert_eq!(m.blocks.len(), 1 + 3 * (3 + 1));
        m.write();
    }

    #[test]
    fn the_first_lanes_of_what_all_lanes_hold_is_every_lanes() {
        for how in ["takes the first lane's of a constant", "takes the first lane's of a count"] {
            let mut m = rectangles(how);
            assert_eq!(m.complete_rectangles(VERTEX, &OUTPUTS, 0), Ok(()), "{how}");
        }
    }

    #[test]
    fn programs_that_do_more_stay_as_they_are() {
        for (how, why) in [
            ("asks another input", "it never asks for its vertex"),
            ("writes", "it writes memory"),
            ("asks other lanes", "it asks other lanes"),
            ("takes the first lane's of its sum", "it takes the first lane's of a vertex's own value"),
            ("stores in the loop", "an output not made once in every run"),
        ] {
            let mut m = rectangles(how);
            let was = m.write();
            assert_eq!(m.complete_rectangles(VERTEX, &OUTPUTS, 0), Err(why));
            assert_eq!(m.write(), was, "{how}");
        }
    }
}
