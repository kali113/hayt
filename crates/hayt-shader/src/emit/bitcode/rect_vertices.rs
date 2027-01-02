//! `Options::rect_vertices` (`HAYT_METAL_RECT_VERTEX=1`): a vertex program that
//! completes console rectangle lists directly without a geometry or mesh stage.
//!
//! Input-layout-free rectangle lists normally expand each three-corner
//! rectangle into two triangles via `emit::rect::rectangle_gs` or fused
//! Direct-AIR mesh lowering. On Apple Silicon GPUs where indirect mesh draws
//! carry extra pre-pass cost (especially Apple GPU families 7 and 8), this pass
//! rewrites eligible vertex programs to compute all three source corners
//! `3 * r`, `3 * r + 1`, and `3 * r + 2` for output vertex `n` (`r = n / 6`),
//! reconstruct the fourth corner `v3 = va + vb - vc` opposite the right angle
//! (matching `emit::rect::right_angle` bit-for-bit), and emit corner `n % 6`.
//!
//! Ineligible programs (memory writes, half outputs, outputs not executed once
//! on every path outside loops, wave ops other than `waveReadLaneFirst` on
//! input-independent values, multiple exits, or programs that never read
//! `SV_VertexID`) are left unchanged.
//!
//! Adapted from earlier GPL-3.0-or-later compatibility-layer projects (see
//! `NOTICE`).

use super::opt::{Effect, effect, map_operands};
use super::{Bin, Module, Op, Term, V, for_each_operand, pred, successors};

/// An output element: its signature index, column count, and whether it is float.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Output {
    pub id: u32,
    pub cols: u8,
    pub float: bool,
}

impl Module {
    /// Rewrites this vertex module so each output vertex `n` emits corner
    /// `n % 6` of rectangle `n / 6`. `vertex` is the signature index of
    /// `SV_VertexID`, and `position` is the index of the position element in
    /// `outputs`. On `Err`, the module is left untouched.
    pub(crate) fn complete_rectangles(
        &mut self,
        vertex: u32,
        outputs: &[Output],
        position: usize,
    ) -> Result<(), &'static str> {
        if self.blocks.is_empty() {
            return Err("it is empty");
        }
        if position >= outputs.len() || outputs[position].cols < 2 || !outputs[position].float {
            return Err("missing float position output");
        }
        let forward = self.forward();
        let inside = self.in_loops(&forward);
        let live = self.live();
        let terms: Vec<Option<Term>> = (0..self.blocks.len()).map(|b| self.term(b)).collect();
        if forward
            .iter()
            .filter(|&&b| matches!(terms[b], Some(Term::Ret) | None))
            .count()
            != 1
        {
            return Err("it ends in more than one place");
        }

        // Validate outputs and side effects before mutating the CFG.
        let mut stored: std::collections::HashMap<(u32, u32), ()> = std::collections::HashMap::new();
        let mut asks = false;
        for &b in &forward {
            for &i in self.blocks[b].body.iter().filter(|&&i| live[i as usize]) {
                let Op::Call(f, args) = &self.insts[i as usize].op else {
                    if matches!(
                        self.insts[i as usize].op,
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..)
                    ) {
                        return Err("it writes memory");
                    }
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                if name.starts_with("dx.op.storeOutput.") {
                    if name == "dx.op.storeOutput.f16" {
                        return Err("half output");
                    }
                    let at = self.output_of(args).ok_or("an output at no fixed place")?;
                    if inside[b] || !self.always_runs(b) || stored.insert(at, ()).is_some() {
                        return Err("an output not made once in every run");
                    }
                    continue;
                }
                match effect(&self.funcs[*f as usize], false) {
                    Effect::Writes => return Err("it has other effects"),
                    Effect::Lanes if !name.starts_with("dx.op.waveReadLaneFirst.") => {
                        return Err("it asks other lanes");
                    }
                    Effect::Lanes if self.made_of_inputs(i) => {
                        return Err("it takes the first lane's of a vertex's own value");
                    }
                    _ => {}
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
        // Load the host vertex ID once from the original call shape.
        let question = forward
            .iter()
            .flat_map(|&b| &old[b].body)
            .copied()
            .find(|&i| live[i as usize] && self.reads_input(i, vertex))
            .expect("asked");
        let (ty, op) = (
            self.insts[question as usize].ty,
            self.insts[question as usize].op.clone(),
        );
        let n = self.push(entry, ty, op);
        let (three, six) = (self.i32(3), self.i32(6));
        let rect = self.bin(entry, Bin::UDiv, n, six);
        let start = self.bin(entry, Bin::Mul, rect, six);
        let corner = self.bin(entry, Bin::Sub, n, start);
        let first = self.bin(entry, Bin::Mul, rect, three);

        // Clone the live reachable CFG three times, one for each input corner.
        let mut made: [std::collections::HashMap<(u32, u32), V>; 3] = Default::default();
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
                        made.insert(self.output_of(args).expect("checked"), args[4]);
                        continue;
                    }
                    value[i as usize] = Some(self.push(block_of[b], inst.ty, inst.op));
                }
            }
            for &b in &forward {
                for &i in old[b].phis.iter().filter(|&&i| live[i as usize]) {
                    let Op::Phi(incoming) = &self.insts[i as usize].op else {
                        continue;
                    };
                    let incoming: Vec<(V, usize)> = incoming
                        .iter()
                        .filter(|(_, p)| {
                            block_of[*p] != usize::MAX && successors(terms[*p]).contains(&b)
                        })
                        .map(|&(v, p)| (of(&value, v), block_of[p]))
                        .collect();
                    self.set_phi(value[i as usize].expect("made"), incoming);
                }
                let term = match terms[b] {
                    Some(Term::Br(t)) => Term::Br(block_of[t]),
                    Some(Term::CondBr(c, t, f)) => {
                        Term::CondBr(of(&value, c), block_of[t], block_of[f])
                    }
                    Some(Term::Ret) | None => Term::Br(next),
                };
                self.terminate(block_of[b], term);
            }
            from = next;
        }

        // Complete the fourth corner identically to `emit::rect::rectangle_gs`.
        let b = from;
        let f32t = self.float();
        let at = |m: &mut Module, k: usize, o: &Output, col: u8| match made[k]
            .get(&(o.id, u32::from(col)))
        {
            Some(&v) => v,
            None => m.undef(if o.float { f32t } else { i32t }),
        };
        let side = |m: &mut Module, i: usize, j: usize| {
            let [x, y] = [0, 1].map(|col| {
                let (p, q) = (
                    at(m, i, &outputs[position], col),
                    at(m, j, &outputs[position], col),
                );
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
        let (at0, at2) = (
            longest(self, d12, [d20, d01]),
            longest(self, d01, [d12, d20]),
        );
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
            let store = self.function(
                if o.float {
                    "dx.op.storeOutput.f32"
                } else {
                    "dx.op.storeOutput.i32"
                },
                store,
                Some(super::Attr::NoUnwind),
                false,
            );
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
                let (code, id, row, col) =
                    (self.i32(5), self.i32(o.id), self.i32(0), self.i8(col));
                self.call(b, store, vec![code, id, row, col, v]);
            }
        }
        self.terminate(b, Term::Ret);
        Ok(())
    }

    /// Returns the `dx.op` name suffix for call instruction `i`.
    pub(super) fn op_name(&self, i: u32) -> Option<&str> {
        match &self.insts[i as usize].op {
            Op::Call(f, _) => self.funcs[*f as usize].name.strip_prefix("dx.op."),
            _ => None,
        }
    }

    /// Returns blocks reachable from entry in reverse postorder.
    pub(super) fn forward(&self) -> Vec<usize> {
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

    /// Returns per-block membership in any strongly connected cycle.
    fn in_loops(&self, forward: &[usize]) -> Vec<bool> {
        let n = self.blocks.len();
        let mut preds = vec![Vec::new(); n];
        for &b in forward {
            for &s in successors(self.term(b)).iter() {
                preds[s].push(b);
            }
        }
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

    /// Returns true if every path from entry to return must pass through `b`.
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

    /// Returns true if any `loadInput.*` instruction contributes to `i`.
    fn made_of_inputs(&self, i: u32) -> bool {
        let mut seen = std::collections::HashSet::from([i]);
        let mut work = vec![i];
        while let Some(i) = work.pop() {
            if self.op_name(i).is_some_and(|n| n.starts_with("loadInput.")) {
                return true;
            }
            for_each_operand(&self.insts[i as usize].op, |v| {
                if let V::Inst(of) = v
                    && seen.insert(of)
                {
                    work.push(of);
                }
            });
        }
        false
    }

    /// Returns true if `i` loads signature input `id`.
    fn reads_input(&self, i: u32, id: u32) -> bool {
        self.op_name(i).is_some_and(|n| n.starts_with("loadInput."))
            && matches!(&self.insts[i as usize].op, Op::Call(_, args) if args.get(1).and_then(|&a| self.int_value(a)) == Some(i64::from(id)))
    }

    /// Extracts `(sig_id, col)` for a row-0 `storeOutput.*` call.
    fn output_of(&self, args: &[V]) -> Option<(u32, u32)> {
        let n = |k: usize| {
            args.get(k)
                .and_then(|&a| self.int_value(a))
                .and_then(|x| u32::try_from(x).ok())
        };
        (n(2)? == 0).then_some(())?;
        Some((n(1)?, n(3)?))
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::air::{self, lower::GfxSpec, metallib::StageKind};
    use super::super::super::container::SigElement;
    use super::super::{Attr, Cast};
    use super::*;

    const VERTEX: u32 = 1;
    const OUTPUTS: [Output; 2] = [
        Output {
            id: 0,
            cols: 4,
            float: true,
        },
        Output {
            id: 1,
            cols: 1,
            float: false,
        },
    ];

    fn program(how: &str) -> Module {
        let mut m = Module::default();
        let (i32t, f32t, i8t, void, i1) = (m.int(32), m.float(), m.int(8), m.void(), m.int(1));
        let load = m.func_ty(i32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let load = m.function("dx.op.loadInput.i32", load, Some(Attr::ReadNone), false);
        let storef = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t]);
        let storef = m.function("dx.op.storeOutput.f32", storef, Some(Attr::NoUnwind), false);
        let storei = m.func_ty(void, vec![i32t, i32t, i32t, i8t, i32t]);
        let storei = m.function("dx.op.storeOutput.i32", storei, Some(Attr::NoUnwind), false);
        let [entry, body, end] = [0; 3].map(|_| m.new_block());
        let (four, zero, none) = (m.i32(4), m.i32(0), m.undef(i32t));
        let (id, col) = (
            m.i32(if how == "asks another input" {
                0
            } else {
                VERTEX
            }),
            m.i8(0),
        );
        let n = m.call(entry, load, vec![four, id, zero, col, none]);
        m.terminate(entry, Term::Br(body));
        let (at, sum) = (m.phi(body, i32t), m.phi(body, i32t));
        let one = m.i32(1);
        let (at1, sum1) = (m.bin(body, Bin::Add, at, one), m.bin(body, Bin::Add, sum, n));
        m.set_phi(at, vec![(zero, entry), (at1, body)]);
        m.set_phi(sum, vec![(zero, entry), (sum1, body)]);
        let three = m.i32(3);
        let more = m.cmp(body, pred::IULT, at1, three);
        m.terminate(body, Term::CondBr(more, body, end));
        if how == "writes" {
            let g = m.global("g", i32t, 3);
            m.store(end, g, n);
        }
        if how == "asks other lanes" {
            let ty = m.func_ty(i1, vec![i32t]);
            let f = m.function("dx.op.waveIsFirstLane", ty, None, false);
            let code = m.i32(110);
            m.call(end, f, vec![code]);
        }
        if let Some(of) = match how {
            "takes the first lane's of a constant" => Some(three),
            "takes the first lane's of its sum" => Some(sum1),
            _ => None,
        } {
            let ty = m.func_ty(i32t, vec![i32t, i32t]);
            let f = m.function("dx.op.waveReadLaneFirst.i32", ty, None, false);
            let code = m.i32(118);
            m.call(end, f, vec![code, of]);
        }
        let five = m.i32(5);
        let x = m.cast(end, Cast::UiToFp, sum1, f32t);
        for col in 0..4u8 {
            let (id, c) = (m.i32(0), m.i8(col));
            let place = if how == "stores in the loop" && col == 3 {
                body
            } else {
                end
            };
            let x = if place == body { m.f32(0) } else { x };
            m.call(place, storef, vec![five, id, zero, c, x]);
        }
        if how == "half output" {
            let f16t = m.half();
            let storeh = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f16t]);
            let storeh = m.function("dx.op.storeOutput.f16", storeh, Some(Attr::NoUnwind), false);
            let h = m.cast(end, Cast::FpTrunc, x, f16t);
            let (id, c) = (m.i32(1), m.i8(0));
            m.call(end, storeh, vec![five, id, zero, c, h]);
        } else {
            let (id, c) = (m.i32(1), m.i8(0));
            m.call(end, storei, vec![five, id, zero, c, n]);
        }
        m.terminate(end, Term::Ret);
        m
    }

    #[test]
    fn a_program_runs_for_each_corner_and_stores_one() {
        let mut m = program("");
        assert_eq!(m.complete_rectangles(VERTEX, &OUTPUTS, 0), Ok(()));
        assert_eq!(
            (
                m.written_calls("dx.op.loadInput.i32"),
                m.written_calls("dx.op.storeOutput.f32"),
                m.written_calls("dx.op.storeOutput.i32")
            ),
            (1, 4, 1)
        );
        assert_eq!(m.blocks.len(), 1 + 3 * (3 + 1));
        assert_eq!(m.written_bins(Bin::UDiv), 1);
        m.write();
    }

    #[test]
    fn the_first_lanes_of_a_constant_is_every_lanes() {
        let mut m = program("takes the first lane's of a constant");
        assert_eq!(m.complete_rectangles(VERTEX, &OUTPUTS, 0), Ok(()));
        assert_eq!(m.written_calls("dx.op.waveReadLaneFirst.i32"), 3);
    }

    #[test]
    fn programs_that_do_more_stay_as_they_are() {
        for (how, why) in [
            ("asks another input", "it never asks for its vertex"),
            ("writes", "it writes memory"),
            ("asks other lanes", "it asks other lanes"),
            (
                "takes the first lane's of its sum",
                "it takes the first lane's of a vertex's own value",
            ),
            ("stores in the loop", "an output not made once in every run"),
            ("half output", "half output"),
        ] {
            let mut m = program(how);
            let was = m.write();
            assert_eq!(m.complete_rectangles(VERTEX, &OUTPUTS, 0), Err(why));
            assert_eq!(m.write(), was, "{how}");
        }
    }

    #[test]
    fn completed_rectangles_lower_to_direct_air_vertex_hair() {
        let mut m = Module::default();
        let (i32t, f32t, i8t, void) = (m.int(32), m.float(), m.int(8), m.void());
        let load = m.func_ty(i32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let load = m.function("dx.op.loadInput.i32", load, Some(Attr::ReadNone), false);
        let storef = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t]);
        let storef = m.function("dx.op.storeOutput.f32", storef, Some(Attr::NoUnwind), false);
        let storei = m.func_ty(void, vec![i32t, i32t, i32t, i8t, i32t]);
        let storei = m.function("dx.op.storeOutput.i32", storei, Some(Attr::NoUnwind), false);
        let entry = m.new_block();
        let (four, five, zero, one, none) = (m.i32(4), m.i32(5), m.i32(0), m.i32(1), m.undef(i32t));
        let c0 = m.i8(0);
        let vid = m.call(entry, load, vec![four, zero, zero, c0, none]);
        let vf = m.cast(entry, Cast::UiToFp, vid, f32t);
        let one_f = m.f32(1.0f32.to_bits());
        let pos_vals = [vf, vf, m.f32(0.0f32.to_bits()), one_f];
        for (col, val) in pos_vals.into_iter().enumerate() {
            let c = m.i8(col as u8);
            m.call(entry, storef, vec![five, zero, zero, c, val]);
        }
        m.call(entry, storei, vec![five, one, zero, c0, vid]);
        m.terminate(entry, Term::Ret);

        let outputs = [
            Output {
                id: 0,
                cols: 4,
                float: true,
            },
            Output {
                id: 1,
                cols: 1,
                float: false,
            },
        ];
        assert_eq!(m.complete_rectangles(0, &outputs, 0), Ok(()));

        let inputs = [SigElement {
            name: "SV_VertexID".into(),
            index: 0,
            kind: 1,
            comp: 5,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        }];
        let sig_out = [
            SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 4,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xF,
                half: false,
            },
            SigElement {
                name: "TEXCOORD".into(),
                index: 0,
                kind: 0,
                comp: 5,
                interp: 1,
                row: Some(1),
                col: 0,
                cols: 1,
                usage: 1,
                half: false,
            },
        ];
        let spec = GfxSpec {
            stage: StageKind::Vertex,
            inputs: &inputs,
            outputs: &sig_out,
            prims: &[],
            mesh: None,
            threads: None,
            early_depth: false,
            dual_source: false,
            hair_order: false,
        };
        let hair = air::emit_graphics_hair(&m, &spec, &[], false)
            .expect("Direct-AIR rejected rect-vertex module");
        assert!(hair.starts_with(b"HAIR"), "expected HAIR header");
        assert!(
            hair.windows(4).any(|w| w == b"MTLB"),
            "expected embedded MTLB metallib"
        );
    }
}
