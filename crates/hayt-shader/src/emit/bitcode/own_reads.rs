//! `Options::own_reads` (`HAYT_NOFENCE`, adapted from earlier GPL-3.0-or-later
//! compatibility-layer projects, see NOTICE): a compute program's reads of
//! textures it writes are re-annotated through a read-only view where those
//! textures have not yet been written along any path from entry.
//!
//! Direct-AIR emits `access::read_write` (`acc = 3`) for `dx.op.textureLoad`
//! on unordered views so a thread observes its own prior writes. That forces
//! AGX texture fences and prevents constant-buffer reuse across the load,
//! increasing register pressure and spilling on volumetric-light gather
//! compute passes that read each target once before writing it.
//!
//! When no path from entry to a live `textureLoad` passes a write of the same
//! texture, a texture atomic on it, or a barrier that orders unordered writes,
//! we emit a duplicate `dx.op.annotateHandle` right after the original with
//! `UNORDERED | COUNTER` cleared (the same resource-heap descriptor works for
//! both SRV and UAV textures) and set the load's mip level to `0`. Direct-AIR
//! then lowers the load with `access::read` (`acc = 0`).
//!
//! Globally coherent views, rasterizer-ordered views, non-heap handles, and
//! loads that already specify a mip level are left untouched.

use std::collections::{HashMap, VecDeque};

use super::{Bin, Const, Module, Op, V, successors};

/// Bits of a resource's first property word: unordered view, rasterizer-ordered,
/// globally coherent, and counter.
const UNORDERED: i64 = 1 << 12;
const ORDERED: i64 = 1 << 13;
const COHERENT: i64 = 1 << 14;
const COUNTER: i64 = 1 << 15;
/// Single-sample texture resource kinds: 1D, 2D, 3D, cube, and arrays.
const KINDS: [i64; 7] = [1, 2, 4, 5, 6, 7, 9];
/// DXIL barrier mode bits that order UAV writes (device memory or group UAVs).
const ORDERS_WRITES: i64 = 2 | 4;

/// A heap descriptor's location: either a fixed heap slot (`table: None`) or
/// an offset in bytes (32 bytes per descriptor) from a base table value.
#[derive(Clone, Copy, Debug)]
struct Place {
    table: Option<V>,
    bytes: i64,
}

impl Module {
    /// Rewrites pre-write heap UAV texture loads to use a read-only handle
    /// annotation (`UNORDERED | COUNTER` cleared) and mip level `0`.
    /// Returns the number of loads rewritten.
    pub(crate) fn read_before_own_writes(&mut self) -> usize {
        if self.blocks.is_empty() {
            return 0;
        }
        let forward = self.own_reads_forward();
        let live = self.live();
        let body = |b: usize| self.blocks[b].body.iter().copied();
        // Instructions that may end first-read safety for a texture, with the
        // written descriptor's place (`None` means any texture may be affected).
        let writes: HashMap<u32, Option<Place>> = forward
            .iter()
            .flat_map(|&b| body(b))
            .filter_map(|i| Some((i, self.ends_first_reads(i)?)))
            .collect();
        let mut reads = Vec::new();
        let mut behind: HashMap<u32, Vec<bool>> = HashMap::new();
        for &b in &forward {
            for (at, i) in body(b).enumerate() {
                let is_read = live[i as usize]
                    && self
                        .own_reads_op_name(i)
                        .is_some_and(|n| n.starts_with("textureLoad."));
                let Op::Call(_, args) = &self.insts[i as usize].op else {
                    continue;
                };
                let no_level = matches!(
                    args.get(2),
                    Some(V::Const(c)) if matches!(self.consts[*c as usize].1, Const::Undef)
                );
                let Some(&V::Inst(h)) = args.get(1).filter(|_| is_read && no_level) else {
                    continue;
                };
                if self.read_only(h).is_none() {
                    continue;
                }
                let place = self.place(V::Inst(h));
                let same = |w: &u32| writes.get(w).is_some_and(|to| !self.apart(place, *to));
                // Per block: whether any path from entry to the start of the block
                // passes a write/atomic/barrier that could alias `place`.
                let after = behind.entry(h).or_insert_with(|| {
                    let mut after = vec![false; self.blocks.len()];
                    let mut work: Vec<usize> = forward
                        .iter()
                        .copied()
                        .filter(|&blk| body(blk).any(|inst| same(&inst)))
                        .collect();
                    while let Some(blk) = work.pop() {
                        for &s in successors(self.term(blk)).iter() {
                            if !std::mem::replace(&mut after[s], true) {
                                work.push(s);
                            }
                        }
                    }
                    after
                });
                if !after[b] && !body(b).take(at).any(|inst| same(&inst)) {
                    reads.push((i, h));
                }
            }
        }
        // Emit at most one read-only annotation per original handle, placed
        // immediately after it so it dominates every use of the original handle.
        let mut made: HashMap<u32, V> = HashMap::new();
        for &(i, h) in &reads {
            let handle = match made.get(&h) {
                Some(&v) => v,
                None => {
                    let v = self.beside(h);
                    made.insert(h, v);
                    v
                }
            };
            // An unordered view covers a single mip level (0).
            let level = self.i32(0);
            if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                args[1] = handle;
                args[2] = level;
            }
        }
        reads.len()
    }

    /// Blocks reachable from block 0 in breadth-first order.
    fn own_reads_forward(&self) -> Vec<usize> {
        let mut seen = vec![false; self.blocks.len()];
        let mut order = Vec::new();
        let mut q = VecDeque::new();
        seen[0] = true;
        q.push_back(0);
        while let Some(b) = q.pop_front() {
            order.push(b);
            for &s in successors(self.term(b)).iter() {
                if s < seen.len() && !seen[s] {
                    seen[s] = true;
                    q.push_back(s);
                }
            }
        }
        order
    }

    /// `dx.op.<name>` suffix if instruction `i` calls a DXIL op.
    fn own_reads_op_name(&self, i: u32) -> Option<&str> {
        let Op::Call(f, _) = self.insts[i as usize].op else {
            return None;
        };
        self.funcs[f as usize].name.strip_prefix("dx.op.")
    }

    /// Whether a thread may observe writes to a texture after `i`:
    /// `Some(Some(place))` for a specific descriptor place, `Some(None)` for any texture.
    fn ends_first_reads(&self, i: u32) -> Option<Option<Place>> {
        let name = self.own_reads_op_name(i)?;
        let Op::Call(_, args) = &self.insts[i as usize].op else {
            return None;
        };
        let to = || args.get(1).and_then(|&h| self.place(h));
        match name.split('.').next().unwrap_or(name) {
            "textureStore" | "textureStoreSample" | "writeSamplerFeedback" => Some(to()),
            // Buffer atomics cannot alias textures; unknown handle kinds stay conservative.
            "atomicBinOp" | "atomicCompareExchange" => args
                .get(1)
                .and_then(|&h| self.kind(h))
                .is_none_or(|k| KINDS.contains(&(k & 0xff)))
                .then(to),
            "barrier" => args
                .get(1)
                .and_then(|&m| self.int_value(m))
                .is_none_or(|m| m & ORDERS_WRITES != 0)
                .then_some(None),
            "barrierByMemoryType" | "barrierByMemoryHandle" | "barrierByNodeRecordHandle" => {
                Some(None)
            }
            _ => None,
        }
    }

    /// Where in the resource heap handle `h`'s descriptor lives.
    fn place(&self, h: V) -> Option<Place> {
        let mut v = self.heap_handle_index(h)?;
        // Strip the out-of-bounds clamp select (`select past, max, idx`).
        if let V::Inst(i) = v
            && let Op::Select(_, V::Const(_), x) = self.insts[i as usize].op
        {
            v = x;
        }
        if let Some(n) = self.int_value(v) {
            return Some(Place {
                table: None,
                bytes: n << 5,
            });
        }
        let V::Inst(i) = v else { return None };
        let Op::Bin(Bin::LShr, at, by) = self.insts[i as usize].op else {
            return None;
        };
        if self.int_value(by) != Some(5) {
            return None;
        }
        if let V::Inst(i) = at
            && let Op::Bin(Bin::Add, table, n) = self.insts[i as usize].op
            && let Some(bytes) = self.int_value(n)
        {
            return Some(Place {
                table: Some(table),
                bytes,
            });
        }
        Some(Place {
            table: Some(at),
            bytes: 0,
        })
    }

    /// Whether `a` and `b` are provably distinct descriptors within the same table or heap.
    fn apart(&self, a: Option<Place>, b: Option<Place>) -> bool {
        let (Some(a), Some(b)) = (a, b) else {
            return false;
        };
        let one_table = match (a.table, b.table) {
            (None, None) => true,
            (Some(a), Some(b)) => self.alike(a, b, 8),
            _ => false,
        };
        one_table && a.bytes >> 5 != b.bytes >> 5
    }

    /// Whether `a` and `b` compute the same table base from root constants.
    /// (The same instruction is not unconditionally equal because inside a loop
    /// it may yield a different value on another iteration.)
    fn alike(&self, a: V, b: V, depth: u32) -> bool {
        let (V::Inst(x), V::Inst(y)) = (a, b) else {
            return a == b;
        };
        if depth == 0 {
            return false;
        }
        match (&self.insts[x as usize].op, &self.insts[y as usize].op) {
            (Op::Extract(a, i), Op::Extract(b, j)) => i == j && self.alike(*a, *b, depth - 1),
            (Op::Bin(o, a, b), Op::Bin(p, c, d)) => {
                o == p && self.alike(*a, *c, depth - 1) && self.alike(*b, *d, depth - 1)
            }
            (Op::Call(f, a), Op::Call(g, b)) => {
                let pure = self.own_reads_op_name(x).is_some_and(|n| {
                    n.starts_with("cbufferLoadLegacy.")
                        || n.starts_with("createHandleFromBinding")
                        || n.starts_with("annotateHandle")
                });
                f == g
                    && pure
                    && a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|(a, b)| self.alike(*a, *b, depth - 1))
            }
            _ => false,
        }
    }

    /// First property word of annotated handle `h`.
    fn kind(&self, h: V) -> Option<i64> {
        let V::Inst(i) = h else { return None };
        if self.own_reads_op_name(i) != Some("annotateHandle") {
            return None;
        }
        let Op::Call(_, args) = &self.insts[i as usize].op else {
            return None;
        };
        self.property(*args.get(2)?, 0)
    }

    /// Word `at` of resource properties aggregate `props`.
    fn property(&self, props: V, at: usize) -> Option<i64> {
        let V::Const(c) = props else { return None };
        match &self.consts[c as usize].1 {
            Const::Aggregate(fields) => match self.consts[*fields.get(at)? as usize].1 {
                Const::Int(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
    }

    /// Read-only property word for handle `h` if it is an eligible unordered
    /// single-sample heap texture view.
    fn read_only(&self, h: u32) -> Option<i64> {
        let kind = self.kind(V::Inst(h))?;
        let Op::Call(_, args) = &self.insts[h as usize].op else {
            return None;
        };
        let Some(V::Inst(of)) = args.get(1) else {
            return None;
        };
        (kind & UNORDERED != 0
            && kind & (ORDERED | COHERENT) == 0
            && KINDS.contains(&(kind & 0xff))
            && self.own_reads_op_name(*of) == Some("createHandleFromHeap"))
        .then_some(kind & !(UNORDERED | COUNTER))
    }

    /// Emits a read-only `annotateHandle` twin right after `h` in `h`'s block.
    fn beside(&mut self, h: u32) -> V {
        let kind = self.read_only(h).expect("checked by read_only");
        let inst = self.insts[h as usize].clone();
        let Op::Call(f, mut args) = inst.op else {
            unreachable!("annotateHandle is a call");
        };
        let V::Const(old) = args[2] else {
            unreachable!("resource properties are constant");
        };
        let of = self.consts[old as usize].0;
        let format = self.property(args[2], 1).expect("two property words");
        let i32t = self.int(32);
        let (kind, format) = (self.int_const(i32t, kind), self.int_const(i32t, format));
        args[2] = self.aggregate(of, &[kind, format]);
        let block = self
            .blocks
            .iter()
            .position(|b| b.body.contains(&h))
            .expect("handle in block");
        let v = self.push(block, inst.ty, Op::Call(f, args));
        let body = &mut self.blocks[block].body;
        let new = body.pop().expect("just pushed");
        let at = body.iter().position(|&i| i == h).expect("handle present");
        body.insert(at + 1, new);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Cast, Rmw, Term, pred};
    use super::*;

    struct Made {
        m: Module,
        handles: [V; 2],
        load: V,
        store: V,
        barrier: V,
        atomic: V,
    }

    #[derive(Clone, Copy)]
    enum At {
        Heap(u32),
        Table(u8, u32),
    }

    fn module(kinds: [u32; 2]) -> Made {
        module_at(kinds, [At::Heap(3), At::Heap(4)])
    }

    fn module_at(kinds: [u32; 2], at: [At; 2]) -> Made {
        let mut m = Module::default();
        let void = m.void();
        let i1 = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let i8p = m.ptr(i8t);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let two = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let cb_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32t, i32t, i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let from_bind_ty = m.func_ty(handle, vec![i32t, bind, i32t, i1]);
        let from_bind = m.function("dx.op.createHandleFromBinding", from_bind_ty, Some(Attr::ReadNone), false);
        let from_heap_ty = m.func_ty(handle, vec![i32t, i32t, i1, i1]);
        let from_heap = m.function("dx.op.createHandleFromHeap", from_heap_ty, Some(Attr::ReadNone), false);
        let annotate_ty = m.func_ty(handle, vec![i32t, handle, two]);
        let annotate = m.function("dx.op.annotateHandle", annotate_ty, Some(Attr::ReadNone), false);
        let cb_ty = m.func_ty(cb_ret, vec![i32t, handle, i32t]);
        let cb = m.function("dx.op.cbufferLoadLegacy.i32", cb_ty, Some(Attr::ReadOnly), false);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(
            res_ret,
            vec![i32t, handle, i32t, i32t, i32t, i32t, i32t, i32t, i32t],
        );
        let load = m.function("dx.op.textureLoad.f32", load_ty, Some(Attr::ReadOnly), false);
        let store_ty = m.func_ty(
            void,
            vec![i32t, handle, i32t, i32t, i32t, f32t, f32t, f32t, f32t, i8t],
        );
        let store = m.function("dx.op.textureStore.f32", store_ty, Some(Attr::NoUnwind), false);
        let barrier_ty = m.func_ty(void, vec![i32t, i32t]);
        let barrier = m.function("dx.op.barrier", barrier_ty, Some(Attr::NoUnwind), false);
        let atomic_ty = m.func_ty(i32t, vec![i32t, handle, i32t, i32t, i32t, i32t, i32t]);
        let atomic = m.function("dx.op.atomicBinOp.i32", atomic_ty, Some(Attr::NoUnwind), false);

        for _ in 0..3 {
            m.new_block();
        }
        // User-data CBV (table 0 and table 1 live in separate words; table 2 is thread-dependent).
        let (c0, c2, c217, no) = (m.i32(0), m.i8(2), m.i32(217), m.bool(false));
        let b_agg = m.aggregate(bind, &[c0, c0, c0, c2]);
        let ud_raw = m.call(0, from_bind, vec![c217, b_agg, c0, no]);
        let (c13, c16, c216) = (m.i32(13), m.i32(16), m.i32(216));
        let ud_props = m.aggregate(two, &[c13, c16]);
        let ud = m.call(0, annotate, vec![c216, ud_raw, ud_props]);
        let c104 = m.i32(104);
        let ud_row = m.call(0, cb, vec![c104, ud, c0]);
        let t0 = m.extract(0, ud_row, 0);
        let t1 = m.extract(0, ud_row, 1);
        let c93 = m.i32(93);
        let t2 = m.call(0, tid, vec![c93, c0]);
        let tables = [t0, t1, t2];

        let most = m.i32(100_000);
        let five = m.i32(5);
        let handles = [0, 1].map(|idx| {
            let place = match at[idx] {
                At::Heap(n) => m.i32(n),
                At::Table(table, bytes) => {
                    let bytes = m.i32(bytes);
                    let sum = m.bin(0, Bin::Add, tables[table as usize], bytes);
                    let shifted = m.bin(0, Bin::LShr, sum, five);
                    let past = m.cmp(0, pred::IUGT, shifted, most);
                    m.select(0, past, most, shifted)
                }
            };
            let code = m.i32(218);
            let h = m.call(0, from_heap, vec![code, place, no, no]);
            let (kind, format, code) = (m.i32(kinds[idx]), m.i32(0x409), m.i32(216));
            let p = m.aggregate(two, &[kind, format]);
            m.call(0, annotate, vec![code, h, p])
        });
        m.terminate(0, Term::Br(1));
        m.terminate(1, Term::Br(2));
        m.terminate(2, Term::Ret);
        Made {
            m,
            handles,
            load,
            store,
            barrier,
            atomic,
        }
    }

    impl Made {
        fn read(&mut self, block: usize, h: usize) -> u32 {
            let m = &mut self.m;
            let i32t = m.int(32);
            let (code, x, none) = (m.i32(66), m.i32(3), m.undef(i32t));
            let r = m.call(
                block,
                self.load,
                vec![code, self.handles[h], none, x, x, none, none, none, none],
            );
            let v = m.extract(block, r, 0);
            let i = m.int(32);
            let sum = m.global("sum", i, 3);
            let bits = m.cast(block, Cast::Bitcast, v, i);
            m.atomic(block, Rmw::Add, sum, bits);
            let V::Inst(r) = r else { panic!("a call") };
            r
        }

        fn write(&mut self, block: usize, h: usize) {
            let m = &mut self.m;
            let i32t = m.int(32);
            let (code, x, none, zero, all) =
                (m.i32(67), m.i32(3), m.undef(i32t), m.f32(0), m.i8(15));
            m.call(
                block,
                self.store,
                vec![code, self.handles[h], x, x, none, zero, zero, zero, zero, all],
            );
        }

        fn wait(&mut self, block: usize, mode: u32) {
            let (code, mode) = (self.m.i32(80), self.m.i32(mode));
            self.m.call(block, self.barrier, vec![code, mode]);
        }

        fn add(&mut self, block: usize, h: usize) {
            let m = &mut self.m;
            let i32t = m.int(32);
            let (code, op, x, none) = (m.i32(78), m.i32(0), m.i32(3), m.undef(i32t));
            m.call(block, self.atomic, vec![code, self.handles[h], op, x, x, none, x]);
        }

        fn read_only_now(&self, r: u32) -> bool {
            let Op::Call(_, args) = &self.m.insts[r as usize].op else {
                panic!("a call");
            };
            let kind = self.m.kind(args[1]).expect("annotated");
            let V::Inst(h) = args[1] else {
                panic!("a handle");
            };
            let Op::Call(_, of) = &self.m.insts[h as usize].op else {
                panic!("a call");
            };
            assert_eq!(self.m.property(of[2], 1), Some(0x409), "format preserved");
            assert_eq!(kind & 0xff, 2, "kind preserved");
            if kind & UNORDERED == 0 {
                assert_eq!(self.m.int_value(args[2]), Some(0), "mip level 0");
                assert_eq!(kind & !0xff, 0);
            }
            kind & UNORDERED == 0
        }
    }

    const PLAIN: u32 = 2 | (1 << 12);

    #[test]
    fn a_read_before_every_write_of_its_texture_is_read_only() {
        let mut p = module([PLAIN; 2]);
        let first = p.read(0, 0);
        p.write(1, 0);
        let (behind, other, last) = (p.read(1, 0), p.read(1, 1), p.read(2, 0));
        assert_eq!(p.m.read_before_own_writes(), 2);
        assert_eq!(
            [first, behind, other, last].map(|r| p.read_only_now(r)),
            [true, false, true, false]
        );
        p.m.write();
        // A group-memory-only barrier does not order UAV texture writes.
        for (mode, taken) in [(1 | 8, 1), (1 | 2, 0), (4, 0)] {
            let mut p = module([PLAIN; 2]);
            p.wait(0, mode);
            p.read(1, 0);
            p.write(2, 0);
            assert_eq!(p.m.read_before_own_writes(), taken, "barrier mode {mode}");
        }
        // Buffer atomics do not block texture reads; texture atomics on the same handle do.
        for (h, kind, taken) in [(0, PLAIN, 0), (1, PLAIN, 1), (1, 12 | (1 << 12), 1)] {
            let mut p = module([PLAIN, kind]);
            p.add(0, h);
            p.read(1, 0);
            assert_eq!(
                p.m.read_before_own_writes(),
                taken,
                "atomic on handle {h} kind {kind:#x}"
            );
        }
    }

    #[test]
    fn another_place_of_one_table_is_another_texture() {
        use At::{Heap, Table};
        for (read, written, taken) in [
            (Table(0, 576), Table(0, 480), 1),
            (Table(0, 576), Table(0, 576), 0),
            (Table(0, 576), Table(0, 580), 0),
            (Table(0, 576), Table(1, 480), 0),
            (Table(2, 576), Table(2, 480), 0),
            (Table(0, 576), Heap(3), 0),
            (Heap(3), Heap(3), 0),
            (Heap(3), Heap(4), 1),
        ] {
            let mut p = module_at([PLAIN; 2], [read, written]);
            p.write(0, 1);
            p.read(1, 0);
            assert_eq!(p.m.read_before_own_writes(), taken);
            p.m.write();
        }
    }

    #[test]
    fn a_read_before_a_write_in_one_loop_stays() {
        for (round, taken) in [(false, 1), (true, 0)] {
            let mut p = module([PLAIN; 2]);
            let r = p.read(1, 0);
            p.write(1, 0);
            if round {
                let i1 = p.m.int(1);
                let some = p.m.undef(i1);
                p.m.terminate(1, Term::CondBr(some, 1, 2));
            }
            assert_eq!(p.m.read_before_own_writes(), taken, "round {round}");
            assert_eq!(p.read_only_now(r), taken == 1);
        }
    }

    #[test]
    fn coherent_and_ordered_views_stay() {
        for (kind, taken) in [
            (PLAIN, 1),
            (PLAIN | (1 << 14), 0),
            (PLAIN | (1 << 13), 0),
            (2, 0),
            (3 | (1 << 12), 0),
            (8 | (1 << 12), 0),
        ] {
            let mut p = module([kind, PLAIN]);
            p.read(0, 0);
            p.write(1, 0);
            assert_eq!(p.m.read_before_own_writes(), taken, "{kind:#x}");
        }
    }

    #[test]
    fn one_handle_gets_one_twin() {
        let mut p = module([PLAIN; 2]);
        p.read(0, 0);
        p.read(1, 0);
        p.write(2, 0);
        let before = p.m.written_calls("dx.op.annotateHandle");
        assert_eq!(p.m.read_before_own_writes(), 2);
        assert_eq!(p.m.written_calls("dx.op.annotateHandle"), before + 1);
        let V::Inst(h) = p.handles[0] else {
            panic!("a handle");
        };
        let body = &p.m.blocks[0].body;
        let at = body.iter().position(|&i| i == h).expect("handle present");
        assert_eq!(p.m.kind(V::Inst(body[at + 1])), Some(2));
        let mut none = module([PLAIN; 2]);
        none.write(0, 0);
        none.read(1, 0);
        none.read(1, 0);
        let was = none.m.write();
        assert_eq!(none.m.read_before_own_writes(), 0);
        assert_eq!(none.m.write(), was);
    }

    #[test]
    fn direct_air_lowers_rewritten_uav_load_as_access_read() {
        use crate::emit::air::TopAbSlot;
        use crate::emit::air::lower::lower_compute_module;

        // Build a compute shader that reads heap UAV texture 0 before writing it.
        let mut p = module([PLAIN; 2]);
        let r = p.read(0, 0);
        p.write(1, 0);
        let slots = [TopAbSlot::UserData { dwords: 4 }];

        let bc_before = lower_compute_module(&p.m, [8, 8, 1], &slots)
            .expect("Direct-AIR should lower pre-pass compute UAV read");
        assert_eq!(&bc_before[0..4], b"BC\xC0\xDE");

        assert_eq!(p.m.read_before_own_writes(), 1);
        assert!(p.read_only_now(r));

        let bc_after = lower_compute_module(&p.m, [8, 8, 1], &slots)
            .expect("Direct-AIR should lower post-pass own_reads compute shader");
        assert_eq!(&bc_after[0..4], b"BC\xC0\xDE");
        assert_ne!(
            bc_before, bc_after,
            "own_reads must change Direct-AIR access mode from read_write (3) to read (0)"
        );

        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        if std::path::Path::new(dis).exists() {
            let disasm = |tag: &str, bytes: &[u8]| -> String {
                let tmp = std::env::temp_dir()
                    .join(format!("hayt-air-own-reads-{tag}-{}.bc", std::process::id()));
                std::fs::write(&tmp, bytes).unwrap();
                let out = std::process::Command::new(dis)
                    .arg(&tmp)
                    .arg("-o")
                    .arg("-")
                    .output()
                    .unwrap();
                let _ = std::fs::remove_file(&tmp);
                assert!(out.status.success(), "llvm-dis failed on {tag}");
                String::from_utf8(out.stdout).unwrap()
            };
            let ir_before = disasm("before", &bc_before);
            let ir_after = disasm("after", &bc_after);
            let before_call = ir_before
                .lines()
                .find(|l| l.contains("air.read_texture_2d.v4f32"))
                .expect("before IR should contain air.read_texture_2d.v4f32");
            let after_call = ir_after
                .lines()
                .find(|l| l.contains("air.read_texture_2d.v4f32"))
                .expect("after IR should contain air.read_texture_2d.v4f32");
            assert!(
                before_call.contains(", i32 0, i32 3)"),
                "expected UAV read_write acc=3 before pass, got: {before_call}"
            );
            assert!(
                after_call.contains(", i32 0, i32 0)"),
                "expected SRV read acc=0 after own_reads pass, got: {after_call}"
            );
        }
    }
}
