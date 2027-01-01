//! Made-up wave64 compute programs for the two 32-lane halves, against a
//! lane-by-lane model of the console: every program is free of data races by
//! the console's rules (one wave of 64 runs each instruction in step; waves
//! of a group meet only at barriers), so its result is one and only one.
//! `tools/tests/halves-fuzz.sh` runs them on the GPU.

use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const EXEC: u32 = 126;
const VCC: u32 = 106;
/// Pages of the buffer and of group-shared memory the programs share.
const UAVS: usize = 3;
const LDS: usize = 2;
/// `v8..v16`: the lanes' values; `s20..s28`: the wave's; `s28..s36`: four
/// lane masks.
const VALS: u32 = 8;
const V0: u32 = 8;
const S0: u32 = 20;
const M0: u32 = 28;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn n(&mut self, n: u32) -> u32 {
        (self.next() % u64::from(n)) as u32
    }
    fn val(&mut self) -> u32 {
        V0 + self.n(VALS)
    }
    fn s(&mut self) -> u32 {
        S0 + self.n(8)
    }
    fn mask(&mut self) -> u32 {
        M0 + 2 * self.n(4)
    }
    fn one_in(&mut self, n: u32) -> bool {
        self.n(n) == 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Alu {
    Add,
    Xor,
    And,
    Or,
    Min,
    Max,
    Mul24,
}
impl Alu {
    const ALL: [Alu; 7] = [Alu::Add, Alu::Xor, Alu::And, Alu::Or, Alu::Min, Alu::Max, Alu::Mul24];
    fn op(self) -> u32 {
        [0x25, 0x1d, 0x1b, 0x1c, 0x13, 0x14, 0x0b][self as usize]
    }
    fn of(self, a: u32, b: u32) -> u32 {
        match self {
            Alu::Add => a.wrapping_add(b),
            Alu::Xor => a ^ b,
            Alu::And => a & b,
            Alu::Or => a | b,
            Alu::Min => a.min(b),
            Alu::Max => a.max(b),
            Alu::Mul24 => (a & 0xFF_FFFF).wrapping_mul(b & 0xFF_FFFF),
        }
    }
}

/// `eq`, `lt`, `gt`, `ne` on unsigned values.
#[derive(Clone, Copy, Debug)]
struct Cmp(u32);
impl Cmp {
    /// The VOPC opcode.
    fn op(self) -> u32 {
        [0xc2, 0xc1, 0xc4, 0xc5][self.0 as usize]
    }
    fn of(self, a: u32, b: u32) -> bool {
        match self.0 {
            0 => a == b,
            1 => a < b,
            2 => a > b,
            _ => a != b,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Perm {
    /// `ds_swizzle_b32` in mask mode.
    Swizzle { and: u32, or: u32, xor: u32 },
    /// `ds_bpermute_b32` by `v<at>`.
    Bpermute { at: u32 },
    /// DPP16 `v_mov_b32` (`ctrl` with [`DPP_FI`] or not).
    Dpp { ctrl: u32, row: u32, bank: u32, zero: bool },
    Dpp8 { sel: u32 },
    /// `v_permlanex16_b32`; `fi`: lanes outside EXEC give theirs too.
    /// (`v_permlane16_b32`, its own row, is not translated.)
    Lanes16 { fi: bool, lo: u32, hi: u32 },
}

/// With a DPP16 control: lanes outside EXEC give theirs too (`FI`).
const DPP_FI: u32 = 1 << 10;

#[derive(Clone, Copy, Debug, PartialEq)]
struct At {
    lds: bool,
    page: usize,
    /// The wave `r` on from the reader's.
    r: u32,
    /// Element `(lane & m) ^ c` of that wave's 64.
    c: u32,
    m: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Load,
    Store,
    /// An atomic without a return.
    Atomic(u8),
    /// An atomic whose old value is read, or a compare-and-swap loop.
    Returning,
}

#[derive(Clone, Copy, Debug)]
enum Mem {
    Load { d: u32, glc: bool },
    Store { v: u32 },
    Atomic { op: u8, v: u32, ret: Option<u32> },
    /// Add `v<v>` of every lane to one dword, by compare and swap.
    Cas { v: u32 },
}

/// `add`, `umin`, `umax`, `and`, `or`, `xor`: (MUBUF, DS) opcodes.
const ATOMICS: [(u32, u32); 6] = [(0x32, 0x00), (0x36, 0x07), (0x38, 0x08), (0x39, 0x09), (0x3a, 0x0a), (0x3b, 0x0b)];
fn atomic(op: u8, old: u32, v: u32) -> u32 {
    match op {
        0 => old.wrapping_add(v),
        1 => old.min(v),
        2 => old.max(v),
        3 => old & v,
        4 => old | v,
        _ => old ^ v,
    }
}

#[derive(Clone, Debug)]
enum Op {
    Alu { f: Alu, d: u32, a: u32, b: u32 },
    Shift { left: bool, d: u32, by: u32, a: u32 },
    /// `v_cndmask_b32 d, a, b, s[m:m+1]`.
    Select { d: u32, a: u32, b: u32, m: u32 },
    Ballot { c: Cmp, m: u32, a: u32, b: u32 },
    FromScalar { d: u32, s: u32 },
    ScalarAlu { d: u32, a: u32, b: u32, mul: bool },
    Count { d: u32, m: u32 },
    First { d: u32, m: u32 },
    Mbcnt { d: u32, m: u32 },
    ReadLane { d: u32, a: u32, lane: Result<u32, u32> },
    WriteLane { d: u32, s: u32, lane: Result<u32, u32> },
    ReadFirst { d: u32, a: u32 },
    Perm { d: u32, a: u32, p: Perm },
    /// The console compiler's whole-wave reduction.
    Reduce { f: Alu, d: u32, a: u32 },
    Mem(Mem, At),
    Delay { upper: bool, turns: u32 },
}

#[derive(Clone, Debug)]
enum Stmt {
    /// With its number, for `HAYT_FUZZ_DROP`.
    Op(Op, usize),
    Barrier { wait: bool },
    WaitStores,
    /// A scalar put back after a region only some lanes ran.
    Reset { s: u32, k: u32 },
    If { c: Result<(Cmp, u32, u32), u32>, then: Vec<Stmt>, other: Vec<Stmt>, skip: bool },
    Loop { n: u32, body: Vec<Stmt> },
    /// `1 + (v<a> & 3)` passes per lane.
    Leave { a: u32, body: Vec<Stmt> },
}

// ---- race check ----

#[derive(Clone, Copy)]
struct Access {
    kind: Kind,
    at: At,
    landed: bool,
    /// Made in code only some lanes run.
    divergent: bool,
}

#[derive(Clone, Default)]
struct Since(Vec<Access>);

#[derive(PartialEq, PartialOrd)]
enum Needs {
    Nothing,
    Wait,
    Barrier,
}

impl Since {
    fn needs(&self, kind: Kind, at: At, group: u32, divergent: bool) -> Needs {
        let mut most = Needs::Nothing;
        for x in &self.0 {
            if x.at.lds != at.lds || x.at.page != at.page {
                continue;
            }
            let writes = |k: Kind| k != Kind::Load;
            if !writes(x.kind) && !writes(kind) {
                continue;
            }
            if matches!((x.kind, kind), (Kind::Atomic(a), Kind::Atomic(b)) if a == b) {
                continue;
            }
            let n = if x.at.r != at.r && group > 64 {
                Needs::Barrier
            } else if x.at.c == at.c && x.at.m == 63 && at.m == 63 {
                Needs::Nothing
            } else if at.lds {
                // One wave's group-shared memory is ordered by its lockstep;
                // the compiler of a larger group keeps its barriers. The
                // halves order a read after a write and a write after a
                // read, but not two writes, nor two accesses both in code
                // only some lanes run (`lower::barriers`, documented there).
                if group > 64 || writes(x.kind) && writes(kind) || x.divergent && divergent {
                    Needs::Barrier
                } else {
                    Needs::Nothing
                }
            } else if !writes(x.kind) {
                Needs::Barrier
            } else if x.landed {
                Needs::Nothing
            } else {
                Needs::Wait
            };
            if n > most {
                most = n;
            }
        }
        most
    }
    fn add(&mut self, kind: Kind, at: At, divergent: bool) {
        self.0.push(Access { kind, at, landed: false, divergent });
    }
    fn wait(&mut self) {
        for x in &mut self.0 {
            x.landed = true;
        }
    }
}

// ---- generator ----

struct Gen {
    rng: Rng,
    group: u32,
    since: Since,
    ids: usize,
    /// Lane masks and scalars written in the open divergent regions.
    written: Vec<u32>,
    mem: bool,
}

#[derive(Clone, Copy)]
struct Ctx {
    divergent: bool,
    /// Every lane of every wave has its EXEC bit set.
    full: bool,
    depth: u32,
}

impl Gen {
    fn op(&mut self, o: Op) -> Stmt {
        self.ids += 1;
        Stmt::Op(o, self.ids)
    }

    fn lane(&mut self) -> Result<u32, u32> {
        if self.rng.one_in(3) {
            Err(self.rng.s())
        } else if self.rng.one_in(3) {
            Ok([0, 31, 32, 33, 63][self.rng.n(5) as usize])
        } else {
            Ok(self.rng.n(64))
        }
    }

    fn perm(&mut self) -> Perm {
        let r = &mut self.rng;
        match r.n(5) {
            0 => Perm::Swizzle { and: if r.one_in(3) { r.n(32) } else { 31 }, or: if r.one_in(4) { r.n(32) } else { 0 }, xor: r.n(32) },
            1 => Perm::Bpermute { at: r.val() },
            2 => {
                let ctrl = match r.n(6) {
                    0 => r.n(256),
                    1 => 0x101 + r.n(15),
                    2 => 0x111 + r.n(15),
                    3 => 0x121 + r.n(15),
                    4 => [0x140, 0x141][r.n(2) as usize],
                    _ => 0x161 + r.n(15),
                };
                let mask = |r: &mut Rng| if r.one_in(3) { r.n(16) } else { 15 };
                Perm::Dpp { ctrl, row: mask(r), bank: mask(r), zero: r.one_in(2) }
            }
            3 => Perm::Dpp8 { sel: r.n(1 << 24) },
            _ => Perm::Lanes16 { fi: false, lo: r.next() as u32, hi: r.next() as u32 },
        }
    }

    fn at(&mut self) -> At {
        let lds = self.rng.one_in(2);
        let waves = self.group / 64;
        At {
            lds,
            page: self.rng.n(if lds { LDS as u32 } else { UAVS as u32 }) as usize,
            r: if self.rng.one_in(3) { self.rng.n(waves) } else { 0 },
            c: match self.rng.n(4) {
                0 => 0,
                1 => 32,
                2 => 32 | self.rng.n(32),
                _ => self.rng.n(64),
            },
            m: 63,
        }
    }

    /// A memory access, with the sync the console would need ahead of it.
    fn access(&mut self, ctx: Ctx, out: &mut Vec<Stmt>) {
        let mut at = self.at();
        let v = self.rng.val();
        let op = self.rng.n(6) as u8;
        let (mem, kind) = match self.rng.n(12) {
            0..=3 => (Mem::Load { d: self.rng.val(), glc: self.rng.one_in(2) }, Kind::Load),
            4..=7 => (Mem::Store { v }, Kind::Store),
            8 => (Mem::Atomic { op, v, ret: None }, Kind::Atomic(op)),
            9 => {
                at.m = [0, 3, 31, 32][self.rng.n(4) as usize];
                at.c &= !at.m & 63 | at.m;
                (Mem::Atomic { op, v, ret: None }, Kind::Atomic(op))
            }
            10 => (Mem::Atomic { op, v, ret: Some(self.rng.val()) }, Kind::Returning),
            _ => {
                at.m = 0;
                (Mem::Cas { v }, Kind::Returning)
            }
        };
        match self.since.needs(kind, at, self.group, ctx.divergent) {
            Needs::Nothing => {}
            Needs::Wait if !ctx.divergent && self.rng.n(4) != 0 => {
                out.push(Stmt::WaitStores);
                self.since.wait();
            }
            _ if ctx.divergent => return,
            _ => {
                out.push(Stmt::Barrier { wait: true });
                self.since = Since::default();
            }
        }
        self.since.add(kind, at, ctx.divergent);
        out.push(self.op(Op::Mem(mem, at)));
    }

    fn lane_op(&mut self, ctx: Ctx) -> Op {
        loop {
            let (d, a, b) = (self.rng.val(), self.rng.val(), self.rng.val());
            let op = match self.rng.n(20) {
                0 | 1 => Op::Alu { f: Alu::ALL[self.rng.n(7) as usize], d, a, b },
                2 => Op::Shift { left: self.rng.one_in(2), d, by: self.rng.n(32), a },
                3 => Op::Select { d, a, b, m: self.rng.mask() },
                4 | 5 => {
                    let m = self.rng.mask();
                    if ctx.divergent {
                        self.written.extend([m, m + 1]);
                    }
                    Op::Ballot { c: Cmp(self.rng.n(4)), m, a, b }
                }
                6 => Op::FromScalar { d, s: S0 + self.rng.n(16) },
                7 => Op::ScalarAlu { d: self.scalar(ctx), a: self.rng.s(), b: self.rng.s(), mul: self.rng.one_in(2) },
                8 => Op::Count { d: self.scalar(ctx), m: self.rng.mask() },
                9 => Op::First { d: self.scalar(ctx), m: self.rng.mask() },
                10 => Op::Mbcnt { d, m: self.rng.mask() },
                11 => Op::ReadLane { d: self.scalar(ctx), a, lane: self.lane() },
                // (In a branch the named lane's thread may not be: a halves'
                // limit the translator documents, `lower::lane_slots`.)
                12 if !ctx.divergent => Op::WriteLane { d, s: self.rng.s(), lane: self.lane() },
                13 => Op::ReadFirst { d: self.scalar(ctx), a },
                14..=16 if ctx.full => Op::Perm { d, a, p: self.perm() },
                17 => Op::Reduce { f: [Alu::Add, Alu::Min, Alu::Max, Alu::Or, Alu::And, Alu::Xor][self.rng.n(6) as usize], d, a },
                18 => Op::Delay { upper: self.rng.one_in(2), turns: 1 + self.rng.n(1500) },
                _ => continue,
            };
            return op;
        }
    }

    fn scalar(&mut self, ctx: Ctx) -> u32 {
        let s = self.rng.s();
        if ctx.divergent {
            self.written.push(s);
        }
        s
    }

    /// Puts back what a divergent region wrote: after it the halves of a
    /// wave need not agree on those.
    fn resets(&mut self, from: usize, ctx: Ctx, out: &mut Vec<Stmt>) {
        let mut w: Vec<u32> = self.written[from..].to_vec();
        w.sort_unstable();
        w.dedup();
        if !ctx.divergent {
            self.written.truncate(from);
        }
        for s in w {
            out.push(Stmt::Reset { s, k: self.rng.n(60) });
        }
    }

    fn block(&mut self, ctx: Ctx, len: u32) -> Vec<Stmt> {
        let mut out = Vec::new();
        for _ in 0..len {
            match self.rng.n(40) {
                0..=2 if ctx.depth < 2 => {
                    let c = if self.rng.one_in(3) {
                        Err(self.rng.mask())
                    } else {
                        Ok((Cmp(self.rng.n(4)), self.rng.val(), self.rng.val()))
                    };
                    // Often a condition on the lane itself.
                    if self.rng.one_in(2) {
                        if let Ok((_, a, _)) = c {
                            let by = self.rng.n(6);
                            let lane = self.op(Op::Mbcnt { d: a, m: EXEC });
                            let cut = self.op(Op::Shift { left: false, d: a, by, a });
                            out.extend([lane, cut]);
                        }
                    }
                    let inner = Ctx { divergent: true, full: false, depth: ctx.depth + 1 };
                    let from = self.written.len();
                    let n = 1 + self.rng.n(6);
                    let then = self.block(inner, n);
                    // (A scalar one arm wrote is not for the other: the
                    // halves need not both have run it.)
                    let other = if self.written.len() == from && self.rng.one_in(2) {
                        let n = 1 + self.rng.n(4);
                        self.block(inner, n)
                    } else {
                        Vec::new()
                    };
                    out.push(Stmt::If { c, then, other, skip: self.rng.one_in(2) });
                    self.resets(from, ctx, &mut out);
                }
                3 if ctx.depth < 2 => {
                    let n = 2 + self.rng.n(2);
                    let inner = Ctx { depth: ctx.depth + 1, ..ctx };
                    let len = 1 + self.rng.n(6);
                    let mem = self.mem;
                    self.mem = mem && !ctx.divergent;
                    let mut body = self.block(inner, len);
                    self.mem = mem;
                    // A second pass must be as free of races as the first.
                    if !ctx.divergent && !self.pass(&body) {
                        body.insert(0, Stmt::Barrier { wait: true });
                        self.since = Since::default();
                        self.pass(&body);
                    }
                    out.push(Stmt::Loop { n, body });
                }
                4 if ctx.depth < 2 => {
                    let a = self.rng.val();
                    let inner = Ctx { divergent: true, full: false, depth: ctx.depth + 1 };
                    let from = self.written.len();
                    let len = 1 + self.rng.n(4);
                    let mem = self.mem;
                    self.mem = false;
                    let body = self.block(inner, len);
                    self.mem = mem;
                    out.push(Stmt::Leave { a, body });
                    self.resets(from, ctx, &mut out);
                }
                5 if !ctx.divergent => {
                    // A barrier alone does not wait for buffer stores.
                    let uav = self.since.0.iter().any(|x| !x.at.lds && x.kind != Kind::Load && !x.landed);
                    out.push(Stmt::Barrier { wait: self.rng.n(3) != 0 || uav });
                    self.since = Since::default();
                }
                6 => {
                    out.push(Stmt::WaitStores);
                    if !ctx.divergent {
                        self.since.wait();
                    }
                }
                7..=17 if self.mem => self.access(ctx, &mut out),
                _ => {
                    let o = self.lane_op(ctx);
                    out.push(self.op(o));
                }
            }
        }
        out
    }

    /// Whether `body`, run once more after what is on record, needs no sync
    /// it does not have.
    fn pass(&mut self, body: &[Stmt]) -> bool {
        for s in body {
            match s {
                Stmt::Barrier { .. } => self.since = Since::default(),
                Stmt::WaitStores => self.since.wait(),
                Stmt::Op(Op::Mem(mem, at), _) => {
                    let kind = match mem {
                        Mem::Load { .. } => Kind::Load,
                        Mem::Store { .. } => Kind::Store,
                        Mem::Atomic { op, ret: None, .. } => Kind::Atomic(*op),
                        _ => Kind::Returning,
                    };
                    if self.since.needs(kind, *at, self.group, false) != Needs::Nothing {
                        return false;
                    }
                    self.since.add(kind, *at, false);
                }
                Stmt::If { then, other, .. } => {
                    if !self.pass(then) || !self.pass(other) {
                        return false;
                    }
                }
                Stmt::Loop { body, .. } | Stmt::Leave { body, .. } => {
                    if !self.pass(body) {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }
}

pub(super) struct Case {
    body: Vec<Stmt>,
    pub(super) group: u32,
    seeds: [u32; VALS as usize],
}

/// Seeds from here on are the programs written out below, each a thing the
/// made-up ones found.
const FOUND: u64 = 1 << 40;

/// `v8..v16` from a thread's number, then `body`.
fn found(n: u64) -> Option<Case> {
    let op = |o| Stmt::Op(o, 0);
    let body = match n {
        // The lane an SGPR names is its low six bits.
        0 => vec![
            Stmt::Reset { s: 20, k: 40 },
            op(Op::ScalarAlu { d: 20, a: 20, b: 20, mul: false }), // 80: lane 16
            op(Op::ScalarAlu { d: 21, a: 20, b: 20, mul: true }),  // 6400: lane 0
            op(Op::WriteLane { d: 8, s: 20, lane: Err(20) }),
            op(Op::WriteLane { d: 9, s: 20, lane: Err(21) }),
            op(Op::ReadLane { d: 22, a: 10, lane: Err(20) }),
            op(Op::ReadLane { d: 23, a: 11, lane: Err(21) }),
        ],
        // A reduction in a branch, which halves refuse without their
        // switches, then a write of its register by some lanes: the lanes
        // keeping the reduction had 0.
        1 => vec![
            Stmt::If { c: Err(30), then: vec![op(Op::Reduce { f: Alu::Add, d: 12, a: 15 })], other: vec![], skip: true },
            Stmt::If { c: Err(28), then: vec![op(Op::Select { d: 12, a: 15, b: 10, m: 32 })], other: vec![], skip: false },
        ],
        // The same of a lane mask read as data in a loop lanes leave, as a
        // made-up program had it.
        2 => {
            let cmp = |c, a, b| Ok((Cmp(c), a, b));
            let when = |c, then, skip| Stmt::If { c, then, other: Vec::new(), skip };
            let reset = |s, k| Stmt::Reset { s, k };
            vec![
                when(cmp(1, 10, 9), vec![], true),
                reset(24, 31), reset(27, 43), reset(32, 0), reset(33, 37),
                Stmt::Leave { a: 15, body: vec![when(Err(28), vec![], false), reset(20, 30), reset(30, 3), reset(31, 4)] },
                reset(20, 53), reset(25, 59), reset(30, 44), reset(31, 3),
                when(cmp(0, 14, 13), vec![], false),
                reset(25, 49), reset(32, 9), reset(33, 37), reset(34, 47), reset(35, 27),
                when(Err(32), vec![], true),
                reset(22, 17),
                Stmt::Leave {
                    a: 10,
                    body: vec![
                        when(cmp(1, 15, 12), vec![op(Op::Reduce { f: Alu::Max, d: 14, a: 8 }), op(Op::FromScalar { d: 9, s: 34 })], false),
                        reset(21, 48), reset(24, 17),
                        op(Op::Ballot { c: Cmp(3), m: 34, a: 9, b: 9 }),
                        Stmt::Loop { n: 2, body: vec![op(Op::Alu { f: Alu::Or, d: 9, a: 13, b: 11 })] },
                        Stmt::Loop { n: 3, body: vec![Stmt::WaitStores] },
                    ],
                },
                reset(21, 54), reset(24, 4), reset(26, 12), reset(27, 41), reset(34, 50), reset(35, 8),
            ]
        }
        // A read of another lane (3 to 7: a permute, 8 and 9: one that takes
        // it whatever EXEC is, 9 by DPP) round a loop with a loop inside that
        // lanes leave one by one (6 and 7: none): a read that asked no ballot
        // whether the lane is there got 0 for the lanes still in the inner
        // loop, and in code only some lanes run (4 to 7) for those outside it.
        3..=9 => {
            let p = match n {
                9 => Perm::Dpp { ctrl: 0x140 | DPP_FI, row: 15, bank: 15, zero: false },
                _ => Perm::Lanes16 { fi: n == 8, lo: 0xf1d2_c7a3, hi: 0x0e70_2eb5 },
            };
            let mut round = vec![op(Op::Perm { d: 14, a: 10, p })];
            if !matches!(n, 6 | 7) {
                round.push(Stmt::Leave { a: 11, body: vec![] });
            }
            let mut body = vec![op(Op::Select { d: 11, a: 13, b: 12, m: 34 })];
            body.push(match n {
                4 | 6 => Stmt::Leave { a: 11, body: round },
                5 | 7 => Stmt::If { c: Err(28), then: vec![Stmt::Loop { n: 3, body: round }], other: vec![], skip: true },
                _ => Stmt::Loop { n: 3, body: round },
            });
            body
        }
        _ => return None,
    };
    let seeds = [0x1234_5678, 0x9abc_def1, 0x0fed_cba9, 0x7654_3210, 0x1357_9bdf, 0x2468_ace0, 5, 9];
    let seeds = if n < 3 { seeds } else { [0xc502_8519, 0x451c_fe73, 0x66db_1dc1, 0xddfd_8d06, 1, 0xb8b4_c689, 0xdc6a_6631, 0] };
    Some(Case { body, group: 64, seeds })
}

pub(super) fn case(seed: u64) -> Case {
    if let Some(made) = seed.checked_sub(FOUND).and_then(found) {
        return made;
    }
    let mut rng = Rng(seed.wrapping_mul(0x2545_F491_4F6C_DD1D));
    let group = [64, 64, 128, 256][rng.n(4) as usize];
    let mem = rng.n(4) != 0;
    let len = 4 + rng.n(24);
    let mut seeds = [0; VALS as usize];
    for s in &mut seeds {
        *s = rng.next() as u32;
        if rng.one_in(3) {
            *s &= 0x101;
        }
    }
    let mut g = Gen { rng, group, since: Since::default(), ids: 0, written: Vec::new(), mem };
    let body = g.block(Ctx { divergent: false, full: true, depth: 0 }, len);
    Case { body, group, seeds }
}

// ---- encoder ----

#[derive(Default)]
struct Enc(Vec<u32>);

impl Enc {
    fn sop1(&mut self, op: u32, d: u32, a: u32) {
        self.0.push(0xBE80_0000 | d << 16 | op << 8 | a);
    }
    fn sop2(&mut self, op: u32, d: u32, a: u32, b: u32) {
        self.0.push(0x8000_0000 | op << 23 | d << 16 | b << 8 | a);
    }
    /// A 32-bit constant as a source, the literal appended.
    fn s_mov_k(&mut self, d: u32, k: u32) {
        self.sop1(0x03, d, 255);
        self.0.push(k);
    }
    fn vop2(&mut self, op: u32, d: u32, a: u32, b: u32) {
        self.0.push(op << 25 | d << 17 | b << 9 | a);
    }
    /// `v<d> = k <op> v<b>`.
    fn vop2_k(&mut self, op: u32, d: u32, k: u32, b: u32) {
        self.vop2(op, d, 255, b);
        self.0.push(k);
    }
    fn v_mov(&mut self, d: u32, a: u32) {
        self.0.push(0x7E00_0200 | d << 17 | a);
    }
    fn vop3(&mut self, w: u32, d: u32, a: u32, b: u32, c: u32) {
        self.0.extend([w | d, a | b << 9 | c << 18]);
    }
    fn cmp(&mut self, op: u32, a: u32, b: u32) {
        self.0.push(0x7C00_0000 | op << 17 | b << 9 | a);
    }
    fn dpp(&mut self, word: u32, src: u32, ctrl: u32, zero: bool, bank: u32, row: u32) {
        self.0.extend([word, src | ctrl << 8 | u32::from(zero) << 19 | bank << 24 | row << 28]);
    }
    fn mubuf(&mut self, op: u32, data: u32, at: u32, glc: bool) {
        self.0.extend([0xE000_1000 | op << 18 | u32::from(glc) << 14, 0x8000_0000 | data << 8 | at]);
    }
    fn ds(&mut self, op: u32, offset: u32, addr: u32, d0: u32, d1: u32, dst: u32) {
        self.0.extend([0xD800_0000 | op << 18 | offset, dst << 24 | d1 << 16 | d0 << 8 | addr]);
    }
    /// A forward branch `op`, to be closed by [`Enc::land`].
    fn skip(&mut self, op: u32) -> usize {
        self.0.push(op << 16);
        self.0.len() - 1
    }
    fn land(&mut self, at: usize) {
        self.0[at] |= (self.0.len() - at - 1) as u32;
    }
    fn back(&mut self, op: u32, to: usize) {
        let off = to as i64 - self.0.len() as i64 - 1;
        self.0.push(op << 16 | off as u32 & 0xFFFF);
    }

    /// `v2`: the byte address of `at` for every lane.
    fn address(&mut self, at: At, group: u32) {
        self.vop2_k(0x25, 2, at.r * 64, 0);
        self.vop2_k(0x1b, 2, (group - 1) & !63 | at.m, 2);
        self.vop2_k(0x1d, 2, at.c, 2);
        self.vop2(0x1a, 2, 128 + 2, 2);
        self.vop2_k(0x25, 2, at.page as u32 * group * 4, 2);
        if !at.lds {
            self.vop2(0x25, 2, 13, 2);
        }
    }

    fn op(&mut self, o: &Op, group: u32) {
        let v = |r: u32| 256 + r;
        match *o {
            Op::Alu { f, d, a, b } => self.vop2(f.op(), d, v(a), b),
            Op::Shift { left, d, by, a } => self.vop2(if left { 0x1a } else { 0x16 }, d, 128 + by, a),
            Op::Select { d, a, b, m } => self.vop3(0xD501_0000, d, v(a), v(b), m),
            Op::Ballot { c, m, a, b } => self.vop3(0xD400_0000 | c.op() << 16, m, v(a), v(b), 0),
            Op::FromScalar { d, s } => self.v_mov(d, s),
            Op::ScalarAlu { d, a, b, mul } => self.sop2(if mul { 0x26 } else { 0x00 }, d, a, b),
            Op::Count { d, m } => self.sop1(0x10, d, m),
            Op::First { d, m } => self.sop1(0x14, d, m),
            Op::Mbcnt { d, m } => {
                self.vop3(0xD765_0000, d, m, 128, 0);
                self.vop3(0xD766_0000, d, m + 1, v(d), 0);
            }
            Op::ReadLane { d, a, lane } => self.vop3(0xD760_0000, d, v(a), lane.map_or_else(|s| s, |k| 128 + k), 0),
            Op::WriteLane { d, s, lane } => self.vop3(0xD761_0000, d, s, lane.map_or_else(|s| s, |k| 128 + k), 0),
            Op::ReadFirst { d, a } => self.0.push(0x7E00_0500 | d << 17 | v(a)),
            Op::Perm { d, a, p } => match p {
                Perm::Swizzle { and, or, xor } => self.ds(0x35, and | or << 5 | xor << 10, a, 0, 0, d),
                Perm::Bpermute { at } => {
                    // (The index is a byte address: lane times 4.)
                    self.vop2_k(0x1b, 3, 0x7C, at);
                    self.0.extend([0xDACC_0000, d << 24 | a << 8 | 3]);
                }
                Perm::Dpp { ctrl, row, bank, zero } => self.dpp(0x7E00_02FA | d << 17, a, ctrl, zero, bank, row),
                Perm::Dpp8 { sel } => self.0.extend([0x7E00_02E9 | d << 17, a | sel << 8]),
                Perm::Lanes16 { fi, lo, hi } => {
                    self.s_mov_k(66, lo);
                    self.s_mov_k(67, hi);
                    self.vop3(0xD778_0000 | u32::from(fi) << 11, d, v(a), 66, 67);
                }
            },
            Op::Reduce { f, d, a } => {
                let ident = if matches!(f, Alu::Min | Alu::And) { 193 } else { 128 };
                self.sop1(0x25, 60, 193); // s_or_saveexec_b64 s[60:61], -1
                self.vop3(0xD501_0000, 21, ident, v(a), 60);
                for n in [1, 2, 4, 8] {
                    self.dpp(f.op() << 25 | 21 << 17 | 21 << 9 | 0xFA, 21, 0x160 + n, false, 15, 15);
                }
                self.vop3(0xD778_0000, 22, v(21), 128, 128);
                self.vop2(f.op(), 21, v(22), 21);
                self.vop3(0xD760_0000, 62, v(21), 128 + 32, 0);
                self.vop2(f.op(), 21, 62, 21);
                self.vop3(0xD760_0000, 63, v(21), 128, 0);
                self.sop1(0x04, EXEC, 60);
                self.v_mov(d, 63);
            }
            Op::Mem(mem, at) => {
                self.address(at, group);
                match mem {
                    Mem::Load { d, glc } if !at.lds => self.mubuf(0x0C, d, 2, glc),
                    Mem::Load { d, .. } => self.ds(0x36, 0, 2, 0, 0, d),
                    Mem::Store { v } if !at.lds => self.mubuf(0x1C, v, 2, false),
                    Mem::Store { v } => self.ds(0x0D, 0, 2, v, 0, 0),
                    Mem::Atomic { op, v, ret } if !at.lds => {
                        // The return lands in the data register: a copy.
                        self.v_mov(23, 256 + v);
                        self.mubuf(ATOMICS[op as usize].0, 23, 2, ret.is_some());
                        if let Some(d) = ret {
                            self.v_mov(d, 256 + 23);
                        }
                    }
                    Mem::Atomic { op, v, ret: None } => self.ds(ATOMICS[op as usize].1, 0, 2, v, 0, 0),
                    Mem::Atomic { op, v, ret: Some(d) } => self.ds(ATOMICS[op as usize].1 + 0x20, 0, 2, v, 0, d),
                    Mem::Cas { v } => self.cas(v, at.lds),
                }
            }
            Op::Delay { upper, turns } => self.delay(upper, turns),
        }
    }

    /// `v24` the value seen, `v25` the new one; 200 turns at most (a lane
    /// fails only when another of the wave's 64 got through).
    fn cas(&mut self, v: u32, lds: bool) {
        if lds {
            self.ds(0x36, 0, 2, 0, 0, 24);
        } else {
            self.mubuf(0x0C, 24, 2, true);
        }
        self.sop1(0x04, 64, EXEC);
        self.sop1(0x03, 68, 128);
        let top = self.0.len();
        self.vop2(0x25, 25, 256 + v, 24);
        self.v_mov(26, 256 + 24);
        if lds {
            // ds_cmpst_rtn_b32: data0 compared with, data1 put.
            self.ds(0x30, 0, 2, 26, 25, 27);
        } else {
            self.mubuf(0x31, 25, 2, true);
            self.v_mov(27, 256 + 25);
        }
        self.v_mov(24, 256 + 27);
        self.cmp(0xd5, 256 + 27, 26); // v_cmpx_ne_u32
        let out = self.skip(0xBF88);
        self.sop2(0x00, 68, 68, 129);
        self.0.push(0xBF0A_0000 | 255 << 8 | 68);
        self.0.push(200);
        self.back(0xBF85, top);
        self.land(out);
        self.sop1(0x04, EXEC, 64);
    }

    /// Holds back the running lanes below, or from, 32 on of each wave.
    fn delay(&mut self, upper: bool, turns: u32) {
        self.v_mov(30, 256);
        self.vop3(0xD765_0000, 31, 193, 128, 0);
        self.vop3(0xD766_0000, 31, 193, 256 + 31, 0);
        if upper {
            self.cmp(0xc1, 128 + 31, 31); // 31 < lane
        } else {
            self.cmp(0xc4, 128 + 32, 31); // 32 > lane
        }
        self.sop1(0x24, 16, VCC);
        let out = self.skip(0xBF88);
        self.sop1(0x03, 18, 128);
        let top = self.0.len();
        self.vop2(0x0b, 30, 256 + 30, 30);
        self.vop2(0x25, 30, 128 + 13, 30);
        self.sop2(0x00, 18, 18, 129);
        self.0.push(0xBF0A_0000 | 255 << 8 | 18);
        self.0.push(turns);
        self.back(0xBF85, top);
        self.land(out);
        self.sop1(0x04, EXEC, 16);
        // Never equal, and no compiler knows it.
        self.cmp(0xc2, 255, 30);
        self.0.push(0x1234_5677);
        self.vop3(0xD501_0000, 30, 128, 129, VCC);
        self.vop2(0x25, 4, 256 + 30, 4);
    }

    fn block(&mut self, b: &[Stmt], group: u32, depth: u32, drop: &[usize]) {
        let save = 40 + 2 * depth;
        for s in b {
            match s {
                Stmt::Op(o, id) => {
                    if !drop.contains(id) {
                        self.op(o, group);
                    }
                }
                Stmt::Barrier { wait } => {
                    if *wait {
                        self.0.push(0xBBFD_0000);
                    }
                    self.0.push(0xBF8A_0000);
                }
                Stmt::WaitStores => self.0.extend([0xBBFD_0000, 0xBF8C_0000]),
                Stmt::Reset { s, k } => self.sop1(0x03, *s, 128 + k),
                Stmt::If { c, then, other, skip } => {
                    let mask = match *c {
                        Ok((c, a, b)) => {
                            self.cmp(c.op(), 256 + a, b);
                            VCC
                        }
                        Err(m) => m,
                    };
                    self.sop1(0x24, save, mask);
                    let over = skip.then(|| self.skip(0xBF88));
                    self.block(then, group, depth + 1, drop);
                    if let Some(at) = over {
                        self.land(at);
                    }
                    if !other.is_empty() {
                        self.sop2(0x15, EXEC, save, EXEC); // s_andn2_b64
                        let over = skip.then(|| self.skip(0xBF88));
                        self.block(other, group, depth + 1, drop);
                        if let Some(at) = over {
                            self.land(at);
                        }
                    }
                    self.sop1(0x04, EXEC, save);
                }
                Stmt::Loop { n, body } => {
                    let count = 50 + depth;
                    self.sop1(0x03, count, 128);
                    let top = self.0.len();
                    self.block(body, group, depth + 1, drop);
                    self.sop2(0x00, count, count, 129);
                    self.0.push(0xBF0A_0000 | (128 + n) << 8 | count);
                    self.back(0xBF85, top);
                }
                Stmt::Leave { a, body } => {
                    let (count, limit) = (32 + 2 * depth, 33 + 2 * depth);
                    self.vop2(0x1b, limit, 128 + 3, *a);
                    self.vop2(0x25, limit, 129, limit);
                    self.v_mov(count, 128);
                    self.sop1(0x04, save, EXEC);
                    let top = self.0.len();
                    self.block(body, group, depth + 1, drop);
                    self.vop2(0x25, count, 129, count);
                    self.cmp(0xd1, 256 + count, limit); // v_cmpx_lt_u32
                    self.back(0xBF89, top);
                    self.sop1(0x04, EXEC, save);
                }
            }
        }
    }
}

/// Dwords a group owns: the buffer pages, then what is left of the
/// group-shared pages and of the registers.
pub(super) fn dwords(group: u32) -> u32 {
    (UAVS + LDS + 3 * VALS as usize) as u32 * group
}

pub(super) fn words(case: &Case, drop: &[usize]) -> Vec<u32> {
    let t = case.group;
    let mut e = Enc::default();
    e.sop1(0x03, 7, 2); // s_mov_b32 s7, s2
    e.sop1(0x03, 2, 193);
    e.sop1(0x03, 3, 255);
    e.0.push(0x2101_6FAC);
    e.sop2(0x26, 12, 7, 255);
    e.0.push(1000);
    e.sop2(0x26, 13, 7, 255);
    e.0.push(dwords(t) * 4);
    e.vop2(0x1a, 1, 128 + 2, 0); // v1 = 4 * thread
    e.vop2(0x25, 5, 12, 0); // v5 = 1000 * group + thread
    for (i, k) in case.seeds.iter().enumerate() {
        e.vop2_k(0x0b, V0 + i as u32, 0x9E_3779 + i as u32, 5);
        e.vop2_k(0x1d, V0 + i as u32, *k, V0 + i as u32);
        if *k <= 0x101 {
            e.vop2_k(0x1b, V0 + i as u32, *k, V0 + i as u32);
        }
    }
    for i in 0..8 {
        e.sop2(0x26, S0 + i, 7, 255);
        e.0.push(case.seeds[i as usize] | 1);
        e.sop2(0x00, S0 + i, S0 + i, 128 + 7 * i);
    }
    for i in 0..4 {
        e.s_mov_k(M0 + 2 * i, case.seeds[i as usize].rotate_left(7));
        e.s_mov_k(M0 + 2 * i + 1, case.seeds[4 + i as usize].rotate_left(11));
    }
    // Group-shared memory starts at a value of each thread's own.
    for page in 0..LDS as u32 {
        e.vop2_k(0x25, 2, page * t * 4, 1);
        e.vop2_k(0x25, 3, 100_000 * (page + 1), 5);
        e.ds(0x0D, 0, 2, 3, 0, 0);
    }
    e.0.push(0xBF8A_0000);
    e.block(&case.body, t, 0, drop);
    e.0.extend([0xBBFD_0000, 0xBF8A_0000]);
    let mut to = UAVS as u32 * t;
    let mut store = |e: &mut Enc, v: u32| {
        e.vop2_k(0x25, 2, to * 4, 1);
        e.vop2(0x25, 2, 13, 2);
        e.mubuf(0x1C, v, 2, false);
        to += t;
    };
    for page in 0..LDS as u32 {
        e.vop2_k(0x25, 3, page * t * 4, 1);
        e.ds(0x36, 0, 3, 0, 0, 6);
        store(&mut e, 6);
    }
    for i in 0..VALS {
        store(&mut e, V0 + i);
    }
    for i in 0..2 * VALS {
        e.v_mov(6, S0 + i);
        store(&mut e, 6);
    }
    e.0.push(0xBF81_0000);
    e.0
}

// ---- the console, lane by lane ----

struct Wave {
    v: [[u32; 64]; 32],
    s: [u32; 128],
    exec: u64,
}

impl Wave {
    fn mask(&self, m: u32) -> u64 {
        if m == EXEC {
            self.exec
        } else {
            u64::from(self.s[m as usize]) | u64::from(self.s[m as usize + 1]) << 32
        }
    }
}

struct Model<'a> {
    waves: Vec<Wave>,
    /// The group's buffer dwords, and its group-shared ones.
    uav: &'a mut [u32],
    lds: Vec<u32>,
    group: u32,
    drop: &'a [usize],
    /// Set by the one case not compared, a known difference, not checked: a
    /// `v_readfirstlane_b32` in halves under an EXEC narrowed without a
    /// branch gives lane 0's value, the console the first active lane's. (A
    /// skip over an empty EXEC changes no lane, so it does not count as one.)
    unchecked: bool,
}

fn lanes(m: u64) -> impl Iterator<Item = usize> {
    (0..64).filter(move |l| m >> l & 1 == 1)
}

fn dpp_source(ctrl: u32, l: usize) -> Option<usize> {
    let n = (ctrl & 15) as usize;
    let (row, i) = (l & !15, l & 15);
    Some(match ctrl {
        0..=0xFF => (l & !3) | (ctrl >> (2 * (l & 3)) & 3) as usize,
        0x101..=0x10F => row | if i + n < 16 { i + n } else { return None },
        0x111..=0x11F => row | i.checked_sub(n)?,
        0x121..=0x12F => row | (i + 16 - n) % 16,
        0x140 => row | (15 - i),
        0x141 => (l & !7) | (7 - (l & 7)),
        _ => row | (i ^ n),
    })
}

impl Model<'_> {
    fn element(&self, w: usize, l: usize, at: At) -> usize {
        let wave = (w + at.r as usize) % (self.group as usize / 64);
        at.page * self.group as usize + wave * 64 + ((l as u32 & at.m) ^ at.c) as usize
    }

    fn op(&mut self, w: usize, o: &Op) {
        let exec = self.waves[w].exec;
        match *o {
            Op::Mem(mem, at) => {
                for l in lanes(exec) {
                    let i = self.element(w, l, at);
                    let cell = if at.lds { &mut self.lds[i] } else { &mut self.uav[i] };
                    let v = &mut self.waves[w].v;
                    match mem {
                        Mem::Load { d, .. } => v[d as usize][l] = *cell,
                        Mem::Store { v: a } => *cell = v[a as usize][l],
                        Mem::Atomic { op, v: a, ret } => {
                            let old = *cell;
                            *cell = atomic(op, old, v[a as usize][l]);
                            if let Some(d) = ret {
                                v[d as usize][l] = old;
                            }
                        }
                        Mem::Cas { v: a } => *cell = cell.wrapping_add(v[a as usize][l]),
                    }
                }
                return;
            }
            Op::Delay { .. } => return,
            _ => {}
        }
        let x = &mut self.waves[w];
        match *o {
            Op::Alu { f, d, a, b } => {
                for l in lanes(exec) {
                    x.v[d as usize][l] = f.of(x.v[a as usize][l], x.v[b as usize][l]);
                }
            }
            Op::Shift { left, d, by, a } => {
                for l in lanes(exec) {
                    let a = x.v[a as usize][l];
                    x.v[d as usize][l] = if left { a << by } else { a >> by };
                }
            }
            Op::Select { d, a, b, m } => {
                let m = x.mask(m);
                for l in lanes(exec) {
                    x.v[d as usize][l] = x.v[if m >> l & 1 == 1 { b } else { a } as usize][l];
                }
            }
            Op::Ballot { c, m, a, b } => {
                let mut bits = 0u64;
                for l in lanes(exec) {
                    bits |= u64::from(c.of(x.v[a as usize][l], x.v[b as usize][l])) << l;
                }
                x.s[m as usize] = bits as u32;
                x.s[m as usize + 1] = (bits >> 32) as u32;
            }
            Op::FromScalar { d, s } => {
                for l in lanes(exec) {
                    x.v[d as usize][l] = x.s[s as usize];
                }
            }
            Op::ScalarAlu { d, a, b, mul } => {
                let (a, b) = (x.s[a as usize], x.s[b as usize]);
                x.s[d as usize] = if mul { a.wrapping_mul(b) } else { a.wrapping_add(b) };
            }
            Op::Count { d, m } => x.s[d as usize] = x.mask(m).count_ones(),
            Op::First { d, m } => {
                let m = x.mask(m);
                x.s[d as usize] = if m == 0 { u32::MAX } else { m.trailing_zeros() };
            }
            Op::Mbcnt { d, m } => {
                let m = x.mask(m);
                for l in lanes(exec) {
                    x.v[d as usize][l] = (m & ((1u64 << l) - 1)).count_ones();
                }
            }
            Op::ReadLane { d, a, lane } => {
                let l = lane.map_or_else(|s| x.s[s as usize], |k| k) & 63;
                x.s[d as usize] = x.v[a as usize][l as usize];
            }
            Op::WriteLane { d, s, lane } => {
                let l = lane.map_or_else(|s| x.s[s as usize], |k| k) & 63;
                x.v[d as usize][l as usize] = x.s[s as usize];
            }
            Op::ReadFirst { d, a } => {
                let l = if exec == 0 { 0 } else { exec.trailing_zeros() };
                x.s[d as usize] = x.v[a as usize][l as usize];
                self.unchecked |= x.v[a as usize][l as usize] != x.v[a as usize][0];
            }
            Op::Perm { d, a, p } => {
                let src = x.v[a as usize];
                let at = match p {
                    Perm::Bpermute { at } => x.v[at as usize],
                    _ => [0; 64],
                };
                for l in lanes(exec) {
                    let value = match p {
                        Perm::Swizzle { and, or, xor } => {
                            Some(src[(l & !31) | (((l as u32 & 31 & and) | or) ^ xor) as usize])
                        }
                        Perm::Bpermute { .. } => Some(src[(l & !31) | (at[l] >> 2 & 31) as usize]),
                        Perm::Dpp { ctrl, row, bank, zero } => {
                            if row >> (l / 16) & 1 == 0 || bank >> (l % 16 / 4) & 1 == 0 {
                                None
                            } else {
                                match dpp_source(ctrl & !DPP_FI, l) {
                                    Some(s) => Some(src[s]),
                                    None => zero.then_some(0),
                                }
                            }
                        }
                        Perm::Dpp8 { sel } => Some(src[(l & !7) | (sel >> (3 * (l & 7)) & 7) as usize]),
                        Perm::Lanes16 { fi, lo, hi } => {
                            let sel = u64::from(lo) | u64::from(hi) << 32;
                            let row = (l & !15) ^ 16;
                            let from = row | (sel >> (4 * (l & 15)) & 15) as usize;
                            // (A lane switched off gives nothing: the destination stays.)
                            (fi || exec >> from & 1 == 1).then_some(src[from])
                        }
                    };
                    if let Some(value) = value {
                        x.v[d as usize][l] = value;
                    }
                }
            }
            Op::Reduce { f, d, a } => {
                let mut total = None;
                for l in lanes(exec) {
                    let v = x.v[a as usize][l];
                    total = Some(total.map_or(v, |t| f.of(t, v)));
                }
                let total = total.unwrap_or(if matches!(f, Alu::Min | Alu::And) { u32::MAX } else { 0 });
                for l in lanes(exec) {
                    x.v[d as usize][l] = total;
                }
            }
            Op::Mem(..) | Op::Delay { .. } => unreachable!(),
        }
    }

    /// One statement for every wave before the next (the waves meet at the
    /// barriers, and between them there is nothing to order); a loop of the
    /// top level pass by pass.
    fn top(&mut self, b: &[Stmt]) {
        for s in b {
            match s {
                Stmt::Loop { n, body } => {
                    for _ in 0..*n {
                        self.top(body);
                    }
                }
                _ => {
                    for w in 0..self.waves.len() {
                        self.stmt(w, s);
                    }
                }
            }
        }
    }

    /// `s` in wave `w`.
    fn stmt(&mut self, w: usize, s: &Stmt) {
        match s {
            Stmt::Op(o, id) => {
                if !self.drop.contains(id) {
                    self.op(w, o);
                }
            }
            Stmt::Barrier { .. } | Stmt::WaitStores => {}
            Stmt::Reset { s, k } => self.waves[w].s[*s as usize] = *k,
            Stmt::If { c, then, other, skip } => {
                let x = &self.waves[w];
                let (old, cond) = (
                    x.exec,
                    match *c {
                        Ok((c, a, b)) => lanes(x.exec)
                            .filter(|&l| c.of(x.v[a as usize][l], x.v[b as usize][l]))
                            .fold(0, |m, l| m | 1u64 << l),
                        Err(m) => x.mask(m),
                    },
                );
                let first = old & cond;
                for (mask, body) in [(first, then), (old & !first, other)] {
                    self.waves[w].exec = mask;
                    if mask != 0 || !*skip {
                        for s in body {
                            self.stmt(w, s);
                        }
                    }
                }
                self.waves[w].exec = old;
            }
            Stmt::Loop { n, body } => {
                for _ in 0..*n {
                    for s in body {
                        self.stmt(w, s);
                    }
                }
            }
            Stmt::Leave { a, body } => {
                let old = self.waves[w].exec;
                let limit: Vec<u32> = (0..64).map(|l| 1 + (self.waves[w].v[*a as usize][l] & 3)).collect();
                let mut pass = 0;
                loop {
                    for s in body {
                        self.stmt(w, s);
                    }
                    pass += 1;
                    let stay = lanes(self.waves[w].exec).filter(|&l| pass < limit[l]).fold(0, |m, l| m | 1u64 << l);
                    self.waves[w].exec = stay;
                    if stay == 0 {
                        break;
                    }
                }
                self.waves[w].exec = old;
            }
        }
    }
}

/// The buffer's dword `i` before the dispatch.
pub(super) fn initial(i: usize) -> u32 {
    (i as u32).wrapping_mul(0x9E37_79B1) ^ 0x5A5A
}

/// What the console leaves in the buffer after `groups` groups of `case`, and
/// whether the case is one to compare ([`Model::unchecked`] unset).
pub(super) fn console(case: &Case, groups: u32, drop: &[usize]) -> (Vec<u32>, bool) {
    let mut checked = true;
    let t = case.group;
    let per = dwords(t) as usize;
    let mut out: Vec<u32> = (0..per * groups as usize).map(initial).collect();
    for g in 0..groups {
        let waves = (0..t / 64)
            .map(|w| {
                let mut x = Wave { v: [[0; 64]; 32], s: [0; 128], exec: u64::MAX };
                for l in 0..64 {
                    let id = 1000 * g + w * 64 + l as u32;
                    for (i, k) in case.seeds.iter().enumerate() {
                        let mut v = Alu::Mul24.of(0x9E_3779 + i as u32, id) ^ k;
                        if *k <= 0x101 {
                            v &= k;
                        }
                        x.v[(V0 as usize) + i][l] = v;
                    }
                }
                for i in 0..8 {
                    x.s[(S0 + i) as usize] = g.wrapping_mul(case.seeds[i as usize] | 1).wrapping_add(7 * i);
                }
                for i in 0..4 {
                    x.s[(M0 + 2 * i) as usize] = case.seeds[i as usize].rotate_left(7);
                    x.s[(M0 + 2 * i + 1) as usize] = case.seeds[4 + i as usize].rotate_left(11);
                }
                x
            })
            .collect();
        let lds = (0..LDS as u32 * t).map(|i| 100_000 * (i / t + 1) + 1000 * g + i % t).collect();
        let base = g as usize * per;
        let mut m = Model { waves, uav: &mut out[base..base + per], lds, group: t, drop, unchecked: false };
        m.top(&case.body);
        checked &= !m.unchecked;
        let mut to = UAVS * t as usize;
        for i in 0..LDS * t as usize {
            m.uav[to] = m.lds[i];
            to += 1;
        }
        for r in 0..3 * VALS {
            for w in 0..m.waves.len() {
                for l in 0..64 {
                    m.uav[to] = if r < VALS {
                        m.waves[w].v[(V0 + r) as usize][l]
                    } else {
                        m.waves[w].s[(S0 + r - VALS) as usize]
                    };
                    to += 1;
                }
            }
        }
    }
    (out, checked)
}

pub(super) fn native(words: &[u32], threads: u32) -> NativeProgram {
    let lds = (LDS as u32 * threads * 4).div_ceil(512);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 64,
        layout: vec![RootParam {
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo { rsrc2: 2 << 1 | 1 << 7 | lds << 15, threads: [threads, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// How a case is translated for this Mac: without the halves' switches; with
/// those for their hand-overs and orders; and with EXEC balloted where it is
/// written too, as the product runs.
const WAYS: [&str; 3] = ["plain", "switched", "balloted"];

fn options(way: &str) -> super::Options {
    let mut o = super::Options {
        air_direct: true,
        host_wave32: true,
        narrow_waves: true,
        lds_bounds_elision: true,
        wave64_ballot_reuse: true,
        light_descalar: true,
        guard_chains: true,
        join_reads: 2,
        ..Default::default()
    };
    if way != "plain" {
        o.halves_exchange = true;
        o.halves_walk = true;
        o.halves_across = true;
        o.halves_whole_wave = true;
        o.halves_group_skip = true;
        o.halves_uniform_strict = true;
        o.uniform_first = true;
        o.lds_order = true;
        o.lds_rounds = true;
        o.lds_waits = true;
        o.meet_together = true;
        o.halves_order = true;
        o.halves_exec_ballot = way == "balloted";
    }
    o
}

/// The metallib of `words`, or why there is none.
pub(super) fn translated(words: &[u32], threads: u32, way: &str) -> Result<Vec<u8>, String> {
    let native = native(words, threads);
    let e = |e: crate::ShaderError| e.to_string();
    let p = ir::build(&native.code, true, native.vgprs).map_err(e)?;
    let st = structure::structure(&p).map_err(e)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).map_err(e)?;
    let io = io::raise(&p, &native).map_err(e)?;
    let empty = super::container::build(&[]);
    let c = crate::dxbc::Container::parse(&empty).map_err(|x| x.to_string())?;
    let made = super::emit_with(&c, &native, &p, &st, &io, &res, options(way)).map_err(e)?;
    let hair = super::air::extract_hair_part(&made.dxil).ok_or("no AIR part")?;
    let at = hair.windows(4).position(|w| w == b"MTLB").ok_or("no metallib")?;
    Ok(hair[at..].to_vec())
}

const GROUPS: u32 = 48;

/// `body` a line a statement, without those left out.
fn listing(body: &[Stmt], drop: &[usize], depth: usize, out: &mut String) {
    let pad = "  ".repeat(depth);
    for s in body {
        match s {
            Stmt::Op(o, id) => {
                if !drop.contains(id) {
                    *out += &format!("{pad}#{id} {o:?}\n");
                }
            }
            Stmt::If { c, then, other, skip } => {
                *out += &format!("{pad}If {c:?} skip={skip}\n");
                listing(then, drop, depth + 1, out);
                if !other.is_empty() {
                    *out += &format!("{pad}Else\n");
                    listing(other, drop, depth + 1, out);
                }
            }
            Stmt::Loop { n, body } => {
                *out += &format!("{pad}Loop {n}\n");
                listing(body, drop, depth + 1, out);
            }
            Stmt::Leave { a, body } => {
                *out += &format!("{pad}Leave by v{a}\n");
                listing(body, drop, depth + 1, out);
            }
            s => *out += &format!("{pad}{s:?}\n"),
        }
    }
}

/// Writes the cases of seeds `HAYT_FUZZ_FIRST..` (`HAYT_FUZZ_COUNT` of them,
/// without the statements numbered in `HAYT_FUZZ_DROP`) for the runner.
#[test]
#[ignore = "writes the cases tools/tests/halves-fuzz.sh runs"]
fn writes_halves_fuzz_cases() {
    let var = |n: &str, d: u64| std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let dir = std::path::PathBuf::from(std::env::var("HAYT_AIR_DUMP_DIR").expect("HAYT_AIR_DUMP_DIR unset"));
    let drop: Vec<usize> = std::env::var("HAYT_FUZZ_DROP")
        .unwrap_or_default()
        .split(',')
        .filter_map(|v| v.parse().ok())
        .collect();
    let (first, count) = (var("HAYT_FUZZ_FIRST", 0), var("HAYT_FUZZ_COUNT", 100));
    let mut list = String::new();
    let mut refused = std::collections::BTreeMap::<String, u32>::new();
    let mut unchecked = 0;
    // The written-out programs first.
    for seed in (FOUND..).take_while(|&n| found(n - FOUND).is_some()).chain(first..first + count) {
        let case = case(seed);
        let words = words(&case, &drop);
        let (console, checked) = console(&case, GROUPS, &drop);
        if !checked {
            unchecked += 1;
            continue;
        }
        let mut want = false;
        for name in WAYS {
            let made = std::panic::catch_unwind(|| translated(&words, case.group, name));
            match made {
                Ok(Ok(lib)) => {
                    std::fs::write(dir.join(format!("{seed}-{name}.metallib")), lib).unwrap();
                    list += &format!("{seed} {name} {} {GROUPS} {}\n", case.group, dwords(case.group));
                    want = true;
                }
                Ok(Err(why)) => *refused.entry(format!("{name}: {why}")).or_default() += 1,
                Err(_) => {
                    println!("halves-fuzz: PANIC translating seed {seed} ({name})");
                    *refused.entry(format!("{name}: panic")).or_default() += 1;
                }
            }
        }
        if want {
            let bytes: Vec<u8> = console.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(dir.join(format!("{seed}.want")), bytes).unwrap();
        }
        if std::env::var_os("HAYT_FUZZ_SHOW").is_some() {
            let mut text = String::new();
            listing(&case.body, &drop, 0, &mut text);
            println!("seed {seed}: group {} seeds {:x?}\n{text}", case.group, case.seeds);
        }
    }
    println!("halves-fuzz: {unchecked} left out: known difference, not checked");
    for (why, n) in refused {
        println!("halves-fuzz: refused {n}: {why}");
    }
    std::fs::write(dir.join("list"), list).unwrap();
}

/// A read of another lane is not refused for the loops or branches round it.
#[test]
fn a_lane_read_round_loops_lanes_leave_translates() {
    for n in 3..=9 {
        for way in WAYS {
            translated(&words(&case(FOUND + n), &[]), 64, way).unwrap_or_else(|why| panic!("{n} {way}: {why}"));
        }
    }
}

/// A value a refused read across the halves would leave is not 0 in the lanes
/// that keep it past a later write: the program is refused.
#[test]
fn a_refused_read_across_the_halves_is_not_kept_as_zero() {
    for (n, way) in [(1, "plain"), (2, "plain"), (2, "switched")] {
        let case = case(FOUND + n);
        let why = translated(&words(&case, &[]), case.group, way).expect_err("refused");
        assert!(why.contains("32-lane"), "{n} {way}: {why}");
    }
}

#[test]
fn the_fuzzer_makes_programs_that_decode_and_translate() {
    let mut made = 0;
    for seed in 0..40 {
        let case = case(seed);
        let words = words(&case, &[]);
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let decoded = crate::gfx10::decode(&code).expect("decodes");
        assert!(decoded.iter().all(|i| i.name().is_some()), "seed {seed}");
        assert_eq!(console(&case, 1, &[]).0.len(), (dwords(case.group)) as usize);
        made += u32::from(translated(&words, case.group, "plain").is_ok());
    }
    assert!(made > 10, "{made} of 40 translated");
}
