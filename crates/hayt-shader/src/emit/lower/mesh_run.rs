//! Mac (`Options::mesh_run`): a mesh program for a run of neighbouring mesh draws that differ
//! only in their user data, drawn as one. Adapted from earlier GPL-3.0-or-later projects (see
//! NOTICE).
//!
//! The run's thread groups are one row, draw after draw. Each group finds its draw in the run's
//! table (root SRV `t`[`RUN_TABLE`]) by a binary search over the draws' first groups, and takes
//! its group number in that draw and that draw's user data from there. The program is otherwise
//! the one it is without the option. For runs of indirect draws the first groups are the GPU's to
//! add up, which [`run_sum_program`] does before the pass.
//!
//! The table, in dwords: the draws, a draw's dwords of user data, the merged draw's groups (x, y,
//! z: the arguments of an indirect mesh draw), then from [`RUN_FIRST`] each draw's first group,
//! from [`RUN_SOURCE`] where its groups come from, and from [`RUN_USER`] the draws' user data.

use super::super::bitcode::{Attr, Bin, Term, V, pred};
use super::super::shader::{RUN_TABLE, Shader};
use super::{Lower, Val};

/// Draws in a run at most: the search takes seven steps.
pub const RUN_MOST: u32 = 128;
/// The table's dword of the merged draw's group counts.
pub const RUN_GROUPS: u32 = 2;
/// The table's dword where the draws' first groups start.
pub const RUN_FIRST: u32 = 8;
/// The table's dword where the draws' sources start: a group count with [`RUN_DIRECT`], or the
/// byte of the draw's indirect record from the start of the records' view.
pub const RUN_SOURCE: u32 = RUN_FIRST + RUN_MOST;
/// The table's dword where the draws' user data starts.
pub const RUN_USER: u32 = RUN_SOURCE + RUN_MOST;
/// Marks a source as the group count itself.
pub const RUN_DIRECT: u32 = 1 << 31;
/// The most groups of a mesh draw in a dimension, as the list's clamp holds them.
pub const RUN_GROUPS_MOST: u32 = 65_535;

/// What a merged program's thread group works out once, in the entry block.
#[derive(Clone, Copy)]
pub(crate) struct RunDraw {
    table: V,
    /// Its group number in its draw.
    pub(crate) group: V,
    /// The table's dword of its draw's user data.
    pub(crate) user: V,
}

/// A dword of raw buffer `h` at dword `at`.
fn dword(s: &mut Shader, block: usize, h: V, at: V) -> V {
    let two = s.m.i32(2);
    let byte = s.m.bin(block, Bin::Shl, at, two);
    let (undef, mask, align) = (s.m.undef(s.t.i32), s.m.i8(1), s.m.i32(4));
    let r = s.op(block, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret_i32, 139, &[h, byte, undef, mask, align]);
    s.m.extract(block, r, 0)
}

/// The draw of the run's thread group number `row`, worked out in the entry block.
pub(crate) fn run_draw(s: &mut Shader, row: V) -> RunDraw {
    let e = s.entry;
    let table = s.root_srv_handle(RUN_TABLE);
    let (zero, one, first) = (s.m.i32(0), s.m.i32(1), s.m.i32(RUN_FIRST));
    let draws = dword(s, e, table, zero);
    let mut draw = zero;
    // The last draw whose first group is not past this one: a draw of no groups starts where
    // the next one does, so it is never the last.
    for k in (0..RUN_MOST.ilog2()).rev() {
        let step = s.m.i32(1 << k);
        let at = s.m.bin(e, Bin::Add, draw, step);
        let there = s.m.cmp(e, pred::IULT, at, draws);
        let read = s.m.select(e, there, at, zero);
        let word = s.m.bin(e, Bin::Add, first, read);
        let start = dword(s, e, table, word);
        let reached = s.m.cmp(e, pred::IULE, start, row);
        let on = s.m.bin(e, Bin::And, there, reached);
        draw = s.m.select(e, on, at, draw);
    }
    let word = s.m.bin(e, Bin::Add, first, draw);
    let start = dword(s, e, table, word);
    let group = s.m.bin(e, Bin::Sub, row, start);
    let stride = dword(s, e, table, one);
    let user = s.m.bin(e, Bin::Mul, draw, stride);
    let base = s.m.i32(RUN_USER);
    let user = s.m.bin(e, Bin::Add, base, user);
    RunDraw { table, group, user }
}

impl Lower<'_> {
    /// Whether this is the mesh program of a merged run.
    pub(super) fn mesh_run(&self) -> bool {
        self.x.mac.mesh_run && self.s.mesh.is_some()
    }

    fn run_draw(&mut self) -> RunDraw {
        if let Some(r) = self.run {
            return r;
        }
        let Val::I32(row) = self.compute_id("groupId.i32", 94, 0) else { unreachable!() };
        let r = run_draw(&mut self.s, row);
        self.run = Some(r);
        r
    }

    /// The thread group's number in its draw (`SV_GroupID`): a mesh draw's groups are one row.
    pub(super) fn run_group(&mut self, component: u8) -> V {
        if component == 0 { self.run_draw().group } else { self.s.m.i32(0) }
    }

    /// User-data dword `index` of the thread group's draw.
    pub(super) fn run_user(&mut self, index: u32) -> V {
        let r = self.run_draw();
        if let Some(&v) = self.run_users.get(&index) {
            return v;
        }
        let e = self.s.entry;
        let k = self.s.m.i32(index);
        let at = self.s.m.bin(e, Bin::Add, r.user, k);
        let v = dword(&mut self.s, e, r.table, at);
        self.run_users.insert(index, v);
        v
    }
}

/// Dwords of [`run_sum_program`]'s constants: whether an indirect record of `(x, 0, 0)` counts as
/// `(x, 1, 1)`, as in the list's clamp (`HAYT_METAL_MESH_N00`), and three zeros.
pub const RUN_SUM_CONSTANTS: u32 = 4;

/// The program that adds up a run's groups before its pass, one thread a run: root SRV `t0` the
/// view the indirect records are read through, root UAV `u0` the run's table, `u1` a count of the
/// draws left out because the merged draw would have had more groups than a mesh draw may. It
/// writes each draw's first group and the merged draw's arguments.
pub(crate) fn run_sum_program(bounds_check: bool) -> Vec<u8> {
    run_sum().finish_with_air(RUN_SUM_CONSTANTS, true, bounds_check)
}

/// [`run_sum_program`], not yet written.
pub(crate) fn run_sum() -> Shader {
    let mut s = Shader::new(false);
    s.threads = Some([1, 1, 1]);
    s.user_data = RUN_SUM_CONSTANTS;
    let e = s.entry;
    let constants = s.user_data_handle();
    let records = s.root_srv_handle(0);
    let table = s.root_uav_handle(0, false);
    let lost_count = s.root_uav_handle(1, false);
    let (i32t, void) = (s.t.i32, s.t.void);
    let undef = s.m.undef(i32t);
    let [zero, one, two, most] = [0, 1, 2, RUN_GROUPS_MOST].map(|v| s.m.i32(v));
    let c = s.op(e, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[constants, zero]);
    let n00 = s.m.extract(e, c, 0);
    let n00 = s.m.cmp(e, pred::NE, n00, zero);
    let draws = dword(&mut s, e, table, zero);
    let limit = s.m.i32(RUN_MOST);
    let over = s.m.cmp(e, pred::IUGT, draws, limit);
    let draws = s.m.select(e, over, limit, draws);
    let (body, done) = (s.m.new_block(), s.m.new_block());
    let some = s.m.cmp(e, pred::NE, draws, zero);
    s.m.terminate(e, Term::CondBr(some, body, done));

    let b = body;
    let (i, sum, lost) = (s.m.phi(b, i32t), s.m.phi(b, i32t), s.m.phi(b, i32t));
    let source_at = s.m.i32(RUN_SOURCE);
    let source_at = s.m.bin(b, Bin::Add, source_at, i);
    let source = dword(&mut s, b, table, source_at);
    let direct = s.m.cmp(b, pred::SLT, source, zero);
    let count = s.m.i32(!RUN_DIRECT);
    let count = s.m.bin(b, Bin::And, source, count);
    // (A direct draw reads the view's first record, for nothing.)
    let byte = s.m.select(b, direct, zero, source);
    let (mask, align) = (s.m.i8(0x7), s.m.i32(4));
    let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret_i32, 139, &[records, byte, undef, mask, align]);
    let [x, y, z] = [0, 1, 2].map(|k| s.m.extract(b, r, k));
    // As the list's clamp counts a mesh record's groups: x to 65,535, y and z to 1.
    let wide = s.m.cmp(b, pred::IUGT, x, most);
    let x = s.m.select(b, wide, most, x);
    let [y, z] = [y, z].map(|v| s.m.cmp(b, pred::NE, v, zero));
    let whole = s.m.bin(b, Bin::And, y, z);
    let whole = s.m.bin(b, Bin::Or, whole, n00);
    let read = s.m.select(b, whole, x, zero);
    let groups = s.m.select(b, direct, count, read);
    let after = s.m.bin(b, Bin::Add, sum, groups);
    let fits = s.m.cmp(b, pred::IULE, after, most);
    let after = s.m.select(b, fits, after, sum);
    let more = s.m.bin(b, Bin::Add, lost, one);
    let lost_next = s.m.select(b, fits, lost, more);
    let store = |s: &mut Shader, block: usize, at: V, values: &[V]| {
        let byte = s.m.bin(block, Bin::Shl, at, two);
        let mut args = vec![table, byte, undef];
        args.extend(values);
        args.resize(7, undef);
        args.push(s.m.i8((1u8 << values.len()) - 1));
        args.push(s.m.i32(4));
        s.op(block, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
    };
    let first_at = s.m.i32(RUN_FIRST);
    let first_at = s.m.bin(b, Bin::Add, first_at, i);
    store(&mut s, b, first_at, &[sum]);
    let next = s.m.bin(b, Bin::Add, i, one);
    let on = s.m.cmp(b, pred::IULT, next, draws);
    s.m.terminate(b, Term::CondBr(on, body, done));
    s.m.set_phi(i, vec![(zero, e), (next, b)]);
    s.m.set_phi(sum, vec![(zero, e), (after, b)]);
    s.m.set_phi(lost, vec![(zero, e), (lost_next, b)]);

    let d = done;
    let (total, left_out) = (s.m.phi(d, i32t), s.m.phi(d, i32t));
    s.m.set_phi(total, vec![(zero, e), (after, b)]);
    s.m.set_phi(left_out, vec![(zero, e), (lost_next, b)]);
    let groups_at = s.m.i32(RUN_GROUPS);
    store(&mut s, d, groups_at, &[total, one, one]);
    let add = s.m.i32(0);
    s.op(d, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[lost_count, add, zero, undef, undef, left_out]);
    s.m.terminate(d, Term::Ret);
    s
}
