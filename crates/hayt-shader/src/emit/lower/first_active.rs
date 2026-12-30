//! `v_readfirstlane_b32` under a narrowed `EXEC` (`Mac::first_active`,
//! `emit::Options::first_active`, `HAYT_FIRST_ACTIVE_LANE`).
//!
//! The console reads the first lane whose `EXEC` bit is set. The default
//! lowering reads the host wave's first running lane. Where a branch turned
//! the other lanes off both agree; where a compute program narrows `EXEC`
//! without a branch, every lane still runs the block (guarded by its `EXEC`
//! bit) and the host's first lane may be one that is switched off.
//!
//! In a 32-lane compute program on a 32-lane host wave the lowest set bit of
//! the ballot of `EXEC` ([`Lower::exec_half_ballot`]) is that lane; the host's
//! first lane is kept where no lane is active.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

use super::Lower;
use crate::emit::bitcode::{Attr, V, pred};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Reg};
use crate::native::StageIo;

impl Lower<'_> {
    /// Returns `x` from the first lane active in `inst`'s narrowed `EXEC`, or
    /// `None` when the host's `waveReadLaneFirst.i32` already matches.
    pub(super) fn first_active_lane(&mut self, inst: &Inst, x: V) -> Option<V> {
        let native = self.x.native;
        if !self.x.mac.first_active
            || native.wave64
            || !self.x.host_wave32
            || !matches!(native.io, StageIo::Cs(_))
        {
            return None;
        }
        let b = self.cur_ir;
        let i = self.x.p.blocks[b]
            .insts
            .iter()
            .position(|q| std::ptr::eq(q, inst))?;
        self.x.st.guards[b][i]?;
        if let Fields::Valu(v) = &inst.fields
            && let Some(&Operand::Vector { reg, .. }) = v.src.first()
            && inst.read(Reg::V(reg)).is_some_and(|v| self.alike.contains(&v))
        {
            return None;
        }
        let (on, _) = self.exec_half_ballot(inst)?;
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let lowest = self.unary_bits(c, 32, on);
        let none = self.s.m.cmp(c, pred::EQ, on, zero);
        // Lane 0 when no lane is active (discarded by the select below).
        let lane = self.s.m.select(c, none, zero, lowest);
        let own = self.read_lane(x, lane);
        let first = self.s.op(
            c,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            self.s.t.i32,
            118,
            &[x],
        );
        Some(self.s.m.select(c, none, first, own))
    }
}
