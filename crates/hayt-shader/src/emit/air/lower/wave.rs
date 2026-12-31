//! Wave, SIMD, and quad intrinsic lowering for direct AIR 2.7 shaders.
//!
//! Metal `simd_*` intrinsics include fragment helper threads, whereas DXIL SM
//! 6.0 wave operations (without `WaveOpsIncludeHelperLanes`) exclude helper
//! lanes. In `StageKind::Fragment`, wave ballots, broadcasts, reductions, and
//! prefix sums mask out helper threads so helper lanes never leak divergent
//! values into active non-helper lanes (e.g. inside clustered lighting
//! waterfall loops where `helper_reads_own` splits helper-lane masks). Compute,
//! vertex, and mesh stages emit bare `air.simd_*` ops with zero overhead.

use super::super::metallib::StageKind;
use super::{LowerCtx, MappedVal};
use crate::emit::air::bitcode::{BinOp, CastOp, Op as AirOp, Ty as AirTy, V as AirV};
use crate::emit::bitcode::V as DxV;

impl<'a> LowerCtx<'a> {
    fn is_fragment(&self) -> bool {
        self.gfx.as_ref().is_some_and(|g| g.stage == StageKind::Fragment)
    }

    fn emit_is_helper(&mut self, ab: usize) -> AirV {
        let fn_id = self.air.declare_fn("air.simd_is_helper_thread", self.i1_ty, vec![], 2);
        self.air.emit(ab, self.i1_ty, AirOp::Call { func: fn_id, args: vec![] })
    }

    /// Replaces `val` with `identity` on fragment helper threads so Metal's
    /// `air.simd_*` reductions and prefix sums match DXIL SM 6.0 semantics.
    fn exclude_helper_val(&mut self, ab: usize, ty: AirTy, val: AirV, identity: AirV) -> AirV {
        if !self.is_fragment() {
            return val;
        }
        let h = self.emit_is_helper(ab);
        self.air.emit(ab, ty, AirOp::Select { cond: h, t: identity, f: val })
    }

    /// Lowers `dx.op.waveReadLaneFirst.{i32,f32}` in a fragment shader by
    /// finding the lowest active non-helper lane via `simd_ballot(!helper)` +
    /// `ctz` + `simd_shuffle`, falling back to `a0` when all active lanes are
    /// helper threads.
    fn fragment_read_lane_first(
        &mut self,
        ab: usize,
        ty: AirTy,
        shuffle_name: &str,
        a0: AirV,
    ) -> AirV {
        let h = self.emit_is_helper(ab);
        let c_true = self.air.c_i1(true);
        let non_helper = self.air.emit(ab, self.i1_ty, AirOp::Bin { op: BinOp::Xor, a: h, b: c_true, fast_math: 0 });
        let ballot_fn = self.air.declare_fn("air.simd_ballot.i32", self.i32_ty, vec![self.i1_ty], 2);
        let mask = self.air.emit(ab, self.i32_ty, AirOp::Call { func: ballot_fn, args: vec![non_helper] });
        let ctz_fn = self.air.declare_fn("air.ctz.i32", self.i32_ty, vec![self.i32_ty, self.i1_ty], 3);
        let c_false = self.air.c_i1(false);
        let lane32 = self.air.emit(ab, self.i32_ty, AirOp::Call { func: ctz_fn, args: vec![mask, c_false] });
        let c31 = self.air.c_i32(31);
        let lane_safe = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::And, a: lane32, b: c31, fast_math: 0 });
        let lane16 = self.air.emit(ab, self.i16_ty, AirOp::Cast { op: CastOp::Trunc, v: lane_safe });
        let shuf_fn = self.air.declare_fn(shuffle_name, ty, vec![ty, self.i16_ty], 2);
        let shuf = self.air.emit(ab, ty, AirOp::Call { func: shuf_fn, args: vec![a0, lane16] });
        let c0 = self.air.c_i32(0);
        let no_real = self.air.emit(ab, self.i1_ty, AirOp::Cmp { pred: 32, a: mask, b: c0 });
        self.air.emit(ab, ty, AirOp::Select { cond: no_real, t: a0, f: shuf })
    }

    pub(super) fn lower_wave_op(&mut self, ab: usize, fname: &str, opcode: u32, args: &[DxV]) -> Option<MappedVal> {
        match (fname, opcode) {
            // waveGetLaneIndex (111) -> kernel arg 8 (`air.thread_index_in_simdgroup`)
            ("dx.op.waveGetLaneIndex", 111) => Some(MappedVal::Val(self.arg_lane_index?)),
            // waveGetLaneCount (112) -> 32 on Apple Silicon
            ("dx.op.waveGetLaneCount", 112) => Some(MappedVal::Val(self.air.c_i32(32))),
            // waveActiveBallot (116) -> {i32, 0, 0, 0}
            ("dx.op.waveActiveBallot", 116) => {
                let mut pred = self.val_of(*args.get(1)?)?;
                if self.is_fragment() {
                    let h = self.emit_is_helper(ab);
                    let c_true = self.air.c_i1(true);
                    let non_helper = self.air.emit(ab, self.i1_ty, AirOp::Bin { op: BinOp::Xor, a: h, b: c_true, fast_math: 0 });
                    pred = self.air.emit(ab, self.i1_ty, AirOp::Bin { op: BinOp::And, a: pred, b: non_helper, fast_math: 0 });
                }
                let fn_id = self.air.declare_fn("air.simd_ballot.i32", self.i32_ty, vec![self.i1_ty], 2);
                let mask = self.air.emit(ab, self.i32_ty, AirOp::Call { func: fn_id, args: vec![pred] });
                let z = self.air.c_i32(0);
                Some(MappedVal::Fields(vec![mask, z, z, z]))
            }
            // waveReadLaneAt (117). `air.simd_shuffle` takes a lane in 0..31
            // (the wave is 32 wide on Apple silicon); a wider or negative DXIL
            // lane is out of range and misbehaves in hardware (lanes above 31
            // have been seen to clear the low bits instead of wrapping), so
            // the lane is masked to the wave first, constants included.
            ("dx.op.waveReadLaneAt.i32", 117) => {
                let a0 = self.val_of(*args.get(1)?)?;
                let lane16 = self.wave_lane16(*args.get(2)?, ab)?;
                let fn_id = self.air.declare_fn("air.simd_shuffle.u.i32", self.i32_ty, vec![self.i32_ty, self.i16_ty], 2);
                Some(MappedVal::Val(self.air.emit(ab, self.i32_ty, AirOp::Call { func: fn_id, args: vec![a0, lane16] })))
            }
            ("dx.op.waveReadLaneAt.f32", 117) => {
                let a0 = self.val_of(*args.get(1)?)?;
                let lane16 = self.wave_lane16(*args.get(2)?, ab)?;
                let fn_id = self.air.declare_fn("air.simd_shuffle.f32", self.f32_ty, vec![self.f32_ty, self.i16_ty], 2);
                Some(MappedVal::Val(self.air.emit(ab, self.f32_ty, AirOp::Call { func: fn_id, args: vec![a0, lane16] })))
            }
            // waveReadLaneFirst (118)
            ("dx.op.waveReadLaneFirst.i32", 118) => {
                let a0 = self.val_of(*args.get(1)?)?;
                if self.is_fragment() {
                    return Some(MappedVal::Val(self.fragment_read_lane_first(
                        ab,
                        self.i32_ty,
                        "air.simd_shuffle.u.i32",
                        a0,
                    )));
                }
                let fn_id = self.air.declare_fn("air.simd_broadcast_first.u.i32", self.i32_ty, vec![self.i32_ty], 2);
                Some(MappedVal::Val(self.air.emit(ab, self.i32_ty, AirOp::Call { func: fn_id, args: vec![a0] })))
            }
            ("dx.op.waveReadLaneFirst.f32", 118) => {
                let a0 = self.val_of(*args.get(1)?)?;
                if self.is_fragment() {
                    return Some(MappedVal::Val(self.fragment_read_lane_first(
                        ab,
                        self.f32_ty,
                        "air.simd_shuffle.f32",
                        a0,
                    )));
                }
                let fn_id = self.air.declare_fn("air.simd_broadcast_first.f32", self.f32_ty, vec![self.f32_ty], 2);
                Some(MappedVal::Val(self.air.emit(ab, self.f32_ty, AirOp::Call { func: fn_id, args: vec![a0] })))
            }
            // waveActiveOp (119): op=0 sum, 2 min, 3 max; sop=0 signed, 1 unsigned
            ("dx.op.waveActiveOp.i32", 119) => {
                let a0 = self.val_of(*args.get(1)?)?;
                let op_k = self.const_u32(*args.get(2)?)?;
                let sop = self.const_u32(*args.get(3)?)?;
                let (air_name, ident) = match (op_k, sop) {
                    (0, _) => ("air.simd_sum.u.i32", self.air.c_i32(0)),
                    (2, 1) => ("air.simd_min.u.i32", self.air.c_i32(-1)),
                    (2, 0) => ("air.simd_min.s.i32", self.air.c_i32(i32::MAX)),
                    (3, 1) => ("air.simd_max.u.i32", self.air.c_i32(0)),
                    (3, 0) => ("air.simd_max.s.i32", self.air.c_i32(i32::MIN)),
                    _ => {
                        super::super::set_why(format!("wave_op:{fname}:op={op_k}:sop={sop}"));
                        return None;
                    }
                };
                let a0 = self.exclude_helper_val(ab, self.i32_ty, a0, ident);
                let fn_id = self.air.declare_fn(air_name, self.i32_ty, vec![self.i32_ty], 2);
                Some(MappedVal::Val(self.air.emit(ab, self.i32_ty, AirOp::Call { func: fn_id, args: vec![a0] })))
            }
            ("dx.op.waveActiveOp.f32", 119) => {
                let a0 = self.val_of(*args.get(1)?)?;
                let op_k = self.const_u32(*args.get(2)?)?;
                let (air_name, ident) = match op_k {
                    0 => ("air.simd_sum.f32", self.air.c_f32(0)),
                    2 => ("air.simd_min.f32", self.air.c_f32(f32::INFINITY.to_bits())),
                    3 => ("air.simd_max.f32", self.air.c_f32(f32::NEG_INFINITY.to_bits())),
                    _ => {
                        super::super::set_why(format!("wave_op:{fname}:op={op_k}"));
                        return None;
                    }
                };
                let a0 = self.exclude_helper_val(ab, self.f32_ty, a0, ident);
                let fn_id = self.air.declare_fn(air_name, self.f32_ty, vec![self.f32_ty], 2);
                Some(MappedVal::Val(self.air.emit(ab, self.f32_ty, AirOp::Call { func: fn_id, args: vec![a0] })))
            }
            // waveActiveBit (120): 0=AND, 1=OR, 2=XOR
            ("dx.op.waveActiveBit.i32", 120) => {
                let a0 = self.val_of(*args.get(1)?)?;
                let op_k = self.const_u32(*args.get(2)?)?;
                let (air_name, ident) = match op_k {
                    0 => ("air.simd_and.u.i32", self.air.c_i32(-1)),
                    1 => ("air.simd_or.u.i32", self.air.c_i32(0)),
                    2 => ("air.simd_xor.u.i32", self.air.c_i32(0)),
                    _ => {
                        super::super::set_why(format!("wave_bit:{fname}:op={op_k}"));
                        return None;
                    }
                };
                let a0 = self.exclude_helper_val(ab, self.i32_ty, a0, ident);
                let fn_id = self.air.declare_fn(air_name, self.i32_ty, vec![self.i32_ty], 2);
                Some(MappedVal::Val(self.air.emit(ab, self.i32_ty, AirOp::Call { func: fn_id, args: vec![a0] })))
            }
            // wavePrefixOp (121): op=0 exclusive sum
            ("dx.op.wavePrefixOp.i32", 121) => {
                let a0 = self.val_of(*args.get(1)?)?;
                let op_k = self.const_u32(*args.get(2)?)?;
                if op_k != 0 {
                    super::super::set_why(format!("wave_prefix:{fname}:op={op_k}"));
                    return None;
                }
                let ident = self.air.c_i32(0);
                let a0 = self.exclude_helper_val(ab, self.i32_ty, a0, ident);
                let fn_id = self.air.declare_fn("air.simd_prefix_exclusive_sum.u.i32", self.i32_ty, vec![self.i32_ty], 2);
                Some(MappedVal::Val(self.air.emit(ab, self.i32_ty, AirOp::Call { func: fn_id, args: vec![a0] })))
            }
            ("dx.op.wavePrefixOp.f32", 121) => {
                let a0 = self.val_of(*args.get(1)?)?;
                let op_k = self.const_u32(*args.get(2)?)?;
                if op_k != 0 {
                    super::super::set_why(format!("wave_prefix:{fname}:op={op_k}"));
                    return None;
                }
                let ident = self.air.c_f32(0);
                let a0 = self.exclude_helper_val(ab, self.f32_ty, a0, ident);
                let fn_id = self.air.declare_fn("air.simd_prefix_exclusive_sum.f32", self.f32_ty, vec![self.f32_ty], 2);
                Some(MappedVal::Val(self.air.emit(ab, self.f32_ty, AirOp::Call { func: fn_id, args: vec![a0] })))
            }
            // quadReadLaneAt (122) -> air.quad_shuffle.u.i32. The lane is the
            // one in the four-lane quad; an outside value reads as the lane
            // modulo four on D3D, so it is masked to 0..3 like the wave lane.
            ("dx.op.quadReadLaneAt.i32", 122) => {
                let a0 = self.val_of(*args.get(1)?)?;
                let lane16 = self.lane16(ab, *args.get(2)?, 3)?;
                let fn_id = self.air.declare_fn("air.quad_shuffle.u.i32", self.i32_ty, vec![self.i32_ty, self.i16_ty], 2);
                Some(MappedVal::Val(self.air.emit(ab, self.i32_ty, AirOp::Call { func: fn_id, args: vec![a0, lane16] })))
            }
            // quadOp (123): 0=X (xor 1), 1=Y (xor 2), 2=Diag (xor 3)
            ("dx.op.quadOp.i32", 123) => {
                let a0 = self.val_of(*args.get(1)?)?;
                let kind = self.const_u32(*args.get(2)?)?;
                let mask = match kind {
                    0 => 1i16,
                    1 => 2i16,
                    2 => 3i16,
                    _ => {
                        super::super::set_why(format!("quad_op:{fname}:kind={kind}"));
                        return None;
                    }
                };
                let mask_v: AirV = self.air.c_i16(mask);
                let fn_id = self.air.declare_fn("air.quad_shuffle_xor.u.i32", self.i32_ty, vec![self.i32_ty, self.i16_ty], 2);
                Some(MappedVal::Val(self.air.emit(ab, self.i32_ty, AirOp::Call { func: fn_id, args: vec![a0, mask_v] })))
            }
            _ => None,
        }
    }

    /// DXIL lane index masked to `mask` and narrowed to the `i16` shuffles take.
    fn lane16(&mut self, ab: usize, lane_arg: DxV, mask: u32) -> Option<AirV> {
        if let Some(c) = self.const_u32(lane_arg) {
            let c16 = (c & mask) as i16;
            return Some(self.air.c_i16(c16));
        }
        let lane32 = self.val_of(lane_arg)?;
        let mask_v = self.air.c_i32(mask as i32);
        let masked = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::And, a: lane32, b: mask_v, fast_math: 0 });
        Some(self.air.emit(ab, self.i16_ty, AirOp::Cast { op: CastOp::Trunc, v: masked }))
    }

    /// `waveReadLaneAt` lane, masked to the 32 lanes of an Apple silicon wave.
    fn wave_lane16(&mut self, lane_arg: DxV, ab: usize) -> Option<AirV> {
        self.lane16(ab, lane_arg, 31)
    }
}
