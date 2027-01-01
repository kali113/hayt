//! Inline hardware ray query (`air.raytracing.*` / `intersection_query`)
//! lowering for direct AIR 2.7 compute kernels.
//!
//! Matches Hayt's RT acceleration structure header layout
//! (`{ ptr addrspace(1) accel_struct, ptr addrspace(2) contributions_meta }`)
//! and maps DXIL ray query opcodes (`178..=215`) cleanly to Metal's
//! `struct._intersection_query_t` intrinsics.

use super::{Handle, LowerCtx, MappedVal};
use crate::emit::air::bitcode::{BinOp, CastOp, Op as AirOp, Term as AirTerm, V as AirV};
use crate::emit::bitcode::V as DxV;
use crate::emit::queries::WHOLE_WALK;

/// The fields of a kept intersector result, in the slots' order.
pub(super) const HIT_SLOTS: usize = 8;
const HIT_TYPE: usize = 0;
const HIT_DISTANCE: usize = 1;
const HIT_PRIMITIVE: usize = 2;
const HIT_GEOMETRY: usize = 3;
const HIT_INSTANCE: usize = 4;
const HIT_USER_INSTANCE: usize = 5;
const HIT_BARYCENTRIC: usize = 6;
const HIT_FRONT: usize = 7;
/// Where each slot's field is in `air.intersect`'s returned struct (field 4
/// is the primitive's data pointer).
const HIT_FIELD: [u32; HIT_SLOTS] = [0, 1, 2, 3, 5, 6, 7, 8];

impl<'a> LowerCtx<'a> {
    /// Resolves an RTAS header pointer (`ptr addrspace(1)`) from either a root
    /// SRV (`Handle::RootBuf`) or resource heap entry (`Handle::Heap { kind: 16, .. }`).
    /// Cached per root offset or `(target_ab, idx)` so repeated ray queries reuse one load.
    fn resolve_rtas_header(&mut self, h: Handle) -> Option<AirV> {
        match h {
            Handle::RootBuf { .. } => self.resolve_buf_ptr(h).map(|(ptr, _)| ptr),
            Handle::Heap { def_ab, idx, kind: 16, .. } => {
                let target_ab = if self.air.const_int(idx).is_some() { self.entry_ab } else { def_ab };
                if let Some(&hdr) = self.rtas_desc_cache.get(&(target_ab, idx)) {
                    return Some(hdr);
                }
                let entry_i8 = self.resolve_res_entry_i8(def_ab, idx, false)?;
                let i8_p1_p2 = self.air.ptr(self.i8_p1, 2);
                let entry_p = self.air.emit(target_ab, i8_p1_p2, AirOp::Cast { op: CastOp::Bitcast, v: entry_i8 });
                let hdr = self.air.emit(target_ab, self.i8_p1, AirOp::Load { ptr: entry_p, align_log2: 3, volatile: false });
                self.rtas_desc_cache.insert((target_ab, idx), hdr);
                Some(hdr)
            }
            _ => {
                super::super::set_why(format!("rtas_handle:{h:?}"));
                None
            }
        }
    }

    fn rq_of(&self, v: DxV) -> Option<(AirV, AirV, AirV, u32)> {
        let DxV::Inst(hi) = v else {
            super::super::set_why("rq_non_inst");
            return None;
        };
        match self.inst_map[hi as usize].as_ref()? {
            MappedVal::RayQuery { rq, meta_slot, valid_slot, static_flags } => {
                Some((*rq, *meta_slot, *valid_slot, *static_flags))
            }
            _ => {
                super::super::set_why("rq_not_rayquery");
                None
            }
        }
    }

    fn emit_ptr_nonzero(&mut self, ab: usize, ptr_v: AirV) -> AirV {
        let z = self.air.c_i64(0);
        let addr = self.air.emit(ab, self.i64_ty, AirOp::Cast { op: CastOp::PtrToInt, v: ptr_v });
        self.air.emit(ab, self.i1_ty, AirOp::Cmp { pred: 33, a: addr, b: z }) // ICMP_NE
    }

    fn decode_ray_flags(&mut self, ab: usize, flags_v: AirV) -> (AirV, AirV, AirV, AirV, AirV) {
        let c0 = self.air.c_i32(0);
        let c1 = self.air.c_i32(1);
        let c2 = self.air.c_i32(2);
        let c4 = self.air.c_i32(4);
        let c6 = self.air.c_i32(6);
        let c32 = self.air.c_i32(32);
        let c64 = self.air.c_i32(64);
        let c16 = self.air.c_i32(16);
        let c256 = self.air.c_i32(256);
        let c512 = self.air.c_i32(512);

        // `triangle_cull_mode` (`arg[8]`): 0=none, 1=front (0x20), 2=back (0x10).
        let is_front = {
            let m = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::And, a: flags_v, b: c32, fast_math: 0 });
            self.air.emit(ab, self.i1_ty, AirOp::Cmp { pred: 33, a: m, b: c0 })
        };
        let is_back = {
            let m = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::And, a: flags_v, b: c16, fast_math: 0 });
            self.air.emit(ab, self.i1_ty, AirOp::Cmp { pred: 33, a: m, b: c0 })
        };
        let back_or_none = self.air.emit(ab, self.i32_ty, AirOp::Select { cond: is_back, t: c2, f: c0 });
        let cull_mode = self.air.emit(ab, self.i32_ty, AirOp::Select { cond: is_front, t: c1, f: back_or_none });

        // `geometry_cull_mode` (`arg[9]`): 0=none, 1=triangle (0x100), 2=bounding_box (0x200).
        let is_skip_tri = {
            let m = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::And, a: flags_v, b: c256, fast_math: 0 });
            self.air.emit(ab, self.i1_ty, AirOp::Cmp { pred: 33, a: m, b: c0 })
        };
        let is_skip_proc = {
            let m = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::And, a: flags_v, b: c512, fast_math: 0 });
            self.air.emit(ab, self.i1_ty, AirOp::Cmp { pred: 33, a: m, b: c0 })
        };
        let proc_or_none = self.air.emit(ab, self.i32_ty, AirOp::Select { cond: is_skip_proc, t: c2, f: c0 });
        let geom_cull_mode = self.air.emit(ab, self.i32_ty, AirOp::Select { cond: is_skip_tri, t: c1, f: proc_or_none });

        // `opacity_cull_mode` (`arg[10]`): 0=none, 1=CULL_OPAQUE (0x40), 2=CULL_NON_OPAQUE (0x80).
        let sh_op = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::LShr, a: flags_v, b: c6, fast_math: 0 });
        let cull_non_op = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::And, a: sh_op, b: c2, fast_math: 0 });
        let is_cull_op = {
            let m = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::And, a: flags_v, b: c64, fast_math: 0 });
            self.air.emit(ab, self.i1_ty, AirOp::Cmp { pred: 33, a: m, b: c0 })
        };
        let cull_opacity = self.air.emit(ab, self.i32_ty, AirOp::Select { cond: is_cull_op, t: c1, f: cull_non_op });

        // `force_opacity` (`arg[11]`): 0=none, 1=FORCE_OPAQUE (0x01), 2=FORCE_NON_OPAQUE (0x02).
        let is_force_op = {
            let m = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::And, a: flags_v, b: c1, fast_math: 0 });
            self.air.emit(ab, self.i1_ty, AirOp::Cmp { pred: 33, a: m, b: c0 })
        };
        let is_force_non = {
            let m = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::And, a: flags_v, b: c2, fast_math: 0 });
            self.air.emit(ab, self.i1_ty, AirOp::Cmp { pred: 33, a: m, b: c0 })
        };
        let fn_or_none = self.air.emit(ab, self.i32_ty, AirOp::Select { cond: is_force_non, t: c2, f: c0 });
        let force_opacity = self.air.emit(ab, self.i32_ty, AirOp::Select { cond: is_force_op, t: c1, f: fn_or_none });

        // `accept_any_intersection` (`arg[17]`): ACCEPT_FIRST_HIT_AND_END_SEARCH (0x04).
        let afh_m = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::And, a: flags_v, b: c4, fast_math: 0 });
        let accept_first = self.air.emit(ab, self.i1_ty, AirOp::Cmp { pred: 33, a: afh_m, b: c0 });

        (cull_mode, geom_cull_mode, cull_opacity, force_opacity, accept_first)
    }

    fn mk_v3f32_rt(&mut self, ab: usize, x: AirV, y: AirV, z: AirV) -> AirV {
        let c0 = self.air.c_i32(0);
        let c1 = self.air.c_i32(1);
        let c2 = self.air.c_i32(2);
        let u = self.air.c_undef(self.v3f32_ty);
        let v0 = self.air.emit(ab, self.v3f32_ty, AirOp::InsertElement { vec: u, elt: x, idx: c0 });
        let v1 = self.air.emit(ab, self.v3f32_ty, AirOp::InsertElement { vec: v0, elt: y, idx: c1 });
        self.air.emit(ab, self.v3f32_ty, AirOp::InsertElement { vec: v1, elt: z, idx: c2 })
    }

    pub(super) fn lower_rt_op(
        &mut self,
        ab: &mut usize,
        fname: &str,
        opcode: u32,
        args: &[DxV],
    ) -> Option<MappedVal> {
        if opcode != 178
            && let Some(DxV::Inst(hi)) = args.get(1)
            && let Some(MappedVal::RayHit { meta_slot, static_flags, slots }) = self.inst_map[*hi as usize]
        {
            return self.lower_whole_op(ab, opcode, args, meta_slot, static_flags, slots);
        }
        match (fname, opcode) {
            // allocateRayQuery(flags) -> RayQuery handle + entry allocas for meta ptr & valid flag.
            ("dx.op.allocateRayQuery", 178) => {
                let static_flags = self.const_u32(*args.get(1)?)?;
                if static_flags & WHOLE_WALK != 0 {
                    return Some(self.allocate_hit(*ab, static_flags));
                }
                let c1 = self.air.c_i32(1);
                let f = self.air.c_i1(false);
                let alloc_fn = self.air.declare_fn(
                    "air.allocate_intersection_query.instancing.triangle_data",
                    self.rq_p,
                    vec![],
                    1,
                );
                let rq = self.air.emit(self.entry_ab, self.rq_p, AirOp::Call { func: alloc_fn, args: vec![] });
                let i8_p2_p0 = self.air.ptr(self.i8_p2, 0);
                let meta_slot = self.air.emit_front(
                    self.entry_ab,
                    i8_p2_p0,
                    AirOp::Alloca { value_ty: self.i8_p2, size_ty: self.i32_ty, size: c1, align_log2: 3 },
                );
                let i1_p0 = self.air.ptr(self.i1_ty, 0);
                let valid_slot = self.air.emit_front(
                    self.entry_ab,
                    i1_p0,
                    AirOp::Alloca { value_ty: self.i1_ty, size_ty: self.i32_ty, size: c1, align_log2: 0 },
                );
                self.air.emit(*ab, self.void_ty, AirOp::Store { ptr: valid_slot, val: f, align_log2: 0, volatile: false });
                Some(MappedVal::RayQuery { rq, meta_slot, valid_slot, static_flags })
            }
            // rayQuery_TraceRayInline(179, rq, structure, dyn_flags, mask, ox, oy, oz, tmin, dx, dy, dz, tmax)
            ("dx.op.rayQuery_TraceRayInline", 179) => {
                let (rq, meta_slot, valid_slot, static_flags) = self.rq_of(*args.get(1)?)?;
                let struct_h = self.handle_of(*args.get(2)?)?;
                let dyn_flags = self.val_of(*args.get(3)?)?;
                let mask = self.val_of(*args.get(4)?)?;
                let ox = self.val_of(*args.get(5)?)?;
                let oy = self.val_of(*args.get(6)?)?;
                let oz = self.val_of(*args.get(7)?)?;
                let tmin = self.val_of(*args.get(8)?)?;
                let dx = self.val_of(*args.get(9)?)?;
                let dy = self.val_of(*args.get(10)?)?;
                let dz = self.val_of(*args.get(11)?)?;
                let tmax = self.val_of(*args.get(12)?)?;

                let header = self.resolve_rtas_header(struct_h)?;
                let f = self.air.c_i1(false);
                let t = self.air.c_i1(true);
                let c0 = self.air.c_i32(0);
                let hdr_ok = self.emit_ptr_nonzero(*ab, header);
                let ok_hdr_ab = self.air.add_block_after(*ab);
                let cont_ab = self.air.add_block_after(*ab);
                // Default to invalid until both header and accel_struct are verified non-null.
                self.air.emit(*ab, self.void_ty, AirOp::Store { ptr: valid_slot, val: f, align_log2: 0, volatile: false });
                self.air.terminate(*ab, AirTerm::CondBr(hdr_ok, ok_hdr_ab, cont_ab));

                // Header layout: { ptr addrspace(1) accel_struct, ptr addrspace(2) contributions_meta }
                let accel_p1_p1 = self.air.ptr(self.accel_p1, 1);
                let accel_slot = self.air.emit(ok_hdr_ab, accel_p1_p1, AirOp::Cast { op: CastOp::Bitcast, v: header });
                let accel = self.air.emit(ok_hdr_ab, self.accel_p1, AirOp::Load { ptr: accel_slot, align_log2: 3, volatile: false });
                let c8 = self.air.c_i64(8);
                let meta_i8 = self.air.emit(
                    ok_hdr_ab,
                    self.i8_p1,
                    AirOp::Gep { inbounds: false, pointee: self.i8_ty, ptr: header, indices: vec![c8] },
                );
                let i8_p2_p1 = self.air.ptr(self.i8_p2, 1);
                let meta_p = self.air.emit(ok_hdr_ab, i8_p2_p1, AirOp::Cast { op: CastOp::Bitcast, v: meta_i8 });
                let meta = self.air.emit(ok_hdr_ab, self.i8_p2, AirOp::Load { ptr: meta_p, align_log2: 3, volatile: false });
                self.air.emit(ok_hdr_ab, self.void_ty, AirOp::Store { ptr: meta_slot, val: meta, align_log2: 3, volatile: false });

                let accel_ok = self.emit_ptr_nonzero(ok_hdr_ab, accel);
                let run_ab = self.air.add_block_after(ok_hdr_ab);
                self.air.terminate(ok_hdr_ab, AirTerm::CondBr(accel_ok, run_ab, cont_ab));

                let origin = self.mk_v3f32_rt(run_ab, ox, oy, oz);
                let dir = self.mk_v3f32_rt(run_ab, dx, dy, dz);
                let (cull_mode, geom_cull_mode, cull_opacity, force_opacity, accept_first) =
                    if let Some(d_c) = self.const_u32(*args.get(3)?) {
                        let comb = static_flags | d_c;
                        let cull_m = if (comb & 0x20) != 0 {
                            self.air.c_i32(1)
                        } else if (comb & 0x10) != 0 {
                            self.air.c_i32(2)
                        } else {
                            c0
                        };
                        let geom_c = if (comb & 0x100) != 0 {
                            self.air.c_i32(1)
                        } else if (comb & 0x200) != 0 {
                            self.air.c_i32(2)
                        } else {
                            c0
                        };
                        let cull_o = if (comb & 0x40) != 0 {
                            self.air.c_i32(1)
                        } else if (comb & 0x80) != 0 {
                            self.air.c_i32(2)
                        } else {
                            c0
                        };
                        let force_o = if (comb & 0x01) != 0 {
                            self.air.c_i32(1)
                        } else if (comb & 0x02) != 0 {
                            self.air.c_i32(2)
                        } else {
                            c0
                        };
                        let afh = self.air.c_i1((comb & 0x04) != 0);
                        (cull_m, geom_c, cull_o, force_o, afh)
                    } else {
                        let sf = self.air.c_u32(static_flags);
                        let comb = self.air.emit(run_ab, self.i32_ty, AirOp::Bin { op: BinOp::Or, a: sf, b: dyn_flags, fast_math: 0 });
                        self.decode_ray_flags(run_ab, comb)
                    };

                let c3 = self.air.c_i32(3);
                let reset_fn = self.air.declare_fn(
                    "air.reset_intersection_query.instancing.triangle_data",
                    self.void_ty,
                    vec![
                        self.rq_p,
                        self.v3f32_ty,
                        self.v3f32_ty,
                        self.f32_ty,
                        self.f32_ty,
                        self.accel_p1,
                        self.i32_ty,
                        self.i32_ty,
                        self.i32_ty,
                        self.i32_ty,
                        self.i32_ty,
                        self.i32_ty,
                        self.i32_ty,
                        self.i32_ty,
                        self.i32_ty,
                        self.i32_ty,
                        self.i1_ty,
                        self.i1_ty,
                    ],
                    1,
                );
                self.air.emit(
                    run_ab,
                    self.void_ty,
                    AirOp::Call {
                        func: reset_fn,
                        args: vec![
                            rq, origin, dir, tmin, tmax, accel, mask, c0, cull_mode, geom_cull_mode,
                            cull_opacity, force_opacity, c3, c0, c0, c0, f, accept_first,
                        ],
                    },
                );
                self.air.emit(run_ab, self.void_ty, AirOp::Store { ptr: valid_slot, val: t, align_log2: 0, volatile: false });
                self.air.terminate(run_ab, AirTerm::Br(cont_ab));
                *ab = cont_ab;
                Some(MappedVal::Val(c0))
            }
            ("dx.op.rayQuery_Proceed.i1", 180) => {
                let (rq, _, valid_slot, _) = self.rq_of(*args.get(1)?)?;
                let next_fn = self.air.declare_fn(
                    "air.next_intersection_query.instancing.triangle_data",
                    self.i1_ty,
                    vec![self.rq_p],
                    1,
                );
                let valid = self.air.emit(*ab, self.i1_ty, AirOp::Load { ptr: valid_slot, align_log2: 0, volatile: false });
                let run_ab = self.air.add_block_after(*ab);
                let cont_ab = self.air.add_block_after(*ab);
                self.air.terminate(*ab, AirTerm::CondBr(valid, run_ab, cont_ab));
                let more = self.air.emit(run_ab, self.i1_ty, AirOp::Call { func: next_fn, args: vec![rq] });
                self.air.terminate(run_ab, AirTerm::Br(cont_ab));
                let f = self.air.c_i1(false);
                let phi = self.air.emit(cont_ab, self.i1_ty, AirOp::Phi(vec![(more, run_ab), (f, *ab)]));
                *ab = cont_ab;
                Some(MappedVal::Val(phi))
            }
            ("dx.op.rayQuery_CommitNonOpaqueTriangleHit", 182) => {
                let (rq, _, _, _) = self.rq_of(*args.get(1)?)?;
                let fn_id = self.air.declare_fn(
                    "air.commit_triangle_intersection_intersection_query.instancing.triangle_data",
                    self.void_ty,
                    vec![self.rq_p],
                    1,
                );
                self.air.emit(*ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![rq] });
                Some(MappedVal::Val(self.air.c_i32(0)))
            }
            ("dx.op.rayQuery_StateScalar.i32", 184) => {
                let (rq, _, valid_slot, _) = self.rq_of(*args.get(1)?)?;
                let fn_id = self.air.declare_fn(
                    "air.get_committed_intersection_type_intersection_query.instancing.triangle_data",
                    self.i32_ty,
                    vec![self.rq_p],
                    4,
                );
                let valid = self.air.emit(*ab, self.i1_ty, AirOp::Load { ptr: valid_slot, align_log2: 0, volatile: false });
                let run_ab = self.air.add_block_after(*ab);
                let cont_ab = self.air.add_block_after(*ab);
                self.air.terminate(*ab, AirTerm::CondBr(valid, run_ab, cont_ab));
                let status = self.air.emit(run_ab, self.i32_ty, AirOp::Call { func: fn_id, args: vec![rq] });
                self.air.terminate(run_ab, AirTerm::Br(cont_ab));
                let c0 = self.air.c_i32(0);
                let phi = self.air.emit(cont_ab, self.i32_ty, AirOp::Phi(vec![(status, run_ab), (c0, *ab)]));
                *ab = cont_ab;
                Some(MappedVal::Val(phi))
            }
            ("dx.op.rayQuery_StateScalar.i1", 191 | 192) => {
                let (rq, _, _, _) = self.rq_of(*args.get(1)?)?;
                let name = if opcode == 191 {
                    "air.is_candidate_triangle_front_facing_intersection_query.instancing.triangle_data"
                } else {
                    "air.is_committed_triangle_front_facing_intersection_query.instancing.triangle_data"
                };
                let fn_id = self.air.declare_fn(name, self.i1_ty, vec![self.rq_p], 4);
                Some(MappedVal::Val(self.air.emit(*ab, self.i1_ty, AirOp::Call { func: fn_id, args: vec![rq] })))
            }
            ("dx.op.rayQuery_StateVector.f32", 193 | 194) => {
                let (rq, _, _, _) = self.rq_of(*args.get(1)?)?;
                let comp_dx = *args.get(2)?;
                let comp = if let Some(c) = self.const_u32(comp_dx) {
                    self.air.c_i32(c as i32)
                } else {
                    let raw = self.val_of(comp_dx)?;
                    if self.air.value_ty(raw) == Some(self.i32_ty) {
                        raw
                    } else {
                        self.air.emit(*ab, self.i32_ty, AirOp::Cast { op: CastOp::ZExt, v: raw })
                    }
                };
                let name = if opcode == 193 {
                    "air.get_candidate_triangle_barycentric_coord_intersection_query.instancing.triangle_data"
                } else {
                    "air.get_committed_triangle_barycentric_coord_intersection_query.instancing.triangle_data"
                };
                let fn_id = self.air.declare_fn(name, self.v2f32_ty, vec![self.rq_p], 4);
                let b = self.air.emit(*ab, self.v2f32_ty, AirOp::Call { func: fn_id, args: vec![rq] });
                Some(MappedVal::Val(self.air.emit(*ab, self.f32_ty, AirOp::ExtractElement { vec: b, idx: comp })))
            }
            ("dx.op.rayQuery_StateScalar.f32", 199 | 200) => {
                let (rq, _, _, _) = self.rq_of(*args.get(1)?)?;
                let name = if opcode == 199 {
                    "air.get_candidate_triangle_distance_intersection_query.instancing.triangle_data"
                } else {
                    "air.get_committed_distance_intersection_query.instancing.triangle_data"
                };
                let fn_id = self.air.declare_fn(name, self.f32_ty, vec![self.rq_p], 4);
                Some(MappedVal::Val(self.air.emit(*ab, self.f32_ty, AirOp::Call { func: fn_id, args: vec![rq] })))
            }
            ("dx.op.rayQuery_StateScalar.i32", 201 | 202 | 203 | 204 | 207 | 208 | 209 | 210) => {
                let (rq, _, _, _) = self.rq_of(*args.get(1)?)?;
                let name = match opcode {
                    201 => "air.get_candidate_instance_id_intersection_query.instancing.triangle_data",
                    202 => "air.get_candidate_user_instance_id_intersection_query.instancing.triangle_data",
                    203 => "air.get_candidate_geometry_id_intersection_query.instancing.triangle_data",
                    204 => "air.get_candidate_primitive_id_intersection_query.instancing.triangle_data",
                    207 => "air.get_committed_instance_id_intersection_query.instancing.triangle_data",
                    208 => "air.get_committed_user_instance_id_intersection_query.instancing.triangle_data",
                    209 => "air.get_committed_geometry_id_intersection_query.instancing.triangle_data",
                    210 => "air.get_committed_primitive_id_intersection_query.instancing.triangle_data",
                    _ => unreachable!(),
                };
                let fn_id = self.air.declare_fn(name, self.i32_ty, vec![self.rq_p], 4);
                Some(MappedVal::Val(self.air.emit(*ab, self.i32_ty, AirOp::Call { func: fn_id, args: vec![rq] })))
            }
            // InstanceContributionToHitGroupIndex (214 cand / 215 comm) via full unmasked
            // `meta_slot[instance_id]` (console dword 52: 24-bit contribution + 8-bit upper payload/flags).
            // Opcode 215 also guards on `get_committed_intersection_type != 0` so speculative calls
            // on missed rays never index `meta_slot` with an uninitialized instance ID.
            ("dx.op.rayQuery_StateScalar.i32", 214 | 215) => {
                let (rq, meta_slot, valid_slot, _) = self.rq_of(*args.get(1)?)?;
                let meta = self.air.emit(*ab, self.i8_p2, AirOp::Load { ptr: meta_slot, align_log2: 3, volatile: false });
                let meta_ok = self.emit_ptr_nonzero(*ab, meta);
                let valid = self.air.emit(*ab, self.i1_ty, AirOp::Load { ptr: valid_slot, align_log2: 0, volatile: false });
                let base_ok = self.air.emit(*ab, self.i1_ty, AirOp::Bin { op: BinOp::And, a: valid, b: meta_ok, fast_math: 0 });
                let ok = if opcode == 215 {
                    let hit_ab = self.air.add_block_after(*ab);
                    let join_ab = self.air.add_block_after(hit_ab);
                    self.air.terminate(*ab, AirTerm::CondBr(base_ok, hit_ab, join_ab));
                    let ty_fn = self.air.declare_fn(
                        "air.get_committed_intersection_type_intersection_query.instancing.triangle_data",
                        self.i32_ty,
                        vec![self.rq_p],
                        4,
                    );
                    let status = self.air.emit(hit_ab, self.i32_ty, AirOp::Call { func: ty_fn, args: vec![rq] });
                    let c0 = self.air.c_i32(0);
                    let hit = self.air.emit(hit_ab, self.i1_ty, AirOp::Cmp { pred: 33, a: status, b: c0 });
                    self.air.terminate(hit_ab, AirTerm::Br(join_ab));
                    let f = self.air.c_i1(false);
                    let phi_ok = self.air.emit(join_ab, self.i1_ty, AirOp::Phi(vec![(hit, hit_ab), (f, *ab)]));
                    *ab = join_ab;
                    phi_ok
                } else {
                    base_ok
                };
                let run_ab = self.air.add_block_after(*ab);
                let cont_ab = self.air.add_block_after(*ab);
                self.air.terminate(*ab, AirTerm::CondBr(ok, run_ab, cont_ab));
                let id_name = if opcode == 214 {
                    "air.get_candidate_instance_id_intersection_query.instancing.triangle_data"
                } else {
                    "air.get_committed_instance_id_intersection_query.instancing.triangle_data"
                };
                let id_fn = self.air.declare_fn(id_name, self.i32_ty, vec![self.rq_p], 4);
                let inst_id = self.air.emit(run_ab, self.i32_ty, AirOp::Call { func: id_fn, args: vec![rq] });
                let idx64 = self.air.emit(run_ab, self.i64_ty, AirOp::Cast { op: CastOp::SExt, v: inst_id });
                let meta_i32 = self.air.emit(run_ab, self.i32_p2, AirOp::Cast { op: CastOp::Bitcast, v: meta });
                let ep = self.air.emit(
                    run_ab,
                    self.i32_p2,
                    AirOp::Gep { inbounds: false, pointee: self.i32_ty, ptr: meta_i32, indices: vec![idx64] },
                );
                let word = self.air.emit(run_ab, self.i32_ty, AirOp::Load { ptr: ep, align_log2: 2, volatile: false });
                self.air.terminate(run_ab, AirTerm::Br(cont_ab));
                let c0 = self.air.c_i32(0);
                let phi = self.air.emit(cont_ab, self.i32_ty, AirOp::Phi(vec![(word, run_ab), (c0, *ab)]));
                *ab = cont_ab;
                Some(MappedVal::Val(phi))
            }
            // CommittedObjectToWorld3x4 (188) -> { <3 x float>, <3 x float>, <3 x float>, <3 x float> }.
            ("dx.op.rayQuery_StateMatrix.f32", 188) => {
                let (rq, _, _, _) = self.rq_of(*args.get(1)?)?;
                let row = self.val_of(*args.get(2)?)?;
                let col_i = self.const_u32(*args.get(3)?)?;
                if col_i >= 4 {
                    super::super::set_why(format!("rt_matrix_col:{col_i}"));
                    return None;
                }
                let mat_ty = self.air.anon_struct(vec![self.v3f32_ty; 4]);
                let fn_id = self.air.declare_fn(
                    "air.get_committed_object_to_world_transform_intersection_query.instancing.triangle_data",
                    mat_ty,
                    vec![self.rq_p],
                    4,
                );
                let mat = self.air.emit(*ab, mat_ty, AirOp::Call { func: fn_id, args: vec![rq] });
                let col_v = self.air.emit(*ab, self.v3f32_ty, AirOp::ExtractValue { agg: mat, idx: col_i });
                Some(MappedVal::Val(self.air.emit(*ab, self.f32_ty, AirOp::ExtractElement { vec: col_v, idx: row })))
            }
            _ => None,
        }
    }
}

impl<'a> LowerCtx<'a> {
    fn hit_types(&mut self) -> [crate::emit::air::bitcode::Ty; HIT_SLOTS] {
        let (i, f, b, v) = (self.i32_ty, self.f32_ty, self.i1_ty, self.v2f32_ty);
        [i, f, i, i, i, i, v, b]
    }

    fn entry_slot(&mut self, ty: crate::emit::air::bitcode::Ty, align_log2: u8) -> AirV {
        let c1 = self.air.c_i32(1);
        let p = self.air.ptr(ty, 0);
        self.air.emit_front(self.entry_ab, p, AirOp::Alloca { value_ty: ty, size_ty: self.i32_ty, size: c1, align_log2 })
    }

    fn allocate_hit(&mut self, ab: usize, static_flags: u32) -> MappedVal {
        let meta_slot = self.entry_slot(self.i8_p2, 3);
        let slots = self.hit_types().map(|t| self.entry_slot(t, 0));
        // No hit until a ray is traced.
        let none = self.air.c_i32(0);
        self.air.emit(ab, self.void_ty, AirOp::Store { ptr: slots[HIT_TYPE], val: none, align_log2: 0, volatile: false });
        MappedVal::RayHit { meta_slot, static_flags, slots }
    }

    fn load_hit(&mut self, ab: usize, slots: [AirV; HIT_SLOTS], k: usize) -> AirV {
        let ty = self.hit_types()[k];
        self.air.emit(ab, ty, AirOp::Load { ptr: slots[k], align_log2: 0, volatile: false })
    }

    /// The operations on a walk taken whole.
    fn lower_whole_op(
        &mut self,
        ab: &mut usize,
        opcode: u32,
        args: &[DxV],
        meta_slot: AirV,
        static_flags: u32,
        slots: [AirV; HIT_SLOTS],
    ) -> Option<MappedVal> {
        match opcode {
            179 => {
                let flags = static_flags | self.const_u32(*args.get(3)?)?;
                self.lower_intersect(ab, args, flags, meta_slot, slots)
            }
            // The intersector has walked to the end: nothing to step.
            180 => Some(MappedVal::Val(self.air.c_i1(false))),
            184 => Some(MappedVal::Val(self.load_hit(*ab, slots, HIT_TYPE))),
            192 => Some(MappedVal::Val(self.load_hit(*ab, slots, HIT_FRONT))),
            194 => {
                let comp = self.const_u32(*args.get(2)?)?;
                let comp = self.air.c_i32(comp as i32);
                let b = self.load_hit(*ab, slots, HIT_BARYCENTRIC);
                Some(MappedVal::Val(self.air.emit(*ab, self.f32_ty, AirOp::ExtractElement { vec: b, idx: comp })))
            }
            200 => Some(MappedVal::Val(self.load_hit(*ab, slots, HIT_DISTANCE))),
            207..=210 => {
                let k = [HIT_INSTANCE, HIT_USER_INSTANCE, HIT_GEOMETRY, HIT_PRIMITIVE][(opcode - 207) as usize];
                Some(MappedVal::Val(self.load_hit(*ab, slots, k)))
            }
            // The committed instance's contribution, only on a hit (and only
            // then is the slot's meta pointer known to be set).
            215 => {
                let status = self.load_hit(*ab, slots, HIT_TYPE);
                let c0 = self.air.c_i32(0);
                let hit = self.air.emit(*ab, self.i1_ty, AirOp::Cmp { pred: 33, a: status, b: c0 });
                let meta_ab = self.air.add_block_after(*ab);
                let run_ab = self.air.add_block_after(meta_ab);
                let cont_ab = self.air.add_block_after(run_ab);
                self.air.terminate(*ab, AirTerm::CondBr(hit, meta_ab, cont_ab));
                let meta = self.air.emit(meta_ab, self.i8_p2, AirOp::Load { ptr: meta_slot, align_log2: 3, volatile: false });
                let meta_ok = self.emit_ptr_nonzero(meta_ab, meta);
                self.air.terminate(meta_ab, AirTerm::CondBr(meta_ok, run_ab, cont_ab));
                let inst_id = self.load_hit(run_ab, slots, HIT_INSTANCE);
                let idx64 = self.air.emit(run_ab, self.i64_ty, AirOp::Cast { op: CastOp::SExt, v: inst_id });
                let meta_i32 = self.air.emit(run_ab, self.i32_p2, AirOp::Cast { op: CastOp::Bitcast, v: meta });
                let ep = self.air.emit(
                    run_ab,
                    self.i32_p2,
                    AirOp::Gep { inbounds: false, pointee: self.i32_ty, ptr: meta_i32, indices: vec![idx64] },
                );
                let word = self.air.emit(run_ab, self.i32_ty, AirOp::Load { ptr: ep, align_log2: 2, volatile: false });
                self.air.terminate(run_ab, AirTerm::Br(cont_ab));
                let phi = self.air.emit(
                    cont_ab,
                    self.i32_ty,
                    AirOp::Phi(vec![(word, run_ab), (c0, meta_ab), (c0, *ab)]),
                );
                *ab = cont_ab;
                Some(MappedVal::Val(phi))
            }
            _ => {
                super::super::set_why(format!("rt_whole_op:{opcode}"));
                None
            }
        }
    }

    /// `rayQuery_TraceRayInline` of a walk taken whole: one `air.intersect`
    /// with no intersection function table, its result kept in `slots`.
    fn lower_intersect(
        &mut self,
        ab: &mut usize,
        args: &[DxV],
        flags: u32,
        meta_slot: AirV,
        slots: [AirV; HIT_SLOTS],
    ) -> Option<MappedVal> {
        let struct_h = self.handle_of(*args.get(2)?)?;
        let mask = self.val_of(*args.get(4)?)?;
        let mut ray = [self.air.c_i32(0); 8];
        for (k, v) in ray.iter_mut().enumerate() {
            *v = self.val_of(*args.get(5 + k)?)?;
        }
        let [ox, oy, oz, tmin, dx, dy, dz, tmax] = ray;

        let header = self.resolve_rtas_header(struct_h)?;
        let c0 = self.air.c_i32(0);
        self.air.emit(*ab, self.void_ty, AirOp::Store { ptr: slots[HIT_TYPE], val: c0, align_log2: 0, volatile: false });
        let hdr_ok = self.emit_ptr_nonzero(*ab, header);
        let ok_ab = self.air.add_block_after(*ab);
        let cont_ab = self.air.add_block_after(*ab);
        self.air.terminate(*ab, AirTerm::CondBr(hdr_ok, ok_ab, cont_ab));

        // Header layout: { ptr addrspace(1) accel_struct, ptr addrspace(2) contributions_meta }
        let accel_p1_p1 = self.air.ptr(self.accel_p1, 1);
        let accel_slot = self.air.emit(ok_ab, accel_p1_p1, AirOp::Cast { op: CastOp::Bitcast, v: header });
        let accel = self.air.emit(ok_ab, self.accel_p1, AirOp::Load { ptr: accel_slot, align_log2: 3, volatile: false });
        let c8 = self.air.c_i64(8);
        let meta_i8 = self.air.emit(ok_ab, self.i8_p1, AirOp::Gep { inbounds: false, pointee: self.i8_ty, ptr: header, indices: vec![c8] });
        let i8_p2_p1 = self.air.ptr(self.i8_p2, 1);
        let meta_p = self.air.emit(ok_ab, i8_p2_p1, AirOp::Cast { op: CastOp::Bitcast, v: meta_i8 });
        let meta = self.air.emit(ok_ab, self.i8_p2, AirOp::Load { ptr: meta_p, align_log2: 3, volatile: false });
        self.air.emit(ok_ab, self.void_ty, AirOp::Store { ptr: meta_slot, val: meta, align_log2: 3, volatile: false });
        let accel_ok = self.emit_ptr_nonzero(ok_ab, accel);
        let run_ab = self.air.add_block_after(ok_ab);
        self.air.terminate(ok_ab, AirTerm::CondBr(accel_ok, run_ab, cont_ab));

        let origin = self.mk_v3f32_rt(run_ab, ox, oy, oz);
        let dir = self.mk_v3f32_rt(run_ab, dx, dy, dz);
        // As `intersector<instancing, triangle_data>` compiles (arguments
        // read off Apple's compiler). Only a walk that forces every triangle
        // opaque comes here (`lower::bvh`): `opacity_cull_mode::non_opaque`
        // culls nothing without an intersection function table.
        let cull_triangle = if flags & 0x20 != 0 { 1 } else if flags & 0x10 != 0 { 2 } else { 0 };
        let cull_geometry = if flags & 0x100 != 0 { 1 } else if flags & 0x200 != 0 { 2 } else { 0 };
        let forced = i32::from(flags & 0x01 != 0);
        let cull_opacity = if flags & 0x40 != 0 { 1 } else if forced == 0 { 2 } else { 0 };

        let table_s = self.air.opaque("struct._intersection_function_table_t");
        let table_p = self.air.ptr(table_s, 1);
        let table_fn = self.air.declare_fn("air.get_null_intersection_function_table", table_p, vec![], 4);
        let table = self.air.emit(run_ab, table_p, AirOp::Call { func: table_fn, args: vec![] });
        let data_p = self.air.ptr(self.i8_ty, 1);
        let null_p = self.air.ptr(self.i8_ty, 0);
        let types = self.hit_types();
        let result_ty = self.air.anon_struct(vec![
            types[0], types[1], types[2], types[3], data_p, types[4], types[5], types[6], types[7],
        ]);
        let params = vec![
            self.v3f32_ty, self.v3f32_ty, self.f32_ty, self.f32_ty, self.accel_p1, self.i32_ty, table_p, null_p,
            self.i64_ty, self.i32_ty, self.i32_ty, self.i32_ty, self.i32_ty, self.i32_ty, self.i32_ty,
            self.i32_ty, self.i32_ty, self.i32_ty, self.i1_ty, self.i1_ty,
        ];
        let intersect = self.air.declare_fn("air.intersect.instancing.triangle_data", result_ty, params, 1);
        let null = self.air.c_zero(null_p);
        let zero64 = self.air.c_i64(0);
        let mut call = vec![origin, dir, tmin, tmax, accel, mask, table, null, zero64, c0];
        for x in [cull_triangle, cull_geometry, cull_opacity, forced] {
            call.push(self.air.c_i32(x));
        }
        // Geometry types 3 (triangles and boxes, as the query's), two
        // limits left open, and the unused flag.
        for x in [3, -1, -1, 0] {
            call.push(self.air.c_i32(x));
        }
        call.push(self.air.c_i1(false));
        call.push(self.air.c_i1(flags & 0x04 != 0));
        let hit = self.air.emit(run_ab, result_ty, AirOp::Call { func: intersect, args: call });
        for (k, ty) in types.into_iter().enumerate() {
            let x = self.air.emit(run_ab, ty, AirOp::ExtractValue { agg: hit, idx: HIT_FIELD[k] });
            self.air.emit(run_ab, self.void_ty, AirOp::Store { ptr: slots[k], val: x, align_log2: 0, volatile: false });
        }
        self.air.terminate(run_ab, AirTerm::Br(cont_ab));
        *ab = cont_ab;
        Some(MappedVal::Val(c0))
    }
}
