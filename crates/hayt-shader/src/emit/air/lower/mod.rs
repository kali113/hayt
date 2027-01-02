//! Direct compute lowering from post-opt DXIL `bitcode::Module` to AIR 2.7 `AirModule`.
//!
//! Tier 1 + Tier 2 compute support:
//! - Root CBV/SRV/UAV pointers, `UserData` constants, `memory`/`view_*` `top_ab` slots
//! - Raw/structured buffers (`.i32`, `.f32`, `.i16`, `.f16`, `.i64`), 32-bit atomics & `cmpxchg`
//! - Textures & typed buffers (`2d`, `2d_array`, `3d`, `cube`, `buffer_1d`), heap & static samplers,
//!   `sample*`, `sampleCmp*`, `gather*`, `getDimensions` (with `air.is_null_texture_*`)
//! - Wave/SIMD/quad intrinsics (`waveGetLaneIndex` via arg 8, `simd_*`, `quad_shuffle*`)
//! - `f32` and `f16` math, `legacyF32ToF16`/`legacyF16ToF32`, bit ops, barriers, LDS
//!
//! Strictly conservative: returns `None` immediately on any unsupported
//! instruction, intrinsic, binding kind, or type so the caller transparently
//! falls back to the standard DXIL -> MSC pipeline.

mod geom;
mod graphics;
mod rt;
mod tex;
mod wave;

pub use geom::FusedGeom;
pub(crate) use geom::lower_fused_geom_mesh;
pub(crate) use graphics::GfxSpec;

use std::collections::HashMap;

use super::bitcode::{
    AirModule, BinOp, CastOp, Const as AirConst, Op as AirOp, RmwOp, Term as AirTerm, Ty as AirTy,
    V as AirV,
};
use super::metallib::StageKind;
use super::{RootKind, TopAbSlot};
use crate::emit::bitcode::{
    Bin, Cast, Const as DxConst, Module as DxModule, Op as DxOp, Rmw, Term as DxTerm,
    TypeDef as DxTypeDef, V as DxV,
};

/// Live system-value and argument-buffer usage discovered before emitting the entry signature.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct StageUsage {
    pub lid: bool,
    pub tg_id: bool,
    pub gid: bool,
    pub tid_in_tg: bool,
    pub quad: bool,
    pub lane_index: bool,
    pub top_ab: bool,
    pub res_heap: bool,
    pub smp_heap: bool,
    pub rog_anchor: bool,
}

impl StageUsage {
    pub fn heap_mask(&self) -> u32 {
        u32::from(self.res_heap) | (u32::from(self.smp_heap) << 1) | (u32::from(self.top_ab) << 2)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum CbufKind {
    I32,
    F32,
    I16,
    F16,
}

/// Returns `(start_lane, count)` when `mask & 0xf` selects 2, 3, or 4 contiguous lanes.
fn contiguous_mask_run(mask: u8) -> Option<(usize, usize)> {
    match mask & 0xf {
        0b0011 => Some((0, 2)),
        0b0110 => Some((1, 2)),
        0b1100 => Some((2, 2)),
        0b0111 => Some((0, 3)),
        0b1110 => Some((1, 3)),
        0b1111 => Some((0, 4)),
        _ => None,
    }
}

/// Tracked origin of a DXIL handle (`dx.op.createHandleFromBinding` /
/// `createHandleFromHeap` / `annotateHandle`).
#[derive(Debug, Clone, Copy)]
pub(super) enum Handle {
    /// Root constants (`b0, space 0`) -> `%top_ab` offset 0.
    UserData,
    /// Root descriptor pointer in `top_ab` at `byte_offset`.
    RootBuf { byte_offset: u32 },
    /// Static sampler index in `top_ab`'s trailing `StaticSamplersTable`.
    StaticSampler { reg: u32 },
    /// Dynamically chosen static sampler index (`i32` Phi over static slots).
    StaticSamplerDyn { def_ab: usize, idx: AirV },
    /// Heap-indexed resource (`def_ab` = defining block, `idx` in AIR `i32`, `kind`, `uav`, `stride`).
    Heap { def_ab: usize, idx: AirV, kind: u8, uav: bool, stride: u32 },
    /// Heap-indexed sampler (`smp_desc_heap_ab` `buffer(1)`).
    HeapSampler { def_ab: usize, idx: AirV },
}

#[derive(Debug, Clone)]
pub(super) enum MappedVal {
    Val(AirV),
    /// A DXIL handle does not materialize as a value until dereferenced.
    Handle(Handle),
    /// Deferred `cbufferLoadLegacy` row; only extracted lanes emit loads.
    CbufRow { handle: Handle, row_const: Option<u32>, row_val: AirV, kind: CbufKind },
    /// Deferred aggregate (e.g. `rawBufferLoad`, `textureLoad`, `waveActiveBallot`).
    Fields(Vec<AirV>),
    /// Inline ray query state allocated in `entry_ab`.
    RayQuery { rq: AirV, meta_slot: AirV, valid_slot: AirV, static_flags: u32 },
    /// A walk taken whole ([`crate::emit::queries::WHOLE_WALK`]): no query
    /// object, only the slots the intersector's result is kept in.
    RayHit { meta_slot: AirV, static_flags: u32, slots: [AirV; rt::HIT_SLOTS] },
}

pub(super) struct LowerCtx<'a> {
    pub(super) air: AirModule,
    pub(super) dx_consts: &'a [(crate::emit::bitcode::Ty, DxConst)],
    pub(super) dx_types: &'a [DxTypeDef],
    pub(super) ty_map: Vec<Option<AirTy>>,
    pub(super) global_map: Vec<Option<AirV>>,
    pub(super) const_cache: HashMap<u32, AirV>,
    pub(super) inst_map: Vec<Option<MappedVal>>,
    pub(super) root_ptrs: HashMap<(RootKind, u32, u32), u32>,
    pub(super) static_samplers_off: Option<u32>,
    pub(super) user_data_dwords: u32,
    pub(super) fast_math: u64,
    pub(super) bounds_check: bool,
    pub(super) entry_ab: usize,
    pub(super) cur_dx_bb: usize,

    // Per-function hoisted base pointers & descriptor/constant caches
    pub(super) top_ab_i8: Option<AirV>,
    pub(super) res_heap_i8: Option<AirV>,
    pub(super) tex_heap_i8: Option<AirV>,
    pub(super) smp_heap_i8: Option<AirV>,
    pub(super) top_ab_cbuf: [Option<AirV>; 4],
    pub(super) root_buf_cache: HashMap<u32, AirV>,
    pub(super) static_tbl_ptr: Option<AirV>,
    pub(super) static_sampler_cache: HashMap<(u32, i64), (AirV, Option<AirV>)>,
    pub(super) res_entry_cache: HashMap<(usize, AirV, bool), AirV>,
    pub(super) smp_entry_cache: HashMap<(usize, AirV), AirV>,
    pub(super) buf_desc_cache: HashMap<(usize, AirV), (AirV, Option<(AirV, AirV)>)>,
    pub(super) tex_desc_cache: HashMap<(usize, AirV, AirTy), (AirV, Option<AirV>)>,
    pub(super) smp_desc_cache: HashMap<(usize, AirV, i64), (AirV, Option<AirV>)>,
    pub(super) rtas_desc_cache: HashMap<(usize, AirV), AirV>,
    pub(super) userdata_cache: HashMap<(CbufKind, u32), AirV>,

    // Cached AIR types
    pub(super) void_ty: AirTy,
    pub(super) i1_ty: AirTy,
    pub(super) i8_ty: AirTy,
    pub(super) i16_ty: AirTy,
    pub(super) i32_ty: AirTy,
    pub(super) i64_ty: AirTy,
    pub(super) f16_ty: AirTy,
    pub(super) f32_ty: AirTy,
    pub(super) v2i32_ty: AirTy,
    pub(super) v3i32_ty: AirTy,
    pub(super) v4i32_ty: AirTy,
    pub(super) v4i64_ty: AirTy,
    pub(super) v2f32_ty: AirTy,
    pub(super) v3f32_ty: AirTy,
    pub(super) v4f32_ty: AirTy,
    pub(super) i8_p1: AirTy,
    pub(super) i8_p2: AirTy,
    pub(super) i16_p1: AirTy,
    pub(super) f16_p1: AirTy,
    pub(super) i32_p0: AirTy,
    pub(super) i32_p1: AirTy,
    pub(super) i32_p2: AirTy,
    pub(super) v4i32_p0: AirTy,
    pub(super) f32_p1: AirTy,
    pub(super) f16_p2: AirTy,
    pub(super) i16_p2: AirTy,
    pub(super) i64_p1: AirTy,
    pub(super) tex2d_p: AirTy,
    pub(super) tex2d_arr_p: AirTy,
    pub(super) depth2d_p: AirTy,
    pub(super) depth2d_arr_p: AirTy,
    pub(super) tex3d_p: AirTy,
    pub(super) texcube_p: AirTy,
    pub(super) texcube_arr_p: AirTy,
    pub(super) tbuf_p: AirTy,
    pub(super) sampler_p: AirTy,
    pub(super) read_f32_ret: AirTy,
    pub(super) read_i32_ret: AirTy,
    pub(super) cmp_f32_ret: AirTy,
    pub(super) rq_p: AirTy,
    pub(super) accel_p1: AirTy,

    // Live entry args (only present when used)
    pub(super) arg_lid: Option<AirV>,
    pub(super) arg_tg_id: Option<AirV>,
    pub(super) arg_gid: Option<AirV>,
    pub(super) arg_tid_in_tg: Option<AirV>,
    pub(super) arg_top_ab: Option<AirV>,
    pub(super) arg_res_heap: Option<AirV>,
    pub(super) arg_smp_heap: Option<AirV>,
    pub(super) arg_lane_index: Option<AirV>,
    pub(in crate::emit::air::lower) gfx: Option<graphics::GfxState>,
}

impl<'a> LowerCtx<'a> {
    /// Float to 32-bit integer with D3D's saturation: NaN gives 0, values
    /// past the range clamp to the largest float below the limit for the cast
    /// (2^31 and 2^32 are not representable in f32, so those would be out of
    /// range) and then select `0x7FFFFFFF` or `0xFFFFFFFF` after the cast.
    /// A bare `fptosi`/`fptoui` out of range is poison in LLVM/AIR; the
    /// hardware conversion is not something shaders can rely on, and D3D's
    /// `v_cvt_*` depend on this saturating. The input is `float` (f16 is
    /// widened to f32 first); a 16-bit destination truncates the i32.
    pub(super) fn lower_float_to_int(&mut self, ab: usize, v: AirV, aty: AirTy, unsigned: bool) -> AirV {
        let f32_ty = self.f32_ty;
        let i32_ty = self.i32_ty;
        let mut x = v;
        if let Some(t) = self.air.value_ty(v)
            && matches!(self.air.type_def(t), super::bitcode::TypeDef::Half)
        {
            x = self.air.emit(ab, f32_ty, AirOp::Cast { op: CastOp::FpExt, v });
        }
        let (lo_bits, hi_bits) = if unsigned {
            (0.0f32.to_bits(), 4294967040.0f32.to_bits()) // 0x4F7FFFFF
        } else {
            ((-2147483648.0f32).to_bits(), 2147483520.0f32.to_bits()) // 0xCF000000, 0x4EFFFFFF
        };
        let lo = self.air.c_f32(lo_bits);
        let hi = self.air.c_f32(hi_bits);
        let z = self.air.c_i32(0);
        // NaN first: comparisons against NaN would send it to the low clamp,
        // which is 0 for unsigned but the signed minimum for signed.
        let nan = self.air.emit(ab, self.i1_ty, AirOp::Cmp { pred: 8, a: x, b: x }); // FCMP_UNO
        let below = self.air.emit(ab, self.i1_ty, AirOp::Cmp { pred: 4, a: x, b: lo }); // FCMP_OLT
        let above = self.air.emit(ab, self.i1_ty, AirOp::Cmp { pred: 2, a: x, b: hi }); // FCMP_OGT
        let lowv = self.air.emit(ab, f32_ty, AirOp::Select { cond: below, t: lo, f: x });
        let clamped = self.air.emit(ab, f32_ty, AirOp::Select { cond: above, t: hi, f: lowv });
        let conv = self.air.emit(ab, i32_ty, AirOp::Cast { op: if unsigned { CastOp::FpToUi } else { CastOp::FpToSi }, v: clamped });
        // Past the top, D3D gives the largest integer of the destination,
        // not the rounded float's value; select it after the cast.
        let top = self.air.c_i32(if unsigned { u32::MAX as i32 } else { i32::MAX });
        let sat = self.air.emit(ab, i32_ty, AirOp::Select { cond: above, t: top, f: conv });
        let res = self.air.emit(ab, i32_ty, AirOp::Select { cond: nan, t: z, f: sat });
        if self.air.value_ty(res) == Some(aty) {
            return res;
        }
        // Narrowing conversion (i16): take the low bits.
        self.air.emit(ab, aty, AirOp::Cast { op: CastOp::Trunc, v: res })
    }

    pub(super) fn is_undef(&self, v: DxV) -> bool {
        matches!(v, DxV::Const(ci) if matches!(self.dx_consts[ci as usize].1, DxConst::Undef))
    }

    pub(super) fn const_u32(&self, v: DxV) -> Option<u32> {
        let DxV::Const(ci) = v else { return None };
        match self.dx_consts[ci as usize].1 {
            DxConst::Int(n) => Some(n as u32),
            _ => None,
        }
    }

    pub(super) fn handle_of(&self, v: DxV) -> Option<Handle> {
        let DxV::Inst(hi) = v else { return None };
        match self.inst_map[hi as usize].as_ref()? {
            MappedVal::Handle(h) => Some(*h),
            _ => None,
        }
    }

    pub(super) fn lower_const(&mut self, ci: u32) -> Option<AirV> {
        if let Some(&v) = self.const_cache.get(&ci) {
            return Some(v);
        }
        let (cty, c) = &self.dx_consts[ci as usize];
        let aty = self.ty_map[cty.0 as usize]?;
        let av = match c {
            DxConst::Int(v) => self.air.const_val(aty, AirConst::Int(*v)),
            DxConst::Float(bits) => {
                if matches!(self.dx_types[cty.0 as usize], DxTypeDef::Half) {
                    self.air.const_val(aty, AirConst::Half(*bits as u16))
                } else {
                    self.air.const_val(aty, AirConst::Float(*bits))
                }
            }
            DxConst::Undef => self.air.c_undef(aty),
            DxConst::Aggregate(_) => {
                super::set_why("const_aggregate");
                return None;
            }
        };
        self.const_cache.insert(ci, av);
        Some(av)
    }

    pub(super) fn val_of(&mut self, v: DxV) -> Option<AirV> {
        match v {
            DxV::Global(gi) => self.global_map[gi as usize],
            DxV::Const(ci) => self.lower_const(ci),
            DxV::Inst(ii) => match self.inst_map[ii as usize].as_ref()? {
                MappedVal::Val(av) => Some(*av),
                _ => None,
            },
            DxV::Func(_) => None,
        }
    }

    pub(super) fn parse_bind_const(&self, v: DxV) -> Option<(u32, u32, u32)> {
        let DxV::Const(ci) = v else { return None };
        let (_, DxConst::Aggregate(elts)) = &self.dx_consts[ci as usize] else { return None };
        if elts.len() < 4 {
            return None;
        }
        let get_i = |e: u32| -> Option<u32> {
            match self.dx_consts[e as usize].1 {
                DxConst::Int(n) => Some(n as u32),
                _ => None,
            }
        };
        Some((get_i(elts[3])?, get_i(elts[0])?, get_i(elts[2])?))
    }

    pub(super) fn parse_res_props(&self, v: DxV) -> Option<(u8, bool, u32)> {
        let DxV::Const(ci) = v else { return None };
        let (_, DxConst::Aggregate(elts)) = &self.dx_consts[ci as usize] else { return None };
        let p0 = match self.dx_consts[*elts.first()? as usize].1 {
            DxConst::Int(n) => n as u32,
            _ => return None,
        };
        let p1 = match elts.get(1).map(|&e| &self.dx_consts[e as usize].1) {
            Some(DxConst::Int(n)) => *n as u32,
            _ => 0,
        };
        Some(((p0 & 0xff) as u8, (p0 & 0x1000) != 0, p1))
    }

    pub(super) fn natural_align_log2(&self, ty: crate::emit::bitcode::Ty) -> u8 {
        match self.dx_types[ty.0 as usize] {
            DxTypeDef::Int(1 | 8) => 0,
            DxTypeDef::Int(16) | DxTypeDef::Half => 1,
            DxTypeDef::Int(64) => 3,
            _ => 2,
        }
    }

    pub(super) fn top_ab_i8(&mut self) -> Option<AirV> {
        if let Some(p) = self.top_ab_i8 {
            return Some(p);
        }
        let arg = self.arg_top_ab?;
        let p = self.air.emit(self.entry_ab, self.i8_p2, AirOp::Cast { op: CastOp::Bitcast, v: arg });
        self.top_ab_i8 = Some(p);
        Some(p)
    }

    pub(super) fn res_heap_i8(&mut self) -> Option<AirV> {
        if let Some(p) = self.res_heap_i8 {
            return Some(p);
        }
        let arg = self.arg_res_heap?;
        let p = self.air.emit(self.entry_ab, self.i8_p2, AirOp::Cast { op: CastOp::Bitcast, v: arg });
        self.res_heap_i8 = Some(p);
        Some(p)
    }

    pub(super) fn tex_heap_i8(&mut self) -> Option<AirV> {
        if let Some(p) = self.tex_heap_i8 {
            return Some(p);
        }
        let base = self.res_heap_i8()?;
        let off = self.air.c_i64(crate::emit::TEX_HEAP_BYTE_OFFSET as i64);
        let p = self.air.emit(
            self.entry_ab,
            self.i8_p2,
            AirOp::Gep { inbounds: true, pointee: self.i8_ty, ptr: base, indices: vec![off] },
        );
        self.tex_heap_i8 = Some(p);
        Some(p)
    }

    pub(super) fn smp_heap_i8(&mut self) -> Option<AirV> {
        if let Some(p) = self.smp_heap_i8 {
            return Some(p);
        }
        let arg = self.arg_smp_heap?;
        let p = self.air.emit(self.entry_ab, self.i8_p2, AirOp::Cast { op: CastOp::Bitcast, v: arg });
        self.smp_heap_i8 = Some(p);
        Some(p)
    }

    pub(super) fn top_ab_cbuf_ptr(&mut self, kind: CbufKind) -> Option<AirV> {
        let idx = kind as usize;
        if let Some(p) = self.top_ab_cbuf[idx] {
            return Some(p);
        }
        let arg = self.arg_top_ab?;
        let pty = match kind {
            CbufKind::I32 => self.i32_p2,
            CbufKind::F32 => self.air.ptr(self.f32_ty, 2),
            CbufKind::I16 => self.i16_p2,
            CbufKind::F16 => self.f16_p2,
        };
        let p = self.air.emit(self.entry_ab, pty, AirOp::Cast { op: CastOp::Bitcast, v: arg });
        self.top_ab_cbuf[idx] = Some(p);
        Some(p)
    }

    /// Returns `(ptr_i8, Option<(size_bytes_u64, ptr_ok_i1)>)`.
    /// `RootBuf` loads are hoisted/deduped in `entry_ab` and host-bounded (`None`).
    /// Heap buffers (`kind: 11 | 12`) are cached in `entry_ab` (constant index) or
    /// `def_ab` (dynamic index) and carry `(sz, ptr != null && sz != 0)` when
    /// `bounds_check` is enabled.
    pub(super) fn resolve_buf_ptr(&mut self, h: Handle) -> Option<(AirV, Option<(AirV, AirV)>)> {
        match h {
            Handle::RootBuf { byte_offset } => {
                if let Some(&ptr) = self.root_buf_cache.get(&byte_offset) {
                    return Some((ptr, None));
                }
                let base_i8 = self.top_ab_i8()?;
                let slot_i8 = if byte_offset == 0 {
                    base_i8
                } else {
                    let off = self.air.c_i64(i64::from(byte_offset));
                    self.air.emit(
                        self.entry_ab,
                        self.i8_p2,
                        AirOp::Gep { inbounds: true, pointee: self.i8_ty, ptr: base_i8, indices: vec![off] },
                    )
                };
                let i8_p1_p2 = self.air.ptr(self.i8_p1, 2);
                let slot_p = self.air.emit(self.entry_ab, i8_p1_p2, AirOp::Cast { op: CastOp::Bitcast, v: slot_i8 });
                let ptr = self.air.emit(self.entry_ab, self.i8_p1, AirOp::Load { ptr: slot_p, align_log2: 3, volatile: false });
                self.root_buf_cache.insert(byte_offset, ptr);
                Some((ptr, None))
            }
            Handle::Heap { def_ab, idx, kind: 11 | 12, .. } => {
                let target_ab = if self.air.const_int(idx).is_some() { self.entry_ab } else { def_ab };
                if let Some(&cached) = self.buf_desc_cache.get(&(target_ab, idx)) {
                    return Some(cached);
                }
                let entry_i8 = self.resolve_res_entry_i8(def_ab, idx, false)?;
                let i8_p1_p2 = self.air.ptr(self.i8_p1, 2);
                let entry_p = self.air.emit(target_ab, i8_p1_p2, AirOp::Cast { op: CastOp::Bitcast, v: entry_i8 });
                let ptr = self.air.emit(target_ab, self.i8_p1, AirOp::Load { ptr: entry_p, align_log2: 3, volatile: false });
                let bounds = if self.bounds_check {
                    let c8 = self.air.c_i64(8);
                    let sz_i8 = self.air.emit(
                        target_ab,
                        self.i8_p2,
                        AirOp::Gep { inbounds: true, pointee: self.i8_ty, ptr: entry_i8, indices: vec![c8] },
                    );
                    let i64_p2 = self.air.ptr(self.i64_ty, 2);
                    let sz_p = self.air.emit(target_ab, i64_p2, AirOp::Cast { op: CastOp::Bitcast, v: sz_i8 });
                    let sz = self.air.emit(target_ab, self.i64_ty, AirOp::Load { ptr: sz_p, align_log2: 3, volatile: false });
                    let z = self.air.c_i64(0);
                    let ptr_u64 = self.air.emit(target_ab, self.i64_ty, AirOp::Cast { op: CastOp::PtrToInt, v: ptr });
                    let ok_ptr = self.air.emit(target_ab, self.i1_ty, AirOp::Cmp { pred: 33, a: ptr_u64, b: z });
                    let ok_sz = self.air.emit(target_ab, self.i1_ty, AirOp::Cmp { pred: 33, a: sz, b: z });
                    let ptr_ok = self.air.emit(target_ab, self.i1_ty, AirOp::Bin { op: BinOp::And, a: ok_ptr, b: ok_sz, fast_math: 0 });
                    Some((sz, ptr_ok))
                } else {
                    None
                };
                self.buf_desc_cache.insert((target_ab, idx), (ptr, bounds));
                Some((ptr, bounds))
            }
            _ => None,
        }
    }

    /// Computes `base64 + delta` (u64 byte offset), folding constant bases and skipping `+ 0`.
    pub(super) fn emit_buf_offset(&mut self, ab: usize, base64: AirV, delta: i64) -> AirV {
        if delta == 0 {
            return base64;
        }
        if let Some(c) = self.air.const_int(base64)
            && let Some(sum) = (c as u64).checked_add(delta as u64)
        {
            return self.air.c_i64(sum as i64);
        }
        let ck = self.air.c_i64(delta);
        self.air.emit(ab, self.i64_ty, AirOp::Bin { op: BinOp::Add, a: base64, b: ck, fast_math: 0 })
    }

    /// Emits `off64 < (off64 + bytes) && (off64 + bytes) <= sz` (u64), folding constant offsets.
    pub(super) fn emit_buf_range_ok(&mut self, ab: usize, off64: AirV, bytes: i64, sz: AirV) -> AirV {
        if let Some(c) = self.air.const_int(off64) {
            return match (c as u64).checked_add(bytes as u64) {
                Some(end_u64) => {
                    let end = self.air.c_i64(end_u64 as i64);
                    self.air.emit(ab, self.i1_ty, AirOp::Cmp { pred: 37, a: end, b: sz }) // ICMP_ULE
                }
                None => self.air.c_i1(false),
            };
        }
        let cb = self.air.c_i64(bytes);
        let end = self.air.emit(ab, self.i64_ty, AirOp::Bin { op: BinOp::Add, a: off64, b: cb, fast_math: 0 });
        let no_wrap = self.air.emit(ab, self.i1_ty, AirOp::Cmp { pred: 36, a: off64, b: end }); // ICMP_ULT
        let in_rng = self.air.emit(ab, self.i1_ty, AirOp::Cmp { pred: 37, a: end, b: sz }); // ICMP_ULE
        self.air.emit(ab, self.i1_ty, AirOp::Bin { op: BinOp::And, a: no_wrap, b: in_rng, fast_math: 0 })
    }

    /// Emits `ptr_ok && off64 < (off64 + bytes) && (off64 + bytes) <= sz` (u64).
    pub(super) fn emit_buf_in_bounds(&mut self, ab: usize, off64: AirV, bytes: i64, sz: AirV, ptr_ok: AirV) -> AirV {
        let range_ok = self.emit_buf_range_ok(ab, off64, bytes, sz);
        if self.air.const_int(range_ok) == Some(0) {
            return range_ok;
        }
        self.air.emit(ab, self.i1_ty, AirOp::Bin { op: BinOp::And, a: ptr_ok, b: range_ok, fast_math: 0 })
    }
}

/// Lowers a post-opt compute `DxModule` into AIR 2.7 LLVM bitcode with
/// explicit per-access heap buffer bounds checks enabled.
/// Returns `None` cleanly whenever an unsupported feature is encountered.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn lower_compute_module(
    dx: &DxModule,
    tg_size: [u32; 3],
    top_ab_slots: &[TopAbSlot],
) -> Option<Vec<u8>> {
    lower_compute_module_opts(dx, tg_size, top_ab_slots, true)
}

/// Lowers a post-opt compute `DxModule` into AIR 2.7 LLVM bitcode.
pub(crate) fn lower_compute_module_opts(
    dx: &DxModule,
    tg_size: [u32; 3],
    top_ab_slots: &[TopAbSlot],
    bounds_check: bool,
) -> Option<Vec<u8>> {
    lower_compute_module_with_meta(dx, tg_size, top_ab_slots, bounds_check).map(|(bc, _)| bc)
}

/// Lowers a post-opt compute `DxModule` into AIR 2.7 LLVM bitcode plus
/// reflection JSON tail fields (`,"state":{"tg_size":[...]},"heaps":<mask>`).
pub(crate) fn lower_compute_module_with_meta(
    dx: &DxModule,
    tg_size: [u32; 3],
    top_ab_slots: &[TopAbSlot],
    bounds_check: bool,
) -> Option<(Vec<u8>, String)> {
    lower_compute_module_with_meta_opts(dx, tg_size, top_ab_slots, bounds_check, false)
}

/// Like [`lower_compute_module_with_meta`], optionally forcing precise math
/// (`fast_math = 0`, matching Vertex/Mesh geometry invariance).
pub(crate) fn lower_compute_module_with_meta_opts(
    dx: &DxModule,
    tg_size: [u32; 3],
    top_ab_slots: &[TopAbSlot],
    bounds_check: bool,
    force_precise_math: bool,
) -> Option<(Vec<u8>, String)> {
    lower_module_impl(dx, tg_size, None, top_ab_slots, bounds_check, force_precise_math)
}

/// Lowers a post-opt graphics `DxModule` (Vertex, Fragment, Mesh) into AIR 2.7
/// LLVM bitcode plus reflection JSON tail fields with explicit bounds checks.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn lower_graphics_module(
    dx: &DxModule,
    spec: &GfxSpec<'_>,
    top_ab_slots: &[TopAbSlot],
) -> Option<(Vec<u8>, String)> {
    lower_graphics_module_opts(dx, spec, top_ab_slots, true)
}

/// Lowers a post-opt graphics `DxModule` (Vertex, Fragment, Mesh) into AIR 2.7
/// LLVM bitcode plus reflection JSON tail fields.
pub(crate) fn lower_graphics_module_opts(
    dx: &DxModule,
    spec: &GfxSpec<'_>,
    top_ab_slots: &[TopAbSlot],
    bounds_check: bool,
) -> Option<(Vec<u8>, String)> {
    lower_module_impl(dx, spec.threads.unwrap_or([1, 1, 1]), Some(spec), top_ab_slots, bounds_check, false)
}

fn lower_module_impl(
    dx: &DxModule,
    tg_size: [u32; 3],
    gfx_spec: Option<&GfxSpec<'_>>,
    top_ab_slots: &[TopAbSlot],
    bounds_check: bool,
    force_precise_math: bool,
) -> Option<(Vec<u8>, String)> {
    let total_threads = if gfx_spec.is_some() {
        gfx_spec.and_then(|s| s.threads).map_or(1, |t| t[0].saturating_mul(t[1]).saturating_mul(t[2]))
    } else {
        let tt = tg_size[0]
            .checked_mul(tg_size[1])?
            .checked_mul(tg_size[2])?;
        if tt == 0 || tt > 1024 {
            return None;
        }
        tt
    };

    let plan = dx.air_plan();
    if plan.layout.is_empty() {
        super::set_why("empty_plan_layout");
        return None;
    }
    let has_uses = dx.air_inst_used(&plan);

    let dx_blocks = dx.air_blocks();
    let dx_insts = dx.air_insts();
    let dx_funcs = dx.air_funcs();
    let dx_consts = dx.air_consts();
    let dx_types = dx.air_types();

    // Pre-scan live instructions for exact system-value and argument-buffer usage.
    let mut usage = StageUsage::default();
    for &dx_bi in &plan.layout {
        for &ii in &dx_blocks[dx_bi].body {
            if !plan.live[ii as usize] {
                continue;
            }
            if let DxOp::Call(fi, args) = &dx_insts[ii as usize].op {
                match dx_funcs[*fi as usize].name.as_str() {
                    "dx.op.threadIdInGroup.i32" => usage.lid = true,
                    "dx.op.groupId.i32" => usage.tg_id = true,
                    "dx.op.threadId.i32" => usage.gid = true,
                    "dx.op.flattenedThreadIdInGroup.i32" => usage.tid_in_tg = true,
                    "dx.op.waveGetLaneIndex" => usage.lane_index = true,
                    "dx.op.createHandleFromBinding" => usage.top_ab = true,
                    "dx.op.createHandleFromHeap" => {
                        let is_smp = args
                            .get(2)
                            .and_then(|&v| match v {
                                DxV::Const(ci) => match dx_consts[ci as usize].1 {
                                    DxConst::Int(n) => Some(n != 0),
                                    _ => None,
                                },
                                _ => None,
                            })
                            .unwrap_or(false);
                        if is_smp {
                            usage.smp_heap = true;
                        } else {
                            usage.res_heap = true;
                        }
                    }
                    n if n.starts_with("dx.op.deriv") => usage.quad = true,
                    "dx.op.atomicBinOp.i64" if gfx_spec.is_some_and(|s| s.stage == StageKind::Fragment && s.hair_order) => {
                        usage.rog_anchor = true;
                    }
                    _ => {}
                }
            }
        }
    }

    let mut root_ptrs: HashMap<(RootKind, u32, u32), u32> = HashMap::new();
    let mut static_samplers_off = None;
    let mut user_data_dwords = 0u32;
    for &slot in top_ab_slots {
        match slot {
            TopAbSlot::RootPtr { kind, space, register, byte_offset } => {
                root_ptrs.insert((kind, space, register), byte_offset);
            }
            TopAbSlot::StaticSamplersTable { byte_offset } => {
                static_samplers_off = Some(byte_offset);
            }
            TopAbSlot::UserData { dwords } => {
                user_data_dwords = dwords;
            }
        }
    }

    let mut air = AirModule::new();
    let void_ty = air.void();
    let i1_ty = air.i1();
    let i8_ty = air.i8();
    let i16_ty = air.i16();
    let i32_ty = air.i32();
    let i64_ty = air.i64();
    let f16_ty = air.half();
    let f32_ty = air.f32();
    let v2i32_ty = air.vec(2, i32_ty);
    let v3i32_ty = air.vec(3, i32_ty);
    let v4i32_ty = air.vec(4, i32_ty);
    let v4i64_ty = air.vec(4, i64_ty);
    let v2f32_ty = air.vec(2, f32_ty);
    let v3f32_ty = air.vec(3, f32_ty);
    let v4f32_ty = air.vec(4, f32_ty);
    let i8_p1 = air.ptr(i8_ty, 1);
    let i8_p2 = air.ptr(i8_ty, 2);
    let i16_p1 = air.ptr(i16_ty, 1);
    let f16_p1 = air.ptr(f16_ty, 1);
    let i32_p0 = air.ptr(i32_ty, 0);
    let i32_p1 = air.ptr(i32_ty, 1);
    let i32_p2 = air.ptr(i32_ty, 2);
    let v4i32_p0 = air.ptr(v4i32_ty, 0);
    let f32_p1 = air.ptr(f32_ty, 1);
    let f16_p2 = air.ptr(f16_ty, 2);
    let i16_p2 = air.ptr(i16_ty, 2);
    let i64_p1 = air.ptr(i64_ty, 1);
    let top_ab_s = air.opaque("struct.top_level_global_ab");
    let top_ab_p = air.ptr(top_ab_s, 2);
    let res_heap_s = air.opaque("struct.res_desc_heap_ab");
    let res_heap_p = air.ptr(res_heap_s, 2);
    let smp_heap_s = air.opaque("struct.smp_desc_heap_ab");
    let smp_heap_p = air.ptr(smp_heap_s, 2);
    let tex2d_s = air.opaque("struct._texture_2d_t");
    let tex2d_p = air.ptr(tex2d_s, 1);
    let tex2d_arr_s = air.opaque("struct._texture_2d_array_t");
    let tex2d_arr_p = air.ptr(tex2d_arr_s, 1);
    let depth2d_s = air.opaque("struct._depth_2d_t");
    let depth2d_p = air.ptr(depth2d_s, 1);
    let depth2d_arr_s = air.opaque("struct._depth_2d_array_t");
    let depth2d_arr_p = air.ptr(depth2d_arr_s, 1);
    let tex3d_s = air.opaque("struct._texture_3d_t");
    let tex3d_p = air.ptr(tex3d_s, 1);
    let texcube_s = air.opaque("struct._texture_cube_t");
    let texcube_p = air.ptr(texcube_s, 1);
    let texcube_arr_s = air.opaque("struct._texture_cube_array_t");
    let texcube_arr_p = air.ptr(texcube_arr_s, 1);
    let tbuf_s = air.opaque("struct._texture_buffer_1d_t");
    let tbuf_p = air.ptr(tbuf_s, 1);
    let sampler_s = air.opaque("struct._sampler_t");
    let sampler_p = air.ptr(sampler_s, 2);
    let read_f32_ret = air.anon_struct(vec![v4f32_ty, i8_ty]);
    let read_i32_ret = air.anon_struct(vec![v4i32_ty, i8_ty]);
    let cmp_f32_ret = air.anon_struct(vec![f32_ty, i8_ty]);
    let rq_s = air.opaque("struct._intersection_query_t");
    let rq_p = air.ptr(rq_s, 0);
    let accel_s = air.opaque("struct._instance_acceleration_structure_t");
    let accel_p1 = air.ptr(accel_s, 1);

    let mut cs_arg_indices: Option<(
        Option<u32>,
        Option<u32>,
        Option<u32>,
        Option<u32>,
        Option<u32>,
        Option<u32>,
        Option<u32>,
        Option<u32>,
    )> = None;
    let (gfx_state, arg_lid, arg_tg_id, arg_gid, arg_tid_in_tg, arg_top_ab, arg_res_heap, arg_smp_heap, arg_lane_index) =
        if let Some(spec) = gfx_spec {
            let Some((_, _, st, lid, tgid, gid, tid, top, res, smp, lane)) =
                graphics::init_graphics(&mut air, dx, spec, &usage, top_ab_p, res_heap_p, smp_heap_p)
            else {
                super::set_why("init_graphics_none");
                return None;
            };
            (Some(st), lid, tgid, gid, tid, top, res, smp, lane)
        } else {
            let mut params = Vec::new();
            let mut push = |ty: AirTy| -> (u32, AirV) {
                let i = params.len() as u32;
                params.push(ty);
                (i, AirV::Arg(i))
            };
            let (lid_i, arg_lid) = if usage.lid { let (i, v) = push(v3i32_ty); (Some(i), Some(v)) } else { (None, None) };
            let (tg_i, arg_tg_id) = if usage.tg_id { let (i, v) = push(v3i32_ty); (Some(i), Some(v)) } else { (None, None) };
            let (gid_i, arg_gid) = if usage.gid { let (i, v) = push(v3i32_ty); (Some(i), Some(v)) } else { (None, None) };
            let (tid_i, arg_tid_in_tg) = if usage.tid_in_tg { let (i, v) = push(i32_ty); (Some(i), Some(v)) } else { (None, None) };
            let (top_i, arg_top_ab) = if usage.top_ab { let (i, v) = push(top_ab_p); (Some(i), Some(v)) } else { (None, None) };
            let (res_i, arg_res_heap) = if usage.res_heap { let (i, v) = push(res_heap_p); (Some(i), Some(v)) } else { (None, None) };
            let (smp_i, arg_smp_heap) = if usage.smp_heap { let (i, v) = push(smp_heap_p); (Some(i), Some(v)) } else { (None, None) };
            let (lane_i, arg_lane_index) = if usage.lane_index { let (i, v) = push(i32_ty); (Some(i), Some(v)) } else { (None, None) };
            air.define_entry("main", params);
            cs_arg_indices = Some((lid_i, tg_i, gid_i, tid_i, top_i, res_i, smp_i, lane_i));
            (None, arg_lid, arg_tg_id, arg_gid, arg_tid_in_tg, arg_top_ab, arg_res_heap, arg_smp_heap, arg_lane_index)
        };

    // Map DXIL types -> AIR types.
    let mut ty_map: Vec<Option<AirTy>> = vec![None; dx_types.len()];
    for (idx, td) in dx_types.iter().enumerate() {
        let mapped = match td {
            DxTypeDef::Void => Some(void_ty),
            DxTypeDef::Int(1) => Some(i1_ty),
            DxTypeDef::Int(8) => Some(i8_ty),
            DxTypeDef::Int(16) => Some(i16_ty),
            DxTypeDef::Int(32) => Some(i32_ty),
            DxTypeDef::Int(64) => Some(i64_ty),
            DxTypeDef::Half => Some(f16_ty),
            DxTypeDef::Float => Some(f32_ty),
            DxTypeDef::Array(n, e) => ty_map.get(e.0 as usize).copied().flatten().map(|et| air.array(*n, et)),
            DxTypeDef::Ptr(p, space) => ty_map.get(p.0 as usize).copied().flatten().map(|pt| air.ptr(pt, *space)),
            DxTypeDef::Struct(_, _) | DxTypeDef::Func(_, _) | DxTypeDef::Int(_) => None,
        };
        ty_map[idx] = mapped;
    }

    // Lower LDS globals (`addrspace(3)`, no init) and constant global lookup tables (`addrspace(2)`).
    let mut global_map: Vec<Option<AirV>> = vec![None; dx.air_globals().len()];
    for (idx, g) in dx.air_globals().iter().enumerate() {
        if g.space == 3 && g.init.is_none() {
            let vty = ty_map[g.ty.0 as usize]?;
            let undef = match air.c_undef(vty) {
                AirV::Const(ci) => ci,
                _ => unreachable!(),
            };
            global_map[idx] = Some(air.add_global(&g.name, vty, 3, Some(undef), true, 2));
        } else if let Some(init_ci) = g.init {
            let vty = ty_map[g.ty.0 as usize]?;
            if let Some(air_init) = lower_const_to_air(&mut air, dx_consts, dx_types, &ty_map, init_ci) {
                global_map[idx] = Some(air.add_const_global(&g.name, vty, 2, air_init, true, 2));
            }
        }
    }

    // Create basic blocks strictly in `plan.layout` order.
    let mut bb_map: Vec<Option<usize>> = vec![None; dx_blocks.len()];
    for &dx_bi in &plan.layout {
        bb_map[dx_bi] = Some(air.add_block());
    }
    let entry_ab = bb_map[plan.layout[0]]?;

    // Omit `contract`/`reassoc` binop flags (`0xf8`) on geometry stages so paired
    // depth-prepass and color-pass position math remains invariant; Fragment/Compute
    // keep full `0xf8`, and `air::opt` keeps `opt_fast_math` across all stages.
    let is_geom_stage = gfx_spec.is_some_and(|s| matches!(s.stage, StageKind::Vertex | StageKind::Mesh));
    let opt_fast_math = if dx.air_fast_math() != 0 { 0xf8 } else { 0 };
    let fast_math = if is_geom_stage || force_precise_math { 0 } else { opt_fast_math };
    air.fast_math = fast_math != 0;
    let mut ctx = LowerCtx {
        air,
        dx_consts,
        dx_types,
        ty_map,
        global_map,
        const_cache: HashMap::new(),
        inst_map: vec![None; dx_insts.len()],
        root_ptrs,
        static_samplers_off,
        user_data_dwords,
        fast_math,
        bounds_check,
        entry_ab,
        cur_dx_bb: 0,
        top_ab_i8: None,
        res_heap_i8: None,
        tex_heap_i8: None,
        smp_heap_i8: None,
        top_ab_cbuf: [None; 4],
        root_buf_cache: HashMap::new(),
        static_tbl_ptr: None,
        static_sampler_cache: HashMap::new(),
        res_entry_cache: HashMap::new(),
        smp_entry_cache: HashMap::new(),
        buf_desc_cache: HashMap::new(),
        tex_desc_cache: HashMap::new(),
        smp_desc_cache: HashMap::new(),
        rtas_desc_cache: HashMap::new(),
        userdata_cache: HashMap::new(),
        void_ty,
        i1_ty,
        i8_ty,
        i16_ty,
        i32_ty,
        i64_ty,
        f16_ty,
        f32_ty,
        v2i32_ty,
        v3i32_ty,
        v4i32_ty,
        v4i64_ty,
        v2f32_ty,
        v3f32_ty,
        v4f32_ty,
        i8_p1,
        i8_p2,
        i16_p1,
        f16_p1,
        i32_p0,
        i32_p1,
        i32_p2,
        v4i32_p0,
        f32_p1,
        f16_p2,
        i16_p2,
        i64_p1,
        tex2d_p,
        tex2d_arr_p,
        depth2d_p,
        depth2d_arr_p,
        tex3d_p,
        texcube_p,
        texcube_arr_p,
        tbuf_p,
        sampler_p,
        read_f32_ret,
        read_i32_ret,
        cmp_f32_ret,
        rq_p,
        accel_p1,
        arg_lid,
        arg_tg_id,
        arg_gid,
        arg_tid_in_tg,
        arg_top_ab,
        arg_res_heap,
        arg_smp_heap,
        arg_lane_index,
        gfx: gfx_state,
    };
    ctx.alloc_gfx_output_slots();

    // Pre-allocate live PHI placeholders in layout order (including `dx.types.Handle` Phis).
    let mut phi_nodes: Vec<(usize, u32, AirV)> = Vec::new();
    let mut handle_phi_nodes: Vec<(usize, u32, AirV)> = Vec::new();
    for &dx_bi in &plan.layout {
        let ab = bb_map[dx_bi]?;
        for &ii in &dx_blocks[dx_bi].phis {
            if !plan.live[ii as usize] {
                continue;
            }
            let inst = &dx_insts[ii as usize];
            if matches!(inst.op, DxOp::Phi(_)) {
                if matches!(&dx_types[inst.ty.0 as usize], DxTypeDef::Struct(Some(n), _) if n == "dx.types.Handle") {
                    let kind_info = classify_handle_phi(
                        ii,
                        dx_insts,
                        dx_funcs,
                        dx_consts,
                        &ctx.root_ptrs,
                    );
                    let Some(info) = kind_info else {
                        super::set_why("handle_phi_unsupported");
                        return None;
                    };
                    match info {
                        HandlePhiKind::Heap { kind, uav, stride } => {
                            let phi = ctx.air.emit(ab, ctx.i32_ty, AirOp::Phi(Vec::new()));
                            ctx.inst_map[ii as usize] = Some(MappedVal::Handle(Handle::Heap { def_ab: ab, idx: phi, kind, uav, stride }));
                            handle_phi_nodes.push((dx_bi, ii, phi));
                        }
                        HandlePhiKind::HeapSampler => {
                            let phi = ctx.air.emit(ab, ctx.i32_ty, AirOp::Phi(Vec::new()));
                            ctx.inst_map[ii as usize] = Some(MappedVal::Handle(Handle::HeapSampler { def_ab: ab, idx: phi }));
                            handle_phi_nodes.push((dx_bi, ii, phi));
                        }
                        HandlePhiKind::StaticSamplerDyn => {
                            let phi = ctx.air.emit(ab, ctx.i32_ty, AirOp::Phi(Vec::new()));
                            ctx.inst_map[ii as usize] = Some(MappedVal::Handle(Handle::StaticSamplerDyn { def_ab: ab, idx: phi }));
                            handle_phi_nodes.push((dx_bi, ii, phi));
                        }
                        HandlePhiKind::Fixed(h) => {
                            ctx.inst_map[ii as usize] = Some(MappedVal::Handle(h));
                        }
                    }
                    continue;
                }
                let Some(aty) = ctx.ty_map[inst.ty.0 as usize] else {
                    super::set_why(format!("phi_ty:{:?}", dx_types[inst.ty.0 as usize]));
                    return None;
                };
                let phi = ctx.air.emit(ab, aty, AirOp::Phi(Vec::new()));
                ctx.inst_map[ii as usize] = Some(MappedVal::Val(phi));
                phi_nodes.push((dx_bi, ii, phi));
            }
        }
    }

    // Track the exiting AIR block for each original layout AIR block
    // (updated on mid-block splits, looked up via `plan.src_pos[pred_bb]`).
    let mut bb_exit: Vec<usize> = (0..ctx.air.blocks.len()).collect();

    // Main instruction lowering pass.
    for &dx_bi in &plan.layout {
        ctx.cur_dx_bb = dx_bi;
        let orig_ab = bb_map[dx_bi]?;
        let mut ab = orig_ab;
        for &ii in &dx_blocks[dx_bi].body {
            if !plan.live[ii as usize] {
                continue;
            }
            let inst = &dx_insts[ii as usize];
            let Some(mapped) = lower_one_inst(&mut ctx, &mut ab, ii, inst, &has_uses, dx_insts, dx_funcs, dx_types) else {
                let why = match &inst.op {
                    DxOp::Call(fi, args) => {
                        let fn_name = dx_funcs.get(*fi as usize).map_or("?", |f| f.name.as_str());
                        let op_num = args.first().and_then(|v| ctx.const_u32(*v)).unwrap_or(9999);
                        format!("inst_call:{fn_name}:{op_num}")
                    }
                    other => format!("inst_op:{other:?}").chars().take(48).collect(),
                };
                super::set_why(why);
                return None;
            };
            ctx.inst_map[ii as usize] = Some(mapped);
        }

                let Some(t) = plan.terms[dx_bi] else {
                    super::set_why("unsupported_terminator");
                    return None;
                };
                let term = match t {
                    DxTerm::Ret => {
                        if let Some(rv) = ctx.build_gfx_ret(ab) {
                            AirTerm::RetVal(rv)
                        } else {
                            AirTerm::Ret
                        }
                    }
                    DxTerm::Br(t) => AirTerm::Br(plan.target_pos[t] as usize),
                    DxTerm::CondBr(c, t, f) => {
                        let Some(cc) = ctx.val_of(c) else {
                            super::set_why("condbr_val_of");
                            return None;
                        };
                        AirTerm::CondBr(cc, plan.target_pos[t] as usize, plan.target_pos[f] as usize)
                    }
                };
        ctx.air.terminate(ab, term);
        bb_exit[orig_ab] = ab;
    }

    // Fill in PHI incoming lists using exiting AIR block IDs (post mid-block splits).
    for (dx_bi, ii, phi) in phi_nodes {
        let DxOp::Phi(incoming) = &dx_insts[ii as usize].op else { continue };
        let mut pairs = Vec::with_capacity(incoming.len());
        for &(v, pred_bb) in incoming.iter().filter(|&&(_, pb)| plan.edge_fast(pb, dx_bi)) {
            let Some(av) = ctx.val_of(v) else {
                super::set_why("phi_val_of");
                return None;
            };
            pairs.push((av, bb_exit[plan.src_pos[pred_bb] as usize]));
        }
        ctx.air.set_phi_incoming(phi, pairs);
    }
    for (dx_bi, ii, phi) in handle_phi_nodes {
        let DxOp::Phi(incoming) = &dx_insts[ii as usize].op else { continue };
        let mut pairs = Vec::with_capacity(incoming.len());
        for &(v, pred_bb) in incoming.iter().filter(|&&(_, pb)| plan.edge_fast(pb, dx_bi)) {
            let Some(h) = ctx.handle_of(v) else {
                super::set_why("handle_phi_incoming_missing");
                return None;
            };
            let av = match h {
                Handle::Heap { idx, .. }
                | Handle::HeapSampler { idx, .. }
                | Handle::StaticSamplerDyn { idx, .. } => idx,
                Handle::StaticSampler { reg } => ctx.air.c_u32(reg),
                _ => {
                    super::set_why("handle_phi_incoming_kind");
                    return None;
                }
            };
            pairs.push((av, bb_exit[plan.src_pos[pred_bb] as usize]));
        }
        ctx.air.set_phi_incoming(phi, pairs);
    }
    ctx.air.finalize_block_order();
    super::opt::optimise(&mut ctx.air, opt_fast_math);

    if let Some(spec) = gfx_spec {
        if ctx.gfx.as_ref().is_some_and(|g| !g.mesh_pending.is_empty()) {
            // Incomplete mesh vertex output write (e.g. partial branch store); fall back safely.
            super::set_why("mesh_incomplete_vout");
            return None;
        }
        let extra_json = ctx.gfx.as_ref().map_or_else(String::new, |g| g.extra_json.clone());
        ctx.finish_gfx_metadata(spec.early_depth);
        return Some((ctx.air.write(), extra_json));
    }

    // Compute kernel argument metadata containing only live system and AB arguments.
    let (lid_i, tg_i, gid_i, tid_i, top_i, res_i, smp_i, lane_i) = cs_arg_indices?;
    let i32_ty = ctx.i32_ty;
    let c0 = ctx.air.c_i32(0);
    let c1 = ctx.air.c_i32(1);
    let c2 = ctx.air.c_i32(2);
    let empty = ctx.air.md_node(vec![]);
    let mk_sys = |air: &mut AirModule, idx: u32, kind: &str, ty_name: &str, name: &str| {
        let c_idx = air.c_u32(idx);
        let v = air.md_val(i32_ty, c_idx);
        let s1 = air.md_str(kind);
        let s2 = air.md_str("air.arg_type_name");
        let s3 = air.md_str(ty_name);
        let s4 = air.md_str("air.arg_name");
        let s5 = air.md_str(name);
        air.md_node(vec![Some(v), Some(s1), Some(s2), Some(s3), Some(s4), Some(s5)])
    };
    let mk_ab = |air: &mut AirModule, idx: u32, loc: AirV, name: &str| {
        let c_idx = air.c_u32(idx);
        let vi = air.md_val(i32_ty, c_idx);
        let vl = air.md_val(i32_ty, loc);
        let v1 = air.md_val(i32_ty, c1);
        let v2 = air.md_val(i32_ty, c2);
        let s_ind = air.md_str("air.indirect_buffer");
        let s_loc = air.md_str("air.location_index");
        let s_rd = air.md_str("air.read");
        let s_as = air.md_str("air.address_space");
        let s_sti = air.md_str("air.struct_type_info");
        let s_atn = air.md_str("air.arg_type_name");
        let s_tn = air.md_str(name);
        let s_an = air.md_str("air.arg_name");
        let s_nm = air.md_str(name);
        air.md_node(vec![
            Some(vi), Some(s_ind), Some(s_loc), Some(vl), Some(v1), Some(s_rd),
            Some(s_as), Some(v2), Some(s_sti), Some(empty), Some(s_atn), Some(s_tn),
            Some(s_an), Some(s_nm),
        ])
    };
    let mut args_md = Vec::new();
    if let Some(i) = lid_i {
        args_md.push(mk_sys(&mut ctx.air, i, "air.thread_position_in_threadgroup", "uint3", "lid"));
    }
    if let Some(i) = tg_i {
        args_md.push(mk_sys(&mut ctx.air, i, "air.threadgroup_position_in_grid", "uint3", "tg_id"));
    }
    if let Some(i) = gid_i {
        args_md.push(mk_sys(&mut ctx.air, i, "air.thread_position_in_grid", "uint3", "gid"));
    }
    if let Some(i) = tid_i {
        args_md.push(mk_sys(&mut ctx.air, i, "air.thread_index_in_threadgroup", "uint", "tid_in_tg"));
    }
    if let Some(i) = top_i {
        args_md.push(mk_ab(&mut ctx.air, i, c2, "struct.top_level_global_ab"));
    }
    if let Some(i) = res_i {
        args_md.push(mk_ab(&mut ctx.air, i, c0, "struct.res_desc_heap_ab"));
    }
    if let Some(i) = smp_i {
        args_md.push(mk_ab(&mut ctx.air, i, c1, "struct.smp_desc_heap_ab"));
    }
    if let Some(i) = lane_i {
        args_md.push(mk_sys(&mut ctx.air, i, "air.thread_index_in_simdgroup", "uint", "lane_index"));
    }

    let extra_json = format!(
        ",\"state\":{{\"tg_size\":[{},{},{}]}},\"heaps\":{}",
        tg_size[0],
        tg_size[1],
        tg_size[2],
        usage.heap_mask()
    );
    ctx.air.finish_kernel_metadata(total_threads, args_md);
    Some((ctx.air.write(), extra_json))
}

pub(super) enum HandlePhiKind {
    Heap { kind: u8, uav: bool, stride: u32 },
    HeapSampler,
    StaticSamplerDyn,
    Fixed(Handle),
}

pub(super) fn classify_handle_phi(
    root_ii: u32,
    dx_insts: &[crate::emit::bitcode::Inst],
    dx_funcs: &[crate::emit::bitcode::Func],
    dx_consts: &[(crate::emit::bitcode::Ty, DxConst)],
    root_ptrs: &HashMap<(super::RootKind, u32, u32), u32>,
) -> Option<HandlePhiKind> {
    use std::collections::HashSet;
    let parse_bind = |v: DxV| -> Option<(u32, u32, u32)> {
        let DxV::Const(ci) = v else { return None };
        let (_, DxConst::Aggregate(elts)) = &dx_consts[ci as usize] else { return None };
        let gi = |e: u32| match dx_consts.get(e as usize)?.1 {
            DxConst::Int(n) => Some(n as u32),
            _ => None,
        };
        Some((gi(*elts.get(3)?)?, gi(*elts.first()?)?, gi(*elts.get(2)?)?))
    };
    let parse_props = |v: DxV| -> Option<(u8, bool, u32)> {
        let DxV::Const(ci) = v else { return None };
        let (_, DxConst::Aggregate(elts)) = &dx_consts[ci as usize] else { return None };
        let p0 = match dx_consts.get(*elts.first()? as usize)?.1 {
            DxConst::Int(n) => n as u32,
            _ => return None,
        };
        let p1 = match elts.get(1).map(|&e| &dx_consts[e as usize].1) {
            Some(DxConst::Int(n)) => *n as u32,
            _ => 0,
        };
        Some(((p0 & 0xff) as u8, (p0 & 0x1000) != 0, p1))
    };
    let const_bool = |v: DxV| -> Option<bool> {
        let DxV::Const(ci) = v else { return None };
        match dx_consts.get(ci as usize)?.1 {
            DxConst::Int(n) => Some(n != 0),
            _ => None,
        }
    };
    let mut visited = HashSet::new();
    let mut work = vec![root_ii];
    let mut heap_props: Option<(u8, bool, u32)> = None;
    let mut saw_heap = false;
    let mut saw_heap_smp = false;
    let mut static_smp: Option<Option<u32>> = None; // None=unseen, Some(Some(r))=single, Some(None)=mixed
    let mut fixed: Option<Handle> = None;
    while let Some(ii) = work.pop() {
        if !visited.insert(ii) {
            continue;
        }
        match &dx_insts.get(ii as usize)?.op {
            DxOp::Phi(inc) => {
                for &(v, _) in inc {
                    let DxV::Inst(pi) = v else { return None };
                    work.push(pi);
                }
            }
            DxOp::Call(fi, args) => {
                let fname = dx_funcs.get(*fi as usize)?.name.as_str();
                match fname {
                    "dx.op.annotateHandle" => {
                        let props = parse_props(*args.get(2)?)?;
                        if let Some(prev) = heap_props {
                            if prev != props {
                                return None;
                            }
                        } else {
                            heap_props = Some(props);
                        }
                        let DxV::Inst(src) = *args.get(1)? else { return None };
                        work.push(src);
                    }
                    "dx.op.createHandleFromHeap" => {
                        let is_smp = const_bool(*args.get(2)?)?;
                        if is_smp {
                            saw_heap_smp = true;
                        } else {
                            saw_heap = true;
                        }
                    }
                    "dx.op.createHandleFromBinding" => {
                        let (class, lower, space) = parse_bind(*args.get(1)?)?;
                        match class {
                            3 => {
                                static_smp = Some(match static_smp {
                                    None => Some(lower),
                                    Some(Some(r)) if r == lower => Some(r),
                                    _ => None,
                                });
                            }
                            2 if space == 0 && lower == 0 => {
                                if let Some(prev) = fixed {
                                    if !matches!(prev, Handle::UserData) {
                                        return None;
                                    }
                                } else {
                                    fixed = Some(Handle::UserData);
                                }
                            }
                            0 | 1 | 2 => {
                                let rk = match class {
                                    0 => super::RootKind::Srv,
                                    1 => super::RootKind::Uav,
                                    _ => super::RootKind::Cbv,
                                };
                                let bo = *root_ptrs.get(&(rk, space, lower))?;
                                if let Some(prev) = fixed {
                                    if !matches!(prev, Handle::RootBuf { byte_offset } if byte_offset == bo) {
                                        return None;
                                    }
                                } else {
                                    fixed = Some(Handle::RootBuf { byte_offset: bo });
                                }
                            }
                            _ => return None,
                        }
                    }
                    _ => return None,
                }
            }
            _ => return None,
        }
    }
    let kinds = u32::from(saw_heap) + u32::from(saw_heap_smp) + u32::from(static_smp.is_some()) + u32::from(fixed.is_some());
    if kinds != 1 {
        return None;
    }
    if saw_heap {
        let (kind, uav, stride) = heap_props.unwrap_or((0, false, 0));
        Some(HandlePhiKind::Heap { kind, uav, stride })
    } else if saw_heap_smp {
        Some(HandlePhiKind::HeapSampler)
    } else if let Some(st) = static_smp {
        match st {
            Some(reg) => Some(HandlePhiKind::Fixed(Handle::StaticSampler { reg })),
            None => Some(HandlePhiKind::StaticSamplerDyn),
        }
    } else {
        fixed.map(HandlePhiKind::Fixed)
    }
}

/// Whether a float operation on `a` and `b` may take fast flags: not beside
/// a constant that is infinite or no number. Programs multiply by infinity
/// for a hard limit (saturated: 1 above zero, else 0), and Metal's compiler
/// takes a fast operation with infinity as undefined, so the limit is lost.
fn fast_flags_ok(
    dx_consts: &[(crate::emit::bitcode::Ty, DxConst)],
    dx_types: &[DxTypeDef],
    ty: crate::emit::bitcode::Ty,
    a: DxV,
    b: DxV,
) -> bool {
    let endless = |v: DxV| match v {
        DxV::Const(ci) => match dx_consts[ci as usize].1 {
            DxConst::Float(bits) => {
                if matches!(dx_types[ty.0 as usize], DxTypeDef::Half) {
                    bits as u16 & 0x7C00 == 0x7C00
                } else {
                    bits & 0x7F80_0000 == 0x7F80_0000
                }
            }
            _ => false,
        },
        _ => false,
    };
    !endless(a) && !endless(b)
}

/// Recursively lowers a DXIL constant (including `Aggregate` lookup tables) into `air`.
pub(super) fn lower_const_to_air(
    air: &mut AirModule,
    dx_consts: &[(crate::emit::bitcode::Ty, DxConst)],
    dx_types: &[DxTypeDef],
    ty_map: &[Option<AirTy>],
    ci: u32,
) -> Option<u32> {
    let (cty, c) = &dx_consts[ci as usize];
    let aty = ty_map.get(cty.0 as usize).copied().flatten()?;
    let av = match c {
        DxConst::Int(v) => air.const_val(aty, AirConst::Int(*v)),
        DxConst::Float(bits) => {
            if matches!(dx_types[cty.0 as usize], DxTypeDef::Half) {
                air.const_val(aty, AirConst::Half(*bits as u16))
            } else {
                air.const_val(aty, AirConst::Float(*bits))
            }
        }
        DxConst::Undef => air.c_undef(aty),
        DxConst::Aggregate(elts) => {
            let mut air_elts = Vec::with_capacity(elts.len());
            for &e in elts {
                air_elts.push(lower_const_to_air(air, dx_consts, dx_types, ty_map, e)?);
            }
            air.c_agg(aty, &air_elts)
        }
    };
    match av {
        AirV::Const(idx) => Some(idx),
        _ => None,
    }
}

/// Lowers one DXIL instruction into AIR ops inside `ctx` / `ab`.
pub(super) fn lower_one_inst(
    ctx: &mut LowerCtx<'_>,
    ab_ref: &mut usize,
    ii: u32,
    inst: &crate::emit::bitcode::Inst,
    has_uses: &[bool],
    dx_insts: &[crate::emit::bitcode::Inst],
    dx_funcs: &[crate::emit::bitcode::Func],
    dx_types: &[DxTypeDef],
) -> Option<MappedVal> {
    let mut ab = *ab_ref;
    let mapped = match &inst.op {
                DxOp::Bin(op, a, b_) => {
                    let aty = ctx.ty_map[inst.ty.0 as usize]?;
                    let aa = ctx.val_of(*a)?;
                    let bb = ctx.val_of(*b_)?;
                    let aop = match op {
                        Bin::Add => BinOp::Add,
                        Bin::Sub => BinOp::Sub,
                        Bin::Mul => BinOp::Mul,
                        Bin::UDiv => BinOp::UDiv,
                        Bin::SDiv => BinOp::SDiv,
                        Bin::URem => BinOp::URem,
                        Bin::Shl => BinOp::Shl,
                        Bin::LShr => BinOp::LShr,
                        Bin::AShr => BinOp::AShr,
                        Bin::And => BinOp::And,
                        Bin::Or => BinOp::Or,
                        Bin::Xor => BinOp::Xor,
                    };
                    let fm = if matches!(dx_types[inst.ty.0 as usize], DxTypeDef::Float | DxTypeDef::Half)
                        && fast_flags_ok(ctx.dx_consts, ctx.dx_types, inst.ty, *a, *b_)
                    {
                        ctx.fast_math
                    } else {
                        0
                    };
                    MappedVal::Val(ctx.air.emit(ab, aty, AirOp::Bin { op: aop, a: aa, b: bb, fast_math: fm }))
                }
                DxOp::Cast(op @ (Cast::FpToSi | Cast::FpToUi), v) => {
                    let aty = ctx.ty_map[inst.ty.0 as usize]?;
                    let av = ctx.val_of(*v)?;
                    MappedVal::Val(ctx.lower_float_to_int(ab, av, aty, matches!(op, Cast::FpToUi)))
                }
                DxOp::Cast(op, v) => {
                    let aty = ctx.ty_map[inst.ty.0 as usize]?;
                    let av = ctx.val_of(*v)?;
                    let aop = match op {
                        Cast::Trunc => CastOp::Trunc,
                        Cast::ZExt => CastOp::ZExt,
                        Cast::SExt => CastOp::SExt,
                        Cast::UiToFp => CastOp::UiToFp,
                        Cast::SiToFp => CastOp::SiToFp,
                        Cast::FpTrunc => CastOp::FpTrunc,
                        Cast::FpExt => CastOp::FpExt,
                        Cast::Bitcast => CastOp::Bitcast,
                        Cast::FpToSi | Cast::FpToUi => unreachable!("lowered above"),
                    };
                    MappedVal::Val(ctx.air.emit(ab, aty, AirOp::Cast { op: aop, v: av }))
                }
                DxOp::Cmp(pred, a, b_) => {
                    let aa = ctx.val_of(*a)?;
                    let bb = ctx.val_of(*b_)?;
                    MappedVal::Val(ctx.air.emit(ab, ctx.i1_ty, AirOp::Cmp { pred: *pred, a: aa, b: bb }))
                }
                DxOp::Select(c, t, f) => {
                    let aty = ctx.ty_map[inst.ty.0 as usize]?;
                    let cc = ctx.val_of(*c)?;
                    let tt = ctx.val_of(*t)?;
                    let ff = ctx.val_of(*f)?;
                    MappedVal::Val(ctx.air.emit(ab, aty, AirOp::Select { cond: cc, t: tt, f: ff }))
                }
                DxOp::Extract(agg, idx) => match *agg {
                    DxV::Inst(ai) => {
                        let mapped_agg = ctx.inst_map[ai as usize].clone()?;
                        match mapped_agg {
                            MappedVal::Fields(fields) => MappedVal::Val(*fields.get(*idx as usize)?),
                            MappedVal::CbufRow { handle, row_const, row_val, kind } => {
                                let (ety, elem_bytes, align, step) = match kind {
                                    CbufKind::I32 => (ctx.i32_ty, 4u64, 2u8, 4u32),
                                    CbufKind::F32 => (ctx.f32_ty, 4u64, 2u8, 4u32),
                                    CbufKind::I16 => (ctx.i16_ty, 2u64, 1u8, 8u32),
                                    CbufKind::F16 => (ctx.f16_ty, 2u64, 1u8, 8u32),
                                };
                                if *idx >= step {
                                    super::set_why(format!("cbuf_extract_idx:{idx}"));
                                    return None;
                                }
                                let val = match handle {
                                    Handle::UserData => {
                                        let pty = match kind {
                                            CbufKind::I32 => ctx.i32_p2,
                                            CbufKind::F32 => ctx.air.ptr(ctx.f32_ty, 2),
                                            CbufKind::I16 => ctx.i16_p2,
                                            CbufKind::F16 => ctx.f16_p2,
                                        };
                                        let base_p = ctx.top_ab_cbuf_ptr(kind)?;
                                        if let Some(r) = row_const {
                                            let el_idx = r.checked_mul(step)?.checked_add(*idx)?;
                                            let byte_end = (u64::from(el_idx) + 1) * elem_bytes;
                                            let in_ud = byte_end <= u64::from(ctx.user_data_dwords) * 4;
                                            if in_ud && let Some(&v) = ctx.userdata_cache.get(&(kind, el_idx)) {
                                                v
                                            } else {
                                                let target_ab = if in_ud { ctx.entry_ab } else { ab };
                                                let ptr = if el_idx == 0 {
                                                    base_p
                                                } else {
                                                    let off = ctx.air.c_i64(i64::from(el_idx));
                                                    ctx.air.emit(
                                                        target_ab,
                                                        pty,
                                                        AirOp::Gep { inbounds: true, pointee: ety, ptr: base_p, indices: vec![off] },
                                                    )
                                                };
                                                let loaded = ctx.air.emit(
                                                    target_ab,
                                                    ety,
                                                    AirOp::Load { ptr, align_log2: align, volatile: false },
                                                );
                                                if in_ud {
                                                    ctx.userdata_cache.insert((kind, el_idx), loaded);
                                                }
                                                loaded
                                            }
                                        } else {
                                            let c_step = ctx.air.c_i32(step as i32);
                                            let el_base = ctx.air.emit(ab, ctx.i32_ty, AirOp::Bin { op: BinOp::Mul, a: row_val, b: c_step, fast_math: 0 });
                                            let el = if *idx == 0 {
                                                el_base
                                            } else {
                                                let ck = ctx.air.c_i32(*idx as i32);
                                                ctx.air.emit(ab, ctx.i32_ty, AirOp::Bin { op: BinOp::Add, a: el_base, b: ck, fast_math: 0 })
                                            };
                                            let el64 = ctx.air.emit(ab, ctx.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: el });
                                            let gep = ctx.air.emit(ab, pty, AirOp::Gep { inbounds: false, pointee: ety, ptr: base_p, indices: vec![el64] });
                                            ctx.air.emit(ab, ety, AirOp::Load { ptr: gep, align_log2: align, volatile: false })
                                        }
                                    }
                                    Handle::RootBuf { .. } => {
                                        let (ptr_b, _) = ctx.resolve_buf_ptr(handle)?;
                                        let pty = match kind {
                                            CbufKind::I32 => ctx.i32_p1,
                                            CbufKind::F32 => ctx.f32_p1,
                                            CbufKind::I16 => ctx.i16_p1,
                                            CbufKind::F16 => ctx.f16_p1,
                                        };
                                        let byte_off = if let Some(r) = row_const {
                                            let b = i64::from(r) * 16 + i64::from(*idx) * (elem_bytes as i64);
                                            ctx.air.c_i64(b)
                                        } else {
                                            let c16 = ctx.air.c_i32(16);
                                            let rb = ctx.air.emit(ab, ctx.i32_ty, AirOp::Bin { op: BinOp::Mul, a: row_val, b: c16, fast_math: 0 });
                                            let rb64 = ctx.air.emit(ab, ctx.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: rb });
                                            if *idx == 0 {
                                                rb64
                                            } else {
                                                let ek = ctx.air.c_i64(i64::from(*idx) * (elem_bytes as i64));
                                                ctx.air.emit(ab, ctx.i64_ty, AirOp::Bin { op: BinOp::Add, a: rb64, b: ek, fast_math: 0 })
                                            }
                                        };
                                        let p_i8 = if ctx.air.const_int(byte_off) == Some(0) {
                                            ptr_b
                                        } else {
                                            ctx.air.emit(ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![byte_off] })
                                        };
                                        let p_el = ctx.air.emit(ab, pty, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                        ctx.air.emit(ab, ety, AirOp::Load { ptr: p_el, align_log2: align, volatile: false })
                                    }
                                    _ => {
                                        super::set_why("cbuf_extract_handle");
                                        return None;
                                    }
                                };
                                MappedVal::Val(val)
                            }
                            MappedVal::Val(av) => {
                                let aty = ctx.ty_map[inst.ty.0 as usize]?;
                                MappedVal::Val(ctx.air.emit(ab, aty, AirOp::ExtractValue { agg: av, idx: *idx }))
                            }
                            MappedVal::Handle(_) | MappedVal::RayQuery { .. } | MappedVal::RayHit { .. } => {
                                super::set_why("extract_non_value");
                                return None;
                            }
                        }
                    }
                    _ => {
                        super::set_why("extract_non_inst");
                        return None;
                    }
                },
                DxOp::Gep(pointee, ptr, idxs) => {
                    let pty = ctx.ty_map[pointee.0 as usize]?;
                    let ap = ctx.val_of(*ptr)?;
                    let base_space = ctx.air.ptr_space(ap).unwrap_or(0);
                    let aty = match ctx.dx_types[inst.ty.0 as usize] {
                        DxTypeDef::Ptr(el, s) if s != base_space => {
                            ctx.air.ptr(ctx.ty_map[el.0 as usize]?, base_space)
                        }
                        _ => ctx.ty_map[inst.ty.0 as usize]?,
                    };
                    let mut aidxs = Vec::with_capacity(idxs.len());
                    for &ix in idxs {
                        aidxs.push(ctx.val_of(ix)?);
                    }
                    MappedVal::Val(ctx.air.emit(ab, aty, AirOp::Gep { inbounds: false, pointee: pty, ptr: ap, indices: aidxs }))
                }
                DxOp::Load(ptr) => {
                    let aty = ctx.ty_map[inst.ty.0 as usize]?;
                    let ap = ctx.val_of(*ptr)?;
                    let align = ctx.natural_align_log2(inst.ty);
                    MappedVal::Val(ctx.air.emit(ab, aty, AirOp::Load { ptr: ap, align_log2: align, volatile: false }))
                }
                DxOp::Store(ptr, v) => {
                    let ap = ctx.val_of(*ptr)?;
                    let av = ctx.val_of(*v)?;
                    let align = match *v {
                        DxV::Inst(vi) => ctx.natural_align_log2(dx_insts[vi as usize].ty),
                        DxV::Const(ci) => ctx.natural_align_log2(ctx.dx_consts[ci as usize].0),
                        _ => 2,
                    };
                    MappedVal::Val(ctx.air.emit(ab, ctx.void_ty, AirOp::Store { ptr: ap, val: av, align_log2: align, volatile: false }))
                }
                DxOp::AtomicRmw(rmw, ptr, v) => {
                    let aty = ctx.ty_map[inst.ty.0 as usize]?;
                    let ap = ctx.val_of(*ptr)?;
                    let av = ctx.val_of(*v)?;
                    let aop = match rmw {
                        Rmw::Xchg => RmwOp::Xchg,
                        Rmw::Add => RmwOp::Add,
                        Rmw::Sub => RmwOp::Sub,
                        Rmw::And => RmwOp::And,
                        Rmw::Or => RmwOp::Or,
                        Rmw::Xor => RmwOp::Xor,
                        Rmw::Max => RmwOp::Max,
                        Rmw::Min => RmwOp::Min,
                        Rmw::UMax => RmwOp::UMax,
                        Rmw::UMin => RmwOp::UMin,
                    };
                    MappedVal::Val(ctx.air.emit(
                        ab,
                        aty,
                        AirOp::AtomicRmw { op: aop, ptr: ap, val: av, ordering: 6, scope: 1 },
                    ))
                }
                DxOp::CmpXchg(ptr, cmp, new) => {
                    let aty = ctx.air.anon_struct(vec![ctx.i32_ty, ctx.i1_ty]);
                    let ap = ctx.val_of(*ptr)?;
                    let ac = ctx.val_of(*cmp)?;
                    let an = ctx.val_of(*new)?;
                    MappedVal::Val(ctx.air.emit(
                        ab,
                        aty,
                        AirOp::CmpXchg { ptr: ap, cmp: ac, new: an, succ_order: 6, fail_order: 6, scope: 1 },
                    ))
                }
                DxOp::Call(fi, args) => {
                    let fname = dx_funcs[*fi as usize].name.as_str();
                    let opcode = ctx.const_u32(*args.first()?)?;
                    if let Some(res) = ctx.lower_wave_op(ab, fname, opcode, args) {
                        res
                    } else if let Some(res) = ctx.lower_gfx_op(&mut ab, fname, opcode, args) {
                        res
                    } else if let Some(res) = ctx.lower_rt_op(&mut ab, fname, opcode, args) {
                        res
                    } else {
                        match (fname, opcode) {
                            ("dx.op.createHandleFromBinding", 217) => {
                                let (kind, reg, space) = ctx.parse_bind_const(*args.get(1)?)?;
                                let idx_v = ctx.const_u32(*args.get(2)?)?;
                                if idx_v != reg && idx_v != 0 {
                                    super::set_why(format!("bind_idx_mismatch:kind={kind}:reg={reg}:idx={idx_v}"));
                                    return None;
                                }
                                if kind == 3 && space == crate::emit::SAMPLER_SPACE {
                                    MappedVal::Handle(Handle::StaticSampler { reg })
                                } else {
                                    let rk = match kind {
                                        0 => RootKind::Srv,
                                        1 => RootKind::Uav,
                                        2 => RootKind::Cbv,
                                        _ => {
                                            super::set_why(format!("bind_kind:{kind}:space={space}:reg={reg}"));
                                            return None;
                                        }
                                    };
                                    if rk == RootKind::Cbv && space == 0 && reg == 0 {
                                        MappedVal::Handle(Handle::UserData)
                                    } else if let Some(&byte_offset) = ctx.root_ptrs.get(&(rk, space, reg)) {
                                        MappedVal::Handle(Handle::RootBuf { byte_offset })
                                    } else {
                                        super::set_why(format!("bind_missing:{rk:?}:space={space}:reg={reg}"));
                                        return None;
                                    }
                                }
                            }
                            ("dx.op.createHandleFromHeap", 218) => {
                                let is_sampler = ctx.const_u32(*args.get(2)?)? != 0;
                                let idx = ctx.val_of(*args.get(1)?)?;
                                if is_sampler {
                                    MappedVal::Handle(Handle::HeapSampler { def_ab: ab, idx })
                                } else {
                                    MappedVal::Handle(Handle::Heap { def_ab: ab, idx, kind: 0, uav: false, stride: 0 })
                                }
                            }
                            ("dx.op.annotateHandle", 216) => {
                                let mut h = ctx.handle_of(*args.get(1)?)?;
                                if let Handle::Heap { ref mut kind, ref mut uav, ref mut stride, .. } = h {
                                    let (k, u, s) = ctx.parse_res_props(*args.get(2)?)?;
                                    *kind = k;
                                    *uav = u;
                                    *stride = s;
                                }
                                MappedVal::Handle(h)
                            }
                            ("dx.op.threadIdInGroup.i32", 95) => {
                                if ctx.gfx.as_ref().is_some_and(|g| g.stage != super::metallib::StageKind::Mesh) {
                                    return None;
                                }
                                let comp = ctx.val_of(*args.get(1)?)?;
                                MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::ExtractElement { vec: ctx.arg_lid?, idx: comp }))
                            }
                            ("dx.op.groupId.i32", 94) => {
                                if ctx.gfx.as_ref().is_some_and(|g| g.stage != super::metallib::StageKind::Mesh) {
                                    return None;
                                }
                                let comp = ctx.val_of(*args.get(1)?)?;
                                MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::ExtractElement { vec: ctx.arg_tg_id?, idx: comp }))
                            }
                            ("dx.op.threadId.i32", 93) => {
                                if ctx.gfx.as_ref().is_some_and(|g| g.stage != super::metallib::StageKind::Mesh) {
                                    return None;
                                }
                                let comp_i = ctx.const_u32(*args.get(1)?)? as usize;
                                if comp_i >= 3 {
                                    return None;
                                }
                                let comp = ctx.air.c_i32(comp_i as i32);
                                MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::ExtractElement { vec: ctx.arg_gid?, idx: comp }))
                            }
                            ("dx.op.flattenedThreadIdInGroup.i32", 96) => {
                                if ctx.gfx.as_ref().is_some_and(|g| g.stage != super::metallib::StageKind::Mesh) {
                                    return None;
                                }
                                MappedVal::Val(ctx.arg_tid_in_tg?)
                            }
                            (n, 59) if n.starts_with("dx.op.cbufferLoadLegacy.") => {
                                let Some(h) = ctx.handle_of(*args.get(1)?) else {
                                    super::set_why("cbuf_no_handle");
                                    return None;
                                };
                                if !matches!(h, Handle::UserData | Handle::RootBuf { .. }) {
                                    super::set_why(format!("cbuf_handle:{h:?}"));
                                    return None;
                                }
                                let kind = match n {
                                    "dx.op.cbufferLoadLegacy.i32" => CbufKind::I32,
                                    "dx.op.cbufferLoadLegacy.f32" => CbufKind::F32,
                                    "dx.op.cbufferLoadLegacy.i16" => CbufKind::I16,
                                    "dx.op.cbufferLoadLegacy.f16" => CbufKind::F16,
                                    _ => {
                                        super::set_why(format!("cbuf_ty:{n}"));
                                        return None;
                                    }
                                };
                                let row_const = ctx.const_u32(*args.get(2)?);
                                let row_val = ctx.val_of(*args.get(2)?)?;
                                MappedVal::CbufRow { handle: h, row_const, row_val, kind }
                            }
                            (n, 139) if n.starts_with("dx.op.rawBufferLoad.") => {
                                let h = ctx.handle_of(*args.get(1)?)?;
                                if !matches!(h, Handle::RootBuf { .. } | Handle::Heap { kind: 11 | 12, .. }) {
                                    super::set_why(format!("rawbuf_load_handle:{h:?}"));
                                    return None;
                                }
                                let (elem_ty, elem_p1, elem_bytes, elem_align) = match n {
                                    "dx.op.rawBufferLoad.i32" => (ctx.i32_ty, ctx.i32_p1, 4i64, 2u8),
                                    "dx.op.rawBufferLoad.f32" => (ctx.f32_ty, ctx.f32_p1, 4i64, 2u8),
                                    "dx.op.rawBufferLoad.i16" => (ctx.i16_ty, ctx.i16_p1, 2i64, 1u8),
                                    "dx.op.rawBufferLoad.f16" => (ctx.f16_ty, ctx.f16_p1, 2i64, 1u8),
                                    "dx.op.rawBufferLoad.i64" => (ctx.i64_ty, ctx.i64_p1, 8i64, 3u8),
                                    _ => {
                                        super::set_why(format!("rawbuf_load_ty:{n}"));
                                        return None;
                                    }
                                };
                                let dxil_al = args.get(5).and_then(|&v| ctx.const_u32(v)).filter(|&a| a.is_power_of_two());
                                let base_al = dxil_al.map_or(elem_align, |a| a.trailing_zeros().min(4) as u8);
                                let idx64 = match ctx.const_u32(*args.get(2)?) {
                                    Some(c) => ctx.air.c_i64(i64::from(c)),
                                    None => {
                                        let idx = ctx.val_of(*args.get(2)?)?;
                                        ctx.air.emit(ab, ctx.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: idx })
                                    }
                                };
                                let base64 = if ctx.is_undef(*args.get(3)?) {
                                    idx64
                                } else if let Handle::Heap { kind: 12, stride, .. } = h
                                    && stride > 0
                                {
                                    if let (Some(idx_c), Some(eo_c)) = (ctx.const_u32(*args.get(2)?), ctx.const_u32(*args.get(3)?)) {
                                        ctx.air.c_i64((u64::from(idx_c) * u64::from(stride) + u64::from(eo_c)) as i64)
                                    } else {
                                        let eo64 = match ctx.const_u32(*args.get(3)?) {
                                            Some(c) => ctx.air.c_i64(i64::from(c)),
                                            None => {
                                                let eo = ctx.val_of(*args.get(3)?)?;
                                                ctx.air.emit(ab, ctx.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: eo })
                                            }
                                        };
                                        let st64 = ctx.air.c_i64(i64::from(stride));
                                        let mul = ctx.air.emit(ab, ctx.i64_ty, AirOp::Bin { op: BinOp::Mul, a: idx64, b: st64, fast_math: 0 });
                                        ctx.air.emit(ab, ctx.i64_ty, AirOp::Bin { op: BinOp::Add, a: mul, b: eo64, fast_math: 0 })
                                    }
                                } else {
                                    super::set_why(format!("rawbuf_load_eo:{h:?}"));
                                    return None;
                                };
                                let mask = ctx.const_u32(*args.get(4)?)? as u8;
                                let (ptr_b, buf_bounds) = ctx.resolve_buf_ptr(h)?;
                                let mut fields = Vec::with_capacity(5);
                                if let Some((sz, ptr_ok)) = buf_bounds {
                                    // Emit a single CondBr diamond per rawBufferLoad; higher active lanes
                                    // clamp OOB offsets back to the proven-valid first_off and select zero.
                                    if let Some(first_k) = (0..4usize).find(|&k| (mask & (1 << k)) != 0) {
                                        let first_off = ctx.emit_buf_offset(ab, base64, (first_k as i64) * elem_bytes);
                                        let first_al = if first_k == 0 {
                                            base_al
                                        } else {
                                            base_al.min(((first_k as u32) * (elem_bytes as u32)).trailing_zeros() as u8)
                                        };
                                        let cond = ctx.emit_buf_in_bounds(ab, first_off, elem_bytes, sz, ptr_ok);
                                        let ok_ab = ctx.air.add_block_after(ab);
                                        let cont_ab = ctx.air.add_block_after(ab);
                                        ctx.air.terminate(ab, AirTerm::CondBr(cond, ok_ab, cont_ab));
                                        let zero = match n {
                                            "dx.op.rawBufferLoad.f32" => ctx.air.c_f32(0),
                                            "dx.op.rawBufferLoad.f16" => ctx.air.c_f16(0),
                                            "dx.op.rawBufferLoad.i64" => ctx.air.c_i64(0),
                                            "dx.op.rawBufferLoad.i16" => ctx.air.c_i16(0),
                                            _ => ctx.air.c_i32(0),
                                        };
                                        let mut ok_vals: [Option<AirV>; 4] = [None; 4];
                                        for k in 0..4usize {
                                            if (mask & (1 << k)) == 0 {
                                                continue;
                                            }
                                            if k == first_k {
                                                let p_i8 = if ctx.air.const_int(first_off) == Some(0) {
                                                    ptr_b
                                                } else {
                                                    ctx.air.emit(ok_ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![first_off] })
                                                };
                                                let p_el = ctx.air.emit(ok_ab, elem_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                                let loaded = ctx.air.emit(ok_ab, elem_ty, AirOp::Load { ptr: p_el, align_log2: first_al, volatile: false });
                                                ok_vals[k] = Some(loaded);
                                            } else {
                                                let off_k = ctx.emit_buf_offset(ok_ab, base64, (k as i64) * elem_bytes);
                                                let lane_al = base_al
                                                    .min(((k as u32) * (elem_bytes as u32)).trailing_zeros() as u8)
                                                    .min(first_al);
                                                let ok_k = ctx.emit_buf_range_ok(ok_ab, off_k, elem_bytes, sz);
                                                let val = if ctx.air.const_int(ok_k) == Some(0) {
                                                    zero
                                                } else {
                                                    let safe_off_k = ctx.air.emit(ok_ab, ctx.i64_ty, AirOp::Select { cond: ok_k, t: off_k, f: first_off });
                                                    let p_i8 = ctx.air.emit(ok_ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![safe_off_k] });
                                                    let p_el = ctx.air.emit(ok_ab, elem_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                                    let loaded = ctx.air.emit(ok_ab, elem_ty, AirOp::Load { ptr: p_el, align_log2: lane_al, volatile: false });
                                                    ctx.air.emit(ok_ab, elem_ty, AirOp::Select { cond: ok_k, t: loaded, f: zero })
                                                };
                                                ok_vals[k] = Some(val);
                                            }
                                        }
                                        ctx.air.terminate(ok_ab, AirTerm::Br(cont_ab));
                                        for slot in ok_vals {
                                            if let Some(val) = slot {
                                                let phi = ctx.air.emit(cont_ab, elem_ty, AirOp::Phi(vec![(val, ok_ab), (zero, ab)]));
                                                fields.push(phi);
                                            } else {
                                                fields.push(ctx.air.c_undef(elem_ty));
                                            }
                                        }
                                        ab = cont_ab;
                                    } else {
                                        for _ in 0..4usize {
                                            fields.push(ctx.air.c_undef(elem_ty));
                                        }
                                    }
                                } else if let Some((start, count)) = contiguous_mask_run(mask)
                                    && (count as i64) * elem_bytes <= 16
                                {
                                    let vec_ty = ctx.air.vec(count as u32, elem_ty);
                                    let vec_p1 = ctx.air.ptr(vec_ty, 1);
                                    let off = ctx.emit_buf_offset(ab, base64, (start as i64) * elem_bytes);
                                    let vec_al = if start == 0 {
                                        base_al
                                    } else {
                                        base_al.min(((start as u32) * (elem_bytes as u32)).trailing_zeros() as u8)
                                    };
                                    let p_i8 = if ctx.air.const_int(off) == Some(0) {
                                        ptr_b
                                    } else {
                                        ctx.air.emit(ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off] })
                                    };
                                    let p_vec = ctx.air.emit(ab, vec_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                    let loaded_vec = ctx.air.emit(ab, vec_ty, AirOp::Load { ptr: p_vec, align_log2: vec_al, volatile: false });
                                    for k in 0..4usize {
                                        if k >= start && k < start + count {
                                            let lane = ctx.air.c_i32((k - start) as i32);
                                            fields.push(ctx.air.emit(ab, elem_ty, AirOp::ExtractElement { vec: loaded_vec, idx: lane }));
                                        } else {
                                            fields.push(ctx.air.c_undef(elem_ty));
                                        }
                                    }
                                } else {
                                    for k in 0..4usize {
                                        if (mask & (1 << k)) == 0 {
                                            fields.push(ctx.air.c_undef(elem_ty));
                                            continue;
                                        }
                                        let off = ctx.emit_buf_offset(ab, base64, (k as i64) * elem_bytes);
                                        let lane_al = if k == 0 {
                                            base_al
                                        } else {
                                            base_al.min(((k as u32) * (elem_bytes as u32)).trailing_zeros() as u8)
                                        };
                                        let p_i8 = if ctx.air.const_int(off) == Some(0) {
                                            ptr_b
                                        } else {
                                            ctx.air.emit(ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off] })
                                        };
                                        let p_el = ctx.air.emit(ab, elem_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                        fields.push(ctx.air.emit(ab, elem_ty, AirOp::Load { ptr: p_el, align_log2: lane_al, volatile: false }));
                                    }
                                }
                                fields.push(ctx.air.c_i32(0));
                                MappedVal::Fields(fields)
                            }
                            (n, 140) if n.starts_with("dx.op.rawBufferStore.") => {
                                let h = ctx.handle_of(*args.get(1)?)?;
                                if !matches!(h, Handle::RootBuf { .. } | Handle::Heap { kind: 11 | 12, .. }) {
                                    super::set_why(format!("rawbuf_store_handle:{h:?}"));
                                    return None;
                                }
                                let (elem_ty, elem_p1, elem_bytes, elem_align) = match n {
                                    "dx.op.rawBufferStore.i32" => (ctx.i32_ty, ctx.i32_p1, 4i64, 2u8),
                                    "dx.op.rawBufferStore.f32" => (ctx.f32_ty, ctx.f32_p1, 4i64, 2u8),
                                    "dx.op.rawBufferStore.i16" => (ctx.i16_ty, ctx.i16_p1, 2i64, 1u8),
                                    "dx.op.rawBufferStore.f16" => (ctx.f16_ty, ctx.f16_p1, 2i64, 1u8),
                                    "dx.op.rawBufferStore.i64" => (ctx.i64_ty, ctx.i64_p1, 8i64, 3u8),
                                    _ => {
                                        super::set_why(format!("rawbuf_store_ty:{n}"));
                                        return None;
                                    }
                                };
                                let dxil_al = args.get(9).and_then(|&v| ctx.const_u32(v)).filter(|&a| a.is_power_of_two());
                                let base_al = dxil_al.map_or(elem_align, |a| a.trailing_zeros().min(4) as u8);
                                let idx64 = match ctx.const_u32(*args.get(2)?) {
                                    Some(c) => ctx.air.c_i64(i64::from(c)),
                                    None => {
                                        let idx = ctx.val_of(*args.get(2)?)?;
                                        ctx.air.emit(ab, ctx.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: idx })
                                    }
                                };
                                let base64 = if ctx.is_undef(*args.get(3)?) {
                                    idx64
                                } else if let Handle::Heap { kind: 12, stride, .. } = h
                                    && stride > 0
                                {
                                    if let (Some(idx_c), Some(eo_c)) = (ctx.const_u32(*args.get(2)?), ctx.const_u32(*args.get(3)?)) {
                                        ctx.air.c_i64((u64::from(idx_c) * u64::from(stride) + u64::from(eo_c)) as i64)
                                    } else {
                                        let eo64 = match ctx.const_u32(*args.get(3)?) {
                                            Some(c) => ctx.air.c_i64(i64::from(c)),
                                            None => {
                                                let eo = ctx.val_of(*args.get(3)?)?;
                                                ctx.air.emit(ab, ctx.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: eo })
                                            }
                                        };
                                        let st64 = ctx.air.c_i64(i64::from(stride));
                                        let mul = ctx.air.emit(ab, ctx.i64_ty, AirOp::Bin { op: BinOp::Mul, a: idx64, b: st64, fast_math: 0 });
                                        ctx.air.emit(ab, ctx.i64_ty, AirOp::Bin { op: BinOp::Add, a: mul, b: eo64, fast_math: 0 })
                                    }
                                } else {
                                    super::set_why(format!("rawbuf_load_eo:{h:?}"));
                                    return None;
                                };
                                let mask = ctx.const_u32(*args.get(8)?)? as u8;
                                let (ptr_b, buf_bounds) = ctx.resolve_buf_ptr(h)?;
                                if buf_bounds.is_none()
                                    && let Some((start, count)) = contiguous_mask_run(mask)
                                    && (count as i64) * elem_bytes <= 16
                                {
                                    let vec_ty = ctx.air.vec(count as u32, elem_ty);
                                    let vec_p1 = ctx.air.ptr(vec_ty, 1);
                                    let mut vec_v = ctx.air.c_undef(vec_ty);
                                    for j in 0..count {
                                        let v = ctx.val_of(*args.get(4 + start + j)?)?;
                                        let lane = ctx.air.c_i32(j as i32);
                                        vec_v = ctx.air.emit(ab, vec_ty, AirOp::InsertElement { vec: vec_v, elt: v, idx: lane });
                                    }
                                    let off = ctx.emit_buf_offset(ab, base64, (start as i64) * elem_bytes);
                                    let vec_al = if start == 0 {
                                        base_al
                                    } else {
                                        base_al.min(((start as u32) * (elem_bytes as u32)).trailing_zeros() as u8)
                                    };
                                    let p_i8 = if ctx.air.const_int(off) == Some(0) {
                                        ptr_b
                                    } else {
                                        ctx.air.emit(ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off] })
                                    };
                                    let p_vec = ctx.air.emit(ab, vec_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                    ctx.air.emit(ab, ctx.void_ty, AirOp::Store { ptr: p_vec, val: vec_v, align_log2: vec_al, volatile: false });
                                } else {
                                    for k in 0..4usize {
                                        if (mask & (1 << k)) == 0 {
                                            continue;
                                        }
                                        let v = ctx.val_of(*args.get(4 + k)?)?;
                                        let off = ctx.emit_buf_offset(ab, base64, (k as i64) * elem_bytes);
                                        let lane_al = if k == 0 {
                                            base_al
                                        } else {
                                            base_al.min(((k as u32) * (elem_bytes as u32)).trailing_zeros() as u8)
                                        };
                                        if let Some((sz, ptr_ok)) = buf_bounds {
                                            let cond = ctx.emit_buf_in_bounds(ab, off, elem_bytes, sz, ptr_ok);
                                            let ok_ab = ctx.air.add_block_after(ab);
                                            let cont_ab = ctx.air.add_block_after(ab);
                                            ctx.air.terminate(ab, AirTerm::CondBr(cond, ok_ab, cont_ab));
                                            let p_i8 = if ctx.air.const_int(off) == Some(0) {
                                                ptr_b
                                            } else {
                                                ctx.air.emit(ok_ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off] })
                                            };
                                            let p_el = ctx.air.emit(ok_ab, elem_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                            ctx.air.emit(ok_ab, ctx.void_ty, AirOp::Store { ptr: p_el, val: v, align_log2: lane_al, volatile: false });
                                            ctx.air.terminate(ok_ab, AirTerm::Br(cont_ab));
                                            ab = cont_ab;
                                        } else {
                                            let p_i8 = if ctx.air.const_int(off) == Some(0) {
                                                ptr_b
                                            } else {
                                                ctx.air.emit(ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off] })
                                            };
                                            let p_el = ctx.air.emit(ab, elem_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                            ctx.air.emit(ab, ctx.void_ty, AirOp::Store { ptr: p_el, val: v, align_log2: lane_al, volatile: false });
                                        }
                                    }
                                }
                                MappedVal::Val(ctx.air.c_i32(0))
                            }
                            ("dx.op.atomicBinOp.i32", 78) => {
                                let h = ctx.handle_of(*args.get(1)?)?;
                                if matches!(h, Handle::Heap { kind: 1 | 2 | 4 | 6 | 7 | 10, uav: true, .. }) {
                                    ctx.lower_tex_atomic_binop_i32(ab, h, args)?
                                } else {
                                    if !matches!(h, Handle::RootBuf { .. } | Handle::Heap { kind: 11 | 12, .. }) {
                                        super::set_why(format!("atomic32_handle:{h:?}"));
                                        return None;
                                    }
                                    let atom_op = ctx.const_u32(*args.get(2)?)?;
                                    let air_name = match atom_op {
                                        0 => "air.atomic.global.add.s.i32",
                                        1 => "air.atomic.global.and.s.i32",
                                        2 => "air.atomic.global.or.s.i32",
                                        3 => "air.atomic.global.xor.s.i32",
                                        4 => "air.atomic.global.min.s.i32",
                                        5 => "air.atomic.global.max.s.i32",
                                        6 => "air.atomic.global.min.u.i32",
                                        7 => "air.atomic.global.max.u.i32",
                                        8 => "air.atomic.global.xchg.i32",
                                        _ => {
                                            super::set_why(format!("atomic32_op:{atom_op}"));
                                            return None;
                                        }
                                    };
                                    let byte_off = ctx.val_of(*args.get(3)?)?;
                                    let idx64 = ctx.air.emit(ab, ctx.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: byte_off });
                                    let off64 = if ctx.is_undef(*args.get(4)?) {
                                        idx64
                                    } else if let Handle::Heap { kind: 12, stride, .. } = h
                                        && stride > 0
                                    {
                                        let eo = ctx.val_of(*args.get(4)?)?;
                                        let eo64 = ctx.air.emit(ab, ctx.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: eo });
                                        let st64 = ctx.air.c_i64(i64::from(stride));
                                        let mul = ctx.air.emit(ab, ctx.i64_ty, AirOp::Bin { op: BinOp::Mul, a: idx64, b: st64, fast_math: 0 });
                                        ctx.air.emit(ab, ctx.i64_ty, AirOp::Bin { op: BinOp::Add, a: mul, b: eo64, fast_math: 0 })
                                    } else {
                                        super::set_why(format!("atomic32_eo:{h:?}"));
                                        return None;
                                    };
                                    let val = ctx.val_of(*args.get(6)?)?;
                                    let (ptr_b, buf_bounds) = ctx.resolve_buf_ptr(h)?;
                                    let c0 = ctx.air.c_i32(0);
                                    let c2 = ctx.air.c_i32(2);
                                    let t = ctx.air.c_i1(true);
                                    let fn_id = ctx.air.declare_fn(air_name, ctx.i32_ty, vec![ctx.i32_p1, ctx.i32_ty, ctx.i32_ty, ctx.i32_ty, ctx.i1_ty], 6);
                                    if let Some((sz, ptr_ok)) = buf_bounds {
                                        let cond = ctx.emit_buf_in_bounds(ab, off64, 4, sz, ptr_ok);
                                        let ok_ab = ctx.air.add_block_after(ab);
                                        let cont_ab = ctx.air.add_block_after(ab);
                                        ctx.air.terminate(ab, AirTerm::CondBr(cond, ok_ab, cont_ab));
                                        let p_i8 = ctx.air.emit(ok_ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off64] });
                                        let p_i32 = ctx.air.emit(ok_ab, ctx.i32_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                        let old = ctx.air.emit(ok_ab, ctx.i32_ty, AirOp::Call { func: fn_id, args: vec![p_i32, val, c0, c2, t] });
                                        ctx.air.terminate(ok_ab, AirTerm::Br(cont_ab));
                                        let phi = ctx.air.emit(cont_ab, ctx.i32_ty, AirOp::Phi(vec![(old, ok_ab), (c0, ab)]));
                                        ab = cont_ab;
                                        MappedVal::Val(phi)
                                    } else {
                                        let p_i8 = ctx.air.emit(ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off64] });
                                        let p_i32 = ctx.air.emit(ab, ctx.i32_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                        MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::Call { func: fn_id, args: vec![p_i32, val, c0, c2, t] }))
                                    }
                                }
                            }
                            ("dx.op.atomicBinOp.i64", 78) => {
                                // Apple GPUs support void (non-fetch) 64-bit unsigned min/max only.
                                if has_uses[ii as usize] {
                                    super::set_why("atomic64_used_result");
                                    return None;
                                }
                                let atom_op = ctx.const_u32(*args.get(2)?)?;
                                if !matches!(atom_op, 6 | 7) {
                                    super::set_why(format!("atomic64_op:{atom_op}"));
                                    return None;
                                }
                                let h = ctx.handle_of(*args.get(1)?)?;
                                if matches!(h, Handle::Heap { kind: 1 | 2 | 4 | 6 | 7, uav: true, .. }) {
                                    if ctx.gfx.as_ref().is_some_and(|g| g.stage == StageKind::Fragment && g.arg_rog_anchor.is_some())
                                        && matches!(h, Handle::Heap { kind: 2, uav: true, .. })
                                    {
                                        ctx.lower_tex_atomic_u64_rog(&mut ab, h, atom_op, args)?;
                                    } else {
                                        ctx.lower_tex_atomic_u64(ab, h, atom_op, args)?;
                                    }
                                    MappedVal::Val(ctx.air.c_i64(0))
                                } else {
                                    if !matches!(h, Handle::RootBuf { .. } | Handle::Heap { kind: 11, .. }) {
                                        super::set_why(format!("atomic64_handle:{h:?}:op={atom_op}"));
                                        return None;
                                    }
                                    if !ctx.is_undef(*args.get(4)?) {
                                        super::set_why("atomic64_eo_nonundef");
                                        return None;
                                    }
                                    let air_name = if atom_op == 6 {
                                        "air.atomic.global.min.u.i64"
                                    } else {
                                        "air.atomic.global.max.u.i64"
                                    };
                                    let byte_off = ctx.val_of(*args.get(3)?)?;
                                    let val = ctx.val_of(*args.get(6)?)?;
                                    let (ptr_b, buf_bounds) = ctx.resolve_buf_ptr(h)?;
                                    let off64 = ctx.air.emit(ab, ctx.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: byte_off });
                                    let c0 = ctx.air.c_i32(0);
                                    let c2 = ctx.air.c_i32(2);
                                    let t = ctx.air.c_i1(true);
                                    let fn_id = ctx.air.declare_fn(
                                        air_name,
                                        ctx.void_ty,
                                        vec![ctx.i64_p1, ctx.i64_ty, ctx.i32_ty, ctx.i32_ty, ctx.i1_ty],
                                        6,
                                    );
                                    if let Some((sz, ptr_ok)) = buf_bounds {
                                        let cond = ctx.emit_buf_in_bounds(ab, off64, 8, sz, ptr_ok);
                                        let ok_ab = ctx.air.add_block_after(ab);
                                        let cont_ab = ctx.air.add_block_after(ab);
                                        ctx.air.terminate(ab, AirTerm::CondBr(cond, ok_ab, cont_ab));
                                        let p_i8 = ctx.air.emit(ok_ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off64] });
                                        let p_i64 = ctx.air.emit(ok_ab, ctx.i64_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                        ctx.air.emit(ok_ab, ctx.void_ty, AirOp::Call { func: fn_id, args: vec![p_i64, val, c0, c2, t] });
                                        ctx.air.terminate(ok_ab, AirTerm::Br(cont_ab));
                                        ab = cont_ab;
                                    } else {
                                        let p_i8 = ctx.air.emit(ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off64] });
                                        let p_i64 = ctx.air.emit(ab, ctx.i64_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                        ctx.air.emit(ab, ctx.void_ty, AirOp::Call { func: fn_id, args: vec![p_i64, val, c0, c2, t] });
                                    }
                                    MappedVal::Val(ctx.air.c_i64(0))
                                }
                            }
                            ("dx.op.atomicCompareExchange.i32", 79) => {
                                let h = ctx.handle_of(*args.get(1)?)?;
                                if matches!(h, Handle::Heap { kind: 1 | 2 | 4 | 6 | 7 | 10, uav: true, .. }) {
                                    ctx.lower_tex_atomic_cas_i32(ab, h, args)?
                                } else {
                                    if !matches!(h, Handle::RootBuf { .. } | Handle::Heap { kind: 11 | 12, .. }) {
                                        super::set_why(format!("cas32_handle:{h:?}"));
                                        return None;
                                    }
                                    let byte_off = ctx.val_of(*args.get(2)?)?;
                                    let idx64 = ctx.air.emit(ab, ctx.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: byte_off });
                                    let off64 = if ctx.is_undef(*args.get(3)?) {
                                        idx64
                                    } else if let Handle::Heap { kind: 12, stride, .. } = h
                                        && stride > 0
                                    {
                                        let eo = ctx.val_of(*args.get(3)?)?;
                                        let eo64 = ctx.air.emit(ab, ctx.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: eo });
                                        let st64 = ctx.air.c_i64(i64::from(stride));
                                        let mul = ctx.air.emit(ab, ctx.i64_ty, AirOp::Bin { op: BinOp::Mul, a: idx64, b: st64, fast_math: 0 });
                                        ctx.air.emit(ab, ctx.i64_ty, AirOp::Bin { op: BinOp::Add, a: mul, b: eo64, fast_math: 0 })
                                    } else {
                                        super::set_why(format!("cas32_eo:{h:?}"));
                                        return None;
                                    };
                                    let cmp_v = ctx.val_of(*args.get(5)?)?;
                                    let new_v = ctx.val_of(*args.get(6)?)?;
                                    let (ptr_b, buf_bounds) = ctx.resolve_buf_ptr(h)?;
                                    let c1 = ctx.air.c_i32(1);
                                    let c0 = ctx.air.c_i32(0);
                                    let c2 = ctx.air.c_i32(2);
                                    let t = ctx.air.c_i1(true);
                                    let slot = ctx.air.emit_front(
                                        ctx.entry_ab,
                                        ctx.i32_p0,
                                        AirOp::Alloca { value_ty: ctx.i32_ty, size_ty: ctx.i32_ty, size: c1, align_log2: 2 },
                                    );
                                    let fn_id = ctx.air.declare_fn(
                                        "air.atomic.global.cmpxchg.weak.i32",
                                        ctx.i32_ty,
                                        vec![ctx.i32_p1, ctx.i32_p0, ctx.i32_ty, ctx.i32_ty, ctx.i32_ty, ctx.i32_ty, ctx.i1_ty],
                                        6,
                                    );
                                    if let Some((sz, ptr_ok)) = buf_bounds {
                                        let cond = ctx.emit_buf_in_bounds(ab, off64, 4, sz, ptr_ok);
                                        let ok_ab = ctx.air.add_block_after(ab);
                                        let cont_ab = ctx.air.add_block_after(ab);
                                        ctx.air.terminate(ab, AirTerm::CondBr(cond, ok_ab, cont_ab));
                                        let p_i8 = ctx.air.emit(ok_ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off64] });
                                        let p_i32 = ctx.air.emit(ok_ab, ctx.i32_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                        ctx.air.emit(ok_ab, ctx.void_ty, AirOp::Store { ptr: slot, val: cmp_v, align_log2: 2, volatile: false });
                                        let _ = ctx.air.emit(ok_ab, ctx.i32_ty, AirOp::Call { func: fn_id, args: vec![p_i32, slot, new_v, c0, c0, c2, t] });
                                        let old = ctx.air.emit(ok_ab, ctx.i32_ty, AirOp::Load { ptr: slot, align_log2: 2, volatile: false });
                                        ctx.air.terminate(ok_ab, AirTerm::Br(cont_ab));
                                        let phi = ctx.air.emit(cont_ab, ctx.i32_ty, AirOp::Phi(vec![(old, ok_ab), (c0, ab)]));
                                        ab = cont_ab;
                                        MappedVal::Val(phi)
                                    } else {
                                        let p_i8 = ctx.air.emit(ab, ctx.i8_p1, AirOp::Gep { inbounds: false, pointee: ctx.i8_ty, ptr: ptr_b, indices: vec![off64] });
                                        let p_i32 = ctx.air.emit(ab, ctx.i32_p1, AirOp::Cast { op: CastOp::Bitcast, v: p_i8 });
                                        ctx.air.emit(ab, ctx.void_ty, AirOp::Store { ptr: slot, val: cmp_v, align_log2: 2, volatile: false });
                                        let _ = ctx.air.emit(ab, ctx.i32_ty, AirOp::Call { func: fn_id, args: vec![p_i32, slot, new_v, c0, c0, c2, t] });
                                        let old = ctx.air.emit(ab, ctx.i32_ty, AirOp::Load { ptr: slot, align_log2: 2, volatile: false });
                                        MappedVal::Val(old)
                                    }
                                }
                            }
                            ("dx.op.barrier", 80) => {
                                let mode = ctx.const_u32(*args.get(1)?)?;
                                let is_vs_ps = ctx.gfx.as_ref().is_some_and(|g| matches!(g.stage, StageKind::Vertex | StageKind::Fragment));
                                if is_vs_ps && (mode & 1) != 0 {
                                    super::set_why("barrier_wg_in_vs_ps");
                                    return None;
                                }
                                let c0 = ctx.air.c_i32(0);
                                let c1 = ctx.air.c_i32(1);
                                let c2 = ctx.air.c_i32(2);
                                let c3 = ctx.air.c_i32(3);
                                let c4 = ctx.air.c_i32(4);
                                let c5 = ctx.air.c_i32(5);
                                let c7 = ctx.air.c_i32(7);
                                if (mode & 2) != 0 {
                                    let fence = ctx.air.declare_fn("air.atomic.fence", ctx.void_ty, vec![ctx.i32_ty, ctx.i32_ty, ctx.i32_ty], 2);
                                    let scope_flags = if is_vs_ps { c5 } else { c7 };
                                    ctx.air.emit(ab, ctx.void_ty, AirOp::Call { func: fence, args: vec![scope_flags, c4, c3] });
                                } else if (mode & 4) != 0 {
                                    let fence = ctx.air.declare_fn("air.atomic.fence", ctx.void_ty, vec![ctx.i32_ty, ctx.i32_ty, ctx.i32_ty], 2);
                                    ctx.air.emit(ab, ctx.void_ty, AirOp::Call { func: fence, args: vec![c5, c4, c3] });
                                }
                                if (mode & 1) != 0 {
                                    let wg = ctx.air.declare_fn("air.wg.barrier", ctx.void_ty, vec![ctx.i32_ty, ctx.i32_ty], 2);
                                    let mem_flags = if (mode & 8) != 0 { c2 } else { c0 };
                                    ctx.air.emit(ab, ctx.void_ty, AirOp::Call { func: wg, args: vec![mem_flags, c1] });
                                }
                                MappedVal::Val(c0)
                            }
                            ("dx.op.textureLoad.f32", 66) => ctx.lower_texture_load(ab, false, args).or_else(|| { super::set_why("tex_load_f32"); None })?,
                            ("dx.op.textureLoad.i32", 66) => ctx.lower_texture_load(ab, true, args).or_else(|| { super::set_why("tex_load_i32"); None })?,
                            ("dx.op.textureStore.f32", 67) => ctx.lower_texture_store(ab, false, args).or_else(|| { super::set_why("tex_store_f32"); None })?,
                            ("dx.op.textureStore.i32", 67) => ctx.lower_texture_store(ab, true, args).or_else(|| { super::set_why("tex_store_i32"); None })?,
                            ("dx.op.bufferLoad.f32", 68) => ctx.lower_tbuf_load(ab, false, args).or_else(|| { super::set_why("tbuf_load_f32"); None })?,
                            ("dx.op.bufferLoad.i32", 68) => ctx.lower_tbuf_load(ab, true, args).or_else(|| { super::set_why("tbuf_load_i32"); None })?,
                            ("dx.op.bufferStore.f32", 69) => ctx.lower_tbuf_store(ab, false, args).or_else(|| { super::set_why("tbuf_store_f32"); None })?,
                            ("dx.op.bufferStore.i32", 69) => ctx.lower_tbuf_store(ab, true, args).or_else(|| { super::set_why("tbuf_store_i32"); None })?,
                            (_, 60..=65) if fname.ends_with(".f32") => ctx.lower_sample(ab, opcode, args).or_else(|| { super::set_why(format!("sample:{fname}:{opcode}")); None })?,
                            ("dx.op.textureGather.f32", 73) => ctx.lower_gather(ab, args).or_else(|| { super::set_why("gather_f32"); None })?,
                            ("dx.op.getDimensions", 72) => ctx.lower_get_dimensions(ab, args).or_else(|| { super::set_why("get_dimensions"); None })?,
                            ("dx.op.calculateLOD.f32", 81) => ctx.lower_calculate_lod(ab, args).or_else(|| { super::set_why("calculate_lod"); None })?,
                            ("dx.op.unary.f32", op) => {
                                let air_name = match op {
                                    6 => "air.fast_fabs.f32",
                                    7 => "air.fast_saturate.f32",
                                    12 => "air.fast_cos.f32",
                                    13 => "air.fast_sin.f32",
                                    21 => "air.fast_exp2.f32",
                                    22 => "air.fast_fract.f32",
                                    23 => "air.fast_log2.f32",
                                    24 => "air.fast_sqrt.f32",
                                    25 => "air.fast_rsqrt.f32",
                                    26 => "air.fast_rint.f32",
                                    27 => "air.fast_floor.f32",
                                    28 => "air.fast_ceil.f32",
                                    29 => "air.fast_trunc.f32",
                                    _ => {
                                        super::set_why(format!("unary_f32:{op}"));
                                        return None;
                                    }
                                };
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let fn_id = ctx.air.declare_fn(air_name, ctx.f32_ty, vec![ctx.f32_ty], 3);
                                let r = ctx.air.emit(ab, ctx.f32_ty, AirOp::Call { func: fn_id, args: vec![a0] });
                                if op != 22 {
                                    MappedVal::Val(r)
                                } else {
                                    // Metal's fract of an infinity is 0; D3D's frc and the console's give NaN.
                                    let abs_fn = ctx.air.declare_fn("air.fast_fabs.f32", ctx.f32_ty, vec![ctx.f32_ty], 3);
                                    let size = ctx.air.emit(ab, ctx.f32_ty, AirOp::Call { func: abs_fn, args: vec![a0] });
                                    let inf = ctx.air.c_f32(0x7f80_0000);
                                    let is_inf = ctx.air.emit(ab, ctx.i1_ty, AirOp::Cmp { pred: 1, a: size, b: inf }); // FCMP_OEQ
                                    let nan = ctx.air.c_f32(0x7fc0_0000);
                                    MappedVal::Val(ctx.air.emit(ab, ctx.f32_ty, AirOp::Select { cond: is_inf, t: nan, f: r }))
                                }
                            }
                            ("dx.op.unary.f16", op) => {
                                let air_name = match op {
                                    6 => "air.fast_fabs.f16",
                                    7 => "air.fast_saturate.f16",
                                    12 => "air.fast_cos.f16",
                                    13 => "air.fast_sin.f16",
                                    21 => "air.fast_exp2.f16",
                                    22 => "air.fast_fract.f16",
                                    23 => "air.fast_log2.f16",
                                    24 => "air.fast_sqrt.f16",
                                    25 => "air.fast_rsqrt.f16",
                                    26 => "air.fast_rint.f16",
                                    27 => "air.fast_floor.f16",
                                    28 => "air.fast_ceil.f16",
                                    29 => "air.fast_trunc.f16",
                                    _ => {
                                        super::set_why(format!("unary_f16:{op}"));
                                        return None;
                                    }
                                };
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let fn_id = ctx.air.declare_fn(air_name, ctx.f16_ty, vec![ctx.f16_ty], 3);
                                let r = ctx.air.emit(ab, ctx.f16_ty, AirOp::Call { func: fn_id, args: vec![a0] });
                                if op != 22 {
                                    MappedVal::Val(r)
                                } else {
                                    // Metal's fract of an infinity is 0; D3D's frc and the console's give NaN.
                                    let abs_fn = ctx.air.declare_fn("air.fast_fabs.f16", ctx.f16_ty, vec![ctx.f16_ty], 3);
                                    let size = ctx.air.emit(ab, ctx.f16_ty, AirOp::Call { func: abs_fn, args: vec![a0] });
                                    let inf = ctx.air.c_f16(0x7c00);
                                    let is_inf = ctx.air.emit(ab, ctx.i1_ty, AirOp::Cmp { pred: 1, a: size, b: inf }); // FCMP_OEQ
                                    let nan = ctx.air.c_f16(0x7e00);
                                    MappedVal::Val(ctx.air.emit(ab, ctx.f16_ty, AirOp::Select { cond: is_inf, t: nan, f: r }))
                                }
                            }
                            ("dx.op.binary.f32", op) => {
                                let air_name = match op {
                                    35 => "air.fast_fmax.f32",
                                    36 => "air.fast_fmin.f32",
                                    _ => {
                                        super::set_why(format!("binary_f32:{op}"));
                                        return None;
                                    }
                                };
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let a1 = ctx.val_of(*args.get(2)?)?;
                                let fn_id = ctx.air.declare_fn(air_name, ctx.f32_ty, vec![ctx.f32_ty, ctx.f32_ty], 3);
                                MappedVal::Val(ctx.air.emit(ab, ctx.f32_ty, AirOp::Call { func: fn_id, args: vec![a0, a1] }))
                            }
                            ("dx.op.binary.f16", op) => {
                                let air_name = match op {
                                    35 => "air.fast_fmax.f16",
                                    36 => "air.fast_fmin.f16",
                                    _ => {
                                        super::set_why(format!("binary_f16:{op}"));
                                        return None;
                                    }
                                };
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let a1 = ctx.val_of(*args.get(2)?)?;
                                let fn_id = ctx.air.declare_fn(air_name, ctx.f16_ty, vec![ctx.f16_ty, ctx.f16_ty], 3);
                                MappedVal::Val(ctx.air.emit(ab, ctx.f16_ty, AirOp::Call { func: fn_id, args: vec![a0, a1] }))
                            }
                            ("dx.op.binary.i32", op) => {
                                let air_name = match op {
                                    37 => "llvm.smax.i32",
                                    38 => "llvm.smin.i32",
                                    39 => "llvm.umax.i32",
                                    40 => "llvm.umin.i32",
                                    _ => {
                                        super::set_why(format!("binary_i32:{op}"));
                                        return None;
                                    }
                                };
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let a1 = ctx.val_of(*args.get(2)?)?;
                                let fn_id = ctx.air.declare_fn(air_name, ctx.i32_ty, vec![ctx.i32_ty, ctx.i32_ty], 3);
                                MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::Call { func: fn_id, args: vec![a0, a1] }))
                            }
                            ("dx.op.tertiary.f32", 46) => {
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let a1 = ctx.val_of(*args.get(2)?)?;
                                let a2 = ctx.val_of(*args.get(3)?)?;
                                let fn_id = ctx.air.declare_fn("air.fma.f32", ctx.f32_ty, vec![ctx.f32_ty, ctx.f32_ty, ctx.f32_ty], 3);
                                MappedVal::Val(ctx.air.emit(ab, ctx.f32_ty, AirOp::Call { func: fn_id, args: vec![a0, a1, a2] }))
                            }
                            ("dx.op.tertiary.f16", 46) => {
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let a1 = ctx.val_of(*args.get(2)?)?;
                                let a2 = ctx.val_of(*args.get(3)?)?;
                                let fn_id = ctx.air.declare_fn("air.fma.f16", ctx.f16_ty, vec![ctx.f16_ty, ctx.f16_ty, ctx.f16_ty], 3);
                                MappedVal::Val(ctx.air.emit(ab, ctx.f16_ty, AirOp::Call { func: fn_id, args: vec![a0, a1, a2] }))
                            }
                            ("dx.op.unary.i32", 30) | ("dx.op.unaryBits.i32", 30) => {
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let fn_id = ctx.air.declare_fn("air.reverse_bits.i32", ctx.i32_ty, vec![ctx.i32_ty], 3);
                                MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::Call { func: fn_id, args: vec![a0] }))
                            }
                            ("dx.op.unaryBits.i32", 31) => {
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                // Metal's compiler counts the bits of `ashr x, 16` as
                                // of its low half alone (Apple GPU family 10, macOS 27);
                                // the reversed word has the same count and is right.
                                let rev = ctx.air.declare_fn("air.reverse_bits.i32", ctx.i32_ty, vec![ctx.i32_ty], 3);
                                let a0 = ctx.air.emit(ab, ctx.i32_ty, AirOp::Call { func: rev, args: vec![a0] });
                                let fn_id = ctx.air.declare_fn("air.popcount.i32", ctx.i32_ty, vec![ctx.i32_ty], 3);
                                MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::Call { func: fn_id, args: vec![a0] }))
                            }
                            ("dx.op.unaryBits.i32", 32) => {
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let c0 = ctx.air.c_i32(0);
                                let cm1 = ctx.air.c_i32(-1);
                                let is_zero = ctx.air.emit(ab, ctx.i1_ty, AirOp::Cmp { pred: 32, a: a0, b: c0 });
                                let fn_id = ctx.air.declare_fn("air.ctz.i32", ctx.i32_ty, vec![ctx.i32_ty, ctx.i1_ty], 3);
                                let f = ctx.air.c_i1(false);
                                let ctz = ctx.air.emit(ab, ctx.i32_ty, AirOp::Call { func: fn_id, args: vec![a0, f] });
                                MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::Select { cond: is_zero, t: cm1, f: ctz }))
                            }
                            ("dx.op.unaryBits.i32", 33) => {
                                // DXIL FirstbitHi counts from the MSB (-1 when 0), matching `clz`.
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let c0 = ctx.air.c_i32(0);
                                let cm1 = ctx.air.c_i32(-1);
                                let is_zero = ctx.air.emit(ab, ctx.i1_ty, AirOp::Cmp { pred: 32, a: a0, b: c0 });
                                // The leading zeros as the reversed word's trailing ones (see
                                // the bit count above).
                                let rev = ctx.air.declare_fn("air.reverse_bits.i32", ctx.i32_ty, vec![ctx.i32_ty], 3);
                                let r = ctx.air.emit(ab, ctx.i32_ty, AirOp::Call { func: rev, args: vec![a0] });
                                let fn_id = ctx.air.declare_fn("air.ctz.i32", ctx.i32_ty, vec![ctx.i32_ty, ctx.i1_ty], 3);
                                let f = ctx.air.c_i1(false);
                                let clz = ctx.air.emit(ab, ctx.i32_ty, AirOp::Call { func: fn_id, args: vec![r, f] });
                                MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::Select { cond: is_zero, t: cm1, f: clz }))
                            }
                            ("dx.op.unaryBits.i32", 34) => {
                                // DXIL FirstbitShi: MSB differing from sign bit (-1 for 0 and -1).
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let c0 = ctx.air.c_i32(0);
                                let c31 = ctx.air.c_i32(31);
                                let cm1 = ctx.air.c_i32(-1);
                                let sign = ctx.air.emit(ab, ctx.i32_ty, AirOp::Bin { op: BinOp::AShr, a: a0, b: c31, fast_math: 0 });
                                let adj = ctx.air.emit(ab, ctx.i32_ty, AirOp::Bin { op: BinOp::Xor, a: a0, b: sign, fast_math: 0 });
                                let is_zero = ctx.air.emit(ab, ctx.i1_ty, AirOp::Cmp { pred: 32, a: adj, b: c0 });
                                let fn_id = ctx.air.declare_fn("air.clz.i32", ctx.i32_ty, vec![ctx.i32_ty, ctx.i1_ty], 3);
                                let f = ctx.air.c_i1(false);
                                let clz = ctx.air.emit(ab, ctx.i32_ty, AirOp::Call { func: fn_id, args: vec![adj, f] });
                                MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::Select { cond: is_zero, t: cm1, f: clz }))
                            }
                            ("dx.op.dot4AddPacked.i32", 163) => {
                                // Dot4AddI8Packed(acc, a, b): acc + sum_{k=0..4} i32(i8(a>>8k)) * i32(i8(b>>8k))
                                let mut acc = ctx.val_of(*args.get(1)?)?;
                                let a = ctx.val_of(*args.get(2)?)?;
                                let b = ctx.val_of(*args.get(3)?)?;
                                for k in 0..4i32 {
                                    let (ak, bk) = if k == 0 {
                                        (a, b)
                                    } else {
                                        let sh = ctx.air.c_i32(k * 8);
                                        (
                                            ctx.air.emit(ab, ctx.i32_ty, AirOp::Bin { op: BinOp::LShr, a, b: sh, fast_math: 0 }),
                                            ctx.air.emit(ab, ctx.i32_ty, AirOp::Bin { op: BinOp::LShr, a: b, b: sh, fast_math: 0 }),
                                        )
                                    };
                                    let a8 = ctx.air.emit(ab, ctx.i8_ty, AirOp::Cast { op: CastOp::Trunc, v: ak });
                                    let b8 = ctx.air.emit(ab, ctx.i8_ty, AirOp::Cast { op: CastOp::Trunc, v: bk });
                                    let a32 = ctx.air.emit(ab, ctx.i32_ty, AirOp::Cast { op: CastOp::SExt, v: a8 });
                                    let b32 = ctx.air.emit(ab, ctx.i32_ty, AirOp::Cast { op: CastOp::SExt, v: b8 });
                                    let prod = ctx.air.emit(ab, ctx.i32_ty, AirOp::Bin { op: BinOp::Mul, a: a32, b: b32, fast_math: 0 });
                                    acc = ctx.air.emit(ab, ctx.i32_ty, AirOp::Bin { op: BinOp::Add, a: acc, b: prod, fast_math: 0 });
                                }
                                MappedVal::Val(acc)
                            }
                            ("dx.op.legacyF32ToF16", 130) => {
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let h = ctx.air.emit(ab, ctx.f16_ty, AirOp::Cast { op: CastOp::FpTrunc, v: a0 });
                                let b16 = ctx.air.emit(ab, ctx.i16_ty, AirOp::Cast { op: CastOp::Bitcast, v: h });
                                MappedVal::Val(ctx.air.emit(ab, ctx.i32_ty, AirOp::Cast { op: CastOp::ZExt, v: b16 }))
                            }
                            ("dx.op.legacyF16ToF32", 131) => {
                                let a0 = ctx.val_of(*args.get(1)?)?;
                                let b16 = ctx.air.emit(ab, ctx.i16_ty, AirOp::Cast { op: CastOp::Trunc, v: a0 });
                                let h = ctx.air.emit(ab, ctx.f16_ty, AirOp::Cast { op: CastOp::Bitcast, v: b16 });
                                MappedVal::Val(ctx.air.emit(ab, ctx.f32_ty, AirOp::Cast { op: CastOp::FpExt, v: h }))
                            }
                            _ => {
                                super::set_why(format!("dxop:{fname}:{opcode}"));
                                return None;
                            }
                        }
                    }
                }
                DxOp::Phi(_) => unreachable!("phis handled in pre-pass"),
            };
    *ab_ref = ab;
    Some(mapped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Bin, Term};

    #[test]
    fn a_fast_float_op_beside_infinity_is_not_fast() {
        let mut m = DxModule::default();
        m.fast_math_flags = 0x19;
        let i32t = m.int(32);
        let f32t = m.float();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let void_t = m.void();
        let bb = m.new_block();
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let bh_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let bh_f = m.function("dx.op.createHandleFromBinding", bh_ty, Some(Attr::ReadNone), false);
        let rbl_ty = m.func_ty(res_i32, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let rbl_f = m.function("dx.op.rawBufferLoad.i32", rbl_ty, Some(Attr::ReadOnly), false);
        let rbs_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let rbs_f = m.function("dx.op.rawBufferStore.i32", rbs_ty, Some(Attr::NoUnwind), false);
        let l16_32_ty = m.func_ty(f32t, vec![i32t, i32t]);
        let l16_32 = m.function("dx.op.legacyF16ToF32", l16_32_ty, Some(Attr::ReadNone), false);
        let l32_16_ty = m.func_ty(i32t, vec![i32t, f32t]);
        let l32_16 = m.function("dx.op.legacyF32ToF16", l32_16_ty, Some(Attr::ReadNone), false);
        let (c0, c1, c4, c93, c130, c139, c140, c217) =
            (m.i32(0), m.i32(1), m.i32(4), m.i32(93), m.i32(130), m.i32(139), m.i32(140), m.i32(217));
        let c1_i8 = m.i8(1);
        let fl = m.bool(false);
        let iu = m.undef(i32t);
        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_uav = m.call(bb, bh_f, vec![c217, uav_bind, c0, fl]);
        let tid = m.call(bb, tid_f, vec![c93, c0]);
        let off = m.bin(bb, Bin::Mul, tid, c4);
        let ld = m.call(bb, rbl_f, vec![c139, h_uav, off, iu, c1_i8, c4]);
        let raw = m.extract(bb, ld, 0);
        let f_in = m.call(bb, l16_32, vec![c130, raw]);
        let one = m.f32(1.0f32.to_bits());
        let inf = m.f32(f32::INFINITY.to_bits());
        let doubled = m.bin(bb, Bin::Mul, f_in, one);
        let capped = m.bin(bb, Bin::Mul, doubled, inf);
        let back = m.call(bb, l32_16, vec![c130, capped]);
        let _ = m.call(bb, rbs_f, vec![c140, h_uav, off, iu, back, iu, iu, iu, c1_i8, c4]);
        m.terminate(bb, Term::Ret);
        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        let bc = lower_compute_module_opts(&m, [32, 1, 1], &slots, false);
        // The finite product keeps fast flags; one beside infinity does not.
        let ci = |v: crate::emit::bitcode::V| match v {
            crate::emit::bitcode::V::Const(i) => DxV::Const(i),
            _ => panic!("constant"),
        };
        let (dcs, dtys) = (m.air_consts(), m.air_types());
        assert!(!fast_flags_ok(dcs, dtys, f32t, ci(inf), ci(one)));
        assert!(fast_flags_ok(dcs, dtys, f32t, ci(one), ci(one)));
        let _ = bc;
    }

    #[test]
    fn lowers_tier1_compute_and_falls_back_on_unsupported() {
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let cb_ret_t = m.named_struct("dx.types.CBufRet.i32", vec![i32t, i32t, i32t, i32t]);
        let bb = m.new_block();

        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let cb_ty = m.func_ty(cb_ret_t, vec![i32t, handle_t, i32t]);
        let cb_f = m.function("dx.op.cbufferLoadLegacy.i32", cb_ty, Some(Attr::ReadOnly), false);
        let void_t = m.void();
        let st_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2_i8 = m.i8(2);
        let c1_i8 = m.i8(1);
        let f = m.bool(false);
        let c217 = m.i32(217);
        let c93 = m.i32(93);
        let c59 = m.i32(59);
        let c140 = m.i32(140);
        let c4 = m.i32(4);
        let cb_bind = m.aggregate(bind_t, &[c0, c0, c0, c2_i8]);
        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_cb = m.call(bb, mk_h, vec![c217, cb_bind, c0, f]);
        let h_uav = m.call(bb, mk_h, vec![c217, uav_bind, c0, f]);
        let tid = m.call(bb, tid_f, vec![c93, c0]);
        let cb = m.call(bb, cb_f, vec![c59, h_cb, c0]);
        let k = m.extract(bb, cb, 0);
        let sum = m.bin(bb, Bin::Add, tid, k);
        let iu = m.undef(i32t);
        let _ = m.call(bb, st_f, vec![c140, h_uav, tid, iu, sum, iu, iu, iu, c1_i8, c4]);
        m.terminate(bb, Term::Ret);

        let slots = vec![
            TopAbSlot::UserData { dwords: 4 },
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 16 },
        ];
        let bc = lower_compute_module(&m, [64, 1, 1], &slots).expect("should lower Tier-1 compute");
        assert_eq!(&bc[0..4], b"BC\xC0\xDE");

        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        if std::path::Path::new(dis).exists() {
            let tmp = std::env::temp_dir().join("hayt-air-tier1-unit.bc");
            std::fs::write(&tmp, &bc).unwrap();
            let out = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
            let _ = std::fs::remove_file(&tmp);
            assert!(out.status.success(), "llvm-dis failed: {}", String::from_utf8_lossy(&out.stderr));
            let txt = String::from_utf8_lossy(&out.stdout);
            assert!(txt.contains("define void @main("));
            assert!(txt.contains("addrspace(2)"));
            assert!(txt.contains("addrspace(1)"));
        }

        // Unsupported intrinsic -> must return None cleanly.
        let mut bad = DxModule::default();
        let bi32 = bad.int(32);
        let bbb = bad.new_block();
        let rty = bad.func_ty(bi32, vec![bi32]);
        let rf = bad.function("dx.op.rayQuery_TraceRayInline", rty, Some(Attr::NoUnwind), false);
        let c179 = bad.i32(179);
        bad.call(bbb, rf, vec![c179]);
        bad.terminate(bbb, Term::Ret);
        assert!(lower_compute_module(&bad, [64, 1, 1], &[]).is_none());
    }

    /// `sampleGrad`: every gradient is multiplied by exp2 of the bias at
    /// `Slot16 + 12`; the bias at `+ 8` stays with the implicit samples.
    #[test]
    fn sample_grad_scales_gradients_by_the_sampler_bias() {
        let mut m = DxModule::default();
        let (i32t, i8t, i1t, f32t, void_t) = (m.int(32), m.int(8), m.int(1), m.float(), m.void());
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let res_f32 = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let bb = m.new_block();
        let ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", ty, Some(Attr::ReadNone), false);
        let ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let mk_hp = m.function("dx.op.createHandleFromHeap", ty, Some(Attr::ReadNone), false);
        let ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann = m.function("dx.op.annotateHandle", ty, Some(Attr::ReadNone), false);
        let mut args = vec![i32t, handle_t, handle_t, f32t, f32t, f32t, f32t, i32t, i32t, i32t];
        args.extend([f32t; 7]);
        let ty = m.func_ty(res_f32, args);
        let grad = m.function("dx.op.sampleGrad.f32", ty, Some(Attr::ReadOnly), false);
        let ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let store = m.function("dx.op.rawBufferStore.i32", ty, Some(Attr::NoUnwind), false);

        let [c0, c1, c2, c4, c63, c140, c216, c217, c218] = [0, 1, 2, 4, 63, 140, 216, 217, 218].map(|v| m.i32(v));
        let (c1_i8, c3_i8, no) = (m.i8(1), m.i8(3), m.bool(false));
        let (half, quarter) = (m.f32(0.5f32.to_bits()), m.f32(0.25f32.to_bits()));
        let (fu, iu) = (m.undef(f32t), m.undef(i32t));
        let uav = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let smp = m.aggregate(bind_t, &[c0, c0, c0, c3_i8]);
        let h_uav = m.call(bb, mk_h, vec![c217, uav, c0, no]);
        let h_smp = m.call(bb, mk_h, vec![c217, smp, c0, no]);
        let raw = m.call(bb, mk_hp, vec![c218, c0, no, no]);
        let tex_2d = m.aggregate(props_t, &[c2, c0]);
        let h_tex = m.call(bb, ann, vec![c216, raw, tex_2d]);
        let r = m.call(
            bb,
            grad,
            vec![c63, h_tex, h_smp, half, half, fu, fu, iu, iu, iu, quarter, quarter, fu, quarter, quarter, fu, fu],
        );
        let x = m.extract(bb, r, 0);
        let x = m.cast(bb, Cast::Bitcast, x, i32t);
        let _ = m.call(bb, store, vec![c140, h_uav, c0, iu, x, iu, iu, iu, c1_i8, c4]);
        m.terminate(bb, Term::Ret);
        let slots = [
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 },
            TopAbSlot::StaticSamplersTable { byte_offset: 8 },
        ];
        let bc = lower_compute_module(&m, [32, 1, 1], &slots).expect("sampleGrad lowers");
        let Some(dis) = ["/opt/homebrew/opt/llvm/bin/llvm-dis", "/usr/bin/llvm-dis"]
            .into_iter()
            .find(|p| std::path::Path::new(p).exists())
        else {
            println!("SKIPPED the text of sampleGrad: no llvm-dis");
            return;
        };
        let tmp = std::env::temp_dir().join(format!("hayt-air-grad-{}.bc", std::process::id()));
        std::fs::write(&tmp, &bc).unwrap();
        let out = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(out.status.success(), "llvm-dis failed: {}", String::from_utf8_lossy(&out.stderr));
        let txt = String::from_utf8_lossy(&out.stdout);
        let value = |line: &str| line.trim().split(" = ").next().unwrap().to_string();
        let line = |what: &str| txt.lines().find(|l| l.contains(what)).unwrap_or_else(|| panic!("no {what}:\n{txt}"));
        // Back from exp2's operand: the load, a cast, the entry's address.
        let scale_line = line("call float @air.fast_exp2.f32");
        let bias = scale_line.split("(float ").nth(1).unwrap().split(')').next().unwrap();
        let load = line(&format!(" {bias} = load float"));
        let cast = line(&format!(" {} = bitcast", load.split("addrspace(2) ").nth(1).unwrap().split(',').next().unwrap()));
        let from = cast.split("addrspace(2) ").nth(1).unwrap().split(' ').next().unwrap();
        assert!(line(&format!(" {from} = getelementptr")).ends_with("i64 12"), "{txt}");
        let scale = value(scale_line);
        let scaled = txt.lines().filter(|l| l.contains("fmul float") && l.contains(&scale)).count();
        assert_eq!(scaled, 4, "two gradients of two components:\n{txt}");
    }

    #[test]
    fn lowers_tier2_wave_cmpxchg_f16_and_samplers() {
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let f32t = m.float();
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let res_f32 = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let dims_t = m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let void_t = m.void();
        let bb = m.new_block();

        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let mk_hp_ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let mk_hp = m.function("dx.op.createHandleFromHeap", mk_hp_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let lane_ty = m.func_ty(i32t, vec![i32t]);
        let lane_f = m.function("dx.op.waveGetLaneIndex", lane_ty, Some(Attr::ReadNone), false);
        let pref_ty = m.func_ty(i32t, vec![i32t, i32t, i8t, i8t]);
        let pref_f = m.function("dx.op.wavePrefixOp.i32", pref_ty, Some(Attr::NoUnwind), false);
        let quad_ty = m.func_ty(i32t, vec![i32t, i32t, i8t]);
        let quad_f = m.function("dx.op.quadOp.i32", quad_ty, Some(Attr::NoUnwind), false);
        let sl_ty = m.func_ty(res_f32, vec![i32t, handle_t, handle_t, f32t, f32t, f32t, f32t, i32t, i32t, i32t, f32t]);
        let sl_f = m.function("dx.op.sampleLevel.f32", sl_ty, Some(Attr::ReadOnly), false);
        let gd_ty = m.func_ty(dims_t, vec![i32t, handle_t, i32t]);
        let gd_f = m.function("dx.op.getDimensions", gd_ty, Some(Attr::ReadOnly), false);
        let cas_ty = m.func_ty(i32t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t]);
        let cas_f = m.function("dx.op.atomicCompareExchange.i32", cas_ty, Some(Attr::NoUnwind), false);
        let st_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c0_i8 = m.i8(0);
        let c1_i8 = m.i8(1);
        let c3_i8 = m.i8(3);
        let f = m.bool(false);
        let f0 = m.f32(0);
        let fhalf = m.f32(0.5f32.to_bits());
        let fu = m.undef(f32t);
        let iu = m.undef(i32t);
        let c216 = m.i32(216);
        let c217 = m.i32(217);
        let c218 = m.i32(218);
        let c62 = m.i32(62);
        let c72 = m.i32(72);
        let c79 = m.i32(79);
        let c111 = m.i32(111);
        let c121 = m.i32(121);
        let c123 = m.i32(123);
        let c140 = m.i32(140);

        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let smp_bind = m.aggregate(bind_t, &[c0, c0, c0, c3_i8]);
        let h_uav = m.call(bb, mk_h, vec![c217, uav_bind, c0, f]);
        let h_smp = m.call(bb, mk_h, vec![c217, smp_bind, c0, f]);
        let h_tex_raw = m.call(bb, mk_hp, vec![c218, c0, f, f]);
        let c2 = m.i32(2);
        let p_tex = m.aggregate(props_t, &[c2, c0]);
        let h_tex = m.call(bb, ann, vec![c216, h_tex_raw, p_tex]);

        let lane = m.call(bb, lane_f, vec![c111]);
        let pref = m.call(bb, pref_f, vec![c121, lane, c0_i8, c1_i8]);
        let qx = m.call(bb, quad_f, vec![c123, pref, c0_i8]);
        let smp = m.call(bb, sl_f, vec![c62, h_tex, h_smp, fhalf, fhalf, fu, fu, iu, iu, iu, f0]);
        let r0 = m.extract(bb, smp, 0);
        let r0i = m.cast(bb, Cast::Bitcast, r0, i32t);
        let dims = m.call(bb, gd_f, vec![c72, h_tex, c0]);
        let w = m.extract(bb, dims, 0);
        let old = m.call(bb, cas_f, vec![c79, h_uav, c0, iu, iu, c0, w]);
        let sum0 = m.bin(bb, Bin::Add, qx, old);
        let sum = m.bin(bb, Bin::Add, sum0, r0i);
        let off = m.bin(bb, Bin::Mul, lane, c4);
        let _ = m.call(bb, st_f, vec![c140, h_uav, off, iu, sum, iu, iu, iu, c1_i8, c4]);
        m.terminate(bb, Term::Ret);

        let slots = vec![
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 },
            TopAbSlot::StaticSamplersTable { byte_offset: 8 },
        ];
        let bc = lower_compute_module(&m, [32, 1, 1], &slots).expect("should lower Tier-2 compute");
        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        if std::path::Path::new(dis).exists() {
            let tmp = std::env::temp_dir().join("hayt-air-tier2-unit.bc");
            std::fs::write(&tmp, &bc).unwrap();
            let out = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
            let _ = std::fs::remove_file(&tmp);
            assert!(out.status.success(), "llvm-dis failed: {}", String::from_utf8_lossy(&out.stderr));
            let txt = String::from_utf8_lossy(&out.stdout);
            assert!(txt.contains("air.thread_index_in_simdgroup"));
            assert!(txt.contains("air.simd_prefix_exclusive_sum.u.i32"));
            assert!(txt.contains("air.quad_shuffle_xor.u.i32"));
            assert!(txt.contains("air.sample_texture_2d.v4f32"));
            assert!(
                txt.contains("<2 x i32> zeroinitializer"),
                "sample_texture_2d should pass zeroinitializer offset:\n{txt}"
            );
            assert!(
                txt.contains("convergent nounwind memory(argmem: read)"),
                "sample_texture_2d should carry convergent nounwind memory(argmem: read):\n{txt}"
            );
            assert!(txt.contains("air.is_null_texture_2d"));
            assert!(txt.contains("air.atomic.global.cmpxchg.weak.i32"));
            // sampleLevel (62) adds the sampler's MipLODBias to its level: the texture's Slot16+8 min-LOD clamp
            // and the sampler's Slot16+8 bias are both loaded.
            let lod_loads = txt.matches("load float, ptr addrspace(2)").count();
            assert_eq!(lod_loads, 2, "expected the texture min-LOD and the sampler bias, got {lod_loads}:\n{txt}");
            assert!(
                txt.contains("i64 33554432"),
                "texture heap load should use split texture-half offset:\n{txt}"
            );
        }
    }

    /// A pixel shader that writes `SV_Target` = (z, 0, 0, 1) of its raster
    /// depth `z` and a depth output of `kind` (17 `SV_Depth`, 18
    /// `SV_DepthLessEqual`, 19 `SV_DepthGreaterEqual`) = `z + offset`.
    fn build_ps_depth(kind: u8, offset: f32) -> Vec<u8> {
        use super::super::metallib::StageKind;
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let void_t = m.void();
        let bb = m.new_block();
        let li_ty = m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_f = m.function("dx.op.loadInput.f32", li_ty, Some(Attr::ReadNone), false);
        let so_ty = m.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t]);
        let so_f = m.function("dx.op.storeOutput.f32", so_ty, Some(Attr::NoUnwind), false);
        let (c0, c1, c4, c5) = (m.i32(0), m.i32(1), m.i32(4), m.i32(5));
        let (b0, b1, b2, b3) = (m.i8(0), m.i8(1), m.i8(2), m.i8(3));
        let (zero, one) = (m.f32(0), m.f32(1.0f32.to_bits()));
        let off = m.f32(offset.to_bits());
        let iu = m.undef(i32t);
        let z = m.call(bb, li_f, vec![c4, c0, c0, b2, iu]);
        let depth = m.bin(bb, Bin::Add, z, off);
        for (col, v) in [(b0, z), (b1, zero), (b2, zero), (b3, one)] {
            let _ = m.call(bb, so_f, vec![c5, c0, c0, col, v]);
        }
        let _ = m.call(bb, so_f, vec![c5, c1, c0, b0, depth]);
        m.terminate(bb, Term::Ret);
        let sig = |name: &str, kind: u8, row: u32, cols: u8| crate::emit::container::SigElement {
            name: name.to_owned(), index: 0, kind, comp: 9, interp: 2, row: Some(row), col: 0, cols,
            usage: (1u8 << cols) - 1, half: false,
        };
        let inputs = [sig("SV_Position", 3, 0, 4)];
        let outputs = [sig("SV_Target", 16, 0, 4), sig("SV_Depth", kind, 1, 1)];
        let spec = GfxSpec { stage: StageKind::Fragment, inputs: &inputs, outputs: &outputs, prims: &[], mesh: None, threads: None, early_depth: false, dual_source: false, hair_order: false };
        let (bc, _) = lower_graphics_module(&m, &spec, &[]).expect("lower depth PS");
        super::super::metallib::build_mtlb_for(&bc, "main", StageKind::Fragment)
    }

    /// SampleLevel(2) of heap texture 0 and SampleCmpLevelZero(0.25) of heap texture 1, both through static
    /// sampler 0, to root UAV 0: the program `tools/tests/sample-lod.sh` runs on the GPU.
    #[test]
    #[ignore]
    fn air_sample_lod_dump_fixture() {
        let dir = std::path::PathBuf::from(std::env::var("HAYT_AIR_DUMP_DIR").expect("HAYT_AIR_DUMP_DIR unset"));
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let f32t = m.float();
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let res_f32 = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let void_t = m.void();
        let bb = m.new_block();
        let ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", ty, Some(Attr::ReadNone), false);
        let ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let mk_hp = m.function("dx.op.createHandleFromHeap", ty, Some(Attr::ReadNone), false);
        let ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann = m.function("dx.op.annotateHandle", ty, Some(Attr::ReadNone), false);
        let ty = m.func_ty(res_f32, vec![i32t, handle_t, handle_t, f32t, f32t, f32t, f32t, i32t, i32t, i32t, f32t]);
        let sl_f = m.function("dx.op.sampleLevel.f32", ty, Some(Attr::ReadOnly), false);
        let lz_f = m.function("dx.op.sampleCmpLevelZero.f32", ty, Some(Attr::ReadOnly), false);
        let ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m.function("dx.op.rawBufferStore.i32", ty, Some(Attr::NoUnwind), false);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c4 = m.i32(4);
        let c1_i8 = m.i8(1);
        let c3_i8 = m.i8(3);
        let f = m.bool(false);
        let half = m.f32(0.5f32.to_bits());
        let two = m.f32(2.0f32.to_bits());
        let quarter = m.f32(0.25f32.to_bits());
        let fu = m.undef(f32t);
        let iu = m.undef(i32t);
        let c62 = m.i32(62);
        let c65 = m.i32(65);
        let c140 = m.i32(140);
        let c216 = m.i32(216);
        let c217 = m.i32(217);
        let c218 = m.i32(218);
        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let smp_bind = m.aggregate(bind_t, &[c0, c0, c0, c3_i8]);
        let h_uav = m.call(bb, mk_h, vec![c217, uav_bind, c0, f]);
        let h_smp = m.call(bb, mk_h, vec![c217, smp_bind, c0, f]);
        let p_tex = m.aggregate(props_t, &[c2, c0]);
        let mut tex = [c0; 2];
        for (k, idx) in [c0, c1].into_iter().enumerate() {
            let raw = m.call(bb, mk_hp, vec![c218, idx, f, f]);
            tex[k] = m.call(bb, ann, vec![c216, raw, p_tex]);
        }
        let a = m.call(bb, sl_f, vec![c62, tex[0], h_smp, half, half, fu, fu, iu, iu, iu, two]);
        let b = m.call(bb, lz_f, vec![c65, tex[1], h_smp, half, half, fu, fu, iu, iu, iu, quarter]);
        for (at, r) in [(c0, a), (c4, b)] {
            let v = m.extract(bb, r, 0);
            let v = m.cast(bb, Cast::Bitcast, v, i32t);
            let _ = m.call(bb, st_f, vec![c140, h_uav, at, iu, v, iu, iu, iu, c1_i8, c4]);
        }
        m.terminate(bb, Term::Ret);
        let slots = [
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 },
            TopAbSlot::StaticSamplersTable { byte_offset: 8 },
        ];
        let bc = lower_compute_module(&m, [1, 1, 1], &slots).expect("should lower");
        let mtlb = super::super::metallib::build_mtlb(&bc, "main");
        std::fs::write(dir.join("lod.hair"), super::super::metallib::wrap_hair("main", [1, 1, 1], &mtlb)).unwrap();
    }

    /// Writes direct-AIR `MTLB` v2.8 fixture metallibs to `HAYT_AIR_DUMP_DIR`
    /// for live Apple Silicon GPU parity verification (`tools/tests/air-direct.sh`).
    #[test]
    #[ignore]
    fn air_direct_dump_fixture() {
        let dir = std::path::PathBuf::from(
            std::env::var("HAYT_AIR_DUMP_DIR").expect("HAYT_AIR_DUMP_DIR unset"),
        );
        std::fs::create_dir_all(&dir).unwrap();

        // Kernel 1: reads user_data[0] (K), computes out[tid] = (tid * 3 + K) ^ 0x5A, writes root UAV 0.
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let cb_ret_t = m.named_struct("dx.types.CBufRet.i32", vec![i32t, i32t, i32t, i32t]);
        let bb = m.new_block();

        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let cb_ty = m.func_ty(cb_ret_t, vec![i32t, handle_t, i32t]);
        let cb_f = m.function("dx.op.cbufferLoadLegacy.i32", cb_ty, Some(Attr::ReadOnly), false);
        let void_t = m.void();
        let st_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c3 = m.i32(3);
        let c4 = m.i32(4);
        let c5a = m.i32(0x5a);
        let c2_i8 = m.i8(2);
        let c1_i8 = m.i8(1);
        let f = m.bool(false);
        let c217 = m.i32(217);
        let c93 = m.i32(93);
        let c59 = m.i32(59);
        let c140 = m.i32(140);
        let c1 = m.i32(1);
        let cb_bind = m.aggregate(bind_t, &[c0, c0, c0, c2_i8]);
        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_cb = m.call(bb, mk_h, vec![c217, cb_bind, c0, f]);
        let h_uav = m.call(bb, mk_h, vec![c217, uav_bind, c0, f]);
        let tid = m.call(bb, tid_f, vec![c93, c0]);
        let cb = m.call(bb, cb_f, vec![c59, h_cb, c0]);
        let k = m.extract(bb, cb, 0);
        let scaled = m.bin(bb, Bin::Mul, tid, c3);
        let added = m.bin(bb, Bin::Add, scaled, k);
        let mixed = m.bin(bb, Bin::Xor, added, c5a);
        let byte_off = m.bin(bb, Bin::Mul, tid, c4);
        let iu = m.undef(i32t);
        let _ = m.call(bb, st_f, vec![c140, h_uav, byte_off, iu, mixed, iu, iu, iu, c1_i8, c4]);
        m.terminate(bb, Term::Ret);

        let slots = vec![
            TopAbSlot::UserData { dwords: 4 },
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 16 },
        ];
        let bc = lower_compute_module(&m, [64, 1, 1], &slots).expect("lower fixture 1");
        let mtlb = super::super::metallib::build_mtlb(&bc, "main");
        let hair = super::super::metallib::wrap_hair("main", [64, 1, 1], &mtlb);
        std::fs::write(dir.join("alu_root_uav.metallib"), &mtlb).unwrap();
        std::fs::write(dir.join("alu_root_uav.hair"), &hair).unwrap();

        // Kernel 2: FirstbitLo (32) + FirstbitHi (33) + barrier + distinct root SRV t0 / UAV u0.
        let mut m2 = DxModule::default();
        let i32t = m2.int(32);
        let i8t = m2.int(8);
        let i1t = m2.int(1);
        let bind_t = m2.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8p = m2.ptr(i8t);
        let handle_t = m2.named_struct("dx.types.Handle", vec![i8p]);
        let res_ret_i32 = m2.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let void_t = m2.void();
        let bb = m2.new_block();
        let mk_h_ty = m2.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m2.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let tid_ty = m2.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m2.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let ld_ty = m2.func_ty(res_ret_i32, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let ld_f = m2.function("dx.op.rawBufferLoad.i32", ld_ty, Some(Attr::ReadOnly), false);
        let ub_ty = m2.func_ty(i32t, vec![i32t, i32t]);
        let ub_f = m2.function("dx.op.unaryBits.i32", ub_ty, Some(Attr::ReadNone), false);
        let st_ty = m2.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m2.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);
        let bar_ty = m2.func_ty(void_t, vec![i32t, i32t]);
        let bar_f = m2.function("dx.op.barrier", bar_ty, Some(Attr::NoUnwind), false);

        let c0 = m2.i32(0);
        let c1 = m2.i32(1);
        let c4 = m2.i32(4);
        let c8 = m2.i32(8);
        let c32 = m2.i32(32);
        let c33 = m2.i32(33);
        let c80 = m2.i32(80);
        let c93 = m2.i32(93);
        let c139 = m2.i32(139);
        let c140 = m2.i32(140);
        let c217 = m2.i32(217);
        let c0_i8 = m2.i8(0);
        let c1_i8 = m2.i8(1);
        let c3_i8 = m2.i8(3);
        let f = m2.bool(false);
        let iu = m2.undef(i32t);
        let srv_bind = m2.aggregate(bind_t, &[c0, c0, c1, c0_i8]);
        let uav_bind = m2.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_srv = m2.call(bb, mk_h, vec![c217, srv_bind, c0, f]);
        let h_uav = m2.call(bb, mk_h, vec![c217, uav_bind, c0, f]);
        let tid = m2.call(bb, tid_f, vec![c93, c0]);
        let in_off = m2.bin(bb, Bin::Mul, tid, c4);
        let ld = m2.call(bb, ld_f, vec![c139, h_srv, in_off, iu, c1_i8, c4]);
        let val = m2.extract(bb, ld, 0);
        let flo = m2.call(bb, ub_f, vec![c32, val]);
        let fhi = m2.call(bb, ub_f, vec![c33, val]);
        let _ = m2.call(bb, bar_f, vec![c80, c1]);
        let out_off = m2.bin(bb, Bin::Mul, tid, c8);
        let _ = m2.call(bb, st_f, vec![c140, h_uav, out_off, iu, flo, fhi, iu, iu, c3_i8, c4]);
        m2.terminate(bb, Term::Ret);
        let slots2 = vec![
            TopAbSlot::RootPtr { kind: RootKind::Srv, space: 1, register: 0, byte_offset: 0 },
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 8 },
        ];
        let bc2 = lower_compute_module(&m2, [8, 1, 1], &slots2).expect("lower fixture 2");
        std::fs::write(dir.join("firstbit_check.metallib"), super::super::metallib::build_mtlb(&bc2, "main")).unwrap();

        // Kernel 3: Tier-2 wave ops (`waveGetLaneIndex`, `wavePrefixOp`, `quadOp` X) + `atomicCompareExchange.i32` + `f16` (`legacyF32ToF16`/`legacyF16ToF32`/`fma.f16`).
        let mut m3 = DxModule::default();
        let i32t = m3.int(32);
        let i8t = m3.int(8);
        let i1t = m3.int(1);
        let f32t = m3.float();
        let f16t = m3.half();
        let bind_t = m3.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8p = m3.ptr(i8t);
        let handle_t = m3.named_struct("dx.types.Handle", vec![i8p]);
        let void_t = m3.void();
        let bb = m3.new_block();
        let mk_h_ty = m3.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m3.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let lane_ty = m3.func_ty(i32t, vec![i32t]);
        let lane_f = m3.function("dx.op.waveGetLaneIndex", lane_ty, Some(Attr::ReadNone), false);
        let pref_ty = m3.func_ty(i32t, vec![i32t, i32t, i8t, i8t]);
        let pref_f = m3.function("dx.op.wavePrefixOp.i32", pref_ty, Some(Attr::NoUnwind), false);
        let quad_ty = m3.func_ty(i32t, vec![i32t, i32t, i8t]);
        let quad_f = m3.function("dx.op.quadOp.i32", quad_ty, Some(Attr::NoUnwind), false);
        let cas_ty = m3.func_ty(i32t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t]);
        let cas_f = m3.function("dx.op.atomicCompareExchange.i32", cas_ty, Some(Attr::NoUnwind), false);
        let f2h_ty = m3.func_ty(i32t, vec![i32t, f32t]);
        let f2h_f = m3.function("dx.op.legacyF32ToF16", f2h_ty, Some(Attr::ReadNone), false);
        let h2f_ty = m3.func_ty(f32t, vec![i32t, i32t]);
        let h2f_f = m3.function("dx.op.legacyF16ToF32", h2f_ty, Some(Attr::ReadNone), false);
        let fma16_ty = m3.func_ty(f16t, vec![i32t, f16t, f16t, f16t]);
        let fma16_f = m3.function("dx.op.tertiary.f16", fma16_ty, Some(Attr::ReadNone), false);
        let st_ty = m3.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m3.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m3.i32(0);
        let c1 = m3.i32(1);
        let c4 = m3.i32(4);
        let c16 = m3.i32(16);
        let c46 = m3.i32(46);
        let c79 = m3.i32(79);
        let c111 = m3.i32(111);
        let c121 = m3.i32(121);
        let c123 = m3.i32(123);
        let c130 = m3.i32(130);
        let c131 = m3.i32(131);
        let c140 = m3.i32(140);
        let c217 = m3.i32(217);
        let c0_i8 = m3.i8(0);
        let c1_i8 = m3.i8(1);
        let c15_i8 = m3.i8(15);
        let f = m3.bool(false);
        let iu = m3.undef(i32t);
        let uav_bind = m3.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_uav = m3.call(bb, mk_h, vec![c217, uav_bind, c0, f]);
        let lane = m3.call(bb, lane_f, vec![c111]);
        let pref = m3.call(bb, pref_f, vec![c121, lane, c0_i8, c1_i8]);
        let qx = m3.call(bb, quad_f, vec![c123, lane, c0_i8]);
        // Lane 0 CASes offset 0 from 0 -> 777; others see 0 or 777. We store at offset 16 + lane*16.
        let f15 = m3.f32(1.5f32.to_bits());
        let f20 = m3.f32(2.0f32.to_bits());
        let f30 = m3.f32(3.0f32.to_bits());
        let one_f16 = m3.cast(bb, Cast::FpTrunc, f15, f16t);
        let two_f16 = m3.cast(bb, Cast::FpTrunc, f20, f16t);
        let three_f16 = m3.cast(bb, Cast::FpTrunc, f30, f16t);
        let hres = m3.call(bb, fma16_f, vec![c46, two_f16, three_f16, one_f16]); // 7.5
        let f32r = m3.cast(bb, Cast::FpExt, hres, f32t);
        let hbits = m3.call(bb, f2h_f, vec![c130, f32r]);
        let fback = m3.call(bb, h2f_f, vec![c131, hbits]);
        let iback = m3.cast(bb, Cast::FpToUi, fback, i32t); // 7
        let c_777 = m3.i32(777);
        let _old = m3.call(bb, cas_f, vec![c79, h_uav, c0, iu, iu, c0, c_777]);
        let l16 = m3.bin(bb, Bin::Mul, lane, c16);
        let out_off = m3.bin(bb, Bin::Add, c16, l16);
        let _ = m3.call(bb, st_f, vec![c140, h_uav, out_off, iu, lane, pref, qx, iback, c15_i8, c4]);
        m3.terminate(bb, Term::Ret);
        let slots3 = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        let bc3 = lower_compute_module(&m3, [32, 1, 1], &slots3).expect("lower fixture 3 (wave+cas+f16)");
        std::fs::write(dir.join("tier2_wave_cas_f16.metallib"), super::super::metallib::build_mtlb(&bc3, "main")).unwrap();

        // Kernel 4: Tier-2 texture sampleLevel (heap sampler + static sampler table) + getDimensions (valid + null).
        let mut m4 = DxModule::default();
        let i32t = m4.int(32);
        let i8t = m4.int(8);
        let i1t = m4.int(1);
        let f32t = m4.float();
        let bind_t = m4.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_t = m4.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let i8p = m4.ptr(i8t);
        let handle_t = m4.named_struct("dx.types.Handle", vec![i8p]);
        let res_f32 = m4.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let dims_t = m4.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let void_t = m4.void();
        let bb = m4.new_block();
        let mk_h_ty = m4.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m4.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let mk_hp_ty = m4.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let mk_hp = m4.function("dx.op.createHandleFromHeap", mk_hp_ty, Some(Attr::ReadNone), false);
        let ann_ty = m4.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann = m4.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let sl_ty = m4.func_ty(res_f32, vec![i32t, handle_t, handle_t, f32t, f32t, f32t, f32t, i32t, i32t, i32t, f32t]);
        let sl_f = m4.function("dx.op.sampleLevel.f32", sl_ty, Some(Attr::ReadOnly), false);
        let gd_ty = m4.func_ty(dims_t, vec![i32t, handle_t, i32t]);
        let gd_f = m4.function("dx.op.getDimensions", gd_ty, Some(Attr::ReadOnly), false);
        let st_ty = m4.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m4.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m4.i32(0);
        let c1 = m4.i32(1);
        let c2 = m4.i32(2);
        let c4 = m4.i32(4);
        let c16 = m4.i32(16);
        let c62 = m4.i32(62);
        let c72 = m4.i32(72);
        let c140 = m4.i32(140);
        let c216 = m4.i32(216);
        let c217 = m4.i32(217);
        let c218 = m4.i32(218);
        let c1_i8 = m4.i8(1);
        let c3_i8 = m4.i8(3);
        let c15_i8 = m4.i8(15);
        let f = m4.bool(false);
        let tr = m4.bool(true);
        let f0 = m4.f32(0);
        let fhalf = m4.f32(0.5f32.to_bits());
        let fu = m4.undef(f32t);
        let iu = m4.undef(i32t);

        let uav_bind = m4.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let smp_bind = m4.aggregate(bind_t, &[c0, c0, c0, c3_i8]);
        let h_uav = m4.call(bb, mk_h, vec![c217, uav_bind, c0, f]);
        let h_st_smp = m4.call(bb, mk_h, vec![c217, smp_bind, c0, f]);
        let h_hp_smp = m4.call(bb, mk_hp, vec![c218, c0, tr, f]);
        let p_tex = m4.aggregate(props_t, &[c2, c0]);
        let h_t0_r = m4.call(bb, mk_hp, vec![c218, c0, f, f]);
        let h_t0 = m4.call(bb, ann, vec![c216, h_t0_r, p_tex]);
        let h_t1_r = m4.call(bb, mk_hp, vec![c218, c1, f, f]);
        let h_t1 = m4.call(bb, ann, vec![c216, h_t1_r, p_tex]);

        let s_st = m4.call(bb, sl_f, vec![c62, h_t0, h_st_smp, fhalf, fhalf, fu, fu, iu, iu, iu, f0]);
        let s_hp = m4.call(bb, sl_f, vec![c62, h_t0, h_hp_smp, fhalf, fhalf, fu, fu, iu, iu, iu, f0]);
        let e0 = m4.extract(bb, s_st, 0);
        let e1 = m4.extract(bb, s_hp, 1);
        let r0 = m4.cast(bb, Cast::Bitcast, e0, i32t);
        let r1 = m4.cast(bb, Cast::Bitcast, e1, i32t);
        let d0 = m4.call(bb, gd_f, vec![c72, h_t0, c0]);
        let d1 = m4.call(bb, gd_f, vec![c72, h_t1, c0]);
        let w0 = m4.extract(bb, d0, 0);
        let h0 = m4.extract(bb, d0, 1);
        let w1 = m4.extract(bb, d1, 0); // null texture -> 0
        let m0 = m4.extract(bb, d0, 3);
        let _ = m4.call(bb, st_f, vec![c140, h_uav, c0, iu, r0, r1, w0, h0, c15_i8, c4]);
        let _ = m4.call(bb, st_f, vec![c140, h_uav, c16, iu, w1, m0, iu, iu, c3_i8, c4]);
        m4.terminate(bb, Term::Ret);
        let slots4 = vec![
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 },
            TopAbSlot::StaticSamplersTable { byte_offset: 8 },
        ];
        let bc4 = lower_compute_module(&m4, [1, 1, 1], &slots4).expect("lower fixture 4 (tex+smp+dims)");
        std::fs::write(dir.join("tier2_tex_smp_dims.metallib"), super::super::metallib::build_mtlb(&bc4, "main")).unwrap();

        // Kernel 5: heap buffer bounds check (in-bounds, OOB, null slot) + texture min_lod clamp (`Slot16 + 8`).
        let mut m5 = DxModule::default();
        let i32t = m5.int(32);
        let i8t = m5.int(8);
        let i1t = m5.int(1);
        let f32t = m5.float();
        let bind_t = m5.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_t = m5.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let i8p = m5.ptr(i8t);
        let handle_t = m5.named_struct("dx.types.Handle", vec![i8p]);
        let res_i32 = m5.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let res_f32 = m5.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let void_t = m5.void();
        let bb = m5.new_block();
        let mk_h_ty = m5.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m5.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let mk_hp_ty = m5.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let mk_hp = m5.function("dx.op.createHandleFromHeap", mk_hp_ty, Some(Attr::ReadNone), false);
        let ann_ty = m5.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann = m5.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let ld_ty = m5.func_ty(res_i32, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let ld_f = m5.function("dx.op.rawBufferLoad.i32", ld_ty, Some(Attr::ReadOnly), false);
        let sl_ty = m5.func_ty(res_f32, vec![i32t, handle_t, handle_t, f32t, f32t, f32t, f32t, i32t, i32t, i32t, f32t]);
        let sl_f = m5.function("dx.op.sampleLevel.f32", sl_ty, Some(Attr::ReadOnly), false);
        let st_ty = m5.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m5.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m5.i32(0);
        let c1 = m5.i32(1);
        let c2 = m5.i32(2);
        let c4 = m5.i32(4);
        let c8 = m5.i32(8);
        let c11 = m5.i32(11);
        let c62 = m5.i32(62);
        let c139 = m5.i32(139);
        let c140 = m5.i32(140);
        let c216 = m5.i32(216);
        let c217 = m5.i32(217);
        let c218 = m5.i32(218);
        let c1_i8 = m5.i8(1);
        let c15_i8 = m5.i8(15);
        let f = m5.bool(false);
        let tr = m5.bool(true);
        let f0 = m5.f32(0);
        let fhalf = m5.f32(0.5f32.to_bits());
        let fu = m5.undef(f32t);
        let iu = m5.undef(i32t);

        let uav_bind = m5.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_uav = m5.call(bb, mk_h, vec![c217, uav_bind, c0, f]);
        let p_buf = m5.aggregate(props_t, &[c11, c0]);
        let p_tex = m5.aggregate(props_t, &[c2, c0]);
        let hb0_r = m5.call(bb, mk_hp, vec![c218, c0, f, f]);
        let hb0 = m5.call(bb, ann, vec![c216, hb0_r, p_buf]);
        let hb1_r = m5.call(bb, mk_hp, vec![c218, c1, f, f]);
        let hb1 = m5.call(bb, ann, vec![c216, hb1_r, p_buf]);
        let ht2_r = m5.call(bb, mk_hp, vec![c218, c2, f, f]);
        let ht2 = m5.call(bb, ann, vec![c216, ht2_r, p_tex]);
        let hs = m5.call(bb, mk_hp, vec![c218, c0, tr, f]);

        let in_b = m5.call(bb, ld_f, vec![c139, hb0, c0, iu, c1_i8, c4]);
        let oob = m5.call(bb, ld_f, vec![c139, hb0, c8, iu, c1_i8, c4]);
        let nul = m5.call(bb, ld_f, vec![c139, hb1, c0, iu, c1_i8, c4]);
        let smp = m5.call(bb, sl_f, vec![c62, ht2, hs, fhalf, fhalf, fu, fu, iu, iu, iu, f0]);
        let v_in = m5.extract(bb, in_b, 0);
        let v_oob = m5.extract(bb, oob, 0);
        let v_nul = m5.extract(bb, nul, 0);
        let v_lod_f = m5.extract(bb, smp, 0);
        let v_lod = m5.cast(bb, Cast::Bitcast, v_lod_f, i32t);
        let _ = m5.call(bb, st_f, vec![c140, h_uav, c0, iu, v_in, v_oob, v_nul, v_lod, c15_i8, c4]);
        m5.terminate(bb, Term::Ret);
        let slots5 = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        let bc5 = lower_compute_module(&m5, [1, 1, 1], &slots5).expect("lower fixture 5 (bounds+minlod)");
        std::fs::write(dir.join("tier2_bounds_minlod.metallib"), super::super::metallib::build_mtlb(&bc5, "main")).unwrap();

        // Kernel 6 (Tier-3 inline ray query): traces ray from origin (0,0,-1) + (tid*10,0,0) toward +Z
        // against a single triangle at z=0 with contrib=0x1234, user_id=77, prim=0, geom=0.
        // Writes 8 dwords per thread: [status, t_bits, u_bits, v_bits, front, inst_idx, inst_id, contrib].
        // Stepped as a query, taken whole by the intersector, and the same
        // ending at the first hit (one triangle: the same answer).
        for (name, flags) in [("tier3_ray_query.metallib", 0), ("tier3_ray_intersect.metallib", crate::emit::queries::WHOLE_WALK), ("tier3_ray_first.metallib", crate::emit::queries::WHOLE_WALK | 0x04)] {
            let mut m6 = DxModule::default();
            let i32t = m6.int(32);
            let i8t = m6.int(8);
            let i1t = m6.int(1);
            let f32t = m6.float();
            let void_t = m6.void();
            let bind_t = m6.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let i8p = m6.ptr(i8t);
            let handle_t = m6.named_struct("dx.types.Handle", vec![i8p]);
            let bb0 = m6.new_block();
            let bb_step = m6.new_block();
            let bb_done = m6.new_block();

            let mk_h_ty = m6.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
            let mk_h = m6.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
            let tid_ty = m6.func_ty(i32t, vec![i32t, i32t]);
            let tid_f = m6.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
            let alloc_ty = m6.func_ty(i32t, vec![i32t, i32t]);
            let alloc_rq = m6.function("dx.op.allocateRayQuery", alloc_ty, Some(Attr::NoUnwind), false);
            let trace_ty = m6.func_ty(void_t, vec![i32t, i32t, handle_t, i32t, i32t, f32t, f32t, f32t, f32t, f32t, f32t, f32t, f32t]);
            let trace_rq = m6.function("dx.op.rayQuery_TraceRayInline", trace_ty, Some(Attr::NoUnwind), false);
            let proc_ty = m6.func_ty(i1t, vec![i32t, i32t]);
            let proceed_rq = m6.function("dx.op.rayQuery_Proceed.i1", proc_ty, Some(Attr::NoUnwind), false);
            let sti32_ty = m6.func_ty(i32t, vec![i32t, i32t]);
            let st_i32 = m6.function("dx.op.rayQuery_StateScalar.i32", sti32_ty, Some(Attr::ReadOnly), false);
            let sti1_ty = m6.func_ty(i1t, vec![i32t, i32t]);
            let st_i1 = m6.function("dx.op.rayQuery_StateScalar.i1", sti1_ty, Some(Attr::ReadOnly), false);
            let stf32_ty = m6.func_ty(f32t, vec![i32t, i32t]);
            let st_f32 = m6.function("dx.op.rayQuery_StateScalar.f32", stf32_ty, Some(Attr::ReadOnly), false);
            let stvec_ty = m6.func_ty(f32t, vec![i32t, i32t, i8t]);
            let st_vec = m6.function("dx.op.rayQuery_StateVector.f32", stvec_ty, Some(Attr::ReadOnly), false);
            let st_ty = m6.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
            let st_f = m6.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

            let c0 = m6.i32(0);
            let walk = m6.i32(flags);
            let c1 = m6.i32(1);
            let c4 = m6.i32(4);
            let c16 = m6.i32(16);
            let c32 = m6.i32(32);
            let c93 = m6.i32(93);
            let c140 = m6.i32(140);
            let c178 = m6.i32(178);
            let c179 = m6.i32(179);
            let c180 = m6.i32(180);
            let c184 = m6.i32(184);
            let c192 = m6.i32(192);
            let c194 = m6.i32(194);
            let c200 = m6.i32(200);
            let c207 = m6.i32(207);
            let c208 = m6.i32(208);
            let c215 = m6.i32(215);
            let c217 = m6.i32(217);
            let c255 = m6.i32(0xff);
            let c0_i8 = m6.i8(0);
            let c1_i8 = m6.i8(1);
            let c15_i8 = m6.i8(15);
            let f = m6.bool(false);
            let iu = m6.undef(i32t);
            let f0 = m6.f32(0);
            let f1 = m6.f32(1.0f32.to_bits());
            let fm1 = m6.f32((-1.0f32).to_bits());
            let f10 = m6.f32(10.0f32.to_bits());
            let f001 = m6.f32(0.01f32.to_bits());
            let f100 = m6.f32(100.0f32.to_bits());

            let rtas_bind = m6.aggregate(bind_t, &[c0, c0, c1, c0_i8]);
            let uav_bind = m6.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
            let h_rtas = m6.call(bb0, mk_h, vec![c217, rtas_bind, c0, f]);
            let h_uav = m6.call(bb0, mk_h, vec![c217, uav_bind, c0, f]);
            let tid = m6.call(bb0, tid_f, vec![c93, c0]);
            let tid_f32 = m6.cast(bb0, Cast::UiToFp, tid, f32t);
            let ox = m6.bin(bb0, Bin::Mul, tid_f32, f10);
            let rq = m6.call(bb0, alloc_rq, vec![c178, walk]);
            let _ = m6.call(bb0, trace_rq, vec![c179, rq, h_rtas, c0, c255, ox, f0, fm1, f001, f0, f0, f1, f100]);
            m6.terminate(bb0, Term::Br(bb_step));

            let more = m6.call(bb_step, proceed_rq, vec![c180, rq]);
            m6.terminate(bb_step, Term::CondBr(more, bb_step, bb_done));

            let status = m6.call(bb_done, st_i32, vec![c184, rq]);
            let t_f = m6.call(bb_done, st_f32, vec![c200, rq]);
            let u_f = m6.call(bb_done, st_vec, vec![c194, rq, c0_i8]);
            let v_f = m6.call(bb_done, st_vec, vec![c194, rq, c1_i8]);
            let ff_b = m6.call(bb_done, st_i1, vec![c192, rq]);
            let inst_idx = m6.call(bb_done, st_i32, vec![c207, rq]);
            let inst_id = m6.call(bb_done, st_i32, vec![c208, rq]);
            let contrib = m6.call(bb_done, st_i32, vec![c215, rq]);
            let t_i = m6.cast(bb_done, Cast::Bitcast, t_f, i32t);
            let u_i = m6.cast(bb_done, Cast::Bitcast, u_f, i32t);
            let v_i = m6.cast(bb_done, Cast::Bitcast, v_f, i32t);
            let ff_i = m6.cast(bb_done, Cast::ZExt, ff_b, i32t);
            let base_off = m6.bin(bb_done, Bin::Mul, tid, c32);
            let off1 = m6.bin(bb_done, Bin::Add, base_off, c16);
            let _ = m6.call(bb_done, st_f, vec![c140, h_uav, base_off, iu, status, t_i, u_i, v_i, c15_i8, c4]);
            let _ = m6.call(bb_done, st_f, vec![c140, h_uav, off1, iu, ff_i, inst_idx, inst_id, contrib, c15_i8, c4]);
            m6.terminate(bb_done, Term::Ret);
            let slots6 = vec![
                TopAbSlot::RootPtr { kind: RootKind::Srv, space: 1, register: 0, byte_offset: 0 },
                TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 8 },
            ];
            let bc6 = lower_compute_module(&m6, [2, 1, 1], &slots6).expect("lower fixture 6");
            std::fs::write(dir.join(name), super::super::metallib::build_mtlb(&bc6, "main")).unwrap();
        }

        // Graphics fixtures: VS (fullscreen tri w=2 from SV_VertexID) + PS (reads 2 attrs + SV_Position.w, leaves alpha unwritten) + MS (2 attrs).
        let (vs_bc, ps_bc, ms_bc, ms_json) = build_gfx_test_modules();
        assert!(ms_json.contains("\"num_threads\":[1,1,1]"), "mesh json missing num_threads: {ms_json}");
        std::fs::write(dir.join("gfx_vs.metallib"), super::super::metallib::build_mtlb_for(&vs_bc, "main", super::super::metallib::StageKind::Vertex)).unwrap();
        std::fs::write(dir.join("gfx_ps.metallib"), super::super::metallib::build_mtlb_for(&ps_bc, "main", super::super::metallib::StageKind::Fragment)).unwrap();
        std::fs::write(dir.join("gfx_ms.metallib"), super::super::metallib::build_mtlb_for(&ms_bc, "main", super::super::metallib::StageKind::Mesh)).unwrap();
        // Conservative depth (`tools/tests/air-direct.sh`): each bound, the same
        // program with an unbounded output, and the bound given the wrong way
        // round (only timed).
        for (name, kind, offset) in [
            ("depth_le", 18, -0.2f32),
            ("depth_ge", 19, 0.2),
            ("depth_any_le", 17, -0.2),
            ("depth_any_ge", 17, 0.2),
            ("depth_swapped_le", 19, -0.2),
            ("depth_swapped_ge", 18, 0.2),
        ] {
            std::fs::write(dir.join(format!("{name}.metallib")), build_ps_depth(kind, offset)).unwrap();
        }

        let ps_ff_pad_bc = build_ps_ff_pad_module();
        std::fs::write(dir.join("gfx_ps_ff_pad.metallib"), super::super::metallib::build_mtlb_for(&ps_ff_pad_bc, "main", super::super::metallib::StageKind::Fragment)).unwrap();

        // Kernel 7 (M6): bounds_check=false, threadId.i32, lazy cbufferLoadLegacy lane 2,
        // constant-index heap buffer reused across a 4-iter loop (no sampler heap):
        // - <4 x i32> load/store at non-16-aligned byte offset 4 (align 4)
        // - <3 x i32> (mask 0x7) at exact last 12 bytes of a 28-byte buffer (offset 16)
        // - <2 x i32> (mask 0x6) middle lanes
        // - <2 x i64> (mask 0x3) at offset 8 (align 8)
        let m6_bc = build_m6_lean_vec_hoist_module().0;
        std::fs::write(dir.join("m6_lean_vec_hoist.metallib"), super::super::metallib::build_mtlb(&m6_bc, "main")).unwrap();

        // Mesh shader using dx.op.threadId.i32(0) to verify air.thread_position_in_grid on live Metal air.mesh.
        let ms_tid_bc = build_ms_tid_module();
        std::fs::write(dir.join("gfx_ms_tid.metallib"), super::super::metallib::build_mtlb_for(&ms_tid_bc, "main", super::super::metallib::StageKind::Mesh)).unwrap();

        // M7: 2,048-thread native 64-bit/32-bit texture & global atomic contention test.
        let m7_cs_bc = build_m7_tex_atomic64_contention_module();
        std::fs::write(dir.join("m7_tex_atomic64_contention.metallib"), super::super::metallib::build_mtlb(&m7_cs_bc, "main")).unwrap();

        // M7: bindless fragment 64-bit RG32Uint texture umax + helper-lane suppression test.
        let m7_ps_bc = build_m7_frag_tex_atomic64_module();
        std::fs::write(dir.join("m7_frag_tex_atomic64.metallib"), super::super::metallib::build_mtlb_for(&m7_ps_bc, "main", super::super::metallib::StageKind::Fragment)).unwrap();

        // M8: live Metal GPU parity checks for !invariant.load + LICM + pre-clamped heap idx,
        // narrowed native half ALU, and live-range shrinking / remat across air.wg.barrier.
        let m8_licm_bc = build_m8_invariant_licm_noclamp_module();
        std::fs::write(dir.join("m8_invariant_licm_noclamp.metallib"), super::super::metallib::build_mtlb(&m8_licm_bc, "main")).unwrap();
        let m8_half_bc = build_m8_half_narrow_alu_module();
        std::fs::write(dir.join("m8_half_narrow_alu.metallib"), super::super::metallib::build_mtlb(&m8_half_bc, "main")).unwrap();
        let m8_bar_bc = build_m8_live_range_shrink_barrier_module();
        std::fs::write(dir.join("m8_live_range_shrink_barrier.metallib"), super::super::metallib::build_mtlb(&m8_bar_bc, "main")).unwrap();

        // Phase C2: FirstbitShi (34) + dot4AddPacked.i32 (163), Texture1D/1DArray + buf/tbuf getDimensions,
        // fragment calculateLOD + dual-source blend, and fused rectangle_gs mesh shader.
        let c2_bits_bc = build_c2_bits_and_dot4_module();
        std::fs::write(dir.join("c2_bits_dot4.metallib"), super::super::metallib::build_mtlb(&c2_bits_bc, "main")).unwrap();
        let c2_tex1d_gd_bc = build_c2_tex1d_and_getdim_module();
        std::fs::write(dir.join("c2_tex1d_getdim.metallib"), super::super::metallib::build_mtlb(&c2_tex1d_gd_bc, "main")).unwrap();
        let c2_lod_dual_bc = build_c2_frag_lod_dual_module();
        std::fs::write(dir.join("c2_frag_lod_dual.metallib"), super::super::metallib::build_mtlb_for(&c2_lod_dual_bc, "main", super::super::metallib::StageKind::Fragment)).unwrap();
        let c2_fused_rect_bc = build_c2_fused_rect_mesh_module();
        std::fs::write(dir.join("c2_fused_rect_mesh.metallib"), super::super::metallib::build_mtlb_for(&c2_fused_rect_bc, "main", super::super::metallib::StageKind::Mesh)).unwrap();
        let c2_lut_bc = build_c2_const_global_table_module();
        std::fs::write(dir.join("c2_const_table.metallib"), super::super::metallib::build_mtlb(&c2_lut_bc, "main")).unwrap();
        let c2_hphi_bc = build_c2_handle_phi_module();
        std::fs::write(dir.join("c2_handle_phi.metallib"), super::super::metallib::build_mtlb(&c2_hphi_bc, "main")).unwrap();

        let d1_coal_bc = build_d1_coalesce_module();
        std::fs::write(dir.join("d1_coalesce_loads.metallib"), super::super::metallib::build_mtlb(&d1_coal_bc, "main")).unwrap();
        let d1_coal_stress_bc = build_d1_coalesce_stress_module();
        std::fs::write(dir.join("d1_coalesce_stress.metallib"), super::super::metallib::build_mtlb(&d1_coal_stress_bc, "main")).unwrap();
        let (d1_ms_h_bc, d1_ms_ps_h_bc) = build_d1_half_ms_ps_modules();
        std::fs::write(dir.join("d1_half_ms.metallib"), super::super::metallib::build_mtlb_for(&d1_ms_h_bc, "main", super::super::metallib::StageKind::Mesh)).unwrap();
        std::fs::write(dir.join("d1_half_ms_ps.metallib"), super::super::metallib::build_mtlb_for(&d1_ms_ps_h_bc, "main", super::super::metallib::StageKind::Fragment)).unwrap();
        let (d1_vs_h_bc, d1_ps_h_bc) = build_d1_half_varyings_modules();
        std::fs::write(dir.join("d1_half_vs.metallib"), super::super::metallib::build_mtlb_for(&d1_vs_h_bc, "main", super::super::metallib::StageKind::Vertex)).unwrap();
        std::fs::write(dir.join("d1_half_ps.metallib"), super::super::metallib::build_mtlb_for(&d1_ps_h_bc, "main", super::super::metallib::StageKind::Fragment)).unwrap();
        let d1_rne_bc = build_d1_f16_rne_module();
        std::fs::write(dir.join("d1_f16_rne_exact.metallib"), super::super::metallib::build_mtlb(&d1_rne_bc, "main")).unwrap();

        // Batch 1: raw-buffer view-end bounds (getDimensions + dynamic rawBufferLoad) and texturecube_array.
        let b1_ve_bc = build_b1_view_ends_module();
        std::fs::write(dir.join("b1_view_ends.metallib"), super::super::metallib::build_mtlb(&b1_ve_bc, "main")).unwrap();
        let b1_ca_bc = build_b1_cube_array_module();
        std::fs::write(dir.join("b1_cube_array.metallib"), super::super::metallib::build_mtlb(&b1_ca_bc, "main")).unwrap();
        let bv4_bc = build_bounds_vec4_load_module();
        std::fs::write(dir.join("bounds_vec4_load.metallib"), super::super::metallib::build_mtlb(&bv4_bc, "main")).unwrap();

        // Apple 7/8 OIT TBDR raster-order-group 64-bit umax stress fixture.
        let (rog_vs_bc, rog_ps_bc) = build_rog_64layer_modules();
        std::fs::write(dir.join("rog_64layer_vs.metallib"), super::super::metallib::build_mtlb_for(&rog_vs_bc, "main", super::super::metallib::StageKind::Vertex)).unwrap();
        std::fs::write(dir.join("rog_64layer_ps.metallib"), super::super::metallib::build_mtlb_for(&rog_ps_bc, "main", super::super::metallib::StageKind::Fragment)).unwrap();
    }

    fn build_rog_64layer_modules() -> (Vec<u8>, Vec<u8>) {
        use crate::emit::container::SigElement;
        use super::super::metallib::StageKind;
        let mk_sig = |name: &str, index: u32, kind: u8, comp: u8, cols: u8, interp: u8| SigElement {
            name: name.to_owned(), index, kind, comp, interp, row: Some(index), col: 0, cols, usage: (1u8 << cols) - 1, half: false,
        };

        // VS: fullscreen triangle from SV_VertexID, passing SV_InstanceID as flat uint user varying `layer`.
        let mut vs = DxModule::default();
        let i32t = vs.int(32);
        let f32t = vs.float();
        let i8t = vs.int(8);
        let void_t = vs.void();
        let bb = vs.new_block();
        let li_ty = vs.func_ty(i32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_f = vs.function("dx.op.loadInput.i32", li_ty, Some(Attr::ReadNone), false);
        let so_ty = vs.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t]);
        let so_f = vs.function("dx.op.storeOutput.f32", so_ty, Some(Attr::NoUnwind), false);
        let soi_ty = vs.func_ty(void_t, vec![i32t, i32t, i32t, i8t, i32t]);
        let soi_f = vs.function("dx.op.storeOutput.i32", soi_ty, Some(Attr::NoUnwind), false);
        let c0 = vs.i32(0);
        let c1 = vs.i32(1);
        let c2 = vs.i32(2);
        let c4 = vs.i32(4);
        let c5 = vs.i32(5);
        let b0 = vs.i8(0);
        let b1 = vs.i8(1);
        let b2 = vs.i8(2);
        let b3 = vs.i8(3);
        let iu = vs.undef(i32t);
        let vid = vs.call(bb, li_f, vec![c4, c0, c0, b0, iu]);
        let iid = vs.call(bb, li_f, vec![c4, c1, c0, b0, iu]);
        // x = (vid == 2) ? 3.0 : -1.0, y = (vid == 1) ? 3.0 : -1.0
        let is2 = vs.cmp(bb, 32, vid, c2);
        let is1 = vs.cmp(bb, 32, vid, c1);
        let fm1 = vs.f32((-1.0f32).to_bits());
        let f3 = vs.f32(3.0f32.to_bits());
        let f0 = vs.f32(0.0f32.to_bits());
        let f1 = vs.f32(1.0f32.to_bits());
        let px = vs.select(bb, is2, f3, fm1);
        let py = vs.select(bb, is1, f3, fm1);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b0, px]);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b1, py]);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b2, f0]);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b3, f1]);
        let _ = vs.call(bb, soi_f, vec![c5, c1, c0, b0, iid]);
        vs.terminate(bb, Term::Ret);
        let vs_in = [mk_sig("SV_VertexID", 0, 1, 5, 1, 0), mk_sig("SV_InstanceID", 0, 2, 5, 1, 0)];
        let vs_out = [mk_sig("SV_Position", 0, 3, 9, 4, 0), mk_sig("TEXCOORD", 0, 0, 5, 1, 1)];
        let vs_spec = GfxSpec { stage: StageKind::Vertex, inputs: &vs_in, outputs: &vs_out, prims: &[], mesh: None, threads: None, early_depth: false, dual_source: false, hair_order: false };
        let vs_bc = lower_graphics_module(&vs, &vs_spec, &[]).expect("lower rog vs").0;

        // PS: computes deterministic non-monotonic 64-bit value from (x, y, layer) and writes RG32Uint UAV slot 0 via ROG umax.
        let mut ps = DxModule::default();
        let i32t = ps.int(32);
        let i64t = ps.int(64);
        let f32t = ps.float();
        let i8t = ps.int(8);
        let i1t = ps.int(1);
        let i8p = ps.ptr(i8t);
        let handle_t = ps.named_struct("dx.types.Handle", vec![i8p]);
        let prop_t = ps.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bb = ps.new_block();
        let lif_ty = ps.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let lif_f = ps.function("dx.op.loadInput.f32", lif_ty, Some(Attr::ReadNone), false);
        let lii_ty = ps.func_ty(i32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let lii_f = ps.function("dx.op.loadInput.i32", lii_ty, Some(Attr::ReadNone), false);
        let fh_ty = ps.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let fh_f = ps.function("dx.op.createHandleFromHeap", fh_ty, Some(Attr::ReadNone), false);
        let ah_ty = ps.func_ty(handle_t, vec![i32t, handle_t, prop_t]);
        let ah_f = ps.function("dx.op.annotateHandle", ah_ty, Some(Attr::ReadNone), false);
        let ab64_ty = ps.func_ty(i64t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i64t]);
        let ab64_f = ps.function("dx.op.atomicBinOp.i64", ab64_ty, Some(Attr::NoUnwind), false);
        let c0 = ps.i32(0);
        let c1 = ps.i32(1);
        let c4 = ps.i32(4);
        let c7 = ps.i32(7);
        let c64 = ps.i32(64);
        let c78 = ps.i32(78);
        let c216 = ps.i32(216);
        let c218 = ps.i32(218);
        let b0 = ps.i8(0);
        let b1 = ps.i8(1);
        let f_false = ps.bool(false);
        let iu = ps.undef(i32t);
        let fx = ps.call(bb, lif_f, vec![c4, c0, c0, b0, iu]);
        let fy = ps.call(bb, lif_f, vec![c4, c0, c0, b1, iu]);
        let px = ps.cast(bb, Cast::FpToUi, fx, i32t);
        let py = ps.cast(bb, Cast::FpToUi, fy, i32t);
        let layer = ps.call(bb, lii_f, vec![c4, c1, c0, b0, iu]);
        // Non-monotonic hash across layers so any race loses the true max.
        let k_mul = ps.i32(0x45d9_f3bu32);
        let k_add = ps.i32(17);
        let k_phi = ps.i32(0x9e37_79b9u32);
        let k32 = ps.int_const(i64t, 32);
        let py64 = ps.bin(bb, Bin::Mul, py, c64);
        let pxy = ps.bin(bb, Bin::Add, px, py64);
        let mixed = ps.bin(bb, Bin::Xor, pxy, layer);
        let mixed_add = ps.bin(bb, Bin::Add, mixed, k_add);
        let hi32 = ps.bin(bb, Bin::Mul, mixed_add, k_mul);
        let l_phi = ps.bin(bb, Bin::Mul, layer, k_phi);
        let lo32 = ps.bin(bb, Bin::Xor, l_phi, pxy);
        let hi_z = ps.cast(bb, Cast::ZExt, hi32, i64t);
        let hi64 = ps.bin(bb, Bin::Shl, hi_z, k32);
        let lo64 = ps.cast(bb, Cast::ZExt, lo32, i64t);
        let cand = ps.bin(bb, Bin::Or, hi64, lo64);
        let raw_h = ps.call(bb, fh_f, vec![c218, c0, f_false, f_false]);
        let prop0 = ps.i32(2 | 0x1000);
        let prop1 = ps.i32(0x409);
        let props = ps.aggregate(prop_t, &[prop0, prop1]); // Texture2D UAV
        let h = ps.call(bb, ah_f, vec![c216, raw_h, props]);
        let _ = ps.call(bb, ab64_f, vec![c78, h, c7, px, py, iu, cand]);
        ps.terminate(bb, Term::Ret);
        let ps_in = [mk_sig("SV_Position", 0, 3, 9, 4, 0), mk_sig("TEXCOORD", 0, 0, 5, 1, 1)];
        let ps_spec = GfxSpec { stage: StageKind::Fragment, inputs: &ps_in, outputs: &[], prims: &[], mesh: None, threads: None, early_depth: false, dual_source: false, hair_order: true };
        let ps_bc = lower_graphics_module(&ps, &ps_spec, &[]).expect("lower rog ps").0;
        (vs_bc, ps_bc)
    }

    fn build_ps_ff_pad_module() -> Vec<u8> {
        use crate::emit::container::SigElement;
        use super::super::metallib::StageKind;
        let mk_sig = |name: &str, index: u32, kind: u8, comp: u8, cols: u8| SigElement {
            name: name.to_owned(), index, kind, comp, interp: 2, row: Some(index), col: 0, cols, usage: (1u8 << cols) - 1, half: false,
        };
        let mut ps = DxModule::default();
        let i32t = ps.int(32);
        let i8t = ps.int(8);
        let f32t = ps.float();
        let void_t = ps.void();
        let bb = ps.new_block();
        let li_ty = ps.func_ty(i32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_f = ps.function("dx.op.loadInput.i32", li_ty, Some(Attr::ReadNone), false);
        let so_ty = ps.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t]);
        let so_f = ps.function("dx.op.storeOutput.f32", so_ty, Some(Attr::NoUnwind), false);
        let c0 = ps.i32(0);
        let c4 = ps.i32(4);
        let c5 = ps.i32(5);
        let b0 = ps.i8(0);
        let b1 = ps.i8(1);
        let iu = ps.undef(i32t);
        let ff = ps.call(bb, li_f, vec![c4, c0, c0, b0, iu]);
        let ff_f = ps.cast(bb, Cast::UiToFp, ff, f32t);
        let f025 = ps.f32(0.25f32.to_bits());
        let _ = ps.call(bb, so_f, vec![c5, c0, c0, b0, ff_f]);
        let _ = ps.call(bb, so_f, vec![c5, c0, c0, b1, f025]);
        ps.terminate(bb, Term::Ret);
        // DXIL declares SV_IsFrontFace with comp=5 (uint) and 2-col SV_Target.
        let ps_in = [mk_sig("SV_IsFrontFace", 0, 13, 5, 1)];
        let ps_out = [mk_sig("SV_Target", 0, 16, 9, 2)];
        let ps_spec = GfxSpec { stage: StageKind::Fragment, inputs: &ps_in, outputs: &ps_out, prims: &[], mesh: None, threads: None, early_depth: false, dual_source: false, hair_order: false };
        lower_graphics_module(&ps, &ps_spec, &[]).expect("lower PS ff+pad").0
    }

    fn build_gfx_test_modules() -> (Vec<u8>, Vec<u8>, Vec<u8>, String) {
        use crate::emit::container::SigElement;
        use crate::emit::shader::Mesh;
        use super::super::metallib::StageKind;

        let mk_sig = |name: &str, index: u32, kind: u8, comp: u8, cols: u8| SigElement {
            name: name.to_owned(), index, kind, comp, interp: 2, row: Some(index), col: 0, cols, usage: (1u8 << cols) - 1, half: false,
        };

        // VS: outputs SV_Position (fullscreen tri at clip w=2 covering NDC [-1,3]x[-1,3]),
        // color0 = (0.25, 0.5, 0.0, 1.0), texcoord0 = (0.375, 0.0).
        let mut vs = DxModule::default();
        let i32t = vs.int(32);
        let i8t = vs.int(8);
        let f32t = vs.float();
        let void_t = vs.void();
        let bb = vs.new_block();
        let li_ty = vs.func_ty(i32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_f = vs.function("dx.op.loadInput.i32", li_ty, Some(Attr::ReadNone), false);
        let so_ty = vs.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t]);
        let so_f = vs.function("dx.op.storeOutput.f32", so_ty, Some(Attr::NoUnwind), false);
        let c0 = vs.i32(0);
        let c1 = vs.i32(1);
        let c2 = vs.i32(2);
        let c4 = vs.i32(4);
        let c5 = vs.i32(5);
        let iu = vs.undef(i32t);
        let b0 = vs.i8(0);
        let b1 = vs.i8(1);
        let b2 = vs.i8(2);
        let b3 = vs.i8(3);
        let vid = vs.call(bb, li_f, vec![c4, c0, c0, b0, iu]);
        let x_bit = vs.bin(bb, Bin::And, vid, c1);
        let x_sh = vs.bin(bb, Bin::Shl, x_bit, c2);
        let xf = vs.cast(bb, Cast::UiToFp, x_sh, f32t);
        let fm1 = vs.f32((-1.0f32).to_bits());
        let f2 = vs.f32(2.0f32.to_bits());
        let px0 = vs.bin(bb, Bin::Add, xf, fm1);
        let px = vs.bin(bb, Bin::Mul, px0, f2);
        let y_bit = vs.bin(bb, Bin::And, vid, c2);
        let y_sh = vs.bin(bb, Bin::Shl, y_bit, c1);
        let yf = vs.cast(bb, Cast::UiToFp, y_sh, f32t);
        let py0 = vs.bin(bb, Bin::Add, yf, fm1);
        let py = vs.bin(bb, Bin::Mul, py0, f2);
        let f0 = vs.f32(0);
        let f1 = vs.f32(1.0f32.to_bits());
        let f025 = vs.f32(0.25f32.to_bits());
        let f050 = vs.f32(0.50f32.to_bits());
        let f0375 = vs.f32(0.375f32.to_bits());
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b0, px]);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b1, py]);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b2, f0]);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b3, f2]);
        let _ = vs.call(bb, so_f, vec![c5, c1, c0, b0, f025]);
        let _ = vs.call(bb, so_f, vec![c5, c1, c0, b1, f050]);
        let _ = vs.call(bb, so_f, vec![c5, c1, c0, b2, f0]);
        let _ = vs.call(bb, so_f, vec![c5, c1, c0, b3, f1]);
        let _ = vs.call(bb, so_f, vec![c5, c2, c0, b0, f0375]);
        let _ = vs.call(bb, so_f, vec![c5, c2, c0, b1, f0]);
        vs.terminate(bb, Term::Ret);
        let vs_in = [mk_sig("SV_VertexID", 0, 1, 5, 1)];
        let vs_out = [
            mk_sig("SV_Position", 0, 3, 9, 4),
            mk_sig("COLOR", 0, 0, 9, 4),
            mk_sig("TEXCOORD", 0, 0, 9, 2),
        ];
        let vs_spec = GfxSpec { stage: StageKind::Vertex, inputs: &vs_in, outputs: &vs_out, prims: &[], mesh: None, threads: None, early_depth: false, dual_source: false, hair_order: false };
        let (vs_bc, _) = lower_graphics_module(&vs, &vs_spec, &[]).expect("lower VS");

        // PS: reads color0, texcoord0, and SV_Position.w (inverted from Metal's 1/w -> 2.0).
        // Outputs (color0.r, color0.g, texcoord0.x * pos.w) = (0.25, 0.5, 0.75) and leaves alpha unwritten (zero-init -> 0).
        let mut ps = DxModule::default();
        let i32t = ps.int(32);
        let i8t = ps.int(8);
        let f32t = ps.float();
        let void_t = ps.void();
        let bb = ps.new_block();
        let li_ty = ps.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_f = ps.function("dx.op.loadInput.f32", li_ty, Some(Attr::ReadNone), false);
        let so_ty = ps.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t]);
        let so_f = ps.function("dx.op.storeOutput.f32", so_ty, Some(Attr::NoUnwind), false);
        let c0 = ps.i32(0);
        let c1 = ps.i32(1);
        let c2 = ps.i32(2);
        let c4 = ps.i32(4);
        let c5 = ps.i32(5);
        let b0 = ps.i8(0);
        let b1 = ps.i8(1);
        let b2 = ps.i8(2);
        let b3 = ps.i8(3);
        let iu = ps.undef(i32t);
        let r = ps.call(bb, li_f, vec![c4, c0, c0, b0, iu]);
        let g = ps.call(bb, li_f, vec![c4, c0, c0, b1, iu]);
        let u = ps.call(bb, li_f, vec![c4, c1, c0, b0, iu]);
        let pw = ps.call(bb, li_f, vec![c4, c2, c0, b3, iu]);
        let b = ps.bin(bb, Bin::Mul, u, pw);
        let _ = ps.call(bb, so_f, vec![c5, c0, c0, b0, r]);
        let _ = ps.call(bb, so_f, vec![c5, c0, c0, b1, g]);
        let _ = ps.call(bb, so_f, vec![c5, c0, c0, b2, b]);
        ps.terminate(bb, Term::Ret);
        let ps_in = [
            mk_sig("COLOR", 0, 0, 9, 4),
            mk_sig("TEXCOORD", 0, 0, 9, 2),
            mk_sig("SV_Position", 0, 3, 9, 4),
        ];
        let ps_out = [mk_sig("SV_Target", 0, 16, 9, 4)];
        let ps_spec = GfxSpec { stage: StageKind::Fragment, inputs: &ps_in, outputs: &ps_out, prims: &[], mesh: None, threads: None, early_depth: true, dual_source: false, hair_order: false };
        let (ps_bc, _) = lower_graphics_module(&ps, &ps_spec, &[]).expect("lower PS");

        // MS: 1 thread emits 3 vertices + 1 fullscreen triangle at clip w=2 with
        // attr 0 (color0 = (0.25, 0.5, 0.0, 1.0)) and attr 1 (texcoord0 = (0.375, 0.0)).
        let mut ms = DxModule::default();
        let i32t = ms.int(32);
        let i8t = ms.int(8);
        let f32t = ms.float();
        let void_t = ms.void();
        let bb = ms.new_block();
        let cnt_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t]);
        let cnt_f = ms.function("dx.op.setMeshOutputCounts", cnt_ty, Some(Attr::NoUnwind), false);
        let em_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t, i32t, i32t]);
        let em_f = ms.function("dx.op.emitIndices", em_ty, Some(Attr::NoUnwind), false);
        let sv_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t, i32t]);
        let sv_f = ms.function("dx.op.storeVertexOutput.f32", sv_ty, Some(Attr::NoUnwind), false);
        let c0 = ms.i32(0);
        let c1 = ms.i32(1);
        let c2 = ms.i32(2);
        let c3 = ms.i32(3);
        let c168 = ms.i32(168);
        let c169 = ms.i32(169);
        let c171 = ms.i32(171);
        let b0 = ms.i8(0);
        let b1 = ms.i8(1);
        let b2 = ms.i8(2);
        let b3 = ms.i8(3);
        let _ = ms.call(bb, cnt_f, vec![c168, c3, c1]);
        let _ = ms.call(bb, em_f, vec![c169, c0, c0, c1, c2]);
        let fm2 = ms.f32((-2.0f32).to_bits());
        let f6 = ms.f32(6.0f32.to_bits());
        let f0 = ms.f32(0);
        let f1 = ms.f32(1.0f32.to_bits());
        let f2 = ms.f32(2.0f32.to_bits());
        let f025 = ms.f32(0.25f32.to_bits());
        let f050 = ms.f32(0.50f32.to_bits());
        let f0375 = ms.f32(0.375f32.to_bits());
        for (vi, x, y) in [(c0, fm2, fm2), (c1, f6, fm2), (c2, fm2, f6)] {
            let _ = ms.call(bb, sv_f, vec![c171, c0, c0, b0, x, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c0, c0, b1, y, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c0, c0, b2, f0, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c0, c0, b3, f2, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c1, c0, b0, f025, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c1, c0, b1, f050, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c1, c0, b2, f0, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c1, c0, b3, f1, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c2, c0, b0, f0375, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c2, c0, b1, f0, vi]);
        }
        ms.terminate(bb, Term::Ret);
        let ms_out = [
            mk_sig("SV_Position", 0, 3, 9, 4),
            mk_sig("COLOR", 0, 0, 9, 4),
            mk_sig("TEXCOORD", 0, 0, 9, 2),
        ];
        let ms_spec = GfxSpec {
            stage: StageKind::Mesh,
            inputs: &[],
            outputs: &ms_out,
            prims: &[],
            mesh: Some(Mesh { max_vertices: 3, max_primitives: 1, topology: 2 }),
            threads: Some([1, 1, 1]),
            early_depth: false,
            dual_source: false,
            hair_order: false,
        };
        let (ms_bc, ms_json) = lower_graphics_module(&ms, &ms_spec, &[]).expect("lower MS");
        (vs_bc, ps_bc, ms_bc, ms_json)
    }

    #[test]
    fn lowers_graphics_vs_ps_ms_and_verifies() {
        let (vs_bc, ps_bc, ms_bc, ms_json) = build_gfx_test_modules();
        assert!(ms_json.contains("\"num_threads\":[1,1,1]"), "mesh json missing num_threads: {ms_json}");
        let opt = "/opt/homebrew/opt/llvm/bin/opt";
        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        if !std::path::Path::new(opt).exists() {
            return;
        }
        for (name, bc) in [("vs", &vs_bc), ("ps", &ps_bc), ("ms", &ms_bc)] {
            let tmp = std::env::temp_dir().join(format!("hayt-air-gfx-{name}.bc"));
            std::fs::write(&tmp, bc).unwrap();
            let out = std::process::Command::new(opt)
                .args(["-mtriple=aarch64-apple-macosx", "-passes=verify", "-disable-output"])
                .arg(&tmp)
                .output()
                .unwrap();
            let ll_out = std::path::Path::new(dis).exists().then(|| {
                std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap()
            });
            let _ = std::fs::remove_file(&tmp);
            assert!(out.status.success(), "{name} LLVM verify failed: {}", String::from_utf8_lossy(&out.stderr));
            if let Some(d) = ll_out {
                assert!(d.status.success(), "{name} llvm-dis failed");
                let ll = String::from_utf8_lossy(&d.stdout);
                match name {
                    "vs" => assert!(ll.contains("sub i32 %0, %1"), "VS missing base_vertex sub:\n{ll}"),
                    "ps" => assert!(ll.contains("fdiv") && ll.contains("1.000000e+00"), "PS missing SV_Position.w inversion:\n{ll}"),
                    "ms" => {
                        assert!(ll.contains("air.set_vertex_data_mesh.v4f32(ptr addrspace(7) %0, i32 0,"), "MS attr 0 arg order wrong:\n{ll}");
                        assert!(ll.contains("air.set_vertex_data_mesh.v2f32(ptr addrspace(7) %0, i32 1,"), "MS attr 1 arg order wrong:\n{ll}");
                    }
                    _ => {}
                }
            }
        }
    }

    #[test]
    fn lowers_graphics_extended_features_and_verifies() {
        use crate::emit::container::SigElement;
        use crate::emit::shader::Mesh;
        use super::super::metallib::StageKind;

        let opt = "/opt/homebrew/opt/llvm/bin/opt";
        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        let verify_and_dis = |name: &str, bc: &[u8]| -> Option<String> {
            if !std::path::Path::new(opt).exists() {
                return None;
            }
            let tmp = std::env::temp_dir().join(format!("hayt-air-gfx-ext-{name}.bc"));
            std::fs::write(&tmp, bc).unwrap();
            let out = std::process::Command::new(opt)
                .args(["-mtriple=aarch64-apple-macosx", "-passes=verify", "-disable-output"])
                .arg(&tmp)
                .output()
                .unwrap();
            let ll = std::path::Path::new(dis).exists().then(|| {
                let d = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
                assert!(d.status.success(), "{name} llvm-dis failed");
                String::from_utf8_lossy(&d.stdout).into_owned()
            });
            let _ = std::fs::remove_file(&tmp);
            assert!(out.status.success(), "{name} LLVM verify failed: {}", String::from_utf8_lossy(&out.stderr));
            ll
        };
        let mk_sig = |name: &str, index: u32, kind: u8, comp: u8, cols: u8, col: u8, half: bool| SigElement {
            name: name.to_owned(), index, kind, comp, interp: 2, row: Some(index), col, cols, usage: (1u8 << cols) - 1, half,
        };

        // 1. VS with SV_ClipDistance (2 floats) + col!=0 + half=true.
        let mut vs = DxModule::default();
        let i32t = vs.int(32);
        let i8t = vs.int(8);
        let f32t = vs.float();
        let void_t = vs.void();
        let bb = vs.new_block();
        let so_ty = vs.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t]);
        let so_f = vs.function("dx.op.storeOutput.f32", so_ty, Some(Attr::NoUnwind), false);
        let c0 = vs.i32(0);
        let c1 = vs.i32(1);
        let c5 = vs.i32(5);
        let b0 = vs.i8(0);
        let b1 = vs.i8(1);
        let b2 = vs.i8(2);
        let b3 = vs.i8(3);
        let f0 = vs.f32(0);
        let f1 = vs.f32(1.0f32.to_bits());
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b0, f0]);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b1, f0]);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b2, f0]);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b3, f1]);
        let _ = vs.call(bb, so_f, vec![c5, c1, c0, b0, f1]);
        let _ = vs.call(bb, so_f, vec![c5, c1, c0, b1, f0]);
        vs.terminate(bb, Term::Ret);
        let vs_out = [
            mk_sig("SV_Position", 0, 3, 9, 4, 0, false),
            mk_sig("SV_ClipDistance", 0, 6, 9, 2, 2, true),
        ];
        let vs_spec = GfxSpec { stage: StageKind::Vertex, inputs: &[], outputs: &vs_out, prims: &[], mesh: None, threads: None, early_depth: false, dual_source: false, hair_order: false };
        let (vs_bc, _) = lower_graphics_module(&vs, &vs_spec, &[]).expect("lower VS clip");
        if let Some(ll) = verify_and_dis("vs-clip", &vs_bc) {
            assert!(ll.contains("[2 x float]"), "VS clip missing [2 x float]:\n{ll}");
            assert!(ll.contains("air.clip_distance"), "VS clip missing metadata:\n{ll}");
        }

        // 2. PS with SV_Barycentrics + isHelperLane + SV_ClipDistance + waveGetLaneIndex + a bounded depth output.
        let mut ps = DxModule::default();
        let i32t = ps.int(32);
        let i8t = ps.int(8);
        let i1t = ps.int(1);
        let f32t = ps.float();
        let void_t = ps.void();
        let bb = ps.new_block();
        let li_ty = ps.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_f = ps.function("dx.op.loadInput.f32", li_ty, Some(Attr::ReadNone), false);
        let hl_ty = ps.func_ty(i1t, vec![i32t]);
        let hl_f = ps.function("dx.op.isHelperLane.i1", hl_ty, Some(Attr::ReadNone), false);
        let ln_ty = ps.func_ty(i32t, vec![i32t]);
        let ln_f = ps.function("dx.op.waveGetLaneIndex", ln_ty, Some(Attr::ReadNone), false);
        let so_ty = ps.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t]);
        let so_f = ps.function("dx.op.storeOutput.f32", so_ty, Some(Attr::NoUnwind), false);
        let c0 = ps.i32(0);
        let c1 = ps.i32(1);
        let c4 = ps.i32(4);
        let c5 = ps.i32(5);
        let c111 = ps.i32(111);
        let c221 = ps.i32(221);
        let b0 = ps.i8(0);
        let b1 = ps.i8(1);
        let iu = ps.undef(i32t);
        let by = ps.call(bb, li_f, vec![c4, c0, c0, b1, iu]);
        let cl = ps.call(bb, li_f, vec![c4, c1, c0, b0, iu]);
        let hl = ps.call(bb, hl_f, vec![c221]);
        let ln = ps.call(bb, ln_f, vec![c111]);
        let lnf = ps.cast(bb, Cast::UiToFp, ln, f32t);
        let sum = ps.bin(bb, Bin::Add, by, cl);
        let out_v = ps.select(bb, hl, sum, lnf);
        let _ = ps.call(bb, so_f, vec![c5, c0, c0, b0, out_v]);
        ps.terminate(bb, Term::Ret);
        let ps_in = [
            mk_sig("SV_Barycentrics", 0, 28, 9, 3, 0, false),
            mk_sig("SV_ClipDistance", 0, 6, 9, 1, 2, false),
        ];
        // A bound the wrong way round lets the GPU reject pixels early that the
        // program would pass (`tools/tests/air-direct.sh`).
        for (semantic, kind, bound) in [("SV_DepthLessEqual", 18, "air.less"), ("SV_DepthGreaterEqual", 19, "air.greater")] {
            let ps_out = [mk_sig(semantic, 0, kind, 9, 1, 0, false)];
            let ps_spec = GfxSpec { stage: StageKind::Fragment, inputs: &ps_in, outputs: &ps_out, prims: &[], mesh: None, threads: None, early_depth: false, dual_source: false, hair_order: false };
            let (ps_bc, _) = lower_graphics_module(&ps, &ps_spec, &[]).expect("lower PS ext");
            if let Some(ll) = verify_and_dis("ps-ext", &ps_bc) {
                assert!(ll.contains("air.barycentric_coord"), "PS missing barycentric_coord:\n{ll}");
                assert!(ll.contains("air.simd_is_helper_thread"), "PS missing simd_is_helper_thread:\n{ll}");
                assert!(ll.contains("air.thread_index_in_simdgroup"), "PS missing lane index:\n{ll}");
                assert!(ll.contains(&format!("!\"air.depth_qualifier\", !\"{bound}\"")), "{semantic} is not {bound}:\n{ll}");
            }
        }

        // 3. 0-output void Fragment shader with discard.
        let mut ps_void = DxModule::default();
        let i32t = ps_void.int(32);
        let i1t = ps_void.int(1);
        let void_t = ps_void.void();
        let bb = ps_void.new_block();
        let d_ty = ps_void.func_ty(void_t, vec![i32t, i1t]);
        let d_f = ps_void.function("dx.op.discard", d_ty, Some(Attr::NoUnwind), false);
        let c82 = ps_void.i32(82);
        let tr = ps_void.bool(true);
        let _ = ps_void.call(bb, d_f, vec![c82, tr]);
        ps_void.terminate(bb, Term::Ret);
        let psv_spec = GfxSpec { stage: StageKind::Fragment, inputs: &[], outputs: &[], prims: &[], mesh: None, threads: None, early_depth: false, dual_source: false, hair_order: false };
        let (psv_bc, _) = lower_graphics_module(&ps_void, &psv_spec, &[]).expect("lower void PS");
        if let Some(ll) = verify_and_dis("ps-void", &psv_bc) {
            assert!(ll.contains("define void @main("), "void PS should return void:\n{ll}");
            assert!(ll.contains("air.discard_fragment"), "void PS missing discard:\n{ll}");
        }

        // 4. Mesh shader with integer vertex attribute (v2i32) + SV_ClipDistance.
        let mut ms = DxModule::default();
        let i32t = ms.int(32);
        let i8t = ms.int(8);
        let f32t = ms.float();
        let void_t = ms.void();
        let bb = ms.new_block();
        let cnt_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t]);
        let cnt_f = ms.function("dx.op.setMeshOutputCounts", cnt_ty, Some(Attr::NoUnwind), false);
        let svf_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t, i32t]);
        let svf_f = ms.function("dx.op.storeVertexOutput.f32", svf_ty, Some(Attr::NoUnwind), false);
        let svi_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t, i8t, i32t, i32t]);
        let svi_f = ms.function("dx.op.storeVertexOutput.i32", svi_ty, Some(Attr::NoUnwind), false);
        let c0 = ms.i32(0);
        let c1 = ms.i32(1);
        let c2 = ms.i32(2);
        let c3 = ms.i32(3);
        let c168 = ms.i32(168);
        let c171 = ms.i32(171);
        let b0 = ms.i8(0);
        let b1 = ms.i8(1);
        let b2 = ms.i8(2);
        let b3 = ms.i8(3);
        let f1 = ms.f32(1.0f32.to_bits());
        let _ = ms.call(bb, cnt_f, vec![c168, c3, c1]);
        for k in [b0, b1, b2, b3] {
            let _ = ms.call(bb, svf_f, vec![c171, c0, c0, k, f1, c0]);
        }
        let _ = ms.call(bb, svi_f, vec![c171, c1, c0, b0, c1, c0]);
        let _ = ms.call(bb, svi_f, vec![c171, c1, c0, b1, c2, c0]);
        let _ = ms.call(bb, svf_f, vec![c171, c2, c0, b0, f1, c0]);
        ms.terminate(bb, Term::Ret);
        let ms_out = [
            mk_sig("SV_Position", 0, 3, 9, 4, 0, false),
            mk_sig("TEXCOORD", 0, 0, 5, 2, 0, false),
            mk_sig("SV_ClipDistance", 0, 6, 9, 1, 0, false),
        ];
        let ms_spec = GfxSpec {
            stage: StageKind::Mesh,
            inputs: &[],
            outputs: &ms_out,
            prims: &[],
            mesh: Some(Mesh { max_vertices: 3, max_primitives: 1, topology: 2 }),
            threads: Some([1, 1, 1]),
            early_depth: false,
            dual_source: false,
            hair_order: false,
        };
        let (ms_bc, _) = lower_graphics_module(&ms, &ms_spec, &[]).expect("lower MS ext");
        if let Some(ll) = verify_and_dis("ms-ext", &ms_bc) {
            assert!(ll.contains("air.set_vertex_data_mesh.v2i32"), "MS missing v2i32:\n{ll}");
            assert!(ll.contains("air.set_clip_distance_mesh"), "MS missing set_clip_distance_mesh:\n{ll}");
            assert!(ll.contains("air.clip_distance"), "MS missing clip_distance metadata:\n{ll}");
        }

        // 5. PS with SV_IsFrontFace (bool/i1 -> zext i32), 2-col SV_Target padded to float4, and barrier(mode=2) -> fence(5,4,3).
        let mut ps_ff = DxModule::default();
        let i32t = ps_ff.int(32);
        let i8t = ps_ff.int(8);
        let f32t = ps_ff.float();
        let void_t = ps_ff.void();
        let bb = ps_ff.new_block();
        let li_ty = ps_ff.func_ty(i32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_f = ps_ff.function("dx.op.loadInput.i32", li_ty, Some(Attr::ReadNone), false);
        let bar_ty = ps_ff.func_ty(void_t, vec![i32t, i32t]);
        let bar_f = ps_ff.function("dx.op.barrier", bar_ty, Some(Attr::NoUnwind), false);
        let fma_ty = ps_ff.func_ty(f32t, vec![f32t, f32t, f32t]);
        let fma_f = ps_ff.function("dx.op.tertiary.f32", fma_ty, Some(Attr::ReadNone), false);
        let so_ty = ps_ff.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t]);
        let so_f = ps_ff.function("dx.op.storeOutput.f32", so_ty, Some(Attr::NoUnwind), false);
        let c0 = ps_ff.i32(0);
        let c2 = ps_ff.i32(2);
        let c4 = ps_ff.i32(4);
        let c5 = ps_ff.i32(5);
        let c46 = ps_ff.i32(46);
        let c80 = ps_ff.i32(80);
        let b0 = ps_ff.i8(0);
        let b1 = ps_ff.i8(1);
        let iu = ps_ff.undef(i32t);
        let ff = ps_ff.call(bb, li_f, vec![c4, c0, c0, b0, iu]);
        let _ = ps_ff.call(bb, bar_f, vec![c80, c2]);
        let ff_f = ps_ff.cast(bb, Cast::UiToFp, ff, f32t);
        let f1 = ps_ff.f32(1.0f32.to_bits());
        let f05 = ps_ff.f32(0.5f32.to_bits());
        let y = ps_ff.call(bb, fma_f, vec![c46, ff_f, f05, f1]);
        let _ = ps_ff.call(bb, so_f, vec![c5, c0, c0, b0, ff_f]);
        let _ = ps_ff.call(bb, so_f, vec![c5, c0, c0, b1, y]);
        ps_ff.terminate(bb, Term::Ret);
        let ps_ff_in = [mk_sig("SV_IsFrontFace", 0, 13, 5, 1, 0, false)];
        let ps_ff_out = [mk_sig("SV_Target", 0, 16, 9, 2, 0, false)];
        let ps_ff_spec = GfxSpec { stage: StageKind::Fragment, inputs: &ps_ff_in, outputs: &ps_ff_out, prims: &[], mesh: None, threads: None, early_depth: false, dual_source: false, hair_order: false };
        let (ps_ff_bc, _) = lower_graphics_module(&ps_ff, &ps_ff_spec, &[]).expect("lower PS ff+pad+bar");
        if let Some(ll) = verify_and_dis("ps-ff-pad-bar", &ps_ff_bc) {
            assert!(ll.contains("i1 %0"), "SV_IsFrontFace param should be i1:\n{ll}");
            assert!(ll.contains("\"air.front_facing\", !\"air.arg_type_name\", !\"bool\""), "SV_IsFrontFace metadata should be bool:\n{ll}");
            assert!(ll.contains("zext i1 %0 to i32"), "SV_IsFrontFace load should zext i1 to i32:\n{ll}");
            assert!(ll.contains("define { <4 x float> } @main("), "2-col SV_Target should pad to <4 x float>:\n{ll}");
            assert!(ll.contains("!\"air.arg_type_name\", !\"float4\""), "2-col SV_Target metadata should be float4:\n{ll}");
            assert!(ll.contains("call void @air.atomic.fence(i32 5, i32 4, i32 3)"), "Fragment barrier(2) should use fence(5,4,3):\n{ll}");
            assert!(ll.contains("declare float @air.fma.f32(float, float, float) local_unnamed_addr #") && ll.contains("memory(none)"), "air.fma.f32 should have memory(none):\n{ll}");
        }

        // 6. Oversized Mesh shader (128 verts * 18 float4 outputs > 32 KB) returns None.
        let mut big_out = Vec::with_capacity(18);
        big_out.push(mk_sig("SV_Position", 0, 3, 9, 4, 0, false));
        for k in 0..17u32 {
            big_out.push(mk_sig("TEXCOORD", k, 0, 9, 4, 0, false));
        }
        let big_ms_spec = GfxSpec {
            stage: StageKind::Mesh,
            inputs: &[],
            outputs: &big_out,
            prims: &[],
            mesh: Some(Mesh { max_vertices: 128, max_primitives: 128, topology: 2 }),
            threads: Some([128, 1, 1]),
            early_depth: false,
            dual_source: false,
            hair_order: false,
        };
        assert!(lower_graphics_module(&ms, &big_ms_spec, &[]).is_none(), "oversized >32KB mesh should return None");

        // 7. Heap raw buffer load omits ptrtoint/bounds branch when bounds_check=false, emits it when true.
        let mut hb = DxModule::default();
        let i32t = hb.int(32);
        let i8t = hb.int(8);
        let i1t = hb.int(1);
        let i8p = hb.ptr(i8t);
        let handle_t = hb.named_struct("dx.types.Handle", vec![i8p]);
        let props_t = hb.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bind_t = hb.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let res_ret_t = hb.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let void_t = hb.void();
        let bb = hb.new_block();
        let ch_ty = hb.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let ch_f = hb.function("dx.op.createHandleFromHeap", ch_ty, Some(Attr::ReadNone), false);
        let ann_ty = hb.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann_f = hb.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let mk_h_ty = hb.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = hb.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let ld_ty = hb.func_ty(res_ret_t, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let ld_f = hb.function("dx.op.rawBufferLoad.i32", ld_ty, Some(Attr::ReadOnly), false);
        let st_ty = hb.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = hb.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);
        let c0 = hb.i32(0);
        let c1 = hb.i32(1);
        let c4 = hb.i32(4);
        let c11 = hb.i32(11);
        let c139 = hb.i32(139);
        let c140 = hb.i32(140);
        let c216 = hb.i32(216);
        let c217 = hb.i32(217);
        let c218 = hb.i32(218);
        let c1_i8 = hb.i8(1);
        let fl = hb.bool(false);
        let iu = hb.undef(i32t);
        let raw_h = hb.call(bb, ch_f, vec![c218, c0, fl, fl]);
        let p_buf = hb.aggregate(props_t, &[c11, c0]);
        let h_srv = hb.call(bb, ann_f, vec![c216, raw_h, p_buf]);
        let uav_bind = hb.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_uav = hb.call(bb, mk_h, vec![c217, uav_bind, c0, fl]);
        let r = hb.call(bb, ld_f, vec![c139, h_srv, c0, iu, c1_i8, c4]);
        let v = hb.extract(bb, r, 0);
        let _ = hb.call(bb, st_f, vec![c140, h_uav, c0, iu, v, iu, iu, iu, c1_i8, c4]);
        hb.terminate(bb, Term::Ret);
        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        let bc_on = lower_compute_module(&hb, [1, 1, 1], &slots).expect("lower bounds on");
        let bc_off = lower_compute_module_opts(&hb, [1, 1, 1], &slots, false).expect("lower bounds off");
        if let Some(ll_on) = verify_and_dis("hb-on", &bc_on) {
            assert!(ll_on.contains("ptrtoint") && ll_on.contains("br i1"), "bounds_check=true should emit ptrtoint+branch:\n{ll_on}");
        }
        if let Some(ll_off) = verify_and_dis("hb-off", &bc_off) {
            assert!(!ll_off.contains("ptrtoint") && !ll_off.contains("br i1"), "bounds_check=false should omit ptrtoint+branch:\n{ll_off}");
        }
    }

    #[test]
    fn lowers_tier3_ray_query_and_verifies() {
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let f32t = m.float();
        let void_t = m.void();
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let bb0 = m.new_block();
        let bb_step = m.new_block();
        let bb_done = m.new_block();

        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let alloc_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let alloc_rq = m.function("dx.op.allocateRayQuery", alloc_ty, Some(Attr::NoUnwind), false);
        let trace_ty = m.func_ty(void_t, vec![i32t, i32t, handle_t, i32t, i32t, f32t, f32t, f32t, f32t, f32t, f32t, f32t, f32t]);
        let trace_rq = m.function("dx.op.rayQuery_TraceRayInline", trace_ty, Some(Attr::NoUnwind), false);
        let proc_ty = m.func_ty(i1t, vec![i32t, i32t]);
        let proceed_rq = m.function("dx.op.rayQuery_Proceed.i1", proc_ty, Some(Attr::NoUnwind), false);
        let commit_ty = m.func_ty(void_t, vec![i32t, i32t]);
        let commit_rq = m.function("dx.op.rayQuery_CommitNonOpaqueTriangleHit", commit_ty, Some(Attr::NoUnwind), false);
        let sti32_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let st_i32 = m.function("dx.op.rayQuery_StateScalar.i32", sti32_ty, Some(Attr::ReadOnly), false);
        let stv_ty = m.func_ty(f32t, vec![i32t, i32t, i8t]);
        let st_v = m.function("dx.op.rayQuery_StateVector.f32", stv_ty, Some(Attr::ReadOnly), false);
        let st_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c140 = m.i32(140);
        let c178 = m.i32(178);
        let c179 = m.i32(179);
        let c180 = m.i32(180);
        let c182 = m.i32(182);
        let c184 = m.i32(184);
        let c194 = m.i32(194);
        let c215 = m.i32(215);
        let c217 = m.i32(217);
        let c255 = m.i32(255);
        let c514 = m.i32(514); // FORCE_NON_OPAQUE (0x2) | SKIP_PROCEDURAL_PRIMITIVES (0x200)
        let c0_i8 = m.i8(0);
        let c1_i8 = m.i8(1);
        let c7_i8 = m.i8(7);
        let f = m.bool(false);
        let iu = m.undef(i32t);
        let f0 = m.f32(0);
        let f1 = m.f32(1.0f32.to_bits());
        let rtas_bind = m.aggregate(bind_t, &[c0, c0, c1, c0_i8]);
        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_rtas = m.call(bb0, mk_h, vec![c217, rtas_bind, c0, f]);
        let h_uav = m.call(bb0, mk_h, vec![c217, uav_bind, c0, f]);
        let rq = m.call(bb0, alloc_rq, vec![c178, c514]);
        let _ = m.call(bb0, trace_rq, vec![c179, rq, h_rtas, c0, c255, f0, f0, f0, f0, f0, f0, f1, f1]);
        m.terminate(bb0, Term::Br(bb_step));
        let more = m.call(bb_step, proceed_rq, vec![c180, rq]);
        let _ = m.call(bb_step, commit_rq, vec![c182, rq]);
        m.terminate(bb_step, Term::CondBr(more, bb_step, bb_done));
        let status = m.call(bb_done, st_i32, vec![c184, rq]);
        let contrib = m.call(bb_done, st_i32, vec![c215, rq]);
        let bary_y = m.call(bb_done, st_v, vec![c194, rq, c1_i8]);
        let bary_yi = m.cast(bb_done, Cast::Bitcast, bary_y, i32t);
        let _ = m.call(bb_done, st_f, vec![c140, h_uav, c0, iu, status, contrib, bary_yi, c0, c7_i8, c4]);
        m.terminate(bb_done, Term::Ret);
        let slots = vec![
            TopAbSlot::RootPtr { kind: RootKind::Srv, space: 1, register: 0, byte_offset: 0 },
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 8 },
        ];
        let bc = lower_compute_module(&m, [1, 1, 1], &slots).expect("should lower Tier-3 ray query");
        let opt = "/opt/homebrew/opt/llvm/bin/opt";
        if std::path::Path::new(opt).exists() {
            let tmp = std::env::temp_dir().join("hayt-air-tier3-rt.bc");
            std::fs::write(&tmp, &bc).unwrap();
            let out = std::process::Command::new(opt)
                .args(["-mtriple=aarch64-apple-macosx", "-passes=verify", "-disable-output"])
                .arg(&tmp)
                .output()
                .unwrap();
            assert!(out.status.success(), "LLVM verify failed: {}", String::from_utf8_lossy(&out.stderr));
            let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
            if std::path::Path::new(dis).exists() {
                let dout = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
                let txt = String::from_utf8_lossy(&dout.stdout);
                // All 4 allocating/mutating ray-query intrinsics must NOT carry argmemonly/memory(argmem: ...).
                for name in [
                    "air.allocate_intersection_query.instancing.triangle_data",
                    "air.reset_intersection_query.instancing.triangle_data",
                    "air.next_intersection_query.instancing.triangle_data",
                    "air.commit_triangle_intersection_intersection_query.instancing.triangle_data",
                ] {
                    let decl = txt.lines().find(|l| l.starts_with("declare ") && l.contains(name))
                        .unwrap_or_else(|| panic!("missing declare for {name}:\n{txt}"));
                    let attr_ref = decl.rsplit_once('#').map(|(_, n)| format!("attributes #{n} =")).unwrap();
                    let attr_line = txt.lines().find(|l| l.starts_with(&attr_ref))
                        .unwrap_or_else(|| panic!("missing {attr_ref} for `{decl}`:\n{txt}"));
                    assert_eq!(attr_line, format!("{attr_ref} {{ nounwind }}"), "unexpected attrs on `{decl}`: {attr_line}");
                }
                assert!(
                    txt.contains("i32 255, i32 0, i32 0, i32 2, i32 0, i32 2, i32 3, i32 0, i32 0, i32 0, i1 false, i1 false"),
                    "SKIP_PROCEDURAL_PRIMITIVES (0x200) must set geometry_cull_mode (arg 9) to 2 and args 13/14 to 0:\n{txt}"
                );
                assert!(
                    txt.contains("extractelement <2 x float>") && !txt.contains("extractelement <2 x float> %,") && txt.contains(", i32 1\n") && !txt.contains(", i8 1\n"),
                    "barycentric extractelement must use i32 index, not i8:\n{txt}"
                );
                // Opcode 215 must guard speculative meta loads with committed_intersection_type != 0
                // and preserve the full 32-bit dword 52 (no 0x00ff_ffff / 16777215 mask).
                assert!(
                    !txt.contains("and i32") || !txt.contains("16777215"),
                    "opcode 215 must preserve full 32-bit dword 52 without 0x00ff_ffff mask:\n{txt}"
                );
                let ty_pos = txt.rfind("call i32 @air.get_committed_intersection_type_intersection_query.instancing.triangle_data");
                let id_pos = txt.find("call i32 @air.get_committed_instance_id_intersection_query.instancing.triangle_data");
                assert!(
                    matches!((ty_pos, id_pos), (Some(t), Some(i)) if t < i),
                    "opcode 215 must guard get_committed_instance_id with get_committed_intersection_type != 0:\n{txt}"
                );
            }
            let _ = std::fs::remove_file(&tmp);
        }
    }

    fn build_m6_lean_vec_hoist_module() -> (Vec<u8>, String) {
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i64t = m.int(64);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let void_t = m.void();
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let cb_ret_t = m.named_struct("dx.types.CBufRet.i32", vec![i32t, i32t, i32t, i32t]);
        let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let res_i64 = m.named_struct("dx.types.ResRet.i64", vec![i64t, i64t, i64t, i64t, i32t]);

        let bb0 = m.new_block();
        let bb_loop = m.new_block();
        let bb_exit = m.new_block();

        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let mk_hp_ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let mk_hp = m.function("dx.op.createHandleFromHeap", mk_hp_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let cb_ty = m.func_ty(cb_ret_t, vec![i32t, handle_t, i32t]);
        let cb_f = m.function("dx.op.cbufferLoadLegacy.i32", cb_ty, Some(Attr::ReadOnly), false);
        let ld32_ty = m.func_ty(res_i32, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let ld32_f = m.function("dx.op.rawBufferLoad.i32", ld32_ty, Some(Attr::ReadOnly), false);
        let ld64_ty = m.func_ty(res_i64, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let ld64_f = m.function("dx.op.rawBufferLoad.i64", ld64_ty, Some(Attr::ReadOnly), false);
        let st32_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st32_f = m.function("dx.op.rawBufferStore.i32", st32_ty, Some(Attr::NoUnwind), false);
        let st64_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i64t, i64t, i64t, i64t, i8t, i32t]);
        let st64_f = m.function("dx.op.rawBufferStore.i64", st64_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c8 = m.i32(8);
        let c11 = m.i32(11);
        let c16 = m.i32(16);
        let c32 = m.i32(32);
        let c48 = m.i32(48);
        let c59 = m.i32(59);
        let c93 = m.i32(93);
        let c139 = m.i32(139);
        let c140 = m.i32(140);
        let c216 = m.i32(216);
        let c217 = m.i32(217);
        let c218 = m.i32(218);
        let c1_i8 = m.i8(1);
        let c2_i8 = m.i8(2);
        let c3_i8 = m.i8(3);
        let c6_i8 = m.i8(6);
        let c7_i8 = m.i8(7);
        let c15_i8 = m.i8(15);
        let fl = m.bool(false);
        let iu = m.undef(i32t);
        let lu = m.undef(i64t);

        let cb_bind = m.aggregate(bind_t, &[c0, c0, c0, c2_i8]);
        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let p_buf = m.aggregate(props_t, &[c11, c0]);
        let h_cb = m.call(bb0, mk_h, vec![c217, cb_bind, c0, fl]);
        let h_uav = m.call(bb0, mk_h, vec![c217, uav_bind, c0, fl]);
        let h_in_r = m.call(bb0, mk_hp, vec![c218, c0, fl, fl]);
        let h_in = m.call(bb0, ann, vec![c216, h_in_r, p_buf]);
        let _tid = m.call(bb0, tid_f, vec![c93, c0]);
        let cb = m.call(bb0, cb_f, vec![c59, h_cb, c0]);
        let add_k = m.extract(bb0, cb, 2); // Only lane 2 is extracted!
        m.terminate(bb0, Term::Br(bb_loop));

        let i_phi = m.phi(bb_loop, i32t);
        let acc_phi = m.phi(bb_loop, i32t);
        // Re-create constant-index heap handle inside loop to verify hoisting into entry_ab!
        let h_in_l_r = m.call(bb_loop, mk_hp, vec![c218, c0, fl, fl]);
        let h_in_l = m.call(bb_loop, ann, vec![c216, h_in_l_r, p_buf]);
        let v4 = m.call(bb_loop, ld32_f, vec![c139, h_in_l, c4, iu, c15_i8, c4]);
        let e0 = m.extract(bb_loop, v4, 0);
        let e1 = m.extract(bb_loop, v4, 1);
        let e2 = m.extract(bb_loop, v4, 2);
        let e3 = m.extract(bb_loop, v4, 3);
        let s0 = m.bin(bb_loop, Bin::Add, e0, add_k);
        let acc_next = m.bin(bb_loop, Bin::Add, acc_phi, s0);
        let i_next = m.bin(bb_loop, Bin::Add, i_phi, c1);
        let done = m.cmp(bb_loop, 36, i_next, c4); // ICMP_ULT
        m.set_phi(i_phi, vec![(c0, bb0), (i_next, bb_loop)]);
        m.set_phi(acc_phi, vec![(c0, bb0), (acc_next, bb_loop)]);
        m.terminate(bb_loop, Term::CondBr(done, bb_loop, bb_exit));

        // Write <4 x i32> at non-16-aligned offset 4 (align 4)
        let _ = m.call(bb_exit, st32_f, vec![c140, h_uav, c4, iu, acc_next, e1, e2, e3, c15_i8, c4]);
        // Load <3 x i32> (mask 0x7) at exact last 12 bytes of a 28-byte input buffer (offset 16)
        let v3 = m.call(bb_exit, ld32_f, vec![c139, h_in, c16, iu, c7_i8, c4]);
        let t0 = m.extract(bb_exit, v3, 0);
        let t1 = m.extract(bb_exit, v3, 1);
        let t2 = m.extract(bb_exit, v3, 2);
        let _ = m.call(bb_exit, st32_f, vec![c140, h_uav, c32, iu, t0, t1, t2, iu, c7_i8, c4]);
        // Load <2 x i32> with middle lanes (mask 0x6) at offset 0 -> reads bytes 4..12
        let v2m = m.call(bb_exit, ld32_f, vec![c139, h_in, c0, iu, c6_i8, c4]);
        let m1 = m.extract(bb_exit, v2m, 1);
        let m2 = m.extract(bb_exit, v2m, 2);
        let _ = m.call(bb_exit, st32_f, vec![c140, h_uav, c48, iu, iu, m1, m2, iu, c6_i8, c4]);
        // Load & store <2 x i64> (mask 0x3) at offset 8 (align 8)
        let v2l = m.call(bb_exit, ld64_f, vec![c139, h_in, c8, iu, c3_i8, c8]);
        let l0 = m.extract(bb_exit, v2l, 0);
        let l1 = m.extract(bb_exit, v2l, 1);
        let _ = m.call(bb_exit, st64_f, vec![c140, h_uav, c8, iu, l0, l1, lu, lu, c3_i8, c8]);
        let _ = m.call(bb_exit, st32_f, vec![c140, h_uav, c0, iu, _tid, iu, iu, iu, c1_i8, c4]);
        m.terminate(bb_exit, Term::Ret);

        let slots = vec![
            TopAbSlot::UserData { dwords: 4 },
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 16 },
        ];
        lower_compute_module_with_meta(&m, [1, 1, 1], &slots, false).expect("lower m6_lean_vec_hoist")
    }

    fn build_ms_tid_module() -> Vec<u8> {
        use crate::emit::container::SigElement;
        use crate::emit::shader::Mesh;
        use super::super::metallib::StageKind;
        let mk_sig = |name: &str, index: u32, kind: u8, comp: u8, cols: u8| SigElement {
            name: name.to_owned(), index, kind, comp, interp: 2, row: Some(index), col: 0, cols, usage: (1u8 << cols) - 1, half: false,
        };
        let mut ms = DxModule::default();
        let i32t = ms.int(32);
        let i8t = ms.int(8);
        let f32t = ms.float();
        let void_t = ms.void();
        let bb = ms.new_block();
        let tid_ty = ms.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = ms.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let cnt_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t]);
        let cnt_f = ms.function("dx.op.setMeshOutputCounts", cnt_ty, Some(Attr::NoUnwind), false);
        let em_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t, i32t, i32t]);
        let em_f = ms.function("dx.op.emitIndices", em_ty, Some(Attr::NoUnwind), false);
        let sv_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t, i32t]);
        let sv_f = ms.function("dx.op.storeVertexOutput.f32", sv_ty, Some(Attr::NoUnwind), false);
        let c0 = ms.i32(0);
        let c1 = ms.i32(1);
        let c2 = ms.i32(2);
        let c3 = ms.i32(3);
        let c93 = ms.i32(93);
        let c168 = ms.i32(168);
        let c169 = ms.i32(169);
        let c171 = ms.i32(171);
        let b0 = ms.i8(0);
        let b1 = ms.i8(1);
        let b2 = ms.i8(2);
        let b3 = ms.i8(3);
        let tid = ms.call(bb, tid_f, vec![c93, c0]);
        let tid_f32 = ms.cast(bb, Cast::UiToFp, tid, f32t);
        let f025 = ms.f32(0.25f32.to_bits());
        let r_col = ms.bin(bb, Bin::Add, tid_f32, f025);
        let _ = ms.call(bb, cnt_f, vec![c168, c3, c1]);
        let _ = ms.call(bb, em_f, vec![c169, c0, c0, c1, c2]);
        let fm2 = ms.f32((-2.0f32).to_bits());
        let f6 = ms.f32(6.0f32.to_bits());
        let f0 = ms.f32(0);
        let f1 = ms.f32(1.0f32.to_bits());
        let f2 = ms.f32(2.0f32.to_bits());
        let f050 = ms.f32(0.50f32.to_bits());
        let f0375 = ms.f32(0.375f32.to_bits());
        for (vi, x, y) in [(c0, fm2, fm2), (c1, f6, fm2), (c2, fm2, f6)] {
            let _ = ms.call(bb, sv_f, vec![c171, c0, c0, b0, x, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c0, c0, b1, y, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c0, c0, b2, f0, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c0, c0, b3, f2, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c1, c0, b0, r_col, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c1, c0, b1, f050, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c1, c0, b2, f0, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c1, c0, b3, f1, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c2, c0, b0, f0375, vi]);
            let _ = ms.call(bb, sv_f, vec![c171, c2, c0, b1, f0, vi]);
        }
        ms.terminate(bb, Term::Ret);
        let ms_out = [
            mk_sig("SV_Position", 0, 3, 9, 4),
            mk_sig("COLOR", 0, 0, 9, 4),
            mk_sig("TEXCOORD", 0, 0, 9, 2),
        ];
        let ms_spec = GfxSpec {
            stage: StageKind::Mesh,
            inputs: &[],
            outputs: &ms_out,
            prims: &[],
            mesh: Some(Mesh { max_vertices: 3, max_primitives: 1, topology: 2 }),
            threads: Some([1, 1, 1]),
            early_depth: false,
            dual_source: false,
            hair_order: false,
        };
        lower_graphics_module(&ms, &ms_spec, &[]).expect("lower MS tid").0
    }

    #[test]
    fn lean_bindings_hoist_dedup_vectorize_and_prune() {
        let (bc, extra_json) = build_m6_lean_vec_hoist_module();
        assert!(extra_json.contains("\"heaps\":5"), "expected heaps=5 (res|top_ab), got {extra_json}");

        let opt = "/opt/homebrew/opt/llvm/bin/opt";
        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        if !std::path::Path::new(opt).exists() || !std::path::Path::new(dis).exists() {
            return;
        }
        let tmp = std::env::temp_dir().join("hayt-air-m6-lean.bc");
        std::fs::write(&tmp, &bc).unwrap();
        let v = std::process::Command::new(opt)
            .args(["-mtriple=aarch64-apple-macosx", "-passes=verify", "-disable-output"])
            .arg(&tmp)
            .output()
            .unwrap();
        let d = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(v.status.success(), "LLVM verify failed: {}", String::from_utf8_lossy(&v.stderr));
        assert!(d.status.success(), "llvm-dis failed");
        let ll = String::from_utf8_lossy(&d.stdout);

        // Pruned unused system & sampler-heap args + direct thread_position_in_grid.
        assert!(ll.contains("air.thread_position_in_grid"), "missing direct gid:\n{ll}");
        for dead in ["tid_in_quad", "tg_pos", "\"lid\"", "\"tg_id\"", "tid_in_tg", "smp_desc_heap_ab"] {
            assert!(!ll.contains(dead), "unexpected dead arg {dead}:\n{ll}");
        }
        // Constant heap index -> zero llvm.umin.i32, zero mul/shl stride math, exactly 1 load from res_desc_heap_ab.
        assert!(!ll.contains("llvm.umin.i32"), "const heap index should skip umin:\n{ll}");
        assert!(!ll.contains("mul i32"), "const heap index should skip mul stride:\n{ll}");
        assert!(!ll.contains("shl i32"), "const heap index should skip shl stride:\n{ll}");
        let res_heap_loads = ll.matches("load ptr addrspace(1), ptr addrspace(2) %").count();
        assert!(res_heap_loads == 2, "expected 2 addrspace(1) ptr loads (1 hoisted root_uav + 1 hoisted heap[0]), got {res_heap_loads}:\n{ll}");
        // Lazy cbufferLoadLegacy -> only 1 i32 load from top_ab (lane 2).
        let ud_loads = ll.matches("load i32, ptr addrspace(2)").count();
        assert_eq!(ud_loads, 1, "expected 1 lazy UserData load (lane 2), got {ud_loads}:\n{ll}");
        // Vectorized contiguous loads & stores.
        assert!(ll.contains("load <4 x i32>, ptr addrspace(1)") && ll.contains("align 4"), "missing <4 x i32> align 4 load:\n{ll}");
        assert!(ll.contains("store <4 x i32>"), "missing <4 x i32> store:\n{ll}");
        assert!(ll.contains("load <3 x i32>, ptr addrspace(1)"), "missing <3 x i32> load:\n{ll}");
        assert!(ll.contains("store <3 x i32>"), "missing <3 x i32> store:\n{ll}");
        assert!(ll.contains("load <2 x i32>, ptr addrspace(1)"), "missing <2 x i32> load:\n{ll}");
        assert!(ll.contains("store <2 x i32>"), "missing <2 x i32> store:\n{ll}");
        assert!(ll.contains("load <2 x i64>, ptr addrspace(1)") && ll.contains("align 8"), "missing <2 x i64> align 8 load:\n{ll}");
        assert!(ll.contains("store <2 x i64>"), "missing <2 x i64> store:\n{ll}");
    }

    fn build_m7_tex_atomic64_contention_module() -> Vec<u8> {
        let mut m = DxModule::default();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let i64t = m.int(64);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let bb = m.new_block();
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let ch_ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let ch_f = m.function("dx.op.createHandleFromHeap", ch_ty, Some(Attr::ReadNone), false);
        let bh_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let bh_f = m.function("dx.op.createHandleFromBinding", bh_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann_f = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let ab64_ty = m.func_ty(i64t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i64t]);
        let ab64_f = m.function("dx.op.atomicBinOp.i64", ab64_ty, Some(Attr::NoUnwind), false);
        let ab32_ty = m.func_ty(i32t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t]);
        let ab32_f = m.function("dx.op.atomicBinOp.i32", ab32_ty, Some(Attr::NoUnwind), false);
        let cas32_ty = m.func_ty(i32t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t]);
        let cas32_f = m.function("dx.op.atomicCompareExchange.i32", cas32_ty, Some(Attr::NoUnwind), false);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c3 = m.i32(3);
        let c6 = m.i32(6);
        let c7 = m.i32(7);
        let c78 = m.i32(78);
        let c79 = m.i32(79);
        let c93 = m.i32(93);
        let c216 = m.i32(216);
        let c217 = m.i32(217);
        let c218 = m.i32(218);
        let c1_i8 = m.i8(1);
        let fl = m.bool(false);
        let iu = m.undef(i32t);
        let c64_1 = m.int_const(i64t, 1);
        let c64_7 = m.int_const(i64t, 7);
        let c64_32 = m.int_const(i64t, 32);

        let tid = m.call(bb, tid_f, vec![c93, c0]);
        let tid64 = m.cast(bb, Cast::ZExt, tid, i64t);
        let hi_base = m.bin(bb, Bin::Add, tid64, c64_1);
        let hi = m.bin(bb, Bin::Shl, hi_base, c64_32);
        let lo = m.bin(bb, Bin::Mul, tid64, c64_7);
        let v64 = m.bin(bb, Bin::Or, hi, lo);
        let tid_p1 = m.bin(bb, Bin::Add, tid, c1);

        let h0_raw = m.call(bb, ch_f, vec![c218, c0, fl, fl]);
        let p_t2d_k = m.i32(2 | 0x1000);
        let p_t2d_uav = m.aggregate(props_t, &[p_t2d_k, c0]);
        let h_rg32 = m.call(bb, ann_f, vec![c216, h0_raw, p_t2d_uav]);

        let h1_raw = m.call(bb, ch_f, vec![c218, c1, fl, fl]);
        let h_r32 = m.call(bb, ann_f, vec![c216, h1_raw, p_t2d_uav]);

        let h2_raw = m.call(bb, ch_f, vec![c218, c2, fl, fl]);
        let p_tbuf_k = m.i32(10 | 0x1000);
        let p_tbuf_uav = m.aggregate(props_t, &[p_tbuf_k, c0]);
        let h_tbuf = m.call(bb, ann_f, vec![c216, h2_raw, p_tbuf_uav]);

        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_raw = m.call(bb, bh_f, vec![c217, uav_bind, c0, fl]);

        let _ = m.call(bb, ab64_f, vec![c78, h_rg32, c7, c0, c0, iu, v64]);
        let _ = m.call(bb, ab64_f, vec![c78, h_rg32, c6, c1, c0, iu, v64]);
        let _ = m.call(bb, ab32_f, vec![c78, h_r32, c0, c2, c0, iu, c1]);
        let _ = m.call(bb, cas32_f, vec![c79, h_r32, c3, c0, iu, c0, tid_p1]);
        let _ = m.call(bb, ab32_f, vec![c78, h_tbuf, c0, c0, iu, iu, c1]);
        let _ = m.call(bb, ab64_f, vec![c78, h_raw, c7, c0, iu, iu, v64]);
        m.terminate(bb, Term::Ret);

        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        lower_compute_module_opts(&m, [32, 1, 1], &slots, false).expect("lower m7 contention")
    }

    fn build_m7_frag_tex_atomic64_module() -> Vec<u8> {
        use crate::emit::container::SigElement;
        use super::super::metallib::StageKind;
        let mut ps = DxModule::default();
        let i1t = ps.int(1);
        let i8t = ps.int(8);
        let i32t = ps.int(32);
        let i64t = ps.int(64);
        let f32t = ps.float();
        let i8p = ps.ptr(i8t);
        let handle_t = ps.named_struct("dx.types.Handle", vec![i8p]);
        let props_t = ps.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bb = ps.new_block();
        let li_ty = ps.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_f = ps.function("dx.op.loadInput.f32", li_ty, Some(Attr::ReadNone), false);
        let ch_ty = ps.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let ch_f = ps.function("dx.op.createHandleFromHeap", ch_ty, Some(Attr::ReadNone), false);
        let ann_ty = ps.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann_f = ps.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let ab64_ty = ps.func_ty(i64t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i64t]);
        let ab64_f = ps.function("dx.op.atomicBinOp.i64", ab64_ty, Some(Attr::NoUnwind), false);
        let c0 = ps.i32(0);
        let c4 = ps.i32(4);
        let c7 = ps.i32(7);
        let c78 = ps.i32(78);
        let c216 = ps.i32(216);
        let c218 = ps.i32(218);
        let b0 = ps.i8(0);
        let b1 = ps.i8(1);
        let fl = ps.bool(false);
        let iu = ps.undef(i32t);
        let c64_1 = ps.int_const(i64t, 1);
        let c64_32 = ps.int_const(i64t, 32);
        let c64_tag = ps.int_const(i64t, 0xCAFE_BABEu64 as i64);

        let px = ps.call(bb, li_f, vec![c4, c0, c0, b0, iu]);
        let py = ps.call(bb, li_f, vec![c4, c0, c0, b1, iu]);
        let cx = ps.cast(bb, Cast::FpToUi, px, i32t);
        let cy = ps.cast(bb, Cast::FpToUi, py, i32t);
        let row = ps.bin(bb, Bin::Mul, cy, c4);
        let idx = ps.bin(bb, Bin::Add, row, cx);
        let idx64 = ps.cast(bb, Cast::ZExt, idx, i64t);
        let hi_base = ps.bin(bb, Bin::Add, idx64, c64_1);
        let hi = ps.bin(bb, Bin::Shl, hi_base, c64_32);
        let v64 = ps.bin(bb, Bin::Or, hi, c64_tag);

        let h0_raw = ps.call(bb, ch_f, vec![c218, c0, fl, fl]);
        let p_t2d_k = ps.i32(2 | 0x1000);
        let p_t2d_uav = ps.aggregate(props_t, &[p_t2d_k, c0]);
        let h_rg32 = ps.call(bb, ann_f, vec![c216, h0_raw, p_t2d_uav]);
        let _ = ps.call(bb, ab64_f, vec![c78, h_rg32, c7, cx, cy, iu, v64]);
        ps.terminate(bb, Term::Ret);

        let ps_in = [SigElement { name: "SV_Position".into(), index: 0, kind: 3, comp: 9, interp: 4, row: Some(0), col: 0, cols: 4, usage: 0xf, half: false }];
        let ps_spec = GfxSpec { stage: StageKind::Fragment, inputs: &ps_in, outputs: &[], prims: &[], mesh: None, threads: None, early_depth: false, dual_source: false, hair_order: false };
        lower_graphics_module_opts(&ps, &ps_spec, &[], false).expect("lower m7 frag tex atomic64").0
    }

    #[test]
    fn native_tex_atomic64_and_32_lowering() {
        let opt = "/opt/homebrew/opt/llvm/bin/opt";
        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        let verify_bc = |tag: &str, bc: &[u8]| -> Option<String> {
            if !std::path::Path::new(opt).exists() || !std::path::Path::new(dis).exists() {
                return None;
            }
            let tmp = std::env::temp_dir().join(format!("hayt-air-m7-{tag}.bc"));
            std::fs::write(&tmp, bc).unwrap();
            let v = std::process::Command::new(opt)
                .args(["-mtriple=aarch64-apple-macosx", "-passes=verify", "-disable-output"])
                .arg(&tmp)
                .output()
                .unwrap();
            let d = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
            let _ = std::fs::remove_file(&tmp);
            assert!(v.status.success(), "{tag} LLVM verify failed: {}", String::from_utf8_lossy(&v.stderr));
            assert!(d.status.success(), "{tag} llvm-dis failed");
            Some(String::from_utf8_lossy(&d.stdout).into_owned())
        };

        // 1. All 2D / 2DArray / 3D / RawBuf 64-bit void umin/umax + 32-bit tex/tbuf ops 0..=8 + CAS + global xchg.
        let mut m = DxModule::default();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let i64t = m.int(64);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let bb = m.new_block();
        let ch_ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let ch_f = m.function("dx.op.createHandleFromHeap", ch_ty, Some(Attr::ReadNone), false);
        let bh_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let bh_f = m.function("dx.op.createHandleFromBinding", bh_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann_f = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let ab64_ty = m.func_ty(i64t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i64t]);
        let ab64_f = m.function("dx.op.atomicBinOp.i64", ab64_ty, Some(Attr::NoUnwind), false);
        let ab32_ty = m.func_ty(i32t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t]);
        let ab32_f = m.function("dx.op.atomicBinOp.i32", ab32_ty, Some(Attr::NoUnwind), false);
        let cas32_ty = m.func_ty(i32t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t]);
        let cas32_f = m.function("dx.op.atomicCompareExchange.i32", cas32_ty, Some(Attr::NoUnwind), false);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c6 = m.i32(6);
        let c7 = m.i32(7);
        let c8 = m.i32(8);
        let c78 = m.i32(78);
        let c79 = m.i32(79);
        let c216 = m.i32(216);
        let c217 = m.i32(217);
        let c218 = m.i32(218);
        let c1_i8 = m.i8(1);
        let fl = m.bool(false);
        let iu = m.undef(i32t);
        let v64 = m.int_const(i64t, 42);
        let mk_uav = |m: &mut DxModule, idx: u32, kind: u32| {
            let idx_c = m.i32(idx);
            let r = m.call(bb, ch_f, vec![c218, idx_c, fl, fl]);
            let pk = m.i32(kind | 0x1000);
            let p = m.aggregate(props_t, &[pk, c0]);
            m.call(bb, ann_f, vec![c216, r, p])
        };
        let h2d = mk_uav(&mut m, 0, 2);
        let h2da = mk_uav(&mut m, 1, 7);
        let h3d = mk_uav(&mut m, 2, 4);
        let htbuf = mk_uav(&mut m, 3, 10);
        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let hraw = m.call(bb, bh_f, vec![c217, uav_bind, c0, fl]);

        let _ = m.call(bb, ab64_f, vec![c78, h2d, c7, c0, c0, iu, v64]);
        let _ = m.call(bb, ab64_f, vec![c78, h2da, c6, c0, c0, c1, v64]);
        let _ = m.call(bb, ab64_f, vec![c78, h3d, c7, c0, c0, c2, v64]);
        let _ = m.call(bb, ab64_f, vec![c78, hraw, c7, c0, iu, iu, v64]);
        let _ = m.call(bb, ab64_f, vec![c78, hraw, c6, c8, iu, iu, v64]);
        let _ = m.call(bb, ab32_f, vec![c78, hraw, c8, c0, iu, iu, c1]);
        for op in 0..=8u32 {
            let op_c = m.i32(op);
            let _ = m.call(bb, ab32_f, vec![c78, h2d, op_c, c0, c0, iu, c1]);
        }
        let _ = m.call(bb, ab32_f, vec![c78, htbuf, c0, c0, iu, iu, c1]);
        let _ = m.call(bb, cas32_f, vec![c79, h2d, c0, c0, iu, c0, c1]);
        let _ = m.call(bb, cas32_f, vec![c79, htbuf, c0, iu, iu, c0, c1]);
        m.terminate(bb, Term::Ret);
        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        let bc = lower_compute_module_opts(&m, [1, 1, 1], &slots, false).expect("lower all atomics");
        if let Some(ll) = verify_bc("all", &bc) {
            for needle in [
                "air.atomic_max_explicit_texture_2d.u.v4i64",
                "air.atomic_min_explicit_texture_2d_array.u.v4i64",
                "air.atomic_max_explicit_texture_3d.u.v4i64",
                "air.atomic.global.max.u.i64",
                "air.atomic.global.min.u.i64",
                "air.atomic.global.xchg.i32",
                "air.atomic_fetch_add_explicit_texture_2d.u.v4i32",
                "air.atomic_fetch_and_explicit_texture_2d.u.v4i32",
                "air.atomic_fetch_or_explicit_texture_2d.u.v4i32",
                "air.atomic_fetch_xor_explicit_texture_2d.u.v4i32",
                "air.atomic_fetch_min_explicit_texture_2d.s.v4i32",
                "air.atomic_fetch_max_explicit_texture_2d.s.v4i32",
                "air.atomic_fetch_min_explicit_texture_2d.u.v4i32",
                "air.atomic_fetch_max_explicit_texture_2d.u.v4i32",
                "air.atomic_exchange_explicit_texture_2d.u.v4i32",
                "air.atomic_fetch_add_explicit_texture_buffer_1d.u.v4i32",
                "air.atomic_compare_exchange_weak_explicit_texture_2d.u.v4i32",
                "air.atomic_compare_exchange_weak_explicit_texture_buffer_1d.u.v4i32",
            ] {
                assert!(ll.contains(needle), "missing {needle} in:\n{ll}");
            }
        }

        // 2. Fetch (used-result) 64-bit atomic MUST return None.
        let mut used_m = DxModule::default();
        let i1t = used_m.int(1);
        let i8t = used_m.int(8);
        let i32t = used_m.int(32);
        let i64t = used_m.int(64);
        let i8p = used_m.ptr(i8t);
        let handle_t = used_m.named_struct("dx.types.Handle", vec![i8p]);
        let props_t = used_m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bind_t = used_m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let bb = used_m.new_block();
        let ch_ty = used_m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let ch_f = used_m.function("dx.op.createHandleFromHeap", ch_ty, Some(Attr::ReadNone), false);
        let bh_ty = used_m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let bh_f = used_m.function("dx.op.createHandleFromBinding", bh_ty, Some(Attr::ReadNone), false);
        let ann_ty = used_m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann_f = used_m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let ab64_ty = used_m.func_ty(i64t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i64t]);
        let ab64_f = used_m.function("dx.op.atomicBinOp.i64", ab64_ty, Some(Attr::NoUnwind), false);
        let void_t = used_m.void();
        let st_ty = used_m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = used_m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);
        let c0 = used_m.i32(0);
        let c1 = used_m.i32(1);
        let c4 = used_m.i32(4);
        let c7 = used_m.i32(7);
        let c78 = used_m.i32(78);
        let c140 = used_m.i32(140);
        let c216 = used_m.i32(216);
        let c217 = used_m.i32(217);
        let c218 = used_m.i32(218);
        let c1_i8 = used_m.i8(1);
        let fl = used_m.bool(false);
        let iu = used_m.undef(i32t);
        let raw_h = used_m.call(bb, ch_f, vec![c218, c0, fl, fl]);
        let pk = used_m.i32(2 | 0x1000);
        let p_t2d = used_m.aggregate(props_t, &[pk, c0]);
        let h2d = used_m.call(bb, ann_f, vec![c216, raw_h, p_t2d]);
        let uav_bind = used_m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let hraw = used_m.call(bb, bh_f, vec![c217, uav_bind, c0, fl]);
        let v99 = used_m.int_const(i64t, 99);
        let old64 = used_m.call(bb, ab64_f, vec![c78, h2d, c7, c0, c0, iu, v99]);
        let old32 = used_m.cast(bb, Cast::Trunc, old64, i32t);
        let _ = used_m.call(bb, st_f, vec![c140, hraw, c0, iu, old32, iu, iu, iu, c1_i8, c4]);
        used_m.terminate(bb, Term::Ret);
        assert!(lower_compute_module_opts(&used_m, [1, 1, 1], &slots, false).is_none(), "used-result atomicBinOp.i64 must return None");

        // 3. Contention + fragment fixtures verify under LLVM verifier.
        let cs_bc = build_m7_tex_atomic64_contention_module();
        let ps_bc = build_m7_frag_tex_atomic64_module();
        let _ = verify_bc("cs", &cs_bc);
        let _ = verify_bc("ps", &ps_bc);
    }

    fn build_m8_invariant_licm_noclamp_module() -> Vec<u8> {
        let mut m = DxModule::default();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let cb_ret_t = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let void_t = m.void();

        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let bh_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let bh_f = m.function("dx.op.createHandleFromBinding", bh_ty, Some(Attr::ReadNone), false);
        let ch_ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let ch_f = m.function("dx.op.createHandleFromHeap", ch_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann_f = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let cb_ty = m.func_ty(cb_ret_t, vec![i32t, handle_t, i32t]);
        let cb_f = m.function("dx.op.cbufferLoadLegacy.i32", cb_ty, Some(Attr::ReadOnly), false);
        let rbl_ty = m.func_ty(res_i32, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let rbl_f = m.function("dx.op.rawBufferLoad.i32", rbl_ty, Some(Attr::ReadOnly), false);
        let rbs_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let rbs_f = m.function("dx.op.rawBufferStore.i32", rbs_ty, Some(Attr::NoUnwind), false);

        let entry = m.new_block();
        let hdr = m.new_block();
        let exit = m.new_block();
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2_i8 = m.i8(2);
        let c1_i8 = m.i8(1);
        let c4 = m.i32(4);
        let c59 = m.i32(59);
        let c93 = m.i32(93);
        let c139 = m.i32(139);
        let c140 = m.i32(140);
        let c216 = m.i32(216);
        let c217 = m.i32(217);
        let c218 = m.i32(218);
        let cmax = m.i32(2_097_151);
        let fl = m.bool(false);
        let iu = m.undef(i32t);

        let cb_bind = m.aggregate(bind_t, &[c0, c0, c0, c2_i8]);
        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_cb = m.call(entry, bh_f, vec![c217, cb_bind, c0, fl]);
        let h_uav = m.call(entry, bh_f, vec![c217, uav_bind, c0, fl]);
        let tid = m.call(entry, tid_f, vec![c93, c0]);
        let gt_zero = m.cmp(entry, 34, c0, cmax); // pre-clamped via dynamic UserData below
        let _ = gt_zero;
        m.terminate(entry, Term::Br(hdr));

        let iv = m.phi(hdr, i32t);
        let acc = m.phi(hdr, i32t);
        // Loop-invariant UserData row + pre-clamped heap buffer index (select ugt).
        let row = m.call(hdr, cb_f, vec![c59, h_cb, c0]);
        let h_idx_raw = m.extract(hdr, row, 0);
        let k_add = m.extract(hdr, row, 1);
        let is_gt = m.cmp(hdr, 34, h_idx_raw, cmax);
        let h_idx = m.select(hdr, is_gt, cmax, h_idx_raw);
        let h_raw = m.call(hdr, ch_f, vec![c218, h_idx, fl, fl]);
        let pk = m.i32(11);
        let p_buf = m.aggregate(props_t, &[pk, c0]);
        let h_srv = m.call(hdr, ann_f, vec![c216, h_raw, p_buf]);
        let off = m.bin(hdr, Bin::Mul, iv, c4);
        let ld = m.call(hdr, rbl_f, vec![c139, h_srv, off, iu, c1_i8, c4]);
        let v = m.extract(hdr, ld, 0);
        let v_add = m.bin(hdr, Bin::Add, v, k_add);
        let acc_next = m.bin(hdr, Bin::Add, acc, v_add);
        let iv_next = m.bin(hdr, Bin::Add, iv, c1);
        let cond = m.cmp(hdr, 36, iv_next, c4);
        m.terminate(hdr, Term::CondBr(cond, hdr, exit));
        m.set_phi(iv, vec![(c0, entry), (iv_next, hdr)]);
        m.set_phi(acc, vec![(c0, entry), (acc_next, hdr)]);

        let out_off = m.bin(exit, Bin::Mul, tid, c4);
        let _ = m.call(exit, rbs_f, vec![c140, h_uav, out_off, iu, acc_next, iu, iu, iu, c1_i8, c4]);
        m.terminate(exit, Term::Ret);

        let slots = vec![
            TopAbSlot::UserData { dwords: 4 },
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 16 },
        ];
        lower_compute_module_opts(&m, [32, 1, 1], &slots, false).expect("lower m8 licm")
    }

    fn build_m8_half_narrow_alu_module() -> Vec<u8> {
        let mut m = DxModule::default();
        m.fast_math_flags = 1;
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f16t = m.half();
        let f32t = m.float();
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let void_t = m.void();
        let bb = m.new_block();

        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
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
        let c93 = m.i32(93);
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
        let tid = m.call(bb, tid_f, vec![c93, c0]);
        let off = m.bin(bb, Bin::Mul, tid, c4);
        let ld = m.call(bb, rbl_f, vec![c139, h_uav, off, iu, c1_i8, c4]);
        let raw = m.extract(bb, ld, 0);
        let f_in = m.call(bb, l16_32, vec![c131, raw]);
        let half_k = m.f32(0.5f32.to_bits());
        let quarter_k = m.f32(0.25f32.to_bits());
        let fma = m.call(bb, fma_f, vec![c46, f_in, half_k, quarter_k]);
        let sat = m.call(bb, un_f, vec![c7, fma]);
        let is_big = m.cmp(bb, 2, f_in, half_k); // OGT
        let chosen = m.select(bb, is_big, sat, f_in);
        let back = m.call(bb, l32_16, vec![c130, chosen]);
        let _ = m.call(bb, rbs_f, vec![c140, h_uav, off, iu, back, iu, iu, iu, c1_i8, c4]);
        let _ = f16t;
        m.terminate(bb, Term::Ret);

        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        lower_compute_module_opts(&m, [32, 1, 1], &slots, false).expect("lower m8 half")
    }

    fn build_m8_live_range_shrink_barrier_module() -> Vec<u8> {
        let mut m = DxModule::default();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let cb_ret_t = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let void_t = m.void();
        let bb = m.new_block();

        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let bh_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let bh_f = m.function("dx.op.createHandleFromBinding", bh_ty, Some(Attr::ReadNone), false);
        let cb_ty = m.func_ty(cb_ret_t, vec![i32t, handle_t, i32t]);
        let cb_f = m.function("dx.op.cbufferLoadLegacy.i32", cb_ty, Some(Attr::ReadOnly), false);
        let bar_ty = m.func_ty(void_t, vec![i32t, i32t]);
        let bar_f = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
        let rbl_ty = m.func_ty(res_i32, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let rbl_f = m.function("dx.op.rawBufferLoad.i32", rbl_ty, Some(Attr::ReadOnly), false);
        let rbs_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let rbs_f = m.function("dx.op.rawBufferStore.i32", rbs_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c4 = m.i32(4);
        let c9 = m.i32(9);
        let c59 = m.i32(59);
        let c80 = m.i32(80);
        let c93 = m.i32(93);
        let c139 = m.i32(139);
        let c140 = m.i32(140);
        let c217 = m.i32(217);
        let c1_i8 = m.i8(1);
        let c2_i8 = m.i8(2);
        let c31 = m.i32(31);
        let fl = m.bool(false);
        let iu = m.undef(i32t);

        let cb_bind = m.aggregate(bind_t, &[c0, c0, c0, c2_i8]);
        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_cb = m.call(bb, bh_f, vec![c217, cb_bind, c0, fl]);
        let h_uav = m.call(bb, bh_f, vec![c217, uav_bind, c0, fl]);
        let tid = m.call(bb, tid_f, vec![c93, c0]);

        let r0 = m.call(bb, cb_f, vec![c59, h_cb, c0]);
        let k_both = m.extract(bb, r0, 0);
        let k_pre = m.extract(bb, r0, 1);
        let k_post = m.extract(bb, r0, 2);

        let my_off = m.bin(bb, Bin::Mul, tid, c4);
        let pre_v = m.bin(bb, Bin::Add, k_both, k_pre);
        let _ = m.call(bb, rbs_f, vec![c140, h_uav, my_off, iu, pre_v, iu, iu, iu, c1_i8, c4]);
        let _ = m.call(bb, bar_f, vec![c80, c9]); // SYNC_THREAD_GROUP_UAV_MEMORY | SYNC_THREAD_GROUP_TYPE
        let peer = m.bin(bb, Bin::Xor, tid, c31);
        let peer_off = m.bin(bb, Bin::Mul, peer, c4);
        let ld = m.call(bb, rbl_f, vec![c139, h_uav, peer_off, iu, c1_i8, c4]);
        let pv = m.extract(bb, ld, 0);
        let s0 = m.bin(bb, Bin::Add, pv, k_both);
        let s1 = m.bin(bb, Bin::Add, s0, k_post);
        let _ = m.call(bb, bar_f, vec![c80, c9]);
        let c32 = m.i32(32);
        let out_idx = m.bin(bb, Bin::Add, tid, c32);
        let out_off = m.bin(bb, Bin::Mul, out_idx, c4);
        let _ = m.call(bb, rbs_f, vec![c140, h_uav, out_off, iu, s1, iu, iu, iu, c1_i8, c4]);
        let _ = c2;
        m.terminate(bb, Term::Ret);

        let slots = vec![
            TopAbSlot::UserData { dwords: 4 },
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 16 },
        ];
        lower_compute_module_opts(&m, [32, 1, 1], &slots, false).expect("lower m8 barrier")
    }

    fn build_c2_bits_and_dot4_module() -> Vec<u8> {
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8_ptr_t = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8_ptr_t]);
        let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let void_t = m.void();
        let bb = m.new_block();
        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let ld_ty = m.func_ty(res_i32, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let ld_f = m.function("dx.op.rawBufferLoad.i32", ld_ty, Some(Attr::ReadOnly), false);
        let ub_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let ub_f = m.function("dx.op.unaryBits.i32", ub_ty, Some(Attr::ReadNone), false);
        let dot_ty = m.func_ty(i32t, vec![i32t, i32t, i32t, i32t]);
        let dot_f = m.function("dx.op.dot4AddPacked.i32", dot_ty, Some(Attr::ReadNone), false);
        let st_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c8 = m.i32(8);
        let c33 = m.i32(33);
        let c34 = m.i32(34);
        let c93 = m.i32(93);
        let c139 = m.i32(139);
        let c140 = m.i32(140);
        let c163 = m.i32(163);
        let c217 = m.i32(217);
        let c0_i8 = m.i8(0);
        let c1_i8 = m.i8(1);
        let c7_i8 = m.i8(7);
        let fl = m.bool(false);
        let iu = m.undef(i32t);
        let srv_b = m.aggregate(bind_t, &[c0, c0, c1, c0_i8]);
        let uav_b = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_srv = m.call(bb, mk_h, vec![c217, srv_b, c0, fl]);
        let h_uav = m.call(bb, mk_h, vec![c217, uav_b, c0, fl]);
        let tid = m.call(bb, tid_f, vec![c93, c0]);
        let in_off = m.bin(bb, Bin::Mul, tid, c4);
        let ld = m.call(bb, ld_f, vec![c139, h_srv, in_off, iu, c1_i8, c4]);
        let x = m.extract(bb, ld, 0);
        let fhi = m.call(bb, ub_f, vec![c33, x]);
        let fshi = m.call(bb, ub_f, vec![c34, x]);
        let c_b = m.i32(0x0102_0304);
        let dot = m.call(bb, dot_f, vec![c163, c8, x, c_b]);
        let c12 = m.i32(12);
        let out_off = m.bin(bb, Bin::Mul, tid, c12);
        let _ = m.call(bb, st_f, vec![c140, h_uav, out_off, iu, fhi, fshi, dot, iu, c7_i8, c4]);
        m.terminate(bb, Term::Ret);
        let slots = vec![
            TopAbSlot::RootPtr { kind: RootKind::Srv, space: 1, register: 0, byte_offset: 0 },
            TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 8 },
        ];
        lower_compute_module_opts(&m, [8, 1, 1], &slots, false).expect("lower c2 bits+dot4")
    }

    fn build_c2_tex1d_and_getdim_module() -> Vec<u8> {
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let f32t = m.float();
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let i8_ptr_t = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8_ptr_t]);
        let res_f32 = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let dims_t = m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let void_t = m.void();
        let bb = m.new_block();

        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let mk_hp_ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let mk_hp = m.function("dx.op.createHandleFromHeap", mk_hp_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let tl_ty = m.func_ty(res_f32, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i32t]);
        let tl_f = m.function("dx.op.textureLoad.f32", tl_ty, Some(Attr::ReadOnly), false);
        let gd_ty = m.func_ty(dims_t, vec![i32t, handle_t, i32t]);
        let gd_f = m.function("dx.op.getDimensions", gd_ty, Some(Attr::ReadOnly), false);
        let st_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c3 = m.i32(3);
        let c4 = m.i32(4);
        let c10 = m.i32(10);
        let c11 = m.i32(11);
        let c12 = m.i32(12);
        let c16 = m.i32(16);
        let c66 = m.i32(66);
        let c72 = m.i32(72);
        let c140 = m.i32(140);
        let c216 = m.i32(216);
        let c217 = m.i32(217);
        let c218 = m.i32(218);
        let c1_i8 = m.i8(1);
        let c15_i8 = m.i8(15);
        let fl = m.bool(false);
        let iu = m.undef(i32t);

        let uav_b = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_uav = m.call(bb, mk_h, vec![c217, uav_b, c0, fl]);

        // slot 0: Texture1D (kind 1), slot 1: TypedBuffer (10), slot 2: RawBuffer (11), slot 3: StructuredBuffer (12, stride 16)
        let h0r = m.call(bb, mk_hp, vec![c218, c0, fl, fl]);
        let h1r = m.call(bb, mk_hp, vec![c218, c1, fl, fl]);
        let h2r = m.call(bb, mk_hp, vec![c218, c2, fl, fl]);
        let h3r = m.call(bb, mk_hp, vec![c218, c3, fl, fl]);
        let p1 = m.aggregate(props_t, &[c1, c0]);
        let p10 = m.aggregate(props_t, &[c10, c0]);
        let p11 = m.aggregate(props_t, &[c11, c0]);
        let p12 = m.aggregate(props_t, &[c12, c16]);
        let h_t1d = m.call(bb, ann, vec![c216, h0r, p1]);
        let h_tbuf = m.call(bb, ann, vec![c216, h1r, p10]);
        let h_raw = m.call(bb, ann, vec![c216, h2r, p11]);
        let h_str = m.call(bb, ann, vec![c216, h3r, p12]);

        let t1d_d = m.call(bb, gd_f, vec![c72, h_t1d, c0]);
        let t1d_w = m.extract(bb, t1d_d, 0);
        let tbuf_d = m.call(bb, gd_f, vec![c72, h_tbuf, c0]);
        let tbuf_w = m.extract(bb, tbuf_d, 0);
        let raw_d = m.call(bb, gd_f, vec![c72, h_raw, c0]);
        let raw_w = m.extract(bb, raw_d, 0);
        let str_d = m.call(bb, gd_f, vec![c72, h_str, c0]);
        let str_n = m.extract(bb, str_d, 0);
        let str_s = m.extract(bb, str_d, 1);
        let tl = m.call(bb, tl_f, vec![c66, h_t1d, c0, c2, iu, iu, iu, iu, iu]);
        let r0 = m.extract(bb, tl, 0);
        let r0i = m.cast(bb, Cast::Bitcast, r0, i32t);

        let _ = m.call(bb, st_f, vec![c140, h_uav, c0, iu, t1d_w, tbuf_w, raw_w, str_n, c15_i8, c4]);
        let c3_i8 = m.i8(3);
        let _ = m.call(bb, st_f, vec![c140, h_uav, c16, iu, str_s, r0i, iu, iu, c3_i8, c4]);
        m.terminate(bb, Term::Ret);
        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        lower_compute_module_opts(&m, [1, 1, 1], &slots, false).expect("lower c2 tex1d+getdim")
    }

    fn build_c2_frag_lod_dual_module() -> Vec<u8> {
        use crate::emit::container::SigElement;
        use super::super::metallib::StageKind;
        let mk_sig = |name: &str, index: u32, kind: u8, comp: u8, cols: u8| SigElement {
            name: name.to_owned(), index, kind, comp, interp: 2, row: Some(index), col: 0, cols, usage: (1u8 << cols) - 1, half: false,
        };
        let mut ps = DxModule::default();
        let i32t = ps.int(32);
        let i8t = ps.int(8);
        let i1t = ps.int(1);
        let f32t = ps.float();
        let bind_t = ps.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_t = ps.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let i8_ptr_t = ps.ptr(i8t);
        let handle_t = ps.named_struct("dx.types.Handle", vec![i8_ptr_t]);
        let void_t = ps.void();
        let bb = ps.new_block();

        let mk_h_ty = ps.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = ps.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let mk_hp_ty = ps.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let mk_hp = ps.function("dx.op.createHandleFromHeap", mk_hp_ty, Some(Attr::ReadNone), false);
        let ann_ty = ps.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann = ps.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let li_ty = ps.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_f = ps.function("dx.op.loadInput.f32", li_ty, Some(Attr::ReadNone), false);
        let lod_ty = ps.func_ty(f32t, vec![i32t, handle_t, handle_t, f32t, f32t, f32t, i1t]);
        let lod_f = ps.function("dx.op.calculateLOD.f32", lod_ty, Some(Attr::ReadOnly), false);
        let so_ty = ps.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t]);
        let so_f = ps.function("dx.op.storeOutput.f32", so_ty, Some(Attr::NoUnwind), false);

        let c0 = ps.i32(0);
        let c1 = ps.i32(1);
        let c2 = ps.i32(2);
        let c4 = ps.i32(4);
        let c5 = ps.i32(5);
        let c81 = ps.i32(81);
        let c216 = ps.i32(216);
        let c217 = ps.i32(217);
        let c218 = ps.i32(218);
        let b0 = ps.i8(0);
        let b1 = ps.i8(1);
        let b2 = ps.i8(2);
        let b3 = ps.i8(3);
        let fl = ps.bool(false);
        let tr = ps.bool(true);
        let iu = ps.undef(i32t);
        let fu = ps.undef(f32t);

        let u = ps.call(bb, li_f, vec![c4, c0, c0, b0, iu]);
        let v = ps.call(bb, li_f, vec![c4, c0, c0, b1, iu]);
        let smp_b = ps.aggregate(bind_t, &[c0, c0, c0, b3]);
        let h_smp = ps.call(bb, mk_h, vec![c217, smp_b, c0, fl]);
        let h_tex_r = ps.call(bb, mk_hp, vec![c218, c0, fl, fl]);
        let p2d = ps.aggregate(props_t, &[c2, c0]);
        let h_tex = ps.call(bb, ann, vec![c216, h_tex_r, p2d]);
        let clod = ps.call(bb, lod_f, vec![c81, h_tex, h_smp, u, v, fu, tr]);
        let ulod = ps.call(bb, lod_f, vec![c81, h_tex, h_smp, u, v, fu, fl]);
        let _ = ps.call(bb, so_f, vec![c5, c0, c0, b0, clod]);
        let _ = ps.call(bb, so_f, vec![c5, c0, c0, b1, ulod]);
        let _ = ps.call(bb, so_f, vec![c5, c0, c0, b2, fu]);
        let f1 = ps.f32(1.0f32.to_bits());
        let fhalf = ps.f32(0.5f32.to_bits());
        let _ = ps.call(bb, so_f, vec![c5, c0, c0, b3, f1]);
        let _ = ps.call(bb, so_f, vec![c5, c1, c0, b0, fhalf]);
        let _ = ps.call(bb, so_f, vec![c5, c1, c0, b1, fhalf]);
        let _ = ps.call(bb, so_f, vec![c5, c1, c0, b2, fhalf]);
        let _ = ps.call(bb, so_f, vec![c5, c1, c0, b3, fhalf]);
        ps.terminate(bb, Term::Ret);
        let ps_in = [mk_sig("TEXCOORD", 0, 0, 9, 2)];
        let ps_out = [
            mk_sig("SV_Target", 0, 16, 9, 4),
            mk_sig("SV_Target", 1, 16, 9, 4),
        ];
        let ps_spec = GfxSpec { stage: StageKind::Fragment, inputs: &ps_in, outputs: &ps_out, prims: &[], mesh: None, threads: None, early_depth: false, dual_source: true, hair_order: false };
        let slots = vec![TopAbSlot::StaticSamplersTable { byte_offset: 0 }];
        lower_graphics_module_opts(&ps, &ps_spec, &slots, false).expect("lower c2 frag lod+dual").0
    }

    fn build_c2_fused_rect_mesh_module() -> Vec<u8> {
        use crate::emit::container::SigElement;
        let mk_sig = |name: &str, index: u32, kind: u8, comp: u8, cols: u8| SigElement {
            name: name.to_owned(), index, kind, comp, interp: 2, row: Some(index), col: 0, cols, usage: (1u8 << cols) - 1, half: false,
        };
        // Input-layout-free VS: outputs a rectangle corner from SV_VertexID (0,1,2 -> (-0.5,-0.5), (0.5,-0.5), (-0.5,0.5)).
        let mut vs = DxModule::default();
        let i32t = vs.int(32);
        let i8t = vs.int(8);
        let f32t = vs.float();
        let void_t = vs.void();
        let bb = vs.new_block();
        let li_ty = vs.func_ty(i32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_f = vs.function("dx.op.loadInput.i32", li_ty, Some(Attr::ReadNone), false);
        let so_ty = vs.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t]);
        let so_f = vs.function("dx.op.storeOutput.f32", so_ty, Some(Attr::NoUnwind), false);

        let c0 = vs.i32(0);
        let c1 = vs.i32(1);
        let c2 = vs.i32(2);
        let c3 = vs.i32(3);
        let c4 = vs.i32(4);
        let c5 = vs.i32(5);
        let b0 = vs.i8(0);
        let b1 = vs.i8(1);
        let b2 = vs.i8(2);
        let b3 = vs.i8(3);
        let iu = vs.undef(i32t);
        let vid = vs.call(bb, li_f, vec![c4, c0, c0, b0, iu]);
        let k = vs.bin(bb, Bin::URem, vid, c3);
        let is1 = vs.cmp(bb, 32, k, c1);
        let is2 = vs.cmp(bb, 32, k, c2);
        // For rect 0 (vid 0..2): right-angle at k=0: (-0.5,-0.5), (0.5,-0.5), (-0.5,0.5) -> completes to (0.5,0.5).
        // Shift X by +0.5 if vid >= 24 (for indexed draw test reading vid 24..26!).
        let c24 = vs.i32(24);
        let is_hi = vs.cmp(bb, 35, vid, c24); // UGE
        let f_lo = vs.f32((-0.5f32).to_bits());
        let f_hi = vs.f32(0.5f32.to_bits());
        let f_zero = vs.f32(0.0f32.to_bits());
        let f_one = vs.f32(1.0f32.to_bits());
        let f_shift = vs.select(bb, is_hi, f_hi, f_zero);
        let x0 = vs.select(bb, is1, f_hi, f_lo);
        let x = vs.bin(bb, Bin::Add, x0, f_shift);
        let y = vs.select(bb, is2, f_hi, f_lo);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b0, x]);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b1, y]);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b2, f_zero]);
        let _ = vs.call(bb, so_f, vec![c5, c0, c0, b3, f_one]);
        vs.terminate(bb, Term::Ret);
        let vs_in = [mk_sig("SV_VertexID", 0, 1, 5, 1)];
        let vs_out = [mk_sig("SV_Position", 0, 3, 9, 4)];
        lower_fused_geom_mesh(&vs, &vs_in, &vs_out, &[], false, FusedGeom::Rectangle).expect("lower fused rect").0
    }

    fn build_c2_const_global_table_module() -> Vec<u8> {
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8_ptr_t = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8_ptr_t]);
        let void_t = m.void();
        let arr_t = m.array(8, i32t);
        let lut_vals: Vec<_> = (0..8u32).map(|i| m.i32(0x1000_0000 + i * 0x0102_0304)).collect();
        let init = m.aggregate(arr_t, &lut_vals);
        let code = m.constant_global("code", init);
        let bb = m.new_block();
        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let st_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c7 = m.i32(7);
        let c93 = m.i32(93);
        let c140 = m.i32(140);
        let c217 = m.i32(217);
        let c1_i8 = m.i8(1);
        let fl = m.bool(false);
        let iu = m.undef(i32t);
        let uav_b = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_uav = m.call(bb, mk_h, vec![c217, uav_b, c0, fl]);
        let tid = m.call(bb, tid_f, vec![c93, c0]);
        let idx = m.bin(bb, Bin::And, tid, c7);
        let ptr = m.element(bb, code, idx);
        let val = m.load(bb, ptr);
        let off = m.bin(bb, Bin::Mul, tid, c4);
        let _ = m.call(bb, st_f, vec![c140, h_uav, off, iu, val, iu, iu, iu, c1_i8, c4]);
        m.terminate(bb, Term::Ret);
        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        lower_compute_module_opts(&m, [8, 1, 1], &slots, false).expect("lower c2 const table")
    }

    fn build_c2_handle_phi_module() -> Vec<u8> {
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let i8_ptr_t = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8_ptr_t]);
        let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let void_t = m.void();

        let bb_entry = m.new_block();
        let bb_t = m.new_block();
        let bb_f = m.new_block();
        let bb_join = m.new_block();

        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let mk_hp_ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let mk_hp = m.function("dx.op.createHandleFromHeap", mk_hp_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let ld_ty = m.func_ty(res_i32, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let ld_f = m.function("dx.op.rawBufferLoad.i32", ld_ty, Some(Attr::ReadOnly), false);
        let st_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c11 = m.i32(11);
        let c93 = m.i32(93);
        let c139 = m.i32(139);
        let c140 = m.i32(140);
        let c216 = m.i32(216);
        let c217 = m.i32(217);
        let c218 = m.i32(218);
        let c1_i8 = m.i8(1);
        let fl = m.bool(false);
        let iu = m.undef(i32t);

        let uav_b = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_uav = m.call(bb_entry, mk_h, vec![c217, uav_b, c0, fl]);
        let tid = m.call(bb_entry, tid_f, vec![c93, c0]);
        let is_odd_i = m.bin(bb_entry, Bin::And, tid, c1);
        let cond = m.cmp(bb_entry, 33, is_odd_i, c0);
        m.terminate(bb_entry, Term::CondBr(cond, bb_t, bb_f));

        let p_raw = m.aggregate(props_t, &[c11, c0]);
        let ht_r = m.call(bb_t, mk_hp, vec![c218, c1, fl, fl]);
        let ht = m.call(bb_t, ann, vec![c216, ht_r, p_raw]);
        m.terminate(bb_t, Term::Br(bb_join));

        let hf_r = m.call(bb_f, mk_hp, vec![c218, c0, fl, fl]);
        let hf = m.call(bb_f, ann, vec![c216, hf_r, p_raw]);
        m.terminate(bb_f, Term::Br(bb_join));

        let h_phi = m.phi(bb_join, handle_t);
        m.set_phi(h_phi, vec![(ht, bb_t), (hf, bb_f)]);
        let ld = m.call(bb_join, ld_f, vec![c139, h_phi, c0, iu, c1_i8, c4]);
        let val = m.extract(bb_join, ld, 0);
        let off = m.bin(bb_join, Bin::Mul, tid, c4);
        let _ = m.call(bb_join, st_f, vec![c140, h_uav, off, iu, val, iu, iu, iu, c1_i8, c4]);
        m.terminate(bb_join, Term::Ret);
        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        lower_compute_module_opts(&m, [4, 1, 1], &slots, false).expect("lower c2 handle phi")
    }

    #[test]
    fn phase_c2_new_features_verify() {
        let opt = "/opt/homebrew/opt/llvm/bin/opt";
        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        let verify_bc = |tag: &str, bc: &[u8]| -> Option<String> {
            if !std::path::Path::new(opt).exists() || !std::path::Path::new(dis).exists() {
                return None;
            }
            let tmp = std::env::temp_dir().join(format!("hayt-air-c2-{tag}.bc"));
            std::fs::write(&tmp, bc).unwrap();
            let v = std::process::Command::new(opt)
                .args(["-mtriple=aarch64-apple-macosx", "-passes=verify", "-disable-output"])
                .arg(&tmp)
                .output()
                .unwrap();
            assert!(v.status.success(), "opt verify {tag} failed: {}", String::from_utf8_lossy(&v.stderr));
            let d = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
            let _ = std::fs::remove_file(&tmp);
            assert!(d.status.success());
            Some(String::from_utf8_lossy(&d.stdout).into_owned())
        };
        let b1 = build_c2_bits_and_dot4_module();
        if let Some(ll) = verify_bc("bits-dot4", &b1) {
            assert!(ll.contains("air.clz.i32"));
            assert!(!ll.contains("sub i32 31"), "FirstbitHi must not emit 31 - clz:\n{ll}");
            assert!(ll.contains("ashr i32"));
            assert!(ll.contains("sext i8"));
        }
        let b2 = build_c2_tex1d_and_getdim_module();
        if let Some(ll) = verify_bc("tex1d-gd", &b2) {
            assert!(ll.contains("air.get_width_texture_2d("), "Texture1D must map to 2d:\n{ll}");
            assert!(ll.contains("air.get_width_texture_buffer_1d("), "TypedBuffer getDimensions:\n{ll}");
            assert!(ll.contains("udiv i64"), "StructuredBuffer element count divide:\n{ll}");
        }
        let b3 = build_c2_frag_lod_dual_module();
        if let Some(ll) = verify_bc("lod-dual", &b3) {
            assert!(ll.contains("air.calculate_clamped_lod_texture_2d("));
            assert!(ll.contains("air.calculate_unclamped_lod_texture_2d("));
            assert!(ll.contains("i32 0, i32 1, !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"sv_target1\""), "dual-source metadata:\n{ll}");
        }
        let b4 = build_c2_fused_rect_mesh_module();
        if let Some(ll) = verify_bc("fused-rect", &b4) {
            assert!(ll.contains("air.set_primitive_count_mesh"));
            assert!(ll.contains("air.set_position_mesh"));
            assert!(ll.contains("air.set_index_mesh"));
            assert!(ll.contains("air.wg.barrier"));
        }
        let b5 = build_c2_const_global_table_module();
        if let Some(ll) = verify_bc("const-table", &b5) {
            assert!(ll.contains("addrspace(2) constant [8 x i32]"), "const global must be addrspace(2) constant:\n{ll}");
            assert!(ll.contains("!invariant.load"), "const global load must carry !invariant.load:\n{ll}");
        }
        let b6 = build_c2_handle_phi_module();
        if let Some(ll) = verify_bc("handle-phi", &b6) {
            assert!(ll.contains("phi i32"), "handle phi must lower to i32 phi:\n{ll}");
        }
    }

    fn build_d1_coalesce_module() -> Vec<u8> {
        use super::super::bitcode::{AirModule, BinOp as AirBinOp, CastOp as AirCastOp, Op as AirOp, Term as AirTerm};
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
        let mut out_vals = Vec::new();
        // Misaligned +4 byte start to explicitly verify align 4 vector load never faults.
        for off in [4i64, 8, 12, 16] {
            let c = air.c_i64(off);
            let g = air.emit(bb, i8_p1, AirOp::Gep { inbounds: true, pointee: i8_ty, ptr: AirV::Arg(0), indices: vec![c] });
            let p = air.emit(bb, f32_p1, AirOp::Cast { op: AirCastOp::Bitcast, v: g });
            let lf = air.emit(bb, f32_ty, AirOp::Load { ptr: p, align_log2: 2, volatile: false });
            let li = air.emit(bb, i32_ty, AirOp::Cast { op: AirCastOp::Bitcast, v: lf });
            out_vals.push(li);
        }
        let s01 = air.emit(bb, i32_ty, AirOp::Bin { op: AirBinOp::Add, a: out_vals[0], b: out_vals[1], fast_math: 0 });
        let s23 = air.emit(bb, i32_ty, AirOp::Bin { op: AirBinOp::Add, a: out_vals[2], b: out_vals[3], fast_math: 0 });
        let sum = air.emit(bb, i32_ty, AirOp::Bin { op: AirBinOp::Add, a: s01, b: s23, fast_math: 0 });
        air.emit(bb, void_ty, AirOp::Store { ptr: AirV::Arg(1), val: sum, align_log2: 2, volatile: false });
        air.terminate(bb, AirTerm::Ret);
        super::super::opt::optimise(&mut air, 0);
        let i32_c = air.i32();
        let mk_buf = |air: &mut AirModule, idx: u32, name: &str| {
            let c_idx = air.c_u32(idx);
            let c_one = air.c_u32(1);
            let vi = air.md_val(i32_c, c_idx);
            let s0 = air.md_str("air.buffer");
            let s1 = air.md_str("air.location_index");
            let vl = air.md_val(i32_c, c_idx);
            let v1 = air.md_val(i32_c, c_one);
            let s2 = air.md_str("air.read_write");
            let s3 = air.md_str("air.address_space");
            let s4 = air.md_str("air.arg_type_name");
            let s5 = air.md_str("uint*");
            let s6 = air.md_str("air.arg_name");
            let s7 = air.md_str(name);
            air.md_node(vec![Some(vi), Some(s0), Some(s1), Some(vl), Some(v1), Some(s2), Some(s3), Some(v1), Some(s4), Some(s5), Some(s6), Some(s7)])
        };
        let m0 = mk_buf(&mut air, 0, "src");
        let m1 = mk_buf(&mut air, 1, "dst");
        air.finish_kernel_metadata(1, vec![m0, m1]);
        air.write()
    }

    fn build_d1_coalesce_stress_module() -> Vec<u8> {
        use super::super::bitcode::{AirModule, CastOp as AirCastOp, Op as AirOp, Term as AirTerm};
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
        let mut out_idx = 0i64;
        let mut emit_run = |air: &mut AirModule, offs: &[i64], is_f32: bool, rev: bool| {
            let mut vals = Vec::new();
            let iter: Vec<i64> = if rev { offs.iter().rev().copied().collect() } else { offs.to_vec() };
            let mut by_off: Vec<(i64, AirV)> = Vec::new();
            for off in iter {
                let c = air.c_i64(off);
                let g = air.emit(bb, i8_p1, AirOp::Gep { inbounds: true, pointee: i8_ty, ptr: AirV::Arg(0), indices: vec![c] });
                let (pty, vty) = if is_f32 { (f32_p1, f32_ty) } else { (i32_p1, i32_ty) };
                let p = air.emit(bb, pty, AirOp::Cast { op: AirCastOp::Bitcast, v: g });
                let l = air.emit(bb, vty, AirOp::Load { ptr: p, align_log2: 2, volatile: false });
                let li = if is_f32 {
                    air.emit(bb, i32_ty, AirOp::Cast { op: AirCastOp::Bitcast, v: l })
                } else {
                    l
                };
                by_off.push((off, li));
            }
            by_off.sort_by_key(|&(o, _)| o);
            for (_, v) in by_off {
                vals.push(v);
            }
            for v in vals {
                let oc = air.c_i64(out_idx);
                let dp = air.emit(bb, i32_p1, AirOp::Gep { inbounds: true, pointee: i32_ty, ptr: AirV::Arg(1), indices: vec![oc] });
                air.emit(bb, void_ty, AirOp::Store { ptr: dp, val: v, align_log2: 2, volatile: false });
                out_idx += 1;
            }
        };
        // <3 x float> at +4, +8, +12, +20
        for start in [4i64, 8, 12, 20] {
            emit_run(&mut air, &[start, start + 4, start + 8], true, false);
        }
        // <3 x i32> at +4, +8, +12, +20
        for start in [4i64, 8, 12, 20] {
            emit_run(&mut air, &[start, start + 4, start + 8], false, false);
        }
        // <2 x float> at +4
        emit_run(&mut air, &[4, 8], true, false);
        // <4 x float> at +4 and +8
        emit_run(&mut air, &[4, 8, 12, 16], true, false);
        emit_run(&mut air, &[8, 12, 16, 20], true, false);
        // Negative-delta GEP: earliest load is at +12, lowest offset is at +4 (delta = -8).
        emit_run(&mut air, &[4, 8, 12], false, true);
        air.terminate(bb, AirTerm::Ret);
        super::super::opt::optimise(&mut air, 0);
        let mk_buf = |air: &mut AirModule, idx: u32, name: &str| {
            let c_idx = air.c_u32(idx);
            let c_one = air.c_u32(1);
            let vi = air.md_val(i32_ty, c_idx);
            let s0 = air.md_str("air.buffer");
            let s1 = air.md_str("air.location_index");
            let vl = air.md_val(i32_ty, c_idx);
            let v1 = air.md_val(i32_ty, c_one);
            let s2 = air.md_str("air.read_write");
            let s3 = air.md_str("air.address_space");
            let s4 = air.md_str("air.arg_type_name");
            let s5 = air.md_str("uint*");
            let s6 = air.md_str("air.arg_name");
            let s7 = air.md_str(name);
            air.md_node(vec![Some(vi), Some(s0), Some(s1), Some(vl), Some(v1), Some(s2), Some(s3), Some(v1), Some(s4), Some(s5), Some(s6), Some(s7)])
        };
        let m0 = mk_buf(&mut air, 0, "src");
        let m1 = mk_buf(&mut air, 1, "dst");
        air.finish_kernel_metadata(1, vec![m0, m1]);
        air.write()
    }

    fn build_d1_half_ms_ps_modules() -> (Vec<u8>, Vec<u8>) {
        use crate::emit::container::SigElement;
        // MS: 1 triangle, 3 vertices; COLOR0 (half4) + TEXCOORD0 (half3) written via storeVertexOutput.f32
        let mut ms = DxModule::default();
        let i32t = ms.int(32);
        let i8t = ms.int(8);
        let f32t = ms.float();
        let void_t = ms.void();
        let bb = ms.new_block();
        let sm_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t]);
        let sm_f = ms.function("dx.op.setMeshOutputCounts", sm_ty, Some(Attr::NoUnwind), false);
        let ei_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t, i32t, i32t]);
        let ei_f = ms.function("dx.op.emitIndices", ei_ty, Some(Attr::NoUnwind), false);
        let sv_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t, i32t]);
        let sv_f = ms.function("dx.op.storeVertexOutput.f32", sv_ty, Some(Attr::NoUnwind), false);
        let c0 = ms.i32(0);
        let c1 = ms.i32(1);
        let c2 = ms.i32(2);
        let c3 = ms.i32(3);
        let c168 = ms.i32(168);
        let c169 = ms.i32(169);
        let c171 = ms.i32(171);
        ms.call(bb, sm_f, vec![c168, c3, c1]);
        ms.call(bb, ei_f, vec![c169, c0, c0, c1, c2]);
        let f_m1 = ms.f32((-1.0f32).to_bits());
        let f_3 = ms.f32(3.0f32.to_bits());
        let f_0 = ms.f32(0);
        let f_1 = ms.f32(1.0f32.to_bits());
        let f_05 = ms.f32(0.5f32.to_bits());
        let f_025 = ms.f32(0.25f32.to_bits());
        let f_075 = ms.f32(0.75f32.to_bits());
        let verts = [(c0, f_m1, f_m1), (c1, f_3, f_m1), (c2, f_m1, f_3)];
        let cols_i8 = [ms.i8(0), ms.i8(1), ms.i8(2), ms.i8(3)];
        for (vi, px, py) in verts {
            for (ci, val) in [(cols_i8[0], px), (cols_i8[1], py), (cols_i8[2], f_0), (cols_i8[3], f_1)] {
                ms.call(bb, sv_f, vec![c171, c0, c0, ci, val, vi]);
            }
            // COLOR0 (sig 1, half4) = (1.0, 0.0, 0.0, 0.75)
            for (ci, val) in [(cols_i8[0], f_1), (cols_i8[1], f_0), (cols_i8[2], f_0), (cols_i8[3], f_075)] {
                ms.call(bb, sv_f, vec![c171, c1, c0, ci, val, vi]);
            }
            // TEXCOORD0 (sig 2, half3) = (0.0, 0.5, 0.25)
            for (ci, val) in [(cols_i8[0], f_0), (cols_i8[1], f_05), (cols_i8[2], f_025)] {
                ms.call(bb, sv_f, vec![c171, c2, c0, ci, val, vi]);
            }
        }
        ms.terminate(bb, DxTerm::Ret);
        let ms_out = [
            SigElement { name: "SV_Position".into(), index: 0, kind: 3, comp: 9, interp: 0, row: Some(0), col: 0, cols: 4, usage: 15, half: false },
            SigElement { name: "COLOR".into(), index: 0, kind: 0, comp: 9, interp: 2, row: Some(1), col: 0, cols: 4, usage: 15, half: true },
            SigElement { name: "TEXCOORD".into(), index: 0, kind: 0, comp: 9, interp: 2, row: Some(2), col: 0, cols: 3, usage: 7, half: true },
        ];
        let ms_spec = GfxSpec { stage: super::super::metallib::StageKind::Mesh, inputs: &[], outputs: &ms_out, prims: &[], mesh: Some(crate::emit::shader::Mesh { max_vertices: 3, max_primitives: 1, topology: 2 }), threads: Some([1, 1, 1]), early_depth: false, dual_source: false, hair_order: false };
        let ms_bc = lower_graphics_module_opts(&ms, &ms_spec, &[], false).expect("d1 ms half").0;

        // PS: COLOR0 (half4) + TEXCOORD0 (half3) -> SV_Target0 (half4) = (col.r, uv.g, uv.b, col.a)
        let mut ps = DxModule::default();
        let i32p = ps.int(32);
        let i8p = ps.int(8);
        let f16p = ps.half();
        let bbp = ps.new_block();
        let void_ps = ps.void();
        let li16_ty = ps.func_ty(f16p, vec![i32p, i32p, i32p, i8p, i32p]);
        let li16_f = ps.function("dx.op.loadInput.f16", li16_ty, Some(Attr::ReadNone), false);
        let so16_ty = ps.func_ty(void_ps, vec![i32p, i32p, i32p, i8p, f16p]);
        let so16_f = ps.function("dx.op.storeOutput.f16", so16_ty, Some(Attr::NoUnwind), false);
        let p0 = ps.i32(0);
        let p1 = ps.i32(1);
        let p4 = ps.i32(4);
        let p5 = ps.i32(5);
        let pu = ps.undef(i32p);
        let c8_0 = ps.i8(0);
        let c8_1 = ps.i8(1);
        let c8_2 = ps.i8(2);
        let c8_3 = ps.i8(3);
        let r = ps.call(bbp, li16_f, vec![p4, p0, p0, c8_0, pu]);
        let g = ps.call(bbp, li16_f, vec![p4, p1, p0, c8_1, pu]);
        let b = ps.call(bbp, li16_f, vec![p4, p1, p0, c8_2, pu]);
        let a = ps.call(bbp, li16_f, vec![p4, p0, p0, c8_3, pu]);
        for (ci, v) in [(c8_0, r), (c8_1, g), (c8_2, b), (c8_3, a)] {
            ps.call(bbp, so16_f, vec![p5, p0, p0, ci, v]);
        }
        ps.terminate(bbp, DxTerm::Ret);
        let ps_in = [
            SigElement { name: "COLOR".into(), index: 0, kind: 0, comp: 9, interp: 2, row: Some(0), col: 0, cols: 4, usage: 15, half: true },
            SigElement { name: "TEXCOORD".into(), index: 0, kind: 0, comp: 9, interp: 2, row: Some(1), col: 0, cols: 3, usage: 7, half: true },
        ];
        let ps_out = [SigElement { name: "SV_Target".into(), index: 0, kind: 16, comp: 9, interp: 0, row: Some(0), col: 0, cols: 4, usage: 15, half: true }];
        let ps_spec = GfxSpec { stage: super::super::metallib::StageKind::Fragment, inputs: &ps_in, outputs: &ps_out, prims: &[], mesh: None, threads: None, early_depth: false, dual_source: false, hair_order: false };
        let ps_bc = lower_graphics_module_opts(&ps, &ps_spec, &[], false).expect("d1 ms ps half").0;
        (ms_bc, ps_bc)
    }

    fn build_d1_half_varyings_modules() -> (Vec<u8>, Vec<u8>) {
        use crate::emit::container::SigElement;
        // VS: SV_VertexID -> SV_Position (float4) + COLOR0 (half4)
        let mut vs = DxModule::default();
        let i32t = vs.int(32);
        let i8t_vs = vs.int(8);
        let void_vs = vs.void();
        let f16t = vs.half();
        let f32t = vs.float();
        let bb = vs.new_block();
        let li_ty = vs.func_ty(i32t, vec![i32t, i32t, i32t, i8t_vs, i32t]);
        let li_f = vs.function("dx.op.loadInput.i32", li_ty, Some(Attr::ReadNone), false);
        let so_f32_ty = vs.func_ty(void_vs, vec![i32t, i32t, i32t, i8t_vs, f32t]);
        let so_f32 = vs.function("dx.op.storeOutput.f32", so_f32_ty, Some(Attr::NoUnwind), false);
        let so_f16_ty = vs.func_ty(void_vs, vec![i32t, i32t, i32t, i8t_vs, f16t]);
        let so_f16 = vs.function("dx.op.storeOutput.f16", so_f16_ty, Some(Attr::NoUnwind), false);
        let c0 = vs.i32(0);
        let c1 = vs.i32(1);
        let c4 = vs.i32(4);
        let c5 = vs.i32(5);
        let iu = vs.undef(i32t);
        let c0_i8 = vs.i8(0);
        let c1_i8 = vs.i8(1);
        let c2_i8 = vs.i8(2);
        let c3_i8 = vs.i8(3);
        let vid = vs.call(bb, li_f, vec![c4, c0, c0, c0_i8, iu]);
        let is1 = vs.cmp(bb, 32, vid, c1);
        let c2 = vs.i32(2);
        let is2 = vs.cmp(bb, 32, vid, c2);
        let f_m1 = vs.f32((-1.0f32).to_bits());
        let f_3 = vs.f32(3.0f32.to_bits());
        let f_0 = vs.f32(0);
        let f_1 = vs.f32(1.0f32.to_bits());
        let px = vs.select(bb, is1, f_3, f_m1);
        let py = vs.select(bb, is2, f_3, f_m1);
        for (ci, val) in [(c0_i8, px), (c1_i8, py), (c2_i8, f_0), (c3_i8, f_1)] {
            vs.call(bb, so_f32, vec![c5, c0, c0, ci, val]);
        }
        let h_1 = vs.cast(bb, crate::emit::bitcode::Cast::FpTrunc, f_1, f16t); // 1.0
        let f_05 = vs.f32(0.5f32.to_bits());
        let h_05 = vs.cast(bb, crate::emit::bitcode::Cast::FpTrunc, f_05, f16t); // 0.5
        let f_025 = vs.f32(0.25f32.to_bits());
        let h_025 = vs.cast(bb, crate::emit::bitcode::Cast::FpTrunc, f_025, f16t); // 0.25
        for (ci, val) in [(c0_i8, h_1), (c1_i8, h_05), (c2_i8, h_025), (c3_i8, h_1)] {
            vs.call(bb, so_f16, vec![c5, c1, c0, ci, val]);
        }
        vs.terminate(bb, DxTerm::Ret);
        let vs_in = [SigElement { name: "SV_VertexID".into(), index: 0, kind: 1, comp: 5, interp: 0, row: Some(0), col: 0, cols: 1, usage: 1, half: false }];
        let vs_out = [
            SigElement { name: "SV_Position".into(), index: 0, kind: 3, comp: 9, interp: 0, row: Some(0), col: 0, cols: 4, usage: 15, half: false },
            SigElement { name: "COLOR".into(), index: 0, kind: 0, comp: 9, interp: 2, row: Some(1), col: 0, cols: 4, usage: 15, half: true },
        ];
        let vs_spec = GfxSpec { stage: super::super::metallib::StageKind::Vertex, inputs: &vs_in, outputs: &vs_out, prims: &[], mesh: None, threads: None, early_depth: false, dual_source: false, hair_order: false };
        let vs_bc = lower_graphics_module_opts(&vs, &vs_spec, &[], false).expect("d1 vs half").0;

        // PS: COLOR0 (half4) -> SV_Target0 (half4)
        let mut ps = DxModule::default();
        let i32p = ps.int(32);
        let i8p = ps.int(8);
        let f16p = ps.half();
        let bbp = ps.new_block();
        let void_ps = ps.void();
        let li16_ty = ps.func_ty(f16p, vec![i32p, i32p, i32p, i8p, i32p]);
        let li16_f = ps.function("dx.op.loadInput.f16", li16_ty, Some(Attr::ReadNone), false);
        let so16_ty = ps.func_ty(void_ps, vec![i32p, i32p, i32p, i8p, f16p]);
        let so16_f = ps.function("dx.op.storeOutput.f16", so16_ty, Some(Attr::NoUnwind), false);
        let p0 = ps.i32(0);
        let p4 = ps.i32(4);
        let p5 = ps.i32(5);
        let pu = ps.undef(i32p);
        for ci in 0..4u8 {
            let c8 = ps.i8(ci);
            let v = ps.call(bbp, li16_f, vec![p4, p0, p0, c8, pu]);
            ps.call(bbp, so16_f, vec![p5, p0, p0, c8, v]);
        }
        ps.terminate(bbp, DxTerm::Ret);
        let ps_in = [SigElement { name: "COLOR".into(), index: 0, kind: 0, comp: 9, interp: 2, row: Some(0), col: 0, cols: 4, usage: 15, half: true }];
        let ps_out = [SigElement { name: "SV_Target".into(), index: 0, kind: 16, comp: 9, interp: 0, row: Some(0), col: 0, cols: 4, usage: 15, half: true }];
        let ps_spec = GfxSpec { stage: super::super::metallib::StageKind::Fragment, inputs: &ps_in, outputs: &ps_out, prims: &[], mesh: None, threads: None, early_depth: false, dual_source: false, hair_order: false };
        let ps_bc = lower_graphics_module_opts(&ps, &ps_spec, &[], false).expect("d1 ps half").0;
        (vs_bc, ps_bc)
    }

    fn build_d1_f16_rne_module() -> Vec<u8> {
        use super::super::bitcode::{AirModule, CastOp as AirCastOp, Op as AirOp, Term as AirTerm};
        let mut air = AirModule::new();
        let void_ty = air.void();
        let i32_ty = air.i32();
        let i64_ty = air.i64();
        let f16_ty = air.half();
        let f32_ty = air.f32();
        let f32_p1 = air.ptr(f32_ty, 1);
        let i16_ty = air.i16();
        let i16_p1 = air.ptr(i16_ty, 1);
        let v3i32 = air.vec(3, i32_ty);
        air.define_entry("main", vec![f32_p1, i16_p1, v3i32]);
        let bb = air.add_block();
        let c0_i = air.c_i32(0);
        let gid = air.emit(bb, i32_ty, AirOp::ExtractElement { vec: AirV::Arg(2), idx: c0_i });
        let g64 = air.emit(bb, i64_ty, AirOp::Cast { op: AirCastOp::ZExt, v: gid });
        let sp = air.emit(bb, f32_p1, AirOp::Gep { inbounds: true, pointee: f32_ty, ptr: AirV::Arg(0), indices: vec![g64] });
        let fv = air.emit(bb, f32_ty, AirOp::Load { ptr: sp, align_log2: 2, volatile: false });
        let hv = air.emit(bb, f16_ty, AirOp::Cast { op: AirCastOp::FpTrunc, v: fv });
        let bv = air.emit(bb, i16_ty, AirOp::Cast { op: AirCastOp::Bitcast, v: hv });
        let dp = air.emit(bb, i16_p1, AirOp::Gep { inbounds: true, pointee: i16_ty, ptr: AirV::Arg(1), indices: vec![g64] });
        air.emit(bb, void_ty, AirOp::Store { ptr: dp, val: bv, align_log2: 1, volatile: false });
        air.terminate(bb, AirTerm::Ret);
        let mk_buf = |air: &mut AirModule, idx: u32, tn: &str, name: &str| {
            let c_idx = air.c_u32(idx);
            let c_one = air.c_u32(1);
            let vi = air.md_val(i32_ty, c_idx);
            let s0 = air.md_str("air.buffer");
            let s1 = air.md_str("air.location_index");
            let v1 = air.md_val(i32_ty, c_one);
            let s2 = air.md_str("air.read_write");
            let s3 = air.md_str("air.address_space");
            let s4 = air.md_str("air.arg_type_name");
            let s5 = air.md_str(tn);
            let s6 = air.md_str("air.arg_name");
            let s7 = air.md_str(name);
            air.md_node(vec![Some(vi), Some(s0), Some(s1), Some(vi), Some(v1), Some(s2), Some(s3), Some(v1), Some(s4), Some(s5), Some(s6), Some(s7)])
        };
        let m0 = mk_buf(&mut air, 0, "float*", "src");
        let m1 = mk_buf(&mut air, 1, "ushort*", "dst");
        let m2 = {
            let c_two = air.c_u32(2);
            let vi = air.md_val(i32_ty, c_two);
            let s0 = air.md_str("air.thread_position_in_grid");
            let s1 = air.md_str("air.arg_type_name");
            let s2 = air.md_str("uint3");
            let s3 = air.md_str("air.arg_name");
            let s4 = air.md_str("gid");
            air.md_node(vec![Some(vi), Some(s0), Some(s1), Some(s2), Some(s3), Some(s4)])
        };
        air.finish_kernel_metadata(64, vec![m0, m1, m2]);
        air.write()
    }

    #[test]
    fn d1_half_varyings_and_new_fixtures_verify() {
        let opt = "/opt/homebrew/opt/llvm/bin/opt";
        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        let verify_bc = |tag: &str, bc: &[u8]| -> Option<String> {
            if !std::path::Path::new(opt).exists() || !std::path::Path::new(dis).exists() {
                return None;
            }
            let tmp = std::env::temp_dir().join(format!("hayt-air-d1-{tag}.bc"));
            std::fs::write(&tmp, bc).unwrap();
            let v = std::process::Command::new(opt)
                .args(["-mtriple=aarch64-apple-macosx", "-passes=verify", "-disable-output"])
                .arg(&tmp)
                .output()
                .unwrap();
            assert!(v.status.success(), "opt verify {tag} failed: {}", String::from_utf8_lossy(&v.stderr));
            let d = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
            let _ = std::fs::remove_file(&tmp);
            assert!(d.status.success());
            Some(String::from_utf8_lossy(&d.stdout).into_owned())
        };
        let (vs_bc, ps_bc) = build_d1_half_varyings_modules();
        if let Some(ll) = verify_bc("vs-half", &vs_bc) {
            assert!(ll.contains("<4 x half>") && ll.contains("!\"half4\""), "VS half4 output missing:\n{ll}");
        }
        if let Some(ll) = verify_bc("ps-half", &ps_bc) {
            assert!(ll.contains("<4 x half>") && ll.contains("!\"half4\""), "PS half4 in/out missing:\n{ll}");
        }
        let c_bc = build_d1_coalesce_module();
        if let Some(ll) = verify_bc("coalesce", &c_bc) {
            assert!(ll.contains("load <4 x i32>, ptr addrspace(1)") && !ll.contains("align 16"));
        }
        let (ms_bc, ms_ps_bc) = build_d1_half_ms_ps_modules();
        if let Some(ll) = verify_bc("ms-half", &ms_bc) {
            assert!(ll.contains("@air.set_vertex_data_mesh.v4f16"), "MS half4 write missing:\n{ll}");
            assert!(ll.contains("@air.set_vertex_data_mesh.v3f16"), "MS half3 write missing:\n{ll}");
            assert!(ll.contains("fptrunc float"), "MS storeVertexOutput.f32 -> half fptrunc missing:\n{ll}");
        }
        if let Some(ll) = verify_bc("ms-ps-half", &ms_ps_bc) {
            assert!(ll.contains("<4 x half>") && ll.contains("<3 x half>"), "PS half4/half3 inputs missing:\n{ll}");
        }
        let r_bc = build_d1_f16_rne_module();
        let _ = verify_bc("f16-rne", &r_bc);
    }

    fn build_b1_view_ends_module() -> Vec<u8> {
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let dims_t = m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let void_t = m.void();
        let bb = m.new_block();

        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let mk_hp_ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let mk_hp = m.function("dx.op.createHandleFromHeap", mk_hp_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let gd_ty = m.func_ty(dims_t, vec![i32t, handle_t, i32t]);
        let gd_f = m.function("dx.op.getDimensions", gd_ty, Some(Attr::ReadOnly), false);
        let ld_ty = m.func_ty(res_i32, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let ld_f = m.function("dx.op.rawBufferLoad.i32", ld_ty, Some(Attr::ReadOnly), false);
        let st_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c11 = m.i32(11);
        let c72 = m.i32(72);
        let c93 = m.i32(93);
        let c139 = m.i32(139);
        let c140 = m.i32(140);
        let c216 = m.i32(216);
        let c217 = m.i32(217);
        let c218 = m.i32(218);
        let c1_i8 = m.i8(1);
        let fl = m.bool(false);
        let iu = m.undef(i32t);

        let uav_b = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_uav = m.call(bb, mk_h, vec![c217, uav_b, c0, fl]);
        let hr = m.call(bb, mk_hp, vec![c218, c0, fl, fl]);
        let p_raw = m.aggregate(props_t, &[c11, c0]);
        let h_raw = m.call(bb, ann, vec![c216, hr, p_raw]);

        let tid = m.call(bb, tid_f, vec![c93, c0]);
        let off = m.bin(bb, Bin::Mul, tid, c4);
        let dims = m.call(bb, gd_f, vec![c72, h_raw, c0]);
        let view_bytes = m.extract(bb, dims, 0);
        let in_bounds = m.cmp(bb, 36, off, view_bytes); // ICMP_ULT
        let ld = m.call(bb, ld_f, vec![c139, h_raw, off, iu, c1_i8, c4]);
        let w = m.extract(bb, ld, 0);
        let val = m.select(bb, in_bounds, w, c0);
        let _ = m.call(bb, st_f, vec![c140, h_uav, off, iu, val, iu, iu, iu, c1_i8, c4]);
        m.terminate(bb, Term::Ret);
        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        lower_compute_module_opts(&m, [4, 1, 1], &slots, false).expect("lower b1 view_ends")
    }

    fn build_b1_cube_array_module() -> Vec<u8> {
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let f32t = m.float();
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let res_f32 = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let dims_t = m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let void_t = m.void();
        let bb = m.new_block();

        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let mk_hp_ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let mk_hp = m.function("dx.op.createHandleFromHeap", mk_hp_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let sl_ty = m.func_ty(res_f32, vec![i32t, handle_t, handle_t, f32t, f32t, f32t, f32t, i32t, i32t, i32t, f32t]);
        let sl_f = m.function("dx.op.sampleLevel.f32", sl_ty, Some(Attr::ReadOnly), false);
        let gd_ty = m.func_ty(dims_t, vec![i32t, handle_t, i32t]);
        let gd_f = m.function("dx.op.getDimensions", gd_ty, Some(Attr::ReadOnly), false);
        let st_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c9 = m.i32(9);
        let c16 = m.i32(16);
        let c62 = m.i32(62);
        let c72 = m.i32(72);
        let c140 = m.i32(140);
        let c216 = m.i32(216);
        let c217 = m.i32(217);
        let c218 = m.i32(218);
        let c1_i8 = m.i8(1);
        let c3_i8 = m.i8(3);
        let c15_i8 = m.i8(15);
        let fl = m.bool(false);
        let tr = m.bool(true);
        let iu = m.undef(i32t);
        let f0 = m.f32(0);
        let f1 = m.f32(1.0f32.to_bits());

        let uav_b = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_uav = m.call(bb, mk_h, vec![c217, uav_b, c0, fl]);
        let htr = m.call(bb, mk_hp, vec![c218, c0, fl, fl]);
        let p_ca = m.aggregate(props_t, &[c9, c0]);
        let h_ca = m.call(bb, ann, vec![c216, htr, p_ca]);
        let h_smp = m.call(bb, mk_hp, vec![c218, c0, tr, fl]);

        // Sample +Z face (0, 0, 1) on cube slice 0 and slice 1 at LOD 0.
        let s0 = m.call(bb, sl_f, vec![c62, h_ca, h_smp, f0, f0, f1, f0, iu, iu, iu, f0]);
        let s1 = m.call(bb, sl_f, vec![c62, h_ca, h_smp, f0, f0, f1, f1, iu, iu, iu, f0]);
        let r0_f = m.extract(bb, s0, 0);
        let r1_f = m.extract(bb, s1, 0);
        let r0_i = m.cast(bb, Cast::Bitcast, r0_f, i32t);
        let r1_i = m.cast(bb, Cast::Bitcast, r1_f, i32t);
        let dims = m.call(bb, gd_f, vec![c72, h_ca, c0]);
        let w = m.extract(bb, dims, 0);
        let h = m.extract(bb, dims, 1);
        let arr = m.extract(bb, dims, 2);
        let mips = m.extract(bb, dims, 3);
        let _ = m.call(bb, st_f, vec![c140, h_uav, c0, iu, r0_i, r1_i, w, h, c15_i8, c4]);
        let _ = m.call(bb, st_f, vec![c140, h_uav, c16, iu, arr, mips, iu, iu, c3_i8, c4]);
        m.terminate(bb, Term::Ret);
        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        lower_compute_module_opts(&m, [1, 1, 1], &slots, false).expect("lower b1 cube_array")
    }

    #[test]
    fn b1_view_ends_and_cube_array_verify() {
        let opt = "/opt/homebrew/opt/llvm/bin/opt";
        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        let verify_bc = |tag: &str, bc: &[u8]| -> Option<String> {
            if !std::path::Path::new(opt).exists() || !std::path::Path::new(dis).exists() {
                return None;
            }
            let tmp = std::env::temp_dir().join(format!("hayt-air-b1-{tag}.bc"));
            std::fs::write(&tmp, bc).unwrap();
            let v = std::process::Command::new(opt)
                .args(["-mtriple=aarch64-apple-macosx", "-passes=verify", "-disable-output"])
                .arg(&tmp)
                .output()
                .unwrap();
            assert!(v.status.success(), "opt verify {tag} failed: {}", String::from_utf8_lossy(&v.stderr));
            let d = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
            let _ = std::fs::remove_file(&tmp);
            assert!(d.status.success());
            Some(String::from_utf8_lossy(&d.stdout).into_owned())
        };
        let ve_bc = build_b1_view_ends_module();
        let _ = verify_bc("view-ends", &ve_bc);
        let ca_bc = build_b1_cube_array_module();
        if let Some(ll) = verify_bc("cube-array", &ca_bc) {
            assert!(ll.contains("air.sample_texture_cube_array.v4f32"), "missing cube array sample:\n{ll}");
            assert!(ll.contains("air.get_array_size_texture_cube_array"), "missing cube array size:\n{ll}");
        }
    }

    #[test]
    fn geom_stage_omits_air_binop_fast_math_flags() {
        use crate::emit::container::SigElement;
        let build_stage = |stage: super::super::metallib::StageKind| -> Vec<u8> {
            let mut m = DxModule::default();
            m.fast_math_flags = 0x19;
            let i32t = m.int(32);
            let i8t = m.int(8);
            let f32t = m.float();
            let void_t = m.void();
            let bb = m.new_block();
            let li_ty = m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
            let li_f = m.function("dx.op.loadInput.f32", li_ty, Some(Attr::ReadNone), false);
            let so_ty = m.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t]);
            let so_f = m.function("dx.op.storeOutput.f32", so_ty, Some(Attr::NoUnwind), false);
            let c0 = m.i32(0);
            let c4 = m.i32(4);
            let c5 = m.i32(5);
            let iu = m.undef(i32t);
            let c0_i8 = m.i8(0);
            let c1_i8 = m.i8(1);
            let f1 = m.f32(1.0f32.to_bits());
            let x = m.call(bb, li_f, vec![c4, c0, c0, c0_i8, iu]);
            let y = m.call(bb, li_f, vec![c4, c0, c0, c1_i8, iu]);
            let sum = m.bin(bb, crate::emit::bitcode::Bin::Add, x, y);
            m.call(bb, so_f, vec![c5, c0, c0, c0_i8, sum]);
            for ci in 1..4u8 {
                let ci8 = m.i8(ci);
                m.call(bb, so_f, vec![c5, c0, c0, ci8, f1]);
            }
            m.terminate(bb, DxTerm::Ret);
            let (inputs, outputs) = if stage == super::super::metallib::StageKind::Vertex {
                (
                    vec![SigElement { name: "POSITION".into(), index: 0, kind: 0, comp: 9, interp: 0, row: Some(0), col: 0, cols: 4, usage: 15, half: false }],
                    vec![SigElement { name: "SV_Position".into(), index: 0, kind: 3, comp: 9, interp: 0, row: Some(0), col: 0, cols: 4, usage: 15, half: false }],
                )
            } else {
                (
                    vec![SigElement { name: "COLOR".into(), index: 0, kind: 0, comp: 9, interp: 2, row: Some(0), col: 0, cols: 4, usage: 15, half: false }],
                    vec![SigElement { name: "SV_Target".into(), index: 0, kind: 16, comp: 9, interp: 0, row: Some(0), col: 0, cols: 4, usage: 15, half: false }],
                )
            };
            let spec = GfxSpec { stage, inputs: &inputs, outputs: &outputs, prims: &[], mesh: None, threads: None, early_depth: false, dual_source: false, hair_order: false };
            lower_graphics_module_opts(&m, &spec, &[], false).expect("stage lowers").0
        };

        let vs_bc = build_stage(super::super::metallib::StageKind::Vertex);
        let ps_bc = build_stage(super::super::metallib::StageKind::Fragment);
        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        let opt = "/opt/homebrew/opt/llvm/bin/opt";
        if std::path::Path::new(dis).exists() && std::path::Path::new(opt).exists() {
            for (tag, bc, expect_fmf) in [("vs", &vs_bc, false), ("ps", &ps_bc, true)] {
                let tmp = std::env::temp_dir().join(format!("hayt-air-fmf-{tag}.bc"));
                std::fs::write(&tmp, bc).unwrap();
                let v = std::process::Command::new(opt)
                    .args(["-mtriple=aarch64-apple-macosx", "-passes=verify", "-disable-output"])
                    .arg(&tmp)
                    .output()
                    .unwrap();
                assert!(v.status.success(), "opt verify {tag} failed: {}", String::from_utf8_lossy(&v.stderr));
                let d = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
                let _ = std::fs::remove_file(&tmp);
                assert!(d.status.success());
                let ll = String::from_utf8_lossy(&d.stdout);
                if expect_fmf {
                    assert!(ll.contains("fadd reassoc nsz arcp contract afn float"), "PS should keep 0xf8 FMF:\n{ll}");
                } else {
                    assert!(ll.contains("fadd float "), "VS must emit strict fadd without FMF:\n{ll}");
                    assert!(!ll.contains("contract"), "VS must omit contract flag:\n{ll}");
                    assert!(!ll.contains("reassoc"), "VS must omit reassoc flag:\n{ll}");
                }
            }
        }
    }

    /// A mesh program run as compute (`Module::geometry_math`) takes the mesh stage's float
    /// rules: lowered with fast flags set, it is the program lowered without them.
    #[test]
    fn compute_force_precise_math_omits_air_binop_fast_math_flags() {
        let build_compute = |force_precise: bool| -> Vec<u8> {
            let mut m = DxModule::default();
            m.fast_math_flags = 0x19;
            let i1t = m.int(1);
            let i32t = m.int(32);
            let i8t = m.int(8);
            let f32t = m.float();
            let void_t = m.void();
            let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let i8p = m.ptr(i8t);
            let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
            let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let res_ret_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let bb = m.new_block();
            let ch_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
            let ch_f = m.function("dx.op.createHandleFromBinding", ch_ty, Some(Attr::ReadNone), false);
            let an_ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
            let an_f = m.function("dx.op.annotateHandle", an_ty, Some(Attr::ReadNone), false);
            let ld_ty = m.func_ty(res_ret_f, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
            let ld_f = m.function("dx.op.rawBufferLoad.f32", ld_ty, Some(Attr::ReadOnly), false);
            let st_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, f32t, f32t, f32t, f32t, i8t, i32t]);
            let st_f = m.function("dx.op.rawBufferStore.f32", st_ty, Some(Attr::NoUnwind), false);
            let c0 = m.i32(0);
            let c1 = m.i32(1);
            let c4 = m.i32(4);
            let c139 = m.i32(139);
            let c140 = m.i32(140);
            let c216 = m.i32(216);
            let c217 = m.i32(217);
            let c4107 = m.i32(4107);
            let b1 = m.i8(1);
            let b3 = m.i8(3);
            let b_false = m.bool(false);
            let bind = m.aggregate(bind_t, &[c0, c0, c1, b1]);
            let h = m.call(bb, ch_f, vec![c217, bind, c0, b_false]);
            let props = m.aggregate(props_t, &[c4107, c0]);
            let h = m.call(bb, an_f, vec![c216, h, props]);
            let iu = m.undef(i32t);
            let fu = m.undef(f32t);
            let r = m.call(bb, ld_f, vec![c139, h, c0, iu, b3, c4]);
            let x = m.extract(bb, r, 0);
            let y = m.extract(bb, r, 1);
            let sum = m.bin(bb, crate::emit::bitcode::Bin::Add, x, y);
            m.call(bb, st_f, vec![c140, h, c0, iu, sum, fu, fu, fu, b1, c4]);
            m.terminate(bb, DxTerm::Ret);
            let slots = [TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
            lower_compute_module_with_meta_opts(&m, [32, 1, 1], &slots, false, force_precise)
                .expect("compute shader lowers")
                .0
        };

        let fast_bc = build_compute(false);
        let precise_bc = build_compute(true);
        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        let opt = "/opt/homebrew/opt/llvm/bin/opt";
        if std::path::Path::new(dis).exists() && std::path::Path::new(opt).exists() {
            for (tag, bc, expect_fmf) in [("cs-fast", &fast_bc, true), ("cs-precise", &precise_bc, false)] {
                let tmp = std::env::temp_dir().join(format!("hayt-air-cs-fmf-{tag}.bc"));
                std::fs::write(&tmp, bc).unwrap();
                let v = std::process::Command::new(opt)
                    .args(["-mtriple=aarch64-apple-macosx", "-passes=verify", "-disable-output"])
                    .arg(&tmp)
                    .output()
                    .unwrap();
                assert!(v.status.success(), "opt verify {tag} failed: {}", String::from_utf8_lossy(&v.stderr));
                let d = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
                let _ = std::fs::remove_file(&tmp);
                assert!(d.status.success());
                let ll = String::from_utf8_lossy(&d.stdout);
                if expect_fmf {
                    assert!(ll.contains("fadd reassoc nsz arcp contract afn float"), "default CS should keep FMF:\n{ll}");
                } else {
                    assert!(ll.contains("fadd float "), "precise CS must emit strict fadd without FMF:\n{ll}");
                    assert!(!ll.contains("contract"), "precise CS must omit contract flag:\n{ll}");
                    assert!(!ll.contains("reassoc"), "precise CS must omit reassoc flag:\n{ll}");
                }
            }
        }
    }

    /// Float-to-int casts clamp like D3D: NaN gives 0 and values past the
    /// range saturate at the largest f32 below the integer limit, for signed
    /// and unsigned, constants and values alike.
    #[test]
    fn float_to_int_casts_clamp_and_keep_nan_at_zero() {
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let f32t = m.float();
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let void_t = m.void();
        let bb = m.new_block();
        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let st_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c93 = m.i32(93);
        let c140 = m.i32(140);
        let c217 = m.i32(217);
        let c1_i8 = m.i8(1);
        let c15_i8 = m.i8(15);
        let off = m.i32(4);
        let f = m.bool(false);
        let iu = m.undef(i32t);
        let f_big = m.f32(3.0e9f32.to_bits());
        let f_neg = m.f32((-5.0f32).to_bits());
        let f_nan = m.f32(0x7fc0_0000);

        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_uav = m.call(bb, mk_h, vec![c217, uav_bind, c0, f]);
        let tid = m.call(bb, tid_f, vec![c93, c0]);
        let tid_f32 = m.cast(bb, Cast::UiToFp, tid, f32t);
        let s_var = m.cast(bb, Cast::FpToSi, tid_f32, i32t);
        let u_var = m.cast(bb, Cast::FpToUi, tid_f32, i32t);
        let s_neg = m.cast(bb, Cast::FpToSi, f_neg, i32t);
        let u_neg = m.cast(bb, Cast::FpToUi, f_neg, i32t);
        let s_big = m.cast(bb, Cast::FpToSi, f_big, i32t);
        let u_big = m.cast(bb, Cast::FpToUi, f_big, i32t);
        let s_nan = m.cast(bb, Cast::FpToSi, f_nan, i32t);
        let u_nan = m.cast(bb, Cast::FpToUi, f_nan, i32t);
        let s0 = m.bin(bb, Bin::Add, s_var, u_var);
        let s1 = m.bin(bb, Bin::Add, s_neg, u_neg);
        let s2 = m.bin(bb, Bin::Add, s_big, u_big);
        let s3 = m.bin(bb, Bin::Add, s_nan, u_nan);
        let a01 = m.bin(bb, Bin::Add, s0, s1);
        let a23 = m.bin(bb, Bin::Add, s2, s3);
        let sum = m.bin(bb, Bin::Add, a01, a23);
        let _ = m.call(bb, st_f, vec![c140, h_uav, c0, iu, sum, iu, iu, iu, c15_i8, off]);
        m.terminate(bb, Term::Ret);

        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        let bc = lower_compute_module(&m, [32, 1, 1], &slots)
            .unwrap_or_else(|| panic!("lower float-to-int fixture: {:?}", crate::emit::queries::last_why()));
        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        if !std::path::Path::new(dis).exists() {
            return;
        }
        let tmp = std::env::temp_dir().join("hayt-air-float-to-int.bc");
        std::fs::write(&tmp, &bc).unwrap();
        let out = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(out.status.success(), "llvm-dis failed: {}", String::from_utf8_lossy(&out.stderr));
        let txt = String::from_utf8_lossy(&out.stdout);
        // Both limits and the zero fallback are present, and the fptosi/fptoui
        // take a selected value rather than the original float.
        assert!(txt.contains("fptosi float %") && txt.contains("fptoui float %"), "expected fptosi/fptoui after clamps:\n{txt}");
        assert_eq!(txt.matches("fptosi float").count(), 4, "expected 4 signed casts:\n{txt}");
        assert_eq!(txt.matches("fptoui float").count(), 4, "expected 4 unsigned casts:\n{txt}");
        assert!(txt.contains("2147483520") || txt.contains("0x4EFFFFFF") || txt.contains("2.1474835e+09"), "missing signed high clamp:\n{txt}");
        assert!(txt.contains("4294967040") || txt.contains("0x4F7FFFFF") || txt.contains("4.2949670e+09"), "missing unsigned high clamp:\n{txt}");
        assert!(txt.contains("2147483647"), "missing signed integer saturation:\n{txt}");
        assert!(txt.contains("-1") || txt.contains("4294967295"), "missing unsigned integer saturation:\n{txt}");
        assert!(txt.contains("fcmp uno float"), "missing NaN test:\n{txt}");
    }

    /// `waveReadLaneAt` and `quadReadLaneAt` mask the lane they shuffle with
    /// to the wave (0..31) and the quad (0..3), constant or computed.
    #[test]
    fn shuffle_lanes_are_masked_to_wave_and_quad() {
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let f32t = m.float();
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let void_t = m.void();
        let bb = m.new_block();
        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let rli_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let rli_f = m.function("dx.op.waveReadLaneAt.i32", rli_ty, Some(Attr::NoUnwind), false);
        let rlf_ty = m.func_ty(f32t, vec![i32t, f32t, i32t]);
        let rlf_f = m.function("dx.op.waveReadLaneAt.f32", rlf_ty, Some(Attr::NoUnwind), false);
        let qli_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let qli_f = m.function("dx.op.quadReadLaneAt.i32", qli_ty, Some(Attr::NoUnwind), false);
        let st_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c93 = m.i32(93);
        let c117 = m.i32(117);
        let c122 = m.i32(122);
        let c140 = m.i32(140);
        let c217 = m.i32(217);
        let c32 = m.i32(32);
        let c34 = m.i32(34);
        let c37 = m.i32(37);
        let c9 = m.i32(9);
        let c7 = m.i32(7);
        let c0_i8 = m.i8(0);
        let c1_i8 = m.i8(1);
        let f = m.bool(false);
        let iu = m.undef(i32t);

        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_uav = m.call(bb, mk_h, vec![c217, uav_bind, c0, f]);
        let tid = m.call(bb, tid_f, vec![c93, c0]);
        // Constant lanes outside the wave/quad, a constant lane inside, and
        // computed lanes (tid + 32, tid + 7).
        let k32 = m.call(bb, rli_f, vec![c117, tid, c32]);
        let k37 = m.call(bb, rli_f, vec![c117, tid, c37]);
        let k9 = m.call(bb, rli_f, vec![c117, tid, c9]);
        let dyn_wave = m.bin(bb, Bin::Add, tid, c34);
        let d32 = m.call(bb, rli_f, vec![c117, tid, dyn_wave]);
        let kf = m.cast(bb, Cast::UiToFp, tid, f32t);
        let cf = m.call(bb, rlf_f, vec![c117, kf, c34]);
        let cf_bits = m.cast(bb, Cast::Bitcast, cf, i32t);
        let qconst = m.call(bb, qli_f, vec![c122, tid, c7]);
        let dyn_quad = m.bin(bb, Bin::Add, tid, c9);
        let qdyn = m.call(bb, qli_f, vec![c122, tid, dyn_quad]);
        let sum0 = m.bin(bb, Bin::Add, k32, k37);
        let sum1 = m.bin(bb, Bin::Add, k9, d32);
        let sum2 = m.bin(bb, Bin::Add, sum0, sum1);
        let sum3 = m.bin(bb, Bin::Add, cf_bits, qconst);
        let sum = m.bin(bb, Bin::Add, sum2, sum3);
        let sum = m.bin(bb, Bin::Add, sum, qdyn);
        let _ = m.call(bb, st_f, vec![c140, h_uav, c0, iu, sum, iu, iu, iu, c0_i8, c4]);
        m.terminate(bb, Term::Ret);

        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        let bc = lower_compute_module(&m, [32, 1, 1], &slots).expect("lower shuffle fixture");
        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        if !std::path::Path::new(dis).exists() {
            return;
        }
        let tmp = std::env::temp_dir().join("hayt-air-shuffle-lanes.bc");
        std::fs::write(&tmp, &bc).unwrap();
        let out = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(out.status.success(), "llvm-dis failed: {}", String::from_utf8_lossy(&out.stderr));
        let txt = String::from_utf8_lossy(&out.stdout);
        // Masked wave lanes: constants 32 -> 0, 37 -> 5, 9 -> 9; computed `and i32 %.., 31`.
        assert!(txt.contains("@air.simd_shuffle.u.i32(i32 %") && txt.contains(", i16 0)"), "constant wave lane 32 should mask to 0:\n{txt}");
        assert!(txt.contains(", i16 5)"), "constant wave lane 37 should mask to 5:\n{txt}");
        assert!(txt.contains(", i16 9)"), "constant wave lane 9 should stay 9:\n{txt}");
        assert!(txt.contains("@air.simd_shuffle.f32(float %") && txt.contains(", i16 2)"), "constant float wave lane 34 should mask to 2:\n{txt}");
        assert!(txt.contains("and i32 %") && txt.contains(", 31"), "computed wave lane mask should be 31:\n{txt}");
        // Masked quad lanes: constant 7 -> 3; computed mask 3.
        assert!(txt.contains("@air.quad_shuffle.u.i32(i32 %") && txt.contains(", i16 3)"), "constant quad lane should fold to 3:\n{txt}");
        assert!(txt.contains("and i32 %") && txt.contains(", 3\n"), "quad lane mask should be 3:\n{txt}");
        assert!(txt.contains("trunc i32") && txt.contains("to i16"), "masked lane should narrow to i16:\n{txt}");
    }

    fn build_bounds_vec4_load_module() -> Vec<u8> {
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let f32t = m.float();
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let res_ret_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let void_t = m.void();
        let bb = m.new_block();
        let ch_ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let ch_f = m.function("dx.op.createHandleFromHeap", ch_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann_f = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let ld_ty = m.func_ty(res_ret_f, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let ld_f = m.function("dx.op.rawBufferLoad.f32", ld_ty, Some(Attr::ReadOnly), false);
        let st_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, f32t, f32t, f32t, f32t, i8t, i32t]);
        let st_f = m.function("dx.op.rawBufferStore.f32", st_ty, Some(Attr::NoUnwind), false);
        let (c0, c1, c2, c3, c4, c11, c12) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(4), m.i32(11), m.i32(12));
        let (c139, c140, c216, c217, c218) = (m.i32(139), m.i32(140), m.i32(216), m.i32(217), m.i32(218));
        let (c1_i8, cf_i8, fl, iu) = (m.i8(1), m.i8(0xf), m.bool(false), m.undef(i32t));
        let p_buf = m.aggregate(props_t, &[c11, c0]);
        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_uav = m.call(bb, mk_h, vec![c217, uav_bind, c0, fl]);
        for (slot, off, dst) in [(c0, c0, m.i32(0)), (c1, c0, m.i32(16)), (c2, c12, m.i32(32)), (c3, c0, m.i32(48))] {
            let rh = m.call(bb, ch_f, vec![c218, slot, fl, fl]);
            let hs = m.call(bb, ann_f, vec![c216, rh, p_buf]);
            let ld = m.call(bb, ld_f, vec![c139, hs, off, iu, cf_i8, c4]);
            let x0 = m.extract(bb, ld, 0);
            let x1 = m.extract(bb, ld, 1);
            let x2 = m.extract(bb, ld, 2);
            let x3 = m.extract(bb, ld, 3);
            let _ = m.call(bb, st_f, vec![c140, h_uav, dst, iu, x0, x1, x2, x3, cf_i8, c4]);
        }
        m.terminate(bb, Term::Ret);
        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        lower_compute_module(&m, [1, 1, 1], &slots).expect("lower bounds vec4 load")
    }

    fn verify_and_dis_bc(tag: &str, bc: &[u8]) -> Option<String> {
        let opt = "/opt/homebrew/opt/llvm/bin/opt";
        let dis = "/opt/homebrew/opt/llvm/bin/llvm-dis";
        if !std::path::Path::new(opt).exists() || !std::path::Path::new(dis).exists() {
            return None;
        }
        let tmp = std::env::temp_dir().join(format!("hayt-air-bounds-{tag}.bc"));
        std::fs::write(&tmp, bc).unwrap();
        let v = std::process::Command::new(opt)
            .args(["-mtriple=aarch64-apple-macosx", "-passes=verify", "-disable-output"])
            .arg(&tmp)
            .output()
            .unwrap();
        assert!(v.status.success(), "opt verify {tag} failed: {}", String::from_utf8_lossy(&v.stderr));
        let d = std::process::Command::new(dis).arg(&tmp).arg("-o").arg("-").output().unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(d.status.success());
        Some(String::from_utf8_lossy(&d.stdout).into_owned())
    }

    #[test]
    fn bounds_check_multi_lane_raw_load_uses_single_diamond_and_folds_offsets() {
        let mut m = DxModule::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let f32t = m.float();
        let i8p = m.ptr(i8t);
        let handle_t = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let res_ret_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let res_ret_i = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let void_t = m.void();
        let bb = m.new_block();
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let ch_ty = m.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let ch_f = m.function("dx.op.createHandleFromHeap", ch_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann_f = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let mk_h_ty = m.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = m.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let ldf_ty = m.func_ty(res_ret_f, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let ldf_f = m.function("dx.op.rawBufferLoad.f32", ldf_ty, Some(Attr::ReadOnly), false);
        let ldi_ty = m.func_ty(res_ret_i, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let ldi_f = m.function("dx.op.rawBufferLoad.i32", ldi_ty, Some(Attr::ReadOnly), false);
        let st_ty = m.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);
        let (c0, c1, c4, c11, c68) = (m.i32(0), m.i32(1), m.i32(4), m.i32(11), m.i32(68));
        let (c93, c139, c140, c216, c217, c218) = (m.i32(93), m.i32(139), m.i32(140), m.i32(216), m.i32(217), m.i32(218));
        let (c1_i8, cf_i8, ca_i8, fl, iu) = (m.i8(1), m.i8(0xf), m.i8(0b1010), m.bool(false), m.undef(i32t));
        let tid = m.call(bb, tid_f, vec![c93, c0]);
        let rh = m.call(bb, ch_f, vec![c218, c0, fl, fl]);
        let p_buf = m.aggregate(props_t, &[c11, c0]);
        let hs = m.call(bb, ann_f, vec![c216, rh, p_buf]);
        let uav_bind = m.aggregate(bind_t, &[c0, c0, c1, c1_i8]);
        let h_uav = m.call(bb, mk_h, vec![c217, uav_bind, c0, fl]);
        let ld1 = m.call(bb, ldf_f, vec![c139, hs, c68, iu, cf_i8, c4]);
        let f0 = m.extract(bb, ld1, 0);
        let f1 = m.extract(bb, ld1, 1);
        let f2 = m.extract(bb, ld1, 2);
        let f3 = m.extract(bb, ld1, 3);
        let s0 = m.bin(bb, Bin::Add, f0, f1);
        let s1 = m.bin(bb, Bin::Add, f2, f3);
        let sum = m.bin(bb, Bin::Add, s0, s1);
        let sum_i = m.cast(bb, Cast::Bitcast, sum, i32t);
        let ld2 = m.call(bb, ldi_f, vec![c139, hs, tid, iu, ca_i8, c4]);
        let i1v = m.extract(bb, ld2, 1);
        let i3v = m.extract(bb, ld2, 3);
        let xr = m.bin(bb, Bin::Xor, i1v, i3v);
        let out = m.bin(bb, Bin::Xor, sum_i, xr);
        let _ = m.call(bb, st_f, vec![c140, h_uav, c0, iu, out, iu, iu, iu, c1_i8, c4]);
        m.terminate(bb, Term::Ret);
        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        let bc = lower_compute_module(&m, [1, 1, 1], &slots).expect("lower coalesced bounds");
        if let Some(ll) = verify_and_dis_bc("single-diamond", &bc) {
            let br_count = ll.matches("br i1 ").count();
            assert_eq!(br_count, 2, "expected 1 CondBr diamond per rawBufferLoad (2 total), got {br_count}:\n{ll}");
            assert!(ll.contains("select i1 "), "expected select i1 for higher lanes:\n{ll}");
            assert!(!ll.contains("add i64 68, 4"), "constant offset 68 + 4 should be folded:\n{ll}");
            assert!(ll.contains("i64 72"), "expected folded constant offset 72:\n{ll}");
        }
        let bv4 = build_bounds_vec4_load_module();
        let _ = verify_and_dis_bc("vec4-fixture", &bv4);
    }

    #[test]
    fn bounds_check_large_fragment_and_mesh_split_vout_emit_hair() {
        use crate::emit::container::SigElement;
        use crate::emit::shader::Mesh;
        use super::super::metallib::StageKind;

        // 1. Large fragment shader (>400 heap rawBufferLoads -> >800 AIR blocks under bounds_check=true).
        let mut ps = DxModule::default();
        let i32t = ps.int(32);
        let i8t = ps.int(8);
        let i1t = ps.int(1);
        let f32t = ps.float();
        let i8p = ps.ptr(i8t);
        let handle_t = ps.named_struct("dx.types.Handle", vec![i8p]);
        let props_t = ps.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret_f = ps.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let void_t = ps.void();
        let bb = ps.new_block();
        let li_ty = ps.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_f = ps.function("dx.op.loadInput.f32", li_ty, Some(Attr::ReadNone), false);
        let ch_ty = ps.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let ch_f = ps.function("dx.op.createHandleFromHeap", ch_ty, Some(Attr::ReadNone), false);
        let ann_ty = ps.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann_f = ps.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let ld_ty = ps.func_ty(res_ret_f, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let ld_f = ps.function("dx.op.rawBufferLoad.f32", ld_ty, Some(Attr::ReadOnly), false);
        let so_ty = ps.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t]);
        let so_f = ps.function("dx.op.storeOutput.f32", so_ty, Some(Attr::NoUnwind), false);
        let (c0, c4, c5, c11, c139, c216, c218) = (ps.i32(0), ps.i32(4), ps.i32(5), ps.i32(11), ps.i32(139), ps.i32(216), ps.i32(218));
        let (c0_i8, c1_i8, fl, iu) = (ps.i8(0), ps.i8(1), ps.bool(false), ps.undef(i32t));
        let mut acc = ps.call(bb, li_f, vec![c4, c0, c0, c0_i8, iu]);
        let rh = ps.call(bb, ch_f, vec![c218, c0, fl, fl]);
        let p_buf = ps.aggregate(props_t, &[c11, c0]);
        let hs = ps.call(bb, ann_f, vec![c216, rh, p_buf]);
        for i in 0..410u32 {
            let off = ps.i32(i * 4);
            let ld = ps.call(bb, ld_f, vec![c139, hs, off, iu, c1_i8, c4]);
            let v = ps.extract(bb, ld, 0);
            acc = ps.bin(bb, Bin::Add, acc, v);
        }
        for col in 0..4u8 {
            let ci = ps.i8(col);
            let _ = ps.call(bb, so_f, vec![c5, c0, c0, ci, acc]);
        }
        ps.terminate(bb, DxTerm::Ret);
        let ps_in = [SigElement { name: "COLOR".into(), index: 0, kind: 0, comp: 9, interp: 2, row: Some(0), col: 0, cols: 4, usage: 15, half: false }];
        let ps_out = [SigElement { name: "SV_Target".into(), index: 0, kind: 16, comp: 9, interp: 0, row: Some(0), col: 0, cols: 4, usage: 15, half: false }];
        let ps_spec = GfxSpec { stage: StageKind::Fragment, inputs: &ps_in, outputs: &ps_out, prims: &[], mesh: None, threads: None, early_depth: false, dual_source: false, hair_order: false };
        let (ps_bc, _) = lower_graphics_module_opts(&ps, &ps_spec, &[], true).expect("large bounds-checked fragment must emit HAIR");
        let _ = verify_and_dis_bc("large-frag", &ps_bc);

        // 2. Mesh shader interleaving a bounds-checked heap load between storeVertexOutput columns.
        let mut ms = DxModule::default();
        let i32t = ms.int(32);
        let i8t = ms.int(8);
        let i1t = ms.int(1);
        let f32t = ms.float();
        let i8p = ms.ptr(i8t);
        let handle_t = ms.named_struct("dx.types.Handle", vec![i8p]);
        let props_t = ms.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret_f = ms.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let void_t = ms.void();
        let bb = ms.new_block();
        let smc_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t]);
        let smc_f = ms.function("dx.op.setMeshOutputCounts", smc_ty, Some(Attr::NoUnwind), false);
        let ch_ty = ms.func_ty(handle_t, vec![i32t, i32t, i1t, i1t]);
        let ch_f = ms.function("dx.op.createHandleFromHeap", ch_ty, Some(Attr::ReadNone), false);
        let ann_ty = ms.func_ty(handle_t, vec![i32t, handle_t, props_t]);
        let ann_f = ms.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let ld_ty = ms.func_ty(res_ret_f, vec![i32t, handle_t, i32t, i32t, i8t, i32t]);
        let ld_f = ms.function("dx.op.rawBufferLoad.f32", ld_ty, Some(Attr::ReadOnly), false);
        let svo_ty = ms.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t, i32t]);
        let svo_f = ms.function("dx.op.storeVertexOutput.f32", svo_ty, Some(Attr::NoUnwind), false);
        let (c0, c1, c3, c4, c11, c139) = (ms.i32(0), ms.i32(1), ms.i32(3), ms.i32(4), ms.i32(11), ms.i32(139));
        let (c168, c171, c216, c218) = (ms.i32(168), ms.i32(171), ms.i32(216), ms.i32(218));
        let (c0_i8, c1_i8, c2_i8, c3_i8, fl, iu) = (ms.i8(0), ms.i8(1), ms.i8(2), ms.i8(3), ms.bool(false), ms.undef(i32t));
        let f1 = ms.f32(1.0f32.to_bits());
        let _ = ms.call(bb, smc_f, vec![c168, c3, c1]);
        let _ = ms.call(bb, svo_f, vec![c171, c0, c0, c0_i8, f1, c0]);
        let rh = ms.call(bb, ch_f, vec![c218, c0, fl, fl]);
        let p_buf = ms.aggregate(props_t, &[c11, c0]);
        let hs = ms.call(bb, ann_f, vec![c216, rh, p_buf]);
        let ld = ms.call(bb, ld_f, vec![c139, hs, c0, iu, c1_i8, c4]);
        let v = ms.extract(bb, ld, 0);
        let _ = ms.call(bb, svo_f, vec![c171, c0, c0, c1_i8, v, c0]);
        let _ = ms.call(bb, svo_f, vec![c171, c0, c0, c2_i8, f1, c0]);
        let _ = ms.call(bb, svo_f, vec![c171, c0, c0, c3_i8, f1, c0]);
        ms.terminate(bb, DxTerm::Ret);
        let ms_out = [SigElement { name: "SV_Position".into(), index: 0, kind: 3, comp: 9, interp: 0, row: Some(0), col: 0, cols: 4, usage: 15, half: false }];
        let ms_spec = GfxSpec {
            stage: StageKind::Mesh,
            inputs: &[],
            outputs: &ms_out,
            prims: &[],
            mesh: Some(Mesh { max_vertices: 3, max_primitives: 1, topology: 2 }),
            threads: Some([1, 1, 1]),
            early_depth: false,
            dual_source: false,
            hair_order: false,
        };
        let (ms_bc, _) = lower_graphics_module_opts(&ms, &ms_spec, &[], true).expect("mesh split vout must emit HAIR");
        let _ = verify_and_dis_bc("mesh-split-vout", &ms_bc);
    }

    #[test]
    fn fragment_wave_ops_exclude_helper_threads_while_compute_stays_bare() {
        use crate::emit::container::SigElement;
        use super::super::metallib::StageKind;

        // Build a fragment module exercising waveActiveBallot, waveReadLaneFirst.{i32,f32},
        // waveActiveOp.{i32,f32} (sum/min/max), waveActiveBit.i32 (and/or/xor),
        // and wavePrefixOp.{i32,f32}.
        let mut ps = DxModule::default();
        let i32t = ps.int(32);
        let i8t = ps.int(8);
        let i1t = ps.int(1);
        let f32t = ps.float();
        let void_t = ps.void();
        let four_i32 = ps.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let bb = ps.new_block();

        let li_ty = ps.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        let li_f = ps.function("dx.op.loadInput.f32", li_ty, Some(Attr::ReadNone), false);
        let so_ty = ps.func_ty(void_t, vec![i32t, i32t, i32t, i8t, f32t]);
        let so_f = ps.function("dx.op.storeOutput.f32", so_ty, Some(Attr::NoUnwind), false);
        let bal_ty = ps.func_ty(four_i32, vec![i32t, i1t]);
        let bal_f = ps.function("dx.op.waveActiveBallot", bal_ty, Some(Attr::NoUnwind), false);
        let rf_i_ty = ps.func_ty(i32t, vec![i32t, i32t]);
        let rf_i = ps.function("dx.op.waveReadLaneFirst.i32", rf_i_ty, Some(Attr::NoUnwind), false);
        let rf_f_ty = ps.func_ty(f32t, vec![i32t, f32t]);
        let rf_f = ps.function("dx.op.waveReadLaneFirst.f32", rf_f_ty, Some(Attr::NoUnwind), false);
        let wop_i_ty = ps.func_ty(i32t, vec![i32t, i32t, i8t, i8t]);
        let wop_i = ps.function("dx.op.waveActiveOp.i32", wop_i_ty, Some(Attr::NoUnwind), false);
        let wop_f_ty = ps.func_ty(f32t, vec![i32t, f32t, i8t, i8t]);
        let wop_f = ps.function("dx.op.waveActiveOp.f32", wop_f_ty, Some(Attr::NoUnwind), false);
        let wbit_ty = ps.func_ty(i32t, vec![i32t, i32t, i8t]);
        let wbit_f = ps.function("dx.op.waveActiveBit.i32", wbit_ty, Some(Attr::NoUnwind), false);
        let wpre_i_ty = ps.func_ty(i32t, vec![i32t, i32t, i8t, i8t]);
        let wpre_i = ps.function("dx.op.wavePrefixOp.i32", wpre_i_ty, Some(Attr::NoUnwind), false);
        let wpre_f_ty = ps.func_ty(f32t, vec![i32t, f32t, i8t, i8t]);
        let wpre_f = ps.function("dx.op.wavePrefixOp.f32", wpre_f_ty, Some(Attr::NoUnwind), false);

        let (c0, c4, c5) = (ps.i32(0), ps.i32(4), ps.i32(5));
        let (c116, c118, c119, c120, c121) = (ps.i32(116), ps.i32(118), ps.i32(119), ps.i32(120), ps.i32(121));
        let (b0, b1, b2, b3) = (ps.i8(0), ps.i8(1), ps.i8(2), ps.i8(3));
        let iu = ps.undef(i32t);

        let xf = ps.call(bb, li_f, vec![c4, c0, c0, b0, iu]);
        let xi = ps.cast(bb, Cast::Bitcast, xf, i32t);
        let pred = ps.cmp(bb, 33, xi, c0);
        let bal = ps.call(bb, bal_f, vec![c116, pred]);
        let bal0 = ps.extract(bb, bal, 0);
        let f_i = ps.call(bb, rf_i, vec![c118, xi]);
        let f_f = ps.call(bb, rf_f, vec![c118, xf]);
        let sum_i = ps.call(bb, wop_i, vec![c119, xi, b0, b1]);
        let umin_i = ps.call(bb, wop_i, vec![c119, xi, b2, b1]);
        let smin_i = ps.call(bb, wop_i, vec![c119, xi, b2, b0]);
        let umax_i = ps.call(bb, wop_i, vec![c119, xi, b3, b1]);
        let smax_i = ps.call(bb, wop_i, vec![c119, xi, b3, b0]);
        let sum_f = ps.call(bb, wop_f, vec![c119, xf, b0, b0]);
        let min_f = ps.call(bb, wop_f, vec![c119, xf, b2, b0]);
        let max_f = ps.call(bb, wop_f, vec![c119, xf, b3, b0]);
        let and_i = ps.call(bb, wbit_f, vec![c120, xi, b0]);
        let or_i = ps.call(bb, wbit_f, vec![c120, xi, b1]);
        let xor_i = ps.call(bb, wbit_f, vec![c120, xi, b2]);
        let pre_i = ps.call(bb, wpre_i, vec![c121, xi, b0, b1]);
        let pre_f = ps.call(bb, wpre_f, vec![c121, xf, b0, b0]);

        let mut acc_i = ps.bin(bb, Bin::Add, bal0, f_i);
        for v in [sum_i, umin_i, smin_i, umax_i, smax_i, and_i, or_i, xor_i, pre_i] {
            acc_i = ps.bin(bb, Bin::Add, acc_i, v);
        }
        let acc_if = ps.cast(bb, Cast::Bitcast, acc_i, f32t);
        let mut acc_f = ps.bin(bb, Bin::Add, acc_if, f_f);
        for v in [sum_f, min_f, max_f, pre_f] {
            acc_f = ps.bin(bb, Bin::Add, acc_f, v);
        }
        for col in 0..4u8 {
            let ci = ps.i8(col);
            let _ = ps.call(bb, so_f, vec![c5, c0, c0, ci, acc_f]);
        }
        ps.terminate(bb, DxTerm::Ret);

        let ps_in = [SigElement { name: "COLOR".into(), index: 0, kind: 0, comp: 9, interp: 2, row: Some(0), col: 0, cols: 4, usage: 15, half: false }];
        let ps_out = [SigElement { name: "SV_Target".into(), index: 0, kind: 16, comp: 9, interp: 0, row: Some(0), col: 0, cols: 4, usage: 15, half: false }];
        let ps_spec = GfxSpec { stage: StageKind::Fragment, inputs: &ps_in, outputs: &ps_out, prims: &[], mesh: None, threads: None, early_depth: false, dual_source: false, hair_order: false };
        let (ps_bc, _) = lower_graphics_module_opts(&ps, &ps_spec, &[], false).expect("lower fragment wave ops");
        if let Some(ll) = verify_and_dis_bc("frag-wave-helper-excl", &ps_bc) {
            assert!(ll.contains("@air.simd_is_helper_thread()"), "fragment wave ops must query helper status:\n{ll}");
            assert!(!ll.contains("@air.simd_broadcast_first"), "fragment waveReadLaneFirst must not emit bare simd_broadcast_first:\n{ll}");
            assert!(ll.contains("@air.simd_ballot.i32("), "fragment waveReadLaneFirst/ballot must emit simd_ballot:\n{ll}");
            assert!(ll.contains("@air.ctz.i32("), "fragment waveReadLaneFirst must find first non-helper lane via ctz:\n{ll}");
            assert!(ll.contains("@air.simd_shuffle.u.i32("), "fragment waveReadLaneFirst.i32 must emit simd_shuffle.u.i32:\n{ll}");
            assert!(ll.contains("@air.simd_shuffle.f32("), "fragment waveReadLaneFirst.f32 must emit simd_shuffle.f32:\n{ll}");
            assert!(ll.contains("select i1 %") && ll.contains("i32 -1"), "umin/and must substitute -1 for helper lanes:\n{ll}");
            assert!(ll.contains("i32 2147483647"), "smin must substitute i32::MAX for helper lanes:\n{ll}");
            assert!(ll.contains("i32 -2147483648"), "smax must substitute i32::MIN for helper lanes:\n{ll}");
            assert!(ll.contains("float +inf") || ll.contains("float 0x7FF0000000000000"), "fmin must substitute +inf for helper lanes:\n{ll}");
            assert!(ll.contains("float -inf") || ll.contains("float 0xFFF0000000000000"), "fmax must substitute -inf for helper lanes:\n{ll}");
        }

        // Compute shader with the same wave ops must emit bare air.simd_* with zero helper checks.
        let mut cs = DxModule::default();
        let i32t = cs.int(32);
        let i8t = cs.int(8);
        let i1t = cs.int(1);
        let f32t = cs.float();
        let i8p = cs.ptr(i8t);
        let handle_t = cs.named_struct("dx.types.Handle", vec![i8p]);
        let bind_t = cs.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let four_i32 = cs.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let void_t = cs.void();
        let bb = cs.new_block();

        let tid_ty = cs.func_ty(i32t, vec![i32t, i32t]);
        let tid_f = cs.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let mk_h_ty = cs.func_ty(handle_t, vec![i32t, bind_t, i32t, i1t]);
        let mk_h = cs.function("dx.op.createHandleFromBinding", mk_h_ty, Some(Attr::ReadNone), false);
        let st_ty = cs.func_ty(void_t, vec![i32t, handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let st_f = cs.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);
        let bal_ty = cs.func_ty(four_i32, vec![i32t, i1t]);
        let bal_f = cs.function("dx.op.waveActiveBallot", bal_ty, Some(Attr::NoUnwind), false);
        let rf_i_ty = cs.func_ty(i32t, vec![i32t, i32t]);
        let rf_i = cs.function("dx.op.waveReadLaneFirst.i32", rf_i_ty, Some(Attr::NoUnwind), false);
        let rf_f_ty = cs.func_ty(f32t, vec![i32t, f32t]);
        let rf_f = cs.function("dx.op.waveReadLaneFirst.f32", rf_f_ty, Some(Attr::NoUnwind), false);
        let wop_i_ty = cs.func_ty(i32t, vec![i32t, i32t, i8t, i8t]);
        let wop_i = cs.function("dx.op.waveActiveOp.i32", wop_i_ty, Some(Attr::NoUnwind), false);
        let wbit_ty = cs.func_ty(i32t, vec![i32t, i32t, i8t]);
        let wbit_f = cs.function("dx.op.waveActiveBit.i32", wbit_ty, Some(Attr::NoUnwind), false);
        let wpre_i_ty = cs.func_ty(i32t, vec![i32t, i32t, i8t, i8t]);
        let wpre_i = cs.function("dx.op.wavePrefixOp.i32", wpre_i_ty, Some(Attr::NoUnwind), false);

        let (c0, c1, c4, c93) = (cs.i32(0), cs.i32(1), cs.i32(4), cs.i32(93));
        let (c116, c118, c119, c120, c121, c140, c217) = (cs.i32(116), cs.i32(118), cs.i32(119), cs.i32(120), cs.i32(121), cs.i32(140), cs.i32(217));
        let (b0, b1, b2, fl, iu) = (cs.i8(0), cs.i8(1), cs.i8(2), cs.bool(false), cs.undef(i32t));
        let uav_bind = cs.aggregate(bind_t, &[c0, c0, c1, b1]);
        let h_uav = cs.call(bb, mk_h, vec![c217, uav_bind, c0, fl]);
        let tid = cs.call(bb, tid_f, vec![c93, c0]);
        let tid_f32 = cs.cast(bb, Cast::Bitcast, tid, f32t);
        let pred = cs.cmp(bb, 33, tid, c0);
        let bal = cs.call(bb, bal_f, vec![c116, pred]);
        let bal0 = cs.extract(bb, bal, 0);
        let f_i = cs.call(bb, rf_i, vec![c118, tid]);
        let f_f = cs.call(bb, rf_f, vec![c118, tid_f32]);
        let f_fi = cs.cast(bb, Cast::Bitcast, f_f, i32t);
        let umin_i = cs.call(bb, wop_i, vec![c119, tid, b2, b1]);
        let or_i = cs.call(bb, wbit_f, vec![c120, tid, b1]);
        let pre_i = cs.call(bb, wpre_i, vec![c121, tid, b0, b1]);
        let mut acc = cs.bin(bb, Bin::Add, bal0, f_i);
        for v in [f_fi, umin_i, or_i, pre_i] {
            acc = cs.bin(bb, Bin::Add, acc, v);
        }
        let _ = cs.call(bb, st_f, vec![c140, h_uav, c0, iu, acc, iu, iu, iu, b1, c4]);
        cs.terminate(bb, DxTerm::Ret);

        let slots = vec![TopAbSlot::RootPtr { kind: RootKind::Uav, space: 1, register: 0, byte_offset: 0 }];
        let cs_bc = lower_compute_module(&cs, [32, 1, 1], &slots).expect("lower compute wave ops");
        if let Some(ll) = verify_and_dis_bc("comp-wave-bare", &cs_bc) {
            assert!(!ll.contains("@air.simd_is_helper_thread"), "compute shader must not query helper status:\n{ll}");
            assert!(ll.contains("@air.simd_broadcast_first.u.i32("), "compute waveReadLaneFirst.i32 must stay bare:\n{ll}");
            assert!(ll.contains("@air.simd_broadcast_first.f32("), "compute waveReadLaneFirst.f32 must stay bare:\n{ll}");
        }
    }
}
