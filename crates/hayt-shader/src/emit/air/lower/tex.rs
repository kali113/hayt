//! Texture, typed-buffer, sampler, gather, and `getDimensions` lowering for
//! direct AIR 2.7 compute kernels.

use super::{Handle, LowerCtx, MappedVal};
use crate::emit::air::bitcode::{BinOp, CastOp, Op as AirOp, Ty as AirTy, V as AirV};
use crate::emit::air::metallib::StageKind;
use crate::emit::bitcode::V as DxV;

/// Maximum sampler descriptor heap index (`HEAP_SAMPLERS - 1`).
pub(super) const SMP_HEAP_MAX_IDX: i32 = 2047;
/// Where a sampler's entry has the LOD bias the shader adds to implicit samples.
const SMP_BIAS_AT: i64 = 8;
/// Where it has the one the shader adds to gradient samples: not always the
/// same, since a native sampler bias can leave those out (`hayt-gpu` decides).
const SMP_GRAD_BIAS_AT: i64 = 12;
/// Maximum resource descriptor heap index (`HEAP_VIEWS - 1`).
pub(super) const RES_HEAP_MAX_IDX: i32 = (1 << 21) - 1;

impl<'a> LowerCtx<'a> {
    /// Resolves `res_desc_heap_ab[clamped(idx)]` (`Slot16` byte pointer) in `target_ab`,
    /// targeting either the buffer/RTAS half (`is_tex = false`, offset 0) or the
    /// texture half (`is_tex = true`, offset `TEX_HEAP_BYTE_OFFSET`).
    /// Folds constant indices directly into a single GEP (or the base pointer for idx 0).
    pub(super) fn resolve_res_entry_i8(&mut self, def_ab: usize, idx: AirV, is_tex: bool) -> Option<AirV> {
        let target_ab = if self.air.const_int(idx).is_some() { self.entry_ab } else { def_ab };
        if let Some(&entry_i8) = self.res_entry_cache.get(&(target_ab, idx, is_tex)) {
            return Some(entry_i8);
        }
        let heap_i8 = if is_tex { self.tex_heap_i8()? } else { self.res_heap_i8()? };
        let entry_i8 = if let Some(n) = self.air.const_int(idx) {
            let clamped = (n as u32).min(RES_HEAP_MAX_IDX as u32);
            let byte_off = i64::from(clamped) * i64::from(crate::emit::DESC_ENTRY_BYTES);
            if byte_off == 0 {
                heap_i8
            } else {
                let off = self.air.c_i64(byte_off);
                self.air.emit(
                    target_ab,
                    self.i8_p2,
                    AirOp::Gep { inbounds: true, pointee: self.i8_ty, ptr: heap_i8, indices: vec![off] },
                )
            }
        } else {
            let clamped = if self.air.is_u32_bounded_by(idx, RES_HEAP_MAX_IDX as u32) {
                idx
            } else {
                let umin_f = self.air.declare_fn("llvm.umin.i32", self.i32_ty, vec![self.i32_ty, self.i32_ty], 3);
                let max_c = self.air.c_i32(RES_HEAP_MAX_IDX);
                self.air.emit(target_ab, self.i32_ty, AirOp::Call { func: umin_f, args: vec![idx, max_c] })
            };
            let c4 = self.air.c_i32(4);
            let byte_off32 = self.air.emit(target_ab, self.i32_ty, AirOp::Bin { op: BinOp::Shl, a: clamped, b: c4, fast_math: 0 });
            let byte_off64 = self.air.emit(target_ab, self.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: byte_off32 });
            self.air.emit(
                target_ab,
                self.i8_p2,
                AirOp::Gep { inbounds: true, pointee: self.i8_ty, ptr: heap_i8, indices: vec![byte_off64] },
            )
        };
        self.res_entry_cache.insert((target_ab, idx, is_tex), entry_i8);
        Some(entry_i8)
    }

    /// Resolves `smp_desc_heap_ab[clamped(idx)]` (`Slot16` byte pointer) in `target_ab`,
    /// folding constant indices directly into a single GEP (or the base pointer for idx 0).
    pub(super) fn resolve_smp_entry_i8(&mut self, def_ab: usize, idx: AirV) -> Option<AirV> {
        let target_ab = if self.air.const_int(idx).is_some() { self.entry_ab } else { def_ab };
        if let Some(&entry_i8) = self.smp_entry_cache.get(&(target_ab, idx)) {
            return Some(entry_i8);
        }
        let heap_i8 = self.smp_heap_i8()?;
        let entry_i8 = if let Some(n) = self.air.const_int(idx) {
            let clamped = (n as u32).min(SMP_HEAP_MAX_IDX as u32);
            let byte_off = i64::from(clamped) * i64::from(crate::emit::DESC_ENTRY_BYTES);
            if byte_off == 0 {
                heap_i8
            } else {
                let off = self.air.c_i64(byte_off);
                self.air.emit(
                    target_ab,
                    self.i8_p2,
                    AirOp::Gep { inbounds: true, pointee: self.i8_ty, ptr: heap_i8, indices: vec![off] },
                )
            }
        } else {
            let clamped = if self.air.is_u32_bounded_by(idx, SMP_HEAP_MAX_IDX as u32) {
                idx
            } else {
                let umin_f = self.air.declare_fn("llvm.umin.i32", self.i32_ty, vec![self.i32_ty, self.i32_ty], 3);
                let max_c = self.air.c_i32(SMP_HEAP_MAX_IDX);
                self.air.emit(target_ab, self.i32_ty, AirOp::Call { func: umin_f, args: vec![idx, max_c] })
            };
            let c4 = self.air.c_i32(4);
            let byte_off32 = self.air.emit(target_ab, self.i32_ty, AirOp::Bin { op: BinOp::Shl, a: clamped, b: c4, fast_math: 0 });
            let byte_off64 = self.air.emit(target_ab, self.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: byte_off32 });
            self.air.emit(
                target_ab,
                self.i8_p2,
                AirOp::Gep { inbounds: true, pointee: self.i8_ty, ptr: heap_i8, indices: vec![byte_off64] },
            )
        };
        self.smp_entry_cache.insert((target_ab, idx), entry_i8);
        Some(entry_i8)
    }

    fn emit_entry_lod_f32(&mut self, target_ab: usize, entry_i8: AirV) -> AirV {
        self.emit_entry_f32(target_ab, entry_i8, SMP_BIAS_AT)
    }

    fn emit_entry_f32(&mut self, target_ab: usize, entry_i8: AirV, at: i64) -> AirV {
        let c8 = self.air.c_i64(at);
        let lod_i8 = self.air.emit(
            target_ab,
            self.i8_p2,
            AirOp::Gep { inbounds: true, pointee: self.i8_ty, ptr: entry_i8, indices: vec![c8] },
        );
        let f32_p2 = self.air.ptr(self.f32_ty, 2);
        let lod_p = self.air.emit(target_ab, f32_p2, AirOp::Cast { op: CastOp::Bitcast, v: lod_i8 });
        self.air.emit(target_ab, self.f32_ty, AirOp::Load { ptr: lod_p, align_log2: 2, volatile: false })
    }

    /// Resolves a resource-heap texture pointer at texture-half `Slot16 + 0` as `ptr_ty`
    /// (`ptr addrspace(1) %struct._texture_*`), lazily loading `ResourceMinLODClamp`
    /// (`Slot16 + 8`) only when `need_min_lod` is true.
    pub(super) fn resolve_tex_ex(&mut self, h: Handle, ptr_ty: AirTy, need_min_lod: bool) -> Option<(AirV, Option<AirV>)> {
        let Handle::Heap { def_ab, idx, .. } = h else {
            super::super::set_why("resolve_tex_non_heap");
            return None;
        };
        let target_ab = if self.air.const_int(idx).is_some() { self.entry_ab } else { def_ab };
        let key = (target_ab, idx, ptr_ty);
        if let Some(&(tex, lod)) = self.tex_desc_cache.get(&key) {
            if !need_min_lod || lod.is_some() {
                return Some((tex, lod));
            }
            let entry_i8 = self.resolve_res_entry_i8(def_ab, idx, true)?;
            let min_lod = self.emit_entry_lod_f32(target_ab, entry_i8);
            self.tex_desc_cache.insert(key, (tex, Some(min_lod)));
            return Some((tex, Some(min_lod)));
        }
        let entry_i8 = self.resolve_res_entry_i8(def_ab, idx, true)?;
        let ptr_p2 = self.air.ptr(ptr_ty, 2);
        let slot_p = self.air.emit(target_ab, ptr_p2, AirOp::Cast { op: CastOp::Bitcast, v: entry_i8 });
        let tex = self.air.emit(target_ab, ptr_ty, AirOp::Load { ptr: slot_p, align_log2: 3, volatile: false });
        let lod = need_min_lod.then(|| self.emit_entry_lod_f32(target_ab, entry_i8));
        self.tex_desc_cache.insert(key, (tex, lod));
        Some((tex, lod))
    }

    pub(super) fn resolve_tex_with_min_lod(&mut self, h: Handle, ptr_ty: AirTy) -> Option<(AirV, AirV)> {
        let (tex, lod) = self.resolve_tex_ex(h, ptr_ty, true)?;
        Some((tex, lod?))
    }

    pub(super) fn resolve_tex_ptr(&mut self, h: Handle, ptr_ty: AirTy) -> Option<AirV> {
        self.resolve_tex_ex(h, ptr_ty, false).map(|(tex, _)| tex)
    }

    /// Resolves a sampler handle (heap or static table) to `(sampler_ptr, Option<f32_lod_bias>)`,
    /// loading the bias at `bias_at` in the entry ([`SMP_BIAS_AT`], [`SMP_GRAD_BIAS_AT`]) only when
    /// one is asked for and caching in `entry_ab`/`def_ab`.
    pub(super) fn resolve_sampler_ex(&mut self, h: Handle, bias_at: Option<i64>) -> Option<(AirV, Option<AirV>)> {
        let need_bias = bias_at.is_some();
        let at = bias_at.unwrap_or(SMP_BIAS_AT);
        match h {
            Handle::HeapSampler { def_ab, idx } => {
                let target_ab = if self.air.const_int(idx).is_some() { self.entry_ab } else { def_ab };
                let key = (target_ab, idx, at);
                if let Some(&(smp, bias)) = self.smp_desc_cache.get(&key) {
                    if !need_bias || bias.is_some() {
                        return Some((smp, bias));
                    }
                    let entry_i8 = self.resolve_smp_entry_i8(def_ab, idx)?;
                    let b = self.emit_entry_f32(target_ab, entry_i8, at);
                    self.smp_desc_cache.insert(key, (smp, Some(b)));
                    return Some((smp, Some(b)));
                }
                let entry_i8 = self.resolve_smp_entry_i8(def_ab, idx)?;
                let smp_p2 = self.air.ptr(self.sampler_p, 2);
                let smp_slot = self.air.emit(target_ab, smp_p2, AirOp::Cast { op: CastOp::Bitcast, v: entry_i8 });
                let smp = self.air.emit(target_ab, self.sampler_p, AirOp::Load { ptr: smp_slot, align_log2: 3, volatile: false });
                let bias = need_bias.then(|| self.emit_entry_f32(target_ab, entry_i8, at));
                self.smp_desc_cache.insert(key, (smp, bias));
                Some((smp, bias))
            }
            Handle::StaticSampler { reg } => {
                let target_ab = self.entry_ab;
                let off_bytes = self.static_samplers_off?;
                let tbl_i8 = if let Some(t) = self.static_tbl_ptr {
                    t
                } else {
                    let top_i8 = self.top_ab_i8()?;
                    let slot_i8 = if off_bytes == 0 {
                        top_i8
                    } else {
                        let slot_off = self.air.c_i64(i64::from(off_bytes));
                        self.air.emit(
                            target_ab,
                            self.i8_p2,
                            AirOp::Gep { inbounds: true, pointee: self.i8_ty, ptr: top_i8, indices: vec![slot_off] },
                        )
                    };
                    let i8_p2_p2 = self.air.ptr(self.i8_p2, 2);
                    let slot_p = self.air.emit(target_ab, i8_p2_p2, AirOp::Cast { op: CastOp::Bitcast, v: slot_i8 });
                    let t = self.air.emit(target_ab, self.i8_p2, AirOp::Load { ptr: slot_p, align_log2: 3, volatile: false });
                    self.static_tbl_ptr = Some(t);
                    t
                };
                if let Some(&(smp, bias)) = self.static_sampler_cache.get(&(reg, at)) {
                    if !need_bias || bias.is_some() {
                        return Some((smp, bias));
                    }
                    let entry_i8 = if reg == 0 {
                        tbl_i8
                    } else {
                        let ent_off = self.air.c_i64(i64::from(reg) * i64::from(crate::emit::DESC_ENTRY_BYTES));
                        self.air.emit(
                            target_ab,
                            self.i8_p2,
                            AirOp::Gep { inbounds: true, pointee: self.i8_ty, ptr: tbl_i8, indices: vec![ent_off] },
                        )
                    };
                    let b = self.emit_entry_f32(target_ab, entry_i8, at);
                    self.static_sampler_cache.insert((reg, at), (smp, Some(b)));
                    return Some((smp, Some(b)));
                }
                let entry_i8 = if reg == 0 {
                    tbl_i8
                } else {
                    let ent_off = self.air.c_i64(i64::from(reg) * i64::from(crate::emit::DESC_ENTRY_BYTES));
                    self.air.emit(
                        target_ab,
                        self.i8_p2,
                        AirOp::Gep { inbounds: true, pointee: self.i8_ty, ptr: tbl_i8, indices: vec![ent_off] },
                    )
                };
                let smp_p2 = self.air.ptr(self.sampler_p, 2);
                let smp_slot = self.air.emit(target_ab, smp_p2, AirOp::Cast { op: CastOp::Bitcast, v: entry_i8 });
                let smp = self.air.emit(target_ab, self.sampler_p, AirOp::Load { ptr: smp_slot, align_log2: 3, volatile: false });
                let bias = need_bias.then(|| self.emit_entry_f32(target_ab, entry_i8, at));
                self.static_sampler_cache.insert((reg, at), (smp, bias));
                Some((smp, bias))
            }
            Handle::StaticSamplerDyn { def_ab, idx } => {
                let off_bytes = self.static_samplers_off?;
                let tbl_i8 = if let Some(t) = self.static_tbl_ptr {
                    t
                } else {
                    let top_i8 = self.top_ab_i8()?;
                    let slot_i8 = if off_bytes == 0 {
                        top_i8
                    } else {
                        let slot_off = self.air.c_i64(i64::from(off_bytes));
                        self.air.emit(
                            self.entry_ab,
                            self.i8_p2,
                            AirOp::Gep { inbounds: true, pointee: self.i8_ty, ptr: top_i8, indices: vec![slot_off] },
                        )
                    };
                    let i8_p2_p2 = self.air.ptr(self.i8_p2, 2);
                    let slot_p = self.air.emit(self.entry_ab, i8_p2_p2, AirOp::Cast { op: CastOp::Bitcast, v: slot_i8 });
                    let t = self.air.emit(self.entry_ab, self.i8_p2, AirOp::Load { ptr: slot_p, align_log2: 3, volatile: false });
                    self.static_tbl_ptr = Some(t);
                    t
                };
                let idx64 = self.air.emit(def_ab, self.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: idx });
                let c4 = self.air.c_i64(4);
                let ent_off = self.air.emit(def_ab, self.i64_ty, AirOp::Bin { op: BinOp::Shl, a: idx64, b: c4, fast_math: 0 });
                let entry_i8 = self.air.emit(
                    def_ab,
                    self.i8_p2,
                    AirOp::Gep { inbounds: false, pointee: self.i8_ty, ptr: tbl_i8, indices: vec![ent_off] },
                );
                let smp_p2 = self.air.ptr(self.sampler_p, 2);
                let smp_slot = self.air.emit(def_ab, smp_p2, AirOp::Cast { op: CastOp::Bitcast, v: entry_i8 });
                let smp = self.air.emit(def_ab, self.sampler_p, AirOp::Load { ptr: smp_slot, align_log2: 3, volatile: false });
                let bias = need_bias.then(|| self.emit_entry_f32(def_ab, entry_i8, at));
                Some((smp, bias))
            }
            _ => {
                super::super::set_why("sampler_handle_unsupported");
                None
            }
        }
    }

    fn tex_ptr_ty(&self, kind: u8) -> Option<AirTy> {
        match kind {
            // `hayt-gpu` backs Texture1D/1DArray with height-1 2D/2DArray Metal textures.
            1 | 2 => Some(self.tex2d_p),
            4 => Some(self.tex3d_p),
            5 => Some(self.texcube_p),
            6 | 7 => Some(self.tex2d_arr_p),
            9 => Some(self.texcube_arr_p),
            10 => Some(self.tbuf_p),
            _ => {
                super::super::set_why(format!("tex_kind:{kind}"));
                None
            }
        }
    }

    fn mk_v2i32(&mut self, ab: usize, x: AirV, y: AirV) -> AirV {
        let c0 = self.air.c_i32(0);
        let c1 = self.air.c_i32(1);
        let u = self.air.c_undef(self.v2i32_ty);
        let v0 = self.air.emit(ab, self.v2i32_ty, AirOp::InsertElement { vec: u, elt: x, idx: c0 });
        self.air.emit(ab, self.v2i32_ty, AirOp::InsertElement { vec: v0, elt: y, idx: c1 })
    }

    fn mk_v3i32(&mut self, ab: usize, x: AirV, y: AirV, z: AirV) -> AirV {
        let c0 = self.air.c_i32(0);
        let c1 = self.air.c_i32(1);
        let c2 = self.air.c_i32(2);
        let u = self.air.c_undef(self.v3i32_ty);
        let v0 = self.air.emit(ab, self.v3i32_ty, AirOp::InsertElement { vec: u, elt: x, idx: c0 });
        let v1 = self.air.emit(ab, self.v3i32_ty, AirOp::InsertElement { vec: v0, elt: y, idx: c1 });
        self.air.emit(ab, self.v3i32_ty, AirOp::InsertElement { vec: v1, elt: z, idx: c2 })
    }

    fn mk_v2f32(&mut self, ab: usize, x: AirV, y: AirV) -> AirV {
        let c0 = self.air.c_i32(0);
        let c1 = self.air.c_i32(1);
        let u = self.air.c_undef(self.v2f32_ty);
        let v0 = self.air.emit(ab, self.v2f32_ty, AirOp::InsertElement { vec: u, elt: x, idx: c0 });
        self.air.emit(ab, self.v2f32_ty, AirOp::InsertElement { vec: v0, elt: y, idx: c1 })
    }

    fn mk_v3f32(&mut self, ab: usize, x: AirV, y: AirV, z: AirV) -> AirV {
        let c0 = self.air.c_i32(0);
        let c1 = self.air.c_i32(1);
        let c2 = self.air.c_i32(2);
        let u = self.air.c_undef(self.v3f32_ty);
        let v0 = self.air.emit(ab, self.v3f32_ty, AirOp::InsertElement { vec: u, elt: x, idx: c0 });
        let v1 = self.air.emit(ab, self.v3f32_ty, AirOp::InsertElement { vec: v0, elt: y, idx: c1 });
        self.air.emit(ab, self.v3f32_ty, AirOp::InsertElement { vec: v1, elt: z, idx: c2 })
    }

    fn opt_const_i32_offset(&self, v: Option<&DxV>) -> Option<i32> {
        match v {
            None => Some(0),
            Some(&x) if self.is_undef(x) => Some(0),
            Some(&x) => match self.const_u32(x) {
                Some(n) => Some(n as i32),
                None => {
                    super::super::set_why("tex_nonconst_offset");
                    None
                }
            },
        }
    }

    fn opt_i32_offset_or_zero(&mut self, _ab: usize, v: Option<&DxV>) -> Option<AirV> {
        match v {
            None => Some(self.air.c_i32(0)),
            Some(&x) if self.is_undef(x) => Some(self.air.c_i32(0)),
            Some(&x) => {
                // MSC expects constant texel offsets.
                let Some(n) = self.const_u32(x) else {
                    super::super::set_why("tex_nonconst_offset");
                    return None;
                };
                Some(self.air.c_u32(n))
            }
        }
    }

    /// A gradient of `sampleGrad` times `scale`.
    fn scaled_gradient(&mut self, ab: usize, v: Option<&DxV>, scale: AirV) -> Option<AirV> {
        let g = self.val_of(*v?)?;
        Some(self.air.emit(ab, self.f32_ty, AirOp::Bin { op: BinOp::Mul, a: g, b: scale, fast_math: 0 }))
    }

    fn opt_f32_or_zero(&mut self, v: Option<&DxV>) -> Option<AirV> {
        match v {
            None => Some(self.air.c_f32(0)),
            Some(&x) if self.is_undef(x) => Some(self.air.c_f32(0)),
            Some(&x) => self.val_of(x),
        }
    }

    fn unpack_res_vec4(&mut self, ab: usize, res: AirV, vty: AirTy, ety: AirTy) -> MappedVal {
        let vec4 = self.air.emit(ab, vty, AirOp::ExtractValue { agg: res, idx: 0 });
        let mut fields = Vec::with_capacity(5);
        for k in 0..4i32 {
            let ck = self.air.c_i32(k);
            fields.push(self.air.emit(ab, ety, AirOp::ExtractElement { vec: vec4, idx: ck }));
        }
        fields.push(self.air.c_i32(0));
        MappedVal::Fields(fields)
    }

    /// Lowers `dx.op.textureLoad.{f32,i32}` (66) for 1D, 1D-array, 2D, 2D-array, and 3D textures.
    pub(super) fn lower_texture_load(&mut self, ab: usize, is_i32: bool, args: &[DxV]) -> Option<MappedVal> {
        let h = self.handle_of(*args.get(1)?)?;
        let Handle::Heap { kind, uav, .. } = h else {
            super::super::set_why("tex_load_non_heap");
            return None;
        };
        // Constant texel offsets (`o0..o2`) are folded into integer coordinates.
        let o0 = self.opt_i32_offset_or_zero(ab, args.get(6))?;
        let o1 = self.opt_i32_offset_or_zero(ab, args.get(7))?;
        let o2 = self.opt_i32_offset_or_zero(ab, args.get(8))?;
        let has_o0 = args.get(6).is_some_and(|&v| !self.is_undef(v));
        let has_o1 = args.get(7).is_some_and(|&v| !self.is_undef(v));
        let has_o2 = args.get(8).is_some_and(|&v| !self.is_undef(v));
        let mip = match args.get(2).copied()? {
            x if self.is_undef(x) => self.air.c_i32(0),
            other => self.val_of(other)?,
        };
        let acc = self.air.c_i32(if uav { 3 } else { 0 });
        let (rty, vty, ety, sfx) = if is_i32 {
            (self.read_i32_ret, self.v4i32_ty, self.i32_ty, "s.v4i32")
        } else {
            (self.read_f32_ret, self.v4f32_ty, self.f32_ty, "v4f32")
        };
        match kind {
            1 => {
                // Texture1D backed by height-1 MTLTextureType2D.
                let tex = self.resolve_tex_ptr(h, self.tex2d_p)?;
                let mut cx = self.val_of(*args.get(3)?)?;
                if has_o0 {
                    cx = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::Add, a: cx, b: o0, fast_math: 0 });
                }
                let cy = self.air.c_i32(0);
                let coord = self.mk_v2i32(ab, cx, cy);
                let name = format!("air.read_texture_2d.{sfx}");
                let fn_id = self.air.declare_fn(&name, rty, vec![self.tex2d_p, self.v2i32_ty, self.i32_ty, self.i32_ty], 4);
                let res = self.air.emit(ab, rty, AirOp::Call { func: fn_id, args: vec![tex, coord, mip, acc] });
                Some(self.unpack_res_vec4(ab, res, vty, ety))
            }
            6 => {
                // Texture1DArray backed by height-1 MTLTextureType2DArray.
                let tex = self.resolve_tex_ptr(h, self.tex2d_arr_p)?;
                let mut cx = self.val_of(*args.get(3)?)?;
                let slice = self.val_of(*args.get(4)?)?;
                if has_o0 {
                    cx = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::Add, a: cx, b: o0, fast_math: 0 });
                }
                let cy = self.air.c_i32(0);
                let coord = self.mk_v2i32(ab, cx, cy);
                let name = format!("air.read_texture_2d_array.{sfx}");
                let fn_id = self.air.declare_fn(&name, rty, vec![self.tex2d_arr_p, self.v2i32_ty, self.i32_ty, self.i32_ty, self.i32_ty], 4);
                let res = self.air.emit(ab, rty, AirOp::Call { func: fn_id, args: vec![tex, coord, slice, mip, acc] });
                Some(self.unpack_res_vec4(ab, res, vty, ety))
            }
            2 => {
                if let Some(&c2) = args.get(5)
                    && !self.is_undef(c2)
                {
                    super::super::set_why("tex_load_2d_has_c2");
                    return None;
                }
                let tex = self.resolve_tex_ptr(h, self.tex2d_p)?;
                let mut cx = self.val_of(*args.get(3)?)?;
                let mut cy = self.val_of(*args.get(4)?)?;
                if has_o0 {
                    cx = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::Add, a: cx, b: o0, fast_math: 0 });
                }
                if has_o1 {
                    cy = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::Add, a: cy, b: o1, fast_math: 0 });
                }
                let coord = self.mk_v2i32(ab, cx, cy);
                let name = format!("air.read_texture_2d.{sfx}");
                let fn_id = self.air.declare_fn(&name, rty, vec![self.tex2d_p, self.v2i32_ty, self.i32_ty, self.i32_ty], 4);
                let res = self.air.emit(ab, rty, AirOp::Call { func: fn_id, args: vec![tex, coord, mip, acc] });
                Some(self.unpack_res_vec4(ab, res, vty, ety))
            }
            7 => {
                let tex = self.resolve_tex_ptr(h, self.tex2d_arr_p)?;
                let mut cx = self.val_of(*args.get(3)?)?;
                let mut cy = self.val_of(*args.get(4)?)?;
                let slice = self.val_of(*args.get(5)?)?;
                if has_o0 {
                    cx = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::Add, a: cx, b: o0, fast_math: 0 });
                }
                if has_o1 {
                    cy = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::Add, a: cy, b: o1, fast_math: 0 });
                }
                let coord = self.mk_v2i32(ab, cx, cy);
                let name = format!("air.read_texture_2d_array.{sfx}");
                let fn_id = self.air.declare_fn(&name, rty, vec![self.tex2d_arr_p, self.v2i32_ty, self.i32_ty, self.i32_ty, self.i32_ty], 4);
                let res = self.air.emit(ab, rty, AirOp::Call { func: fn_id, args: vec![tex, coord, slice, mip, acc] });
                Some(self.unpack_res_vec4(ab, res, vty, ety))
            }
            4 => {
                let tex = self.resolve_tex_ptr(h, self.tex3d_p)?;
                let mut cx = self.val_of(*args.get(3)?)?;
                let mut cy = self.val_of(*args.get(4)?)?;
                let mut cz = self.val_of(*args.get(5)?)?;
                if has_o0 {
                    cx = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::Add, a: cx, b: o0, fast_math: 0 });
                }
                if has_o1 {
                    cy = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::Add, a: cy, b: o1, fast_math: 0 });
                }
                if has_o2 {
                    cz = self.air.emit(ab, self.i32_ty, AirOp::Bin { op: BinOp::Add, a: cz, b: o2, fast_math: 0 });
                }
                let coord = self.mk_v3i32(ab, cx, cy, cz);
                let name = format!("air.read_texture_3d.{sfx}");
                let fn_id = self.air.declare_fn(&name, rty, vec![self.tex3d_p, self.v3i32_ty, self.i32_ty, self.i32_ty], 4);
                let res = self.air.emit(ab, rty, AirOp::Call { func: fn_id, args: vec![tex, coord, mip, acc] });
                Some(self.unpack_res_vec4(ab, res, vty, ety))
            }
            _ => {
                super::super::set_why(format!("tex_kind:{kind}"));
                None
            }
        }
    }

    /// Lowers `dx.op.textureStore.{f32,i32}` (67) for 1D, 1D-array, 2D, 2D-array, and 3D textures.
    pub(super) fn lower_texture_store(&mut self, ab: usize, is_i32: bool, args: &[DxV]) -> Option<MappedVal> {
        let h = self.handle_of(*args.get(1)?)?;
        let Handle::Heap { kind, .. } = h else {
            super::super::set_why("tex_store_non_heap");
            return None;
        };
        let (vty, sfx) = if is_i32 { (self.v4i32_ty, "s.v4i32") } else { (self.v4f32_ty, "v4f32") };
        let mut val_vec = self.air.c_undef(vty);
        for k in 0..4usize {
            let vk = self.val_of(*args.get(5 + k)?)?;
            let ck = self.air.c_i32(k as i32);
            val_vec = self.air.emit(ab, vty, AirOp::InsertElement { vec: val_vec, elt: vk, idx: ck });
        }
        let c0 = self.air.c_i32(0);
        let c3 = self.air.c_i32(3); // read_write access flag (matches MSC)
        match kind {
            1 => {
                let tex = self.resolve_tex_ptr(h, self.tex2d_p)?;
                let cx = self.val_of(*args.get(2)?)?;
                let coord = self.mk_v2i32(ab, cx, c0);
                let name = format!("air.write_texture_2d.{sfx}");
                let fn_id = self.air.declare_fn(&name, self.void_ty, vec![self.tex2d_p, self.v2i32_ty, vty, self.i32_ty, self.i32_ty], 6);
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, val_vec, c0, c3] });
                Some(MappedVal::Val(c0))
            }
            6 => {
                let tex = self.resolve_tex_ptr(h, self.tex2d_arr_p)?;
                let cx = self.val_of(*args.get(2)?)?;
                let slice = self.val_of(*args.get(3)?)?;
                let coord = self.mk_v2i32(ab, cx, c0);
                let name = format!("air.write_texture_2d_array.{sfx}");
                let fn_id = self.air.declare_fn(&name, self.void_ty, vec![self.tex2d_arr_p, self.v2i32_ty, self.i32_ty, vty, self.i32_ty, self.i32_ty], 6);
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, slice, val_vec, c0, c3] });
                Some(MappedVal::Val(c0))
            }
            2 => {
                if let Some(&c2) = args.get(4)
                    && !self.is_undef(c2)
                {
                    super::super::set_why("tex_store_2d_has_c2");
                    return None;
                }
                let tex = self.resolve_tex_ptr(h, self.tex2d_p)?;
                let cx = self.val_of(*args.get(2)?)?;
                let cy = self.val_of(*args.get(3)?)?;
                let coord = self.mk_v2i32(ab, cx, cy);
                let name = format!("air.write_texture_2d.{sfx}");
                let fn_id = self.air.declare_fn(&name, self.void_ty, vec![self.tex2d_p, self.v2i32_ty, vty, self.i32_ty, self.i32_ty], 6);
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, val_vec, c0, c3] });
                Some(MappedVal::Val(c0))
            }
            7 => {
                let tex = self.resolve_tex_ptr(h, self.tex2d_arr_p)?;
                let cx = self.val_of(*args.get(2)?)?;
                let cy = self.val_of(*args.get(3)?)?;
                let slice = self.val_of(*args.get(4)?)?;
                let coord = self.mk_v2i32(ab, cx, cy);
                let name = format!("air.write_texture_2d_array.{sfx}");
                let fn_id = self.air.declare_fn(&name, self.void_ty, vec![self.tex2d_arr_p, self.v2i32_ty, self.i32_ty, vty, self.i32_ty, self.i32_ty], 6);
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, slice, val_vec, c0, c3] });
                Some(MappedVal::Val(c0))
            }
            4 => {
                let tex = self.resolve_tex_ptr(h, self.tex3d_p)?;
                let cx = self.val_of(*args.get(2)?)?;
                let cy = self.val_of(*args.get(3)?)?;
                let cz = self.val_of(*args.get(4)?)?;
                let coord = self.mk_v3i32(ab, cx, cy, cz);
                let name = format!("air.write_texture_3d.{sfx}");
                let fn_id = self.air.declare_fn(&name, self.void_ty, vec![self.tex3d_p, self.v3i32_ty, vty, self.i32_ty, self.i32_ty], 6);
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, val_vec, c0, c3] });
                Some(MappedVal::Val(c0))
            }
            _ => {
                super::super::set_why(format!("tex_kind:{kind}"));
                None
            }
        }
    }

    /// Lowers typed 1D `bufferLoad` (68) / `bufferStore` (69).
    pub(super) fn lower_tbuf_load(&mut self, ab: usize, is_i32: bool, args: &[DxV]) -> Option<MappedVal> {
        let h = self.handle_of(*args.get(1)?)?;
        let Handle::Heap { kind: 10, uav, .. } = h else {
            super::super::set_why(format!("tbuf_load_handle:{h:?}"));
            return None;
        };
        let tbuf = self.resolve_tex_ptr(h, self.tbuf_p)?;
        let idx = self.val_of(*args.get(2)?)?;
        let (name, rty, vty, ety) = if is_i32 {
            ("air.read_texture_buffer_1d.s.v4i32", self.read_i32_ret, self.v4i32_ty, self.i32_ty)
        } else {
            ("air.read_texture_buffer_1d.v4f32", self.read_f32_ret, self.v4f32_ty, self.f32_ty)
        };
        let acc = self.air.c_i32(if uav { 3 } else { 0 });
        let fn_id = self.air.declare_fn(name, rty, vec![self.tbuf_p, self.i32_ty, self.i32_ty], 4);
        let res = self.air.emit(ab, rty, AirOp::Call { func: fn_id, args: vec![tbuf, idx, acc] });
        Some(self.unpack_res_vec4(ab, res, vty, ety))
    }

    pub(super) fn lower_tbuf_store(&mut self, ab: usize, is_i32: bool, args: &[DxV]) -> Option<MappedVal> {
        let h = self.handle_of(*args.get(1)?)?;
        let Handle::Heap { kind: 10, .. } = h else {
            super::super::set_why(format!("tbuf_store_handle:{h:?}"));
            return None;
        };
        let tbuf = self.resolve_tex_ptr(h, self.tbuf_p)?;
        let idx = self.val_of(*args.get(2)?)?;
        let (name, vty) = if is_i32 {
            ("air.write_texture_buffer_1d.s.v4i32", self.v4i32_ty)
        } else {
            ("air.write_texture_buffer_1d.v4f32", self.v4f32_ty)
        };
        let mut val_vec = self.air.c_undef(vty);
        for k in 0..4usize {
            let vk = self.val_of(*args.get(4 + k)?)?;
            let ck = self.air.c_i32(k as i32);
            val_vec = self.air.emit(ab, vty, AirOp::InsertElement { vec: val_vec, elt: vk, idx: ck });
        }
        let c0 = self.air.c_i32(0);
        let c3 = self.air.c_i32(3);
        let fn_id = self.air.declare_fn(name, self.void_ty, vec![self.tbuf_p, self.i32_ty, vty, self.i32_ty], 6);
        self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![tbuf, idx, val_vec, c3] });
        Some(MappedVal::Val(c0))
    }

    /// Lowers `sample` (60), `sampleBias` (61), `sampleLevel` (62),
    /// `sampleGrad` (63), `sampleCmp` (64), `sampleCmpLevelZero` (65).
    pub(super) fn lower_sample(&mut self, ab: usize, opcode: u32, args: &[DxV]) -> Option<MappedVal> {
        let th = self.handle_of(*args.get(1)?)?;
        let Handle::Heap { kind, .. } = th else {
            super::super::set_why("sample_non_heap_tex");
            return None;
        };
        let sh = self.handle_of(*args.get(2)?)?;
        let bias_at = match opcode {
            60 | 61 | 62 | 64 | 65 => Some(SMP_BIAS_AT),
            63 => Some(SMP_GRAD_BIAS_AT),
            _ => None,
        };
        let (smp, smp_bias) = self.resolve_sampler_ex(sh, bias_at)?;
        let tex_ty = self.tex_ptr_ty(kind)?;
        if kind == 10 {
            super::super::set_why("sample_tbuf");
            return None;
        }
        let (tex, tex_min_lod) = self.resolve_tex_with_min_lod(th, tex_ty)?;
        let t_true = self.air.c_i1(true);
        let c0 = self.air.c_i32(0);
        let zf = self.air.c_f32(0);
        let fmax_fn = self.air.declare_fn("air.fast_fmax.f32", self.f32_ty, vec![self.f32_ty, self.f32_ty], 3);

        // `slice` as float -> integer via `rint` + `fptoui` (DXIL passes slice in f32).
        let f_to_slice = |s: &mut Self, v: AirV| -> AirV {
            let rint = s.air.declare_fn("air.fast_rint.f32", s.f32_ty, vec![s.f32_ty], 3);
            let r = s.air.emit(ab, s.f32_ty, AirOp::Call { func: rint, args: vec![v] });
            // A slice the title rounds out of range reads as zero, as on D3D;
            // a bare fptoui of it would be out of range in AIR.
            s.lower_float_to_int(ab, r, s.i32_ty, true)
        };

        // Compute/Vertex/Mesh stages have no implicit screen-space derivatives
        // and pass `is_lod = true` with explicit LOD clamped against the
        // texture's streaming `ResourceMinLODClamp` (`Slot16 + 8`) and the
        // sampler's LOD bias (`Slot16 + 8`). Fragment `sample` (60),
        // `sampleBias` (61), and `sampleCmp` (64) use implicit derivatives
        // (`is_lod = false`) with `bias` and `clamp = fmax(tex_min_lod, dx_clamp)`.
        let is_frag = self.gfx.as_ref().is_some_and(|g| g.stage == StageKind::Fragment);
        match opcode {
            60 | 61 | 62 => {
                let (is_lod_v, lod, clamp) = if is_frag && opcode == 60 {
                    let smp_bias = smp_bias?;
                    let dx_clamp = self.opt_f32_or_zero(args.get(10))?;
                    let c = self.air.emit(ab, self.f32_ty, AirOp::Call { func: fmax_fn, args: vec![tex_min_lod, dx_clamp] });
                    (self.air.c_i1(false), smp_bias, c)
                } else if is_frag && opcode == 61 {
                    let smp_bias = smp_bias?;
                    let b = self.val_of(*args.get(10)?)?;
                    let sum = self.air.emit(ab, self.f32_ty, AirOp::Bin { op: BinOp::Add, a: smp_bias, b, fast_math: self.fast_math });
                    let dx_clamp = self.opt_f32_or_zero(args.get(11))?;
                    let c = self.air.emit(ab, self.f32_ty, AirOp::Call { func: fmax_fn, args: vec![tex_min_lod, dx_clamp] });
                    (self.air.c_i1(false), sum, c)
                } else {
                    let raw_lod = match opcode {
                        60 => {
                            let smp_bias = smp_bias?;
                            let dx_clamp = self.opt_f32_or_zero(args.get(10))?;
                            self.air.emit(ab, self.f32_ty, AirOp::Call { func: fmax_fn, args: vec![dx_clamp, smp_bias] })
                        }
                        61 => {
                            let smp_bias = smp_bias?;
                            let b = self.val_of(*args.get(10)?)?;
                            let sum = self.air.emit(ab, self.f32_ty, AirOp::Bin { op: BinOp::Add, a: smp_bias, b, fast_math: self.fast_math });
                            let dx_clamp = self.opt_f32_or_zero(args.get(11))?;
                            self.air.emit(ab, self.f32_ty, AirOp::Call { func: fmax_fn, args: vec![dx_clamp, sum] })
                        }
                        62 => {
                            // D3D adds the sampler's MipLODBias to SampleLevel's level too (zero here when the
                            // Metal sampler has it, which then adds it to level() itself).
                            let level = self.val_of(*args.get(10)?)?;
                            self.air.emit(ab, self.f32_ty, AirOp::Bin { op: BinOp::Add, a: smp_bias?, b: level, fast_math: self.fast_math })
                        }
                        _ => unreachable!(),
                    };
                    let l = self.air.emit(ab, self.f32_ty, AirOp::Call { func: fmax_fn, args: vec![tex_min_lod, raw_lod] });
                    (t_true, l, zf)
                };
                match kind {
                    1 => {
                        let u = self.val_of(*args.get(3)?)?;
                        let v = self.air.c_f32(0.5f32.to_bits());
                        let uv = self.mk_v2f32(ab, u, v);
                        let ox = self.opt_const_i32_offset(args.get(7))?;
                        let off = self.air.c_v2i32(ox, 0);
                        let fn_id = self.air.declare_fn(
                            "air.sample_texture_2d.v4f32",
                            self.read_f32_ret,
                            vec![self.tex2d_p, self.sampler_p, self.v2f32_ty, self.i1_ty, self.v2i32_ty, self.i1_ty, self.f32_ty, self.f32_ty, self.i32_ty],
                            5,
                        );
                        let res = self.air.emit(ab, self.read_f32_ret, AirOp::Call {
                            func: fn_id,
                            args: vec![tex, smp, uv, t_true, off, is_lod_v, lod, clamp, c0],
                        });
                        Some(self.unpack_res_vec4(ab, res, self.v4f32_ty, self.f32_ty))
                    }
                    6 => {
                        let u = self.val_of(*args.get(3)?)?;
                        let v = self.air.c_f32(0.5f32.to_bits());
                        let s_f = self.val_of(*args.get(4)?)?;
                        let uv = self.mk_v2f32(ab, u, v);
                        let slice = f_to_slice(self, s_f);
                        let ox = self.opt_const_i32_offset(args.get(7))?;
                        let off = self.air.c_v2i32(ox, 0);
                        let fn_id = self.air.declare_fn(
                            "air.sample_texture_2d_array.v4f32",
                            self.read_f32_ret,
                            vec![self.tex2d_arr_p, self.sampler_p, self.v2f32_ty, self.i32_ty, self.i1_ty, self.v2i32_ty, self.i1_ty, self.f32_ty, self.f32_ty, self.i32_ty],
                            5,
                        );
                        let res = self.air.emit(ab, self.read_f32_ret, AirOp::Call {
                            func: fn_id,
                            args: vec![tex, smp, uv, slice, t_true, off, is_lod_v, lod, clamp, c0],
                        });
                        Some(self.unpack_res_vec4(ab, res, self.v4f32_ty, self.f32_ty))
                    }
                    2 => {
                        let u = self.val_of(*args.get(3)?)?;
                        let v = self.val_of(*args.get(4)?)?;
                        let uv = self.mk_v2f32(ab, u, v);
                        let ox = self.opt_const_i32_offset(args.get(7))?;
                        let oy = self.opt_const_i32_offset(args.get(8))?;
                        let off = self.air.c_v2i32(ox, oy);
                        let fn_id = self.air.declare_fn(
                            "air.sample_texture_2d.v4f32",
                            self.read_f32_ret,
                            vec![self.tex2d_p, self.sampler_p, self.v2f32_ty, self.i1_ty, self.v2i32_ty, self.i1_ty, self.f32_ty, self.f32_ty, self.i32_ty],
                            5,
                        );
                        let res = self.air.emit(ab, self.read_f32_ret, AirOp::Call {
                            func: fn_id,
                            args: vec![tex, smp, uv, t_true, off, is_lod_v, lod, clamp, c0],
                        });
                        Some(self.unpack_res_vec4(ab, res, self.v4f32_ty, self.f32_ty))
                    }
                    7 => {
                        let u = self.val_of(*args.get(3)?)?;
                        let v = self.val_of(*args.get(4)?)?;
                        let s_f = self.val_of(*args.get(5)?)?;
                        let uv = self.mk_v2f32(ab, u, v);
                        let slice = f_to_slice(self, s_f);
                        let ox = self.opt_const_i32_offset(args.get(7))?;
                        let oy = self.opt_const_i32_offset(args.get(8))?;
                        let off = self.air.c_v2i32(ox, oy);
                        let fn_id = self.air.declare_fn(
                            "air.sample_texture_2d_array.v4f32",
                            self.read_f32_ret,
                            vec![self.tex2d_arr_p, self.sampler_p, self.v2f32_ty, self.i32_ty, self.i1_ty, self.v2i32_ty, self.i1_ty, self.f32_ty, self.f32_ty, self.i32_ty],
                            5,
                        );
                        let res = self.air.emit(ab, self.read_f32_ret, AirOp::Call {
                            func: fn_id,
                            args: vec![tex, smp, uv, slice, t_true, off, is_lod_v, lod, clamp, c0],
                        });
                        Some(self.unpack_res_vec4(ab, res, self.v4f32_ty, self.f32_ty))
                    }
                    4 => {
                        let u = self.val_of(*args.get(3)?)?;
                        let v = self.val_of(*args.get(4)?)?;
                        let w = self.val_of(*args.get(5)?)?;
                        let uvw = self.mk_v3f32(ab, u, v, w);
                        let ox = self.opt_const_i32_offset(args.get(7))?;
                        let oy = self.opt_const_i32_offset(args.get(8))?;
                        let oz = self.opt_const_i32_offset(args.get(9))?;
                        let off = self.air.c_v3i32(ox, oy, oz);
                        let fn_id = self.air.declare_fn(
                            "air.sample_texture_3d.v4f32",
                            self.read_f32_ret,
                            vec![self.tex3d_p, self.sampler_p, self.v3f32_ty, self.i1_ty, self.v3i32_ty, self.i1_ty, self.f32_ty, self.f32_ty, self.i32_ty],
                            5,
                        );
                        let res = self.air.emit(ab, self.read_f32_ret, AirOp::Call {
                            func: fn_id,
                            args: vec![tex, smp, uvw, t_true, off, is_lod_v, lod, clamp, c0],
                        });
                        Some(self.unpack_res_vec4(ab, res, self.v4f32_ty, self.f32_ty))
                    }
                    5 => {
                        let u = self.val_of(*args.get(3)?)?;
                        let v = self.val_of(*args.get(4)?)?;
                        let w = self.val_of(*args.get(5)?)?;
                        let uvw = self.mk_v3f32(ab, u, v, w);
                        let fn_id = self.air.declare_fn(
                            "air.sample_texture_cube.v4f32",
                            self.read_f32_ret,
                            vec![self.texcube_p, self.sampler_p, self.v3f32_ty, self.i1_ty, self.f32_ty, self.f32_ty, self.i32_ty],
                            5,
                        );
                        let res = self.air.emit(ab, self.read_f32_ret, AirOp::Call {
                            func: fn_id,
                            args: vec![tex, smp, uvw, is_lod_v, lod, clamp, c0],
                        });
                        Some(self.unpack_res_vec4(ab, res, self.v4f32_ty, self.f32_ty))
                    }
                    9 => {
                        let u = self.val_of(*args.get(3)?)?;
                        let v = self.val_of(*args.get(4)?)?;
                        let w = self.val_of(*args.get(5)?)?;
                        let s_f = self.val_of(*args.get(6)?)?;
                        let uvw = self.mk_v3f32(ab, u, v, w);
                        let slice = f_to_slice(self, s_f);
                        let fn_id = self.air.declare_fn(
                            "air.sample_texture_cube_array.v4f32",
                            self.read_f32_ret,
                            vec![self.texcube_arr_p, self.sampler_p, self.v3f32_ty, self.i32_ty, self.i1_ty, self.f32_ty, self.f32_ty, self.i32_ty],
                            5,
                        );
                        let res = self.air.emit(ab, self.read_f32_ret, AirOp::Call {
                            func: fn_id,
                            args: vec![tex, smp, uvw, slice, is_lod_v, lod, clamp, c0],
                        });
                        Some(self.unpack_res_vec4(ab, res, self.v4f32_ty, self.f32_ty))
                    }
                    _ => {
                super::super::set_why(format!("tex_kind:{kind}"));
                None
            }
                }
            }
            63 => {
                // sampleGrad(63, tex, smp, c0..c3, o0..o2, ddx0..ddx2, ddy0..ddy2, clamp)
                // The sampler's LOD bias, where the hardware leaves it out of gradient samples:
                // log2(rho * 2^bias) = log2(rho) + bias, before the clamps, as D3D12 adds it.
                let exp2 = self.air.declare_fn("air.fast_exp2.f32", self.f32_ty, vec![self.f32_ty], 3);
                let scale = self.air.emit(ab, self.f32_ty, AirOp::Call { func: exp2, args: vec![smp_bias?] });
                let dx_clamp = self.opt_f32_or_zero(args.get(16))?;
                let clamp = self.air.emit(ab, self.f32_ty, AirOp::Call { func: fmax_fn, args: vec![tex_min_lod, dx_clamp] });
                match kind {
                    1 => {
                        let u = self.val_of(*args.get(3)?)?;
                        let v = self.air.c_f32(0.5f32.to_bits());
                        let uv = self.mk_v2f32(ab, u, v);
                        let ox = self.opt_const_i32_offset(args.get(7))?;
                        let off = self.air.c_v2i32(ox, 0);
                        let ddx_x = self.scaled_gradient(ab, args.get(10), scale)?;
                        let ddx = self.mk_v2f32(ab, ddx_x, zf);
                        let ddy_x = self.scaled_gradient(ab, args.get(13), scale)?;
                        let ddy = self.mk_v2f32(ab, ddy_x, zf);
                        let fn_id = self.air.declare_fn(
                            "air.sample_texture_2d_grad.v4f32",
                            self.read_f32_ret,
                            vec![self.tex2d_p, self.sampler_p, self.v2f32_ty, self.v2f32_ty, self.v2f32_ty, self.f32_ty, self.i1_ty, self.v2i32_ty, self.i32_ty],
                            5,
                        );
                        let res = self.air.emit(ab, self.read_f32_ret, AirOp::Call {
                            func: fn_id,
                            args: vec![tex, smp, uv, ddx, ddy, clamp, t_true, off, c0],
                        });
                        Some(self.unpack_res_vec4(ab, res, self.v4f32_ty, self.f32_ty))
                    }
                    6 => {
                        let u = self.val_of(*args.get(3)?)?;
                        let v = self.air.c_f32(0.5f32.to_bits());
                        let uv = self.mk_v2f32(ab, u, v);
                        let s_f = self.val_of(*args.get(4)?)?;
                        let slice = f_to_slice(self, s_f);
                        let ox = self.opt_const_i32_offset(args.get(7))?;
                        let off = self.air.c_v2i32(ox, 0);
                        let ddx_x = self.scaled_gradient(ab, args.get(10), scale)?;
                        let ddx = self.mk_v2f32(ab, ddx_x, zf);
                        let ddy_x = self.scaled_gradient(ab, args.get(13), scale)?;
                        let ddy = self.mk_v2f32(ab, ddy_x, zf);
                        let fn_id = self.air.declare_fn(
                            "air.sample_texture_2d_array_grad.v4f32",
                            self.read_f32_ret,
                            vec![self.tex2d_arr_p, self.sampler_p, self.v2f32_ty, self.i32_ty, self.v2f32_ty, self.v2f32_ty, self.f32_ty, self.i1_ty, self.v2i32_ty, self.i32_ty],
                            5,
                        );
                        let res = self.air.emit(ab, self.read_f32_ret, AirOp::Call {
                            func: fn_id,
                            args: vec![tex, smp, uv, slice, ddx, ddy, clamp, t_true, off, c0],
                        });
                        Some(self.unpack_res_vec4(ab, res, self.v4f32_ty, self.f32_ty))
                    }
                    2 => {
                        let u = self.val_of(*args.get(3)?)?;
                        let v = self.val_of(*args.get(4)?)?;
                        let uv = self.mk_v2f32(ab, u, v);
                        let ox = self.opt_const_i32_offset(args.get(7))?;
                        let oy = self.opt_const_i32_offset(args.get(8))?;
                        let off = self.air.c_v2i32(ox, oy);
                        let ddx_x = self.scaled_gradient(ab, args.get(10), scale)?;
                        let ddx_y = self.scaled_gradient(ab, args.get(11), scale)?;
                        let ddx = self.mk_v2f32(ab, ddx_x, ddx_y);
                        let ddy_x = self.scaled_gradient(ab, args.get(13), scale)?;
                        let ddy_y = self.scaled_gradient(ab, args.get(14), scale)?;
                        let ddy = self.mk_v2f32(ab, ddy_x, ddy_y);
                        let fn_id = self.air.declare_fn(
                            "air.sample_texture_2d_grad.v4f32",
                            self.read_f32_ret,
                            vec![self.tex2d_p, self.sampler_p, self.v2f32_ty, self.v2f32_ty, self.v2f32_ty, self.f32_ty, self.i1_ty, self.v2i32_ty, self.i32_ty],
                            5,
                        );
                        let res = self.air.emit(ab, self.read_f32_ret, AirOp::Call {
                            func: fn_id,
                            args: vec![tex, smp, uv, ddx, ddy, clamp, t_true, off, c0],
                        });
                        Some(self.unpack_res_vec4(ab, res, self.v4f32_ty, self.f32_ty))
                    }
                    7 => {
                        let u = self.val_of(*args.get(3)?)?;
                        let v = self.val_of(*args.get(4)?)?;
                        let uv = self.mk_v2f32(ab, u, v);
                        let s_f = self.val_of(*args.get(5)?)?;
                        let slice = f_to_slice(self, s_f);
                        let ox = self.opt_const_i32_offset(args.get(7))?;
                        let oy = self.opt_const_i32_offset(args.get(8))?;
                        let off = self.air.c_v2i32(ox, oy);
                        let ddx_x = self.scaled_gradient(ab, args.get(10), scale)?;
                        let ddx_y = self.scaled_gradient(ab, args.get(11), scale)?;
                        let ddx = self.mk_v2f32(ab, ddx_x, ddx_y);
                        let ddy_x = self.scaled_gradient(ab, args.get(13), scale)?;
                        let ddy_y = self.scaled_gradient(ab, args.get(14), scale)?;
                        let ddy = self.mk_v2f32(ab, ddy_x, ddy_y);
                        let fn_id = self.air.declare_fn(
                            "air.sample_texture_2d_array_grad.v4f32",
                            self.read_f32_ret,
                            vec![self.tex2d_arr_p, self.sampler_p, self.v2f32_ty, self.i32_ty, self.v2f32_ty, self.v2f32_ty, self.f32_ty, self.i1_ty, self.v2i32_ty, self.i32_ty],
                            5,
                        );
                        let res = self.air.emit(ab, self.read_f32_ret, AirOp::Call {
                            func: fn_id,
                            args: vec![tex, smp, uv, slice, ddx, ddy, clamp, t_true, off, c0],
                        });
                        Some(self.unpack_res_vec4(ab, res, self.v4f32_ty, self.f32_ty))
                    }
                    4 => {
                        let u = self.val_of(*args.get(3)?)?;
                        let v = self.val_of(*args.get(4)?)?;
                        let w = self.val_of(*args.get(5)?)?;
                        let uvw = self.mk_v3f32(ab, u, v, w);
                        let ox = self.opt_const_i32_offset(args.get(7))?;
                        let oy = self.opt_const_i32_offset(args.get(8))?;
                        let oz = self.opt_const_i32_offset(args.get(9))?;
                        let off = self.air.c_v3i32(ox, oy, oz);
                        let dx0 = self.scaled_gradient(ab, args.get(10), scale)?;
                        let dx1 = self.scaled_gradient(ab, args.get(11), scale)?;
                        let dx2 = self.scaled_gradient(ab, args.get(12), scale)?;
                        let ddx = self.mk_v3f32(ab, dx0, dx1, dx2);
                        let dy0 = self.scaled_gradient(ab, args.get(13), scale)?;
                        let dy1 = self.scaled_gradient(ab, args.get(14), scale)?;
                        let dy2 = self.scaled_gradient(ab, args.get(15), scale)?;
                        let ddy = self.mk_v3f32(ab, dy0, dy1, dy2);
                        let fn_id = self.air.declare_fn(
                            "air.sample_texture_3d_grad.v4f32",
                            self.read_f32_ret,
                            vec![self.tex3d_p, self.sampler_p, self.v3f32_ty, self.v3f32_ty, self.v3f32_ty, self.f32_ty, self.i1_ty, self.v3i32_ty, self.i32_ty],
                            5,
                        );
                        let res = self.air.emit(ab, self.read_f32_ret, AirOp::Call {
                            func: fn_id,
                            args: vec![tex, smp, uvw, ddx, ddy, clamp, t_true, off, c0],
                        });
                        Some(self.unpack_res_vec4(ab, res, self.v4f32_ty, self.f32_ty))
                    }
                    9 => {
                        let u = self.val_of(*args.get(3)?)?;
                        let v = self.val_of(*args.get(4)?)?;
                        let w = self.val_of(*args.get(5)?)?;
                        let s_f = self.val_of(*args.get(6)?)?;
                        let uvw = self.mk_v3f32(ab, u, v, w);
                        let slice = f_to_slice(self, s_f);
                        let dx0 = self.scaled_gradient(ab, args.get(10), scale)?;
                        let dx1 = self.scaled_gradient(ab, args.get(11), scale)?;
                        let dx2 = self.scaled_gradient(ab, args.get(12), scale)?;
                        let ddx = self.mk_v3f32(ab, dx0, dx1, dx2);
                        let dy0 = self.scaled_gradient(ab, args.get(13), scale)?;
                        let dy1 = self.scaled_gradient(ab, args.get(14), scale)?;
                        let dy2 = self.scaled_gradient(ab, args.get(15), scale)?;
                        let ddy = self.mk_v3f32(ab, dy0, dy1, dy2);
                        let fn_id = self.air.declare_fn(
                            "air.sample_texture_cube_array_grad.v4f32",
                            self.read_f32_ret,
                            vec![self.texcube_arr_p, self.sampler_p, self.v3f32_ty, self.i32_ty, self.v3f32_ty, self.v3f32_ty, self.f32_ty, self.i32_ty],
                            5,
                        );
                        let res = self.air.emit(ab, self.read_f32_ret, AirOp::Call {
                            func: fn_id,
                            args: vec![tex, smp, uvw, slice, ddx, ddy, clamp, c0],
                        });
                        Some(self.unpack_res_vec4(ab, res, self.v4f32_ty, self.f32_ty))
                    }
                    _ => {
                super::super::set_why(format!("tex_kind:{kind}"));
                None
            }
                }
            }
            64 | 65 => {
                // sampleCmp(64, tex, smp, c0..c3, o0..o2, cmpVal, clamp)
                // sampleCmpLevelZero(65, tex, smp, c0..c3, o0..o2, cmpVal)
                let cmp_val = self.val_of(*args.get(10)?)?;
                let (is_lod_v, lod_or_bias, clamp) = if opcode == 65 {
                    // Level zero still takes the sampler's MipLODBias.
                    let l = self.air.emit(ab, self.f32_ty, AirOp::Call { func: fmax_fn, args: vec![tex_min_lod, smp_bias?] });
                    (t_true, l, zf)
                } else if is_frag {
                    let dx_clamp = self.opt_f32_or_zero(args.get(11))?;
                    let c = self.air.emit(ab, self.f32_ty, AirOp::Call { func: fmax_fn, args: vec![tex_min_lod, dx_clamp] });
                    (self.air.c_i1(false), smp_bias?, c)
                } else {
                    let smp_bias = smp_bias?;
                    let dx_clamp = self.opt_f32_or_zero(args.get(11))?;
                    let raw_lod = self.air.emit(ab, self.f32_ty, AirOp::Call { func: fmax_fn, args: vec![dx_clamp, smp_bias] });
                    let l = self.air.emit(ab, self.f32_ty, AirOp::Call { func: fmax_fn, args: vec![tex_min_lod, raw_lod] });
                    (t_true, l, zf)
                };
                let c1 = self.air.c_i32(1);
                let res = match kind {
                    1 => {
                        let u = self.val_of(*args.get(3)?)?;
                        let v = self.air.c_f32(0.5f32.to_bits());
                        let uv = self.mk_v2f32(ab, u, v);
                        let ox = self.opt_const_i32_offset(args.get(7))?;
                        let off = self.air.c_v2i32(ox, 0);
                        let dep = self.air.emit(ab, self.depth2d_p, AirOp::Cast { op: CastOp::Bitcast, v: tex });
                        let fn_id = self.air.declare_fn(
                            "air.sample_compare_depth_2d.f32",
                            self.cmp_f32_ret,
                            vec![self.depth2d_p, self.sampler_p, self.i32_ty, self.v2f32_ty, self.f32_ty, self.i1_ty, self.v2i32_ty, self.i1_ty, self.f32_ty, self.f32_ty, self.i32_ty],
                            5,
                        );
                        self.air.emit(ab, self.cmp_f32_ret, AirOp::Call {
                            func: fn_id,
                            args: vec![dep, smp, c1, uv, cmp_val, t_true, off, is_lod_v, lod_or_bias, clamp, c0],
                        })
                    }
                    6 => {
                        let u = self.val_of(*args.get(3)?)?;
                        let v = self.air.c_f32(0.5f32.to_bits());
                        let uv = self.mk_v2f32(ab, u, v);
                        let s_f = self.val_of(*args.get(4)?)?;
                        let slice = f_to_slice(self, s_f);
                        let ox = self.opt_const_i32_offset(args.get(7))?;
                        let off = self.air.c_v2i32(ox, 0);
                        let dep = self.air.emit(ab, self.depth2d_arr_p, AirOp::Cast { op: CastOp::Bitcast, v: tex });
                        let fn_id = self.air.declare_fn(
                            "air.sample_compare_depth_2d_array.f32",
                            self.cmp_f32_ret,
                            vec![self.depth2d_arr_p, self.sampler_p, self.i32_ty, self.v2f32_ty, self.i32_ty, self.f32_ty, self.i1_ty, self.v2i32_ty, self.i1_ty, self.f32_ty, self.f32_ty, self.i32_ty],
                            5,
                        );
                        self.air.emit(ab, self.cmp_f32_ret, AirOp::Call {
                            func: fn_id,
                            args: vec![dep, smp, c1, uv, slice, cmp_val, t_true, off, is_lod_v, lod_or_bias, clamp, c0],
                        })
                    }
                    2 => {
                        let u = self.val_of(*args.get(3)?)?;
                        let v = self.val_of(*args.get(4)?)?;
                        let uv = self.mk_v2f32(ab, u, v);
                        let ox = self.opt_const_i32_offset(args.get(7))?;
                        let oy = self.opt_const_i32_offset(args.get(8))?;
                        let off = self.air.c_v2i32(ox, oy);
                        let dep = self.air.emit(ab, self.depth2d_p, AirOp::Cast { op: CastOp::Bitcast, v: tex });
                        let fn_id = self.air.declare_fn(
                            "air.sample_compare_depth_2d.f32",
                            self.cmp_f32_ret,
                            vec![self.depth2d_p, self.sampler_p, self.i32_ty, self.v2f32_ty, self.f32_ty, self.i1_ty, self.v2i32_ty, self.i1_ty, self.f32_ty, self.f32_ty, self.i32_ty],
                            5,
                        );
                        self.air.emit(ab, self.cmp_f32_ret, AirOp::Call {
                            func: fn_id,
                            args: vec![dep, smp, c1, uv, cmp_val, t_true, off, is_lod_v, lod_or_bias, clamp, c0],
                        })
                    }
                    7 => {
                        let u = self.val_of(*args.get(3)?)?;
                        let v = self.val_of(*args.get(4)?)?;
                        let uv = self.mk_v2f32(ab, u, v);
                        let s_f = self.val_of(*args.get(5)?)?;
                        let slice = f_to_slice(self, s_f);
                        let ox = self.opt_const_i32_offset(args.get(7))?;
                        let oy = self.opt_const_i32_offset(args.get(8))?;
                        let off = self.air.c_v2i32(ox, oy);
                        let dep = self.air.emit(ab, self.depth2d_arr_p, AirOp::Cast { op: CastOp::Bitcast, v: tex });
                        let fn_id = self.air.declare_fn(
                            "air.sample_compare_depth_2d_array.f32",
                            self.cmp_f32_ret,
                            vec![self.depth2d_arr_p, self.sampler_p, self.i32_ty, self.v2f32_ty, self.i32_ty, self.f32_ty, self.i1_ty, self.v2i32_ty, self.i1_ty, self.f32_ty, self.f32_ty, self.i32_ty],
                            5,
                        );
                        self.air.emit(ab, self.cmp_f32_ret, AirOp::Call {
                            func: fn_id,
                            args: vec![dep, smp, c1, uv, slice, cmp_val, t_true, off, is_lod_v, lod_or_bias, clamp, c0],
                        })
                    }
                    _ => {
                        super::super::set_why(format!("sample_cmp_kind:{kind}"));
                        return None;
                    }
                };
                let r0 = self.air.emit(ab, self.f32_ty, AirOp::ExtractValue { agg: res, idx: 0 });
                Some(MappedVal::Fields(vec![r0, zf, zf, zf, c0]))
            }
            _ => {
                super::super::set_why(format!("tex_kind:{kind}"));
                None
            }
        }
    }

    /// Lowers `dx.op.calculateLOD.f32` (81) for fragment shaders on 1D/1D-array/2D/2D-array/3D/cube textures.
    pub(super) fn lower_calculate_lod(&mut self, ab: usize, args: &[DxV]) -> Option<MappedVal> {
        if !self.gfx.as_ref().is_some_and(|g| g.stage == StageKind::Fragment) {
            super::super::set_why("calc_lod_non_frag");
            return None;
        }
        let th = self.handle_of(*args.get(1)?)?;
        let Handle::Heap { kind, .. } = th else {
            super::super::set_why("calc_lod_non_heap_tex");
            return None;
        };
        let sh = self.handle_of(*args.get(2)?)?;
        let (smp, _) = self.resolve_sampler_ex(sh, None)?;
        let tex_ty = self.tex_ptr_ty(kind)?;
        if kind == 10 {
            super::super::set_why("calc_lod_tbuf");
            return None;
        }
        let tex = self.resolve_tex_ptr(th, tex_ty)?;
        let c0 = self.air.c_i32(0);
        let half = self.air.c_f32(0.5f32.to_bits());
        let (suffix, coord, coord_ty) = match kind {
            1 => {
                let u = self.val_of(*args.get(3)?)?;
                ("2d", self.mk_v2f32(ab, u, half), self.v2f32_ty)
            }
            2 => {
                let u = self.val_of(*args.get(3)?)?;
                let v = self.val_of(*args.get(4)?)?;
                ("2d", self.mk_v2f32(ab, u, v), self.v2f32_ty)
            }
            6 => {
                let u = self.val_of(*args.get(3)?)?;
                ("2d_array", self.mk_v2f32(ab, u, half), self.v2f32_ty)
            }
            7 => {
                let u = self.val_of(*args.get(3)?)?;
                let v = self.val_of(*args.get(4)?)?;
                ("2d_array", self.mk_v2f32(ab, u, v), self.v2f32_ty)
            }
            4 => {
                let u = self.val_of(*args.get(3)?)?;
                let v = self.val_of(*args.get(4)?)?;
                let w = self.val_of(*args.get(5)?)?;
                ("3d", self.mk_v3f32(ab, u, v, w), self.v3f32_ty)
            }
            5 => {
                let u = self.val_of(*args.get(3)?)?;
                let v = self.val_of(*args.get(4)?)?;
                let w = self.val_of(*args.get(5)?)?;
                ("cube", self.mk_v3f32(ab, u, v, w), self.v3f32_ty)
            }
            9 => {
                let u = self.val_of(*args.get(3)?)?;
                let v = self.val_of(*args.get(4)?)?;
                let w = self.val_of(*args.get(5)?)?;
                ("cube_array", self.mk_v3f32(ab, u, v, w), self.v3f32_ty)
            }
            _ => {
                super::super::set_why(format!("tex_kind:{kind}"));
                return None;
            }
        };
        let emit_lod = |s: &mut Self, clamped: bool| -> AirV {
            let mode = if clamped { "clamped" } else { "unclamped" };
            let name = format!("air.calculate_{mode}_lod_texture_{suffix}");
            let fn_id = s.air.declare_fn(&name, s.f32_ty, vec![tex_ty, s.sampler_p, coord_ty, s.i32_ty], 5);
            s.air.emit(ab, s.f32_ty, AirOp::Call { func: fn_id, args: vec![tex, smp, coord, c0] })
        };
        let val = if let Some(cl) = self.const_u32(*args.get(6)?) {
            emit_lod(self, cl != 0)
        } else {
            let cond = self.val_of(*args.get(6)?)?;
            let clamped = emit_lod(self, true);
            let unclamped = emit_lod(self, false);
            self.air.emit(ab, self.f32_ty, AirOp::Select { cond, t: clamped, f: unclamped })
        };
        Some(MappedVal::Val(val))
    }

    /// A gather's texel offsets for Metal, and the coordinates to use with
    /// them. Metal takes -8 to 7 (it keeps the low four bits of any other,
    /// as on Apple 10), while the console and D3D give a gather's offsets six
    /// bits, -32 to 31, and let the program compute them. What is past
    /// Metal's range, a multiple of 16 texels, moves the coordinate instead.
    fn gather_offsets(&mut self, ab: usize, kind: u8, tex: AirV, args: &[DxV], uv: [AirV; 2]) -> Option<(AirV, AirV, AirV)> {
        let constant = |x: Option<&DxV>| match x {
            None => Some(0),
            Some(&x) if self.is_undef(x) => Some(0),
            Some(&x) => self.const_u32(x).map(|n| n as i32),
        };
        if let (Some(x), Some(y)) = (constant(args.get(7)), constant(args.get(8)))
            && (-8..=7).contains(&x)
            && (-8..=7).contains(&y)
        {
            return Some((self.air.c_v2i32(x, y), uv[0], uv[1]));
        }
        let (ty, sizes) = match kind {
            2 => (self.tex2d_p, ["air.get_width_texture_2d", "air.get_height_texture_2d"]),
            7 => (self.tex2d_arr_p, ["air.get_width_texture_2d_array", "air.get_height_texture_2d_array"]),
            _ => {
                super::super::set_why(format!("tex_kind:{kind}"));
                return None;
            }
        };
        let mut off = self.air.c_undef(self.v2i32_ty);
        let mut uv = uv;
        for k in 0..2 {
            let o = match args.get(7 + k) {
                Some(&x) if !self.is_undef(x) => self.val_of(x)?,
                _ => self.air.c_i32(0),
            };
            let (eight, fifteen) = (self.air.c_i32(8), self.air.c_i32(15));
            let bin = |s: &mut Self, op, a, b| s.air.emit(ab, s.i32_ty, AirOp::Bin { op, a, b, fast_math: 0 });
            let t = bin(self, BinOp::Add, o, eight);
            let t = bin(self, BinOp::And, t, fifteen);
            let near = bin(self, BinOp::Sub, t, eight);
            let far = bin(self, BinOp::Sub, o, near);
            let size_fn = self.air.declare_fn(sizes[k], self.i32_ty, vec![ty, self.i32_ty], 4);
            let c0 = self.air.c_i32(0);
            let size = self.air.emit(ab, self.i32_ty, AirOp::Call { func: size_fn, args: vec![tex, c0] });
            let size = self.air.emit(ab, self.f32_ty, AirOp::Cast { op: CastOp::UiToFp, v: size });
            let far = self.air.emit(ab, self.f32_ty, AirOp::Cast { op: CastOp::SiToFp, v: far });
            let moved = self.air.emit(ab, self.f32_ty, AirOp::Bin { op: BinOp::SDiv, a: far, b: size, fast_math: 0 });
            uv[k] = self.air.emit(ab, self.f32_ty, AirOp::Bin { op: BinOp::Add, a: uv[k], b: moved, fast_math: 0 });
            let idx = self.air.c_i32(k as i32);
            off = self.air.emit(ab, self.v2i32_ty, AirOp::InsertElement { vec: off, elt: near, idx });
        }
        Some((off, uv[0], uv[1]))
    }

    /// Lowers `dx.op.textureGather.f32` (73) for 1D, 1D-array, 2D, and 2D-array textures.
    pub(super) fn lower_gather(&mut self, ab: usize, args: &[DxV]) -> Option<MappedVal> {
        let th = self.handle_of(*args.get(1)?)?;
        let Handle::Heap { kind, .. } = th else {
            super::super::set_why("gather_non_heap_tex");
            return None;
        };
        let sh = self.handle_of(*args.get(2)?)?;
        let (smp, _) = self.resolve_sampler_ex(sh, None)?;
        let tex_ty = self.tex_ptr_ty(kind)?;
        let tex = self.resolve_tex_ptr(th, tex_ty)?;
        let t_true = self.air.c_i1(true);
        let c0 = self.air.c_i32(0);
        let comp = self.val_of(*args.get(9)?)?;
        let u = self.val_of(*args.get(3)?)?;
        let v = self.val_of(*args.get(4)?)?;
        let (off, u, v) = self.gather_offsets(ab, kind, tex, args, [u, v])?;
        let uv = self.mk_v2f32(ab, u, v);
        match kind {
            2 => {
                let fn_id = self.air.declare_fn(
                    "air.gather_texture_2d.v4f32",
                    self.read_f32_ret,
                    vec![self.tex2d_p, self.sampler_p, self.v2f32_ty, self.i1_ty, self.v2i32_ty, self.i32_ty, self.i32_ty],
                    5,
                );
                let res = self.air.emit(ab, self.read_f32_ret, AirOp::Call {
                    func: fn_id,
                    args: vec![tex, smp, uv, t_true, off, comp, c0],
                });
                Some(self.unpack_res_vec4(ab, res, self.v4f32_ty, self.f32_ty))
            }
            7 => {
                let s_f = self.val_of(*args.get(5)?)?;
                let rint = self.air.declare_fn("air.fast_rint.f32", self.f32_ty, vec![self.f32_ty], 3);
                let r = self.air.emit(ab, self.f32_ty, AirOp::Call { func: rint, args: vec![s_f] });
                let slice = self.lower_float_to_int(ab, r, self.i32_ty, true);
                let fn_id = self.air.declare_fn(
                    "air.gather_texture_2d_array.v4f32",
                    self.read_f32_ret,
                    vec![self.tex2d_arr_p, self.sampler_p, self.v2f32_ty, self.i32_ty, self.i1_ty, self.v2i32_ty, self.i32_ty, self.i32_ty],
                    5,
                );
                let res = self.air.emit(ab, self.read_f32_ret, AirOp::Call {
                    func: fn_id,
                    args: vec![tex, smp, uv, slice, t_true, off, comp, c0],
                });
                Some(self.unpack_res_vec4(ab, res, self.v4f32_ty, self.f32_ty))
            }
            _ => {
                super::super::set_why(format!("tex_kind:{kind}"));
                None
            }
        }
    }

    /// Lowers `dx.op.getDimensions` (72) guarded by `air.is_null_texture_*` or
    /// reading descriptor buffer byte size from `Slot16 + 8`.
    pub(super) fn lower_get_dimensions(&mut self, ab: usize, args: &[DxV]) -> Option<MappedVal> {
        let h = self.handle_of(*args.get(1)?)?;
        let Handle::Heap { def_ab, idx, kind, stride, .. } = h else {
            super::super::set_why("getdim_non_heap");
            return None;
        };
        let mip = match args.get(2).copied()? {
            x if self.is_undef(x) => self.air.c_i32(0),
            other => self.val_of(other)?,
        };
        let c0 = self.air.c_i32(0);
        let guard_null = |s: &mut Self, is_null: AirV, v: AirV| -> AirV {
            s.air.emit(ab, s.i32_ty, AirOp::Select { cond: is_null, t: c0, f: v })
        };
        match kind {
            1 => {
                // Texture1D backed by height-1 MTLTextureType2D.
                let tex = self.resolve_tex_ptr(h, self.tex2d_p)?;
                let null_fn = self.air.declare_fn("air.is_null_texture_2d", self.i1_ty, vec![self.tex2d_p], 4);
                let is_null = self.air.emit(ab, self.i1_ty, AirOp::Call { func: null_fn, args: vec![tex] });
                let wf = self.air.declare_fn("air.get_width_texture_2d", self.i32_ty, vec![self.tex2d_p, self.i32_ty], 4);
                let mf = self.air.declare_fn("air.get_num_mip_levels_texture_2d", self.i32_ty, vec![self.tex2d_p], 4);
                let wr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: wf, args: vec![tex, mip] });
                let mr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: mf, args: vec![tex] });
                let w = guard_null(self, is_null, wr);
                let m = guard_null(self, is_null, mr);
                Some(MappedVal::Fields(vec![w, c0, c0, m]))
            }
            6 => {
                // Texture1DArray backed by height-1 MTLTextureType2DArray.
                let tex = self.resolve_tex_ptr(h, self.tex2d_arr_p)?;
                let null_fn = self.air.declare_fn("air.is_null_texture_2d_array", self.i1_ty, vec![self.tex2d_arr_p], 4);
                let is_null = self.air.emit(ab, self.i1_ty, AirOp::Call { func: null_fn, args: vec![tex] });
                let wf = self.air.declare_fn("air.get_width_texture_2d_array", self.i32_ty, vec![self.tex2d_arr_p, self.i32_ty], 4);
                let af = self.air.declare_fn("air.get_array_size_texture_2d_array", self.i32_ty, vec![self.tex2d_arr_p], 4);
                let mf = self.air.declare_fn("air.get_num_mip_levels_texture_2d_array", self.i32_ty, vec![self.tex2d_arr_p], 4);
                let wr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: wf, args: vec![tex, mip] });
                let ar = self.air.emit(ab, self.i32_ty, AirOp::Call { func: af, args: vec![tex] });
                let mr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: mf, args: vec![tex] });
                let w = guard_null(self, is_null, wr);
                let arr = guard_null(self, is_null, ar);
                let m = guard_null(self, is_null, mr);
                Some(MappedVal::Fields(vec![w, arr, c0, m]))
            }
            10 => {
                let tbuf = self.resolve_tex_ptr(h, self.tbuf_p)?;
                let null_fn = self.air.declare_fn("air.is_null_texture_buffer_1d", self.i1_ty, vec![self.tbuf_p], 4);
                let is_null = self.air.emit(ab, self.i1_ty, AirOp::Call { func: null_fn, args: vec![tbuf] });
                let wf = self.air.declare_fn("air.get_width_texture_buffer_1d", self.i32_ty, vec![self.tbuf_p], 4);
                let wr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: wf, args: vec![tbuf] });
                let w = guard_null(self, is_null, wr);
                Some(MappedVal::Fields(vec![w, c0, c0, c0]))
            }
            11 => {
                let target_ab = if self.air.const_int(idx).is_some() { self.entry_ab } else { def_ab };
                let entry_i8 = self.resolve_res_entry_i8(def_ab, idx, false)?;
                let c8 = self.air.c_i64(8);
                let sz_i8 = self.air.emit(
                    target_ab,
                    self.i8_p2,
                    AirOp::Gep { inbounds: true, pointee: self.i8_ty, ptr: entry_i8, indices: vec![c8] },
                );
                let i64_p2 = self.air.ptr(self.i64_ty, 2);
                let sz_p = self.air.emit(target_ab, i64_p2, AirOp::Cast { op: CastOp::Bitcast, v: sz_i8 });
                let sz_u64 = self.air.emit(target_ab, self.i64_ty, AirOp::Load { ptr: sz_p, align_log2: 3, volatile: false });
                let sz_u32 = self.air.emit(target_ab, self.i32_ty, AirOp::Cast { op: CastOp::Trunc, v: sz_u64 });
                Some(MappedVal::Fields(vec![sz_u32, c0, c0, c0]))
            }
            12 => {
                if stride == 0 {
                    super::super::set_why("getdim_struct_stride0");
                    return None;
                }
                let target_ab = if self.air.const_int(idx).is_some() { self.entry_ab } else { def_ab };
                let entry_i8 = self.resolve_res_entry_i8(def_ab, idx, false)?;
                let c8 = self.air.c_i64(8);
                let sz_i8 = self.air.emit(
                    target_ab,
                    self.i8_p2,
                    AirOp::Gep { inbounds: true, pointee: self.i8_ty, ptr: entry_i8, indices: vec![c8] },
                );
                let i64_p2 = self.air.ptr(self.i64_ty, 2);
                let sz_p = self.air.emit(target_ab, i64_p2, AirOp::Cast { op: CastOp::Bitcast, v: sz_i8 });
                let sz_u64 = self.air.emit(target_ab, self.i64_ty, AirOp::Load { ptr: sz_p, align_log2: 3, volatile: false });
                let st64 = self.air.c_i64(i64::from(stride));
                let cnt64 = self.air.emit(target_ab, self.i64_ty, AirOp::Bin { op: BinOp::UDiv, a: sz_u64, b: st64, fast_math: 0 });
                let cnt32 = self.air.emit(target_ab, self.i32_ty, AirOp::Cast { op: CastOp::Trunc, v: cnt64 });
                let st32 = self.air.c_u32(stride);
                Some(MappedVal::Fields(vec![cnt32, st32, c0, c0]))
            }
            2 => {
                let tex = self.resolve_tex_ptr(h, self.tex2d_p)?;
                let null_fn = self.air.declare_fn("air.is_null_texture_2d", self.i1_ty, vec![self.tex2d_p], 4);
                let is_null = self.air.emit(ab, self.i1_ty, AirOp::Call { func: null_fn, args: vec![tex] });
                let wf = self.air.declare_fn("air.get_width_texture_2d", self.i32_ty, vec![self.tex2d_p, self.i32_ty], 4);
                let hf = self.air.declare_fn("air.get_height_texture_2d", self.i32_ty, vec![self.tex2d_p, self.i32_ty], 4);
                let mf = self.air.declare_fn("air.get_num_mip_levels_texture_2d", self.i32_ty, vec![self.tex2d_p], 4);
                let wr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: wf, args: vec![tex, mip] });
                let hr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: hf, args: vec![tex, mip] });
                let mr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: mf, args: vec![tex] });
                let w = guard_null(self, is_null, wr);
                let ht = guard_null(self, is_null, hr);
                let m = guard_null(self, is_null, mr);
                Some(MappedVal::Fields(vec![w, ht, c0, m]))
            }
            4 => {
                let tex = self.resolve_tex_ptr(h, self.tex3d_p)?;
                let null_fn = self.air.declare_fn("air.is_null_texture_3d", self.i1_ty, vec![self.tex3d_p], 4);
                let is_null = self.air.emit(ab, self.i1_ty, AirOp::Call { func: null_fn, args: vec![tex] });
                let wf = self.air.declare_fn("air.get_width_texture_3d", self.i32_ty, vec![self.tex3d_p, self.i32_ty], 4);
                let hf = self.air.declare_fn("air.get_height_texture_3d", self.i32_ty, vec![self.tex3d_p, self.i32_ty], 4);
                let df = self.air.declare_fn("air.get_depth_texture_3d", self.i32_ty, vec![self.tex3d_p, self.i32_ty], 4);
                let mf = self.air.declare_fn("air.get_num_mip_levels_texture_3d", self.i32_ty, vec![self.tex3d_p], 4);
                let wr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: wf, args: vec![tex, mip] });
                let hr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: hf, args: vec![tex, mip] });
                let dr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: df, args: vec![tex, mip] });
                let mr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: mf, args: vec![tex] });
                let w = guard_null(self, is_null, wr);
                let ht = guard_null(self, is_null, hr);
                let d = guard_null(self, is_null, dr);
                let m = guard_null(self, is_null, mr);
                Some(MappedVal::Fields(vec![w, ht, d, m]))
            }
            7 => {
                let tex = self.resolve_tex_ptr(h, self.tex2d_arr_p)?;
                let null_fn = self.air.declare_fn("air.is_null_texture_2d_array", self.i1_ty, vec![self.tex2d_arr_p], 4);
                let is_null = self.air.emit(ab, self.i1_ty, AirOp::Call { func: null_fn, args: vec![tex] });
                let wf = self.air.declare_fn("air.get_width_texture_2d_array", self.i32_ty, vec![self.tex2d_arr_p, self.i32_ty], 4);
                let hf = self.air.declare_fn("air.get_height_texture_2d_array", self.i32_ty, vec![self.tex2d_arr_p, self.i32_ty], 4);
                let af = self.air.declare_fn("air.get_array_size_texture_2d_array", self.i32_ty, vec![self.tex2d_arr_p], 4);
                let mf = self.air.declare_fn("air.get_num_mip_levels_texture_2d_array", self.i32_ty, vec![self.tex2d_arr_p], 4);
                let wr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: wf, args: vec![tex, mip] });
                let hr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: hf, args: vec![tex, mip] });
                let ar = self.air.emit(ab, self.i32_ty, AirOp::Call { func: af, args: vec![tex] });
                let mr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: mf, args: vec![tex] });
                let w = guard_null(self, is_null, wr);
                let ht = guard_null(self, is_null, hr);
                let arr = guard_null(self, is_null, ar);
                let m = guard_null(self, is_null, mr);
                Some(MappedVal::Fields(vec![w, ht, arr, m]))
            }
            5 => {
                let tex = self.resolve_tex_ptr(h, self.texcube_p)?;
                let null_fn = self.air.declare_fn("air.is_null_texture_cube", self.i1_ty, vec![self.texcube_p], 4);
                let is_null = self.air.emit(ab, self.i1_ty, AirOp::Call { func: null_fn, args: vec![tex] });
                let wf = self.air.declare_fn("air.get_width_texture_cube", self.i32_ty, vec![self.texcube_p, self.i32_ty], 4);
                let hf = self.air.declare_fn("air.get_height_texture_cube", self.i32_ty, vec![self.texcube_p, self.i32_ty], 4);
                let mf = self.air.declare_fn("air.get_num_mip_levels_texture_cube", self.i32_ty, vec![self.texcube_p], 4);
                let wr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: wf, args: vec![tex, mip] });
                let hr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: hf, args: vec![tex, mip] });
                let mr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: mf, args: vec![tex] });
                let w = guard_null(self, is_null, wr);
                let ht = guard_null(self, is_null, hr);
                let m = guard_null(self, is_null, mr);
                let c1 = self.air.c_i32(1);
                Some(MappedVal::Fields(vec![w, ht, c1, m]))
            }
            9 => {
                let tex = self.resolve_tex_ptr(h, self.texcube_arr_p)?;
                let null_fn = self.air.declare_fn("air.is_null_texture_cube_array", self.i1_ty, vec![self.texcube_arr_p], 4);
                let is_null = self.air.emit(ab, self.i1_ty, AirOp::Call { func: null_fn, args: vec![tex] });
                let wf = self.air.declare_fn("air.get_width_texture_cube_array", self.i32_ty, vec![self.texcube_arr_p, self.i32_ty], 4);
                let hf = self.air.declare_fn("air.get_height_texture_cube_array", self.i32_ty, vec![self.texcube_arr_p, self.i32_ty], 4);
                let af = self.air.declare_fn("air.get_array_size_texture_cube_array", self.i32_ty, vec![self.texcube_arr_p], 4);
                let mf = self.air.declare_fn("air.get_num_mip_levels_texture_cube_array", self.i32_ty, vec![self.texcube_arr_p], 4);
                let wr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: wf, args: vec![tex, mip] });
                let hr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: hf, args: vec![tex, mip] });
                let ar = self.air.emit(ab, self.i32_ty, AirOp::Call { func: af, args: vec![tex] });
                let mr = self.air.emit(ab, self.i32_ty, AirOp::Call { func: mf, args: vec![tex] });
                let w = guard_null(self, is_null, wr);
                let ht = guard_null(self, is_null, hr);
                let arr = guard_null(self, is_null, ar);
                let m = guard_null(self, is_null, mr);
                Some(MappedVal::Fields(vec![w, ht, arr, m]))
            }
            _ => {
                super::super::set_why(format!("tex_kind:{kind}"));
                None
            }
        }
    }

    fn mk_v4i64_lane0(&mut self, ab: usize, val: AirV) -> AirV {
        let c0 = self.air.c_i32(0);
        let z = self.air.c_zero(self.v4i64_ty);
        self.air.emit(ab, self.v4i64_ty, AirOp::InsertElement { vec: z, elt: val, idx: c0 })
    }

    fn mk_v4i32_lane0(&mut self, ab: usize, val: AirV) -> AirV {
        let c0 = self.air.c_i32(0);
        let z = self.air.c_zero(self.v4i32_ty);
        self.air.emit(ab, self.v4i32_ty, AirOp::InsertElement { vec: z, elt: val, idx: c0 })
    }

    /// Lowers non-fetch 64-bit unsigned `min`/`max` (`atom_op` 6/7) on 2D `RG32Uint` UAV
    /// textures in a fragment shader using TBDR raster order group 0 anchored by `rog_anchor`
    /// (`buffer(5)`), replacing software spinlocks on Apple GPU families 7 and 8.
    pub(super) fn lower_tex_atomic_u64_rog(
        &mut self,
        ab: &mut usize,
        h: Handle,
        atom_op: u32,
        args: &[DxV],
    ) -> Option<()> {
        let Handle::Heap { kind: 2, uav: true, .. } = h else {
            super::super::set_why("tex_atomic64_rog_not_2d_uav");
            return None;
        };
        if !self.is_undef(*args.get(5)?) {
            super::super::set_why("tex_atomic64_rog_has_c2");
            return None;
        }
        let cmp_pred = match atom_op {
            6 => 36u8, // ult
            7 => 34u8, // ugt
            _ => {
                super::super::set_why(format!("tex_atomic64_rog_op:{atom_op}"));
                return None;
            }
        };
        let rog_ptr = self.gfx.as_ref()?.arg_rog_anchor?;
        let tex = self.resolve_tex_ptr(h, self.tex2d_p)?;
        let cx = self.val_of(*args.get(3)?)?;
        let cy = self.val_of(*args.get(4)?)?;
        let cand = self.val_of(*args.get(6)?)?;
        let c0 = self.air.c_i32(0);
        let c1 = self.air.c_i32(1);
        let c3 = self.air.c_i32(3); // access::read_write
        let k32 = self.air.c_i64(32);

        // Volatile store to the ROG-tagged buffer anchors hardware per-pixel serialization
        // across overlapping primitives in the same render pass. AGX's texture L1 cache is
        // NOT flushed/invalidated by `air.atomic.fence`, so `air.fence_texture_2d` MUST be
        // emitted both before the read and after the write inside the ROG bracket.
        let tex_fence_fn = self.air.declare_fn(
            "air.fence_texture_2d",
            self.void_ty,
            vec![self.tex2d_p],
            1, // { nounwind } — side-effecting, safe in divergent branch
        );
        self.air.emit(*ab, self.void_ty, AirOp::Store { ptr: rog_ptr, val: c0, align_log2: 2, volatile: true });
        self.air.emit(*ab, self.void_ty, AirOp::Call { func: tex_fence_fn, args: vec![tex] });

        let coord = self.mk_v2i32(*ab, cx, cy);
        let rd_fn = self.air.declare_fn(
            "air.read_texture_2d.u.v4i32",
            self.read_i32_ret,
            vec![self.tex2d_p, self.v2i32_ty, self.i32_ty, self.i32_ty],
            4,
        );
        let res = self.air.emit(*ab, self.read_i32_ret, AirOp::Call { func: rd_fn, args: vec![tex, coord, c0, c3] });
        let vec = self.air.emit(*ab, self.v4i32_ty, AirOp::ExtractValue { agg: res, idx: 0 });
        let old_lo = self.air.emit(*ab, self.i32_ty, AirOp::ExtractElement { vec, idx: c0 });
        let old_hi = self.air.emit(*ab, self.i32_ty, AirOp::ExtractElement { vec, idx: c1 });
        let lo64 = self.air.emit(*ab, self.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: old_lo });
        let hi64 = self.air.emit(*ab, self.i64_ty, AirOp::Cast { op: CastOp::ZExt, v: old_hi });
        let hi_sh = self.air.emit(*ab, self.i64_ty, AirOp::Bin { op: BinOp::Shl, a: hi64, b: k32, fast_math: 0 });
        let prev = self.air.emit(*ab, self.i64_ty, AirOp::Bin { op: BinOp::Or, a: lo64, b: hi_sh, fast_math: 0 });
        let take = self.air.emit(*ab, self.i1_ty, AirOp::Cmp { pred: cmp_pred, a: cand, b: prev });

        let wr_ab = self.air.add_block_after(*ab);
        let cont_ab = self.air.add_block_after(wr_ab);
        self.air.terminate(*ab, super::AirTerm::CondBr(take, wr_ab, cont_ab));

        let cand_lo = self.air.emit(wr_ab, self.i32_ty, AirOp::Cast { op: CastOp::Trunc, v: cand });
        let cand_hi64 = self.air.emit(wr_ab, self.i64_ty, AirOp::Bin { op: BinOp::LShr, a: cand, b: k32, fast_math: 0 });
        let cand_hi = self.air.emit(wr_ab, self.i32_ty, AirOp::Cast { op: CastOp::Trunc, v: cand_hi64 });
        let z4 = self.air.c_zero(self.v4i32_ty);
        let v_lo = self.air.emit(wr_ab, self.v4i32_ty, AirOp::InsertElement { vec: z4, elt: cand_lo, idx: c0 });
        let v_out = self.air.emit(wr_ab, self.v4i32_ty, AirOp::InsertElement { vec: v_lo, elt: cand_hi, idx: c1 });
        let wr_fn = self.air.declare_fn(
            "air.write_texture_2d.u.v4i32",
            self.void_ty,
            vec![self.tex2d_p, self.v2i32_ty, self.v4i32_ty, self.i32_ty, self.i32_ty],
            6,
        );
        self.air.emit(wr_ab, self.void_ty, AirOp::Call { func: wr_fn, args: vec![tex, coord, v_out, c0, c3] });
        self.air.emit(wr_ab, self.void_ty, AirOp::Call { func: tex_fence_fn, args: vec![tex] });
        self.air.terminate(wr_ab, super::AirTerm::Br(cont_ab));

        // Trailing volatile store keeps the ROG critical section open through the write & fence.
        self.air.emit(cont_ab, self.void_ty, AirOp::Store { ptr: rog_ptr, val: c0, align_log2: 2, volatile: true });

        *ab = cont_ab;
        Some(())
    }

    /// Lowers non-fetch 64-bit unsigned `min`/`max` (`atom_op` 6/7) on 2D, 2D-array,
    /// and 3D `RG32Uint` UAV textures to native AIR 2.7 `air.atomic_{min,max}_explicit_texture_*.u.v4i64`.
    pub(super) fn lower_tex_atomic_u64(
        &mut self,
        ab: usize,
        h: Handle,
        atom_op: u32,
        args: &[DxV],
    ) -> Option<()> {
        let Handle::Heap { kind, uav: true, .. } = h else {
            super::super::set_why("tex_atomic64_not_uav_heap");
            return None;
        };
        let op_str = match atom_op {
            6 => "min",
            7 => "max",
            _ => {
                super::super::set_why(format!("tex_atomic64_op:{atom_op}"));
                return None;
            }
        };
        let val = self.val_of(*args.get(6)?)?;
        let data = self.mk_v4i64_lane0(ab, val);
        let c0 = self.air.c_i32(0);
        let c3 = self.air.c_i32(3); // access::read_write
        match kind {
            1 => {
                let tex = self.resolve_tex_ptr(h, self.tex2d_p)?;
                let cx = self.val_of(*args.get(3)?)?;
                let coord = self.mk_v2i32(ab, cx, c0);
                let name = format!("air.atomic_{op_str}_explicit_texture_2d.u.v4i64");
                let fn_id = self.air.declare_fn(
                    &name,
                    self.void_ty,
                    vec![self.tex2d_p, self.v2i32_ty, self.v4i64_ty, self.i32_ty, self.i32_ty],
                    6,
                );
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, data, c0, c3] });
                Some(())
            }
            6 => {
                let tex = self.resolve_tex_ptr(h, self.tex2d_arr_p)?;
                let cx = self.val_of(*args.get(3)?)?;
                let slice = self.val_of(*args.get(4)?)?;
                let coord = self.mk_v2i32(ab, cx, c0);
                let name = format!("air.atomic_{op_str}_explicit_texture_2d_array.u.v4i64");
                let fn_id = self.air.declare_fn(
                    &name,
                    self.void_ty,
                    vec![self.tex2d_arr_p, self.v2i32_ty, self.i32_ty, self.v4i64_ty, self.i32_ty, self.i32_ty],
                    6,
                );
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, slice, data, c0, c3] });
                Some(())
            }
            2 => {
                if !self.is_undef(*args.get(5)?) {
                    super::super::set_why("tex_atomic64_2d_has_c2");
                    return None;
                }
                let tex = self.resolve_tex_ptr(h, self.tex2d_p)?;
                let cx = self.val_of(*args.get(3)?)?;
                let cy = self.val_of(*args.get(4)?)?;
                let coord = self.mk_v2i32(ab, cx, cy);
                let name = format!("air.atomic_{op_str}_explicit_texture_2d.u.v4i64");
                let fn_id = self.air.declare_fn(
                    &name,
                    self.void_ty,
                    vec![self.tex2d_p, self.v2i32_ty, self.v4i64_ty, self.i32_ty, self.i32_ty],
                    6,
                );
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, data, c0, c3] });
                Some(())
            }
            7 => {
                let tex = self.resolve_tex_ptr(h, self.tex2d_arr_p)?;
                let cx = self.val_of(*args.get(3)?)?;
                let cy = self.val_of(*args.get(4)?)?;
                let slice = self.val_of(*args.get(5)?)?;
                let coord = self.mk_v2i32(ab, cx, cy);
                let name = format!("air.atomic_{op_str}_explicit_texture_2d_array.u.v4i64");
                let fn_id = self.air.declare_fn(
                    &name,
                    self.void_ty,
                    vec![self.tex2d_arr_p, self.v2i32_ty, self.i32_ty, self.v4i64_ty, self.i32_ty, self.i32_ty],
                    6,
                );
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, slice, data, c0, c3] });
                Some(())
            }
            4 => {
                let tex = self.resolve_tex_ptr(h, self.tex3d_p)?;
                let cx = self.val_of(*args.get(3)?)?;
                let cy = self.val_of(*args.get(4)?)?;
                let cz = self.val_of(*args.get(5)?)?;
                let coord = self.mk_v3i32(ab, cx, cy, cz);
                let name = format!("air.atomic_{op_str}_explicit_texture_3d.u.v4i64");
                let fn_id = self.air.declare_fn(
                    &name,
                    self.void_ty,
                    vec![self.tex3d_p, self.v3i32_ty, self.v4i64_ty, self.i32_ty, self.i32_ty],
                    6,
                );
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, data, c0, c3] });
                Some(())
            }
            _ => {
                super::super::set_why(format!("tex_kind:{kind}"));
                None
            }
        }
    }

    /// Lowers 32-bit `dx.op.atomicBinOp.i32` (78) on 2D, 2D-array, 3D, and typed-buffer UAVs
    /// to native AIR 2.7 `air.atomic_fetch_*` / `air.atomic_exchange_*`.
    pub(super) fn lower_tex_atomic_binop_i32(
        &mut self,
        ab: usize,
        h: Handle,
        args: &[DxV],
    ) -> Option<MappedVal> {
        let Handle::Heap { kind, uav: true, .. } = h else { return None };
        let atom_op = self.const_u32(*args.get(2)?)?;
        let (op_name, sgn) = match atom_op {
            0 => ("atomic_fetch_add", "u"),
            1 => ("atomic_fetch_and", "u"),
            2 => ("atomic_fetch_or", "u"),
            3 => ("atomic_fetch_xor", "u"),
            4 => ("atomic_fetch_min", "s"),
            5 => ("atomic_fetch_max", "s"),
            6 => ("atomic_fetch_min", "u"),
            7 => ("atomic_fetch_max", "u"),
            8 => ("atomic_exchange", "u"),
            _ => return None,
        };
        let val = self.val_of(*args.get(6)?)?;
        let data = self.mk_v4i32_lane0(ab, val);
        let c0 = self.air.c_i32(0);
        let c3 = self.air.c_i32(3); // access::read_write
        let res = match kind {
            1 => {
                let tex = self.resolve_tex_ptr(h, self.tex2d_p)?;
                let cx = self.val_of(*args.get(3)?)?;
                let coord = self.mk_v2i32(ab, cx, c0);
                let name = format!("air.{op_name}_explicit_texture_2d.{sgn}.v4i32");
                let fn_id = self.air.declare_fn(
                    &name,
                    self.v4i32_ty,
                    vec![self.tex2d_p, self.v2i32_ty, self.v4i32_ty, self.i32_ty, self.i32_ty],
                    6,
                );
                self.air.emit(ab, self.v4i32_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, data, c0, c3] })
            }
            6 => {
                let tex = self.resolve_tex_ptr(h, self.tex2d_arr_p)?;
                let cx = self.val_of(*args.get(3)?)?;
                let slice = self.val_of(*args.get(4)?)?;
                let coord = self.mk_v2i32(ab, cx, c0);
                let name = format!("air.{op_name}_explicit_texture_2d_array.{sgn}.v4i32");
                let fn_id = self.air.declare_fn(
                    &name,
                    self.v4i32_ty,
                    vec![self.tex2d_arr_p, self.v2i32_ty, self.i32_ty, self.v4i32_ty, self.i32_ty, self.i32_ty],
                    6,
                );
                self.air.emit(ab, self.v4i32_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, slice, data, c0, c3] })
            }
            2 => {
                if !self.is_undef(*args.get(5)?) {
                    super::super::set_why("tex_atomic32_2d_has_c2");
                    return None;
                }
                let tex = self.resolve_tex_ptr(h, self.tex2d_p)?;
                let cx = self.val_of(*args.get(3)?)?;
                let cy = self.val_of(*args.get(4)?)?;
                let coord = self.mk_v2i32(ab, cx, cy);
                let name = format!("air.{op_name}_explicit_texture_2d.{sgn}.v4i32");
                let fn_id = self.air.declare_fn(
                    &name,
                    self.v4i32_ty,
                    vec![self.tex2d_p, self.v2i32_ty, self.v4i32_ty, self.i32_ty, self.i32_ty],
                    6,
                );
                self.air.emit(ab, self.v4i32_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, data, c0, c3] })
            }
            7 => {
                let tex = self.resolve_tex_ptr(h, self.tex2d_arr_p)?;
                let cx = self.val_of(*args.get(3)?)?;
                let cy = self.val_of(*args.get(4)?)?;
                let slice = self.val_of(*args.get(5)?)?;
                let coord = self.mk_v2i32(ab, cx, cy);
                let name = format!("air.{op_name}_explicit_texture_2d_array.{sgn}.v4i32");
                let fn_id = self.air.declare_fn(
                    &name,
                    self.v4i32_ty,
                    vec![self.tex2d_arr_p, self.v2i32_ty, self.i32_ty, self.v4i32_ty, self.i32_ty, self.i32_ty],
                    6,
                );
                self.air.emit(ab, self.v4i32_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, slice, data, c0, c3] })
            }
            4 => {
                let tex = self.resolve_tex_ptr(h, self.tex3d_p)?;
                let cx = self.val_of(*args.get(3)?)?;
                let cy = self.val_of(*args.get(4)?)?;
                let cz = self.val_of(*args.get(5)?)?;
                let coord = self.mk_v3i32(ab, cx, cy, cz);
                let name = format!("air.{op_name}_explicit_texture_3d.{sgn}.v4i32");
                let fn_id = self.air.declare_fn(
                    &name,
                    self.v4i32_ty,
                    vec![self.tex3d_p, self.v3i32_ty, self.v4i32_ty, self.i32_ty, self.i32_ty],
                    6,
                );
                self.air.emit(ab, self.v4i32_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, data, c0, c3] })
            }
            10 => {
                if !self.is_undef(*args.get(4)?) || !self.is_undef(*args.get(5)?) {
                    return None;
                }
                let tbuf = self.resolve_tex_ptr(h, self.tbuf_p)?;
                let coord = self.val_of(*args.get(3)?)?;
                let name = format!("air.{op_name}_explicit_texture_buffer_1d.{sgn}.v4i32");
                let fn_id = self.air.declare_fn(
                    &name,
                    self.v4i32_ty,
                    vec![self.tbuf_p, self.i32_ty, self.v4i32_ty, self.i32_ty, self.i32_ty],
                    6,
                );
                self.air.emit(ab, self.v4i32_ty, AirOp::Call { func: fn_id, args: vec![tbuf, coord, data, c0, c3] })
            }
            _ => return None,
        };
        let old = self.air.emit(ab, self.i32_ty, AirOp::ExtractElement { vec: res, idx: c0 });
        Some(MappedVal::Val(old))
    }

    /// Lowers 32-bit `dx.op.atomicCompareExchange.i32` (79) on 2D, 2D-array, 3D, and typed-buffer UAVs
    /// to native AIR 2.7 `air.atomic_compare_exchange_weak_explicit_texture_*.u.v4i32`.
    pub(super) fn lower_tex_atomic_cas_i32(
        &mut self,
        ab: usize,
        h: Handle,
        args: &[DxV],
    ) -> Option<MappedVal> {
        let Handle::Heap { kind, uav: true, .. } = h else { return None };
        let cmp_v = self.val_of(*args.get(5)?)?;
        let new_v = self.val_of(*args.get(6)?)?;
        let cmp_vec = self.mk_v4i32_lane0(ab, cmp_v);
        let new_vec = self.mk_v4i32_lane0(ab, new_v);
        let c0 = self.air.c_i32(0);
        let c1 = self.air.c_i32(1);
        let c3 = self.air.c_i32(3); // access::read_write
        let slot = self.air.emit_front(
            self.entry_ab,
            self.v4i32_p0,
            AirOp::Alloca { value_ty: self.v4i32_ty, size_ty: self.i32_ty, size: c1, align_log2: 4 },
        );
        self.air.emit(ab, self.void_ty, AirOp::Store { ptr: slot, val: cmp_vec, align_log2: 4, volatile: false });
        match kind {
            1 => {
                let tex = self.resolve_tex_ptr(h, self.tex2d_p)?;
                let cx = self.val_of(*args.get(2)?)?;
                let coord = self.mk_v2i32(ab, cx, c0);
                let fn_id = self.air.declare_fn(
                    "air.atomic_compare_exchange_weak_explicit_texture_2d.u.v4i32",
                    self.i1_ty,
                    vec![self.tex2d_p, self.v2i32_ty, self.v4i32_p0, self.v4i32_ty, self.i32_ty, self.i32_ty, self.i32_ty],
                    6,
                );
                let _ = self.air.emit(ab, self.i1_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, slot, new_vec, c0, c0, c3] });
            }
            6 => {
                let tex = self.resolve_tex_ptr(h, self.tex2d_arr_p)?;
                let cx = self.val_of(*args.get(2)?)?;
                let slice = self.val_of(*args.get(3)?)?;
                let coord = self.mk_v2i32(ab, cx, c0);
                let fn_id = self.air.declare_fn(
                    "air.atomic_compare_exchange_weak_explicit_texture_2d_array.u.v4i32",
                    self.i1_ty,
                    vec![self.tex2d_arr_p, self.v2i32_ty, self.i32_ty, self.v4i32_p0, self.v4i32_ty, self.i32_ty, self.i32_ty, self.i32_ty],
                    6,
                );
                let _ = self.air.emit(ab, self.i1_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, slice, slot, new_vec, c0, c0, c3] });
            }
            2 => {
                if !self.is_undef(*args.get(4)?) {
                    super::super::set_why("tex_cas32_2d_has_c2");
                    return None;
                }
                let tex = self.resolve_tex_ptr(h, self.tex2d_p)?;
                let cx = self.val_of(*args.get(2)?)?;
                let cy = self.val_of(*args.get(3)?)?;
                let coord = self.mk_v2i32(ab, cx, cy);
                let fn_id = self.air.declare_fn(
                    "air.atomic_compare_exchange_weak_explicit_texture_2d.u.v4i32",
                    self.i1_ty,
                    vec![self.tex2d_p, self.v2i32_ty, self.v4i32_p0, self.v4i32_ty, self.i32_ty, self.i32_ty, self.i32_ty],
                    6,
                );
                let _ = self.air.emit(ab, self.i1_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, slot, new_vec, c0, c0, c3] });
            }
            7 => {
                let tex = self.resolve_tex_ptr(h, self.tex2d_arr_p)?;
                let cx = self.val_of(*args.get(2)?)?;
                let cy = self.val_of(*args.get(3)?)?;
                let slice = self.val_of(*args.get(4)?)?;
                let coord = self.mk_v2i32(ab, cx, cy);
                let fn_id = self.air.declare_fn(
                    "air.atomic_compare_exchange_weak_explicit_texture_2d_array.u.v4i32",
                    self.i1_ty,
                    vec![self.tex2d_arr_p, self.v2i32_ty, self.i32_ty, self.v4i32_p0, self.v4i32_ty, self.i32_ty, self.i32_ty, self.i32_ty],
                    6,
                );
                let _ = self.air.emit(ab, self.i1_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, slice, slot, new_vec, c0, c0, c3] });
            }
            4 => {
                let tex = self.resolve_tex_ptr(h, self.tex3d_p)?;
                let cx = self.val_of(*args.get(2)?)?;
                let cy = self.val_of(*args.get(3)?)?;
                let cz = self.val_of(*args.get(4)?)?;
                let coord = self.mk_v3i32(ab, cx, cy, cz);
                let fn_id = self.air.declare_fn(
                    "air.atomic_compare_exchange_weak_explicit_texture_3d.u.v4i32",
                    self.i1_ty,
                    vec![self.tex3d_p, self.v3i32_ty, self.v4i32_p0, self.v4i32_ty, self.i32_ty, self.i32_ty, self.i32_ty],
                    6,
                );
                let _ = self.air.emit(ab, self.i1_ty, AirOp::Call { func: fn_id, args: vec![tex, coord, slot, new_vec, c0, c0, c3] });
            }
            10 => {
                if !self.is_undef(*args.get(3)?) || !self.is_undef(*args.get(4)?) {
                    return None;
                }
                let tbuf = self.resolve_tex_ptr(h, self.tbuf_p)?;
                let coord = self.val_of(*args.get(2)?)?;
                let fn_id = self.air.declare_fn(
                    "air.atomic_compare_exchange_weak_explicit_texture_buffer_1d.u.v4i32",
                    self.i1_ty,
                    vec![self.tbuf_p, self.i32_ty, self.v4i32_p0, self.v4i32_ty, self.i32_ty, self.i32_ty, self.i32_ty],
                    6,
                );
                let _ = self.air.emit(ab, self.i1_ty, AirOp::Call { func: fn_id, args: vec![tbuf, coord, slot, new_vec, c0, c0, c3] });
            }
            _ => return None,
        }
        let loaded = self.air.emit(ab, self.v4i32_ty, AirOp::Load { ptr: slot, align_log2: 4, volatile: false });
        let old = self.air.emit(ab, self.i32_ty, AirOp::ExtractElement { vec: loaded, idx: c0 });
        Some(MappedVal::Val(old))
    }
}
