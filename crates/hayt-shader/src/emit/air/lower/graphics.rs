//! Graphics stage lowering (Vertex, Fragment, Mesh) for direct AIR 2.7.
//!
//! Reuses the entire shared instruction lowering pipeline (`LowerCtx` in
//! `mod.rs`, `tex.rs`, `wave.rs`, `rt.rs`) and adds stage-specific inputs,
//! outputs, `discard_fragment`, quad-shuffle screen-space derivatives, and
//! `addrspace(7)` mesh emission intrinsics.

use std::collections::HashMap;

use super::super::bitcode::{AirModule, BinOp, CastOp, Op as AirOp, Ty as AirTy, V as AirV};
use super::super::metallib::StageKind;
use super::{LowerCtx, MappedVal, StageUsage};
use crate::emit::bitcode::{Module as DxModule, Op as DxOp, V as DxV};
use crate::emit::container::SigElement;
use crate::emit::shader::Mesh;

/// Stage-specific input/output descriptors for `lower_graphics_module`.
pub(crate) struct GfxSpec<'a> {
    pub stage: StageKind,
    pub inputs: &'a [SigElement],
    pub outputs: &'a [SigElement],
    pub prims: &'a [SigElement],
    pub mesh: Option<Mesh>,
    pub threads: Option<[u32; 3]>,
    pub early_depth: bool,
    pub dual_source: bool,
    pub hair_order: bool,
}

/// Active graphics lowering state held on `LowerCtx` during VS/PS/MS lowering.
pub(super) struct GfxState {
    pub stage: StageKind,
    /// Map from DXIL `input_sig_id` -> `(SigElement metadata, AIR arg value or vec)`.
    pub inputs: HashMap<u32, GfxInput>,
    /// Map from DXIL `output_sig_id` -> output descriptor + entry-block `alloca` slot per component.
    pub outputs: HashMap<u32, GfxOutput>,
    /// Ordered output signature slots matching `%ret_main_ty` fields (VS/PS only).
    pub ret_order: Vec<u32>,
    pub ret_ty: Option<AirTy>,
    /// Fragment `air.thread_index_in_quadgroup` (`i16`) or Mesh `i16`.
    pub arg_quad: Option<AirV>,
    /// Mesh `ptr addrspace(7) %struct._mesh_t`.
    pub arg_mesh_out: Option<AirV>,
    /// Mesh vertex attribute index per output `sig_id` (`None` = `SV_Position`).
    pub mesh_attr_idx: HashMap<u32, Option<u32>>,
    /// Accumulated per-`(sig_id, vidx)` scalar writes for mesh `storeVertexOutput`,
    /// recording the originating DXIL basic block so linear mid-block splits
    /// (e.g. heap buffer bounds checks) do not trigger false cross-block rejects.
    pub mesh_pending: HashMap<(u32, AirV), (usize, Vec<Option<AirV>>)>,
    /// Optional `air.thread_index_in_simdgroup` argument index when `waveGetLaneIndex` is live.
    pub lane_arg_idx: Option<u32>,
    /// Dynamic system/AB argument indices (only live arguments are emitted).
    pub arg_base_vertex: Option<AirV>,
    pub arg_base_instance: Option<AirV>,
    pub top_ab_idx: Option<u32>,
    pub res_heap_idx: Option<u32>,
    pub smp_heap_idx: Option<u32>,
    pub rog_anchor_idx: Option<u32>,
    pub arg_rog_anchor: Option<AirV>,
    pub vid_idx: Option<u32>,
    pub iid_idx: Option<u32>,
    pub bv_idx: Option<u32>,
    pub bi_idx: Option<u32>,
    pub quad_idx: Option<u32>,
    pub tg_id_idx: Option<u32>,
    pub tid_in_tg_idx: Option<u32>,
    pub lid_idx: Option<u32>,
    pub gid_idx: Option<u32>,
    pub mesh_out_idx: Option<u32>,
    /// Clip-distance outputs `(sig_id, cols)` packed into trailing `[N x float]` on VS.
    pub clip_outputs: Vec<(u32, u8)>,
    pub clip_total: u32,
    /// Reflection JSON tail (e.g. `,"vertex_inputs":[...]`).
    pub extra_json: String,
    pub out_elems: Vec<GfxOutMeta>,
    pub in_elems: Vec<GfxInMeta>,
    pub max_threads: u32,
    pub mesh_max_v: u32,
    pub mesh_max_p: u32,
    pub dual_source: bool,
}

#[derive(Clone)]
pub(super) struct GfxInput {
    pub arg: AirV,
    pub sys_kind: u8,
    pub cols: u8,
    pub is_scalar: bool,
    pub comp_ty: AirTy,
    pub is_i1: bool,
}

#[derive(Clone)]
pub(super) struct GfxOutput {
    pub cols: u8,
    pub is_pos: bool,
    pub comp_ty: AirTy,
    pub slot_ptrs: Vec<AirV>,
    pub is_int: bool,
    /// Base clip-plane index on Mesh `SV_ClipDistance` outputs (`air.set_clip_distance_mesh`).
    pub clip_base: Option<u32>,
}

#[derive(Clone)]
pub(super) struct GfxInMeta {
    pub arg_idx: u32,
    pub kind: u8,
    pub interp: u8,
    pub semantic: String,
    pub type_name: String,
    pub loc_idx: u32,
}

#[derive(Clone)]
pub(super) struct GfxOutMeta {
    pub kind: u8,
    pub index: u32,
    pub semantic: String,
    pub type_name: String,
    pub mesh_attr: Option<u32>,
}

fn sem_name(el: &SigElement) -> String {
    format!("{}{}", el.name.to_ascii_lowercase(), el.index)
}

fn type_name_for(comp: u8, cols: u8, half: bool) -> Option<&'static str> {
    let base = match comp {
        9 if half => match cols {
            1 => "half",
            2 => "half2",
            3 => "half3",
            4 => "half4",
            _ => {
                super::super::set_why(format!("gfx_cols_h:{comp}x{cols}"));
                return None;
            }
        },
        9 => match cols {
            1 => "float",
            2 => "float2",
            3 => "float3",
            4 => "float4",
            _ => {
                super::super::set_why(format!("gfx_cols:{comp}x{cols}"));
                return None;
            }
        },
        4 => match cols {
            1 => "int",
            2 => "int2",
            3 => "int3",
            4 => "int4",
            _ => {
                super::super::set_why(format!("gfx_cols:{comp}x{cols}"));
                return None;
            }
        },
        5 => match cols {
            1 => "uint",
            2 => "uint2",
            3 => "uint3",
            4 => "uint4",
            _ => {
                super::super::set_why(format!("gfx_cols:{comp}x{cols}"));
                return None;
            }
        },
        1 if cols == 1 => "bool",
        _ => {
            super::super::set_why(format!("gfx_comp:{comp}x{cols}"));
            return None;
        }
    };
    Some(base)
}

fn air_comp_ty(air: &mut AirModule, comp: u8, half: bool) -> Option<(AirTy, bool, bool)> {
    match comp {
        9 if half => Some((air.half(), false, false)),
        9 => Some((air.f32(), false, false)),
        4 | 5 => Some((air.i32(), true, false)),
        1 => Some((air.i1(), true, true)),
        _ => {
            super::super::set_why(format!("gfx_air_comp:{comp}"));
            None
        }
    }
}

fn air_vec_ty(air: &mut AirModule, comp_ty: AirTy, cols: u8) -> Option<(AirTy, bool)> {
    match cols {
        1 => Some((comp_ty, true)),
        2..=4 => Some((air.vec(u32::from(cols), comp_ty), false)),
        _ => {
            super::super::set_why(format!("gfx_vec_cols:{cols}"));
            None
        }
    }
}

/// Validates and initializes the graphics function signature + `GfxState`.
/// Only live system and argument-buffer parameters are included.
/// Returns `(params, ret_ty_opt, state, ...)` or `None` on unsupported signatures/ops.
#[allow(clippy::type_complexity)]
pub(super) fn init_graphics(
    air: &mut AirModule,
    dx: &DxModule,
    spec: &GfxSpec<'_>,
    usage: &StageUsage,
    top_ab_p: AirTy,
    res_heap_p: AirTy,
    smp_heap_p: AirTy,
) -> Option<(Vec<AirTy>, Option<AirTy>, GfxState, Option<AirV>, Option<AirV>, Option<AirV>, Option<AirV>, Option<AirV>, Option<AirV>, Option<AirV>, Option<AirV>)> {
    // Reject unsupported DXIL graphics features conservatively.
    if !spec.prims.is_empty() {
        let mut parts: Vec<String> = spec.prims.iter().map(|p| format!("{}:k{}:c{}x{}", p.name.to_ascii_lowercase(), p.kind, p.comp, p.cols)).collect();
        parts.sort();
        super::super::set_why(format!("mesh_prims:{}", parts.join(",")));
        return None;
    }
    let dx_blocks = dx.air_blocks();
    let dx_insts = dx.air_insts();
    let dx_funcs = dx.air_funcs();
    for blk in dx_blocks {
        for &ii in &blk.body {
            if let DxOp::Call(fi, _) = &dx_insts[ii as usize].op {
                match dx_funcs[*fi as usize].name.as_str() {
                    "dx.op.storePrimitiveOutput"
                    | "dx.op.sampleIndex"
                    | "dx.op.coverage"
                    | "dx.op.innerCoverage"
                    | "dx.op.loadInput.i16"
                    | "dx.op.storeOutput.i16"
                    | "dx.op.evalSnapped"
                    | "dx.op.evalSampleIndex"
                    | "dx.op.evalCentroid" => {
                        super::super::set_why(format!("gfx_reject_op:{}", dx_funcs[*fi as usize].name));
                        return None;
                    }
                    _ => {}
                }
            }
        }
    }

    let i16_ty = air.i16();
    let i32_ty = air.i32();
    let v3i32_ty = air.vec(3, i32_ty);

    let mut params = Vec::new();
    let mut in_elems = Vec::new();
    let mut out_elems = Vec::new();
    let mut inputs = HashMap::new();
    let mut mesh_attr_idx = HashMap::new();
    let mut extra_json = String::new();

    let mut push_param = |ty: AirTy| -> (u32, AirV) {
        let i = params.len() as u32;
        params.push(ty);
        (i, AirV::Arg(i))
    };

    let (mut arg_lid, mut arg_tg_id, mut arg_gid, mut arg_tid_in_tg, mut arg_quad) = (None, None, None, None, None);
    let (mut arg_top_ab, mut arg_res_heap, mut arg_smp_heap) = (None, None, None);
    let (mut arg_base_vertex, mut arg_base_instance) = (None, None);
    let (mut top_ab_idx, mut res_heap_idx, mut smp_heap_idx, mut rog_anchor_idx) = (None, None, None, None);
    let mut arg_rog_anchor = None;
    let (mut vid_idx, mut iid_idx, mut bv_idx, mut bi_idx, mut quad_idx) = (None, None, None, None, None);
    let (mut tg_id_idx, mut tid_in_tg_idx, mut lid_idx, mut gid_idx, mut mesh_out_idx) = (None, None, None, None, None);
    let mut arg_mesh_out = None;
    let mut max_threads = 1u32;
    let mut mesh_max_v = 0u32;
    let mut mesh_max_p = 0u32;

    match spec.stage {
        StageKind::Vertex => {
            let need_vid = spec.inputs.iter().any(|e| e.kind == 1);
            let need_iid = spec.inputs.iter().any(|e| e.kind == 2);
            let mut arg_vid = None;
            let mut arg_iid = None;
            if need_vid {
                let (i, v) = push_param(i32_ty);
                vid_idx = Some(i);
                arg_vid = Some(v);
                let (bi, bv) = push_param(i32_ty);
                bv_idx = Some(bi);
                arg_base_vertex = Some(bv);
            }
            if need_iid {
                let (i, v) = push_param(i32_ty);
                iid_idx = Some(i);
                arg_iid = Some(v);
                let (bi, bv) = push_param(i32_ty);
                bi_idx = Some(bi);
                arg_base_instance = Some(bv);
            }
            if usage.top_ab {
                let (i, v) = push_param(top_ab_p);
                top_ab_idx = Some(i);
                arg_top_ab = Some(v);
            }
            if usage.res_heap {
                let (i, v) = push_param(res_heap_p);
                res_heap_idx = Some(i);
                arg_res_heap = Some(v);
            }
            if usage.smp_heap {
                let (i, v) = push_param(smp_heap_p);
                smp_heap_idx = Some(i);
                arg_smp_heap = Some(v);
            }

            let mut v_idx = 0u32;
            let mut vjson = Vec::new();
            for (sig_id, el) in spec.inputs.iter().enumerate() {
                match el.kind {
                    1 => {
                        // SV_VertexID (subtract arg_base_vertex at loadInput)
                        inputs.insert(
                            sig_id as u32,
                            GfxInput { arg: arg_vid?, sys_kind: 1, cols: 1, is_scalar: true, comp_ty: i32_ty, is_i1: false },
                        );
                    }
                    2 => {
                        // SV_InstanceID (subtract arg_base_instance at loadInput)
                        inputs.insert(
                            sig_id as u32,
                            GfxInput { arg: arg_iid?, sys_kind: 2, cols: 1, is_scalar: true, comp_ty: i32_ty, is_i1: false },
                        );
                    }
                    0 => {
                        let (cty, vty, is_scalar, is_i1, tname) = if el.kind == 13 {
                            let b = air.i1();
                            (b, b, true, true, "bool")
                        } else {
                            let (cty, _, is_i1) = air_comp_ty(air, el.comp, el.half)?;
                            let (vty, is_scalar) = air_vec_ty(air, cty, el.cols)?;
                            let tname = type_name_for(el.comp, el.cols, el.half)?;
                            (cty, vty, is_scalar, is_i1, tname)
                        };
                        let (arg_i, arg_v) = push_param(vty);
                        let sname = sem_name(el);
                        vjson.push(format!("{{\"index\":{v_idx},\"name\":\"{sname}\"}}"));
                        in_elems.push(GfxInMeta {
                            arg_idx: arg_i,
                            kind: 0,
                            interp: 0,
                            semantic: sname,
                            type_name: tname.to_owned(),
                            loc_idx: 11 + v_idx,
                        });
                        inputs.insert(
                            sig_id as u32,
                            GfxInput { arg: arg_v, sys_kind: 0, cols: el.cols, is_scalar, comp_ty: cty, is_i1 },
                        );
                        v_idx += 1;
                    }
                    _ => {
                        super::super::set_why(format!("vs_in_kind:{}:comp={}:cols={}", el.kind, el.comp, el.cols));
                        return None;
                    }
                }
            }
            if !vjson.is_empty() {
                extra_json = format!(",\"vertex_inputs\":[{}]", vjson.join(","));
            }
        }
        StageKind::Fragment => {
            if usage.quad {
                let (i, v) = push_param(i16_ty);
                quad_idx = Some(i);
                arg_quad = Some(v);
            }
            if usage.top_ab {
                let (i, v) = push_param(top_ab_p);
                top_ab_idx = Some(i);
                arg_top_ab = Some(v);
            }
            if usage.res_heap {
                let (i, v) = push_param(res_heap_p);
                res_heap_idx = Some(i);
                arg_res_heap = Some(v);
            }
            if usage.smp_heap {
                let (i, v) = push_param(smp_heap_p);
                smp_heap_idx = Some(i);
                arg_smp_heap = Some(v);
            }
            if usage.rog_anchor {
                let i32_p1 = air.ptr(i32_ty, 1);
                let (i, v) = push_param(i32_p1);
                rog_anchor_idx = Some(i);
                arg_rog_anchor = Some(v);
            }

            for (sig_id, el) in spec.inputs.iter().enumerate() {
                match el.kind {
                    3 | 0 | 6 | 7 | 13 | 28 => {
                        if el.kind == 28 && (el.comp != 9 || el.cols != 3) {
                            super::super::set_why(format!("ps_bary:comp={}:cols={}", el.comp, el.cols));
                            return None;
                        }
                        let (cty, vty, is_scalar, is_i1, tname) = if el.kind == 13 {
                            let b = air.i1();
                            (b, b, true, true, "bool")
                        } else {
                            let (cty, _, is_i1) = air_comp_ty(air, el.comp, el.half)?;
                            let (vty, is_scalar) = air_vec_ty(air, cty, el.cols)?;
                            let tname = type_name_for(el.comp, el.cols, el.half)?;
                            (cty, vty, is_scalar, is_i1, tname)
                        };
                        let (arg_i, arg_v) = push_param(vty);
                        in_elems.push(GfxInMeta {
                            arg_idx: arg_i,
                            kind: el.kind,
                            interp: el.interp,
                            semantic: sem_name(el),
                            type_name: tname.to_owned(),
                            loc_idx: 0,
                        });
                        inputs.insert(
                            sig_id as u32,
                            GfxInput { arg: arg_v, sys_kind: el.kind, cols: el.cols, is_scalar, comp_ty: cty, is_i1 },
                        );
                    }
                    _ => {
                        super::super::set_why(format!("vs_in_kind:{}:comp={}:cols={}", el.kind, el.comp, el.cols));
                        return None;
                    }
                }
            }
        }
        StageKind::Mesh => {
            let mesh = spec.mesh?;
            if mesh.topology != 2 {
                // Only triangle mesh topology supported directly.
                super::super::set_why(format!("mesh_topo:{}", mesh.topology));
                return None;
            }
            let tg = spec.threads?;
            max_threads = tg[0].checked_mul(tg[1])?.checked_mul(tg[2])?;
            if max_threads == 0 || max_threads > 1024 || mesh.max_vertices == 0 || mesh.max_primitives == 0 {
                super::super::set_why(format!("mesh_dims:t={max_threads}:v={}:p={}", mesh.max_vertices, mesh.max_primitives));
                return None;
            }
            mesh_max_v = mesh.max_vertices;
            mesh_max_p = mesh.max_primitives;
            let mesh_s = air.opaque("struct._mesh_t");
            let mesh_p7 = air.ptr(mesh_s, 7);
            if usage.tg_id {
                let (i, v) = push_param(v3i32_ty);
                tg_id_idx = Some(i);
                arg_tg_id = Some(v);
            }
            if usage.tid_in_tg {
                let (i, v) = push_param(i32_ty);
                tid_in_tg_idx = Some(i);
                arg_tid_in_tg = Some(v);
            }
            if usage.lid {
                let (i, v) = push_param(v3i32_ty);
                lid_idx = Some(i);
                arg_lid = Some(v);
            }
            if usage.gid {
                let (i, v) = push_param(v3i32_ty);
                gid_idx = Some(i);
                arg_gid = Some(v);
            }
            if usage.top_ab {
                let (i, v) = push_param(top_ab_p);
                top_ab_idx = Some(i);
                arg_top_ab = Some(v);
            }
            if usage.res_heap {
                let (i, v) = push_param(res_heap_p);
                res_heap_idx = Some(i);
                arg_res_heap = Some(v);
            }
            if usage.smp_heap {
                let (i, v) = push_param(smp_heap_p);
                smp_heap_idx = Some(i);
                arg_smp_heap = Some(v);
            }
            let (mi, mv) = push_param(mesh_p7);
            mesh_out_idx = Some(mi);
            arg_mesh_out = Some(mv);
            extra_json = format!(",\"state\":{{\"num_threads\":[{},{},{}]}}", tg[0], tg[1], tg[2]);
        }
        StageKind::Compute => return None,
    }
    extra_json.push_str(&format!(",\"heaps\":{}", usage.heap_mask()));
    if spec.dual_source && spec.stage == StageKind::Fragment {
        extra_json.push_str(",\"dual\":1");
    }
    if rog_anchor_idx.is_some() && spec.stage == StageKind::Fragment {
        extra_json.push_str(",\"rog\":1");
    }

    // Optional `air.thread_index_in_simdgroup` when `waveGetLaneIndex` is live.
    let (lane_arg_idx, arg_lane_index) = if usage.lane_index {
        let (idx, v) = push_param(i32_ty);
        (Some(idx), Some(v))
    } else {
        (None, None)
    };

    // Build output metadata & return struct (for VS/PS) or mesh vertex attr table (for MS).
    let mut ret_order = Vec::new();
    let mut ret_fields = Vec::new();
    let mut outputs = HashMap::new();
    let mut clip_outputs = Vec::new();
    let mut clip_total = 0u32;
    let mut attr_next = 0u32;

    for (sig_id, el) in spec.outputs.iter().enumerate() {
        let use_half = el.half && matches!(el.kind, 0 | 16);
        let (cty, is_int, _) = air_comp_ty(air, el.comp, use_half)?;
        // Pad Fragment `SV_Target` outputs to 4 components so Metal accepts RGBA* attachments.
        let out_cols = if spec.stage == StageKind::Fragment && el.kind == 16 { 4 } else { el.cols };
        let (vty, _) = air_vec_ty(air, cty, out_cols)?;
        let tname = type_name_for(el.comp, out_cols, use_half)?;
        let is_pos = el.kind == 3;
        let mut clip_base = None;
        match spec.stage {
            StageKind::Vertex => {
                if !matches!(el.kind, 3 | 0 | 6 | 7) {
                    super::super::set_why(format!("vs_out_kind:{}:comp={}:cols={}", el.kind, el.comp, el.cols));
                    return None;
                }
                if is_pos && el.cols != 4 {
                    super::super::set_why(format!("vs_pos_cols:{}", el.cols));
                    return None;
                }
                if el.kind == 6 {
                    if is_int || clip_total + u32::from(el.cols) > 8 {
                        super::super::set_why(format!("vs_clip:int={is_int}:total={}", clip_total + u32::from(el.cols)));
                        return None;
                    }
                    clip_outputs.push((sig_id as u32, el.cols));
                    clip_total += u32::from(el.cols);
                }
                ret_order.push(sig_id as u32);
                ret_fields.push(vty);
                out_elems.push(GfxOutMeta {
                    kind: el.kind,
                    index: el.index,
                    semantic: sem_name(el),
                    type_name: tname.to_owned(),
                    mesh_attr: None,
                });
            }
            StageKind::Fragment => {
                if !matches!(el.kind, 16 | 17 | 18 | 19) {
                    super::super::set_why(format!("ps_out_kind:{}:comp={}:cols={}", el.kind, el.comp, el.cols));
                    return None;
                }
                ret_order.push(sig_id as u32);
                ret_fields.push(vty);
                out_elems.push(GfxOutMeta {
                    kind: el.kind,
                    index: el.index,
                    semantic: sem_name(el),
                    type_name: tname.to_owned(),
                    mesh_attr: None,
                });
            }
            StageKind::Mesh => {
                if !matches!(el.kind, 3 | 0 | 6 | 7) {
                    super::super::set_why(format!("ms_out_kind:{}:comp={}:cols={}", el.kind, el.comp, el.cols));
                    return None;
                }
                if el.kind == 6 {
                    if is_int || clip_total + u32::from(el.cols) > 8 {
                        super::super::set_why(format!("ms_clip:int={is_int}:total={}", clip_total + u32::from(el.cols)));
                        return None;
                    }
                    clip_base = Some(clip_total);
                    clip_total += u32::from(el.cols);
                }
                let attr = if is_pos {
                    if el.cols != 4 || is_int {
                        super::super::set_why(format!("ms_pos:cols={}:int={is_int}", el.cols));
                        return None;
                    }
                    None
                } else {
                    let i = attr_next;
                    attr_next += 1;
                    Some(i)
                };
                mesh_attr_idx.insert(sig_id as u32, attr);
                out_elems.push(GfxOutMeta {
                    kind: el.kind,
                    index: el.index,
                    semantic: sem_name(el),
                    type_name: tname.to_owned(),
                    mesh_attr: attr,
                });
            }
            StageKind::Compute => return None,
        }
        outputs.insert(
            sig_id as u32,
            GfxOutput { cols: out_cols, is_pos, comp_ty: cty, slot_ptrs: Vec::new(), is_int, clip_base },
        );
    }

    if spec.stage == StageKind::Mesh {
        // Match the measured Metal mesh output size limit exactly.
        let v_bytes = crate::emit::mesh_size::struct_bytes(spec.outputs);
        let p_bytes = crate::emit::mesh_size::struct_bytes(spec.prims);
        if crate::emit::mesh_size::total_bytes(v_bytes, p_bytes, mesh_max_v, mesh_max_p)
            > crate::emit::METAL_MESH_OUTPUT_BYTES
        {
            super::super::set_why("mesh_payload_gt_32k");
            return None;
        }
    }

    if spec.stage == StageKind::Vertex && clip_total > 0 {
        let f32_ty = air.f32();
        ret_fields.push(air.array(clip_total, f32_ty));
    }

    let ret_ty = match spec.stage {
        StageKind::Vertex => {
            if ret_fields.is_empty() {
                return None;
            }
            Some(air.anon_struct(ret_fields))
        }
        StageKind::Fragment => {
            if ret_fields.is_empty() {
                None
            } else {
                Some(air.anon_struct(ret_fields))
            }
        }
        StageKind::Mesh | StageKind::Compute => None,
    };

    if let Some(rt) = ret_ty {
        air.define_entry_with_ret("main", rt, params.clone());
    } else {
        air.define_entry("main", params.clone());
    }

    let state = GfxState {
        stage: spec.stage,
        inputs,
        outputs,
        ret_order,
        ret_ty,
        arg_quad,
        arg_mesh_out,
        mesh_attr_idx,
        mesh_pending: HashMap::new(),
        lane_arg_idx,
        arg_base_vertex,
        arg_base_instance,
        top_ab_idx,
        res_heap_idx,
        smp_heap_idx,
        rog_anchor_idx,
        arg_rog_anchor,
        vid_idx,
        iid_idx,
        bv_idx,
        bi_idx,
        quad_idx,
        tg_id_idx,
        tid_in_tg_idx,
        lid_idx,
        gid_idx,
        mesh_out_idx,
        clip_outputs,
        clip_total,
        extra_json,
        out_elems,
        in_elems,
        max_threads,
        mesh_max_v,
        mesh_max_p,
        dual_source: spec.dual_source && spec.stage == StageKind::Fragment,
    };

    Some((params, ret_ty, state, arg_lid, arg_tg_id, arg_gid, arg_tid_in_tg, arg_top_ab, arg_res_heap, arg_smp_heap, arg_lane_index))
}

impl<'a> LowerCtx<'a> {
    /// Allocates entry-block output component slots for VS/PS and zero-initializes
    /// them so partially written outputs never return uninitialized stack garbage.
    pub(super) fn alloc_gfx_output_slots(&mut self) {
        let Some(ref mut gfx) = self.gfx else { return };
        if gfx.stage == StageKind::Mesh {
            return;
        }
        let c1 = self.air.c_i32(1);
        let keys: Vec<u32> = gfx.ret_order.clone();
        for k in keys {
            let Some(out) = gfx.outputs.get_mut(&k) else { continue };
            let ptr_ty = self.air.ptr(out.comp_ty, 0);
            let align = if out.comp_ty == self.f16_ty { 1u8 } else { 2u8 };
            let zero = if out.comp_ty == self.f16_ty {
                self.air.c_f16(0)
            } else if !out.is_int {
                self.air.c_f32(0)
            } else if out.comp_ty == self.i1_ty {
                self.air.c_i1(false)
            } else {
                self.air.c_i32(0)
            };
            let mut ptrs = Vec::with_capacity(usize::from(out.cols));
            for _ in 0..out.cols {
                let slot = self.air.emit(
                    self.entry_ab,
                    ptr_ty,
                    AirOp::Alloca { value_ty: out.comp_ty, size_ty: self.i32_ty, size: c1, align_log2: align },
                );
                self.air.emit(
                    self.entry_ab,
                    self.void_ty,
                    AirOp::Store { ptr: slot, val: zero, align_log2: align, volatile: false },
                );
                ptrs.push(slot);
            }
            out.slot_ptrs = ptrs;
        }
    }

    /// Lowers graphics-only DXIL ops (`loadInput`, `storeOutput`, `discard`,
    /// `deriv*`, `setMeshOutputCounts`, `emitIndices`, `storeVertexOutput`).
    pub(super) fn lower_gfx_op(
        &mut self,
        ab: &mut usize,
        fname: &str,
        opcode: u32,
        args: &[DxV],
    ) -> Option<MappedVal> {
        let stage = self.gfx.as_ref()?.stage;
        match (fname, opcode) {
            // loadInput.{f32,i32}(4, sig_id, row_idx, col, gs_vertex_idx)
            (n, 4) if n.starts_with("dx.op.loadInput.") => {
                let sig_id = self.const_u32(*args.get(1)?)?;
                if self.const_u32(*args.get(2)?)? != 0 {
                    super::super::set_why("gfx_load_input_row_nz");
                    return None;
                }
                let col_v = *args.get(3)?;
                let Some(col_i) = self.const_u32(col_v) else {
                    super::super::set_why("gfx_load_input_dyn_col");
                    return None;
                };
                let inp = self.gfx.as_ref()?.inputs.get(&sig_id)?.clone();
                if col_i >= u32::from(inp.cols) {
                    return Some(MappedVal::Val(self.air.c_undef(inp.comp_ty)));
                }
                let raw = if inp.is_scalar {
                    inp.arg
                } else {
                    let cc = self.air.c_i32(col_i as i32);
                    self.air.emit(*ab, inp.comp_ty, AirOp::ExtractElement { vec: inp.arg, idx: cc })
                };
                // Metal passes absolute vertex/instance IDs; D3D expects 0-based IDs.
                if stage == StageKind::Vertex && inp.sys_kind == 1 {
                    let bv = self.gfx.as_ref()?.arg_base_vertex?;
                    return Some(MappedVal::Val(self.air.emit(
                        *ab,
                        self.i32_ty,
                        AirOp::Bin { op: BinOp::Sub, a: raw, b: bv, fast_math: 0 },
                    )));
                }
                if stage == StageKind::Vertex && inp.sys_kind == 2 {
                    let bi = self.gfx.as_ref()?.arg_base_instance?;
                    return Some(MappedVal::Val(self.air.emit(
                        *ab,
                        self.i32_ty,
                        AirOp::Bin { op: BinOp::Sub, a: raw, b: bi, fast_math: 0 },
                    )));
                }
                // Metal's fragment `air.position.w` is 1/w whereas D3D's `SV_Position.w` is clip w.
                if stage == StageKind::Fragment && inp.sys_kind == 3 && col_i == 3 {
                    let one = self.air.c_f32(1.0f32.to_bits());
                    let inv = self.air.emit(
                        *ab,
                        self.f32_ty,
                        AirOp::Bin { op: BinOp::SDiv, a: one, b: raw, fast_math: self.fast_math },
                    );
                    return Some(MappedVal::Val(inv));
                }
                // Convert `i1` -> `i32` if `loadInput.i32` reads `SV_IsFrontFace`.
                if n == "dx.op.loadInput.i32" && inp.is_i1 {
                    return Some(MappedVal::Val(self.air.emit(*ab, self.i32_ty, AirOp::Cast { op: CastOp::ZExt, v: raw })));
                }
                // Match `loadInput.f32` / `loadInput.f16` width cleanly against declared `inp.comp_ty`.
                if n == "dx.op.loadInput.f32" && inp.comp_ty == self.f16_ty {
                    return Some(MappedVal::Val(self.air.emit(*ab, self.f32_ty, AirOp::Cast { op: CastOp::FpExt, v: raw })));
                }
                if n == "dx.op.loadInput.f16" && inp.comp_ty == self.f32_ty {
                    return Some(MappedVal::Val(self.air.emit(*ab, self.f16_ty, AirOp::Cast { op: CastOp::FpTrunc, v: raw })));
                }
                Some(MappedVal::Val(raw))
            }
            // storeOutput.{f32,f16,i32}(5, sig_id, row_idx, col, val)
            (n, 5) if n.starts_with("dx.op.storeOutput.") => {
                let sig_id = self.const_u32(*args.get(1)?)?;
                if self.const_u32(*args.get(2)?)? != 0 {
                    super::super::set_why("gfx_store_output_row_nz");
                    return None;
                }
                let Some(col_i) = self.const_u32(*args.get(3)?) else {
                    super::super::set_why("gfx_store_output_dyn_col");
                    return None;
                };
                let col_i = col_i as usize;
                let mut val = self.val_of(*args.get(4)?)?;
                let out = self.gfx.as_ref()?.outputs.get(&sig_id)?.clone();
                let slot = *out.slot_ptrs.get(col_i)?;
                // Handle bit-level match if DXIL stores int bits into float slot or vice versa,
                // and fpext/fptrunc match for `half` signature outputs.
                if (n == "dx.op.storeOutput.i32" && !out.is_int)
                    || (n == "dx.op.storeOutput.f32" && out.is_int)
                {
                    if out.comp_ty == self.f16_ty {
                        let f = self.air.emit(*ab, self.f32_ty, AirOp::Cast { op: CastOp::Bitcast, v: val });
                        val = self.air.emit(*ab, self.f16_ty, AirOp::Cast { op: CastOp::FpTrunc, v: f });
                    } else {
                        val = self.air.emit(*ab, out.comp_ty, AirOp::Cast { op: CastOp::Bitcast, v: val });
                    }
                } else if n == "dx.op.storeOutput.f32" && out.comp_ty == self.f16_ty {
                    val = self.air.emit(*ab, self.f16_ty, AirOp::Cast { op: CastOp::FpTrunc, v: val });
                } else if n == "dx.op.storeOutput.f16" && out.comp_ty == self.f32_ty {
                    val = self.air.emit(*ab, self.f32_ty, AirOp::Cast { op: CastOp::FpExt, v: val });
                }
                let align_log2 = if out.comp_ty == self.f16_ty { 1 } else { 2 };
                self.air.emit(*ab, self.void_ty, AirOp::Store { ptr: slot, val, align_log2, volatile: false });
                Some(MappedVal::Val(self.air.c_i32(0)))
            }
            // discard(82, cond) -> if (cond) air.discard_fragment();
            ("dx.op.discard", 82) if stage == StageKind::Fragment => {
                let cond = self.val_of(*args.get(1)?)?;
                let kill_ab = self.air.add_block_after(*ab);
                let cont_ab = self.air.add_block_after(*ab);
                self.air.terminate(*ab, super::super::bitcode::Term::CondBr(cond, kill_ab, cont_ab));
                let disc_fn = self.air.declare_fn("air.discard_fragment", self.void_ty, vec![], 1);
                self.air.emit(kill_ab, self.void_ty, AirOp::Call { func: disc_fn, args: vec![] });
                self.air.terminate(kill_ab, super::super::bitcode::Term::Br(cont_ab));
                *ab = cont_ab;
                Some(MappedVal::Val(self.air.c_i32(0)))
            }
            // Screen-space derivatives (83..=86) lowered via exact 2x2 quad shuffles.
            ("dx.op.derivFineX.f32" | "dx.op.derivFineY.f32" | "dx.op.derivCoarseX.f32" | "dx.op.derivCoarseY.f32", 83..=86)
                if stage == StageKind::Fragment =>
            {
                let quad = self.gfx.as_ref()?.arg_quad?;
                let v = self.val_of(*args.get(1)?)?;
                let shuf = self.air.declare_fn("air.quad_shuffle.f32", self.f32_ty, vec![self.f32_ty, self.i16_ty], 2);
                let (l0, l1) = match opcode {
                    83 => {
                        let m = self.air.c_i16(2);
                        let p = self.air.c_i16(1);
                        (
                            self.air.emit(*ab, self.i16_ty, AirOp::Bin { op: BinOp::And, a: quad, b: m, fast_math: 0 }),
                            self.air.emit(*ab, self.i16_ty, AirOp::Bin { op: BinOp::Or, a: quad, b: p, fast_math: 0 }),
                        )
                    }
                    84 => {
                        let m = self.air.c_i16(1);
                        let p = self.air.c_i16(2);
                        (
                            self.air.emit(*ab, self.i16_ty, AirOp::Bin { op: BinOp::And, a: quad, b: m, fast_math: 0 }),
                            self.air.emit(*ab, self.i16_ty, AirOp::Bin { op: BinOp::Or, a: quad, b: p, fast_math: 0 }),
                        )
                    }
                    85 => (self.air.c_i16(0), self.air.c_i16(1)),
                    86 => (self.air.c_i16(0), self.air.c_i16(2)),
                    _ => unreachable!(),
                };
                let v0 = self.air.emit(*ab, self.f32_ty, AirOp::Call { func: shuf, args: vec![v, l0] });
                let v1 = self.air.emit(*ab, self.f32_ty, AirOp::Call { func: shuf, args: vec![v, l1] });
                Some(MappedVal::Val(self.air.emit(*ab, self.f32_ty, AirOp::Bin { op: BinOp::Sub, a: v1, b: v0, fast_math: self.fast_math })))
            }
            // Mesh: setMeshOutputCounts(168, num_verts, num_prims)
            ("dx.op.setMeshOutputCounts", 168) if stage == StageKind::Mesh => {
                let mesh_out = self.gfx.as_ref()?.arg_mesh_out?;
                let prims = self.val_of(*args.get(2)?)?;
                let mesh_s = self.air.opaque("struct._mesh_t");
                let mesh_p7 = self.air.ptr(mesh_s, 7);
                let fn_id = self.air.declare_fn("air.set_primitive_count_mesh", self.void_ty, vec![mesh_p7, self.i32_ty], 1);
                self.air.emit(*ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![mesh_out, prims] });
                Some(MappedVal::Val(self.air.c_i32(0)))
            }
            // Mesh: emitIndices(169, prim_idx, v0, v1, v2)
            ("dx.op.emitIndices", 169) if stage == StageKind::Mesh => {
                let mesh_out = self.gfx.as_ref()?.arg_mesh_out?;
                let prim_idx = self.val_of(*args.get(1)?)?;
                let c3 = self.air.c_i32(3);
                let base = self.air.emit(*ab, self.i32_ty, AirOp::Bin { op: BinOp::Mul, a: prim_idx, b: c3, fast_math: 0 });
                let mesh_s = self.air.opaque("struct._mesh_t");
                let mesh_p7 = self.air.ptr(mesh_s, 7);
                let fn_id = self.air.declare_fn("air.set_index_mesh", self.void_ty, vec![mesh_p7, self.i32_ty, self.i8_ty], 1);
                for k in 0..3usize {
                    let vk = self.val_of(*args.get(2 + k)?)?;
                    let v8 = self.air.emit(*ab, self.i8_ty, AirOp::Cast { op: CastOp::Trunc, v: vk });
                    let idx = if k == 0 {
                        base
                    } else {
                        let ck = self.air.c_i32(k as i32);
                        self.air.emit(*ab, self.i32_ty, AirOp::Bin { op: BinOp::Add, a: base, b: ck, fast_math: 0 })
                    };
                    self.air.emit(*ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![mesh_out, idx, v8] });
                }
                Some(MappedVal::Val(self.air.c_i32(0)))
            }
            // isHelperLane(221) -> air.simd_is_helper_thread()
            ("dx.op.isHelperLane.i1", 221) if stage == StageKind::Fragment => {
                let fn_id = self.air.declare_fn("air.simd_is_helper_thread", self.i1_ty, vec![], 2);
                Some(MappedVal::Val(self.air.emit(*ab, self.i1_ty, AirOp::Call { func: fn_id, args: vec![] })))
            }
            // Mesh: storeVertexOutput.{f32,f16,i32}(171, sig_id, row_idx, col, val, vidx)
            (n, 171) if stage == StageKind::Mesh && (n == "dx.op.storeVertexOutput.f32" || n == "dx.op.storeVertexOutput.f16" || n == "dx.op.storeVertexOutput.i32") => {
                let sig_id = self.const_u32(*args.get(1)?)?;
                if self.const_u32(*args.get(2)?)? != 0 {
                    super::super::set_why("mesh_vout_row_nz");
                    return None;
                }
                let Some(col_i) = self.const_u32(*args.get(3)?) else {
                    super::super::set_why("mesh_vout_dyn_col");
                    return None;
                };
                let col_i = col_i as usize;
                let mut val = self.val_of(*args.get(4)?)?;
                let vidx = self.val_of(*args.get(5)?)?;
                let (cols, is_pos, is_int, comp_ty, clip_base, attr_idx, mesh_out) = {
                    let g = self.gfx.as_ref()?;
                    let o = g.outputs.get(&sig_id)?;
                    (o.cols as usize, o.is_pos, o.is_int, o.comp_ty, o.clip_base, g.mesh_attr_idx.get(&sig_id).copied()?, g.arg_mesh_out?)
                };
                if col_i >= cols {
                    return None;
                }
                if (n == "dx.op.storeVertexOutput.i32" && !is_int)
                    || (n == "dx.op.storeVertexOutput.f32" && is_int)
                {
                    if comp_ty == self.f16_ty {
                        let f = self.air.emit(*ab, self.f32_ty, AirOp::Cast { op: CastOp::Bitcast, v: val });
                        val = self.air.emit(*ab, self.f16_ty, AirOp::Cast { op: CastOp::FpTrunc, v: f });
                    } else {
                        val = self.air.emit(*ab, comp_ty, AirOp::Cast { op: CastOp::Bitcast, v: val });
                    }
                } else if n == "dx.op.storeVertexOutput.f32" && comp_ty == self.f16_ty {
                    val = self.air.emit(*ab, self.f16_ty, AirOp::Cast { op: CastOp::FpTrunc, v: val });
                } else if n == "dx.op.storeVertexOutput.f16" && comp_ty == self.f32_ty {
                    val = self.air.emit(*ab, self.f32_ty, AirOp::Cast { op: CastOp::FpExt, v: val });
                } else if n == "dx.op.storeVertexOutput.f16" && is_int {
                    let f = self.air.emit(*ab, self.f32_ty, AirOp::Cast { op: CastOp::FpExt, v: val });
                    val = self.air.emit(*ab, comp_ty, AirOp::Cast { op: CastOp::Bitcast, v: f });
                }
                let is_half = comp_ty == self.f16_ty;
                let cur_bb = self.cur_dx_bb;
                let ready = {
                    let g = self.gfx.as_mut()?;
                    let entry = g.mesh_pending.entry((sig_id, vidx)).or_insert_with(|| (cur_bb, vec![None; cols]));
                    if entry.0 != cur_bb {
                        super::super::set_why("mesh_cross_block_vout");
                        return None;
                    }
                    entry.1[col_i] = Some(val);
                    entry.1.iter().all(Option::is_some).then(|| entry.1.iter().map(|x| x.unwrap()).collect::<Vec<_>>())
                };
                if let Some(vals) = ready {
                    self.gfx.as_mut()?.mesh_pending.remove(&(sig_id, vidx));
                    self.emit_mesh_vertex_write(*ab, mesh_out, vidx, is_pos, is_int, is_half, clip_base, attr_idx, &vals)?;
                }
                Some(MappedVal::Val(self.air.c_i32(0)))
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_mesh_vertex_write(
        &mut self,
        ab: usize,
        mesh_out: AirV,
        vidx: AirV,
        is_pos: bool,
        is_int: bool,
        is_half: bool,
        clip_base: Option<u32>,
        attr_idx: Option<u32>,
        vals: &[AirV],
    ) -> Option<()> {
        let mesh_s = self.air.opaque("struct._mesh_t");
        let mesh_p7 = self.air.ptr(mesh_s, 7);
        let mk_vec = |s: &mut Self, n: u8, ety: AirTy, vs: &[AirV]| -> AirV {
            let vty = s.air.vec(u32::from(n), ety);
            let mut acc = s.air.c_undef(vty);
            for (k, &elt) in vs.iter().enumerate() {
                let ck = s.air.c_i32(k as i32);
                acc = s.air.emit(ab, vty, AirOp::InsertElement { vec: acc, elt, idx: ck });
            }
            acc
        };
        if is_pos {
            if vals.len() != 4 || is_int || is_half {
                return None;
            }
            let v4 = mk_vec(self, 4, self.f32_ty, vals);
            let fn_id = self.air.declare_fn("air.set_position_mesh", self.void_ty, vec![mesh_p7, self.i32_ty, self.v4f32_ty], 1);
            self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![mesh_out, vidx, v4] });
            return Some(());
        }
        let ai = self.air.c_u32(attr_idx?);
        let ety = if is_int {
            self.i32_ty
        } else if is_half {
            self.f16_ty
        } else {
            self.f32_ty
        };
        match (is_int, is_half, vals.len()) {
            (false, true, 1) => {
                let fn_id = self.air.declare_fn("air.set_vertex_data_mesh.f16", self.void_ty, vec![mesh_p7, self.i32_ty, self.i32_ty, self.f16_ty], 1);
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![mesh_out, ai, vidx, vals[0]] });
            }
            (false, true, 2) => {
                let v2 = mk_vec(self, 2, ety, vals);
                let vty = self.air.vec(2, self.f16_ty);
                let fn_id = self.air.declare_fn("air.set_vertex_data_mesh.v2f16", self.void_ty, vec![mesh_p7, self.i32_ty, self.i32_ty, vty], 1);
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![mesh_out, ai, vidx, v2] });
            }
            (false, true, 3) => {
                let v3 = mk_vec(self, 3, ety, vals);
                let vty = self.air.vec(3, self.f16_ty);
                let fn_id = self.air.declare_fn("air.set_vertex_data_mesh.v3f16", self.void_ty, vec![mesh_p7, self.i32_ty, self.i32_ty, vty], 1);
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![mesh_out, ai, vidx, v3] });
            }
            (false, true, 4) => {
                let v4 = mk_vec(self, 4, ety, vals);
                let vty = self.air.vec(4, self.f16_ty);
                let fn_id = self.air.declare_fn("air.set_vertex_data_mesh.v4f16", self.void_ty, vec![mesh_p7, self.i32_ty, self.i32_ty, vty], 1);
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![mesh_out, ai, vidx, v4] });
            }
            (false, false, 1) => {
                let fn_id = self.air.declare_fn("air.set_vertex_data_mesh.f32", self.void_ty, vec![mesh_p7, self.i32_ty, self.i32_ty, self.f32_ty], 1);
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![mesh_out, ai, vidx, vals[0]] });
            }
            (false, false, 2) => {
                let v2 = mk_vec(self, 2, ety, vals);
                let fn_id = self.air.declare_fn("air.set_vertex_data_mesh.v2f32", self.void_ty, vec![mesh_p7, self.i32_ty, self.i32_ty, self.v2f32_ty], 1);
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![mesh_out, ai, vidx, v2] });
            }
            (false, false, 3) => {
                let v3 = mk_vec(self, 3, ety, vals);
                let fn_id = self.air.declare_fn("air.set_vertex_data_mesh.v3f32", self.void_ty, vec![mesh_p7, self.i32_ty, self.i32_ty, self.v3f32_ty], 1);
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![mesh_out, ai, vidx, v3] });
            }
            (false, false, 4) => {
                let v4 = mk_vec(self, 4, ety, vals);
                let fn_id = self.air.declare_fn("air.set_vertex_data_mesh.v4f32", self.void_ty, vec![mesh_p7, self.i32_ty, self.i32_ty, self.v4f32_ty], 1);
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![mesh_out, ai, vidx, v4] });
            }
            (true, false, 1) => {
                let fn_id = self.air.declare_fn("air.set_vertex_data_mesh.i32", self.void_ty, vec![mesh_p7, self.i32_ty, self.i32_ty, self.i32_ty], 1);
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![mesh_out, ai, vidx, vals[0]] });
            }
            (true, false, 2) => {
                let v2 = mk_vec(self, 2, ety, vals);
                let fn_id = self.air.declare_fn("air.set_vertex_data_mesh.v2i32", self.void_ty, vec![mesh_p7, self.i32_ty, self.i32_ty, self.v2i32_ty], 1);
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![mesh_out, ai, vidx, v2] });
            }
            (true, false, 3) => {
                let v3 = mk_vec(self, 3, ety, vals);
                let fn_id = self.air.declare_fn("air.set_vertex_data_mesh.v3i32", self.void_ty, vec![mesh_p7, self.i32_ty, self.i32_ty, self.v3i32_ty], 1);
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![mesh_out, ai, vidx, v3] });
            }
            (true, false, 4) => {
                let v4 = mk_vec(self, 4, ety, vals);
                let fn_id = self.air.declare_fn("air.set_vertex_data_mesh.v4i32", self.void_ty, vec![mesh_p7, self.i32_ty, self.i32_ty, self.v4i32_ty], 1);
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![mesh_out, ai, vidx, v4] });
            }
            _ => return None,
        }
        if let Some(base) = clip_base {
            let fn_id = self.air.declare_fn(
                "air.set_clip_distance_mesh",
                self.void_ty,
                vec![mesh_p7, self.i32_ty, self.i32_ty, self.f32_ty],
                1,
            );
            for (k, &elt) in vals.iter().enumerate() {
                let plane = self.air.c_u32(base + k as u32);
                self.air.emit(ab, self.void_ty, AirOp::Call { func: fn_id, args: vec![mesh_out, plane, vidx, elt] });
            }
        }
        Some(())
    }

    /// Assembles the VS/PS return struct right before `Term::RetVal`.
    pub(super) fn build_gfx_ret(&mut self, ab: usize) -> Option<AirV> {
        let g = self.gfx.as_ref()?;
        if g.stage == StageKind::Mesh {
            return None;
        }
        let ret_ty = g.ret_ty?;
        let order = g.ret_order.clone();
        let clip_outputs = g.clip_outputs.clone();
        let clip_total = g.clip_total;
        let stage = g.stage;
        let mut agg = self.air.c_undef(ret_ty);
        for (field_i, sig_id) in order.iter().copied().enumerate() {
            let out = self.gfx.as_ref()?.outputs.get(&sig_id)?.clone();
            let align = if out.comp_ty == self.f16_ty { 1u8 } else { 2u8 };
            let val = if out.cols == 1 {
                self.air.emit(ab, out.comp_ty, AirOp::Load { ptr: out.slot_ptrs[0], align_log2: align, volatile: false })
            } else {
                let vty = self.air.vec(u32::from(out.cols), out.comp_ty);
                let mut v = self.air.c_undef(vty);
                for (k, &p) in out.slot_ptrs.iter().enumerate() {
                    let s = self.air.emit(ab, out.comp_ty, AirOp::Load { ptr: p, align_log2: align, volatile: false });
                    let ck = self.air.c_i32(k as i32);
                    v = self.air.emit(ab, vty, AirOp::InsertElement { vec: v, elt: s, idx: ck });
                }
                v
            };
            agg = self.air.emit(ab, ret_ty, AirOp::InsertValue { agg, elt: val, idx: field_i as u32 });
        }
        if stage == StageKind::Vertex && clip_total > 0 {
            let arr_ty = self.air.array(clip_total, self.f32_ty);
            let mut arr = self.air.c_undef(arr_ty);
            let mut dst_i = 0u32;
            for (sig_id, cols) in clip_outputs {
                let ptrs = self.gfx.as_ref()?.outputs.get(&sig_id)?.slot_ptrs.clone();
                for &p in ptrs.iter().take(usize::from(cols)) {
                    let s = self.air.emit(ab, self.f32_ty, AirOp::Load { ptr: p, align_log2: 2, volatile: false });
                    arr = self.air.emit(ab, arr_ty, AirOp::InsertValue { agg: arr, elt: s, idx: dst_i });
                    dst_i += 1;
                }
            }
            agg = self.air.emit(ab, ret_ty, AirOp::InsertValue { agg, elt: arr, idx: order.len() as u32 });
        }
        Some(agg)
    }

    /// Emits `!air.vertex`, `!air.fragment`, or `!air.mesh` metadata and finishes the module.
    pub(super) fn finish_gfx_metadata(&mut self, early_depth: bool) {
        let g = self.gfx.as_ref().unwrap();
        let stage = g.stage;
        let in_elems = g.in_elems.clone();
        let out_elems = g.out_elems.clone();
        let max_threads = g.max_threads;
        let mesh_max_v = g.mesh_max_v;
        let mesh_max_p = g.mesh_max_p;
        let clip_total = g.clip_total;
        let lane_arg_idx = g.lane_arg_idx;
        let top_ab_idx = g.top_ab_idx;
        let res_heap_idx = g.res_heap_idx;
        let smp_heap_idx = g.smp_heap_idx;
        let rog_anchor_idx = g.rog_anchor_idx;
        let vid_idx = g.vid_idx;
        let iid_idx = g.iid_idx;
        let bv_idx = g.bv_idx;
        let bi_idx = g.bi_idx;
        let quad_idx = g.quad_idx;
        let tg_id_idx = g.tg_id_idx;
        let tid_in_tg_idx = g.tid_in_tg_idx;
        let lid_idx = g.lid_idx;
        let gid_idx = g.gid_idx;
        let mesh_out_idx = g.mesh_out_idx;
        let i32_ty = self.i32_ty;
        let c0 = self.air.c_i32(0);
        let c1 = self.air.c_i32(1);
        let c2 = self.air.c_i32(2);
        let empty = self.air.md_node(vec![]);

        let mk_sys = |air: &mut AirModule, idx: u32, kind: &str, ty_name: &str, name: &str| {
            let c_idx = air.c_u32(idx);
            let vi = air.md_val(i32_ty, c_idx);
            let s1 = air.md_str(kind);
            let s2 = air.md_str("air.arg_type_name");
            let s3 = air.md_str(ty_name);
            let s4 = air.md_str("air.arg_name");
            let s5 = air.md_str(name);
            air.md_node(vec![Some(vi), Some(s1), Some(s2), Some(s3), Some(s4), Some(s5)])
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

        let entry_fn_ty = self.air.entry_fn_ty();
        let entry_ptr_ty = self.air.ptr(entry_fn_ty, 0);
        let entry_md = self.air.md_val(entry_ptr_ty, AirV::Func(self.air.entry_func));

        match stage {
            StageKind::Vertex => {
                let mut outs_md = Vec::with_capacity(out_elems.len());
                for o in &out_elems {
                    let s_atn = self.air.md_str("air.arg_type_name");
                    let s_tn = self.air.md_str(&o.type_name);
                    let s_an = self.air.md_str("air.arg_name");
                    let s_nm = self.air.md_str(&o.semantic);
                    if o.kind == 3 {
                        let s_pos = self.air.md_str("air.position");
                        let s_inv = self.air.md_str("air.invariant");
                        outs_md.push(Some(self.air.md_node(vec![Some(s_pos), Some(s_inv), Some(s_atn), Some(s_tn), Some(s_an), Some(s_nm)])));
                    } else {
                    let s_vo = self.air.md_str("air.vertex_output");
                    let s_u = self.air.md_str(&format!("user({})", o.semantic));
                    outs_md.push(Some(self.air.md_node(vec![Some(s_vo), Some(s_u), Some(s_atn), Some(s_tn), Some(s_an), Some(s_nm)])));
                }
            }
            if clip_total > 0 {
                let s_cd = self.air.md_str("air.clip_distance");
                let s_sz = self.air.md_str("air.clip_distance_array_size");
                let c_ct = self.air.c_u32(clip_total);
                let v_ct = self.air.md_val(i32_ty, c_ct);
                let s_atn = self.air.md_str("air.arg_type_name");
                let s_tn = self.air.md_str("float");
                let s_an = self.air.md_str("air.arg_name");
                let s_nm = self.air.md_str("clip_planes");
                outs_md.push(Some(self.air.md_node(vec![
                    Some(s_cd), Some(s_sz), Some(v_ct), Some(s_atn), Some(s_tn), Some(s_an), Some(s_nm),
                ])));
            }
                let mut args_md = Vec::new();
                if let Some(i) = vid_idx {
                    args_md.push(Some(mk_sys(&mut self.air, i, "air.vertex_id", "uint", "sv_vertexid0")));
                }
                if let Some(i) = bv_idx {
                    args_md.push(Some(mk_sys(&mut self.air, i, "air.base_vertex", "uint", "bv")));
                }
                if let Some(i) = iid_idx {
                    args_md.push(Some(mk_sys(&mut self.air, i, "air.instance_id", "uint", "sv_instanceid0")));
                }
                if let Some(i) = bi_idx {
                    args_md.push(Some(mk_sys(&mut self.air, i, "air.base_instance", "uint", "bi")));
                }
                if let Some(i) = top_ab_idx {
                    args_md.push(Some(mk_ab(&mut self.air, i, c2, "struct.top_level_global_ab")));
                }
                if let Some(i) = res_heap_idx {
                    args_md.push(Some(mk_ab(&mut self.air, i, c0, "struct.res_desc_heap_ab")));
                }
                if let Some(i) = smp_heap_idx {
                    args_md.push(Some(mk_ab(&mut self.air, i, c1, "struct.smp_desc_heap_ab")));
                }
                for inp in &in_elems {
                    let c_arg = self.air.c_u32(inp.arg_idx);
                    let vi = self.air.md_val(i32_ty, c_arg);
                    let s_vi = self.air.md_str("air.vertex_input");
                    let s_loc = self.air.md_str("air.location_index");
                    let c_loc = self.air.c_u32(inp.loc_idx);
                    let vl = self.air.md_val(i32_ty, c_loc);
                    let v1 = self.air.md_val(i32_ty, c1);
                    let s_u = self.air.md_str(&format!("user({})", inp.semantic));
                    let s_atn = self.air.md_str("air.arg_type_name");
                    let s_tn = self.air.md_str(&inp.type_name);
                    let s_an = self.air.md_str("air.arg_name");
                    let s_nm = self.air.md_str(&inp.semantic);
                    args_md.push(Some(self.air.md_node(vec![
                        Some(vi), Some(s_vi), Some(s_loc), Some(vl), Some(v1), Some(s_u),
                        Some(s_atn), Some(s_tn), Some(s_an), Some(s_nm),
                    ])));
                }
                if let Some(li) = lane_arg_idx {
                    args_md.push(Some(mk_sys(&mut self.air, li, "air.thread_index_in_simdgroup", "uint", "lane_index")));
                }
                let out_node = self.air.md_node(outs_md);
                let arg_node = self.air.md_node(args_md);
                self.air.finish_stage_metadata("air.vertex", vec![Some(entry_md), Some(out_node), Some(arg_node)]);
            }
            StageKind::Fragment => {
                let dual_source = g.dual_source;
                let mut outs_md = Vec::with_capacity(out_elems.len());
                for o in &out_elems {
                    let s_atn = self.air.md_str("air.arg_type_name");
                    let s_tn = self.air.md_str(&o.type_name);
                    let s_an = self.air.md_str("air.arg_name");
                    let s_nm = self.air.md_str(&o.semantic);
                    if o.kind == 16 {
                        let s_rt = self.air.md_str("air.render_target");
                        let (rt_idx, blend_idx) = if dual_source && o.index == 1 { (0u32, 1u32) } else { (o.index, 0u32) };
                        let c_idx = self.air.c_u32(rt_idx);
                        let v_idx = self.air.md_val(i32_ty, c_idx);
                        let c_b = self.air.c_u32(blend_idx);
                        let v_b = self.air.md_val(i32_ty, c_b);
                        outs_md.push(Some(self.air.md_node(vec![
                            Some(s_rt), Some(v_idx), Some(v_b), Some(s_atn), Some(s_tn), Some(s_an), Some(s_nm),
                        ])));
                    } else {
                        let qual_s = match o.kind {
                            // SV_DepthLessEqual, SV_DepthGreaterEqual.
                            18 => "air.less",
                            19 => "air.greater",
                            _ => "air.any",
                        };
                        let s_d = self.air.md_str("air.depth");
                        let s_dq = self.air.md_str("air.depth_qualifier");
                        let s_q = self.air.md_str(qual_s);
                        outs_md.push(Some(self.air.md_node(vec![
                            Some(s_d), Some(s_dq), Some(s_q), Some(s_atn), Some(s_tn), Some(s_an), Some(s_nm),
                        ])));
                    }
                }
                let mut args_md = Vec::new();
                if let Some(i) = quad_idx {
                    args_md.push(Some(mk_sys(&mut self.air, i, "air.thread_index_in_quadgroup", "ushort", "tid_in_quad")));
                }
                if let Some(i) = top_ab_idx {
                    args_md.push(Some(mk_ab(&mut self.air, i, c2, "struct.top_level_global_ab")));
                }
                if let Some(i) = res_heap_idx {
                    args_md.push(Some(mk_ab(&mut self.air, i, c0, "struct.res_desc_heap_ab")));
                }
                if let Some(i) = smp_heap_idx {
                    args_md.push(Some(mk_ab(&mut self.air, i, c1, "struct.smp_desc_heap_ab")));
                }
                if let Some(i) = rog_anchor_idx {
                    let c_idx = self.air.c_u32(i);
                    let vi = self.air.md_val(i32_ty, c_idx);
                    let s_buf = self.air.md_str("air.buffer");
                    let s_loc = self.air.md_str("air.location_index");
                    let c5 = self.air.c_u32(5);
                    let v5 = self.air.md_val(i32_ty, c5);
                    let v1 = self.air.md_val(i32_ty, c1);
                    let s_rw = self.air.md_str("air.read_write");
                    let s_as = self.air.md_str("air.address_space");
                    let s_rog = self.air.md_str("air.raster_order_group");
                    let v0 = self.air.md_val(i32_ty, c0);
                    let s_sz = self.air.md_str("air.arg_type_size");
                    let c4 = self.air.c_u32(4);
                    let v4 = self.air.md_val(i32_ty, c4);
                    let s_al = self.air.md_str("air.arg_type_align_size");
                    let s_atn = self.air.md_str("air.arg_type_name");
                    let s_tn = self.air.md_str("uint");
                    let s_an = self.air.md_str("air.arg_name");
                    let s_nm = self.air.md_str("rog_anchor");
                    args_md.push(Some(self.air.md_node(vec![
                        Some(vi), Some(s_buf), Some(s_loc), Some(v5), Some(v1),
                        Some(s_rw), Some(s_as), Some(v1),
                        Some(s_rog), Some(v0),
                        Some(s_sz), Some(v4), Some(s_al), Some(v4),
                        Some(s_atn), Some(s_tn), Some(s_an), Some(s_nm),
                    ])));
                }
                for inp in &in_elems {
                    let c_arg = self.air.c_u32(inp.arg_idx);
                    let vi = self.air.md_val(i32_ty, c_arg);
                    let s_atn = self.air.md_str("air.arg_type_name");
                    let s_tn = self.air.md_str(&inp.type_name);
                    let s_an = self.air.md_str("air.arg_name");
                    let s_nm = self.air.md_str(&inp.semantic);
                    let node = match inp.kind {
                        3 => {
                            let s_p = self.air.md_str("air.position");
                            let s_c = self.air.md_str("air.center");
                            let s_np = self.air.md_str("air.no_perspective");
                            self.air.md_node(vec![Some(vi), Some(s_p), Some(s_c), Some(s_np), Some(s_atn), Some(s_tn), Some(s_an), Some(s_nm)])
                        }
                        13 => {
                            let s_ff = self.air.md_str("air.front_facing");
                            self.air.md_node(vec![Some(vi), Some(s_ff), Some(s_atn), Some(s_tn), Some(s_an), Some(s_nm)])
                        }
                        28 => {
                            let (loc_s, persp_s) = match inp.interp {
                                3 => ("air.centroid", "air.perspective"),
                                4 => ("air.center", "air.no_perspective"),
                                5 => ("air.centroid", "air.no_perspective"),
                                6 => ("air.sample", "air.perspective"),
                                7 => ("air.sample", "air.no_perspective"),
                                _ => ("air.center", "air.perspective"),
                            };
                            let s_bc = self.air.md_str("air.barycentric_coord");
                            let s_c = self.air.md_str(loc_s);
                            let s_p = self.air.md_str(persp_s);
                            self.air.md_node(vec![Some(vi), Some(s_bc), Some(s_c), Some(s_p), Some(s_atn), Some(s_tn), Some(s_an), Some(s_nm)])
                        }
                        _ => {
                            let s_fi = self.air.md_str("air.fragment_input");
                            let s_u = self.air.md_str(&format!("user({})", inp.semantic));
                            if inp.interp == 1 {
                                let s_c = self.air.md_str("air.center");
                                let s_fl = self.air.md_str("air.flat");
                                self.air.md_node(vec![Some(vi), Some(s_fi), Some(s_u), Some(s_c), Some(s_fl), Some(s_atn), Some(s_tn), Some(s_an), Some(s_nm)])
                            } else {
                                let (loc_s, persp_s) = match inp.interp {
                                    3 => ("air.centroid", "air.perspective"),
                                    4 => ("air.center", "air.no_perspective"),
                                    5 => ("air.centroid", "air.no_perspective"),
                                    6 => ("air.sample", "air.perspective"),
                                    7 => ("air.sample", "air.no_perspective"),
                                    _ => ("air.center", "air.perspective"),
                                };
                                let s_c = self.air.md_str(loc_s);
                                let s_p = self.air.md_str(persp_s);
                                self.air.md_node(vec![Some(vi), Some(s_fi), Some(s_u), Some(s_c), Some(s_p), Some(s_atn), Some(s_tn), Some(s_an), Some(s_nm)])
                            }
                        }
                    };
                    args_md.push(Some(node));
                }
                if let Some(li) = lane_arg_idx {
                    args_md.push(Some(mk_sys(&mut self.air, li, "air.thread_index_in_simdgroup", "uint", "lane_index")));
                }
                let out_node = if outs_md.is_empty() { empty } else { self.air.md_node(outs_md) };
                let arg_node = self.air.md_node(args_md);
                let mut ops = vec![Some(entry_md), Some(out_node), Some(arg_node)];
                if early_depth {
                    ops.push(Some(self.air.md_str("early_fragment_tests")));
                }
                self.air.finish_stage_metadata("air.fragment", ops);
            }
            StageKind::Mesh => {
                let mut vouts = Vec::with_capacity(out_elems.len() + usize::from(clip_total > 0));
                for o in out_elems.iter().filter(|o| o.kind == 3) {
                    let s_atn = self.air.md_str("air.arg_type_name");
                    let s_tn = self.air.md_str(&o.type_name);
                    let s_an = self.air.md_str("air.arg_name");
                    let s_nm = self.air.md_str(&o.semantic);
                    let s_pos = self.air.md_str("air.position");
                    vouts.push(Some(self.air.md_node(vec![Some(s_pos), Some(s_atn), Some(s_tn), Some(s_an), Some(s_nm)])));
                }
                if clip_total > 0 {
                    let s_cd = self.air.md_str("air.clip_distance");
                    let s_sz = self.air.md_str("air.clip_distance_array_size");
                    let c_ct = self.air.c_u32(clip_total);
                    let v_ct = self.air.md_val(i32_ty, c_ct);
                    let s_atn = self.air.md_str("air.arg_type_name");
                    let s_tn = self.air.md_str("float");
                    let s_an = self.air.md_str("air.arg_name");
                    let s_nm = self.air.md_str("clipDistance");
                    vouts.push(Some(self.air.md_node(vec![
                        Some(s_cd), Some(s_sz), Some(v_ct), Some(s_atn), Some(s_tn), Some(s_an), Some(s_nm),
                    ])));
                }
                for o in out_elems.iter().filter(|o| o.kind != 3) {
                    let s_atn = self.air.md_str("air.arg_type_name");
                    let s_tn = self.air.md_str(&o.type_name);
                    let s_an = self.air.md_str("air.arg_name");
                    let s_nm = self.air.md_str(&o.semantic);
                    let s_vd = self.air.md_str("air.mesh_vertex_data");
                    let c_va = self.air.c_u32(o.mesh_attr.unwrap_or(0));
                    let va = self.air.md_val(i32_ty, c_va);
                    let s_u = self.air.md_str(&format!("user({})", o.semantic));
                    vouts.push(Some(self.air.md_node(vec![Some(s_vd), Some(va), Some(s_u), Some(s_atn), Some(s_tn), Some(s_an), Some(s_nm)])));
                }
                let vouts_n = self.air.md_node(vouts);
                let s_mti = self.air.md_str("air.mesh_type_info");
                let c_mv = self.air.c_u32(mesh_max_v);
                let v_mv = self.air.md_val(i32_ty, c_mv);
                let c_mp = self.air.c_u32(mesh_max_p);
                let v_mp = self.air.md_val(i32_ty, c_mp);
                let s_tri = self.air.md_str("air.triangle");
                let mti = self.air.md_node(vec![Some(s_mti), Some(vouts_n), Some(empty), Some(v_mv), Some(v_mp), Some(s_tri)]);
                let m_i = mesh_out_idx.unwrap();
                let c_mi = self.air.c_u32(m_i);
                let v_mi = self.air.md_val(i32_ty, c_mi);
                let s_m = self.air.md_str("air.mesh");
                let s_atn = self.air.md_str("air.arg_type_name");
                let s_mtn = self.air.md_str(&format!("mesh<vertex_out_t,void,{mesh_max_v},{mesh_max_p},triangle>"));
                let s_an = self.air.md_str("air.arg_name");
                let s_mn = self.air.md_str("output");
                let m_arg = self.air.md_node(vec![Some(v_mi), Some(s_m), Some(mti), Some(s_atn), Some(s_mtn), Some(s_an), Some(s_mn)]);
                let mut args_md = Vec::new();
                if let Some(i) = tg_id_idx {
                    args_md.push(Some(mk_sys(&mut self.air, i, "air.threadgroup_position_in_grid", "uint3", "tg_id")));
                }
                if let Some(i) = tid_in_tg_idx {
                    args_md.push(Some(mk_sys(&mut self.air, i, "air.thread_index_in_threadgroup", "uint", "tindex")));
                }
                if let Some(i) = lid_idx {
                    args_md.push(Some(mk_sys(&mut self.air, i, "air.thread_position_in_threadgroup", "uint3", "lid")));
                }
                if let Some(i) = gid_idx {
                    args_md.push(Some(mk_sys(&mut self.air, i, "air.thread_position_in_grid", "uint3", "gid")));
                }
                if let Some(i) = top_ab_idx {
                    args_md.push(Some(mk_ab(&mut self.air, i, c2, "struct.top_level_global_ab")));
                }
                if let Some(i) = res_heap_idx {
                    args_md.push(Some(mk_ab(&mut self.air, i, c0, "struct.res_desc_heap_ab")));
                }
                if let Some(i) = smp_heap_idx {
                    args_md.push(Some(mk_ab(&mut self.air, i, c1, "struct.smp_desc_heap_ab")));
                }
                args_md.push(Some(m_arg));
                if let Some(li) = lane_arg_idx {
                    args_md.push(Some(mk_sys(&mut self.air, li, "air.thread_index_in_simdgroup", "uint", "lane_index")));
                }
                let arg_node = self.air.md_node(args_md);
                let s_wg = self.air.md_str("air.max_work_group_size");
                let c_wg = self.air.c_u32(max_threads);
                let v_wg = self.air.md_val(i32_ty, c_wg);
                let wg_node = self.air.md_node(vec![Some(s_wg), Some(v_wg)]);
                self.air.finish_stage_metadata("air.mesh", vec![Some(entry_md), Some(empty), Some(arg_node), Some(wg_node)]);
            }
            StageKind::Compute => unreachable!(),
        }
    }
}
