//! Fused Direct-AIR Mesh Shader lowering for geometry-emulated vertex shaders
//! (`rectangle_gs` and `conservative_gs`).
//!
//! Lowers an input-layout-free DXIL Vertex shader directly into a single-stage
//! `StageKind::Mesh` shader (`threads = [24, 1, 1]`, `PRIMS_PER_TG = 8`,
//! `max_vertices = 32`, `max_primitives = 16`), keeping 100% of geometry
//! emulation on the Direct-AIR path without `libmetalirconverter.dylib`.

use std::collections::HashMap;

use super::super::bitcode::{
    AirModule, BinOp, CastOp, Op as AirOp, Term as AirTerm, Ty as AirTy, V as AirV,
};
use super::super::metallib::StageKind;
use super::super::TopAbSlot;
use super::graphics::{GfxInMeta, GfxInput, GfxOutMeta, GfxOutput, GfxState};
use super::{LowerCtx, MappedVal, StageUsage};
use crate::emit::bitcode::{
    Const as DxConst, Module as DxModule, Op as DxOp, Term as DxTerm,
    TypeDef as DxTypeDef, V as DxV,
};
use crate::emit::container::SigElement;
use crate::emit::rect::{CONSERVATIVE_MARGIN, Culled};

/// Geometry expansion mode fused directly into the vertex->mesh Direct-AIR shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusedGeom {
    Rectangle,
    /// Rectangles completed by the vertex program itself, a plain vertex stage for a triangle list of six
    /// vertices for every three of the title's (`emit::bitcode::rect_vertices`): no mesh program.
    RectangleVertices,
    Conservative { culled: Culled, ccw: bool, layers: u32 },
}

const PRIMS_PER_TG: u32 = 8;
const THREADS_PER_TG: u32 = PRIMS_PER_TG * 3; // 24
const MAX_VERTS: u32 = PRIMS_PER_TG * 4; // 32
const MAX_PRIMS: u32 = PRIMS_PER_TG * 2; // 16

fn sem_name(el: &SigElement) -> String {
    format!("{}{}", el.name.to_ascii_lowercase(), el.index)
}

fn type_name_for(comp: u8, cols: u8) -> Option<&'static str> {
    match (comp, cols) {
        (9, 1) => Some("float"),
        (9, 2) => Some("float2"),
        (9, 3) => Some("float3"),
        (9, 4) => Some("float4"),
        (4, 1) => Some("int"),
        (4, 2) => Some("int2"),
        (4, 3) => Some("int3"),
        (4, 4) => Some("int4"),
        (5, 1) => Some("uint"),
        (5, 2) => Some("uint2"),
        (5, 3) => Some("uint3"),
        (5, 4) => Some("uint4"),
        _ => None,
    }
}

fn emit_vec(air: &mut AirModule, ab: usize, ety: AirTy, vals: &[AirV]) -> AirV {
    if vals.len() == 1 {
        return vals[0];
    }
    let vty = air.vec(vals.len() as u32, ety);
    let mut acc = air.c_undef(vty);
    for (k, &v) in vals.iter().enumerate() {
        let ck = air.c_i32(k as i32);
        acc = air.emit(ab, vty, AirOp::InsertElement { vec: acc, elt: v, idx: ck });
    }
    acc
}

fn emit_mesh_out_write(
    air: &mut AirModule,
    ab: usize,
    mesh_out: AirV,
    mesh_p7: AirTy,
    i32_ty: AirTy,
    f32_ty: AirTy,
    void_ty: AirTy,
    vidx: AirV,
    is_pos: bool,
    is_int: bool,
    attr_idx: Option<u32>,
    vals: &[AirV],
) {
    if is_pos {
        let v4_ty = air.vec(4, f32_ty);
        let v4 = emit_vec(air, ab, f32_ty, vals);
        let fn_id = air.declare_fn("air.set_position_mesh", void_ty, vec![mesh_p7, i32_ty, v4_ty], 1);
        air.emit(ab, void_ty, AirOp::Call { func: fn_id, args: vec![mesh_out, vidx, v4] });
        return;
    }
    let ai = air.c_u32(attr_idx.expect("non-position output must have attr_idx"));
    let ety = if is_int { i32_ty } else { f32_ty };
    let vty = if vals.len() == 1 { ety } else { air.vec(vals.len() as u32, ety) };
    let name = match (is_int, vals.len()) {
        (false, 1) => "air.set_vertex_data_mesh.f32",
        (false, 2) => "air.set_vertex_data_mesh.v2f32",
        (false, 3) => "air.set_vertex_data_mesh.v3f32",
        (false, 4) => "air.set_vertex_data_mesh.v4f32",
        (true, 1) => "air.set_vertex_data_mesh.i32",
        (true, 2) => "air.set_vertex_data_mesh.v2i32",
        (true, 3) => "air.set_vertex_data_mesh.v3i32",
        (true, 4) => "air.set_vertex_data_mesh.v4i32",
        _ => unreachable!(),
    };
    let v = emit_vec(air, ab, ety, vals);
    let fn_id = air.declare_fn(name, void_ty, vec![mesh_p7, i32_ty, i32_ty, vty], 1);
    air.emit(ab, void_ty, AirOp::Call { func: fn_id, args: vec![mesh_out, ai, vidx, v] });
}

/// The vertex program `dx` made to complete its rectangles by itself
/// ([`FusedGeom::RectangleVertices`]), for the programs the mesh form takes.
pub(crate) fn rectangle_vertices_module(dx: &DxModule, inputs: &[SigElement], outputs: &[SigElement]) -> Option<DxModule> {
    if inputs.iter().any(|e| !matches!(e.kind, 1 | 2))
        || outputs.iter().any(|e| !matches!(e.kind, 0 | 3) || !matches!(e.comp, 4 | 5 | 9))
    {
        super::super::set_why("rect_vertices_signature");
        return None;
    }
    let position = outputs.iter().position(|e| e.kind == 3 && e.comp == 9 && e.cols >= 2)?;
    let Some(vertex) = inputs.iter().position(|e| e.kind == 1) else {
        super::super::set_why("rect_vertices_no_vertex_id");
        return None;
    };
    let made_of: Vec<_> = outputs
        .iter()
        .enumerate()
        .map(|(id, e)| crate::emit::bitcode::rect_vertices::Output { id: id as u32, cols: e.cols, float: e.comp == 9 })
        .collect();
    let mut m = dx.clone();
    match m.complete_rectangles(vertex as u32, &made_of, position) {
        Ok(()) => Some(m),
        Err(why) => {
            super::super::set_why(why);
            None
        }
    }
}

/// Lowers an input-layout-free Vertex `DxModule` fused with `Rectangle` or
/// `Conservative` geometry expansion directly into a `StageKind::Mesh` AIR 2.7 module.
pub(crate) fn lower_fused_geom_mesh(
    dx: &DxModule,
    inputs: &[SigElement],
    outputs: &[SigElement],
    top_ab_slots: &[TopAbSlot],
    bounds_check: bool,
    geom: FusedGeom,
) -> Option<(Vec<u8>, String)> {
    // Only input-layout-free vertex shaders (`SV_VertexID` / `SV_InstanceID`) are eligible.
    if inputs.iter().any(|e| !matches!(e.kind, 1 | 2)) {
        super::super::set_why("fused_geom_has_vertex_inputs");
        return None;
    }
    if outputs.iter().any(|e| !matches!(e.kind, 0 | 3) || !matches!(e.comp, 4 | 5 | 9)) {
        super::super::set_why("fused_geom_unsupported_output_kind");
        return None;
    }
    let pos_idx = outputs.iter().position(|e| e.kind == 3 && e.comp == 9)?;
    match geom {
        FusedGeom::RectangleVertices => return None, // `rectangle_vertices_module`
        FusedGeom::Rectangle if outputs[pos_idx].cols < 2 => return None,
        FusedGeom::Conservative { layers, .. } if outputs[pos_idx].cols != 4 || layers > 1 => {
            // Layered conservative grid stays conservative until RT array index mesh output is wired.
            if layers > 1 {
                super::super::set_why("fused_geom_conservative_layers");
            }
            return None;
        }
        _ => {}
    }
    // Check Metal mesh output limit for 32 vertices / 16 primitives.
    let v_bytes = crate::emit::mesh_size::struct_bytes(outputs);
    if crate::emit::mesh_size::total_bytes(v_bytes, 0, MAX_VERTS, MAX_PRIMS)
        > crate::emit::METAL_MESH_OUTPUT_BYTES
    {
        super::super::set_why("fused_geom_payload_gt_32k");
        return None;
    }

    let plan = dx.air_plan();
    if plan.layout.is_empty() {
        return None;
    }
    let has_uses = dx.air_inst_used(&plan);
    let dx_blocks = dx.air_blocks();
    let dx_insts = dx.air_insts();
    let dx_funcs = dx.air_funcs();
    let dx_consts = dx.air_consts();
    let dx_types = dx.air_types();

    let mut usage = StageUsage::default();
    for &dx_bi in &plan.layout {
        for &ii in &dx_blocks[dx_bi].body {
            if !plan.live[ii as usize] {
                continue;
            }
            if let DxOp::Call(fi, args) = &dx_insts[ii as usize].op {
                match dx_funcs[*fi as usize].name.as_str() {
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
                    "dx.op.barrier" => {
                        if let Some(m) = args.get(1).and_then(|&v| match v {
                            DxV::Const(ci) => match dx_consts[ci as usize].1 {
                                DxConst::Int(n) => Some(n as u32),
                                _ => None,
                            },
                            _ => None,
                        }) && (m & 1) != 0
                        {
                            super::super::set_why("fused_geom_vs_wg_barrier");
                            return None;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let mut root_ptrs = HashMap::new();
    let mut static_samplers_off = None;
    let mut user_data_dwords = 0u32;
    for &slot in top_ab_slots {
        match slot {
            super::super::TopAbSlot::RootPtr { kind, space, register, byte_offset } => {
                root_ptrs.insert((kind, space, register), byte_offset);
            }
            super::super::TopAbSlot::StaticSamplersTable { byte_offset } => {
                static_samplers_off = Some(byte_offset);
            }
            super::super::TopAbSlot::UserData { dwords } => {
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
    let i32_p3 = air.ptr(i32_ty, 3);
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
    let mesh_s = air.opaque("struct._mesh_t");
    let mesh_p7 = air.ptr(mesh_s, 7);

    // Entry signature: tg_id, tid_in_tg, [top_ab], [res_heap], [smp_heap], gargs(buf4), draw_info(buf5), mesh_out, [lane_index]
    let mut params = Vec::new();
    let mut push = |ty: AirTy| -> (u32, AirV) {
        let i = params.len() as u32;
        params.push(ty);
        (i, AirV::Arg(i))
    };
    let (tg_id_idx, arg_tg_id) = push(v3i32_ty);
    let (tid_idx, arg_tid) = push(i32_ty);
    let (top_ab_idx, arg_top_ab) = if usage.top_ab { let (i, v) = push(top_ab_p); (Some(i), Some(v)) } else { (None, None) };
    let (res_heap_idx, arg_res_heap) = if usage.res_heap { let (i, v) = push(res_heap_p); (Some(i), Some(v)) } else { (None, None) };
    let (smp_heap_idx, arg_smp_heap) = if usage.smp_heap { let (i, v) = push(smp_heap_p); (Some(i), Some(v)) } else { (None, None) };
    let (gargs_idx, arg_gargs) = push(i32_p2);
    let (dinfo_idx, arg_dinfo) = push(i8_p2);
    let (mesh_out_idx, arg_mesh_out) = push(mesh_p7);
    let (lane_idx, arg_lane_index) = if usage.lane_index { let (i, v) = push(i32_ty); (Some(i), Some(v)) } else { (None, None) };
    air.define_entry("main", params);

    // Map DXIL types -> AIR types.
    let mut ty_map: Vec<Option<AirTy>> = vec![None; dx_types.len()];
    for (idx, td) in dx_types.iter().enumerate() {
        ty_map[idx] = match td {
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
    }

    let mut global_map: Vec<Option<AirV>> = vec![None; dx.air_globals().len()];
    for (idx, g) in dx.air_globals().iter().enumerate() {
        if g.space == 3 && g.init.is_none() {
            let vty = ty_map[g.ty.0 as usize]?;
            let AirV::Const(ci) = air.c_undef(vty) else { unreachable!() };
            global_map[idx] = Some(air.add_global(&g.name, vty, 3, Some(ci), true, 2));
        } else if let Some(init_ci) = g.init {
            let vty = ty_map[g.ty.0 as usize]?;
            if let Some(air_init) = super::lower_const_to_air(&mut air, dx_consts, dx_types, &ty_map, init_ci) {
                global_map[idx] = Some(air.add_const_global(&g.name, vty, 2, air_init, true, 2));
            }
        }
    }

    // Build output descriptors & LDS staging array `[24 * total_scalars x i32]`.
    let mut total_scalars = 0u32;
    let mut out_descs: Vec<(u32, u8, bool, bool, Option<u32>, u32)> = Vec::with_capacity(outputs.len());
    let mut out_elems = Vec::with_capacity(outputs.len());
    let mut attr_next = 0u32;
    for (sig_id, el) in outputs.iter().enumerate() {
        let is_pos = el.kind == 3;
        let is_int = el.comp != 9;
        let tname = type_name_for(el.comp, el.cols)?;
        let attr = if is_pos {
            None
        } else {
            let a = attr_next;
            attr_next += 1;
            Some(a)
        };
        out_descs.push((sig_id as u32, el.cols, is_pos, is_int, attr, total_scalars));
        total_scalars += u32::from(el.cols);
        out_elems.push(GfxOutMeta {
            kind: el.kind,
            index: el.index,
            semantic: sem_name(el),
            type_name: tname.to_owned(),
            mesh_attr: attr,
        });
    }
    let lds_ty = air.array(THREADS_PER_TG * total_scalars.max(1), i32_ty);
    let AirV::Const(lds_undef) = air.c_undef(lds_ty) else { unreachable!() };
    let lds_ptr = air.add_global("hayt_geom_lds", lds_ty, 3, Some(lds_undef), true, 2);

    // Block layout:
    //   0: prologue_ab (allocas, computes vid/iid/active, loads index buffer if indexed)
    //   1..=N: VS blocks from `plan.layout`
    //   N+1: post_vs_ab (active threads spill VS output slots to LDS, all meet at barrier)
    //   N+2: set_count_ab (tid == 0 -> air.set_primitive_count_mesh)
    //   N+3: after_count_ab (if tid < active_prims -> expand_ab else done_ab)
    //   N+4: expand_ab (expands triangle p into 4 verts + 2 tris)
    //   N+5: done_ab (ret void)
    let prologue_ab = air.add_block();
    // Allocate index-load blocks BEFORE VS blocks so block IDs follow strict
    // topological dominance order (AirModule::write forbids forward non-phi refs).
    let load_vid_ab = air.add_block();
    let idx_u16_ab = air.add_block();
    let idx_not16_ab = air.add_block();
    let idx_u32_ab = air.add_block();
    let idx_lin_ab = air.add_block();
    let vid_ready_ab = air.add_block();
    let mut bb_map: Vec<Option<usize>> = vec![None; dx_blocks.len()];
    for &dx_bi in &plan.layout {
        bb_map[dx_bi] = Some(air.add_block());
    }
    let vs_entry_ab = bb_map[plan.layout[0]]?;
    let post_vs_ab = air.add_block();

    // Allocate VS output component slots in prologue_ab (zero-initialized).
    let c0 = air.c_i32(0);
    let c1 = air.c_i32(1);
    let c2 = air.c_i32(2);
    let c3 = air.c_i32(3);
    let c8 = air.c_i32(8);
    let c8_i64 = air.c_i64(8);
    let mut gfx_outputs = HashMap::new();
    for &(sig_id, cols, is_pos, is_int, _, _) in &out_descs {
        let comp_ty = if is_int { i32_ty } else { f32_ty };
        let ptr_ty = air.ptr(comp_ty, 0);
        let zero = if is_int { air.c_i32(0) } else { air.c_f32(0) };
        let mut slot_ptrs = Vec::with_capacity(usize::from(cols));
        for _ in 0..cols {
            let slot = air.emit(prologue_ab, ptr_ty, AirOp::Alloca { value_ty: comp_ty, size_ty: i32_ty, size: c1, align_log2: 2 });
            air.emit(prologue_ab, void_ty, AirOp::Store { ptr: slot, val: zero, align_log2: 2, volatile: false });
            slot_ptrs.push(slot);
        }
        gfx_outputs.insert(sig_id, GfxOutput { cols, is_pos, comp_ty, slot_ptrs, is_int, clip_base: None });
    }

    // Prologue: thread/primitive indices & active check.
    let tg_x = air.emit(prologue_ab, i32_ty, AirOp::ExtractElement { vec: arg_tg_id, idx: c0 });
    let tg_y = air.emit(prologue_ab, i32_ty, AirOp::ExtractElement { vec: arg_tg_id, idx: c1 });
    let prim_base = air.emit(prologue_ab, i32_ty, AirOp::Bin { op: BinOp::Mul, a: tg_x, b: c8, fast_math: 0 });
    let prim_local = air.emit(prologue_ab, i32_ty, AirOp::Bin { op: BinOp::UDiv, a: arg_tid, b: c3, fast_math: 0 });
    let corner = air.emit(prologue_ab, i32_ty, AirOp::Bin { op: BinOp::URem, a: arg_tid, b: c3, fast_math: 0 });
    let global_prim = air.emit(prologue_ab, i32_ty, AirOp::Bin { op: BinOp::Add, a: prim_base, b: prim_local, fast_math: 0 });
    let count = air.emit(prologue_ab, i32_ty, AirOp::Load { ptr: arg_gargs, align_log2: 2, volatile: false });
    let total_prims = air.emit(prologue_ab, i32_ty, AirOp::Bin { op: BinOp::UDiv, a: count, b: c3, fast_math: 0 });
    let active = air.emit(prologue_ab, i1_ty, AirOp::Cmp { pred: 36, a: global_prim, b: total_prims }); // ICMP_ULT

    // Compute vid / iid (placed inside active branch for safe index buffer loads).
    let vid_slot = air.emit(prologue_ab, i32_p0, AirOp::Alloca { value_ty: i32_ty, size_ty: i32_ty, size: c1, align_log2: 2 });
    air.emit(prologue_ab, void_ty, AirOp::Store { ptr: vid_slot, val: c0, align_log2: 2, volatile: false });
    air.terminate(prologue_ab, AirTerm::CondBr(active, load_vid_ab, post_vs_ab));

    // load_vid_ab: read gargs[2] (first/first_idx) & draw_info.index_type (+0 u16).
    let first_p = air.emit(load_vid_ab, i32_p2, AirOp::Gep { inbounds: true, pointee: i32_ty, ptr: arg_gargs, indices: vec![c2] });
    let first_v = air.emit(load_vid_ab, i32_ty, AirOp::Load { ptr: first_p, align_log2: 2, volatile: false });
    let gp3 = air.emit(load_vid_ab, i32_ty, AirOp::Bin { op: BinOp::Mul, a: global_prim, b: c3, fast_math: 0 });
    let raw_v = air.emit(load_vid_ab, i32_ty, AirOp::Bin { op: BinOp::Add, a: gp3, b: corner, fast_math: 0 });
    let lin_v = air.emit(load_vid_ab, i32_ty, AirOp::Bin { op: BinOp::Add, a: first_v, b: raw_v, fast_math: 0 });
    let lin64 = air.emit(load_vid_ab, i64_ty, AirOp::Cast { op: CastOp::ZExt, v: lin_v });
    let i16_p2_loc = air.ptr(i16_ty, 2);
    let idx_ty_p = air.emit(load_vid_ab, i16_p2_loc, AirOp::Cast { op: CastOp::Bitcast, v: arg_dinfo });
    let idx_ty16 = air.emit(load_vid_ab, i16_ty, AirOp::Load { ptr: idx_ty_p, align_log2: 1, volatile: false });
    let c1_16 = air.c_i16(1);
    let c2_16 = air.c_i16(2);
    let is_u16 = air.emit(load_vid_ab, i1_ty, AirOp::Cmp { pred: 32, a: idx_ty16, b: c1_16 });
    air.terminate(load_vid_ab, AirTerm::CondBr(is_u16, idx_u16_ab, idx_not16_ab));

    let load_ib_ptr = |air: &mut AirModule, ab: usize| -> AirV {
        let ib_i8 = air.emit(ab, i8_p2, AirOp::Gep { inbounds: true, pointee: i8_ty, ptr: arg_dinfo, indices: vec![c8_i64] });
        let i64_p2 = air.ptr(i64_ty, 2);
        let ib_slot = air.emit(ab, i64_p2, AirOp::Cast { op: CastOp::Bitcast, v: ib_i8 });
        let ib_addr = air.emit(ab, i64_ty, AirOp::Load { ptr: ib_slot, align_log2: 3, volatile: false });
        air.emit(ab, i8_p1, AirOp::Cast { op: CastOp::IntToPtr, v: ib_addr })
    };
    // u16 index fetch
    let ib16_base = load_ib_ptr(&mut air, idx_u16_ab);
    let ib16_p = air.emit(idx_u16_ab, i16_p1, AirOp::Cast { op: CastOp::Bitcast, v: ib16_base });
    let ib16_el = air.emit(idx_u16_ab, i16_p1, AirOp::Gep { inbounds: false, pointee: i16_ty, ptr: ib16_p, indices: vec![lin64] });
    let val16 = air.emit(idx_u16_ab, i16_ty, AirOp::Load { ptr: ib16_el, align_log2: 1, volatile: false });
    let vid16 = air.emit(idx_u16_ab, i32_ty, AirOp::Cast { op: CastOp::ZExt, v: val16 });
    air.emit(idx_u16_ab, void_ty, AirOp::Store { ptr: vid_slot, val: vid16, align_log2: 2, volatile: false });
    air.terminate(idx_u16_ab, AirTerm::Br(vid_ready_ab));

    let is_u32 = air.emit(idx_not16_ab, i1_ty, AirOp::Cmp { pred: 32, a: idx_ty16, b: c2_16 });
    air.terminate(idx_not16_ab, AirTerm::CondBr(is_u32, idx_u32_ab, idx_lin_ab));

    // u32 index fetch
    let ib32_base = load_ib_ptr(&mut air, idx_u32_ab);
    let ib32_p = air.emit(idx_u32_ab, i32_p1, AirOp::Cast { op: CastOp::Bitcast, v: ib32_base });
    let ib32_el = air.emit(idx_u32_ab, i32_p1, AirOp::Gep { inbounds: false, pointee: i32_ty, ptr: ib32_p, indices: vec![lin64] });
    let vid32 = air.emit(idx_u32_ab, i32_ty, AirOp::Load { ptr: ib32_el, align_log2: 2, volatile: false });
    air.emit(idx_u32_ab, void_ty, AirOp::Store { ptr: vid_slot, val: vid32, align_log2: 2, volatile: false });
    air.terminate(idx_u32_ab, AirTerm::Br(vid_ready_ab));

    // non-indexed: D3D12 SV_VertexID is 0-based (matches graphics.rs subtracting base_vertex).
    air.emit(idx_lin_ab, void_ty, AirOp::Store { ptr: vid_slot, val: raw_v, align_log2: 2, volatile: false });
    air.terminate(idx_lin_ab, AirTerm::Br(vid_ready_ab));

    let vid_val = air.emit(vid_ready_ab, i32_ty, AirOp::Load { ptr: vid_slot, align_log2: 2, volatile: false });
    air.terminate(vid_ready_ab, AirTerm::Br(vs_entry_ab));

    let mut gfx_inputs = HashMap::new();
    for (sig_id, el) in inputs.iter().enumerate() {
        let arg = if el.kind == 1 { vid_val } else { tg_y };
        gfx_inputs.insert(
            sig_id as u32,
            GfxInput { arg, sys_kind: el.kind, cols: 1, is_scalar: true, comp_ty: i32_ty, is_i1: false },
        );
    }

    let gfx_state = GfxState {
        stage: StageKind::Vertex,
        inputs: gfx_inputs,
        outputs: gfx_outputs,
        ret_order: Vec::new(),
        ret_ty: None,
        arg_quad: None,
        arg_mesh_out: None,
        mesh_attr_idx: HashMap::new(),
        mesh_pending: HashMap::new(),
        lane_arg_idx: lane_idx,
        arg_base_vertex: Some(c0),
        arg_base_instance: Some(c0),
        top_ab_idx,
        res_heap_idx,
        smp_heap_idx,
        rog_anchor_idx: None,
        arg_rog_anchor: None,
        vid_idx: None,
        iid_idx: None,
        bv_idx: None,
        bi_idx: None,
        quad_idx: None,
        tg_id_idx: Some(tg_id_idx),
        tid_in_tg_idx: Some(tid_idx),
        lid_idx: None,
        gid_idx: None,
        mesh_out_idx: Some(mesh_out_idx),
        clip_outputs: Vec::new(),
        clip_total: 0,
        extra_json: String::new(),
        out_elems,
        in_elems: Vec::<GfxInMeta>::new(),
        max_threads: THREADS_PER_TG,
        mesh_max_v: MAX_VERTS,
        mesh_max_p: MAX_PRIMS,
        dual_source: false,
    };

    // Fused geometry-to-mesh shaders emit positions: omit binop fast-math flags
    // so cross-pass depth/color evaluation stays invariant while `air::opt` keeps them.
    let opt_fast_math = if dx.air_fast_math() != 0 { 0xf8 } else { 0 };
    let fast_math = 0;
    air.fast_math = false;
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
        entry_ab: vs_entry_ab, // hoisted loads live inside `active` branch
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
        arg_lid: None,
        arg_tg_id: Some(arg_tg_id),
        arg_gid: None,
        arg_tid_in_tg: Some(arg_tid),
        arg_top_ab,
        arg_res_heap,
        arg_smp_heap,
        arg_lane_index,
        gfx: Some(gfx_state),
    };

    // Lower VS body using the exact shared instruction lowerer (via helper).
    let mut phi_nodes = Vec::new();
    for &dx_bi in &plan.layout {
        let ab = bb_map[dx_bi]?;
        for &ii in &dx_blocks[dx_bi].phis {
            if !plan.live[ii as usize] {
                continue;
            }
            let inst = &dx_insts[ii as usize];
            if matches!(inst.op, DxOp::Phi(_)) {
                let aty = ctx.ty_map[inst.ty.0 as usize]?;
                let phi = ctx.air.emit(ab, aty, AirOp::Phi(Vec::new()));
                ctx.inst_map[ii as usize] = Some(MappedVal::Val(phi));
                phi_nodes.push((dx_bi, ii, phi));
            }
        }
    }

    let mut bb_exit: Vec<usize> = (0..ctx.air.blocks.len()).collect();
    for &dx_bi in &plan.layout {
        ctx.cur_dx_bb = dx_bi;
        let orig_ab = bb_map[dx_bi]?;
        let mut ab = orig_ab;
        for &ii in &dx_blocks[dx_bi].body {
            if !plan.live[ii as usize] {
                continue;
            }
            let inst = &dx_insts[ii as usize];
            let mapped = super::lower_one_inst(&mut ctx, &mut ab, ii, inst, &has_uses, dx_insts, dx_funcs, dx_types)?;
            ctx.inst_map[ii as usize] = Some(mapped);
        }
        let term = match plan.terms[dx_bi]? {
            DxTerm::Ret => AirTerm::Br(post_vs_ab),
            DxTerm::Br(t) => AirTerm::Br(bb_map[plan.layout[plan.target_pos[t] as usize]]?),
            DxTerm::CondBr(c, t, f) => {
                let cc = ctx.val_of(c)?;
                AirTerm::CondBr(
                    cc,
                    bb_map[plan.layout[plan.target_pos[t] as usize]]?,
                    bb_map[plan.layout[plan.target_pos[f] as usize]]?,
                )
            }
        };
        ctx.air.terminate(ab, term);
        bb_exit[orig_ab] = ab;
    }

    for (dx_bi, ii, phi) in phi_nodes {
        let DxOp::Phi(incoming) = &dx_insts[ii as usize].op else { continue };
        let mut pairs = Vec::with_capacity(incoming.len());
        for &(v, pred_bb) in incoming.iter().filter(|&&(_, pb)| plan.edge_fast(pb, dx_bi)) {
            let av = ctx.val_of(v)?;
            pairs.push((av, bb_exit[bb_map[plan.layout[plan.src_pos[pred_bb] as usize]]?]));
        }
        ctx.air.set_phi_incoming(phi, pairs);
    }

    // post_vs_ab: copy VS output allocas into LDS (zeroed for inactive threads via prologue init).
    let lds_base_i32 = ctx.air.emit(post_vs_ab, i32_p3, AirOp::Cast { op: CastOp::Bitcast, v: lds_ptr });
    let sc_stride = ctx.air.c_u32(total_scalars.max(1));
    let my_base = ctx.air.emit(post_vs_ab, i32_ty, AirOp::Bin { op: BinOp::Mul, a: arg_tid, b: sc_stride, fast_math: 0 });
    for &(sig_id, cols, _, is_int, _, scalar_off) in &out_descs {
        let slot_ptrs = ctx.gfx.as_ref()?.outputs.get(&sig_id)?.slot_ptrs.clone();
        for c_i in 0..usize::from(cols) {
            let p = slot_ptrs[c_i];
            let v = if is_int {
                ctx.air.emit(post_vs_ab, i32_ty, AirOp::Load { ptr: p, align_log2: 2, volatile: false })
            } else {
                let fv = ctx.air.emit(post_vs_ab, f32_ty, AirOp::Load { ptr: p, align_log2: 2, volatile: false });
                ctx.air.emit(post_vs_ab, i32_ty, AirOp::Cast { op: CastOp::Bitcast, v: fv })
            };
            let off_k = ctx.air.c_u32(scalar_off + c_i as u32);
            let idx = ctx.air.emit(post_vs_ab, i32_ty, AirOp::Bin { op: BinOp::Add, a: my_base, b: off_k, fast_math: 0 });
            let idx64 = ctx.air.emit(post_vs_ab, i64_ty, AirOp::Cast { op: CastOp::ZExt, v: idx });
            let dst = ctx.air.emit(post_vs_ab, i32_p3, AirOp::Gep { inbounds: false, pointee: i32_ty, ptr: lds_base_i32, indices: vec![idx64] });
            ctx.air.emit(post_vs_ab, void_ty, AirOp::Store { ptr: dst, val: v, align_log2: 2, volatile: false });
        }
    }

    // Convergent threadgroup barrier so every primitive sees all 3 corners.
    let wg_bar = ctx.air.declare_fn("air.wg.barrier", void_ty, vec![i32_ty, i32_ty], 2);
    ctx.air.emit(post_vs_ab, void_ty, AirOp::Call { func: wg_bar, args: vec![c2, c1] });

    // active_prims = min(8, total_prims > prim_base ? total_prims - prim_base : 0)
    let has_rem = ctx.air.emit(post_vs_ab, i1_ty, AirOp::Cmp { pred: 34, a: total_prims, b: prim_base }); // ICMP_UGT
    let rem_raw = ctx.air.emit(post_vs_ab, i32_ty, AirOp::Bin { op: BinOp::Sub, a: total_prims, b: prim_base, fast_math: 0 });
    let rem = ctx.air.emit(post_vs_ab, i32_ty, AirOp::Select { cond: has_rem, t: rem_raw, f: c0 });
    let umin_f = ctx.air.declare_fn("llvm.umin.i32", i32_ty, vec![i32_ty, i32_ty], 3);
    let active_prims = ctx.air.emit(post_vs_ab, i32_ty, AirOp::Call { func: umin_f, args: vec![rem, c8] });
    let is_t0 = ctx.air.emit(post_vs_ab, i1_ty, AirOp::Cmp { pred: 32, a: arg_tid, b: c0 });

    let set_cnt_ab = ctx.air.add_block();
    let after_cnt_ab = ctx.air.add_block();
    let expand_ab = ctx.air.add_block();
    let done_ab = ctx.air.add_block();
    ctx.air.terminate(post_vs_ab, AirTerm::CondBr(is_t0, set_cnt_ab, after_cnt_ab));

    let out_prim_cnt = ctx.air.emit(set_cnt_ab, i32_ty, AirOp::Bin { op: BinOp::Mul, a: active_prims, b: c2, fast_math: 0 });
    let set_pc = ctx.air.declare_fn("air.set_primitive_count_mesh", void_ty, vec![mesh_p7, i32_ty], 1);
    ctx.air.emit(set_cnt_ab, void_ty, AirOp::Call { func: set_pc, args: vec![arg_mesh_out, out_prim_cnt] });
    ctx.air.terminate(set_cnt_ab, AirTerm::Br(after_cnt_ab));

    let do_expand = ctx.air.emit(after_cnt_ab, i1_ty, AirOp::Cmp { pred: 36, a: arg_tid, b: active_prims });
    ctx.air.terminate(after_cnt_ab, AirTerm::CondBr(do_expand, expand_ab, done_ab));

    // Helper: load corner c (0..3) output scalar off as i32 or f32.
    let load_corner = |air: &mut AirModule, p_idx: AirV, corner_k: u32, scalar_i: u32, as_int: bool| -> AirV {
        let t_base = air.emit(expand_ab, i32_ty, AirOp::Bin { op: BinOp::Mul, a: p_idx, b: c3, fast_math: 0 });
        let ck = air.c_u32(corner_k);
        let t_id = air.emit(expand_ab, i32_ty, AirOp::Bin { op: BinOp::Add, a: t_base, b: ck, fast_math: 0 });
        let row = air.emit(expand_ab, i32_ty, AirOp::Bin { op: BinOp::Mul, a: t_id, b: sc_stride, fast_math: 0 });
        let si = air.c_u32(scalar_i);
        let idx = air.emit(expand_ab, i32_ty, AirOp::Bin { op: BinOp::Add, a: row, b: si, fast_math: 0 });
        let idx64 = air.emit(expand_ab, i64_ty, AirOp::Cast { op: CastOp::ZExt, v: idx });
        let ptr = air.emit(expand_ab, i32_p3, AirOp::Gep { inbounds: false, pointee: i32_ty, ptr: lds_base_i32, indices: vec![idx64] });
        let iv = air.emit(expand_ab, i32_ty, AirOp::Load { ptr, align_log2: 2, volatile: false });
        if as_int { iv } else { air.emit(expand_ab, f32_ty, AirOp::Cast { op: CastOp::Bitcast, v: iv }) }
    };

    let c4 = ctx.air.c_i32(4);
    let c6 = ctx.air.c_i32(6);
    let v_base = ctx.air.emit(expand_ab, i32_ty, AirOp::Bin { op: BinOp::Mul, a: arg_tid, b: c4, fast_math: 0 });
    let i_base = ctx.air.emit(expand_ab, i32_ty, AirOp::Bin { op: BinOp::Mul, a: arg_tid, b: c6, fast_math: 0 });
    let set_idx_fn = ctx.air.declare_fn("air.set_index_mesh", void_ty, vec![mesh_p7, i32_ty, i8_ty], 1);
    let emit_tri_idx = |air: &mut AirModule, slot: i32, v: AirV| {
        let s = air.c_i32(slot);
        let idx = air.emit(expand_ab, i32_ty, AirOp::Bin { op: BinOp::Add, a: i_base, b: s, fast_math: 0 });
        let v8 = air.emit(expand_ab, i8_ty, AirOp::Cast { op: CastOp::Trunc, v });
        air.emit(expand_ab, void_ty, AirOp::Call { func: set_idx_fn, args: vec![arg_mesh_out, idx, v8] });
    };
    let v0_id = v_base;
    let v1_id = ctx.air.emit(expand_ab, i32_ty, AirOp::Bin { op: BinOp::Add, a: v_base, b: c1, fast_math: 0 });
    let v2_id = ctx.air.emit(expand_ab, i32_ty, AirOp::Bin { op: BinOp::Add, a: v_base, b: c2, fast_math: 0 });
    let v3_id = ctx.air.emit(expand_ab, i32_ty, AirOp::Bin { op: BinOp::Add, a: v_base, b: c3, fast_math: 0 });

    let pos_off = out_descs[pos_idx].5;
    let fm = ctx.fast_math;

    match geom {
        FusedGeom::RectangleVertices => return None,
        FusedGeom::Rectangle => {
            // Side lengths squared in XY to pick the right-angle corner (matches rect.rs).
            let pos_xy = [0u32, 1, 2].map(|k| [load_corner(&mut ctx.air, arg_tid, k, pos_off, false), load_corner(&mut ctx.air, arg_tid, k, pos_off + 1, false)]);
            let side_sq = |air: &mut AirModule, i: usize, j: usize| -> AirV {
                let dx = air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Sub, a: pos_xy[i][0], b: pos_xy[j][0], fast_math: fm });
                let dy = air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Sub, a: pos_xy[i][1], b: pos_xy[j][1], fast_math: fm });
                let xx = air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Mul, a: dx, b: dx, fast_math: fm });
                let yy = air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Mul, a: dy, b: dy, fast_math: fm });
                air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Add, a: xx, b: yy, fast_math: fm })
            };
            let d12 = side_sq(&mut ctx.air, 1, 2);
            let d20 = side_sq(&mut ctx.air, 2, 0);
            let d01 = side_sq(&mut ctx.air, 0, 1);
            // FCMP_OGT = 2
            let g1 = ctx.air.emit(expand_ab, i1_ty, AirOp::Cmp { pred: 2, a: d12, b: d20 });
            let g2 = ctx.air.emit(expand_ab, i1_ty, AirOp::Cmp { pred: 2, a: d12, b: d01 });
            let at0 = ctx.air.emit(expand_ab, i1_ty, AirOp::Bin { op: BinOp::And, a: g1, b: g2, fast_math: 0 });
            let g3 = ctx.air.emit(expand_ab, i1_ty, AirOp::Cmp { pred: 2, a: d01, b: d12 });
            let g4 = ctx.air.emit(expand_ab, i1_ty, AirOp::Cmp { pred: 2, a: d01, b: d20 });
            let at2 = ctx.air.emit(expand_ab, i1_ty, AirOp::Bin { op: BinOp::And, a: g3, b: g4, fast_math: 0 });
            let pick = |air: &mut AirModule, x0: AirV, x1: AirV, x2: AirV| -> AirV {
                let ty1 = air.value_ty(x1).expect("select operand type");
                let t = air.emit(expand_ab, ty1, AirOp::Select { cond: at2, t: x2, f: x1 });
                let ty0 = air.value_ty(x0).expect("select operand type");
                air.emit(expand_ab, ty0, AirOp::Select { cond: at0, t: x0, f: t })
            };

            // Emit original 3 corners (v0, v1, v2) and computed 4th corner (v3 = va + vb - vc for float, va for int).
            for &(_, cols, is_pos, is_int, attr, soff) in &out_descs {
                for k in 0..3u32 {
                    let vs: Vec<AirV> = (0..u32::from(cols)).map(|col| load_corner(&mut ctx.air, arg_tid, k, soff + col, is_int)).collect();
                    let vid = match k { 0 => v0_id, 1 => v1_id, _ => v2_id };
                    emit_mesh_out_write(&mut ctx.air, expand_ab, arg_mesh_out, mesh_p7, i32_ty, f32_ty, void_ty, vid, is_pos, is_int, attr, &vs);
                }
                let v3s: Vec<AirV> = (0..u32::from(cols))
                    .map(|col| {
                        let c0v = load_corner(&mut ctx.air, arg_tid, 0, soff + col, is_int);
                        let c1v = load_corner(&mut ctx.air, arg_tid, 1, soff + col, is_int);
                        let c2v = load_corner(&mut ctx.air, arg_tid, 2, soff + col, is_int);
                        let va = pick(&mut ctx.air, c2v, c0v, c1v);
                        if is_int {
                            va
                        } else {
                            let vb = pick(&mut ctx.air, c1v, c2v, c0v);
                            let vc = pick(&mut ctx.air, c0v, c1v, c2v);
                            let sum = ctx.air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Add, a: va, b: vb, fast_math: fm });
                            ctx.air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Sub, a: sum, b: vc, fast_math: fm })
                        }
                    })
                    .collect();
                emit_mesh_out_write(&mut ctx.air, expand_ab, arg_mesh_out, mesh_p7, i32_ty, f32_ty, void_ty, v3_id, is_pos, is_int, attr, &v3s);
            }

            // Triangle 0: (v0, v1, v2); Triangle 1: (va_id, vb_id, v3) matching rect.rs winding.
            let va_id = pick(&mut ctx.air, v2_id, v0_id, v1_id);
            let vb_id = pick(&mut ctx.air, v1_id, v2_id, v0_id);
            emit_tri_idx(&mut ctx.air, 0, v0_id);
            emit_tri_idx(&mut ctx.air, 1, v1_id);
            emit_tri_idx(&mut ctx.air, 2, v2_id);
            emit_tri_idx(&mut ctx.air, 3, va_id);
            emit_tri_idx(&mut ctx.air, 4, vb_id);
            emit_tri_idx(&mut ctx.air, 5, v3_id);
        }
        FusedGeom::Conservative { culled, ccw, .. } => {
            // Exact clip-plane bounds + culling + CONSERVATIVE_MARGIN (matches rect.rs:170-318).
            let f = |air: &mut AirModule, v: f32| air.c_f32(v.to_bits());
            let corners: [[AirV; 3]; 3] = [0u32, 1, 2].map(|k| [
                load_corner(&mut ctx.air, arg_tid, k, pos_off, false),
                load_corner(&mut ctx.air, arg_tid, k, pos_off + 1, false),
                load_corner(&mut ctx.air, arg_tid, k, pos_off + 3, false),
            ]);
            let eps = f(&mut ctx.air, 1.0e-4);
            let far = f(&mut ctx.air, 4.0);
            let near = f(&mut ctx.air, -4.0);
            let one = f(&mut ctx.air, 1.0);
            let fmin_fn = ctx.air.declare_fn("air.fast_fmin.f32", f32_ty, vec![f32_ty, f32_ty], 3);
            let fmax_fn = ctx.air.declare_fn("air.fast_fmax.f32", f32_ty, vec![f32_ty, f32_ty], 3);
            let front = corners.map(|p| ctx.air.emit(expand_ab, i1_ty, AirOp::Cmp { pred: 2, a: p[2], b: eps }));
            let mut low = [far, far];
            let mut high = [near, near];
            let widen = |air: &mut AirModule, at: [AirV; 2], when: AirV, low: &mut [AirV; 2], high: &mut [AirV; 2]| {
                for axis in 0..2 {
                    let v0 = air.emit(expand_ab, f32_ty, AirOp::Call { func: fmin_fn, args: vec![at[axis], far] });
                    let v1 = air.emit(expand_ab, f32_ty, AirOp::Call { func: fmax_fn, args: vec![v0, near] });
                    let lo = air.emit(expand_ab, f32_ty, AirOp::Select { cond: when, t: v1, f: far });
                    let hi = air.emit(expand_ab, f32_ty, AirOp::Select { cond: when, t: v1, f: near });
                    low[axis] = air.emit(expand_ab, f32_ty, AirOp::Call { func: fmin_fn, args: vec![low[axis], lo] });
                    high[axis] = air.emit(expand_ab, f32_ty, AirOp::Call { func: fmax_fn, args: vec![high[axis], hi] });
                }
            };
            for (p, &ahead) in corners.iter().zip(&front) {
                let w = ctx.air.emit(expand_ab, f32_ty, AirOp::Select { cond: ahead, t: p[2], f: one });
                let at = [
                    ctx.air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::SDiv, a: p[0], b: w, fast_math: fm }),
                    ctx.air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::SDiv, a: p[1], b: w, fast_math: fm }),
                ];
                widen(&mut ctx.air, at, ahead, &mut low, &mut high);
            }
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                let (p, q) = (corners[i], corners[j]);
                let crosses = ctx.air.emit(expand_ab, i1_ty, AirOp::Bin { op: BinOp::Xor, a: front[i], b: front[j], fast_math: 0 });
                let along0 = ctx.air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Sub, a: q[2], b: p[2], fast_math: fm });
                let along = ctx.air.emit(expand_ab, f32_ty, AirOp::Select { cond: crosses, t: along0, f: one });
                let to = ctx.air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Sub, a: eps, b: p[2], fast_math: fm });
                let t = ctx.air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::SDiv, a: to, b: along, fast_math: fm });
                let at = [0, 1].map(|axis| {
                    let d = ctx.air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Sub, a: q[axis], b: p[axis], fast_math: fm });
                    let dt = ctx.air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Mul, a: d, b: t, fast_math: fm });
                    let v = ctx.air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Add, a: p[axis], b: dt, fast_math: fm });
                    ctx.air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::SDiv, a: v, b: eps, fast_math: fm })
                });
                widen(&mut ctx.air, at, crosses, &mut low, &mut high);
            }
            let any = ctx.air.emit(expand_ab, i1_ty, AirOp::Bin { op: BinOp::Or, a: front[0], b: front[1], fast_math: 0 });
            let mut kept = ctx.air.emit(expand_ab, i1_ty, AirOp::Bin { op: BinOp::Or, a: any, b: front[2], fast_math: 0 });
            if culled != Culled::None {
                let minor = |air: &mut AirModule, i: usize, j: usize, a: usize, c: usize| -> AirV {
                    let x = air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Mul, a: corners[i][a], b: corners[j][c], fast_math: fm });
                    let y = air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Mul, a: corners[i][c], b: corners[j][a], fast_math: fm });
                    air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Sub, a: x, b: y, fast_math: fm })
                };
                let yw = minor(&mut ctx.air, 1, 2, 1, 2);
                let xw = minor(&mut ctx.air, 1, 2, 0, 2);
                let xy = minor(&mut ctx.air, 1, 2, 0, 1);
                let x = ctx.air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Mul, a: corners[0][0], b: yw, fast_math: fm });
                let y = ctx.air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Mul, a: corners[0][1], b: xw, fast_math: fm });
                let w = ctx.air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Mul, a: corners[0][2], b: xy, fast_math: fm });
                let d0 = ctx.air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Sub, a: x, b: y, fast_math: fm });
                let d = ctx.air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Add, a: d0, b: w, fast_math: fm });
                let zero = f(&mut ctx.air, 0.0);
                let pred = if ccw == (culled == Culled::Back) { 2 } else { 4 }; // OGT / OLT
                let shown = ctx.air.emit(expand_ab, i1_ty, AirOp::Cmp { pred, a: d, b: zero });
                kept = ctx.air.emit(expand_ab, i1_ty, AirOp::Bin { op: BinOp::And, a: kept, b: shown, fast_math: 0 });
            }
            let outside = f(&mut ctx.air, 2.0);
            for axis in 0..2 {
                let m = f(&mut ctx.air, CONSERVATIVE_MARGIN[axis]);
                let lo = ctx.air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Sub, a: low[axis], b: m, fast_math: fm });
                let hi = ctx.air.emit(expand_ab, f32_ty, AirOp::Bin { op: BinOp::Add, a: high[axis], b: m, fast_math: fm });
                low[axis] = ctx.air.emit(expand_ab, f32_ty, AirOp::Select { cond: kept, t: lo, f: outside });
                high[axis] = ctx.air.emit(expand_ab, f32_ty, AirOp::Select { cond: kept, t: hi, f: outside });
            }
            let half = f(&mut ctx.air, 0.5);
            let quads = [[low[0], low[1]], [high[0], low[1]], [low[0], high[1]], [high[0], high[1]]];
            let vids = [v0_id, v1_id, v2_id, v3_id];
            for &(_, cols, is_pos, is_int, attr, soff) in &out_descs {
                let flat: Vec<AirV> = if is_pos {
                    Vec::new()
                } else {
                    (0..u32::from(cols)).map(|col| load_corner(&mut ctx.air, arg_tid, 0, soff + col, is_int)).collect()
                };
                for (q, &vid) in quads.iter().zip(&vids) {
                    let vals = if is_pos { vec![q[0], q[1], half, one] } else { flat.clone() };
                    emit_mesh_out_write(&mut ctx.air, expand_ab, arg_mesh_out, mesh_p7, i32_ty, f32_ty, void_ty, vid, is_pos, is_int, attr, &vals);
                }
            }
            // Strip of 2 triangles: (0, 1, 2) and (2, 1, 3).
            emit_tri_idx(&mut ctx.air, 0, v0_id);
            emit_tri_idx(&mut ctx.air, 1, v1_id);
            emit_tri_idx(&mut ctx.air, 2, v2_id);
            emit_tri_idx(&mut ctx.air, 3, v2_id);
            emit_tri_idx(&mut ctx.air, 4, v1_id);
            emit_tri_idx(&mut ctx.air, 5, v3_id);
        }
    }

    ctx.air.terminate(expand_ab, AirTerm::Br(done_ab));
    ctx.air.terminate(done_ab, AirTerm::Ret);
    ctx.air.finalize_block_order();
    super::super::opt::optimise(&mut ctx.air, opt_fast_math);

    // Emit !air.mesh metadata with gargs (buffer 4) & draw_info (buffer 5).
    let empty = ctx.air.md_node(vec![]);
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
    let mk_buf = |air: &mut AirModule, idx: u32, loc: u32, name: &str| {
        let c_idx = air.c_u32(idx);
        let vi = air.md_val(i32_ty, c_idx);
        let c_loc = air.c_u32(loc);
        let vl = air.md_val(i32_ty, c_loc);
        let v1 = air.md_val(i32_ty, c1);
        let v2 = air.md_val(i32_ty, c2);
        let s_b = air.md_str("air.buffer");
        let s_loc = air.md_str("air.location_index");
        let s_rd = air.md_str("air.read");
        let s_as = air.md_str("air.address_space");
        let s_atn = air.md_str("air.arg_type_name");
        let s_tn = air.md_str(name);
        let s_an = air.md_str("air.arg_name");
        let s_nm = air.md_str(name);
        air.md_node(vec![
            Some(vi), Some(s_b), Some(s_loc), Some(vl), Some(v1), Some(s_rd),
            Some(s_as), Some(v2), Some(s_atn), Some(s_tn), Some(s_an), Some(s_nm),
        ])
    };
    let mk_ab = |air: &mut AirModule, idx: u32, loc: u32, name: &str| {
        let c_idx = air.c_u32(idx);
        let vi = air.md_val(i32_ty, c_idx);
        let c_loc = air.c_u32(loc);
        let vl = air.md_val(i32_ty, c_loc);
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

    let gfx = ctx.gfx.as_ref().unwrap();
    let out_elems = gfx.out_elems.clone();
    let mut vouts = Vec::with_capacity(out_elems.len());
    for o in out_elems.iter().filter(|o| o.kind == 3) {
        let s_pos = ctx.air.md_str("air.position");
        let s_atn = ctx.air.md_str("air.arg_type_name");
        let s_tn = ctx.air.md_str(&o.type_name);
        let s_an = ctx.air.md_str("air.arg_name");
        let s_nm = ctx.air.md_str(&o.semantic);
        vouts.push(Some(ctx.air.md_node(vec![Some(s_pos), Some(s_atn), Some(s_tn), Some(s_an), Some(s_nm)])));
    }
    for o in out_elems.iter().filter(|o| o.kind != 3) {
        let s_vd = ctx.air.md_str("air.mesh_vertex_data");
        let c_va = ctx.air.c_u32(o.mesh_attr.unwrap_or(0));
        let va = ctx.air.md_val(i32_ty, c_va);
        let s_u = ctx.air.md_str(&format!("user({})", o.semantic));
        let s_atn = ctx.air.md_str("air.arg_type_name");
        let s_tn = ctx.air.md_str(&o.type_name);
        let s_an = ctx.air.md_str("air.arg_name");
        let s_nm = ctx.air.md_str(&o.semantic);
        vouts.push(Some(ctx.air.md_node(vec![Some(s_vd), Some(va), Some(s_u), Some(s_atn), Some(s_tn), Some(s_an), Some(s_nm)])));
    }
    let vouts_n = ctx.air.md_node(vouts);
    let s_mti = ctx.air.md_str("air.mesh_type_info");
    let c_mv = ctx.air.c_u32(MAX_VERTS);
    let v_mv = ctx.air.md_val(i32_ty, c_mv);
    let c_mp = ctx.air.c_u32(MAX_PRIMS);
    let v_mp = ctx.air.md_val(i32_ty, c_mp);
    let s_tri = ctx.air.md_str("air.triangle");
    let mti = ctx.air.md_node(vec![Some(s_mti), Some(vouts_n), Some(empty), Some(v_mv), Some(v_mp), Some(s_tri)]);
    let c_mi = ctx.air.c_u32(mesh_out_idx);
    let v_mi = ctx.air.md_val(i32_ty, c_mi);
    let s_m = ctx.air.md_str("air.mesh");
    let s_atn = ctx.air.md_str("air.arg_type_name");
    let s_mtn = ctx.air.md_str(&format!("mesh<vertex_out_t,void,{MAX_VERTS},{MAX_PRIMS},triangle>"));
    let s_an = ctx.air.md_str("air.arg_name");
    let s_mn = ctx.air.md_str("output");
    let m_arg = ctx.air.md_node(vec![Some(v_mi), Some(s_m), Some(mti), Some(s_atn), Some(s_mtn), Some(s_an), Some(s_mn)]);

    let mut args_md = vec![
        Some(mk_sys(&mut ctx.air, tg_id_idx, "air.threadgroup_position_in_grid", "uint3", "tg_id")),
        Some(mk_sys(&mut ctx.air, tid_idx, "air.thread_index_in_threadgroup", "uint", "tindex")),
    ];
    if let Some(i) = top_ab_idx {
        args_md.push(Some(mk_ab(&mut ctx.air, i, 2, "struct.top_level_global_ab")));
    }
    if let Some(i) = res_heap_idx {
        args_md.push(Some(mk_ab(&mut ctx.air, i, 0, "struct.res_desc_heap_ab")));
    }
    if let Some(i) = smp_heap_idx {
        args_md.push(Some(mk_ab(&mut ctx.air, i, 1, "struct.smp_desc_heap_ab")));
    }
    args_md.push(Some(mk_buf(&mut ctx.air, gargs_idx, 4, "uint")));
    args_md.push(Some(mk_buf(&mut ctx.air, dinfo_idx, 5, "uchar")));
    args_md.push(Some(m_arg));
    if let Some(i) = lane_idx {
        args_md.push(Some(mk_sys(&mut ctx.air, i, "air.thread_index_in_simdgroup", "uint", "lane_index")));
    }
    let arg_node = ctx.air.md_node(args_md);
    let s_wg = ctx.air.md_str("air.max_work_group_size");
    let c_wg = ctx.air.c_u32(THREADS_PER_TG);
    let v_wg = ctx.air.md_val(i32_ty, c_wg);
    let wg_node = ctx.air.md_node(vec![Some(s_wg), Some(v_wg)]);
    let entry_fn_ty = ctx.air.entry_fn_ty();
    let entry_ptr_ty = ctx.air.ptr(entry_fn_ty, 0);
    let entry_md = ctx.air.md_val(entry_ptr_ty, AirV::Func(ctx.air.entry_func));
    ctx.air.finish_stage_metadata("air.mesh", vec![Some(entry_md), Some(empty), Some(arg_node), Some(wg_node)]);

    let extra_json = format!(
        ",\"state\":{{\"num_threads\":[{THREADS_PER_TG},1,1],\"geom_fused\":1}},\"heaps\":{}",
        usage.heap_mask()
    );
    let _ = StageKind::Mesh;
    Some((ctx.air.write(), extra_json))
}
