//! Direct SSA -> Apple AIR 2.7 / `MTLB` v2.8 backend (Phase 5 prototype, opt-in `HAYT_AIR_DIRECT=1`).
//!
//! Lowers eligible post-optimization compute `bitcode::Module` IR directly into
//! Apple AIR 2.7 bitcode wrapped in a minimal 248-byte `MTLB` v2.8 container and
//! a 16-byte `"HAIR"` envelope, bypassing both DXIL/DXBC serialization and
//! `libmetalirconverter.dylib` (including its global conversion lock).
//!
//! Any compute shader containing an unsupported instruction, binding kind, or
//! non-compute stage cleanly returns `None`, falling back to the standard DXIL -> MSC path.

pub mod bitcode;
pub mod lower;
pub mod metallib;
mod opt;

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

pub use lower::FusedGeom;
pub use metallib::HAIR_MAGIC;

/// Enables diagnostic fallback reason tracking (`HAYT_AIR_WHY=1`).
pub fn why_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAYT_AIR_WHY").as_deref() == Ok("1"))
}

static WHY_OK: Mutex<BTreeMap<String, usize>> = Mutex::new(BTreeMap::new());
static WHY_REJECT: Mutex<BTreeMap<(String, String), usize>> = Mutex::new(BTreeMap::new());

std::thread_local! {
    static LAST_WHY: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

pub(crate) fn clear_why() {
    if why_on() {
        LAST_WHY.with(|c| *c.borrow_mut() = None);
    }
}

pub(crate) fn set_why(reason: impl Into<String>) {
    if why_on() {
        LAST_WHY.with(|c| {
            let mut slot = c.borrow_mut();
            if slot.is_none() {
                *slot = Some(reason.into());
            }
        });
    }
}

fn take_why() -> String {
    LAST_WHY.with(|c| c.borrow_mut().take()).unwrap_or_else(|| "unknown".to_owned())
}

pub fn record_ok(stage: &'static str) {
    if why_on() {
        *WHY_OK.lock().unwrap_or_else(|e| e.into_inner()).entry(stage.to_owned()).or_default() += 1;
    }
}

pub fn record_reject(stage: &'static str, reason: String) {
    if why_on() {
        *WHY_REJECT
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry((stage.to_owned(), reason))
            .or_default() += 1;
    }
}

/// Prints per-stage Direct-AIR OK/reject totals and sorted fallback histogram to stderr.
pub fn dump_why_summary() {
    if !why_on() {
        return;
    }
    let ok = WHY_OK.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let rej = WHY_REJECT.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let mut rej_by_stage: BTreeMap<String, usize> = BTreeMap::new();
    for ((st, _), n) in &rej {
        *rej_by_stage.entry(st.clone()).or_default() += n;
    }
    eprintln!("=== HAYT_AIR_WHY SUMMARY ===");
    let mut stages: Vec<String> = ok.keys().chain(rej_by_stage.keys()).cloned().collect();
    stages.sort();
    stages.dedup();
    for st in stages {
        eprintln!(
            "  stage={st:<10} ok={:<6} reject={}",
            ok.get(&st).copied().unwrap_or(0),
            rej_by_stage.get(&st).copied().unwrap_or(0)
        );
    }
    let mut rows: Vec<_> = rej.into_iter().collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    eprintln!("--- REJECT HISTOGRAM ({} distinct reasons) ---", rows.len());
    for ((st, reason), n) in rows {
        eprintln!("  {n:>6}  [{st}] {reason}");
    }
}

/// Root descriptor kind for collision-free lookup inside `top_level_global_ab`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RootKind {
    Srv,
    Uav,
    Cbv,
}

/// Exact byte offset inside `top_level_global_ab` (`buffer(2)`) for a root
/// parameter bound to a compute shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopAbSlot {
    /// Root constants (`b0, space 0`), always starting at offset 0.
    UserData { dwords: u32 },
    /// Root descriptor pointer (`ptr addrspace(1)`) for `(kind, space, register)`.
    RootPtr { kind: RootKind, space: u32, register: u32, byte_offset: u32 },
    /// Static sampler table pointer (`u64` -> array of 24-byte `Entry` structs)
    /// placed at the very end of `top_level_global_ab` when static samplers exist.
    StaticSamplersTable { byte_offset: u32 },
}

/// Attempts to lower a post-opt compute `bitcode::Module` directly into a
/// `"HAIR"`-framed `MTLB` v2.8 payload. Returns `None` on any unsupported op
/// or binding so the caller falls back cleanly to DXIL -> MSC.
pub(crate) fn emit_compute_hair(
    m: &crate::emit::bitcode::Module,
    tg_size: [u32; 3],
    top_ab_slots: &[TopAbSlot],
    bounds_check: bool,
) -> Option<Vec<u8>> {
    clear_why();
    let Some((air_bc, extra_json)) =
        lower::lower_compute_module_with_meta(m, tg_size, top_ab_slots, bounds_check)
    else {
        record_reject("compute", take_why());
        return None;
    };
    record_ok("compute");
    let mtlb = metallib::build_mtlb(&air_bc, "main");
    Some(metallib::wrap_hair_for("main", metallib::StageKind::Compute, &extra_json, &mtlb))
}

/// Attempts to lower a post-opt graphics `bitcode::Module` (Vertex, Fragment,
/// or Mesh) directly into a `"HAIR"`-framed `MTLB` v2.8 payload.
pub(crate) fn emit_graphics_hair(
    m: &crate::emit::bitcode::Module,
    spec: &lower::GfxSpec<'_>,
    top_ab_slots: &[TopAbSlot],
    bounds_check: bool,
) -> Option<Vec<u8>> {
    clear_why();
    let st = match spec.stage {
        metallib::StageKind::Vertex => "vertex",
        metallib::StageKind::Fragment => "fragment",
        metallib::StageKind::Mesh => "mesh",
        metallib::StageKind::Compute => "compute",
    };
    let Some((air_bc, extra_json)) =
        lower::lower_graphics_module_opts(m, spec, top_ab_slots, bounds_check)
    else {
        record_reject(st, take_why());
        return None;
    };
    record_ok(st);
    let mtlb = metallib::build_mtlb_for(&air_bc, "main", spec.stage);
    Some(metallib::wrap_hair_for("main", spec.stage, &extra_json, &mtlb))
}

/// Attempts to lower an input-layout-free Vertex `bitcode::Module` fused with
/// `Rectangle` or `Conservative` geometry expansion directly into a `"HAIR"`
/// `MTLB` v2.8 mesh payload.
pub(crate) fn emit_fused_geom_hair(
    m: &crate::emit::bitcode::Module,
    inputs: &[crate::emit::container::SigElement],
    outputs: &[crate::emit::container::SigElement],
    top_ab_slots: &[TopAbSlot],
    bounds_check: bool,
    geom: FusedGeom,
) -> Option<Vec<u8>> {
    clear_why();
    if geom == FusedGeom::RectangleVertices {
        let Some(whole) = lower::rectangle_vertices_module(m, inputs, outputs) else {
            record_reject("rect_vertices", take_why());
            return None;
        };
        let spec = lower::GfxSpec {
            stage: metallib::StageKind::Vertex,
            inputs,
            outputs,
            prims: &[],
            mesh: None,
            threads: None,
            early_depth: false,
            dual_source: false,
            hair_order: false,
        };
        return emit_graphics_hair(&whole, &spec, top_ab_slots, bounds_check);
    }
    let Some((air_bc, extra_json)) =
        lower::lower_fused_geom_mesh(m, inputs, outputs, top_ab_slots, bounds_check, geom)
    else {
        record_reject("fused_geom", take_why());
        return None;
    };
    record_ok("fused_geom");
    let mtlb = metallib::build_mtlb_for(&air_bc, "main", metallib::StageKind::Mesh);
    Some(metallib::wrap_hair_for("main", metallib::StageKind::Mesh, &extra_json, &mtlb))
}

/// Extra memory-space / static-sampler flags matching `hayt-gpu`'s `layout::layout`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ComputeExtraSlots {
    pub memory: bool,
    pub memory_dirty: bool,
    pub view_addresses: bool,
    pub view_marks: bool,
    pub view_writes: bool,
    pub static_samplers: bool,
}

/// Builds canonical `TopAbSlot` layout matching `hayt-gpu`'s compute `StagePlan`
/// and `pipeline::layout::layout` exact order:
/// 1. `b0, space 0` user-data constants (`user_data_dwords`, 0-based)
/// 2. `root_cbvs`, `root_srvs`, `root_uavs` (`ROOT_CBV_SPACE = 1`, 8-byte aligned)
/// 3. `memory` (`t0, space 2`), `memory_dirty` (`u0, space 2`), `view_addresses` (`t1, space 2`)
/// 4. `view_marks` (`t2, space 2`), `view_writes` (`u1, space 2`)
/// 5. `StaticSamplersTable` pointer at the end when static samplers are present.
pub(crate) fn canonical_compute_top_ab(
    user_data_dwords: u32,
    root_cbvs: &[u8],
    root_srvs: &[u8],
    root_uavs: &[u8],
    extra: ComputeExtraSlots,
) -> Vec<TopAbSlot> {
    let mut slots = Vec::new();
    let mut off = 0u32;
    if user_data_dwords > 0 {
        slots.push(TopAbSlot::UserData { dwords: user_data_dwords });
        off = user_data_dwords.saturating_mul(4);
    }
    let mut push_ptr = |kind: RootKind, space: u32, reg: u32| {
        if !off.is_multiple_of(8) {
            off = off.next_multiple_of(8);
        }
        slots.push(TopAbSlot::RootPtr {
            kind,
            space,
            register: reg,
            byte_offset: off,
        });
        off += 8;
    };
    for &r in root_cbvs {
        push_ptr(RootKind::Cbv, crate::emit::ROOT_CBV_SPACE, u32::from(r));
    }
    for &r in root_srvs {
        push_ptr(RootKind::Srv, crate::emit::ROOT_CBV_SPACE, u32::from(r));
    }
    for &r in root_uavs {
        push_ptr(RootKind::Uav, crate::emit::ROOT_CBV_SPACE, u32::from(r));
    }
    if extra.memory {
        push_ptr(RootKind::Srv, crate::emit::MEMORY_SPACE, 0);
    }
    if extra.memory_dirty {
        push_ptr(RootKind::Uav, crate::emit::MEMORY_SPACE, 0);
    }
    if extra.view_addresses {
        push_ptr(RootKind::Srv, crate::emit::MEMORY_SPACE, 1);
    }
    if extra.view_marks {
        push_ptr(RootKind::Srv, crate::emit::MEMORY_SPACE, crate::emit::VIEW_MARKS);
    }
    if extra.view_writes {
        push_ptr(RootKind::Uav, crate::emit::MEMORY_SPACE, crate::emit::VIEW_WRITES);
    }
    if extra.static_samplers {
        if !off.is_multiple_of(8) {
            off = off.next_multiple_of(8);
        }
        slots.push(TopAbSlot::StaticSamplersTable { byte_offset: off });
    }
    slots
}

/// Extracts an embedded `"HAIR"` FourCC part from a DXBC container, if present.
pub fn extract_hair_part(container: &[u8]) -> Option<&[u8]> {
    if container.len() < 32 || &container[0..4] != b"DXBC" {
        return None;
    }
    let count = u32::from_le_bytes(container[28..32].try_into().ok()?) as usize;
    let table_end = 32usize.checked_add(count.checked_mul(4)?)?;
    if table_end > container.len() {
        return None;
    }
    for i in 0..count {
        let off = u32::from_le_bytes(container[32 + i * 4..36 + i * 4].try_into().ok()?) as usize;
        let hdr_end = off.checked_add(8)?;
        if hdr_end > container.len() {
            return None;
        }
        let fourcc = &container[off..off + 4];
        let size = u32::from_le_bytes(container[off + 4..off + 8].try_into().ok()?) as usize;
        let end = hdr_end.checked_add(size)?;
        if end > container.len() {
            return None;
        }
        if fourcc == b"HAIR" {
            return Some(&container[hdr_end..end]);
        }
    }
    None
}
