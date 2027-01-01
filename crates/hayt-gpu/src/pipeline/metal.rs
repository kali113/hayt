// Contains parts of HybridMac by bobaknabe, https://github.com/TheHandsomeShr3k/HybridMac
//! mac: a title pipeline as a Metal pipeline (`HAYT_GPU=metal`).
//!
//! Direct-AIR uses the original shader's HAIR payload. The root layout
//! still drives host bindings. Container consumers get a stage-specific
//! root signature. The render state becomes Metal's: target
//! formats and blending in the pipeline, depth and stencil in a state of
//! their own, and the rasterizer state the recorder sets with each draw.
//!
//! Rectangle lists take the geometry shader the D3D12 path gives them
//! (`hayt_shader::emit::rectangle_gs`), run through the converter's
//! geometry emulation: the vertex shader as an object program, the geometry
//! shader as a mesh program. Quads are drawn as triangle lists, as on the
//! D3D12 path.
//!
//! Input layouts are Metal's vertex fetch (`build-metal-bridge.sh`): each element
//! by its semantic, the title's slot at buffer 6 + slot, strides with each
//! draw's buffers. Not yet: input layouts in rectangle lists; such
//! pipelines are refused and counted ([`refused`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use hayt_shader::emit::root::{Visibility, with_root_signature};
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;
#[cfg(target_os = "macos")]
use super::d3d12_types::*;

use super::Shader;
use super::host::{GraphicsState, QUADS, RECTANGLES, host_blend};
use super::layout::{Layout, layout};
use crate::metal::format::{self, mtl};
#[cfg(windows)]
use crate::metal::stream::GeometrySizes;
#[cfg(target_os = "macos")]
use crate::metal::GeometrySizes;
use crate::metal::{DepthArgs, Handle, Program, RenderTargets, VertexInput, blend_word};

/// What a draw sets besides the pipeline: `MTLCullMode`, `MTLWinding`,
/// `MTLTriangleFillMode`, depth bias, slope and clamp, `MTLDepthClipMode`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Raster {
    pub(crate) cull: u64,
    pub(crate) winding: u64,
    pub(crate) fill: u64,
    pub(crate) bias: [f32; 3],
    pub(crate) clip: u64,
    /// The depth bounds test, whose range the list sets (Apple family 10 and newer; the bridge leaves it out elsewhere).
    pub(crate) depth_bounds: bool,
    /// Opaque scene geometry the title draws with conservative rasterization (three or more colour targets
    /// and depth, no blending, stencil off or only keep, zero or replace): overhead wires and rails, which
    /// `HAYT_WIRE_OVERLAY` draws again at output resolution ([`scene_wire`]).
    pub(crate) scene_wire: bool,
}

/// A title pipeline on Metal.
pub(crate) struct MetalPipeline {
    pub(crate) compute: bool,
    pub(crate) mesh: bool,
    /// The compute or render pipeline (a render pipeline's is `render`'s,
    /// which owns it).
    pub(crate) handle: Handle,
    /// A render pipeline as the bridge made it, with its target-format
    /// variants; `None` for compute.
    render: Option<Arc<SharedRender>>,
    /// diagnostics: its render pipeline's line in `HAYT_PIPELINE_LOG`
    /// ([`render_log`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) render_log: Option<String>,
    /// A compute program's or a mesh program's thread-group size.
    pub(crate) threads: [u64; 3],
    /// The depth-stencil state (0: none, for compute).
    pub(crate) depth: Handle,
    pub(crate) raster: Raster,
    /// Where each stage's bindings are (the stages in `stages`' order).
    pub(crate) layout: Layout,
    /// What binding each stage takes (in `stages`' order), worked out at its first draw or dispatch.
    #[cfg(windows)]
    pub(crate) plans: Vec<std::sync::OnceLock<Option<crate::list::metal::plan::StagePlan>>>,
    pub(crate) stages: Vec<(Arc<Shader>, Visibility)>,
    /// A pipeline with a geometry program: its draw sizes. Its vertex
    /// program's arguments go to the object stage (or mesh when `fused_geom`).
    pub(crate) geometry: Option<GeometrySizes>,
    /// True when geometry emulation runs as a single-stage fused Direct-AIR mesh shader.
    pub(crate) fused_geom: bool,
    /// `HAYT_CONSERVATIVE_GRID`: the geometry program stands in for conservative rasterization
    /// ([`conservative_grid`]). The same pipeline without it, for draws that are no triangle lists
    /// or run in a pass without the grid's layers.
    pub(crate) grid_plain: Option<Arc<SharedRender>>,
    /// `HAYT_METAL_RECT_VERTEX=1`: sibling pipeline whose vertex shader
    /// completes rectangle lists directly with no geometry/mesh stage.
    pub(crate) rect_vertex: Option<Handle>,
    /// The title's vertex buffer slots its input layout reads (bit per slot).
    pub(crate) vertex_slots: u32,
    /// Per-vertex input elements `(slot, byte_offset, dxgi_format)` when this
    /// is a rectangle-list pipeline with an input layout (expanded to triangles
    /// by `crate::primitive::expand_rects` on `DrawInstanced`).
    pub(crate) rect_inputs: Vec<(u32, u32, u32)>,
    /// Per-stage GPU address of its static samplers' table (in `stages` order,
    /// matching `layout.root.for_stage(v).samplers`), which the converter reads
    /// after that stage's root arguments (0: none).
    pub(crate) static_samplers: Vec<u64>,
    /// Emit a compute memory barrier immediately after dispatching this pipeline
    /// (`HAYT_METAL_BARRIER_AFTER_PIPES=<hash,...>`; the run configuration
    /// names the exposure histogram's clear and `CS_DistanceWindowEmissivesCulling`,
    /// whose visibility list and draw arguments the title leaves unordered).
    pub(crate) barrier_after: bool,
    /// Writes through other GPU addresses are made visible before it ([`ALIAS_BEFORE`]).
    pub(crate) alias_before: bool,
    /// `HAYT_HAIR_BLUR`: how much of what it draws counts ([`crate::metal::hair_blur::share`]).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) hair_share: Option<f32>,
    /// `HAYT_WIRE_OVERLAY`: a wire pipeline's first program, for its overlay variant
    /// ([`MetalPipeline::wire_overlay`]); taken when that is made.
    #[cfg_attr(not(windows), allow(dead_code))]
    overlay_src: std::sync::Mutex<Option<Box<OverlaySrc>>>,
    overlay: std::sync::OnceLock<Option<Handle>>,
    /// A draw pipeline with a program that traces rays: its pass waits for structures built beside the list.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) traces: bool,
    /// Compute shader reads the resource heap and uses inline ray queries.
    pub(crate) heap_ray_queries: bool,
    /// `heap_ray_queries` with no table-bound structure slots (`t248..t251`).
    pub(crate) heap_only_rtas: bool,
    /// A render pipeline whose programs may write memory or views, in any way
    /// (`hayt_shader::emit::Reach::stores`).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) writes: bool,
    /// `HAYT_METAL_MESH_PULL`: a mesh pipeline whose draws may run as compute.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) pull: Option<Box<PullPipeline>>,
    /// `HAYT_METAL_MERGE_DRAWS`: a mesh pipeline whose neighbouring draws may run as one.
    #[cfg(windows)]
    pub(crate) merge: Option<Arc<MergeSlot>>,
}

/// `HAYT_METAL_MESH_PULL` ([`crate::metal::mesh_pull`]): a mesh pipeline's second form. Its
/// draws run as `compute` before their pass and as an indexed draw of `render` in it: the vertex
/// program that reads what `compute` wrote, with the title pipeline's pixel program and targets.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct PullPipeline {
    /// The mesh program as a compute pipeline with its own layout; its arguments are made from
    /// the graphics roots, as the mesh stage's are.
    pub(crate) compute: MetalPipeline,
    pub(crate) render: Handle,
    /// The bytes into the compute arguments of the addresses of the draw's record and of the
    /// ring, which the recording writes.
    pub(crate) record_at: usize,
    pub(crate) ring_at: usize,
    /// The bytes of a vertex in the ring.
    pub(crate) stride: u32,
    /// Whether the compute form may read a texture.
    pub(crate) textures: bool,
}

/// The title's own pixel program `own`, translated by itself, where it can take the place of a
/// linked pair's `theirs` in the pair's pulled form: `theirs` reads the pair's pruned outputs,
/// `own` the title's mesh outputs as they are, which the pulled form's vertex program declares.
/// The draw's pixel arguments are made for `theirs`, so both must bind alike. With what the
/// pipeline asks of a pixel program: `dual_blend`, a second blend source; `no_order`, no raster
/// order groups. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
fn unlinked_pixel(own: &Arc<Shader>, theirs: &Shader, dual_blend: bool, no_order: bool) -> Option<Arc<Shader>> {
    let fits = |ps: &Shader| {
        ps.dxil().as_deref().and_then(direct_hair).map(|h| [dual_blend && !hair_has_dual_source(h), no_order && hair_uses_rog(h)])
    };
    let mut own = own.clone();
    let [dual, order] = fits(&own)?;
    if dual || order {
        let mut options = own.translation_options();
        options.dual_source |= dual;
        options.hair_order &= !order;
        own = own.retranslate_with(options).ok()?;
        if fits(&own)? != [false, false] {
            return None;
        }
    }
    own.translated()?.host.binds_as(&theirs.translated()?.host).then_some(own)
}

impl Drop for PullPipeline {
    fn drop(&mut self) {
        bury_handle(self.render);
    }
}

impl PullPipeline {
    /// The compute form of mesh program `ms`, drawn with pixel program `fragment` (`pixel`, its
    /// shader) into `targets`; `None` where the program stays on the mesh route (`translate`'s refusals) or
    /// Metal refuses either pipeline. For a pre-build (`prebuild`) both are made and archived as a
    /// run makes them, without the samplers' table, which only a draw needs.
    fn new(m: &crate::metal::Metal, ms: &Arc<Shader>, pixel: Option<&Shader>, fragment: Option<&[u8]>, targets: &RenderTargets, prebuild: bool) -> Option<Box<PullPipeline>> {
        use hayt_shader::emit::root::ParamKind;
        let mesh = &ms.translated()?.host;
        // (Writes the mesh program makes itself would run ahead of the pass's earlier draws.)
        if mesh.memory_writes || mesh.heap_writes || !mesh.root_uavs.is_empty() || mesh.reach.stores {
            return None;
        }
        let mut options = ms.translation_options();
        options.mesh_pull = true;
        // What the pixel program does not read is neither worked out nor kept.
        options.pull_unread = match (fragment, pixel) {
            (None, _) => hayt_shader::emit::pull_unread(&ms.dxil()?, None),
            (Some(_), Some(pixel)) => hayt_shader::emit::pull_unread(&ms.dxil()?, Some(&pixel.dxil()?)),
            (Some(_), None) => 0,
        };
        let pulled = match ms.retranslate_with(options) {
            Ok(p) => p,
            Err(e) => {
                tracing::debug!(hash = %ms.hash, error = %e, "HAYT_METAL_MESH_PULL: stays a mesh program");
                return None;
            }
        };
        let translated = pulled.translated()?;
        let mut host = translated.host.clone();
        let (stride, vertex) = hayt_shader::emit::pull_split(&mut host)?;
        if !hayt_shader::emit::pull_only_writes_ring(&host) {
            return None;
        }
        let compute_air = direct_hair(&host.dxil)?;
        let vertex_air = direct_hair(&vertex)?;
        let layout = super::layout::layout(&[(&translated.host, Visibility::All)], true, true);
        // Where each root parameter is in the top-level argument buffer: 8-byte entries at
        // 8-byte offsets after the constants.
        let (mut at, mut record_at, mut ring_at) = (0usize, None, None);
        for (index, param) in layout.root.params.iter().enumerate() {
            if let ParamKind::Constants { dwords } = param.kind {
                at += dwords as usize * 4;
                continue;
            }
            at = at.next_multiple_of(8);
            let slot = |list: &[(u8, u32)]| list.iter().find(|(_, i)| *i == index as u32).map(|(slot, _)| *slot);
            let stage = &layout.stages[0];
            if matches!(param.kind, ParamKind::Srv) && slot(&stage.root_srvs) == Some(hayt_shader::emit::PULL_RECORD) {
                record_at = Some(at);
            }
            if matches!(param.kind, ParamKind::Uav) && slot(&stage.root_uavs) == Some(hayt_shader::emit::PULL_RING) {
                ring_at = Some(at);
            }
            at += 8;
        }
        let (record_at, ring_at) = (record_at?, ring_at?);
        let made = match m.compute_pipeline(compute_air) {
            Ok(p) => p,
            Err(e) => {
                if !crate::metal::not_cached() {
                    tracing::warn!(hash = %ms.hash, error = %e, "HAYT_METAL_MESH_PULL: compute pipeline refused");
                }
                return None;
            }
        };
        #[cfg(windows)]
        let samplers = {
            let samplers = layout.root.for_stage(Visibility::All).samplers;
            if prebuild || samplers.is_empty() { 0 } else { crate::descriptor::metal::static_sampler_table(&samplers).unwrap_or(0) }
        };
        #[cfg(not(windows))]
        let samplers = {
            let _ = prebuild;
            0
        };
        let compute = MetalPipeline {
            alias_before: false,
            compute: true,
            mesh: false,
            handle: made.handle,
            render: None,
            #[cfg(feature = "diagnostics")]
            render_log: None,
            threads: made.threads,
            depth: 0,
            raster: Raster::default(),
            layout,
            #[cfg(windows)]
            plans: vec![Default::default()],
            stages: vec![(pulled.clone(), Visibility::All)],
            geometry: None,
            fused_geom: false,
            grid_plain: None,
            vertex_slots: 0,
            rect_inputs: Vec::new(),
            static_samplers: vec![samplers],
            barrier_after: false,
            hair_share: None,
            overlay_src: Default::default(),
            overlay: Default::default(),
            traces: false,
            heap_ray_queries: false,
            heap_only_rtas: false,
            rect_vertex: None,
            writes: false,
            pull: None,
            #[cfg(windows)]
            merge: None,
        };
        // Triangles, whatever the mesh pipeline's state names.
        let targets = RenderTargets { topology: 3, ..*targets };
        let render = match m.render_pipeline(Program::Vertex(vertex_air), fragment, &targets, &[]) {
            Ok(p) => p.handle,
            Err(e) => {
                if !crate::metal::not_cached() {
                    tracing::warn!(hash = %ms.hash, error = %e, "HAYT_METAL_MESH_PULL: render pipeline refused");
                }
                return None;
            }
        };
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| tracing::info!(hash = %ms.hash, stride, "HAYT_METAL_MESH_PULL: first mesh program made as compute"));
        let textures = host.reach.textures;
        Some(Box::new(PullPipeline { compute, render, record_at, ring_at, stride, textures }))
    }
}

/// `HAYT_METAL_MERGE_DRAWS` ([`crate::mesh_run`]): a mesh pipeline's form for runs of
/// draws, made on a thread of its own the first time a run asks for it; until then, and where it
/// is refused, the draws stay apart.
#[cfg(windows)]
pub(crate) struct MergeSlot {
    source: std::sync::Mutex<Option<MergeSource>>,
    made: std::sync::OnceLock<Option<MergedPipeline>>,
}

/// What the merged form is made of.
#[cfg(windows)]
struct MergeSource {
    /// The title pipeline's stages (the mesh program first) and its layout.
    stages: Vec<(Arc<Shader>, Visibility)>,
    root: hayt_shader::emit::root::RootLayout,
    use_hair: [bool; 2],
    targets: RenderTargets,
}

#[cfg(windows)]
pub(crate) struct MergedPipeline {
    /// The mesh program's merged form, with its own layout: its arguments are made as the mesh
    /// stage's are. The pixel stage's are the title pipeline's.
    pub(crate) mesh: MetalPipeline,
    /// The byte into the mesh arguments of the address of the run's table.
    pub(crate) table_at: usize,
    /// The program that adds up a run's groups.
    pub(crate) sum: Handle,
    /// Where it counts the draws it left out.
    pub(crate) lost: u64,
}

/// The program that adds up a run's groups, and the count of the draws it left out.
#[cfg(windows)]
struct RunSum {
    program: Handle,
    lost: crate::metal::SharedBuffer,
}

#[cfg(windows)]
fn run_sum() -> Option<&'static RunSum> {
    static SUM: std::sync::OnceLock<Option<RunSum>> = std::sync::OnceLock::new();
    SUM.get_or_init(|| {
        let m = crate::metal::metal()?;
        let container = hayt_shader::emit::mesh_run_sum(crate::mac_switches::air_bounds_check());
        let program = m
            .compute_pipeline(hayt_shader::emit::air::extract_hair_part(&container)?)
            .inspect_err(|e| tracing::warn!(error = %e, "HAYT_METAL_MERGE_DRAWS: the summing program was refused; mesh draws stay apart"))
            .ok()?;
        let lost = m.new_buffer(256)?;
        // SAFETY: the buffer's first bytes; nothing uses it yet.
        unsafe { std::ptr::write_bytes(lost.cpu as *mut u8, 0, 256) };
        Some(RunSum { program: program.handle, lost })
    })
    .as_ref()
}

/// Whether runs may still be merged: not once a merged draw had to leave a draw out. The count is
/// read once a frame.
#[cfg(windows)]
fn runs_whole(sum: &RunSum) -> bool {
    use std::sync::atomic::AtomicBool;
    static OFF: AtomicBool = AtomicBool::new(false);
    static SEEN: AtomicU64 = AtomicU64::new(u64::MAX);
    let frame = crate::frame::current();
    if SEEN.swap(frame, Ordering::Relaxed) != frame && !OFF.load(Ordering::Relaxed) {
        // SAFETY: a live shared buffer; the GPU adds to this word atomically.
        let draws = unsafe { std::ptr::read_volatile(sum.lost.cpu as *const u32) };
        if draws != 0 {
            OFF.store(true, Ordering::Relaxed);
            tracing::warn!(draws, "HAYT_METAL_MERGE_DRAWS: a merged mesh draw had more groups than one may have and left draws out; mesh draws stay apart from here on");
        }
    }
    !OFF.load(Ordering::Relaxed)
}

#[cfg(windows)]
impl MergeSlot {
    /// The merged form, if it is made; asked for if it was not yet.
    pub(crate) fn ready(self: &Arc<Self>) -> Option<&MergedPipeline> {
        if let Some(made) = self.made.get() {
            return made.as_ref().filter(|_| run_sum().is_some_and(runs_whole));
        }
        if let Some(source) = self.source.lock().unwrap_or_else(|e| e.into_inner()).take() {
            static WORKER: crate::aside::Aside<(Arc<MergeSlot>, MergeSource)> =
                crate::aside::Aside::new("hayt merge draws", || (), |asked| {
                    for (slot, source) in asked {
                        let _ = slot.made.set(source.make());
                    }
                });
            WORKER.give(vec![(self.clone(), source)]);
        }
        None
    }
}

#[cfg(windows)]
impl MergeSource {
    fn make(self) -> Option<MergedPipeline> {
        use hayt_shader::emit::root::ParamKind;
        let m = crate::metal::metal()?;
        let sum = run_sum()?;
        let ms = &self.stages[0].0;
        let mut options = ms.translation_options();
        options.mesh_run = true;
        let merged = ms
            .retranslate_with(options)
            .inspect_err(|e| tracing::debug!(hash = %ms.hash, error = %e, "HAYT_METAL_MERGE_DRAWS: no merged form"))
            .ok()?;
        let translated = merged.translated()?;
        let layout = super::layout::layout(&[(&translated.host, Visibility::Mesh)], false, true);
        // Where each root parameter is in the argument buffer: 8-byte entries at 8-byte offsets
        // after the constants. (A program that reads nothing of its draw has no table, and needs
        // none: its draws are the same but for their number, which the table holds. Left apart.)
        let table = layout.stages[0].root_srvs.iter().find(|(slot, _)| *slot == hayt_shader::emit::RUN_TABLE)?.1;
        let mut table_at = 0usize;
        for param in &layout.root.params[..table as usize] {
            table_at = match param.kind {
                ParamKind::Constants { dwords } => table_at + dwords as usize * 4,
                _ => table_at.next_multiple_of(8) + 8,
            };
        }
        let table_at = table_at.next_multiple_of(8);
        let hair = direct_hair(&translated.host.dxil)?;
        let containers = stage_containers(&self.stages, &self.root, self.use_hair, None)?;
        let fragment = (containers.len() > 1).then(|| containers[1].as_ref());
        let made = m
            .render_pipeline(Program::Mesh(hair), fragment, &self.targets, &[])
            .inspect_err(|e| tracing::warn!(hash = %ms.hash, error = %e, "HAYT_METAL_MERGE_DRAWS: a merged pipeline was refused"))
            .ok()?;
        for (s, _) in &self.stages {
            Shader::release_dxil(s);
        }
        let samplers = layout.root.for_stage(Visibility::Mesh).samplers;
        let samplers = if samplers.is_empty() { 0 } else { crate::descriptor::metal::static_sampler_table(&samplers).unwrap_or(0) };
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| tracing::info!(hash = %ms.hash, "HAYT_METAL_MERGE_DRAWS: first merged mesh program made"));
        let mesh = MetalPipeline {
            alias_before: false,
            compute: false,
            mesh: true,
            handle: made.handle,
            render: Some(Arc::new(SharedRender::new(made.handle, made.threads, None))),
            #[cfg(feature = "diagnostics")]
            render_log: None,
            threads: made.threads,
            depth: 0,
            raster: Raster::default(),
            layout,
            plans: vec![Default::default()],
            stages: vec![(merged.clone(), Visibility::Mesh)],
            geometry: None,
            fused_geom: false,
            grid_plain: None,
            vertex_slots: 0,
            rect_inputs: Vec::new(),
            static_samplers: vec![samplers],
            barrier_after: false,
            hair_share: None,
            overlay_src: Default::default(),
            overlay: Default::default(),
            traces: false,
            heap_ray_queries: false,
            heap_only_rtas: false,
            rect_vertex: None,
            writes: false,
            pull: None,
            merge: None,
        };
        Some(MergedPipeline { mesh, table_at, sum: sum.program, lost: sum.lost.gpu })
    }
}

/// Releases a Metal handle once no recorded or running command buffer may use it.
fn bury_handle(h: Handle) {
    if h != 0 {
        #[cfg(windows)]
        crate::metal::memory::bury(h);
        #[cfg(target_os = "macos")]
        if let Some(m) = crate::metal::made() {
            m.release(h);
        }
    }
}

/// A render pipeline as the bridge made it, owned by the title pipelines
/// that draw with it: released (once no list names it) when the last of
/// them goes.
pub(crate) struct SharedRender {
    pub(crate) handle: Handle,
    /// A mesh or geometry program's thread-group sizes.
    threads: [u64; 3],
    /// What a render pipeline is made of again for other target formats.
    variant_src: Option<VariantSource>,
    /// Pipelines made for target formats other than the ones the title's pipeline names ([`SharedRender::handle_for`]).
    variants: std::sync::Mutex<std::collections::HashMap<[u64; 8], Handle>>,
}

impl SharedRender {
    fn new(handle: Handle, threads: [u64; 3], variant_src: Option<VariantSource>) -> SharedRender {
        SharedRender {
            handle,
            threads,
            variant_src,
            variants: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    /// Its pipeline and any distinct target-format variant handles made for it.
    fn owned(&self) -> Vec<Handle> {
        let mut out = Vec::new();
        if self.handle != 0 {
            out.push(self.handle);
        }
        if let Ok(variants) = self.variants.lock() {
            for &h in variants.values() {
                if h != 0 && h != self.handle {
                    out.push(h);
                }
            }
        }
        out
    }

    /// The Metal pipeline to draw with into colour attachments of Metal formats `attached` (0: none): the title's
    /// own, or, where an attachment's format is not the one the title's pipeline names for it, one made with the
    /// attachment's. A pipeline made for R10G10B10A2 that draws into an R11G11B10 target stores its output in
    /// the wrong encoding for the target, so what the target is read back as is noise. Made once for each set
    /// of formats. `HAYT_METAL_RT_VARIANTS=0` keeps the title's pipeline.
    #[cfg(windows)]
    fn handle_for(&self, attached: &[u64; 8]) -> Handle {
        let Some(src) = &self.variant_src else { return self.handle };
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("HAYT_METAL_RT_VARIANTS").map_or(true, |v| v != "0")) {
            return self.handle;
        }
        let Some(want) = retargeted(&src.targets.colors, attached) else { return self.handle };
        let mut made = self.variants.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&h) = made.get(&want) {
            return h;
        }
        let Some(m) = crate::metal::metal() else { return self.handle };
        let Some(containers) = stage_containers(
            &src.stages,
            &src.root,
            src.use_hair,
            src.fused_geom_hair.as_deref(),
        ) else {
            return self.handle;
        };
        let first = match &src.geometry {
            Some(gs) => Program::Geometry { vertex: &containers[0], geometry: gs },
            None if src.mesh => Program::Mesh(&containers[0]),
            None => Program::Vertex(&containers[0]),
        };
        let fragment = (containers.len() > 1).then(|| containers[1].as_ref());
        let targets = RenderTargets { colors: want, ..src.targets };
        let made_again = match src.glass.as_deref() {
            Some(bytes) => m
                .render_pipeline(first, Some(bytes), &targets, &src.inputs)
                .or_else(|_| m.render_pipeline(first, fragment, &targets, &src.inputs)),
            None => m.render_pipeline(first, fragment, &targets, &src.inputs),
        };
        let h = match made_again {
            Ok(p) => {
                tracing::info!(from = ?src.targets.colors, to = ?want, "metal: a pipeline made again for the formats of the targets it draws into");
                p.handle
            }
            Err(e) => {
                tracing::warn!(error = %e, "metal: a pipeline for other target formats refused");
                self.handle
            }
        };
        made.insert(want, h);
        h
    }
}

impl Drop for SharedRender {
    // Lists recorded or running may still use it (command buffers keep no
    // references): released frames on (`metal::memory::bury`).
    fn drop(&mut self) {
        for h in self.owned() {
            bury_handle(h);
        }
    }
}

/// `HAYT_METAL_SHARED_PSO=1`: title pipelines whose render pipelines
/// would be made of the same arguments ([`crate::metal::render_key`]) share
/// one; each keeps its own depth-stencil state and per-draw state. Off by
/// default. Nothing kept on disk depends on it.
fn shared_pso() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("HAYT_METAL_SHARED_PSO").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("HAYT_METAL_SHARED_PSO=1: title pipelines that differ only in per-draw state share a render pipeline");
        }
        on
    })
}

/// Render pipelines shared ([`shared_pso`]): vertex, mesh, geometry.
static SHARED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Render pipelines a title pipeline took from another instead of making
/// one: vertex, mesh, geometry.
pub(crate) fn shared() -> [u64; 3] {
    SHARED.each_ref().map(|c| c.load(Ordering::Relaxed))
}

/// The render pipelines title pipelines hold, by render key.
static RENDERS: std::sync::LazyLock<Shared<SharedRender>> = std::sync::LazyLock::new(Shared::default);

/// A render pipeline for `program` and `fragment` with `targets` and
/// `inputs`: with `share`, one a title pipeline already holds for the same
/// arguments (and whether it was), else a new one.
fn render_shared(
    m: &crate::metal::Metal,
    share: bool,
    program: Program<'_>,
    fragment: Option<&[u8]>,
    targets: &RenderTargets,
    inputs: &[VertexInput],
    make_vsrc: impl FnOnce() -> VariantSource,
) -> Result<(Arc<SharedRender>, bool), String> {
    let make = || {
        let p = m.render_pipeline(program, fragment, targets, inputs)?;
        Ok(Arc::new(SharedRender::new(p.handle, p.threads, Some(make_vsrc()))))
    };
    if !share {
        return make().map(|r| (r, false));
    }
    RENDERS.get_or_make(crate::metal::render_key(program, fragment, targets, inputs), make)
}

/// Values made once per key and shared while anything holds them: a slot
/// per key, locked while its value is made, so that workers asking for one
/// key at once make it once; the map is locked only to find a slot.
pub(crate) struct Shared<T> {
    slots: std::sync::Mutex<std::collections::HashMap<[u8; 32], Arc<Slot<T>>>>,
    /// Slots kept past which [`Shared::prune_locked`] runs again.
    prune_at: std::sync::atomic::AtomicUsize,
}

pub(crate) struct Slot<T> {
    made: std::sync::Mutex<std::sync::Weak<T>>,
}

impl<T> Default for Shared<T> {
    fn default() -> Self {
        Shared { slots: std::sync::Mutex::default(), prune_at: std::sync::atomic::AtomicUsize::new(1024) }
    }
}

impl<T> Shared<T> {
    /// `key`'s value while something holds it (`true`), else `make`'s (not
    /// kept when it fails).
    pub(crate) fn get_or_make(
        &self,
        key: [u8; 32],
        make: impl FnOnce() -> Result<Arc<T>, String>,
    ) -> Result<(Arc<T>, bool), String> {
        let slot = self.slot(key);
        let mut made = slot.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = made.upgrade() {
            return Ok((v, true));
        }
        let v = make()?;
        *made = Arc::downgrade(&v);
        Ok((v, false))
    }

    /// `key`'s slot, made if there is none. Prunes first once the slots
    /// pass a size (twice what the last pruning left, at least 1024).
    fn slot(&self, key: [u8; 32]) -> Arc<Slot<T>> {
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        if slots.len() >= self.prune_at.load(Ordering::Relaxed) {
            Self::prune_locked(&mut slots);
            self.prune_at.store((slots.len() * 2).max(1024), Ordering::Relaxed);
        }
        slots.entry(key).or_insert_with(|| Arc::new(Slot { made: std::sync::Mutex::new(std::sync::Weak::new()) })).clone()
    }

    /// Drops the slots nothing holds: none a worker has taken (it holds an
    /// `Arc` of it, taken under this lock) and none whose value lives.
    #[cfg(test)]
    fn prune(&self) {
        Self::prune_locked(&mut self.slots.lock().unwrap_or_else(|e| e.into_inner()));
    }

    fn prune_locked(slots: &mut std::collections::HashMap<[u8; 32], Arc<Slot<T>>>) {
        slots.retain(|_, slot| {
            Arc::strong_count(slot) > 1
                || slot.made.try_lock().map_or(true, |made| made.strong_count() > 0)
        });
    }

    #[cfg(test)]
    fn keys(&self) -> usize {
        self.slots.lock().unwrap().len()
    }
}

/// diagnostics: a render pipeline's line in `HAYT_PIPELINE_LOG`: its
/// render key ([`crate::metal::render_key`]) and whether another title
/// pipeline had made it (`shared`) or this one did (`made`).
#[cfg(feature = "diagnostics")]
fn render_log(key: &[u8; 32], shared: bool) -> String {
    let hex: String = key.iter().map(|b| format!("{b:02x}")).collect();
    format!("{hex}\t{}", if shared { "shared" } else { "made" })
}

/// A rectangle list without an input layout: drawn through the geometry
/// program that adds each rectangle's fourth corner.
fn rect_list(g: &GraphicsState, inputs: &[VertexInput]) -> bool {
    inputs.is_empty() && g.topology.0 == RECTANGLES
}

/// A wire pipeline's first program (a container with its root signature), made again with the bridge's
/// coverage fragment program (`crate::metal::wire_overlay`).
#[cfg_attr(not(windows), allow(dead_code))]
struct OverlaySrc {
    first: Vec<u8>,
    mesh: bool,
    topology: u64,
}

/// Stencil operations a second draw of the same geometry repeats harmlessly: keep, zero, replace.
fn replay_safe_stencil(f: &D3D12_DEPTH_STENCILOP_DESC) -> bool {
    [f.StencilFailOp, f.StencilDepthFailOp, f.StencilPassOp].iter().all(|op| matches!(op.0, 1..=3))
}

/// Whether a pipeline draws opaque scene geometry with conservative rasterization: at least three colour
/// targets and a depth target, no blending, and stencil off or only replay-safe ([`replay_safe_stencil`]).
fn scene_wire(g: &GraphicsState, blend: &D3D12_BLEND_DESC, stencil_on: bool) -> bool {
    let independent = blend.IndependentBlendEnable.as_bool();
    let d = &g.depth;
    g.rasterizer.ConservativeRaster.0 != 0
        && g.targets.NumRenderTargets >= 3
        && g.depth_format.0 != 0
        && (!stencil_on || [&d.FrontFace, &d.BackFace].iter().all(|f| replay_safe_stencil(f)))
        && (0..(g.targets.NumRenderTargets as usize).min(8))
            .all(|i| !blend.RenderTarget[if independent { i } else { 0 }].BlendEnable.as_bool())
}

// Retain the old root attachment checks even for a cached translation:
// a valid HAIR part followed by a truncated part is still a bad container.
fn direct_hair(dxil: &[u8]) -> Option<&[u8]> {
    let size = u32::from_le_bytes(dxil.get(24..28)?.try_into().ok()?);
    if size as usize != dxil.len() {
        return None;
    }
    let container = hayt_shader::Container::parse(dxil).ok()?;
    Some(container.part(hayt_shader::FourCC(*b"HAIR"))?.data)
}

// A root signature modifies only the DXBC envelope. Direct-AIR already
// carries all the bytes the bridge consumes, including its binding metadata.
fn stage_containers<'a>(
    stages: &'a [(Arc<Shader>, Visibility)],
    root: &hayt_shader::emit::root::RootLayout,
    use_hair: [bool; 2],
    fused_geom_hair: Option<&'a [u8]>,
) -> Option<Vec<std::borrow::Cow<'a, [u8]>>> {
    use std::borrow::Cow;
    stages
        .iter()
        .enumerate()
        .map(|(i, (s, v))| {
            if i == 0 && let Some(f) = fused_geom_hair {
                return Some(Cow::Borrowed(f));
            }
            let dxil = s.dxil()?;
            if i < 2 && use_hair[i] && direct_hair(&dxil).is_some() {
                return match dxil {
                    Cow::Borrowed(b) => direct_hair(b).map(Cow::Borrowed),
                    Cow::Owned(o) => direct_hair(&o).map(|h| Cow::Owned(h.to_vec())),
                };
            }
            with_root_signature(&dxil, &root.for_stage(*v).serialize()).ok().map(Cow::Owned)
        })
        .collect()
}

/// The parts of a render pipeline that is made again for other target formats,
/// without holding a duplicate copy of each stage's compiled container bytes.
struct VariantSource {
    stages: Vec<(Arc<Shader>, Visibility)>,
    root: hayt_shader::emit::root::RootLayout,
    use_hair: [bool; 2],
    fused_geom_hair: Option<Vec<u8>>,
    /// The pixel program `HAYT_GLASS_LIMIT` swapped in, tried first, as when the title's pipeline was made.
    glass: Option<Vec<u8>>,
    geometry: Option<Vec<u8>>,
    mesh: bool,
    targets: RenderTargets,
    inputs: Vec<VertexInput>,
}

/// The colour formats a pipeline made for `wanted` is made again with to draw into attachments of `attached`
/// (0: none): `wanted` with each format both name replaced by the attachment's; `None` where they agree.
fn retargeted(wanted: &[u64; 8], attached: &[u64; 8]) -> Option<[u64; 8]> {
    let mut out = *wanted;
    let mut differs = false;
    for (o, &a) in out.iter_mut().zip(attached) {
        if a != 0 && *o != 0 && a != *o {
            *o = a;
            differs = true;
        }
    }
    differs.then_some(out)
}

/// An input layout as the bridge takes it, its slots, and per-vertex
/// `(slot, byte_offset, dxgi_format)` descriptors for rectangle expansion;
/// `None` for one Metal's vertex fetch cannot read (a format, more than 16
/// elements or slots past 15).
fn vertex_inputs(inputs: &[D3D12_INPUT_ELEMENT_DESC]) -> Option<(Vec<VertexInput>, u32, Vec<(u32, u32, u32)>)> {
    if inputs.len() > 16 {
        return None;
    }
    let mut ends = [0u64; 16];
    let mut slots = 0u32;
    let mut out = Vec::new();
    let mut rect_elems = Vec::new();
    for e in inputs {
        let slot = e.InputSlot as usize;
        if slot >= 16 {
            return None;
        }
        let format = format::vertex(e.Format.0 as u32)?;
        let bytes = crate::resource::element(e.Format.0 as u32)?.0;
        // D3D12_APPEND_ALIGNED_ELEMENT: after the slot's last element.
        let offset = if e.AlignedByteOffset == u32::MAX { ends[slot] } else { u64::from(e.AlignedByteOffset) };
        ends[slot] = offset + bytes;
        // SAFETY: the element's name points into the state's own strings.
        let semantic = unsafe { e.SemanticName.to_string() }.ok()?;
        let name = format!("{}{}", semantic.to_ascii_lowercase(), e.SemanticIndex);
        let instanced = e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA;
        if !instanced {
            rect_elems.push((slot as u32, offset as u32, e.Format.0 as u32));
        }
        let mut input = VertexInput {
            format,
            offset,
            slot: slot as u64,
            instanced: u64::from(instanced),
            step_rate: u64::from(e.InstanceDataStepRate),
            ..Default::default()
        };
        let n = name.len().min(39);
        input.name[..n].copy_from_slice(&name.as_bytes()[..n]);
        out.push(input);
        slots |= 1 << slot;
    }
    Some((out, slots, rect_elems))
}

impl Drop for MetalPipeline {
    // Lists recorded or running may still use it (command buffers keep no
    // references): released frames on (`metal::memory::bury`). A render
    // pipeline goes with the last title pipeline that holds it.
    fn drop(&mut self) {
        let compute = if self.render.is_none() { self.handle } else { 0 };
        for h in [compute, self.depth] {
            bury_handle(h);
        }
        if let Some(h) = self.overlay.get().copied().flatten() {
            bury_handle(h);
        }
        if let Some(h) = self.rect_vertex {
            bury_handle(h);
        }
    }
}

/// Pipelines made: compute, vertex, mesh, geometry.
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// (compute, vertex, mesh, geometry) pipelines made so far.
pub(crate) fn made() -> [u64; 4] {
    MADE.each_ref().map(|r| r.load(Ordering::Relaxed))
}

fn refuse(_why: usize, text: &str, shaders: &[Arc<Shader>]) -> Option<MetalPipeline> {
    tracing::debug!(?shaders, "metal: pipeline refused: {text}");
    None
}

/// `D3D12_BLEND` as `MTLBlendFactor`.
fn blend_factor(b: D3D12_BLEND) -> u64 {
    match b.0 {
        1 => 0,
        2 => 1,
        3 => 2,
        4 => 3,
        5 => 4,
        6 => 5,
        7 => 8,
        8 => 9,
        9 => 6,
        10 => 7,
        11 => 10,
        14 => 11,
        15 => 12,
        16 => 15,
        17 => 16,
        18 => 17,
        19 => 18,
        20 => 13,
        21 => 14,
        _ => 1,
    }
}

/// `D3D12_BLEND_OP` as `MTLBlendOperation`.
fn blend_op(o: D3D12_BLEND_OP) -> u64 {
    (o.0 as u64).saturating_sub(1).min(4)
}

/// `D3D12_COMPARISON_FUNC` as `MTLCompareFunction` (0, none, as always).
pub(crate) fn compare(c: D3D12_COMPARISON_FUNC) -> u64 {
    match c.0 {
        1..=8 => c.0 as u64 - 1,
        _ => 7,
    }
}

/// `D3D12_STENCIL_OP` as `MTLStencilOperation`.
fn stencil_op(o: D3D12_STENCIL_OP) -> u64 {
    (o.0 as u64).saturating_sub(1).min(7)
}

/// The D3D12 write mask (red 1, green 2, blue 4, alpha 8) as Metal's
/// (red 8, green 4, blue 2, alpha 1).
fn write_mask(m: u8) -> u64 {
    u64::from(m & 1) << 3 | u64::from(m & 2) << 1 | u64::from(m & 4) >> 1 | u64::from(m & 8) >> 3
}

/// The targets, blending, depth state and raster state of `g`.
fn graphics(g: &GraphicsState) -> Result<(RenderTargets, DepthArgs, bool, Raster), &'static str> {
    let mut t = RenderTargets { samples: u64::from(g.samples.Count.max(1)), ..Default::default() };
    let blend = host_blend(&g.blend, &g.targets);
    let independent = blend.IndependentBlendEnable.as_bool();
    for i in 0..(g.targets.NumRenderTargets as usize).min(8) {
        // As the target textures are made (`format::target`).
        let format = format::target(g.targets.RTFormats[i].0 as u32);
        if format == mtl::INVALID && g.targets.RTFormats[i].0 != 0 {
            return Err("a target format Metal has not");
        }
        t.colors[i] = format;
        let b = &blend.RenderTarget[if independent { i } else { 0 }];
        t.blend[i] = blend_word(
            b.BlendEnable.as_bool(),
            [blend_factor(b.SrcBlend), blend_factor(b.DestBlend), blend_op(b.BlendOp)],
            [blend_factor(b.SrcBlendAlpha), blend_factor(b.DestBlendAlpha), blend_op(b.BlendOpAlpha)],
            write_mask(b.RenderTargetWriteMask),
        );
    }
    t.alpha_to_coverage = blend.AlphaToCoverageEnable.as_bool();
    let depth_format = format::pixel(g.depth_format.0 as u32);
    if format::has_depth(depth_format) {
        t.depth = depth_format;
    }
    let stencil_target = format::has_stencil(depth_format);
    if stencil_target {
        t.stencil = depth_format;
    }
    t.topology = match g.topology.0 {
        0..=3 => g.topology.0 as u64,
        QUADS | RECTANGLES => 3,
        _ => return Err("a topology Metal has not"),
    };
    let d = &g.depth;
    let depth_on = d.DepthEnable.as_bool() && t.depth != 0;
    let stencil_on = d.StencilEnable.as_bool() && stencil_target;
    let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
        [stencil_op(f.StencilFailOp), stencil_op(f.StencilDepthFailOp), stencil_op(f.StencilPassOp), compare(f.StencilFunc)]
    };
    let depth = DepthArgs {
        compare: if depth_on { compare(d.DepthFunc) } else { 7 },
        write: u64::from(depth_on && d.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL),
        stencil: u64::from(stencil_on),
        front: face(&d.FrontFace),
        back: face(&d.BackFace),
        read_mask: u64::from(d.StencilReadMask),
        write_mask: u64::from(d.StencilWriteMask),
        ..Default::default()
    };
    let r = &g.rasterizer;
    let raster = Raster {
        cull: match r.CullMode.0 {
            2 => 1,
            3 => 2,
            _ => 0,
        },
        winding: u64::from(r.FrontCounterClockwise.as_bool()),
        fill: u64::from(r.FillMode == D3D12_FILL_MODE_WIREFRAME),
        bias: [r.DepthBias as f32, r.SlopeScaledDepthBias, r.DepthBiasClamp],
        clip: u64::from(!r.DepthClipEnable.as_bool()),
        depth_bounds: g.depth_bounds,
        scene_wire: scene_wire(g, &blend, stencil_on),
    };
    Ok((t, depth, depth_on || stencil_on, raster))
}

/// `HAYT_METAL_DUMP_COMPUTE=<folder>[:<hash>,<hash>...]`: the translated container of each compute program
/// a pipeline is made of (all, or those named by the 16 hex digits the log gives), with its root signature,
/// written as `<folder>/<hash>.compute.dxil`, and what the host binds for it as `<hash>.compute.txt`. For
/// reading a translation: `DXC_LIB=<D3DMetal's libdxcompiler.dylib> target/dxc-d3dmetal -dumpbin <file>`
/// disassembles it.
fn dump_compute(hash: &str, root: &hayt_shader::emit::root::RootLayout, host: &hayt_shader::emit::HostShader, dxil: &[u8]) {
    static WHAT: std::sync::OnceLock<Option<(std::path::PathBuf, Vec<String>)>> = std::sync::OnceLock::new();
    let Some((dir, hashes)) = WHAT.get_or_init(|| {
        let spec = std::env::var("HAYT_METAL_DUMP_COMPUTE").ok()?;
        // A drive letter's colon is part of the folder.
        let (dir, hashes) = match spec.rfind(':') {
            Some(at) if at > 1 => (&spec[..at], spec[at + 1..].split(',').map(str::to_owned).collect()),
            _ => (spec.as_str(), Vec::new()),
        };
        std::fs::create_dir_all(dir).ok()?;
        Some((std::path::PathBuf::from(dir), hashes))
    }) else {
        return;
    };
    if !hashes.is_empty() && !hashes.iter().any(|h| h == hash) {
        return;
    }
    let Ok(container) = with_root_signature(dxil, &root.for_stage(Visibility::All).serialize()) else {
        return;
    };
    let _ = std::fs::write(dir.join(format!("{hash}.compute.dxil")), container);
    let text = format!(
        "user_data: {:?}\nsamplers: {:?}\nroot_cbvs: {:?}\nroot_srvs: {:?}\nroot_uavs: {:?}\nmemory: {} memory_writes: {}\n",
        host.user_data, host.samplers, host.root_cbvs, host.root_srvs, host.root_uavs, host.memory, host.memory_writes
    );
    let _ = std::fs::write(dir.join(format!("{hash}.compute.txt")), text);
}

const STATIC_GLASS_PIXEL: &str = "b37565055f2f7d3b";
const STATIC_GLASS_MESH: &str = "ba8d52f4ea1a1bac";

fn is_dual_blend(b: u64) -> bool {
    (b & 1) != 0 && [1, 6, 14, 19].iter().any(|&s| (15..=18).contains(&((b >> s) & 31)))
}

fn hair_has_dual_source(hair: &[u8]) -> bool {
    if hair.len() < 16 {
        return false;
    }
    let elen = u32::from_le_bytes([hair[4], hair[5], hair[6], hair[7]]) as usize;
    let jlen = u32::from_le_bytes([hair[8], hair[9], hair[10], hair[11]]) as usize;
    hair.get(16 + elen..16 + elen + jlen)
        .and_then(|j| std::str::from_utf8(j).ok())
        .is_some_and(|s| s.contains("\"dual\":1"))
}

fn hair_uses_rog(hair: &[u8]) -> bool {
    if hair.len() < 16 {
        return false;
    }
    let elen = u32::from_le_bytes([hair[4], hair[5], hair[6], hair[7]]) as usize;
    let jlen = u32::from_le_bytes([hair[8], hair[9], hair[10], hair[11]]) as usize;
    hair.get(16 + elen..16 + elen + jlen)
        .and_then(|j| std::str::from_utf8(j).ok())
        .is_some_and(|s| s.contains("\"rog\":1"))
}

/// Returns `true` if a DXBC container's `OSG1` or `ISG1` signature declares
/// `SV_RenderTargetArrayIndex` (system value kind `4`).
fn dxil_has_rt_array_index(dxil: &[u8], part: hayt_shader::FourCC) -> bool {
    let Ok(c) = hayt_shader::Container::parse(dxil) else {
        return false;
    };
    let Some(d) = c.part(part).map(|p| p.data) else {
        return false;
    };
    let word = |at: usize| d.get(at..at + 4).and_then(|s| s.try_into().ok()).map(u32::from_le_bytes);
    let (Some(count), Some(base)) = (word(0), word(4)) else {
        return false;
    };
    for i in 0..count as usize {
        if word(base as usize + 32 * i + 12) == Some(4) {
            return true;
        }
    }
    false
}

fn parse_glass_limit(value: &str) -> Option<f32> {
    value.trim().parse::<f32>().ok().filter(|limit| (0.0001..=64.0).contains(limit))
}

fn glass_limit() -> Option<f32> {
    static LIMIT: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| parse_glass_limit(&std::env::var("HAYT_GLASS_LIMIT").ok()?))
}

pub(super) fn keep_glass_source(shader: &Shader) -> bool {
    shader.stage == "pixel" && shader.hash == STATIC_GLASS_PIXEL && glass_limit().is_some()
}

fn static_glass(mesh: &str, pixel: &str, color: u64, blend: u64) -> bool {
    mesh == STATIC_GLASS_MESH && pixel == STATIC_GLASS_PIXEL && color == 115 && blend == 0x788843c3
}

/// `HAYT_CONSERVATIVE_GRID=1`: programs that bin volumes into a grid get every cell a volume touches.
///
/// The title draws a box for each light and fog volume into its view-space grids, one pixel a cell (35x20
/// at 1120x624), with conservative rasterization and no target: the pixel program tests its cell against the
/// volume and sets the volume's bit in the cell's mask. Apple GPUs lack conservative rasterization, so a
/// cell whose centre a box missed never ran, dropping the volume from the entire 32x32-pixel cell.
///
/// Such pipelines (conservative, a triangle vertex program without an input layout, no colour, depth or
/// stencil target, and a pixel program whose inputs are all flat) draw through
/// [`hayt_shader::emit::conservative_gs`]. Read once.
fn conservative_grid_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("HAYT_CONSERVATIVE_GRID"))
}

/// The layers a grid is drawn in (`HAYT_CONSERVATIVE_GRID_LAYERS`, a power of two up to 64; 8 unless set,
/// 1 for a single layer). A grid is roughly a tile or two on Apple Silicon, so spreading volumes across
/// layers distributes the pass across more GPU cores.
pub(crate) fn grid_layers() -> u32 {
    static LAYERS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LAYERS.get_or_init(|| {
        let asked = std::env::var("HAYT_CONSERVATIVE_GRID_LAYERS").ok().and_then(|v| v.trim().parse::<u32>().ok());
        if conservative_grid_on() {
            asked.filter(|n| n.is_power_of_two() && *n <= 64).unwrap_or(8)
        } else {
            1
        }
    })
}

/// Whether a pipeline with rasterizer state `r` and targets `t` draws volumes into a grid: conservative
/// triangles of a vertex program without an input layout, and no target.
fn volume_draw(r: &D3D12_RASTERIZER_DESC, t: &RenderTargets, vertex: bool, inputs: usize) -> bool {
    r.ConservativeRaster.0 != 0
        && r.FillMode != D3D12_FILL_MODE_WIREFRAME
        && vertex
        && inputs == 0
        && t.topology == 3
        && t.colors.iter().all(|&c| c == 0)
        && t.depth == 0
        && t.stencil == 0
}

/// Whether the drawings of such a pipeline may go side by side, each to a layer of its own, so that all cores of the GPU take
/// part (`HAYT_METAL_GRID_LAYERS`, bridge/metal/lamp-grid.h): it sorts volumes into a grid, and which of two drawings writes
/// first is nobody's to say. Not one that goes in the GPU's raster order, which holds within a layer only, and not one that
/// chooses a layer itself. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
fn side_by_side(volume: bool, in_order: bool, layered: bool) -> bool {
    volume && !in_order && !layered
}

/// [`volume_draw`] with a pixel program that runs identically over the grid's rectangles.
fn conservative_grid(r: &D3D12_RASTERIZER_DESC, t: &RenderTargets, vertex: bool, inputs: usize, pixel: Option<&[u8]>) -> bool {
    volume_draw(r, t, vertex, inputs) && pixel.is_some_and(hayt_shader::emit::only_flat_inputs)
}

/// `HAYT_WIRE_OVERLAY` (Windows side: the module that draws the overlay).
fn wire_overlay_on() -> bool {
    #[cfg(windows)]
    {
        crate::metal::wire_overlay::on()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

impl MetalPipeline {
    /// `HAYT_WIRE_OVERLAY`: this wire pipeline's first program with the bridge's coverage fragment program,
    /// drawing into the coverage and wire depth targets; made at its first use.
    #[cfg(windows)]
    pub(crate) fn wire_overlay(&self) -> Option<Handle> {
        if let Some(h) = self.overlay.get() {
            return *h;
        }
        let mut src = self.overlay_src.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(h) = self.overlay.get() {
            return *h;
        }
        let Some(src) = src.take() else {
            let _ = self.overlay.set(None);
            return None;
        };
        let started = std::time::Instant::now();
        let h = match crate::metal::metal().map(|m| m.wire_overlay_pipeline(&src.first, src.mesh, src.topology)) {
            Some(Ok(h)) => {
                tracing::info!(
                    first = %self.stages.first().map_or("", |(s, _)| s.hash.as_str()),
                    mesh = src.mesh,
                    build_ms = started.elapsed().as_millis() as u64,
                    "HAYT_WIRE_OVERLAY: overlay pipeline made"
                );
                Some(h)
            }
            Some(Err(e)) => {
                tracing::warn!(error = %e, mesh = src.mesh, "HAYT_WIRE_OVERLAY: overlay pipeline refused");
                None
            }
            None => None,
        };
        let _ = self.overlay.set(h);
        h
    }

    /// Whether this pipeline's draws are kept for `HAYT_WIRE_OVERLAY` (it has, or may still get, an overlay
    /// variant).
    #[cfg(windows)]
    pub(crate) fn has_wire_overlay(&self) -> bool {
        match self.overlay.get() {
            Some(h) => h.is_some(),
            None => self.overlay_src.lock().unwrap_or_else(|e| e.into_inner()).is_some(),
        }
    }

    /// The Metal pipeline to draw with into colour attachments of Metal formats `attached` (0: none): the title's
    /// own, or, where an attachment's format is not the one the title's pipeline names for it, one made with the
    /// attachment's. A pipeline made for R10G10B10A2 that draws into an R11G11B10 target stores its output in
    /// the wrong encoding for the target, so what the target is read back as is noise. Made once for each set
    /// of formats. `HAYT_METAL_RT_VARIANTS=0` keeps the title's pipeline.
    #[cfg(windows)]
    pub(crate) fn handle_for(&self, attached: &[u64; 8]) -> Handle {
        self.render.as_deref().map_or(self.handle, |r| r.handle_for(attached))
    }

    /// A Metal pipeline for one compute shader, or vertex (or mesh) and
    /// pixel shaders with the graphics state `g`; `None` (said once per
    /// reason, counted in [`refused`]) when it cannot be made.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<MetalPipeline> {
        Self::build(shaders, g, false)
    }

    /// Offline prebuild variant: compiles and archives the pipeline while
    /// skipping runtime-only static sampler tables and `MTLDepthStencilState`
    /// objects that are never bound to a command buffer.
    pub(crate) fn new_for_prebuild(
        shaders: &[Arc<Shader>],
        g: Option<&GraphicsState>,
    ) -> Option<MetalPipeline> {
        Self::build(shaders, g, true)
    }

    /// Stage-2 Metal IR pre-warming for a standalone vertex, mesh, or pixel
    /// shader: applies `HAYT_SHADER_REPLACE`, serializes its per-stage root
    /// signature, and invokes the bridge's `WARM_IR_ONLY` entry so the `.ir`
    /// cache is populated ahead of play.
    pub(crate) fn warm_shader_ir(shader: &Arc<Shader>) -> Result<(), String> {
        let m = crate::metal::metal().ok_or_else(|| "no Metal backend".to_owned())?;
        let vis = match shader.stage {
            "vertex" => Visibility::Vertex,
            "mesh" => Visibility::Mesh,
            "pixel" => Visibility::Pixel,
            "compute" => Visibility::All,
            other => return Err(format!("unsupported stage for Metal IR warm: {other}")),
        };
        let stage_shader = super::replaced(shader).unwrap_or_else(|| shader.clone());
        let translated = stage_shader
            .translated()
            .ok_or_else(|| "shader did not translate".to_owned())?;
        let dxil = stage_shader
            .dxil()
            .ok_or_else(|| "shader dxil unavailable".to_owned())?;
        if vis == Visibility::Mesh
            && super::link_mesh_outputs()
            && hayt_shader::emit::mesh_outputs(&dxil)
                .is_some_and(|o| o.bytes() > super::link_mesh_over())
        {
            Shader::release_dxil(&stage_shader);
            return Ok(());
        }
        if crate::mac_switches::air_direct() {
            let Some(hair) = direct_hair(&dxil) else {
                Shader::release_dxil(&stage_shader);
                return Err(format!("{} shader {} missing Direct-AIR HAIR payload", shader.stage, shader.hash));
            };
            let res = m.warm_shader_ir(hair, vis == Visibility::All);
            Shader::release_dxil(&stage_shader);
            return res;
        }
        let l = layout(&[(&translated.host, vis)], vis == Visibility::All, true);
        let container = with_root_signature(&dxil, &l.root.for_stage(vis).serialize())
            .map_err(|e| format!("root signature: {e}"))?;
        let res = m.warm_shader_ir(&container, vis == Visibility::All);
        Shader::release_dxil(&stage_shader);
        res
    }

    fn build(
        shaders: &[Arc<Shader>],
        g: Option<&GraphicsState>,
        prebuild: bool,
    ) -> Option<MetalPipeline> {
        let m = crate::metal::metal()?;
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none() && shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
            return refuse(2, "only vertex, mesh, pixel and compute stages are translated", shaders);
        }
        let mesh = find("mesh");
        let mut stages: Vec<(Arc<Shader>, Visibility)> = if let Some(cs) = compute {
            vec![(cs.clone(), Visibility::All)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms.clone(), Visibility::Mesh),
                (None, Some(vs)) => (vs.clone(), Visibility::Vertex),
                (None, None) => return refuse(2, "no vertex or mesh shader", shaders),
            };
            let mut v = vec![first];
            v.extend(find("pixel").map(|ps| (ps.clone(), Visibility::Pixel)));
            v
        };
        if stages.iter().any(|(s, _)| s.translated().is_none()) {
            return refuse(3, "a stage not translated", shaders);
        }
        // Mesh outputs over Metal's 32 KiB: translated again together with
        // the pixel shader, as the D3D12 path does.
        let linked_dual = g
            .and_then(|gs| graphics(gs).ok())
            .is_some_and(|(t, _, _, _)| is_dual_blend(t.blend[0]));
        let mut linked = false;
        if let Some(ms) = mesh.filter(|_| super::link_mesh_outputs())
            && let Some(bytes) = ms.dxil().and_then(|d| hayt_shader::emit::mesh_outputs(&d).map(|o| o.bytes()))
            && bytes > super::link_mesh_over()
            && let Some((ms, ps)) = super::translate_linked(ms, find("pixel").map(Arc::as_ref), linked_dual)
        {
            stages = vec![(ms, Visibility::Mesh)];
            stages.extend(ps.map(|ps| (ps, Visibility::Pixel)));
            linked = true;
        }
        // `HAYT_SHADER_REPLACE`: a named program's stage takes its replacement's
        // code, and the interface it binds through, in the translation's place: the layout, the
        // container below and the list's binds are all made from the stage as it is here.
        for (s, _) in &mut stages {
            if let Some(with) = super::replaced(s) {
                *s = with;
                // (No longer the pair's code, which the title's own two could stand in for.)
                linked = false;
            }
        }
        let host: Vec<(&hayt_shader::emit::HostShader, Visibility)> =
            stages.iter().map(|(s, v)| Some((&s.translated()?.host, *v))).collect::<Option<_>>()?;
        let layout = super::layout::layout(&host, compute.is_some(), true);
        let stage_samplers = |lay: &Layout, v: Visibility| {
            if prebuild {
                return 0;
            }
            #[cfg(windows)]
            {
                let s = lay.root.for_stage(v).samplers;
                if s.is_empty() { 0 } else { crate::descriptor::metal::static_sampler_table(&s).unwrap_or(0) }
            }
            #[cfg(not(windows))]
            {
                let _ = (lay, v);
                0
            }
        };
        if compute.is_some() {
            let compute_samplers = vec![stage_samplers(&layout, Visibility::All)];
            let Some(cs_dxil) = stages[0].0.dxil() else {
                return refuse(2, "missing compute shader dxil", shaders);
            };
            dump_compute(&shaders[0].hash, &layout.root, host[0].0, &cs_dxil);
            let Some(hair) = direct_hair(&cs_dxil) else {
                tracing::warn!(?shaders, "metal: compute shader missing Direct-AIR HAIR payload");
                return refuse(2, "missing direct AIR compute shader", shaders);
            };
            let rays = hayt_shader::emit::asks_ray_queries(&cs_dxil) == Some(true);
            let final_res = m.compute_pipeline_tagged(hair, if rays { crate::metal::bridge::TRACES_RAYS } else { 0 });
            // (Asked of the container: `host`'s own is empty once a lean shader has set it aside.)
            let heap_ray_queries = host[0].0.heap && rays;
            let structure_slots = hayt_shader::emit::queries::SLOT_STRUCTURE
                ..hayt_shader::emit::queries::SLOT_STRUCTURE + hayt_shader::emit::queries::STRUCTURES;
            let heap_only_rtas = heap_ray_queries && !host[0].0.root_srvs.iter().any(|s| structure_slots.contains(s));
            return match final_res {
                Ok(p) => {
                    Shader::release_dxil(&stages[0].0);
                    // Compute fault notes also name handles, even without GPU timing.
                    if names_handles() || encoder_handles() {
                        tracing::info!(handle = format_args!("{:#x}", p.handle), ?shaders, threads = ?p.threads, "metal: compute pipeline made");
                    }
                    let barrier_after = barrier_after_pipes().contains(&shaders[0].hash.to_ascii_lowercase());
                    let alias_before = reads_counts_elsewhere(&shaders[0].hash);
                    Some(count_made(0, MetalPipeline {
                    compute: true,
                    mesh: false,
                    handle: p.handle,
                    render: None,
                    #[cfg(feature = "diagnostics")]
                    render_log: None,
                    threads: p.threads,
                    depth: 0,
                    raster: Raster::default(),
                    layout,
                    #[cfg(windows)]
                    plans: stages.iter().map(|_| Default::default()).collect(),
                    stages,
                    geometry: None,
                    fused_geom: false,
                    grid_plain: None,
                    rect_vertex: None,
                    vertex_slots: 0,
                    rect_inputs: Vec::new(),
                    static_samplers: compute_samplers,
                    barrier_after,
                    alias_before,
                    hair_share: None,
                    overlay_src: Default::default(),
                    overlay: Default::default(),
                    traces: false,
                    heap_ray_queries,
                    heap_only_rtas,
                    writes: false,
                    pull: None,
                    #[cfg(windows)]
                    merge: None,
                }))
                }
                Err(_) if crate::metal::not_cached() => None,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "metal: compute pipeline refused");
                    refuse(2, "compute pipeline", shaders)
                }
            };
        }
        let Some(g) = g else {
            return refuse(2, "a graphics pipeline without its state", shaders);
        };
        let Some((inputs, vertex_slots, rect_elems)) = vertex_inputs(&g.inputs) else {
            return refuse(0, "an input layout Metal's vertex fetch cannot read", shaders);
        };
        let rect_inputs = if !inputs.is_empty() && g.topology.0 == RECTANGLES { rect_elems } else { Vec::new() };
        // Rectangle lists without input layouts: the geometry shader that adds
        // each rectangle's fourth corner, as on the D3D12 path (which refuses
        // those whose pixel shader reads non-provoking vertex values too).
        // Rectangle lists with input layouts run as plain vertex pipelines and
        // expand rectangles into triangles at submission (`primitive::expand_rects`).
        let first_dxil = stages[0].0.dxil();
        let pixel_dxil = stages.get(1).and_then(|(s, _)| s.dxil());
        // (Before a lean shader's container is set aside.)
        let traces = stages.iter().any(|(s, _)| s.dxil().is_some_and(|d| hayt_shader::emit::asks_ray_queries(&d) == Some(true)));
        let (geometry, fused_kind) = if rect_list(g, &inputs) {
            if stages[0].1 != Visibility::Vertex {
                return refuse(1, "a rectangle list without a vertex shader", shaders);
            }
            if pixel_dxil.as_deref().is_some_and(hayt_shader::emit::needs_vertex_deltas) {
                return refuse(1, "non-provoking vertex values in a rectangle list", shaders);
            }
            let Some(vs_dxil) = first_dxil.as_deref() else {
                return refuse(1, "missing vertex shader dxil", shaders);
            };
            match hayt_shader::emit::rectangle_gs(vs_dxil) {
                Ok(gs) => (Some(gs), Some(hayt_shader::emit::FusedGeom::Rectangle)),
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "metal: no rectangle geometry shader");
                    return refuse(1, "no rectangle geometry shader", shaders);
                }
            }
        } else {
            (None, None)
        };
        let (mut targets, depth_args, depth_used, raster) = match graphics(g) {
            Ok(t) => t,
            Err(why) => return refuse(2, why, shaders),
        };
        // `HAYT_HAIR_BLUR`: the blurred hair is blended over the picture, not put in its place.
        let left = crate::metal::hair_blur::left();
        let pixel = stages.iter().find(|(_, v)| *v == Visibility::Pixel);
        let mut hair_share = pixel.and_then(|(s, _)| crate::metal::hair_blur::share(&s.hash, left));
        if hair_share.is_some_and(|share| share > 0.0) {
            match crate::metal::hair_blur::blended(targets.blend[0]) {
                Some(word) => targets.blend[0] = word,
                None => hair_share = None,
            }
        }
        // `HAYT_CONSERVATIVE_GRID`: the geometry shader that covers every cell a volume touches.
        let grid = geometry.is_none()
            && conservative_grid_on()
            && conservative_grid(
                &g.rasterizer,
                &targets,
                stages[0].1 == Visibility::Vertex,
                inputs.len(),
                pixel_dxil.as_deref(),
            );
        let (geometry, fused_kind) = if grid {
            let culled = match raster.cull {
                1 => hayt_shader::emit::Culled::Front,
                2 => hayt_shader::emit::Culled::Back,
                _ => hayt_shader::emit::Culled::None,
            };
            let layers = grid_layers();
            let gs = first_dxil.as_deref().and_then(|vs_dxil| {
                hayt_shader::emit::conservative_gs(vs_dxil, culled, raster.winding == 1, layers)
                    .inspect_err(|e| tracing::warn!(error = %e, ?shaders, "HAYT_CONSERVATIVE_GRID: no geometry shader; drawn as before"))
                    .ok()
            });
            let fk = gs.as_ref().map(|_| hayt_shader::emit::FusedGeom::Conservative {
                culled,
                ccw: raster.winding == 1,
                layers,
            });
            (gs, fk)
        } else {
            (geometry, fused_kind)
        };
        let is_mesh = stages[0].1 == Visibility::Mesh;
        let dual_blend = is_dual_blend(targets.blend[0]);
        let mut has_geometry = geometry.is_some();
        let fused_geom_hair: Option<Vec<u8>> = if has_geometry
            && crate::mac_switches::air_direct()
            && let Some(fk) = fused_kind
            && let Some(vs_bytes) = stages[0].0.raw_container()
        {
            let opts = stages[0].0.options.unwrap_or_else(crate::shader_cache::runtime_options);
            let invoke = || hayt_shader::emit::translate_fused_geom(&vs_bytes, opts, fk);
            #[cfg(windows)]
            let made = {
                use crate::shader_cache::capture;
                use hayt_shader::emit::trace::{Kind, Request, ResultRef};
                let request = Request { first: &vs_bytes, options: opts, kind: Kind::Fused(fk) };
                capture::shader(request, invoke, |hair| ResultRef::Fused(hair))
            };
            #[cfg(not(windows))]
            let made = invoke();
            made.ok()
        } else {
            None
        };
        let mut geometry_bytes = if fused_geom_hair.is_some() { Some(Vec::new()) } else { geometry.clone() };
        let geom_direct = !has_geometry || fused_geom_hair.is_some();
        // TBDR raster order groups only serialize single-sample, non-layered
        // fragments at the same pixel. Fall back to locked spinloops for MSAA
        // or `SV_RenderTargetArrayIndex` pipelines.
        let rog_unsafe = targets.samples > 1
            || first_dxil.as_deref().is_some_and(|d| dxil_has_rt_array_index(d, hayt_shader::FourCC::OSG1))
            || pixel_dxil.as_deref().is_some_and(|d| dxil_has_rt_array_index(d, hayt_shader::FourCC::ISG1));
        // When `dual_blend` is active under Direct-AIR, re-translate the pixel
        // shader with `dual_source: true` so its `HAIR` emits `(0, 1)` blend metadata
        // (unless a linked mesh+pixel pair already produced a `dual:1` `HAIR`).
        if dual_blend
            && geom_direct
            && let Some((ps_shader, _)) = stages.get(1)
            && let Some(h) = pixel_dxil.as_deref().and_then(direct_hair)
            && !hair_has_dual_source(h)
        {
            let mut opts = ps_shader.options.unwrap_or_else(crate::shader_cache::runtime_options);
            opts.dual_source = true;
            if let Ok(rep) = ps_shader.retranslate_with(opts)
                && let Some(tr) = rep.translated()
                && direct_hair(&tr.host.dxil).is_some_and(hair_has_dual_source)
            {
                stages[1].0 = rep;
            }
        }
        if rog_unsafe
            && let Some((ps_shader, _)) = stages.get(1)
            && ps_shader.dxil().as_deref().and_then(direct_hair).is_some_and(hair_uses_rog)
        {
            let mut opts = ps_shader.options.unwrap_or_else(crate::shader_cache::runtime_options);
            opts.hair_order = false;
            if let Ok(rep) = ps_shader.retranslate_with(opts) {
                tracing::debug!(?shaders, samples = targets.samples, "HAYT_HAIR_ORDER: falling back to atomic locks for MSAA/layered pipeline");
                stages[1].0 = rep;
            }
        }
        let in_order = stages.get(1).is_some_and(|(s, _)| s.dxil().as_deref().and_then(direct_hair).is_none_or(hair_uses_rog));
        let volume = volume_draw(&g.rasterizer, &targets, stages[0].1 == Visibility::Vertex, inputs.len());
        targets.apart = side_by_side(volume && targets.samples <= 1, in_order, rog_unsafe);
        let stage_dxils: Vec<Option<std::borrow::Cow<'_, [u8]>>> = stages
            .iter()
            .take(2)
            .map(|(s, _)| s.dxil())
            .collect();
        let mut use_hair = [false, false];
        for (i, d_opt) in stage_dxils.iter().enumerate() {
            let hair = d_opt.as_deref().and_then(direct_hair);
            let has_hair = hair.is_some();
            let dual_ok = !(i == 1 && dual_blend) || hair.is_some_and(hair_has_dual_source);
            let stage_geom_ok = if i == 0 { geometry.is_none() } else { geom_direct };
            use_hair[i] = stage_geom_ok
                && crate::mac_switches::air_direct()
                && dual_ok
                && has_hair;
            if crate::mac_switches::air_direct() && !use_hair[i] && has_hair {
                let st = if i == 1 { "pair_ps" } else if is_mesh { "pair_ms" } else { "pair_vs" };
                let why = if !stage_geom_ok {
                    "geometry"
                } else if !dual_ok {
                    "dual_blend"
                } else {
                    "other"
                };
                if !(i == 0 && fused_geom_hair.is_some()) {
                    hayt_shader::emit::air::record_reject(st, why.to_owned());
                }
            }
        }
        if crate::mac_switches::air_direct() {
            for (i, d_opt) in stage_dxils.iter().enumerate() {
                if (i == 0 && has_geometry) || (i == 1 && has_geometry && !geom_direct) {
                    continue;
                }
                if !use_hair[i] {
                    let reason = if d_opt.as_deref().and_then(direct_hair).is_none() {
                        "missing Direct-AIR HAIR payload"
                    } else if i == 1 && dual_blend {
                        "Direct-AIR HAIR payload lacks dual-source metadata"
                    } else {
                        "Direct-AIR HAIR payload unavailable"
                    };
                    tracing::warn!(
                        stage = stages[i].0.stage,
                        hash = %stages[i].0.hash,
                        reason,
                        ?shaders,
                        "metal: render pipeline stage missing Direct-AIR HAIR payload"
                    );
                    return refuse(2, reason, shaders);
                }
            }
        }
        // A fused geometry pipeline supplies its own first stage below. Keep
        // the original vertex container for the plain grid fallback.
        let Some(containers) = stage_containers(&stages, &layout.root, use_hair, None) else {
            return refuse(2, "container", shaders);
        };
        let glass = if let Some(limit) = glass_limit()
            && let (Some(ms), Some(ps)) = (mesh, find("pixel"))
            && static_glass(&ms.hash, &ps.hash, targets.colors[0], targets.blend[0])
            && Arc::ptr_eq(&stages[0].0, ms)
            && stages.get(1).is_some_and(|(shader, _)| Arc::ptr_eq(shader, ps))
        {
            let mut options = ps.options.unwrap_or_else(crate::shader_cache::runtime_options);
            options.reflection_limit = Some(limit.to_bits());
            let variant = ps
                .raw_container()
                .and_then(|bytes| super::translate("pixel", &bytes, Some(options)).0.ok())
                .filter(|changed| stage_dxils.get(1).and_then(|d| d.as_deref()) != Some(changed.host.dxil.as_slice()))
                .and_then(|changed| {
                    if options.air_direct
                        && let Some(hair) = direct_hair(&changed.host.dxil)
                    {
                        return Some(hair.to_vec());
                    }
                    with_root_signature(&changed.host.dxil, &layout.root.for_stage(Visibility::Pixel).serialize()).ok()
                });
            tracing::info!(limit, ready = variant.is_some(), "HAYT_GLASS_LIMIT: static glass pixel shader");
            variant
        } else {
            None
        };
        let make_hair_vsrc = |uh: [bool; 2], fh: &Option<Vec<u8>>, gbytes: &Option<Vec<u8>>| VariantSource {
            stages: stages.clone(),
            root: layout.root.clone(),
            use_hair: uh,
            fused_geom_hair: fh.clone(),
            glass: glass.clone(),
            geometry: gbytes.clone(),
            mesh: is_mesh,
            targets,
            inputs: inputs.clone(),
        };
        let share = shared_pso();
        let mut kind = if has_geometry { 3 } else if is_mesh { 2 } else { 1 };
        let mut use_glass_frag = false;
        let result = match glass.as_deref() {
            Some(bytes) => {
                let first = match (&fused_geom_hair, &geometry) {
                    (Some(fh), _) => Program::Geometry { vertex: fh, geometry: &[] },
                    (None, Some(gs)) => Program::Geometry { vertex: &containers[0], geometry: gs },
                    (None, None) if is_mesh => Program::Mesh(containers[0].as_ref()),
                    (None, None) => Program::Vertex(containers[0].as_ref()),
                };
                let make_vsrc = || make_hair_vsrc(use_hair, &fused_geom_hair, &geometry_bytes);
                use_glass_frag = true;
                render_shared(m, share, first, Some(bytes), &targets, &inputs, make_vsrc).or_else(|error| {
                    // An early cache-only miss is retried at first use. The caller
                    // discards any fallback built during that probe.
                    if crate::metal::not_cached() {
                        return Err(error);
                    }
                    tracing::warn!(%error, "HAYT_GLASS_LIMIT: retrying the original pipeline");
                    use_glass_frag = false;
                    let fragment = (containers.len() > 1).then(|| containers[1].as_ref());
                    render_shared(m, share, first, fragment, &targets, &inputs, make_vsrc)
                })
            }
            None => {
                let first = match (&fused_geom_hair, &geometry) {
                    (Some(fh), _) => Program::Geometry { vertex: fh, geometry: &[] },
                    (None, Some(gs)) => Program::Geometry { vertex: &containers[0], geometry: gs },
                    (None, None) if is_mesh => Program::Mesh(containers[0].as_ref()),
                    (None, None) => Program::Vertex(containers[0].as_ref()),
                };
                let fragment = (containers.len() > 1).then(|| containers[1].as_ref());
                let make_vsrc = || make_hair_vsrc(use_hair, &fused_geom_hair, &geometry_bytes);
                render_shared(m, share, first, fragment, &targets, &inputs, make_vsrc)
            }
        };
        // Same pipeline without the grid's geometry shader: for draws that are not triangle lists,
        // passes without the grid's layers, and fallback if Metal refuses the geometry pipeline.
        let mut grid_plain = None;
        let result = if grid && has_geometry {
            let fragment = (containers.len() > 1).then(|| containers[1].as_ref());
            let make_plain_vsrc = || VariantSource {
                stages: stages.clone(),
                root: layout.root.clone(),
                use_hair,
                fused_geom_hair: None,
                glass: glass.clone(),
                geometry: None,
                mesh: false,
                targets,
                inputs: inputs.clone(),
            };
            match (result, render_shared(m, share, Program::Vertex(&containers[0]), fragment, &targets, &inputs, make_plain_vsrc)) {
                (Ok((r, s)), Ok((plain, _))) => {
                    grid_plain = Some(plain);
                    tracing::info!(?shaders, cull = raster.cull, layers = grid_layers(), "HAYT_CONSERVATIVE_GRID: draws into every cell its volumes touch");
                    Ok((r, s))
                }
                (Err(e), Ok((plain, s))) => {
                    if crate::metal::not_cached() {
                        return None;
                    }
                    tracing::warn!(error = %e, ?shaders, "HAYT_CONSERVATIVE_GRID: refused; drawn as before");
                    has_geometry = false;
                    geometry_bytes = None;
                    kind = 1;
                    Ok((plain, s))
                }
                (made, Err(e)) => {
                    drop(made);
                    Err(e)
                }
            }
        } else {
            result
        };
        let is_fused = fused_geom_hair.is_some();
        let _ = (geometry_bytes, is_fused);
        let frag_used = if use_glass_frag {
            glass.as_deref()
        } else {
            (containers.len() > 1).then(|| containers[1].as_ref())
        };
        let (render, shared) = match result {
            Ok((render, shared)) => {
                if shared {
                    SHARED[kind - 1].fetch_add(1, Ordering::Relaxed);
                }
                (render, shared)
            }
            Err(_) if crate::metal::not_cached() => return None,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "metal: render pipeline refused");
                return refuse(2, "render pipeline", shaders);
            }
        };
        // `HAYT_METAL_RECT_VERTEX=1`: sibling plain vertex pipeline for
        // eligible input-layout-free rectangle lists. Runs before `release_dxil`
        // and includes `prebuild` so offline prewarm warms the rect-vertex PSO.
        let mut rect_vertex = None;
        if has_geometry
            && matches!(fused_kind, Some(hayt_shader::emit::FusedGeom::Rectangle))
            && !grid
            && crate::mac_switches::rect_vertex()
        {
            let made: Result<Option<Handle>, String> = (|| {
                let Some(vs) = stages[0].0.translate_rectangles()? else {
                    return Ok(None);
                };
                let first_host = &stages[0].0.translated().ok_or("it has no first translation")?.host;
                if !binds_alike(&vs, first_host) {
                    return Err("it does not bind as the first".into());
                }
                let vs_bytes = if crate::mac_switches::air_direct() {
                    direct_hair(&vs.dxil)
                        .ok_or_else(|| "missing Direct-AIR HAIR payload".to_owned())?
                        .to_vec()
                } else {
                    with_root_signature(&vs.dxil, &layout.root.for_stage(stages[0].1).serialize())
                        .map_err(|e| e.to_string())?
                };
                Ok(Some(m.render_pipeline(Program::Vertex(&vs_bytes), frag_used, &targets, &inputs)?.handle))
            })();
            match made {
                Ok(Some(h)) => {
                    tracing::info!(?shaders, why = "made", "HAYT_METAL_RECT_VERTEX: a vertex program for its rectangles");
                    rect_vertex = Some(h);
                }
                Ok(None) => {
                    tracing::info!(?shaders, why = "not a program for it", "HAYT_METAL_RECT_VERTEX: a vertex program for its rectangles");
                }
                Err(_) if crate::metal::not_cached() => return None,
                Err(e) => {
                    tracing::info!(?shaders, why = %e, "HAYT_METAL_RECT_VERTEX: a vertex program for its rectangles");
                }
            }
        }
        for (s, _) in &stages {
            Shader::release_dxil(s);
        }
        // With the bridge's GPU times or frame pipelines: which programs a render pipeline it names holds.
        if names_handles() && !shared {
            tracing::info!(handle = format_args!("{:#x}", render.handle), ?shaders, "metal: render pipeline made");
        }
        #[cfg(windows)]
        let depth = if depth_used && !prebuild { m.depth_state(depth_args).unwrap_or(0) } else { 0 };
        #[cfg(not(windows))]
        let depth = {
            let _ = (depth_args, depth_used);
            0
        };
        let static_samplers = stages.iter().map(|&(_, v)| stage_samplers(&layout, v)).collect();
        // `HAYT_WIRE_OVERLAY`: wires with no input layout and no geometry program, that write no UAV or
        // title memory (atomics, counters are not scene geometry), keep their first program for the overlay.
        let writes = stages.iter().any(|(s, _)| {
            s.translated().is_none_or(|t| t.host.memory_writes || t.host.heap_writes || !t.host.root_uavs.is_empty())
        });
        let stores = writes || stages.iter().any(|(s, _)| s.translated().is_none_or(|t| t.host.reach.stores));
        // `HAYT_METAL_MERGE_DRAWS`: the mesh program as the title has it (not a linked pair's or a
        // replacement), where the order of its draws cannot show.
        #[cfg(windows)]
        let merge = (is_mesh
            && !prebuild
            && crate::mesh_run::on()
            && crate::mesh_run::order_free(&targets.colors, targets.alpha_to_coverage, depth_args.compare, depth_args.stencil != 0)
            && !writes
            && !has_geometry
            && grid_plain.is_none()
            && !use_glass_frag
            && hair_share.is_none()
            && mesh.is_some_and(|ms| Arc::ptr_eq(&stages[0].0, ms)))
        .then(|| {
            Arc::new(MergeSlot {
                source: std::sync::Mutex::new(Some(MergeSource { stages: stages.clone(), root: layout.root.clone(), use_hair, targets })),
                made: Default::default(),
            })
        });
        let raster = Raster { scene_wire: raster.scene_wire && !writes, ..raster };
        // `HAYT_METAL_MESH_PULL`: the mesh program as the title has it, with none of the variants
        // that change what a pipeline draws. A pair was linked only to bring the mesh stage's
        // outputs under Metal's limit, which a vertex program is not held to: its pulled form is
        // made of the title's own two programs ([`unlinked_pixel`]). A pre-build makes it too, so
        // that a run on Apple 7 and 8 finds both of its pipelines in the archive.
        let own_pixel = (linked && crate::mac_switches::mesh_pull_mib() != 0).then(|| {
            let theirs = stages.get(1).map(|(s, _)| s);
            match (find("pixel"), theirs) {
                (Some(own), Some(theirs)) => unlinked_pixel(own, theirs, dual_blend, rog_unsafe).map(Some),
                (None, None) => Some(None),
                _ => None,
            }
        });
        let pull = if is_mesh
            && crate::mac_switches::mesh_pull_mib() != 0
            && !has_geometry
            && grid_plain.is_none()
            && !use_glass_frag
            && hair_share.is_none()
            && !raster.scene_wire
            && !matches!(own_pixel, Some(None))
            && let Some(ms) = mesh.filter(|ms| linked || Arc::ptr_eq(&stages[0].0, ms))
        {
            let own = own_pixel.flatten().flatten();
            let own_dxil = own.as_ref().and_then(|ps| ps.dxil());
            let fragment = if linked {
                own_dxil.as_deref().and_then(direct_hair)
            } else {
                (containers.len() > 1).then(|| containers[1].as_ref())
            };
            let pixel = if linked { own.as_deref() } else { stages.get(1).map(|(s, _)| &**s) };
            let pull = PullPipeline::new(m, ms, pixel, fragment, &targets, prebuild);
            drop(own_dxil);
            if linked {
                Shader::release_dxil(ms);
                own.iter().for_each(Shader::release_dxil);
            }
            // (A probe of the compiled pipelines that found the pulled form missing is made
            // again whole at first use, as for the pipeline itself.)
            if pull.is_none() && crate::metal::not_cached() {
                return None;
            }
            pull
        } else {
            None
        };
        let overlay_src = (raster.scene_wire && wire_overlay_on() && !has_geometry && inputs.is_empty() && !prebuild)
            .then(|| Box::new(OverlaySrc { first: containers[0].as_ref().to_vec(), mesh: is_mesh, topology: targets.topology }));
        let handle = render.handle;
        let threads = render.threads;
        #[cfg(feature = "diagnostics")]
        let render_log = {
            let first = match &geometry {
                Some(gs) if has_geometry => Program::Geometry { vertex: &containers[0], geometry: gs },
                _ if is_mesh => Program::Mesh(containers[0].as_ref()),
                _ => Program::Vertex(containers[0].as_ref()),
            };
            Some(render_log(&crate::metal::render_key(first, frag_used, &targets, &inputs), shared))
        };
        #[cfg(not(feature = "diagnostics"))]
        let _ = (use_glass_frag, frag_used);
        Some(count_made(kind, MetalPipeline {
            compute: false,
            mesh: is_mesh,
            handle,
            render: Some(render),
            #[cfg(feature = "diagnostics")]
            render_log,
            threads,
            depth,
            raster,
            layout,
            #[cfg(windows)]
            plans: stages.iter().map(|_| Default::default()).collect(),
            stages,
            geometry: has_geometry.then_some(threads),
            fused_geom: has_geometry && fused_geom_hair.is_some(),
            grid_plain,
            rect_vertex,
            vertex_slots,
            rect_inputs,
            static_samplers,
            barrier_after: false,
            alias_before: false,
            hair_share,
            overlay_src: std::sync::Mutex::new(overlay_src),
            overlay: Default::default(),
            traces,
            heap_ray_queries: false,
            heap_only_rtas: false,
            writes: stores,
            pull,
            #[cfg(windows)]
            merge,
        }))
    }
}

/// The meshlet cull and the program that packs the instances after it. Both reach the instance counts through a view of
/// one physical section, and the culls before them count through a raw view of all geometry memory: another GPU address
/// of the same memory, whose words a barrier without `MTL4VisibilityOptionResourceAlias` need not show. With the old
/// counts far trees blink and small things lose their shadow. A list, not a rule: which memory a program reaches through
/// its descriptor indices is known on the GPU only. In a build of the title with other programs nothing changes.
/// Adapted from an earlier GPL-3.0-or-later project (see NOTICE).
const ALIAS_BEFORE: [&str; 2] = ["4fb416369fc50b6e", "c1488f485ad606fb"];

fn reads_counts_elsewhere(hash: &str) -> bool {
    ALIAS_BEFORE.iter().any(|h| h.eq_ignore_ascii_case(hash))
}

/// Returns true when two translations of the same shader bind identical host inputs.
fn binds_alike(a: &hayt_shader::emit::HostShader, b: &hayt_shader::emit::HostShader) -> bool {
    a.user_data == b.user_data
        && a.samplers == b.samplers
        && a.static_samplers == b.static_samplers
        && a.root_cbvs == b.root_cbvs
        && a.root_srvs == b.root_srvs
        && a.root_uavs == b.root_uavs
        && a.root_srv_bytes == b.root_srv_bytes
        && (a.memory, a.memory_writes, a.view_addresses, a.heap, a.heap_writes, a.view_marks)
            == (b.memory, b.memory_writes, b.view_addresses, b.heap, b.heap_writes, b.view_marks)
}

/// Parses a comma-separated list of compute shader hashes for
/// `HAYT_METAL_BARRIER_AFTER_PIPES` (case-insensitive, trimmed).
fn parse_barrier_after_pipes(raw: &str) -> std::collections::HashSet<String> {
    raw.split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Opt-in compute shader hashes (`HAYT_METAL_BARRIER_AFTER_PIPES=<hash,...>`,
/// default empty/off) after which Metal emits a targeted compute memory barrier.
fn barrier_after_pipes() -> &'static std::collections::HashSet<String> {
    static PIPES: std::sync::OnceLock<std::collections::HashSet<String>> = std::sync::OnceLock::new();
    PIPES.get_or_init(|| {
        let set = std::env::var("HAYT_METAL_BARRIER_AFTER_PIPES")
            .ok()
            .map(|v| parse_barrier_after_pipes(&v))
            .unwrap_or_default();
        if !set.is_empty() {
            tracing::info!(
                count = set.len(),
                "HAYT_METAL_BARRIER_AFTER_PIPES: emitting targeted compute barrier after {} pipeline(s)",
                set.len()
            );
        }
        set
    })
}

/// Whether pipelines are logged with the handle the bridge names them by: with
/// `HAYT_METAL_GPU_TIMES` (its per-pipeline times) or `HAYT_METAL_FRAME_LEVELS=2`
/// (its per-frame pipeline counts).
fn names_handles() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::switch::on("HAYT_METAL_GPU_TIMES")
            || std::env::var("HAYT_METAL_FRAME_LEVELS").as_deref() == Ok("2")
    })
}

// Match error_encoders() in the bridge, including an explicit opt-out.
fn encoder_handles() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("HAYT_METAL_ERROR_ENCODERS").is_some_and(|v| !v.is_empty() && v != "0")
    })
}

/// Counts a pipeline made of kind `kind` (compute, vertex, mesh, geometry).
fn count_made(kind: usize, p: MetalPipeline) -> MetalPipeline {
    MADE[kind].fetch_add(1, Ordering::Relaxed);
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_air_borrows_the_same_payload_and_checks_the_whole_envelope() {
        let mut empty = [0; 32];
        empty[..4].copy_from_slice(b"DXBC");
        empty[24..28].copy_from_slice(&32u32.to_le_bytes());
        let mut stage = with_root_signature(&empty, b"payload").unwrap();
        assert!(direct_hair(&stage).is_none());
        let first = u32::from_le_bytes(stage[32..36].try_into().unwrap()) as usize;
        stage[first..first + 4].copy_from_slice(b"HAIR");
        let mut dxil = with_root_signature(&stage, b"root").unwrap();
        let rooted = with_root_signature(&dxil, &[0; 4]).unwrap();
        let payload = direct_hair(&dxil).unwrap();
        assert_eq!(Some(payload), hayt_shader::emit::air::extract_hair_part(&rooted));
        assert!(dxil.as_ptr_range().contains(&payload.as_ptr()));

        dxil.pop();
        assert!(direct_hair(&dxil).is_none());
        let size = dxil.len() as u32;
        dxil[24..28].copy_from_slice(&size.to_le_bytes());
        assert!(direct_hair(&dxil).is_none());
    }

    #[test]
    fn static_glass_requires_the_exact_pair_and_state() {
        assert!(static_glass(STATIC_GLASS_MESH, STATIC_GLASS_PIXEL, 115, 0x788843c3));
        assert!(!static_glass("other", STATIC_GLASS_PIXEL, 115, 0x788843c3));
        assert!(!static_glass(STATIC_GLASS_MESH, "other", 115, 0x788843c3));
        assert!(!static_glass(STATIC_GLASS_MESH, STATIC_GLASS_PIXEL, 114, 0x788843c3));
        assert!(!static_glass(STATIC_GLASS_MESH, STATIC_GLASS_PIXEL, 115, 0));
        assert_eq!(parse_glass_limit("0.25"), Some(0.25));
        for value in ["", "0", "-1", "NaN", "inf", "65"] {
            assert_eq!(parse_glass_limit(value), None);
        }
    }

    #[test]
    fn d3d12_render_state_values_become_metals() {
        // ZERO, ONE, SRC_ALPHA, INV_SRC_ALPHA, DEST_COLOR, BLEND_FACTOR.
        let got: Vec<u64> = [1, 2, 5, 6, 9, 14].iter().map(|&b| blend_factor(D3D12_BLEND(b))).collect();
        assert_eq!(got, [0, 1, 4, 5, 6, 11]);
        assert_eq!(blend_op(D3D12_BLEND_OP_REV_SUBTRACT), 2);
        assert_eq!(compare(D3D12_COMPARISON_FUNC_LESS_EQUAL), 3);
        assert_eq!(compare(D3D12_COMPARISON_FUNC(0)), 7);
        assert_eq!(stencil_op(D3D12_STENCIL_OP_REPLACE), 2);
        assert_eq!(write_mask(0xf), 0xf);
        assert_eq!(write_mask(1), 8, "red");
        assert_eq!(write_mask(8), 1, "alpha");
    }

    /// A pipeline is made again only where an attachment's format is not the one the pipeline names, and only for
    /// attachments that are there: R10G10B10A2 (90) drawing into R11G11B10 (92).
    #[test]
    fn a_pipeline_follows_the_formats_of_its_attachments() {
        let wanted = [90, 70, 0, 0, 0, 0, 0, 0];
        assert_eq!(retargeted(&wanted, &[90, 70, 0, 0, 0, 0, 0, 0]), None);
        assert_eq!(retargeted(&wanted, &[0; 8]), None, "no attachments open");
        assert_eq!(retargeted(&wanted, &[92, 70, 0, 0, 0, 0, 0, 0]), Some([92, 70, 0, 0, 0, 0, 0, 0]));
        // An attachment the pipeline names no target for is left to the pass.
        assert_eq!(retargeted(&wanted, &[90, 70, 53, 0, 0, 0, 0, 0]), None);
        assert_eq!(retargeted(&wanted, &[90, 92, 0, 0, 0, 0, 0, 0]), Some([90, 92, 0, 0, 0, 0, 0, 0]));
    }

    #[test]
    fn graphics_state_becomes_targets_depth_and_raster() {
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[0].0 = 28;
        g.targets.RTFormats[1].0 = 10;
        g.depth_format.0 = 20;
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.rasterizer.FrontCounterClockwise = true.into();
        let (t, d, used, r) = graphics(&g).unwrap();
        assert_eq!(t.colors[..3], [mtl::RGBA8_UNORM, mtl::RGBA16_FLOAT, 0]);
        assert_eq!((t.depth, t.stencil), (mtl::DEPTH32_FLOAT_STENCIL8, mtl::DEPTH32_FLOAT_STENCIL8));
        assert_eq!(t.topology, 3);
        assert!(used);
        assert_eq!((d.compare, d.write, d.stencil), (1, 1, 0), "less, written, no stencil");
        assert_eq!((r.cull, r.winding, r.clip), (0, 1, 0));
        // D3D12's default blend: one, zero, add, every channel.
        assert_eq!(t.blend[0], blend_word(false, [1, 0, 0], [1, 0, 0], 15));
    }

    #[test]
    fn only_conservative_draws_without_targets_bin_volumes() {
        let mut g = GraphicsState::default();
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        let (t, ..) = graphics(&g).unwrap();
        let mut r = g.rasterizer;
        assert!(!conservative_grid(&r, &t, true, 0, Some(b"")), "not conservative");
        r.ConservativeRaster.0 = 1;
        assert!(!conservative_grid(&r, &t, true, 0, None), "no pixel program");
        assert!(!conservative_grid(&r, &t, true, 0, Some(b"")), "inputs not readable");
        assert!(volume_draw(&r, &t, true, 0));
        assert!(!volume_draw(&r, &t, false, 0), "a mesh program");
        assert!(!volume_draw(&r, &t, true, 1), "an input layout");
        for change in [
            |t: &mut RenderTargets| t.colors[2] = mtl::RGBA8_UNORM,
            |t: &mut RenderTargets| t.depth = mtl::DEPTH32_FLOAT_STENCIL8,
            |t: &mut RenderTargets| t.topology = 1,
        ] {
            let (mut other, ..) = graphics(&g).unwrap();
            change(&mut other);
            assert!(!volume_draw(&r, &other, true, 0));
        }
        assert!(side_by_side(true, false, false));
        for (volume, in_order, layered) in [(false, false, false), (true, true, false), (true, false, true)] {
            assert!(!side_by_side(volume, in_order, layered));
        }
    }

    #[test]
    fn two_programs_get_an_alias_barrier() {
        assert!(super::ALIAS_BEFORE.iter().all(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit())));
        assert!(super::reads_counts_elsewhere("C1488F485AD606FB") && super::reads_counts_elsewhere("4fb416369fc50b6e"));
        assert!(!super::reads_counts_elsewhere("4fb41636") && !super::reads_counts_elsewhere(""));
    }

    #[test]
    fn parse_barrier_after_pipes_trims_and_lowercases() {
        assert!(parse_barrier_after_pipes("").is_empty());
        assert!(parse_barrier_after_pipes(" , , ").is_empty());
        let set = parse_barrier_after_pipes(" D511F57AB09C0A90 , 214cae4f6e1ef745, ");
        assert_eq!(set.len(), 2);
        assert!(set.contains("d511f57ab09c0a90"));
        assert!(set.contains("214cae4f6e1ef745"));
    }

    /// A render pipeline owns its distinct target-format variants without
    /// duplicating its base handle when a failed variant falls back.
    #[test]
    fn a_render_pipeline_owns_its_variants_without_duplicating_base_handle() {
        let r = SharedRender::new(7, [0; 3], None);
        assert_eq!(r.owned(), [7], "no variants yet");
        r.variants.lock().unwrap().insert([1; 8], 7);
        assert_eq!(r.owned(), [7], "fallback handle equal to base is not duplicated");
        r.variants.lock().unwrap().insert([2; 8], 11);
        let mut owned = r.owned();
        owned.sort_unstable();
        assert_eq!(owned, [7, 11]);
        // Made-up handles: never released.
        std::mem::forget(r);
    }

    /// Title pipelines that hold one render pipeline keep it alive.
    #[test]
    fn a_render_pipeline_lives_while_a_title_pipeline_holds_it() {
        let r = Arc::new(SharedRender::new(0, [4, 2, 1], None));
        let held = r.clone();
        drop(r);
        assert_eq!(held.threads, [4, 2, 1]);
        assert_eq!(Arc::strong_count(&held), 1);
    }

    /// One key, one making: later asks get what the first made while
    /// anything holds it; a failure is not kept.
    #[test]
    fn a_key_is_made_once_while_held() {
        let cache = Shared::<u32>::default();
        let made = std::sync::atomic::AtomicUsize::new(0);
        let make = |v: u32| {
            made.fetch_add(1, Ordering::Relaxed);
            Ok(Arc::new(v))
        };
        let (a, hit) = cache.get_or_make([1; 32], || make(10)).unwrap();
        assert!(!hit);
        let (b, hit) = cache.get_or_make([1; 32], || make(20)).unwrap();
        assert!(hit && Arc::ptr_eq(&a, &b) && *b == 10);
        let (c, _) = cache.get_or_make([2; 32], || make(30)).unwrap();
        assert_eq!(*c, 30, "another key");
        drop((a, b));
        let (d, hit) = cache.get_or_make([1; 32], || make(40)).unwrap();
        assert!(!hit && *d == 40, "made again once nothing held it");
        assert!(cache.get_or_make([3; 32], || Err("refused".to_owned())).is_err());
        let (e, hit) = cache.get_or_make([3; 32], || make(50)).unwrap();
        assert!(!hit && *e == 50, "a failure is not kept");
        assert_eq!(made.load(Ordering::Relaxed), 4);
    }

    /// Eight workers asking for one key at once: one makes it, the others
    /// wait and get it.
    #[test]
    fn workers_asking_for_one_key_at_once_make_it_once() {
        let cache = Arc::new(Shared::<u32>::default());
        let made = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let workers: Vec<_> = (0..8)
            .map(|_| {
                let (cache, made) = (cache.clone(), made.clone());
                std::thread::spawn(move || {
                    cache
                        .get_or_make([9; 32], || {
                            made.fetch_add(1, Ordering::Relaxed);
                            std::thread::sleep(std::time::Duration::from_millis(50));
                            Ok(Arc::new(7))
                        })
                        .unwrap()
                        .0
                })
            })
            .collect();
        let got: Vec<Arc<u32>> = workers.into_iter().map(|w| w.join().unwrap()).collect();
        assert_eq!(made.load(Ordering::Relaxed), 1);
        assert!(got.iter().all(|g| Arc::ptr_eq(g, &got[0])));
    }

    /// Pruning drops the keys nothing holds, never one a worker is making.
    #[test]
    fn pruning_keeps_a_key_being_made() {
        let cache = Shared::<u32>::default();
        let kept = cache.get_or_make([1; 32], || Ok(Arc::new(1))).unwrap().0;
        drop(cache.get_or_make([2; 32], || Ok(Arc::new(2))).unwrap());
        // A worker between taking key 3's slot and storing what it made.
        let slot = cache.slot([3; 32]);
        let making = slot.made.lock().unwrap();
        cache.prune();
        assert_eq!(cache.keys(), 2, "key 1 is held and key 3 is being made; key 2 is gone");
        drop(making);
        drop(slot);
        drop(kept);
        cache.prune();
        assert_eq!(cache.keys(), 0);
    }

    /// diagnostics: a render pipeline in `HAYT_PIPELINE_LOG`, by its
    /// render key and whether another title pipeline had made it.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn the_pipeline_log_names_a_render_pipeline_by_its_key() {
        let key = [0xab; 32];
        assert_eq!(render_log(&key, true), format!("{}\tshared", "ab".repeat(32)));
        assert_eq!(render_log(&[0; 32], false), format!("{}\tmade", "00".repeat(32)));
    }

    #[cfg(windows)]
    mod render_key_tests {
        use super::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

        /// A subobject as a pipeline stream holds it: its kind, then its data.
        #[repr(C, align(8))]
        struct Sub<T>(u32, T);

        fn read<T>(g: &mut GraphicsState, kind: u32, data: T) {
            let sub = Sub(kind, data);
            // SAFETY: a whole subobject of `kind`.
            unsafe { g.read(kind, std::ptr::from_ref(&sub).cast()) };
        }

        /// One colour target (RGBA8), depth (D32S8), triangles, no input layout.
        fn base_state() -> GraphicsState {
            let mut g = GraphicsState::default();
            g.targets.NumRenderTargets = 1;
            g.targets.RTFormats[0] = DXGI_FORMAT(28);
            g.depth_format = DXGI_FORMAT(20);
            g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            g
        }

        /// The render key of a title pipeline with `g` and made-up programs.
        fn key_of(g: &GraphicsState) -> [u8; 32] {
            let (targets, ..) = graphics(g).expect("a state Metal takes");
            let (inputs, ..) = vertex_inputs(&g.inputs).expect("an input layout Metal takes");
            let first = if rect_list(g, &inputs) {
                Program::Geometry { vertex: b"vertex", geometry: b"geometry" }
            } else {
                Program::Vertex(b"vertex")
            };
            crate::metal::render_key(first, Some(b"pixel"), &targets, &inputs)
        }

        /// What Metal sets per draw or keeps in a depth-stencil state of its
        /// own (or does not have) is not part of the render pipeline.
        #[test]
        fn state_metal_sets_per_draw_leaves_the_render_key_alone() {
            let base = key_of(&base_state());
            let same: [(&str, fn(&mut GraphicsState)); 18] = [
                ("depth test", |g| g.depth.DepthEnable = false.into()),
                ("depth compare", |g| g.depth.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS),
                ("depth write", |g| g.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO),
                ("stencil test", |g| g.depth.StencilEnable = true.into()),
                ("stencil masks", |g| {
                    g.depth.StencilReadMask = 0x0f;
                    g.depth.StencilWriteMask = 0xf0;
                }),
                ("stencil ops", |g| {
                    g.depth.FrontFace.StencilPassOp = D3D12_STENCIL_OP_REPLACE;
                    g.depth.BackFace.StencilFunc = D3D12_COMPARISON_FUNC_EQUAL;
                }),
                ("cull", |g| g.rasterizer.CullMode = D3D12_CULL_MODE_FRONT),
                ("winding", |g| g.rasterizer.FrontCounterClockwise = true.into()),
                ("fill", |g| g.rasterizer.FillMode = D3D12_FILL_MODE_WIREFRAME),
                ("depth bias", |g| g.rasterizer.DepthBias = 4),
                ("slope bias", |g| g.rasterizer.SlopeScaledDepthBias = 1.5),
                ("bias clamp", |g| g.rasterizer.DepthBiasClamp = 0.25),
                ("depth clip", |g| g.rasterizer.DepthClipEnable = false.into()),
                ("conservative", |g| {
                    g.rasterizer.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON;
                }),
                ("sample mask", |g| g.sample_mask = 1),
                ("strip cut", |g| read(g, 13, D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF.0)),
                ("depth bounds", |g| {
                    read(g, 21, D3D12_DEPTH_STENCIL_DESC1 { DepthBoundsTestEnable: true.into(), ..Default::default() });
                }),
                ("quads drawn as triangles", |g| g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(QUADS)),
            ];
            for (what, change) in same {
                let mut g = base_state();
                change(&mut g);
                assert!(g.describe() != base_state().describe(), "{what}: a title pipeline of its own");
                assert_eq!(key_of(&g), base, "{what}: the same render pipeline");
            }
        }

        /// What the render pipeline is compiled from changes its key.
        #[test]
        fn what_metal_compiles_changes_the_render_key() {
            let base = key_of(&base_state());
            let other: [(&str, fn(&mut GraphicsState)); 13] = [
                ("target format", |g| g.targets.RTFormats[0] = DXGI_FORMAT(10)),
                ("target count", |g| {
                    g.targets.NumRenderTargets = 2;
                    g.targets.RTFormats[1] = DXGI_FORMAT(28);
                }),
                ("blending", |g| g.blend.RenderTarget[0].BlendEnable = true.into()),
                ("blend factor", |g| {
                    g.blend.RenderTarget[0].BlendEnable = true.into();
                    g.blend.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
                }),
                ("blend operation", |g| {
                    g.blend.RenderTarget[0].BlendEnable = true.into();
                    g.blend.RenderTarget[0].BlendOp = D3D12_BLEND_OP_MAX;
                }),
                ("write mask", |g| g.blend.RenderTarget[0].RenderTargetWriteMask = 1),
                ("blend of a second target", |g| {
                    g.targets.NumRenderTargets = 2;
                    g.targets.RTFormats[1] = DXGI_FORMAT(28);
                    g.blend.IndependentBlendEnable = true.into();
                    g.blend.RenderTarget[1].RenderTargetWriteMask = 0;
                }),
                ("alpha to coverage", |g| g.blend.AlphaToCoverageEnable = true.into()),
                ("depth format", |g| g.depth_format = DXGI_FORMAT(40)),
                ("no depth", |g| g.depth_format = DXGI_FORMAT(0)),
                ("samples", |g| g.samples.Count = 4),
                ("lines", |g| g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE),
                ("rectangles (a geometry program)", |g| g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(RECTANGLES)),
            ];
            for (what, change) in other {
                let mut g = base_state();
                change(&mut g);
                assert!(key_of(&g) != base, "{what}: another render pipeline");
            }
            // An input layout, and each element field.
            let name = c"TEXCOORD";
            let element = |format: i32, offset: u32, slot: u32, instanced: bool, step_rate: u32| {
                D3D12_INPUT_ELEMENT_DESC {
                    SemanticName: windows::core::PCSTR(name.as_ptr().cast()),
                    Format: DXGI_FORMAT(format),
                    AlignedByteOffset: offset,
                    InputSlot: slot,
                    InputSlotClass: if instanced {
                        D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA
                    } else {
                        D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA
                    },
                    InstanceDataStepRate: step_rate,
                    ..Default::default()
                }
            };
            let with = |e: D3D12_INPUT_ELEMENT_DESC| {
                let mut g = base_state();
                let layout = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: &e, NumElements: 1 };
                read(&mut g, 12, layout);
                key_of(&g)
            };
            let float2 = with(element(16, 0, 0, false, 0));
            assert!(float2 != base, "an input layout");
            assert!(with(element(2, 0, 0, false, 0)) != float2, "an element's format");
            assert!(with(element(16, 8, 0, false, 0)) != float2, "an element's offset");
            assert!(with(element(16, 0, 1, false, 0)) != float2, "an element's slot");
            assert!(with(element(16, 0, 0, true, 0)) != float2, "an element's instancing");
            assert!(with(element(16, 0, 0, true, 1)) != with(element(16, 0, 0, true, 0)), "an element's step rate");
            // The programs themselves.
            let (targets, ..) = graphics(&base_state()).unwrap();
            let key = |vs: &[u8], ps: Option<&[u8]>| {
                crate::metal::render_key(Program::Vertex(vs), ps, &targets, &[])
            };
            assert_eq!(key(b"vertex", Some(b"pixel")), base);
            assert!(key(b"vertex2", Some(b"pixel")) != base, "another vertex program");
            assert!(key(b"vertex", Some(b"pixel2")) != base, "another pixel program");
            assert!(key(b"vertex", None) != base, "no pixel program");
            let mesh = crate::metal::render_key(Program::Mesh(b"vertex"), Some(b"pixel"), &targets, &[]);
            assert!(mesh != base, "a mesh program of the same bytes");
        }

        /// Blending a target of an integer format is off on Metal, whatever the
        /// title asks: the same render pipeline.
        #[test]
        fn blending_an_integer_target_is_the_same_render_pipeline() {
            let mut g = base_state();
            g.targets.RTFormats[0] = DXGI_FORMAT(30);
            let off = key_of(&g);
            g.blend.RenderTarget[0].BlendEnable = true.into();
            assert_eq!(key_of(&g), off);
        }
    }
}
