//! mac: the title's command lists recorded for Metal (`HAYT_GPU=metal`).
//!
//! A list gets its own method table here ([`table`]): the same slots as
//! [`super::list_table`], the commands recorded into plain command streams
//! (`crate::metal::Stream`) instead of a host D3D12 list. A list is cut
//! into segments where it waits for a memory value after commands, as on
//! the D3D12 path; the queues run segments in order once their waits hold
//! (`crate::queue`, `crate::hold`).
//!
//! What each draw or dispatch binds is worked out when it is recorded, from
//! the pipeline's layout (`crate::pipeline::layout`): each stage's root
//! arguments (user data by the D3D12 path's rules, root views as GPU
//! addresses of title memory) and the view and sampler heaps' Metal twins
//! (`crate::descriptor::metal`), whose view heap twin holds the page table
//! and view addresses of shaders reading title memory at addresses they
//! compute (`crate::metal::pages`). Render passes follow the render targets.
//!
//! Not recorded yet, and counted ([`dropped`]): indirect calls of other
//! signatures, texture copies of depth, resolves, unordered-access clears,
//! draws in topologies Metal has not, and what needs a page table where a
//! view heap's twin has none (root views read through the heap, title
//! memory).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

use super::{List, list_table};
use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use crate::hold::ValueWait;
use crate::metal::stream::{Attachment, RenderStage};
use crate::metal::texture::MetalTexture;
use crate::metal::{Handle, Stream, format};
use crate::metal_pass_samples::render_pass_samples;
use crate::object::This;
use crate::queue::Written;
use hayt_shader::emit::root::{ParamKind, Visibility};
use hayt_shader::native::RootType;

pub(crate) mod character_graph;
mod merge;
pub(crate) mod plan;
mod pull;

/// Expanded vertex buffer for a rectangle-list draw with an input layout:
/// filled at submission time via `crate::primitive::expand_rects` so updates
/// written by the title between recording and submission are seen.
pub(crate) struct RectExpand {
    src_va: u64,
    dst_ptr: *mut u8,
    rects: usize,
    stride: usize,
    elements: Vec<(u32, u32)>,
}

// SAFETY: `dst_ptr` points into one of its segment's `RectArena`s, which
// outlive it.
unsafe impl Send for RectExpand {}
unsafe impl Sync for RectExpand {}

/// Bytes of a pooled [`RectArena`].
const RECT_ARENA: usize = 1 << 20;
/// Most idle arenas kept in [`RECT_ARENAS`].
const RECT_ARENAS_KEPT: usize = 16;
/// Idle arenas, the GPU done with them, paired with the frame they returned.
static RECT_ARENAS: std::sync::Mutex<std::collections::VecDeque<(crate::metal::SharedBuffer, u64)>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

/// Under governor pressure, trims idle rect arenas above a warm floor
/// (oldest first, paced per pass) without touching active burst arenas.
pub(crate) fn trim_rect_arenas(frame: u64) {
    const RECT_PRESSURE_KEEP: usize = 4;
    const RECT_IDLE_FRAMES: u64 = 60;
    const RECT_TRIM_PER_PASS: usize = 2;

    let dropped = {
        let mut idle = RECT_ARENAS.lock().unwrap_or_else(|e| e.into_inner());
        crate::metal::texture::drain_idle_front(&mut idle, frame, RECT_PRESSURE_KEEP, RECT_IDLE_FRAMES, RECT_TRIM_PER_PASS)
    };
    if !dropped.is_empty()
        && let Some(m) = crate::metal::metal()
    {
        for buf in dropped {
            m.release(buf.handle);
        }
    }
}

/// A shared Metal buffer that a segment's rectangle-list draws carve their
/// expanded vertices from ([`Segment::rect_room`]), and its size. A buffer
/// per draw cost about 2 µs in the library and two calls into it; an arena
/// goes back to [`RECT_ARENAS`] when its segment is dropped, which is after
/// the GPU has run it. One larger than [`RECT_ARENA`] is released instead.
struct RectArena(crate::metal::SharedBuffer, usize);

impl Drop for RectArena {
    fn drop(&mut self) {
        if self.0.handle == 0 {
            return;
        }
        if self.1 == RECT_ARENA {
            let mut idle = RECT_ARENAS.lock().unwrap_or_else(|e| e.into_inner());
            if idle.len() < RECT_ARENAS_KEPT {
                idle.push_back((self.0, crate::frame::current()));
                return;
            }
        }
        if let Some(m) = crate::metal::metal() {
            m.release(self.0.handle);
        }
    }
}

/// A temporary Metal buffer kept alive until its owning segment finishes on the GPU.
struct TempBuffer(Handle);

impl Drop for TempBuffer {
    fn drop(&mut self) {
        if self.0 != 0
            && let Some(m) = crate::metal::metal()
        {
            m.release(self.0);
        }
    }
}

/// CPU-to-GPU staging copy for a `CopyTextureRegion` whose source title buffer
/// lives outside wrapped memory: filled from title memory at submission time.
pub(crate) struct BufferUpload {
    src_va: u64,
    dst_ptr: *mut u8,
    len: usize,
    handle: Handle,
}

// SAFETY: `dst_ptr` points into the Metal shared buffer `handle`, owned here.
unsafe impl Send for BufferUpload {}
unsafe impl Sync for BufferUpload {}

impl Drop for BufferUpload {
    fn drop(&mut self) {
        if self.handle != 0
            && let Some(m) = crate::metal::metal()
        {
            m.release(self.handle);
        }
    }
}

/// GPU-to-CPU staging copy for a `CopyTextureRegion` whose destination title
/// buffer lives outside wrapped memory: copied into title memory on completion.
pub(crate) struct BufferDownload {
    dst_va: u64,
    src_ptr: *const u8,
    len: usize,
    handle: Handle,
}

// SAFETY: `src_ptr` points into the Metal shared buffer `handle`, owned here.
unsafe impl Send for BufferDownload {}
unsafe impl Sync for BufferDownload {}

impl Drop for BufferDownload {
    fn drop(&mut self) {
        if self.handle != 0
            && let Some(m) = crate::metal::metal()
        {
            m.release(self.handle);
        }
    }
}

/// A depth texture's use in a segment: which side its first use needs,
/// an optional second side needed before any write in the segment, and
/// which side the segment left newer (`None`: unchanged).
pub(crate) struct TwinUse {
    pub(crate) depth: Arc<MetalTexture>,
    pub(crate) first: u8,
    pub(crate) late: Option<u8>,
    pub(crate) last: Option<u8>,
}

/// Submission-order depth-twin transition (matches `crate::twin::submitted`):
/// returns `(Some(to_depth), after_newer)` when a prelude sync is needed.
pub(crate) fn twin_submitted(first: u8, late: Option<u8>, last: Option<u8>, newer: u8) -> (Option<bool>, u8) {
    use crate::metal::texture::{BOTH, DEPTH, TWIN};
    let copy = if newer == DEPTH && (first == TWIN || late == Some(TWIN)) {
        Some(false)
    } else if newer == TWIN && (first == DEPTH || late == Some(DEPTH)) {
        Some(true)
    } else {
        None
    };
    let start = if copy.is_some() { BOTH } else { newer };
    (copy, last.unwrap_or(start))
}

/// What a list has recorded and keeps until the queue has run it.
#[derive(Default)]
pub(crate) struct Segment {
    pub(crate) stream: Stream,
    /// The waits at its start.
    pub(crate) waits: Vec<ValueWait>,
    /// Bottom-of-pipe writes and query values, stored once the GPU has run it.
    pub(crate) after: Vec<(u64, Written, usize)>,
    /// Depth/stencil textures used in this segment, synced at submission in order.
    pub(crate) twin_uses: Vec<TwinUse>,
    /// What its commands name, kept alive until then.
    keep: Vec<Arc<MetalTexture>>,
    /// Textures its commands write by name ([`Segment::heirs`]).
    writes: Vec<Arc<MetalTexture>>,
    /// `texture::replaced_epoch` when it was closed.
    closed: u64,
    /// Staging memory of the uploads it records (copy sources brought up
    /// to date), kept until then.
    staging: Vec<crate::metal::texture::Staging>,
    /// Rectangle-list vertex expansions to run before submission.
    rect_expands: Vec<RectExpand>,
    /// The buffers they write into, and the bytes used of the last.
    rect_arenas: Vec<RectArena>,
    rect_used: usize,
    /// Unwrapped buffer-to-texture staging uploads populated before submission.
    buffer_uploads: Vec<BufferUpload>,
    /// Unwrapped texture-to-buffer staging downloads copied back on completion.
    buffer_downloads: Vec<BufferDownload>,
    /// `HAYT_TEXTURE_BACK` GPU->CPU texture copy-backs tiled into title memory on completion.
    pub(crate) texbacks: Vec<Arc<crate::texback::MetalBack>>,
    /// Title memory ranges written directly on the GPU (`copy_memory`, `t2b`),
    /// notified to `crate::watch` once the segment finishes.
    gpu_writes: Vec<(usize, usize)>,
    /// Temporary GPU buffers (e.g. uncompressed <-> BC texture copies).
    temp_buffers: Vec<TempBuffer>,
    /// List upload allocations (0x4a0) kept alive until this segment finishes on the GPU.
    uploads: Vec<Arc<super::Upload>>,
    /// `HAYT_METAL_RT`: the Metal structures and layer buffers its build and view commands
    /// name, kept alive until it finishes on the GPU.
    structures: Vec<crate::metal::rt::Kept>,
    /// `(twin_ptr, rt::top_gen(), twin.structure_epoch())` last refreshed for heap-indexed RTAS slots.
    heap_structures_epoch: Option<(usize, u64, u64)>,
    /// The wraps and spans its commands name, kept alive while it lives.
    pub(crate) pins: crate::metal::memory::Pins,
    /// `memory::move_epoch()` captured before the first command in this segment
    /// was recorded (0: no commands yet). When unchanged at submission and
    /// `!pins.had_miss`, no title address in `stream` could have moved.
    pub(crate) move_epoch: u64,
    /// `HAYT_WIRE_OVERLAY`: it draws wire coverage, into these targets.
    pub(crate) wire_cover: Option<crate::metal::wire_overlay::Cover>,
    /// `HAYT_WIRE_OVERLAY`: it ends with an upscale; the frame's wire coverage darkens its output.
    pub(crate) wire_resolve: Option<crate::metal::wire_overlay::Target>,
    /// `HAYT_CHARACTER_GRAPH`: resources and readbacks for fused character network jobs.
    character_graph: crate::metal::character_graph::Kept,
}

impl Segment {
    fn writes(&mut self, t: &Arc<MetalTexture>) {
        if !self.writes.iter().rev().take(8).any(|w| Arc::ptr_eq(w, t)) {
            self.writes.push(t.clone());
        }
    }

    /// The textures it writes that were replaced after it was closed, each
    /// with the one that holds its contents now. What shaders write through
    /// descriptors is not among them.
    pub(crate) fn heirs(&self) -> impl Iterator<Item = (&Arc<MetalTexture>, Arc<MetalTexture>)> {
        let depth = self.twin_uses.iter().filter(|u| u.last.is_some()).map(|u| &u.depth);
        self.writes.iter().chain(depth).filter_map(|t| Some((t, t.heir(self.closed)?)))
    }

    /// The title's textures it uploads.
    pub(crate) fn fed(&self) -> impl Iterator<Item = &std::sync::Weak<MetalTexture>> {
        self.staging.iter().flat_map(crate::metal::texture::Staging::fed)
    }

    /// Expands any recorded rectangle-list input-layout vertex buffers and fills
    /// any unwrapped buffer-to-texture staging uploads from live title memory
    /// before submission.
    pub(crate) fn expand_rects(&self) {
        // `HAYT_METAL_RT`: the segment's structure builds are on their way to the GPU from here.
        crate::metal::rt::handed_over(&self.structures);
        let mut src = Vec::new();
        for r in &self.rect_expands {
            let in_bytes = r.rects.saturating_mul(3).saturating_mul(r.stride);
            let out_bytes = r.rects.saturating_mul(6).saturating_mul(r.stride);
            if in_bytes == 0 || out_bytes == 0 {
                continue;
            }
            src.clear();
            src.resize(in_bytes, 0);
            // SAFETY: `dst_ptr` points to `out_bytes` of an arena of this segment.
            let dst = unsafe { std::slice::from_raw_parts_mut(r.dst_ptr, out_bytes) };
            if crate::host::read_into(r.src_va as *const u8, &mut src) {
                crate::primitive::expand_rects(&src, dst, r.stride, &r.elements);
            } else {
                // Zeros, as a fresh buffer had: an arena holds an earlier segment's vertices.
                dst.fill(0);
            }
        }
        for u in &self.buffer_uploads {
            if u.len == 0 {
                continue;
            }
            // SAFETY: `dst_ptr` points to a shared Metal buffer of at least `u.len` bytes.
            let dst = unsafe { std::slice::from_raw_parts_mut(u.dst_ptr, u.len) };
            let _ = crate::host::read_into(u.src_va as *const u8, dst);
        }
    }

    /// Room for `bytes` of expanded rectangle vertices: the buffer, the offset
    /// in it, and where the CPU writes them.
    fn rect_room(&mut self, bytes: usize) -> Option<(Handle, u64, *mut u8)> {
        // Vertex buffer offsets stay 256-byte aligned.
        let need = bytes.next_multiple_of(256);
        if !self.rect_arenas.last().is_some_and(|a| a.1 - self.rect_used >= need) {
            let size = if need <= RECT_ARENA { RECT_ARENA } else { need.next_multiple_of(65536) };
            let idle = if size == RECT_ARENA {
                RECT_ARENAS.lock().unwrap_or_else(|e| e.into_inner()).pop_back().map(|(b, _)| b)
            } else {
                None
            };
            let buf = match idle {
                Some(b) => b,
                None => crate::metal::metal()?.new_buffer(size)?,
            };
            self.rect_arenas.push(RectArena(buf, size));
            self.rect_used = 0;
        }
        let a = self.rect_arenas.last()?;
        let at = self.rect_used;
        self.rect_used += need;
        Some((a.0.handle, at as u64, (a.0.cpu + at) as *mut u8))
    }

    /// Appends every title-memory virtual address range `[start, end)` that
    /// `pay()` will write on the CPU when this segment completes (`after`
    /// bottom-of-pipe writes, unwrapped texture-to-buffer downloads, and
    /// texture copy-backs).
    pub(crate) fn cpu_write_ranges(&self, out: &mut Vec<(usize, usize)>) {
        for &(at, _, bytes) in &self.after {
            if bytes > 0 {
                let start = at as usize;
                let end = start.saturating_add(bytes);
                if end > start {
                    out.push((start, end));
                }
            }
        }
        for d in &self.buffer_downloads {
            if d.len > 0 {
                let start = d.dst_va as usize;
                let end = start.saturating_add(d.len);
                if end > start {
                    out.push((start, end));
                }
            }
        }
        for b in &self.texbacks {
            let (start, end) = b.range();
            if end > start {
                out.push((start, end));
            }
        }
    }

    /// Copies any unwrapped texture-to-buffer staging downloads back into title
    /// memory once the GPU has finished running this segment, and notifies
    /// `crate::watch` of any GPU writes into title memory. Any destination
    /// overlapping `cancel` is skipped so a timed-out unmap/remap cannot be
    /// overwritten by a late completion.
    pub(crate) fn finish_downloads(&self, cancel: Option<&crate::metal::queue::CpuWriteCancel>) {
        for d in &self.buffer_downloads {
            if d.len > 0 {
                let start = d.dst_va as usize;
                let end = start.saturating_add(d.len);
                let do_copy = || {
                    let _writing = crate::watch::writing(start, d.len);
                    crate::host::copy_mapped(d.dst_va as *mut u8, d.src_ptr, d.len, true);
                };
                match cancel {
                    Some(c) => {
                        c.run_if_live(start, end, do_copy);
                    }
                    None => do_copy(),
                }
            }
        }
        for &(at, len) in &self.gpu_writes {
            if cancel.is_some_and(|c| c.is_cancelled(at, at.saturating_add(len))) {
                continue;
            }
            crate::watch::notify_written(at, len);
        }
        self.character_graph.finished();
    }
}

/// Root views a stage's argument bytes hold ([`Recording::arguments`]):
/// resolved again at submission (`metal::stream::Stream::fix_bytes`).
type ArgFixes = Vec<crate::metal::stream::ArgFix>;

// SAFETY: the stream's words and bytes are plain memory; textures are shared.
unsafe impl Send for Segment {}
// SAFETY: as above.
unsafe impl Sync for Segment {}

/// A root argument the title set.
#[derive(Clone, Debug, Default)]
enum Root {
    #[default]
    None,
    Table(u64),
    Constants(Vec<u32>),
    View(u64),
}

/// The open render pass: its colour and depth records, and size for targetless passes.
#[derive(Clone, Copy, PartialEq)]
struct PassKey {
    colors: [Option<(usize, [u32; 7])>; 8],
    depth: Option<(usize, [u32; 7])>,
    no_target_size: (u32, u32),
}

/// A full-target `ClearRenderTargetView` / `ClearDepthStencilView` deferred so
/// the next `pass()` targeting the same subresource can merge it into
/// `MTLLoadActionClear` instead of opening an empty store+reload render pass.
struct PendingClear {
    resource: This,
    a: Attachment,
    tex: Arc<MetalTexture>,
    texback: Option<crate::texback::MetalTarget>,
    size: (u32, u32),
    slice_count: u32,
    view_format: u64,
    depth: bool,
    flags: u32,
    color: [f32; 4],
    dval: f32,
    sval: u8,
}

// SAFETY: `resource` is only used for pointer identity comparison, never dereferenced.
unsafe impl Send for PendingClear {}

/// `HAYT_METAL_GPU_TIMES=3`: says what made a clear of a large target run
/// as a pass of its own.
fn big_clear_log() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("HAYT_METAL_GPU_TIMES").is_ok_and(|v| v == "3")
    });
    *ON
}

/// Reserve zeroed root constants directly in the stage's argument bytes.
/// Four-byte arrays work at any alignment and leave unassigned words zero.
fn append_constants(out: &mut Vec<u8>, dwords: u32) -> &mut [[u8; 4]] {
    let base = out.len();
    let len = dwords as usize * 4;
    if len <= 64 {
        out.reserve(len);
        // SAFETY: `out.reserve(len)` ensures `base + len <= capacity`.
        // Overlapping zero stores cover every 4-byte-aligned `len` in `0..=64`
        // without calling out to `memset` / `fast_memset`.
        unsafe {
            let dst = out.as_mut_ptr().add(base);
            match len {
                0 => {}
                4 => dst.cast::<u32>().write_unaligned(0),
                8 => dst.cast::<u64>().write_unaligned(0),
                12..=16 => {
                    dst.cast::<u64>().write_unaligned(0);
                    dst.add(len - 8).cast::<u64>().write_unaligned(0);
                }
                20..=32 => {
                    dst.cast::<u128>().write_unaligned(0);
                    dst.add(len - 16).cast::<u128>().write_unaligned(0);
                }
                _ => {
                    dst.cast::<u128>().write_unaligned(0);
                    dst.add(16).cast::<u128>().write_unaligned(0);
                    dst.add(len - 32).cast::<u128>().write_unaligned(0);
                    dst.add(len - 16).cast::<u128>().write_unaligned(0);
                }
            }
            out.set_len(base + len);
        }
    } else {
        out.reserve(len);
        // SAFETY: `len > 64` and `out.reserve(len)` ensures `base + len <= capacity`.
        unsafe {
            let mut p = out.as_mut_ptr().add(base);
            let end = p.add(len);
            while p.add(16) <= end {
                p.cast::<u128>().write_unaligned(0);
                p = p.add(16);
            }
            if p < end {
                end.sub(16).cast::<u128>().write_unaligned(0);
            }
            out.set_len(base + len);
        }
    }
    out[base..].as_chunks_mut::<4>().0
}

/// `HAYT_METAL_TBDR_DONTCARE=1` (default on; set `0` to disable): automatically
/// prove `MTLStoreActionDontCare` for render/depth attachments overwritten by a
/// full clear or discarded via `DiscardResource` / Enhanced Barrier discard
/// before any readable transition, and upgrade `MTLLoadActionLoad` to
/// `MTLLoadActionDontCare` after an explicit discard.
fn tbdr_dontcare_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAYT_METAL_TBDR_DONTCARE").as_deref().map(str::trim) != Ok("0"))
}

/// `[store_color_dontcare, store_depth_stencil_dontcare, load_dontcare]` proved in `list::metal`.
static TBDR_RS_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Since the last call: `[store_color_dc, store_depth_dc, load_dc]` proved on the Rust recording side.
pub(crate) fn tbdr_dontcare_counts() -> [u64; 3] {
    std::array::from_fn(|i| TBDR_RS_COUNTS[i].swap(0, Ordering::Relaxed))
}

const ASPECT_COLOR: u8 = 1;
const ASPECT_DEPTH: u8 = 2;
const ASPECT_STENCIL: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SubresRange {
    first_mip: u16,
    num_mips: u16,
    first_slice: u16,
    num_slices: u16,
    aspects: u8,
    all: bool,
}

impl SubresRange {
    fn single(level: u16, slice: u16, layers: u32, aspect: u8) -> Self {
        Self {
            first_mip: level,
            num_mips: 1,
            first_slice: slice,
            num_slices: layers.min(u32::from(u16::MAX)) as u16,
            aspects: aspect,
            all: false,
        }
    }

    fn covers(&self, level: u16, slice: u16, layers: u32, aspect: u8) -> bool {
        if self.aspects & aspect == 0 {
            return false;
        }
        if self.all {
            return true;
        }
        level >= self.first_mip
            && level < self.first_mip.saturating_add(self.num_mips)
            && slice >= self.first_slice
            && u32::from(slice).saturating_add(layers) <= u32::from(self.first_slice).saturating_add(u32::from(self.num_slices))
    }

    fn overlaps(&self, level: u16, slice: u16, layers: u32, aspect: u8) -> bool {
        if self.aspects & aspect == 0 {
            return false;
        }
        if self.all {
            return true;
        }
        let mip_hit = level >= self.first_mip && level < self.first_mip.saturating_add(self.num_mips);
        let s0 = u32::from(slice);
        let s1 = s0.saturating_add(layers.max(1));
        let r0 = u32::from(self.first_slice);
        let r1 = r0.saturating_add(u32::from(self.num_slices.max(1)));
        mip_hit && s0 < r1 && r0 < s1
    }

    fn pack_for_stream(&self) -> u64 {
        if self.all {
            u64::MAX
        } else {
            u64::from(self.first_mip)
                | (u64::from(self.num_mips) << 16)
                | (u64::from(self.first_slice) << 32)
                | (u64::from(self.num_slices) << 48)
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct LivePassWrite {
    backing: Handle,
    level: u16,
    slice: u16,
    layers: u32,
    aspect: u8,
    actions_word: usize,
}

#[derive(Clone, Copy, Debug)]
struct TexBarrierEvent {
    resource: This,
    is_discard: bool,
    is_only_target_write: bool,
    writes_or_common: bool,
    index_or_first_mip: u32,
    num_mips: u32,
    first_slice: u32,
    num_slices: u32,
    first_plane: u32,
    num_planes: u32,
}

fn decode_barrier_subresources(
    t: &MetalTexture,
    index_or_first_mip: u32,
    num_mips: u32,
    first_slice: u32,
    num_slices: u32,
    first_plane: u32,
    num_planes: u32,
) -> Option<SubresRange> {
    decode_barrier_subresources_spec(
        t.format,
        t.kind,
        t.mips,
        t.depth_or_layers,
        t.drop,
        index_or_first_mip,
        num_mips,
        first_slice,
        num_slices,
        first_plane,
        num_planes,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_barrier_subresources_spec(
    mtl_format: u64,
    kind: u64,
    tex_mips: u32,
    depth_or_layers: u32,
    drop_mips: u32,
    index_or_first_mip: u32,
    num_mips: u32,
    first_slice: u32,
    num_slices: u32,
    first_plane: u32,
    num_planes: u32,
) -> Option<SubresRange> {
    let has_depth = format::has_depth(mtl_format);
    let has_stencil = format::has_stencil(mtl_format);
    let tex_aspects = if has_depth {
        ASPECT_DEPTH | if has_stencil { ASPECT_STENCIL } else { 0 }
    } else if has_stencil {
        ASPECT_STENCIL
    } else {
        ASPECT_COLOR
    };
    if num_mips == 0 && index_or_first_mip == u32::MAX {
        return Some(SubresRange {
            first_mip: 0,
            num_mips: 0,
            first_slice: 0,
            num_slices: 0,
            aspects: tex_aspects,
            all: true,
        });
    }
    let mips = tex_mips.max(1);
    let slices = if kind == crate::metal::texture::kind::THREE { 1 } else { depth_or_layers.max(1) };
    if num_mips == 0 {
        let sub = index_or_first_mip;
        let mip = sub % mips;
        let slice = (sub / mips) % slices;
        let plane = sub / (mips * slices);
        if mip < drop_mips {
            return None;
        }
        let aspect = if has_depth {
            if plane == 0 {
                ASPECT_DEPTH
            } else if plane == 1 && has_stencil {
                ASPECT_STENCIL
            } else {
                return None;
            }
        } else if plane == 0 {
            ASPECT_COLOR
        } else {
            return None;
        };
        let adj_mip = u16::try_from(mip - drop_mips).ok()?;
        let adj_slice = u16::try_from(slice).ok()?;
        return Some(SubresRange::single(adj_mip, adj_slice, 1, aspect));
    }
    let mip_start = index_or_first_mip;
    let mip_end = mip_start.saturating_add(num_mips).min(mips);
    if mip_end <= drop_mips {
        return None;
    }
    let adj_start = u16::try_from(mip_start.saturating_sub(drop_mips)).ok()?;
    let adj_num = u16::try_from(mip_end - mip_start.max(drop_mips)).ok()?;
    let sl_start = u16::try_from(first_slice).ok()?;
    let raw_sl_num = if num_slices == 0 {
        slices.saturating_sub(first_slice)
    } else {
        num_slices.min(slices.saturating_sub(first_slice))
    };
    let sl_num = u16::try_from(raw_sl_num).ok()?;
    let mut aspects = 0u8;
    let np = num_planes.max(1);
    for p in first_plane..first_plane.saturating_add(np) {
        if has_depth {
            if p == 0 {
                aspects |= ASPECT_DEPTH;
            } else if p == 1 && has_stencil {
                aspects |= ASPECT_STENCIL;
            }
        } else if has_stencil {
            if p == 0 {
                aspects |= ASPECT_STENCIL;
            }
        } else if p == 0 {
            aspects |= ASPECT_COLOR;
        }
    }
    if adj_num == 0 || sl_num == 0 || aspects == 0 {
        return None;
    }
    Some(SubresRange {
        first_mip: adj_start,
        num_mips: adj_num,
        first_slice: sl_start,
        num_slices: sl_num,
        aspects,
        all: false,
    })
}

/// Cached constant GPU addresses & metadata for the currently bound view heap twin.
#[derive(Clone, Copy, Default)]
struct ViewHeapCache {
    twin: Option<&'static crate::descriptor::metal::MetalHeap>,
    page_table: u64,
    view_addresses: u64,
    strides: u64,
    marks: u64,
    pair_first: Option<u32>,
    valid: bool,
}

/// One list's recording.
pub(crate) struct Recording {
    /// Segments closed before the current one (cut at waits), in order.
    done: Vec<Arc<Segment>>,
    current: Segment,
    /// The root views the last [`Recording::arguments`] put in its bytes.
    arg_fixes: ArgFixes,
    pipeline: usize,
    /// Graphics (0) and compute (1) root arguments.
    roots: [Vec<Root>; 2],
    /// The view and sampler heaps.
    heaps: [usize; 2],
    /// Cached `(start, end, step, twin)` for bound `[view, sampler]` heaps.
    heap_spans: [Option<(u64, u64, u64, &'static crate::descriptor::metal::MetalHeap)>; 2],
    /// Cached constant GPU addresses / `pair_first` for the bound view heap.
    view_heap_cache: ViewHeapCache,
    /// 4-entry 64 KiB page ring skipping redundant `pages::name_holding` checks.
    named_pages: [u64; 4],
    named_pages_next: usize,
    /// Scratch: the title memory a dispatch may read, and may write ([`Recording::dispatch_reach`]).
    reach_reads: Vec<(u64, u64)>,
    reach_writes: Vec<(u64, u64)>,
    /// Reusable scratch buffers for `arguments_into` (avoiding per-draw/dispatch Vec allocs).
    arg_buf: Vec<u8>,
    // Cleared for each user-data block. Retain only the allocation across recordings.
    arg_places: Vec<(u64, Option<crate::metal::memory::Place>)>,
    /// The slots of the view heap and of the sampler heap, each with its record's address, that the stages bound so far
    /// read and the title wrote since ([`Recording::collect_tables`]).
    changed_slots: [Vec<(u32, u64)>; 2],
    /// Plain buffer/CBV/sampler slots deferred until `set_heaps` or `close_with` so
    /// per-draw `sync_changed_slots` skips them without changing `note_attached` / RTAS semantics.
    deferred_slots: [Vec<(u32, u64)>; 2],
    /// Direct-mapped L1 dedup cache of slot indices already queued in `deferred_slots`.
    deferred_seen: [[u32; 64]; 2],
    /// How many of `deferred_slots` the last try found the slot builders' lock busy for (`crate::put_off`).
    deferred_left: [usize; 2],
    stage_args: Vec<(RenderStage, Vec<u8>, ArgFixes)>,
    /// `HAYT_WIRE_OVERLAY`: the open pass's wire draws, drawn again when it ends.
    pass_wires: Vec<crate::metal::wire_overlay::Capture>,
    /// `HAYT_METAL_MESH_PULL`: the open pass's pulled mesh draws.
    pull: pull::PullPass,
    /// `HAYT_METAL_MERGE_DRAWS`: the open pass's runs of mesh draws, and the stream's word where the
    /// last draw's arguments start.
    runs: merge::PassRuns,
    args_word: usize,
    /// The sun shadow mask written by the dispatches just recorded, not yet copied ([`crate::sun_mask`]).
    sun_pending: Option<Arc<MetalTexture>>,
    colors: Vec<Option<RtvRecord>>,
    depth: Option<RtvRecord>,
    viewports: Vec<[f32; 6]>,
    scissors: Vec<[u32; 4]>,
    topology: u32,
    blend: [f32; 4],
    stencil: u32,
    /// `OMSetDepthBounds`, for the draws whose pipeline has the test.
    depth_bounds: [f32; 2],
    index: Option<(u64, u32, u32)>,
    pass: Option<PassKey>,
    /// Whether the open pass is for the targets set now: none were set since a draw found it so.
    pass_kept: bool,
    /// The draws and dispatches recorded since the last [`Recording::count`].
    counted: (u64, u64),
    /// Thread counts of the dispatch being bound (`DispatchX` counted in threads).
    thread_counts: [u32; 3],
    /// The title's vertex buffers by slot (pipelines with input layouts).
    vertex: [Option<VertexView>; 16],
    /// Depth/stencil textures used in the current segment (keyed by `Arc::as_ptr`).
    twin_uses: crate::mix_hash::MixMap<usize, TwinUse>,
    /// Depth/stencil table descriptors discovered in `arguments()` for the current call.
    pending_twin_uses: Vec<(Arc<MetalTexture>, bool)>,
    /// `HAYT_TEXTURE_BACK` textures written in the current segment, downloaded on segment close.
    texback_targets: Vec<crate::texback::MetalTarget>,
    /// Deferred full-target RTV/DSV clears merged into the next matching render pass.
    pending_clears: Vec<PendingClear>,
    /// Deferred ray-structure build/rehydrate calls (`HAYT_METAL_RT_COALESCE_CALLS=1`).
    pending_rt: crate::metal::rt::PendingRtBatch,
    /// Render state already emitted in the open pass (reset when a pass opens/ends).
    pass_rpipe: Option<(Handle, Handle)>,
    /// The Metal formats of the open pass's colour attachments (0: none).
    pass_formats: [u64; 8],
    pass_raster: Option<(u64, u64, u64, [u32; 3], u64)>,
    pass_vp_dirty: bool,
    pass_sc_dirty: bool,
    /// The size of the open pass's target, when that was cleared for a film ([`crate::video_aspect`]).
    film_target: Option<[u32; 2]>,
    pass_blend_dirty: bool,
    pass_sref_dirty: bool,
    /// Whether the open pass has a depth attachment, and the depth bounds its last draw had.
    pass_depth: bool,
    pass_bounds: [f32; 2],
    /// Bitmask of vertex buffer slots already emitted in the open render pass.
    pass_vb_valid: u32,
    /// Epoch-validated per-segment wrap & root-view translation caches (cleared
    /// on segment close or `move_epoch` change so every hit is already pinned
    /// in `self.current.pins`).
    cache_epoch: u64,
    wrap_cache: [Option<(u64, u64, crate::metal::memory::Place)>; 16],
    wrap_cache_next: usize,
    wrap_cache_last: usize,
    root_cache: [Option<(u64, u64, u64, crate::metal::memory::Place)>; 16],
    root_cache_next: usize,
    root_cache_last: usize,
    /// Per-recording epoch-validated `shadow::buffer_holding(va, 1)` interval cache.
    hold_epoch: u64,
    hold_cache: [(u64, u64, u64, u64); 8],
    hold_cache_last: usize,
    hold_cache_next: usize,
    /// Open-segment render/depth/stencil attachment writes eligible for retroactive
    /// `MTLStoreActionDontCare` if discarded or fully cleared before any readable transition.
    live_pass_writes: Vec<LivePassWrite>,
    /// Explicitly discarded subresources eligible to upgrade the next `MTLLoadActionLoad`
    /// to `MTLLoadActionDontCare`.
    discarded_subres: Vec<(Handle, SubresRange)>,
    /// Active native Metal occlusion query (`HAYT_METAL_OCCLUSION=1`).
    active_occlusion: Option<(Handle, u32)>,
    /// When this list was closed and by which thread, for [`crate::anti_lag`].
    recorded: crate::anti_lag::Closed,
    /// Occlusion query resolves deferred until the current render pass ends.
    pending_query_resolves: Vec<(Handle, u32, u32, u32, Handle, u64)>,
    /// `HAYT_METAL_RECT_VERTEX=1`: set before a non-indexed rectangle-list draw
    /// eligible for the pipeline's `rect_vertex` variant; `bind_draw_rects`
    /// leaves it `true` only when that variant was actually bound.
    rect_draw: bool,
}

impl Default for Recording {
    fn default() -> Self {
        Self {
            done: Vec::new(),
            current: Segment::default(),
            arg_fixes: ArgFixes::default(),
            pipeline: 0,
            roots: [Vec::new(), Vec::new()],
            heaps: [0; 2],
            heap_spans: [None; 2],
            view_heap_cache: ViewHeapCache::default(),
            named_pages: [u64::MAX; 4],
            named_pages_next: 0,
            reach_reads: Vec::new(),
            reach_writes: Vec::new(),
            arg_buf: Vec::new(),
            arg_places: Vec::new(),
            changed_slots: Default::default(),
            deferred_slots: Default::default(),
            deferred_seen: [[u32::MAX; 64]; 2],
            deferred_left: [0; 2],
            stage_args: Vec::new(),
            pass_wires: Vec::new(),
            pull: Default::default(),
            runs: Default::default(),
            args_word: 0,
            sun_pending: None,
            colors: Vec::new(),
            depth: None,
            viewports: Vec::new(),
            scissors: Vec::new(),
            topology: 0,
            blend: [1.0; 4],
            stencil: 0,
            depth_bounds: crate::depth_bounds::OFF,
            index: None,
            pass: None,
            pass_kept: false,
            counted: (0, 0),
            thread_counts: [0; 3],
            vertex: [None; 16],
            twin_uses: Default::default(),
            pending_twin_uses: Vec::new(),
            texback_targets: Vec::new(),
            pending_clears: Vec::new(),
            pending_rt: crate::metal::rt::PendingRtBatch::default(),
            pass_rpipe: None,
            pass_formats: [0; 8],
            pass_raster: None,
            pass_vp_dirty: false,
            pass_sc_dirty: false,
            film_target: None,
            pass_blend_dirty: false,
            pass_sref_dirty: false,
            pass_depth: false,
            pass_bounds: crate::depth_bounds::OFF,
            pass_vb_valid: 0,
            cache_epoch: 0,
            wrap_cache: [None; 16],
            wrap_cache_next: 0,
            wrap_cache_last: 0,
            root_cache: [None; 16],
            root_cache_next: 0,
            root_cache_last: 0,
            hold_epoch: 0,
            hold_cache: [(0, 0, 0, 0); 8],
            hold_cache_last: 0,
            hold_cache_next: 0,
            live_pass_writes: Vec::new(),
            discarded_subres: Vec::new(),
            active_occlusion: None,
            recorded: None,
            pending_query_resolves: Vec::new(),
            rect_draw: false,
        }
    }
}

/// Root views by what went wrong (no wrap holds the address, its wrap ends
/// before the view's range does, a null view), and the shaders of the
/// first few: what the GPU would fault on (a root view has no bounds).
static ROOT_VIEW_MISSES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn root_view_note(hash: &str, why: usize, address: u64, len: u64, left: u64) {
    if ROOT_VIEW_MISSES[why].fetch_add(1, Ordering::Relaxed) < 8 {
        let what = ["no wrap holds it", "its wrap ends first", "null"][why];
        tracing::warn!(hash, address = format_args!("{address:#x}"), len, left, "metal: a root view {what}");
    }
}

/// Per-list Metal recording storage: lock-free while the list is open
/// (single exclusive recorder thread), with closed segments published under
/// a `Mutex` for cross-thread queue submission (`segments()`).
///
/// See `NOTICE` for earlier GPL-3.0-or-later sources.
///
/// Soundness invariant:
/// - `recording` (`UnsafeCell<Option<Recording>>`) is only ever accessed by
///   the exclusive recording thread while the list is open (`Create` / `Reset`
///   -> recording calls -> `Close`) and in `Drop` (when the COM refcount hits
///   zero).
/// - `segments()` never touches `recording`; it only locks `published`.
/// - `close()` publishes `r.done.clone()` into `published` after closing, and
///   `reset()` clears `published` before opening the next recording.
pub(crate) struct MetalSlot {
    recording: std::cell::UnsafeCell<Option<Recording>>,
    published: std::sync::Mutex<Vec<Arc<Segment>>>,
    /// The closure time and thread of the recording, for [`crate::anti_lag`], taken once by the queue.
    recorded: std::sync::Mutex<crate::anti_lag::Closed>,
}

// SAFETY: D3D12 guarantees an open command list has one exclusive recording
// thread between `Create`/`Reset` and `Close`; `published` is synchronized by
// a `Mutex` for cross-thread queue submission (`segments()`).
unsafe impl Sync for MetalSlot {}

impl MetalSlot {
    /// A list made with a pipeline records with it before any `Reset` or `SetPipelineState`.
    pub(crate) fn new(pipeline: This) -> Self {
        Self {
            recording: std::cell::UnsafeCell::new(
                (!pipeline.is_null()).then(|| Recording { pipeline: pipeline as usize, ..Default::default() }),
            ),
            published: std::sync::Mutex::new(Vec::new()),
            recorded: std::sync::Mutex::new(None),
        }
    }

    /// Runs `f` on the list's `Recording` without locking.
    ///
    /// # Safety
    /// Caller must be the single exclusive recording thread for this open list
    /// and must not re-enter `with_recording_mut` on the same list.
    #[inline]
    unsafe fn with_recording_mut<R>(&self, f: impl FnOnce(&mut Recording) -> R) -> R {
        // SAFETY: exclusive open-list recorder invariant upheld by caller.
        let slot = unsafe { &mut *self.recording.get() };
        let r = slot.get_or_insert_with(Recording::default);
        f(r)
    }

    fn publish(&self, segments: Vec<Arc<Segment>>) {
        *self.published.lock().unwrap_or_else(|e| e.into_inner()) = segments;
    }

    fn publish_recorded(&self, recorded: crate::anti_lag::Closed) {
        *self.recorded.lock().unwrap_or_else(|e| e.into_inner()) = recorded;
    }

    fn clear_published(&self) {
        self.published
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        *self.recorded.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    fn segments(&self) -> Vec<Arc<Segment>> {
        self.published
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

#[cfg(test)]
pub(super) fn recorded_pipeline(this: This) -> usize {
    with_state(this, |r| r.pipeline)
}

/// Runs `f` with list `this`'s recording for state-only methods (never calls
/// `memory::translate`, so skips `collecting_into` and timing overhead).
#[inline]
fn with_state<R>(this: This, f: impl FnOnce(&mut Recording) -> R) -> R {
    // SAFETY: called from the list's own methods on the exclusive recording
    // thread while the list is open.
    let list = unsafe { &*this.cast::<List>() };
    unsafe { list.metal.with_recording_mut(f) }
}

/// Runs `f` with list `this`'s recording for command methods that may resolve
/// title memory, pinning wraps directly into the current segment's `Pins`,
/// without flushing any coalesced ray-structure batch.
fn with_raw(this: This, f: impl FnOnce(&mut Recording)) {
    // SAFETY: called from the list's own methods on the exclusive recording
    // thread while the list is open.
    let list = unsafe { &*this.cast::<List>() };
    unsafe {
        list.metal.with_recording_mut(|r| {
            let epoch = crate::metal::memory::move_epoch();
            if r.current.move_epoch == 0 {
                r.current.move_epoch = epoch;
                r.cache_epoch = epoch;
            } else if r.cache_epoch != epoch {
                r.wrap_cache = [None; 16];
                r.root_cache = [None; 16];
                r.cache_epoch = epoch;
            }
            // Pin directly into `r.current.pins` so wraps already pinned by this
            // segment never touch `PIN_STATE` again.
            let mut pins = std::mem::take(&mut r.current.pins);
            crate::metal::memory::collecting_into(&mut pins, || f(r));
            r.current.pins = pins;
        });
    }
}

/// Runs `f` with list `this`'s recording for command methods that may resolve
/// title memory, flushing any coalesced ray-structure batch first.
fn with(this: This, f: impl FnOnce(&mut Recording)) {
    with_raw(this, |r| {
        r.flush_pending_rt();
        f(r);
    });
}

/// When the title closed the list and by which thread, for [`crate::anti_lag`]; `None` where it is handed over again
/// without having been recorded anew.
pub(crate) fn newly_recorded(this: This) -> crate::anti_lag::Closed {
    // SAFETY: the queue passes lists the title submits; reads only `recorded`.
    let list = unsafe { &*this.cast::<List>() };
    list.metal.recorded.lock().unwrap_or_else(|e| e.into_inner()).take()
}

/// The list's segments to submit: those it closed, in order.
pub(crate) fn segments(this: This) -> Vec<Arc<Segment>> {
    // SAFETY: the queue passes lists the title submits; reads only `published`.
    let list = unsafe { &*this.cast::<List>() };
    list.metal.segments()
}

impl Recording {
    fn reset_pass_state(&mut self) {
        self.pass_rpipe = None;
        self.pass_raster = None;
        self.pass_vp_dirty = true;
        self.pass_sc_dirty = true;
        self.pass_blend_dirty = true;
        self.pass_sref_dirty = true;
        self.pass_bounds = crate::depth_bounds::OFF;
        self.pass_vb_valid = 0;
    }

    fn translate_cached(&mut self, va: u64, len: u64) -> Option<crate::metal::memory::Place> {
        if va != 0
            && let Some(end_need) = va.checked_add(len.max(1))
        {
            if let Some((start, end, base)) = self.wrap_cache[self.wrap_cache_last]
                && va >= start
                && end_need <= end
            {
                let d = va - start;
                return Some(crate::metal::memory::Place {
                    handle: base.handle,
                    offset: base.offset + d,
                    wrap_offset: d,
                    gpu: base.gpu + d,
                    left: (end - va) as usize,
                    id: base.id,
                    wrap_id: base.wrap_id,
                });
            }
            for (idx, entry) in self.wrap_cache.iter().enumerate() {
                if idx == self.wrap_cache_last {
                    continue;
                }
                if let Some((start, end, base)) = *entry
                    && va >= start
                    && end_need <= end
                {
                    self.wrap_cache_last = idx;
                    let d = va - start;
                    return Some(crate::metal::memory::Place {
                        handle: base.handle,
                        offset: base.offset + d,
                        wrap_offset: d,
                        gpu: base.gpu + d,
                        left: (end - va) as usize,
                        id: base.id,
                        wrap_id: base.wrap_id,
                    });
                }
            }
        }
        let (p, is_single) = crate::metal::memory::translate_checked(va, len)?;
        if is_single && va != 0 && (p.left as u64) >= len && p.offset >= p.wrap_offset && p.gpu >= p.wrap_offset {
            let start = va - p.wrap_offset;
            let end = va + p.left as u64;
            let base = crate::metal::memory::Place {
                handle: p.handle,
                offset: p.offset - p.wrap_offset,
                wrap_offset: 0,
                gpu: p.gpu - p.wrap_offset,
                left: (end - start) as usize,
                id: p.id,
                wrap_id: p.wrap_id,
            };
            let slot = self.wrap_cache_next & 15;
            self.wrap_cache[slot] = Some((start, end, base));
            self.wrap_cache_last = slot;
            self.wrap_cache_next = self.wrap_cache_next.wrapping_add(1);
        }
        Some(p)
    }

    fn translate_root_view_cached(&mut self, va: u64) -> Option<crate::metal::memory::Place> {
        if va == 0 {
            return None;
        }
        if let Some((cache_lo, cache_hi, wrap_start, base)) = self.root_cache[self.root_cache_last]
            && va >= cache_lo
            && va < cache_hi
        {
            let d = va - wrap_start;
            let end = wrap_start + base.left as u64;
            return Some(crate::metal::memory::Place {
                handle: base.handle,
                offset: base.offset + d,
                wrap_offset: d,
                gpu: base.gpu + d,
                left: (end - va) as usize,
                id: base.id,
                wrap_id: base.wrap_id,
            });
        }
        for (idx, entry) in self.root_cache.iter().enumerate() {
            if idx == self.root_cache_last {
                continue;
            }
            if let Some((cache_lo, cache_hi, wrap_start, base)) = *entry
                && va >= cache_lo
                && va < cache_hi
            {
                self.root_cache_last = idx;
                let d = va - wrap_start;
                let end = wrap_start + base.left as u64;
                return Some(crate::metal::memory::Place {
                    handle: base.handle,
                    offset: base.offset + d,
                    wrap_offset: d,
                    gpu: base.gpu + d,
                    left: (end - va) as usize,
                    id: base.id,
                    wrap_id: base.wrap_id,
                });
            }
        }
        let (p, cache_lo, cache_hi) = crate::metal::memory::translate_root_view_checked(va)?;
        if p.wrap_offset <= va && p.wrap_offset <= p.offset && p.wrap_offset <= p.gpu {
            let wrap_start = va - p.wrap_offset;
            let wrap_end = va.saturating_add(p.left as u64);
            let base = crate::metal::memory::Place {
                handle: p.handle,
                offset: p.offset - p.wrap_offset,
                wrap_offset: 0,
                gpu: p.gpu - p.wrap_offset,
                left: (wrap_end - wrap_start) as usize,
                id: p.id,
                wrap_id: p.wrap_id,
            };
            let slot = self.root_cache_next & 15;
            self.root_cache[slot] = Some((cache_lo, cache_hi, wrap_start, base));
            self.root_cache_last = slot;
            self.root_cache_next = self.root_cache_next.wrapping_add(1);
        }
        Some(p)
    }

    fn flush_query_resolves(&mut self) {
        for (heap_buf, kind, first, count, dst, dst_off) in self.pending_query_resolves.drain(..) {
            self.current.stream.query_resolve(heap_buf, kind, first, count, dst, dst_off);
        }
    }

    fn queue_query_resolve(&mut self, heap_buf: Handle, kind: u32, first: u32, count: u32, dst: Handle, dst_off: u64) {
        if self.pass.is_some() {
            self.pending_query_resolves.push((heap_buf, kind, first, count, dst, dst_off));
        } else {
            self.current.stream.query_resolve(heap_buf, kind, first, count, dst, dst_off);
        }
    }

    fn end_pass(&mut self) {
        self.pass_kept = false;
        if self.pass.take().is_some() {
            if let Some((heap_buf, idx)) = self.active_occlusion {
                self.current.stream.query_end(heap_buf, idx);
            }
            self.current.stream.end_pass();
            self.reset_pass_state();
            self.settle_mesh_draws();
            // `HAYT_WIRE_OVERLAY`: the pass's wires, while what their draws read is still theirs.
            if !self.pass_wires.is_empty() {
                let wires = std::mem::take(&mut self.pass_wires);
                if let Some(cover) = crate::metal::wire_overlay::cover(&mut self.current.stream, &wires) {
                    self.current.wire_cover = Some(self.current.wire_cover.map_or(cover, |first| first.joined(cover)));
                }
            }
        }
        self.flush_query_resolves();
    }

    /// The pass has ended: its merged runs take their draws' places (`HAYT_METAL_MERGE_DRAWS`), and
    /// what they and its pulled draws (`HAYT_METAL_MESH_PULL`) need done first goes ahead of it, in
    /// one change of the stream: every place noted while the pass was open is of the words as they
    /// were recorded.
    fn settle_mesh_draws(&mut self) {
        let start = self.runs.start;
        let mut ahead = self.pull_block();
        let mut edits = self.merge_runs(&mut ahead);
        if edits.is_empty() && ahead.is_empty() {
            return;
        }
        let moved = ahead.word_len();
        edits.insert(0, (start..start, ahead));
        self.current.stream.edit(start, &edits);
        // (An open pass has no other command that is written again later.)
        for write in &mut self.live_pass_writes {
            if write.actions_word >= start {
                write.actions_word += moved;
            }
        }
    }

    /// Closes the current segment (its pass ended, its stream sealed) into
    /// `done`.
    #[cfg_attr(not(test), allow(dead_code))]
    fn close(&mut self) {
        self.close_with(Vec::new());
    }

    fn note_texback(&mut self, resource: This) {
        if let Some(t) = crate::metal::texture::texture(resource) {
            self.invalidate_live_writes(t.handle, None);
        }
        if !crate::texback::wanted(resource)
            || self.texback_targets.iter().any(|t| t.owner() == resource as usize && t.valid())
        {
            return;
        }
        if let Some(target) = crate::texback::MetalTarget::new(resource) {
            self.texback_targets.push(target);
        }
    }

    fn kill_live_writes(
        &mut self,
        backing: Handle,
        range: SubresRange,
        emit_discard: bool,
        keep_tex: Option<&Arc<MetalTexture>>,
    ) {
        if !tbdr_dontcare_on() || backing == 0 {
            return;
        }
        let mut i = 0;
        while i < self.live_pass_writes.len() {
            let w = self.live_pass_writes[i];
            if w.backing == backing && range.covers(w.level, w.slice, w.layers, w.aspect) {
                if self.current.stream.set_pass_store_dont_care(w.actions_word) {
                    let idx = if w.aspect == ASPECT_COLOR { 0 } else { 1 };
                    TBDR_RS_COUNTS[idx].fetch_add(1, Ordering::Relaxed);
                }
                self.live_pass_writes.swap_remove(i);
            } else if w.backing == backing && range.overlaps(w.level, w.slice, w.layers, w.aspect) {
                self.live_pass_writes.swap_remove(i);
            } else {
                i += 1;
            }
        }
        if emit_discard {
            self.discarded_subres.retain(|&(b, r)| !(b == backing && r == range));
            if self.discarded_subres.len() >= 256 {
                self.discarded_subres.remove(0);
            }
            self.discarded_subres.push((backing, range));
            if self.pass.is_none() {
                self.current.stream.discard(backing, range.pack_for_stream(), u64::from(range.aspects));
                if let Some(t) = keep_tex {
                    self.current.keep.push(t.clone());
                }
            }
        } else {
            self.discarded_subres.retain(|&(b, r)| {
                !(b == backing && (range.all || r.all || (r.aspects & range.aspects != 0 && r.overlaps(range.first_mip, range.first_slice, u32::from(range.num_slices), range.aspects))))
            });
        }
    }

    fn invalidate_live_writes(&mut self, backing: Handle, range: Option<SubresRange>) {
        if backing == 0 || self.live_pass_writes.is_empty() {
            return;
        }
        self.live_pass_writes.retain(|w| {
            if w.backing != backing {
                return true;
            }
            match range {
                None => false,
                Some(r) => !r.overlaps(w.level, w.slice, w.layers, w.aspect),
            }
        });
    }

    fn invalidate_discarded(&mut self, backing: Handle) {
        if backing == 0 || self.discarded_subres.is_empty() {
            return;
        }
        self.discarded_subres.retain(|&(b, _)| b != backing);
    }

    fn invalidate_all_live_writes(&mut self) {
        self.live_pass_writes.clear();
    }

    fn consume_discarded(&mut self, backing: Handle, level: u16, slice: u16, layers: u32, aspect: u8) -> bool {
        if !tbdr_dontcare_on() || backing == 0 || self.discarded_subres.is_empty() {
            return false;
        }
        let mut covered = false;
        self.discarded_subres.retain(|&(b, r)| {
            if b != backing {
                return true;
            }
            if r.covers(level, slice, layers, aspect) {
                covered = true;
                false
            } else {
                !r.overlaps(level, slice, layers, aspect)
            }
        });
        covered
    }

    fn emit_clear(&mut self, c: PendingClear, why: &'static str) {
        if c.size.0 >= 1280 && big_clear_log() {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 24 {
                tracing::info!(why, depth = c.depth, size = ?c.size, format = c.tex.format, frame = crate::frame::current(), "metal: a large clear ran as its own pass");
            }
        }
        let mut a = c.a;
        let first = a.slice;
        let samples = c.tex.samples;
        let layered = c.slice_count > 1 && c.tex.kind != crate::metal::texture::kind::THREE;
        let backing = c.tex.handle;
        self.current.writes(&c.tex);
        if c.depth {
            let has_stencil = format::has_stencil(c.tex.format);
            let clear_aspects = (if c.flags & 1 != 0 { ASPECT_DEPTH } else { 0 })
                | (if has_stencil && (c.flags & 2 != 0) { ASPECT_STENCIL } else { 0 });
            if clear_aspects != 0 {
                let range = SubresRange {
                    first_mip: a.level,
                    num_mips: 1,
                    first_slice: first,
                    num_slices: c.slice_count.min(u32::from(u16::MAX)) as u16,
                    aspects: clear_aspects,
                    all: false,
                };
                self.kill_live_writes(backing, range, false, None);
            }
            let emit = |s: &mut Recording, base: Attachment, orig_slice: u16, layers: u32| {
                let d = Attachment { load: if c.flags & 1 != 0 { 1 } else { 0 }, ..base };
                let st = Attachment { load: if c.flags & 2 != 0 { 1 } else { 0 }, ..base };
                s.current.stream.pass(&[], Some((d, c.dval)), has_stencil.then_some((st, c.sval)), c.size, samples, layers);
                let op = s.current.stream.last_op_index();
                if tbdr_dontcare_on() && backing != 0 {
                    s.live_pass_writes.push(LivePassWrite { backing, level: base.level, slice: orig_slice, layers, aspect: ASPECT_DEPTH, actions_word: op + 42 });
                    if has_stencil {
                        s.live_pass_writes.push(LivePassWrite { backing, level: base.level, slice: orig_slice, layers, aspect: ASPECT_STENCIL, actions_word: op + 46 });
                    }
                }
                s.current.stream.end_pass();
            };
            if layered && first == 0 {
                emit(self, a, first, c.slice_count);
            } else if layered
                && let Some(v) = c.tex.view((c.view_format, c.tex.kind, 0, c.tex.mips, u32::from(first), c.slice_count, 0))
            {
                a.texture = v.handle;
                a.slice = 0;
                emit(self, a, first, c.slice_count);
            } else {
                for s in 0..c.slice_count {
                    let sl = first + s as u16;
                    a.slice = sl;
                    emit(self, a, sl, 1);
                }
            }
        } else {
            let range = SubresRange {
                first_mip: a.level,
                num_mips: 1,
                first_slice: first,
                num_slices: c.slice_count.min(u32::from(u16::MAX)) as u16,
                aspects: ASPECT_COLOR,
                all: false,
            };
            self.kill_live_writes(backing, range, false, None);
            a.load = 1;
            let emit_c = |s: &mut Recording, att: Attachment, orig_slice: u16, layers: u32| {
                s.current.stream.pass(&[(att, c.color)], None, None, c.size, samples, layers);
                let op = s.current.stream.last_op_index();
                if tbdr_dontcare_on() && backing != 0 {
                    s.live_pass_writes.push(LivePassWrite { backing, level: att.level, slice: orig_slice, layers, aspect: ASPECT_COLOR, actions_word: op + 2 });
                }
                s.current.stream.end_pass();
            };
            if layered && first == 0 {
                emit_c(self, a, first, c.slice_count);
            } else if layered
                && let Some(v) = c.tex.view((c.view_format, c.tex.kind, 0, c.tex.mips, u32::from(first), c.slice_count, 0))
            {
                a.texture = v.handle;
                a.slice = 0;
                emit_c(self, a, first, c.slice_count);
            } else {
                for s in 0..c.slice_count {
                    let sl = first + s as u16;
                    a.slice = sl;
                    emit_c(self, a, sl, 1);
                }
            }
            if let Some(target) = c.texback
                && target.valid()
                && !self.texback_targets.iter().any(|t| t.owner() == target.owner() && t.valid())
            {
                self.texback_targets.push(target);
            }
        }
        self.current.keep.push(c.tex);
    }

    fn flush_pending_clears(&mut self, why: &'static str) {
        if self.pending_clears.is_empty() {
            return;
        }
        self.end_pass();
        let pending = std::mem::take(&mut self.pending_clears);
        for c in pending {
            self.emit_clear(c, why);
        }
    }

    fn flush_clears_for(&mut self, resource: This) {
        if self.pending_clears.is_empty() {
            return;
        }
        if !self.pending_clears.iter().any(|c| c.resource == resource) {
            return;
        }
        self.end_pass();
        let mut keep = Vec::new();
        let pending = std::mem::take(&mut self.pending_clears);
        for c in pending {
            if c.resource == resource {
                self.emit_clear(c, "its resource is used");
            } else {
                keep.push(c);
            }
        }
        self.pending_clears = keep;
    }

    /// Flushes prior pending clears in order if any existing clear overlaps
    /// `(backing, level, slice..slice+slice_count)` without being the exact
    /// same subresource view that will be replaced or merged.
    fn flush_overlapping_clears(
        &mut self,
        backing: Handle,
        level: u16,
        slice: u16,
        slice_count: u32,
        is_depth: bool,
        exact_tex: Handle,
    ) {
        let start = u32::from(slice);
        let end = start.saturating_add(slice_count.max(1));
        let overlaps = self.pending_clears.iter().any(|c| {
            if c.tex.handle != backing || c.a.level != level {
                return false;
            }
            if c.depth == is_depth
                && c.a.texture == exact_tex
                && c.a.slice == slice
                && c.slice_count == slice_count
            {
                return false;
            }
            let cs = u32::from(c.a.slice);
            let ce = cs.saturating_add(c.slice_count.max(1));
            cs < end && start < ce
        });
        if overlaps {
            self.flush_pending_clears("overlapping clear");
        }
    }

    /// Flushes any coalesced ray-structure batch while `collecting_into` is active.
    fn flush_pending_rt(&mut self) {
        if self.pending_rt.is_empty() {
            return;
        }
        let batch = self.pending_rt.take();
        if let Some(m) = crate::metal::metal() {
            self.end_pass();
            self.current.stream.barrier();
            self.current.stream.lanes = crate::metal::rt::lanes();
            if crate::metal::rt::wide() {
                self.current.stream.wide_open();
                self.current.stream.barrier();
            }
            let (kept, written) = crate::metal::rt::flush_batch(m, &mut self.current.stream, batch);
            self.current.stream.lane_close();
            self.current.stream.barrier();
            self.current.structures.extend(kept);
            for at in written {
                self.current.gpu_writes.push((at as usize, 4));
            }
        }
    }

    /// Flushes any coalesced ray-structure batch from `with_state` contexts.
    fn flush_pending_rt_collecting(&mut self) {
        if self.pending_rt.is_empty() {
            return;
        }
        let epoch = crate::metal::memory::move_epoch();
        if self.current.move_epoch == 0 {
            self.current.move_epoch = epoch;
            self.cache_epoch = epoch;
        } else if self.cache_epoch != epoch {
            self.wrap_cache = [None; 16];
            self.root_cache = [None; 16];
            self.cache_epoch = epoch;
        }
        let mut pins = std::mem::take(&mut self.current.pins);
        crate::metal::memory::collecting_into(&mut pins, || self.flush_pending_rt());
        self.current.pins = pins;
    }

    fn close_with(&mut self, uploads: Vec<Arc<super::Upload>>) {
        self.flush_deferred_slots();
        self.flush_pending_rt_collecting();
        self.flush_pending_clears("close_with");
        self.end_pass();
        self.copy_sun_mask();
        if !self.texback_targets.is_empty() {
            self.current.stream.barrier();
            for target in self.texback_targets.drain(..) {
                if let Some((back, tex)) = crate::texback::record_metal(&mut self.current.stream, target) {
                    self.current.texbacks.push(back);
                    self.current.keep.push(tex);
                }
            }
            self.current.stream.barrier();
        }
        self.wrap_cache = [None; 16];
        self.root_cache = [None; 16];
        self.cache_epoch = 0;
        self.live_pass_writes.clear();
        self.discarded_subres.clear();
        let mut segment = std::mem::take(&mut self.current);
        segment.twin_uses = self.twin_uses.drain().map(|(_, u)| u).collect();
        segment.uploads = uploads;
        segment.closed = crate::metal::texture::replaced_epoch();
        segment.stream.finished();
        segment.stream.sealed();
        self.done.push(Arc::new(segment));
    }

    /// Tracks a use of depth/stencil texture `t` on `side` (`DEPTH` or `TWIN`),
    /// recording an intra-segment sync when an earlier write in this segment
    /// left the other side newer.
    fn use_depth_twin(&mut self, t: &Arc<MetalTexture>, side: u8, writes: bool) {
        use crate::metal::texture::{BOTH, DEPTH};
        if !format::has_depth(t.format) {
            return;
        }
        let key = Arc::as_ptr(t) as usize;
        let copy = match self.twin_uses.entry(key) {
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(TwinUse { depth: t.clone(), first: side, late: None, last: writes.then_some(side) });
                None
            }
            std::collections::hash_map::Entry::Occupied(mut e) => {
                let u = e.get_mut();
                let current = match u.last {
                    None => u.first == side,
                    Some(newer) => newer == BOTH || newer == side,
                };
                let mut copy = (!current).then_some(side == DEPTH);
                if copy.is_some() && u.last.is_none() {
                    u.late = u.late.or(Some(side));
                    copy = None;
                }
                if copy.is_some() {
                    u.last = Some(BOTH);
                }
                if writes {
                    u.last = Some(side);
                }
                copy
            }
        };
        if let Some(to_depth) = copy {
            self.end_pass();
            self.invalidate_live_writes(t.handle, None);
            self.invalidate_discarded(t.handle);
            if t.record_twin_sync(to_depth, &mut self.current.stream) {
                self.current.keep.push(t.clone());
            }
        }
    }

    /// Applies depth/stencil descriptor uses collected by `arguments()`.
    fn apply_pending_twin_uses(&mut self) {
        use crate::metal::texture::{DEPTH, TWIN};
        if self.pending_twin_uses.is_empty() {
            return;
        }
        let mut pending = std::mem::take(&mut self.pending_twin_uses);
        for (t, uav) in pending.drain(..) {
            let side = if uav { TWIN } else { DEPTH };
            self.use_depth_twin(&t, side, uav);
        }
        self.pending_twin_uses = pending;
    }

    /// Refreshes active bindless `ResourceDescriptorHeap` RTAS entries in the
    /// bound view heap's twin before dispatching a heap-indexed ray-query shader.
    fn refresh_heap_structures(&mut self, p: &crate::pipeline::metal::MetalPipeline) {
        if !p.heap_ray_queries {
            return;
        }
        // Any heap-indexed ray-query shader may read structures rebuilt beside the stream.
        if crate::mac_switches::metal_rt_lane() {
            self.current.stream.next_traces();
        }
        if p.heap_only_rtas && crate::mac_switches::ray_queries() {
            if let Some((shader, _)) = p.stages.first() {
                crate::metal::rt::heap_query_bound(&shader.hash);
            }
        }
        let Some(twin) = self.view_twin() else { return };
        if !twin.has_structures() {
            twin.ensure_null_structure_slot();
            twin.clear_structure_cache_if_empty();
            return;
        }
        let epoch = (std::ptr::from_ref(twin) as usize, crate::metal::rt::top_gen(), twin.structure_epoch());
        if self.current.heap_structures_epoch == Some(epoch) {
            return;
        }
        if let Some((refreshed_top, refreshed_ep)) = twin.refresh_structures(&mut self.current.structures) {
            self.current.heap_structures_epoch = Some((std::ptr::from_ref(twin) as usize, refreshed_top, refreshed_ep));
        }
    }

    /// The view and sampler heaps' Metal twins; with no view heap bound,
    /// ours (for title memory).
    #[inline]
    fn heap_handles(&self) -> (Handle, Handle) {
        let views = self.view_twin().map_or(0, |t| t.handle());
        let samplers = self.heap_spans[1]
            .map(|(_, _, _, t)| t.handle())
            .or_else(|| (self.heaps[1] != 0).then(|| crate::descriptor::heap(self.heaps[1] as This).metal().map(|t| t.handle())).flatten())
            .unwrap_or(0);
        (views, samplers)
    }

    /// The bound view heap's Metal twin, else ours.
    #[inline]
    fn view_twin(&self) -> Option<&'static crate::descriptor::metal::MetalHeap> {
        if let Some((_, _, _, t)) = self.heap_spans[0] {
            return Some(t);
        }
        match self.heaps[0] {
            0 => crate::descriptor::metal::own(),
            h => crate::descriptor::heap(h as This).metal(),
        }
    }

    #[inline]
    fn view_heap_info(&mut self) -> ViewHeapCache {
        if self.view_heap_cache.valid {
            return self.view_heap_cache;
        }
        let twin = self.view_twin();
        let (page_table, view_addresses) = twin.and_then(|t| t.memory()).unwrap_or((0, 0));
        let strides = twin.and_then(|t| t.strides()).unwrap_or(0);
        let marks = twin.and_then(|t| t.marks()).unwrap_or(0);
        let pair_first = twin.and_then(|t| t.pair_first());
        let info = ViewHeapCache { twin, page_table, view_addresses, strides, marks, pair_first, valid: true };
        self.view_heap_cache = info;
        info
    }

    #[inline]
    fn name_holding_cached(&mut self, va: u64, len: u64) {
        if va >= 0x10000 {
            let page = va >> 16;
            if self.named_pages.contains(&page) {
                return;
            }
            crate::metal::pages::name_holding(va, len);
            self.named_pages[self.named_pages_next & 3] = page;
            self.named_pages_next = self.named_pages_next.wrapping_add(1);
        } else {
            crate::metal::pages::name_holding(va, len);
        }
    }

    /// The bound heap holding `handle`: its start, and which.
    fn heap_of(&self, handle: u64) -> Option<(u64, usize)> {
        for (i, span) in self.heap_spans.iter().enumerate() {
            if let Some((start, end, _, _)) = *span
                && handle >= start
                && handle < end
            {
                return Some((start, i));
            }
        }
        self.heaps.iter().enumerate().filter(|(_, h)| **h != 0).find_map(|(i, &h)| {
            let heap = crate::descriptor::heap(h as This);
            heap.index(handle).map(|_| (heap.start, i))
        })
    }

    #[inline]
    fn buffer_holding_cached(&mut self, address: u64) -> Option<(u64, u64)> {
        let end = address.checked_add(1)?;
        let epoch = crate::shadow::lookup_epoch();
        if self.hold_epoch != epoch {
            self.hold_epoch = epoch;
            self.hold_cache.fill((0, 0, 0, 0));
            self.hold_cache_last = 0;
            self.hold_cache_next = 0;
        } else {
            let (vlo, vhi, fs, fl) = self.hold_cache[self.hold_cache_last];
            if vhi != 0 && address >= vlo && end <= vhi {
                return (fl != u64::MAX).then_some((fs, fl));
            }
            for i in 0..self.hold_cache.len() {
                if i == self.hold_cache_last {
                    continue;
                }
                let (vlo, vhi, fs, fl) = self.hold_cache[i];
                if vhi != 0 && address >= vlo && end <= vhi {
                    self.hold_cache_last = i;
                    return (fl != u64::MAX).then_some((fs, fl));
                }
            }
        }
        let (res, vlo, vhi) = crate::shadow::buffer_holding_interval(address, 1);
        if vlo < vhi {
            let slot = self.hold_cache_next & 7;
            self.hold_cache[slot] = match res {
                Some((fs, fl)) => (vlo, vhi, fs, fl),
                None => (vlo, vhi, 0, u64::MAX),
            };
            self.hold_cache_last = slot;
            self.hold_cache_next = self.hold_cache_next.wrapping_add(1);
        }
        res
    }

    /// Stage `stage`'s root arguments into `out` and `arg_fixes` (cleared and
    /// reused by the caller to avoid per-draw/dispatch heap allocations).
    fn arguments_into(
        &mut self,
        p: &crate::pipeline::metal::MetalPipeline,
        stage: usize,
        compute: bool,
        out: &mut Vec<u8>,
        arg_fixes: &mut ArgFixes,
    ) -> bool {
        use crate::metal::stream::ArgFix;
        use plan::{Address, Step, User};
        out.clear();
        arg_fixes.clear();
        let Some(plan) = p.plans[stage].get_or_init(|| plan::StagePlan::new(p, stage)) else { return false };
        let shader = &*p.stages[stage].0;
        // `HAYT_METAL_RT=only`: a program that walks the console's structures, with no replacement or
        // translated host ray query (table-bound structure slot or bindless heap query), has nothing to
        // walk: dropped and counted.
        if plan.walks {
            crate::metal::rt::walk_dropped(&shader.hash);
            return false;
        }
        let roots_i = usize::from(compute);
        let vh = self.view_heap_info();
        out.reserve(plan.room);
        for step in &plan.steps {
            let address = match step {
                Step::Constants { dwords, user } => {
                    let base = out.len();
                    let values = append_constants(out, *dwords);
                    self.arg_places.clear();
                    for user in user {
                        let u = match user {
                            &User::Constants { slot, dword, index, count } => {
                                let to = &mut values[index as usize..(index + count) as usize];
                                let from = match self.roots[roots_i].get(usize::from(slot)) {
                                    Some(Root::Constants(c)) => c.get(dword as usize..).unwrap_or_default(),
                                    _ => &[],
                                };
                                let n = to.len().min(from.len());
                                if n != 0 {
                                    // SAFETY: `from` (`&[u32]`) and `to` (`&mut [[u8; 4]]`) share little-endian 4-byte layout and do not overlap;
                                    // remaining tail elements were already zero-filled by `append_constants`.
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            from.as_ptr().cast::<u8>(),
                                            to.as_mut_ptr().cast::<u8>(),
                                            n * 4,
                                        );
                                    }
                                }
                                continue;
                            }
                            User::Entry(u) => u,
                        };
                        let root_addr = if u.root == RootType::Descriptor
                            && matches!(
                                u.dword,
                                hayt_shader::emit::ROOT_SRV_VIEW | hayt_shader::emit::ROOT_UAV_VIEW | hayt_shader::emit::ROOT_VIEW_OFFSET
                            )
                            && let Some(Root::View(address)) = self.roots[roots_i].get(usize::from(u.slot))
                            && *address != 0
                        {
                            Some(*address)
                        } else {
                            None
                        };
                        let cached_place = if let Some(address) = root_addr {
                            if let Some(&(_, p)) = self.arg_places.iter().find(|&&(a, _)| a == address) {
                                Some(p)
                            } else {
                                self.name_holding_cached(address, 1);
                                let p = self.translate_root_view_cached(address);
                                self.arg_places.push((address, p));
                                Some(p)
                            }
                        } else {
                            None
                        };
                        let value = match cached_place {
                            Some(place) => self.root_view_value_with(vh.twin, u.dword, place),
                            None => self.user_value(compute, u.slot, u.root, u.dword),
                        };
                        if let Some(v) = values.get_mut(u.index as usize) {
                            let Some(val) = value else { return false };
                            *v = val.to_le_bytes();
                            if let Some(address) = root_addr {
                                let byte = base + u.index as usize * 4;
                                if u.dword == hayt_shader::emit::ROOT_VIEW_OFFSET {
                                    arg_fixes.push(ArgFix::WrapOffset { byte, va: address });
                                } else if let Some(first) = vh.pair_first {
                                    arg_fixes.push(ArgFix::PairIndex {
                                        byte,
                                        va: address,
                                        first,
                                        uav: u.dword == hayt_shader::emit::ROOT_UAV_VIEW,
                                    });
                                }
                            }
                        }
                    }
                    continue;
                }
                Step::Address(address) => *address,
            };
            let mut fix = None;
            let gpu = match address {
                Address::View { slot, kind } => match self.roots[roots_i].get(usize::from(slot)) {
                    Some(&Root::View(va)) if va != 0 => {
                        let fallback: u64 = if matches!(kind, ParamKind::Cbv) { 1 << 16 } else { 1 << 20 };
                        let cap: u64 = if matches!(kind, ParamKind::Cbv) { 1 << 16 } else { 256 << 20 };
                        let len = self
                            .buffer_holding_cached(va)
                            .map_or(fallback, |(start, len)| (start + len - va).clamp(4, cap));
                        self.name_holding_cached(va, len);
                        fix = Some((va, len));
                        match self.translate_cached(va, len) {
                            Some(place) => {
                                if (place.left as u64) < len {
                                    root_view_note(&shader.hash, 1, va, len, place.left as u64);
                                }
                                place.gpu
                            }
                            None => {
                                root_view_note(&shader.hash, 0, va, len, 0);
                                crate::metal::pages::no_memory(matches!(kind, ParamKind::Uav)).unwrap_or(0)
                            }
                        }
                    }
                    _ => {
                        root_view_note(&shader.hash, 2, 0, 0, 0);
                        crate::metal::pages::no_memory(matches!(kind, ParamKind::Uav)).unwrap_or(0)
                    }
                },
                Address::Strides => vh.strides,
                Address::Lists => crate::shader_replace::lists().map_or(0, |l| l.0),
                Address::Shifts => crate::shader_replace::lists().map_or(0, |l| l.1),
                Address::Structure { k, slot, dword, array } => {
                    let title = match self.roots[roots_i].get(usize::from(slot)) {
                        Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                            .as_deref()
                            .and_then(crate::descriptor::host::structure_location),
                        _ => None,
                    };
                    let empty = !array && crate::metal::rt::empty_program(&shader.hash);
                    let Some((header, instances, kept)) = crate::metal::rt::traced(title, k, empty) else { return false };
                    if kept.is_some() && crate::mac_switches::metal_rt_lane() {
                        if compute {
                            self.current.stream.next_traces();
                        } else {
                            crate::metal::rt::draw_traces(&shader.hash);
                        }
                    }
                    if !array && crate::mac_switches::ray_queries() {
                        crate::metal::rt::query_bound(&shader.hash, slot, dword, title.is_some());
                    }
                    self.current.structures.extend(kept);
                    if array { instances } else { header }
                }
                Address::Pool => {
                    if compute && crate::metal::rt::wide() {
                        self.current.stream.next_traces();
                    }
                    crate::metal::rt::positions_views().map_or(0, |v| v.0)
                }
                Address::Counts => {
                    if compute && crate::metal::rt::wide() {
                        self.current.stream.next_traces();
                    }
                    crate::metal::rt::positions_views().map_or(0, |v| v.1)
                }
                Address::PageTable => vh.page_table,
                Address::Bitmap => crate::metal::pages::bitmap().unwrap_or(0),
                Address::ViewAddresses => vh.view_addresses,
                Address::Marks => vh.marks,
                Address::ViewWrites => crate::metal::pages::view_writes().unwrap_or(0),
                Address::Nothing => 0,
            };
            // 8-byte entries at 8-byte offsets, as the converter lays them out after an odd count of constants.
            if !out.len().is_multiple_of(8) {
                out.resize(out.len().next_multiple_of(8), 0);
            }
            if let Some((va, len)) = fix {
                arg_fixes.push(ArgFix::Gpu { byte: out.len(), va, len });
            }
            out.extend_from_slice(&gpu.to_le_bytes());
        }
        // The stage's static samplers' table, after its parameters (`descriptor::metal::static_sampler_table`).
        if plan.samplers {
            out.resize(out.len().next_multiple_of(8), 0);
            out.extend(p.static_samplers.get(stage).copied().unwrap_or(0).to_le_bytes());
        }
        if stage == 0 {
            self.changed_slots.iter_mut().for_each(Vec::clear);
        }
        self.collect_tables(&plan.table_groups, &plan.table_offsets, roots_i);
        if stage + 1 == p.stages.len() {
            self.sync_changed_slots();
        }
        // `HAYT_METAL_VIEW_BYTES=<hash>:<root parameter>:<byte offset>` (a diagnostic): what a program's buffer
        // view holds in title memory.
        if let Some((slot, offset)) = view_bytes_of(&shader.hash)
            && let Some(&Root::Table(table)) = self.roots[roots_i].get(usize::from(slot))
            && let Some(view) = crate::descriptor::view(table + offset)
            && let Some((at, len)) = crate::descriptor::host::buffer_range(&view)
        {
            let mut bytes = vec![0u8; len.min(16 << 20) as usize];
            if crate::host::read_into(at as *const u8, &mut bytes) {
                let mut counts = [0u64; 256];
                for b in &bytes {
                    counts[usize::from(*b)] += 1;
                }
                let mut most: Vec<(u64, usize)> = counts.iter().copied().zip(0..).filter(|c| c.0 > 0).collect();
                most.sort_by(|a, b| b.cmp(a));
                let text: Vec<String> = most.iter().take(6).map(|(n, v)| format!("{v:#04x} x {n}")).collect();
                if let Ok(path) = std::env::var("HAYT_METAL_VIEW_BYTES_FILE") {
                    let _ = std::fs::write(path, &bytes);
                }
                tracing::info!(hash = %shader.hash, "view bytes: {len} bytes at {at:#x}, the byte values most seen: {}", text.join(", "));
            }
        }
        // A replaced program (`HAYT_SHADER_REPLACE`): the views its tables hold, said once.
        if plan.counts_bind() && crate::shader_replace::logs_views(&shader.hash) {
            self.flush_deferred_slots();
            let views: Vec<String> = shader
                .translated()
                .into_iter()
                .flat_map(|t| &t.used)
                .filter(|u| u.root == RootType::Table)
                .filter_map(|u| {
                    let Some(&Root::Table(handle)) = self.roots[roots_i].get(usize::from(u.slot)) else { return None };
                    let (start, _, step, twin) = self.heap_spans.into_iter().flatten().find(|s| handle >= s.0 && handle < s.1)?;
                    let diff = handle + u64::from(u.table_offset_dwords) * 4 - start;
                    let index = if step == 32 { (diff >> 5) as usize } else { (diff / step) as usize };
                    let (entry, stride) = twin.peek(index)?;
                    Some(format!(
                        "{}+{:#x}:{:?} slot {index} stride {stride:#x} buffer {} typed {} bytes {}",
                        u.slot,
                        u.table_offset_dwords * 4,
                        u.kind,
                        entry.gpu != 0,
                        entry.view != 0,
                        entry.metadata & 0xffff_ffff
                    ))
                })
                .collect();
            tracing::info!(
                hash = %shader.hash,
                views = %views.join("; "),
                "shader replacement views: root parameter+byte offset:kind, the twin's slot, its view-stride dword (bit 31: an integer format) and entry, at the program's 64th bind"
            );
        }
        true
    }

    /// Collects those of the slots described by `groups`/`offsets` (grouped by
    /// root parameter) that the title wrote since they were last brought up to
    /// date, for [`Recording::sync_changed_slots`], and notes the depth textures
    /// and texture copies the others show.
    #[inline(never)]
    fn collect_tables(&mut self, groups: &[(u8, u32, u32)], offsets: &[u64], roots_i: usize) {
        let heap_spans = self.heap_spans;
        for &(slot, off_start, off_end) in groups {
            let Some(&Root::Table(handle)) = self.roots[roots_i].get(usize::from(slot)) else { continue };
            let found = if let Some((start, end, step, twin)) = heap_spans[0]
                && handle >= start
                && handle < end
            {
                Some((0, start, end, step, twin))
            } else if let Some((start, end, step, twin)) = heap_spans[1]
                && handle >= start
                && handle < end
            {
                Some((1, start, end, step, twin))
            } else {
                None
            };
            let Some((kind, start, end, step, twin)) = found else { continue };
            let keys = twin.keys_slice();
            let check_attached = kind == 0 && twin.has_attached();
            let attached_bits = twin.attached_bits_slice();
            let is_sampler = twin.is_sampler();
            let slice = &offsets[off_start as usize..off_end as usize];
            let base_off = handle - start;
            let max_off = end - handle;
            if step == 32 {
                for &offset in slice {
                    if offset >= max_off {
                        continue;
                    }
                    let at = handle + offset;
                    let idx = ((base_off + offset) >> 5) as u32;
                    let idx_u = idx as usize;
                    // SAFETY: `at` is inside the bound heap span `[start, end)`.
                    let tag = unsafe { (at as *const u32).read_unaligned() };
                    let key = unsafe { ((at + 4) as *const u64).read_unaligned() };
                    let cur = unsafe { keys.get_unchecked(idx_u) }.load(Ordering::Acquire);
                    let expected = if tag == VIEW_TAG_WORD { key } else { 0 };
                    if cur == expected {
                        if check_attached {
                            let w = idx_u >> 6;
                            let bit = 1u64 << (idx_u & 63);
                            // SAFETY: `idx_u < keys.len()` and `attached_bits` covers `count`.
                            if (unsafe { attached_bits.get_unchecked(w) }.load(Ordering::Relaxed) & bit) != 0 {
                                self.note_attached_slow(twin, idx);
                            }
                        }
                    } else if is_sampler
                        || expected == 0
                        || crate::descriptor::inline::is_plain_buffer_record(expected as u32, (expected >> 32) as u32)
                    {
                        let seen = &mut self.deferred_seen[kind][(idx as usize) & 63];
                        if *seen != idx {
                            *seen = idx;
                            self.deferred_slots[kind].push((idx, at));
                        }
                    } else {
                        self.changed_slots[kind].push((idx, at));
                    }
                }
            } else {
                for &offset in slice {
                    if offset >= max_off {
                        continue;
                    }
                    let at = handle + offset;
                    let idx = ((base_off + offset) / step) as u32;
                    let idx_u = idx as usize;
                    // SAFETY: `at` is inside the bound heap span `[start, end)`.
                    let tag = unsafe { (at as *const u32).read_unaligned() };
                    let key = unsafe { ((at + 4) as *const u64).read_unaligned() };
                    let cur = unsafe { keys.get_unchecked(idx_u) }.load(Ordering::Acquire);
                    let expected = if tag == VIEW_TAG_WORD { key } else { 0 };
                    if cur == expected {
                        if check_attached {
                            let w = idx_u >> 6;
                            let bit = 1u64 << (idx_u & 63);
                            // SAFETY: `idx_u < keys.len()` and `attached_bits` covers `count`.
                            if (unsafe { attached_bits.get_unchecked(w) }.load(Ordering::Relaxed) & bit) != 0 {
                                self.note_attached_slow(twin, idx);
                            }
                        }
                    } else if is_sampler
                        || expected == 0
                        || crate::descriptor::inline::is_plain_buffer_record(expected as u32, (expected >> 32) as u32)
                    {
                        let seen = &mut self.deferred_seen[kind][(idx as usize) & 63];
                        if *seen != idx {
                            *seen = idx;
                            self.deferred_slots[kind].push((idx, at));
                        }
                    } else {
                        self.changed_slots[kind].push((idx, at));
                    }
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn note_attached_slow(&mut self, twin: &crate::descriptor::metal::MetalHeap, index: u32) {
        if let Some(dt) = twin.depth_at(index) {
            self.pending_twin_uses.push(dt);
        }
        if let Some(res) = twin.texback_at(index) {
            self.note_texback(res);
        }
    }

    /// Syncs plain buffer/CBV/sampler descriptor slots batched across draws/dispatches
    /// since the last heap bind or list reset in one `sync_indices` call per bound heap.
    fn flush_deferred_slots(&mut self) {
        self.make_deferred_slots([crate::put_off::Now::Wait; 2]);
    }

    /// Makes the deferred slots of each heap as `how` says of it: all of them, or those that need no wait.
    fn make_deferred_slots(&mut self, how: [crate::put_off::Now; 2]) {
        use crate::put_off::Now;
        if (0..2).all(|kind| how[kind] == Now::Collect || self.deferred_slots[kind].is_empty()) {
            return;
        }
        // If already inside `with_raw`'s `collecting_into` (`SINK` non-null), reuse it;
        // otherwise pin directly into `self.current.pins` (e.g., from `close_with`/`set_heaps`).
        let flush_inner = |this: &mut Self| {
            for kind in 0..2 {
                if how[kind] == Now::Collect || this.deferred_slots[kind].is_empty() {
                    continue;
                }
                if how[kind] == Now::Try
                    && let Some((_, _, _, twin)) = this.heap_spans[kind]
                {
                    let slots = &mut this.deferred_slots[kind];
                    // A slot made may change again, so what is noted as collected goes with any made.
                    if crate::metal::memory::ignoring_misses(|| twin.sync_indices_free(slots)) {
                        this.deferred_seen[kind] = [u32::MAX; 64];
                    }
                    this.deferred_left[kind] = slots.len();
                    continue;
                }
                this.deferred_left[kind] = 0;
                let mut deferred = std::mem::take(&mut this.deferred_slots[kind]);
                this.deferred_seen[kind] = [u32::MAX; 64];
                if let Some((_, _, _, twin)) = this.heap_spans[kind] {
                    crate::metal::memory::ignoring_misses(|| twin.sync_indices(&mut deferred));
                }
                deferred.clear();
                this.deferred_slots[kind] = deferred;
            }
        };
        if crate::metal::memory::is_collecting() {
            flush_inner(self);
        } else {
            let mut pins = std::mem::take(&mut self.current.pins);
            crate::metal::memory::collecting_into(&mut pins, || flush_inner(self));
            self.current.pins = pins;
        }
    }

    /// Brings the slots collected for all stages up to date, and notes what they show now.
    fn sync_changed_slots(&mut self) {
        for kind in 0..2 {
            if self.changed_slots[kind].is_empty() {
                continue;
            }
            let Some((_, _, _, twin)) = self.heap_spans[kind] else { continue };
            let mut changed = std::mem::take(&mut self.changed_slots[kind]);
            crate::metal::memory::ignoring_misses(|| twin.sync_indices(&mut changed));
            for &(index, _) in &changed {
                self.note_attached(twin, index);
            }
            changed.clear();
            self.changed_slots[kind] = changed;
        }
        if self.deferred_slots.iter().any(|slots| slots.len() >= crate::put_off::AGAIN) {
            let on = crate::put_off::on();
            let how = |kind: usize| crate::put_off::now(self.deferred_slots[kind].len(), self.deferred_left[kind], on);
            self.make_deferred_slots([how(0), how(1)]);
        }
    }

    /// Has the draws and dispatches recorded counted: every thread's go to the same two places, so not each on its own.
    fn count(&mut self) {
        let (draws, dispatches) = std::mem::take(&mut self.counted);
        super::count_recorded(draws, dispatches);
    }

    /// Notes the depth texture slot `index` of `twin` shows, and the texture it writes whose texels go back to title
    /// memory, for the draw or dispatch being bound; few slots show either.
    #[inline]
    fn note_attached(&mut self, twin: &crate::descriptor::metal::MetalHeap, index: u32) {
        if !twin.attached(index) {
            return;
        }
        if let Some(dt) = twin.depth_at(index) {
            self.pending_twin_uses.push(dt);
        }
        if let Some(res) = twin.texback_at(index) {
            self.note_texback(res);
        }
    }

    #[inline]
    fn root_view_value_with(
        &self,
        twin: Option<&'static crate::descriptor::metal::MetalHeap>,
        dword: u32,
        place: Option<crate::metal::memory::Place>,
    ) -> Option<u32> {
        if dword == hayt_shader::emit::ROOT_VIEW_OFFSET {
            return Some(place.map_or(0, |p| p.wrap_offset as u32));
        }
        let uav = u32::from(dword == hayt_shader::emit::ROOT_UAV_VIEW);
        Some(twin.and_then(|t| t.pair_index(place.and_then(|p| p.id))).map_or(0, |index| index + uav))
    }

    fn root_view_value(&self, dword: u32, place: Option<crate::metal::memory::Place>) -> Option<u32> {
        self.root_view_value_with(self.view_twin(), dword, place)
    }

    /// A user-data dword as the D3D12 path computes it (`draw::State::user_value`).
    fn user_value(&mut self, compute: bool, slot: u8, root: RootType, dword: u32) -> Option<u32> {
        let roots_i = usize::from(compute);
        Some(match (self.roots[roots_i].get(usize::from(slot)), root) {
            (_, RootType::Other(hayt_shader::emit::USER_DISPATCH_THREADS)) => {
                self.thread_counts.get(dword as usize).copied().unwrap_or(0)
            }
            // mac: the host's frame time, as f32 bits (`crate::exposure_rate`).
            (_, RootType::Other(hayt_shader::emit::USER_FRAME_SECONDS)) => crate::exposure_rate::step_bits(),
            // A replacement shader's host-computed words, by the reference numbering
            // (`crate::shader_replace::REPLACE_TAG`): the first group of a dispatch in parts, 0.
            (_, RootType::Other(kind)) if crate::shader_replace::host_word(kind).is_some() => {
                crate::shader_replace::host_word(kind).unwrap_or(0)
            }
            // A root view the shader reads through the heap
            // (`hayt_shader::emit`, "Root SRVs and root UAVs"): the raw
            // view of the wrap (or contiguous multi-wrap span) holding the
            // root address, which the view heap's twin keeps in its pairs,
            // and the address's offset in it. No wrap holds it: the null pair,
            // which reads 0.
            (Some(Root::View(address)), RootType::Descriptor)
                if dword == hayt_shader::emit::ROOT_SRV_VIEW
                    || dword == hayt_shader::emit::ROOT_UAV_VIEW
                    || dword == hayt_shader::emit::ROOT_VIEW_OFFSET =>
            {
                let address = *address;
                if address != 0 {
                    self.name_holding_cached(address, 1);
                }
                let place = (address != 0).then(|| self.translate_root_view_cached(address)).flatten();
                return self.root_view_value(dword, place);
            }
            (Some(Root::View(address)), RootType::Descriptor) if dword < 2 => {
                // The shader reads title memory there through the page table:
                // named, as the D3D12 path makes sure a copy holds it.
                let address = *address;
                if dword == 0 && address != 0 {
                    self.name_holding_cached(address, 1);
                }
                (address >> (32 * dword)) as u32
            }
            (Some(Root::Table(handle)), RootType::Table) => {
                self.heap_of(*handle).map_or(0, |(start, _)| (handle - start) as u32)
            }
            (Some(Root::Constants(c)), RootType::Constants) => c.get(dword as usize).copied().unwrap_or(0),
            _ => 0,
        })
    }

    fn targetless(&self) -> bool {
        self.colors.iter().all(|c| c.is_none()) && self.depth.is_none()
    }

    /// The size of a pass with no target: as large as the draw's viewport. (0, 0): not known.
    fn no_target_size(&self) -> (u32, u32) {
        self.viewports
            .first()
            .map(|v| ((v[0] + v[2]).ceil().clamp(0.0, 16384.0) as u32, (v[1] + v[3]).ceil().clamp(0.0, 16384.0) as u32))
            .filter(|&(w, h)| w > 0 && h > 0)
            .or_else(|| {
                self.scissors
                    .first()
                    .map(|s| ((s[0] + s[2]).min(16384), (s[1] + s[3]).min(16384)))
                    .filter(|&(w, h)| w > 0 && h > 0)
            })
            .unwrap_or((0, 0))
    }

    /// How many layers a pass with no target of `size` has: a grid (a pixel for 32x32 of the picture)
    /// gets the layers its geometry program writes ([`crate::pipeline::metal::grid_layers`]).
    fn no_target_layers(size: (u32, u32)) -> u32 {
        if size.0 <= 256 && size.1 <= 256 {
            crate::pipeline::metal::grid_layers()
        } else {
            1
        }
    }

    /// Where a film draw goes in the pass that is open, if that one was cleared for a film.
    fn film_region(&self, film: bool) -> Option<crate::video_aspect::Region> {
        crate::video_aspect::fit(self.film_target.filter(|_| film)?, &self.viewports, &self.scissors)
    }

    /// Opens the render pass the targets need, unless it is open.
    /// `film`: the draw puts a film on screen ([`crate::video_aspect`]). If it is to be fitted, a pass is
    /// opened for it with its target cleared to opaque black, and `region` gets where it goes.
    fn pass(&mut self, film: bool, region: &mut Option<crate::video_aspect::Region>) -> bool {
        // An open pass would keep what was drawn before beside the film: it gets one of its own.
        if film && self.film_target.is_none() {
            self.end_pass();
        }
        if self.pass_kept {
            self.apply_pending_twin_uses();
            // A twin sync can end the open pass.
            if self.pass_kept {
                *region = self.film_region(film);
                return true;
            }
        }
        let targetless = self.targetless();
        let no_target_size = if targetless { self.no_target_size() } else { (0, 0) };
        let key = PassKey {
            colors: std::array::from_fn(|i| self.colors.get(i).copied().flatten().map(|r| r.key())),
            depth: self.depth.map(|r| r.key()),
            no_target_size,
        };
        if self.pass == Some(key) {
            self.apply_pending_twin_uses();
            // A twin sync can end the open pass.
            if self.pass == Some(key) {
                self.pass_kept = !targetless;
                *region = self.film_region(film);
                return true;
            }
        }
        self.end_pass();
        self.film_target = None;
        let mut color_meta: Vec<Option<(Attachment, Arc<MetalTexture>, u32, u64)>> = Vec::with_capacity(self.colors.len());
        let mut size = (0, 0);
        let mut layers = u32::MAX;
        let mut back_colors = Vec::new();
        for record in &self.colors {
            match record.and_then(|r| attachment(&r, false).map(|x| (r.resource, x))) {
                Some((res, (a, t, dims, slice_count, view_format))) => {
                    // What every target holds, as D3D12 renders only
                    // there (a store past a smaller target faults).
                    size = smallest(size, dims);
                    let eff_layers = if t.kind == crate::metal::texture::kind::THREE && a.slice > 0 { 1 } else { slice_count };
                    layers = layers.min(eff_layers);
                    if crate::texback::wanted(res) {
                        back_colors.push(res);
                    }
                    color_meta.push(Some((a, t, slice_count, view_format)));
                }
                None => color_meta.push(None),
            }
        }
        let depth = self.depth.and_then(|r| {
            let (_, words) = r.key();
            let (a, t, dims, slice_count, view_format) = attachment(&r, true)?;
            let has_stencil = format::has_stencil(t.format);
            let read_only = words[0] != 0 && (words[3] & 1 != 0) && (!has_stencil || (words[3] & 2 != 0));
            Some((a, t, dims, slice_count, view_format, has_stencil, !read_only))
        });
        let color_samples = color_meta.iter().flatten().map(|(_, t, _, _)| t.samples);
        let depth_samples = depth.as_ref().map(|(_, t, _, _, _, _, _)| t.samples);
        // Stencil uses the same texture as depth, including for layered views.
        let samples = match render_pass_samples(color_samples, depth_samples) {
            Ok(samples) => samples,
            Err((expected, found)) => {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::warn!(expected, found, "metal: a draw with mixed attachment sample counts was dropped");
                }
                self.pending_twin_uses.clear();
                return false;
            }
        };
        self.apply_pending_twin_uses();
        for (_, t, _, _) in color_meta.iter().flatten() {
            t.written.store(crate::frame::current(), Ordering::Relaxed);
            crate::metal::texture::note_target(t);
            self.current.writes(t);
        }
        for res in back_colors {
            self.note_texback(res);
        }
        if let Some((_, ref t, _, _, _, _, writes)) = depth {
            self.use_depth_twin(t, crate::metal::texture::DEPTH, writes);
            if writes {
                self.current.writes(t);
            }
        }
        let mut depth = depth.map(|(a, t, dims, slice_count, view_format, stencil, _)| {
            size = smallest(size, dims);
            let eff_layers = if t.kind == crate::metal::texture::kind::THREE && a.slice > 0 { 1 } else { slice_count };
            layers = layers.min(eff_layers);
            (a, t, view_format, stencil)
        });
        if layers == u32::MAX || layers == 0 {
            layers = 1;
        }
        // A pass's load action clears the render area, the smallest target's: a clear of a larger target
        // keeps a pass of its own, below.
        let mut colors = Vec::with_capacity(color_meta.len());
        let mut color_track: Vec<Option<(Handle, u16, u16)>> = Vec::with_capacity(color_meta.len());
        let mut formats = [0u64; 8];
        for (i, entry) in color_meta.into_iter().enumerate() {
            if let (Some((_, _, _, view_format)), Some(f)) = (&entry, formats.get_mut(i)) {
                *f = *view_format;
            }
            let (a, clear_color, track) = match entry {
                Some((mut a, t, slice_count, view_format)) => {
                    let orig_tex = a.texture;
                    let orig_slice = a.slice;
                    let backing = t.handle;
                    let mut cval = [0.0; 4];
                    if let Some(pos) = self.pending_clears.iter().position(|c| {
                        !c.depth
                            && c.a.texture == orig_tex
                            && c.a.level == a.level
                            && c.a.slice == orig_slice
                            && c.slice_count == slice_count
                            && slice_count == layers
                            && c.size == size
                    }) {
                        let c = self.pending_clears.remove(pos);
                        a.load = 1;
                        cval = c.color;
                    }
                    if layers > 1 && a.slice > 0 {
                        if let Some(v) = t.view((view_format, t.kind, 0, t.mips, u32::from(a.slice), layers, 0)) {
                            a.texture = v.handle;
                            a.slice = 0;
                        } else {
                            layers = 1;
                        }
                    }
                    let lvl = a.level;
                    self.current.keep.push(t);
                    (a, cval, Some((backing, lvl, orig_slice)))
                }
                None => (Attachment::default(), [0.0; 4], None),
            };
            colors.push((a, clear_color));
            color_track.push(track);
        }
        self.pass_formats = formats;
        let mut depth_track: Option<(Handle, u16, u16, bool)> = None;
        let depth = depth.take().map(|(mut a, t, view_format, stencil)| {
            let orig_tex = a.texture;
            let orig_slice = a.slice;
            let backing = t.handle;
            let mut d_load = 0u8;
            let mut s_load = 0u8;
            let mut dval = 1.0f32;
            let mut sval = 0u8;
            if let Some(pos) = self.pending_clears.iter().position(|c| {
                c.depth
                    && c.a.texture == orig_tex
                    && c.a.level == a.level
                    && c.a.slice == orig_slice
                    && c.slice_count == layers
                    && c.size == size
            }) {
                let c = self.pending_clears.remove(pos);
                if c.flags & 1 != 0 {
                    d_load = 1;
                    dval = c.dval;
                }
                if c.flags & 2 != 0 {
                    s_load = 1;
                    sval = c.sval;
                }
            }
            if layers > 1 && a.slice > 0 {
                if let Some(v) = t.view((view_format, t.kind, 0, t.mips, u32::from(a.slice), layers, 0)) {
                    a.texture = v.handle;
                    a.slice = 0;
                } else {
                    layers = 1;
                }
            }
            depth_track = Some((backing, a.level, orig_slice, stencil));
            self.current.keep.push(t);
            let d = Attachment { load: d_load, ..a };
            let s = Attachment { load: s_load, ..a };
            (d, dval, stencil.then_some((s, sval)))
        });
        // Flush any remaining unmatched pending clears before starting this pass.
        if !self.pending_clears.is_empty() {
            let rest = std::mem::take(&mut self.pending_clears);
            for c in rest {
                self.emit_clear(c, "another pass opens");
            }
        }
        if film
            && samples == 1
            && layers == 1
            && depth.is_some()
            && let [(target, clear)] = colors.as_mut_slice()
            && target.texture != 0
            && target.level == 0
            && target.slice == 0
        {
            if crate::video_aspect::fit([size.0, size.1], &self.viewports, &self.scissors).is_some() {
                self.film_target = Some([size.0, size.1]);
                target.load = 1;
                *clear = [0.0, 0.0, 0.0, 1.0];
            }
        }
        // Apply TBDR load/store analysis against earlier live writes and explicit discards.
        for (i, track) in color_track.iter().enumerate() {
            let Some(&(backing, lvl, orig_slice)) = track.as_ref() else { continue };
            let range = SubresRange::single(lvl, orig_slice, layers, ASPECT_COLOR);
            if colors[i].0.load == 1 {
                self.kill_live_writes(backing, range, false, None);
            } else if self.consume_discarded(backing, lvl, orig_slice, layers, ASPECT_COLOR) {
                colors[i].0.load = 2;
                TBDR_RS_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                self.kill_live_writes(backing, range, false, None);
            } else {
                self.invalidate_live_writes(backing, Some(range));
            }
        }
        let depth = depth.map(|(mut d, dval, mut s)| {
            if let Some((backing, lvl, orig_slice, stencil)) = depth_track {
                let d_range = SubresRange::single(lvl, orig_slice, layers, ASPECT_DEPTH);
                if d.load == 1 {
                    self.kill_live_writes(backing, d_range, false, None);
                } else if self.consume_discarded(backing, lvl, orig_slice, layers, ASPECT_DEPTH) {
                    d.load = 2;
                    TBDR_RS_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                    self.kill_live_writes(backing, d_range, false, None);
                } else {
                    self.invalidate_live_writes(backing, Some(d_range));
                }
                if stencil && let Some((ref mut st, _)) = s {
                    let s_range = SubresRange::single(lvl, orig_slice, layers, ASPECT_STENCIL);
                    if st.load == 1 {
                        self.kill_live_writes(backing, s_range, false, None);
                    } else if self.consume_discarded(backing, lvl, orig_slice, layers, ASPECT_STENCIL) {
                        st.load = 2;
                        TBDR_RS_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                        self.kill_live_writes(backing, s_range, false, None);
                    } else {
                        self.invalidate_live_writes(backing, Some(s_range));
                    }
                }
            }
            (d, dval, s)
        });
        if colors.iter().all(|(a, _)| a.texture == 0) && depth.is_none() {
            if no_target_size == (0, 0) {
                return false;
            }
            size = no_target_size;
            colors.clear();
            color_track.clear();
            layers = Self::no_target_layers(size);
        }
        self.pull.open(&self.current.stream);
        self.runs.begin(self.current.stream.word_len());
        let has_depth = depth.is_some();
        self.current.stream.pass(
            &colors,
            depth.as_ref().map(|&(d, dval, _)| (d, dval)),
            depth.as_ref().and_then(|&(_, _, s)| s),
            size,
            samples,
            layers,
        );
        if let Some((heap_buf, idx)) = self.active_occlusion {
            self.current.stream.query_begin(heap_buf, idx);
        }
        if tbdr_dontcare_on() {
            let op = self.current.stream.last_op_index();
            for (i, track) in color_track.iter().take(8).enumerate() {
                if let Some(&(backing, lvl, orig_slice)) = track.as_ref()
                    && backing != 0
                {
                    self.live_pass_writes.push(LivePassWrite {
                        backing,
                        level: lvl,
                        slice: orig_slice,
                        layers,
                        aspect: ASPECT_COLOR,
                        actions_word: op + 5 * i + 2,
                    });
                }
            }
            if let Some((backing, lvl, orig_slice, stencil)) = depth_track
                && backing != 0
            {
                self.live_pass_writes.push(LivePassWrite {
                    backing,
                    level: lvl,
                    slice: orig_slice,
                    layers,
                    aspect: ASPECT_DEPTH,
                    actions_word: op + 42,
                });
                if stencil {
                    self.live_pass_writes.push(LivePassWrite {
                        backing,
                        level: lvl,
                        slice: orig_slice,
                        layers,
                        aspect: ASPECT_STENCIL,
                        actions_word: op + 46,
                    });
                }
            }
        }
        self.pass = Some(key);
        self.pass_depth = has_depth;
        self.pass_kept = !targetless;
        self.pass_wires.clear();
        self.reset_pass_state();
        *region = self.film_region(film);
        true
    }

    /// Records the draw's state and arguments; false if it cannot draw.
    fn bind_draw(&mut self) -> Option<&'static crate::pipeline::metal::MetalPipeline> {
        self.bind_draw_rects(None, false)
    }

    /// `HAYT_WIRE_OVERLAY`: keeps a wire draw of `p` (its non-fragment arguments as just bound, and the draw
    /// `emit` records), to be drawn again when the pass ends. The draw itself stays in the
    /// G-buffer, unless this says true (`HAYT_WIRE_OVERLAY_ONCE`): then the caller leaves it out. Call right after
    /// `bind_draw`.
    fn capture_wire(&mut self, p: &'static crate::pipeline::metal::MetalPipeline, emit: &dyn Fn(&mut crate::metal::Stream)) -> bool {
        if !p.raster.scene_wire || !crate::metal::wire_overlay::on() || !p.has_wire_overlay() || self.pass_wires.len() >= crate::metal::wire_overlay::MOST {
            return false;
        }
        let heaps = self.heap_handles();
        let mut s = crate::metal::Stream::default();
        for (stage, args, fixes) in &self.stage_args[..p.stages.len()] {
            if *stage != RenderStage::Fragment {
                s.args(*stage, heaps, args);
                s.fix_bytes(fixes);
            }
        }
        emit(&mut s);
        self.pass_wires.push(crate::metal::wire_overlay::Capture { pipeline: p, viewports: self.viewports.clone(), stream: s });
        p.wire_overlay().is_some() && crate::metal::wire_overlay::alone(&self.viewports)
    }

    /// Records the draw's state and arguments; when `expand` is `Some((rects, first))`,
    /// expands per-vertex input-layout rectangle buffers (`p.rect_inputs`) into shared
    /// Metal staging buffers for a triangle-list draw of `rects * 6` vertices from 0.
    /// `quad`: a plain strip of four vertices, as a film is drawn.
    fn bind_draw_rects(&mut self, expand: Option<(u32, u32)>, quad: bool) -> Option<&'static crate::pipeline::metal::MetalPipeline> {
        self.bind_draw_with(expand, None, quad).map(|(p, _)| p)
    }

    /// [`Recording::bind_draw`]; a mesh draw with its group count in `groups` may be pulled
    /// (`HAYT_METAL_MESH_PULL`): then the second value is its ring and the byte of its record
    /// there, the pipeline's vertex and pixel form is bound, and the draw to record is
    /// [`Recording::pulled_draw`].
    #[allow(clippy::type_complexity)]
    fn bind_draw_with(
        &mut self,
        expand: Option<(u32, u32)>,
        groups: Option<pull::Groups>,
        quad: bool,
    ) -> Option<(&'static crate::pipeline::metal::MetalPipeline, Option<(&'static crate::metal::mesh_pull::Ring, u64)>)> {
        let p = crate::pipeline::metal_pipeline(self.pipeline as This).filter(|p| !p.compute && p.hair_share != Some(0.0))?;
        let form = Self::pull_form(p, groups);
        self.pending_twin_uses.clear();
        let heaps = self.heap_handles();
        let n_stages = p.stages.len();
        let mut stages = std::mem::take(&mut self.stage_args);
        if stages.len() < n_stages {
            stages.resize_with(n_stages, || (RenderStage::Vertex, Vec::new(), Vec::new()));
        }
        let mut ok_stages = true;
        let plain = self.grid_plain(p);
        let mut rect =
            std::mem::take(&mut self.rect_draw) && p.rect_vertex.is_some() && plain.is_none();
        for i in 0..n_stages {
            let stage = match p.stages[i].1 {
                Visibility::Pixel => RenderStage::Fragment,
                Visibility::Mesh => RenderStage::Mesh,
                // Geometry emulation runs the vertex program as an object
                // program (or mesh directly when fused under Direct-AIR).
                _ if p.fused_geom && plain.is_none() && !rect => RenderStage::Mesh,
                _ if p.geometry.is_some() && plain.is_none() && !rect => RenderStage::Object,
                _ => RenderStage::Vertex,
            };
            let entry = &mut stages[i];
            entry.0 = stage;
            // A pulled draw: the compute form's arguments for the mesh stage's (the same
            // resources, from the graphics roots).
            let made = match form {
                Some((q, ..)) if stage == RenderStage::Mesh => self.arguments_into(&q.compute, 0, false, &mut entry.1, &mut entry.2),
                _ => self.arguments_into(p, i, false, &mut entry.1, &mut entry.2),
            };
            if !made {
                ok_stages = false;
                break;
            }
        }
        if !ok_stages {
            self.stage_args = stages;
            return None;
        }
        if rect && p.handle_for(&self.pass_formats) != p.handle {
            rect = false;
            let fallback_stage = if p.fused_geom {
                RenderStage::Mesh
            } else {
                RenderStage::Object
            };
            for entry in &mut stages[..n_stages] {
                if entry.0 == RenderStage::Vertex {
                    entry.0 = fallback_stage;
                }
            }
        }
        self.rect_draw = rect;
        // (A viewport of 16:9 leaves the passes as they are.)
        let film = quad
            && self.viewports.first().is_some_and(|v| v[2] * 5.0 > v[3] * 9.0)
            && matches!(p.stages.as_slice(), [(vs, _), (ps, Visibility::Pixel)] if crate::video_aspect::film_program(&vs.hash, &ps.hash));
        let mut region = None;
        if !self.pass(film, &mut region) {
            self.rect_draw = false;
            self.stage_args = stages;
            return None;
        }
        // The pulled draw's place, now that its pass is known. Not into targets of other formats
        // than the title's pipeline names (the pulled form is made for those alone).
        let (mut pulled, mut failed) = (None, false);
        if let Some(form) = form {
            for (i, entry) in stages.iter_mut().enumerate().take(n_stages) {
                if entry.0 != RenderStage::Mesh {
                    continue;
                }
                if p.handle_for(&self.pass_formats) == p.handle
                    && let Some(record) = self.pull_job(form, heaps, &mut entry.1, &entry.2)
                {
                    pulled = Some((form.0, form.1, record));
                } else if !self.arguments_into(p, i, false, &mut entry.1, &mut entry.2) {
                    failed = true;
                }
            }
        }
        if failed {
            self.stage_args = stages;
            return None;
        }
        self.pull_noted(p.writes);
        // Prepare any expanded rectangle vertex buffers before writing into stream.
        let mut expanded_slots: Vec<(u32, Handle, u64, u32)> = Vec::new();
        if let Some((rects, first)) = expand {
            for slot in 0..16u32 {
                if p.vertex_slots & (1 << slot) == 0 {
                    continue;
                }
                let elems: Vec<(u32, u32)> = p
                    .rect_inputs
                    .iter()
                    .filter(|&&(s, _, _)| s == slot)
                    .map(|&(_, off, fmt)| (off, fmt))
                    .collect();
                if elems.is_empty() {
                    continue;
                }
                let Some(v) = self.vertex[slot as usize].filter(|v| v.address != 0 && v.stride > 0) else {
                    continue;
                };
                let stride = v.stride as usize;
                let out_bytes = (rects as usize).saturating_mul(6).saturating_mul(stride);
                if out_bytes == 0 {
                    continue;
                }
                let Some((handle, offset, dst_ptr)) = self.current.rect_room(out_bytes) else {
                    self.stage_args = stages;
                    return None;
                };
                let src_va = v.address + u64::from(first) * u64::from(v.stride);
                self.current.rect_expands.push(RectExpand { src_va, dst_ptr, rects: rects as usize, stride, elements: elems });
                expanded_slots.push((slot, handle, offset, v.stride));
            }
        }
        let s = &mut self.current.stream;
        let rpipe = match pulled {
            Some((q, ..)) => q.render,
            None if rect => p.rect_vertex.unwrap_or(p.handle),
            None => plain.unwrap_or_else(|| p.handle_for(&self.pass_formats)),
        };
        if self.pass_rpipe != Some((rpipe, p.depth)) {
            s.render_pipeline(rpipe, p.depth);
            // `HAYT_MTL4_RT_LANE`: what it traces may still be being built beside the list.
            if p.traces && crate::mac_switches::metal_rt_lane() {
                s.rt_join();
            }
            self.pass_rpipe = Some((rpipe, p.depth));
        }
        let mut r = p.raster;
        if p.grid_plain.is_some() && plain.is_none() {
            // The grid's geometry program culls by the triangle's own facing.
            r.cull = 0;
        }
        let rkey = (r.cull, r.winding, r.fill, r.bias.map(f32::to_bits), r.clip);
        if self.pass_raster != Some(rkey) {
            s.raster(r.cull, r.winding, r.fill, r.bias, r.clip);
            self.pass_raster = Some(rkey);
        }
        if let Some((viewport, scissor)) = region {
            s.viewports(&[viewport]);
            s.scissors(&[scissor]);
            // The next draw gets the title's own again, in this pass too.
            self.pass_vp_dirty = true;
            self.pass_sc_dirty = true;
        } else {
            if self.pass_vp_dirty && !self.viewports.is_empty() {
                s.viewports(&self.viewports);
                self.pass_vp_dirty = false;
            }
            if self.pass_sc_dirty && !self.scissors.is_empty() {
                s.scissors(&self.scissors);
                self.pass_sc_dirty = false;
            }
        }
        if self.pass_blend_dirty {
            s.blend_color(self.blend);
            self.pass_blend_dirty = false;
        }
        if let Some(share) = p.hair_share {
            s.blend_color([share; 4]);
            self.pass_blend_dirty = true;
        }
        if self.pass_sref_dirty {
            s.stencil_ref(self.stencil, self.stencil);
            self.pass_sref_dirty = false;
        }
        let bounds = crate::depth_bounds::of_draw(p.raster.depth_bounds, self.pass_depth, self.depth_bounds);
        if self.pass_bounds != bounds {
            s.depth_bounds(bounds);
            self.pass_bounds = bounds;
        }
        // An input layout's slots: the title's buffers in title memory; a
        // slot left unbound reads zeros, as on D3D12. Skip re-emitting when
        // all needed slots were already emitted in this open pass and did not change.
        let need_vb = p.vertex_slots != 0
            && (expand.is_some() || (self.pass_vb_valid & p.vertex_slots) != p.vertex_slots);
        if need_vb {
            let zeros = crate::metal::pages::zeros().unwrap_or(0);
            let mut fixes = [(0usize, 0u64, 0u64); 16];
            let mut n_fixes = 0usize;
            let mut buffers = [(0u32, 0 as Handle, 0u64, 0u32); 16];
            let mut n_bufs = 0usize;
            for slot in 0..16u32 {
                if p.vertex_slots & (1 << slot) == 0 {
                    continue;
                }
                let k = n_bufs;
                buffers[n_bufs] = if let Some(&(_, handle, offset, stride)) = expanded_slots.iter().find(|&&(es, ..)| es == slot) {
                    (slot, handle, offset, stride)
                } else {
                    let v = self.vertex[slot as usize].filter(|v| v.address != 0);
                    let place = v
                        .inspect(|v| crate::metal::pages::name_holding(v.address, u64::from(v.size)))
                        .and_then(|v| Some((self.translate_cached(v.address, u64::from(v.size))?, v.stride)));
                    match (place, v) {
                        (Some((p, stride)), Some(v)) => {
                            fixes[n_fixes] = (k, v.address, u64::from(v.size));
                            n_fixes += 1;
                            (slot, p.handle, p.offset, stride)
                        }
                        _ => (slot, zeros, 0, 0),
                    }
                };
                n_bufs += 1;
            }
            let s = &mut self.current.stream;
            s.vertex_buffers(&buffers[..n_bufs]);
            // Per buffer k: its handle and offset, operands 2 + 4k and 3 + 4k.
            for &(k, va, len) in &fixes[..n_fixes] {
                s.fix_place(2 + 4 * k, 3 + 4 * k, va, len);
            }
            if expand.is_some() {
                self.pass_vb_valid &= !p.vertex_slots;
            } else {
                self.pass_vb_valid |= p.vertex_slots;
            }
        }
        let s = &mut self.current.stream;
        self.args_word = s.word_len();
        for (stage, args, fixes) in &stages[..n_stages] {
            match pulled {
                Some((_, ring, _)) if *stage == RenderStage::Mesh => {
                    s.args(RenderStage::Vertex, heaps, &ring.gpu.to_le_bytes());
                }
                _ => {
                    s.args(*stage, heaps, args);
                    s.fix_bytes(fixes);
                }
            }
        }
        self.stage_args = stages;
        if crate::ambient_estimate::on()
            && crate::pipeline::ambient_role(self.pipeline as This) & crate::ambient::DRAWS_SKY != 0
            && let Some(Some(sky)) = self.colors.first()
        {
            crate::ambient_estimate::metal_sky_drawn(sky.resource);
        }
        Some((p, pulled.map(|(_, ring, record)| (ring, record))))
    }

    /// ActivateRays normally initializes this buffer before EvaluateRayRequests
    /// adds validity flags to its packed directions. When activation is skipped,
    /// the memory can still contain three-word hits from RaytraceVBuffer.
    /// Start with the same zeroed storage as an unaliased allocation. Setting
    /// bit 31 here would reject every ray before evaluation.
    fn initialize_probe_rays(&mut self, p: &crate::pipeline::metal::MetalPipeline) {
        let Some((shader, _)) = p.stages.first() else { return };
        // CS_ScreenProbes_EvaluateRayRequests, with and without ray binning.
        if !matches!(shader.hash.as_str(), "cb6adcc6da2613ff" | "aff1236477734c5c") {
            return;
        }
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ENABLED.get_or_init(|| std::env::var("HAYT_METAL_INIT_PROBE_RAYS").as_deref() == Ok("1"))
            || crate::ray_skip::parts_at(false) & crate::ray_skip::ACTIVATE == 0
            || crate::pipeline::builder_runs()
        {
            return;
        }

        // Both programs read and write a uint per ray at table 1, byte 416.
        let Some(&Root::Table(table)) = self.roots[1].get(1) else { return };
        let Some(view) = crate::descriptor::view(table + 416) else { return };
        if !matches!(&*view, crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..)) {
            return;
        }
        let Some((va, size)) = crate::descriptor::host::buffer_range(&view) else { return };
        self.clear_probe_directions(va, size);
    }

    fn clear_probe_directions(&mut self, va: u64, size: u64) {
        // One 32-bit direction per lane, 128 lanes per probe.
        if size == 0 || !size.is_multiple_of(128 * 4) || size > 16 * 1024 * 1024 {
            return;
        }
        let Some(place) = self.translate_cached(va, size) else { return };
        if (place.left as u64) < size {
            return;
        }
        let stream = &mut self.current.stream;
        stream.barrier();
        stream.fill(place.handle, place.offset, size, 0);
        stream.fix_place(0, 1, va, size);
        stream.barrier();
        self.current.gpu_writes.push((va as usize, size as usize));
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| tracing::info!(size, "Metal initialized probe ray directions before evaluation"));
    }

    /// Runs `HAYT_AMBIENT=estimate` passes on Metal right after matching
    /// compute dispatches (matching `draw::State::ambient`).
    fn ambient(&mut self, p: &crate::pipeline::metal::MetalPipeline) {
        use crate::descriptor::View;
        use hayt_shader::native::ResourceType;
        if !crate::ambient_estimate::on() {
            return;
        }
        let role = crate::pipeline::ambient_role(self.pipeline as This);
        let estimate = crate::ambient_estimate::roles();
        if role & (crate::ambient::RESOLVES | crate::ambient::ENDS_REFLECTIONS | estimate) == 0 {
            return;
        }
        let Some((shader, _)) = p.stages.first() else { return };
        let Some(translated) = shader.translated() else { return };
        let image = |kind: ResourceType, (slot, offset): (u8, u32)| -> Option<This> {
            translated.used.iter().find(|u| {
                u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(Root::Table(table)) = self.roots[1].get(usize::from(slot)) else {
                return None;
            };
            let pin = crate::descriptor::view(table + u64::from(offset) * 4)?;
            let placed = crate::descriptor::host::placed_texture(&pin);
            let texture = match (placed.as_ref().unwrap_or(&pin), kind) {
                (&View::Unordered(r, ..), ResourceType::Uav) => r,
                (&View::Shader(r, _), ResourceType::Srv) => r,
                _ => 0,
            };
            (texture != 0).then_some(texture as This)
        };
        let s = &mut self.current.stream;
        let k = &mut self.current.keep;
        if role & crate::ambient_estimate::KEEPS != 0 {
            if let Some(radiance) = image(ResourceType::Uav, crate::ambient_estimate::RADIANCE) {
                crate::ambient_estimate::metal_keep(s, k, radiance);
            }
        } else if role & crate::ambient_estimate::LIGHTS_AIR != 0 {
            if let Some(scattered) = image(ResourceType::Uav, crate::ambient_estimate::AIR) {
                crate::ambient_estimate::metal_air(s, k, scattered);
            }
        } else if role & crate::ambient::RESOLVES != 0 {
            if let Some(light) = image(ResourceType::Uav, crate::ambient::LIGHT) {
                let depth = image(ResourceType::Srv, crate::ambient::DEPTH);
                crate::ambient_estimate::metal_raise(s, k, light, depth);
            }
            if let Some(cloth) = image(ResourceType::Uav, crate::ambient::CLOTH) {
                crate::ambient_estimate::metal_hold_cloth(s, k, cloth);
            }
        } else if role & crate::ambient_estimate::MARKS_WATER_REFLECTIONS != 0 {
            if let Some(reflections) = image(ResourceType::Uav, crate::ambient_estimate::REFLECT_FALLBACK) {
                crate::ambient_estimate::mark_water_reflections(reflections);
            }
        } else if role & crate::ambient_estimate::MARKS_ALPHA_REFLECTIONS != 0 {
            if let Some(reflections) = image(ResourceType::Uav, crate::ambient_estimate::REFLECT_FALLBACK) {
                crate::ambient_estimate::mark_alpha_reflections(reflections);
            }
        } else if role & crate::ambient_estimate::HOLDS_FLOAT_REFLECTIONS != 0 {
            if let Some(reflections) = image(ResourceType::Uav, crate::ambient_estimate::REFLECT_FILL) {
                crate::ambient_estimate::metal_hold_float(s, k, reflections);
            }
        } else if role & crate::ambient::ENDS_REFLECTIONS != 0 {
            if let Some(reflections) = image(ResourceType::Uav, crate::ambient::REFLECTIONS) {
                crate::ambient_estimate::metal_hold(s, k, reflections);
            }
        }
    }

    /// Clears or scales the 3D ray-traced alpha-light volume right after
    /// the alpha lighting's spatial filter (`HAYT_ALPHA_LIGHT`, matching `draw::State::alpha_light`).
    fn alpha_light(&mut self, p: &crate::pipeline::metal::MetalPipeline) {
        use crate::descriptor::View;
        use hayt_shader::native::ResourceType;
        if !crate::pipeline::alpha_light(self.pipeline as This) {
            return;
        }
        let Some(mode) = crate::alpha_light::mode() else { return };
        let Some((shader, _)) = p.stages.first() else { return };
        let Some(translated) = shader.translated() else { return };
        let (slot, offset) = crate::alpha_light::VOLUME;
        let used = translated.used.iter().any(|u| {
            u.kind == ResourceType::Uav && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        });
        if !used {
            return;
        }
        let Some(Root::Table(table)) = self.roots[1].get(usize::from(slot)) else { return };
        let Some(pin) = crate::descriptor::view(table + u64::from(offset) * 4) else { return };
        let placed = crate::descriptor::host::placed_texture(&pin);
        let volume = match placed.as_ref().unwrap_or(&pin) {
            &View::Unordered(r, ..) if r != 0 => r as This,
            _ => return,
        };
        let Some(t) = crate::metal::texture::texture(volume) else { return };
        if t.kind != crate::metal::texture::kind::THREE || !format::shader_writable(t.format) {
            return;
        }
        let (op_mode, values) = match mode {
            crate::alpha_light_set::Mode::Clear => (7u64, [0u32; 4]),
            crate::alpha_light_set::Mode::Scale(s) => (10u64, [s.to_bits(), 0, 0, 0]),
        };
        note_clear(t.handle, || {
            format!("the alpha light volume (HAYT_ALPHA_LIGHT), texture {:#x} {}x{}x{} format {}", volume as usize, t.width, t.height, t.depth_or_layers, t.format)
        });
        self.current.stream.clear_uav(
            op_mode,
            t.handle,
            0,
            u64::from(t.width) | (u64::from(t.height) << 32),
            u64::from(t.depth_or_layers.max(1)),
            values,
        );
        self.current.keep.push(t);
    }
}

/// A render-target or depth record's attachment: its texture (or a view in
/// the record's format), level and slice, with the texture and its level's size.
/// The level, first slice (or 3D depth plane) and slice count a render target
/// view (`depth` false) or depth view description names: `words` as
/// [`RtvRecord::key`] gives them (described flag, then the view).
fn view_subresources(words: &[u32; 7], depth: bool, total_slices: u32) -> (u32, u32, u32) {
    let total = total_slices.max(1);
    if words[0] == 0 {
        return (0, 0, total);
    }
    let count = |raw: u32, first: u32| {
        let avail = total.saturating_sub(first).max(1);
        if raw == 0 || raw == u32::MAX { avail } else { raw.min(avail) }
    };
    if depth {
        // D3D12_DEPTH_STENCIL_VIEW_DESC: format, dimension, flags, then
        // 1D and 2D (mip), 1D and 2D arrays (mip, first slice, slices),
        // 2D multisample (nothing), its array (first slice, slices).
        return match words[2] {
            2 | 4 => (words[4], words[5], count(words[6], words[5])),
            5 => (0, 0, 1),
            6 => (0, words[4], count(words[5], words[4])),
            _ => (words[4], 0, 1),
        };
    }
    // D3D12_RENDER_TARGET_VIEW_DESC: format, dimension, then 1D (mip),
    // 2D (mip, plane), 1D and 2D arrays and 3D (mip, first slice or depth
    // plane, slices), 2D multisample (nothing), its array (first slice, slices).
    match words[2] {
        3 | 5 | 8 => (words[3], words[4], count(words[5], words[4])),
        6 => (0, 0, 1),
        7 => (0, words[3], count(words[4], words[3])),
        _ => (words[3], 0, 1),
    }
}

#[cfg(test)]
fn view_level_and_slice(words: &[u32; 7], depth: bool) -> (u32, u32) {
    let (level, slice, _) = view_subresources(words, depth, 1);
    (level, slice)
}

/// Render target and depth views refused for naming a level or slice their
/// texture has not (a pass with one faults the GPU).
static OUT_OF_RANGE_VIEWS: AtomicU64 = AtomicU64::new(0);

fn attachment(r: &RtvRecord, depth: bool) -> Option<(Attachment, Arc<MetalTexture>, (u32, u32), u32, u64)> {
    let t = crate::metal::texture::texture(r.resource)?;
    let (_, words) = r.key();
    let (described, format) = (words[0] != 0, words[1]);
    // Probe level first so 3D depth-plane count uses that mip's depth.
    let (level_probe, _, _) = view_subresources(&words, depth, 1);
    let slices = if t.kind == crate::metal::texture::kind::THREE {
        (t.depth_or_layers >> level_probe).max(1)
    } else {
        t.depth_or_layers.max(1)
    };
    let (level, slice, slice_count) = view_subresources(&words, depth, slices);
    // Metal renders only into textures made to be rendered into.
    if t.usage & 4 == 0 {
        if OUT_OF_RANGE_VIEWS.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(depth, ?words, usage = t.usage, "metal: a target view of a texture not made for rendering");
        }
        return None;
    }
    if level >= t.mips.max(1) || slice >= slices {
        if OUT_OF_RANGE_VIEWS.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(depth, ?words, mips = t.mips, slices, "metal: a target view past its texture");
        }
        return None;
    }
    let view_format = if described && format != 0 && !format::has_depth(t.format) {
        format::target(crate::resource::pc_format(format))
    } else {
        t.format
    };
    let view_format = match t.small_format() {
        Some(small) => crate::metal::wide_small::view_format(small, view_format)?,
        None => view_format,
    };
    let texture = if view_format == t.format {
        t.handle
    } else {
        let view_slices = if t.kind == crate::metal::texture::kind::THREE { 1 } else { t.depth_or_layers.max(1) };
        t.view((view_format, t.kind, 0, t.mips, 0, view_slices, 0))?.handle
    };
    let size = ((t.width >> level).max(1), (t.height >> level).max(1));
    Some((Attachment { texture, level: level as u16, slice: slice as u16, load: 0, store: 0 }, t, size, slice_count, view_format))
}

/// The smaller of two sizes in each dimension, (0, 0) taken as none yet.
fn smallest(a: (u32, u32), b: (u32, u32)) -> (u32, u32) {
    if a == (0, 0) { b } else { (a.0.min(b.0), a.1.min(b.1)) }
}

/// The console's rectangle lists: three corners each, the fourth added by
/// the pipeline's geometry program.
const RECTANGLE_LIST: u32 = 17;
/// The most expanded-vertex scratch one indirect rectangle-list call of several records may take (one record is
/// bounded by its vertex buffers).
const RECT_INDIRECT_SCRATCH: u64 = 64 << 20;

/// `D3D_PRIMITIVE_TOPOLOGY` as `MTLPrimitiveType`. The console's triangle
/// fans, line loops, quads and quad strips are drawn as triangle lists, as
/// the D3D12 path draws them; rectangle lists only through a pipeline with a
/// geometry program ([`Recording::geometry_draw`]).
fn primitive(topology: u32) -> Option<u64> {
    match topology {
        1 => Some(0),
        2 => Some(1),
        3 => Some(2),
        4 | 6 | 18 | 19 | 20 => Some(3),
        5 => Some(4),
        _ => None,
    }
}

fn list_uploads(this: This) -> Vec<Arc<super::Upload>> {
    // SAFETY: called from the list's own methods.
    let list = unsafe { &*this.cast::<List>() };
    list.uploads.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

const MAX_PROMOTED_RECORD_THREADS: u32 = 8;
const RECORD_PROMOTE_THRESHOLD: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecordQosMode {
    Off,
    TieredQos,
    Precedence(i32),
    UserInteractive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExecuteQosTarget {
    QosRel(i32),
    Precedence(i32),
}

fn parse_record_qos(raw: Option<&str>, _under_mast: bool) -> RecordQosMode {
    let Some(trimmed) = raw.map(|v| v.trim().to_ascii_lowercase()) else {
        return RecordQosMode::Off;
    };
    match trimmed.as_str() {
        "1" | "true" | "yes" | "on" | "mid" => RecordQosMode::TieredQos,
        "ui" | "interactive" => RecordQosMode::UserInteractive,
        "" | "0" | "false" | "no" | "off" => RecordQosMode::Off,
        other => match other.parse::<i32>() {
            Ok(n) if (2..=30).contains(&n) => RecordQosMode::Precedence(n),
            _ => RecordQosMode::Off,
        },
    }
}

fn record_qos_mode() -> RecordQosMode {
    static MODE: std::sync::OnceLock<RecordQosMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("HAYT_METAL_RECORD_QOS").ok();
        #[cfg(windows)]
        let under_mast = hayt_core::under_mast();
        #[cfg(not(windows))]
        let under_mast = false;
        let mode = parse_record_qos(raw.as_deref(), under_mast);
        match mode {
            RecordQosMode::TieredQos => tracing::info!(
                "HAYT_METAL_RECORD_QOS: promoting hot threads with tiered USER_INTERACTIVE QoS (record rel=-6, execute rel=-3, submit rel=0; Mach 14/20/31 fallback)"
            ),
            RecordQosMode::Precedence(target) => tracing::info!(
                target,
                "HAYT_METAL_RECORD_QOS: promoting active command-list recording threads to explicit Mach precedence {target}"
            ),
            RecordQosMode::UserInteractive => tracing::info!(
                "HAYT_METAL_RECORD_QOS=ui: promoting active command-list recording threads to USER_INTERACTIVE QoS (rel=0)"
            ),
            RecordQosMode::Off => {}
        }
        mode
    })
}

fn execute_target_for(mode: RecordQosMode) -> Option<ExecuteQosTarget> {
    match mode {
        RecordQosMode::TieredQos => Some(ExecuteQosTarget::QosRel(-3)),
        RecordQosMode::Precedence(target) => Some(ExecuteQosTarget::Precedence((target + 6).min(24))),
        RecordQosMode::Off | RecordQosMode::UserInteractive => None,
    }
}

/// Target promotion for `ExecuteCommandLists` caller threads when
/// `HAYT_METAL_RECORD_QOS` uses tiered mode: strictly above recording threads
/// (`USER_INTERACTIVE` rel `-6` / Mach `14`) and strictly below Metal submit
/// (`USER_INTERACTIVE` rel `0` / Mach `31`).
pub(crate) fn record_qos_execute_target() -> Option<ExecuteQosTarget> {
    execute_target_for(record_qos_mode())
}

fn claim_record_qos_slot(counter: &std::sync::atomic::AtomicU32, max: u32) -> Option<u32> {
    counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            (cur < max).then_some(cur + 1)
        })
        .ok()
}

fn maybe_promote_recording_thread(draws: u64, dispatches: u64) {
    if draws == 0 && dispatches == 0 {
        return;
    }
    thread_local! {
        static RECORD_QOS_SEEN: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    }
    let seen = RECORD_QOS_SEEN.with(std::cell::Cell::get);
    if seen >= RECORD_PROMOTE_THRESHOLD {
        return;
    }
    let next = seen + 1;
    RECORD_QOS_SEEN.with(|c| c.set(next));
    if next < RECORD_PROMOTE_THRESHOLD {
        return;
    }
    let mode = record_qos_mode();
    if mode == RecordQosMode::Off {
        return;
    }
    static PROMOTED_RECORD_THREADS: std::sync::atomic::AtomicU32 =
        std::sync::atomic::AtomicU32::new(0);
    if let Some(slot) = claim_record_qos_slot(&PROMOTED_RECORD_THREADS, MAX_PROMOTED_RECORD_THREADS)
    {
        match mode {
            RecordQosMode::TieredQos => {
                let (ok, qos_err, qos_rc, rt_kr) =
                    crate::metal::bridge::promote_current_thread_qos_rel(-6);
                if ok {
                    tracing::info!(
                        slot,
                        relative = -6,
                        qos_rc,
                        rt_kr,
                        draws,
                        dispatches,
                        "metal: promoted command-list recording thread to USER_INTERACTIVE QoS (rel=-6)"
                    );
                } else {
                    tracing::warn!(
                        slot,
                        relative = -6,
                        qos_err,
                        qos_rc,
                        rt_kr,
                        "metal: failed to promote command-list recording thread QoS"
                    );
                }
            }
            RecordQosMode::Precedence(target) => {
                let (ok, qos_err, prev_importance, rt_kr) =
                    crate::metal::bridge::promote_current_thread_precedence(target);
                if ok {
                    tracing::info!(
                        slot,
                        target,
                        prev_importance,
                        rt_kr,
                        draws,
                        dispatches,
                        "metal: promoted command-list recording thread to Mach precedence {target}"
                    );
                } else {
                    tracing::warn!(
                        slot,
                        target,
                        prev_importance,
                        qos_err,
                        rt_kr,
                        "metal: failed to promote command-list recording thread precedence"
                    );
                }
            }
            RecordQosMode::UserInteractive => {
                let (ok, qos_err, _, _) = crate::metal::bridge::promote_current_thread_qos(false);
                if ok {
                    tracing::info!(
                        slot,
                        draws,
                        dispatches,
                        "metal: promoted command-list recording thread to USER_INTERACTIVE QoS"
                    );
                } else {
                    tracing::warn!(
                        slot,
                        qos_err,
                        "metal: failed to promote command-list recording thread QoS"
                    );
                }
            }
            RecordQosMode::Off => {}
        }
    }
}

extern "system" fn close(this: This) -> crate::object::HRESULT {
    let uploads = list_uploads(this);
    let (done, draws, dispatches, recorded) = with_state(this, |r| {
        let (draws, dispatches) = r.counted;
        r.count();
        r.close_with(uploads);
        r.recorded = crate::anti_lag::closes();
        (r.done.clone(), draws, dispatches, r.recorded)
    });
    // SAFETY: called from the list's own methods; publishes closed segments
    // under the mutex for cross-thread queue submission (`segments()`).
    let list = unsafe { &*this.cast::<List>() };
    list.metal.publish(done);
    list.metal.publish_recorded(recorded);
    maybe_promote_recording_thread(draws, dispatches);
    crate::object::S_OK
}

extern "system" fn reset(this: This, _allocator: This, pipeline: This) -> crate::object::HRESULT {
    // Drop the list's upload references; any segments already submitted retain
    // their own `Arc<Upload>` clones until the GPU finishes running them.
    // SAFETY: called from the list's own methods.
    let list = unsafe { &*this.cast::<List>() };
    let old = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
    list.metal.clear_published();
    with_state(this, |r| {
        let arg_buf = std::mem::take(&mut r.arg_buf);
        let stage_args = std::mem::take(&mut r.stage_args);
        let mut arg_places = std::mem::take(&mut r.arg_places);
        arg_places.clear();
        let changed_slots = std::mem::take(&mut r.changed_slots);
        let mut deferred_slots = std::mem::take(&mut r.deferred_slots);
        deferred_slots.iter_mut().for_each(Vec::clear);
        r.count();
        *r = Recording {
            pipeline: pipeline as usize,
            arg_buf,
            arg_places,
            stage_args,
            changed_slots,
            deferred_slots,
            deferred_seen: [[u32::MAX; 64]; 2],
            ..Default::default()
        };
    });
    if crate::mask_count::on() {
        crate::mask_count::reset(this, pipeline);
    }
    drop(old);
    crate::object::S_OK
}

extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> crate::object::HRESULT {
    reset(this, allocator, pipeline)
}

extern "system" fn set_pipeline(this: This, pipeline: This) {
    with_state(this, |r| r.pipeline = pipeline as usize);
    if crate::mask_count::on() {
        crate::mask_count::pipeline(this, pipeline);
    }
}

extern "system" fn topology(this: This, topology: u32) {
    with_state(this, |r| r.topology = topology);
}

extern "system" fn viewports(this: This, count: u32, viewports: *const D3D12_VIEWPORT) {
    if viewports.is_null() {
        return;
    }
    // SAFETY: the title passes `count` viewports.
    let v = unsafe { std::slice::from_raw_parts(viewports, count.min(16) as usize) };
    with_state(this, |r| {
        r.viewports.clear();
        r.viewports.extend(v.iter().map(|v| [v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth]));
        r.pass_vp_dirty = true;
    });
}

extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
    if rects.is_null() {
        return;
    }
    // SAFETY: the title passes `count` rectangles.
    let v = unsafe { std::slice::from_raw_parts(rects, count.min(16) as usize) };
    with_state(this, |r| {
        r.scissors.clear();
        r.scissors.extend(v.iter().map(|s| {
            let (left, top) = (s.left.max(0) as u32, s.top.max(0) as u32);
            [left, top, (s.right.max(0) as u32).saturating_sub(left), (s.bottom.max(0) as u32).saturating_sub(top)]
        }));
        r.pass_sc_dirty = true;
    });
}

extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    // SAFETY: four floats, or null for ones.
    let f = if factor.is_null() { [1.0; 4] } else { unsafe { *factor } };
    with_state(this, |r| {
        r.blend = f;
        r.pass_blend_dirty = true;
    });
}

extern "system" fn stencil_ref(this: This, reference: u32) {
    with_state(this, |r| {
        r.stencil = reference;
        r.pass_sref_dirty = true;
    });
}

extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
    with_state(this, |r| r.depth_bounds = crate::depth_bounds::range(min, max));
}

extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
    if heaps.is_null() {
        return;
    }
    // SAFETY: the title passes `count` heaps.
    let hs = unsafe { std::slice::from_raw_parts(heaps, count.min(2) as usize) };
    with_state(this, |r| {
        r.flush_deferred_slots();
        r.heaps = [0; 2];
        r.heap_spans = [None; 2];
        r.view_heap_cache = ViewHeapCache::default();
        for &h in hs {
            if h.is_null() {
                continue;
            }
            let heap = crate::descriptor::heap(h);
            let i = usize::from(heap.samplers());
            r.heaps[i] = h as usize;
            r.heap_spans[i] = heap.metal_span();
        }
    });
}

fn set_root(this: This, compute: bool, slot: u32, root: Root) {
    with_state(this, |r| {
        let roots = &mut r.roots[usize::from(compute)];
        if roots.len() <= slot as usize {
            roots.resize(slot as usize + 1, Root::None);
        }
        roots[slot as usize] = root;
    });
}

extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
    set_root(this, true, slot, Root::Table(handle));
}

extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
    set_root(this, false, slot, Root::Table(handle));
}

fn constants(this: This, compute: bool, slot: u32, values: &[u32], offset: u32) {
    with_state(this, |r| {
        let roots = &mut r.roots[usize::from(compute)];
        if roots.len() <= slot as usize {
            roots.resize(slot as usize + 1, Root::None);
        }
        let mut c = match std::mem::take(&mut roots[slot as usize]) {
            Root::Constants(c) => c,
            _ => Vec::new(),
        };
        let end = offset as usize + values.len();
        if c.len() < end {
            c.resize(end, 0);
        }
        c[offset as usize..end].copy_from_slice(values);
        roots[slot as usize] = Root::Constants(c);
    });
}

extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
    constants(this, true, slot, &[value], offset);
}

extern "system" fn graphics_constant(this: This, slot: u32, value: u32, offset: u32) {
    constants(this, false, slot, &[value], offset);
}

extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    if !values.is_null() {
        // SAFETY: the title passes `count` values.
        constants(this, true, slot, unsafe { std::slice::from_raw_parts(values, count as usize) }, offset);
    }
}

extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    if !values.is_null() {
        // SAFETY: the title passes `count` values.
        constants(this, false, slot, unsafe { std::slice::from_raw_parts(values, count as usize) }, offset);
    }
}

extern "system" fn compute_view(this: This, slot: u32, address: u64) {
    set_root(this, true, slot, Root::View(address));
}

extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
    set_root(this, false, slot, Root::View(address));
}

extern "system" fn index_buffer(this: This, view: *const IndexView) {
    // SAFETY: an index view or null.
    let v = (!view.is_null()).then(|| unsafe { view.read_unaligned() });
    with_state(this, |r| r.index = v.map(|v| (v.address, v.size, v.format)));
}

extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    // Translated vertex programs fetch from memory themselves; pipelines
    // with input layouts read these.
    with_state(this, |r| {
        for i in 0..count {
            let slot = (start + i) as usize;
            if slot < r.vertex.len() {
                // SAFETY: the title passes `count` views, or null to unbind.
                let next = (!views.is_null()).then(|| unsafe { views.add(i as usize).read_unaligned() });
                r.vertex[slot] = next;
                r.pass_vb_valid &= !(1u32 << slot);
            }
        }
    });
}

extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let mut colors = Vec::with_capacity(count.min(8) as usize);
    for i in 0..count.min(8) as usize {
        let handle = if handles.is_null() {
            0
        } else if one_range != 0 {
            // SAFETY: the first handle; the others follow at the RTV step.
            unsafe { *handles + i as u64 * 128 }
        } else {
            // SAFETY: the title passes `count` handles.
            unsafe { *handles.add(i) }
        };
        colors.push(crate::descriptor::rtv_record(handle));
    }
    // SAFETY: a depth handle or null.
    let depth = (!depth.is_null()).then(|| crate::descriptor::dsv_record(unsafe { *depth })).flatten();
    with_state(this, |r| {
        r.colors = colors;
        r.depth = depth;
        r.pass_kept = false;
    });
}

impl Recording {
    /// `HAYT_CONSERVATIVE_GRID`: the pipeline without the geometry program, for a draw that goes without it:
    /// one that is not a triangle list, or one in a pass without the layers the program writes.
    fn grid_plain(&self, p: &crate::pipeline::metal::MetalPipeline) -> Option<Handle> {
        p.grid_plain.as_ref().and_then(|plain| {
            let layers = crate::pipeline::metal::grid_layers();
            let layered = layers == 1 || self.targetless() && Self::no_target_layers(self.no_target_size()) == layers;
            if !layered {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        targets = !self.targetless(),
                        size = ?self.no_target_size(),
                        "HAYT_CONSERVATIVE_GRID: a grid in a pass without layers; drawn as before"
                    );
                });
            }
            (primitive(self.topology) != Some(3) || !layered).then_some(plain.handle)
        })
    }

    /// `HAYT_METAL_RECT_VERTEX=1`: whether a non-indexed rectangle-list draw
    /// may use the bound pipeline's vertex-completed rectangle variant.
    fn rectangles_by_vertices(&self) -> bool {
        self.topology == RECTANGLE_LIST
            && crate::mac_switches::rect_vertex()
            && crate::pipeline::metal_pipeline(self.pipeline as This)
                .is_some_and(|p| p.rect_vertex.is_some())
    }

    /// Whether the draw goes through the pipeline's geometry program (its
    /// sizes), the input being triangles: a rectangle list, or a triangle
    /// list for a pipeline that has one. `None` for other draws; a
    /// rectangle list without a geometry program is dropped (counted).
    fn geometry_draw(&self) -> Result<Option<crate::metal::stream::GeometrySizes>, ()> {
        let p = crate::pipeline::metal_pipeline(self.pipeline as This);
        let sizes = p.filter(|p| self.grid_plain(p).is_none()).and_then(|p| p.geometry);
        match (self.topology, sizes) {
            (RECTANGLE_LIST, None) => Err(()),
            (RECTANGLE_LIST, Some(s)) => Ok(Some(s)),
            (t, Some(s)) if primitive(t) == Some(3) => Ok(Some(s)),
            _ => Ok(None),
        }
    }
}

extern "system" fn draw(this: This, vertices: u32, instances: u32, first: u32, first_instance: u32) {
    super::count_masked(this);
    with(this, |r| {
        r.counted.0 += 1;
        if r.topology == RECTANGLE_LIST
            && crate::pipeline::metal_pipeline(r.pipeline as This).is_some_and(|p| !p.rect_inputs.is_empty())
        {
            let rects = vertices / 3;
            if rects > 0 && instances > 0 && r.bind_draw_rects(Some((rects, first)), false).is_some() {
                r.current.stream.draw(3, 0, rects * 6, instances, first_instance);
            }
            return;
        }
        let Ok(geometry) = r.geometry_draw() else {
            return;
        };
        let Some(kind) = primitive(r.topology).or(geometry.map(|_| 3)) else {
            return;
        };
        let quad = r.topology == 5 && geometry.is_none() && (vertices, instances, first, first_instance) == (4, 1, 0, 0);
        r.rect_draw = geometry.is_some() && first.is_multiple_of(3) && r.rectangles_by_vertices();
        let bound = r.bind_draw_rects(None, quad);
        if std::mem::take(&mut r.rect_draw) {
            if bound.is_some() && vertices >= 3 && instances > 0 {
                r.current
                    .stream
                    .draw(3, first / 3 * 6, vertices / 3 * 6, instances, first_instance);
            }
            return;
        }
        if let Some(p) = bound {
            match geometry {
                Some(sizes) => r.current.stream.draw_geometry(sizes, None, vertices, instances, first, 0, first_instance),
                None => {
                    let emit = |s: &mut crate::metal::Stream| s.draw(kind, first, vertices, instances, first_instance);
                    if !r.capture_wire(p, &emit) {
                        emit(&mut r.current.stream);
                    }
                }
            }
        }
    });
}

extern "system" fn draw_indexed(this: This, indices: u32, instances: u32, first: u32, base: i32, first_instance: u32) {
    super::count_masked(this);
    with(this, |r| {
        r.counted.0 += 1;
        let Ok(geometry) = r.geometry_draw() else {
            return;
        };
        let Some(kind) = primitive(r.topology).or(geometry.map(|_| 3)) else {
            return;
        };
        let Some((address, size, format)) = r.index else { return };
        crate::metal::pages::name_holding(address, u64::from(size));
        // R16_UINT (57) or R32_UINT (42).
        let wide = format == 42;
        let Some(place) = r.translate_cached(address, u64::from(size)) else { return };
        if let Some(p) = r.bind_draw() {
            match geometry {
                // The converter's emulation reads the indices from their
                // start, at the first index.
                Some(sizes) => {
                    let indices_at = crate::metal::stream::GeometryIndices { wide, address: place.gpu };
                    r.current.stream.draw_geometry(sizes, Some(indices_at), indices, instances, first, base, first_instance);
                    r.current.stream.fix_gpu(1, address, u64::from(size));
                }
                None => {
                    let skip = u64::from(first) * if wide { 4 } else { 2 };
                    let offset = place.offset + skip;
                    let emit = |s: &mut crate::metal::Stream| {
                        s.draw_indexed(kind, indices, wide, (place.handle, offset), instances, base, first_instance);
                        s.fix_place(3, 4, address + skip, u64::from(size).saturating_sub(skip).max(1));
                    };
                    if !r.capture_wire(p, &emit) {
                        emit(&mut r.current.stream);
                    }
                }
            }
        }
    });
}

extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
    super::count_masked(this);
    with(this, |r| {
        r.counted.0 += 1;
        let groups = (y == 1 && z == 1 && x <= 65_535).then_some(pull::Groups::Direct(x));
        if let Some((p, pulled)) = r.bind_draw_with(None, groups, false).filter(|(p, _)| p.mesh) {
            if let Some((ring, record)) = pulled {
                r.pulled_draw(ring, record);
                return;
            }
            let emit = |s: &mut crate::metal::Stream| s.draw_mesh([x, y, z], p.threads);
            if !r.capture_wire(p, &emit) {
                emit(&mut r.current.stream);
                if y == 1 && z == 1 {
                    r.merge_draw(p, crate::mesh_run::Groups::Direct(x));
                }
            }
        }
    });
}

extern "system" fn dispatch_mesh_x(this: This, x: u32, _flags: u64, _indirect: u64, _payload: u64) {
    dispatch_mesh(this, x, 1, 1);
}

/// Whether a dispatch with title pipeline `pipeline` is held back, as the
/// D3D12 path holds it (`State::execute_indirect`, `State::dispatch`): the
/// acceleration-structure builder's in a frame it does not run whole
/// (`crate::pipeline::held_back`; partial runs leave garbage bounds in title
/// memory), and ray passes with nothing to trace.
fn held_back(pipeline: This) -> bool {
    crate::pipeline::held_back(pipeline) || crate::pipeline::ray_pass_left_out(pipeline, false)
}

/// Whether the command buffer is committed before the indirect dispatch of
/// `pipeline`, and whether the encoding thread then waits for the GPU: `HAYT_DRAIN_BEFORE=<hash
/// prefixes>[:cut]`. The group count of such a dispatch is filled in by GPU passes recorded just before it; in
/// the same command buffer the dispatch ran with a stale count (measured on the meshlet cull `4fb41636`, whose
/// draws then got no geometry in random frames: distant trees and buildings popping in a still view). Fences,
/// events and a tracked argument buffer did not help there; ending the command buffer and waiting does.
fn drain_before(pipeline: This) -> Option<bool> {
    static RULE: std::sync::OnceLock<(Vec<String>, bool)> = std::sync::OnceLock::new();
    let (hashes, wait) = RULE.get_or_init(|| {
        let v = std::env::var("HAYT_DRAIN_BEFORE").unwrap_or_default();
        let (list, mode) = v.split_once(':').unwrap_or((v.as_str(), ""));
        let hashes: Vec<String> = list.split(',').map(|h| h.trim().to_owned()).filter(|h| !h.is_empty()).collect();
        if !hashes.is_empty() {
            tracing::info!(programs = ?hashes, wait = mode != "cut", "HAYT_DRAIN_BEFORE: the command buffer is committed before these programs' indirect dispatches");
        }
        (hashes, mode != "cut")
    });
    if hashes.is_empty() {
        return None;
    }
    crate::pipeline::has_shader(pipeline, hashes).then_some(*wait)
}

/// `HAYT_METAL_VIEW_BYTES=<hash>:<root parameter>:<byte offset>` (a diagnostic, off unless set): at every 128th
/// bind of compute or draw program `hash`, the bytes in title memory of the buffer view at that place of its
/// descriptor table are counted by value and the six most seen are logged, as the GPU's work up to the frame
/// before left them. For comparing what a program writes between two runs (a walk and a query, say). The table's
/// root parameter and the view's byte offset for `hash`, when this bind is one that logs.
fn view_bytes_of(hash: &str) -> Option<(u8, u64)> {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let state = STATE.load(std::sync::atomic::Ordering::Relaxed);
    if state == 1 {
        return None;
    }
    static ASKED: std::sync::OnceLock<Option<(String, u8, u64)>> = std::sync::OnceLock::new();
    static BINDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.get_or_init(|| {
        let v = std::env::var("HAYT_METAL_VIEW_BYTES").ok()?;
        let mut parts = v.trim().split(':');
        let hash = parts.next()?.to_owned();
        let slot = parts.next()?.parse().ok()?;
        let offset = parts.next()?;
        let offset = match offset.strip_prefix("0x") {
            Some(hex) => u64::from_str_radix(hex, 16).ok()?,
            None => offset.parse().ok()?,
        };
        tracing::info!("HAYT_METAL_VIEW_BYTES: program {hash}, root parameter {slot}, byte offset {offset:#x}");
        Some((hash, slot, offset))
    });
    if state == 0 {
        STATE.store(if asked.is_some() { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    }
    let (asked, slot, offset) = asked.as_ref()?;
    (asked == hash && BINDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 128 == 127).then_some((*slot, *offset))
}

/// `HAYT_METAL_RT=only`: drop a compute dispatch that walks the console's structures
/// when it took neither a table-bound structure view nor a bindless heap ray query.
#[inline]
fn drop_unreplaced_walk(
    compute: bool,
    rt_only: bool,
    walks: bool,
    has_table_structure: bool,
    heap_ray_queries: bool,
) -> bool {
    compute && rt_only && walks && !heap_ray_queries && !has_table_structure
}

/// [`crate::shader_replace::walks`], kept by hash.
fn walks_cached(hash: &str) -> bool {
    static KNOWN: std::sync::Mutex<Option<std::collections::HashMap<String, bool>>> = std::sync::Mutex::new(None);
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    let known = known.get_or_insert_with(Default::default);
    if let Some(&w) = known.get(hash) {
        return w;
    }
    let w = crate::shader_replace::walks(hash);
    known.insert(hash.to_owned(), w);
    w
}

/// `HAYT_METAL_RT=only`: the GPU writes `len` bytes of title memory at `va` on list `list` (an answer
/// to the title's ask for a compacted size): told to the watch when the segment has run, as a copy's.
pub(crate) fn title_written(list: This, va: u64, len: usize) {
    if !list.is_null() {
        with(list, |r| r.current.gpu_writes.push((va as usize, len)));
    }
}

// The upscales the FidelityFX stand-in records (`HAYT_FIDELITYFX_METALFX`).
/// `HAYT_METAL_RT`: `f` records Metal structure builds into list `list`'s stream where the
/// title's call stands in it (after the commands recorded so far, outside any render pass),
/// and returns what the commands name, kept until the segment has run. Title memory `f`
/// places through `memory::translate` is pinned by the segment. False without a list.
/// Queues ray-structure build/rehydrate work on `list` so consecutive calls
/// of the same kind coalesce into a single batch (`HAYT_METAL_RT_COALESCE_CALLS=1`).
pub(crate) fn enqueue_rt(list: This, jobs: Vec<crate::rt::Job>, rehydrate: bool, asks: Vec<(u64, u64)>) -> bool {
    if list.is_null() {
        return false;
    }
    with_raw(list, |r| {
        if r.pending_rt.mode_differs(rehydrate) {
            r.flush_pending_rt();
        }
        r.pending_rt.push(jobs, rehydrate, asks);
    });
    true
}

/// Flushes any coalesced ray-structure batch pending on `list`.
pub(crate) fn flush_rt(list: This) {
    if list.is_null() {
        return;
    }
    with_state(list, |r| r.flush_pending_rt_collecting());
}

pub(crate) fn structures(list: This, f: impl FnOnce(&mut Stream) -> Vec<crate::metal::rt::Kept>) -> bool {
    if list.is_null() {
        return false;
    }
    with(list, |r| {
        r.end_pass();
        r.current.stream.barrier();
        r.current.stream.lanes = crate::metal::rt::lanes();
        if crate::metal::rt::wide() {
            r.current.stream.wide_open();
            r.current.stream.barrier();
        }
        let kept = f(&mut r.current.stream);
        r.current.stream.lane_close();
        r.current.stream.barrier();
        r.current.structures.extend(kept);
    });
    true
}

pub(crate) fn spatial_upscale(list: This, src: This, dst: This, input: [u32; 2], output: [u32; 2]) -> bool {
    if list.is_null() || !crate::resource::is_resource(src) || !crate::resource::is_resource(dst) {
        return false;
    }
    let (Some(source), Some(target)) = (crate::metal::texture::texture(src), crate::metal::texture::texture(dst)) else { return false };
    if source.handle == target.handle || input.contains(&0) || output.contains(&0)
        || input[0] > source.width || input[1] > source.height
        || output[0] > target.width || output[1] > target.height
        || source.kind != crate::metal::texture::kind::TWO || target.kind != crate::metal::texture::kind::TWO || target.usage & 2 == 0
    {
        return false;
    }
    with(list, |r| {
        r.flush_clears_for(src);
        r.flush_clears_for(dst);
        r.end_pass();
        r.invalidate_live_writes(source.handle, None);
        r.invalidate_live_writes(target.handle, None);
        r.invalidate_discarded(target.handle);
        r.fresh(&source);
        r.current.stream.barrier();
        r.current.stream.spatial_upscale(source.handle, target.handle, input, output);
        r.current.stream.barrier();
        target.gpu_wrote();
        r.current.writes(&target);
        r.current.keep.extend([source, target]);
        r.note_texback(dst);
    });
    true
}

pub(crate) fn temporal_upscale(list: This, desc: &crate::external::TemporalUpscale) -> bool {
    if list.is_null() || !crate::resource::is_resource(desc.color) || !crate::resource::is_resource(desc.output) {
        return false;
    }
    let (Some(color), Some(target)) = (crate::metal::texture::texture(desc.color), crate::metal::texture::texture(desc.output)) else { return false };
    if color.handle == target.handle
        || desc.input_size.contains(&0)
        || desc.output_size.contains(&0)
        || desc.input_size[0] > color.width
        || desc.input_size[1] > color.height
        || desc.output_size[0] > target.width
        || desc.output_size[1] > target.height
        || color.kind != crate::metal::texture::kind::TWO
        || target.kind != crate::metal::texture::kind::TWO
        || target.usage & 2 == 0
    {
        return false;
    }
    let opt_tex = |p: This| (!p.is_null() && crate::resource::is_resource(p)).then(|| crate::metal::texture::texture(p)).flatten();
    let depth = opt_tex(desc.depth);
    let motion = opt_tex(desc.motion);
    let exposure = opt_tex(desc.exposure);
    let reactive = opt_tex(desc.reactive);
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| {
        tracing::info!(
            input = ?desc.input_size,
            output = ?desc.output_size,
            max_render = ?desc.max_render,
            color_fmt = color.format,
            dst_fmt = target.format,
            depth_fmt = depth.as_ref().map(|t| t.format),
            motion_fmt = motion.as_ref().map(|t| t.format),
            exposure_fmt = exposure.as_ref().map(|t| t.format),
            reactive_fmt = reactive.as_ref().map(|t| t.format),
            mv_scale = ?desc.mv_scale,
            pre_exposure = desc.pre_exposure,
            sharpness = desc.sharpness,
            near_plane = desc.near_plane,
            far_plane = desc.far_plane,
            fov_deg = desc.fov_deg,
            delta_time = desc.delta_time,
            flags = format_args!("{:#x}", desc.flags),
            "MetalFX upscaling first dispatch"
        );
    });
    with(list, |r| {
        r.flush_clears_for(desc.color);
        if depth.is_some() { r.flush_clears_for(desc.depth); }
        if motion.is_some() { r.flush_clears_for(desc.motion); }
        if exposure.is_some() { r.flush_clears_for(desc.exposure); }
        if reactive.is_some() { r.flush_clears_for(desc.reactive); }
        r.flush_clears_for(desc.output);
        r.end_pass();
        r.invalidate_live_writes(color.handle, None);
        if let Some(ref d) = depth { r.invalidate_live_writes(d.handle, None); }
        if let Some(ref m) = motion { r.invalidate_live_writes(m.handle, None); }
        if let Some(ref e) = exposure { r.invalidate_live_writes(e.handle, None); }
        if let Some(ref rx) = reactive { r.invalidate_live_writes(rx.handle, None); }
        r.invalidate_live_writes(target.handle, None);
        r.invalidate_discarded(target.handle);
        r.fresh(&color);
        if let Some(ref d) = depth {
            r.fresh(d);
            r.use_depth_twin(d, crate::metal::texture::DEPTH, false);
        }
        if let Some(ref m) = motion { r.fresh(m); }
        if let Some(ref e) = exposure { r.fresh(e); }
        if let Some(ref rx) = reactive { r.fresh(rx); }
        r.current.stream.barrier();
        r.current.stream.temporal_upscale(
            color.handle,
            depth.as_ref().map_or(0, |t| t.handle),
            motion.as_ref().map_or(0, |t| t.handle),
            exposure.as_ref().map_or(0, |t| t.handle),
            reactive.as_ref().map_or(0, |t| t.handle),
            target.handle,
            desc.input_size,
            desc.output_size,
            desc.max_render,
            desc.jitter,
            desc.mv_scale,
            desc.pre_exposure,
            desc.sharpness,
            [desc.near_plane, desc.far_plane, desc.fov_deg, desc.delta_time],
            desc.flags,
        );
        r.current.stream.barrier();
        // `HAYT_WIRE_OVERLAY`: the frame's wire coverage goes over the output right after this upscale,
        // in submission order (`metal::queue`), so before any pass recorded after it in this list.
        let wire_resolve = crate::metal::wire_overlay::on()
            && depth.as_ref().is_some_and(|d| d.usage & 1 != 0 && d.resource_id != 0)
            && target.usage & 3 == 3;
        if wire_resolve && let Some(ref d) = depth {
            let number = crate::metal::wire_overlay::upscaled(desc.jitter);
            r.current.wire_resolve = Some(crate::metal::wire_overlay::Target {
                dst: target.handle,
                depth_resource_id: d.resource_id,
                input: desc.input_size,
                output: desc.output_size,
                jitter: desc.jitter,
                number,
                reversed: desc.flags & 0x8 != 0,
                near: desc.near_plane,
            });
        }
        target.gpu_wrote();
        r.current.writes(&target);
        r.current.keep.push(color);
        if let Some(d) = depth { r.current.keep.push(d); }
        if let Some(m) = motion { r.current.keep.push(m); }
        if let Some(e) = exposure { r.current.keep.push(e); }
        if let Some(rx) = reactive { r.current.keep.push(rx); }
        r.current.keep.push(target);
        r.note_texback(desc.output);
        if wire_resolve {
            r.close_with(Vec::new());
        }
    });
    crate::frame_budget::temporal(desc.input_size, desc.output_size);
    true
}

fn dispatch_with(this: This, asked: [u32; 3], flags: u32) {
    with(this, |r| {
        if held_back(r.pipeline as This) {
            return;
        }
        let (mut form, mut groups, mut threads) = (None, asked, [0; 3]);
        // Flag 0x20: counted in threads, not groups (as `draw::State::dispatch_x`).
        if flags & 0x20 != 0 {
            match crate::pipeline::metal_counted(r.pipeline as This) {
                crate::pipeline::MetalCounted::Groups => {}
                crate::pipeline::MetalCounted::Form(p, group) => {
                    form = Some(p);
                    threads = asked;
                    groups = std::array::from_fn(|i| asked[i].div_ceil(group[i]));
                }
                crate::pipeline::MetalCounted::Missing(why) => {
                    crate::pipeline::stop_builder(why);
                    return;
                }
            }
        }
        // A dispatch of no groups runs nothing: it ends no pass and takes no encoder.
        if groups.contains(&0) {
            return;
        }
        let Some(p) = crate::metal::metal()
            .and(form.or_else(|| crate::pipeline::metal_pipeline(r.pipeline as This)))
            .filter(|p| p.compute)
        else {
            return;
        };
        if let Some(group) = AFTER_GROUP.with(|g| g.take()) {
            after_group_census(p, group);
        }
        r.note_hair_rows(p);
        r.flush_pending_clears("dispatch_with");
        r.end_pass();
        r.sun_mask_ends(p);
        r.thread_counts = threads;
        r.pending_twin_uses.clear();
        let heaps = r.heap_handles();
        let mut args = std::mem::take(&mut r.arg_buf);
        let mut arg_fixes = std::mem::take(&mut r.arg_fixes);
        let ok = r.arguments_into(p, 0, true, &mut args, &mut arg_fixes);
        r.thread_counts = [0; 3];
        if !ok {
            r.arg_buf = args;
            r.arg_fixes = arg_fixes;
            return;
        }
        // The structure builder DLL's copy/init kernel: copies 16-byte chunks
        // from `src` (words[16..18]) to `dst` (words[18..20]) and resets the root AABB only
        // when `flag` (words[21]) != 0. When `src == dst && flag == 0` it is a pure self-copy
        // no-op that otherwise burns ~13 ms/frame running the page-table loop.
        if p.stages.len() == 1
            && p.stages[0].0.hash == "c42a31951201f9a0"
            && arg_fixes.is_empty()
            && args.len() >= 88
        {
            let w = |i: usize| u32::from_le_bytes(args[i * 4..i * 4 + 4].try_into().unwrap());
            let src_lo = w(16);
            let src_hi = w(17) & 0xffff;
            let dst_lo = w(18);
            let dst_hi = w(19) & 0xffff;
            let flag = w(21);
            if src_lo == dst_lo && src_hi == dst_hi && flag == 0 {
                r.arg_buf = args;
                r.arg_fixes = arg_fixes;
                return;
            }
        }
        r.apply_pending_twin_uses();
        r.refresh_heap_structures(p);
        r.initialize_probe_rays(p);
        if p.alias_before {
            r.current.stream.barrier_alias();
        }
        // A barrier held at the end of the stream that is about memory this dispatch cannot reach stays behind
        // it: the dispatch need not wait for the ones before it.
        // (`barrier_reach`.) One nothing depends on is dropped. What this dispatch may touch is kept for the
        // barriers after it.
        let reach = barrier_reach();
        let known = reach && r.dispatch_reach(p);
        let held = if reach && r.current.stream.holds_barrier() { r.barrier_before_dispatch(known) } else { None };
        let beside = if crate::metal::rt::wide() {
            p.stages.first().and_then(|s| crate::metal::rt::beside_program(&s.0.hash))
        } else {
            None
        };
        match beside {
            Some(crate::metal::rt::Beside::With) => r.current.stream.wide_open(),
            Some(crate::metal::rt::Beside::Ahead) => r.current.stream.next_ahead(),
            None => {}
        }
        r.current.stream.dispatch(p.handle, p.threads, heaps, &args, groups);
        r.current.stream.fix_bytes(&arg_fixes);
        if beside == Some(crate::metal::rt::Beside::With) {
            r.current.stream.lane_close();
        }
        if reach {
            if known {
                r.current.stream.run_touch(&r.reach_reads, &r.reach_writes);
            } else {
                r.current.stream.run_poison();
            }
        }
        if let Some(flags) = held {
            r.current.stream.barrier_held(flags);
        }
        if p.barrier_after {
            r.current.stream.barrier();
        }
        r.arg_buf = args;
        r.arg_fixes = arg_fixes;
        r.ambient(p);
        r.alpha_light(p);
        r.sun_mask_written(p);
    });
}

extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
    with_state(this, |r| r.counted.1 += 1);
    dispatch_with(this, [x, y, z], 0);
}

extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    with_state(this, |r| r.counted.1 += 1);
    dispatch_with(this, [x, y, z], flags);
}

extern "system" fn barrier(this: This, count: u32, barriers: *const super::Barrier) -> u32 {
    let mut syncs: Vec<(Arc<MetalTexture>, bool)> = Vec::new();
    let mut touched: Vec<This> = Vec::new();
    let mut global_barrier = count == 0 || barriers.is_null();
    // Why it is global, for the log: 1 none given, 2 aliasing, 4 no resource, 8 a depth twin.
    let mut global_why = u8::from(global_barrier);
    let mut need_barrier = global_barrier;
    if count > 0 && !barriers.is_null() {
        const BEGIN_ONLY: u32 = 1;
        const UAV: u32 = 0x8;
        // Pure texture read-only states (excluding COMMON=0, buffer-only states
        // VERTEX/INDEX/STREAM_OUT/INDIRECT_ARGUMENT, write states, and raytracing AS).
        const TEXTURE_READ_ONLY: u32 = 0x20 | 0x40 | 0x80 | 0x800 | 0x2000;
        let pure_tex_read = |s: u32| s != 0 && (s & !TEXTURE_READ_ONLY) == 0;
        // SAFETY: the title passes `count` barriers.
        let list = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        for b in list {
            if b.flags & BEGIN_ONLY != 0 {
                continue;
            }
            if b.kind != 0 {
                // Aliasing (1) or UAV (2) barrier.
                need_barrier = true;
                if b.kind == 1 || b.first.is_null() {
                    global_why |= if b.kind == 1 { 2 } else { 4 };
                    global_barrier = true;
                } else {
                    touched.push(b.first);
                }
                continue;
            }
            let before = ((b.second >> 32) as u32) & 0x01ff_ffff;
            let after = (b.last as u32) & 0x01ff_ffff;
            if pure_tex_read(before) && pure_tex_read(after) {
                continue;
            }
            need_barrier = true;
            if b.first.is_null() {
                global_why |= 4;
                global_barrier = true;
                continue;
            }
            touched.push(b.first);
            let before_uav = before & UAV != 0;
            let after_uav = after & UAV != 0;
            if before_uav != after_uav
                && let Some(t) = crate::metal::texture::texture(b.first)
                && format::has_depth(t.format)
                && t.depth_twin().is_some()
            {
                let to_depth = before_uav && !after_uav;
                static LOG_TWIN: AtomicU64 = AtomicU64::new(0);
                if LOG_TWIN.fetch_add(1, Ordering::Relaxed) < 12 {
                    tracing::warn!(
                        to_depth,
                        before = format_args!("{before:#x}"),
                        after = format_args!("{after:#x}"),
                        console = t.console_format,
                        fmt = t.format,
                        w = t.width,
                        h = t.height,
                        "metal: depth twin sync"
                    );
                }
                syncs.push((t, to_depth));
                global_why |= 8;
                global_barrier = true;
            }
        }
    }
    if !need_barrier && syncs.is_empty() {
        return 0;
    }
    const WHY: [&str; 9] = [
        "barrier",
        "barrier: none given",
        "barrier: aliasing",
        "barrier: none given, aliasing",
        "barrier: no resource",
        "barrier: none given, no resource",
        "barrier: aliasing, no resource",
        "barrier: none given, aliasing, no resource",
        "barrier: depth twin",
    ];
    barrier_apply(
        this,
        global_barrier.then_some(WHY[usize::from(global_why.min(8))]),
        need_barrier,
        None,
        false,
        &touched,
        &[],
        syncs,
        false,
        false,
    );
    0
}

/// What a barrier does to the recording: `global` (and why, for the log) when it may be about anything, else
/// about the resources `touched`. `ends_pass`: the open pass ends whatever its targets are. `clears_wait`: a
/// clear waiting for the next pass on one of `touched` goes on waiting.
#[allow(clippy::too_many_arguments)]
fn barrier_apply(
    this: This,
    global: Option<&'static str>,
    need_barrier: bool,
    scope: Option<u64>,
    hold: bool,
    touched: &[This],
    tex_events: &[TexBarrierEvent],
    syncs: Vec<(Arc<MetalTexture>, bool)>,
    ends_pass: bool,
    clears_wait: bool,
) {
    with_state(this, |r| {
        if let Some(why) = global {
            r.flush_pending_clears(why);
            r.end_pass();
            r.invalidate_all_live_writes();
            r.discarded_subres.clear();
        } else {
            let ends = ends_pass
                || (r.pass.is_some()
                    && touched.iter().any(|&res| {
                        let direct = r.colors.iter().flatten().any(|c| c.resource == res)
                            || r.depth.is_some_and(|d| d.resource == res);
                        if direct {
                            return true;
                        }
                        let Some(th) = crate::metal::texture::texture(res).map(|t| t.handle) else {
                            return false;
                        };
                        r.colors
                            .iter()
                            .flatten()
                            .any(|c| crate::metal::texture::texture(c.resource).is_some_and(|t| t.handle == th))
                            || r.depth.is_some_and(|d| {
                                crate::metal::texture::texture(d.resource).is_some_and(|t| t.handle == th)
                            })
                    }));
            if !clears_wait {
                for &res in touched {
                    r.flush_clears_for(res);
                }
            }
            if ends {
                r.end_pass();
            }
            if tex_events.is_empty() {
                for &res in touched {
                    if let Some(t) = crate::metal::texture::texture(res) {
                        r.invalidate_live_writes(t.handle, None);
                        r.invalidate_discarded(t.handle);
                    }
                }
            } else {
                for ev in tex_events {
                    let Some(t) = crate::metal::texture::texture(ev.resource) else { continue };
                    let decoded = decode_barrier_subresources(
                        &t,
                        ev.index_or_first_mip,
                        ev.num_mips,
                        ev.first_slice,
                        ev.num_slices,
                        ev.first_plane,
                        ev.num_planes,
                    );
                    if ev.is_discard {
                        if let Some(range) = decoded {
                            r.kill_live_writes(t.handle, range, true, Some(&t));
                        }
                    } else if !ev.is_only_target_write {
                        r.invalidate_live_writes(t.handle, decoded);
                        if ev.writes_or_common {
                            r.invalidate_discarded(t.handle);
                        }
                    }
                }
            }
        }
        if need_barrier {
            if let (Some(flags), true) = (scope, hold) {
                // Held: a dispatch that conflicts with nothing recorded before it goes ahead of it
                // (`barrier_reach`).
                r.current.stream.barrier_held(flags);
            } else if let Some(flags) = scope {
                r.current.stream.barrier_scoped(flags);
            } else {
                r.current.stream.barrier();
            }
        }
        for (t, to_depth) in syncs {
            let side = if to_depth { crate::metal::texture::DEPTH } else { crate::metal::texture::TWIN };
            r.use_depth_twin(&t, side, !to_depth);
        }
    });
}

/// `HAYT_METAL_BARRIER_GROUPS=1`: the title's barrier groups are read for the textures they name. Off unless
/// set: a group call is then a barrier about everything, as before.
///
/// The records' layout: the title
/// records its orderings as groups only, PC `D3D12_BARRIER_GROUP`s of buffer and texture barriers. A D3D12 host
/// would take them as they are; here they only say what a barrier is about. As a barrier about everything, each ran
/// every waiting clear as a pass of its own. Each frame the title clears its back buffer, states a barrier on
/// it (to a shader's read and back, in one call) and draws the frame into it with one quad: the clear was a
/// pass that stored the target for the next to load. In the menus and on the loading screens the back buffer
/// is 3840x2160, in the game 1280x720.
fn barrier_groups_read() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("HAYT_METAL_BARRIER_GROUPS") || barrier_groups_filter())
}

/// `HAYT_METAL_BARRIER_FILTER=1`: skip enhanced barrier groups whose every record is a pure no-op
/// on Metal (SYNC_NONE layout-only transitions, SYNC_SPLIT begin-half, or strictly read-to-read).
/// Off unless set; implies reading barrier groups.
fn barrier_groups_filter() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("HAYT_METAL_BARRIER_FILTER") || barrier_groups_scoped();
        if on {
            tracing::info!("HAYT_METAL_BARRIER_FILTER=1: skipping read-to-read and no-sync D3D12 barrier groups");
        }
        on
    })
}

/// `HAYT_METAL_SCOPED_BARRIERS=1`: pass stage and visibility scope from D3D12 enhanced barriers
/// to Metal 4 command encoders so compute dispatches do not stall on render/blit-only transitions
/// and write-after-read barriers omit device cache flushes. Off unless set.
fn barrier_groups_scoped() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("HAYT_METAL_SCOPED_BARRIERS");
        if on {
            tracing::info!("HAYT_METAL_SCOPED_BARRIERS=1: stage- and visibility-scoped Metal 4 barriers enabled");
        }
        on
    })
}

/// Pure read-only `D3D12_BARRIER_ACCESS` bits (excluding `COMMON` = 0 and all write/NO_ACCESS bits):
/// VERTEX_BUFFER (0x1), CONSTANT_BUFFER (0x2), INDEX_BUFFER (0x4), DEPTH_STENCIL_READ (0x40),
/// SHADER_RESOURCE (0x80), INDIRECT_ARGUMENT/PREDICATION (0x200), COPY_SOURCE (0x800),
/// RESOLVE_SOURCE (0x2000), RAYTRACING_ACCELERATION_STRUCTURE_READ (0x4000),
/// SHADING_RATE_SOURCE (0x10000).
const BARRIER_ACCESS_READ_ONLY: u32 =
    0x1 | 0x2 | 0x4 | 0x40 | 0x80 | 0x200 | 0x800 | 0x2000 | 0x4000 | 0x1_0000;
const BARRIER_ACCESS_NO_ACCESS: u32 = 0x8000_0000;
const BARRIER_LAYOUT_UNDEFINED: u32 = 0xffff_ffff;
const TEXTURE_BARRIER_FLAG_DISCARD: u32 = 0x1;
const BARRIER_ACCESS_RENDER_ONLY: u32 = 0x1 | 0x4 | 0x8 | 0x20 | 0x40 | 0x100 | 0x1000 | 0x2000 | 0x1_0000;
const BARRIER_ACCESS_RENDER_OR_COMPUTE: u32 = 0x2 | 0x10 | 0x80 | 0x200 | 0x4000;
const BARRIER_ACCESS_BLIT_ONLY: u32 = 0x400 | 0x800;
const BARRIER_ACCESS_ACCEL_ONLY: u32 = 0x8000;
const BARRIER_ACCESS_KNOWN: u32 =
    BARRIER_ACCESS_RENDER_ONLY | BARRIER_ACCESS_RENDER_OR_COMPUTE | BARRIER_ACCESS_BLIT_ONLY | BARRIER_ACCESS_ACCEL_ONLY;
const BARRIER_SYNC_NONE: u32 = 0;
const BARRIER_SYNC_ALL: u32 = 0x1;
const BARRIER_SYNC_RENDER: u32 = 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x400;
const BARRIER_SYNC_COMPUTE: u32 = 0x80 | 0x100;
const BARRIER_SYNC_COPY: u32 = 0x200;
const BARRIER_SYNC_RENDER_OR_COMPUTE: u32 = 0x800 | 0x1000 | 0x2000;
const BARRIER_SYNC_CLEAR_UAV: u32 = 0x8000;
const BARRIER_SYNC_ACCEL: u32 = 0x4000 | 0x80_0000 | 0x100_0000;
const BARRIER_SYNC_SPLIT: u32 = 0x8000_0000;
const BARRIER_SYNC_KNOWN: u32 =
    BARRIER_SYNC_RENDER | BARRIER_SYNC_COMPUTE | BARRIER_SYNC_COPY | BARRIER_SYNC_RENDER_OR_COMPUTE | BARRIER_SYNC_CLEAR_UAV | BARRIER_SYNC_ACCEL;

const SCOPE_DISPATCH: u64 = 1;
const SCOPE_BLIT: u64 = 2;
const SCOPE_ACCEL: u64 = 4;
const SCOPE_RENDER: u64 = 8;
const SCOPE_ALL: u64 = SCOPE_DISPATCH | SCOPE_BLIT | SCOPE_ACCEL | SCOPE_RENDER;
const SCOPE_VIS_DEVICE: u64 = 1 << 8;
/// Read-to-read tracking record for `bridge/metal/barrier-chains.h`.
/// Uses bit 10 because bit 9 is reserved for `MTL4VisibilityOptionResourceAlias`.
const SCOPE_CHAINED: u64 = 1 << 10;

#[cfg(windows)]
const _: () = {
    use windows::Win32::Graphics::Direct3D12::*;
    assert!(D3D12_BARRIER_SYNC_NONE.0 as u32 == BARRIER_SYNC_NONE);
    assert!(D3D12_BARRIER_SYNC_ALL.0 as u32 == BARRIER_SYNC_ALL);
    assert!(D3D12_BARRIER_SYNC_SPLIT.0 as u32 == BARRIER_SYNC_SPLIT);
    assert!(
        (D3D12_BARRIER_SYNC_DRAW.0
            | D3D12_BARRIER_SYNC_INDEX_INPUT.0
            | D3D12_BARRIER_SYNC_VERTEX_SHADING.0
            | D3D12_BARRIER_SYNC_PIXEL_SHADING.0
            | D3D12_BARRIER_SYNC_DEPTH_STENCIL.0
            | D3D12_BARRIER_SYNC_RENDER_TARGET.0
            | D3D12_BARRIER_SYNC_RESOLVE.0) as u32
            == BARRIER_SYNC_RENDER
    );
    assert!(
        (D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 | D3D12_BARRIER_SYNC_RAYTRACING.0) as u32
            == BARRIER_SYNC_COMPUTE
    );
    assert!(D3D12_BARRIER_SYNC_COPY.0 as u32 == BARRIER_SYNC_COPY);
    assert!(
        (D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
            | D3D12_BARRIER_SYNC_ALL_SHADING.0
            | D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0) as u32
            == BARRIER_SYNC_RENDER_OR_COMPUTE
    );
    assert!(D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32 == BARRIER_SYNC_CLEAR_UAV);
    assert!(
        (D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0
            | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
            | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0) as u32
            == BARRIER_SYNC_ACCEL
    );
    assert!(
        (D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
            | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
            | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
            | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0
            | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
            | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
            | D3D12_BARRIER_ACCESS_COPY_SOURCE.0
            | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0
            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0
            | D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE.0) as u32
            == BARRIER_ACCESS_READ_ONLY
    );
    assert!(D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32 == BARRIER_ACCESS_NO_ACCESS);
    assert!(D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32 == BARRIER_LAYOUT_UNDEFINED);
    assert!(D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0 as u32 == TEXTURE_BARRIER_FLAG_DISCARD);
    assert!(size_of::<D3D12_TEXTURE_BARRIER>() == 64);
    assert!(std::mem::offset_of!(D3D12_TEXTURE_BARRIER, LayoutBefore) == 16);
    assert!(std::mem::offset_of!(D3D12_TEXTURE_BARRIER, LayoutAfter) == 20);
    assert!(std::mem::offset_of!(D3D12_TEXTURE_BARRIER, pResource) == 24);
    assert!(std::mem::offset_of!(D3D12_TEXTURE_BARRIER, Subresources) == 32);
    assert!(std::mem::offset_of!(D3D12_TEXTURE_BARRIER, Flags) == 56);
    assert!(std::mem::offset_of!(D3D12_DISCARD_REGION, NumRects) == 0);
    assert!(std::mem::offset_of!(D3D12_DISCARD_REGION, FirstSubresource) == 16);
    assert!(std::mem::offset_of!(D3D12_DISCARD_REGION, NumSubresources) == 20);
    assert!(
        (D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
            | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
            | D3D12_BARRIER_ACCESS_RENDER_TARGET.0
            | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
            | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0
            | D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0
            | D3D12_BARRIER_ACCESS_RESOLVE_DEST.0
            | D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0
            | D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE.0) as u32
            == BARRIER_ACCESS_RENDER_ONLY
    );
    assert!(
        (D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
            | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
            | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
            | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0) as u32
            == BARRIER_ACCESS_RENDER_OR_COMPUTE
    );
    assert!((D3D12_BARRIER_ACCESS_COPY_DEST.0 | D3D12_BARRIER_ACCESS_COPY_SOURCE.0) as u32 == BARRIER_ACCESS_BLIT_ONLY);
    assert!(D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32 == BARRIER_ACCESS_ACCEL_ONLY);
};

fn sync_to_scope(sync: u32) -> u64 {
    if sync == BARRIER_SYNC_NONE {
        return 0;
    }
    if (sync & (BARRIER_SYNC_ALL | BARRIER_SYNC_SPLIT)) != 0 || (sync & !BARRIER_SYNC_KNOWN) != 0 {
        return SCOPE_ALL;
    }
    let mut s = 0u64;
    if (sync & BARRIER_SYNC_RENDER) != 0 {
        s |= SCOPE_RENDER;
    }
    if (sync & BARRIER_SYNC_COMPUTE) != 0 {
        s |= SCOPE_DISPATCH;
    }
    if (sync & BARRIER_SYNC_COPY) != 0 {
        s |= SCOPE_BLIT;
    }
    if (sync & BARRIER_SYNC_RENDER_OR_COMPUTE) != 0 {
        s |= SCOPE_RENDER | SCOPE_DISPATCH;
    }
    if (sync & BARRIER_SYNC_CLEAR_UAV) != 0 {
        s |= SCOPE_DISPATCH | SCOPE_BLIT;
    }
    if (sync & BARRIER_SYNC_ACCEL) != 0 {
        s |= SCOPE_ACCEL | SCOPE_BLIT;
    }
    s
}

fn access_to_scope(access: u32) -> u64 {
    if access == 0 || access == BARRIER_ACCESS_NO_ACCESS || (access & !BARRIER_ACCESS_KNOWN) != 0 {
        return SCOPE_ALL;
    }
    let mut s = 0u64;
    if (access & BARRIER_ACCESS_RENDER_ONLY) != 0 {
        s |= SCOPE_RENDER;
    }
    if (access & BARRIER_ACCESS_RENDER_OR_COMPUTE) != 0 {
        s |= SCOPE_RENDER | SCOPE_DISPATCH;
    }
    if (access & BARRIER_ACCESS_BLIT_ONLY) != 0 {
        s |= SCOPE_BLIT;
    }
    if (access & BARRIER_ACCESS_ACCEL_ONLY) != 0 {
        s |= SCOPE_ACCEL;
    }
    // D3D12 BUILD_RT_AS / COPY_RT_AS / EMIT_RT_AS_POSTBUILD_INFO legally pair with
    // SHADER_RESOURCE (0x80), UNORDERED_ACCESS (0x10), and RAYTRACING_ACCELERATION_STRUCTURE_READ (0x4000).
    if (access & (0x10 | 0x80 | 0x4000)) != 0 {
        s |= SCOPE_ACCEL;
    }
    // CLEAR_UNORDERED_ACCESS_VIEW may execute via dispatch or blit.
    if (access & 0x10) != 0 {
        s |= SCOPE_BLIT;
    }
    s
}

fn record_scope(sync: u32, access: u32) -> u64 {
    let ss = sync_to_scope(sync);
    if ss == 0 {
        return 0;
    }
    let inter = ss & access_to_scope(access);
    if inter != 0 { inter } else { ss }
}

fn access_is_pure_read(a: u32) -> bool {
    a != 0 && (a & !BARRIER_ACCESS_READ_ONLY) == 0
}

fn enhanced_record_is_noop(sync_before: u32, sync_after: u32, access_before: u32, access_after: u32) -> bool {
    if sync_before == BARRIER_SYNC_NONE
        || sync_after == BARRIER_SYNC_NONE
        || sync_after == BARRIER_SYNC_SPLIT
    {
        return true;
    }
    access_is_pure_read(access_before) && access_is_pure_read(access_after)
}

fn emit_blit_before(s: &mut Stream) {
    if barrier_groups_scoped() {
        s.barrier_scoped(SCOPE_ALL | (SCOPE_BLIT << 4) | SCOPE_VIS_DEVICE);
    } else {
        s.barrier();
    }
}

fn emit_blit_after(s: &mut Stream) {
    if barrier_groups_scoped() {
        s.barrier_scoped(SCOPE_BLIT | ((SCOPE_DISPATCH | SCOPE_RENDER | SCOPE_ACCEL) << 4) | SCOPE_VIS_DEVICE);
    } else {
        s.barrier();
    }
}

/// `D3D12_BARRIER_GROUP` as the title builds it.
#[repr(C)]
struct BarrierGroup {
    kind: u32,
    count: u32,
    records: *const u8,
}
const _: () = assert!(size_of::<BarrierGroup>() == 16);
const GROUP_TEXTURE: u32 = 1;
const GROUP_BUFFER: u32 = 2;
/// A record's size and where its resource is: `D3D12_TEXTURE_BARRIER` (sync, access and layout before and
/// after, the resource, the subresource range, the flags) and `D3D12_BUFFER_BARRIER` (sync and access before
/// and after, the resource, offset, size).
const TEXTURE_RECORD: (usize, usize) = (64, 24);
const BUFFER_RECORD: (usize, usize) = (40, 16);
/// Groups and records a call is read up to (the title's batch holds 256 groups); more, and it is about
/// everything.
const GROUPS_READ: u32 = 256;
const RECORDS_READ: u32 = 4096;

/// Barrier group calls, those read as about named resources only, their texture and buffer records,
/// and calls skipped as pure no-ops under `HAYT_METAL_BARRIER_FILTER=1`.
static GROUP_COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Since the last call: barrier group calls, those read, their texture and buffer records, and skipped no-ops.
pub(crate) fn barrier_group_counts() -> [u64; 5] {
    std::array::from_fn(|i| GROUP_COUNTS[i].swap(0, Ordering::Relaxed))
}

/// The textures `groups` name, each once, how many texture and buffer records there are, and whether
/// any record requires GPU synchronization (`need_barrier`). `Err` (why, for the log) for a call that
/// may be about anything: a global group or a kind unknown here, a record with no resource, more than is read.
///
/// # Safety
/// Each group's `records` is null or `count` records of its kind.
unsafe fn group_textures(groups: &[BarrierGroup]) -> Result<(Vec<This>, [u64; 2], bool, u64), &'static str> {
    // SAFETY: forwarded from caller.
    let (textures, _events, records, need_barrier, scope) = unsafe { group_texture_events(groups) }?;
    Ok((textures, records, need_barrier, scope))
}

unsafe fn group_texture_events(
    groups: &[BarrierGroup],
) -> Result<(Vec<This>, Vec<TexBarrierEvent>, [u64; 2], bool, u64), &'static str> {
    let mut textures: Vec<This> = Vec::new();
    let mut events: Vec<TexBarrierEvent> = Vec::new();
    let mut records = [0u64; 2];
    let mut need_barrier = false;
    let mut before_scope = 0u64;
    let mut after_scope = 0u64;
    let mut vis_device = false;
    for g in groups {
        let (len, at, which) = match g.kind {
            GROUP_TEXTURE => (TEXTURE_RECORD.0, TEXTURE_RECORD.1, 0),
            GROUP_BUFFER => (BUFFER_RECORD.0, BUFFER_RECORD.1, 1),
            _ => return Err("barrier group: global"),
        };
        if g.count == 0 {
            continue;
        }
        if g.records.is_null() || g.count > RECORDS_READ {
            return Err("barrier group: not read");
        }
        records[which] += u64::from(g.count);
        for i in 0..g.count as usize {
            // SAFETY: `g.count` records of `len` bytes; sync/access are the first four u32s
            // of both `D3D12_TEXTURE_BARRIER` and `D3D12_BUFFER_BARRIER`, and the resource pointer is at `at`.
            let base = unsafe { g.records.add(i * len) };
            let resource = unsafe { base.add(at).cast::<This>().read_unaligned() };
            if resource.is_null() {
                return Err("barrier group: no resource");
            }
            let sync_before = unsafe { base.cast::<u32>().read_unaligned() };
            let sync_after = unsafe { base.add(4).cast::<u32>().read_unaligned() };
            let access_before = unsafe { base.add(8).cast::<u32>().read_unaligned() };
            let access_after = unsafe { base.add(12).cast::<u32>().read_unaligned() };
            if !enhanced_record_is_noop(sync_before, sync_after, access_before, access_after) {
                let bs = record_scope(sync_before, access_before);
                let as_ = record_scope(sync_after, access_after);
                if bs != 0 && as_ != 0 {
                    need_barrier = true;
                    before_scope |= bs;
                    after_scope |= as_;
                    if !access_is_pure_read(access_before) {
                        vis_device = true;
                    }
                }
            }
            // A buffer is no target and has no clear waiting: only the order matters, which the barrier in
            // the stream keeps.
            if which == 0 {
                if !textures.contains(&resource) {
                    textures.push(resource);
                }
                if tbdr_dontcare_on() {
                    // SAFETY: `D3D12_TEXTURE_BARRIER` is 64 bytes with layout at +16/+20,
                    // subresources (6x u32) at +32, and flags at +56.
                    let (layout_before, layout_after, index_or_first_mip, num_mips, first_slice, num_slices, first_plane, num_planes, flags) = unsafe {
                        (
                            base.add(16).cast::<u32>().read_unaligned(),
                            base.add(20).cast::<u32>().read_unaligned(),
                            base.add(32).cast::<u32>().read_unaligned(),
                            base.add(36).cast::<u32>().read_unaligned(),
                            base.add(40).cast::<u32>().read_unaligned(),
                            base.add(44).cast::<u32>().read_unaligned(),
                            base.add(48).cast::<u32>().read_unaligned(),
                            base.add(52).cast::<u32>().read_unaligned(),
                            base.add(56).cast::<u32>().read_unaligned(),
                        )
                    };
                    let is_discard = (flags & TEXTURE_BARRIER_FLAG_DISCARD != 0)
                        || layout_before == BARRIER_LAYOUT_UNDEFINED
                        || layout_after == BARRIER_LAYOUT_UNDEFINED;
                    let is_only_target_write = !is_discard && (access_after == 0x8 || access_after == 0x20);
                    let writes_or_common =
                        access_after == 0 || (access_after != BARRIER_ACCESS_NO_ACCESS && !access_is_pure_read(access_after));
                    events.push(TexBarrierEvent {
                        resource,
                        is_discard,
                        is_only_target_write,
                        writes_or_common,
                        index_or_first_mip,
                        num_mips,
                        first_slice,
                        num_slices,
                        first_plane,
                        num_planes,
                    });
                }
            }
        }
    }
    let scope = (before_scope & 0xf) | ((after_scope & 0xf) << 4) | if vis_device { SCOPE_VIS_DEVICE } else { 0 };
    Ok((textures, events, records, need_barrier, scope))
}

/// The textures `groups` take out of unordered access, once each.
///
/// # Safety
/// Each group's `records` is null or `count` records of its kind.
unsafe fn group_written(groups: &[BarrierGroup]) -> Vec<This> {
    const UNORDERED: u32 = 0x10;
    let mut out: Vec<This> = Vec::new();
    for g in groups.iter().filter(|g| g.kind == GROUP_TEXTURE && !g.records.is_null() && g.count <= RECORDS_READ) {
        for i in 0..g.count as usize {
            // SAFETY: `g.count` records; the accesses before and after are the third and fourth words.
            let (before, after, resource) = unsafe {
                let base = g.records.add(i * TEXTURE_RECORD.0);
                (
                    base.add(8).cast::<u32>().read_unaligned(),
                    base.add(12).cast::<u32>().read_unaligned(),
                    base.add(TEXTURE_RECORD.1).cast::<This>().read_unaligned(),
                )
            };
            if before & UNORDERED != 0
                && after & UNORDERED == 0
                && after != BARRIER_ACCESS_NO_ACCESS
                && !resource.is_null()
                && !out.contains(&resource)
            {
                out.push(resource);
            }
        }
    }
    out
}

/// The depth textures `groups` take out of unordered access, to be brought up to date from their writable twins
/// ([`Recording::use_depth_twin`]), as [`barrier`] does for a transition. It cannot wait for the texture's next
/// use: a shader may read it by an index into the heap, which no list sees. The title fills its lamps' shadow
/// maps with a dispatch and reads them so; a map nothing was drawn into afterwards kept what it held before.
///
/// `HAYT_DEPTH_TWIN_GROUPS=0` leaves them as they are.
///
/// # Safety
/// As [`group_written`]; the resources named are live.
unsafe fn group_twins(groups: &[BarrierGroup]) -> Vec<(Arc<MetalTexture>, bool)> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("HAYT_DEPTH_TWIN_GROUPS").as_deref() != Ok("0")) {
        return Vec::new();
    }
    // SAFETY: the caller's.
    unsafe { group_written(groups) }
        .into_iter()
        .filter_map(crate::metal::texture::texture)
        .filter(|t| format::has_depth(t.format) && t.depth_twin().is_some())
        .map(|t| (t, true))
        .collect()
}

/// mac, `HAYT_METAL_BARRIER_REACH=1` (off unless set; needs `HAYT_METAL_SCOPED_BARRIERS`): a barrier the
/// title asks for with barrier groups is about the textures and buffers it names. Metal's barriers are about
/// stages, so each made the next dispatch wait for every one before it, about 690 times a frame, most of
/// them for dispatches that have nothing to do with that memory. With the switch such a barrier is held at
/// the end of the stream, and a dispatch whose program reaches memory only through its root views and the
/// descriptors of its tables, none of them in the memory the barrier names, is recorded ahead of it. Any other
/// command, and a dispatch of a program that reads title memory at addresses it computes or indexes the heap
/// itself, leaves the barrier before it, as without the switch.
/// Scopes of read-to-read transitions in `groups` that move a resource to new
/// stages (split into non-render-before and render-before so they never merge
/// into a render-to-render barrier).
///
/// # Safety
/// As `group_texture_events`, for validated `groups`.
#[cfg(any(windows, test))]
unsafe fn group_chains(groups: &[BarrierGroup]) -> [u64; 2] {
    let mut scopes = [0; 2];
    for g in groups {
        let len = if g.kind == GROUP_TEXTURE { TEXTURE_RECORD.0 } else { BUFFER_RECORD.0 };
        for i in 0..g.count as usize {
            // SAFETY: each record begins with sync_before, sync_after, access_before, access_after.
            let [sb, sa, ab, aa] = unsafe { g.records.add(i * len).cast::<[u32; 4]>().read_unaligned() };
            if sb == BARRIER_SYNC_NONE || sa == BARRIER_SYNC_NONE || sa == BARRIER_SYNC_SPLIT {
                continue;
            }
            if access_is_pure_read(ab) && access_is_pure_read(aa) {
                let before = record_scope(sb, ab);
                let new = record_scope(sa, aa) & !before;
                if new != 0 {
                    scopes[usize::from(before & SCOPE_RENDER != 0)] |= before | (new << 4);
                }
            }
        }
    }
    scopes
}

fn barrier_reach() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("HAYT_METAL_BARRIER_REACH").is_ok_and(|v| v.trim() == "1") && barrier_groups_scoped();
        if on {
            tracing::info!("HAYT_METAL_BARRIER_REACH=1: a barrier group's barrier waits for a dispatch that reaches the memory it names");
        }
        on
    })
}

/// A root view's bytes from its address, where the program's reads are not bounded: the most a view is taken
/// to span when it is checked against a barrier's memory.
const ROOT_VIEW_SPAN: u64 = 64 << 20;

/// Dispatches recorded with a barrier held: those that went ahead of it; held barriers dropped before a
/// dispatch that reaches their memory when nothing since the last point of order touched it; those kept
/// before a dispatch that depends on them; those kept before a dispatch whose reach cannot be told.
static REACH_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// A diagnostic: why a held barrier was kept (`Stream::run_conflict_why`).
static KEPT_WHY: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// `vVIE`, the tag of a descriptor slot that holds a view record (`crate::descriptor`).
const VIEW_TAG_WORD: u32 = u32::from_le_bytes(*b"vVIE");

thread_local! {
    /// The memory of views by their record words (index and generation), as [`crate::descriptor::view_ranges`]
    /// told it: a record names the same view while it is current.
    static VIEW_RANGES: std::cell::RefCell<std::collections::HashMap<u64, ([(u64, u64); 2], bool)>> = std::cell::RefCell::new(Default::default());
}

impl Recording {
    /// The title memory the dispatch about to be recorded with compute pipeline `p` may read, into
    /// `self.reach_reads`, and may write, into `self.reach_writes`: its root views (taken as written) and the
    /// views its tables' descriptors name (an unordered access view as written). `false`: it cannot be told
    /// (a program that reads title memory at addresses it computes or indexes the heap itself, a replacement,
    /// a table outside the bound heaps, a view with no bound).
    fn dispatch_reach(&mut self, p: &crate::pipeline::metal::MetalPipeline) -> bool {
        self.reach_reads.clear();
        self.reach_writes.clear();
        let Some(translated) = p.stages.first().and_then(|s| s.0.translated()) else { return false };
        let host = &translated.host;
        if host.memory || host.heap || host.root_srvs.contains(&crate::shader_replace::SLOT_TABLES) {
            return false;
        }
        for root in &self.roots[1] {
            if let Root::View(address) = *root
                && address != 0
            {
                self.reach_writes.push((address, address.saturating_add(ROOT_VIEW_SPAN)));
            }
        }
        for u in translated.used.iter().filter(|u| u.root == RootType::Table) {
            let Some(&Root::Table(handle)) = self.roots[1].get(usize::from(u.slot)) else { continue };
            let at = handle + u64::from(u.table_offset_dwords) * 4;
            if !self.heap_spans.into_iter().flatten().any(|span| at >= span.0 && at + 12 <= span.1) {
                return false;
            }
            // SAFETY: a descriptor slot of a bound heap, in title memory.
            let words = unsafe { (at as *const [u32; 3]).read_unaligned() };
            let key = u64::from(words[2]) << 32 | u64::from(words[1]);
            let cached = VIEW_RANGES.with(|c| c.borrow().get(&key).copied());
            let (ranges, unordered) = match cached {
                Some(r) if words[0] == VIEW_TAG_WORD => r,
                _ => {
                    let Some(r) = crate::descriptor::view_ranges(words) else { return false };
                    if words[0] == VIEW_TAG_WORD {
                        VIEW_RANGES.with(|c| {
                            let mut c = c.borrow_mut();
                            if c.len() >= 1 << 16 {
                                c.clear();
                            }
                            c.insert(key, r);
                        });
                    }
                    r
                }
            };
            let into = if unordered || u.kind == hayt_shader::native::ResourceType::Uav { &mut self.reach_writes } else { &mut self.reach_reads };
            for r in ranges {
                if r != (0, 0) && !into.contains(&r) {
                    into.push(r);
                }
            }
        }
        true
    }

    /// What becomes of the barrier held at the end of the stream before the dispatch whose reach
    /// [`Recording::dispatch_reach`] just told (`known`). `Some(scope)`: taken out, to be held again after
    /// the dispatch: nothing recorded since the last point of order wrote what the dispatch touches or touched
    /// what it writes, so it has nothing to wait for. `None`: it stays before the dispatch, whose reach is not
    /// known or which conflicts with something before it. The title's barriers name the memory they are
    /// about, but the title also counts on them between dispatches that share other memory (its exposure
    /// reads the histogram after a barrier that names only where the exposure goes), so what the barrier
    /// names decides nothing here.
    fn barrier_before_dispatch(&mut self, known: bool) -> Option<u64> {
        let count = |n: usize| {
            let seen = REACH_COUNTS[n].fetch_add(1, Ordering::Relaxed);
            if n == 1 && seen % 100_000 == 99_999 {
                tracing::info!(
                    ahead = REACH_COUNTS[0].load(Ordering::Relaxed),
                    kept = seen + 1,
                    untold = REACH_COUNTS[2].load(Ordering::Relaxed),
                    kept_why = ?std::array::from_fn::<u64, 6, _>(|i| KEPT_WHY[i].load(Ordering::Relaxed)),
                    "barriers by reach: dispatches recorded ahead of a held barrier, barriers kept before a dispatch that conflicts with one before it, kept before one whose reach cannot be told"
                );
            }
        };
        if !known {
            count(2);
            return None;
        }
        if self.current.stream.run_conflicts(&self.reach_reads, &self.reach_writes) {
            KEPT_WHY[self.current.stream.run_conflict_why(&self.reach_reads, &self.reach_writes, ROOT_VIEW_SPAN)].fetch_add(1, Ordering::Relaxed);
            count(1);
            return None;
        }
        count(0);
        self.current.stream.take_held_barrier()
    }
}

thread_local! {
    /// The last barrier group call that asked for a barrier on this thread: its texture and buffer records and
    /// scope, until a dispatch takes it (`HAYT_BARRIER_CENSUS=1`).
    static AFTER_GROUP: std::cell::Cell<Option<(u64, u64, u64)>> = const { std::cell::Cell::new(None) };
}

/// `HAYT_BARRIER_CENSUS=1` (a diagnostic): the dispatches that come first after a barrier group call, by
/// what their program can reach (title memory at computed addresses, the heap at computed indices) and by
/// program, logged every 20,000.
fn after_group_census(p: &crate::pipeline::metal::MetalPipeline, group: (u64, u64, u64)) {
    use std::sync::{Mutex, OnceLock};
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| crate::switch::on("HAYT_BARRIER_CENSUS")) {
        return;
    }
    let Some(t) = p.stages[0].0.translated() else { return };
    let h = &t.host;
    let class = match (h.memory, h.heap, h.heap_writes) {
        (false, false, _) => "tables only",
        (true, false, _) => "memory",
        (false, true, false) => "heap reads",
        (false, true, true) => "heap writes",
        (true, true, _) => "memory+heap",
    };
    let named = match (group.0 > 0, group.1 > 0) {
        (true, true) => "tex+buf",
        (true, false) => "tex",
        (false, true) => "buf",
        (false, false) => "none",
    };
    type Key = (String, &'static str, &'static str);
    static SEEN: Mutex<(u64, Vec<(Key, u64)>)> = Mutex::new((0, Vec::new()));
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let key: Key = (p.stages[0].0.hash.clone(), class, named);
    match seen.1.iter_mut().find(|e| e.0 == key) {
        Some(e) => e.1 += 1,
        None => seen.1.push((key, 1)),
    }
    seen.0 += 1;
    if seen.0 % 20_000 == 0 {
        let mut by_class: Vec<((&'static str, &'static str), u64)> = Vec::new();
        for ((_, c, n), k) in &seen.1 {
            match by_class.iter_mut().find(|e| e.0 == (*c, *n)) {
                Some(e) => e.1 += k,
                None => by_class.push(((*c, *n), *k)),
            }
        }
        by_class.sort_by(|a, b| b.1.cmp(&a.1));
        seen.1.sort_by(|a, b| b.1.cmp(&a.1));
        let classes: Vec<String> = by_class.iter().map(|((c, n), k)| format!("{c}/{n} {k}")).collect();
        let top: Vec<String> = seen.1.iter().take(24).map(|((h, c, n), k)| format!("{h} {c}/{n} {k}")).collect();
        tracing::info!(frame = crate::frame::current(), "dispatch after barrier group census: {} || {}", classes.join("; "), top.join("; "));
        seen.1.clear();
    }
}

extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    GROUP_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    if count == 0 || count > GROUPS_READ || groups.is_null() {
        barrier(this, 0, std::ptr::null());
        return;
    }
    // SAFETY: the title passes `count` groups, each with its records.
    let groups = unsafe { std::slice::from_raw_parts(groups.cast::<BarrierGroup>(), count as usize) };
    // SAFETY: as above; the textures it names are live.
    let twins = unsafe { group_twins(groups) };
    if !barrier_groups_read() {
        barrier_apply(this, Some("barrier: groups not read"), true, None, false, &[], &[], twins, false, false);
        return;
    }
    // SAFETY: as above.
    match unsafe { group_texture_events(groups) } {
        Err(why) => barrier_apply(this, Some(why), true, None, false, &[], &[], twins, false, false),
        Ok((textures, tex_events, records, need_barrier, scope)) => {
            GROUP_COUNTS[1].fetch_add(1, Ordering::Relaxed);
            GROUP_COUNTS[2].fetch_add(records[0], Ordering::Relaxed);
            GROUP_COUNTS[3].fetch_add(records[1], Ordering::Relaxed);
            let twinned = !twins.is_empty();
            if barrier_groups_scoped() {
                // SAFETY: as above.
                for chained in unsafe { group_chains(groups) } {
                    if chained != 0 {
                        with_state(this, |r| r.current.stream.barrier_chained(chained | SCOPE_CHAINED));
                    }
                }
            }
            if !need_barrier && !twinned && barrier_groups_filter() {
                GROUP_COUNTS[4].fetch_add(1, Ordering::Relaxed);
                // Even when the GPU barrier is a no-op (e.g. SyncBefore=NONE layout transition
                // from LAYOUT_UNDEFINED or FLAG_DISCARD), still apply TBDR discard/invalidation events.
                if !tex_events.is_empty() {
                    barrier_apply(this, None, false, None, false, &textures, &tex_events, Vec::new(), false, true);
                }
                return;
            }
            if need_barrier {
                AFTER_GROUP.with(|g| g.set(Some((records[0], records[1], scope))));
            }
            // The copies out of the twins wait for the writes and are waited for: a barrier about every stage.
            let scoped = (barrier_groups_scoped() && !twinned).then_some(scope);
            // The open pass ends as it did (keeping it open across calls that name none of its targets was
            // measured: no fewer passes a frame). A clear waits for the next pass on its target, and no pass
            // is open while one waits (a clear ends it): whatever reads the target runs the clear first, a
            // pass that opens, a dispatch, a copy, the segment's end. A barrier reads nothing, so a clear of
            // a texture it names goes on waiting.
            barrier_apply(
                this,
                None,
                true,
                scoped,
                need_barrier && !twinned && barrier_reach(),
                &textures,
                &tex_events,
                twins,
                true,
                true,
            );
        }
    }
}

/// `HAYT_METAL_INT_CLEARS=1`: a render target of an integer format is cleared with
/// integers. ClearRenderTargetView saturates the float colour to the format's range, so a title clearing R32_UINT
/// to +inf gets all ones (a common "nothing in front" depth). As a load action's clear colour such a value did not
/// land as all ones on Metal, and a clear of rectangles wrote the floats' bits; a pass reading the target then saw
/// garbage (seen: a depth-of-field pass drew large blocks). Off unless set.
fn int_clears() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("HAYT_METAL_INT_CLEARS"))
}

/// A clear colour as the four words a clear program of kind `type_off` ([`int_type_off`]) writes: float
/// bits, or integers as D3D converts a clear colour (saturating, NaN as 0).
fn clear_words(colour: [f32; 4], type_off: u64) -> [u32; 4] {
    match type_off {
        1 => colour.map(|c| c as u32),
        2 => colour.map(|c| (c as i32) as u32),
        _ => colour.map(f32::to_bits),
    }
}

/// Which of the bridge's clear programs writes a view of `view_format`: 0 float, 1 unsigned, 2 signed.
fn int_type_off(view_format: u64) -> u64 {
    match view_format {
        format::mtl::R8_UINT
        | format::mtl::R16_UINT
        | format::mtl::R32_UINT
        | format::mtl::RG8_UINT
        | format::mtl::RG16_UINT
        | format::mtl::RG32_UINT
        | format::mtl::RGBA8_UINT
        | format::mtl::RGBA16_UINT
        | format::mtl::RGBA32_UINT
        | format::mtl::RGB10A2_UINT => 1,
        format::mtl::R8_SINT
        | format::mtl::R16_SINT
        | format::mtl::R32_SINT
        | format::mtl::RG8_SINT
        | format::mtl::RG16_SINT
        | format::mtl::RG32_SINT
        | format::mtl::RGBA8_SINT
        | format::mtl::RGBA16_SINT
        | format::mtl::RGBA32_SINT => 2,
        _ => 0,
    }
}

extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const super::Rect) {
    let Some(record) = crate::descriptor::rtv_record(handle) else { return };
    // SAFETY: four floats.
    let colour = if color.is_null() { [0.0; 4] } else { unsafe { *color } };
    // SAFETY: `count` rects when non-null.
    let rects = if count > 0 && !rects.is_null() { unsafe { std::slice::from_raw_parts(rects, count as usize) } } else { &[] };
    with_state(this, |r| {
        r.end_pass();
        if let Some((a, t, size, slice_count, view_format)) = attachment(&record, false) {
            let colour = t.small_format().map_or(colour, |small| crate::metal::wide_small::clear_colour(small, colour));
            let full_clear = rects.is_empty()
                || (rects.len() == 1
                    && rects[0].left <= 0
                    && rects[0].top <= 0
                    && rects[0].right >= size.0 as i32
                    && rects[0].bottom >= size.1 as i32);
            let first = a.slice;
            let type_off = if int_clears() { int_type_off(view_format) } else { 0 };
            // An integer clear that a load action's colour cannot carry exactly (R32_UINT cleared to +inf, which
            // D3D saturates to all ones) is written as integers, the way a clear of rectangles is.
            let inexact = type_off != 0 && colour.iter().any(|c| !(c.abs() < 16_777_216.0));
            let whole = [super::Rect { left: 0, top: 0, right: size.0 as i32, bottom: size.1 as i32 }];
            if (!full_clear || inexact) && format::shader_writable(view_format) && t.usage & 2 != 0 {
                let rects: &[super::Rect] = if full_clear { &whole } else { rects };
                r.flush_clears_for(record.resource);
                let kind = if slice_count > 1 && t.kind != crate::metal::texture::kind::THREE {
                    crate::metal::texture::kind::TWO_ARRAY
                } else if t.kind == crate::metal::texture::kind::THREE {
                    crate::metal::texture::kind::THREE
                } else {
                    crate::metal::texture::kind::TWO
                };
                let (v_slice, v_slices) = if kind == crate::metal::texture::kind::THREE { (0, 1) } else { (u32::from(first), slice_count) };
                if let Some(v) = t.view((view_format, kind, u32::from(a.level), 1, v_slice, v_slices, 0)) {
                    let base = match kind {
                        crate::metal::texture::kind::TWO_ARRAY => 4,
                        crate::metal::texture::kind::THREE => 7,
                        _ => 1,
                    };
                    let vals = clear_words(colour, type_off);
                    let mut wrote = false;
                    for rc in rects {
                        let x0 = rc.left.max(0) as u32;
                        let y0 = rc.top.max(0) as u32;
                        let x1 = (rc.right.max(0) as u32).min(size.0);
                        let y1 = (rc.bottom.max(0) as u32).min(size.1);
                        if x1 > x0 && y1 > y0 {
                            wrote = true;
                            note_clear(v.handle, || {
                                format!("render target {:#x} {}x{} format {view_format}, rects {}, values {vals:x?}", record.resource as usize, size.0, size.1, rects.len())
                            });
                            r.current.stream.clear_uav(
                                base + type_off,
                                v.handle,
                                u64::from(x0) | (u64::from(y0) << 32),
                                u64::from(x1 - x0) | (u64::from(y1 - y0) << 32),
                                u64::from(slice_count),
                                vals,
                            );
                        }
                    }
                    if wrote {
                        r.note_texback(record.resource);
                    }
                    r.current.writes(&t);
                    r.current.keep.push(t);
                    return;
                }
            }
            if !full_clear || inexact {
                r.invalidate_live_writes(t.handle, None);
                r.invalidate_discarded(t.handle);
            }
            // Rectangles of a target the compute clear cannot write (made without shader write, as
            // `HAYT_METAL_RT_COMPRESS` makes them, or of a format shaders cannot write, sRGB among them):
            // drawn, so the texels outside them stay. Before, the whole target was cleared.
            if !full_clear {
                r.flush_clears_for(record.resource);
                // The words as the target's format takes them, whatever `HAYT_METAL_INT_CLEARS` says:
                // a float written into an integer target is undefined.
                let kind = int_type_off(view_format);
                let vals = clear_words(colour, kind);
                let place = (u32::from(a.level), u32::from(a.slice), slice_count);
                r.current.stream.barrier();
                let mut wrote = false;
                for rc in rects {
                    let x0 = rc.left.max(0) as u32;
                    let y0 = rc.top.max(0) as u32;
                    let x1 = (rc.right.max(0) as u32).min(size.0);
                    let y1 = (rc.bottom.max(0) as u32).min(size.1);
                    if x1 > x0 && y1 > y0 {
                        wrote = true;
                        r.current.stream.clear_rect(a.texture, place, kind, [x0, y0, x1 - x0, y1 - y0], vals);
                    }
                }
                r.current.stream.barrier();
                if wrote {
                    r.note_texback(record.resource);
                }
                r.current.writes(&t);
                r.current.keep.push(t);
                return;
            }
            // Full-target clear overwrites prior render-pass writes on this subresource range.
            r.kill_live_writes(
                t.handle,
                SubresRange {
                    first_mip: a.level,
                    num_mips: 1,
                    first_slice: a.slice,
                    num_slices: slice_count.min(u32::from(u16::MAX)) as u16,
                    aspects: ASPECT_COLOR,
                    all: false,
                },
                false,
                None,
            );
            // Defer full-target clear so the next render pass can merge it into MTLLoadActionClear.
            r.flush_overlapping_clears(t.handle, a.level, a.slice, slice_count, false, a.texture);
            r.pending_clears.retain(|c| {
                !(!c.depth && c.a.texture == a.texture && c.a.level == a.level && c.a.slice == a.slice && c.slice_count == slice_count)
            });
            // Take the ticket while the resource is live. Standalone clears
            // transfer it at emission, and merged clears use the pass's target.
            let texback = crate::texback::wanted(record.resource)
                .then(|| crate::texback::MetalTarget::new(record.resource))
                .flatten();
            r.pending_clears.push(PendingClear {
                resource: record.resource,
                a,
                tex: t,
                texback,
                size,
                slice_count,
                view_format,
                depth: false,
                flags: 0,
                color: colour,
                dval: 1.0,
                sval: 0,
            });
        }
    });
}

extern "system" fn clear_dsv(this: This, handle: u64, flags: u32, depth: f32, stencil: u8, count: u32, rects: *const super::Rect) {
    let Some(record) = crate::descriptor::dsv_record(handle) else { return };
    // SAFETY: `count` rects when non-null.
    let rects = if count > 0 && !rects.is_null() { unsafe { std::slice::from_raw_parts(rects, count as usize) } } else { &[] };
    with_state(this, |r| {
        r.end_pass();
        if let Some((a, t, size, slice_count, view_format)) = attachment(&record, true) {
            let full_clear = rects.is_empty()
                || (rects.len() == 1
                    && rects[0].left <= 0
                    && rects[0].top <= 0
                    && rects[0].right >= size.0 as i32
                    && rects[0].bottom >= size.1 as i32);
            if !full_clear {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!(count = rects.len(), ?size, "metal: partial-rect clear_dsv cleared whole target"));
            }
            let clear_aspects = (if flags & 1 != 0 { ASPECT_DEPTH } else { 0 })
                | (if format::has_stencil(t.format) && (flags & 2 != 0) { ASPECT_STENCIL } else { 0 });
            if clear_aspects != 0 {
                r.kill_live_writes(
                    t.handle,
                    SubresRange {
                        first_mip: a.level,
                        num_mips: 1,
                        first_slice: a.slice,
                        num_slices: slice_count.min(u32::from(u16::MAX)) as u16,
                        aspects: clear_aspects,
                        all: false,
                    },
                    false,
                    None,
                );
            }
            r.use_depth_twin(&t, crate::metal::texture::DEPTH, true);
            r.flush_overlapping_clears(t.handle, a.level, a.slice, slice_count, true, a.texture);
            // Merge with an existing pending clear on the exact same DSV subresource
            // (e.g. separate depth clear followed by stencil clear).
            if let Some(prev) = r.pending_clears.iter_mut().find(|c| {
                c.depth && c.a.texture == a.texture && c.a.level == a.level && c.a.slice == a.slice && c.slice_count == slice_count
            }) {
                prev.flags |= flags;
                if flags & 1 != 0 {
                    prev.dval = depth;
                }
                if flags & 2 != 0 {
                    prev.sval = stencil;
                }
            } else {
                r.pending_clears.push(PendingClear {
                    resource: record.resource,
                    a,
                    tex: t,
                    texback: None,
                    size,
                    slice_count,
                    view_format,
                    depth: true,
                    flags,
                    color: [0.0; 4],
                    dval: depth,
                    sval: stencil,
                });
            }
        }
    });
}

extern "system" fn discard_resource(this: This, resource: This, region: *const u32) {
    if crate::depth_touch::on() {
        crate::depth_touch::discard(this, resource, region);
    }
    if !tbdr_dontcare_on() || resource.is_null() {
        return;
    }
    let Some(t) = crate::metal::texture::texture(resource) else { return };
    let mut ranges: Vec<SubresRange> = Vec::new();
    if region.is_null() {
        if let Some(range) = decode_barrier_subresources(&t, u32::MAX, 0, 0, 0, 0, 0) {
            ranges.push(range);
        }
    } else {
        // SAFETY: `D3D12_DISCARD_REGION` has NumRects at +0, FirstSubresource at +16, NumSubresources at +20.
        let (num_rects, first_sub, num_subs) = unsafe {
            (
                region.read_unaligned(),
                region.cast::<u8>().add(16).cast::<u32>().read_unaligned(),
                region.cast::<u8>().add(20).cast::<u32>().read_unaligned(),
            )
        };
        if num_rects > 0 {
            return;
        }
        for s in 0..num_subs.min(64) {
            if let Some(range) = decode_barrier_subresources(&t, first_sub.saturating_add(s), 0, 0, 0, 0, 0) {
                ranges.push(range);
            }
        }
    }
    if ranges.is_empty() {
        return;
    }
    with_state(this, |r| {
        if r.pass.is_some()
            && (r.colors.iter().flatten().any(|c| {
                c.resource == resource
                    || crate::metal::texture::texture(c.resource).is_some_and(|ct| ct.handle == t.handle)
            }) || r.depth.is_some_and(|d| {
                d.resource == resource
                    || crate::metal::texture::texture(d.resource).is_some_and(|dt| dt.handle == t.handle)
            }))
        {
            r.end_pass();
        }
        r.pending_clears.retain(|c| {
            !(c.tex.handle == t.handle
                && ranges.iter().any(|rg| {
                    let aspect = if c.depth { ASPECT_DEPTH } else { ASPECT_COLOR };
                    rg.covers(c.a.level, c.a.slice, c.slice_count, aspect)
                }))
        });
        for range in ranges {
            r.kill_live_writes(t.handle, range, true, Some(&t));
        }
    });
}

extern "system" fn copy_buffer_region(this: This, dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64) {
    let (Some((to, _)), Some((from, _))) = (crate::resource::buffer_bytes(dst), crate::resource::buffer_bytes(src)) else {
        return;
    };
    copy_memory(this, to as u64 + dst_offset, from as u64 + src_offset, len, 0);
}

extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    if len == 0 {
        return;
    }
    with(this, |r| {
        let (to, from) = (crate::metal::memory::translate(dst, len), crate::metal::memory::translate(src, len));
        let (Some(to), Some(from)) = (to, from) else {
            return;
        };
        let bytes = len.min(to.left as u64).min(from.left as u64);
        if bytes == 0 {
            return;
        }
        r.end_pass();
        // Metal blit encoders execute copies strictly in order and automatically
        // synchronize via the bridge fence when switching to/from compute or render
        // encoders, so consecutive buffer copies coalesce into one blit encoder.
        let (beside, waits) = crate::metal::rt::title_copy(dst, src, bytes);
        if beside {
            r.current.stream.lanes = true;
            r.current.stream.lane_open();
            r.current.stream.barrier();
        } else if waits {
            r.current.stream.rt_join();
        }
        r.current.stream.copy((from.handle, from.offset), (to.handle, to.offset), bytes);
        r.current.stream.fix_place(0, 1, src, bytes);
        r.current.stream.fix_place(2, 3, dst, bytes);
        if beside {
            r.current.stream.lane_close();
        }
        r.current.gpu_writes.push((dst as usize, bytes as usize));
    });
}

impl Recording {
    /// `ExecuteIndirect` of a signature of one argument (a draw, an indexed
    /// draw, a dispatch or a mesh dispatch, as the D3D12 path runs them),
    /// its records in title memory, clamped on the GPU before they run
    /// (`build-metal-bridge.sh`, as `crate::indirect` clamps them). False if it
    /// cannot run (counted as an indirect call dropped): other signatures,
    /// records or a count outside the wraps, geometry pipelines.
    fn indirect(
        &mut self, list: This, signature: This, max: u32, (records, offset): (This, u64), (count, count_offset): (This, u64),
    ) -> bool {
        use crate::metal::stream::Indirect;
        static WHY_LOG: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
        let topo = self.topology;
        let why = |idx: usize, msg: &str| -> bool {
            if WHY_LOG[idx].fetch_add(1, Ordering::Relaxed) < 3 {
                tracing::warn!(idx, msg, max, offset, count_null = count.is_null(), topology = topo, "metal: indirect dropped");
            }
            false
        };
        let Some((stride, [[kind, ..]])) = crate::signature::layout(signature) else {
            return why(0, "multi-arg or missing signature");
        };
        // D3D12's kinds: draw 0, indexed 1, dispatch 2 (105, the console's
        // single dispatch), mesh 10.
        let kind = match *kind {
            0 => 0,
            1 => 1,
            2 | 105 => 2,
            10 => 3,
            _ => return why(1, "unknown kind"),
        };
        // One recorded graphics call, regardless of how many GPU records run.
        if kind != 2 {
            super::count_masked(list);
        }
        if max == 0 {
            return true;
        }
        let len = u64::from(stride) * u64::from(max - 1) + [16, 20, 12, 12][kind];
        let address = |resource: This, offset: u64| crate::resource::buffer_bytes(resource).map(|(base, _)| base as u64 + offset);
        let records_va = address(records, offset).unwrap_or(0);
        let Some(at) = (records_va != 0)
            .then(|| self.translate_cached(records_va, len).filter(|p| p.left as u64 >= len).map(|p| (p.handle, p.offset)))
            .flatten()
        else {
            return why(2, "records outside wrap");
        };
        let count_va = (!count.is_null()).then(|| address(count, count_offset)).flatten();
        let counted = match count.is_null() {
            true => None,
            false => match count_va
                .and_then(|va| self.translate_cached(va, 4).filter(|p| p.left >= 4).map(|p| (p.handle, p.offset)))
            {
                Some(c) => Some(c),
                None => return why(3, "count outside wrap"),
            },
        };
        // Resolved again at submission: the records (operands 1 and 2) and
        // the count (5 and 6).
        let fix_indirect = |s: &mut crate::metal::Stream| {
            s.fix_place(1, 2, records_va, len);
            if let Some(va) = count_va {
                s.fix_place(5, 6, va, 4);
            }
        };
        let widest = crate::indirect::widest();
        if kind == 2 && held_back(self.pipeline as This) {
            return true;
        }
        if kind == 2 {
            let Some(p) = crate::pipeline::metal_pipeline(self.pipeline as This).filter(|p| p.compute) else {
                return true;
            };
            self.note_hair_rows(p);
            self.flush_pending_clears("indirect");
            self.end_pass();
            self.sun_mask_ends(p);
            // Group counts come from the records: user data reads 0, every lane.
            self.thread_counts = [0; 3];
            self.pending_twin_uses.clear();
            let heaps = self.heap_handles();
            let mut arguments = std::mem::take(&mut self.arg_buf);
            let mut arg_fixes = std::mem::take(&mut self.arg_fixes);
            if !self.arguments_into(p, 0, true, &mut arguments, &mut arg_fixes) {
                self.arg_buf = arguments;
                self.arg_fixes = arg_fixes;
                return true;
            }
            self.apply_pending_twin_uses();
            self.refresh_heap_structures(p);
            if let Some(wait) = drain_before(self.pipeline as This) {
                self.current.stream.drain(wait);
            }
            self.initialize_probe_rays(p);
            if p.alias_before {
                self.current.stream.barrier_alias();
            }
            let what = Indirect::Dispatch { pipeline: p.handle, threads: p.threads, heaps, arguments: &arguments };
            self.current.stream.indirect(what, at, stride, max, counted, widest);
            fix_indirect(&mut self.current.stream);
            self.current.stream.fix_bytes(&arg_fixes);
            if p.barrier_after {
                self.current.stream.barrier();
            }
            self.arg_buf = arguments;
            self.arg_fixes = arg_fixes;
            self.ambient(p);
            self.alpha_light(p);
            self.sun_mask_written(p);
            return true;
        }
        // Indirect RECTANGLE_LIST draws (indexed or non-indexed) with a vertex input layout:
        // expand 3-corner rects into 6-vertex triangles on the GPU before the pass.
        if (kind == 0 || kind == 1)
            && self.topology == RECTANGLE_LIST
            && crate::pipeline::metal_pipeline(self.pipeline as This)
                .is_some_and(|p| !p.compute && p.geometry.is_none() && !p.rect_inputs.is_empty())
        {
            let rect_index = if kind == 1 {
                let Some((address, size, format)) = self.index else {
                    return why(6, "no index buffer");
                };
                let Some(place) = self.translate_cached(address, u64::from(size)) else {
                    return why(5, "index outside wrap");
                };
                let wide = format == 42;
                let avail = u64::from(size).min(place.left as u64);
                let idx_rects = ((avail / if wide { 4 } else { 2 }) / 3).min(u64::from(u32::MAX)) as u32;
                if idx_rects == 0 {
                    return true;
                }
                Some((place.handle, place.offset, wide, idx_rects, address, u64::from(size)))
            } else {
                None
            };
            let Some(p) = self.bind_draw() else { return true };
            let mut expands = Vec::new();
            for slot in 0..16u32 {
                if p.vertex_slots & (1 << slot) == 0 {
                    continue;
                }
                let elems: Vec<u64> = p
                    .rect_inputs
                    .iter()
                    .filter(|&&(s, _, _)| s == slot)
                    .filter_map(|&(_, off, fmt)| {
                        let (n, code) = crate::primitive::rect_element_spec(fmt)?;
                        Some(u64::from(off) | (u64::from(code) << 32) | (u64::from(n) << 40))
                    })
                    .collect();
                if elems.is_empty() {
                    continue;
                }
                let Some(v) = self.vertex[slot as usize].filter(|v| v.address != 0 && v.stride > 0) else {
                    continue;
                };
                let Some(place) = self.translate_cached(v.address, u64::from(v.size)) else {
                    return why(4, "rect vertex outside wrap");
                };
                let avail = u64::from(v.size).min(place.left as u64);
                let src_verts = (avail / u64::from(v.stride)).min(u64::from(u32::MAX)) as u32;
                let max_rects = match rect_index {
                    Some((_, _, _, idx_rects, _, _)) => idx_rects,
                    None => src_verts / 3,
                };
                if src_verts == 0 || max_rects == 0 {
                    continue;
                }
                expands.push((slot, place.handle, place.offset, v.stride, src_verts, max_rects, v.address, u64::from(v.size), elems));
            }
            // Each record expands into a run of its own, of one length in every slot so that one first vertex a
            // record addresses them all; many records that would take too much scratch fall through.
            let pitch = expands.iter().map(|e| e.5).min().unwrap_or(0);
            let scratch: u64 = expands.iter().map(|e| u64::from(max) * u64::from(pitch) * 6 * u64::from(e.3)).sum();
            if !expands.is_empty() && (max == 1 || scratch <= RECT_INDIRECT_SCRATCH) {
                for (slot, handle, offset, stride_v, src_verts, _, va, vsize, elems) in expands {
                    self.current.stream.expand_rects_indirect(
                        slot,
                        handle,
                        offset,
                        stride_v,
                        src_verts,
                        pitch,
                        max,
                        rect_index.map(|(h, o, w, ..)| (h, o, w)),
                        &elems,
                    );
                    self.current.stream.fix_place(1, 2, va, vsize);
                    if let Some((_, _, _, _, idx_va, idx_len)) = rect_index {
                        self.current.stream.fix_place(6, 7, idx_va, idx_len);
                    }
                }
                let what = match rect_index {
                    Some((ih, io, wide, ..)) => Indirect::Indexed { primitive: 3, wide, index: (ih, io) },
                    None => Indirect::Draw { primitive: 3 },
                };
                self.current.stream.indirect(what, at, stride, max, counted, widest);
                fix_indirect(&mut self.current.stream);
                if let Some((_, _, _, _, idx_va, idx_len)) = rect_index {
                    self.current.stream.fix_place(10, 11, idx_va, idx_len);
                }
                return true;
            }
        }
        let geometry = match kind {
            3 => None,
            _ => match self.geometry_draw() {
                Ok(g) => g,
                Err(()) => return why(4, "geometry draw indirect"),
            },
        };
        let primitive = primitive(self.topology);
        let index = match kind {
            1 => match self.index {
                // R32_UINT (42), else R16_UINT.
                Some((address, size, format)) => match self.translate_cached(address, u64::from(size)) {
                    Some(p) => Some((p.handle, p.offset, p.gpu, format == 42, address, u64::from(size))),
                    None => return why(5, "index outside wrap"),
                },
                None => return why(6, "no index buffer"),
            },
            _ => None,
        };
        // A mesh draw of one record without a count may run as compute (its groups are read on
        // the GPU).
        let groups = (kind == 3 && counted.is_none() && max == 1).then_some(pull::Groups::Record(records_va));
        self.rect_draw = kind == 0 && geometry.is_some() && self.rectangles_by_vertices();
        let bound = self.bind_draw_with(None, groups, false);
        let rects = std::mem::take(&mut self.rect_draw);
        let Some((p, pulled)) = bound else { return true };
        if let Some((ring, record)) = pulled {
            self.pulled_draw(ring, record);
            return true;
        }
        let what = match (kind, geometry, primitive, index) {
            _ if rects => Indirect::Rectangles,
            (0, Some(sizes), _, _) => Indirect::Geometry { sizes, indices: None },
            (1, Some(sizes), _, Some((_, _, gpu, wide, _, _))) => {
                Indirect::Geometry { sizes, indices: Some(crate::metal::stream::GeometryIndices { wide, address: gpu }) }
            }
            (0, None, Some(primitive), _) => Indirect::Draw { primitive },
            (1, None, Some(primitive), Some((handle, offset, _, wide, _, _))) => {
                Indirect::Indexed { primitive, wide, index: (handle, offset) }
            }
            (3, _, _, _) if p.mesh => Indirect::Mesh { threads: p.threads },
            _ => return why(7, "topology or non-mesh mismatch"),
        };
        let emit = |s: &mut crate::metal::Stream| {
            s.indirect(what, at, stride, max, counted, widest);
            fix_indirect(s);
            // An indexed one's index buffer: operands 10 and 11 (plain) or operand 12 (geometry GPU address).
            if let Some((_, _, _, _, va, len)) = index {
                if geometry.is_some() {
                    s.fix_gpu(12, va, len);
                } else {
                    s.fix_place(10, 11, va, len);
                }
            }
        };
        emit(&mut self.current.stream);
        if geometry.is_none() {
            self.capture_wire(p, &emit);
        }
        if kind == 3 && counted.is_none() && max == 1 {
            self.merge_draw(p, crate::mesh_run::Groups::Record(records_va));
        }
        true
    }
}

extern "system" fn execute_indirect(this: This, signature: This, max: u32, records: This, offset: u64, count: This, count_offset: u64) {
    with(this, |r| {
        r.counted.0 += 1;
        let _ = r.indirect(this, signature, max, (records, offset), (count, count_offset));
    });
}

/// Resolves and unordered clears: dropped for now, counted.

/// A copy location's Metal texture, with the level and slice of
/// subresource `index` and the title's format; none for a stencil plane.
fn texture_at(resource: This, index: u32) -> Option<(Arc<MetalTexture>, u32, u32, u32)> {
    let (_, desc) = crate::resource::texture_memory(resource)?;
    let mut t = crate::metal::texture::texture(resource)?;
    let (mips, layers) = (t.mips.max(1), if t.kind == 7 { 1 } else { t.depth_or_layers.max(1) });
    let (level, slice, plane) = (index % mips, index / mips % layers, index / mips / layers);
    // A level the texture leaves out (`MetalTexture::drop`) cannot be copied.
    if plane == 0 && level < t.drop {
        crate::metal::texture::keep_all_mips(&t);
        // mac (`HAYT_METAL_MIP_COPY_WHOLE=1`, off unless set): the texture is made again with every level
        // now, and this copy goes on with that one. Without it the copy that found the level left out was
        // itself dropped, and what it carried never arrived: the title copies a person's skin together from
        // parts once (1024x1024, block-compressed), and a session with `HAYT_METAL_TEX_MIP_DROP=1` had a
        // woman's arms and chest in coloured noise right after two such copies were dropped (7 December 2026).
        static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *WHOLE.get_or_init(|| crate::switch::on("HAYT_METAL_MIP_COPY_WHOLE"))
            && let Some(whole) = crate::metal::texture::texture(resource)
            && level >= whole.drop
        {
            t = whole;
        }
        static LEFT_OUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = LEFT_OUT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 16 || n % 1024 == 0 {
            tracing::warn!(n, level, drop = t.drop, width = t.width, height = t.height, format = desc.format, "metal: a copy names a mip level that MIP_DROP left out");
        }
    }
    (plane == 0 && level >= t.drop).then_some((t.clone(), level - t.drop, slice, desc.format))
}

/// A level's size in texels (and depth, for a 3D texture).
/// Whether `a` and `b` are `Depth32Float` and `Depth32Float_Stencil8`, in
/// either order: their depth planes hold the same 32-bit floats.
fn depth32_pair(a: u64, b: u64) -> bool {
    use crate::metal::format::mtl::{DEPTH32_FLOAT, DEPTH32_FLOAT_STENCIL8};
    matches!((a, b), (DEPTH32_FLOAT, DEPTH32_FLOAT_STENCIL8) | (DEPTH32_FLOAT_STENCIL8, DEPTH32_FLOAT))
}

/// `HAYT_METAL_DEPTH_PLANE_COPY=1`: a copy between a D32_FLOAT_S8X24 texture and a
/// D32_FLOAT one moves the depth plane through a buffer instead of being dropped. Off unless set.
fn depth_plane_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("HAYT_METAL_DEPTH_PLANE_COPY"))
}

fn level_size(t: &MetalTexture, level: u32) -> [u32; 3] {
    let level = level + t.drop;
    let depth = if t.kind == 7 { (t.depth_or_layers >> level).max(1) } else { 1 };
    [(t.width >> level).max(1), (t.height >> level).max(1), depth]
}

/// A copy's region: the box's origin and size, else `whole` from 0; cut to
/// what `source` and the destination's `room` from `at` hold.
fn region(source_box: Option<[u32; 6]>, whole: [u32; 3], source: [u32; 3], at: [u32; 3], room: [u32; 3]) -> ([u32; 3], [u32; 3]) {
    let (origin, size) = match source_box {
        Some(b) => ([b[0], b[1], b[2]], [b[3].saturating_sub(b[0]), b[4].saturating_sub(b[1]), b[5].saturating_sub(b[2])]),
        None => ([0; 3], whole),
    };
    let size = std::array::from_fn(|k| size[k].min(source[k].saturating_sub(origin[k])).min(room[k].saturating_sub(at[k])));
    (origin, size)
}

/// Where a footprint's texel `at` is in its buffer, and the bytes a `size`
/// texel region from it spans: (byte offset, bytes, row pitch, image pitch).
fn footprint_span(f: &crate::resource::PlacedFootprint, at: [u32; 3], size: [u32; 3]) -> Option<(u64, u64, u64, u64)> {
    let (element, block) = crate::resource::element(f.format)?;
    let blocks = |t: u32| u64::from(t).div_ceil(block);
    let pitch = u64::from(f.row_pitch);
    let image = pitch * blocks(f.height);
    let offset = f.offset + u64::from(at[2]) * image + u64::from(at[1]) / block * pitch + u64::from(at[0]) / block * element;
    let bytes = u64::from(size[2]).saturating_sub(1) * image + blocks(size[1]).saturating_sub(1) * pitch + blocks(size[0]) * element;
    Some((offset, bytes, pitch, image))
}

impl Recording {
    /// Brings copy source `t` up to date with what the title wrote into its
    /// memory, as before a draw reads it (bypassing the once-per-frame check
    /// so reused staging textures updated mid-frame are never copied stale).
    fn fresh(&mut self, t: &Arc<MetalTexture>) {
        if let Some(staging) = t.refresh_now(crate::frame::current(), &mut self.current.stream) {
            self.current.staging.push(staging);
        }
    }

    /// Uploads a copy destination first if `refresh_untried` / `refresh_viewed`
    /// skipped it while `live_slots == 0` and it was never uploaded, so partial
    /// GPU copies into it never leave sibling CPU-written mips/texels stale once
    /// `gpu_wrote` runs.
    fn fresh_dst_if_skipped(&mut self, t: &Arc<MetalTexture>) {
        if t.skipped_unuploaded() {
            self.end_pass();
            self.fresh(t);
        }
    }

    /// `CopyTextureRegion` on the GPU: texture to texture, buffer rows to a
    /// texture (title memory, read as the GPU runs the copy) and a texture
    /// to buffer rows (written into title memory, which the title reads
    /// after its fence). False if it cannot be (counted): depth and stencil
    /// textures, formats of different texel sizes, regions past a wrap.
    fn copy_region(&mut self, dst: &super::CopyLocation, at: [u32; 3], src: &super::CopyLocation, source_box: Option<[u32; 6]>) -> bool {
        self.copy_region_inner(dst, at, src, source_box, true)
    }

    /// Before a dispatch of `p`: the mask its predecessors wrote is copied, unless `p` writes on into it.
    fn sun_mask_ends(&mut self, p: &crate::pipeline::metal::MetalPipeline) {
        if self.sun_pending.is_some() && !p.stages.first().is_some_and(|s| crate::sun_mask::writes(&s.0.hash)) {
            self.copy_sun_mask();
        }
    }

    /// Records the copy of the pending mask for the made frames.
    fn copy_sun_mask(&mut self) {
        let Some(t) = self.sun_pending.take() else { return };
        self.current.stream.barrier();
        let size = u64::from(t.width) | (u64::from(t.height) << 32);
        self.current.stream.clear_uav(crate::sun_mask::KEEP, t.handle, 0, size, 1, [0; 4]);
        self.current.stream.barrier();
        self.current.keep.push(t);
    }

    /// After a dispatch of `p`: notes the image it wrote if it is one of the title's sun shadow programs.
    fn sun_mask_written(&mut self, p: &crate::pipeline::metal::MetalPipeline) {
        use crate::descriptor::View;
        if !p.stages.first().is_some_and(|s| crate::sun_mask::writes(&s.0.hash)) || !crate::sun_mask::on() {
            return;
        }
        let (slot, offset) = crate::sun_mask::MASK;
        let Some(Root::Table(table)) = self.roots[1].get(usize::from(slot)) else { return };
        let Some(pin) = crate::descriptor::view(table + u64::from(offset) * 4) else { return };
        let placed = crate::descriptor::host::placed_texture(&pin);
        let mask = match placed.as_ref().unwrap_or(&pin) {
            &View::Unordered(r, ..) if r != 0 => r as This,
            _ => return,
        };
        let Some(t) = crate::metal::texture::texture(mask) else { return };
        if t.kind != crate::metal::texture::kind::TWO {
            return;
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| tracing::info!(width = t.width, height = t.height, format = t.format, "metal: the sun shadow mask is kept for made frames"));
        if self.sun_pending.as_ref().is_some_and(|had| had.handle != t.handle) {
            self.copy_sun_mask();
        }
        self.sun_pending = Some(t);
    }

    /// Tracks the hair colour-row lookup textures bound by a hair resolve dispatch.
    fn note_hair_rows(&self, p: &crate::pipeline::metal::MetalPipeline) {
        use crate::descriptor::View;
        let Some((shader, _)) = p.stages.first() else { return };
        crate::hair_rows::note(&shader.hash, || {
            let Some(&Root::Table(table)) = self.roots[1].first() else { return [None; 2] };
            crate::hair_rows::VIEWS_AT.map(|at| {
                let view = crate::descriptor::view(table + at)?;
                let placed = crate::descriptor::host::placed_texture(&view);
                match placed.as_ref().unwrap_or(&view) {
                    &View::Shader(resource, _) if resource != 0 => Some(resource),
                    _ => None,
                }
            })
        });
    }

    /// Reads `bytes` from title memory into segment-owned memory at recording time.
    fn rows_now(&mut self, va: u64, bytes: u64) -> Option<(Handle, u64)> {
        let len = usize::try_from(bytes).ok()?;
        let (buffer, offset, to) = self.current.rect_room(len)?;
        // SAFETY: `rect_room` yields `len` exclusively owned bytes in this segment's arena.
        let to = unsafe { std::slice::from_raw_parts_mut(to, len) };
        crate::host::read_into(va as *const u8, to).then_some((buffer, offset))
    }

    fn copy_region_inner(
        &mut self,
        dst: &super::CopyLocation,
        at: [u32; 3],
        src: &super::CopyLocation,
        source_box: Option<[u32; 6]>,
        bracket: bool,
    ) -> bool {
        self.flush_clears_for(src.resource);
        self.flush_clears_for(dst.resource);
        if !crate::metal::wide_small::on() {
            return self.copy_region_sides(dst, at, src, source_box, bracket, false);
        }
        let wide = |l: &super::CopyLocation| {
            let (t, level, slice, _) = (l.kind == 0).then(|| texture_at(l.resource, l.footprint.offset as u32)).flatten()?;
            t.small_format().is_some().then_some((t, level, slice))
        };
        let sides = [wide(src), wide(dst)];
        let as_they_are = matches!(&sides, [Some((a, ..)), Some((b, ..))] if a.small_format() == b.small_format());
        if as_they_are || sides.iter().all(Option::is_none) {
            return self.copy_region_sides(dst, at, src, source_box, bracket, false);
        }
        self.end_pass();
        self.current.stream.barrier();
        for (t, level, slice) in sides.iter().flatten() {
            if !t.record_small_sync(true, *level, *slice, &mut self.current.stream) {
                return false;
            }
            self.current.keep.push(t.clone());
        }
        let copied = self.copy_region_sides(dst, at, src, source_box, true, true);
        if copied && let Some((t, level, slice)) = &sides[1] {
            self.current.stream.barrier();
            t.record_small_sync(false, *level, *slice, &mut self.current.stream);
            t.gpu_wrote();
            self.current.writes(t);
        }
        self.current.stream.barrier();
        copied
    }

    fn copy_region_sides(
        &mut self,
        dst: &super::CopyLocation,
        at: [u32; 3],
        src: &super::CopyLocation,
        source_box: Option<[u32; 6]>,
        bracket: bool,
        small: bool,
    ) -> bool {
        let texture_at = |resource: This, index: u32| {
            let (t, level, slice, format) = texture_at(resource, index)?;
            let t = if small { t.small_twin().cloned().unwrap_or(t) } else { t };
            Some((t, level, slice, format))
        };
        const FOOTPRINT: u32 = 1;
        let plain = |t: &MetalTexture| !format::has_depth(t.format) && !format::has_stencil(t.format);
        match (src.kind == FOOTPRINT, dst.kind == FOOTPRINT) {
            (false, false) => {
                let (Some((from, level, slice, from_format)), Some((to, to_level, to_slice, to_format))) =
                    (texture_at(src.resource, src.footprint.offset as u32), texture_at(dst.resource, dst.footprint.offset as u32))
                else {
                    return false;
                };
                let from_elem = crate::resource::element(from_format);
                let to_elem = crate::resource::element(to_format);
                // Block-size-matched uncompressed <-> BC copy (e.g. RGBA32_UINT -> BC3):
                // Metal forbids direct texture-to-texture copy between uncompressed and
                // block-compressed formats, so bounce through a pooled GPU buffer.
                if let (Some((fe, fb)), Some((te, tb))) = (from_elem, to_elem)
                    && fe == te
                    && ((fb == 1 && tb == 4) || (fb == 4 && tb == 1))
                    && plain(&from)
                    && plain(&to)
                {
                    let whole = level_size(&from, level);
                    let to_lvl = level_size(&to, to_level);
                    let (origin, src_size, dst_size, bw, bh) = if fb == 1 && tb == 4 {
                        let to_blocks = [
                            to_lvl[0].saturating_sub(at[0]).div_ceil(4),
                            to_lvl[1].saturating_sub(at[1]).div_ceil(4),
                            to_lvl[2].saturating_sub(at[2]),
                        ];
                        let (orig, sz) = region(source_box, whole, whole, [0; 3], to_blocks);
                        let dsz = [
                            (sz[0].saturating_mul(4)).min(to_lvl[0].saturating_sub(at[0])),
                            (sz[1].saturating_mul(4)).min(to_lvl[1].saturating_sub(at[1])),
                            sz[2],
                        ];
                        (orig, sz, dsz, sz[0], sz[1])
                    } else {
                        let room_texels = [
                            to_lvl[0].saturating_sub(at[0]).saturating_mul(4),
                            to_lvl[1].saturating_sub(at[1]).saturating_mul(4),
                            to_lvl[2].saturating_sub(at[2]),
                        ];
                        let (orig, sz) = region(source_box, whole, whole, [0; 3], room_texels);
                        let (bw, bh) = (sz[0].div_ceil(4), sz[1].div_ceil(4));
                        let dsz = [
                            bw.min(to_lvl[0].saturating_sub(at[0])),
                            bh.min(to_lvl[1].saturating_sub(at[1])),
                            sz[2],
                        ];
                        (orig, sz, dsz, bw, bh)
                    };
                    if src_size.contains(&0) || dst_size.contains(&0) {
                        return true;
                    }
                    let row = u64::from(bw) * fe;
                    let image = row * u64::from(bh);
                    let bytes = (image * u64::from(src_size[2])) as usize;
                    let Some(scratch) = crate::metal::metal().and_then(|m| m.blit_scratch(bytes)) else {
                        return false;
                    };
                    self.end_pass();
                    self.invalidate_live_writes(from.handle, None);
                    self.invalidate_live_writes(to.handle, None);
                    self.invalidate_discarded(to.handle);
                    self.fresh(&from);
                    self.fresh_dst_if_skipped(&to);
                    let s = &mut self.current.stream;
                    emit_blit_before(s);
                    s.download(from.handle, level, slice, origin, src_size, scratch, 0, row, image);
                    s.barrier();
                    s.upload(scratch, 0, row, image, to.handle, to_level, to_slice, at, dst_size);
                    emit_blit_after(s);
                    to.gpu_wrote();
                    self.current.writes(&to);
                    self.current.keep.extend([from, to]);
                    self.current.temp_buffers.push(TempBuffer(scratch));
                    return true;
                }
                let whole = level_size(&from, level);
                let (origin, size) = region(source_box, whole, whole, at, level_size(&to, to_level));
                if size.contains(&0) {
                    return true;
                }
                // The depth plane between a depth-stencil texture and a depth
                // texture of the same depth format (D32_FLOAT_S8X24 and
                // D32_FLOAT): Metal copies no texels between two formats, but
                // its blits move a depth-stencil texture's depth plane to and
                // from a buffer, so bounce it through one.
                if from.format != to.format && depth32_pair(from.format, to.format) && depth_plane_copy() {
                    let row = u64::from(size[0]) * 4;
                    let image = row * u64::from(size[1]);
                    let bytes = (image * u64::from(size[2])) as usize;
                    let Some(scratch) = crate::metal::metal().and_then(|m| m.blit_scratch(bytes)) else {
                        return false;
                    };
                    self.end_pass();
                    self.invalidate_live_writes(from.handle, None);
                    self.invalidate_live_writes(to.handle, None);
                    self.invalidate_discarded(to.handle);
                    self.fresh(&from);
                    self.fresh_dst_if_skipped(&to);
                    self.use_depth_twin(&from, crate::metal::texture::DEPTH, false);
                    self.use_depth_twin(&to, crate::metal::texture::DEPTH, true);
                    let s = &mut self.current.stream;
                    emit_blit_before(s);
                    s.download(from.handle, level, slice, origin, size, scratch, 0, row, image);
                    s.barrier();
                    s.upload(scratch, 0, row, image, to.handle, to_level, to_slice, at, size);
                    emit_blit_after(s);
                    to.gpu_wrote();
                    self.current.writes(&to);
                    self.current.keep.extend([from, to]);
                    self.current.temp_buffers.push(TempBuffer(scratch));
                    self.note_texback(dst.resource);
                    return true;
                }
                // Formats that differ but hold texels of one size: through a
                // view of the source in the destination's format.
                let source = if from.format == to.format {
                    from.handle
                } else {
                    let same = from_elem.is_some() && from_elem == to_elem;
                    let slices = if from.kind == 7 { 1 } else { from.depth_or_layers };
                    if !plain(&from) || !plain(&to) {
                        return false;
                    }
                    match same.then(|| from.view((to.format, from.kind, 0, from.mips, 0, slices, 0))).flatten() {
                        Some(v) => v.handle,
                        None => {
                            static LOG_C1: AtomicU64 = AtomicU64::new(0);
                            if LOG_C1.fetch_add(1, Ordering::Relaxed) < 5 {
                                tracing::warn!(from_format, to_format, from_mtl = from.format, to_mtl = to.format, from_w = from.width, from_h = from.height, to_w = to.width, to_h = to.height, same, "metal: copy refused (formats)");
                            }
                            return false;
                        }
                    }
                };
                self.end_pass();
                self.invalidate_live_writes(from.handle, None);
                self.invalidate_live_writes(to.handle, None);
                self.invalidate_discarded(to.handle);
                self.fresh(&from);
                self.fresh_dst_if_skipped(&to);
                self.use_depth_twin(&from, crate::metal::texture::DEPTH, false);
                self.use_depth_twin(&to, crate::metal::texture::DEPTH, true);
                let s = &mut self.current.stream;
                if bracket {
                    emit_blit_before(s);
                }
                s.copy_texture((source, level, slice), origin, size, (to.handle, to_level, to_slice), at);
                if bracket {
                    emit_blit_after(s);
                }
                to.gpu_wrote();
                self.current.writes(&to);
                self.current.keep.extend([from, to]);
                self.note_texback(dst.resource);
                true
            }
            (true, false) => {
                let Some((to, level, slice, _)) = texture_at(dst.resource, dst.footprint.offset as u32) else { return false };
                let f = &src.footprint;
                let Some((base, _)) = crate::resource::buffer_bytes(src.resource) else { return false };
                let extent = [f.width, f.height, f.depth];
                let (origin, size) = region(source_box, extent, extent, at, level_size(&to, level));
                if size.contains(&0) {
                    return true;
                }
                let Some((offset, bytes, pitch, image)) = footprint_span(f, origin, size) else { return false };
                // Texels of another size than memory's (a B4G4R4A4 target made RGBA8) cannot be moved as they are.
                if !plain(&to) || !format::holds_title_texels(to.format, f.format) {
                    return false;
                }
                self.fresh_dst_if_skipped(&to);
                self.invalidate_live_writes(to.handle, None);
                self.invalidate_discarded(to.handle);
                // Snapshot hair colour-row lookup textures at recording time so
                // next-frame CPU overwrites never flash wrong hair colours.
                if crate::hair_rows::read_at_recording(dst.resource as usize)
                    && let Some((buffer, at_byte)) = self.rows_now(base as u64 + offset, bytes)
                {
                    self.end_pass();
                    let s = &mut self.current.stream;
                    emit_blit_before(s);
                    s.upload(buffer, at_byte, pitch, image, to.handle, level, slice, at, size);
                    emit_blit_after(s);
                    to.gpu_wrote();
                    self.current.writes(&to);
                    self.current.keep.push(to);
                    return true;
                }
                let place = crate::metal::memory::translate(base as u64 + offset, bytes);
                if let Some(place) = place.filter(|p| p.left as u64 >= bytes) {
                    self.end_pass();
                    let s = &mut self.current.stream;
                    emit_blit_before(s);
                    s.upload(place.handle, place.offset, pitch, image, to.handle, level, slice, at, size);
                    s.fix_place(0, 1, base as u64 + offset, bytes);
                    emit_blit_after(s);
                } else {
                    let alloc = (bytes as usize).next_multiple_of(65536);
                    let Some(buf) = crate::metal::metal().and_then(|m| m.new_buffer(alloc)) else {
                        return false;
                    };
                    self.end_pass();
                    let s = &mut self.current.stream;
                    emit_blit_before(s);
                    s.upload(buf.handle, 0, pitch, image, to.handle, level, slice, at, size);
                    emit_blit_after(s);
                    self.current.buffer_uploads.push(BufferUpload {
                        src_va: base as u64 + offset,
                        dst_ptr: buf.cpu as *mut u8,
                        len: bytes as usize,
                        handle: buf.handle,
                    });
                }
                to.gpu_wrote();
                self.current.writes(&to);
                self.current.keep.push(to);
                true
            }
            (false, true) => {
                let Some((from, level, slice, _)) = texture_at(src.resource, src.footprint.offset as u32) else { return false };
                let f = &dst.footprint;
                let Some((base, _)) = crate::resource::buffer_bytes(dst.resource) else { return false };
                let whole = level_size(&from, level);
                let (origin, size) = region(source_box, whole, whole, at, [f.width, f.height, f.depth]);
                if size.contains(&0) {
                    return true;
                }
                let Some((offset, bytes, pitch, image)) = footprint_span(f, at, size) else { return false };
                // As for uploads: Metal would write its larger texels past the rows memory has.
                if !plain(&from) || !format::holds_title_texels(from.format, f.format) {
                    return false;
                }
                let place = crate::metal::memory::translate(base as u64 + offset, bytes);
                self.invalidate_live_writes(from.handle, None);
                if let Some(place) = place.filter(|p| p.left as u64 >= bytes) {
                    self.end_pass();
                    self.fresh(&from);
                    let s = &mut self.current.stream;
                    emit_blit_before(s);
                    s.download(from.handle, level, slice, origin, size, place.handle, place.offset, pitch, image);
                    s.fix_place(9, 10, base as u64 + offset, bytes);
                    self.current.gpu_writes.push(((base as u64 + offset) as usize, bytes as usize));
                    emit_blit_after(s);
                } else {
                    let alloc = (bytes as usize).next_multiple_of(65536);
                    let Some(buf) = crate::metal::metal().and_then(|m| m.new_buffer(alloc)) else {
                        return false;
                    };
                    self.end_pass();
                    self.fresh(&from);
                    let s = &mut self.current.stream;
                    emit_blit_before(s);
                    s.download(from.handle, level, slice, origin, size, buf.handle, 0, pitch, image);
                    emit_blit_after(s);
                    self.current.buffer_downloads.push(BufferDownload {
                        dst_va: base as u64 + offset,
                        src_ptr: buf.cpu as *const u8,
                        len: bytes as usize,
                        handle: buf.handle,
                    });
                }
                self.current.keep.push(from);
                true
            }
            (true, true) => false,
        }
    }

    /// `ResolveSubresource`: subresource `src_sub` of multisample texture `src` into `dst_sub` of
    /// single-sample `dst`, in their shared colour format. False where D3D12 has no such resolve either
    /// (integer, depth and stencil formats), or for formats that differ or a source of one sample.
    fn resolve(&mut self, dst: This, dst_sub: u32, src: This, src_sub: u32) -> bool {
        let (Some((from, from_level, from_slice, _)), Some((to, to_level, to_slice, _))) =
            (texture_at(src, src_sub), texture_at(dst, dst_sub))
        else {
            return false;
        };
        if from.samples < 2
            || to.samples != 1
            || from.format != to.format
            || int_type_off(from.format) != 0
            || format::has_depth(from.format)
            || format::has_stencil(from.format)
        {
            return false;
        }
        self.flush_clears_for(src);
        self.flush_clears_for(dst);
        self.end_pass();
        self.invalidate_live_writes(from.handle, None);
        self.invalidate_live_writes(to.handle, None);
        self.invalidate_discarded(to.handle);
        let s = &mut self.current.stream;
        s.barrier();
        s.resolve((from.handle, from_level, from_slice), (to.handle, to_level, to_slice));
        s.barrier();
        to.gpu_wrote();
        self.current.writes(&to);
        self.current.keep.extend([from, to]);
        self.note_texback(dst);
        true
    }

    /// `CopyResource` of two textures: every level and slice the two share.
    fn copy_whole(&mut self, dst: This, src: This) -> bool {
        let (Some(from), Some(to)) = (crate::metal::texture::texture(src), crate::metal::texture::texture(dst)) else {
            return false;
        };
        let (mips, layers) = (from.mips.min(to.mips), if from.kind == 7 { 1 } else { from.depth_or_layers.min(to.depth_or_layers) });
        let location = |resource, index| super::CopyLocation {
            resource,
            kind: 0,
            // A subresource index shares the footprint's first dword.
            footprint: crate::resource::PlacedFootprint { offset: u64::from(index), format: 0, width: 0, height: 0, depth: 0, row_pitch: 0 },
        };
        self.flush_clears_for(src);
        self.flush_clears_for(dst);
        self.end_pass();
        emit_blit_before(&mut self.current.stream);
        let mut all = true;
        for slice in 0..layers {
            for level in 0..mips {
                let (s, d) = (slice * from.mips + level, slice * to.mips + level);
                all &= self.copy_region_inner(&location(dst, d), [0; 3], &location(src, s), None, false);
            }
        }
        emit_blit_after(&mut self.current.stream);
        all
    }
}

extern "system" fn copy_texture_region(
    this: This,
    dst: *const super::CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const super::CopyLocation,
    source_box: *const [u32; 6],
) {
    // SAFETY: the title passes both locations (null tolerated) and a box or null.
    let (Some(dst), Some(src), b) = (unsafe { dst.as_ref() }, unsafe { src.as_ref() }, unsafe { source_box.as_ref() }.copied())
    else {
        return;
    };
    with(this, |r| {
        if !r.copy_region(dst, [x, y, z], src, b) {
            // A copy the GPU path cannot make is dropped: counted, and named
            // for the first 16 and every 1024th after.
            static DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = DROPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 16 || n % 1024 == 0 {
                tracing::warn!(n, dst_kind = dst.kind, src_kind = src.kind, "metal: a texture copy was dropped");
            }
        }
    });
}

extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const super::CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const super::CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    match (crate::resource::buffer_bytes(dst), crate::resource::buffer_bytes(src)) {
        (Some((_, a)), Some((_, b))) => copy_buffer_region(this, dst, 0, src, 0, a.min(b)),
        _ => with(this, |r| {
            let _ = r.copy_whole(dst, src);
        }),
    }
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

extern "system" fn resolve(this: This, dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32) {
    let mut done = false;
    with(this, |r| done = r.resolve(dst, dst_sub, src, src_sub));
    if !done {
        // One Metal cannot make is dropped: the first few are logged, so a run says what the title resolves.
        static DROPPED: AtomicU64 = AtomicU64::new(0);
        let n = DROPPED.fetch_add(1, Ordering::Relaxed);
        if n < 4 || n.is_power_of_two() {
            tracing::warn!(n, format, "metal: a multisample resolve was dropped");
        }
    }
}

extern "system" fn clear_unordered_uint(
    this: This,
    _gpu: u64,
    cpu: u64,
    _resource: This,
    values: *const [u32; 4],
    count: u32,
    rects: *const RECT,
) {
    clear_unordered(this, cpu, values, false, count, rects);
}

extern "system" fn clear_unordered_float(
    this: This,
    _gpu: u64,
    cpu: u64,
    _resource: This,
    values: *const [f32; 4],
    count: u32,
    rects: *const RECT,
) {
    clear_unordered(this, cpu, values.cast(), true, count, rects);
}

/// Converts `ClearUnorderedAccessViewUint` channel values into float bits for
/// non-integer Metal textures. UNORM/SNORM formats copy the low channel bits
/// as normalized values (D3D12 spec), matching Metal's `texture::write(float4)`
/// conversion back to fixed-point storage.
fn uav_uint_clear_words(view_format: u64, vals: [u32; 4]) -> [u32; 4] {
    match view_format {
        format::mtl::A8_UNORM
        | format::mtl::R8_UNORM
        | format::mtl::RG8_UNORM
        | format::mtl::RGBA8_UNORM
        | format::mtl::RGBA8_UNORM_SRGB
        | format::mtl::BGRA8_UNORM
        | format::mtl::BGRA8_UNORM_SRGB => vals.map(|u| ((u & 0xff) as f32 / 255.0).to_bits()),
        format::mtl::R8_SNORM | format::mtl::RG8_SNORM | format::mtl::RGBA8_SNORM => {
            vals.map(|u| (((u as i8) as f32 / 127.0).clamp(-1.0, 1.0)).to_bits())
        }
        format::mtl::R16_UNORM | format::mtl::RG16_UNORM | format::mtl::RGBA16_UNORM => {
            vals.map(|u| ((u & 0xffff) as f32 / 65535.0).to_bits())
        }
        format::mtl::R16_SNORM | format::mtl::RG16_SNORM | format::mtl::RGBA16_SNORM => {
            vals.map(|u| (((u as i16) as f32 / 32767.0).clamp(-1.0, 1.0)).to_bits())
        }
        format::mtl::RGB10A2_UNORM => [
            ((vals[0] & 0x3ff) as f32 / 1023.0).to_bits(),
            ((vals[1] & 0x3ff) as f32 / 1023.0).to_bits(),
            ((vals[2] & 0x3ff) as f32 / 1023.0).to_bits(),
            ((vals[3] & 0x3) as f32 / 3.0).to_bits(),
        ],
        _ => vals.map(|u| (u as f32).to_bits()),
    }
}

fn clear_unordered(this: This, cpu: u64, values: *const [u32; 4], float: bool, count: u32, rects: *const RECT) {
    // SAFETY: four 32-bit values (null tolerated).
    let Some(&vals) = (unsafe { values.as_ref() }) else { return };
    // SAFETY: `count` rects when non-null.
    let rects = if count > 0 && !rects.is_null() { unsafe { std::slice::from_raw_parts(rects, count as usize) } } else { &[] };
    let Some(view) = crate::descriptor::view(cpu) else { return };
    let (buf_target, tex_target) = match &*view {
        crate::descriptor::View::Unordered(res, _, desc) => match crate::resource::buffer_bytes(*res as This) {
            Some((at, len)) => (Some((at as u64, len, *desc)), None),
            None => (None, Some((*res as This, *desc))),
        },
        crate::descriptor::View::Placed(_, res, desc) if res[0] == 1 => {
            let len = u64::from(res[4]) | (u64::from(res[5]) << 32);
            let at = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
            let words: Option<[u32; 10]> = desc[..10].try_into().ok();
            (Some((at, len, words)), None)
        }
        crate::descriptor::View::Placed(..) => match crate::descriptor::host::placed_texture(&view) {
            Some(crate::descriptor::View::Unordered(res, _, desc)) => (None, Some((res as This, desc))),
            _ => (None, None),
        },
        _ => (None, None),
    };
    with_state(this, |r| {
        if let Some((at, len, desc)) = buf_target {
            let (offset, size) = desc.as_ref().map_or((0, len), |d| crate::descriptor::metal::buffer_range(d, true, len));
            if size == 0 {
                return;
            }
            let va = at.saturating_add(offset);
            let Some(place) = r.translate_cached(va, size) else { return };
            let avail = size.min(place.left as u64);
            if avail == 0 {
                return;
            }
            r.end_pass();
            if crate::metal::rt::beside_in(va, avail) || crate::metal::rt::read_beside_in(va, avail) {
                r.current.stream.rt_join();
            }
            let channels: u32 = desc.as_ref().map_or(1, |d| {
                if d[1] != 1 || d[8] & 1 != 0 || d[5] != 0 || d[0] == 0 {
                    1
                } else {
                    match crate::resource::element(d[0]).map(|(b, _)| b) {
                        Some(16) => 4,
                        Some(8) => 2,
                        _ => 1,
                    }
                }
            });
            let v0 = vals[0];
            let byte = (v0 & 0xff) as u8;
            let uniform_byte = v0 == u32::from_ne_bytes([byte; 4]);
            if vals == [0; 4] || (channels == 1 && uniform_byte) {
                r.current.stream.fill(place.handle, place.offset, avail, byte);
                r.current.stream.fix_place(0, 1, va, avail);
            } else {
                let dwords = (avail / 4) as u32;
                if dwords > 0 {
                    note_clear(place.handle, || format!("buffer at {va:#x}, {avail} bytes, offset {:#x} in its span, values {vals:x?}", place.offset));
                    r.current.stream.clear_uav(
                        0,
                        place.handle,
                        place.offset,
                        u64::from(dwords) | (u64::from(channels) << 32),
                        0,
                        vals,
                    );
                    r.current.stream.fix_place(1, 2, va, avail);
                }
            }
            r.current.gpu_writes.push((va as usize, avail as usize));
            return;
        }
        let Some((resource, desc)) = tex_target else { return };
        let t = match desc.map(|d| d[0]) {
            Some(dxgi) if dxgi != 0 => crate::metal::texture::texture_as(resource, dxgi),
            _ => crate::metal::texture::texture(resource),
        };
        let Some(t) = t else { return };
        r.flush_clears_for(resource);
        r.end_pass();
        r.invalidate_live_writes(t.handle, None);
        r.invalidate_discarded(t.handle);
        crate::metal::texture::note_unordered(&t);
        r.current.writes(&t);
        r.note_texback(resource);
        let all = |n: u32, of: u32| if n == u32::MAX || n == 0 { of } else { n };
        let (dxgi, dim, level, first_slice, slice_count, plane) = match desc {
            Some(d) => {
                let w = &d[2..];
                let pl = match d[1] {
                    4 => w[1] as usize,
                    5 => w[3] as usize,
                    _ => 0,
                };
                let (lvl, sl, sls) = match d[1] {
                    3 | 5 | 8 => (w[0], w[1], all(w[2], t.depth_or_layers.saturating_sub(w[1]))),
                    _ => (w[0], 0, 1),
                };
                (d[0], d[1], lvl, sl, sls, pl)
            }
            None => (0, 4, 0, 0, 1, 0),
        };
        let pc = if dxgi == 0 { 0 } else { crate::resource::pc_format(dxgi) };
        // A float clear of a D16 texture's R16_UNORM view: the twin plane it clears is R16_UINT.
        let mut unorm16 = false;
        let (dst_tex, view_format, int_kind) = if format::has_depth(t.format) || format::has_stencil(t.format) {
            let Some(twin) = t.depth_twin() else { return };
            let Some(pt) = twin.planes.get(plane) else { return };
            r.use_depth_twin(&t, crate::metal::texture::TWIN, true);
            unorm16 = float && plane == 0 && twin.is_u16 && (pc == 0 || format::pixel(pc) == format::mtl::R16_UNORM);
            let vf = if plane == 1 {
                format::mtl::R8_UINT
            } else if twin.is_u16 {
                format::mtl::R16_UINT
            } else {
                format::mtl::R32_UINT
            };
            (pt.clone(), vf, Some(false))
        } else {
            if !format::shader_writable(t.format) {
                return;
            }
            let req = if pc == 0 { format::mtl::INVALID } else { format::pixel(pc) };
            let vf = if req != format::mtl::INVALID && format::shader_writable(req) { req } else { t.format };
            let ik = if pc != 0 {
                crate::descriptor::host::integer_format(pc)
            } else {
                match vf {
                    format::mtl::R8_UINT | format::mtl::R16_UINT | format::mtl::R32_UINT | format::mtl::RG8_UINT
                    | format::mtl::RG16_UINT | format::mtl::RG32_UINT | format::mtl::RGBA8_UINT
                    | format::mtl::RGBA16_UINT | format::mtl::RGBA32_UINT | format::mtl::RGB10A2_UINT => Some(false),
                    format::mtl::R8_SINT | format::mtl::R16_SINT | format::mtl::R32_SINT | format::mtl::RG8_SINT
                    | format::mtl::RG16_SINT | format::mtl::RG32_SINT | format::mtl::RGBA8_SINT
                    | format::mtl::RGBA16_SINT | format::mtl::RGBA32_SINT => Some(true),
                    _ => None,
                }
            };
            (t.clone(), vf, ik)
        };
        let level = level.min(dst_tex.mips.saturating_sub(1));
        let is_3d = dst_tex.kind == crate::metal::texture::kind::THREE;
        let max_slices = if is_3d { (dst_tex.depth_or_layers >> level).max(1) } else { dst_tex.depth_or_layers.max(1) };
        // A 3D view (dimension 8) names the W slices it reaches; one with no description reaches all.
        let volume_slices = is_3d && dim == 8;
        if volume_slices && first_slice >= max_slices {
            return;
        }
        let first_slice = if is_3d && !volume_slices { 0 } else { first_slice.min(max_slices.saturating_sub(1)) };
        let avail_slices = max_slices.saturating_sub(first_slice).max(1);
        let view_kind = if is_3d {
            crate::metal::texture::kind::THREE
        } else if matches!(dim, 3 | 5) || slice_count > 1 {
            crate::metal::texture::kind::TWO_ARRAY
        } else {
            crate::metal::texture::kind::TWO
        };
        let view_slices = if view_kind == crate::metal::texture::kind::TWO { 1 } else { slice_count.min(avail_slices).max(1) };
        let (v_sl, v_cnt) = if is_3d { (0, 1) } else { (first_slice, view_slices) };
        let Some(v) = dst_tex.view((view_format, view_kind, level, 1, v_sl, v_cnt, 0)) else { return };
        let mip_w = (dst_tex.width >> level).max(1);
        let mip_h = (dst_tex.height >> level).max(1);
        let base = match view_kind {
            crate::metal::texture::kind::TWO_ARRAY => 4,
            crate::metal::texture::kind::THREE => 7,
            _ => 1,
        };
        let type_off = match int_kind {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        };
        let clear_vals = if unorm16 {
            // `as` saturates and takes NaN to 0, as D3D's float to UNORM conversion does.
            [(f32::from_bits(vals[0]).clamp(0.0, 1.0) * 65535.0 + 0.5) as u32, 0, 0, 0]
        } else if !float && int_kind.is_none() {
            uav_uint_clear_words(view_format, vals)
        } else if let Some(small) = dst_tex.small_format() {
            crate::metal::wide_small::clear_words(small, vals)
        } else {
            vals
        };
        let z = match (is_3d, volume_slices) {
            (true, true) => slice_count.min(avail_slices),
            (true, false) => max_slices,
            _ => view_slices,
        };
        // The bridge's 3D kernels start at the W slice in the mode's high word.
        let mode: u64 = base + type_off;
        let mode = mode | if is_3d { u64::from(first_slice) << 32 } else { 0 };
        note_clear(v.handle, || {
            format!(
                "texture {:#x} {}x{}x{} kind {} format {} mips {}, level {level} slices {v_sl}+{v_cnt}, view format {view_format}, values {clear_vals:x?}, rects {}",
                resource as usize, dst_tex.width, dst_tex.height, dst_tex.depth_or_layers, dst_tex.kind, dst_tex.format, dst_tex.mips, rects.len()
            )
        });
        if rects.is_empty() {
            r.current.stream.clear_uav(
                mode,
                v.handle,
                0,
                u64::from(mip_w) | (u64::from(mip_h) << 32),
                u64::from(z),
                clear_vals,
            );
        } else {
            for rc in rects {
                let x0 = rc.left.max(0) as u32;
                let y0 = rc.top.max(0) as u32;
                let x1 = (rc.right.max(0) as u32).min(mip_w);
                let y1 = (rc.bottom.max(0) as u32).min(mip_h);
                if x1 > x0 && y1 > y0 {
                    r.current.stream.clear_uav(
                        mode,
                        v.handle,
                        u64::from(x0) | (u64::from(y0) << 32),
                        u64::from(x1 - x0) | (u64::from(y1 - y0) << 32),
                        u64::from(z),
                        clear_vals,
                    );
                }
            }
        }
        r.current.keep.push(dst_tex);
        if !Arc::ptr_eq(&t, r.current.keep.last().unwrap()) {
            r.current.keep.push(t);
        }
    });
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    with_state(this, |r| r.current.after.push((address, what, bytes)));
}

/// mac: with `HAYT_METAL_FRAME_LEVELS=2` (the bridge's per-frame counts, which name a UAV clear by the handle it
/// clears): what each handle a UAV clear goes to is, once, so that a clear the counts show on alternate frames can be
/// named.
fn note_clear(handle: u64, what: impl FnOnce() -> String) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<u64>>> = std::sync::Mutex::new(None);
    if !*ON.get_or_init(|| std::env::var("HAYT_METAL_FRAME_LEVELS").as_deref() == Ok("2")) {
        return;
    }
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.get_or_insert_with(Default::default).insert(handle) {
        tracing::info!(handle = format_args!("{handle:#x}"), what = %what(), "metal: a UAV clear's target");
    }
}

extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    defer_write(this, address, Written::Value(u64::from(value)), 4);
}

extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    let what = super::written_kind(value, flags);
    defer_write(this, address, what, 8);
}

fn wait(this: This, wait: ValueWait) {
    let uploads = list_uploads(this);
    with_state(this, |r| {
        if !r.current.stream.is_empty() || !r.current.after.is_empty() || !r.pending_clears.is_empty() || !r.pending_rt.is_empty() {
            r.close_with(uploads);
        }
        r.current.waits.push(wait);
    });
}

extern "system" fn sync(this: This, _flags: u32, _control: u32, _address: u64, _size: u64) {
    static SYNCS: AtomicU64 = AtomicU64::new(0);
    let n = SYNCS.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n == 100 || n == 10_000 {
        tracing::info!(n, "metal: console pipeline sync recorded");
    }
    with_state(this, |r| {
        r.flush_pending_rt_collecting();
        r.flush_pending_clears("sync");
        r.end_pass();
        r.current.stream.barrier();
    });
}

extern "system" fn wait32(this: This, address: u64, comparison: u32, reference: u32, mask: u32, _flags: u32) {
    wait(this, ValueWait { address, bytes: 4, comparison, reference: u64::from(reference), mask: u64::from(mask) });
}

extern "system" fn wait64(this: This, address: u64, comparison: u32, reference: u64, _flags: u32) {
    wait(this, ValueWait { address, bytes: 8, comparison, reference, mask: u64::MAX });
}

extern "system" fn begin_query(this: This, heap: This, kind: u32, index: u32) {
    if kind != 0 {
        return;
    }
    let Some((heap_buf, count)) = crate::query::occlusion_buffer(heap) else {
        return;
    };
    if index >= count {
        return;
    }
    with(this, |r| {
        if r.pending_query_resolves.iter().any(|&(b, _, first, count, _, _)| {
            b == heap_buf && index >= first && index < first.saturating_add(count)
        }) {
            r.end_pass();
        }
        if let Some((prev_buf, prev_idx)) = r.active_occlusion.take()
            && r.pass.is_some()
        {
            r.current.stream.query_end(prev_buf, prev_idx);
        }
        r.active_occlusion = Some((heap_buf, index));
        if r.pass.is_some() {
            r.current.stream.query_begin(heap_buf, index);
        }
    });
}

extern "system" fn end_query(this: This, heap: This, kind: u32, index: u32) {
    if kind != 0 {
        return;
    }
    let Some((heap_buf, count)) = crate::query::occlusion_buffer(heap) else {
        return;
    };
    if index >= count {
        return;
    }
    with(this, |r| {
        if r.pass.is_some() {
            r.current.stream.query_end(heap_buf, index);
        }
        if r.active_occlusion == Some((heap_buf, index)) {
            r.active_occlusion = None;
        }
    });
}

extern "system" fn resolve_queries(this: This, heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64) {
    let Some((at, len)) = crate::resource::buffer_bytes(buffer) else { return };
    if (kind == 0 || kind == 1)
        && count > 0
        && let Some((heap_buf, heap_count)) = crate::query::occlusion_buffer(heap)
        && let Some(end_q) = first.checked_add(count)
        && end_q <= heap_count
    {
        let byte_len = u64::from(count) * 8;
        if let Some(end_off) = offset.checked_add(byte_len)
            && end_off <= len
            && let Some(place) = crate::metal::memory::translate(at as u64 + offset, byte_len)
            && place.left as u64 >= byte_len
        {
            with(this, |r| {
                r.queue_query_resolve(heap_buf, kind, first, count, place.handle, place.offset as u64);
            });
            return;
        }
    }
    // Fallback for timestamps, statistics, or when HAYT_METAL_OCCLUSION is off.
    let (what, bytes) = super::query_value(kind);
    for i in 0..u64::from(count) {
        let address = at as u64 + offset + i * bytes;
        // Written 8 bytes at a time, as the D3D12 path does.
        for piece in 0..bytes / 8 {
            if address + (piece + 1) * 8 <= at as u64 + len {
                defer_write(this, address + piece * 8, if piece == 0 { what } else { Written::Value(0) }, 8);
            }
        }
    }
}

/// The Metal method table: [`super::list_table`]'s, with these in their slots.
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    const METHODS: [(usize, *const ()); 48] = [
        (9, close as *const ()),
        (10, reset as *const ()),
        (12, draw as *const ()),
        (13, draw_indexed as *const ()),
        (14, dispatch as *const ()),
        (15, copy_buffer_region as *const ()),
        (16, copy_texture_region as *const ()),
        (17, copy_resource as *const ()),
        (19, resolve as *const ()),
        (20, topology as *const ()),
        (21, viewports as *const ()),
        (22, scissors as *const ()),
        (23, blend_factor as *const ()),
        (24, stencil_ref as *const ()),
        (25, set_pipeline as *const ()),
        (26, barrier as *const ()),
        (28, begin_query as *const ()),
        (29, end_query as *const ()),
        (30, resolve_queries as *const ()),
        (32, heaps as *const ()),
        (35, compute_table as *const ()),
        (36, graphics_table as *const ()),
        (37, compute_constant as *const ()),
        (38, graphics_constant as *const ()),
        (39, compute_constants as *const ()),
        (40, graphics_constants as *const ()),
        (41, compute_view as *const ()),
        (42, graphics_view as *const ()),
        (43, compute_view as *const ()),
        (44, graphics_view as *const ()),
        (45, compute_view as *const ()),
        (46, graphics_view as *const ()),
        (47, index_buffer as *const ()),
        (48, vertex_buffers as *const ()),
        (50, targets as *const ()),
        (51, clear_dsv as *const ()),
        (52, clear_rtv as *const ()),
        (53, clear_unordered_uint as *const ()),
        (54, clear_unordered_float as *const ()),
        (55, discard_resource as *const ()),
        (59, execute_indirect as *const ()),
        (60, copy_memory as *const ()),
        (68, depth_bounds as *const ()),
        (69, write32 as *const ()),
        (70, write64 as *const ()),
        (71, wait32 as *const ()),
        (72, wait64 as *const ()),
        (78, dispatch_x as *const ()),
    ];
    const MORE: [(usize, *const ()); 8] = [
        (83, copy_texture_region_x as *const ()),
        (84, copy_resource_x as *const ()),
        (98, dispatch_mesh_x as *const ()),
        (127, dispatch_mesh as *const ()),
        (129, sync as *const ()),
        (130, sync as *const ()),
        (137, reset_x as *const ()),
        (146, barrier_groups as *const ()),
    ];
    let mut f = list_table(newer);
    let mut i = 0;
    while i < METHODS.len() + MORE.len() {
        let (slot, method) = if i < METHODS.len() { METHODS[i] } else { MORE[i - METHODS.len()] };
        // 146 (enhanced barriers) is a newer list's own slot; the rest move
        // as `newer_slot` says.
        let at = if slot == 146 { slot } else if newer { super::newer_slot(slot) } else { slot };
        if slot != 146 || newer {
            f[at] = method;
        }
        i += 1;
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::CopyLocation;
    use crate::resource::{PlacedFootprint, buffer_bytes, test_buffer, test_texture, test_texture_flagged, texture_memory};

    #[test]
    fn rt_only_keeps_heap_ray_query_walks_and_drops_unreplaced_walks() {
        assert!(drop_unreplaced_walk(true, true, true, false, false));
        assert!(!drop_unreplaced_walk(true, true, true, false, true));
        assert!(!drop_unreplaced_walk(true, true, true, true, false));
        assert!(!drop_unreplaced_walk(true, true, true, true, true));
        assert!(!drop_unreplaced_walk(false, true, true, false, false));
        assert!(!drop_unreplaced_walk(true, false, true, false, false));
        assert!(!drop_unreplaced_walk(true, true, false, false, false));
    }

    #[test]
    fn stage_constants_keep_offsets_and_clear_reused_words() {
        let mut out = vec![0xff; 512];
        for n in [0, 1, 3, 16, 64, 65, 128] {
            out.truncate(3);
            let words = append_constants(&mut out, n);
            assert_eq!(words.len(), n as usize);
            assert!(words.iter().all(|word| *word == [0; 4]));
            if let Some(last) = words.last_mut() {
                *last = 0x12345678u32.to_le_bytes();
            }
            assert_eq!(&out[..3], &[0xff; 3]);
            assert_eq!(out.len(), 3 + n as usize * 4);
            if n > 0 {
                assert_eq!(&out[out.len() - 4..], &[0x78, 0x56, 0x34, 0x12]);
            }
        }
    }

    /// Resources over one memory share one Metal texture. One made anew for a use its predecessor lacks holds what
    /// they held before, whether the list that writes them is submitted before or after: a render target, a copy's
    /// destination that a later resource renders into, and a texture only uploaded that one renders into.
    #[test]
    fn a_texture_made_anew_for_another_use_keeps_what_was_written() {
        const RENDER_TARGET: u32 = 1;
        const UNORDERED: u32 = 4;
        const RGBA16_FLOAT: u32 = 10;
        const PITCH: u64 = 512;
        const BYTES: usize = 512 * 64;
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED a_texture_made_anew_for_another_use_keeps_what_was_written: no Metal bridge");
            return;
        };
        let mut lost = Vec::new();
        for (late, flags, more, uploaded) in [
            (false, RENDER_TARGET, RENDER_TARGET | UNORDERED, false),
            (true, RENDER_TARGET, RENDER_TARGET | UNORDERED, false),
            (false, 0, RENDER_TARGET, false),
            (true, 0, RENDER_TARGET, false),
            (false, 0, RENDER_TARGET, true),
        ] {
            let source = test_texture(64, 64, RGBA16_FLOAT, 1);
            let (memory, desc) = crate::resource::texture_memory(source).expect("title memory");
            let size = crate::resource::texture_layout(&desc).expect("layout").planes[0].layout.size as usize;
            // SAFETY: the texture's own memory, `size` bytes; nothing reads it yet.
            unsafe { std::ptr::write_bytes(memory as *mut u8, 0x3c, size) };
            let written = test_texture_flagged(64, 64, RGBA16_FLOAT, 1, flags);
            // Uploaded only: filled from its own memory, as the source of a copy.
            let (from, to) = if uploaded {
                let (memory, _) = crate::resource::texture_memory(written).expect("title memory");
                // SAFETY: as above.
                unsafe { std::ptr::write_bytes(memory as *mut u8, 0x3c, size) };
                (written, source)
            } else {
                (source, written)
            };
            let old = crate::metal::texture::texture(written).expect("texture");
            let mut r = Recording::default();
            assert!(r.copy_region(&CopyLocation::whole(to), [0; 3], &CopyLocation::whole(from), None));
            r.close();
            if !late {
                crate::metal::queue::execute_segments(0x7357, &r.done);
            }
            let new = crate::metal::texture::alias(written, RGBA16_FLOAT, more).expect("texture");
            assert!(!Arc::ptr_eq(&old, &new), "made anew");
            crate::metal::queue::execute_segments(0x7357, if late { &r.done } else { &[] });
            crate::metal::memory::wait_for_gpu();
            let seen = m.new_buffer(BYTES).expect("buffer");
            let mut stream = Stream::default();
            stream.download(new.handle, 0, 0, [0; 3], [64, 64, 1], seen.handle, 0, PITCH, BYTES as u64);
            let serial = m.submit(&mut stream).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            // SAFETY: a shared buffer of `BYTES`; the GPU has written it.
            let bytes = unsafe { std::slice::from_raw_parts(seen.cpu as *const u8, BYTES) };
            let wrong = bytes.iter().filter(|&&b| b != 0x3c).count();
            if wrong != 0 {
                lost.push((late, flags, uploaded, wrong));
            }
            m.release(seen.handle);
        }
        assert!(lost.is_empty(), "(submitted late, flags, uploaded only, bytes lost of {BYTES}): {lost:?}");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    }

    /// A texture record with accesses `before` and `after`, both sides compute.
    fn access_record(resource: usize, before: u32, after: u32) -> [u8; 64] {
        let mut r = [0u8; 64];
        r[0..4].copy_from_slice(&0x80u32.to_le_bytes());
        r[4..8].copy_from_slice(&0x80u32.to_le_bytes());
        r[8..12].copy_from_slice(&before.to_le_bytes());
        r[12..16].copy_from_slice(&after.to_le_bytes());
        r[24..32].copy_from_slice(&resource.to_le_bytes());
        r
    }

    /// The textures a group takes out of unordered access, once each: not those that go into it, stay in it or
    /// are let go of.
    #[test]
    fn barrier_groups_name_the_textures_written_unordered() {
        let textures = [
            access_record(0x1000, 0x10, 0x80), // written, then read by shaders
            access_record(0x2000, 0x80, 0x10), // read, then written
            access_record(0x3000, 0x10, 0x10), // written, then written
            access_record(0x4000, 0x10, BARRIER_ACCESS_NO_ACCESS),
            access_record(0x5000, 0x10, 0x20), // written, then a depth target
            access_record(0x1000, 0x10, 0x80),
            access_record(0, 0x10, 0x80),
        ]
        .concat();
        let groups = [
            BarrierGroup { kind: GROUP_BUFFER, count: 1, records: textures.as_ptr() },
            BarrierGroup { kind: GROUP_TEXTURE, count: 7, records: textures.as_ptr() },
            BarrierGroup { kind: GROUP_TEXTURE, count: 0, records: std::ptr::null() },
        ];
        // SAFETY: the records above.
        assert_eq!(unsafe { group_written(&groups) }, [0x1000 as This, 0x5000 as This]);
    }

    /// A depth texture written through its twin is copied from it by the group that takes it out of unordered
    /// access, once; a colour texture has no twin to copy from.
    #[test]
    fn barrier_groups_bring_a_depth_texture_up_to_date() {
        use crate::metal::texture::TWIN;
        if crate::metal::metal().is_none() {
            println!("SKIPPED barrier_groups_bring_a_depth_texture_up_to_date: no Metal bridge (HAYT_METAL_DLL, WINEDLLPATH)");
            return;
        }
        let depth = test_texture(16, 16, 55, 1); // DXGI_FORMAT_D16_UNORM
        let colour = test_texture(16, 16, 28, 1); // DXGI_FORMAT_R8G8B8A8_UNORM
        let records = [access_record(depth as usize, 0x10, 0x80), access_record(colour as usize, 0x10, 0x80)].concat();
        let groups = [BarrierGroup { kind: GROUP_TEXTURE, count: 2, records: records.as_ptr() }];
        // SAFETY: the records above, of live textures.
        let twins = unsafe { group_twins(&groups) };
        let texture = crate::metal::texture::texture(depth).expect("depth metal texture");
        assert_eq!(twins.len(), 1);
        assert!(Arc::ptr_eq(&twins[0].0, &texture) && twins[0].1);

        let mut r = Recording::default();
        r.use_depth_twin(&texture, TWIN, true);
        assert!(r.current.stream.is_empty(), "a write to the twin copies nothing");
        r.use_depth_twin(&twins[0].0, crate::metal::texture::DEPTH, false);
        let copied = r.current.stream.words().len();
        assert!(copied > 0, "the depth texture is behind its twin");
        r.use_depth_twin(&twins[0].0, crate::metal::texture::DEPTH, false);
        assert_eq!(r.current.stream.words().len(), copied, "it is up to date");
    }

    /// Barrier groups as the title builds them: the textures named, once each; a buffer record names no
    /// texture; a global group or a record without a resource is about everything.
    #[test]
    fn barrier_groups_name_their_textures() {
        fn texture_record(resource: usize) -> [u8; 64] {
            let mut r = [0u8; 64];
            // Sync RENDER_TARGET -> COMPUTE_SHADING, Access RENDER_TARGET -> SHADER_RESOURCE.
            r[0..4].copy_from_slice(&0x40u32.to_le_bytes());
            r[4..8].copy_from_slice(&0x80u32.to_le_bytes());
            r[8..12].copy_from_slice(&0x8u32.to_le_bytes());
            r[12..16].copy_from_slice(&0x80u32.to_le_bytes());
            // Layout RENDER_TARGET to SHADER_RESOURCE, every subresource.
            r[16..20].copy_from_slice(&2u32.to_le_bytes());
            r[20..24].copy_from_slice(&6u32.to_le_bytes());
            r[24..32].copy_from_slice(&resource.to_le_bytes());
            r[32..36].copy_from_slice(&u32::MAX.to_le_bytes());
            r
        }
        fn buffer_record(resource: usize) -> [u8; 40] {
            let mut r = [0u8; 40];
            r[0..4].copy_from_slice(&0x80u32.to_le_bytes());
            r[4..8].copy_from_slice(&0x80u32.to_le_bytes());
            r[8..12].copy_from_slice(&0x10u32.to_le_bytes());
            r[12..16].copy_from_slice(&0x80u32.to_le_bytes());
            r[16..24].copy_from_slice(&resource.to_le_bytes());
            r[32..40].copy_from_slice(&u64::MAX.to_le_bytes());
            r
        }
        let textures = [texture_record(0x1000), texture_record(0x2000), texture_record(0x1000)].concat();
        let buffers = [buffer_record(0x3000)].concat();
        let groups = [
            BarrierGroup { kind: GROUP_TEXTURE, count: 3, records: textures.as_ptr() },
            BarrierGroup { kind: GROUP_BUFFER, count: 1, records: buffers.as_ptr() },
            BarrierGroup { kind: GROUP_TEXTURE, count: 0, records: std::ptr::null() },
        ];
        // SAFETY: the records above.
        let (named, records, need_barrier, scope) = unsafe { group_textures(&groups) }.unwrap();
        assert_eq!(named, [0x1000 as This, 0x2000 as This]);
        assert_eq!(records, [3, 1]);
        assert!(need_barrier);
        assert_eq!(scope, (SCOPE_RENDER | SCOPE_DISPATCH) | (SCOPE_DISPATCH << 4) | SCOPE_VIS_DEVICE);

        // Write-after-read (SHADER_RESOURCE -> UNORDERED_ACCESS) in compute needs no device cache flush.
        let mut war = [0u8; 40];
        war[0..4].copy_from_slice(&0x80u32.to_le_bytes());
        war[4..8].copy_from_slice(&0x80u32.to_le_bytes());
        war[8..12].copy_from_slice(&0x80u32.to_le_bytes()); // SHADER_RESOURCE
        war[12..16].copy_from_slice(&0x10u32.to_le_bytes()); // UNORDERED_ACCESS
        war[16..24].copy_from_slice(&0x6000usize.to_le_bytes());
        let war_groups = [BarrierGroup { kind: GROUP_BUFFER, count: 1, records: war.as_ptr() }];
        // SAFETY: the record above.
        let (_, _, war_need, war_scope) = unsafe { group_textures(&war_groups) }.unwrap();
        assert!(war_need);
        assert_eq!(war_scope, SCOPE_DISPATCH | (SCOPE_DISPATCH << 4));

        // Access intersection: ALL_SHADING + RENDER_TARGET narrows before_scope to SCOPE_RENDER only.
        let mut rt_to_cs = [0u8; 64];
        rt_to_cs[0..4].copy_from_slice(&0x1000u32.to_le_bytes()); // ALL_SHADING
        rt_to_cs[4..8].copy_from_slice(&0x80u32.to_le_bytes()); // COMPUTE_SHADING
        rt_to_cs[8..12].copy_from_slice(&0x8u32.to_le_bytes()); // RENDER_TARGET
        rt_to_cs[12..16].copy_from_slice(&0x80u32.to_le_bytes()); // SHADER_RESOURCE
        rt_to_cs[24..32].copy_from_slice(&0x7000usize.to_le_bytes());
        let rt_groups = [BarrierGroup { kind: GROUP_TEXTURE, count: 1, records: rt_to_cs.as_ptr() }];
        // SAFETY: the record above.
        let (_, _, rt_need, rt_scope) = unsafe { group_textures(&rt_groups) }.unwrap();
        assert!(rt_need);
        assert_eq!(rt_scope, SCOPE_RENDER | (SCOPE_DISPATCH << 4) | SCOPE_VIS_DEVICE);

        // NO_ACCESS before with non-zero sync is an aliasing/discard execution barrier, not a no-op.
        assert!(!enhanced_record_is_noop(0x80, 0x80, BARRIER_ACCESS_NO_ACCESS, 0x10));
        assert!(enhanced_record_is_noop(BARRIER_SYNC_NONE, 0x80, BARRIER_ACCESS_NO_ACCESS, 0x10));
        let mut alias = [0u8; 40];
        alias[0..4].copy_from_slice(&0x80u32.to_le_bytes()); // COMPUTE_SHADING
        alias[4..8].copy_from_slice(&0x80u32.to_le_bytes()); // COMPUTE_SHADING
        alias[8..12].copy_from_slice(&BARRIER_ACCESS_NO_ACCESS.to_le_bytes());
        alias[12..16].copy_from_slice(&0x10u32.to_le_bytes()); // UNORDERED_ACCESS
        alias[16..24].copy_from_slice(&0x8000usize.to_le_bytes());
        let alias_groups = [BarrierGroup { kind: GROUP_BUFFER, count: 1, records: alias.as_ptr() }];
        // SAFETY: the record above.
        let (_, _, alias_need, alias_scope) = unsafe { group_textures(&alias_groups) }.unwrap();
        assert!(alias_need);
        assert_eq!(alias_scope, SCOPE_DISPATCH | (SCOPE_DISPATCH << 4) | SCOPE_VIS_DEVICE);

        // RT acceleration-structure barrier (BUILD_RT_AS with RT_AS_READ / SHADER_RESOURCE / UAV) must not drop.
        let mut rt_bar = [0u8; 40];
        rt_bar[0..4].copy_from_slice(&0x80u32.to_le_bytes()); // COMPUTE_SHADING
        rt_bar[4..8].copy_from_slice(&0x80_0000u32.to_le_bytes()); // BUILD_RAYTRACING_ACCELERATION_STRUCTURE
        rt_bar[8..12].copy_from_slice(&0x10u32.to_le_bytes()); // UNORDERED_ACCESS
        rt_bar[12..16].copy_from_slice(&0x80u32.to_le_bytes()); // SHADER_RESOURCE
        rt_bar[16..24].copy_from_slice(&0x9000usize.to_le_bytes());
        let rt_bar_groups = [BarrierGroup { kind: GROUP_BUFFER, count: 1, records: rt_bar.as_ptr() }];
        // SAFETY: the record above.
        let (_, _, rt_bar_need, rt_bar_scope) = unsafe { group_textures(&rt_bar_groups) }.unwrap();
        assert!(rt_bar_need);
        assert_eq!(rt_bar_scope, SCOPE_DISPATCH | (SCOPE_ACCEL << 4) | SCOPE_VIS_DEVICE);

        // Pure read-to-read and SYNC_NONE records need no GPU barrier.
        let mut rar = [0u8; 64];
        rar[0..4].copy_from_slice(&0x80u32.to_le_bytes());
        rar[4..8].copy_from_slice(&0x400u32.to_le_bytes());
        rar[8..12].copy_from_slice(&0x80u32.to_le_bytes()); // SHADER_RESOURCE
        rar[12..16].copy_from_slice(&0x800u32.to_le_bytes()); // COPY_SOURCE
        rar[24..32].copy_from_slice(&0x4000usize.to_le_bytes());
        let mut no_sync = [0u8; 40];
        no_sync[4..8].copy_from_slice(&0x80u32.to_le_bytes());
        no_sync[16..24].copy_from_slice(&0x5000usize.to_le_bytes());
        let noop_groups = [
            BarrierGroup { kind: GROUP_TEXTURE, count: 1, records: rar.as_ptr() },
            BarrierGroup { kind: GROUP_BUFFER, count: 1, records: no_sync.as_ptr() },
        ];
        // SAFETY: the records above.
        let (_, _, noop_need, noop_scope) = unsafe { group_textures(&noop_groups) }.unwrap();
        assert!(!noop_need);
        assert_eq!(noop_scope, 0);
        // COMMON access (0) is treated conservatively as needing a barrier when syncs are non-zero.
        assert!(!enhanced_record_is_noop(0x80, 0x80, 0, 0x80));
        // SYNC_SPLIT begin half is a no-op until the end half.
        assert!(enhanced_record_is_noop(0x80, BARRIER_SYNC_SPLIT, 0x10, 0x80));

        let globals = [0u8; 16];
        let global = [BarrierGroup { kind: 0, count: 1, records: globals.as_ptr() }];
        // SAFETY: as above.
        assert!(unsafe { group_textures(&global) }.is_err());
        let unnamed = texture_record(0);
        let no_resource = [BarrierGroup { kind: GROUP_TEXTURE, count: 1, records: unnamed.as_ptr() }];
        // SAFETY: as above.
        assert!(unsafe { group_textures(&no_resource) }.is_err());
        let unread = [BarrierGroup { kind: GROUP_BUFFER, count: 1, records: std::ptr::null() }];
        // SAFETY: as above.
        assert!(unsafe { group_textures(&unread) }.is_err());
    }

    /// Texture copies as the recorder records them, run on the GPU (under
    /// Wine with the bridge; else SKIPPED): a box of title texture A into B
    /// at an offset (A brought up to date from its memory first), all of B
    /// into title buffer rows, a box of those rows into texture C at an
    /// offset, and all of C into another buffer; every texel checked.
    #[test]
    fn depth_views_name_their_level_and_slice_after_their_flags() {
        // A read-only (flags 1) 2D depth view of mip 0: level 0, not 1.
        assert_eq!(view_level_and_slice(&[1, 40, 3, 1, 0, 0, 0], true), (0, 0));
        // A 2D array depth view: flags 2, mip 1, first slice 3.
        assert_eq!(view_level_and_slice(&[1, 40, 4, 2, 1, 3, 1], true), (1, 3));
        // Its multisample array: first slice 2.
        assert_eq!(view_level_and_slice(&[1, 40, 6, 0, 2, 1, 0], true), (0, 2));
        // Render target views keep theirs: a 2D array (mip 2, slice 5), 3D (mip 0, plane 7).
        assert_eq!(view_level_and_slice(&[1, 28, 5, 2, 5, 1, 0], false), (2, 5));
        assert_eq!(view_level_and_slice(&[1, 28, 8, 0, 7, 1, 0], false), (0, 7));
        assert_eq!(view_level_and_slice(&[0, 0, 0, 3, 3, 3, 3], true), (0, 0), "no description: the whole");
        assert_eq!(smallest((0, 0), (64, 32)), (64, 32));
        assert_eq!(smallest((1280, 720), (640, 1080)), (640, 720));
    }

    #[test]
    fn texture_copies_run_on_the_gpu_between_textures_and_title_memory() {
        let name = "texture_copies_run_on_the_gpu_between_textures_and_title_memory";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (HAYT_METAL_DLL, WINEDLLPATH)");
            return;
        };
        const RGBA8_UNORM: u32 = 28;
        let [a, b, c] = [(); 3].map(|_| test_texture(64, 64, RGBA8_UNORM, 1));
        let (memory, _) = texture_memory(a).expect("title memory");
        // SAFETY: A's 64 x 64 x 4 bytes, linear.
        let texels = unsafe { std::slice::from_raw_parts_mut(memory.cast_mut(), 64 * 64 * 4) };
        for (i, t) in texels.iter_mut().enumerate() {
            *t = (i * 7 % 251) as u8 | 1;
        }
        let rows = [(); 2].map(|_| test_buffer(1 << 16));
        for &buffer in &rows {
            let (at, len) = buffer_bytes(buffer).expect("buffer memory");
            assert_eq!(at as usize % (1 << 16), 0, "64 KiB aligned, as the wrap needs");
            crate::metal::memory::wrap(at as usize, len as usize);
        }
        let footprint = PlacedFootprint { offset: 0, format: RGBA8_UNORM, width: 64, height: 64, depth: 1, row_pitch: 256 };
        let mut r = Recording::default();
        assert!(r.copy_region(&CopyLocation::whole(b), [16, 0, 0], &CopyLocation::whole(a), Some([8, 8, 0, 40, 40, 1])));
        assert!(r.copy_region(&CopyLocation::placed(rows[0], footprint), [0; 3], &CopyLocation::whole(b), None));
        assert!(r.copy_region(&CopyLocation::whole(c), [32, 32, 0], &CopyLocation::placed(rows[0], footprint), Some([0, 0, 0, 32, 32, 1])));
        assert!(r.copy_region(&CopyLocation::placed(rows[1], footprint), [0; 3], &CopyLocation::whole(c), None));
        r.close();
        for segment in &r.done {
            let serial = m.submit_words(segment.stream.words(), 0).expect("the stream decodes");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
        }
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let a_at = |x: usize, y: usize| -> [u8; 4] { texels[(y * 64 + x) * 4..][..4].try_into().unwrap() };
        let b_at = |x: usize, y: usize| if (16..48).contains(&x) && y < 32 { a_at(x - 16 + 8, y + 8) } else { [0; 4] };
        let c_at = |x: usize, y: usize| if x >= 32 && y >= 32 { b_at(x - 32, y - 32) } else { [0; 4] };
        for (buffer, want, what) in [(rows[0], &b_at as &dyn Fn(usize, usize) -> [u8; 4], "B"), (rows[1], &c_at, "C")] {
            let (at, _) = buffer_bytes(buffer).unwrap();
            // SAFETY: the buffer's first 64 rows of 256 bytes; the GPU is done.
            let got = unsafe { std::slice::from_raw_parts(at.cast_const(), 64 * 256) };
            let wrong: Vec<(usize, usize)> =
                (0..64 * 64).map(|i| (i % 64, i / 64)).filter(|&(x, y)| got[y * 256 + x * 4..][..4] != want(x, y)).collect();
            assert!(wrong.is_empty(), "{what}: {} texels wrong, the first at {:?}", wrong.len(), wrong.first());
        }
        for &buffer in &rows {
            crate::metal::memory::unwrap(buffer_bytes(buffer).unwrap().0 as usize, 0);
        }
    }

    #[cfg(hayt_dxc_metal)]
    const ROOT_VIEW: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-root-view.dxil"));

    /// Root views a shader reads through the heap: the user data the
    /// recorder works out for a root SRV and a root UAV (heap indices of
    /// their wraps' raw views in the view heap twin, and the addresses'
    /// offsets there), given to root-view-test.hlsl, which reads 64 dwords
    /// through one and writes them plus one through the other. A root
    /// address no wrap holds reads 0.
    #[cfg(hayt_dxc_metal)]
    #[test]
    fn root_views_read_through_the_heap_find_their_wraps() {
        use hayt_shader::emit::root::{Param, ParamKind, RootLayout, with_root_signature};
        use hayt_shader::emit::{ROOT_SRV_VIEW, ROOT_UAV_VIEW, ROOT_VIEW_OFFSET};
        let name = "root_views_read_through_the_heap_find_their_wraps";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (HAYT_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let layout = RootLayout {
            params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
            samplers: Vec::new(),
            flags: RootLayout::flags_for(true),
        };
        let container = with_root_signature(ROOT_VIEW, &layout.serialize()).expect("container");
        let pipeline = match m.compute_pipeline(&container) {
            Ok(p) => p,
            Err(e) if e.contains("HAYT_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return;
            }
            Err(e) => panic!("pipeline: {e}"),
        };
        let [from, to] = [(); 2].map(|_| test_buffer(1 << 16));
        let at = |b: This| buffer_bytes(b).expect("buffer memory");
        for b in [from, to] {
            crate::metal::memory::wrap(at(b).0 as usize, at(b).1 as usize);
        }
        // SAFETY: the source's 64 KiB.
        let source = unsafe { std::slice::from_raw_parts_mut(at(from).0.cast::<u32>(), 1 << 14) };
        for (k, w) in source.iter_mut().enumerate() {
            *w = 5000 + k as u32;
        }
        let run = |read: u64, write: u64| {
            let mut r = Recording::default();
            r.roots[1] = vec![Root::View(read), Root::View(write)];
            let values = [(0, ROOT_SRV_VIEW), (0, ROOT_VIEW_OFFSET), (1, ROOT_UAV_VIEW), (1, ROOT_VIEW_OFFSET)]
                .map(|(slot, dword)| r.user_value(true, slot, RootType::Descriptor, dword).expect("a value"));
            let arguments: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let heaps = r.heap_handles();
            assert_ne!(heaps.0, 0, "our view heap twin");
            let mut s = Stream::default();
            s.dispatch(pipeline.handle, pipeline.threads, heaps, &arguments, [1, 1, 1]);
            let serial = m.submit(&mut s).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
            assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        };
        let (read, write) = (at(from).0 as u64 + 0x1234 * 4, at(to).0 as u64 + 0x100);
        run(read, write);
        // SAFETY: the target's first 64 KiB; the GPU is done.
        let out = unsafe { std::slice::from_raw_parts(at(to).0.cast::<u32>(), 1 << 14) };
        for i in 0..64 {
            assert_eq!(out[0x40 + i], 5000 + 0x1234 + i as u32 + 1, "dword {i} through the root views");
        }
        // A root address in no wrap reads 0 (through the null pair).
        run(0x10, write + 0x400);
        // SAFETY: as above.
        let out = unsafe { std::slice::from_raw_parts(at(to).0.cast::<u32>(), 1 << 14) };
        assert!(out[0x140..0x180].iter().all(|&w| w == 1), "{:?}", &out[0x140..0x148]);
        for b in [from, to] {
            crate::metal::memory::unwrap(at(b).0 as usize, 0);
        }
        m.release(pipeline.handle);
    }

    #[test]
    fn skipped_probe_activation_clears_only_the_direction_range() {
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED skipped_probe_activation_clears_only_the_direction_range: no Metal bridge");
            return;
        };
        let buffer = test_buffer(1 << 16);
        let (at, len) = buffer_bytes(buffer).expect("buffer memory");
        crate::metal::memory::wrap(at as usize, len as usize);
        // SAFETY: the entire test buffer is idle until submission.
        unsafe { std::ptr::write_bytes(at.cast::<u8>(), 0x5a, len as usize) };
        let mut r = Recording::default();
        let start = at as u64 + 512;
        r.clear_probe_directions(start, 508);
        assert!(r.current.gpu_writes.is_empty());
        r.clear_probe_directions(start, 1024);
        assert_eq!(r.current.gpu_writes, [(start as usize, 1024)]);
        let serial = m.submit(&mut r.current.stream).expect("submit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        // SAFETY: the GPU is done and the wrap is still live.
        let bytes = unsafe { std::slice::from_raw_parts(at.cast::<u8>(), len as usize) };
        assert!(bytes[..512].iter().all(|&v| v == 0x5a));
        assert!(bytes[512..1536].iter().all(|&v| v == 0));
        assert!(bytes[1536..].iter().all(|&v| v == 0x5a));
        crate::metal::memory::unwrap(at as usize, 0);
    }

    /// Verifies blit-based depth-twin sync (twin -> depth/stencil -> twin) for
    /// both `Depth16Unorm` and `Depth32Float_Stencil8`, plus `K_CLEAR_UAV` for
    /// buffers and partial-rect 2D textures on real Apple Silicon Metal hardware.
    #[test]
    fn depth_twin_sync_and_clear_uav_work_on_metal() {
        let name = "depth_twin_sync_and_clear_uav_work_on_metal";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (HAYT_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let test_depth = |dxgi: u32, check_stencil: bool| {
            let res = test_texture(16, 16, dxgi, 1);
            let mt = crate::metal::texture::texture(res).expect("depth metal texture");
            assert_eq!(mt.usage & 2, 0, "depth textures must not request ShaderWrite");
            let twin = mt.depth_twin().expect("depth twin");
            let p0 = &twin.planes[0];
            let (bpp, pattern_u32): (u64, u32) = if twin.is_u16 { (2, 0x7fff) } else { (4, 0.25f32.to_bits()) };
            let bpr = (16 * bpp).next_multiple_of(256);
            let out_d = m.new_buffer((bpr * 16).next_multiple_of(65536) as usize).expect("readback d");
            let out_s = m.new_buffer(65536).expect("readback s");
            let mut s = Stream::default();
            // Fill twin plane 0 (and stencil plane 1) via K_CLEAR_UAV, sync -> depth,
            // zero twin, sync depth -> twin, and download to verify exact round-trip.
            let v0 = p0.view((p0.format, crate::metal::texture::kind::TWO, 0, 1, 0, 1, 0)).expect("v0");
            s.clear_uav(2, v0.handle, 0, 16 | (16 << 32), 1, [pattern_u32, 0, 0, 0]);
            if check_stencil {
                let p1 = &twin.planes[1];
                let v1 = p1.view((p1.format, crate::metal::texture::kind::TWO, 0, 1, 0, 1, 0)).expect("v1");
                s.clear_uav(2, v1.handle, 0, 16 | (16 << 32), 1, [0x5a, 0, 0, 0]);
            }
            s.barrier();
            assert!(mt.record_twin_sync(true, &mut s));
            s.barrier();
            s.clear_uav(2, v0.handle, 0, 16 | (16 << 32), 1, [0, 0, 0, 0]);
            if check_stencil {
                let p1 = &twin.planes[1];
                let v1 = p1.view((p1.format, crate::metal::texture::kind::TWO, 0, 1, 0, 1, 0)).expect("v1");
                s.clear_uav(2, v1.handle, 0, 16 | (16 << 32), 1, [0, 0, 0, 0]);
            }
            s.barrier();
            assert!(mt.record_twin_sync(false, &mut s));
            s.barrier();
            s.download(p0.handle, 0, 0, [0, 0, 0], [16, 16, 1], out_d.handle, 0, bpr, bpr * 16);
            if check_stencil {
                let p1 = &twin.planes[1];
                s.download(p1.handle, 0, 0, [0, 0, 0], [16, 16, 1], out_s.handle, 0, 256, 256 * 16);
            }
            let serial = m.submit(&mut s).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            assert_eq!(m.errors(), 0, "depth twin sync GPU error for dxgi={dxgi}");
            // SAFETY: GPU finished; read first texel of row 0 and row 15.
            unsafe {
                for row in [0usize, 15] {
                    let row_ptr = (out_d.cpu + row * bpr as usize) as *const u8;
                    if twin.is_u16 {
                        let got = u16::from_le_bytes([*row_ptr, *row_ptr.add(1)]);
                        assert_eq!(got, pattern_u32 as u16, "dxgi={dxgi} row {row}");
                    } else {
                        let got = u32::from_le_bytes([*row_ptr, *row_ptr.add(1), *row_ptr.add(2), *row_ptr.add(3)]);
                        assert_eq!(got, pattern_u32, "dxgi={dxgi} row {row}");
                    }
                    if check_stencil {
                        let sp = (out_s.cpu + row * 256) as *const u8;
                        assert_eq!(*sp, 0x5a, "stencil dxgi={dxgi} row {row}");
                    }
                }
            }
            m.release(out_d.handle);
            m.release(out_s.handle);
        };
        test_depth(55, false); // DXGI_FORMAT_D16_UNORM -> Depth16Unorm
        test_depth(20, true);  // DXGI_FORMAT_D32_FLOAT_S8X24_UINT -> Depth32Float_Stencil8

        // Buffer pattern clear via K_CLEAR_UAV (mode 0, 2-channel pattern).
        let buf = m.new_buffer(65536).expect("clear buf");
        let mut s = Stream::default();
        s.clear_uav(0, buf.handle, 0, 16 | (2 << 32), 0, [0x11223344, 0x55667788, 0, 0]);
        let serial = m.submit(&mut s).expect("submit buf clear");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), 0);
        // SAFETY: GPU finished; 16 dwords written.
        let words = unsafe { std::slice::from_raw_parts(buf.cpu as *const u32, 16) };
        for i in 0..16 {
            assert_eq!(words[i], if i % 2 == 0 { 0x11223344 } else { 0x55667788 }, "word {i}");
        }
        m.release(buf.handle);
    }

    /// A new list and its allocator, on the Metal bridge or not.
    fn new_test_list(pipeline: This) -> (This, This) {
        use super::super::{ALLOCATOR_IIDS, LIST_IIDS, create_allocator, create_list};
        let null: This = std::ptr::null();
        let (mut allocator, mut list) = (null, null);
        assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), 0);
        assert_eq!(create_list(null, 0, 0, allocator, pipeline, &LIST_IIDS[0], &mut list), 0);
        (allocator, list)
    }

    fn release_test_list((allocator, list): (This, This)) {
        super::super::list_release(list);
        super::super::allocator_release(allocator);
    }

    /// Closes what `list` recorded and runs it.
    fn run_test_list(m: &crate::metal::Metal, list: This) {
        with_state(list, |r| {
            r.close();
            for segment in &r.done {
                let serial = m.submit_words(segment.stream.words(), 0).expect("the stream decodes");
                assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "the GPU did not finish");
            }
        });
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    }

    /// The 32-bit texels of a slice of mip 0 (or a depth slice of a 3D texture), top row first.
    fn read_texels(m: &crate::metal::Metal, t: &MetalTexture, slice: u32) -> Vec<u32> {
        let (w, h) = (u64::from(t.width), u64::from(t.height));
        let bpr = (w * 4).next_multiple_of(256);
        let out = m.new_buffer((bpr * h).next_multiple_of(65536) as usize).expect("readback");
        let three = t.kind == crate::metal::texture::kind::THREE;
        let mut s = Stream::default();
        s.download(
            t.handle,
            0,
            if three { 0 } else { slice },
            [0, 0, if three { slice } else { 0 }],
            [t.width, t.height, 1],
            out.handle,
            0,
            bpr,
            bpr * h,
        );
        let serial = m.submit(&mut s).expect("submit the download");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        let mut texels = Vec::with_capacity((w * h) as usize);
        for row in 0..h {
            // SAFETY: the GPU is done; the row is inside the buffer.
            texels.extend_from_slice(unsafe { std::slice::from_raw_parts((out.cpu + (row * bpr) as usize) as *const u32, w as usize) });
        }
        m.release(out.handle);
        texels
    }

    /// A clear of a whole target reaches all of it also when the next pass is smaller, its other target
    /// being smaller: a pass's load action clears only what the pass covers.
    #[test]
    fn a_clear_before_a_smaller_pass_clears_all_of_its_target() {
        let name = "a_clear_before_a_smaller_pass_clears_all_of_its_target";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (HAYT_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let null = std::ptr::null();
        for (colour_side, depth_side) in [(512u32, 64u32), (64, 512), (64, 64)] {
            // DXGI R8G8B8A8_TYPELESS and R32G8X24_TYPELESS: of textures that may be read in another
            // format, a pass's load action clears the render area alone.
            let colour = crate::resource::test_texture_flagged(u64::from(colour_side), colour_side, 27, 1, 1);
            let depth = crate::resource::test_texture_flagged(u64::from(depth_side), depth_side, 19, 1, 2);
            let slots = [[0u64; 16]; 2];
            let [rtv, dsv] = [0, 1].map(|i| slots[i].as_ptr() as u64);
            // R8G8B8A8_UNORM and D32_FLOAT_S8X24_UINT views of 2D textures.
            crate::descriptor::create_rtv(null, colour, &[28, 4, 0, 0, 0, 0], rtv);
            crate::descriptor::create_dsv(null, depth, &[20, 3, 0, 0, 0, 0], dsv);
            let list = new_test_list(null);
            clear_rtv(list.1, rtv, &[1.0, 0.0, 0.0, 1.0], 0, null.cast());
            clear_dsv(list.1, dsv, 3, 0.75, 0x5a, 0, null.cast());
            with_state(list.1, |r| {
                r.colors = vec![crate::descriptor::rtv_record(rtv)];
                r.depth = crate::descriptor::dsv_record(dsv);
                assert!(r.pass(false, &mut None), "a pass on both targets");
                r.end_pass();
                assert!(r.pending_clears.is_empty());
            });
            run_test_list(m, list.1);
            let colour = crate::metal::texture::texture(colour).expect("colour target");
            let red = read_texels(m, &colour, 0).iter().position(|&t| t != 0xff00_00ff);
            assert_eq!(red, None, "colour of {colour_side} beside depth of {depth_side}: the first texel not cleared");
            let depth = crate::metal::texture::texture(depth).expect("depth target");
            let far = read_texels(m, &depth, 0).iter().position(|&t| t != 0.75f32.to_bits());
            assert_eq!(far, None, "depth of {depth_side} beside colour of {colour_side}: the first texel not cleared");
            release_test_list(list);
        }
    }

    /// A float clear of a D16 texture's R16_UNORM unordered view stores the value as UNORM, not the
    /// float's low bits.
    #[test]
    fn a_float_clear_of_a_d16_unordered_view_normalizes() {
        let name = "a_float_clear_of_a_d16_unordered_view_normalizes";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (HAYT_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let null = std::ptr::null();
        // DXGI D16_UNORM, and R16_UNORM for its view (dimension 4: 2D).
        let map = test_texture(16, 16, 55, 1);
        let slot = [0u64; 16];
        let uav = slot.as_ptr() as u64;
        crate::descriptor::create_uav(null, map, null, &[56, 4, 0, 0, 0, 0, 0, 0, 0, 0], uav);
        let t = crate::metal::texture::texture(map).expect("depth texture");
        for (value, want) in [(0.5f32, 0x8000u32), (1.0, 0xffff), (0.0, 0), (2.0, 0xffff), (-1.0, 0)] {
            let list = new_test_list(null);
            clear_unordered(list.1, uav, &[value.to_bits(); 4], true, 0, null.cast());
            run_test_list(m, list.1);
            let plane = &t.depth_twin().expect("twin").planes[0];
            assert_eq!(read_texels(m, plane, 0)[0] & 0xffff, want, "a clear to {value}");
            release_test_list(list);
        }
    }

    /// A clear of a 3D texture's unordered view reaches its W slices only.
    #[test]
    fn a_clear_of_a_3d_unordered_view_stays_in_its_slices() {
        let name = "a_clear_of_a_3d_unordered_view_stays_in_its_slices";
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (HAYT_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let null = std::ptr::null();
        // DXGI R32_UINT, 16x16x8, with unordered access; views of dimension 8 (3D) name mip, first W
        // slice and W size.
        let volume = crate::resource::test_texture_shaped(4, (16, 16, 8), 42, 1, 4);
        let t = crate::metal::texture::texture(volume).expect("volume");
        let cleared = |first: u32, size: u32, value: u32| {
            let slot = [0u64; 16];
            let uav = slot.as_ptr() as u64;
            crate::descriptor::create_uav(null, volume, null, &[42, 8, 0, first, size, 0, 0, 0, 0, 0], uav);
            let list = new_test_list(null);
            clear_unordered(list.1, uav, &[value; 4], false, 0, null.cast());
            run_test_list(m, list.1);
            release_test_list(list);
        };
        let slices = || (0..8).map(|z| read_texels(m, &t, z)[0]).collect::<Vec<_>>();
        cleared(0, u32::MAX, 1);
        assert_eq!(slices(), [1; 8], "the whole volume");
        cleared(2, 3, 2);
        assert_eq!(slices(), [1, 1, 2, 2, 2, 1, 1, 1], "slices 2, 3 and 4");
        cleared(6, u32::MAX, 3);
        assert_eq!(slices(), [1, 1, 2, 2, 2, 1, 3, 3], "from slice 6 on");
        cleared(8, 1, 4);
        assert_eq!(slices(), [1, 1, 2, 2, 2, 1, 3, 3], "past the volume");
    }

    #[test]
    fn recording_default_blend_factor_is_ones() {
        assert_eq!(Recording::default().blend, [1.0; 4]);
    }

    #[test]
    fn uav_uint_clear_words_normalizes_unorm_and_snorm_formats() {
        let as_floats = |fmt: u64, vals: [u32; 4]| uav_uint_clear_words(fmt, vals).map(f32::from_bits);
        assert_eq!(
            as_floats(format::mtl::RGBA8_UNORM, [0, 1, 128, 0xffff_ffff]),
            [0.0, 1.0 / 255.0, 128.0 / 255.0, 1.0]
        );
        assert_eq!(
            as_floats(format::mtl::RGBA8_SNORM, [0, 0x7f, 0x80, 0xffff_ffff]),
            [0.0, 1.0, -1.0, -1.0 / 127.0]
        );
        assert_eq!(
            as_floats(format::mtl::RGBA16_UNORM, [0, 1, 32768, 0xffff]),
            [0.0, 1.0 / 65535.0, 32768.0 / 65535.0, 1.0]
        );
        assert_eq!(
            as_floats(format::mtl::RGBA16_SNORM, [0, 0x7fff, 0x8000, 0xffff]),
            [0.0, 1.0, -1.0, -1.0 / 32767.0]
        );
        assert_eq!(
            as_floats(format::mtl::RGB10A2_UNORM, [0, 511, 1023, 1]),
            [0.0, 511.0 / 1023.0, 1.0, 1.0 / 3.0]
        );
        assert_eq!(
            as_floats(format::mtl::RGB10A2_UNORM, [0, 0, 0, 3]),
            [0.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            as_floats(format::mtl::R32_FLOAT, [0, 2, 5, 10]),
            [0.0, 2.0, 5.0, 10.0]
        );
    }

    #[test]
    fn metal_slot_reset_record_close_segments_reuse() {
        let slot = MetalSlot::new(std::ptr::null());
        assert!(slot.segments().is_empty());

        // First recording: open -> record -> close -> publish.
        let done = unsafe {
            slot.with_recording_mut(|r| {
                r.pipeline = 0x1234;
                r.arg_buf.reserve(64);
                r.current.stream.barrier();
                r.close_with(Vec::new());
                r.done.clone()
            })
        };
        assert_eq!(done.len(), 1);
        assert!(slot.segments().is_empty(), "not visible until publish");
        slot.publish(done);
        let first = slot.segments();
        assert_eq!(first.len(), 1);

        // Reset clears published segments while retaining scratch capacity.
        slot.clear_published();
        assert!(slot.segments().is_empty());
        let cap_after_reset = unsafe {
            slot.with_recording_mut(|r| {
                let arg_buf = std::mem::take(&mut r.arg_buf);
                let stage_args = std::mem::take(&mut r.stage_args);
                let mut arg_places = std::mem::take(&mut r.arg_places);
                arg_places.clear();
                *r = Recording {
                    pipeline: 0x5678,
                    arg_buf,
                    arg_places,
                    stage_args,
                    ..Default::default()
                };
                r.arg_buf.capacity()
            })
        };
        assert!(cap_after_reset >= 64);

        // Second recording publishes fresh segments without affecting `first`.
        let done2 = unsafe {
            slot.with_recording_mut(|r| {
                assert_eq!(r.pipeline, 0x5678);
                r.current.stream.barrier();
                r.close_with(Vec::new());
                r.done.clone()
            })
        };
        slot.publish(done2);
        let second = slot.segments();
        assert_eq!(second.len(), 1);
        assert!(!Arc::ptr_eq(&first[0], &second[0]));
    }

    #[test]
    fn metal_slot_concurrent_segments_reads_after_close() {
        let slot = MetalSlot::new(std::ptr::null());
        let done = unsafe {
            slot.with_recording_mut(|r| {
                r.current.stream.barrier();
                r.close_with(Vec::new());
                r.done.clone()
            })
        };
        let expected = Arc::as_ptr(&done[0]) as usize;
        slot.publish(done);

        std::thread::scope(|scope| {
            let slot = &slot;
            let mut handles = Vec::new();
            for _ in 0..4 {
                handles.push(scope.spawn(move || {
                    for _ in 0..64 {
                        let segs = slot.segments();
                        assert_eq!(segs.len(), 1);
                        assert_eq!(Arc::as_ptr(&segs[0]) as usize, expected);
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });
    }

    #[test]
    fn stream_set_pass_store_dont_care_patches_exact_action_words() {
        let mut s = Stream::default();
        let c0 = Attachment { texture: 100, level: 0, slice: 0, load: 1, store: 0 };
        let c1 = Attachment { texture: 101, level: 1, slice: 2, load: 0, store: 0 };
        let dp = Attachment { texture: 200, level: 0, slice: 0, load: 1, store: 0 };
        let st = Attachment { texture: 200, level: 0, slice: 0, load: 2, store: 0 };
        s.pass(&[(c0, [0.1, 0.2, 0.3, 0.4]), (c1, [0.5, 0.6, 0.7, 0.8])], Some((dp, 0.5)), Some((st, 7)), (64, 64), 1, 1);
        let op = s.last_op_index();
        assert!(s.set_pass_store_dont_care(op + 2));
        assert!(!s.set_pass_store_dont_care(op + 2)); // already DontCare
        assert!(s.set_pass_store_dont_care(op + 42));
        assert!(s.set_pass_store_dont_care(op + 46));
        let w = s.words();
        // Load bits preserved, store bit set to 1 on c0, depth, stencil; c1 untouched.
        assert_eq!(w[op + 2], 1 | (1 << 8));
        assert_eq!(w[op + 5 + 2], 0);
        assert_eq!(w[op + 42], 1 | (1 << 8));
        assert_eq!(w[op + 46], 2 | (1 << 8));
        // Clear values untouched.
        assert_eq!(w[op + 43], u64::from(0.5f32.to_bits()));
        assert_eq!(w[op + 47], 7);
    }

    #[test]
    fn decode_barrier_subresources_handles_all_flat_and_ranges() {
        let two = crate::metal::texture::kind::TWO;
        let d32s8 = format::mtl::DEPTH32_FLOAT_STENCIL8;
        let rgba8 = format::mtl::RGBA8_UNORM;

        let all_d = decode_barrier_subresources_spec(d32s8, two, 4, 2, 0, u32::MAX, 0, 0, 0, 0, 0).unwrap();
        assert!(all_d.all);
        assert_eq!(all_d.aspects, ASPECT_DEPTH | ASPECT_STENCIL);
        assert_eq!(all_d.pack_for_stream(), u64::MAX);

        // Flat index for depth/stencil: mip 2, slice 1, plane 1 (stencil) => 2 + 1*4 + 1*8 = 14.
        let st_only = decode_barrier_subresources_spec(d32s8, two, 4, 2, 0, 14, 0, 0, 0, 0, 0).unwrap();
        assert!(!st_only.all);
        assert_eq!((st_only.first_mip, st_only.num_mips, st_only.first_slice, st_only.num_slices, st_only.aspects), (2, 1, 1, 1, ASPECT_STENCIL));

        // Dropped top mip shifts adj mip down; referencing dropped mip 0 returns None.
        assert!(decode_barrier_subresources_spec(rgba8, two, 4, 2, 1, 0, 0, 0, 0, 0, 0).is_none());
        let shifted = decode_barrier_subresources_spec(rgba8, two, 4, 2, 1, 2, 0, 0, 0, 0, 0).unwrap();
        assert_eq!((shifted.first_mip, shifted.num_mips, shifted.first_slice, shifted.num_slices), (1, 1, 0, 1));

        // Explicit range across mips 1..3, slices 0..2 on depth plane 0 only.
        let rng = decode_barrier_subresources_spec(d32s8, two, 4, 2, 0, 1, 2, 0, 2, 0, 1).unwrap();
        assert_eq!((rng.first_mip, rng.num_mips, rng.first_slice, rng.num_slices, rng.aspects), (1, 2, 0, 2, ASPECT_DEPTH));
        assert!(rng.covers(1, 0, 2, ASPECT_DEPTH));
        assert!(!rng.covers(1, 0, 2, ASPECT_STENCIL));
    }

    #[test]
    fn tbdr_live_pass_write_discard_and_invalidation_soundness() {
        let mut r = Recording::default();
        let tex: Handle = 0x1001;
        let all_color = SubresRange { first_mip: 0, num_mips: 0, first_slice: 0, num_slices: 0, aspects: ASPECT_COLOR, all: true };

        // Pass A -> DiscardResource => Pass A store becomes DontCare, Pass B load upgrades to DontCare.
        r.current.stream.pass(&[(Attachment { texture: tex, level: 0, slice: 0, load: 0, store: 0 }, [0.0; 4])], None, None, (16, 16), 1, 1);
        let op_a = r.current.stream.last_op_index();
        r.live_pass_writes.push(LivePassWrite { backing: tex, level: 0, slice: 0, layers: 1, aspect: ASPECT_COLOR, actions_word: op_a + 2 });
        r.current.stream.end_pass();
        r.kill_live_writes(tex, all_color, true, None);
        assert_eq!((r.current.stream.words()[op_a + 2] >> 8) & 0xff, 1);
        assert!(r.consume_discarded(tex, 0, 0, 1, ASPECT_COLOR));
        assert!(!r.consume_discarded(tex, 0, 0, 1, ASPECT_COLOR));

        // Pass C -> readable invalidation (e.g. SHADER_RESOURCE or NO_ACCESS/PRESENT) -> Discard => Pass C KEEPS Store!
        r.current.stream.pass(&[(Attachment { texture: tex, level: 0, slice: 0, load: 0, store: 0 }, [0.0; 4])], None, None, (16, 16), 1, 1);
        let op_c = r.current.stream.last_op_index();
        r.live_pass_writes.push(LivePassWrite { backing: tex, level: 0, slice: 0, layers: 1, aspect: ASPECT_COLOR, actions_word: op_c + 2 });
        r.current.stream.end_pass();
        r.invalidate_live_writes(tex, Some(all_color));
        r.kill_live_writes(tex, all_color, true, None);
        assert_eq!((r.current.stream.words()[op_c + 2] >> 8) & 0xff, 0);

        // Pass D -> Pass E (load=0) -> full clear => Pass D KEEPS Store, Pass E becomes DontCare!
        r.current.stream.pass(&[(Attachment { texture: tex, level: 0, slice: 0, load: 0, store: 0 }, [0.0; 4])], None, None, (16, 16), 1, 1);
        let op_d = r.current.stream.last_op_index();
        r.live_pass_writes.push(LivePassWrite { backing: tex, level: 0, slice: 0, layers: 1, aspect: ASPECT_COLOR, actions_word: op_d + 2 });
        r.current.stream.end_pass();
        r.invalidate_live_writes(tex, Some(SubresRange::single(0, 0, 1, ASPECT_COLOR)));
        r.current.stream.pass(&[(Attachment { texture: tex, level: 0, slice: 0, load: 0, store: 0 }, [0.0; 4])], None, None, (16, 16), 1, 1);
        let op_e = r.current.stream.last_op_index();
        r.live_pass_writes.push(LivePassWrite { backing: tex, level: 0, slice: 0, layers: 1, aspect: ASPECT_COLOR, actions_word: op_e + 2 });
        r.current.stream.end_pass();
        r.kill_live_writes(tex, SubresRange::single(0, 0, 1, ASPECT_COLOR), false, None);
        assert_eq!((r.current.stream.words()[op_d + 2] >> 8) & 0xff, 0);
        assert_eq!((r.current.stream.words()[op_e + 2] >> 8) & 0xff, 1);
    }

    #[test]
    fn tbdr_enhanced_barrier_discard_vs_present_no_access() {
        let mut r = [0u8; 64];
        r[0..4].copy_from_slice(&0u32.to_le_bytes()); // SYNC_NONE
        r[4..8].copy_from_slice(&0x10u32.to_le_bytes()); // SYNC_RENDER_TARGET
        r[8..12].copy_from_slice(&BARRIER_ACCESS_NO_ACCESS.to_le_bytes());
        r[12..16].copy_from_slice(&0x8u32.to_le_bytes()); // ACCESS_RENDER_TARGET
        r[16..20].copy_from_slice(&BARRIER_LAYOUT_UNDEFINED.to_le_bytes());
        r[20..24].copy_from_slice(&1u32.to_le_bytes());
        r[24..32].copy_from_slice(&0x1234usize.to_le_bytes());
        let g = [BarrierGroup { kind: GROUP_TEXTURE, count: 1, records: r.as_ptr() }];
        // SAFETY: one valid 64-byte record.
        let (_, events, _, need_bar, _) = unsafe { group_texture_events(&g) }.unwrap();
        assert!(!need_bar); // SYNC_NONE => GPU barrier filtered
        assert_eq!(events.len(), 1);
        assert!(events[0].is_discard); // LAYOUT_UNDEFINED MUST still fire discard!

        // NO_ACCESS with non-UNDEFINED layout (e.g. PRESENT=2) and no DISCARD flag MUST NOT be treated as discard!
        r[12..16].copy_from_slice(&BARRIER_ACCESS_NO_ACCESS.to_le_bytes());
        r[16..20].copy_from_slice(&1u32.to_le_bytes());
        r[20..24].copy_from_slice(&2u32.to_le_bytes());
        let (_, events2, _, _, _) = unsafe { group_texture_events(&g) }.unwrap();
        assert_eq!(events2.len(), 1);
        assert!(!events2[0].is_discard);
        assert!(!events2[0].is_only_target_write);
    }

    #[test]
    fn record_qos_parse_and_slot_claim() {
        assert_eq!(parse_record_qos(None, false), RecordQosMode::Off);
        assert_eq!(parse_record_qos(None, true), RecordQosMode::Off);
        assert_eq!(parse_record_qos(Some("0"), true), RecordQosMode::Off);
        assert_eq!(parse_record_qos(Some(" off "), true), RecordQosMode::Off);
        assert_eq!(parse_record_qos(Some("false"), true), RecordQosMode::Off);
        assert_eq!(parse_record_qos(Some("no"), true), RecordQosMode::Off);
        assert_eq!(parse_record_qos(Some("1"), false), RecordQosMode::TieredQos);
        assert_eq!(parse_record_qos(Some(" TRUE "), false), RecordQosMode::TieredQos);
        assert_eq!(parse_record_qos(Some("yes"), false), RecordQosMode::TieredQos);
        assert_eq!(parse_record_qos(Some("on"), false), RecordQosMode::TieredQos);
        assert_eq!(parse_record_qos(Some("mid"), true), RecordQosMode::TieredQos);
        assert_eq!(parse_record_qos(Some("18"), true), RecordQosMode::Precedence(18));
        assert_eq!(parse_record_qos(Some("30"), false), RecordQosMode::Precedence(30));
        assert_eq!(parse_record_qos(Some("31"), false), RecordQosMode::Off);
        assert_eq!(parse_record_qos(Some("-5"), false), RecordQosMode::Off);
        assert_eq!(parse_record_qos(Some("ui"), false), RecordQosMode::UserInteractive);
        assert_eq!(parse_record_qos(Some(" INTERACTIVE "), true), RecordQosMode::UserInteractive);
        assert_eq!(parse_record_qos(Some("unknown"), true), RecordQosMode::Off);
        assert_eq!(parse_record_qos(Some("unknown"), false), RecordQosMode::Off);

        let counter = std::sync::atomic::AtomicU32::new(0);
        assert_eq!(claim_record_qos_slot(&counter, 2), Some(0));
        assert_eq!(claim_record_qos_slot(&counter, 2), Some(1));
        assert_eq!(claim_record_qos_slot(&counter, 2), None);
        assert_eq!(counter.load(Ordering::Relaxed), 2);
        assert_eq!(execute_target_for(RecordQosMode::Off), None);
        assert_eq!(execute_target_for(RecordQosMode::TieredQos), Some(ExecuteQosTarget::QosRel(-3)));
        assert_eq!(execute_target_for(RecordQosMode::Precedence(14)), Some(ExecuteQosTarget::Precedence(20)));
        assert_eq!(execute_target_for(RecordQosMode::Precedence(22)), Some(ExecuteQosTarget::Precedence(24)));
        assert_eq!(execute_target_for(RecordQosMode::UserInteractive), None);
    }

    #[test]
    fn deferred_seen_deduplicates_and_resets() {
        let mut rec = Recording::default();
        assert_eq!(rec.deferred_seen[0][0], u32::MAX);
        for &(idx, at) in &[(10u32, 0x100u64), (10, 0x100), (74, 0x200), (74, 0x200), (10, 0x100)] {
            let seen = &mut rec.deferred_seen[0][(idx as usize) & 63];
            if *seen != idx {
                *seen = idx;
                rec.deferred_slots[0].push((idx, at));
            }
        }
        assert_eq!(rec.deferred_slots[0], vec![(10, 0x100), (74, 0x200), (10, 0x100)]);
        rec.deferred_slots[0].clear();
        rec.deferred_seen[0] = [u32::MAX; 64];
        let seen = &mut rec.deferred_seen[0][10 & 63];
        if *seen != 10 {
            *seen = 10;
            rec.deferred_slots[0].push((10, 0x300));
        }
        assert_eq!(rec.deferred_slots[0], vec![(10, 0x300)]);
    }

    #[test]
    fn append_constants_zero_fills_all_sizes() {
        for dwords in (0..=20).chain([32]) {
            let mut buf = vec![0xA5u8; 7];
            let chunk = append_constants(&mut buf, dwords);
            assert_eq!(chunk.len(), dwords as usize);
            assert!(chunk.iter().all(|w| *w == [0u8; 4]), "dwords={dwords}");
            assert_eq!(&buf[..7], &[0xA5u8; 7], "prefix corrupted for dwords={dwords}");
            assert_eq!(buf.len(), 7 + dwords as usize * 4);
        }
    }

    #[test]
    fn occlusion_query_resolves_batch_until_end_pass() {
        let mut r = Recording::default();
        r.pass = Some(PassKey { colors: [None; 8], depth: None, no_target_size: (64, 64) });
        r.queue_query_resolve(10, 0, 0, 1, 20, 0);
        r.queue_query_resolve(10, 0, 1, 2, 20, 8);
        assert!(r.pass.is_some(), "query resolve must not end the active render pass");
        assert_eq!(r.pending_query_resolves.len(), 2);
        r.end_pass();
        assert!(r.pending_query_resolves.is_empty());
        assert!(r.pass.is_none());
    }
}
