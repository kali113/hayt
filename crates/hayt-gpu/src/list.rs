//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Vec<std::sync::Arc<Upload>>>,
    /// mac: the `HAYT_AB` side (`crate::ab`) taken at creation and at
    /// each reset, which every host list it records into takes
    /// (`crate::host::HostList::ab`): a list is recorded on one side.
    #[cfg(windows)]
    ab: std::sync::atomic::AtomicBool,
    /// mac: what the list recorded for Metal (`HAYT_GPU=metal`, [`metal`]).
    /// Lock-free while open; closed segments are published under a mutex on `Close`.
    #[cfg(windows)]
    metal: metal::MetalSlot,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);



















/// mac: at a list's creation or reset, the `HAYT_AB` side now
/// (`crate::ab`): the list records on it until its next reset, and so does
/// the host list it starts in (the later ones take it in [`next_segment`]).
#[cfg(windows)]
fn take_side(list: &List) {
    let b = crate::ab::side();
    list.ab.store(b, std::sync::atomic::Ordering::Relaxed);
}





pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    let list = Box::new(List {
        object: if crate::device::newer() {
            Object::new(&METAL_NEWER_LIST_FUNCTIONS)
        } else {
            Object::new(&METAL_LIST_FUNCTIONS)
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        #[cfg(windows)]
        ab: false.into(),
        #[cfg(windows)]
        metal: metal::MetalSlot::new(pipeline),
    });
    #[cfg(windows)]
    take_side(&list);
    let hr = object::hand_out(LIST, list, iid, &LIST_IIDS, out);
    if hr == S_OK {
        if crate::mask_count::on() {
            // SAFETY: hand_out wrote the new list to out on success.
            crate::mask_count::reset(unsafe { *out }, pipeline);
        }
        crate::pipeline::bound(pipeline);
    }
    hr
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}



/// A transition barrier between two read-only states (diagnostics: such a
/// barrier on a buffer orders nothing, but still becomes a global UAV
/// barrier). A transition has the subresource and the state before packed
/// in `second` (low, high 32 bits) and the state after in `last`. States
/// are the PC bits (the console's compression hints are higher); common
/// (none) is not counted, as it may stand for a write the title promoted
/// from.
#[cfg(any(all(windows, feature = "diagnostics"), test))]
fn read_only_transition(b: &Barrier) -> bool {
    // Vertex and constant buffer, index buffer, depth read, non-pixel and
    // pixel shader resource, indirect argument, copy source, resolve
    // source, ray tracing acceleration structure read, shading rate source.
    const READ_ONLY: u32 =
        0x1 | 0x2 | 0x20 | 0x40 | 0x80 | 0x200 | 0x800 | 0x2000 | 0x40_0000 | 0x100_0000;
    const PC: u32 = 0x01ff_ffff;
    let read_only = |state: u32| {
        let state = state & PC;
        state != 0 && state & !READ_ONLY == 0
    };
    b.kind == 0 && read_only((b.second >> 32) as u32) && read_only(b.last as u32)
}








/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}


#[cfg(test)]
impl CopyLocation {
    /// A placed footprint in `resource` (tests).
    pub(crate) fn placed(resource: This, footprint: crate::resource::PlacedFootprint) -> Self {
        Self { resource, kind: 1, footprint }
    }
    /// Subresource 0 of `resource` (tests).
    pub(crate) fn whole(resource: This) -> Self {
        Self { resource, kind: 0, footprint: crate::resource::PlacedFootprint::new(0, 0, 0, 0, 0) }
    }
}

/// Texture read backs since the last frame-rate line: how many, bytes
/// (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) static READ_BACKS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Buffer footprint to texture copies since the last frame-rate line: how
/// many, bytes, and how many of them were larger than a scratch chunk (a
/// buffer of their own; the rest take the list's scratch) (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) static FOOTPRINT_UPLOADS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// (texture, buffer) pairs read back so far, each logged once (diagnostics).
#[cfg(feature = "diagnostics")]
static READ_BACK_PAIRS: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());




#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}





/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}




/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};





/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer). Both arguments are 32-bit (the console SDK's
/// `AllocateFromCommandAllocatorX`, `cargo xtask gdk-slots`): the high
/// halves of their registers are whatever the caller left there.
extern "system" fn allocate_upload(this: This, size: u32, alignment: u32) -> *mut u8 {
    let align = (alignment as usize).max(16);
    let Some(len) = (size as usize).checked_add(align) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let Some(block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).push(std::sync::Arc::new(block));
    at
}

/// Pooled wrapped upload blocks on Metal (`(at, len)` and total pooled bytes)
/// so `AllocateFromCommandAllocatorX` does not churn `VirtualAlloc2` or Metal
/// residency sets every frame.
#[cfg(windows)]
static METAL_UPLOAD_POOL: std::sync::Mutex<(Vec<(usize, usize)>, usize)> =
    std::sync::Mutex::new((Vec::new(), 0));

/// Memory [`allocate_upload`] hands out, zeroed, freed when the list is
/// reset. On Windows it lies in [4 GiB, 2^40), where translated shaders
/// find title memory by address (`crate::memory`; the console's GPU
/// addresses have 40 bits), and is a buffer of its own to the host copies
/// (`crate::shadow`), so its copy is exactly it.
pub(crate) struct Upload {
    #[cfg(windows)]
    at: usize,
    #[cfg(windows)]
    len: usize,
    #[cfg(not(windows))]
    block: Vec<u8>,
}

impl Upload {
    #[cfg(windows)]
    fn new(len: usize) -> Option<Upload> {
        use windows_sys::Win32::System::Memory::{
            MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER, MEM_RESERVE,
            MemExtendedParameterAddressRequirements, PAGE_READWRITE, VirtualAlloc2,
        };
        let on_metal = crate::metal::on();
        let alloc_len = if on_metal { len.next_multiple_of(1 << 16) } else { len };
        if on_metal {
            let reused = {
                let mut pool = METAL_UPLOAD_POOL.lock().unwrap_or_else(|e| e.into_inner());
                let pos = pool
                    .0
                    .iter()
                    .position(|&(_, plen)| plen >= alloc_len && plen <= alloc_len.saturating_mul(4));
                pos.map(|idx| {
                    let (at, plen) = pool.0.swap_remove(idx);
                    pool.1 = pool.1.saturating_sub(plen);
                    (at, plen)
                })
            };
            if let Some((at, plen)) = reused {
                // SAFETY: exclusive ownership of our pooled upload block (`plen >= alloc_len >= len`).
                unsafe { std::ptr::write_bytes(at as *mut u8, 0, len) };
                UPLOADS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                UPLOADS[1].fetch_add(plen as u64, std::sync::atomic::Ordering::Relaxed);
                return Some(Upload { at, len: plen });
            }
        }
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let mut requirements = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: (1usize << 32) as *mut _,
            HighestEndingAddress: ((1usize << 40) - 1) as *mut _,
            Alignment: 0,
        };
        let mut parameter = MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
        // Watched like the title's pools: copies take only written pages.
        // SAFETY: a fresh allocation; the parameter points at `requirements`,
        // which outlives the call.
        let at = unsafe {
            VirtualAlloc2(
                std::ptr::null_mut(),
                std::ptr::null(),
                alloc_len,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
                &mut parameter,
                1,
            )
        } as usize;
        if at == 0 {
            return None;
        }
        crate::shadow::register(at, at as u64, alloc_len as u64);
        if on_metal {
            crate::metal::memory::wrap(at, alloc_len);
            crate::metal::pages::name_buffer(at as u64, alloc_len as u64);
        }
        UPLOADS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        UPLOADS[1].fetch_add(alloc_len as u64, std::sync::atomic::Ordering::Relaxed);
        Some(Upload { at, len: alloc_len })
    }

    #[cfg(not(windows))]
    fn new(len: usize) -> Option<Upload> {
        Some(Upload {
            block: vec![0; len],
        })
    }

    fn start(&self) -> *mut u8 {
        #[cfg(windows)]
        return self.at as *mut u8;
        #[cfg(not(windows))]
        return self.block.as_ptr().cast_mut();
    }
}

#[cfg(windows)]
impl Drop for Upload {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        UPLOADS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        UPLOADS[1].fetch_sub(self.len as u64, std::sync::atomic::Ordering::Relaxed);
        if crate::metal::on() {
            const MAX_BLOCK: usize = 4 << 20;
            const MAX_POOL: usize = 64 << 20;
            if self.len <= MAX_BLOCK {
                let mut pool = METAL_UPLOAD_POOL.lock().unwrap_or_else(|e| e.into_inner());
                if pool.1 + self.len <= MAX_POOL {
                    pool.0.push((self.at, self.len));
                    pool.1 += self.len;
                    return;
                }
            }
            crate::metal::memory::unwrap(self.at, self.len);
        }
        crate::shadow::unregister(self.at, self.at as u64);
        // Not guarded any more: memory allocated here next is new.
        crate::watch::title_memory_remapped(self.at, self.len);
        // SAFETY: our allocation; lists that still use its copy hold that.
        unsafe { VirtualFree(self.at as *mut _, 0, MEM_RELEASE) };
    }
}

// SAFETY: plain memory, handed out once.
#[cfg(windows)]
unsafe impl Send for Upload {}

/// Live list upload blocks and their bytes (the statistics).
#[cfg(windows)]
pub(crate) static UPLOADS: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth bounds, depth order and shading rate hints): any
/// arguments, nothing returned. Never inlined: an optimized build would
/// otherwise give each code unit its own copy, so the tables and the test
/// that checks them would hold different addresses for it.
#[inline(never)]
extern "system" fn ignored_state(_: This) {}


/// The pixel shader depth order: ignored. mac: its raw arguments logged with
/// `HAYT_DEPTH_TOUCH_LOG=1` (`crate::depth_touch`).
#[inline(never)]
extern "system" fn depth_order(this: This, first: u64, second: u64) {
    if crate::depth_touch::on() {
        crate::depth_touch::raw(crate::depth_touch::Kind::DepthOrder, this, first, second);
    }
}

/// `OMSetSampleMaskX(mask)`, 0x470 in newer lists (the console SDK's
/// name): a sample mask over a quad of pixels. shortcut: ignored (every
/// sample written; see [`NEWER_METHODS`]). mac: its argument logged with
/// `HAYT_DEPTH_TOUCH_LOG=1` (`crate::depth_touch`), counted per list
/// with the draws under it with `HAYT_MASK_COUNT=1` (`crate::mask_count`),
/// and masks that leave samples out counted with `HAYT_SYNC_CENSUS=1`.
#[inline(never)]
extern "system" fn sample_mask_x(this: This, mask: u64) {
    if crate::mask_count::on() {
        crate::mask_count::mask(this, mask);
    }
    if crate::depth_touch::on() {
        crate::depth_touch::raw(crate::depth_touch::Kind::Method470, this, mask, 0);
    }
    if mask != u64::MAX {
        crate::sync_census::note(crate::sync_census::Site::SampleMask, mask as u32, (mask >> 32) as u32, 0, 0);
    }
}


/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
#[cfg(windows)]
mod state {


}

/// Without a host GPU every draw state call is ignored.
#[cfg(not(windows))]
mod state {
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) use super::draw as dispatch_mesh;
    pub(super) use super::draw as dispatch_mesh_x;
    pub(super) use super::ignored_state as blend_factor;
    pub(super) use super::ignored_state as clear_unordered_float;
    pub(super) use super::ignored_state as clear_unordered_uint;
    pub(super) use super::ignored_state as compute_constant;
    pub(super) use super::ignored_state as compute_constants;
    pub(super) use super::ignored_state as compute_table;
    pub(super) use super::ignored_state as compute_view;
    pub(super) use super::ignored_state as graphics_constant;
    pub(super) use super::ignored_state as graphics_constants;
    pub(super) use super::ignored_state as graphics_table;
    pub(super) use super::ignored_state as graphics_view;
    pub(super) use super::ignored_state as heaps;
    pub(super) use super::ignored_state as index_buffer;
    pub(super) use super::ignored_state as scissors;
    pub(super) use super::ignored_state as stencil_ref;
    pub(super) use super::ignored_state as targets;
    pub(super) use super::ignored_state as topology;
    pub(super) use super::ignored_state as vertex_buffers;
    pub(super) use super::ignored_state as viewports;
}


/// mac: [`count_draw`] and [`count_dispatch`] of all a list recorded.
#[cfg(windows)]
fn count_recorded(draws: u64, dispatches: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if draws != 0 {
        DRAWS.fetch_add(draws, Relaxed);
        TITLE_DRAWS.fetch_add(draws, Relaxed);
    }
    if dispatches != 0 {
        DISPATCHES.fetch_add(dispatches, Relaxed);
    }
}

/// mac: a draw recorded into `list`, for `HAYT_MASK_COUNT=1`
/// (`crate::mask_count`).
#[cfg(windows)]
fn count_masked(list: This) {
    if crate::mask_count::on() {
        crate::mask_count::draw(list);
    }
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: dropped until their shaders translate (decision 0007).
#[cfg(not(windows))]
extern "system" fn draw(_: This) {
}


#[cfg(not(windows))]
extern "system" fn dispatch(_: This) {
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TITLE_DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// Cumulative draws recorded by the title (used under `HAYT_GPU=metal`
/// where D3D12's `draw::drawn()` stays 0).
#[cfg(windows)]
pub(crate) fn title_draws() -> u64 {
    TITLE_DRAWS.load(std::sync::atomic::Ordering::Relaxed)
}




/// What a 64-bit bottom-of-pipe write with `flags` stores: flag 1 the GPU
/// timestamp, flag 2 the system timestamp, else `value`.
fn written_kind(value: u64, flags: u32) -> Written {
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    }
}

/// What a resolved query of `kind` stores, and its size.
#[cfg(windows)]
fn query_value(kind: u32) -> (Written, u64) {
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    }
}


/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 8] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (33, ignored_state as *const ()),             // 0x108 compute root signature
    (34, ignored_state as *const ()),             // 0x110 graphics root signature
    (73, depth_order as *const ()),               // 0x248 pixel shader depth order
    (124, ignored_state as *const ()),            // 0x3e0 shading rate
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 1] = [
    (99, driver_hint as *const ()),                 // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// The title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (the title builds them). 0x470 `(u64)`,
/// called from the title's state flush: the console SDK's header
/// names it `OMSetSampleMaskX`, a sample mask over a quad of pixels
/// (`cargo xtask gdk-slots`). shortcut: ignored, so every sample is
/// written; that is wrong only for a mask that leaves some out.
const NEWER_METHODS: [(usize, *const ()); 2] = [
    (142, sample_mask_x as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
#[cfg(windows)]
static METAL_LIST_FUNCTIONS: Table<160> = Table(metal::table(false));
#[cfg(windows)]
static METAL_NEWER_LIST_FUNCTIONS: Table<160> = Table(metal::table(true));
#[cfg(not(windows))]
static METAL_LIST_FUNCTIONS: Table<160> = Table(list_table(false));
#[cfg(not(windows))]
static METAL_NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));

#[cfg(windows)]
pub(crate) mod metal;

#[cfg(all(test, windows))]
pub(crate) fn has_newer_table(list: This) -> bool {
    // SAFETY: one of our lists; its first field is the table. The device
    // tests can switch layouts, so use this list's table.
    let table = unsafe { *list.cast::<*const *const ()>() };
    table == METAL_NEWER_LIST_FUNCTIONS.0.as_ptr()
}

/// Whether a command list object is a direct list recorded for native Metal.
///
/// # Safety
/// `list` is a live command list object.
#[cfg(windows)]
pub(crate) unsafe fn is_direct_metal(list: This) -> bool {
    // SAFETY: every list object starts with its vtable pointer.
    let table = unsafe { list.cast::<*const *const ()>().read() };
    (table == METAL_LIST_FUNCTIONS.0.as_ptr() || table == METAL_NEWER_LIST_FUNCTIONS.0.as_ptr())
        // SAFETY: verified to be one of our lists above.
        && unsafe { (*list.cast::<List>()).kind } == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use tracing::{Event, Metadata, Subscriber, span};

    #[cfg(windows)]
    #[test]
    fn native_metal_sample_mask_recording() {
        const TEST: &str = "list::tests::native_metal_sample_mask_recording";
        const CHILD: &str = "HAYT_TEST_NATIVE_MASK_CHILD";
        let Some(enabled) = std::env::var_os(CHILD) else {
            // The backend and diagnostic switches are cached for the process.
            for enabled in ["1", "0"] {
                let child = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", TEST, "--nocapture"])
                    .env(CHILD, enabled)
                    .env("HAYT_GPU", "metal")
                    .env("HAYT_MASK_COUNT", enabled)
                    .env("HAYT_METAL_DLL", "?:\\no-metal-bridge.dll")
                    .output()
                    .unwrap();
                assert!(
                    child.status.success() && String::from_utf8_lossy(&child.stdout).contains("1 passed"),
                    "HAYT_MASK_COUNT={enabled}: {}\n{}",
                    String::from_utf8_lossy(&child.stdout),
                    String::from_utf8_lossy(&child.stderr)
                );
            }
            return;
        };

        use std::io::{self, Write};
        struct Capture(Arc<std::sync::Mutex<Vec<u8>>>);
        impl Write for Capture {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.0.lock().unwrap().write(bytes)
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let output = Arc::new(std::sync::Mutex::new(Vec::new()));
        let buffer = output.clone();
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_writer(move || Capture(buffer.clone()))
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            let null: This = std::ptr::null();
            let newer = guid(0x5405c344, 0xd457, 0x444e, [0xb4, 0xdd, 0x23, 0x66, 0xe4, 0x5a, 0xee, 0x39]);
            let mut device = null;
            assert_eq!(crate::device::create(null.cast(), &crate::device::CHECKED_VERSION, &newer, &mut device), S_OK);
            let mut allocator = null;
            assert_eq!(create_allocator(device, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);

            #[repr(C)]
            struct GraphicsDesc {
                root: This,
                stages: [(*const u8, usize); 5],
            }
            let pipeline = |bytes: &[u8]| {
                let mut desc = GraphicsDesc { root: null, stages: [(null.cast(), 0); 5] };
                desc.stages[1] = (bytes.as_ptr(), bytes.len());
                let mut out = null;
                let desc = std::ptr::from_ref(&desc).cast();
                assert_eq!(crate::pipeline::create_graphics(device, desc, &PAGEABLE_IIDS[0], &mut out), S_OK);
                out
            };
            let initial_bytes = b"mask counter synthetic initial pixel shader";
            let updated_bytes = b"mask counter synthetic updated pixel shader";
            let initial = pipeline(initial_bytes);
            let updated = pipeline(updated_bytes);
            let list = |pso| {
                let mut out = null;
                assert_eq!(create_list(device, 0, 0, allocator, pso, &LIST_IIDS[1], &mut out), S_OK);
                // SAFETY: successful creation returned a live list whose first field is its table.
                let table = unsafe { *out.cast::<*const *const ()>() };
                assert_eq!(table, METAL_NEWER_LIST_FUNCTIONS.0.as_ptr());
                out
            };
            let (a, b) = (list(initial), list(null));
            let release = |o| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
            let mask = slot::<extern "system" fn(This, u64)>(a, 0x470);
            let draw = slot::<extern "system" fn(This, u32, u32, u32, u32)>(a, 12 * 8);
            let indexed = slot::<extern "system" fn(This, u32, u32, u32, i32, u32)>(a, 13 * 8);
            let mesh = slot::<extern "system" fn(This, u32, u32, u32)>(a, newer_slot(127) * 8);
            let mesh_x = slot::<extern "system" fn(This, u32, u64, u64, u64)>(a, newer_slot(98) * 8);
            let dispatch = slot::<extern "system" fn(This, u32, u32, u32)>(a, 14 * 8);
            let dispatch_x = slot::<extern "system" fn(This, u32, u32, u32, u32)>(a, newer_slot(78) * 8);
            let set_pipeline = slot::<extern "system" fn(This, This)>(a, 25 * 8);
            let reset = slot::<extern "system" fn(This, This, This) -> HRESULT>(a, 10 * 8);
            let reset_x = slot::<extern "system" fn(This, This, This, u32) -> HRESULT>(a, newer_slot(137) * 8);
            let topology = slot::<extern "system" fn(This, u32)>(a, 20 * 8);
            let indirect = slot::<extern "system" fn(This, This, u32, This, u64, This, u64)>(
                a, newer_slot(59) * 8,
            );

            const HALF: u64 = 0xffff_0000_0000_ffff;
            mask(a, HALF);
            topology(a, 17); // Rectangle-list entry, no translated geometry in this fixture.
            draw(a, 3, 1, 0, 0);
            draw(b, 3, 1, 0, 0); // Unset, independent of a.
            set_pipeline(a, updated);
            indexed(a, 3, 1, 0, 0, 0);
            mesh(a, 1, 1, 1);
            mesh_x(a, 1, 0, 0, 0);
            dispatch(a, 1, 1, 1);
            dispatch_x(a, 1, 1, 1, 0);

            #[repr(C)]
            struct SignatureDesc {
                stride: u32,
                count: u32,
                arguments: *const [u32; 4],
                nodes: u32,
            }
            for kinds in [&[0][..], &[1], &[10], &[2], &[105], &[99], &[2, 0], &[]] {
                let args: Vec<_> = kinds.iter().map(|&kind| [kind, 0, 0, 0]).collect();
                let desc = SignatureDesc { stride: 32, count: args.len() as u32, arguments: args.as_ptr(), nodes: 0 };
                let mut signature = null;
                assert_eq!(
                    crate::signature::create(device, std::ptr::from_ref(&desc).cast(), null, &object::IUNKNOWN, &mut signature),
                    S_OK
                );
                // No GPU resource is needed. The record count is not the diagnostic count.
                indirect(a, signature, 37, null, 0, null, 0);
                assert_eq!(release(signature), 0);
            }

            assert_eq!(reset(a, allocator, null), S_OK);
            // `a` recorded with the initial PSO until here. Release it before the draws that follow, to catch
            // reliance on its raw address.
            assert_eq!(release(initial), 0);
            draw(a, 3, 1, 0, 0);
            mask(a, HALF);
            draw(a, 3, 1, 0, 0); // A null initial PSO clears the previous hash.
            mask(a, crate::mask_count::FULL);
            draw(a, 3, 1, 0, 0);
            assert_eq!(reset_x(a, allocator, updated, 0), S_OK);
            draw(a, 3, 1, 0, 0);
            mask(a, HALF);
            draw(a, 3, 1, 0, 0);
            crate::mask_count::log(2.0);
            draw(a, 3, 1, 0, 0); // The window resets, the list mask and PSO do not.
            crate::mask_count::log(1.0);

            for o in [a, b, updated, allocator] {
                assert_eq!(release(o), 0);
            }
        });
        let output = String::from_utf8(Arc::try_unwrap(output).unwrap().into_inner().unwrap()).unwrap();
        let lines: Vec<_> = output.lines().filter(|line| line.contains("HAYT_MASK_COUNT:")).collect();
        if enabled == "0" {
            assert!(!output.contains("HAYT_MASK_COUNT"), "{output}");
        } else {
            assert_eq!(lines.len(), 2, "{output}");
            let initial = blake3::hash(b"mask counter synthetic initial pixel shader").to_hex();
            let updated = blake3::hash(b"mask counter synthetic updated pixel shader").to_hex();
            assert!(lines[0].contains("0x470 2.0 calls/frame, 2 values"), "{}", lines[0]);
            assert!(lines[0].contains("0xffffffffffffffff 0.5 calls 2.0 draws"), "{}", lines[0]);
            assert!(lines[0].contains("0xffff00000000ffff 1.5 calls 4.5 draws"), "{}", lines[0]);
            assert!(lines[0].contains("4.5 of 6.5 draws/frame under non-full masks, 1.5 before"), "{}", lines[0]);
            assert!(lines[0].contains(&format!("{}/- 3.5, -/- 0.5, {}/- 0.5", &updated[..16], &initial[..16])),
                "{}", lines[0]);
            assert!(lines[1].contains("0x470 0.0 calls/frame, 0 values"), "{}", lines[1]);
            assert!(lines[1].contains("1.0 of 1.0 draws/frame under non-full masks, 0.0 before"), "{}", lines[1]);
            assert!(lines[1].ends_with(&format!("{}/- 1.0", &updated[..16])), "{}", lines[1]);
        }
    }

    struct PipelineBinds(Arc<AtomicUsize>);

    impl Subscriber for PipelineBinds {
        fn enabled(&self, metadata: &Metadata<'_>) -> bool {
            metadata.is_event()
                && metadata.target() == "hayt_gpu::pipeline"
                && metadata.fields().field("pipeline").is_some()
                && metadata.fields().field("frame").is_some()
        }

        fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
            unreachable!()
        }

        fn record(&self, _: &span::Id, _: &span::Record<'_>) {}
        fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}
        fn enter(&self, _: &span::Id) {}
        fn exit(&self, _: &span::Id) {}

        fn event(&self, event: &Event<'_>) {
            if self.enabled(event.metadata()) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    #[test]
    fn lists_bind_the_initial_pipeline_on_creation() {
        use crate::pipeline::{ComputeHead, create_compute};

        // A synthetic compute description matching the public ABI.
        #[repr(C)]
        struct ComputeDesc {
            root: This,
            code: *const u8,
            size: usize,
        }

        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let desc = ListDesc {
            kind: 0,
            flags: 0,
            nodes: 0,
            barrier_batch: 0,
        };
        let bytes = [0xa5, 0xb6, 0xc7];
        let compute = ComputeDesc {
            root: null,
            code: bytes.as_ptr(),
            size: bytes.len(),
        };
        let compute = std::ptr::from_ref(&compute).cast::<ComputeHead>();
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        let binds = Arc::new(AtomicUsize::new(0));
        let subscriber = tracing::Dispatch::new(PipelineBinds(binds.clone()));

        tracing::dispatcher::with_default(&subscriber, || {
            for console in [false, true] {
                let create = |pipeline, out| {
                    if console {
                        create_list_x(null, &desc, allocator, pipeline, &LIST_IIDS[1], out)
                    } else {
                        create_list(null, 0, 0, allocator, pipeline, &LIST_IIDS[1], out)
                    }
                };
                let mut pipeline = null;
                let mut list = null;
                assert_eq!(
                    create_compute(null, compute, &PAGEABLE_IIDS[0], &mut pipeline),
                    S_OK
                );
                let before = binds.load(Ordering::Relaxed);

                assert_eq!(create(null, &mut list), S_OK);
                assert_eq!(binds.load(Ordering::Relaxed), before);
                assert_eq!(release(list), 0);

                assert_eq!(create(pipeline, &mut list), S_OK);
                assert_eq!(binds.load(Ordering::Relaxed), before + 1);
                // The Metal recording too: a list may draw before any Reset or SetPipelineState.
                #[cfg(windows)]
                assert_eq!(metal::recorded_pipeline(list), pipeline as usize);
                assert_eq!(release(list), 0);
                assert_eq!(release(pipeline), 0);
            }
        });
        assert_eq!(release(allocator), 0);
    }

    /// A title buffer of `bytes` bytes.
    #[cfg(windows)]
    fn title_buffer(bytes: u32) -> This {
        let desc: [u32; 14] = [1, 0, 0, 0, bytes, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
        let properties = [1u32, 0, 0, 0, 0];
        let mut out = std::ptr::null();
        let iid = guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]);
        let made = crate::resource::create_committed(
            std::ptr::null(),
            properties.as_ptr().cast(),
            0,
            desc.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(made, S_OK);
        out
    }












}
