//! mac: the calls into `hayt_metal.so`, the unix side of the Metal
//! backend (built with the stub DLL by tools/macos/build-metal-bridge.sh).
//!
//! Wine loads the stub `hayt_metal.dll` as a builtin DLL and binds the
//! library to it, when the library's folder is on `WINEDLLPATH`. The stub
//! has to be found first: by its full path in `HAYT_METAL_DLL`, else
//! beside hayt.exe (Wine does not search `WINEDLLPATH` for a builtin it
//! is asked for by name). `NtQueryVirtualMemory` with class 1000 gives the
//! library's handle, and ntdll's `__wine_unix_call` (or Wine 12's
//! `*__wine_unix_call_dispatcher`) runs entry `code` of its
//! `__wine_unix_call_funcs` with `args`.
//!
//! The argument structs below hold only 64-bit words and byte arrays, so
//! Win64 and SysV lay them out alike. They must match the library's; [`ABI`]
//! is checked at [`Call::Init`].

use std::ffi::c_void;

#[cfg(windows)]
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};

/// The library's version of the entries, structs and stream commands;
/// raised with any change (bridge/metal/bridge-config.h has the same).
pub const ABI: u64 = hayt_metal_proto::config::BRIDGE_ABI_VERSION;

/// The library's entries, by their index in `__wine_unix_call_funcs`.
#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub enum Call {
    Init = 0,
    Nop = 1,
    Layer = 2,
    Present = 3,
    Wrap = 4,
    Release = 5,
    Pipeline = 6,
    Submit = 7,
    Wait = 8,
    Texture = 9,
    Sampler = 10,
    Region = 11,
    Graphics = 12,
    Depth = 13,
    View = 14,
    BufferView = 15,
    NewBuffer = 16,
    Resident = 17,
    Panel = 18,
    ThreadQos = 19,
    Memory = 20,
    Placed = 21,
    Structure = 22,
    PollMouse = 23,
    FlushArchive = 24,
    DualSense = 25,
    ArchiveStats = 26,
    VmRemap = 27,
    VmDetach = 28,
    HostMemory = 29,
    HdrDisplay = 30,
    Configure = 31,
    WindowDisplay = 32,
    PinMemory = 33,
    /// Many handles released in one call (entry 34).
    ReleaseBatch = 34,
    /// Always-on anti-lag (entry 35).
    AntiLag = 35,
    /// macOS does not read ahead in an open file (entry 36).
    ReadAheadOff = 36,
    /// The heaps of streamed textures emptied one by one (entry 37).
    HeapEmpty = 37,
    /// How long each encoder took and whose work was in it (entry 38, measuring only).
    QueueOverlap = 38,
}

/// `queue_overlap`'s (entry 38, `bridge/metal/queue-overlap.h` says what the fields hold by `op`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct QueueOverlapArgs {
    pub op: u64,
    pub at: u64,
    pub count: u64,
    pub id: u64,
    pub now: u64,
    pub lost: u64,
    pub ok: u64,
    pub text: [u8; 256],
}

impl QueueOverlapArgs {
    pub fn new(op: u64, at: u64, count: u64) -> Self {
        QueueOverlapArgs { op, at, count, id: 0, now: 0, lost: 0, ok: 0, text: [0; 256] }
    }
}

/// `heap_empty`'s (entry 37, `bridge/metal/heap-empty.h` says what the fields hold by `op`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct HeapEmptyArgs {
    pub op: u64,
    pub list: u64,
    pub count: u64,
    pub unused: u64,
    pub below: u64,
    pub heap: u64,
    pub used: u64,
    pub total: u64,
    pub total_used: u64,
}

/// `anti_lag`'s (index 35, [`crate::anti_lag::Told`]), all times in ns. `tick`: until the clock's tick, below 0 once it is
/// over. `apart` 0: there is none.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct AntiLagArgs {
    pub what: u64,
    pub picture: u64,
    pub ago: u64,
    pub tick: i64,
    pub apart: u64,
    pub slack: u64,
}

/// Entry 26 (`archive_stats`): binary archive and Metal 4 / Metal 3 compiler summary.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct ArchiveStatsArgs {
    pub flush: u64,
    pub enabled: u64,
    pub hits: u64,
    pub misses: u64,
    pub shards_loaded: u64,
    pub shards_written: u64,
    pub add_failures: u64,
    pub save_failures: u64,
    pub rename_failures: u64,
    pub compiler_mtl4: u64,
}

/// Alias `[src, src + size)` onto `[target, target + size)` in this task (`vm_remap`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct VmRemapArgs {
    pub target: u64,
    pub src: u64,
    pub size: u64,
    pub flags: u64,
    pub ok: u64,
    pub kr: u64,
    pub out_addr: u64,
}

/// Detach `[target, target + size)` back to fresh anonymous RW pages (`vm_detach`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct VmDetachArgs {
    pub target: u64,
    pub size: u64,
    pub ok: u64,
}

/// macOS host memory counters via `sysctlbyname` (`host_memory`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct HostMemoryArgs {
    pub ok: u64,
    pub total: u64,
    pub level: u64,
    pub has_compressor: u64,
    pub compressor: u64,
    pub has_swap: u64,
    pub swap: u64,
}

/// The most displays `window_display` op 1 lists.
pub const SCREENS: usize = 8;

/// One display returned by `window_display` op 1: CGDirectDisplayID, built-in flag,
/// primary flag, desktop rectangle (points, signed values in the low 32 bits of each
/// word), scale and refresh rate in thousandths, variable-refresh flag, UUID, and name.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ScreenInfo {
    pub display_id: u64,
    pub builtin: u64,
    pub main: u64,
    pub x: u64,
    pub y: u64,
    pub width: u64,
    pub height: u64,
    pub scale_milli: u64,
    pub refresh_milli: u64,
    pub variable: u64,
    pub uuid: [u8; 40],
    pub name: [u8; 64],
}

impl Default for ScreenInfo {
    fn default() -> Self {
        ScreenInfo {
            display_id: 0,
            builtin: 0,
            main: 0,
            x: 0,
            y: 0,
            width: 0,
            height: 0,
            scale_milli: 0,
            refresh_milli: 0,
            variable: 0,
            uuid: [0; 40],
            name: [0; 64],
        }
    }
}

/// Entry 32 (`window_display`): `op` 0 controls native fullscreen (`native`: 0 keep, 1 leave,
/// 2 enter) and menu bar / Dock visibility (`bars`: 0 keep, 1 restore, 2 hide), returning last
/// observed AppKit window state (`seen`, `native_now`, `busy`, `capable`). `op` 1 enumerates
/// active displays into `screens` (`count`) without requiring a Metal device/layer; `op` 2
/// reads only `epoch`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WindowDisplayArgs {
    pub native: u64,
    pub bars: u64,
    pub seen: u64,
    pub native_now: u64,
    pub busy: u64,
    pub capable: u64,
    pub ok: u64,
    pub op: u64,
    pub epoch: u64,
    pub count: u64,
    pub screens: [ScreenInfo; SCREENS],
}

impl Default for WindowDisplayArgs {
    fn default() -> Self {
        WindowDisplayArgs {
            native: 0,
            bars: 0,
            seen: 0,
            native_now: 0,
            busy: 0,
            capable: 0,
            ok: 0,
            op: 0,
            epoch: 0,
            count: 0,
            screens: [ScreenInfo::default(); SCREENS],
        }
    }
}

const _: () = assert!(
    size_of::<ScreenInfo>() == 10 * 8 + 104
        && size_of::<WindowDisplayArgs>() == 10 * 8 + SCREENS * 184
);

/// `poll_mouse`'s: the AppKit mouse look's input since the last call: relative motion
/// and scroll summed, `buttons` held or pressed since (bit 0 left, 1 right, 2 middle), whether the cursor is captured;
/// the click's Force Touch pressure (`HAYT_TRACKPAD_PRESSURE`): last `pressure` 0..1 and `stage`, `pressure_seen`
/// 1 once the click held had a pressure event, `pressure_capable` 1 when its mouse down came from a pressure device
/// (a Force Touch trackpad; a plain mouse sends none). `ok` 0 until the window's monitor is in.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct PollMouseArgs {
    pub dx: f64,
    pub dy: f64,
    pub scroll_y: f64,
    pub pressure: f64,
    pub buttons: u64,
    pub captured: u64,
    pub stage: u64,
    pub pressure_seen: u64,
    pub pressure_capable: u64,
    pub ok: u64,
}

/// `structure`'s (`HAYT_METAL_RT`, `super::rt`): Metal acceleration structures. `op` 0:
/// the sizes of the `count` descriptions at `descs` ([`RtDesc`] each); 1: a structure of
/// `size` bytes, resident, its handle and resource ID. `ok` stays 0 on a device with no ray
/// tracing.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct StructureArgs {
    pub op: u64,
    pub count: u64,
    pub descs: u64,
    pub size: u64,
    pub ok: u64,
    pub handle: u64,
    pub resource_id: u64,
}

/// One structure to size: a bottom level of `count` geometries (the address of
/// `super::stream::RtGeometry` words in `geometries`), or a top level (`top` 1) of at most
/// `count` indirect instances. `usage` is `MTLAccelerationStructureUsage`. Out: the
/// structure's bytes, its build's scratch and a refit's scratch.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct RtDesc {
    pub top: u64,
    pub count: u64,
    pub geometries: u64,
    pub usage: u64,
    pub size: u64,
    pub scratch: u64,
    pub refit_scratch: u64,
}

/// `panel`'s: one of the layer's own panels to draw over every picture
/// presented, or an option changed while the title runs
/// (`crate::overlay::mac`, `crate::live`; the entry's comment in
/// tools/macos/build-metal-bridge.sh says what each `op` reads).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct PanelArgs {
    pub op: u64,
    pub slot: u64,
    pub width: u64,
    pub height: u64,
    pub pitch: u64,
    pub pixels: u64,
    pub place: u64,
    pub inset: u64,
    pub value: u64,
    pub ok: u64,
}

/// `memory`'s: the device's memory as the governor asks for it once a frame
/// (`super::governor`). In: `target`, what the layer aims to stay under (0:
/// none; above it the library gives its empty heaps back), and `detail`,
/// whether the pools are counted too. Out: what the device has allocated,
/// the working set macOS recommends, the bytes of empty heaps given back
/// since the start and, with `detail`, each pool's size and use (texture,
/// render-target and buffer heaps) and the residency set's allocated size.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct MemoryArgs {
    pub target: u64,
    pub detail: u64,
    pub allocated: u64,
    pub working_set: u64,
    pub pruned: u64,
    pub tex: u64,
    pub tex_used: u64,
    pub rt: u64,
    pub rt_used: u64,
    pub buf: u64,
    pub buf_used: u64,
    pub resident: u64,
}

/// `placed`'s: the title's alias pool as a placement heap
/// (`super::poolheap`). `op` 0: the size and alignment a private texture of
/// the description takes in a heap; 1: a placement heap of `size` bytes; 2:
/// a texture of the description in `heap` at `offset`; 3 to 7: `super::direct`'s
/// (`bridge/metal/direct-textures.h` says what the fields hold).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct PlacedArgs {
    pub op: u64,
    pub heap: u64,
    pub offset: u64,
    pub size: u64,
    pub align: u64,
    pub kind: u64,
    pub format: u64,
    pub width: u64,
    pub height: u64,
    pub depth: u64,
    pub layers: u64,
    pub levels: u64,
    pub samples: u64,
    pub usage: u64,
    pub ok: u64,
    pub handle: u64,
    pub resource_id: u64,
}

/// Request to page-align `mlock` (`op = 0`) or `munlock` (`op = 1`) host memory (`pin_memory`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct PinMemoryArgs {
    pub op: u64,
    pub addr: u64,
    pub len: u64,
    pub ok: u64,
    pub err: u64,
}

/// Request to set the calling Darwin thread's QoS class and optional Mach
/// real-time time-constraint policy (`set_thread_qos`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct ThreadQosArgs {
    pub qos_class: u64,
    pub relative: u64,
    pub rt_period_ns: u64,
    pub rt_comp_ns: u64,
    pub rt_constraint_ns: u64,
    pub ok: u64,
    pub qos_rc: u64,
    pub rt_kr: u64,
}

/// A shared, untracked Metal buffer (`make_buffer`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct NewBufferArgs {
    pub len: u64,
    pub ok: u64,
    pub handle: u64,
    pub gpu: u64,
    pub cpu: u64,
}

/// A typed buffer view: a texture buffer over a buffer (`make_buffer_view`).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct BufferViewArgs {
    pub buffer: u64,
    pub offset: u64,
    pub width: u64,
    pub format: u64,
    pub bytes_per_texel: u64,
    pub ok: u64,
    pub handle: u64,
    pub resource_id: u64,
}

/// A texture view: format, `MTLTextureType`, levels and slices, and a
/// swizzle (`MTLTextureSwizzle` per channel in bytes 0-3; 0: identity).
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct ViewArgs {
    pub texture: u64,
    pub format: u64,
    pub kind: u64,
    pub level: u64,
    pub levels: u64,
    pub slice: u64,
    pub slices: u64,
    pub swizzle: u64,
    pub ok: u64,
    pub handle: u64,
    pub resource_id: u64,
}

#[repr(C)]
pub struct InitArgs {
    pub abi: u64,
    pub ok: u64,
    /// PE words the library writes: the last serial finished, and the count
    /// of command buffers that ended in an error.
    pub completion: u64,
    pub errors: u64,
    /// A PE word the library adds each command buffer's GPU time to (ns).
    pub gpu_ns: u64,
    pub max_buffer: u64,
    pub working_set: u64,
    pub unified: u64,
    pub max_samplers: u64,
    /// Bit 0: archive read-only (`HAYT_METAL_ARCHIVE_WRITE=0`); bit 1: offline prebuild mode.
    pub flags: u64,
    /// Host architecture flags: bit 0 = native arm64, bit 1 = Rosetta 2 translated.
    pub host_flags: u64,
    pub name: [u8; 64],
    pub err: [u8; 128],
    /// The folder for the library's shader cache, a POSIX path ending in
    /// NUL (empty: none, unless the environment names one).
    pub cache: [u8; 512],
}

#[repr(C)]
pub struct LayerArgs {
    pub hwnd: u64,
    pub ok: u64,
    pub width: u64,
    pub height: u64,
    pub err: [u8; 128],
}

#[repr(C)]
#[derive(Default)]
pub struct PresentArgs {
    pub frame: u64,
    pub refit: u64,
    /// A texture handle to show, or 0 for the placeholder clear.
    pub texture: u64,
    /// A texture blended over it by its alpha, or 0.
    pub overlay: u64,
    pub ok: u64,
    pub width: u64,
    pub height: u64,
    pub cpu_ns: u64,
    pub waited_ns: u64,
    /// Pipelines queued and not made yet, and made so far this run (the FPS
    /// counter's shader rows).
    pub pipes_left: u64,
    pub pipes_done: u64,
    /// 1 when `texture` is the title's HDR10 plane (BT.2020 PQ): shown as it is
    /// on the HDR10 layer; 0 for an SDR picture (`HAYT_HDR`, `crate::hdr`).
    pub pq: u64,
}

/// `hdr_display`'s (entry 30): what HDR10 output can show, in nits; `on` 0 for
/// SDR (`HAYT_HDR` unset, or no screen with headroom). Decided once in the library.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct DisplayArgs {
    pub on: u64,
    pub max_nits: f64,
    pub paper_white: f64,
    /// The screens' headroom over SDR white now and at most (`NSScreen`).
    pub headroom_now: f64,
    pub headroom_most: f64,
}

/// `resident`'s: the buffer wrapped without residency that is to be resident.
#[repr(C)]
#[derive(Default)]
pub struct ResidentArgs {
    pub handle: u64,
}

#[repr(C)]
#[derive(Default)]
pub struct WrapArgs {
    pub va: u64,
    pub len: u64,
    pub ok: u64,
    pub handle: u64,
    pub gpu: u64,
}

#[repr(C)]
pub struct ReleaseArgs {
    pub handle: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct ReleaseBatchArgs {
    pub handles: u64,
    pub count: u64,
}

/// Set in `InitArgs::flags`: keep binary archives read-only.
pub const INIT_ARCHIVE_READONLY: u64 = 1;
/// Set in `InitArgs::flags`: offline archive-only prebuild mode.
pub const INIT_PREBUILD: u64 = 2;

/// Set in a pipeline's `kind`: its programs come from the library's IR cache
/// only; `ok` 2 when one is not there.
pub const ONLY_CACHED: u64 = 1 << 32;
/// Set in `Call::Pipeline`'s `kind`: convert DXIL to Metal IR (`.ir` cache)
/// only, without compiling a PSO.
pub const WARM_IR_ONLY: u64 = 1 << 33;
/// `GraphicsArgs::kind` flag: the bridge's wire coverage fragment program in place of the title's
/// (`HAYT_WIRE_OVERLAY`, bridge/metal/wire-overlay.h); not cached in binary archives.
#[cfg_attr(not(windows), allow(dead_code))]
pub const WIRE_OVERLAY: u64 = 1 << 34;
/// Set alongside [`WARM_IR_ONLY`] when the shader being warmed is a compute program.
pub const WARM_IR_COMPUTE: u64 = 1 << 35;
/// `GraphicsArgs::kind` flag: its drawings may go side by side, each to a layer of its own (bridge/metal/lamp-grid.h).
#[cfg_attr(not(windows), allow(dead_code))]
pub const APART: u64 = 1 << 37;
/// `PipelineArgs::kind` flag: the program traces rays (bridge/metal/ray-start.h). Nothing is made in another way for it.
#[cfg_attr(not(windows), allow(dead_code))]
pub const TRACES_RAYS: u64 = 1 << 38;

#[repr(C)]
pub struct PipelineArgs {
    /// 0: compute; with [`ONLY_CACHED`].
    pub kind: u64,
    pub dxil: u64,
    pub len: u64,
    pub ok: u64,
    pub handle: u64,
    pub threads: [u64; 3],
    pub convert_us: u64,
    pub build_us: u64,
    pub err: [u8; 256],
}

/// A render pipeline: `kind` 1, vertex and fragment programs; 2, mesh and
/// fragment. Formats are `MTLPixelFormat` values; each `blend` word packs
/// one target (see [`blend_word`]); `topology` is a vertex pipeline's
/// `MTLPrimitiveTopologyClass`. `threads` returns a mesh program's group size.
/// One vertex input of an input layout (`graphics_args.input`): the
/// converter's name for it (semantic in lower case, then its index),
/// `MTLVertexFormat`, byte offset, the title's slot, per instance, step rate.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VertexInput {
    pub name: [u8; 40],
    pub format: u64,
    pub offset: u64,
    pub slot: u64,
    pub instanced: u64,
    pub step_rate: u64,
}

impl Default for VertexInput {
    fn default() -> Self {
        VertexInput { name: [0; 40], format: 0, offset: 0, slot: 0, instanced: 0, step_rate: 0 }
    }
}

#[repr(C)]
pub struct GraphicsArgs {
    pub kind: u64,
    pub first: u64,
    pub first_len: u64,
    pub geometry: u64,
    pub geometry_len: u64,
    pub fragment: u64,
    pub fragment_len: u64,
    pub colors: [u64; 8],
    pub depth: u64,
    pub stencil: u64,
    pub samples: u64,
    pub alpha_to_coverage: u64,
    pub topology: u64,
    pub blend: [u64; 8],
    pub inputs: u64,
    pub input: [VertexInput; 16],
    pub ok: u64,
    pub handle: u64,
    pub threads: [u64; 3],
    pub convert_us: u64,
    pub build_us: u64,
    pub err: [u8; 256],
}

/// One render target's blend state as the library reads it: enabled,
/// source, destination and operation for colour, then for alpha
/// (`MTLBlendFactor`, `MTLBlendOperation`), and the `MTLColorWriteMask`.
pub fn blend_word(enabled: bool, color: [u64; 3], alpha: [u64; 3], mask: u64) -> u64 {
    u64::from(enabled)
        | color[0] << 1
        | color[1] << 6
        | color[2] << 11
        | alpha[0] << 14
        | alpha[1] << 19
        | alpha[2] << 24
        | (mask & 15) << 27
}

/// A depth-stencil state: `MTLCompareFunction` values; per face (front,
/// back) the `MTLStencilOperation`s for stencil fail, depth fail and pass,
/// and the stencil compare.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct DepthArgs {
    pub compare: u64,
    pub write: u64,
    pub stencil: u64,
    pub front: [u64; 4],
    pub back: [u64; 4],
    pub read_mask: u64,
    pub write_mask: u64,
    pub ok: u64,
    pub handle: u64,
}

#[repr(C)]
#[derive(Default)]
pub struct SubmitArgs {
    pub stream: u64,
    pub words: u64,
    pub ok: u64,
    pub serial: u64,
    pub bad: u64,
    /// For how long it stood in line, in ns ([`crate::anti_lag`]).
    pub waited: u64,
}

#[repr(C)]
#[derive(Default)]
pub struct WaitArgs {
    pub serial: u64,
    pub timeout_ms: u64,
    pub done: u64,
}

/// `MTLTextureType`, `MTLPixelFormat`, `MTLTextureUsage` and `MTLStorageMode`
/// values as the library passes them on.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct TextureArgs {
    pub kind: u64,
    pub format: u64,
    pub width: u64,
    pub height: u64,
    pub depth: u64,
    pub layers: u64,
    pub levels: u64,
    pub samples: u64,
    pub usage: u64,
    pub storage: u64,
    pub ok: u64,
    pub handle: u64,
    pub resource_id: u64,
    /// Of the texture heaps: 0 a texture as any other, 1 a streamed one, in heaps of their own, 2 a streamed one
    /// moved out of the heap being emptied ([`HeapEmptyArgs`]): into a heap that is there, or none.
    pub place: u64,
}

/// `MTLSamplerMinMagFilter`, `MTLSamplerMipFilter`, `MTLSamplerAddressMode`,
/// `MTLCompareFunction`, `MTLSamplerReductionMode` and `MTLSamplerBorderColor`
/// values; LOD clamps as float bits.
#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct SamplerArgs {
    pub min: u64,
    pub mag: u64,
    pub mip: u64,
    pub u: u64,
    pub v: u64,
    pub w: u64,
    pub compare: u64,
    pub reduction: u64,
    pub anisotropy: u64,
    pub lod_min: u64,
    pub lod_max: u64,
    pub lod_bias: u64,
    pub border: u64,
    pub normalized: u64,
    pub ok: u64,
    pub handle: u64,
    pub resource_id: u64,
}

#[repr(C)]
#[derive(Default)]
pub struct RegionArgs {
    pub texture: u64,
    /// 1 uploads from `memory`, 0 reads into it.
    pub write: u64,
    pub level: u64,
    pub slice: u64,
    pub x: u64,
    pub y: u64,
    pub z: u64,
    pub width: u64,
    pub height: u64,
    pub depth: u64,
    pub memory: u64,
    pub row_bytes: u64,
    pub image_bytes: u64,
    pub ok: u64,
}

/// A NUL-ended byte array as text.
pub fn text(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

#[cfg(windows)]
type UnixCall = unsafe extern "system" fn(u64, u32, *mut c_void) -> i32;
#[cfg(windows)]
type MastCall = unsafe extern "system" fn(u32, *mut c_void) -> i32;
#[cfg(windows)]
type QueryMemory = unsafe extern "system" fn(*mut c_void, *const c_void, i32, *mut c_void, usize, *mut usize) -> i32;

#[cfg(windows)]
#[derive(Clone, Copy)]
enum BridgeDispatch {
    Wine { handle: u64, unix_call: UnixCall },
    Mast { call: MastCall },
}

/// The loaded library.
#[cfg(windows)]
#[derive(Clone, Copy)]
pub struct Bridge {
    dispatch: BridgeDispatch,
}

#[cfg(target_os = "macos")]
type DirectCall = unsafe extern "C" fn(*mut c_void) -> i32;

/// The loaded native macOS Metal bridge (`arm64-unix/hayt_metal.dylib`).
#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
pub struct Bridge {
    funcs: *const DirectCall,
}

// SAFETY: `funcs` points at the immutable static `__wine_unix_call_funcs` table
// inside a `dlopen`ed dylib that stays loaded for the lifetime of the process.
#[cfg(target_os = "macos")]
unsafe impl Send for Bridge {}
// SAFETY: as above.
#[cfg(target_os = "macos")]
unsafe impl Sync for Bridge {}

static SHARED: std::sync::OnceLock<Bridge> = std::sync::OnceLock::new();

/// Promotes the calling macOS thread to `QOS_CLASS_USER_INTERACTIVE` (0x21)
/// and optionally Mach `THREAD_TIME_CONSTRAINT_POLICY` (when `realtime` is
/// true) through the Metal Unix bridge so Apple Silicon keeps it on P-cores.
/// Returns `(ok, status, qos_rc, rt_kr)`.
pub fn promote_current_thread_qos(realtime: bool) -> (bool, i32, i64, i64) {
    const QOS_CLASS_USER_INTERACTIVE: u64 = 0x21;
    let bridge = if let Some(&b) = SHARED.get() {
        b
    } else if let Ok(b) = Bridge::load() {
        let _ = SHARED.set(b);
        b
    } else {
        return (false, -1, -1, -1);
    };
    let mut args = ThreadQosArgs {
        qos_class: QOS_CLASS_USER_INTERACTIVE,
        relative: 0,
        rt_period_ns: if realtime { 5_333_333 } else { 0 },
        rt_comp_ns: if realtime { 4_800_000 } else { 0 },
        rt_constraint_ns: if realtime { 5_200_000 } else { 0 },
        ok: 0,
        qos_rc: 0,
        rt_kr: 0,
    };
    // SAFETY: `ThreadQosArgs` matches `struct thread_qos_args` in `build-metal-bridge.sh`.
    let status = unsafe { bridge.call(Call::ThreadQos, &mut args) };
    (status == 0 && args.ok != 0, status, args.qos_rc as i64, args.rt_kr as i64)
}

/// Promotes the calling macOS thread to `QOS_CLASS_USER_INTERACTIVE` with a
/// relative priority in `-15..=0` (`0` = top interactive, `-3` = ExecuteCommandLists,
/// `-6` = command-list recording). Keeps pthread QoS intact without clearing QoS
/// TSD; falls back to Mach `THREAD_PRECEDENCE_POLICY` (14/20/31) only if
/// `pthread_set_qos_class_self_np` fails (fixed-priority runtimes).
/// Returns `(ok, status, qos_rc, rt_kr)`.
pub fn promote_current_thread_qos_rel(relative: i32) -> (bool, i32, i64, i64) {
    const QOS_CLASS_USER_INTERACTIVE: u64 = 0x21;
    let bridge = if let Some(&b) = SHARED.get() {
        b
    } else if let Ok(b) = Bridge::load() {
        let _ = SHARED.set(b);
        b
    } else {
        return (false, -1, -1, -1);
    };
    let clamped = relative.clamp(-15, 0);
    let mut args = ThreadQosArgs {
        qos_class: QOS_CLASS_USER_INTERACTIVE,
        relative: clamped as i64 as u64,
        rt_period_ns: 0,
        rt_comp_ns: 0,
        rt_constraint_ns: 0,
        ok: 0,
        qos_rc: 0,
        rt_kr: 0,
    };
    // SAFETY: `ThreadQosArgs` matches `struct thread_qos_args` in `bridge-resources.h`.
    let status = unsafe { bridge.call(Call::ThreadQos, &mut args) };
    (status == 0 && args.ok != 0, status, args.qos_rc as i64, args.rt_kr as i64)
}

/// Promotes the calling macOS thread's Mach `THREAD_PRECEDENCE_POLICY`
/// importance to `importance` (clamped to `-31..=30`, strictly below the
/// Metal submit thread at `31`). Leaves threads already at `>= importance`
/// or with negative importance unchanged. Returns `(ok, status, prev_importance, rt_kr)`.
pub fn promote_current_thread_precedence(importance: i32) -> (bool, i32, i64, i64) {
    let bridge = if let Some(&b) = SHARED.get() {
        b
    } else if let Ok(b) = Bridge::load() {
        let _ = SHARED.set(b);
        b
    } else {
        return (false, -1, -1, -1);
    };
    let clamped = importance.clamp(-31, 30);
    let mut args = ThreadQosArgs {
        qos_class: 0,
        relative: clamped as i64 as u64,
        rt_period_ns: 0,
        rt_comp_ns: 0,
        rt_constraint_ns: 0,
        ok: 0,
        qos_rc: 0,
        rt_kr: 0,
    };
    // SAFETY: `ThreadQosArgs` matches `struct thread_qos_args` in `bridge-resources.h`.
    let status = unsafe { bridge.call(Call::ThreadQos, &mut args) };
    (status == 0 && args.ok != 0, status, args.qos_rc as i64, args.rt_kr as i64)
}

/// Page-aligns `[addr, addr + len)` and calls `mlock` (`unlock = false`) or
/// `munlock` (`unlock = true`) through bridge entry 33 (`pin_memory`).
/// Non-fatal; returns `(ok, status, errno)`.
pub fn pin_memory_range(addr: usize, len: usize, unlock: bool) -> (bool, i32, u64) {
    if addr == 0 || len == 0 {
        return (true, 0, 0);
    }
    let bridge = if let Some(&b) = SHARED.get() {
        b
    } else if let Ok(b) = Bridge::load() {
        let _ = SHARED.set(b);
        b
    } else {
        return (false, -1, 0);
    };
    let mut args = PinMemoryArgs {
        op: u64::from(unlock),
        addr: addr as u64,
        len: len as u64,
        ok: 0,
        err: 0,
    };
    // SAFETY: `PinMemoryArgs` matches `struct pin_memory_args` in `bridge-resources.h`.
    let status = unsafe { bridge.call(Call::PinMemory, &mut args) };
    (status == 0 && args.ok != 0, status, args.err)
}

/// `NtQueryVirtualMemory`'s class for a module's unix library (Wine's
/// `MemoryWineUnixFuncs`).
#[cfg(windows)]
const WINE_UNIX_FUNCS: i32 = 1000;

#[cfg(windows)]
fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(Some(0)).collect()
}

#[cfg(any(windows, target_os = "macos"))]
impl Bridge {
    /// Returns the already-loaded bridge, or loads it now without running [`Call::Init`]
    /// (safe for pre-init entries such as display enumeration after ABI verification).
    pub fn shared_or_load() -> Result<Bridge, String> {
        match SHARED.get() {
            Some(b) => Ok(*b),
            None => Bridge::load(),
        }
    }

    /// Verifies the bridge table ABI before pre-init entries run ahead of [`Call::Init`].
    fn check_abi(self) -> Result<Self, String> {
        let mut got = 0u64;
        // SAFETY: `Call::Nop` is entry 1; old bridges ignore its pointer, ABI 42+ writes `ABI`.
        let status = unsafe { self.call(Call::Nop, &mut got) };
        if status != 0 || got != ABI {
            return Err(format!(
                "Metal bridge ABI mismatch (expected {ABI}, got {got}): rebuild both"
            ));
        }
        Ok(self)
    }

    /// Runs entry 32 (`window_display`) op 0 for fullscreen/menu-bar control and state query.
    pub fn window_display(&self, native: u64, bars: u64) -> Option<WindowDisplayArgs> {
        let mut a = Box::new(WindowDisplayArgs {
            native,
            bars,
            ..Default::default()
        });
        // SAFETY: `WindowDisplayArgs` matches entry 32 (`window_display`).
        unsafe { self.call(Call::WindowDisplay, &mut *a) };
        (a.ok != 0).then_some(*a)
    }

    /// Runs entry 32 (`window_display`) op 1 (list displays) or op 2 (epoch only),
    /// loading the bridge if needed without initializing Metal.
    pub fn screens(list: bool) -> Option<WindowDisplayArgs> {
        let bridge = Bridge::shared_or_load().ok()?;
        let mut a = Box::new(WindowDisplayArgs {
            op: if list { 1 } else { 2 },
            ..Default::default()
        });
        // SAFETY: `WindowDisplayArgs` matches entry 32 ops 1 and 2, which require no layer.
        unsafe { bridge.call(Call::WindowDisplay, &mut *a) };
        (a.ok != 0).then_some(*a)
    }

    /// Runs entry 36 (`read_ahead_off`): macOS no longer reads ahead in the open file `handle`, whose own name is
    /// `name`. Loads the bridge if needed without initializing Metal. Whether the file was marked.
    pub fn read_ahead_off(handle: usize, name: &str) -> bool {
        #[repr(C)]
        struct Args {
            handle: u64,
            name: u64,
            ok: u64,
        }
        let (Ok(bridge), Ok(name)) = (Bridge::shared_or_load(), std::ffi::CString::new(name)) else {
            return false;
        };
        let mut a = Args { handle: handle as u64, name: name.as_ptr() as u64, ok: 0 };
        // SAFETY: `Args` matches entry 36 (`struct read_ahead_args`); `name` outlives the call.
        unsafe { bridge.call(Call::ReadAheadOff, &mut a) };
        a.ok != 0
    }
}

#[cfg(windows)]
impl Bridge {
    /// Loads the stub and finds its unix library (Wine) or MBI export (Mast).
    pub fn load() -> Result<Bridge, String> {
        let path = std::env::var("HAYT_METAL_DLL").unwrap_or_else(|_| {
            if hayt_core::under_mast() {
                "hayt_metal_mast.dll".into()
            } else {
                "hayt_metal.dll".into()
            }
        });
        let try_mast = hayt_core::under_mast()
            || path
                .to_ascii_lowercase()
                .ends_with("hayt_metal_mast.dll");
        // SAFETY: plain loader calls with NUL-ended names; the function
        // pointers have the types of Wine's / Mast's exports.
        unsafe {
            if try_mast {
                let mast_name = if path
                    .to_ascii_lowercase()
                    .ends_with("hayt_metal_mast.dll")
                {
                    path.as_str()
                } else {
                    "hayt_metal_mast.dll"
                };
                let module = LoadLibraryW(wide(mast_name).as_ptr());
                if !module.is_null()
                    && let Some(sym) =
                        GetProcAddress(module, c"hayt_metal_call".as_ptr().cast())
                {
                    let call: MastCall = std::mem::transmute(sym);
                    let bridge = Bridge {
                        dispatch: BridgeDispatch::Mast { call },
                    };
                    let bridge = bridge.check_abi()?;
                    let _ = SHARED.set(bridge);
                    return Ok(bridge);
                }
                if hayt_core::under_mast() {
                    return Err(format!(
                        "{mast_name} did not load with hayt_metal_call (is Mast running with MAST_BRIDGE_FOLDER containing hayt-metal?)"
                    ));
                }
            }
            let module = LoadLibraryW(wide(&path).as_ptr());
            if module.is_null() {
                return Err(format!(
                    "{path} did not load (set HAYT_METAL_DLL to the stub's path, and put its folder's parent on WINEDLLPATH)"
                ));
            }
            let ntdll = GetModuleHandleW(wide("ntdll.dll").as_ptr());
            let query = GetProcAddress(ntdll, c"NtQueryVirtualMemory".as_ptr().cast());
            let call: Option<UnixCall> =
                if let Some(direct) = GetProcAddress(ntdll, c"__wine_unix_call".as_ptr().cast()) {
                    Some(std::mem::transmute(direct))
                } else if let Some(slot) =
                    GetProcAddress(ntdll, c"__wine_unix_call_dispatcher".as_ptr().cast())
                {
                    let ptr = *(slot as *const *const c_void);
                    if ptr.is_null() {
                        None
                    } else {
                        Some(std::mem::transmute(ptr))
                    }
                } else {
                    None
                };
            let (Some(query), Some(unix_call)) = (query, call) else {
                return Err(
                    "ntdll has no __wine_unix_call or __wine_unix_call_dispatcher (not under Wine?)"
                        .into(),
                );
            };
            let query: QueryMemory = std::mem::transmute(query);
            let mut handle = 0u64;
            // The current process: the pseudo-handle -1.
            let status = query(
                -1isize as *mut c_void,
                module.cast_const(),
                WINE_UNIX_FUNCS,
                (&raw mut handle).cast(),
                size_of::<u64>(),
                std::ptr::null_mut(),
            );
            if status != 0 || handle == 0 {
                return Err(format!(
                    "{path} loaded without its unix library (status {status:#x}): is it the stamped stub, and is \
                     hayt_metal.so in x86_64-unix or aarch64-unix beside its folder on WINEDLLPATH?"
                ));
            }
            let bridge = Bridge {
                dispatch: BridgeDispatch::Wine { handle, unix_call },
            };
            let bridge = bridge.check_abi()?;
            let _ = SHARED.set(bridge);
            Ok(bridge)
        }
    }

    /// Runs entry `call` with `args`; its status (0 when the call ran; the
    /// struct says how it went).
    ///
    /// # Safety
    /// `T` is the struct entry `call` reads and writes, and every address
    /// in it is valid for what the entry does with it.
    pub unsafe fn call<T>(&self, call: Call, args: &mut T) -> i32 {
        // SAFETY: the caller passes the entry's struct.
        match self.dispatch {
            BridgeDispatch::Wine { handle, unix_call } => {
                unsafe { unix_call(handle, call as u32, (args as *mut T).cast()) }
            }
            BridgeDispatch::Mast { call: mast_call } => {
                unsafe { mast_call(call as u32, (args as *mut T).cast()) }
            }
        }
    }

    /// Runs [`Call::Nop`]: the cost of a call.
    pub fn nop(&self) {
        // SAFETY: the entry reads nothing.
        match self.dispatch {
            BridgeDispatch::Wine { handle, unix_call } => {
                unsafe { unix_call(handle, Call::Nop as u32, std::ptr::null_mut()) };
            }
            BridgeDispatch::Mast { call: mast_call } => {
                unsafe { mast_call(Call::Nop as u32, std::ptr::null_mut()) };
            }
        }
    }
}

#[cfg(target_os = "macos")]
impl Bridge {
    /// Loads `arm64-unix/hayt_metal.dylib` directly via `dlopen` and binds
    /// its `__wine_unix_call_funcs` entry table.
    pub fn load() -> Result<Bridge, String> {
        use std::ffi::{CStr, CString};
        use std::path::PathBuf;

        const RTLD_NOW: i32 = 2;
        const RTLD_LOCAL: i32 = 4;
        unsafe extern "C" {
            fn dlopen(filename: *const std::ffi::c_char, flag: i32) -> *mut c_void;
            fn dlsym(handle: *mut c_void, symbol: *const std::ffi::c_char) -> *mut c_void;
            fn dlerror() -> *const std::ffi::c_char;
        }

        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(p) = std::env::var_os("HAYT_METAL_DYLIB").filter(|v| !v.is_empty()) {
            candidates.push(hayt_core::normalize_host_path(PathBuf::from(p)));
        }
        if let Some(p) = std::env::var_os("HAYT_METAL_DLL").filter(|v| !v.is_empty()) {
            let dll = hayt_core::normalize_host_path(PathBuf::from(p));
            if let Some(root) = dll.parent().and_then(|d| d.parent()) {
                candidates.push(root.join("arm64-unix").join("hayt_metal.dylib"));
            }
        }
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            candidates.push(dir.join("arm64-unix").join("hayt_metal.dylib"));
            if let Some(parent) = dir.parent() {
                candidates.push(parent.join("metal").join("arm64-unix").join("hayt_metal.dylib"));
                if let Some(grand) = parent.parent() {
                    candidates.push(grand.join("metal").join("arm64-unix").join("hayt_metal.dylib"));
                }
            }
        }

        let path = candidates
            .iter()
            .find(|p| p.is_file())
            .cloned()
            .ok_or_else(|| {
                let tried: Vec<String> = candidates.iter().map(|p| p.display().to_string()).collect();
                format!(
                    "arm64-unix/hayt_metal.dylib not found (tried: {}; set HAYT_METAL_DYLIB or rebuild tools/macos/build-metal-bridge.sh)",
                    tried.join(", ")
                )
            })?;
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| format!("invalid path for Metal bridge: {}", path.display()))?;

        // SAFETY: `c_path` is a valid NUL-terminated path; the exported symbol
        // `__wine_unix_call_funcs` is a static table of `DirectCall` pointers.
        unsafe {
            let handle = dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL);
            if handle.is_null() {
                let msg = dlerror();
                let err = if msg.is_null() {
                    "unknown dlopen error".to_owned()
                } else {
                    CStr::from_ptr(msg).to_string_lossy().into_owned()
                };
                return Err(format!("dlopen {} failed: {err}", path.display()));
            }
            let sym = dlsym(handle, c"__wine_unix_call_funcs".as_ptr());
            if sym.is_null() {
                return Err(format!("{} does not export __wine_unix_call_funcs", path.display()));
            }
            let bridge = Bridge { funcs: sym.cast::<DirectCall>() };
            let bridge = bridge.check_abi()?;
            let _ = SHARED.set(bridge);
            Ok(bridge)
        }
    }

    /// Runs entry `call` with `args`; returns its status (0 when the call ran).
    ///
    /// # Safety
    /// `T` is the struct entry `call` reads and writes, and every address
    /// in it is valid for what the entry does with it.
    pub unsafe fn call<T>(&self, call: Call, args: &mut T) -> i32 {
        // SAFETY: `call as usize` is within `__wine_unix_call_funcs` and `args` matches.
        unsafe { (*self.funcs.add(call as usize))((args as *mut T).cast()) }
    }

    /// Runs [`Call::Nop`]: the cost of a call.
    pub fn nop(&self) {
        // SAFETY: `Call::Nop` ignores its argument pointer.
        unsafe { (*self.funcs.add(Call::Nop as usize))(std::ptr::null_mut()) };
    }
}

#[cfg(any(windows, target_os = "macos"))]
static ACTIVE: std::sync::OnceLock<Bridge> = std::sync::OnceLock::new();

/// Registers the initialized Metal bridge handle so input/UI/HDR callers can reach it
/// without lazily initializing the GPU.
#[cfg(any(windows, target_os = "macos"))]
pub fn register_active(bridge: Bridge) {
    let _ = ACTIVE.set(bridge);
}

/// Returns the active initialized Metal bridge, if `hayt-gpu` has initialized Metal.
#[cfg(any(windows, target_os = "macos"))]
pub fn active() -> Option<Bridge> {
    ACTIVE.get().copied()
}

#[cfg(windows)]
impl Bridge {
    /// Polls relative mouse/trackpad motion since the last call.
    pub fn poll_mouse(&self) -> Option<PollMouseArgs> {
        let mut a = PollMouseArgs::default();
        // SAFETY: `PollMouseArgs` matches entry 23 (`poll_mouse`).
        unsafe { self.call(Call::PollMouse, &mut a) };
        (a.ok != 0).then_some(a)
    }

    /// Sends or polls a DualSense control/state sample (entry 25).
    pub fn dualsense_sample(&self, sample: &mut crate::dualsense::Sample) -> bool {
        // SAFETY: entry 25 takes one value-only `Sample`, valid until it returns.
        unsafe { self.call(Call::DualSense, sample) == 0 }
    }

    /// Sends one DualSense audio/haptics PCM block (entry 25).
    pub fn pad_audio(&self, block: &mut crate::dualsense::PadAudio) {
        // SAFETY: entry 25 consumes the value-only `PadAudio` block synchronously.
        unsafe { self.call(Call::DualSense, block) };
    }

    /// Queries connected screen HDR10 / EDR display headroom (entry 30).
    pub fn hdr_display(&self) -> DisplayArgs {
        let mut a = DisplayArgs::default();
        // SAFETY: `DisplayArgs` matches entry 30 (`hdr_display`).
        unsafe { self.call(Call::HdrDisplay, &mut a) };
        a
    }
}
