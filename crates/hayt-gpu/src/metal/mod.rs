//! mac: the native Metal backend, `HAYT_GPU=metal`.
//!
//! Hayt calls Metal directly through a Wine unix library ([`bridge`]),
//! bypassing D3D12/D3DMetal (`crate::host::host()` is `None`). Translated
//! DXIL shaders carry serialized RTS0 root signatures converted by Apple's
//! Metal shader converter (`libmetalirconverter`), title memory is wrapped
//! zero-copy via `MTLResidencySet` / shared `MTLHeap`s, and command lists
//! stream directly into Metal command buffers and `CAMetalLayer`.

#[cfg(windows)]
use crate::shader_cache::capture;
pub(crate) use hayt_metal_bridge::bridge;
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod direct;
pub(crate) mod format;
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod governor;
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod memory;
pub(crate) mod mipcard;
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod pages;
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod poolheap;
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod queue;
// `HAYT_METAL_RT`: Metal acceleration structures beside the console's.
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod rt;
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod stream;
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod texture;
// `HAYT_METAL_SMALL_ATOMICS`: R8_UINT/R16_UINT UAV textures backed by R32_UINT.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod wide_small;
// `HAYT_WIRE_OVERLAY`: overhead wires drawn again at output resolution after the upscale.
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod wire_overlay;
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod character_graph;
// `HAYT_HAIR_BLUR`: less of the title's blur over hair.
pub(crate) mod hair_blur;
#[cfg(all(test, any(windows, target_os = "macos")))]
mod tests;

use std::sync::atomic::AtomicU64;
#[cfg(any(windows, target_os = "macos"))]
use std::sync::atomic::Ordering;
#[cfg(any(windows, target_os = "macos"))]
use std::sync::Mutex;
use std::sync::OnceLock;
use std::time::Instant;
#[cfg(any(windows, target_os = "macos"))]
use std::time::Duration;

#[cfg(all(test, windows, hayt_dxc_metal))]
use bridge::RegionArgs;
use bridge::{
    Bridge, Call, HostMemoryArgs, InitArgs, PipelineArgs, ReleaseArgs, VmDetachArgs, VmRemapArgs,
};
#[cfg(any(windows, target_os = "macos"))]
use bridge::{DisplayArgs, NewBufferArgs, ResidentArgs, SubmitArgs, WaitArgs, WrapArgs};
#[cfg(any(windows, target_os = "macos"))]
use bridge::{LayerArgs, PanelArgs, PresentArgs};
#[cfg(any(windows, target_os = "macos"))]
pub(crate) use bridge::{SamplerArgs, TextureArgs, ViewArgs};
pub(crate) use bridge::{DepthArgs, VertexInput, blend_word};
#[cfg(any(windows, target_os = "macos"))]
pub(crate) use stream::{Handle, Stream};

thread_local! {
    /// Within [`only_cached`]: pipelines take their programs from the IR
    /// cache only, and whether one was refused for that.
    static ONLY_CACHED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static NOT_CACHED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with this thread's pipelines made from the library's IR cache
/// only: a pipeline with a program not there is refused, and the second
/// value is true, instead of converting it.
pub(crate) fn only_cached<T>(f: impl FnOnce() -> T) -> (T, bool) {
    ONLY_CACHED.set(true);
    NOT_CACHED.set(false);
    let made = f();
    ONLY_CACHED.set(false);
    (made, NOT_CACHED.take())
}

/// The bridge's `kind` bit for [`only_cached`], and whether `ok` says the
/// IR cache lacked a program.
fn cached_kind() -> u64 {
    if ONLY_CACHED.get() { bridge::ONLY_CACHED } else { 0 }
}
/// Within [`only_cached`]: whether a pipeline was refused for a program
/// not in the IR cache (no refusal to report).
pub(crate) fn not_cached() -> bool {
    NOT_CACHED.get()
}
fn note_not_cached(ok: u64) {
    if ok == 2 {
        NOT_CACHED.set(true);
    }
}

/// Whether `HAYT_GPU=metal` asks for this backend (read once).
pub(crate) fn on() -> bool {
    hayt_metal_bridge::metal_on()
}

/// The Metal device behind the bridge.
pub(crate) struct Metal {
    bridge: Bridge,
    native_lod_bias: bool,
    #[cfg(any(windows, target_os = "macos"))]
    presenting: Mutex<Presenting>,
}

impl Metal {
    /// Whether the bridge applies `MTLSamplerDescriptor.lodBias` natively and clears
    /// `IRCompatibilityFlagSamplerLODBias` (bit 3) so `Entry.metadata` must be 0.
    pub(crate) fn native_lod_bias(&self) -> bool {
        self.native_lod_bias
    }
}

static METAL: OnceLock<Option<Metal>> = OnceLock::new();

/// The Metal backend if it has been made already (input's mouse look asks without making it).
pub(crate) fn made() -> Option<&'static Metal> {
    METAL.get()?.as_ref()
}

/// The Metal backend, made on first use; `None` when the bridge or the
/// device is missing (said once, with why).
pub(crate) fn metal() -> Option<&'static Metal> {
    METAL
        .get_or_init(|| match make() {
            Ok(metal) => Some(metal),
            Err(e) => {
                tracing::error!("HAYT_GPU=metal: no Metal backend: {e}");
                None
            }
        })
        .as_ref()
}

/// What HDR10 output can show on the connected screens (`HAYT_HDR`,
/// `crate::hdr`), or `None` without the Metal backend.
#[cfg(any(windows, target_os = "macos"))]
pub(crate) fn hdr_display() -> Option<DisplayArgs> {
    let mut a = DisplayArgs::default();
    // SAFETY: the entry's struct.
    unsafe { metal()?.bridge.call(Call::HdrDisplay, &mut a) };
    Some(a)
}

/// Words the library writes: the last serial the GPU finished, and how many
/// command buffers ended in an error.
static COMPLETED: AtomicU64 = AtomicU64::new(0);
/// Highest serial confirmed finished by [`Metal::wait`]. `event.signaledValue`
/// can lead `COMPLETED`, which is updated asynchronously by Metal's
/// `addCompletedHandler:` dispatch queue. Kept separate so C's
/// `atomic_store_explicit` can never move [`Metal::completed`] backwards.
static DONE_HIGH_WATER: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);
/// The GPU's time running command buffers, summed (ns; the library adds).
static GPU_NS: AtomicU64 = AtomicU64::new(0);

/// The folder the library keeps converted shaders and compiled pipelines
/// in across runs ([`use_cache`]).
static CACHE_DIR: OnceLock<std::path::PathBuf> = OnceLock::new();

/// Keeps the library's converted shaders and compiled pipelines in `dir`
/// across runs (a folder of Hayt's cache, beside the translated shaders).
/// Before the backend is made; `HAYT_METAL_CACHE` set for the library
/// wins (`0`: none).
pub fn use_cache(dir: std::path::PathBuf) {
    let _ = CACHE_DIR.set(dir);
}

/// Returns the macOS OS build identifier (e.g. `27A...`) on macOS via
/// `sysctlbyname("kern.osversion")`, or `HAYT_HOST_OS_BUILD` (if set) on other
/// targets. Used to invalidate shader/pipeline warm sentinels across OS updates.
pub fn macos_os_build() -> &'static str {
    static BUILD: OnceLock<String> = OnceLock::new();
    BUILD.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            use std::ffi::{c_char, c_int, c_void};
            unsafe extern "C" {
                fn sysctlbyname(
                    name: *const c_char,
                    oldp: *mut c_void,
                    oldlenp: *mut usize,
                    newp: *const c_void,
                    newlen: usize,
                ) -> c_int;
            }
            let mut buf = [0u8; 64];
            let mut len = buf.len();
            // SAFETY: `c"kern.osversion"` is a valid NUL-terminated C string, `buf`
            // is valid for `len` writable bytes, and `newp` is null with `newlen == 0`
            // for a read-only sysctl query.
            let rc = unsafe {
                sysctlbyname(
                    c"kern.osversion".as_ptr(),
                    buf.as_mut_ptr().cast::<c_void>(),
                    &mut len,
                    std::ptr::null(),
                    0,
                )
            };
            if rc == 0 && len > 0 {
                let slice = &buf[..len.min(buf.len())];
                let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
                if let Ok(text) = std::str::from_utf8(&slice[..end]) {
                    return text.trim().to_owned();
                }
            }
            String::new()
        }
        #[cfg(not(target_os = "macos"))]
        {
            std::env::var("HAYT_HOST_OS_BUILD").unwrap_or_default()
        }
    })
}

/// Counts of non-empty persisted Metal binary archive shards in a cache root.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ArchivePresence {
    pub compute_shards: usize,
    pub graphics_shards: usize,
    pub other_archives: usize,
}

impl ArchivePresence {
    pub fn any(self) -> bool {
        self.compute_shards > 0 || self.graphics_shards > 0 || self.other_archives > 0
    }
}

/// Inspects `metal-cache-*` subdirectories under `root` for non-empty archive
/// shards, optionally restricting to Metal 4 (`Some(true)`) or Metal 3 (`Some(false)`).
pub(crate) fn inspect_archive_dir(root: &std::path::Path, metal4_filter: Option<bool>) -> ArchivePresence {
    let mut presence = ArchivePresence::default();
    let Ok(entries) = std::fs::read_dir(root) else {
        return presence;
    };
    for entry in entries.filter_map(Result::ok) {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("metal-cache-") {
            continue;
        }
        let is_m4 = name.starts_with("metal-cache-m4-");
        if let Some(want_m4) = metal4_filter
            && is_m4 != want_m4
        {
            continue;
        }
        let Ok(sub) = std::fs::read_dir(entry.path()) else {
            continue;
        };
        for file in sub.filter_map(Result::ok) {
            if !file.metadata().is_ok_and(|m| m.is_file() && m.len() > 0) {
                continue;
            }
            let fname = file.file_name();
            let fname = fname.to_string_lossy();
            if fname.starts_with("pipelines-c-") && fname.ends_with(".metallib") {
                presence.compute_shards += 1;
            } else if (fname == "pipelines.metallib"
                || fname.starts_with("pipelines-m-")
                || fname.starts_with("pipelines-g-")
                || (fname.starts_with("pipelines-") && !fname.starts_with("pipelines-c-")))
                && fname.ends_with(".metallib")
            {
                presence.graphics_shards += 1;
            } else if fname.ends_with(".metallib") || fname.ends_with(".bin") {
                presence.other_archives += 1;
            }
        }
    }
    presence
}

fn resolved_cache_root() -> Option<std::path::PathBuf> {
    let normalize_env = |v: &str| -> Option<std::path::PathBuf> {
        #[cfg(windows)]
        {
            if v.starts_with('/') {
                if hayt_core::under_mast() {
                    None
                } else {
                    Some(std::path::PathBuf::from(format!("Z:{}", v.replace('/', "\\"))))
                }
            } else {
                Some(std::path::PathBuf::from(v))
            }
        }
        #[cfg(target_os = "macos")]
        {
            Some(hayt_core::normalize_host_path(std::path::PathBuf::from(v)))
        }
    };
    match std::env::var("HAYT_METAL_CACHE") {
        Ok(v) if v.trim() == "0" => None,
        Ok(v) if !v.trim().is_empty() => normalize_env(v.trim()).or_else(|| CACHE_DIR.get().cloned()),
        _ => match std::env::var("HAYT_CACHE_DIR") {
            Ok(v) if !v.trim().is_empty() => {
                normalize_env(v.trim()).or_else(|| CACHE_DIR.get().cloned())
            }
            _ => CACHE_DIR.get().cloned(),
        },
    }
}

fn explicit_mtl4_filter() -> Option<bool> {
    match std::env::var("HAYT_METAL_MTL4_COMPILER").ok().as_deref().map(str::trim) {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    }
}

pub(crate) fn archive_presence(metal4_filter: Option<bool>) -> ArchivePresence {
    let Some(root) = resolved_cache_root() else {
        return ArchivePresence::default();
    };
    inspect_archive_dir(&root, metal4_filter.or_else(explicit_mtl4_filter))
}

/// Whether the active Metal cache root currently holds at least one non-empty
/// persisted binary archive file under a matching `metal-cache-*` subdirectory.
/// Used to avoid skipping rebuilds if the user wiped `<cache>/metal`.
pub fn has_archive_files() -> bool {
    archive_presence(None).any()
}

/// `path` as the host sees it, through Wine's `wine_get_unix_file_name`;
/// under Mast returns the guest path directly so the bridge resolves it via
/// `g_mast_host->mac_path()`. `None` outside Wine/Mast or with no host file.
#[cfg(windows)]
fn unix_path(path: &std::path::Path) -> Option<String> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapFree};
    type UnixName = unsafe extern "system" fn(*const u16) -> *mut u8;
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    let kernel32: Vec<u16> = "kernel32.dll".encode_utf16().chain(Some(0)).collect();
    // SAFETY: loader calls with NUL-ended names; Wine's export takes a
    // NUL-ended wide path and returns a NUL-ended string from the process
    // heap (null on failure), which is freed here.
    unsafe {
        let module = GetModuleHandleW(kernel32.as_ptr());
        let Some(f) = GetProcAddress(module, c"wine_get_unix_file_name".as_ptr().cast()) else {
            return if hayt_core::under_mast() {
                path.to_str().map(str::to_owned)
            } else {
                None
            };
        };
        let f: UnixName = std::mem::transmute(f);
        let name = f(wide.as_ptr());
        if name.is_null() {
            return if hayt_core::under_mast() {
                path.to_str().map(str::to_owned)
            } else {
                None
            };
        }
        let text = std::ffi::CStr::from_ptr(name.cast()).to_str().ok().map(str::to_owned);
        HeapFree(GetProcessHeap(), 0, name.cast());
        text
    }
}

#[cfg(target_os = "macos")]
fn unix_path(path: &std::path::Path) -> Option<String> {
    let s = path.to_str()?;
    s.starts_with('/').then(|| s.to_owned())
}

fn make() -> Result<Metal, String> {
    let bridge = Bridge::load()?;
    let mut flags = 0u64;
    if std::env::var("HAYT_METAL_ARCHIVE_WRITE").as_deref() == Ok("0") {
        flags |= bridge::INIT_ARCHIVE_READONLY;
    }
    if crate::pipeline::prebuild_mode() {
        flags |= bridge::INIT_PREBUILD;
    }
    let mut init = InitArgs {
        abi: bridge::ABI,
        ok: 0,
        completion: COMPLETED.as_ptr() as u64,
        errors: ERRORS.as_ptr() as u64,
        gpu_ns: GPU_NS.as_ptr() as u64,
        max_buffer: 0,
        working_set: 0,
        unified: 0,
        max_samplers: 0,
        flags,
        host_flags: 0,
        name: [0; 64],
        err: [0; 128],
        cache: [0; 512],
    };
    if let Some(dir) = CACHE_DIR.get().and_then(|d| unix_path(d))
        && dir.len() < init.cache.len()
    {
        init.cache[..dir.len()].copy_from_slice(dir.as_bytes());
    }
    let resolved_cfg = hayt_core::run_config::resolve_from_process(None);
    let mut bridge_cfg = hayt_metal_proto::config::BridgeConfig::from_env_map(&resolved_cfg.env_map());
    bridge_cfg.set_redstone_math(hayt_core::run_config::redstone_math_for_host(resolved_cfg.host.gpu_family));
    // SAFETY: BridgeConfig is #[repr(C)] of u64 fields matching bridge/metal/bridge-config.h.
    // Applied before Call::Init so Init-time bridge helpers read the typed config on first call.
    unsafe { bridge.call(Call::Configure, &mut bridge_cfg) };
    if bridge_cfg.ok == 0 {
        tracing::warn!("Metal bridge Call::Configure returned ok=0; continuing with env defaults");
    }
    // SAFETY: the entry's struct.
    unsafe { bridge.call(Call::Init, &mut init) };
    if init.ok == 0 {
        return Err(bridge::text(&init.err));
    }
    bridge::register_active(bridge);
    crate::register_runtime_hooks();
    // The cost of one call into the library, for the rule of one call per
    // submission, present or batch and never one per draw.
    let calls = 10_000u32;
    let start = Instant::now();
    for _ in 0..calls {
        bridge.nop();
    }
    let call_ns = start.elapsed().as_nanos() as u64 / u64::from(calls);
    tracing::info!(
        device = bridge::text(&init.name),
        max_buffer_gib = init.max_buffer as f64 / f64::from(1u32 << 30),
        working_set_gib = init.working_set as f64 / f64::from(1u32 << 30),
        unified = init.unified != 0,
        argument_buffer_samplers = init.max_samplers,
        host_arch = if init.host_flags & 1 != 0 { "arm64" } else { "x86_64" },
        native_lod_bias = init.host_flags & 4 != 0,
        call_ns,
        "Metal device ready through the bridge"
    );
    crate::pipeline::note_skips();
    crate::pipeline::no_depth_write::note();
    #[cfg(any(windows, target_os = "macos"))]
    crate::ambient::announce();
    #[cfg(any(windows, target_os = "macos"))]
    crate::ray_skip::announce();
    #[cfg(any(windows, target_os = "macos"))]
    crate::alpha_light::announce();
    crate::exposure_rate::announce();
    #[cfg(any(windows, target_os = "macos"))]
    crate::texback::announce();
    Ok(Metal {
        bridge,
        native_lod_bias: init.host_flags & 4 != 0,
        #[cfg(any(windows, target_os = "macos"))]
        presenting: Mutex::new(Presenting::default()),
    })
}

/// Executes a real offscreen render pass (clear + barrier + texture-to-buffer download)
/// on the Metal GPU through `hayt_gpu::metal` and `hayt-metal-bridge` (ABI 42, zero Wine, zero Mast),
/// returning `(device_name, readback_rgba_bytes)`.
#[cfg(target_os = "macos")]
pub fn proof_b_gpu_clear_readback(
    width: u32,
    height: u32,
    color: [f32; 4],
) -> Result<(String, Vec<u8>), String> {
    let m = metal().ok_or_else(|| "Metal backend failed to initialize".to_owned())?;
    let row_bytes = (width as usize) * 4;
    let total_bytes = row_bytes * (height as usize);

    let tex = m
        .texture(TextureArgs {
            kind: 2, // MTLTextureType2D
            format: format::mtl::RGBA8_UNORM,
            width: u64::from(width),
            height: u64::from(height),
            depth: 1,
            layers: 1,
            levels: 1,
            samples: 1,
            usage: 1 | 4, // ShaderRead | RenderTarget
            storage: 2,   // Private (GPU-only)
            ..Default::default()
        })
        .ok_or_else(|| "Metal texture creation failed".to_owned())?;

    let buf = m
        .new_buffer(total_bytes)
        .ok_or_else(|| "Metal shared buffer creation failed".to_owned())?;

    // Poison the shared readback buffer with 0xAA so we prove the GPU overwrote every byte.
    // SAFETY: `buf.cpu` is a valid resident shared MTLBuffer of `total_bytes`.
    unsafe {
        std::ptr::write_bytes(buf.cpu as *mut u8, 0xAA, total_bytes);
    }

    let mut stream = Stream::default();
    stream.pass(
        &[(
            stream::Attachment {
                texture: tex.handle,
                level: 0,
                slice: 0,
                load: 1,  // Clear
                store: 0, // Store
            },
            color,
        )],
        None,
        None,
        (width, height),
        1,
        1,
    );
    stream.end_pass();
    stream.barrier();
    stream.download(
        tex.handle,
        0,
        0,
        [0, 0, 0],
        [width, height, 1],
        buf.handle,
        0,
        row_bytes as u64,
        total_bytes as u64,
    );

    let serial = m
        .submit(&mut stream)
        .map_err(|word| format!("Metal stream submit failed at word {word}"))?;
    let waited = m.wait(serial, Duration::from_secs(10));
    if waited < serial {
        m.release(buf.handle);
        m.release(tex.handle);
        return Err(format!("Metal GPU wait timed out: got {waited}, expected {serial}"));
    }
    if m.errors() != 0 {
        m.release(buf.handle);
        m.release(tex.handle);
        return Err(format!("Metal command buffer reported {} error(s)", m.errors()));
    }

    let mut out = vec![0u8; total_bytes];
    // SAFETY: GPU finished `serial`; `buf.cpu` is valid for `total_bytes`.
    unsafe {
        std::ptr::copy_nonoverlapping(buf.cpu as *const u8, out.as_mut_ptr(), total_bytes);
    }
    m.release(buf.handle);
    m.release(tex.handle);

    let mut c = 0u64;
    let mut e = 0u64;
    let mut g = 0u64;
    let mut info = InitArgs {
        abi: bridge::ABI,
        ok: 0,
        completion: (&mut c as *mut u64) as u64,
        errors: (&mut e as *mut u64) as u64,
        gpu_ns: (&mut g as *mut u64) as u64,
        max_buffer: 0,
        working_set: 0,
        unified: 0,
        max_samplers: 0,
        flags: 1,
        host_flags: 1,
        name: [0u8; 64],
        err: [0u8; 128],
        cache: [0u8; 512],
    };
    // SAFETY: `InitArgs` matches entry 0 (`init`).
    unsafe { m.bridge.call(Call::Init, &mut info) };
    let dev = bridge::text(&info.name);
    Ok((dev, out))
}

/// Proof B2: translates a real RDNA2 compute shader (`v_fma_f32 v0, s0, s1, s2` -> raw UAV)
/// through `hayt-shader`, attaches its serialized root signature via `pipeline::layout`,
/// compiles it to Metal via `Metal::compute_pipeline` (ABI 42, zero Wine, zero Mast),
/// dispatches it on the Apple Silicon GPU via `hayt_gpu::metal::Stream`, waits for completion,
/// and reads back the computed `f32` bits.
#[cfg(target_os = "macos")]
pub fn proof_b2_compute_fma(a: f32, b: f32, c: f32) -> Result<(String, u32, u32), String> {
    use hayt_shader::emit::root::{Visibility, with_root_signature};
    use hayt_shader::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };

    let m = metal().ok_or_else(|| "Metal backend failed to initialize".to_owned())?;

    // Minimal RDNA2 compute shader:
    //   s_mov_b32 s5, 0
    //   s_load_dwordx4 s[8:11], s[4:5], 0
    //   v_mov_b32 v1, s0; v2, s1; v3, s2
    //   v_fma_f32 v0, v1, v2, v3
    //   buffer_store_dword v0, off, s[8:11], 0
    //   s_endpgm
    let words: [u32; 11] = [
        0xBE85_0380,
        0xF408_0202,
        0xFA00_0000,
        0x7E02_0200,
        0x7E04_0201,
        0x7E06_0202,
        0xD54B_0000,
        0x040E_0501,
        0xE070_0000,
        0x8002_0000,
        0xBF81_0000,
    ];
    let param = |root, user_data, sgprs, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![
            param(RootType::Constants, 0, 4, 0),
            param(RootType::Table, 4, 1, 1),
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };

    let p = hayt_shader::ir::build(&native.code, native.wave64, native.vgprs)
        .map_err(|e| format!("hayt-shader ir::build: {e}"))?;
    let st = hayt_shader::structure::structure(&p)
        .map_err(|e| format!("hayt-shader structure: {e}"))?;
    let res = hayt_shader::resource::track(&p, &native.layout, native.stage, Some(&st))
        .map_err(|e| format!("hayt-shader resource::track: {e}"))?;
    let io = hayt_shader::io::raise(&p, &native)
        .map_err(|e| format!("hayt-shader io::raise: {e}"))?;
    let empty = hayt_shader::Container { parts: Vec::new() };
    let opts = hayt_shader::emit::Options {
        air_direct: true,
        ..Default::default()
    };
    let host_shader = hayt_shader::emit::emit_with(&empty, &native, &p, &st, &io, &res, opts)
        .map_err(|e| format!("hayt-shader emit_with(air_direct): {e}"))?;

    let hair_bytes = hayt_shader::emit::air::extract_hair_part(&host_shader.dxil);
    eprintln!(
        "proof-b2: dxil={} bytes, hair={:?}",
        host_shader.dxil.len(),
        hair_bytes.map(|b| b.len())
    );

    let layout = crate::pipeline::layout::layout(&[(&host_shader, Visibility::All)], true, true);
    let container = with_root_signature(
        &host_shader.dxil,
        &layout.root.for_stage(Visibility::All).serialize(),
    )
    .map_err(|e| format!("with_root_signature: {e}"))?;

    let hair_payload = hayt_shader::emit::air::extract_hair_part(&container)
        .ok_or_else(|| "hayt-shader did not emit a Direct-AIR HAIR part".to_owned())?;
    let pipeline = m
        .compute_pipeline(hair_payload)
        .map_err(|e| format!("Metal::compute_pipeline: {e}"))?;

    // Allocate a 4 KiB output UAV buffer poisoned with 0xDEAD_BEEF.
    let out_buf = m
        .new_buffer(4096)
        .ok_or_else(|| "new_buffer(out) failed".to_owned())?;
    // SAFETY: `out_buf.cpu` is a valid resident shared buffer of 4096 bytes.
    unsafe {
        (out_buf.cpu as *mut u32).write(0xDEAD_BEEF);
    }

    // Allocate a 4 KiB resource descriptor heap holding one 16-byte raw UAV descriptor at slot 0.
    // Descriptor format in Direct-AIR / Hayt's Metal heap (`Slot16`): [gpu_addr: u64, length: u64].
    let heap_buf = m
        .new_buffer(4096)
        .ok_or_else(|| "new_buffer(heap) failed".to_owned())?;
    // SAFETY: `heap_buf.cpu` is a valid resident shared buffer of 4096 bytes.
    unsafe {
        let p = heap_buf.cpu as *mut u64;
        p.write(out_buf.gpu);
        p.add(1).write(4096u64);
    }

    // Build top-level root argument buffer matching `layout.root.for_stage(Visibility::All)`:
    // Constants dwords placed inline; descriptor heap index 0 in s4.
    let ud_dwords = layout
        .stages
        .first()
        .and_then(|s| s.user_data)
        .map_or(5, |(_, n)| n as usize);
    let mut args = vec![0u32; ud_dwords.max(5)];
    args[0] = a.to_bits();
    args[1] = b.to_bits();
    args[2] = c.to_bits();
    args[3] = 0;
    args[4] = 0; // descriptor table starts at slot 0 in heap_buf
    let args_bytes: Vec<u8> = args.iter().flat_map(|w| w.to_le_bytes()).collect();

    let mut stream = Stream::default();
    stream.dispatch(
        pipeline.handle,
        pipeline.threads,
        (heap_buf.handle, 0),
        &args_bytes,
        [1, 1, 1],
    );

    let serial = m
        .submit(&mut stream)
        .map_err(|w| format!("Metal stream submit failed at word {w}"))?;
    let waited = m.wait(serial, Duration::from_secs(10));
    if waited < serial {
        m.release(heap_buf.handle);
        m.release(out_buf.handle);
        m.release(pipeline.handle);
        return Err(format!("GPU wait timed out: got {waited}, expected {serial}"));
    }
    if m.errors() != 0 {
        m.release(heap_buf.handle);
        m.release(out_buf.handle);
        m.release(pipeline.handle);
        return Err(format!("Metal command buffer reported {} error(s)", m.errors()));
    }

    // SAFETY: GPU finished `serial`; `out_buf.cpu` holds the shader output dword.
    let got_bits = unsafe { (out_buf.cpu as *const u32).read() };
    let exp_bits = a.mul_add(b, c).to_bits();

    m.release(heap_buf.handle);
    m.release(out_buf.handle);
    m.release(pipeline.handle);

    let mut info_c = 0u64;
    let mut info_e = 0u64;
    let mut info_g = 0u64;
    let mut info = InitArgs {
        abi: bridge::ABI,
        ok: 0,
        completion: (&mut info_c as *mut u64) as u64,
        errors: (&mut info_e as *mut u64) as u64,
        gpu_ns: (&mut info_g as *mut u64) as u64,
        max_buffer: 0,
        working_set: 0,
        unified: 0,
        max_samplers: 0,
        flags: 1,
        host_flags: 1,
        name: [0u8; 64],
        err: [0u8; 128],
        cache: [0u8; 512],
    };
    // SAFETY: `InitArgs` matches entry 0 (`init`).
    unsafe { m.bridge.call(Call::Init, &mut info) };
    let dev = bridge::text(&info.name);
    Ok((dev, got_bits, exp_bits))
}

/// Proof B: translates a real RDNA2 Vertex Shader + Pixel Shader pair through `hayt-shader`
/// (Direct-AIR 2.7 `HAIR`), compiles them into a Metal render pipeline via `Metal::render_pipeline`
/// (ABI 42, zero Wine, zero Mast), clears an offscreen 64x64 `RGBA8Unorm` texture to red,
/// draws a full-screen triangle whose vertex positions come from a real Metal vertex buffer and
/// whose color comes from the pixel shader's root constants `[r, g, b, a]`, downloads the texture
/// into a `0xAA`-poisoned shared buffer, and returns `(device_name, rgba_bytes)`.
#[cfg(target_os = "macos")]
pub fn proof_b_draw_triangle(
    width: u32,
    height: u32,
    color: [f32; 4],
) -> Result<(String, Vec<u8>), String> {
    let verts: [[f32; 4]; 3] = [
        [-1.0, -1.0, 0.0, 1.0],
        [3.0, -1.0, 0.0, 1.0],
        [-1.0, 3.0, 0.0, 1.0],
    ];
    proof_b_draw_verts(width, height, [1.0, 0.0, 0.0, 1.0], color, verts)
}

/// Proof B (`proof_b_draw`): translates a real RDNA2 Vertex Shader + Pixel Shader
/// through `hayt-shader` (Direct-AIR 2.7 `HAIR`), draws a triangle into a 64x64
/// `RGBA8Unorm` texture cleared to red `[255, 0, 0, 255]`, reads it back, and
/// checks every pixel inside and outside the triangle.
///
/// Returns `(device_name, rgba_bytes, inside_ok, outside_ok, inside_total, outside_total)`.
#[cfg(target_os = "macos")]
pub fn proof_b_draw() -> Result<(String, Vec<u8>, usize, usize, usize, usize), String> {
    let (w, h) = (64u32, 64u32);
    let clear = [1.0f32, 0.0, 0.0, 1.0];
    let color = [0.2f32, 0.6, 0.8, 1.0];
    let verts: [[f32; 4]; 3] = [
        [-0.75, -0.75, 0.0, 1.0],
        [0.75, -0.75, 0.0, 1.0],
        [-0.75, 0.75, 0.0, 1.0],
    ];
    let (dev, rgba) = proof_b_draw_verts(w, h, clear, color, verts)?;

    let bg = [
        (clear[0] * 255.0).round() as u8,
        (clear[1] * 255.0).round() as u8,
        (clear[2] * 255.0).round() as u8,
        (clear[3] * 255.0).round() as u8,
    ];
    let fg = [
        (color[0] * 255.0).round() as u8,
        (color[1] * 255.0).round() as u8,
        (color[2] * 255.0).round() as u8,
        (color[3] * 255.0).round() as u8,
    ];

    let (mut inside_ok, mut inside_total) = (0usize, 0usize);
    let (mut outside_ok, mut outside_total) = (0usize, 0usize);
    for py in 0..h {
        let ndc_y = 1.0 - 2.0 * (py as f32 + 0.5) / h as f32;
        for px in 0..w {
            let ndc_x = 2.0 * (px as f32 + 0.5) / w as f32 - 1.0;
            let off = ((py * w + px) * 4) as usize;
            let got = &rgba[off..off + 4];
            let diag = ndc_x + ndc_y;
            if diag.abs() < 1e-4 {
                // Skip exact hypotenuse center pixels (top-left tie-breaking edge).
                continue;
            }
            let inside = ndc_x > -0.75 && ndc_y > -0.75 && diag < 0.0;
            if inside {
                inside_total += 1;
                if got == fg {
                    inside_ok += 1;
                }
            } else {
                outside_total += 1;
                if got == bg {
                    outside_ok += 1;
                }
            }
        }
    }
    if inside_total == 0 || outside_total == 0 {
        return Err("proof_b_draw: degenerate triangle coverage".to_owned());
    }
    if inside_ok != inside_total || outside_ok != outside_total {
        return Err(format!(
            "proof_b_draw: pixel mismatch (inside {inside_ok}/{inside_total}, outside {outside_ok}/{outside_total})"
        ));
    }
    Ok((dev, rgba, inside_ok, outside_ok, inside_total, outside_total))
}

#[cfg(target_os = "macos")]
fn proof_b_draw_verts(
    width: u32,
    height: u32,
    clear: [f32; 4],
    color: [f32; 4],
    verts: [[f32; 4]; 3],
) -> Result<(String, Vec<u8>), String> {
    use hayt_shader::dxbc::{FourCC, Part};
    use hayt_shader::emit::root::{Visibility, with_root_signature};
    use hayt_shader::native::{
        HwStage, NativeProgram, RootParam, RootType, StageIo, Usage, VsInput,
    };

    let m = metal().ok_or_else(|| "Metal backend failed to initialize".to_owned())?;
    let opts = hayt_shader::emit::Options {
        air_direct: true,
        ..Default::default()
    };

    let sig_part = |semantic: &str, sys_value: u32| -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&1u32.to_le_bytes()); // element count = 1
        b.extend_from_slice(&8u32.to_le_bytes()); // offset to first element
        // ISG1/OSG1 row (32 bytes):
        b.extend_from_slice(&0u32.to_le_bytes()); // stream = 0
        b.extend_from_slice(&40u32.to_le_bytes()); // semantic name offset (8 + 32)
        b.extend_from_slice(&0u32.to_le_bytes()); // semantic index
        b.extend_from_slice(&sys_value.to_le_bytes()); // D3D_NAME (0=undefined, 1=position)
        b.extend_from_slice(&3u32.to_le_bytes()); // D3D_REGISTER_COMPONENT_FLOAT32
        b.extend_from_slice(&0u32.to_le_bytes()); // register 0
        b.extend_from_slice(&[0x0f, 0x0f, 0, 0]); // mask, read_write_mask
        b.extend_from_slice(&0u32.to_le_bytes()); // min precision = 0
        b.extend_from_slice(semantic.as_bytes());
        b.push(0);
        while b.len() % 4 != 0 {
            b.push(0);
        }
        b
    };

    // 1. Minimal RDNA2 vertex shader: pass-through POSITION0 (v4..v7) -> SV_Position (pos0).
    let vs_code: [u32; 3] = [
        0xF800_08CF,
        0x0706_0504, // exp pos0, v4, v5, v6, v7 done
        0xBF81_0000, // s_endpgm
    ];
    let vs_native = NativeProgram {
        stage: HwStage::Vs,
        wave64: true,
        vgprs: 8,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Vs {
            inputs: vec![VsInput {
                usage: Usage::Generic,
                row: 0,
                mask: 0xF,
                vgpr: 4,
            }],
            outputs: Vec::new(),
        },
        code: vs_code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let vs_isgn = sig_part("POSITION", 0);
    let vs_osgn = sig_part("SV_Position", 1);
    let vs_container = hayt_shader::Container {
        parts: vec![
            Part { fourcc: FourCC::ISG1, data: &vs_isgn },
            Part { fourcc: FourCC::OSG1, data: &vs_osgn },
        ],
    };
    let vs_ir = hayt_shader::ir::build(&vs_native.code, vs_native.wave64, vs_native.vgprs)
        .map_err(|e| format!("VS ir::build: {e}"))?;
    let vs_st = hayt_shader::structure::structure(&vs_ir)
        .map_err(|e| format!("VS structure: {e}"))?;
    let vs_res = hayt_shader::resource::track(&vs_ir, &vs_native.layout, vs_native.stage, Some(&vs_st))
        .map_err(|e| format!("VS resource::track: {e}"))?;
    let vs_io = hayt_shader::io::raise(&vs_ir, &vs_native)
        .map_err(|e| format!("VS io::raise: {e}"))?;
    let vs_host = hayt_shader::emit::emit_with(&vs_container, &vs_native, &vs_ir, &vs_st, &vs_io, &vs_res, opts.clone())
        .map_err(|e| format!("VS emit_with: {e}"))?;

    // 2. Minimal RDNA2 pixel shader: output root constants s[0:3] -> mrt0.
    let ps_code: [u32; 7] = [
        0x7E08_0200, // v_mov_b32 v4, s0
        0x7E0A_0201, // v_mov_b32 v5, s1
        0x7E0C_0202, // v_mov_b32 v6, s2
        0x7E0E_0203, // v_mov_b32 v7, s3
        0xF800_180F,
        0x0706_0504, // exp mrt0, v4, v5, v6, v7 done vm
        0xBF81_0000, // s_endpgm
    ];
    let ps_native = NativeProgram {
        stage: HwStage::Ps,
        wave64: true,
        vgprs: 8,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 4,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: Vec::new(),
        io: StageIo::Ps {
            inputs: Vec::new(),
            input_addr: 0,
            db_shader_control: 0,
            patches: Vec::new(),
        },
        code: ps_code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let ps_isgn = sig_part("SV_Position", 1);
    let ps_osgn = sig_part("SV_Target", 64);
    let ps_container = hayt_shader::Container {
        parts: vec![
            Part { fourcc: FourCC::ISG1, data: &ps_isgn },
            Part { fourcc: FourCC::OSG1, data: &ps_osgn },
        ],
    };
    let ps_ir = hayt_shader::ir::build(&ps_native.code, ps_native.wave64, ps_native.vgprs)
        .map_err(|e| format!("PS ir::build: {e}"))?;
    let ps_st = hayt_shader::structure::structure(&ps_ir)
        .map_err(|e| format!("PS structure: {e}"))?;
    let ps_res = hayt_shader::resource::track(&ps_ir, &ps_native.layout, ps_native.stage, Some(&ps_st))
        .map_err(|e| format!("PS resource::track: {e}"))?;
    let ps_io = hayt_shader::io::raise(&ps_ir, &ps_native)
        .map_err(|e| format!("PS io::raise: {e}"))?;
    let ps_host = hayt_shader::emit::emit_with(&ps_container, &ps_native, &ps_ir, &ps_st, &ps_io, &ps_res, opts)
        .map_err(|e| format!("PS emit_with: {e}"))?;

    let layout = crate::pipeline::layout::layout(
        &[(&vs_host, Visibility::Vertex), (&ps_host, Visibility::Pixel)],
        false,
        true,
    );
    let vs_c = with_root_signature(&vs_host.dxil, &layout.root.for_stage(Visibility::Vertex).serialize())
        .map_err(|e| format!("VS with_root_signature: {e}"))?;
    let ps_c = with_root_signature(&ps_host.dxil, &layout.root.for_stage(Visibility::Pixel).serialize())
        .map_err(|e| format!("PS with_root_signature: {e}"))?;

    let vs_hair = hayt_shader::emit::air::extract_hair_part(&vs_c)
        .ok_or_else(|| {
            hayt_shader::emit::air::dump_why_summary();
            "hayt-shader did not emit Direct-AIR HAIR for VS".to_owned()
        })?;
    let ps_hair = hayt_shader::emit::air::extract_hair_part(&ps_c)
        .ok_or_else(|| {
            hayt_shader::emit::air::dump_why_summary();
            "hayt-shader did not emit Direct-AIR HAIR for PS".to_owned()
        })?;
    eprintln!(
        "proof-b: vs_hair={} bytes, ps_hair={} bytes",
        vs_hair.len(),
        ps_hair.len()
    );

    let mut targets = RenderTargets::default();
    targets.colors[0] = format::mtl::RGBA8_UNORM;
    targets.samples = 1;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    targets.topology = 3; // MTLPrimitiveTopologyClassTriangle

    let mut name = [0u8; 40];
    name[..9].copy_from_slice(b"position0");
    let inputs = [VertexInput {
        name,
        format: 31, // MTLVertexFormatFloat4
        offset: 0,
        slot: 0,
        instanced: 0,
        step_rate: 0,
    }];

    let pipeline = m
        .render_pipeline(Program::Vertex(vs_hair), Some(ps_hair), &targets, &inputs)
        .map_err(|e| format!("Metal::render_pipeline: {e}"))?;

    // Triangle vertex buffer.
    let vb = m
        .new_buffer(4096)
        .ok_or_else(|| "new_buffer(vb) failed".to_owned())?;
    // SAFETY: `vb.cpu` is a valid resident shared buffer of 4096 bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(
            verts.as_ptr().cast::<u8>(),
            vb.cpu as *mut u8,
            std::mem::size_of_val(&verts),
        );
    }

    let row_bytes = (width as usize) * 4;
    let total_bytes = row_bytes * (height as usize);
    let tex = m
        .texture(TextureArgs {
            kind: 2, // MTLTextureType2D
            format: format::mtl::RGBA8_UNORM,
            width: u64::from(width),
            height: u64::from(height),
            depth: 1,
            layers: 1,
            levels: 1,
            samples: 1,
            usage: 1 | 4, // ShaderRead | RenderTarget
            storage: 2,   // Private
            ..Default::default()
        })
        .ok_or_else(|| "texture creation failed".to_owned())?;
    let rb = m
        .new_buffer(total_bytes)
        .ok_or_else(|| "new_buffer(readback) failed".to_owned())?;
    // Poison readback buffer with 0xAA.
    // SAFETY: `rb.cpu` is a valid resident shared buffer of `total_bytes`.
    unsafe {
        std::ptr::write_bytes(rb.cpu as *mut u8, 0xAA, total_bytes);
    }

    let ps_args: Vec<u8> = color.iter().flat_map(|f| f.to_bits().to_le_bytes()).collect();

    let mut stream = Stream::default();
    stream.pass(
        &[(
            stream::Attachment {
                texture: tex.handle,
                level: 0,
                slice: 0,
                load: 1,  // Clear to caller's background color.
                store: 0, // Store
            },
            clear,
        )],
        None,
        None,
        (width, height),
        1,
        1,
    );
    stream.render_pipeline(pipeline.handle, 0);
    stream.raster(0, 0, 0, [0.0; 3], 0); // cull none
    stream.viewports(&[[0.0, 0.0, width as f32, height as f32, 0.0, 1.0]]);
    stream.scissors(&[[0, 0, width, height]]);
    stream.vertex_buffers(&[(0, vb.handle, 0, 16)]);
    stream.args(stream::RenderStage::Fragment, (0, 0), &ps_args);
    stream.draw(3, 0, 3, 1, 0); // MTLPrimitiveTypeTriangle, 3 vertices
    stream.end_pass();
    stream.barrier();
    stream.download(
        tex.handle,
        0,
        0,
        [0, 0, 0],
        [width, height, 1],
        rb.handle,
        0,
        row_bytes as u64,
        total_bytes as u64,
    );

    let serial = m
        .submit(&mut stream)
        .map_err(|w| format!("Metal stream submit failed at word {w}"))?;
    let waited = m.wait(serial, Duration::from_secs(10));
    if waited < serial {
        m.release(rb.handle);
        m.release(tex.handle);
        m.release(vb.handle);
        m.release(pipeline.handle);
        return Err(format!("GPU wait timed out: got {waited}, expected {serial}"));
    }
    if m.errors() != 0 {
        m.release(rb.handle);
        m.release(tex.handle);
        m.release(vb.handle);
        m.release(pipeline.handle);
        return Err(format!("Metal command buffer reported {} error(s)", m.errors()));
    }

    let mut out = vec![0u8; total_bytes];
    // SAFETY: GPU finished `serial`; `rb.cpu` holds the readback bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(rb.cpu as *const u8, out.as_mut_ptr(), total_bytes);
    }

    m.release(rb.handle);
    m.release(tex.handle);
    m.release(vb.handle);
    m.release(pipeline.handle);

    let mut info_c = 0u64;
    let mut info_e = 0u64;
    let mut info_g = 0u64;
    let mut info = InitArgs {
        abi: bridge::ABI,
        ok: 0,
        completion: (&mut info_c as *mut u64) as u64,
        errors: (&mut info_e as *mut u64) as u64,
        gpu_ns: (&mut info_g as *mut u64) as u64,
        max_buffer: 0,
        working_set: 0,
        unified: 0,
        max_samplers: 0,
        flags: 1,
        host_flags: 1,
        name: [0u8; 64],
        err: [0u8; 128],
        cache: [0u8; 512],
    };
    // SAFETY: `InitArgs` matches entry 0 (`init`).
    unsafe { m.bridge.call(Call::Init, &mut info) };
    let dev = bridge::text(&info.name);
    Ok((dev, out))
}

/// A compute pipeline: its handle and thread-group size.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ComputePipeline {
    pub(crate) handle: Handle,
    pub(crate) threads: [u64; 3],
}

/// A render pipeline: its handle and, for a mesh pipeline, its programs'
/// thread-group size.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RenderPipeline {
    pub(crate) handle: Handle,
    pub(crate) threads: [u64; 3],
}

/// The programs before a render pipeline's fragment program.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Program<'a> {
    Vertex(&'a [u8]),
    Mesh(&'a [u8]),
    /// A vertex program feeding a geometry program (triangles in), through
    /// the shader converter's emulation; the pipeline's `threads` are its
    /// [`stream::GeometrySizes`].
    Geometry { vertex: &'a [u8], geometry: &'a [u8] },
}

/// What a render pipeline is made of besides its programs.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RenderTargets {
    /// `MTLPixelFormat` per target (0: none), depth and stencil formats.
    pub(crate) colors: [u64; 8],
    pub(crate) depth: u64,
    pub(crate) stencil: u64,
    pub(crate) samples: u64,
    pub(crate) alpha_to_coverage: bool,
    /// [`blend_word`] per target.
    pub(crate) blend: [u64; 8],
    /// A vertex pipeline's `MTLPrimitiveTopologyClass`.
    pub(crate) topology: u64,
}

#[cfg(any(windows, target_os = "macos"))]
/// Memory wrapped as a Metal buffer: its handle and GPU address.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Wrapped {
    pub(crate) handle: Handle,
    pub(crate) gpu: u64,
}

#[cfg(any(windows, target_os = "macos"))]
/// A shared, untracked Metal buffer allocated for backing physical pages.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SharedBuffer {
    pub(crate) handle: Handle,
    pub(crate) gpu: u64,
    pub(crate) cpu: usize,
}

#[cfg(any(windows, target_os = "macos"))]
/// A texture or sampler: its handle and the resource id heap entries hold.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Object {
    pub(crate) handle: Handle,
    pub(crate) resource_id: u64,
}

#[cfg(any(windows, target_os = "macos"))]
impl Metal {
    /// Wraps `len` bytes of our memory at `va` (both page-aligned) as a Metal
    /// buffer, with no copy; resident until released.
    pub(crate) fn wrap(&self, va: *const u8, len: usize) -> Option<Wrapped> {
        let mut a = WrapArgs { va: va as u64, len: len as u64, ..Default::default() };
        // SAFETY: the entry's struct; the memory is the caller's to share.
        unsafe { self.bridge.call(Call::Wrap, &mut a) };
        (a.ok != 0).then_some(Wrapped { handle: a.handle, gpu: a.gpu })
    }

    /// As [`Metal::wrap`], but the buffer is not resident: nothing the GPU
    /// does may reach it before [`Metal::make_resident`] and the submission
    /// after it. Its pages are not wired until then.
    pub(crate) fn wrap_deferred(&self, va: *const u8, len: usize) -> Option<Wrapped> {
        let mut a = WrapArgs { va: va as u64, len: len as u64, ok: 2, ..Default::default() };
        // SAFETY: the entry's struct; the memory is the caller's to share.
        unsafe { self.bridge.call(Call::Wrap, &mut a) };
        (a.ok != 0).then_some(Wrapped { handle: a.handle, gpu: a.gpu })
    }

    /// Makes a buffer of [`Metal::wrap_deferred`] resident, and returns
    /// when it is (the set committed and asked to be resident): work the
    /// GPU already has may reach it at once. One that is resident stays so.
    pub(crate) fn make_resident(&self, handle: Handle) {
        let mut a = ResidentArgs { handle };
        // SAFETY: the entry's struct; the handle is a live buffer's.
        unsafe { self.bridge.call(Call::Resident, &mut a) };
    }

    /// Allocates a shared, untracked Metal buffer of `len` zeroed bytes,
    /// resident until released (directly or via its owning heap).
    pub(crate) fn new_buffer(&self, len: usize) -> Option<SharedBuffer> {
        self.allocate_buffer(len, 0)
    }

    /// Only expose the GPU handle. The download must write every block
    /// the following upload reads, including partial edge blocks.
    pub(crate) fn blit_scratch(&self, bytes: usize) -> Option<Handle> {
        static SKIP_CLEAR: OnceLock<bool> = OnceLock::new();
        let skip = *SKIP_CLEAR.get_or_init(|| crate::switch::on("HAYT_METAL_BLIT_SCRATCH"));
        self.allocate_buffer(bytes.next_multiple_of(1 << 16), if skip { 3 } else { 0 }).map(|b| b.handle)
    }

    /// As [`Metal::new_buffer`], but the buffer is of its own (in no heap)
    /// and not resident: nothing the GPU does may reach it before
    /// [`Metal::make_resident`]. A page of it nothing writes does not exist
    /// until then (`HAYT_METAL_ALIAS_LAZY`).
    pub(crate) fn new_buffer_deferred(&self, len: usize) -> Option<SharedBuffer> {
        self.allocate_buffer(len, 2)
    }

    // Call 16 replaces its input mode with the success flag.
    fn allocate_buffer(&self, len: usize, mode: u64) -> Option<SharedBuffer> {
        let mut a = NewBufferArgs { len: len as u64, ok: mode, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::NewBuffer, &mut a) };
        (a.ok == 1 && a.cpu != 0).then_some(SharedBuffer {
            handle: a.handle,
            gpu: a.gpu,
            cpu: a.cpu as usize,
        })
    }

    /// `HAYT_METAL_RT`: the device's sizes of the structures `descs` describe, written into
    /// them; false on a device with no ray tracing. One call for a title call's structures.
    pub(crate) fn structure_sizes(&self, descs: &mut [bridge::RtDesc]) -> bool {
        let mut a = bridge::StructureArgs { op: 0, count: descs.len() as u64, descs: descs.as_mut_ptr() as u64, ..Default::default() };
        // SAFETY: the entry's struct; the descriptions and the geometry words they name live
        // through the call.
        unsafe { self.bridge.call(Call::Structure, &mut a) };
        a.ok != 0
    }

    /// `HAYT_METAL_RT`: a Metal acceleration structure of `size` bytes, resident until
    /// released; its resource ID is what an indirect instance names it by.
    pub(crate) fn structure(&self, size: u64) -> Option<Object> {
        let mut a = bridge::StructureArgs { op: 1, size, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Structure, &mut a) };
        (a.ok != 0).then_some(Object { handle: a.handle, resource_id: a.resource_id })
    }
}

impl Metal {

    /// After all prebuild workers join, persist the last batch and return
    /// binary archive hits, successful additions, failures and save status.
    pub(crate) fn flush_archive(&self) -> [u64; 4] {
        let mut report = [0u64; 4];
        // SAFETY: entry 24 writes exactly four u64 words synchronously.
        unsafe { self.bridge.call(Call::FlushArchive, &mut report) };
        report
    }

    /// Queries binary archive & compiler statistics (optionally flushing first).
    pub(crate) fn archive_stats(&self, flush: bool) -> bridge::ArchiveStatsArgs {
        let mut a = bridge::ArchiveStatsArgs {
            flush: u64::from(flush),
            ..Default::default()
        };
        // SAFETY: entry 25 reads/writes `ArchiveStatsArgs`.
        unsafe { self.bridge.call(Call::ArchiveStats, &mut a) };
        a
    }

    /// Human-readable summary of Metal compiler & binary archive activity.
    pub(crate) fn archive_summary(&self) -> String {
        let s = self.archive_stats(false);
        format!(
            "compiler={} enabled={} shards_loaded={} shards_written={} hits={} misses={} failures={}",
            if s.compiler_mtl4 != 0 { "metal4" } else { "metal3" },
            s.enabled,
            s.shards_loaded,
            s.shards_written,
            s.hits,
            s.misses,
            s.add_failures + s.save_failures + s.rename_failures,
        )
    }

    /// Stage-2 Metal IR pre-warming: converts a DXIL container carrying its
    /// per-stage root signature into the Metal `.ir` disk cache without
    /// creating a pipeline state object.
    pub(crate) fn warm_shader_ir(&self, dxil: &[u8], compute: bool) -> Result<(), String> {
        let mut a = PipelineArgs {
            kind: bridge::WARM_IR_ONLY | if compute { bridge::WARM_IR_COMPUTE } else { 0 },
            dxil: dxil.as_ptr() as u64,
            len: dxil.len() as u64,
            ok: 0,
            handle: 0,
            threads: [0; 3],
            convert_us: 0,
            build_us: 0,
            err: [0; 256],
        };
        // SAFETY: the entry's struct; `dxil` outlives the call.
        unsafe { self.bridge.call(Call::Pipeline, &mut a) };
        if a.ok != 1 {
            return Err(bridge::text(&a.err));
        }
        Ok(())
    }

    /// Releases a handle the library handed out.
    pub(crate) fn release(&self, handle: Handle) {
        let mut a = ReleaseArgs { handle };
        // SAFETY: the entry's struct; the handle is no longer used.
        unsafe { self.bridge.call(Call::Release, &mut a) };
    }

    /// Aliases `[src, src + size)` onto `[target, target + size)` in this task
    /// via native `mach_vm_remap` on the Unix side.
    ///
    /// # Safety
    /// Both ranges must be page-aligned and owned by the caller.
    pub(crate) unsafe fn vm_remap(&self, target: u64, src: u64, size: u64, flags: i32) -> (bool, i32, u64) {
        let mut a = VmRemapArgs {
            target,
            src,
            size,
            flags: flags as u64,
            ..Default::default()
        };
        // SAFETY: the entry's struct; caller upholds alignment and ownership.
        unsafe { self.bridge.call(Call::VmRemap, &mut a) };
        (a.ok != 0, a.kr as u32 as i32, a.out_addr)
    }

    /// Detaches `[target, target + size)` back to fresh zeroed anonymous RW pages
    /// via native `mmap(MAP_PRIVATE | MAP_FIXED | MAP_ANON)` on the Unix side.
    ///
    /// # Safety
    /// The caller must own `[target, target + size)`.
    pub(crate) unsafe fn vm_detach(&self, target: u64, size: u64) -> bool {
        let mut a = VmDetachArgs { target, size, ok: 0 };
        // SAFETY: the entry's struct; caller owns the mapping.
        unsafe { self.bridge.call(Call::VmDetach, &mut a) };
        a.ok != 0
    }

    /// Queries macOS host memory counters (`hw.memsize`, `kern.memorystatus_level`,
    /// `vm.compressor_bytes_used`, `vm.swapusage`) via native `sysctlbyname`.
    pub(crate) fn host_memory(&self) -> Option<(u64, u64, Option<u64>, Option<u64>)> {
        let mut a = HostMemoryArgs::default();
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::HostMemory, &mut a) };
        (a.ok != 0).then_some((
            a.total,
            a.level,
            (a.has_compressor != 0).then_some(a.compressor),
            (a.has_swap != 0).then_some(a.swap),
        ))
    }

    /// A compute pipeline from a DXIL container that carries its root
    /// signature.
    pub(crate) fn compute_pipeline(&self, dxil: &[u8]) -> Result<ComputePipeline, String> {
        let mut a = PipelineArgs {
            kind: cached_kind(),
            dxil: dxil.as_ptr() as u64,
            len: dxil.len() as u64,
            ok: 0,
            handle: 0,
            threads: [0; 3],
            convert_us: 0,
            build_us: 0,
            err: [0; 256],
        };
        #[cfg(windows)]
        let recording = capture::pipeline(a.kind);
        // SAFETY: the entry's struct; `dxil` outlives the call.
        unsafe { self.bridge.call(Call::Pipeline, &mut a) };
        #[cfg(windows)]
        if let Some(recording) = recording {
            recording.compute(&a, dxil);
        }
        note_not_cached(a.ok);
        if a.ok != 1 {
            return Err(bridge::text(&a.err));
        }
        tracing::debug!(convert_us = a.convert_us, build_us = a.build_us, "metal: compute pipeline");
        Ok(ComputePipeline { handle: a.handle, threads: a.threads })
    }
}

/// The bridge's arguments for a render pipeline: the one place they are
/// made, so that [`render_key`] hashes exactly what the bridge reads.
/// Leaves `cached_kind()` unset on `kind`.
fn render_args(
    first: Program<'_>,
    fragment: Option<&[u8]>,
    targets: &RenderTargets,
    inputs: &[VertexInput],
) -> bridge::GraphicsArgs {
    let mut input = [VertexInput::default(); 16];
    for (to, from) in input.iter_mut().zip(inputs) {
        *to = *from;
    }
    let (kind, first, geometry) = match first {
        Program::Vertex(v) => (1, v, None),
        Program::Mesh(m) => (2, m, None),
        Program::Geometry { vertex, geometry } => (3, vertex, Some(geometry)),
    };
    bridge::GraphicsArgs {
        kind,
        first: first.as_ptr() as u64,
        first_len: first.len() as u64,
        geometry: geometry.map_or(0, |g| g.as_ptr() as u64),
        geometry_len: geometry.map_or(0, |g| g.len() as u64),
        fragment: fragment.map_or(0, |f| f.as_ptr() as u64),
        fragment_len: fragment.map_or(0, |f| f.len() as u64),
        colors: targets.colors,
        depth: targets.depth,
        stencil: targets.stencil,
        samples: targets.samples,
        alpha_to_coverage: u64::from(targets.alpha_to_coverage),
        topology: targets.topology,
        blend: targets.blend,
        inputs: inputs.len().min(16) as u64,
        input,
        ok: 0,
        handle: 0,
        threads: [0; 3],
        convert_us: 0,
        build_us: 0,
        err: [0; 256],
    }
}

/// What a render pipeline is made of: a hash of the arguments the bridge
/// gets for it ([`render_args`]), the programs by their bytes. Equal keys
/// make equal `MTLRenderPipelineState`s; what Metal sets per draw (depth
/// and stencil, cull, winding, fill, depth bias and clip) is not in them.
pub(crate) fn render_key(
    first: Program<'_>,
    fragment: Option<&[u8]>,
    targets: &RenderTargets,
    inputs: &[VertexInput],
) -> [u8; 32] {
    let a = render_args(first, fragment, targets, inputs);
    // Every field by name, outputs too: a field added to the arguments
    // does not compile until it is hashed here or said to be an output.
    let bridge::GraphicsArgs {
        kind,
        first: _,
        first_len: _,
        geometry: _,
        geometry_len: _,
        fragment: _,
        fragment_len: _,
        colors,
        depth,
        stencil,
        samples,
        alpha_to_coverage,
        topology,
        blend,
        inputs: count,
        input,
        ok: _,
        handle: _,
        threads: _,
        convert_us: _,
        build_us: _,
        err: _,
    } = a;
    let mut h = blake3::Hasher::new();
    let word = |h: &mut blake3::Hasher, v: u64| {
        h.update(&v.to_le_bytes());
    };
    word(&mut h, kind);
    // The programs' bytes (the pointers above are into these), each with
    // its length and whether there is one.
    let geometry = match first {
        Program::Geometry { geometry, .. } => Some(geometry),
        _ => None,
    };
    let first = match first {
        Program::Vertex(v) | Program::Mesh(v) | Program::Geometry { vertex: v, .. } => v,
    };
    for bytes in [Some(first), geometry, fragment] {
        word(&mut h, bytes.map_or(u64::MAX, |b| b.len() as u64));
        h.update(bytes.unwrap_or_default());
    }
    for v in colors.into_iter().chain([depth, stencil, samples, alpha_to_coverage, topology]).chain(blend) {
        word(&mut h, v);
    }
    word(&mut h, count);
    for e in &input[..count as usize] {
        let VertexInput { name, format, offset, slot, instanced, step_rate } = *e;
        h.update(&name);
        for v in [format, offset, slot, instanced, step_rate] {
            word(&mut h, v);
        }
    }
    *h.finalize().as_bytes()
}

impl Metal {
    /// A render pipeline from a vertex (or, with `mesh`, a mesh) program and
    /// an optional fragment program, each a DXIL container that carries its
    /// own root signature.
    pub(crate) fn render_pipeline(
        &self,
        first: Program<'_>,
        fragment: Option<&[u8]>,
        targets: &RenderTargets,
        inputs: &[VertexInput],
    ) -> Result<RenderPipeline, String> {
        let mesh = matches!(first, Program::Mesh(_));
        let mut a = render_args(first, fragment, targets, inputs);
        a.kind |= cached_kind();
        #[cfg(windows)]
        let recording = capture::pipeline(a.kind);
        // SAFETY: the entry's struct; the containers outlive the call.
        unsafe { self.bridge.call(Call::Graphics, &mut a) };
        #[cfg(windows)]
        if let Some(recording) = recording {
            let (program, geometry) = match first {
                Program::Vertex(v) | Program::Mesh(v) => (v, &[][..]),
                Program::Geometry { vertex, geometry } => (vertex, geometry),
            };
            recording.graphics(&a, [program, geometry, fragment.unwrap_or_default()]);
        }
        note_not_cached(a.ok);
        if a.ok != 1 {
            return Err(bridge::text(&a.err));
        }
        tracing::debug!(convert_us = a.convert_us, build_us = a.build_us, mesh, "metal: render pipeline");
        Ok(RenderPipeline { handle: a.handle, threads: a.threads })
    }

    /// `HAYT_WIRE_OVERLAY`: a vertex (or, with `mesh`, a mesh) program (a DXIL container carrying its
    /// root signature) with the bridge's wire coverage fragment program (kind flag [`bridge::WIRE_OVERLAY`]):
    /// an `R16Float` target with additive blending, an `R32Float` one that keeps the most, no depth.
    #[cfg(any(windows, target_os = "macos"))]
    pub(crate) fn wire_overlay_pipeline(&self, first: &[u8], mesh: bool, topology: u64) -> Result<Handle, String> {
        let one = 1; // MTLBlendFactorOne
        let mut colors = [0; 8];
        colors[0] = format::mtl::R16_FLOAT;
        colors[1] = format::mtl::R32_FLOAT;
        let mut blend = [0; 8];
        blend[0] = blend_word(true, [one, one, 0], [one, one, 0], 15);
        blend[1] = blend_word(true, [one, one, 4], [one, one, 4], 15); // MTLBlendOperationMax
        let mut a = bridge::GraphicsArgs {
            kind: (if mesh { 2 } else { 1 }) | bridge::WIRE_OVERLAY,
            first: first.as_ptr() as u64,
            first_len: first.len() as u64,
            geometry: 0,
            geometry_len: 0,
            fragment: 0,
            fragment_len: 0,
            colors,
            depth: 0,
            stencil: 0,
            samples: 1,
            alpha_to_coverage: 0,
            topology,
            blend,
            inputs: 0,
            input: [VertexInput::default(); 16],
            ok: 0,
            handle: 0,
            threads: [0; 3],
            convert_us: 0,
            build_us: 0,
            err: [0; 256],
        };
        #[cfg(windows)]
        let recording = capture::pipeline(a.kind);
        // SAFETY: the entry's struct; the container outlives the call.
        unsafe { self.bridge.call(Call::Graphics, &mut a) };
        #[cfg(windows)]
        if let Some(recording) = recording {
            recording.graphics(&a, [first, &[], &[]]);
        }
        if a.ok != 1 {
            return Err(bridge::text(&a.err));
        }
        Ok(a.handle)
    }
}

#[cfg(any(windows, target_os = "macos"))]
impl Metal {
    /// A depth-stencil state.
    pub(crate) fn depth_state(&self, mut desc: DepthArgs) -> Option<Handle> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Depth, &mut desc) };
        (desc.ok != 0).then_some(desc.handle)
    }

    /// Encodes `stream` into one command buffer and commits it; the serial
    /// [`Metal::completed`] reaches when the GPU has finished it, or the
    /// word where decoding stopped.
    #[cfg(any(windows, target_os = "macos"))]
    pub(crate) fn submit(&self, stream: &mut Stream) -> Result<u64, u64> {
        let words = stream.sealed();
        let mut a = SubmitArgs { stream: words.as_ptr() as u64, words: words.len() as u64, ..Default::default() };
        // SAFETY: the entry's struct; the stream and its argument bytes
        // outlive the call (the library copies arguments as it encodes).
        let began = Instant::now();
        unsafe { self.bridge.call(Call::Submit, &mut a) };
        SUBMIT_ALL_NS.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if a.ok == 0 { Err(a.bad) } else { Ok(a.serial) }
    }

    /// [`Metal::submit`] of a stream sealed already ([`Stream::sealed`]),
    /// which nothing recorded into since.
    pub(crate) fn submit_words(&self, words: &[u64]) -> Result<u64, u64> {
        let mut a = SubmitArgs { stream: words.as_ptr() as u64, words: words.len() as u64, ..Default::default() };
        // SAFETY: the entry's struct; the words and the argument bytes they
        // point at outlive the call.
        let began = Instant::now();
        unsafe { self.bridge.call(Call::Submit, &mut a) };
        SUBMIT_ALL_NS.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if a.ok == 0 { Err(a.bad) } else { Ok(a.serial) }
    }

    /// The last serial the GPU finished (monotonic across `COMPLETED` and `wait`).
    pub(crate) fn completed(&self) -> u64 {
        COMPLETED.load(Ordering::Acquire).max(DONE_HIGH_WATER.load(Ordering::Acquire))
    }

    /// Command buffers that ended in an error so far.
    pub(crate) fn errors(&self) -> u64 {
        ERRORS.load(Ordering::Relaxed)
    }

    /// Waits until the GPU has finished `serial` or `timeout` passed; the
    /// last serial finished.
    pub(crate) fn wait(&self, serial: u64, timeout: Duration) -> u64 {
        let mut a = WaitArgs { serial, timeout_ms: timeout.as_millis() as u64, done: 0 };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Wait, &mut a) };
        if a.done != 0 {
            DONE_HIGH_WATER.fetch_max(a.done, Ordering::Release);
        }
        a.done
    }

    /// A texture, resident until released.
    pub(crate) fn texture(&self, mut desc: TextureArgs) -> Option<Object> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Texture, &mut desc) };
        (desc.ok != 0).then_some(Object { handle: desc.handle, resource_id: desc.resource_id })
    }

    /// A view of a texture (another format, type, levels, slices or
    /// channel order).
    /// A typed buffer view: `width` texels of Metal pixel format `format`
    /// (`bytes` each) over buffer `buffer` from byte `offset` (16-byte
    /// aligned).
    pub(crate) fn buffer_view(&self, buffer: Handle, offset: u64, width: u64, format: u64, bytes: u64) -> Option<Object> {
        let mut a = bridge::BufferViewArgs { buffer, offset, width, format, bytes_per_texel: bytes, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::BufferView, &mut a) };
        (a.ok != 0).then_some(Object { handle: a.handle, resource_id: a.resource_id })
    }

    pub(crate) fn texture_view(&self, mut desc: ViewArgs) -> Option<Object> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::View, &mut desc) };
        (desc.ok != 0).then_some(Object { handle: desc.handle, resource_id: desc.resource_id })
    }

    /// A sampler that heaps can hold.
    pub(crate) fn sampler(&self, mut desc: SamplerArgs) -> Option<Object> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Sampler, &mut desc) };
        (desc.ok != 0).then_some(Object { handle: desc.handle, resource_id: desc.resource_id })
    }

    /// Copies a 2D region of level 0, slice 0 of a shared texture from
    /// (`upload`) or into `memory`, rows `row_bytes` apart, on the CPU.
    #[cfg(all(test, hayt_dxc_metal))]
    pub(crate) fn texture_region(&self, texture: Handle, upload: bool, size: (u32, u32), memory: *mut u8, row_bytes: usize) {
        let mut a = RegionArgs {
            texture,
            write: u64::from(upload),
            width: u64::from(size.0),
            height: u64::from(size.1),
            depth: 1,
            memory: memory as u64,
            row_bytes: row_bytes as u64,
            image_bytes: (row_bytes * size.1 as usize) as u64,
            ..Default::default()
        };
        // SAFETY: the entry's struct; `memory` holds the region's rows.
        unsafe { self.bridge.call(Call::Region, &mut a) };
    }
}

#[cfg(any(windows, target_os = "macos", test))]
/// Summary of per-frame present intervals in a reporting window.
#[derive(Default, Debug, Clone, Copy, PartialEq)]
struct FrameTimeSummary {
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    max_ms: f64,
    over_100ms: u32,
}

#[cfg(any(windows, target_os = "macos", test))]
/// Per-frame interval collector for `HAYT_METAL_STATS=1`.
#[derive(Default)]
struct FrameTimes {
    samples: Vec<u64>,
}

#[cfg(any(windows, target_os = "macos", test))]
impl FrameTimes {
    fn push(&mut self, ns: u64) {
        self.samples.push(ns);
    }

    fn take_summary(&mut self) -> FrameTimeSummary {
        let n = self.samples.len();
        if n == 0 {
            return FrameTimeSummary::default();
        }
        self.samples.sort_unstable();
        let last = n - 1;
        let p50_ns = if n % 2 == 1 {
            self.samples[n / 2] as f64
        } else {
            (self.samples[n / 2 - 1] as f64 + self.samples[n / 2] as f64) * 0.5
        };
        let summary = FrameTimeSummary {
            p50_ms: p50_ns / 1e6,
            p95_ms: self.samples[last * 95 / 100] as f64 / 1e6,
            p99_ms: self.samples[last * 99 / 100] as f64 / 1e6,
            max_ms: self.samples[last] as f64 / 1e6,
            over_100ms: self.samples.iter().filter(|&&ns| ns >= 100_000_000).count() as u32,
        };
        self.samples.clear();
        if self.samples.capacity() > 2048 {
            self.samples.shrink_to(2048);
        }
        summary
    }
}

#[cfg(any(windows, target_os = "macos"))]
/// The window's layer and what presenting cost.
#[derive(Default)]
struct Presenting {
    budget: crate::frame_budget::Budget,
    /// The window, once it has a layer.
    window: Option<usize>,
    /// When the next try for a layer may come, after a failed one.
    retry: Option<Instant>,
    failures: u32,
    /// Since the last report: frames, CPU in our call, and the first frame's time.
    frames: u64,
    cpu_ns: u64,
    since: Option<Instant>,
    size: (u64, u64),
    /// The frame before's present, the longest frame and the frames longer
    /// than [`hitch_ms`] since the last report, and what the pipelines made
    /// and the wraps counted at the frame before (for a long frame's line).
    last: Option<Instant>,
    worst_ns: u64,
    hitches: u32,
    before: ([u64; 4], usize),
    /// At the frame before: the guard lock's waits (us), and the bridge's
    /// submit, the GPU's busy and the uploads' time (ns), all since the start.
    clocks: [u64; 4],
    /// The GPU's busy time since the start, summed from [`GPU_NS`] (which
    /// the frame line resets), and what that showed at the frame before.
    gpu_all: u64,
    gpu_seen: u64,
    /// Frames since the last report done with `HAYT_METAL_CLEAN_VERIFY`'s fast checks.
    fast_verify_frames: u64,
    /// Per-frame present intervals in the current reporting window (`HAYT_METAL_STATS=1`).
    frame_times: FrameTimes,
}

/// mac, diagnostics: `HAYT_METAL_HITCH_MS=<n>` (off unless set) writes a
/// line for every frame longer than `n` ms, with the pipelines made and the
/// memory wrapped during it, so that what stands near it in the log (a
/// shader translated, a texture made again, a storage burst) can be read
/// against it. The frame line always has the window's longest frame
/// (`worst_ms`), and with the switch the count of such frames (`hitches`).
/// The time in the bridge's submit calls, never reset: for a long frame's
/// line (`HAYT_METAL_HITCH_MS`) to take the difference of.
#[cfg(any(windows, target_os = "macos"))]
static SUBMIT_ALL_NS: AtomicU64 = AtomicU64::new(0);

#[cfg(any(windows, target_os = "macos"))]
/// When the last frame was presented, in nanoseconds since [`epoch`] (0: none yet).
static LAST_PRESENT_NS: AtomicU64 = AtomicU64::new(0);

#[cfg(any(windows, target_os = "macos"))]
fn epoch() -> Instant {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

#[cfg(any(windows, target_os = "macos"))]
/// mac, diagnostics: `HAYT_METAL_HITCH_STACKS=<n>` (off unless set; with
/// `HAYT_METAL_HITCH_MS`) has `dump` called while a frame is overdue, at
/// most `n` times in a run: every thread's stack at the moment the title
/// stands still, which a line written after the frame cannot give. Only
/// where frames came at 12 a second or more before it (not while loading).
/// A stall observer (given the loader's `dump_stacks`) does the same for a
/// title that stops for good.
pub(crate) fn watch_hitches(dump: fn()) {
    let most: u32 = std::env::var("HAYT_METAL_HITCH_STACKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
    let limit = hitch_ms();
    if limit == 0 {
        return;
    }
    let _ = std::thread::Builder::new().name("hayt hitch watch".into()).spawn(move || {
        let (mut dumped, mut seen) = (0u32, 0u64);
        // A title that stops for good (with `HAYT_METAL_HITCH_MS` alone):
        // the stacks once when no frame has come for `FROZEN_S` seconds and
        // once more `FROZEN_S` later, to tell threads that wait for each
        // other from ones that are slow; at most `FREEZES` such stops a run.
        const FROZEN_S: u64 = 5;
        const FREEZES: u32 = 2;
        let (mut freezes, mut frozen_at, mut frozen_dumps) = (0u32, 0u64, 0u64);
        loop {
            std::thread::sleep(Duration::from_millis(10));
            let last = LAST_PRESENT_NS.load(Ordering::Relaxed);
            let usual = FRAME_NS.load(Ordering::Relaxed);
            if last == 0 || usual == 0 || usual > 83_000_000 {
                continue;
            }
            let overdue = (epoch().elapsed().as_nanos() as u64).saturating_sub(last);
            if frozen_at != last {
                (frozen_at, frozen_dumps) = (last, 0);
            }
            if freezes < FREEZES && frozen_dumps < 2 && overdue >= (frozen_dumps + 1) * FROZEN_S * 1_000_000_000 {
                frozen_dumps += 1;
                if frozen_dumps == 2 {
                    freezes += 1;
                }
                eprintln!(
                    "Hayt: no frame for {} s, dump {frozen_dumps} of 2 (HAYT_METAL_HITCH_MS); every thread's stack follows",
                    overdue / 1_000_000_000
                );
                dump();
                eprintln!("Hayt: frozen, dump {frozen_dumps}: stacks done");
            }
            if dumped < most && last != seen && overdue >= limit * 1_000_000 {
                seen = last;
                dumped += 1;
                eprintln!("Hayt: hitch {dumped} of {most}: no frame for {} ms (HAYT_METAL_HITCH_STACKS); every thread's stack follows", overdue / 1_000_000);
                dump();
                eprintln!("Hayt: hitch {dumped}: stacks done");
            }
        }
    });
}

#[cfg(any(windows, target_os = "macos"))]
fn hitch_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| std::env::var("HAYT_METAL_HITCH_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

#[cfg(any(windows, target_os = "macos"))]
/// How often the frame line is written.
const REPORT: Duration = Duration::from_secs(5);
#[cfg(any(windows, target_os = "macos"))]
/// Frames between checks that the drawable still has the window's size.
pub(crate) const REFIT: u64 = 30;
#[cfg(any(windows, target_os = "macos"))]
/// Tries for a layer before presenting stops for the run.
const TRIES: u32 = 20;

#[cfg(any(windows, target_os = "macos"))]
/// Every title frame's time (present to present), for the frame line.
static FRAME_NS: AtomicU64 = AtomicU64::new(0);
#[cfg(any(windows, target_os = "macos"))]
static HAS_LAYER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(any(windows, target_os = "macos"))]
impl Metal {
    /// mac: gives the bridge the layer's own panels that changed
    /// (`crate::overlay::mac`), drawn for a drawable of `size` (the last
    /// present's), and the options the settings menu asked for
    /// (`crate::live`). On the presenting thread, under its lock.
    fn panels(&self, size: (u64, u64)) {
        for (slot, value) in crate::live::take() {
            let mut args = PanelArgs { op: 2, slot, value, ..Default::default() };
            // SAFETY: the entry's struct.
            unsafe { self.bridge.call(Call::Panel, &mut args) };
            crate::live::answered(slot, args.value, args.ok != 0);
        }
        for change in crate::overlay::mac::changes(size.0 as u32, size.1 as u32) {
            let mut args = match &change.picture {
                Some((width, height, pixels, inset)) => PanelArgs {
                    op: 0,
                    slot: change.place,
                    width: u64::from(*width),
                    height: u64::from(*height),
                    pitch: u64::from(*width) * 4,
                    pixels: pixels.as_ptr() as u64,
                    place: change.place,
                    inset: u64::from(*inset),
                    ..Default::default()
                },
                None => PanelArgs { op: 1, slot: change.place, ..Default::default() },
            };
            // SAFETY: the entry's struct; the pixels live until the call
            // returns, and the bridge copies them into its texture.
            unsafe { self.bridge.call(Call::Panel, &mut args) };
        }
    }

    /// The device's memory now (`governor`): `target` is what the layer
    /// aims to stay under, 0 for none; with `detail` the pools are counted.
    pub(crate) fn memory(&self, target: u64, detail: bool) -> bridge::MemoryArgs {
        let mut args = bridge::MemoryArgs { target, detail: u64::from(detail), ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Memory, &mut args) };
        args
    }

    /// The size and alignment a private texture of `desc` takes in a heap
    /// (`poolheap`); `None` for one a heap cannot hold.
    pub(crate) fn heap_texture_size(&self, desc: &TextureArgs) -> Option<(u64, u64)> {
        let mut a = Self::placed_args(0, desc);
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Placed, &mut a) };
        (a.ok != 0 && a.align != 0).then_some((a.size, a.align))
    }

    /// A private placement heap of `size` bytes, resident until released
    /// (`poolheap`): its handle and the size it was made with.
    pub(crate) fn placement_heap(&self, size: u64) -> Option<(Handle, u64)> {
        let mut a = bridge::PlacedArgs { op: 1, size, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Placed, &mut a) };
        (a.ok != 0).then_some((a.handle, a.size))
    }

    /// A texture of `desc` in placement heap `heap` at `offset` (on the
    /// alignment [`Metal::heap_texture_size`] gives, its size inside the
    /// heap): it shares memory with every texture of the heap its range
    /// meets.
    pub(crate) fn placed_texture(&self, heap: Handle, offset: u64, desc: &TextureArgs) -> Option<Object> {
        let mut a = bridge::PlacedArgs { heap, offset, ..Self::placed_args(2, desc) };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Placed, &mut a) };
        (a.ok != 0).then_some(Object { handle: a.handle, resource_id: a.resource_id })
    }

    /// `HAYT_DIRECT_TEXTURES`: a shared buffer of `len` zeroed bytes, resident, over the whole of a
    /// placement heap of its own ([`Metal::direct_texture`]); `None` also with an older bridge.
    pub(crate) fn direct_heap(&self, len: usize) -> Option<SharedBuffer> {
        let mut a = bridge::PlacedArgs { op: 3, size: len as u64, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Placed, &mut a) };
        (a.ok != 0 && a.handle != 0 && a.offset != 0).then_some(SharedBuffer {
            handle: a.handle,
            gpu: a.resource_id,
            cpu: a.offset as usize,
        })
    }

    /// The size and alignment a texture of `desc` takes over a shared buffer's bytes.
    pub(crate) fn direct_size(&self, desc: &TextureArgs) -> Option<(u64, u64)> {
        let mut a = Self::placed_args(5, desc);
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Placed, &mut a) };
        (a.ok != 0 && a.align != 0).then_some((a.size, a.align))
    }

    /// A texture of `desc` over the bytes from `offset` on of `buffer`, one of [`Metal::direct_heap`]'s.
    pub(crate) fn direct_texture(&self, buffer: Handle, offset: u64, desc: &TextureArgs) -> Option<Object> {
        let mut a = bridge::PlacedArgs { heap: buffer, offset, ..Self::placed_args(4, desc) };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Placed, &mut a) };
        (a.ok != 0 && a.handle != 0).then_some(Object { handle: a.handle, resource_id: a.resource_id })
    }

    /// The start-up check of `direct`: the GPU copies `rows` (every level's, of blocks of `element`
    /// bytes) into a texture of `desc` placed in a heap of the check's own, whose bytes come back.
    pub(crate) fn direct_rows_in(&self, desc: &TextureArgs, element: u32, rows: &[u8], region: &mut [u8]) -> bool {
        self.direct_check(6, desc, element, rows, region)
    }

    /// The other way: `own` laid in that memory by the processor, and the rows the GPU reads there.
    pub(crate) fn direct_rows_out(&self, desc: &TextureArgs, element: u32, own: &[u8], rows: &mut [u8]) -> bool {
        self.direct_check(7, desc, element, own, rows)
    }

    fn direct_check(&self, op: u64, desc: &TextureArgs, element: u32, from: &[u8], to: &mut [u8]) -> bool {
        let mut a = bridge::PlacedArgs {
            heap: from.as_ptr() as u64,
            offset: from.len() as u64,
            handle: to.as_mut_ptr() as u64,
            resource_id: to.len() as u64,
            align: element.into(),
            ..Self::placed_args(op, desc)
        };
        // SAFETY: the entry's struct; both ranges live through the call, which waits for the GPU.
        unsafe { self.bridge.call(Call::Placed, &mut a) };
        a.ok != 0
    }

    fn placed_args(op: u64, d: &TextureArgs) -> bridge::PlacedArgs {
        bridge::PlacedArgs {
            op,
            kind: d.kind,
            format: d.format,
            width: d.width,
            height: d.height,
            depth: d.depth,
            layers: d.layers,
            levels: d.levels,
            samples: d.samples,
            usage: d.usage,
            ..Default::default()
        }
    }

    /// Whether the window's Metal layer has already been attached.
    pub(crate) fn has_layer(&self) -> bool {
        HAS_LAYER.load(Ordering::Acquire)
    }

    /// Shows title frame `frame`, whose shown plane is `size` (width,
    /// height) when known, in Hayt's window. `pq`: the plane is the title's
    /// HDR10 picture (`HAYT_HDR`), shown as it is on the HDR10 layer.
    pub(crate) fn present(&self, frame: u64, size: Option<(u32, u32)>, texture: Handle, pq: bool, overlay: Handle) {
        let mut p = self.presenting.lock().unwrap_or_else(|e| e.into_inner());
        if p.window.is_none() && !self.find_layer(&mut p, size) {
            return;
        }
        HAS_LAYER.store(true, Ordering::Release);
        // The settings menu's panel and what it changed, ahead of the present that shows them.
        if crate::overlay::mac::wanted() || crate::live::pending() {
            self.panels(p.size);
        }
        // `HAYT_METAL_RT`: its counters' line, once a second.
        rt::tick();
        // `HAYT_HEAP_PROFILE`: its lines, every ten seconds.
        crate::heapprof::tick();
        let mut args = PresentArgs {
            frame,
            refit: u64::from(frame % REFIT == 0),
            texture,
            overlay,
            pipes_left: crate::pipeline::making(),
            pipes_done: crate::pipeline::made_so_far(),
            pq: u64::from(pq),
            ..Default::default()
        };
        // SAFETY: the entry's struct.
        let status = unsafe { self.bridge.call(Call::Present, &mut args) };
        // The bridge has stopped presenting after Metal revoked access.
        // Leave the hitch watch on the last real attempt and stop counting FPS.
        const STATUS_DEVICE_REMOVED: i32 = 0xc000_02b6_u32 as i32;
        if status == STATUS_DEVICE_REMOVED {
            return;
        }
        let now = Instant::now();
        LAST_PRESENT_NS.store(now.duration_since(epoch()).as_nanos().max(1) as u64, Ordering::Relaxed);
        let since = *p.since.get_or_insert(now);
        p.frames += 1;
        p.cpu_ns += args.cpu_ns;
        crate::lamps::frame(GPU_NS.load(Ordering::Relaxed));
        p.fast_verify_frames += u64::from(texture::advance_verify_mode(now).unwrap_or(false));
        if let Some(last) = p.last.replace(now) {
            let took = (now - last).as_nanos() as u64;
            p.worst_ns = p.worst_ns.max(took);
            if crate::frame_budget::enabled() {
                p.budget.intervals.push(took);
            }
            if queue::stats_timing_on() {
                p.frame_times.push(took);
            }
            let limit = hitch_ms();
            if limit != 0 {
                let made = crate::pipeline::metal::made();
                let wraps = memory::counts().1;
                let gpu = GPU_NS.load(Ordering::Relaxed);
                p.gpu_all += if gpu >= p.gpu_seen { gpu - p.gpu_seen } else { gpu };
                p.gpu_seen = gpu;
                let clocks = [
                    crate::watch::guard_waited_us() * 1000,
                    SUBMIT_ALL_NS.load(Ordering::Relaxed),
                    p.gpu_all,
                    queue::upload_all_ns(),
                ];
                if took >= limit * 1_000_000 {
                    p.hitches += 1;
                    let new: [u64; 4] = std::array::from_fn(|i| made[i].saturating_sub(p.before.0[i]));
                    let ms = |i: usize| clocks[i].saturating_sub(p.clocks[i]) as f64 / 1e6;
                    // What stood in the frame: the guard lock's waits are all
                    // threads' together, so they can pass the frame's length.
                    tracing::info!(
                        frame,
                        ms = format_args!("{:.0}", took as f64 / 1e6),
                        guard_wait_ms = format_args!("{:.0}", ms(0)),
                        submit_ms = format_args!("{:.0}", ms(1)),
                        gpu_ms = format_args!("{:.0}", ms(2)),
                        upload_ms = format_args!("{:.0}", ms(3)),
                        new_pipelines = ?new,
                        new_wraps = wraps as i64 - p.before.1 as i64,
                        "metal hitch: a frame longer than HAYT_METAL_HITCH_MS"
                    );
                }
                p.before = (made, wraps);
                p.clocks = clocks;
            }
        }
        if args.ok != 0 {
            p.size = (args.width, args.height);
        }
        let elapsed = now - since;
        if elapsed >= REPORT {
            let frames = p.frames.max(1) as f64;
            let seconds = elapsed.as_secs_f64();
            FRAME_NS.store((seconds * 1e9 / frames) as u64, Ordering::Relaxed);
            let gpu_ms = GPU_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
            p.gpu_seen = 0;
            if crate::frame_budget::enabled() {
                p.budget.report(frames as u32, gpu_ms, frames / seconds);
            }
            let upload_ms = queue::take_upload_ns() as f64 / 1e6 / frames;
            let (bytes, wraps, ..) = memory::counts();
            let (pinned, buried, grave) = memory::held();
            let (physical, physical_bytes) = crate::alias::metal_physical_live();
            let (shadows, shadow_bytes, shadow_data) = crate::descriptor::metal::shadow_typed_live();
            let (unmap_waits, unmap_wait_ms) = memory::take_unmap_waits();
            crate::descriptor::reports::log(frames);
            crate::texback::log(frames);
            crate::descriptor::metal::shadow_log(frames);
            crate::descriptor::metal::null_views_log(frames);
            crate::descriptor::metal::make_kinds_log(frames);
            crate::descriptor::metal::buffer_cache_log(frames);
            tracing::info!(
                frame,
                fps = format_args!("{:.2}", frames / seconds),
                frame_ms = format_args!("{:.1}", seconds * 1e3 / frames),
                gpu_ms = format_args!("{gpu_ms:.1}"),
                upload_ms = format_args!("{upload_ms:.1}"),
                present_ms = format_args!("{:.2}", p.cpu_ns as f64 / 1e6 / frames),
                drawable = format_args!("{}x{}", p.size.0, p.size.1),
                wrapped_mib = bytes >> 20,
                wraps,
                physical,
                physical_mib = physical_bytes >> 20,
                pinned,
                buried,
                grave,
                shadows,
                shadow_mib = shadow_bytes >> 20,
                shadow_data_mib = shadow_data >> 20,
                unmap_waits,
                unmap_wait_ms = format_args!("{unmap_wait_ms:.0}"),
                pipelines = ?crate::pipeline::metal::made(),
                shared = ?crate::pipeline::metal::shared(),
                gpu_errors = self.errors(),
                completed = self.completed(),
                worst_ms = format_args!("{:.0}", p.worst_ns as f64 / 1e6),
                hitches = p.hitches,
                held_poll = queue::take_poll_runs(),
                skipped = crate::pipeline::take_pending_skips(),
                "metal frame summary"
            );
            if queue::stats_timing_on() {
                let ps = queue::take_phase_stats(frames);
                let ft = p.frame_times.take_summary();
                tracing::info!(
                    frame,
                    exec = format_args!("{:.1}", ps.exec),
                    bitmap_ms = format_args!("{:.2}", ps.bitmap_ms),
                    sync_ms = format_args!("{:.2}", ps.sync_ms),
                    sub_ms = format_args!("{:.2}", ps.sub_ms),
                    shadow_ms = format_args!("{:.2}", ps.shadow_ms),
                    up_full_ms = format_args!("{:.2}", ps.up_full_ms),
                    up_un_ms = format_args!("{:.2}", ps.up_un_ms),
                    up_un_calls = format_args!("{:.1}", ps.up_un_calls),
                    resolve_ms = format_args!("{:.2}", ps.resolve_ms),
                    resolve_segs = format_args!("{:.1}", ps.resolve_segs),
                    comp_ms = format_args!("{:.2}", ps.comp_ms),
                    reap_ms = format_args!("{:.2}", ps.reap_ms),
                    sub_wait_ms = format_args!("{:.2}", ps.sub_wait_ms),
                    present_wait_ms = format_args!("{:.2}", ps.present_wait_ms),
                    p50_ms = format_args!("{:.1}", ft.p50_ms),
                    p95_ms = format_args!("{:.1}", ft.p95_ms),
                    p99_ms = format_args!("{:.1}", ft.p99_ms),
                    max_ms = format_args!("{:.1}", ft.max_ms),
                    over_100ms = ft.over_100ms,
                    "metal cpu breakdown"
                );
            }
            crate::mask_count::log(frames);
            if let Some(line) = crate::exception_sites::line(frames) {
                tracing::info!("{line}");
                // With it, the guard lock's waits and the protection calls a frame, as the D3D12 host's frame line has them.
                tracing::info!("guards{}", crate::watch::frame_line(frames));
            }
            // Slots written from a kept entry a frame (`HAYT_METAL_VIEW_CACHE`; nothing without it).
            let (cache_hits, cache_misses) = crate::descriptor::metal::take_view_cache_counts();
            if cache_hits + cache_misses != 0 {
                tracing::info!(
                    hits = format_args!("{:.0}", cache_hits as f64 / frames),
                    made = format_args!("{:.0}", cache_misses as f64 / frames),
                    "metal view cache: slots a frame written from a kept entry, and slots that made theirs"
                );
            }
            // Frames with the fast checks, zero pages found by comparison and upload plans skipped
            // a report (`HAYT_METAL_CLEAN_VERIFY`; nothing without it).
            if texture::clean_verify_set() {
                let (zero_page_hits, clean_plan_skips) = texture::take_verify_hits();
                tracing::info!(
                    verify_frames = p.frames,
                    fast_verify_frames = p.fast_verify_frames,
                    zero_page_hits,
                    clean_plan_skips,
                    "metal clean verify: frames with the fast checks, zero pages compared, upload plans skipped"
                );
            }
            if texture::mip_hygiene_on() {
                let [dead_untried, dead_todo, resets, rebind_q, rebind_saved, copy_unw, copy_prom] =
                    texture::take_hygiene_stats();
                tracing::info!(
                    dead_untried,
                    dead_todo,
                    resets,
                    rebind_q,
                    rebind_saved,
                    copy_unw,
                    copy_prom,
                    "metal tex mip hygiene: dead skips, unbind resets, rebind queued/saved, copy unwatched/promoted"
                );
            }
            p.fast_verify_frames = 0;
            // Sweeps of the placed view cache's shards a frame, and their CPU time a frame
            // (`HAYT_METAL_PLACED_CACHE`; the time with `HAYT_METAL_STATS`; nothing without sweeps).
            let (placed_sweeps, placed_sweep_ns) = crate::descriptor::metal::take_placed_sweeps();
            if placed_sweeps != 0 {
                tracing::info!(
                    sweeps = format_args!("{:.2}", placed_sweeps as f64 / frames),
                    sweep_ms = format_args!("{:.3}", placed_sweep_ns as f64 / 1e6 / frames),
                    "metal placed view cache: shard sweeps a frame and their CPU time a frame"
                );
            }
            // Entries the GPU wrote after uploads, and copies bound again whose memory may
            // have changed (`HAYT_METAL_LATE_ENTRIES`; nothing without it).
            if crate::descriptor::metal::late_entries() {
                tracing::info!(
                    late_entries = format_args!("{:.1}", crate::descriptor::metal::take_late_writes() as f64 / frames),
                    stale_binds = format_args!("{:.1}", texture::take_stale_binds() as f64 / frames),
                    "metal late entries: slot entries a frame written by the GPU after an upload, and copies a frame bound again while changed"
                );
            }
            let (page_entries, page_batches) = pages::take_gpu_page_patch_stats();
            let deferred_forget_patches = crate::descriptor::metal::take_deferred_forget_patches();
            if page_entries != 0 || deferred_forget_patches != 0 {
                tracing::info!(
                    page_entries,
                    page_batches,
                    deferred_forget_patches,
                    "metal gpu patches: page-table K_COPY entries/batches and deferred-forget descriptor patches"
                );
            }
            // mac: streamed chunks final from placement to release (`HAYT_FINAL_RANGES`), and what the
            // title's stream pool holds (`HAYT_STREAM_CENSUS`); nothing without them.
            crate::streamed::census_line(p.frames.max(1) as u64);
            crate::pager::line(frames);
            // mac: loaded textures in the game's memory (`HAYT_DIRECT_TEXTURES`; nothing without it).
            if let Some(line) = direct::line(frames) {
                tracing::info!("{line}");
            }
            if let Some(line) = texture::finals_line(frames) {
                tracing::info!("{line}");
            }
            // mac: 4 KiB pages opened beside trackers' bytes (`HAYT_WATCH_SUBPAGES`; nothing without it).
            if let Some(line) = crate::watch::subpages_line(frames) {
                tracing::info!("{line}");
            }
            // mac: guarded pages and write faults by what holds the page (`HAYT_NMT_PAGES`; nothing without it).
            crate::nmt_pages::log(frames);
            // mac: the same by the kind of memory the title asked for (`HAYT_MEMORY_KINDS`; nothing without it).
            crate::memory_kinds::log(frames);
            // mac: pages left open for the title's every-frame writes (`HAYT_HOT_OPEN`; nothing without it).
            crate::hot_pages::log(frames);
            memory::zero_scan(frame);
            {
                let [calls, read, textures, buffers, skipped] = crate::list::metal::barrier_group_counts();
                if read != 0 {
                    tracing::info!(
                        frame,
                        calls,
                        read,
                        textures,
                        buffers,
                        skipped,
                        "metal barrier groups (HAYT_METAL_BARRIER_GROUPS): calls, those read as about the textures they name, their texture and buffer records, and skipped no-ops"
                    );
                }
            }
            {
                let [store_color, store_depth, load_dc] = crate::list::metal::tbdr_dontcare_counts();
                if store_color + store_depth + load_dc != 0 {
                    tracing::info!(
                        frame,
                        store_color,
                        store_depth,
                        load_dc,
                        "metal TBDR DontCare (HAYT_METAL_TBDR_DONTCARE): store color/depth DontCare and load DontCare proved"
                    );
                }
            }
            if memory::lazy_residency() {
                let [steps, used, used_bytes, bytes] = memory::lazy_counts();
                tracing::info!(
                    frame,
                    steps,
                    used,
                    mib = bytes >> 20,
                    resident_mib = used_bytes >> 20,
                    "metal lazy residency (HAYT_METAL_LAZY_RESIDENCY): steps of large title commits, and those made resident because something used them"
                );
            }
            if hitch_ms() != 0 {
                // Each wrap that is a buffer of its own is an allocation the
                // residency set must take in before the next submission runs.
                let made = memory::take_wrap_counts();
                let part = |i: usize| format!("{}/{:.1}", made[i].0, made[i].1 as f64 / 1048576.0);
                tracing::info!(
                    frame,
                    commits = part(0),
                    mapped_views = part(1),
                    lists = part(2),
                    others = part(3),
                    slices = part(4),
                    "metal wraps made since the last line (calls/MiB): buffers of their own by who asked, and slices of a section"
                );
                let now = memory::wrapped_by_kind();
                let part = |i: usize| format!("{}/{:.0}", now[i].0, now[i].1 as f64 / 1048576.0);
                tracing::info!(
                    frame,
                    own_buffers = part(0),
                    slices = part(1),
                    spans_own = part(2),
                    spans_shared = part(3),
                    "metal memory wrapped now (count/MiB): buffers of their own over title memory, slices of a section, spans"
                );
                let spans = memory::take_span_counts();
                let part = |i: usize| format!("{}/{:.1}", spans[i].0, spans[i].1 as f64 / 1048576.0);
                tracing::info!(
                    frame,
                    never = part(0),
                    within_8_frames = part(1),
                    within_120 = part(2),
                    longer_ago = part(3),
                    "metal spans made as buffers since the last line (calls/MiB), by when the same physical pages were last spanned"
                );
            }
            (p.frames, p.cpu_ns, p.since) = (0, 0, Some(now));
            (p.worst_ns, p.hitches) = (0, 0);
        }
    }

    /// Puts a Metal layer on the title's window, or on a window of ours
    /// (the plane's size, else 1280x720). False while there is none yet.
    fn find_layer(&self, p: &mut Presenting, size: Option<(u32, u32)>) -> bool {
        let now = Instant::now();
        if p.failures >= TRIES || p.retry.is_some_and(|at| now < at) {
            return false;
        }
        let (width, height) = size.unwrap_or((1280, 720));
        let hwnd = match crate::host::title_window() {
            Some(hwnd) => hwnd,
            None => match crate::host::window(width, height) {
                Ok(hwnd) => hwnd,
                Err(e) => {
                    p.failures = TRIES;
                    tracing::error!(error = %e, "metal: no window to present to");
                    return false;
                }
            },
        };
        let mut args = LayerArgs { hwnd: hwnd.0 as usize as u64, ok: 0, width: 0, height: 0, err: [0; 128] };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Layer, &mut args) };
        if args.ok == 0 {
            p.failures += 1;
            p.retry = Some(now + Duration::from_millis(250));
            tracing::warn!(tries = p.failures, "metal: no layer on the window yet: {}", bridge::text(&args.err));
            return false;
        }
        tracing::info!(width = args.width, height = args.height, "metal: presenting through the window's Metal layer");
        p.window = Some(hwnd.0 as usize);
        true
    }
}

#[cfg(test)]
mod stats_tests {
    use super::{FrameTimeSummary, FrameTimes};

    #[test]
    fn frame_times_empty_and_single() {
        let mut ft = FrameTimes::default();
        assert_eq!(ft.take_summary(), FrameTimeSummary::default());

        ft.push(33_500_000);
        let s = ft.take_summary();
        assert!((s.p50_ms - 33.5).abs() < 1e-6);
        assert!((s.p95_ms - 33.5).abs() < 1e-6);
        assert!((s.p99_ms - 33.5).abs() < 1e-6);
        assert!((s.max_ms - 33.5).abs() < 1e-6);
        assert_eq!(s.over_100ms, 0);
        // Drained for the next reporting window.
        assert_eq!(ft.take_summary(), FrameTimeSummary::default());
    }

    #[test]
    fn frame_times_odd_even_percentiles_and_stall_threshold() {
        let mut ft = FrameTimes::default();
        // Even count: 4 samples (unsorted), testing median average and 100 ms boundary.
        for ns in [100_000_000u64, 20_000_000, 99_999_999, 40_000_000] {
            ft.push(ns);
        }
        let s = ft.take_summary();
        // Sorted: [20, 40, 99.999999, 100] -> median = (40 + 99.999999)/2 = 69.9999995 ms
        assert!((s.p50_ms - 69.9999995).abs() < 1e-4);
        assert!((s.max_ms - 100.0).abs() < 1e-6);
        assert_eq!(s.over_100ms, 1, "only >= 100_000_000 ns counts as over_100ms");

        // Odd count: 101 samples from 1 ms..=101 ms -> p50=51, p95=96, p99=100, max=101, over_100ms=2.
        for ms in (1u64..=101).rev() {
            ft.push(ms * 1_000_000);
        }
        let s = ft.take_summary();
        assert!((s.p50_ms - 51.0).abs() < 1e-6);
        assert!((s.p95_ms - 96.0).abs() < 1e-6);
        assert!((s.p99_ms - 100.0).abs() < 1e-6);
        assert!((s.max_ms - 101.0).abs() < 1e-6);
        assert_eq!(s.over_100ms, 2);
    }

    #[test]
    fn inspect_archive_dir_separates_compute_graphics_empty_and_m3_vs_m4() {
        let dir = tempfile::tempdir().expect("tempdir");
        assert_eq!(super::inspect_archive_dir(dir.path(), None), super::ArchivePresence::default());

        let m3 = dir.path().join("metal-cache-v2-f1010-c1234");
        let m4 = dir.path().join("metal-cache-m4-v2-f1010-c1234-h1");
        std::fs::create_dir_all(&m3).unwrap();
        std::fs::create_dir_all(&m4).unwrap();

        // 0-byte truncated shards must never count as present.
        std::fs::write(m4.join("pipelines.metallib"), b"").unwrap();
        std::fs::write(m4.join("pipelines-c-00.metallib"), b"").unwrap();
        assert!(!super::inspect_archive_dir(dir.path(), Some(true)).any());

        // Compute-only shard in M4 must NOT count as graphics shards.
        std::fs::write(m4.join("pipelines-c-00.metallib"), b"compute-bytes").unwrap();
        let m4_compute = super::inspect_archive_dir(dir.path(), Some(true));
        assert_eq!(m4_compute.compute_shards, 1);
        assert_eq!(m4_compute.graphics_shards, 0);
        assert!(m4_compute.any());

        // Leftover Metal 3 graphics archive must not satisfy Metal 4 filter.
        std::fs::write(m3.join("pipelines.metallib"), b"m3-gfx").unwrap();
        let m4_still = super::inspect_archive_dir(dir.path(), Some(true));
        assert_eq!(m4_still.graphics_shards, 0);
        let m3_only = super::inspect_archive_dir(dir.path(), Some(false));
        assert_eq!(m3_only.graphics_shards, 1);
        assert_eq!(m3_only.compute_shards, 0);

        // Graphics, mesh, and geom shards in M4 all register as graphics shards.
        std::fs::write(m4.join("pipelines.metallib"), b"gfx0").unwrap();
        std::fs::write(m4.join("pipelines-01.metallib"), b"gfx1").unwrap();
        std::fs::write(m4.join("pipelines-m-00.metallib"), b"mesh0").unwrap();
        std::fs::write(m4.join("pipelines-g-00.metallib"), b"geom0").unwrap();
        let m4_full = super::inspect_archive_dir(dir.path(), Some(true));
        assert_eq!(m4_full.compute_shards, 1);
        assert_eq!(m4_full.graphics_shards, 4);
    }
}
