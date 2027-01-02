//! Compiled host pipelines kept on disk, and the title pipelines worth
//! starting early (decision 0007, "Pipeline cache").
//!
//! 1. Every host pipeline goes into the host's pipeline library, named by
//!    a hash of all that its host description holds (the translated
//!    shaders' code, which changes when a translation does, our root
//!    signature, the graphics state). The library is saved under the cache
//!    folder; the host refuses a library of another adapter or driver, and
//!    an entry whose description differs, so neither is ever used.
//!
//!    An entry can also stop loading while its library is still accepted
//!    (one that refers to a cache of the host's own that is gone). Its name
//!    is then refused when the pipeline is made and stored again, so the
//!    library would never hold that pipeline again, and every later run
//!    would make it. Once more of what a run asks of the library is stale
//!    like this than loads (`worn_out`), a new library takes its place: what
//!    the run loads or makes from then on goes into it, and the next save
//!    writes it.
//! 2. The title pipelines a run drew or dispatched with (made in time or
//!    not) are listed by a key known when the title creates them (their
//!    shader containers and graphics state); the next run hands those to
//!    the workers at creation, during loading. A full list keeps the
//!    latest run's first.
//!
//! 3. The pre-build (`hayt translate --cache --pipelines`) lists the
//!    title pipelines it has put in the library, by the same key, so a
//!    second pre-build skips them without translating or loading anything.
//!    The list holds only for the library bytes it was saved with and for
//!    what names the pipelines (the translator, this module and `host`).
//!
//! The library is free-threaded but for loads of one pipeline on several
//! threads (`ID3D12Device1::CreatePipelineLibrary`, "Thread Safety"), so
//! pipelines of different names load at the same time. A load is not always
//! quick: the library of an AMD driver holds about 140 bytes per pipeline,
//! and what its own cache lacks is compiled inside the load, for seconds.
//! Loaded one at a time, 650 pipelines kept the eight workers to one core
//! for minutes, while each title frame could wait out its 500 ms for
//! them (`make`). Stores and serialising keep the lock: the size asked for
//! must still be right when the bytes are written. Loads take no lock at
//! all, since a load adds nothing to the library: a save holds the lock
//! while it serialises the whole library (hundreds of megabytes in the
//! world), and loads that waited on it stalled every worker for as long.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;
#[cfg(windows)]
use windows::core::HSTRING;

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps the pipeline library and the early list in `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// Host pipelines created, loaded from the library, and title pipelines
/// started at creation, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);
pub(crate) static EARLY: AtomicU64 = AtomicU64::new(0);

#[cfg(windows)]
struct Library {
    library: ID3D12PipelineLibrary1,
    /// The blob the library was made from: it must outlive the library
    /// (and `Shared::loads`, the same one, after a new library replaced it).
    _blob: Blob,
    /// Pipelines stored since the last save.
    added: u64,
    /// Title pipelines the pre-build put in the library or found there, by
    /// key, and whether that list changed since the last save.
    prebuilt: HashSet<String>,
    prebuilt_changed: bool,
}

// SAFETY: D3D12 objects are free-threaded (a pipeline library with the
// exception `NAMES` takes care of).
#[cfg(windows)]
unsafe impl Send for Library {}

/// The library for loads, beside the one stores and saves lock.
#[cfg(windows)]
struct Shared {
    device: ID3D12Device1,
    /// The library as opened, `state`'s until a new one replaces it,
    /// loaded from without its lock.
    loads: ID3D12PipelineLibrary1,
    /// Whether that library held pipelines when it was opened.
    opened_with_pipelines: bool,
    /// Pipelines loaded from it, and made again because one stored under
    /// their name would not load (stale), in this run.
    loaded: AtomicU64,
    stale: AtomicU64,
    /// The library that replaced it (`worn_out`), `state`'s from then on,
    /// loaded from without the lock too.
    fresh: OnceLock<ID3D12PipelineLibrary1>,
    /// Pipelines loaded from the opened library since, for the next save to
    /// store in the new one.
    kept: Mutex<Vec<(HSTRING, ID3D12PipelineState)>>,
    state: Mutex<Library>,
}

// SAFETY: as for `Library`.
#[cfg(windows)]
unsafe impl Send for Shared {}
// SAFETY: the libraries are free-threaded but for loads of one name, which
// `NAMES` keeps apart; the rest is behind `state`'s and `kept`'s locks.
#[cfg(windows)]
unsafe impl Sync for Shared {}








#[cfg(windows)]
const LIBRARY_FILE: &str = "host-pipelines.bin";
/// A saved library that could not take the library file's place while the
/// file was mapped (Wine refuses a rename over a mapped file): it takes the
/// place at the next start, before the file is mapped.
#[cfg(windows)]
const NEXT_FILE: &str = "host-pipelines.next";
const EARLY_FILE: &str = "early-pipelines.txt";
#[cfg(windows)]
const PREBUILT_FILE: &str = "prebuilt-pipelines.txt";
/// Title pipelines listed for an early start, at most.
const EARLY_MAX: usize = 8192;

#[cfg(windows)]
fn library() -> Option<&'static Shared> {
    static LIBRARY: OnceLock<Option<Shared>> = OnceLock::new();
    LIBRARY
        .get_or_init(|| {
            return None;
        })
        .as_ref()
}

/// The file's mark: "VPL2", four zero bytes, and then an FNV-1a checksum of
/// the library, 16 bytes in all, so that the library starts 16 bytes into
/// the file and at an address as aligned in a mapping of it. Files of the
/// mark before ("VPL1" and the checksum, 12 bytes) are still read, into
/// memory.
#[cfg(windows)]
const MAGIC: &[u8; 4] = b"VPL2";
#[cfg(windows)]
const HEAD: usize = 16;

#[cfg(windows)]
fn checksum(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

/// The mark that goes in front of the library bytes `blob` in the file. It is
/// not joined to them: a save writes the two one after the other, so a library
/// of hundreds of megabytes is not copied to put the mark in front of it.
#[cfg(windows)]
fn mark(blob: &[u8]) -> [u8; HEAD] {
    let mut head = [0; HEAD];
    head[..4].copy_from_slice(MAGIC);
    head[8..].copy_from_slice(&checksum(blob).to_le_bytes());
    head
}



/// Whether the library file is mapped, not read into memory, and saved
/// through a mapping of the file it is saved to (on by default;
/// `HAYT_LIBRARY_MAP=0`: read and serialised in memory, as before).
///
/// The library is hundreds of megabytes (1.3-1.5 GB measured on Windows
/// with `HAYT_LIBRARY_MAP`; about 1.7 GB
/// on NVIDIA, see [`zeroed`]), and the host reads it for as long as it
/// lives. Read into memory it was the process's own memory for the whole
/// run, and while it was read a buffer that grew to up to twice its size.
/// Mapped, its pages are the file's: under Wine on macOS a mapped 512 MiB
/// file read through added 8 MB to the process's physical footprint, the
/// same file read into a buffer 520 MB (`vmmap`), and the system takes such
/// pages back without writing them anywhere when memory runs short. A save
/// serialises into a mapping of its file, not into one more buffer of the
/// library's size.
#[cfg(windows)]
fn mapped() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HAYT_LIBRARY_MAP").is_none_or(|v| v != "0"))
}

/// A whole file mapped into memory, read-only or writable, with the file
/// held open until the view is unmapped (on
/// Windows a mapping whose file was closed and renamed over read zeros as
/// its pages left memory). Unmapped when dropped.
#[cfg(windows)]
struct Mapped {
    at: windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    _file: std::fs::File,
}

#[cfg(windows)]
impl Mapped {
    /// Maps `file` (`len` bytes, not zero) for reading, or for writing.
    fn map(file: std::fs::File, len: usize, write: bool) -> Option<Mapped> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MapViewOfFile, PAGE_READONLY,
            PAGE_READWRITE,
        };
        if len == 0 {
            return None;
        }
        let (protect, access) = match write {
            true => (PAGE_READWRITE, FILE_MAP_WRITE),
            false => (PAGE_READONLY, FILE_MAP_READ),
        };
        // SAFETY: a file this holds open; the view keeps the mapping alive
        // after its handle is closed.
        let at = unsafe {
            let mapping = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                protect,
                0,
                0,
                std::ptr::null(),
            );
            if mapping.is_null() {
                return None;
            }
            let at = MapViewOfFile(mapping, access, 0, 0, 0);
            CloseHandle(mapping);
            at
        };
        (!at.Value.is_null()).then_some(Mapped {
            at,
            len,
            _file: file,
        })
    }


    /// A new file of `len` bytes at `path` (replacing what is there),
    /// mapped for writing.
    fn create(path: &std::path::Path, len: usize) -> Option<Mapped> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .ok()?;
        file.set_len(len as u64).ok()?;
        Mapped::map(file, len, true)
    }


    /// Only for a view made by [`Mapped::create`].
    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: a writable view of `len` bytes, this one's alone.
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast(), self.len) }
    }
}

#[cfg(windows)]
impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: this one's view, unmapped once.
        unsafe { windows_sys::Win32::System::Memory::UnmapViewOfFile(self.at) };
    }
}

/// The bytes a library is made from: the host reads them for as long as
/// the library lives, so they are kept beside it.
#[cfg(windows)]
enum Blob {
    /// Read into memory (none: an empty library; `HAYT_LIBRARY_MAP=0`,
    /// a file of the mark before, or one that could not be mapped).
    Held(Vec<u8>),
    /// The file itself, mapped, its mark checked: the library starts
    /// [`HEAD`] bytes in.
    Mapped(Mapped),
}

#[cfg(windows)]
impl Default for Blob {
    fn default() -> Blob {
        Blob::Held(Vec::new())
    }
}




/// What the pre-build's list holds for: the library's bytes, and what
/// names its pipelines (the translation, as the shader cache keys it; the
/// host descriptions).
#[cfg(windows)]
fn tag(blob: &[u8]) -> String {
    use crate::shader_cache;
    let translation = shader_cache::translation_build(shader_cache::runtime_options());
    tag_with_settings(blob, translation, super::link_mesh_outputs())
}

#[cfg(windows)]
fn tag_with_settings(blob: &[u8], translation: &[u8; 32], link_mesh_outputs: bool) -> String {
    let mut h = blake3::Hasher::new();
    for part in [
        blob,
        translation,
        &[u8::from(link_mesh_outputs)],
        include_bytes!("host.rs"),
        include_bytes!("library.rs"),
    ] {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().to_hex().to_string()
}

/// The pre-build's list as saved: the tag it holds for, then its keys.
fn list(tag: &str, keys: &HashSet<String>) -> String {
    let keys = keys.iter().map(String::as_str);
    std::iter::once(tag)
        .chain(keys)
        .collect::<Vec<_>>()
        .join("\n")
}


const METAL_PREBUILT_FILE: &str = "prebuilt-metal-pipelines.txt";

struct MetalPrebuilt {
    tag: String,
    compute_keys: HashSet<String>,
    graphics_keys: HashSet<String>,
    changed: bool,
    loaded_with_bridge: bool,
}

static METAL_PREBUILT: Mutex<Option<MetalPrebuilt>> = Mutex::new(None);

/// Normalizes a Wine `Z:\...` path or POSIX `/...` path to canonical POSIX form
/// for cross-platform cache tag/stamp hashing.
pub(crate) fn canonical_path_for_hash(raw: &str) -> String {
    let bytes = raw.as_bytes();
    if bytes.len() >= 3
        && bytes[0].eq_ignore_ascii_case(&b'z')
        && bytes[1] == b':'
        && matches!(bytes[2], b'\\' | b'/')
    {
        return raw[2..].replace('\\', "/");
    }
    raw.replace('\\', "/")
}

const METAL_PREBUILT_TAG_VARS: &[&str] = &[
    "HAYT_CONSOLE",
    "HAYT_RAYS",
    "HAYT_RAY_QUERIES",
    "HAYT_METAL_RT",
    "HAYT_METAL_RT_POSITIONS_MB",
    "HAYT_PRO_LOOK",
    "HAYT_TITLE_PROFILE",
    "HAYT_AGX_FAST_VALU",
    "HAYT_RAIN_LAYER",
    "HAYT_GLASS_SMOOTH",
    "HAYT_GLASS_LIMIT",
    "HAYT_NO_DEPTH_WRITE",
    "HAYT_CONSERVATIVE_HIZ",
    "HAYT_CONSERVATIVE_GRID",
    "HAYT_CONSERVATIVE_GRID_LAYERS",
    "HAYT_MAKEUP_FIX",
    "HAYT_CUBE_ARRAYS",
    "HAYT_RAY_OWN_LANES",
    "HAYT_HAIR_BLUR",
    "HAYT_DEPTH_OF_FIELD",
    "HAYT_VIGNETTE",
    "HAYT_DARK_EDGES",
    "HAYT_HEAT_HAZE",
    "HAYT_SHADER_REPLACE",
    "HAYT_SHADER_REPLACE_DIR",
    "HAYT_GPU",
    "HAYT_METAL_CACHE",
    "HAYT_METAL_MTL4_COMPILER",
    "HAYT_METAL_MTL4_FLEX_PSO",
    "HAYT_METAL_IR_FLAGS",
    "HAYT_METAL_BOUNDS",
    "HAYT_METAL_NATIVE_SAMPLES",
    "HAYT_METAL_F16_RNE",
    "HAYT_METAL_REQ_TPG",
    "HAYT_METAL_FWD_PROGRESS",
    "HAYT_METAL_CONTENTION_RELIEF",
    "HAYT_METAL_ARCHIVE_WRITE",
    "HAYT_AIR_DIRECT",
    "HAYT_METAL_MESH_PULL",
    "HAYT_METAL_MESH_PULL_MORE",
    "HAYT_METAL_PULL_LEAN",
    "HAYT_METAL_PULL_ONCE",
];

fn metal_prebuilt_tag_for(
    source_hash: &str,
    translation_build: &[u8],
    os_build: &str,
    compiler_mtl4: Option<bool>,
    full_reflections: bool,
    env_lookup: impl Fn(&str) -> Option<String>,
) -> String {
    let mut h = blake3::Hasher::new();
    h.update(b"hayt-metal-prebuilt-v4-air-direct");
    h.update(&[0]);
    h.update(source_hash.as_bytes());
    h.update(&[0]);
    h.update(translation_build);
    h.update(&[0]);
    h.update(os_build.as_bytes());
    h.update(&[0]);
    h.update(match compiler_mtl4 {
        Some(true) => b"m4",
        Some(false) => b"m3",
        None => b"auto",
    });
    if full_reflections {
        h.update(b"\0full-reflections");
    }
    if env_lookup("HAYT_METAL_RECT_VERTEX").is_some_and(|v| {
        let t = v.trim();
        !t.is_empty() && t != "0"
    }) {
        h.update(b"\0rect-vertex-1");
    }
    if let Some(v) = env_lookup("HAYT_NOFENCE") {
        let t = v.trim();
        if !t.is_empty() && t != "0" {
            h.update(b"\0nofence=");
            h.update(t.as_bytes());
        }
    }
    for var in METAL_PREBUILT_TAG_VARS {
        h.update(&[0]);
        if let Some(v) = env_lookup(var) {
            if matches!(*var, "HAYT_SHADER_REPLACE_DIR" | "HAYT_TITLE_PROFILE" | "HAYT_METAL_CACHE")
            {
                h.update(canonical_path_for_hash(&v).as_bytes());
            } else {
                h.update(v.as_bytes());
            }
        }
    }
    h.finalize().to_hex()[..32].to_owned()
}

fn metal_prebuilt_tag(compiler_mtl4: Option<bool>) -> String {
    metal_prebuilt_tag_for(
        hayt_shader::SOURCE_HASH,
        crate::shader_cache::translation_build(crate::shader_cache::runtime_options()),
        crate::metal::macos_os_build(),
        compiler_mtl4,
        crate::full_reflections::on(),
        |var| std::env::var(var).ok(),
    )
}

fn metal_no_cache_active() -> bool {
    std::env::var("HAYT_METAL_NO_CACHE").is_ok_and(|v| {
        let t = v.trim();
        !t.is_empty() && t != "0"
    })
}

fn metal_prebuilt_trust(
    force: bool,
    no_cache: bool,
    bridge_stats: Option<(bool, u64)>,
    presence: crate::metal::ArchivePresence,
) -> (bool, bool) {
    if force || no_cache {
        return (false, false);
    }
    if let Some((enabled, shards_loaded)) = bridge_stats
        && (!enabled || shards_loaded == 0)
    {
        return (false, false);
    }
    (presence.compute_shards > 0, presence.graphics_shards > 0)
}

fn parse_metal_prebuilt_list(
    list: &[u8],
    tag: &str,
    trust_compute: bool,
    trust_graphics: bool,
) -> (HashSet<String>, HashSet<String>) {
    let mut compute = HashSet::new();
    let mut graphics = HashSet::new();
    if !trust_compute && !trust_graphics {
        return (compute, graphics);
    }
    let text = String::from_utf8_lossy(list);
    let mut lines = text.lines();
    if lines.next() != Some(tag) {
        return (compute, graphics);
    }
    for line in lines {
        if let Some(key) = line.strip_prefix("c:") {
            if trust_compute && !key.is_empty() {
                compute.insert(key.to_owned());
            }
        } else if let Some(key) = line.strip_prefix("g:")
            && trust_graphics
            && !key.is_empty()
        {
            graphics.insert(key.to_owned());
        }
    }
    (compute, graphics)
}

fn format_metal_prebuilt_list(
    tag: &str,
    compute: &HashSet<String>,
    graphics: &HashSet<String>,
) -> String {
    let mut lines = Vec::with_capacity(1 + compute.len() + graphics.len());
    lines.push(tag.to_owned());
    let mut c: Vec<&str> = compute.iter().map(String::as_str).collect();
    c.sort_unstable();
    for key in c {
        lines.push(format!("c:{key}"));
    }
    let mut g: Vec<&str> = graphics.iter().map(String::as_str).collect();
    g.sort_unstable();
    for key in g {
        lines.push(format!("g:{key}"));
    }
    lines.join("\n")
}

/// Ensures the Metal bridge & active binary archive shards are opened before
/// querying `prebuilt-metal-pipelines.txt`, resetting any pre-bridge cache.
pub(crate) fn prepare_metal_prebuild() {
    if !crate::metal::on() {
        return;
    }
    let _ = crate::metal::metal();
    let mut guard = METAL_PREBUILT.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().is_some_and(|m| !m.loaded_with_bridge) {
        *guard = None;
    }
}

fn with_metal_prebuilt<R>(f: impl FnOnce(&mut MetalPrebuilt) -> R) -> R {
    let mut guard = METAL_PREBUILT.lock().unwrap_or_else(|e| e.into_inner());
    let state = guard.get_or_insert_with(|| {
        let bridge_info = crate::metal::made().map(|m| {
            let s = m.archive_stats(false);
            (s.enabled != 0, s.shards_loaded, s.compiler_mtl4 != 0)
        });
        let loaded_with_bridge = bridge_info.is_some();
        let compiler_mtl4 = bridge_info.map(|(_, _, m4)| m4);
        let bridge_stats = bridge_info.map(|(enabled, shards, _)| (enabled, shards));
        let tag = metal_prebuilt_tag(compiler_mtl4);
        let force = std::env::var("HAYT_PREWARM_FORCE").as_deref() == Ok("1");
        let no_cache = metal_no_cache_active();
        let presence = crate::metal::archive_presence(compiler_mtl4);
        let (trust_compute, trust_graphics) =
            metal_prebuilt_trust(force, no_cache, bridge_stats, presence);
        let (compute_keys, graphics_keys) = DIR
            .get()
            .and_then(|d| crate::read_file(&d.join(METAL_PREBUILT_FILE)).ok())
            .map(|b| parse_metal_prebuilt_list(&b, &tag, trust_compute, trust_graphics))
            .unwrap_or_default();
        MetalPrebuilt {
            tag,
            compute_keys,
            graphics_keys,
            changed: force && !no_cache,
            loaded_with_bridge,
        }
    });
    f(state)
}

fn save_metal_prebuilt_in(dir: &std::path::Path) {
    if metal_no_cache_active() {
        return;
    }
    let payload = with_metal_prebuilt(|m| {
        if !m.changed {
            return None;
        }
        m.changed = false;
        Some(format_metal_prebuilt_list(&m.tag, &m.compute_keys, &m.graphics_keys))
    });
    if let Some(text) = payload {
        let _ = crate::make_dir(dir)
            .and_then(|()| write_atomically(&dir.join(METAL_PREBUILT_FILE), &[text.as_bytes()]));
    }
}

/// Whether the pre-build has the title pipeline `key` in the library.
pub(crate) fn prebuilt(key: &str) -> bool {
    prebuilt_kind(key, false)
}

/// Whether the pre-build has the title pipeline `key` (compute vs graphics/mesh)
/// backed by the active library/archive shards.
pub(crate) fn prebuilt_kind(key: &str, is_compute: bool) -> bool {
    if crate::metal::on() {
        return with_metal_prebuilt(|m| {
            if is_compute {
                m.compute_keys.contains(key)
            } else {
                m.graphics_keys.contains(key)
            }
        });
    }
    #[cfg(windows)]
    {
        library().is_some_and(|l| {
            l.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .prebuilt
                .contains(key)
        })
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// The pre-build has the title pipeline `key` in the library now.
pub(crate) fn note_prebuilt(key: String) {
    note_prebuilt_kind(key, false);
}

/// Records that the title pipeline `key` (compute vs graphics/mesh) was built.
pub(crate) fn note_prebuilt_kind(key: String, is_compute: bool) {
    if crate::metal::on() {
        with_metal_prebuilt(|m| {
            let inserted = if is_compute {
                m.compute_keys.insert(key)
            } else {
                m.graphics_keys.insert(key)
            };
            m.changed |= inserted;
        });
        return;
    }
    #[cfg(windows)]
    if let Some(l) = library() {
        let mut l = l.state.lock().unwrap_or_else(|e| e.into_inner());
        l.prebuilt_changed |= l.prebuilt.insert(key);
    }
}



#[cfg(windows)]
impl Shared {



    /// Stores in the new library the pipelines loaded from the one opened
    /// since it was replaced.
    fn store_kept(&self, l: &mut Library) {
        let kept = std::mem::take(&mut *self.kept.lock().unwrap_or_else(|e| e.into_inner()));
        for (name, pso) in kept {
            // SAFETY: a live pipeline; one kept twice is refused the second
            // time, which leaves the library as it was.
            if unsafe { l.library.StorePipeline(&name, &pso) }.is_ok() {
                l.added += 1;
            }
        }
    }
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// This thread's last pipeline: its name, and whether it was loaded
    /// (else made), for the pipeline log (diagnostics).
    pub(crate) static LAST: std::cell::Cell<Option<(String, bool)>> =
        const { std::cell::Cell::new(None) };
}

/// Writes the library and the early list if pipelines were added since the
/// last save and `SAVE_EVERY` has passed (or `now`); the early list alone if
/// that is all that changed.
pub(crate) fn save(now: bool) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    const SAVE_EVERY: std::time::Duration = std::time::Duration::from_secs(20);
    let Some(dir) = DIR.get() else {
        return;
    };
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if !now && last.is_some_and(|t| t.elapsed() < SAVE_EVERY) {
            return;
        }
        *last = Some(std::time::Instant::now());
    }
    #[cfg(not(windows))]
    {
        // Only persist prebuilt-metal-pipelines.txt on explicit post-flush saves (`now == true`)
        // so cancelled or failed Metal archive flushes can never leave stale keys on disk.
        if now && crate::metal::on() {
            save_metal_prebuilt_in(dir);
        }
        if !USED_CHANGED.swap(false, Ordering::Relaxed) {
            return;
        }
        let used = used().as_ref().map(Used::list).unwrap_or_default();
        if let Err(e) = crate::make_dir(dir)
            .and_then(|()| write_atomically(&dir.join(EARLY_FILE), &[used.join("\n").as_bytes()]))
        {
            tracing::warn!(error = %e, "early pipeline list not saved");
        } else {
            tracing::info!(early = used.len(), "saved early pipeline list");
        }
        return;
    }
    #[cfg(windows)]
    {
        let Some(library) = library() else {
            // Metal has no D3D12 ID3D12PipelineLibrary, but still persists the
            // early-pipelines list and Metal prebuilt index (only on post-flush `now == true`).
            if now && crate::metal::on() {
                save_metal_prebuilt_in(dir);
            }
            if !USED_CHANGED.swap(false, Ordering::Relaxed) {
                return;
            }
            let used = used().as_ref().map(Used::list).unwrap_or_default();
            if let Err(e) = crate::make_dir(dir)
                .and_then(|()| write_atomically(&dir.join(EARLY_FILE), &[used.join("\n").as_bytes()]))
            {
                tracing::warn!(error = %e, "early pipeline list not saved");
            } else {
                tracing::info!(early = used.len(), "saved early pipeline list");
            }
            return;
        };
    let (blob, prebuilt) = {
        let mut l = library.state.lock().unwrap_or_else(|e| e.into_inner());
        library.store_kept(&mut l);
        if l.added == 0 && !l.prebuilt_changed {
            // Nothing new is in the library, so its file stays as it is, and
            // with it the pre-build's list that holds for its bytes. A load
            // reads the early list on its own, not from the library, so a
            // change of it is written alone: serialising the library holds
            // this lock against every worker's stores, for a list of 270 KB
            // at most.
            if !USED_CHANGED.swap(false, Ordering::Relaxed) {
                return;
            }
            (None, None)
        } else {
            // SAFETY: a plain size query on a live library.
            let size = unsafe { l.library.GetSerializedSize() };
            let Some(room) = Room::new(dir, size) else {
                // Left for a later save: the pipelines stay counted as added.
                tracing::warn!(
                    bytes = size,
                    "no memory to serialise the host pipeline library; saved later"
                );
                return;
            };
            match room.serialise(&l.library) {
                Ok((staged, tag)) => {
                    l.added = 0;
                    l.prebuilt_changed = false;
                    // The early list is written below too, so a change of it
                    // that was waiting is saved here.
                    USED_CHANGED.store(false, Ordering::Relaxed);
                    // Kept beside the bytes it holds for (also when a run adds
                    // pipelines).
                    let prebuilt = (!l.prebuilt.is_empty()).then(|| list(&tag, &l.prebuilt));
                    (Some(staged), prebuilt)
                }
                Err(e) => {
                    tracing::warn!(error = %e, "host pipeline library not serialised");
                    return;
                }
            }
        }
    };
    let used = used().as_ref().map(Used::list).unwrap_or_default();
    let bytes = blob.as_ref().map_or(0, Staged::len);
    let written = crate::make_dir(dir)
        .and_then(|()| match blob {
            Some(staged) => staged.place(dir),
            None => Ok(()),
        })
        .and_then(|()| write_atomically(&dir.join(EARLY_FILE), &[used.join("\n").as_bytes()]))
        .and_then(|()| match &prebuilt {
            Some(list) => write_atomically(&dir.join(PREBUILT_FILE), &[list.as_bytes()]),
            None => Ok(()),
        });
    let (created, distinct) = created();
    let (shaders_cached, shaders_translated) = crate::shader_cache::counts();
    match written {
        Ok(()) => tracing::info!(
            // Zero if only the early list was written.
            bytes,
            early = used.len(),
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            created,
            distinct,
            shaders_cached,
            shaders_translated,
            "host pipeline library saved"
        ),
        Err(e) => tracing::warn!(error = %e, "host pipeline library not saved"),
    }
    }
}

/// `n` zero bytes, or `None` when the host has no memory for them. The
/// library is about 1.7 GB on NVIDIA (each pipeline's machine code), and an
/// infallible allocation of that size aborted the whole process mid-run
/// ("memory allocation of 2650101862 bytes failed", RTX 4050 Laptop).
#[cfg(windows)]
fn zeroed(n: usize) -> Option<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).ok()?;
    v.resize(n, 0);
    Some(v)
}

/// Room a library is serialised into: a new file beside the library's,
/// mapped ([`mapped`]), or a buffer.
#[cfg(windows)]
enum Room {
    /// The file, of [`HEAD`] bytes for the mark and the library's after.
    Mapped(std::path::PathBuf, Mapped),
    Bytes(Vec<u8>),
}

#[cfg(windows)]
impl Room {
    /// Room for `size` serialised bytes (`None` if none could be had).
    fn new(dir: &std::path::Path, size: usize) -> Option<Room> {
        if mapped() && crate::make_dir(dir).is_ok() {
            let tmp = staging(&dir.join(LIBRARY_FILE));
            if let Some(file) = Mapped::create(&tmp, HEAD + size) {
                return Some(Room::Mapped(tmp, file));
            }
            let _ = std::fs::remove_file(&tmp);
        }
        zeroed(size).map(Room::Bytes)
    }

    /// `library` serialised into the room (a mapped file sealed, unmapped
    /// and closed), with the tag of its bytes ([`tag`]).
    fn serialise(
        self,
        library: &ID3D12PipelineLibrary1,
    ) -> windows::core::Result<(Staged, String)> {
        match self {
            Room::Mapped(tmp, mut file) => {
                let all = file.bytes_mut();
                // SAFETY: room of the size the library asked for, after the
                // mark's.
                if let Err(e) = unsafe { library.Serialize(&mut all[HEAD..]) } {
                    drop(file);
                    let _ = std::fs::remove_file(&tmp);
                    return Err(e);
                }
                let head = mark(&all[HEAD..]);
                all[..HEAD].copy_from_slice(&head);
                let (len, tag) = (all.len() - HEAD, tag(&all[HEAD..]));
                drop(file);
                Ok((Staged::File(tmp, len), tag))
            }
            Room::Bytes(mut bytes) => {
                // SAFETY: a buffer of the size the library asks for.
                unsafe { library.Serialize(&mut bytes) }?;
                let tag = tag(&bytes);
                Ok((Staged::Bytes(bytes), tag))
            }
        }
    }
}

/// A serialised library on its way to the library file.
#[cfg(windows)]
enum Staged {
    /// A sealed file beside the library's, and the library's bytes in it.
    File(std::path::PathBuf, usize),
    /// The library's bytes, the mark not yet in front of them.
    Bytes(Vec<u8>),
}

#[cfg(windows)]
impl Staged {
    /// The library's bytes.
    fn len(&self) -> usize {
        match self {
            Staged::File(_, len) => *len,
            Staged::Bytes(bytes) => bytes.len(),
        }
    }

    /// Puts the library in its file in `dir`: renamed over the file, or,
    /// where that is refused (Wine refuses a rename over a file it has
    /// mapped, and the running library's file is mapped), beside it for the
    /// next start ([`NEXT_FILE`]).
    fn place(self, dir: &std::path::Path) -> std::io::Result<()> {
        let path = dir.join(LIBRARY_FILE);
        let tmp = match self {
            Staged::File(tmp, _) => tmp,
            Staged::Bytes(bytes) => {
                use std::io::Write;
                let tmp = staging(&path);
                let written = std::fs::File::create(&tmp).and_then(|mut file| {
                    [&mark(&bytes)[..], &bytes]
                        .iter()
                        .try_for_each(|part| file.write_all(part))
                });
                if let Err(e) = written {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(e);
                }
                tmp
            }
        };
        let _guard = WRITING.lock().unwrap_or_else(|e| e.into_inner());
        if std::fs::rename(&tmp, &path).is_ok() {
            return Ok(());
        }
        let beside = std::fs::rename(&tmp, dir.join(NEXT_FILE));
        match &beside {
            Ok(()) => tracing::info!(
                "host pipeline library saved beside its mapped file, for the next start"
            ),
            Err(_) => {
                let _ = std::fs::remove_file(&tmp);
            }
        }
        beside
    }
}

/// Held by a rename into the cache folder: concurrent worker and shutdown
/// saves do not race on the same staging file or target rename.
static WRITING: Mutex<()> = Mutex::new(());

/// A new name beside `path` for a file on its way to `path`.
fn staging(path: &std::path::Path) -> std::path::PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".tmp-{}-{n}", std::process::id()));
    path.with_file_name(name)
}

/// Writes `parts` one after the other to a temporary file beside `path`, then
/// renames it over `path`: a reader never sees a part. Serialised so
/// concurrent worker and shutdown saves do not race on the same staging file
/// or target rename. Parts, so that a file of a mark and a large blob is
/// written without joining them in a buffer.
fn write_atomically(path: &std::path::Path, parts: &[&[u8]]) -> std::io::Result<()> {
    use std::io::Write;
    let _guard = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = staging(path);
    let res = std::fs::File::create(&tmp)
        .and_then(|mut file| parts.iter().try_for_each(|part| file.write_all(part)))
        .and_then(|()| std::fs::rename(&tmp, path));
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// Title pipelines created, and their distinct keys.
static CREATED: Mutex<(u64, Option<HashSet<String>>)> = Mutex::new((0, None));

/// The title created a pipeline with `key`.
pub(crate) fn note_created(key: &str) {
    let mut created = CREATED.lock().unwrap_or_else(|e| e.into_inner());
    created.0 += 1;
    created
        .1
        .get_or_insert_with(HashSet::new)
        .insert(key.to_owned());
}

/// Title pipelines created so far, and how many distinct ones.
fn created() -> (u64, usize) {
    let created = CREATED.lock().unwrap_or_else(|e| e.into_inner());
    (created.0, created.1.as_ref().map_or(0, HashSet::len))
}

/// Title pipeline keys drawn or dispatched with: in earlier runs (the
/// list as loaded), and in this one.
#[derive(Default)]
struct Used {
    /// Each earlier key with its place in the list as loaded: the list is
    /// kept most recent run first, so a lower place is a more recent run.
    before: HashMap<String, usize>,
    now: HashSet<String>,
}

impl Used {
    /// The list as saved: one key a line, most recent run first (a list
    /// in no order, as earlier builds saved it, reads as well).
    fn read(listed: &str) -> Used {
        let mut before = HashMap::new();
        for (place, key) in listed.lines().filter(|l| !l.is_empty()).enumerate() {
            before.entry(key.to_owned()).or_insert(place);
        }
        Used {
            before,
            now: HashSet::new(),
        }
    }

    /// The list to keep: this run's keys, then earlier runs' others, most
    /// recent first, at most `EARLY_MAX` (the oldest go once it is full).
    fn list(&self) -> Vec<String> {
        let mut earlier: Vec<_> = self
            .before
            .iter()
            .filter(|(k, _)| !self.now.contains(*k))
            .collect();
        earlier.sort_unstable_by_key(|&(_, &place)| place);
        let earlier = earlier.into_iter().map(|(k, _)| k);
        self.now
            .iter()
            .chain(earlier)
            .take(EARLY_MAX)
            .cloned()
            .collect()
    }
}

static USED: Mutex<Option<Used>> = Mutex::new(None);
/// Whether a title pipeline was drawn or dispatched with since the early list
/// was last written.
static USED_CHANGED: AtomicBool = AtomicBool::new(false);

fn used() -> std::sync::MutexGuard<'static, Option<Used>> {
    let mut used = USED.lock().unwrap_or_else(|e| e.into_inner());
    if used.is_none() {
        let listed = DIR
            .get()
            .and_then(|d| {
                crate::read_file(&d.join(EARLY_FILE))
                    .ok()
                    .and_then(|b| String::from_utf8(b).ok())
            })
            .unwrap_or_default();
        let read = Used::read(&listed);
        tracing::info!(
            pipelines = read.before.len(),
            "title pipelines to start early"
        );
        *used = Some(read);
    }
    used
}

/// Reads the early list now if not yet (a pre-build asks for no title
/// pipeline).
pub(crate) fn keep_early_list() {
    drop(used());
}

/// Whether the title pipeline with `key` was drawn with in an earlier run.
pub(crate) fn wanted_early(key: &str) -> bool {
    used().as_ref().is_some_and(|u| u.before.contains_key(key))
}

/// The title pipeline with `key` was drawn or dispatched with.
pub(crate) fn note_used(key: &str) {
    if used()
        .get_or_insert_with(Used::default)
        .now
        .insert(key.to_owned())
    {
        USED_CHANGED.store(true, Ordering::Relaxed);
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    /// A size the host cannot give is refused, not fatal; others are zeros.
    #[test]
    fn a_save_buffer_the_host_cannot_give_is_refused() {
        assert!(zeroed(usize::MAX / 2).is_none());
        assert_eq!(zeroed(100).as_deref(), Some(&[0u8; 100][..]));
    }


    /// This run's keys stay in the list; earlier runs' fill it up to the cap.
    #[test]
    fn the_early_list_keeps_this_run_first() {
        let keys =
            |r: std::ops::Range<usize>| r.map(|i| format!("{i:032x}")).collect::<HashSet<_>>();
        let before = keys(0..EARLY_MAX)
            .into_iter()
            .enumerate()
            .map(|(i, k)| (k, i))
            .collect();
        let used = Used {
            before,
            now: keys(EARLY_MAX - 10..EARLY_MAX + 10),
        };
        let list = used.list();
        assert_eq!(list.len(), EARLY_MAX);
        assert!(used.now.iter().all(|k| list.contains(k)));
        assert_eq!(
            list.iter().collect::<HashSet<_>>().len(),
            EARLY_MAX,
            "no key twice"
        );
    }

    /// A full list makes room by the oldest runs' keys, and keeps that
    /// order across saves.
    #[test]
    fn a_full_early_list_drops_the_oldest_runs_keys() {
        let key = |i: usize| format!("{i:032x}");
        // As saved: the last run's keys, then the run before's.
        let saved: Vec<String> = (0..EARLY_MAX).map(key).collect();
        let mut used = Used::read(&saved.join("\n"));
        used.now = (EARLY_MAX..EARLY_MAX + 10).map(key).collect();
        used.now.insert(key(EARLY_MAX - 1)); // the oldest key, used again
        let list = used.list();
        assert_eq!(list.len(), EARLY_MAX);
        assert!(used.now.iter().all(|k| list.contains(k)));
        // The ten that go are the oldest ones not used again.
        let dropped: HashSet<String> = (EARLY_MAX - 11..EARLY_MAX - 1).map(key).collect();
        assert!(list.iter().all(|k| !dropped.contains(k)));
        // Read back, this run's keys come first, then the earlier ones in order.
        let again = Used::read(&list.join("\n"));
        assert!(used.now.iter().all(|k| again.before[k] < used.now.len()));
        assert!(again.before[&key(0)] < again.before[&key(1)]);
    }













    #[test]
    fn concurrent_write_atomically_never_fails_or_truncates() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("host-pipelines.bin");
        let threads: Vec<_> = (0..4)
            .map(|t| {
                let target = target.clone();
                std::thread::spawn(move || {
                    let payload = vec![b'a' + t as u8; 4096];
                    for _ in 0..30 {
                        write_atomically(&target, &[&payload]).unwrap();
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let final_bytes = std::fs::read(&target).unwrap();
        assert_eq!(final_bytes.len(), 4096);
        assert!(final_bytes.iter().all(|&b| b == final_bytes[0]));
    }



}

#[cfg(all(test, any(windows, target_os = "macos")))]
mod metal_prebuilt_tests {
    use super::{
        format_metal_prebuilt_list, metal_prebuilt_tag_for, metal_prebuilt_trust,
        parse_metal_prebuilt_list,
    };
    use crate::metal::ArchivePresence;
    use std::collections::{HashMap, HashSet};

    #[test]
    fn metal_prebuilt_tag_tracks_shader_profile_compiler_and_os_build() {
        let base_env: HashMap<&str, &str> = HashMap::new();
        let tag = |env: &HashMap<&str, &str>, os: &str, m4: Option<bool>, full_refl: bool| {
            metal_prebuilt_tag_for("src-hash", b"tx-build", os, m4, full_refl, |k| {
                env.get(k).map(|v| (*v).to_owned())
            })
        };
        let t0 = tag(&base_env, "27A100", Some(true), false);
        assert_ne!(t0, tag(&base_env, "27A200", Some(true), false), "OS build change must bust tag");
        assert_ne!(t0, tag(&base_env, "27A100", Some(false), false), "Metal 3 vs Metal 4 must bust tag");
        assert_ne!(t0, tag(&base_env, "27A100", Some(true), true), "full reflections must bust tag");
        let mut rect_off = base_env.clone();
        rect_off.insert("HAYT_METAL_RECT_VERTEX", "0");
        assert_eq!(t0, tag(&rect_off, "27A100", Some(true), false), "rect-vertex=0 must keep baseline tag");
        let mut rect_on = base_env.clone();
        rect_on.insert("HAYT_METAL_RECT_VERTEX", "1");
        assert_ne!(t0, tag(&rect_on, "27A100", Some(true), false), "rect-vertex=1 must bust tag");
        let mut nf_off = base_env.clone();
        nf_off.insert("HAYT_NOFENCE", "0");
        assert_eq!(t0, tag(&nf_off, "27A100", Some(true), false), "nofence=0 must keep baseline tag");
        let mut nf_on = base_env.clone();
        nf_on.insert("HAYT_NOFENCE", "1");
        assert_ne!(t0, tag(&nf_on, "27A100", Some(true), false), "nofence=1 must bust tag");
        let mut nf_all = base_env.clone();
        nf_all.insert("HAYT_NOFENCE", "all");
        assert_ne!(
            tag(&nf_on, "27A100", Some(true), false),
            tag(&nf_all, "27A100", Some(true), false),
            "nofence=all must differ from nofence=1"
        );

        for (k, v) in [
            ("HAYT_CONSOLE", "series-x"),
            ("HAYT_RAYS", "1"),
            ("HAYT_PRO_LOOK", "1"),
            ("HAYT_DEPTH_OF_FIELD", "0"),
            ("HAYT_VIGNETTE", "0"),
            ("HAYT_METAL_MTL4_FLEX_PSO", "1"),
            ("HAYT_METAL_F16_RNE", "1"),
        ] {
            let mut env = base_env.clone();
            env.insert(k, v);
            assert_ne!(t0, tag(&env, "27A100", Some(true), false), "{k} must bust tag");
        }
    }

    #[test]
    fn metal_prebuilt_trust_blocks_force_empty_and_compute_only_graphics() {
        let full = ArchivePresence {
            compute_shards: 1,
            graphics_shards: 2,
            other_archives: 0,
        };
        let compute_only = ArchivePresence {
            compute_shards: 1,
            graphics_shards: 0,
            other_archives: 0,
        };
        assert_eq!(metal_prebuilt_trust(true, false, Some((true, 3)), full), (false, false));
        assert_eq!(metal_prebuilt_trust(false, true, Some((true, 3)), full), (false, false));
        assert_eq!(metal_prebuilt_trust(false, false, Some((false, 3)), full), (false, false));
        assert_eq!(metal_prebuilt_trust(false, false, Some((true, 0)), full), (false, false));
        assert_eq!(
            metal_prebuilt_trust(false, false, Some((true, 1)), compute_only),
            (true, false),
            "compute-only shards must never trust graphics prebuilt keys"
        );
        assert_eq!(
            metal_prebuilt_trust(false, false, Some((true, 3)), full),
            (true, true)
        );
    }

    #[test]
    fn metal_prebuilt_list_roundtrips_and_gates_by_kind_and_tag() {
        let c: HashSet<String> = ["comp1".to_owned(), "comp2".to_owned()].into_iter().collect();
        let g: HashSet<String> = ["gfx1".to_owned()].into_iter().collect();
        let text = format_metal_prebuilt_list("tag-a", &c, &g);

        assert_eq!(
            parse_metal_prebuilt_list(text.as_bytes(), "tag-a", true, true),
            (c.clone(), g.clone())
        );
        assert_eq!(
            parse_metal_prebuilt_list(text.as_bytes(), "tag-a", true, false),
            (c, HashSet::new()),
            "missing graphics shards must drop graphics keys while keeping compute keys"
        );
        assert_eq!(
            parse_metal_prebuilt_list(text.as_bytes(), "tag-b", true, true),
            (HashSet::new(), HashSet::new()),
            "tag mismatch must drop all keys"
        );
    }
}
