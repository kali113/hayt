//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex or mesh plus pixel pipelines from streams and
//! compute pipelines get host pipelines; amplification, tessellation and
//! geometry stages, and the plain graphics description, keep their
//! containers only. The 32-byte packet after the header stays zero: titles
//! only copy it inline, which our null command-list limits keep from
//! running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
#[cfg(any(windows, target_os = "macos"))]
use std::sync::OnceLock;
use std::sync::{Arc, Mutex};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    #[cfg(any(windows, target_os = "macos"))]
    full_hash: [u8; 32],
    /// The container's length, as logged once its bytes are gone.
    size: usize,
    /// Released after translation unless an experimental mesh/pixel pair may need it.
    #[cfg(any(windows, target_os = "macos", test))]
    container: Mutex<Vec<u8>>,
    /// Its full BLAKE3 once the container is on disk instead
    /// (`HAYT_SPILL_SHADERS`, [`spill`]).
    #[cfg(any(windows, target_os = "macos"))]
    spilled: OnceLock<[u8; 32]>,
    #[cfg(any(windows, target_os = "macos"))]
    translated: OnceLock<Option<Translated>>,
    /// On-disk shader cache path for releasing/reloading `HostShader::dxil`
    /// under `HAYT_LEAN_SHADERS`.
    #[cfg(any(windows, target_os = "macos"))]
    lean_cache_path: OnceLock<std::path::PathBuf>,
    /// Translated `dxil` bytes held between translation and PSO completion
    /// under `HAYT_LEAN_SHADERS`.
    #[cfg(any(windows, target_os = "macos"))]
    lean_dxil: Mutex<Option<Vec<u8>>>,
    /// How it is translated, if not as this run's settings say: the BVH
    /// builder's own forms under `HAYT_BVH_BUILDER=1` ([`builder`]).
    #[cfg(any(windows, target_os = "macos"))]
    options: Option<hayt_shader::emit::Options>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let mut created = false;
    let shader = {
        let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
        shaders
            .get_or_insert_with(HashMap::new)
            .entry(*full.as_bytes())
            .or_insert_with(|| {
                created = true;
                // The programs the ambient stand-in follows are known by
                // name (`crate::ambient`; nothing while it is off).
                #[cfg(windows)]
                crate::ambient::note_program(&full.to_hex()[..16], bytes);
                // So are the ray passes `HAYT_RAY_SKIP` leaves out
                // (`crate::ray_skip`; nothing while it is off).
                #[cfg(windows)]
                crate::ray_skip::note_program(stage, &full.to_hex()[..16], bytes);
                // mac: the program `HAYT_ALPHA_LIGHT` works after
                // (`crate::alpha_light`; nothing while it is off).
                #[cfg(windows)]
                crate::alpha_light::note_program(stage, &full.to_hex()[..16], bytes);
                // mac: upscaler programs (`crate::render_size`; nothing
                // while `HAYT_RENDER_SIZE_LOG` is off).
                #[cfg(windows)]
                crate::render_size::note_program(stage, &full.to_hex()[..16], bytes);
                // mac: every program by name (`HAYT_PROGRAM_NAMES=1`, a
                // diagnostic: which hash in the GPU times is which pass).
                #[cfg(windows)]
                crate::ray_skip::log_name(stage, &full.to_hex()[..16], bytes);
                Arc::new(Shader::with_hash(stage, bytes, full))
            })
            .clone()
    };
    // Written outside the lock every pipeline creation takes.
    #[cfg(windows)]
    if created {
        // With the frame recorder asked for (`HAYT_RECORD`), the
        // container is kept beside its captures, so that a replay can
        // translate it again (one look at a flag without it).
        crate::replay::record::container(&full.to_hex()[..16], bytes);
        spill(&shader, full.as_bytes());
    }
    #[cfg(not(windows))]
    let _ = created;
    shader
}

/// [`SPILL_DIR`]'s name in a cache folder.
#[cfg(any(windows, target_os = "macos"))]
const SPILL_FOLDER: &str = "shader-containers";

/// Folder for shader containers kept on disk until translated
/// (`HAYT_SPILL_SHADERS=1`): the title passes tens of thousands of
/// distinct containers and draws with a few hundred, and holding them all
/// was ~700 MB of an 8 GB Mac's memory.
#[cfg(any(windows, target_os = "macos"))]
static SPILL_DIR: OnceLock<std::path::PathBuf> = OnceLock::new();

/// On-disk shader containers indexed once in the background at startup (`blake3 -> size`).
#[cfg(any(windows, target_os = "macos"))]
static SPILLED_BEFORE: OnceLock<HashMap<[u8; 32], u64>> = OnceLock::new();

#[cfg(any(windows, target_os = "macos"))]
fn list_spilled(dir: &std::path::Path) -> HashMap<[u8; 32], u64> {
    let mut found = HashMap::new();
    for shard in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        for file in std::fs::read_dir(shard.path()).into_iter().flatten().flatten() {
            let name = file.file_name();
            let Some(hash) = name
                .to_str()
                .and_then(|n| n.strip_suffix(".bin"))
                .and_then(|n| blake3::Hash::from_hex(n).ok())
            else {
                continue;
            };
            if let Ok(m) = file.metadata() {
                found.insert(*hash.as_bytes(), m.len());
            }
        }
    }
    found
}

/// The file a container with BLAKE3 `full` is kept in.
#[cfg(any(windows, target_os = "macos"))]
fn spill_path(dir: &std::path::Path, full: &[u8; 32]) -> std::path::PathBuf {
    let hex = blake3::Hash::from(*full).to_hex();
    dir.join(&hex[..2]).join(format!("{hex}.bin"))
}

/// Moves `shader`'s container to disk if spilling is on: written under a
/// temporary name and renamed, so a file found there is whole; one already
/// there from an earlier run is kept.
#[cfg(windows)]
fn spill(shader: &Shader, full: &[u8; 32]) {
    if let Some(dir) = SPILL_DIR.get() {
        spill_to(dir, SPILLED_BEFORE.get(), shader, full);
    }
}

/// [`spill`] into `dir`, skipping disk probes for files already listed in `before` with matching size.
#[cfg(windows)]
fn spill_to(dir: &std::path::Path, before: Option<&HashMap<[u8; 32], u64>>, shader: &Shader, full: &[u8; 32]) {
    let path = spill_path(dir, full);
    let there = match before.and_then(|b| b.get(full)) {
        Some(&size) => size == shader.size as u64,
        None => std::fs::File::open(&path).is_ok(),
    };
    if !there {
        let Some(shard) = path.parent() else { return };
        let mut container = shader.container.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        let ok = crate::make_dir(shard).is_ok()
            && std::fs::write(&tmp, &*container).is_ok()
            && std::fs::rename(&tmp, &path).is_ok();
        if !ok {
            let _ = std::fs::remove_file(&tmp);
            return;
        }
        *container = Vec::new();
    } else {
        *shader.container.lock().unwrap_or_else(|e| e.into_inner()) = Vec::new();
    }
    let _ = shader.spilled.set(*full);
}

impl Shader {
    fn new(stage: &'static str, bytes: &[u8]) -> Shader {
        Self::with_hash(stage, bytes, blake3::hash(bytes))
    }

    fn with_hash(stage: &'static str, bytes: &[u8], digest: blake3::Hash) -> Shader {
        Shader {
            stage,
            hash: digest.to_hex()[..16].to_owned(),
            #[cfg(any(windows, target_os = "macos"))]
            full_hash: *digest.as_bytes(),
            size: bytes.len(),
            #[cfg(any(windows, target_os = "macos", test))]
            container: Mutex::new(bytes.to_vec()),
            #[cfg(any(windows, target_os = "macos"))]
            spilled: OnceLock::new(),
            #[cfg(any(windows, target_os = "macos"))]
            translated: OnceLock::new(),
            #[cfg(any(windows, target_os = "macos"))]
            lean_cache_path: OnceLock::new(),
            #[cfg(any(windows, target_os = "macos"))]
            lean_dxil: Mutex::new(None),
            #[cfg(any(windows, target_os = "macos"))]
            options: None,
        }
    }

    /// A shader of its own (not shared by hash with other pipelines),
    /// translated as `options` say: the BVH builder's forms ([`builder`]).
    #[cfg(windows)]
    fn own(stage: &'static str, bytes: &[u8], options: hayt_shader::emit::Options) -> Arc<Shader> {
        Arc::new(Shader {
            options: Some(options),
            ..Shader::new(stage, bytes)
        })
    }

    #[cfg(all(test, windows))]
    pub(crate) fn for_test(stage: &'static str, translated: Translated) -> Arc<Shader> {
        let shader = Shader::new(stage, b"");
        let _ = shader.translated.set(Some(translated));
        Arc::new(shader)
    }
}

/// A translated shader and the console resources its code reads.
#[cfg(any(windows, target_os = "macos"))]
pub(crate) struct Translated {
    pub(crate) host: hayt_shader::emit::HostShader,
    pub(crate) used: Vec<hayt_shader::UsedResource>,
    /// Whether its console code reads or writes a buffer with a format
    /// (`buffer_*_format_*`, `tbuffer_*`): the native copy would need the
    /// typed view's texture, which the mirror does not give.
    pub(crate) format: bool,
}

#[cfg(any(windows, target_os = "macos"))]
const LEAN_DXIL_CAP: usize = 256;
#[cfg(any(windows, target_os = "macos"))]
static LEAN_DXIL_LRU: Mutex<std::collections::VecDeque<std::sync::Weak<Shader>>> =
    Mutex::new(std::collections::VecDeque::new());
#[cfg(any(windows, target_os = "macos"))]
static LEAN_RELEASED_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(any(windows, target_os = "macos"))]
static LEAN_RELEASED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(any(windows, target_os = "macos"))]
static LEAN_RELOAD_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether translated `dxil` payloads are released after PSO creation and
/// reloaded from the on-disk shader cache only when needed again
/// (`HAYT_LEAN_SHADERS=1` or `programs`).
#[cfg(any(windows, target_os = "macos"))]
pub(crate) fn lean_programs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("HAYT_LEAN_SHADERS")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "programs"));
        if on {
            tracing::info!(
                "HAYT_LEAN_SHADERS: releasing translated shader dxil bytes after pipeline creation"
            );
        }
        on
    })
}

#[cfg(any(windows, target_os = "macos"))]
impl Shader {
    /// `HAYT_METAL_RECT_VERTEX=1`: re-translates vertex shader `self` so it
    /// completes rectangle lists directly (`Options::rect_vertices`). Returns
    /// `Ok(None)` when the shader is ineligible (output DXIL unchanged).
    pub(crate) fn translate_rectangles(&self) -> Result<Option<hayt_shader::emit::HostShader>, String> {
        let first_dxil = self.dxil().ok_or("it has no first dxil")?;
        let container = self.raw_container().ok_or("its container is gone")?;
        let options = self
            .options
            .or_else(|| lighting_options(self.stage, &self.hash))
            .unwrap_or_else(crate::shader_cache::runtime_options);
        let made = crate::shader_cache::host_shader_with(
            &container,
            hayt_shader::emit::Options {
                rect_vertices: true,
                ..options
            },
        )
        .0?;
        Ok((made.dxil.as_slice() != first_dxil.as_ref()).then_some(made))
    }

    /// The translation, made on first use (or taken from the cache); a
    /// shader that does not translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                let (started, cpu) = (std::time::Instant::now(), thread_cpu());
                let (mut done, cached, cache_path) = {
                    let mut container = self.container.lock().unwrap_or_else(|e| e.into_inner());
                    if container.is_empty()
                        && let (Some(full), Some(dir)) = (self.spilled.get(), SPILL_DIR.get())
                    {
                        *container = crate::read_file(&spill_path(dir, full)).unwrap_or_default();
                    }
                    let _ = hayt_shader::emit::code_table_loads();
                    let _ = hayt_shader::emit::halves_order_sites();
                    let options = self.options.or_else(|| lighting_options(self.stage, &self.hash));
                    let (done, cached, cache_path) = translate_with_path(self.stage, &container, options);
                    note_code_table_loads(&self.hash, &(done.as_ref().map(|_| ()).map_err(|e| e.clone()), cached));
                    note_halves_order(&self.hash, &(done.as_ref().map(|_| ()).map_err(|e| e.clone()), cached));
                    // After the translation, not before: if it panics, the
                    // bytes are still there for the next try.
                    let keep_link = link_mesh_outputs() && done.as_ref().is_ok_and(|t| {
                        self.stage == "pixel"
                            || (self.stage == "mesh"
                                && hayt_shader::emit::mesh_outputs(&t.host.dxil)
                                    .is_some_and(|o| o.bytes() > link_mesh_over()))
                    });
                    let keep_atomic64 = done.as_ref().is_ok_and(|t| {
                        hayt_shader::emit::uses_atomic64_typed(&t.host.dxil)
                    });
                    // Keep pixel and vertex containers under Direct-AIR so dual-source
                    // blend re-translation and fused geometry mesh lowering can read them.
                    let keep_air = crate::mac_switches::air_direct()
                        && (self.stage == "pixel" || self.stage == "vertex");
                    let keep_rect = self.stage == "vertex"
                        && crate::mac_switches::rect_vertex()
                        && done.is_ok();
                    let keep_pull = mesh_pull()
                        && self.stage == "mesh"
                        && done.as_ref().is_ok_and(|t| {
                            hayt_shader::emit::mesh_pullable_with(&t.host.dxil, pull_more().0)
                        });
                    // Spilled containers are already safely on disk and reload in raw_container().
                    if self.spilled.get().is_some()
                        || (!keep_link
                            && !keep_atomic64
                            && !keep_air
                            && !keep_rect
                            && !keep_pull
                            && !metal::keep_glass_source(self))
                    {
                        *container = Vec::new();
                    }
                    (done, cached, cache_path)
                };
                let ms = started.elapsed().as_millis() as u64;
                let (user_ms, kernel_ms) = thread_cpu_since(cpu);
                match &done {
                    Ok(t) => {
                        tracing::info!(
                            stage = self.stage,
                            hash = %self.hash,
                            user_data = t.host.user_data.len(),
                            samplers = t.host.samplers.len(),
                            cached,
                            ms,
                            user_ms,
                            kernel_ms,
                            "shader translated"
                        );
                        // D3DMetal makes such a pipeline and marks it a no-op:
                        // its draws are dropped without an error, unless linking
                        // with the pixel shader brings the outputs under the limit.
                        use hayt_shader::emit::{METAL_MESH_OUTPUT_BYTES, mesh_outputs};
                        if let Some(o) = mesh_outputs(&t.host.dxil)
                            .filter(|_| crate::shader_cache::under_wine())
                        {
                            match mesh_limit::alone(o.bytes(), link_mesh_outputs().then(link_mesh_over)) {
                                mesh_limit::Alone::Fits => {}
                                mesh_limit::Alone::Linked => tracing::info!(
                                    hash = %self.hash,
                                    bytes = o.bytes(),
                                    limit = METAL_MESH_OUTPUT_BYTES,
                                    "mesh shader outputs alone exceed Metal's limit; pipeline creation will attempt pixel-shader linking to fit"
                                ),
                                mesh_limit::Alone::Dropped => tracing::warn!(
                                    hash = %self.hash,
                                    bytes = o.bytes(),
                                    limit = METAL_MESH_OUTPUT_BYTES,
                                    vertices = o.vertices,
                                    primitives = o.primitives,
                                    vertex_components = o.vertex_components,
                                    primitive_components = o.primitive_components,
                                    "mesh shader outputs exceed Metal's limit; its draws are likely dropped"
                                ),
                            }
                        }
                    }
                    Err(e) => {
                        tracing::warn!(
                            stage = self.stage,
                            hash = %self.hash,
                            error = %e,
                            cached,
                            ms,
                            user_ms,
                            kernel_ms,
                            "shader does not translate; its pipelines' draws are dropped"
                        );
                        // mac (`HAYT_SHADER_REPLACE`): said if a replacement was to take its place.
                        crate::shader_replace::untranslated(&self.hash, self.stage);
                    }
                }
                if lean_programs()
                    && let Ok(t) = done.as_mut()
                    && !t.host.dxil.is_empty()
                    && let Some(path) = cache_path
                {
                    let _ = self.lean_cache_path.set(path);
                    let dxil = std::mem::take(&mut t.host.dxil);
                    *self.lean_dxil.lock().unwrap_or_else(|e| e.into_inner()) = Some(dxil);
                }
                done.ok()
            })
            .as_ref()
    }

    /// Returns the translated `dxil` bytes, borrowing directly when retained or
    /// transparently reloading from the on-disk shader cache under
    /// `HAYT_LEAN_SHADERS`.
    pub(crate) fn dxil(&self) -> Option<std::borrow::Cow<'_, [u8]>> {
        let t = self.translated()?;
        if !t.host.dxil.is_empty() {
            return Some(std::borrow::Cow::Borrowed(&t.host.dxil));
        }
        {
            let guard = self.lean_dxil.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bytes) = guard.as_deref() {
                return Some(std::borrow::Cow::Owned(bytes.to_vec()));
            }
        }
        let path = self.lean_cache_path.get()?;
        let bytes = crate::shader_cache::read_cached_dxil(path)?;
        let reloads = LEAN_RELOAD_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if reloads == 1 || reloads % 50 == 0 {
            let released = LEAN_RELEASED_COUNT.load(std::sync::atomic::Ordering::Relaxed);
            let mb = LEAN_RELEASED_BYTES.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1_048_576.0;
            tracing::info!(
                released,
                released_mb = format_args!("{mb:.1}"),
                reloads,
                "HAYT_LEAN_SHADERS stats"
            );
        }
        Some(std::borrow::Cow::Owned(bytes))
    }

    /// Releases the temporary translated `dxil` buffer immediately once backed
    /// by `lean_cache_path`.
    fn drop_dxil_now(&self) {
        if self.lean_cache_path.get().is_none() {
            return;
        }
        let taken = self.lean_dxil.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(bytes) = taken {
            let n = LEAN_RELEASED_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let total_b = LEAN_RELEASED_BYTES.fetch_add(
                bytes.len() as u64,
                std::sync::atomic::Ordering::Relaxed,
            ) + bytes.len() as u64;
            if n == 1 || n % 500 == 0 {
                let reloads = LEAN_RELOAD_COUNT.load(std::sync::atomic::Ordering::Relaxed);
                tracing::info!(
                    released = n,
                    released_mb = format_args!("{:.1}", total_b as f64 / 1_048_576.0),
                    reloads,
                    "HAYT_LEAN_SHADERS stats"
                );
            }
        }
    }

    /// Marks `shader`'s temporary translated `dxil` buffer as recently used in
    /// the bounded [`LEAN_DXIL_CAP`]-entry LRU, releasing the oldest evicted
    /// entries after releasing the LRU lock.
    pub(crate) fn release_dxil(shader: &Arc<Shader>) {
        if shader.lean_cache_path.get().is_none() {
            return;
        }
        let weak = Arc::downgrade(shader);
        let evicted: Vec<Arc<Shader>> = {
            let mut lru = LEAN_DXIL_LRU.lock().unwrap_or_else(|e| e.into_inner());
            lru.retain(|w| w.strong_count() > 0 && !std::sync::Weak::ptr_eq(w, &weak));
            lru.push_back(weak);
            let mut out = Vec::new();
            while lru.len() > LEAN_DXIL_CAP {
                if let Some(old) = lru.pop_front().and_then(|w| w.upgrade()) {
                    out.push(old);
                }
            }
            out
        };
        for old in evicted {
            old.drop_dxil_now();
        }
    }

    /// Returns the raw shader container bytes, reloading from `SPILL_DIR` if spilled.
    pub(crate) fn raw_container(&self) -> Option<Vec<u8>> {
        let mut container = self.container.lock().unwrap_or_else(|e| e.into_inner());
        if container.is_empty()
            && let (Some(full), Some(dir)) = (self.spilled.get(), SPILL_DIR.get())
        {
            *container = crate::read_file(&spill_path(dir, full)).unwrap_or_default();
        }
        (!container.is_empty()).then(|| container.clone())
    }

    /// Re-translates this shader from its retained (or spilled) raw container
    /// with explicit `options`, returning a standalone `Arc<Shader>` whose
    /// translation is already populated.
    pub(crate) fn retranslate_with(
        &self,
        options: hayt_shader::emit::Options,
    ) -> Result<Arc<Shader>, String> {
        let raw = {
            let mut container = self.container.lock().unwrap_or_else(|e| e.into_inner());
            if container.is_empty()
                && let (Some(full), Some(dir)) = (self.spilled.get(), SPILL_DIR.get())
            {
                *container = crate::read_file(&spill_path(dir, full)).unwrap_or_default();
            }
            if container.is_empty() {
                return Err("shader container unavailable for re-translation".to_owned());
            }
            container.clone()
        };
        let tr = translate(self.stage, &raw, Some(options)).0?;
        let replaced = Shader {
            stage: self.stage,
            hash: self.hash.clone(),
            full_hash: self.full_hash,
            size: self.size,
            container: Mutex::new(raw),
            spilled: OnceLock::new(),
            translated: OnceLock::new(),
            lean_cache_path: OnceLock::new(),
            lean_dxil: Mutex::new(None),
            options: Some(options),
        };
        let _ = replaced.translated.set(Some(tr));
        Ok(Arc::new(replaced))
    }
}

/// Mac (`HAYT_CODE_TABLE_LOADS`): a program that loads from its own
/// constant table through a buffer descriptor is named once, when it is
/// translated (not when its translation comes from the cache): without the
/// switch such a load is a missing value (a display LUT of one value).
#[cfg(any(windows, target_os = "macos"))]
fn note_code_table_loads(
    hash: &impl std::fmt::Display,
    done: &(Result<(), String>, bool),
) {
    let loads = hayt_shader::emit::code_table_loads();
    if loads > 0 {
        tracing::info!(
            hash = %hash,
            loads,
            read = crate::mac_switches::code_table_loads(),
            translated = done.0.is_ok(),
            "a buffer load through a descriptor around the code's constant table (HAYT_CODE_TABLE_LOADS=1 reads it)"
        );
    }
}

/// Mac (`hayt_shader::emit::halves_order_sites`): a
/// wave64 compute program of more than 32 threads that loads a UAV after a
/// UAV store with no group barrier between is named once, when it is
/// translated (not when its translation comes from the cache): the
/// console's lockstep orders that, 32-lane host waves do not. `barriers`:
/// group barriers that order it (`HAYT_HALVES_ORDER=1` places them);
/// `unordered`: loads in divergent code no barrier can order. Addresses are
/// not looked at, so it is an upper bound on the programs that race.
#[cfg(any(windows, target_os = "macos"))]
fn note_halves_order(hash: &impl std::fmt::Display, done: &(Result<(), String>, bool)) {
    if let Some([barriers, unordered]) = hayt_shader::emit::halves_order_sites() {
        tracing::info!(
            hash = %hash,
            barriers,
            unordered,
            translated = done.0.is_ok(),
            "UAV order across 32-lane halves: a load after another lane's store with no barrier between"
        );
    }
}

/// This thread's processor time so far, user and kernel, in 100 ns units.
#[cfg(windows)]
fn thread_cpu() -> (u64, u64) {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let mut t = [FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 }; 4];
    let [created, exited, kernel, user] = &mut t;
    // SAFETY: four times of our own thread into our own variables.
    unsafe { GetThreadTimes(GetCurrentThread(), created, exited, kernel, user) };
    let v = |f: &FILETIME| u64::from(f.dwHighDateTime) << 32 | u64::from(f.dwLowDateTime);
    (v(user), v(kernel))
}

/// This thread's processor time since `then` ([`thread_cpu`]): user and
/// kernel milliseconds. Against the wall time, it tells work from waiting
/// (for a processor, a lock, the disk).
#[cfg(windows)]
fn thread_cpu_since(then: (u64, u64)) -> (u64, u64) {
    let now = thread_cpu();
    ((now.0 - then.0) / 10_000, (now.1 - then.1) / 10_000)
}

#[cfg(target_os = "macos")]
fn thread_cpu() -> (u64, u64) {
    (0, 0)
}

#[cfg(target_os = "macos")]
fn thread_cpu_since(_then: (u64, u64)) -> (u64, u64) {
    (0, 0)
}

/// Only the BVH probe variants and the primary gather. In particular the
/// voxel and fallback probe programs do not traverse the same structure.
#[cfg(any(windows, target_os = "macos", test))]
fn clean_ray_program(mode: &str, name: &str) -> bool {
    (matches!(mode, "probes" | "both")
        && (name.starts_with("CS_ScreenProbes_TraceRays_BVH_")
            || name.starts_with("CS_ScreenProbes_TraceRays_RayBinning_BVH_")))
        || (matches!(mode, "primary" | "both") && name.starts_with("CS_Primary_GatherVBuffer_"))
}

/// CS_Gather_Classified_2 and _18. Reuse the container hash already
/// computed at registration, without scanning every program for its name.
#[cfg(any(windows, target_os = "macos", test))]
fn lighting_gather(stage: &str, hash: &str) -> bool {
    stage == "compute" && matches!(hash, "8bbcbda6008eaa37" | "776d835da5ffa646")
}

/// The most expensive CS_RaytracingResolve variants across four M5 profiles.
/// Restrict by container hash: a material name can cover many binaries, and
/// enabling cleanup for every permutation would invalidate ~1,000 entries.
#[cfg(any(windows, target_os = "macos", test))]
fn reflection_resolve(stage: &str, hash: &str) -> bool {
    const MATERIALS: [&str; 16] = [
        "ccb2ef0f61223a15", "44dfb4c9f4f58355", "46539424133f9b74", "230256e20bfd61ab",
        "9a6eb0b35e956927", "3d547602bdedb4eb", "b74ef432b1989b12", "6c86597c4a6c9c5a",
        "0bb64e3e583c4899", "efdb8133aabc37fe", "a3f168d1790bbff9", "8b566eecfb71cacc",
        "479975ca9ff7e370", "a2352b9e2e9687eb", "a5dcdb5ab74beaeb", "2c3c2602cf51d780",
    ];
    stage == "compute" && MATERIALS.contains(&hash)
}

#[cfg(any(windows, target_os = "macos"))]
fn lighting_options(stage: &str, hash: &str) -> Option<hayt_shader::emit::Options> {
    static GATHER: OnceLock<bool> = OnceLock::new();
    static REFLECTION: OnceLock<bool> = OnceLock::new();
    let gather = lighting_gather(stage, hash);
    let enabled = if gather {
        GATHER.get_or_init(|| {
            std::env::var("HAYT_METAL_LIGHTING_OPT").map_or(true, |v| v.trim() != "0")
        })
    } else if reflection_resolve(stage, hash) {
        REFLECTION.get_or_init(|| {
            std::env::var("HAYT_METAL_REFLECTION_OPT").is_ok_and(|v| v.trim() == "1")
        })
    } else {
        return None;
    };
    if !*enabled || !crate::metal::on() {
        return None;
    }
    let mut options = crate::shader_cache::runtime_options();
    if options.shader_clean & !hayt_shader::emit::clean::SWITCHED == 0 {
        options.shader_clean |= hayt_shader::emit::clean::ALL;
    }
    // Both shortcuts retain the original float results. The translation
    // cache keys on these flags and the cleanup mask.
    options.fast_math = true;
    options.fast_flush = true;
    if gather {
        tracing::info!(hash, passes = options.shader_clean, "HAYT_METAL_LIGHTING_OPT");
    } else {
        tracing::info!(hash, passes = options.shader_clean, "HAYT_METAL_REFLECTION_OPT");
    }
    Some(options)
}

/// Select before the cache lookup so the existing shader_clean key covers
/// these variants. Leave explicit builder options and global masks alone.
#[cfg(windows)]
fn ray_clean_options(stage: &str, container: &[u8]) -> Option<hayt_shader::emit::Options> {
    static MODE: OnceLock<String> = OnceLock::new();
    let mode = MODE.get_or_init(|| std::env::var("HAYT_RAY_CLEAN").unwrap_or_default());
    if stage != "compute" || !matches!(mode.trim(), "probes" | "primary" | "both")
        || !crate::metal::on() || !builder::on()
    {
        return None;
    }
    let name = crate::ray_skip::program_name(container)?;
    if !clean_ray_program(mode.trim(), &name) {
        return None;
    }
    let mut options = crate::shader_cache::runtime_options();
    if options.shader_clean & !hayt_shader::emit::clean::SWITCHED == 0 {
        options.shader_clean |= hayt_shader::emit::clean::ALL;
    }
    tracing::info!(program = %name, passes = options.shader_clean, "HAYT_RAY_CLEAN");
    Some(options)
}

#[cfg(target_os = "macos")]
fn ray_clean_options(_stage: &str, _container: &[u8]) -> Option<hayt_shader::emit::Options> {
    None
}

/// The translation, whether it came from the cache, and its cache path when
/// backed by the on-disk shader cache.
#[cfg(any(windows, target_os = "macos"))]
fn translate_with_path(
    stage: &str,
    container: &[u8],
    options: Option<hayt_shader::emit::Options>,
) -> (Result<Translated, String>, bool, Option<std::path::PathBuf>) {
    let opts = options
        .or_else(|| ray_clean_options(stage, container))
        .unwrap_or_else(crate::shader_cache::runtime_options);
    let (host, cached, path) = crate::shader_cache::host_shader_with_path(container, opts);
    (host.and_then(|host| with_resources(container, host)), cached, path)
}

/// The translation, and whether it came from the cache.
#[cfg(any(windows, target_os = "macos"))]
fn translate(
    stage: &str,
    container: &[u8],
    options: Option<hayt_shader::emit::Options>,
) -> (Result<Translated, String>, bool) {
    let (res, cached, _) = translate_with_path(stage, container, options);
    (res, cached)
}

#[cfg(any(windows, target_os = "macos"))]
fn with_resources(
    container: &[u8],
    host: hayt_shader::emit::HostShader,
) -> Result<Translated, String> {
    use hayt_shader::{Container, FourCC, HwStage};
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let program = match c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) {
        Some(part) => hayt_shader::native_programs(part.data)
            .map_err(|e| e.to_string())?
            .into_iter()
            .find(|p| {
                matches!(
                    p.stage,
                    HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
                )
            }),
        None => None,
    };
    let format = program.as_ref().is_some_and(|p| reads_formats(&p.code));
    // mac (`HAYT_METAL_RT=only`): a compute program with a node test walks the console's ray-tracing
    // structures, which that mode never builds (`crate::shader_replace::walks`).
    if let Some(p) = &program
        && matches!(p.stage, HwStage::Cs)
        && tests_nodes(&p.code)
    {
        crate::shader_replace::note_walks(&blake3::hash(container).to_hex()[..16]);
    }
    // mac (`HAYT_SHADER_REPLACE`): a named program's replacement has its host-computed
    // user-data words after the console layout's own.
    if crate::shader_replace::on()
        && let Some(p) = &program
    {
        crate::shader_replace::note_layout(
            &blake3::hash(container).to_hex()[..16],
            crate::shader_replace::layout_words(&p.layout),
        );
    }
    let used = program.map(|p| p.used).unwrap_or_default();
    Ok(Translated { host, used, format })
}

/// mac (`HAYT_SHADER_REPLACE`): the shader `s` with its
/// replacement's code and interface in place of its translation's, when the switch names its
/// program and the replacements' folder has a usable file for it. One per program: the
/// replacement is checked and logged once.
#[cfg(any(windows, target_os = "macos"))]
pub(crate) fn replaced(s: &Arc<Shader>) -> Option<Arc<Shader>> {
    static REPLACED: Mutex<Option<HashMap<([u8; 32], bool), Option<Arc<Shader>>>>> = Mutex::new(None);
    if !crate::shader_replace::names(&s.hash) {
        return None;
    }
    let translated = s.translated()?;
    // The BVH builder's own forms of a program are other translations of it.
    let key = (s.full_hash, s.options.is_some());
    let mut replaced = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
    replaced
        .get_or_insert_with(HashMap::new)
        .entry(key)
        .or_insert_with(|| {
            let (host, _) = crate::shader_replace::apply(&s.hash, s.stage, &translated.host)?;
            Some(s.with_translation(Translated { host, used: translated.used.clone(), format: translated.format }))
        })
        .clone()
}

/// Whether console code has a buffer access with a format; code that
/// does not decode counts as having one.
pub(crate) fn reads_formats(code: &[u8]) -> bool {
    hayt_shader::gfx10::decode(code).map_or(true, |all| {
        all.iter().filter_map(|i| i.name()).any(|n| {
            n.starts_with("tbuffer_") || (n.starts_with("buffer_") && n.contains("_format_"))
        })
    })
}

/// Whether console code has a test of a ray against a node of a ray-tracing structure
/// (`image_bvh_intersect_ray`, `image_bvh64_intersect_ray`); code that does not decode counts as having none.
pub(crate) fn tests_nodes(code: &[u8]) -> bool {
    hayt_shader::gfx10::decode(code)
        .is_ok_and(|all| all.iter().filter_map(|i| i.name()).any(|n| n.starts_with("image_bvh") && n.ends_with("_intersect_ray")))
}

#[cfg(any(windows, target_os = "macos"))]
fn link_mesh_outputs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // On by default under Wine (D3DMetal): an over-limit mesh pipeline there
    // is made, draws nothing and its submission never completes.
    // mac: and whenever the rows of a linked pair are merged
    // (`merge_mesh_rows`), which is a way of linking.
    *ON.get_or_init(|| {
        merge_mesh_rows() != 0
            || match std::env::var_os("HAYT_LINK_MESH_OUTPUTS") {
                Some(v) => crate::switch::value_is_on(Some(&v)),
                None => crate::shader_cache::under_wine(),
            }
    })
}

/// macOS port, `HAYT_MERGE_MESH_ROWS`: a linked mesh and pixel pair also
/// gets each output row that holds several elements as one element (1), or
/// every row as a whole `float4` (2), or as 1 with the rows reordered (3), or
/// as 3 with the clip and cull distances in the last registers (4, a test),
/// or as 4 with the three-component rows first, `float4` rows last (5, a test),
/// or in the order that is smallest by the measured rule, with components
/// the pixel shader never reads left out of the elements around them (6),
/// or as 6 with the clip distances the mesh program writes as a constant
/// that is not negative, which clip nothing, left out (8, exact: the last
/// two ground pairs then fit with the clipper), or as 8 with the clip
/// distances of a pair still over Metal's limit passed as an ordinary
/// element that the pixel shader discards by (7, not exact, and costly
/// where it applies: such a pixel shader loses its early depth test);
/// see `hayt_shader::emit::translate_linked`.
#[cfg(any(windows, target_os = "macos"))]
pub(crate) fn merge_mesh_rows() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        // On under D3DMetal, whose limit this is for, at level 8: the
        // measured smallest order, and clip distances a mesh program writes
        // as a constant that clips nothing left out of the pair. Exact; all
        // four pairs that were no-ops draw, with the early depth test kept
        // (run 26 November 17:47: no size error, 270 to 350 ms of GPU time
        // in the prison yard, as at level 6). `=7` adds a pixel-shader clip
        // for a pair still over the limit (none now), `=6` is the order
        // alone, `=3` the reorder before the measured rule, `=0` off.
        let default = if crate::shader_cache::under_wine() { 8 } else { 0 };
        std::env::var("HAYT_MERGE_MESH_ROWS").ok().and_then(|v| v.parse().ok()).filter(|m| *m <= 8).unwrap_or(default)
    })
}

/// The output size, as Hayt counts it, above which a mesh shader is
/// translated again with its pixel shader: Metal's limit, or with
/// `HAYT_MERGE_MESH_ROWS` a lower mark (`HAYT_LINK_MESH_OVER`, bytes;
/// 24576 if unset), because D3DMetal counts rows of several elements larger.
#[cfg(any(windows, target_os = "macos"))]
pub(crate) fn link_mesh_over() -> u32 {
    static OVER: OnceLock<u32> = OnceLock::new();
    *OVER.get_or_init(|| {
        if merge_mesh_rows() == 0 {
            return hayt_shader::emit::METAL_MESH_OUTPUT_BYTES;
        }
        std::env::var("HAYT_LINK_MESH_OVER").ok().and_then(|v| v.parse().ok()).unwrap_or(24576)
    })
}

/// Whether a mesh pipeline whose outputs are still over Metal's 32 KiB after
/// linking is refused rather than made. On by default under Wine: on
/// D3DMetal (3.0 and 4.0 beta 3) such a pipeline hangs the queue for good,
/// and the title's watchdog then ends the run. Its draws are
/// dropped instead. `HAYT_MESH_OVER_LIMIT=1` makes it anyway.
#[cfg(windows)]
pub(crate) fn refuse_over_limit_mesh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("HAYT_MESH_OVER_LIMIT") {
        Some(v) => !crate::switch::value_is_on(Some(&v)),
        None => crate::shader_cache::under_wine(),
    })
}

#[cfg(any(windows, target_os = "macos"))]
struct LinkedPair {
    mesh: Arc<Shader>,
    pixel: Option<Arc<Shader>>,
}

#[cfg(any(windows, target_os = "macos"))]
type LinkedKey = ([u8; 32], Option<[u8; 32]>, bool);

#[cfg(any(windows, target_os = "macos"))]
impl Shader {
    fn with_translation(&self, translated: Translated) -> Arc<Shader> {
        let cell = OnceLock::new();
        let _ = cell.set(Some(translated));
        Arc::new(Shader {
            stage: self.stage,
            hash: self.hash.clone(),
            full_hash: self.full_hash,
            size: self.size,
            container: Mutex::new(Vec::new()),
            spilled: OnceLock::new(),
            translated: cell,
            lean_cache_path: OnceLock::new(),
            lean_dxil: Mutex::new(None),
            options: self.options,
        })
    }
}

/// Re-translates a mesh shader together with its paired pixel shader (if any)
/// so arbitrary mesh outputs unread by the pixel shader are pruned under
/// Metal's 32 KiB mesh output limit (`hayt_shader::emit::METAL_MESH_OUTPUT_BYTES`).
#[cfg(any(windows, target_os = "macos"))]
pub(crate) fn translate_linked(
    ms: &Shader,
    ps: Option<&Shader>,
    dual_source: bool,
) -> Option<(Arc<Shader>, Option<Arc<Shader>>)> {
    static LINKED: Mutex<Option<HashMap<LinkedKey, Option<LinkedPair>>>> = Mutex::new(None);
    let key = (ms.full_hash, ps.map(|p| p.full_hash), dual_source);
    if let Some(hit) = LINKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&key))
    {
        return hit
            .as_ref()
            .map(|pair| (pair.mesh.clone(), pair.pixel.clone()));
    }
    let mut options = crate::shader_cache::runtime_options();
    options.dual_source = dual_source;
    let (translated, from_cache) = crate::shader_cache::host_linked(
        &ms.full_hash,
        ps.map(|p| &p.full_hash),
        options,
        merge_mesh_rows(),
        || {
            let mesh_bytes = ms.raw_container().unwrap_or_default();
            let pixel_bytes = ps.map(|p| p.raw_container().unwrap_or_default());
            (mesh_bytes, pixel_bytes)
        },
    );
    let result = match translated {
        Ok((ms_host, ps_host)) => {
            let outputs = hayt_shader::emit::mesh_outputs(&ms_host.dxil);
            let ms_bytes = outputs.map(|o| o.bytes());
            // Metal's own count (`MeshOutputs::metal_bytes`, measured):
            // what D3DMetal refuses the pipeline for when it is over.
            let metal_bytes = outputs.map(|o| o.metal_bytes());
            let ms_used = ms.translated()?.used.clone();
            let ms_format = ms.translated()?.format;
            let mesh = ms.with_translation(Translated {
                host: ms_host,
                used: ms_used,
                format: ms_format,
            });
            let pixel = match (ps, ps_host) {
                (Some(p), Some(host)) => Some(p.with_translation(Translated {
                    host,
                    used: p.translated()?.used.clone(),
                    format: p.translated()?.format,
                })),
                _ => None,
            };
            tracing::info!(
                mesh = %ms.hash,
                pixel = ps.map_or("none", |p| p.hash.as_str()),
                bytes = ms_bytes,
                metal_bytes,
                from_cache,
                "mesh and pixel linked under 32 KiB output budget"
            );
            if metal_bytes.is_some_and(|b| b > hayt_shader::emit::METAL_MESH_OUTPUT_BYTES) {
                tracing::warn!(
                    mesh = %ms.hash,
                    pixel = ps.map_or("none", |p| p.hash.as_str()),
                    metal_bytes,
                    "linked mesh outputs are over Metal's 32768 bytes: under D3DMetal the pipeline draws nothing"
                );
            }
            Some(LinkedPair { mesh, pixel })
        }
        Err(e) => {
            tracing::warn!(
                mesh = %ms.hash,
                pixel = ps.map_or("none", |p| p.hash.as_str()),
                error = %e,
                "linked mesh/pixel translation failed; using standalone translation"
            );
            None
        }
    };
    let out = result
        .as_ref()
        .map(|pair| (pair.mesh.clone(), pair.pixel.clone()));
    LINKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(key, result);
    out
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// Whether it is one of the title's acceleration-structure builder's
    /// ([`builder`]).
    #[cfg(windows)]
    builder: bool,
    /// A builder pipeline's form for dispatches counted in threads
    /// (`HAYT_BVH_BUILDER=1`, [`builder::forms`]); None otherwise.
    #[cfg(windows)]
    threads: Option<builder::ThreadForm>,
    /// What its programs are to the ambient stand-in ([`crate::ambient`]):
    /// bits, 0 for nothing (always while the stand-in is off).
    #[cfg(windows)]
    ambient: u8,
    /// Which ray passes `HAYT_RAY_SKIP` leaves out it is, by bits
    /// ([`ray_pass_left_out`]): 0 for none (always while it is off, unless
    /// `HAYT_AB` flips it: then what either side leaves out; and for the
    /// programs the ambient stand-in works after).
    #[cfg(windows)]
    ray_pass: u8,
    /// mac: whether its program is the one `HAYT_ALPHA_LIGHT` works
    /// after ([`alpha_light`]; always false while it is off).
    #[cfg(windows)]
    alpha_light: bool,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.size, hash = %shader.hash, "first bind");
    }
}

/// mac (`HAYT_MASK_COUNT`, `crate::mask_count`): the hash of `this`'s
/// `stage` shader as the pipeline lines print it, as a number; `None` for a
/// null pipeline or a stage it does not have.
pub(crate) fn stage_hash(this: This, stage: &str) -> Option<u64> {
    if this.is_null() {
        return None;
    }
    let shader = pipeline(this).shaders.iter().find(|s| s.stage == stage)?;
    u64::from_str_radix(&shader.hash, 16).ok()
}

/// The host pipeline of a title pipeline; `None` if it is skipped, one of its
/// shaders does not translate, the host refuses it, or it is still being made
/// (its first use starts that, see [`make`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// `HAYT_METAL_MESH_PULL`: opt-in compute mesh-pull (`1`, `depth`, or `all`).
#[cfg(any(windows, target_os = "macos"))]
pub(crate) fn mesh_pull() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let val = std::env::var("HAYT_METAL_MESH_PULL").unwrap_or_default();
        let mode = val.trim();
        let on = matches!(mode, "1" | "all" | "depth");
        if on {
            let (clip, linked) = pull_more();
            let (lean_reads, lean_f16) = pull_lean();
            tracing::info!(
                mode,
                lean_reads,
                lean_f16,
                once = pull_once(),
                clip,
                linked,
                "HAYT_METAL_MESH_PULL enabled (adapted from earlier GPL-3.0-or-later projects; see NOTICE)"
            );
        }
        on
    })
}

/// True when `HAYT_METAL_MESH_PULL=all` (pull color and depth passes, not only depth-only).
#[cfg(any(windows, target_os = "macos"))]
pub(crate) fn pull_all() -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    *ALL.get_or_init(|| {
        std::env::var("HAYT_METAL_MESH_PULL").is_ok_and(|v| v.trim() == "all")
    })
}

/// `HAYT_METAL_PULL_LEAN`: comma-separated `(reads, f16)` opt-ins.
#[cfg(any(windows, target_os = "macos"))]
pub(crate) fn pull_lean() -> (bool, bool) {
    static LEAN: OnceLock<(bool, bool)> = OnceLock::new();
    *LEAN.get_or_init(|| {
        let raw = std::env::var("HAYT_METAL_PULL_LEAN").unwrap_or_default();
        let (mut reads, mut f16) = (false, false);
        for tok in raw.split(',').map(str::trim) {
            match tok {
                "reads" => reads = true,
                "f16" => f16 = true,
                "all" | "1" => {
                    reads = true;
                    f16 = true;
                }
                _ => {}
            }
        }
        (reads, f16)
    })
}

/// True when `HAYT_METAL_PULL_ONCE=1` (emit each mesh thread's primitive indices once).
#[cfg(any(windows, target_os = "macos"))]
pub(crate) fn pull_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("HAYT_METAL_PULL_ONCE").is_ok_and(|v| v.trim() == "1")
    })
}

/// `HAYT_METAL_MESH_PULL_MORE`: comma-separated `(clip, linked)` opt-ins.
#[cfg(any(windows, target_os = "macos"))]
pub(crate) fn pull_more() -> (bool, bool) {
    static MORE: OnceLock<(bool, bool)> = OnceLock::new();
    *MORE.get_or_init(|| {
        let raw = std::env::var("HAYT_METAL_MESH_PULL_MORE").unwrap_or_default();
        let (mut clip, mut linked) = (false, false);
        for tok in raw.split(',').map(str::trim) {
            match tok {
                "clip" => clip = true,
                "linked" => linked = true,
                "all" | "1" => {
                    clip = true;
                    linked = true;
                }
                _ => {}
            }
        }
        (clip, linked)
    })
}

/// `HAYT_METAL_MESH_PULL_AB=<seconds>`: live interleaved A/B toggle (even=HW mesh, odd=compute pull).
#[cfg(windows)]
pub(crate) fn pull_turn() -> bool {
    static SECS: OnceLock<u64> = OnceLock::new();
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    static LAST_PHASE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    let secs = *SECS.get_or_init(|| {
        std::env::var("HAYT_METAL_MESH_PULL_AB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0)
    });
    if secs == 0 {
        return true;
    }
    let epoch = EPOCH.get_or_init(std::time::Instant::now);
    let phase = epoch.elapsed().as_secs() / secs;
    let on = (phase & 1) == 1;
    let prev = LAST_PHASE.swap(phase, std::sync::atomic::Ordering::Relaxed);
    if prev != phase {
        tracing::info!(
            phase,
            secs,
            mode = if on { "pull" } else { "mesh" },
            "HAYT_METAL_MESH_PULL_AB phase flip"
        );
    }
    on
}

/// Compute mesh-pull lowering of a mesh shader: standalone compute `Shader`,
/// synthesized vertex-pull DXBC container, and vertex byte stride.
#[cfg(any(windows, target_os = "macos"))]
pub(crate) struct Pulled {
    pub(crate) compute: Arc<Shader>,
    pub(crate) vertex: Vec<u8>,
    pub(crate) stride: u32,
}

/// Re-translates `ms` as a compute mesh-pull shader + synthesized vertex-pull
/// container, memoized by `(ms.full_hash, keep)`.
#[cfg(any(windows, target_os = "macos"))]
pub(crate) fn translate_pull(
    ms: &Arc<Shader>,
    keep: Option<hayt_shader::emit::PullKeep>,
) -> Option<Arc<Pulled>> {
    type PullKey = ([u8; 32], Option<hayt_shader::emit::PullKeep>);
    static PULLED: Mutex<Option<HashMap<PullKey, Option<Arc<Pulled>>>>> = Mutex::new(None);
    let key = (ms.full_hash, keep);
    if let Some(hit) = PULLED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&key))
    {
        return hit.clone();
    }
    let built = (|| {
        let raw = ms.raw_container()?;
        let mut opts = ms.options.unwrap_or_else(crate::shader_cache::runtime_options);
        opts.mesh_pull = true;
        opts.mesh_pull_clip = pull_more().0;
        opts.mesh_pull_once = pull_once();
        opts.pull_keep = keep;
        let (done, cached) = translate("mesh", &raw, Some(opts));
        let (mut tr, cached) = match done {
            Ok(tr) => (tr, cached),
            Err(e) if keep.is_some_and(|k| k.half) => {
                let fallback = keep
                    .filter(|_| pull_lean().0)
                    .map(|k| hayt_shader::emit::PullKeep { half: false, ..k });
                tracing::debug!(
                    mesh = %ms.hash,
                    error = %e,
                    "mesh-pull packed f16 refused; retrying without half packing"
                );
                opts.pull_keep = fallback;
                let (retry, retry_cached) = translate("mesh", &raw, Some(opts));
                match retry {
                    Ok(tr) => (tr, retry_cached),
                    Err(e2) => {
                        tracing::debug!(mesh = %ms.hash, error = %e2, "mesh-pull translation refused");
                        return None;
                    }
                }
            }
            Err(e) => {
                tracing::debug!(mesh = %ms.hash, error = %e, "mesh-pull translation refused");
                return None;
            }
        };
        let (stride, vertex, compute_dxil) = hayt_shader::emit::pull_parts(&tr.host.dxil)?;
        tr.host.dxil = compute_dxil;
        let cell = OnceLock::new();
        let _ = cell.set(Some(tr));
        let compute = Arc::new(Shader {
            stage: "compute",
            hash: ms.hash.clone(),
            full_hash: ms.full_hash,
            size: ms.size,
            container: Mutex::new(Vec::new()),
            spilled: OnceLock::new(),
            translated: cell,
            lean_cache_path: OnceLock::new(),
            lean_dxil: Mutex::new(None),
            options: Some(opts),
        });
        tracing::debug!(
            mesh = %ms.hash,
            stride,
            cached,
            lean = keep.is_some(),
            "mesh-pull shader translated"
        );
        Some(Arc::new(Pulled { compute, vertex, stride }))
    })();
    PULLED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(key, built.clone());
    built
}

/// The compute mesh-pull variant of a title pipeline, when enabled and on its AB turn.
#[cfg(windows)]
pub(crate) fn metal_pull<'a>(this: This) -> Option<&'a metal::PullPipeline> {
    if this.is_null() || !mesh_pull() || !pull_turn() {
        return None;
    }
    make::ready_pull(&pipeline(this).host)
}

/// The Metal pipeline of a title pipeline (`HAYT_GPU=metal`).
#[cfg(windows)]
pub(crate) fn metal_pipeline<'a>(this: This) -> Option<&'a metal::MetalPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready_metal(&pipeline(this).host)
}

/// How a dispatch counted in threads (`DispatchX` with flag 0x20) runs
/// with the title pipeline.
#[cfg(windows)]
pub(crate) enum Counted<'a> {
    /// As groups, as before: the pipeline has no forms of the builder's
    /// (`HAYT_BVH_BUILDER` off, or not the builder's).
    Groups,
    /// From this pipeline, in groups of this size.
    Form(&'a host::HostPipeline, [u32; 3]),
    /// Not at all: the builder pipeline's form for it is refused.
    Missing(String),
}

/// How a dispatch counted in threads runs with the title pipeline.
#[cfg(windows)]
pub(crate) fn counted<'a>(this: This) -> Counted<'a> {
    let Some(t) = (!this.is_null()).then(|| pipeline(this).threads.as_ref()).flatten() else {
        return Counted::Groups;
    };
    match make::ready(&t.pending) {
        Some(p) => Counted::Form(p, t.group),
        None => Counted::Missing(format!(
            "a DispatchX counted in threads with compute {}, whose form for it is not made",
            pipeline(this).shaders.first().map_or("?", |s| s.hash.as_str())
        )),
    }
}

/// How a dispatch counted in threads (`DispatchX` with flag 0x20) runs on Metal.
#[cfg(windows)]
pub(crate) enum MetalCounted<'a> {
    Groups,
    Form(&'a metal::MetalPipeline, [u32; 3]),
    Missing(String),
}

/// How a dispatch counted in threads runs on Metal with the title pipeline.
#[cfg(windows)]
pub(crate) fn metal_counted<'a>(this: This) -> MetalCounted<'a> {
    let Some(t) = (!this.is_null()).then(|| pipeline(this).threads.as_ref()).flatten() else {
        return MetalCounted::Groups;
    };
    match make::ready_metal(&t.pending) {
        Some(p) => MetalCounted::Form(p, t.group),
        None => MetalCounted::Missing(format!(
            "a DispatchX counted in threads with compute {}, whose Metal form for it is not made",
            pipeline(this).shaders.first().map_or("?", |s| s.hash.as_str())
        )),
    }
}

/// The BVH builder runs no more in this run (`builder::trip`).
#[cfg(windows)]
pub(crate) fn stop_builder(why: String) {
    builder::trip(why);
}

/// The host GPU ended a submission before it finished: under
/// `HAYT_BVH_BUILDER=1` the builder stops if it ran this frame or the
/// last (`builder::submission_lost`).
#[cfg(windows)]
pub(crate) fn submission_lost() {
    builder::submission_lost();
}

/// True when this frame can trace against the title's acceleration structures.
#[cfg(windows)]
pub(crate) fn builder_runs() -> bool {
    builder::runs()
}

/// Whether a dispatch with the title pipeline is held back: it is the
/// acceleration-structure builder's, which does not run this frame
/// ([`builder::runs`]).
#[cfg(windows)]
pub(crate) fn held_back(this: This) -> bool {
    !this.is_null() && pipeline(this).builder && !builder::runs()
}

/// Whether a dispatch with the title pipeline is left out: it is one of
/// the ray passes `HAYT_RAY_SKIP` leaves out (`crate::ray_skip`: by
/// default none here unless set), and the
/// acceleration-structure builder does not run this frame
/// ([`builder::runs`]), so there is nothing to trace against. Counted
/// there when it is.
///
/// mac: on `HAYT_AB` side `b` (`crate::ab`), the recording list's: the
/// parts that side leaves out.
#[cfg(windows)]
pub(crate) fn ray_pass_left_out(this: This, b: bool) -> bool {
    if this.is_null() {
        return false;
    }
    let kind = pipeline(this).ray_pass;
    if kind == 0 {
        return false;
    }
    let kind = kind & crate::ray_skip::parts_at(b);
    if kind == 0 || builder::runs() {
        // mac: counted for `HAYT_PROGRAM_NAMES=1` (nothing while it is off).
        crate::ray_skip::count(pipeline(this).ray_pass, false);
        return false;
    }
    crate::ray_skip::left_out(kind);
    crate::ray_skip::count(kind, true);
    true
}

/// [`ray_pass_left_out`], asked ahead and not counted (mac: hoisted clamps
/// of indirect dispatches, `crate::list`).
#[cfg(windows)]
pub(crate) fn ray_pass_is_left_out(this: This, b: bool) -> bool {
    !this.is_null() && {
        let kind = pipeline(this).ray_pass;
        kind != 0 && (kind & crate::ray_skip::parts_at(b)) != 0
    } && !builder::runs()
}

/// What the title pipeline's programs are to the ambient stand-in
/// ([`crate::ambient`]): bits, 0 for nothing.
#[cfg(windows)]
pub(crate) fn ambient_role(this: This) -> u8 {
    if this.is_null() { 0 } else { pipeline(this).ambient }
}

/// mac: whether the title pipeline's program is the one
/// `HAYT_ALPHA_LIGHT` works after ([`crate::alpha_light`]).
#[cfg(windows)]
pub(crate) fn alpha_light(this: This) -> bool {
    !this.is_null() && pipeline(this).alpha_light
}

/// mac: the title pipeline's shader hashes, as logged
/// (`crate::render_size`).
#[cfg(windows)]
pub(crate) fn shader_hashes<'a>(this: This) -> impl Iterator<Item = &'a str> {
    (!this.is_null())
        .then(|| pipeline(this))
        .into_iter()
        .flat_map(|p: &'a Pipeline| p.shaders.iter().map(|s| s.hash.as_str()))
}

/// A title DLL was mapped at `base`, `size` bytes (the acceleration-
/// structure builder's pipelines are known by its image).
#[cfg(windows)]
pub fn note_title_dll(file: &str, base: usize, size: usize) {
    builder::note_title_dll(file, base, size);
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Host pipelines made so far this run (the FPS counter's shader rows).
#[cfg(windows)]
pub(crate) fn made_so_far() -> u64 {
    make::made_so_far()
}

/// mac: [`making`] for hayt-hle (`HAYT_KEYS=menu:`): the frame line's
/// "being made" count, one atomic load.
#[cfg(windows)]
pub fn waiting() -> u64 {
    making()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics and by `shader
/// translated` lines.
#[cfg(any(windows, target_os = "macos", test))]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "HAYT_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

/// `HAYT_SKIP_PIPELINES=<hash>,...`: a pipeline with any of these shaders
/// gets no host pipeline, so its draws and dispatches are dropped as those of
/// a shader that does not translate are. Read once; in every build (it was a
/// diagnostics switch), to leave the title's costly passes out of a normal
/// run. Unset, the list is empty and [`skipped_shader`] returns at its first
/// line: once per pipeline the title creates, nothing per draw.
#[cfg(any(windows, target_os = "macos"))]
fn skip_hashes() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        let value = std::env::var("HAYT_SKIP_PIPELINES").unwrap_or_default();
        let hashes = parse_skip_hashes(&value);
        if let Some(line) = skip_line(&value, hashes.len()) {
            tracing::info!("{line}");
        }
        hashes
    })
}

/// The line logged once when `HAYT_SKIP_PIPELINES` is set to `value` and
/// `hashes` of its entries are shader hashes; none when it is unset or empty.
#[cfg(any(windows, target_os = "macos", test))]
fn skip_line(value: &str, hashes: usize) -> Option<String> {
    (!value.trim().is_empty()).then(|| {
        format!(
            "HAYT_SKIP_PIPELINES: pipelines with any of {hashes} shader hashes get no host pipeline; \
             their draws and dispatches are dropped"
        )
    })
}

/// Reads `HAYT_SKIP_PIPELINES` now (the host device is ready), so that its
/// line is logged at start and not with the title's first pipeline.
#[cfg(any(windows, target_os = "macos"))]
pub(crate) fn note_skips() {
    let _ = skip_hashes();
}

#[cfg(windows)]
fn skipped_shader<'a>(shaders: &'a [Arc<Shader>], hashes: &[String]) -> Option<&'a str> {
    if hashes.is_empty() {
        return None;
    }
    shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

/// Whether one of `this`'s shaders has a logged hash starting with one of `prefixes` (`HAYT_DRAIN_BEFORE`).
#[cfg(windows)]
pub(crate) fn has_shader(this: This, prefixes: &[String]) -> bool {
    !this.is_null()
        && pipeline(this)
            .shaders
            .iter()
            .any(|shader| prefixes.iter().any(|p| shader.hash.starts_with(p.as_str())))
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && pipeline(this).host.skipped_shader.is_some()
}

/// The shaders of `this`, as host pipelines are named (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn shaders_of(this: This) -> String {
    if this.is_null() {
        return "no pipeline".into();
    }
    format!("{:?}", pipeline(this).shaders)
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        p.host
            .skipped_shader
            .as_deref()
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_why(why: String) {
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops
        .get_or_insert_with(HashMap::new)
        .entry(why)
        .or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    // SAFETY: the title passes `size` bytes of shader code.
    code_of(code).map(|bytes| shader(stage, unsafe { &*bytes }))
}

/// The bytes a stage's bytecode names, if any.
fn code_of(code: &Bytecode) -> Option<*const [u8]> {
    (!code.code.is_null() && code.size != 0)
        .then(|| std::ptr::slice_from_raw_parts(code.code, code.size))
}

/// `code`: the title's bytecode pointers (by which a pipeline of the
/// acceleration-structure builder is known, [`builder`]).
fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    code: &[*const u8],
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let builder = !code.is_empty() && builder::created_by_builder(code);
    #[cfg(not(windows))]
    let _ = code;
    // Mac (`HAYT_BVH_BUILDER=1`): a builder compute pipeline runs from
    // forms of its own (`builder::forms`); otherwise from the shared shaders.
    #[cfg(windows)]
    let forms = (builder && graphics.is_none())
        .then(|| builder::forms(&shaders, code))
        .flatten();
    #[cfg(windows)]
    let (host, threads) = match forms {
        Some(f) => (f.plain, Some(f.threads)),
        None => (
            Arc::new(make::Pending::new(shaders.clone(), graphics, skip_hashes())),
            None,
        ),
    };
    // mac (`HAYT_METAL_RT=only`): the builder's pipelines are never dispatched (its
    // functions are not called), so none is made ahead of a use that never comes.
    #[cfg(windows)]
    if !(builder && crate::mac_switches::metal_rt_only()) {
        make::early(&host);
    }
    #[cfg(windows)]
    if builder {
        builder::note(&host, threads.is_some());
        if let Some(t) = &threads {
            builder::note_threads(t);
        }
    }
    #[cfg(windows)]
    let ambient = crate::ambient::role(shaders.iter().map(|s| s.hash.as_str()));
    // Never a program the stand-in works after (it would not run).
    #[cfg(windows)]
    let ray_pass = if ambient == 0 {
        crate::ray_skip::kind(shaders.iter().map(|s| s.hash.as_str()))
    } else {
        0
    };
    #[cfg(windows)]
    let alpha_light = crate::alpha_light::follows(shaders.iter().map(|s| s.hash.as_str()));
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        #[cfg(windows)]
        builder,
        #[cfg(windows)]
        threads,
        #[cfg(windows)]
        ambient,
        #[cfg(windows)]
        ray_pass,
        #[cfg(windows)]
        alpha_light,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        &[],
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        #[cfg(windows)]
        None,
        &[desc.stage.code],
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes a whole stream.
    let stream = unsafe { std::slice::from_raw_parts(desc.stream, desc.size) };
    #[allow(unused_variables)]
    let (shaders, graphics) = read_stream(stream, copy);
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        &[],
        iid,
        out,
    )
}

#[cfg(any(windows, target_os = "macos"))]
type Graphics = host::GraphicsState;
#[cfg(not(any(windows, target_os = "macos")))]
type Graphics = ();

/// A stream's shaders (each made by `shader` from its stage and bytecode)
/// and graphics state. Its pointers (shader code, input elements) must be
/// valid: the title's own, or the pre-build's.
fn read_stream(
    stream: &[u8],
    shader: impl Fn(&'static str, &Bytecode) -> Option<Arc<Shader>>,
) -> (Vec<Arc<Shader>>, Graphics) {
    let mut shaders = Vec::new();
    #[allow(unused_mut, clippy::let_unit_value)]
    let mut graphics = Graphics::default();
    let mut at = 0;
    while at + 8 <= stream.len() {
        let kind = u32::from_le_bytes(stream[at..at + 4].try_into().expect("4 bytes"));
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if at + size > stream.len() {
            break;
        }
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8, which the
            // slice does not promise to be aligned.
            let code = unsafe { stream.as_ptr().add(at + 8).cast::<Bytecode>().read_unaligned() };
            shaders.extend(shader(stage, &code));
        }
        #[cfg(any(windows, target_os = "macos"))]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, stream.as_ptr().add(at))
        };
        at += size;
    }
    // mac (`HAYT_NO_DEPTH_WRITE`, off by default): listed pixel shaders'
    // pipelines get no depth write.
    #[cfg(any(windows, target_os = "macos"))]
    no_depth_write::apply(&shaders, &mut graphics);
    // Scale constant depth bias for emulated 16-bit depth with stencil.
    #[cfg(any(windows, target_os = "macos"))]
    depth16_bias::apply(&mut graphics);
    (shaders, graphics)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(windows)]
mod builder;
#[cfg(any(windows, target_os = "macos"))]
mod depth16_bias;
#[cfg(target_os = "macos")]
pub(crate) mod d3d12_types;
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod host;
#[cfg(any(windows, target_os = "macos", test))]
pub(crate) mod layout;
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod metal;
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod library;
#[cfg(any(windows, target_os = "macos"))]
pub mod recipe;
#[cfg(any(windows, target_os = "macos", test))]
mod mesh_limit;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
mod lines;
#[cfg(windows)]
mod make;

/// What identifies a title pipeline across runs: its shader containers
/// and graphics state.
#[cfg(any(windows, target_os = "macos"))]
pub(crate) fn pipeline_key(shaders: &[Arc<Shader>], graphics: Option<&host::GraphicsState>) -> String {
    let mut key = blake3::Hasher::new();
    for s in shaders {
        key.update(s.stage.as_bytes());
        key.update(s.hash.as_bytes());
    }
    key.update(graphics.map(|g| g.describe()).unwrap_or_default().as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// Uses skipped since the last call because their pipeline was still being made when the frame's wait budget
/// ran out (`HAYT_LIVE_BUDGET`; for the Metal frame summary).
#[cfg(windows)]
pub(crate) fn take_pending_skips() -> u64 {
    make::take_pending_skips()
}
#[cfg(any(windows, target_os = "macos"))]
pub(crate) mod no_depth_write;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
mod once;
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
mod screen;
#[cfg(all(test, windows, feature = "diagnostics"))]
mod placed_uav_tests;

#[cfg(any(windows, target_os = "macos"))]
static PREBUILD_MODE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Enables offline archive-only prebuild mode for this process (must be called
/// before the Metal bridge initializes).
#[cfg(any(windows, target_os = "macos"))]
pub fn enable_prebuild_mode() {
    PREBUILD_MODE.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Whether offline archive-only prebuild mode is active (via
/// [`enable_prebuild_mode`] or `HAYT_PREBUILD=1`).
#[cfg(any(windows, target_os = "macos"))]
pub(crate) fn prebuild_mode() -> bool {
    PREBUILD_MODE.load(std::sync::atomic::Ordering::Relaxed)
        || std::env::var("HAYT_PREBUILD").as_deref() == Ok("1")
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(any(windows, target_os = "macos"))]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    if std::env::var_os("HAYT_SPILL_SHADERS").is_some_and(|v| v != "0") {
        let spill = dir.with_file_name(SPILL_FOLDER);
        if crate::make_dir(&spill).is_ok() {
            tracing::info!(dir = %spill.display(), "shader containers kept on disk until translated");
            if SPILL_DIR.set(spill).is_ok() {
                let _ = std::thread::Builder::new()
                    .name("hayt-spill-list".into())
                    .spawn(|| {
                        let started = std::time::Instant::now();
                        let Some(found) = SPILL_DIR.get().map(|dir| list_spilled(dir)) else {
                            return;
                        };
                        tracing::info!(
                            containers = found.len(),
                            ms = started.elapsed().as_millis() as u64,
                            "shader containers on disk listed"
                        );
                        let _ = SPILLED_BEFORE.set(found);
                    });
            }
        }
    }
    library::use_pipeline_cache(dir);
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
#[cfg(any(windows, target_os = "macos"))]
pub fn save_pipeline_cache() {
    if crate::metal::on()
        && let Some(m) = crate::metal::made()
    {
        let _ = m.flush_archive();
    }
    library::save(true);
}

/// The pre-build: a title pipeline made ahead of a run into the pipeline
/// library (`use_pipeline_cache`), by the code a run makes it with, so the
/// run finds it there under the same name.
#[cfg(any(windows, target_os = "macos"))]
pub struct Prebuild {
    shaders: Vec<Arc<Shader>>,
    graphics: Option<Box<host::GraphicsState>>,
}

// SAFETY: as `make::Pending`: the graphics state's input elements point
// into its own names, and it is only read.
#[cfg(any(windows, target_os = "macos"))]
unsafe impl Send for Prebuild {}

#[cfg(any(windows, target_os = "macos"))]
impl Prebuild {
    /// The pipeline a creation stream describes, as the title passes it to
    /// the device.
    ///
    /// # Safety
    /// The stream's pointers point at live shader code and input elements.
    pub unsafe fn graphics(stream: &[u8]) -> Prebuild {
        // Shaders of their own: a pre-build must not keep every container.
        let own = |stage, code: &Bytecode| {
            // SAFETY: the caller's pointers.
            code_of(code).map(|b| Arc::new(Shader::new(stage, unsafe { &*b })))
        };
        let (shaders, graphics) = read_stream(stream, own);
        Prebuild {
            shaders,
            graphics: Some(Box::new(graphics)),
        }
    }

    /// The pipeline a run wrote down when it used it, its containers from `container` (by full BLAKE3) or from those
    /// runs kept on disk; `None` if one is gone.
    pub fn from_recipe(recipe: &recipe::Recipe, container: impl Fn(&[u8; 32]) -> Option<Vec<u8>>) -> Option<Prebuild> {
        let kept = |hash: &[u8; 32]| {
            let earlier = library::earlier_caches().iter().map(|c| c.join(SPILL_FOLDER));
            let mut dirs = SPILL_DIR.get().cloned().into_iter().chain(earlier);
            dirs.find_map(|dir| crate::read_file(&spill_path(&dir, hash)).ok())
        };
        let (shaders, graphics) = recipe.parts(|hash| container(hash).or_else(|| kept(hash)))?;
        Some(Prebuild { shaders, graphics })
    }

    /// The compute pipeline of a container.
    pub fn compute(container: &[u8]) -> Prebuild {
        Prebuild {
            shaders: vec![Arc::new(Shader::new("compute", container))],
            graphics: None,
        }
    }

    /// Stage-2 Metal IR pre-warming for a standalone vertex, mesh, or pixel
    /// shader container (populates `<cache>/metal/.../ir/*.ir` ahead of play).
    pub fn warm_shader_ir(stage: &'static str, container: &[u8]) -> Result<(), String> {
        let shader = Arc::new(Shader::new(stage, container));
        metal::MetalPipeline::warm_shader_ir(&shader)
    }

    /// What a run lists the pipeline by (its early list).
    pub fn key(&self) -> String {
        pipeline_key(&self.shaders, self.graphics.as_deref())
    }

    /// This mesh pipeline drawing into the first of its six colour targets alone, as the title makes some of them
    /// in play though the pack lists only the one with six, and what a run lists it by: with the pack's cull mode,
    /// or with back faces culled. Metal sets the cull mode while it draws, so both are one Metal pipeline, and the
    /// one given has the second key. `None` for every other pipeline. All Apple families.
    /// Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
    pub fn first_target_only(mut self) -> Option<(Prebuild, [String; 2])> {
        if !self.shaders.iter().any(|s| s.stage == "mesh") || !self.graphics.as_deref_mut()?.keep_first_target() {
            return None;
        }
        let listed = self.key();
        self.graphics.as_deref_mut()?.rasterizer.CullMode.0 = 3;
        let back = self.key();
        Some((self, [listed, back]))
    }

    /// The line a run writes down for it when it uses it ([`recipe`]).
    pub fn recipe(&self) -> String {
        recipe::write(&self.key(), &self.shaders, self.graphics.as_deref())
    }

    /// Its shaders and state as a diagnostics build logs them.
    pub fn describe(&self) -> String {
        let state = self.graphics.as_ref().map(|g| g.describe()).unwrap_or_default();
        format!("{:?}\t{state}", self.shaders)
    }

    /// Makes the host pipeline, or finds it in the library; why not if it
    /// gets none.
    pub fn make(&self) -> Result<(), String> {
        if crate::metal::on() {
            let mut state = metal::MetalPipeline::new_for_prebuild(&self.shaders, self.graphics.as_deref())
                .ok_or_else(|| "Metal pipeline creation failed".to_owned())?;
            if mesh_pull() && state.mesh {
                drop(metal::PullPipeline::new(&self.shaders, self.graphics.as_deref(), &state));
            }
            if let Some(device) = crate::metal::metal() {
                for handle in [&mut state.handle, &mut state.depth] {
                    if *handle != 0 {
                        device.release(std::mem::take(handle));
                    }
                }
            }
            library::note_prebuilt_kind(self.key(), self.graphics.is_none());
            return Ok(());
        }
        #[cfg(not(windows))]
        {
            Err("offline prebuild on macOS requires HAYT_GPU=metal".to_owned())
        }
        #[cfg(windows)]
        {
            let key = self.key();
            library::keep_early_list();
            // Without the run's log lines per shader and pipeline: tens of
            // thousands of them would bury the pre-build's own report.
            let quiet = tracing::Dispatch::none();
            let made = tracing::dispatcher::with_default(&quiet, || {
                host::HostPipeline::new(&self.shaders, self.graphics.as_deref())
            });
            #[cfg(feature = "diagnostics")]
            make::log_built(&key);
            if made.is_some() {
                // shortcut: a pipeline the library refused to store is listed
                // too; a run then makes it at first use.
                library::note_prebuilt(key);
            }
            library::save(false);
            match made {
                Some(_) => Ok(()),
                None => Err(match self.shaders.iter().find(|s| s.translated().is_none()) {
                    Some(s) => format!("{} shader does not translate", s.stage),
                    None => "the host refuses it".into(),
                }),
            }
        }
    }
}

/// Host pipelines made, and loaded from the library, since the start.
#[cfg(any(windows, target_os = "macos"))]
pub fn pipeline_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (library::MADE.load(Relaxed), library::LOADED.load(Relaxed))
}

/// Opens the Metal bridge & active archive shards before checking prebuilt keys.
#[cfg(any(windows, target_os = "macos"))]
pub fn prepare_metal_prebuild() {
    library::prepare_metal_prebuild();
}

/// Whether a pre-build has put the title pipeline `key` in the library
/// (a second pre-build skips it without translating or loading anything).
#[cfg(any(windows, target_os = "macos"))]
pub fn prebuilt(key: &str) -> bool {
    library::prebuilt(key)
}

/// Whether a pre-build has put the compute (`compute == true`) or graphics/mesh
/// (`compute == false`) title pipeline `key` in the active archive/library.
#[cfg(any(windows, target_os = "macos"))]
pub fn prebuilt_for_kind(key: &str, compute: bool) -> bool {
    library::prebuilt_kind(key, compute)
}

/// Whether an earlier run drew or dispatched with the title pipeline `key`.
#[cfg(any(windows, target_os = "macos"))]
pub fn wanted_early(key: &str) -> bool {
    library::wanted_early(key)
}

/// Human-readable summary of Metal compiler & binary archive activity.
#[cfg(any(windows, target_os = "macos"))]
pub fn metal_archive_summary() -> Option<String> {
    crate::metal::made().map(|m| m.archive_summary())
}

/// Number of existing Metal binary archive shards loaded from the cache directory.
#[cfg(any(windows, target_os = "macos"))]
pub fn metal_archive_shards_loaded() -> u64 {
    crate::metal::made().map_or(0, |m| m.archive_stats(false).shards_loaded)
}

/// Canonicalizes a Wine `Z:\...` or POSIX `/...` path for cache stamp hashing.
#[cfg(any(windows, target_os = "macos"))]
pub fn canonical_path_for_hash(raw: &str) -> String {
    library::canonical_path_for_hash(raw)
}

#[cfg(test)]
mod tests {
    #[test]
    fn lighting_gather_selects_only_the_profiled_compute_variants() {
        use super::lighting_gather;
        assert!(lighting_gather("compute", "8bbcbda6008eaa37"));
        assert!(lighting_gather("compute", "776d835da5ffa646"));
        assert!(!lighting_gather("pixel", "8bbcbda6008eaa37"));
        assert!(!lighting_gather("compute", "be6ce5d849d51127"));
        assert!(!lighting_gather("compute", "a53a7977fe762268"));
    }

    #[test]
    fn reflection_cleanup_is_limited_to_profiled_compute_materials() {
        use super::{lighting_gather, reflection_resolve};
        for hash in ["ccb2ef0f61223a15", "2c3c2602cf51d780"] {
            assert!(reflection_resolve("compute", hash));
            assert!(!reflection_resolve("pixel", hash));
            assert!(!lighting_gather("compute", hash));
        }
        assert!(!reflection_resolve("compute", "8bbcbda6008eaa37"));
        assert!(!reflection_resolve("compute", "ccb2ef0f61223a16"));
        assert!(!reflection_resolve("compute", "ccb2ef0f"));
    }

    #[test]
    fn ray_clean_only_selects_requested_traversal_programs() {
        use super::clean_ray_program;
        let probe = "CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed_WithFar_1234";
        let primary = "CS_Primary_GatherVBuffer_WithFar_1234";
        for mode in ["", "0", "probes", "primary", "both", "unknown"] {
            let probes = matches!(mode, "probes" | "both");
            assert_eq!(clean_ray_program(mode, probe), probes);
            assert_eq!(clean_ray_program(mode, "CS_ScreenProbes_TraceRays_BVH_Shared_1234"), probes);
            assert_eq!(clean_ray_program(mode, primary), matches!(mode, "primary" | "both"));
            assert!(!clean_ray_program(mode, "CS_ScreenProbes_TraceRays_Voxels_1234"));
            assert!(!clean_ray_program(mode, "CS_ScreenProbes_TraceRays_Fallback_1234"));
            assert!(!clean_ray_program(mode, "CS_IrradianceCache_GatherVBuffer_1234"));
        }
    }

    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    /// Unset or empty, `HAYT_SKIP_PIPELINES` gives no hashes and no line;
    /// set, one line with the count of hashes taken (0 if none was one).
    #[test]
    fn skip_line_only_when_set() {
        assert!(super::parse_skip_hashes("").is_empty());
        assert_eq!(super::skip_line("", 0), None);
        assert_eq!(super::skip_line("  ", 0), None);
        let value = "0123456789abcdef,0011223344556677,xyz";
        let hashes = super::parse_skip_hashes(value);
        let line = super::skip_line(value, hashes.len()).expect("a line when set");
        assert!(line.starts_with("HAYT_SKIP_PIPELINES: ") && line.contains(" 2 shader hashes "), "{line}");
        let none = super::skip_line("xyz", 0).expect("a line when set");
        assert!(none.contains(" 0 shader hashes "), "{none}");
    }

    use super::*;
    use crate::object::{S_OK, slot};

    /// The slice a title's stream (or a pre-build's) is in need not be
    /// 8-aligned: its bytecode is read as it lies.
    #[test]
    fn a_stream_of_any_alignment_is_read() {
        let mut backing = [0u64; 5];
        // SAFETY: the 40 bytes of `backing`, one off its (aligned) start.
        let stream = unsafe { std::slice::from_raw_parts_mut(backing.as_mut_ptr().cast::<u8>().add(1), 32) };
        stream[..4].copy_from_slice(&1u32.to_le_bytes()); // vertex shader
        stream[8..16].copy_from_slice(&0x1000usize.to_le_bytes());
        stream[16..24].copy_from_slice(&7usize.to_le_bytes());
        assert_ne!(stream.as_ptr() as usize % 8, 0);
        let seen = std::cell::RefCell::new(Vec::new());
        read_stream(stream, |stage, code| {
            seen.borrow_mut().push((stage, code.code as usize, code.size));
            None
        });
        assert_eq!(*seen.borrow(), [("vertex", 0x1000, 7)]);
    }

    /// A spilled container leaves memory, is on disk whole, and one already
    /// there is kept rather than written again.
    #[cfg(windows)]
    #[test]
    fn spilled_containers_round_trip_through_their_file() {
        let dir = tempfile::tempdir().unwrap();
        let bytes: Vec<u8> = (0..5000u32).map(|i| (i * 31) as u8).collect();
        let full = *blake3::hash(&bytes).as_bytes();
        let s = Shader::new("pixel", &bytes);
        spill_to(dir.path(), None, &s, &full);
        assert!(s.container.lock().unwrap().is_empty(), "left memory");
        assert_eq!(s.spilled.get(), Some(&full));
        assert_eq!(crate::read_file(&spill_path(dir.path(), &full)).unwrap(), bytes);
        let again = Shader::new("pixel", &bytes);
        spill_to(dir.path(), None, &again, &full);
        assert!(again.container.lock().unwrap().is_empty() && again.spilled.get() == Some(&full));
        let listed = list_spilled(dir.path());
        assert_eq!(listed.get(&full), Some(&(bytes.len() as u64)));
        let hit = Shader::new("pixel", &bytes);
        spill_to(dir.path(), Some(&listed), &hit, &full);
        assert!(hit.container.lock().unwrap().is_empty() && hit.spilled.get() == Some(&full));
    }

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.lock().unwrap().clone()))
            .collect()
    }

    /// A compute pipeline the acceleration-structure builder creates (its
    /// bytecode in the builder's image) is known as the builder's, and its
    /// dispatches are held back while its host pipeline is not made: here
    /// never, as its bytes are no shader container. Pipelines of other
    /// code are never held back.
    #[cfg(windows)]
    #[test]
    fn builder_dispatches_wait_for_every_builder_pipeline() {
        let _one = builder::test_lock();
        let code = [0xB0u8; 64];
        let create = |code: &[u8]| {
            let desc = ComputeHead {
                root: std::ptr::null(),
                stage: Bytecode {
                    code: code.as_ptr(),
                    size: code.len(),
                },
            };
            let mut p: This = std::ptr::null();
            assert_eq!(
                create_compute(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
                S_OK
            );
            p
        };
        builder::note_title_dll("xboxbvhbuilder.DLL", code.as_ptr() as usize, code.len());
        let p = create(&code);
        let other_code = [0xC0u8; 64];
        let other = create(&other_code);
        builder::note_title_dll("XboxBvhBuilder.dll", 0, 0);
        assert!(
            pipeline(p).builder,
            "its bytecode is in the builder's image"
        );
        assert!(!pipeline(other).builder);
        // Its host pipeline is started at once and refused.
        let refused = (0..500).any(|_| {
            std::thread::sleep(std::time::Duration::from_millis(10));
            make::state(&pipeline(p).host).is_some()
        });
        assert!(refused, "the builder's pipeline was started");
        assert_eq!(make::state(&pipeline(p).host), Some(false));
        assert!(
            held_back(p),
            "one builder pipeline missing: the builder waits"
        );
        assert!(!held_back(other));
        for q in [p, other] {
            slot::<extern "system" fn(This) -> u32>(q, 0x10)(q);
        }
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    #[cfg(windows)]
    #[test]
    fn translation_lets_the_container_go() {
        // Not a container: it does not translate, and goes all the same.
        let s = Shader::new("compute", &[1, 2, 3]);
        assert!(s.translated().is_none());
        assert!(s.container.lock().unwrap().is_empty());
        assert_eq!(s.size, 3);
    }

    #[cfg(any(windows, target_os = "macos"))]
    #[test]
    fn lean_dxil_releases_and_reloads_from_cache() {
        let dir = std::env::temp_dir().join(format!("hayt-lean-dxil-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("shader.bin");
        let payload = b"DXBC-test-payload-1234".to_vec();
        // Minimal valid VSH2 entry: magic + stage(0) + dxil_len + dxil.
        let mut entry = b"VSH2".to_vec();
        entry.extend(0u32.to_le_bytes());
        entry.extend((payload.len() as u32).to_le_bytes());
        entry.extend(&payload);
        std::fs::write(&path, &entry).unwrap();

        let make_shader = || {
            let s = Arc::new(Shader::new("pixel", b"raw"));
            let host = hayt_shader::emit::HostShader {
                stage: hayt_shader::HwStage::Ps,
                dxil: Vec::new(),
                user_data: Vec::new(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                root_srv_bytes: Vec::new(),
                memory: false,
                memory_writes: false,
                view_addresses: false,
                heap: false,
                heap_writes: false,
                view_marks: false,
                host_reads: std::sync::Arc::default(),
            };
            let _ = s.translated.set(Some(Translated {
                host,
                used: Vec::new(),
                format: false,
            }));
            let _ = s.lean_cache_path.set(path.clone());
            *s.lean_dxil.lock().unwrap() = Some(payload.clone());
            s
        };

        // Direct drop clears in-memory buffer and reloads identical bytes from cache.
        let direct = make_shader();
        assert_eq!(direct.dxil().as_deref(), Some(payload.as_slice()));
        direct.drop_dxil_now();
        assert!(direct.lean_dxil.lock().unwrap().is_none());
        assert_eq!(direct.dxil().as_deref(), Some(payload.as_slice()));

        // Bounded LRU keeps the newest LEAN_DXIL_CAP shaders and evicts the oldest.
        let shaders: Vec<Arc<Shader>> = (0..=LEAN_DXIL_CAP).map(|_| make_shader()).collect();
        for s in &shaders {
            Shader::release_dxil(s);
        }
        assert!(shaders[0].lean_dxil.lock().unwrap().is_none());
        assert_eq!(shaders[0].dxil().as_deref(), Some(payload.as_slice()));
        for s in &shaders[1..] {
            assert!(s.lean_dxil.lock().unwrap().is_some());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The stream layout the title builds: root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }

    /// The pre-build reads a stream as the title's creation does: the same
    /// shaders and state, so the same key and the same host pipeline name.
    #[cfg(windows)]
    #[test]
    fn a_prebuild_is_the_pipeline_the_title_creates() {
        let (vs, ps) = ([7u8; 9], [5u8; 6]);
        let name = c"TEXCOORD";
        // One input element: name, index 2, format 16, slot 1, offset 8.
        let mut element = [0u8; 32];
        element[..8].copy_from_slice(&(name.as_ptr() as u64).to_le_bytes());
        for (i, w) in [2u32, 16, 1, 8, 0, 0].iter().enumerate() {
            element[8 + 4 * i..12 + 4 * i].copy_from_slice(&w.to_le_bytes());
        }
        let mut stream = vec![0u8; 0x2b0];
        let put = |s: &mut Vec<u8>, at: usize, v: u64| {
            s[at..at + 8].copy_from_slice(&v.to_le_bytes())
        };
        let kinds = [(0x10, 1), (0x28, 2), (0x40, 3), (0x58, 4), (0x70, 5), (0x88, 8)];
        for (at, kind) in kinds.into_iter().chain([(0x210, 21), (0x250, 17)]) {
            put(&mut stream, at, kind);
        }
        put(&mut stream, 0x18, vs.as_ptr() as u64);
        put(&mut stream, 0x20, vs.len() as u64);
        put(&mut stream, 0x30, ps.as_ptr() as u64);
        put(&mut stream, 0x38, ps.len() as u64);
        put(&mut stream, 0x8c, 1 << 32); // independent blend
        put(&mut stream, 0x1d8, 9 | 0xffff_ffff << 32);
        put(&mut stream, 0x1e0, 10 | 3 << 32); // solid fill
        put(&mut stream, 0x254, 1);
        put(&mut stream, 0x260, 12);
        put(&mut stream, 0x268, element.as_ptr() as u64);
        put(&mut stream, 0x270, 1);
        put(&mut stream, 0x278, 14 | 4 << 32);
        put(&mut stream, 0x280, 15 | 87 << 32);
        put(&mut stream, 0x2a0, 1 << 32);
        put(&mut stream, 0x2a8, 16 | 40 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        assert_eq!(create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p), S_OK);
        // SAFETY: the stream points at live code and elements.
        let pre = unsafe { Prebuild::graphics(&stream) };
        let title = pipeline(p);
        assert_eq!(pre.key(), title.host.key);
        let state = title.host.graphics.as_deref().unwrap().describe();
        assert!(state.contains(r#"\"TEXCOORD\" 2 16 1 8 0 0"#), "{state}");
        assert_eq!(pre.describe(), format!("{:?}\t{state}", title.shaders));
        // Another state is another pipeline.
        put(&mut stream, 0x1e0, 10 | 2 << 32);
        // SAFETY: as above.
        assert_ne!(unsafe { Prebuild::graphics(&stream) }.key(), title.host.key);
    }
}

#[cfg(all(test, windows))]
mod depth_bounds_test;
#[cfg(all(test, windows))]
mod thread_dispatch_tests;

#[cfg(all(test, windows))]
mod format_tests {
    /// Buffer accesses with a format mark the code; plain dword loads and
    /// image reads do not.
    #[test]
    fn format_accesses_are_found_in_console_code() {
        let code = |words: &[u32]| words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let end = 0xBF81_0000;
        // buffer_load_format_x v4, v0, s[8:11], 0 idxen
        assert!(super::reads_formats(&code(&[0xE000_2000, 0x8002_0400, end])));
        // buffer_load_dword v4, v0, s[8:11], 0 idxen
        assert!(!super::reads_formats(&code(&[0xE030_2000, 0x8002_0400, end])));
        assert!(!super::reads_formats(&code(&[end])));
    }
}

/// Puts what a native offline pass has made so far on disk while it goes on.
#[cfg(any(windows, target_os = "macos"))]
pub fn checkpoint_metal_prebuild() {
    library::checkpoint_metal_prebuild(|| {
        // `saved` and the write failures of [`finish_metal_prebuild`].
        crate::metal::made().is_some_and(|device| matches!(device.flush_archive(), [_, _, 0, 1]))
    });
}

/// The pipelines earlier runs drew with, as they wrote them down ([`Prebuild::from_recipe`]).
#[cfg(any(windows, target_os = "macos"))]
pub fn used_recipes() -> Vec<recipe::Recipe> {
    library::used_recipes()
}

/// The keys of the pipelines earlier runs drew with.
#[cfg(any(windows, target_os = "macos"))]
pub fn used_keys() -> Vec<String> {
    library::used_keys()
}

/// Keeps the pipelines earlier runs drew with in `cache` too, which every build of Hayt reads.
#[cfg(any(windows, target_os = "macos"))]
pub fn share_used(cache: &std::path::Path) {
    library::share_used(cache);
}

/// Caches other builds of Hayt left on this Mac, most recently used first.
#[cfg(any(windows, target_os = "macos"))]
pub fn earlier_caches() -> &'static [std::path::PathBuf] {
    library::earlier_caches()
}

/// Finish a native offline pass without creating a device on other backends.
#[cfg(any(windows, target_os = "macos"))]
pub fn finish_metal_prebuild() -> Option<[u64; 4]> {
    crate::metal::made().map(|device| device.flush_archive())
}
