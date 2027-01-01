//! `hayt-native`: native ARM64 macOS host for x86-64 Windows programs.
//!
//! Runs translated x86-64 PE images through `hayt-recomp` + `hayt-rt` +
//! `hayt-native-loader` and calls Hayt's Metal bridge (`arm64-unix/hayt_metal.dylib`,
//! ABI 42) directly in the same process — zero Wine, zero Mast.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};

#[cfg(any(target_os = "macos", test))]
mod audio_endpoint;
#[cfg(any(target_os = "macos", test))]
mod compile;
#[cfg(target_os = "macos")]
mod cpp_runtime_ext;
#[cfg(target_os = "macos")]
mod crt;
#[cfg(target_os = "macos")]
mod crt_runtime;
#[cfg(target_os = "macos")]
mod crt_stdio;
#[cfg(target_os = "macos")]
mod crt_time;
#[cfg(target_os = "macos")]
mod dll_loader;
#[cfg(target_os = "macos")]
mod final_18;
#[cfg(target_os = "macos")]
mod final_real;
#[cfg(target_os = "macos")]
mod group6_base;
#[cfg(target_os = "macos")]
mod group6_audio_misc;
#[cfg(target_os = "macos")]
mod libhttpclient;
#[cfg(target_os = "macos")]
mod msvcp_base;
#[cfg(target_os = "macos")]
mod msvc_dll_deps;
#[cfg(target_os = "macos")]
mod win64_eh;
#[cfg(target_os = "macos")]
mod vcruntime;
#[cfg(target_os = "macos")]
mod win32_core;
#[cfg(target_os = "macos")]
mod win32_core_ext;
#[cfg(target_os = "macos")]
mod win32_window;
#[cfg(target_os = "macos")]
mod window;
#[cfg(target_os = "macos")]
mod ws2_32;
#[cfg(target_os = "macos")]
mod xmem;

#[derive(Parser)]
#[command(name = "hayt-native", about = "Native ARM64 macOS host (no Wine, no Mast)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Load arm64-unix/hayt_metal.dylib in-process and verify ABI 42 calls.
    BridgeCheck,
    /// Translate and run an x86-64 PE32+ image natively on ARM64.
    Run {
        /// Path to the x86-64 PE32+ executable or DLL.
        pe: PathBuf,
        /// Optional export name to call instead of the PE entry point.
        #[arg(long)]
        export: Option<String>,
        /// Optional arguments (u64) passed to the export.
        #[arg(long)]
        arg: Vec<u64>,
        /// Optional directory of side-by-side DLLs to lift and link in-process.
        #[arg(long)]
        dll_dir: Option<PathBuf>,
        /// Working directory for translated C units and compiled dylib.
        #[arg(long)]
        work_dir: Option<PathBuf>,
        /// Optional file path to write the run log (in addition to stderr errors).
        #[arg(long)]
        log: Option<PathBuf>,
        /// Optional file to read raw bytes from? No: print return value as decimal/hex.
        #[arg(long)]
        quiet: bool,
    },
    /// Run Proof B1: offscreen clear+download on Metal through hayt_gpu::metal.
    ProofB,
    /// Run Proof B draw: translated VS+PS triangle into 64x64, verify inside+outside pixels, save PPM.
    ProofBDraw {
        /// Output path for the rendered 64x64 PPM image.
        #[arg(long, default_value = "proof-b-draw.ppm")]
        out: PathBuf,
    },
    /// Run Proof B2: translated RDNA2 compute shader (v_fma_f32) through hayt-shader + hayt-gpu on Metal.
    ProofB2,
    /// List every PE import (and delay import) that hayt-native does not provide yet.
    CheckImports {
        /// Path to an x86-64 PE32+ executable or DLL.
        pe: PathBuf,
        /// Optional directory of side-by-side DLLs to resolve exports from (read-only).
        #[arg(long)]
        dll_dir: Option<PathBuf>,
    },
    /// Lift an x86-64 DLL with hayt-recomp into an external output directory.
    LiftDll {
        /// Path to the x86-64 DLL (read-only).
        dll: PathBuf,
        /// Output directory outside the repo for generated C and guest.dylib.
        #[arg(long)]
        out: PathBuf,
    },
}

#[cfg(target_os = "macos")]
extern "C" fn crash_signal_handler(sig: i32) {
    unsafe extern "C" {
        fn backtrace(array: *mut *mut std::ffi::c_void, size: i32) -> i32;
        fn backtrace_symbols_fd(
            array: *const *mut std::ffi::c_void,
            size: i32,
            fd: i32,
        );
        fn _exit(status: i32) -> !;
    }
    eprintln!("hayt-native: FATAL SIGNAL {sig}");
    let mut frames = [std::ptr::null_mut::<std::ffi::c_void>(); 32];
    // SAFETY: async-signal-safe frame capture and fd write to stderr.
    unsafe {
        let n = backtrace(frames.as_mut_ptr(), frames.len() as i32);
        backtrace_symbols_fd(frames.as_ptr(), n, 2);
        _exit(128 + sig);
    }
}

#[cfg(target_os = "macos")]
fn install_crash_handler() {
    unsafe extern "C" {
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    }
    // SAFETY: installs crash reporting for SIGBUS (10) and SIGSEGV (11).
    unsafe {
        signal(10, crash_signal_handler);
        signal(11, crash_signal_handler);
    }
}

fn main() -> Result<()> {
    #[cfg(target_os = "macos")]
    install_crash_handler();
    let cli = Cli::parse();
    let log_file = match &cli.cmd {
        Cmd::Run { log: Some(path), .. } => {
            let f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .with_context(|| format!("opening log file {}", path.display()))?;
            Some(std::sync::Mutex::new(f))
        }
        _ => None,
    };
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    if let Some(file) = log_file {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_ansi(false)
            .with_writer(file)
            .try_init();
    } else {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(
                tracing_subscriber::EnvFilter::try_from_default_env()
                    .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
            )
            .with_writer(std::io::stderr)
            .try_init();
    }
    match cli.cmd {
        Cmd::BridgeCheck => cmd_bridge_check(),
        Cmd::Run {
            pe,
            export,
            arg,
            dll_dir,
            work_dir,
            log: _,
            quiet,
        } => {
            let run = move || {
                cmd_run(
                    &pe,
                    export.as_deref(),
                    &arg,
                    dll_dir.as_deref(),
                    work_dir.as_deref(),
                    quiet,
                )
            };
            // AppKit needs the main thread, so the title runs on its own.
            #[cfg(target_os = "macos")]
            {
                window::app_init();
                std::thread::Builder::new()
                    .name("title".to_owned())
                    .stack_size(16 << 20)
                    .spawn(move || {
                        let code = match run() {
                            Ok(()) => 0,
                            Err(e) => {
                                eprintln!("Error: {e:?}");
                                1
                            }
                        };
                        std::process::exit(code);
                    })
                    .context("starting the title's thread")?;
                window::run();
                Ok(())
            }
            #[cfg(not(target_os = "macos"))]
            run()
        }
        Cmd::ProofB => cmd_proof_b(),
        Cmd::ProofBDraw { out } => cmd_proof_b_draw(&out),
        Cmd::ProofB2 => cmd_proof_b2(),
        Cmd::CheckImports { pe, dll_dir } => cmd_check_imports(&pe, dll_dir.as_deref()),
        Cmd::LiftDll { dll, out } => cmd_lift_dll(&dll, &out),
    }
}

#[cfg(target_os = "macos")]
fn cmd_bridge_check() -> Result<()> {
    use hayt_metal_bridge::bridge::{ABI, Bridge, Call, HostMemoryArgs};

    let bridge = Bridge::load().map_err(|e| anyhow::anyhow!("{e}"))?;
    hayt_metal_bridge::bridge::register_active(bridge);

    let mut reported_abi = 0u64;
    // SAFETY: `Call::Nop` writes `ABI` into `u64*` on ABI 42+.
    let st = unsafe { bridge.call(Call::Nop, &mut reported_abi) };
    if st != 0 || reported_abi != ABI {
        bail!("bridge Call::Nop failed: status={st}, abi={reported_abi} (expected {ABI})");
    }

    let mut mem = HostMemoryArgs::default();
    // SAFETY: `HostMemoryArgs` matches entry 29 (`host_memory`).
    let mem_st = unsafe { bridge.call(Call::HostMemory, &mut mem) };
    if mem_st != 0 || mem.ok == 0 {
        bail!("bridge Call::HostMemory failed: status={mem_st}, ok={}", mem.ok);
    }

    println!(
        "hayt-native bridge-check: OK (in-process, no Wine, no Mast)\n  abi: {reported_abi}\n  host_memory_total: {} bytes ({:.1} GiB)\n  memory_pressure_level: {}",
        mem.total,
        mem.total as f64 / (1024.0 * 1024.0 * 1024.0),
        mem.level
    );
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn cmd_bridge_check() -> Result<()> {
    bail!("hayt-native bridge-check is macOS ARM64 only")
}

/// The fallback for every call the runtime cannot resolve: a COM method of ours, title code the ahead-of-time pass
/// missed, or a missing Windows or console import. The last is a hard stop.
/// Never silently stubs: always prints the exact name and exits non-zero.
fn missing_import_trap(cpu: *mut hayt_rt::Cpu, target: u64) {
    if let Some(handled) = try_com_dispatch(cpu, target) {
        let _ = handled;
        return;
    }
    // Title code the ahead-of-time pass missed: translated here. What the translator does not know still stops.
    #[cfg(target_arch = "aarch64")]
    // SAFETY: called from the fallback with what the runtime gave it.
    if let Some(done) = unsafe { hayt_rt::run_missed(cpu, target) } {
        if let Err(why) = done {
            eprintln!("hayt-native: STOPPED in title code that was not translated ahead of time ({target:#x}): {why}");
            std::process::exit(97);
        }
        return;
    }
    let name = hayt_rt::current_import().unwrap_or_else(|| format!("<unresolved@{target:#x}>"));
    eprintln!("hayt-native: MISSING IMPORT: {name} (target={target:#x})");
    std::process::exit(97);
}

#[cfg(target_os = "macos")]
fn com_table() -> &'static std::sync::Mutex<std::collections::HashSet<u64>> {
    static TABLE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<u64>>> =
        std::sync::OnceLock::new();
    TABLE.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
}

#[cfg(target_os = "macos")]
pub(crate) fn register_com_object(obj: *const std::ffi::c_void, slots: usize) {
    // Kernel-checked reads: `try_com_dispatch` also offers pointers it only guessed to be objects, and what they
    // point at can be freed by another thread between a check and a plain read.
    #[cfg(target_os = "macos")]
    {
        let Some(vtbl) = safe_read_u64(obj as u64).filter(|&v| v != 0) else {
            return;
        };
        let mut t = com_table().lock().unwrap_or_else(|e| e.into_inner());
        for i in 0..slots {
            match safe_read_u64(vtbl.wrapping_add((i * 8) as u64)) {
                Some(0) => {}
                Some(f) => {
                    t.insert(f);
                }
                None => break,
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (obj, slots);
}

/// Calls a registered `hayt-gpu` COM method using the Win64 -> AAPCS64 integer/pointer mapping.
#[cfg(target_os = "macos")]
static CLEAR_DSV_FN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(target_os = "macos")]
fn safe_read_u64(addr: u64) -> Option<u64> {
    if addr == 0 || (addr & 7) != 0 || addr < 0x1_0000 {
        return None;
    }
    let mut val = 0u64;
    let mut read = 0usize;
    // SAFETY: kernel-checked copy via `mach_vm_read_overwrite`; unreadable pages return 0.
    let ok = unsafe {
        hayt_platform::win32::ReadProcessMemory(
            hayt_platform::win32::GetCurrentProcess(),
            addr as *const std::ffi::c_void,
            (&raw mut val).cast(),
            8,
            &mut read,
        )
    };
    (ok != 0 && read == 8).then_some(val)
}

#[cfg(target_os = "macos")]
fn try_com_dispatch(cpu: *mut hayt_rt::Cpu, target: u64) -> Option<()> {
    let known = com_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&target);
    if !known {
        return None;
    }
    // SAFETY: `cpu` is the live lifted thread state supplied by `hayt-rt`.
    let c = unsafe { &mut *cpu };
    let rsp = c.r[hayt_rt::reg::RSP] as *const u64;
    let stack = |off_words: usize| -> u64 {
        // SAFETY: Win64 shadow space is at [rsp+0x08..0x28); stack args start at [rsp+0x28].
        unsafe { *rsp.add(off_words) }
    };
    let a0 = c.r[hayt_rt::reg::RCX];
    let a1 = c.r[hayt_rt::reg::RDX];
    let a2 = c.r[hayt_rt::reg::R8];
    let a3 = c.r[hayt_rt::reg::R9];
    let a4 = stack(5); // [rsp + 0x28]
    let a5 = stack(6); // [rsp + 0x30]
    let a6 = stack(7); // [rsp + 0x38]
    let a7 = stack(8); // [rsp + 0x40]

    // `ClearDepthStencilView` (list slot 51) passes `depth: f32` in XMM3 on Win64 -> s0 on AAPCS64.
    if target == CLEAR_DSV_FN.load(std::sync::atomic::Ordering::Relaxed) && target != 0 {
        type ClearDsvFn = unsafe extern "C" fn(u64, u64, u32, f32, u8, u32, u64);
        // SAFETY: verified `clear_dsv` vtable entry.
        let f: ClearDsvFn = unsafe { std::mem::transmute(target as usize) };
        let depth = f32::from_le_bytes([c.x[3][0], c.x[3][1], c.x[3][2], c.x[3][3]]);
        unsafe { f(a0, a1, a2 as u32, depth, a4 as u8, a5 as u32, a6) };
        c.r[hayt_rt::reg::RAX] = 0;
        c.r[hayt_rt::reg::RSP] = c.r[hayt_rt::reg::RSP].wrapping_add(8);
        return Some(());
    }

    type ComFn = unsafe extern "C" fn(u64, u64, u64, u64, u64, u64, u64, u64) -> u64;
    // SAFETY: `target` is a verified native `extern "system"` fn pointer from a `hayt-gpu` vtable.
    let f: ComFn = unsafe { std::mem::transmute(target as usize) };
    // SAFETY: forwarded straight into `hayt-gpu`'s own COM implementation.
    let ret = unsafe { f(a0, a1, a2, a3, a4, a5, a6, a7) };
    c.r[hayt_rt::reg::RAX] = ret;
    // Pop the guest return address pushed by the caller's `call` (matching `rt_host.c`).
    c.r[hayt_rt::reg::RSP] = c.r[hayt_rt::reg::RSP].wrapping_add(8);

    // Register vtables of any newly returned child COM object written through an `out` pointer.
    for out_cand in [a3, a2, a4, a5, a6, a7] {
        if ret != 0 {
            break;
        }
        let Some(maybe_obj) = safe_read_u64(out_cand) else { continue };
        let Some(maybe_vtbl) = safe_read_u64(maybe_obj) else { continue };
        let Some(first_fn) = safe_read_u64(maybe_vtbl) else { continue };
        if first_fn <= 0x1_0000 {
            continue;
        }
        let mut n = 0usize;
        while n < 160 {
            match safe_read_u64(maybe_vtbl.wrapping_add((n * 8) as u64)) {
                Some(p) if p != 0 => n += 1,
                _ => break,
            }
        }
        if n >= 3 {
            register_com_object(maybe_obj as *const std::ffi::c_void, n);
            if n >= 128 {
                if let Some(p51) = safe_read_u64(maybe_vtbl.wrapping_add(51 * 8))
                    && p51 != 0
                {
                    CLEAR_DSV_FN.store(p51, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
    }
    Some(())
}

#[cfg(not(target_os = "macos"))]
fn try_com_dispatch(_cpu: *mut hayt_rt::Cpu, _target: u64) -> Option<()> {
    None
}

#[cfg(target_os = "macos")]
unsafe extern "C" fn d3d12_xbox_create_device(
    adapter: *const std::ffi::c_void,
    parameters: *const u32,
    iid: *const hayt_gpu::object::Iid,
    out: *mut *const hayt_gpu::object::Object,
) -> hayt_gpu::object::HRESULT {
    hayt_gpu::register_runtime_hooks();
    let hr = hayt_gpu::device::create(adapter, parameters, iid, out);
    if hr == 0 && !out.is_null() {
        // SAFETY: `device::create` returned `S_OK` and wrote a valid `DEVICE` pointer.
        let dev = unsafe { *out };
        register_com_object(dev.cast(), 160);
    }
    hr
}

extern "C" fn win32_sleep(ms: u32) {
    std::thread::sleep(std::time::Duration::from_millis(u64::from(ms)));
}

extern "C" fn win32_exit_process(code: u32) -> ! {
    std::process::exit(code as i32);
}

#[cfg(target_os = "macos")]
fn compile_recompiled_unit(work: &Path, c_files: &[PathBuf]) -> Result<PathBuf> {
    let dylib = work.join("guest.dylib");
    dll_loader::compile(work, c_files, &dylib, &[], &[])
        .context("compiling translated guest.dylib")?;
    Ok(dylib)
}

#[cfg(target_os = "macos")]
fn native_imports() -> Vec<hayt_rt::Import> {
    let mut imports = vec![
        hayt_rt::Import {
            name: "Sleep",
            binding: hayt_rt::Binding::Typed(win32_sleep as *const std::ffi::c_void, "i>v"),
        },
        hayt_rt::Import {
            name: "ExitProcess",
            binding: hayt_rt::Binding::Typed(win32_exit_process as *const std::ffi::c_void, "i>v"),
        },
        hayt_rt::Import {
            name: "D3D12XboxCreateDevice",
            binding: hayt_rt::Binding::Typed(
                d3d12_xbox_create_device as *const std::ffi::c_void,
                "iiii>w",
            ),
        },
        hayt_rt::Import {
            name: "D3D12SerializeVersionedRootSignature",
            binding: hayt_rt::Binding::Typed(
                hayt_gpu::root::serialize_versioned as *const std::ffi::c_void,
                "iii>w",
            ),
        },
        hayt_rt::Import {
            name: "CreateEventW",
            binding: hayt_rt::Binding::Typed(
                hayt_platform::win32::CreateEventW as *const std::ffi::c_void,
                "iiii>i",
            ),
        },
        hayt_rt::Import {
            name: "QueryPerformanceFrequency",
            binding: hayt_rt::Binding::Typed(
                hayt_platform::win32::QueryPerformanceFrequency as *const std::ffi::c_void,
                "i>w",
            ),
        },
        hayt_rt::Import {
            name: "QueryPerformanceCounter",
            binding: hayt_rt::Binding::Typed(
                hayt_platform::win32::QueryPerformanceCounter as *const std::ffi::c_void,
                "i>w",
            ),
        },
        hayt_rt::Import {
            name: "VirtualAlloc",
            binding: hayt_rt::Binding::Typed(
                hayt_platform::win32::VirtualAlloc as *const std::ffi::c_void,
                "iiii>i",
            ),
        },
        hayt_rt::Import {
            name: "VirtualFree",
            binding: hayt_rt::Binding::Typed(
                hayt_platform::win32::VirtualFree as *const std::ffi::c_void,
                "iii>w",
            ),
        },
        hayt_rt::Import {
            name: "VirtualProtect",
            binding: hayt_rt::Binding::Typed(
                hayt_platform::win32::VirtualProtect as *const std::ffi::c_void,
                "iiii>w",
            ),
        },
        hayt_rt::Import {
            name: "VirtualQuery",
            binding: hayt_rt::Binding::Typed(
                hayt_platform::win32::VirtualQuery as *const std::ffi::c_void,
                "iii>i",
            ),
        },
        hayt_rt::Import {
            name: "GetCurrentProcessId",
            binding: hayt_rt::Binding::Typed(
                hayt_platform::win32::GetCurrentProcessId as *const std::ffi::c_void,
                ">w",
            ),
        },
        hayt_rt::Import {
            name: "GetCurrentThread",
            binding: hayt_rt::Binding::Typed(
                hayt_platform::win32::GetCurrentThread as *const std::ffi::c_void,
                ">i",
            ),
        },
        hayt_rt::Import {
            name: "WaitOnAddress",
            binding: hayt_rt::Binding::Typed(
                hayt_platform::win32::WaitOnAddress as *const std::ffi::c_void,
                "iiii>w",
            ),
        },
        hayt_rt::Import {
            name: "WakeByAddressSingle",
            binding: hayt_rt::Binding::Typed(
                hayt_platform::win32::WakeByAddressSingle as *const std::ffi::c_void,
                "i>v",
            ),
        },
    ];
    imports.extend(crt::imports());
    imports.extend(crt_time::imports());
    imports.extend(crt_stdio::imports());
    imports.extend(crt_runtime::imports());
    imports.extend(vcruntime::imports());
    imports.extend(msvcp_base::imports());
    imports.extend(win32_core::imports());
    imports.extend(win32_core_ext::imports());
    imports.extend(win32_window::imports());
    imports.extend(xmem::imports());
    imports.extend(group6_base::imports());
    imports.extend(libhttpclient::imports());
    imports.extend(group6_audio_misc::imports());
    imports.extend(ws2_32::imports());
    imports.extend(final_real::imports());
    imports.extend(msvc_dll_deps::imports());
    imports.extend(win64_eh::imports());
    imports.extend(cpp_runtime_ext::imports());
    imports.extend(final_18::imports());
    imports.push(hayt_rt::Import {
        name: "GetProcAddress",
        binding: hayt_rt::Binding::Typed(w32_get_proc_address as *const std::ffi::c_void, "ii>i"),
    });
    imports
}

#[cfg(target_os = "macos")]
unsafe extern "C" fn w32_get_proc_address(
    _hmod: *mut std::ffi::c_void,
    name: *const core::ffi::c_char,
) -> *const std::ffi::c_void {
    if name.is_null() || (name as usize) <= 0xffff {
        return core::ptr::null();
    }
    let sym = unsafe { std::ffi::CStr::from_ptr(name) }.to_string_lossy();
    static MAP: std::sync::OnceLock<std::collections::HashMap<String, usize>> =
        std::sync::OnceLock::new();
    let map = MAP.get_or_init(|| {
        let mut m = std::collections::HashMap::new();
        for imp in native_imports() {
            if let hayt_rt::Binding::Typed(ptr, _) = imp.binding {
                m.insert(imp.name.to_string(), ptr as usize);
            }
        }
        m
    });
    map.get(sym.as_ref())
        .map_or(core::ptr::null(), |&p| p as *const std::ffi::c_void)
}

fn cmd_lift_dll(dll: &Path, out: &Path) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let (n_funcs, n_lifted, n_stubs, n_units, dylib) = dll_loader::lift_dll(dll, out)?;
        println!(
            "hayt-native lift-dll: {} -> {} ({n_lifted}/{n_funcs} lifted, {n_stubs} stubs, {n_units} units)",
            dll.display(),
            dylib.display()
        );
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (dll, out);
        bail!("hayt-native lift-dll is macOS ARM64 only")
    }
}

fn cmd_check_imports(pe_path: &Path, dll_dir: Option<&Path>) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let pe_bytes = std::fs::read(pe_path)
            .with_context(|| format!("reading PE image {}", pe_path.display()))?;
        let info = hayt_pe::ImageInfo::parse(&pe_bytes)
            .with_context(|| format!("parsing PE image {}", pe_path.display()))?;
        let provided: std::collections::HashSet<&str> =
            native_imports().into_iter().map(|i| i.name).collect();
        let side_by_side = match dll_dir {
            Some(d) => Some(dll_loader::DllExportIndex::scan_dir(d)?),
            None => None,
        };

        let mut total = 0usize;
        let mut from_dll = 0usize;
        let mut missing = Vec::new();
        for (kind, modules) in [
            ("import", &info.imports),
            ("delay-import", &info.delay_imports),
        ] {
            for m in modules {
                for entry in &m.entries {
                    total += 1;
                    let host_ok = match &entry.symbol {
                        hayt_pe::ImportSymbol::Name { name, .. } => {
                            provided.contains(name.as_str())
                        }
                        hayt_pe::ImportSymbol::Ordinal(ord) => hayt_rt::ordinal_name(&m.dll, *ord)
                            .is_some_and(|n| provided.contains(n)),
                    };
                    if host_ok {
                        continue;
                    }
                    let dll_ok = side_by_side.as_ref().is_some_and(|idx| match &entry.symbol {
                        hayt_pe::ImportSymbol::Name { name, .. } => idx.has_name(&m.dll, name),
                        hayt_pe::ImportSymbol::Ordinal(ord) => idx.has_ordinal(&m.dll, *ord),
                    });
                    if dll_ok {
                        from_dll += 1;
                        continue;
                    }
                    missing.push(format!("{kind}: {}!{}", m.dll, entry.symbol));
                }
            }
        }
        println!(
            "hayt-native check-imports: {} ({}/{total} provided [{from_dll} via side-by-side DLL], {} missing)",
            pe_path.display(),
            total - missing.len(),
            missing.len()
        );
        for item in &missing {
            println!("  MISSING {item}");
        }
        if !missing.is_empty() {
            std::process::exit(1);
        }
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = pe_path;
        bail!("hayt-native check-imports is macOS ARM64 only")
    }
}

#[cfg(target_os = "macos")]
fn cmd_run(
    pe_path: &Path,
    export: Option<&str>,
    args: &[u64],
    dll_dir: Option<&Path>,
    work_dir: Option<&Path>,
    quiet: bool,
) -> Result<()> {
    let pe_bytes = std::fs::read(pe_path)
        .with_context(|| format!("reading PE image {}", pe_path.display()))?;
    let img = hayt_recomp::Image::parse(&pe_bytes)
        .with_context(|| format!("parsing PE image {}", pe_path.display()))?;

    let _tmp;
    let work = match work_dir {
        Some(d) => {
            std::fs::create_dir_all(d)?;
            d.to_path_buf()
        }
        None => {
            _tmp = tempfile::tempdir().context("creating temporary work directory")?;
            _tmp.path().to_path_buf()
        }
    };

    let (n_funcs, n_lifted, stubs, n_units) =
        hayt_recomp::lift_image_split(&img, &work, 64, &[])
            .context("lifting x86-64 image with hayt-recomp")?;
    if !quiet {
        eprintln!(
            "hayt-native: lifted {n_lifted}/{n_funcs} functions ({} stubs) across {n_units} unit(s)",
            stubs.len()
        );
    }

    let mut c_files = Vec::new();
    for entry in std::fs::read_dir(&work)? {
        let p = entry?.path();
        if p.extension().is_some_and(|e| e == "c") {
            c_files.push(p);
        }
    }
    c_files.sort();
    let imports = native_imports();

    // Missed title code is translated at run time; any other unresolved call stops with its name.
    let mut host = if let Some(ddir) = dll_dir {
        let rt_dylib = dll_loader::compile_multi_runtime(&work)?;
        let main_unit = dll_loader::compile_unit_dylib(&work)?;
        let idx = dll_loader::DllExportIndex::scan_dir(ddir)?;
        let mut needed: Vec<String> = Vec::new();
        let mut queue: std::collections::VecDeque<String> = std::collections::VecDeque::new();
        for m in img.info.imports.iter().chain(img.info.delay_imports.iter()) {
            let key = m.dll.to_ascii_lowercase();
            if idx.dll_paths.contains_key(&key) && !needed.contains(&key) {
                needed.push(key.clone());
                queue.push_back(key);
            }
        }
        let mut extra = Vec::new();
        while let Some(key) = queue.pop_front() {
            let dll_path = &idx.dll_paths[&key];
            let dll_bytes = std::fs::read(dll_path)?;
            let dll_img = hayt_recomp::Image::parse(&dll_bytes)?;
            for m in dll_img.info.imports.iter().chain(dll_img.info.delay_imports.iter()) {
                let dep = m.dll.to_ascii_lowercase();
                if idx.dll_paths.contains_key(&dep) && !needed.contains(&dep) {
                    needed.push(dep.clone());
                    queue.push_back(dep);
                }
            }
            let dll_work = work.join(format!("dll_{}", key.replace('.', "_")));
            std::fs::create_dir_all(&dll_work)?;
            let (df, dl, ds, du) = hayt_recomp::lift_image_split(&dll_img, &dll_work, 64, &[])?;
            if !quiet {
                eprintln!(
                    "hayt-native: lifted side-by-side DLL {key} ({dl}/{df}, {} stubs, {du} units)",
                    ds.len()
                );
            }
            let unit_dylib = dll_loader::compile_unit_dylib(&dll_work)?;
            extra.push((key, dll_bytes, unit_dylib));
        }
        hayt_rt::Host::load_multi(&rt_dylib, &pe_bytes, &main_unit, &extra, &imports)
            .context("loading multi-image executable + side-by-side DLLs")?
    } else {
        let dylib = compile_recompiled_unit(&work, &c_files)?;
        hayt_rt::Host::load(&dylib, &pe_bytes, &imports)
            .context("loading translated guest.dylib via hayt-rt")?
    };
    // The console's fixed drives, as `hayt run` mounts them.
    let title_dir = std::path::absolute(pe_path)?.parent().map(Path::to_path_buf).unwrap_or_default();
    let temp = std::env::temp_dir().join("hayt-native-title-temp");
    std::fs::create_dir_all(&temp).context("creating the title's temporary folder")?;
    win32_core::mount_title_drives(title_dir, temp);
    host.init_thread();
    host.set_fallback(missing_import_trap_extern);
    win64_eh::install_faults();
    host.init_dlls();

    let (rax, _rdx) = if let Some(name) = export {
        host.call_ex(name, args, 0)
            .with_context(|| format!("calling export {name}"))?
    } else {
        let ep_rva = img.info.entry_rva;
        let (base, _) = host.image();
        let target = base as u64 + ep_rva as u64;
        hayt_rt::call_guest(target, args, 0)
    };

    if !quiet {
        println!("result={rax} ({rax:#x})");
    } else {
        println!("{rax}");
    }
    Ok(())
}

unsafe extern "C" fn missing_import_trap_extern(cpu: *mut hayt_rt::Cpu, target: u64) {
    missing_import_trap(cpu, target);
}

#[cfg(not(target_os = "macos"))]
fn cmd_run(
    _pe_path: &Path,
    _export: Option<&str>,
    _args: &[u64],
    _dll_dir: Option<&Path>,
    _work_dir: Option<&Path>,
    _quiet: bool,
) -> Result<()> {
    bail!("hayt-native run is macOS ARM64 only")
}

/// Proof B2: runs a real RDNA2 compute shader translated by `hayt-shader` on Metal via `hayt-gpu`.
fn cmd_proof_b2() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let (a, b, c) = (3.5f32, 4.25f32, -1.125f32);
        let (dev, got_bits, exp_bits) = hayt_gpu::proof_b2_compute_fma(a, b, c)
            .map_err(|e| anyhow::anyhow!("Proof B2 failed: {e}"))?;
        let got_f = f32::from_bits(got_bits);
        let exp_f = f32::from_bits(exp_bits);
        println!(
            "hayt-native proof-b2 (hayt-shader -> hayt_gpu::metal compute v_fma_f32):\n  device: {dev}\n  input: a={a}, b={b}, c={c}\n  gpu: {got_f} ({got_bits:#010x})\n  ref: {exp_f} ({exp_bits:#010x})\n  exact_match: {}",
            got_bits == exp_bits
        );
        if got_bits != exp_bits {
            bail!("Proof B2 mismatch: got={got_bits:#010x}, expected={exp_bits:#010x}");
        }
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        bail!("hayt-native proof-b2 is macOS ARM64 only")
    }
}

/// Proof B: clears offscreen texture to red, draws a full-screen triangle using a real RDNA2
/// VS + PS translated by `hayt-shader` (Direct-AIR 2.7 `HAIR`) via `hayt_gpu::metal`,
/// downloads the texture, and verifies every byte matches.
fn cmd_proof_b() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let (w, h) = (64u32, 64u32);
        let color = [0.2f32, 0.6f32, 0.8f32, 1.0f32];
        let (dev, gpu_bytes) = hayt_gpu::proof_b_draw_triangle(w, h, color)
            .map_err(|e| anyhow::anyhow!("Proof B draw failed: {e}"))?;
        let gpu_hash = blake3::hash(&gpu_bytes);

        let r = (color[0] * 255.0).round() as u8;
        let g = (color[1] * 255.0).round() as u8;
        let b = (color[2] * 255.0).round() as u8;
        let a = (color[3] * 255.0).round() as u8;
        let mut expected = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            expected.extend_from_slice(&[r, g, b, a]);
        }
        let exp_hash = blake3::hash(&expected);

        println!(
            "hayt-native proof-b (hayt-shader VS+PS -> hayt_gpu::metal draw+readback):\n  device: {dev}\n  size: {w}x{h} ({} bytes)\n  gpu_blake3: {}\n  ref_blake3: {}\n  exact_match: {}",
            gpu_bytes.len(),
            gpu_hash.to_hex(),
            exp_hash.to_hex(),
            gpu_bytes == expected
        );
        if gpu_bytes != expected {
            bail!(
                "Proof B mismatch: first pixel={:?} expected={:?}",
                &gpu_bytes[..4],
                &expected[..4]
            );
        }
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        bail!("hayt-native proof-b is macOS ARM64 only")
    }
}

/// Proof B draw: translates VS + PS with `hayt-shader`, draws a triangle into
/// 64x64 on Metal, checks every pixel inside and outside, and saves the image as PPM (P6).
fn cmd_proof_b_draw(out: &Path) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let (w, h) = (64usize, 64usize);
        let (dev, rgba, inside_ok, outside_ok, inside_total, outside_total) =
            hayt_gpu::proof_b_draw().map_err(|e| anyhow::anyhow!("proof-b-draw failed: {e}"))?;
        let hash = blake3::hash(&rgba);

        let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
        ppm.reserve(w * h * 3);
        for px in rgba.chunks_exact(4) {
            ppm.extend_from_slice(&px[..3]);
        }
        std::fs::write(out, &ppm)
            .with_context(|| format!("writing PPM image to {}", out.display()))?;

        println!(
            "hayt-native proof-b-draw (hayt-shader VS+PS -> hayt_gpu::metal 64x64 triangle):\n  device: {dev}\n  size: {w}x{h} ({} bytes RGBA)\n  inside: {inside_ok}/{inside_total}\n  outside: {outside_ok}/{outside_total}\n  blake3: {}\n  saved: {}",
            rgba.len(),
            hash.to_hex(),
            out.display()
        );
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = out;
        bail!("hayt-native proof-b-draw is macOS ARM64 only")
    }
}
