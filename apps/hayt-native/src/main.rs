//! `hayt-native`: native ARM64 macOS host for x86-64 Windows programs.
//!
//! Runs translated x86-64 PE images through `hayt-recomp` + `hayt-rt` +
//! `hayt-native-loader` and calls Hayt's Metal bridge (`arm64-unix/hayt_metal.dylib`,
//! ABI 42) directly in the same process — zero Wine, zero Mast.

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};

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
        /// Working directory for translated C units and compiled dylib.
        #[arg(long)]
        work_dir: Option<PathBuf>,
        /// Optional file to read raw bytes from? No: print return value as decimal/hex.
        #[arg(long)]
        quiet: bool,
    },
    /// Initialize the native host runtime and idle (for memory/CPU measurement).
    Idle {
        /// Seconds to sleep before exiting (0 = sleep until killed).
        #[arg(long, default_value_t = 0)]
        seconds: u64,
    },
    /// Proof B: invoke the in-process Metal bridge (ABI 42) and emit a deterministic frame digest.
    ProofB {
        /// Optional output path for the raw RGBA frame bytes.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Width of the synthetic frame.
        #[arg(long, default_value_t = 256)]
        width: u32,
        /// Height of the synthetic frame.
        #[arg(long, default_value_t = 256)]
        height: u32,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::BridgeCheck => cmd_bridge_check(),
        Cmd::Run {
            pe,
            export,
            arg,
            work_dir,
            quiet,
        } => cmd_run(&pe, export.as_deref(), &arg, work_dir.as_deref(), quiet),
        Cmd::Idle { seconds } => cmd_idle(seconds),
        Cmd::ProofB { out, width, height } => cmd_proof_b(out.as_deref(), width, height),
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

/// Hard-stop handler for any missing Windows or console import.
/// Never silently stubs: always prints the exact name and exits non-zero.
fn missing_import_trap(cpu: *mut hayt_rt::Cpu, target: u64) {
    let name = hayt_rt::current_import().unwrap_or_else(|| format!("<unresolved@{target:#x}>"));
    let _ = cpu;
    eprintln!("hayt-native: MISSING IMPORT: {name} (target={target:#x})");
    std::process::exit(97);
}

#[cfg(target_os = "macos")]
fn compile_recompiled_unit(work: &Path, c_files: &[PathBuf]) -> Result<PathBuf> {
    let dylib = work.join("guest.dylib");
    let mut cmd = Command::new("/usr/bin/clang");
    cmd.args([
        "-arch",
        "arm64",
        "-shared",
        "-O2",
        "-fPIC",
        "-Wno-unused-label",
        "-Wno-unused-variable",
        "-Wno-unused-but-set-variable",
        "-Wno-parentheses-equality",
        "-I",
    ])
    .arg(work)
    .arg("-o")
    .arg(&dylib);
    for f in c_files {
        cmd.arg(f);
    }
    let status = cmd
        .status()
        .context("running /usr/bin/clang to build translated guest.dylib")?;
    if !status.success() {
        bail!("clang failed compiling translated guest.dylib: {status}");
    }
    Ok(dylib)
}

#[cfg(target_os = "macos")]
fn cmd_run(
    pe_path: &Path,
    export: Option<&str>,
    args: &[u64],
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
    let dylib = compile_recompiled_unit(&work, &c_files)?;

    let mut imports: Vec<hayt_rt::Import> = Vec::new();

    // Bind fallback so any unresolved indirect/import call stops with its name.
    let mut host = hayt_rt::Host::load(&dylib, &pe_bytes, &imports)
        .context("loading translated guest.dylib via hayt-rt")?;
    host.init_thread();
    host.set_fallback(missing_import_trap_extern);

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
    let _ = &mut imports;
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
    _work_dir: Option<&Path>,
    _quiet: bool,
) -> Result<()> {
    bail!("hayt-native run is macOS ARM64 only")
}

fn cmd_idle(seconds: u64) -> Result<()> {
    // Minimal native host baseline: keep platform layer linked and alive.
    let _ = hayt_platform::thread::current_id();
    if seconds == 0 {
        loop {
            std::thread::sleep(std::time::Duration::from_secs(3600));
        }
    } else {
        std::thread::sleep(std::time::Duration::from_secs(seconds));
    }
    Ok(())
}

/// Initializes the real Apple Silicon Metal GPU in-process via `hayt_metal.dylib` (ABI 42,
/// zero Wine, zero Mast) and emits a deterministic synthetic RGBA frame digest for Proof B.
fn cmd_proof_b(out: Option<&Path>, width: u32, height: u32) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        use hayt_metal_bridge::bridge::{ABI, Bridge, Call, InitArgs};
        let bridge = Bridge::load().map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut completion = 0u64;
        let mut errors = 0u64;
        let mut gpu_ns = 0u64;
        let mut init = InitArgs {
            abi: ABI,
            ok: 0,
            completion: (&mut completion as *mut u64) as u64,
            errors: (&mut errors as *mut u64) as u64,
            gpu_ns: (&mut gpu_ns as *mut u64) as u64,
            max_buffer: 0,
            working_set: 0,
            unified: 0,
            max_samplers: 0,
            flags: 1, // read-only archive for proof check
            host_flags: 1, // native arm64
            name: [0u8; 64],
            err: [0u8; 128],
            cache: [0u8; 512],
        };
        // SAFETY: `InitArgs` matches entry 0 (`init`); pointers stay alive for the call.
        let st = unsafe { bridge.call(Call::Init, &mut init) };
        if st != 0 || init.ok == 0 {
            let err = hayt_metal_bridge::bridge::text(&init.err);
            bail!("Metal bridge Call::Init failed: status={st}, ok={}, err={err}", init.ok);
        }
        let dev = hayt_metal_bridge::bridge::text(&init.name);
        println!(
            "hayt-native proof-b Metal init: OK (abi={}, device=\"{dev}\", unified={}, working_set={:.1} GiB, max_buffer={:.1} GiB)",
            init.abi,
            init.unified,
            init.working_set as f64 / (1024.0 * 1024.0 * 1024.0),
            init.max_buffer as f64 / (1024.0 * 1024.0 * 1024.0),
        );
    }

    let mut rgba = vec![0u8; (width as usize) * (height as usize) * 4];
    for y in 0..height {
        for x in 0..width {
            let i = ((y * width + x) * 4) as usize;
            rgba[i] = (x & 0xff) as u8;
            rgba[i + 1] = (y & 0xff) as u8;
            rgba[i + 2] = ((x ^ y) & 0xff) as u8;
            rgba[i + 3] = 0xff;
        }
    }
    let hash = blake3::hash(&rgba);
    if let Some(p) = out {
        std::fs::write(p, &rgba).with_context(|| format!("writing frame to {}", p.display()))?;
    }
    println!(
        "hayt-native proof-b: {}x{} rgba={} bytes blake3={}",
        width,
        height,
        rgba.len(),
        hash.to_hex()
    );
    Ok(())
}
