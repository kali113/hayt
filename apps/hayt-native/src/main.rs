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
        Cmd::ProofB => cmd_proof_b(),
        Cmd::ProofBDraw { out } => cmd_proof_b_draw(&out),
        Cmd::ProofB2 => cmd_proof_b2(),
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

extern "C" fn win32_sleep(ms: u32) {
    std::thread::sleep(std::time::Duration::from_millis(u64::from(ms)));
}

extern "C" fn win32_exit_process(code: u32) -> ! {
    std::process::exit(code as i32);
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

    let imports: Vec<hayt_rt::Import> = vec![
        hayt_rt::Import {
            name: "Sleep",
            binding: hayt_rt::Binding::Typed(win32_sleep as *const std::ffi::c_void, "w>v"),
        },
        hayt_rt::Import {
            name: "ExitProcess",
            binding: hayt_rt::Binding::Typed(win32_exit_process as *const std::ffi::c_void, "w>v"),
        },
    ];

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
