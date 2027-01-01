//! Side-by-side DLL export scanning and `hayt-recomp` lifting helper.
//!
//! Reads DLLs strictly read-only from `--dll-dir` and emits all lifted C /
//! compiled `.dylib` artifacts strictly to the caller-provided `--out` directory
//! (outside the repo, never committed or uploaded).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

#[derive(Default)]
pub struct DllExportIndex {
    pub by_name: HashSet<(String, String)>,
    pub by_ord: HashSet<(String, u16)>,
    pub dll_paths: std::collections::HashMap<String, PathBuf>,
}

impl DllExportIndex {
    /// Scans all `*.dll` files in `dir` (read-only) and records their exports.
    pub fn scan_dir(dir: &Path) -> Result<Self> {
        let mut idx = Self::default();
        for entry in std::fs::read_dir(dir)
            .with_context(|| format!("reading dll directory {}", dir.display()))?
        {
            let path = entry?.path();
            let is_dll = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("dll"));
            if !is_dll {
                continue;
            }
            let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let dll_key = fname.to_ascii_lowercase();
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let Ok(info) = hayt_pe::ImageInfo::parse(&bytes) else {
                continue;
            };
            for exp in &info.exports {
                if let Some(name) = &exp.name {
                    idx.by_name.insert((dll_key.clone(), name.clone()));
                }
                idx.by_ord.insert((dll_key.clone(), exp.ordinal));
            }
            idx.dll_paths.insert(dll_key, path);
        }
        Ok(idx)
    }

    pub fn has_name(&self, dll: &str, name: &str) -> bool {
        self.by_name.contains(&(dll.to_ascii_lowercase(), name.to_string()))
    }

    pub fn has_ordinal(&self, dll: &str, ord: u16) -> bool {
        self.by_ord.contains(&(dll.to_ascii_lowercase(), ord))
    }
}

#[cfg(target_os = "macos")]
const CLANG: &str = "/usr/bin/clang";

/// Compiles translated sources with [`hayt_recomp::native_cflags`], objects kept between runs.
#[cfg(target_os = "macos")]
pub fn compile(
    work: &Path,
    sources: &[PathBuf],
    out: &Path,
    extra_cflags: &[&str],
    extra_ldflags: &[&str],
) -> Result<()> {
    let mut cflags = hayt_recomp::native_cflags();
    cflags.extend_from_slice(extra_cflags);
    let mut ldflags = vec!["-arch", "arm64", "-shared"];
    ldflags.extend_from_slice(extra_ldflags);
    crate::compile::Build {
        clang: Path::new(CLANG),
        cflags: &cflags,
        ldflags: &ldflags,
        include_dir: work,
        cache_dir: &crate::compile::default_cache_dir(),
        jobs: crate::compile::default_jobs(),
    }
    .dylib(sources, out)?;
    Ok(())
}

/// Lifts an x86-64 DLL with `hayt-recomp` into `out_dir` and compiles `guest.dylib`.
/// Returns `(n_funcs, n_lifted, n_stubs, n_units, dylib_path)`.
#[cfg(target_os = "macos")]
pub fn lift_dll(dll_path: &Path, out_dir: &Path) -> Result<(usize, usize, usize, usize, PathBuf)> {
    std::fs::create_dir_all(out_dir)
        .with_context(|| format!("creating output dir {}", out_dir.display()))?;
    let bytes = std::fs::read(dll_path)
        .with_context(|| format!("reading DLL {}", dll_path.display()))?;
    // Lifting alone takes long enough to be worth skipping when the title, this translator, clang and its flags, and
    // what the last run left here are all as they were.
    let translator = std::env::current_exe()
        .and_then(std::fs::read)
        .context("reading this translator")?;
    let clang = std::process::Command::new(CLANG)
        .arg("--version")
        .output()
        .with_context(|| format!("running {CLANG} --version"))?
        .stdout;
    let flags = hayt_recomp::native_cflags().join(" ");
    let inputs = [&bytes[..], &translator, &clang, flags.as_bytes()];
    let dylib = out_dir.join("guest.dylib");
    let record = out_dir.join("translated");
    let now = || crate::compile::stamp(&inputs, out_dir, &["c", "h", "dylib"]);
    if let Ok(text) = std::fs::read_to_string(&record)
        && let Some((counts, stamp)) = text.split_once('\n')
        && dylib.is_file()
        && stamp == now()?
        && let [n_funcs, n_lifted, n_stubs, n_units] = counts
            .split(' ')
            .filter_map(|n| n.parse().ok())
            .collect::<Vec<usize>>()[..]
    {
        eprintln!("hayt-native: nothing changed since the last translation into {}", out_dir.display());
        return Ok((n_funcs, n_lifted, n_stubs, n_units, dylib));
    }
    // A stopped run must not leave a record of the one before.
    let _ = std::fs::remove_file(&record);
    let img = hayt_recomp::Image::parse(&bytes)
        .with_context(|| format!("parsing DLL {}", dll_path.display()))?;
    let (n_funcs, n_lifted, stubs, n_units) =
        hayt_recomp::lift_image_split(&img, out_dir, 64, &[])
            .with_context(|| format!("lifting DLL {} with hayt-recomp", dll_path.display()))?;

    let mut c_files = Vec::new();
    for entry in std::fs::read_dir(out_dir)? {
        let p = entry?.path();
        if p.extension().is_some_and(|e| e == "c") {
            c_files.push(p);
        }
    }
    c_files.sort();
    compile(out_dir, &c_files, &dylib, &[], &[]).with_context(|| {
        format!(
            "compiling lifted DLL {} ({n_lifted}/{n_funcs} lifted, {} stubs, {n_units} units)",
            dll_path.display(),
            stubs.len()
        )
    })?;
    std::fs::write(&record, format!("{n_funcs} {n_lifted} {} {n_units}\n{}", stubs.len(), now()?))
        .with_context(|| format!("writing {}", record.display()))?;
    Ok((n_funcs, n_lifted, stubs.len(), n_units, dylib))
}

/// Compiles `work/rt_host.c` with `-DRT_MULTI` into `work/rt_host.dylib`.
#[cfg(target_os = "macos")]
pub fn compile_multi_runtime(work: &Path) -> Result<PathBuf> {
    let out = work.join("rt_host.dylib");
    compile(work, &[work.join("rt_host.c")], &out, &["-DRT_MULTI"], &[])
        .context("compiling multi-image rt_host.dylib")?;
    Ok(out)
}

/// Compiles all unit sources (`tu_*.c`, `table.c`, `rt_unit.c`) into `work/unit.dylib`
/// (linked against `rt_host.dylib` symbols via `-undefined dynamic_lookup`).
#[cfg(target_os = "macos")]
pub fn compile_unit_dylib(work: &Path) -> Result<PathBuf> {
    let mut srcs = Vec::new();
    for entry in std::fs::read_dir(work)? {
        let p = entry?.path();
        if p.extension().is_some_and(|e| e == "c")
            && p.file_name().and_then(|n| n.to_str()) != Some("rt_host.c")
        {
            srcs.push(p);
        }
    }
    srcs.sort();
    let out = work.join("unit.dylib");
    compile(
        work,
        &srcs,
        &out,
        &[],
        &["-undefined", "dynamic_lookup"],
    )
    .with_context(|| format!("compiling lifted unit.dylib in {}", work.display()))?;
    Ok(out)
}
