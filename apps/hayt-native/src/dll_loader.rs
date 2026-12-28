//! Side-by-side DLL export scanning and `hayt-recomp` lifting helper.
//!
//! Reads DLLs strictly read-only from `--dll-dir` and emits all lifted C /
//! compiled `.dylib` artifacts strictly to the caller-provided `--out` directory
//! (outside the repo, never committed or uploaded).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};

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

/// Lifts an x86-64 DLL with `hayt-recomp` into `out_dir` and compiles `guest.dylib`.
/// Returns `(n_funcs, n_lifted, n_stubs, n_units, dylib_path)`.
#[cfg(target_os = "macos")]
pub fn lift_dll(dll_path: &Path, out_dir: &Path) -> Result<(usize, usize, usize, usize, PathBuf)> {
    std::fs::create_dir_all(out_dir)
        .with_context(|| format!("creating output dir {}", out_dir.display()))?;
    let bytes = std::fs::read(dll_path)
        .with_context(|| format!("reading DLL {}", dll_path.display()))?;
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
    let dylib = out_dir.join("guest.dylib");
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
        "-Wno-incompatible-pointer-types",
        "-I",
    ])
    .arg(out_dir)
    .arg("-o")
    .arg(&dylib);
    for f in &c_files {
        cmd.arg(f);
    }
    let status = cmd
        .status()
        .context("running /usr/bin/clang to compile lifted DLL")?;
    if !status.success() {
        bail!(
            "clang failed compiling lifted DLL {} ({n_lifted}/{n_funcs} lifted, {} stubs, {n_units} units): {status}",
            dll_path.display(),
            stubs.len()
        );
    }
    Ok((n_funcs, n_lifted, stubs.len(), n_units, dylib))
}

/// Compiles `work/rt_host.c` with `-DRT_MULTI` into `work/rt_host.dylib`.
#[cfg(target_os = "macos")]
pub fn compile_multi_runtime(work: &Path) -> Result<PathBuf> {
    let out = work.join("rt_host.dylib");
    let status = Command::new("/usr/bin/clang")
        .args([
            "-arch",
            "arm64",
            "-shared",
            "-O2",
            "-fPIC",
            "-DRT_MULTI",
            "-I",
        ])
        .arg(work)
        .arg(work.join("rt_host.c"))
        .arg("-o")
        .arg(&out)
        .status()
        .context("compiling multi-image rt_host.dylib")?;
    if !status.success() {
        bail!("clang failed compiling rt_host.dylib: {status}");
    }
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
    let mut cmd = Command::new("/usr/bin/clang");
    cmd.args([
        "-arch",
        "arm64",
        "-shared",
        "-O2",
        "-fPIC",
        "-undefined",
        "dynamic_lookup",
        "-Wno-unused-label",
        "-Wno-unused-variable",
        "-Wno-unused-but-set-variable",
        "-Wno-parentheses-equality",
        "-Wno-incompatible-pointer-types",
        "-I",
    ])
    .arg(work)
    .arg("-o")
    .arg(&out);
    for s in &srcs {
        cmd.arg(s);
    }
    let status = cmd
        .status()
        .context("compiling lifted unit.dylib")?;
    if !status.success() {
        bail!("clang failed compiling unit.dylib in {}: {status}", work.display());
    }
    Ok(out)
}
