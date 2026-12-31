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
        self.by_name
            .contains(&(dll.to_ascii_lowercase(), name.to_string()))
    }

    pub fn has_ordinal(&self, dll: &str, ord: u16) -> bool {
        self.by_ord.contains(&(dll.to_ascii_lowercase(), ord))
    }
}

/// Compiles translated sources: `-O3` with ThinLTO for this Mac's own chip, objects kept
/// between runs.
#[cfg(target_os = "macos")]
pub fn compile(
    work: &Path,
    sources: &[PathBuf],
    out: &Path,
    extra_cflags: &[&str],
    extra_ldflags: &[&str],
) -> Result<()> {
    let mut cflags = vec![
        "-arch",
        "arm64",
        "-O3",
        "-mcpu=native",
        "-flto=thin",
        // x86 code multiplies and adds in two steps, and the translator's tests compile
        // without fusing them; the game has to match both.
        "-ffp-contract=off",
        "-fPIC",
        "-Wno-unused-label",
        "-Wno-unused-variable",
        "-Wno-unused-but-set-variable",
        "-Wno-parentheses-equality",
        "-Wno-incompatible-pointer-types",
    ];
    cflags.extend_from_slice(extra_cflags);
    let cache_dir = crate::compile::default_cache_dir();
    // The link does the optimising across files. It keeps its work here, so that a later
    // link only redoes what changed.
    let lto_cache = format!("-Wl,-cache_path_lto,{}", cache_dir.join("lto").display());
    let mut ldflags = vec![
        "-arch",
        "arm64",
        "-shared",
        "-O3",
        "-mcpu=native",
        "-flto=thin",
        &lto_cache,
        // Only the runtime's names are looked up from outside. Hiding the rest lets the
        // link inline across files.
        "-Wl,-exported_symbol,_rt_*",
    ];
    ldflags.extend_from_slice(extra_ldflags);
    crate::compile::Build {
        clang: Path::new("/usr/bin/clang"),
        cflags: &cflags,
        ldflags: &ldflags,
        include_dir: work,
        cache_dir: &cache_dir,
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
    let bytes =
        std::fs::read(dll_path).with_context(|| format!("reading DLL {}", dll_path.display()))?;
    let img = hayt_recomp::Image::parse(&bytes)
        .with_context(|| format!("parsing DLL {}", dll_path.display()))?;
    let (n_funcs, n_lifted, stubs, n_units) = hayt_recomp::lift_image_split(&img, out_dir, 64, &[])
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
    compile(out_dir, &c_files, &dylib, &[], &[]).with_context(|| {
        format!(
            "compiling lifted DLL {} ({n_lifted}/{n_funcs} lifted, {} stubs, {n_units} units)",
            dll_path.display(),
            stubs.len()
        )
    })?;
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
    compile(work, &srcs, &out, &[], &["-undefined", "dynamic_lookup"])
        .with_context(|| format!("compiling lifted unit.dylib in {}", work.display()))?;
    Ok(out)
}
