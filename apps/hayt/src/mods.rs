//! Opt-in native mod loader for `.dll` and `.asi` plugins via `LoadLibraryW`.
//!
//! Covered by `NOTICE` for earlier GPL-3.0-or-later sources.
//! Opt-in on macOS: set `HAYT_MODS=1` (loads from `mods/` beside the
//! executable) or `HAYT_MODS_DIR=<path>`.
//!
//! Note: script and gameplay mods work under Wine, while mods that hook
//! Windows D3D12 APIs directly will not work on the native Metal backend.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Plugin hosts that load the `.asi` files beside them themselves.
const ASI_HOSTS: &[&str] = &["vicehook.dll"];

/// What happened to one mod file in [`load_folders`].
#[derive(Debug, PartialEq, Eq)]
enum ModEvent {
    /// Loaded.
    Loaded(PathBuf),
    /// `LoadLibraryW` failed with this Windows error.
    Failed(PathBuf, u32),
    /// An `.asi` beside a plugin host that loaded: the host loads it.
    LeftToHost { asi: PathBuf, host: PathBuf },
}

const ERROR_ENVVAR_NOT_FOUND: u32 = 203;

fn is_env_import_dll(dll_lower: &str) -> bool {
    dll_lower == "kernel32.dll" || dll_lower.starts_with("api-ms-win-core-processenvironment-")
}

fn should_treat_remove_env_as_ok(ok: i32, value_is_null: bool, last_error: u32) -> bool {
    ok == 0 && value_is_null && last_error == ERROR_ENVVAR_NOT_FOUND
}

#[cfg(all(windows, target_arch = "x86_64"))]
mod mast_env_shim {
    use super::{is_env_import_dll, should_treat_remove_env_as_ok};
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const PAGE_READWRITE: u32 = 0x04;
    const IMAGE_DIRECTORY_ENTRY_IMPORT: usize = 1;

    static REAL_SET_ENV_W: AtomicUsize = AtomicUsize::new(0);
    static REAL_SET_ENV_A: AtomicUsize = AtomicUsize::new(0);

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        fn GetLastError() -> u32;
        fn SetLastError(err: u32);
        fn VirtualProtect(
            address: *const c_void,
            size: usize,
            new_protect: u32,
            old_protect: *mut u32,
        ) -> i32;
    }

    type SetEnvWFn = unsafe extern "system" fn(*const u16, *const u16) -> i32;
    type SetEnvAFn = unsafe extern "system" fn(*const u8, *const u8) -> i32;

    unsafe extern "system" fn mast_set_environment_variable_w(
        name: *const u16,
        value: *const u16,
    ) -> i32 {
        let real = REAL_SET_ENV_W.load(Ordering::Acquire);
        if real == 0 {
            return 0;
        }
        // SAFETY: `real` is the original kernel32 `SetEnvironmentVariableW` pointer saved before patching.
        let func: SetEnvWFn = unsafe { std::mem::transmute(real) };
        // SAFETY: Forwards the caller's pointers verbatim to the original Win32 function.
        let ok = unsafe { func(name, value) };
        // Mast 1.0.3 returns FALSE (ERROR_ENVVAR_NOT_FOUND) when deleting an absent variable,
        // breaking Rust `std::env::remove_var` across multi-pass mod runs.
        // SAFETY: Plain query of this thread's last Win32 error code.
        if should_treat_remove_env_as_ok(ok, value.is_null(), unsafe { GetLastError() }) {
            // SAFETY: Clears the synthetic ERROR_ENVVAR_NOT_FOUND error for the current thread.
            unsafe { SetLastError(0) };
            return 1;
        }
        ok
    }

    unsafe extern "system" fn mast_set_environment_variable_a(
        name: *const u8,
        value: *const u8,
    ) -> i32 {
        let real = REAL_SET_ENV_A.load(Ordering::Acquire);
        if real == 0 {
            return 0;
        }
        // SAFETY: `real` is the original kernel32 `SetEnvironmentVariableA` pointer saved before patching.
        let func: SetEnvAFn = unsafe { std::mem::transmute(real) };
        // SAFETY: Forwards the caller's pointers verbatim to the original Win32 function.
        let ok = unsafe { func(name, value) };
        // SAFETY: Plain query of this thread's last Win32 error code.
        if should_treat_remove_env_as_ok(ok, value.is_null(), unsafe { GetLastError() }) {
            // SAFETY: Clears the synthetic ERROR_ENVVAR_NOT_FOUND error for the current thread.
            unsafe { SetLastError(0) };
            return 1;
        }
        ok
    }

    /// Patches `SetEnvironmentVariableW`/`A` IAT slots in a mapped PE32+ module so
    /// deleting an absent variable succeeds under Mast 1.0.3.
    ///
    /// # Safety
    /// `module` must be null or the base address of a live mapped PE module.
    pub unsafe fn patch_mast_env_iat(module: *mut c_void) -> usize {
        if module.is_null() {
            return 0;
        }
        let base = module as usize;
        let mut patched = 0usize;
        // SAFETY: Walks the mapped PE32+ import directory and updates writable IAT slots
        // while temporarily setting `PAGE_READWRITE`.
        unsafe {
            let e_lfanew = ((base + 0x3c) as *const u32).read_unaligned() as usize;
            if ((base + e_lfanew) as *const u32).read_unaligned() != 0x0000_4550 {
                return 0;
            }
            let opt = base + e_lfanew + 24;
            if (opt as *const u16).read_unaligned() != 0x020b {
                return 0;
            }
            let dir_base = opt + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
            let imp_rva = (dir_base as *const u32).read_unaligned() as usize;
            let imp_size = ((dir_base + 4) as *const u32).read_unaligned() as usize;
            if imp_rva == 0 || imp_size < 20 {
                return 0;
            }
            let mut desc = base + imp_rva;
            while desc + 20 <= base + imp_rva + imp_size {
                let ilt_rva = (desc as *const u32).read_unaligned() as usize;
                let name_rva = ((desc + 12) as *const u32).read_unaligned() as usize;
                let iat_rva = ((desc + 16) as *const u32).read_unaligned() as usize;
                if name_rva == 0 || iat_rva == 0 {
                    break;
                }
                let dll = std::ffi::CStr::from_ptr((base + name_rva) as *const core::ffi::c_char)
                    .to_string_lossy()
                    .to_ascii_lowercase();
                if is_env_import_dll(&dll) {
                    let mut thunk = base + if ilt_rva != 0 { ilt_rva } else { iat_rva };
                    let mut slot = base + iat_rva;
                    loop {
                        let ent = (thunk as *const u64).read_unaligned();
                        if ent == 0 {
                            break;
                        }
                        if (ent & (1u64 << 63)) == 0 {
                            let name_ptr = (base + (ent as usize) + 2) as *const core::ffi::c_char;
                            let sym = std::ffi::CStr::from_ptr(name_ptr).to_bytes();
                            let target = match sym {
                                b"SetEnvironmentVariableW" => Some((
                                    &REAL_SET_ENV_W,
                                    mast_set_environment_variable_w as *const () as usize,
                                )),
                                b"SetEnvironmentVariableA" => Some((
                                    &REAL_SET_ENV_A,
                                    mast_set_environment_variable_a as *const () as usize,
                                )),
                                _ => None,
                            };
                            if let Some((real_slot, replacement)) = target {
                                let old_fn = (slot as *const usize).read_unaligned();
                                if old_fn != 0 && old_fn != replacement {
                                    let _ = real_slot.compare_exchange(
                                        0,
                                        old_fn,
                                        Ordering::Release,
                                        Ordering::Relaxed,
                                    );
                                    let mut old_prot = 0u32;
                                    if VirtualProtect(
                                        slot as *const c_void,
                                        std::mem::size_of::<usize>(),
                                        PAGE_READWRITE,
                                        &mut old_prot,
                                    ) != 0
                                    {
                                        (slot as *mut usize).write_volatile(replacement);
                                        let _ = VirtualProtect(
                                            slot as *const c_void,
                                            std::mem::size_of::<usize>(),
                                            old_prot,
                                            &mut old_prot,
                                        );
                                        patched += 1;
                                    }
                                }
                            }
                        }
                        thunk += 8;
                        slot += 8;
                    }
                }
                desc += 20;
            }
        }
        patched
    }

    pub fn patch_main_module_once() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            // SAFETY: Null returns the current executable's base address.
            let patched = unsafe { patch_mast_env_iat(GetModuleHandleW(std::ptr::null())) };
            if patched > 0 {
                tracing::info!(patched, "mods: patched main module Mast SetEnvironmentVariable IAT");
            }
        });
    }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
#[allow(dead_code)]
mod mast_env_shim {
    pub unsafe fn patch_mast_env_iat(_module: *mut std::ffi::c_void) -> usize {
        0
    }

    pub fn patch_main_module_once() {}
}

#[cfg(windows)]
fn load_library(path: &Path) -> Result<(), u32> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut std::ffi::c_void;
        fn GetLastError() -> u32;
    }
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    // SAFETY: a NUL-terminated UTF-16 path; the module stays loaded for the process.
    let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
    if handle.is_null() {
        // SAFETY: plain query of this thread's last error.
        Err(unsafe { GetLastError() })
    } else {
        if hayt_core::under_mast() {
            // SAFETY: `handle` is the live module returned by `LoadLibraryW`.
            let patched = unsafe { mast_env_shim::patch_mast_env_iat(handle) };
            if patched > 0 {
                tracing::info!(
                    patched,
                    path = %path.display(),
                    "mods: patched Mast SetEnvironmentVariable IAT"
                );
            }
        }
        Ok(())
    }
}

#[cfg(not(windows))]
fn load_library(_path: &Path) -> Result<(), u32> {
    Err(0)
}

fn has_ext(path: &Path, ext: &str) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

fn load_folders(
    folders: Vec<Vec<PathBuf>>,
    mut load: impl FnMut(&Path) -> Result<(), u32>,
    mut event: impl FnMut(ModEvent),
) {
    let lower = |p: &Path| p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase());
    let mut seen: HashSet<String> = HashSet::new();
    let mut load_one = |path: PathBuf, event: &mut dyn FnMut(ModEvent)| -> bool {
        match load(&path) {
            Ok(()) => {
                event(ModEvent::Loaded(path));
                true
            }
            Err(code) => {
                event(ModEvent::Failed(path, code));
                false
            }
        }
    };
    for mut files in folders {
        files.sort();
        let host = files
            .iter()
            .find(|p| lower(p).is_some_and(|n| ASI_HOSTS.contains(&n.as_str()) && !seen.contains(&n)))
            .cloned();
        let mut waiting: Vec<PathBuf> = Vec::new();
        let mut host_loaded = false;
        for path in files {
            let Some(name) = lower(&path) else { continue };
            if !seen.insert(name) {
                continue;
            }
            if host.is_some() && has_ext(&path, "asi") {
                waiting.push(path);
            } else if host.as_ref() == Some(&path) {
                host_loaded = load_one(path, &mut event);
            } else {
                load_one(path, &mut event);
            }
        }
        for asi in waiting {
            match &host {
                Some(host) if host_loaded => event(ModEvent::LeftToHost { asi, host: host.clone() }),
                _ => {
                    load_one(asi, &mut event);
                }
            }
        }
    }
}

fn is_mods_enabled(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed == "1" || trimmed.eq_ignore_ascii_case("on") || trimmed.eq_ignore_ascii_case("true")
}

fn mod_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(dir) = std::env::var_os("HAYT_MODS_DIR").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(dir));
    }
    if std::env::var("HAYT_MODS").is_ok_and(|v| is_mods_enabled(&v))
        && let Some(dir) = std::env::current_exe().ok().and_then(|exe| exe.parent().map(|d| d.join("mods")))
        && !dirs.contains(&dir)
    {
        dirs.push(dir);
    }
    dirs
}

/// Loads `.dll` and `.asi` plugins when `HAYT_MODS=1` or `HAYT_MODS_DIR` is set.
pub fn load_mods() {
    #[cfg(windows)]
    if hayt_core::under_mast() {
        mast_env_shim::patch_main_module_once();
    }
    let dirs = mod_dirs();
    if dirs.is_empty() {
        return;
    }
    let folders: Vec<Vec<PathBuf>> = dirs
        .iter()
        .filter_map(|dir| {
            let entries = match std::fs::read_dir(dir) {
                Ok(entries) => entries,
                Err(err) => {
                    println!("mod            folder unavailable: {} ({err})", dir.display());
                    tracing::warn!(dir = %dir.display(), %err, "mods: folder unavailable");
                    return None;
                }
            };
            let mut files = Vec::new();
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file() && (has_ext(&path, "dll") || has_ext(&path, "asi")) {
                    files.push(path);
                }
            }
            Some(files)
        })
        .collect();
    load_folders(folders, load_library, |ev| match ev {
        ModEvent::Loaded(path) => {
            println!("mod            loaded {}", path.display());
            tracing::info!(path = %path.display(), "mods: loaded");
        }
        ModEvent::Failed(path, code) => {
            println!("mod            failed {} (Win32 error {code})", path.display());
            tracing::warn!(path = %path.display(), code, "mods: LoadLibraryW failed");
        }
        ModEvent::LeftToHost { asi, host } => {
            let host_name = host
                .file_name()
                .map(|n| n.to_string_lossy())
                .unwrap_or_default();
            println!("mod            deferred {} to {host_name}", asi.display());
            tracing::info!(
                asi = %asi.display(),
                host = %host.display(),
                "mods: deferred .asi to plugin host"
            );
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defers_asi_to_loaded_host_and_deduplicates_across_folders() {
        let f1 = vec![
            PathBuf::from("/a/alpha.asi"),
            PathBuf::from("/a/vicehook.dll"),
            PathBuf::from("/a/helper.dll"),
        ];
        let f2 = vec![PathBuf::from("/b/helper.dll"), PathBuf::from("/b/extra.asi")];
        let mut events = Vec::new();
        load_folders(vec![f1, f2], |_| Ok(()), |e| events.push(e));
        assert_eq!(
            events,
            vec![
                ModEvent::Loaded(PathBuf::from("/a/helper.dll")),
                ModEvent::Loaded(PathBuf::from("/a/vicehook.dll")),
                ModEvent::LeftToHost {
                    asi: PathBuf::from("/a/alpha.asi"),
                    host: PathBuf::from("/a/vicehook.dll"),
                },
                ModEvent::Loaded(PathBuf::from("/b/extra.asi")),
            ]
        );
    }

    #[test]
    fn loads_asi_directly_when_host_fails() {
        let f1 = vec![PathBuf::from("/a/alpha.asi"), PathBuf::from("/a/vicehook.dll")];
        let mut events = Vec::new();
        load_folders(
            vec![f1],
            |p| if p.ends_with("vicehook.dll") { Err(126) } else { Ok(()) },
            |e| events.push(e),
        );
        assert_eq!(
            events,
            vec![
                ModEvent::Failed(PathBuf::from("/a/vicehook.dll"), 126),
                ModEvent::Loaded(PathBuf::from("/a/alpha.asi")),
            ]
        );
    }

    #[test]
    fn mast_env_remove_error_203_maps_to_success_only_for_null_value() {
        assert!(should_treat_remove_env_as_ok(0, true, ERROR_ENVVAR_NOT_FOUND));
        assert!(!should_treat_remove_env_as_ok(1, true, ERROR_ENVVAR_NOT_FOUND));
        assert!(!should_treat_remove_env_as_ok(0, false, ERROR_ENVVAR_NOT_FOUND));
        assert!(!should_treat_remove_env_as_ok(0, true, 5));
    }

    #[test]
    fn env_import_dll_matching() {
        assert!(is_env_import_dll("kernel32.dll"));
        assert!(is_env_import_dll("api-ms-win-core-processenvironment-l1-1-0.dll"));
        assert!(!is_env_import_dll("ucrtbase.dll"));
        assert!(!is_env_import_dll("user32.dll"));
    }

    #[test]
    fn hayt_mods_env_parsing_is_case_insensitive() {
        for raw in ["1", "on", "ON", "true", "True", " 1 "] {
            assert!(is_mods_enabled(raw), "expected enabled for {raw:?}");
        }
        for raw in ["", "0", "off", "false", "no"] {
            assert!(!is_mods_enabled(raw), "expected disabled for {raw:?}");
        }
    }
}
