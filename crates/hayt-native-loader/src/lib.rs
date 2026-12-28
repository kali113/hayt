//! The native macOS path: map a title's PE image into a macOS process with
//! no Windows loader and no Wine, bind its imports against `hayt-hle`,
//! and run it.
//!
//! * [`image`] maps, relocates and protects an image;
//! * [`teb`], [`guest`] and [`run`] run the title's recompiled code (`hayt-recomp`,
//!   loaded through `hayt-rt`) in the arm64 process: the TEB, static TLS, and
//!   calls into guest code;
//! * [`dll`] loads the title's own DLLs.
//!
//! `docs/native-host.md` explains the design and the interfaces other
//! components (the Metal backend, the recompiler) code against.

#![cfg(target_os = "macos")]

#[cfg(not(target_arch = "aarch64"))]
compile_error!(
    "the macOS host is a native arm64 build only: build without --target x86_64-apple-darwin (Rosetta support was removed, #196)"
);

pub mod dll;
mod image;
pub mod seh;

pub use image::{NativeImage, TlsTemplate};

mod run;
pub mod guest;
pub mod teb;
pub mod threadctl;

pub use guest::{call_win64, exit_title_thread, is_title_code};

pub const DLL_PROCESS_DETACH: u32 = 0;
pub const DLL_PROCESS_ATTACH: u32 = 1;
pub const DLL_THREAD_ATTACH: u32 = 2;
pub const DLL_THREAD_DETACH: u32 = 3;

/// Who provides a bound import.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Provenance {
    Hle,
    Host,
    Title,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolution {
    Found {
        address: usize,
        provenance: Provenance,
    },
    Missing,
}

/// Supplies an address for each `dll!symbol` the title imports.
pub trait ImportResolver {
    fn resolve(&self, dll: &str, symbol: &hayt_pe::ImportSymbol) -> Resolution;
}

/// What loading the title's images cost, recorded before it starts.
pub mod load_time {
    use std::sync::atomic::{AtomicU64, Ordering};

    pub struct Totals<const N: usize> {
        _name: &'static str,
        _labels: [&'static str; N],
        slots: [AtomicU64; N],
    }

    impl<const N: usize> Totals<N> {
        pub const fn new(name: &'static str, labels: [&'static str; N]) -> Self {
            Self {
                _name: name,
                _labels: labels,
                slots: [const { AtomicU64::new(0) }; N],
            }
        }

        pub fn add(&self, slot: usize, val: u64) {
            if let Some(s) = self.slots.get(slot) {
                s.fetch_add(val, Ordering::Relaxed);
            }
        }

        pub fn get(&self, slot: usize) -> u64 {
            self.slots
                .get(slot)
                .map_or(0, |s| s.load(Ordering::Relaxed))
        }

        pub fn timed<T>(&self, slot: usize, f: impl FnOnce() -> T) -> T {
            let start = std::time::Instant::now();
            let out = f();
            self.add(slot, start.elapsed().as_millis() as u64);
            out
        }
    }

    pub static TOTALS: Totals<5> = Totals::new(
        "load time",
        [
            "read_ms",
            "hash_ms",
            "sections_ms",
            "imports_ms",
            "total_ms",
        ],
    );
    pub const READ: usize = 0;
    pub const HASH: usize = 1;
    pub const SECTIONS: usize = 2;
    pub const IMPORTS: usize = 3;
    pub const TOTAL: usize = 4;
}

/// The arm64 host has no bridge frames to walk: callers of title code are not known.
pub mod dump {
    pub(crate) use super::read_checked;

    pub fn caller_chain() -> Vec<usize> {
        Vec::new()
    }
}

/// A qword at `at`, if the kernel says it can be read.
pub(crate) fn read_checked(at: usize) -> Option<usize> {
    unsafe extern "C" {
        static mach_task_self_: u32;
        fn mach_vm_read_overwrite(task: u32, address: u64, size: u64, data: u64, out: *mut u64) -> i32;
    }
    let (mut v, mut got) = (0usize, 0u64);
    // SAFETY: `v` is 8 writable bytes; the kernel checks the source.
    let r = unsafe { mach_vm_read_overwrite(mach_task_self_, at as u64, 8, &raw mut v as u64, &mut got) };
    (r == 0 && got == 8).then_some(v)
}

pub use run::{
    attach, attach_dll, disable_thread_calls, register_dll_thread_notices,
    register_thread_callbacks, run_entry, run_entry_with, spawn_title_thread,
    spawn_title_thread_with,
};
