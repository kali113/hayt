//! Everything specific to the title: its container formats, build
//! identities, and the hooks we place in its code (located by per-build
//! offsets or byte-pattern signatures). What may and may not be stored here
//! is defined in docs/asset-policy.md.

#![cfg_attr(not(windows), allow(dead_code))]

pub mod cityhash;
pub mod gi_ultra;
pub mod handle_table;
pub mod hooks;
// What the byte-patched modules share.
#[cfg(any(windows, test))]
mod image;
// The title functions of mip streaming that name memory (`HAYT_MIPS_ON_CARD`).
pub mod mips;
#[cfg(any(windows, test))]
pub mod pad_audio;
#[cfg(any(windows, test))]
pub mod pad_map;
// The title's streaming pager's table (`HAYT_PAGER_ARENA`).
pub mod pager;
pub mod pipelines;
/// Keyboard key caps in place of the title's button pictures, from earlier GPL-3.0-or-later projects (see NOTICE).
pub mod prompts;
// The sections of a title profile, as subsystems read them.
pub mod profile;
#[cfg(windows)]
pub mod rain;
// Ray-traced reflections: cars and people from farther away, and nothing dropping in and out at the edge.
#[cfg(windows)]
pub mod rt_far_objects;
#[cfg(windows)]
pub mod rt_steady_objects;
pub mod sgd5;
#[cfg(windows)]
pub mod shadow_map;
pub mod shaderpack;
pub mod spin_fixes;
pub mod subrender;
#[cfg(windows)]
pub mod subrender_hooks;
pub mod tables;
pub mod title_fixes;
pub mod title_guards;
#[cfg(any(windows, test))]
pub mod vehicle_notch;
#[cfg(windows)]
pub mod weather;

/// What the layer knows of the title's package and code.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// RPF9 archive the title needs during startup, relative to its executable.
    pub startup_archive: &'static str,
    /// Turns off the title's hang watchdog (`HAYT_NO_HANG_WATCHDOG=1`):
    /// once a second it crashes the title on purpose if a registered
    /// thread's heartbeat is older than its limit, or the main thread has
    /// not finished a frame for 30 checks, which a world load streamed from
    /// slow storage and the first world frames outlast.
    pub hang_watchdog: &'static [CodePatch],
}

/// Bytes to replace at an RVA of the mapped image, applied only where the
/// original bytes are found there.
#[derive(Debug, Clone, Copy)]
pub struct CodePatch {
    pub rva: u32,
    pub original: &'static [u8],
    pub replacement: &'static [u8],
}

/// What the layer knows of the title's package and code.
pub const KNOWN_BUILD: KnownBuild = KnownBuild {
    startup_archive: "appdata0.rpf",
    // Each jump to the crash path made a two-byte NOP: after the heartbeat
    // comparison, and where each of the loop's two forms counts down its
    // 30 checks without a finished frame.
    hang_watchdog: &[
        CodePatch {
            rva: 0x2215bdc,
            original: &[0x73, 0x2e],
            replacement: &[0x66, 0x90],
        },
        CodePatch {
            rva: 0x2215c70,
            original: &[0x74, 0x04],
            replacement: &[0x66, 0x90],
        },
        CodePatch {
            rva: 0x2215d84,
            original: &[0x74, 0x04],
            replacement: &[0x66, 0x90],
        },
    ],
};

