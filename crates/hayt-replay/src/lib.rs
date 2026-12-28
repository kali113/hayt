//! One frame's host D3D12 work recorded and run again without the title, to
//! find out what it costs the GPU and to try changes on it in seconds
//! (docs/replay.md).
//!
//! [`record`] hooks the host's D3D12 objects (`hook`) and keeps what a frame
//! needs; `snap` writes one frame down; [`play`] runs it. `wire` is what a
//! capture holds, `pso` pipeline descriptions, `states` the states textures
//! are in, `edit` the experiments and lists cut into pieces, `gpu` D3D12
//! helpers, `plain` what needs no D3D12.
//!
//! The recorder is at the D3D12 boundary, below the host layer: whatever the
//! host layer does (its own passes, uploads, read-backs, the present's copy)
//! is in a capture as the calls it made, and nothing of the host layer is
//! needed to run them again. The host layer only says when the device was
//! made, what its objects are called and when a frame ends.

// Elsewhere than Windows only what its tests need is used.
#![cfg_attr(not(windows), allow(dead_code))]

#[cfg(target_os = "macos")]
extern crate windows_macos as windows;

mod edit;
#[cfg(any(windows, target_os = "macos"))]
mod gpu;
#[cfg(any(windows, target_os = "macos"))]
mod hook;
pub mod look;
mod plain;
#[cfg(windows)]
pub mod play;
#[cfg(any(windows, target_os = "macos"))]
mod pso;
#[cfg(any(windows, target_os = "macos"))]
pub mod record;
#[cfg(any(windows, target_os = "macos"))]
mod snap;
mod states;
mod wire;

/// Callbacks into `hayt-gpu` used during Windows replay (optional depth-write
/// suppression and shader retranslation), registered via `hayt_gpu::register_replay_hooks`.
#[cfg(any(windows, target_os = "macos"))]
#[derive(Clone, Copy)]
pub struct PlayHooks {
    pub replay_listed: fn(&str) -> bool,
    pub zero_write_mask: fn(i32, &mut [u8]) -> Option<u32>,
    pub retranslate_stages: fn(&[(&'static str, &[u8])]) -> Vec<(Result<Vec<u8>, String>, bool)>,
}

#[cfg(any(windows, target_os = "macos"))]
static PLAY_HOOKS: std::sync::OnceLock<PlayHooks> = std::sync::OnceLock::new();

#[cfg(any(windows, target_os = "macos"))]
pub fn register_play_hooks(hooks: PlayHooks) {
    let _ = PLAY_HOOKS.set(hooks);
}

#[cfg(any(windows, target_os = "macos"))]
pub(crate) fn play_hooks() -> Option<&'static PlayHooks> {
    PLAY_HOOKS.get()
}
