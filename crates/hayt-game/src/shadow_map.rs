//! The sun's shadows keep their full-size map (`HAYT_SHADOW_FULL_MAP`, on unless `0`).
//!
//! In some scenes, and just after the world is entered, the title switches to a sun shadow map of half the size
//! (2048 to 1024 at High), for visibly blocky shadows. The map of the full size is there in any case; here the
//! title's question whether to use the half-size one is always answered no. Drawing shadows into the larger map
//! costs the GPU more in those scenes; how much is not measured on a Mac.
//!
//! Adapted from Tequila (https://github.com/recompdev/tequila, GPL-3.0-or-later; see NOTICE), whose
//! `native/crates/tequila-pc/src/engine/csm_tuning.rs` has it from Peacerabbit's `lmb-sun-shadow-fix`
//! (GPL-3.0-or-later). Changed for Hayt: this one part alone. Not run in the game.

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

/// `use_half_size_map(manager) -> byte`: push rsi, rdi ; sub rsp, 58h.
const HALF_SIZE: usize = 0x328_2450;
const HALF_SIZE_ENTRY: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xEC, 0x58];

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

extern "system" fn full_size(manager: *const c_void) -> u8 {
    // SAFETY: `install` stored the trampoline of the function of this signature.
    let title: extern "system" fn(*const c_void) -> u8 = unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
    // The title's function runs as before, for what else it does.
    let _ = title(manager);
    0
}

/// # Safety
/// `base` is the mapped title image; no title thread runs yet.
pub unsafe fn install(base: usize) {
    if !crate::image::wanted("HAYT_SHADOW_FULL_MAP") {
        return;
    }
    // SAFETY: the entry's bytes are compared first; whole instructions with nothing relative in them.
    match unsafe {
        hayt_loader::detour::detour(base + HALF_SIZE, &HALF_SIZE_ENTRY, &[], full_size as *const () as usize, &ORIGINAL)
    } {
        Ok(()) => println!("shadow map     the sun's stays at full size"),
        Err(why) => println!("shadow map     left as the title has it: {why}"),
    }
}
