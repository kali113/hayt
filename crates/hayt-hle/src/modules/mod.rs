//! Implementations, one module per area of the console API.
//!
//! Adding an API: write an `extern "system"` function named exactly like
//! the import, then list it with `hle_export!` in the module's `module()`.
//! Run `hayt census` over your titles to see what is still missing.
//!
//! Planned areas (driven by census results, not by completeness):
//! `thread` (TLS callbacks for title threads), `xaudio2`.

#[cfg(any(windows, target_os = "macos"))]
pub use hayt_audio::apu;
pub use hayt_audio::{audio, dsp};
pub mod d3d12x;
pub mod display;
pub(crate) mod dscache;
pub(crate) mod dsstore;
#[cfg(any(windows, target_os = "macos"))]
pub mod dstorage;
pub(crate) mod dstorage_zlib;
#[cfg(windows)]
pub mod fidelityfx;
#[cfg(windows)]
pub mod files;
pub use hayt_input::{gameinput, title_controls};
pub mod kernel;
#[cfg(windows)]
pub mod lifecycle;
#[cfg(windows)]
pub mod media;
#[cfg(windows)]
pub mod net;
#[cfg(any(windows, target_os = "macos"))]
pub mod frame_waits;
pub mod sleep_direct;
pub mod read_stats;
pub mod rpcrt4;
pub mod speech;
pub mod storage;
pub mod xasync;
pub mod xg;
pub mod xgame;
pub mod xgameruntime;
pub mod xgamesave;
pub mod xgameui;
#[cfg(any(windows, target_os = "macos"))]
pub mod xmem;
pub mod xnetworking;
pub mod xpackage;
pub mod xstore;
pub mod xsystem;
pub mod xuser;

use std::sync::{Mutex, MutexGuard};

use crate::HleModule;

/// Locks `mutex`, taking the data even if a thread panicked holding it.
pub(crate) fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn all() -> Vec<HleModule> {
    crate::register_subsystem_hooks();
    let mut all = vec![
        kernel::module(),
        xgameruntime::module(),
        gameinput::module(),
        d3d12x::module(),
        audio::module(),
        dsp::module(),
        xg::module(),
    ];
    #[cfg(any(windows, target_os = "macos"))]
    all.push(apu::module());
    #[cfg(windows)]
    all.push(audio::silent::module());
    #[cfg(windows)]
    all.push(media::module());
    #[cfg(any(windows, target_os = "macos"))]
    all.push(dstorage::module());
    #[cfg(windows)]
    all.push(files::module());
    #[cfg(windows)]
    all.push(lifecycle::module());
    #[cfg(windows)]
    all.push(net::module());
    all.push(rpcrt4::module());
    #[cfg(windows)]
    all.push(xmem::module());
    #[cfg(windows)]
    all.push(xmem::virtual_free_module());
    #[cfg(windows)]
    all.push(xsystem::module());
    #[cfg(windows)]
    if fidelityfx::serving() {
        all.push(fidelityfx::module());
    }
    // macOS port, diagnostics: the title's waits counted by place (off unless asked for).
    #[cfg(any(windows, target_os = "macos"))]
    if frame_waits::on() {
        all.push(frame_waits::module());
    } else if sleep_direct::on() {
        // macOS port: the title's Sleep without Wine's yield (the counting module passes its own on).
        all.push(sleep_direct::module());
    }
    all
}
