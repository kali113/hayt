//! Console audio subsystem (`audio`, `apu`, `dsp`, and silent WASAPI endpoint).
//!
//! Runtime callbacks into `hayt-hle` (`sleep_direct`, `xmem`, and host DLL
//! lookup for `CoCreateInstance`) are registered via [`register_hooks`] at HLE
//! initialization so `hayt-audio` stays decoupled from `hayt-hle`.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;

#[cfg(any(windows, target_os = "macos"))]
pub mod apu;
pub mod audio;
pub mod dsp;

/// Callbacks into `hayt-hle` supplied once during runtime startup.
#[derive(Clone, Copy)]
pub struct AudioHooks {
    /// Marks the calling thread as an audio worker for `HAYT_SLEEP_DIRECT`.
    pub mark_audio_thread: fn(),
    /// Whether `HAYT_SLEEP_DIRECT` is active.
    pub sleep_direct_on: fn() -> bool,
    /// Sleeps `ms` milliseconds via `sleep_direct::sleep`.
    pub sleep_direct_sleep: fn(u32),
    /// Reports an APU heap allocator refusal into the crash log.
    pub report_allocator_refusal: fn(usize),
    /// Resolves a host Windows DLL export address for `CoCreateInstance` passthrough.
    pub host_function: fn(&str, &str) -> Option<usize>,
}

static HOOKS: OnceLock<AudioHooks> = OnceLock::new();

/// Registers runtime hooks provided by `hayt-hle`.
pub fn register_hooks(hooks: AudioHooks) {
    let _ = HOOKS.set(hooks);
}

#[cfg(any(windows, target_os = "macos"))]
pub(crate) fn mark_audio_thread() {
    if let Some(h) = HOOKS.get() {
        (h.mark_audio_thread)();
    }
}

#[cfg(windows)]
pub(crate) fn sleep_direct_on() -> bool {
    HOOKS.get().is_some_and(|h| (h.sleep_direct_on)())
}

#[cfg(windows)]
pub(crate) fn sleep_direct_sleep(ms: u32) {
    if let Some(h) = HOOKS.get() {
        (h.sleep_direct_sleep)(ms);
    } else {
        std::thread::sleep(std::time::Duration::from_millis(u64::from(ms)));
    }
}

#[cfg(windows)]
pub(crate) fn report_allocator_refusal(len_bytes: usize) {
    if let Some(h) = HOOKS.get() {
        (h.report_allocator_refusal)(len_bytes);
    }
}

#[cfg(windows)]
pub(crate) fn host_function(dll: &str, name: &str) -> Option<usize> {
    HOOKS.get().and_then(|h| (h.host_function)(dll, name))
}

/// Resolves a host function by DLL and export name via the registered HLE hook.
#[cfg(windows)]
macro_rules! host {
    ($dll:literal, $name:literal: $ty:ty) => {{
        static ADDRESS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let address = *ADDRESS.get_or_init(|| {
            $crate::host_function($dll, $name)
                .unwrap_or_else(|| panic!("the host lacks {}!{}", $dll, $name))
        });
        // SAFETY: the host exports this function with this signature.
        unsafe { std::mem::transmute::<usize, $ty>(address) }
    }};
}
#[cfg(windows)]
pub(crate) use host;
