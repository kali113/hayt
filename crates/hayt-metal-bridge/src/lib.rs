//! Host Metal Unix bridge client, macOS input (DualSense, mouse look),
//! overlay panels, live controls, performance advisor, and HDR display policy.

use std::sync::OnceLock;

pub mod advisor;
#[cfg(any(windows, target_os = "macos"))]
pub mod bridge;
pub mod dualsense;
pub mod hdr;
pub mod live;
pub mod mast_native;
#[cfg(windows)]
pub mod mouse;
pub mod overlay;
#[cfg(any(windows, target_os = "macos"))]
pub mod pipeline_trace;

#[cfg(windows)]
pub use bridge::{
    pin_memory_range, promote_current_thread_precedence, promote_current_thread_qos,
    promote_current_thread_qos_rel,
};
#[cfg(windows)]
pub use mouse::{MetalMouse, metal_poll_mouse};

/// Whether `HAYT_GPU=metal` asks for the native Metal backend (read once).
pub fn metal_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("HAYT_GPU").is_ok_and(|v| v.eq_ignore_ascii_case("metal"));
        if on {
            tracing::info!("HAYT_GPU=metal: native Metal backend enabled (D3D12 host disabled)");
        }
        on
    })
}

/// AppKit window state observed by the Metal bridge for display-mode switching.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalDisplay {
    /// The main thread has observed the Metal layer's window.
    pub seen: bool,
    /// The window is currently in macOS native full screen.
    pub native: bool,
    /// A native full-screen transition is currently in flight.
    pub busy: bool,
    /// macOS offers native full screen for the window.
    pub capable: bool,
}

/// One connected macOS display as reported by [`metal_screens`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MetalScreen {
    /// `CGDirectDisplayID` (valid while connected).
    pub display_id: u32,
    /// `CGDisplayCreateUUIDFromDisplayID` (stable across reconnects and restarts).
    pub uuid: String,
    pub name: String,
    pub builtin: bool,
    /// Primary display (menu bar display in macOS arrangement).
    pub main: bool,
    /// Desktop coordinates in points: `(left, top, width, height)`.
    pub rect: (i32, i32, i32, i32),
    pub scale: f64,
    pub hz: f64,
    pub variable: bool,
}

/// Controls the AppKit side of display modes: `native` `Some(true)` enters macOS native
/// full screen, `Some(false)` leaves it; `bars` `Some(true)` hides menu bar and Dock while
/// Hayt is active, `Some(false)` restores them. Returns `None` before the Metal layer exists.
#[cfg(any(windows, target_os = "macos"))]
pub fn metal_display(native: Option<bool>, bars: Option<bool>) -> Option<MetalDisplay> {
    let b = bridge::active()?;
    let a = b.window_display(
        native.map_or(0, |on| 1 + u64::from(on)),
        bars.map_or(0, |hide| 1 + u64::from(hide)),
    )?;
    Some(MetalDisplay {
        seen: a.seen != 0,
        native: a.native_now != 0,
        busy: a.busy != 0,
        capable: a.capable != 0,
    })
}

/// Lists connected macOS displays and the display-change epoch counter. Works before the
/// Metal device or layer is created. Returns `None` when `HAYT_GPU=metal` is off or the
/// bridge cannot be loaded.
#[cfg(any(windows, target_os = "macos"))]
pub fn metal_screens() -> Option<(u64, Vec<MetalScreen>)> {
    if !metal_on() {
        return None;
    }
    let a = bridge::Bridge::screens(true)?;
    let n = (a.count as usize).min(a.screens.len());
    let list = a.screens[..n]
        .iter()
        .map(|s| MetalScreen {
            display_id: s.display_id as u32,
            uuid: bridge::text(&s.uuid),
            name: bridge::text(&s.name),
            builtin: s.builtin != 0,
            main: s.main != 0,
            rect: (
                s.x as u32 as i32,
                s.y as u32 as i32,
                s.width as u32 as i32,
                s.height as u32 as i32,
            ),
            scale: s.scale_milli as f64 / 1000.0,
            hz: s.refresh_milli as f64 / 1000.0,
            variable: s.variable != 0,
        })
        .collect();
    Some((a.epoch, list))
}

/// Queries only the display-change epoch counter (cheap enough for periodic polling).
#[cfg(any(windows, target_os = "macos"))]
pub fn metal_display_epoch() -> Option<u64> {
    if !metal_on() {
        return None;
    }
    bridge::Bridge::screens(false).map(|a| a.epoch)
}
