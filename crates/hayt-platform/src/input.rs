//! Keyboard and controller state of a host that reads them itself (the native macOS program). Nothing is
//! registered in any other program, and then there is no input here.

use std::sync::OnceLock;

/// A controller's state. `buttons` bit `n` is the `n`th of: menu, view, A, B, X, Y, up, down, left, right, left
/// shoulder, right shoulder, left stick, right stick. Sticks are -1..1, up positive; triggers 0..1.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Pad {
    pub buttons: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_x: f32,
    pub left_y: f32,
    pub right_x: f32,
    pub right_y: f32,
}

/// Where the state comes from.
#[derive(Clone, Copy)]
pub struct Source {
    /// Keys held down, as `(Windows virtual key, scan code)`.
    pub keys: fn() -> Vec<(u8, u32)>,
    /// The controller in slot `n`, `None` when there is none.
    pub pad: fn(usize) -> Option<Pad>,
}

static SOURCE: OnceLock<Source> = OnceLock::new();

/// Registers the program's input. The first call counts.
pub fn set_source(source: Source) {
    let _ = SOURCE.set(source);
}

#[must_use]
pub fn keys() -> Vec<(u8, u32)> {
    SOURCE.get().map_or_else(Vec::new, |s| (s.keys)())
}

#[must_use]
pub fn pad(slot: usize) -> Option<Pad> {
    SOURCE.get().and_then(|s| (s.pad)(slot))
}
