//! While aiming, and for a moment after a scope is let go, the title selects
//! what to draw farther out than usual, and frames take much longer. The extra
//! range is left out; the camera's angle and the controls are as before.
//! `HAYT_AIM_RANGE=0` keeps the title's own.
//!
//! Adapted from Tequila (GPL-3.0-or-later), after Rum and PengVIn (see NOTICE).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::Site;
#[cfg(windows)]
use super::Title;

/// `vmovss [rip+..], xmm0`: the extra margin, stored.
const MARGIN: Site = Site { at: 0x3E5_7433, bytes: &[0xC5, 0xFA, 0x11, 0x05, 0xCD, 0x23, 0xE1, 0x02] };
/// The call that gives the scale of the selection for an angle of view.
const ASKS: Site = Site { at: 0x3E5_7405, bytes: &[0xE8, 0x56, 0x0F, 0x44, 0xFF] };
const SCALE: usize = 0x329_8360;
/// 1 while the player aims (u8).
const AIMS: usize = 0x98D_7819;

const IDLE: u64 = 0;
const AIMING: u64 = u64::MAX;
/// For so long after aiming the range stays short.
const RETURN_US: u64 = 400_000;

/// The scale to use where the title's is `own`, at `now` microseconds. `state`
/// is idle, aiming, or the time the return ends.
fn scale(state: &AtomicU64, aim: u8, fov: f32, own: f32, now: u64) -> f32 {
    let usable = fov.is_finite() && own.is_finite() && own > 1.0;
    let next = |old: u64| match aim {
        1 => AIMING,
        0 if usable && old == AIMING => now + RETURN_US,
        0 if usable && now < old => old,
        _ => IDLE,
    };
    let (Ok(old) | Err(old)) = state.fetch_update(Relaxed, Relaxed, |old| Some(next(old)));
    if next(old) != IDLE && own > 1.0 { 1.0 } else { own }
}

#[cfg(windows)]
static BASE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(windows)]
extern "system" fn asked(fov: f32) -> f32 {
    static STATE: AtomicU64 = AtomicU64::new(IDLE);
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let base = BASE.load(Relaxed);
    // SAFETY: the function that was called here, and a byte of the image's
    // data; both inside the image whose code was compared.
    let (own, aim) = unsafe {
        let title: extern "system" fn(f32) -> f32 = std::mem::transmute(base + SCALE);
        (title(fov), ((base + AIMS) as *const u8).read_volatile())
    };
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64;
    scale(&STATE, aim, fov, own, now)
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    if !super::wanted(std::env::var("HAYT_AIM_RANGE").ok().as_deref()) {
        return Ok(());
    }
    // SAFETY: by contract.
    unsafe { title.compare(&[&MARGIN, &ASKS]) }?;
    title.address(SCALE, 1)?;
    title.address(AIMS, 1)?;
    BASE.store(title.base, Relaxed);
    // SAFETY: whole instructions, compared above: a store that is left out and
    // a direct call of a function with this signature.
    unsafe {
        title.together(|edits| {
            edits.patch(MARGIN.at, &[0x90; 8])?;
            edits.call(ASKS.at, asked as *const () as usize)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_while_aiming_and_for_a_moment_after() {
        let state = AtomicU64::new(IDLE);
        let at = |aim, own, now| scale(&state, aim, 35.0, own, now);
        assert_eq!(at(0, 1.31, 0), 1.31);
        assert_eq!(at(1, 1.31, 1), 1.0);
        assert_eq!(at(0, 2.59, 10_000), 1.0);
        assert_eq!(at(1, 1.20, 210_000), 1.0);
        assert_eq!(at(0, 1.31, 310_000), 1.0);
        assert_eq!(at(0, 1.31, 709_999), 1.0);
        assert_eq!(at(0, 1.31, 710_000), 1.31);
        assert_eq!(at(1, 2.59, 800_000), 1.0);
        assert_eq!(at(2, 1.31, 800_001), 1.31);
        assert_eq!(at(0, 0.8, 900_000), 0.8);
    }

    #[test]
    fn the_call_is_of_the_function_asked() {
        let to = i32::from_le_bytes(ASKS.bytes[1..].try_into().unwrap());
        assert_eq!((ASKS.at + 5).checked_add_signed(to as isize), Some(SCALE));
    }

    #[cfg(windows)]
    #[test]
    fn goes_only_into_the_code_it_was_written_for() {
        use crate::title_guards::testing::Image;
        let sites = [&MARGIN, &ASKS];
        let image = Image::new(&sites);
        image.refuses_other_code(&sites, place);
        // SAFETY: the test's own image, of which nothing runs.
        unsafe { place(image.title()) }.unwrap();
    }
}
