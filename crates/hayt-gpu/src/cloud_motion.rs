//! Contains parts of HybridMac by bobaknabe, https://github.com/TheHandsomeShr3k/HybridMac
//! (changed for Hayt).
//!
//! mac: `HAYT_CLOUD_MOTION` (on; `0` off): clouds near the camera tell the upscaler where they were.
//!
//! A title's motion picture takes the sky for endlessly far away, clouds included, so an upscaler that gathers pictures
//! over time cannot follow a cloud the camera flies past, and the noise of the cloud comes through. A title that marches
//! rays through its clouds in a smaller picture may keep, for its own use, where each point of them was in the picture before.
//!
//! The program that lays such clouds over the picture is looked for among those the title passes, by what it does
//! (`crate::cloud_program`), each time a program is translated or its translation is read. Exactly one must fit. With none,
//! or with a second one, every picture is made as without this, which is said once.
//!
//! Its table holds that motion (a float texture: across and down in parts of the picture, then the distance) and the light
//! the cloud lets through (at the same size). Behind each dispatch of the program both are handed to the library, which
//! keeps what the upscaler needs (bridge/metal/cloud-motion.h) and says every few minutes in how many pictures it did.
//! None of the title's textures is written, and a program that reads something else there changes nothing (said once).
//!
//! Every Apple family and both of the bridge's command paths. Its authors looked at it on one chip (M5 Pro) and put its
//! cost at about 0.1 ms a picture; not measured here.

// The callers are the Windows build's; the native build runs the tests.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) const NAME: &str = "HAYT_CLOUD_MOTION";

/// The program and where its table holds the two textures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Place {
    /// The program's logged hash.
    pub program: String,
    /// The root parameter of the table.
    pub slot: u8,
    /// Dwords into the table: the clouds' motion, and the light they let through.
    pub motion: u32,
    pub light: u32,
}

/// Whether it is asked for, read once: unless `0`.
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| wanted(std::env::var(NAME).ok().as_deref()))
}

fn wanted(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// Where the lines of the programs go: the launcher's log has them.
const LOG: &str = "hayt_gpu::pipeline";

/// What has been found among the title's programs.
struct Search {
    found: OnceLock<Place>,
    /// A second program fits as well: which one is meant cannot be told.
    two: AtomicBool,
}

/// What one more program that fits means.
#[derive(Debug, PartialEq, Eq)]
enum Fits {
    First,
    /// The same one, translated or read once more.
    Again,
    /// Another one: from here on none is followed.
    Second,
}

impl Search {
    const fn new() -> Search {
        Search { found: OnceLock::new(), two: AtomicBool::new(false) }
    }

    fn take(&self, place: Place) -> Fits {
        let mut first = false;
        let held = self.found.get_or_init(|| {
            first = true;
            place.clone()
        });
        match (first, *held == place) {
            (true, _) => Fits::First,
            (_, true) => Fits::Again,
            _ => {
                self.two.store(true, Ordering::Relaxed);
                Fits::Second
            }
        }
    }

    /// The one program found, as long as it is the only one.
    fn place(&self) -> Option<&Place> {
        self.found.get().filter(|_| !self.two.load(Ordering::Relaxed))
    }
}

static SEARCH: Search = Search::new();

/// The place to follow; `None` is off, or nothing found, or more than one.
pub(crate) fn place() -> Option<&'static Place> {
    SEARCH.place().filter(|_| on())
}

/// A program of the title, as it is translated or its translation is read: whether it is the one looked for.
#[cfg(windows)]
pub(crate) fn note_program(container: &[u8], program: &hayt_shader::NativeProgram) {
    if !on() {
        return;
    }
    let Some(at) = crate::cloud_program::lays_clouds(program) else { return };
    let hash = blake3::hash(container).to_hex()[..16].to_owned();
    match SEARCH.take(Place { program: hash.clone(), slot: at.slot, motion: at.motion, light: at.light }) {
        Fits::First => tracing::info!(target: LOG, hash, "{NAME}: found the program that lays the clouds over the picture; their motion is kept for the upscaler"),
        Fits::Again => {}
        Fits::Second => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(target: LOG, hash, "{NAME}: a second program looks like the one that lays the clouds over the picture: off, the upscaler gets the title's motion"));
        }
    }
}

/// What the program found reads at its two places, said once for good and once for bad.
#[cfg(windows)]
pub(crate) fn said(good: bool, motion: Option<(u32, u32, u64)>, light: Option<(u32, u32, u64)>) {
    static SAID: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
    if SAID[usize::from(good)].load(Ordering::Relaxed) || SAID[usize::from(good)].swap(true, Ordering::Relaxed) {
        return;
    }
    if good {
        tracing::info!(target: LOG, ?motion, ?light, "{NAME}: the clouds' motion and the light they let through (width, height, format)");
    } else {
        tracing::warn!(target: LOG, ?motion, ?light, "{NAME}: the program reads something else there (width, height, format): left alone while it does");
    }
}

/// Whether a texture seen in `format` can hold the clouds' motion: four numbers, and more than eight bits of each.
#[cfg(windows)]
pub(crate) fn holds_motion(format: u64) -> bool {
    use crate::metal::format::mtl::*;
    matches!(format, RGBA16_FLOAT | RGBA32_FLOAT)
}

/// The same of the light they let through: anything a shader reads as numbers from 0 to 1.
#[cfg(windows)]
pub(crate) fn holds_light(format: u64) -> bool {
    use crate::metal::format::mtl::*;
    matches!(
        format,
        R8_UNORM | R16_UNORM | R16_FLOAT | R32_FLOAT | RGBA8_UNORM | BGRA8_UNORM | RGB10A2_UNORM | RG11B10_FLOAT | RGB9E5_FLOAT | RGBA16_UNORM | RGBA16_FLOAT | RGBA32_FLOAT
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn on_unless_told_not_to() {
        assert!(wanted(None) && wanted(Some("")) && wanted(Some("1")) && !wanted(Some("0")) && !wanted(Some(" 0 ")));
    }

    #[test]
    fn one_program_is_followed_and_two_are_none() {
        let place = |program: &str| Place { program: program.to_owned(), slot: 1, motion: 16, light: 8 };
        let search = Search::new();
        assert_eq!(search.place(), None);
        assert_eq!(search.take(place("00aa")), Fits::First);
        assert_eq!(search.take(place("00aa")), Fits::Again);
        assert_eq!(search.place(), Some(&place("00aa")));
        // Which of two is meant cannot be told, also when the first comes by again.
        assert_eq!(search.take(place("00bb")), Fits::Second);
        assert_eq!(search.place(), None);
        assert_eq!(search.take(place("00aa")), Fits::Again);
        assert_eq!(search.place(), None);
    }

    #[cfg(windows)]
    #[test]
    fn only_textures_that_can_hold_them_are_taken() {
        use crate::metal::format::mtl;
        assert!(holds_motion(mtl::RGBA16_FLOAT) && holds_motion(mtl::RGBA32_FLOAT));
        assert!([mtl::INVALID, mtl::RG16_FLOAT, mtl::RGBA8_UNORM, mtl::RGBA16_UINT, mtl::DEPTH32_FLOAT].iter().all(|f| !holds_motion(*f)));
        assert!([mtl::RG11B10_FLOAT, mtl::RGB9E5_FLOAT, mtl::RGBA16_FLOAT, mtl::R8_UNORM].iter().all(|f| holds_light(*f)));
        assert!([mtl::INVALID, mtl::R32_UINT, mtl::RGBA8_UINT, mtl::DEPTH32_FLOAT].iter().all(|f| !holds_light(*f)));
    }
}
