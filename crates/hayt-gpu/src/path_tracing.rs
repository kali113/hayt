//! Path tracing in stages (`HAYT_PATH_TRACING`, a picture setting of the player's). Stage 1, `sun`: the sun's
//! shadows are traced.
//!
//! The title's tiled programs (`CS_ShadowRenderTiled*`) write a screen-sized mask of how much of the sun or the
//! moon reaches each texel, from its cascaded shadow maps. Ahead of the next program's dispatch one ray a texel
//! goes towards the light through the near top level, and where it is blocked the mask is darkened. Elsewhere the
//! title's value stays, so leaves, fences and clouds keep their shadows.
//!
//! The title's places are Tequila's (https://github.com/recompdev/tequila, GPL-3.0-or-later; see NOTICE;
//! `engine/pt/sites.rs`, `engine/pt/frontdoor.rs`), which has them from larp-more-better. Changed for Hayt.
//! **Not run in the game.**
//!
//! What it assumes, on top of `crate::contact_shadows`': the mask is the image the title's lighting binds, its
//! programs run next to each other, and the light's direction points towards it.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::contact_shadows::{constants, groups, read, view};
use crate::metal::texture::MetalTexture;

/// The supported build's sun shadow mask, main depth and light direction, and an instruction that addresses each.
const SUN_MASK: usize = 0x84D_CC30;
const DEPTH: usize = 0x766_5BC0;
const DIRECTION: usize = 0x861_7F90;
const GUARDS: [(usize, [u8; 7]); 2] = [
    (0x1D_9830, [0x48, 0x8B, 0x05, 0xF9, 0x33, 0x30, 0x08]),
    (0x1ED_BB9C, [0x4C, 0x8B, 0x05, 0x1D, 0xA0, 0x78, 0x05]),
];
const DIRECTION_GUARD: (usize, [u8; 8]) = (0x533_9370, [0xC5, 0xF8, 0x28, 0x05, 0x18, 0xEC, 0x2D, 0x03]);
/// How far a ray goes towards the light, in metres.
const REACH: f32 = 200.0;
/// The instances that cast the sun's shadows: Tequila's.
const CASTERS: u32 = 0xE5;
/// The start of the names of the programs that write the mask.
const PROGRAM: &[u8] = b"CS_ShadowRenderTiled";

static TITLE: AtomicUsize = AtomicUsize::new(0);
/// The mask was written and has not been traced over.
static WRITTEN: AtomicBool = AtomicBool::new(false);
/// The hashes of the programs that write it.
static FOLLOWED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Whether the sun's shadows are traced: asked for, with hardware rays.
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("HAYT_PATH_TRACING").is_ok_and(|v| v.trim() == "sun") && crate::mac_switches::metal_rt()
    })
}

/// Tells the pass where the title is mapped. Another build's bytes leave it out.
///
/// # Safety
/// `base` is the mapped title image, which stays mapped.
pub unsafe fn title_at(base: usize) {
    if !on() {
        return;
    }
    // Contact shadows switched off leave their own check out, and the camera is read through it.
    let camera = crate::contact_shadows::TITLE.load(Ordering::Acquire) == base;
    let known = GUARDS.iter().all(|(rva, code)| read::<[u8; 7]>(base + rva) == Some(*code))
        && read::<[u8; 8]>(base + DIRECTION_GUARD.0) == Some(DIRECTION_GUARD.1);
    if known && camera {
        TITLE.store(base, Ordering::Release);
        println!("path tracing   stage 1: traced sun shadows");
    } else {
        println!("path tracing   left out: needs the build it was written for and contact shadows on");
    }
}

pub(crate) fn note_program(hash: &str, container: &[u8]) {
    if on() && container.windows(PROGRAM.len()).any(|w| w == PROGRAM) {
        tracing::info!(hash, "path tracing: a program that writes the sun's shadow mask");
        FOLLOWED.lock().unwrap_or_else(|e| e.into_inner()).push(hash.to_owned());
    }
}

pub(crate) fn follows<'a>(mut hashes: impl Iterator<Item = &'a str>) -> bool {
    if !on() {
        return false;
    }
    let followed = FOLLOWED.lock().unwrap_or_else(|e| e.into_inner());
    hashes.any(|hash| followed.iter().any(|h| h == hash))
}

/// A program that writes the mask was dispatched.
pub(crate) fn mask_written() {
    WRITTEN.store(true, Ordering::Release);
}

pub(crate) fn waiting() -> bool {
    WRITTEN.load(Ordering::Acquire)
}

/// The Metal texture of one of the title's render targets, whose pointer is at `at`.
fn target(at: usize) -> Option<Arc<MetalTexture>> {
    let target: usize = read(at).filter(|t| *t != 0)?;
    let texture: usize = read(target + 8).filter(|t| *t != 0)?;
    let resource = read::<usize>(texture + 0x20).filter(|r| *r != 0)? as *const crate::object::Object;
    // Only an object the layer itself made is looked into.
    if !crate::resource::is_resource(resource) {
        return None;
    }
    crate::metal::texture::texture(resource)
}

/// Traces over the mask that was written. Gives the structure to be kept until the list has run.
pub(crate) fn sun(
    stream: &mut crate::metal::Stream,
    keep: &mut Vec<Arc<MetalTexture>>,
) -> Option<crate::metal::rt::Kept> {
    use crate::metal::texture::kind;
    WRITTEN.store(false, Ordering::Release);
    let base = TITLE.load(Ordering::Acquire);
    if base == 0 {
        return None;
    }
    let (lens, top) = view()?;
    let to_sun: [f32; 3] = read(base + DIRECTION)?;
    if !(0.98..1.02).contains(&to_sun.iter().map(|v| v * v).sum::<f32>()) {
        return None;
    }
    let mask = target(base + SUN_MASK)?;
    if mask.kind != kind::TWO && mask.kind != kind::TWO_ARRAY {
        return None;
    }
    let depth = target(base + DEPTH)
        .filter(|d| crate::metal::format::has_depth(d.format) && (d.width, d.height) == (mask.width, mask.height))?;
    let mask_view = mask.view((mask.format, kind::TWO, 0, 1, 0, 1, 0))?.handle;
    let depth_view = depth.view((depth.format, kind::TWO, 0, 1, 0, 1, 0))?.handle;
    let (header, _, held) = crate::metal::rt::traced(Some(top), 0, false)?;
    let held = held?;
    let size = [mask.width, mask.height];
    let mut bytes = constants(&lens, size, 0, header, to_sun);
    // The rays' length stands where the contact shadows have their radius.
    bytes[56..60].copy_from_slice(&REACH.to_le_bytes());
    bytes[76..80].copy_from_slice(&CASTERS.to_le_bytes());
    stream.ambient(10, mask_view, depth_view, 0, groups(size), &bytes);
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| tracing::info!(?size, format = mask.format, "path tracing: first sun shadows traced"));
    keep.push(mask);
    keep.push(depth);
    Some(held)
}
