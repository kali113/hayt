//! mac: `HAYT_ALPHA_LIGHT=0|<scale>` (off when unset): the ray-traced
//! alpha light volume cleared or scaled after the program that writes it
//! last in a frame.
//!
//! The title lights its see-through surfaces and its fog from a 32x16x64
//! R11G11B10_FLOAT volume of ray-traced radiance (written by the alpha
//! shading program, filtered by a variance filter and written again by a
//! spatial filter).
//! With the BVH never built every ray misses and takes the sky probe, so
//! indoor froxels hold open-sky light and the fog lays a bright veil over
//! rooms. In a replay of capture-8 with the volume zeroed the room's
//! darkest 1 %/5 % went from 33/38 to 8/10; glass, hair and the plastic
//! holder looked right.
//! Leaving the writers out is not enough: the volume then keeps an earlier
//! frame's light.
//!
//! With the switch on, right after each dispatch of the spatial filter
//! (direct or indirect) a pass of ours clears the volume it wrote (`0`) or
//! multiplies every texel by `<scale>` (`0.25`), through a 32-bit integer
//! view of its host texture (`crate::alpha_light_set::SOURCE`). The volume
//! is found as `crate::ambient` finds its images: the place the program's
//! used-resource list names (`alpha_light_set::VOLUME`), viewed through the
//! table the title bound. A texture that is not a 3-D R11G11B10_FLOAT one
//! with such a view is left alone (said once).
//!
//! shortcut: stands in for rays that hit; the real fix is the BVH builder
//!. Alpha surfaces lose the volume's ambient light
//! (all of it with `0`).

use std::sync::{Mutex, OnceLock};

use crate::alpha_light_set as set;

pub(crate) use set::VOLUME;

const NAME: &str = "HAYT_ALPHA_LIGHT";

/// The mode asked for, read once; `None` is off.
pub(crate) fn mode() -> Option<set::Mode> {
    static MODE: OnceLock<Option<set::Mode>> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var(NAME).ok();
        let (mode, understood) = set::mode(value.as_deref());
        if !understood {
            tracing::warn!(
                value = value.as_deref().unwrap_or_default(),
                "{NAME} takes 0 (clear) or a scale above 0 (0.25): the volume is left alone"
            );
        }
        mode
    })
}

/// Says what is on, once, when the host device is ready.
pub(crate) fn announce() {
    if let Some(mode) = mode() {
        tracing::info!("{}", set::start_line(mode));
    }
}

/// The containers seen so far of the program the pass follows, by their
/// hash as logged (one, or a handful).
static FOLLOWED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// The title passed the shader container `container` of `stage` for the
/// first time, `hash` as logged: remembered if it is the program the pass
/// follows. Nothing while the switch is off.
pub(crate) fn note_program(stage: &str, hash: &str, container: &[u8]) {
    if mode().is_none() || !set::follows(stage, container) {
        return;
    }
    tracing::info!(hash, "{NAME}: the volume is cleared or scaled after this program (CS_SpatialFilterAlpha)");
    FOLLOWED.lock().unwrap_or_else(|e| e.into_inner()).push(hash.to_owned());
}

/// Whether a title pipeline of the shaders with these hashes is one the
/// pass follows (never while the switch is off).
pub(crate) fn follows<'a>(mut hashes: impl Iterator<Item = &'a str>) -> bool {
    if mode().is_none() {
        return false;
    }
    let followed = FOLLOWED.lock().unwrap_or_else(|e| e.into_inner());
    !followed.is_empty() && hashes.any(|hash| followed.iter().any(|h| h == hash))
}







#[cfg(test)]
mod tests {
    /// The pass compiles with the system's compiler and the host takes it.
    #[test]
    fn alpha_light_pass_builds() {
        let Some(host) = crate::host::host() else {
            return;
        };
        super::make(host).expect("the alpha light pass");
    }
}
