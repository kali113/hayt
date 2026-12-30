//! mac: the title's own mask of the sun's shadow, kept for the made frames (`bridge/metal/fg-sun.h`), which take
//! the car's shadow from it. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//!
//! The title works out, once a frame and for each pixel it renders, how much of the sun arrives there: the
//! `CS_ShadowRenderTiled*` programs, one for each kind of screen tile, all write the same image. It is copied after
//! the last of them of a run, before the title may use its memory for something else. In a build of the title with
//! other programs nothing is copied and made frames are as they were.

use std::sync::OnceLock;

/// The programs that write the mask, by their hashes.
const PROGRAMS: [&str; 16] = [
    "191ecaed66eea3b1", // Cascades
    "be6ce5d849d51127", // CascadesCB
    "ab5455fc6abb804f", // CascadesAlpha
    "922e1d0ee1e19a85", // CascadesAlphaCB
    "ce79e9eba7ae0348", // CascadesPPPC
    "20b78ee12ecdb57d", // CascadesCBPPPC
    "d7db57731ada919b", // CascadesAlphaPPPC
    "f133e35efed2a48a", // CascadesAlphaCBPPPC
    "65de113e23fa4fdd", // Misc
    "804b342cb4b9d1e9", // MiscCB
    "31d703207b51549a", // MiscAlpha
    "240cb516c1af0bc3", // MiscHair
    "1d44a723bdebbf27", // MiscHairAlpha
    "466ec41d3f9d24c0", // MiscPPPC
    "56f3bf2d9388e5a7", // MiscCBPPPC
    "fa0bd10a35bfef3c", // MiscAlphaPPPC
];

/// Where they write it: compute root parameter and place in its table, in dwords.
pub(crate) const MASK: (u8, u32) = (0, 504);

/// The bridge's mode of a texture clear that keeps a copy of the texture in place of clearing it (`FG_SUN_KEEP`).
pub(crate) const KEEP: u64 = 11;

/// Only frame generation reads the copy.
fn wanted(frame_generation: Option<&str>) -> bool {
    frame_generation.map(str::trim) != Some("0")
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| wanted(std::env::var("HAYT_METALFX_FG").ok().as_deref()))
}

/// Whether the program of this hash writes the mask.
pub(crate) fn writes(hash: &str) -> bool {
    PROGRAMS.contains(&hash)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kept_unless_frame_generation_is_off() {
        assert!(wanted(None) && wanted(Some("1")) && wanted(Some("redstone")));
        assert!(!wanted(Some("0")) && !wanted(Some(" 0 ")));
    }

    #[test]
    fn only_the_tiled_shadow_programs_write_it() {
        assert!(writes("191ecaed66eea3b1") && writes("fa0bd10a35bfef3c"));
        assert!(!writes("c42a31951201f9a0") && !writes(""));
    }
}
