//! mac: with ray tracing on, the noise of the title's contact darkening is smoothed right after its pass (always on,
//! every Apple GPU family).
//!
//! What it does and why is told in bridge/metal/cones-smooth.h. Without ray tracing the estimated light darkens contacts
//! by itself, and the title's pass stays as it is. Its authors saw 73 % less noise at no cost they could measure, on one
//! chip (M5 Pro); not measured here.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

/// `CS_ScreenSpaceBentCones`: for each pixel, for every second one, and that without normals.
const PROGRAMS: [&str; 3] = ["fd6bee808eca9976", "117143a278e9a631", "6edbbef18c70bf09"];

/// Whether one of a pipeline's programs is it.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn follows<'a>(hashes: impl IntoIterator<Item = &'a str>) -> bool {
    hashes.into_iter().any(|h| h.get(..16).is_some_and(|h| PROGRAMS.contains(&h)))
}

/// Where its tables name the cones it writes and the depth it reads: root parameter and dword.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) const CONES: (usize, u64) = (1, 56);
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) const DEPTH: (usize, u64) = (0, 752);

/// How far a neighbour may lie from the plane of a pixel, as a part of the pixel's depth, and count for nothing.
const TOLERANCE: f32 = 0.03;
/// The rounds of 3 x 3, each twice as wide as the one before. An even number: the last one writes the cones.
const ROUNDS: usize = 2;
const _: () = assert!(ROUNDS.is_multiple_of(2));
/// Bytes of a round's arguments (`CONES_ARGS`).
const ARGS: usize = 16;

/// The rounds' arguments for cones of `size`: width, height, step, tolerance of each.
fn arguments(size: [u32; 2]) -> [u8; ROUNDS * ARGS] {
    let mut bytes = [0; ROUNDS * ARGS];
    for (i, round) in bytes.chunks_exact_mut(ARGS).enumerate() {
        for (to, word) in round.chunks_exact_mut(4).zip([size[0], size[1], 1 << i, TOLERANCE.to_bits()]) {
            to.copy_from_slice(&word.to_le_bytes());
        }
    }
    bytes
}

/// Records it for the textures its pass just had. Outside a render pass.
#[cfg(windows)]
pub(crate) fn record(
    stream: &mut crate::metal::Stream,
    keep: &mut Vec<std::sync::Arc<crate::metal::texture::MetalTexture>>,
    cones: std::sync::Arc<crate::metal::texture::MetalTexture>,
    depth: std::sync::Arc<crate::metal::texture::MetalTexture>,
) {
    /// `K_AMBIENT`'s pass for it (`CONES_PASS`): a library without it does nothing.
    const PASS: u64 = 8;
    use crate::metal::texture::kind::TWO;
    let whole = |t: &crate::metal::texture::MetalTexture| t.view((t.format, TWO, 0, 1, 0, 1, 0));
    let plain = cones.kind == TWO && depth.kind == TWO && crate::metal::format::shader_writable(cones.format) && !crate::metal::format::has_depth(cones.format);
    let (Some(c), Some(d)) = (plain.then(|| whole(&cones)).flatten(), whole(&depth)) else {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(cones = cones.format, depth = depth.format, "contact shadows stay as the title makes them: its textures are not the ones known");
        });
        return;
    };
    let size = [cones.width, cones.height];
    stream.ambient(PASS, c.handle, d.handle, 0, [size[0].div_ceil(8), size[1].div_ceil(8), 1], &arguments(size));
    keep.extend([cones, depth]);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| tracing::info!(?size, "contact shadows are smoothed right after their pass"));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_round_reaches_twice_as_far() {
        let bytes = arguments([1280, 720]);
        let word = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(std::array::from_fn::<u32, 8, _>(word), [1280, 720, 1, 0.03f32.to_bits(), 1280, 720, 2, 0.03f32.to_bits()]);
    }

    #[test]
    fn only_its_programs_count() {
        assert!(PROGRAMS.iter().all(|&h| follows([h])));
        assert!(!follows([]) && !follows(["", "fd6b", "8cb27ccf2d50c606"]));
    }

    /// The library reads as many bytes a round, and knows the pass by the same number.
    #[test]
    fn the_library_has_the_same_numbers() {
        let header = include_str!("../../../bridge/metal/cones-smooth.h");
        assert!(header.contains(&format!("#define CONES_ARGS {ARGS}\n")) && header.contains("#define CONES_PASS 8\n"));
    }
}
