//! A full-screen 16:9 film on an output wider than that: shown at its own shape in the middle, black at
//! the sides, where the title stretches it over the whole UI plane. Adapted from earlier GPL-3.0-or-later
//! projects (see NOTICE). On every Mac, with no switch. Nothing changes at 16:9, near it or narrower
//! (16:10 keeps the title's way), or for any other draw.

/// The viewport and scissor of a fitted film.
pub(crate) type Region = ([f32; 6], [u32; 4]);

/// Whether these are the programs the title puts a decoded film's picture on screen with (the start of
/// each container's BLAKE3, as the supported build has them). Its decoder and its text use others.
pub(crate) fn film_program(vertex: &str, pixel: &str) -> bool {
    vertex == "80cb958cde505e15" && pixel == "f9bf13c6c099ccec"
}

/// The 16:9 middle of a `w` x `h` target for a film draw with these viewports and scissors. None unless
/// the target is wider than 1.8 and the draw covers all of it (a screen in the world, or a picture
/// inside a page, is left where it is). The viewport may reach past the right edge.
pub(crate) fn fit([w, h]: [u32; 2], viewports: &[[f32; 6]], scissors: &[[u32; 4]]) -> Option<Region> {
    let &[[x, y, width, height, near, far]] = viewports else { return None };
    let &[[left, top, sw, sh]] = scissors else { return None };
    if u64::from(w) * 5 <= u64::from(h) * 9 {
        return None;
    }
    let covers = x == 0.0 && y == 0.0 && width.is_finite() && width >= w as f32 && height == h as f32;
    if !covers || left != 0 || top != 0 || sw < w || sh < h {
        return None;
    }
    let fw = (u64::from(h) * 16 / 9) as u32;
    let ox = (w - fw) / 2;
    Some(([ox as f32, 0.0, fw as f32, h as f32, near, far], [ox, 0, fw, h]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full(w: u32, h: u32) -> Option<Region> {
        fit([w, h], &[[0.0, 0.0, w as f32, h as f32, 0.0, 1.0]], &[[0, 0, w, h]])
    }

    #[test]
    fn a_film_over_a_wide_target_stands_in_the_16_9_middle() {
        for ([w, h], [x, width]) in [([5160, 2160], [660, 3840]), ([7680, 2160], [1920, 3840]), ([2560, 1080], [320, 1920])] {
            let region = ([x as f32, 0.0, width as f32, h as f32, 0.0, 1.0], [x, 0, width, h]);
            assert_eq!(full(w, h), Some(region), "{w}x{h}");
        }
        // A viewport that reaches past the right edge is fitted to what is seen.
        let past = fit([3440, 1440], &[[0.0, 0.0, 3840.0, 1440.0, 0.0, 1.0]], &[[0, 0, 3840, 1440]]);
        assert_eq!(past.map(|r| r.1), Some([440, 0, 2560, 1440]));
    }

    #[test]
    fn at_16_9_and_narrower_and_for_part_of_the_screen_nothing_changes() {
        for (w, h) in [(1920, 1080), (3840, 2160), (1366, 768), (3840, 2400), (1728, 1080), (1440, 1080), (0, 0)] {
            assert_eq!(full(w, h), None, "{w}x{h}");
        }
        let (v, s) = ([0.0, 0.0, 3440.0, 1440.0, 0.0, 1.0], [0, 0, 3440, 1440]);
        let size = [3440, 1440];
        for part in [[1.0, 0.0, 3440.0, 1440.0], [0.0, 0.0, 3439.0, 1440.0], [0.0, 0.0, 3440.0, 720.0]] {
            let [x, y, w, h] = part;
            assert_eq!(fit(size, &[[x, y, w, h, 0.0, 1.0]], &[s]), None, "{part:?}");
        }
        assert_eq!(fit(size, &[v], &[[0, 0, 2560, 1440]]), None);
        assert_eq!(fit(size, &[v, v], &[s]), None);
        assert_eq!(fit(size, &[], &[]), None);
    }

    #[test]
    fn only_the_films_programs() {
        assert!(film_program("80cb958cde505e15", "f9bf13c6c099ccec"));
        assert!(!film_program("80cb958cde505e15", "80cb958cde505e15"));
        assert!(!film_program("f9bf13c6c099ccec", "f9bf13c6c099ccec"));
    }
}
