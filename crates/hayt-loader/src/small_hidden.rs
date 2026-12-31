//! The small triangles of the title's search for hidden objects, in NEON (always on where the title's code is translated
//! for an ARM64EC Hayt, no switch). Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//!
//! Before it draws, the title draws a few simple meshes into a small depth picture of 4x3 tiles, all on the processor,
//! in every frame. A tile is 32x24 pixels of four samples. The function here (+0x52836e0) draws a tile's triangles of up
//! to four pixels across: each into the 4x4 pixels at its corner.
//!
//! The sums, their order and their rounding are the title's, and there is no 1/x or other estimate among them, so what
//! comes out is the same to the last bit, but for which NaN a NaN is. A sample outside a triangle is compared with 0 and
//! not left out, as the title does it: that makes 0 of one below 0 or of a NaN.
//!
//! In an x86-64 Hayt (Mast) both would be translated, and the title's own eight samples at a time stay.

use crate::four::F4;

/// A triangle as the title's set-up leaves it: three edges and the depth, each its value at the start (`c`), a row's step
/// (`a`) and a pixel's step (`b`, taken away); then smallest x, largest x, smallest y, largest y.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Triangle {
    c: [f32; 4],
    a: [f32; 4],
    b: [f32; 4],
    bounds: [f32; 4],
}

/// Samples in a row of a tile, and in a tile.
const ROW: usize = 32 * 4;
#[cfg(test)]
const TILE: usize = ROW * 24;

/// In place of +0x52836e0. The answer is the title's, its count, which its caller does not read.
///
/// # Safety
/// [`crate::four::supported`]; `numbers` are `count` places in `triangles`, `depth` is a tile's 24 rows of [`ROW`] samples and
/// `place` the tile's first pixel in the picture (x and y).
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
unsafe extern "system" fn small(
    numbers: *const u16,
    count: u32,
    triangles: *const Triangle,
    depth: *mut f32,
    place: *const [f32; 2],
) -> usize {
    // SAFETY: the caller's promise.
    let [tile_x, tile_y] = unsafe { place.read_unaligned() };
    let first = F4::new([tile_x, tile_x, tile_y, tile_y]);
    let last = first + F4::new([28.0, 28.0, 20.0, 20.0]);
    let (sample_y, sample_x) = (F4::new([0.0, 0.0, 0.5, 0.5]), F4::new([0.0, 0.5, 0.0, 0.5]));
    let columns = [0.0, 1.0, 2.0, 3.0].map(F4::splat);
    for i in 0..count as usize {
        // SAFETY: the title's list, and a triangle that it names.
        let [c, a, b, bounds] = unsafe {
            let at = triangles.add(usize::from(numbers.add(i).read())).cast::<f32>();
            [0, 4, 8, 12].map(|n| F4::load(at.add(n)))
        };
        // The corner held inside the tile, whatever the bounds are: a NaN becomes the tile's first pixel.
        let corner = bounds.max(first).min(last);
        let [x, _, y, _] = (corner - first).array();
        // Numbers of 0 to 28 and 0 to 20; the limits only hold for a place that is no tile's.
        let (x, y) = ((x as usize).min(28), (y as usize).min(20));

        let base = b.times_from(corner.lane::<0>(), a.times_plus(corner.lane::<2>(), c));
        let (down, back) = (-a, -b);
        let sample = |a: F4, b: F4| sample_x.times_from(b, sample_y * a);
        let own = [
            sample(a.lane::<0>(), b.lane::<0>()),
            sample(a.lane::<1>(), b.lane::<1>()),
            sample(a.lane::<2>(), b.lane::<2>()),
            sample(a.lane::<3>(), b.lane::<3>()),
        ];
        let down = [down.lane::<0>(), down.lane::<1>(), down.lane::<2>(), down.lane::<3>()];
        // What each edge must be past, row by row; the title starts anew at the second row and adds from there on.
        let mut rows = [own.map(|own| -own); 4];
        rows[1] = std::array::from_fn(|e| down[e] - own[e]);
        rows[2] = std::array::from_fn(|e| down[e] + rows[1][e]);
        rows[3] = std::array::from_fn(|e| down[e] + rows[2][e]);
        for (column, number) in columns.into_iter().enumerate() {
            let at_pixel = back.times_plus(number, base);
            let (e0, e1, e2) = (at_pixel.lane::<0>(), at_pixel.lane::<1>(), at_pixel.lane::<2>());
            let near = at_pixel.lane::<3>();
            for (row, left) in rows.iter().enumerate() {
                let inside = left[0].less(e0).and(left[1].less(e1)).and(left[2].less(e2));
                let near = if row == 0 { near + own[3] } else { near - left[3] };
                // SAFETY: 4 rows of 4 pixels from a corner of at most (28, 20) lie in the tile.
                unsafe {
                    let at = depth.add((y + row) * ROW + (x + column) * 4);
                    F4::load(at).max(inside.keeps(near)).store(at);
                }
            }
        }
    }
    count as usize
}

/// The two calls in the title's work on a tile: of the small triangles' function and of the large ones' (+0x5283bf0).
/// The second is only compared: it says that this is the known build, and stays as it is.
#[cfg(windows)]
const SMALL_CALL: (usize, [u8; 5]) = (0x528_35cf, [0xe8, 0x0c, 0x01, 0x00, 0x00]);
#[cfg(windows)]
const LARGE_CALL: (usize, [u8; 5]) = (0x528_3601, [0xe8, 0xea, 0x05, 0x00, 0x00]);

/// Leads the title's call here; `size` is the image's. In another build the title's code stays as it is.
///
/// # Safety
/// The title's image is mapped at `base` for `size` bytes and stays mapped; no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn install(base: usize, size: usize) {
    if !cfg!(target_arch = "arm64ec") {
        return;
    }
    // SAFETY: the caller's promise.
    match unsafe { put_in(base, size) } {
        Ok(()) => tracing::info!("hidden objects: the small triangles are drawn in NEON"),
        Err(e) => tracing::warn!("hidden objects: the small triangles stay the title's: {e}"),
    }
}

/// # Safety
/// As [`install`].
#[cfg(windows)]
unsafe fn put_in(base: usize, size: usize) -> Result<(), crate::detour::DetourError> {
    use crate::detour::{DetourError, call_site};
    for (at, call) in [SMALL_CALL, LARGE_CALL] {
        let there = base.wrapping_add(at);
        // SAFETY: inside the image, by the check before it and the caller's promise.
        if size < at + call.len() || unsafe { std::slice::from_raw_parts(there as *const u8, call.len()) } != call {
            return Err(DetourError::OtherCode(there));
        }
    }
    // SAFETY: the caller's promise; `small` has the signature of the function that was called there.
    unsafe { call_site(base + SMALL_CALL.0, &SMALL_CALL.1, small as *const () as usize) }
}

#[cfg(test)]
mod tests;
