//! `HAYT_HIDDEN_CHECK` (on; `0` leaves the title's): the title's search for hidden objects with less work for the
//! processor. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//!
//! Before it draws, the title finds out which objects are hidden behind others. It draws a few simple meshes into a
//! small depth picture of 4x3 tiles, all on the processor, in every frame. Three functions of that are replaced:
//!
//! - a mesh (+0x4de9760): its corners, and its triangles in one loop. The title calls a function for every triangle,
//!   which saves and restores ten registers each time;
//! - one triangle (+0x4de98b0), for the title's other callers;
//! - a tile's large triangles (+0x5283bf0): the numbers that all parts of the tile share are worked out once per
//!   triangle and not once per part.
//!
//! The sums and their order of rounding are the title's. On x86-64 so is 1/x, and what comes out is the same to the last
//! bit. On ARM64 1/x is the exact one or its neighbour ([`F4::over_one`]), so a depth can differ from the title's in its
//! last bits. A mesh that reaches behind the camera still goes to the title's own function (+0x4dea190), and the small
//! triangles' function (+0x52836e0) stays the title's.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::four::{F4, Mask};
use crate::title_function::Function;

/// `mesh(graph, corners, numbers, how many numbers, how many corners, behind the camera)`: push r15, r14, r13, r12, rsi,
/// rdi, rbp, rbx; mov eax, 1078h.
const MESH: Function = Function {
    name: "a mesh of the search for hidden objects",
    rva: 0x4de_9760,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0xb8, 0x78, 0x10, 0x00, 0x00],
    len: None,
};
/// `triangle(graph, corner, corner, corner, where triangles go, number, first number)`: push rsi, rdi; sub rsp, 138h;
/// vmovaps [rsp+120h], xmm15.
const TRIANGLE: Function = Function {
    name: "a triangle of the search for hidden objects",
    rva: 0x4de_98b0,
    entry: &[
        0x56, 0x57, 0x48, 0x81, 0xec, 0x38, 0x01, 0x00, 0x00, 0xc5, 0x78, 0x29, 0xbc, 0x24, 0x20, 0x01, 0x00, 0x00,
    ],
    len: None,
};
/// `large(numbers, how many, triangles, depth, the tile's place)`: push r15, r14, r13, r12, rsi, rdi, rbp, rbx;
/// sub rsp, 718h.
const LARGE: Function = Function {
    name: "the large triangles of the search for hidden objects",
    rva: 0x528_3bf0,
    entry: &[
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0x18, 0x07, 0x00, 0x00,
    ],
    len: None,
};
/// The title's way for a mesh that reaches behind the camera; stays as it is.
const CLIPPED_MESH_AT: usize = 0x4de_a190;

/// Where the title's image lies, for the function above.
static TITLE: AtomicUsize = AtomicUsize::new(0);

/// The title's object for one such search: per tile the number of large triangles and the place of the next small one
/// (its list fills from both ends), the matrix, the flags and the depth limit for tiny triangles, the triangles so
/// far, the tiles' lists of 0x700 numbers, and the triangles, 64 bytes each.
const LARGE_COUNTS: usize = 0x00;
const SMALL_COUNTS: usize = 0x30;
const MATRIX: usize = 0x60;
const DEPTH_SCALE: usize = 0xcc;
const DEPTH_LIMIT: usize = 0xf0;
const FLAGS: usize = 0xf4;
const TRIANGLE_COUNT: usize = 0xf8;
const TILE_LISTS: usize = 0xfc;
const TILE_LIST_BYTES: usize = 0xe00;
const TRIANGLES: usize = 0xa900;
const MOST_TRIANGLES: i32 = 0x700;
/// A mesh begins only while fewer triangles than this are in, or as many.
const LAST_OPEN: i32 = 0x6fd;
/// A corner's number is a byte.
const CORNERS: usize = 256;

/// The corners of a mesh in the small picture: x/w, y/w, z by the scale, w/w.
///
/// # Safety
/// `graph` is the title's object, `corners` are as many as there is room for in `out`.
#[inline(always)]
unsafe fn place_corners(graph: *const u8, corners: *const [f32; 4], out: &mut [[f32; 4]]) {
    // SAFETY: the caller's promise.
    let (rows, scale) = unsafe {
        let rows: [F4; 4] = std::array::from_fn(|row| F4::load(graph.add(MATRIX + row * 16).cast()));
        (rows, F4::splat(graph.add(DEPTH_SCALE).cast::<f32>().read_unaligned()))
    };
    // SAFETY: as above.
    let placed = |i: usize| unsafe {
        let v = F4::load(corners.add(i).cast());
        let sum = v.lane::<0>().times_plus(rows[0], rows[3]);
        v.lane::<2>().times_plus(rows[2], v.lane::<1>().times_plus(rows[1], sum))
    };
    let mut done = 0;
    let (fours, rest) = out.as_chunks_mut::<4>();
    for four in fours {
        let p: [F4; 4] = std::array::from_fn(|n| placed(done + n));
        // The four w, for one division.
        let over_w = p[0].zip_high(p[2]).zip_high(p[1].zip_high(p[3])).over_one();
        let over_w = [over_w.lane::<0>(), over_w.lane::<1>(), over_w.lane::<2>(), over_w.lane::<3>()];
        for n in 0..4 {
            four[n] = (over_w[n] * p[n]).with_third(p[n] * scale).array();
        }
        done += 4;
    }
    for out in rest {
        let p = placed(done);
        *out = (p.lane::<3>().over_one() * p).with_third(p * scale).array();
        done += 1;
    }
}

/// A triangle's three edges and its depth, as the title keeps them.
#[derive(Clone, Copy)]
struct Triangle {
    c: F4,
    a: F4,
    b: F4,
    /// Smallest x, largest x, smallest y, largest y.
    bounds: F4,
}

/// Whether a triangle of at most two pixels covers one of their 4x4 samples (as +0x4de9f00).
#[inline(always)]
fn covers_a_sample(Triangle { c, a, b, bounds }: Triangle) -> bool {
    // Meant as wider or higher than two pixels, but the title subtracts x from y here (+0x4de9f31). Kept.
    let [low_x, high_x, low_y, high_y] = bounds.array();
    let within = |far: f32, near: f32| far - near <= 2.0;
    if !within(low_y, low_x) || !within(high_y, high_x) {
        return true;
    }
    let sample_x = F4::new([0.0, 0.5, 0.0, 0.5]);
    let sample_y = F4::new([0.0, 0.0, 0.5, 0.5]);
    let first = |a: F4, b: F4| sample_x.times_from(b, a * sample_y);
    let mut left = [
        first(a.lane::<0>(), b.lane::<0>()),
        first(a.lane::<1>(), b.lane::<1>()),
        first(a.lane::<2>(), b.lane::<2>()),
    ];
    let base = b.times_from(bounds.lane::<0>(), bounds.lane::<2>().times_plus(a, c));
    let right = [0.0, 1.0].map(|column| {
        let e = (-b).times_plus(F4::splat(column), base);
        [e.lane::<0>(), e.lane::<1>(), e.lane::<2>()]
    });
    let down = -a;
    let down = [down.lane::<0>(), down.lane::<1>(), down.lane::<2>()];
    for row in 0..4 {
        for e in 0..3 {
            left[e] = match row {
                0 => -left[e],
                1 => down[e] + left[e],
                _ => left[e] + down[e],
            };
        }
        for right in right {
            if left[0].less(right[0]).and(left[1].less(right[1])).and(left[2].less(right[2])).any() {
                return true;
            }
        }
    }
    false
}

/// One triangle set up and entered in the lists of the 4x3 tiles it touches (as +0x4de98b0): whether it was.
///
/// # Safety
/// `graph` is the title's object, with room in its lists; `triangles` has room for number `number`.
#[inline(always)]
unsafe fn enter(graph: *mut u8, [v0, v1, v2]: [F4; 3], triangles: *mut u8, number: i32, first_number: i32) -> bool {
    let zero = F4::splat(0.0);
    let (even, odd) = (v0.zip_low(v2), v1.zip_low(zero));
    // Three corners' x and y, and from each to the next.
    let (xs, ys) = (even.zip_low(odd), even.zip_high(odd));
    let (dx, dy) = (xs - xs.yzx(), ys - ys.yzx());
    let (dx0, dx2, dy0, dy2) = (dx.lane::<0>(), dx.lane::<2>(), dy.lane::<0>(), dy.lane::<2>());
    let area = dx0.times_less(dy2, dy0 * dx2);
    // Not `area > 0`: one that is no number goes on.
    if area.at_most(zero).bits() & 1 != 0 {
        return false;
    }
    // SAFETY: the title's object.
    let flags = unsafe { graph.add(FLAGS).cast::<u32>().read() };
    let low = v0.min(v1).min(v2).floor();
    let high = v0.max(v1).max(v2);
    let [wide, tall, ..] = (high - low).array();
    let size = if wide > tall { wide } else { tall };
    let (small, tiny) = (size <= 4.0, size <= 2.0);
    if tiny {
        if flags & 1 != 0 {
            // SAFETY: as above.
            let limit = unsafe { graph.add(DEPTH_LIMIT).cast::<f32>().read() };
            if v0.array()[2] > limit && v1.array()[2] > limit && v2.array()[2] > limit {
                return false;
            }
        }
        if flags & 2 != 0 {
            let half = F4::splat(0.5);
            let [r0, r1, r2] = [v0, v1, v2].map(|v| (half + v).trunc());
            if r0.equals(r1).bits() & r2.equals(r1).bits() & 3 == 3 {
                return false;
            }
        }
    }

    // 1/z of each corner, and from each to the next.
    let near = v0.zip_high(v2).zip_low(v1.zip_high(zero)).over_one();
    let dz = near - near.yzx();
    let (dz0, dz2) = (dz.lane::<0>(), dz.lane::<2>());
    let over_area = area.over_one();
    let slope_x = over_area * dy0.times_less(dz2, dy2 * dz0);
    let slope_y = over_area * dx2.times_less(dz0, dz2 * dx0);
    let start = slope_y.times_plus(v0.lane::<1>(), slope_x.times_plus(v0.lane::<0>(), near.lane::<0>()));
    let triangle = Triangle {
        c: ys.times_from(dx, dy * xs).with_last(start),
        a: dx.with_last(-slope_y),
        b: dy.with_last(slope_x),
        bounds: low.zip_low(high),
    };
    if tiny && flags & 4 != 0 && !covers_a_sample(triangle) {
        return false;
    }

    // Which of the 4x3 tiles (+0x4de9bf0 to +0x4de9dc0).
    let Triangle { c, a, b, bounds } = triangle;
    let (tile_wide, tile_tall) = (F4::splat(32.0), F4::splat(24.0));
    let corner_x = b.less(zero).keeps(tile_wide);
    let corner_y = a.less(zero).drops(tile_tall);
    let mut left = b.times_less(corner_x, a * corner_y);
    let down = a * tile_tall;
    let columns = F4::new([0.0, 32.0, 64.0, 96.0]);
    let rows = F4::new([0.0, 24.0, 48.0, 72.0]);
    let right = [
        columns.times_from(b.lane::<0>(), c.lane::<0>()),
        columns.times_from(b.lane::<1>(), c.lane::<1>()),
        columns.times_from(b.lane::<2>(), c.lane::<2>()),
    ];
    let in_columns =
        columns.less(bounds.lane::<1>()).and(bounds.lane::<0>().less(columns + tile_wide)).and((-area).less(area));
    let in_rows = rows.less(bounds.lane::<3>()).and(bounds.lane::<2>().less(rows + tile_tall)).bits();
    let mut tiles = 0;
    for row in 0..3 {
        if in_rows >> row & 1 != 0 {
            tiles |= inside(left, right).and(in_columns).bits() << (row * 4);
        }
        left = left - down;
    }
    if tiles == 0 {
        return false;
    }

    // The title writes the number into all twelve lists and moves the counts of the tiles touched. What lies past a
    // count is never read, so only those are written here.
    let (counts, step) = if small { (SMALL_COUNTS, -1) } else { (LARGE_COUNTS, 1) };
    let id = number.wrapping_add(first_number) as u16;
    // SAFETY: the caller's promises.
    unsafe {
        let at = triangles.offset((number as isize) << 6).cast::<f32>();
        c.store(at);
        a.store(at.add(4));
        b.store(at.add(8));
        bounds.store(at.add(12));
        while tiles != 0 {
            let tile = tiles.trailing_zeros() as usize;
            tiles &= tiles - 1;
            let count = graph.add(counts).cast::<i32>().add(tile);
            let place = count.read();
            count.write(place.wrapping_add(step));
            graph.add(TILE_LISTS + tile * TILE_LIST_BYTES).cast::<u16>().offset(place as isize).write(id);
        }
    }
    true
}

/// The four columns whose `right` is past the row's `left` for all three edges.
#[inline(always)]
fn inside(left: F4, right: [F4; 3]) -> Mask {
    left.lane::<0>().less(right[0]).and(left.lane::<1>().less(right[1])).and(left.lane::<2>().less(right[2]))
}

/// # Safety
/// `graph` is the title's object.
#[inline(always)]
unsafe fn add_triangles(graph: *mut u8, added: i32) {
    // SAFETY: the caller's promise.
    unsafe {
        let count = graph.add(TRIANGLE_COUNT).cast::<i32>();
        count.write(count.read().wrapping_add(added));
    }
}

/// A mesh's triangles, three numbers of `placed` corners each.
///
/// # Safety
/// As [`mesh`]; `placed` has every corner that a number names.
#[inline(always)]
unsafe fn enter_all(graph: *mut u8, placed: *const [f32; 4], numbers: *const u8, count: i32, first: i32) {
    // SAFETY: the caller's promises.
    unsafe {
        let triangles = graph.add(TRIANGLES).offset((first as isize) << 6);
        let mut entered = 0;
        let mut at = 0;
        // As the title counts: one triangle at least, and a last one that isn't whole is taken as if it were.
        loop {
            let corners = [0, 1, 2].map(|n| F4::load(placed.add(usize::from(numbers.add(at + n).read())).cast()));
            entered += i32::from(enter(graph, corners, triangles, entered, first));
            at += 3;
            if at >= count as usize || entered + first >= MOST_TRIANGLES {
                break;
            }
        }
        add_triangles(graph, entered);
    }
}

/// In place of +0x4de9760.
///
/// # Safety
/// [`crate::four::supported`]; what the title hands its own function.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
unsafe extern "system" fn mesh(
    graph: *mut u8,
    corners: *const [f32; 4],
    numbers: *const u8,
    count: i32,
    corner_count: i32,
    behind: u8,
) {
    // SAFETY: the caller's promise.
    unsafe {
        let first = graph.add(TRIANGLE_COUNT).cast::<i32>().read();
        if first > LAST_OPEN {
            return;
        }
        if behind != 0 {
            type Clipped = unsafe extern "system" fn(*mut u8, *const [f32; 4], *const u8, i32, i32, *mut u8, i32) -> i32;
            let clipped = std::mem::transmute::<usize, Clipped>(TITLE.load(Ordering::Acquire) + CLIPPED_MESH_AT);
            let triangles = graph.add(TRIANGLES).offset((first as isize) << 6);
            add_triangles(graph, clipped(graph, corners, numbers, count, corner_count, triangles, first));
            return;
        }
        if count <= 0 {
            return;
        }
        let corner_count = corner_count.max(0) as usize;
        let mut placed = [[0.0f32; 4]; CORNERS];
        // A number names one of the first 256: more corners than that would be placed for nothing.
        place_corners(graph, corners, &mut placed[..corner_count.min(CORNERS)]);
        enter_all(graph, placed.as_ptr(), numbers, count, first);
    }
}

/// In place of +0x4de98b0: 1 if the triangle was entered.
///
/// # Safety
/// As [`mesh`].
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
unsafe extern "system" fn triangle(
    graph: *mut u8,
    v0: *const [f32; 4],
    v1: *const [f32; 4],
    v2: *const [f32; 4],
    triangles: *mut u8,
    number: i32,
    first_number: i32,
) -> u64 {
    // SAFETY: the caller's promise.
    unsafe { u64::from(enter(graph, [v0, v1, v2].map(|v| F4::load(v.cast())), triangles, number, first_number)) }
}

/// In place of +0x5283bf0. Draws the large triangles of one tile into its depth: which of the 4x4 parts of the tile a
/// triangle touches, then four samples of a pixel at a time.
///
/// # Safety
/// As [`mesh`].
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
unsafe extern "system" fn large(
    numbers: *const u16,
    count: i32,
    triangles: *const u8,
    depth: *mut f32,
    place: *const [f32; 4],
) {
    if count <= 0 {
        return;
    }
    // SAFETY: the caller's promise.
    let place = unsafe { F4::load(place.cast()) };
    let (tile_x, tile_y) = (place.lane::<0>(), place.lane::<1>());
    let sample_x = tile_x + F4::new([0.0, 0.5, 0.0, 0.5]);
    let sample_y = F4::new([-0.0, -0.0, -0.5, -0.5]) - tile_y;
    let columns = F4::new([0.0, 8.0, 16.0, 24.0]);
    let (part_left, part_right) = (tile_x + columns, tile_x + F4::new([8.0, 16.0, 24.0, 32.0]));
    let part_top = tile_y + F4::new([0.0, 6.0, 12.0, 18.0]);
    let part_bottom = tile_y + F4::new([6.0, 12.0, 18.0, 24.0]);
    for i in 0..count as usize {
        // SAFETY: the title's list, and a triangle that it names.
        let Triangle { c, a, b, bounds } = unsafe {
            let at = triangles.add(usize::from(numbers.add(i).read()) << 6).cast::<f32>();
            Triangle { c: F4::load(at), a: F4::load(at.add(4)), b: F4::load(at.add(8)), bounds: F4::load(at.add(12)) }
        };
        let in_columns = bounds.lane::<0>().less(part_right).and(part_left.less(bounds.lane::<1>()));
        let in_rows = bounds.lane::<2>().less(part_bottom).and(part_top.less(bounds.lane::<3>())).bits();
        if in_rows == 0 || !in_columns.any() {
            continue;
        }
        let (up, back) = (-a, -b);
        let corner_x = b.less(back).keeps(F4::splat(8.0));
        let corner_y = a.less(up).drops(F4::splat(6.0));
        let corner = a.times_from(corner_y, a.times_from(tile_y, b * tile_x));
        let corner = b.times_plus(corner_x, corner);
        let part_down = F4::splat(6.0) * a;
        let right = [
            columns.times_plus(back.lane::<0>(), c.lane::<0>()),
            columns.times_plus(back.lane::<1>(), c.lane::<1>()),
            columns.times_plus(back.lane::<2>(), c.lane::<2>()),
        ];
        let mut parts = 0;
        for row in 0..4 {
            if in_rows >> row & 1 != 0 {
                let left = part_down.times_plus(F4::splat(-(row as f32)), corner);
                parts |= inside(left, right).and(in_columns).bits() << (row * 4);
            }
        }
        if parts == 0 {
            continue;
        }

        // The samples' part of the sums, row by row, the same in every part and for every pixel of a row.
        let first = |a: F4, b: F4| sample_y.times_plus(a, sample_x * b);
        let mut row = [
            first(a.lane::<0>(), b.lane::<0>()),
            first(a.lane::<1>(), b.lane::<1>()),
            first(a.lane::<2>(), b.lane::<2>()),
            first(a.lane::<3>(), b.lane::<3>()),
        ];
        let down = [up.lane::<0>(), up.lane::<1>(), up.lane::<2>(), up.lane::<3>()];
        let mut lefts = [row; 6];
        for left in &mut lefts[1..] {
            row = std::array::from_fn(|e| row[e] + down[e]);
            *left = row;
        }
        while parts != 0 {
            let part = parts.trailing_zeros() as usize;
            parts &= parts - 1;
            let (x, y) = (part & 3, part >> 2);
            let base = F4::splat((x * 8) as f32).times_from(b, a.times_plus(F4::splat((y * 6) as f32), c));
            for column in 0..8 {
                let e = back.times_plus(F4::splat(column as f32), base);
                let (e0, e1, e2, near) = (e.lane::<0>(), e.lane::<1>(), e.lane::<2>(), e.lane::<3>());
                for (row, left) in lefts.iter().enumerate() {
                    let covered = left[0].less(e0).and(left[1].less(e1)).and(left[2].less(e2));
                    if covered.any() {
                        // SAFETY: a tile's depth is 24 rows of 32 pixels of four samples.
                        unsafe {
                            let at = depth.add(y * 768 + x * 32 + row * 128 + column * 4);
                            F4::load(at).max(covered.keeps(near - left[3])).store(at);
                        }
                    }
                }
            }
        }
    }
}

/// Puts the three functions in, all or none.
///
/// # Safety
/// The title's image is mapped at `base` for `size` bytes and stays mapped; no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn install(base: usize, size: usize) {
    if !crate::title_function::wanted("HAYT_HIDDEN_CHECK") {
        return;
    }
    // SAFETY: the caller's promise.
    match unsafe { put_in(base, size) } {
        Ok(()) => tracing::info!("hidden objects: the search's three functions are ours (HAYT_HIDDEN_CHECK)"),
        Err(why) => tracing::warn!("hidden objects: the search stays the title's: {why}"),
    }
}

/// # Safety
/// As [`install`].
#[cfg(windows)]
unsafe fn put_in(base: usize, size: usize) -> Result<(), String> {
    if !crate::four::supported() {
        return Err("no AVX2 and FMA here".to_owned());
    }
    TITLE.store(base, Ordering::Release);
    let ours = [
        (&MESH, mesh as *const () as usize),
        (&TRIANGLE, triangle as *const () as usize),
        (&LARGE, large as *const () as usize),
    ];
    // SAFETY: the caller's promise; ours have the title's signatures.
    unsafe { crate::title_function::replace_all(base, size, &ours) }
}

#[cfg(test)]
mod tests;
