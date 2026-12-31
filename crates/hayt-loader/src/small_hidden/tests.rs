//! The function against the title's sums written out one sample at a time.

use super::*;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 >> 16
    }

    fn within(&mut self, low: f32, high: f32) -> f32 {
        low + (self.next() as u32 as f32 / u32::MAX as f32) * (high - low)
    }

    fn odd(&mut self) -> f32 {
        const ODD: [f32; 11] = [
            f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, 1.0e30, -1.0e30, f32::MAX, f32::MIN_POSITIVE, 3.0e9, -3.0e9,
        ];
        ODD[self.next() as usize % ODD.len()]
    }
}

/// The processor's `max` and `min`: the second unless the first is more (or less).
fn max(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}
fn min(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

fn plain(numbers: &[u16], triangles: &[Triangle], tile: &mut [f32], [tile_x, tile_y]: [f32; 2]) {
    for &number in numbers {
        let Triangle { c, a, b, bounds } = triangles[usize::from(number)];
        let corner_x = min(max(bounds[0], tile_x), tile_x + 28.0);
        let corner_y = min(max(bounds[2], tile_y), tile_y + 20.0);
        let (x, y) = ((corner_x - tile_x) as usize, (corner_y - tile_y) as usize);
        for i in 0..64 {
            let (row, column, sample) = (i / 16, i / 4 % 4, i % 4);
            let (sub_x, sub_y) = ((sample % 2) as f32 * 0.5, (sample / 2) as f32 * 0.5);
            let own = |e: usize| (-sub_x).mul_add(b[e], sub_y * a[e]);
            let left = |e: usize| match row {
                0 => -own(e),
                _ => (1..row).fold(-a[e] - own(e), |at, _| -a[e] + at),
            };
            let right = |e: usize| {
                let base = (-b[e]).mul_add(corner_x, a[e].mul_add(corner_y, c[e]));
                (-b[e]).mul_add(column as f32, base)
            };
            let inside = (0..3).all(|e| left(e) < right(e));
            let near = if row == 0 { right(3) + own(3) } else { right(3) - left(3) };
            let at = &mut tile[(y + row) * ROW + (x + column) * 4 + sample];
            *at = max(*at, if inside { near } else { 0.0 });
        }
    }
}

fn ours(numbers: &[u16], triangles: &[Triangle], tile: &mut [f32], place: [f32; 2]) {
    assert!(tile.len() == TILE && numbers.iter().all(|&n| usize::from(n) < triangles.len()));
    // SAFETY: the callers asked `supported`; the lists as checked.
    let answer = unsafe { small(numbers.as_ptr(), numbers.len() as u32, triangles.as_ptr(), tile.as_mut_ptr(), &place) };
    assert_eq!(answer, numbers.len());
}

/// A triangle through three corners as the title's set-up leaves it, with a depth of its own.
fn triangle(mut v: [[f32; 2]; 3], [near, by_x, by_y]: [f32; 3]) -> Triangle {
    let turn = |v: &[[f32; 2]; 3]| (v[1][0] - v[0][0]) * (v[2][1] - v[0][1]) - (v[1][1] - v[0][1]) * (v[2][0] - v[0][0]);
    if turn(&v) < 0.0 {
        v.swap(0, 1);
    }
    let mut t = Triangle::default();
    for e in 0..3 {
        let (from, to) = (v[e], v[(e + 1) % 3]);
        (t.a[e], t.b[e]) = (to[0] - from[0], to[1] - from[1]);
        t.c[e] = from[0] * t.b[e] - from[1] * t.a[e];
    }
    (t.c[3], t.a[3], t.b[3]) = (near, by_y, -by_x);
    let all = |i: usize| v.map(|v| v[i]);
    let (low, high) = (|n: [f32; 3]| n[0].min(n[1]).min(n[2]).floor(), |n: [f32; 3]| n[0].max(n[1]).max(n[2]));
    t.bounds = [low(all(0)), high(all(0)), low(all(1)), high(all(1))];
    t
}

fn assert_same(got: &[f32], want: &[f32], what: &str) {
    for (at, (got, want)) in got.iter().zip(want).enumerate() {
        let same = got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan();
        assert!(same, "{what}: row {}, pixel {}, sample {}: {got} for {want}", at / ROW, at % ROW / 4, at % 4);
    }
}

const PLACES: [[f32; 2]; 12] = {
    let mut places = [[0.0; 2]; 12];
    let mut tile = 0;
    while tile < 12 {
        places[tile] = [(tile % 4 * 32) as f32, (tile / 4 * 24) as f32];
        tile += 1;
    }
    places
};

#[test]
fn random_lists_leave_the_depths_of_the_plain_sums() {
    if !crate::four::supported() {
        return;
    }
    let mut rng = Rng(0x5EED_0052_836E_2026);
    let (mut raised, mut at_an_end) = (0, 0);
    for round in 0..3_000 {
        let place = PLACES[round % 12];
        let triangles: Vec<Triangle> = (0..40)
            .map(|_| {
                // Around the tile too, so that some are held inside it.
                let near = [place[0] + rng.within(-6.0, 36.0), place[1] + rng.within(-6.0, 28.0)];
                let whole = rng.next().is_multiple_of(4);
                let v = std::array::from_fn(|_| {
                    let v = near.map(|n| n + rng.within(0.0, 4.0));
                    // On the samples themselves: an edge through one is not inside.
                    if whole { v.map(|n| (n * 2.0).round() / 2.0) } else { v }
                });
                let mut t = triangle(v, [rng.within(0.0, 1.0), rng.within(-0.02, 0.02), rng.within(-0.02, 0.02)]);
                at_an_end += usize::from(t.bounds[0] > place[0] + 28.0 || t.bounds[2] < place[1]);
                match rng.next() % 12 {
                    0 => {
                        let (field, e, odd) = (rng.next() % 4, rng.next() as usize % 4, rng.odd());
                        [&mut t.c, &mut t.a, &mut t.b, &mut t.bounds][field as usize][e] = odd;
                    }
                    1 => {
                        t.c = std::array::from_fn(|_| rng.within(-50.0, 50.0));
                        t.a = std::array::from_fn(|_| rng.within(-2.0, 2.0));
                        t.b = std::array::from_fn(|_| rng.within(-2.0, 2.0));
                    }
                    _ => {}
                }
                t
            })
            .collect();
        let numbers: Vec<u16> = (0..rng.next() % 60).map(|_| (rng.next() % 40) as u16).collect();
        let before: Vec<f32> = (0..TILE)
            .map(|_| match rng.next() % 40 {
                0 => -0.0,
                1 => f32::NAN,
                2 => -1.5,
                _ => rng.within(-0.25, 0.75),
            })
            .collect();
        let (mut got, mut want) = (before.clone(), before.clone());
        ours(&numbers, &triangles, &mut got, place);
        plain(&numbers, &triangles, &mut want, place);
        assert_same(&got, &want, &format!("round {round}"));
        raised += want.iter().zip(&before).filter(|(a, b)| a > b).count();
    }
    assert!(raised > 100_000 && at_an_end > 1_000, "{raised} {at_an_end}");
}

#[test]
fn a_known_triangle_covers_its_samples_with_its_depth() {
    if !crate::four::supported() {
        return;
    }
    // Two pixels wide and high, right angle at (37, 29); every sample strictly inside gets the plane's depth.
    let t = triangle([[37.0, 29.0], [39.0, 29.0], [37.0, 31.0]], [0.5, 0.0, 0.0]);
    let mut tile = vec![0.0; TILE];
    ours(&[0], &[t], &mut tile, [32.0, 24.0]);
    for (at, near) in tile.iter().enumerate() {
        let x = 32.0 + (at % ROW / 4) as f32 + (at % 2) as f32 * 0.5;
        let y = 24.0 + (at / ROW) as f32 + (at / 2 % 2) as f32 * 0.5;
        let inside = x > 37.0 && y > 29.0 && (x - 37.0) + (y - 29.0) < 2.0;
        assert_eq!(*near, if inside { 0.5 } else { 0.0 }, "{x} {y}");
    }
    // A nearer depth stays, a farther one gives way.
    let mut tile = vec![0.75; TILE];
    ours(&[0], &[t], &mut tile, [32.0, 24.0]);
    assert!(tile.iter().all(|&near| near == 0.75));
}

#[test]
fn nothing_is_written_outside_the_four_by_four_pixels() {
    if !crate::four::supported() {
        return;
    }
    // Edges that hold everywhere, or nowhere: then a sample below 0 becomes 0.
    for (edge, near) in [(1.0, 0.75), (-1.0, 0.0)] {
        for place in PLACES {
            for (x, y) in [(-1.0e30, f32::NAN), (0.0, 0.0), (5.9, 7.2), (28.0, 20.0), (31.0, 23.0), (f32::INFINITY, 3.0e9)] {
                let c = [edge, edge, edge, 0.75];
                let bounds = [place[0] + x, 0.0, place[1] + y, 0.0];
                let t = Triangle { c, bounds, ..Triangle::default() };
                let mut tile = vec![-2.0; TILE];
                ours(&[0], &[t], &mut tile, place);
                let (left, top) = (x.clamp(0.0, 28.0) as usize, if y.is_nan() { 0 } else { y.clamp(0.0, 20.0) as usize });
                for (at, &got) in tile.iter().enumerate() {
                    let (row, pixel) = (at / ROW, at % ROW / 4);
                    let block = (top..top + 4).contains(&row) && (left..left + 4).contains(&pixel);
                    assert_eq!(got.to_bits(), if block { near } else { -2.0f32 }.to_bits(), "{x} {y}: {row} {pixel}");
                }
            }
        }
    }
}

#[cfg(windows)]
#[test]
fn only_the_known_calls_are_led_here() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
    const SIZE: usize = 0x529_0000;
    // SAFETY: a fresh allocation, kept.
    let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) } as usize;
    assert_ne!(base, 0);
    // SAFETY: inside the allocation.
    let code = |at: usize| unsafe { std::slice::from_raw_parts_mut((base + at) as *mut u8, 5) };
    // SAFETY: an image of ours.
    let install = |size| unsafe { put_in(base, size) };
    assert!(install(SIZE).is_err());
    code(SMALL_CALL.0).copy_from_slice(&SMALL_CALL.1);
    assert!(install(SIZE).is_err(), "the large call is missing");
    code(LARGE_CALL.0).copy_from_slice(&LARGE_CALL.1);
    assert!(install(LARGE_CALL.0).is_err(), "too small an image");
    assert_eq!(code(SMALL_CALL.0), SMALL_CALL.1);
    install(SIZE).unwrap();
    assert_eq!((code(SMALL_CALL.0)[0], &*code(LARGE_CALL.0)), (0xe8, &LARGE_CALL.1[..]));
    assert_ne!(code(SMALL_CALL.0), SMALL_CALL.1);
    assert!(install(SIZE).is_err(), "a second time");
    // The two calls name the title's two functions.
    let to = |(at, call): (usize, [u8; 5])| at + 5 + u32::from_le_bytes(call[1..].try_into().unwrap()) as usize;
    assert_eq!((to(SMALL_CALL), to(LARGE_CALL)), (0x528_36e0, 0x528_3bf0));

    // Called through the written call, with the title's five arguments.
    #[cfg(target_arch = "x86_64")]
    if crate::four::supported() {
        // The function around the call: sub rsp, 38h; mov rax, [rsp+60h]; mov [rsp+20h], rax; call; add rsp, 38h; ret.
        let before = [0x48u8, 0x83, 0xec, 0x38, 0x48, 0x8b, 0x44, 0x24, 0x60, 0x48, 0x89, 0x44, 0x24, 0x20];
        let after = [0x48u8, 0x83, 0xc4, 0x38, 0xc3];
        // SAFETY: around the call, inside the allocation.
        unsafe {
            let at = (base + SMALL_CALL.0) as *mut u8;
            std::ptr::copy_nonoverlapping(before.as_ptr(), at.sub(before.len()), before.len());
            std::ptr::copy_nonoverlapping(after.as_ptr(), at.add(5), after.len());
        }
        type Small = unsafe extern "system" fn(*const u16, u32, *const Triangle, *mut f32, *const [f32; 2]) -> usize;
        // SAFETY: the function written just now.
        let call: Small = unsafe { std::mem::transmute(base + SMALL_CALL.0 - before.len()) };
        let t = triangle([[37.0, 29.0], [39.5, 29.0], [37.0, 32.0]], [0.5, 0.01, 0.0]);
        let (mut got, mut want) = (vec![0.0; TILE], vec![0.0; TILE]);
        // SAFETY: as in `ours`.
        assert_eq!(unsafe { call([0u16].as_ptr(), 1, &t, got.as_mut_ptr(), &[32.0, 24.0]) }, 1);
        plain(&[0], &[t], &mut want, [32.0, 24.0]);
        assert_same(&got, &want, "called");
        assert!(got.iter().any(|&near| near > 0.0));
    }
}
