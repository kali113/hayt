//! The three functions against the same sums written out one sample at a time.

use super::*;
use crate::four::supported;

/// Numbers in `-1.0..1.0`, the same ones each time.
struct Dice(u32);

impl Dice {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / (1 << 23) as f32 - 1.0
    }

    fn block(&mut self) -> [f32; 256] {
        std::array::from_fn(|_| self.next())
    }

    /// The coefficients of a stable filter: its two poles are inside the unit circle.
    fn filter(&mut self) -> [f32; 5] {
        let (radius, turn) = (0.49 * self.next() + 0.5, 3.1 * self.next().abs());
        [self.next(), self.next(), self.next(), -2.0 * radius * turn.cos(), radius * radius]
    }

    /// A low pass, a high pass or a peak at 20 Hz to 20 kHz, of 48,000 samples a second.
    fn tone(&mut self, kind: usize) -> [f32; 5] {
        let turn = std::f32::consts::TAU * 20.0 * 1000.0f32.powf(self.next().abs()) / 48000.0;
        let (sin, cos) = turn.sin_cos();
        let alpha = sin / (2.0 * (0.5 + 7.0 * self.next().abs()));
        let gain = 1.0 + self.next().abs();
        let (up, down) = (1.0 + cos, 1.0 - cos);
        let [b0, b1, b2, a0, a1, a2] = match kind {
            0 => [down / 2.0, down, down / 2.0, 1.0 + alpha, -2.0 * cos, 1.0 - alpha],
            1 => [up / 2.0, -up, up / 2.0, 1.0 + alpha, -2.0 * cos, 1.0 - alpha],
            _ => [
                1.0 + alpha * gain,
                -2.0 * cos,
                1.0 - alpha * gain,
                1.0 + alpha / gain,
                -2.0 * cos,
                1.0 - alpha / gain,
            ],
        };
        [b0, b1, b2, a1, a2].map(|c| c / a0)
    }
}

fn run_filter(block: &mut [f32; 256], [b0, b1, b2, a1, a2]: [f32; 5], state: &mut [f32; 4]) {
    // SAFETY: every test asks for what it needs first; both are ours.
    unsafe { filter(block, b0, b1, b2, a1, a2, state) }
}

fn run_twice(block: &mut [f32; 256], [b0, b1, b2, a1, a2]: [f32; 5], state: &mut [f32; 4]) {
    // SAFETY: as above.
    unsafe { twice(block, b0, b1, b2, a1, a2, state) }
}

fn loudest(block: &[f64]) -> f64 {
    block.iter().fold(1.0, |a, b| a.max(b.abs()))
}

/// The filter's own sums, one product at a time in the order of the title's.
fn plain_filter(block: &mut [f32; 256], [b0, b1, b2, a1, a2]: [f32; 5], state: &mut [f32; 4]) {
    // Per sample its factors: x3 x2 x1 x0, x' x'' y' y''.
    let own = [
        [0.0, 0.0, 0.0, b0, b1, b2, -a1, -a2],
        [0.0, 0.0, b0, b1, b2, 0.0, -a2, 0.0],
        [0.0, b0, b1, b2, 0.0, 0.0, 0.0, 0.0],
        [b0, b1, b2, 0.0, 0.0, 0.0, 0.0, 0.0],
    ];
    let mut rows = own;
    for n in 1..4 {
        for i in 0..8 {
            rows[n][i] = rows[n - 1][i].mul_add(-a1, own[n][i]);
            if n > 1 {
                rows[n][i] = rows[n - 2][i].mul_add(-a2, rows[n][i]);
            }
        }
    }
    for four in block.as_chunks_mut::<4>().0 {
        let [x0, x1, x2, x3] = *four;
        let [out1, out2, in1, in2] = *state;
        *four = rows.map(|m| {
            let low = m[6].mul_add(out1, in1 * m[4]);
            let high = m[7].mul_add(out2, in2 * m[5]);
            let low = m[2].mul_add(x1, x3.mul_add(m[0], low));
            let high = m[3].mul_add(x0, x2.mul_add(m[1], high));
            high + low
        });
        *state = [four[3], four[2], x3, x2];
    }
}

#[test]
fn the_filter_has_the_bits_of_its_sums_one_at_a_time_and_is_the_filter() {
    if !supported() {
        return;
    }
    let mut dice = Dice(1);
    for _ in 0..200 {
        let by = dice.filter();
        let (mut state, mut same, mut exact) = ([0.0f32; 4], [0.0f32; 4], [0.0f64; 4]);
        // Three blocks, so that the state carries over.
        for _ in 0..3 {
            let input = dice.block();
            let want = input.map(|x| {
                let ([y1, y2, x1, x2], [b0, b1, b2, a1, a2], x) = (exact, by.map(f64::from), f64::from(x));
                let y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
                exact = [y, y1, x, x1];
                y
            });
            let (mut ours, mut plain) = (input, input);
            run_filter(&mut ours, by, &mut state);
            plain_filter(&mut plain, by, &mut same);
            assert_eq!(ours.map(f32::to_bits), plain.map(f32::to_bits));
            assert_eq!(state.map(f32::to_bits), same.map(f32::to_bits));
            assert_eq!(state, [ours[255], ours[254], input[255], input[254]]);
            for (n, (&got, want_n)) in ours.iter().zip(want).enumerate() {
                assert!((f64::from(got) - want_n).abs() <= 2e-4 * loudest(&want), "sample {n}: {got} for {want_n}");
            }
        }
    }
}

/// One pass with next to no rounding, from the `s` and `t` that the pass keeps.
fn exact_pass(by: [f32; 5], [s, t]: &mut [f64; 2], x: f64) -> f64 {
    let [b0, b1, b2, a1, a2] = by.map(f64::from);
    let y = b0 * x + *s;
    (*s, *t) = (b1 * x - a1 * y + *t, b2 * x - a2 * y);
    y
}

/// One pass as the title does it, sample by sample in 32 bits.
fn short_pass([b0, b1, b2, a1, a2]: [f32; 5], [s, t]: &mut [f32; 2], x: f32) -> f32 {
    let y = b0.mul_add(x, *s);
    (*s, *t) = ((-a1).mul_add(y, b1.mul_add(x, *t)), b2 * x - a2 * y);
    y
}

#[test]
fn twice_is_two_passes_nearer_the_exact_ones_than_in_32_bits() {
    if !supported() {
        return;
    }
    let mut dice = Dice(3);
    for kind in 0..4 {
        let (mut ours_off, mut short_off) = (0.0f64, 0.0f64);
        for _ in 0..100 {
            let by = if kind == 3 { dice.filter() } else { dice.tone(kind) };
            let mut state = [0.0f32; 4];
            let (mut exact, mut short) = ([[0.0f64; 2]; 2], [[0.0f32; 2]; 2]);
            let (mut off, mut loud) = ([0.0f64; 2], 0.0f64);
            for _ in 0..12 {
                let input = dice.block();
                let want = input.map(|x| exact.iter_mut().fold(f64::from(x), |x, pass| exact_pass(by, pass, x)));
                let in_32 = input.map(|x| short.iter_mut().fold(x, |x, pass| short_pass(by, pass, x)));
                let mut ours = input;
                run_twice(&mut ours, by, &mut state);
                for (n, want) in want.into_iter().enumerate() {
                    loud += want * want;
                    off[0] += (f64::from(ours[n]) - want).powi(2);
                    off[1] += (f64::from(in_32[n]) - want).powi(2);
                }
            }
            let off = off.map(|off| (off / loud).sqrt());
            assert!(off[0] < 1e-3, "{by:?}: off by {} of the sound", off[0]);
            ours_off += off[0];
            short_off += off[1];
        }
        assert!(ours_off <= 1.2 * short_off, "kind {kind}: {ours_off} against {short_off}");
    }
}

#[test]
fn resampling_reads_the_line_between_two_samples() {
    if !supported() {
        return;
    }
    let mut dice = Dice(5);
    let ends = [i16::MIN, i16::MAX];
    let source: Vec<i16> =
        (0..300).map(|n| if n % 50 < 2 { ends[n % 2] } else { (dice.next() * 32767.0) as i16 }).collect();
    for round in 0..500u32 {
        let step = if round == 0 { 0.999_999_94 } else { dice.next().abs().clamp(1e-3, 0.999_999_94) };
        let from = dice.next().abs();
        let count = if round % 3 == 0 { round % 257 } else { 256 };
        let mut out = [[9.0f32; 8]; 33];
        // SAFETY: the last place is before 258 of 300 samples.
        unsafe { resample(count, step, from, source.as_ptr(), out.as_mut_ptr()) };
        let made = count.div_ceil(8) as usize;
        // The sums one at a time.
        let mut at: [f32; 8] = std::array::from_fn(|n| step.mul_add(n as f32, from));
        for (n, got) in out[..made].iter().enumerate() {
            for i in 0..8 {
                let whole = at[i] as i32;
                let [a, b] = [whole, whole + 1].map(|s| f32::from(source[s as usize]));
                let a = a * (1.0 / 32767.0);
                let down = b.mul_add(-1.0 / 32767.0, a);
                let want = (whole as f32 - at[i]).mul_add(down, a);
                assert_eq!(got[i].to_bits(), want.to_bits(), "round {round}, sample {}", n * 8 + i);
                let place = f64::from(from) + f64::from(step) * (n * 8 + i) as f64;
                let [a, b] = [place as usize, place as usize + 1].map(|s| f64::from(source[s]) / 32767.0);
                let line = a + (b - a) * place.fract();
                // The place itself is rounded, up to 256.
                assert!((f64::from(got[i]) - line).abs() < 4e-4, "sample {} at {place}", n * 8 + i);
            }
            at = at.map(|at| at + step * 8.0);
        }
        assert_eq!(out[made], [9.0; 8], "nothing past the count");
    }
}

#[test]
fn the_time_written_is_the_one_the_hand_over_reads() {
    let aimed = |(at, code): (usize, &[u8]), len: usize| {
        at as i64 + len as i64 + i64::from(i32::from_le_bytes(code[2..6].try_into().unwrap()))
    };
    assert_eq!(aimed((TIME.0, &TIME.1), 10), aimed((TIME_READ.0, &TIME_READ.1), 7));
    assert_eq!(TIME.1[TWO..TWO + 4], 2u32.to_le_bytes());
    assert!(TIME.0 < HAND_OVER.rva && TIME_READ.0 > HAND_OVER.rva);
    assert!(TIME_READ.0 + TIME_READ.1.len() < HAND_OVER.rva + HAND_OVER.len.unwrap());
}

/// An image of our own with only the functions' entries, whole instructions up to their ends.
#[cfg(windows)]
#[test]
fn only_an_image_with_all_the_code_is_changed() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
    };
    use crate::title_function::replace_all;
    if !supported() {
        return;
    }
    let size = RESAMPLE.rva + 0x1000;
    // SAFETY: memory of our own, laid out as the title's image is at the places used, and only those run.
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE).cast::<u8>();
        assert!(!base.is_null());
        let write = |at: usize, bytes: &[u8]| std::ptr::copy_nonoverlapping(bytes.as_ptr(), base.add(at), bytes.len());
        for f in [&FILTER, &TWICE, &RESAMPLE, &HAND_OVER] {
            base.add(f.rva).write_bytes(0x90, f.len.unwrap());
            write(f.rva, f.entry);
        }
        write(TIME_READ.0, &TIME_READ.1);
        write(TIME.0, &TIME.1);
        let base = base as usize;
        let ours = [
            (&FILTER, filter as *const () as usize),
            (&TWICE, twice as *const () as usize),
            (&RESAMPLE, resample as *const () as usize),
        ];
        // One byte off in the last one: nothing changes in any.
        write(RESAMPLE.rva, &[0x49]);
        assert!(replace_all(base, size, &ours).is_err());
        assert!(FILTER.is_in(base, size) && TWICE.is_in(base, size));
        write(RESAMPLE.rva, &[0x48]);
        assert!(replace_all(base, RESAMPLE.rva + 0x100, &ours).is_err());
        replace_all(base, size, &ours).unwrap();
        type Resample = unsafe extern "system" fn(u32, f32, f32, *const i16, *mut [f32; 8]);
        let placed = std::mem::transmute::<usize, Resample>(base + RESAMPLE.rva);
        let (source, mut out) = ([32767i16, 0, 32767, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [[9.0f32; 8]]);
        placed(8, 0.5, 0.0, source.as_ptr(), out.as_mut_ptr());
        assert_eq!(out, [[1.0, 0.5, 0.0, 0.5, 1.0, 0.5, 0.0, 0.0]]);

        write(TIME_READ.0, &[0x84]);
        assert!(direct(base, size).is_err());
        write(TIME_READ.0, &TIME_READ.1);
        direct(base, size).unwrap();
        assert_eq!(*((base + TIME.0 + TWO) as *const u8), 0);
        assert!(direct(base, size).is_err(), "written once");
        VirtualFree(base as *mut _, 0, MEM_RELEASE);
    }
}
