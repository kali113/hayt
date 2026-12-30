//! `HAYT_MIXER_MATH` (on; `0` leaves the title's): the tone filters and the resampler of the title's sound mixer, four
//! samples at a time. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//!
//! The mixer works on blocks of 256 samples, 5.33 ms of sound. In busy stretches a quarter to two fifths of its time goes
//! to three functions, which the title has in 256-bit x86 instructions or one sample at a time, and which a translator
//! has to take apart:
//!
//! - a second-order filter ([`filter`]). The same products added in the same order as the title's, so the same samples
//!   where the processor rounds alike;
//! - the same filter twice in a row ([`twice`]), in numbers of 64 bits: its samples are nearer the exact ones than sums
//!   in 32 bits, sample by sample, are;
//! - the resampler of voices that play slower than they were recorded ([`resample`]), the title's sums.
//!
//! Under the ARM64 Wine these run as native code and are not translated at all. Not measured on any Apple GPU family yet.
//!
//! `HAYT_MIXER_DIRECT` (on; `0` leaves the title's): the mixer's thread mixes each block itself. The title offers every
//! block to its job threads, sleeps 2 ms for one of them to take it, and waits for that thread or mixes the block itself
//! when none came. The job threads have no sound priority, so with every core busy the mixer waits for them. With a time
//! of 0 the title's own code offers nothing and mixes at once. That time is written in one place as the mixer starts.

use crate::four::{D2, F4, Samples, Whole};
use crate::title_function::Function;

/// `filter(block, b0, b1, b2, a1, a2, state)`: push rbp, rsi, rdi, rbx; sub rsp, 5B8h.
const FILTER: Function = Function {
    name: "the mixer's second-order filter",
    rva: 0x4dc_d7d0,
    entry: &[0x55, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0xb8, 0x05, 0x00, 0x00],
    len: Some(0x7ef),
};
/// The same arguments: sub rsp, 68h; vmovaps [rsp+50h], xmm11.
const TWICE: Function = Function {
    name: "the mixer's second-order filter twice in a row",
    rva: 0x4dc_cdd0,
    entry: &[0x48, 0x83, 0xec, 0x68, 0xc5, 0x78, 0x29, 0x5c, 0x24, 0x50],
    len: Some(0xf4),
};
/// `resample(count, step, from, source, out)`: sub rsp, 68h; vmovdqa [rsp+50h], xmm11.
const RESAMPLE: Function = Function {
    name: "the mixer's resampler",
    rva: 0x4fc_7ac0,
    entry: &[0x48, 0x83, 0xec, 0x68, 0xc5, 0x79, 0x7f, 0x5c, 0x24, 0x50],
    len: Some(0x142),
};

/// The mixer's hand-over, which reads the time: push rsi; push rdi; sub rsp, 28h; mov rax, [rcx].
const HAND_OVER: Function = Function {
    name: "the mixer's hand-over",
    rva: 0x43a_e230,
    entry: &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x8b, 0x01],
    len: Some(0xd7),
};
/// In it, `cmp dword [the time], 0`.
const TIME_READ: (usize, [u8; 7]) = (0x43a_e24c, [0x83, 0x3d, 0x35, 0xb7, 0x73, 0x05, 0x00]);
/// `mov dword [the time], 2`, and the first bytes of the next instruction.
const TIME: (usize, [u8; 13]) =
    (0x43a_64dd, [0xc7, 0x05, 0xa1, 0x34, 0x74, 0x05, 0x02, 0x00, 0x00, 0x00, 0x48, 0x89, 0x05]);
/// Where in it the 2 is.
const TWO: usize = 6;

/// `y = b0 x + b1 x' + b2 x'' - a1 y' - a2 y''` over `block`, in place. `state` is the last two samples out, then the last
/// two in, the newer first.
///
/// Four samples out are a sum over the four in and the four of `state`. Each sample's row of factors is its own, plus
/// `-a1` and `-a2` times the rows of the two samples before.
#[inline(always)]
fn filter_sums(block: &mut [f32; 256], [b0, b1, b2, a1, a2]: [f32; 5], state: &mut [f32; 4]) {
    let (n1, n2) = (-a1, -a2);
    let (by_n1, by_n2, none) = (F4::splat(n1), F4::splat(n2), F4::splat(0.0));
    // The rows, each in two halves: over the samples in, newest first, and over the state.
    let new0 = F4::new([0.0, 0.0, 0.0, b0]);
    let old0 = F4::new([b1, b2, n1, n2]);
    let new1 = new0.times_plus(by_n1, F4::new([0.0, 0.0, b0, b1]));
    let old1 = old0.times_plus(by_n1, F4::new([b2, 0.0, n2, 0.0]));
    let new2 = new0.times_plus(by_n2, new1.times_plus(by_n1, F4::new([0.0, b0, b1, b2])));
    let old2 = old0.times_plus(by_n2, old1.times_plus(by_n1, none));
    let new3 = new1.times_plus(by_n2, new2.times_plus(by_n1, F4::new([b0, b1, b2, 0.0])));
    let old3 = old1.times_plus(by_n2, old2.times_plus(by_n1, none));
    let [by_x3, by_x2, by_x1, by_x0] = F4::turned([new0, new1, new2, new3]);
    let [by_in1, by_in2, by_out1, by_out2] = F4::turned([old0, old1, old2, old3]);
    let [mut out1, mut out2, mut in1, mut in2] = state.map(F4::splat);
    for four in block.as_chunks_mut::<4>().0 {
        let x = F4::new(*four);
        let low = by_out1.times_plus(out1, in1 * by_in1);
        let high = by_out2.times_plus(out2, in2 * by_in2);
        (in1, in2) = (x.lane::<3>(), x.lane::<2>());
        let low = by_x1.times_plus(x.lane::<1>(), in1.times_plus(by_x3, low));
        let high = by_x0.times_plus(x.lane::<0>(), in2.times_plus(by_x2, high));
        let y = high + low;
        *four = y.array();
        (out1, out2) = (y.lane::<3>(), y.lane::<2>());
    }
    *state = [out1, out2, in1, in2].map(|n| n.array()[0]);
}

/// The filter twice in a row over `block`, in place. For each sample `x`, `y = b0 x + s; s = b1 x - a1 y + t;
/// t = b2 x - a2 y`, and the same again from `y`. `state` is `s` and `t` of the first pass, then those of the second.
///
/// Four samples out are a sum over the four in and over `s` and `t`, and so are `s` and `t` four samples on. In 64 bits:
/// a filter of a low pitch, whose samples hang on hundreds before them, comes out far off with 32.
#[inline(always)]
fn twice_sums(block: &mut [f32; 256], by: [f32; 5], state: &mut [f32; 4]) {
    let [b0, b1, b2, a1, a2] = by.map(f64::from);
    // What comes out this many samples after a single 1 goes in, and after `s` alone was 1. `t` is `s` a sample later.
    let in0 = b0;
    let in1 = b1 - a1 * in0;
    let in2 = b2 - a1 * in1 - a2 * in0;
    let in3 = -a1 * in2 - a2 * in1;
    let in4 = -a1 * in3 - a2 * in2;
    let s1 = -a1;
    let s2 = -a1 * s1 - a2;
    let s3 = -a1 * s2 - a2 * s1;
    let s4 = -a1 * s3 - a2 * s2;
    // By what each counts in the first two samples out, in the other two, and in `s` and `t` after the four.
    let (early_x0, early_x1) = (D2::new([in0, in1]), D2::new([0.0, in0]));
    let (early_s, early_t) = (D2::new([1.0, s1]), D2::new([0.0, 1.0]));
    let (late_x0, late_x1) = (D2::new([in2, in3]), D2::new([in1, in2]));
    let (late_x2, late_x3) = (early_x0, early_x1);
    let (late_s, late_t) = (D2::new([s2, s3]), D2::new([s1, s2]));
    let (on_x0, on_x1) = (D2::new([in4, -a2 * in3]), D2::new([in3, -a2 * in2]));
    let (on_x2, on_x3) = (D2::new([in2, -a2 * in1]), D2::new([in1, b2 - a2 * in0]));
    let (on_s, on_t) = (D2::new([s4, -a2 * s3]), D2::new([s3, -a2 * s2]));
    let mut passes = D2::halves(F4::new(*state));
    for four in block.as_chunks_mut::<4>().0 {
        let [mut early, mut late] = D2::halves(F4::new(*four));
        for pass in &mut passes {
            let ([x0, x1], [x2, x3], [s, t]) = (early.each(), late.each(), pass.each());
            // `s` and `t` last: they wait for the samples before.
            early = s.times_plus(early_s, t.times_plus(early_t, x1.times_plus(early_x1, x0 * early_x0)));
            let first = x3.times_plus(late_x3, x2.times_plus(late_x2, x1.times_plus(late_x1, x0 * late_x0)));
            late = s.times_plus(late_s, t.times_plus(late_t, first));
            let first = x3.times_plus(on_x3, x2.times_plus(on_x2, x1.times_plus(on_x1, x0 * on_x0)));
            *pass = s.times_plus(on_s, t.times_plus(on_t, first));
        }
        *four = D2::join([early, late]).array();
    }
    *state = D2::join(passes).array();
}

/// `count` samples, rounded up to eight, of `source` read at `from`, `from + step` and so on, on the line between the two
/// samples there, as numbers of -1 to 1. `step` is less than one.
///
/// # Safety
/// `source` is as long as the last place asks for, and seven samples more; `out` has room for the samples.
#[inline(always)]
unsafe fn resample_sums(count: u32, step: f32, from: f32, source: *const i16, out: *mut [f32; 8]) {
    /// # Safety
    /// Eight samples at `near`, the first of which is number `whole[0]`; the other three are at most six further on.
    #[inline(always)]
    unsafe fn four(at: F4, whole: Whole, near: *const i16) -> F4 {
        // SAFETY: the caller's promise.
        let [a, b] = unsafe { Samples::load(near) }.pairs(whole);
        let a = a * F4::splat(1.0 / 32767.0);
        // Less the step to the next sample, times less the way there.
        let down = b.times_plus(F4::splat(-1.0 / 32767.0), a);
        (whole.numbers() - at).times_plus(down, a)
    }
    let (by, first, on) = (F4::splat(step), F4::splat(from), F4::splat(step * 8.0));
    let mut early = by.times_plus(F4::new([0.0, 1.0, 2.0, 3.0]), first);
    let mut late = by.times_plus(F4::new([4.0, 5.0, 6.0, 7.0]), first);
    for n in 0..count.div_ceil(8) as usize {
        let (whole_early, whole_late) = (Whole::of(early), Whole::of(late));
        let start = whole_early.first();
        // At most four on from there. The title reads sixteen samples from `start` on, whatever the step.
        let past = (whole_late.first().wrapping_sub(start) & 7) as usize;
        // SAFETY: the caller's promises.
        unsafe {
            let near = source.add(usize::from(start as u16));
            let out = out.add(n).cast::<f32>();
            four(early, whole_early, near).store(out);
            four(late, whole_late, near.add(past)).store(out.add(4));
        }
        (early, late) = (early + on, late + on);
    }
}

/// In place of the title's filter.
///
/// # Safety
/// [`crate::four::supported`]. `block` and `state` are the caller's alone meanwhile.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
unsafe extern "system" fn filter(
    block: *mut [f32; 256],
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    state: *mut [f32; 4],
) {
    // SAFETY: the caller's promise; the title aligns both to more than four bytes.
    unsafe { filter_sums(&mut *block, [b0, b1, b2, a1, a2], &mut *state) }
}

/// In place of the title's filter twice in a row.
///
/// # Safety
/// As [`filter`].
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
unsafe extern "system" fn twice(
    block: *mut [f32; 256],
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    state: *mut [f32; 4],
) {
    // SAFETY: the caller's promise.
    unsafe { twice_sums(&mut *block, [b0, b1, b2, a1, a2], &mut *state) }
}

/// In place of the title's resampler.
///
/// # Safety
/// [`crate::four::supported`], and as [`resample_sums`].
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
unsafe extern "system" fn resample(count: u32, step: f32, from: f32, source: *const i16, out: *mut [f32; 8]) {
    // SAFETY: the caller's promise.
    unsafe { resample_sums(count, step, from, source, out) }
}

/// Puts the three functions in, all or none, and has the mixer mix its blocks itself.
///
/// # Safety
/// The title's image is mapped at `base` for `size` bytes and stays mapped; no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn install(base: usize, size: usize) {
    use crate::title_function::{replace_all, wanted};
    if wanted("HAYT_MIXER_MATH") {
        let done = if crate::four::supported() {
            let ours = [
                (&FILTER, filter as *const () as usize),
                (&TWICE, twice as *const () as usize),
                (&RESAMPLE, resample as *const () as usize),
            ];
            // SAFETY: the caller's promise; ours have the title's signatures.
            unsafe { replace_all(base, size, &ours) }
        } else {
            Err("no AVX2 and FMA here".to_owned())
        };
        match done {
            Ok(()) => tracing::info!("mixer: its filters and its resampler are ours (HAYT_MIXER_MATH)"),
            Err(why) => tracing::warn!("mixer: its filters and its resampler stay the title's: {why}"),
        }
    }
    if wanted("HAYT_MIXER_DIRECT") {
        // SAFETY: the caller's promise.
        match unsafe { direct(base, size) } {
            Ok(()) => tracing::info!("mixer: its thread mixes each block itself (HAYT_MIXER_DIRECT)"),
            Err(why) => tracing::warn!("mixer: it offers its blocks to the job threads as before: {why}"),
        }
    }
}

/// # Safety
/// As [`install`].
#[cfg(windows)]
unsafe fn direct(base: usize, size: usize) -> Result<(), String> {
    let (read_at, read) = TIME_READ;
    let (at, old) = TIME;
    // SAFETY: the caller's promise; [`HAND_OVER`] is behind both places, so they are inside the image too.
    unsafe {
        if !HAND_OVER.is_in(base, size)
            || std::slice::from_raw_parts((base + read_at) as *const u8, read.len()) != read
        {
            return Err(format!("{} at title+{:#x} is not the code expected", HAND_OVER.name, HAND_OVER.rva));
        }
        let mut new = old;
        new[TWO] = 0;
        crate::detour::patch(base + at, &old, &new).map_err(|why| why.to_string())
    }
}

#[cfg(test)]
mod tests;
