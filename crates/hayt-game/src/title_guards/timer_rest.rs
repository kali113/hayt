//! Timers that add up frames keep the part of a millisecond each frame leaves
//! over.
//!
//! Once a frame the title turns a timer's step into milliseconds twice: with
//! the part left over carried to the next frame, for the timer's clock, and
//! cut off, for the frame's own count of milliseconds. Whatever adds up that
//! count loses the part: 4 % of the time at 120 frames a second (8 ms of
//! 8.33). In a step under 1/31 s the count is the carried one now. A longer
//! step, every one at 30 frames a second, has the title's count.

use super::Site;
#[cfg(windows)]
use super::Title;
use super::asm::{Code, Label};
use super::{SHORT_FRAME, asm::IF_NOT_BELOW};

/// `mov [rcx+0x10], edx; vdivss xmm0, xmm1, xmm0`: xmm0 is the step in
/// seconds, eax its milliseconds with the part carried, edx without.
const COUNT: Site = Site {
    at: 0x222_60F7,
    bytes: &[0x89, 0x51, 0x10, 0xC5, 0xF2, 0x5E, 0xC0],
};
/// `mov [rcx+0x10], edx`, and the same with eax.
const CUT: usize = 3;
const CARRIED: [u8; CUT] = [0x89, 0x41, 0x10];

fn stub(behind: usize) -> Vec<u8> {
    const LONG: Label = Label(0);
    let divide = &COUNT.bytes[CUT..];
    let mut code = Code::default();
    // pushfq; push rax; vmovd eax, xmm0; cmp eax, SHORT_FRAME; pop rax. Floats
    // that are not negative compare as their bits do.
    code.add(&[0x9C, 0x50, 0xC5, 0xF9, 0x7E, 0xC0, 0x3D])
        .add(&SHORT_FRAME.to_bits().to_le_bytes())
        .add(&[0x58]);
    code.when(IF_NOT_BELOW, LONG);
    code.add(&[0x9D]).add(&CARRIED).add(divide).leave(behind);
    code.here(LONG)
        .add(&[0x9D])
        .add(&COUNT.bytes[..CUT])
        .add(divide)
        .leave(behind)
        .done()
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&COUNT]) }?;
    let behind = title.base + COUNT.at + COUNT.bytes.len();
    // SAFETY: two whole instructions with no relative operand, compared above,
    // that no branch enters but at the first; the stub runs them.
    unsafe { title.together(|edits| edits.jump(COUNT.at, COUNT.bytes.len(), &stub(behind))) }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use crate::title_guards::testing::Image;

    /// Each frame's length in seconds.
    type Frames = fn(u32) -> f32;
    type Run = extern "system" fn(*mut [u32; 5], f32, u32, u32);

    /// An hour of frames whose lengths `step` gives, through the title's two
    /// instructions: the milliseconds added up, those the title's own count
    /// adds up, and the seconds that passed.
    fn an_hour(run: Run, mut step: impl FnMut(u32) -> f32) -> (u64, u64, f64) {
        let (mut sum, mut cut_sum, mut passed, mut rest) = (0u64, 0u64, 0f64, 0f32);
        let mut frame = 0;
        while passed < 3600.0 {
            let seconds = step(frame);
            let all = seconds * 1000.0 + rest;
            let whole = all as u32;
            rest = all - whole as f32;
            let cut = (seconds * 1000.0) as u32;
            let mut timer = [0u32; 5];
            run(&mut timer, seconds, whole, cut);
            sum += u64::from(timer[4]);
            cut_sum += u64::from(cut);
            passed += f64::from(seconds);
            frame += 1;
        }
        (sum, cut_sum, passed)
    }

    #[test]
    fn an_hour_of_frames_is_an_hour_of_milliseconds() {
        let image = Image::new(&[&COUNT]);
        // mov eax, r8d; mov edx, r9d; vmovaps xmm0, xmm1
        let enter = [0x44, 0x89, 0xC0, 0x44, 0x89, 0xCA, 0xC5, 0xF8, 0x28, 0xC1];
        image.write(COUNT.at - enter.len(), &enter);
        image.write(COUNT.at + COUNT.bytes.len(), &[0xC3]);
        // SAFETY: the code just written, for this signature.
        let run: Run = unsafe { std::mem::transmute(image.base + COUNT.at - enter.len()) };
        // The count is at +0x10.
        let thirty = |_: u32| -> f32 { 1.0 / 30.0 };
        let uneven = |frame: u32| {
            [1.0 / 120.0, 1.0 / 47.0, 1.0 / 90.0, 1.0 / 33.0, 1.0 / 240.0][frame as usize % 5]
        };
        let (sum, cut, _) = an_hour(run, |_| 1.0 / 120.0);
        assert_eq!(sum, cut, "the title as it is");
        assert!(sum < 3_500_000, "loses 4 %: {sum}");
        image.refuses_other_code(&[&COUNT], place);
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        let rates: [(&str, Frames); 3] = [
            ("60", |_| 1.0 / 60.0),
            ("120", |_| 1.0 / 120.0),
            ("uneven", uneven),
        ];
        for (what, frames) in rates {
            let (sum, _, passed) = an_hour(run, frames);
            let off = sum as f64 - passed * 1000.0;
            assert!(off.abs() < 34.0, "{what}: {off} ms in an hour");
        }
        // At 30 and slower, the title's own count, to the last millisecond.
        for frames in [&thirty as &dyn Fn(u32) -> f32, &|_| 1.0 / 20.0, &|f| {
            0.0333 + (f % 3) as f32 * 0.0001
        }] {
            let (sum, cut, _) = an_hour(run, frames);
            assert_eq!(sum, cut);
        }
    }
}
