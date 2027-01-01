//! A photo of the phone is taken once its flash has faded.
//!
//! The camera starts its white flash and asks for the photo in the same
//! update; the request then goes one step further in each frame, some eight in
//! all, and the copy is of the picture with the flash laid over it. At 30
//! frames a second that is 270 ms and the flash is over; at 120 it is 70 ms
//! and the photo keeps a white veil. In frames under 1/31 s, while white still
//! lies over the picture, the copy is told, the title's own way, that it has
//! nothing to copy: the order stands and the next frame asks again.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

#[cfg(windows)]
use super::Title;
use super::asm::Code;
use super::{SHORT_FRAME, Site};

/// `vmovss xmm2, [rdi+0x10ff0]`: the pass reads how much white it lays over
/// the picture, where the copy's caller keeps it.
const WHITE: Site = Site {
    at: 0x17C_1AAA,
    bytes: &[0xC5, 0xFA, 0x10, 0x97, 0xF0, 0x0F, 0x01, 0x00],
};
const ALPHA: u32 = 0x1_0FF0;
/// The call of `copy(picture)`.
const CALL: Site = Site {
    at: 0x17C_1B25,
    bytes: &[0xE8, 0xA6, 0xE9, 0x0F, 0x01],
};
const COPY: usize = 0x28C_04D0;
/// What the copy goes on to, `step(picture or none)`: its prologue.
const STEP: Site = Site {
    at: 0x28C_0520,
    bytes: &[0x41, 0x57, 0x41, 0x56, 0x56],
};
/// The seconds of the frame (f32), the title's game timer.
const FRAME_SECONDS: usize = 0xABB_EF4C;
const SITES: [&Site; 3] = [&WHITE, &CALL, &STEP];

/// Less than one step of 255 cannot be seen.
const FADED: f32 = 1.0 / 255.0;
/// Another white picture may stay: no photo waits longer.
const MOST: Duration = Duration::from_secs(1);

static COPY_AT: AtomicUsize = AtomicUsize::new(0);
static STEP_AT: AtomicUsize = AtomicUsize::new(0);
static TIME_AT: AtomicUsize = AtomicUsize::new(0);
static WAIT: Mutex<Wait> = Mutex::new(Wait(None));

/// Since when white lies over the picture.
struct Wait(Option<Instant>);

impl Wait {
    /// Whether a photo of a picture under so much white, in a frame of `time`
    /// seconds, has to wait.
    fn waits(&mut self, alpha: f32, time: f32, now: Instant) -> bool {
        if alpha > FADED && time < SHORT_FRAME {
            now.saturating_duration_since(*self.0.get_or_insert(now)) < MOST
        } else {
            self.0 = None;
            false
        }
    }
}

extern "system" fn copy(picture: usize, alpha: f32) -> u64 {
    // SAFETY: a word of the title's image, set before the stub was placed.
    let time = unsafe { (TIME_AT.load(Ordering::Acquire) as *const f32).read_volatile() };
    let waits =
        WAIT.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .waits(alpha, time, Instant::now());
    let (next, picture) = if waits {
        (&STEP_AT, 0)
    } else {
        (&COPY_AT, picture)
    };
    // SAFETY: the title's functions, each with one argument; 0 is what the
    // first gives the second when there is nothing to copy.
    let next: extern "system" fn(usize) -> u64 =
        unsafe { std::mem::transmute(next.load(Ordering::Acquire)) };
    next(picture)
}

fn stub(behind: usize) -> Vec<u8> {
    let mut code = Code::default();
    // vmovss xmm1, [rdi+ALPHA]; mov rax, copy; call rax: at a call of the
    // title's, so the stack is as a call needs it.
    code.add(&[0xC5, 0xFA, 0x10, 0x8F])
        .add(&ALPHA.to_le_bytes());
    code.load([0x48, 0xB8], copy as *const () as usize)
        .add(&[0xFF, 0xD0])
        .leave(behind)
        .done()
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&SITES) }?;
    COPY_AT.store(title.address(COPY, 1)?, Ordering::Release);
    STEP_AT.store(title.address(STEP.at, 1)?, Ordering::Release);
    TIME_AT.store(title.address(FRAME_SECONDS, 4)?, Ordering::Release);
    let behind = title.base + CALL.at + CALL.bytes.len();
    // SAFETY: one whole call, compared above, that the stub makes in its place.
    unsafe { title.together(|edits| edits.jump(CALL.at, CALL.bytes.len(), &stub(behind))) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_call_and_the_read_are_the_titles() {
        let by = i32::from_le_bytes(CALL.bytes[1..].try_into().unwrap());
        assert_eq!((CALL.at + 5).wrapping_add_signed(by as isize), COPY);
        assert_eq!(WHITE.bytes[4..], ALPHA.to_le_bytes());
    }

    /// A flash that takes a fifth of a second, and a request that takes eight
    /// frames: the white in the photo.
    fn photographed(frames_a_second: u32, wait: bool) -> (f32, u32) {
        let start = Instant::now();
        let mut held = Wait(None);
        let time = 1.0 / frames_a_second as f32;
        for frame in 8.. {
            let passed = frame as f32 * time;
            let alpha = (1.0 - passed / 0.2).max(0.0);
            let now = start + Duration::from_secs_f32(passed);
            if !(wait && held.waits(alpha, time, now)) {
                return (alpha, frame);
            }
        }
        unreachable!()
    }

    #[test]
    fn a_photo_waits_for_the_flash_above_thirty_frames_only() {
        assert!(photographed(120, false).0 > 0.6);
        for rate in [60, 120, 240] {
            let (alpha, frame) = photographed(rate, true);
            assert!(alpha <= FADED && frame as f32 / rate as f32 <= 0.2 + 2.0 / rate as f32);
        }
        assert_eq!(photographed(30, true), photographed(30, false));
        // A white that stays is waited for once, for a second.
        let (start, mut held) = (Instant::now(), Wait(None));
        assert!(held.waits(1.0, 0.008, start));
        assert!(!held.waits(1.0, 0.008, start + MOST));
    }

    /// The stub runs in place of the call: the frame's white decides which of
    /// the title's two functions is called.
    #[cfg(windows)]
    #[test]
    fn the_copy_gets_nothing_while_the_picture_is_white() {
        use crate::title_guards::testing::Image;
        extern "system" fn copied(picture: usize) -> u64 {
            100 + picture as u64
        }
        extern "system" fn stepped(picture: usize) -> u64 {
            200 + picture as u64
        }
        let image = Image::new(&SITES);
        // push rdi; sub rsp, 20h; mov rdi, rdx ... add rsp, 20h; pop rdi; ret
        let enter = [0x57, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xD7];
        image.write(CALL.at - enter.len(), &enter);
        image.write(
            CALL.at + CALL.bytes.len(),
            &[0x48, 0x83, 0xC4, 0x20, 0x5F, 0xC3],
        );
        image.write(FRAME_SECONDS, &(1.0f32 / 120.0).to_le_bytes());
        image.refuses_other_code(&SITES, place);
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        COPY_AT.store(copied as *const () as usize, Ordering::Release);
        STEP_AT.store(stepped as *const () as usize, Ordering::Release);
        let mut camera = vec![0f32; ALPHA as usize / 4 + 1];
        // SAFETY: the code just written, for this signature.
        let run: extern "system" fn(usize, *const f32) -> u64 =
            unsafe { std::mem::transmute(image.base + CALL.at - enter.len()) };
        assert_eq!(run(7, camera.as_ptr()), 107);
        camera[ALPHA as usize / 4] = 0.5;
        assert_eq!(run(7, camera.as_ptr()), 200);
        image.write(FRAME_SECONDS, &(1.0f32 / 30.0).to_le_bytes());
        assert_eq!(run(7, camera.as_ptr()), 107);
    }
}
