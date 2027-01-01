//! A save waits for its memory as long as on the console, whatever the frame
//! rate.
//!
//! The title asks for the buffer a save is written from with a number of
//! frames to wait, meant at 30 a second (100 frames: 3.3 seconds). At 60 it
//! gave up after half that time and the save failed. The request and the
//! question whether it ran out keep the time in the title's unpaused
//! milliseconds now. The title's own functions still ask for the buffer, look
//! whether it is there and let it go: only the time that lies in the handle
//! between them is ours. Nothing of the save's data or files changes.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use super::Site;
#[cfg(windows)]
use super::Title;

/// `request(handle, bytes, kind, category, frames)`: push r15; push r14; push rsi.
const REQUEST: Site = Site { at: 0x142_0E90, bytes: &[0x41, 0x57, 0x41, 0x56, 0x56] };
/// `expired(handle) -> bool`: push rsi; sub rsp, 20h.
const EXPIRED: Site = Site { at: 0x259_67D0, bytes: &[0x56, 0x48, 0x83, 0xEC, 0x20] };
/// Where the title takes the time since a script began: `mov eax, [clock];
/// sub eax, [then]`. The displacement names the clock.
const CLOCK_READ: Site =
    Site { at: 0x1F6_8F41, bytes: &[0x8B, 0x05, 0x21, 0xA8, 0x9D, 0x08, 0x2B, 0x05, 0x23, 0xA8, 0x9D, 0x08] };
/// Milliseconds the title ran without a pause (u32).
const CLOCK: usize = 0xA94_3768;
const SITES: [&Site; 3] = [&REQUEST, &EXPIRED, &CLOCK_READ];

/// In the handle: when the wait ends, 0 for never. The title keeps a frame's
/// number there, we a time.
const DEADLINE: usize = 4;
const CONSOLE_FRAMES_PER_SECOND: u64 = 30;

type Request = unsafe extern "system" fn(*mut u8, u64, u32, u32, u32) -> usize;
type Expired = unsafe extern "system" fn(*mut u8) -> u8;

static REQUEST_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static EXPIRED_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static CLOCK_AT: AtomicUsize = AtomicUsize::new(0);
/// Both hooks are in: one alone would mix frames and milliseconds, and then
/// leaves the title's number as it is.
static BOTH: AtomicBool = AtomicBool::new(false);

fn now() -> u32 {
    // The title's clock, which another thread of its writes.
    // SAFETY: an aligned word of the title's image, read only.
    unsafe { AtomicU32::from_ptr(CLOCK_AT.load(Ordering::Relaxed) as *mut u32) }.load(Ordering::Acquire)
}

/// The time `frames` of the console after `now`, never 0. The clock wraps.
fn deadline_after(now: u32, frames: u32) -> u32 {
    let allowed = (u64::from(frames) * 1000 / CONSOLE_FRAMES_PER_SECOND).min(i32::MAX as u64) as u32;
    now.wrapping_add(allowed).max(1)
}

/// # Safety
/// The arguments are the title's.
unsafe extern "system" fn request(handle: *mut u8, bytes: u64, kind: u32, category: u32, frames: u32) -> usize {
    // SAFETY: stored before the detour was placed: the request as it was,
    // with its own arguments, and then the word it wrote last.
    unsafe {
        let original: Request = std::mem::transmute(REQUEST_ORIGINAL.load(Ordering::Acquire));
        let answer = original(handle, bytes, kind, category, frames);
        let deadline = handle.add(DEADLINE).cast::<u32>();
        if BOTH.load(Ordering::Acquire) && deadline.read() != 0 {
            deadline.write(deadline_after(now(), frames));
        }
        answer
    }
}

/// # Safety
/// The argument is the title's.
unsafe extern "system" fn expired(handle: *mut u8) -> u8 {
    // SAFETY: as in `request`.
    unsafe {
        let original: Expired = std::mem::transmute(EXPIRED_ORIGINAL.load(Ordering::Acquire));
        let deadline = handle.add(DEADLINE).cast::<u32>();
        let ours = deadline.read();
        if !BOTH.load(Ordering::Acquire) || ours == 0 {
            return original(handle);
        }
        let over = now().wrapping_sub(ours) as i32;
        if over <= 0 {
            return 0;
        }
        // Frame 1 is long past: the title looks whether the buffer came
        // after all, and lets the request go if not.
        deadline.write(1);
        let answer = original(handle);
        if answer == 0 {
            deadline.write(ours);
        } else {
            tracing::warn!("title guards: a buffer's memory did not come in time ({over} ms over)");
        }
        answer
    }
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&SITES) }?;
    CLOCK_AT.store(title.address(CLOCK, 4)?, Ordering::Relaxed);
    let hooks = [
        (REQUEST, request as *const () as usize, &REQUEST_ORIGINAL),
        (EXPIRED, expired as *const () as usize, &EXPIRED_ORIGINAL),
    ];
    for (site, hook, original) in hooks {
        // SAFETY: whole instructions of the function's entry with no
        // relative operand, compared above; the hook has its signature. One
        // without the other runs the title's function alone (`BOTH`).
        unsafe { hayt_loader::detour(title.base + site.at, site.bytes, &[], hook, original) }
            .map_err(|e| format!("title+{:#x}: {e}", site.at))?;
    }
    BOTH.store(true, Ordering::Release);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_clock_is_the_one_the_title_reads() {
        let by = i32::from_le_bytes(CLOCK_READ.bytes[2..6].try_into().unwrap());
        assert_eq!((CLOCK_READ.at + 6).wrapping_add_signed(by as isize), CLOCK);
    }

    #[test]
    fn frames_are_the_consoles() {
        assert_eq!(deadline_after(1_000, 100), 4_333);
        assert_eq!(deadline_after(u32::MAX - 1_000, 100), 2_332, "the clock wraps");
        assert_eq!(deadline_after(0u32.wrapping_sub(3_333), 100), 1, "0 means never");
        assert_eq!(deadline_after(0, u32::MAX), i32::MAX as u32);
    }

    /// The only test that places these hooks.
    #[cfg(windows)]
    #[test]
    fn a_save_waits_as_long_at_every_frame_rate() {
        use crate::title_guards::testing::Image;
        use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
        static FRAME: AtomicU32 = AtomicU32::new(0);
        static RESIDENT: AtomicBool = AtomicBool::new(false);
        static ASKED: AtomicU32 = AtomicU32::new(0);

        // The title's functions as they work, by frames.
        extern "system" fn title_request(handle: *mut u32, bytes: u64, kind: u32, category: u32, frames: u32) {
            assert_eq!((bytes, kind, category), (1_546_697, 1, 0x29));
            let deadline = if frames == 0 { 0 } else { FRAME.load(SeqCst) + frames };
            // SAFETY: the test's handle.
            unsafe { handle.cast::<[u32; 2]>().write([0x62, deadline]) };
        }
        extern "system" fn title_expired(handle: *mut u32) -> u8 {
            ASKED.fetch_add(1, SeqCst);
            // SAFETY: the test's handle.
            unsafe {
                let deadline = handle.add(1).read();
                if deadline == 0 || RESIDENT.load(SeqCst) || FRAME.load(SeqCst) <= deadline {
                    return 0;
                }
                handle.cast::<[u32; 2]>().write([0, 0]);
            }
            1
        }
        let image = Image::new(&SITES);
        // Behind each entry, the pushes undone and a jump to the stand-in.
        let jump = |undo: &[u8], to: usize| {
            let mut code = undo.to_vec();
            code.extend([0x48, 0xB8]); // mov rax, to; jmp rax
            code.extend((to as u64).to_le_bytes());
            code.extend([0xFF, 0xE0]);
            code
        };
        let end = REQUEST.at + REQUEST.bytes.len();
        image.write(end, &jump(&[0x5E, 0x41, 0x5E, 0x41, 0x5F], title_request as *const () as usize));
        let end = EXPIRED.at + EXPIRED.bytes.len();
        image.write(end, &jump(&[0x48, 0x83, 0xC4, 0x20, 0x5E], title_expired as *const () as usize));
        image.write(CLOCK, &[0; 4]);
        // SAFETY: the code just written, for these signatures.
        let (request, expired) = unsafe {
            (
                std::mem::transmute::<usize, Request>(image.base + REQUEST.at),
                std::mem::transmute::<usize, Expired>(image.base + EXPIRED.at),
            )
        };
        let gives_up = |fps: u32| {
            let at = |frame: u32| {
                FRAME.store(1_000 + frame, SeqCst);
                let ms = 50_000 + frame * 1000 / fps;
                image.write(CLOCK, &ms.to_le_bytes());
                ms - 50_000
            };
            let mut handle = [9u32; 2];
            let handle = handle.as_mut_ptr().cast::<u8>();
            at(0);
            // SAFETY: the test's handle.
            unsafe { request(handle, 1_546_697, 1, 0x29, 100) };
            // SAFETY: as above.
            let ms = (1..2_000).map(at).find(|_| unsafe { expired(handle) } != 0).unwrap();
            // SAFETY: as above.
            assert_eq!(unsafe { handle.cast::<[u32; 2]>().read() }, [0, 0], "let go");
            ms
        };
        assert!(gives_up(120) < 900, "as the title has it");
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        for fps in [30, 47, 60, 120, 240] {
            let ms = gives_up(fps);
            assert!((3_333..=3_334 + 1000 / fps).contains(&ms), "{fps} a second: {ms} ms");
        }

        let mut handle = [9u32; 2];
        let handle = handle.as_mut_ptr().cast::<u8>();
        // SAFETY: the test's handle.
        let kept = || unsafe { handle.add(DEADLINE).cast::<u32>().read() };
        // No wait asked for stays none.
        // SAFETY: as above.
        assert_eq!((unsafe { request(handle, 1_546_697, 1, 0x29, 0) }, kept()).1, 0);
        // SAFETY: as above.
        assert_eq!(unsafe { expired(handle) }, 0);
        // A buffer that came late is not given up, and the time stays.
        image.write(CLOCK, &0u32.to_le_bytes());
        // SAFETY: as above.
        unsafe { request(handle, 1_546_697, 1, 0x29, 100) };
        image.write(CLOCK, &9_000u32.to_le_bytes());
        RESIDENT.store(true, SeqCst);
        let asked = ASKED.load(SeqCst);
        // SAFETY: as above.
        assert_eq!((unsafe { expired(handle) }, kept(), ASKED.load(SeqCst) - asked), (0, 3_333, 1));
        Image::new(&SITES).refuses_other_code(&SITES, place);
    }
}

/// Which instructions touch the title's memory: x86's order must stay (`order_probe.rs`).
#[cfg(all(test, windows, target_arch = "arm64ec"))]
mod order_tests {
    use super::*;
    use crate::order_probe::Shared;

    #[test]
    fn the_title_s_clock_is_read_with_acquire() {
        let shared = Shared::new(1);
        CLOCK_AT.store(shared.at, Ordering::Relaxed);
        shared.assert_x86_order(1, || assert_eq!(now(), 0));
    }
}
