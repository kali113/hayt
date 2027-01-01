//! The pool of the frame's job contexts can be empty for a moment after a
//! hitch, and the title stops where it finds no free one. The take waits for
//! one now, and tries again as the title does; with none after some seconds it
//! stops as before. Adapted from earlier GPL-3.0-or-later projects (see
//! NOTICE).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[cfg(any(windows, test))]
use super::asm::{Code, IF_NOT_ZERO, IF_ZERO, Label};
#[cfg(windows)]
use super::Title;
use super::{Site, to_say};

/// `mov rcx, [POOL]; mov rax, [rcx+20h]`: the free list's head.
const HEAD: Site = Site { at: 0x8F_6607, bytes: &[0x48, 0x8B, 0x0D, 0x2A, 0x47, 0x0B, 0x09, 0x48, 0x8B, 0x41, 0x20] };
/// `cmp eax, 1FFFEh; je` to the stop: none free.
const NONE_FREE: Site =
    Site { at: 0x8F_6612, bytes: &[0x3D, 0xFE, 0xFF, 0x01, 0x00, 0x0F, 0x84, 0xCA, 0x01, 0x00, 0x00] };
/// The title's `int3`, which stays.
const STOP: Site = Site { at: 0x8F_67E7, bytes: &[0xCC] };

const WAIT: Duration = Duration::from_secs(5);
const INDEX: u64 = 0x1_FFFF;
const NO_PLACE: u64 = 0x1_FFFE;

/// Whether a context is free in the pool before `most` is over.
///
/// # Safety
/// `pool` is the title's, its free list's head at `+20h`.
unsafe fn one_is_free(pool: *const u8, most: Duration) -> bool {
    // SAFETY: by contract.
    let head = unsafe { &*pool.add(0x20).cast::<AtomicU64>() };
    let from = Instant::now();
    loop {
        if head.load(Ordering::Acquire) & INDEX != NO_PLACE {
            return true;
        }
        if from.elapsed() >= most {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// The stub calls this with the list empty.
unsafe extern "system" fn wait(pool: *const u8) -> u32 {
    static WAITED: AtomicU64 = AtomicU64::new(0);
    let waited = WAITED.fetch_add(1, Ordering::Relaxed) + 1;
    if to_say(waited) {
        tracing::warn!("title guards: no job context of a frame was free {waited} times so far");
    }
    // SAFETY: the title's pool, by the stub.
    u32::from(unsafe { one_is_free(pool, WAIT) })
}

/// In place of [`NONE_FREE`]: with none free, [`wait`] and the title's load of
/// the head again; rdx, r8 and r9 are the take's arguments, still to be used.
#[cfg(any(windows, test))]
fn stub(wait: usize, taken: usize, again: usize, stop: usize) -> Vec<u8> {
    let (on, none) = (Label(0), Label(1));
    let mut code = Code::default();
    code.add(&[0x3D, 0xFE, 0xFF, 0x01, 0x00]).when(IF_NOT_ZERO, on); // cmp eax, 1FFFEh
    code.add(&[0x52, 0x41, 0x50, 0x41, 0x51, 0x48, 0x83, 0xEC, 0x20]); // push rdx, r8, r9; sub rsp, 20h
    code.load([0x48, 0xB8], wait).add(&[0xFF, 0xD0]); // call
    code.add(&[0x48, 0x83, 0xC4, 0x20, 0x41, 0x59, 0x41, 0x58, 0x5A]); // add rsp, 20h; pop r9, r8, rdx
    code.add(&[0x85, 0xC0]).when(IF_ZERO, none); // test eax, eax
    code.leave(again).here(none).leave(stop).here(on).leave(taken);
    code.done()
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&HEAD, &NONE_FREE, &STOP]) }?;
    let stub = stub(
        wait as *const () as usize,
        title.base + NONE_FREE.at + NONE_FREE.bytes.len(),
        title.base + HEAD.at,
        title.base + STOP.at,
    );
    // SAFETY: two whole instructions, compared above, which a branch enters at
    // the first alone; rax and rcx are loaded anew on the way back, and the
    // stack there is aligned for a call.
    unsafe { hayt_loader::jump_stub(title.base + NONE_FREE.at, NONE_FREE.bytes, &stub) }.map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_branch_goes_to_the_stop() {
        let by = u32::from_le_bytes(NONE_FREE.bytes[7..].try_into().unwrap()) as usize;
        assert_eq!(NONE_FREE.at + NONE_FREE.bytes.len() + by, STOP.at);
        assert_eq!(HEAD.at + HEAD.bytes.len(), NONE_FREE.at);
        assert!(stub(1, 2, 3, 4).len() <= 96);
    }

    #[test]
    fn a_context_given_back_is_waited_for_and_not_for_ever() {
        let mut pool = [0u64; 5];
        let head = |pool: &mut [u64; 5], value| pool[4] = value;
        head(&mut pool, 7 << 32 | NO_PLACE);
        let from = Instant::now();
        // SAFETY: a made-up pool of the shape named.
        assert!(!unsafe { one_is_free(pool.as_ptr().cast(), Duration::from_millis(30)) });
        assert!(from.elapsed() >= Duration::from_millis(30));
        let cells: [AtomicU64; 5] = [0, 0, 0, 0, NO_PLACE].map(AtomicU64::new);
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(20));
                cells[4].store(2, Ordering::Release);
            });
            // SAFETY: as above.
            assert!(unsafe { one_is_free(cells.as_ptr().cast(), WAIT) });
        });
    }

    #[cfg(windows)]
    #[test]
    fn an_empty_take_waits_and_tries_again() {
        use crate::title_guards::testing::Image;
        const POOL: usize = 0x99A_AD38;
        let sites = [&HEAD, &NONE_FREE, &STOP];
        let image = Image::new(&sites);
        let pool: [AtomicU64; 5] = [0, 0, 0, 0, NO_PLACE].map(AtomicU64::new);
        image.write(POOL, &(pool.as_ptr() as u64).to_le_bytes());
        // push rbx; sub rsp, 20h; mov rbx, rdx
        let enter = [0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xD3];
        image.write(HEAD.at - enter.len(), &enter);
        // Taken: mov eax, eax; add rax, rdx (the argument, still there); add rsp, 20h; pop rbx; ret
        image.write(
            NONE_FREE.at + NONE_FREE.bytes.len(),
            &[0x89, 0xC0, 0x48, 0x01, 0xD0, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3],
        );
        image.refuses_other_code(&sites, place);
        // SAFETY: the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        let run = || {
            // SAFETY: the code written above, for this signature.
            unsafe {
                std::mem::transmute::<usize, extern "system" fn(u64, u64) -> u64>(image.base + HEAD.at - enter.len())(
                    0, 100,
                )
            }
        };
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(20));
                pool[4].store(2, Ordering::Release);
            });
            assert_eq!(run(), 102, "the one given back, with its argument as it was");
        });
        assert_eq!(run(), 102);
    }
}
