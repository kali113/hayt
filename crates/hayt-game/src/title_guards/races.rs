//! Three places where one thread of the title's takes away what another is
//! working on.
//!
//! - A request of an object that is emptied while it is worked on: the title
//!   reads what it holds once more and faults on null. It is left alone now,
//!   as a request that holds nothing yet is, and the next turn finds it empty.
//! - A shader that is freed and made anew when a setting changes, while a
//!   frame on its way still draws with it. The old one stays: some bytes for
//!   each such change.
//! - A job's list of queues with work. Whether to go round again is asked of a
//!   count all threads share, so with its own list empty the job takes one
//!   out again and moves memory past the end of its stack. The job ends with
//!   its list now.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

#[cfg(any(windows, test))]
use super::asm::{Code, IF_ZERO, Label};
use super::Site;
#[cfg(windows)]
use super::Title;

/// `mov rax, [rdi+10h]`: what the request holds, read for the last time.
const HELD: Site = Site { at: 0x1EC_8C2F, bytes: &[0x48, 0x8B, 0x47, 0x10] };
/// `cmp byte [rax+28h], 0; js` to the next request.
const LOOK: Site = Site { at: 0x1EC_8C3D, bytes: &[0x80, 0x78, 0x28, 0x00, 0x0F, 0x88, 0x0C, 0x01, 0x00, 0x00] };
const NEXT_REQUEST: usize = 0x1EC_8D53;

/// `mov rcx, rsi; call` the shader's end; `mov edx, 40h; mov rcx, rsi; call`
/// the free. The emptying of the pointer follows.
const FREES: Site = Site {
    at: 0x328_F9A1,
    bytes: &[
        0x48, 0x89, 0xF1, 0xE8, 0x87, 0x06, 0xD2, 0x01, 0xBA, 0x40, 0x00, 0x00, 0x00, 0x48, 0x89, 0xF1, 0xE8, 0x7A,
        0xC7, 0xB0, 0x01,
    ],
};
/// A jump past both.
const KEEP: [u8; 2] = [0xEB, 0x13];

/// A queue is out: `mov eax, [rsi+4]; dec eax; mov [rsi+4], eax; jmp` back to
/// the loop. The job's end follows.
const SHORTER: Site = Site { at: 0x53F_EB7B, bytes: &[0x8B, 0x46, 0x04, 0xFF, 0xC8, 0x89, 0x46, 0x04, 0xEB, 0xAF] };
/// `dec dword [rsi+4]; mov eax, [rsi+4]; jnz` back to the loop: with none left
/// it goes on to the job's end.
const ENDS: [u8; 10] = [0xFF, 0x4E, 0x04, 0x8B, 0x46, 0x04, 0x75, 0xB1, 0x66, 0x90];

/// In place of [`LOOK`]: the next request too where this one holds nothing.
#[cfg(any(windows, test))]
fn look_stub(back: usize, next: usize) -> Vec<u8> {
    let empty = Label(0);
    let mut code = Code::default();
    code.add(&[0x48, 0x85, 0xC0]).when(IF_ZERO, empty); // test rax, rax
    code.add(&[0x80, 0x78, 0x28, 0x00]).when(0x88, empty); // cmp byte [rax+28h], 0; js
    code.leave(back).here(empty).leave(next);
    code.done()
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place_requests(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&HELD, &LOOK]) }?;
    title.address(NEXT_REQUEST, 1)?;
    let stub = look_stub(title.base + LOOK.at + LOOK.bytes.len(), title.base + NEXT_REQUEST);
    // SAFETY: two whole instructions, compared above, which no branch enters
    // but at the first; the stub changes no register, and the title sets the
    // flags anew behind both its ways.
    unsafe { hayt_loader::jump_stub(title.base + LOOK.at, LOOK.bytes, &stub) }.map_err(|e| e.to_string())
}

/// `new` over the start of `site`, which is compared whole.
///
/// # Safety
/// As [`super::install`], and `new` ends at an instruction's end.
#[cfg(windows)]
unsafe fn overwrite(title: Title, site: &Site, new: &[u8]) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[site]) }?;
    // SAFETY: compared above; no title thread runs yet.
    unsafe { hayt_loader::patch(title.base + site.at, &site.bytes[..new.len()], new) }.map_err(|e| e.to_string())
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place_shader(title: Title) -> Result<(), String> {
    // SAFETY: by contract; no branch enters the calls it jumps over.
    unsafe { overwrite(title, &FREES, &KEEP) }
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place_queues(title: Title) -> Result<(), String> {
    // SAFETY: by contract; no branch enters the block but at its first byte,
    // and what follows it is the job's end.
    unsafe { overwrite(title, &SHORTER, &ENDS) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where a jump at `at` with the one-byte displacement `by` goes.
    fn short(at: usize, by: u8) -> usize {
        (at + 2).wrapping_add_signed(by as i8 as isize)
    }

    #[test]
    fn the_jumps_go_where_the_title_does() {
        let by = u32::from_le_bytes(LOOK.bytes[6..].try_into().unwrap()) as usize;
        assert_eq!(LOOK.at + LOOK.bytes.len() + by, NEXT_REQUEST);
        assert_eq!(short(FREES.at, KEEP[1]), FREES.at + FREES.bytes.len());
        assert_eq!(short(SHORTER.at + 8, SHORTER.bytes[9]), short(SHORTER.at + 6, ENDS[7]));
        assert_eq!(SHORTER.bytes.len(), ENDS.len());
        assert!(look_stub(1, 2).len() <= 48);
    }

    #[cfg(windows)]
    #[test]
    fn an_emptied_request_is_passed_over() {
        use crate::title_guards::testing::Image;
        let sites = [&HELD, &LOOK];
        let image = Image::new(&sites);
        // push rdi; mov rdi, rcx
        let enter = [0x57, 0x48, 0x89, 0xCF];
        image.write(HELD.at - enter.len(), &enter);
        image.write(HELD.at + HELD.bytes.len(), &[0x90; 10]);
        // mov eax, answer; pop rdi; ret
        let leave = |answer: u8| [0xB8, answer, 0, 0, 0, 0x5F, 0xC3];
        image.write(LOOK.at + LOOK.bytes.len(), &leave(1));
        image.write(NEXT_REQUEST, &leave(2));
        image.refuses_other_code(&sites, place_requests);
        let mut held = [0u8; 64];
        let request = |held: *const u8| [0usize, 0, held as usize];
        // SAFETY: the code written above, for this signature.
        let run = |request: [usize; 3]| unsafe {
            std::mem::transmute::<usize, extern "system" fn(*const [usize; 3]) -> u32>(image.base + HELD.at - enter.len())(
                &request,
            )
        };
        let states = [0u8, 1, 0x7F, 0x80, 0xFF];
        let before: Vec<u32> = states.iter().map(|&s| {
            held[0x28] = s;
            run(request(held.as_ptr()))
        }).collect();
        assert_eq!(before, [1, 1, 1, 2, 2]);
        // SAFETY: the test's own image, which nothing runs now.
        unsafe { place_requests(image.title()) }.unwrap();
        for (&state, &was) in states.iter().zip(&before) {
            held[0x28] = state;
            assert_eq!(run(request(held.as_ptr())), was, "{state:#x}");
        }
        // The title's own code reads null + 28h here.
        assert_eq!(run(request(std::ptr::null())), 2);
    }

    #[cfg(windows)]
    #[test]
    fn a_shader_that_is_drawn_with_is_not_freed() {
        use crate::title_guards::testing::Image;
        let image = Image::new(&[&FREES]);
        // push rsi; sub rsp, 20h; mov rsi, rcx
        let enter = [0x56, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xCE];
        image.write(FREES.at - enter.len(), &enter);
        // add rsp, 20h; pop rsi; ret
        image.write(FREES.at + FREES.bytes.len(), &[0x48, 0x83, 0xC4, 0x20, 0x5E, 0xC3]);
        // Where the two calls go: inc dword [rcx]; ret
        for call in [3, 16] {
            let by = i32::from_le_bytes(FREES.bytes[call + 1..call + 5].try_into().unwrap());
            image.write((FREES.at + call + 5).wrapping_add_signed(by as isize), &[0xFF, 0x01, 0xC3]);
        }
        image.refuses_other_code(&[&FREES], place_shader);
        let run = || {
            let mut freed = 0u32;
            // SAFETY: the code written above, for this signature.
            unsafe {
                std::mem::transmute::<usize, extern "system" fn(*mut u32)>(image.base + FREES.at - enter.len())(
                    &mut freed,
                );
            }
            freed
        };
        assert_eq!(run(), 2, "ended and freed");
        // SAFETY: the test's own image, which nothing runs now.
        unsafe { place_shader(image.title()) }.unwrap();
        assert_eq!(run(), 0);
    }

    #[cfg(windows)]
    #[test]
    fn a_job_ends_when_its_last_queue_is_out() {
        use crate::title_guards::testing::Image;
        let image = Image::new(&[&SHORTER]);
        // The loop: the count in eax, and bit 32 for "went round again"; pop rsi; ret
        let round = short(SHORTER.at + 8, SHORTER.bytes[9]);
        image.write(round, &[0x89, 0xC0, 0x48, 0x0F, 0xBA, 0xE8, 0x20, 0x5E, 0xC3]);
        // push rsi; mov rsi, rcx
        image.write(SHORTER.at - 4, &[0x56, 0x48, 0x89, 0xCE]);
        // The job's end: pop rsi; ret
        image.write(SHORTER.at + SHORTER.bytes.len(), &[0x5E, 0xC3]);
        image.refuses_other_code(&[&SHORTER], place_queues);
        // Whether it went round again, and what the list says then.
        let run = |count: u32| {
            let mut list = [64u32, count];
            // SAFETY: the code written above, for this signature.
            let said = unsafe {
                std::mem::transmute::<usize, extern "system" fn(*mut u32) -> u64>(image.base + SHORTER.at - 4)(
                    list.as_mut_ptr(),
                )
            };
            (said >> 32 == 1, list[1])
        };
        assert_eq!((run(3), run(2)), ((true, 2), (true, 1)));
        assert_eq!(run(1), (true, 0), "round again with nothing: the mistake");
        // SAFETY: the test's own image, which nothing runs now.
        unsafe { place_queues(image.title()) }.unwrap();
        assert_eq!((run(3), run(2)), ((true, 2), (true, 1)));
        assert_eq!(run(1), (false, 0));
    }
}
