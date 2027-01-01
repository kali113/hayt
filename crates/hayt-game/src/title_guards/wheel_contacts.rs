//! What the wheels of a vehicle touch is kept in an object of its own, which
//! one function of the title's lets go of: it reads the pointer, ends the
//! object, and only then clears the pointer. Two threads call it under no
//! common lock, and where both have read the pointer the object is ended twice
//! and the title stops in its own free. The pointer is taken and cleared in one
//! step now. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

#[cfg(any(windows, test))]
use super::asm::Code;
use super::Site;
#[cfg(windows)]
use super::Title;

/// `mov rax, [rcx+0C0h]`.
const READ: Site = Site { at: 0x518_D317, bytes: &[0x48, 0x8B, 0x81, 0xC0, 0x00, 0x00, 0x00] };
/// `test rax, rax; jne` to where the object is ended.
const TEST: Site = Site { at: 0x518_D31E, bytes: &[0x48, 0x85, 0xC0, 0x75, 0x55] };
/// `mov qword [rcx+0C0h], 0`: the only clearing, behind the ending.
const CLEAR: Site =
    Site { at: 0x518_D323, bytes: &[0x48, 0xC7, 0x81, 0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00] };

/// `xor eax, eax; xchg [rcx+0C0h], rax`, which is atomic.
#[cfg(any(windows, test))]
fn stub(back: usize) -> Vec<u8> {
    let mut code = Code::default();
    code.add(&[0x31, 0xC0, 0x48, 0x87, 0x81, 0xC0, 0x00, 0x00, 0x00]).leave(back);
    code.done()
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&READ, &TEST, &CLEAR]) }?;
    let stub = stub(title.base + TEST.at);
    // SAFETY: one whole instruction, compared above; the title sets the flags
    // anew behind it.
    unsafe { hayt_loader::jump_stub(title.base + READ.at, READ.bytes, &stub) }.map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_jump_goes_to_the_ending() {
        assert_eq!(TEST.at + TEST.bytes.len() + usize::from(TEST.bytes[4]), 0x518_D378);
        assert!(stub(1).len() <= 48);
    }

    #[cfg(windows)]
    #[test]
    fn one_of_two_takes_the_object() {
        use crate::title_guards::testing::Image;
        let sites = [&READ, &TEST, &CLEAR];
        let image = Image::new(&sites);
        // Behind the clearing: xor eax, eax; ret
        image.write(CLEAR.at + CLEAR.bytes.len(), &[0x31, 0xC0, 0xC3]);
        // Where the object is ended: ret, with it in rax. Nothing is cleared,
        // as while another thread is still ending it.
        image.write(0x518_D378, &[0xC3]);
        image.refuses_other_code(&sites, place);
        let mut wheels = [0u64; 0x20];
        let run = |wheels: &mut [u64; 0x20]| {
            // SAFETY: the code written above, for this signature.
            unsafe {
                std::mem::transmute::<usize, extern "system" fn(*mut u64) -> u64>(image.base + READ.at)(
                    wheels.as_mut_ptr(),
                )
            }
        };
        wheels[0xC0 / 8] = 0x77;
        assert_eq!((run(&mut wheels), run(&mut wheels)), (0x77, 0x77), "both end it");
        // SAFETY: the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        assert_eq!((run(&mut wheels), run(&mut wheels), wheels[0xC0 / 8]), (0x77, 0, 0));
    }
}
