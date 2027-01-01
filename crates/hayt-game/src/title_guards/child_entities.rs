//! An entity made of several passes its state to each child and then asks
//! each what it is, through the child's table of functions. A child that is
//! gone, with its memory cleared, has none, and the title faults. Such a child
//! is left out. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

use super::Site;
#[cfg(windows)]
use super::Title;

/// `mov rax, [r15]; call [rax+28h]`: the state passed on.
const PASS_ON: Site = Site { at: 0xDA_B0EE, bytes: &[0x49, 0x8B, 0x07, 0xFF, 0x50, 0x28] };
/// The loop's test, behind the copies into the child.
const PASSED: Site = Site { at: 0xDA_B11F, bytes: &[0x8B, 0x86, 0x6C, 0x01, 0x00, 0x00] };
/// `mov edx, 1D458290h`: the first of the three questions.
const ASK: Site = Site { at: 0xDA_B157, bytes: &[0xBA, 0x90, 0x82, 0x45, 0x1D] };
/// On to the next child.
const ASKED: Site = Site { at: 0xDA_B196, bytes: &[0x49, 0x83, 0xC7, 0x08] };

/// In place of [`PASS_ON`]: without a table, back behind the loop's copies.
/// Else the call as a jump, so it returns where it did.
const PASS_ON_STUB: [u8; 17] =
    [0x49, 0x8B, 0x07, 0x48, 0x85, 0xC0, 0x74, 0x03, 0xFF, 0x60, 0x28, 0x48, 0x83, 0x04, 0x24, 0x2C, 0xC3];
/// In place of [`ASK`], with the child in rdi.
const ASK_STUB: [u8; 18] =
    [0x48, 0x83, 0x3F, 0x00, 0x74, 0x06, 0xBA, 0x90, 0x82, 0x45, 0x1D, 0xC3, 0x48, 0x83, 0x04, 0x24, 0x3A, 0xC3];

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&PASS_ON, &PASSED, &ASK, &ASKED]) }?;
    // SAFETY: whole instructions, compared above, which no branch enters but
    // at the first; the title sets the flags anew behind each way.
    unsafe {
        hayt_loader::call_stub(title.base + PASS_ON.at, PASS_ON.bytes, &PASS_ON_STUB).map_err(|e| e.to_string())?;
        hayt_loader::call_stub(title.base + ASK.at, ASK.bytes, &ASK_STUB).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stubs_return_behind_what_they_leave_out() {
        assert_eq!(PASS_ON.at + 5 + usize::from(PASS_ON_STUB[15]), PASSED.at);
        assert_eq!(ASK.at + 5 + usize::from(ASK_STUB[16]), ASKED.at);
        assert_eq!(ASK_STUB[6..11], *ASK.bytes);
    }

    #[cfg(windows)]
    #[test]
    fn a_child_that_is_gone_is_left_out() {
        use crate::title_guards::testing::Image;
        let sites = [&PASS_ON, &PASSED, &ASK, &ASKED];
        let image = Image::new(&sites);
        // mov eax, answer; add rsp, 20h; pop rdi; pop r15; ret
        let leave = |answer: u8| [0xB8, answer, 0, 0, 0, 0x48, 0x83, 0xC4, 0x20, 0x5F, 0x41, 0x5F, 0xC3];
        // push r15; push rdi; sub rsp, 20h; mov r15, rcx; mov rdi, rcx
        let enter = [0x41, 0x57, 0x57, 0x48, 0x83, 0xEC, 0x20, 0x49, 0x89, 0xCF, 0x48, 0x89, 0xCF];
        for at in [PASS_ON.at, ASK.at] {
            image.write(at - enter.len(), &enter);
        }
        image.write(PASS_ON.at + PASS_ON.bytes.len(), &leave(1));
        // mov eax, edx; and out
        image.write(ASK.at + ASK.bytes.len(), &[&[0x89, 0xD0][..], &leave(0)[5..]].concat());
        image.refuses_other_code(&sites, place);
        // SAFETY: the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        // The ways out of the two, once what is there was compared.
        image.write(PASSED.at, &leave(2));
        image.write(ASKED.at, &leave(3));
        extern "system" fn state(_: *const usize) -> u64 {
            7
        }
        let table = [0usize, 0, 0, 0, 0, state as *const () as usize];
        let run = |at: usize, child: &usize| {
            // SAFETY: the code written above, for this signature.
            unsafe {
                std::mem::transmute::<usize, extern "system" fn(*const usize) -> u32>(image.base + at - enter.len())(
                    child,
                )
            }
        };
        let there = table.as_ptr() as usize;
        assert_eq!((run(PASS_ON.at, &there), run(ASK.at, &there)), (1, 0x1D45_8290));
        // The title's own code reads through null here.
        assert_eq!((run(PASS_ON.at, &0), run(ASK.at, &0)), (2, 3));
    }
}
