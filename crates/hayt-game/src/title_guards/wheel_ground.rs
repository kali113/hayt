//! What a wheel stands on can be let go by another thread between the title's
//! tests for it and the last use of it, which faults on null. With nothing
//! there, the wheel goes where the title takes a wheel whose ground does not
//! move: its speed was set to zero before. Adapted from earlier
//! GPL-3.0-or-later projects (see NOTICE).

#[cfg(any(windows, test))]
use super::asm::{Code, IF_ZERO, Label};
use super::Site;
#[cfg(windows)]
use super::Title;

/// `vmovaps [r14+rdi+2450h], xmm6`: the speed set to zero.
const ZEROED: Site = Site { at: 0x2C_76E2, bytes: &[0xC4, 0xC1, 0x78, 0x29, 0xB4, 0x3E, 0x50, 0x24, 0x00, 0x00] };
/// `mov rdx, [rax+rcx]; mov ecx, [rsp+30h]`: the ground, and an argument.
const READ: Site = Site { at: 0x2C_7B38, bytes: &[0x48, 0x8B, 0x14, 0x08, 0x8B, 0x4C, 0x24, 0x30] };
/// The next step for a wheel on still ground.
const STILL: Site = Site { at: 0x2C_7812, bytes: &[0x4D, 0x8D, 0x8C, 0x3E, 0x10, 0x1C, 0x00, 0x00] };

#[cfg(any(windows, test))]
fn stub(back: usize, still: usize) -> Vec<u8> {
    let none = Label(0);
    let mut code = Code::default();
    code.add(&READ.bytes[..4]).add(&[0x48, 0x85, 0xD2]).when(IF_ZERO, none); // test rdx, rdx
    code.add(&READ.bytes[4..]).leave(back).here(none).leave(still);
    code.done()
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&ZEROED, &READ, &STILL]) }?;
    let stub = stub(title.base + READ.at + READ.bytes.len(), title.base + STILL.at);
    // SAFETY: two whole instructions, compared above, which no branch enters
    // but at the first; the title reads no flag of them on either way.
    unsafe { hayt_loader::jump_stub(title.base + READ.at, READ.bytes, &stub) }.map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stub_fits() {
        assert!(stub(1, 2).len() <= 48);
    }

    #[cfg(windows)]
    #[test]
    fn a_wheel_without_ground_stands_still() {
        use crate::title_guards::testing::Image;
        let sites = [&ZEROED, &READ, &STILL];
        let image = Image::new(&sites);
        // sub rsp, 38h; mov dword [rsp+30h], 1234h; mov rax, rcx; xor ecx, ecx
        let enter = [0x48, 0x83, 0xEC, 0x38, 0xC7, 0x44, 0x24, 0x30, 0x34, 0x12, 0, 0, 0x48, 0x89, 0xC8, 0x31, 0xC9];
        image.write(READ.at - enter.len(), &enter);
        // mov rax, rdx; shl rax, 20h; or rax, rcx; add rsp, 38h; ret
        image.write(
            READ.at + READ.bytes.len(),
            &[0x48, 0x89, 0xD0, 0x48, 0xC1, 0xE0, 0x20, 0x48, 0x09, 0xC8, 0x48, 0x83, 0xC4, 0x38, 0xC3],
        );
        image.refuses_other_code(&sites, place);
        // SAFETY: the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        // mov eax, 1; add rsp, 38h; ret, once what is there was compared.
        image.write(STILL.at, &[0xB8, 1, 0, 0, 0, 0x48, 0x83, 0xC4, 0x38, 0xC3]);
        let run = |ground: u64| {
            // SAFETY: the code written above, for this signature.
            unsafe {
                std::mem::transmute::<usize, extern "system" fn(*const u64) -> u64>(image.base + READ.at - enter.len())(
                    &ground,
                )
            }
        };
        assert_eq!(run(0x5678), 0x5678 << 32 | 0x1234, "as the title reads them");
        assert_eq!(run(0), 1);
    }
}
