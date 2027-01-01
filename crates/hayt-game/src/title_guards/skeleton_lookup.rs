//! As a thing breaks in two, what was attached is moved over by its bone. The
//! pass does this without the tests the title's other passes make: either
//! thing or skeleton gone, or a bone number left from before the skeleton
//! shrank, which the lookup walks past the skeleton's parts with. Such an
//! attachment is left where it is. Adapted from earlier GPL-3.0-or-later
//! projects (see NOTICE).

#[cfg(any(windows, test))]
use super::asm::{Code, IF_NOT_BELOW, IF_ZERO, Label};
use super::Site;
#[cfg(windows)]
use super::Title;

/// `mov rax, [rsp+68h]; mov [rsp+78h], rcx`, with both things looked up.
const THINGS: Site = Site { at: 0x131_A8B8, bytes: &[0x48, 0x8B, 0x44, 0x24, 0x68, 0x48, 0x89, 0x4C, 0x24, 0x78] };
/// With the first skeleton in rax: `mov edx, [rsp+74h]; mov rcx, rax;
/// lea r8, [rsp+0A0h]; call` the bone's lookup; `mov ecx, [rax+1Ch]`.
const LOOKUP: Site = Site {
    at: 0x131_A8EB,
    bytes: &[
        0x8B, 0x54, 0x24, 0x74, 0x48, 0x89, 0xC1, 0x4C, 0x8D, 0x84, 0x24, 0xA0, 0x00, 0x00, 0x00, 0xE8, 0x91, 0x67,
        0xA8, 0x03, 0x8B, 0x48, 0x1C,
    ],
};
const BONE_LOOKUP: usize = 0x4DA_1090;
/// With the second skeleton in rax: `mov r8d, [rsp+78h]; mov rcx, rax`.
const SECOND: Site = Site { at: 0x131_A930, bytes: &[0x44, 0x8B, 0x44, 0x24, 0x78, 0x48, 0x89, 0xC1] };
/// `mov rbp, [rsp+88h]; inc edi`: on to the next attachment, as the title's
/// own tests here do.
const NEXT: Site = Site { at: 0x131_AB2A, bytes: &[0x48, 0x8B, 0xAC, 0x24, 0x88, 0x00, 0x00, 0x00, 0xFF, 0xC7] };

#[cfg(any(windows, test))]
fn things_stub(back: usize, next: usize) -> Vec<u8> {
    let none = Label(0);
    let mut code = Code::default();
    code.add(&[0x48, 0x85, 0xC9]).when(IF_ZERO, none); // test rcx, rcx
    code.add(&[0x48, 0x83, 0xBC, 0x24, 0x80, 0, 0, 0, 0]).when(IF_ZERO, none); // cmp qword [rsp+80h], 0
    code.add(THINGS.bytes).leave(back).here(none).leave(next);
    code.done()
}

/// The skeleton keeps its number of bones at `+1D4h`, which the title's other
/// passes test against. A number below zero is above it, unsigned.
#[cfg(any(windows, test))]
fn lookup_stub(lookup: usize, back: usize, next: usize) -> Vec<u8> {
    let none = Label(0);
    let mut code = Code::default();
    code.add(&[0x48, 0x85, 0xC0]).when(IF_ZERO, none); // test rax, rax
    code.add(&LOOKUP.bytes[..4]); // mov edx, [rsp+74h]
    code.add(&[0x3B, 0x90, 0xD4, 0x01, 0x00, 0x00]).when(IF_NOT_BELOW, none); // cmp edx, [rax+1D4h]
    code.add(&LOOKUP.bytes[4..15]); // mov rcx, rax; lea r8, [rsp+0A0h]
    code.load([0x48, 0xB8], lookup).add(&[0xFF, 0xD0]).add(&LOOKUP.bytes[20..]); // call rax
    code.leave(back).here(none).leave(next);
    code.done()
}

#[cfg(any(windows, test))]
fn second_stub(back: usize, next: usize) -> Vec<u8> {
    let none = Label(0);
    let mut code = Code::default();
    code.add(&[0x48, 0x85, 0xC0]).when(IF_ZERO, none); // test rax, rax
    code.add(SECOND.bytes).leave(back).here(none).leave(next);
    code.done()
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&THINGS, &LOOKUP, &SECOND, &NEXT]) }?;
    let next = title.base + NEXT.at;
    let behind = |site: &Site| title.base + site.at + site.bytes.len();
    // SAFETY: whole instructions, compared above, which no branch enters but
    // at the first; the stack is the title's in each stub, aligned for the
    // call, and no flag of them is read behind.
    unsafe {
        title.together(|edits| {
            edits.jump(THINGS.at, THINGS.bytes.len(), &things_stub(behind(&THINGS), next))?;
            let stub = lookup_stub(title.base + BONE_LOOKUP, behind(&LOOKUP), next);
            edits.jump(LOOKUP.at, LOOKUP.bytes.len(), &stub)?;
            edits.jump(SECOND.at, SECOND.bytes.len(), &second_stub(behind(&SECOND), next))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lookup_is_the_one_the_title_calls() {
        let by = i32::from_le_bytes(LOOKUP.bytes[16..20].try_into().unwrap());
        assert_eq!((LOOKUP.at + 20).wrapping_add_signed(by as isize), BONE_LOOKUP);
        assert!(lookup_stub(1, 2, 3).len() <= 128 && things_stub(1, 2).len() <= 96);
    }

    #[cfg(windows)]
    #[test]
    fn an_attachment_without_its_bone_stays() {
        use crate::title_guards::testing::Image;
        let sites = [&THINGS, &LOOKUP, &SECOND, &NEXT];
        let image = Image::new(&sites);
        // sub rsp, 0C8h
        let frame = [0x48, 0x81, 0xEC, 0xC8, 0, 0, 0];
        // add rsp, 0C8h; ret
        let out = [0x48, 0x81, 0xC4, 0xC8, 0, 0, 0, 0xC3];
        // The things: mov [rsp+80h], rdx; into the site. Then mov eax, 1.
        let things_in = [&frame[..], &[0x48, 0x89, 0x94, 0x24, 0x80, 0, 0, 0]].concat();
        image.write(THINGS.at - things_in.len(), &things_in);
        image.write(THINGS.at + THINGS.bytes.len(), &[&[0xB8, 1, 0, 0, 0][..], &out].concat());
        // The lookup: mov [rsp+74h], edx; mov rax, rcx. Then mov eax, ecx.
        let lookup_in = [&frame[..], &[0x89, 0x54, 0x24, 0x74, 0x48, 0x89, 0xC8]].concat();
        image.write(LOOKUP.at - lookup_in.len(), &lookup_in);
        image.write(LOOKUP.at + LOOKUP.bytes.len(), &[&[0x89, 0xC8][..], &out].concat());
        // The second: mov rax, rcx. Then mov eax, 1.
        let second_in = [&frame[..], &[0x48, 0x89, 0xC8]].concat();
        image.write(SECOND.at - second_in.len(), &second_in);
        image.write(SECOND.at + SECOND.bytes.len(), &[&[0xB8, 1, 0, 0, 0][..], &out].concat());
        // The title's lookup: the bone it finds is the one at r8, marked; its
        // number plus 100 where the title reads the id.
        // mov [r8], edx; lea eax, [rdx+64h]; mov [r8+1Ch], eax; mov rax, r8; ret
        image.write(
            BONE_LOOKUP,
            &[0x41, 0x89, 0x10, 0x8D, 0x42, 0x64, 0x41, 0x89, 0x40, 0x1C, 0x4C, 0x89, 0xC0, 0xC3],
        );
        image.refuses_other_code(&sites, place);
        // SAFETY: the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        // xor eax, eax; and out: the next attachment.
        image.write(NEXT.at, &[&[0x31, 0xC0][..], &out].concat());
        let run = |at: usize, first: usize, second: usize| {
            // SAFETY: the code written above, for this signature.
            unsafe { std::mem::transmute::<usize, extern "system" fn(usize, usize) -> u32>(image.base + at)(first, second) }
        };
        let things = THINGS.at - things_in.len();
        assert_eq!((run(things, 1, 2), run(things, 0, 2), run(things, 1, 0)), (1, 0, 0));
        let mut skeleton = [0u32; 0x76];
        skeleton[0x1D4 / 4] = 5;
        let lookup = LOOKUP.at - lookup_in.len();
        let bones = skeleton.as_ptr() as usize;
        assert_eq!((run(lookup, bones, 0), run(lookup, bones, 4)), (100, 104));
        for gone in [5, 6, 4000, u32::MAX as usize] {
            assert_eq!(run(lookup, bones, gone), 0, "{gone}");
        }
        assert_eq!(run(lookup, 0, 0), 0);
        let second = SECOND.at - second_in.len();
        assert_eq!((run(second, bones, 0), run(second, 0, 0)), (1, 0));
    }
}
