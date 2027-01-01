//! A vehicle asks how far it is from its junction after the junctions around
//! it were let go: the title's lookup of the entrance gives null, and four
//! places of one function read from it untested. Without an entrance each goes
//! where the function goes for a vehicle that has none, or answers no.
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

#[cfg(any(windows, test))]
use super::asm::{Code, IF_ZERO, Label};
use super::Site;
#[cfg(windows)]
use super::Title;

/// One read of `[rax+8Ch]`, rax the entrance, and where to go without it.
struct Read {
    site: Site,
    without: usize,
}

const fn read(at: usize, bytes: &'static [u8; 8], without: usize) -> Read {
    Read { site: Site { at, bytes }, without }
}

const READS: [Read; 4] = [
    // vdivss: the time to a junction of a known distance; it stays as it was.
    read(0x4F4_A401, &[0xC5, 0xFA, 0x5E, 0x80, 0x8C, 0, 0, 0], 0x4F4_A419),
    // vsubss and vdivss on the way in: no.
    read(0x4F4_A598, &[0xC5, 0xCA, 0x5C, 0xB0, 0x8C, 0, 0, 0], 0x4F4_A4A3),
    read(0x4F4_A5BB, &[0xC5, 0xFA, 0x5E, 0x80, 0x8C, 0, 0, 0], 0x4F4_A4A3),
    // vmovss at the first node of the way: as a vehicle without one, yes.
    read(0x4F4_A603, &[0xC5, 0xFA, 0x10, 0x80, 0x8C, 0, 0, 0], 0x4F4_A742),
];

#[cfg(any(windows, test))]
fn stub(read: &[u8], back: usize, without: usize) -> Vec<u8> {
    let none = Label(0);
    let mut code = Code::default();
    code.add(&[0x48, 0x85, 0xC0]).when(IF_ZERO, none); // test rax, rax
    code.add(read).leave(back).here(none).leave(without);
    code.done()
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    let sites: Vec<&Site> = READS.iter().map(|r| &r.site).collect();
    // SAFETY: by contract.
    unsafe { title.compare(&sites) }?;
    // SAFETY: each is one whole instruction, compared above, which no branch
    // enters but at its first byte, and nothing behind it reads the flags.
    unsafe {
        title.together(|edits| {
            for read in &READS {
                let at = read.site.at;
                let stub = stub(read.site.bytes, title.base + at + read.site.bytes.len(), title.base + read.without);
                edits.jump(at, read.site.bytes.len(), &stub)?;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_read_is_of_the_entrance() {
        for read in &READS {
            assert_eq!(read.site.bytes[4..], [0x8C, 0, 0, 0]);
            assert!(stub(read.site.bytes, 1, 2).len() <= 48);
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_vehicle_without_its_junction_goes_on() {
        use crate::title_guards::testing::Image;
        let sites: Vec<&Site> = READS.iter().map(|r| &r.site).collect();
        Image::new(&sites).refuses_other_code(&sites, place);
        // sub rsp, 28h; vmovups [rsp], xmm6; mov eax, 6.0; vmovd xmm0, eax; vmovd xmm6, eax; mov rax, rcx
        let mut enter = vec![0x48, 0x83, 0xEC, 0x28, 0xC5, 0xF8, 0x11, 0x34, 0x24, 0xB8];
        enter.extend(6.0f32.to_le_bytes());
        enter.extend([0xC5, 0xF9, 0x6E, 0xC0, 0xC5, 0xF9, 0x6E, 0xF0, 0x48, 0x89, 0xC8]);
        // vmovups xmm6, [rsp]; add rsp, 28h; ret
        let leave = [0xC5, 0xF8, 0x10, 0x34, 0x24, 0x48, 0x83, 0xC4, 0x28, 0xC3];
        let mut entrance = [0u8; 0x90];
        entrance[0x8C..].copy_from_slice(&2.0f32.to_le_bytes());
        let answers = [3.0f32, 4.0, 3.0, 2.0].map(f32::to_bits);
        // An image for each read: they lie too close for one way in each.
        for (n, (read, answer)) in READS.iter().zip(answers).enumerate() {
            let image = Image::new(&sites);
            image.write(read.site.at - enter.len(), &enter);
            // The result: vmovd eax, xmm6 for the one that subtracts, else xmm0.
            let result = [0xC5, 0xF9, 0x7E, if n == 1 { 0xF0 } else { 0xC0 }];
            image.write(read.site.at + read.site.bytes.len(), &[&result[..], &leave].concat());
            // xor eax, eax; dec eax; and out
            image.write(read.without, &[&[0x31, 0xC0, 0xFF, 0xC8][..], &leave].concat());
            let run = |entrance: *const u8| {
                // SAFETY: the code written above, for this signature.
                unsafe {
                    std::mem::transmute::<usize, extern "system" fn(*const u8) -> u32>(
                        image.base + read.site.at - enter.len(),
                    )(entrance)
                }
            };
            assert_eq!(run(entrance.as_ptr()), answer, "{n}");
            // The ways out lie over no compared byte, so the guard still goes in.
            // SAFETY: the test's own image, which nothing runs now.
            unsafe { place(image.title()) }.unwrap();
            assert_eq!(run(entrance.as_ptr()), answer, "{n}");
            // The title's own code reads null + 8Ch here.
            assert_eq!(run(std::ptr::null()), u32::MAX, "{n}");
        }
    }
}
