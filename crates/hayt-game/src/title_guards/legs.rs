//! What sets a ped's feet on the ground keeps the ped's physics part, and in
//! it, at 928h, the address of its bound, whose height at 28h it adds. The
//! bound is taken away when the ped is, and six functions, some of them on
//! other threads, then read address 28h.
//!
//! Where a function already leaves without the part, it leaves without the
//! bound too. Where it is past that, the bound's height counts as 0. With a
//! bound, all is as it was, the flags too.

use super::Site;
#[cfg(windows)]
use super::Title;
use super::asm::{Code, IF_NOT_ZERO, IF_ZERO, Label};

/// `cmp qword [rsi or rdi + 8], 0` and a jump if it is: a function leaves
/// without the part. With each, where to.
const PARTS: [(Site, usize); 4] = [
    (Site { at: 0x202_15C5, bytes: &[0x48, 0x83, 0x7E, 0x08, 0x00, 0x0F, 0x84, 0x0D, 0x01, 0x00, 0x00] }, 0x202_16DD),
    (Site { at: 0x340_A363, bytes: &[0x48, 0x83, 0x7F, 0x08, 0x00, 0x74, 0x1C] }, 0x340_A386),
    (Site { at: 0xD_6243, bytes: &[0x48, 0x83, 0x7E, 0x08, 0x00, 0x74, 0x18] }, 0xD_6262),
    (Site { at: 0xD_16FF, bytes: &[0x48, 0x83, 0x7F, 0x08, 0x00, 0x74, 0x19] }, 0xD_171F),
];
/// The comparison alone.
const COMPARE: usize = 5;

/// The same with the part in r14, or if al is not 0:
/// `test r14, r14; sete cl; or cl, al; jne`.
const ROOT: Site = Site { at: 0xC_AA2A, bytes: &[0x4D, 0x85, 0xF6, 0x0F, 0x94, 0xC1, 0x08, 0xC1, 0x75, 0x5F] };
const ROOT_WITHOUT: usize = 0xC_AA93;

/// `mov rax, [rax+928h]`, the bound of the part, then what uses it: the
/// bytes from `used` read its height. With each, what makes the same without
/// a height.
struct Height {
    site: Site,
    used: usize,
    without: &'static [u8],
}
const HEIGHTS: [Height; 4] = [
    // vfmsub213ss xmm1, xmm6, xmm0; vaddss xmm0, xmm1, [rax+28h]
    // Without: vmovaps xmm0, xmm1
    Height {
        site: Site {
            at: 0x202_1659,
            bytes: &[0x48, 0x8B, 0x80, 0x28, 0x09, 0, 0, 0xC4, 0xE2, 0x49, 0xAB, 0xC8, 0xC5, 0xF2, 0x58, 0x40, 0x28],
        },
        used: 12,
        without: &[0xC5, 0xF8, 0x28, 0xC1],
    },
    // The same with xmm7 for xmm6.
    Height {
        site: Site {
            at: 0xD_644C,
            bytes: &[0x48, 0x8B, 0x80, 0x28, 0x09, 0, 0, 0xC4, 0xE2, 0x41, 0xAB, 0xC8, 0xC5, 0xF2, 0x58, 0x40, 0x28],
        },
        used: 12,
        without: &[0xC5, 0xF8, 0x28, 0xC1],
    },
    // vmovss xmm11, [rax+28h]. Without: vxorps xmm11, xmm11, xmm11
    Height {
        site: Site { at: 0x340_A482, bytes: &[0x48, 0x8B, 0x80, 0x28, 0x09, 0, 0, 0xC5, 0x7A, 0x10, 0x58, 0x28] },
        used: 7,
        without: &[0xC4, 0x41, 0x20, 0x57, 0xDB],
    },
    // vmovss xmm10, [rax+28h]. Without: vxorps xmm10, xmm10, xmm10
    Height {
        site: Site { at: 0xD_181C, bytes: &[0x48, 0x8B, 0x80, 0x28, 0x09, 0, 0, 0xC5, 0x7A, 0x10, 0x50, 0x28] },
        used: 7,
        without: &[0xC4, 0x41, 0x28, 0x57, 0xD2],
    },
];

/// Where a foot touches: the part in rax may be missing here too. The bound,
/// `vshufpd xmm0, xmm7, xmm7, 1; vaddss xmm0, xmm0, [rax+28h]`.
const TOUCH: Site = Site {
    at: 0x202_6FD2,
    bytes: &[0x48, 0x8B, 0x80, 0x28, 0x09, 0, 0, 0xC5, 0xC1, 0xC6, 0xC7, 0x01, 0xC5, 0xFA, 0x58, 0x40, 0x28],
};
/// Behind the instruction that puts the sum back into xmm7.
const TOUCH_WITHOUT: usize = 0x202_6FE9;

const NONE: Label = Label(0);
const OFFSET: [u8; 4] = [0x28, 0x09, 0, 0];

/// [`PARTS`]: to `without` for a part without its bound too.
fn part_stub(site: &Site, behind: usize, without: usize) -> Vec<u8> {
    let compare = &site.bytes[..COMPARE];
    let mut code = Code::default();
    code.add(compare).when(IF_ZERO, NONE);
    code.add(&[0x50, 0x48, 0x8B, compare[2] & 0x47, 0x08]); // push rax; mov rax, [rsi or rdi + 8]
    code.add(&[0x48, 0x83, 0xB8]).add(&OFFSET).add(&[0x00, 0x58]).when(IF_ZERO, NONE); // cmp qword [rax+928h], 0; pop rax
    code.leave(behind).here(NONE).leave(without).done()
}

fn root_stub(behind: usize, without: usize) -> Vec<u8> {
    let mut code = Code::default();
    code.add(&ROOT.bytes[..8]).when(IF_NOT_ZERO, NONE);
    code.add(&[0x49, 0x83, 0xBE]).add(&OFFSET).add(&[0x00]).when(IF_ZERO, NONE); // cmp qword [r14+928h], 0
    code.leave(behind).here(NONE).leave(without).done()
}

fn height_stub(height: &Height, behind: usize) -> Vec<u8> {
    let mut code = Code::default();
    code.add(&height.site.bytes[..height.used]).add(&[0x9C, 0x48, 0x85, 0xC0]).when(IF_ZERO, NONE); // pushfq; test rax, rax
    code.add(&[0x9D]).add(&height.site.bytes[height.used..]).leave(behind); // popfq
    code.here(NONE).add(&[0x9D]).add(height.without).leave(behind).done()
}

fn touch_stub(behind: usize, without: usize) -> Vec<u8> {
    let mut code = Code::default();
    code.add(&[0x9C, 0x48, 0x85, 0xC0]).when(IF_ZERO, NONE); // pushfq; test rax, rax
    code.add(&TOUCH.bytes[..7]).add(&[0x48, 0x85, 0xC0]).when(IF_ZERO, NONE);
    code.add(&[0x9D]).add(&TOUCH.bytes[7..]).leave(behind); // popfq
    code.here(NONE).add(&[0x9D]).leave(without).done()
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    let mut sites = vec![&ROOT, &TOUCH];
    sites.extend(PARTS.iter().map(|(site, _)| site));
    sites.extend(HEIGHTS.iter().map(|height| &height.site));
    // SAFETY: by contract.
    unsafe { title.compare(&sites) }?;
    let base = title.base;
    let behind = |site: &Site| base + site.at + site.bytes.len();
    // SAFETY: whole instructions, compared above, that no branch enters but
    // at the first; the stubs run them, or go where they would without a part.
    unsafe {
        title.together(|edits| {
            let mut jump = |site: &Site, stub: Vec<u8>| edits.jump(site.at, site.bytes.len(), &stub);
            for (site, without) in &PARTS {
                jump(site, part_stub(site, behind(site), base + without))?;
            }
            for height in &HEIGHTS {
                jump(&height.site, height_stub(height, behind(&height.site)))?;
            }
            jump(&ROOT, root_stub(behind(&ROOT), base + ROOT_WITHOUT))?;
            jump(&TOUCH, touch_stub(behind(&TOUCH), base + TOUCH_WITHOUT))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_goes_where_the_title_does_without_a_part() {
        for (site, without) in &PARTS {
            let end = site.at + site.bytes.len();
            let by = match site.bytes[COMPARE] {
                0x74 => usize::from(site.bytes[6]),
                _ => i32::from_le_bytes(site.bytes[7..].try_into().unwrap()) as usize,
            };
            assert_eq!(end + by, *without);
        }
        assert_eq!(ROOT.at + 10 + usize::from(ROOT.bytes[9]), ROOT_WITHOUT);
    }

    /// The title's code runs with its own registers only here: each place
    /// gets a way in that fills them, and a way out.
    #[cfg(windows)]
    #[test]
    fn a_missing_bound_is_left_out_and_one_that_is_there_counts() {
        use crate::title_guards::testing::Image;
        let mut sites = vec![&ROOT, &TOUCH];
        sites.extend(PARTS.iter().map(|(site, _)| site));
        sites.extend(HEIGHTS.iter().map(|height| &height.site));
        let image = Image::new(&sites);
        let mut bound = [0f32; 16];
        bound[10] = 5.0;
        let mut part = vec![0u64; 0x928 / 8 + 1];
        part[0x928 / 8] = bound.as_ptr() as u64;
        let bare = vec![0u64; 0x928 / 8 + 1];
        // push rsi; push rdi; push r14; mov rsi, rcx; mov rdi, rcx; mov r14, rcx; mov eax, edx
        let enter = [0x56, 0x57, 0x41, 0x56, 0x48, 0x89, 0xCE, 0x48, 0x89, 0xCF, 0x49, 0x89, 0xCE, 0x89, 0xD0];
        let leave = [0x41, 0x5E, 0x5F, 0x5E, 0xC3];
        // mov eax, `what`, but only its lowest byte: the rest shows what rax was.
        let out = |at: usize, what: u8| image.write(at, &[&[0xB0, what], &leave[..]].concat());
        for (site, without) in PARTS.iter().chain([&(ROOT, ROOT_WITHOUT)]) {
            image.write(site.at - enter.len(), &enter);
            out(site.at + site.bytes.len(), 1);
            out(*without, 2);
        }
        // Floats: rcx the part, xmm1 the number. vmovaps xmm7, xmm1; vxorps xmm0, xmm0, xmm0;
        // vbroadcastss xmm6 from [r8] and so on would hide what is tested: xmm1 * xmm6 (or 7) - xmm0
        // is xmm1 * xmm1 - 0 with both filled from it.
        let fill = [0xC5, 0xF8, 0x28, 0xF1, 0xC5, 0xF8, 0x28, 0xF9, 0xC5, 0xF8, 0x57, 0xC0, 0x48, 0x89, 0xC8, 0x90];
        // sub rsp, 48h; movups [rsp], xmm6; [rsp+10h], xmm7; [rsp+20h], xmm10; [rsp+30h], xmm11
        let save = [
            0x48, 0x83, 0xEC, 0x48, 0x0F, 0x11, 0x34, 0x24, 0x0F, 0x11, 0x7C, 0x24, 0x10, 0x44, 0x0F, 0x11, 0x54, 0x24,
            0x20, 0x44, 0x0F, 0x11, 0x5C, 0x24, 0x30,
        ];
        let restore = [
            0x0F, 0x10, 0x34, 0x24, 0x0F, 0x10, 0x7C, 0x24, 0x10, 0x44, 0x0F, 0x10, 0x54, 0x24, 0x20, 0x44, 0x0F, 0x10,
            0x5C, 0x24, 0x30, 0x48, 0x83, 0xC4, 0x48, 0xC3,
        ];
        let floats = [&save[..], &fill[..]].concat();
        // Into xmm0: nothing, or vmovaps xmm0, xmm11 / xmm10 / xmm7.
        let results: [&[u8]; 4] = [&[], &[], &[0xC4, 0xC1, 0x78, 0x28, 0xC3], &[0xC4, 0xC1, 0x78, 0x28, 0xC2]];
        for (height, result) in HEIGHTS.iter().zip(results) {
            image.write(height.site.at - floats.len(), &floats);
            image.write(height.site.at + height.site.bytes.len(), &[result, &restore[..]].concat());
        }
        image.write(TOUCH.at - floats.len(), &floats);
        // The sum as it is, 6 bytes: vmovaps xmm7, xmm0; two no-ops. Then xmm7.
        image.write(TOUCH.at + 17, &[0xC5, 0xF8, 0x28, 0xF8, 0x66, 0x90]);
        image.write(TOUCH_WITHOUT, &[&[0xC5, 0xF8, 0x28, 0xC7], &restore[..]].concat());
        image.refuses_other_code(&sites, place);
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        let at = |v: &Vec<u64>| v.as_ptr() as usize;
        // SAFETY: the code just written, for these signatures.
        let (check, sum) = unsafe {
            (
                |to: usize, state: usize, rax: usize| {
                    std::mem::transmute::<usize, extern "system" fn(usize, usize) -> usize>(
                        image.base + to - enter.len(),
                    )(state, rax)
                },
                |to: usize, part: usize, number: f32| {
                    std::mem::transmute::<usize, extern "system" fn(usize, f32) -> f32>(image.base + to - floats.len())(
                        part, number,
                    )
                },
            )
        };
        for (site, _) in &PARTS {
            let state = |part: usize| [0, part];
            let went = |part: usize| check(site.at, state(part).as_ptr() as usize, 0x1234_5600);
            assert_eq!(
                [went(at(&part)), went(at(&bare)), went(0)],
                [0x1234_5601, 0x1234_5602, 0x1234_5602],
                "{:#x}",
                site.at
            );
        }
        let went = |part: usize, al: usize| check(ROOT.at, part, 0x1234_5600 | al);
        assert_eq!([went(at(&part), 0), went(at(&part), 1)], [0x1234_5601, 0x1234_5602]);
        assert_eq!([went(at(&bare), 0), went(0, 0)], [0x1234_5602; 2]);
        for (i, height) in HEIGHTS.iter().enumerate() {
            let squared = if i < 2 { 9.0 } else { 0.0 };
            assert_eq!(sum(height.site.at, at(&part), 3.0), squared + 5.0, "{i}");
            assert_eq!(sum(height.site.at, at(&bare), 3.0), squared, "{i}");
        }
        // The upper half of xmm1 is 0, so the sum is the height alone.
        assert_eq!(
            [sum(TOUCH.at, at(&part), 3.0), sum(TOUCH.at, at(&bare), 3.0), sum(TOUCH.at, 0, 3.0)],
            [5.0, 3.0, 3.0]
        );
    }
}
