//! Two guards for entities that are not whole.
//!
//! - The scan of the interiors takes from each place of a pool the object
//!   that holds its bounds, and asks a function of two instructions for
//!   their address, the object's plus 70h. A place that is taken but not
//!   filled in yet has no object: the scan then read address 70h. It gets a
//!   box now whose least corner lies above its greatest, which the scan
//!   passes over by itself.
//! - Two short functions use what the lookup of an entity's part gives
//!   without a look at whether it gave anything: is the part inactive, and
//!   does a ped writhe on the ground. Without the part the answers are now
//!   yes and no, what an entity gets that has nothing to do there.

use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(windows)]
use super::Title;
use super::{Site, to_say};

/// In the scan: `mov rcx, [rbx+r13+188h]`, the call, and the loads of both
/// corners, `vmovaps xmm1, [rax]; vmovaps xmm2, [rax+10h]`.
const SCAN: Site = Site {
    at: 0x50E_7321,
    bytes: &[
        0x4A, 0x8B, 0x8C, 0x2B, 0x88, 0x01, 0x00, 0x00, 0xE8, 0xE2, 0x02, 0x00, 0x00, 0xC5, 0xF8, 0x28, 0x08, 0xC5, 0xF8,
        0x28, 0x50, 0x10,
    ],
};
/// Where the call is in it.
const CALL_AT: usize = 8;
const CALL: [u8; 5] = [0xE8, 0xE2, 0x02, 0x00, 0x00];
/// What it calls: `lea rax, [rcx+70h]; ret`.
const BOUNDS_OF: Site = Site { at: 0x50E_7610, bytes: &[0x48, 0x8D, 0x41, BOUNDS as u8, 0xC3] };
const BOUNDS: usize = 0x70;

/// Two corners of four floats, aligned as the scan's loads need them.
#[repr(C, align(16))]
struct Corners([f32; 8]);
static NO_BOUNDS: Corners = Corners([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]);

/// In place of the function that answers where an object's bounds are.
extern "system" fn bounds(object: usize) -> usize {
    static PASSED: AtomicU64 = AtomicU64::new(0);
    if object != 0 {
        return object.wrapping_add(BOUNDS);
    }
    let passed = PASSED.fetch_add(1, Ordering::Relaxed) + 1;
    if to_say(passed) {
        tracing::info!("title guards: {passed} interiors without bounds passed over so far");
    }
    &raw const NO_BOUNDS as usize
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place_bounds(title: Title) -> Result<(), String> {
    // SAFETY: a direct call, compared; the hook takes and answers the same.
    unsafe {
        title.compare(&[&SCAN, &BOUNDS_OF])?;
        hayt_loader::call_site(title.base + SCAN.at + CALL_AT, &CALL, bounds as *const () as usize)
    }
    .map_err(|e| e.to_string())
}

/// `test byte ptr [rax+20h], 1; sete al`: whether the part is inactive.
const INACTIVE: Site = Site { at: 0x69_AF23, bytes: &[0xF6, 0x40, 0x20, 0x01, 0x0F, 0x94, 0xC0] };
/// `mov al, [rax+0E5Dh]; and al, 40h; shr al, 6`: whether the ped writhes.
const WRITHING: Site =
    Site { at: 0x44F_41A4, bytes: &[0x8A, 0x80, 0x5D, 0x0E, 0x00, 0x00, 0x24, 0x40, 0xC0, 0xE8, 0x06] };
/// Each with the bytes of its first instruction, the one that reads the part.
const PARTS: [(&Site, u8); 2] = [(&INACTIVE, 4), (&WRITHING, 6)];

/// The title's instructions, without the first, `read` bytes long, when
/// there is no part. rax is 0 then and the zero flag set: `sete al` makes it
/// 1, and the `and` and `shr` leave it 0.
fn part_stub(site: &Site, read: u8) -> Vec<u8> {
    let mut stub = vec![0x48, 0x85, 0xC0, 0x74, read]; // test rax, rax; jz behind the read
    stub.extend(site.bytes);
    stub.push(0xC3); // ret
    stub
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place_parts(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&PARTS.map(|(site, _)| site)) }?;
    for (site, read) in PARTS {
        // SAFETY: whole instructions, compared above, that no branch enters
        // but at the first. The stub changes what they change, rax and the
        // flags. Each works without the other.
        unsafe { hayt_loader::call_stub(title.base + site.at, site.bytes, &part_stub(site, read)) }
            .map_err(|e| format!("title+{:#x}: {e}", site.at))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_call_is_the_one_of_the_function_that_answers_the_bounds() {
        assert_eq!(SCAN.bytes[CALL_AT..CALL_AT + 5], CALL);
        let by = i32::from_le_bytes(CALL[1..].try_into().unwrap());
        assert_eq!((SCAN.at + CALL_AT + 5).wrapping_add_signed(by as isize), BOUNDS_OF.at);
    }

    #[test]
    fn an_object_answers_as_before_and_none_a_box_that_is_passed_over() {
        assert_eq!(bounds(0x1234_5000), 0x1234_5070);
        assert_eq!(bounds(0), &raw const NO_BOUNDS as usize);
        assert_eq!(bounds(0) % 16, 0);
        assert!((0..4).all(|axis| NO_BOUNDS.0[axis] > NO_BOUNDS.0[axis + 4]));
    }

    #[test]
    fn a_part_stub_jumps_over_the_read_alone() {
        for (site, read) in PARTS {
            let code = part_stub(site, read);
            assert!(code.len() <= 48);
            assert_eq!(&code[5..5 + site.bytes.len()], site.bytes);
            assert_eq!(code.last(), Some(&0xC3));
        }
        assert_eq!(INACTIVE.bytes[4..], [0x0F, 0x94, 0xC0]);
        assert_eq!(WRITHING.bytes[6..], [0x24, 0x40, 0xC0, 0xE8, 0x06]);
    }

    #[cfg(windows)]
    #[test]
    fn a_part_answers_as_before_and_none_is_inactive_and_does_not_writhe() {
        use crate::title_guards::testing::Image;
        type Ask = extern "system" fn(*const u8) -> u8;
        let image = Image::new(&[&INACTIVE, &WRITHING]);
        let [inactive, writhing] = [&INACTIVE, &WRITHING].map(|site| {
            let before = [0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xC8]; // sub rsp, 28h; mov rax, rcx
            image.write(site.at - before.len(), &before);
            image.write(site.at + site.bytes.len(), &[0x48, 0x83, 0xC4, 0x28, 0xC3]); // add rsp, 28h; ret
            // SAFETY: the code just written, for this signature.
            unsafe { std::mem::transmute::<usize, Ask>(image.base + site.at - before.len()) }
        });
        let every = || {
            for flags in 0..=u8::MAX {
                let mut part = vec![!flags; 0xE60];
                (part[0x20], part[0xE5D]) = (flags, flags);
                assert_eq!(inactive(part.as_ptr()), u8::from(flags & 1 == 0), "{flags:#x}");
                assert_eq!(writhing(part.as_ptr()), flags >> 6 & 1, "{flags:#x}");
            }
        };
        every();
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { place_parts(image.title()) }.unwrap();
        every();
        // Before, these read addresses 20h and 0E5Dh.
        assert_eq!((inactive(std::ptr::null()), writhing(std::ptr::null())), (1, 0));
    }

    #[cfg(windows)]
    #[test]
    fn the_scan_reads_the_box_of_a_place_without_an_object() {
        use crate::title_guards::testing::Image;
        // The title's own loads need it.
        #[cfg(target_arch = "x86_64")]
        if !std::arch::is_x86_feature_detected!("avx") {
            return;
        }
        let image = Image::new(&[&SCAN, &BOUNDS_OF]);
        // push rbx; push r13; sub rsp, 28h; mov rbx, rcx; xor r13d, r13d
        let before = [0x53, 0x41, 0x55, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCB, 0x45, 0x31, 0xED];
        image.write(SCAN.at - before.len(), &before);
        // add rsp, 28h; pop r13; pop rbx; ret: the address is still in rax
        image.write(SCAN.at + SCAN.bytes.len(), &[0x48, 0x83, 0xC4, 0x28, 0x41, 0x5D, 0x5B, 0xC3]);
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { place_bounds(image.title()) }.unwrap();
        // SAFETY: the code just written, for this signature.
        let scan = unsafe {
            std::mem::transmute::<usize, extern "system" fn(*const usize) -> usize>(image.base + SCAN.at - before.len())
        };
        let object = [const { Corners([0.0; 8]) }; 8];
        let mut place = [0usize; 0x190 / 8];
        assert_eq!(scan(place.as_ptr()), &raw const NO_BOUNDS as usize);
        place[0x188 / 8] = object.as_ptr() as usize;
        assert_eq!(scan(place.as_ptr()), object.as_ptr() as usize + BOUNDS);
    }

    #[cfg(windows)]
    #[test]
    fn other_code_is_left_as_it_is() {
        use crate::title_guards::testing::Image;
        Image::new(&[&SCAN, &BOUNDS_OF]).refuses_other_code(&[&SCAN, &BOUNDS_OF], place_bounds);
        Image::new(&[&INACTIVE, &WRITHING]).refuses_other_code(&[&INACTIVE, &WRITHING], place_parts);
    }
}
