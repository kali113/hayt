//! The workers that look for fast things about to pass through others walk a
//! list of pairs without its lock. Each half of a pair is a handle: a place
//! in the table of physics objects (the low 16 bits) and how often that
//! place was given out (the high 16). Another thread can remove an object
//! meanwhile, and the title then reads through the null address its lookup
//! gave.
//!
//! Before each of the two places that look a pair up, both handles are
//! compared with the table now. A pair with a half that is gone is passed
//! over as one that does not touch; every other pair takes the title's own
//! way, all its registers as they were. A third place, which looks one
//! object up again after the pair was dealt with, gets a check of the
//! table's size.

#[cfg(windows)]
use super::Title;
use super::asm::{Code, IF_NOT_BELOW, IF_NOT_ZERO, IF_ZERO, Label};
use super::{Print, Site, print};

/// In the test of a pair (r14), with one handle in eax and the level in rdx:
/// `movzx ecx, ax; mov r8d, eax`.
const TEST: Site = Site { at: 0x2F_EB48, bytes: &[0x0F, 0xB7, 0xC8, 0x41, 0x89, 0xC0] };
/// Where it answers that the pair does not touch.
const APART: usize = 0x2F_F164;

/// Behind the call of that test, its answer in eax and the pair in rsi:
/// `mov edx, [rsi+4]; mov rcx, rsi`.
const ANSWERED: Site = Site { at: 0x51C_34DC, bytes: &[0x8B, 0x56, 0x04, 0x48, 0x89, 0xF1] };
/// The call before it, and the load of the level behind it.
const TEST_CALL: Site = Site { at: 0x51C_34D7, bytes: &[0xE8, 0xE4, 0xB5, 0x13, 0xFB] };
const LEVEL_LOAD: Site = Site { at: 0x51C_34E2, bytes: &[0x48, 0x8B, 0x35, 0x5F, 0xBE, 0x9F, 0x05] };
/// The call that clears what was kept of the pair (rcx), and the function's
/// end behind it.
const CLEAR: usize = 0x51C_3534;
const END: usize = 0x51C_3539;
/// The lookup at its end, a handle in ecx and the level in rsi:
/// `movzx eax, cx; mov edx, ecx`.
const AGAIN: Site = Site { at: 0x51C_3608, bytes: &[0x0F, 0xB7, 0xC1, 0x89, 0xCA] };

/// Where the title keeps the level's address. In the level: the table's
/// number of places at 24h and its address at 28h; a place is 16 bytes, the
/// object and then its count.
const LEVEL: usize = 0xABB_F348;

const AROUND: [Print; 8] = [
    print(0x2F_EB2D, 27, 0x8FE3_E6C2_5859_E867),
    print(0x2F_EBA5, 11, 0x3D56_8C9F_2E6B_D896),
    print(0x2F_EBB0, 11, 0x8B1B_96BD_33AF_485B),
    print(APART, 12, 0x1EEB_DB6B_B96C_833B),
    print(0x51C_350A, 38, 0xD330_3097_719C_B64B),
    print(CLEAR, 17, 0xED8B_9074_0FCB_860C),
    print(0x51C_3556, 13, 0x5BD8_21DA_35BA_8D66),
    print(0x51C_360D, 15, 0x8664_4F67_BC30_F266),
];

const GONE: Label = Label(0);
const NOT_TOUCHING: Label = Label(1);

/// To [`GONE`] unless the level in rdx has an object for the handle that
/// `load` puts into r8d. Changes rcx, r8 and the flags.
fn look_up(code: &mut Code, load: &[u8]) {
    code.add(load);
    code.add(&[0x41, 0x0F, 0xB7, 0xC8, 0x3B, 0x4A, 0x24]).when(IF_NOT_BELOW, GONE); // movzx ecx, r8w; cmp ecx, [rdx+24h]
    code.add(&[0x48, 0xC1, 0xE1, 0x04, 0x48, 0x03, 0x4A, 0x28]); // shl rcx, 4; add rcx, [rdx+28h]
    code.add(&[0x41, 0xC1, 0xE8, 0x10]); // shr r8d, 16
    code.add(&[0x66, 0x44, 0x39, 0x41, 0x08]).when(IF_NOT_ZERO, GONE); // cmp [rcx+8], r8w
    code.add(&[0x48, 0x83, 0x39, 0x00]).when(IF_ZERO, GONE); // cmp qword [rcx], 0
}

/// To [`GONE`] without a level in rdx or without its table.
fn need_table(code: &mut Code) {
    code.add(&[0x48, 0x85, 0xD2]).when(IF_ZERO, GONE); // test rdx, rdx
    code.add(&[0x48, 0x83, 0x7A, 0x28, 0x00]).when(IF_ZERO, GONE); // cmp qword [rdx+28h], 0
}

/// Before [`TEST`], which writes rcx and r8, the only registers changed here.
fn test_stub(behind: usize, apart: usize) -> Vec<u8> {
    let mut code = Code::default();
    code.add(&[0x9C]); // pushfq
    need_table(&mut code);
    look_up(&mut code, &[0x41, 0x89, 0xC0]); // mov r8d, eax
    look_up(&mut code, &[0x45, 0x8B, 0x06]); // mov r8d, [r14]
    code.add(&[0x9D]).add(TEST.bytes).leave(behind); // popfq
    code.here(GONE).add(&[0x9D]).leave(apart);
    code.done()
}

/// Before [`ANSWERED`]. A call was just made, so of the registers it may
/// change only eax counts. A pair that is gone and did not touch is cleared
/// as the title does.
fn answered_stub(level: usize, behind: usize, clear: usize, end: usize) -> Vec<u8> {
    let mut code = Code::default();
    code.load([0x48, 0xBA], level).add(&[0x48, 0x8B, 0x12]); // mov rdx, level; mov rdx, [rdx]
    need_table(&mut code);
    look_up(&mut code, &[0x44, 0x8B, 0x46, 0x04]); // mov r8d, [rsi+4]
    look_up(&mut code, &[0x44, 0x8B, 0x06]); // mov r8d, [rsi]
    code.add(ANSWERED.bytes).leave(behind);
    code.here(GONE).add(&[0x48, 0x89, 0xF1, 0x85, 0xC0]).when(IF_ZERO, NOT_TOUCHING); // mov rcx, rsi; test eax, eax
    code.leave(end).here(NOT_TOUCHING).leave(clear);
    code.done()
}

/// [`AGAIN`], and to the end where the table has no such place.
fn again_stub(behind: usize, end: usize) -> Vec<u8> {
    let mut code = Code::default();
    code.add(AGAIN.bytes).add(&[0x9C, 0x3B, 0x46, 0x24]).when(IF_NOT_BELOW, GONE); // pushfq; cmp eax, [rsi+24h]
    code.add(&[0x9D]).leave(behind).here(GONE).add(&[0x9D]).leave(end); // popfq
    code.done()
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe {
        title.compare_prints(&AROUND)?;
        change_code(title)
    }
}

/// # Safety
/// As [`super::install`], with [`AROUND`] compared.
#[cfg(windows)]
unsafe fn change_code(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&TEST, &TEST_CALL, &ANSWERED, &LEVEL_LOAD, &AGAIN]) }?;
    let base = title.base;
    let behind = |site: &Site| base + site.at + site.bytes.len();
    let level = title.address(LEVEL, 8)?;
    // SAFETY: whole instructions, compared above, that no branch enters but
    // at the first; each stub runs them, or goes where the title goes with a
    // pair that is done with.
    unsafe {
        title.together(|edits| {
            edits.jump(TEST.at, TEST.bytes.len(), &test_stub(behind(&TEST), base + APART))?;
            let answered = answered_stub(level, behind(&ANSWERED), base + CLEAR, base + END);
            edits.jump(ANSWERED.at, ANSWERED.bytes.len(), &answered)?;
            edits.jump(AGAIN.at, AGAIN.bytes.len(), &again_stub(behind(&AGAIN), base + END))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sites_name_the_test_and_the_level() {
        let aim = |site: &Site| {
            let end = site.bytes.len();
            let by = i32::from_le_bytes(site.bytes[end - 4..].try_into().unwrap());
            (site.at + end).wrapping_add_signed(by as isize)
        };
        assert_eq!((aim(&TEST_CALL), aim(&LEVEL_LOAD)), (0x2F_EAC0, LEVEL));
        assert_eq!((TEST_CALL.at + 5, ANSWERED.at + 6), (ANSWERED.at, LEVEL_LOAD.at));
    }

    #[cfg(windows)]
    #[test]
    fn only_a_pair_that_is_whole_goes_on() {
        use crate::title_guards::testing::Image;
        let sites = [&TEST, &TEST_CALL, &ANSWERED, &LEVEL_LOAD, &AGAIN];
        let image = Image::new(&sites);
        // Three objects' places: (object, count); the second is empty.
        let table: [[u64; 2]; 3] = [[0x1111, 7], [0, 3], [0x3333, 9]];
        let mut level = [0u64; 6];
        level[4] = (table.len() as u64) << 32;
        level[5] = table.as_ptr() as u64;
        image.write(LEVEL, &(level.as_ptr() as u64).to_le_bytes());
        // Each: push rsi; push r14; sub rsp, 28h, the registers of the place
        // from the arguments (pair, level, handle or answer), then the end.
        let enter = [0x56, 0x41, 0x56, 0x48, 0x83, 0xEC, 0x28];
        let leave = [0x48, 0x83, 0xC4, 0x28, 0x41, 0x5E, 0x5E, 0xC3];
        let begin = |site: &Site, set: &[u8]| {
            let code = [&enter[..], set].concat();
            image.write(site.at - code.len(), &code);
            site.at - code.len()
        };
        // An end that answers `what`.
        let answer = |at: usize, what: u8| image.write(at, &[&[0xB8, what, 0, 0, 0], &leave[..]].concat());
        // mov r14, rcx; mov eax, r8d (rdx is the level)
        let test = begin(&TEST, &[0x49, 0x89, 0xCE, 0x44, 0x89, 0xC0]);
        // Behind it: lea rax, [r8+rcx]; the sum of what the two instructions made.
        image.write(TEST.at + 6, &[&[0x49, 0x8D, 0x04, 0x08], &leave[..]].concat());
        answer(APART, 1);
        image.refuses_other_code(&sites, change_code);
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { change_code(image.title()) }.unwrap();
        // SAFETY: the code just written, for this signature.
        let run = |at: usize, first: usize, second: usize, third: u32| unsafe {
            std::mem::transmute::<usize, extern "system" fn(usize, usize, u32) -> usize>(image.base + at)(
                first, second, third,
            )
        };
        let handle = |place: u32, count: u32| count << 16 | place;
        let (first, third) = (handle(0, 7), handle(2, 9));
        let gone = [handle(0, 6), handle(1, 3), handle(3, 0), handle(0xFFFF, 0xFFFF)];
        let at_level = level.as_ptr() as usize;
        let tested = |a: u32, b: u32| run(test, [a, b].as_ptr() as usize, at_level, b);
        assert_eq!(tested(first, third), (third + 2) as usize);
        assert_eq!(tested(third, first), first as usize);
        for g in gone {
            assert_eq!((tested(first, g), tested(g, first)), (1, 1), "{g:#x}");
        }
        assert_eq!(run(test, [first, third].as_ptr() as usize, 0, third), 1, "no level");

        // mov rsi, rcx; mov eax, r8d. Placed now: the call before it was compared.
        let answered = begin(&ANSWERED, &[0x48, 0x89, 0xCE, 0x44, 0x89, 0xC0]);
        // Behind it: lea eax, [rdx+1]
        image.write(ANSWERED.at + 6, &[&[0x8D, 0x42, 0x01], &leave[..]].concat());
        image.write(CLEAR, &[0xB0, 2, 0x90, 0x90, 0x90]); // mov al, 2 and on to the end
        image.write(END, &leave);
        let went = |a: u32, b: u32, touch: u32| run(answered, [a, b].as_ptr() as usize, 0, touch);
        for touch in [0, 1] {
            assert_eq!(went(first, third, touch), third as usize + 1);
        }
        for g in gone {
            assert_eq!((went(first, g, 0), went(g, first, 0)), (2, 2), "cleared: {g:#x}");
            assert_eq!((went(first, g, 0x55), went(g, first, 0x55)), (0x55, 0x55), "not cleared: {g:#x}");
        }

        // mov rsi, rdx (ecx is the handle)
        let again = begin(&AGAIN, &[0x48, 0x89, 0xD6]);
        image.write(AGAIN.at + 5, &[&[0x8D, 0x42, 0x01], &leave[..]].concat()); // lea eax, [rdx+1]
        assert_eq!(run(again, third as usize, at_level, 0), third as usize + 1);
        assert_eq!(run(again, handle(3, 1) as usize, at_level, 0), 3, "to the end");
    }
}
