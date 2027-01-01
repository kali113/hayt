//! Three faults of the title's own in the picture, repaired (always on, no `HAYT_*` switch):
//!
//! - A first place is no motion. The title stores how far each drawable came since the last frame, for the filter of
//!   the ray-traced sun shadows. One just made has no old place, so its whole place on the map is stored as its way,
//!   and what stands still is not stored again: the shadows of a fence or a palm miss the filter and show as dots. A
//!   way from an old place of zero, or of 64 metres or more in one frame, is stored as none.
//! - Glass seen from under water. Glass is drawn again after the water, with a copy of the scene to show through it,
//!   but the title binds its black picture over that copy. The test that decides now also asks for the pass after the
//!   water.
//! - The phone. Every look a script sets or clears makes the exposure jump to its target for three frames, seen as a
//!   flash as the phone opens and closes. The phone's look, which only blurs what is behind it, no longer does.
//!
//! Each is byte-checked before anything is written and left out alone where its code differs. They repair the title's
//! code and hold for every Apple GPU family. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

/// Code of the title's at an offset of its image.
type Code = (usize, &'static [u8]);

/// `or eax, r11d` (the way, packed), its store at F4h of the drawable in `rdi`, and the jump past the other store.
const WAY: Code = (0x8_FBD5, &[0x44, 0x09, 0xD8, 0x89, 0x87, 0xF4, 0x00, 0x00, 0x00, 0xEB, 0x05]);
const WAY_STORE: Code = (0x8_FBD8, &[0x89, 0x87, 0xF4, 0x00, 0x00, 0x00]);
/// Where a packed way begins to be 64 metres: its top five bits are the exponent, biased by 16.
const FAR: u32 = 22 << 27;
/// Called in place of the store: `eax` the way, `rdi` the drawable, `rsi` its old matrix, whose place in whole metres
/// is three integers from 30h. No register and no flag changes.
#[rustfmt::skip]
const STORE: [u8; 46] = {
    let far = FAR.to_le_bytes();
    [
        0x9C,                                 // pushfq
        0x3D, far[0], far[1], far[2], far[3], // cmp eax, FAR
        0x73, 0x12,                           // jae still
        0x83, 0x7E, 0x30, 0x00, 0x75, 0x18,   // cmp dword [rsi+30h], 0; jne moved
        0x83, 0x7E, 0x34, 0x00, 0x75, 0x12,   // cmp dword [rsi+34h], 0; jne moved
        0x83, 0x7E, 0x38, 0x00, 0x75, 0x0C,   // cmp dword [rsi+38h], 0; jne moved
        // still:
        0xC7, 0x87, 0xF4, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // mov dword [rdi+0F4h], 0
        0x9D, 0xC3,                           // popfq; ret
        // moved:
        0x89, 0x87, 0xF4, 0x00, 0x00, 0x00,   // mov [rdi+0F4h], eax
        0x9D, 0xC3,                           // popfq; ret
    ]
};

/// `pass | 20h == 2Bh`: glass, or glass in a mirror, gets the black picture.
const BLACK_BEHIND: Code = (0x20_5046, &[0x89, 0xF0, 0x83, 0xC8, 0x20, 0x83, 0xF8, 0x2B]);
/// `lea eax, [rsi-0Bh]; and al, 0DFh; or al, dil`: the same, and not after the water.
const SCENE_BEHIND: [u8; 8] = [0x8D, 0x46, 0xF5, 0x24, 0xDF, 0x40, 0x08, 0xF8];
/// What makes `esi` the pass and `edi` whether it is the one after the water, and what reads the test: the `je` and
/// `mov ecx, ebp; mov edx, edi`, where `edi` is still that flag.
const GLASS_AROUND: [Code; 5] = [
    (0x20_4CC0, &[0x89, 0xD6]),
    (0x20_4CD8, &[0x44, 0x89, 0xCF]),
    BLACK_BEHIND,
    (0x20_504E, &[0x0F, 0x84]),
    (0x20_5054, &[0x89, 0xE9, 0x89, 0xFA]),
];

/// The entries of the two script functions that set a look by its name and clear it.
const SET: Code = (0x3C2_3680, &[0x48, 0x83, 0xEC, 0x28, 0x89, 0xCA]);
const CLEAR: Code = (0x3C3_5F40, &[0x48, 0xB8, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x80, 0x3F]);
/// Both end in a jump to the function that asks the exposure to jump, `mov [count], ecx; ret`.
const ASK: usize = 0x5B7_D8F0;
/// The frames the exposure still jumps for, and the look in place.
const AT_ONCE: usize = 0x765_9800;
const LOOK: usize = 0xAB4_BB04;
/// The instructions that name them: where, their opcode, and the place their 32-bit displacement aims at.
const AIMS: [(usize, &[u8], usize); 5] = [
    (SET.0 + 18, &[0x89, 0x05], LOOK),          // mov [look], eax
    (SET.0 + 43, &[0xE9], ASK),                 // jmp ask
    (CLEAR.0 + 15, &[0x48, 0x89, 0x05], LOOK),  // mov [look], rax
    (CLEAR.0 + 39, &[0xE9], ASK),               // jmp ask
    (ASK, &[0x89, 0x0D], AT_ONCE),              // mov [count], ecx
];
/// The frames both ask for (`mov ecx, 3`).
const ASKED: u32 = 3;
const ASKS: [Code; 2] = [(SET.0 + 34, &[0xB9, 3, 0, 0, 0]), (CLEAR.0 + 10, &[0xB9, 3, 0, 0, 0])];
/// The name of the phone's look.
const PHONES: u32 = 0x89FC_4A95;
const NO_LOOK: i32 = -1;

fn is(image: &[u8], (at, code): Code) -> bool {
    image.get(at..at + code.len()) == Some(code)
}

/// Whether the instruction `op` with a 32-bit displacement after it stands at `at` and aims at `to`.
fn aims(image: &[u8], (at, op, to): (usize, &'static [u8], usize)) -> bool {
    let end = at + op.len() + 4;
    is(image, (at, op))
        && image.get(end - 4..end).is_some_and(|d| {
            end.checked_add_signed(i32::from_le_bytes([d[0], d[1], d[2], d[3]]) as isize) == Some(to)
        })
}

fn phone_known(image: &[u8]) -> bool {
    [SET, CLEAR].into_iter().chain(ASKS).all(|c| is(image, c))
        && AIMS.into_iter().all(|a| aims(image, a))
        && [AT_ONCE, LOOK].iter().all(|at| at + 4 <= image.len())
}

/// Installs each repair whose code is the one known.
///
/// # Safety
/// `base` is the mapped title image of `size` bytes; no title thread runs yet.
#[cfg(windows)]
pub(super) unsafe fn install(base: usize, size: usize) {
    // SAFETY: the mapped image, by the contract; only read, and not kept past the writes below.
    let known = {
        let image = unsafe { std::slice::from_raw_parts(base as *const u8, size) };
        [is(image, WAY), GLASS_AROUND.into_iter().all(|c| is(image, c)), phone_known(image)]
    };
    let said = |what: &str, known: bool, put: &dyn Fn() -> Result<(), hayt_loader::DetourError>| {
        if !known {
            println!("picture        {what}: left as it is, the code is not the one known");
        } else if let Err(why) = put() {
            println!("picture        {what}: left as it is: {why}");
        } else {
            println!("picture        {what}: repaired");
        }
    };
    // SAFETY: whole instructions of the image, compared above and by the loader again. The stub stands for one store
    // and changes nothing else; the test is as long as the one it replaces and ends in the flag the next jump reads.
    said("first motion of a new object", known[0], &|| unsafe {
        hayt_loader::call_stub(base + WAY_STORE.0, WAY_STORE.1, &STORE)
    });
    // SAFETY: as above.
    said("glass seen from under water", known[1], &|| unsafe {
        hayt_loader::patch(base + BLACK_BEHIND.0, BLACK_BEHIND.1, &SCENE_BEHIND)
    });
    // SAFETY: as above; the hooks have the signatures of the functions they stand before.
    said("exposure as the phone opens", known[2], &|| unsafe { phone::place(base) });
}

/// Runs `title`; for the phone's look, the count it asked for goes back to what it was.
fn eased<R>(at_once: &std::sync::atomic::AtomicU32, phone: bool, title: impl FnOnce() -> R) -> R {
    use std::sync::atomic::Ordering::{AcqRel, Acquire};
    // The title's count, which other threads of its read: ordered as its x86 code would be.
    let before = at_once.load(Acquire);
    let result = title();
    if phone {
        let _ = at_once.compare_exchange(ASKED, before, AcqRel, Acquire);
    }
    result
}

/// Whether the look in place is the phone's, by the index it had when it was set.
fn is_phone(look: i32, phone: i32) -> bool {
    look != NO_LOOK && look == phone
}

#[cfg(windows)]
mod phone {
    use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};

    use super::{AT_ONCE, CLEAR, LOOK, NO_LOOK, PHONES, SET, eased, is_phone};

    static BASE: AtomicUsize = AtomicUsize::new(0);
    static TITLE_SET: AtomicUsize = AtomicUsize::new(0);
    static TITLE_CLEAR: AtomicUsize = AtomicUsize::new(0);
    static PHONE_LOOK: AtomicI32 = AtomicI32::new(NO_LOOK);

    fn at_once() -> &'static AtomicU32 {
        // SAFETY: a number of the title's in the mapped image, on four bytes.
        unsafe { AtomicU32::from_ptr((BASE.load(Ordering::Relaxed) + AT_ONCE) as *mut u32) }
    }

    fn look() -> i32 {
        // SAFETY: as in [`at_once`].
        unsafe { AtomicI32::from_ptr(BASE.load(Ordering::Relaxed).wrapping_add(LOOK) as *mut i32) }.load(Ordering::Acquire)
    }

    extern "system" fn set(name: u32) -> u64 {
        // SAFETY: the title's function, stored before the first call could come here.
        let title: extern "system" fn(u32) -> u64 = unsafe { std::mem::transmute(TITLE_SET.load(Ordering::Acquire)) };
        let phone = name == PHONES;
        let result = eased(at_once(), phone, || title(name));
        if phone {
            PHONE_LOOK.store(look(), Ordering::Relaxed);
        }
        result
    }

    extern "system" fn clear() -> u64 {
        // SAFETY: as in [`set`].
        let title: extern "system" fn() -> u64 = unsafe { std::mem::transmute(TITLE_CLEAR.load(Ordering::Acquire)) };
        eased(at_once(), is_phone(look(), PHONE_LOOK.load(Ordering::Relaxed)), || title())
    }

    /// # Safety
    /// As [`super::install`], with the code of [`super::phone_known`]. `clear` alone changes nothing: it needs the
    /// index only `set` stores.
    pub(super) unsafe fn place(base: usize) -> Result<(), hayt_loader::DetourError> {
        BASE.store(base, Ordering::Relaxed);
        // SAFETY: by the contract; both entries are whole instructions with no operand relative to their place.
        unsafe {
            hayt_loader::detour(base + CLEAR.0, CLEAR.1, &[], clear as *const () as usize, &TITLE_CLEAR)?;
            hayt_loader::detour(base + SET.0, SET.1, &[], set as *const () as usize, &TITLE_SET)
        }
    }

    /// Which instructions touch the title's memory: x86's order must stay (`order_probe.rs`).
    #[cfg(all(test, target_arch = "arm64ec"))]
    mod order_tests {
        use super::*;
        use crate::order_probe::Shared;

        #[test]
        fn the_look_in_place_is_read_with_acquire() {
            let shared = Shared::new(1);
            BASE.store(shared.at.wrapping_sub(LOOK), Ordering::Release);
            shared.assert_x86_order(1, || assert_eq!(look(), 0));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

    use super::*;

    #[test]
    fn the_places_written_lie_in_the_code_compared() {
        assert_eq!(&WAY.1[WAY_STORE.0 - WAY.0..][..WAY_STORE.1.len()], WAY_STORE.1);
        assert_eq!(BLACK_BEHIND.1.len(), SCENE_BEHIND.len());
        assert_eq!(BLACK_BEHIND.0 + BLACK_BEHIND.1.len(), GLASS_AROUND[3].0);
    }

    #[test]
    fn an_aim_is_the_displacement_from_the_instructions_end() {
        let mut image = vec![0u8; 64];
        image[8..14].copy_from_slice(&[0x89, 0x05, 0x12, 0, 0, 0]);
        assert!(aims(&image, (8, &[0x89, 0x05], 32)));
        assert!(!aims(&image, (8, &[0x89, 0x05], 33)));
        assert!(!aims(&image, (8, &[0x89, 0x0D], 32)));
        image[20..25].copy_from_slice(&[0xE9, 0xEB, 0xFF, 0xFF, 0xFF]);
        assert!(aims(&image, (20, &[0xE9], 4)));
        // Past the image's end: no match, no panic.
        assert!(!aims(&image, (62, &[0x00], 4)) && !is(&image, (60, &[0; 8])) && !phone_known(&image));
    }

    #[test]
    fn the_phone_leaves_the_exposure_as_it_was_and_nothing_else_does() {
        for (phone, before, asked, after) in [(true, 0, ASKED, 0), (true, 2, ASKED, 2), (false, 0, ASKED, ASKED), (true, 0, 2, 2)] {
            let count = AtomicU32::new(before);
            eased(&count, phone, || count.store(asked, Relaxed));
            assert_eq!(count.load(Relaxed), after, "{phone} {before} {asked}");
        }
        assert!(is_phone(3553, 3553) && !is_phone(63, 3553) && !is_phone(NO_LOOK, NO_LOOK));
    }

    /// The x86-64 code itself, run where the tests' host can.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    mod run {
        use super::*;

        unsafe extern "C" {
            fn mmap(at: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
        }

        /// `code` in a page of the test's own, kept.
        fn page_of(code: &[u8]) -> usize {
            // SAFETY: a fresh private mapping (read, write, execute), longer than the code.
            unsafe {
                let page = mmap(std::ptr::null_mut(), 4096, 7, 0x22, -1, 0);
                assert_ne!(page as isize, -1);
                std::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len());
                page as usize
            }
        }

        #[test]
        fn only_glass_after_the_water_keeps_the_scene_behind_it() {
            // push rsi; push rdi; mov esi, ecx; mov edi, edx; the test; sete al; movzx eax, al; pop rdi; pop rsi; ret
            let around = |test: &[u8]| {
                let code = [&[0x56, 0x57, 0x89, 0xCE, 0x89, 0xD7], test, &[0x0F, 0x94, 0xC0, 0x0F, 0xB6, 0xC0, 0x5F, 0x5E, 0xC3]];
                // SAFETY: the code above, of this signature.
                unsafe { std::mem::transmute::<usize, extern "win64" fn(u32, u32) -> u32>(page_of(&code.concat())) }
            };
            let (title, ours) = (around(BLACK_BEHIND.1), around(&SCENE_BEHIND));
            for pass in 0..0x80 {
                let glass = pass == 0x0B || pass == 0x2B;
                for after in [0, 1] {
                    // Only the flag's low byte is set by the title's callers.
                    let flag = 0xA5A5_A500 | after;
                    assert_eq!(title(pass, flag) != 0, glass, "{pass:#x}");
                    assert_eq!(ours(pass, flag) != 0, glass && after == 0, "{pass:#x} {after}");
                }
            }
        }

        /// The title's packing: a sign and eight bits for each part, one exponent for the three.
        fn pack(way: [f32; 3]) -> u32 {
            let most = way.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let exponent = if most == 0.0 { 0 } else { (most.log2().floor() as i32 + 16).clamp(0, 31) };
            way.iter().enumerate().fold((exponent as u32) << 27, |word, (i, v)| {
                let part = (v.abs() / 2f32.powi(exponent - 24)) as u32 & 0x1FE;
                word | (part | u32::from(*v < 0.0)) << (9 * i)
            })
        }

        #[test]
        fn a_first_place_is_no_way_and_real_ways_stay() {
            let code = page_of(&STORE);
            let stored = |old: [i32; 3], way: u32| {
                let mut matrix = [0i32; 16];
                matrix[12..15].copy_from_slice(&old);
                matrix[15] = 0x1234;
                let mut drawable = [0xAAAA_AAAAu32; 0x40];
                for flags in [0x202u64, 0x202 | 0x8D5] {
                    let (mut a, mut after) = (u64::from(way) | 0x55 << 32, flags);
                    // SAFETY: the stub reads the matrix, writes the drawable and returns. The stack is moved past the
                    // red zone, which the call would write into.
                    unsafe {
                        std::arch::asm!(
                            "sub rsp, 128", "push {flags}", "popfq", "call {code}", "pushfq", "pop {flags}", "add rsp, 128",
                            code = in(reg) code, flags = inout(reg) after,
                            inout("rax") a, in("rsi") matrix.as_ptr(), in("rdi") drawable.as_mut_ptr(),
                        );
                    }
                    assert_eq!((a, after & 0x8D5), (u64::from(way) | 0x55 << 32, flags & 0x8D5));
                }
                assert!(drawable.iter().enumerate().all(|(i, v)| i == 0xF4 / 4 || *v == 0xAAAA_AAAA));
                drawable[0xF4 / 4]
            };
            assert!(pack([0.0, -63.9, 1.0]) < FAR && pack([0.0, -64.0, 1.0]) >= FAR);
            let made = pack([-5332.0, 3505.0, 66.0]);
            assert_eq!([stored([0; 3], made), stored([0; 3], pack([12.0, -30.0, 5.0])), stored([-5332, 3505, 66], made)], [0; 3]);
            for way in [[0.0f32; 3], [0.024, -0.05, 0.0], [1.5, 0.2, -0.01], [-10.0, 12.0, 3.0], [0.0, 63.0, -63.0]] {
                for old in [[-5332, 3505, 66], [7, 0, 0], [0, -7, 0], [0, 0, 7]] {
                    assert_eq!(stored(old, pack(way)), pack(way), "{way:?} from {old:?}");
                }
            }
        }
    }
}

/// Which instructions touch the title's memory: x86's order must stay (`order_probe.rs`).
#[cfg(all(test, windows, target_arch = "arm64ec"))]
mod order_tests {
    use super::*;
    use crate::order_probe::Shared;

    #[test]
    fn the_count_goes_back_in_x86_s_order() {
        use std::sync::atomic::{AtomicU32, Ordering};
        let shared = Shared::new(1);
        // SAFETY: committed memory of ours.
        let count = unsafe { &*(shared.at as *const AtomicU32) };
        shared.assert_x86_order(3, || eased(count, true, || count.store(ASKED, Ordering::SeqCst)));
        assert_eq!(count.load(Ordering::Relaxed), 0);
    }
}
