//! A group of sound effects is cleared by a message to the mixer, and a byte
//! of the group says a clear is on its way. With two on their way the first to
//! arrive takes the byte back, and effects are put into a group that is about
//! to be cleared. The byte counts the clears now. A chain that the title finds
//! a clear on its way for is also left unfilled as a whole, and not tuned until
//! it is filled: the title marked it filled all the same, and tuned what it
//! had never put there. Adapted from earlier GPL-3.0-or-later projects (see
//! NOTICE).

use std::sync::atomic::{AtomicU8, Ordering};
#[cfg(windows)]
use std::sync::atomic::AtomicUsize;

#[cfg(any(windows, test))]
use super::asm::{Code, IF_NOT_ZERO, IF_ZERO, Label};
use super::Site;
#[cfg(windows)]
use super::Title;

/// The count of clears on their way, in a group.
const CLEARS: usize = 0x80D;
/// In a chain: filled, and holding effects from before.
const FILLED: usize = 0xD4;
const HOLDS: usize = 0xD5;
/// A chain's numbers, which the tuning is handed.
const NUMBERS: usize = 0x38;

/// `mov edx, 9; mov r8b, 1`: the setting of the byte, for a clear.
const ASKS: Site = Site { at: 0x83_FC6C, bytes: &[0xBA, 0x09, 0x00, 0x00, 0x00, 0x41, 0xB0, 0x01] };
/// The call that sets it.
const CLEAR: Site = Site { at: 0x83_FC7B, bytes: &[0xE8, 0x00, 0xBD, 0x83, 0xFF] };
const SET: usize = 0x7_B980;
/// In the setting, the byte's case: `mov [rcx+80Dh], r8b`, which the message
/// that the clear is done reaches with 0.
const STORE: Site = Site { at: 0x7_B99D, bytes: &[0x44, 0x88, 0x81, 0x0D, 0x08, 0x00, 0x00] };
/// `add rsp, 28h; pop rdi; pop rsi; ret`.
const STORED: Site = Site { at: 0x7_B9A4, bytes: &[0x48, 0x83, 0xC4, 0x28, 0x5F, 0x5E, 0xC3] };
/// The filling's two calls and the tuning's one behind the first.
const FILL_FIRST: Site = Site { at: 0x83_FB31, bytes: &[0xE8, 0x8A, 0x00, 0x00, 0x00] };
const TUNE_FIRST: Site = Site { at: 0x83_FB44, bytes: &[0xE8, 0xB7, 0x60, 0x8A, 0x04] };
const FILL_LATER: Site = Site { at: 0x50E_5BB6, bytes: &[0xE8, 0x05, 0xA0, 0x75, 0xFB] };
const FILL: usize = 0x83_FBC0;
const TUNE: usize = 0x50E_5C00;

const SITES: [&Site; 7] = [&ASKS, &CLEAR, &STORE, &STORED, &FILL_FIRST, &TUNE_FIRST, &FILL_LATER];

#[cfg(windows)]
static BASE: AtomicUsize = AtomicUsize::new(0);

/// # Safety
/// `group` is a group of the title's.
unsafe fn clears<'a>(group: usize) -> &'a AtomicU8 {
    // SAFETY: by contract.
    unsafe { AtomicU8::from_ptr((group + CLEARS) as *mut u8) }
}

/// In place of [`CLEAR`]: one more is on its way.
extern "system" fn asked(group: usize) {
    // SAFETY: the title's group, as its own call has it.
    let clears = unsafe { clears(group) };
    // 255 at once stay 255.
    let _ = clears.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |n| n.checked_add(1));
}

/// Whether the title is to fill `chain` from `group` now.
///
/// # Safety
/// Both are the title's.
unsafe fn fills(chain: usize, group: usize) -> bool {
    // SAFETY: by contract.
    chain == 0 || group == 0 || unsafe { *((chain + HOLDS) as *const u8) != 0 || clears(group).load(Ordering::Acquire) == 0 }
}

/// Whether the chain with its numbers at `numbers` has been filled.
///
/// # Safety
/// As [`fills`].
unsafe fn filled(numbers: usize) -> bool {
    // SAFETY: by contract.
    numbers < NUMBERS || unsafe { *((numbers - NUMBERS + FILLED) as *const u8) != 0 }
}

type Step = extern "system" fn(usize, usize, usize, usize);

/// # Safety
/// [`BASE`] is the image that was compared.
#[cfg(windows)]
unsafe fn titles(at: usize) -> Step {
    // SAFETY: by contract.
    unsafe { std::mem::transmute(BASE.load(Ordering::Acquire) + at) }
}

/// In place of the filling's calls.
#[cfg(windows)]
extern "system" fn fill(chain: usize, effects: usize, group: usize, values: usize) {
    // SAFETY: the title's own arguments, and its function.
    unsafe {
        if fills(chain, group) {
            titles(FILL)(chain, effects, group, values);
        }
    }
}

/// In place of the tuning's call behind the first filling.
#[cfg(windows)]
extern "system" fn tune(group: usize, values: usize, effects: usize, numbers: usize) {
    // SAFETY: as above.
    unsafe {
        if filled(numbers) {
            titles(TUNE)(group, values, effects, numbers);
        }
    }
}

/// In place of [`STORE`]: a 0 takes one off the count, never below none; any
/// other value is stored as the title does.
#[cfg(any(windows, test))]
fn store_stub(back: usize) -> Vec<u8> {
    let (set, again, done) = (Label(0), Label(1), Label(2));
    let mut code = Code::default();
    code.add(&[0x45, 0x84, 0xC0]).when(IF_NOT_ZERO, set); // test r8b, r8b
    code.add(&[0x8A, 0x81, 0x0D, 0x08, 0x00, 0x00]); // mov al, [rcx+80Dh]
    code.here(again).add(&[0x84, 0xC0]).when(IF_ZERO, done); // test al, al
    code.add(&[0x88, 0xC2, 0xFE, 0xCA]); // mov dl, al; dec dl
    code.add(&[0xF0, 0x0F, 0xB0, 0x91, 0x0D, 0x08, 0x00, 0x00]); // lock cmpxchg [rcx+80Dh], dl
    code.when(IF_NOT_ZERO, again);
    code.here(done).leave(back);
    code.here(set).add(STORE.bytes).leave(back);
    code.done()
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&SITES) }?;
    BASE.store(title.base, Ordering::Release);
    // SAFETY: whole instructions and direct calls, compared above; behind each
    // call the title loads anew every register a call may change before it
    // reads it, and the case's registers are not read behind the store.
    unsafe {
        title.together(|edits| {
            edits.jump(STORE.at, STORE.bytes.len(), &store_stub(title.base + STORED.at))?;
            edits.call(CLEAR.at, asked as *const () as usize)?;
            edits.call(FILL_FIRST.at, fill as *const () as usize)?;
            edits.call(FILL_LATER.at, fill as *const () as usize)?;
            edits.call(TUNE_FIRST.at, tune as *const () as usize)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_calls_are_of_the_functions_named() {
        let to = |site: &Site| {
            let by = i32::from_le_bytes(site.bytes[1..].try_into().unwrap());
            (site.at + 5).wrapping_add_signed(by as isize)
        };
        assert_eq!([&CLEAR, &FILL_FIRST, &TUNE_FIRST, &FILL_LATER].map(to), [SET, FILL, TUNE, FILL]);
        assert_eq!(STORE.at + STORE.bytes.len(), STORED.at);
    }

    #[test]
    fn each_clear_on_its_way_counts_and_holds_the_filling_back() {
        let group = [0u8; 0x810];
        let chain = [0u8; 0x100];
        let (g, c) = (group.as_ptr() as usize, chain.as_ptr() as usize);
        // SAFETY: a group and a chain of the shapes named.
        let (count, fill) = (|| unsafe { clears(g).load(Ordering::Relaxed) }, || unsafe { fills(c, g) });
        assert!(fill());
        asked(g);
        asked(g);
        assert_eq!((count(), fill()), (2, false));
        // SAFETY: as above.
        unsafe {
            clears(g).store(255, Ordering::Relaxed);
            asked(g);
            assert_eq!(count(), 255);
            assert!(fills(0, g) && fills(c, 0), "as the title does without one");
            assert!(!filled(c + NUMBERS));
            *((c + FILLED) as *mut u8) = 1;
            *((c + HOLDS) as *mut u8) = 1;
            assert!(filled(c + NUMBERS) && fills(c, g), "a chain that holds effects is the title's own matter");
        }
    }

    #[cfg(windows)]
    #[test]
    fn the_clears_are_counted_in_the_titles_code() {
        use crate::title_guards::testing::Image;
        let image = Image::new(&SITES);
        // sub rsp, 28h; add rsp, 28h; ret around each call, with its arguments
        // passed through.
        for site in [&CLEAR, &FILL_FIRST, &TUNE_FIRST, &FILL_LATER] {
            image.write(site.at - 4, &[0x48, 0x83, 0xEC, 0x28]);
            image.write(site.at + 5, &[0x48, 0x83, 0xC4, 0x28, 0xC3]);
        }
        // The setting, up to the byte's case: sub rsp, 28h after the pushes.
        image.write(STORE.at - 6, &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x28]);
        // The title's functions count what reaches them: the filling at its
        // fourth argument (inc dword [r9]; ret), the tuning at its first.
        image.write(FILL, &[0x41, 0xFF, 0x01, 0xC3]);
        // inc dword [rcx]; ret
        image.write(TUNE, &[0xFF, 0x01, 0xC3]);
        image.refuses_other_code(&SITES, place);
        // SAFETY: the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        let mut group = [0u8; 0x810];
        let g = group.as_mut_ptr() as usize;
        // SAFETY: the code written above, for these signatures.
        let (ask, store) = unsafe {
            (
                std::mem::transmute::<usize, extern "system" fn(usize)>(image.base + CLEAR.at - 4),
                std::mem::transmute::<usize, extern "system" fn(usize, usize, u32)>(image.base + STORE.at - 6),
            )
        };
        let count = || {
            // SAFETY: the group above.
            unsafe { clears(g).load(Ordering::Relaxed) }
        };
        ask(g);
        ask(g);
        store(g, 0, 0);
        assert_eq!(count(), 1, "the other is still on its way");
        store(g, 0, 0);
        store(g, 0, 0);
        assert_eq!(count(), 0, "and never below none");
        store(g, 0, 7);
        assert_eq!(count(), 7, "any other value as the title stores it");
        let mut chain = [0u8; 0x100];
        let mut filled_times = 0u32;
        let mut tuned_times = 0u32;
        // SAFETY: as above.
        let (fill_at, tune_at) = unsafe {
            (
                std::mem::transmute::<usize, extern "system" fn(usize, usize, usize, *mut u32)>(
                    image.base + FILL_FIRST.at - 4,
                ),
                std::mem::transmute::<usize, extern "system" fn(*mut u32, usize, usize, usize)>(
                    image.base + TUNE_FIRST.at - 4,
                ),
            )
        };
        let c = chain.as_mut_ptr() as usize;
        fill_at(c, 0, g, &mut filled_times);
        tune_at(&mut tuned_times, 0, 0, c + NUMBERS);
        assert_eq!((filled_times, tuned_times), (0, 0));
        // SAFETY: as above.
        unsafe { clears(g).store(0, Ordering::Relaxed) };
        fill_at(c, 0, g, &mut filled_times);
        // SAFETY: inside the chain.
        unsafe { *((c + FILLED) as *mut u8) = 1 };
        tune_at(&mut tuned_times, 0, 0, c + NUMBERS);
        assert_eq!((filled_times, tuned_times), (1, 1));
    }
}
