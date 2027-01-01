//! A table of the title's that answers what kind an id is, or how large, is
//! the last of three asked, and its answer is read untested: with the id in
//! none, the title faults. An entry of "no kind" and "no size" answers then,
//! except while the title registers a pack of its own, where null stays. Adapted
//! from earlier GPL-3.0-or-later projects (see NOTICE).

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

#[cfg(windows)]
use super::Title;
use super::{Site, to_say};

/// `call` the third table; `mov al, [rax+0Eh]`.
const KIND: Site = Site { at: 0x56_EDA6, bytes: &[0xE8, 0x75, 0xE4, 0x35, 0x02, 0x8A, 0x40, 0x0E] };
/// `call` the third table; `cmp byte [rax+0Fh], 0`, which answers no size.
const SIZE: Site = Site { at: 0x28C_DEB8, bytes: &[0xE8, 0x63, 0xF3, 0xFF, 0xFF, 0x80, 0x78, 0x0F, 0x00] };
/// `call` the registration of a pack's type.
const REGISTER: Site = Site { at: 0x1DE_EAEA, bytes: &[0xE8, 0x31, 0xF7, 0x79, 0x00] };
/// The third table's lookup: `mov r8d, edx`.
const LOOK_UP: Site = Site { at: 0x28C_D220, bytes: &[0x41, 0x89, 0xD0] };
const REGISTRATION: usize = 0x258_E220;

/// Kind 0FFh is the title's own "no kind"; size 0 its "none".
static NONE: [u8; 16] = {
    let mut entry = [0; 16];
    entry[0x0E] = 0xFF;
    entry
};
static BASE: AtomicUsize = AtomicUsize::new(0);
thread_local! {
    static REGISTERING: Cell<bool> = const { Cell::new(false) };
}

/// The title's function at `at`, of two arguments.
///
/// # Safety
/// [`BASE`] is the image that was compared.
unsafe fn titles(at: usize) -> extern "system" fn(usize, u32) -> usize {
    // SAFETY: by contract.
    unsafe { std::mem::transmute(BASE.load(Ordering::Acquire) + at) }
}

/// In place of the two calls of the third table.
extern "system" fn look_up(list: usize, id: u32) -> usize {
    // SAFETY: a hook is placed only after [`BASE`] is set.
    let found = unsafe { titles(LOOK_UP.at) }(list, id);
    if found != 0 || REGISTERING.get() {
        return found;
    }
    static MISSING: AtomicU64 = AtomicU64::new(0);
    let missing = MISSING.fetch_add(1, Ordering::Relaxed) + 1;
    if to_say(missing) {
        tracing::warn!("title guards: an id of no table was asked for {missing} times so far");
    }
    NONE.as_ptr() as usize
}

/// In place of the call that registers a pack's type.
extern "system" fn register(handle: usize, id: u32) -> usize {
    let before = REGISTERING.replace(true);
    // SAFETY: as in [`look_up`].
    let answer = unsafe { titles(REGISTRATION) }(handle, id);
    REGISTERING.set(before);
    answer
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&KIND, &SIZE, &REGISTER, &LOOK_UP]) }?;
    BASE.store(title.base, Ordering::Release);
    // SAFETY: three direct calls, compared above; each hook takes what its
    // callee takes and answers as it does.
    unsafe {
        title.together(|edits| {
            edits.call(REGISTER.at, register as *const () as usize)?;
            edits.call(KIND.at, look_up as *const () as usize)?;
            edits.call(SIZE.at, look_up as *const () as usize)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_calls_are_of_the_functions_named() {
        let to = |site: &Site| {
            let by = i32::from_le_bytes(site.bytes[1..5].try_into().unwrap());
            (site.at + 5).wrapping_add_signed(by as isize)
        };
        assert_eq!((to(&KIND), to(&SIZE), to(&REGISTER)), (LOOK_UP.at, LOOK_UP.at, REGISTRATION));
        assert_eq!((NONE[0x0E], NONE[0x0F]), (0xFF, 0));
    }

    #[cfg(windows)]
    #[test]
    fn an_id_of_no_table_is_of_no_kind() {
        use crate::title_guards::testing::Image;
        let sites = [&KIND, &SIZE, &REGISTER, &LOOK_UP];
        let image = Image::new(&sites);
        // The lookup answers its first argument: mov r8d, edx; mov rax, rcx; ret
        image.write(LOOK_UP.at + 3, &[0x48, 0x89, 0xC8, 0xC3]);
        let enter = [0x48, 0x83, 0xEC, 0x28]; // sub rsp, 28h
        image.write(KIND.at - 4, &enter);
        // movzx eax, al; add rsp, 28h; ret
        image.write(KIND.at + KIND.bytes.len(), &[0x0F, 0xB6, 0xC0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
        image.write(SIZE.at - 4, &enter);
        // setne al; movzx eax, al; add rsp, 28h; ret
        image.write(SIZE.at + SIZE.bytes.len(), &[0x0F, 0x95, 0xC0, 0x0F, 0xB6, 0xC0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
        image.write(REGISTER.at - 4, &enter);
        image.write(REGISTER.at + REGISTER.bytes.len(), &[0x48, 0x83, 0xC4, 0x28, 0xC3]);
        // The registration asks for the id: it answers what the lookup
        // gives there.
        extern "system" fn asks(_: usize, id: u32) -> usize {
            look_up(0, id)
        }
        let mut jump = vec![0x48, 0xB8];
        jump.extend((asks as *const () as u64).to_le_bytes());
        jump.extend([0xFF, 0xE0]); // jmp rax
        image.write(REGISTRATION, &jump);
        image.refuses_other_code(&sites, place);
        let run = |at: usize, entry: *const u8| {
            // SAFETY: the code written above, for this signature.
            unsafe {
                std::mem::transmute::<usize, extern "system" fn(*const u8, u32) -> usize>(image.base + at - 4)(entry, 7)
            }
        };
        let entry = {
            let mut entry = [0u8; 16];
            (entry[0x0E], entry[0x0F]) = (3, 1);
            entry
        };
        assert_eq!((run(KIND.at, entry.as_ptr()), run(SIZE.at, entry.as_ptr()) & 0xFF), (3, 1));
        // SAFETY: the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        assert_eq!((run(KIND.at, entry.as_ptr()), run(SIZE.at, entry.as_ptr()) & 0xFF), (3, 1));
        // The title's own code reads null + 0Eh and null + 0Fh here.
        assert_eq!((run(KIND.at, std::ptr::null()), run(SIZE.at, std::ptr::null()) & 0xFF), (0xFF, 0));
        assert_eq!(run(REGISTER.at, std::ptr::null()), 0, "null stays while a pack registers");
        assert!(!REGISTERING.get());
        assert_eq!(look_up(0, 7), NONE.as_ptr() as usize);
    }
}
