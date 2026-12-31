//! At the end of a session, as when another save is loaded, the title
//! collects what its scripts let go of, once, and then tears down the pools
//! the scripts' objects lived in; it ends if one of them is not empty. Two
//! things can still hold objects then: answers to the scripts that wait to
//! be delivered, and objects that are let go of only by the last words of
//! others.
//!
//! The waiting answers are delivered first now, by the title's own function
//! for that, and the collection runs again as long as it says that it still
//! had last words to run.

use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(windows)]
use super::Title;
use super::{Print, Site, print};

/// The one call of [`COLLECT`], behind the end of the scripts' threads.
const CALL: Site = Site { at: 0x29D_FB69, bytes: &[0xE8, 0xB2, 0x70, 0x66, 0x01] };
/// Collects, and answers in al how many last words it ran.
const COLLECT: usize = 0x404_6C20;
/// Delivers every waiting answer.
const DELIVER: usize = 0x67_1F60;
const AROUND: [Print; 3] = [
    print(0x29D_FB5A, 35, 0x0BD4_F73B_8103_0DB3),
    print(COLLECT, 31, 0x3BB2_9183_20F1_BFC4),
    print(DELIVER, 32, 0xCBF2_2C50_8902_EA08),
];

/// More rounds than any chain of objects needs; the title's own runs had one.
const MOST: u32 = 64;

/// Collects until nothing is left to do: the last answer, and the rounds.
fn collect(mut once: impl FnMut() -> u8) -> (u8, u32) {
    let mut rounds = 1;
    let mut left = once();
    while left != 0 && rounds < MOST {
        left = once();
        rounds += 1;
    }
    (left, rounds)
}

static BASE: AtomicUsize = AtomicUsize::new(0);

/// In place of [`COLLECT`] at [`CALL`].
extern "system" fn deliver_and_collect() -> u8 {
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: the title's functions, compared before the hook was placed,
    // on the thread that ends the session.
    let (deliver, once) = unsafe {
        (
            std::mem::transmute::<usize, extern "system" fn()>(base + DELIVER),
            std::mem::transmute::<usize, extern "system" fn() -> u8>(base + COLLECT),
        )
    };
    deliver();
    let (left, rounds) = collect(|| once());
    if left != 0 {
        tracing::warn!("title guards: the scripts still let go of objects after {rounds} rounds");
    } else if rounds > 1 {
        tracing::info!("title guards: the scripts' objects were gone after {rounds} rounds");
    }
    left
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
    unsafe { title.compare(&[&CALL]) }?;
    BASE.store(title.base, Ordering::Release);
    // SAFETY: a direct call, compared; the hook takes and answers the same.
    unsafe { title.together(|edits| edits.call(CALL.at, deliver_and_collect as *const () as usize)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_collects_until_nothing_is_left_and_not_for_ever() {
        let rounds_for = |mut last_words: Vec<u8>| collect(|| last_words.pop().unwrap_or(0));
        assert_eq!(rounds_for(vec![]), (0, 1), "nothing left: once, as the title does");
        assert_eq!(rounds_for(vec![1, 2, 3]), (0, 4));
        assert_eq!(collect(|| 1), (1, MOST));
    }

    #[test]
    fn the_call_is_of_the_function_that_collects() {
        let by = i32::from_le_bytes(CALL.bytes[1..].try_into().unwrap());
        assert_eq!((CALL.at + 5).wrapping_add_signed(by as isize), COLLECT);
    }

    #[cfg(windows)]
    #[test]
    fn answers_are_delivered_before_the_collection() {
        use crate::title_guards::testing::Image;
        static SEEN: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());
        extern "system" fn deliver() {
            SEEN.lock().unwrap().push(b'd');
        }
        extern "system" fn once() -> u8 {
            let mut seen = SEEN.lock().unwrap();
            seen.push(b'c');
            u8::from(seen.len() < 4)
        }
        let image = Image::new(&[&CALL]);
        for (at, hook) in [(DELIVER, deliver as *const () as usize), (COLLECT, once as *const () as usize)] {
            // mov rax, hook; jmp rax
            image.write(at, &[&[0x48, 0xB8], &(hook as u64).to_le_bytes()[..], &[0xFF, 0xE0]].concat());
        }
        image.write(CALL.at - 4, &[0x48, 0x83, 0xEC, 0x28]);
        image.write(CALL.at + 5, &[0x48, 0x83, 0xC4, 0x28, 0xC3]);
        image.refuses_other_code(&[&CALL], change_code);
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { change_code(image.title()) }.unwrap();
        // SAFETY: the code just written, for this signature.
        let end = unsafe { std::mem::transmute::<usize, extern "system" fn() -> u8>(image.base + CALL.at - 4) };
        assert_eq!(end(), 0);
        assert_eq!(*SEEN.lock().unwrap(), b"dccc");
    }
}
