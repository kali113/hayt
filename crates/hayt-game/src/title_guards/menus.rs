//! A page of the menus that moves to another screen forgets the animation it
//! had on the last one.
//!
//! What shows a page (called when one comes in and when one goes out) first
//! asks whether its last animation still plays, to stop it. It keeps that
//! animation as a number and the address of its screen's animations. If the
//! page is on another screen by now, the old one may be gone, and the
//! question ends the title with a read of its memory.
//!
//! Both calls go to [`show`] first. When the address kept is not the one of
//! the screen the page is on, both are set to what the title has for no
//! animation (a number of -1, an address of 0), and then the title's
//! function runs as it is.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

#[cfg(windows)]
use super::Title;
use super::{Site, to_say};

/// The function that shows a page: its entry, its read of the reference to
/// the animated widget with the call of [`WIDGET_OF`], and its read of the
/// last animation.
const SHOW: Site = Site {
    at: 0x2A2_ECF0,
    bytes: &[
        0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x38, 0x48, 0x89, 0xCB, 0x48, 0x89, 0xD1,
    ],
};
const SHOW_WIDGET: Site =
    Site { at: 0x2A2_ED0E, bytes: &[0x48, 0x8B, 0x8B, 0x08, 0x03, 0x00, 0x00, 0xE8, 0x26, 0xD3, 0xFF, 0xFF] };
const SHOW_LAST: Site = Site {
    at: 0x2A2_ED23,
    bytes: &[0x8B, 0x8B, 0xD8, 0x02, 0x00, 0x00, 0x48, 0x8B, 0x93, 0xE0, 0x02, 0x00, 0x00],
};
/// Its two calls: for the page that comes in, and for the one that goes out.
const ENTERS_CALL: [u8; 5] = [0xE8, 0x51, 0x03, 0x00, 0x00];
const LEAVES_CALL: [u8; 5] = [0xE8, 0xFD, 0x00, 0x00, 0x00];
const ENTERS: Site = Site { at: 0x2A2_E99A, bytes: &ENTERS_CALL };
const LEAVES: Site = Site { at: 0x2A2_EBEE, bytes: &LEAVES_CALL };
/// The widget a reference names, or 0.
const WIDGET_OF: Site = Site {
    at: 0x2A2_C040,
    bytes: &[0x48, 0x85, 0xC9, 0x74, 0x09, 0x48, 0x8B, 0x49, 0x08, 0xE9, 0x12, 0x53, 0xB6, 0xFD, 0x31, 0xC0, 0xC3],
};
/// The address of the animations of a widget's screen.
const ANIMATIONS_OF: Site = Site {
    at: 0x1A3_47F0,
    bytes: &[
        0x48, 0x83, 0xEC, 0x28, 0xE8, 0x77, 0x77, 0xD3, 0xFE, 0x48, 0x89, 0xC1, 0x48, 0x83, 0xC4, 0x28, 0xE9, 0x6B, 0x8C,
        0x8D, 0x03,
    ],
};
const SITES: [&Site; 7] = [&SHOW, &SHOW_WIDGET, &SHOW_LAST, &ENTERS, &LEAVES, &WIDGET_OF, &ANIMATIONS_OF];

/// In the object that shows pages: the last animation's number (u32), the
/// address of its screen's animations, and the reference to the widget that
/// is animated.
const NUMBER: usize = 0x2D8;
const ANIMATIONS: usize = 0x2E0;
const ANIMATED: usize = 0x308;

type Show = unsafe extern "system" fn(usize, usize, u32) -> usize;
type Lookup = unsafe extern "system" fn(usize) -> usize;

/// The image's base, set before the hook goes in.
static BASE: AtomicUsize = AtomicUsize::new(0);

/// In place of the title's function at its two calls.
///
/// # Safety
/// The arguments are the title's, and the image at [`BASE`] is the one the
/// sites were compared in.
unsafe extern "system" fn show(shows: usize, started: usize, name: u32) -> usize {
    static FORGOTTEN: AtomicU64 = AtomicU64::new(0);
    let base = BASE.load(Relaxed);
    // SAFETY: functions of the title, compared before the hook went in, with
    // their signatures; the fields are those the title's function reads
    // next, on this thread.
    unsafe {
        let widget_of = std::mem::transmute::<usize, Lookup>(base + WIDGET_OF.at);
        let animations_of = std::mem::transmute::<usize, Lookup>(base + ANIMATIONS_OF.at);
        let original = std::mem::transmute::<usize, Show>(base + SHOW.at);
        let animations = (shows + ANIMATIONS) as *mut usize;
        if animations.read() != 0 {
            let widget = widget_of(((shows + ANIMATED) as *const usize).read());
            if widget != 0 && animations.read() != animations_of(widget) {
                ((shows + NUMBER) as *mut u32).write(u32::MAX);
                animations.write(0);
                let forgotten = FORGOTTEN.fetch_add(1, Relaxed) + 1;
                if to_say(forgotten) {
                    tracing::info!("title guards: {forgotten} menu pages moved to another screen so far");
                }
            }
        }
        original(shows, started, name)
    }
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&SITES) }?;
    BASE.store(title.base, Relaxed);
    for (site, call) in [(&ENTERS, &ENTERS_CALL), (&LEAVES, &LEAVES_CALL)] {
        // SAFETY: a direct call of the title's function, compared above; the
        // hook takes and answers the same. Each works without the other.
        unsafe { hayt_loader::call_site(title.base + site.at, call, show as *const () as usize) }
            .map_err(|e| format!("title+{:#x}: {e}", site.at))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where the direct call or jump at `at` in `site` goes.
    fn goes_to(site: &Site, at: usize) -> usize {
        let by = i32::from_le_bytes(site.bytes[at + 1..at + 5].try_into().unwrap());
        (site.at + at + 5).wrapping_add_signed(by as isize)
    }

    #[test]
    fn the_calls_are_those_of_the_function() {
        assert_eq!((goes_to(&ENTERS, 0), goes_to(&LEAVES, 0)), (SHOW.at, SHOW.at));
        assert_eq!(goes_to(&SHOW_WIDGET, 7), WIDGET_OF.at);
        assert_eq!(SHOW_WIDGET.bytes[3..5], (ANIMATED as u16).to_le_bytes());
        assert_eq!(SHOW_LAST.bytes[2..4], (NUMBER as u16).to_le_bytes());
        assert_eq!(SHOW_LAST.bytes[9..11], (ANIMATIONS as u16).to_le_bytes());
    }

    /// The only test that sets [`BASE`].
    #[cfg(windows)]
    #[test]
    fn a_page_on_another_screen_forgets_its_last_animation() {
        use crate::title_guards::testing::Image;
        let image = Image::new(&[&ENTERS, &LEAVES, &WIDGET_OF, &ANIMATIONS_OF]);
        // Stand-ins: a reference's second word is the widget, a widget's
        // first word its screen, and a screen's animations lie 40h into it.
        image.write(goes_to(&WIDGET_OF, 9), &[0x48, 0x89, 0xC8, 0xC3]); // mov rax, rcx; ret
        image.write(goes_to(&ANIMATIONS_OF, 4), &[0x48, 0x8B, 0x01, 0xC3]); // mov rax, [rcx]; ret
        image.write(goes_to(&ANIMATIONS_OF, 16), &[0x48, 0x8D, 0x41, 0x40, 0xC3]); // lea rax, [rcx+40h]; ret
        for call in [&ENTERS, &LEAVES] {
            image.write(call.at - 4, &[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 28h
            image.write(call.at + 5, &[0x48, 0x83, 0xC4, 0x28, 0xC3]); // add rsp, 28h; ret
        }
        for site in [&SHOW, &SHOW_WIDGET, &SHOW_LAST] {
            image.write(site.at, site.bytes);
        }
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        // The title's function answers with the animations it finds kept:
        // mov rax, [rcx+2E0h]; ret
        image.write(SHOW.at, &[0x48, 0x8B, 0x81, 0xE0, 0x02, 0x00, 0x00, 0xC3]);

        let screens = [[0usize; 16]; 2];
        let animations = |n: usize| &raw const screens[n] as usize + 0x40;
        // The page is on the second screen.
        let widget = [&raw const screens[1] as usize];
        let reference = [0usize, widget.as_ptr() as usize];
        let ask = |call: &Site, number: u32, last: usize, reference: usize| {
            let mut shows = [0usize; ANIMATED / 8 + 1];
            shows[NUMBER / 8] = number as usize;
            shows[ANIMATIONS / 8] = last;
            shows[ANIMATED / 8] = reference;
            // SAFETY: the code round the call, for this signature.
            let found = unsafe {
                std::mem::transmute::<usize, Show>(image.base + call.at - 4)(shows.as_mut_ptr() as usize, 0, 7)
            };
            (found, shows[NUMBER / 8] as u32)
        };
        let (old, new) = (animations(0), animations(1));
        let named = reference.as_ptr() as usize;
        for call in [&ENTERS, &LEAVES] {
            assert_eq!(ask(call, 5, old, named), (0, u32::MAX), "the old screen");
            assert_eq!(ask(call, 5, new, named), (new, 5), "the same screen");
            assert_eq!(ask(call, u32::MAX, 0, named), (0, u32::MAX), "no animation yet");
            assert_eq!(ask(call, 5, old, 0), (old, 5), "no widget: the title leaves before it asks");
        }
        Image::new(&SITES).refuses_other_code(&SITES, place);
    }
}
