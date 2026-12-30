//! More room for the world's objects that are there in full, and for things
//! the title has by name.
//!
//! What stands far away in the world is a short entry only. Coming nearer it
//! is made in full, in a pool of 1,500 the title makes once at the start.
//! Nobody asks whether a place is free: with none left the title stops
//! itself. A second pool ends the same way: 40,000 entries of 16 bytes, one
//! for each thing something names. The first has 3,000 places now and the
//! second 60,000 (0.3 MiB more; its places have 16 bits, and the table
//! beside it is made after the pool's own number).

use std::sync::atomic::{AtomicUsize, Ordering};

use super::Site;
#[cfg(windows)]
use super::Title;

/// The function that knows the sizes of all the title's pools.
const SIZES: usize = 0x50C_EF40;
/// Its calls for the two pools.
const OBJECTS_CALL: [u8; 5] = [0xE8, 0x5B, 0xDE, 0x51, 0xFF];
const OBJECTS: Site = Site { at: 0x5BB_10E0, bytes: &OBJECTS_CALL };
const NAMES_CALL: [u8; 5] = [0xE8, 0x1B, 0xDF, 0x30, 0xFF];
const NAMES: Site = Site { at: 0x5DC_1020, bytes: &NAMES_CALL };

type Sizes = extern "system" fn(usize, u32, u32, u32) -> u32;
static SIZES_AT: AtomicUsize = AtomicUsize::new(0);

/// The title's own answer, or `more` where that is `usual`: another number
/// comes from a layout this was not written for.
fn larger(its: u32, usual: u32, more: u32) -> u32 {
    if its == usual { more } else { its }
}

fn answer(what: &str, arguments: (usize, u32, u32, u32), usual: u32, more: u32) -> u32 {
    // SAFETY: stored before the calls were changed: the title's function,
    // with its own arguments.
    let sizes: Sizes = unsafe { std::mem::transmute(SIZES_AT.load(Ordering::Acquire)) };
    let its = sizes(arguments.0, arguments.1, arguments.2, arguments.3);
    let ours = larger(its, usual, more);
    tracing::info!("title guards: room for {ours} {what}, the title's own number is {its}");
    ours
}

extern "system" fn objects(table: usize, buckets: u32, pool: u32, usual: u32) -> u32 {
    answer("objects in full", (table, buckets, pool, usual), 1_500, 3_000)
}

extern "system" fn names(table: usize, buckets: u32, pool: u32, usual: u32) -> u32 {
    answer("things by name", (table, buckets, pool, usual), 40_000, 60_000)
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&OBJECTS, &NAMES]) }?;
    SIZES_AT.store(title.address(SIZES, 1)?, Ordering::Release);
    let hooks = [(OBJECTS, &OBJECTS_CALL, objects as Sizes), (NAMES, &NAMES_CALL, names as Sizes)];
    for (site, call, hook) in hooks {
        // SAFETY: a direct call, compared above; the hook has the signature
        // of the function called there. Each works without the other.
        unsafe { hayt_loader::call_site(title.base + site.at, call, hook as *const () as usize) }
            .map_err(|e| format!("title+{:#x}: {e}", site.at))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_calls_are_of_the_function_that_knows_the_sizes() {
        for site in [OBJECTS, NAMES] {
            let by = i32::from_le_bytes(site.bytes[1..].try_into().unwrap());
            assert_eq!((site.bytes[0], (site.at + 5).wrapping_add_signed(by as isize)), (0xE8, SIZES));
        }
    }

    #[test]
    fn only_the_number_this_was_written_for_grows() {
        assert_eq!([larger(1_500, 1_500, 3_000), larger(1_499, 1_500, 3_000), larger(6_000, 1_500, 3_000)], [3_000, 1_499, 6_000]);
    }

    #[cfg(windows)]
    #[test]
    fn each_pool_gets_its_room_and_the_title_its_arguments() {
        use crate::title_guards::testing::Image;
        /// The stand-in answers with the number it is given last.
        extern "system" fn sizes(table: usize, buckets: u32, pool: u32, usual: u32) -> u32 {
            assert_eq!((table, buckets, pool), (0x1234, 7, 9));
            usual
        }
        let image = Image::new(&[&OBJECTS, &NAMES]);
        let mut jump = vec![0x48, 0xB8]; // mov rax, sizes; jmp rax
        jump.extend((sizes as *const () as u64).to_le_bytes());
        jump.extend([0xFF, 0xE0]);
        image.write(SIZES, &jump);
        for site in [OBJECTS, NAMES] {
            image.write(site.at - 4, &[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 28h
            image.write(site.at + 5, &[0x48, 0x83, 0xC4, 0x28, 0xC3]); // add rsp, 28h; ret
        }
        let ask = |site: Site, usual| {
            // SAFETY: the code round the call, for this signature.
            let ask = unsafe { std::mem::transmute::<usize, Sizes>(image.base + site.at - 4) };
            ask(0x1234, 7, 9, usual)
        };
        assert_eq!((ask(OBJECTS, 1_500), ask(NAMES, 40_000)), (1_500, 40_000));
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        assert_eq!((ask(OBJECTS, 1_500), ask(NAMES, 40_000)), (3_000, 60_000));
        assert_eq!((ask(OBJECTS, 40_000), ask(NAMES, 1_500)), (40_000, 1_500));
        Image::new(&[&OBJECTS, &NAMES]).refuses_other_code(&[&OBJECTS, &NAMES], place);
    }
}
