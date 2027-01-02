//! Room in the title's two lists of the records a frame gives back: records of
//! its GPU pools, and of its draws. Each has 40,000 places and nothing looks
//! whether one is left, so a frame that gives back more writes past the end.
//! Both move to a block of ours with 262,144 places each.
//!
//! Adapted from Tequila (GPL-3.0-or-later), after Rum and Coroq (see NOTICE).

#[cfg(windows)]
use super::Title;

const BUILT: usize = 40_000;
const ROOM: usize = 1 << 18;
/// A list is two frames' worth, each a count and its four-byte entries.
const fn frame_bytes(entries: usize) -> usize {
    8 + 4 * entries
}
const fn list_bytes(entries: usize) -> usize {
    2 * frame_bytes(entries)
}

const OPERATION: usize = 7;

/// An instruction that names a list: its offset and its first three bytes.
type Use = (usize, [u8; 3]);

struct List {
    first: usize,
    /// `lea`s of the list.
    addressed: [Use; 2],
    /// `imul`s by the bytes of one frame's worth.
    framed: [Use; 2],
}

const LISTS: [List; 2] = [
    List {
        first: 0x8F2_3D30,
        addressed: [(0xB_44B5, [0x4C, 0x8D, 0x0D]), (0x524_4DC6, [0x48, 0x8D, 0x3D])],
        framed: [(0xB_44D3, [0x4D, 0x69, 0xC0]), (0x524_4DE6, [0x48, 0x69, 0xC0])],
    },
    List {
        first: 0x8F7_1F50,
        addressed: [(0xB_4485, [0x4C, 0x8D, 0x05]), (0x524_4EA3, [0x48, 0x8D, 0x35])],
        framed: [(0xB_449A, [0x48, 0x69, 0xD2]), (0x524_4EBD, [0x48, 0x69, 0xC0])],
    },
];

struct Change {
    at: usize,
    old: [u8; OPERATION],
    new: [u8; OPERATION],
}

fn operation(head: [u8; 3], value: i32) -> [u8; OPERATION] {
    let mut code = [0; OPERATION];
    code[..3].copy_from_slice(&head);
    code[3..].copy_from_slice(&value.to_le_bytes());
    code
}

/// The instruction at offset `at` that names the place at offset `to`.
fn naming(at: usize, head: [u8; 3], to: i64) -> Option<[u8; OPERATION]> {
    i32::try_from(to - (at + OPERATION) as i64).ok().map(|displacement| operation(head, displacement))
}

/// All eight changes, for a block of ours at `block` bytes from the image's start.
fn changes(block: i64) -> Option<Vec<Change>> {
    let mut changes = Vec::new();
    for (k, list) in LISTS.iter().enumerate() {
        let home = block + (k * list_bytes(ROOM)) as i64;
        for (at, head) in list.addressed {
            changes.push(Change { at, old: naming(at, head, list.first as i64)?, new: naming(at, head, home)? });
        }
        for (at, head) in list.framed {
            let of = |entries| operation(head, frame_bytes(entries) as i32);
            changes.push(Change { at, old: of(BUILT), new: of(ROOM) });
        }
    }
    Some(changes)
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    let first = title.address(LISTS[0].first, LISTS.len() * list_bytes(BUILT))?;
    let block = hayt_loader::near_data(first, LISTS.len() * list_bytes(ROOM)).map_err(|e| e.to_string())?;
    let changes = changes(block as i64 - title.base as i64).ok_or("the block of ours is out of reach")?;
    for change in &changes {
        let at = title.address(change.at, OPERATION)?;
        // SAFETY: inside the mapped image, by the check above.
        if unsafe { std::slice::from_raw_parts(at as *const u8, OPERATION) } != change.old {
            return Err(format!("title+{:#x} is not the code this was written for", change.at));
        }
    }
    // SAFETY: by contract; whole instructions, each compared above, which are
    // only right together.
    unsafe { title.together(|edits| changes.iter().try_for_each(|c| edits.patch(c.at, &c.new))) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_changes_name_the_old_lists_and_the_new_block() {
        assert_eq!(LISTS[1].first - LISTS[0].first, list_bytes(BUILT) + 0x10);
        let all = changes(0x0A00_0000).unwrap();
        assert_eq!(all.len(), 8);
        let named = |at: usize, code: &[u8; OPERATION]| {
            (at + OPERATION) as i64 + i64::from(i32::from_le_bytes(code[3..].try_into().unwrap()))
        };
        for (k, list) in LISTS.iter().enumerate() {
            for c in &all[k * 4..k * 4 + 2] {
                assert_eq!(named(c.at, &c.old), list.first as i64);
                assert_eq!(named(c.at, &c.new), 0x0A00_0000 + (k * list_bytes(ROOM)) as i64);
            }
            for c in &all[k * 4 + 2..k * 4 + 4] {
                assert_eq!(c.old[3..], 160_008u32.to_le_bytes());
                assert_eq!(c.new[3..], 1_048_584u32.to_le_bytes());
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn goes_only_into_the_code_it_was_written_for() {
        use crate::title_guards::testing::Image;
        let image = Image::new(&[]);
        for c in changes(0).unwrap() {
            image.write(c.at, &[0x90; OPERATION]);
        }
        // SAFETY: the test's own image, of which nothing runs.
        assert!(unsafe { place(image.title()) }.is_err(), "other code is there");
        for c in changes(0).unwrap() {
            image.write(c.at, &c.old);
        }
        // SAFETY: as above.
        unsafe { place(image.title()) }.unwrap();
    }
}
