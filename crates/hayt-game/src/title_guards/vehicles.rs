//! A vehicle's list of extra positions, kept short enough for the title's
//! buffer: the crash on leaving a long pause.
//!
//! The title's update of a vehicle's detail measures the distance from each
//! camera to the vehicle and to every position of a list the vehicle keeps,
//! and writes the distances to an array of 256 floats on its stack without a
//! look at its end. Another function adds a position to that list in every
//! frame, without a limit and also if it is the same as before, and only the
//! update empties it. In the pause menu the frames go on and the update does
//! not: after some seconds the list has hundreds of entries, nearly all
//! equal, and the next update writes over its return address.
//!
//! The function that adds goes through a stub first. Once the list has
//! [`MOST`] entries it is thinned to the latest ones that differ, at most
//! one fewer, and then the title adds its own. The update is not touched.

use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(windows)]
use super::Title;
use super::{Site, to_say};

/// Before an entry is added: `mov rdx, [rsp+40h]; mov eax, [rbp+4CCh]; cmp
/// eax, [rbp+4C8h]; jne` to [`STORE`]. The title grows the list when it does
/// not jump.
const ADD: Site = Site {
    at: 0x314_BC8F,
    bytes: &[
        0x48, 0x8B, 0x54, 0x24, 0x40, 0x8B, 0x85, 0xCC, 0x04, 0x00, 0x00, 0x3B, 0x85, 0xC8, 0x04, 0x00, 0x00, 0x0F, 0x85,
        0xB1, 0x02, 0x00, 0x00,
    ],
};
/// Of those, the load of the count and its comparison, which the call of the
/// stub replaces. No branch goes to the second: the only one near goes to
/// the `mov rdx` before.
const COUNT_AND_COMPARE: std::ops::Range<usize> = 5..17;
/// Where the entry is written: `mov rdi, [rbp+4D0h]` and the count up by one,
/// and then 21 bytes to `rdi + count * 32`.
const STORE: Site = Site {
    at: 0x314_BF57,
    bytes: &[
        0x48, 0x8B, 0xBD, 0xD0, 0x04, 0x00, 0x00, 0x8D, 0x48, 0x01, 0x89, 0xC0, 0x89, 0x8D, 0xCC, 0x04, 0x00, 0x00,
    ],
};
const STORE_ENTRY: Site = Site {
    at: 0x314_BF71,
    bytes: &[
        0x48, 0xC1, 0xE0, 0x05, 0xC5, 0xF8, 0x29, 0x3C, 0x07, 0xC5, 0xFA, 0x11, 0x74, 0x07, 0x10, 0x88, 0x4C, 0x07, 0x14,
    ],
};
/// In the update, the head of its array on the stack: room for 100h.
const ARRAY: Site =
    Site { at: 0x3D4_3CE7, bytes: &[0x48, 0xC7, 0x84, 0x24, 0xB8, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00] };
/// In the update, its loads of the same list's count and entries.
const COUNT_READ: Site = Site { at: 0x3D4_3E00, bytes: &[0x44, 0x8B, 0xA6, 0xCC, 0x04, 0x00, 0x00] };
const ENTRIES_READ: Site = Site { at: 0x3D4_3E15, bytes: &[0x4C, 0x8B, 0xAE, 0xD0, 0x04, 0x00, 0x00] };
/// In the update, the only place that empties the list.
const EMPTIED: Site =
    Site { at: 0x3D4_4BD4, bytes: &[0xC7, 0x86, 0xCC, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00] };
const SITES: [&Site; 7] = [&ADD, &STORE, &STORE_ENTRY, &ARRAY, &COUNT_READ, &ENTRIES_READ, &EMPTIED];

/// The list in the vehicle: its count (u32), after its room, and the address
/// of its entries.
const COUNT: usize = 0x4CC;
const ENTRIES: usize = 0x4D0;

/// The floats that fit in the update's array.
const FLOATS: usize = 0x100;
/// The most floats for one position: one for the first camera and one for
/// each of the six others the title has room for.
const FLOATS_EACH: usize = 1 + 6;
/// The most entries the update can take, next to the vehicle's own position.
const MOST: usize = FLOATS / FLOATS_EACH - 1;
const _: () = assert!(MOST == 35 && (1 + MOST) * FLOATS_EACH <= FLOATS);

/// An entry: a position (16 bytes), a scale (4), a flag (1), and 11 bytes
/// that the title does not write.
type Entry = [u8; 32];
const WRITTEN: usize = 21;

/// Moves the latest entries that differ to the front, in their order, at
/// most `MOST - 1` of them, and says how many.
fn keep_latest(entries: &mut [Entry]) -> usize {
    let mut kept: [Entry; MOST - 1] = [[0; 32]; MOST - 1];
    let mut n = 0;
    for entry in entries.iter().rev() {
        if kept[..n].iter().all(|k| k[..WRITTEN] != entry[..WRITTEN]) {
            kept[n] = *entry;
            n += 1;
            if n == kept.len() {
                break;
            }
        }
    }
    kept[..n].reverse();
    entries[..n].copy_from_slice(&kept[..n]);
    n
}

/// Makes room in a full list before the title adds an entry, and answers its
/// count. The stub calls it.
///
/// # Safety
/// `vehicle` is what the title has in rbp at [`ADD`], whose list nothing
/// else uses now.
unsafe extern "system" fn make_room(vehicle: *mut u8) -> u32 {
    static THINNED: AtomicU64 = AtomicU64::new(0);
    // SAFETY: the title's own fields, which the code around the stub reads
    // and writes; the entries are as many as the count says.
    let after = unsafe {
        let count = vehicle.add(COUNT).cast::<u32>();
        let entries = vehicle.add(ENTRIES).cast::<*mut Entry>().read();
        let before = count.read();
        if (before as usize) < MOST || entries.is_null() {
            return before;
        }
        let after = keep_latest(std::slice::from_raw_parts_mut(entries, before as usize)) as u32;
        count.write(after);
        after
    };
    let thinned = THINNED.fetch_add(1, Ordering::Relaxed) + 1;
    if to_say(thinned) {
        tracing::info!("title guards: {thinned} full lists of a vehicle's positions thinned so far");
    }
    after
}

/// In place of `mov eax, [rbp+4CCh]; cmp eax, [rbp+4C8h]`: the same, after
/// [`make_room`] when the list is full. Of the registers a call may change
/// the title needs only rdx afterwards, which is kept, and the stack is
/// aligned at the site.
fn stub(make_room: usize) -> Vec<u8> {
    let (count, compare) = ADD.bytes[COUNT_AND_COMPARE].split_at(6);
    let mut stub = count.to_vec();
    stub.extend([0x83, 0xF8, MOST as u8, 0x72, 0]); // cmp eax, MOST; jb behind
    let from = stub.len();
    stub.extend([0x52, 0x48, 0x83, 0xEC, 0x20]); // push rdx; sub rsp, 20h
    stub.extend([0x48, 0x89, 0xE9, 0x48, 0xB8]); // mov rcx, rbp; mov rax, make_room
    stub.extend((make_room as u64).to_le_bytes());
    stub.extend([0xFF, 0xD0]); // call rax: the count in eax
    stub.extend([0x48, 0x83, 0xC4, 0x20, 0x5A]); // add rsp, 20h; pop rdx
    stub[from - 1] = (stub.len() - from) as u8;
    stub.extend(compare); // behind
    stub.push(0xC3); // ret
    stub
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&SITES) }?;
    let stub = stub(make_room as *const () as usize);
    let at = title.base + ADD.at + COUNT_AND_COMPARE.start;
    // SAFETY: two whole instructions, compared above, that no branch enters
    // but at the first; see `stub`.
    unsafe { hayt_loader::call_stub(at, &ADD.bytes[COUNT_AND_COMPARE], &stub) }.map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An entry at x = `id`, with `rest` in the bytes the title does not write.
    fn entry(id: u32, flag: u8, rest: u8) -> Entry {
        let mut entry = [rest; 32];
        for (n, value) in [id as f32, 2.5, 0.0, 1.0, 0.75].into_iter().enumerate() {
            entry[n * 4..n * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        entry[20] = flag;
        entry
    }

    fn id(entry: &Entry) -> u32 {
        f32::from_le_bytes(entry[..4].try_into().unwrap()) as u32
    }

    fn thinned(mut entries: Vec<Entry>) -> Vec<Entry> {
        let n = keep_latest(&mut entries);
        entries.truncate(n);
        entries
    }

    #[test]
    fn the_latest_entries_that_differ_are_kept_in_their_order() {
        // A pause: one position in every frame, whatever lies in the rest.
        let pause = thinned((0..986).map(|n| entry(69, 1, n as u8)).collect());
        assert_eq!(pause, [entry(69, 1, 985u32 as u8)]);
        let three = thinned((0..900).map(|n| entry(10 + n % 3, 0, 0)).collect());
        assert_eq!(three.iter().map(id).collect::<Vec<_>>(), [10, 11, 12]);
        // All different: the latest 34.
        let many = thinned((0..100).map(|n| entry(n, 0, 0)).collect());
        assert_eq!(many.iter().map(id).collect::<Vec<_>>(), (66..100).collect::<Vec<_>>());
        // The flag is part of an entry, and one that came again counts where
        // it came last.
        let mut mixed: Vec<Entry> = (0..34).map(|_| entry(1, 0, 0)).collect();
        mixed.extend([entry(1, 1, 0), entry(2, 0, 0), entry(1, 0, 0)]);
        assert_eq!(thinned(mixed), [entry(1, 1, 0), entry(2, 0, 0), entry(1, 0, 0)]);
    }

    #[test]
    fn the_stub_fits_and_does_what_the_title_does() {
        let code = stub(0x1122_3344_5566_7788);
        assert!(code.len() <= 48, "{}", code.len());
        let (count, compare) = ADD.bytes[COUNT_AND_COMPARE].split_at(6);
        assert_eq!(&code[..6], count);
        assert_eq!(code[6..10], [0x83, 0xF8, 35, 0x72]);
        // The jump over the call lands on the title's comparison, whose
        // flags the title's jne reads after the return.
        let behind = 11 + code[10] as usize;
        assert_eq!(&code[behind..behind + 6], compare);
        assert_eq!(code[behind + 6..], [0xC3]);
    }

    #[cfg(windows)]
    #[test]
    fn the_list_stays_within_the_updates_array() {
        use crate::title_guards::testing::Image;
        const RDX: usize = 0xDEAD_BEEF_CAFE_BABE;
        let image = Image::new(&SITES);
        // The title's own code of `ADD`, with 40h of stack for its load of
        // rdx: push rbp; sub rsp, 50h; mov rbp, rcx; mov [rsp+40h], rdx
        let before = [0x55, 0x48, 0x83, 0xEC, 0x50, 0x48, 0x89, 0xCD, 0x48, 0x89, 0x54, 0x24, 0x40];
        let start = ADD.at - before.len();
        image.write(start, &before);
        // Room or not, the answer is rdx: mov rax, rdx; add rsp, 50h; pop rbp; ret
        let leave = [0x48, 0x89, 0xD0, 0x48, 0x83, 0xC4, 0x50, 0x5D, 0xC3];
        image.write(ADD.at + ADD.bytes.len(), &leave);
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        image.write(STORE.at, &leave);
        // SAFETY: the code just written, for this signature.
        let add = unsafe {
            std::mem::transmute::<usize, extern "system" fn(*mut u8, usize) -> usize>(image.base + start)
        };
        let mut entries = vec![[0u8; 32]; 1_200];
        let mut vehicle = [0u64; ENTRIES / 8 + 1];
        vehicle[ENTRIES / 8] = entries.as_mut_ptr() as u64;
        let at = vehicle.as_mut_ptr().cast::<u8>();
        // SAFETY: the count inside the test's vehicle.
        let count = |set: Option<u32>| unsafe {
            let count = at.add(COUNT).cast::<u32>();
            if let Some(n) = set {
                count.write(n);
            }
            count.read()
        };
        for n in 0..200u32 {
            assert_eq!(add(at, RDX), RDX);
            let now = count(None);
            assert!((now as usize) < MOST, "{now} entries at {n}");
            // SAFETY: inside `entries`.
            unsafe { (vehicle[ENTRIES / 8] as *mut Entry).add(now as usize).write(entry(n, 0, 0)) };
            count(Some(now + 1));
        }
        assert_eq!(count(None) as usize, MOST);
        // SAFETY: as above.
        let last = unsafe { std::slice::from_raw_parts(vehicle[ENTRIES / 8] as *const Entry, MOST) };
        assert_eq!(last.iter().map(id).collect::<Vec<_>>(), (165..200).collect::<Vec<_>>());
        // A list that is too long already is cut at the next entry.
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(vehicle[ENTRIES / 8] as *mut Entry, 1_000) }.fill(entry(69, 1, 0));
        count(Some(1_000));
        assert_eq!((add(at, RDX), count(None)), (RDX, 1));
        Image::new(&SITES).refuses_other_code(&SITES, place);
    }
}
