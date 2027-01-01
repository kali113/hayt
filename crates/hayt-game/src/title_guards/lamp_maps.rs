//! A frame has shadow maps for lamps in three sizes, one after another, and
//! gives a lamp the place "end of its size, less its number". The larger sizes
//! refuse a lamp too many; the smallest takes any, and its first past the last
//! gets the map of the first lamp of the middle size: one of the two has a
//! stranger's shadows. Such a small lamp takes the middle maps from their other
//! end now. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

#[cfg(windows)]
use std::sync::atomic::{AtomicUsize, Ordering};

use super::Site;
#[cfg(windows)]
use super::Title;

/// The two places that give a lamp its map, each calling for its number.
const GIVE: [Site; 2] = [
    Site { at: 0x151_99DD, bytes: &[0xE8, 0xFE, 0xB5, 0xAA, 0x03] },
    Site { at: 0x328_1864, bytes: &[0xE8, 0x77, 0x37, 0xD4, 0x01] },
];
/// The lamps of a size so far, the asking one included: `movzx eax, cl; lea
/// rdx, [COUNTS]; mov eax, [rdx+rax*4]; ret`.
const COUNT: Site =
    Site { at: 0x4FC_4FE0, bytes: &[0x0F, 0xB6, 0xC1, 0x48, 0x8D, 0x15, 0xB6, 0x6C, 0x4D, 0x03, 0x8B, 0x04, 0x82, 0xC3] };
/// The end of the smallest size's places: `movzx eax, word [MAPS+4]`.
const END: Site = Site { at: 0x328_1770, bytes: &[0x0F, 0xB7, 0x05, 0x85, 0x42, 0x22, 0x05] };
/// `[u16; 4]`, the maps of each size: none, small, middle, large.
const MAPS: usize = 0x84A_59F8;
const SMALL: u32 = 1;

/// The number to take from the end of its size for lamp `n` of `size`: its
/// own, but for a small lamp past the small maps. With more of those than
/// there are middle maps too, the title's own.
fn number(size: u32, n: u32, maps: [u16; 4]) -> u32 {
    let [_, small, middle, _] = maps.map(u32::from);
    if size != SMALL || n <= small || n > small + middle {
        return n;
    }
    // The end is `large + middle + small`, and the place wanted
    // `large + (n - small - 1)`.
    2 * small + middle + 1 - n
}

#[cfg(windows)]
static BASE: AtomicUsize = AtomicUsize::new(0);

/// In place of the two calls. The title reads the size from cl alone.
#[cfg(windows)]
extern "system" fn lamp(size: u32) -> u32 {
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: the title's function and table, compared before the calls were
    // aimed here.
    let (n, maps) = unsafe {
        let count: extern "system" fn(u32) -> u32 = std::mem::transmute(base + COUNT.at);
        (count(size), ((base + MAPS) as *const [u16; 4]).read_volatile())
    };
    number(size & 0xFF, n, maps)
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&GIVE[0], &GIVE[1], &COUNT, &END]) }?;
    title.address(MAPS, 8)?;
    BASE.store(title.base, Ordering::Release);
    // SAFETY: direct calls, compared above; behind each the title loads anew
    // every register a call may change before it reads it.
    unsafe { title.together(|edits| GIVE.iter().try_for_each(|site| edits.call(site.at, lamp as *const () as usize))) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As the title has them.
    const TITLES: [u16; 4] = [0, 8, 10, 2];

    #[test]
    fn the_sites_name_the_function_and_the_table() {
        for site in &GIVE {
            let by = i32::from_le_bytes(site.bytes[1..].try_into().unwrap());
            assert_eq!((site.at + 5).wrapping_add_signed(by as isize), COUNT.at);
        }
        let by = u32::from_le_bytes(END.bytes[3..].try_into().unwrap()) as usize;
        assert_eq!(END.at + END.bytes.len() + by, MAPS + 4);
    }

    #[test]
    fn each_lamp_of_a_frame_has_a_map_of_its_own() {
        let [_, small, middle, large] = TITLES.map(u32::from);
        // The places of a frame's lamps: the large maps first, then the
        // middle and the small ones.
        let places = |counts: [u32; 3], number: &dyn Fn(u32, u32) -> u32| {
            let ends = [large + middle + small, large + middle, large];
            let mut all = Vec::new();
            for (size, (count, end)) in (1u32..).zip(counts.into_iter().zip(ends)) {
                all.extend((1..=count).map(|n| end - number(size, n)));
            }
            all
        };
        let differ = |mut places: Vec<u32>| {
            places.sort_unstable();
            places.windows(2).all(|two| two[0] != two[1])
        };
        assert!(!differ(places([9, 1, 0], &|_, n| n)), "the title: two in one map");
        let ours = |size, n| number(size, n, TITLES);
        // Every frame: at most as many of the larger sizes as they have maps,
        // and as many small ones as find a map.
        for large_lamps in 0..=large {
            for middle_lamps in 0..=middle {
                for small_lamps in 0..=small + middle - middle_lamps {
                    let places = places([small_lamps, middle_lamps, large_lamps], &ours);
                    assert!(
                        places.iter().all(|&at| at < large + middle + small) && differ(places),
                        "{small_lamps} {middle_lamps} {large_lamps}"
                    );
                }
            }
        }
    }

    #[test]
    fn every_other_lamp_keeps_its_number() {
        for size in 0..4 {
            for n in 0..=64 {
                let moved = size == SMALL && (9..=18).contains(&n);
                assert_eq!(number(size, n, TITLES) != n, moved && n != 27 - n, "{size} {n}");
            }
        }
        assert_eq!([9, 10, 18].map(|n| 20 - number(SMALL, n, TITLES)), [2, 3, 11]);
        assert_eq!(number(SMALL, u32::MAX, TITLES), u32::MAX);
    }

    #[cfg(windows)]
    #[test]
    fn the_calls_answer_from_the_titles_count_and_table() {
        use crate::title_guards::testing::Image;
        let sites = [&GIVE[0], &GIVE[1], &COUNT, &END];
        let image = Image::new(&sites);
        // The count of size s is the word at COUNTS + 4s.
        let counts = COUNT.at + 10 + 0x034D_6CB6;
        for (size, count) in [0u32, 9, 4, 1].into_iter().enumerate() {
            image.write(counts + 4 * size, &count.to_le_bytes());
        }
        image.write(MAPS, &TITLES.map(u16::to_le_bytes).concat());
        // sub rsp, 28h; the call; add rsp, 28h; ret
        for site in &GIVE {
            image.write(site.at - 4, &[0x48, 0x83, 0xEC, 0x28]);
            image.write(site.at + 5, &[0x48, 0x83, 0xC4, 0x28, 0xC3]);
        }
        image.refuses_other_code(&sites, place);
        let ask = |site: &Site, size: u32| {
            // SAFETY: the code written above, for this signature.
            unsafe { std::mem::transmute::<usize, extern "system" fn(u32) -> u32>(image.base + site.at - 4)(size) }
        };
        assert_eq!(ask(&GIVE[0], 1), 9);
        // SAFETY: the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        for site in &GIVE {
            assert_eq!([0, 1, 2, 3].map(|size| ask(site, size)), [0, 18, 4, 1]);
        }
    }
}
