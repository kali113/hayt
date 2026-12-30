//! Contains parts of HybridMac by bobaknabe, https://github.com/TheHandsomeShr3k/HybridMac
//! (changed for Hayt).
//!
//! mac: what is far away and in haze comes from the whole picture, not from one of half the size (always on).
//!
//! One program of the title lays the light of the air over the picture. The more air there is before a pixel, the more of
//! that pixel it takes from a picture of half the size. On the console half of the picture is up to [`FULL`]. Here the
//! picture is often rendered at that size or a smaller one: from 1280x720 half of it is 640x360, far less than the title's
//! makers saw. So where half the picture is smaller than [`FULL`], the program finds a copy of the whole one in its place.
//! The haze itself and the wobble of hot air stay the title's. The title's picture of half the size is filtered and the
//! whole one is not, so a little air softens nothing behind it any more.
//!
//! The program has a second picture of half the size, without any filter ([`HALVES`]). That one stays: the program also
//! reads it pixel by pixel, lays the same air over it and writes a picture of half the size for the passes behind it. With
//! the whole picture in its place they would get its upper left quarter.
//!
//! No program is changed for it, and nothing is translated again. Around that one dispatch the GPU itself does this, in
//! this order, with a barrier between the steps:
//!
//! 1. the picture is copied as it is right then, and the entry of the program's table that names the filtered picture of
//!    half the size is kept;
//! 2. that entry names the copy;
//! 3. the program runs;
//! 4. the entry is what it was.
//!
//! So nothing else that reads that entry finds the copy, and the copy is never older than the dispatch that reads it.
//! Whatever does not fit (another format, sizes that are not a half, no memory) is left as the title does it, and the log
//! says why, once. After an error of the graphics chip it stays off: a submission that was cut short may have ended between
//! 2 and 4, so the entry is made again, and once more when the lists that were on their way then are through ([`Lent`]).
//! Until then the copy stays.
//!
//! Every Apple GPU family. It costs one copy of the picture and memory for it (7 MB at 1280x720). Its authors looked at it
//! on one chip (M5 Pro); not measured here.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

#[cfg(windows)]
mod card;
#[cfg(windows)]
pub(crate) use card::{Back, whole};

/// The programs, with hot air in the picture and without, by [`crate::mac_switches::program_mark`] of their hash.
const PROGRAMS: [u32; 2] = [0x32A9_983E, 0x9110_FF2A];

/// Whether one of a pipeline's programs, by the first 16 digits of their hashes, lays the air over the picture.
pub(crate) fn lays<'a>(hashes: impl IntoIterator<Item = &'a str>) -> bool {
    hashes.into_iter().any(|h| h.get(..16).is_some_and(|h| PROGRAMS.contains(&crate::mac_switches::program_mark(h))))
}

/// The largest picture of half the size the title makes on the console.
const FULL: [u32; 2] = [1280, 720];

/// Where the program's table is (its root parameter), and at which dwords it names the picture it changes and the two of half the size: the
/// filtered one, which the copy stands in for, and the one that stays.
pub(crate) const TABLE: usize = 1;
pub(crate) const PICTURE: u32 = 96;
pub(crate) const HALVES: [u32; 2] = [24, 48];

/// What a view of the program's table shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shown {
    pub(crate) format: u64,
    pub(crate) size: [u32; 2],
    /// One plain 2D picture, seen from its first level on.
    pub(crate) plain: bool,
    /// Its format is one that a program reads as colours as it is.
    pub(crate) colours: bool,
}

/// Which picture a copy is for: its format and size.
type Of = (u64, [u32; 2]);

/// What to do for a picture and its halves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fit {
    /// The halves are smaller than the console's: the program gets the whole picture.
    Whole,
    /// They are not.
    Large,
    /// Something is not as expected.
    Not(&'static str),
}

fn fit(picture: Shown, halves: [Shown; 2]) -> Fit {
    if !picture.plain || halves.iter().any(|h| !h.plain) {
        return Fit::Not("one of its pictures is not a plain one");
    }
    let [w, h] = picture.size;
    // (Of an odd size the title may round either way.)
    let half = |of: u32, whole: u32| of == whole / 2 || of == whole.div_ceil(2);
    if w < 2 || h < 2 || halves.iter().any(|p| !half(p.size[0], w) || !half(p.size[1], h)) {
        return Fit::Not("its smaller pictures are not half the size of the picture");
    }
    if halves.iter().any(|p| u64::from(p.size[0]) * u64::from(p.size[1]) >= u64::from(FULL[0]) * u64::from(FULL[1])) {
        return Fit::Large;
    }
    if !picture.colours {
        return Fit::Not("the picture is in another format");
    }
    Fit::Whole
}

/// Bytes of an entry of the title's tables that say which texture it names; an entry begins with them.
const NAME: u64 = 8;
/// In the memory of ours that begins with the copy's own name: the names kept meanwhile, one for each of the last dispatches.
const KEPT_AT: u64 = 64;
const PLACES: usize = 256;
/// Bytes of that memory.
const MEMORY: usize = 1 << 16;

/// Where a name is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Place {
    /// In the title's table: the byte in its heap.
    Table(u64),
    /// In our memory: the byte in it.
    Ours(u64),
}

/// What the GPU does around the program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    /// What comes next waits for all before it, and sees it.
    Barrier,
    /// The picture goes into the copy.
    Picture,
    /// A name goes from one place to another.
    Name(Place, Place),
}

/// Of the filtered picture of dispatch `turn`, whose entry is `slot` of a heap that has its textures' entries, `entry` bytes
/// each, from byte `from` on: where its name is in the title's table, and where it is kept.
fn names(slot: u32, (from, entry): (u64, u64), turn: usize) -> (Place, Place) {
    (Place::Table(from + u64::from(slot) * entry), Place::Ours(KEPT_AT + (turn % PLACES) as u64 * NAME))
}

/// Steps 1 and 2.
fn ahead((there, kept): (Place, Place)) -> [Step; 6] {
    use Step::{Barrier, Name, Picture};
    [Barrier, Picture, Name(there, kept), Barrier, Name(Place::Ours(0), there), Barrier]
}

/// Step 4.
fn behind((there, kept): (Place, Place)) -> [Step; 3] {
    [Step::Barrier, Step::Name(kept, there), Step::Barrier]
}

/// Slots remembered in [`Lent::last`], and asks after which no list that was on its way at an error still is: more than such lists have.
const REMEMBERED: usize = 64;

/// Entries of the title's tables that the GPU changes for one program and then puts back, and what an error means for them.
struct Lent {
    /// Errors of the graphics chip when the first one was lent.
    errors: Option<u64>,
    /// Where the last ones are: heap (its address) and slot.
    last: VecDeque<(usize, u32)>,
    /// None is lent since an error, and how many asks came since.
    stopped: Option<u64>,
}

impl Lent {
    const fn new() -> Self {
        Lent { errors: None, last: VecDeque::new(), stopped: None }
    }

    /// After the first error of the graphics chip since the first one was lent: the slots whose entries have to be made again, at once
    /// (`true`), and the same ones when the lists that were on their way are through (`false`).
    fn stop(&mut self, errors: u64) -> Option<(bool, Vec<(usize, u32)>)> {
        let first = *self.errors.get_or_insert(errors);
        self.stopped = match self.stopped {
            None if first == errors => return None,
            None => Some(0),
            Some(asks) => Some(asks + 1),
        };
        let at_once = match self.stopped {
            Some(0) => true,
            Some(asks) if asks == REMEMBERED as u64 => false,
            _ => return None,
        };
        Some((at_once, self.last.iter().copied().collect()))
    }

    /// Whether no more is lent.
    fn stopped(&self) -> bool {
        self.stopped.is_some()
    }

    fn remember(&mut self, heap: usize, slot: u32) {
        self.last.retain(|&s| s != (heap, slot));
        self.last.push_back((heap, slot));
        while self.last.len() > REMEMBERED {
            self.last.pop_front();
        }
    }
}

/// A copy that is there: which picture it is for, and the ask it was last used at.
struct Kept<W> {
    of: Of,
    whole: Arc<W>,
    used: u64,
}

/// The copies that are there, and the pictures none could be made for.
struct State<W> {
    copies: Vec<Kept<W>>,
    failed: Vec<Of>,
    /// How often a program has asked.
    asked: u64,
    /// The pictures the log has named.
    told: Vec<Of>,
    /// The entries that named a copy.
    lent: Lent,
}

/// So many copies at a time. A frame may hold more than one picture with air in it, each of its own size, and all come again with the next.
const COPIES: usize = 3;
/// One that so many asks have not used goes. There is an ask or so for each frame.
const UNUSED: u64 = 600;
/// Pictures the log names, and pictures without a copy that are remembered.
const TOLD: usize = 8;

impl<W> State<W> {
    const fn new() -> Self {
        State { copies: Vec::new(), failed: Vec::new(), asked: 0, told: Vec::new(), lent: Lent::new() }
    }

    /// The copy for a program that finds `picture` and `halves` in its table; none: it runs as the title has it.
    fn whole(&mut self, picture: Shown, halves: [Shown; 2], make: impl FnOnce(Of) -> Option<W>) -> Option<Arc<W>> {
        self.asked += 1;
        let (now, of) = (self.asked, (picture.format, picture.size));
        // (One that goes is released once no list names it.)
        self.copies.retain(|c| now - c.used <= UNUSED);
        match fit(picture, halves) {
            Fit::Whole => {}
            Fit::Large => return None,
            Fit::Not(why) => {
                said(why, picture, halves);
                return None;
            }
        }
        if let Some(kept) = self.copies.iter_mut().find(|c| c.of == of) {
            kept.used = now;
            return Some(kept.whole.clone());
        }
        if self.failed.contains(&of) {
            return None;
        }
        let Some(whole) = make(of).map(Arc::new) else {
            self.failed.push(of);
            if self.failed.len() > TOLD {
                self.failed.remove(0);
            }
            said("there was no memory for the copy", picture, halves);
            return None;
        };
        // (There is memory again: who got none may ask once more.)
        self.failed.clear();
        self.copies.push(Kept { of, whole: whole.clone(), used: now });
        if self.copies.len() > COPIES
            && let Some(oldest) = (0..self.copies.len()).min_by_key(|&i| self.copies[i].used)
        {
            self.copies.swap_remove(oldest);
        }
        if !self.told.contains(&of) && self.told.len() < TOLD {
            self.told.push(of);
            tracing::info!(
                "haze takes what is behind it from the whole picture, {}x{}, not from {}x{}",
                of.1[0], of.1[1], halves[0].size[0], halves[0].size[1]
            );
        }
        Some(whole)
    }

    /// [`Lent::stop`]. The copies go when no list names one any more.
    fn stop(&mut self, errors: u64) -> Option<(bool, Vec<(usize, u32)>)> {
        let slots = self.lent.stop(errors)?;
        if !slots.0 {
            self.copies.clear();
        }
        Some(slots)
    }
}

/// The program's table does not name three pictures where they were looked for: it is left as the title does it, which is said once.
pub(crate) fn unknown() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!("haze stays as the title draws it: its pictures were not where they are looked for"));
}

/// Why it is left as the title does it, once for each reason.
fn said(why: &'static str, picture: Shown, halves: [Shown; 2]) {
    static SAID: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.contains(&why) {
        said.push(why);
        tracing::warn!(?picture, ?halves, "haze stays as the title draws it: {why}");
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeSet, HashMap};

    use super::*;

    /// Two formats a program reads as they are, and one it does not.
    const HDR: u64 = 115;
    const SMALL: u64 = 92;
    const PACKED: u64 = 53;

    fn plain(format: u64, w: u32, h: u32) -> Shown {
        Shown { format, size: [w, h], plain: true, colours: format != PACKED }
    }

    fn halves(w: u32, h: u32) -> [Shown; 2] {
        [plain(PACKED, w, h); 2]
    }

    /// Stands for the copy: what it is for.
    fn made(of: Of) -> Option<Of> {
        Some(of)
    }

    /// The marks are of 16 small digits, whatever stands behind them or how it is written.
    #[test]
    fn only_the_two_programs_count() {
        assert!(!lays([]) && !lays(["", "0123", "0123456789abcdef", "a25ed0e3d4d521ba"]));
        assert_eq!(crate::mac_switches::program_mark("0123456789ABCDEF"), crate::mac_switches::program_mark("0123456789abcdef"));
    }

    #[test]
    fn it_counts_where_half_the_picture_is_smaller_than_the_consoles() {
        for (w, h) in [(960, 544), (1280, 720), (1472, 828), (1920, 1080), (2558, 1438)] {
            assert_eq!(fit(plain(HDR, w, h), halves(w / 2, h / 2)), Fit::Whole, "{w}x{h}");
        }
        for (w, h) in [(2560, 1440), (3840, 2160)] {
            assert_eq!(fit(plain(HDR, w, h), halves(w / 2, h / 2)), Fit::Large, "{w}x{h}");
        }
        assert_eq!(fit(plain(HDR, 1281, 721), halves(640, 361)), Fit::Whole, "an odd size, rounded either way");
        assert_eq!(fit(plain(SMALL, 1280, 720), halves(640, 360)), Fit::Whole);
    }

    #[test]
    fn what_does_not_fit_stays_the_titles() {
        let whole = plain(HDR, 1280, 720);
        let odd = Shown { plain: false, ..plain(PACKED, 640, 360) };
        for (picture, smaller) in [
            (plain(PACKED, 1280, 720), halves(640, 360)),
            (whole, halves(320, 180)),
            (whole, halves(1280, 720)),
            (whole, [halves(640, 360)[0], halves(320, 180)[0]]),
            (whole, [halves(640, 360)[0], odd]),
            (Shown { plain: false, ..whole }, halves(640, 360)),
            (plain(HDR, 1, 1), halves(0, 0)),
            (plain(HDR, 0, 0), halves(0, 0)),
        ] {
            assert!(matches!(fit(picture, smaller), Fit::Not(_)), "{picture:?} {smaller:?}");
        }
    }

    /// The size and the format change with the window's settings, HDR and cutscenes: the copy is always one of the picture there is.
    #[test]
    fn the_copy_goes_with_the_picture() {
        let mut s = State::new();
        let first = s.whole(plain(HDR, 1280, 720), halves(640, 360), made).expect("a copy");
        let again = s.whole(plain(HDR, 1280, 720), halves(640, 360), |_| unreachable!("the same picture")).expect("a copy");
        assert!(Arc::ptr_eq(&first, &again));
        for (format, w, h) in [(HDR, 960, 544), (SMALL, 960, 544), (HDR, 1280, 720)] {
            let next = s.whole(plain(format, w, h), halves(w / 2, h / 2), made).expect("a copy");
            assert_eq!(*next, (format, [w, h]), "never one of another size or format");
        }
        assert!(s.whole(plain(HDR, 2560, 1440), halves(1280, 720), |_| unreachable!("large enough")).is_none());
        assert!(s.whole(plain(HDR, 1280, 720), halves(320, 180), |_| unreachable!("it does not fit")).is_none());
        for _ in 0..2 {
            assert!(!s.copies.is_empty(), "it may be wanted again soon");
            for _ in 0..UNUSED / 2 {
                s.whole(plain(HDR, 2560, 1440), halves(1280, 720), |_| unreachable!("large enough"));
            }
        }
        assert!(s.copies.is_empty(), "nobody has used them for long: their memory goes back");
    }

    /// A second picture of a frame has a size of its own, and both come again with the next frame.
    #[test]
    fn two_sizes_in_turn_keep_their_copies_and_the_log_names_each_once() {
        let mut s = State::new();
        let mut of = Vec::new();
        for _ in 0..1000 {
            for (w, h) in [(1280, 720), (960, 544)] {
                let copy = s.whole(plain(HDR, w, h), halves(w / 2, h / 2), |o| {
                    of.push(o);
                    Some(o)
                });
                assert_eq!(copy.as_deref(), Some(&(HDR, [w, h])));
            }
        }
        assert_eq!(of, [(HDR, [1280, 720]), (HDR, [960, 544])], "no memory taken and given back with every frame");
        for w in (1000..1200).step_by(2) {
            s.whole(plain(HDR, w, 720), halves(w / 2, 360), made);
            assert!(s.copies.len() <= COPIES);
        }
        assert_eq!(s.told.len(), TOLD, "a size that keeps changing does not fill the log");
    }

    #[test]
    fn without_memory_the_title_does_it_and_nobody_asks_every_picture() {
        let mut s = State::new();
        assert!(s.whole(plain(HDR, 1280, 720), halves(640, 360), |_| None).is_none());
        assert!(s.whole(plain(HDR, 1280, 720), halves(640, 360), |_| unreachable!("asked again")).is_none());
        assert!(s.whole(plain(HDR, 960, 544), halves(480, 272), made).is_some(), "another size is another question");
        assert!(s.whole(plain(HDR, 1280, 720), halves(640, 360), made).is_some(), "there is memory again");
    }

    #[test]
    fn an_error_of_the_graphics_chip_ends_it_and_names_the_last_slots() {
        let mut s = State::<Of>::new();
        assert_eq!(s.stop(3), None, "errors before its first use do not count");
        for (heap, slot) in [(1, 10), (1, 12), (1, 10), (2, 5)] {
            s.lent.remember(heap, slot);
        }
        assert_eq!(s.stop(3), None);
        s.whole(plain(HDR, 1280, 720), halves(640, 360), made).expect("a copy");
        let slots = |at_once| Some((at_once, vec![(1, 12), (1, 10), (2, 5)]));
        assert_eq!(s.stop(4), slots(true));
        for _ in 1..REMEMBERED {
            assert_eq!(s.stop(5), None);
            assert_eq!(s.copies.len(), 1, "an entry may still name it");
        }
        assert_eq!(s.stop(5), slots(false), "once more when the lists that were on their way are through");
        assert!(s.copies.is_empty() && s.lent.stopped());
        assert!((0..1000).all(|_| s.stop(6).is_none()), "and that was it");
        for i in 0..1000 {
            s.lent.remember(3, i);
        }
        assert_eq!(s.lent.last.len(), REMEMBERED);
    }

    /// Where a heap's entries of textures begin, and the bytes of one.
    const TABLE_AT: (u64, u64) = (1 << 24, 16);
    const SLOTS: [u32; 2] = [70, 73];

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    enum Texture {
        Picture,
        Copy,
        Half(usize),
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum Thing {
        Name(Place),
        Texture(Texture),
    }

    /// The graphics chip as far as this needs it: what names and textures hold, and what was used since the last barrier.
    #[derive(Default)]
    struct Chip {
        names: HashMap<Place, Texture>,
        /// Which of the title's pictures each texture shows.
        shows: HashMap<Texture, u32>,
        read: BTreeSet<Thing>,
        written: BTreeSet<Thing>,
    }

    impl Chip {
        fn reads(&mut self, what: Thing) {
            assert!(!self.written.contains(&what), "{what:?} is read, and nothing waits for what wrote it");
            self.read.insert(what);
        }

        fn writes(&mut self, what: Thing) {
            assert!(!self.written.contains(&what) && !self.read.contains(&what), "{what:?} is written, and nothing waits for what used it");
            self.written.insert(what);
        }

        /// What the two entries show, to whatever program reads them.
        fn look(&mut self) -> [(Texture, u32); 2] {
            SLOTS.map(|slot| {
                let place = Place::Table(TABLE_AT.0 + u64::from(slot) * TABLE_AT.1);
                self.reads(Thing::Name(place));
                let texture = self.names[&place];
                self.reads(Thing::Texture(texture));
                (texture, self.shows[&texture])
            })
        }

        fn run(&mut self, steps: &[Step]) {
            for &step in steps {
                match step {
                    Step::Barrier => (self.read, self.written) = Default::default(),
                    Step::Picture => {
                        self.reads(Thing::Texture(Texture::Picture));
                        self.writes(Thing::Texture(Texture::Copy));
                        self.shows.insert(Texture::Copy, self.shows[&Texture::Picture]);
                    }
                    Step::Name(from, to) => {
                        self.reads(Thing::Name(from));
                        self.writes(Thing::Name(to));
                        self.names.insert(to, self.names[&from]);
                    }
                }
            }
        }
    }

    /// The title's two entries, the filtered picture's and the other's, and the program's dispatch with the steps around it.
    #[test]
    fn the_program_finds_the_picture_of_now_and_the_table_is_the_titles_again() {
        let mut chip = Chip::default();
        chip.names.insert(Place::Ours(0), Texture::Copy);
        for (i, slot) in SLOTS.into_iter().enumerate() {
            chip.names.insert(Place::Table(TABLE_AT.0 + u64::from(slot) * TABLE_AT.1), Texture::Half(i));
        }
        // More pictures than there are places to keep the names, all with the same slots, as a title does that writes its table once.
        for picture in 0..PLACES + 3 {
            for t in [Texture::Picture, Texture::Half(0), Texture::Half(1)] {
                chip.shows.insert(t, picture as u32);
            }
            let names = names(SLOTS[0], TABLE_AT, picture);
            chip.run(&ahead(names));
            let [filtered, other] = chip.look();
            assert_eq!(filtered, (Texture::Copy, picture as u32), "the copy, and it is no older than the picture");
            assert_eq!(other, (Texture::Half(1), picture as u32), "the program reads this one pixel by pixel too: with a larger one there it would write a quarter");
            chip.writes(Thing::Texture(Texture::Picture));
            chip.run(&behind(names));
            assert_eq!(chip.look(), [0, 1].map(|i| (Texture::Half(i), picture as u32)), "whatever looks next finds what the title put there");
            chip.run(&[Step::Barrier]);
        }
    }

    /// Why the entry is made again twice: the first time may fall between the steps of a list that is still on its way.
    #[test]
    fn a_list_on_its_way_after_an_error_puts_back_what_it_found() {
        let there = Place::Table(TABLE_AT.0 + u64::from(SLOTS[0]) * TABLE_AT.1);
        let mut chip = Chip::default();
        chip.names.extend([(Place::Ours(0), Texture::Copy), (there, Texture::Half(0))]);
        chip.shows.insert(Texture::Picture, 0);
        // The error cuts the first list short, right before the entry is what it was.
        chip.run(&ahead(names(SLOTS[0], TABLE_AT, 0)));
        let next = names(SLOTS[0], TABLE_AT, 1);
        chip.run(&ahead(next));
        chip.names.insert(there, Texture::Half(0));
        chip.run(&behind(next));
        assert_eq!(chip.names[&there], Texture::Copy, "so once is not enough, and the copy has to be there until the second time");
    }

    #[test]
    fn the_kept_names_have_places_of_their_own() {
        let kept: BTreeSet<Place> = (0..PLACES).map(|turn| names(SLOTS[0], TABLE_AT, turn).1).collect();
        assert_eq!(kept.len(), PLACES);
        assert!(kept.iter().all(|k| matches!(k, Place::Ours(at) if *at >= NAME && at + NAME <= MEMORY as u64 && at % NAME == 0)));
        assert_eq!(names(SLOTS[0], TABLE_AT, 0), names(SLOTS[0], TABLE_AT, PLACES));
    }
}
