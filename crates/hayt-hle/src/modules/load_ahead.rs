//! `HAYT_LOAD_AHEAD=<GiB>` (set by RAM, `0` below 24 GB): the files of a load are read ahead, as the last load read them.
//!
//! From the first file the title opens through DirectStorage until the player stands in the world, every read is noted
//! as file, offset and length. The list lies in the cache folder and holds no data of the title's. At the next start a
//! few threads of low priority read the same places in the same order, joined where they lie close together, so that
//! they are in the system's file cache when the title asks. Nothing is handed to the title from here: its own reads
//! stay as they were, and a wrong or old list costs only the reads made for it.
//!
//! What was read ahead and not yet used stays below the number of the switch, and with less than [`KEPT_FREE`] of the
//! Mac's memory free it ends for this start.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Duration;
#[cfg(windows)]
use std::time::Instant;

const MAGIC: &[u8; 16] = b"hayt load list1\n";
const PIECE_BYTES: usize = 16;
const MOST_PIECES: usize = 400_000;
const MOST_FILES: usize = 4096;
const LONGEST_PATH: usize = 4096;
/// So many reads in a row are sorted by place and joined; the order between such groups stays.
const TOGETHER: usize = 512;
/// The longest joined read, and one read's buffer.
const LARGEST: u64 = 1 << 20;
/// The most bytes between two joined reads.
const GAP: u64 = 32 << 10;
const KEPT_FREE: u64 = 6 << 30;
const MOST_GIB: u64 = 16;
const PAUSE: Duration = Duration::from_millis(50);
/// Whoever is not in the world by then stays in a menu: nothing is saved.
const LONGEST: Duration = Duration::from_secs(600);

/// What the switch allows, in bytes, and how many threads read.
fn rule(value: Option<&str>) -> Option<(u64, usize)> {
    let gib = value?.trim().parse::<u64>().ok()?.min(MOST_GIB);
    (gib > 0).then_some((gib << 30, if gib <= 2 { 4 } else { 8 }))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Piece {
    file: u32,
    len: u32,
    at: u64,
}

impl Piece {
    fn end(self) -> u64 {
        self.at.saturating_add(u64::from(self.len))
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct List {
    paths: Vec<String>,
    pieces: Vec<Piece>,
}

fn take<'a>(rest: &mut &'a [u8], len: usize) -> Option<&'a [u8]> {
    let (head, tail) = rest.split_at_checked(len)?;
    *rest = tail;
    Some(head)
}

fn take_u32(rest: &mut &[u8]) -> Option<u32> {
    take(rest, 4)?.try_into().ok().map(u32::from_le_bytes)
}

fn take_u64(rest: &mut &[u8]) -> Option<u64> {
    take(rest, 8)?.try_into().ok().map(u64::from_le_bytes)
}

impl List {
    /// Nothing for a list that is not whole.
    fn decode(mut rest: &[u8]) -> Option<Self> {
        if take(&mut rest, MAGIC.len())? != MAGIC {
            return None;
        }
        let files = take_u32(&mut rest)? as usize;
        if files > MOST_FILES {
            return None;
        }
        let mut paths = Vec::with_capacity(files);
        for _ in 0..files {
            let len = take_u32(&mut rest)? as usize;
            if len == 0 || len > LONGEST_PATH {
                return None;
            }
            paths.push(std::str::from_utf8(take(&mut rest, len)?).ok()?.to_owned());
        }
        if !rest.len().is_multiple_of(PIECE_BYTES) || rest.len() / PIECE_BYTES > MOST_PIECES {
            return None;
        }
        let mut pieces = Vec::with_capacity(rest.len() / PIECE_BYTES);
        while !rest.is_empty() {
            let piece = Piece { file: take_u32(&mut rest)?, len: take_u32(&mut rest)?, at: take_u64(&mut rest)? };
            if piece.file as usize >= files || piece.at.checked_add(u64::from(piece.len)).is_none() {
                return None;
            }
            pieces.push(piece);
        }
        Some(Self { paths, pieces })
    }

    fn encode(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&(self.paths.len() as u32).to_le_bytes());
        for path in &self.paths {
            out.extend_from_slice(&(path.len() as u32).to_le_bytes());
            out.extend_from_slice(path.as_bytes());
        }
        for piece in &self.pieces {
            out.extend_from_slice(&piece.file.to_le_bytes());
            out.extend_from_slice(&piece.len.to_le_bytes());
            out.extend_from_slice(&piece.at.to_le_bytes());
        }
        out
    }

    fn read(path: &Path) -> Option<Self> {
        Self::decode(&std::fs::read(path).ok()?)
    }

    fn write(&self, path: &Path) -> std::io::Result<()> {
        let fresh = path.with_extension("new");
        std::fs::write(&fresh, self.encode())?;
        std::fs::rename(&fresh, path)
    }
}

/// The numbers of the files named so far; the letters' case does not matter.
#[derive(Default)]
struct Seats {
    paths: Vec<String>,
    by_name: HashMap<String, u32>,
}

impl Seats {
    fn seat(&mut self, path: &str) -> Option<u32> {
        let name = path.replace('/', "\\").to_ascii_lowercase();
        if name.is_empty() || path.len() > LONGEST_PATH {
            return None;
        }
        if let Some(&seat) = self.by_name.get(&name) {
            return Some(seat);
        }
        if self.paths.len() >= MOST_FILES {
            return None;
        }
        let seat = self.paths.len() as u32;
        self.paths.push(path.to_owned());
        self.by_name.insert(name, seat);
        Some(seat)
    }
}

const WAITS: u8 = 0;
const PULLED: u8 = 1;
const USED: u8 = 2;

/// One read of ours, for one or more of the title's.
struct Unit {
    file: u32,
    at: u64,
    end: u64,
    state: AtomicU8,
}

impl Unit {
    fn len(&self) -> u64 {
        self.end - self.at
    }
}

struct Plan {
    units: Vec<Unit>,
    /// The unit of the title's read at a file's offset.
    places: HashMap<(u32, u64), u32>,
    next: AtomicUsize,
    /// Bytes read ahead that the title has not asked for yet.
    ahead: AtomicU64,
    /// Bytes read ahead at all, and those of them the title came for.
    pulled: AtomicU64,
    useful: AtomicU64,
    over: AtomicBool,
}

impl Plan {
    fn new(pieces: &[Piece]) -> Self {
        let mut places = HashMap::with_capacity(pieces.len());
        let mut first: Vec<Piece> = Vec::with_capacity(pieces.len());
        for &piece in pieces.iter().filter(|piece| piece.len != 0) {
            if let Entry::Vacant(place) = places.entry((piece.file, piece.at)) {
                place.insert(0);
                first.push(piece);
            }
        }
        let mut units: Vec<Unit> = Vec::new();
        for group in first.chunks_mut(TOGETHER) {
            group.sort_unstable_by_key(|piece| (piece.file, piece.at));
            let from = units.len();
            for &piece in group.iter() {
                let joined = units[from..].last_mut().filter(|unit| {
                    unit.file == piece.file
                        && piece.at <= unit.end.saturating_add(GAP)
                        && piece.end().max(unit.end) - unit.at <= LARGEST
                });
                match joined {
                    Some(unit) => unit.end = unit.end.max(piece.end()),
                    None => units.push(Unit {
                        file: piece.file,
                        at: piece.at,
                        end: piece.end(),
                        state: AtomicU8::new(WAITS),
                    }),
                }
                places.insert((piece.file, piece.at), units.len() as u32 - 1);
            }
        }
        Self {
            units,
            places,
            next: AtomicUsize::new(0),
            ahead: AtomicU64::new(0),
            pulled: AtomicU64::new(0),
            useful: AtomicU64::new(0),
            over: AtomicBool::new(false),
        }
    }

    /// The title reads here itself: a unit not begun is left out, one that was read no longer counts as ahead.
    fn asked(&self, file: u32, at: u64) {
        let Some(&unit) = self.places.get(&(file, at)) else { return };
        let unit = &self.units[unit as usize];
        if unit.state.swap(USED, Ordering::AcqRel) == PULLED {
            self.ahead.fetch_sub(unit.len(), Ordering::AcqRel);
            self.useful.fetch_add(unit.len(), Ordering::Relaxed);
        }
    }

    /// Whether this unit is still to be read; it counts as ahead from here on.
    fn claim(&self, unit: &Unit) -> bool {
        self.ahead.fetch_add(unit.len(), Ordering::AcqRel);
        let ours = unit.state.compare_exchange(WAITS, PULLED, Ordering::AcqRel, Ordering::Acquire).is_ok();
        if !ours {
            self.ahead.fetch_sub(unit.len(), Ordering::AcqRel);
        }
        ours
    }

    /// Waits for room for `len` bytes more. False once there is nothing more to do.
    fn room(&self, len: u64, cap: u64, free: impl Fn() -> Option<u64>) -> bool {
        loop {
            if self.over.load(Ordering::Acquire) || free().is_some_and(|free| free < KEPT_FREE) {
                return false;
            }
            if self.ahead.load(Ordering::Acquire).saturating_add(len) <= cap {
                return true;
            }
            std::thread::sleep(PAUSE);
        }
    }

    /// One thread's work: the units in their order, until the end.
    fn pull(&self, cap: u64, free: impl Fn() -> Option<u64>, mut read: impl FnMut(u32, u64, u64) -> bool) {
        while let Some(unit) = self.units.get(self.next.fetch_add(1, Ordering::Relaxed)) {
            if unit.len() > cap || unit.state.load(Ordering::Acquire) != WAITS {
                continue;
            }
            if !self.room(unit.len(), cap, &free) {
                return;
            }
            if !self.claim(unit) {
                continue;
            }
            if read(unit.file, unit.at, unit.end) {
                self.pulled.fetch_add(unit.len(), Ordering::Relaxed);
            } else if unit.state.compare_exchange(PULLED, USED, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                // Nothing came into the cache; unless the title has asked meanwhile, the room is free again.
                self.ahead.fetch_sub(unit.len(), Ordering::AcqRel);
            }
        }
    }
}

/// Where the list lies, and whether the player stands in the world.
static SETUP: OnceLock<(PathBuf, fn() -> bool)> = OnceLock::new();
static NOTING: AtomicBool = AtomicBool::new(false);
static SEATS: Mutex<Option<Seats>> = Mutex::new(None);
static NOTES: Mutex<Vec<Piece>> = Mutex::new(Vec::new());
static PLAN: OnceLock<Plan> = OnceLock::new();

fn lock<T>(own: &Mutex<T>) -> MutexGuard<'_, T> {
    own.lock().unwrap_or_else(|e| e.into_inner())
}

fn seat(path: &str) -> Option<u32> {
    lock(&SEATS).get_or_insert_default().seat(path)
}

/// Before the title runs. Nothing starts before the title opens its first file.
pub fn set_up(list: PathBuf, in_world: fn() -> bool) {
    let _ = SETUP.set((list, in_world));
}

/// A file's number here, once it was read from.
#[derive(Default)]
pub(crate) struct Seat(OnceLock<Option<u32>>);

/// The title is about to read `len` bytes at `at` of the file it opened as `path`.
pub(crate) fn reading(own: &Seat, path: &str, at: u64, len: usize) {
    if !NOTING.load(Ordering::Acquire) {
        return;
    }
    let Some(file) = *own.0.get_or_init(|| seat(path)) else { return };
    if let Some(plan) = PLAN.get() {
        plan.asked(file, at);
    }
    if let Ok(len) = u32::try_from(len) {
        let mut notes = lock(&NOTES);
        if notes.len() < MOST_PIECES {
            notes.push(Piece { file, len, at });
        }
    }
}

/// The title opened a file. The first one starts the noting and, with a list of the last load, the reading.
/// `open` opens a file under a name of the title's.
#[cfg(windows)]
pub(crate) fn opened(open: fn(&str) -> Option<std::fs::File>) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some((list, in_world)) = SETUP.get() else { return };
        let Some((cap, readers)) = rule(std::env::var("HAYT_LOAD_AHEAD").ok().as_deref()) else { return };
        NOTING.store(true, Ordering::Release);
        let watch = move || watch(list, *in_world, open, cap, readers);
        if let Err(error) = std::thread::Builder::new().name("hayt-load-ahead".into()).spawn(watch) {
            NOTING.store(false, Ordering::Release);
            tracing::warn!(%error, "HAYT_LOAD_AHEAD: no thread for it");
        }
    });
}

#[cfg(windows)]
fn low_priority() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
    // SAFETY: the calling thread, which is ours.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
}

#[cfg(windows)]
fn free_memory() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain numbers, for which zeros are valid.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: the structure names its own size.
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0 && status.ullAvailPhys != 0).then_some(status.ullAvailPhys)
}

#[cfg(windows)]
fn read_through(file: &std::fs::File, mut at: u64, end: u64, scratch: &mut [u8]) -> bool {
    use std::os::windows::fs::FileExt;
    while at < end {
        let len = scratch.len().min((end - at) as usize);
        match file.seek_read(&mut scratch[..len], at) {
            Ok(n) if n > 0 => at += n as u64,
            _ => return false,
        }
    }
    true
}

/// The last load's list as this start's plan, with the files it names. A file that is gone is left out.
#[cfg(windows)]
fn prepare(list: &Path, open: fn(&str) -> Option<std::fs::File>) -> Option<HashMap<u32, std::fs::File>> {
    let list = List::read(list)?;
    let mut files = HashMap::new();
    let seats: Vec<Option<u32>> = list
        .paths
        .iter()
        .map(|path| {
            let file = open(path)?;
            let seat = seat(path)?;
            files.insert(seat, file);
            Some(seat)
        })
        .collect();
    let pieces: Vec<Piece> =
        list.pieces.iter().filter_map(|p| Some(Piece { file: seats[p.file as usize]?, ..*p })).collect();
    let _ = PLAN.set(Plan::new(&pieces));
    Some(files)
}

#[cfg(windows)]
fn watch(
    list: &Path,
    in_world: fn() -> bool,
    open: fn(&str) -> Option<std::fs::File>,
    cap: u64,
    readers: usize,
) {
    low_priority();
    let began = Instant::now();
    let files = prepare(list, open).unwrap_or_default();
    let mut there = false;
    std::thread::scope(|scope| {
        if let Some(plan) = PLAN.get() {
            tracing::info!(units = plan.units.len(), readers, cap_mib = cap >> 20, "load ahead: reading as the last load did");
            for _ in 0..readers {
                let files = &files;
                let pull = move || {
                    low_priority();
                    let mut scratch = vec![0; LARGEST as usize];
                    plan.pull(cap, free_memory, |file, at, end| {
                        files.get(&file).is_some_and(|file| read_through(file, at, end, &mut scratch))
                    });
                };
                if std::thread::Builder::new().name("hayt-load-ahead".into()).spawn_scoped(scope, pull).is_err() {
                    break;
                }
            }
        }
        while !there && began.elapsed() < LONGEST {
            std::thread::sleep(PAUSE);
            there = in_world();
        }
        NOTING.store(false, Ordering::Release);
        if let Some(plan) = PLAN.get() {
            plan.over.store(true, Ordering::Release);
        }
    });
    let pieces = std::mem::take(&mut *lock(&NOTES));
    let mib = |count: fn(&Plan) -> &AtomicU64| PLAN.get().map_or(0, |plan| count(plan).load(Ordering::Relaxed) >> 20);
    tracing::info!(
        in_world = there,
        seconds = began.elapsed().as_secs(),
        reads = pieces.len(),
        read_mib = pieces.iter().map(|piece| u64::from(piece.len)).sum::<u64>() >> 20,
        ahead_mib = mib(|plan| &plan.pulled),
        useful_mib = mib(|plan| &plan.useful),
        "load ahead: the load is over"
    );
    if there && !pieces.is_empty() {
        let paths = lock(&SEATS).as_ref().map(|seats| seats.paths.clone()).unwrap_or_default();
        if let Err(error) = (List { paths, pieces }).write(list) {
            tracing::warn!(%error, "load ahead: the list was not saved");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(file: u32, at: u64, len: u32) -> Piece {
        Piece { file, len, at }
    }

    /// An old list, or a short or failing drive: a read that fails brought nothing into the file cache and takes no
    /// room, or the readers would wait at the cap for reads the title will never ask for.
    #[test]
    fn a_failed_read_takes_no_room() {
        let pieces: Vec<Piece> = (0..8).map(|n| Piece { file: 0, len: 10, at: n * (LARGEST + GAP) }).collect();
        let plan = std::sync::Arc::new(Plan::new(&pieces));
        assert_eq!(plan.units.len(), 8);
        let (done, finished) = std::sync::mpsc::channel();
        let reader = std::sync::Arc::clone(&plan);
        std::thread::spawn(move || {
            let mut tried = 0;
            reader.pull(20, || None, |_, at, _| {
                tried += 1;
                at >= 6 * (LARGEST + GAP)
            });
            let _ = done.send(tried);
        });
        let tried = finished.recv_timeout(std::time::Duration::from_secs(10));
        plan.over.store(true, Ordering::Release);
        assert_eq!(tried.expect("the reader waits for room it will never get"), 8);
        assert_eq!(plan.ahead.load(Ordering::Acquire), 20);
        assert_eq!(plan.pulled.load(Ordering::Relaxed), 20);
        // The title asking for a failed place afterwards frees nothing twice.
        plan.asked(0, 0);
        assert_eq!((plan.ahead.load(Ordering::Acquire), plan.useful.load(Ordering::Relaxed)), (20, 0));
    }

    #[test]
    fn the_switch_names_gibibytes() {
        assert_eq!([None, Some(""), Some("0"), Some("x")].map(rule), [None; 4]);
        assert_eq!(rule(Some("2")), Some((2 << 30, 4)));
        assert_eq!(rule(Some(" 4 ")), Some((4 << 30, 8)));
        assert_eq!(rule(Some("999")), Some((MOST_GIB << 30, 8)));
    }

    #[test]
    fn a_list_comes_back_whole_or_not_at_all() {
        let list = List { paths: vec!["G:\\a".into(), "G:\\b".into()], pieces: vec![piece(0, 5, 7), piece(1, 1 << 40, 9)] };
        let bytes = list.encode();
        assert_eq!(List::decode(&bytes), Some(list));
        for len in 0..bytes.len() - 2 * PIECE_BYTES {
            assert_eq!(List::decode(&bytes[..len]), None, "{len}");
        }
        assert_eq!(List::decode(&bytes[..bytes.len() - 1]), None);
        let mut other = bytes.clone();
        other[0] ^= 1;
        assert_eq!(List::decode(&other), None, "another format");
        let missing = List { paths: vec!["a".into()], pieces: vec![piece(1, 0, 1)] };
        assert_eq!(List::decode(&missing.encode()), None, "a file without a name");
        let past = List { paths: vec!["a".into()], pieces: vec![piece(0, u64::MAX, 1)] };
        assert_eq!(List::decode(&past.encode()), None, "past the last offset");
    }

    #[test]
    fn a_list_is_saved_over_the_old_one() {
        let path = std::env::temp_dir().join(format!("hayt-load-ahead-{}.bin", std::process::id()));
        for at in [1, 2] {
            let list = List { paths: vec!["a".into()], pieces: vec![piece(0, at, 1)] };
            list.write(&path).unwrap();
            assert_eq!(List::read(&path), Some(list));
        }
        std::fs::remove_file(&path).unwrap();
        assert_eq!(List::read(&path), None);
    }

    #[test]
    fn a_file_keeps_its_number_however_it_is_written() {
        let mut seats = Seats::default();
        assert_eq!(seats.seat("G:\\A.rpf"), Some(0));
        assert_eq!(seats.seat("G:\\b.rpf"), Some(1));
        assert_eq!(seats.seat("g:/a.RPF"), Some(0));
        assert_eq!(seats.seat(""), None);
        assert_eq!(seats.paths, ["G:\\A.rpf", "G:\\b.rpf"]);
    }

    #[test]
    fn reads_close_together_become_one() {
        let k = 1024;
        let plan = Plan::new(&[
            piece(0, 100 * k, 4096),
            piece(0, 0, 4096),
            piece(0, 8 * k, 4096),
            piece(0, 0, 4096),
            piece(1, 12 * k, 4096),
            piece(0, 500 * k, 0),
            piece(2, 0, 3 << 20),
        ]);
        let units: Vec<_> = plan.units.iter().map(|u| (u.file, u.at, u.end)).collect();
        assert_eq!(units, [(0, 0, 12 * k), (0, 100 * k, 104 * k), (1, 12 * k, 16 * k), (2, 0, 3 << 20)]);
        assert_eq!(plan.places[&(0, 8 * k)], 0);
        assert_eq!(plan.places[&(1, 12 * k)], 2);
        assert_eq!(plan.places.len(), 5);
    }

    #[test]
    fn a_joined_read_stays_within_its_length_and_group() {
        let step = 256 << 10;
        let row: Vec<_> = (0..TOGETHER as u64 + 1).map(|i| piece(0, i * step, step as u32)).collect();
        let plan = Plan::new(&row);
        assert!(plan.units.iter().all(|unit| unit.len() <= LARGEST));
        assert_eq!(plan.units.len(), TOGETHER / 4 + 1);
        assert_eq!(plan.units.iter().map(Unit::len).sum::<u64>(), row.len() as u64 * step);
    }

    #[test]
    fn what_the_title_read_first_is_left_out_and_what_it_used_makes_room() {
        let m = 1 << 20;
        let row: Vec<_> = (0..4).map(|i| piece(i, 0, m as u32)).collect();
        let plan = Plan::new(&row);
        plan.asked(1, 0);
        plan.asked(9, 9);
        let mut read = Vec::new();
        // Room for one: each read is used before the next.
        plan.pull(m, || None, |file, at, end| {
            assert_eq!(plan.ahead.load(Ordering::Relaxed), m);
            read.push((file, at, end));
            plan.asked(file, at);
            true
        });
        assert_eq!(read, [(0, 0, m), (2, 0, m), (3, 0, m)]);
        let count = |n: &AtomicU64| n.load(Ordering::Relaxed);
        assert_eq!((count(&plan.ahead), count(&plan.pulled), count(&plan.useful)), (0, 3 * m, 3 * m));
        plan.asked(0, 0);
        assert_eq!(count(&plan.ahead), 0, "used twice");
    }

    #[test]
    fn it_ends_with_the_load_and_with_little_memory() {
        let row = [piece(0, 0, 4096), piece(1, 0, 4096)];
        let plan = Plan::new(&row);
        plan.pull(1 << 30, || Some(KEPT_FREE - 1), |_, _, _| panic!("read"));
        let plan = Plan::new(&row);
        let mut reads = 0;
        plan.pull(1 << 30, || Some(KEPT_FREE), |_, _, _| {
            reads += 1;
            plan.over.store(true, Ordering::Relaxed);
            true
        });
        assert_eq!(reads, 1);
    }

    #[test]
    fn threads_share_the_units() {
        let row: Vec<_> = (0..1000).map(|i| piece(i, 0, 4096)).collect();
        let plan = Plan::new(&row);
        let reads = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    plan.pull(64 << 10, || None, |file, at, _| {
                        reads.fetch_add(1, Ordering::Relaxed);
                        plan.asked(file, at);
                        true
                    });
                });
            }
        });
        assert_eq!((reads.into_inner(), plan.ahead.into_inner()), (1000, 0));
    }

    /// The whole way with a real file: a list is read ahead, the title's read finds it, and this load is saved.
    #[cfg(windows)]
    #[test]
    fn a_load_is_read_ahead_and_noted() {
        static WORLD: AtomicBool = AtomicBool::new(false);
        let dir = std::env::temp_dir().join(format!("hayt-load-ahead-run-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (data, list) = (dir.join("data.bin"), dir.join("last-load.bin"));
        std::fs::write(&data, vec![7u8; 3 << 20]).unwrap();
        let name = data.to_str().unwrap().to_owned();
        let gone = dir.join("gone.bin").to_str().unwrap().to_owned();
        let old = List { paths: vec![gone, name.clone()], pieces: vec![piece(0, 0, 9), piece(1, 4096, 2 << 20)] };
        old.write(&list).unwrap();
        NOTING.store(true, Ordering::Release);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                watch(&list, || WORLD.load(Ordering::Relaxed), |path| std::fs::File::open(path).ok(), 1 << 30, 2);
            });
            // A computer short of memory reads nothing ahead; the rest is the same.
            let short = free_memory().is_some_and(|free| free < KEPT_FREE + (1 << 30));
            let began = Instant::now();
            let pulled = || PLAN.get().map_or(0, |plan| plan.pulled.load(Ordering::Relaxed));
            while !short && pulled() == 0 && began.elapsed() < Duration::from_secs(20) {
                std::thread::sleep(PAUSE);
            }
            reading(&Seat::default(), &name, 4096, 2 << 20);
            if !short {
                assert_eq!((pulled(), PLAN.get().unwrap().useful.load(Ordering::Relaxed)), (2 << 20, 2 << 20));
            }
            WORLD.store(true, Ordering::Relaxed);
        });
        reading(&Seat::default(), &name, 0, 1);
        let new = List::read(&list).unwrap();
        assert_eq!(new, List { paths: vec![name], pieces: vec![piece(0, 4096, 2 << 20)] });
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
