//! A set of records in the title grows by a size of 32 bits that is then
//! kept in 16. Of one type of record, 1Ah, a set may hold any number: near
//! 64 KB the size starts again from 0, and the next record is written far in
//! front of the set's memory.
//!
//! A set that a push of that type would bring near the limit loses its
//! oldest records of that type first, through the title's own functions that
//! end a record and close the gaps. Any smaller set is only looked at.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

#[cfg(windows)]
use super::Title;
use super::{Print, print, to_say};

/// Adds a record of the type to the set in rcx.
const PUSH: Print = print(0x4E4_E010, 9, 0x41A2_22F6_D70A_BC6D);
/// Ends the record in rcx.
const END: usize = 0x4E4_E790;
/// Closes the gaps of the set in rcx.
const CLOSE: usize = 0x529_6600;
const AROUND: [Print; 9] = [
    PUSH,
    print(0x4E4_E019, 20, 0xDEEB_52D8_F5AB_FFF3),
    print(0x4E4_DF49, 5, 0xF1CC_171C_52E3_E9A7),
    print(END, 21, 0x80EC_C050_BE76_EF0A),
    print(0x4E4_E7A5, 15, 0x79A3_EEA3_78E4_74FA),
    print(0x4E4_E7BA, 8, 0xC17B_7A6F_440C_1573),
    print(CLOSE, 16, 0x5C01_9F59_755E_0C89),
    // The size kept in 16 bits, and the type that may come any number of times.
    print(0x4DA_2EAC, 9, 0x6C3B_9D90_32C2_E709),
    print(0x4E4_E59E, 5, 0x3950_9E5B_A6B5_95DB),
];

/// Bytes a push adds, how many a set may have after it, and how many are
/// left of a set that is made smaller.
const ADDED: usize = 0x30;
const LIMIT: usize = 0xFF00;
const LEFT: usize = 0x8000;
/// The type of record there may be any number of; 0 is one that has ended.
const MANY: u8 = 0x1A;
const ENDED: u8 = 0;
const LAST_TYPE: u8 = 0x24;
/// The smallest record: what all of them start with.
const START: usize = 0x10;

/// What a set says of itself. Its records lie at the end of its memory, the
/// newest first.
#[derive(Clone, Copy, Debug)]
struct Set {
    memory: usize,
    records: u16,
    used: u16,
    size: u16,
}

impl Set {
    /// # Safety
    /// `at` is a set of the title's that no other thread changes.
    unsafe fn read(at: usize) -> Self {
        // SAFETY: by contract.
        unsafe {
            let short = |offset: usize| ((at + offset) as *const u16).read_volatile();
            Self {
                memory: ((at + 8) as *const usize).read_volatile(),
                records: short(0x24),
                used: short(0x26),
                size: short(0x28),
            }
        }
    }

    /// Whether another record brings it near the limit.
    fn is_near(&self) -> bool {
        usize::from(self.used) + ADDED > LIMIT
    }

    /// Its records, newest first: address, size and type. `None` if what it
    /// says and what is there do not fit together.
    ///
    /// # Safety
    /// If the set says that it has memory, that memory can be read.
    unsafe fn records(&self) -> Option<Vec<(usize, usize, u8)>> {
        if self.memory == 0 || self.used > self.size {
            return None;
        }
        let end = self.memory.checked_add(usize::from(self.size))?;
        let mut at = end - usize::from(self.used);
        let mut all = Vec::with_capacity(usize::from(self.records));
        for _ in 0..self.records {
            if at + START > end {
                return None;
            }
            // SAFETY: inside the set's memory, by the check above.
            let (size, kind) = unsafe { ((at + 0xE) as *const [u8; 2]).read_volatile() }.into();
            let size = usize::from(size);
            if size < START || kind > LAST_TYPE || at + size > end {
                return None;
            }
            all.push((at, size, kind));
            at += size;
        }
        (at == end).then_some(all)
    }
}

/// The records to end, oldest first, so that at most [`LEFT`] bytes stay:
/// those there may be many of, and others only if that is not enough. None
/// if closing the gaps is enough, which a push does by itself.
fn too_many(records: &[(usize, usize, u8)]) -> Vec<usize> {
    let mut live: usize = records.iter().filter(|r| r.2 != ENDED).map(|r| r.1).sum();
    let mut end = Vec::new();
    if live + ADDED <= LIMIT {
        return end;
    }
    for many in [true, false] {
        for &(at, size, kind) in records.iter().rev() {
            if live > LEFT && kind != ENDED && (kind == MANY) == many {
                end.push(at);
                live -= size;
            }
        }
    }
    end
}

static BASE: AtomicUsize = AtomicUsize::new(0);
static PUSH_AS_IT_WAS: AtomicUsize = AtomicUsize::new(0);
thread_local! {
    /// This thread makes a set smaller now.
    static BUSY: Cell<bool> = const { Cell::new(false) };
}

/// # Safety
/// As [`Set::read`].
#[cold]
unsafe fn make_smaller(set: usize) {
    static DONE: AtomicU64 = AtomicU64::new(0);
    static ODD: AtomicU64 = AtomicU64::new(0);
    if BUSY.get() {
        return;
    }
    // SAFETY: by contract.
    let Some(records) = (unsafe { Set::read(set).records() }) else {
        let odd = ODD.fetch_add(1, Ordering::Relaxed) + 1;
        if to_say(odd) {
            tracing::warn!(
                "title guards: {odd} full record sets so far that are not laid out as known; left as they are"
            );
        }
        return;
    };
    let old = too_many(&records);
    if old.is_empty() {
        return;
    }
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: the title's functions, compared before the hook was placed, of
    // a record and of the set they belong to, on the thread that changes it.
    unsafe {
        let end = std::mem::transmute::<usize, extern "system" fn(usize)>(base + END);
        let close = std::mem::transmute::<usize, extern "system" fn(usize)>(base + CLOSE);
        BUSY.set(true);
        old.iter().for_each(|&record| end(record));
        close(set);
        BUSY.set(false);
    }
    let done = DONE.fetch_add(1, Ordering::Relaxed) + 1;
    if to_say(done) {
        tracing::warn!(
            "title guards: {done} record sets near their limit so far; {} old records left this one",
            old.len()
        );
    }
}

/// Before [`PUSH`].
///
/// # Safety
/// The title's own call.
unsafe extern "system" fn push(set: usize, b: usize, c: usize, d: usize) -> usize {
    // SAFETY: the set the title is about to change.
    unsafe {
        if set != 0 && Set::read(set).is_near() {
            make_smaller(set);
        }
        let push = PUSH_AS_IT_WAS.load(Ordering::Acquire);
        std::mem::transmute::<usize, extern "system" fn(usize, usize, usize, usize) -> usize>(push)(set, b, c, d)
    }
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
    let at = title.address(PUSH.at, PUSH.len)?;
    BASE.store(title.base, Ordering::Release);
    // SAFETY: the function's first instructions, whole and the same at any
    // address in the build whose print was compared; the hook takes and
    // answers the same.
    unsafe {
        let start = std::slice::from_raw_parts(at as *const u8, PUSH.len).to_vec();
        hayt_loader::detour(at, &start, &[], push as *const () as usize, &PUSH_AS_IT_WAS)
    }
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: usize = 0xFFE0;

    /// A set's memory with these records in it, newest first.
    fn set(records: &[(u8, u8)]) -> (Vec<u8>, Set) {
        let used: usize = records.iter().map(|r| usize::from(r.0)).sum();
        let mut memory = vec![0u8; SIZE];
        let mut at = SIZE - used;
        for &(size, kind) in records {
            memory[at + 0xE] = size;
            memory[at + 0xF] = kind;
            at += usize::from(size);
        }
        let set = Set {
            memory: memory.as_ptr() as usize,
            records: records.len() as u16,
            used: used as u16,
            size: SIZE as u16,
        };
        (memory, set)
    }

    #[test]
    fn only_a_set_near_the_limit_is_touched() {
        let near = |n: usize| set(&vec![(0x30, MANY); n]).1.is_near();
        assert_eq!((LIMIT / 0x30, near(1359), near(1360)), (1360, false, true));
        let mut records = vec![(0x30, MANY); 1361];
        records[..700].fill((0x30, ENDED));
        let (_memory, half_ended) = set(&records);
        // SAFETY: the memory above.
        assert!(too_many(&unsafe { half_ended.records() }.unwrap()).is_empty(), "the gaps are enough");
    }

    #[test]
    fn the_oldest_of_the_many_go_first() {
        let (_memory, full) = set(&vec![(0x30, MANY); 1361]);
        // SAFETY: the memory above.
        let records = unsafe { full.records() }.unwrap();
        let old = too_many(&records);
        assert_eq!(1361 - old.len(), LEFT / 0x30);
        assert_eq!((old[0], old[1]), (records[1360].0, records[1359].0));
        // Others go only when all of the many are gone.
        let others: Vec<_> = (0..700).map(|i| (i, 0x50, 5)).chain((700..800).map(|i| (i, 0x60, MANY))).collect();
        let old = too_many(&others);
        assert_eq!((old[0], old[99], old[100]), (799, 700, 699));
        assert_eq!((800 - old.len()) * 0x50, LEFT / 0x50 * 0x50);
    }

    #[test]
    fn a_set_that_does_not_add_up_is_left_alone() {
        // SAFETY: each has its memory.
        let reads = |set: &Set| unsafe { set.records() }.is_some();
        let (mut memory, full) = set(&[(0x30, MANY); 10]);
        assert!(reads(&full));
        assert!(!reads(&Set { records: 11, ..full }) && !reads(&Set { records: 9, ..full }));
        assert!(!reads(&Set { memory: 0, ..full }) && !reads(&Set { size: 0x100, ..full }));
        for (offset, wrong) in [(0xE, 8), (0xE, 0xFF), (0xF, LAST_TYPE + 1)] {
            let at = SIZE - 0x30 + offset;
            let was = std::mem::replace(&mut memory[at], wrong);
            assert!(!reads(&full), "{offset:#x} {wrong:#x}");
            memory[at] = was;
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_push_into_a_full_set_makes_room_first() {
        use crate::title_guards::testing::Image;
        /// The title's: moves the live records to the end of the memory.
        extern "system" fn close(at: usize) {
            // SAFETY: the test's set.
            unsafe {
                let set = Set::read(at);
                let all = std::slice::from_raw_parts_mut(set.memory as *mut u8, usize::from(set.size));
                let (mut end, mut live) = (all.len(), 0u16);
                for (from, size, kind) in set.records().unwrap().into_iter().rev() {
                    if kind != ENDED {
                        let from = from - set.memory;
                        all.copy_within(from..from + size, end - size);
                        (end, live) = (end - size, live + 1);
                    }
                }
                ((at + 0x24) as *mut u16).write(live);
                ((at + 0x26) as *mut u16).write((all.len() - end) as u16);
            }
        }
        let image = Image::new(&[]);
        // push rbx; push rsi; sub rsp, 28h; no-ops; movzx eax, word [rcx+26h]; add rax, r9; ...; ret
        image.write(PUSH.at, &[0x53, 0x56, 0x48, 0x83, 0xEC, 0x28, 0x0F, 0x1F, 0x00]);
        let rest = [0x0F, 0xB7, 0x41, 0x26, 0x4C, 0x01, 0xC8, 0x48, 0x83, 0xC4, 0x28, 0x5E, 0x5B, 0xC3];
        image.write(PUSH.at + PUSH.len, &rest);
        image.write(END, &[0xC6, 0x41, 0x0F, ENDED, 0xC3]); // mov byte [rcx+0Fh], 0; ret
        let to_close = (close as *const () as usize as u64).to_le_bytes();
        image.write(CLOSE, &[&[0x48, 0xB8], &to_close[..], &[0xFF, 0xE0]].concat());
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { change_code(image.title()) }.unwrap();
        // SAFETY: the code just written, for this signature.
        let push = unsafe {
            std::mem::transmute::<usize, extern "system" fn(usize, usize, usize, usize) -> usize>(image.base + PUSH.at)
        };
        for (n, after) in [(1000, 1000 * 0x30), (1361, LEFT / 0x30 * 0x30)] {
            let (_memory, set) = set(&vec![(0x30, MANY); n]);
            let mut raw = [0u64; 6];
            raw[1] = set.memory as u64;
            raw[4] = u64::from(set.records) << 32 | u64::from(set.used) << 48;
            raw[5] = u64::from(set.size);
            assert_eq!(push(raw.as_mut_ptr() as usize, 0, 0, 100), after + 100, "{n}");
        }
    }
}
