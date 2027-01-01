//! The title takes the memory of each job it starts from a pool of a fixed
//! size. With the pool empty, the thread that wants to start one looks again
//! and again, and ends the title when nothing came back in time. But the
//! threads that want one are the same that would give one back: when all of
//! them stand there, nothing ever comes.
//!
//! An empty pool is answered now with memory from a region of our own, of
//! the same size and alignment, which goes back there when the job is done.
//! As long as the pool has a place, the title's own code takes it and gives
//! it back.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

#[cfg(windows)]
use super::Title;
use super::asm::{Code, IF_BELOW, Label};
use super::{Print, Site, print, to_say};

/// The title looks for a free place: `mov rax, [r12+20h]; cmp eax, 1FFFEh`,
/// and to [`EMPTY`] if that is it. The pool is in r12.
const LOOK: Site =
    Site { at: 0x5_4907, bytes: &[0x49, 0x8B, 0x44, 0x24, 0x20, 0x3D, 0xFE, 0xFF, 0x01, 0x00, 0x74, 0x6F] };
/// What it does when there is none, up to where it goes on with a job in
/// rbx. rsi is what was asked for, with its flags at 8.
const EMPTY: Print = print(0x5_4982, 195, 0xFF1B_5299_4DF4_33E9);
const TAKEN: usize = EMPTY.at + EMPTY.len;
/// Gives the job in rsi back, up to where the title goes on.
const GIVE_BACK: Print = print(0x256_FD63, 146, 0x1825_94FF_AC7F_AC10);
const GIVEN_BACK: usize = GIVE_BACK.at + GIVE_BACK.len;
/// Its first instruction: `mov rcx, [POOL]`.
const POOL_LOAD: Site = Site { at: GIVE_BACK.at, bytes: &[0x48, 0x8B, 0x0D, 0x86, 0xAB, 0x0D, 0x05] };
/// Where the title keeps the pool's address.
const POOL: usize = 0x764_A8F0;
/// (rcx the pool, rdx a job), for a pool that keeps count of its users.
const NOTE_TAKEN: usize = 0x4_C030;
const NOTE: Print = print(NOTE_TAKEN, 8, 0xD71C_ABA9_B484_6A9F);

/// A job's size, and what our places are apart: the next multiple of a
/// cache line, as the title's jobs need it.
const JOB: usize = 0x130;
const APART: usize = JOB.next_multiple_of(64);
const PLACES: usize = 65_536;
const REGION: usize = PLACES * APART;
/// In what is asked for: the answer is to be a number in the pool.
const AS_NUMBER: u32 = 0x10;

/// The title's pool.
#[repr(C)]
struct Pool {
    memory: usize,
    apart: u32,
    places: u32,
    used: AtomicU32,
    _pad: u32,
    noted: usize,
    /// The first free place in the low half; the high half changes with
    /// each that is given back.
    first: AtomicU64,
    /// For each place the next free one, and above it how often it was used.
    next: *const AtomicU32,
    taken: u32,
}
const _: () = assert!(std::mem::offset_of!(Pool, first) == 0x20 && std::mem::offset_of!(Pool, taken) == 0x30);
const NO_PLACE: u32 = 0x1_FFFE;
const PLACE: u32 = 0x1_FFFF;

impl Pool {
    /// A free place of the title's own, for what our region cannot serve.
    ///
    /// # Safety
    /// The pool is the title's, laid out as above.
    unsafe fn take(&self, note: impl Fn(&Pool, usize)) -> Option<usize> {
        let mut first = self.first.load(Ordering::Acquire);
        loop {
            let place = first as u32;
            if place == NO_PLACE {
                return None;
            }
            // SAFETY: a place of the pool, by contract.
            let link = unsafe { &*self.next.add(place as usize) };
            let then = first >> 32 << 32 | u64::from(link.load(Ordering::Acquire) & PLACE);
            match self.first.compare_exchange_weak(first, then, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    self.used.fetch_add(1, Ordering::AcqRel);
                    link.fetch_or(self.taken, Ordering::AcqRel);
                    let job = self.memory + self.apart as usize * place as usize;
                    if self.noted != 0 {
                        note(self, job);
                    }
                    return Some(job);
                }
                Err(now) => first = now,
            }
        }
    }
}

/// Our region: the places never used start at `fresh`.
struct Spare {
    region: usize,
    fresh: usize,
    free: Vec<usize>,
}

impl Spare {
    fn take(&mut self) -> Option<usize> {
        self.free.pop().or_else(|| {
            if self.region == 0 || self.fresh == PLACES {
                return None;
            }
            self.fresh += 1;
            Some(self.region + (self.fresh - 1) * APART)
        })
    }
}

static SPARE: Mutex<Spare> = Mutex::new(Spare { region: 0, fresh: 0, free: Vec::new() });
#[cfg(windows)]
static BASE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note(_pool: &Pool, _job: usize) {
    #[cfg(windows)]
    {
        let at = BASE.load(Ordering::Acquire) + NOTE_TAKEN;
        // SAFETY: the title's function, compared before the hook was placed.
        unsafe { std::mem::transmute::<usize, extern "system" fn(*const Pool, usize)>(at)(_pool, _job) };
    }
}

/// The pool is empty. Answers with a job's memory, always.
///
/// # Safety
/// `pool` is the title's.
unsafe extern "system" fn empty(pool: *const Pool, flags: u32) -> usize {
    static LENT: AtomicU64 = AtomicU64::new(0);
    if flags & AS_NUMBER == 0 {
        let job = SPARE.lock().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(job) = job {
            let lent = LENT.fetch_add(1, Ordering::Relaxed) + 1;
            if to_say(lent) {
                tracing::info!(
                    "title guards: the title's job pool was empty {lent} times so far; those jobs got other memory"
                );
            }
            return job;
        }
    }
    // As the title does, but without an end.
    loop {
        // SAFETY: by contract.
        if let Some(job) = unsafe { (*pool).take(note) } {
            return job;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// A job of [`empty`]'s region is done.
extern "system" fn give_back(job: usize) {
    SPARE.lock().unwrap_or_else(PoisonError::into_inner).free.push(job);
}

/// In place of [`EMPTY`], with the stack as at the calls in it.
fn empty_stub(empty: usize, taken: usize) -> Vec<u8> {
    let mut code = Code::default();
    code.add(&[0x4C, 0x89, 0xE1, 0x8B, 0x56, 0x08]); // mov rcx, r12; mov edx, [rsi+8]
    code.load([0x48, 0xB8], empty).add(&[0xFF, 0xD0, 0x48, 0x89, 0xC3]); // call; mov rbx, rax
    code.leave(taken).done()
}

/// Before [`GIVE_BACK`]: a job in `region` goes back there. Any other finds
/// the title's code, every register and flag as they were but rcx, which its
/// first instruction writes.
fn give_back_stub(region: usize, give_back: usize, given_back: usize, pool: usize, behind: usize) -> Vec<u8> {
    let ours = Label(0);
    let mut code = Code::default();
    code.add(&[0x9C, 0x48, 0x89, 0xF1, 0x50]); // pushfq; mov rcx, rsi; push rax
    code.load([0x48, 0xB8], region).add(&[0x48, 0x29, 0xC1, 0x58]); // mov rax, region; sub rcx, rax; pop rax
    code.add(&[0x48, 0x81, 0xF9]).add(&(REGION as u32).to_le_bytes()).when(IF_BELOW, ours); // cmp rcx, size
    code.add(&[0x9D]).load([0x48, 0xB9], pool).add(&[0x48, 0x8B, 0x09]).leave(behind); // popfq; mov rcx, [pool]
    code.here(ours).add(&[0x9D, 0x48, 0x89, 0xF1]); // popfq; mov rcx, rsi
    code.load([0x48, 0xB8], give_back).add(&[0xFF, 0xD0]).leave(given_back); // call
    code.done()
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe {
        title.compare_prints(&[EMPTY, GIVE_BACK, NOTE])?;
        change_code(title)
    }
}

/// # Safety
/// As [`super::install`], with the prints compared.
#[cfg(windows)]
unsafe fn change_code(title: Title) -> Result<(), String> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    // SAFETY: by contract.
    unsafe { title.compare(&[&LOOK, &POOL_LOAD]) }?;
    let pool = title.address(POOL, 8)?;
    // SAFETY: fresh memory, kept for good; its pages cost nothing until used.
    let region = unsafe { VirtualAlloc(std::ptr::null(), REGION, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    if region == 0 {
        return Err("no memory for more jobs".into());
    }
    BASE.store(title.base, Ordering::Release);
    SPARE.lock().unwrap_or_else(PoisonError::into_inner).region = region;
    let base = title.base;
    let empty = empty_stub(empty as *const () as usize, base + TAKEN);
    let behind = base + POOL_LOAD.at + POOL_LOAD.bytes.len();
    let back = give_back_stub(region, give_back as *const () as usize, base + GIVEN_BACK, pool, behind);
    // SAFETY: compared above. Both blocks are entered at their first byte
    // alone; the stubs leave what the title's code behind them needs.
    unsafe {
        title.together(|edits| {
            edits.jump(EMPTY.at, 5, &empty)?;
            edits.jump(POOL_LOAD.at, POOL_LOAD.bytes.len(), &back)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(memory: usize, next: &[AtomicU32]) -> Pool {
        Pool {
            memory,
            apart: JOB as u32,
            places: next.len() as u32,
            used: AtomicU32::new(0),
            _pad: 0,
            noted: 0,
            first: AtomicU64::new(5 << 32),
            next: next.as_ptr(),
            taken: 0x2_0000,
        }
    }

    #[test]
    fn our_places_are_aligned_used_again_and_end() {
        let mut spare = Spare { region: 0x10_0000, fresh: 0, free: Vec::new() };
        assert_eq!((spare.take(), spare.take()), (Some(0x10_0000), Some(0x10_0000 + APART)));
        spare.free.push(0x10_0000);
        assert_eq!(spare.take(), Some(0x10_0000));
        spare.fresh = PLACES - 1;
        assert_eq!(spare.take(), Some(0x10_0000 + REGION - APART));
        assert_eq!(spare.take(), None);
        assert!(APART >= JOB && APART.is_multiple_of(64));
        assert_eq!(Spare { region: 0, fresh: 0, free: Vec::new() }.take(), None);
    }

    #[test]
    fn a_place_of_the_titles_own_is_taken_as_the_title_would() {
        let next = [AtomicU32::new(1), AtomicU32::new(0x4_0000 | NO_PLACE)];
        let pool = pool(0x1000, &next);
        let none = |_: &Pool, _| panic!("nobody keeps count");
        // SAFETY: the pool above.
        let take = || unsafe { pool.take(none) };
        assert_eq!((take(), take(), take()), (Some(0x1000), Some(0x1000 + JOB), None));
        assert_eq!(pool.first.load(Ordering::Relaxed), 5 << 32 | u64::from(NO_PLACE));
        assert_eq!((pool.used.load(Ordering::Relaxed), next[0].load(Ordering::Relaxed)), (2, 0x2_0001));
    }

    #[test]
    fn the_first_instruction_loads_the_pool() {
        let by = i32::from_le_bytes(POOL_LOAD.bytes[3..].try_into().unwrap());
        assert_eq!((POOL_LOAD.at + 7).wrapping_add_signed(by as isize), POOL);
        assert_eq!(LOOK.at + LOOK.bytes.len() + LOOK.bytes[11] as usize, EMPTY.at);
        assert_eq!((TAKEN, GIVEN_BACK), (0x5_4A45, 0x256_FDF5));
    }

    #[cfg(windows)]
    #[test]
    fn an_empty_pool_lends_and_gets_its_own_back() {
        use crate::title_guards::testing::Image;
        let sites = [&LOOK, &POOL_LOAD];
        let image = Image::new(&sites);
        let next = [AtomicU32::new(NO_PLACE)];
        let pool = pool(0x7000, &next);
        pool.first.store(u64::from(NO_PLACE), Ordering::Relaxed);
        image.write(POOL, &(&raw const pool as u64).to_le_bytes());
        image.write(EMPTY.at, &[0xCC; 5]);
        // push rbx; push rsi; push r12; sub rsp, 20h; mov r12, rcx; mov rsi, rdx; mov ebx, 1
        let enter =
            [0x53, 0x56, 0x41, 0x54, 0x48, 0x83, 0xEC, 0x20, 0x49, 0x89, 0xCC, 0x48, 0x89, 0xD6, 0xBB, 1, 0, 0, 0];
        // mov rax, rbx; add rsp, 20h; pop r12; pop rsi; pop rbx; ret
        let leave = [0x48, 0x89, 0xD8, 0x48, 0x83, 0xC4, 0x20, 0x41, 0x5C, 0x5E, 0x5B, 0xC3];
        image.write(LOOK.at - enter.len(), &enter);
        image.write(LOOK.at + LOOK.bytes.len(), &leave);
        image.write(TAKEN, &leave);
        image.write(GIVE_BACK.at - enter.len(), &enter);
        // The title's own giving back: mov rbx, rcx.
        image.write(GIVE_BACK.at + 7, &[&[0x48, 0x89, 0xCB], &leave[..]].concat());
        image.write(GIVEN_BACK, &leave);
        image.refuses_other_code(&sites, change_code);
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { change_code(image.title()) }.unwrap();
        // SAFETY: the code just written, for this signature.
        let run = |at: usize, first: usize, second: usize| unsafe {
            std::mem::transmute::<usize, extern "system" fn(usize, usize) -> usize>(image.base + at - enter.len())(
                first, second,
            )
        };
        let asked = [0u32; 4];
        let start = |asked: &[u32; 4]| run(LOOK.at, &raw const pool as usize, asked.as_ptr() as usize);
        let (one, two) = (start(&asked), start(&asked));
        assert_eq!((one % 64, two), (0, one + APART));
        // SAFETY: memory just lent.
        unsafe { (one as *mut [u8; JOB]).write([0xAB; JOB]) };
        assert_eq!(run(GIVE_BACK.at, 0, one), 1, "ours, past the title's own");
        assert_eq!(start(&asked), one);
        for other in [0x7000, one - 1, one + REGION] {
            assert_eq!(run(GIVE_BACK.at, 0, other), &raw const pool as usize, "the title's own");
        }
        pool.first.store(0, Ordering::Relaxed);
        assert_eq!(start(&asked), 1, "a free place: the title's own way");
        assert_eq!(start(&[0, 0, AS_NUMBER, 0]), 1);
        // Asked for by number with none free: waits for the title's own.
        pool.first.store(u64::from(NO_PLACE), Ordering::Relaxed);
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(20));
                pool.first.store(0, Ordering::Release);
            });
            assert_eq!(start(&[0, 0, AS_NUMBER, 0]), 0x7000);
        });
    }
}

/// Which instructions touch the title's memory: x86's order must stay (`order_probe.rs`).
#[cfg(all(test, windows, target_arch = "arm64ec"))]
mod order_tests {
    use super::*;
    use crate::order_probe::Shared;

    #[test]
    fn the_free_list_of_the_title_s_pool_is_taken_in_x86_s_order() {
        let next = Shared::new(1);
        // SAFETY: committed memory of ours.
        unsafe { (next.at as *mut u32).write(NO_PLACE) };
        let pool = Pool {
            memory: 0x1000,
            apart: JOB as u32,
            places: 1,
            used: AtomicU32::new(0),
            _pad: 0,
            noted: 0,
            first: AtomicU64::new(0),
            next: next.at as *const AtomicU32,
            taken: 0x2_0000,
        };
        // SAFETY: a pool as the title's.
        next.assert_x86_order(2, || assert_eq!(unsafe { pool.take(|_, _| {}) }, Some(0x1000)));
    }
}
