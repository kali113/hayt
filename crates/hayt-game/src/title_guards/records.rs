//! More room in the title's pool of 48-byte draw records, and an answer when
//! it is full all the same.
//!
//! The pool has 20,000 entries, made once at the start. With every entry in
//! use the allocator returns null, its caller stores the new record there,
//! and the title ends. The pool lies near the end of a region whose rest
//! stays unused: its size is raised into that rest right after the title has
//! laid the region out and before the pool's free list is made, so no memory
//! is added. The title's list of records freed in a frame has 40,000 places
//! and no check, so the pool stays 1,000 below that.
//!
//! If the larger pool fills too, the allocator's last instructions hand its
//! caller a scratch record of the thread's own and the index of the title's
//! permanent "none" record: the draw leaves its textures out until the title
//! makes the record again.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

#[cfg(windows)]
use super::Title;
use super::{Site, to_say};

/// The call that lays the frame's heaps and the pool out.
const LAID_OUT: Site = Site { at: 0xCB_A720, bytes: &[0xE8, 0x4B, 0xDA, 0x00, 0x00] };
const LAY_OUT: usize = 0xCC_8170;
/// The allocator's end: `mov [rsi], eax; mov rax, rdi`.
const TAKEN: Site = Site { at: 0x4F3_FC06, bytes: &[0x89, 0x06, 0x48, 0x89, 0xF8] };
/// The pool's address (u64) and size in bytes (u32), and the region's
/// address and size (u64).
const RECORDS: usize = 0x77A_E2F8;
const RECORDS_BYTES: usize = 0x77A_E300;
const REGION: usize = 0x77A_EB08;
const REGION_BYTES: usize = 0x77A_EB18;
/// The index of the "none" record (u32).
const NONE: usize = 0x6BA_7C30;

/// The one size of the region whose rest is known to be unused.
const REGION_SEEN: usize = 49_283_072;
const RECORD: usize = 48;
const MOST: usize = 39_000;

/// The size the pool can have, larger than it has: `pool` and `region` are
/// each an address and a size. `None` where they are not laid out as known.
fn larger(pool: (usize, usize), region: (usize, usize)) -> Option<u32> {
    if region.1 != REGION_SEEN || region.0 == 0 || pool.1 == 0 || !pool.1.is_multiple_of(RECORD) {
        return None;
    }
    let end = region.0.checked_add(region.1)?;
    if pool.0 < region.0 || pool.0.checked_add(pool.1)? > end {
        return None;
    }
    let bytes = (MOST * RECORD).min(end - pool.0) / RECORD * RECORD;
    (bytes > pool.1).then_some(bytes as u32)
}

static BASE: AtomicUsize = AtomicUsize::new(0);
/// Where the title goes on after the call of [`LAID_OUT`].
static BACK: AtomicU64 = AtomicU64::new(0);
/// The stub the laying out returns to.
static AFTER: AtomicU64 = AtomicU64::new(0);

/// Before the laying out: it returns to us first.
#[cfg(windows)]
unsafe extern "C" fn before(regs: *mut hayt_loader::callhook::Regs) {
    // SAFETY: the registers the thunk saved, with the return address.
    let regs = unsafe { &mut *regs };
    BACK.store(regs.ret, Ordering::Release);
    regs.ret = AFTER.load(Ordering::Acquire);
}

/// After the laying out, on the one thread that starts the title.
#[cfg(windows)]
unsafe extern "C" fn laid_out(_: u64, back: *mut u64) {
    // SAFETY: the stub's slot for the return address `before` took.
    unsafe { back.write(BACK.load(Ordering::Acquire)) };
    // SAFETY: the image whose code was compared.
    unsafe { make_room(BASE.load(Ordering::Acquire)) };
}

/// Raises the pool's size where the layout is the known one.
///
/// # Safety
/// `base` is an image with the globals above, and nothing uses the pool yet.
unsafe fn make_room(base: usize) {
    // SAFETY: globals of the image, by contract.
    unsafe {
        let long = |at: usize| ((base + at) as *const u64).read_volatile() as usize;
        let bytes = (base + RECORDS_BYTES) as *mut u32;
        let was = bytes.read_volatile();
        match larger((long(RECORDS), was as usize), (long(REGION), long(REGION_BYTES))) {
            Some(now) => {
                bytes.write_volatile(now);
                tracing::info!(
                    "title guards: room for {} draw records, the title's own number is {}",
                    now as usize / RECORD,
                    was as usize / RECORD
                );
            }
            None => tracing::info!("title guards: the draw records' pool stays as the title laid it out"),
        }
    }
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place_room(title: Title) -> Result<(), String> {
    use hayt_loader::callhook;
    // SAFETY: by contract.
    unsafe { title.compare(&[&LAID_OUT]) }?;
    for (at, len) in [(RECORDS, 8), (RECORDS_BYTES, 4), (REGION, 8), (REGION_BYTES, 8)] {
        title.address(at, len)?;
    }
    BASE.store(title.base, Ordering::Release);
    let after = callhook::after_stub(laid_out).map_err(|e| e.to_string())?;
    AFTER.store(after as u64, Ordering::Release);
    // SAFETY: a direct call, compared above, of a function that returns to
    // its caller; no title thread runs yet.
    unsafe { callhook::redirect_call(title.base + LAID_OUT.at, title.base + LAY_OUT, before) }.map_err(|e| e.to_string())
}

/// Memory for a record the pool had no place for: written by the caller and
/// read by nobody. One for each thread, so no two write the same.
/// A record starts at a cache line of it. Found as it runs: Wine's ARM64EC
/// threads give a thread's variables 16 bytes of alignment, whatever their
/// type asks for.
struct Scratch(UnsafeCell<[u8; 2 * LINE]>);
const LINE: usize = 64;
const _: () = assert!(LINE - 1 + RECORD <= size_of::<Scratch>());
thread_local! {
    static SCRATCH: Scratch = const { Scratch(UnsafeCell::new([0; 2 * LINE])) };
}

/// The pool is full: this thread's scratch record. The stub calls it.
extern "system" fn full() -> *mut u8 {
    static REFUSED: AtomicU64 = AtomicU64::new(0);
    let refused = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
    if to_say(refused) {
        tracing::warn!("title guards: no place for {refused} draw records so far; those draws lack textures for a while");
    }
    SCRATCH.with(|scratch| {
        let start = scratch.0.get().cast::<u8>();
        // SAFETY: less than a line into two.
        unsafe { start.add(start.align_offset(LINE)) }
    })
}

/// In place of [`TAKEN`]: the same, after [`full`] and the "none" record's
/// index when rdi, the record, is null.
fn taken_stub(full: usize, none: usize) -> Vec<u8> {
    let mut stub = vec![0x48, 0x85, 0xFF, 0x75, 0]; // test rdi, rdi; jnz behind
    let from = stub.len();
    stub.extend([0x48, 0x83, 0xEC, 0x28, 0x48, 0xB8]); // sub rsp, 28h; mov rax, full
    stub.extend((full as u64).to_le_bytes());
    stub.extend([0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x28]); // call rax; add rsp, 28h
    stub.extend([0x48, 0x89, 0xC7, 0x48, 0xB9]); // mov rdi, rax; mov rcx, none
    stub.extend((none as u64).to_le_bytes());
    stub.extend([0x8B, 0x01]); // mov eax, [rcx]
    stub[from - 1] = (stub.len() - from) as u8;
    stub.extend(TAKEN.bytes); // behind: as the title has it
    stub.push(0xC3); // ret
    stub
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place_full(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&TAKEN]) }?;
    let stub = taken_stub(full as *const () as usize, title.address(NONE, 4)?);
    // SAFETY: whole instructions at the allocator's end, compared above; the
    // stub runs them, and changes besides only registers a call may change
    // and rdi, which the title restores next.
    unsafe { hayt_loader::call_stub(title.base + TAKEN.at, TAKEN.bytes, &stub) }.map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    // The region and the pool as the title lays them out.
    const LAID: (usize, usize) = (0x4EBD_0000, REGION_SEEN);
    const POOL: (usize, usize) = (0x50FD_0000, 20_000 * RECORD);

    #[test]
    fn the_pool_grows_into_the_rest_of_its_region_only() {
        assert_eq!(larger(POOL, LAID), Some(39_000 * 48));
        let near_end = |records: usize, more: usize| (LAID.0 + LAID.1 - records * RECORD - more, POOL.1);
        assert_eq!(larger(near_end(30_000, 7), LAID), Some(30_000 * 48));
        assert_eq!(larger(near_end(20_000, 0), LAID), None);
        assert_eq!(larger((POOL.0, 39_000 * RECORD), LAID), None, "never again, never smaller");
        for size in [REGION_SEEN - 65_536, REGION_SEEN + 1, 2 * REGION_SEEN] {
            assert_eq!(larger(POOL, (LAID.0, size)), None, "{size}");
        }
        for pool in [(0, 0), (POOL.0, 0), (POOL.0, 100), (LAID.0 - 48, POOL.1), (LAID.0 + LAID.1, 48), (usize::MAX - 8, 48)] {
            assert_eq!(larger(pool, LAID), None, "{pool:x?}");
        }
        assert_eq!(larger(POOL, (0, REGION_SEEN)), None);
        assert_eq!(larger(POOL, (usize::MAX - 5, REGION_SEEN)), None);
    }

    #[test]
    fn the_call_is_of_the_function_that_lays_out() {
        let by = i32::from_le_bytes(LAID_OUT.bytes[1..].try_into().unwrap());
        assert_eq!((LAID_OUT.bytes[0], (LAID_OUT.at + 5).wrapping_add_signed(by as isize)), (0xE8, LAY_OUT));
    }

    #[test]
    fn the_stub_ends_as_the_title_does() {
        let stub = taken_stub(1, 2);
        assert!(stub.len() <= 48, "{}", stub.len());
        let end = 5 + stub[4] as usize;
        assert_eq!(&stub[end..end + 5], TAKEN.bytes);
        assert_eq!(stub[end + 5..], [0xC3]);
    }

    #[cfg(windows)]
    #[test]
    fn the_room_is_made_when_the_layout_returns() {
        use crate::title_guards::testing::Image;
        let image = Image::new(&[&LAID_OUT]);
        for (at, value) in [(RECORDS, POOL.0), (REGION, LAID.0), (REGION_BYTES, LAID.1)] {
            image.write(at, &(value as u64).to_le_bytes());
        }
        image.write(RECORDS_BYTES, &[0; 4]);
        // The laying out: mov rax, size's address; mov dword [rax], 20,000 * 48; mov rax, rcx; add rax, [rsp+28h]; ret
        let mut lay_out = vec![0x48, 0xB8];
        lay_out.extend(((image.base + RECORDS_BYTES) as u64).to_le_bytes());
        lay_out.extend([0xC7, 0x00]);
        lay_out.extend((POOL.1 as u32).to_le_bytes());
        lay_out.extend([0x48, 0x89, 0xC8, 0x48, 0x03, 0x44, 0x24, 0x28, 0xC3]);
        image.write(LAY_OUT, &lay_out);
        // sub rsp, 28h; mov qword [rsp+20h], 5; the call; add rsp, 28h; ret
        let before = [0x48, 0x83, 0xEC, 0x28, 0x48, 0xC7, 0x44, 0x24, 0x20, 5, 0, 0, 0];
        image.write(LAID_OUT.at - before.len(), &before);
        image.write(LAID_OUT.at + 5, &[0x48, 0x83, 0xC4, 0x28, 0xC3]);
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { place_room(image.title()) }.unwrap();
        // SAFETY: the code just written, for this signature.
        let start = unsafe {
            std::mem::transmute::<usize, extern "system" fn(usize) -> usize>(image.base + LAID_OUT.at - before.len())
        };
        assert_eq!(start(37), 42, "its arguments, on the stack too, and its answer");
        // SAFETY: written above.
        assert_eq!(unsafe { ((image.base + RECORDS_BYTES) as *const u32).read() }, 39_000 * 48);
        Image::new(&[&LAID_OUT]).refuses_other_code(&[&LAID_OUT], place_room);
    }

    #[cfg(windows)]
    #[test]
    fn a_full_pool_gives_the_none_record_and_a_scratch_of_the_threads_own() {
        use crate::title_guards::testing::Image;
        let image = Image::new(&[&TAKEN]);
        image.write(NONE, &77u32.to_le_bytes());
        // push rsi; push rdi; sub rsp, 28h; mov rsi, rcx; mov rdi, rdx; mov eax, r8d
        let before = [0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCE, 0x48, 0x89, 0xD7, 0x44, 0x89, 0xC0];
        image.write(TAKEN.at - before.len(), &before);
        image.write(TAKEN.at + TAKEN.bytes.len(), &[0x48, 0x83, 0xC4, 0x28, 0x5F, 0x5E, 0xC3]);
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { place_full(image.title()) }.unwrap();
        // SAFETY: the code just written, for this signature.
        let take = unsafe {
            std::mem::transmute::<usize, extern "system" fn(*mut u32, usize, u32) -> usize>(
                image.base + TAKEN.at - before.len(),
            )
        };
        let mut index = 0;
        assert_eq!((take(&mut index, 0x1234_5678_9ABC, 5), index), (0x1234_5678_9ABC, 5));
        let here = take(&mut index, 0, 0xDEAD);
        assert_eq!((here % 64, index), (0, 77));
        let there = std::thread::scope(|s| s.spawn(|| (take(&mut 0, 0, 0), take(&mut 0, 0, 0))).join().unwrap());
        assert_eq!(there.0, there.1);
        assert_ne!(here, there.0);
        Image::new(&[&TAKEN]).refuses_other_code(&[&TAKEN], place_full);
    }
}
