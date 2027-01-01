//! Two guards of the title's loading.
//!
//! - Eight load workers run one phase over the same pool at once. Its bitset
//!   and table updates are not atomic, and one worker could free what
//!   another still read. The phase now runs for one worker at a time.
//! - The loading screen can upload constants before the ring they go into is
//!   made: the upload takes its space from an empty pool, and the title
//!   stops. Such an upload is left for the next frame.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, Once, PoisonError};

use super::Site;
#[cfg(windows)]
use super::Title;

/// `phase(index)`: push r15, r14, r13, r12, rsi, rdi, rbp, rbx; sub rsp, 48h.
const POOL_PHASE: Site = Site {
    at: 0x524_7960,
    bytes: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x48],
};
/// `upload(context, table, buffer)`: push r14, rsi, rdi, rbp, rbx; sub rsp, 70h.
const EARLY_UPLOAD: Site =
    Site { at: 0x4E3_10F0, bytes: &[0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x70] };
/// The ring's base and state, each 0 until it is made.
const RING: [usize; 2] = [0x77A_E318, 0x77A_E348];

static POOL_PHASE_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static ONE_WORKER: Mutex<()> = Mutex::new(());
thread_local! {
    /// This thread is in the phase already (it called itself): no second lock.
    static IN_PHASE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// In place of the phase.
extern "system" fn pool_phase(index: u32) {
    // SAFETY: stored before the detour was placed: the phase as it was.
    let original: extern "system" fn(u32) = unsafe { std::mem::transmute(POOL_PHASE_ORIGINAL.load(Ordering::Acquire)) };
    if IN_PHASE.get() {
        return original(index);
    }
    let _one = ONE_WORKER.lock().unwrap_or_else(PoisonError::into_inner);
    IN_PHASE.set(true);
    original(index);
    IN_PHASE.set(false);
}

/// Tests that place hooks or set the statics above take turns.
#[cfg(test)]
static TEST_TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
static EARLY_UPLOAD_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static RING_AT: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
/// Both were seen set (the ring stays made).
static RING_MADE: AtomicBool = AtomicBool::new(false);

/// In place of the upload.
extern "system" fn early_upload(context: usize, table: usize, buffer: usize) -> usize {
    static SAID: Once = Once::new();
    // SAFETY: stored before the detour was placed: the upload as it was.
    let original: extern "system" fn(usize, usize, usize) -> usize =
        unsafe { std::mem::transmute(EARLY_UPLOAD_ORIGINAL.load(Ordering::Acquire)) };
    // With a table and no buffer it takes space from the ring.
    if table != 0 && buffer == 0 && !RING_MADE.load(Ordering::Acquire) {
        // The thread that makes the ring writes them: acquire, as the title's x86 loads are.
        // SAFETY: two aligned words of the title's image, read only.
        let made = RING_AT.iter().all(|at| unsafe { AtomicU64::from_ptr(at.load(Ordering::Relaxed) as *mut u64) }.load(Ordering::Acquire) != 0);
        if !made {
            SAID.call_once(|| tracing::info!("title guards: constants uploaded before their ring is made wait a frame"));
            return 0;
        }
        RING_MADE.store(true, Ordering::Release);
    }
    original(context, table, buffer)
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place_pool_phase(title: Title) -> Result<(), String> {
    // SAFETY: whole instructions of the function's entry with no relative
    // operand, compared; the hook has its signature.
    unsafe {
        title.compare(&[&POOL_PHASE])?;
        let hook = pool_phase as *const () as usize;
        hayt_loader::detour(title.base + POOL_PHASE.at, POOL_PHASE.bytes, &[], hook, &POOL_PHASE_ORIGINAL)
    }
    .map_err(|e| e.to_string())
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place_early_upload(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&EARLY_UPLOAD]) }?;
    for (at, rva) in RING_AT.iter().zip(RING) {
        at.store(title.address(rva, 8)?, Ordering::Relaxed);
    }
    // SAFETY: as in `place_pool_phase`.
    unsafe {
        let hook = early_upload as *const () as usize;
        hayt_loader::detour(title.base + EARLY_UPLOAD.at, EARLY_UPLOAD.bytes, &[], hook, &EARLY_UPLOAD_ORIGINAL)
    }
    .map_err(|e| e.to_string())
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use crate::title_guards::testing::Image;
    use std::sync::atomic::{AtomicU32, Ordering::SeqCst};

    /// The end of a function that began as `entry` does (its pushes, then
    /// `sub rsp`): a call of `inner` with the arguments as they came.
    fn rest(inner: usize, stack: u8, pops: &[u8]) -> Vec<u8> {
        let mut code = vec![0x48, 0xB8]; // mov rax, inner
        code.extend((inner as u64).to_le_bytes());
        code.extend([0xFF, 0xD0, 0x48, 0x83, 0xC4, stack]); // call rax; add rsp, stack
        code.extend(pops);
        code.push(0xC3);
        code
    }

    static INSIDE: AtomicU32 = AtomicU32::new(0);
    static MOST: AtomicU32 = AtomicU32::new(0);
    static PHASE_AT: AtomicUsize = AtomicUsize::new(0);

    extern "system" fn work(index: u32) {
        if index == 100 {
            // SAFETY: the phase in the test's image: a worker that calls it again.
            unsafe { std::mem::transmute::<usize, extern "system" fn(u32)>(PHASE_AT.load(SeqCst))(1) };
            return;
        }
        MOST.fetch_max(INSIDE.fetch_add(1, SeqCst) + 1, SeqCst);
        std::thread::sleep(std::time::Duration::from_millis(5));
        INSIDE.fetch_sub(1, SeqCst);
    }

    #[test]
    fn the_phase_runs_for_one_worker_at_a_time() {
        let image = Image::new(&[&POOL_PHASE]);
        let pops = [0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F];
        image.write(POOL_PHASE.at + POOL_PHASE.bytes.len(), &rest(work as *const () as usize, 0x48, &pops));
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { place_pool_phase(image.title()) }.unwrap();
        PHASE_AT.store(image.base + POOL_PHASE.at, SeqCst);
        // SAFETY: the function above, for this signature.
        let phase = unsafe { std::mem::transmute::<usize, extern "system" fn(u32)>(image.base + POOL_PHASE.at) };
        std::thread::scope(|s| {
            for n in 0..8 {
                s.spawn(move || phase(if n == 0 { 100 } else { n }));
            }
        });
        assert_eq!(MOST.load(SeqCst), 1);
    }

    extern "system" fn uploaded(context: usize, table: usize, buffer: usize) -> usize {
        context * 100 + table * 10 + buffer
    }

    #[test]
    fn an_upload_waits_for_the_ring_alone() {
        let _turn = super::TEST_TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let image = Image::new(&[&EARLY_UPLOAD]);
        image.write(
            EARLY_UPLOAD.at + EARLY_UPLOAD.bytes.len(),
            &rest(uploaded as *const () as usize, 0x70, &[0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5E]),
        );
        for at in RING {
            image.write(at, &[0; 8]);
        }
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { place_early_upload(image.title()) }.unwrap();
        // SAFETY: the function above, for this signature.
        let upload = unsafe {
            std::mem::transmute::<usize, extern "system" fn(usize, usize, usize) -> usize>(image.base + EARLY_UPLOAD.at)
        };
        assert_eq!((upload(1, 2, 0), upload(1, 2, 3), upload(1, 0, 0)), (0, 123, 100));
        image.write(RING[0], &[1]);
        assert_eq!(upload(1, 2, 0), 0, "half made");
        image.write(RING[1], &[1]);
        assert_eq!(upload(1, 2, 0), 120);
    }

    #[test]
    fn other_code_is_left_as_it_is() {
        Image::new(&[&POOL_PHASE]).refuses_other_code(&[&POOL_PHASE], place_pool_phase);
        Image::new(&[&EARLY_UPLOAD]).refuses_other_code(&[&EARLY_UPLOAD], place_early_upload);
    }
}

/// Which instructions touch the title's memory: x86's order must stay (`order_probe.rs`).
#[cfg(all(test, windows, target_arch = "arm64ec"))]
mod order_tests {
    use super::*;
    use crate::order_probe::Shared;

    extern "system" fn upload(_: usize, _: usize, _: usize) -> usize {
        1
    }

    #[test]
    fn the_ring_s_two_words_are_read_with_acquire() {
        let _turn = TEST_TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let shared = Shared::new(1);
        for (n, at) in RING_AT.iter().enumerate() {
            // SAFETY: committed memory of ours.
            unsafe { ((shared.at + 64 * n) as *mut u64).write(1) };
            at.store(shared.at + 64 * n, Ordering::Relaxed);
        }
        EARLY_UPLOAD_ORIGINAL.store(upload as *const () as usize, Ordering::Release);
        RING_MADE.store(false, Ordering::Release);
        shared.assert_x86_order(2, || assert_eq!(early_upload(1, 1, 0), 1));
        RING_MADE.store(false, Ordering::Release);
    }
}
