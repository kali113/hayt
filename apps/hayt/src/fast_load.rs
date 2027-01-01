//! `HAYT_FAST_LOAD` (on unless `0`): shorter waits while the title loads.
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//!
//! Two changes, for loads alone. The title has at most 1024 files under way at once; here 1984. And the thread that
//! draws a loading screen asks a function whether to wait before the next picture: it now waits until 1/60 s after the
//! last one and no longer. Menus and the running world keep the title's own answer.
//!
//! The function's first bytes and a hash of more of it are compared first; another build stays as it is.
//! [`in_world`] tells `hayt_hle::modules::load_ahead` when a load is over.

use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// `mov r12d, 1024`: files under way at once.
const FILES_AT: usize = 0x544_2D78;
const FILES: [u8; 6] = [0x41, 0xBC, 0x00, 0x04, 0x00, 0x00];
const MORE_FILES: [u8; 6] = [0x41, 0xBC, 0xC0, 0x07, 0x00, 0x00];

/// Whether the loading screen waits, `() -> u8`: three pushes and `sub rsp, 40h`.
const WAITS_AT: usize = 0x12_0530;
const WAITS_ENTRY: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x40];
/// The start of the BLAKE3 of its first bytes, up to a read of the thread's block, which the loader changes.
const WAITS_LEN: usize = 19;
const WAITS_HASH: [u8; 8] = [0x60, 0xF9, 0x8B, 0x36, 0x0C, 0xD4, 0xE8, 0x97];

/// A menu of the title's is open, `u8`.
const FRONTEND: usize = 0x984_8C01;
/// The loading screen shown, `u32`; 0 without one.
const SCREEN: usize = 0x745_3ED0;
/// The player, a pointer.
const PLAYER: usize = 0xAB5_6E38;

const PICTURE: Duration = Duration::from_nanos(16_600_000);
const PAUSE: Duration = Duration::from_micros(100);

static BASE: AtomicUsize = AtomicUsize::new(0);
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// When the last picture was let through, in nanoseconds since the first question; 0 before it.
static DRAWN: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
struct State {
    menu: bool,
    screen: bool,
    player: bool,
}

impl State {
    /// A load without a menu, in which nobody waits for a press of a button.
    fn loads(self) -> bool {
        !self.menu && (self.screen || !self.player)
    }

    fn plays(self) -> bool {
        !self.menu && !self.screen && self.player
    }

    fn now() -> Option<Self> {
        let base = BASE.load(Ordering::Acquire);
        // SAFETY: `install` stored the base of an image that holds all three; aligned numbers of the title's.
        (base != 0).then(|| unsafe { Self::at(base + FRONTEND, base + SCREEN, base + PLAYER) })
    }

    /// Other threads of the title's write the three: acquire, as its x86 loads are.
    ///
    /// # Safety
    /// Three words of the title's, aligned.
    unsafe fn at(menu: usize, screen: usize, player: usize) -> Self {
        // SAFETY: by contract.
        unsafe {
            Self {
                menu: AtomicU8::from_ptr(menu as *mut u8).load(Ordering::Acquire) != 0,
                screen: AtomicU32::from_ptr(screen as *mut u32).load(Ordering::Acquire) != 0,
                player: AtomicUsize::from_ptr(player as *mut usize).load(Ordering::Acquire) != 0,
            }
        }
    }
}

/// The player stands in the world: no menu and no loading screen.
pub fn in_world() -> bool {
    State::now().is_some_and(State::plays)
}

/// Whether the next picture is due at `now`; then it counts as drawn.
fn due(drawn: &AtomicU64, now: u64) -> bool {
    let last = drawn.load(Ordering::Relaxed);
    let due = last == 0 || now.saturating_sub(last) >= PICTURE.as_nanos() as u64;
    if due {
        drawn.store(now.max(1), Ordering::Relaxed);
    }
    due
}

extern "system" fn waits() -> u8 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    if !State::now().is_some_and(State::loads) {
        // SAFETY: the detour stored the title's function, of this signature, before the first call came here.
        let original: extern "system" fn() -> u8 = unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
        return original();
    }
    if due(&DRAWN, START.get_or_init(Instant::now).elapsed().as_nanos() as u64) {
        return 0;
    }
    std::thread::sleep(PAUSE);
    1
}

/// Whether the image is the build these places are for.
fn known(image: &[u8]) -> bool {
    image.len() >= PLAYER + 8
        && image[FILES_AT..].starts_with(&FILES)
        && image[WAITS_AT..].starts_with(&WAITS_ENTRY)
        && blake3::hash(&image[WAITS_AT..WAITS_AT + WAITS_LEN]).as_bytes().starts_with(&WAITS_HASH)
}

/// Whether [`in_world`] knows this build.
///
/// # Safety
/// The title's image is mapped at `base` for `size` bytes and stays mapped; no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn install(base: usize, size: usize) -> bool {
    // SAFETY: by contract.
    if !known(unsafe { std::slice::from_raw_parts(base as *const u8, size) }) {
        tracing::warn!("HAYT_FAST_LOAD: the title's code is not the code known; nothing placed");
        return false;
    }
    BASE.store(base, Ordering::Release);
    if std::env::var_os("HAYT_FAST_LOAD").is_some_and(|value| value == "0") {
        return true;
    }
    // SAFETY: one whole instruction for another of its length, and no title thread yet.
    let files = unsafe { hayt_loader::patch(base + FILES_AT, &FILES, &MORE_FILES) };
    // SAFETY: whole instructions at a function's entry, a hook of its signature, and no title thread yet.
    let waits =
        unsafe { hayt_loader::detour(base + WAITS_AT, &WAITS_ENTRY, &[], waits as *const () as usize, &ORIGINAL) };
    match files.and(waits) {
        Ok(()) => println!("fast load      1984 files at once, loading screens at 60 Hz"),
        Err(e) => tracing::warn!("HAYT_FAST_LOAD: not everything placed: {e}"),
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_number_of_files_changes() {
        let number = |code: [u8; 6]| u32::from_le_bytes(code[2..].try_into().unwrap());
        assert_eq!(FILES[..2], MORE_FILES[..2]);
        assert_eq!((number(FILES), number(MORE_FILES)), (1024, 1984));
    }

    #[test]
    fn menus_and_the_world_are_no_load() {
        let state = |menu, screen, player| {
            let state = State { menu, screen, player };
            (state.loads(), state.plays())
        };
        assert_eq!(state(false, false, false), (true, false), "the start");
        assert_eq!(state(true, false, false), (false, false), "the first menu");
        assert_eq!(state(true, true, true), (false, false), "a menu over a loading screen");
        assert_eq!(state(false, true, true), (true, false), "a load");
        assert_eq!(state(false, false, true), (false, true), "the world");
        assert_eq!(state(true, false, true), (false, false), "paused");
    }

    #[test]
    fn a_picture_is_due_sixty_times_a_second() {
        let drawn = AtomicU64::new(0);
        assert!(due(&drawn, 0), "the first");
        let pictures = (1..=10_000u64).filter(|tenth_ms| due(&drawn, tenth_ms * 100_000)).count();
        assert!((59..=60).contains(&pictures), "{pictures}");
    }

    #[test]
    fn another_build_is_not_known() {
        assert!(!known(&[]));
        let mut image = vec![0; PLAYER + 8];
        assert!(!known(&image));
        image[FILES_AT..FILES_AT + 6].copy_from_slice(&FILES);
        image[WAITS_AT..WAITS_AT + 7].copy_from_slice(&WAITS_ENTRY);
        assert!(!known(&image), "the rest of the function differs");
    }

    #[test]
    fn nothing_is_known_before_the_image() {
        assert!(!in_world());
    }
}

/// Which instructions touch the title's memory: x86's order must stay (`order_probe.rs`).
#[cfg(all(test, windows, target_arch = "arm64ec"))]
mod order_tests {
    use super::*;
    use crate::order_probe::Shared;

    #[test]
    fn the_three_flags_are_read_with_acquire() {
        let shared = Shared::new(1);
        // SAFETY: committed, aligned memory of ours.
        shared.assert_x86_order(3, || assert!(!unsafe { State::at(shared.at, shared.at + 64, shared.at + 128) }.menu));
    }
}
