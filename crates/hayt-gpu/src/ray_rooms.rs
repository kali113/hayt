//! Ray tracing only inside rooms (`HAYT_RAYS_INDOORS=1`; set by the chip when it is not set, see `hayt_core::run_config`).
//!
//! Out of doors every Metal ray query gets the empty top level, so its rays miss at once: the light and reflections there
//! are what the title shows where a ray finds nothing. The structures are still built, so the first frame in a room has
//! them whole. Rooms are told by two numbers of the title's own: the interior the camera is in, and which of its rooms.
//! They are only read, and only where the title's own instructions that use them name the same two places.
//!
//! What the title's own programs walk themselves (`HAYT_BVH_BUILDER`) is left alone.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

use std::sync::atomic::{AtomicBool, Ordering};

/// The interior the camera is in: a `u64`, 0 out of doors. Only compared with 0.
const INTERIOR: usize = 0x09F1_48D8;
/// The room of it: an `i32`, -1 out of doors, 0 at a doorway.
const ROOM: usize = 0x09E5_813C;
const LAST_ROOM: i32 = 30;
/// How long the camera is out of doors before the rays go (a doorway is crossed more than once).
const OFF_AFTER_MS: u64 = 500;

/// An instruction that names one of the two: where, its first bytes, its length, and what its displacement reaches.
struct Names {
    at: usize,
    op: &'static [u8],
    len: usize,
    to: usize,
}

const NAMES: [Names; 6] = [
    Names { at: 0x4E_5AA0, op: &[0x48, 0x89, 0x0D], len: 7, to: INTERIOR },
    Names { at: 0x4E_5AA7, op: &[0x89, 0x15], len: 6, to: ROOM },
    Names { at: 0x51A_1124, op: &[0x48, 0x8B, 0x15], len: 7, to: INTERIOR },
    Names { at: 0x51A_1137, op: &[0x44, 0x8B, 0x05], len: 7, to: ROOM },
    Names { at: 0x266_7F50, op: &[0x48, 0xC7, 0x05], len: 11, to: INTERIOR },
    Names { at: 0x266_7F5B, op: &[0xC7, 0x05], len: 10, to: ROOM },
];

impl Names {
    fn holds(&self, image: &[u8]) -> bool {
        let Some(code) = image.get(self.at..self.at + self.len) else { return false };
        let Some(&[a, b, c, d]) = code.get(self.op.len()..self.op.len() + 4) else { return false };
        code.starts_with(self.op) && (self.at + self.len).wrapping_add_signed(i32::from_le_bytes([a, b, c, d]) as isize) == self.to
    }
}

fn known(image: &[u8]) -> bool {
    image.len() >= INTERIOR + 8 && NAMES.iter().all(|n| n.holds(image))
}

fn in_a_room(interior: u64, room: i32) -> bool {
    interior != 0 && (0..=LAST_ROOM).contains(&room)
}

/// The rays go at once when the camera comes into a room, and stop [`OFF_AFTER_MS`] after it is out of the last.
#[derive(Default)]
struct Door {
    rays: bool,
    out_since: Option<u64>,
}

impl Door {
    /// Whether the rays go, at `now` (ms).
    fn step(&mut self, inside: bool, now: u64) -> bool {
        if inside {
            self.rays = true;
            self.out_since = None;
        } else if self.rays && now.saturating_sub(*self.out_since.get_or_insert(now)) >= OFF_AFTER_MS {
            self.rays = false;
            self.out_since = None;
        }
        self.rays
    }
}

/// Every ray query gets the empty top level now.
static MISSING: AtomicBool = AtomicBool::new(false);

/// Whether every ray query gets the empty top level now.
pub(crate) fn missing() -> bool {
    MISSING.load(Ordering::Acquire)
}

#[cfg(windows)]
mod watch {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    /// The title's image once its code is known (0: this is off).
    static BASE: AtomicUsize = AtomicUsize::new(0);
    static DOOR: Mutex<Door> = Mutex::new(Door { rays: false, out_since: None });

    /// Rays only in rooms from here on, where `HAYT_RAYS_INDOORS=1` and Metal traces.
    ///
    /// # Safety
    /// `base` is the mapped title image of `size` bytes, which stays mapped.
    pub unsafe fn install(base: usize, size: usize) {
        let is = |name: &str, on: &str| std::env::var(name).is_ok_and(|v| v.trim() == on);
        if !is("HAYT_RAYS_INDOORS", "1") || !(is("HAYT_METAL_RT", "only") || is("HAYT_METAL_RT", "1")) {
            return;
        }
        // SAFETY: the mapped image, by the contract; only read, and not kept.
        if !known(unsafe { std::slice::from_raw_parts(base as *const u8, size) }) {
            println!("rays           everywhere: the code that names the camera's room is not the one known");
            return;
        }
        BASE.store(base, Ordering::Release);
        println!("rays           only inside rooms (HAYT_RAYS_INDOORS=0: everywhere)");
    }

    /// Once a frame, before it is shown.
    pub(crate) fn tick() {
        let base = BASE.load(Ordering::Acquire);
        if base == 0 {
            return;
        }
        // SAFETY: two aligned places in the title's data, which is mapped as long as the process runs. The title writes
        // them from its own threads, so they are read as atomics.
        let (interior, room) = unsafe {
            (
                std::sync::atomic::AtomicU64::from_ptr((base + INTERIOR) as *mut u64).load(Ordering::Relaxed),
                std::sync::atomic::AtomicI32::from_ptr((base + ROOM) as *mut i32).load(Ordering::Relaxed),
            )
        };
        static START: OnceLock<Instant> = OnceLock::new();
        let now = START.get_or_init(Instant::now).elapsed().as_millis() as u64;
        let rays = DOOR.lock().unwrap_or_else(|e| e.into_inner()).step(in_a_room(interior, room), now);
        if MISSING.swap(!rays, Ordering::AcqRel) == rays {
            // What the heaps' slots name is looked up again.
            crate::metal::rt::tops_changed();
            tracing::debug!(rays, room, "rays indoors: switched");
        }
    }
}
#[cfg(windows)]
pub use watch::install;
#[cfg(windows)]
pub(crate) use watch::tick;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_room_needs_an_interior_and_a_number_that_is_one() {
        for (interior, room, inside) in [(0, -1, false), (0, 1, false), (5, -1, false), (5, 0, true), (5, 30, true), (5, 31, false)] {
            assert_eq!(in_a_room(interior, room), inside, "{interior} {room}");
        }
    }

    #[test]
    fn rays_go_at_once_and_stop_only_after_a_while_outside() {
        let mut door = Door::default();
        assert!(!door.step(false, 0));
        assert!(!door.step(false, 9_000), "never inside: no rays");
        assert!(door.step(true, 9_001));
        assert!(door.step(false, 9_100) && door.step(false, 9_599));
        assert!(door.step(true, 9_600) && door.step(false, 9_700), "back inside: it starts over");
        assert!(door.step(false, 10_199));
        assert!(!door.step(false, 10_200));
    }

    #[test]
    fn an_instruction_must_name_the_place() {
        let of = |n: &Names| {
            let mut image = vec![0u8; n.at + n.len];
            image[n.at..n.at + n.op.len()].copy_from_slice(n.op);
            let to = (n.to as i64 - (n.at + n.len) as i64) as i32;
            image[n.at + n.op.len()..n.at + n.op.len() + 4].copy_from_slice(&to.to_le_bytes());
            image
        };
        for n in &NAMES {
            let mut image = of(n);
            assert!(n.holds(&image), "{:#x}", n.at);
            image[n.at + n.op.len()] ^= 4;
            assert!(!n.holds(&image));
            assert!(!n.holds(&image[..n.at + 3]), "cut short");
        }
        assert_eq!((INTERIOR % 8, ROOM % 4), (0, 0));
    }
}
