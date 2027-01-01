//! A place the title's scripts name again and again, but not in every frame, stays named in between (always on).
//!
//! The title loads the world around a few viewpoints: the camera's, and places its scripts name, taken over once a
//! frame by [`TAKE`]. Such a place counts for the one frame it was named in. One script names its place, some 300 m
//! from the player, every 0.4 s and for a single frame each time: measured elsewhere, the things there went to their
//! finest level and back each time, 45 to 60 MiB loaded and given up again in that beat.
//!
//! So a place that comes back at least once within [`HOLD`] is named by us in the frames its script leaves out, until
//! [`HOLD`] after the script named it last. A place named once, one named in every frame and one that moves are left to
//! the title. Two of the table's places always stay free for its own cameras.
//!
//! Both functions are compared byte for byte first; nothing is written where one differs.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

use std::time::{Duration, Instant};

/// Takes the places the scripts named into the table, once a frame: no arguments; push r14, rsi, rdi, rbx;
/// sub rsp, 0x38.
#[cfg(windows)]
const TAKE: usize = 0x275_FFE0;
#[cfg(windows)]
const TAKE_ENTRY: [u8; 9] = [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x38];
/// Names one: rcx the place (four floats, on 16 bytes), edx its number; push rsi; sub rsp, 0x7D0.
#[cfg(windows)]
const NAME: usize = 0x276_0050;
#[cfg(windows)]
const NAME_ENTRY: [u8; 8] = [0x56, 0x48, 0x81, 0xEC, 0xD0, 0x07, 0x00, 0x00];
/// How many viewpoints the table has now, of [`ROOM`].
#[cfg(windows)]
const HELD: usize = 0xAB5_6FA4;
#[cfg(windows)]
const ROOM: u32 = 6;
#[cfg(windows)]
const SPARE: u32 = 2;
/// What the scripts named since the last frame: how many, and the first of them (four floats, then the number).
#[cfg(windows)]
const NAMED: usize = 0xAB5_9DD4;
#[cfg(windows)]
const QUEUE: usize = 0xAB5_9DE0;
#[cfg(windows)]
const STEP: usize = 0x7B0;

/// So long a place may be left out and still be the same wish.
const HOLD: Duration = Duration::from_secs(1);
/// Places remembered. (One that moves takes a new one every frame.)
const MANY: usize = 256;
/// Nearer than this, in metres along each axis, is the same place.
const SAME: f32 = 0.1;

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Place([f32; 4]);

struct Known {
    place: Place,
    number: u32,
    last: Instant,
    /// Not named in the frame before this one.
    missed: bool,
    /// It was left out and came back: kept from then on.
    returns: bool,
}

impl Known {
    fn is(&self, place: &Place, number: u32) -> bool {
        self.number == number && self.place.0[..3].iter().zip(&place.0[..3]).all(|(a, b)| (a - b).abs() < SAME)
    }
}

struct Places(Vec<Known>);

impl Places {
    /// One frame: what the scripts named in it, and what is to be named beside that.
    fn frame(&mut self, named: &[(Place, u32)], now: Instant) -> Vec<(Place, u32)> {
        self.0.retain(|known| now.saturating_duration_since(known.last) <= HOLD);
        for known in &mut self.0 {
            let Some((place, _)) = named.iter().find(|(place, number)| known.is(place, *number)) else {
                known.missed = true;
                continue;
            };
            known.returns |= known.missed;
            (known.place, known.last, known.missed) = (*place, now, false);
        }
        for &(place, number) in named {
            if !self.0.iter().any(|known| known.is(&place, number)) {
                if self.0.len() == MANY {
                    let oldest = (0..MANY).min_by_key(|&i| (self.0[i].returns, self.0[i].last)).unwrap_or(0);
                    self.0.swap_remove(oldest);
                }
                self.0.push(Known { place, number, last: now, missed: false, returns: false });
            }
        }
        self.0.iter().filter(|known| known.returns && known.missed).map(|known| (known.place, known.number)).collect()
    }
}

/// # Safety
/// `base` is the mapped title image of `size` bytes; no title thread runs yet.
#[cfg(windows)]
pub(super) unsafe fn install(base: usize, size: usize) {
    // SAFETY: by contract.
    match unsafe { site::place(base, size) } {
        Ok(()) => println!("steady areas   places the scripts name now and then stay named in between"),
        Err(why) => println!("steady areas   left as the title has them: {why}"),
    }
}

#[cfg(windows)]
mod site {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

    static BASE: AtomicUsize = AtomicUsize::new(0);
    static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
    static PLACES: Mutex<Places> = Mutex::new(Places(Vec::new()));

    /// In place of [`TAKE`].
    extern "system" fn take() {
        let base = BASE.load(Ordering::Acquire);
        // SAFETY: the title's own globals, read on the thread and at the moment it reads them itself; no more
        // entries than it has room for.
        let named: Vec<(Place, u32)> = unsafe {
            // Acquire: the entries read next are those the count speaks of.
            let many = AtomicU32::from_ptr((base + NAMED) as *mut u32).load(Ordering::Acquire).min(ROOM) as usize;
            (0..many)
                .map(|i| base + QUEUE + i * STEP)
                .map(|at| ((at as *const Place).read_unaligned(), ((at + 16) as *const u32).read_unaligned()))
                .collect()
        };
        // SAFETY: stored before the first call can come here; the function has no arguments.
        unsafe { std::mem::transmute::<usize, extern "system" fn()>(ORIGINAL.load(Ordering::Acquire))() };
        let kept = PLACES.lock().unwrap_or_else(|e| e.into_inner()).frame(&named, Instant::now());
        for (place, number) in kept {
            // SAFETY: as above; the function takes these arguments, and the table has room.
            unsafe {
                if ((base + HELD) as *const u32).read_volatile() >= ROOM - SPARE {
                    break;
                }
                std::mem::transmute::<usize, extern "system" fn(*const Place, u32)>(base + NAME)(&place, number);
            }
        }
    }

    /// # Safety
    /// As [`super::install`].
    pub(super) unsafe fn place(base: usize, size: usize) -> Result<(), String> {
        if QUEUE + ROOM as usize * STEP > size {
            return Err("the image is smaller than expected".to_owned());
        }
        // SAFETY: inside the mapped image, whose size was compared above.
        if unsafe { ((base + NAME) as *const [u8; NAME_ENTRY.len()]).read_unaligned() } != NAME_ENTRY {
            return Err(format!("title+{NAME:#x} is not the function expected"));
        }
        BASE.store(base, Ordering::Release);
        // SAFETY: by contract; the bytes are compared, they are whole instructions, and `take` has the function's
        // signature.
        unsafe { hayt_loader::detour(base + TAKE, &TAKE_ENTRY, &[], take as *const () as usize, &ORIGINAL) }
            .map_err(|e| e.to_string())
    }

    /// Which instructions touch the title's memory: x86's order must stay (`order_probe.rs`).
    #[cfg(all(test, target_arch = "arm64ec"))]
    mod order_tests {
        use super::*;
        use crate::order_probe::Shared;

        extern "system" fn title() {}

        #[test]
        fn the_number_of_named_places_is_read_with_acquire() {
            let shared = Shared::new(1);
            BASE.store(shared.at.wrapping_sub(NAMED), Ordering::Release);
            ORIGINAL.store(title as *const () as usize, Ordering::Release);
            // The count says how many entries lie behind it; they are read behind it.
            shared.assert_x86_order(1, || take());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FAR: (Place, u32) = (Place([-1151.5, 394.7, -2.3, 0.0]), 0);
    const TICK: Duration = Duration::from_millis(25);

    /// Runs `frames` frames of 25 ms; `named` says what the scripts name in each. Gives back in how many something was kept.
    fn run(places: &mut Places, from: Instant, frames: u32, mut named: impl FnMut(u32) -> Vec<(Place, u32)>) -> Vec<u32> {
        (0..frames).filter(|&i| !places.frame(&named(i), from + TICK * i).is_empty()).collect()
    }

    #[test]
    fn a_place_named_every_sixteenth_frame_is_there_in_all_of_them() {
        let mut places = Places(Vec::new());
        let kept = run(&mut places, Instant::now(), 100, |i| if i % 16 == 0 { vec![FAR] } else { vec![] });
        // (It is known to come back from the second time on.)
        assert_eq!(kept, (17..100).filter(|i| i % 16 != 0).collect::<Vec<_>>());
    }

    #[test]
    fn it_is_let_go_a_second_after_the_last_time() {
        let mut places = Places(Vec::new());
        let kept = run(&mut places, Instant::now(), 200, |i| if i == 0 || i == 16 { vec![FAR] } else { vec![] });
        assert_eq!(kept, (17..=56).collect::<Vec<_>>());
        assert!(places.0.is_empty());
    }

    #[test]
    fn a_place_named_once_or_always_or_too_seldom_is_left_alone() {
        let now = Instant::now();
        assert!(run(&mut Places(Vec::new()), now, 100, |i| if i == 3 { vec![FAR] } else { vec![] }).is_empty());
        assert!(run(&mut Places(Vec::new()), now, 100, |_| vec![FAR]).is_empty());
        assert!(run(&mut Places(Vec::new()), now, 400, |i| if i % 50 == 0 { vec![FAR] } else { vec![] }).is_empty());
    }

    #[test]
    fn a_place_that_moves_is_left_alone_and_takes_no_more_than_its_room() {
        let mut places = Places(Vec::new());
        let start = Instant::now();
        for i in 0..5000 {
            let moving = (Place([i as f32, 0.0, 0.0, 0.0]), 1);
            assert!(places.frame(&[moving], start + Duration::from_millis(1) * i).is_empty());
            assert!(places.0.len() <= MANY);
        }
    }

    #[test]
    fn the_number_tells_two_wishes_at_one_place_apart() {
        let mut places = Places(Vec::new());
        let kept = run(&mut places, Instant::now(), 60, |i| if i % 16 == 0 { vec![(FAR.0, i / 16)] } else { vec![] });
        assert!(kept.is_empty());
    }
}
