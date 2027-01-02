//! What the title does once a frame by a fixed amount, as if every frame were
//! a thirtieth of a second, made to follow the time that passed. For the
//! supported build only. Adapted from Tequila 2.0.0 (GPL-3.0-or-later; see
//! NOTICE), which has the places and the method from EngineHook.
//!
//! - Rain drops on wet surfaces: one program of the card takes a fifth of them
//!   away each time it runs, so at 120 frames a second a drop is gone in a
//!   quarter of its time. It now runs 30 times a second
//!   (`HAYT_DROP_FADE_FIX`).
//! - Things fading in and out as they load: a fixed part of 255 a frame, so a
//!   fade becomes a pop. The part follows the frame's time
//!   (`HAYT_FADE_TIME_FIX`).
//! - The frame rate told to the title's scripts: they may hear the frame
//!   limit, or 1,000 without one, and wait that much too long. They hear 60 at
//!   most (`HAYT_SCRIPT_RATE_FIX`).
//!
//! All on; `0` leaves one out. At 30 frames a second and below the title's own
//! numbers come out.

use std::sync::atomic::AtomicU32;
#[cfg(windows)]
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
#[cfg(windows)]
use std::sync::{Mutex, PoisonError};
#[cfg(windows)]
use std::time::Instant;

/// Code of the title: its offset in the image, and its bytes there.
#[derive(Clone, Copy)]
struct Place {
    at: usize,
    bytes: &'static [u8],
}

const fn place(at: usize, bytes: &'static [u8]) -> Place {
    Place { at, bytes }
}

/// A frame of the title's, at 30 a second.
const TITLE_FRAME: f32 = 1.0 / 30.0;

// ---- Rain drops ----

const RUN: Place = place(0x15B_4D88, &[0xE8, 0x13, 0x67, 0xFE, 0x01]);
const RUN_TITLE: usize = 0x359_B4A0;
/// The start of the title's function: whether the drops are on, whether their
/// texture is there, whether the game stands, and the note that it ran or not.
const ASKS: Place = place(
    0x359_B4A7,
    &[
        0x80, 0x3D, 0x1A, 0x44, 0x1D, 0x05, 0x01, 0x75, 0x13, // cmp byte [on], 1; jne
        0x48, 0x83, 0x3D, 0x98, 0x3D, 0x1D, 0x05, 0x00, 0x74, 0x09, // cmp qword [texture], 0; je
        0x80, 0x3D, 0x8B, 0x44, 0x1D, 0x05, 0x01, 0x75, 0x0F, // cmp byte [stands], 1; jne
        0xC6, 0x05, 0x76, 0x44, 0x1D, 0x05, 0x00, // mov byte [ran], 0
    ],
);
const ON: usize = 0x876_F8C8;
const TEXTURE: usize = 0x876_F250;
const STANDS: usize = 0x876_F94C;
const RAN: usize = 0x876_F940;
/// `mov eax, [fresh]`: how long the textures are still filled anew. The title
/// counts it down to -1 and has the program fill them while it is not.
const COUNTS: Place = place(0xC5_727A, &[0x8B, 0x05, 0xBC, 0x86, 0xB1, 0x07]);
const FRESH: usize = 0x876_F93C;

/// Tells the frames in which a thirtieth of a second ends.
#[derive(Debug, Clone, Copy, Default)]
struct Beat {
    /// Thirtieths that passed since the last one that was counted. One counts
    /// from its middle, so that a limiter a little off 30 frames a second still
    /// has one in every frame.
    since: f32,
}

impl Beat {
    /// Whether one ends in a frame of `seconds`. A longer frame has one too, not
    /// several, as the title would.
    fn ends(&mut self, seconds: f32) -> bool {
        let passed = if seconds.is_finite() { (seconds * 30.0).max(0.0) } else { 1.0 };
        self.since += passed;
        let ends = self.since >= 0.5;
        if ends {
            self.since -= 1.0;
            if passed >= 1.0 {
                // What a limiter was late by counts for its next frame, a hitch does not.
                self.since = self.since.min(0.1);
            }
        }
        ends
    }
}

// ---- Fades ----

/// The call that prepares a frame's numbers, once, before its work is handed out.
const PREPARE: Place = place(0x80_D268, &[0xE8, 0xB3, 0x9E, 0x64, 0x03]);
const PREPARE_TITLE: usize = 0x3E5_7120;
/// `add ecx, 51; cmp ecx, edx; cmovb edx, ecx`
const COMING: Place = place(0x262_865B, &[0x83, 0xC1, 0x33, 0x39, 0xD1, 0x0F, 0x42, 0xD1]);
/// `cmp ecx, 52; mov edx, 51; cmovae edx, ecx; add edx, -51`
const GOING: Place = place(
    0x262_848C,
    &[0x83, 0xF9, 0x34, 0xBA, 0x33, 0, 0, 0, 0x0F, 0x43, 0xD1, 0x83, 0xC2, 0xCD],
);
const FULL: f32 = 255.0;
/// The most a frame changes: the title's own number.
const MOST: f32 = 51.0;
const TITLE_FADE: f32 = 5.0 * TITLE_FRAME;

static COMES: AtomicU32 = AtomicU32::new(MOST as u32);
static GOES: AtomicU32 = AtomicU32::new(MOST as u32);

/// A fade, given out in whole numbers.
#[derive(Debug, Default)]
struct Fade {
    /// What the whole numbers so far are short of.
    short: f32,
}

impl Fade {
    /// The part for a frame of `time` seconds.
    fn part(&mut self, time: f32) -> u32 {
        let due = FULL * time / TITLE_FADE + self.short;
        if !(due < MOST - 0.01) {
            self.short = 0.0;
            return MOST as u32;
        }
        let part = due.round().max(0.0);
        self.short = due - part;
        part as u32
    }
}

/// `ecx` is the opacity and `edx` where it goes. The new one is left in `edx`. The code is the title's own kind on
/// every build of ours, so it is written as bytes; `part` is the address of [`COMES`].
#[cfg(any(windows, test))]
fn coming(part: usize) -> Vec<u8> {
    let mut code = vec![0x50, 0x48, 0xB8]; // push rax; mov rax, part
    code.extend_from_slice(&(part as u64).to_le_bytes());
    // add ecx, [rax]; pop rax; cmp ecx, edx; cmovb edx, ecx; ret
    code.extend_from_slice(&[0x03, 0x08, 0x58, 0x39, 0xD1, 0x0F, 0x42, 0xD1, 0xC3]);
    code
}

/// `ecx` is the opacity. The new one, not below nought, is left in `edx`. `part` is the address of [`GOES`].
#[cfg(any(windows, test))]
fn going(part: usize) -> Vec<u8> {
    let mut code = vec![0x50, 0x48, 0xB8]; // push rax; mov rax, part
    code.extend_from_slice(&(part as u64).to_le_bytes());
    // xor edx, edx; sub ecx, [rax]; pop rax; cmovae edx, ecx; ret
    code.extend_from_slice(&[0x31, 0xD2, 0x2B, 0x08, 0x58, 0x0F, 0x43, 0xD1, 0xC3]);
    code
}

// ---- The rate told to scripts ----

/// The script command: it calls [`RATE`] and writes the answer where the script
/// wants it.
const SCRIPT_ASK: Place = place(
    0x3E8_7E6E,
    &[0xE8, 0x5D, 0x77, 0x02, 0x00, 0x48, 0x8B, 0x4E, 0x08, 0x48, 0x98, 0x48, 0x89, 0x01],
);
/// The title's function that answers the rate it runs for.
const RATE: Place = place(0x3EA_F5D0, &[0x8B, 0x05, 0xD6, 0x8E, 0xA4, 0x05, 0xC5, 0xFA, 0x10, 0x0D, 0x36, 0xA8, 0x2A, 0x02]);
/// The fastest of the title's own modes.
const FASTEST_MODE: i32 = 60;

fn told(asked: i32) -> i32 {
    asked.min(FASTEST_MODE)
}

// ---- Placing ----

#[cfg(windows)]
mod run {
    use super::*;

    static DROPS_BASE: AtomicUsize = AtomicUsize::new(0);
    static DROPS: Mutex<Option<(Instant, Beat)>> = Mutex::new(None);
    static PREPARE_CALL: AtomicUsize = AtomicUsize::new(0);
    static FADES: Mutex<Option<(Instant, Fade, Fade)>> = Mutex::new(None);
    static RATE_CALL: AtomicUsize = AtomicUsize::new(0);

    /// In place of the title's call that runs the drops' program.
    extern "system" fn drops() {
        let base = DROPS_BASE.load(Relaxed);
        // SAFETY: variables of the title, which its function reads in this frame;
        // placed only after the comparison.
        let (runs, settled) = unsafe {
            let byte = |at: usize| ((base + at) as *const u8).read_volatile();
            let texture = ((base + TEXTURE) as *const usize).read_volatile();
            (
                byte(ON) == 1 && texture != 0 && byte(STANDS) != 1,
                byte(RAN) == 1 && ((base + FRESH) as *const i32).read_volatile() < 0,
            )
        };
        let rests = DROPS.lock().unwrap_or_else(PoisonError::into_inner).as_mut().is_some_and(|(last, beat)| {
            let time = std::mem::replace(last, Instant::now()).elapsed().as_secs_f32();
            if !runs || !settled {
                *beat = Beat::default();
                return false;
            }
            !beat.ends(time)
        });
        if !rests {
            // SAFETY: the title's function, which takes nothing and gives nothing.
            unsafe { std::mem::transmute::<usize, extern "system" fn()>(base + RUN_TITLE)() }
        }
    }

    extern "system" fn prepare() {
        if let Some((last, comes, goes)) = &mut *FADES.lock().unwrap_or_else(PoisonError::into_inner) {
            let time = std::mem::replace(last, Instant::now()).elapsed().as_secs_f32();
            COMES.store(comes.part(time), Relaxed);
            GOES.store(goes.part(time), Relaxed);
        }
        // SAFETY: the title's function, which takes nothing and gives nothing.
        unsafe { std::mem::transmute::<usize, extern "system" fn()>(PREPARE_CALL.load(Relaxed))() }
    }

    extern "system" fn rate() -> i32 {
        // SAFETY: the function the compared call went to: no arguments, a number back.
        told(unsafe { std::mem::transmute::<usize, extern "system" fn() -> i32>(RATE_CALL.load(Relaxed))() })
    }

    /// # Safety
    /// The image is mapped at `base` past every place.
    unsafe fn compare(base: usize, places: &[Place]) -> Result<(), String> {
        for place in places {
            // SAFETY: inside the image, by the contract.
            if unsafe { std::slice::from_raw_parts((base + place.at) as *const u8, place.bytes.len()) } != place.bytes {
                return Err(format!("title+{:#x} is not as expected", place.at));
            }
        }
        Ok(())
    }

    /// The five bytes of a direct call at the start of `place`, made to call `ours`.
    ///
    /// # Safety
    /// As [`install`]; compared before.
    unsafe fn call(base: usize, place: Place, ours: usize) -> Result<(), String> {
        let old: &[u8; 5] = place.bytes[..5].try_into().expect("five bytes");
        // SAFETY: by contract; ours has the signature of the function called there.
        unsafe { hayt_loader::detour::call_site(base + place.at, old, ours) }.map_err(|e| e.to_string())
    }

    /// # Safety
    /// As [`install`].
    pub(super) unsafe fn drop_fade(base: usize) -> Result<(), String> {
        DROPS_BASE.store(base, Relaxed);
        *DROPS.lock().unwrap_or_else(PoisonError::into_inner) = Some((Instant::now(), Beat::default()));
        // SAFETY: by contract.
        unsafe {
            compare(base, &[RUN, ASKS, COUNTS])?;
            call(base, RUN, drops as *const () as usize)
        }
    }

    /// # Safety
    /// As [`install`].
    pub(super) unsafe fn fade_time(base: usize) -> Result<(), String> {
        PREPARE_CALL.store(base + PREPARE_TITLE, Relaxed);
        *FADES.lock().unwrap_or_else(PoisonError::into_inner) =
            Some((Instant::now(), Fade::default(), Fade::default()));
        // SAFETY: by contract. Behind both places the code meets and reads `edx`
        // alone of the two registers they use. Until `prepare` is placed they
        // give the title's own 51.
        unsafe {
            compare(base, &[PREPARE, COMING, GOING])?;
            for (place, ours) in [(COMING, coming(COMES.as_ptr() as usize)), (GOING, going(GOES.as_ptr() as usize))] {
                hayt_loader::detour::call_stub(base + place.at, place.bytes, &ours).map_err(|e| e.to_string())?;
            }
            call(base, PREPARE, prepare as *const () as usize)
        }
    }

    /// # Safety
    /// As [`install`].
    pub(super) unsafe fn script_rate(base: usize) -> Result<(), String> {
        RATE_CALL.store(base + RATE.at, Relaxed);
        // SAFETY: by contract.
        unsafe {
            compare(base, &[SCRIPT_ASK, RATE])?;
            call(base, SCRIPT_ASK, rate as *const () as usize)
        }
    }
}

/// Places the fixes in the image at `base` where the bytes they rely on match.
///
/// # Safety
/// `base` is the mapped title image; no title thread runs yet.
#[cfg(windows)]
pub unsafe fn install(base: usize) {
    type Fix = unsafe fn(usize) -> Result<(), String>;
    let fixes: [(&str, &str, Fix); 3] = [
        ("HAYT_DROP_FADE_FIX", "rain drops by the clock", run::drop_fade),
        ("HAYT_FADE_TIME_FIX", "fades by the clock", run::fade_time),
        ("HAYT_SCRIPT_RATE_FIX", "scripts told 60 frames a second at most", run::script_rate),
    ];
    for (switch, what, fix) in fixes {
        if matches!(std::env::var(switch).ok().as_deref().map(str::trim), Some("0" | "off" | "false" | "no")) {
            continue;
        }
        // SAFETY: the caller's promise.
        match unsafe { fix(base) } {
            Ok(()) => println!("high fps       {what}: on"),
            Err(why) => println!("high fps       {what}: left out: {why}"),
        }
    }
}

#[cfg(not(windows))]
pub unsafe fn install(_base: usize) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn there_are_thirty_beats_a_second_at_any_rate() {
        for rate in [31.0f32, 60.0, 90.0, 120.0, 240.0] {
            let mut beat = Beat::default();
            let ends = (0..(rate * 20.0) as u32).filter(|_| beat.ends(1.0 / rate)).count();
            assert!((599..=601).contains(&ends), "{rate}: {ends}");
        }
        let mut beat = Beat::default();
        assert!((0..300).all(|_| beat.ends(TITLE_FRAME)));
    }

    #[test]
    fn a_fade_takes_as_long_at_any_rate() {
        for rate in [30.0f32, 60.0, 120.0, 240.0] {
            let mut fade = Fade::default();
            let mut shown = 0;
            let mut frames = 0;
            while shown < 255 {
                shown += fade.part(1.0 / rate);
                frames += 1;
            }
            let seconds = frames as f32 / rate;
            assert!((seconds - TITLE_FADE).abs() < 0.02, "{rate}: {seconds}");
        }
    }

    #[test]
    fn calls_and_numbers() {
        let target = |p: Place| (p.at + 5).wrapping_add_signed(i32::from_le_bytes(p.bytes[1..5].try_into().unwrap()) as isize);
        assert_eq!(target(RUN), RUN_TITLE);
        assert_eq!(target(PREPARE), PREPARE_TITLE);
        assert_eq!(target(SCRIPT_ASK), RATE.at);
        assert_eq!([told(30), told(240), told(1000)], [30, 60, 60]);
    }

    /// Both fades as the title has them and with ours in their place, run.
    #[cfg(windows)]
    #[test]
    fn a_fade_steps_as_the_titles_own_at_51_and_by_the_part_given_below() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};
        type Step = unsafe extern "system" fn(u32, u32) -> u32;
        let part = AtomicU32::new(51);
        // SAFETY: a page of our own with whole functions of two numbers (ecx, edx) that give `edx` back.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
            assert_ne!(page, 0);
            let put = |at: usize, place: Place| {
                let code = [place.bytes, &[0x89, 0xD0, 0xC3]].concat(); // mov eax, edx; ret
                std::ptr::copy_nonoverlapping(code.as_ptr(), (page + at) as *mut u8, code.len());
                std::mem::transmute::<usize, Step>(page + at)
            };
            let titles = [put(0, COMING), put(0x40, GOING)];
            let ours = [put(0x80, COMING), put(0xC0, GOING)];
            hayt_loader::detour::call_stub(page + 0x80, COMING.bytes, &coming(part.as_ptr() as usize)).unwrap();
            hayt_loader::detour::call_stub(page + 0xC0, GOING.bytes, &going(part.as_ptr() as usize)).unwrap();
            for opacity in 0..=255 {
                for to in [0, 1, 50, 51, 52, 128, 254, 255] {
                    for k in 0..2 {
                        assert_eq!(ours[k](opacity, to), titles[k](opacity, to), "{k}: {opacity} to {to}");
                    }
                }
            }
            part.store(13, std::sync::atomic::Ordering::Relaxed);
            for opacity in 0..=255u32 {
                assert_eq!(ours[0](opacity, 255), (opacity + 13).min(255));
                assert_eq!(ours[1](opacity, 255), opacity.saturating_sub(13));
            }
            VirtualFree(page as *mut _, 0, MEM_RELEASE);
        }
    }

    #[cfg(windows)]
    #[test]
    fn every_fix_goes_into_a_title_that_has_its_code() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, VirtualAlloc,
            VirtualFree,
        };
        const SIZE: usize = 0x0900_0000;
        type Fix = unsafe fn(usize) -> Result<(), String>;
        let all: [(Fix, Vec<Place>); 3] = [
            (run::drop_fade, vec![RUN, ASKS, COUNTS]),
            (run::fade_time, vec![PREPARE, COMING, GOING]),
            (run::script_rate, vec![SCRIPT_ASK, RATE]),
        ];
        // SAFETY: address space of our own, the pages of the places alone backed;
        // nothing in it is run.
        unsafe {
            for (fix, places) in all {
                let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS) as usize;
                assert_ne!(base, 0);
                for p in &places {
                    assert!(!VirtualAlloc((base + p.at) as *const _, p.bytes.len(), MEM_COMMIT, PAGE_EXECUTE_READWRITE)
                        .is_null());
                }
                assert!(fix(base).is_err());
                for p in &places {
                    std::ptr::copy_nonoverlapping(p.bytes.as_ptr(), (base + p.at) as *mut u8, p.bytes.len());
                }
                fix(base).unwrap();
                VirtualFree(base as *mut _, 0, MEM_RELEASE);
            }
        }
    }
}
