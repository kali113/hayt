//! A model's change of level of detail takes 400 ms instead of one frame (`HAYT_LOD_CROSSFADE`).
//!
//! The title can draw two neighbouring meshes of a model at once, dithered against each other by a fade number, and
//! does so over bands of distance that are a few metres wide: at driving speed, a pop. Three things here:
//! - a standalone object whose chosen mesh changes blends to it over 400 ms, whatever its speed (every value);
//! - the dither is 16 steps over a 2x2 quad, turned each picture for the temporal upscaler to gather (every value);
//! - grouped models, whose mesh the card chooses per instance, get bands a quarter of the distance wide, and the
//!   passes and bounds asked for both meshes of a band (`1`, not `single`).
//!
//! Two meshes are drawn while they blend: GPU time, no memory (both are resident, or the blend is not made).
//! `HardwarePolicy` leaves the wide group bands, which last as long as the object stays in one, to Apple family 9
//! and later with more than 16 GB; `single` elsewhere. No mesh's distance changes, nor the change to a tree's flat
//! picture. Not tried on any Apple GPU family yet.
//!
//! Each patched instruction is compared first, all of them before any is written; a refused write takes the earlier
//! ones back.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
#![cfg_attr(not(windows), allow(dead_code))]

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::time::Instant;

/// How wide a group's band is, of the distance from one end to the next.
const SHARE: f32 = 0.25;
const DURATION_MS: u16 = 400;
/// A chosen coarser mesh is kept this far, of its end, inside the boundary: a swaying camera does not restart.
const SLACK: f32 = 0.03;
/// Frames an object may go unseen before its history is dropped.
const EXPIRE_FRAMES: u16 = 20;
/// The title's frame number and the draw scale of the frame.
const FRAME: usize = 0x77A_E494;
const MODELS_IN_FRAME: usize = 0xA15_E128;

/// Band widths in metres. No band crosses the preceding boundary.
fn widths(ends: &[f32; 4], last: usize, share: f32) -> [f32; 3] {
    std::array::from_fn(|i| {
        if i >= last.min(3) {
            return -1.0;
        }
        let step = ends[i] - if i == 0 { 0.0 } else { ends[i - 1] };
        // The title's own widths are a lower bound.
        let own = (if i + 1 == last { 20.0f32 } else { 5.0 }).min(step * 0.5);
        (ends[i] * share).max(own).min(step)
    })
}

/// Which mesh is drawn; `fade` -1: that one alone, else it and the next.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Shown {
    which: u32,
    fade: i32,
}

fn at_limit(distance: f32, end: f32) -> bool {
    distance < end && distance > end * (1.0 - SLACK)
}

/// One object in one view, packed with a 30-bit tag into a single atomic word.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Transition {
    /// Equal ends mean it has finished.
    to: u8,
    from: u8,
    /// Milliseconds, and the low 14 bits of the last frame seen.
    began: u16,
    seen: u16,
}

const FRAME_MASK: u16 = (1 << 14) - 1;

impl Transition {
    fn new(which: u8, seen: u16) -> Transition {
        Transition { to: which, from: which, began: 0, seen: seen & FRAME_MASK }
    }

    /// Advances once per frame.
    fn next(self, choice: u8, slack: bool, frame: u16, now: u16) -> Transition {
        let seen = frame & FRAME_MASK;
        if seen.wrapping_sub(self.seen) & FRAME_MASK > EXPIRE_FRAMES {
            return Transition::new(choice, frame);
        }
        let elapsed = now.wrapping_sub(self.began);
        let current = if self.from != self.to && elapsed >= DURATION_MS {
            Transition { from: self.to, seen, ..self }
        } else {
            Transition { seen, ..self }
        };
        // A second draw in the same frame must not retarget a running blend.
        if choice == current.to || (slack && choice + 1 == current.to) || seen == self.seen {
            return current;
        }
        if current.from == current.to {
            // The draw format holds only neighbouring meshes.
            let from = if choice > current.to { choice - 1 } else { choice + 1 };
            return Transition { to: choice, from, began: now, seen };
        }
        // Back the way it came, from where it is; a third mesh waits for the end.
        if choice == current.from {
            Transition { to: current.from, from: current.to, began: now.wrapping_sub(DURATION_MS - elapsed), seen }
        } else {
            current
        }
    }

    fn shown(self, now: u16) -> Shown {
        let elapsed = now.wrapping_sub(self.began);
        if self.from == self.to || elapsed >= DURATION_MS {
            return Shown { which: self.to.into(), fade: -1 };
        }
        let done = i32::from(elapsed) * 255 / i32::from(DURATION_MS);
        let finer = self.to < self.from;
        Shown { which: self.to.min(self.from).into(), fade: if finer { done } else { 255 - done }.min(254) }
    }

    fn pack(self, tag: u64) -> u64 {
        tag << 34
            | u64::from(self.to & 3) << 32
            | u64::from(self.from & 3) << 30
            | u64::from(self.began) << 14
            | u64::from(self.seen & FRAME_MASK)
    }

    fn unpack(word: u64) -> Transition {
        Transition {
            to: (word >> 32 & 3) as u8,
            from: (word >> 30 & 3) as u8,
            began: (word >> 14) as u16,
            seen: word as u16 & FRAME_MASK,
        }
    }
}

/// Four slots a bucket, the longest unseen replaced first: 256 KiB shared by all workers.
const SLOTS: usize = 1 << 15;
static HISTORY: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];

fn place(thing: usize, view: u32) -> (usize, u64) {
    let hash = ((thing as u64 >> 4) ^ u64::from(view).wrapping_mul(0xD6E8_FEB8_6659_FD93)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    // Zero is an empty slot.
    ((hash >> 51) as usize * 4 % SLOTS, (hash >> 20 & ((1 << 30) - 1)) | 1)
}

fn age(word: u64, frame: u16) -> u16 {
    if word == 0 { u16::MAX } else { (frame & FRAME_MASK).wrapping_sub(Transition::unpack(word).seen) & FRAME_MASK }
}

fn resolve(thing: usize, view: u32, choice: u32, slack: bool, frame: u16, now: u16) -> Shown {
    if choice > 3 {
        return Shown { which: choice, fade: -1 };
    }
    let (first, tag) = place(thing, view);
    let four = &HISTORY[first..first + 4];
    let (at, was) = match four.iter().map(|at| (at, at.load(Relaxed))).find(|(_, word)| word >> 34 == tag) {
        Some((at, word)) => (at, Some(word)),
        None => (four.iter().max_by_key(|at| age(at.load(Relaxed), frame)).unwrap_or(&four[0]), None),
    };
    let kept = was.map_or_else(
        || Transition::new(choice as u8, frame),
        |word| Transition::unpack(word).next(choice as u8, slack, frame, now),
    );
    let next = kept.pack(tag);
    if was != Some(next) {
        at.store(next, Relaxed);
    }
    let other = kept.from == kept.to && u32::from(kept.to) != choice && !(slack && choice + 1 == u32::from(kept.to));
    if other { Shown { which: choice, fade: -1 } } else { kept.shown(now) }
}

/// The dither: four lanes of 0 or 0xffff. The four pixels' ranks and the four substeps turn independently.
static MASKS: [[u64; 17]; 16] = {
    const ORDER: [[usize; 4]; 4] = [[0, 2, 3, 1], [3, 0, 1, 2], [1, 3, 2, 0], [2, 1, 0, 3]];
    const FINER: [usize; 4] = [0, 2, 1, 3];
    let mut masks = [[0; 17]; 16];
    let mut turn = 0;
    while turn < 16 {
        let mut i = 0;
        while i < 4 {
            let rank = ORDER[turn % 4][i] * 4 + FINER[(turn / 4 + i) % 4];
            let mut n = rank + 1;
            while n <= 16 {
                masks[turn][n] |= 0xffff << (16 * i);
                n += 1;
            }
            i += 1;
        }
        turn += 1;
    }
    masks
};

/// The pixels of the first mesh (`rest`: of the other) at `fade` of 255 in picture number `picture`.
fn pixels(fade: u32, rest: bool, picture: u32) -> u64 {
    // One phase slips every 32 pictures, so the upscaler's jitter never locks to one mask.
    let turn = picture.wrapping_add(picture >> 5) as usize & 15;
    let fade = fade.min(255);
    let amount = if rest { (2 * fade).saturating_sub(255) } else { fade };
    let bits = MASKS[turn][((amount * 16 + 127) / 255) as usize];
    if rest { !bits } else { bits }
}

// The CPU measures to the near side of a group's box, the card per instance: only coarser meshes are added.
fn between(near: f32, far: f32, ends: &[f32; 4], widths: &[f32; 3], last: usize) -> u16 {
    (0..=last)
        .filter(|&i| (i == 0 || far > ends[i - 1] - widths[i - 1]) && (i == last || near < ends[i]))
        .fold(0, |all, i| all | 1 << i)
}

fn widen(ends: &[f32; 4], fades: &mut [f32; 4], last: usize) {
    let wide = widths(ends, last, SHARE);
    let mut previous = 0.0;
    for i in 0..last {
        let step = ends[i] - previous;
        if step.is_finite() && step > 0.0 {
            fades[i] = fades[i].min(step).max(wide[i]);
        }
        previous = ends[i];
    }
}

/// The title's picture number.
const PICTURE: usize = 0x4E5_8110;
static BASE: AtomicUsize = AtomicUsize::new(0);

extern "system" fn mask(fade: u32, rest: u32) -> u64 {
    // SAFETY: the compared getter of the picture being drawn for this view.
    let picture: extern "system" fn() -> u32 = unsafe { std::mem::transmute(BASE.load(Acquire) + PICTURE) };
    pixels(fade, rest as u8 != 0, picture())
}

type Ptr = *const u8;
type Scalar = unsafe extern "system" fn(*mut u32, *mut i32, Ptr, u32, u32, u32, f32, u32, u8, f32);
type Finish = unsafe extern "system" fn(*mut u32, *mut i32, Ptr, u32, u32, u32, u8, u32);
type Levels = unsafe extern "system" fn(Ptr, Ptr, Ptr, u8, *mut u16);
type Far = unsafe extern "system" fn(Ptr, f32, Ptr, u32, u32, f32) -> u32;
type Draw = unsafe extern "system" fn(Ptr, *mut f32, *mut f32) -> u32;
const FINISH: usize = 0xA1_FE20;
const FAR: usize = 0x35A_4BF0;
static SCALAR_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static LEVELS_ORIGINAL: AtomicUsize = AtomicUsize::new(0);

/// What the mesh selector was last asked on this worker, for the call that follows it. Addresses are compared,
/// never followed.
#[derive(Clone, Copy)]
struct Selection {
    output: usize,
    models: usize,
    last: u32,
    distance: f32,
    factor: f32,
    view: u32,
}

thread_local! {
    static SELECTED: Cell<Option<Selection>> = const { Cell::new(None) };
}

fn selected(models: Ptr) -> Option<Selection> {
    SELECTED.try_with(Cell::take).ok().flatten().filter(|s| s.models == models as usize)
}

unsafe extern "system" fn select(
    index: *mut u32,
    fade: *mut i32,
    models: Ptr,
    flags: u32,
    shift: u32,
    last: u32,
    distance: f32,
    least: u32,
    fixed: u8,
    factor: f32,
) {
    // SAFETY: the title's selector with the same arguments.
    unsafe {
        let original: Scalar = std::mem::transmute(SCALAR_ORIGINAL.load(Acquire));
        original(index, fade, models, flags, shift, last, distance, least, fixed, factor);
    }
    let by_distance = flags.checked_shr(shift).is_some_and(|bits| bits & 7 == 7);
    let eligible = by_distance
        && fixed == 0
        && (1..=3).contains(&last)
        && !models.is_null()
        && distance.is_finite()
        && factor.is_finite()
        && factor > 0.0;
    let _ = SELECTED.try_with(|slot| {
        slot.set(eligible.then_some(Selection {
            output: index as usize,
            models: models as usize,
            last,
            distance,
            factor,
            view: (shift & 15) | (least & 7) << 4,
        }))
    });
}

impl Selection {
    /// Whether mesh `i` is there (streaming may leave one out before the cached last index changes).
    unsafe fn available(self, models: Ptr, i: u32) -> bool {
        // SAFETY: `last` is 1..=3 and `models` is the live mesh table of this call.
        i <= self.last && !unsafe { models.add(0x50 + 8 * i as usize).cast::<Ptr>().read_unaligned() }.is_null()
    }

    unsafe fn ends(self, models: Ptr) -> [f32; 4] {
        // SAFETY: the frame's draw scale, and the mesh table the title has just read.
        unsafe {
            let scale = AtomicU32::from_ptr((BASE.load(Acquire) + MODELS_IN_FRAME) as *mut u32).load(Relaxed);
            let ends = models.add(0x70).cast::<[f32; 4]>().read_unaligned();
            ends.map(|end| end * (self.factor * f32::from_bits(scale)))
        }
    }
}

/// The frame and a time in milliseconds that all requests of the frame share.
unsafe fn now(base: usize) -> (u16, u16) {
    static BEGAN: OnceLock<Instant> = OnceLock::new();
    static AT: AtomicU64 = AtomicU64::new(u64::MAX);
    // SAFETY: an aligned number of the title's in its mapped image.
    let frame = unsafe { AtomicU32::from_ptr((base + FRAME) as *mut u32) }.load(Relaxed);
    let at = AT.load(Relaxed);
    if (at >> 32) as u32 == frame {
        return (frame as u16, at as u16);
    }
    let ms = BEGAN.get_or_init(Instant::now).elapsed().as_millis() as u32;
    if let Err(other) = AT.compare_exchange(at, u64::from(frame) << 32 | u64::from(ms), Relaxed, Relaxed)
        && (other >> 32) as u32 == frame
    {
        return (frame as u16, other as u16);
    }
    (frame as u16, ms as u16)
}

// The two calls that follow the selector have its outputs; a stub hands the object over in the ninth argument's
// place, which the call leaves free. The title applies its own pass rules and streaming opacity after the blend.
unsafe extern "system" fn finish(
    index: *mut u32,
    fade: *mut i32,
    models: Ptr,
    flags: u32,
    pass: u32,
    shift: u32,
    fixed: u8,
    opacity: u32,
    object: Ptr,
) {
    let base = BASE.load(Acquire);
    // SAFETY: compared calls; the object register and the selector's outputs are still live.
    unsafe {
        if let Some(s) = selected(models).filter(|s| s.output == index as usize) {
            let choice = index.read_unaligned();
            if choice <= s.last {
                let slack = choice < s.last && at_limit(s.distance, s.ends(models)[choice as usize]);
                let (frame, ms) = now(base);
                // A new object may take the address of one just gone.
                let key = object as usize ^ s.models.rotate_left(23);
                let shown = resolve(key, s.view, choice, slack, frame, ms);
                if s.available(models, shown.which) && (shown.fade < 0 || s.available(models, shown.which + 1)) {
                    index.write_unaligned(shown.which);
                    fade.write_unaligned(shown.fade);
                }
            }
        }
        let original: Finish = std::mem::transmute(base + FINISH);
        original(index, fade, models, flags, pass, shift, fixed, opacity);
    }
}

unsafe extern "system" fn levels(object: Ptr, thing: Ptr, pass: Ptr, all: u8, bits: *mut u16) {
    let _ = SELECTED.try_with(|slot| slot.set(None));
    // SAFETY: the title's group selector reads this object's mesh table and writes the pass bits; only the group
    // class, which alone comes here, has the radius at +0x2bc.
    unsafe {
        let original: Levels = std::mem::transmute(LEVELS_ORIGINAL.load(Acquire));
        original(object, thing, pass, all, bits);
        let models = object.add(8).cast::<Ptr>().read_unaligned();
        let Some(s) = selected(models) else { return };
        let was = bits.read_unaligned();
        let first = (was & 15).trailing_zeros();
        if first >= s.last {
            return;
        }
        let radius = object.add(0x2bc).cast::<f32>().read_unaligned();
        let broad = if (0.0..=100.0).contains(&radius) { 2.0 * radius } else { 0.0 };
        let ends = s.ends(models);
        let wide = widths(&ends, s.last as usize, SHARE);
        let mut extra = between(s.distance, s.distance + broad, &ends, &wide, s.last as usize) & !was & (u16::MAX << first);
        let mut result = was;
        while extra != 0 {
            let i = extra.trailing_zeros();
            if !s.available(models, i) {
                break;
            }
            result |= 1 << i;
            extra &= extra - 1;
        }
        bits.write_unaligned(result);
    }
}

// The bounds ask for a run of meshes: only its far end is extended, before the title filters it for the pass.
unsafe extern "system" fn far(pass: Ptr, distance: f32, models: Ptr, flags: u32, last: u32, scale: f32) -> u32 {
    // SAFETY: the title's far-point function with the same arguments and meshes.
    unsafe {
        let original: Far = std::mem::transmute(BASE.load(Acquire) + FAR);
        let i = original(pass, distance, models, flags, last, scale);
        if let Some(s) = selected(models).filter(|s| s.last == last && i < last && s.distance == distance) {
            let ends = s.ends(models);
            let wide = widths(&ends, last as usize, SHARE);
            if distance > ends[i as usize] - wide[i as usize] && s.available(models, i + 1) {
                return i + 1;
            }
        }
        i
    }
}

// The batch's virtual call gives both arrays; forwarded through the live table.
unsafe extern "system" fn batch(object: Ptr, ends: *mut f32, fades: *mut f32, table: usize) -> u32 {
    // SAFETY: the compared caller passes its table in r9 and two four-float outputs.
    unsafe {
        let original = ((table + 0x188) as *const Draw).read_unaligned();
        let last = original(object, ends, fades);
        let class = table.wrapping_sub(BASE.load(Acquire));
        if matches!(class, 0x646_D060 | 0x646_D6D0 | 0x646_DD30) && (1..=3).contains(&last) {
            let ends = ends.cast::<[f32; 4]>().read_unaligned();
            let mut widths = fades.cast::<[f32; 4]>().read_unaligned();
            widen(&ends, &mut widths, last as usize);
            fades.cast::<[f32; 4]>().write_unaligned(widths);
        }
        last
    }
}

/// An instruction of the title's, whole, by address and bytes.
type Site = (usize, &'static [u8]);

const SCALAR: Site = (0xB_0760, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53]);
const LEVELS: Site = (0x8_FE30, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57]);
const ORDINARY: Site = (0x5_1CBB, &[0xE8, 0x60, 0xE1, 0x9C, 0]);
const RESELECT: Site = (0x509_3F8C, &[0xE8, 0x8F, 0xBE, 0x98, 0xFB]);
const FARTHEST: Site = (0x6_E14F, &[0xE8, 0x9C, 0x6A, 0x53, 3]);
const BATCH: Site = (0x35A_3FF4, &[0xFF, 0x90, 0x88, 1, 0, 0]);
const MASK: Site = (0x4E5_8060, &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x89, 0xD3, 0x89, 0xCE]);
/// What is called or relied on and not written: the two functions, the object registers, the free argument slot
/// and the frame counter.
const GUARDS: &[Site] = &[
    (PICTURE, &[0x56, 0x48, 0x83, 0xEC, 0x20, 0x80, 0x3D]),
    (FINISH, &[0x56, 0x44, 0x8B, 0x54, 0x24, 0x30]),
    (FAR, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54]),
    (0x35A_4CC7, &[0xE8, 0x94, 0xBA, 0xB0, 0xFC]),
    (0x5_1C91, &[0x44, 0x0F, 0xB7, 0x4B, 0x14]),
    (0x509_3F4F, &[0x45, 0x0F, 0xB7, 0x4E, 0x14]),
    (0x5_1C76, &[0xC7, 0x44, 0x24, 0x48, 0, 0, 0x80, 0x3F]),
    (0x509_3F36, &[0xC7, 0x44, 0x24, 0x48, 0, 0, 0x80, 0x3F]),
    (0x35A_3FEE, &[0x49, 0x8B, 0x07, 0xC5, 0xF8, 0x77]),
    (0x267_86C9, &[0xFF, 0x05, 0xC5, 0x5D, 0x13, 0x05]),
];

/// What is written; the last three only for the groups' wide bands.
const WRITTEN: [Site; 7] = [SCALAR, ORDINARY, RESELECT, MASK, LEVELS, FARTHEST, BATCH];

fn written(groups: bool) -> &'static [Site] {
    &WRITTEN[..if groups { 7 } else { 4 }]
}

/// The address of the first site, of those compared or written, whose bytes `is` does not find.
fn other_code(is: impl Fn(usize, &[u8]) -> bool) -> Option<usize> {
    GUARDS.iter().chain(&WRITTEN).find(|(at, bytes)| !is(*at, bytes)).map(|&(at, _)| at)
}

/// A stub that runs `prefix` and jumps on to `to`, which returns to the title.
fn stub(prefix: &[u8], to: usize) -> Vec<u8> {
    let mut code = prefix.to_vec();
    code.extend([0xff, 0x25, 0, 0, 0, 0]);
    code.extend((to as u64).to_le_bytes());
    code
}

/// What `HAYT_LOD_CROSSFADE` asks: none (`0`), or whether the groups' bands widen too (not `single`).
fn wanted(value: Option<&str>) -> Option<bool> {
    match value.map(str::trim) {
        Some("0") => None,
        Some("single") => Some(false),
        _ => Some(true),
    }
}

#[cfg(windows)]
unsafe fn write(base: usize, (at, bytes): Site) -> Result<(), hayt_loader::DetourError> {
    // SAFETY: each place holds whole instructions free of relative operands (the calls are replaced whole), and
    // the stubs keep the calls' ABI and use only room the caller left free.
    unsafe {
        let target = base + at;
        if at == SCALAR.0 {
            hayt_loader::detour(target, bytes, &[], select as *const () as usize, &SCALAR_ORIGINAL)
        } else if at == LEVELS.0 {
            hayt_loader::detour(target, bytes, &[], levels as *const () as usize, &LEVELS_ORIGINAL)
        } else if at == MASK.0 {
            hayt_loader::replace(target, bytes, mask as *const () as usize)
        } else {
            let code = if at == ORDINARY.0 {
                stub(&[0x48, 0x89, 0x5c, 0x24, 0x48], finish as *const () as usize) // mov [rsp+48h],rbx
            } else if at == RESELECT.0 {
                stub(&[0x4c, 0x89, 0x74, 0x24, 0x48], finish as *const () as usize) // mov [rsp+48h],r14
            } else if at == FARTHEST.0 {
                stub(&[], far as *const () as usize)
            } else {
                stub(&[0x49, 0x89, 0xc1], batch as *const () as usize) // mov r9,rax
            };
            hayt_loader::call_stub(target, bytes, &code)
        }
    }
}

/// # Safety
/// `base` is the mapped title image of `size_of_image` bytes; no title thread runs yet.
pub(super) unsafe fn install(base: usize, size_of_image: usize) {
    #[cfg(windows)]
    {
        let Some(groups) = wanted(std::env::var("HAYT_LOD_CROSSFADE").ok().as_deref()) else {
            println!("lod crossfade  off (HAYT_LOD_CROSSFADE=0)");
            return;
        };
        let is = |at: usize, code: &[u8]| {
            at + code.len() <= size_of_image
                // SAFETY: only read inside the mapped image.
                && unsafe { std::slice::from_raw_parts((base + at) as *const u8, code.len()) } == code
        };
        if let Some(at) = other_code(is) {
            println!("lod crossfade  left as the title has it: title+{at:#x} bytes did not match");
            return;
        }
        if FRAME.max(MODELS_IN_FRAME) + 4 > size_of_image {
            return;
        }
        BASE.store(base, Release);
        for (n, &site) in written(groups).iter().enumerate() {
            // SAFETY: compared above, before the title runs.
            let Err(why) = (unsafe { write(base, site) }) else { continue };
            let mut back = true;
            for &(at, bytes) in written(groups)[..n].iter().rev() {
                // SAFETY: our own writes of a moment ago, read back and replaced by the title's bytes.
                back &= unsafe {
                    let now = std::slice::from_raw_parts((base + at) as *const u8, bytes.len()).to_vec();
                    hayt_loader::detour::patch(base + at, &now, bytes).is_ok()
                };
            }
            let left = if back { "" } else { ", and an earlier write could not be taken back" };
            println!("lod crossfade  left as the title has it: {why}{left}");
            return;
        }
        let bands = if groups { ", grouped models over a quarter of their distance" } else { "" };
        println!("lod crossfade  single models change mesh over {DURATION_MS} ms{bands}");
    }
    #[cfg(not(windows))]
    let _ = (base, size_of_image);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bands_are_proportional_and_never_overlap() {
        assert_eq!(widths(&[36.0, 60.0, 90.0, 9998.0], 3, SHARE), [9.0, 15.0, 22.5]);
        assert_eq!(widths(&[40.0, 45.0, 200.0, 9998.0], 3, SHARE), [10.0, 5.0, 50.0]);
        assert_eq!(widths(&[8.0, 16.0, 0.0, 0.0], 1, SHARE), [4.0, -1.0, -1.0]);
        assert_eq!(widths(&[18.0, 30.0, 45.0, 9998.0], 3, 0.0), [5.0, 5.0, 7.5], "as the title has it");
        let ends = [18.0, 30.0, 45.0, 9998.0];
        let wide = widths(&ends, 3, SHARE);
        assert_eq!(
            [(5.0, 5.0), (14.0, 14.0), (14.0, 26.0), (31.0, 31.0), (50.0, 90.0)].map(|(n, f)| between(n, f, &ends, &wide, 3)),
            [1, 3, 7, 4, 8]
        );
        let mut fades = [6.0, 5.0, 70.0, -1.0];
        widen(&ends, &mut fades, 3);
        assert_eq!(fades, [6.0, 7.5, 15.0, -1.0]);
    }

    /// One request a 16 ms frame.
    fn film(mut choice: impl FnMut(u16) -> (u8, bool), frames: u16) -> Vec<Shown> {
        let mut kept = Transition::new(choice(0).0, 0);
        (0..frames)
            .map(|frame| {
                let (to, slack) = choice(frame);
                kept = kept.next(to, slack, frame, frame * 16);
                kept.shown(frame * 16)
            })
            .collect()
    }

    #[test]
    fn both_directions_blend_for_400_ms_then_draw_one_mesh() {
        for (from, to) in [(0u8, 1u8), (1, 0)] {
            let film = film(|frame| (if frame < 10 { from } else { to }, false), 60);
            assert!(film[..10].iter().all(|s| *s == Shown { which: from.into(), fade: -1 }));
            let changing: Vec<i32> = film.iter().filter(|s| s.fade >= 0).map(|s| s.fade).collect();
            assert_eq!(changing.len(), usize::from(DURATION_MS) / 16);
            assert!(changing.windows(2).all(|w| if to > from { w[0] >= w[1] } else { w[0] <= w[1] }));
            assert!(film.iter().filter(|s| s.fade >= 0).all(|s| s.which == 0));
            assert_eq!(film.last(), Some(&Shown { which: to.into(), fade: -1 }));
        }
    }

    #[test]
    fn a_reversal_keeps_the_opacity_and_a_sway_does_not_restart() {
        let back = film(|frame| (u8::from((10..20).contains(&frame)), false), 60);
        let steps: Vec<i32> = back.iter().map(|s| if s.fade < 0 { 255 } else { s.fade }).collect();
        assert!(steps.windows(2).all(|w| (w[0] - w[1]).abs() <= 12), "{steps:?}");
        assert_eq!(back.last(), Some(&Shown { which: 0, fade: -1 }));
        let sway = film(
            |frame| {
                let d = if frame % 20 < 10 { 100.5 } else { 99.0 };
                (u8::from(d >= 100.0), at_limit(d, 100.0))
            },
            200,
        );
        assert!(sway[30..].iter().all(|s| *s == Shown { which: 1, fade: -1 }));
        let jump = film(|frame| (if frame < 10 { 0 } else { 3 }, false), 60);
        assert!(jump[10..].iter().all(|s| s.which >= 2) && jump.last() == Some(&Shown { which: 3, fade: -1 }));
        let gone = Transition::new(0, 5).next(2, false, 5 + EXPIRE_FRAMES + 1, 999);
        assert_eq!(gone.shown(999), Shown { which: 2, fade: -1 }, "unseen for long: no blend");
        let wrapped = Transition::new(0, 1).next(1, false, 2, 65_400);
        assert_eq!(wrapped.shown(64), Shown { which: 0, fade: 128 });
        assert_eq!(wrapped.next(0, false, 2, 64), wrapped, "a second view in the frame does not turn it");
    }

    #[test]
    fn the_dither_leaves_no_gap_and_no_jitter_phase_locks_it() {
        for picture in 0..200 {
            assert_eq!([pixels(0, false, picture), pixels(255, false, picture)], [0, u64::MAX]);
            for fade in 0..=255 {
                let (one, other) = (pixels(fade, false, picture), pixels(fade, true, picture));
                assert_eq!(one | other, u64::MAX, "{fade} {picture}");
                assert!(fade > 128 || other == u64::MAX, "up to the middle the next mesh is whole");
            }
        }
        let seen = |phase: u32| (0..64).filter(|r| pixels(100, false, phase + 32 * r) & 1 != 0).count() as f32 / 64.0;
        assert!((0..32).all(|phase| (seen(phase) - 100.0 / 255.0).abs() < 0.07));
    }

    #[test]
    fn nothing_is_written_over_other_code_and_single_leaves_the_groups() {
        assert_eq!(other_code(|_, _| true), None);
        for &(at, _) in GUARDS.iter().chain(&WRITTEN) {
            assert_eq!(other_code(|a, _| a != at), Some(at));
        }
        assert_eq!((wanted(None), wanted(Some("1")), wanted(Some("single")), wanted(Some("0"))), (Some(true), Some(true), Some(false), None));
        let groups = [LEVELS.0, FARTHEST.0, BATCH.0];
        assert!(written(false).iter().all(|(at, _)| !groups.contains(at)) && written(true).len() == 7);
        assert_eq!(stub(&[0x90], 0x1122).len(), 15);
    }
}
