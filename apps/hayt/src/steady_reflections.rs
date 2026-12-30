//! Objects at the edge of the ray-traced reflections no longer drop out and come back (always on with ray tracing, every
//! Apple GPU family).
//!
//! The title's scan for what is visible has one size test that only the ray-traced scene uses ([`TEST`]): the angle an
//! object's radius fills from the camera, against one number for its kind. Below it the object leaves the ray-traced scene
//! from one frame to the next, while the picture itself still shows it. There is no fading and no tolerance, and a standing
//! player's camera sways: a car or a post that stands where its angle is just the number loses its reflection for a second
//! or so and gets it back, with nothing passing by.
//!
//! Here an object that was in the ray-traced scene a moment ago stays until its angle is [`STAY`] of the number, or
//! [`STAY_STILL`] if it is no vehicle and nobody. To come in it needs the whole number, as before. What the title leaves out
//! for any other reason stays out. There are thousands of things that stand still, so they are held for less, and only
//! those near their number are looked up at all ([`Edges`]).
//!
//! All code this counts on is compared first; nothing is written where one byte differs.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The test: `(phase, batch, distances, groups of four)`. It sets the phase's bit for each object of the batch that is too small.
const TEST: usize = 0x55A_B4F0;
/// Its two calls, both in the scan: with the distance from the camera, and with the way through the openings of an interior.
const CALLS: [(usize, [u8; 5]); 2] = [
    (0x0A_8AE7, [0xe8, 0x04, 0x2a, 0x50, 0x05]),
    (0x0A_8B7C, [0xe8, 0x6f, 0x29, 0x50, 0x05]),
];
/// The title counts its frames here.
const FRAME: usize = 0x77A_E494;

/// Of the scan's frame at both calls: the batch it was given (the tested one is what it packed from that), its task and the phase. It sets each once.
const SCAN_GIVEN: usize = 0x78;
const SCAN_TASK: usize = 0xA8;
const SCAN_PHASE: usize = 0x1330;
/// Of a phase: the number of its bit, and an angle in degrees for each kind.
const PHASE_BIT: usize = 0x718;
const PHASE_ANGLES: usize = 0x7A0;
/// Of the tested batch, each the address of a list with one entry per object: their kinds (one bit each, from [`KIND_BIT`] on), their radii, the bits
/// of the phases that leave them out, and which entry of the given batch is theirs. The distances are in that one's order.
///
/// The list at 0x08 is not who they are: it has the parent of an object's level of detail, by all signs, and where a
/// container has none of those there is no such list at all.
const KIND_BITS: usize = 0x28;
const RADII: usize = 0x68;
const LEFT_OUT: usize = 0xB0;
const PLACES: usize = 0xC0;
/// Of the given batch: which of the container's objects each is, counted from the task's first.
const NUMBERS: usize = 0xB8;
/// Of a task: the container its objects are in, how many of those it has, and which is its first.
const CONTAINER: usize = 0x1E0;
const OBJECTS: usize = 0x1E8;
const FIRST: usize = 0x1EC;
/// Of a container: whether it has a list for each thing there is to know of its objects (bit 0), which of them has the objects themselves, and else
/// where its entries are, which start with the object.
const CONTAINER_FORM: usize = 0x28;
const CONTAINER_OBJECTS: usize = 0x50;
const CONTAINER_ENTRIES: usize = 0x08;
const ENTRY: usize = 0x50;

const KIND_BIT: u32 = 12;
const KIND_MASK: u32 = 0x7FF_F000;
const KINDS: usize = KIND_MASK.count_ones() as usize;
/// People and vehicles, as their constructors number them.
const MOVING: [usize; 2] = [1, 4];

/// How much of the title's angle is enough to stay: 15 percent less, about 18 percent farther away. The sway needs 4 percent.
const STAY: f32 = 0.85;
/// The same for what stands still: 8 percent less.
const STAY_STILL: f32 = 0.92;
/// From this much of the title's angle on, what stands still is not noted: it does not get from there to the edge in one frame.
const FAR_FROM_IT: f32 = 1.15;
/// Below this much of what is enough to stay, it is not looked for either: it was not at the edge a moment ago.
const LONG_GONE: f32 = 0.8;
/// For how many frames an object counts as having been there a moment ago.
const MOMENT: u64 = 8;

/// What must be there as well: how the test and the scan read all of the above, the frame's count, the two kinds, and that a vehicle's angle in the
/// ray-traced scene's phase is the fifth of the table.
const GUARDS: &[(usize, &[u8])] = &[
    (
        TEST,
        &[
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81,
            0xec, 0x78, 0x01, 0x00, 0x00,
        ],
    ),
    (0x55A_B5BF, &[0x8a, 0x80, 0x18, 0x07, 0x00, 0x00]),
    (0x55A_B600, &[0x48, 0x8b, 0x87, 0xb0, 0x00, 0x00, 0x00]),
    (0x55A_B61F, &[0x4c, 0x8b, 0x47, 0x28]),
    (
        0x55A_B73B,
        &[
            0xc5, 0x7a, 0x10, 0xa4, 0x8a, 0xa0, 0x07, 0x00, 0x00, 0x48, 0x8b, 0x4f, 0x68, 0x48,
            0x8b, 0x97, 0xc0, 0x00, 0x00, 0x00, 0xc5, 0xfa, 0x10, 0x34, 0x81, 0x48, 0x8b, 0x44,
            0x24, 0x48, 0x48, 0x8b, 0x4c, 0x24, 0x38, 0x8b, 0x04, 0x82, 0xc5, 0xfa, 0x10, 0x0c,
            0x81,
        ],
    ),
    // (The scan packs a batch into another: an object's radius and its kind go to one place, and where they were goes to the last list.)
    (0x009_75F9, &[0x49, 0x8b, 0x74, 0x24, 0x68]),
    (
        0x009_76B0,
        &[0x49, 0x8b, 0xbc, 0x24, 0xc0, 0x00, 0x00, 0x00],
    ),
    (0x0A_5DD8, &[0x4d, 0x8b, 0x85, 0x90, 0x00, 0x00, 0x00]),
    // The scan's frame: its task, the batch it was given, and the phase as the two calls take it.
    (0x9_6FE9, &[0x48, 0x89, 0x8c, 0x24, 0xa8, 0x00, 0x00, 0x00]),
    (0x9_6FF4, &[0x4c, 0x89, 0x6c, 0x24, 0x78]),
    (0xA_8AD1, &[0x48, 0x8b, 0x8c, 0x24, 0x30, 0x13, 0x00, 0x00]),
    (0xA_8B1F, &[0x48, 0x8b, 0xbc, 0x24, 0x30, 0x13, 0x00, 0x00]),
    // Who an entry is, as the title takes it from the container when the scan is over.
    (0x4F2_B9BE, &[0x44, 0x8b, 0x87, 0xe8, 0x01, 0x00, 0x00]),
    (0x4F2_C0D5, &[0x4c, 0x8b, 0x87, 0xe0, 0x01, 0x00, 0x00]),
    (0x4F2_C834, &[0xf6, 0x41, 0x28, 0x01]),
    (0x4F2_C83A, &[0x44, 0x8b, 0x87, 0xec, 0x01, 0x00, 0x00]),
    (0x4F2_C849, &[0x48, 0x83, 0xc1, 0x50]),
    (0x4F2_E340, &[0x89, 0xd0, 0x48, 0x8b, 0x04, 0xc1, 0xc3]),
    (0x4F2_C885, &[0x8b, 0x87, 0xec, 0x01, 0x00, 0x00]),
    (
        0x4F2_C896,
        &[
            0x48, 0x8d, 0x04, 0x80, 0x48, 0xc1, 0xe0, 0x04, 0x48, 0x03, 0x41, 0x08,
        ],
    ),
    (
        0x4F2_EA40,
        &[
            0x89, 0xd0, 0x48, 0x8d, 0x04, 0x80, 0x48, 0xc1, 0xe0, 0x04, 0x48, 0x8b, 0x04, 0x01,
            0xc3,
        ],
    ),
    (0x4F2_DCBD, &[0x49, 0x8b, 0x86, 0xb8, 0x00, 0x00, 0x00]),
    (0x4F2_E67A, &[0x48, 0x8b, 0x83, 0xb8, 0x00, 0x00, 0x00]),
    (0x267_86C9, &[0xff, 0x05, 0xc5, 0x5d, 0x13, 0x05]),
    (
        0x0B4_A348,
        &[0x66, 0xc7, 0x81, 0x9a, 0x00, 0x00, 0x00, 0x01, 0x00],
    ),
    (
        0x0F3_DF05,
        &[0x66, 0xc7, 0x86, 0x9a, 0x00, 0x00, 0x00, 0x04, 0x00],
    ),
    (0x0A1_EEB5, &[0x80, 0x8e, 0x0d, 0x07, 0x00, 0x00, 0x10]),
    (
        0x0A1_EF43,
        &[
            0xc5, 0xfa, 0x10, 0x57, 0x10, 0xc5, 0xea, 0x59, 0x15, 0xf0, 0x9f, 0x12, 0x0a,
        ],
    ),
    (
        0x0A1_EF5D,
        &[0xc5, 0xfa, 0x11, 0x96, 0xb0, 0x07, 0x00, 0x00],
    ),
];

const SETS: usize = 2048;
const WAYS: usize = 4;
/// The low bits of an entry are the frame, the others say whose it is.
const FRAME_BITS: u32 = 14;
const FRAMES: u64 = (1 << FRAME_BITS) - 1;

/// Who was in the ray-traced scene, and in which frame last. The scan runs on many threads at once, each with objects of its own. If two want the
/// same place, one of them goes unnoted for a frame, which leaves that object to the title's test.
struct Memory([AtomicU64; SETS * WAYS]);

/// One object, in one phase, at one of the calls.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Who(u64);

impl Who {
    /// (Addresses have 47 bits and the title's objects are aligned to 16 bytes.)
    fn new(object: usize, call: usize, phase_bit: u32) -> Self {
        let whose = (object as u64 >> 4) << 7 | (call as u64 & 1) << 6 | u64::from(phase_bit & 63);
        Self(whose << FRAME_BITS)
    }

    /// (Objects lie at even distances in the title's pools, which one multiplication leaves in heaps. The mixing is MurmurHash3's.)
    fn set(self) -> usize {
        let mut mixed = self.0 ^ self.0 >> 33;
        mixed = mixed.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        mixed ^= mixed >> 33;
        mixed = mixed.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        (mixed ^ mixed >> 33) as usize % SETS
    }
}

fn age(entry: u64, now: u64) -> u64 {
    now.wrapping_sub(entry) & FRAMES
}

impl Memory {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; SETS * WAYS])
    }

    fn places(&self, who: Who) -> &[AtomicU64] {
        &self.0[who.set() * WAYS..][..WAYS]
    }

    fn was_there(&self, who: Who, now: u64) -> bool {
        self.places(who)
            .iter()
            .map(|place| place.load(Relaxed))
            .any(|entry| entry & !FRAMES == who.0 && age(entry, now) <= MOMENT)
    }

    /// Left for being too small: from then on it is one that never was there.
    fn is_gone(&self, who: Who) {
        for place in self.places(who) {
            let entry = place.load(Relaxed);
            if entry & !FRAMES == who.0 {
                let _ = place.compare_exchange(entry, 0, Relaxed, Relaxed);
            }
        }
    }

    fn is_there(&self, who: Who, now: u64) {
        let new = who.0 | now & FRAMES;
        let mut oldest: Option<(&AtomicU64, u64)> = None;
        for place in self.places(who) {
            let entry = place.load(Relaxed);
            if entry & !FRAMES == who.0 {
                return place.store(new, Relaxed);
            }
            // (An empty place is older than any.)
            let older = |than: u64| than != 0 && (entry == 0 || age(entry, now) > age(than, now));
            if oldest.is_none_or(|(_, than)| older(than)) {
                oldest = Some((place, entry));
            }
        }
        if let Some((place, entry)) = oldest {
            let _ = place.compare_exchange(entry, new, Relaxed, Relaxed);
        }
    }
}

static MEMORY: Memory = Memory::new();
static HELD: AtomicU64 = AtomicU64::new(0);

/// The title's angle for a kind, as what it takes of an object's radius for each metre of its distance (the angle's tangent): to stay, to be so large
/// that it is not at the edge, and so small that it was not there.
#[derive(Clone, Copy, Debug)]
struct Edges {
    stay: f32,
    far_from_it: f32,
    long_gone: f32,
}

/// Where an object is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum At {
    /// Whatever it was, the title's test is all it needs.
    Elsewhere,
    /// Large enough to stay, and not far from the title's angle.
    TheEdge,
    /// Too small to stay.
    Below,
}

impl Edges {
    fn new(kind: usize, angle: f32) -> Self {
        // (No kind has more than a few degrees. What is not a number stays one, and then nothing is at the edge.)
        let of = |share: f32| (angle * share).clamp(0.0, 80.0).to_radians().tan();
        if MOVING.contains(&kind) {
            // These are few enough to look each of them up, wherever it is.
            return Self {
                stay: of(STAY),
                far_from_it: f32::INFINITY,
                long_gone: 0.0,
            };
        }
        Self {
            stay: of(STAY_STILL),
            far_from_it: of(FAR_FROM_IT),
            long_gone: of(STAY_STILL * LONG_GONE),
        }
    }

    fn at(self, radius: f32, distance: f32) -> At {
        let large = |edge: f32| radius >= distance * edge;
        if radius <= 0.0 || !large(self.long_gone) || large(self.far_from_it) {
            At::Elsewhere
        } else if large(self.stay) {
            At::TheEdge
        } else {
            At::Below
        }
    }
}

// The test's own arguments do not say who the objects are. The scan's frame does, which starts behind the return address.
// The phase is in it too, so the frame's address goes in the phase's place.
#[cfg(windows)]
mod site {
    use std::sync::atomic::{AtomicUsize, Ordering::{Acquire, Release}};

    use super::{CALLS, FRAME, GUARDS, Lists, MEMORY, SCAN_PHASE, TEST, hold};

    static BASE: AtomicUsize = AtomicUsize::new(0);

    type Test = unsafe extern "system" fn(usize, usize, *const f32, i32);

    /// `lea rcx, [rsp + 8]; jmp [rip]`: entered by the scan's own call.
    fn stub(to: usize) -> Vec<u8> {
        let mut code = vec![0x48, 0x8D, 0x4C, 0x24, 0x08, 0xFF, 0x25, 0, 0, 0, 0];
        code.extend((to as u64).to_le_bytes());
        code
    }

    unsafe extern "system" fn with_distances(scan: usize, batch: usize, distances: *const f32, groups: i32) {
        // SAFETY: the scan's frame, and the title's own arguments, passed on.
        unsafe { test(0, scan, batch, distances, groups) }
    }

    unsafe extern "system" fn with_ways(scan: usize, batch: usize, distances: *const f32, groups: i32) {
        // SAFETY: as above.
        unsafe { test(1, scan, batch, distances, groups) }
    }

    /// # Safety
    /// The arguments are those of a call of [`TEST`], in the program [`place`] was given, with the frame of the scan in
    /// place of the phase.
    unsafe fn test(call: usize, scan: usize, batch: usize, distances: *const f32, groups: i32) {
        let base = BASE.load(Acquire);
        // SAFETY: the function whose calls came here, with its own arguments, and the title's count of frames.
        unsafe {
            let titles: Test = std::mem::transmute(base + TEST);
            let phase = ((scan + SCAN_PHASE) as *const usize).read();
            let now = u64::from(((base + FRAME) as *const u32).read_volatile());
            let lists = Lists::of(scan, batch, distances, groups);
            hold(&MEMORY, call, now, lists, || titles(phase, batch, distances, groups));
        }
    }

    /// # Safety
    /// As [`super::install`].
    pub(super) unsafe fn place(base: usize, size: usize) -> Result<(), String> {
        let calls = CALLS.iter().map(|(at, code)| (*at, &code[..]));
        // SAFETY: only read, inside the mapped image.
        let is = |at: usize, code: &[u8]| at + code.len() <= size
            && unsafe { std::slice::from_raw_parts((base + at) as *const u8, code.len()) } == code;
        if let Some((at, _)) = GUARDS.iter().copied().chain(calls).find(|&(at, code)| !is(at, code)) {
            return Err(format!("title+{at:#x} is not the code expected"));
        }
        if FRAME + 4 > size {
            return Err("the image is too small".to_owned());
        }
        BASE.store(base, Release);
        let ours = [with_distances as *const () as usize, with_ways as *const () as usize];
        for ((at, code), ours) in CALLS.iter().zip(ours) {
            // SAFETY: by contract; both take what the function they stand in for takes, and either works without the other.
            unsafe { hayt_loader::call_stub(base + at, code, &stub(ours)) }.map_err(|why| format!("title+{at:#x}: {why}"))?;
        }
        Ok(())
    }
}

/// What there is to read of the objects of one call.
struct Lists {
    entries: usize,
    phase_bit: u32,
    angles: *const f32,
    kinds: *const u32,
    radii: *const f32,
    left_out: *mut u64,
    places: *const u32,
    distances: *const f32,
    numbers: *const u32,
    objects: usize,
    /// Where the task's first object is written down, and how far it is from one to the next.
    first: usize,
    apart: usize,
}

impl Lists {
    /// Nothing if any of it is not there: then the title's test is all there is.
    ///
    /// # Safety
    /// `scan` is the frame of the scan and the others are its arguments for [`TEST`]. What is not zero is what the title has there.
    unsafe fn of(scan: usize, batch: usize, distances: *const f32, groups: i32) -> Option<Self> {
        let entries = usize::try_from(groups).ok().filter(|groups| *groups > 0)? * 4;
        // SAFETY: by contract.
        unsafe {
            let at = |of: usize, field: usize| {
                let there = of != 0;
                there
                    .then(|| ((of + field) as *const usize).read())
                    .filter(|to| *to != 0)
            };
            let (phase, given, task) = (
                at(scan, SCAN_PHASE)?,
                at(scan, SCAN_GIVEN)?,
                at(scan, SCAN_TASK)?,
            );
            let container = at(task, CONTAINER)?;
            let (objects, apart) = if ((container + CONTAINER_FORM) as *const u8).read() & 1 != 0 {
                (at(container, CONTAINER_OBJECTS)?, size_of::<usize>())
            } else {
                (at(container, CONTAINER_ENTRIES)?, ENTRY)
            };
            Some(Self {
                entries,
                phase_bit: u32::from(((phase + PHASE_BIT) as *const u8).read()) & 63,
                angles: (phase + PHASE_ANGLES) as *const f32,
                kinds: at(batch, KIND_BITS)? as *const u32,
                radii: at(batch, RADII)? as *const f32,
                left_out: at(batch, LEFT_OUT)? as *mut u64,
                places: at(batch, PLACES)? as *const u32,
                distances: (!distances.is_null()).then_some(distances)?,
                numbers: at(given, NUMBERS)? as *const u32,
                objects: ((task + OBJECTS) as *const u32).read() as usize,
                first: objects + ((task + FIRST) as *const u32).read() as usize * apart,
                apart,
            })
        }
    }

    /// Whether the phase does without this one. Behind a batch's last object, up to a whole group, are entries that every phase leaves out, and nothing
    /// else is written there.
    ///
    /// # Safety
    /// As for [`Self::of`], and `i` is one of the entries.
    unsafe fn is_out(&self, i: usize) -> bool {
        // SAFETY: by contract.
        unsafe { self.left_out.add(i).read() & 1 << self.phase_bit != 0 }
    }

    /// The kind of one that the phase has, by its highest bit as the title's test takes it.
    ///
    /// # Safety
    /// As for [`Self::is_out`].
    unsafe fn kind(&self, i: usize) -> Option<usize> {
        // SAFETY: by contract.
        unsafe {
            if self.is_out(i) {
                return None;
            }
            let kinds = (self.kinds.add(i).read() & KIND_MASK) >> KIND_BIT;
            kinds.checked_ilog2().map(|kind| kind as usize)
        }
    }

    /// Where one that the phase has is, by the edges of its kind.
    ///
    /// # Safety
    /// As for [`Self::is_out`], and it is not left out.
    unsafe fn at(&self, i: usize, edges: Edges) -> At {
        // SAFETY: by contract; what the title's test reads of it.
        unsafe {
            let place = self.places.add(i).read() as usize;
            // (No batch has more than its task.)
            if place >= self.objects {
                return At::Elsewhere;
            }
            edges.at(self.radii.add(i).read(), self.distances.add(place).read())
        }
    }

    /// Who it is.
    ///
    /// # Safety
    /// As for [`Self::at`].
    unsafe fn who(&self, i: usize, call: usize) -> Option<Who> {
        // SAFETY: by contract. An entry that is not left out has its number and its place in the container. The object itself is not looked at.
        unsafe {
            let known = |of: u32| Some(of as usize).filter(|of| *of < self.objects);
            let place = known(self.places.add(i).read())?;
            let number = known(self.numbers.add(place).read())?;
            let object = ((self.first + number * self.apart) as *const usize).read();
            (object != 0).then(|| Who::new(object, call, self.phase_bit))
        }
    }
}

/// The title's test, and then those back in that may stay.
///
/// # Safety
/// `lists` are those `titles` tests, and the calling thread's own.
unsafe fn hold(
    memory: &Memory,
    call: usize,
    now: u64,
    lists: Option<Lists>,
    titles: impl FnOnce(),
) {
    /// More at the edge in one batch than this are left to the title.
    const MOST: usize = 128;
    let Some(lists) = lists else { return titles() };
    let mut of_kinds = [None; KINDS];
    // Who is at the edge, and whether it was there a moment ago.
    let (mut edge, mut n) = ([(0usize, Who(0), false); MOST], 0);
    // SAFETY: by contract, and each `i` is one of the entries.
    unsafe {
        for i in 0..lists.entries {
            let Some(kind) = lists.kind(i) else { continue };
            let edges = *of_kinds[kind]
                .get_or_insert_with(|| Edges::new(kind, lists.angles.add(kind).read()));
            let at = lists.at(i, edges);
            if at == At::Elsewhere {
                continue;
            }
            let Some(who) = lists.who(i, call) else {
                continue;
            };
            if at == At::Below {
                memory.is_gone(who);
            } else if n < MOST {
                edge[n] = (i, who, memory.was_there(who, now));
                n += 1;
            }
        }
        titles();
        for &(i, who, was_there) in &edge[..n] {
            if lists.is_out(i) {
                if !was_there {
                    continue;
                }
                let place = lists.left_out.add(i);
                place.write(place.read() & !(1 << lists.phase_bit));
                let held = HELD.fetch_add(1, Relaxed) + 1;
                if held.is_power_of_two() {
                    tracing::info!(
                        held,
                        "an object at the edge of the ray-traced reflections stays in them"
                    );
                }
            }
            memory.is_there(who, now);
        }
    }
}

/// # Safety
/// `base` is the mapped title image of `size` bytes; no title thread runs yet.
#[cfg(windows)]
pub(super) unsafe fn install(base: usize, size: usize) {
    // SAFETY: by the contract.
    match unsafe { site::place(base, size) } {
        Ok(()) => println!("reflections    objects at the edge of the ray-traced scene stay in it"),
        Err(why) => println!("reflections    objects at the edge of the ray-traced scene come and go: {why}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn there_a_moment_ago_and_no_longer() {
        let (memory, who) = (Memory::new(), Who::new(0x1_4000_1230, 0, 5));
        assert!(!memory.was_there(who, 0));
        memory.is_there(who, 100);
        assert!(memory.was_there(who, 100) && memory.was_there(who, 100 + MOMENT));
        assert!(!memory.was_there(who, 101 + MOMENT));
        // Noted again, it is there again, and the frame's count may run over.
        memory.is_there(who, FRAMES);
        assert!(memory.was_there(who, FRAMES + 1 + 3));
        assert!(!memory.was_there(who, FRAMES + 1 + MOMENT));
        // Gone is gone, however short ago it was there.
        memory.is_there(who, 200);
        memory.is_gone(who);
        assert!(!memory.was_there(who, 200));
    }

    #[test]
    fn others_are_others() {
        let memory = Memory::new();
        let who = Who::new(0x7FFF_FFFF_FFF0, 0, 5);
        memory.is_there(who, 7);
        for other in [
            Who::new(0x7FFF_FFFF_FFE0, 0, 5),
            Who::new(0x7FFF_FFFF_FFF0, 1, 5),
            Who::new(0x7FFF_FFFF_FFF0, 0, 6),
            Who::new(0x3FFF_FFFF_FFF0, 0, 5),
        ] {
            assert_ne!(other, who);
            assert!(!memory.was_there(other, 7));
        }
        assert!(memory.was_there(who, 7));
    }

    /// As many cars and people as the title can have at once, and then as many others, all find a place, but for a few: however far apart the
    /// title's pools have them.
    #[test]
    fn there_is_room() {
        for apart in [0x10, 0x800, 0x1230, 0x1FF0, 0x2B40, 0x3000, 0x8000] {
            let memory = Memory::new();
            for (from, now) in [(0x2_0000_0000, 50), (0x3_0000_0000, 60)] {
                let all: Vec<_> = (0..512).map(|i| Who::new(from + i * apart, 0, 9)).collect();
                all.iter().for_each(|who| memory.is_there(*who, now));
                let there = all.iter().filter(|who| memory.was_there(**who, now));
                let there = there.count();
                assert!(there >= 508, "{there}, {apart:#x} apart");
            }
        }
    }

    #[test]
    fn stays_down_to_its_share_of_the_angle() {
        // Three degrees, a car of 2.3 m: the title drops it at 43.9 m, and here it goes at 51.7 m.
        let car = |distance| Edges::new(4, 3.0).at(2.3, distance);
        assert_eq!([1.0, 38.0, 44.5, 51.5].map(car), [At::TheEdge; 4]);
        assert_eq!([52.0, 60.0, 400.0].map(car), [At::Below; 3]);
        // A post of 0.618 m, and one and a half degrees: 23.6 m, and here 25.7 m. Nearer than 20.5 m it is not at the edge yet, and beyond 32.1 m it
        // has not been there for long.
        let post = |distance| Edges::new(2, 1.5).at(0.618, distance);
        assert_eq!([20.7, 23.5, 23.7, 25.6].map(post), [At::TheEdge; 4]);
        assert_eq!([25.8, 32.0].map(post), [At::Below; 2]);
        assert_eq!([0.0, 20.0, 33.0].map(post), [At::Elsewhere; 3]);
        let of = |radius, distance, angle| Edges::new(2, angle).at(radius, distance);
        for nothing in [
            of(0.0, 1.0, 3.0),
            of(f32::NAN, 1.0, 3.0),
            of(2.3, f32::NAN, 3.0),
            of(2.3, 44.0, f32::NAN),
            of(2.3, 44.0, 0.0),
        ] {
            assert_eq!(nothing, At::Elsewhere);
        }
    }

    /// Memory of the title's kind: zeros, and as aligned as it needs them.
    #[derive(Clone, Copy)]
    #[repr(align(64))]
    struct Line(#[allow(dead_code)] [u8; 64]);

    struct Block(Vec<Line>);

    impl Block {
        fn new(bytes: usize) -> Self {
            Self(vec![Line([0; 64]); bytes.div_ceil(64)])
        }

        fn at(&self) -> usize {
            self.0.as_ptr() as usize
        }

        fn set<T: Copy>(&mut self, at: usize, to: T) {
            assert!(at + size_of::<T>() <= self.0.len() * 64);
            // SAFETY: inside, as just asked.
            unsafe {
                self.0
                    .as_mut_ptr()
                    .cast::<u8>()
                    .add(at)
                    .cast::<T>()
                    .write_unaligned(to)
            }
        }

        fn get<T: Copy>(&self, at: usize) -> T {
            assert!(at + size_of::<T>() <= self.0.len() * 64);
            // SAFETY: inside, as just asked.
            unsafe {
                self.0
                    .as_ptr()
                    .cast::<u8>()
                    .add(at)
                    .cast::<T>()
                    .read_unaligned()
            }
        }
    }

    /// A batch with all its lists, for so many objects.
    struct Batch {
        head: Block,
        lists: Vec<Block>,
    }

    impl Batch {
        fn new(objects: usize) -> Self {
            let mut batch = Self {
                head: Block::new(0xD0),
                lists: Vec::new(),
            };
            for field in (0x08..=0xC0).step_by(8) {
                batch.lists.push(Block::new(objects * 8));
                batch.head.set(field, batch.lists.last().unwrap().at());
            }
            batch
        }

        fn list(&mut self, field: usize) -> &mut Block {
            &mut self.lists[field / 8 - 1]
        }
    }

    /// One call of the test as the scan makes it: four groups, the last with two objects and nothing behind them.
    struct Call {
        scan: Block,
        task: Block,
        container: Block,
        objects: Block,
        phase: Block,
        given: Batch,
        batch: Batch,
    }

    impl Call {
        const BIT: u8 = 40;
        const FIRST: usize = 8;
        const OBJECTS: usize = 14;
        const GROUPS: i32 = 4;

        fn object(number: usize) -> usize {
            0x2_0000_0000 + number * 0x1230
        }

        /// (All cars, but for a house, and each large enough. The batch has them the other way round than the one it was packed from, and that has them
        /// in another order than the container.)
        fn new(listed: bool) -> Self {
            let apart = if listed { 8 } else { ENTRY };
            let mut call = Self {
                scan: Block::new(0x1340),
                task: Block::new(0x290),
                container: Block::new(0x100),
                objects: Block::new((Self::FIRST + Self::OBJECTS) * apart),
                phase: Block::new(0xB50),
                given: Batch::new(16),
                batch: Batch::new(16),
            };
            for number in 0..Self::OBJECTS {
                call.objects
                    .set((Self::FIRST + number) * apart, Self::object(number));
            }
            call.container.set(CONTAINER_FORM, u16::from(listed));
            let objects = call.objects.at();
            call.container.set(
                if listed {
                    CONTAINER_OBJECTS
                } else {
                    CONTAINER_ENTRIES
                },
                objects,
            );
            call.task.set(CONTAINER, call.container.at());
            call.task.set(OBJECTS, Self::OBJECTS as u32);
            call.task.set(FIRST, Self::FIRST as u32);
            call.phase.set(PHASE_BIT, Self::BIT);
            (0..15).for_each(|kind| call.phase.set(PHASE_ANGLES + 4 * kind, 2.0f32));
            call.scan.set(SCAN_GIVEN, call.given.head.at());
            call.scan.set(SCAN_TASK, call.task.at());
            call.scan.set(SCAN_PHASE, call.phase.at());
            // As the title has it where nothing has a level of detail, which is where people and cars are.
            [0x08, 0x10, 0x18]
                .into_iter()
                .for_each(|field| call.batch.head.set(field, 0usize));
            for i in 0..16 {
                let there = i < Self::OBJECTS;
                let place = if there { Self::place(i) } else { 0 };
                call.batch.list(KIND_BITS).set(
                    4 * i,
                    1u32 << (KIND_BIT + if i == 3 { 0 } else { 4 }) | 0x123,
                );
                call.batch.list(RADII).set(4 * i, 2.3f32);
                call.batch
                    .list(PLACES)
                    .set(4 * i, if there { place as u32 } else { u32::MAX });
                call.batch
                    .list(LEFT_OUT)
                    .set(8 * i, if there { 1 } else { u64::MAX });
                if there {
                    call.given
                        .list(NUMBERS)
                        .set(4 * place, Self::number(place) as u32);
                }
            }
            call
        }

        fn place(i: usize) -> usize {
            Self::OBJECTS - 1 - i
        }

        fn number(place: usize) -> usize {
            (place + 5) % Self::OBJECTS
        }

        fn lists(&self, distances: &[f32; 16], groups: i32) -> Option<Lists> {
            // SAFETY: all of it is this call's.
            unsafe {
                Lists::of(
                    self.scan.at(),
                    self.batch.head.at(),
                    distances.as_ptr(),
                    groups,
                )
            }
        }
    }

    #[test]
    fn who_an_entry_is_comes_from_the_container() {
        let near = [1.0; 16];
        for listed in [true, false] {
            let made = Call::new(listed);
            let lists = made.lists(&near, Call::GROUPS).unwrap();
            for i in 0..16 {
                // SAFETY: one of the entries, and it is asked who it is only if it is one.
                let (kind, who) = unsafe {
                    let kind = lists.kind(i);
                    (kind, kind.and_then(|_| lists.who(i, 1)))
                };
                let object = Call::object(Call::number(if i < 14 { Call::place(i) } else { 0 }));
                let is = Who::new(object, 1, Call::BIT.into());
                assert_eq!(kind, (i < 14).then_some(if i == 3 { 0 } else { 4 }));
                assert_eq!(who, (i < 14).then_some(is), "{i}, {listed}");
            }
        }
    }

    /// No list at 0x08 of a batch: it is not needed.
    #[test]
    fn a_container_without_levels_of_detail_is_like_any_other() {
        let (memory, mut made) = (Memory::new(), Call::new(true));
        assert_eq!(made.batch.head.get::<usize>(0x08), 0);
        // Two degrees, and 2.3 m: the title drops these at 65.9 m, and here the cars go at 77.5 m and the house at 71.6 m.
        let mut frame = |now, distance: f32| {
            // (The lists have its address, and it must be there as long as they are.)
            let distances = [distance; 16];
            let lists = made.lists(&distances, Call::GROUPS);
            assert!(lists.is_some());
            let left_out = made.batch.head.get::<usize>(LEFT_OUT) as *mut u64;
            let titles = || {
                for i in 0..Call::OBJECTS {
                    let small = distance > 65.9;
                    // SAFETY: the call's own list.
                    unsafe { *left_out.add(i) |= u64::from(small) << Call::BIT };
                }
            };
            // SAFETY: the call's own lists.
            unsafe { hold(&memory, 0, now, lists, titles) };
            let list = made.batch.list(LEFT_OUT);
            let there = (0..16)
                .filter(|i| list.get::<u64>(8 * i) & 1 << Call::BIT == 0)
                .count();
            (0..Call::OBJECTS).for_each(|i| list.set(8 * i, 1u64));
            there
        };
        assert_eq!(
            [
                frame(1, 65.0),
                frame(2, 67.0),
                frame(3, 65.0),
                frame(4, 71.0),
                frame(5, 77.0),
                frame(6, 71.0)
            ],
            [14, 14, 14, 14, 13, 13]
        );
        assert_eq!(
            [
                frame(7, 78.0),
                frame(8, 67.0),
                frame(9, 65.0),
                frame(10, 67.0)
            ],
            [0, 0, 14, 14]
        );
    }

    /// Whatever is not there, the title's test is made, once, and nothing else is touched.
    #[test]
    fn with_anything_missing_the_titles_test_is_all_there_is() {
        let alone = |lists: Option<Lists>, what: &str| {
            assert!(lists.is_none(), "{what}");
            let mut tests = 0;
            // SAFETY: no lists.
            unsafe { hold(&Memory::new(), 0, 1, lists, || tests += 1) };
            assert_eq!(tests, 1, "{what}");
        };
        let near = [1.0; 16];
        for listed in [true, false] {
            let made = Call::new(listed);
            assert!(made.lists(&near, Call::GROUPS).is_some());
            alone(made.lists(&near, 0), "no group");
            alone(made.lists(&near, -1), "less than no group");
            // SAFETY: all of it is this call's, and what is null is null.
            unsafe {
                alone(
                    Lists::of(made.scan.at(), made.batch.head.at(), std::ptr::null(), 4),
                    "no distances",
                );
                alone(Lists::of(made.scan.at(), 0, near.as_ptr(), 4), "no batch");
            }
            for field in [SCAN_PHASE, SCAN_GIVEN, SCAN_TASK] {
                let mut made = Call::new(listed);
                made.scan.set(field, 0usize);
                alone(made.lists(&near, Call::GROUPS), "the frame");
            }
            for field in [KIND_BITS, RADII, LEFT_OUT, PLACES] {
                let mut made = Call::new(listed);
                made.batch.head.set(field, 0usize);
                alone(made.lists(&near, Call::GROUPS), "a list of the batch");
            }
            let mut made = Call::new(listed);
            made.given.head.set(NUMBERS, 0usize);
            alone(made.lists(&near, Call::GROUPS), "the numbers");
            let mut made = Call::new(listed);
            made.task.set(CONTAINER, 0usize);
            alone(made.lists(&near, Call::GROUPS), "the container");
            let mut made = Call::new(listed);
            made.container.set(
                if listed {
                    CONTAINER_OBJECTS
                } else {
                    CONTAINER_ENTRIES
                },
                0usize,
            );
            alone(made.lists(&near, Call::GROUPS), "the container's objects");
            // And what no batch can have is nobody, which the title's test alone decides.
            let mut made = Call::new(listed);
            made.batch.list(PLACES).set(0, Call::OBJECTS as u32);
            made.given.list(NUMBERS).set(4 * Call::place(1), u32::MAX);
            let lists = made.lists(&near, Call::GROUPS).unwrap();
            // SAFETY: one of the entries.
            let ours = |i| unsafe { lists.who(i, 0) }.is_some();
            assert_eq!([0, 1, 2].map(ours), [false, false, true]);
        }
    }
}
