//! `HAYT_RT_STEADY_OBJECTS` (on unless `0`): objects at the edge of the ray-traced reflections no longer drop out and come back.
//!
//! The engine's scan for what is visible has one size test that only the ray-traced scene uses ([`TEST`]): the angle an object's radius fills from
//! the camera, against one number for its kind. Below it the object leaves the ray-traced scene, all of it and from one frame to the next, while the
//! picture itself still shows it. There is no fading and no tolerance, and the distance is from the camera as it is in that frame. A standing
//! player's camera sways: through binoculars the distance to a parked car changed by 3 to 4 percent, over and over. A car that stands where its angle
//! is just the number lost its reflection on the wet road for a second or so, and got it back, with nothing passing by.
//!
//! What stands still has the same test, and flickers the same way: two yellow posts in the yard of a motel, 1.2 m high, leave the reflection in a
//! window at 23.6 m from the camera, which is where a player stands who looks into that window.
//!
//! Here an object that was in the ray-traced scene a moment ago stays until its angle is [`STAY`] of the number, or [`STAY_STILL`] if it is no car and
//! nobody. To come in it needs the whole number, as before, so nothing comes in earlier or farther away than the engine has it. What the engine leaves
//! out for any other reason stays out.
//!
//! There are thousands of things that stand still, against a few cars, so they are held for less, and only those near their number are looked up at all
//! ([`Edges`]).
//!
//! Adapted from Tequila (https://github.com/recompdev/tequila, GPL-3.0-or-later; see NOTICE),
//! whose file is `native/crates/tequila-pc/src/engine/steady_reflections.rs`. Changed for Hayt. Not run in the game.
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};

use crate::image;

/// The test: `(phase, batch, distances, groups of four)`. It sets the phase's bit for each object of the batch that is too small.
const TEST: usize = 0x55A_B4F0;
/// Its two calls, both in the scan: with the distance from the camera, and with the way through the openings of an interior.
const CALLS: [(usize, [u8; 5]); 2] = [
    (0x0A_8AE7, [0xe8, 0x04, 0x2a, 0x50, 0x05]),
    (0x0A_8B7C, [0xe8, 0x6f, 0x29, 0x50, 0x05]),
];
/// The engine counts its frames here.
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
/// The list at 0x08 is not who they are. It has what two types of entities (12 and 13) keep at 0xE0, by all signs the parent of their level of detail,
/// and 0 for all others, cars and people too (title+0x68c00). Where a container has none of those there is no such list at all: reading it is what
/// crashed v0.8.2-rc1.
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

/// How much of the engine's angle is enough to stay: 15 percent less, about 18 percent farther away. The sway needs 4 percent.
const STAY: f32 = 0.85;
/// The same for what stands still: 8 percent less.
const STAY_STILL: f32 = 0.92;
/// From this much of the engine's angle on, what stands still is not noted: it does not get from there to the edge in one frame.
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
    // Who an entry is, as the engine takes it from the container when the scan is over.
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
/// same place, one of them goes unnoted for a frame, which leaves that object to the engine's test.
struct Memory([AtomicU64; SETS * WAYS]);

/// One object, in one phase, at one of the calls.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Who(u64);

impl Who {
    /// (Addresses have 47 bits and the engine's objects are aligned to 16 bytes.)
    fn new(object: usize, call: usize, phase_bit: u32) -> Self {
        let whose = (object as u64 >> 4) << 7 | (call as u64 & 1) << 6 | u64::from(phase_bit & 63);
        Self(whose << FRAME_BITS)
    }

    /// (Objects lie at even distances in the engine's pools, which one multiplication leaves in heaps. The mixing is MurmurHash3's.)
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

static BASE: AtomicUsize = AtomicUsize::new(0);
static MEMORY: Memory = Memory::new();
static HELD: AtomicU64 = AtomicU64::new(0);

/// The engine's angle for a kind, as what it takes of an object's radius for each metre of its distance (the angle's tangent): to stay, to be so large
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
    /// Whatever it was, the engine's test is all it needs.
    Elsewhere,
    /// Large enough to stay, and not far from the engine's angle.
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

type Test = unsafe extern "system" fn(usize, usize, *const f32, i32);

// The test's own arguments do not say who the objects are. The scan's frame does, which starts behind the return address. The phase is in it too, so
// the frame's address goes in the phase's place.

#[unsafe(naked)]
unsafe extern "system" fn from_the_camera(_: usize, _: usize, _: *const f32, _: i32) {
    core::arch::naked_asm!("lea rcx, [rsp + 8]", "jmp {to}", to = sym with_distances)
}

#[unsafe(naked)]
unsafe extern "system" fn through_the_openings(_: usize, _: usize, _: *const f32, _: i32) {
    core::arch::naked_asm!("lea rcx, [rsp + 8]", "jmp {to}", to = sym with_ways)
}

unsafe extern "system" fn with_distances(
    scan: usize,
    batch: usize,
    distances: *const f32,
    groups: i32,
) {
    // SAFETY: the scan's frame, and the engine's own arguments, passed on.
    unsafe { test(0, scan, batch, distances, groups) }
}

unsafe extern "system" fn with_ways(scan: usize, batch: usize, distances: *const f32, groups: i32) {
    // SAFETY: the scan's frame, and the engine's own arguments, passed on.
    unsafe { test(1, scan, batch, distances, groups) }
}

/// # Safety
/// The arguments are those of a call of [`TEST`], in the program [`install`] was given, with the frame of the scan in place of the phase.
unsafe fn test(call: usize, scan: usize, batch: usize, distances: *const f32, groups: i32) {
    let base = BASE.load(Acquire);
    // SAFETY: the function whose calls came here, with its own arguments, and the engine's count of frames.
    unsafe {
        let engines: Test = std::mem::transmute(base + TEST);
        let phase = ((scan + SCAN_PHASE) as *const usize).read();
        let now = u64::from(((base + FRAME) as *const u32).read_volatile());
        let lists = Lists::of(scan, batch, distances, groups);
        hold(&MEMORY, call, now, lists, || {
            engines(phase, batch, distances, groups)
        });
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
    /// Nothing if any of it is not there: then the engine's test is all there is.
    ///
    /// # Safety
    /// `scan` is the frame of the scan and the others are its arguments for [`TEST`]. What is not zero is what the engine has there.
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

    /// The kind of one that the phase has, by its highest bit as the engine's test takes it.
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
        // SAFETY: by contract; what the engine's test reads of it.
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

/// The engine's test, and then those back in that may stay.
///
/// # Safety
/// `lists` are those `engines` tests, and the calling thread's own.
unsafe fn hold(
    memory: &Memory,
    call: usize,
    now: u64,
    lists: Option<Lists>,
    engines: impl FnOnce(),
) {
    /// More at the edge in one batch than this are left to the engine.
    const MOST: usize = 128;
    let Some(lists) = lists else { return engines() };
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
        engines();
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
                        "ray tracing: an object at the edge of the reflections stays in them"
                    );
                }
            }
            memory.is_there(who, now);
        }
    }
}

/// # Safety
/// The program of this build is mapped at `base` and nothing of it runs yet.
pub unsafe fn install(base: usize) {
    if !image::wanted("HAYT_RT_STEADY_OBJECTS") {
        return;
    }
    let calls = CALLS.iter().map(|(rva, code)| (*rva, &code[..]));
    if let Some((rva, _)) = GUARDS
        .iter()
        .copied()
        .chain(calls)
        .find(|(rva, code)| !image::matches(base, *rva, code))
    {
        tracing::warn!(
            "ray tracing: objects at the edge of the reflections come and go, other code at title+{rva:#x}"
        );
        return;
    }
    BASE.store(base, Release);
    let ours = [
        from_the_camera as *const () as usize,
        through_the_openings as *const () as usize,
    ];
    for ((rva, code), ours) in CALLS.iter().zip(ours) {
        // SAFETY: by contract; both take what the function they stand in for takes, and either works without the other.
        if let Err(why) = unsafe { hayt_loader::detour::call_site(base + rva, code, ours) } {
            tracing::warn!(
                "ray tracing: objects at the edge of the reflections come and go, title+{rva:#x}: {why}"
            );
            return;
        }
    }
    tracing::info!("ray tracing: objects at the edge of the reflections stay in them");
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

    /// As many cars and people as the engine can have at once, and then as many others, all find a place, but for a few: however far apart the
    /// engine's pools have them.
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
        // Three degrees, a car of 2.3 m: the engine drops it at 43.9 m, and here it goes at 51.7 m.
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
}
