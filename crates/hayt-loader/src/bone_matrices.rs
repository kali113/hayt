//! `HAYT_BONE_MATRICES` (on; `0` leaves the title's): the title's bone matrices with less work for the processor.
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//!
//! For everybody and everything that moves with bones, the title turns each bone's turn, place and size into a 3x4
//! matrix for the graphics chip (+0x534dba0, once per mesh and frame). The function here does the same for all bones in
//! one loop: the pose is read where it lies and not copied through calls, and the lines of the bone eight places ahead
//! are asked for early. A bone that is switched off takes the pose of the nearest one above it, as in the title; where
//! that has none stored, the title's own function (+0x4da5ae0) works it out.
//!
//! The order of the sums is the title's, so the matrices are the same to the last bit.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::four::{F4, ask_for};
use crate::title_function::Function;

/// `matrices(skeleton, out, how many, the bones' numbers)`: push r15, r14, r13, r12, rsi, rdi, rbp, rbx.
const MATRICES: Function = Function {
    name: "the bone matrices",
    rva: 0x534_dba0,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53],
    len: None,
};
/// What follows them, the start of `sub rsp`: compared too.
const FRAME: [u8; 4] = [0x48, 0x81, 0xec, 0xd8];
/// The title's function for a pose that isn't stored: `(skeleton, &mut pose, bone)`. It stays, and is called.
const SOLVE: Function = Function {
    name: "a bone's pose worked out",
    rva: 0x4da_5ae0,
    entry: &[0x56, 0x57, 0x48, 0x81, 0xec, 0xa8, 0x00, 0x00, 0x00],
    len: None,
};

/// Where the title's image lies, for the function above.
static TITLE: AtomicUsize = AtomicUsize::new(0);

/// The skeleton, as far as the matrices need it.
const POSES: usize = 0x00;
/// The shared skeleton: the starting matrices (+0x30) and the parents (+0x40) of the bones below the split.
const SHARED: usize = 0x18;
const SHARED_MATRICES: usize = 0x30;
const SHARED_PARENTS: usize = 0x40;
const OWN_PARENTS: usize = 0x198;
const OWN_MATRICES: usize = 0x1a0;
/// Bones from this number on are the skeleton's own.
const SPLIT: usize = 0x1d0;
const BONES: usize = 0x1d4;
/// How many solved poses lie in front of the stored ones.
const SOLVED: usize = 0x1d8;

/// Turn, place and size.
const POSE_BYTES: usize = 48;
/// No pose stored for this bone.
const NO_SLOT: i16 = -1;
/// So many bones ahead their lines are asked for.
const AHEAD: usize = 8;

#[repr(C, align(16))]
struct Pose([[f32; 4]; 3]);

/// # Safety
/// A `T` at `at`, at any address.
#[inline(always)]
unsafe fn read<T: Copy>(at: usize) -> T {
    // SAFETY: the caller's promise.
    unsafe { (at as *const T).read_unaligned() }
}

/// # Safety
/// Four numbers at `at`.
#[inline(always)]
unsafe fn four(at: usize) -> F4 {
    // SAFETY: the caller's promise.
    unsafe { F4::load(at as *const f32) }
}

/// `base[number]` for a signed number, as the title counts.
#[inline(always)]
fn nth(base: usize, number: i32, bytes: usize) -> usize {
    base.wrapping_add((number as isize as usize).wrapping_mul(bytes))
}

/// Where the poses' tables lie.
struct Tables {
    skeleton: usize,
    poses: usize,
    /// Per bone the place of its pose, 16 bits each.
    slots: usize,
    /// Per bone without a pose the bone to take instead.
    instead: usize,
    /// One bit per bone: switched off.
    off: usize,
    stored: usize,
    solved: u32,
}

/// Every function here reads where the title's own reads.
///
/// # Safety
/// For all of them: a skeleton of the title's, and numbers of its bones.
impl Tables {
    #[inline(always)]
    unsafe fn new(skeleton: usize) -> Self {
        // SAFETY: see the block.
        unsafe {
            let poses: usize = read(skeleton + POSES);
            let solved: u32 = read(skeleton + SOLVED);
            let bones: u32 = read(skeleton + BONES);
            let slots = nth(poses, solved as i32, 2 * POSE_BYTES).wrapping_add(POSE_BYTES);
            Self {
                skeleton,
                poses,
                slots,
                instead: slots.wrapping_add(bones as usize * 2),
                off: nth(slots, bones as i32, 4),
                stored: poses.wrapping_add(solved as usize * POSE_BYTES).wrapping_add(POSE_BYTES),
                solved,
            }
        }
    }

    /// The mesh's bone `i`: the bone it stands for, and its pose's place.
    #[inline(always)]
    unsafe fn bone(&self, bones: usize, i: usize) -> (u32, i16) {
        // SAFETY: see the block.
        unsafe {
            let bone = i32::from(read::<u16>(bones + i * 2));
            let slot: i16 = read(nth(self.slots, bone, 2));
            if slot != NO_SLOT {
                return (bone as u32, slot);
            }
            let bone = i32::from(read::<i16>(nth(self.instead, bone, 2)));
            (bone as u32, read(nth(self.slots, bone, 2)))
        }
    }

    #[inline(always)]
    fn pose(&self, slot: i16) -> usize {
        nth(self.stored, i32::from(slot), POSE_BYTES)
    }

    #[inline(always)]
    unsafe fn is_off(&self, bone: u32) -> bool {
        // SAFETY: see the block.
        let word: u32 = unsafe { read(self.off.wrapping_add((bone >> 5) as usize * 4)) };
        word >> (bone & 31) & 1 != 0
    }

    /// The bone's starting matrix, four columns of four.
    #[inline(always)]
    unsafe fn start(&self, bone: u32) -> usize {
        // SAFETY: see the block.
        unsafe {
            let split: i32 = read(self.skeleton + SPLIT);
            let bone = bone as i32;
            if split > bone {
                nth(read(read::<usize>(self.skeleton + SHARED).wrapping_add(SHARED_MATRICES)), bone, 64)
            } else {
                nth(read(self.skeleton + OWN_MATRICES), bone.wrapping_sub(split), 64)
            }
        }
    }

    unsafe fn above(&self, bone: i32) -> i32 {
        // SAFETY: see the block.
        unsafe {
            let split: i32 = read(self.skeleton + SPLIT);
            let at = if split > bone {
                nth(read(read::<usize>(self.skeleton + SHARED).wrapping_add(SHARED_PARENTS)), bone, 2)
            } else {
                nth(read(self.skeleton + OWN_PARENTS), bone.wrapping_sub(split), 2)
            };
            i32::from(read::<i16>(at))
        }
    }

    /// Turn and place for a bone that is off: from the last one switched off on the way up, or the root.
    #[cold]
    #[inline(never)]
    unsafe fn pose_from_above(&self, bone: u32) -> [[f32; 4]; 2] {
        // SAFETY: see the block; the title's function has this signature.
        unsafe {
            let mut above = bone as i32;
            let last = loop {
                if above == 0 {
                    break 0;
                }
                let last = above;
                above = self.above(last);
                if !self.is_off(above as u32) {
                    break last;
                }
            };
            if last == -1 {
                return read(self.poses.wrapping_add(self.solved as usize * POSE_BYTES));
            }
            let slot: i16 = read(nth(self.slots, last, 2));
            if slot != NO_SLOT {
                return read(self.pose(slot));
            }
            type Solve = unsafe extern "system" fn(usize, *mut Pose, u32);
            let solve = std::mem::transmute::<usize, Solve>(TITLE.load(Ordering::Acquire) + SOLVE.rva);
            let mut pose = Pose([[0.0; 4]; 3]);
            solve(self.skeleton, &mut pose, last as u32);
            [pose.0[0], pose.0[1]]
        }
    }

    #[inline(always)]
    unsafe fn ask_for(&self, bones: usize, i: usize) {
        // SAFETY: see the block.
        unsafe {
            let (bone, slot) = self.bone(bones, i);
            let pose = self.pose(slot);
            for at in [pose, pose.wrapping_add(POSE_BYTES - 1), self.start(bone)] {
                ask_for(at);
            }
        }
    }
}

/// The starting matrix, four columns of four in `start`, after size, turn and place: three rows of four.
#[inline(always)]
fn matrix(start: [F4; 4], turn: F4, place: F4, size: F4) -> [F4; 3] {
    let twice = turn + turn;
    let w = turn.lane::<3>();
    let (yzx, zxy) = (turn.yzx(), turn.zxy());
    let (twice_yzx, twice_zxy) = (twice.yzx(), twice.zxy());
    // [xz+yw, yx+zw, zy+xw], [xy-zw, yz-xw, zx-yw] and 1-[yy+zz, zz+xx, xx+yy], all twice.
    let plus = zxy.times_plus(twice, twice_yzx * w);
    let minus = w.times_from(twice_zxy, yzx * twice);
    let across = twice_yzx.times_less(yzx, F4::splat(1.0));
    let across = twice_zxy.times_from(zxy, -across);
    let x = minus.with_first(across).with_second(plus) * size.lane::<0>();
    let y = plus.with_first(minus).with_second(across) * size.lane::<1>();
    let z = across.with_first(plus).with_second(minus) * size.lane::<2>();
    let after = |first: F4, column: F4| z.times_plus(column.lane::<2>(), y.times_plus(column.lane::<1>(), first));
    let [c0, c1, c2, c3] = start;
    let columns = [
        after(c0.lane::<0>() * x, c0),
        after(c1.lane::<0>() * x, c1),
        after(c2.lane::<0>() * x, c2),
        after(c3.lane::<0>().times_plus(x, place), c3),
    ];
    let [row0, row1, row2, _] = F4::turned(columns);
    [row0, row1, row2]
}

/// In place of +0x534dba0: the matrices of the `count` bones numbered in `bones`, 48 bytes each, to `out`.
///
/// # Safety
/// [`crate::four::supported`]; what the title hands its own function.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
unsafe extern "system" fn matrices(skeleton: usize, out: usize, count: u32, bones: usize) {
    let count = count as usize;
    if count == 0 {
        return;
    }
    // SAFETY: the caller's promise.
    unsafe {
        let tables = Tables::new(skeleton);
        for i in 0..count.min(AHEAD) {
            tables.ask_for(bones, i);
        }
        for i in 0..count {
            let (bone, slot) = tables.bone(bones, i);
            let (turn, place, size) = if tables.is_off(bone) {
                let [turn, place] = tables.pose_from_above(bone);
                (F4::new(turn), F4::new(place), F4::splat(0.0))
            } else {
                let pose = tables.pose(slot);
                (four(pose), four(pose + 16), four(pose + 32))
            };
            let start = tables.start(bone);
            let start = std::array::from_fn(|column| four(start.wrapping_add(column * 16)));
            for (row, value) in matrix(start, turn, place, size).into_iter().enumerate() {
                value.store((out + i * POSE_BYTES + row * 16) as *mut f32);
            }
            if i + AHEAD < count {
                tables.ask_for(bones, i + AHEAD);
            }
        }
    }
}

/// Puts the function in.
///
/// # Safety
/// The title's image is mapped at `base` for `size` bytes and stays mapped; no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn install(base: usize, size: usize) {
    if !crate::title_function::wanted("HAYT_BONE_MATRICES") {
        return;
    }
    // SAFETY: the caller's promise.
    match unsafe { put_in(base, size) } {
        Ok(()) => tracing::info!("bone matrices: the function is ours (HAYT_BONE_MATRICES)"),
        Err(why) => tracing::warn!("bone matrices: the function stays the title's: {why}"),
    }
}

/// # Safety
/// As [`install`].
#[cfg(windows)]
unsafe fn put_in(base: usize, size: usize) -> Result<(), String> {
    if !crate::four::supported() {
        return Err("no AVX2 and FMA here".to_owned());
    }
    // SAFETY: the caller's promise; ours has the title's signature. The frame is read once the image reaches past it.
    unsafe {
        let frame = MATRICES.rva + MATRICES.entry.len();
        if !SOLVE.is_in(base, size)
            || size < frame + FRAME.len()
            || std::slice::from_raw_parts((base + frame) as *const u8, FRAME.len()) != FRAME
        {
            return Err("the code around it is not the code expected".to_owned());
        }
        TITLE.store(base, Ordering::Release);
        crate::title_function::replace_all(base, size, &[(&MATRICES, matrices as *const () as usize)])
    }
}

#[cfg(test)]
mod tests;
