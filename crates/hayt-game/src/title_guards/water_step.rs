//! The shallow water of shores, pools and puddles moves by the time that
//! passed, not by a thirtieth of a second in every frame.
//!
//! Once a frame the title simulates each of its two waters on the card with a
//! step of 1/30 s: at 60 frames a second waves run at twice their speed, at
//! 120 at four times. In a frame under 1/31 s of `k` thirtieths of a second
//! the water has to go `k` times as far as the title's. A shorter step alone
//! does not do that: each pass is as long as its waves allow, and the number
//! of passes goes in whole ones. So the title's constants are given twice
//! more: to the pass before the simulation with the frame's step, to the
//! simulation with the title's step and a share of the length of each pass.
//! The passes are as few as let none be longer than the title's own, which is
//! what keeps the simulation stable.
//!
//! The first constants also draw the trail of foam behind people and boats in
//! a texture of 8 bits, which loses nothing in a short frame; it gets the
//! title's step, 30 times a second by the title's own clock of that water, or
//! none. In longer frames nothing is changed.

use std::sync::OnceLock;

#[cfg(windows)]
use super::Title;
use super::{SHORT_FRAME, Site};

/// The calls of the constants, of all passes and of the last work before the
/// first pass.
const CONSTANTS_CALL: Site = Site {
    at: 0xAA_2A63,
    bytes: &[0xE8, 0x88, 0xAA, 0xDE, 0xFF],
};
const PASSES_CALL: Site = Site {
    at: 0xAA_2A9A,
    bytes: &[0xE8, 0xA1, 0x02, 0x00, 0x00],
};
const BEFORE_CALL: Site = Site {
    at: 0xAA_2E17,
    bytes: &[0xE8, 0x44, 0x08, 0x00, 0x00],
};
const CONSTANTS: usize = 0x88_D4F0;
const PASSES: usize = 0xAA_2D40;
const BEFORE: usize = 0xAA_3660;
/// `mov eax, [rip+..]`: the most passes in a frame.
const MOST_READ: Site = Site {
    at: 0xAA_2D89,
    bytes: &[0x8B, 0x05, 0xE1, 0xF4, 0x1D, 0x07],
};
const MOST: usize = 0x7C8_2270;
/// `vmovss xmm0, [rip+..]`: the seconds of the frame, the title's game timer.
const TIME_READ: Site = Site {
    at: 0x262_5EC7,
    bytes: &[0xC5, 0xFA, 0x10, 0x05, 0x7D, 0x90, 0x59, 0x08],
};
const FRAME_SECONDS: usize = 0xABB_EF4C;
const SITES: [&Site; 5] = [
    &CONSTANTS_CALL,
    &PASSES_CALL,
    &BEFORE_CALL,
    &MOST_READ,
    &TIME_READ,
];

/// The title's step in seconds.
const TITLE_STEP: f32 = f32::from_bits(0x3d08_8889);
/// The shortest frame counted: a step of nothing would divide by zero.
const LEAST: f32 = 1.0 / 3000.0;
/// What a frame may be longer than whole passes before it gets one more.
const SLACK: f32 = 0.02;

/// Length of the constants the title builds for the water.
const LEN: usize = 112;
/// f32, 0.8: the share of its limit a pass takes.
const SHARE: usize = 0x28;
/// f32, 17.5: divides what flowing against the current costs in a frame.
const CURRENT: usize = 0x38;
/// f32, the drag of the bed in a pass.
const DRAG: usize = 0x40;
/// The entry of the recorder's table that takes a block of constants.
const SET: usize = 0xB8 / 8;

/// In a water: a cell's sides, its level at rest, the reset byte of the last
/// constants, and what its clock has left over.
const SIDES: [usize; 2] = [0x8, 0xC];
const LEVEL: usize = 0x18;
const RESET: usize = 0x2_D1C0;
const REST: usize = 0x2_D2C8;

/// The title's functions and values, by address.
struct At {
    constants: usize,
    passes: usize,
    before: usize,
    most: usize,
    time: usize,
}

static AT: OnceLock<At> = OnceLock::new();

/// What the title's count of passes is made from.
#[derive(Clone, Copy)]
struct Water {
    cell: f32,
    level: f32,
    most: i32,
}

/// One frame of the simulation that is shorter than the title's.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Plan {
    /// The frame in thirtieths of a second.
    thirtieths: f32,
    passes: i32,
    /// A pass against the title's, 1 at the most.
    share: f32,
}

impl Water {
    /// Passes for each second of the step, before they are made whole.
    fn rate(self) -> f32 {
        ((self.level * 9.81).sqrt() + 10.0) / (self.cell * 0.8)
    }

    /// The passes the title makes in a step of `step` seconds.
    fn passes(self, step: f32) -> i32 {
        let whole = (((self.level * 9.81).sqrt() + 10.0) * step / (self.cell * 0.8)).ceil();
        // The title's conversion gives the least number for what has no place.
        let whole = if whole.abs() < 2_147_483_648.0 {
            whole as i32
        } else {
            i32::MIN
        };
        whole.min(self.most).max(1)
    }

    /// The work of a frame of `time` seconds; `None` is the title's own.
    fn plan(self, time: f32) -> Option<Plan> {
        if time.is_nan() || time >= SHORT_FRAME {
            return None;
        }
        let thirtieths = time.max(LEAST) / TITLE_STEP;
        let due = thirtieths * self.passes(TITLE_STEP) as f32;
        let passes = ((due - SLACK).ceil() as i32).max(1);
        Some(Plan {
            thirtieths,
            passes,
            share: (due / passes as f32).min(1.0),
        })
    }

    /// The step from which the title counts `passes`.
    fn step_for(self, passes: i32) -> f32 {
        (passes as f32 - 0.5) / self.rate()
    }
}

/// A block of the title's constants.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Block([u8; LEN]);

impl Block {
    fn get(&self, at: usize) -> f32 {
        f32::from_le_bytes([self.0[at], self.0[at + 1], self.0[at + 2], self.0[at + 3]])
    }

    fn set(&mut self, at: usize, value: f32) {
        self.0[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
}

/// Stands in for the title's recorder while it builds the constants, and keeps
/// them: the function calls entry [`SET`] of the recorder and no other.
#[repr(C)]
struct Catch {
    table: *const [usize; SET + 1],
    slot: u32,
    block: Option<Block>,
}

extern "system" fn caught(catch: *mut Catch, slot: u32, from: *const Block, len: u32) {
    if len as usize == LEN {
        // SAFETY: the object `give` handed in, and a block of `len` bytes.
        unsafe { ((*catch).slot, (*catch).block) = (slot, Some(from.read_unaligned())) };
    }
}

extern "system" fn other() -> usize {
    0
}

type Constants = extern "system" fn(usize, usize, u32, f32);
type Set = extern "system" fn(usize, u32, *const Block, u32);

/// # Safety
/// `at` is readable.
unsafe fn read<T: Copy>(at: usize) -> T {
    // SAFETY: by contract.
    unsafe { std::ptr::read_volatile(at as *const T) }
}

/// The constants the title makes of `water` for `step`, changed by `change`
/// and set in `recorder`. False, and nothing set, if it made no such block.
///
/// # Safety
/// The arguments of the title's own call; `constants` is its function.
unsafe fn give(
    constants: usize,
    water: usize,
    recorder: usize,
    reset: u32,
    step: f32,
    change: impl FnOnce(&mut Block),
) -> bool {
    let mut table = [other as *const () as usize; SET + 1];
    table[SET] = caught as *const () as usize;
    let mut catch = Catch {
        table: &raw const table,
        slot: 0,
        block: None,
    };
    // SAFETY: the title's function with its own arguments, but for the
    // recorder: it uses one slot of its table, which `catch` has.
    unsafe {
        let title: Constants = std::mem::transmute(constants);
        title(water, (&raw mut catch) as usize, reset, step);
    }
    // SAFETY: written by `caught` through the pointer above.
    let Some(mut block) = (unsafe { (&raw const catch.block).read_volatile() }) else {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            println!("title guards   water step: no block of constants, left as it is")
        });
        return false;
    };
    change(&mut block);
    // SAFETY: the recorder's own function for a block of constants, called as
    // the title does; it copies the block before it returns.
    unsafe {
        let set: Set = std::mem::transmute(read::<usize>(read::<usize>(recorder) + 8 * SET));
        set(recorder, catch.slot, &raw const block, LEN as u32);
    }
    true
}

/// This frame's plan for `water`.
///
/// # Safety
/// `water` is one of the title's waters.
unsafe fn planned(at: &At, water: usize) -> Option<(Water, Plan)> {
    // SAFETY: fields the title reads for the same number, and its two globals.
    unsafe {
        let cell = read::<f32>(water + SIDES[0]).min(read(water + SIDES[1]));
        let shape = Water {
            cell,
            level: read(water + LEVEL),
            most: read(at.most),
        };
        shape.plan(read(at.time)).map(|plan| (shape, plan))
    }
}

/// Whether a step of the title's falls in a frame of `time` seconds. The
/// water's clock has moved in this frame already: it has less left than the
/// frame brought only if it took a step off.
fn step_falls(time: f32, rest: f32) -> bool {
    time.is_nan() || time >= SHORT_FRAME || rest < time
}

/// # Safety
/// The arguments of the title's own call; `at` holds its functions.
unsafe fn constants_in(at: &At, water: usize, recorder: usize, reset: u32, step: f32) {
    // SAFETY: by this function's contract; the rest is a field of the water.
    unsafe {
        let step = if step_falls(read(at.time), read(water + REST)) {
            step
        } else {
            0.0
        };
        std::mem::transmute::<usize, Constants>(at.constants)(water, recorder, reset, step);
    }
}

/// The pass before the simulation gets constants with the frame's step, and the
/// title counts the passes from the step on its stack, which nothing reads
/// afterwards.
///
/// # Safety
/// The arguments of the title's own call, `step` on its stack; `at` holds its
/// functions.
unsafe fn passes_in(at: &At, water: usize, recorder: usize, reset: u32, step: *mut f32) {
    // SAFETY: by this function's contract.
    unsafe {
        if let Some((shape, plan)) = planned(at, water) {
            // The title passes one byte of a register here.
            let given = give(
                at.constants,
                water,
                recorder,
                reset & 0xFF,
                TITLE_STEP * plan.thirtieths,
                |block| {
                    block.set(CURRENT, block.get(CURRENT) / plan.thirtieths);
                },
            );
            if given {
                step.write(shape.step_for(plan.passes));
            }
        }
        let title: extern "system" fn(usize, usize, u32, *mut f32) = std::mem::transmute(at.passes);
        title(water, recorder, reset, step);
    }
}

/// Behind the title's last work before the first pass, the simulation gets
/// constants of its own.
///
/// # Safety
/// The arguments of the title's own call; `at` holds its functions.
unsafe fn before_in(at: &At, water: usize, recorder: usize) {
    // SAFETY: by this function's contract. The reset flag is the byte the
    // title passed for the first constants; it clears it after the passes.
    unsafe {
        std::mem::transmute::<usize, extern "system" fn(usize, usize)>(at.before)(water, recorder);
        if let Some((_, plan)) = planned(at, water) {
            let reset: u8 = read(water + RESET);
            give(
                at.constants,
                water,
                recorder,
                reset.into(),
                TITLE_STEP,
                |block| {
                    block.set(SHARE, block.get(SHARE) * plan.share);
                    block.set(DRAG, block.get(DRAG) * plan.share);
                },
            );
        }
    }
}

extern "system" fn constants(water: usize, recorder: usize, reset: u32, step: f32) {
    if let Some(at) = AT.get() {
        // SAFETY: the title's own arguments, and its function.
        unsafe { constants_in(at, water, recorder, reset, step) }
    }
}

extern "system" fn passes(water: usize, recorder: usize, reset: u32, step: *mut f32) {
    if let Some(at) = AT.get() {
        // SAFETY: the title's own arguments, and its functions.
        unsafe { passes_in(at, water, recorder, reset, step) }
    }
}

extern "system" fn before(water: usize, recorder: usize) {
    if let Some(at) = AT.get() {
        // SAFETY: the title's own arguments, and its functions.
        unsafe { before_in(at, water, recorder) }
    }
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&SITES) }?;
    let at = At {
        constants: title.address(CONSTANTS, 1)?,
        passes: title.address(PASSES, 1)?,
        before: title.address(BEFORE, 1)?,
        most: title.address(MOST, 4)?,
        time: title.address(FRAME_SECONDS, 4)?,
    };
    AT.set(at).map_err(|_| "placed twice".to_string())?;
    let calls = [
        (CONSTANTS_CALL, constants as *const () as usize),
        (PASSES_CALL, passes as *const () as usize),
        (BEFORE_CALL, before as *const () as usize),
    ];
    // SAFETY: three calls, compared above, made ones of hooks that have the
    // signatures of what was called; the three only work together.
    unsafe {
        title.together(|edits| {
            for (site, hook) in calls {
                edits.call(site.at, hook)?;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    #[test]
    fn the_calls_and_the_reads_are_the_titles() {
        let reaches = |site: &Site, operand: usize| {
            let by = i32::from_le_bytes(site.bytes[operand..operand + 4].try_into().unwrap());
            (site.at + site.bytes.len()).wrapping_add_signed(by as isize)
        };
        assert_eq!(reaches(&CONSTANTS_CALL, 1), CONSTANTS);
        assert_eq!(reaches(&PASSES_CALL, 1), PASSES);
        assert_eq!(reaches(&BEFORE_CALL, 1), BEFORE);
        assert_eq!(reaches(&MOST_READ, 2), MOST);
        assert_eq!(reaches(&TIME_READ, 4), FRAME_SECONDS);
    }

    /// An hour of frames: how far the water goes, in seconds of the title's
    /// own, and the seconds that passed.
    fn an_hour(water: Water, frames: impl Fn(u32) -> f32) -> (f64, f64) {
        let own = water.passes(TITLE_STEP);
        let (mut gone, mut passed, mut frame) = (0f64, 0f64, 0);
        while passed < 3600.0 {
            let time = frames(frame);
            let thirtieths = match water.plan(time) {
                Some(plan) => {
                    assert_eq!(water.passes(water.step_for(plan.passes)), plan.passes);
                    assert!(plan.share <= 1.0, "no pass is longer than the title's");
                    f64::from(plan.passes as f32 * plan.share / own as f32)
                }
                None => 1.0,
            };
            gone += thirtieths * f64::from(TITLE_STEP);
            passed += f64::from(time);
            frame += 1;
        }
        (gone, passed)
    }

    #[test]
    fn waves_go_as_far_at_every_rate_above_the_titles() {
        let water = Water {
            cell: 0.25,
            level: 2.0,
            most: 3,
        };
        let uneven =
            |f: u32| -> f32 { [1.0 / 120.0, 1.0 / 47.0, 1.0 / 90.0, 1.0 / 33.0][f as usize % 4] };
        let rates: [fn(u32) -> f32; 3] = [|_| 1.0 / 60.0, |_| 1.0 / 120.0, uneven];
        for frames in rates {
            let (gone, passed) = an_hour(water, frames);
            // The slack of a pass count, a fiftieth of a pass, at the most.
            assert!((gone / passed - 1.0).abs() < 0.021, "{gone} of {passed}");
        }
        for time in [1.0 / 30.0, 0.0332, 0.05, f32::NAN] {
            assert_eq!(water.plan(time), None);
        }
    }

    thread_local! {
        /// What the title's functions and the recorder were handed.
        static SEEN: RefCell<Vec<(&'static str, f32)>> = const { RefCell::new(Vec::new()) };
    }

    fn saw(what: &'static str, value: f32) {
        SEEN.with_borrow_mut(|seen| seen.push((what, value)));
    }

    /// As the title's: a block of constants, through entry SET of the recorder.
    extern "system" fn title_constants(_water: usize, recorder: usize, _reset: u32, step: f32) {
        let mut block = Block([0; LEN]);
        for (at, value) in [(0, step), (SHARE, 0.8), (CURRENT, 17.5), (DRAG, 0.5)] {
            block.set(at, value);
        }
        // SAFETY: a recorder's first word is its table.
        let set: Set =
            unsafe { std::mem::transmute(read::<usize>(read::<usize>(recorder) + 8 * SET)) };
        set(recorder, 3, &block, LEN as u32);
    }
    extern "system" fn recorder_set(_recorder: usize, slot: u32, from: *const Block, _len: u32) {
        assert_eq!(slot, 3);
        // SAFETY: a block of the title's.
        let block = unsafe { *from };
        for (what, at) in [
            ("step", 0),
            ("share", SHARE),
            ("current", CURRENT),
            ("drag", DRAG),
        ] {
            saw(what, block.get(at));
        }
    }
    extern "system" fn title_passes(_water: usize, _recorder: usize, _reset: u32, step: *mut f32) {
        // SAFETY: the step on the caller's stack.
        saw("passes", unsafe { *step });
    }
    extern "system" fn title_before(_water: usize, _recorder: usize) {
        saw("before", 0.0);
    }

    #[test]
    fn the_simulation_gets_constants_by_the_frame() {
        let table = {
            let mut table = [0usize; SET + 1];
            table[SET] = recorder_set as *const () as usize;
            table
        };
        let table_at = &raw const table as usize;
        let recorder = &raw const table_at as usize;
        let mut water = vec![0u32; REST / 4 + 1];
        (water[2], water[3], water[LEVEL / 4]) =
            (0.25f32.to_bits(), 0.25f32.to_bits(), 2.0f32.to_bits());
        let water = water.as_mut_ptr() as usize;
        let (most, mut time) = (3i32, 1.0f32 / 30.0);
        let at = At {
            constants: title_constants as *const () as usize,
            passes: title_passes as *const () as usize,
            before: title_before as *const () as usize,
            most: &raw const most as usize,
            time: &raw mut time as usize,
        };
        let frame = || {
            let mut step = TITLE_STEP;
            // SAFETY: the test's water, recorder and functions.
            unsafe {
                constants_in(&at, water, recorder, 0, step);
                passes_in(&at, water, recorder, 0, &mut step);
                before_in(&at, water, recorder);
            }
            SEEN.take()
        };
        let whole = |step| {
            [
                ("step", step),
                ("share", 0.8),
                ("current", 17.5),
                ("drag", 0.5),
            ]
        };
        // At 30: the title's constants, once, and its step.
        let mut expected = whole(TITLE_STEP).to_vec();
        expected.extend([("passes", TITLE_STEP), ("before", 0.0)]);
        assert_eq!(frame(), expected);

        // SAFETY: the frame's time, which nothing else reads now.
        unsafe { (&raw mut time).write_volatile(1.0 / 120.0) };
        // The clock has more left than the frame: no step for the foam.
        // SAFETY: inside the test's water.
        unsafe { ((water + REST) as *mut f32).write(0.02) };
        let seen = frame();
        let shape = Water {
            cell: 0.25,
            level: 2.0,
            most,
        };
        let plan = shape.plan(1.0 / 120.0).unwrap();
        assert_eq!(seen[0], ("step", 0.0), "no foam step");
        assert_eq!(seen[4], ("step", TITLE_STEP * plan.thirtieths));
        assert_eq!(seen[6], ("current", 17.5 / plan.thirtieths));
        assert_eq!(seen[8], ("passes", shape.step_for(plan.passes)));
        assert_eq!(
            seen[9..],
            [
                ("before", 0.0),
                ("step", TITLE_STEP),
                ("share", 0.8 * plan.share),
                ("current", 17.5),
                ("drag", 0.5 * plan.share)
            ]
        );
    }

    #[test]
    fn the_foam_gets_thirty_steps_a_second() {
        let (mut rest, mut steps) = (0.0f32, 0);
        for _ in 0..120 * 60 {
            let time = 1.0 / 120.0;
            rest += time;
            if rest >= TITLE_STEP {
                rest -= TITLE_STEP;
            }
            steps += u32::from(step_falls(time, rest));
        }
        assert!((1799..=1801).contains(&steps), "{steps}");
    }
}
