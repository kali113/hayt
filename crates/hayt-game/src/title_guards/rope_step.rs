//! Ropes move by the time that passed, not by a thirtieth of a second in every
//! frame.
//!
//! Once a frame the title hands its rope manager the frame's time, and the
//! step of the ropes is 1/30 s whatever that time: at 60 frames a second they
//! fall and swing at twice their speed, at 120 at four times. The solver is
//! made for a step that changes (it scales a rope's speed by this step over
//! the last one). In frames under 1/31 s the step is the frame's time. What
//! the solver takes once a step (the drag of the air and of the water, the
//! push of the wind, the rub at a contact) is scaled by the step, and a rope's
//! age, which counts frames, goes up 30 times a second. In longer frames every
//! number is the title's.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, PoisonError};

#[cfg(windows)]
use super::Title;
use super::asm::Code;
use super::{SHORT_FRAME, Site};

/// `step(manager, seconds)`, all of it: the step 1/30 in the manager at 10h,
/// the time at 14h, a count at 18h back to 0.
const STEP: Site = Site {
    at: 0x476_CC10,
    bytes: &[
        0xC7, 0x41, 0x10, 0x89, 0x88, 0x08, 0x3D, 0xC5, 0xFA, 0x11, 0x49, 0x14, 0xC7, 0x41, 0x18,
        0, 0, 0, 0, 0xC3,
    ],
};
/// `vbroadcastss xmm7, [rsi+0xcc]`: the drag of the air.
const AIR: Site = Site {
    at: 0x476_CD32,
    bytes: &[0xC4, 0xE2, 0x79, 0x18, 0xBE, 0xCC, 0, 0, 0],
};
/// `vmovss xmm13, [rsi+0xc0]`: the push of the wind.
const WIND: Site = Site {
    at: 0x476_CE06,
    bytes: &[0xC5, 0x7A, 0x10, 0xAE, 0xC0, 0, 0, 0],
};
/// `vbroadcastss xmm2, [rip+..]`, 0.2: the drag of the water.
const WATER: Site = Site {
    at: 0x476_CF6F,
    bytes: &[0xC4, 0xE2, 0x79, 0x18, 0x15, 0x14, 0xD0, 0x9E, 0x01],
};
const WATER_SHARE: usize = 0x615_9F8C;
/// `vbroadcastss xmm0, [r12+0xc]`: the rub at a contact.
const CONTACT: Site = Site {
    at: 0x476_D55D,
    bytes: &[0xC4, 0xC2, 0x79, 0x18, 0x44, 0x24, 0x0C],
};
/// `inc eax; mov [rsi+0xec], eax`: a rope's age.
const AGE: Site = Site {
    at: 0xC6_9F56,
    bytes: &[0xFF, 0xC0, 0x89, 0x86, 0xEC, 0, 0, 0],
};
const SITES: [&Site; 6] = [&STEP, &AIR, &WIND, &WATER, &CONTACT, &AGE];

/// The title's step in seconds, and the longest.
const TITLE_STEP: f32 = 1.0 / 30.0;
/// How many times as long as the last a step may be: the solver multiplies a
/// rope's movement by that ratio without a limit of its own.
const GROWTH: f32 = 4.0;

/// This frame's step in thirtieths of a second (f32 bits), for the solver.
static SHARE: AtomicU32 = AtomicU32::new(1.0f32.to_bits());
/// How much older the ropes get in this frame.
static OLDER: AtomicU32 = AtomicU32::new(1);
static PACE: Mutex<Pace> = Mutex::new(Pace::new());

/// What one frame's step leaves for the next.
struct Pace {
    last: f32,
    part: f32,
}

impl Pace {
    const fn new() -> Pace {
        Pace {
            last: TITLE_STEP,
            part: 0.0,
        }
    }

    /// The step of a frame of `time` seconds, and the whole thirtieths of a
    /// second that end in it, 0 or 1.
    fn next(&mut self, time: f32) -> (f32, u32) {
        if time.is_nan() || time >= SHORT_FRAME {
            *self = Pace::new();
            return (TITLE_STEP, 1);
        }
        let mut step = time.max(0.0);
        // After a step of no length the solver takes the ratio 1 itself.
        if self.last > 0.0 {
            step = step.min(self.last * GROWTH);
        }
        self.last = step;
        self.part += step * 30.0;
        let older = u32::from(self.part >= 1.0);
        self.part -= older as f32;
        (step, older)
    }
}

/// In place of the title's function.
extern "system" fn step(manager: usize, time: f32) {
    let (step, older) = PACE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .next(time);
    SHARE.store((step * 30.0).to_bits(), Ordering::Release);
    OLDER.store(older, Ordering::Release);
    // SAFETY: the three fields the title's function writes, of its argument.
    unsafe {
        ((manager + 0x10) as *mut f32).write(step);
        ((manager + 0x14) as *mut f32).write(time);
        ((manager + 0x18) as *mut u32).write(0);
    }
}

/// `push rax; mov rax, SHARE; vmulss reg, reg, [rax]; pop rax`, `modrm` and
/// `vex` naming the register. Flags are not touched.
fn scaled(code: &mut Code, vex: u8, modrm: u8) {
    code.add(&[0x50])
        .load([0x48, 0xB8], SHARE.as_ptr() as usize)
        .add(&[0xC5, vex, 0x59, modrm, 0x58]);
}

/// `load` (one float into a register's lowest lane), scaled, then into all four.
fn drag_stub(load: &[u8], vex: u8, modrm: u8, spread: &[u8], behind: usize) -> Vec<u8> {
    let mut code = Code::default();
    code.add(load);
    scaled(&mut code, vex, modrm);
    code.add(spread).leave(behind).done()
}

fn air_stub(behind: usize) -> Vec<u8> {
    // vmovss xmm7, [rsi+0xcc]; vmulss xmm7, xmm7, [rax]; vshufps xmm7, xmm7, xmm7, 0
    let load = [0xC5, 0xFA, 0x10, 0xBE, 0xCC, 0, 0, 0];
    drag_stub(&load, 0xC2, 0x38, &[0xC5, 0xC0, 0xC6, 0xFF, 0x00], behind)
}

fn wind_stub(behind: usize) -> Vec<u8> {
    drag_stub(WIND.bytes, 0x12, 0x28, &[], behind)
}

fn water_stub(constant: usize, behind: usize) -> Vec<u8> {
    let mut code = Code::default();
    // push rax; mov rax, constant; vmovss xmm2, [rax]; pop rax
    code.add(&[0x50])
        .load([0x48, 0xB8], constant)
        .add(&[0xC5, 0xFA, 0x10, 0x10, 0x58]);
    scaled(&mut code, 0xEA, 0x10);
    // vshufps xmm2, xmm2, xmm2, 0
    code.add(&[0xC5, 0xE8, 0xC6, 0xD2, 0x00])
        .leave(behind)
        .done()
}

fn contact_stub(behind: usize) -> Vec<u8> {
    // vmovss xmm0, [r12+0xc]
    let load = [0xC4, 0xC1, 0x7A, 0x10, 0x44, 0x24, 0x0C];
    drag_stub(&load, 0xFA, 0x00, &[0xC5, 0xF8, 0xC6, 0xC0, 0x00], behind)
}

fn age_stub(behind: usize) -> Vec<u8> {
    let mut code = Code::default();
    // push rdx; mov rdx, OLDER; add eax, [rdx]; pop rdx
    code.add(&[0x52])
        .load([0x48, 0xBA], OLDER.as_ptr() as usize)
        .add(&[0x03, 0x02, 0x5A]);
    code.add(&AGE.bytes[2..]).leave(behind).done()
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&SITES) }?;
    let constant = title.address(WATER_SHARE, 4)?;
    let behind = |site: &Site| title.base + site.at + site.bytes.len();
    let stubs = [
        (AIR, air_stub(behind(&AIR))),
        (WIND, wind_stub(behind(&WIND))),
        (WATER, water_stub(constant, behind(&WATER))),
        (CONTACT, contact_stub(behind(&CONTACT))),
        (AGE, age_stub(behind(&AGE))),
    ];
    // SAFETY: a whole function replaced by one of its signature, and whole
    // instructions, compared above, that no branch enters but at the first;
    // the stubs do what they did. Until the first step the shares are 1.
    unsafe {
        title.together(|edits| {
            for (site, stub) in &stubs {
                edits.jump(site.at, site.bytes.len(), stub)?;
            }
            // The first instruction is enough for the jump: nothing returns here.
            edits.replace(STEP.at, 7, step as *const () as usize)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How far an hour of `frames` takes a rope at one unit a second, and the
    /// age it gets, against the seconds that passed.
    fn an_hour(frames: impl Fn(u32) -> f32) -> (f64, u64, f64) {
        let mut pace = Pace::new();
        let (mut moved, mut age, mut passed, mut frame) = (0f64, 0u64, 0f64, 0);
        while passed < 3600.0 {
            let time = frames(frame);
            let (step, older) = pace.next(time);
            moved += f64::from(step);
            age += u64::from(older);
            passed += f64::from(time);
            frame += 1;
        }
        (moved, age, passed)
    }

    #[test]
    fn ropes_take_as_long_at_every_rate_above_the_titles() {
        let uneven =
            |f: u32| -> f32 { [1.0 / 120.0, 1.0 / 47.0, 1.0 / 90.0, 1.0 / 33.0][f as usize % 4] };
        let rates: [fn(u32) -> f32; 3] = [|_| 1.0 / 60.0, |_| 1.0 / 120.0, uneven];
        for frames in rates {
            let (moved, age, passed) = an_hour(frames);
            assert!((moved - passed).abs() < 1.0 / 30.0, "{moved} of {passed}");
            assert!((age as f64 / 30.0 - passed).abs() < 2.0 / 30.0, "{age}");
        }
    }

    #[test]
    fn thirty_frames_a_second_and_slower_are_the_titles() {
        let mut pace = Pace::new();
        for time in [1.0 / 30.0, 0.0333, 0.0330, 0.05, 1.0] {
            assert_eq!(pace.next(time), (TITLE_STEP, 1));
        }
        assert_eq!((TITLE_STEP * 30.0).to_bits(), 1.0f32.to_bits());
    }

    #[test]
    fn a_step_grows_four_times_at_the_most() {
        let mut pace = Pace::new();
        pace.next(0.001);
        assert_eq!(pace.next(0.03).0, 0.004);
    }

    /// The title's instructions with registers filled in and read out.
    #[cfg(windows)]
    #[test]
    fn the_solver_takes_its_shares_by_the_step() {
        use crate::title_guards::testing::Image;
        let image = Image::new(&SITES);
        image.write(WATER_SHARE, &0.2f32.to_le_bytes());
        // push rsi; push r12; sub rsp, 28h; movups [rsp], xmm7; movups [rsp+10h], xmm13;
        // mov rsi, rcx; mov r12, rcx; mov eax, edx
        let enter: &[u8] = &[
            0x56, 0x41, 0x54, 0x48, 0x83, 0xEC, 0x28, 0x0F, 0x11, 0x3C, 0x24, 0x44, 0x0F, 0x11,
            0x6C, 0x24, 0x10, 0x48, 0x89, 0xCE, 0x49, 0x89, 0xCC, 0x89, 0xD0,
        ];
        // movups xmm7, [rsp]; movups xmm13, [rsp+10h]; add rsp, 28h; pop r12; pop rsi; ret
        let leave: &[u8] = &[
            0x0F, 0x10, 0x3C, 0x24, 0x44, 0x0F, 0x10, 0x6C, 0x24, 0x10, 0x48, 0x83, 0xC4, 0x28,
            0x41, 0x5C, 0x5E, 0xC3,
        ];
        // Into xmm0 the lane asked for: vshufps xmm0, xmmN, xmmN, 0x55 (the second).
        let results: [(&Site, &[u8]); 4] = [
            (&AIR, &[0xC5, 0xC0, 0xC6, 0xC7, 0x55]),
            (&WIND, &[0xC4, 0xC1, 0x10, 0xC6, 0xC5, 0x00]),
            (&WATER, &[0xC5, 0xE8, 0xC6, 0xC2, 0x55]),
            (&CONTACT, &[0xC5, 0xF8, 0xC6, 0xC0, 0x55]),
        ];
        for (site, result) in results {
            image.write(site.at - enter.len(), enter);
            image.write(site.at + site.bytes.len(), &[result, leave].concat());
        }
        image.write(AGE.at - enter.len(), enter);
        image.write(AGE.at + AGE.bytes.len(), leave);
        image.refuses_other_code(&SITES, place);
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { place(image.title()) }.unwrap();
        let mut rope = [0f32; 64];
        (rope[0xC0 / 4], rope[0xCC / 4], rope[3]) = (0.5, 0.25, 0.125);
        let rope_at = rope.as_mut_ptr() as usize;
        let share = |site: &Site| {
            // SAFETY: the code just written, for this signature.
            let run: extern "system" fn(usize, u32) -> f32 =
                unsafe { std::mem::transmute(image.base + site.at - enter.len()) };
            run(rope_at, 0)
        };
        let shares = || [share(&AIR), share(&WIND), share(&WATER), share(&CONTACT)];
        let older = |age: u32| {
            // SAFETY: as above; the age is written at 0ECh of the rope.
            let run: extern "system" fn(usize, u32) =
                unsafe { std::mem::transmute(image.base + AGE.at - enter.len()) };
            run(rope_at, age);
            // SAFETY: inside the test's rope.
            unsafe { ((rope_at + 0xEC) as *const u32).read() }
        };
        // SAFETY: the function the test replaced, with its signature.
        let title: extern "system" fn(usize, f32) =
            unsafe { std::mem::transmute(image.base + STEP.at) };
        let mut manager = [9u32; 8];
        let mut frame = |time: f32| {
            title(manager.as_mut_ptr() as usize, time);
            assert_eq!([manager[5], manager[6]], [time.to_bits(), 0]);
            f32::from_bits(manager[4])
        };
        assert_eq!(frame(1.0 / 30.0), TITLE_STEP);
        assert_eq!(shares(), [0.25, 0.5, 0.2, 0.125]);
        assert_eq!(older(7), 8);
        assert_eq!(frame(1.0 / 120.0), 1.0 / 120.0);
        assert_eq!(
            shares(),
            [0.25, 0.5, 0.2, 0.125].map(|s: f32| s * ((1.0f32 / 120.0) * 30.0))
        );
        assert_eq!(older(7), 7);
    }
}
