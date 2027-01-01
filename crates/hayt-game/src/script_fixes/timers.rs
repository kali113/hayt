//! Script timers at high frame rates. The title runs every script once a
//! frame, and its scripts were tuned at 30 frames a second: a wait of ten
//! updates is a third of a second there, and a sixth at 60. The way of mending
//! it is adapted from an earlier GPL-3.0-or-later project (see NOTICE).
//!
//! The interpreter jumps through a table with a place for each of its codes.
//! It is given a copy of that table with three codes more at its end, which no
//! program of the title can hold, and small stubs of ours behind them: two put
//! a value of [`Timing::values`] on the stack, as the title's own loads of a
//! byte and of a word put a constant there, and one reads a number of an
//! object and fits it to the frame. When a program is loaded, the one
//! instruction a row names is turned into one of ours. Its constant is read
//! from the instruction itself then, so none is kept here, and what a row
//! stores of the program is the instruction's two bytes of code.
//!
//! Once a frame, before the scripts run, each value in use is worked out anew
//! from the time the last frames took ([`Clock`]). At 30 frames a second that
//! gives the script's own constant. A frame that is not run (paused) or not
//! real (made by frame generation) runs no scripts, and counts for nothing.

// Outside Windows nothing installs it.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, PoisonError};

mod rows;

/// No rows of fixed bytes: what this group writes depends on the constant it
/// finds in the program, so it is made as the program loads ([`mend`]).
pub(super) const ROWS: &[super::Row] = &[];

/// The fix's name in the log.
pub(super) const FIX: &str = "waits and steps timed by the frame";

/// A frame of the console, in seconds.
const CONSOLE_STEP: f64 = 1.0 / 30.0;
/// This near to the console's time the script's own constant stands.
const SAME: f64 = 0.01;
/// The frames the clock remembers: 500 updates (16.7 s) up to 490 a second.
const FRAMES: usize = 8192;
/// The parts of 0 to 1 in which a share read from an object is fitted.
const PARTS: usize = 64;

/// How a constant follows the frame time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Rule {
    /// An integer limit a counter of updates is compared with (`>=`, `>`): as
    /// many of the last frames as fill the same time.
    Count,
    /// A count compared with `==`: as [`Rule::Count`], but it moves only when
    /// it is off by more than an eighth, so the counter does not step over it.
    Mark,
    /// Added or taken off in every update.
    Step,
    /// The share of the way to a target that every update goes.
    Share,
    /// A factor of every update.
    Power,
    /// A length of time every update divides by.
    Span,
}

impl Rule {
    /// Whether the 32 bits read from a script make sense for the rule.
    fn admits(self, bits: u32) -> bool {
        let value = f32::from_bits(bits);
        match self {
            Rule::Count | Rule::Mark => (1..=500).contains(&bits),
            Rule::Step => value.is_finite() && value != 0.0,
            Rule::Share => value > 0.0 && value < 1.0,
            Rule::Power | Rule::Span => value.is_finite() && value > 0.0,
        }
    }

    /// The 32 bits to load in this frame, for the script's own `constant`;
    /// `before` are those of the last frame.
    fn bits(self, constant: u32, before: u32, clock: &Clock) -> u32 {
        let count = || {
            let own = f64::from(constant);
            let frames = clock.frames(own * CONSOLE_STEP);
            if (f64::from(frames) - own).abs() <= own * SAME {
                constant
            } else {
                frames
            }
        };
        let updates = clock.updates();
        let own = f64::from(f32::from_bits(constant));
        let value = match self {
            Rule::Count => return count(),
            Rule::Mark => {
                let now = count();
                return if now.abs_diff(before) > before / 8 {
                    now
                } else {
                    before
                };
            }
            _ if updates == 1.0 => return constant,
            Rule::Step => own * updates,
            Rule::Share => share(own, updates),
            Rule::Power => own.powf(updates),
            Rule::Span => own / updates,
        };
        (value as f32).to_bits()
    }
}

/// The share of the way that `updates` updates of the console go, each `share`.
fn share(share: f64, updates: f64) -> f64 {
    1.0 - (1.0 - share).powf(updates)
}

/// The time of the last frames in which the scripts ran.
struct Clock {
    /// When each frame ended, in seconds; a ring, the newest at `head`.
    ends: Vec<f64>,
    head: usize,
    step: f64,
}

impl Clock {
    /// Before the first frame: as if the title had run at 30 a second.
    fn new() -> Self {
        let ends = (0..FRAMES)
            .map(|i| (i as f64 - (FRAMES - 1) as f64) * CONSOLE_STEP)
            .collect();
        Clock {
            ends,
            head: FRAMES - 1,
            step: CONSOLE_STEP,
        }
    }

    /// A frame of `step` seconds. What is no step of a frame is left out.
    fn add(&mut self, step: f32) {
        if !(step > 0.0 && step < 1.0) {
            return;
        }
        self.step = f64::from(step);
        let end = self.ends[self.head] + self.step;
        self.head = (self.head + 1) % FRAMES;
        self.ends[self.head] = end;
    }

    /// The updates of the console the last frame stands for; one within 1 %.
    fn updates(&self) -> f64 {
        let updates = self.step / CONSOLE_STEP;
        if (updates - 1.0).abs() <= SAME {
            1.0
        } else {
            updates
        }
    }

    /// How many of the last frames come nearest to `seconds`, at least one.
    fn frames(&self, seconds: f64) -> u32 {
        let took =
            |count: usize| self.ends[self.head] - self.ends[(self.head + FRAMES - count) % FRAMES];
        // The first count that takes as long, then the nearer of it and the
        // one before.
        let (mut low, mut high) = (1, FRAMES - 1);
        while low < high {
            let middle = (low + high) / 2;
            if took(middle) >= seconds {
                high = middle;
            } else {
                low = middle + 1;
            }
        }
        if low > 1 && seconds - took(low - 1) < took(low) - seconds {
            low -= 1;
        }
        low as u32
    }
}

/// What the field stub reads: the parts, the factor of a step, and for each
/// part the line a share in it goes by: near 1 and above 30 frames a second the
/// line is coarse.
fn field_table(updates: f64) -> [f32; 2 + 2 * PARTS] {
    let mut table = [0.0; 2 + 2 * PARTS];
    table[0] = PARTS as f32;
    table[1] = updates as f32;
    let start = |part: usize| part as f64 / PARTS as f64;
    for part in 0..PARTS {
        let at = |x: f64| if updates == 1.0 { x } else { share(x, updates) };
        let factor = (at(start(part + 1)) - at(start(part))) * PARTS as f64;
        table[2 + 2 * part] = factor as f32;
        table[3 + 2 * part] = (at(start(part)) - factor * start(part)) as f32;
    }
    table
}

/// The interpreter's code of an instruction is the two bytes at its start,
/// as a number, times this.
const CODE_FACTOR: u16 = 0x3315;

/// The title's load of a byte, of a word, and of a number of an object.
const TITLE_CODES: [u16; 3] = [45, 46, 60];
/// Our codes, the three after the title's last, which lead to our stubs in the
/// same order.
const OUR_CODES: [u16; 3] = [530, 531, 532];

/// The two bytes that an instruction of `code` starts with.
const fn code_bytes(code: u16) -> [u8; 2] {
    // The factor is odd, so it has an inverse: Newton's rule doubles its bits.
    let mut inverse = CODE_FACTOR;
    let mut round = 0;
    while round < 4 {
        inverse = inverse.wrapping_mul(2u16.wrapping_sub(CODE_FACTOR.wrapping_mul(inverse)));
        round += 1;
    }
    code.wrapping_mul(inverse).to_le_bytes()
}

/// Which of the title's instructions a row names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Form {
    /// Three bytes: puts the byte that follows the code on the stack.
    Byte,
    /// Six bytes: the same with 32 bits.
    Word,
    /// Three bytes: puts a number of an object on the stack, the byte that
    /// follows saying where it is in the object.
    Field,
}

impl Form {
    fn signature(self) -> [u8; 2] {
        code_bytes(TITLE_CODES[self as usize])
    }

    fn operand_len(self) -> usize {
        if self == Form::Word { 4 } else { 1 }
    }
}

/// One program's instructions, written all or none.
#[derive(Debug, Clone, Copy)]
pub(super) struct TimeRow {
    pub(super) program: u32,
    pub(super) code_len: u32,
    /// Where each instruction starts, what it is, and how its constant
    /// follows the frame time.
    pub(super) edits: &'static [(u32, Form, Rule)],
}

/// How the interpreter unscrambles an instruction's operand: each byte by its
/// place in the operand alone. Read from the title when it is loaded.
#[derive(Debug, Clone, Copy)]
pub(super) struct Cipher {
    pub(super) key: [u8; 8],
    pub(super) factor: u8,
}

impl Cipher {
    fn read(self, operand: &[u8]) -> u32 {
        let mut bytes = [0; 4];
        for ((to, &from), key) in bytes.iter_mut().zip(operand).zip(self.key) {
            *to = (from ^ key).wrapping_mul(self.factor);
        }
        u32::from_le_bytes(bytes)
    }

    /// The byte to write as the first of an operand so that it reads as
    /// `value`; none if the factor is even.
    fn write_first(self, value: u8) -> Option<u8> {
        (0..=255u8).find(|&byte| (byte ^ self.key[0]).wrapping_mul(self.factor) == value)
    }
}

/// The values the stubs load, and what they are worked out from.
pub(super) struct Timing {
    cipher: Cipher,
    /// A value for each slot; a slot's number is one operand byte.
    values: [AtomicU32; 256],
    /// What the field stub reads, as `f32`.
    fields: [AtomicU32; 2 + 2 * PARTS],
    /// The rule and constant of each slot in use, and the clock.
    state: Mutex<(Vec<(Rule, u32)>, Clock)>,
}

impl Timing {
    pub(super) fn new(cipher: Cipher) -> Self {
        let timing = Timing {
            cipher,
            values: [const { AtomicU32::new(0) }; 256],
            fields: [const { AtomicU32::new(0) }; 2 + 2 * PARTS],
            state: Mutex::new((Vec::new(), Clock::new())),
        };
        timing.set_fields(1.0);
        timing
    }

    fn set_fields(&self, updates: f64) {
        for (place, value) in self.fields.iter().zip(field_table(updates)) {
            place.store(value.to_bits(), Ordering::Relaxed);
        }
    }

    /// A frame of `step` seconds is about to run the scripts.
    pub(super) fn frame(&self, step: f32) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let (slots, clock) = &mut *state;
        clock.add(step);
        for (&(rule, constant), value) in slots.iter().zip(&self.values) {
            value.store(
                rule.bits(constant, value.load(Ordering::Relaxed), clock),
                Ordering::Relaxed,
            );
        }
        self.set_fields(clock.updates());
    }

    /// The slot of `constant` under `rule`, made if there is none and room.
    /// Until the next frame it holds the script's own constant.
    fn slot(&self, rule: Rule, constant: u32) -> Option<u8> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let slots = &mut state.0;
        let at = match slots.iter().position(|&slot| slot == (rule, constant)) {
            Some(at) => at,
            None if slots.len() < self.values.len() => {
                self.values[slots.len()].store(constant, Ordering::Relaxed);
                slots.push((rule, constant));
                slots.len() - 1
            }
            None => return None,
        };
        Some(at as u8)
    }

    /// The instruction of `form` at `at`, as ours: its place, code and first
    /// operand byte. None if it is not what the row says.
    fn ours(&self, code: &[u8], at: u32, form: Form, rule: Rule) -> Option<(usize, [u8; 2], u8)> {
        let at = at as usize;
        let instruction = code.get(at..at.checked_add(2 + form.operand_len())?)?;
        if instruction[..2] != form.signature() {
            return None;
        }
        let read = self.cipher.read(&instruction[2..]);
        let operand = match form {
            Form::Field => {
                // The number lies at a multiple of 4: the bit below is free to
                // say that it is a step and not a share.
                let step = match rule {
                    Rule::Step => 1,
                    Rule::Share => 0,
                    _ => return None,
                };
                if !read.is_multiple_of(4) {
                    return None;
                }
                read as u8 | step
            }
            Form::Byte if !matches!(rule, Rule::Count | Rule::Mark) => return None,
            Form::Byte | Form::Word => {
                if !rule.admits(read) {
                    return None;
                }
                self.slot(rule, read)?
            }
        };
        Some((
            at,
            code_bytes(OUR_CODES[form as usize]),
            self.cipher.write_first(operand)?,
        ))
    }

    /// Turns the instructions of `rows` in `code`, that of `program`, into
    /// ours. None if no row is of the program; else whether one was written.
    pub(super) fn mend(&self, rows: &[TimeRow], program: u32, code: &mut [u8]) -> Option<bool> {
        let mut mine = rows.iter().filter(|row| row.program == program).peekable();
        mine.peek()?;
        let Some(row) = mine.find(|row| row.code_len as usize == code.len()) else {
            return Some(false);
        };
        let new: Option<Vec<_>> = row
            .edits
            .iter()
            .map(|&(at, form, rule)| self.ours(code, at, form, rule))
            .collect();
        let Some(new) = new else {
            return Some(false);
        };
        for (at, bytes, operand) in new {
            code[at..at + 2].copy_from_slice(&bytes);
            code[at + 2] = operand;
        }
        Some(true)
    }
}

/// The stub of a load from `values`: the slot's number is the unscrambled
/// operand, which the interpreter has at `[rsp+30h]`, and `r13` leads to the
/// end of its stack. `rax`, `rcx` and the flags are free there.
fn load_stub(values: usize, next: usize, byte: bool) -> Vec<u8> {
    let mut code = vec![0x0F, 0xB6, 0x44, 0x24, 0x30, 0x48, 0xB9]; // movzx eax, byte [rsp+30h]; mov rcx, values
    code.extend_from_slice(&(values as u64).to_le_bytes());
    code.extend_from_slice(&[0x8B, 0x04, 0x81, 0x49, 0x8B, 0x4D, 0x00]); // mov eax, [rcx+rax*4]; mov rcx, [r13]
    if byte {
        // mov [rcx], rax; add qword [r13], 8
        code.extend_from_slice(&[0x48, 0x89, 0x01, 0x49, 0x83, 0x45, 0x00, 0x08]);
    } else {
        // mov [rcx], eax: the title's code at `next` moves the end.
        code.extend_from_slice(&[0x89, 0x01]);
    }
    leave(&mut code, next);
    code
}

/// The stub in place of the title's load of a number of an object: reads it
/// where that one does and puts it on the stack fitted to the frame by
/// `fields` ([`field_table`]). `rdx`, `xmm0` and `xmm1` are free too.
fn field_stub(fields: usize, next: usize) -> Vec<u8> {
    let mut code = vec![
        0x0F, 0xB6, 0x54, 0x24, 0x30, // movzx edx, byte [rsp+30h]
        0x49, 0x8B, 0x45, 0x00, // mov rax, [r13]
        0x81, 0xE2, 0xFC, 0x00, 0x00, 0x00, // and edx, 0FCh
        0x48, 0x8B, 0x48, 0xF8, // mov rcx, [rax-8]
        0xC5, 0xFA, 0x10, 0x44, 0x11, 0x08, // vmovss xmm0, [rcx+rdx+8]
        0x48, 0xB9, // mov rcx, fields
    ];
    code.extend_from_slice(&(fields as u64).to_le_bytes());
    code.extend_from_slice(&[
        0xF6,
        0x44,
        0x24,
        0x30,
        0x01, // test byte [rsp+30h], 1
        0x75,
        0x1B, // jnz step
        0xC5,
        0xFA,
        0x59,
        0x09, // vmulss xmm1, xmm0, [rcx]
        0xC5,
        0xFA,
        0x2C,
        0xD1, // vcvttss2si edx, xmm1
        0x83,
        0xFA,
        PARTS as u8, // cmp edx, PARTS
        0x73,
        0x13, // jae done: no share of 0 to 1 stays as it is
        0xC5,
        0xFA,
        0x59,
        0x44,
        0xD1,
        0x08, // vmulss xmm0, xmm0, [rcx+rdx*8+8]
        0xC5,
        0xFA,
        0x58,
        0x44,
        0xD1,
        0x0C, // vaddss xmm0, xmm0, [rcx+rdx*8+12]
        0xEB,
        0x05, // jmp done
        0xC5,
        0xFA,
        0x59,
        0x41,
        0x04, // step: vmulss xmm0, xmm0, [rcx+4]
        0xC5,
        0xFA,
        0x11,
        0x40,
        0xF8, // done: vmovss [rax-8], xmm0
    ]);
    leave(&mut code, next);
    code
}

/// `jmp [rip]; address`.
fn leave(code: &mut Vec<u8>, address: usize) {
    code.extend_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
    code.extend_from_slice(&(address as u64).to_le_bytes());
}

/// The timing of this title.
static TIMING: std::sync::OnceLock<Timing> = std::sync::OnceLock::new();
/// Its stubs and its clock are in: only then may a program name our codes.
static IN_PLACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a row is of `program`.
pub(super) fn wants(program: u32) -> bool {
    rows::ROWS.iter().any(|row| row.program == program)
}

/// [`Timing::mend`] with the shipped rows, once the stubs are in.
pub(super) fn mend(program: u32, code: &mut [u8]) -> Option<bool> {
    TIMING
        .get()
        .filter(|_| IN_PLACE.load(Ordering::Acquire))?
        .mend(rows::ROWS, program, code)
}

#[cfg(windows)]
mod place;
#[cfg(windows)]
pub(super) use place::install;

#[cfg(test)]
mod tests;
