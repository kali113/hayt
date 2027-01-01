//! Faults of the title's own scripts, mended in a program's code each time the
//! title loads it, for the supported build only. The way of doing it is
//! adapted from an earlier GPL-3.0-or-later project (see NOTICE).
//!
//! The title reads a script program, relocates it and finishes it in one call;
//! a hook in place of that call sees the program before anything can run it.
//! A fix is data, a few [`Row`]s: the bytes that must be there, and as many
//! bytes in their place. Nothing of a script is kept here beyond those tiny
//! signatures.
//!
//! A program is told by the 32-bit name key that the title's own code uses for
//! it and by the length of its code. All rows of one fix for one program are
//! written together or not at all: if the length or any byte differs, that fix
//! leaves the program as it is and says so once in the log.
//!
//! Only the program just loaded is touched, by the thread that loads it, so
//! loads on several threads do not meet. Its code is one run of bytes, whole
//! by the time the title's call returns.
//!
//! Each group of fixes keeps its rows in a file of its own, and its tests use
//! made-up programs ([`testing`]). On by default; `HAYT_SCRIPT_FIXES=0`
//! leaves all of them out.

use std::collections::BTreeSet;
use std::sync::Mutex;

mod engine_timers;
mod minigames;
mod missions;
mod picks;
#[cfg(test)]
// For the groups: not all of them use all of it.
#[allow(dead_code)]
mod testing;
mod timers;

/// Every group's rows.
const GROUPS: [&[Row]; 5] = [missions::ROWS, minigames::ROWS, picks::ROWS, timers::ROWS, engine_timers::ROWS];

/// One change in one program's code: at `at`, `from` becomes `to`.
#[derive(Debug, Clone, Copy)]
pub(super) struct Row {
    /// What the row is part of, in plain words, as the log names it. Rows of
    /// one `fix` and one `program` are written all together or not at all.
    pub(super) fix: &'static str,
    /// The name key of the program, as the title's own code has it.
    pub(super) program: u32,
    /// The length of the program's code in bytes.
    pub(super) code_len: u32,
    /// Where in the code the bytes are.
    pub(super) at: u32,
    /// The bytes that must be there.
    pub(super) from: &'static [u8],
    /// What is written in their place, as many bytes.
    pub(super) to: &'static [u8],
}

impl Row {
    fn fits(&self, code: &[u8]) -> bool {
        let at = self.at as usize;
        code.len() == self.code_len as usize
            && self.to.len() == self.from.len()
            && at.checked_add(self.from.len()).and_then(|end| code.get(at..end)) == Some(self.from)
    }
}

/// Writes into `code`, that of `program`, every fix of `rows` that fits it
/// whole. Answers each fix that has rows for the program, and whether it was
/// written. All are compared with the code as the title loaded it, before the
/// first write.
fn apply<'a>(rows: impl Iterator<Item = &'a Row> + Clone, program: u32, code: &mut [u8]) -> Vec<(&'static str, bool)> {
    let mine = rows.filter(|row| row.program == program);
    let mut fixes: Vec<(&'static str, bool)> = Vec::new();
    for row in mine.clone() {
        let fits = row.fits(code);
        match fixes.iter_mut().find(|(fix, _)| *fix == row.fix) {
            Some((_, all)) => *all &= fits,
            None => fixes.push((row.fix, fits)),
        }
    }
    for row in mine {
        if fixes.contains(&(row.fix, true)) {
            let at = row.at as usize;
            code[at..at + row.to.len()].copy_from_slice(row.to);
        }
    }
    fixes
}

/// What has been said in the log.
static SAID: Mutex<BTreeSet<(u32, &'static str, bool)>> = Mutex::new(BTreeSet::new());

/// Says each outcome once for each program: a program is loaded many times.
/// Answers the lines said.
fn report(program: u32, outcomes: &[(&'static str, bool)]) -> usize {
    let mut said = SAID.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut lines = 0;
    for &(fix, written) in outcomes {
        if !said.insert((program, fix, written)) {
            continue;
        }
        lines += 1;
        if written {
            let count = said.iter().filter(|(_, _, written)| *written).count();
            tracing::info!("script fixes: {program:#010x}: {fix}: applied ({count} so far)");
        } else {
            tracing::warn!("script fixes: {program:#010x}: {fix}: another version, left as it is");
        }
    }
    lines
}

/// The program object: its name key (u32), its code (pointer) and the code's
/// length in bytes (u32).
#[cfg(windows)]
const NAME: usize = 0x10;
#[cfg(windows)]
const CODE: usize = 0xE8;
#[cfg(windows)]
const CODE_LEN: usize = 0xF8;

#[cfg(windows)]
mod hook {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// The one call of the program's constructor, and the two instructions
    /// that hand it the program and the stream it is read from.
    pub(super) const BEFORE: usize = 0x299_4AC7;
    pub(super) const ARGUMENTS: [u8; 8] = [0x48, 0x8D, 0x54, 0x24, 0x28, 0x48, 0x89, 0xF9];
    pub(super) const CALL: [u8; 5] = [0xE8, 0xEC, 0x46, 0x47, 0x01];
    pub(super) const CALL_AT: usize = BEFORE + ARGUMENTS.len();
    pub(super) const CONSTRUCT: usize = 0x3E0_91C0;

    type Construct = extern "system" fn(*mut u8, *mut c_void) -> *mut u8;

    static TITLE: AtomicUsize = AtomicUsize::new(0);

    /// In place of the constructor at [`CALL_AT`].
    extern "system" fn construct(program: *mut u8, stream: *mut c_void) -> *mut u8 {
        // SAFETY: the title's constructor, stored before the call was aimed here.
        let title = unsafe { std::mem::transmute::<usize, Construct>(TITLE.load(Ordering::Acquire)) };
        let made = title(program, stream);
        // SAFETY: the program its constructor just finished; the title hands
        // it out only after this call returns.
        unsafe { mend(program, GROUPS.into_iter().flatten()) };
        made
    }

    /// # Safety
    /// `program` is a constructed program object that nothing else uses yet.
    pub(super) unsafe fn mend<'a>(program: *mut u8, rows: impl Iterator<Item = &'a Row> + Clone) {
        // SAFETY: by this function's contract.
        let key = unsafe { program.add(NAME).cast::<u32>().read() };
        if timers::wants(key) {
            // SAFETY: as above.
            let code = unsafe { program.add(CODE).cast::<*mut u8>().read() };
            // SAFETY: as above.
            let len = unsafe { program.add(CODE_LEN).cast::<u32>().read() } as usize;
            if !code.is_null() {
                // SAFETY: the code is one writable run of `len` bytes.
                let code = unsafe { std::slice::from_raw_parts_mut(code, len) };
                if let Some(written) = timers::mend(key, code) {
                    report(key, &[(timers::FIX, written)]);
                }
            }
        }
        if !rows.clone().any(|row| row.program == key) {
            return;
        }
        // SAFETY: as above.
        let (code, len) = unsafe {
            (program.add(CODE).cast::<*mut u8>().read(), program.add(CODE_LEN).cast::<u32>().read() as usize)
        };
        if code.is_null() || !rows.clone().any(|row| row.program == key && row.code_len as usize == len) {
            report(key, &apply(rows, key, &mut []));
            return;
        }
        // SAFETY: the code is one writable run of `len` bytes (the title
        // itself writes into it by offset), and `len` is the one a row names.
        let code = unsafe { std::slice::from_raw_parts_mut(code, len) };
        report(key, &apply(rows, key, code));
    }

    /// # Safety
    /// As [`super::install`].
    pub(super) unsafe fn place(title: Title) -> Result<(), String> {
        let call = title.address(CALL_AT, CALL.len())?;
        let before = title.address(BEFORE, ARGUMENTS.len())?;
        // SAFETY: inside the mapped image, by the checks above.
        let found = unsafe {
            (
                std::slice::from_raw_parts(before as *const u8, ARGUMENTS.len()),
                std::slice::from_raw_parts(call as *const u8, CALL.len()),
            )
        };
        if found != (&ARGUMENTS[..], &CALL[..]) {
            return Err(format!("title+{CALL_AT:#x} is not the code this was written for"));
        }
        TITLE.store(title.base + CONSTRUCT, Ordering::Release);
        // SAFETY: a direct call, compared; the hook takes and answers the same.
        unsafe { hayt_loader::call_site(call, &CALL, construct as *const () as usize) }.map_err(|e| e.to_string())
    }
}

#[cfg(windows)]
use crate::title_guards::Title;

/// Hooks the title's loading of script programs in the image of `size` bytes
/// at `base`.
///
/// # Safety
/// `base` is the mapped title image, which stays mapped; no title thread runs
/// yet.
#[cfg(windows)]
pub unsafe fn install(base: usize, size: usize) {
    if !crate::title_guards::wanted(std::env::var("HAYT_SCRIPT_FIXES").ok().as_deref()) {
        println!("script fixes   left out (HAYT_SCRIPT_FIXES)");
        return;
    }
    // SAFETY: the caller's promise.
    if let Err(why) = unsafe { timers::install(Title { base, size }) } {
        println!("script fixes   script timers left out: {why}");
    }
    let rows: usize = GROUPS.iter().map(|group| group.len()).sum();
    // SAFETY: the caller's promise.
    match unsafe { hook::place(Title { base, size }) } {
        Ok(()) => println!("script fixes   on ({rows} changes, each made where its program fits)"),
        Err(why) => println!("script fixes   left out: {why}"),
    }
}

/// Nothing to mend on another host.
///
/// # Safety
/// None needed.
#[cfg(not(windows))]
pub unsafe fn install(_base: usize, _size: usize) {}

#[cfg(test)]
mod tests {
    use super::testing::{self, op};
    use super::*;

    const PROGRAM: u32 = 0x1234_5678;
    /// Counts one more each frame and waits for exactly three; the start is
    /// already past it, so the wait never ends. Then one event.
    const STUCK: [u8; 28] = [
        op::PUSH, 5, 0, 0, 0, op::STORE, 0, // 0: count = 5
        op::LOAD, 0, op::PUSH, 3, 0, 0, 0, op::EQ, // 7: count == 3
        op::JZ, 21, 0, op::HIT, 0, op::END, // 15
        op::WAIT, op::INC, 0, op::JMP, 7, 0, op::END, // 21
    ];
    const ENDS: Row = Row {
        fix: "a wait that never ends",
        program: PROGRAM,
        code_len: STUCK.len() as u32,
        at: 14,
        from: &[op::EQ],
        to: &[op::GE],
    };

    #[test]
    fn a_row_ends_a_wait_that_never_ended() {
        assert_eq!(testing::run(&STUCK, 100).ended_at, None, "before");
        let code = testing::patched(&[ENDS], PROGRAM, &STUCK);
        let after = testing::run(&code, 100);
        assert_eq!((after.ended_at, after.hits[0]), (Some(0), 1), "after");
    }

    #[test]
    fn a_fix_of_several_rows_is_written_whole_or_not_at_all() {
        let other = Row { at: 1, from: &[9], to: &[8], ..ENDS };
        let mut code = STUCK;
        assert_eq!(apply([ENDS, other].iter(), PROGRAM, &mut code), [(ENDS.fix, false)]);
        assert_eq!(code, STUCK);
        let second = Row { from: &[5], ..other };
        let apart = Row { fix: "another", at: 2, from: &[7], to: &[6], ..ENDS };
        assert_eq!(apply([ENDS, second, apart].iter(), PROGRAM, &mut code), [(ENDS.fix, true), ("another", false)]);
        assert_eq!((code[1], code[2], code[14]), (8, 0, op::GE));
    }

    #[test]
    fn another_program_length_or_byte_is_left_alone() {
        let mut code = STUCK;
        assert_eq!(apply([ENDS].iter(), PROGRAM + 1, &mut code), []);
        for row in [Row { code_len: 29, ..ENDS }, Row { at: 13, ..ENDS }, Row { at: u32::MAX, ..ENDS }, Row { to: &[], ..ENDS }] {
            assert_eq!(apply([row].iter(), PROGRAM, &mut code), [(ENDS.fix, false)], "{row:?}");
        }
        assert_eq!(code, STUCK);
    }

    #[test]
    fn an_outcome_is_said_once_for_each_program() {
        let outcomes = [("said once", true), ("also once", false)];
        assert_eq!(report(0xFFFF_0001, &outcomes), 2);
        assert_eq!(report(0xFFFF_0001, &outcomes), 0);
        assert_eq!(report(0xFFFF_0002, &outcomes), 2);
    }

    /// Every group's rows are well formed: this runs over all of them.
    #[test]
    fn the_rows_are_well_formed() {
        let rows: Vec<Row> = GROUPS.into_iter().flatten().copied().collect();
        for (i, row) in rows.iter().enumerate() {
            assert!(!row.fix.is_empty() && !row.from.is_empty(), "{row:?}");
            assert!(row.from.len() == row.to.len() && row.from != row.to, "{row:?}");
            assert!(u64::from(row.at) + row.from.len() as u64 <= u64::from(row.code_len), "{row:?}");
            for other in &rows[..i] {
                if other.program != row.program {
                    continue;
                }
                let apart = row.at + row.from.len() as u32 <= other.at || other.at + other.from.len() as u32 <= row.at;
                // Rows for two lengths of one program never both fit it.
                assert!(apart || other.code_len != row.code_len, "{row:?} meets {other:?}");
                assert!(other.fix != row.fix || other.code_len == row.code_len, "{row:?} and {other:?}: one fix, two lengths");
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn the_hook_mends_what_the_constructor_made() {
        use crate::title_guards::testing::Image;
        let image = Image::new(&[]);
        image.write(hook::BEFORE, &hook::ARGUMENTS);
        image.write(hook::CALL_AT, &hook::CALL);
        // SAFETY: the code of the test's own image, which nothing runs yet.
        unsafe { hook::place(image.title()) }.unwrap();
        image.write(hook::CALL_AT, &hook::CALL);
        image.write(hook::BEFORE, &[0]);
        // SAFETY: as above.
        assert!(unsafe { hook::place(image.title()) }.unwrap_err().contains("not the code"));

        let mut code = STUCK;
        let mut program = [0u64; 0x100 / 8];
        let at = program.as_mut_ptr().cast::<u8>();
        // SAFETY: inside the object above.
        unsafe {
            at.add(NAME).cast::<u32>().write(PROGRAM);
            at.add(CODE).cast::<*mut u8>().write(code.as_mut_ptr());
            at.add(CODE_LEN).cast::<u32>().write(code.len() as u32);
            hook::mend(at, [ENDS].iter());
        }
        assert_eq!(code[14], op::GE);

        // The title's call, run: through the hook into the constructor, which
        // here only answers the program.
        let image = Image::new(&[]);
        image.write(hook::BEFORE, &hook::ARGUMENTS);
        image.write(hook::CALL_AT, &hook::CALL);
        image.write(hook::CONSTRUCT, &[0x48, 0x89, 0xC8, 0xC3]); // mov rax, rcx; ret
        // SAFETY: as above.
        unsafe { hook::place(image.title()) }.unwrap();
        image.write(hook::CALL_AT - 4, &[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 28h
        image.write(hook::CALL_AT + 5, &[0x48, 0x83, 0xC4, 0x28, 0xC3]); // add rsp, 28h; ret
        // SAFETY: the code just written, for this signature.
        let load = unsafe {
            std::mem::transmute::<usize, extern "system" fn(*mut u8, usize) -> *mut u8>(image.base + hook::CALL_AT - 4)
        };
        assert_eq!(load(at, 0), at);
    }
}
