//! The title ends a task at once, or puts it off to a safe moment, by one
//! byte. Four parts of it write that byte, each as if it were the only one:
//! a counter that two of the frame's job graphs share, the peds' first AI
//! phase, the simulation's graph, and a scope that a few callers hold. When
//! the counter falls to zero while the peds still walk their tasks, the byte
//! goes back to "at once", a task is ended under its reader, and the title
//! ends.
//!
//! Each part's wish is kept on its own now, and the byte says "at once" only
//! while none of them objects. Reading it costs what it did.

use std::sync::atomic::{AtomicU8, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

#[cfg(windows)]
use super::Title;
use super::{Print, Site, print};

/// `xadd` of 1 to the counter; the byte cleared if it was 0.
const HOLD: Site = Site {
    at: 0x51E_E600,
    bytes: &[
        0xB8, 0x01, 0x00, 0x00, 0x00, 0xF0, 0x0F, 0xC1, 0x05, 0xCB, 0x91, 0xF3, 0x01, 0x85, 0xC0, 0x74, 0x01, 0xC3,
        0x31, 0xC9, 0xE9, 0x07, 0x00, 0x00, 0x00,
    ],
};
/// Up to its return in the middle.
const HOLD_KEPT: usize = 18;
/// The counter less 1; the byte set if it is 0 now.
const LET_GO: Site = Site {
    at: 0x509_8920,
    bytes: &[0xF0, 0xFF, 0x0D, 0xB1, 0xEE, 0x08, 0x02, 0x74, 0x01, 0xC3, 0xB1, 0x01, 0xE9, 0xEF, 0x5C, 0x15, 0x00],
};
/// `mov [byte], cl; ret`.
const SET: Site = Site { at: 0x51E_E620, bytes: &[0x88, 0x0D, 0x2F, 0x14, 0xA8, 0x01, 0xC3] };
/// The peds' phase begins: only if the byte is 1, a jump to [`SET`] with 0.
const PEDS_BEGIN: Site = Site {
    at: 0x9_383F,
    bytes: &[
        0x80, 0x3D, 0x0F, 0xC2, 0xBD, 0x06, 0x01, 0x75, 0x0C, 0x31, 0xC9, 0x48, 0x83, 0xC4, 0x30, 0x5E, 0xE9, 0xCC,
        0xAD, 0x15, 0x05,
    ],
};
/// In it: the `jne` behind the comparison, and the jump to [`SET`].
const PEDS_IF: usize = PEDS_BEGIN.at + 7;
const PEDS_JUMP: usize = PEDS_BEGIN.at + 16;
/// It ends: a call of [`SET`] with 1.
const PEDS_END: Site = Site { at: 0x9_36DF, bytes: &[0xE8, 0x3C, 0xAF, 0x15, 0x05] };
/// The scope begins: the byte kept in bpl, and a call of [`SET`] with 0 if
/// it is 1.
const SCOPE_BEGIN: Site = Site {
    at: 0x5BA_6ED7,
    bytes: &[
        0x40, 0x8A, 0x2D, 0x77, 0x8B, 0x0C, 0x01, 0x40, 0x80, 0xFD, 0x01, 0x75, 0x07, 0x31, 0xC9, 0xE8, 0x35, 0x77,
        0x64, 0xFF,
    ],
};
const SCOPE_BEGIN_CALL: usize = SCOPE_BEGIN.at + 15;
/// It ends: a call of [`SET`] with 1 if bpl is not 0.
const SCOPE_END: Site =
    Site { at: 0x5BA_6F78, bytes: &[0x40, 0x84, 0xED, 0x74, 0x07, 0xB1, 0x01, 0xE8, 0x9C, 0x76, 0x64, 0xFF] };
const SCOPE_END_CALL: usize = SCOPE_END.at + 7;
/// `mov bpl, 1`, and a no-op of four bytes.
const ALWAYS: [u8; 7] = [0x40, 0xB5, 0x01, 0x0F, 0x1F, 0x40, 0x00];

/// The whole function that gives the simulation's graph its state (rcx the
/// graph, edx the state), and the byte with it.
const GRAPH_STATE: Print = print(0x20A_6230, 51, 0x65F0_3C56_6B12_BBAB);
const STATE: usize = 0x480;
/// In the state: it runs, and in a stage in which no task may end at once.
const NOT_NOW: u32 = 0b11;

const AT_ONCE: usize = 0x6C6_FA55;
const COUNTER: usize = 0x712_77D8;

/// Who objects.
struct Objections {
    graphs: u32,
    peds: bool,
    simulation: bool,
    scopes: u32,
}

impl Objections {
    const fn none() -> Self {
        Self { graphs: 0, peds: false, simulation: false, scopes: 0 }
    }

    fn any(&self) -> bool {
        self.graphs != 0 || self.peds || self.simulation || self.scopes != 0
    }
}

struct Gate(Mutex<Objections>);

impl Gate {
    /// Both of the title's values are written inside the lock, so the last
    /// one there is the one of the last change.
    fn change(&self, at_once: &AtomicU8, counter: &AtomicU32, change: impl FnOnce(&mut Objections)) {
        let mut now = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        change(&mut now);
        counter.store(now.graphs, Ordering::Release);
        at_once.store(u8::from(!now.any()), Ordering::Release);
    }
}

/// Tests that place hooks or set the statics above take turns.
#[cfg(test)]
static TEST_TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
static GATE: Gate = Gate(Mutex::new(Objections::none()));
static BASE: AtomicUsize = AtomicUsize::new(0);

fn change(change: impl FnOnce(&mut Objections)) {
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: globals of the title's image, stored before any hook was
    // placed; the title too only writes them whole.
    let (at_once, counter) =
        unsafe { (AtomicU8::from_ptr((base + AT_ONCE) as *mut u8), AtomicU32::from_ptr((base + COUNTER) as *mut u32)) };
    GATE.change(at_once, counter, change);
}

extern "system" fn hold() {
    change(|o| o.graphs += 1);
}
extern "system" fn let_go() {
    change(|o| o.graphs = o.graphs.saturating_sub(1));
}
extern "system" fn peds_begin(_: u8) {
    change(|o| o.peds = true);
}
extern "system" fn peds_end(_: u8) {
    change(|o| o.peds = false);
}
extern "system" fn scope_begin(_: u8) {
    change(|o| o.scopes += 1);
}
extern "system" fn scope_end(_: u8) {
    change(|o| o.scopes = o.scopes.saturating_sub(1));
}
/// # Safety
/// `graph` is the title's graph.
unsafe extern "system" fn graph_state(graph: *mut u8, state: u32) {
    change(|o| o.simulation = state & NOT_NOW == NOT_NOW);
    // Release, as the title's own store is: the tasks' threads read it.
    // SAFETY: by contract, aligned; the title's function writes it too.
    unsafe { AtomicU32::from_ptr(graph.add(STATE).cast()) }.store(state, Ordering::Release);
}

/// # Safety
/// As [`super::install`].
#[cfg(windows)]
pub(super) unsafe fn place(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe {
        title.compare_prints(&[GRAPH_STATE])?;
        change_code(title)
    }
}

/// # Safety
/// As [`super::install`], with [`GRAPH_STATE`] compared.
#[cfg(windows)]
unsafe fn change_code(title: Title) -> Result<(), String> {
    // SAFETY: by contract.
    unsafe { title.compare(&[&HOLD, &LET_GO, &SET, &PEDS_BEGIN, &PEDS_END, &SCOPE_BEGIN, &SCOPE_END]) }?;
    title.address(AT_ONCE, 1)?;
    title.address(COUNTER, 4)?;
    BASE.store(title.base, Ordering::Release);
    // SAFETY: compared above. Three whole functions, a jump and three calls
    // to functions of the same arguments; the two conditions left out ask
    // for the byte itself, which no longer says who holds it.
    unsafe {
        title.together(|edits| {
            edits.replace(HOLD.at, HOLD_KEPT, hold as *const () as usize)?;
            edits.replace(LET_GO.at, LET_GO.bytes.len(), let_go as *const () as usize)?;
            edits.replace(GRAPH_STATE.at, 5, graph_state as *const () as usize)?;
            edits.replace(PEDS_JUMP, 5, peds_begin as *const () as usize)?;
            edits.patch(PEDS_IF, &[0x66, 0x90])?;
            edits.call(PEDS_END.at, peds_end as *const () as usize)?;
            edits.patch(SCOPE_BEGIN.at, &ALWAYS)?;
            edits.call(SCOPE_BEGIN_CALL, scope_begin as *const () as usize)?;
            edits.call(SCOPE_END_CALL, scope_end as *const () as usize)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn at_once_only_when_nobody_objects() {
        let gate = Gate(Mutex::new(Objections::none()));
        let (at_once, counter) = (AtomicU8::new(1), AtomicU32::new(0));
        let now = |change: fn(&mut Objections)| {
            gate.change(&at_once, &counter, change);
            (at_once.load(Ordering::Relaxed), counter.load(Ordering::Relaxed))
        };
        assert_eq!(now(|o| o.graphs += 1), (0, 1));
        assert_eq!(now(|o| o.peds = true), (0, 1));
        assert_eq!(now(|o| o.graphs -= 1), (0, 0), "the peds still walk their tasks");
        assert_eq!(now(|o| o.scopes += 1), (0, 0));
        assert_eq!(now(|o| o.peds = false), (0, 0));
        assert_eq!(now(|o| o.simulation = true), (0, 0));
        assert_eq!(now(|o| o.scopes -= 1), (0, 0));
        assert_eq!(now(|o| o.simulation = false), (1, 0));
    }

    #[test]
    fn the_sites_name_the_byte_the_counter_and_the_setter() {
        let aim = |site: &Site, field: usize, end: usize| {
            let by = i32::from_le_bytes(site.bytes[field..field + 4].try_into().unwrap());
            (site.at + end).wrapping_add_signed(by as isize)
        };
        assert_eq!((aim(&HOLD, 9, 13), aim(&LET_GO, 3, 7)), (COUNTER, COUNTER));
        assert_eq!((aim(&SET, 2, 6), aim(&PEDS_BEGIN, 2, 7), aim(&SCOPE_BEGIN, 3, 7)), (AT_ONCE, AT_ONCE, AT_ONCE));
        for (site, end) in
            [(&HOLD, 25), (&LET_GO, 17), (&PEDS_BEGIN, 21), (&PEDS_END, 5), (&SCOPE_BEGIN, 20), (&SCOPE_END, 12)]
        {
            assert_eq!(aim(site, end - 4, end), SET.at);
        }
    }

    #[cfg(windows)]
    #[test]
    fn the_titles_own_code_keeps_the_byte_down_for_everyone() {
        let _turn = super::TEST_TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        use crate::title_guards::testing::Image;
        let sites = [&HOLD, &LET_GO, &SET, &PEDS_BEGIN, &PEDS_END, &SCOPE_BEGIN, &SCOPE_END];
        let image = Image::new(&sites);
        image.write(GRAPH_STATE.at, &[0x90; 51]);
        image.write(AT_ONCE, &[1]);
        image.write(COUNTER, &[0; 4]);
        // What stands around the parts of functions: a frame, and an end.
        // push rsi; sub rsp, 30h
        image.write(PEDS_BEGIN.at - 5, &[0x56, 0x48, 0x83, 0xEC, 0x30]);
        // sub rsp, 28h; (the call); add rsp, 28h; ret
        image.write(PEDS_END.at - 4, &[0x48, 0x83, 0xEC, 0x28]);
        image.write(PEDS_END.at + 5, &[0x48, 0x83, 0xC4, 0x28, 0xC3]);
        // push rbp; sub rsp, 20h; (begin); mov eax, ebp; add rsp, 20h; pop rbp; ret
        let (enter, leave) = ([0x55, 0x48, 0x83, 0xEC, 0x20], [0x89, 0xE8, 0x48, 0x83, 0xC4, 0x20, 0x5D, 0xC3]);
        image.write(SCOPE_BEGIN.at - 5, &enter);
        image.write(SCOPE_BEGIN.at + 20, &leave);
        // push rbp; sub rsp, 20h; mov ebp, ecx; (end); the same
        image.write(SCOPE_END.at - 7, &enter);
        image.write(SCOPE_END.at - 2, &[0x89, 0xCD]);
        image.write(SCOPE_END.at + 12, &leave);
        image.refuses_other_code(&sites, change_code);
        // SAFETY: the code of the test's own image, which nothing runs now.
        unsafe { change_code(image.title()) }.unwrap();
        // SAFETY: the code just written, for these signatures; a caller of a
        // function without arguments may pass some.
        let run = |at: usize, first: usize, second: usize| unsafe {
            std::mem::transmute::<usize, extern "system" fn(usize, usize) -> usize>(image.base + at)(first, second)
        };
        // SAFETY: written above.
        let now = || unsafe {
            (
                ((image.base + AT_ONCE) as *const u8).read_volatile(),
                ((image.base + COUNTER) as *const u32).read_volatile(),
            )
        };
        run(HOLD.at, 0, 0);
        assert_eq!(now(), (0, 1));
        run(PEDS_BEGIN.at - 5, 0, 0);
        run(LET_GO.at, 0, 0);
        assert_eq!(now(), (0, 0));
        let kept = run(SCOPE_BEGIN.at - 5, 0, 0) & 0xFF;
        assert_eq!(kept, 1);
        run(PEDS_END.at - 4, 0, 0);
        assert_eq!(now(), (0, 0));
        run(SCOPE_END.at - 7, kept, 0);
        assert_eq!(now(), (1, 0));
        let mut graph = vec![0u8; STATE + 4];
        for (state, at_once) in [(3u32, 0), (2, 1), (7, 0), (1, 1)] {
            run(GRAPH_STATE.at, graph.as_mut_ptr() as usize, state as usize);
            assert_eq!((now().0, graph[STATE]), (at_once, state as u8));
        }
    }
}

/// Which instructions touch the title's memory: x86's order must stay (`order_probe.rs`).
#[cfg(all(test, windows, target_arch = "arm64ec"))]
mod order_tests {
    use super::*;
    use crate::order_probe::Shared;

    #[test]
    fn the_graph_s_state_is_written_with_release() {
        use crate::title_guards::testing::Image;
        let _turn = TEST_TURN.lock().unwrap_or_else(PoisonError::into_inner);
        let image = Image::new(&[]);
        image.write(AT_ONCE, &[1]);
        image.write(COUNTER, &[0; 4]);
        BASE.store(image.base, Ordering::Release);
        let graph = Shared::new(1);
        // SAFETY: a graph as long as the state's place.
        // A state in which nobody objects: the gate is the process's.
        graph.assert_x86_order(1, || unsafe { graph_state(graph.at as *mut u8, 0) });
    }
}
