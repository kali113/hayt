//! For tests only (each test crate takes this file in by its path): which ARM64 instruction reads or writes a word.
//!
//! Title code is x86-64, which keeps loads in order and stores in order: its every load is an acquire and its every
//! store a release. A function of ours that stands in for it runs as ARM64 code, where a plain load or store may be
//! seen out of order by another thread. Here the word lies on a page with no access. Each access faults, the faulting
//! instruction is noted, and a breakpoint behind it takes the access away again, so that every access is seen.

use std::arch::asm;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_POINTERS, FlushInstructionCache, RemoveVectoredExceptionHandler,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThreadId};

const BLOCK: usize = 64 << 10;
const MOST: usize = 8192;
const BRK: u32 = 0xD43E_0000;

static WATCHER: AtomicU64 = AtomicU64::new(0);
static AT: AtomicU64 = AtomicU64::new(0);
static LEN: AtomicU64 = AtomicU64::new(0);
static SEEN: AtomicU64 = AtomicU64::new(0);
static OFFSET: [AtomicU64; MOST] = [const { AtomicU64::new(0) }; MOST];
static CODE: [AtomicU64; MOST] = [const { AtomicU64::new(0) }; MOST];
static WRITE: [AtomicU64; MOST] = [const { AtomicU64::new(0) }; MOST];
/// Where the breakpoint lies now and what it covers.
static BREAK_AT: AtomicU64 = AtomicU64::new(0);
/// The one before it, for a thread whose exception arrives after it was taken out.
static LAST_BREAK: AtomicU64 = AtomicU64::new(0);
static COVERED: AtomicU64 = AtomicU64::new(0);
static ONE: Mutex<()> = Mutex::new(());

/// One access: where in the watched memory, whether it wrote, and with which ordering.
#[derive(Clone, Copy, Debug)]
pub struct Access {
    pub offset: usize,
    pub write: bool,
    pub acquire: bool,
    pub release: bool,
    pub code: u32,
}

/// LDAPR, which shares its pattern's top with the atomics.
fn acquire_load(code: u32) -> bool {
    code & 0x3FFF_FC00 == 0x38BF_C000
}

/// `(acquire, release)` of a load, store or atomic instruction.
fn ordering(code: u32) -> (bool, bool) {
    // LDAR, LDAXR, LDAPR; LDAPUR (the 1, 2, 4 and 8 byte forms).
    if code & 0x3FFF_FC00 == 0x08DF_FC00 || code & 0x3FFF_FC00 == 0x085F_FC00 || code & 0x3FFF_FC00 == 0x38BF_C000 {
        return (true, false);
    }
    if code & 0x3FE0_0C00 == 0x1940_0000 {
        return (true, false);
    }
    // STLR, STLUR.
    if code & 0x3FFF_FC00 == 0x089F_FC00 || code & 0x3FE0_0C00 == 0x1900_0000 {
        return (false, true);
    }
    // CAS: acquire in bit 22, release in bit 15.
    if code & 0x3FA0_7C00 == 0x08A0_7C00 {
        return (code & (1 << 22) != 0, code & (1 << 15) != 0);
    }
    // LDADD, LDSET, SWP and the like: acquire in bit 23, release in bit 22.
    if code & 0x3F20_0C00 == 0x3820_0000 {
        return (code & (1 << 23) != 0, code & (1 << 22) != 0);
    }
    (false, false)
}

fn protect(at: usize, len: usize, how: u32) {
    let mut old = 0;
    // SAFETY: pages of ours, or code of this process.
    unsafe { VirtualProtect(at as *const _, len, how, &mut old) };
}

// The handler calls nothing that the watched code may call too: in a build without optimisation an atomic or a
// volatile access is a function of its own, and the breakpoint may lie in that very function.
macro_rules! get {
    ($word:expr) => {{
        let value: u64;
        // SAFETY: an aligned word of ours.
        unsafe { asm!("ldar {0}, [{1}]", out(reg) value, in(reg) $word.as_ptr()) };
        value
    }};
}
macro_rules! set {
    ($word:expr, $value:expr) => {
        // SAFETY: an aligned word of ours.
        #[allow(unused_unsafe)]
        unsafe { asm!("stlr {0}, [{1}]", in(reg) $value as u64, in(reg) $word.as_ptr()) }
    };
}
macro_rules! code_at {
    ($at:expr) => {{
        let code: u32;
        // SAFETY: an instruction of this process.
        #[allow(unused_unsafe)]
        unsafe { asm!("ldr {0:w}, [{1}]", out(reg) code, in(reg) $at) };
        code
    }};
}
macro_rules! put_code {
    ($at:expr, $code:expr) => {{
        protect($at, 4, PAGE_EXECUTE_READWRITE);
        // SAFETY: an instruction of this process, made writable; one thread runs the watched code.
        unsafe {
            asm!("str {0:w}, [{1}]", in(reg) $code as u32, in(reg) $at);
            FlushInstructionCache(GetCurrentProcess(), $at as *const _, 4);
        }
    }};
}

unsafe extern "system" fn fault(info: *mut EXCEPTION_POINTERS) -> i32 {
    const GO_ON: i32 = -1;
    const NOT_OURS: i32 = 0;
    // SAFETY: the system's record.
    let record = unsafe { &*(*info).ExceptionRecord };
    let pc = record.ExceptionAddress as usize;
    let (start, len) = (get!(AT) as usize, get!(LEN) as usize);
    // SAFETY: plain query of the calling thread.
    let ours = u64::from(unsafe { GetCurrentThreadId() }) == get!(WATCHER);
    if record.ExceptionCode == 0x8000_0003_u32 as i32 {
        // The breakpoint may lie in a function that other tests' threads run too: they wait at it until the
        // watching thread has passed.
        // Any other breakpoint is not ours: other tests raise their own.
        if pc as u64 != get!(BREAK_AT) {
            return if pc as u64 == get!(LAST_BREAK) && code_at!(pc) != BRK { GO_ON } else { NOT_OURS };
        }
        if ours {
            put_code!(pc, get!(COVERED));
            set!(LAST_BREAK, pc);
            set!(BREAK_AT, 0u64);
            protect(start, len, PAGE_NOACCESS);
        }
        return GO_ON;
    }
    let at = record.ExceptionInformation[1];
    if record.ExceptionCode != 0xC000_0005_u32 as i32 || at.wrapping_sub(start) >= len {
        return NOT_OURS;
    }
    let code = code_at!(pc);
    let n = get!(SEEN) as usize;
    set!(SEEN, n + 1);
    if n < MOST {
        set!(OFFSET[n], at - start);
        set!(CODE[n], code);
        set!(WRITE[n], record.ExceptionInformation[0] == 1);
    }
    protect(start, len, PAGE_READWRITE);
    // The instruction behind a load or store is no branch.
    set!(COVERED, code_at!(pc + 4));
    set!(BREAK_AT, pc + 4);
    put_code!(pc + 4, BRK);
    GO_ON
}

/// Memory of `blocks` blocks of 64 KiB, never freed, whose accesses can be watched.
#[derive(Clone, Copy)]
pub struct Shared {
    pub at: usize,
    len: usize,
}

impl Shared {
    pub fn new(blocks: usize) -> Self {
        let len = blocks * BLOCK;
        // SAFETY: a fresh allocation, kept.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        Self { at, len }
    }

    /// Runs `run` and answers with every access it made to this memory, in order. `run` must not touch it from
    /// another thread.
    pub fn accesses(&self, run: impl FnOnce()) -> Vec<Access> {
        let _one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
        AT.store(self.at as u64, Ordering::SeqCst);
        LEN.store(self.len as u64, Ordering::SeqCst);
        SEEN.store(0, Ordering::SeqCst);
        // SAFETY: plain query of the calling thread.
        WATCHER.store(u64::from(unsafe { GetCurrentThreadId() }), Ordering::SeqCst);
        // SAFETY: the handler touches only this memory's protection and the instruction it breaks behind.
        let handler = unsafe { AddVectoredExceptionHandler(1, Some(fault)) };
        protect(self.at, self.len, PAGE_NOACCESS);
        run();
        protect(self.at, self.len, PAGE_READWRITE);
        // SAFETY: added above.
        unsafe { RemoveVectoredExceptionHandler(handler) };
        LEN.store(0, Ordering::SeqCst);
        let seen = SEEN.load(Ordering::SeqCst) as usize;
        assert!(seen <= MOST, "more accesses than are noted: {seen}");
        (0..seen)
            .map(|n| {
                let code = CODE[n].load(Ordering::SeqCst) as u32;
                let (acquire, release) = ordering(code);
                // An atomic's fault says "read" though it writes too.
                let atomic = code & 0x3FA0_7C00 == 0x08A0_7C00 || code & 0x3F20_0C00 == 0x3820_0000 && !acquire_load(code);
                Access {
                    offset: OFFSET[n].load(Ordering::SeqCst) as usize,
                    write: atomic || WRITE[n].load(Ordering::SeqCst) != 0,
                    acquire,
                    release,
                    code,
                }
            })
            .collect()
    }

    /// Every read an acquire and every write a release, and at least `least` accesses seen.
    pub fn assert_x86_order(&self, least: usize, run: impl FnOnce()) {
        let all = self.accesses(run);
        let weak: Vec<String> = all
            .iter()
            // An atomic that reads and writes needs both halves, as x86's locked instructions.
            .filter(|a| if a.write { !a.release } else { !a.acquire })
            .map(|a| format!("{} at +{:#x} by {:#010x}", if a.write { "write" } else { "read" }, a.offset, a.code))
            .collect();
        assert!(weak.is_empty(), "weaker than x86's order, {} of {}: {:?}", weak.len(), all.len(), &weak[..weak.len().min(6)]);
        assert!(all.len() >= least, "only {} accesses seen", all.len());
    }
}

#[cfg(test)]
mod order_probe_tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn plain_and_ordered_accesses_are_told_apart() {
        let shared = Shared::new(1);
        // SAFETY: committed memory of ours.
        let word = unsafe { &*(shared.at as *const AtomicU64) };
        let seen = shared.accesses(|| {
            // SAFETY: as above.
            unsafe {
                let now = (shared.at as *const u64).read_volatile();
                (shared.at as *mut u64).write_volatile(now + 1);
            }
            let now = word.load(Ordering::Acquire);
            word.store(now + 1, Ordering::Release);
            let _ = word.compare_exchange(now + 1, 7, Ordering::AcqRel, Ordering::Acquire);
        });
        let got: Vec<(bool, bool, bool)> = seen.iter().map(|a| (a.write, a.acquire, a.release)).collect();
        assert_eq!(
            got,
            [(false, false, false), (true, false, false), (false, true, false), (true, false, true), (true, true, true)],
            "{seen:x?}"
        );
        assert_eq!(word.load(Ordering::Relaxed), 7);
    }
}
