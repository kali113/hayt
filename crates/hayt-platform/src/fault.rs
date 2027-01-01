//! Vectored exception handlers over the host's fault signals, for arm64 macOS.
//!
//! A write to a page made read-only (the GPU side's change tracking) or a touch of a page not yet
//! committed arrives as `SIGBUS` or `SIGSEGV`. The handler gives every registered function the record
//! Windows would: an access violation, whether it read (0), wrote (1) or executed (8), and the
//! address. One that answers "continue execution" has the instruction run again; otherwise the signal
//! goes to whoever had it before (the translator's fault hook, a crash reporter, the default).
//!
//! No context record is passed (null): nothing on this host reads or rewrites registers through it.

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicPtr, Ordering};

/// `EXCEPTION_RECORD`.
#[repr(C)]
#[allow(non_snake_case)]
pub struct EXCEPTION_RECORD {
    pub ExceptionCode: i32,
    pub ExceptionFlags: u32,
    pub ExceptionRecord: *mut EXCEPTION_RECORD,
    pub ExceptionAddress: *mut c_void,
    pub NumberParameters: u32,
    pub ExceptionInformation: [usize; 15],
}

/// `EXCEPTION_POINTERS`.
#[repr(C)]
#[allow(non_snake_case)]
pub struct EXCEPTION_POINTERS {
    pub ExceptionRecord: *mut EXCEPTION_RECORD,
    pub ContextRecord: *mut c_void,
}

type Handler = unsafe extern "system" fn(*mut EXCEPTION_POINTERS) -> i32;

const ACCESS_VIOLATION: i32 = 0xC000_0005_u32 as i32;
const CONTINUE_EXECUTION: i32 = -1;

const SIGBUS: i32 = 10;
const SIGSEGV: i32 = 11;
const SA_ONSTACK: i32 = 0x1;
const SA_NODEFER: i32 = 0x10;
const SA_SIGINFO: i32 = 0x40;

/// `struct sigaction`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Action {
    handler: usize,
    mask: u32,
    flags: i32,
}

unsafe extern "C" {
    fn sigaction(signal: i32, new: *const Action, old: *mut Action) -> i32;
    fn __error() -> *mut i32;
}

/// The registered handlers, first to be asked first. Replaced whole (and the old list left alive, as a
/// fault on another thread may be reading it), so the signal handler takes no lock.
static HANDLERS: AtomicPtr<Vec<usize>> = AtomicPtr::new(std::ptr::null_mut());
/// What each signal had before ours: `[SIGBUS, SIGSEGV]`.
static BEFORE: [AtomicPtr<Action>; 2] = [const { AtomicPtr::new(std::ptr::null_mut()) }; 2];
static CHANGES: Mutex<()> = Mutex::new(());

thread_local! {
    /// The last fault passed on and left as it was (instruction, address, times in a row).
    static PASSED: Cell<(u64, usize, u32)> = const { Cell::new((0, 0, 0)) };
}

fn handlers() -> &'static [usize] {
    let list = HANDLERS.load(Ordering::Acquire);
    // SAFETY: a published list is never freed or changed.
    if list.is_null() { &[] } else { unsafe { &*list } }
}

fn publish(list: Vec<usize>) {
    HANDLERS.store(Box::into_raw(Box::new(list)), Ordering::Release);
}

/// `AddVectoredExceptionHandler`: `first` puts it ahead of those registered. The handle is the
/// function's address.
pub(crate) fn add(first: bool, handler: *const c_void) -> *mut c_void {
    if handler.is_null() {
        return std::ptr::null_mut();
    }
    let _changes = CHANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = handlers().to_vec();
    list.insert(if first { 0 } else { list.len() }, handler as usize);
    publish(list);
    install();
    handler.cast_mut()
}

/// `RemoveVectoredExceptionHandler`.
pub(crate) fn remove(handle: *mut c_void) -> bool {
    let _changes = CHANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = handlers().to_vec();
    let Some(at) = list.iter().position(|&h| h == handle as usize) else {
        return false;
    };
    list.remove(at);
    publish(list);
    true
}

/// Puts the vectored handlers ahead of a signal handler installed after them (the translator's fault
/// hook), which becomes the one faults they leave go to. Nothing to do before a handler is registered.
pub fn take_precedence() {
    let _changes = CHANGES.lock().unwrap_or_else(|e| e.into_inner());
    if !handlers().is_empty() {
        install();
    }
}

/// Installs the signal handler where it is not the current one. The caller holds [`CHANGES`].
fn install() {
    let ours = on_signal as *const () as usize;
    for (slot, signal) in [SIGBUS, SIGSEGV].into_iter().enumerate() {
        let mut now = Action { handler: 0, mask: 0, flags: 0 };
        // SAFETY: a query.
        if unsafe { sigaction(signal, std::ptr::null(), &mut now) } != 0 || now.handler == ours {
            continue;
        }
        BEFORE[slot].store(Box::into_raw(Box::new(now)), Ordering::Release);
        // `SA_NODEFER`: a handler may itself touch a page it watches.
        let new = Action { handler: ours, mask: 0, flags: SA_SIGINFO | SA_ONSTACK | SA_NODEFER };
        // SAFETY: installs a handler with the signature `SA_SIGINFO` asks for.
        unsafe { sigaction(signal, &new, std::ptr::null_mut()) };
    }
}

/// The saved program counter, and the exception syndrome, of `context` (`ucontext_t`).
///
/// # Safety
/// `context` is the one a signal handler was given.
unsafe fn machine(context: *const u8) -> (u64, u32) {
    // SAFETY: `uc_mcontext` is at 48; in it the exception state (`far`, `esr`) leads and the saved
    // `pc` is at 272.
    unsafe {
        let machine = context.add(48).cast::<*const u8>().read();
        (machine.add(272).cast::<u64>().read(), machine.add(8).cast::<u32>().read())
    }
}

unsafe extern "C" fn on_signal(signal: i32, info: *mut u8, context: *mut u8) {
    // SAFETY: this thread's `errno`, put back for the code interrupted.
    let errno = unsafe { *__error() };
    // SAFETY: the kernel's `siginfo_t` (`si_addr` at 24) and `ucontext_t`.
    let (address, (pc, syndrome)) = unsafe { (info.add(24).cast::<usize>().read(), machine(context)) };
    // Exception class 0x20/0x21: instruction abort; in a data abort, bit 6 says it was a write.
    let access = match syndrome >> 26 {
        0x20 | 0x21 => 8,
        _ => usize::from(syndrome & 1 << 6 != 0),
    };
    let mut record = EXCEPTION_RECORD {
        ExceptionCode: ACCESS_VIOLATION,
        ExceptionFlags: 0,
        ExceptionRecord: std::ptr::null_mut(),
        ExceptionAddress: pc as usize as *mut c_void,
        NumberParameters: 2,
        ExceptionInformation: [0; 15],
    };
    record.ExceptionInformation[..2].copy_from_slice(&[access, address]);
    let mut pointers = EXCEPTION_POINTERS { ExceptionRecord: &mut record, ContextRecord: std::ptr::null_mut() };
    for &handler in handlers() {
        // SAFETY: registered as a vectored handler, which has this signature.
        let handler: Handler = unsafe { std::mem::transmute::<usize, Handler>(handler) };
        // SAFETY: a record of our own, alive for the call.
        if unsafe { handler(&mut pointers) } == CONTINUE_EXECUTION {
            PASSED.set((0, 0, 0));
            // SAFETY: as above.
            unsafe { *__error() = errno };
            return;
        }
    }
    // SAFETY: the arguments of this signal.
    unsafe { pass_on(signal, info, context, pc, address) };
    // SAFETY: as above.
    unsafe { *__error() = errno };
}

/// A fault no vectored handler took: to the action before ours.
///
/// # Safety
/// The arguments of the signal being handled.
unsafe fn pass_on(signal: i32, info: *mut u8, context: *mut u8, pc: u64, address: usize) {
    let default = Action { handler: 0, mask: 0, flags: 0 };
    let slot = usize::from(signal == SIGSEGV);
    let before = BEFORE[slot].load(Ordering::Acquire);
    // SAFETY: a saved action is never freed.
    let before = if before.is_null() { default } else { unsafe { *before } };
    if before.handler <= 1 {
        // `SIG_DFL` or `SIG_IGN`: let the kernel act on the fault as it runs again.
        // SAFETY: restores what was there.
        unsafe { sigaction(signal, &default, std::ptr::null_mut()) };
        return;
    }
    // SAFETY: the handler of the kind its flags say.
    unsafe {
        if before.flags & SA_SIGINFO != 0 {
            let f: unsafe extern "C" fn(i32, *mut u8, *mut u8) = std::mem::transmute(before.handler);
            f(signal, info, context);
        } else {
            let f: unsafe extern "C" fn(i32) = std::mem::transmute(before.handler);
            f(signal);
        }
    }
    // A handler that moved on (the translator's) has changed the saved `pc`. One that left the fault
    // as it was, over and over, would loop with ours (each restoring the other): end the process.
    // SAFETY: the same context.
    let (now, _) = unsafe { machine(context) };
    if now != pc {
        PASSED.set((0, 0, 0));
        return;
    }
    let (last_pc, last_address, times) = PASSED.get();
    let times = if (last_pc, last_address) == (pc, address) { times + 1 } else { 1 };
    PASSED.set((pc, address, times));
    if times >= 8 {
        // SAFETY: the default action.
        unsafe { sigaction(signal, &default, std::ptr::null_mut()) };
    }
}
