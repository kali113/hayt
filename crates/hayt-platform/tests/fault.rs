//! Vectored exception handlers and write watches over the host's faults.
#![cfg(target_os = "macos")]

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

use hayt_platform::win32::{
    AddVectoredExceptionHandler, EXCEPTION_POINTERS, GetWriteWatch, MEM_COMMIT, MEM_RELEASE,
    MEM_RESERVE, MEM_WRITE_WATCH, RemoveVectoredExceptionHandler, VirtualAlloc, VirtualFree,
    VirtualProtect,
};

const PAGE: usize = 0x1_0000;
const READ_ONLY: u32 = 0x02;
const READ_WRITE: u32 = 0x04;

static AT: AtomicUsize = AtomicUsize::new(0);
static KIND: AtomicUsize = AtomicUsize::new(usize::MAX);
static SEEN: AtomicUsize = AtomicUsize::new(0);

unsafe extern "system" fn open(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the record of the exception being dispatched.
    let r = unsafe { &*(*info).ExceptionRecord };
    let at = r.ExceptionInformation[1];
    let base = AT.load(SeqCst);
    if r.ExceptionCode as u32 != 0xC000_0005 || at < base || at >= base + PAGE {
        return 0;
    }
    KIND.store(r.ExceptionInformation[0], SeqCst);
    SEEN.store(at, SeqCst);
    let mut old = 0;
    // SAFETY: our own page.
    unsafe { VirtualProtect(base as *const c_void, PAGE, READ_WRITE, &mut old) };
    -1
}

#[test]
fn a_write_to_a_read_only_page_reaches_the_handler_and_runs_again() {
    // SAFETY: a fresh allocation, freed below; the handler opens the page it is told of.
    unsafe {
        let p = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, READ_WRITE);
        assert!(!p.is_null());
        AT.store(p as usize, SeqCst);
        let handler = AddVectoredExceptionHandler(1, open as *const c_void);
        assert!(!handler.is_null(), "no vectored handlers");
        let mut old = 0;
        assert_ne!(VirtualProtect(p, PAGE, READ_ONLY, &mut old), 0);
        p.cast::<u8>().add(40).write_volatile(7);
        assert_eq!(p.cast::<u8>().add(40).read_volatile(), 7);
        assert_eq!((KIND.load(SeqCst), SEEN.load(SeqCst)), (1, p as usize + 40));
        assert_ne!(RemoveVectoredExceptionHandler(handler), 0);
        AT.store(0, SeqCst);
        assert_ne!(VirtualFree(p, 0, MEM_RELEASE), 0);
    }
}

/// A watched allocation answers, and reports no fewer pages than were written; memory without a watch
/// does not answer.
#[test]
fn a_write_watched_allocation_answers_for_its_own_range_only() {
    let mut found = [std::ptr::null_mut::<c_void>(); 32];
    let ask = |at: usize, len: usize, found: &mut [*mut c_void]| {
        let (mut count, mut granularity) = (found.len(), 0u32);
        // SAFETY: room for `count` addresses.
        let rc = unsafe {
            GetWriteWatch(0, at as *const c_void, len, found.as_mut_ptr(), &mut count, &mut granularity)
        };
        (rc, count, granularity as usize)
    };
    // SAFETY: fresh allocations, freed below.
    unsafe {
        let p = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, READ_WRITE) as usize;
        let q = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, READ_WRITE) as usize;
        assert!(p != 0 && q != 0);
        ((p + PAGE - 1) as *mut u8).write_volatile(1);
        let (rc, count, granularity) = ask(p, PAGE, &mut found);
        assert_eq!(rc, 0);
        assert!(found[..count].iter().any(|&a| a as usize == p + PAGE - granularity), "the written page");
        assert_ne!(ask(q, PAGE, &mut found).0, 0, "no watch on this one");
        assert_ne!(ask(p, 2 * PAGE, &mut found).0, 0, "past the allocation");
        assert_ne!(VirtualFree(p as *mut c_void, 0, MEM_RELEASE), 0);
        assert_ne!(ask(p, PAGE, &mut found).0, 0, "released");
        assert_ne!(VirtualFree(q as *mut c_void, 0, MEM_RELEASE), 0);
    }
}
