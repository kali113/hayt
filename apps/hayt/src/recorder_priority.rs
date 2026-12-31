//! The title's recording threads and its render thread at the priority of its job workers (always on).
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//!
//! The title makes its job workers at 2, its render thread at 1 and the threads that record a frame's lists at 0: on the
//! console each group has cores of its own. On a Mac all share them, and a list whose recorder has no core holds up the
//! frame. The title's calls that make these threads run as they are; each thread made is then given what a job worker
//! gets, unless it has that or more already. A job worker gets what `HAYT_THREAD_PRIORITY_CAP` leaves of its 2: 1 under
//! ARM64 Wine, where the render thread has 1 as well and only the recorders move. Under Mast the cap is 0, which puts
//! all of them level, and the calls stay the title's.
//!
//! Wine hands a thread's priority to macOS as its importance (`THREAD_PRECEDENCE_POLICY`), so one step is several of
//! macOS's own. Not measured in the game on any Apple GPU family (7-10).

use std::sync::atomic::{AtomicUsize, Ordering};

/// What the title gives its job workers.
const JOB_WORKERS: i32 = 2;
/// `GetThreadPriority` failed.
const UNKNOWN: i32 = i32::MAX;

/// A call of one of the title's two functions that make a thread.
struct Site {
    at: usize,
    call: [u8; 5],
    /// The function called.
    makes: usize,
}

/// In the loop that makes the recording threads, and in the start of the render thread.
const RECORDER: usize = 0;
const RENDER: usize = 1;
const SITES: [Site; 2] = [
    Site { at: 0x43C_397F, call: [0xE8, 0x4C, 0xD6, 0x70, 0xFD], makes: 0x1AD_0FD0 },
    Site { at: 0x23C_EF1A, call: [0xE8, 0xD1, 0x1F, 0x70, 0xFF], makes: 0x1AD_0EF0 },
];
const NAMES: [&str; 2] = ["a recording thread", "the render thread"];

/// Function, argument, stack, priority, cores, name, last. Passed on as whole registers and stack slots, whatever of
/// them the title filled. Answers the thread's handle, or -1.
type Make = extern "system" fn(usize, usize, usize, usize, usize, usize, usize) -> isize;
static TITLES: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// The priority a thread at `own` is to get, if another.
fn raised(own: i32, workers: i32) -> Option<i32> {
    (own != UNKNOWN && own < workers).then_some(workers)
}

/// In place of the title's call at `SITES[WHICH]`.
extern "system" fn make<const WHICH: usize>(
    function: usize,
    argument: usize,
    stack: usize,
    priority: usize,
    cores: usize,
    name: usize,
    last: usize,
) -> isize {
    // SAFETY: stored before the call was changed: the function it called, with its own arguments.
    let title: Make = unsafe { std::mem::transmute(TITLES[WHICH].load(Ordering::Acquire)) };
    let thread = title(function, argument, stack, priority, cores, name, last);
    #[cfg(windows)]
    if thread != 0 && thread != -1 {
        raise(NAMES[WHICH], thread, hayt_hle::modules::kernel::title_priority(JOB_WORKERS));
    }
    thread
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetThreadPriority(thread: isize) -> i32;
    fn SetThreadPriority(thread: isize, priority: i32) -> i32;
}

/// The priority is read from the thread: the title takes it from a table of names, not only from the call.
#[cfg(windows)]
fn raise(what: &str, thread: isize, workers: i32) {
    // SAFETY: the handle of the thread the title just made.
    let own = unsafe { GetThreadPriority(thread) };
    let Some(to) = raised(own, workers) else { return };
    // SAFETY: as above.
    if unsafe { SetThreadPriority(thread, to) } != 0 {
        tracing::info!("thread priorities: {what} from {own} to {to}, as the job workers");
    } else {
        tracing::warn!("thread priorities: {what} stays at {own}: {}", std::io::Error::last_os_error());
    }
}

/// Changes both calls in the image of `size` bytes at `base`, or neither where any byte differs.
///
/// # Safety
/// `base` is the mapped title image, which stays mapped; no title thread runs yet.
#[cfg(windows)]
unsafe fn place(base: usize, size: usize) -> Result<(), String> {
    for site in &SITES {
        if site.at + site.call.len() > size {
            return Err(format!("title+{:#x} is past the image", site.at));
        }
        // SAFETY: inside the mapped image, by the check above.
        if unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.call.len()) } != site.call {
            return Err(format!("title+{:#x} is not the code this was written for", site.at));
        }
    }
    for (title, site) in TITLES.iter().zip(&SITES) {
        title.store(base + site.makes, Ordering::Release);
    }
    let hooks: [Make; 2] = [make::<RECORDER>, make::<RENDER>];
    for (site, hook) in SITES.iter().zip(hooks) {
        // SAFETY: a direct call of the image, compared above; the hook has the signature of the function called there.
        unsafe { hayt_loader::call_site(base + site.at, &site.call, hook as *const () as usize) }
            .map_err(|e| format!("title+{:#x}: {e}", site.at))?;
    }
    Ok(())
}

/// # Safety
/// As [`place`].
#[cfg(windows)]
pub(super) unsafe fn install(base: usize, size: usize) {
    let workers = hayt_hle::modules::kernel::title_priority(JOB_WORKERS);
    // The recorders are made at 0: level with the workers already.
    if workers <= 0 {
        println!("priorities     recorders, render thread and job workers level at {workers}");
        return;
    }
    // SAFETY: the caller's promise.
    match unsafe { place(base, size) } {
        Ok(()) => println!("priorities     recorders and render thread as the job workers, at {workers}"),
        Err(why) => println!("priorities     recorders and render thread as the title has them: {why}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_call_is_of_the_function_named() {
        for site in &SITES {
            let far = i32::from_le_bytes(site.call[1..].try_into().unwrap());
            assert_eq!((site.call[0], (site.at + 5).wrapping_add_signed(far as isize)), (0xE8, site.makes));
        }
    }

    #[test]
    fn a_thread_is_only_ever_raised() {
        // ARM64 Wine: the workers at 1.
        assert_eq!([raised(0, 1), raised(1, 1), raised(2, 1), raised(15, 1)], [Some(1), None, None, None]);
        // No cap: the render thread moves too.
        assert_eq!([raised(0, 2), raised(1, 2), raised(2, 2)], [Some(2), Some(2), None]);
        assert_eq!(raised(UNKNOWN, 2), None);
    }

    /// Both calls in memory laid out as the title's image, over a stand-in for the functions that make a thread. The only
    /// test that places these hooks.
    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn a_thread_made_there_gets_the_workers_priority() {
        use std::os::windows::io::AsRawHandle;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualAlloc(at: *const core::ffi::c_void, size: usize, kind: u32, protect: u32) -> *mut core::ffi::c_void;
        }
        const SIZE: usize = 0x450_0000;
        static ANSWER: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(0);
        extern "system" fn title(a: usize, b: usize, c: usize, d: usize, e: usize, f: usize, g: usize) -> isize {
            assert_eq!([a, b, c, d, e, f, g], [1, 2, 3, usize::MAX, 5, usize::MAX - 6, 7]);
            ANSWER.load(Ordering::SeqCst)
        }
        // SAFETY: addresses kept for this test alone, never freed.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, 0x2000, 0x01) } as usize;
        assert_ne!(base, 0);
        let write = |at: usize, bytes: &[u8]| {
            // SAFETY: inside the addresses kept above; the pages are made first (again changes nothing).
            unsafe {
                assert!(!VirtualAlloc((base + at) as *const _, bytes.len(), 0x1000, 0x40).is_null());
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), (base + at) as *mut u8, bytes.len());
            }
        };
        // SAFETY: written before.
        let read = |at: usize| unsafe { ((base + at) as *const [u8; 5]).read() };
        for site in &SITES {
            write(site.at, &site.call);
            let mut jump = vec![0x48, 0xB8]; // mov rax, title; jmp rax
            jump.extend((title as *const () as u64).to_le_bytes());
            jump.extend([0xFF, 0xE0]);
            write(site.makes, &jump);
        }
        // A smaller image, or one other byte at either: neither is changed.
        // SAFETY: the test's own image, which nothing runs now (here and below).
        assert!(unsafe { place(base, SITES[RECORDER].at + 4) }.unwrap_err().contains("past the image"));
        for site in &SITES {
            for i in 0..5 {
                write(site.at + i, &[site.call[i] ^ 1]);
                let before = SITES.each_ref().map(|s| read(s.at));
                assert!(unsafe { place(base, SIZE) }.unwrap_err().contains("not the code"));
                assert_eq!(SITES.each_ref().map(|s| read(s.at)), before);
                write(site.at + i, &[site.call[i]]);
            }
        }
        unsafe { place(base, SIZE) }.unwrap();
        let workers = hayt_hle::modules::kernel::title_priority(JOB_WORKERS);
        assert!(workers > 0, "no cap in the test's environment");
        for site in &SITES {
            assert_ne!(read(site.at), site.call);
            // Through the changed call itself.
            let far = i32::from_le_bytes(read(site.at)[1..].try_into().unwrap());
            // SAFETY: what the call now names, with the signature of `Make`.
            let made: Make = unsafe { std::mem::transmute((base + site.at + 5).wrapping_add_signed(far as isize)) };
            let call = || made(1, 2, 3, usize::MAX, 5, usize::MAX - 6, 7);
            for failed in [0, -1] {
                ANSWER.store(failed, Ordering::SeqCst);
                assert_eq!(call(), failed);
            }
            for (own, then) in [(0, workers), (1, workers), (workers, workers), (15, 15)] {
                let (end, ended) = std::sync::mpsc::channel::<()>();
                let thread = std::thread::spawn(move || ended.recv());
                let handle = thread.as_raw_handle() as isize;
                // SAFETY: a thread of the test's that waits.
                assert_ne!(unsafe { SetThreadPriority(handle, own) }, 0);
                ANSWER.store(handle, Ordering::SeqCst);
                assert_eq!(call(), handle);
                // SAFETY: as above.
                assert_eq!(unsafe { GetThreadPriority(handle) }, then, "from {own}");
                drop(end);
                let _ = thread.join();
            }
        }
    }
}
