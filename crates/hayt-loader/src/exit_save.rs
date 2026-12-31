//! What is still to be written when the title exits by itself, written
//! while every thread still runs. `threads::detach_all` ends the other
//! threads, and one that ends in the middle of making a pipeline keeps the
//! lock a save needs, so a save after it could wait for ever; and what the
//! host process does at its own end can be cut short under Wine.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU8, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

/// How long the exit waits for the save.
const LIMIT: Duration = Duration::from_secs(5);

/// The thread that still saves, 0 for none: `detach_all` leaves it running,
/// since ending it would keep the save's locks taken for good.
static SAVING: AtomicU32 = AtomicU32::new(0);

pub(crate) fn saving() -> Option<u32> {
    Some(SAVING.load(Ordering::SeqCst)).filter(|id| *id != 0)
}

/// Runs `save` on a thread of its own and waits for it, 5 seconds at most.
/// Call it before the process starts to exit. `save` must write its files
/// under another name first: the process may end while it still runs.
pub fn save_before_exit(save: fn()) {
    let started = std::time::Instant::now();
    let done = run(save, LIMIT);
    let ms = started.elapsed().as_millis() as u64;
    if done {
        tracing::info!(ms, "saved before the title's exit");
    } else {
        tracing::warn!(ms, "the save before the title's exit did not finish; the exit goes on");
    }
}

/// Whether `save` ran to its end within `limit`. One that has not started
/// by then never does.
fn run(save: impl FnOnce() + Send + 'static, limit: Duration) -> bool {
    const WAITS: u8 = 0;
    const RUNS: u8 = 1;
    const GIVEN_UP: u8 = 2;
    let state = Arc::new(AtomicU8::new(WAITS));
    let theirs = state.clone();
    let (done, wait) = channel();
    let thread = std::thread::Builder::new().name("hayt-exit-save".into()).spawn(move || {
        SAVING.store(thread_id(), Ordering::SeqCst);
        if theirs.compare_exchange(WAITS, RUNS, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
            save();
        }
        SAVING.store(0, Ordering::SeqCst);
        let _ = done.send(());
    });
    if thread.is_err() {
        return false;
    }
    match wait.recv_timeout(limit) {
        Ok(()) => true,
        // It panicked: nothing to wait for.
        Err(RecvTimeoutError::Disconnected) => {
            SAVING.store(0, Ordering::SeqCst);
            false
        }
        Err(RecvTimeoutError::Timeout) => {
            let _ = state.compare_exchange(WAITS, GIVEN_UP, Ordering::SeqCst, Ordering::SeqCst);
            false
        }
    }
}

fn thread_id() -> u32 {
    #[cfg(windows)]
    // SAFETY: a plain query of the calling thread.
    return unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    #[cfg(not(windows))]
    1
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// One test, since `SAVING` is the process's: a save that ends is waited
    /// for, a panic ends the wait, and one that hangs holds the exit up for
    /// the limit only and is left running.
    #[test]
    fn the_exit_waits_for_the_save_but_not_for_ever() {
        let long = Duration::from_secs(60);
        let saved = Arc::new(AtomicU32::new(0));
        let theirs = saved.clone();
        assert!(run(
            move || {
                std::thread::sleep(Duration::from_millis(50));
                theirs.store(1, Ordering::SeqCst);
            },
            long
        ));
        assert_eq!((saved.load(Ordering::SeqCst), saving()), (1, None));

        let started = Instant::now();
        assert!(!run(|| panic!("a save that fails (expected)"), long));
        assert!(started.elapsed() < long / 2);
        assert_eq!(saving(), None);

        let (release, held) = channel::<()>();
        let started = Instant::now();
        assert!(!run(move || drop(held.recv()), Duration::from_millis(500)));
        assert!(started.elapsed() < long / 2);
        assert!(saving().is_some(), "detach_all must leave it running");
        drop(release);
        while saving().is_some() {
            assert!(started.elapsed() < long);
            std::thread::yield_now();
        }
    }
}
