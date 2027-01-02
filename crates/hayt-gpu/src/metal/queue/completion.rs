use std::collections::VecDeque;

/// GPU serials waiting for publication to guest memory.
pub(crate) struct CompletionState<T> {
    /// In submission order, including batches that share a serial.
    pub(crate) owed: VecDeque<(u64, T)>,
    pub(crate) last: u64,
    /// A caller took the FIFO prefix and is still publishing it outside the lock.
    pub(crate) paying: bool,
}

impl<T> CompletionState<T> {
    pub(crate) const fn new() -> Self {
        Self { owed: VecDeque::new(), last: 0, paying: false }
    }

    pub(crate) fn take_finished(&mut self, done: u64) -> Vec<T> {
        let mut finished = Vec::new();
        if !self.paying {
            while self.owed.front().is_some_and(|(serial, _)| *serial <= done) {
                finished.push(self.owed.pop_front().unwrap().1);
            }
            self.paying = !finished.is_empty();
        }
        finished
    }

    /// Even if the GPU has finished, a fence must wait for CPU publication.
    pub(crate) fn can_pay_immediately(&self, completed: u64) -> bool {
        !self.paying && self.owed.is_empty() && completed >= self.last
    }
}

/// An unwinding publisher may have written part of a batch that it already
/// removed from the queue. Stop the process before a later fence can report
/// that batch as complete or a queue waiter is left waiting for its publisher.
#[inline]
pub(crate) fn publish_or_abort(publish: impl FnOnce()) {
    struct AbortOnUnwind;

    impl Drop for AbortOnUnwind {
        #[cold]
        fn drop(&mut self) {
            std::process::abort();
        }
    }

    let on_unwind = AbortOnUnwind;
    publish();
    std::mem::forget(on_unwind);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, mpsc};
    use std::time::Duration;

    #[test]
    fn immediate_completion_requires_gpu_completion_and_an_empty_queue() {
        let mut completion = CompletionState::new();
        completion.last = 5;
        assert!(!completion.can_pay_immediately(4));
        assert!(completion.can_pay_immediately(5));
        completion.owed.push_back((5, 1));
        assert!(completion.take_finished(4).is_empty());
        assert!(!completion.can_pay_immediately(5));
    }


    #[cfg(all(unix, panic = "unwind"))]
    #[test]
    fn partial_publication_panicking_on_a_worker_aborts_the_process() {
        use std::os::unix::process::ExitStatusExt;
        use std::process::{Command, exit};

        const CHILD: &str = "HAYT_TEST_COMPLETION_UNWIND_CHILD";
        const INJECTED: &str = "injected panic after the first completion write";
        if std::env::var_os(CHILD).is_some() {
            let worker = std::thread::spawn(|| {
                let mut state = CompletionState::new();
                state.owed.extend([(5, 1), (5, 2)]);
                let batch = state.take_finished(5);
                let guest_memory = AtomicU64::new(0);
                publish_or_abort(|| {
                    guest_memory.store(batch[0], Ordering::Relaxed);
                    assert_eq!(guest_memory.load(Ordering::Relaxed), 1);
                    panic!("{INJECTED}");
                });
            });
            // With ordinary Rust worker unwinding, join returns and the process survives.
            exit(if worker.join().is_err() { 42 } else { 43 });
        }

        let module = module_path!().split_once("::").unwrap().1;
        let test_name = format!("{module}::partial_publication_panicking_on_a_worker_aborts_the_process");
        let child = Command::new(std::env::current_exe().unwrap())
            .env(CHILD, "1")
            .args(["--exact", &test_name, "--nocapture"])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&child.stderr);
        assert!(stderr.contains(INJECTED), "{stderr}");
        const SIGABRT: i32 = 6;
        assert_eq!(child.status.signal(), Some(SIGABRT), "{}\n{stderr}", child.status);
    }
}
