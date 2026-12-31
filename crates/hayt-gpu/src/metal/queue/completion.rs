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

    #[test]
    fn in_flight_cpu_publication_precedes_later_writes_and_guest_fence() {
        const TIMEOUT: Duration = Duration::from_secs(5);
        let memory = AtomicU64::new(0);
        let mut fence = std::ptr::null();
        assert_eq!(
            crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence),
            crate::object::S_OK
        );
        let fence_address = fence as usize;
        let state = Mutex::new(CompletionState::new());
        {
            let mut completion = state.lock().unwrap();
            completion.owed.push_back((5, 1u64));
            completion.last = 5;
        }
        let (claimed, wait_claimed) = mpsc::channel();
        let (attempted, wait_attempted) = mpsc::channel();
        let (publish, wait_publish) = mpsc::channel();
        let (resume, wait_resume) = mpsc::channel();

        std::thread::scope(|scope| {
            let (state, memory) = (&state, &memory);
            let earlier = scope.spawn(move || {
                let claimed_batch = state.lock().unwrap().take_finished(5);
                assert_eq!(claimed_batch, [1]);
                claimed.send(()).unwrap();
                wait_publish.recv_timeout(TIMEOUT).unwrap();
                publish_or_abort(|| {
                    memory.store(claimed_batch[0], Ordering::Relaxed);
                    state.lock().unwrap().paying = false;
                });
            });
            let later = scope.spawn(move || {
                wait_claimed.recv_timeout(TIMEOUT).unwrap();
                let mut completion = state.lock().unwrap();
                let immediate = completion.can_pay_immediately(5);
                completion.last = 6;
                completion.owed.push_back((6, 2));
                let ready = completion.take_finished(6);
                drop(completion);
                if immediate {
                    crate::fence::set(fence_address as crate::object::This, 1);
                }
                for value in ready {
                    memory.store(value, Ordering::Relaxed);
                }
                let early = (memory.load(Ordering::Relaxed), crate::fence::value(fence_address as crate::object::This));
                attempted.send((immediate, early)).unwrap();
                if matches!(wait_resume.recv_timeout(TIMEOUT), Ok(true)) {
                    assert_eq!(state.lock().unwrap().take_finished(6), [2]);
                    memory.store(2, Ordering::Relaxed);
                    crate::fence::set(fence_address as crate::object::This, 1);
                    state.lock().unwrap().paying = false;
                }
            });

            // The later caller must finish while publication is deliberately paused.
            // This catches holding the queue lock across a CPU write or waiting for
            // the in-flight publisher on a caller that may own a resource lock.
            let (immediate, early) = wait_attempted.recv_timeout(TIMEOUT).unwrap();
            publish.send(()).unwrap();
            earlier.join().unwrap();
            resume.send(!immediate && early == (0, 0)).unwrap();
            assert!(!immediate, "a queue Signal overtook unpublished memory");
            assert_eq!(early, (0, 0), "a later write or fence became visible first");
            let deadline = std::time::Instant::now() + TIMEOUT;
            while crate::fence::value(fence) == 0 && std::time::Instant::now() < deadline {
                std::thread::yield_now();
            }
            assert_eq!(crate::fence::value(fence), 1);
            assert_eq!(memory.load(Ordering::Relaxed), 2);
            later.join().unwrap();
        });
        assert!(state.lock().unwrap().can_pay_immediately(6));
        crate::fence::let_go(fence);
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
