//! mac: things let go on a thread of their own, where letting them go takes locks and system calls that a frame
//! need not wait for (`crate::metal::texture`: the write watches of textures nothing shows any more). Plain std,
//! so its tests run everywhere.
//!
//! Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, mpsc};

/// Things that may wait for the thread at most: past it the caller lets its own go.
const WAITING_MOST: usize = 4096;
/// Things let go at a time, so that `let_go` holds no lock for long.
const AT_ONCE: usize = 64;

pub(crate) struct Aside<T: Send + 'static> {
    to: OnceLock<Option<Mutex<mpsc::Sender<Vec<T>>>>>,
    waiting: AtomicUsize,
    name: &'static str,
    /// Run first on the thread.
    begin: fn(),
    let_go: fn(Vec<T>),
}

impl<T: Send + 'static> Aside<T> {
    pub(crate) const fn new(name: &'static str, begin: fn(), let_go: fn(Vec<T>)) -> Self {
        Self { to: OnceLock::new(), waiting: AtomicUsize::new(0), name, begin, let_go }
    }

    /// Lets `gone` go on the thread, or here where there is none or it is far behind.
    pub(crate) fn give(&'static self, gone: Vec<T>) {
        let n = gone.len();
        if n == 0 {
            return;
        }
        let thread = self.to.get_or_init(|| {
            let (to, from) = mpsc::channel();
            let run = move || self.run(from);
            std::thread::Builder::new().name(self.name.into()).spawn(run).ok().map(|_| Mutex::new(to))
        });
        if let Some(to) = thread.as_ref().filter(|_| self.waiting.load(Relaxed) + n <= WAITING_MOST) {
            self.waiting.fetch_add(n, Relaxed);
            let sent = to.lock().unwrap_or_else(|e| e.into_inner()).send(gone);
            if let Err(mpsc::SendError(back)) = sent {
                self.waiting.fetch_sub(n, Relaxed);
                (self.let_go)(back);
            }
        } else {
            (self.let_go)(gone);
        }
    }

    fn run(&self, from: mpsc::Receiver<Vec<T>>) {
        (self.begin)();
        for mut gone in from {
            while !gone.is_empty() {
                let some = gone.split_off(gone.len().saturating_sub(AT_ONCE));
                let n = some.len();
                (self.let_go)(some);
                self.waiting.fetch_sub(n, Relaxed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    type Seen = Mutex<Vec<(std::thread::ThreadId, Vec<u32>)>>;

    fn wait_for(done: impl Fn() -> bool) {
        let from = Instant::now();
        while !done() {
            assert!(from.elapsed() < Duration::from_secs(20), "the thread did not come to it");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn each_thing_goes_once_a_few_at_a_time_on_the_thread() {
        static SEEN: Seen = Mutex::new(Vec::new());
        static ASIDE: Aside<u32> =
            Aside::new("aside test", || (), |some| SEEN.lock().unwrap().push((std::thread::current().id(), some)));
        ASIDE.give(Vec::new());
        ASIDE.give((0..150).collect());
        ASIDE.give(vec![150]);
        wait_for(|| ASIDE.waiting.load(Relaxed) == 0);
        let seen = SEEN.lock().unwrap();
        assert!(seen.iter().all(|(by, some)| *by != std::thread::current().id() && some.len() <= AT_ONCE));
        let mut all: Vec<u32> = seen.iter().flat_map(|(_, some)| some.clone()).collect();
        all.sort_unstable();
        assert_eq!(all, (0..=150).collect::<Vec<_>>());
    }

    #[test]
    fn a_thread_far_behind_is_not_waited_for() {
        static OPEN: AtomicBool = AtomicBool::new(false);
        static SEEN: Seen = Mutex::new(Vec::new());
        static ASIDE: Aside<u32> = Aside::new("aside test", || wait_for(|| OPEN.load(Relaxed)), |some| {
            SEEN.lock().unwrap().push((std::thread::current().id(), some));
        });
        ASIDE.give((0..WAITING_MOST as u32).collect());
        ASIDE.give(vec![7, 8]);
        assert_eq!(*SEEN.lock().unwrap(), [(std::thread::current().id(), vec![7, 8])], "here, and at once");
        OPEN.store(true, Relaxed);
        wait_for(|| ASIDE.waiting.load(Relaxed) == 0);
        assert_eq!(SEEN.lock().unwrap().iter().map(|s| s.1.len()).sum::<usize>(), WAITING_MOST + 2);
    }
}
