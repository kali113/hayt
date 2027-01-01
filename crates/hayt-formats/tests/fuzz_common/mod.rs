//! Shared by the fuzz tests of several crates: a seeded generator, mutations,
//! a cap on single allocations and a watchdog for cases that do not end.
//!
//! By default each test runs a few fixed seeds. For a long run set
//! `FUZZ_SECS` (how long each test goes on) and `FUZZ_SEED` (where it
//! starts); a failure prints its seed, and `FUZZ_SEED=<seed> FUZZ_SECS=0`
//! runs that one alone.

#![allow(dead_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// No case may ask for more than this at once.
pub static LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);

pub struct Capped;

// SAFETY: every call goes to the system allocator unchanged, or fails.
unsafe impl GlobalAlloc for Capped {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if l.size() > LIMIT.load(Relaxed) {
            return std::ptr::null_mut();
        }
        // SAFETY: the caller's contract is the system allocator's.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: the caller's contract is the system allocator's.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        if n > LIMIT.load(Relaxed) {
            return std::ptr::null_mut();
        }
        // SAFETY: the caller's contract is the system allocator's.
        unsafe { System.realloc(p, l, n) }
    }
}

/// SplitMix64.
#[derive(Clone)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
    pub fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }
    pub fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())]
    }
    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
    /// Fewer than `below` words' worth of `each` bytes.
    pub fn blob(&mut self, below: usize, each: usize) -> Vec<u8> {
        let n = self.below(below) * each;
        self.bytes(n)
    }
    /// A number likely to be at an edge.
    pub fn edge(&mut self, len: usize) -> u64 {
        match self.below(8) {
            0 => 0,
            1 => u64::MAX,
            2 => u64::from(u32::MAX) - self.below(16) as u64,
            3 => 0x7fff_ffff + self.below(3) as u64,
            4 => len as u64 + self.below(9) as u64,
            5 => (len as u64).saturating_sub(self.below(9) as u64),
            6 => self.below(64) as u64,
            _ => self.next() >> self.below(64),
        }
    }
    /// Damage a file: a few of bit flips, edge values, cuts, copies.
    pub fn mutate(&mut self, data: &mut Vec<u8>) {
        for _ in 0..1 + self.below(6) {
            if data.is_empty() {
                let n = self.below(64);
                *data = self.bytes(n);
                continue;
            }
            let at = self.below(data.len());
            match self.below(9) {
                0 => data[at] ^= 1 << self.below(8),
                1 => data[at] = self.next() as u8,
                2 | 3 => {
                    let width = self.pick(&[1usize, 2, 4, 8]);
                    let value = self.edge(data.len()).to_le_bytes();
                    let at = at & !(width.min(4) - 1);
                    let end = (at + width).min(data.len());
                    data[at..end].copy_from_slice(&value[..end - at]);
                }
                4 => data.truncate(at),
                5 => {
                    let n = 1 + self.below(32);
                    let extra = self.bytes(n);
                    data.splice(at..at, extra);
                }
                6 => {
                    let n = (1 + self.below(64)).min(data.len() - at);
                    data.drain(at..at + n);
                }
                7 => {
                    let from = self.below(data.len());
                    let n = (1 + self.below(64)).min(data.len() - from.max(at));
                    data.copy_within(from..from + n, at);
                }
                _ => {
                    let from = self.below(data.len());
                    let n = (1 + self.below(256)).min(data.len() - from);
                    let part = data[from..from + n].to_vec();
                    data.splice(at..at, part);
                }
            }
        }
    }
}

static DOING: AtomicU64 = AtomicU64::new(0);

/// Runs `case` over seeds: `fixed` of them, or for `FUZZ_SECS` seconds.
pub fn run(name: &str, fixed: u64, mut case: impl FnMut(u64, &mut Rng)) {
    let read = |v: &str| std::env::var(v).ok().and_then(|v| v.parse::<u64>().ok());
    let first = read("FUZZ_SEED").unwrap_or(1);
    let secs = read("FUZZ_SECS");
    LIMIT.store(
        read("FUZZ_ALLOC_MB").unwrap_or(384) as usize * 1024 * 1024,
        Relaxed,
    );
    let finished = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let done = finished.clone();
    let label = name.to_owned();
    let beat = std::sync::Arc::new(AtomicU64::new(0));
    let seen = beat.clone();
    let watch = std::thread::spawn(move || {
        let (mut last, mut since) = (0, Instant::now());
        while !done.load(Relaxed) {
            std::thread::park_timeout(Duration::from_secs(1));
            let now = seen.load(Relaxed);
            if now != last {
                (last, since) = (now, Instant::now());
            } else if since.elapsed() > Duration::from_secs(30) {
                eprintln!("FUZZ HANG {label} seed {}", DOING.load(Relaxed));
                std::process::abort();
            }
        }
    });
    let start = Instant::now();
    let mut seed = first;
    let mut cases = 0u64;
    loop {
        DOING.store(seed, Relaxed);
        let mut rng = Rng(seed.wrapping_mul(0x2545_f491_4f6c_dd1d));
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| case(seed, &mut rng)));
        if let Err(panic) = result {
            eprintln!("FUZZ FAIL {name} seed {seed}");
            std::panic::resume_unwind(panic);
        }
        beat.fetch_add(1, Relaxed);
        cases += 1;
        seed += 1;
        let more = match secs {
            Some(s) => start.elapsed() < Duration::from_secs(s),
            None => cases < fixed,
        };
        if !more {
            break;
        }
    }
    finished.store(true, Relaxed);
    watch.thread().unpark();
    watch.join().ok();
    println!("FUZZ OK {name} cases {cases} seeds {first}..{seed}");
}
