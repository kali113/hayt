//! Background worker for heap-indexed texture creation and detiling
//! (`HAYT_HEAP_WORKER=1`, off by default).
//!
//! Moves host texture creation, staging allocation, memory comparison/hashing,
//! and CPU detiling for bindless heap-indexed textures off `Host::execute` onto
//! a single dedicated thread (`hayt-heap`).
//!
//! D3DMetal / single-queue invariants:
//! - No second D3D12 command queue: the worker never submits commands and never
//!   acquires `Host::submitted`, preserving `Host::quiet()` (shader-visible heap
//!   creation serialization), `Host::lost()` / queue replacement, `Mark` checks,
//!   and linear `HostTexture::state` tracking.
//! - Isolated staging pool ([`WorkerStaging`]): worker-owned upload chunks and
//!   oversize buffers are transferred to [`ReadyBatch`] and only returned when
//!   `Host::execute` finishes waiting on its fence, so `crate::texture::recycle`
//!   can never rewind or overwrite staging memory in use by the worker.
//! - Delayed slot publication ([`Publish`]): a host descriptor slot is only
//!   mirrored to its new texture inside `Host::execute` once the upload copy is
//!   recorded ahead of the title's lists; if the title overwrote the slot or the
//!   texture became host/GPU-written meanwhile, the stale upload is skipped.
//! - No rayon contention: the worker runs detiles sequentially on itself and
//!   never calls `crate::texture::in_parallel`, avoiding work-stealing deadlocks
//!   and contention with `Host::execute`.
//! - Table-bound textures (`Step::Texture`) stay synchronous in `Host::execute`
//!   so UI and explicit draws never flicker.

use std::sync::atomic::{AtomicBool,   Ordering::Relaxed};
use std::sync::{  Mutex, MutexGuard, OnceLock};



#[cfg(test)]
thread_local! {
    /// Test-only per-thread override for [`on`]: `None` uses `HAYT_HEAP_WORKER`,
    /// `Some(b)` forces `b` on this thread without disturbing parallel tests.
    static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether background heap-indexed texture uploads are enabled
/// (`HAYT_HEAP_WORKER=1`).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_ON.get() {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("HAYT_HEAP_WORKER"))
}
























fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Fast lock-free check used by `Host::execute` to see if pre-staged uploads
/// are waiting to be recorded and published (mac: tests only here; main-mac's
/// `bindless::uploads` has no early return to guard).
#[cfg(test)]
pub(crate) fn has_ready() -> bool {
    READY_COUNT.load(Relaxed) > 0
}






/// Held by whoever runs the texture pass (the worker, or an urgent recording
/// thread preempting it via [`urgent`]).
static PASS: Mutex<()> = Mutex::new(());
/// Set while an urgent caller is waiting for [`PASS`].
static URGENT: AtomicBool = AtomicBool::new(false);


/// Preempts the worker for an urgent synchronous caller (e.g. a one-time bake
/// draw on a recording thread): the worker yields [`PASS`] and flushes what it
/// has staged so far.
#[allow(dead_code)] // used by tests and Phase 2 bake-source pre-upload
pub(crate) fn urgent() -> MutexGuard<'static, ()> {
    if let Ok(pass) = PASS.try_lock() {
        return pass;
    }
    URGENT.store(true, Relaxed);
    let pass = lock(&PASS);
    URGENT.store(false, Relaxed);
    pass
}


/// Periodic frame-log summary for `HAYT_HEAP_WORKER`.
#[cfg(feature = "diagnostics")]
pub(crate) fn log(frames: f64) {
    let [busy, detiling, batches, shown, stale, skipped] =
        std::array::from_fn::<f64, 6, _>(|i| STATS[i].swap(0, Relaxed) as f64 / frames);
    if busy > 0.0 || batches > 0.0 || shown > 0.0 {
        tracing::info!(
            "heap worker (HAYT_HEAP_WORKER), per frame: {:.1} ms busy ({:.1} ms detiling); \
             {batches:.1} batches, {shown:.0} slots published, {stale:.1} overwritten before publish, \
             {skipped:.1} skipped (host/GPU written or evicted)",
            busy / 1e6,
            detiling / 1e6,
        );
    }
}




/// Held by a test that enables the worker, and by GPU tests that must not run
/// beside one: `kick_worker_heaps` wakes the worker for every shader-visible
/// heap, so a test's heap swept by it loses its tracked page changes.
#[cfg(test)]
pub(crate) fn serial() -> MutexGuard<'static, ()> {
    static TEST_LOCK: Mutex<()> = Mutex::new(());
    lock(&TEST_LOCK)
}

/// Test helper: temporarily enables `heap_worker` on the calling thread and
/// resets its queues cleanly on drop.
#[cfg(test)]
pub(crate) struct EnableForTest {
    prev: Option<bool>,
    _guard: MutexGuard<'static, ()>,
}

#[cfg(test)]
impl EnableForTest {
    pub(crate) fn new() -> Self {
        let guard = serial();
        let prev = TEST_ON.replace(Some(true));
        // Drain any stale entries left by an earlier test.
        drop(take_ready());
        EnableForTest {
            prev,
            _guard: guard,
        }
    }

    /// Runs `process_heap` synchronously on the caller thread (under `PASS`) so
    /// GPU integration tests can assert exact publication/upload ordering
    /// without racing wall-clock sleeps.
    pub(crate) fn step_heap(&self, heap: &Heap) {
        let _pass = lock(&PASS);
        process_heap(heap);
    }
}

#[cfg(test)]
impl Drop for EnableForTest {
    fn drop(&mut self) {
        drop(take_ready());
        TEST_ON.set(self.prev);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;
    use std::time::Duration;

    /// Urgent preemption hands `PASS` from a busy worker loop to the urgent
    /// caller promptly without deadlock.
    #[test]
    fn urgent_preempts_worker_without_deadlock() {
        let stop = Arc::new(AtomicBool::new(false));
        let yields = Arc::new(AtomicU32::new(0));
        let stop_w = stop.clone();
        let yields_w = yields.clone();
        let handle = std::thread::spawn(move || {
            while !stop_w.load(Relaxed) {
                {
                    let _pass = lock(&PASS);
                    for _ in 0..500 {
                        if make_way() {
                            yields_w.fetch_add(1, Relaxed);
                            break;
                        }
                        std::thread::sleep(Duration::from_micros(50));
                    }
                }
                while make_way() {
                    std::thread::yield_now();
                }
            }
        });
        // Give the worker a moment to enter `PASS`.
        std::thread::sleep(Duration::from_millis(5));
        for _ in 0..8 {
            let started = Instant::now();
            let _guard = urgent();
            assert!(
                started.elapsed() < Duration::from_secs(2),
                "urgent() took too long to preempt worker"
            );
            drop(_guard);
            std::thread::sleep(Duration::from_millis(2));
        }
        stop.store(true, Relaxed);
        handle.join().unwrap();
        assert!(
            yields.load(Relaxed) > 0,
            "worker should have observed make_way()"
        );
    }

    /// Worker staging chunks are isolated from `crate::texture::recycle`:
    /// recycling the synchronous pools never resets or drops a worker chunk
    /// held by an active `ReadyDrain`, and returning chunks shrinks back after
    /// `recent::WINDOW`.
    #[test]
    fn worker_staging_leases_isolated_from_recycle() {
        let Some(_host) = crate::host::host() else {
            return;
        };
        let chunk = take_worker_chunk().expect("worker chunk");
        let raw = windows::core::Interface::as_raw(&chunk.0) as usize;
        // Rewinding the synchronous pools must not affect `WORKER_STAGING`.
        crate::texture::recycle();
        {
            let pool = lock(&WORKER_STAGING);
            assert!(
                !pool
                    .free_chunks
                    .iter()
                    .any(|(b, _)| windows::core::Interface::as_raw(b) as usize == raw),
                "checked-out worker chunk must stay exclusively owned across texture::recycle()"
            );
        }
        return_staging(vec![chunk], Vec::new());
        {
            let pool = lock(&WORKER_STAGING);
            assert!(
                pool.free_chunks
                    .iter()
                    .any(|(b, _)| windows::core::Interface::as_raw(b) as usize == raw),
                "returned worker chunk should be available for reuse"
            );
        }
    }
}
