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
#[cfg(test)]
use crate::descriptor::Heap;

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

}


#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::sync::Arc;
    #[allow(unused_imports)]
    use std::time::Instant;
    use super::*;
    use std::sync::atomic::AtomicU32;
    use std::time::Duration;


}
