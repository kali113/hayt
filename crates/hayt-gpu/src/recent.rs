//! Scratch memory kept by what recent work needed: the texture staging
//! chunks and big staging buffers ([`Peak`]), the snapshot buffers and the
//! big textures' read buffers ([`Pool`]) give back what the last [`WINDOW`]
//! did not use, and keep all it did (a pool kept at its peak for good held
//! 512 MB after one heavy submission).

use std::time::{Duration, Instant};

/// How long what was used is kept after its last use: ~300 frames at 30
/// fps (a few frames of today's 2-3 s world frames). Steady play, where
/// each frame needs what the last did, never sees a release, nor does a
/// load that recurs within it, and a menu or a loading screen gives its
/// memory back that long after the load. Remaking is the price of a load that comes back
/// after longer (upload buffers cost ~5 ms per 12.7 MB, fresh snapshots a
/// page fault per 4 KiB).
pub(crate) const WINDOW: Duration = Duration::from_secs(10);



/// Snapshot buffers kept for reuse (already touched, so no page faults),
/// each with when it was returned.
pub(crate) struct Pool {
    /// Smallest first, and of equal sizes the last returned first: a buffer
    /// that serves one submission serves the next, and the others of its
    /// size, which would rotate through and never age, go unused.
    free: Vec<(Vec<u8>, Instant)>,
}

impl Pool {
    pub(crate) const fn new() -> Self {
        Pool { free: Vec::new() }
    }





    /// Releases the largest buffer that was not returned in the last
    /// [`WINDOW`], if any, to be dropped by the caller outside the pool's
    /// lock: one a call (once a frame), so that freeing a peak's buffers
    /// does not fall on one frame.
    pub(crate) fn trim(&mut self, now: Instant) -> Option<Vec<u8>> {
        let i = self
            .free
            .iter()
            .rposition(|&(_, at)| now.saturating_duration_since(at) > WINDOW)?;
        Some(self.free.remove(i).0)
    }

    /// Bytes held (tests).
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> usize {
        self.free.iter().map(|(v, _)| v.capacity()).sum()
    }
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use std::collections::VecDeque;
    use super::*;

    const FRAME: Duration = Duration::from_millis(33);
    const MIB: usize = 1 << 20;




}
