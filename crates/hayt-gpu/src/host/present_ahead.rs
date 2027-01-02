//! mac (`HAYT_LANDER=2`, the present sent ahead): with the relay the present
//! no longer waits for the flights in the air. The picture's copy to the
//! back buffer (and the blend pass) is a list of its own, sent to the queue
//! behind them under the submission lock, in send order, and not waited
//! for; `Present` goes behind it on the same queue. A ring of [`MOST`] such
//! lists, each with the fence value it runs to, holds them (and the
//! textures they read) until they have run; a present with all of them in
//! the air waits for the oldest, so the title stays at most [`MOST`]
//! frames ahead of the GPU at its present (pacing).
//!
//! The present still settles, as before, where something at it reads what
//! the flights write on the CPU ([`wait_reason`]): a frame saved or listed
//! and render targets noted (diagnostics read-backs, also the black-frame
//! look), the frame recorder, `HAYT_AB` (its clock), and objects retired
//! with no release for a second (`release_retired` needs a moment with
//! nothing later in the air, which the present gave each frame). A resize
//! of the swap chain or a new one waits for the copies in the air. Without
//! the relay (`HAYT_LANDER` unset, 1, verify, verify2) nothing changes.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::AtomicU64;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

use super::HostList;


/// A present list and what its copy holds until it has run.
struct Slot {
    list: HostList,
    /// The value of [`Ring::fence`] its last copy runs to.
    value: u64,
    /// The textures that copy reads or writes (the picture, the overlay,
    /// the blend's result).
    held: Vec<ID3D12Resource>,
    /// Its blend pass's views (`crate::composite::heap`), made on first use.
    heap: Option<ID3D12DescriptorHeap>,
}

/// The present lists sent ahead (a `Presenter`'s).
#[derive(Default)]
pub(crate) struct Ring {
    slots: Vec<Slot>,
    fence: Option<ID3D12Fence>,
    /// The last value signalled.
    sent: u64,
    /// A signal failed: no more presents go ahead.
    broken: bool,
}

impl Ring {




    /// The fence's completed value (`None`: no fence).
    fn completed(&self) -> Option<u64> {
        // SAFETY: a plain query of our fence.
        self.fence.as_ref().map(|f| unsafe { f.GetCompletedValue() })
    }

    /// Waits until the copies sent up to `value` have run (2 s at most).
    /// Whether they have.
    pub(crate) fn ran(&self, value: u64) -> bool {
        let started = Instant::now();
        while self.completed().is_some_and(|done| done < value) {
            if started.elapsed() > Duration::from_secs(2) {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::warn!(value, "HAYT_LANDER=2: a present copy sent ahead did not run in 2 s"));
                return false;
            }
            std::thread::sleep(Duration::from_micros(100));
        }
        true
    }

    /// Waits for every copy in the air (a resize of the swap chain, a new
    /// one, the ring dropped).
    pub(crate) fn drain(&self) {
        if self.slots.iter().any(|s| s.value > 0 && s.value != u64::MAX) {
            self.ran(self.sent);
        }
    }

    /// The last value signalled (tests).
    #[cfg(test)]
    pub(crate) fn sent(&self) -> u64 {
        self.sent
    }

    /// Present lists made (tests).
    #[cfg(test)]
    pub(crate) fn made(&self) -> usize {
        self.slots.len()
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        self.drain();
    }
}


/// Presents sent ahead over the run (tests).
#[cfg(test)]
pub(crate) fn ahead_all() -> u64 {
    AHEAD_ALL.load(Relaxed)
}





/// Tests: 0 as found, 1 never due, 2 always due ([`retired_due`]).
#[cfg(test)]
pub(crate) static FORCED_DUE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);


/// Milliseconds since the first ask.
fn now_ms() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// When `release_retired` last ran ([`now_ms`]).
static RELEASED_AT: AtomicU64 = AtomicU64::new(0);

/// `release_retired` ran.
pub(crate) fn released() {
    RELEASED_AT.store(now_ms(), Relaxed);
}

