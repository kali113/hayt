//! mac (`HAYT_LANDER=2`, 30 November): the shared written-pages marks
//! at flights' looks (`notes/relay.md` "Marks per flight").
//!
//! Shaders of every submission set bits in one bitmap per kind
//! (`crate::shadow::take_marks`), and a look takes all bits set so far and
//! clears them. A flight that may mark is not given while an earlier one
//! that may mark is not looked at (`relay::before_give`), but a flight that
//! plans no marks was looked at like any other: if a later flight that may
//! mark was in the air then, its look took that flight's marks set so far
//! (pages copied back at the wrong landing, maybe with bytes the GPU had
//! not finished; the later flight's look and landing without them). Now
//! such a look leaves the shared marks set for the later flight's look.
//!
//! With `HAYT_RELAY_MARKS=1` (off by default; `=2` to `=4`: that many
//! slots, `=1`: 4) a submission that may mark takes a marks slot in turn
//! and is given without waiting for an earlier one's look. The bitmaps
//! stay where the lists bind them (a root UAV recorded with each draw on
//! The title's threads, before the submission is known, so it cannot point
//! elsewhere per flight). Instead the submission's lists are followed, in
//! an `ExecuteCommandLists` of their own, by the slot's tail: the bitmaps'
//! written pages copied into the slot's two buffers, then zeroed (the read
//! marks, lock words and give-up count after them are not touched). The
//! GPU runs the flights' calls in send order on one queue, so each slot
//! holds exactly the marks set since the tail before, which are its
//! flight's (and those of flights before it that plan none, whose looks
//! left them). Its look reads the slot. A slot is taken again only once its
//! last flight has been looked at; that wait remains ("a look for the
//! shared marks").

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64,  Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;


/// Since the last line: looks that left the shared marks to a later
/// flight that may mark; pages found at the look of a flight that planned
/// no marks and took them (must be 0); with slots: submissions that may
/// mark (given a slot), of them given while an earlier one that may mark
/// was not looked at (another slot's), those that waited for the look of
/// the slot's last flight, and the µs; a slot taken while its last flight
/// was not looked at (must be 0).
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const LEFT: usize = 0;
const STRAY: usize = 1;
static STRAY_ALL: AtomicU64 = AtomicU64::new(0);

/// Tests: the take before 30 November (every look takes the marks).
#[cfg(test)]
pub(crate) static OLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tests: the pages (title addresses) each look took, in order.
#[cfg(test)]
pub(crate) static LOOKS: std::sync::Mutex<Vec<Vec<usize>>> = std::sync::Mutex::new(Vec::new());

/// Tests: the slots' tails given.
#[cfg(test)]
static TAILS: AtomicU64 = AtomicU64::new(0);

/// The most slots.
const MOST: usize = 4;


/// Tests: the slots plus 1 (1: off; 0: the environment).
#[cfg(test)]
pub(crate) static FORCED: AtomicU64 = AtomicU64::new(0);

/// A slot: the copies of the two bitmaps' written pages (mapped) and its
/// tail, recorded once (run again only after its last run's look).
struct Slot {
    copies: [(ID3D12Resource, usize); 2],
    tail: ID3D12CommandList,
    _allocator: ID3D12CommandAllocator,
}

struct Made {
    slots: Vec<Slot>,
    _zero: ID3D12Resource,
}

// SAFETY: D3D12 objects are free-threaded; a slot's list runs again and
// its copies are read only after its last run's look ([`take`]), all
// under the submission lock.
unsafe impl Send for Made {}
// SAFETY: as above.
unsafe impl Sync for Made {}

/// The slots, made when first asked for ([`made`]).
static MADE: OnceLock<Option<Made>> = OnceLock::new();

/// The slots (None: they could not be made; then submissions that may mark
/// wait as before, said once).
fn made() -> Option<&'static Made> {
    MADE.get_or_init(|| {
        let made = make();
        if made.is_none() {
            tracing::warn!("HAYT_RELAY_MARKS: no marks slots could be made; submissions that may mark wait as before");
        }
        made
    })
    .as_ref()
}

fn make() -> Option<Made> {
    let host = crate::host::host()?;
    // The written pages only: the read marks, the lock words of emulated
    // 64-bit atomics and the give-up count follow them in the buffer.
    let bytes = u64::from(hayt_shader::emit::VIEW_WRITE_BITS / 8);
    let bitmaps = [crate::shadow::view_writes_buffer(false)?, crate::shadow::view_writes_buffer(true)?];
    let zeroed = || {
        let (buffer, data) = host.shared_buffer(bytes)?;
        // SAFETY: our mapped buffer of `bytes` bytes.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
        crate::host::name(&buffer, || "marks slot".into());
        Some((buffer, data as usize))
    };
    let (zero, _) = zeroed()?;
    let mut slots = Vec::new();
    for _ in 0..MOST {
        let copies = [zeroed()?, zeroed()?];
        // SAFETY: plain object creation and recording of our own list.
        let slot = unsafe {
            let allocator: ID3D12CommandAllocator =
                host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
            let list: ID3D12GraphicsCommandList =
                host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
            let both = |from, to| bitmaps.each_ref().map(|b| crate::host::transition(b, from, to));
            // A call of its own: the bitmaps (buffers, made in the common
            // state on a custom heap, used only as root UAVs) have decayed
            // to the common state at the end of the flight's call. All
            // unordered-access writes before are done first.
            let [a, b] = both(D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list.ResourceBarrier(&[crate::host::uav_barrier(), a, b]);
            for (copy, bitmap) in copies.iter().zip(&bitmaps) {
                list.CopyBufferRegion(&copy.0, 0, bitmap, 0, bytes);
            }
            list.ResourceBarrier(&both(D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST));
            for bitmap in &bitmaps {
                list.CopyBufferRegion(bitmap, 0, &zero, 0, bytes);
            }
            list.ResourceBarrier(&both(D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON));
            list.Close().ok()?;
            crate::host::name(&list, || "marks slot tail".into());
            Slot { copies, tail: list.cast().ok()?, _allocator: allocator }
        };
        slots.push(slot);
    }
    Some(Made { slots, _zero: zero })
}




/// What a look is to take, from [`before_look`].
pub(crate) struct Taking {
    planned: bool,
    left: bool,
}

/// Before flight `seq`'s look (`finish_look`): a flight with a slot takes
/// the slot's copies; any other leaves the shared marks set if a later
/// flight in the air may mark (that one's look, or its slot's tail, takes
/// them; marks this flight set, if its plan missed them, go back at that
/// later landing). Under the submission lock.
pub(crate) fn before_look(seq: u64) -> Taking {
    let (planned, slot, later) = {
        let l = super::line();
        let mut from = l.flights.iter().skip_while(|f| f.seq != seq);
        let (planned, slot) = from.next().map_or((false, None), |f| (f.plan.marks, f.plan.marks_slot));
        (planned, slot, from.any(|f| f.plan.marks))
    };
    if let Some(slot) = slot
        && let Some(made) = made()
    {
        crate::shadow::take_copies(made.slots[slot].copies.each_ref().map(|c| c.1));
        return Taking { planned, left: false };
    }
    #[cfg(test)]
    let later = later && !OLD.load(Relaxed);
    if later {
        COUNTS[LEFT].fetch_add(1, Relaxed);
    }
    crate::shadow::leave_marks(later);
    Taking { planned, left: later }
}

impl Taking {
    /// After the look: what it took (`Look::marked`).
    pub(crate) fn after(self, marked: &crate::shadow::Marked) {
        crate::shadow::leave_marks(false);
        crate::shadow::take_copies([0; 2]);
        let pages: usize = marked.iter().map(|(_, p)| p.len()).sum();
        #[cfg(test)]
        LOOKS.lock().unwrap_or_else(|e| e.into_inner()).push(marked.iter().flat_map(|(_, p)| p.iter().copied()).collect());
        if !self.planned && !self.left && pages > 0 {
            COUNTS[STRAY].fetch_add(pages as u64, Relaxed);
            STRAY_ALL.fetch_add(pages as u64, Relaxed);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(pages, "HAYT_LANDER=2: marks found at the look of a flight that planned none"));
        }
    }
}

/// Tests: (looks that left the marks, pages found at the look of a flight
/// that planned none since the start), not taken.
#[cfg(test)]
pub(crate) fn counts() -> (u64, u64) {
    (COUNTS[LEFT].load(Relaxed), STRAY_ALL.load(Relaxed))
}

/// Tests: (submissions given a slot, given while an earlier one that may
/// mark was not looked at, waited for the slot's last flight's look, slots
/// taken early since the start, tails given), not taken.
#[cfg(test)]
pub(crate) fn slot_counts() -> (u64, u64, u64, u64, u64) {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    (c(ASKED), c(AHEAD), c(WAITED), EARLY_ALL.load(Relaxed), TAILS.load(Relaxed))
}

