//! mac (`HAYT_LANDER=2` with `HAYT_RELAY_GPU_COPIES=1`, off by
//! default; `=verify` keeps the old path and checks): a title copy that
//! would wait for a flight (into or out of what it may write, into what its
//! shaders read, or a copy-order split's later part) is made on the GPU,
//! in order, at the front of the next submission, behind the flights on the
//! same queue: the console's order, with no CPU wait and no split wait
//! (`notes/overlap-stages-design.md` §2 row 3, E4 "Title
//! copies on the GPU"). Aliased memory is one RAM: a copy between the
//! aliased buffers changes title memory itself.
//!
//! What qualifies: not a Move, destination and source apart, the
//! destination in one aliased copy (not carved), no page of either side
//! shown at a second title address (`watch::aliased`, `notes/tile-probe.md`
//! probe 8), no host copy of its own over the destination, and every flight
//! that may write either side writing it only on the GPU in place (not at
//! its landing on the CPU). A source outside aliased memory is staged into
//! upload memory at the copy (after its gates). A later CPU step of the
//! same submission that reads the destination or writes either side makes
//! the pending copies it meets on the CPU first, with the old gates.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;

use crate::shadow::Shadow;



/// Tests: 1 off, 2 on, 3 verify (0: the environment).
#[cfg(test)]
pub(crate) static FORCED: AtomicU64 = AtomicU64::new(0);


/// Since the last line: copies made on the GPU, their bytes; those that
/// kept the old path, by reason; `=verify`: qualified, checked at the
/// landing, bytes that differed.
static COUNTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const V_CHECKED: usize = 10;
const V_DIFFERED: usize = 11;
/// `=verify`: bytes that differed since the start.
static DIFFERED_ALL: AtomicU64 = AtomicU64::new(0);

/// Tests: (done, kept by a reason in all, `=verify` checked, `=verify`
/// bytes differed since the start).
#[cfg(test)]
pub(crate) fn counts() -> (u64, u64, u64, u64) {
    let kept = (R_MOVE..=R_LIST).map(|i| COUNTS[i].load(Relaxed)).sum();
    (COUNTS[DONE].load(Relaxed), kept, COUNTS[V_CHECKED].load(Relaxed), DIFFERED_ALL.load(Relaxed))
}

/// Tests: copies that kept the old path because a side is shown at a second address.
#[cfg(test)]
pub(crate) fn kept_two() -> u64 {
    COUNTS[R_TWO].load(Relaxed)
}


/// Where a GPU copy reads.
enum From {
    /// The source's aliased copy (title memory itself).
    Aliased(Arc<Shadow>),
    /// Upload memory holding the source as it was at the copy (mapped).
    Staged(ID3D12Resource, usize),
}

struct Pending {
    dst: usize,
    src: usize,
    len: usize,
    /// The destination's aliased copy.
    into: Arc<Shadow>,
    from: From,
    /// `=verify`: a readback buffer the copy goes to instead (mapped), and
    /// the bytes the CPU path copied.
    check: Option<(ID3D12Resource, usize, Vec<u8>)>,
}

/// A submission's GPU copies (in its `Batch`), from its steps to its landing.
#[derive(Default)]
pub(crate) struct Copies {
    pending: Vec<Pending>,
    /// The wait of a copy-order split's later part (`Why::Split`) is owed:
    /// made before its first title copy made on the CPU.
    split: bool,
    /// The recorded list, alive until the landing.
    list: Option<(ID3D12GraphicsCommandList, ID3D12CommandAllocator)>,
}

impl Copies {









    /// At the landing: the trackers told of what the copies wrote (what the
    /// CPU copy's write did); `=verify`: the GPU copy's bytes against the
    /// CPU path's.
    pub(crate) fn landed(&mut self) {
        for p in std::mem::take(&mut self.pending) {
            match &p.check {
                None => {
                    crate::watch::notify_written(p.dst, p.len);
                }
                Some((_, mapped, kept)) => {
                    COUNTS[V_CHECKED].fetch_add(1, Relaxed);
                    // SAFETY: the readback buffer's mapping; the GPU has run.
                    let got = unsafe { std::slice::from_raw_parts(*mapped as *const u8, kept.len()) };
                    let differed = got.iter().zip(kept).filter(|(a, b)| a != b).count() as u64;
                    if differed > 0 {
                        COUNTS[V_DIFFERED].fetch_add(differed, Relaxed);
                        if DIFFERED_ALL.fetch_add(differed, Relaxed) == 0 {
                            tracing::warn!(
                                dst = %format!("{:#x}", p.dst),
                                src = %format!("{:#x}", p.src),
                                bytes = p.len,
                                differed,
                                "HAYT_RELAY_GPU_COPIES=verify: a GPU copy would have left other bytes than the CPU copy"
                            );
                        }
                    }
                }
            }
        }
        self.list = None;
    }
}

