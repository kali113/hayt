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
#[cfg(test)]
use std::sync::atomic::AtomicU64;
#[cfg(test)]
use std::sync::atomic::Ordering::Relaxed;






/// Tests: 1 off, 2 on, 3 verify (0: the environment).
#[cfg(test)]
pub(crate) static FORCED: AtomicU64 = AtomicU64::new(0);










