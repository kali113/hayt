//! mac: the clamps of a run of indirect dispatches as one dispatch of ours
//! in the title's own host list (`HAYT_DISPATCH_BATCH=1`, off by
//! default). It runs this line's batch program
//! (`super::BATCH_SOURCE`), whose results the tests of
//! `crate::batch` and `crate::indirect` compare with the clamp alone.
//!
//! Without it every indirect dispatch has a clamp of ours just before it:
//! a barrier for the title's argument writes, a one-group dispatch, a
//! barrier and a transition, and after the title's dispatch a transition
//! back (`super::bound`, `super::done`). About 970 a frame at the prison
//! cell, in runs of about nine between the title's barriers. Each barrier
//! waits for the GPU to drain, so the title's dispatches of a run, which
//! have no barrier between them, run one after the other with our clamp
//! between. The frame replay measured them at 9.7 to 10.9 ms of 139 ms of
//! GPU work at the cell (`--skip-clamps`, `notes/gpu-floor-replay.md`).
//!
//! With it, the first indirect dispatch of a run records the batch: its
//! barrier, one dispatch of the batch program over a table in upload
//! memory, and a transition of the clamped records to indirect argument.
//! The later dispatches of the run only add their entry to that table
//! while the list is still being recorded (the GPU reads it when the list
//! runs) and read their clamped record from their own slot: nothing of ours
//! comes between them. The same cut as `HAYT_DISPATCH_CLAMPS`
//! (`crate::list`), without cutting the title list: a run ends at the
//! title's next barrier, pipeline sync, copy, clear or immediate write, or
//! at a clamp recorded in the list itself ([`HostList::orders`]). By
//! D3D12's rules what a dispatch writes is read as arguments only after a
//! barrier, so the records of a run's dispatches hold at its first one what
//! they hold at each.
//!
//! What is batched: indirect dispatches of one record and no count buffer
//! whose records lie in one of the four buffers the batch reads (the run's
//! first one's and those of the list's latest batches). Others are clamped
//! alone as before, and end the run. The budget is charged in the order of
//! the dispatches, as the clamps alone charge it: the batch walks its table
//! in order, and nothing else charges the budget during a run (a clamp in
//! the list ends it, a hoisted one runs before this list).
//!
//! Picture: the same records reach the same dispatches (the batch program
//! is the clamp's walk, entry by entry); only our barriers between the
//! title's dispatches go. Check with the frame line: "clamps of indirect
//! dispatches ... N batched" and this module's own line.


use windows::Win32::Graphics::Direct3D12::*;

use crate::batch::SOURCES;
use crate::host::{HostList,  transition};



/// A host list's batches since its reset ([`HostList`]`::dispatch_batch`).
#[derive(Default)]
pub(crate) struct Batches {
    /// Buffers of clamped records, kept across resets; the first `used`
    /// are in use since the reset, `at` bytes of the last of them.
    buffers: Vec<ID3D12Resource>,
    used: usize,
    at: u64,
    /// Where the records of the list's latest batches lay (buffer starts,
    /// latest first): bound in a new batch beside its first record's, so
    /// that a run reading several buffers stays one batch. The list keeps
    /// them alive (their copies are refreshed in it).
    recent: Vec<u64>,
    open: Option<Open>,
}

/// The batch a run's dispatches join.
struct Open {
    /// The table's CPU pointer (upload memory of the list's).
    table: usize,
    filled: u64,
    sources: [u64; SOURCES],
    buffer: ID3D12Resource,
    /// The byte offset of its first slot in `buffer`.
    first: u64,
    /// The list's [`HostList::orders`] when it was recorded.
    orders: u64,
}

// SAFETY: D3D12 objects are free-threaded; the table is the list's upload
// memory, written by the one thread recording the list.
unsafe impl Send for Batches {}






/// Where `list` closes: no run goes on, and its buffers of clamped records
/// go back to common.
pub(crate) fn close(list: &HostList) {
    let mut b = list.dispatch_batch.lock().unwrap_or_else(|e| e.into_inner());
    b.open = None;
    if b.used == 0 {
        return;
    }
    let barriers: Vec<_> = b.buffers[..b.used]
        .iter()
        .map(|buffer| transition(buffer, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON))
        .collect();
    // SAFETY: an open list and live buffers, each left in indirect
    // argument by its last batch.
    unsafe { list.list.ResourceBarrier(&barriers) };
    // Moved back: a later close (none is expected) records nothing.
    b.used = 0;
    b.at = 0;
}

/// Where `list` is reset: nothing of its batches is in use.
pub(crate) fn reset(list: &HostList) {
    let mut b = list.dispatch_batch.lock().unwrap_or_else(|e| e.into_inner());
    (b.used, b.at, b.open) = (0, 0, None);
    b.recent.clear();
}


