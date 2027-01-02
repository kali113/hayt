//! mac: the title's queues on Metal (`HAYT_GPU=metal`).
//!
//! What the title submits is held per queue in order, behind the memory
//! values its segments wait for (`crate::hold`, as on the D3D12 path).
//! What may run is submitted to the one Metal queue at once, a command
//! buffer per segment, with no CPU wait: the title's work runs while it
//! records the next. Each submission owes, once the GPU has run it, its
//! segments' bottom-of-pipe writes and query values, and the fence Signals
//! queued behind it; a thread of ours waits for each serial in turn and pays
//! what it owes, then runs what that let run ([`completion`]). Every
//! submission goes to the same Metal queue, so a serial is run after every
//! smaller one: a Signal behind anything submitted is owed at the last
//! serial submitted.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::hold::{Held, Item, World};
use crate::list::metal::Segment;
use crate::metal_completion::{CompletionState, publish_or_abort};
use crate::object::This;
use crate::queue::Written;
use crate::queue_overlap::{Lane, live};

pub(crate) mod packets;
use packets::Packet;

/// Opt-in `HAYT_CPU_WRITE_DRAIN=1` (off by default): track and drain/cancel
/// overlapping pending and held Metal CPU completion writes before unmap/remap.
pub(crate) fn cpu_write_drain_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("HAYT_CPU_WRITE_DRAIN");
        if on {
            tracing::info!("HAYT_CPU_WRITE_DRAIN=1: draining/cancelling overlapping Metal CPU completion writes before unmap/remap");
        }
        on
    })
}

/// Outcome of draining CPU-side completion writes targeting an unmapped/remapped VA range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DrainOutcome {
    /// All overlapping pending and held CPU completion writes finished before returning.
    Drained,
    /// A wait deadline elapsed; overlapping pre-existing pending/held CPU writes were
    /// cancelled and deregistered so a late completion cannot touch a remapped VA.
    TimedOutCancelled,
}

/// Per-segment cancellation guard preventing a late completion (`pay()`) from
/// writing into a virtual address range after an unmap timed out and cancelled it.
///
/// Lock order: `CpuWriteCancel::ranges` is a leaf lock acquired below
/// `STATE`, `BUILDING`, and `PENDING` (and outside `HELD_CPU_WRITES` and
/// `COMPLETION`). Inside `pay()`, `run_if_live` holds `ranges` across the
/// individual title-memory write so `cancel()` cannot return while a cancelled
/// write is still mid-flight on another thread.
#[derive(Default)]
pub(crate) struct CpuWriteCancel {
    ranges: Mutex<Vec<(usize, usize)>>,
}

impl CpuWriteCancel {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn cancel(&self, intervals: &[(usize, usize)]) {
        if intervals.is_empty() {
            return;
        }
        let mut guard = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
        for &(s, e) in intervals {
            if e > s {
                guard.push((s, e));
            }
        }
    }

    pub(crate) fn is_cancelled(&self, start: usize, end: usize) -> bool {
        if end <= start {
            return false;
        }
        let guard = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
        guard.iter().any(|&(s, e)| start < e && s < end)
    }

    pub(crate) fn subtract_from(&self, ranges: &mut Vec<(usize, usize)>) {
        if ranges.is_empty() {
            return;
        }
        let guard = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.is_empty() {
            subtract_intervals(ranges, &guard);
        }
    }

    pub(crate) fn run_if_live<F: FnOnce()>(&self, start: usize, end: usize, write: F) -> bool {
        if end <= start {
            return false;
        }
        let guard = self.ranges.lock().unwrap_or_else(|e| e.into_inner());
        if guard.iter().any(|&(s, e)| start < e && s < end) {
            return false;
        }
        write();
        true
    }
}

fn subtract_intervals(ranges: &mut Vec<(usize, usize)>, cancelled: &[(usize, usize)]) {
    if ranges.is_empty() || cancelled.is_empty() {
        return;
    }
    let mut current = std::mem::take(ranges);
    let mut next = Vec::with_capacity(current.len());
    for &(cs, ce) in cancelled {
        if ce <= cs {
            continue;
        }
        next.clear();
        for (r0, r1) in current.drain(..) {
            if r1 <= cs || ce <= r0 {
                next.push((r0, r1));
            } else {
                if r0 < cs {
                    next.push((r0, cs));
                }
                if ce < r1 {
                    next.push((ce, r1));
                }
            }
        }
        std::mem::swap(&mut current, &mut next);
        if current.is_empty() {
            break;
        }
    }
    *ranges = current;
}

#[derive(Clone)]
struct OwedWrite {
    address: u64,
    what: Written,
    bytes: usize,
    cancel: Option<Arc<CpuWriteCancel>>,
}

impl OwedWrite {
    fn is_cancelled(&self) -> bool {
        let start = self.address as usize;
        let end = start.saturating_add(self.bytes);
        self.cancel.as_ref().is_some_and(|c| c.is_cancelled(start, end))
    }
}

/// Wrapper for segments held in `State::held` so their CPU-side completion
/// write ranges are tracked in [`HELD_CPU_WRITES`] until handed off to
/// [`PENDING`] (or dropped).
struct HeldSegment {
    segment: Arc<Segment>,
    /// Its number for `crate::queue_overlap` (measuring only).
    node: u32,
    held_cpu_id: u64,
    cpu_cancel: Option<Arc<CpuWriteCancel>>,
}

impl HeldSegment {
    fn new(queue: usize, lane: Lane, segment: Arc<Segment>) -> Self {
        let node = live::submitted(queue, lane, &segment);
        if !cpu_write_drain_on() {
            return Self { segment, node, held_cpu_id: 0, cpu_cancel: None };
        }
        let mut ranges = Vec::new();
        segment.cpu_write_ranges(&mut ranges);
        if ranges.is_empty() {
            Self { segment, node, held_cpu_id: 0, cpu_cancel: None }
        } else {
            let cancel = Arc::new(CpuWriteCancel::new());
            let held_cpu_id = record_held_cpu_writes(ranges, Arc::clone(&cancel));
            Self { segment, node, held_cpu_id, cpu_cancel: Some(cancel) }
        }
    }

    fn take_held_cpu_id(&mut self) -> u64 {
        std::mem::replace(&mut self.held_cpu_id, 0)
    }
}

impl Drop for HeldSegment {
    fn drop(&mut self) {
        if self.held_cpu_id != 0 {
            finish_held_cpu_writes(&[self.held_cpu_id]);
            self.held_cpu_id = 0;
        }
    }
}

/// What a serial owes once the GPU has run it.
#[derive(Default)]
struct Owed {
    serial: u64,
    /// Highest submission token covered by this `Owed` batch.
    max_seq: u64,
    writes: Vec<OwedWrite>,
    signals: Vec<(usize, u64)>,
    /// IDs in [`PENDING`] cleared once `pay` has written `writes` and `signals`.
    pending_ids: Vec<u64>,
    /// The segments, kept until then (their streams' argument bytes and
    /// textures), paired with each segment's cancellation guard.
    segments: Vec<(Arc<Segment>, Option<Arc<CpuWriteCancel>>)>,
    /// Wraps resolved anew at submission time, pinned until the GPU finishes.
    pins: super::memory::Pins,
    /// Staging memory of texture uploads.
    staging: Vec<super::texture::Staging>,
    /// How often what it brings to the card was brought again already ([`super::once`]).
    tries: u32,
}

/// Per-segment CPU completion write ranges paired with that segment's
/// cancellation guard inside [`PendingEntry`].
struct PendingCpuWrite {
    ranges: Vec<(usize, usize)>,
    cancel: Arc<CpuWriteCancel>,
}

/// Bottom-of-pipe writes and fence signals already submitted to Metal's single
/// FIFO command queue but not yet paid to CPU memory / `crate::fence`.
/// Visible to `pump()`'s GPU-to-GPU dependency checks and to `memory::unwrap*`
/// so unmapping/remapping a VA drains or cancels any pending CPU write first.
struct PendingEntry {
    id: u64,
    seq: u64,
    writes: Vec<OwedWrite>,
    cpu_writes: Vec<PendingCpuWrite>,
    signals: Vec<(usize, u64)>,
}

static NEXT_PENDING_ID: AtomicU64 = AtomicU64::new(1);
static PENDING_CPU_WRITE_ENTRIES: AtomicUsize = AtomicUsize::new(0);
static PENDING: Mutex<VecDeque<PendingEntry>> = Mutex::new(VecDeque::new());

struct HeldCpuWrite {
    id: u64,
    cpu_ranges: Vec<(usize, usize)>,
    cancel: Arc<CpuWriteCancel>,
}

static NEXT_HELD_CPU_ID: AtomicU64 = AtomicU64::new(1);
static HELD_CPU_WRITE_ENTRIES: AtomicUsize = AtomicUsize::new(0);
static HELD_CPU_WRITES: Mutex<Vec<HeldCpuWrite>> = Mutex::new(Vec::new());

fn record_held_cpu_writes(cpu_ranges: Vec<(usize, usize)>, cancel: Arc<CpuWriteCancel>) -> u64 {
    if cpu_ranges.is_empty() {
        return 0;
    }
    let id = NEXT_HELD_CPU_ID.fetch_add(1, Ordering::Relaxed);
    let mut h = HELD_CPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    h.push(HeldCpuWrite { id, cpu_ranges, cancel });
    HELD_CPU_WRITE_ENTRIES.fetch_add(1, Ordering::Release);
    id
}

fn finish_held_cpu_writes(ids: &[u64]) {
    if ids.is_empty() || HELD_CPU_WRITE_ENTRIES.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut h = HELD_CPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let before = h.len();
    h.retain(|e| !ids.contains(&e.id));
    let removed = before - h.len();
    if removed != 0 {
        HELD_CPU_WRITE_ENTRIES.fetch_sub(removed, Ordering::Release);
    }
}

pub(crate) fn has_held_cpu_write_overlap(intervals: &[(usize, usize)]) -> bool {
    if intervals.is_empty() || HELD_CPU_WRITE_ENTRIES.load(Ordering::Acquire) == 0 {
        return false;
    }
    let h = HELD_CPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    h.iter().any(|entry| {
        entry.cpu_ranges.iter().any(|&(r0, r1)| intervals.iter().any(|&(s, e)| r0 < e && s < r1))
    })
}

fn has_pending_or_held_cpu_writes() -> bool {
    PENDING_CPU_WRITE_ENTRIES.load(Ordering::Acquire) != 0
        || HELD_CPU_WRITE_ENTRIES.load(Ordering::Acquire) != 0
}

/// Cancels and deregisters all pre-existing held and pending CPU completion
/// writes overlapping `intervals`.
pub(crate) fn cancel_overlapping_cpu_writes(intervals: &[(usize, usize)]) {
    if intervals.is_empty() || !has_pending_or_held_cpu_writes() {
        return;
    }
    let mut to_cancel: Vec<Arc<CpuWriteCancel>> = Vec::new();
    let mut push_unique = |c: &Arc<CpuWriteCancel>| {
        if !to_cancel.iter().any(|existing| Arc::ptr_eq(existing, c)) {
            to_cancel.push(Arc::clone(c));
        }
    };
    if HELD_CPU_WRITE_ENTRIES.load(Ordering::Acquire) != 0 {
        let h = HELD_CPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
        for entry in h.iter() {
            if entry.cpu_ranges.iter().any(|&(r0, r1)| intervals.iter().any(|&(s, e)| r0 < e && s < r1)) {
                push_unique(&entry.cancel);
            }
        }
    }
    if PENDING_CPU_WRITE_ENTRIES.load(Ordering::Acquire) != 0 {
        let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        for entry in p.iter() {
            for cw in &entry.cpu_writes {
                if cw.ranges.iter().any(|&(r0, r1)| intervals.iter().any(|&(s, e)| r0 < e && s < r1)) {
                    push_unique(&cw.cancel);
                }
            }
        }
    }
    if to_cancel.is_empty() {
        return;
    }
    for c in &to_cancel {
        c.cancel(intervals);
    }
    if HELD_CPU_WRITE_ENTRIES.load(Ordering::Acquire) != 0 {
        let mut h = HELD_CPU_WRITES.lock().unwrap_or_else(|e| e.into_inner());
        let before = h.len();
        h.retain_mut(|entry| {
            if to_cancel.iter().any(|tc| Arc::ptr_eq(&entry.cancel, tc)) {
                subtract_intervals(&mut entry.cpu_ranges, intervals);
                !entry.cpu_ranges.is_empty()
            } else {
                true
            }
        });
        let removed = before - h.len();
        if removed != 0 {
            HELD_CPU_WRITE_ENTRIES.fetch_sub(removed, Ordering::Release);
        }
    }
    if PENDING_CPU_WRITE_ENTRIES.load(Ordering::Acquire) != 0 {
        let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let mut cleared_cpu = 0usize;
        for entry in p.iter_mut() {
            if entry.cpu_writes.is_empty() {
                continue;
            }
            entry.cpu_writes.retain_mut(|cw| {
                if to_cancel.iter().any(|tc| Arc::ptr_eq(&cw.cancel, tc)) {
                    subtract_intervals(&mut cw.ranges, intervals);
                    !cw.ranges.is_empty()
                } else {
                    true
                }
            });
            if entry.cpu_writes.is_empty() {
                cleared_cpu += 1;
            }
        }
        if cleared_cpu != 0 {
            PENDING_CPU_WRITE_ENTRIES.fetch_sub(cleared_cpu, Ordering::Release);
        }
    }
}

/// Drains held segments whose CPU-side completion writes overlap `intervals`.
/// Must be called ONLY after releasing `BUILDING` / `WRAPS` locks. Bounded to
/// 200 ms so a segment waiting on a CPU store from the calling thread cannot
/// self-deadlock; on timeout, cancels and deregisters overlapping stale writes.
pub(crate) fn drain_held_cpu_writes(intervals: &[(usize, usize)]) -> DrainOutcome {
    drain_held_cpu_writes_with_timeout(intervals, Duration::from_millis(200))
}

pub(crate) fn drain_held_cpu_writes_with_timeout(
    intervals: &[(usize, usize)],
    timeout: Duration,
) -> DrainOutcome {
    if intervals.is_empty() {
        return DrainOutcome::Drained;
    }
    let deadline = Instant::now() + timeout;
    loop {
        // A held write can become pending before it has a submission token.
        // Waiting for a serial here can start another two-second pay wait or
        // block on an unrelated submission. Poll the ranges instead. pump()
        // registers pending writes before retiring their held entries.
        complete();
        if HELD_CPU_WRITE_ENTRIES.load(Ordering::Acquire) != 0 {
            run_ready_if_free();
        }
        if !has_held_cpu_write_overlap(intervals) && pending_cpu_write_token(intervals).is_none() {
            return DrainOutcome::Drained;
        }
        let now = Instant::now();
        if now >= deadline {
            cancel_overlapping_cpu_writes(intervals);
            static WARNED: AtomicU64 = AtomicU64::new(0);
            if WARNED.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    ?intervals,
                    "metal: held CPU write still waiting after timeout during unmap; cancelled stale writes"
                );
            }
            return DrainOutcome::TimedOutCancelled;
        }
        let sleep_for = deadline.saturating_duration_since(now).min(Duration::from_millis(1));
        if !sleep_for.is_zero() {
            std::thread::sleep(sleep_for);
        }
    }
}

fn record_pending(
    writes: Vec<OwedWrite>,
    cpu_writes: Vec<PendingCpuWrite>,
    signals: Vec<(usize, u64)>,
    seq: u64,
) -> u64 {
    let id = NEXT_PENDING_ID.fetch_add(1, Ordering::Relaxed);
    let has_cpu = !cpu_writes.is_empty();
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    p.push_back(PendingEntry { id, seq, writes, cpu_writes, signals });
    if has_cpu {
        PENDING_CPU_WRITE_ENTRIES.fetch_add(1, Ordering::Release);
    }
    id
}

fn set_pending_seq(ids: &[u64], seq: u64) {
    if ids.is_empty() || seq == 0 {
        return;
    }
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    for entry in p.iter_mut() {
        if ids.contains(&entry.id) {
            entry.seq = seq;
        }
    }
}

fn finish_pending(ids: &[u64]) {
    if ids.is_empty() {
        return;
    }
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    let mut removed_cpu = 0usize;
    p.retain(|e| {
        if ids.contains(&e.id) {
            if !e.cpu_writes.is_empty() {
                removed_cpu += 1;
            }
            false
        } else {
            true
        }
    });
    if removed_cpu != 0 {
        PENDING_CPU_WRITE_ENTRIES.fetch_sub(removed_cpu, Ordering::Release);
    }
}

pub(crate) fn pending_cpu_write_token(intervals: &[(usize, usize)]) -> Option<u64> {
    if intervals.is_empty() || PENDING_CPU_WRITE_ENTRIES.load(Ordering::Acquire) == 0 {
        return None;
    }
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    let mut max_seq = 0u64;
    for entry in p.iter() {
        if entry.cpu_writes.is_empty() {
            continue;
        }
        let overlaps = entry.cpu_writes.iter().any(|cw| {
            cw.ranges.iter().any(|&(r0, r1)| intervals.iter().any(|&(s, e)| r0 < e && s < r1))
        });
        if overlaps {
            if entry.seq == u64::MAX {
                return Some(ENQUEUED_SEQ.load(Ordering::Acquire).max(1));
            }
            max_seq = max_seq.max(entry.seq);
        }
    }
    (max_seq != 0).then_some(max_seq)
}

fn pending_leaves_check(wait: &crate::hold::ValueWait) -> Option<Option<bool>> {
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    for e in p.iter().rev() {
        if let Some(w) = e
            .writes
            .iter()
            .rev()
            .find(|w| !w.is_cancelled() && wait.reads(w.address, w.bytes as u64))
        {
            return Some(match w.what {
                Written::Value(v) if w.address == wait.address && w.bytes >= usize::from(wait.bytes) => {
                    wait.holds_for(v)
                }
                _ => None,
            });
        }
    }
    None
}

fn pending_fence_value(f: usize) -> u64 {
    let mut v = crate::fence::value(f as This);
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    for e in p.iter() {
        for &(pf, pv) in &e.signals {
            if pf == f && pv > v {
                v = pv;
            }
        }
    }
    v
}

struct State {
    held: Held<HeldSegment>,
}

/// Jobs handed from `execute` / `pump` / `upload_viewed` / `signal` to the
/// dedicated Metal submit worker in strict FIFO submission order.
enum SubmitJob {
    Batch {
        seq: u64,
        words: Packet,
        keep_bytes: Vec<Vec<u128>>,
        owed: Owed,
        /// When it joined the queue, in ns from [`EPOCH`]; 0: not noted.
        enq_ns: u64,
    },
    Uploads {
        seq: u64,
        stream: super::Stream,
        staging: Vec<super::texture::Staging>,
        coalesce_hint: bool,
        enq_ns: u64,
    },
    Signal {
        fence: usize,
        value: u64,
        pending_id: u64,
    },
    Present {
        frame: u64,
        size: Option<(u32, u32)>,
        texture: Option<Arc<super::texture::MetalTexture>>,
        pq: bool,
        overlay: Option<Arc<super::texture::MetalTexture>>,
    },
    Sync(Arc<(Mutex<bool>, Condvar)>),
}

impl SubmitJob {
    fn enq_ns(&self) -> u64 {
        match self {
            SubmitJob::Batch { enq_ns, .. } | SubmitJob::Uploads { enq_ns, .. } => *enq_ns,
            _ => 0,
        }
    }
}

/// Lock-free submission token tracking so deferred unmaps (`memory::unwrap_deferred`)
/// capture an exact FIFO ordering token without stalling on `flush_submits()`.
static ENQUEUED_SEQ: AtomicU64 = AtomicU64::new(0);
static COMMITTED_SEQ: AtomicU64 = AtomicU64::new(0);
static FINISHED_SEQ: AtomicU64 = AtomicU64::new(0);
static PAID_SEQ: AtomicU64 = AtomicU64::new(0);
static PAID_NOTIFY: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());
static COMMITTED_MAP: Mutex<VecDeque<(u64, u64)>> = Mutex::new(VecDeque::new());

fn advance_paid_seq(seq: u64) {
    if seq == 0 {
        return;
    }
    let prev = PAID_SEQ.fetch_max(seq, Ordering::Release);
    if seq > prev {
        let _g = PAID_NOTIFY.0.lock().unwrap_or_else(|e| e.into_inner());
        PAID_NOTIFY.1.notify_all();
    }
}

/// Whether all GPU work AND CPU completion writes (`pay()`) covered by `token`
/// have finished.
pub(crate) fn token_paid(token: u64) -> bool {
    token == 0 || PAID_SEQ.load(Ordering::Acquire) >= token
}

/// Waits until `pay()` has finished for all submissions up to `token`, bounded
/// to 2 s so a wedged completion thread cannot stall an unmap indefinitely.
pub(crate) fn wait_paid(token: u64) -> bool {
    wait_paid_with_timeout(token, Duration::from_secs(2))
}

fn wait_paid_with_timeout(token: u64, timeout: Duration) -> bool {
    if token_paid(token) {
        return true;
    }
    let deadline = Instant::now() + timeout;
    loop {
        complete();
        if token_paid(token) {
            return true;
        }
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        let wait_for = deadline.saturating_duration_since(now).min(Duration::from_millis(2));
        let g = PAID_NOTIFY.0.lock().unwrap_or_else(|e| e.into_inner());
        if token_paid(token) {
            return true;
        }
        let _ = PAID_NOTIFY.1.wait_timeout(g, wait_for);
    }
}

fn record_committed_token(seq: u64, serial: u64) {
    if seq == 0 {
        return;
    }
    COMMITTED_MAP.lock().unwrap_or_else(|e| e.into_inner()).push_back((seq, serial));
    COMMITTED_SEQ.fetch_max(seq, Ordering::Release);
}

/// Advances [`FINISHED_SEQ`] for all committed submission tokens whose Metal
/// command buffer serial has completed on the GPU.
pub(crate) fn advance_finished_tokens() {
    let Some(m) = super::metal() else { return };
    let done = m.completed();
    let mut advanced = 0u64;
    {
        let mut map = COMMITTED_MAP.lock().unwrap_or_else(|e| e.into_inner());
        while map.front().is_some_and(|&(_, serial)| serial <= done) {
            if let Some((seq, _)) = map.pop_front() {
                advanced = advanced.max(seq);
            }
        }
    }
    if advanced != 0 {
        FINISHED_SEQ.fetch_max(advanced, Ordering::Release);
    }
}

/// Monotonic token covering every GPU submission enqueued so far (zero locks/stalls).
pub(crate) fn pending_token() -> u64 {
    ENQUEUED_SEQ.load(Ordering::Acquire)
}

/// Whether all GPU work covered by `token` has completed on the GPU.
pub(crate) fn token_finished(token: u64) -> bool {
    if token == 0 || FINISHED_SEQ.load(Ordering::Acquire) >= token {
        return true;
    }
    advance_finished_tokens();
    FINISHED_SEQ.load(Ordering::Acquire) >= token
}

/// Resolves `token` to the Metal command-buffer serial that must complete before
/// all work up to `token` is done, flushing the submit queue only if `token` has
/// not yet been committed. Returns `None` if already finished.
pub(crate) fn serial_for_token(token: u64) -> Option<u64> {
    if token_finished(token) {
        return None;
    }
    if COMMITTED_SEQ.load(Ordering::Acquire) < token {
        flush_submits();
    }
    if token_finished(token) {
        return None;
    }
    let map = COMMITTED_MAP.lock().unwrap_or_else(|e| e.into_inner());
    map.iter().find(|&&(seq, _)| seq >= token).map(|&(_, serial)| serial)
}

static STATE: Mutex<State> = Mutex::new(State { held: Held::new() });
static SUBMIT: Mutex<VecDeque<SubmitJob>> = Mutex::new(VecDeque::new());
static SUBMIT_CV: Condvar = Condvar::new();
static PENDING_PRESENTS: Mutex<u64> = Mutex::new(0);
static PRESENT_CV: Condvar = Condvar::new();
static COMPLETION: Mutex<CompletionState<Owed>> = Mutex::new(CompletionState::new());
/// Wakes the completion thread when something is owed, or work stays held.
static OWING: Condvar = Condvar::new();
static STREAM_ERRORS: AtomicU64 = AtomicU64::new(0);

/// While work stays held, the completion thread tests it again this often: a
/// title's CPU store may let it go with no call of ours (titles wait for the GPU
/// by reading a fence's memory), as the D3D12 path's 2 ms timer does.
const HELD_POLL: Duration = Duration::from_millis(1);
const IDLE_POLL: Duration = Duration::from_millis(50);
static HOLDING: AtomicBool = AtomicBool::new(false);
/// Pieces of held work the completion thread's 1 ms test has run.
static POLL_RUNS: AtomicU64 = AtomicU64::new(0);

/// `HAYT_METAL_HELD_POLL=1`: while work is held behind a wait, the completion thread
/// tests it every millisecond instead of every 50, and a fence's CPU Signal and a read of its completed value run
/// held work that is ready (`crate::queue::pump_held`). Off unless set.
pub(crate) fn held_poll() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("HAYT_METAL_HELD_POLL"))
}

/// Pieces run by the 1 ms test since the last call (`HAYT_METAL_HELD_POLL`).
pub(crate) fn take_poll_runs() -> u64 {
    POLL_RUNS.swap(0, Ordering::Relaxed)
}

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn try_state() -> Option<std::sync::MutexGuard<'static, State>> {
    match STATE.try_lock() {
        Ok(s) => Some(s),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// At a present of frame `frame` (called on `hayt metal submit` or after
/// `flush_submits`, so all prior submissions are already committed): reaps
/// finished deferred frees.
fn note_present_on_submit(frame: u64) {
    if super::metal().is_none() {
        return;
    }
    let last = COMPLETION.lock().unwrap_or_else(|e| e.into_inner()).last;
    let timed = stats_timing_on();
    let t = (timed || super::hitch_enabled()).then(std::time::Instant::now);
    super::memory::reap(frame, last);
    if let Some(t) = t {
        let ns = t.elapsed().as_nanos() as u64;
        REAP_ALL_NS.fetch_add(ns, Ordering::Relaxed);
        if timed {
            REAP_NS.fetch_add(ns, Ordering::Relaxed);
        }
    }
}

/// Enqueues a present onto the async Metal submit worker so `PresentX` never
/// stalls the title's render thread waiting for command-buffer encoding or
/// drawable acquisition; runs synchronously only when attaching or refitting
/// the window layer (`macdrv->on_main_thread`). `HAYT_METAL_PRESENT_DEPTH`
/// presents may be in flight at once (1 unless set). `pq`: `texture` is the
/// title's HDR10 plane (`HAYT_HDR`).
pub(crate) fn present(
    frame: u64,
    size: Option<(u32, u32)>,
    texture: Option<Arc<super::texture::MetalTexture>>,
    pq: bool,
    overlay: Option<Arc<super::texture::MetalTexture>>,
) {
    // mac: the auto-exposure's step (`HAYT_EXPOSURE_REALTIME`).
    crate::exposure_rate::presented();
    // `HAYT_WIRE_OVERLAY`: coverage no upscale used this frame goes, unless work held behind a wait may
    // still bring its upscale.
    if super::wire_overlay::on()
        && let Some(s) = try_state()
        && s.held.is_empty()
    {
        super::wire_overlay::presented();
    }
    let Some(m) = super::metal() else {
        return;
    };
    if !m.has_layer() || frame.is_multiple_of(super::REFIT) {
        flush_submits();
        note_present_on_submit(frame);
        capture_photo_if_pending(m, texture.as_deref(), pq);
        let tex_h = texture.as_ref().map_or(0, |t| t.handle);
        let ov_h = overlay.as_ref().map_or(0, |t| t.handle);
        let t0 = std::time::Instant::now();
        m.present(frame, size, tex_h, pq, ov_h);
        crate::advisor::record_frame(frame, t0.elapsed().as_secs_f64() * 1000.0);
        return;
    }
    {
        let depth = present_depth();
        let mut pending = PENDING_PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
        let timed = stats_timing_on();
        let wait_start = (*pending >= depth && (timed || super::hitch_enabled())).then(std::time::Instant::now);
        while *pending >= depth {
            pending = PRESENT_CV.wait(pending).unwrap_or_else(|e| e.into_inner());
        }
        if let Some(t) = wait_start {
            let ns = t.elapsed().as_nanos() as u64;
            PRESENT_WAIT_ALL_NS.fetch_add(ns, Ordering::Relaxed);
            if timed {
                PRESENT_WAIT_NS.fetch_add(ns, Ordering::Relaxed);
            }
        }
        *pending += 1;
    }
    enqueue_submit(SubmitJob::Present { frame, size, texture, pq, overlay });
}

/// One-shot full-resolution texture readback for photo mode PNG export. `pq`:
/// the texture is the title's HDR10 plane, mapped back to SDR at the paper white.
fn capture_photo_if_pending(m: &super::Metal, texture: Option<&super::texture::MetalTexture>, pq: bool) {
    let Some(sender) = crate::photo::claim_pending() else {
        return;
    };
    let Some(tex) = texture else {
        return;
    };
    let Some(format) = crate::photo::PhotoFormat::from_dxgi(tex.console_format) else {
        tracing::warn!(format = tex.console_format, "photo: unsupported Metal texture format");
        return;
    };
    let (w, h) = (tex.width, tex.height);
    if w == 0 || h == 0 {
        return;
    }
    let bytes_per_row = (w as usize * format.pixel_bytes()).next_multiple_of(256);
    let total = bytes_per_row.saturating_mul(h as usize);
    let aligned_len = total.next_multiple_of(16384);
    let Ok(layout) = std::alloc::Layout::from_size_align(aligned_len, 16384) else {
        return;
    };
    // SAFETY: non-zero page-aligned layout, freed before returning.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        return;
    }
    if let Some(wrapped) = m.wrap(ptr, aligned_len) {
        let mut stream = super::stream::Stream::default();
        stream.download(
            tex.handle,
            0,
            0,
            [0, 0, 0],
            [w, h, 1],
            wrapped.handle,
            0,
            bytes_per_row as u64,
            total as u64,
        );
        if let Ok(serial) = m.submit(&mut stream) {
            let _ = m.wait(serial, Duration::from_secs(2));
            // SAFETY: GPU finished writing `total` bytes into the wrapped buffer.
            let data = unsafe { std::slice::from_raw_parts(ptr, total).to_vec() };
            let _ = sender.send(crate::photo::PhotoFrame {
                width: w,
                height: h,
                pitch: bytes_per_row,
                format,
                hdr_paper_white: if pq { crate::hdr::paper_white() } else { None },
                data,
            });
        }
        m.release(wrapped.handle);
    }
    // SAFETY: `ptr` was allocated with `layout` and the Metal buffer was released above.
    unsafe { std::alloc::dealloc(ptr, layout) };
}

/// Presents the title may have in flight at once (`HAYT_METAL_PRESENT_DEPTH`,
/// 1 unless set, capped at 3). At 1 the render thread waits for the previous
/// present before it records the next frame, so its encode cannot overlap the
/// GPU; at 2 the submit worker encodes frame n+1 while the GPU runs frame n.
fn present_depth() -> u64 {
    static DEPTH: OnceLock<u64> = OnceLock::new();
    *DEPTH.get_or_init(|| {
        let depth = std::env::var("HAYT_METAL_PRESENT_DEPTH")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1)
            .clamp(1, 3);
        if depth != 1 {
            tracing::info!(depth, "HAYT_METAL_PRESENT_DEPTH: presents in flight");
        }
        depth
    })
}

/// Diagnostic (`HAYT_METAL_SYNC=1`, off by default): each submission
/// waits until the GPU ran it, so the GPU never lags the title.
fn sync() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("HAYT_METAL_SYNC"))
}

/// A memory value the title's waits read.
fn read(address: u64, bytes: u8) -> Option<u64> {
    let mut b = [0u8; 8];
    crate::host::read_into(address as *const u8, &mut b[..usize::from(bytes)]).then(|| u64::from_le_bytes(b))
}

static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();

/// Nanoseconds since the first use of this queue worker.
fn diag_now_ns() -> u64 {
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
}

/// For how long a job that joined the queue at `joined` has stood in it, in ns; 0 where nobody noted that.
fn stood(joined: u64) -> u64 {
    if joined == 0 { 0 } else { diag_now_ns().saturating_sub(joined) }
}

fn enqueue_submit(mut job: SubmitJob) {
    workers();
    let enq_ns = if crate::anti_lag::on() { diag_now_ns() } else { 0 };
    let mut q = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
    match &mut job {
        SubmitJob::Batch { seq, owed, enq_ns: at, .. } => {
            *seq = ENQUEUED_SEQ.fetch_add(1, Ordering::AcqRel) + 1;
            *at = enq_ns;
            owed.max_seq = *seq;
            if cpu_write_drain_on() {
                set_pending_seq(&owed.pending_ids, *seq);
            }
        }
        SubmitJob::Uploads { seq, enq_ns: at, .. } => {
            *seq = ENQUEUED_SEQ.fetch_add(1, Ordering::AcqRel) + 1;
            *at = enq_ns;
        }
        _ => {}
    }
    q.push_back(job);
    SUBMIT_CV.notify_one();
}

/// Waits until all queued submissions have been committed to the Metal command queue.
pub(crate) fn flush_submits() {
    if super::metal().is_none() {
        return;
    }
    workers();
    let pair = Arc::new((Mutex::new(false), Condvar::new()));
    {
        let mut q = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(SubmitJob::Sync(pair.clone()));
        SUBMIT_CV.notify_one();
    }
    let (lock, cv) = &*pair;
    let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
    while !*done {
        done = cv.wait(done).unwrap_or_else(|e| e.into_inner());
    }
}

/// Pays what every finished serial owes outside any queue lock; returns whether
/// anything was finished.
fn complete() -> bool {
    let Some(m) = super::metal() else { return false };
    let started = stats_timing_on().then(std::time::Instant::now);
    advance_finished_tokens();
    let done = m.completed();
    let finished = {
        let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
        let mut finished = c.take_finished(done);
        // Here, where they come in their order, whichever thread pays.
        for owed in &mut finished {
            once_ended(owed, m.errors());
        }
        finished
    };
    if finished.is_empty() {
        if let Some(t) = started {
            COMPLETE_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        return false;
    }
    publish_or_abort(|| {
        for owed in finished {
            pay(owed);
        }
        COMPLETION.lock().unwrap_or_else(|e| e.into_inner()).paying = false;
        OWING.notify_one();
    });
    if let Some(t) = started {
        COMPLETE_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    true
}

/// What has to be brought to the card again after an error ([`super::once`]).
struct Again {
    /// The errors counted when the last submission ended.
    errors: u64,
    /// An error was counted, and nothing has been brought again since: what ends now may be lost.
    open: bool,
    kept: super::once::Kept<Vec<super::texture::Staging>>,
    /// The title's textures uploaded by what may be lost.
    fed: Vec<std::sync::Weak<super::texture::MetalTexture>>,
    /// Those that ended well as far as is known, while their errors may still be told of.
    recent: super::once::Recent<Brought>,
}

/// What one submission alone brought to the card, how often that was brought again already, and the title's textures it uploaded.
struct Brought {
    once: Vec<super::texture::Staging>,
    tries: u32,
    fed: Vec<std::sync::Weak<super::texture::MetalTexture>>,
}

impl Again {
    /// `b` may be lost: kept. What comes back is given up.
    fn doubt(&mut self, b: Brought) -> Vec<super::texture::Staging> {
        self.fed.extend(b.fed);
        if b.once.is_empty() {
            self.kept.lost_empty();
            return Vec::new();
        }
        self.kept.ended(true, b.tries, b.once).unwrap_or_default()
    }
}

static AGAIN: Mutex<Again> = Mutex::new(Again {
    errors: 0,
    open: false,
    kept: super::once::Kept::new(),
    fed: Vec::new(),
    recent: super::once::Recent::new(),
});
/// [`Again::open`], looked at before every submission.
static AGAIN_OPEN: AtomicBool = AtomicBool::new(false);

/// Submission `owed` has ended, with `errors` counted so far: what only it brings to the card is kept while it may be lost.
/// Told of all submissions in their order, under the completion lock.
fn once_ended(owed: &mut Owed, errors: u64) {
    let fed = owed.segments.iter().flat_map(|(s, _)| s.fed()).chain(owed.staging.iter().flat_map(super::texture::Staging::fed));
    let fed: Vec<_> = fed.cloned().collect();
    let (once, mut rest): (Vec<_>, Vec<_>) =
        std::mem::take(&mut owed.staging).into_iter().partition(|s| !s.kept().is_empty());
    let brought = Brought { once, tries: owed.tries, fed };
    let mut again = AGAIN.lock().unwrap_or_else(|e| e.into_inner());
    if errors != again.errors {
        again.errors = errors;
        again.open = true;
        AGAIN_OPEN.store(true, Ordering::Release);
        for b in again.recent.doubtful() {
            rest.extend(again.doubt(b));
        }
    }
    if again.open {
        rest.extend(again.doubt(brought));
    } else {
        let now = std::time::Instant::now();
        if !brought.once.is_empty() || !brought.fed.is_empty() {
            again.recent.push(now, brought);
        }
        while let Some(b) = again.recent.settled(now) {
            rest.extend(b.once);
        }
    }
    // (What is not needed any more goes with `owed`, outside the locks.)
    owed.staging = rest;
}

/// Before the submit thread hands the bridge the next work: after an error it lets the GPU run dry, and what lost
/// submissions alone would have brought to the card is brought again, ahead of all that reads it ([`super::once`]).
fn bring_again(m: &super::Metal) {
    if !AGAIN_OPEN.load(Ordering::Acquire) {
        return;
    }
    /// How long a submission waits for the GPU to run dry, and how long none does after that one: errors that keep coming
    /// must not have every submission wait.
    const PATIENCE: Duration = Duration::from_millis(200);
    const REST: Duration = Duration::from_millis(250);
    static WAITED: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut waited = WAITED.lock().unwrap_or_else(|e| e.into_inner());
    if waited.is_some_and(|t| t.elapsed() < REST) {
        return;
    }
    let began = std::time::Instant::now();
    let last = COMPLETION.lock().unwrap_or_else(|e| e.into_inner()).last;
    m.wait(last, PATIENCE);
    // What an ended submission brought is known once the completion thread has taken it.
    while !COMPLETION.lock().unwrap_or_else(|e| e.into_inner()).owed.is_empty() {
        *waited = Some(std::time::Instant::now());
        if began.elapsed() >= PATIENCE {
            return;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    *waited = Some(std::time::Instant::now());
    let (kept, given_up, fed) = {
        let mut again = AGAIN.lock().unwrap_or_else(|e| e.into_inner());
        again.open = false;
        AGAIN_OPEN.store(false, Ordering::Release);
        (again.kept.take(), again.kept.given_up(), std::mem::take(&mut again.fed))
    };
    let mut anew: Vec<_> = fed.iter().filter_map(std::sync::Weak::upgrade).collect();
    anew.sort_unstable_by_key(|t| Arc::as_ptr(t) as usize);
    anew.dedup_by(|a, b| Arc::ptr_eq(a, b));
    let anew = anew.iter().filter(|t| t.upload_anew()).count();
    let (submissions, tries) = kept.as_ref().map_or((0, 0), |(jobs, tries)| (jobs.len(), *tries));
    let (mut stream, mut staging, mut count) = (super::Stream::default(), Vec::new(), [0; 3]);
    for job in kept.into_iter().flat_map(|(jobs, _)| jobs) {
        for once in job.iter().flat_map(super::texture::Staging::kept) {
            // Each may read or write what the one before it wrote.
            stream.barrier();
            once.record(&mut stream, true);
            let n = once.count();
            count = std::array::from_fn(|i| count[i] + n[i]);
        }
        staging.extend(job);
    }
    if count == [0; 3] && anew == 0 {
        return;
    }
    stream.barrier();
    let serial = (count != [0; 3]).then(|| m.submit_words(stream.sealed(), 0).ok()).flatten();
    tracing::warn!(
        serial,
        submissions,
        tries,
        levels = count[0],
        levels_taken_over = count[1],
        entry_bytes = count[2],
        textures_uploaded_anew = anew,
        given_up,
        "metal: after a GPU error, what lost submissions alone would have brought to the card is brought again"
    );
    if let Some(serial) = serial {
        let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
        c.last = c.last.max(serial);
        owe(&mut c.owed, serial, Owed { serial, staging, tries, ..Default::default() });
        OWING.notify_one();
    }
}

fn pay(owed: Owed) {
    let mut texbacks = Vec::new();
    for (seg, cancel) in &owed.segments {
        seg.finish_downloads(cancel.as_deref());
        for back in &seg.texbacks {
            texbacks.push((Arc::clone(back), cancel.clone()));
        }
    }
    if !texbacks.is_empty() {
        crate::texback::land_all_metal(&texbacks);
    }
    for w in owed.writes {
        let start = w.address as usize;
        let end = start.saturating_add(w.bytes);
        let do_write = || w.what.write(w.address as *mut u8, w.bytes);
        match &w.cancel {
            Some(c) => {
                c.run_if_live(start, end, do_write);
            }
            None => do_write(),
        }
    }
    for (fence, value) in owed.signals {
        crate::fence::set(fence as This, value);
    }
    finish_pending(&owed.pending_ids);
    if cpu_write_drain_on() {
        advance_paid_seq(owed.max_seq);
    }
}

/// Runs what may run, queueing ready batches to the async Metal submit worker:
/// the pieces it ran.
fn pump(s: &mut State) -> u32 {
    if super::metal().is_none() {
        return 0;
    }
    let State { held, .. } = s;
    let fence = |f: usize| pending_fence_value(f);
    let submit_chunk = |items: Vec<(HeldSegment, bool)>| {
        static REUSE: OnceLock<bool> = OnceLock::new();
        let reuse = *REUSE.get_or_init(|| crate::switch::on("HAYT_PACKET_REUSE"));
        let first_words = items.first().map_or(0, |(hs, _)| hs.segment.stream.words().len());
        let mut batch_words = Packet::for_batch(reuse, items.len(), first_words);
        let mut keep_bytes: Vec<Vec<u128>> = Vec::new();
        let mut o = Owed::default();
        let mut any_commands = false;
        let mut pending_barrier = false;
        let mut held_ids: Vec<u64> = Vec::new();
        let mut cpu_writes: Vec<PendingCpuWrite> = Vec::new();
        // Hold `BUILDING.read()` across `move_epoch` / address resolution AND
        // `enqueue_submit` so any concurrent `unwrap_deferred` (which takes
        // `BUILDING.write()` before sampling `pending_token()`) is guaranteed to
        // capture a token >= this batch's `seq`.
        let _building = super::memory::BUILDING.read();
        // `HAYT_METAL_PUMP_WRAP_CACHE`; dropped before `_building`.
        let _wrap_cache = super::memory::pump_wrap_cache().then(super::memory::WrapCacheGuard::enter);
        for (mut hs, need_barrier) in items {
            live::ran(hs.node);
            batch_words.belongs_to(hs.node);
            let held_id = hs.take_held_cpu_id();
            if held_id != 0 {
                held_ids.push(held_id);
            }
            let cancel = hs.cpu_cancel.clone();
            let segment = Arc::clone(&hs.segment);
            for &(address, what, bytes) in &segment.after {
                o.writes.push(OwedWrite { address, what, bytes, cancel: cancel.clone() });
            }
            if let Some(ref c) = cancel {
                let mut ranges = Vec::new();
                segment.cpu_write_ranges(&mut ranges);
                c.subtract_from(&mut ranges);
                if !ranges.is_empty() {
                    cpu_writes.push(PendingCpuWrite { ranges, cancel: Arc::clone(c) });
                }
            }
            let has_commands = !segment.stream.is_empty();
            if step_barrier(any_commands, &mut pending_barrier, need_barrier, has_commands) {
                batch_words.barrier();
            }
            if has_commands {
                // Depth/stencil textures with compute-writable twins: bring the side
                // this segment's first use needs up to date in submission order.
                let mut prelude = super::Stream::default();
                for u in &segment.twin_uses {
                    let Some(newer) = u.depth.twin_newer() else { continue };
                    let (to_depth, after) =
                        crate::list::metal::twin_submitted(u.first, u.late, u.last, newer.load(Ordering::Relaxed));
                    newer.store(after, Ordering::Relaxed);
                    if let Some(to_depth) = to_depth {
                        u.depth.record_twin_sync(to_depth, &mut prelude);
                    }
                }
                if !prelude.is_empty() {
                    batch_words.stream(prelude);
                }
                // `HAYT_WIRE_OVERLAY`: the frame's first wire coverage starts from none, and its wires are moved
                // against the jitter of the upscale that comes next here.
                let mut wires_to = None;
                if let Some((clear, moved)) = segment.wire_cover.map(super::wire_overlay::submitted) {
                    if let Some(clear) = clear {
                        batch_words.stream(clear);
                    }
                    wires_to = segment.stream.wires_elsewhere(moved).then_some(moved);
                }
                // The title addresses it names, where they are mapped now;
                // skip re-resolution when no active mapping changed since recording
                // (segment.pins already holds every wrap resolved at recording time).
                let resolved = if segment.move_epoch != 0
                    && !segment.pins.had_miss
                    && segment.move_epoch == super::memory::move_epoch()
                {
                    None
                } else {
                    let t = stats_timing_on().then(std::time::Instant::now);
                    let (res, resolved_pins) = super::memory::collecting(|| {
                        segment.stream.resolved(|va, len, root_view| {
                            if root_view { super::memory::resolve_root_view(va) } else { super::memory::resolve(va, len) }
                        })
                    });
                    if let Some(t) = t {
                        RESOLVE_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        RESOLVE_SEGS.fetch_add(1, Ordering::Relaxed);
                    }
                    o.pins.extend_from(resolved_pins);
                    res
                };
                segment.expand_rects();
                if wires_to.is_some() {
                    super::wire_overlay::put_right();
                }
                if let Some((mut w, b)) = resolved {
                    if let Some(moved) = wires_to {
                        segment.stream.move_wires(&mut w, moved);
                    }
                    batch_words.resolved(w);
                    keep_bytes.push(b);
                } else if let Some(moved) = wires_to {
                    // Its argument addresses stay those of the segment's own bytes, which live as long as it does.
                    let mut w = segment.stream.words().to_vec();
                    segment.stream.move_wires(&mut w, moved);
                    batch_words.resolved(w);
                } else {
                    batch_words.segment(&segment);
                }
                any_commands = true;
            }
            // Recorded before a texture it writes was replaced: what it wrote belongs in the one that took its
            // place.
            let mut carry = super::Stream::default();
            let mut heirs = Vec::new();
            for (old, heir) in segment.heirs() {
                old.carry_to(&heir, &mut carry);
                heirs.push(heir);
            }
            if !heirs.is_empty() {
                batch_words.stream(carry);
                o.staging.push(super::texture::Staging::textures(heirs));
                any_commands = true;
            }
            // `HAYT_WIRE_OVERLAY`: the frame's wire coverage, over the output of the upscale this segment
            // ends with.
            if let Some(resolve) = segment.wire_resolve.as_ref().and_then(super::wire_overlay::resolve) {
                batch_words.stream(resolve);
                any_commands = true;
            }
            o.segments.push((segment, cancel));
        }
        if !o.writes.is_empty() || !cpu_writes.is_empty() {
            let pid = record_pending(o.writes.clone(), cpu_writes, Vec::new(), u64::MAX);
            o.pending_ids.push(pid);
        }
        // Deregister held entries ONLY AFTER `record_pending` so an overlapping
        // unmap/remap never sees a gap between `HELD_CPU_WRITES` and `PENDING`.
        finish_held_cpu_writes(&held_ids);
        // Drain any GPU-ordered page-table or deferred-forget descriptor patches
        // queued after `upload_viewed()` (or before a held segment became ready)
        // directly onto the front of this batch while holding `BUILDING.read()`.
        static LAST_OWNED_SPAN_EPOCH: AtomicU64 = AtomicU64::new(0);
        let cur_owned_epoch = super::memory::owned_span_epoch();
        let want_alias_bar = cur_owned_epoch != LAST_OWNED_SPAN_EPOCH.swap(cur_owned_epoch, Ordering::AcqRel);
        let want_pages = super::pages::has_pending_gpu_patches();
        let want_late = !crate::descriptor::metal::late_entries() && crate::descriptor::metal::has_late();
        if want_pages || want_late || want_alias_bar {
            let mut patch_stream = super::Stream::default();
            if want_late {
                o.staging.extend(crate::descriptor::metal::take_late(&mut patch_stream));
            }
            if want_pages {
                o.staging.extend(super::pages::take_gpu_patches(&mut patch_stream));
            }
            if want_alias_bar {
                patch_stream.barrier_scoped(0x0f | (0x0f << 4) | (1 << 8) | (1 << 9));
            }
            if !patch_stream.is_empty() {
                batch_words = batch_words.prepend(patch_stream);
            }
        }
        enqueue_submit(SubmitJob::Batch { seq: 0, words: batch_words, keep_bytes, owed: o, enq_ns: 0 });
    };
    // Stream large batches as reasonably-sized command buffers: first chunk
    // smaller so the GPU wakes up in < 0.7 ms while `hayt metal submit`
    // encodes the rest in parallel, without over-splitting into tiny CBs.
    let submit_batch = |items: Vec<(HeldSegment, bool)>| {
        const FIRST_MAX_SEGS: usize = 16;
        const FIRST_MAX_WORDS: usize = 20_000;
        const NEXT_MAX_SEGS: usize = 48;
        const NEXT_MAX_WORDS: usize = 56_000;
        let mut chunk: Vec<(HeldSegment, bool)> = Vec::new();
        let mut non_empty = 0usize;
        let mut words = 0usize;
        let mut first = true;
        for (seg, barrier) in items {
            let w = seg.segment.stream.words().len();
            let (max_segs, max_words) = if first { (FIRST_MAX_SEGS, FIRST_MAX_WORDS) } else { (NEXT_MAX_SEGS, NEXT_MAX_WORDS) };
            if w > 0 && non_empty > 0 && (non_empty >= max_segs || words + w > max_words) {
                submit_chunk(std::mem::take(&mut chunk));
                non_empty = 0;
                words = 0;
                first = false;
            }
            if w > 0 {
                non_empty += 1;
                words += w;
            }
            chunk.push((seg, barrier));
        }
        if !chunk.is_empty() {
            submit_chunk(chunk);
        }
    };
    let mut run = |_queue: usize, segments: Vec<HeldSegment>| {
        submit_batch(segments.into_iter().map(|s| (s, false)).collect());
    };
    let mut run_joined = |_queue: Option<usize>, segments: Vec<(HeldSegment, bool)>| {
        submit_batch(segments);
    };
    let leaves = |s: &HeldSegment, wait: &crate::hold::ValueWait| -> Option<Option<bool>> {
        let &(at, what, bytes) = s.segment.after.iter().rev().find(|&&(at, _, n)| {
            !s.cpu_cancel.as_ref().is_some_and(|c| c.is_cancelled(at as usize, (at as usize).saturating_add(n)))
                && wait.reads(at, n as u64)
        })?;
        Some(match what {
            Written::Value(v) if at == wait.address && bytes >= usize::from(wait.bytes) => wait.holds_for(v),
            _ => None,
        })
    };
    let cap = crate::hold::joined::cap();
    let can_join = |piece: &[(HeldSegment, bool)], _next: &HeldSegment| piece.len() < cap;
    let mut signal = |f: usize, value: u64| {
        let pending_id = record_pending(Vec::new(), Vec::new(), vec![(f, value)], 0);
        enqueue_submit(SubmitJob::Signal { fence: f, value, pending_id });
    };
    // Bottom-of-pipe writes come only from finished serials: test again
    // after paying them.
    let mut finished = |_: &[crate::hold::ValueWait], _: &[&HeldSegment]| false;
    let pumped = held.pump(&mut World {
        read: &read,
        fence: &fence,
        run: &mut run,
        signal: &mut signal,
        owed: &mut finished,
        ahead: false,
        met_ahead: &|_| false,
        joining: Some(crate::hold::Joining {
            leaves: &leaves,
            pending_leaves: Some(&pending_leaves_check),
            can_join: &can_join,
            run: &mut run_joined,
        }),
    });
    let holding = !held.is_empty();
    if holding != HOLDING.swap(holding, Ordering::Relaxed) && holding && held_poll() {
        OWING.notify_one();
    }
    pumped.pieces
}

/// Adds `o` to what `serial` owes (after what it owes already).
fn owe(owed: &mut VecDeque<(u64, Owed)>, serial: u64, o: Owed) {
    match owed.back_mut() {
        Some((s, last)) if *s == serial => {
            last.max_seq = last.max_seq.max(o.max_seq);
            last.writes.extend(o.writes);
            last.signals.extend(o.signals);
            last.pending_ids.extend(o.pending_ids);
            last.segments.extend(o.segments);
            last.pins.extend_from(o.pins);
            last.staging.extend(o.staging);
        }
        _ => owed.push_back((serial, o)),
    }
}

const EXEC_PROMOTE_THRESHOLD: u8 = 4;
const MAX_PROMOTED_EXEC_THREADS: u32 = 4;

fn maybe_promote_execute_thread() {
    thread_local! {
        static EXEC_QOS_SEEN: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    }
    let seen = EXEC_QOS_SEEN.with(std::cell::Cell::get);
    if seen >= EXEC_PROMOTE_THRESHOLD {
        return;
    }
    let next = seen + 1;
    EXEC_QOS_SEEN.with(|c| c.set(next));
    if next < EXEC_PROMOTE_THRESHOLD {
        return;
    }
    let Some(target) = crate::list::metal::record_qos_execute_target() else {
        return;
    };
    static PROMOTED_EXEC_THREADS: std::sync::atomic::AtomicU32 =
        std::sync::atomic::AtomicU32::new(0);
    let slot = PROMOTED_EXEC_THREADS.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        (cur < MAX_PROMOTED_EXEC_THREADS).then_some(cur + 1)
    });
    if let Ok(slot) = slot {
        match target {
            crate::list::metal::ExecuteQosTarget::QosRel(rel) => {
                let (ok, qos_err, qos_rc, rt_kr) =
                    super::bridge::promote_current_thread_qos_rel(rel);
                if ok {
                    tracing::info!(
                        slot,
                        relative = rel,
                        qos_rc,
                        rt_kr,
                        "metal: promoted ExecuteCommandLists thread to USER_INTERACTIVE QoS (rel={rel})"
                    );
                } else {
                    tracing::warn!(
                        slot,
                        relative = rel,
                        qos_err,
                        qos_rc,
                        rt_kr,
                        "metal: failed to promote ExecuteCommandLists thread QoS"
                    );
                }
            }
            crate::list::metal::ExecuteQosTarget::Precedence(imp) => {
                let (ok, qos_err, prev_importance, rt_kr) =
                    super::bridge::promote_current_thread_precedence(imp);
                if ok {
                    tracing::info!(
                        slot,
                        target = imp,
                        prev_importance,
                        rt_kr,
                        "metal: promoted ExecuteCommandLists thread to Mach precedence {imp}"
                    );
                } else {
                    tracing::warn!(
                        slot,
                        target = imp,
                        prev_importance,
                        qos_err,
                        rt_kr,
                        "metal: failed to promote ExecuteCommandLists thread precedence"
                    );
                }
            }
        }
    }
}

/// `ExecuteCommandLists` on queue `queue`: the lists' segments, held in
/// order behind their waits, then what may run.
pub(crate) fn execute(queue: This, lists: &[This]) {
    if crate::anti_lag::on() {
        crate::anti_lag::hands_over(lists.iter().map(|&l| crate::list::metal::newly_recorded(l)));
    }
    workers();
    maybe_promote_execute_thread();
    let timed = stats_timing_on();
    let sync_timed = hitch_or_stats_timing_on();
    if timed {
        EXEC_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    // Notify `watch` of any title-memory pages shaders wrote via the page table
    // so tracked descriptor heaps and textures refresh before this submission.
    let t_bm = timed.then(std::time::Instant::now);
    super::pages::drain_bitmap();
    if let Some(t) = t_bm {
        BITMAP_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    // What the title wrote into its heaps as bytes, before the lists that
    // index them run (as the D3D12 path syncs before each submission).
    let t_sub = timed.then(std::time::Instant::now);
    let _ = super::memory::drain_subsumed_wraps();
    if let Some(t) = t_sub {
        SUB_DRAIN_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    let t_sync = sync_timed.then(std::time::Instant::now);
    crate::descriptor::sync_heaps();
    if let Some(t) = t_sync {
        let ns = t.elapsed().as_nanos() as u64;
        SYNC_ALL_NS.fetch_add(ns, Ordering::Relaxed);
        if timed {
            SYNC_HEAPS_NS.fetch_add(ns, Ordering::Relaxed);
        }
    }
    let t_sub2 = timed.then(std::time::Instant::now);
    let need_resync = super::memory::drain_subsumed_wraps();
    if let Some(t) = t_sub2 {
        SUB_DRAIN_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    if need_resync {
        let t_sync2 = sync_timed.then(std::time::Instant::now);
        crate::descriptor::sync_heaps();
        if let Some(t) = t_sync2 {
            let ns = t.elapsed().as_nanos() as u64;
            SYNC_ALL_NS.fetch_add(ns, Ordering::Relaxed);
            if timed {
                SYNC_HEAPS_NS.fetch_add(ns, Ordering::Relaxed);
            }
        }
    }
    let t_shadow = timed.then(std::time::Instant::now);
    crate::descriptor::metal::refresh_shadow_typed();
    if let Some(t) = t_shadow {
        SHADOW_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    upload_viewed();
    complete();
    let lane = live::lane(crate::queue::kind(queue as usize));
    let mut s = state();
    for &list in lists {
        for segment in crate::list::metal::segments(list) {
            let waits = segment.waits.clone();
            s.held.push(queue as usize, Item::Segment(HeldSegment::new(queue as usize, lane, segment), waits));
        }
    }
    pump(&mut s);
}

/// Whether the phases' times are kept
/// (`HAYT_METAL_STATS`; the write watch's takes time their steps with it).
pub(crate) fn stats_timing_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HAYT_METAL_STATS").is_some_and(|v| v != "0"))
}

fn hitch_or_stats_timing_on() -> bool {
    stats_timing_on() || super::hitch_enabled()
}

/// Per-phase CPU time and count accumulators gated behind [`stats_timing_on`].
static EXEC_CALLS: AtomicU64 = AtomicU64::new(0);
static BITMAP_NS: AtomicU64 = AtomicU64::new(0);
static SYNC_HEAPS_NS: AtomicU64 = AtomicU64::new(0);
static SUB_DRAIN_NS: AtomicU64 = AtomicU64::new(0);
static SHADOW_NS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_FULL_NS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_UNTRIED_NS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_UNTRIED_CALLS: AtomicU64 = AtomicU64::new(0);
static RESOLVE_NS: AtomicU64 = AtomicU64::new(0);
static RESOLVE_SEGS: AtomicU64 = AtomicU64::new(0);
static COMPLETE_NS: AtomicU64 = AtomicU64::new(0);
static REAP_NS: AtomicU64 = AtomicU64::new(0);
static SUBMIT_WAIT_NS: AtomicU64 = AtomicU64::new(0);
static PRESENT_WAIT_NS: AtomicU64 = AtomicU64::new(0);

/// Per-frame Rust-side Metal queue phase breakdown reported every 5 s when
/// `HAYT_METAL_STATS=1` is set.
pub(crate) struct PhaseStats {
    pub(crate) exec: f64,
    pub(crate) bitmap_ms: f64,
    pub(crate) sync_ms: f64,
    pub(crate) sub_ms: f64,
    pub(crate) shadow_ms: f64,
    pub(crate) up_full_ms: f64,
    pub(crate) up_un_ms: f64,
    pub(crate) up_un_calls: f64,
    pub(crate) resolve_ms: f64,
    pub(crate) resolve_segs: f64,
    pub(crate) comp_ms: f64,
    pub(crate) reap_ms: f64,
    pub(crate) sub_wait_ms: f64,
    pub(crate) present_wait_ms: f64,
}

/// Drains the phase accumulators and returns per-frame averages over `frames`.
pub(crate) fn take_phase_stats(frames: f64) -> PhaseStats {
    let f = frames.max(1.0);
    let ms = |c: &AtomicU64| c.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let cnt = |c: &AtomicU64| c.swap(0, Ordering::Relaxed) as f64 / f;
    PhaseStats {
        exec: cnt(&EXEC_CALLS),
        bitmap_ms: ms(&BITMAP_NS),
        sync_ms: ms(&SYNC_HEAPS_NS),
        sub_ms: ms(&SUB_DRAIN_NS),
        shadow_ms: ms(&SHADOW_NS),
        up_full_ms: ms(&UPLOAD_FULL_NS),
        up_un_ms: ms(&UPLOAD_UNTRIED_NS),
        up_un_calls: cnt(&UPLOAD_UNTRIED_CALLS),
        resolve_ms: ms(&RESOLVE_NS),
        resolve_segs: cnt(&RESOLVE_SEGS),
        comp_ms: ms(&COMPLETE_NS),
        reap_ms: ms(&REAP_NS),
        sub_wait_ms: ms(&SUBMIT_WAIT_NS),
        present_wait_ms: ms(&PRESENT_WAIT_NS),
    }
}

/// CPU time in [`upload_viewed`] (ns).
static UPLOAD_NS: AtomicU64 = AtomicU64::new(0);
/// Monotonic per-phase accumulators (ns), never reset: for a long frame's line (`HAYT_METAL_HITCH_MS`).
static UPLOAD_ALL_NS: AtomicU64 = AtomicU64::new(0);
static SYNC_ALL_NS: AtomicU64 = AtomicU64::new(0);
static REAP_ALL_NS: AtomicU64 = AtomicU64::new(0);
static PRESENT_WAIT_ALL_NS: AtomicU64 = AtomicU64::new(0);
static SUBMIT_WAIT_ALL_NS: AtomicU64 = AtomicU64::new(0);

/// [`UPLOAD_ALL_NS`].
pub(crate) fn upload_all_ns() -> u64 {
    UPLOAD_ALL_NS.load(Ordering::Relaxed)
}

/// [`SYNC_ALL_NS`].
pub(crate) fn sync_all_ns() -> u64 {
    SYNC_ALL_NS.load(Ordering::Relaxed)
}

/// [`REAP_ALL_NS`].
pub(crate) fn reap_all_ns() -> u64 {
    REAP_ALL_NS.load(Ordering::Relaxed)
}

/// [`PRESENT_WAIT_ALL_NS`].
pub(crate) fn present_wait_all_ns() -> u64 {
    PRESENT_WAIT_ALL_NS.load(Ordering::Relaxed)
}

/// [`SUBMIT_WAIT_ALL_NS`].
pub(crate) fn submit_wait_all_ns() -> u64 {
    SUBMIT_WAIT_ALL_NS.load(Ordering::Relaxed)
}

/// The CPU time spent bringing viewed textures up to date since the last call.
pub(crate) fn take_upload_ns() -> u64 {
    UPLOAD_NS.swap(0, Ordering::Relaxed)
}

/// Once a frame, before the frame's first submission and outside the
/// queues' lock: the uploads the textures heaps view need, submitted first.
/// On later submissions in the same frame, also uploads any newly bound
/// untried CPU-fed textures so mid-frame `sync_heaps` does not leave them
/// blank for a frame.
fn upload_viewed() {
    static UPLOADS: crate::frame::FrameUploads = crate::frame::FrameUploads::new();
    let frame = crate::frame::current();
    UPLOADS.run(frame, |full| {
        if full {
            crate::frame::first_submission();
        }
        queue_uploads(frame, full);
    });
}

/// [`upload_viewed`]'s turn; `full`: the frame's first.
fn queue_uploads(frame: u64, full: bool) {
    if !full
        && !super::texture::has_untried()
        && !crate::descriptor::metal::has_late()
        && !super::pages::has_pending_gpu_patches()
        && !crate::mips::has_ops()
        && !super::texture::has_carries()
    {
        return;
    }
    if super::metal().is_none() {
        return;
    }
    let started = std::time::Instant::now();
    let mut uploads = super::Stream::default();
    let mut staging = if full {
        super::texture::refresh_viewed(frame, &mut uploads)
    } else {
        super::texture::refresh_untried(frame, &mut uploads)
    };
    // Textures made again since the last submission take over their predecessors' contents.
    staging.extend(super::texture::carry_replaced(&mut uploads));
    // `HAYT_MIPS_ON_CARD`: the mip handles' uploads, card copies and exchanges, in the order queued; the
    // slots an exchange writes again take their entries late, below.
    if crate::mips::on() {
        staging.extend(super::mipcard::drain(&mut uploads));
    }
    // `HAYT_METAL_LATE_ENTRIES` and deferred-forget descriptor patches: after the uploads, the entries
    // of slots that waited for them, followed by any GPU-ordered page-table patches.
    let late_staging = crate::descriptor::metal::take_late(&mut uploads);
    let page_staging = super::pages::take_gpu_patches(&mut uploads);
    let coalesce_hint = late_staging.is_some() || page_staging.is_some() || crate::descriptor::metal::late_entries();
    staging.extend(late_staging);
    staging.extend(page_staging);
    let elapsed = started.elapsed().as_nanos() as u64;
    UPLOAD_NS.fetch_add(elapsed, Ordering::Relaxed);
    UPLOAD_ALL_NS.fetch_add(elapsed, Ordering::Relaxed);
    if stats_timing_on() {
        if full {
            UPLOAD_FULL_NS.fetch_add(elapsed, Ordering::Relaxed);
        } else {
            UPLOAD_UNTRIED_NS.fetch_add(elapsed, Ordering::Relaxed);
            UPLOAD_UNTRIED_CALLS.fetch_add(1, Ordering::Relaxed);
        }
    }
    if uploads.is_empty() {
        return;
    }
    enqueue_submit(SubmitJob::Uploads { seq: 0, stream: uploads, staging, coalesce_hint, enq_ns: 0 });
}

/// A queue's `Signal`: behind what the queue holds, else once what was
/// submitted has run.
pub(crate) fn signal(queue: This, fence: This, value: u64) {
    workers();
    complete();
    let mut s = state();
    live::signal(queue as usize, fence as usize, value);
    if s.held.holds_work(queue as usize) {
        crate::fence::keep(fence);
        s.held.push(queue as usize, Item::Signal(fence as usize, value));
        pump(&mut s);
    } else {
        let pending_id = record_pending(Vec::new(), Vec::new(), vec![(fence as usize, value)], 0);
        enqueue_submit(SubmitJob::Signal { fence: fence as usize, value, pending_id });
    }
}

/// A queue's fence `Wait`: the queue's later work waits for the value.
pub(crate) fn wait(queue: This, fence: This, value: u64) {
    live::fence_wait(queue as usize, fence as usize, value);
    if crate::fence::value(fence) >= value {
        return;
    }
    complete();
    let mut s = state();
    s.held.push(queue as usize, Item::FenceWait(fence as usize, value));
    pump(&mut s);
}

/// Runs what may run now (PresentX, a fence's CPU Signal).
pub(crate) fn run_ready() {
    complete();
    let mut s = state();
    pump(&mut s);
}

/// [`run_ready`]'s pump unless another thread is at it (a title polling a fence).
pub(crate) fn run_ready_if_free() {
    if let Some(mut s) = try_state() {
        pump(&mut s);
    }
}

/// Tests: `segment` held on `queue` behind its waits, then a pump.
#[cfg(test)]
pub(crate) fn hold(queue: usize, segment: Arc<Segment>) {
    hold_on(Lane::Graphics, queue, segment);
}

/// Tests: [`hold`] on a queue of `lane`.
#[cfg(test)]
pub(crate) fn hold_on(lane: Lane, queue: usize, segment: Arc<Segment>) {
    workers();
    let mut s = state();
    let waits = segment.waits.clone();
    s.held.push(queue, Item::Segment(HeldSegment::new(queue, lane, segment), waits));
    pump(&mut s);
}

/// Tests: `segments` as [`execute`] submits a list's.
#[cfg(test)]
pub(crate) fn execute_segments(queue: usize, segments: &[Arc<Segment>]) {
    upload_viewed();
    for segment in segments {
        hold(queue, segment.clone());
    }
}

/// Tests: whether `queue` holds work.
#[cfg(test)]
pub(crate) fn holds(queue: usize) -> bool {
    state().held.holds_work(queue)
}

const MAX_MERGED_WORDS: usize = 56_000;

fn merge_window(work: &VecDeque<SubmitJob>, wider: bool) -> usize {
    if wider && work.len() >= 2
        && matches!(work.front(), Some(SubmitJob::Batch { words, .. }) if !words.is_empty())
    {
        88_000
    } else {
        MAX_MERGED_WORDS
    }
}

/// Starts, once, the dedicated Metal submit worker and completion worker.
fn submit_qos_parse(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"))
}

fn submit_qos_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = submit_qos_parse(std::env::var("HAYT_METAL_SUBMIT_QOS").ok().as_deref());
        if on {
            tracing::info!("HAYT_METAL_SUBMIT_QOS=1: promoting Metal queue workers to USER_INTERACTIVE QoS");
        }
        on
    })
}

fn promote_queue_thread(name: &str) {
    if !submit_qos_enabled() {
        return;
    }
    let (ok, qos_err, _, _) = super::bridge::promote_current_thread_qos(false);
    if ok {
        tracing::info!(thread = name, "metal: promoted queue worker to USER_INTERACTIVE QoS");
    } else {
        tracing::warn!(thread = name, qos_err, "metal: failed to promote queue worker QoS");
    }
}

fn workers() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new().name("hayt metal submit".into()).spawn(|| {
            let wider = std::env::var("HAYT_PACKET_WINDOW").as_deref() == Ok("1");
            let Some(m) = super::metal() else { return };
            promote_queue_thread("hayt metal submit");
            let mut scratch = Vec::new();
            loop {
                let (job, joined) = {
                    let mut q = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
                    let timed = stats_timing_on();
                    let wait_start = (q.is_empty() && (timed || super::hitch_enabled())).then(std::time::Instant::now);
                    while q.is_empty() {
                        q = SUBMIT_CV.wait(q).unwrap_or_else(|e| e.into_inner());
                    }
                    if let Some(t) = wait_start {
                        let ns = t.elapsed().as_nanos() as u64;
                        SUBMIT_WAIT_ALL_NS.fetch_add(ns, Ordering::Relaxed);
                        if timed {
                            SUBMIT_WAIT_NS.fetch_add(ns, Ordering::Relaxed);
                        }
                    }
                    let first = q.pop_front().unwrap();
                    // When uploads carry GPU-ordered patches (or `HAYT_METAL_LATE_ENTRIES`),
                    // `execute` enqueues its batch right after: wait briefly to commit them together.
                    if matches!(first, SubmitJob::Uploads { coalesce_hint: true, .. }) && q.is_empty() {
                        q = SUBMIT_CV.wait_timeout(q, Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner()).0;
                    }
                    let limit = merge_window(&q, wider);
                    // When the latest of the jobs taken together joined the queue.
                    let mut joined = first.enq_ns();
                    // Coalesce an Uploads job with an immediately-following non-empty Batch,
                    // and coalesce back-to-back queued non-empty Batches within the window so
                    // steady-state CB count stays low while an idle queue still commits immediately.
                    let mut job = match first {
                        SubmitJob::Uploads { seq: up_seq, stream, staging, .. }
                            if matches!(q.front(), Some(SubmitJob::Batch { words, .. }) if !words.is_empty()) =>
                        {
                            let Some(SubmitJob::Batch { seq: b_seq, words, keep_bytes, mut owed, enq_ns }) = q.pop_front() else {
                                unreachable!()
                            };
                            joined = joined.max(enq_ns);
                            let combined = words.prepend(stream);
                            owed.staging.extend(staging);
                            SubmitJob::Batch { seq: up_seq.max(b_seq), words: combined, keep_bytes, owed, enq_ns }
                        }
                        other => other,
                    };
                    if let SubmitJob::Batch { ref mut seq, ref mut words, ref mut keep_bytes, ref mut owed, ref mut enq_ns } = job
                        && !words.is_empty()
                    {
                        while matches!(
                            q.front(),
                            Some(SubmitJob::Batch { words: next, .. })
                                if !next.is_empty() && words.len() + next.len() <= limit
                        ) {
                            let Some(SubmitJob::Batch { seq: next_seq, words: next_words, keep_bytes: next_keep, owed: next_owed, enq_ns: next_enq }) =
                                q.pop_front()
                            else {
                                unreachable!()
                            };
                            *enq_ns = (*enq_ns).max(next_enq);
                            joined = joined.max(next_enq);
                            *seq = (*seq).max(next_seq);
                            owed.max_seq = owed.max_seq.max(next_owed.max_seq);
                            words.join(next_words);
                            keep_bytes.extend(next_keep);
                            owed.writes.extend(next_owed.writes);
                            owed.signals.extend(next_owed.signals);
                            owed.pending_ids.extend(next_owed.pending_ids);
                            owed.segments.extend(next_owed.segments);
                            owed.pins.extend_from(next_owed.pins);
                            owed.staging.extend(next_owed.staging);
                        }
                    }
                    (job, joined)
                };
                match job {
                    SubmitJob::Batch { seq, words, keep_bytes, owed, .. } => {
                        if words.is_empty() {
                            let (pay_now, last) = {
                                let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                                let last = c.last;
                                let p = if c.can_pay_immediately(m.completed()) {
                                    Some(owed)
                                } else {
                                    owe(&mut c.owed, last, owed);
                                    OWING.notify_one();
                                    None
                                };
                                (p, last)
                            };
                            record_committed_token(seq, last);
                            if let Some(owed) = pay_now {
                                publish_or_abort(|| pay(owed));
                                let mut s = state();
                                pump(&mut s);
                            }
                            continue;
                        }
                        bring_again(m);
                        let numbered = live::sending(m, words.marks());
                        let res = m.submit_words(words.payload(&mut scratch), stood(joined));
                        if res.is_err() {
                            live::failed(numbered);
                        }
                        if scratch.capacity() > 128 * 1024 {
                            scratch = Vec::new();
                        }
                        drop(keep_bytes);
                        let serial = match res {
                            Ok(serial) => {
                                if sync() {
                                    m.wait(serial, Duration::from_secs(2));
                                }
                                Some(serial)
                            }
                            Err(bad) => {
                                if STREAM_ERRORS.fetch_add(1, Ordering::Relaxed) == 0 {
                                    tracing::error!(word = bad, "metal: a recorded stream did not decode");
                                }
                                None
                            }
                        };
                        let mut owed = owed;
                        let s = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            let s = match serial {
                                Some(s) => {
                                    c.last = c.last.max(s);
                                    s
                                }
                                None => c.last,
                            };
                            owed.serial = s;
                            owe(&mut c.owed, s, owed);
                            OWING.notify_one();
                            s
                        };
                        record_committed_token(seq, s);
                    }
                    SubmitJob::Uploads { seq, mut stream, staging, .. } => {
                        bring_again(m);
                        let numbered = live::sending(m, &[]);
                        let res = m.submit_words(stream.sealed(), stood(joined));
                        if res.is_err() {
                            live::failed(numbered);
                        }
                        let s = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            match res {
                                Ok(serial) => {
                                    c.last = c.last.max(serial);
                                    owe(&mut c.owed, serial, Owed { staging, max_seq: seq, ..Default::default() });
                                    OWING.notify_one();
                                    serial
                                }
                                Err(_) => c.last,
                            }
                        };
                        record_committed_token(seq, s);
                    }
                    SubmitJob::Signal { fence, value, pending_id } => {
                        let immediate = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            if c.can_pay_immediately(m.completed()) {
                                true
                            } else {
                                let last = c.last;
                                owe(
                                    &mut c.owed,
                                    last,
                                    Owed {
                                        signals: vec![(fence, value)],
                                        pending_ids: vec![pending_id],
                                        ..Default::default()
                                    },
                                );
                                OWING.notify_one();
                                false
                            }
                        };
                        if immediate {
                            publish_or_abort(|| {
                                crate::fence::set(fence as This, value);
                                finish_pending(&[pending_id]);
                            });
                        }
                    }
                    SubmitJob::Present { frame, size, texture, pq, overlay } => {
                        note_present_on_submit(frame);
                        capture_photo_if_pending(m, texture.as_deref(), pq);
                        let tex_h = texture.as_ref().map_or(0, |t| t.handle);
                        let ov_h = overlay.as_ref().map_or(0, |t| t.handle);
                        let t0 = std::time::Instant::now();
                        m.present(frame, size, tex_h, pq, ov_h);
                        crate::advisor::record_frame(frame, t0.elapsed().as_secs_f64() * 1000.0);
                        drop(texture);
                        drop(overlay);
                        let mut pending = PENDING_PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
                        *pending = pending.saturating_sub(1);
                        PRESENT_CV.notify_all();
                    }
                    SubmitJob::Sync(pair) => {
                        let (lock, cv) = &*pair;
                        let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
                        *done = true;
                        cv.notify_all();
                    }
                }
            }
        });
        let _ = std::thread::Builder::new().name("hayt metal completion".into()).spawn(|| {
            let Some(m) = super::metal() else { return };
            promote_queue_thread("hayt metal completion");
            loop {
                let next = {
                    let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                    while c.owed.is_empty() || c.paying {
                        if c.paying {
                            c = OWING.wait(c).unwrap_or_else(|e| e.into_inner());
                            continue;
                        }
                        if !held_poll() {
                            c = OWING.wait_timeout(c, IDLE_POLL).unwrap_or_else(|e| e.into_inner()).0;
                            if c.owed.is_empty() {
                                drop(c);
                                let mut s = state();
                                if !s.held.is_empty() {
                                    // Held work whose waits a title store may meet.
                                    pump(&mut s);
                                }
                                c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            }
                            continue;
                        }
                        let poll = if HOLDING.load(Ordering::Relaxed) { HELD_POLL } else { IDLE_POLL };
                        c = OWING.wait_timeout(c, poll).unwrap_or_else(|e| e.into_inner()).0;
                        if c.owed.is_empty() && HOLDING.load(Ordering::Relaxed) {
                            drop(c);
                            // Held work whose waits a title store may meet.
                            if let Some(mut s) = try_state() {
                                POLL_RUNS.fetch_add(u64::from(pump(&mut s)), Ordering::Relaxed);
                            }
                            c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                        }
                    }
                    c.owed.front().map_or(0, |(serial, _)| *serial)
                };
                m.wait(next, Duration::from_millis(100));
                if complete() {
                    let mut s = state();
                    pump(&mut s);
                }
            }
        });
    });
}

/// Carries a segment boundary's `need_barrier` across empty segments so a
/// barrier requested on an empty segment still fires before the next non-empty
/// segment in the same batch.
fn step_barrier(any_commands: bool, pending_barrier: &mut bool, need_barrier: bool, has_commands: bool) -> bool {
    if need_barrier {
        *pending_barrier = true;
    }
    if !has_commands {
        return false;
    }
    let emit = any_commands && *pending_barrier;
    *pending_barrier = false;
    emit
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backlog_window_only_expands_for_ready_batches() {
        let batch = |count| {
            let mut words = Packet::new(false);
            words.resolved(vec![1; count]);
            SubmitJob::Batch { seq: 1, words, keep_bytes: Vec::new(), owed: Owed::default(), enq_ns: 0 }
        };
        let mut queue = VecDeque::from([batch(1)]);
        assert_eq!(merge_window(&queue, true), MAX_MERGED_WORDS);
        queue.push_back(batch(1));
        assert_eq!(merge_window(&queue, false), MAX_MERGED_WORDS);
        assert_eq!(merge_window(&queue, true), 88_000);
        queue.push_front(batch(0));
        assert_eq!(merge_window(&queue, true), MAX_MERGED_WORDS);
        queue.push_front(SubmitJob::Signal { fence: 0, value: 1, pending_id: 0 });
        assert_eq!(merge_window(&queue, true), MAX_MERGED_WORDS);
    }

    #[test]
    fn empty_segment_carries_barrier_to_next_non_empty_segment() {
        let mut any_commands = false;
        let mut pending = false;

        // First non-empty segment: no prior commands -> no barrier emitted.
        assert!(!step_barrier(any_commands, &mut pending, true, true));
        any_commands = true;
        assert!(!pending);

        // Empty segment requests a barrier: nothing emitted yet, carried forward.
        assert!(!step_barrier(any_commands, &mut pending, true, false));
        assert!(pending);

        // Second empty segment without its own barrier keeps pending set.
        assert!(!step_barrier(any_commands, &mut pending, false, false));
        assert!(pending);

        // Next non-empty segment (even with need_barrier=false) emits the carried barrier.
        assert!(step_barrier(any_commands, &mut pending, false, true));
        assert!(!pending);

        // Following non-empty segment without a barrier emits none.
        assert!(!step_barrier(any_commands, &mut pending, false, true));
    }

    #[test]
    fn submit_qos_parse_defaults_off_and_accepts_truthy_values() {
        assert!(!submit_qos_parse(None));
        assert!(!submit_qos_parse(Some("")));
        assert!(!submit_qos_parse(Some("0")));
        assert!(!submit_qos_parse(Some("off")));
        assert!(submit_qos_parse(Some("1")));
        assert!(submit_qos_parse(Some(" true ")));
        assert!(submit_qos_parse(Some("on")));
    }

    #[test]
    fn subtract_intervals_splits_trims_and_empties() {
        let mut r = vec![(100, 200), (300, 400)];
        subtract_intervals(&mut r, &[(120, 150), (350, 450)]);
        assert_eq!(r, vec![(100, 120), (150, 200), (300, 350)]);
        subtract_intervals(&mut r, &[(0, 500)]);
        assert!(r.is_empty());
    }

    #[test]
    fn cpu_write_cancel_blocks_overlapping_writes_only() {
        let c = CpuWriteCancel::new();
        c.cancel(&[(0x1000, 0x2000)]);
        assert!(c.is_cancelled(0x1800, 0x2400));
        assert!(!c.is_cancelled(0x2000, 0x3000));
        let mut ran_cancelled = false;
        assert!(!c.run_if_live(0x1000, 0x1010, || ran_cancelled = true));
        assert!(!ran_cancelled);
        let mut ran_live = false;
        assert!(c.run_if_live(0x2000, 0x2010, || ran_live = true));
        assert!(ran_live);
    }

    #[test]
    fn held_drain_does_not_start_a_second_wait_for_pending_writes() {
        // pump() registers a pending write before assigning its submission token.
        // Hold that transition open, with no command for the GPU to complete.
        let base = 0x7100_0000usize;
        let cancel = Arc::new(CpuWriteCancel::new());
        let id = record_pending(
            Vec::new(),
            vec![PendingCpuWrite {
                ranges: vec![(base, base + 0x2000)],
                cancel: Arc::clone(&cancel),
            }],
            Vec::new(),
            u64::MAX,
        );
        let overlap = [(base, base + 0x1000)];
        let adjacent = [(base + 0x1000, base + 0x2000)];
        complete(); // Keep first-use Metal setup outside the timed section.
        let start = Instant::now();
        let outcome = drain_held_cpu_writes_with_timeout(&overlap, Duration::from_millis(20));
        let elapsed = start.elapsed();
        let remaining = pending_cpu_write_token(&adjacent);
        let stale = pending_cpu_write_token(&overlap);
        finish_pending(&[id]);

        eprintln!("held drain elapsed: {elapsed:?}");
        assert_eq!(outcome, DrainOutcome::TimedOutCancelled);
        assert!(cancel.is_cancelled(base, base + 4));
        assert!(!cancel.is_cancelled(base + 0x1000, base + 0x1004));
        assert!(remaining.is_some());
        assert!(stale.is_none());
        // Allow slow test hosts ample margin while catching the nested 2 s wait.
        assert!(elapsed < Duration::from_secs(1), "held drain took {elapsed:?}");
    }

    #[test]
    fn cancel_overlapping_cpu_writes_prunes_held_and_pending() {
        let base = 0x5000_0000usize;
        let held_cancel = Arc::new(CpuWriteCancel::new());
        let held_id = record_held_cpu_writes(vec![(base, base + 0x2000)], Arc::clone(&held_cancel));
        let pend_cancel = Arc::new(CpuWriteCancel::new());
        let pend_id = record_pending(
            Vec::new(),
            vec![PendingCpuWrite {
                ranges: vec![(base + 0x1000, base + 0x3000)],
                cancel: Arc::clone(&pend_cancel),
            }],
            Vec::new(),
            42,
        );
        assert!(has_held_cpu_write_overlap(&[(base + 0x500, base + 0x600)]));
        assert_eq!(pending_cpu_write_token(&[(base + 0x1500, base + 0x1600)]), Some(42));

        // Cancel middle [base+0x1000, base+0x2000): held retains [base, base+0x1000),
        // pending retains [base+0x2000, base+0x3000).
        cancel_overlapping_cpu_writes(&[(base + 0x1000, base + 0x2000)]);
        assert!(held_cancel.is_cancelled(base + 0x1000, base + 0x1100));
        assert!(pend_cancel.is_cancelled(base + 0x1000, base + 0x1100));
        assert!(!has_held_cpu_write_overlap(&[(base + 0x1000, base + 0x2000)]));
        assert!(has_held_cpu_write_overlap(&[(base, base + 0x1000)]));
        assert_eq!(pending_cpu_write_token(&[(base + 0x1000, base + 0x2000)]), None);
        assert_eq!(pending_cpu_write_token(&[(base + 0x2000, base + 0x3000)]), Some(42));

        // Clean up test entries.
        finish_held_cpu_writes(&[held_id]);
        finish_pending(&[pend_id]);
    }

    #[test]
    fn cpu_write_drain_defaults_off_and_skips_held_registration() {
        if std::env::var_os("HAYT_CPU_WRITE_DRAIN").is_none() {
            assert!(!cpu_write_drain_on());
            let seg = Arc::new(Segment::default());
            let hs = HeldSegment::new(1, Lane::Graphics, seg);
            assert_eq!(hs.held_cpu_id, 0);
            assert!(hs.cpu_cancel.is_none());
        }
    }
}
