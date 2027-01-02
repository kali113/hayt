//! mac: how much of the title's compute work could have run beside its graphics work (measuring only).
//!
//! The title submits to one graphics queue and several compute queues; they all end up in one host queue, one behind
//! the other (`crate::metal::queue`). This module is told what the title submitted (the order on each queue, its waits
//! for memory values, its bottom-of-pipe writes, its fence Signals and Waits, when) and how long each piece took on
//! the GPU, and works out the same pieces with graphics and compute on a lane of their own. Nothing here changes what
//! is submitted. `live` feeds it and writes the text file; this part is plain arithmetic and runs on every host.
//!
//! In this branch its own file is off: `crate::switch_in_play` takes the times and writes another one.
#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap, VecDeque};

use crate::hold::ValueWait;

#[cfg(windows)]
pub(crate) mod live;
pub(crate) mod report;

/// A piece of a title's list as it was submitted (a list is cut where it waits); 0: Hayt's own work.
pub(crate) type Node = u32;

/// The number of a piece on `lane`, the `n`th (from 1 on).
pub(crate) fn node(n: u32, lane: Lane) -> Node {
    n << 1 | lane as u32
}

/// The lane of a piece; `None`: Hayt's own work.
pub(crate) fn lane_of(node: Node) -> Option<Lane> {
    (node != 0).then_some(if node & 1 == 0 { Lane::Graphics } else { Lane::Compute })
}

/// Where a queue's work goes: the graphics queue on one lane, every other queue on the second.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lane {
    Graphics = 0,
    Compute = 1,
}

/// What kind of encoder a time belongs to.
pub(crate) const KINDS: usize = 3;
pub(crate) const COMPUTE: usize = 0;
pub(crate) const RENDER: usize = 1;
pub(crate) const UPSCALE: usize = 2;
/// A row that ends a command buffer: `ops` is how many its submission had (0: more follow).
pub(crate) const BUFFER: u32 = 15;
/// A compute encoder with ray structures in it.
pub(crate) const RAYS: u32 = 3;

/// What the title did, in the order it happened.
#[derive(Clone, Debug)]
pub(crate) enum Event {
    /// A piece came in on `queue` while frame `frame` was made, at `at` ns.
    Submitted {
        node: Node,
        queue: usize,
        lane: Lane,
        frame: u64,
        at: u64,
        /// Whether the GPU gets anything for it.
        commands: bool,
        waits: Vec<ValueWait>,
        /// Its bottom-of-pipe writes: address, bytes, the value where it is known.
        writes: Vec<(u64, usize, Option<u64>)>,
    },
    /// Its waits held: it goes to the host queue behind all that ran before.
    Ran(Node),
    /// Host submission `id` was encoded with these pieces in it.
    Sent { id: u32, nodes: Vec<Node> },
    /// It did not reach the GPU.
    Failed(u32),
    Signal { queue: usize, fence: usize, value: u64 },
    FenceWait { queue: usize, fence: usize, value: u64 },
}

/// The time of one encoder, or of one piece's part in it: rows of one encoder follow each other. As the bridge writes
/// it (`struct qo_row`, bridge/metal/queue-overlap.h). Times in ns; both 0: not timed.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Row {
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) submission: u32,
    pub(crate) encoder: u32,
    pub(crate) node: Node,
    pub(crate) kind: u32,
    pub(crate) ops: u32,
    /// What its commands were: 0 none of the title's dispatches, 1 ray structures, else a compute pipeline's number.
    pub(crate) pipe: u32,
}

/// A piece with its measured time, ready to be placed.
#[derive(Clone, Debug)]
pub(crate) struct Work {
    pub(crate) node: Node,
    pub(crate) queue: usize,
    pub(crate) lane: Lane,
    /// Not before this (ns): when the title submitted it.
    pub(crate) ready: u64,
    pub(crate) ns: u64,
    /// The pieces its waits waited for.
    pub(crate) after: Vec<Node>,
}

/// What a piece's start hung on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Held {
    /// Its lane was busy until then.
    Busy,
    /// The title had not submitted it.
    Submit,
    /// Work of this lane, through a wait or the order of its queue.
    Work(Lane),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Placed {
    pub(crate) node: Node,
    pub(crate) lane: Lane,
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) held: Held,
}

/// Two lanes, filled frame by frame: what one frame leaves running the next one runs beside.
#[derive(Default)]
pub(crate) struct Lanes {
    free: [u64; 2],
    /// When each piece ended, and what its end hung on.
    ended: HashMap<Node, (u64, Held)>,
    queues: HashMap<usize, (u64, Held)>,
}

impl Lanes {
    /// Places `work` (in the order it really ran): each lane takes, of the heads of its queues whose waits are met,
    /// the one that can start first.
    pub(crate) fn place(&mut self, work: &[Work]) -> Vec<Placed> {
        // Each queue's pieces in their order.
        let mut waiting: Vec<(usize, VecDeque<&Work>)> = Vec::new();
        for w in work {
            match waiting.iter_mut().find(|(q, _)| *q == w.queue) {
                Some((_, items)) => items.push_back(w),
                None => waiting.push((w.queue, VecDeque::from([w]))),
            }
        }
        let order: HashMap<Node, usize> = work.iter().enumerate().map(|(i, w)| (w.node, i)).collect();
        let mut placed = Vec::with_capacity(work.len());
        while placed.len() < work.len() {
            let mut best: Option<(u64, usize, usize, Held)> = None;
            let mut first: Option<(usize, usize)> = None;
            for (at, (_, items)) in waiting.iter().enumerate() {
                let Some(head) = items.front() else { continue };
                let turn = order[&head.node];
                if first.is_none_or(|(t, _)| turn < t) {
                    first = Some((turn, at));
                }
                if head.after.iter().any(|n| order.contains_key(n) && !self.ended.contains_key(n)) {
                    continue;
                }
                let (start, held) = self.start(head);
                if best.is_none_or(|(s, t, ..)| (start, turn) < (s, t)) {
                    best = Some((start, turn, at, held));
                }
            }
            // The order they really ran in meets every wait, so one of them can always go; were it not so, that order
            // decides.
            let (at, start, held) = match (best, first) {
                (Some((start, _, at, held)), _) => (at, start, held),
                (None, Some((_, at))) => {
                    let (start, held) = self.start(waiting[at].1[0]);
                    (at, start, held)
                }
                (None, None) => break,
            };
            let Some(w) = waiting[at].1.pop_front() else { break };
            let end = start + w.ns;
            // A piece with no work only passes on what it waited for.
            let source = if w.ns > 0 { Held::Work(w.lane) } else { held };
            if w.ns > 0 {
                self.free[w.lane as usize] = end;
            }
            self.ended.insert(w.node, (end, source));
            self.queues.insert(w.queue, (end, source));
            placed.push(Placed { node: w.node, lane: w.lane, start, end, held });
        }
        placed
    }

    /// When `w` can start, and what that hangs on.
    fn start(&self, w: &Work) -> (u64, Held) {
        let (mut start, mut held) = (w.ready, Held::Submit);
        let before = w.after.iter().filter_map(|n| self.ended.get(n)).chain(self.queues.get(&w.queue));
        for &(end, source) in before {
            // At the same moment, work of the other lane is the better reason: it is what kept the two apart.
            if end > start || (end == start && matches!(source, Held::Work(l) if l != w.lane)) {
                (start, held) = (end, source);
            }
        }
        let free = self.free[w.lane as usize];
        if w.ns > 0 && free > start { (free, Held::Busy) } else { (start, held) }
    }

    /// Forgets the pieces before `node`.
    fn forget(&mut self, node: Node) {
        self.ended.retain(|&n, _| n >= node);
    }
}

/// How compute time of a frame lies to graphics work once placed, in ns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Split {
    /// Graphics work ran at the same time.
    pub(crate) beside: u64,
    /// It did not: graphics waited for compute, compute had waited for graphics, or there was no graphics work to run.
    pub(crate) graphics_waited: u64,
    pub(crate) compute_waited: u64,
    pub(crate) nothing: u64,
}

/// Splits the compute time of `frame` by what `all` (the frames around it, itself included) has on the graphics lane.
pub(crate) fn split(frame: &[Placed], all: &[Placed]) -> Split {
    let mut graphics: Vec<&Placed> = all.iter().filter(|p| p.lane == Lane::Graphics && p.end > p.start).collect();
    graphics.sort_unstable_by_key(|p| p.start);
    let mut s = Split::default();
    for c in frame.iter().filter(|p| p.lane == Lane::Compute && p.end > p.start) {
        let mut at = c.start;
        let mut next = graphics.partition_point(|g| g.end <= at);
        while at < c.end {
            let g = graphics.get(next);
            let alone = g.map_or(c.end, |g| g.start.clamp(at, c.end)) - at;
            if alone > 0 {
                if g.is_some_and(|g| g.held == Held::Work(Lane::Compute)) {
                    s.graphics_waited += alone;
                } else if c.held == Held::Work(Lane::Graphics) {
                    s.compute_waited += alone;
                } else {
                    s.nothing += alone;
                }
                at += alone;
            }
            let Some(g) = g else { break };
            if at < c.end {
                let to = g.end.min(c.end);
                s.beside += to - at;
                at = to;
                next += 1;
            }
        }
    }
    s
}

/// The longest chain of pieces that had to follow each other, in ns: no number of lanes makes the frame shorter.
pub(crate) fn longest_chain(work: &[Work]) -> u64 {
    let mut ends: HashMap<Node, u64> = HashMap::new();
    let mut queues: HashMap<usize, u64> = HashMap::new();
    let mut longest = 0;
    for w in work {
        let before = w.after.iter().filter_map(|n| ends.get(n)).chain(queues.get(&w.queue)).copied().max();
        let end = before.unwrap_or(0) + w.ns;
        ends.insert(w.node, end);
        queues.insert(w.queue, end);
        longest = longest.max(end);
    }
    longest
}

/// One frame's numbers, in ns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Frame {
    pub(crate) number: u64,
    /// By the title's queue, [`Lane`].
    pub(crate) queue: [u64; 2],
    /// The graphics queue's time by kind of encoder.
    pub(crate) graphics_kind: [u64; KINDS],
    /// With the title's submit times, and with the whole frame submitted at once.
    pub(crate) timed: Split,
    pub(crate) at_once: Split,
    pub(crate) chain: u64,
    /// Compute-queue and graphics-queue encoders that really ran at the same time.
    pub(crate) really_beside: u64,
    /// Encoders with work of both kinds of queue in them, their time split by commands.
    pub(crate) shared: u64,
    /// Hayt's own work in the same submissions, in none of the above.
    pub(crate) own: u64,
    /// What Metal says the submissions took, less all encoders' times: nothing known about it.
    pub(crate) rest: u64,
    pub(crate) pieces: u32,
    /// Encoders without a time, pieces that never got a time, waits whose writer is not the title's GPU work.
    pub(crate) untimed: u32,
    pub(crate) missing: u32,
    pub(crate) outside: u32,
}

impl Frame {
    /// What ran: one piece behind the other.
    pub(crate) fn serial(&self) -> u64 {
        self.queue[0] + self.queue[1]
    }
}

struct Piece {
    queue: usize,
    lane: Lane,
    frame: u64,
    at: u64,
    commands: bool,
    /// Its turn in the order the pieces really ran in.
    ran: Option<u64>,
    waits: Vec<ValueWait>,
    fences: Vec<(usize, u64)>,
    writes: Vec<(u64, usize, Option<u64>)>,
    after: Vec<Node>,
    outside: u32,
    /// Its times are here (or given up: `lost`).
    timed: bool,
    lost: bool,
    untimed: u32,
    time: [u64; KINDS],
    shared: u64,
}

#[derive(Default)]
struct Submission {
    nodes: Vec<Node>,
    rows: Vec<Row>,
    /// When its command buffers ended and began.
    whole: Vec<(u64, u64)>,
    /// Command buffers that came back, and how many there are (known with the last).
    back: u32,
    of: u32,
    failed: bool,
    /// Since when it is missed.
    since: Option<u64>,
}

impl Submission {
    fn complete(&self) -> bool {
        self.of > 0 && self.back >= self.of
    }
}

/// How long a frame waits for times that do not come (ns).
const PATIENCE: u64 = 3_000_000_000;
/// How many writes and Signals are looked through for the one that met a wait.
const KEPT: usize = 4096;

/// A bottom-of-pipe write that ran: whose, address, bytes, the value where it is known.
type Wrote = (Node, u64, usize, Option<u64>);

/// Everything known about frames that are not done yet.
#[derive(Default)]
pub(crate) struct Book {
    pieces: HashMap<Node, Piece>,
    /// In the order they were handed to the host queue.
    submissions: BTreeMap<u32, Submission>,
    runs: u64,
    writes: VecDeque<Wrote>,
    signals: VecDeque<(usize, u64, Option<Node>)>,
    last: HashMap<usize, Node>,
    /// Fence Waits of a queue whose next piece has not come yet.
    fences: HashMap<usize, Vec<(usize, u64)>>,
    /// Every moment before this is counted: of encoders that overlap, the one that ends first has it.
    counted: u64,
    /// The same for the command buffers as a whole.
    buffers: u64,
    lanes: Lanes,
    /// Placed frames, the first still without the one behind it.
    placed: VecDeque<(Frame, Vec<Placed>)>,
    /// What belongs to no piece, for the next frame that closes.
    loose: Frame,
}

impl Book {
    pub(crate) fn event(&mut self, event: Event) {
        match event {
            Event::Submitted { node, queue, lane, frame, at, commands, waits, writes } => {
                self.last.insert(queue, node);
                let piece = Piece {
                    queue,
                    lane,
                    frame,
                    at,
                    commands,
                    ran: None,
                    waits,
                    fences: self.fences.remove(&queue).unwrap_or_default(),
                    writes,
                    after: Vec::new(),
                    outside: 0,
                    timed: !commands,
                    lost: false,
                    untimed: 0,
                    time: [0; KINDS],
                    shared: 0,
                };
                self.pieces.insert(node, piece);
            }
            Event::Ran(node) => self.ran(node),
            Event::Sent { id, nodes } => self.submissions.entry(id).or_default().nodes = nodes,
            Event::Failed(id) => self.submissions.entry(id).or_default().failed = true,
            Event::Signal { queue, fence, value } => {
                self.signals.push_back((fence, value, self.last.get(&queue).copied()));
                if self.signals.len() > KEPT {
                    self.signals.pop_front();
                }
            }
            Event::FenceWait { queue, fence, value } => self.fences.entry(queue).or_default().push((fence, value)),
        }
    }

    /// Finds what met the waits of `node`, among what ran before it.
    fn ran(&mut self, node: Node) {
        let Some(mut p) = self.pieces.remove(&node) else { return };
        self.runs += 1;
        p.ran = Some(self.runs);
        for wait in &p.waits {
            match met_by(wait, &self.writes) {
                Some(n) => p.after.push(n),
                None => p.outside += 1,
            }
        }
        for &(fence, value) in &p.fences {
            match self.signals.iter().find(|&&(f, v, _)| f == fence && v >= value) {
                Some(&(.., before)) => p.after.extend(before),
                None => p.outside += 1,
            }
        }
        self.writes.extend(p.writes.iter().map(|&(a, n, v)| (node, a, n, v)));
        while self.writes.len() > KEPT {
            self.writes.pop_front();
        }
        self.pieces.insert(node, p);
    }

    /// Times from the bridge.
    pub(crate) fn rows(&mut self, rows: &[Row]) {
        for row in rows {
            let s = self.submissions.entry(row.submission).or_default();
            if row.kind == BUFFER {
                s.back += 1;
                s.of = s.of.max(row.ops);
                s.whole.push((row.end, row.start));
            } else {
                s.rows.push(*row);
            }
        }
    }

    /// Counts the times of the submissions that are back, in their order; one that does not come back in time is given up.
    fn settle(&mut self, now: u64) {
        // Hayt's own submissions (0) come without an order of their own.
        let (mut rows, mut whole_buffers) = self.submissions.remove(&0).map(|s| (s.rows, s.whole)).unwrap_or_default();
        for s in self.submissions.values_mut().filter(|s| !s.complete()) {
            s.since.get_or_insert(now);
        }
        while let Some(first) = self.submissions.first_entry() {
            let s = first.get();
            let whole = s.complete();
            if !whole && !s.failed && s.since.is_none_or(|since| now.saturating_sub(since) < PATIENCE) {
                break;
            }
            let s = first.remove();
            for n in &s.nodes {
                if let Some(p) = self.pieces.get_mut(n) {
                    p.timed = true;
                    p.lost = !whole;
                }
            }
            rows.extend(s.rows);
            whole_buffers.extend(s.whole);
        }
        let mut encoders: Vec<&[Row]> = rows.chunk_by(|a, b| a.encoder == b.encoder && a.submission == b.submission).collect();
        encoders.sort_by_key(|e| e[0].end);
        whole_buffers.sort_unstable();
        let (mut whole, mut known) = (0, 0);
        for (end, start) in whole_buffers {
            whole += end.saturating_sub(start.max(self.buffers));
            self.buffers = self.buffers.max(end);
        }
        let mut ran: [Vec<(u64, u64)>; 2] = Default::default();
        for e in encoders {
            let (start, end) = (e[0].start, e[0].end);
            let lanes = e.iter().fold([false; 2], |mut l, r| {
                if let Some(p) = self.pieces.get(&r.node) {
                    l[p.lane as usize] = true;
                }
                l
            });
            if end == 0 || end < start {
                for r in e {
                    match self.pieces.get_mut(&r.node) {
                        Some(p) => p.untimed += 1,
                        None => self.loose.untimed += 1,
                    }
                }
                continue;
            }
            match lanes {
                [true, false] => ran[0].push((start, end)),
                [false, true] => ran[1].push((start, end)),
                _ => {}
            }
            let mut left = end.saturating_sub(start.max(self.counted));
            self.counted = self.counted.max(end);
            known += left;
            let mut ops: u64 = e.iter().map(|r| u64::from(r.ops.max(1))).sum();
            for r in e {
                let n = u64::from(r.ops.max(1));
                let part = left * n / ops;
                left -= part;
                ops -= n;
                match self.pieces.get_mut(&r.node) {
                    Some(p) => {
                        p.time[if r.kind == RAYS { COMPUTE } else { (r.kind as usize).min(KINDS - 1) }] += part;
                        p.shared += if lanes == [true; 2] { part } else { 0 };
                    }
                    None => self.loose.own += part,
                }
            }
        }
        self.loose.really_beside += together(&mut ran);
        self.loose.rest += whole.saturating_sub(known);
    }

    /// The frames up to `presented` whose times are here (or that waited long enough for them), in their order; each
    /// comes once the one behind it is placed too. `now`: on the clock of the submit times.
    pub(crate) fn close(&mut self, presented: u64, now: u64) -> Vec<Frame> {
        self.settle(now);
        let mut done = Vec::new();
        while let Some(frame) = self.pieces.values().map(|p| p.frame).min().filter(|&f| f <= presented) {
            let mut nodes: Vec<(u64, Node)> = Vec::new();
            let mut wait = false;
            for (&n, p) in self.pieces.iter().filter(|(_, p)| p.frame == frame) {
                wait |= (p.ran.is_none() || !p.timed) && now.saturating_sub(p.at) < PATIENCE.saturating_mul(2);
                nodes.push((p.ran.unwrap_or(u64::MAX), n));
            }
            if wait {
                break;
            }
            nodes.sort_unstable();
            self.place(frame, &nodes);
            if self.placed.len() > 2 {
                done.extend(self.finished(1));
                self.placed.pop_front();
            } else if self.placed.len() == 2 {
                done.extend(self.finished(0));
            }
        }
        done
    }

    fn place(&mut self, number: u64, nodes: &[(u64, Node)]) {
        let mut f = Frame { number, ..std::mem::take(&mut self.loose) };
        let mut work = Vec::with_capacity(nodes.len());
        for &(_, node) in nodes {
            let Some(p) = self.pieces.remove(&node) else { continue };
            f.pieces += 1;
            f.outside += p.outside;
            f.untimed += p.untimed;
            f.missing += u32::from(p.commands && (p.lost || !p.timed || p.ran.is_none()));
            f.shared += p.shared;
            let ns = p.time.iter().sum();
            f.queue[p.lane as usize] += ns;
            if p.lane == Lane::Graphics {
                f.graphics_kind.iter_mut().zip(p.time).for_each(|(sum, t)| *sum += t);
            }
            work.push(Work { node, queue: p.queue, lane: p.lane, ready: p.at, ns, after: p.after });
        }
        f.chain = longest_chain(&work);
        let placed = self.lanes.place(&work);
        for w in &mut work {
            w.ready = 0;
        }
        let alone = Lanes::default().place(&work);
        f.at_once = split(&alone, &alone);
        self.placed.push_back((f, placed));
        // Waits reach back a few frames at most.
        if let Some(first) = self.placed.front().and_then(|(_, p)| p.iter().map(|p| p.node).min()) {
            self.lanes.forget(first);
        }
    }

    /// Frame `at` of the placed ones, now that its neighbours are there.
    fn finished(&self, at: usize) -> Option<Frame> {
        let (mut f, own) = (self.placed.get(at)?.0, &self.placed[at].1);
        let all: Vec<Placed> = self.placed.iter().flat_map(|(_, p)| p).copied().collect();
        f.timed = split(own, &all);
        Some(f)
    }
}

/// The piece whose write met `wait`: the write since which the value holds, looking back from the last one.
fn met_by(wait: &ValueWait, writes: &VecDeque<Wrote>) -> Option<Node> {
    let mut met = None;
    for &(node, at, bytes, value) in writes.iter().rev().filter(|w| wait.reads(w.1, w.2 as u64)) {
        let whole = at == wait.address && bytes >= usize::from(wait.bytes);
        match value {
            Some(v) if whole && wait.holds_for(v) == Some(true) => met = Some(node),
            _ => break,
        }
    }
    met
}

/// For how long spans of both lists ran at the same time, each moment once.
fn together(ran: &mut [Vec<(u64, u64)>; 2]) -> u64 {
    for list in ran.iter_mut() {
        list.sort_unstable();
        list.dedup_by(|next, last| {
            let joins = next.0 <= last.1;
            if joins {
                last.1 = last.1.max(next.1);
            }
            joins
        });
    }
    let (mut a, mut b, mut sum) = (ran[0].iter().peekable(), ran[1].iter().peekable(), 0);
    while let (Some(x), Some(y)) = (a.peek(), b.peek()) {
        sum += x.1.min(y.1).saturating_sub(x.0.max(y.0));
        if x.1 < y.1 { a.next() } else { b.next() };
    }
    sum
}

#[cfg(test)]
mod tests;
