use super::*;

const G: usize = 10;
const C1: usize = 21;
const C2: usize = 22;

fn lane(queue: usize) -> Lane {
    if queue == G { Lane::Graphics } else { Lane::Compute }
}

fn work(node: Node, queue: usize, ready: u64, ns: u64, after: &[Node]) -> Work {
    Work { node, queue, lane: lane(queue), ready, ns, after: after.to_vec() }
}

fn spans(placed: &[Placed]) -> Vec<(Node, u64, u64)> {
    let mut all: Vec<_> = placed.iter().map(|p| (p.node, p.start, p.end)).collect();
    all.sort_unstable();
    all
}

#[test]
fn independent_queues_share_the_time() {
    let w = [work(1, G, 0, 10, &[]), work(2, C1, 0, 4, &[]), work(3, G, 0, 5, &[])];
    let placed = Lanes::default().place(&w);
    assert_eq!(spans(&placed), [(1, 0, 10), (2, 0, 4), (3, 10, 15)]);
    assert_eq!(split(&placed, &placed), Split { beside: 4, ..Split::default() });
    assert_eq!(longest_chain(&w), 15);
}

#[test]
fn two_compute_queues_take_turns_on_their_one_lane() {
    let w = [work(1, G, 0, 10, &[]), work(2, C1, 0, 4, &[]), work(3, C2, 0, 5, &[])];
    let placed = Lanes::default().place(&w);
    assert_eq!(spans(&placed), [(1, 0, 10), (2, 0, 4), (3, 4, 9)]);
    assert_eq!(split(&placed, &placed).beside, 9);
}

#[test]
fn a_chain_through_both_lanes_gains_nothing() {
    let w = [work(1, G, 0, 10, &[]), work(2, C1, 0, 4, &[1]), work(3, G, 0, 5, &[2])];
    let placed = Lanes::default().place(&w);
    assert_eq!(spans(&placed), [(1, 0, 10), (2, 10, 14), (3, 14, 19)]);
    assert_eq!(split(&placed, &placed), Split { graphics_waited: 4, ..Split::default() });
    assert_eq!(longest_chain(&w), 19);
}

#[test]
fn compute_that_waited_for_the_last_graphics_piece_runs_alone() {
    let w = [work(1, G, 0, 10, &[]), work(2, C1, 0, 4, &[1])];
    let placed = Lanes::default().place(&w);
    assert_eq!(split(&placed, &placed), Split { compute_waited: 4, ..Split::default() });
}

#[test]
fn compute_behind_one_graphics_piece_runs_beside_the_next() {
    // 2 waits for 1 and nothing waits for 2: it goes beside 3, and its last 3 find no graphics work any more.
    let w = [work(1, G, 0, 10, &[]), work(2, C1, 0, 8, &[1]), work(3, G, 0, 5, &[])];
    let placed = Lanes::default().place(&w);
    assert_eq!(spans(&placed), [(1, 0, 10), (2, 10, 18), (3, 10, 15)]);
    assert_eq!(split(&placed, &placed), Split { beside: 5, compute_waited: 3, ..Split::default() });
    assert_eq!(longest_chain(&w), 18);
}

#[test]
fn nothing_starts_before_the_title_submitted_it() {
    let w = [work(1, C1, 0, 4, &[]), work(2, G, 6, 5, &[])];
    let placed = Lanes::default().place(&w);
    assert_eq!(spans(&placed), [(1, 0, 4), (2, 6, 11)]);
    assert_eq!(split(&placed, &placed), Split { nothing: 4, ..Split::default() });
}

/// A wait through a piece with no work of its own (a list that only writes a value) is still a wait.
#[test]
fn a_piece_without_work_passes_its_wait_on() {
    let w = [work(1, C1, 0, 7, &[]), work(2, G, 0, 0, &[1]), work(3, G, 0, 5, &[])];
    let placed = Lanes::default().place(&w);
    assert_eq!(spans(&placed), [(1, 0, 7), (2, 7, 7), (3, 7, 12)]);
    assert_eq!(split(&placed, &placed), Split { graphics_waited: 7, ..Split::default() });
}

/// A blocked compute queue does not keep the others from the lane, whatever order they really ran in.
#[test]
fn a_waiting_queue_lets_another_one_go_first() {
    let w = [work(1, G, 0, 10, &[]), work(2, C1, 0, 3, &[1]), work(3, C2, 0, 4, &[])];
    let placed = Lanes::default().place(&w);
    assert_eq!(spans(&placed), [(1, 0, 10), (2, 10, 13), (3, 0, 4)]);
}

#[test]
fn the_next_frames_compute_runs_beside_this_frames_graphics() {
    let mut lanes = Lanes::default();
    let first = lanes.place(&[work(1, G, 0, 10, &[])]);
    let second = lanes.place(&[work(2, C1, 3, 4, &[]), work(3, G, 3, 5, &[2])]);
    assert_eq!(spans(&second), [(2, 3, 7), (3, 10, 15)]);
    let all: Vec<_> = first.iter().chain(&second).copied().collect();
    assert_eq!(split(&second, &all).beside, 4);
}

// The book: from what was submitted and timed to a frame's numbers.

fn wait(address: u64, reference: u64) -> ValueWait {
    ValueWait { address, bytes: 8, comparison: 7, reference, mask: u64::MAX }
}

struct Title {
    book: Book,
    clock: u64,
    encoder: u32,
}

impl Title {
    fn new() -> Self {
        Title { book: Book::default(), clock: 1000, encoder: 0 }
    }

    fn submit(&mut self, node: Node, queue: usize, frame: u64, waits: &[ValueWait], writes: &[(u64, u64)]) {
        self.book.event(Event::Submitted {
            node,
            queue,
            lane: lane(queue),
            frame,
            at: 0,
            commands: true,
            waits: waits.to_vec(),
            writes: writes.iter().map(|&(a, v)| (a, 8, Some(v))).collect(),
        });
    }

    /// The pieces run in this order, one encoder each with this kind and time, in submission `id`.
    fn run(&mut self, id: u32, nodes: &[(Node, usize, u64)]) {
        for n in nodes {
            self.book.event(Event::Ran(n.0));
        }
        self.book.event(Event::Sent { id, nodes: nodes.iter().map(|n| n.0).collect() });
        let start = self.clock;
        for &(node, kind, ns) in nodes {
            self.time(id, &[(node, 1)], kind, self.clock, self.clock + ns);
            self.clock += ns;
        }
        self.book.rows(&[Row { start, end: self.clock, submission: id, kind: BUFFER, ops: 1, ..Row::default() }]);
    }

    fn time(&mut self, id: u32, nodes: &[(Node, u32)], kind: usize, start: u64, end: u64) {
        self.encoder += 1;
        for &(node, ops) in nodes {
            self.book.rows(&[Row { start, end, submission: id, encoder: self.encoder, node, kind: kind as u32, ops, spare: 0 }]);
        }
    }

    fn over(&mut self, id: u32, of: u32) {
        self.book.rows(&[Row { submission: id, kind: BUFFER, ops: of, ..Row::default() }]);
    }

    fn frames(&mut self, presented: u64) -> Vec<Frame> {
        self.book.close(presented, 0)
    }
}

/// The title's pattern: a compute list waits for a value graphics writes at its end, graphics later waits for the
/// compute list's. What lies between them on the graphics queue is what compute can run beside.
#[test]
fn waits_on_memory_values_become_the_order_between_the_lanes() {
    let mut t = Title::new();
    t.submit(1, G, 1, &[], &[(0x100, 1)]);
    t.submit(2, C1, 1, &[wait(0x100, 1)], &[(0x200, 1)]);
    t.submit(3, G, 1, &[], &[]);
    t.submit(4, G, 1, &[wait(0x200, 1)], &[]);
    t.run(1, &[(1, RENDER, 10), (2, COMPUTE, 8), (3, RENDER, 5), (4, COMPUTE, 2)]);
    t.submit(5, G, 2, &[], &[]);
    t.run(2, &[(5, RENDER, 1)]);
    assert!(t.frames(0).is_empty(), "nothing was presented");
    let f = t.frames(2)[0];
    assert_eq!((f.number, f.pieces, f.serial()), (1, 4, 25));
    assert_eq!(f.queue, [17, 8]);
    assert_eq!(f.graphics_kind, [2, 15, 0]);
    assert_eq!(f.timed, Split { beside: 5, graphics_waited: 3, ..Split::default() });
    assert_eq!(f.at_once, f.timed);
    assert_eq!(f.chain, 10 + 8 + 2);
    assert_eq!((f.really_beside, f.untimed, f.missing, f.outside), (0, 0, 0, 0));
}

/// The value that met a wait is the one since which it holds, not the last one written, nor an older frame's.
#[test]
fn a_wait_names_the_write_it_was_met_by() {
    let mut t = Title::new();
    t.submit(1, G, 1, &[], &[(0x100, 1)]);
    t.submit(2, G, 1, &[], &[(0x100, 2)]);
    t.submit(3, G, 1, &[], &[(0x100, 3)]);
    t.submit(4, C1, 1, &[wait(0x100, 2)], &[]);
    t.run(1, &[(1, RENDER, 10), (2, RENDER, 10), (3, RENDER, 10), (4, COMPUTE, 10)]);
    let _ = t.frames(1);
    t.submit(5, G, 2, &[], &[]);
    t.run(2, &[(5, RENDER, 1)]);
    let f = t.frames(2)[0];
    assert_eq!(f.chain, 30, "4 follows 2, beside 3");
    assert_eq!(f.timed.beside, 10);
}

#[test]
fn a_fence_orders_queues_as_a_value_does() {
    let mut t = Title::new();
    t.submit(1, G, 1, &[], &[]);
    t.book.event(Event::Signal { queue: G, fence: 7, value: 1 });
    t.submit(2, G, 1, &[], &[]);
    t.book.event(Event::FenceWait { queue: C1, fence: 7, value: 1 });
    t.submit(3, C1, 1, &[], &[]);
    t.run(1, &[(1, RENDER, 10), (2, RENDER, 4), (3, COMPUTE, 6)]);
    t.submit(4, G, 2, &[], &[]);
    t.run(2, &[(4, RENDER, 1)]);
    let f = t.frames(2)[0];
    assert_eq!(f.chain, 16);
    // Beside 2, and then beside the next frame's first piece.
    assert_eq!(f.timed, Split { beside: 5, compute_waited: 1, ..Split::default() });
    assert_eq!(f.at_once, Split { beside: 4, compute_waited: 2, ..Split::default() });
}

/// A wait for a value no GPU work of the title wrote (its CPU did) orders nothing, and is counted.
#[test]
fn a_wait_met_from_outside_is_counted() {
    let mut t = Title::new();
    t.submit(1, C1, 1, &[wait(0x900, 1)], &[]);
    t.run(1, &[(1, COMPUTE, 3)]);
    t.submit(2, G, 2, &[], &[]);
    t.run(2, &[(2, RENDER, 1)]);
    assert_eq!(t.frames(2)[0].outside, 1);
}

/// Render passes of one queue overlap on the GPU: each moment counts once. Hayt's own work counts for no queue.
#[test]
fn overlapping_encoders_count_every_moment_once() {
    let mut t = Title::new();
    t.submit(1, G, 1, &[], &[]);
    t.submit(2, G, 1, &[], &[]);
    for n in [1, 2] {
        t.book.event(Event::Ran(n));
    }
    t.book.event(Event::Sent { id: 1, nodes: vec![1, 2] });
    t.time(1, &[(0, 3)], COMPUTE, 90, 100);
    t.time(1, &[(1, 1)], RENDER, 100, 120);
    t.time(1, &[(2, 1)], RENDER, 105, 130);
    t.book.rows(&[Row { start: 88, end: 133, submission: 1, kind: BUFFER, ops: 1, ..Row::default() }]);
    t.submit(3, G, 2, &[], &[]);
    t.run(2, &[(3, RENDER, 1)]);
    let f = t.frames(2)[0];
    assert_eq!((f.serial(), f.own, f.rest), (30, 10, 5));
}

/// Compute of two queues in one encoder: its one time is split by commands, and said to be.
#[test]
fn an_encoder_shared_by_two_queues_is_split_by_commands() {
    let mut t = Title::new();
    t.submit(1, G, 1, &[], &[]);
    t.submit(2, C1, 1, &[], &[]);
    for n in [1, 2] {
        t.book.event(Event::Ran(n));
    }
    t.book.event(Event::Sent { id: 1, nodes: vec![1, 2] });
    t.time(1, &[(1, 3), (2, 1)], COMPUTE, 100, 140);
    t.over(1, 1);
    t.submit(3, G, 2, &[], &[]);
    t.run(2, &[(3, RENDER, 1)]);
    let f = t.frames(2)[0];
    assert_eq!((f.queue, f.shared), ([30, 10], 40));
}

/// Were the queues ever run side by side, the times would say so.
#[test]
fn encoders_of_two_queues_at_the_same_time_are_seen() {
    let mut t = Title::new();
    t.submit(1, G, 1, &[], &[]);
    t.submit(2, C1, 1, &[], &[]);
    for n in [1, 2] {
        t.book.event(Event::Ran(n));
    }
    t.book.event(Event::Sent { id: 1, nodes: vec![1, 2] });
    t.time(1, &[(1, 1)], RENDER, 100, 140);
    t.time(1, &[(2, 1)], COMPUTE, 125, 150);
    t.over(1, 1);
    t.submit(3, G, 2, &[], &[]);
    t.run(2, &[(3, RENDER, 1)]);
    let f = t.frames(2)[0];
    assert_eq!((f.really_beside, f.serial()), (15, 50));
}

/// A frame waits for all command buffers of its submissions; the frame behind it may be in flight meanwhile.
#[test]
fn two_frames_in_flight_come_out_in_order() {
    let mut t = Title::new();
    t.submit(1, G, 1, &[], &[]);
    t.submit(2, G, 2, &[], &[]);
    for n in [1, 2] {
        t.book.event(Event::Ran(n));
    }
    t.book.event(Event::Sent { id: 1, nodes: vec![1] });
    t.book.event(Event::Sent { id: 2, nodes: vec![2] });
    t.time(2, &[(2, 1)], RENDER, 30, 37);
    t.over(2, 1);
    t.time(1, &[(1, 1)], RENDER, 20, 30);
    t.over(1, 2);
    assert!(t.frames(2).is_empty(), "a command buffer of frame 1 is still out");
    t.time(1, &[(1, 1)], RENDER, 10, 20);
    t.over(1, 0);
    t.submit(3, G, 3, &[], &[]);
    t.run(3, &[(3, RENDER, 1)]);
    let f = t.frames(3);
    assert_eq!(f.iter().map(|f| (f.number, f.serial())).collect::<Vec<_>>(), [(1, 20), (2, 7)]);
}

#[test]
fn times_that_never_come_are_counted_not_hidden() {
    let mut t = Title::new();
    t.submit(1, G, 1, &[], &[]);
    t.submit(2, G, 1, &[], &[]);
    t.submit(3, C1, 1, &[], &[]);
    t.run(1, &[(1, RENDER, 10)]);
    // 2 was encoded with no room for a time mark, 3's submission never comes back.
    for n in [2, 3] {
        t.book.event(Event::Ran(n));
    }
    t.book.event(Event::Sent { id: 2, nodes: vec![2] });
    t.time(2, &[(2, 1)], RENDER, 0, 0);
    t.over(2, 1);
    t.book.event(Event::Sent { id: 3, nodes: vec![3] });
    t.submit(4, G, 2, &[], &[]);
    t.run(4, &[(4, RENDER, 1)]);
    assert!(t.book.close(2, 0).is_empty());
    let f = t.book.close(2, 10_000_000_000)[0];
    assert_eq!((f.number, f.serial(), f.untimed, f.missing), (1, 10, 1, 1));
}

/// Submissions that are lost together are given up together: the frames behind them have their times.
#[test]
fn many_lost_submissions_are_waited_for_once() {
    let mut t = Title::new();
    for f in 1..=10u32 {
        t.submit(f, G, f.into(), &[], &[]);
        t.book.event(Event::Ran(f));
        t.book.event(Event::Sent { id: f, nodes: vec![f] });
    }
    for f in 11..=13u32 {
        t.submit(f, G, f.into(), &[], &[]);
        t.run(f, &[(f, RENDER, 10)]);
    }
    assert!(t.book.close(13, 0).is_empty());
    let f = t.book.close(13, 7_000_000_000);
    assert_eq!(f.iter().map(|f| f.missing).collect::<Vec<_>>(), [vec![1; 10], vec![0; 2]].concat());
    assert_eq!(f[11].serial(), 10);
}

/// An hour of frames leaves nothing behind.
#[test]
fn the_book_forgets_what_is_done() {
    let mut t = Title::new();
    for f in 1..=500u64 {
        let n = f as Node * 3;
        t.submit(n, G, f, &[], &[(0x100, f)]);
        t.submit(n + 1, C1, f, &[wait(0x100, f)], &[(0x200, f)]);
        t.submit(n + 2, G, f, &[wait(0x200, f)], &[]);
        t.run(f as u32, &[(n, RENDER, 10), (n + 1, COMPUTE, 5), (n + 2, RENDER, 5)]);
        t.frames(f);
    }
    assert!(t.book.pieces.len() < 20, "{}", t.book.pieces.len());
    assert!(t.book.submissions.is_empty());
    assert!(t.book.lanes.ended.len() < 20 && t.book.placed.len() < 3);
}

/// What the counter's own thread has to do for a frame of 300 pieces on five queues.
#[test]
#[ignore = "release-mode CPU timing"]
fn a_large_frame_is_worked_out_quickly() {
    let mut t = Title::new();
    let begun = std::time::Instant::now();
    for f in 1..=600u64 {
        let first = f as Node * 300;
        let pieces: Vec<(Node, usize, u64)> = (0..300)
            .map(|i| if i % 3 == 0 { (first + i, COMPUTE, 20) } else { (first + i, RENDER, 40) })
            .collect();
        for (i, &(n, kind, _)) in pieces.iter().enumerate() {
            let i = i as u64;
            let queue = if kind == COMPUTE { C1 + (i as usize / 3) % 4 } else { G };
            let waits = if i > 2 { vec![wait(0x1000 + (i - 2) * 8, f)] } else { Vec::new() };
            t.submit(n, queue, f, &waits, &[(0x1000 + i * 8, f)]);
        }
        t.run(f as u32, &pieces);
        t.frames(f);
    }
    println!("{:.0} us a frame", begun.elapsed().as_micros() as f64 / 600.0);
}
