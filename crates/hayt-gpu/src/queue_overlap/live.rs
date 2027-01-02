//! Feeds the book from the Metal queue (`crate::metal::queue`) and writes the file. The title's threads only add what
//! they did to a list; a thread of its own does the rest four times a second.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

use hayt_metal_bridge::bridge::{QueueOverlapArgs, text};

use super::report::{MOST, Report};
use super::{Book, Event, Frame, Lane, Node, Row};
use crate::list::metal::Segment;
use crate::metal::Metal;
use crate::metal::queue::packets::Mark;
use crate::queue::Written;

/// Cleared where the library gives no times (no Metal 4 command path): no work is numbered then.
pub(crate) static ON: AtomicBool = AtomicBool::new(true);
/// Whether what the title submits is noted for the book: in tests alone, as `crate::switch_in_play` needs none of it.
const BOOK: bool = cfg!(test);
static EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());
static NODES: AtomicU32 = AtomicU32::new(1);
static SUBMISSIONS: AtomicU32 = AtomicU32::new(1);
/// Nobody takes them (a test): no more are kept.
const EVENTS_MOST: usize = 1 << 17;
/// What may stand in the file from earlier runs when a new one starts.
const KEPT: u64 = 40 * 1024;

fn clock() -> u64 {
    static FROM: OnceLock<Instant> = OnceLock::new();
    FROM.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

fn note(event: Event) {
    if BOOK && ON.load(Ordering::Relaxed) {
        let mut events = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
        if events.len() < EVENTS_MOST {
            events.push(event);
        }
    }
}

/// The lane of a queue of this type (0: graphics, 2: compute, 3: copy).
pub(crate) fn lane(kind: u32) -> Lane {
    if kind == 0 { Lane::Graphics } else { Lane::Compute }
}

/// The title submitted `segment` to `queue`: its number.
pub(crate) fn submitted(queue: usize, lane: Lane, segment: &Segment) -> Node {
    #[cfg(not(test))]
    crate::switch_in_play::live::start();
    if !ON.load(Ordering::Relaxed) {
        return 0;
    }
    let node = super::node(NODES.fetch_add(1, Ordering::Relaxed), lane);
    if !BOOK {
        return node;
    }
    note(Event::Submitted {
        node,
        queue,
        lane,
        frame: presented() + 1,
        at: clock(),
        commands: !segment.stream.is_empty(),
        waits: segment.waits.clone(),
        writes: segment
            .after
            .iter()
            .map(|&(at, what, bytes)| (at, bytes, if let Written::Value(v) = what { Some(v) } else { None }))
            .collect(),
    });
    node
}

#[cfg(not(test))]
use crate::queue::presented;
/// Tests present no frames: they count them here.
#[cfg(test)]
pub(crate) static FRAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(test)]
fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

pub(crate) fn ran(node: Node) {
    note(Event::Ran(node));
}

pub(crate) fn signal(queue: usize, fence: usize, value: u64) {
    note(Event::Signal { queue, fence, value });
}

pub(crate) fn fence_wait(queue: usize, fence: usize, value: u64) {
    note(Event::FenceWait { queue, fence, value });
}

/// The next submission of this thread has the pieces `marks` name; its number. They live until it is encoded.
pub(crate) fn sending(m: &Metal, marks: &[Mark]) -> u32 {
    if !ON.load(Ordering::Relaxed) {
        return 0;
    }
    let id = SUBMISSIONS.fetch_add(1, Ordering::Relaxed);
    crate::switch_in_play::live::sent(id);
    if BOOK {
        let mut nodes: Vec<Node> = marks.iter().map(|m| m.node).filter(|&n| n != 0).collect();
        nodes.dedup();
        note(Event::Sent { id, nodes });
    }
    let mut a = QueueOverlapArgs { id: u64::from(id), ..QueueOverlapArgs::new(0, marks.as_ptr() as u64, marks.len() as u64) };
    // SAFETY: the entry's struct; the library reads the marks only while it encodes the submission that follows.
    unsafe { m.queue_overlap(&mut a) };
    id
}

pub(crate) fn failed(id: u32) {
    crate::switch_in_play::live::failed(id);
    note(Event::Failed(id));
}

/// What a run has gathered.
pub(crate) struct Collector {
    book: Book,
    rows: Vec<Row>,
    /// The library's clock less ours, from the call that took the least time.
    apart: Option<(u64, i64)>,
}

impl Collector {
    pub(crate) fn new() -> Self {
        Collector { book: Book::default(), rows: vec![Row::default(); 8192], apart: None }
    }

    /// Takes what came since: the frames that are done, and how many times were lost.
    pub(crate) fn take(&mut self, m: &Metal) -> (Vec<Frame>, u64) {
        // In this order: whatever belongs to a presented frame or a time has been noted before it.
        let presented = presented();
        let mut lost = 0;
        loop {
            let mut a = QueueOverlapArgs::new(1, self.rows.as_mut_ptr() as u64, self.rows.len() as u64);
            let before = clock();
            // SAFETY: the entry's struct; `rows` has room for `count` rows.
            unsafe { m.queue_overlap(&mut a) };
            let took = clock() - before;
            if self.apart.is_none_or(|(best, _)| took < best) {
                self.apart = Some((took, a.now as i64 - (before + took / 2) as i64));
            }
            lost += a.lost;
            self.book.rows(&self.rows[..a.count as usize]);
            if (a.count as usize) < self.rows.len() {
                break;
            }
        }
        let apart = self.apart.map_or(0, |(_, a)| a);
        let events = std::mem::take(&mut *EVENTS.lock().unwrap_or_else(|e| e.into_inner()));
        for mut event in events {
            if let Event::Submitted { at, .. } = &mut event {
                *at = at.saturating_add_signed(apart);
            }
            self.book.event(event);
        }
        (self.book.close(presented, clock().saturating_add_signed(apart)), lost)
    }
}

/// The chip and the macOS version, if the library gives times here.
pub(crate) fn about(m: &Metal) -> Result<String, String> {
    let mut a = QueueOverlapArgs::new(2, 0, 0);
    // SAFETY: the entry's struct.
    unsafe { m.queue_overlap(&mut a) };
    let about = text(&a.text);
    if a.ok != 0 { Ok(about) } else { Err(about) }
}

/// Opens the file in `folder` (a folder of macOS; `None`: the fixed one): how many bytes of earlier runs it holds.
pub(crate) fn open(m: &Metal, folder: Option<&std::ffi::CStr>) -> Option<u64> {
    let mut a = QueueOverlapArgs::new(3, folder.map_or(0, |f| f.as_ptr() as u64), KEPT);
    // SAFETY: the entry's struct; the folder's name outlives the call.
    unsafe { m.queue_overlap(&mut a) };
    (a.ok != 0).then_some(a.count)
}

/// Adds `lines` to the file.
pub(crate) fn write(m: &Metal, lines: &str) -> bool {
    let mut a = QueueOverlapArgs::new(4, lines.as_ptr() as u64, lines.len() as u64);
    // SAFETY: the entry's struct; the text outlives the call.
    unsafe { m.queue_overlap(&mut a) };
    a.ok != 0
}

/// Starts the thread. Nothing but a test does in this branch.
pub(crate) fn start() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("hayt queue overlap".into()).spawn(|| {
            let Some(m) = crate::metal::metal() else { return };
            let stop = || {
                ON.store(false, Ordering::Relaxed);
                EVENTS.lock().unwrap_or_else(|e| e.into_inner()).clear();
            };
            let about = match about(m) {
                Ok(about) => about,
                Err(about) => {
                    tracing::warn!(about, "queue overlap: no GPU times without the Metal 4 command path; nothing is measured");
                    return stop();
                }
            };
            let Some(bytes) = open(m, None) else {
                tracing::warn!("queue overlap: ~/Library/Logs/Hayt/queue-overlap.txt cannot be written; nothing is measured");
                return stop();
            };
            let (mut report, top) = Report::new(&format!("{about}, Hayt {}", version()), clock(), bytes as usize);
            tracing::info!("queue overlap: measuring; the numbers go to ~/Library/Logs/Hayt/queue-overlap.txt every 10 s (at most {} KB)", MOST / 1024);
            let mut said = !write(m, &top);
            let mut collector = Collector::new();
            loop {
                crate::pause::sleep(Duration::from_millis(250));
                let (frames, lost) = collector.take(m);
                frames.into_iter().for_each(|f| report.add(f));
                report.lost(lost);
                if let Some(lines) = report.lines(clock())
                    && !write(m, &lines)
                    && !std::mem::replace(&mut said, true)
                {
                    tracing::warn!("queue overlap: the file could not be written");
                }
            }
        });
    });
}

/// Hayt's version, with the commit it was built from where the build knew it.
pub(crate) fn version() -> String {
    let version = env!("CARGO_PKG_VERSION");
    match option_env!("HAYT_QUEUE_OVERLAP_COMMIT") {
        Some(commit) if !commit.is_empty() => format!("{version} ({commit})"),
        _ => version.into(),
    }
}
