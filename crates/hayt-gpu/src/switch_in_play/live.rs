//! Switches the variants at the title's presents and writes the file. The title's threads only count and add to a
//! list; a thread of its own does the rest four times a second.

use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, Once, OnceLock};
use std::time::{Duration, Instant};

use hayt_metal_bridge::bridge::QueueOverlapArgs;

use super::report::{self, Input};
use super::stats::{self, Turn};
use super::times::{Book, Note};
use super::{BITS, FILMS, Facts, Judge, Judged, SKIPS, Schedule, TIMING, Timing, UPDATES, UPSCALES, VARIANTS, WHYS};
use crate::metal::Metal;
use crate::queue_overlap::{Row, live as overlap};

/// Set once the thread runs: nothing is noted and nothing switched without it.
static RUNS: AtomicBool = AtomicBool::new(false);
static NOTES: Mutex<Vec<Note>> = Mutex::new(Vec::new());
static PLAY: Mutex<Option<Play>> = Mutex::new(None);
/// The frame whose work the submissions are now: the one behind the last present handed to the bridge.
static FRAME: AtomicU64 = AtomicU64::new(1);
/// Compute pipelines by their handles in the bridge: the start of their program's hash.
static PROGRAMS: Mutex<Option<HashMap<u64, String>>> = Mutex::new(None);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn clock() -> u64 {
    static FROM: OnceLock<Instant> = OnceLock::new();
    FROM.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

fn note(n: Note) {
    if RUNS.load(Ordering::Relaxed) {
        lock(&NOTES).push(n);
    }
}

/// The title's presents, and what follows from them.
struct Play {
    schedule: Schedule,
    judge: Judge,
    last: u64,
    /// The counts at the last present: upscales, films, skips, updates, draws.
    seen: [u64; 5],
    /// The turn at work, when it began and the process's processor time then.
    turn: (u32, u64, u64),
    variant: usize,
    counted: u64,
    left: [u64; WHYS.len()],
    again: u32,
}

impl Play {
    fn new(timing: Timing, seed: u64) -> Self {
        Play { schedule: Schedule::new(timing, seed), judge: Judge::default(), last: clock(), seen: [0; 5], turn: (0, 0, 0), variant: 0, counted: 0, left: [0; WHYS.len()], again: 0 }
    }

    fn facts(&mut self) -> Facts {
        let now = [&UPSCALES, &FILMS, &SKIPS, &UPDATES].map(|c| c.load(Ordering::Relaxed));
        let now = [now[0], now[1], now[2], now[3], crate::list::title_draws()];
        let more: [u64; 5] = std::array::from_fn(|i| now[i].saturating_sub(self.seen[i]));
        self.seen = now;
        Facts {
            took: 0,
            upscaled: more[0] > 0,
            film: more[1] > 0,
            skipped: more[2],
            updates: more[3],
            draws: more[4],
            making: crate::pipeline::making(),
            rays: crate::mac_switches::metal_rt(),
        }
    }

    fn presented(&mut self, m: &Metal, frame: u64, mut facts: Facts) {
        let now = clock();
        facts.took = now - std::mem::replace(&mut self.last, now);
        let judged = self.judge.judge(now, &facts);
        let step = self.schedule.present(now, facts.took, judged);
        match judged {
            Judged::Counts => self.counted += u64::from(step.counted.is_some()),
            Judged::Left(why) | Judged::Away(why) => self.left[WHYS.iter().position(|w| w.0 == why).unwrap_or(0)] += 1,
        }
        note(Note::Frame { frame, at: now, took: facts.took, counted: step.counted });
        if self.schedule.turn == self.turn.0 && step.over.is_none() && step.variant == self.variant {
            return;
        }
        let bits = VARIANTS[step.variant].bits;
        BITS.store(bits, Ordering::Relaxed);
        let cpu = tell(m, bits, None);
        if let Some(over) = step.over {
            let part = cpu.saturating_sub(self.turn.2) as f64 / now.saturating_sub(self.turn.1).max(1) as f64;
            note(Note::Over { over, variant: self.variant, cpu: part });
            self.again += u32::from(!over.good);
        }
        self.turn = (self.schedule.turn, now, cpu);
        self.variant = step.variant;
    }
}

/// Tells the bridge how the next submissions go, and the frame counter how much of the test is done. What comes back:
/// the processor time of this process in ns. With [`PLAY`] held.
fn tell(m: &Metal, bits: u32, percent: Option<u32>) -> u64 {
    let mut a = QueueOverlapArgs { id: u64::from(bits), ..QueueOverlapArgs::new(5, 0, percent.map_or(0, |p| u64::from(p) + 1)) };
    // SAFETY: the entry's struct.
    unsafe { m.queue_overlap(&mut a) };
    a.now
}

/// The title presented frame `frame`: on its own thread, before anything of the next one is submitted by it.
pub(crate) fn presented(frame: u64) {
    if RUNS.load(Ordering::Relaxed)
        && let Some(m) = crate::metal::metal()
        && let Some(play) = lock(&PLAY).as_mut()
    {
        let facts = play.facts();
        play.presented(m, frame, facts);
    }
}

/// What is submitted from here on belongs to the frame behind `frame`: in the order of the submissions.
pub(crate) fn behind(frame: u64) {
    FRAME.store(frame + 1, Ordering::Relaxed);
}

pub(crate) fn sent(id: u32) {
    note(Note::Sent { id, frame: FRAME.load(Ordering::Relaxed) });
}

pub(crate) fn failed(id: u32) {
    note(Note::Failed(id));
}

/// A compute pipeline was made of the program `hash`. For the log alone.
pub(crate) fn program(handle: u64, hash: &str) {
    lock(&PROGRAMS).get_or_insert_default().insert(handle, hash.chars().take(16).collect());
}

/// What a run has gathered.
struct Gathered {
    book: Book,
    rows: Vec<Row>,
    turns: Vec<Turn>,
    percent: u32,
    about: String,
    earlier: String,
    folder: u64,
}

impl Gathered {
    fn take(&mut self, m: &Metal) -> bool {
        // In this order: whatever a time belongs to has been noted before it.
        loop {
            let mut a = QueueOverlapArgs::new(1, self.rows.as_mut_ptr() as u64, self.rows.len() as u64);
            // SAFETY: the entry's struct; `rows` has room for `count` rows.
            unsafe { m.queue_overlap(&mut a) };
            self.book.rows(&self.rows[..a.count as usize]);
            if (a.count as usize) < self.rows.len() {
                break;
            }
        }
        for n in std::mem::take(&mut *lock(&NOTES)) {
            self.book.note(n);
        }
        let more = self.book.close(clock());
        let any = !more.is_empty();
        self.turns.extend(more);
        if any {
            self.percent = self.percent.max(stats::percent(&self.turns));
            // (The title's thread changes the bits with this lock held.)
            let _play = lock(&PLAY);
            tell(m, BITS.load(Ordering::Relaxed), Some(self.percent));
        }
        any
    }

    fn write(&self, m: &Metal) -> bool {
        let (counted, left, again) = lock(&PLAY).as_ref().map(|p| (p.counted, p.left, p.again)).unwrap_or_default();
        let text = report::file(&Input {
            about: &self.about,
            now: clock() as f64 / 1e9,
            turns: &self.turns,
            pipes: &self.book.pipes,
            percent: self.percent,
            counted,
            left,
            untimed: self.book.untimed,
            again,
            earlier: &self.earlier,
        });
        let mut a = QueueOverlapArgs { id: self.folder, ..QueueOverlapArgs::new(6, text.as_ptr() as u64, text.len() as u64) };
        // SAFETY: the entry's struct; the text outlives the call.
        unsafe { m.queue_overlap(&mut a) };
        a.ok != 0
    }

    /// Which program each number of the file's table is: for the log alone.
    fn names(&self, m: &Metal) -> String {
        let mut handles = vec![0u64; 16384];
        let mut a = QueueOverlapArgs::new(8, handles.as_mut_ptr() as u64, handles.len() as u64);
        // SAFETY: the entry's struct; `handles` has room for `count` of them.
        unsafe { m.queue_overlap(&mut a) };
        let programs = lock(&PROGRAMS);
        let name = |n: usize| programs.as_ref().and_then(|p| p.get(handles.get(n - 2)?)).map_or("?", String::as_str);
        let ranks = report::ranked(&self.book.pipes);
        let all: Vec<String> = ranks.iter().enumerate().filter(|(_, (n, _))| *n >= 2).map(|(i, (n, _))| format!("#{} {}", i + 1, name(*n))).collect();
        all.join(", ")
    }
}

/// Starts the thread, with the title's first submission.
pub(crate) fn start() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| run(TIMING, None));
}

/// `folder`: of macOS, for the file; `None`: the fixed one.
pub(crate) fn run(timing: Timing, folder: Option<&'static CStr>) {
    let _ = std::thread::Builder::new().name("hayt switch in play".into()).spawn(move || {
        let Some(m) = crate::metal::metal() else { return };
        let about = match overlap::about(m) {
            Ok(about) => about,
            Err(about) => {
                tracing::warn!(about, "switch in play: no GPU times without the Metal 4 command path; nothing is switched");
                return overlap::ON.store(false, Ordering::Relaxed);
            }
        };
        let folder = folder.map_or(0, |f| f.as_ptr() as u64);
        let mut old = vec![0u8; 96 * 1024];
        let mut a = QueueOverlapArgs { id: folder, ..QueueOverlapArgs::new(7, old.as_mut_ptr() as u64, old.len() as u64) };
        // SAFETY: the entry's struct; `old` has room for `count` bytes.
        unsafe { m.queue_overlap(&mut a) };
        old.truncate(a.count as usize);
        let mut g = Gathered {
            book: Book::default(),
            rows: vec![Row::default(); 8192],
            turns: Vec::new(),
            percent: 0,
            about: format!("{about}, Hayt {}", overlap::version()),
            earlier: report::earlier(&String::from_utf8_lossy(&old)).to_owned(),
            folder,
        };
        if !g.write(m) {
            tracing::warn!("switch in play: ~/Library/Logs/Hayt/switch-in-play.txt cannot be written; nothing is switched");
            return overlap::ON.store(false, Ordering::Relaxed);
        }
        let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
        *lock(&PLAY) = Some(Play::new(timing, seed));
        RUNS.store(true, Ordering::Relaxed);
        {
            let _play = lock(&PLAY);
            tell(m, 0, Some(0));
        }
        tracing::info!("switch in play: every {} s the frames go another way once the world is there; what costs how much stands in ~/Library/Logs/Hayt/switch-in-play.txt", timing.turn / 1_000_000_000);
        let (mut written, mut named, mut said) = (Instant::now(), Instant::now(), false);
        loop {
            crate::pause::sleep(Duration::from_millis(250));
            g.take(m);
            // (A test has shorter turns, and is not to wait for its file.)
            if written.elapsed() >= Duration::from_nanos(timing.turn * 5 / 2) {
                written = Instant::now();
                if !g.write(m) && !std::mem::replace(&mut said, true) {
                    tracing::warn!("switch in play: the file could not be written");
                }
            }
            if named.elapsed() >= Duration::from_secs(60) {
                named = Instant::now();
                let names = g.names(m);
                if !names.is_empty() {
                    tracing::info!("switch in play: the compute programs of the file's table, by rank: {names}");
                }
            }
        }
    });
}

/// Tests: a present with facts of their own.
#[cfg(test)]
pub(crate) fn presented_as(frame: u64, facts: Facts) -> u32 {
    behind(frame);
    if let Some(m) = crate::metal::metal()
        && let Some(play) = lock(&PLAY).as_mut()
    {
        play.presented(m, frame, facts);
    }
    BITS.load(Ordering::Relaxed)
}
