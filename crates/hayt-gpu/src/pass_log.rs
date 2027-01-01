//! mac: one or a few frames' compute dispatches, copies and clears written to a text file when a tester asks
//! for it (`hayt snap --passes`): what each one is, how big it is, and which memory it reads and writes, so
//! that one can see which passes share memory and who reads what each one makes.
//!
//! Nothing is kept until it is asked for. `hayt run --snap` names a folder (`HAYT_PASS_LOG_DIR`); while it
//! does, every 16th present looks for the file [`TRIGGER`] there. Once it comes, lists recorded from then on
//! note what they record ([`Op`]), the queue hands the notes over as the lists are submitted ([`submitted`]),
//! and after the frames asked for a thread of its own writes the file ([`render`]).
//!
//! The file holds program names and hashes, addresses, sizes and formats: no memory contents, shader code or
//! pictures. Everything here but the folder and the clock is plain std, so its tests run everywhere; what
//! reads the title's bindings is in `crate::list::metal::passes`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

const NAME: &str = "HAYT_PASS_LOG_DIR";

/// What `hayt snap --passes` leaves in the folder: a label and how many frames.
const TRIGGER: &str = "passes.trigger";

/// Presents between two looks at the folder.
const LOOK_EVERY: u64 = 16;

/// Frames lists are recorded with notes before the first frame that is kept: a list recorded earlier and
/// submitted now has none.
const WARM: u32 = 3;

const MOST_FRAMES: u32 = 4;

/// The most operations kept of a log; the rest are counted.
const MOST_OPS: usize = 40_000;

/// The most places named after an arrow.
const MOST_LINKS: usize = 16;

/// What a piece of memory holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum What {
    /// `dimension` as D3D12 counts them: 2, 3 and 4 for 1D, 2D and 3D. `layers`: depth or array size.
    Texture { dimension: u8, width: u32, height: u32, layers: u16, mips: u16, format: u16 },
    /// A view of a buffer (format 0: structured or raw), or a part of one.
    Buffer { format: u16, stride: u32 },
    Constants,
    /// Known by its address alone: its end is a guess.
    Address,
}

/// How an operation uses it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Use {
    Srv,
    /// Unordered access: listed as written; it may be read as well, or only read.
    Uav,
    Cbv,
    Target,
    Depth,
    /// A copy's, clear's, resolve's or upscaler's side.
    Plain,
    /// An indirect call's group counts.
    Args,
}

/// One use of `[start, end)`; `level`: the first mip level of a texture view and how many, if not all.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Access {
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) what: What,
    pub(crate) how: Use,
    pub(crate) level: Option<(u32, u32)>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Kind {
    Dispatch { groups: [u32; 3] },
    /// Up to `max` records at `records`.
    Indirect { records: u64, max: u32 },
    /// Draws one after the other into the same targets.
    Draws { count: u32, programs: Vec<u64> },
    Copy,
    Clear,
    Resolve,
    Upscale,
}

/// Why what an operation reaches is not all known.
pub(crate) const HEAP: u8 = 1;
pub(crate) const HEAP_WRITES: u8 = 2;
pub(crate) const POINTERS: u8 = 4;
pub(crate) const REPLACED: u8 = 8;
pub(crate) const LOST_VIEW: u8 = 16;
pub(crate) const UNREAD: u8 = 32;
const WHY: [(u8, &str); 6] = [
    (HEAP, "heap"),
    (HEAP_WRITES, "heap-writes"),
    (POINTERS, "pointers"),
    (REPLACED, "replaced"),
    (LOST_VIEW, "lost-view"),
    (UNREAD, "no-bindings"),
];

/// One thing a list does.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Op {
    pub(crate) kind: Kind,
    /// The program's hash (a dispatch's), 0 for none.
    pub(crate) program: u64,
    /// Threads in a group.
    pub(crate) threads: [u32; 3],
    pub(crate) reads: Vec<Access>,
    pub(crate) writes: Vec<Access>,
    /// Views a program that picks them from the heap itself may take, guessed from its constants.
    pub(crate) maybe: Vec<Access>,
    /// [`HEAP`] and the others.
    pub(crate) unknown: u8,
}

impl Op {
    pub(crate) fn new(kind: Kind) -> Op {
        Op { kind, program: 0, threads: [0; 3], reads: Vec::new(), writes: Vec::new(), maybe: Vec::new(), unknown: 0 }
    }
}

/// Adds `a` unless it is there.
pub(crate) fn push_once(to: &mut Vec<Access>, a: Access) {
    if !to.contains(&a) {
        to.push(a);
    }
}

/// What a list notes while a log is taken.
#[derive(Default)]
pub(crate) struct Notes {
    pub(crate) ops: Vec<Op>,
    /// What the draws noted last read, to find repeats quickly.
    seen: HashSet<Access>,
}

impl Notes {
    /// One draw of `programs` into `targets`, joined to the draws before it if nothing came between and the
    /// targets are the same. Gives the operation its reads go to ([`Notes::draw_reads`]).
    pub(crate) fn draw(&mut self, targets: Vec<Access>, programs: impl Iterator<Item = u64>, unknown: u8) {
        let same = self.ops.last().is_some_and(|op| matches!(op.kind, Kind::Draws { .. }) && op.writes == targets);
        if !same {
            self.seen.clear();
            let mut op = Op::new(Kind::Draws { count: 0, programs: Vec::new() });
            op.writes = targets;
            self.ops.push(op);
        }
        let Some(op) = self.ops.last_mut() else { return };
        op.unknown |= unknown;
        if let Kind::Draws { count, programs: known } = &mut op.kind {
            *count += 1;
            for p in programs {
                if !known.contains(&p) {
                    known.push(p);
                }
            }
        }
    }

    /// What the draw just noted reads.
    pub(crate) fn draw_reads(&mut self, reads: impl Iterator<Item = Access>) {
        let Some(op) = self.ops.last_mut() else { return };
        for a in reads {
            if self.seen.insert(a) {
                op.reads.push(a);
            }
        }
    }
}

/// A D3D12 resource description's words (56 bytes) at `address`.
pub(crate) fn resource(address: u64, words: &[u32; 14], how: Use) -> Access {
    let wide = |at: usize| u64::from(words[at]) | u64::from(words[at + 1]) << 32;
    let (dimension, width, height) = (words[0], wide(4), words[6]);
    let (layers, mips, format) = (words[7] & 0xffff, words[7] >> 16, words[8]);
    if dimension == 1 {
        return buffer(address, width, 0, 0, how);
    }
    let what = What::Texture {
        dimension: dimension as u8,
        width: width as u32,
        height: height.max(1),
        layers: layers.max(1) as u16,
        mips: mips.max(1) as u16,
        format: format as u16,
    };
    Access { start: address, end: address.saturating_add(texture_bytes(what).max(1)), what, how, level: None }
}

pub(crate) fn buffer(address: u64, bytes: u64, format: u32, stride: u32, how: Use) -> Access {
    Access {
        start: address,
        end: address.saturating_add(bytes.max(1)),
        what: What::Buffer { format: format as u16, stride },
        how,
        level: None,
    }
}

/// The mip levels a view description's words show: `(first, count)`, `None` for all or for a buffer.
pub(crate) fn view_level(desc: &[u32; 10], unordered: bool, mips: u32) -> Option<(u32, u32)> {
    // 2D, 2D array, 3D and cube (shader views only).
    if !matches!(desc[1], 2 | 3 | 4 | 5 | 8 | 9 | 10) {
        return None;
    }
    let level = if unordered { (desc[2], 1) } else { (desc[4], desc[5]) };
    let first = level.0.min(mips.saturating_sub(1));
    let count = level.1.min(mips.saturating_sub(first)).max(1);
    ((first, count) != (0, mips.max(1))).then_some((first, count))
}

/// A texture's bytes with no padding: an estimate, as the title lays it out in tiles.
fn texture_bytes(what: What) -> u64 {
    let What::Texture { dimension, width, height, layers, mips, format } = what else { return 0 };
    let (bytes, block) = crate::resource::element(u32::from(format)).unwrap_or((4, 1));
    let (mut all, mut depth) = (0u64, u64::from(layers));
    let (mut w, mut h) = (u64::from(width), u64::from(height));
    for _ in 0..mips.min(16) {
        let level = w.div_ceil(block) * h.div_ceil(block) * bytes;
        all = all.saturating_add(level.saturating_mul(depth));
        (w, h) = ((w / 2).max(1), (h / 2).max(1));
        if dimension == 4 {
            depth = (depth / 2).max(1);
        }
    }
    all
}

/// One `ExecuteCommandLists`: its queue, the notes of its lists in order (`None` where a list has none).
pub(crate) struct Submission {
    pub(crate) queue: usize,
    /// D3D12's list type: 0 direct, 2 compute, 3 copy.
    pub(crate) kind: u32,
    pub(crate) ops: Vec<Op>,
    /// Pieces of lists recorded before the log was asked for.
    pub(crate) missed: u32,
}

/// What was submitted between two presents.
#[derive(Default)]
pub(crate) struct Frame {
    /// The title's presents before it.
    number: u64,
    submissions: Vec<Submission>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Request {
    label: String,
    frames: u32,
}

/// The trigger's words; anything unexpected gives a safe name and two frames.
fn request(text: &str) -> Request {
    let mut words = text.split_whitespace();
    let label: String = words
        .next()
        .unwrap_or_default()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
        .take(48)
        .collect();
    let frames = words.next().and_then(|n| n.parse().ok()).unwrap_or(2).clamp(1, MOST_FRAMES);
    Request { label: if label.is_empty() { "passes".to_owned() } else { label }, frames }
}

/// Where a log is.
#[derive(Default)]
enum Stage {
    #[default]
    Idle,
    /// Frames still to let by.
    Warm(Request, u32),
    Taking(Request, Vec<Frame>),
}

#[derive(Default)]
struct Log {
    stage: Stage,
    ops: usize,
    dropped: usize,
}

/// A log whose frames are all there.
pub(crate) struct Taken {
    label: String,
    pub(crate) frames: Vec<Frame>,
    dropped: usize,
}

impl Log {
    fn ask(&mut self, r: Request) {
        *self = Log { stage: Stage::Warm(r, WARM), ops: 0, dropped: 0 };
    }

    fn submitted(&mut self, mut s: Submission) {
        let Stage::Taking(_, frames) = &mut self.stage else { return };
        let room = MOST_OPS.saturating_sub(self.ops);
        self.dropped += s.ops.len().saturating_sub(room);
        s.ops.truncate(room);
        self.ops += s.ops.len();
        if let Some(frame) = frames.last_mut() {
            frame.submissions.push(s);
        }
    }

    /// The title presented its frame `number`.
    fn presented(&mut self, number: u64) -> Option<Taken> {
        let fresh = || Frame { number, submissions: Vec::new() };
        match std::mem::take(&mut self.stage) {
            Stage::Idle => {}
            Stage::Warm(r, 0 | 1) => self.stage = Stage::Taking(r, vec![fresh()]),
            Stage::Warm(r, left) => self.stage = Stage::Warm(r, left - 1),
            Stage::Taking(r, mut frames) if frames.len() < r.frames as usize => {
                frames.push(fresh());
                self.stage = Stage::Taking(r, frames);
            }
            Stage::Taking(r, frames) => return Some(Taken { label: r.label, frames, dropped: self.dropped }),
        }
        None
    }

    fn idle(&self) -> bool {
        matches!(self.stage, Stage::Idle)
    }
}

static LOG: Mutex<Log> = Mutex::new(Log { stage: Stage::Idle, ops: 0, dropped: 0 });
static RECORDING: AtomicBool = AtomicBool::new(false);

/// Whether lists note what they record: from the asking until the last frame asked for is over.
pub(crate) fn recording() -> bool {
    RECORDING.load(Ordering::Relaxed)
}

/// The folder as this process opens it: a host path is on drive Z under Wine (Mast is given its own path).
fn folder_of(value: &str, windows: bool) -> Option<PathBuf> {
    let v = value.trim();
    match () {
        () if v.is_empty() => None,
        () if windows && v.starts_with('/') => Some(PathBuf::from(format!("Z:{}", v.replace('/', "\\")))),
        () => Some(PathBuf::from(v)),
    }
}

fn folder() -> Option<&'static Path> {
    static FOLDER: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOLDER
        .get_or_init(|| {
            let folder = folder_of(&std::env::var(NAME).ok()?, cfg!(windows))?;
            tracing::info!("{NAME}: `hayt snap --passes` writes down a frame's passes; nothing is kept until then");
            Some(folder)
        })
        .as_deref()
}

/// A submission's notes.
pub(crate) fn submitted(s: Submission) {
    LOG.lock().unwrap_or_else(|e| e.into_inner()).submitted(s);
}

/// The title presents its frame `number`. `names`: the names of the programs noted, asked for once at the end
/// on a thread of its own; `groups`: what memory holds at an address then.
pub(crate) fn presented(
    number: u64,
    names: impl FnOnce() -> BTreeMap<u64, String> + Send + 'static,
    groups: impl Fn(u64) -> Option<[u32; 3]> + Send + 'static,
) {
    let Some(folder) = folder() else { return };
    if !recording() && !number.is_multiple_of(LOOK_EVERY) {
        return;
    }
    let mut log = LOG.lock().unwrap_or_else(|e| e.into_inner());
    if log.idle() {
        if let Some(r) = asked(folder) {
            tracing::info!(label = r.label, frames = r.frames, "pass log: noting the next frames");
            log.ask(r);
            RECORDING.store(true, Ordering::Relaxed);
        }
        return;
    }
    let Some(taken) = log.presented(number) else { return };
    RECORDING.store(false, Ordering::Relaxed);
    drop(log);
    let write = move || {
        let text = render(&taken, &names(), &groups);
        match save(folder, &taken.label, &text) {
            Ok(path) => tracing::info!(file = %path.display(), bytes = text.len(), "pass log written"),
            Err(e) => tracing::warn!(error = %e, "pass log not written"),
        }
    };
    if let Err(e) = std::thread::Builder::new().name("hayt pass log".to_owned()).spawn(write) {
        tracing::warn!(error = %e, "pass log not written");
    }
}

/// Takes the request out of the folder, if there is one. One that cannot be taken out is left alone: it would
/// be found again at every look.
fn asked(folder: &Path) -> Option<Request> {
    let trigger = folder.join(TRIGGER);
    let text = std::fs::read_to_string(&trigger).ok()?;
    std::fs::remove_file(&trigger).ok()?;
    Some(request(&text))
}

/// Writes the file under another name first, so that whoever waits for it never reads half of it.
fn save(folder: &Path, label: &str, text: &str) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(folder)?;
    let (part, path) = (folder.join(format!("{label}.part")), folder.join(format!("{label}.txt")));
    std::fs::write(&part, text)?;
    std::fs::rename(&part, &path)?;
    Ok(path)
}

/// The DXGI formats passes mostly use, by name.
fn format_name(format: u16) -> String {
    let name = match format {
        2 => "RGBA32F",
        3 => "RGBA32UI",
        6 => "RGB32F",
        10 => "RGBA16F",
        11 => "RGBA16",
        12 => "RGBA16UI",
        16 => "RG32F",
        17 => "RG32UI",
        20 => "D32F_S8",
        24 => "RGB10A2",
        26 => "R11G11B10F",
        28 => "RGBA8",
        29 => "RGBA8_SRGB",
        30 => "RGBA8UI",
        34 => "RG16F",
        35 => "RG16",
        36 => "RG16UI",
        40 => "D32F",
        41 => "R32F",
        42 => "R32UI",
        49 => "RG8",
        54 => "R16F",
        55 => "D16",
        56 => "R16",
        57 => "R16UI",
        61 => "R8",
        62 => "R8UI",
        67 => "RGB9E5",
        71 => "BC1",
        77 => "BC3",
        80 => "BC4",
        83 => "BC5",
        95 => "BC6H",
        98 => "BC7",
        n => return format!("dxgi{n}"),
    };
    name.to_owned()
}

fn size_text(bytes: u64) -> String {
    match bytes {
        0..1024 => format!("{bytes} B"),
        1024..1_048_576 => format!("{:.1} KB", bytes as f64 / 1024.0),
        _ => format!("{:.1} MB", bytes as f64 / 1_048_576.0),
    }
}

fn what_text(what: What, bytes: u64) -> String {
    let size = size_text(bytes);
    match what {
        What::Texture { dimension, width, height, layers, mips, format } => {
            let layers = match (dimension, layers) {
                (4, d) => format!("x{d} volume"),
                (_, 1) => String::new(),
                (_, n) => format!(", {n} slices"),
            };
            let mips = if mips > 1 { format!(", {mips} mips") } else { String::new() };
            format!("texture {width}x{height}{layers} {}{mips}, about {size}", format_name(format))
        }
        What::Buffer { format: 0, stride: 0 } => format!("buffer, {size}"),
        What::Buffer { format: 0, stride } => format!("buffer, {size}, {stride} bytes each"),
        What::Buffer { format, .. } => format!("buffer, {size}, {}", format_name(format)),
        What::Constants => format!("constants, {size}"),
        What::Address => format!("address, up to {size} (its end is a guess)"),
    }
}

/// Memory by address range and what it is: what the file gives an `R` number.
type Key = (u64, u64, What);

fn key(a: &Access) -> Key {
    (a.start, a.end, a.what)
}

/// One place an access is linked to: the operation, and how surely.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Link {
    op: usize,
    /// Another view of it, or only a part of it.
    partly: bool,
    /// Through a guessed view.
    guessed: bool,
    /// It may write it as well.
    writes: bool,
}

impl Link {
    fn text(self) -> String {
        format!(
            "{}{}#{}{}",
            if self.guessed { "?" } else { "" },
            if self.partly { "~" } else { "" },
            self.op + 1,
            if self.writes { "w" } else { "" }
        )
    }
}

/// For each operation: where each read comes from, and who reads each write before it is written over.
#[derive(Default)]
struct Links {
    from: Vec<[Vec<Option<Link>>; 2]>,
    to: Vec<Vec<BTreeSet<Link>>>,
}

fn link(ops: &[&Op]) -> Links {
    struct Written {
        start: u64,
        end: u64,
        level: Option<(u32, u32)>,
        by: (usize, usize),
    }
    // Different levels of one texture are apart.
    let apart = |w: &Written, a: &Access| {
        (w.start, w.end) == (a.start, a.end)
            && matches!((w.level, a.level), (Some((f, n)), Some((g, m))) if f + n <= g || g + m <= f)
    };
    let mut live: Vec<Written> = Vec::new();
    let mut links = Links {
        from: Vec::with_capacity(ops.len()),
        to: ops.iter().map(|op| vec![BTreeSet::new(); op.writes.len()]).collect(),
    };
    for (op, o) in ops.iter().enumerate() {
        // Every earlier write an access overlaps is read by this one; the latest is where it comes from.
        let mut take = |a: &Access, guessed: bool, writes: bool| -> Option<Link> {
            let mut last: Option<Link> = None;
            for w in live.iter().filter(|w| w.start < a.end && a.start < w.end && !apart(w, a)) {
                let partly = (w.start, w.end) != (a.start, a.end);
                links.to[w.by.0][w.by.1].insert(Link { op, partly, guessed, writes });
                // A write of just this memory before one that only touches it.
                let found = Link { op: w.by.0, partly, guessed, writes: false };
                if last.is_none_or(|l| (!found.partly, found.op) > (!l.partly, l.op)) {
                    last = Some(found);
                }
            }
            last
        };
        let reads = o.reads.iter().map(|a| take(a, false, false)).collect();
        let maybe = o.maybe.iter().map(|a| take(a, true, a.how == Use::Uav)).collect();
        for a in o.writes.iter().filter(|a| matches!(a.how, Use::Uav | Use::Target | Use::Depth)) {
            take(a, false, true);
        }
        links.from.push([reads, maybe]);
        for (i, a) in o.writes.iter().enumerate() {
            // One level of a texture leaves the others as they were, so both writes stay.
            if a.level.is_none() {
                live.retain(|w| w.start < a.start || w.end > a.end);
            } else {
                live.retain(|w| (w.start, w.end, w.level) != (a.start, a.end, a.level));
            }
            live.push(Written { start: a.start, end: a.end, level: a.level, by: (op, i) });
        }
    }
    links
}

const HELP: &str = "\
How to read it
  #12 is an operation, numbered in the order the title submitted it. R5 is a piece of memory, listed at the end.
  in   what it reads; R5<-#8: last written by #8. R5<-none: nothing in this log wrote it before (the CPU, an
       operation not listed here, or a frame before the log: what a pass keeps from the last frame looks so,
       if the log's next frame shows R5<- an operation of the frame before).
  out  what it may write; R5->#15: #15 reads it. #15w: #15 has it for unordered access or as a target, so it may
       read it, write it or both. The list ends at the next operation that has all of R5 as an output, though
       that one may write only a part: follow its own arrows as well.
  ~    another view of that memory, or a part of it. Passes that take turns with the same memory for different
       things look like this too: compare the R lines before believing a ~ link.
  /m2  mip level 2 alone; /m1+3 three levels from 1.
  unknown: the lists above are NOT all it reaches.
       heap         it picks views from the heap by numbers it works out itself (bindless)
       heap-writes  some of those it may write
       pointers     it reads memory at addresses it works out, and may write there
       replaced     Hayt runs its own program in its place, so what it is bound to says less
       lost-view    a view it is bound to could not be read
       no-bindings  its bindings could not be read at all
  maybe: views a program with `heap` may take, GUESSED from numbers in its constants; a link of a guess has a ?.
       It can be wrong both ways. Never take a missing link for proof that nobody reads an output when any
       later operation has `unknown`.
  Draws are joined while the targets stay the same, and only what the GPU wrote in this log is listed of their
  reads. Not listed: what Hayt adds or leaves out itself, ray structure builds, CPU uploads, queries, waits between queues.
  Work on a compute queue (type 2) may run beside the direct queue (type 0), not in this order.
";

/// The file.
fn render(taken: &Taken, names: &BTreeMap<u64, String>, groups: &dyn Fn(u64) -> Option<[u32; 3]>) -> String {
    let ops: Vec<&Op> = taken.frames.iter().flat_map(|f| &f.submissions).flat_map(|s| &s.ops).collect();
    let links = link(&ops);
    let name = |program: u64| match names.get(&program) {
        Some(n) => format!("{n} ({program:016x})"),
        None => format!("({program:016x})"),
    };
    let mut ids: HashMap<Key, usize> = HashMap::new();
    let mut memory: Vec<(Key, BTreeSet<Use>)> = Vec::new();
    let mut id = |a: &Access| {
        let i = *ids.entry(key(a)).or_insert_with(|| {
            memory.push((key(a), BTreeSet::new()));
            memory.len() - 1
        });
        memory[i].1.insert(a.how);
        let level = match a.level {
            None => String::new(),
            Some((first, 1)) => format!("/m{first}"),
            Some((first, count)) => format!("/m{first}+{count}"),
        };
        format!("R{}{level}", i + 1)
    };
    let mut text = String::new();
    let dispatches = |f: &Frame| {
        f.submissions.iter().flat_map(|s| &s.ops).filter(|o| matches!(o.kind, Kind::Dispatch { .. } | Kind::Indirect { .. })).count()
    };
    let _ = writeln!(text, "Hayt pass log 1: {} frame(s), {} operations", taken.frames.len(), ops.len());
    for (i, f) in taken.frames.iter().enumerate() {
        let missed: u32 = f.submissions.iter().map(|s| s.missed).sum();
        let _ = writeln!(text, "  frame {}: {} dispatches, {} submissions, {missed} list pieces not noted", i + 1, dispatches(f), f.submissions.len());
    }
    let unknown = ops.iter().filter(|o| o.unknown != 0).count();
    let _ = writeln!(text, "  {unknown} of the operations reach memory this log cannot name (unknown:)");
    if taken.dropped != 0 {
        let _ = writeln!(text, "  CUT SHORT: {} more operations were left out", taken.dropped);
    }
    let _ = writeln!(text, "\n{HELP}");

    let queues: BTreeMap<usize, usize> = {
        let all: BTreeSet<usize> = taken.frames.iter().flat_map(|f| &f.submissions).map(|s| s.queue).collect();
        all.into_iter().enumerate().map(|(i, q)| (q, i + 1)).collect()
    };
    let mut n = 0;
    for (i, f) in taken.frames.iter().enumerate() {
        let _ = writeln!(text, "== frame {} (after the title's present {}) ==", i + 1, f.number);
        for s in &f.submissions {
            let _ = writeln!(text, "-- queue {} (type {}){}", queues[&s.queue], s.kind, if s.missed != 0 { ", with lists not noted" } else { "" });
            for o in &s.ops {
                let _ = write!(text, "#{} ", n + 1);
                let by = |v: [u32; 3]| format!("{}x{}x{}", v[0], v[1], v[2]);
                let _ = match &o.kind {
                    Kind::Dispatch { groups } => writeln!(text, "dispatch {} groups {} of {}", name(o.program), by(*groups), by(o.threads)),
                    Kind::Indirect { records, max } => {
                        let held = groups(*records).map_or(String::new(), |g| format!("; {} when this was written", by(g)));
                        let most = if *max == 1 { String::new() } else { format!(", up to {max} times") };
                        writeln!(text, "dispatch {} groups from memory{most}{held}, of {}", name(o.program), by(o.threads))
                    }
                    Kind::Draws { count, programs } => {
                        let mut list: Vec<String> = programs.iter().take(6).map(|&p| name(p)).collect();
                        if programs.len() > 6 {
                            list.push(format!("and {} more", programs.len() - 6));
                        }
                        writeln!(text, "{count} draw(s): {}", list.join(", "))
                    }
                    Kind::Copy => writeln!(text, "copy"),
                    Kind::Clear => writeln!(text, "clear"),
                    Kind::Resolve => writeln!(text, "resolve"),
                    Kind::Upscale => writeln!(text, "upscale"),
                };
                let draws = matches!(o.kind, Kind::Draws { .. });
                let [from, guesses] = &links.from[n];
                let arrow = |a: &Access, from: &Option<Link>, r: String| match from {
                    Some(l) => Some(format!("{r}<-{}", Link { guessed: false, ..*l }.text())),
                    // A draw's textures and a program's constants are of no use here unless the GPU made them.
                    None if draws || a.how == Use::Cbv => None,
                    None => Some(format!("{r}<-none")),
                };
                let mut row = |label: &str, accesses: &[Access], from: &[Option<Link>]| {
                    let mut items = Vec::new();
                    for (a, l) in accesses.iter().zip(from) {
                        if l.is_some() || !(draws || a.how == Use::Cbv) {
                            items.extend(arrow(a, l, id(a)));
                        }
                    }
                    if !items.is_empty() {
                        let _ = writeln!(text, "   {label} {}", items.join(" "));
                    }
                };
                row("in ", &o.reads, from);
                row("maybe:", &o.maybe, guesses);
                let mut items = Vec::new();
                for (a, to) in o.writes.iter().zip(&links.to[n]) {
                    let mut item = id(a);
                    let mut list: Vec<String> = to.iter().take(MOST_LINKS).map(|l| l.text()).collect();
                    if to.len() > MOST_LINKS {
                        list.push(format!("and {} more", to.len() - MOST_LINKS));
                    }
                    if !list.is_empty() {
                        item = format!("{item}->{}", list.join(","));
                    }
                    items.push(item);
                }
                if !items.is_empty() {
                    let _ = writeln!(text, "   out {}", items.join(" "));
                }
                if o.unknown != 0 {
                    let why: Vec<&str> = WHY.iter().filter(|(bit, _)| o.unknown & bit != 0).map(|&(_, w)| w).collect();
                    let _ = writeln!(text, "   unknown: {}", why.join(" "));
                }
                n += 1;
            }
        }
    }

    let _ = writeln!(text, "\n== programs: dispatches in each frame (one that runs every other frame shows a 0) ==");
    let mut counts: BTreeMap<(String, u64), Vec<u32>> = BTreeMap::new();
    for (i, f) in taken.frames.iter().enumerate() {
        for o in f.submissions.iter().flat_map(|s| &s.ops) {
            if matches!(o.kind, Kind::Dispatch { .. } | Kind::Indirect { .. }) {
                counts.entry((name(o.program), o.program)).or_insert_with(|| vec![0; taken.frames.len()])[i] += 1;
            }
        }
    }
    for ((name, _), count) in &counts {
        let count: Vec<String> = count.iter().map(u32::to_string).collect();
        let _ = writeln!(text, "{:>9}  {name}", count.join(" "));
    }

    let _ = writeln!(text, "\n== memory: address, what it is, the other R that overlap it ==");
    // Neighbours by address: what overlaps starts before this one's end.
    let mut order: Vec<usize> = (0..memory.len()).collect();
    order.sort_by_key(|&i| memory[i].0);
    let mut shared: Vec<Vec<usize>> = vec![Vec::new(); memory.len()];
    for (at, &i) in order.iter().enumerate() {
        for &j in order[at + 1..].iter().take_while(|&&j| memory[j].0.0 < memory[i].0.1) {
            shared[i].push(j);
            shared[j].push(i);
        }
    }
    for (i, ((start, end, what), _)) in memory.iter().enumerate() {
        let _ = write!(text, "R{} {start:#x} {}", i + 1, what_text(*what, end - start));
        shared[i].sort_unstable();
        if !shared[i].is_empty() {
            let mut list: Vec<String> = shared[i].iter().take(MOST_LINKS).map(|j| format!("R{}", j + 1)).collect();
            if shared[i].len() > MOST_LINKS {
                list.push(format!("and {} more", shared[i].len() - MOST_LINKS));
            }
            let _ = write!(text, "; overlaps {}", list.join(" "));
        }
        text.push('\n');
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tex(at: u64, how: Use) -> Access {
        // 64x32 R16G16B16A16_FLOAT.
        let mut words = [0u32; 14];
        (words[0], words[4], words[6], words[7], words[8]) = (3, 64, 32, 1 | 1 << 16, 10);
        resource(at, &words, how)
    }

    fn dispatch(program: u64, reads: Vec<Access>, writes: Vec<Access>) -> Op {
        Op { program, threads: [8, 8, 1], reads, writes, ..Op::new(Kind::Dispatch { groups: [8, 4, 1] }) }
    }

    fn submission(ops: Vec<Op>) -> Submission {
        Submission { queue: 0x1000, kind: 0, ops, missed: 0 }
    }

    fn taken(frames: Vec<Vec<Op>>) -> Taken {
        let frames = frames
            .into_iter()
            .enumerate()
            .map(|(i, ops)| Frame { number: 100 + i as u64, submissions: vec![submission(ops)] })
            .collect();
        Taken { label: "t".into(), frames, dropped: 0 }
    }

    fn text(frames: Vec<Vec<Op>>) -> String {
        let names = BTreeMap::from([(0xa, "CS_Probes_11223344".to_owned())]);
        render(&taken(frames), &names, &|_| None)
    }

    #[test]
    fn a_description_gives_its_size_and_address() {
        let a = tex(0x10_0000, Use::Srv);
        assert_eq!(a.end - a.start, 64 * 32 * 8);
        let mut words = [0u32; 14];
        // A 16x16x4 volume of R11G11B10_FLOAT with two levels.
        (words[0], words[4], words[6], words[7], words[8]) = (4, 16, 16, 4 | 2 << 16, 26);
        let v = resource(0x1000, &words, Use::Uav);
        assert_eq!(v.end - v.start, 16 * 16 * 4 * 4 + 8 * 8 * 2 * 4);
        (words[0], words[4], words[5]) = (1, 256, 0);
        assert_eq!(resource(0x1000, &words, Use::Srv), buffer(0x1000, 256, 0, 0, Use::Srv));
    }

    #[test]
    fn views_name_their_levels() {
        let mut d = [0u32; 10];
        (d[1], d[4], d[5]) = (4, 1, 3);
        assert_eq!(view_level(&d, false, 8), Some((1, 3)));
        (d[4], d[5]) = (0, u32::MAX);
        assert_eq!(view_level(&d, false, 8), None, "all of them");
        d[2] = 2;
        assert_eq!(view_level(&d, true, 8), Some((2, 1)));
        d[1] = 1;
        assert_eq!(view_level(&d, false, 8), None, "a buffer has none");
    }

    #[test]
    fn readers_and_writers_are_linked_in_order_and_over_frames() {
        let (light, history) = (0x10_0000, 0x20_0000);
        let frame = || {
            vec![
                dispatch(0xa, vec![tex(history, Use::Srv)], vec![tex(light, Use::Uav)]),
                dispatch(0xb, vec![tex(light, Use::Srv)], vec![tex(history, Use::Uav)]),
            ]
        };
        let t = text(vec![frame(), frame()]);
        assert!(t.contains("#1 dispatch CS_Probes_11223344 (000000000000000a) groups 8x4x1 of 8x8x1\n   in  R1<-none\n   out R2->#2,#3w\n"), "{t}");
        assert!(t.contains("#2 dispatch (000000000000000b) groups 8x4x1 of 8x8x1\n   in  R2<-#1\n   out R1->#3,#4w\n"), "{t}");
        assert!(t.contains("#3 dispatch CS_Probes_11223344 (000000000000000a) groups 8x4x1 of 8x8x1\n   in  R1<-#2\n"), "{t}");
        assert!(t.contains("R2 0x100000 texture 64x32 RGBA16F, about 16.0 KB\n"), "{t}");
        assert!(t.contains("      1 1  CS_Probes_11223344"), "{t}");
    }

    #[test]
    fn a_whole_write_ends_the_one_before_and_a_level_does_not() {
        let at = 0x10_0000;
        let level = |m| Access { level: Some((m, 1)), ..tex(at, Use::Uav) };
        let clear = Op { writes: vec![tex(at, Use::Plain)], ..Op::new(Kind::Clear) };
        let t = text(vec![vec![
            dispatch(1, vec![], vec![tex(at, Use::Uav)]),
            clear,
            dispatch(2, vec![], vec![level(1)]),
            dispatch(3, vec![tex(at, Use::Srv)], vec![]),
        ]]);
        assert!(t.contains("#1 dispatch (0000000000000001) groups 8x4x1 of 8x8x1\n   out R1\n"), "a clear reads nothing: {t}");
        assert!(t.contains("#2 clear\n   out R1->#3w,#4\n"), "{t}");
        assert!(t.contains("   out R1/m1->#4\n"), "{t}");
    }

    #[test]
    fn levels_of_a_texture_are_apart() {
        let level = |m, how| Access { level: Some((m, 1)), ..tex(0x10_0000, how) };
        let down = |m| dispatch(1, vec![level(m, Use::Srv)], vec![level(m + 1, Use::Uav)]);
        let t = text(vec![vec![down(0), down(1), down(2)]]);
        assert!(t.contains("   in  R1/m0<-none\n   out R1/m1->#2\n"), "{t}");
        assert!(t.contains("   in  R1/m1<-#1\n   out R1/m2->#3\n"), "{t}");
    }

    #[test]
    fn what_is_not_known_is_said() {
        let mut op = dispatch(1, vec![], vec![tex(0x10_0000, Use::Uav)]);
        op.unknown = HEAP | POINTERS;
        let mut guess = dispatch(2, vec![], vec![]);
        guess.unknown = HEAP;
        guess.maybe = vec![tex(0x10_0000, Use::Srv), tex(0x90_0000, Use::Srv)];
        let t = text(vec![vec![op, guess]]);
        assert!(t.contains("   out R1->?#2\n   unknown: heap pointers\n"), "{t}");
        assert!(t.contains("   maybe: R1<-#1 R2<-none\n   unknown: heap\n"), "{t}");
        assert!(t.contains("2 of the operations reach memory this log cannot name"), "{t}");
    }

    #[test]
    fn memory_used_for_different_things_is_marked() {
        let half = buffer(0x10_0100, 64, 0, 16, Use::Srv);
        let t = text(vec![vec![dispatch(1, vec![], vec![tex(0x10_0000, Use::Uav)]), dispatch(2, vec![half], vec![])]]);
        assert!(t.contains("   out R1->~#2\n"), "{t}");
        assert!(t.contains("   in  R2<-~#1\n"), "{t}");
        assert!(t.contains("buffer, 64 B, 16 bytes each; overlaps R1\n"), "{t}");
    }

    #[test]
    fn draws_join_and_list_only_what_the_gpu_made() {
        let mut notes = Notes::default();
        notes.ops.push(dispatch(1, vec![], vec![tex(0x10_0000, Use::Uav)]));
        for p in [7, 8, 7] {
            notes.draw(vec![tex(0x50_0000, Use::Target)], [p].into_iter(), 0);
            notes.draw_reads([tex(0x10_0000, Use::Srv), tex(0x70_0000, Use::Srv)].into_iter());
        }
        notes.draw(vec![tex(0x60_0000, Use::Target)], [9].into_iter(), HEAP);
        assert_eq!(notes.ops.len(), 3);
        assert_eq!(notes.ops[1].reads.len(), 2);
        let t = text(vec![notes.ops]);
        assert!(t.contains("#2 3 draw(s): (0000000000000007), (0000000000000008)\n   in  R1<-#1\n"), "{t}");
        assert!(!t.contains("0x700000"), "a texture no pass made is left out: {t}");
    }

    #[test]
    fn group_counts_in_memory_are_read_when_it_is_written() {
        let op = Op { threads: [8, 8, 1], ..Op::new(Kind::Indirect { records: 0x40, max: 1 }) };
        let t = render(&taken(vec![vec![op]]), &BTreeMap::new(), &|at| (at == 0x40).then_some([5, 6, 7]));
        assert!(t.contains("groups from memory; 5x6x7 when this was written, of 8x8x1"), "{t}");
    }

    #[test]
    fn a_log_warms_up_takes_its_frames_and_ends() {
        let mut log = Log::default();
        assert!(log.presented(1).is_none() && log.idle());
        log.ask(request("passes-01 2"));
        let one = || submission(vec![dispatch(1, vec![], vec![])]);
        for n in 10..10 + u64::from(WARM) {
            log.submitted(one());
            assert!(log.presented(n).is_none());
        }
        log.submitted(one());
        assert!(log.presented(13).is_none());
        log.submitted(one());
        log.submitted(one());
        let taken = log.presented(14).expect("two frames");
        assert!(log.idle());
        assert_eq!(taken.label, "passes-01");
        assert_eq!(taken.frames.iter().map(|f| (f.number, f.submissions.len())).collect::<Vec<_>>(), [(12, 1), (13, 2)]);
    }

    #[test]
    fn a_log_has_a_limit() {
        let mut log = Log { stage: Stage::Taking(request("x 1"), vec![Frame::default()]), ..Log::default() };
        log.ops = MOST_OPS - 1;
        log.submitted(submission(vec![dispatch(1, vec![], vec![]), dispatch(2, vec![], vec![])]));
        let t = log.presented(5).unwrap();
        assert_eq!((t.frames[0].submissions[0].ops.len(), t.dropped), (1, 1));
        assert!(render(&t, &BTreeMap::new(), &|_| None).contains("CUT SHORT: 1 more"));
    }

    #[test]
    fn requests_are_cleaned() {
        assert_eq!(request("passes-02 9\n"), Request { label: "passes-02".into(), frames: MOST_FRAMES });
        assert_eq!(request("../../x/y"), Request { label: "xy".into(), frames: 2 });
        assert_eq!(request(""), Request { label: "passes".into(), frames: 2 });
    }

    #[test]
    fn folders_are_opened_where_the_process_sees_them() {
        assert_eq!(folder_of("/tmp/snaps/a", true), Some(PathBuf::from(r"Z:\tmp\snaps\a")));
        assert_eq!(folder_of("/tmp/snaps/a", false), Some(PathBuf::from("/tmp/snaps/a")));
        assert_eq!(folder_of(r"C:\hayt\passes", true), Some(PathBuf::from(r"C:\hayt\passes")));
        assert_eq!(folder_of("  ", true), None);
    }

    #[test]
    fn a_trigger_is_taken_once_and_the_file_appears_whole() {
        let dir = std::env::temp_dir().join(format!("hayt-pass-log-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(asked(&dir), None);
        std::fs::write(dir.join(TRIGGER), "passes-03 1\n").unwrap();
        assert_eq!(asked(&dir), Some(Request { label: "passes-03".into(), frames: 1 }));
        assert_eq!(asked(&dir), None);
        let path = save(&dir, "passes-03", "text").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "text");
        assert!(!dir.join("passes-03.part").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
