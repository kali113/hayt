//! mac: the card side of the mip handles (`crate::mips`,
//! `HAYT_MIPS_ON_CARD`), written for Metal. The
//! order it keeps is `crate::mips`'s ("Order").
//!
//! **A change's texture** ([`Hosted`]): a Metal texture of the levels from
//! the change's first on (`crate::metal::texture::for_handle`), with no title
//! memory behind it: no write-watch tracker, no checksum, never refreshed,
//! never resized, not in the table by memory. Made by the first that needs
//! it (the detiling of a read on a storage worker, or the drain).
//!
//! **The registry** by handle: the texture shown, and the heap slots made at
//! the handle. A handle shows nothing until the drain that records its
//! first exchange; a slot made before that is null and is written at that
//! drain. A slot made between a later completion and its drain gets the
//! texture shown before.
//!
//! **The drain** ([`drain`], on the submit thread, ahead of the frame's
//! lists and ahead of `crate::descriptor::metal::take_late` in the same
//! stream): the uploads and card copies in the order queued, and at each
//! exchange the slots showing the handle are given their new entries late,
//! written by the GPU after those copies. Work the GPU already has reads
//! the old entry and the old texture, which each slot held until now and
//! the late entry holds until the GPU has run it; lists submitted after
//! read the new one, filled ahead of them. This is what the earlier own
//! attempt (`HAYT_METAL_TEX_VIEW_LEVELS`) lacked.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use hayt_formats::texture::{Dimension, Layout};

#[cfg(windows)]
use super::Stream;
#[cfg(windows)]
use super::texture::{MetalTexture, Staging};
use super::mip_fade::{self, Book};
#[cfg(windows)]
use crate::mips::Op;
use crate::resource::ResourceDesc;

/// A placed resource description as it is compared: words 1 and 13 are
/// struct padding where the title leaves stack values.
pub(crate) fn desc_key(desc: &[u32; 14]) -> [u32; 14] {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    key
}

/// The first level a placed texture's view shows:
/// every view kind with levels has it in the same word, and the title's
/// rewrite after a mip swap writes it into each.
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    match *view {
        [_, 4 | 5 | 8 | 9 | 10, _, _, first, ..] => first.min(15),
        _ => 0,
    }
}

/// A description from its words.
pub(crate) fn resource_desc(key: &[u32; 14]) -> ResourceDesc {
    // SAFETY: 56 bytes in the description's layout.
    unsafe { key.as_ptr().cast::<ResourceDesc>().read_unaligned() }
}

/// The console layout of plane 0 of a texture of description `desc`
/// (words); none for a buffer or a description the layout library does not
/// know.
pub(crate) fn placed_layout(desc: &[u32; 14]) -> Option<Layout> {
    let d = resource_desc(desc);
    if d.dimension == 1 {
        return None;
    }
    Some(crate::resource::texture_layout(&d)?.planes.first()?.layout.clone())
}

/// A handle's texture of one description from one first level: the full
/// description's console layout, which says where a read's levels lie.
pub(crate) struct Shape {
    layout: Layout,
    key: [u32; 14],
    first: u32,
}

impl Shape {
    pub(crate) fn layout(&self) -> &Layout {
        &self.layout
    }
}

type Shapes = HashMap<([u32; 14], u32), Option<Arc<Shape>>>;
static SHAPES: Mutex<Option<Shapes>> = Mutex::new(None);

/// The shape of a mip handle's texture of description `key` that holds the
/// levels from `first` on; none where the layout library does not know the
/// description, or it has no such level. One per description and level for
/// the run (the title has a few hundred classes).
pub(crate) fn handle_shape(key: &[u32; 14], first: u32) -> Option<Arc<Shape>> {
    let mut shapes = SHAPES.lock().unwrap_or_else(|e| e.into_inner());
    shapes
        .get_or_insert_with(HashMap::new)
        .entry((*key, first))
        .or_insert_with(|| {
            let layout = placed_layout(key)?;
            (first < layout.desc.mips).then(|| Arc::new(Shape { layout, key: *key, first }))
        })
        .clone()
}

/// A change's texture: the levels from `first` on of the description `key`.
pub(crate) struct Hosted {
    key: [u32; 14],
    first: u32,
    mips: u32,
    /// Array slices (1 for a volume, whose depth is `depth`).
    slices: u32,
    width: u32,
    height: u32,
    depth: u32,
    /// The bytes of its levels as they are uploaded.
    bytes: u64,
    #[cfg(windows)]
    texture: OnceLock<Option<Arc<MetalTexture>>>,
}

static MADE: AtomicU64 = AtomicU64::new(0);
static MADE_BYTES: AtomicU64 = AtomicU64::new(0);
static GONE: AtomicU64 = AtomicU64::new(0);
static GONE_BYTES: AtomicU64 = AtomicU64::new(0);
static NOT_MADE: AtomicU64 = AtomicU64::new(0);

impl Hosted {
    /// A texture of `shape`, not made yet.
    pub(crate) fn for_handle(shape: &Shape) -> Option<Arc<Hosted>> {
        let l = &shape.layout;
        let three_d = l.desc.dimension == Dimension::Tex3d;
        let slices = if three_d { 1 } else { l.slices };
        let bytes: u64 = (shape.first..l.desc.mips)
            .map(|level| {
                let m = &l.mips[level as usize];
                u64::from(m.width)
                    * u64::from(l.desc.element_bytes)
                    * u64::from(m.height)
                    * u64::from(l.subresource_depth(level))
                    * u64::from(slices)
            })
            .sum();
        Some(Arc::new(Hosted {
            key: shape.key,
            first: shape.first,
            mips: l.desc.mips,
            slices,
            width: l.desc.width,
            height: l.desc.height,
            depth: if three_d { l.desc.depth.max(1) } else { 1 },
            bytes,
            #[cfg(windows)]
            texture: OnceLock::new(),
        }))
    }

    /// Whether it holds title level `level` of slice `slice`.
    pub(crate) fn holds(&self, level: u32, slice: u32) -> bool {
        level >= self.first && level < self.mips && slice < self.slices
    }

    /// The texels of title level `level`, `depth` slices deep.
    pub(crate) fn texels(&self, level: u32, depth: u32) -> [u32; 3] {
        [(self.width >> level).max(1), (self.height >> level).max(1), depth.max(1)]
    }

    /// The Metal texture, made here if it is not yet; none: Metal made none.
    #[cfg(windows)]
    pub(crate) fn texture(&self) -> Option<&Arc<MetalTexture>> {
        self.texture
            .get_or_init(|| {
                let made = super::texture::for_handle(&resource_desc(&self.key), self.first).map(Arc::new);
                match &made {
                    Some(_) => {
                        MADE.fetch_add(1, Relaxed);
                        MADE_BYTES.fetch_add(self.bytes, Relaxed);
                    }
                    None => {
                        NOT_MADE.fetch_add(1, Relaxed);
                    }
                }
                made
            })
            .as_ref()
    }

    /// Whether Metal was asked for it and made none.
    pub(crate) fn unmade(&self) -> bool {
        #[cfg(windows)]
        { matches!(self.texture.get(), Some(None)) }
        #[cfg(not(windows))]
        { false }
    }

    /// Its bytes on the card; none for one Metal did not make.
    pub(crate) fn bytes(&self) -> Option<u64> {
        (!self.unmade()).then_some(self.bytes)
    }
}

#[cfg(windows)]
impl Drop for Hosted {
    fn drop(&mut self) {
        if matches!(self.texture.get(), Some(Some(_))) {
            GONE.fetch_add(1, Relaxed);
            GONE_BYTES.fetch_add(self.bytes, Relaxed);
        }
    }
}

/// Hide finer levels retained by a shrink, preserving the requested end.
pub(crate) fn visible_levels(level: u32, levels: u32, first: u32) -> (u32, u32) {
    (level.max(first), levels.saturating_sub(first.saturating_sub(level)).max(1))
}

#[test]
fn a_reused_chain_hides_dropped_levels() {
    assert_eq!(visible_levels(0, 6, 2), (2, 4));
    assert_eq!(visible_levels(0, 1, 2), (2, 1));
    assert_eq!(visible_levels(3, 2, 2), (3, 2));
}

/// A heap slot made at a handle: the record key it was made from and its
/// view (resource description, view description with the handle).
type Slot = (u64, [u32; 14], [u32; 16]);

#[derive(Default)]
struct Entry {
    shown: Option<(Arc<Hosted>, u32)>,
    /// mac: the frame (plus one) a slot was first made null at this handle while it showed nothing; 0: none.
    first_null: u64,
    /// mac: which texture of the title's the handle's levels are (its mip file's path hash and texinfo index), 0
    /// when it has no name: two handles with the same are two level sets of one texture.
    ident: u64,
    /// By heap (its address) and index.
    slots: HashMap<(usize, u32), Slot>,
}

static REGISTRY: Mutex<Option<HashMap<u64, Entry>>> = Mutex::new(None);

/// mac: by [`Entry::ident`], the handle that last began showing a texture of it. Taken under the registry's lock
/// or alone, never the other way round.
static BY_IDENT: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);

fn with_by_ident<R>(f: impl FnOnce(&mut HashMap<u64, u64>) -> R) -> R {
    f(BY_IDENT.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new))
}

fn with_registry<R>(f: impl FnOnce(&mut HashMap<u64, Entry>) -> R) -> R {
    f(REGISTRY.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new))
}

impl Entry {
    /// The finest title level its texture shows.
    fn finest(&self) -> Option<u32> {
        self.shown.as_ref().map(|(h, first)| (*first).max(h.first))
    }
}

pub(crate) use super::mip_fade::title_clamp;

/// The metadata word of a view of description `desc` starting at level
/// `level` under a fade's `floor` (`mip_fade::clamp_bits`).
pub(crate) fn fade_clamp(desc: &[u32], level: u32, floor: f32) -> u32 {
    mip_fade::clamp_bits(title_clamp(desc), level, floor)
}

/// The fades going (`mip_fade`). Taken under the registry's lock or alone,
/// never the other way round.
static FADES: Mutex<Option<Book>> = Mutex::new(None);
/// How many are going, so that a frame with none takes no lock.
static FADING: AtomicUsize = AtomicUsize::new(0);
static FADES_BEGUN: AtomicU64 = AtomicU64::new(0);
static FADES_PAST_CAP: AtomicU64 = AtomicU64::new(0);

fn with_fades<R>(f: impl FnOnce(&mut Book) -> R) -> R {
    let mut book = FADES.lock().unwrap_or_else(|e| e.into_inner());
    let book = book.get_or_insert_with(Book::default);
    let out = f(book);
    FADING.store(book.len(), Relaxed);
    out
}

/// `HAYT_TEXTURE_FADE` (on; `0`: a finer level comes in one frame).
fn fade_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("HAYT_TEXTURE_FADE").map_or(true, |v| v.trim() != "0");
        tracing::info!(on, "HAYT_TEXTURE_FADE: a streamed texture's finer levels come in over 250 ms");
        on
    })
}

/// Whether any fade waits for the frame's clamps ([`advance_fades`]).
pub(crate) fn fading() -> bool {
    FADING.load(Relaxed) != 0
}

/// The drain's exchange: `hosted`, from title level `first`, is `handle`'s
/// texture from `now`. A fade begins where that is finer than what the handle
/// showed, or another handle of the same texture of the title's (another
/// level set of it, the one a slot stands in with). The slots to write again;
/// none for a handle released since.
fn shows(handle: u64, hosted: Arc<Hosted>, first: u32, now: Instant, fade: bool) -> Vec<((usize, u32), Slot)> {
    with_registry(|r| {
        let Some(e) = r.get(&handle) else { return Vec::new() };
        let (ident, new) = (e.ident, first.max(hosted.first));
        if fade {
            let before = match e.finest() {
                Some(level) => Some((level, handle)),
                None if ident != 0 => with_by_ident(|b| b.get(&ident).copied()).and_then(|o| Some((r.get(&o)?.finest()?, o))),
                None => None,
            };
            with_fades(|f| {
                let from = match before {
                    Some((level, of)) => Some((level as f32).max(f.floor(of, now))),
                    None if ident != 0 => f.recall(ident, now),
                    None => None,
                };
                match f.begin(handle, from.unwrap_or(0.0), new, now) {
                    Ok(true) => FADES_BEGUN.fetch_add(1, Relaxed),
                    Ok(false) => 0,
                    Err(()) => FADES_PAST_CAP.fetch_add(1, Relaxed),
                };
            });
        }
        let Some(e) = r.get_mut(&handle) else { return Vec::new() };
        if e.shown.is_none() && e.first_null != 0 {
            note_null_wait(crate::frame::current().saturating_sub(e.first_null - 1));
        }
        if ident != 0 {
            with_by_ident(|b| b.insert(ident, handle));
        }
        e.shown = Some((hosted, first));
        e.slots.iter().map(|(&at, &slot)| (at, slot)).collect()
    })
}

/// What became of a clamp given to a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Clamped {
    Written,
    /// The GPU has an entry of the slot's still to write: given again next
    /// frame.
    Later,
    /// The slot holds another record now.
    Stale,
}

/// A slot's clamp: where it is, the record it was made from, the entry's
/// metadata word.
pub(crate) type Clamp = ((usize, u32), u64, u32);

/// Once a frame: gives every slot of a fading handle its clamp at `now`
/// through `write`, the last one included, after which the fade ends. No lock
/// is held over `write` (a heap's stripe lock comes before the registry's).
pub(crate) fn advance_fades(now: Instant, mut write: impl FnMut(&[Clamp]) -> Vec<Clamped>) {
    if !fading() {
        return;
    }
    let work: Vec<(u64, bool, bool, Vec<Clamp>)> = with_registry(|r| {
        with_fades(|f| {
            f.going()
                .map(|(handle, fade)| {
                    let floor = fade.floor(now);
                    let clamps = r.get(&handle).and_then(|e| {
                        let finest = e.finest()?;
                        Some(
                            e.slots
                                .iter()
                                .map(|(&at, (key, _, desc))| {
                                    let level = first_mip(&desc[..10]).max(finest);
                                    let bits = fade_clamp(&desc[..10], level, floor.unwrap_or(0.0));
                                    (at, *key, bits)
                                })
                                .collect(),
                        )
                    });
                    (handle, floor.is_none(), fade.overdue(now), clamps.unwrap_or_default())
                })
                .collect()
        })
    });
    for (handle, done, overdue, clamps) in work {
        let became = write(&clamps);
        let waits = became.contains(&Clamped::Later);
        if became.contains(&Clamped::Stale) {
            with_registry(|r| {
                if let Some(e) = r.get_mut(&handle) {
                    for (&(at, key, _), _) in clamps.iter().zip(&became).filter(|(_, b)| **b == Clamped::Stale) {
                        // Unless the slot was made at this handle again meanwhile.
                        if e.slots.get(&at).is_some_and(|s| s.0 == key) {
                            e.slots.remove(&at);
                        }
                    }
                }
            });
        }
        if done && (!waits || overdue) {
            with_fades(|f| f.end(handle));
        }
    }
}

/// `handle` is handed out: known from here on, showing nothing, so that a
/// slot made at it before its first exchange is noted and written then.
pub(crate) fn handle_made(handle: u64, ident: u64) {
    with_registry(|r| {
        r.entry(handle).or_default().ident = ident;
    });
}

/// `hosted` will be `handle`'s texture at the drain that takes its exchange
/// (`crate::mips`, `exchange`, under the queue's lock, with the exchange's
/// op queued behind it): nothing changes here, the drain does it
/// ([`drain`]), so that no slot is made at a texture whose copies are not
/// recorded yet.
pub(crate) fn handle_shows(handle: u64, _key: [u32; 14], _first: u32, _shape: Arc<Shape>, _hosted: Arc<Hosted>) {
    let _ = handle;
}

/// `handle` is released: it shows nothing, and its slots are forgotten
/// (each keeps the texture it shows until the title writes it again).
pub(crate) fn handle_released(handle: u64) {
    let gone = with_registry(|r| {
        let gone = r.remove(&handle);
        if let Some(e) = &gone
            && e.ident != 0
        {
            let was_shown = with_by_ident(|b| {
                let was = b.get(&e.ident) == Some(&handle);
                if was {
                    b.remove(&e.ident);
                }
                was
            });
            if was_shown && let Some(finest) = e.finest() {
                let now = Instant::now();
                with_fades(|f| {
                    let level = (finest as f32).max(f.floor(handle, now));
                    f.leave(e.ident, level, now);
                });
            }
        }
        with_fades(|f| f.end(handle));
        gone
    });
    drop(gone);
}

/// mac: a slot was made null at `handle` because it shows nothing yet (black until its first exchange).
pub(crate) fn note_null(handle: u64) {
    with_registry(|r| {
        if let Some(e) = r.get_mut(&handle)
            && e.first_null == 0
        {
            e.first_null = crate::frame::current() + 1;
        }
    });
}

/// mac: handles that first showed a texture after slots were made null at them, by the frames from the first
/// such slot to the exchange: 0, 1, 2-3, 4-15, 16 and more.
static NULL_WAITS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn note_null_wait(frames: u64) {
    let bucket = match frames {
        0 => 0,
        1 => 1,
        2..=3 => 2,
        4..=15 => 3,
        _ => 4,
    };
    NULL_WAITS[bucket].fetch_add(1, Relaxed);
}

/// mac: [`NULL_WAITS`] since the last call.
pub(crate) fn take_null_waits() -> [u64; 5] {
    std::array::from_fn(|i| NULL_WAITS[i].swap(0, Relaxed))
}

/// mac: the texture `handle` shows now (none before its first exchange), with the first level its views may show
/// and the fade's floor at this moment (`mip_fade`; 0: none), and its [`Entry::ident`]. With `stand_in`,
/// a handle that shows none yet gets the texture another handle of the same texture of the title's shows (another
/// level set of it), and says so (the third value).
#[cfg(windows)]
pub(crate) fn shown_and_ident(handle: u64, stand_in: bool) -> (Option<(Arc<MetalTexture>, u32, f32)>, u64, bool) {
    let visible = |of: u64, e: &Entry| {
        let (h, first) = e.shown.as_ref()?;
        let floor = if fading() { with_fades(|f| f.floor(of, Instant::now())) } else { 0.0 };
        Some((h.texture()?.clone(), if *first > h.first { *first } else { 0 }, floor))
    };
    with_registry(|r| {
        let Some(e) = r.get(&handle) else { return (None, 0, false) };
        let ident = e.ident;
        if let Some(t) = visible(handle, e) {
            return (Some(t), ident, false);
        }
        if !stand_in || ident == 0 {
            return (None, ident, false);
        }
        let other = with_by_ident(|b| b.get(&ident).copied());
        let t = other.filter(|&o| o != handle).and_then(|o| visible(o, r.get(&o)?));
        let stood = t.is_some();
        (t, ident, stood)
    })
}

/// Slot `index` of the heap at `heap` was made from record `key` as the view
/// `(resource, desc)` of `handle`: written again when the handle's texture
/// changes.
pub(crate) fn slot_made(handle: u64, heap: usize, index: u32, key: u64, resource: &[u32; 14], desc: &[u32; 16]) {
    with_registry(|r| {
        if let Some(e) = r.get_mut(&handle) {
            e.slots.insert((heap, index), (key, *resource, *desc));
        }
    });
}

/// Frames between two lines.
const LINE_FRAMES: u64 = 600;
static LINE_AT: AtomicU64 = AtomicU64::new(0);

/// Records what waits for the handles (`crate::mips::take`) into `stream`,
/// in order: uploads, card copies, and at each exchange the late entries of
/// the slots showing the handle (queued for `take_late`, which the caller
/// runs on the same stream after this). The staging memory to keep until
/// the GPU ran the stream.
#[cfg(windows)]
pub(crate) fn drain(stream: &mut Stream) -> Vec<Staging> {
    let frame = crate::frame::current();
    let last = LINE_AT.load(Relaxed);
    if frame >= last + LINE_FRAMES && LINE_AT.compare_exchange(last, frame, Relaxed, Relaxed).is_ok() {
        crate::mips::line(frame - last);
    }
    crate::mips::submission();
    static LIMIT: OnceLock<std::time::Duration> = OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        let ms = std::env::var("HAYT_MIPS_DRAIN_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
        std::time::Duration::from_millis(ms)
    });
    if limit.is_zero() {
        return record(stream, crate::mips::take());
    }

    // Submissions are serialized by the queue. Workers append to OPS while
    // we record, so never hold its lock across texture or descriptor work.
    static BUDGET: Mutex<Budget> = Mutex::new(Budget::new());
    let mut budget = BUDGET.lock().unwrap_or_else(|e| e.into_inner());
    let start = std::time::Instant::now();
    if !budget.begin(frame, limit, start) {
        return Vec::new();
    }
    let mut ops = crate::mips::take().into_iter();
    let staging = record(stream, std::iter::from_fn(|| {
        if ops.len() == 0 || !budget.allow(start.elapsed(), limit) {
            return None;
        }
        ops.next()
    }));
    budget.finish(start.elapsed(), ops.len());
    if ops.len() != 0 {
        DEFERRED.fetch_add(ops.len() as u64, Relaxed);
        crate::mips::put_back(ops.collect());
    }
    staging
}

static DEFERRED: AtomicU64 = AtomicU64::new(0);

/// Charge CPU encoding time across all submissions in a frame. Always
/// finish the previous tail first, even if it exceeds the next allowance.
/// During loading, presents can stop. Reopen after 50 ms in that case.
struct Budget {
    frame: u64,
    since: Option<std::time::Instant>,
    spent: std::time::Duration,
    owed: usize,
}

impl Budget {
    const fn new() -> Self {
        Self { frame: 0, since: None, spent: std::time::Duration::ZERO, owed: 0 }
    }

    fn begin(&mut self, frame: u64, limit: std::time::Duration, now: std::time::Instant) -> bool {
        if self.frame != frame || self.since.is_none_or(|t| now.duration_since(t).as_millis() >= 50) {
            self.frame = frame;
            self.since = Some(now);
            self.spent = std::time::Duration::ZERO;
        }
        self.spent < limit
    }

    fn allow(&mut self, elapsed: std::time::Duration, limit: std::time::Duration) -> bool {
        if self.owed > 0 {
            self.owed -= 1;
            true
        } else {
            self.spent + elapsed < limit
        }
    }

    fn finish(&mut self, elapsed: std::time::Duration, remaining: usize) {
        self.spent += elapsed;
        self.owed = remaining;
    }
}

#[cfg(windows)]
fn record(stream: &mut Stream, ops: impl IntoIterator<Item = Op>) -> Vec<Staging> {
    let mut staging = Vec::new();
    let mut remade = 0u64;
    for op in ops {
        match op {
            Op::Upload { into, buffer, staging: memory, pieces } => {
                if let Some(t) = into.texture() {
                    for p in &pieces {
                        stream.upload(buffer, p.offset, p.row, p.image, t.handle, p.level - into.first, p.slice, [0; 3], p.size);
                    }
                }
                staging.push(memory);
            }
            Op::Copy { from, into, pieces } => {
                if let (Some(a), Some(b)) = (from.texture(), into.texture()) {
                    for (level, slice) in pieces {
                        let size = into.texels(level, into.depth >> level);
                        stream.copy_texture((a.handle, level - from.first, slice), [0; 3], size, (b.handle, level - into.first, slice), [0; 3]);
                    }
                }
            }
            Op::Shows { handle, first, hosted } => {
                // Made here if no read needed it (a change of kept levels
                // alone), so that the slots find it.
                let _ = hosted.texture();
                let slots = shows(handle, hosted, first, Instant::now(), fade_on());
                // Outside the registry's lock: a making takes its heap's
                // stripe lock, then the registry's ([`shown`], [`slot_made`]).
                let (made_now, stale) = crate::descriptor::metal::remake_mip_batch(&slots);
                remade += made_now;
                if !stale.is_empty() {
                    with_registry(|r| {
                        if let Some(e) = r.get_mut(&handle) {
                            for at in &stale {
                                e.slots.remove(at);
                            }
                        }
                    });
                }
            }
        }
    }
    if remade > 0 {
        crate::mips::remade(remade);
    }
    staging
}

/// For the line: the handles' textures made and gone since the start.
pub(crate) fn figures() -> String {
    let (made, gone) = (MADE.load(Relaxed), GONE.load(Relaxed));
    let (made_bytes, gone_bytes) = (MADE_BYTES.load(Relaxed), GONE_BYTES.load(Relaxed));
    format!(
        "the handles' textures since the start: {made} made, {gone} gone, {} standing with {:.1} MiB; Metal made none for {}, mip operations deferred {}; fades begun {}, past the cap {}",
        made.saturating_sub(gone),
        made_bytes.saturating_sub(gone_bytes) as f64 / (1 << 20) as f64,
        NOT_MADE.load(Relaxed),
        DEFERRED.load(Relaxed),
        FADES_BEGUN.load(Relaxed),
        FADES_PAST_CAP.load(Relaxed),
    )
}

/// Diagnostics: `HAYT_MIPS_VIEW_FLOOR=<n>` (read once; unset or 0: none), the finest title level a view of a
/// handle shows (`crate::descriptor::metal`, the placed arm).
pub(crate) fn view_floor() -> u32 {
    static FLOOR: OnceLock<u32> = OnceLock::new();
    *FLOOR.get_or_init(|| std::env::var("HAYT_MIPS_VIEW_FLOOR").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// mac: the handle a texture's ident names is forgotten with it, and only by it.
    #[test]
    fn a_released_handle_leaves_the_ident_map_only_for_itself() {
        let (a, b, ident) = (0x7_1000_0001_u64, 0x7_1000_0002_u64, 0x8000_00ab_0000_0003_u64);
        handle_made(a, ident);
        handle_made(b, ident);
        with_by_ident(|m| m.insert(ident, b));
        handle_released(a);
        assert_eq!(with_by_ident(|m| m.get(&ident).copied()), Some(b), "another handle's release leaves it");
        handle_released(b);
        assert_eq!(with_by_ident(|m| m.get(&ident).copied()), None, "its own release forgets it");
        assert!(with_registry(|r| !r.contains_key(&b)));
        #[cfg(windows)]
        {
            let (shown, id, stood) = shown_and_ident(b, true);
            assert!(shown.is_none() && id == 0 && !stood, "a released handle shows nothing");
        }
    }

    fn hosted(first: u32) -> Arc<Hosted> {
        Arc::new(Hosted {
            key: [0; 14],
            first,
            mips: 10,
            slices: 1,
            width: 512,
            height: 512,
            depth: 1,
            bytes: 0,
            #[cfg(windows)]
            texture: OnceLock::new(),
        })
    }

    /// The fade from the exchange to the last clamp: another level set of the
    /// same texture brings finer levels, its slot's clamp falls to none; a
    /// write that has to wait keeps the fade until it lands.
    #[test]
    fn finer_levels_of_a_texture_fade_in_and_end() {
        let (a, b, ident) = (0x7_2000_0001_u64, 0x7_2000_0002_u64, 0x8000_00cd_0000_0001_u64);
        handle_made(a, ident);
        handle_made(b, ident);
        let at = (0x10_usize, 4_u32);
        let mut desc = [0; 16];
        desc[..10].copy_from_slice(&[98, 4, 0x1688, 0, 0, u32::MAX, 0, 0, 0, 0]);
        slot_made(b, at.0, at.1, 77, &[0; 14], &desc);
        let start = Instant::now();
        let later = |ms| start + std::time::Duration::from_millis(ms);
        assert!(shows(a, hosted(3), 3, start, true).is_empty(), "the first it shows: nothing to fade from");
        assert_eq!(with_fades(|f| f.floor(a, start)), 0.0);
        assert_eq!(shows(b, hosted(0), 0, start, true).len(), 1);
        assert_eq!(with_fades(|f| f.floor(b, start)), 3.0, "from the other handle's finest");

        let seen = std::cell::RefCell::new(Vec::new());
        let write = |answer: Clamped| {
            let seen = &seen;
            move |clamps: &[Clamp]| {
                seen.borrow_mut().extend(clamps.iter().filter(|c| c.0 == at).map(|c| (c.1, f32::from_bits(c.2))));
                vec![answer; clamps.len()]
            }
        };
        // (Other tests' fades may be going too: only this slot is looked at.)
        advance_fades(later(125), write(Clamped::Written));
        assert_eq!(seen.borrow_mut().pop(), Some((77, 1.5)));
        advance_fades(later(300), write(Clamped::Later));
        assert_eq!(seen.borrow_mut().pop(), Some((77, 0.0)));
        advance_fades(later(316), write(Clamped::Written));
        assert_eq!(seen.borrow_mut().pop(), Some((77, 0.0)), "the last clamp is given again until it lands");
        advance_fades(later(332), write(Clamped::Written));
        assert_eq!(seen.borrow_mut().pop(), None, "then the fade is over");

        // A coarser level set, then finer again with the switch off: no fade.
        assert_eq!(shows(b, hosted(2), 2, later(400), true).len(), 1);
        assert_eq!(with_fades(|f| f.floor(b, later(400))), 0.0);
        shows(b, hosted(0), 0, later(401), false);
        assert_eq!(with_fades(|f| f.floor(b, later(401))), 0.0);
        // A stale slot is dropped from the handle.
        shows(b, hosted(3), 3, later(500), true);
        shows(b, hosted(1), 1, later(501), true);
        advance_fades(later(502), write(Clamped::Stale));
        assert!(with_registry(|r| r[&b].slots.is_empty()));
        handle_released(a);
        handle_released(b);
        assert_eq!(with_fades(|f| f.floor(b, later(503))), 0.0, "a released handle's fade ends");
    }

    /// The old level set released before the new one is shown: still faded
    /// from what it showed.
    #[test]
    fn a_fade_remembers_the_level_set_just_released() {
        let (a, b, ident) = (0x7_3000_0001_u64, 0x7_3000_0002_u64, 0x8000_00ef_0000_0001_u64);
        handle_made(a, ident);
        shows(a, hosted(2), 2, Instant::now(), true);
        handle_released(a);
        handle_made(b, ident);
        let now = Instant::now();
        shows(b, hosted(0), 0, now, true);
        assert_eq!(with_fades(|f| f.floor(b, now)), 2.0);
        handle_released(b);
    }

    /// mac: how long handles stayed null, by bucket.
    #[test]
    fn null_waits_are_bucketed_by_frames() {
        let _ = take_null_waits();
        for frames in [0, 1, 2, 3, 4, 15, 16, 900] {
            note_null_wait(frames);
        }
        let w = take_null_waits();
        // Other tests may add to the counts meanwhile: at least these.
        assert!(w[0] >= 1 && w[1] >= 1 && w[2] >= 2 && w[3] >= 2 && w[4] >= 2, "{w:?}");
    }
}

#[test]
fn mip_budget_spans_submissions_and_guarantees_progress() {
    use std::time::{Duration, Instant};
    let ms = Duration::from_millis;
    let now = Instant::now();
    let mut b = Budget::new();
    assert!(b.begin(0, ms(4), now));
    b.finish(ms(3), 0);
    assert!(b.begin(0, ms(4), now + ms(5)));
    assert!(!b.allow(ms(1), ms(4)));
    b.finish(ms(1), 2);
    assert!(!b.begin(0, ms(4), now + ms(8)));
    assert!(b.begin(1, ms(4), now + ms(16)));
    assert!(b.allow(ms(5), ms(4)));
    assert!(b.allow(ms(6), ms(4)));
    assert!(!b.allow(ms(7), ms(4)));
    b.finish(ms(7), 1);
    assert!(!b.begin(1, ms(4), now + ms(30)));
    assert!(b.begin(1, ms(4), now + ms(66)));
    assert!(b.allow(ms(5), ms(4)));
}
