//! mac: views named whole in their records
//! (`HAYT_VIEW_INLINE`; `crate::mac_switches::view_inline`,
//! off by default).
//!
//! A record is the tag and two words, `i` and `generation`. Without the
//! switch both name an entry of the view table (`super::VIEWS`). The title
//! writes some 14,000 constant buffer views a frame, each at the address its
//! constants have that frame, and nothing releases a view without a
//! resource object, so the table and its index grow for the run (measured:
//! 2.45 million entries, 1 GB after four minutes; elsewhere ~0.28 GB a
//! minute, and ~40 ms a frame of waits for the table's lock, which every
//! new view takes alone). With the switch the top two bits of `generation`
//! say what the other 62 bits are: [`CONSTANT`], a constant buffer view,
//! whole; [`PLACED`] (`=all` only), a view of placed memory: its address and
//! the number of its shape (the view without its address: as many as the
//! title has kinds of textures and buffers, however often it moves them).
//! Table generations stay below those bits ([`GENERATIONS`]). Records of
//! either kind never go stale: they name no resource object.

// The readers are Windows and test code (`super::view_at`, the heap sync).
#![cfg_attr(not(any(windows, test)), allow(dead_code))]

use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{LazyLock, OnceLock, RwLock};

use super::{FxBuildHasher, FxHashMap, View};

/// Where the kind sits in a record's `generation` word.
pub(super) const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
pub(super) const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
/// A constant buffer view, whole.
pub(super) const CONSTANT: u32 = 1;
/// A view of placed memory: its address and shape number.
pub(super) const PLACED: u32 = 2;
/// `HAYT_MIPS_ON_CARD`: a view of a mip handle
/// (`crate::mips`), whose bit 62 a placed record's 40 address bits cannot
/// hold: the handle's generation and index where a placed view has its
/// address (`crate::mips::to_record`), and the shape number. Named whole
/// whatever `HAYT_VIEW_INLINE` says: nothing would release its table
/// entry, and every handle is another view.
pub(super) const MIP: u32 = 3;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Lock-free append-only slab storage for placed view shapes: 1,024 shapes
/// per slab (4,096 slabs = `SHAPES`), allocated on demand so `view_of` and
/// `current` never take a lock.
const SHAPE_SLAB_SHIFT: usize = 10;
const SHAPE_SLAB_SIZE: usize = 1 << SHAPE_SLAB_SHIFT;
const SHAPE_SLAB_MASK: usize = SHAPE_SLAB_SIZE - 1;
const SHAPE_SLAB_COUNT: usize = SHAPES >> SHAPE_SLAB_SHIFT;

#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PlacedBufferMeta {
    pub metal_offset: u64,
    pub metal_size: u64,
    pub host_offset: Option<u64>,
    pub records_count: u32,
    pub stride_val: u32,
    pub dxgi: u32,
    pub stand_in_kind: u8,
    pub unordered: bool,
    pub is_typed: bool,
}

struct ShapeSlab {
    shapes: Box<[OnceLock<Shape>]>,
    /// Bit `i` is set iff shape `i` is a plain non-RTAS buffer (`resource[0] == 1 && (unordered || desc[1] != 11)`).
    plain_buf: [AtomicU64; SHAPE_SLAB_SIZE / 64],
    #[cfg(windows)]
    plain_buf_meta: Box<[OnceLock<PlacedBufferMeta>]>,
}

static SHAPE_SLABS: [OnceLock<ShapeSlab>; SHAPE_SLAB_COUNT] =
    [const { OnceLock::new() }; SHAPE_SLAB_COUNT];
static SHAPE_NEXT_ID: AtomicU32 = AtomicU32::new(0);

const SHAPE_SHARD_COUNT: usize = 64;
const SHAPE_TLS_CAP: usize = 256;
const SHAPE_MIX_K: u64 = 0x517c_c1b7_2722_0a95;

#[inline(always)]
fn mix_u64(h: u64, w: u64) -> u64 {
    (h.rotate_left(5) ^ w).wrapping_mul(SHAPE_MIX_K)
}

#[inline]
fn hash_shape(s: &Shape) -> u64 {
    let mut h = u64::from(s.0);
    if s.1[0] == 1 && padding_cleared() {
        h = mix_u64(h, u64::from(s.1[4]) | (u64::from(s.1[5]) << 32));
        for i in 0..5 {
            let lo = u64::from(s.2[i * 2]);
            let hi = u64::from(s.2[i * 2 + 1]);
            h = mix_u64(h, lo | (hi << 32));
        }
    } else {
        for i in 0..7 {
            let lo = u64::from(s.1[i * 2]);
            let hi = u64::from(s.1[i * 2 + 1]);
            h = mix_u64(h, lo | (hi << 32));
        }
        for i in 0..7 {
            let lo = u64::from(s.2[i * 2]);
            let hi = u64::from(s.2[i * 2 + 1]);
            h = mix_u64(h, lo | (hi << 32));
        }
    }
    h
}

/// Branchless word-by-word equality avoiding CRT `memcmp` on 116-byte `Shape` keys.
#[inline(always)]
fn shape_eq(a: &Shape, b: &Shape) -> bool {
    if a.0 != b.0 {
        return false;
    }
    if a.1[0] == 1 && b.1[0] == 1 && padding_cleared() {
        let mut diff = (a.1[4] ^ b.1[4]) | (a.1[5] ^ b.1[5]);
        for i in 0..10 {
            diff |= a.2[i] ^ b.2[i];
        }
        return diff == 0;
    }
    let mut diff = 0u32;
    for i in 0..14 {
        diff |= a.1[i] ^ b.1[i];
        diff |= a.2[i] ^ b.2[i];
    }
    diff == 0
}

#[derive(Clone, Copy)]
struct ShapeKey(Shape);

impl PartialEq for ShapeKey {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        shape_eq(&self.0, &other.0)
    }
}

impl Eq for ShapeKey {}

impl Hash for ShapeKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(hash_shape(&self.0));
    }
}

/// One shard's shapes: by a shape's hash, the number of the first shape that
/// has it (compared against the slab before it is taken), and the shapes
/// whose hash another one had first. The shapes themselves as keys took 116
/// bytes each a second time, looked up at random by every placed view the
/// title writes.
struct ShapeIndex {
    by_hash: FxHashMap<u64, u32>,
    twins: FxHashMap<ShapeKey, u32>,
}

impl ShapeIndex {
    fn new() -> Self {
        Self {
            by_hash: FxHashMap::with_hasher(FxBuildHasher),
            twins: FxHashMap::with_hasher(FxBuildHasher),
        }
    }

    fn number(&self, hash: u64, shape: &Shape) -> Option<u32> {
        self.number_with(hash, shape, |at| shape_get(at as usize) == Some(shape))
    }

    fn number_with(&self, hash: u64, shape: &Shape, first_is: impl Fn(u32) -> bool) -> Option<u32> {
        let &at = self.by_hash.get(&hash)?;
        if first_is(at) {
            Some(at)
        } else {
            self.twins.get(&ShapeKey(*shape)).copied()
        }
    }

    /// Records `shape` under `at`; whether its hash was new.
    fn add(&mut self, hash: u64, shape: Shape, at: u32) -> bool {
        if let std::collections::hash_map::Entry::Vacant(e) = self.by_hash.entry(hash) {
            e.insert(at);
            true
        } else {
            self.twins.insert(ShapeKey(shape), at);
            false
        }
    }
}

#[repr(align(128))]
struct ShapeShard(RwLock<ShapeIndex>);

static SHAPE_SHARDS: LazyLock<Box<[ShapeShard]>> = LazyLock::new(|| {
    (0..SHAPE_SHARD_COUNT)
        .map(|_| ShapeShard(RwLock::new(ShapeIndex::new())))
        .collect::<Vec<_>>()
        .into_boxed_slice()
});

type ShapeTlsTable = [Option<(u64, u32, Shape)>; SHAPE_TLS_CAP];

thread_local! {
    static SHAPE_TLS: std::cell::RefCell<Option<Box<ShapeTlsTable>>> =
        const { std::cell::RefCell::new(None) };
}

#[inline]
fn shape_get(id: usize) -> Option<&'static Shape> {
    if id >= SHAPES {
        return None;
    }
    SHAPE_SLABS[id >> SHAPE_SLAB_SHIFT]
        .get()?
        .shapes
        .get(id & SHAPE_SLAB_MASK)?
        .get()
}

#[cfg(windows)]
fn compute_placed_buffer_meta(
    unordered: bool,
    resource: &[u32; 14],
    rest: &[u32; 14],
) -> PlacedBufferMeta {
    let d: [u32; 10] = rest[..10].try_into().unwrap();
    let len = u64::from(resource[4]) | (u64::from(resource[5]) << 32);
    let (metal_offset, metal_size) = super::metal::buffer_range(&d, unordered, len);
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&rest[..10]);
    desc[12..].copy_from_slice(&rest[10..]);
    let dummy = View::Placed(unordered, *resource, desc);
    let host_offset = super::host::buffer_range(&dummy).map(|(off, _)| off);
    let records_count = super::host::address_words(Some(&dummy), true)[2];
    let stride_val = super::host::view_stride(&dummy) | super::host::view_kind(&dummy);
    let stand_in_kind = match super::host::integer_format(crate::resource::pc_format(d[0])) {
        Some(false) => 1u8,
        Some(true) => 2u8,
        None => 0u8,
    };
    let words_at = if unordered { 2 } else { 4 };
    let is_typed = d[1] == 1 && d[0] != 0 && (d[8] & 1) == 0 && d[words_at + 3] == 0;
    PlacedBufferMeta {
        metal_offset,
        metal_size,
        host_offset,
        records_count,
        stride_val,
        dxgi: d[0],
        stand_in_kind,
        unordered,
        is_typed,
    }
}

/// True when `(i, generation)` is an inline `PLACED` non-RTAS buffer view
/// (never stored in `PLACED_CACHE`, which only caches texture views).
#[inline]
pub(super) fn is_placed_buffer(i: u32, generation: u32) -> bool {
    if kind(generation) != PLACED {
        return false;
    }
    let id = (payload(i, generation) >> PLACED_ADDRESS_BITS) as usize;
    if id >= SHAPES {
        return false;
    }
    let Some(slab) = SHAPE_SLABS[id >> SHAPE_SLAB_SHIFT].get() else {
        return false;
    };
    let local = id & SHAPE_SLAB_MASK;
    (slab.plain_buf[local >> 6].load(Ordering::Acquire) & (1u64 << (local & 63))) != 0
}

#[cfg(windows)]
#[inline]
pub(super) fn placed_buffer_meta(i: u32, generation: u32) -> Option<(u64, PlacedBufferMeta)> {
    if kind(generation) != PLACED {
        return None;
    }
    let p = payload(i, generation);
    let id = (p >> PLACED_ADDRESS_BITS) as usize;
    if id >= SHAPES {
        return None;
    }
    let slab = SHAPE_SLABS[id >> SHAPE_SLAB_SHIFT].get()?;
    let local = id & SHAPE_SLAB_MASK;
    if (slab.plain_buf[local >> 6].load(Ordering::Acquire) & (1u64 << (local & 63))) == 0 {
        return None;
    }
    let meta = *slab.plain_buf_meta[local].get()?;
    Some((p & ((1 << PLACED_ADDRESS_BITS) - 1), meta))
}

/// True when `(i, generation)` is an inline `CONSTANT` CBV or an inline `PLACED`
/// non-RTAS buffer view (guaranteed never a texture, depth-twin, texback, or RTAS).
#[inline]
pub(crate) fn is_plain_buffer_record(i: u32, generation: u32) -> bool {
    match kind(generation) {
        CONSTANT => true,
        PLACED => is_placed_buffer(i, generation),
        _ => false,
    }
}

fn claim_shape_id() -> Option<u32> {
    let mut cur = SHAPE_NEXT_ID.load(Ordering::Relaxed);
    loop {
        if cur as usize >= SHAPES {
            return None;
        }
        match SHAPE_NEXT_ID.compare_exchange_weak(
            cur,
            cur + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return Some(cur),
            Err(next) => cur = next,
        }
    }
}

/// The kind a record's `generation` word says (0: a table entry).
pub(super) fn kind(generation: u32) -> u32 {
    generation >> KIND_SHIFT
}

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// Decodes `(address, size)` from an inline `CONSTANT` record.
#[inline]
pub(super) fn constant_address_size(i: u32, generation: u32) -> (u64, u32) {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    (payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let (address, size) = constant_address_size(i, generation);
    View::Constant(address, size)
}

/// `HAYT_VIEW_SHAPE_PADDING=0` leaves the padding words of a shape as the title had them
/// (as until 10 December 2026: see [`shape_of`]).
fn padding_cleared() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("HAYT_VIEW_SHAPE_PADDING").is_ok_and(|v| v.trim() == "0"))
}

/// A placed view's shape and its address.
///
/// mac (10 December 2026): the words of the two descriptions that are padding between their
/// fields are 0 in the shape. The title fills its descriptions field by field on its stack, so
/// those words hold whatever was there: nearly every view of a buffer was a shape of its own
/// (2.36 million shapes after six minutes of walking, 232 bytes each in the list and the index,
/// and past [`SHAPES`] every such view an entry of the view table, which nothing releases).
/// The padding: word 1 of the resource description (after its dimension, before the 8-byte
/// alignment) and its last word (after the flags); word 3 of a shader view's description
/// (before its union, which holds 8-byte fields); word 9 of a buffer view's (after the flags of
/// the buffer member, the union's other members reach further). Nothing reads them: the view's
/// first ten words are taken as the D3D12 structure wherever they are used.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    let mut resource = *resource;
    if padding_cleared() {
        // Canonicalize resource description: buffer views only read dimension
        // (word 0) and 64-bit byte width (words 4..6); texture views keep all
        // fields except struct padding words 1 and 13.
        if resource[0] == 1 {
            let (w_lo, w_hi) = (resource[4], resource[5]);
            resource = [0u32; 14];
            resource[0] = 1;
            resource[4] = w_lo;
            resource[5] = w_hi;
        } else {
            (resource[1], resource[13]) = (0, 0);
        }
        // Unread console tail words (desc[12..16]).
        rest[10..14].fill(0);
        // Zero unused union tail words by ViewDimension so stack garbage in
        // title-constructed descriptors does not mint duplicate shapes.
        if !unordered {
            // D3D12_SHADER_RESOURCE_VIEW_DESC: word 3 is alignment padding.
            rest[3] = 0;
            match rest[1] {
                1 | 3 | 10 => rest[9] = 0,
                2 | 8 | 9 => rest[7..10].fill(0),
                4 => rest[8..10].fill(0),
                5 => {}
                6 => rest[4..10].fill(0),
                7 | 11 => rest[6..10].fill(0),
                _ => {}
            }
        } else {
            // D3D12_UNORDERED_ACCESS_VIEW_DESC: union starts at word 2.
            match rest[1] {
                1 => rest[9] = 0,
                2 => rest[3..10].fill(0),
                3 | 8 => rest[5..10].fill(0),
                4 | 7 => rest[4..10].fill(0),
                5 => rest[6..10].fill(0),
                6 => rest[2..10].fill(0),
                _ => {}
            }
        }
    }
    ((unordered, resource, rest), u64::from(desc[10]) | u64::from(desc[11]) << 32)
}

/// The number of `shape`, a new one if it is not there yet; `None` when the
/// shapes are full (the view is then a table entry).
fn shape_number(shape: Shape) -> Option<u32> {
    let h = hash_shape(&shape);
    let slot = (h as usize) & (SHAPE_TLS_CAP - 1);
    if let Some(id) = SHAPE_TLS.with(|cell| {
        let tbl = cell.borrow();
        let entry = tbl.as_deref()?[slot]?;
        if entry.0 == h && shape_eq(&entry.2, &shape) {
            Some(entry.1)
        } else {
            None
        }
    }) {
        return Some(id);
    }
    let shard = &SHAPE_SHARDS[((h ^ (h >> 32)) as usize) & (SHAPE_SHARD_COUNT - 1)];
    let found = shard.0.read().unwrap_or_else(|e| e.into_inner()).number(h, &shape);
    let at = match found {
        Some(at) => at,
        None => {
            let mut map = shard.0.write().unwrap_or_else(|e| e.into_inner());
            if let Some(at) = map.number(h, &shape) {
                at
            } else {
                let at = claim_shape_id()?;
                // `HAYT_HEAP_PROFILE`: what a new shape is, at each doubling of their number.
                if crate::heapprof::on() && at >= 1024 && at.is_power_of_two() {
                    tracing::info!("heap profile: placed shape {at}: unordered {}, resource {:x?}, view {:x?}", shape.0, shape.1, shape.2);
                }
                let id = at as usize;
                let slab = SHAPE_SLABS[id >> SHAPE_SLAB_SHIFT].get_or_init(|| ShapeSlab {
                    shapes: (0..SHAPE_SLAB_SIZE)
                        .map(|_| OnceLock::new())
                        .collect::<Vec<_>>()
                        .into_boxed_slice(),
                    plain_buf: [const { AtomicU64::new(0) }; SHAPE_SLAB_SIZE / 64],
                    #[cfg(windows)]
                    plain_buf_meta: (0..SHAPE_SLAB_SIZE)
                        .map(|_| OnceLock::new())
                        .collect::<Vec<_>>()
                        .into_boxed_slice(),
                });
                // Publish plain-buffer metadata & bit BEFORE storing the shape so any reader observing `at` sees them.
                if shape.1[0] == 1 && (shape.0 || shape.2[1] != 11) {
                    let local = id & SHAPE_SLAB_MASK;
                    #[cfg(windows)]
                    {
                        let _ = slab.plain_buf_meta[local]
                            .set(compute_placed_buffer_meta(shape.0, &shape.1, &shape.2));
                    }
                    slab.plain_buf[local >> 6].fetch_or(1u64 << (local & 63), Ordering::Release);
                }
                let _ = slab.shapes[id & SHAPE_SLAB_MASK].set(shape);
                map.add(h, shape, at);
                at
            }
        }
    };
    SHAPE_TLS.with(|cell| {
        let mut tbl = cell.borrow_mut();
        let table = tbl.get_or_insert_with(|| Box::new([None; SHAPE_TLS_CAP]));
        table[slot] = Some((h, at, shape));
    });
    Some(at)
}

/// The record words that name `view` whole, if `placed` (`=all`) allows its
/// kind and it fits; `None`: the view is a table entry, as without the
/// switch.
pub(super) fn words(view: &View, placed: bool) -> Option<[u32; 2]> {
    match view {
        View::Constant(address, size) => constant_words(*address, *size),
        View::Placed(unordered, resource, desc) if crate::mips::is_handle(u64::from(desc[11]) << 32) => {
            let (shape, handle) = shape_of(*unordered, resource, desc);
            let shape = shape_number(shape)?;
            Some(kind_words(MIP, u64::from(shape) << PLACED_ADDRESS_BITS | crate::mips::to_record(handle)))
        }
        View::Placed(unordered, resource, desc) if placed => {
            let (shape, address) = shape_of(*unordered, resource, desc);
            if address >> PLACED_ADDRESS_BITS != 0 {
                return None;
            }
            let shape = shape_number(shape)?;
            Some(kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address))
        }
        _ => None,
    }
}

/// The view the record words `i` and `generation` of kind [`CONSTANT`] or
/// [`PLACED`] name; `None` for another kind, or a shape not made here.
pub(super) fn view_of(i: u32, generation: u32) -> Option<View> {
    match kind(generation) {
        CONSTANT => Some(constant_of(i, generation)),
        kind @ (PLACED | MIP) => {
            let payload = payload(i, generation);
            let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
            let address = if kind == MIP { crate::mips::from_record(address) } else { address };
            let &(unordered, resource, rest) = shape_get((payload >> PLACED_ADDRESS_BITS) as usize)?;
            let mut desc = [0u32; 16];
            desc[..10].copy_from_slice(&rest[..10]);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            desc[12..].copy_from_slice(&rest[10..]);
            Some(View::Placed(unordered, resource, desc))
        }
        _ => None,
    }
}

/// Whether the record words of an inline kind name a view (what
/// [`view_of`] would find): constant views always, placed views when their
/// shape is there.
pub(super) fn current(i: u32, generation: u32) -> bool {
    match kind(generation) {
        CONSTANT => true,
        PLACED | MIP => {
            let shape = (payload(i, generation) >> PLACED_ADDRESS_BITS) as usize;
            shape_get(shape).is_some()
        }
        _ => false,
    }
}

/// The shapes of placed views kept (for the views line).
#[cfg(windows)]
pub(super) fn shapes() -> usize {
    SHAPE_NEXT_ID.load(Ordering::Relaxed) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two shapes with the same hash keep numbers of their own.
    #[test]
    fn shapes_with_one_hash_are_told_apart() {
        let mut s = ShapeIndex::new();
        let shape = |n: u32| -> Shape { (n % 2 == 0, [n; 14], [n + 1; 14]) };
        // Hash 7 for the first three, 8 for the others; `first_is` stands in
        // for the slab: the shape kept under that number is the one asked for.
        let hash_of = |n: u32| 7 + u64::from(n / 3);
        for n in 0..6u32 {
            assert_eq!(s.add(hash_of(n), shape(n), n), n % 3 == 0, "hash new for every third shape");
        }
        for n in 0..6u32 {
            assert_eq!(s.by_hash[&hash_of(n)], n - n % 3);
            let first_is = |at: u32| at == n;
            assert_eq!(s.number_with(hash_of(n), &shape(n), first_is), Some(n));
        }
        assert_eq!((s.by_hash.len(), s.twins.len()), (2, 4));
        assert_eq!(s.number_with(9, &shape(0), |_| true), None, "unknown hash");
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes up
    /// to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(kind(generation), CONSTANT);
                assert!(current(i, generation));
                assert_eq!(view_of(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        for address in [0u64, 0x100, 0xd_6b60_0000, top] {
            for size in [0u32, 1, 255, 256, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(constant_address_size(i, generation), (address, size));
            }
        }
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// The records `tools/tests/heap-translate.sh` checks the GPU's reading of (`bridge/metal/heap-translate.h`):
    /// the same words there and here, so neither side's layout moves alone.
    #[test]
    fn the_gpus_test_records_are_this_layouts() {
        for (words, address, size) in [
            ([0x4940_1200, 0x4080_000d], 0xd_4940_1200, 256),
            ([0x4940_1200, 0x6040_000d], 0xd_4940_1200, 1 << 15),
            ([0xffff_ffff, 0x5fff_ffff], (1 << 47) - 1, (1 << 14) - 1),
            ([0x0000_1000, 0x7fff_8000], 0x1000, (1 << 22) - 256),
        ] {
            assert_eq!(constant_words(address, size), Some(words), "{address:#x} {size}");
        }
        assert_eq!(kind_words(PLACED, 5 << PLACED_ADDRESS_BITS | 0xd_4940_0000), [0x4940_0000, 0x8000_050d]);
    }

    /// Placed views are named whole only with `=all`; one shape stands for
    /// the views alike at any address below 1 TiB, unordered ones are
    /// another; memory past 1 TiB is a table entry.
    #[test]
    fn placed_views_share_a_shape() {
        let mut resource: [u32; 14] = std::array::from_fn(|k| 0x5ee1_0000 + k as u32);
        (resource[1], resource[13]) = (0, 0);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a71_0000 + k as u32);
        desc[3] = 0;
        desc[12..16].fill(0);
        let view = |unordered, desc: [u32; 16]| View::Placed(unordered, resource, desc);
        // (An address of title memory: the made-up word 11 had bit 62, a mip handle's.)
        (desc[10], desc[11]) = (0x4940_0000, 0xd);
        assert_eq!(words(&view(false, desc), false), None, "not without =all");
        let mut seen = None;
        for n in 0..1000u64 {
            let address = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            let [i, generation] = words(&view(false, desc), true).expect("fits");
            assert_eq!(kind(generation), PLACED);
            assert!(current(i, generation));
            assert_eq!(view_of(i, generation), Some(view(false, desc)));
            let shape = payload(i, generation) >> PLACED_ADDRESS_BITS;
            assert_eq!(*seen.get_or_insert(shape), shape, "one shape");
        }
        let [i, generation] = words(&view(true, desc), true).expect("fits");
        assert_ne!(payload(i, generation) >> PLACED_ADDRESS_BITS, seen.unwrap(), "unordered: another shape");
        assert_eq!(view_of(i, generation), Some(view(true, desc)));
        (desc[10], desc[11]) = (0, 0x100);
        assert_eq!(words(&view(false, desc), true), None, "past 1 TiB");
    }

    /// A view of a mip handle is named whole with or without `=all`, in a
    /// kind of its own, and reads back with its handle.
    #[test]
    fn mip_handle_views_are_named_whole() {
        let mut resource: [u32; 14] = std::array::from_fn(|k| 0x5ee2_0000 + k as u32);
        (resource[1], resource[13]) = (0, 0);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a72_0000 + k as u32);
        desc[3] = 0;
        desc[12..16].fill(0);
        // Generation 0x1234, index 0x56_789a.
        let handle = crate::mips::HANDLE | 0x1234 << 24 | 0x56_789a;
        (desc[10], desc[11]) = (handle as u32, (handle >> 32) as u32);
        for all in [false, true] {
            let view = View::Placed(false, resource, desc);
            let [i, generation] = words(&view, all).expect("fits");
            assert_eq!(kind(generation), MIP);
            assert!(current(i, generation));
            assert_eq!(view_of(i, generation), Some(view));
        }
        // Another handle of the same shape: other words, the same shape.
        let other = handle + 1;
        let [i, generation] = words(&View::Placed(false, resource, desc), true).expect("fits");
        (desc[10], desc[11]) = (other as u32, (other >> 32) as u32);
        let [j, generation_j] = words(&View::Placed(false, resource, desc), true).expect("fits");
        assert_ne!((i, generation), (j, generation_j));
        assert_eq!(payload(i, generation) >> PLACED_ADDRESS_BITS, payload(j, generation_j) >> PLACED_ADDRESS_BITS);
    }

    /// Other views are never named whole, and a table record's words read
    /// as no inline kind.
    #[test]
    fn other_views_stay_entries() {
        assert_eq!(words(&View::Shader(0x1000, None), true), None);
        assert_eq!(words(&View::Sampler([1; 13]), true), None);
        assert_eq!(kind(GENERATIONS), 0);
        assert!(!current(5, 1));
        assert_eq!(view_of(5, 1), None);
    }

    /// The padding words of the two descriptions are no part of a shape: views alike but for what
    /// the title's stack left in them are one shape, and read back with those words 0. A texture
    /// view's word 9 is a field of its union and stays.
    #[test]
    fn padding_is_no_part_of_a_shape() {
        let shape = |unordered: bool, resource: [u32; 14], desc: [u32; 16]| {
            let [i, generation] = words(&View::Placed(unordered, resource, desc), true).expect("fits");
            (payload(i, generation) >> PLACED_ADDRESS_BITS, view_of(i, generation))
        };
        // A buffer and a view of it (dimension 1), at an address of title memory.
        let mut resource: [u32; 14] = [1, 0, 0, 0, 0x5ee3_0044, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut desc: [u32; 16] = [0x27, 1, 0x1688, 0, 0, 0, 0x11, 0, 1, 0, 0x4950_0000, 0xd, 0, 0, 0, 0];
        let (clean, back) = shape(false, resource, desc);
        assert_eq!(back, Some(View::Placed(false, resource, desc)));
        let (plain_resource, plain_desc) = (resource, desc);
        (resource[1], resource[6], resource[7], resource[13]) = (0x3d77_27ff, 1, 0x1_0001, 0x0af0_6950);
        (desc[3], desc[9], desc[12], desc[15]) = (0x3b80_0000, 0x3d5c_9fff, 0x16, 0xdead_beef);
        let (dirty, back) = shape(false, resource, desc);
        assert_eq!(dirty, clean, "one shape whatever the padding, unused buffer fields, and tail words hold");
        assert_eq!(back, Some(View::Placed(false, plain_resource, plain_desc)));
        // An unordered view's word 3 is the high half of its first element.
        let (first, _) = shape(true, plain_resource, plain_desc);
        let mut other = plain_desc;
        other[3] = 1;
        assert_ne!(shape(true, plain_resource, other).0, first);
        // Texture2D (dimension 4): word 7 (ResourceMinLODClamp) is kept, unused words 8..10 are zeroed.
        let mut tex2d = plain_desc;
        tex2d[1] = 4;
        let (a, _) = shape(false, plain_resource, tex2d);
        tex2d[8] = 5;
        tex2d[9] = 7;
        assert_eq!(shape(false, plain_resource, tex2d).0, a);
        tex2d[7] = 3;
        assert_ne!(shape(false, plain_resource, tex2d).0, a);
        // Texture2DArray (dimension 5): word 9 (ResourceMinLODClamp) is kept.
        let mut tex2d_arr = plain_desc;
        tex2d_arr[1] = 5;
        let (b, _) = shape(false, plain_resource, tex2d_arr);
        tex2d_arr[9] = 7;
        assert_ne!(shape(false, plain_resource, tex2d_arr).0, b);
    }

    #[test]
    fn shapes_span_multiple_slabs() {
        let count = SHAPE_SLAB_SIZE + 128;
        let mut records = Vec::with_capacity(count);
        for n in 0..count {
            let resource: [u32; 14] = [1, 0, 0, 0, 0x5ee4_0000 + n as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            let desc: [u32; 16] = [0x27, 1, 0x1688, 0, 0, 0, 0x11, 0, 1, 0, 0x4960_0000, 0xd, 0, 0, 0, 0];
            let view = View::Placed(false, resource, desc);
            let [i, generation] = words(&view, true).expect("fits");
            records.push((i, generation, view));
        }
        for (i, generation, view) in records {
            assert!(current(i, generation));
            assert_eq!(view_of(i, generation), Some(view));
        }
    }

    #[test]
    fn concurrent_shape_registration_returns_consistent_ids() {
        let threads: Vec<_> = (0..8)
            .map(|t| {
                std::thread::spawn(move || {
                    let mut ids = Vec::new();
                    for k in 0..64u32 {
                        let resource: [u32; 14] = [1, 0, 0, 0, 0x5ee5_0000 + k, 0, 0, 0, 0, 0, 0, 0, 0, 0];
                        let desc: [u32; 16] = [0x27, 1, 0x1688, 0, 0, 0, 0x11, 0, 1, 0, 0x4970_0000 + t * 0x1000, 0xd, 0, 0, 0, 0];
                        let view = View::Placed(false, resource, desc);
                        let [i, generation] = words(&view, true).expect("fits");
                        assert!(current(i, generation));
                        assert_eq!(view_of(i, generation), Some(view));
                        ids.push(payload(i, generation) >> PLACED_ADDRESS_BITS);
                    }
                    ids
                })
            })
            .collect();
        let results: Vec<Vec<u64>> = threads.into_iter().map(|h| h.join().unwrap()).collect();
        for other in &results[1..] {
            assert_eq!(other, &results[0]);
        }
    }

    #[test]
    fn shape_of_canonicalizes_buffer_resource_srv_and_uav_unused_words() {
        // Buffer resource (dimension 1): keeps only dimension (0) and 64-bit byte width (4..6).
        let clean_buf_res: [u32; 14] = [1, 0, 0, 0, 0x1234_0000, 0x2, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut dirty_buf_res = clean_buf_res;
        dirty_buf_res[2] = 0xaaaa;
        dirty_buf_res[3] = 0xbbbb;
        dirty_buf_res[6..14].fill(0xcccc_dddd);
        let clean_desc: [u32; 16] = [0x27, 1, 0x1688, 0, 0, 0, 0x11, 0, 1, 0, 0x4980_0000, 0xd, 0, 0, 0, 0];
        let mut dirty_desc = clean_desc;
        dirty_desc[12..16].fill(0xdead_beef);
        assert_eq!(
            shape_of(false, &dirty_buf_res, &dirty_desc).0,
            shape_of(false, &clean_buf_res, &clean_desc).0,
            "buffer resource unused fields and console tail must canonicalize"
        );
        // Changing width (word 4 or 5) must stay distinct.
        let mut wider_buf_res = clean_buf_res;
        wider_buf_res[5] = 0x3;
        assert_ne!(
            shape_of(false, &wider_buf_res, &clean_desc).0,
            shape_of(false, &clean_buf_res, &clean_desc).0
        );

        // UAV console tail + unused union tail words by ViewDimension:
        // Buffer UAV (dim 1): word 9 zeroed, word 8 kept.
        let mut uav_buf = clean_desc;
        uav_buf[9] = 0x7777;
        uav_buf[12..16].fill(0x9999);
        assert_eq!(shape_of(true, &clean_buf_res, &uav_buf).0, shape_of(true, &clean_buf_res, &clean_desc).0);
        // Texture1D UAV (dim 2): words 3..10 zeroed, word 2 (MipSlice) kept.
        let mut uav_1d = [0u32; 16];
        uav_1d[0] = 28;
        uav_1d[1] = 2;
        uav_1d[2] = 1;
        let mut uav_1d_dirty = uav_1d;
        uav_1d_dirty[3..10].fill(0x5555);
        uav_1d_dirty[12..16].fill(0x6666);
        assert_eq!(shape_of(true, &clean_buf_res, &uav_1d_dirty).0, shape_of(true, &clean_buf_res, &uav_1d).0);
        let mut uav_1d_other_mip = uav_1d;
        uav_1d_other_mip[2] = 2;
        assert_ne!(shape_of(true, &clean_buf_res, &uav_1d_other_mip).0, shape_of(true, &clean_buf_res, &uav_1d).0);
        // Texture2D UAV (dim 4): words 4..10 zeroed, word 3 (PlaneSlice) kept.
        let mut uav_2d = [0u32; 16];
        uav_2d[0] = 28;
        uav_2d[1] = 4;
        uav_2d[2] = 0;
        uav_2d[3] = 1;
        let mut uav_2d_dirty = uav_2d;
        uav_2d_dirty[4..10].fill(0x4444);
        assert_eq!(shape_of(true, &clean_buf_res, &uav_2d_dirty).0, shape_of(true, &clean_buf_res, &uav_2d).0);
        let mut uav_2d_other_plane = uav_2d;
        uav_2d_other_plane[3] = 0;
        assert_ne!(shape_of(true, &clean_buf_res, &uav_2d_other_plane).0, shape_of(true, &clean_buf_res, &uav_2d).0);
    }

    #[test]
    fn plain_buffer_classification_distinguishes_cbv_buffer_rtas_and_texture() {
        let cbv = words(&View::Constant(0x1000, 256), true).unwrap();
        assert!(is_plain_buffer_record(cbv[0], cbv[1]));
        assert!(!is_placed_buffer(cbv[0], cbv[1]));

        let mut buf_res = [0u32; 14];
        buf_res[0] = 1;
        buf_res[4] = 0x4000;
        let mut buf_srv = [0u32; 16];
        buf_srv[0] = 28;
        buf_srv[1] = 1;
        buf_srv[4] = 64;
        buf_srv[10] = 0x2000;
        let srv_rec = words(&View::Placed(false, buf_res, buf_srv), true).unwrap();
        assert!(is_placed_buffer(srv_rec[0], srv_rec[1]));
        assert!(is_plain_buffer_record(srv_rec[0], srv_rec[1]));

        let uav_rec = words(&View::Placed(true, buf_res, buf_srv), true).unwrap();
        assert!(is_placed_buffer(uav_rec[0], uav_rec[1]));
        assert!(is_plain_buffer_record(uav_rec[0], uav_rec[1]));

        let mut rtas_srv = buf_srv;
        rtas_srv[1] = 11;
        let rtas_rec = words(&View::Placed(false, buf_res, rtas_srv), true).unwrap();
        assert!(!is_placed_buffer(rtas_rec[0], rtas_rec[1]));
        assert!(!is_plain_buffer_record(rtas_rec[0], rtas_rec[1]));

        let mut tex_res = [0u32; 14];
        tex_res[0] = 3;
        tex_res[4] = 512;
        tex_res[6] = 512;
        let mut tex_srv = [0u32; 16];
        tex_srv[0] = 28;
        tex_srv[1] = 4;
        tex_srv[10] = 0x3000;
        let tex_rec = words(&View::Placed(false, tex_res, tex_srv), true).unwrap();
        assert!(!is_placed_buffer(tex_rec[0], tex_rec[1]));
        assert!(!is_plain_buffer_record(tex_rec[0], tex_rec[1]));

        assert!(!is_placed_buffer(7, 1));
        assert!(!is_plain_buffer_record(7, 1));
    }

    #[test]
    fn shape_number_tls_cache_is_consistent_across_threads() {
        let mut buf_res = [0u32; 14];
        buf_res[0] = 1;
        buf_res[4] = 0x10000;
        let mut buf_desc = [0u32; 16];
        buf_desc[0] = 28;
        buf_desc[1] = 1;
        buf_desc[4] = 128;
        let (buf_shape, _) = shape_of(false, &buf_res, &buf_desc);

        let mut buf_res2 = buf_res;
        buf_res2[4] = 0x20000;
        let (buf_shape2, _) = shape_of(false, &buf_res2, &buf_desc);

        let mut tex_res = [0u32; 14];
        tex_res[0] = 3; // Texture2D
        tex_res[4] = 1024;
        tex_res[6] = 1024;
        let mut tex_desc = [0u32; 16];
        tex_desc[0] = 28;
        tex_desc[1] = 4;
        let (tex_shape, _) = shape_of(false, &tex_res, &tex_desc);

        let id_buf = shape_number(buf_shape).unwrap();
        let id_buf_repeat = shape_number(buf_shape).unwrap();
        let id_buf2 = shape_number(buf_shape2).unwrap();
        let id_tex = shape_number(tex_shape).unwrap();
        assert_eq!(id_buf, id_buf_repeat);
        assert_ne!(id_buf, id_buf2);
        assert_ne!(id_buf, id_tex);

        let handles: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(move || {
                    for _ in 0..8 {
                        assert_eq!(shape_number(buf_shape), Some(id_buf));
                        assert_eq!(shape_number(buf_shape2), Some(id_buf2));
                        assert_eq!(shape_number(tex_shape), Some(id_tex));
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }
}
