//! Contains parts of HybridMac by bobaknabe,
//! https://github.com/TheHandsomeShr3k/HybridMac
//!
//! Textures shaders write that the title's own code then reads on the CPU
//! (`HAYT_TEXTURE_BACK`), with a check that a landing's
//! memory is still the texture's.
//!
//! On the console the CPU and the GPU share memory, so what a compute pass
//! stores into a texture is in title memory for the CPU to read. Here it
//! stays in the texture's host copy. The title's water is such a case
//! (found with `HAYT_READ_WATCH=1`): its simulation writes
//! a 256x256 height map (R32_FLOAT, `f41`) and displacement map
//! (R32G32_FLOAT, `f16`), its min/max passes a 64x64 R32G32_FLOAT and a
//! 128x128 R16G16_UINT (`f36`) texture, and its CPU code samples all four.
//! It also reads the 256x256 R8_UNORM (`f61`) calm map (128 means calm),
//! 64x64 R8G8_UINT (`f50`), 2048x128 and 4096x64 R8_UINT (`f62`), and
//! 4096x64 R16_UINT (`f57`). Missing flow data can act as a strong current.
//! Without them, in the mission after the boat cutscene the boat sinks into
//! a pit in the water and the mission fails.
//!
//! For textures of the kinds the switch names:
//!
//! 1. a draw or dispatch that binds one for unordered access through a
//!    table, a root view or a placed view (`crate::draw::readable`) notes
//!    it on its host list, with a [`Ticket`] for the title memory it lies
//!    in ([`Target`]);
//! 2. when the list closes, each one noted is moved to the copy-source
//!    state and copied, subresource by subresource, into a read-back buffer
//!    ([`record`]);
//! 3. once the list has run (`Host::finish`: after the copy-back of
//!    buffers, before the lists' work for after and their bottom-of-pipe
//!    writes, so before any fence of the title's moves past it), the texels
//!    are tiled into the console's layout (`hayt_formats`
//!    `Layout::tile`, the inverse of the detile `crate::texture` uploads
//!    with) and written into the texture's title memory as the layer writes
//!    its other results there (`crate::list::read_back`,
//!    `crate::shadow::Shadow::copy_back`): `crate::watch::writing` around a
//!    kernel copy (`crate::host::write_mapped`), so nothing faults on a
//!    guarded page, an unmapped page is left alone, and every copy holding
//!    the memory takes it again ([`land_all`]). Of a texture several lists
//!    of one submission wrote, the last list's copy alone lands.
//!
//! Only textures whose host texture the GPU writes are taken: such a host
//! texture is never brought up to date from title memory
//! (`crate::texture::title_written`), so our write there is not taken for
//! The title's and uploads nothing.
//!
//! `HAYT_TEXTURE_BACK=1` (or `on`) selects the nine water kinds. The built-in
//! title defaults also select the phone camera target. An explicit list of
//! comma-separated `<width>x<height>f<DXGI format>` entries replaces it.
//! Empty, `0` or `off` disables copy-back. A
//! value with an entry not of that form turns it off, with a warning.
//!
//! The flow maps passes draw lie in the GPU's own layout for its targets
//! (`SW_64KB_R_X`); those `water_xor` has no table for are tiled by the
//! general rule (`Layout::tile_render`). A flow map in the title's alias pool
//! is left out: a later pass may use those pages by the time a landing writes
//! there. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//!
//! A landing is skipped, and counted, when since the dispatch the title
//! released the texture, made another texture at its address, or mapped or
//! unmapped pages under it ([`Ticket`]: looked at, and the release held off,
//! while the write is made); when a page of its memory is not committed
//! (the read of the bytes the texels do not cover fails); and when its
//! layout cannot be tiled (most XOR modes: refused when noted, logged once per
//! kind). The bytes written are the texture's console layout, which lies
//! inside the memory the texture was given when the title made it
//! committed or placed (`crate::resource::title_texture`).
//!
//! shortcut: by kind, not by texture: every texture of those kinds that
//! shaders write is copied back, whether the title reads it or not (about
//! a megabyte per list for the water's). Writes through views shaders take
//! from the heap themselves (`crate::bindless`) are not seen: the
//! first-sight lines say which kinds were seen.
//!
//! With the frame line ([`log`]): textures landed per frame, their
//! megabytes and milliseconds (part of the frame line's "copying back"
//! time), the copies recorded and the landings skipped.

// The host side is Windows-only; the rules are plain std, so that their
// tests run everywhere.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use hayt_core::console::Console;
use hayt_formats::texture::{Error, RenderPipes};
#[cfg(test)]
use hayt_formats::texture::{Desc, Dimension, Swizzle};

mod water_xor;
use water_xor::{WaterXor, tile_water};
#[cfg(test)]
use water_xor::{WATER_FLOW, WATER_HEIGHT};

#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;

#[cfg(windows)]
use crate::object::This;

/// A title texture's width, height and DXGI format number.
pub(crate) type Kind = (u64, u32, u32);

/// The water's nine kinds, and what `1` stands for.
const WATER: &str = "256x256f41,256x256f16,64x64f16,128x128f36,256x256f61,64x64f50,2048x128f62,4096x64f62,4096x64f57";

/// The kinds value `value` of `HAYT_TEXTURE_BACK` names (none: off), or
/// the first entry not understood.
pub(crate) fn parse(value: Option<&str>) -> Result<Vec<Kind>, String> {
    let value = value.map(str::trim).unwrap_or_default();
    if value.is_empty() || value == "0" || value.eq_ignore_ascii_case("off") {
        return Ok(Vec::new());
    }
    let value = if value == "1" || value.eq_ignore_ascii_case("on") { WATER } else { value };
    let mut kinds = Vec::new();
    for entry in value.split(',').map(str::trim).filter(|e| !e.is_empty()) {
        let kind: Option<Kind> = entry.to_ascii_lowercase().split_once('f').and_then(|(size, format)| {
            let (w, h) = size.split_once('x')?;
            Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
        });
        match kind {
            Some(k @ (w, h, _)) if w > 0 && h > 0 => {
                if !kinds.contains(&k) {
                    kinds.push(k);
                }
            }
            _ => return Err(entry.to_owned()),
        }
    }
    Ok(kinds)
}

/// A kind in a few words.
fn describe(&(w, h, f): &Kind) -> String {
    let name = match f {
        16 => " (R32G32_FLOAT)",
        28 => " (R8G8B8A8_UNORM)",
        36 => " (R16G16_UINT)",
        41 => " (R32_FLOAT)",
        50 => " (R8G8_UINT)",
        57 => " (R16_UINT)",
        61 => " (R8_UNORM)",
        62 => " (R8_UINT)",
        _ => "",
    };
    format!("{w}x{h} f{f}{name}")
}

/// The line said at start when the switch is on.
fn start_line(kinds: &[Kind]) -> String {
    let kinds: Vec<String> = kinds.iter().map(describe).collect();
    format!(
        "HAYT_TEXTURE_BACK: GPU-written textures of these kinds are copied back into \
         title memory once their list has run: {}",
        kinds.join(", ")
    )
}

/// Tests: the water's kinds, whatever the environment.
#[cfg(test)]
static FORCED: AtomicBool = AtomicBool::new(false);

/// Turns the water's kinds on for a test, or back to the environment's.
#[cfg(test)]
pub(crate) fn force(on: bool) {
    FORCED.store(on, Ordering::Relaxed);
}

/// The kinds copied back, read once.
fn kinds() -> &'static [Kind] {
    #[cfg(test)]
    if FORCED.load(Ordering::Relaxed) {
        static WATER_KINDS: OnceLock<Vec<Kind>> = OnceLock::new();
        return WATER_KINDS.get_or_init(|| parse(Some(WATER)).unwrap_or_default());
    }
    static KINDS: OnceLock<Vec<Kind>> = OnceLock::new();
    KINDS.get_or_init(|| {
        let value = crate::title_defaults::switch("HAYT_TEXTURE_BACK");
        parse(value.as_deref()).unwrap_or_else(|entry| {
            tracing::warn!(
                value = value.as_deref().unwrap_or_default(),
                entry,
                "HAYT_TEXTURE_BACK takes kinds as <width>x<height>f<format> separated by commas \
                 (the water's: {WATER}), or 1 for those: nothing is copied back"
            );
            Vec::new()
        })
    })
}

/// Whether some kind is copied back.
pub(crate) fn on() -> bool {
    !kinds().is_empty()
}

/// Says what is copied back, once, when the host device is ready.
pub(crate) fn announce() {
    if on() {
        tracing::info!("{}", start_line(kinds()));
    }
}

/// Whether textures of `kind` are copied back.
fn copied_back(kind: Kind) -> bool {
    kinds().contains(&kind)
}

/// Whether `kind` is a map of a pool or river: the map around the player,
/// whose middle grey means still water, and the rivers' tables.
fn flow_kind(kind: Kind) -> bool {
    matches!(kind, (256, 256, 61) | (64, 64, 50) | (2048, 128, 62) | (4096, 64, 57 | 62))
}

/// Whether a map of kind `kind` at `at` is tiled as the GPU's own targets are.
fn render_map(layout: &hayt_formats::texture::Layout, kind: Kind, at: usize) -> bool {
    flow_kind(kind) && layout.render_tiled() && (at as u64).is_multiple_of(layout.alignment)
}

/// How the console the title runs on shares out a target's picture.
fn pipes() -> RenderPipes {
    match hayt_core::console::current() {
        Console::SeriesS => RenderPipes::Eight,
        Console::SeriesX => RenderPipes::ThirtyTwo,
    }
}

/// A pending landing's claim on title memory: whose texture it is (the
/// title resource object's address), the bytes it lands in, and whether
/// they are still that texture's.
pub(crate) struct Ticket {
    owner: usize,
    at: usize,
    end: usize,
    valid: AtomicBool,
}

impl Ticket {
    fn valid(&self) -> bool {
        self.valid.load(Ordering::Acquire)
    }
}

/// The tickets alive. Their lock is held while a landing writes
/// ([`Tickets::while_valid`]): the title's release of the texture (whose
/// memory goes with it), a texture made at its address and a mapping
/// changed under it wait for the write to end.
struct Tickets {
    held: Mutex<Vec<Weak<Ticket>>>,
    /// A ticket was made once: until then nothing is looked at.
    any: AtomicBool,
}

impl Tickets {
    const fn new() -> Self {
        Tickets { held: Mutex::new(Vec::new()), any: AtomicBool::new(false) }
    }

    fn track(&self, owner: usize, at: usize, end: usize) -> Arc<Ticket> {
        let ticket = Arc::new(Ticket { owner, at, end, valid: AtomicBool::new(true) });
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        held.retain(|t| t.strong_count() > 0);
        held.push(Arc::downgrade(&ticket));
        self.any.store(true, Ordering::Release);
        ticket
    }

    /// The tickets `hit` picks no longer hold.
    fn invalidate(&self, hit: impl Fn(&Ticket) -> bool) {
        if !self.any.load(Ordering::Acquire) {
            return;
        }
        self.held.lock().unwrap_or_else(|e| e.into_inner()).retain(|weak| {
            let Some(ticket) = weak.upgrade() else {
                return false;
            };
            if hit(&ticket) {
                ticket.valid.store(false, Ordering::Release);
            }
            true
        });
    }

    /// Runs `write` if `ticket` holds, and nothing invalidates a ticket
    /// meanwhile: whether it ran.
    fn while_valid(&self, ticket: &Ticket, write: impl FnOnce()) -> bool {
        let _held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        if !ticket.valid() {
            return false;
        }
        write();
        true
    }

    fn released(&self, owner: usize) {
        self.invalidate(|t| t.owner == owner);
    }

    fn replaced(&self, at: usize) {
        self.invalidate(|t| t.at == at);
    }

    fn remapped(&self, at: usize, len: usize) {
        let end = at.saturating_add(len);
        self.invalidate(|t| at < t.end && t.at < end);
    }
}

static TICKETS: Tickets = Tickets::new();

/// The title released the texture whose object is at `owner`: its pending
/// landings are off (its memory may go with it).
pub(crate) fn released(owner: usize) {
    TICKETS.released(owner);
}

/// A texture was made at title address `at`: pending landings of others
/// there are off.
pub(crate) fn replaced(at: usize) {
    TICKETS.replaced(at);
}

/// Pages of `[at, at + len)` are mapped or unmapped: pending landings into
/// them are off.
pub(crate) fn remapped(at: usize, len: usize) {
    TICKETS.remapped(at, len);
}

/// Since the last frame line: copies recorded; textures landed, their
/// bytes and the microseconds landing took; landings left to a later copy
/// of the same texture in the submission; skipped as the memory changed
/// hands, as it was not all committed, as it could not be tiled.
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const RECORDED: usize = 0;
const LANDED: usize = 1;
const BYTES: usize = 2;
const MICROS: usize = 3;
const LATER: usize = 4;
const STALE: usize = 5;
const UNCOMMITTED: usize = 6;
const UNTILED: usize = 7;

fn count(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Ordering::Relaxed);
}

/// The line logged with the frame line, `n` the counts over `frames`
/// frames.
fn frame_line(n: [u64; 8], frames: f64) -> String {
    let per = |i: usize| n[i] as f64 / frames.max(1.0);
    format!(
        "texture copy-back (HAYT_TEXTURE_BACK): {:.1} textures/frame landed in title memory, \
         {:.2} MB/frame in {:.1} ms/frame (part of the copying back); {:.1}/frame copied on the GPU; \
         per frame {:.1} left to a later copy in the same submission, {:.1} skipped as the title \
         freed, replaced or remapped the memory, {:.1} as it was not all committed, {:.1} not tiled",
        per(LANDED),
        per(BYTES) / 1e6,
        per(MICROS) / 1e3,
        per(RECORDED),
        per(LATER),
        per(STALE),
        per(UNCOMMITTED),
        per(UNTILED),
    )
}

/// With the frame line, over `frames` frames. Nothing while the switch is
/// off.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let n = COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    tracing::info!("{}", frame_line(n, frames));
}

/// Where a subresource lies in a read-back buffer, as the host's copyable
/// footprints say: offset, row pitch, rows, depth slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Sub {
    offset: u64,
    pitch: u32,
    rows: u32,
    depth: u32,
}

#[cfg(windows)]
fn can_tile(layout: &hayt_formats::texture::Layout, kind: Kind, at: usize) -> bool {
    use std::sync::LazyLock;
    static ENABLED: LazyLock<bool> = LazyLock::new(|| crate::switch::on("HAYT_WATER_XOR"));
    layout.addressable()
        || (*ENABLED && (WaterXor::of(layout.desc).is_some_and(|map| map.accepts(kind, at)) || render_map(layout, kind, at)))
}

/// Tiles the subresources `subs` (in subresource order, `mips` per array
/// slice) of read-back buffer `mapped` into `tiled`, the texture's title
/// memory as it was read, as `layout` lays them out: what no subresource
/// covers keeps its bytes. On an error, the subresource (mip, slice) and
/// why; nothing of it or of those after it is tiled.
fn tile_all(
    layout: &hayt_formats::texture::Layout,
    mips: u32,
    subs: &[Sub],
    mapped: &[u8],
    tiled: &mut [u8],
) -> Result<(), (hayt_formats::texture::Error, u32, u32)> {
    let mips = mips.max(1);
    for (i, s) in subs.iter().enumerate() {
        let (mip, slice) = (i as u32 % mips, i as u32 / mips);
        let pitch = s.pitch as usize;
        let from = usize::try_from(s.offset).unwrap_or(usize::MAX).min(mapped.len());
        // The host's footprints leave the last row's padding out of the
        // buffer (as `crate::texture::subresource_len` clamps it).
        let len = pitch
            .saturating_mul(s.rows as usize)
            .saturating_mul(s.depth as usize)
            .min(mapped.len() - from);
        let linear = &mapped[from..from + len];
        if let Some(map) = WaterXor::of(layout.desc) {
            if mips != 1 || subs.len() != 1 || s.rows != 256 || s.depth != 1 {
                return Err((Error::Invalid, mip, slice));
            }
            return tile_water(map, hayt_core::console::current(), tiled, linear, pitch).map_err(|e| (e, mip, slice));
        }
        if layout.render_tiled() {
            layout.tile_render(pipes(), tiled, linear, pitch).map_err(|e| (e, mip, slice))?;
            continue;
        }
        let tiled_res = if linear.len() >= 4096 {
            let mut args = hayt_metal_bridge::mast_native::TextureWalkArgs {
                dimension: match layout.desc.dimension {
                    hayt_formats::texture::Dimension::Tex1d => 0,
                    hayt_formats::texture::Dimension::Tex2d => 1,
                    hayt_formats::texture::Dimension::Tex3d => 2,
                },
                width: layout.desc.width,
                height: layout.desc.height,
                depth: layout.desc.depth,
                mips: layout.desc.mips,
                element_bytes: layout.desc.element_bytes,
                block: layout.desc.block,
                samples: layout.desc.samples,
                swizzle: layout.desc.swizzle.0,
                kind: hayt_metal_bridge::mast_native::WALK_TILE,
                mip,
                slice,
                row_start: 0,
                row_end: 0,
                row_pitch: pitch as u64,
                depth_pitch: (pitch * s.rows as usize) as u64,
                tiled_ptr: tiled.as_mut_ptr() as u64,
                tiled_len: tiled.len() as u64,
                linear_ptr: linear.as_ptr() as u64,
                linear_len: linear.len() as u64,
                ok: 0,
            };
            match hayt_metal_bridge::mast_native::texture_walk(&mut args) {
                Some(true) => Ok(()),
                Some(false) | None => {
                    layout.tile(tiled, mip, slice, linear, pitch, pitch * s.rows as usize)
                }
            }
        } else {
            layout.tile(tiled, mip, slice, linear, pitch, pitch * s.rows as usize)
        };
        tiled_res.map_err(|e| (e, mip, slice))?;
    }
    Ok(())
}

/// Whether this is the first time `kind` is told about as `what` (0: seen,
/// 1: refused).
#[cfg(windows)]
fn first_time(kind: Kind, what: u8) -> bool {
    static TOLD: Mutex<Vec<(Kind, u8)>> = Mutex::new(Vec::new());
    let mut told = TOLD.lock().unwrap_or_else(|e| e.into_inner());
    let first = !told.contains(&(kind, what));
    if first {
        told.push((kind, what));
    }
    first
}

/// Whether title texture `resource` is of a kind copied back (while the
/// switch is off: one stored value looked at).
#[cfg(windows)]
pub(crate) fn wanted(resource: This) -> bool {
    on() && crate::resource::texture_kind(resource).is_some_and(copied_back)
}

/// A texture a list's shaders write, noted when the draw or dispatch is
/// prepared: its host texture (held, whatever the title releases), its
/// console layout and its ticket.
#[cfg(windows)]
pub(crate) struct Target {
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    layout: hayt_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

#[cfg(windows)]
impl Target {
    /// For title texture `resource` of a kind copied back; `None` (logged
    /// once per kind) for one that cannot land.
    pub(crate) fn new(resource: This) -> Option<Target> {
        let kind = crate::resource::texture_kind(resource)?;
        let copy = crate::resource::host_copy(resource)?;
        let refused = |why: std::fmt::Arguments| {
            if first_time(kind, 1) {
                tracing::warn!(kind = describe(&kind), ?resource, "a texture of a kind copied back is not: {why}");
            }
        };
        if crate::texture::title_written(&copy.texture) {
            refused(format_args!("its host texture is brought up to date from title memory"));
            return None;
        }
        if copy.twin.get().is_some_and(Option::is_some) {
            refused(format_args!("a depth texture, written through its twin"));
            return None;
        }
        let Some((layout, at, size)) = crate::resource::title_texture(resource) else {
            refused(format_args!("no console layout of one plane inside its memory"));
            return None;
        };
        if !can_tile(&layout, kind, at) {
            refused(format_args!("its layout ({:?}) cannot be tiled", layout.desc.swizzle));
            return None;
        }
        let end = at.checked_add(size).filter(|_| at != 0 && size != 0)?;
        if first_time(kind, 0) {
            tracing::info!(
                kind = describe(&kind),
                ?resource,
                at = format_args!("{at:#x}"),
                size,
                swizzle = ?layout.desc.swizzle,
                mips = layout.desc.mips,
                "the first texture of a kind copied back written through a bound view"
            );
        }
        Some(Target { copy, layout, ticket: TICKETS.track(resource as usize, at, end) })
    }

    /// The title texture it is of (its object's address).
    pub(crate) fn owner(&self) -> usize {
        self.ticket.owner
    }

    /// Whether its memory is still the texture's.
    pub(crate) fn valid(&self) -> bool {
        self.ticket.valid()
    }
}

/// What a list copies of a [`Target`] when it closes: the read-back buffer
/// and its mapping, where each subresource lies in it, and where its texels
/// go.
#[cfg(windows)]
pub(crate) struct Back {
    /// Given back to [`FREE`] when it goes.
    buffer: Option<ID3D12Resource>,
    data: usize,
    bytes: u64,
    subs: Vec<Sub>,
    mips: u32,
    layout: hayt_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

/// Read-back buffers of copies that are done with, for the next copy of the
/// same bytes (lists copy the same textures every frame, and a buffer is a
/// committed resource of its own): bytes, buffer, mapping.
#[cfg(windows)]
struct Free(Vec<(u64, ID3D12Resource, usize)>);

// SAFETY: D3D12 resources are free-threaded; the mappings are persistent
// mappings of the buffers.
#[cfg(windows)]
unsafe impl Send for Free {}

#[cfg(windows)]
static FREE: Mutex<Free> = Mutex::new(Free(Vec::new()));

/// Buffers kept free at most (a few per kind).
#[cfg(windows)]
const KEPT: usize = 32;

/// A read-back buffer of `bytes` and its mapping: a free one, or new.
#[cfg(windows)]
fn read_back_buffer(host: &crate::host::Host, bytes: u64) -> Option<(ID3D12Resource, usize)> {
    {
        let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = free.0.iter().position(|f| f.0 == bytes) {
            let (_, buffer, data) = free.0.swap_remove(i);
            return Some((buffer, data));
        }
    }
    let (buffer, data) = host.readback_buffer(bytes)?;
    crate::host::name(&buffer, || format!("texture copy-back {bytes:#x}"));
    Some((buffer, data as usize))
}

#[cfg(windows)]
impl Drop for Back {
    /// Its list was reset or let go, so the GPU is done with the buffer
    /// (it ran the list, or never will).
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
            if free.0.len() < KEPT {
                free.0.push((self.bytes, buffer, self.data));
            }
        }
    }
}

/// Records into open list `list` the copy of `target`'s host texture (in
/// the copy-source state) into a read-back buffer: what lands once the
/// list has run ([`land_all`]).
#[cfg(windows)]
pub(crate) fn record(list: &crate::host::HostList, target: Target) -> Option<Back> {
    if !target.valid() {
        count(STALE, 1);
        return None;
    }
    let host = crate::host::host()?;
    let texture = &target.copy.texture;
    // SAFETY: a live texture, held by the target.
    let desc = unsafe { texture.GetDesc() };
    let (mips, slices) = (u32::from(desc.MipLevels.max(1)), u32::from(desc.DepthOrArraySize.max(1)));
    if (mips, slices) != (target.layout.desc.mips, target.layout.slices) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(?desc, layout = ?target.layout.desc, "a texture copied back has other mips or slices on the host: not copied");
        });
        return None;
    }
    let n = (mips * slices) as usize;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut rows = vec![0u32; n];
    let mut total = 0u64;
    // SAFETY: outputs for `n` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &desc,
            0,
            n as u32,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    if total == 0 || total == u64::MAX {
        return None;
    }
    let (buffer, data) = read_back_buffer(host, total)?;
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "texture copy-back of {:#x} ({}x{} f{}, {n} subresources) into a read-back buffer of {total} bytes",
            target.ticket.owner, desc.Width, desc.Height, desc.Format.0
        )
    });
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        // SAFETY: an open list; the texture is in the copy-source state and
        // the buffer, a read-back one, in the copy destination state.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    count(RECORDED, 1);
    let subs = footprints
        .iter()
        .zip(&rows)
        .map(|(f, &rows)| Sub { offset: f.Offset, pitch: f.Footprint.RowPitch, rows, depth: f.Footprint.Depth })
        .collect();
    Some(Back { buffer: Some(buffer), data, bytes: total, subs, mips, layout: target.layout, ticket: target.ticket })
}

/// Which of copies `keys` (texture, title address; in the order their lists
/// ran) land: the last of each texture's. The lists have all run, so the
/// last one holds what they left, and landing the others first would only
/// be written over.
fn last_of_each(keys: &[(usize, usize)]) -> Vec<bool> {
    let mut lands = vec![false; keys.len()];
    let mut seen = Vec::new();
    for (i, key) in keys.iter().enumerate().rev() {
        if !seen.contains(key) {
            seen.push(*key);
            lands[i] = true;
        }
    }
    lands
}

/// Once a submission's lists have run (`Host::finish`): the copies `backs`
/// of their textures (in list order) land in title memory, of a texture
/// several lists wrote the last list's alone.
/// mac: the title memory a copy lands in once its list has run (`[at,
/// end)`), for a submission prepared while that list still runs
/// (`crate::host::unwaited::flights`).
#[cfg(windows)]
impl Back {
    pub(crate) fn lands(&self) -> (usize, usize) {
        (self.ticket.at, self.ticket.end)
    }
}

#[cfg(windows)]
pub(crate) fn land_all(backs: &[Arc<Back>]) {
    if backs.is_empty() {
        return;
    }
    let started = std::time::Instant::now();
    let keys: Vec<(usize, usize)> = backs.iter().map(|b| (b.ticket.owner, b.ticket.at)).collect();
    for (back, lands) in backs.iter().zip(last_of_each(&keys)) {
        if lands {
            land(back);
        } else {
            count(LATER, 1);
        }
    }
    count(MICROS, started.elapsed().as_micros() as u64);
}

/// Lands one copy, unless its memory changed hands, is not all committed,
/// or its texels cannot be tiled.
#[cfg(windows)]
fn land(back: &Back) {
    land_raw(&back.ticket, &back.layout, back.mips, &back.subs, back.data, back.bytes as usize);
}

#[cfg(windows)]
fn land_raw(
    ticket: &Ticket,
    layout: &hayt_formats::texture::Layout,
    mips: u32,
    subs: &[Sub],
    data: usize,
    bytes: usize,
) {
    if !ticket.valid() {
        count(STALE, 1);
        return;
    }
    let mut tiled = vec![0u8; ticket.end - ticket.at];
    // `HAYT_DIRECT_TEXTURES`: a texture in the GPU's order there ends, its bytes in the console's again, before
    // they are read and written in the console's.
    crate::metal::direct::overwritten(ticket.at, tiled.len());
    // The bytes no subresource covers keep the title's; a page not
    // committed fails the read, and nothing lands.
    if !crate::host::read_into(ticket.at as *const u8, &mut tiled) {
        count(UNCOMMITTED, 1);
        return;
    }
    // SAFETY: the read-back buffer's persistent mapping, `bytes` long,
    // which the list that has run copied into; the buffer lives with its owner.
    let mapped = unsafe { std::slice::from_raw_parts(data as *const u8, bytes) };
    if let Err((e, mip, slice)) = tile_all(layout, mips, subs, mapped, &mut tiled) {
        count(UNTILED, 1);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(?e, mip, slice, desc = ?layout.desc, "a texture copied back could not be tiled (logged once)"));
        return;
    }
    if TICKETS.while_valid(ticket, || write_title(ticket.at, &tiled)) {
        count(LANDED, 1);
        count(BYTES, tiled.len() as u64);
    } else {
        count(STALE, 1);
    }
}

/// [`land_raw`] of the first level alone, `linear` its rows of `pitch` bytes, over a texture of one slice.
#[cfg(all(test, windows))]
pub(crate) fn land_first_level(layout: &hayt_formats::texture::Layout, at: usize, linear: &[u8], pitch: u32) {
    let sub = Sub { offset: 0, pitch, rows: linear.len() as u32 / pitch, depth: 1 };
    let ticket = TICKETS.track(1, at, at + layout.size as usize);
    land_raw(&ticket, layout, layout.desc.mips, &[sub], linear.as_ptr() as usize, linear.len());
}

/// A Metal texture written by shaders/passes that will be copied back into
/// tiled title memory when its command-list segment closes.
#[cfg(windows)]
pub(crate) struct MetalTarget {
    texture: Arc<crate::metal::texture::MetalTexture>,
    layout: hayt_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

#[cfg(windows)]
impl MetalTarget {
    pub(crate) fn new(resource: This) -> Option<MetalTarget> {
        let kind = crate::resource::texture_kind(resource)?;
        let texture = crate::metal::texture::texture(resource)?;
        let refused = |why: std::fmt::Arguments| {
            if first_time(kind, 1) {
                tracing::warn!(kind = describe(&kind), ?resource, "a texture of a kind copied back is not: {why}");
            }
        };
        if texture.over_memory() {
            refused(format_args!("it lies in title memory itself (HAYT_DIRECT_TEXTURES)"));
            return None;
        }
        if crate::metal::format::has_depth(texture.format) || crate::metal::format::has_stencil(texture.format) {
            refused(format_args!("a depth/stencil texture"));
            return None;
        }
        let own = texture.small_format().unwrap_or(texture.format);
        if !crate::metal::format::holds_title_texels(own, crate::resource::pc_format(texture.console_format)) {
            refused(format_args!("texels of another size than its memory's (a B4G4R4A4 target made RGBA8)"));
            return None;
        }
        let Some((layout, at, size)) = crate::resource::title_texture(resource) else {
            refused(format_args!("no console layout of one plane inside its memory"));
            return None;
        };
        if !can_tile(&layout, kind, at) {
            refused(format_args!("its layout ({:?}) cannot be tiled", layout.desc.swizzle));
            return None;
        }
        if flow_kind(kind) && crate::metal::poolheap::range_of(at).is_some() {
            refused(format_args!("it lies in the title's alias pool"));
            return None;
        }
        let end = at.checked_add(size).filter(|_| at != 0 && size != 0)?;
        // Mark GPU-written so our tiled write-back to title memory is never
        // mistaken for a title CPU write and re-uploaded to Metal.
        texture.gpu_wrote();
        if first_time(kind, 0) {
            tracing::info!(
                kind = describe(&kind),
                ?resource,
                at = format_args!("{at:#x}"),
                size,
                swizzle = ?layout.desc.swizzle,
                mips = layout.desc.mips,
                "the first texture of a kind copied back written through a bound view (Metal)"
            );
        }
        Some(MetalTarget { texture, layout, ticket: TICKETS.track(resource as usize, at, end) })
    }

    pub(crate) fn owner(&self) -> usize {
        self.ticket.owner
    }

    pub(crate) fn valid(&self) -> bool {
        self.ticket.valid()
    }
}

/// Pooled Metal read-back buffers (64 KiB-aligned so they suballocate from
/// `buf_heaps` without dirtying `MTLResidencySet`): `(alloc_bytes, handle, cpu, idle_since)`.
#[cfg(windows)]
static METAL_FREE: Mutex<Vec<(usize, crate::metal::Handle, usize, u64)>> = Mutex::new(Vec::new());

#[cfg(any(windows, test))]
fn drain_idle_metal_free<T>(
    pool: &mut Vec<(usize, T, usize, u64)>,
    frame: u64,
    keep: usize,
    min_idle: u64,
    max_drop: usize,
) -> Vec<T> {
    let mut out = Vec::new();
    while pool.len() > keep && out.len() < max_drop {
        let Some(idx) = pool.iter().position(|(_, _, _, since)| frame.saturating_sub(*since) >= min_idle) else {
            break;
        };
        out.push(pool.remove(idx).1);
    }
    out
}

/// Under governor pressure, trims idle Metal read-back buffers above a warm
/// floor (oldest first, paced per pass) and buries them outside the lock.
#[cfg(windows)]
pub(crate) fn trim_metal_free(frame: u64) {
    const METAL_FREE_PRESSURE_KEEP: usize = 4;
    const METAL_FREE_IDLE_FRAMES: u64 = 60;
    const METAL_FREE_TRIM_PER_PASS: usize = 2;

    let dropped = {
        let mut free = METAL_FREE.lock().unwrap_or_else(|e| e.into_inner());
        drain_idle_metal_free(&mut free, frame, METAL_FREE_PRESSURE_KEEP, METAL_FREE_IDLE_FRAMES, METAL_FREE_TRIM_PER_PASS)
    };
    for handle in dropped {
        crate::metal::memory::bury(handle);
    }
}

/// Recorded Metal GPU->CPU texture copy-back awaiting GPU completion.
#[cfg(windows)]
pub(crate) struct MetalBack {
    buffer: crate::metal::Handle,
    data: usize,
    bytes: usize,
    alloc_bytes: usize,
    subs: Vec<Sub>,
    mips: u32,
    layout: hayt_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

// SAFETY: `data` points into Metal shared buffer `buffer`, kept alive until Drop.
#[cfg(windows)]
unsafe impl Send for MetalBack {}
#[cfg(windows)]
unsafe impl Sync for MetalBack {}

#[cfg(windows)]
impl Drop for MetalBack {
    fn drop(&mut self) {
        if self.buffer != 0 {
            let mut free = METAL_FREE.lock().unwrap_or_else(|e| e.into_inner());
            if free.len() < 32 {
                free.push((self.alloc_bytes, self.buffer, self.data, crate::frame::current()));
            } else {
                drop(free);
                crate::metal::memory::bury(self.buffer);
            }
        }
    }
}

/// Records Metal blit downloads for every subresource of `target` into a shared
/// read-back buffer; lands into tiled title memory once the GPU finishes.
#[cfg(windows)]
pub(crate) fn record_metal(
    stream: &mut crate::metal::Stream,
    target: MetalTarget,
) -> Option<(Arc<MetalBack>, Arc<crate::metal::texture::MetalTexture>)> {
    if !target.valid() {
        count(STALE, 1);
        return None;
    }
    let m = crate::metal::metal()?;
    let t = target.texture;
    let mips = t.mips.max(1);
    let slices = if t.kind == crate::metal::texture::kind::THREE { 1 } else { t.depth_or_layers.max(1) };
    if (mips, slices) != (target.layout.desc.mips, target.layout.slices) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                mips,
                slices,
                layout = ?target.layout.desc,
                "a Metal texture copied back has other mips or slices: not copied"
            );
        });
        return None;
    }
    let element = u64::from(target.layout.desc.element_bytes);
    if element == 0 {
        return None;
    }
    let from = if t.small_format().is_some() { t.small_twin()?.handle } else { t.handle };
    let mut subs = Vec::with_capacity((mips * slices) as usize);
    let mut total = 0u64;
    for _slice in 0..slices {
        for mip in 0..mips {
            let info = target.layout.mips.get(mip as usize)?;
            let pitch = (u64::from(info.width) * element).next_multiple_of(256);
            let rows = info.height;
            let image = pitch.checked_mul(u64::from(rows))?;
            let offset = total.next_multiple_of(256);
            total = offset.checked_add(image)?;
            subs.push(Sub { offset, pitch: u32::try_from(pitch).ok()?, rows, depth: 1 });
        }
    }
    let bytes = usize::try_from(total).ok().filter(|&b| b > 0)?;
    // Prepare every conversion before recording downloads. If a view cannot
    // be made, the twin may contain older data and must not be published.
    let mut small_sync = crate::metal::Stream::default();
    if from != t.handle {
        for slice in 0..slices {
            for mip in 0..mips {
                if !t.record_small_sync(true, mip, slice, &mut small_sync) {
                    return None;
                }
            }
        }
    }
    // 64 KiB multiple so `make_buffer` suballocates from `buf_heaps` with zero residency churn.
    let alloc_bytes = bytes.next_multiple_of(65536);
    let (buf_handle, buf_cpu) = {
        let mut free = METAL_FREE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = free.iter().rposition(|&(cap, _, _, _)| cap == alloc_bytes) {
            let (_, h, c, _) = free.remove(i);
            (h, c)
        } else {
            drop(free);
            let b = m.new_buffer(alloc_bytes)?;
            (b.handle, b.cpu)
        }
    };
    if from != t.handle {
        stream.append(&small_sync);
        stream.barrier();
    }
    for slice in 0..slices {
        for mip in 0..mips {
            let s = subs[(slice * mips + mip) as usize];
            let mip_w = (t.width >> mip).max(1);
            let mip_h = (t.height >> mip).max(1);
            let image = u64::from(s.pitch) * u64::from(s.rows);
            stream.download(from, mip, slice, [0, 0, 0], [mip_w, mip_h, 1], buf_handle, s.offset, u64::from(s.pitch), image);
        }
    }
    count(RECORDED, 1);
    Some((
        Arc::new(MetalBack {
            buffer: buf_handle,
            data: buf_cpu,
            bytes,
            alloc_bytes,
            subs,
            mips,
            layout: target.layout,
            ticket: target.ticket,
        }),
        t,
    ))
}

#[cfg(windows)]
impl MetalBack {
    /// Title-memory byte range `[start, end)` this copy-back will write into.
    pub(crate) fn range(&self) -> (usize, usize) {
        (self.ticket.at, self.ticket.end)
    }
}

/// Lands completed Metal texture copy-backs in submission order (deduplicating
/// multiple writes to the same texture within one completed batch). Entries
/// cancelled by a timed-out unmap/remap are skipped so late copy-backs never
/// touch a remapped virtual address.
#[cfg(windows)]
pub(crate) fn land_all_metal(
    backs: &[(Arc<MetalBack>, Option<Arc<crate::metal::queue::CpuWriteCancel>>)],
) {
    if backs.is_empty() {
        return;
    }
    let started = std::time::Instant::now();
    let live: Vec<&(Arc<MetalBack>, Option<Arc<crate::metal::queue::CpuWriteCancel>>)> = backs
        .iter()
        .filter(|(b, cancel)| {
            let (start, end) = b.range();
            !cancel.as_ref().is_some_and(|c| c.is_cancelled(start, end))
        })
        .collect();
    if live.is_empty() {
        return;
    }
    let keys: Vec<(usize, usize)> = live.iter().map(|(b, _)| (b.ticket.owner, b.ticket.at)).collect();
    for ((back, cancel), lands) in live.iter().zip(last_of_each(&keys)) {
        if lands {
            let (start, end) = back.range();
            let do_land = || {
                land_raw(&back.ticket, &back.layout, back.mips, &back.subs, back.data, back.bytes);
            };
            match cancel {
                Some(c) => {
                    c.run_if_live(start, end, do_land);
                }
                None => do_land(),
            }
        } else {
            count(LATER, 1);
        }
    }
    count(MICROS, started.elapsed().as_micros() as u64);
}

/// Writes `bytes` into title memory at `at` as the layer writes its other
/// results there: its pages open (no fault on a guarded one) and marked
/// changed in every copy holding them while a kernel copy writes them,
/// which leaves a page that is not mapped alone.
#[cfg(windows)]
fn write_title(at: usize, bytes: &[u8]) {
    let _writing = crate::watch::writing(at, bytes.len());
    crate::host::write_mapped(at as *mut u8, bytes.as_ptr(), bytes.len());
}

#[cfg(test)]
mod tests {
    use super::*;
    use hayt_formats::texture::{Texture, TextureDesc};

    #[test]
    fn title_defaults_add_phone_camera_to_water_kinds() {
        let mut water = parse(Some("on")).unwrap();
        water.push((960, 536, 28));
        assert_eq!(parse(crate::title_defaults::built_in().texture_back.as_deref()), Ok(water));
    }

    #[test]
    fn the_switch_names_its_kinds() {
        let water = vec![
            (256, 256, 41), (256, 256, 16), (64, 64, 16), (128, 128, 36), (256, 256, 61),
            (64, 64, 50), (2048, 128, 62), (4096, 64, 62), (4096, 64, 57),
        ];
        for off in [None, Some(""), Some(" 0 "), Some("OFF")] {
            assert_eq!(parse(off), Ok(Vec::new()), "{off:?}");
        }
        assert_eq!(parse(Some(WATER)), Ok(water.clone()));
        assert_eq!(parse(Some("1")), Ok(water.clone()));
        assert_eq!(parse(Some("on")), Ok(water));
        assert_eq!(parse(Some(" 64x64F16 , 128X128f36,64x64f16, ")), Ok(vec![(64, 64, 16), (128, 128, 36)]));
        // Anything else turns it off, naming the entry.
        assert_eq!(parse(Some("yes")), Err("yes".into()));
        assert_eq!(parse(Some("256x256f41,256x256")), Err("256x256".into()));
        assert_eq!(parse(Some("0x256f41")), Err("0x256f41".into()));
        assert_eq!(parse(Some("256x256f")), Err("256x256f".into()));
    }

    #[test]
    fn the_start_line_names_the_kinds() {
        let line = start_line(&parse(Some("1")).unwrap());
        assert!(line.contains("copied back"), "{line}");
        assert!(line.ends_with(
            "256x256 f41 (R32_FLOAT), 256x256 f16 (R32G32_FLOAT), 64x64 f16 (R32G32_FLOAT), 128x128 f36 (R16G16_UINT), \
             256x256 f61 (R8_UNORM), 64x64 f50 (R8G8_UINT), 2048x128 f62 (R8_UINT), 4096x64 f62 (R8_UINT), 4096x64 f57 (R16_UINT)"
        ));
    }

    /// Each kind of change invalidates only the landings it touches, and a
    /// ticket made afterwards holds.
    #[test]
    fn only_landings_whose_memory_changed_hands_are_off() {
        let tickets = Tickets::new();
        let first = tickets.track(91, 0x1000, 0x2000);
        let next = tickets.track(92, 0x2000, 0x3000);
        let far = tickets.track(93, 0x4000, 0x5000);
        tickets.remapped(0x0f00, 0x200);
        assert!(!first.valid() && next.valid() && far.valid(), "a mapping over the first");
        tickets.remapped(0x3000, 0x1000);
        assert!(next.valid() && far.valid(), "a mapping between the two");
        tickets.replaced(0x2000);
        assert!(!next.valid() && far.valid(), "a texture made where the next lies");
        tickets.released(93);
        assert!(!far.valid(), "the far one's texture released");
        assert!(tickets.track(94, 0x2000, 0x3000).valid());
        assert!(!tickets.while_valid(&far, || panic!("a landing whose memory changed hands")));
        let mut wrote = false;
        assert!(tickets.while_valid(&tickets.track(95, 0x6000, 0x7000), || wrote = true));
        assert!(wrote);
    }

    /// A release while a landing writes waits until the write is done:
    /// the memory cannot go from under it.
    #[test]
    fn a_release_waits_for_the_landing_under_way() {
        use std::time::{Duration, Instant};
        let tickets = Arc::new(Tickets::new());
        let ticket = tickets.track(7, 0x1000, 0x2000);
        let (started, ended) = (Arc::new(AtomicBool::new(false)), Arc::new(Mutex::new(None)));
        let writer = {
            let (tickets, ticket, started, ended) = (tickets.clone(), ticket.clone(), started.clone(), ended.clone());
            std::thread::spawn(move || {
                tickets.while_valid(&ticket, || {
                    started.store(true, Ordering::Release);
                    std::thread::sleep(Duration::from_millis(50));
                    *ended.lock().unwrap() = Some(Instant::now());
                })
            })
        };
        while !started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        tickets.released(7);
        let released = Instant::now();
        assert!(writer.join().unwrap(), "the write began while the ticket held");
        let ended = ended.lock().unwrap().expect("the write ended");
        assert!(ended <= released, "the release went on before the write ended");
        assert!(!ticket.valid());
    }

    /// The host's copyable footprints of a 2D texture of `element` bytes per
    /// texel: offsets aligned to 512, row pitches to 256.
    fn footprints(width: u32, height: u32, element: u32, mips: u32) -> (Vec<Sub>, usize) {
        let (mut subs, mut at) = (Vec::new(), 0u64);
        let mut end = 0;
        for mip in 0..mips {
            let (w, h) = ((width >> mip).max(1), (height >> mip).max(1));
            let pitch = (w * element).next_multiple_of(256);
            at = at.next_multiple_of(512);
            subs.push(Sub { offset: at, pitch, rows: h, depth: 1 });
            // The last row without its padding, as the host counts it.
            end = at as usize + (h as usize - 1) * pitch as usize + (w * element) as usize;
            at += u64::from(pitch) * u64::from(h);
        }
        (subs, end)
    }

    fn layout(swizzle: Swizzle) -> hayt_formats::texture::Layout {
        let t = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth_or_array: 1,
            mips: 3,
            format: 16,
            samples: 1,
            swizzle,
        })
        .unwrap();
        t.planes[0].layout.clone()
    }

    /// A 64x64 R32G32_FLOAT texture of three mips (one of the water's
    /// kinds), in the read-back buffer as the host lays it out, tiled into
    /// title memory: each texel where the console's layout puts it, the
    /// bytes no texel covers as the title had them.
    #[test]
    fn every_mip_is_tiled_where_the_console_reads_it() {
        let layout = layout(Swizzle::SW_4KB_S);
        let (subs, total) = footprints(64, 64, 8, 3);
        let texel = |mip: u32, x: u32, y: u32| ((u64::from(mip) + 1) << 48 | u64::from(y) << 16 | u64::from(x)).to_le_bytes();
        let mut mapped = vec![0xeeu8; total];
        for (mip, s) in subs.iter().enumerate() {
            for y in 0..s.rows {
                for x in 0..(64 >> mip) {
                    let at = s.offset as usize + (y * s.pitch + x * 8) as usize;
                    mapped[at..at + 8].copy_from_slice(&texel(mip as u32, x, y));
                }
            }
        }
        let mut tiled = vec![0xcdu8; layout.size as usize];
        tile_all(&layout, 3, &subs, &mapped, &mut tiled).unwrap();
        let mut covered = vec![false; tiled.len()];
        for mip in 0..3 {
            for y in 0..64 >> mip {
                for x in 0..64 >> mip {
                    let at = layout.offset(mip, x, y, 0).unwrap() as usize;
                    assert_eq!(tiled[at..at + 8], texel(mip, x, y), "mip {mip} ({x}, {y})");
                    covered[at..at + 8].fill(true);
                }
            }
        }
        let kept = tiled.iter().zip(&covered).filter(|&(_, &c)| !c).all(|(&b, _)| b == 0xcd);
        assert!(kept, "the bytes between and after the mips are the title's");
        // A buffer that ends short is refused before anything of the
        // subresource is written.
        let mut again = vec![0xcdu8; layout.size as usize];
        let short = &mapped[..subs[2].offset as usize + 100];
        assert!(matches!(tile_all(&layout, 3, &subs, short, &mut again), Err((Error::TooSmall, 2, 0))));
    }

    #[test]
    fn water_xor_requires_exact_map_and_alignment() {
        for (desc, format) in [(WATER_HEIGHT, 41), (WATER_FLOW, 61)] {
            let map = WaterXor::of(desc).unwrap();
            assert!(map.accepts((256, 256, format), 0x10000));
            assert!(!map.accepts((256, 256, format), 0x11000));
            assert!(!map.accepts((256, 256, format + 1), 0x10000));
        }
        for desc in [
            Desc { width: 128, ..WATER_HEIGHT },
            Desc { depth: 2, ..WATER_FLOW },
            Desc { mips: 2, ..WATER_FLOW },
            Desc { samples: 2, ..WATER_FLOW },
            Desc { block: 4, ..WATER_FLOW },
            Desc { dimension: Dimension::Tex3d, ..WATER_FLOW },
            Desc { element_bytes: 2, ..WATER_FLOW },
            Desc { swizzle: Swizzle::SW_64KB_Z_X, ..WATER_HEIGHT },
        ] {
            assert!(WaterXor::of(desc).is_none());
        }
    }

    #[test]
    fn water_xor_matches_reference_digests_with_padded_rows() {
        let pitch = 1040;
        let mut linear = vec![0xee; 255 * pitch + 1024];
        for (y, row) in linear.chunks_mut(pitch).enumerate() {
            for (x, word) in row[..1024].as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *word = ((y * 256 + x) as u32).to_le_bytes();
            }
        }
        let mut tiled = vec![0xcd; 256 * 1024];
        let short = &linear[..linear.len() - 1];
        assert_eq!(tile_water(WaterXor::Height, Console::SeriesS, &mut tiled, short, pitch), Err(Error::TooSmall));
        assert_eq!(tile_water(WaterXor::Height, Console::SeriesX, &mut tiled[1..], &linear, pitch), Err(Error::TooSmall));
        assert!(tiled.iter().all(|&b| b == 0xcd));
        for (console, expected) in [
            (Console::SeriesS, 0xc0e9_4c4e_1b16_af25),
            (Console::SeriesX, 0x4952_7ce7_01b6_e325),
        ] {
            tile_water(WaterXor::Height, console, &mut tiled, &linear, pitch).unwrap();
            let digest = tiled.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
            });
            assert_eq!(digest, expected, "{console:?}");
        }
    }

    #[test]
    fn water_flow_xor_matches_every_reference_offset_and_digest() {
        // Reference equations expressed per address bit, independently of the production axis tables.
        let shared = [(1, 0), (2, 0), (4, 0), (8, 0), (0, 1), (0, 2), (0, 4), (0, 8)];
        let series_s = [(0x40, 0x50), (0x10, 0x10), (0x20, 0x20), (0x20, 0), (0x40, 0), (0x200, 0x40), (0x80, 0x100), (0x100, 0x80)];
        let series_x = [(0x80, 0x90), (0x10, 0x10), (0x40, 0x20), (0x20, 0x40), (0x140, 0x100), (0, 0x40), (0x80, 0), (0x100, 0x80)];
        const PITCH: usize = 513;
        const BYTES: usize = 65536;
        let mut linear = vec![0xef; 255 * PITCH + 256];
        let mut tiled = vec![0xcd; BYTES + 16];
        // Two independent texel values encode each coordinate pair uniquely.
        // The third pattern is checked against independently generated FNV-1a digests.
        for (console, high, digest) in [
            (Console::SeriesS, series_s, 0xc53b_da21_5e5d_d325),
            (Console::SeriesX, series_x, 0x3dc8_fa6c_acb5_a325),
        ] {
            let mut offsets = Vec::with_capacity(BYTES);
            let mut seen = vec![false; BYTES];
            for y in 0..256usize {
                for x in 0..256usize {
                    let offset = shared.into_iter().chain(high).enumerate().fold(0, |at, (bit, (mx, my))| {
                        at | ((((x & mx).count_ones() ^ (y & my).count_ones()) & 1) as usize) << bit
                    });
                    assert!(!std::mem::replace(&mut seen[offset], true), "{console:?} ({x}, {y})");
                    offsets.push(offset);
                }
            }
            assert!(seen.into_iter().all(|seen| seen));
            for (pattern, texel) in [
                (|x, _| x as u8) as fn(usize, usize) -> u8,
                |_, y| y as u8,
                |x, y| (x * 7 + y * 13 + (x ^ y) * 3) as u8,
                |_, _| 128,
            ].into_iter().enumerate() {
                for (y, row) in linear.chunks_mut(PITCH).enumerate() {
                    for (x, value) in row[..256].iter_mut().enumerate() {
                        *value = texel(x, y);
                    }
                }
                tile_water(WaterXor::Flow, console, &mut tiled, &linear, PITCH).unwrap();
                for (i, &offset) in offsets.iter().enumerate() {
                    assert_eq!(tiled[offset], texel(i % 256, i / 256), "{console:?} texel {i}");
                }
                assert!(tiled[BYTES..].iter().all(|&b| b == 0xcd));
                if pattern == 2 {
                    let actual = tiled[..BYTES].iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
                        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
                    });
                    assert_eq!(actual, digest, "{console:?}");
                }
            }
        }
        tiled.fill(0xcd);
        for pitch in [0, 255, usize::MAX] {
            assert_eq!(tile_water(WaterXor::Flow, Console::SeriesS, &mut tiled, &linear, pitch), Err(Error::TooSmall));
        }
        let short = &linear[..linear.len() - 1];
        assert_eq!(tile_water(WaterXor::Flow, Console::SeriesX, &mut tiled, short, PITCH), Err(Error::TooSmall));
        assert_eq!(tile_water(WaterXor::Flow, Console::SeriesX, &mut tiled[..BYTES - 1], &linear, PITCH), Err(Error::TooSmall));
        assert!(tiled.iter().all(|&b| b == 0xcd));
    }

    /// The maps of pools and rivers are copied back. One a pass drew is tiled as
    /// the console has it, at an address such a target can have; mips and other
    /// layouts of the kind stay refused. Where `water_xor` has a table too, both
    /// give the same bytes.
    #[test]
    fn the_maps_of_pools_and_rivers_are_copied_back() {
        let flow: Vec<Kind> = parse(Some(WATER)).unwrap().into_iter().filter(|&kind| flow_kind(kind)).collect();
        assert_eq!(flow.len(), 5);
        assert!(flow.iter().all(|kind| describe(kind).ends_with("INT)") || describe(kind).ends_with("NORM)")));
        assert!(!flow_kind((256, 256, 62)) && !flow_kind((256, 256, 41)));
        for (width, height, format) in [(256u32, 256u32, 61u32), (64, 64, 50), (4096, 64, 57)] {
            let t = TextureDesc {
                dimension: Dimension::Tex2d,
                width,
                height,
                depth_or_array: 1,
                mips: 1,
                format,
                samples: 1,
                swizzle: Swizzle::SW_64KB_R_X,
            };
            let layout = Texture::new(&t).unwrap().planes[0].layout.clone();
            let kind = (u64::from(width), height, format);
            assert!(render_map(&layout, kind, 0x7000_0000) && !render_map(&layout, kind, 0x7000_1000));
            assert!(!render_map(&layout, (256, 256, 62), 0x7000_0000));
            let (subs, total) = footprints(width, height, layout.desc.element_bytes, 1);
            let mapped: Vec<u8> = (0..total).map(|i| (i % 253) as u8 + 1).collect();
            let (mut tiled, mut straight) = (vec![0u8; layout.size as usize], vec![0u8; layout.size as usize]);
            tile_all(&layout, 1, &subs, &mapped, &mut tiled).unwrap();
            layout.tile_render(pipes(), &mut straight, &mapped, subs[0].pitch as usize).unwrap();
            assert!(tiled == straight, "{kind:?}");
            for other in [TextureDesc { mips: 3, ..t }, TextureDesc { swizzle: Swizzle::SW_64KB_Z_X, ..t }] {
                assert!(!render_map(&Texture::new(&other).unwrap().planes[0].layout, kind, 0x7000_0000));
            }
        }
    }

    /// Other pipe and bank XOR layouts remain refused.
    #[test]
    fn xor_modes_are_not_tiled() {
        let layout = layout(Swizzle::SW_64KB_R_X);
        assert!(!layout.addressable());
        let (subs, total) = footprints(64, 64, 8, 3);
        let mut tiled = vec![0xcdu8; layout.size as usize];
        assert!(matches!(tile_all(&layout, 3, &subs, &vec![0; total], &mut tiled), Err((Error::Unsupported, 0, 0))));
        assert!(tiled.iter().all(|&b| b == 0xcd));
    }

    /// Of a texture copied by several lists of a submission, the last
    /// list's copy lands (a list named twice too); others land in order.
    #[test]
    fn the_last_copy_of_each_texture_lands() {
        let (a, b, c) = ((1, 0x1000), (2, 0x2000), (3, 0x1000));
        assert_eq!(last_of_each(&[]), Vec::<bool>::new());
        assert_eq!(last_of_each(&[a, b, a, c, b]), [false, false, true, true, true]);
        assert_eq!(last_of_each(&[a, a]), [false, true]);
    }

    #[test]
    fn the_frame_line_counts_per_frame() {
        let line = frame_line([8, 4, 2_000_000, 30_000, 2, 1, 0, 0], 2.0);
        assert!(line.contains("2.0 textures/frame landed"), "{line}");
        assert!(line.contains("1.00 MB/frame in 15.0 ms/frame"), "{line}");
        assert!(line.contains("4.0/frame copied on the GPU"), "{line}");
        assert!(line.contains("1.0 left to a later copy"), "{line}");
        assert!(line.contains("0.5 skipped as the title"), "{line}");
    }

    /// A landing writes through pages a copy of the memory guards (the
    /// kernel copy alone leaves them unwritten), and that copy takes the
    /// pages again.
    #[cfg(windows)]
    #[test]
    fn a_landing_writes_through_guarded_pages_and_tells_the_copies_there() {
        use crate::watch::PAGE;
        use crate::watch::tests::{free, pool};
        if !crate::watch::fault_tracking() {
            return; // tracking turned off for this run
        }
        let p = pool(2);
        let copy = crate::watch::track(p, 2 * PAGE, true).expect("a pool is tracked");
        assert_eq!(copy.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)], "guarded now");
        let bytes: Vec<u8> = (0..PAGE + 100).map(|i| (i % 251) as u8 + 1).collect();
        // SAFETY: the pool's committed pages.
        let memory = |at: usize, n: usize| unsafe { std::slice::from_raw_parts(at as *const u8, n) }.to_vec();
        crate::host::write_mapped((p + 50) as *mut u8, bytes.as_ptr(), bytes.len());
        assert!(memory(p, 2 * PAGE).iter().all(|&b| b == 0), "a guarded page refuses the kernel's copy");
        assert!(!copy.changed(p / PAGE) && !copy.changed(p / PAGE + 1));
        write_title(p + 50, &bytes);
        assert_eq!(memory(p + 50, bytes.len()), bytes);
        assert!(memory(p, 50).iter().all(|&b| b == 0), "nothing before it");
        assert!(copy.changed(p / PAGE) && copy.changed(p / PAGE + 1), "the copy takes both pages again");
        drop(copy);
        free(p);
    }

    #[test]
    fn drain_idle_metal_free_respects_warm_floor_idle_age_and_pacing() {
        let mut pool = vec![
            (65536, 10u64, 0, 100),
            (131072, 20, 0, 110),
            (65536, 30, 0, 120),
            (262144, 40, 0, 180),
            (65536, 50, 0, 190),
        ];
        // Too young: nothing drained.
        assert!(drain_idle_metal_free(&mut pool, 150, 2, 60, 2).is_empty());
        assert_eq!(pool.len(), 5);
        // Paced at max_drop=2, oldest first.
        assert_eq!(drain_idle_metal_free(&mut pool, 180, 2, 60, 2), vec![10, 20]);
        assert_eq!(pool.len(), 3);
        // Next pass drains entry 30, then stops at warm floor keep=2.
        assert_eq!(drain_idle_metal_free(&mut pool, 300, 2, 60, 2), vec![30]);
        assert_eq!(pool.len(), 2);
        assert!(drain_idle_metal_free(&mut pool, 400, 2, 60, 2).is_empty());
        assert_eq!(pool.iter().map(|e| e.1).collect::<Vec<_>>(), vec![40, 50]);
    }
}
