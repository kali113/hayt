//! `HAYT_METAL_MESH_PULL`: mesh programs run as compute before their pass. Apple GPU families 7
//! and 8 (M1, M2) have no mesh stage in their GPU: Metal runs one as a compute pass of its own,
//! a draw at a time. Here the mesh program's compute form (`hayt_shader::emit::translate_mesh_pull`)
//! writes its vertices and indices to a scratch ring before the render pass, and the pass draws
//! them with a plain indexed indirect draw. Adapted from earlier GPL-3.0-or-later projects (see
//! NOTICE).
//!
//! The ring is used a pass at a time: each pass claims from its start, and its kernels run after
//! the render passes before it have read theirs, as any compute work runs after the draws before
//! it, so frames in flight never share a place. A draw that does not fit draws nothing and is
//! counted; the first one seen (by a later frame, when the GPU has run it) sends every mesh draw
//! back to the mesh route for the rest of the run. So the worst case is missing geometry in the
//! few frames in flight, once.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use hayt_shader::emit::{PULL_OVERFLOWS_AT, PULL_PREP_CONSTANTS, PULL_RECORD_BYTES, PULL_RECORDS_AT};

use crate::metal::Handle;

/// The most draws of one pass that are pulled; further ones stay mesh draws.
pub(crate) const MOST_DRAWS: usize = 8192;

/// Where the draws' vertices and indices start.
const DATA_AT: u64 = (PULL_RECORDS_AT as u64 + MOST_DRAWS as u64 * PULL_RECORD_BYTES as u64).next_multiple_of(4096);

/// The ring's size in MiB (`HAYT_METAL_MESH_PULL`, which the run configuration sets by chip and
/// memory); 0 turns the route off.
pub(crate) fn ring_mib() -> u64 {
    static MIB: OnceLock<u64> = OnceLock::new();
    *MIB.get_or_init(|| {
        let asked = std::env::var("HAYT_METAL_MESH_PULL").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
        // (The indices are 32-bit words and the records' places 32-bit bytes.)
        asked.min(2048)
    })
}

/// The scratch ring and the program that claims places in it.
pub(crate) struct Ring {
    pub(crate) handle: Handle,
    pub(crate) gpu: u64,
    cpu: usize,
    bytes: u64,
    pub(crate) prep: Handle,
}

impl Ring {
    /// The byte of the record of a pass's draw `index`.
    pub(crate) fn record(index: usize) -> u64 {
        u64::from(PULL_RECORDS_AT) + index as u64 * u64::from(PULL_RECORD_BYTES)
    }

    /// The preparing program's constants for draw `index` of a pass: a mesh program of `threads`
    /// a group writing `stride` bytes a vertex; `direct` groups, or none for groups read from the
    /// title's record (`n00`: with a record of `(x, 0, 0)` counted as `(x, 1, 1)`,
    /// `HAYT_METAL_MESH_N00`).
    pub(crate) fn constants(&self, index: usize, threads: u32, stride: u32, direct: Option<u32>, n00: bool) -> [u32; PULL_PREP_CONSTANTS as usize] {
        let size = self.bytes - DATA_AT;
        let a_group = u64::from(threads) * u64::from(stride + hayt_shader::emit::PULL_INDEX_BYTES);
        // (And no draw of more indices than the list's clamp passes on whole, 2^24.)
        let most = ((size - u64::from(stride)) / a_group.max(1)).min((1 << 24) / (3 * u64::from(threads)).max(1));
        [
            Self::record(index) as u32,
            DATA_AT as u32,
            size as u32,
            threads,
            stride,
            most.min(u64::from(u32::MAX)) as u32,
            direct.unwrap_or(0),
            match direct {
                Some(_) => 0,
                None => 1 + u32::from(n00),
            },
        ]
    }

    /// Draws that did not fit, as far as the GPU has run.
    fn overflows(&self) -> u32 {
        // SAFETY: the ring is a live shared buffer; the GPU writes this word atomically.
        unsafe { std::ptr::read_volatile((self.cpu + PULL_OVERFLOWS_AT as usize) as *const u32) }
    }
}

/// The ring, made at the first mesh draw that would be pulled; `None` where that fails, and then
/// for the whole run, so no draw is ever recorded as pulled without it.
fn ring() -> Option<&'static Ring> {
    static RING: OnceLock<Option<Ring>> = OnceLock::new();
    RING.get_or_init(|| {
        let made = make();
        match &made {
            Some(r) => tracing::info!(mib = r.bytes >> 20, "HAYT_METAL_MESH_PULL: mesh draws run as compute before their pass"),
            None => tracing::warn!(mib = ring_mib(), "HAYT_METAL_MESH_PULL: no scratch ring or preparing program; mesh draws stay mesh draws"),
        }
        made
    })
    .as_ref()
}

fn make() -> Option<Ring> {
    let m = crate::metal::metal()?;
    let bytes = ring_mib() << 20;
    if bytes <= DATA_AT {
        return None;
    }
    let program = hayt_shader::emit::mesh_pull_prep(crate::mac_switches::air_bounds_check());
    let container = hayt_shader::emit::air::extract_hair_part(&program)?;
    let prep = match m.compute_pipeline(container) {
        Ok(p) => p.handle,
        Err(e) => {
            tracing::warn!(error = %e, "HAYT_METAL_MESH_PULL: the preparing program was refused");
            return None;
        }
    };
    let buffer = m.new_buffer(bytes as usize)?;
    // SAFETY: the buffer is `bytes` long and nothing uses it yet.
    unsafe { std::ptr::write_bytes(buffer.cpu as *mut u8, 0, DATA_AT as usize) };
    Some(Ring { handle: buffer.handle, gpu: buffer.gpu, cpu: buffer.cpu, bytes, prep })
}

/// Whether a draw recorded now may be pulled, and into which ring. The overflow count is read
/// once a frame, at the first draw of a new one, so the route changes at a frame's start.
pub(crate) fn usable() -> Option<&'static Ring> {
    static OFF: AtomicBool = AtomicBool::new(false);
    static SEEN: AtomicU64 = AtomicU64::new(u64::MAX);
    if ring_mib() == 0 || OFF.load(Ordering::Relaxed) {
        return None;
    }
    let ring = ring()?;
    let frame = crate::frame::current();
    if SEEN.swap(frame, Ordering::Relaxed) != frame {
        let lost = ring.overflows();
        if lost != 0 {
            OFF.store(true, Ordering::Relaxed);
            tracing::warn!(
                draws = lost,
                mib = ring.bytes >> 20,
                "HAYT_METAL_MESH_PULL: draws did not fit the scratch ring and drew nothing; mesh draws stay mesh draws from here on"
            );
            return None;
        }
    }
    Some(ring)
}
