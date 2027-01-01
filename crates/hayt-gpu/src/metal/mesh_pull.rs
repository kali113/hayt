//! `HAYT_METAL_MESH_PULL`: mesh programs run as compute before their pass. Apple GPU families 7
//! and 8 (M1, M2) have no mesh stage in their GPU: Metal runs one as a compute pass of its own,
//! a draw at a time. Here the mesh program's compute form (`hayt_shader::emit::translate_mesh_pull`)
//! writes its vertices and indices to a scratch ring before the render pass, and the pass draws
//! them with a plain indexed indirect draw. Adapted from earlier GPL-3.0-or-later projects (see
//! NOTICE).
//!
//! The ring is used a pass at a time: each pass claims from its start, and its kernels run after
//! the render passes before it have read theirs, as any compute work runs after the draws before
//! it, so frames in flight never share a place. Or, where no pass needs more than three quarters
//! of a half, in halves by turns, so that kernels may run beside the drawing of the pass before
//! (`crate::pull_ring`). A draw that does not fit draws nothing and is counted; the first one seen
//! (by a later frame, when the GPU has run it) makes a halved ring whole again, and with a whole
//! one sends every mesh draw back to the mesh route for the rest of the run. So the worst case is
//! missing geometry in the few frames in flight, once for each.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use hayt_shader::emit::{PULL_CROWDED_AT, PULL_OVERFLOWS_AT, PULL_PREP_CONSTANTS};

use crate::metal::Handle;
pub(crate) use crate::pull_ring::MOST_DRAWS;
use crate::pull_ring::{DATA_AT, Region, Use};

/// The ring's size in MiB; 0 turns the route off.
pub(crate) use crate::mac_switches::mesh_pull_mib as ring_mib;

/// The scratch ring and the program that claims places in it.
pub(crate) struct Ring {
    pub(crate) handle: Handle,
    pub(crate) gpu: u64,
    cpu: usize,
    pub(crate) bytes: u64,
    pub(crate) prep: Handle,
}

impl Ring {
    /// The preparing program's constants for draw `index` of a pass that has `part` of the ring: a mesh program of `threads`
    /// a group writing `stride` bytes a vertex; `direct` groups, or none for groups read from the
    /// title's record (`n00`: with a record of `(x, 0, 0)` counted as `(x, 1, 1)`,
    /// `HAYT_METAL_MESH_N00`).
    pub(crate) fn constants(part: &Region, index: usize, threads: u32, stride: u32, direct: Option<u32>, n00: bool) -> [u32; PULL_PREP_CONSTANTS as usize] {
        let size = part.size;
        let a_group = u64::from(threads) * u64::from(stride + hayt_shader::emit::PULL_INDEX_BYTES);
        // (And no draw of more indices than the list's clamp passes on whole, 2^24.)
        let most = ((size - u64::from(stride)) / a_group.max(1)).min((1 << 24) / (3 * u64::from(threads)).max(1));
        [
            part.record(index) as u32,
            part.data as u32,
            size as u32,
            threads,
            stride,
            most.min(u64::from(u32::MAX)) as u32,
            direct.unwrap_or(0),
            match direct {
                Some(_) => 0,
                None => 1 + u32::from(n00),
            },
            part.header as u32,
            part.line as u32,
            0,
            0,
        ]
    }

    /// Draws that did not fit, and that ended past their part's line, as far as the GPU has run.
    fn counts(&self) -> [u32; 2] {
        [PULL_OVERFLOWS_AT, PULL_CROWDED_AT].map(|at| {
            [0, 1]
                .map(|side| Region::of(self.bytes, true, side).header as usize + at as usize)
                // SAFETY: the ring is a live shared buffer; the GPU writes these words atomically.
                .map(|at| unsafe { std::ptr::read_volatile((self.cpu + at) as *const u32) })
                .into_iter()
                .fold(0, u32::wrapping_add)
        })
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

static OFF: AtomicBool = AtomicBool::new(false);
static HALVED: AtomicBool = AtomicBool::new(false);

/// Whether passes of a stream begun now take turns in the ring's halves.
pub(crate) fn halved() -> bool {
    HALVED.load(Ordering::Relaxed)
}

/// Whether a draw recorded now may be pulled, and into which ring. The counts are read once a
/// frame, at the first draw of a new one, so the route and the ring's use change at a frame's start.
pub(crate) fn usable() -> Option<&'static Ring> {
    static SEEN: AtomicU64 = AtomicU64::new(u64::MAX);
    static USE: Mutex<Use> = Mutex::new(Use::Trying(0));
    if ring_mib() == 0 || OFF.load(Ordering::Relaxed) {
        return None;
    }
    let ring = ring()?;
    let frame = crate::frame::current();
    if SEEN.swap(frame, Ordering::Relaxed) != frame {
        let [lost, crowded] = ring.counts();
        let mut now = USE.lock().unwrap_or_else(|e| e.into_inner());
        let before = *now;
        *now = before.next(lost, crowded, crate::pull_ring::overlap());
        HALVED.store(*now == Use::Halves, Ordering::Relaxed);
        OFF.store(*now == Use::Off, Ordering::Relaxed);
        match (before, *now) {
            (Use::Trying(_), Use::Halves) => {
                tracing::info!("HAYT_METAL_PULL_OVERLAP: mesh draws run as compute beside the drawing before them, in halves of the scratch ring");
            }
            (Use::Halves, Use::Whole(..)) => {
                tracing::info!(draws = lost, "HAYT_METAL_PULL_OVERLAP: half the scratch ring is too little for a pass (draws: lost, if any); it is used whole from here on, behind the drawing before");
            }
            (_, Use::Off) => {
                tracing::warn!(
                    draws = lost,
                    mib = ring.bytes >> 20,
                    "HAYT_METAL_MESH_PULL: draws did not fit the scratch ring and drew nothing; mesh draws stay mesh draws from here on"
                );
                return None;
            }
            _ => {}
        }
    }
    Some(ring)
}
