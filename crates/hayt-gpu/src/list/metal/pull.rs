//! `HAYT_METAL_MESH_PULL` ([`crate::metal::mesh_pull`]): the recording's side of mesh draws run
//! as compute. A pulled draw is recorded in its pass as an indexed indirect draw of the ring;
//! when the pass ends, what its draws' kernels need is put ahead of it in the stream.

use super::{ArgFixes, Recording};
use crate::metal::mesh_pull::{self, Ring};
use crate::metal::stream::{ArgFix, Indirect, Stream};
use crate::pipeline::metal::{MetalPipeline, PullPipeline};

/// Bytes of the preparing program's arguments: its constants, the title's record and the ring.
const PREP_ARGS: usize = 48;
/// Where the record's address is in them.
const PREP_RECORD_AT: usize = 32;

/// Where a mesh draw's group count is.
#[derive(Clone, Copy)]
pub(super) enum Groups {
    /// A direct dispatch of this many in x.
    Direct(u32),
    /// The title's indirect record at this address (x, y, z).
    Record(u64),
}

/// The pulled draws of the open pass, and what decides whether the next one may be.
#[derive(Default)]
pub(super) struct PullPass {
    /// The stream's word where the pass starts.
    start: usize,
    /// Barriers recorded before it.
    barriers: usize,
    /// Whether a draw of it so far writes memory or views.
    writes: bool,
    jobs: Vec<Job>,
}

struct Job {
    ring: &'static Ring,
    prep: [u8; PREP_ARGS],
    /// The title address of the record the preparing program reads.
    record: Option<u64>,
    kernel: crate::metal::Handle,
    threads: [u64; 3],
    heaps: (crate::metal::Handle, crate::metal::Handle),
    arguments: Vec<u8>,
    fixes: ArgFixes,
}

impl PullPass {
    /// A render pass starts at word `start` of `stream`.
    pub(super) fn open(&mut self, stream: &Stream) {
        self.start = stream.word_len();
        self.barriers = stream.barriers();
        self.writes = false;
        self.jobs.clear();
    }

    /// Whether a mesh draw of the open pass may run ahead of it: not after a barrier that may
    /// order it behind what an earlier draw of the pass wrote, and while the pass has places left.
    fn takes(&self, stream: &Stream) -> bool {
        !(self.writes && stream.barriers() != self.barriers) && self.jobs.len() < mesh_pull::MOST_DRAWS
    }
}

/// `HAYT_METAL_MESH_N00` (on unless 0, as the library reads it for the list's clamp).
fn n00() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAYT_METAL_MESH_N00").map_or(true, |v| v.trim().parse::<i32>().unwrap_or(0) != 0))
}

impl Recording {
    /// The pulled form a draw of `p` with `groups` may take, and its ring; decided again for the
    /// pass it lands in ([`Recording::pull_job`]).
    pub(super) fn pull_form(p: &'static MetalPipeline, groups: Option<Groups>) -> Option<(&'static PullPipeline, &'static Ring, Groups)> {
        let groups = groups?;
        let pull = p.pull.as_deref()?;
        Some((pull, mesh_pull::usable()?, groups))
    }

    /// Takes the next draw of the open pass as a pulled one: writes its record's and the ring's
    /// addresses into the kernel's `arguments` and keeps what the pass's start needs of it. The
    /// byte of its record in the ring, or `None` where it stays a mesh draw.
    pub(super) fn pull_job(
        &mut self,
        (pull, ring, groups): (&PullPipeline, &'static Ring, Groups),
        heaps: (crate::metal::Handle, crate::metal::Handle),
        arguments: &mut [u8],
        fixes: &ArgFixes,
    ) -> Option<u64> {
        if !self.pull.takes(&self.current.stream) {
            return None;
        }
        let index = self.pull.jobs.len();
        let at = Ring::record(index);
        arguments.get_mut(pull.record_at..pull.record_at + 8)?.copy_from_slice(&(ring.gpu + at).to_le_bytes());
        arguments.get_mut(pull.ring_at..pull.ring_at + 8)?.copy_from_slice(&ring.gpu.to_le_bytes());
        let (direct, record, source) = match groups {
            // (The record read for a direct draw is the ring's own first words, never used.)
            Groups::Direct(x) => (Some(x), None, ring.gpu),
            Groups::Record(va) => (None, Some(va), self.translate_cached(va, 12).filter(|p| p.left >= 12)?.gpu),
        };
        let threads = pull.compute.threads;
        let a_group = u32::try_from(threads.iter().product::<u64>()).ok()?;
        let constants = ring.constants(index, a_group, pull.stride, direct, n00());
        let mut prep = [0u8; PREP_ARGS];
        for (to, from) in prep.as_chunks_mut::<4>().0.iter_mut().zip(constants) {
            *to = from.to_le_bytes();
        }
        prep[PREP_RECORD_AT..PREP_RECORD_AT + 8].copy_from_slice(&source.to_le_bytes());
        prep[PREP_RECORD_AT + 8..].copy_from_slice(&ring.gpu.to_le_bytes());
        self.pull.jobs.push(Job {
            ring,
            prep,
            record,
            kernel: pull.compute.handle,
            threads,
            heaps,
            arguments: arguments.to_vec(),
            fixes: fixes.clone(),
        });
        Some(at)
    }

    /// The indexed draw, in the pass, of the pulled draw whose record is at byte `record`.
    pub(super) fn pulled_draw(&mut self, ring: &Ring, record: u64) {
        let what = Indirect::Indexed { primitive: 3, wide: true, index: (ring.handle, 0) };
        let at = record + u64::from(hayt_shader::emit::PULL_DRAW_AT);
        self.current.stream.indirect(what, (ring.handle, at), 20, 1, None, crate::indirect::widest());
    }

    /// Notes what a draw of the open pass writes ([`PullPass::takes`]).
    pub(super) fn pull_noted(&mut self, writes: bool) {
        self.pull.writes |= writes;
    }

    /// The pass has ended: the claims and kernels of its pulled draws go ahead of it.
    pub(super) fn pull_flush(&mut self) {
        if self.pull.jobs.is_empty() {
            return;
        }
        let jobs = std::mem::take(&mut self.pull.jobs);
        let block = pull_block(&jobs);
        let start = self.pull.start;
        let moved = self.current.stream.splice(start, &block);
        for write in &mut self.live_pass_writes {
            if write.actions_word >= start {
                write.actions_word += moved;
            }
        }
        self.pull.jobs = jobs;
        self.pull.jobs.clear();
    }
}

/// The commands ahead of a pass with pulled draws: the ring's claim set back (after what drew
/// before has read it), a claim a draw, then a kernel a draw.
fn pull_block(jobs: &[Job]) -> Stream {
    let mut block = Stream::default();
    let Some(first) = jobs.first() else { return block };
    let ring = first.ring;
    block.barrier();
    block.fill(ring.handle, u64::from(hayt_shader::emit::PULL_CURSOR_AT), 4, 0);
    block.barrier();
    for job in jobs {
        block.dispatch(ring.prep, [1, 1, 1], job.heaps, &job.prep, [1, 1, 1]);
        if let Some(va) = job.record {
            block.fix_bytes(&[ArgFix::Gpu { byte: PREP_RECORD_AT, va, len: 12 }]);
        }
    }
    block.barrier();
    for (index, job) in jobs.iter().enumerate() {
        let what = Indirect::Dispatch { pipeline: job.kernel, threads: job.threads, heaps: job.heaps, arguments: &job.arguments };
        let at = Ring::record(index) + u64::from(hayt_shader::emit::PULL_DISPATCH_AT);
        block.indirect(what, (ring.handle, at), 12, 1, None, crate::indirect::widest());
        block.fix_bytes(&job.fixes);
    }
    block.barrier();
    block
}
