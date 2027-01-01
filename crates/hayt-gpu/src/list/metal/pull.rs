//! `HAYT_METAL_MESH_PULL` ([`crate::metal::mesh_pull`]): the recording's side of mesh draws run
//! as compute. A pulled draw is recorded in its pass as an indexed indirect draw of the ring;
//! when the pass ends, what its draws' kernels need is put ahead of it in the stream.

use super::{ArgFixes, Recording};
use crate::metal::mesh_pull::{self, Ring};
use crate::metal::stream::{ArgFix, Indirect, Stream};
use crate::pipeline::metal::{MetalPipeline, PullPipeline};
use crate::pull_ring::{Mark, Region};

/// Bytes of the preparing program's arguments: its constants, the title's record and the ring.
const PREP_ARGS: usize = PREP_RECORD_AT + 16;
/// Where the record's address is in them.
const PREP_RECORD_AT: usize = 4 * hayt_shader::emit::PULL_PREP_CONSTANTS as usize;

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
    /// Barriers recorded before the pass.
    barriers: usize,
    /// Whether a draw of it so far writes memory or views.
    writes: bool,
    jobs: Vec<Job>,
    /// The ring and the part of it the pass's jobs write.
    place: Option<(&'static Ring, Region)>,
}

struct Job {
    prep: [u8; PREP_ARGS],
    /// The title address of the record the preparing program reads.
    record: Option<u64>,
    kernel: crate::metal::Handle,
    threads: [u64; 3],
    heaps: (crate::metal::Handle, crate::metal::Handle),
    arguments: Vec<u8>,
    fixes: ArgFixes,
    /// The kernel may read a texture.
    textures: bool,
}

impl PullPass {
    /// A render pass starts at the end of `stream`.
    pub(super) fn open(&mut self, stream: &Stream) {
        // (What draws wrote is settled when their pass ends.)
        self.barriers = stream.barriers();
        self.jobs.clear();
        self.place = None;
    }

    /// Whether a mesh draw of the open pass may run ahead of it: not after a barrier that may
    /// order it behind what an earlier draw of the pass wrote, and while the pass has places left.
    fn takes(&self, stream: &Stream) -> bool {
        !(self.writes && stream.barriers() != self.barriers) && self.jobs.len() < mesh_pull::MOST_DRAWS
    }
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
        let part = match self.pull.place {
            Some((_, part)) => part,
            None => self.current.stream.pulls.region(ring.bytes, mesh_pull::halved),
        };
        let at = part.record(index);
        arguments.get_mut(pull.record_at..pull.record_at + 8)?.copy_from_slice(&(ring.gpu + at).to_le_bytes());
        arguments.get_mut(pull.ring_at..pull.ring_at + 8)?.copy_from_slice(&ring.gpu.to_le_bytes());
        let (direct, record, source) = match groups {
            // (The record read for a direct draw is the ring's own first words, never used.)
            Groups::Direct(x) => (Some(x), None, ring.gpu),
            Groups::Record(va) => (None, Some(va), self.translate_cached(va, 12).filter(|p| p.left >= 12)?.gpu),
        };
        let threads = pull.compute.threads;
        let a_group = u32::try_from(threads.iter().product::<u64>()).ok()?;
        let constants = Ring::constants(&part, index, a_group, pull.stride, direct, crate::mesh_run::n00());
        let mut prep = [0u8; PREP_ARGS];
        for (to, from) in prep.as_chunks_mut::<4>().0.iter_mut().zip(constants) {
            *to = from.to_le_bytes();
        }
        prep[PREP_RECORD_AT..PREP_RECORD_AT + 8].copy_from_slice(&source.to_le_bytes());
        prep[PREP_RECORD_AT + 8..].copy_from_slice(&ring.gpu.to_le_bytes());
        self.pull.place = Some((ring, part));
        self.pull.jobs.push(Job {
            prep,
            record,
            kernel: pull.compute.handle,
            threads,
            heaps,
            arguments: arguments.to_vec(),
            fixes: fixes.clone(),
            textures: pull.textures,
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

    /// The pass has ended: the claims and kernels of its pulled draws, to go ahead of it.
    pub(super) fn pull_block(&mut self) -> Stream {
        let jobs = std::mem::take(&mut self.pull.jobs);
        let textures = (!jobs.is_empty()).then(|| jobs.iter().any(|j| j.textures));
        let mark = self.current.stream.pulls.passed(self.pull.writes, textures);
        let block = match self.pull.place.take() {
            Some((ring, part)) => pull_block(ring, &part, &jobs, mark),
            None => Stream::default(),
        };
        self.pull.writes = false;
        block
    }
}

/// The commands ahead of a pass with pulled draws: the claim of its part of the ring set back (after
/// what drew before has read it), a claim a draw, then a kernel a draw.
fn pull_block(ring: &Ring, part: &Region, jobs: &[Job], mark: Mark) -> Stream {
    let mut block = Stream::default();
    let edge = |block: &mut Stream, end: bool| match mark.flags(end) {
        None => block.barrier(),
        Some(flags) => block.barrier_pull(flags),
    };
    edge(&mut block, false);
    block.fill(ring.handle, part.header + u64::from(hayt_shader::emit::PULL_CURSOR_AT), 4, 0);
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
        let at = part.record(index) + u64::from(hayt_shader::emit::PULL_DISPATCH_AT);
        block.indirect(what, (ring.handle, at), 12, 1, None, crate::indirect::widest());
        block.fix_bytes(&job.fixes);
    }
    edge(&mut block, true);
    block
}
