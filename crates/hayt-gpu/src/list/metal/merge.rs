//! `HAYT_METAL_MERGE_DRAWS` ([`crate::mesh_run`]): the recording's side of neighbouring mesh draws
//! run as one. Every draw is recorded as ever; when its pass ends, the commands of each run are
//! taken out of the stream, the merged draw is put in their place, and what adds up the runs'
//! groups goes ahead of the pass.

use super::{ArgFixes, Recording};
use crate::mesh_run::{Args, Draw, Groups, Run, Runs};
use crate::metal::Handle;
use crate::metal::stream::{ArgFix, Indirect, RenderStage, Stream};
use crate::pipeline::metal::{MergedPipeline, MetalPipeline};

/// What the draws of a run share besides their arguments.
#[derive(Clone, Copy)]
pub(super) struct Key {
    pipeline: &'static MetalPipeline,
    /// The Metal pipeline and the depth state bound for them.
    bound: (Handle, Handle),
    heaps: (Handle, Handle),
}

impl PartialEq for Key {
    fn eq(&self, other: &Key) -> bool {
        std::ptr::eq(self.pipeline, other.pipeline) && self.bound == other.bound && self.heaps == other.heaps
    }
}

pub(super) type PassRuns = Runs<Key, ArgFix>;

/// Bytes of the summing program's arguments: its constants, then the addresses of the records,
/// the run's table and the count of draws left out.
const SUM_ARGS: usize = 40;
const SUM_RECORDS_AT: usize = 4 * hayt_shader::emit::RUN_SUM_CONSTANTS as usize;

/// `HAYT_METAL_MESH_N00`, as the library reads it for the list's clamp.
fn n00() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HAYT_METAL_MESH_N00").is_ok_and(|v| v.trim().parse::<i32>().unwrap_or(0) != 0))
}

impl Recording {
    /// The mesh draw of `p` just recorded, the last command of the open pass, may be in a run.
    pub(super) fn merge_draw(&mut self, p: &'static MetalPipeline, groups: Groups) {
        let Some(slot) = &p.merge else { return };
        // A pass that counts samples counts those the depth test passes, which the order decides.
        let (None, Some(bound)) = (self.active_occlusion, self.pass_rpipe) else { return };
        let stages = &self.stage_args[..p.stages.len()];
        let Some((RenderStage::Mesh, mesh, fixes)) = stages.first() else { return };
        let user = p.layout.stages[0].user_data.map_or(0, |(_, dwords)| dwords as usize * 4);
        // User data that is written again at submission (a root view's place) could not be in a table.
        if !fixes.iter().all(|f| matches!(f, ArgFix::Gpu { byte, .. } if *byte >= user)) {
            return;
        }
        let draw = Draw {
            key: Key { pipeline: p, bound, heaps: self.heap_handles() },
            words: self.args_word..self.current.stream.word_len(),
            mesh: Args { bytes: mesh, fixes },
            user,
            pixel: stages.get(1).map(|(_, bytes, fixes)| Args { bytes, fixes }),
            groups,
        };
        if self.runs.draw(&draw).is_none() {
            return;
        }
        // Long enough: the merged draw's arguments, while the roots are this draw's.
        let Some(merged) = slot.ready() else { return };
        let (mut bytes, mut fixes) = (Vec::new(), ArgFixes::default());
        if self.arguments_into(&merged.mesh, 0, false, &mut bytes, &mut fixes)
            && merged.table_at + 8 <= bytes.len()
            && let Some(run) = self.runs.last()
        {
            run.args = Some((bytes, fixes.to_vec()));
        }
    }

    /// The pass has ended: its runs are drawn as one draw each.
    pub(super) fn merge_runs(&mut self) {
        let runs = self.runs.end();
        if runs.is_empty() {
            return;
        }
        let start = self.runs.start;
        let mut ahead = Stream::default();
        let mut edits = Vec::with_capacity(runs.len() + 1);
        for run in runs {
            if let Some(draw) = self.merged_draw(&run, &mut ahead) {
                edits.push((run.words, draw));
            }
        }
        if edits.is_empty() {
            return;
        }
        if !ahead.is_empty() {
            // After what writes the records, and before the pass that reads the tables.
            let mut block = Stream::default();
            block.barrier();
            block.append(&ahead);
            block.barrier();
            let moved = block.word_len();
            edits.insert(0, (start..start, block));
            for write in &mut self.live_pass_writes {
                if write.actions_word >= start {
                    write.actions_word += moved;
                }
            }
        }
        self.current.stream.edit(start, &edits);
    }

    /// The commands of `run` as one draw; the dispatch that adds up its groups, if it has indirect
    /// draws, goes to `ahead`.
    fn merged_draw(&mut self, run: &Run<Key, ArgFix>, ahead: &mut Stream) -> Option<Stream> {
        let Key { pipeline, bound, heaps } = run.key;
        let merged: &MergedPipeline = pipeline.merge.as_ref()?.ready()?;
        let (bytes, fixes) = run.args.as_ref()?;
        // Read through one view, so the title memory between the records must be of one piece.
        let records = match run.records() {
            Some((va, len)) => Some((va, len, self.translate_cached(va, len).filter(|p| p.left as u64 >= len)?.gpu)),
            None => None,
        };
        let words = run.table();
        let (buffer, offset, cpu) = self.current.rect_room(words.len() * 4)?;
        let table = self.current.rect_arenas.last()?.0.gpu + offset;
        // SAFETY: the room is of that many bytes, aligned to 256, and this recording's alone.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), cpu.cast::<u32>(), words.len()) };

        let mut draw = Stream::default();
        draw.render_pipeline(merged.mesh.handle, bound.1);
        let mut bytes = bytes.clone();
        bytes[merged.table_at..merged.table_at + 8].copy_from_slice(&table.to_le_bytes());
        draw.args(RenderStage::Mesh, heaps, &bytes);
        draw.fix_bytes(fixes);
        if let Some((bytes, fixes)) = &run.pixel {
            draw.args(RenderStage::Fragment, heaps, bytes);
            draw.fix_bytes(fixes);
        }
        match (records, run.direct()) {
            (Some((va, len, gpu)), _) => {
                let mut sum = [0u8; SUM_ARGS];
                sum[..4].copy_from_slice(&u32::from(n00()).to_le_bytes());
                for (k, address) in [gpu, table, merged.lost].into_iter().enumerate() {
                    sum[SUM_RECORDS_AT + 8 * k..][..8].copy_from_slice(&address.to_le_bytes());
                }
                ahead.dispatch(merged.sum, [1, 1, 1], heaps, &sum, [1, 1, 1]);
                ahead.fix_bytes(&[ArgFix::Gpu { byte: SUM_RECORDS_AT, va, len }]);
                let at = offset + 4 * u64::from(hayt_shader::emit::RUN_GROUPS);
                draw.indirect(Indirect::Mesh { threads: merged.mesh.threads }, (buffer, at), 12, 1, None, crate::indirect::widest());
            }
            (None, Some(groups)) => draw.draw_mesh([groups, 1, 1], merged.mesh.threads),
            (None, None) => return None,
        }
        // What the pass's next draws take to be bound.
        draw.render_pipeline(bound.0, bound.1);
        Some(draw)
    }
}
