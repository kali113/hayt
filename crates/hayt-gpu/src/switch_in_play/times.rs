//! Adds up what the bridge measured: by frame, then by turn, and for ours and all as main by compute pipeline.

use std::collections::{BTreeMap, HashMap, VecDeque};

use super::stats::{self, METRICS, Turn};
use super::{ALL, OURS, Over};
use crate::queue_overlap::{BUFFER, Lane, Row, lane_of};

/// What the title's threads tell, in its order.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Note {
    /// Submission `id` has work of frame `frame`.
    Sent { id: u32, frame: u64 },
    /// It did not reach the GPU.
    Failed(u32),
    /// Frame `frame` was presented at `at` ns, `took` ns after the one before. `counted`: its turn and variant.
    Frame { frame: u64, at: u64, took: u64, counted: Option<(u32, usize)> },
    /// `cpu`: processor time of the process for each ns from the turn's start to its end.
    Over { over: Over, variant: usize, cpu: f64 },
}

#[derive(Default)]
struct Submission {
    frame: u64,
    rows: Vec<Row>,
    whole: Vec<(u64, u64)>,
    back: u32,
    of: u32,
    failed: bool,
}

struct Frame {
    frame: u64,
    at: u64,
    took: u64,
    counted: Option<(u32, usize)>,
}

#[derive(Default)]
struct Sum {
    frames: u32,
    /// Frame times ended, first and last (ns).
    span: Option<(u64, u64)>,
    sum: [f64; METRICS],
}

/// One pipeline (or 0: copies, fills and Hayt's own programs; 1: ray structures), for ours and for all as main.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Pipe {
    /// ms in all, and of that in encoders it had for itself.
    pub(crate) ms: [f64; 2],
    pub(crate) alone: [f64; 2],
    /// What one of its commands takes, as far as is known (ms; 0: nothing known).
    one: [f64; 2],
}

/// How much an encoder with several pipelines gives to each: by how many commands it has of them and what one of each is
/// thought to take, which every encoder corrects a little by what it really took. Exact for those that had encoders for
/// themselves, an estimate for the others, which is as good as the same pipelines come together in other numbers.
#[derive(Default)]
pub(crate) struct Pipes {
    pub(crate) pipe: Vec<Pipe>,
    /// Frames counted, for both sides.
    pub(crate) frames: [u32; 2],
}

impl Pipes {
    /// An encoder corrects by this part of what it was off.
    const LEARNS: f64 = 0.1;

    #[cfg(test)]
    pub(crate) fn encoder_for_test(&mut self, ms: f64, shares: &[(u32, u32)]) {
        self.encoder(0, ms, shares);
    }

    fn encoder(&mut self, side: usize, ms: f64, shares: &[(u32, u32)]) {
        let Some(most) = shares.iter().map(|s| s.0 as usize).max() else { return };
        if self.pipe.len() <= most {
            self.pipe.resize(most + 1, Pipe::default());
        }
        let commands: f64 = shares.iter().map(|s| f64::from(s.1)).sum();
        for &(p, _) in shares {
            let one = &mut self.pipe[p as usize].one;
            if one[side] == 0.0 {
                one[side] = if one[1 - side] > 0.0 { one[1 - side] } else { (ms / commands).max(1e-9) };
            }
        }
        let asked: Vec<f64> = shares.iter().map(|&(p, n)| f64::from(n) * self.pipe[p as usize].one[side]).collect();
        let all: f64 = asked.iter().sum();
        let squares: f64 = shares.iter().map(|s| f64::from(s.1).powi(2)).sum();
        for (&(p, n), asked) in shares.iter().zip(asked) {
            let p = &mut self.pipe[p as usize];
            let part = ms * asked / all;
            p.ms[side] += part;
            if shares.len() == 1 {
                p.alone[side] += part;
            }
            p.one[side] = (p.one[side] + Self::LEARNS * (ms - all) * f64::from(n) / squares).max(0.1 * p.one[side]);
        }
    }
}

/// How long a frame waits for its times (ns on the clock of the presents), and how long it does in any case: its last
/// submission may have been told after its present.
const PATIENCE: u64 = 3_000_000_000;
const AT_LEAST: u64 = 300_000_000;

#[derive(Default)]
pub(crate) struct Book {
    submissions: BTreeMap<u32, Submission>,
    notes: VecDeque<Note>,
    turns: HashMap<u32, Sum>,
    /// Every moment before this is counted: of encoders that overlap, the one that ends first has it. And for the
    /// command buffers as a whole.
    counted: u64,
    buffers: u64,
    pub(crate) pipes: Pipes,
    /// Frames that should have counted and had no times.
    pub(crate) untimed: u32,
}

impl Book {
    pub(crate) fn note(&mut self, note: Note) {
        match note {
            Note::Sent { id, frame } => self.submissions.entry(id).or_default().frame = frame,
            Note::Failed(id) => self.submissions.entry(id).or_default().failed = true,
            _ => self.notes.push_back(note),
        }
    }

    pub(crate) fn rows(&mut self, rows: &[Row]) {
        for row in rows.iter().filter(|r| r.submission != 0) {
            let s = self.submissions.entry(row.submission).or_default();
            if row.kind == BUFFER {
                s.back += 1;
                s.of = s.of.max(row.ops);
                s.whole.push((row.start, row.end));
            } else {
                s.rows.push(*row);
            }
        }
    }

    /// The good turns that are over by now, with all their times.
    pub(crate) fn close(&mut self, now: u64) -> Vec<Turn> {
        let mut done = Vec::new();
        while let Some(note) = self.notes.front() {
            match *note {
                Note::Frame { frame, at, took, counted } => {
                    let back = |s: &Submission| s.failed || (s.of > 0 && s.back >= s.of);
                    let mine = self.submissions.values().filter(|s| s.frame <= frame && s.frame > 0);
                    let waited = now.saturating_sub(at);
                    if waited < AT_LEAST || (waited < PATIENCE && !mine.clone().all(back)) {
                        break;
                    }
                    self.frame(&Frame { frame, at, took, counted });
                }
                Note::Over { over, variant, cpu } => {
                    if let Some(sum) = self.turns.remove(&over.turn).filter(|s| over.good && s.frames > 0) {
                        let (from, to) = sum.span.unwrap_or_default();
                        let n = f64::from(sum.frames);
                        let mut mean = sum.sum.map(|ms| ms / n);
                        mean[stats::CPU] = cpu * mean[stats::FRAME];
                        done.push(Turn { variant, at: (from + to) as f64 / 2e9, frames: sum.frames, mean });
                    }
                }
                Note::Sent { .. } | Note::Failed(_) => {}
            }
            self.notes.pop_front();
        }
        done
    }

    /// Adds up the submissions up to this frame.
    fn frame(&mut self, f: &Frame) {
        let ids: Vec<u32> = self.submissions.iter().filter(|(_, s)| s.frame > 0 && s.frame <= f.frame).map(|(&id, _)| id).collect();
        let (mut rows, mut whole, mut well) = (Vec::new(), Vec::new(), !ids.is_empty());
        for id in ids {
            let Some(s) = self.submissions.remove(&id) else { continue };
            well &= !s.failed && s.of > 0 && s.back >= s.of;
            rows.extend(s.rows);
            whole.extend(s.whole);
        }
        let mut ms = [0.0; METRICS];
        whole.sort_unstable_by_key(|w| w.1);
        for (start, end) in whole {
            ms[stats::GPU] += end.saturating_sub(start.max(self.buffers)) as f64 / 1e6;
            self.buffers = self.buffers.max(end);
        }
        let side = match f.counted {
            Some((_, OURS)) => Some(0),
            Some((_, ALL)) => Some(1),
            _ => None,
        };
        let mut encoders: Vec<&[Row]> = rows.chunk_by(|a, b| a.encoder == b.encoder && a.submission == b.submission).collect();
        encoders.sort_by_key(|e| e[0].end);
        // Times of a frame that does not count stay out of the pipelines' sums.
        let mut of_pipes = Vec::new();
        for e in encoders {
            let (start, end) = (e[0].start, e[0].end);
            if end == 0 || end < start {
                well = false;
                continue;
            }
            let took = end.saturating_sub(start.max(self.counted)) as f64 / 1e6;
            self.counted = self.counted.max(end);
            ms[match e[0].kind {
                1 => stats::RENDER,
                2 => stats::UPSCALE,
                3 => stats::RAYS,
                _ => stats::COMPUTE,
            }] += took;
            let ops: f64 = e.iter().map(|r| f64::from(r.ops.max(1))).sum();
            let mut shares: Vec<(u32, u32)> = Vec::new();
            for r in e {
                let n = r.ops.max(1);
                match lane_of(r.node) {
                    Some(Lane::Graphics) => ms[stats::GFX] += took * f64::from(n) / ops,
                    Some(Lane::Compute) => ms[stats::CMP] += took * f64::from(n) / ops,
                    None => {}
                }
                match shares.iter_mut().find(|s| s.0 == r.pipe) {
                    Some(s) => s.1 += n,
                    None => shares.push((r.pipe, n)),
                }
            }
            if matches!(e[0].kind, 0 | 3) {
                of_pipes.push((took, shares));
            }
        }
        let Some((turn, _)) = f.counted else { return };
        if !well {
            self.untimed += 1;
            return;
        }
        ms[stats::FRAME] = f.took as f64 / 1e6;
        let sum = self.turns.entry(turn).or_default();
        sum.frames += 1;
        sum.span = Some((sum.span.map_or(f.at, |s| s.0), f.at));
        sum.sum.iter_mut().zip(ms).for_each(|(s, m)| *s += m);
        if let Some(side) = side {
            self.pipes.frames[side] += 1;
            of_pipes.iter().for_each(|(took, shares)| self.pipes.encoder(side, *took, shares));
        }
    }
}
