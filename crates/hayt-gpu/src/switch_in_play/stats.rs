//! How much a variant saves against ours, and how sure that is.

use super::{ALL, OURS, ROUND, TIMING};

/// What is known of a turn, each a mean for a frame in ms: what Metal says the title's command buffers took; of that by
/// kind of encoder; by the title's queue; from present to present; the processor time of the whole process.
pub(crate) const METRICS: usize = 9;
pub(crate) const GPU: usize = 0;
pub(crate) const RENDER: usize = 1;
pub(crate) const COMPUTE: usize = 2;
pub(crate) const RAYS: usize = 3;
pub(crate) const UPSCALE: usize = 4;
pub(crate) const GFX: usize = 5;
pub(crate) const CMP: usize = 6;
pub(crate) const FRAME: usize = 7;
pub(crate) const CPU: usize = 8;
pub(crate) const NAMES: [&str; METRICS] = ["gpu", "render", "compute", "rays", "upscale", "gfx", "cmp", "frame", "cpu"];

/// A turn with enough frames.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Turn {
    pub(crate) variant: usize,
    /// Its middle, in seconds.
    pub(crate) at: f64,
    pub(crate) frames: u32,
    pub(crate) mean: [f64; METRICS],
}

/// What ours costs more than a variant, in ms a frame (below 0: it costs less).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Effect {
    pub(crate) cost: f64,
    /// Half the width of the range it lies in with 95 %, and with 99 %.
    pub(crate) half: f64,
    pub(crate) wide: f64,
    /// Comparisons, and those left out as the scene changed too much.
    pub(crate) n: usize,
    pub(crate) left: usize,
    pub(crate) spread: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Sure {
    Costs,
    Saves,
    /// Less than 1 ms either way.
    Little,
    /// So many more minutes of play, as far as can be told.
    NotYet(u32),
}

/// Ours before and after more than this far apart (s) say nothing of what is between them.
const APART: f64 = 40.0;
/// Nor where the scene itself changed by more than this part of its time.
const CHANGED: f64 = 0.35;
/// Fewer comparisons are never sure.
const LEAST: usize = 4;
/// From this many on more would not tell much (rounds).
const ENOUGH: usize = 8;

/// Student's t for 95 and 99 % with `df` degrees of freedom.
fn t(df: f64) -> (f64, f64) {
    const TABLE: [(f64, f64, f64); 14] = [
        (1.0, 12.71, 63.66), (2.0, 4.303, 9.925), (3.0, 3.182, 5.841), (4.0, 2.776, 4.604), (5.0, 2.571, 4.032),
        (6.0, 2.447, 3.707), (7.0, 2.365, 3.499), (8.0, 2.306, 3.355), (10.0, 2.228, 3.169), (12.0, 2.179, 3.055),
        (15.0, 2.131, 2.947), (20.0, 2.086, 2.845), (40.0, 2.021, 2.704), (1000.0, 1.962, 2.581),
    ];
    let df = df.clamp(1.0, 1000.0);
    let i = TABLE.iter().position(|r| r.0 >= df).unwrap_or(TABLE.len() - 1).max(1);
    let (a, b) = (TABLE[i - 1], TABLE[i]);
    // Nearly straight over 1/df.
    let part = (1.0 / a.0 - 1.0 / df) / (1.0 / a.0 - 1.0 / b.0);
    (a.1 + (b.1 - a.1) * part, a.2 + (b.2 - a.2) * part)
}

/// Every turn of `variant` against the line from ours before it to ours after it.
pub(crate) fn compare(turns: &[Turn], variant: usize, metric: usize) -> Effect {
    let mut pairs: Vec<(f64, f64)> = Vec::new();
    let mut left = 0;
    for (i, turn) in turns.iter().enumerate().filter(|(_, t)| t.variant == variant) {
        let before = turns[..i].iter().rev().find(|t| t.variant == OURS);
        let after = turns[i + 1..].iter().find(|t| t.variant == OURS);
        let (Some(a), Some(b)) = (before, after) else { continue };
        let part = (turn.at - a.at) / (b.at - a.at).max(1e-9);
        let between = |m: usize| a.mean[m] + (b.mean[m] - a.mean[m]) * part;
        let changed = (b.mean[GPU] - a.mean[GPU]).abs();
        if b.at - a.at > APART || changed > CHANGED * between(GPU) {
            left += 1;
            continue;
        }
        // The calmer the scene, the more it says.
        pairs.push((between(metric) - turn.mean[metric], 1.0 / (1.0 + (changed / 2.0).powi(2))));
    }
    let n = pairs.len();
    let sum: f64 = pairs.iter().map(|p| p.1).sum();
    if n == 0 {
        return Effect { half: f64::INFINITY, wide: f64::INFINITY, left, ..Effect::default() };
    }
    let cost = pairs.iter().map(|p| p.0 * p.1).sum::<f64>() / sum;
    let squares: f64 = pairs.iter().map(|p| p.1 * p.1).sum();
    let worth = sum * sum / squares;
    if n == 1 || worth <= 1.01 {
        return Effect { cost, half: f64::INFINITY, wide: f64::INFINITY, n, left, spread: f64::INFINITY };
    }
    let off: f64 = pairs.iter().map(|p| (p.1 * (p.0 - cost)).powi(2)).sum();
    let error = (off / (sum * sum) * worth / (worth - 1.0)).sqrt();
    let (t95, t99) = t(worth - 1.0);
    Effect { cost, half: t95 * error, wide: t99 * error, n, left, spread: error * worth.sqrt() }
}

fn a_round(variant: usize) -> usize {
    if variant == ALL { 2 } else { 1 }
}

impl Effect {
    /// How many comparisons it takes to be sure, going by what there is.
    fn needed(&self, variant: usize) -> usize {
        let most = ENOUGH * a_round(variant);
        if self.n < 3 || !self.spread.is_finite() {
            return LEAST.max(self.n + 1).max(most / 2);
        }
        let wanted = 0.9 * self.cost.abs().max(1.0);
        let t99 = t(self.n as f64 - 1.0).1.min(3.5);
        ((t99 * self.spread / wanted).powi(2).ceil().min(1e4) as usize).max(LEAST)
    }

    pub(crate) fn sure(&self, variant: usize) -> Sure {
        if self.n >= LEAST {
            if self.cost - self.wide > 0.0 {
                return Sure::Costs;
            }
            if self.cost + self.wide < 0.0 {
                return Sure::Saves;
            }
            if self.cost.abs() + self.wide < 1.0 {
                return Sure::Little;
            }
        }
        let more = self.needed(variant).max(self.n + 1) - self.n;
        let round = ROUND as f64 * TIMING.turn as f64 / 60e9;
        Sure::NotYet(((more as f64 / a_round(variant) as f64 * round).ceil() as u32).clamp(1, 30))
    }

    /// How far this variant is, 0 to 1.
    fn done(&self, variant: usize) -> f64 {
        match self.sure(variant) {
            Sure::NotYet(_) => self.n as f64 / self.needed(variant).clamp(LEAST, ENOUGH * a_round(variant)) as f64,
            _ => 1.0,
        }
        .min(1.0)
    }
}

/// How much of the test is done, in percent: 100 once all is sure, or once more play would hardly tell more.
pub(crate) fn percent(turns: &[Turn]) -> u32 {
    let sum: f64 = (1..=ALL).map(|v| compare(turns, v, GPU).done(v)).sum();
    (100.0 * sum / ALL as f64).floor() as u32
}
