//! mac: which of our ways costs the GPU time that upstream's main does not take (measuring only, always on in this
//! branch). While the title runs, every few seconds the frames go another way: ours, ours with one thing as main has it,
//! or all of those things as main has them. Each time of a variant is held against the times of ours right before and
//! after it, so that the scene, which changes all the while, cancels out.
//!
//! Here: the variants, which frames count, and whose turn it is. `stats` has the comparison, `times` adds up what the
//! bridge measured (`bridge/metal/queue-overlap.h`), `report` writes the file, `live` joins them to the running title.
//! All but `live` is plain arithmetic and runs on every host.
#![allow(dead_code)]

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

#[cfg(windows)]
pub(crate) mod live;
pub(crate) mod report;
pub(crate) mod stats;
#[cfg(test)]
mod tests;
pub(crate) mod times;

// What goes as main has it. bridge/metal/switch-in-play.h has the same.
/// No barrier of the bridge's own at a change of compute pipeline. (The barriers behind the two programs of
/// `HAYT_METAL_BARRIER_AFTER_PIPES` stay, the second of which main lacks: lit windows flicker without it.)
pub(crate) const SERIAL: u32 = 1;
/// Ray structures of see-through geometry are updated in place, and none is rebuilt every 16 updates.
pub(crate) const REFIT: u32 = 2;
/// Ray structures are built where the list has them, not beside the drawing.
pub(crate) const LANE: u32 = 4;
/// The title is not held at its look at the controller, and its lists go out in groups of 32 alone.
pub(crate) const HAND: u32 = 8;
/// The lamps' grid is drawn on one layer.
pub(crate) const GRID: u32 = 16;

pub(crate) struct Variant {
    pub(crate) bits: u32,
    /// For the tables.
    pub(crate) short: &'static str,
    /// What ours does, as a person would say it.
    pub(crate) what: &'static str,
}

/// Index 0 is ours, the last one all as main.
pub(crate) const VARIANTS: [Variant; 6] = [
    Variant { bits: 0, short: "ours", what: "ours" },
    Variant { bits: SERIAL, short: "barriers", what: "A barrier at every change of compute program" },
    Variant { bits: REFIT, short: "rebuilds", what: "Ray structures rebuilt instead of updated" },
    Variant { bits: LANE, short: "beside", what: "Ray structures built beside the drawing" },
    Variant { bits: HAND, short: "handing", what: "Lists sent early, and the title held for less delay" },
    Variant { bits: SERIAL | REFIT | LANE | HAND | GRID, short: "allmain", what: "All of these together, and the lamps' grid" },
];
pub(crate) const OURS: usize = 0;
pub(crate) const ALL: usize = VARIANTS.len() - 1;
/// Turns in a round: ours three times, all as main twice, the others once.
pub(crate) const ROUND: usize = 3 + 2 + (ALL - 1);

/// The bits the title's threads record by now.
static BITS: AtomicU32 = AtomicU32::new(0);

/// Whether `bit`'s thing goes as main has it now.
pub(crate) fn as_main(bit: u32) -> bool {
    BITS.load(Ordering::Relaxed) & bit != 0
}

/// What the title's threads count, for [`Judge`].
pub(crate) static UPSCALES: AtomicU64 = AtomicU64::new(0);
pub(crate) static FILMS: AtomicU64 = AtomicU64::new(0);
pub(crate) static SKIPS: AtomicU64 = AtomicU64::new(0);
pub(crate) static UPDATES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn count(what: &AtomicU64) {
    what.fetch_add(1, Ordering::Relaxed);
}

const MS: u64 = 1_000_000;
const SECOND: u64 = 1_000 * MS;

/// What is known of the frame just presented. Times in ns.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Facts {
    /// Since the present before.
    pub(crate) took: u64,
    pub(crate) upscaled: bool,
    pub(crate) draws: u64,
    /// A film was drawn full screen.
    pub(crate) film: bool,
    /// Uses left out as their pipeline was not there yet, and pipelines that wait to be made.
    pub(crate) skipped: u64,
    pub(crate) making: u64,
    /// Whether rays are on, and the ray structures the title had updated.
    pub(crate) rays: bool,
    pub(crate) updates: u64,
}

/// Whether a frame counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Judged {
    Counts,
    /// The world is there, but this frame says nothing.
    Left(Why),
    /// A menu, loading, a film, a pause.
    Away(Why),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// No upscale or hardly a draw in the last frames.
    NoWorld,
    Film,
    /// Nobody in it moves.
    Still,
    Skips,
    Making,
    Long,
}
pub(crate) const WHYS: [(Why, &str); 6] = [
    (Why::NoWorld, "menu or loading"),
    (Why::Film, "film"),
    (Why::Still, "standing still"),
    (Why::Skips, "draws skipped"),
    (Why::Making, "pipelines being made"),
    (Why::Long, "long frame"),
];

pub(crate) struct Judge {
    /// Frames since an upscale, a film, enough draws, an update.
    since: [u32; 4],
    making_since: Option<u64>,
    /// What a frame takes lately.
    usual: f64,
}

impl Default for Judge {
    fn default() -> Self {
        Judge { since: [u32::MAX; 4], making_since: None, usual: 0.0 }
    }
}

impl Judge {
    /// The world has thousands of draws, menus and loading screens a few dozen.
    const DRAWS: u64 = 200;
    /// A frame is recorded while the one before it is presented: what it has may be counted one or two late.
    const LATE: u32 = 3;
    /// So many frames with no structure updated: in the world somebody always moves, if only the player.
    const STILL: u32 = 60;
    const SKIPS: u64 = 2;
    /// Pipelines that are made for longer than this are made ahead. That does not touch the GPU, and a use that is left
    /// out for want of one is counted by itself; so a long queue must not keep the test from getting on.
    const AHEAD: u64 = 20 * SECOND;

    pub(crate) fn judge(&mut self, now: u64, f: &Facts) -> Judged {
        for (n, seen) in self.since.iter_mut().zip([f.upscaled, f.film, f.draws >= Self::DRAWS, f.updates > 0]) {
            *n = if seen { 0 } else { n.saturating_add(1) };
        }
        let [upscale, film, draws, update] = self.since;
        self.making_since = (f.making > 0).then(|| self.making_since.unwrap_or(now));
        if film < Self::LATE {
            return Judged::Away(Why::Film);
        }
        if upscale >= Self::LATE || draws >= Self::LATE {
            return Judged::Away(Why::NoWorld);
        }
        if f.rays && update >= Self::STILL {
            return Judged::Away(Why::Still);
        }
        if f.took > 500 * MS {
            return Judged::Away(Why::Long);
        }
        if f.skipped > Self::SKIPS {
            return Judged::Left(Why::Skips);
        }
        if self.making_since.is_some_and(|since| now - since < Self::AHEAD) {
            return Judged::Left(Why::Making);
        }
        let took = f.took as f64;
        let long = self.usual > 0.0 && took > 3.0 * self.usual;
        self.usual = if self.usual > 0.0 { self.usual + (took.min(3.0 * self.usual) - self.usual) / 32.0 } else { took };
        if long { Judged::Left(Why::Long) } else { Judged::Counts }
    }
}

/// How long things last, in ns.
#[derive(Clone, Copy)]
pub(crate) struct Timing {
    pub(crate) turn: u64,
    /// After a switch: frames under way and structures settle, nothing counts.
    pub(crate) settle: u64,
    /// The world has to be there for so long before the first turn, and before one after a break.
    pub(crate) first: u64,
    pub(crate) again: u64,
    /// Away for so long ends the turn.
    pub(crate) away: u64,
    /// What has to count of a turn: time and frames. Otherwise it is given again.
    pub(crate) least: u64,
    pub(crate) frames: u32,
}

pub(crate) const TIMING: Timing =
    Timing { turn: 4 * SECOND, settle: SECOND, first: 5 * SECOND, again: 2 * SECOND, away: SECOND / 2, least: 3 * SECOND / 2, frames: 20 };

/// A turn that is over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Over {
    pub(crate) turn: u32,
    /// Enough of it counted.
    pub(crate) good: bool,
}

/// What follows from a present.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Step {
    /// The turn and variant of the frame just presented, if it counts.
    pub(crate) counted: Option<(u32, usize)>,
    pub(crate) over: Option<Over>,
    /// How the frames go from here on.
    pub(crate) variant: usize,
}

enum State {
    Waiting { since: Option<u64> },
    Running { began: u64, counted: u64, frames: u32, away: Option<u64> },
}

/// Whose turn it is. A round holds ours at its start and after every two others, and those in a shuffled order.
pub(crate) struct Schedule {
    timing: Timing,
    random: u64,
    round: [usize; ROUND],
    at: usize,
    turn: u32,
    started: bool,
    state: State,
}

impl Schedule {
    pub(crate) fn new(timing: Timing, seed: u64) -> Self {
        let mut s = Schedule { timing, random: seed | 1, round: [0; ROUND], at: 0, turn: 0, started: false, state: State::Waiting { since: None } };
        s.round = s.shuffled();
        s
    }

    fn below(&mut self, n: usize) -> usize {
        self.random ^= self.random << 13;
        self.random ^= self.random >> 7;
        self.random ^= self.random << 17;
        (self.random >> 20) as usize % n
    }

    fn shuffled(&mut self) -> [usize; ROUND] {
        let mut others: Vec<usize> = (1..ALL).chain([ALL, ALL]).collect();
        loop {
            for i in (1..others.len()).rev() {
                let j = self.below(i + 1);
                others.swap(i, j);
            }
            // All as main twice, each between ours of its own.
            if others.chunks(2).all(|pair| pair != [ALL, ALL]) {
                break;
            }
        }
        let mut round = [OURS; ROUND];
        for (i, v) in others.into_iter().enumerate() {
            round[i + i / 2 + 1] = v;
        }
        round
    }

    fn variant(&self) -> usize {
        match self.state {
            State::Waiting { .. } => OURS,
            State::Running { .. } => self.round[self.at],
        }
    }

    fn begin(&mut self, now: u64) {
        self.started = true;
        self.turn += 1;
        self.state = State::Running { began: now, counted: 0, frames: 0, away: None };
    }

    /// A frame that `took` ns was presented at `now`.
    pub(crate) fn present(&mut self, now: u64, took: u64, judged: Judged) -> Step {
        let (t, turn, variant) = (self.timing, self.turn, self.variant());
        let gone = matches!(judged, Judged::Away(_));
        let (mut count, mut over) = (None, None);
        match &mut self.state {
            State::Waiting { since } => {
                if gone {
                    *since = None;
                } else if now - *since.get_or_insert(now) >= if self.started { t.again } else { t.first } {
                    self.begin(now);
                }
            }
            State::Running { began, counted, frames, away } => {
                if judged == Judged::Counts && now.saturating_sub(took) >= *began + t.settle {
                    *counted += took;
                    *frames += 1;
                    count = Some((turn, variant));
                }
                if !gone {
                    *away = None;
                }
                let good = *counted >= t.least && *frames >= t.frames;
                if gone && now - *away.get_or_insert(now) >= t.away {
                    over = Some(Over { turn, good: false });
                    self.state = State::Waiting { since: None };
                } else if now - *began >= t.turn {
                    over = Some(Over { turn, good });
                    if good {
                        self.at += 1;
                        if self.at == ROUND {
                            self.at = 0;
                            self.round = self.shuffled();
                        }
                    }
                    self.begin(now);
                }
            }
        }
        Step { counted: count, over, variant: self.variant() }
    }
}
