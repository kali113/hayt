//! Whether cuts of the title's streaming budget bring the Metal device's use
//! down. The use can stand over the governor's target for a whole session
//! because of memory no cut frees (title memory wrapped for Metal and not
//! resident, `metal::governor`); a budget cut on and on then only starves the
//! title of textures. So each [`JUDGE_CUT`] of cuts is judged [`JUDGE_AFTER`]
//! frames later: where the use fell by less than a quarter of it, no cut comes
//! for [`HOLD`] frames and the budget grows back, and for twice as long each
//! time that happens again. Adapted from an earlier GPL-3.0-or-later project
//! (see NOTICE).
//!
//! While the title fills its pool (a load, a new part of the map) the use
//! rises whatever is cut, and that says nothing about the cuts: what the
//! title's own count grew by is counted for them.

use std::time::{Duration, Instant};

/// So much cut is judged.
const JUDGE_CUT: u64 = 256 << 20;
/// Frames from the last such cut to the look at the use: the title lets go of
/// its pages over some frames.
const JUDGE_AFTER: u64 = 90;
/// Frames without cuts after ones that freed little, and the most of them.
const HOLD: u64 = 1800;
const HOLD_MOST: u64 = HOLD * 16;
/// The same in time, whichever is over first: at 5 to 15 frames a second the
/// frames alone would take many minutes.
const HOLD_TIME: Duration = Duration::from_secs(60);
const HOLD_TIME_MOST: Duration = Duration::from_secs(600);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// The budget may be cut.
    Cut,
    /// Not until the last cuts are judged.
    Wait,
    /// Cuts free little: none for now, and the budget grows back.
    GrowBack,
}

impl Verdict {
    /// What becomes of a budget of `current` that was to be `next`: a cut
    /// waits, or the budget grows by `step` towards `base` instead, also from
    /// the floor, where nothing was left to cut. `over`: the use is past the
    /// target. One that is to grow does.
    pub(crate) fn budget(self, base: u64, current: u64, next: u64, over: bool, step: u64) -> u64 {
        match self {
            _ if next > current || !over => next,
            Verdict::Cut => next,
            Verdict::Wait => current,
            Verdict::GrowBack => current.saturating_add(step).min(base).max(current) & !0xFFFF,
        }
    }
}

/// Cuts that freed little, for the log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Miss {
    pub(crate) cut: u64,
    pub(crate) fell: u64,
    pub(crate) frames: u64,
    pub(crate) time: Duration,
}

#[derive(Debug)]
pub(crate) struct CutJudge {
    /// Bytes cut since the two figures below were read.
    cut: u64,
    /// The device's use and the title's own count before the first of them.
    used: u64,
    title_used: u64,
    /// The frame to judge them in, once there are enough.
    judge_at: Option<u64>,
    /// No cuts before this frame or this time.
    hold: Option<(u64, Instant)>,
    /// How many times in a row they freed little.
    misses: u32,
}

impl CutJudge {
    pub(crate) const fn new() -> CutJudge {
        CutJudge { cut: 0, used: 0, title_used: 0, judge_at: None, hold: None, misses: 0 }
    }

    /// Asked once a frame, with the device's use and the title's own count.
    pub(crate) fn look(&mut self, frame: u64, used: u64, title_used: u64, now: Instant) -> (Verdict, Option<Miss>) {
        if let Some((until, time)) = self.hold {
            if frame < until && now < time {
                return (Verdict::GrowBack, None);
            }
            self.hold = None;
        }
        match self.judge_at {
            None => return (Verdict::Cut, None),
            Some(at) if frame < at => return (Verdict::Wait, None),
            Some(_) => {}
        }
        let (cut, filled) = (self.cut, title_used.saturating_sub(self.title_used));
        let fell = (self.used + filled).saturating_sub(used);
        self.cut = 0;
        self.judge_at = None;
        if fell >= cut / 4 {
            self.misses = 0;
            return (Verdict::Cut, None);
        }
        let times = 1u32 << self.misses.min(4);
        self.misses += 1;
        let frames = (HOLD * u64::from(times)).min(HOLD_MOST);
        let time = (HOLD_TIME * times).min(HOLD_TIME_MOST);
        self.hold = Some((frame + frames, now + time));
        (Verdict::GrowBack, Some(Miss { cut, fell, frames, time }))
    }

    /// `bytes` were cut in `frame`, with the figures of its look.
    pub(crate) fn note(&mut self, frame: u64, used: u64, title_used: u64, bytes: u64) {
        if self.cut == 0 {
            (self.used, self.title_used) = (used, title_used);
        }
        self.cut += bytes;
        if self.cut >= JUDGE_CUT {
            self.judge_at = Some(frame + JUDGE_AFTER);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const USED: u64 = 11_400 * MIB;
    const TITLE: u64 = 2_000 * MIB;

    #[test]
    fn cuts_that_free_little_stop_and_ones_that_free_enough_go_on() {
        let now = Instant::now();
        for (fell, goes_on) in [(0, false), (63 * MIB, false), (64 * MIB, true), (256 * MIB, true)] {
            let mut judge = CutJudge::new();
            for frame in [10, 15, 20] {
                assert_eq!(judge.look(frame, USED, TITLE, now), (Verdict::Cut, None));
                judge.note(frame, USED, TITLE, 64 * MIB);
            }
            assert_eq!(judge.look(25, USED, TITLE, now), (Verdict::Cut, None), "less than 256 MiB is not judged");
            judge.note(25, USED - 10 * MIB, TITLE, 64 * MIB);
            assert_eq!(judge.look(26, USED, TITLE, now), (Verdict::Wait, None));
            assert_eq!(judge.look(114, USED, TITLE, now), (Verdict::Wait, None));
            let (verdict, miss) = judge.look(115, USED - fell, TITLE, now);
            let after = if goes_on { Verdict::Cut } else { Verdict::GrowBack };
            assert_eq!(verdict, after, "fell {} MiB", fell / MIB);
            assert_eq!(miss, (!goes_on).then_some(Miss { cut: 256 * MIB, fell, frames: HOLD, time: HOLD_TIME }));
            assert_eq!(judge.look(115 + HOLD - 1, USED, TITLE, now), (after, None));
            assert_eq!(judge.look(115 + HOLD, USED, TITLE, now), (Verdict::Cut, None), "cuts again after the hold");
        }
    }

    #[test]
    fn a_title_that_fills_its_pool_says_nothing_against_the_cuts() {
        let now = Instant::now();
        // The use rose by 300 MiB while the title took in 400 more: without the cuts it had been 400.
        let mut judge = CutJudge::new();
        judge.note(1, USED, TITLE, JUDGE_CUT);
        assert_eq!(judge.look(1 + JUDGE_AFTER, USED + 300 * MIB, TITLE + 400 * MIB, now), (Verdict::Cut, None));
        // It rose by itself, or the title even let go of some: the cuts freed nothing.
        for title_used in [TITLE, TITLE - 200 * MIB] {
            let mut judge = CutJudge::new();
            judge.note(1, USED, TITLE, JUDGE_CUT);
            assert_eq!(judge.look(1 + JUDGE_AFTER, USED + MIB, title_used, now).0, Verdict::GrowBack);
        }
    }

    #[test]
    fn the_hold_doubles_up_to_a_limit_and_one_good_cut_ends_that() {
        let mut now = Instant::now();
        let mut judge = CutJudge::new();
        let mut frame = 10;
        let cut = |judge: &mut CutJudge, frame: &mut u64, now: Instant, fell: u64| {
            assert_eq!(judge.look(*frame, USED, TITLE, now), (Verdict::Cut, None));
            judge.note(*frame, USED, TITLE, JUDGE_CUT);
            *frame += JUDGE_AFTER;
            judge.look(*frame, USED - fell, TITLE, now).1.map(|m| (m.frames / HOLD, m.time.as_secs()))
        };
        for (times, secs) in [(1, 60), (2, 120), (4, 240), (8, 480), (16, 600), (16, 600)] {
            assert_eq!(cut(&mut judge, &mut frame, now, 0), Some((times, secs)));
            // At a few frames a second the time is over first.
            assert_eq!(judge.look(frame + 1, USED, TITLE, now + Duration::from_secs(secs - 1)).0, Verdict::GrowBack);
            now += Duration::from_secs(secs);
        }
        assert_eq!(cut(&mut judge, &mut frame, now, 64 * MIB), None);
        assert_eq!(cut(&mut judge, &mut frame, now, 0), Some((1, 60)));
    }

    /// As the pager asks, with a use that stands over the target: 64 MiB less
    /// every 5 frames, 32 more every 30, and no less than half.
    #[test]
    fn the_budget_comes_back_where_cuts_free_nothing() {
        let base = 3977 * MIB;
        let run = |frees: bool| {
            let mut judge = CutJudge::new();
            let (mut current, mut least, mut last, start) = (base, base, 0u64, Instant::now());
            for frame in 1..=1500u64 {
                let over = 1200 * MIB - if frees { (base - current).min(1200 * MIB) } else { 0 };
                let (verdict, _) = judge.look(frame, USED + over, TITLE, start + Duration::from_millis(33 * frame));
                let want = if over > 0 { (current - 64 * MIB).max(base / 2) } else { current };
                let next = verdict.budget(base, current, want, over > 0, 32 * MIB);
                if next == current || frame < last + if next < current { 5 } else { 30 } {
                    continue;
                }
                if next < current {
                    judge.note(frame, USED + over, TITLE, current - next);
                }
                (current, last) = (next, frame);
                least = least.min(current);
            }
            (current, least)
        };
        assert_eq!(run(false), (base, base - 256 * MIB));
        // Where they free what they cut they go on until the use is at the target.
        assert_eq!(run(true).0, base - 1216 * MIB);
        // A budget that has to rise for what the title uses does, whatever the judge says.
        for verdict in [Verdict::Cut, Verdict::Wait, Verdict::GrowBack] {
            assert_eq!(verdict.budget(base, 1000 * MIB, 1628 * MIB, true, 32 * MIB), 1628 * MIB);
        }
        // From the floor too, but not where the use is at the target.
        assert_eq!(Verdict::GrowBack.budget(base, 1000 * MIB, 1000 * MIB, true, 32 * MIB), 1032 * MIB);
        assert_eq!(Verdict::GrowBack.budget(base, 1000 * MIB, 1000 * MIB, false, 32 * MIB), 1000 * MIB);
        assert_eq!(Verdict::GrowBack.budget(base, base, base, true, 32 * MIB), base);
    }
}
