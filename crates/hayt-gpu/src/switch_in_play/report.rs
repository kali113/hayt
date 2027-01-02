//! The text file: what costs how much, in words, at the top; then the numbers. Only numbers, units, the chip, the
//! macOS version and Hayt's own version go in: no name or hash of anything of the title.

use std::fmt::Write;

use super::stats::{self, Effect, GPU, METRICS, NAMES, Sure, Turn};
use super::times::{Pipe, Pipes};
use super::{ALL, OURS, VARIANTS, WHYS};

/// Turns listed, and how much of an earlier run stays below: an hour of play keeps the file under 100 KB.
const LISTED: usize = 450;
const EARLIER: usize = 40 * 1024;
const SHOWN: usize = 30;
/// What main takes less, as measured before this test (ms a frame).
const EXPECTED: f64 = 10.0;

const ABOUT: &str = "\
HOW THIS IS MEASURED
Every 4 seconds the frames go another way: ours, ours with one thing as main
has it, or all of them as main. The first second after a switch does not
count. Each turn is held against ours right before and right after it, so the
scene cancels out. 'costs 3.0 (2.0 to 4.0)' means: ours takes 3.0 ms a frame
more than with that one thing as main has it, and with 95 % certainty between
2.0 and 4.0. 'Sure' asks for 99 % and at least 4 comparisons.
gpu: what Metal says the title's command buffers took, each moment once.
render, compute, rays, upscale: of it, by kind of encoder; an encoder with ray
structures and other work in it counts as rays. gfx, cmp: by the title's
queues. frame: from picture to picture. cpu: all threads of the game.
Left alone: made frames and the picture on the screen (not in gpu).
";

pub(crate) struct Input<'a> {
    /// Chip, macOS, Hayt's version.
    pub(crate) about: &'a str,
    /// Seconds since the title's first work.
    pub(crate) now: f64,
    pub(crate) turns: &'a [Turn],
    pub(crate) pipes: &'a Pipes,
    pub(crate) percent: u32,
    /// Frames counted, those by [`WHYS`] that were not, frames without times, turns given again.
    pub(crate) counted: u64,
    pub(crate) left: [u64; WHYS.len()],
    pub(crate) untimed: u32,
    pub(crate) again: u32,
    /// What an earlier run wrote.
    pub(crate) earlier: &'a str,
}

fn range(e: &Effect) -> String {
    let (a, b) = (e.cost - e.half, e.cost + e.half);
    if e.half.is_finite() { format!("({a:.1} to {b:.1})") } else { "(one comparison)".into() }
}

fn verdict(e: &Effect, variant: usize) -> String {
    if e.n == 0 {
        return "nothing known yet".into();
    }
    let cost = e.cost.abs();
    match e.sure(variant) {
        Sure::Costs => format!("COSTS {cost:.1} ms {}. Sure.", range(e)),
        Sure::Saves => format!("saves {cost:.1} ms {}. Sure.", range(e)),
        Sure::Little => format!("costs or saves less than 1 ms {}. Sure.", range(e)),
        Sure::NotYet(more) => {
            let how = if e.cost < 0.0 { "seems to save" } else { "seems to cost" };
            format!("{how} {cost:.1} ms {}. Not sure,\n   needs about {more} more minute{}.", range(e), if more == 1 { "" } else { "s" })
        }
    }
}

/// What it all comes to.
fn so(turns: &[Turn]) -> String {
    let all = stats::compare(turns, ALL, GPU);
    if all.n < 4 {
        return "Too early to say. Play on.".into();
    }
    let mut parts: Vec<(f64, usize)> =
        (1..ALL).map(|v| (stats::compare(turns, v, GPU), v)).filter(|(e, v)| e.sure(*v) == Sure::Costs).map(|(e, v)| (e.cost, v)).collect();
    parts.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut text = if all.cost - all.half > 0.6 * EXPECTED {
        format!("The cause is among these: together they cost {:.1} ms,\nabout what main was faster by ({EXPECTED:.0} ms).", all.cost)
    } else if all.cost + all.half < 0.6 * EXPECTED {
        format!(
            "These are not the whole cause: together they make {:.1} ms of the\n{EXPECTED:.0} ms that main was faster by. The rest lies in what cannot be\nswitched while playing: shaders, pipeline options, how textures are kept.",
            all.cost
        )
    } else {
        "It is not clear yet whether these are the whole cause. Play on.".into()
    };
    if let Some(&(cost, v)) = parts.first() {
        let _ = write!(text, "\nThe most expensive: {} ({cost:.1} ms).", VARIANTS[v].what.to_lowercase());
    }
    text
}

fn means(turns: &[Turn], variant: usize) -> Option<[f64; METRICS]> {
    let (mut sum, mut frames) = ([0.0; METRICS], 0.0);
    for t in turns.iter().filter(|t| t.variant == variant) {
        frames += f64::from(t.frames);
        sum.iter_mut().zip(t.mean).for_each(|(s, m)| *s += m * f64::from(t.frames));
    }
    (frames > 0.0).then(|| sum.map(|s| s / frames))
}

/// The pipelines by what they take with ours: their numbers in the bridge and what is known of each. 0 and 1 are no
/// programs of the title's.
pub(crate) fn ranked(pipes: &Pipes) -> Vec<(usize, Pipe)> {
    let mut all: Vec<(usize, Pipe)> = pipes.pipe.iter().copied().enumerate().filter(|(_, p)| p.ms[0] + p.ms[1] > 0.0).collect();
    let most = |p: &Pipe| (0..2).map(|s| p.ms[s] / f64::from(pipes.frames[s].max(1))).fold(0.0, f64::max);
    all.sort_by(|a, b| most(&b.1).total_cmp(&most(&a.1)));
    all.truncate(SHOWN);
    all
}

pub(crate) fn file(i: &Input) -> String {
    let mut t = String::new();
    let _ = writeln!(t, "WHAT MAKES OURS SLOWER THAN MAIN - {} % of the test is done", i.percent);
    let _ = writeln!(t, "{}", if i.percent >= 100 { "You can stop playing." } else { "Play on until it says 100 % (also at the top left of the picture)." });
    let played: f64 = i.turns.iter().map(|t| f64::from(t.frames) * t.mean[stats::FRAME]).sum::<f64>() / 60e3;
    let _ = writeln!(t, "{}. {} turns, {played:.1} minutes counted.\n", i.about, i.turns.len());
    let _ = writeln!(t, "SO: {}\n", so(i.turns));
    let _ = writeln!(t, "GPU time a frame, ours against main's way:");
    for (v, variant) in VARIANTS.iter().enumerate().skip(1) {
        let _ = writeln!(t, "{v}. {}:\n   {}", variant.what, verdict(&stats::compare(i.turns, v, GPU), v));
    }
    let _ = writeln!(t, "\nMEAN OF ALL TURNS, ms a frame (the scenes differ: compare the next table)");
    let header = |t: &mut String| {
        let _ = write!(t, "{:9}", "");
        NAMES.iter().for_each(|n| _ = write!(t, "{n:>8}"));
        t.push('\n');
    };
    header(&mut t);
    for v in [OURS, ALL] {
        if let Some(m) = means(i.turns, v) {
            let _ = write!(t, "{:9}", VARIANTS[v].short);
            m.iter().for_each(|m| _ = write!(t, "{m:>8.2}"));
            t.push('\n');
        }
    }
    let _ = writeln!(t, "\nWHAT OURS COSTS MORE THAN EACH, ms a frame, and +- with 95 %\n(n: comparisons; -: left out, as the scene changed too much)");
    header(&mut t);
    for (v, variant) in VARIANTS.iter().enumerate().skip(1) {
        let all: Vec<Effect> = (0..METRICS).map(|m| stats::compare(i.turns, v, m)).collect();
        if all[0].n == 0 {
            continue;
        }
        let _ = write!(t, "{:9}", variant.short);
        all.iter().for_each(|e| _ = write!(t, "{:>8.2}", e.cost));
        let _ = write!(t, "  n {}", all[0].n);
        if all[0].left > 0 {
            let _ = write!(t, " (-{})", all[0].left);
        }
        let _ = write!(t, "\n{:9}", "  +-");
        all.iter().for_each(|e| _ = if e.half.is_finite() { write!(t, "{:>8.2}", e.half) } else { write!(t, "{:>8}", "?") });
        t.push('\n');
    }
    if i.pipes.frames[0] > 0 {
        let _ = writeln!(t, "\nCOMPUTE PROGRAMS, ms a frame (numbers by rank; which is which stands in the game's log)");
        let _ = writeln!(t, "{:>10}{:>8}{:>8}{:>8}   alone: part of it measured and not estimated", "", "ours", "allmain", "alone");
        let per = |p: &Pipe, s: usize| p.ms[s] / f64::from(i.pipes.frames[s].max(1));
        for (rank, (n, p)) in ranked(i.pipes).iter().enumerate() {
            let name = match n {
                0 => "copies".into(),
                1 => "raybuild".into(),
                _ => format!("#{}", rank + 1),
            };
            let alone = 100.0 * (p.alone[0] + p.alone[1]) / (p.ms[0] + p.ms[1]);
            let _ = writeln!(t, "{name:>10}{:>8.3}{:>8.3}{alone:>7.0}%", per(p, 0), per(p, 1));
        }
    }
    let _ = writeln!(t, "\nFRAMES: {} counted, {} without times. Turns given again: {}.\nLeft out:", i.counted, i.untimed, i.again);
    for (n, (_, name)) in i.left.iter().zip(WHYS).filter(|(n, _)| **n > 0) {
        let _ = writeln!(t, "  {name}: {n}");
    }
    let _ = writeln!(t, "\n{ABOUT}");
    let _ = writeln!(t, "TURNS: second, which, frames, then {}", NAMES.join(" "));
    for turn in &i.turns[i.turns.len().saturating_sub(LISTED)..] {
        let _ = write!(t, "{:.0} {} {}", turn.at, VARIANTS[turn.variant].short, turn.frames);
        turn.mean.iter().for_each(|m| _ = write!(t, " {m:.2}"));
        t.push('\n');
    }
    if !i.earlier.is_empty() {
        let _ = write!(t, "\n\n======== AN EARLIER RUN ========\n{}", i.earlier);
    }
    t
}

/// Of the file an earlier run left, what stays below this one's: its head, without the runs before it.
pub(crate) fn earlier(text: &str) -> &str {
    let own = text.split("\n\n======== AN EARLIER RUN").next().unwrap_or("");
    let mut end = own.len().min(EARLIER);
    while !own.is_char_boundary(end) {
        end -= 1;
    }
    &own[..end]
}
