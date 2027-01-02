//! The text file: a few lines at the top that say what the numbers are, a line of summaries every ten seconds, and a
//! few single frames. Only numbers, units, the chip, the macOS version and Hayt's own version go in.

use std::fmt::Write;

use super::{COMPUTE, Frame, RENDER, UPSCALE};

/// What the file may grow to: an hour is about 120 KB.
pub(crate) const MOST: usize = 180 * 1024;
const WINDOW_NS: u64 = 10_000_000_000;
/// Single frames a window shows, and how many a run shows in all.
const SHOWN: usize = 2;
const SHOWN_IN_ALL: usize = 300;

const TOP: &str = "\
Could the compute work of the title run beside its graphics work? Times of the GPU, in ms. Nothing was changed by
measuring them. Hayt gives the work of all the title's queues to one queue of Metal, one piece behind the other.
This works out the same pieces, each as long as it really took, on two lanes: the graphics queue on one, the compute
queues on the other, in the order the title's own waits and signals ask for.
'beside' is therefore the most there is to win, not a promise: two lanes share the cores and the memory of one GPU, so
pieces that run at the same time each take longer. The clock of the GPU changes too, and a frame made by frame
generation or shown on the screen is not counted here but can make the times around it longer.

W lines: ten seconds. Second it ends, frames, then mean/middle/95th percentile of a frame's:
  run        what ran: all pieces of graphics and compute queues, each moment once
  gfx cmp    of it, by the title's queue: the graphics queue, the compute queues
  two        how long the same work takes on two lanes: run less beside
  beside     compute that could run while graphics runs, each piece no sooner than the title submitted it
  atonce     the same if the title had submitted the whole frame at its start (this frame alone)
  chain      the longest chain of pieces that must follow each other: no number of lanes is faster
then means:
  render cing up   the graphics queue by kind: render passes, compute encoders (copies and ray structures too), upscaler
  gwait cwait none compute that could not run beside: graphics waited for it, it had waited for graphics, nothing to
                   run beside
  real       compute-queue and graphics-queue work that did run at the same time
  mixed      encoders with work of both kinds of queue; split by the number of commands, so less exact
  own rest   Hayt's own work between the title's, and time of its submissions with no encoder running (pauses, another
             program's turn on the GPU); in no number above
  pieces     pieces of lists in a frame
then counts for the ten seconds: encoders with no time, pieces with no time, waits met by something other than the
title's GPU work (its CPU, or a write from long ago), times lost on the way, frames left out of the line as a piece of
them has no time.
F lines: single frames. Second, run gfx cmp two beside atonce chain render cing up gwait cwait none.
";

/// The numbers a window gives with mean, middle and 95th percentile.
fn spread(f: &Frame) -> [u64; 7] {
    let run = f.serial();
    [run, f.queue[0], f.queue[1], run - f.timed.beside.min(run), f.timed.beside, f.at_once.beside, f.chain]
}

fn means(f: &Frame) -> [u64; 10] {
    [
        f.graphics_kind[RENDER],
        f.graphics_kind[COMPUTE],
        f.graphics_kind[UPSCALE],
        f.timed.graphics_waited,
        f.timed.compute_waited,
        f.timed.nothing,
        f.really_beside,
        f.shared,
        f.own,
        f.rest,
    ]
}

fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

pub(crate) struct Report {
    started: u64,
    window: u64,
    frames: Vec<Frame>,
    lost: u64,
    bytes: usize,
    shown: usize,
    full: bool,
}

impl Report {
    /// The report of a run that starts at `now` ns, in a file with `bytes` in it, and its first lines. `about`: chip,
    /// macOS and Hayt's version.
    pub(crate) fn new(about: &str, now: u64, bytes: usize) -> (Report, String) {
        let top = format!("{TOP}{about}\n\n");
        (Report { started: now, window: now, frames: Vec::new(), lost: 0, bytes: bytes + top.len(), shown: 0, full: false }, top)
    }

    pub(crate) fn add(&mut self, frame: Frame) {
        if !self.full {
            self.frames.push(frame);
        }
    }

    /// Times the bridge had no room for.
    pub(crate) fn lost(&mut self, rows: u64) {
        self.lost += rows;
    }

    /// What goes to the end of the file once ten seconds are over.
    pub(crate) fn lines(&mut self, now: u64) -> Option<String> {
        if self.full || now.saturating_sub(self.window) < WINDOW_NS {
            return None;
        }
        self.window = now;
        let frames = std::mem::take(&mut self.frames);
        let lost = std::mem::take(&mut self.lost);
        let count = |of: fn(&Frame) -> u32| frames.iter().map(|f| u64::from(of(f))).sum::<u64>();
        let counts = [count(|f| f.untimed), count(|f| f.missing), count(|f| f.outside)];
        // A menu or a loading screen that gave the GPU nothing says nothing; a frame with a piece that has no time
        // would only look short.
        let (frames, out): (Vec<Frame>, Vec<Frame>) = frames.into_iter().filter(|f| f.serial() > 0 || f.missing > 0).partition(|f| f.missing == 0);
        let second = (now - self.started) as f64 / 1e9;
        if frames.is_empty() {
            return (!out.is_empty()).then(|| self.room(format!("W {second:.0} 0 leftout {}\n", out.len())));
        }
        let mut text = format!("W {second:.0} {}", frames.len());
        let n = frames.len();
        let names = ["run", "gfx", "cmp", "two", "beside", "atonce", "chain"];
        for (i, name) in names.iter().enumerate() {
            let mut all: Vec<u64> = frames.iter().map(|f| spread(f)[i]).collect();
            all.sort_unstable();
            let mean = ms(all.iter().sum::<u64>()) / n as f64;
            let _ = write!(text, " {name} {mean:.2}/{:.2}/{:.2}", ms(all[n / 2]), ms(all[(n * 95).div_ceil(100) - 1]));
        }
        for (i, name) in ["render", "cing", "up", "gwait", "cwait", "none", "real", "mixed", "own", "rest"].iter().enumerate() {
            let _ = write!(text, " {name} {:.2}", ms(frames.iter().map(|f| means(f)[i]).sum()) / n as f64);
        }
        let pieces = frames.iter().map(|f| f64::from(f.pieces)).sum::<f64>() / n as f64;
        let [untimed, missing, outside] = counts;
        let _ = writeln!(text, " pieces {pieces:.0} notime {untimed}/{missing} outside {outside} lost {lost} leftout {}", out.len());
        for f in frames.iter().step_by(n.div_ceil(SHOWN)) {
            if self.shown >= SHOWN_IN_ALL {
                break;
            }
            self.shown += 1;
            let _ = write!(text, "F {second:.0}");
            for v in spread(f).iter().chain(&means(f)[..6]) {
                let _ = write!(text, " {:.2}", ms(*v));
            }
            text.push('\n');
        }
        Some(self.room(text))
    }

    /// `text`, or that the file is full.
    fn room(&mut self, mut text: String) -> String {
        if self.bytes + text.len() > MOST {
            self.full = true;
            text = "The file is full: nothing more is written in this run.\n".into();
        }
        self.bytes += text.len();
        text
    }
}

#[cfg(test)]
mod tests {
    use super::super::Split;
    use super::*;

    fn frame(number: u64) -> Frame {
        Frame {
            number,
            queue: [10_000_000 + number * 100_000, 4_000_000],
            graphics_kind: [3_000_000, 6_500_000, 500_000],
            timed: Split { beside: 3_000_000, compute_waited: 1_000_000, ..Split::default() },
            at_once: Split { beside: 3_500_000, ..Split::default() },
            chain: 11_000_000,
            pieces: 40,
            ..Frame::default()
        }
    }

    #[test]
    fn ten_seconds_become_one_line_and_two_frames() {
        let (mut r, top) = Report::new("Apple M5, macOS 27, Hayt 0.5", 5, 0);
        assert!(top.contains("Apple M5, macOS 27, Hayt 0.5") && top.is_ascii());
        (0..100).for_each(|n| r.add(frame(n)));
        assert_eq!(r.lines(WINDOW_NS), None, "not over yet");
        let text = r.lines(WINDOW_NS + 5).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].starts_with("W 10 100 run 18.95/19.00/23.40 gfx 14.95/15.00/19.40 cmp 4.00/4.00/4.00 two 15.95/"), "{}", lines[0]);
        assert!(lines[0].contains(" beside 3.00/3.00/3.00 atonce 3.50/3.50/3.50 chain 11.00/"), "{}", lines[0]);
        assert!(lines[0].ends_with(" cwait 1.00 none 0.00 real 0.00 mixed 0.00 own 0.00 rest 0.00 pieces 40 notime 0/0 outside 0 lost 0 leftout 0"), "{}", lines[0]);
        assert_eq!(lines[1], "F 10 14.00 10.00 4.00 11.00 3.00 3.50 11.00 6.50 3.00 0.50 0.00 1.00 0.00");
        assert_eq!(r.lines(2 * WINDOW_NS + 5), None, "no frame, no line");
    }

    /// A frame with a piece that has no time would only look short.
    #[test]
    fn frames_without_all_their_times_are_counted_apart() {
        let (mut r, _) = Report::new("x", 0, 0);
        (0..8).for_each(|n| r.add(frame(n)));
        (0..3).for_each(|_| r.add(Frame { missing: 2, ..Frame::default() }));
        let text = r.lines(WINDOW_NS).unwrap();
        assert!(text.starts_with("W 10 8 run 14.35/"), "{text}");
        assert!(text.contains(" notime 0/6 ") && text.contains(" leftout 3\n"), "{text}");
        r.add(Frame { missing: 1, ..Frame::default() });
        assert_eq!(r.lines(2 * WINDOW_NS).unwrap(), "W 20 0 leftout 1\n");
    }

    #[test]
    fn an_hour_stays_small_and_a_day_stops() {
        let (mut r, top) = Report::new("x", 0, 0);
        let mut bytes = top.len();
        let mut hour = 0;
        for w in 1..=8640u64 {
            (0..60).for_each(|n| r.add(frame(n)));
            bytes += r.lines(w * WINDOW_NS).map_or(0, |t| t.len());
            if w == 360 {
                hour = bytes;
            }
        }
        println!("an hour: {hour} bytes, a day: {bytes}");
        assert!(hour < 160 * 1024, "{hour}");
        assert!(bytes <= MOST + 100, "{bytes}");
    }
}
