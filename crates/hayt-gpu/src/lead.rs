//! `HAYT_FRAME_LEAD=<4 to 16>` (macOS, off unless set): a frame begins, and the title reads the controller, only as long
//! before its present as it needs, with so many milliseconds to spare.
//!
//! The title waits for the frame-rate limit just before each present. Everything behind that wait runs as early as it
//! can, so a frame is finished about 30 ms before anything asks for it, and what it shows is that much older. The limit
//! stays where it is, and so do the presents; only a frame's beginning waits as well, until `lead` before the moment its
//! own present is due ([`title`]).
//!
//! How long a frame needs changes with the place and the time of day, so `lead` follows what is left over: when a present
//! goes out, the next frame's rendering has begun for so long already. The GPU starts on that frame then, so if it has
//! begun nothing is lost, and what it has begun earlier than the reserve asks for is delay. A frame that is late anywhere
//! puts `lead` up at once, and it comes down slowly. While the GPU is too slow for the limit nothing is left over, and no
//! frame is held.
//!
//! The title's clock is read before the wait, so it gets the time the wait ends at ([`title`]), on the screen's steps: the
//! world moves on evenly though a frame's beginning does not.

mod title;

use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Mutex, MutexGuard};

/// `lead` never goes over so many intervals: about what the title has on its way at most.
const MOST: f64 = 3.9;
/// How `lead` moves at each present, milliseconds: far over the reserve and near it, below it, and with the next frame not
/// begun at all. Near it, two frames of a hundred below keep the balance.
const FAR: f64 = 10.0;
const DOWN: [f64; 2] = [0.5, 0.06];
const UP: [f64; 2] = [3.0, 6.0];
/// Frames under way at most, else the title is not showing what it begins (loading).
const UNDER_WAY: u64 = 3;

struct Lead {
    reserve: f64,
    lead: f64,
    frame: u64,
    tick: u64,
}

impl Lead {
    fn went(&mut self, left: Option<f64>, interval: f64) {
        if self.lead == 0.0 {
            self.lead = MOST * interval;
        }
        self.lead += match left {
            None => UP[1],
            Some(left) if left < self.reserve => UP[0],
            Some(left) if left < self.reserve + FAR => -DOWN[1],
            Some(_) => -DOWN[0],
        };
        self.lead = self.lead.clamp(interval, MOST * interval);
    }

    fn hold(&self, newest: u64, interval: f64, flip: impl FnOnce(u64, u64) -> f64) -> f64 {
        let under_way = newest.saturating_sub(self.frame);
        if self.lead == 0.0 || newest < self.frame || under_way > UNDER_WAY {
            return 0.0;
        }
        (flip(self.tick, under_way) - self.lead).clamp(0.0, interval)
    }
}

static LEAD: Mutex<Lead> = Mutex::new(Lead { reserve: 0.0, lead: 0.0, frame: 0, tick: 0 });
static ON: AtomicBool = AtomicBool::new(false);
static DUE: AtomicI64 = AtomicI64::new(0);

fn lead() -> MutexGuard<'static, Lead> {
    LEAD.lock().unwrap_or_else(|e| e.into_inner())
}

fn reserve(value: &str) -> Option<u32> {
    value.trim().parse().ok().filter(|&ms| ms != 0).map(|ms: u32| ms.clamp(4, 16))
}

/// Before the title runs: puts the wait into the image mapped at `base`; nothing without the switch.
///
/// # Safety
/// The title's image is mapped at `base`, whole, and none of its threads runs.
#[cfg(any(windows, target_os = "macos"))]
pub unsafe fn find(base: usize) {
    let Some(reserve) = std::env::var("HAYT_FRAME_LEAD").ok().and_then(|v| reserve(&v)) else { return };
    // SAFETY: the caller's.
    match unsafe { title::find(base) } {
        Ok(()) => {
            put(reserve);
            tracing::info!("HAYT_FRAME_LEAD: a frame begins as late as it can, with {reserve} ms to spare");
        }
        Err(why) => tracing::warn!("HAYT_FRAME_LEAD: {why}; a frame begins when the title begins it"),
    }
}

#[cfg(any(windows, target_os = "macos"))]
fn put(reserve: u32) {
    lead().reserve = f64::from(reserve);
    ON.store(true, Ordering::Release);
}

fn on() -> bool {
    ON.load(Ordering::Acquire)
}

#[cfg(any(windows, target_os = "macos"))]
fn hold_ns() -> i64 {
    if !on() {
        return 0;
    }
    let Some(newest) = title::newest() else { return 0 };
    let interval = crate::frame::interval().as_secs_f64() * 1e3;
    let hold = (lead().hold(newest, interval, crate::frame::flip_in_ms) * 1e6) as i64;
    DUE.store(title::now() + (i128::from(hold) * i128::from(title::rate()) / 1_000_000_000) as i64, Ordering::Relaxed);
    hold
}

#[cfg(any(windows, target_os = "macos"))]
fn begins() {
    let due = DUE.swap(0, Ordering::Relaxed);
    if due == 0 {
        return;
    }
    let early = -title::passed_ns(due as u64);
    if (1..=200_000_000).contains(&early) {
        std::thread::sleep(std::time::Duration::from_nanos(early as u64));
    }
}

/// A present took `tick` of the limit and waits for it now.
pub(crate) fn takes(tick: u64) {
    if on() && let Some(frame) = title::ready() {
        let mut lead = lead();
        (lead.frame, lead.tick) = (frame, tick);
    }
}

/// That wait is over, the present goes out.
pub(crate) fn goes() {
    if !on() {
        return;
    }
    let interval = crate::frame::interval().as_secs_f64() * 1e3;
    let next = lead().frame + 1;
    let left = title::renders(next).map(|began| title::passed_ns(began) as f64 / 1e6);
    lead().went(left, interval);
}

#[cfg(test)]
mod tests {
    use super::*;

    const INTERVAL: f64 = 100.0 / 3.0;
    const SCREEN: f64 = 25.0 / 6.0;

    struct Chance(u64);
    impl Chance {
        fn part(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn around(&mut self) -> f64 {
            (0..12).map(|_| self.part()).sum::<f64>() - 6.0
        }
        fn slow(&mut self, often: f64, long: f64) -> f64 {
            if self.part() < often { -long * (1.0 - self.part()).ln() } else { 0.0 }
        }
    }

    #[derive(Clone, Copy)]
    struct Shown {
        begins: f64,
        made: f64,
        real: f64,
        lead: f64,
    }

    fn play(reserve: Option<f64>, gpu: (f64, f64), late: Option<(usize, f64)>) -> Vec<Shown> {
        let up = |at: f64| (at / SCREEN).ceil() * SCREEN;
        let mut chance = Chance(0x9e37_79b9_7f4a_7c15);
        let mut limit = Lead { reserve: reserve.unwrap_or(0.0), lead: 0.0, frame: 0, tick: 0 };
        let (mut begins, mut render_free, mut gpu_free, mut queue_free, mut real) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut tick, mut drift, mut shown) = (0u64, 0.0, Vec::new());
        let mut coming = std::collections::VecDeque::<(f64, u64, f64, u64)>::new();
        let mut starts = Vec::<f64>::new();
        for frame in 1..=6000u64 {
            let update = (17.0 + 2.0 * chance.around() + chance.slow(0.05, 7.0)).max(6.0);
            let render = (17.0 + 1.2 * chance.around() + chance.slow(0.02, 5.0)).max(8.0);
            drift = 0.97 * drift + gpu.1 * 0.243 * chance.around();
            let extra = late.filter(|&(which, _)| which as u64 == frame).map_or(0.0, |(_, ms)| ms);
            let work = gpu.0 + drift + 0.5 * chance.around() + extra;
            let start = (begins + update).max(render_free);
            starts.push(start);
            let on_gpu = (start + 1.5).max(queue_free).max(gpu_free);
            let ready = (start + render).max(queue_free + 3.0);
            tick = (tick + 1).max((ready / INTERVAL) as u64);
            let present = ready.max(tick as f64 * INTERVAL);
            let place = present.max(real);
            gpu_free = ((on_gpu + work).max(start + render + work * 0.25) + 2.7).max(place);
            let made = up(gpu_free + 0.6).max(real + SCREEN);
            real = up(made + 14.99);
            render_free = (start + render).max(queue_free) + 6.5;
            queue_free = place + 0.4;
            let mut next = start + 0.4;
            if reserve.is_some() {
                coming.push_back((ready, tick, present, frame));
                let mut last = (limit.frame, limit.tick);
                while let Some(&(at, tick, present, number)) = coming.front() {
                    if at <= next {
                        last = (number, tick);
                    }
                    let Some(&began) = starts.get(number as usize).filter(|_| present <= next) else { break };
                    limit.went(Some(present - began).filter(|&left| left >= 0.0), INTERVAL);
                    coming.pop_front();
                }
                (limit.frame, limit.tick) = last;
                next += limit.hold(frame, INTERVAL, |last, more| {
                    ((last + 1).max((next / INTERVAL) as u64) + more) as f64 * INTERVAL - next
                });
            }
            shown.push(Shown { begins, made, real, lead: limit.lead });
            begins = next;
        }
        shown
    }

    fn judge(shown: &[Shown]) -> (f64, f64, f64) {
        let shown = &shown[1000..];
        let mut ages: Vec<f64> = shown.iter().map(|s| s.real - s.begins).collect();
        ages.sort_by(f64::total_cmp);
        let pictures: Vec<f64> = shown.iter().flat_map(|s| [s.made, s.real]).collect();
        let part = |n: usize, of: usize| n as f64 / of as f64;
        let even = pictures.windows(2).filter(|w| (w[1] - w[0] - INTERVAL / 2.0).abs() < 1.5).count();
        let late = shown.windows(2).filter(|w| w[1].real - w[0].real > INTERVAL + SCREEN + 0.1).count();
        (ages[ages.len() / 2], part(even, pictures.len() - 1), part(late, shown.len() - 1))
    }

    #[test]
    fn a_picture_is_younger_and_as_even_while_the_gpu_keeps_up() {
        let (before, now) = (judge(&play(None, (28.0, 1.5), None)), judge(&play(Some(8.0), (28.0, 1.5), None)));
        assert!(before.0 - now.0 > 22.0, "{before:?} {now:?}");
        assert!(now.1 > 0.98 && now.2 < 0.005, "{before:?} {now:?}");
        for gpu in [(30.0, 1.5), (31.0, 1.0), (34.0, 1.5)] {
            let (before, now) = (judge(&play(None, gpu, None)), judge(&play(Some(8.0), gpu, None)));
            assert!(now.0 <= before.0 + 0.1 && now.1 > before.1 - 0.01 && now.2 < before.2 + 0.005, "{gpu:?} {before:?} {now:?}");
        }
        assert!(judge(&play(Some(16.0), (28.0, 1.5), None)).0 > now.0 + 5.0);
    }

    #[test]
    fn one_late_frame_puts_the_beginnings_forward_and_costs_one_picture() {
        let shown = play(Some(8.0), (28.0, 0.0), Some((3000, 25.0)));
        let gaps: Vec<f64> = shown[2990..3030].windows(2).map(|w| w[1].real - w[0].real).collect();
        assert_eq!(gaps.iter().filter(|&&gap| gap > INTERVAL + SCREEN + 0.1).count(), 1, "{gaps:?}");
        let most = |from: usize, to: usize| shown[from..to].iter().map(|s| s.lead).fold(0.0, f64::max);
        assert!(most(2999, 3010) > shown[2990].lead + 2.0, "{} {}", most(2999, 3010), shown[2990].lead);
        assert!(most(3500, 3501) < most(2999, 3010), "and back");
    }

    #[test]
    fn a_frame_is_held_only_when_it_is_known_what_for() {
        let limit = |lead, frame, tick| Lead { reserve: 8.0, lead, frame, tick };
        let flip = |last: u64, more: u64| {
            assert_eq!((last, more), (90, 1));
            40.0
        };
        assert_eq!(limit(35.0, 41, 90).hold(42, INTERVAL, flip), 5.0);
        assert_eq!(limit(60.0, 41, 90).hold(42, INTERVAL, flip), 0.0, "it should have begun");
        assert_eq!(limit(35.0, 41, 90).hold(42, INTERVAL, |_, _| 500.0), INTERVAL);
        assert_eq!(limit(0.0, 0, 0).hold(1, INTERVAL, |_, _| 500.0), 0.0);
        assert_eq!(limit(35.0, 41, 90).hold(45, INTERVAL, |_, _| 500.0), 0.0);
        let mut first = limit(0.0, 1, 1);
        first.went(None, INTERVAL);
        assert_eq!(first.lead, MOST * INTERVAL);
        (0..2000).for_each(|_| first.went(Some(100.0), INTERVAL));
        assert_eq!(first.lead, INTERVAL);
    }

    #[test]
    fn the_reserve_is_a_number_of_milliseconds() {
        assert_eq!(["8", " 12 ", "0", "", "yes", "1", "99"].map(reserve), [Some(8), Some(12), None, None, None, Some(4), Some(16)]);
    }
}
